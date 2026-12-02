#!/usr/bin/env python3
"""Check stateful Gated DeltaNet decode and compare warm and larger working sets."""

import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from bench_qwen_nvfp4 import MODEL, ROWS, UUID, graph, sample

HEADS, HEAD_DIM, CONV_WIDTH, HISTORY = 48, 128, 10240, 3
VALUE_WIDTH = HEADS * HEAD_DIM
EPSILON = 1e-6
STATE_BYTES = HEADS * HEAD_DIM**2 * 4
L2_BYTES = 24 * 2**20


def require_spark():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != UUID or os.environ.get("CUDA_DEVICE_MODALITY"):
        raise RuntimeError(f"requires CUDA_VISIBLE_DEVICES={UUID} without a device modality override")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader"], text=True,
    ).strip()
    if gpu != f"{UUID}, 12.1" or not MODEL.is_symlink() or not MODEL.is_dir():
        raise RuntimeError("requires the fixed SM12.1 Spark and NVIDIA checkpoint symlink")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--library", action="append", required=True, metavar="LABEL=LIB")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require_spark()

    import torch
    from safetensors import safe_open
    import vllm
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("CUDA did not select the fixed Spark")
    torch.set_num_threads(2)
    manifest_bytes = (args.fixtures / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    assert MODEL.resolve().name == manifest["checkpoint"]
    assert vllm.__version__ == manifest["vllm"]
    bf16, f32 = torch.bfloat16, torch.float32
    dtype_map = {str(t): t for t in (bf16, f32)}

    def weight(part):
        key = f"model.language_model.layers.{manifest['layer']}.linear_attn.{part}"
        with safe_open(MODEL / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).cuda()

    def read(meta):
        buf = bytearray((args.fixtures / meta["file"]).read_bytes())
        return torch.frombuffer(buf, dtype=dtype_map[meta["dtype"]]).reshape(meta["shape"]).cuda()

    qkvz = torch.cat([read(p["tensors"]["qkvz"]) for p in manifest["positions"]])
    ba = torch.cat([
        torch.cat([read(p["tensors"]["b"]), read(p["tensors"]["a"])], dim=1)
        for p in manifest["positions"]
    ])
    weights = weight("conv1d.weight").squeeze(1)
    a_log = weight("A_log").float()
    dt = weight("dt_bias")
    norm_weight = weight("norm.weight")

    def ptr(tensor):
        return c.c_void_p(tensor.data_ptr())

    libraries = {}
    for spec in args.library:
        label, library = spec.split("=", 1)
        if label in libraries or label == "vllm":
            parser.error(f"invalid library label {label}")
        libraries[label] = c.CDLL(str(Path(library).resolve(strict=True)))

    def arena(rows, reference):
        slots = rows + int(reference)
        hist = torch.zeros((slots, HISTORY, CONV_WIDTH), dtype=bf16, device="cuda")
        state = torch.zeros((slots, HEADS, HEAD_DIM, HEAD_DIM), dtype=f32, device="cuda")
        return (hist, state)

    def check_records(actual, ref):
        delta = (actual.float() - ref.float()).abs()
        return dict(
            count=actual.numel(),
            different=(actual != ref).count_nonzero().item(),
            max_abs=delta.max().item(),
        )

    records = []
    for rows in ROWS:
        slot = torch.arange(1, rows + 1, dtype=torch.int32, device="cuda")
        offsets = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
        accepted = torch.ones_like(slot)

        def temp():
            return (
                torch.empty((rows, CONV_WIDTH), dtype=bf16, device="cuda"),
                torch.empty((rows, HEADS, HEAD_DIM), dtype=bf16, device="cuda"),
            )

        def native(lib, q, ab, storage, scratch, stream_state):
            hist, state = storage
            conv, out = scratch
            status = lib.qwen38_gdn_decode(
                ptr(q), ptr(ab), ptr(weights), ptr(a_log), ptr(dt), ptr(norm_weight),
                ptr(hist), ptr(state), ptr(conv), ptr(out), rows, c.c_bool(stream_state),
                c.c_void_p(torch.cuda.current_stream().cuda_stream),
            )
            if status:
                raise RuntimeError(f"qwen38_gdn_decode returned {status}")

        def reference(q, ab, storage, scratch):
            hist, state = storage
            conv, out = scratch
            causal_conv1d_update(
                q[:, :CONV_WIDTH], hist.transpose(1, 2), weights, out=conv,
                activation="silu", conv_state_indices=slot, validate_data=False,
            )
            b, a = ab.chunk(2, dim=1)
            ops.fused_gdn_decode_post_conv_mtp(
                mixed_qkv=conv, a=a, b=b, A_log=a_log, dt_bias=dt, state_indices=slot.view(-1, 1),
                cu_seqlens=offsets, num_accepted_tokens=accepted, state=state,
                output_gate=q[:, CONV_WIDTH:].view(rows, HEADS, HEAD_DIM), norm_weight=norm_weight,
                out=out, scale=HEAD_DIM**-0.5, norm_eps=EPSILON, output_gate_activation="silu",
            )

        reference_state, reference_scratch = arena(rows, True), temp()
        states = {label: arena(rows, False) for label in libraries}
        scratches = {label: temp() for label in libraries}
        parity = []
        for step in range(len(qkvz)):
            indices = [(step + r * 3) % len(qkvz) for r in range(rows)]
            q, ab = qkvz[indices], ba[indices]
            reference(q, ab, reference_state, reference_scratch)
            if rows == 1:
                saved = manifest["positions"][step]["tensors"]
                torch.testing.assert_close(reference_scratch[0], read(saved["convolved"]), rtol=0, atol=0)
                torch.testing.assert_close(reference_scratch[1], read(saved["attention"]), rtol=0, atol=0)
            for label, lib in libraries.items():
                conv, y = scratches[label]
                native(lib, q, ab, states[label], scratches[label], rows * STATE_BYTES >= L2_BYTES)
                ref_conv, ref_y = reference_scratch
                torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0)
                torch.testing.assert_close(y.view(torch.int16), ref_y.view(torch.int16), rtol=0, atol=0)
                parity.append(dict(step=step, label=label, output=check_records(y, ref_y)))

        ref_hist, ref_state = reference_state
        final_state = {}
        if rows == 1:
            torch.testing.assert_close(ref_hist[1].t(), read(manifest["conv_state"]), rtol=0, atol=0)
            torch.testing.assert_close(ref_state[1], read(manifest["recurrent_state"]), rtol=0, atol=0)
        for label, (hist, state) in states.items():
            torch.testing.assert_close(hist, ref_hist[1:], rtol=0, atol=0)
            torch.testing.assert_close(state.view(torch.int32), ref_state[1:].view(torch.int32), rtol=0, atol=0)
            final_state[label] = check_records(state, ref_state[1:])
        print(json.dumps(dict(rows=rows, step_count=len(qkvz), state=final_state)), flush=True)

        row_state_bytes = rows * STATE_BYTES
        large_ring = max(2, (2 * L2_BYTES + row_state_bytes - 1) // row_state_bytes)
        for ring_size in (1, large_ring):
            repeats = ring_size * max(1, 24 // ring_size)
            labels = ["vllm", *libraries]

            def capture(label):
                ring = [arena(rows, label == "vllm") for _ in range(ring_size)]
                ring_inputs = [(qkvz[[(r + j) % len(qkvz) for r in range(rows)]],
                                ba[[(r + j) % len(ba) for r in range(rows)]])
                               for j in range(ring_size)]
                scratch = temp()
                cursor = 0

                def op():
                    nonlocal cursor
                    q, ab = ring_inputs[cursor]
                    storage = ring[cursor]
                    if label == "vllm":
                        reference(q, ab, storage, scratch)
                    else:
                        native(libraries[label], q, ab, storage, scratch, ring_size * rows * STATE_BYTES >= L2_BYTES)
                    cursor = (cursor + 1) % ring_size

                return graph(op, repeats), ring, ring_inputs, scratch

            paths = {label: capture(label) for label in labels}
            times = {label: [] for label in labels}
            for _ in range(3):
                for rotation in range(len(labels)):
                    order = labels[rotation:] + labels[:rotation]
                    for run in (order, reversed(order)):
                        for label in run:
                            times[label].append(sample(paths[label][0], repeats))

            row = dict(
                rows=rows, ring_size=ring_size, recurrent_state_bytes=ring_size * row_state_bytes,
                graph_steps=repeats, us={label: median(ts) for label, ts in times.items()}, samples=times,
            )
            if ring_size == 1:
                row.update(parity=parity, final_state=final_state)
            records.append(row)
            print(json.dumps({k: row[k] for k in ("rows", "ring_size", "us")}), flush=True)
            del paths

    args.output.write_text(json.dumps(dict(
        checkpoint=manifest["checkpoint"], image_vllm=vllm.__version__, gpu=UUID,
        fixture_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        layer=manifest["layer"], repeats=len(qkvz), measurements=records,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
