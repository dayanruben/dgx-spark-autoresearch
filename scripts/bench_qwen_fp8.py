#!/usr/bin/env python3
"""Compare the native FP8 attention projections with the pinned vLLM model."""

import argparse
import ctypes as c
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from bench_qwen_nvfp4 import (
    MODEL, PREFILL_ROWS, ROWS, UUID, bf16_fixture, graph, sample, wide_range_fixture,
)


LAYERS = {
    0: ("linear_attn", ("in_proj_qkv", "in_proj_z"), "out_proj"),
    3: ("self_attn", ("q_proj", "k_proj", "v_proj"), "o_proj"),
}


def load_projection(weight_map, prefix, names):
    import torch
    from safetensors import safe_open
    from vllm.model_executor.layers.quantization.utils.w8a8_utils import requantize_with_max_scale

    def tensor(name, role):
        key = f"{prefix}.{name}.{role}"
        with safe_open(MODEL / weight_map[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).cuda()

    parts = [tensor(name, "weight") for name in names]
    input_scale = torch.stack([tensor(name, "input_scale") for name in names]).max()
    weight_scales = torch.stack([tensor(name, "weight_scale") for name in names])
    normalize = bool((weight_scales != weight_scales[0]).any().item())
    if len(parts) == 1:
        reference = parts[0]
    else:
        reference = torch.cat([part.view(torch.uint8) for part in parts]).view(torch.float8_e4m3fn)
    weight_scale = weight_scales.max()
    if normalize:
        weight_scale, reference = requantize_with_max_scale(
            reference, weight_scales, [part.shape[0] for part in parts]
        )
    return parts, weight_scales, reference, input_scale, weight_scale, normalize


def pack_native_fp8(lib, parts, scales, reference, weight_scale, normalize):
    import torch

    n, k = reference.shape
    packed = torch.empty_like(reference, dtype=torch.uint8)
    stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
    pack_part = getattr(lib, "qwen38_fp8_pack_part", None)
    inverse_target = c.c_float(weight_scale.reciprocal().item()) if normalize else c.c_float(1)
    first_row = 0
    for part, scale in zip(parts, scales, strict=True):
        rows = part.shape[0]
        source = c.c_void_p(part.data_ptr())
        value = c.c_float(scale.item()) if normalize else c.c_float(1)
        if pack_part is not None:
            status = pack_part(source, c.c_void_p(packed.data_ptr()), rows, k, n, first_row,
                               value, inverse_target, int(normalize), stream)
        else:
            destination = c.c_void_p(packed.data_ptr() + first_row * k)
            if normalize:
                status = lib.qwen38_fp8_pack_normalized(source, destination, rows, k, value,
                                                       inverse_target, stream)
            else:
                status = lib.qwen38_fp8_pack(source, destination, rows, k, stream)
        if status:
            raise RuntimeError(f"packing native FP8 weights returned {status}")
        first_row += rows
    return packed


def unpack_native_fp8(packed, interleaved):
    n, k = packed.shape
    if interleaved and n % 128 == 0 and k % 128 == 0:
        # The CUDA layout groups eight output fragments and four input fragments.
        tiles = packed.view(n // 128, k // 128, 8, 4, 16, 32).transpose(1, 2)
        tiles = tiles.reshape(n // 16, k // 32, 16, 32)
    else:
        tiles = packed.view(n // 16, k // 32, 16, 32)
    return tiles.transpose(1, 2).reshape(n, k)


def measure(weight_map, layer, side, lib, repeats, reference_dir, prefill):
    import torch
    from vllm import _custom_ops as ops
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    def ptr(tensor):
        return c.c_void_p(tensor.data_ptr())

    def launch(op, *args):
        status = op(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f"{op.__name__} returned {status}")

    kind, inputs, output = LAYERS[layer]
    prefix = f"model.language_model.layers.{layer}.{kind}"
    names = inputs if side == "input" else (output,)
    parts, scales, w, input_scale, weight_scale, normalize = load_projection(weight_map, prefix, names)
    n, k = w.shape
    if w.dtype != torch.float8_e4m3fn or n % 16 or k % 32:
        raise ValueError(f"{prefix}.{side} has an incompatible E4M3 shape")
    packed = pack_native_fp8(lib, parts, scales, w, weight_scale, normalize)
    unpacked = unpack_native_fp8(packed, hasattr(lib, "qwen38_fp8_pack_part"))
    different = (unpacked != w.view(torch.uint8)).count_nonzero().item()
    if different:
        raise RuntimeError(f"{prefix}.{side} normalization differed on {different} weight bytes")
    case = {"layer": layer, "side": side, "parts": names, "n": n, "k": k}
    yield dict(case, category="weight_parity", weight_bytes=n * k, different_weight_bytes=0)

    inverse = c.c_float(input_scale.reciprocal().item())
    alpha = c.c_float((input_scale * weight_scale).item())
    for rows in PREFILL_ROWS if prefill else ROWS:
        activations = torch.empty((rows, k), dtype=torch.uint8, device="cuda")
        y = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")

        def native():
            launch(lib.qwen38_fp8_quantize, ptr(x), ptr(activations), rows, k, inverse)
            launch(lib.qwen38_fp8_gemm, ptr(packed), ptr(activations), ptr(y), rows, n, k, alpha)
            return y

        def baseline():
            a, scale = ops.scaled_fp8_quant(x, scale=input_scale)
            return flashinfer_scaled_fp8_mm(a, w.t(), scale, weight_scale, torch.bfloat16)

        for fixture in (bf16_fixture, wide_range_fixture):
            x = fixture(rows, k)
            reference = baseline()
            reference_input, _ = ops.scaled_fp8_quant(x, scale=input_scale)
            actual = native()
            different = (activations != reference_input.view(torch.uint8)).count_nonzero().item()
            if different:
                raise RuntimeError(f"{prefix}.{side} activation quantization differed on {different} bytes")
            torch.testing.assert_close(actual.view(torch.int16), reference.view(torch.int16), rtol=0, atol=0)
            bits_differ = (actual.view(torch.int16) != reference.view(torch.int16)).count_nonzero().item()
            error = (actual.float() - reference.float()).abs()
            yield dict(
                case, category="parity", rows=rows, fixture=fixture.__name__,
                different_activation_bytes=0, different_bf16_words=bits_differ,
                output_words=reference.numel(),
                max_abs_error=error.max().item(),
            )
            if reference_dir is not None and fixture is bf16_fixture and (prefill or rows in (1, 16)):
                path = reference_dir / f"layer{layer}-{side}.m{rows}.bf16"
                path.write_bytes(reference.contiguous().view(torch.uint8).cpu().numpy().tobytes())

        x = bf16_fixture(rows, k)
        graphs = {"native": graph(native, repeats), "reference": graph(baseline, repeats)}
        samples = {name: [] for name in graphs}
        for _ in range(3):
            for order in permutations(graphs):
                for name in order:
                    samples[name].append(sample(graphs[name], repeats))
        a, b = (median(samples[name]) for name in ("native", "reference"))
        yield dict(
            case, category="timing", rows=rows, native_us=a, ref_us=b,
            reduction_pct=100 * (1 - a / b), samples=samples,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--prefill", action="store_true", help="measure prefill-sized chunks")
    opts = parser.parse_args()
    if opts.repeats <= 0:
        parser.error("--repeats must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != UUID or os.environ.get("CUDA_DEVICE_MODALITY"):
        parser.error("requires the fixed Spark UUID without a CUDA device modality override")
    selected = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader"], text=True
    ).strip()
    if selected != f"{UUID}, 12.1" or not MODEL.is_symlink():
        parser.error("requires SM12.1 GB10 and the fixed checkpoint symlink")

    import torch
    import vllm

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("wrong CUDA device")
    torch.set_num_threads(2)
    weight_map = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    lib = c.CDLL(str(opts.library.resolve(strict=True)))
    if opts.reference_dir is not None:
        opts.reference_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        vllm=vllm.__version__, checkpoint_snapshot=MODEL.resolve().name, gpu=selected,
        library_sha256=hashlib.sha256(opts.library.read_bytes()).hexdigest(),
        repeats=opts.repeats, prefill=opts.prefill, cases=[],
    )
    for layer in LAYERS:
        for side in ("input", "output"):
            for item in measure(
                weight_map, layer, side, lib, opts.repeats, opts.reference_dir, opts.prefill,
            ):
                report["cases"].append(item)
                opts.output.write_text(json.dumps(report, indent=2) + "\n")
                if item["category"] == "timing":
                    print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
