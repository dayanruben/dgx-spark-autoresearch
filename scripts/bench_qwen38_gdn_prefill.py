#!/usr/bin/env python3
"""Compare NVIDIA Qwen prompt recurrence and convolution with pinned vLLM."""

import argparse
import ctypes as c
import hashlib
from itertools import permutations
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from bench_qwen38_gdn import require_spark
from bench_qwen_fp8 import load_projection
from bench_qwen_nvfp4 import MODEL, graph, sample


ROW_COUNTS = (17, 32, 63, 64, 65, 128, 512, 2048)
PROMPT = (
    "Write a Rust function that adds a slice of i64 values and handles overflow. "
    "Use tests for the empty slice, ordinary inputs, and overflow."
)


def load_prompt_embeddings(weight_map):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=True, return_dict=False,
        add_generation_prompt=True,
    )
    tensor = "model.language_model.embed_tokens.weight"
    with safe_open(MODEL / weight_map[tensor], framework="pt", device="cpu") as shard:
        table = shard.get_slice(tensor)
        return torch.cat([table[token:token + 1] for token in ids]).cuda()


def prefill_metadata(rows, device, *, continuing):
    import torch
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    cpu_starts = torch.tensor([0, rows], dtype=torch.int32)
    starts = cpu_starts.to(device)
    offsets = cpu_starts.to(torch.int64).to(device)
    nums, batches, tile_offsets = compute_causal_conv1d_metadata(cpu_starts, device=device)
    conv_meta = SimpleNamespace(nums_dict=nums, batch_ptr=batches, token_chunk_offset_ptr=tile_offsets)
    # The pinned causal convolution reserves cache slot zero.
    slot = torch.ones(1, dtype=torch.int32, device=device)
    return starts, offsets, conv_meta, slot, torch.tensor([continuing], device=device)


def reference_prefill(x, ba, z, weights, metadata, *, history, initial_state, final_state, raw, out):
    from flashinfer.gdn_prefill import chunk_gated_delta_rule
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd

    conv, a_log, dt_bias, norm = weights
    b, a = ba.chunk(2, dim=-1)
    starts, offsets, conv_meta, slot, have_history = metadata
    mixed_width = conv.shape[0]
    dim = norm.numel()
    groups = (mixed_width // dim - a_log.numel()) // 2
    mixed = causal_conv1d_fn(
        x[:, :mixed_width].t(), conv, None, activation="silu",
        conv_states=history.transpose(1, 2), has_initial_state=have_history,
        cache_indices=slot, query_start_loc=starts, metadata=conv_meta,
    ).t()
    q, k, v, log_alpha, beta = fused_post_conv_prep(
        mixed, a, b, a_log, dt_bias, num_k_heads=groups, head_k_dim=dim,
        head_v_dim=dim, apply_l2norm=True, output_g_exp=False,
    )
    alpha = log_alpha.exp()
    chunk_gated_delta_rule(
        q, k, v, alpha, beta, initial_state=initial_state, output_final_state=True,
        cu_seqlens=offsets, output=raw, output_state=final_state,
        max_seqlen=x.shape[0], backend="flashinfer",
    )
    layer_norm_fwd(
        raw.view(-1, dim), norm, None, 1e-6,
        z=z, out=out.view(-1, dim),
        group_size=dim, norm_before_gate=True, is_rms_norm=True, activation="silu",
    )
    return q, k, v, alpha, beta


def capture_inputs(layer, rows, weight_map, embeddings, eps):
    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops, ir
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    prefix = f"model.language_model.layers.{layer}"
    branch = f"{prefix}.linear_attn"

    def tensor(key):
        with safe_open(MODEL / weight_map[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).cuda()

    _, _, weight, input_scale, weight_scale, _ = load_projection(
        weight_map, branch, ("in_proj_qkv", "in_proj_z"),
    )
    b, a = [tensor(f"{branch}.in_proj_{part}.weight") for part in ("b", "a")]
    norms = ir.ops.rms_norm.impls["native"].impl_fn
    x = embeddings.repeat((rows + len(embeddings) - 1) // len(embeddings), 1)[:rows]
    x = norms(x, tensor(f"{prefix}.input_layernorm.weight").float() + 1, eps)
    x_fp8, scale = ops.scaled_fp8_quant(x, scale=input_scale)
    return (
        flashinfer_scaled_fp8_mm(x_fp8, weight.t(), scale, weight_scale, torch.bfloat16),
        torch.nn.functional.linear(x, torch.cat((b, a))),
        tensor(f"{branch}.conv1d.weight").squeeze(1),
        tensor(f"{branch}.A_log"),
        tensor(f"{branch}.dt_bias"),
        tensor(f"{branch}.norm.weight"),
    )


def run_case(lib, layer, sizes, inputs, prefix_rows, repeats, fixture_dir):
    import torch

    qkvz, ba, conv, a_log, dt_bias, norm = inputs
    device, dtype = qkvz.device, qkvz.dtype
    groups, heads, dim, mixed_width = 16, 48, 128, 10240
    a_log_f32 = a_log.float()

    def ptr(buf):
        return c.c_void_p(buf.data_ptr())

    def launch(op, *args):
        status = op(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f"{op.__name__} returned {status}")

    weights = (conv, a_log, dt_bias, norm)
    initial_history = torch.zeros((2, 3, mixed_width), dtype=dtype, device=device)
    initial_state = torch.zeros((1, heads, dim, dim), dtype=torch.float32, device=device)
    if prefix_rows:
        prefix_raw = torch.empty((prefix_rows, heads, dim), dtype=dtype, device=device)
        preceding = torch.zeros_like(initial_state)
        prefix_gate = qkvz[:prefix_rows, mixed_width:].reshape(-1, dim)
        reference_prefill(
            qkvz[:prefix_rows], ba[:prefix_rows], prefix_gate, weights,
            prefill_metadata(prefix_rows, device, continuing=False),
            history=initial_history, initial_state=preceding, final_state=initial_state,
            raw=prefix_raw, out=torch.empty_like(prefix_raw),
        )
        if fixture_dir is not None:
            for label, tensor in (("qkvz", qkvz), ("ba", ba)):
                name = fixture_dir / f"layer{layer}-prefix{prefix_rows}-{label}.bf16"
                name.write_bytes(tensor[:prefix_rows].contiguous().view(torch.uint8).cpu().numpy().tobytes())

    for rows in sizes:
        x = qkvz[prefix_rows:prefix_rows + rows]
        ab = ba[prefix_rows:prefix_rows + rows]
        z = x[:, mixed_width:].reshape(-1, dim)
        metadata = prefill_metadata(rows, device, continuing=prefix_rows > 0)
        ref_history = torch.empty_like(initial_history)
        native_history = torch.empty_like(initial_history[1:2])
        ref_state = torch.empty_like(initial_state)
        native_state = torch.empty_like(initial_state)
        raw = torch.empty((rows, heads, dim), dtype=dtype, device=device)
        reference_output = torch.empty_like(raw)
        native_output = torch.empty_like(raw)
        q = torch.empty((rows, groups, dim), dtype=dtype, device=device)
        k = torch.empty_like(q)
        v = torch.empty_like(raw)
        alpha = torch.empty((rows, heads), dtype=torch.float32, device=device)
        beta = torch.empty_like(alpha)

        def reference():
            ref_history[1:2].copy_(initial_history[1:2])
            return reference_prefill(
                x, ab, z, weights, metadata, history=ref_history,
                initial_state=initial_state, final_state=ref_state, raw=raw, out=reference_output,
            )

        def prepare_and_recur():
            native_history.copy_(initial_history[1:2])
            launch(lib.qwen38_gdn_prefill_prepare, ptr(x), ptr(ab), ptr(conv), ptr(a_log_f32),
                   ptr(dt_bias), ptr(native_history), ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(beta), rows)
            launch(lib.qwen38_gdn_prefill_chunk, ptr(q), ptr(k), ptr(v), ptr(alpha), ptr(beta),
                   ptr(initial_state), ptr(native_state), ptr(native_output), rows)

        def finish():
            launch(lib.qwen38_gdn_prefill_finish, ptr(x), ptr(norm), ptr(native_history),
                   ptr(native_output), rows)

        def native():
            prepare_and_recur()
            finish()

        expected = reference()
        prepare_and_recur()
        parity = {}

        def compare(name, actual, target):
            bits = torch.int16 if actual.dtype == dtype else torch.int32
            mismatch = (actual.view(bits) != target.view(bits)).count_nonzero().item()
            parity[name] = dict(words=target.numel(), unequal=mismatch)

        for label, val, target in zip(("q", "k", "v", "alpha", "beta"), (q, k, v, alpha, beta),
                                      expected, strict=True):
            compare(label, val, target)
        compare("raw", native_output, raw)
        compare("state", native_state, ref_state)
        finish()
        compare("output", native_output, reference_output)
        compare("history", native_history, ref_history[1:2])
        if any(result["unequal"] for result in parity.values()):
            raise RuntimeError(f"layer {layer}, {rows} rows, prefix {prefix_rows}: {parity}")

        if fixture_dir is not None:
            def write(suffix, value):
                file = fixture_dir / f"layer{layer}-p{prefix_rows}-r{rows}-{suffix}.bf16"
                file.write_bytes(value.contiguous().view(torch.uint8).cpu().numpy().tobytes())

            write("qkvz", x)
            write("ba", ab)
            write("output", reference_output)

        graphs = {name: graph(op, repeats) for name, op in (("native", native), ("vllm", reference))}
        records = {name: [] for name in graphs}
        for _ in range(3):
            for order in permutations(graphs):
                for name in order:
                    records[name].append(sample(graphs[name], repeats))
        yield dict(layer=layer, rows=rows, prefix_rows=prefix_rows,
                   us={name: median(values) for name, values in records.items()},
                   samples=records, parity=parity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--rows", type=int, nargs="+", default=ROW_COUNTS)
    parser.add_argument("--prefix", type=int, choices=(0, 64), default=0)
    parser.add_argument("--repeats", type=int, default=5)
    opts = parser.parse_args()
    if opts.repeats < 1 or any(not 1 <= rows <= 2048 for rows in opts.rows):
        parser.error("requires a positive repeat count and 1..=2048 rows")
    require_spark()

    import torch
    import vllm

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("CUDA did not select the fixed GB10")
    torch.set_num_threads(2)
    weight_map = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    eps = json.loads((MODEL / "config.json").read_text())["text_config"]["rms_norm_eps"]
    embeddings = load_prompt_embeddings(weight_map)

    lib_path = opts.library.resolve(strict=True)
    lib = c.CDLL(str(lib_path))
    if status := lib.qwen38_configure_gdn_prefill():
        raise RuntimeError(f"native prefill setup returned {status}")
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    if opts.reference_dir is not None:
        opts.reference_dir.mkdir(parents=True, exist_ok=True)
    report = dict(snapshot=MODEL.resolve().name, vllm=vllm.__version__,
                  gpu=torch.cuda.get_device_name(), library_sha256=hashlib.sha256(lib_path.read_bytes()).hexdigest(),
                  repeats=opts.repeats, source_prompt=PROMPT, cases=[])
    for layer in opts.layers:
        inputs = capture_inputs(layer, max(opts.rows) + opts.prefix, weight_map, embeddings, eps)
        for item in run_case(lib, layer, opts.rows, inputs, opts.prefix, opts.repeats, opts.reference_dir):
            report["cases"].append(item)
            opts.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
