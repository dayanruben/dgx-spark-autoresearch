#!/usr/bin/env python3
"""Compare one complete NVIDIA Qwen full-attention block with pinned vLLM operators."""
from pathlib import Path
import argparse
import ctypes as c
import json
from statistics import median
from bench_qwen38_gdn import require_spark
from bench_qwen_fp8 import load_projection as fp8
from bench_qwen_nvfp4 import MODEL, graph, load_projection as fp4, sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--cases", default="1x24,4x24,1x512,4x2048,1x8192,4x8192,1x32768,4x32768")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    require_spark()

    import torch
    import torch.nn.functional as F
    import vllm
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from safetensors import safe_open
    from vllm import _custom_ops as ops, ir
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm, pad_nvfp4_weight_for_cutlass, scaled_fp4_quant,
        swizzle_blockscale,
    )
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    layer = "model.language_model.layers.3"
    attn = f"{layer}.self_attn"
    scope = args.fixtures
    cfg = json.loads((scope / "manifest.json").read_text())
    assert cfg["checkpoint"] == MODEL.resolve().name and cfg["vllm"] == vllm.__version__
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    device = "cuda"
    hidden, heads, kv_heads, dim, ffn = 5120, 24, 4, 256, 17408
    context = json.loads((MODEL / "config.json").read_text())["text_config"]
    lib = c.CDLL(str(args.library.resolve(strict=True)))
    def ptr(t):
        return c.c_void_p(t.data_ptr() if t is not None else 0)

    def launch(fn, *args):
        status = fn(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f"{fn.__name__} failed with {status}")

    def tensor(name):
        key = f"{layer}.{name}"
        with safe_open(MODEL / index[key], framework="pt", device="cpu") as shard:
            return shard.get_tensor(key).cuda()

    def fixture(name, step):
        meta = cfg["prefixes"][step]["tensors"][name]
        raw = bytearray((scope / meta["file"]).read_bytes())
        assert meta["dtype"] == "torch.bfloat16"
        return torch.frombuffer(raw, dtype=bf16).reshape(meta["shape"]).cuda()

    def pack_fp8(parts):
        w_parts, scales, w, ins, ws, normalize = fp8(index, attn, parts)
        n, k = w.shape
        native = torch.empty((n, k), dtype=u8, device=device)
        offset = 0
        for sub, sc in zip(w_parts, scales, strict=True):
            dest = c.c_void_p(native.data_ptr() + offset)
            if normalize:
                launch(lib.qwen38_fp8_pack_normalized, ptr(sub), dest, sub.shape[0], k,
                       c.c_float(sc.item()), c.c_float(ws.reciprocal().item()))
            else:
                launch(lib.qwen38_fp8_pack, ptr(sub), dest, sub.shape[0], k)
            offset += sub.numel()
        return native, w, ins, ws, c.c_float(ins.reciprocal().item()), c.c_float((ins * ws).item())

    def pack_fp4(w, scales, ins, ws):
        n, hk = w.shape
        k = hk * 2
        native = torch.empty(w.numel() + scales.numel(), dtype=u8, device=device)
        launch(lib.qwen38_nvfp4_pack, ptr(w), ptr(scales), ptr(native), n, k)
        reference, padding = pad_nvfp4_weight_for_cutlass(w)
        assert not padding
        return native, reference, swizzle_blockscale(scales), ins.reciprocal(), ins * ws, n, k

    in8 = pack_fp8(("q_proj", "k_proj", "v_proj"))
    out8 = pack_fp8(("o_proj",))
    gate, up, down = (fp4(index, f"{layer}.mlp.{name}_proj") for name in ("gate", "up", "down"))
    gate_up = pack_fp4(
        torch.cat((gate[0], up[0])),
        torch.cat((gate[1].view(u8), up[1].view(u8))).view(gate[1].dtype),
        torch.maximum(gate[2], up[2]), torch.maximum(gate[3], up[3]),
    )
    down = pack_fp4(*down)
    pre = tensor("input_layernorm.weight")
    post = tensor("post_attention_layernorm.weight")
    pre_ref = pre.float() + 1
    post_ref = post.float() + 1
    rms = ir.ops.rms_norm.impls["native"].impl_fn
    q_weight, k_weight = (tensor(f"self_attn.{part}_norm.weight") for part in ("q", "k"))
    q_ref, k_ref = q_weight.float() + 1, k_weight.float() + 1
    config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
    with set_current_vllm_config(config):
        ref_rope = get_rope(dim, context["max_position_embeddings"],
                            rope_parameters=context["rope_parameters"], dtype=bf16).cuda()
    add_rms = ir.ops.fused_add_rms_norm.impls["native"].impl_fn

    def alloc(shape, dtype=bf16):
        return torch.empty(shape, dtype=dtype, device=device)

    page = 16
    fp8_type = torch.float8_e4m3fn
    q_width, k_width = heads * dim, kv_heads * dim
    work = torch.zeros(64 << 20, dtype=u8, device=device)
    ones = torch.ones(1, dtype=f32, device=device)

    def error(actual, expected):
        delta = (actual.float() - expected.float()).abs()
        return dict(count=delta.numel(), bits=int((actual.view(torch.int16) != expected.view(torch.int16)).sum()),
                    max_abs=float(delta.max()), rmse=float(delta.square().mean().sqrt()))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = [tuple(map(int, pair.split("x"))) for pair in args.cases.split(",")]
    report = []
    for rows, length in cases:
        torch.manual_seed(20261202 + rows + length)
        needed = (length + page - 1) // page
        count = rows * needed + 1
        table = torch.arange(1, count, dtype=torch.int32, device=device).view(rows, needed).flip((1,)).contiguous()
        lens = torch.full((rows,), length, dtype=torch.int32, device=device)
        pos = torch.full((3, rows), length - 1, dtype=torch.int64, device=device)
        slot = table[:, -1].to(torch.int64) * page + (length - 1) % page
        native_table = alloc((length, 64))
        launch(lib.qwen38_attention_rope, ptr(native_table), length)
        cache = torch.zeros((count, kv_heads, page, 2 * dim), dtype=fp8_type, device=device)
        if length > 24:
            for start in range(1, count, 256):
                pages = cache[start:start + 256]
                pages.copy_((torch.randn(pages.shape, dtype=bf16, device=device) * 0.25).to(fp8_type))
        reference_cache = cache.clone()
        k_cache, v_cache = reference_cache.split(dim, dim=-1)

        e4m3 = alloc((rows, q_width), u8)
        packed_act = alloc((rows, ffn // 2), u8)
        packed_scale = alloc((rows, ffn // 16), u8)
        normed = alloc((rows, hidden))
        residual = alloc((rows, hidden))
        qkv = alloc((rows, 2 * (q_width + k_width)))
        q = alloc((rows, heads, dim))
        g = alloc(q.shape)
        gated = alloc(q.shape)
        part = alloc((max(rows, 12), heads, dim + 2), f32)
        projected = alloc((rows, hidden))
        gu = alloc((rows, 2 * ffn))
        mlp = alloc((rows, hidden))
        eps = 1e-6
        splits = min(max(1, 12 // rows), (length + 255) // 256)

        def manual_fp8(x, weights, dest):
            native, w, _, _, inverse, alpha = weights
            n, k = w.shape
            launch(lib.qwen38_fp8_quantize, ptr(x), ptr(e4m3), rows, k, inverse)
            launch(lib.qwen38_fp8_gemm, ptr(native), ptr(e4m3), ptr(dest), rows, n, k, alpha)

        def ref_fp8(x, weights):
            _, w, ins, ws, _, _ = weights
            act, a_scale = ops.scaled_fp8_quant(x, scale=ins)
            return flashinfer_scaled_fp8_mm(act, w.t(), a_scale, ws, bf16)

        def native():
            residual.copy_(previous)
            launch(lib.qwen38_gemma_norm, ptr(x), ptr(residual), ptr(pre), ptr(normed), rows)
            manual_fp8(normed, in8, qkv)
            launch(lib.qwen38_prepare_attention, ptr(qkv), ptr(q_weight), ptr(k_weight), ptr(native_table),
                   ptr(table), needed, ptr(lens), ptr(q), ptr(g), ptr(cache), ptr(None), rows)
            launch(lib.qwen38_paged_attention, ptr(q), ptr(g), ptr(cache), ptr(table), needed, ptr(lens),
                   ptr(gated), ptr(None), ptr(part), rows, splits, length)
            manual_fp8(gated.reshape(rows, q_width), out8, projected)
            launch(lib.qwen38_gemma_norm, ptr(projected), ptr(residual), ptr(post), ptr(normed), rows)
            w = gate_up[0]
            launch(lib.qwen38_nvfp4_quantize, ptr(normed), ptr(packed_act), ptr(packed_scale),
                   rows, hidden, native_gate_inverse)
            launch(lib.qwen38_nvfp4_gemm, ptr(w), ptr(packed_act), ptr(packed_scale), ptr(gu),
                   rows, 2 * ffn, hidden, native_gate_alpha)
            w = down[0]
            launch(lib.qwen38_nvfp4_swiglu_quant, ptr(gu), ptr(packed_act), ptr(packed_scale),
                   rows, ffn, native_down_inverse)
            launch(lib.qwen38_nvfp4_gemm, ptr(w), ptr(packed_act), ptr(packed_scale), ptr(mlp),
                   rows, hidden, ffn, native_down_alpha)
            return dict(hidden=mlp, residual=residual, gated=gated, projected=projected)

        def ref_fp4(x, weights):
            _, w, scales, inverse, alpha, _, _ = weights
            act, a_scale = scaled_fp4_quant(x, inverse, backend="flashinfer-cutlass")
            return flashinfer_scaled_fp4_mm(act, w, a_scale, scales, alpha, bf16, backend="cutlass")

        def reference():
            n, res = add_rms(x, previous, pre_ref, eps)
            merged = ref_fp8(n, in8)
            q_raw, key, value = merged.split((2 * q_width, k_width, k_width), dim=-1)
            query, gate = q_raw.reshape(rows, heads, 2 * dim).chunk(2, dim=-1)
            query = rms(query.contiguous(), q_ref, eps).reshape(rows, q_width)
            key = rms(key.reshape(rows, kv_heads, dim), k_ref, eps).reshape(rows, k_width)
            query, key = ref_rope(pos, query, key)
            key = key.reshape(rows, kv_heads, dim)
            value = value.reshape(rows, kv_heads, dim)
            torch.ops._C_cache_ops.reshape_and_cache_flash(
                key, value, k_cache.transpose(1, 2), v_cache.transpose(1, 2),
                slot, "fp8", ones, ones,
            )
            attn = trtllm_batch_decode_with_kv_cache(
                query.reshape(rows, heads, dim), (k_cache, v_cache), work, table, lens,
                length, bmm1_scale=dim ** -0.5, bmm2_scale=1.0, out_dtype=bf16,
                kv_layout="HND", backend="xqa", q_len_per_req=1,
            )
            attn = attn * torch.sigmoid(gate)
            attn_out = ref_fp8(attn.reshape(rows, q_width), out8)
            feed_in, res = add_rms(attn_out, res, post_ref, eps)
            gate, up = ref_fp4(feed_in, gate_up).chunk(2, dim=-1)
            feed_out = ref_fp4(F.silu(gate) * up, down)
            return dict(hidden=feed_out, residual=res, gated=attn, projected=attn_out)

        native_gate_inverse, native_gate_alpha = (c.c_float(gate_up[i].item()) for i in (3, 4))
        native_down_inverse, native_down_alpha = (c.c_float(down[i].item()) for i in (3, 4))
        parity = []
        for step in range(24 if length == 24 else 1):
            ids = [step] * rows if length == 24 else [(i * 5 + 1) % 24 for i in range(rows)]
            x = torch.cat([fixture("input_hidden", i) for i in ids])
            previous = torch.cat([fixture("input_residual", i) for i in ids])
            if length == 24:
                lens.fill_(step + 1)
                pos.fill_(step)
                slot.copy_(table[:, step // page].long() * page + step % page)
            expected, actual = reference(), native()
            record = dict(step=step, **{k: error(actual[k], expected[k]) for k in expected})
            record["cache_bytes"] = int((cache.view(u8) != reference_cache.view(u8)).sum())
            parity.append(record)
            if length == 24:
                for field in ("hidden", "residual", "gated"):
                    oracle = fixture(field, step)
                    oracle = oracle.reshape(1, *expected[field].shape[1:]).expand_as(expected[field])
                    torch.testing.assert_close(expected[field], oracle, rtol=0, atol=0)
                assert not record["cache_bytes"] and not any(record[k]["bits"] for k in expected), record
            else:
                assert not record["cache_bytes"], record
                for field in ("hidden", "residual", "gated", "projected"):
                    torch.testing.assert_close(actual[field].float(), expected[field].float(),
                                               rtol=0.008, atol=1e-5)
        graphs = {"native": graph(native, 16), "reference": graph(reference, 16)}
        times = {name: [] for name in graphs}
        for _ in range(4):
            for order in (graphs, reversed(graphs)):
                for name in order:
                    times[name].append(sample(graphs[name], 16))
        row = dict(rows=rows, context=length, parity=parity,
                   median_us={name: median(values) for name, values in times.items()}, samples_us=times)
        report.append(row)
        print(json.dumps(dict(rows=rows, context=length, median_us=row["median_us"])), flush=True)
        args.output.write_text(json.dumps(dict(checkpoint=cfg["checkpoint"], vllm=vllm.__version__,
                                               cases=report), indent=2) + "\n")
        torch.cuda.synchronize()
        del graphs, cache, reference_cache, k_cache, v_cache

if __name__ == "__main__":
    main()
