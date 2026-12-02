#!/usr/bin/env python3
"""One complete NVIDIA Qwen GDN transformer block against pinned operators."""
from pathlib import Path
import argparse
import ctypes as c
import json
from statistics import median
from bench_qwen38_gdn import require_spark
from bench_qwen_fp8 import load_projection as fp8
from bench_qwen_nvfp4 import MODEL, ROWS, graph, load_projection as fp4, sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    require_spark()

    import torch
    import torch.nn.functional as F
    import vllm
    from safetensors import safe_open
    from vllm import _custom_ops as ops, ir
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm, pad_nvfp4_weight_for_cutlass, scaled_fp4_quant,
        swizzle_blockscale,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    layer = "model.language_model.layers.0"
    attn = f"{layer}.linear_attn"
    scope = args.fixtures
    cfg = json.loads((scope / "manifest.json").read_text())
    assert cfg["checkpoint"] == MODEL.resolve().name and cfg["vllm"] == vllm.__version__
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    device = "cuda"
    hidden, heads, dim, conv, ffn = 5120, 48, 128, 10240, 17408
    value = heads * dim
    lib = c.CDLL(str(args.library.resolve(strict=True)))
    blas = c.c_void_p()
    if lib.qwen38_blas_create(c.byref(blas)):
        raise RuntimeError("cublasCreate failed")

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
        meta = cfg["positions"][step]["tensors"][name]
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

    in8 = pack_fp8(("in_proj_qkv", "in_proj_z"))
    out8 = pack_fp8(("out_proj",))
    gate, up, down = (fp4(index, f"{layer}.mlp.{name}_proj") for name in ("gate", "up", "down"))
    gate_up = pack_fp4(
        torch.cat((gate[0], up[0])),
        torch.cat((gate[1].view(u8), up[1].view(u8))).view(gate[1].dtype),
        torch.maximum(gate[2], up[2]), torch.maximum(gate[3], up[3]),
    )
    down = pack_fp4(*down)
    ba_weight = torch.cat([tensor(f"linear_attn.in_proj_{part}.weight") for part in ("b", "a")])
    conv_weight = tensor("linear_attn.conv1d.weight").squeeze(1)
    log = tensor("linear_attn.A_log").float()
    dt = tensor("linear_attn.dt_bias")
    norm_gate = tensor("linear_attn.norm.weight")
    pre = tensor("input_layernorm.weight")
    post = tensor("post_attention_layernorm.weight")
    pre_ref = pre.float() + 1
    post_ref = post.float() + 1
    rms = ir.ops.rms_norm.impls["native"].impl_fn
    add_rms = ir.ops.fused_add_rms_norm.impls["native"].impl_fn

    def alloc(shape, dtype=bf16):
        return torch.empty(shape, dtype=dtype, device=device)

    report = []
    for rows in ROWS:
        ref_slot = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
        ref_seq = torch.arange(rows + 1, dtype=torch.int32, device=device)
        accepted = torch.ones_like(ref_slot)
        hist = torch.zeros((rows, 3, conv), dtype=bf16, device=device)
        state = torch.zeros((rows, heads, dim, dim), dtype=f32, device=device)
        ref_hist = torch.zeros((rows + 1, 3, conv), dtype=bf16, device=device).transpose(1, 2)
        ref_state = torch.zeros((rows + 1, heads, dim, dim), dtype=f32, device=device)
        e4m3 = alloc((rows, value), u8)
        packed_act = alloc((rows, ffn // 2), u8)
        packed_scale = alloc((rows, ffn // 16), u8)
        normed = alloc((rows, hidden))
        residual = alloc((rows, hidden))
        qkvz = alloc((rows, conv + value))
        ba = alloc((rows, 2 * heads))
        convolved = alloc((rows, conv))
        gdn = alloc((rows, value))
        ref_gdn = torch.empty_like(gdn)
        ref_conv = torch.empty_like(convolved)
        projected = alloc((rows, hidden))
        gu = alloc((rows, 2 * ffn))
        mlp = alloc((rows, hidden))
        eps = 1e-6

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
            residual.copy_(x)
            launch(lib.qwen38_gemma_norm, ptr(x), ptr(None), ptr(pre), ptr(normed), rows)
            manual_fp8(normed, in8, qkvz)
            launch(lib.qwen38_gdn_ba, blas, ptr(ba_weight), ptr(normed), ptr(ba), rows)
            launch(lib.qwen38_gdn_decode, ptr(qkvz), ptr(ba), ptr(conv_weight), ptr(log), ptr(dt),
                   ptr(norm_gate), ptr(hist), ptr(state), ptr(convolved), ptr(gdn), rows, c.c_bool(True))
            manual_fp8(gdn, out8, projected)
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
            return residual + mlp, residual, mlp

        def ref_fp4(x, weights):
            _, w, scales, inverse, alpha, _, _ = weights
            act, a_scale = scaled_fp4_quant(x, inverse, backend="flashinfer-cutlass")
            return flashinfer_scaled_fp4_mm(act, w, a_scale, scales, alpha, bf16, backend="cutlass")

        def reference():
            n = rms(x, pre_ref, eps)
            merged = ref_fp8(n, in8)
            b, a = F.linear(n, ba_weight).chunk(2, dim=-1)
            causal_conv1d_update(
                merged[:, :conv], ref_hist, conv_weight, out=ref_conv, activation="silu",
                conv_state_indices=ref_slot, validate_data=False,
            )
            ops.fused_gdn_decode_post_conv_mtp(
                mixed_qkv=ref_conv, a=a, b=b, A_log=log, dt_bias=dt, state_indices=ref_slot.view(-1, 1),
                cu_seqlens=ref_seq, num_accepted_tokens=accepted, state=ref_state,
                output_gate=merged[:, conv:].view(rows, heads, dim), norm_weight=norm_gate,
                out=ref_gdn.view(rows, heads, dim), scale=dim**-0.5, norm_eps=eps,
                output_gate_activation="silu",
            )
            attn_out = ref_fp8(ref_gdn, out8)
            feed_in, res = add_rms(attn_out, x, post_ref, eps)
            g, u = ref_fp4(feed_in, gate_up).chunk(2, dim=-1)
            feed_out = ref_fp4(F.silu(g) * u, down)
            return res + feed_out, res, feed_out

        native_gate_inverse, native_gate_alpha = (c.c_float(gate_up[i].item()) for i in (3, 4))
        native_down_inverse, native_down_alpha = (c.c_float(down[i].item()) for i in (3, 4))
        parity = []
        if args.reference_dir:
            batch_dir = args.reference_dir / f"m{rows}"
            batch_dir.mkdir(parents=True, exist_ok=True)
        for step in range(8):
            ids = [(step + i * 3) % 8 for i in range(rows)]
            x = torch.cat([fixture("input", i) for i in ids])
            ref = reference()
            actual = native()
            if args.reference_dir:
                for label, tensor in zip(("input", "hidden", "residual"), (x, ref[2], ref[1]), strict=True):
                    words = tensor.contiguous().view(u8).cpu().numpy().tobytes()
                    (batch_dir / f"t{step}-{label}.bin").write_bytes(words)
            if rows == 1:
                for actual_ref, label in zip(ref, ("layer_output", "residual", "feed_forward_output"), strict=True):
                    torch.testing.assert_close(actual_ref, fixture(label, step), rtol=0, atol=0)
            for target, origin, label in zip(actual, ref, ("layer", "residual", "ffn"), strict=True):
                if not torch.equal(target.view(torch.int16), origin.view(torch.int16)):
                    different = (target != origin).count_nonzero().item()
                    raise RuntimeError(f"{label}, {rows} rows, step {step} has {different} differing BF16 values")
                delta = (target.float() - origin.float()).abs()
                measurement = dict(
                    step=step, name=label, rmse=delta.square().mean().sqrt().item(),
                    maxabs=delta.max().item(), exact=(target == origin).count_nonzero().item(),
                    count=target.numel(),
                    outside_tolerance=(delta > (origin.float().abs() * 0.0079 + 0.0002)).count_nonzero().item(),
                )
                parity.append(measurement)
        decoded = [x for x in parity if x["name"] == "layer"]
        print(json.dumps(dict(rows=rows, layer_mismatches=sum(x["count"] - x["exact"] for x in decoded),
                              layer_maxabs=max(x["maxabs"] for x in decoded),
                              outside=sum(x["outside_tolerance"] for x in decoded))), flush=True)
        paths = {"native": graph(native, 16), "reference": graph(reference, 16)}
        times = {k: [] for k in paths}
        for _ in range(6):
            for order in (paths, reversed(paths)):
                for label in order:
                    times[label].append(sample(paths[label], 16))
        row = dict(rows=rows, parity=parity, median_us={k: median(v) for k, v in times.items()}, samples=times)
        report.append(row)
        print(json.dumps(dict(rows=rows, median_us=row["median_us"])), flush=True)
    torch.cuda.synchronize()
    lib.qwen38_blas_destroy(blas)
    args.output.write_text(json.dumps(dict(
        checkpoint=cfg["checkpoint"], version=cfg["vllm"], layer=0, results=report), indent=2) + "\n")


if __name__ == "__main__":
    main()
