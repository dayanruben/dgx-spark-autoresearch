#!/usr/bin/env python3
"""One complete NVIDIA Qwen GDN transformer block against pinned operators."""
from pathlib import Path
import argparse
import ctypes as c
import hashlib
import json
from statistics import median
from bench_qwen38_gdn import require_spark
from bench_qwen38_gdn_prefill import PROMPT, load_prompt_embeddings, prefill_metadata, reference_prefill
from bench_qwen_fp8 import load_projection as fp8
from bench_qwen_nvfp4 import MODEL, ROWS, graph, load_projection as fp4, sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--prefill", action="store_true")
    p.add_argument("--prefix", type=int, choices=(0, 64), default=0)
    p.add_argument("--rows", type=int, nargs="+")
    p.add_argument("--repeats", type=int)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--reference-dir", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.prefill:
        sizes = args.rows or (17, 32, 64, 65, 128, 512, 2048)
        if any(not 1 <= rows <= 2048 for rows in sizes):
            p.error("prefill requires 1..=2048 rows")
    else:
        sizes = args.rows or ROWS
        if args.fixtures is None or args.prefix or any(rows not in ROWS for rows in sizes):
            p.error("decode requires fixtures and one of the recorded decode batch sizes")
    repeats = args.repeats if args.repeats is not None else (5 if args.prefill else 16)
    if repeats < 1:
        p.error("repeat count must be positive")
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
    if not args.prefill:
        cfg = json.loads((scope / "manifest.json").read_text())
        assert cfg["checkpoint"] == MODEL.resolve().name and cfg["vllm"] == vllm.__version__
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    bf16, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    device = "cuda"
    hidden, heads, dim, conv, ffn = 5120, 48, 128, 10240, 17408
    value = heads * dim
    library = args.library.resolve(strict=True)
    lib = c.CDLL(str(library))
    blas = c.c_void_p()
    if lib.qwen38_blas_create(c.byref(blas)):
        raise RuntimeError("cublasCreate failed")
    if args.prefill and lib.qwen38_configure_gdn_prefill():
        raise RuntimeError("unable to configure the native prompt recurrence")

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
    a_log = tensor("linear_attn.A_log")
    log = a_log.float()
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

    if args.prefill:
        seed = load_prompt_embeddings(index)
        prompt_rows = args.prefix + max(sizes) + 1
        prompt = seed.repeat((prompt_rows + len(seed) - 1) // len(seed), 1)[:prompt_rows]
        ref_weights = conv_weight, a_log, dt, norm_gate
        workspace = alloc((32 * 1024 * 1024,), u8)

    def ref_fp8(x, weights):
        _, w, ins, ws, _, _ = weights
        a, a_scale = ops.scaled_fp8_quant(x, scale=ins)
        return flashinfer_scaled_fp8_mm(a, w.t(), a_scale, ws, bf16)

    def ref_fp4(x, weights):
        _, w, scales, inverse, alpha, _, _ = weights
        act, a_scale = scaled_fp4_quant(x, inverse, backend="flashinfer-cutlass")
        return flashinfer_scaled_fp4_mm(act, w, a_scale, scales, alpha, bf16, backend="cutlass")

    def ref_decode(merged, gates, history, state, convolved, result, metadata):
        slots, offsets, accepted = metadata
        b, a = gates.chunk(2, dim=-1)
        causal_conv1d_update(
            merged[:, :conv], history, conv_weight, out=convolved, activation="silu",
            conv_state_indices=slots, validate_data=False,
        )
        ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=convolved, a=a, b=b, A_log=log, dt_bias=dt, state_indices=slots.view(-1, 1),
            cu_seqlens=offsets, num_accepted_tokens=accepted, state=state,
            output_gate=merged[:, conv:].view(-1, heads, dim), norm_weight=norm_gate,
            out=result.view(-1, heads, dim), scale=dim**-0.5, norm_eps=1e-6,
            output_gate_activation="silu",
        )

    if args.prefill:
        initial_history = torch.zeros((2, 3, conv), dtype=bf16, device=device)
        initial_state = torch.zeros((1, heads, dim, dim), dtype=f32, device=device)
        if args.prefix:
            n = rms(prompt[:args.prefix], pre_ref, 1e-6)
            merged = ref_fp8(n, in8)
            prefix_raw = alloc((args.prefix, heads, dim))
            reference_prefill(
                merged, F.linear(n, ba_weight), merged[:, conv:].reshape(-1, dim), ref_weights,
                prefill_metadata(args.prefix, merged.device, continuing=False),
                history=initial_history, initial_state=torch.zeros_like(initial_state),
                final_state=initial_state, raw=prefix_raw, out=torch.empty_like(prefix_raw),
            )
            if args.reference_dir:
                args.reference_dir.mkdir(parents=True, exist_ok=True)
                prefix_bytes = prompt[:args.prefix].contiguous().view(u8).cpu().numpy().tobytes()
                (args.reference_dir / f"prefix{args.prefix}-input.bin").write_bytes(prefix_bytes)

    report = []
    for rows in sizes:
        if args.prefill:
            x = prompt[args.prefix:args.prefix + rows]
            meta = prefill_metadata(rows, x.device, continuing=args.prefix > 0)
            hist = torch.empty_like(initial_history[1:2])
            ref_hist = torch.empty_like(initial_history)
            state = torch.empty_like(initial_state)
            ref_state = torch.empty_like(initial_state)
            q = alloc((rows, 16, dim))
            k = torch.empty_like(q)
            v = alloc((rows, heads, dim))
            decay = alloc((rows, heads), f32)
            beta = torch.empty_like(decay)
            raw = torch.empty_like(v)
        else:
            ref_slot = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
            ref_seq = torch.arange(rows + 1, dtype=torch.int32, device=device)
            accepted = torch.ones_like(ref_slot)
            hist = torch.zeros((rows, 3, conv), dtype=bf16, device=device)
            state = torch.zeros((rows, heads, dim, dim), dtype=f32, device=device)
            ref_hist = torch.zeros((rows + 1, 3, conv), dtype=bf16, device=device).transpose(1, 2)
            ref_state = torch.zeros((rows + 1, heads, dim, dim), dtype=f32, device=device)
            convolved = alloc((rows, conv))
            ref_conv = torch.empty_like(convolved)
        e4m3 = alloc((rows, value), u8)
        packed_act = alloc((rows, ffn // 2), u8)
        packed_scale = alloc((rows, ffn // 16), u8)
        normed = alloc((rows, hidden))
        residual = alloc((rows, hidden))
        qkvz = alloc((rows, conv + value))
        ba = alloc((rows, 2 * heads))
        gdn = alloc((rows, value))
        ref_gdn = torch.empty_like(gdn)
        projected = alloc((rows, hidden))
        gu = alloc((rows, 2 * ffn))
        mlp = alloc((rows, hidden))
        eps = 1e-6

        def manual_fp8(x, weights, dest):
            native, w, _, _, inverse, alpha = weights
            n, k = w.shape
            launch(lib.qwen38_fp8_quantize, ptr(x), ptr(e4m3), rows, k, inverse)
            launch(lib.qwen38_fp8_gemm, ptr(native), ptr(e4m3), ptr(dest), rows, n, k, alpha)

        def native(trace=False):
            residual.copy_(x)
            launch(lib.qwen38_gemma_norm, ptr(x), ptr(None), ptr(pre), ptr(normed), rows)
            if trace:
                pre_normalized = normed.clone()
            manual_fp8(normed, in8, qkvz)
            if args.prefill:
                launch(lib.qwen38_gdn_ba_prefill, blas, ptr(ba_weight), ptr(normed), ptr(ba), rows,
                       ptr(workspace), c.c_size_t(workspace.numel()))
                hist.copy_(initial_history[1:2])
                launch(lib.qwen38_gdn_prefill_prepare, ptr(qkvz), ptr(ba), ptr(conv_weight), ptr(log),
                       ptr(dt), ptr(hist), ptr(q), ptr(k), ptr(v), ptr(decay), ptr(beta), rows)
                launch(lib.qwen38_gdn_prefill_chunk, ptr(q), ptr(k), ptr(v), ptr(decay), ptr(beta),
                       ptr(initial_state), ptr(state), ptr(gdn), rows)
                launch(lib.qwen38_gdn_prefill_finish, ptr(qkvz), ptr(norm_gate), ptr(hist), ptr(gdn), rows)
            else:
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
            if trace:
                return dict(pre_norm=pre_normalized, qkvz=qkvz, ba=ba, gdn=gdn, state=state,
                            history=hist, attn=projected, post_norm=normed, residual=residual, ffn=mlp)
            return (residual, mlp) if args.prefill else (residual + mlp, residual, mlp)

        def reference(trace=False):
            n = rms(x, pre_ref, eps)
            merged = ref_fp8(n, in8)
            ref_ba = F.linear(n, ba_weight)
            if args.prefill:
                ref_hist[1:2].copy_(initial_history[1:2])
                reference_prefill(
                    merged, ref_ba, merged[:, conv:].reshape(-1, dim), ref_weights, meta,
                    history=ref_hist, initial_state=initial_state, final_state=ref_state,
                    raw=raw, out=ref_gdn,
                )
            else:
                ref_decode(merged, ref_ba, ref_hist, ref_state, ref_conv, ref_gdn,
                           (ref_slot, ref_seq, accepted))
            attn_out = ref_fp8(ref_gdn, out8)
            feed_in, res = add_rms(attn_out, x, post_ref, eps)
            g, u = ref_fp4(feed_in, gate_up).chunk(2, dim=-1)
            feed_out = ref_fp4(F.silu(g) * u, down)
            if trace:
                return dict(pre_norm=n, qkvz=merged, ba=ref_ba, gdn=ref_gdn, state=ref_state,
                            history=ref_hist[1:2], attn=attn_out, post_norm=feed_in, residual=res, ffn=feed_out)
            return (res, feed_out) if args.prefill else (res + feed_out, res, feed_out)

        native_gate_inverse, native_gate_alpha = (c.c_float(gate_up[i].item()) for i in (3, 4))
        native_down_inverse, native_down_alpha = (c.c_float(down[i].item()) for i in (3, 4))
        parity = []
        if args.reference_dir:
            directory = f"p{args.prefix}-m{rows}" if args.prefill else f"m{rows}"
            batch_dir = args.reference_dir / directory
            batch_dir.mkdir(parents=True, exist_ok=True)
        if args.prefill:
            ref = reference(trace=True)
            actual = native(trace=True)
            for label, target in ref.items():
                bits = torch.int32 if target.dtype == f32 else torch.int16
                differences = (actual[label].view(bits) != target.view(bits)).count_nonzero().item()
                parity.append(dict(name=label, count=target.numel(), different=differences))
            if any(stage["different"] for stage in parity):
                raise RuntimeError(f"{rows} prompt rows have differences: {parity}")
            if args.reference_dir:
                for label, tensor in (("input", x), ("hidden", ref["ffn"]), ("residual", ref["residual"])):
                    words = tensor.contiguous().view(u8).cpu().numpy().tobytes()
                    (batch_dir / f"t0-{label}.bin").write_bytes(words)
                if args.prefix == 0 and rows == 65:
                    next_x = prompt[rows:rows + 1]
                    n = rms(next_x, pre_ref, eps)
                    merged = ref_fp8(n, in8)
                    next_gdn = alloc((1, value))
                    pool = torch.cat((torch.zeros_like(ref_state), ref_state))
                    slots = torch.ones(1, dtype=torch.int32, device=device)
                    offsets = torch.arange(2, dtype=torch.int32, device=device)
                    ref_decode(merged, F.linear(n, ba_weight), ref_hist.transpose(1, 2), pool,
                               alloc((1, conv)), next_gdn, (slots, offsets, slots))
                    feed_in, next_residual = add_rms(ref_fp8(next_gdn, out8), next_x, post_ref, eps)
                    g, u = ref_fp4(feed_in, gate_up).chunk(2, dim=-1)
                    next_hidden = ref_fp4(F.silu(g) * u, down)
                    for label, tensor in (("input", next_x), ("hidden", next_hidden),
                                          ("residual", next_residual)):
                        words = tensor.contiguous().view(u8).cpu().numpy().tobytes()
                        (batch_dir / f"decode-{label}.bin").write_bytes(words)
        else:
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
        paths = {"native": graph(native, repeats), "reference": graph(reference, repeats)}
        times = {k: [] for k in paths}
        for _ in range(6):
            for order in (paths, reversed(paths)):
                for label in order:
                    times[label].append(sample(paths[label], repeats))
        row = dict(rows=rows, parity=parity, median_us={k: median(v) for k, v in times.items()}, samples=times)
        report.append(row)
        print(json.dumps(dict(rows=rows, median_us=row["median_us"],
                              parity=parity if args.prefill else None)), flush=True)
    torch.cuda.synchronize()
    lib.qwen38_blas_destroy(blas)
    args.output.write_text(json.dumps(dict(
        checkpoint=MODEL.resolve().name, version=vllm.__version__, layer=0,
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        mode="prefill" if args.prefill else "decode", repeats=repeats,
        prefix_rows=args.prefix, prompt=PROMPT if args.prefill else None, results=report,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
