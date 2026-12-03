"""Capture NVIDIA Qwen decoder fixtures from pinned vLLM operators."""
import argparse
import hashlib
import json
from pathlib import Path

from bench_qwen38_gdn import require_spark
from bench_qwen_fp8 import load_projection as load_fp8
from bench_qwen_nvfp4 import MODEL, UUID, load_projection as load_fp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(4, 64), default=4)
    parser.add_argument("--steps", type=int, default=24)
    options = parser.parse_args()
    require_spark()
    import torch
    import torch.nn.functional as F
    import vllm
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from vllm import _custom_ops as ops, ir
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm, pad_nvfp4_weight_for_cutlass, scaled_fp4_quant, swizzle_blockscale,
    )
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    dtype, fp8 = torch.bfloat16, torch.float8_e4m3fn
    out = options.output
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads((MODEL / "config.json").read_text())["text_config"]
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    tokens = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    message = (
        "In Rust, write a function that sums a slice of i64 values. Include an example test "
        "that covers an empty slice, negative values, and the upper bound, and explain how to handle overflow."
    )
    token_ids = tokens.apply_chat_template([{"role": "user", "content": message}], tokenize=True,
                                             return_dict=False, add_generation_prompt=True)[:options.steps]
    assert 1 <= options.steps and len(token_ids) == options.steps
    eps = model["rms_norm_eps"]
    q_heads, kv_heads, dim = model["num_attention_heads"], model["num_key_value_heads"], model["head_dim"]
    g_heads, g_dim = model["linear_num_value_heads"], model["linear_key_head_dim"]
    gv = model["linear_value_head_dim"]
    conv_dim = g_heads * gv + 2 * model["linear_num_key_heads"] * g_dim
    rms = ir.ops.rms_norm.impls["native"].impl_fn
    add_rms = ir.ops.fused_add_rms_norm.impls["native"].impl_fn
    ones = torch.ones(1, dtype=torch.float32, device="cuda")
    slot = torch.ones(1, dtype=torch.int32, device="cuda")
    seqlens = torch.arange(2, dtype=torch.int32, device="cuda")
    workspace = torch.zeros(64 * 1024**2, dtype=torch.uint8, device="cuda")

    def weight(name, token=None):
        with safe_open(MODEL / index[name], framework="pt", device="cpu") as shard:
            if token is None:
                return shard.get_tensor(name).cuda()
            return shard.get_slice(name)[token:token+1].cuda()

    def project8(prefix, parts):
        _, _, w, sa, sb, _ = load_fp8(index, prefix, parts)
        def mm(x):
            xq, scale = ops.scaled_fp8_quant(x, scale=sa)
            return flashinfer_scaled_fp8_mm(xq, w.t(), scale, sb, dtype)
        return mm

    def project4(w, sw, sa, scale_w):
        packed, padding = pad_nvfp4_weight_for_cutlass(w)
        assert padding == 0
        sf = swizzle_blockscale(sw)
        inv, alpha = sa.reciprocal(), sa * scale_w
        def mm(x):
            xq, scale = scaled_fp4_quant(x, inv, backend="flashinfer-cutlass")
            return flashinfer_scaled_fp4_mm(xq, packed, scale, sf, alpha, dtype, backend="cutlass")
        return mm

    def block(layer):
        name = f"model.language_model.layers.{layer}"
        pre = weight(f"{name}.input_layernorm.weight").float() + 1
        post = weight(f"{name}.post_attention_layernorm.weight").float() + 1
        gate, up, down = (load_fp4(index, f"{name}.mlp.{part}_proj") for part in ("gate","up","down"))
        act = project4(
            torch.cat((gate[0], up[0])),
            torch.cat((gate[1].view(torch.uint8), up[1].view(torch.uint8))).view(fp8),
            torch.maximum(gate[2], up[2]), torch.maximum(gate[3], up[3]),
        )
        feed_out = project4(*down)

        if (layer + 1) % 4:
            prefix = f"{name}.linear_attn"
            qkvz = project8(prefix, ("in_proj_qkv", "in_proj_z"))
            out_proj = project8(prefix, ("out_proj",))
            bw = torch.cat([weight(f"{prefix}.in_proj_{p}.weight") for p in ("b","a")])
            cw = weight(f"{prefix}.conv1d.weight").squeeze(1)
            a_log = weight(f"{prefix}.A_log").float()
            dt = weight(f"{prefix}.dt_bias")
            g_norm = weight(f"{prefix}.norm.weight")
            hist = torch.zeros((2, 3, conv_dim), device="cuda", dtype=dtype).transpose(1,2)
            state = torch.zeros((2, g_heads, gv, g_dim), device="cuda", dtype=torch.float32)

            def attend(x, step):
                h = qkvz(x)
                qkv, z = h.split((conv_dim, g_heads * gv), dim=-1)
                conv = causal_conv1d_update(qkv.clone(), hist, cw, activation="silu",
                                            conv_state_indices=slot, validate_data=False)
                b, a = F.linear(x, bw).chunk(2, dim=-1)
                y = ops.fused_gdn_decode_post_conv_mtp(
                    mixed_qkv=conv, a=a, b=b, A_log=a_log, dt_bias=dt, state_indices=slot.view(1,1),
                    cu_seqlens=seqlens, num_accepted_tokens=slot, state=state,
                    output_gate=z.reshape(1, g_heads, gv), norm_weight=g_norm,
                    scale=g_dim**-0.5, norm_eps=eps, output_gate_activation="silu",
                )
                return out_proj(y.reshape(1, g_heads * gv)), {}
        else:
            prefix = f"{name}.self_attn"
            project = project8(prefix, ("q_proj", "k_proj", "v_proj"))
            out_proj = project8(prefix, ("o_proj",))
            q_norm = weight(f"{prefix}.q_norm.weight").float() + 1
            k_norm = weight(f"{prefix}.k_norm.weight").float() + 1
            rope = get_rope(dim, model["max_position_embeddings"], rope_parameters=model["rope_parameters"],
                            dtype=dtype).cuda()
            page = 16
            pages = (len(token_ids) + page - 1) // page
            kv = torch.zeros((pages + 1, kv_heads, page, 2 * dim), device="cuda", dtype=fp8)
            k_cache, v_cache = kv.split(dim, dim=-1)

            def attend(x, step):
                h = project(x)
                raw_q, raw_k, raw_v = h.split((2*q_heads*dim, kv_heads*dim, kv_heads*dim), dim=-1)
                q, g = raw_q.reshape(1, q_heads, 2 * dim).chunk(2, dim=-1)
                q = rms(q.contiguous(), q_norm, eps).view(1, q_heads*dim)
                k = rms(raw_k.view(1, kv_heads, dim), k_norm, eps).view(1, kv_heads*dim)
                pos = torch.full((3,1), step, dtype=torch.int64, device="cuda")
                q, k = rope(pos, q, k)
                q, k = q.view(1, q_heads, dim), k.view(1, kv_heads, dim)
                v = raw_v.view(1, kv_heads, dim)
                write_slot = torch.tensor([page + step], dtype=torch.int64, device="cuda")
                torch.ops._C_cache_ops.reshape_and_cache_flash(
                    k, v, k_cache.transpose(1,2), v_cache.transpose(1,2), write_slot, "fp8", ones, ones,
                )
                length = torch.tensor([step + 1], dtype=torch.int32, device="cuda")
                table = torch.arange(1, pages + 1, dtype=torch.int32, device="cuda").view(1, pages)
                y = trtllm_batch_decode_with_kv_cache(
                    q, (k_cache, v_cache), workspace, table, length, len(token_ids),
                    bmm1_scale=dim**-0.5, bmm2_scale=1.0, out_dtype=dtype, kv_layout="HND",
                    backend="xqa", q_len_per_req=1,
                )
                gated = y * torch.sigmoid(g)
                entry = dict(qkv=h, q=q, k=k, v=v, attn=y, gate=g, gated=gated)
                return out_proj(gated.reshape(1, -1)), entry

        def run(h, r, step):
            if r is None:
                n, r = rms(h, pre, eps), h
            else:
                n, r = add_rms(h, r, pre, eps)
            y, stages = attend(n, step)
            m, r = add_rms(y, r, post, eps)
            g, u = act(m).chunk(2, dim=-1)
            f = feed_out(F.silu(g) * u)
            stages.update(normed=n, attention_projection=y, feed_forward_input=m, hidden=f, residual=r)
            return f, r, stages
        return run

    config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=['all']))
    with set_current_vllm_config(config):
        layers = [block(i) for i in range(options.layers)]
        if options.layers == 64:
            head = project4(*load_fp4(index, "lm_head"))
            final_norm = weight("model.language_model.norm.weight").float() + 1
    written = []

    def dump(value, filename):
        assert torch.isfinite(value).all().item()
        data = value.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        (out / filename).write_bytes(data)
        return dict(shape=list(value.shape), dtype=str(value.dtype), file=filename,
                    sha256=hashlib.sha256(data).hexdigest())

    for step, token in enumerate(token_ids):
        embedding = weight("model.language_model.embed_tokens.weight", token)
        h, r = embedding, None
        prefix = {}
        for idx, layer in enumerate(layers):
            old_h, old_r = h, r
            h, r, stages = layer(h, r, step)
            if options.layers == 64 or idx < 3:
                prefix.update({f"layer{idx}_hidden": h, f"layer{idx}_residual": r})
            if options.layers == 4 and idx == 3:
                stages.update(
                    embedding=embedding, input_hidden=old_h, input_residual=old_r, summed=h + r,
                )
                stages.update(prefix)
        if options.layers == 64:
            normalized, _ = add_rms(h, r, final_norm, eps)
            stages = dict(embedding=embedding, normalized=normalized, logits=head(normalized), **prefix)
        tensors = {name: dump(value, f"t{step}-{name}.bin") for name, value in stages.items()}
        written.append(dict(token=token, position=step, tensors=tensors))
    (out / "manifest.json").write_text(json.dumps(dict(
        checkpoint=MODEL.resolve().name, vllm=vllm.__version__, gpu=UUID,
        layer=options.layers - 1, prefixes=written,
        attention="FlashInfer XQA, BF16 query and E4M3 KV, 16-token pages",
    ), indent=2) + "\n")
    print(f"Captured {len(written)} positions through {options.layers} layers", flush=True)

if __name__ == "__main__":
    main()
