"""Capture NVIDIA Qwen decoder fixtures from pinned vLLM operators."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from bench_coding import build_shared_repo_context
from bench_qwen38_gdn import require_spark
from bench_qwen38_gdn_prefill import prefill_metadata, reference_prefill
from bench_qwen_fp8 import load_projection as load_fp8
from bench_qwen_nvfp4 import MODEL, UUID, load_projection as load_fp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(4, 64), default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--prefill", nargs="+", metavar="CHUNK[+CHUNK...]",
                        help="capture prefill and decode for each prompt chunk schedule")
    parser.add_argument("--samples", type=int, default=8, help="warm prefill timing samples")
    options = parser.parse_args()
    cases = [list(map(int, value.split("+"))) for value in options.prefill or []]
    if cases and (options.layers != 64 or options.samples < 1 or
                  any(not 1 <= count <= 2048 for case in cases for count in case)):
        parser.error("prefill requires 64 layers, 1–2,048 tokens per chunk, and positive samples")
    require_spark()
    import torch
    import torch.nn.functional as F
    import vllm
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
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
    messages = [{"role": "user", "content": message}]
    handoff = 3
    high_water = max(sum(case) for case in cases) + handoff if cases else options.steps
    if cases:
        messages.insert(0, {"role": "system", "content": build_shared_repo_context("prefill")})
    token_ids = tokens.apply_chat_template(
        messages, tokenize=True, return_dict=False, add_generation_prompt=True,
        **({"enable_thinking": False} if cases else {}),
    )[:high_water]
    if not 1 <= high_water <= model["max_position_embeddings"] or len(token_ids) != high_water:
        parser.error(f"the coding prompt supplies {len(token_ids)} of {high_water} requested tokens")
    eps = model["rms_norm_eps"]
    q_heads, kv_heads, dim = model["num_attention_heads"], model["num_key_value_heads"], model["head_dim"]
    g_heads, g_dim = model["linear_num_value_heads"], model["linear_key_head_dim"]
    gv = model["linear_value_head_dim"]
    conv_dim = g_heads * gv + 2 * model["linear_num_key_heads"] * g_dim
    rms = ir.ops.rms_norm.impls["native"].impl_fn
    add_rms = ir.ops.fused_add_rms_norm.impls["native"].impl_fn
    ones = torch.ones(1, dtype=torch.float32, device="cuda")
    slot = torch.ones(1, dtype=torch.int32, device="cuda")
    state_slot = slot.to(torch.int64)
    seqlens = torch.arange(2, dtype=torch.int32, device="cuda")
    decode_workspace = torch.zeros(64 * 1024**2, dtype=torch.uint8, device="cuda")
    page = 16
    pages = (high_water + page - 1) // page
    table = torch.arange(1, pages + 1, dtype=torch.int32, device="cuda").view(1, pages)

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
            a_log = weight(f"{prefix}.A_log")
            a_log_f32 = a_log.float()
            dt = weight(f"{prefix}.dt_bias")
            g_norm = weight(f"{prefix}.norm.weight")
            hist = torch.zeros((2, 3, conv_dim), device="cuda", dtype=dtype)
            state = torch.zeros((2, g_heads, gv, g_dim), device="cuda", dtype=torch.float32)

            def attend(x, step, prompt):
                h = qkvz(x)
                qkv, z = h.split((conv_dim, g_heads * gv), dim=-1)
                ba = F.linear(x, bw)
                rows = x.shape[0]
                if prompt is not None:
                    _, _, metadata = prompt
                    initial = state.index_select(0, state_slot)
                    if step == 0:
                        initial.zero_()
                    final = torch.empty_like(initial)
                    raw = torch.empty((rows, g_heads, gv), dtype=dtype, device=x.device)
                    y = torch.empty_like(raw)
                    reference_prefill(h, ba, z.reshape(-1, gv), (cw, a_log, dt, g_norm), metadata,
                                      history=hist, initial_state=initial, final_state=final, raw=raw, out=y)
                    state.index_copy_(0, state_slot, final)
                else:
                    b, a = ba.chunk(2, dim=-1)
                    conv = causal_conv1d_update(qkv.clone(), hist.transpose(1, 2), cw, activation="silu",
                                                conv_state_indices=slot, validate_data=False)
                    y = ops.fused_gdn_decode_post_conv_mtp(
                        mixed_qkv=conv, a=a, b=b, A_log=a_log_f32, dt_bias=dt, state_indices=slot.view(1,1),
                        cu_seqlens=seqlens, num_accepted_tokens=slot, state=state,
                        output_gate=z.reshape(1, g_heads, gv), norm_weight=g_norm,
                        scale=g_dim**-0.5, norm_eps=eps, output_gate_activation="silu",
                    )
                return out_proj(y.reshape(rows, g_heads * gv)), {}
        else:
            prefix = f"{name}.self_attn"
            project = project8(prefix, ("q_proj", "k_proj", "v_proj"))
            out_proj = project8(prefix, ("o_proj",))
            q_norm = weight(f"{prefix}.q_norm.weight").float() + 1
            k_norm = weight(f"{prefix}.k_norm.weight").float() + 1
            rope = get_rope(dim, model["max_position_embeddings"], rope_parameters=model["rope_parameters"],
                            dtype=dtype).cuda()
            kv = torch.zeros((pages + 1, kv_heads, page, 2 * dim), device="cuda", dtype=fp8)
            k_cache, v_cache = kv.split(dim, dim=-1)

            def attend(x, step, prompt):
                rows = x.shape[0]
                h = project(x)
                raw_q, raw_k, raw_v = h.split((2*q_heads*dim, kv_heads*dim, kv_heads*dim), dim=-1)
                q, g = raw_q.reshape(rows, q_heads, 2 * dim).chunk(2, dim=-1)
                q = rms(q.contiguous(), q_norm, eps).view(rows, q_heads*dim)
                k = rms(raw_k.view(rows, kv_heads, dim), k_norm, eps).view(rows, kv_heads*dim)
                if prompt is None:
                    pos = torch.full((3,1), step, dtype=torch.int64, device="cuda")
                    write_slot = torch.tensor([page + step], dtype=torch.int64, device="cuda")
                else:
                    pos, _, _ = prompt
                    write_slot = pos[0] + page
                q, k = rope(pos, q, k)
                q, k = q.view(rows, q_heads, dim), k.view(rows, kv_heads, dim)
                v = raw_v.view(rows, kv_heads, dim)
                torch.ops._C_cache_ops.reshape_and_cache_flash(
                    k, v, k_cache.transpose(1,2), v_cache.transpose(1,2), write_slot, "fp8", ones, ones,
                )
                if prompt is None:
                    length = torch.tensor([step + 1], dtype=torch.int32, device="cuda")
                    y = trtllm_batch_decode_with_kv_cache(
                        q, (k_cache, v_cache), decode_workspace, table, length, high_water,
                        bmm1_scale=dim**-0.5, bmm2_scale=1.0, out_dtype=dtype, kv_layout="HND",
                        backend="xqa", q_len_per_req=1,
                    )
                else:
                    _, wrapper, _ = prompt
                    y = wrapper.run(q, (k_cache, v_cache), q_scale=1., k_scale=1., v_scale=1.)
                gated = y * torch.sigmoid(g)
                entry = dict(qkv=h, q=q, k=k, v=v, attn=y, gate=g, gated=gated)
                return out_proj(gated.reshape(rows, -1)), entry

        def run(h, r, step, prompt=None):
            if r is None:
                n, r = rms(h, pre, eps), h
            else:
                n, r = add_rms(h, r, pre, eps)
            y, stages = attend(n, step, prompt)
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

    if cases:
        # FA2's split-KV partials must not overwrite the XQA synchronization scratch.
        prefill_workspace = torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda")

        def plan(begin, rows):
            length = begin + rows
            pages_in_use = (length + page - 1) // page
            wrapper = BatchPrefillWithPagedKVCacheWrapper(prefill_workspace, "HND", backend="auto")
            wrapper.plan(
                qo_indptr=torch.tensor([0, rows], dtype=torch.int32),
                paged_kv_indptr=torch.tensor([0, pages_in_use], dtype=torch.int32),
                paged_kv_indices=table[0, :pages_in_use],
                paged_kv_last_page_len=torch.tensor([(length - 1) % page + 1], dtype=torch.int32),
                seq_lens=torch.tensor([length], dtype=torch.int32),
                num_qo_heads=q_heads, num_kv_heads=kv_heads, head_dim_qk=dim, page_size=page,
                causal=True, sm_scale=dim**-0.5,
                q_data_type=dtype, kv_data_type=fp8, o_data_type=dtype,
            )
            assert wrapper._backend == "fa2"
            positions = torch.arange(begin, length, dtype=torch.int64, device="cuda").expand(3, -1).contiguous()
            return positions, wrapper, prefill_metadata(rows, "cuda", continuing=begin > 0)

        embeddings = weight("model.language_model.embed_tokens.weight")
        ids = torch.tensor(token_ids, dtype=torch.long, device="cuda")

        def run_chunk(begin, rows, prompt, *, score, trace=None):
            h, r = embeddings[ids[begin:begin + rows]], None
            for i, layer in enumerate(layers):
                h, r, _ = layer(h, r, begin, prompt)
                if trace is not None:
                    dump(h[-1:], f"{trace}-layer{i}-hidden.bin")
                    dump(r[-1:], f"{trace}-layer{i}-residual.bin")
            if score:
                normalized, _ = add_rms(h, r, final_norm, eps)
                if trace is not None:
                    dump(normalized[-1:], f"{trace}-normalized.bin")
                return head(normalized[-1:])
            return None

        results = []
        for chunks in cases:
            tag = "+".join(map(str, chunks))
            prepared = []
            begin = 0
            for rows in chunks:
                prepared.append((begin, rows, plan(begin, rows)))
                begin += rows
            prefix_chunks, last = prepared[:-1], prepared[-1]

            def prepare_prefix():
                for chunk in prefix_chunks:
                    run_chunk(*chunk, score=False)
                torch.cuda.synchronize()

            prepare_prefix()
            expected = run_chunk(*last, score=True, trace=f"p{tag}")
            logit_file = dump(expected, f"p{tag}-logits.bin")["file"]
            expected_decode = [
                run_chunk(step, 1, None, score=True) for step in range(begin, begin + handoff)
            ]
            prepare_prefix()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                replayed = run_chunk(*last, score=True)
            times = []
            for i in range(options.samples + 1):
                prepare_prefix()
                now = perf_counter()
                captured.replay()
                torch.cuda.synchronize()
                if i != 0:
                    times.append((perf_counter() - now) * 1000)
            assert torch.equal(replayed, expected), tag
            decode_files = []
            for step in range(begin, begin + handoff):
                logits = run_chunk(step, 1, None, score=True)
                assert torch.equal(logits, expected_decode[step - begin]), (tag, step)
                decode_files.append(dump(logits, f"p{tag}-d{step - begin}-logits.bin")["file"])
            row = dict(chunks=chunks, tokens=token_ids[:begin], handoff=token_ids[begin:begin + handoff],
                       logits=logit_file, decode_logits=decode_files, samples_ms=times, median_ms=median(times),
                       layer_trace=f"p{tag}")
            results.append(row)
            print(f"Prompt schedule {tag} took {row['median_ms']:.2f} ms for the final chunk", flush=True)
        (out / "manifest.json").write_text(json.dumps(dict(
            checkpoint=MODEL.resolve().name, vllm=vllm.__version__, layers=options.layers,
            gpu=UUID, cases=results, context=high_water,
            mode="vLLM operators, warm CUDA graph, one prompt slot",
        ), indent=2) + "\n")
        return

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
