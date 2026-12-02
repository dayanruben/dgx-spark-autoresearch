#!/usr/bin/env python3
"""Capture a stateful retained-Qwen decoder layer with the pinned vLLM operators."""

import argparse
import hashlib
import json
from pathlib import Path

from bench_qwen_fp8 import load_projection as load_fp8
from bench_qwen38_gdn import require_spark
from bench_qwen_nvfp4 import MODEL, UUID, load_projection as load_fp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_spark()

    import torch
    import torch.nn.functional as F
    import vllm
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from vllm import _custom_ops as ops, ir
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm, pad_nvfp4_weight_for_cutlass, scaled_fp4_quant,
        swizzle_blockscale,
    )
    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("CUDA did not select the fixed Spark")
    torch.set_num_threads(2)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((MODEL / "config.json").read_text())["text_config"]
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    layer = "model.language_model.layers.0"
    attn = f"{layer}.linear_attn"
    dim = cfg["hidden_size"]
    heads = cfg["linear_num_value_heads"]
    dv, dk = cfg["linear_value_head_dim"], cfg["linear_key_head_dim"]
    conv_dim = heads * dv + 2 * cfg["linear_num_key_heads"] * dk
    eps = cfg["rms_norm_eps"]

    def weight(name):
        with safe_open(MODEL / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    def embed(token):
        name = "model.language_model.embed_tokens.weight"
        with safe_open(MODEL / index[name], framework="pt", device="cpu") as f:
            return f.get_slice(name)[token:token+1].cuda()

    def fp8_projection(names):
        _, _, w, input_scale, weight_scale, _ = load_fp8(index, attn, names)

        def project(x):
            a, scale = ops.scaled_fp8_quant(x, scale=input_scale)
            return flashinfer_scaled_fp8_mm(a, w.t(), scale, weight_scale, torch.bfloat16)

        return project

    def fp4_projection(w, scales, ins, ws):
        b, padding = pad_nvfp4_weight_for_cutlass(w)
        if padding:
            raise ValueError("unexpected reference padding")
        input_inverse = ins.reciprocal()
        weight_scales = swizzle_blockscale(scales)
        alpha = ins * ws

        def project(x):
            a, sa = scaled_fp4_quant(x, input_inverse, backend="flashinfer-cutlass")
            return flashinfer_scaled_fp4_mm(a, b, sa, weight_scales, alpha, torch.bfloat16, backend="cutlass")

        return project

    pre_norm = weight(f"{layer}.input_layernorm.weight").float() + 1
    post_norm = weight(f"{layer}.post_attention_layernorm.weight").float() + 1
    qkvz = fp8_projection(("in_proj_qkv", "in_proj_z"))
    proj_out = fp8_projection(("out_proj",))
    ba_weight = torch.cat([weight(f"{attn}.in_proj_{part}.weight") for part in ("b", "a")])
    conv_weights = weight(f"{attn}.conv1d.weight").squeeze(1)
    a_log = weight(f"{attn}.A_log").float()
    dt = weight(f"{attn}.dt_bias")
    gated_weight = weight(f"{attn}.norm.weight")
    gate = load_fp4(index, f"{layer}.mlp.gate_proj")
    up = load_fp4(index, f"{layer}.mlp.up_proj")
    gate_up = fp4_projection(
        torch.cat((gate[0], up[0])), torch.cat((gate[1].view(torch.uint8), up[1].view(torch.uint8))).view(torch.float8_e4m3fn),
        torch.maximum(gate[2], up[2]), torch.maximum(gate[3], up[3]),
    )
    down = fp4_projection(*load_fp4(index, f"{layer}.mlp.down_proj"))
    conv_state = torch.zeros((2, cfg["linear_conv_kernel_dim"] - 1, conv_dim), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    recurrent = torch.zeros((2, heads, dv, dk), device="cuda", dtype=torch.float32)
    slot = torch.tensor([1], device="cuda", dtype=torch.int32)
    indptr = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    accepted = torch.ones_like(slot)

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": "In Rust, write a function that sums a slice of i64 values."}]
    tokens = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)[:8]
    rms = ir.ops.rms_norm.impls["native"].impl_fn
    add_rms = ir.ops.fused_add_rms_norm.impls["native"].impl_fn
    emitted = []

    def dump(name, tensor):
        data = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        path = output / f"{name}.bin"
        path.write_bytes(data)
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"{name} contained nonfinite values")
        return dict(file=path.name, shape=list(tensor.shape), dtype=str(tensor.dtype),
                    sha256=hashlib.sha256(data).hexdigest())

    for step, token in enumerate(tokens):
        x = embed(token)
        normed = rms(x, pre_norm, eps).contiguous()
        projected = qkvz(normed)
        mixed, z = projected.split((conv_dim, heads * dv), dim=-1)
        convolved = causal_conv1d_update(
            mixed.clone(), conv_state, conv_weights, activation="silu",
            conv_state_indices=slot, validate_data=False,
        )
        b, a = F.linear(normed, ba_weight).chunk(2, dim=-1)
        attn_out = ops.fused_gdn_decode_post_conv_mtp(
            mixed_qkv=convolved, a=a, b=b, A_log=a_log, dt_bias=dt, state_indices=slot.view(1, 1),
            cu_seqlens=indptr, num_accepted_tokens=accepted, state=recurrent,
            output_gate=z.reshape(1, heads, dv), norm_weight=gated_weight,
            scale=dk**-0.5, norm_eps=eps, output_gate_activation="silu",
        )
        extra = proj_out(attn_out.reshape(1, heads * dv))
        feed_in, residual = add_rms(extra, x, post_norm, eps)
        g, u = gate_up(feed_in.contiguous()).chunk(2, dim=-1)
        ffn = down(F.silu(g) * u)
        emitted.append(dict(
            position=step, token=token,
            tensors={name: dump(f"t{step}-{name}", value) for name, value in (
                ("input", x), ("normed", normed), ("qkvz", projected), ("convolved", convolved),
                ("a", a), ("b", b), ("attention", attn_out), ("projected_attention", extra),
                ("feed_forward_input", feed_in), ("residual", residual), ("feed_forward_output", ffn),
                ("layer_output", residual + ffn),
            )},
        ))
    if not torch.count_nonzero(conv_state[1]).item() or not torch.count_nonzero(recurrent[1]).item():
        raise RuntimeError("no recurrent or convolution state was updated")
    receipt = dict(
        checkpoint=MODEL.resolve().name, vllm=vllm.__version__, gpu=UUID,
        layer=0, mode="sequential decode of eight prompt tokens from cold GDN state",
        positions=emitted, conv_state=dump("final-conv-state", conv_state[1]),
        recurrent_state=dump("final-recurrent-state", recurrent[1]),
    )
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(tokens=tokens, steps=len(emitted), state=receipt["recurrent_state"])), flush=True)


if __name__ == "__main__":
    main()
