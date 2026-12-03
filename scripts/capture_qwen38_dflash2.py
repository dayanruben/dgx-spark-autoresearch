"""Capture actual DFlash2 proposals and intermediate activations from pinned vLLM."""

import argparse
import functools
import inspect
import json
import os
from pathlib import Path

from bench_coding import build_shared_repo_context
from bench_qwen38_gdn import require_spark
from bench_qwen_nvfp4 import MODEL


DRAFT = Path("models/qwen38-dflash2")
TARGET_REV = "dbb8f445b3145f8a4c18ddc769f032d57d32867c"
DRAFT_REV = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
SPEC_TOKENS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 2097])
    parser.add_argument(
        "--operators", action="store_true", help="capture per-layer operands and cached FP8 bytes"
    )
    args = parser.parse_args()
    if any(not 1 <= n <= 4096 - 32 for n in args.lengths):
        parser.error("each fixture must fit in 4,096 tokens including generation")
    if MODEL.resolve().name != TARGET_REV or not DRAFT.is_symlink() or DRAFT.resolve().name != DRAFT_REV:
        parser.error("link the two pinned NVIDIA Sync snapshots under models/")
    require_spark()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention, DFlashQwen3ForCausalLM
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"target": TARGET_REV, "draft": DRAFT_REV, "vllm": vllm.__version__, "cases": []}
    case = None
    trace = None
    active_layer = None
    query_slots = None

    def record(name, tensor):
        assert trace is not None and name not in trace["tensors"], name
        raw = tensor.detach().contiguous().cpu()
        destination = out / trace["directory"]
        destination.mkdir(parents=True, exist_ok=True)
        file = f"{name}.bin"
        (destination / file).write_bytes(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
        trace["tensors"][name] = {"file": file, "shape": list(raw.shape), "dtype": str(raw.dtype)}

    def combine(original):
        @functools.wraps(original)
        def wrapped(self, hidden):
            value = original(self, hidden)
            if trace is not None:
                record("aux", hidden)
                record("context_hidden", value)
            return value
        return wrapped

    def model_forward(original):
        contract = inspect.signature(original)

        @functools.wraps(original)
        def wrapped(self, *pos, **kw):
            nonlocal query_slots
            if trace is not None and args.operators:
                query_slots = contract.bind(self, *pos, **kw).arguments["slot_mappings"]
            try:
                value = original(self, *pos, **kw)
            finally:
                query_slots = None
            if trace is not None:
                record("draft_hidden", value[:SPEC_TOKENS + 1])
            return value
        return wrapped

    def cache_rows(cache, slots):
        assert cache.ndim == 4 and cache.dtype == torch.uint8
        page = cache.shape[2]
        return cache[slots // page, :, slots % page]

    def decoder_layer(original):
        @functools.wraps(original)
        def wrapped(self, *pos, **kw):
            nonlocal active_layer
            if trace is None:
                return original(self, *pos, **kw)
            prefix = f"layer{len(trace['attention'])}"
            active_layer = self, prefix

            def capture(name):
                def hook(_module, _input, result):
                    if isinstance(result, tuple):
                        if name in ("input-norm", "middle-norm"):
                            record(f"{prefix}-{name}-residual", result[1])
                        result = result[0]
                    record(f"{prefix}-{name}", result)
                return hook

            outputs = {
                "input-norm": self.input_layernorm,
                "middle-norm": self.post_attention_layernorm,
                "attn-coefficients": self.attention_conv.kernel_projection,
                "mlp-coefficients": self.mlp_conv.kernel_projection,
                "qkv": self.self_attn.qkv_proj,
                "attn-projected": self.self_attn.o_proj,
                "gate-up": self.mlp.gate_up_proj,
                "activated": self.mlp.act_fn,
                "down": self.mlp.down_proj,
            }
            hooks = [module.register_forward_hook(capture(name)) for name, module in outputs.items()]
            try:
                return original(self, *pos, **kw)
            finally:
                active_layer = None
                for hook in hooks:
                    hook.remove()
        return wrapped

    def convolution(original):
        @functools.wraps(original)
        def wrapped(self, states, coefficients, side):
            value = original(self, states, coefficients, side)
            if active_layer is not None:
                layer, prefix = active_layer
                kind = "attn" if self is layer.attention_conv else "mlp"
                record(f"{prefix}-{kind}-conv-{side}", value)
            return value
        return wrapped

    def score(original):
        @functools.wraps(original)
        def wrapped(self, ids, unary, hidden):
            value = original(self, ids, unary, hidden)
            if trace is not None:
                record("candidate_ids", ids)
                record("unary", unary)
                record("edges", value)
            return value
        return wrapped

    def context(original):
        @functools.wraps(original)
        def wrapped(self, context_states, context_positions, context_slot_mapping=None):
            value = original(self, context_states, context_positions, context_slot_mapping)
            if trace is not None:
                record("context_positions", context_positions)
                per_layer = isinstance(context_slot_mapping, (tuple, list))
                record("context_slots", context_slot_mapping[0] if per_layer else context_slot_mapping)
                if args.operators:
                    for layer, attention_layer in enumerate(self.model._attn_layers):
                        slots = context_slot_mapping[layer] if per_layer else context_slot_mapping
                        valid = slots >= 0
                        record(f"layer{layer}-context-cache-positions", context_positions[valid])
                        record(f"layer{layer}-context-cache", cache_rows(attention_layer.kv_cache, slots[valid]))
            return value
        return wrapped

    def attention(original):
        @functools.wraps(original)
        def wrapped(self, positions, hidden_states):
            if trace is None:
                return original(self, positions, hidden_states)
            layer = len(trace["attention"])
            prefix = f"layer{layer}"
            backend = self.attn.impl.__class__.__name__
            cache = self.attn.kv_cache
            trace["attention"].append({"backend": backend, "cache_dtype": str(cache.dtype),
                                       "cache_shape": list(cache.shape), "cache_stride": list(cache.stride()),
                                       "window": self.sliding_window, "causal": self.causal})

            def arguments(_module, values):
                for key, value in zip(("query", "key", "value"), values, strict=True):
                    record(f"{prefix}-{key}", value)

            def result(_module, _values, value):
                record(f"{prefix}-attention", value)
                if args.operators:
                    slots = query_slots[self.attn.layer_name][:SPEC_TOKENS + 1]
                    assert torch.all(slots >= 0)
                    record(f"{prefix}-query-cache", cache_rows(cache, slots))

            before = self.attn.register_forward_pre_hook(arguments)
            after = self.attn.register_forward_hook(result)
            try:
                return original(self, positions, hidden_states)
            finally:
                before.remove()
                after.remove()
        return wrapped

    def propose(original):
        contract = inspect.signature(original)

        @functools.wraps(original)
        def wrapped(self, *pos, **kw):
            nonlocal trace
            if case is None or len(case["rounds"]) >= 2 or not isinstance(self, DFlash2Speculator):
                return original(self, *pos, **kw)
            call = contract.bind(self, *pos, **kw).arguments
            if call.get("dummy_run") or call.get("is_profile"):
                return original(self, *pos, **kw)
            batch = call["input_batch"]
            assert batch.num_reqs == 1
            trace = {"directory": f"p{case['prompt_tokens']}/round-{len(case['rounds'])}",
                     "attention": [], "tensors": {}}
            try:
                result = original(self, *pos, **kw)
                count = self.num_query_per_req
                record("query_ids", self.input_buffers.input_ids[:count])
                record("query_positions", self.input_buffers.positions[:count])
                record("sample_indices", self.sample_indices[:SPEC_TOKENS])
                record("proposals", result[0])
                trace["rejected"] = int(call["num_rejected"][0])
                case["rounds"].append(trace)
                print(f"Captured {trace['directory']}: {result[0].tolist()}", flush=True)
                return result
            finally:
                trace = None
        return wrapped

    DFlashQwen3ForCausalLM.combine_hidden_states = combine(DFlashQwen3ForCausalLM.combine_hidden_states)
    DFlashSpeculator._run_model = model_forward(DFlashSpeculator._run_model)
    DFlashQwen3ForCausalLM.precompute_and_store_context_kv = context(DFlashQwen3ForCausalLM.precompute_and_store_context_kv)
    DFlash2Speculator._score_candidates = score(DFlash2Speculator._score_candidates)
    DFlashQwen3Attention.forward = attention(DFlashQwen3Attention.forward)
    DFlashSpeculator.propose = propose(DFlashSpeculator.propose)
    if args.operators:
        from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlashGroupedConv

        DFlash2Qwen3DecoderLayer.forward = decoder_layer(DFlash2Qwen3DecoderLayer.forward)
        DFlashGroupedConv._convolve = convolution(DFlashGroupedConv._convolve)

    llm = vllm.LLM(model=str(MODEL), tokenizer=str(MODEL), trust_remote_code=True,
                   enforce_eager=True, language_model_only=True, kv_cache_dtype="fp8",
                   gpu_memory_utilization=0.55, max_model_len=4096, max_num_batched_tokens=4096,
                   max_num_seqs=1, enable_prefix_caching=False, disable_log_stats=True,
                   enable_flashinfer_autotune=False,
                   speculative_config={"method": "dflash", "model": str(DRAFT),
                                       "num_speculative_tokens": SPEC_TOKENS})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    params = vllm.SamplingParams(temperature=0, max_tokens=20, ignore_eos=True, seed=42)
    for length in args.lengths:
        prompt = build_shared_repo_context(f"dflash-fixture-{length}")
        ids = tokenizer.encode(prompt, add_special_tokens=False)[:length]
        assert len(ids) == length
        case = {"prompt_tokens": length, "prompt_ids": ids, "rounds": []}
        output = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        case["output_ids"] = list(output.outputs[0].token_ids)
        assert len(case["rounds"]) == 2, case["rounds"]
        manifest["cases"].append(case)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
