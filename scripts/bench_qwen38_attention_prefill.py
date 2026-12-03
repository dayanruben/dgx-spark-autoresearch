"""Compare BF16 Qwen prompt attention over the same E4M3 pages."""

import argparse
import ctypes as c
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median

from bench_qwen38_gdn import require_spark
from bench_qwen_nvfp4 import MODEL, graph, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["17:0", "64:0", "128:0", "512:0", "2048:0",
                                                       "65:64", "64:8192", "512:8192", "2:32768"])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    if args.require_exact and not args.library:
        parser.error("--require-exact needs a native library")
    if args.reference_dir and (not args.prepare or args.random):
        parser.error("Rust fixtures require --prepare and the real input trace")
    require_spark()

    import torch
    import vllm
    import flashinfer

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    device = "cuda"
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    man = json.loads((args.fixtures / "manifest.json").read_text())
    assert man["vllm"] == vllm.__version__ and man["checkpoint"] == MODEL.resolve().name
    q_heads, kv_heads, page, dim = 24, 4, 16, 256
    width = q_heads * dim
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    if args.library:
        lib = c.CDLL(str(args.library.resolve(strict=True)))
        ptr, integer = c.c_void_p, c.c_int
        lib.qwen38_paged_prefill.argtypes = [
            ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
            integer, integer, integer, integer, ptr,
        ]
        if status := lib.qwen38_configure_paged_prefill():
            raise RuntimeError(f"native prefill configuration failed with CUDA status {status}")
        lib.qwen38_prepare_attention_prefill.argtypes = [
            ptr, ptr, ptr, ptr, ptr, integer, ptr, ptr, ptr, ptr, integer, ptr,
        ]
        lib.qwen38_attention_rope.argtypes = [ptr, integer, ptr]

    def read_all(name):
        tensors = []
        for entry in man["prefixes"]:
            info = entry["tensors"][name]
            raw = bytearray((args.fixtures / info["file"]).read_bytes())
            assert info["dtype"] == "torch.bfloat16"
            tensors.append(torch.frombuffer(raw, dtype=bf16).view(info["shape"]))
        return torch.cat(tensors).cuda()

    base_q, base_k, base_v, base_gate = (read_all(name) for name in ("q", "k", "v", "gate"))
    ones = torch.ones(1, dtype=torch.float32, device=device)
    key_width = kv_heads * dim
    if args.prepare:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from safetensors import safe_open
        from vllm import ir
        from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding import get_rope

        weights = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        model = json.loads((MODEL / "config.json").read_text())["text_config"]
        base_qkv = read_all("qkv")

        def read_weight(part):
            key = f"model.language_model.layers.3.self_attn.{part}_norm.weight"
            with safe_open(MODEL / weights[key], framework="pt", device="cpu") as shard:
                return shard.get_tensor(key).cuda()

        q_weight, k_weight = read_weight("q"), read_weight("k")
        q_norm, k_norm = q_weight.float() + 1, k_weight.float() + 1
        eps = model["rms_norm_eps"]
        rms = ir.ops.rms_norm.impls["native"].impl_fn
        context = model["max_position_embeddings"]
        config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
        with set_current_vllm_config(config):
            ref_rope = get_rope(dim, context, rope_parameters=model["rope_parameters"], dtype=bf16).cuda()

        def prepare(qkv, positions):
            count = qkv.shape[0]
            raw_q, raw_k, raw_v = qkv.split((2 * width, key_width, key_width), dim=-1)
            query, gate = raw_q.reshape(count, q_heads, 2 * dim).chunk(2, dim=-1)
            query = rms(query.contiguous(), q_norm, eps).view(count, width)
            key = rms(raw_k.view(count, kv_heads, dim), k_norm, eps).view(count, key_width)
            query, key = ref_rope(positions, query, key)
            return (query.view(count, q_heads, dim), key.view(count, kv_heads, dim),
                    raw_v.view(count, kv_heads, dim), gate.sigmoid())

        if args.library:
            native_rope = torch.empty((context, 64), dtype=bf16, device=device)
            status = lib.qwen38_attention_rope(native_rope.data_ptr(), context,
                                               torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"native rotary setup failed with CUDA status {status}")

    def cache_write(key, value, dst, slots):
        kc, vc = dst.split(dim, dim=-1)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key, value, kc.transpose(1, 2), vc.transpose(1, 2), slots, "fp8", ones, ones,
        )

    def parity_counts(a, b):
        bits = torch.uint8 if a.dtype == fp8 else torch.int16
        assert a.shape == b.shape and a.dtype == b.dtype
        diff = a.view(bits) != b.view(bits)
        delta = (a.float() - b.float()).abs()
        return dict(words=a.numel(), different=int(diff.sum()), max_abs=float(delta.max()),
                    rmse=float(delta.square().mean().sqrt()),
                    outside=int((delta > (0.008 * b.float().abs() + 1e-5)).sum()))

    fixtures = []
    report = dict(
        checkpoint=man["checkpoint"], vllm=vllm.__version__, flashinfer=flashinfer.__version__,
        cache_dtype="float8_e4m3fn", query_dtype="bfloat16", page_tokens=page, head_dim=dim,
        prompt_fixture_tokens=len(base_q), random=args.random, prepared=args.prepare, results=[],
        library_sha256=sha256(args.library.read_bytes()).hexdigest() if args.library else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        rows, prefix = map(int, case.split(":"))
        end = prefix + rows
        if not 1 <= rows <= 2048 or prefix < 0 or end > 262144:
            parser.error(f"invalid chunk and prefix {case}")
        if args.reference_dir and prefix > 2048:
            parser.error("fixture prefixes must fit in one chunk")
        n_pages = (end + page - 1) // page
        torch.manual_seed(20261202 + end + rows)
        perm = (torch.randperm(n_pages, dtype=torch.int32) + 1).contiguous()
        page_ids = perm.cuda()
        idx = torch.arange(end, device=device)
        tok = idx % len(base_q)
        q = base_q[tok[-rows:]].contiguous()
        gate = base_gate[tok[-rows:]].contiguous()
        k, v = base_k[tok], base_v[tok]
        if args.random:
            q = torch.randn(q.shape, dtype=bf16, device=device) * 2
            gate = torch.randn(gate.shape, dtype=bf16, device=device)
            k = torch.randn(k.shape, dtype=bf16, device=device) * 2
            v = torch.randn(v.shape, dtype=bf16, device=device)
        cache = torch.zeros((n_pages + 2, kv_heads, page, 2 * dim), dtype=fp8, device=device)
        write_slots = page_ids[idx // page].to(torch.int64) * page + idx % page
        if args.prepare:
            prompt = base_qkv[tok[-rows:]].contiguous()
            positions = idx[-rows:].expand(3, -1).contiguous()
            if args.random:
                prompt = torch.randn(prompt.shape, dtype=bf16, device=device)
            if prefix:
                prefix_input = base_qkv[tok[:prefix]].contiguous() if prefix <= 2048 else None
                if prefix_input is not None:
                    _, k0, v0, _ = prepare(prefix_input, idx[:prefix].expand(3, -1).contiguous())
                else:
                    k0, v0 = k[:prefix], v[:prefix]
                cache_write(k0, v0, cache, write_slots[:prefix])
            reference_cache = cache.clone()
        else:
            cache_write(k, v, cache, write_slots)
            reference_cache = cache
        kc, vc = reference_cache.split(dim, dim=-1)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "HND", backend="auto")
        wrapper.plan(
            qo_indptr=torch.tensor([0, rows], dtype=torch.int32),
            paged_kv_indptr=torch.tensor([0, n_pages], dtype=torch.int32),
            paged_kv_indices=page_ids,
            paged_kv_last_page_len=torch.tensor([(end - 1) % page + 1], dtype=torch.int32),
            seq_lens=torch.tensor([end], dtype=torch.int32),
            num_qo_heads=q_heads, num_kv_heads=kv_heads, head_dim_qk=dim, page_size=page,
            causal=True, sm_scale=0.0625, q_data_type=bf16, kv_data_type=fp8, o_data_type=bf16,
        )
        assert wrapper._backend == "fa2"
        plan = list(wrapper._plan_info)
        chunk_offset = plan[9]
        chunk_tokens = int(wrapper._int_workspace_buffer[chunk_offset:chunk_offset + 4].view(torch.int32).item())
        split_kv = plan[14] != 0
        splits = (end + chunk_tokens - 1) // chunk_tokens if split_kv else 1
        ref_raw = torch.empty_like(q)
        ref_out = torch.empty_like(q)
        gates = gate.sigmoid()

        def reference():
            if args.prepare:
                prepared_q, prepared_k, values, gate_values = prepare(prompt, positions)
                cache_write(prepared_k, values, reference_cache, write_slots[-rows:])
            else:
                prepared_q, prepared_k, gate_values = q, None, gates
            wrapper.run(prepared_q, (kc, vc), q_scale=1.0, k_scale=1.0, v_scale=1.0, out=ref_raw)
            torch.mul(ref_raw, gate_values, out=ref_out)
            return prepared_q, prepared_k, gate_values

        prepared = reference()
        paths = {"reference": reference}
        parity = {}
        if args.library:
            out, raw = torch.empty_like(q), torch.empty_like(q)
            partial = torch.empty((rows, splits, q_heads, dim), dtype=bf16, device=device)
            lse = torch.empty((rows, splits, q_heads), dtype=torch.float32, device=device)
            native_q, native_gate = (torch.empty_like(q), torch.empty_like(q)) if args.prepare else (q, gates)
            native_k = torch.empty((rows, kv_heads, dim), dtype=bf16, device=device) if args.prepare else None

            def native(debug=None, debug_key=None):
                stream = torch.cuda.current_stream().cuda_stream
                if args.prepare:
                    status = lib.qwen38_prepare_attention_prefill(
                        prompt.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(), native_rope.data_ptr(),
                        page_ids.data_ptr(), prefix, native_q.data_ptr(), native_gate.data_ptr(),
                        cache.data_ptr(), debug_key.data_ptr() if debug_key is not None else None,
                        rows, stream,
                    )
                    if status:
                        raise RuntimeError(f"native QKV preparation failed with CUDA status {status}")
                status = lib.qwen38_paged_prefill(
                    native_q.data_ptr(), native_gate.data_ptr(), cache.data_ptr(), page_ids.data_ptr(),
                    out.data_ptr(), debug.data_ptr() if debug is not None else None,
                    partial.data_ptr(), lse.data_ptr(), rows, prefix, chunk_tokens, splits, stream,
                )
                if status:
                    raise RuntimeError(f"native prefill failed with CUDA status {status}")
            native(raw, native_k)
            comparisons = [("attention", raw, ref_raw), ("gated", out, ref_out)]
            if args.prepare:
                comparisons += [
                    ("query", native_q, prepared[0]), ("key", native_k, prepared[1]),
                    ("gate", native_gate, prepared[2]), ("cache", cache, reference_cache),
                ]
            for label, a, b in comparisons:
                parity[label] = parity_counts(a, b)
            if args.require_exact and any(stage["different"] for stage in parity.values()):
                raise RuntimeError(f"{case} changed output or cache bits: {parity}")
            paths["native"] = native

        calls = 5 if end < 32768 else 3
        graphs = {name: graph(fn, calls) for name, fn in paths.items()}
        times = {name: [] for name in paths}
        for _ in range(6):
            for order in permutations(paths):
                for label in order:
                    times[label].append(sample(graphs[label], calls))
        kernels = []
        if args.profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
                reference()
                torch.cuda.synchronize()
            kernels = [ev.name for ev in profile.events() if ev.device_type.name == "CUDA"]
        row = dict(
            rows=rows, prefix=prefix, total=end, backend=wrapper._backend,
            plan=plan, query_tile=plan[3], split_kv=split_kv, split_tokens=chunk_tokens, splits=splits,
            median_us={k: median(v) for k, v in times.items()}, samples=times, parity=parity,
            kernels=kernels,
        )
        assert q.shape == (rows, q_heads, dim) and q.numel() == rows * width
        report["results"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k not in ("samples", "kernels")}), flush=True)
        if kernels:
            print("\n".join(kernels), flush=True)
        if args.reference_dir:
            path = args.reference_dir / f"p{prefix}-m{rows}"
            path.mkdir(parents=True, exist_ok=True)

            def fixture(name, data):
                (path / f"{name}.bin").write_bytes(data.contiguous().view(torch.uint8).cpu().numpy().tobytes())

            fixture("qkv", prompt)
            fixture("gated", ref_out)
            if prefix:
                fixture("prefix-qkv", prefix_input)
            decode = (rows, prefix) in {(65, 0), (65, 64)}
            page_list = perm.tolist()
            if decode:
                # The decode fixture reads the cache written by the prompt and
                # appends the next real input row through the XQA reference.
                if end % page == 0:
                    page_list.append(n_pages + 1)
                next_input = base_qkv[end % len(base_qkv):end % len(base_qkv) + 1]
                next_pos = torch.full((3, 1), end, dtype=torch.int64, device=device)
                next_q, next_k, next_v, next_g = prepare(next_input, next_pos)
                pages = torch.tensor([page_list], dtype=torch.int32, device=device)
                slot = pages[:, end // page].to(torch.int64) * page + end % page
                cache_write(next_k, next_v, reference_cache, slot)
                length = torch.tensor([end + 1], dtype=torch.int32, device=device)
                value = trtllm_batch_decode_with_kv_cache(
                    next_q, (kc, vc), workspace, pages, length, end + 1,
                    bmm1_scale=0.0625, bmm2_scale=1.0, out_dtype=bf16, kv_layout="HND",
                    backend="xqa", q_len_per_req=1,
                )
                fixture("decode-qkv", next_input)
                fixture("decode-gated", value * next_g)
            fixtures.append(dict(prefix=prefix, rows=rows, pages=page_list, decode=decode))
    if args.reference_dir:
        (args.reference_dir / "manifest.json").write_text(json.dumps(fixtures, indent=2) + "\n")


if __name__ == "__main__":
    main()
