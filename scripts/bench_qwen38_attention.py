"""Measure native BF16 query / E4M3 page attention against pinned FlashInfer XQA."""
import argparse
import ctypes as C
import json
import statistics as S
from pathlib import Path

from bench_qwen38_gdn import require_spark
from bench_qwen_nvfp4 import MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", default="")
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--ragged", action="store_true")
    args = p.parse_args()
    require_spark()
    import torch
    import vllm
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from safetensors import safe_open
    from vllm import _custom_ops as ops

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 1)
    torch.set_num_threads(2)
    B, FP8 = torch.bfloat16, torch.float8_e4m3fn
    lib = C.CDLL(str(args.library.resolve(strict=True)))
    PTR, I = C.c_void_p, C.c_int
    lib.qwen38_prepare_attention.argtypes = [PTR, PTR, PTR, PTR, PTR, I, PTR, PTR, PTR, PTR, PTR, I, PTR]
    lib.qwen38_paged_attention.argtypes = [PTR, PTR, PTR, PTR, I, PTR, PTR, PTR, PTR, I, I, I, PTR]

    def ptr(t):
        return t.data_ptr() if t is not None else None

    def call_p(raw, table, lens, q, gate, cache, dk):
        status = lib.qwen38_prepare_attention(
            ptr(raw), ptr(qw), ptr(kw), ptr(rope),
            ptr(table), table.shape[1], ptr(lens),
            ptr(q), ptr(gate), ptr(cache), ptr(dk), q.shape[0],
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"prepare CUDA status {status}")

    def call_a(q, gate, kv, table, lens, out, debug, part, splits, context):
        status = lib.qwen38_paged_attention(
            ptr(q), ptr(gate), ptr(kv), ptr(table), table.shape[1], ptr(lens),
            ptr(out), ptr(debug), ptr(part), q.shape[0], splits, context,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"attention CUDA status {status}")

    def ref(q, kv, table, lens, cap, out=None):
        kc, vc = kv.split(256, dim=-1)
        return trtllm_batch_decode_with_kv_cache(
            q, (kc, vc), work, table, lens, cap, bmm1_scale=0.0625,
            bmm2_scale=1.0, out=out, out_dtype=B, kv_layout="HND",
            backend="xqa", q_len_per_req=1,
        )

    def cache_ref(k, v, kv, indices):
        kc, vc = (x.transpose(1, 2) for x in kv.split(256, dim=-1))
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k, v, kc, vc, indices, "fp8", ones, ones)

    man = json.loads((args.fixtures / "manifest.json").read_text())
    assert man["vllm"] == vllm.__version__ and man["checkpoint"] == MODEL.resolve().name
    frames = []
    for entry in man["prefixes"]:
        def read(name):
            spec = entry["tensors"][name]
            return torch.frombuffer(bytearray((args.fixtures / spec["file"]).read_bytes()), dtype=B).reshape(spec["shape"]).cuda()
        frames.append({key: read(key) for key in ("qkv", "q", "k", "v", "attn", "gate", "gated")})

    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((MODEL / "config.json").read_text())["text_config"]

    def weight(name):
        name = f"model.language_model.layers.3.self_attn.{name}_norm.weight"
        with safe_open(MODEL / index[name], framework="pt", device="cpu") as reader:
            return reader.get_tensor(name).cuda()

    qw, kw = weight("q"), weight("k")
    f = 1.0 / (float(cfg["rope_parameters"]["rope_theta"]) ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    phase = torch.einsum("i,j -> ij", torch.arange(cfg["max_position_embeddings"], dtype=torch.float32), f)
    rope = torch.cat((phase.cos(), phase.sin()), -1).to(B).cuda()
    gen_rope = torch.empty_like(rope)
    lib.qwen38_attention_rope.argtypes = [PTR, I, PTR]
    err = lib.qwen38_attention_rope(ptr(gen_rope), rope.shape[0], torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"RoPE table CUDA status {err}")
    e = gen_rope.view(torch.int16) != rope.view(torch.int16)
    table_error = dict(words=e.numel(), differences=int(e.sum()),
                       max_abs=float((gen_rope.float() - rope.float()).abs().max()))
    print(f"RoPE table {table_error}", flush=True)
    rope = gen_rope
    work = torch.zeros(64 << 20, dtype=torch.uint8, device="cuda")
    ones = torch.ones(1, dtype=torch.float32, device="cuda")

    def counts(x, y):
        v, w = x.float(), y.float()
        assert torch.isfinite(v).all().item() and torch.isfinite(w).all().item()
        delta = (v - w).abs()
        return dict(n=x.numel(), bits=int((x.view(torch.int16) != y.view(torch.int16)).sum()),
                    max=float(delta.max()), rmse=float(delta.square().mean().sqrt()),
                    rms_reference=float(w.square().mean().sqrt()))

    def stage_parity():
        pages = torch.tensor([[2, 1]], dtype=torch.int32, device="cuda")
        cache = torch.zeros((3, 4, 16, 512), dtype=FP8, device="cuda")
        oracle = torch.zeros_like(cache)
        q, gate = (torch.empty_like(frames[0]["q"]) for _ in range(2))
        k = torch.empty_like(frames[0]["k"])
        y, ay = (torch.empty_like(q) for _ in range(2))
        scalar = torch.zeros(1, dtype=torch.int32, device="cuda")
        errors = []
        for i, frame in enumerate(frames):
            scalar.fill_(i + 1)
            cache_ref(frame["k"], frame["v"], oracle, torch.tensor(
                [(2 if i < 16 else 1) * 16 + i % 16], dtype=torch.int64, device="cuda"))
            call_p(frame["qkv"], pages, scalar, q, gate, cache, k)
            call_a(q, gate, cache, pages, scalar, y, ay, None, 1, len(frames))
            control, raw_control = (torch.empty_like(y) for _ in range(2))
            call_a(frame["q"], frame["gate"].sigmoid(), oracle, pages, scalar, control, raw_control, None, 1, len(frames))
            entry = dict(step=i, q=counts(q, frame["q"]), k=counts(k, frame["k"]),
                         gate=counts(gate, frame["gate"].sigmoid()),
                         attn=counts(ay, frame["attn"]), gated=counts(y, frame["gated"]),
                         attn_isolated=counts(raw_control, frame["attn"]),
                         gated_isolated=counts(control, frame["gated"]),
                         cache_bits=int((cache.view(torch.uint8) != oracle.view(torch.uint8)).sum()))
            errors.append(entry)
        summary = {k: sum(e[k]["bits"] if isinstance(e[k], dict) else e[k] for e in errors)
                   for k in errors[0] if k != "step"}
        print(f"24-token parity mismatches={summary}", flush=True)
        assert not any(summary.values()), summary
        return errors

    args.output.parent.mkdir(parents=True, exist_ok=True)
    parity = stage_parity()
    results = dict(vllm=vllm.__version__, gpu=torch.cuda.get_device_name(0),
                   checkpoint=man["checkpoint"], rope_table=table_error, preparation=parity, cases=[])
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    if args.parity_only:
        return

    def graph(fn, calls):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(calls):
                fn()
        return g

    def bench(graphs, calls):
        out = {k: [] for k in graphs}
        labels = list(graphs)
        for i in range(8):
            for label in (labels if i % 2 == 0 else labels[::-1]):
                g = graphs[label]
                g.replay()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                g.replay()
                end.record()
                end.synchronize()
                out[label].append(start.elapsed_time(end) * 1000 / calls)
        return out

    case_sizes = [(int(pair.split("x")[0]), int(pair.split("x")[1]))
                  for pair in args.cases.split(",") if pair] or [(b, n) for n in (24, 128, 512, 2048, 8192, 9122, 32768, 262144) for b in (1, 4)]
    for rows, n in case_sizes:
        torch.manual_seed(20261202 + n + rows)
        psz = (n + 15) // 16
        n_pages = rows * psz + 1
        cache = torch.empty((n_pages, 4, 16, 512), dtype=FP8, device="cuda")
        for start in range(0, n_pages, 256):
            sub = cache[start:start + 256]
            sub.copy_((torch.randn(sub.shape, dtype=B, device="cuda") * 0.25).to(FP8))
        table = torch.arange(1, n_pages, dtype=torch.int32, device="cuda").view(rows, psz)
        lengths = [max(1, n - i * (n // 8)) if args.ragged else n for i in range(rows)]
        lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        q = torch.cat([frames[(i * 5 + 1) % len(frames)]["q"] for i in range(rows)])
        gates = torch.cat([frames[i % len(frames)]["gate"].sigmoid() for i in range(rows)])
        y, raw, refo = (torch.empty_like(q) for _ in range(3))
        part = torch.empty(rows * 24 * 12 * 258, dtype=torch.float32, device="cuda")
        funcs = {"xqa": lambda: ref(q, cache, table, lens, n, refo)}
        funcs["xqa"]()
        ref_gated = torch.empty_like(refo)
        def xqa_gated():
            ref(q, cache, table, lens, n, refo)
            torch.mul(refo, gates, out=ref_gated)
        funcs["xqa_gated"] = xqa_gated
        splits = min(max(1, 48 // (rows * 4)), (n + 255) // 256)
        call_a(q, gates, cache, table, lens, y, raw, part, splits, n)
        parity = counts(raw, refo)
        torch.testing.assert_close(raw.float(), refo.float(), rtol=0.008, atol=2e-6)
        funcs["native"] = lambda: call_a(q, gates, cache, table, lens, y, None, part, splits, n)
        calls = 24 if n <= 8192 else 8
        times = bench({name: graph(fn, calls) for name, fn in funcs.items()}, calls)
        medians = {name: S.median(vals) for name, vals in times.items()}
        row = dict(rows=rows, context=n, lengths=lengths, parity=parity, times=times, median_us=medians)
        results["cases"].append(row)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"rows={rows} context={n} median_us={medians} delta={parity}", flush=True)


if __name__ == "__main__":
    main()
