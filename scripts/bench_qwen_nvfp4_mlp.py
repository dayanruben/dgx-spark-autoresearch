#!/usr/bin/env python3
"""Measure a complete NVIDIA Qwen NVFP4 feed-forward block against pinned vLLM."""

import argparse
import ctypes as c
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import subprocess

from bench_qwen_nvfp4 import (
    MODEL, PREFILL_ROWS, ROWS, UUID, bf16_fixture, bf16_word_digest, graph, load_projection,
    sample, wide_range_fixture,
)


def measure(lib, weight_map, layer, repeats, rows_to_test, stress):
    import torch
    from torch.nn.functional import silu
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm, pad_nvfp4_weight_for_cutlass, scaled_fp4_quant,
        swizzle_blockscale,
    )

    def ptr(tensor):
        return c.c_void_p(tensor.data_ptr())

    def launch(op, *args):
        status = op(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f"{op.__name__} returned {status}")

    def pack(weight, scales, input_scale, weight_scale):
        n, half_k = weight.shape
        k = half_k * 2
        native = torch.empty(weight.numel() + scales.numel(), device="cuda", dtype=torch.uint8)
        launch(lib.qwen38_nvfp4_pack, ptr(weight), ptr(scales), ptr(native), n, k)
        reference_weight, padding = pad_nvfp4_weight_for_cutlass(weight)
        if padding:
            raise ValueError("unexpected CUTLASS weight padding")
        return native, reference_weight, swizzle_blockscale(scales), input_scale.reciprocal(), input_scale * weight_scale

    prefix = f"model.language_model.layers.{layer}.mlp"
    gate, up, down = (load_projection(weight_map, f"{prefix}.{name}_proj")
                      for name in ("gate", "up", "down"))
    gate_up_weight = torch.cat((gate[0], up[0]))
    gate_up_scales = torch.cat((gate[1].view(torch.uint8), up[1].view(torch.uint8))).view(torch.float8_e4m3fn)
    ng, rg, sg, ig, ag = pack(
        gate_up_weight, gate_up_scales,
        torch.maximum(gate[2], up[2]), torch.maximum(gate[3], up[3]),
    )
    nd, rd, sd, idown, ad = pack(*down)
    width, hidden = gate[0].shape[0], gate[0].shape[1] * 2
    igf, idf = c.c_float(ig.item()), c.c_float(idown.item())
    agf, adf = c.c_float(ag.item()), c.c_float(ad.item())

    for rows in rows_to_test:
        gu = torch.empty((rows, width * 2), device="cuda", dtype=torch.bfloat16)
        y = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
        scratch = torch.empty((rows * width // 2,), device="cuda", dtype=torch.uint8)
        scales = torch.empty((rows * width // 16,), device="cuda", dtype=torch.uint8)

        def gemm(a, sa, b, sb, alpha):
            return flashinfer_scaled_fp4_mm(a, b, sa, sb, alpha, torch.bfloat16, backend="cutlass")

        def reference_gate_up():
            a, sa = scaled_fp4_quant(x, ig, backend="flashinfer-cutlass")
            return gemm(a, sa, rg, sg, ag)

        def reference():
            g, u = reference_gate_up().chunk(2, dim=-1)
            a, sa = scaled_fp4_quant(silu(g) * u, idown, backend="flashinfer-cutlass")
            return gemm(a, sa, rd, sd, ad)

        def reference_with_fused_activation():
            torch.ops._C.silu_and_mul_nvfp4_quant(
                fused_q, fused_scales.view(torch.int32), reference_gate_up(), idown
            )
            return gemm(fused_q, fused_scales, rd, sd, ad)

        def native():
            launch(lib.qwen38_nvfp4_quantize, ptr(x), ptr(scratch), ptr(scales), rows, hidden, igf)
            launch(lib.qwen38_nvfp4_gemm, ptr(ng), ptr(scratch), ptr(scales), ptr(gu),
                   rows, 2 * width, hidden, agf)
            launch(lib.qwen38_nvfp4_swiglu_quant, ptr(gu), ptr(scratch), ptr(scales), rows, width, idf)
            launch(lib.qwen38_nvfp4_gemm, ptr(nd), ptr(scratch), ptr(scales), ptr(y),
                   rows, hidden, width, adf)
            return y

        for fixture in (bf16_fixture, wide_range_fixture):
            x = fixture(rows, hidden)
            merged = reference_gate_up()
            g, u = merged.chunk(2, dim=-1)
            activation = silu(g) * u
            a, sa = scaled_fp4_quant(activation, idown, backend="flashinfer-cutlass")
            expected = gemm(a, sa, rd, sd, ad)
            bits, ax = scaled_fp4_quant(activation, idown, is_sf_swizzled_layout=False)
            actual = native()
            scale_bytes = ax.view(torch.uint8)[:rows, :width // 16]
            differences = dict(
                gate=(gu.view(torch.int16) != merged.view(torch.int16)).count_nonzero().item(),
                activation=(scratch.reshape(rows, -1) != bits).count_nonzero().item(),
                scales=(scales.reshape(rows, -1) != scale_bytes).count_nonzero().item(),
                output=(actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item(),
            )
            if any(differences.values()):
                raise RuntimeError(f"layer {layer}, {rows} rows, {fixture.__name__}: {differences}")
            case = dict(
                category="parity", layer=layer, rows=rows, fixture=fixture.__name__,
                output_words=expected.numel(), differences=differences,
            )
            if not stress:
                fused_q, fused_scales = a, sa
                fused = reference_with_fused_activation()
                case["vllm_fused_output_differences"] = (
                    fused.view(torch.int16) != expected.view(torch.int16)
                ).count_nonzero().item()
                case["reference_output_digest"] = bf16_word_digest(expected)
            yield case

        if stress:
            continue
        x = bf16_fixture(rows, hidden)
        paths = {"native": native, "vllm": reference, "vllm_fused": reference_with_fused_activation}
        graphs = {label: graph(op, repeats) for label, op in paths.items()}
        samples = {label: [] for label in graphs}
        for order in permutations(graphs):
            for label in order:
                samples[label].append(sample(graphs[label], repeats))
        yield dict(
            category="timing", layer=layer, rows=rows,
            us={label: median(times) for label, times in samples.items()}, samples=samples,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=24)
    workload = p.add_mutually_exclusive_group()
    workload.add_argument("--stress-all-layers", action="store_true")
    workload.add_argument("--prefill", action="store_true", help="measure prefill-sized chunks")
    args = p.parse_args()
    if args.repeats <= 0:
        p.error("--repeats must be positive")
    selected = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader"], text=True
    ).strip()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != UUID or os.environ.get("CUDA_DEVICE_MODALITY")
            or selected != f"{UUID}, 12.1" or not MODEL.is_symlink()):
        p.error("requires the fixed GB10 UUID, SM 12.1, and the NVIDIA checkpoint symlink")

    import torch
    import vllm

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("wrong CUDA device")
    torch.set_num_threads(2)
    lib = c.CDLL(str(args.library.resolve(strict=True)))
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    report = dict(
        vllm=vllm.__version__, snapshot=MODEL.resolve().name, gpu=selected,
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        stress=args.stress_all_layers, prefill=args.prefill, repeats=args.repeats, cases=[],
    )
    rows = (1, 16) if args.stress_all_layers else (PREFILL_ROWS if args.prefill else ROWS)
    for layer in (range(64) if args.stress_all_layers else (0, 3)):
        for item in measure(lib, index, layer, args.repeats, rows, args.stress_all_layers):
            report["cases"].append(item)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if item["category"] == "timing":
                print(json.dumps(item), flush=True)
    print(f"{len(report['cases'])} cases passed", flush=True)


if __name__ == "__main__":
    main()
