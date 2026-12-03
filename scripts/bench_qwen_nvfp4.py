#!/usr/bin/env python3
"""Compare the native SM121 NVFP4 decode projection with pinned vLLM CUTLASS."""

import argparse
import ctypes as c
from functools import partial
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import warnings

MODEL = Path("models/qwen38-nvfp4")
UUID = "GPU-f4c3257e-b15b-b324-7428-e1c4ef99c225"
PROJECTIONS = (
    "model.language_model.layers.0.mlp.down_proj",
    "model.language_model.layers.0.mlp.gate_proj",
    "lm_head",
)
ROWS = (1, 4, 9, 16)
PREFILL_ROWS = (17, 32, 33, 128, 512, 2048)


def load_projection(weight_map, name):
    from safetensors import safe_open

    tensors = []
    for role in ("weight", "weight_scale", "input_scale", "weight_scale_2"):
        key = f"{name}.{role}"
        with safe_open(MODEL / weight_map[key], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(key).cuda())
    return tensors


def graph(operation, repeats):
    import torch

    for _ in range(4):
        operation()
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The CUDA Graph is empty.*")
        with torch.cuda.graph(captured):
            for _ in range(repeats):
                operation()
    captured.replay()
    torch.cuda.synchronize()
    return captured


def sample(g, repeats):
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def bf16_fixture(m, k):
    import torch

    # Exact BF16 values so the Rust smoke test can independently recreate the input.
    indices = torch.arange(m * k, device="cuda", dtype=torch.int32)
    x = (((indices * 31) % 257 - 128) / 128.0).reshape(m, k).to(torch.bfloat16)
    x[0, :16] = 0
    x[0, 16:32] = 2**-17
    return x


def wide_range_fixture(m, k):
    import torch

    torch.manual_seed(234_220 + m)
    groups = torch.randn((m, k // 16, 16), device="cuda", dtype=torch.bfloat16)
    exponents = torch.randint(-5, 6, (m, k // 16, 1), device="cuda", dtype=torch.int32)
    x = (groups * torch.exp2(exponents.float())).view(m, k).to(torch.bfloat16)
    x[0, :16] = 0
    x[0, 16:32] = 1e-5
    return x


def bf16_word_digest(values):
    import torch

    digest = 0xCBF29CE484222325
    for word in values.view(torch.uint16).flatten().cpu().tolist():
        digest = ((digest ^ word) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{digest:016x}"


def match(weight_map, name, libraries, repeats, selected_rows, fixture):
    import torch
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        flashinfer_scaled_fp4_mm,
        pad_nvfp4_weight_for_cutlass,
        scaled_fp4_quant,
        swizzle_blockscale,
    )

    def ptr(tensor):
        return c.c_void_p(tensor.data_ptr())

    def launch(op, *args):
        status = op(*args, c.c_void_p(torch.cuda.current_stream().cuda_stream))
        if status:
            raise RuntimeError(f"{op.__name__} returned {status}")

    weight, scales, input_scale, weight_scale = load_projection(weight_map, name)
    n, packed_k = weight.shape
    k = packed_k * 2
    if (weight.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn
            or n % 16 or k % 64 or scales.shape != (n, k // 16)
            or input_scale.numel() != 1 or weight_scale.numel() != 1):
        raise ValueError(f"{name} must contain tile-aligned ModelOpt NVFP4 weights and scales")
    inverse = input_scale.reciprocal()
    alpha = input_scale * weight_scale
    inv_f32 = c.c_float(inverse.item())
    alpha_f32 = c.c_float(alpha.item())
    packed = {}
    for label, lib in libraries.items():
        layout = torch.empty(weight.numel() + scales.numel(), device="cuda", dtype=torch.uint8)
        launch(lib.qwen38_nvfp4_pack, ptr(weight), ptr(scales), ptr(layout), n, k)
        packed[label] = layout
    baseline_scale = swizzle_blockscale(scales)
    baseline_weight, padding = pad_nvfp4_weight_for_cutlass(weight)
    if padding:
        raise ValueError(f"{name} requires CUTLASS weight padding")
    for m in selected_rows:
        x = fixture(m, k)
        a = torch.empty((m, k // 2), device="cuda", dtype=torch.uint8)
        s = torch.empty((m, k // 16), device="cuda", dtype=torch.uint8)
        y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

        def quant(lib):
            launch(lib.qwen38_nvfp4_quantize, ptr(x), ptr(a), ptr(s), m, k, inv_f32)

        def project(lib, layout):
            launch(lib.qwen38_nvfp4_gemm, ptr(layout), ptr(a), ptr(s), ptr(y), m, n, k, alpha_f32)

        def native(lib, layout):
            quant(lib)
            project(lib, layout)
            return y

        def baseline():
            xa, sa = scaled_fp4_quant(
                x, inverse, is_sf_swizzled_layout=True, backend="flashinfer-cutlass", padded_n=k
            )
            return flashinfer_scaled_fp4_mm(
                xa, baseline_weight, sa, baseline_scale, alpha, x.dtype, backend="cutlass"
            )[:, :n]

        reference = baseline()
        ref_bits, ref_scales = scaled_fp4_quant(x, inverse, is_sf_swizzled_layout=False)
        ref_scales = ref_scales.view(torch.uint8)[:m, :k // 16]
        operations = {"reference": baseline}
        for label, lib in libraries.items():
            actual = native(lib, packed[label])
            different_values = (a != ref_bits).count_nonzero().item()
            different_scales = (s != ref_scales).count_nonzero().item()
            different_outputs = (
                actual.view(torch.int16) != reference.view(torch.int16)
            ).count_nonzero().item()
            if (different_values or different_scales or different_outputs
                    or not torch.isfinite(actual).all()):
                raise RuntimeError(
                    f"{label} {name} m={m} parity failed ({different_values} activation bytes, "
                    f"{different_scales} scale bytes, {different_outputs} BF16 output words)"
                )
            operations[label] = partial(native, lib, packed[label])

        graphs = {label: graph(op, repeats) for label, op in operations.items()}
        times = {label: [] for label in graphs}
        # Each variant appears equally often in every measurement position.
        for order in permutations(graphs):
            for label in order:
                times[label].append(sample(graphs[label], repeats))
        native_us = median(times["native"])
        reference_us = median(times["reference"])
        project_native = partial(project, libraries["native"], packed["native"])
        g_gemm = graph(project_native, repeats)
        result = {
            "projection": name, "m": m, "n": n, "k": k,
            "different_activation_bytes": 0, "different_scale_bytes": 0,
            "different_bf16_words": 0,
            "reference_bf16_word_digest": bf16_word_digest(reference),
            "native_us": native_us, "reference_us": reference_us,
            "native_gemm_us": median(sample(g_gemm, repeats) for _ in range(3)),
            "native_us_samples": times["native"], "reference_us_samples": times["reference"],
            "native_to_reference_speedup": reference_us / native_us,
        }
        if "control" in times:
            control_us = median(times["control"])
            result.update(control_us=control_us, control_us_samples=times["control"],
                          native_to_control_speedup=control_us / native_us)
        yield result


def main():
    parser = argparse.ArgumentParser()
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--projection", choices=PROJECTIONS)
    workload.add_argument("--stress-down-projections", action="store_true",
                          help="check all 64 down projections with a wider activation range")
    parser.add_argument("--rows", type=int, choices=ROWS)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--control-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != UUID or os.environ.get("CUDA_DEVICE_MODALITY"):
        parser.error(f"requires CUDA_VISIBLE_DEVICES={UUID} and no CUDA_DEVICE_MODALITY override")
    gpu_id = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,compute_cap", "--format=csv,noheader"], text=True
    ).strip()
    if gpu_id != f"{UUID}, 12.1":
        parser.error(f"expected the fixed SM12.1 Spark, found {gpu_id}")
    if not MODEL.is_symlink() or not MODEL.is_dir():
        parser.error(f"{MODEL} must link to the installed NVIDIA checkpoint")

    import torch
    import vllm

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("CUDA did not select the fixed SM12.1 device")
    torch.set_num_threads(2)
    paths = {"native": options.library.resolve(strict=True)}
    if options.control_library:
        paths["control"] = options.control_library.resolve(strict=True)
    libraries = {label: c.CDLL(str(path)) for label, path in paths.items()}
    library_info = {}
    for label, path in paths.items():
        with path.open("rb") as file:
            library_info[label] = {"path": str(path), "sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    weight_map = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    if options.stress_down_projections:
        projections = [f"model.language_model.layers.{i}.mlp.down_proj" for i in range(64)]
        fixture = wide_range_fixture
        rows = (1, 16)
    else:
        projections = [options.projection] if options.projection else PROJECTIONS
        fixture = bf16_fixture
        rows = ROWS
    if options.rows:
        rows = (options.rows,)
    report = {
        "checkpoint_snapshot": MODEL.resolve().name,
        "libraries": library_info, "reference": "vLLM FlashInfer CUTLASS W4A4",
        "torch_version": torch.__version__, "vllm_version": vllm.__version__,
        "gpu": gpu_id, "repeats_per_graph": options.repeats, "activation_fixture": fixture.__name__,
        "cases": [],
    }
    for projection in projections:
        for row in match(weight_map, projection, libraries, options.repeats, rows, fixture):
            report["cases"].append(row)
            options.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
