//! Build script compiling native SM 12.1 (`sm_121a`) CUDA kernels for NVIDIA DGX Spark GB10.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"));

    println!("cargo:rerun-if-changed=csrc/qwen35_kernels.h");
    println!("cargo:rerun-if-changed=csrc/qwen38_prefill_gemm.cuh");
    let kernels = compile(&nvcc, &cuda_inc, &out_dir, "qwen35_kernels");
    let nvfp4 = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_nvfp4");
    let fp8 = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_fp8");
    let gdn = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_gdn");
    let gdn_prefill = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_gdn_prefill");
    let block = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_block");
    let attention = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_attention");
    let dflash2 = compile(&nvcc, &cuda_inc, &out_dir, "qwen38_dflash2");
    let lib_path = out_dir.join("libqwen35_kernels.a");
    let ar_status = Command::new("ar")
        .arg("crs")
        .arg(&lib_path)
        .args([kernels, nvfp4, fp8, gdn, gdn_prefill, block, attention, dflash2])
        .status()
        .expect("failed to invoke ar");
    assert!(
        ar_status.success(),
        "ar failed building libqwen35_kernels.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=qwen35_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn compile(nvcc: &Path, cuda_inc: &Path, out_dir: &Path, name: &str) -> PathBuf {
    let source = format!("csrc/{name}.cu");
    println!("cargo:rerun-if-changed={source}");
    let object = out_dir.join(format!("{name}.o"));
    let output = Command::new(nvcc)
        .args(["-c", &source, "-o"])
        .arg(&object)
        .args([
            "-gencode=arch=compute_121a,code=sm_121a",
            "-O3",
            "--use_fast_math",
            "-Xptxas=-v",
            "-std=c++20",
            "-Xcompiler",
            "-fPIC,-O3,-mcpu=native",
            "-I",
            "csrc",
            "-I",
        ])
        .arg(cuda_inc)
        .output()
        .expect("failed to invoke nvcc for sm_121a");

    let ptxas_report = String::from_utf8_lossy(&output.stderr);
    let _ = std::fs::write(
        out_dir.join(format!("{name}_ptxas_sm121.log")),
        ptxas_report.as_ref(),
    );
    if name == "qwen35_kernels" {
        let _ = std::fs::write(out_dir.join("ptxas_sm121.log"), ptxas_report.as_ref());
        let _ = std::fs::write("/tmp/qwen35_ptxas_sm121.log", ptxas_report.as_ref());
    }

    assert!(
        output.status.success(),
        "nvcc failed compiling {source} for sm_121a:\n{ptxas_report}"
    );
    object
}
