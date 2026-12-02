//! Build script compiling native SM 12.1 (`sm_121a`) CUDA kernels for NVIDIA DGX Spark GB10.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"));

    println!("cargo:rerun-if-changed=csrc/qwen35_kernels.h");
    println!("cargo:rerun-if-changed=csrc/qwen35_kernels.cu");

    let obj = out_dir.join("qwen35_kernels.o");
    let obj_str = obj
        .to_str()
        .expect("OUT_DIR object path must be valid UTF-8");
    let inc_str = cuda_inc
        .to_str()
        .expect("CUDA include path must be valid UTF-8");

    let output = Command::new(&nvcc)
        .args([
            "-c",
            "csrc/qwen35_kernels.cu",
            "-o",
            obj_str,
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
            inc_str,
        ])
        .output()
        .expect("failed to invoke nvcc for sm_121a");

    let ptxas_report = String::from_utf8_lossy(&output.stderr);
    let _ = std::fs::write(out_dir.join("ptxas_sm121.log"), ptxas_report.as_ref());
    let _ = std::fs::write("/tmp/qwen35_ptxas_sm121.log", ptxas_report.as_ref());

    assert!(
        output.status.success(),
        "nvcc failed compiling csrc/qwen35_kernels.cu for sm_121a:\n{ptxas_report}"
    );

    let lib_path = out_dir.join("libqwen35_kernels.a");
    let ar_status = Command::new("ar")
        .arg("crs")
        .arg(&lib_path)
        .arg(&obj)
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
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
