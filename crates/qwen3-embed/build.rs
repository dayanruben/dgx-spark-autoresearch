//! Builds the native SM 12.0 (`sm_120a`) RTX PRO 2000 embedding kernels and links them.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");

    println!("cargo:rerun-if-changed=csrc/embed_kernels.cu");
    println!("cargo:rerun-if-changed=csrc/embed_kernels.h");
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("embed_kernels.o");
    let lib_path = out_dir.join("libembed_kernels.a");

    let status = Command::new(&nvcc)
        .args([
            "-gencode=arch=compute_121a,code=sm_121a",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC,-O3,-mcpu=native",
            "-c",
            "csrc/embed_kernels.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("invoke nvcc for qwen3-embed SM121a kernels");
    assert!(status.success(), "nvcc failed for embed_kernels.cu");

    let ar = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("invoke ar");
    assert!(ar.success(), "ar failed for libembed_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=embed_kernels");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
