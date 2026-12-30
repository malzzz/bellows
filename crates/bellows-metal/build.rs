use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_gemm.m");
    println!("cargo:rerun-if-changed=src/kernels/gemm_w64.metal");
    println!("cargo:rerun-if-changed=src/kernels/bellows_llama_w64.metal");
    println!("cargo:rerun-if-changed=src/kernels/t5_ops_w64.metal");
    println!("cargo:rerun-if-changed=src/kernels/t4_ops_w64.metal");
    println!("cargo:rerun-if-changed=src/kernels/t6_optim_w64.metal");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("metal_gemm.o");
    let lib_path = out_dir.join("libbellows_metal_shim.a");

    let status = Command::new("xcrun")
        .args([
            "clang",
            "-fobjc-arc",
            "-O3",
            "-Wall",
            "-Wextra",
            "-c",
            "src/metal_gemm.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke xcrun clang");
    assert!(status.success(), "clang failed compiling src/metal_gemm.m");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating static archive");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bellows_metal_shim");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
}
