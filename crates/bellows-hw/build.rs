use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/applesmc.c");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("applesmc.o");
    let lib_path = out_dir.join("libbellows_hw_smc.a");

    let status = Command::new("xcrun")
        .args([
            "clang",
            "-O2",
            "-Wall",
            "-Wextra",
            "-c",
            "src/applesmc.c",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke xcrun clang for src/applesmc.c");
    assert!(status.success(), "clang failed compiling src/applesmc.c");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libbellows_hw_smc.a");
    assert!(
        ar_status.success(),
        "ar failed creating libbellows_hw_smc.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bellows_hw_smc");
    println!("cargo:rustc-link-lib=framework=IOKit");
}
