use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let kernels_dir = manifest_dir.join("kernels");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", kernels_dir.display());
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rustc-env=BIREFNET_PTX_DIR={}", out_dir.display());

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let cu_files = collect_cu_files(&kernels_dir);

    for cu_path in cu_files {
        println!("cargo:rerun-if-changed={}", cu_path.display());
        let stem = cu_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("valid UTF-8 kernel filename");
        let ptx_path = out_dir.join(format!("{stem}.ptx"));

        let output = Command::new(&nvcc)
            .args(["-arch=sm_75", "--use_fast_math", "--ptx"])
            .arg(&cu_path)
            .arg("-o")
            .arg(&ptx_path)
            .output()
            .unwrap_or_else(|err| {
                panic!(
                    "failed to invoke `{nvcc}` to compile {}: {err}",
                    cu_path.display()
                )
            });

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            panic!(
                "nvcc failed for {} (status {}):\nstdout:\n{}\nstderr:\n{}",
                cu_path.display(),
                output.status,
                stdout,
                stderr
            );
        }
    }
}

fn collect_cu_files(dir: &Path) -> Vec<PathBuf> {
    if !dir.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("failed to read kernels directory {}: {err}", dir.display());
    });
    for entry in entries {
        let entry = entry.expect("valid directory entry");
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("cu") {
            files.push(path);
        }
    }
    files.sort();
    files
}
