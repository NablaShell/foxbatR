use std::path::PathBuf;

use burn_onnx::ModelGen;

fn main() {
    let onnx_path = PathBuf::from("models/isnet-anime_1024.onnx");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", onnx_path.display());

    if !onnx_path.is_file() {
        panic!(
            "ONNX model not found at {}. Place isnet-anime_1024.onnx there before building.",
            onnx_path.display()
        );
    }

    ModelGen::new()
        .input(onnx_path.to_str().expect("valid utf-8 ONNX path"))
        .out_dir("model/")
        .run_from_script();

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is set by Cargo"));
    let generated_rs_1024 = out_dir.join("model/isnet-anime_1024.rs");
    let generated_rs_512 = out_dir.join("model/isnet-anime_512.rs");
    let src_1024 = std::fs::read_to_string(&generated_rs_1024)
        .expect("read generated isnet-anime_1024.rs");
    let (src_512, count) = halve_interpolate_output_sizes(&src_1024);
    assert!(
        count > 0,
        "expected Interpolate2d output_size attributes in generated ISNet-Anime model"
    );
    std::fs::write(&generated_rs_512, src_512).expect("write generated isnet-anime_512.rs");

    let generated_bpk = out_dir.join("model/isnet-anime_1024.bpk");
    let local_bpk = PathBuf::from("models/isnet-anime_1024.bpk");
    if generated_bpk.is_file() {
        if let Err(err) = std::fs::copy(&generated_bpk, &local_bpk) {
            println!(
                "cargo:warning=Could not copy generated burnpack weights to {}: {err}",
                local_bpk.display()
            );
        }
    }
    println!(
        "cargo:rustc-env=ANIMA_DEFAULT_BPK_PATH={}",
        generated_bpk.display()
    );
}

/// Derive the 512x512 FCN variant from the generated 1024x1024 source by halving
/// every `with_output_size(Some([H, W]))` attribute while sharing the exact same `.bpk` weights.
fn halve_interpolate_output_sizes(src: &str) -> (String, usize) {
    const MARKER: &str = ".with_output_size(Some([";
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let mut count = 0usize;

    while let Some(pos) = rest.find(MARKER) {
        let before = &rest[..pos + MARKER.len()];
        out.push_str(before);
        let after = &rest[pos + MARKER.len()..];
        if let Some(close) = after.find("]))") {
            let inner = &after[..close];
            let mut parts = inner.split(',');
            if let (Some(h_str), Some(w_str), None) =
                (parts.next(), parts.next(), parts.next())
            {
                if let (Ok(h), Ok(w)) = (
                    h_str.trim().parse::<u32>(),
                    w_str.trim().parse::<u32>(),
                ) {
                    out.push_str(&format!("{}, {}", (h / 2).max(1), (w / 2).max(1)));
                    out.push_str("]))");
                    rest = &after[close + "]))".len()..];
                    count += 1;
                    continue;
                }
            }
        }
        rest = after;
    }
    out.push_str(rest);
    (out, count)
}
