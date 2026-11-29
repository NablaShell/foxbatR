use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use birefnet_cuda::{GraphExecutor, GraphPlan, StaticArena};
use cudarc::driver::CudaContext;
use half::f16;

fn make_deterministic_input(len: usize) -> Vec<f16> {
    (0..len)
        .map(|i| {
            // Deterministic bounded pattern matching normalized image range [-2.0, 2.0]
            let x = ((i as f32) * 0.01731).sin() + 0.5 * ((i as f32) * 0.0431).cos();
            f16::from_f32(x)
        })
        .collect()
}

fn run_ort_reference(input_f16: &[f16]) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let python = PathBuf::from("/home/kali/models/test/.venv/bin/python");
    let full_onnx = PathBuf::from("/home/kali/models/test/models/birefnet-toonout-sim-b1.onnx");
    if !python.is_file() || !full_onnx.is_file() {
        return None;
    }

    let in_path = PathBuf::from("/tmp/birefnet_verify_input_f32.bin");
    let out_path = PathBuf::from("/tmp/birefnet_verify_ref_f32.bin");
    {
        let mut f = File::create(&in_path).expect("create temp input file");
        let mut bytes = Vec::with_capacity(input_f16.len() * 4);
        for &v in input_f16 {
            bytes.extend_from_slice(&v.to_f32().to_le_bytes());
        }
        f.write_all(&bytes).expect("write input f32");
    }

    let py_script = r#"
import os, onnx, numpy as np, onnxruntime as ort

sub_onnx = "/tmp/birefnet_blocks0_1.onnx"
if not os.path.isfile(sub_onnx):
    onnx.utils.extract_model(
        "/home/kali/models/test/models/birefnet-toonout-sim-b1.onnx",
        sub_onnx,
        ["image"],
        [
            "/m/bb/patch_embed/norm/LayerNormalization_output_0",
            "/m/bb/layers.0/blocks.0/Add_1_output_0",
            "/m/bb/layers.0/blocks.1/Add_1_output_0",
        ],
    )

x = np.fromfile("/tmp/birefnet_verify_input_f32.bin", dtype=np.float32).reshape(1, 3, 1024, 1024)
sess = ort.InferenceSession(sub_onnx, providers=["CPUExecutionProvider"])
outs = sess.run(None, {sess.get_inputs()[0].name: x})
with open("/tmp/birefnet_verify_ref_f32.bin", "wb") as f:
    for arr in outs:
        f.write(arr.astype(np.float32).tobytes())
"#;

    let status = Command::new(&python)
        .args(["-c", py_script])
        .status()
        .expect("invoke ORT python reference");
    assert!(status.success(), "ORT reference script failed: {status}");

    let expected_elems = 65_536 * 192;
    let mut file = BufReader::new(File::open(&out_path).expect("open ORT output"));
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).expect("read ORT output");
    assert_eq!(raw.len(), 3 * expected_elems * 4);

    let to_f32_vec = |slice: &[u8]| -> Vec<f32> {
        slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let stride = expected_elems * 4;
    Some((
        to_f32_vec(&raw[0..stride]),
        to_f32_vec(&raw[stride..2 * stride]),
        to_f32_vec(&raw[2 * stride..3 * stride]),
    ))
}

fn check_diff(label: &str, gpu: &[f16], cpu: &[f32], max_tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut worst_idx = 0usize;
    for (idx, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        let gf = g.to_f32();
        assert!(
            gf.is_finite(),
            "{label}: non-finite GPU value {gf} at idx {idx}"
        );
        let diff = (gf - c).abs();
        if diff > max_abs {
            max_abs = diff;
            worst_idx = idx;
        }
        sum_abs += diff as f64;
    }
    let mean_abs = sum_abs / gpu.len() as f64;
    println!(
        "[{label}] elems={}, max_abs_diff={max_abs:.6} (at {worst_idx}: gpu={}, ort={}), mean_abs_diff={mean_abs:.6}",
        gpu.len(),
        gpu[worst_idx].to_f32(),
        cpu[worst_idx]
    );
    assert!(
        max_abs < max_tol,
        "{label}: max_abs_diff {max_abs} >= {max_tol}"
    );
}

#[test]
fn test_swin_transformer_blocks_match_ort() {
    let plan_path = PathBuf::from("/home/kali/models/test/build/graph_plan.json");
    let weights_path = PathBuf::from("/home/kali/models/test/build/weights_fp16.bin");
    if !plan_path.is_file() || !weights_path.is_file() {
        eprintln!("skipping test_swin_transformer_blocks_match_ort: model build files not found");
        return;
    }

    let input_f16 = make_deterministic_input(3 * 1024 * 1024);
    let Some((ref_patch, ref_b0, ref_b1)) = run_ort_reference(&input_f16) else {
        eprintln!("skipping test_swin_transformer_blocks_match_ort: ORT/ONNX not found");
        return;
    };

    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();
    let plan = GraphPlan::from_file(&plan_path).expect("load graph_plan.json");
    let batch_plan = plan.batch_plan(1).expect("batch 1 plan").clone();
    let arena = StaticArena::from_plan(ctx, stream, &plan, &weights_path, 1)
        .expect("init StaticArena + weights");

    let mut exec = GraphExecutor::new(arena, &batch_plan).expect("init GraphExecutor");
    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("upload input image");

    // 1. Verify PatchEmbed (nodes 0..=3)
    let patch_id = exec.run_until(Some(3)).expect("run PatchEmbed");
    let patch_gpu = exec
        .arena()
        .download_f16_by_id(patch_id)
        .expect("download PatchEmbed");
    check_diff("PatchEmbed (node 3)", &patch_gpu, &ref_patch, 0.05);

    // 2. Warmup + timed execution of first SwinTransformerBlock (nodes 0..=41)
    let _ = exec.run_until(Some(41)).expect("warmup blocks.0");
    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("re-upload input image");
    let t0 = Instant::now();
    let b0_id = exec.run_until(Some(41)).expect("run blocks.0");
    let b0_elapsed = t0.elapsed();
    let b0_gpu = exec
        .arena()
        .download_f16_by_id(b0_id)
        .expect("download blocks.0");
    println!("[Swin blocks.0 (nodes 0..=41)] GPU time = {:.3} ms", b0_elapsed.as_secs_f64() * 1e3);
    check_diff("Swin blocks.0 (node 41)", &b0_gpu, &ref_b0, 0.05);

    // 3. Timed execution through second SwinTransformerBlock (nodes 0..=94, shifted window + mask)
    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("re-upload input image");
    let t1 = Instant::now();
    let b1_id = exec.run_until(Some(94)).expect("run blocks.1");
    let b1_elapsed = t1.elapsed();
    let b1_gpu = exec
        .arena()
        .download_f16_by_id(b1_id)
        .expect("download blocks.1");
    println!("[Swin blocks.0+1 (nodes 0..=94)] GPU time = {:.3} ms", b1_elapsed.as_secs_f64() * 1e3);
    check_diff("Swin blocks.1 (node 94)", &b1_gpu, &ref_b1, 0.05);
}
