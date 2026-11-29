use std::path::PathBuf;
use std::time::Instant;

use birefnet_cuda::{ComputePrecision, GraphExecutor, GraphPlan, StaticArena};
use cudarc::driver::CudaContext;
use half::f16;

fn load_input_f16() -> Vec<f16> {
    let p = PathBuf::from("/tmp/birefnet_input_f16.bin");
    if p.is_file() {
        let raw = std::fs::read(&p).expect("read /tmp/birefnet_input_f16.bin");
        assert_eq!(raw.len(), 3 * 1024 * 1024 * 2);
        return raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
    }
    let h = 1024usize;
    let w = 1024usize;
    let hw = h * w;
    let mut img = vec![f16::ZERO; 3 * hw];
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..h {
        for x in 0..w {
            let dy = (y as f32 - 512.0) / 220.0;
            let dx = (x as f32 - 512.0) / 220.0;
            let in_obj = (dx * dx + dy * dy) < 1.0;
            let (r, g, b) = if in_obj {
                let tex = 0.15 * ((x as f32) * 0.05).sin() * ((y as f32) * 0.05).cos();
                (0.85 + tex, 0.65 - tex, 0.75 + tex)
            } else {
                (0.05, 0.05, 0.08)
            };
            let rgb = [r, g, b];
            for c in 0..3 {
                img[c * hw + y * w + x] = f16::from_f32((rgb[c] - mean[c]) / std[c]);
            }
        }
    }
    img
}

fn load_f32_bin(path: &PathBuf) -> Option<Vec<f32>> {
    if !path.is_file() {
        return None;
    }
    let raw = std::fs::read(path).ok()?;
    Some(
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

#[test]
fn test_full_model_matches_ort() {
    let plan_path = PathBuf::from("/home/kali/models/test/build/graph_plan.json");
    let weights_path = PathBuf::from("/home/kali/models/test/build/weights_fp16.bin");
    let ref_mask_path = PathBuf::from("/tmp/birefnet_ref_mask.bin");
    if !plan_path.is_file() || !weights_path.is_file() || !ref_mask_path.is_file() {
        eprintln!(
            "skipping test_full_model_matches_ort: missing plan/weights/ref_mask ({})",
            ref_mask_path.display()
        );
        return;
    }

    let input_f16 = load_input_f16();
    let ref_mask = load_f32_bin(&ref_mask_path).expect("load /tmp/birefnet_ref_mask.bin");
    assert_eq!(ref_mask.len(), 1024 * 1024);

    let ctx = CudaContext::new(0).expect("CUDA device 0");
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.default_stream();
    let plan = GraphPlan::from_file(&plan_path).expect("load graph_plan.json");
    let batch_plan = plan.batch_plan(1).expect("batch 1 plan").clone();
    let arena = StaticArena::from_plan(ctx, stream, &plan, &weights_path, 1)
        .expect("init StaticArena + weights");

    let mut exec = GraphExecutor::with_precision(arena, &batch_plan, ComputePrecision::F16Accum)
        .expect("init GraphExecutor");
    assert_eq!(exec.num_nodes(), 7674);

    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("upload input image");
    let _ = exec.run_until(None).expect("warmup full graph");

    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("re-upload input image");
    let t0 = Instant::now();
    let out_id = exec.run_until(None).expect("run full BiRefNet graph");
    let elapsed = t0.elapsed();

    let gpu_mask = exec
        .arena()
        .download_f16_by_id(out_id)
        .expect("download final mask");
    assert_eq!(gpu_mask.len(), 1024 * 1024);

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut worst_idx = 0usize;
    let mut gt_001 = 0usize;
    let mut gt_005 = 0usize;
    let mut gt_010 = 0usize;
    for (idx, (&g, &c)) in gpu_mask.iter().zip(ref_mask.iter()).enumerate() {
        let gf = g.to_f32();
        assert!(gf.is_finite(), "non-finite GPU output {gf} at idx {idx}");
        let diff = (gf - c).abs();
        if diff > 0.01 { gt_001 += 1; }
        if diff > 0.05 { gt_005 += 1; }
        if diff > 0.10 { gt_010 += 1; }
        if diff > max_abs {
            max_abs = diff;
            worst_idx = idx;
        }
        sum_abs += diff as f64;
    }
    let mean_abs = sum_abs / gpu_mask.len() as f64;
    let wy = worst_idx / 1024;
    let wx = worst_idx % 1024;
    let center_gpu = gpu_mask[512 * 1024 + 512].to_f32();
    let center_ort = ref_mask[512 * 1024 + 512];
    let corner_gpu = gpu_mask[16 * 1024 + 16].to_f32();
    let corner_ort = ref_mask[16 * 1024 + 16];

    println!(
        "[Full Model 7674 nodes] GPU time = {:.3} ms, max_abs_diff={max_abs:.6} (at ({wy},{wx}) gpu={}, ort={}), mean_abs_diff={mean_abs:.6}",
        elapsed.as_secs_f64() * 1e3,
        gpu_mask[worst_idx].to_f32(),
        ref_mask[worst_idx]
    );
    println!(
        "  pixel diffs (>0.01: {gt_001}, >0.05: {gt_005}, >0.10: {gt_010} / {}), center(512,512): gpu={center_gpu:.4}, ort={center_ort:.4} | corner(16,16): gpu={corner_gpu:.4}, ort={corner_ort:.4}",
        gpu_mask.len()
    );

    assert!(mean_abs < 0.005, "full model mean_abs_diff {mean_abs} >= 0.005");
    assert!(gt_005 * 1000 < gpu_mask.len() * 5, "too many pixels > 0.05 diff: {gt_005}");
    assert!(center_gpu > 0.99 && corner_gpu < 0.01);
}

#[test]
fn test_benchmark_277_frames() {
    let plan_path = PathBuf::from("/home/kali/models/test/build/graph_plan.json");
    let weights_path = PathBuf::from("/home/kali/models/test/build/weights_fp16.bin");
    if !plan_path.is_file() || !weights_path.is_file() {
        eprintln!("skipping test_benchmark_277_frames: build artifacts not found");
        return;
    }

    let ctx = CudaContext::new(0).expect("CUDA device 0");
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.default_stream();
    let plan = GraphPlan::from_file(&plan_path).expect("load graph_plan.json");
    let batch_plan = plan.batch_plan(1).expect("batch 1 plan").clone();
    let arena = StaticArena::from_plan(ctx, stream, &plan, &weights_path, 1)
        .expect("init StaticArena + weights");
    let mut exec = GraphExecutor::with_precision(arena, &batch_plan, ComputePrecision::F16Accum)
        .expect("init GraphExecutor");

    let input_f16 = load_input_f16();
    exec.arena_mut()
        .upload_f16("image", &input_f16)
        .expect("upload input image");

    for _ in 0..3 {
        let _ = exec.run_until(None).expect("warmup full graph");
    }

    let frames = if cfg!(debug_assertions) { 2 } else { 277 };
    let t0 = Instant::now();
    let mut last_out = None;
    for _ in 0..frames {
        last_out = Some(exec.run_until(None).expect("run frame"));
    }
    let total = t0.elapsed();
    let mask = exec
        .arena()
        .download_f16_by_id(last_out.expect("last output id"))
        .expect("download final mask");
    assert_eq!(mask.len(), 1024 * 1024);
    assert!(mask.iter().all(|v| v.to_f32().is_finite()));

    let total_secs = total.as_secs_f64();
    let avg_ms = (total_secs * 1e3) / frames as f64;
    let fps = frames as f64 / total_secs;
    println!(
        "[Benchmark {frames} frames] total={total_secs:.3} s, avg={avg_ms:.3} ms/frame, throughput={fps:.2} fps"
    );
}
