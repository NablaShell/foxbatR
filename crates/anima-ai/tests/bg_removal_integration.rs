use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anima_ai::{
    apply_mask_and_decontaminate, detect_birefnet_artifacts, detect_model_weights,
    encode_animated_webp, run_matting_pipeline_with_birefnet, AiSessionManager, BirefNetManager,
    ExecutionBackend, InferenceResolution, MattingConfig, MattingParams, MattingProgress,
    ModelKind, OutputFormat, ProcessedFrame, SegmentationEngine,
};

fn build_synthetic_portrait(w: u32, h: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let off = ((y * w + x) * 4) as usize;
            // Clean bright studio/sky background so anime lineart & silhouette stand out clearly.
            let mut r = 242u8;
            let mut g = 246u8;
            let mut b = 252u8;

            // Draw a clearly outlined anime-style head + hair + eyes + shoulders centered at (256, 256).
            let nx = (x as f32 - w as f32 * 0.5) / (w as f32 * 0.5);
            let ny = (y as f32 - h as f32 * 0.5) / (h as f32 * 0.5);

            // Head ellipse centered near (0.0, -0.26)
            let dx_h = nx / 0.22;
            let dy_h = (ny + 0.26) / 0.28;
            let dist_h = dx_h * dx_h + dy_h * dy_h;
            let in_head = dist_h <= 1.0;

            // Hair crown + twin-tail/bangs silhouette
            let dx_hr = nx / 0.28;
            let dy_hr = (ny + 0.34) / 0.26;
            let dist_hr = dx_hr * dx_hr + dy_hr * dy_hr;
            let in_hair = dist_hr <= 1.0 && ny < -0.05;

            // Neck
            let in_neck = nx.abs() <= 0.075 && ny >= -0.04 && ny <= 0.14;

            // Torso / outfit covering (256, 256)
            let dx_b = nx / 0.42;
            let dy_b = (ny - 0.55) / 0.52;
            let dist_b = dx_b * dx_b + dy_b * dy_b;
            let in_torso = dist_b <= 1.0 && ny >= 0.0;

            if in_torso {
                // Vivid anime outfit with dark cel-shaded outline
                if dist_b > 0.90 {
                    r = 25;
                    g = 22;
                    b = 35;
                } else {
                    r = 225;
                    g = 75;
                    b = 110;
                }
            }
            if in_neck || in_head {
                if in_head && dist_h > 0.92 {
                    r = 30;
                    g = 24;
                    b = 30;
                } else {
                    let shade = (1.0 - (nx * nx + dy_h * dy_h) * 0.12).clamp(0.75, 1.0);
                    r = (250.0 * shade) as u8;
                    g = (220.0 * shade) as u8;
                    b = (205.0 * shade) as u8;
                }
            }
            if in_hair {
                r = 65;
                g = 95;
                b = 200;
                if dist_hr > 0.90 {
                    r = 22;
                    g = 28;
                    b = 58;
                }
            }
            if in_head {
                let left_eye = ((nx + 0.075) / 0.032).powi(2) + ((ny + 0.24) / 0.045).powi(2) < 1.0;
                let right_eye = ((nx - 0.075) / 0.032).powi(2) + ((ny + 0.24) / 0.045).powi(2) < 1.0;
                let mouth = nx.abs() < 0.045 && (ny + 0.12).abs() < 0.010;
                if left_eye || right_eye {
                    r = 25;
                    g = 40;
                    b = 130;
                } else if mouth {
                    r = 180;
                    g = 70;
                    b = 85;
                }
            }

            rgba[off] = r;
            rgba[off + 1] = g;
            rgba[off + 2] = b;
            rgba[off + 3] = 255;
        }
    }
    rgba
}

#[test]
fn test_burn_single_frame_gpu_inference_without_ort() {
    // Ensure no ORT_DYLIB_PATH environment variable is relied on.
    assert!(
        std::env::var_os("ORT_DYLIB_PATH").is_none(),
        "test expects ORT_DYLIB_PATH to be unset"
    );

    let weights_path: PathBuf =
        detect_model_weights(None).expect("isnet-anime_1024.bpk should be detected automatically");
    assert!(weights_path.is_file());

    let w = 512u32;
    let h = 512u32;
    let orig = build_synthetic_portrait(w, h);

    let mut mgr = AiSessionManager::new();
    let raw_mask = mgr
        .infer_single_frame_raw_mask(
            &weights_path,
            ModelKind::Auto,
            InferenceResolution::Detailed1024,
            &orig,
            w,
            h,
        )
        .expect("Burn GPU single-frame inference failed");

    assert_eq!(mgr.detected_kind(), Some(ModelKind::IsNetAnime));
    assert!(mgr.active_backend().is_gpu());
    #[cfg(feature = "cuda")]
    assert_eq!(mgr.active_backend(), ExecutionBackend::Cuda);
    #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
    assert_eq!(mgr.active_backend(), ExecutionBackend::Wgpu);

    assert_eq!(raw_mask.len(), (w * h) as usize);
    println!(
        "Burn integration backend={:?}, summary={}",
        mgr.active_backend(),
        mgr.provider_summary()
    );

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum_v = 0.0f64;
    for &v in &raw_mask {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum_v += v as f64;
    }
    let mean_v = sum_v / raw_mask.len() as f64;
    println!("raw_mask stats (512x512): min={min_v:.4}, max={max_v:.4}, mean={mean_v:.4}");

    let mut out = orig.clone();
    let params = MattingParams::default();
    apply_mask_and_decontaminate(&mut out, &raw_mask, w as usize, h as usize, &params);

    let alpha_at = |x: u32, y: u32| -> u8 { out[((y * w + x) * 4 + 3) as usize] };
    let corners = [
        alpha_at(0, 0),
        alpha_at(511, 0),
        alpha_at(0, 511),
        alpha_at(511, 511),
    ];
    let center = alpha_at(256, 256);
    println!("alpha corners={corners:?}, center(256,256)={center}");

    for (i, &a) in corners.iter().enumerate() {
        assert!(a < 30, "corner #{i} alpha={a} expected < 30");
    }
    assert!(
        center > 200,
        "center(256,256) alpha={center} expected > 200"
    );

    // Verify full MattingConfig pipeline in memory on synthetic portrait PNG.
    let tmp_png = std::env::temp_dir().join(format!("anima-ai-burn-{}.png", std::process::id()));
    let img_buf = image::RgbaImage::from_raw(w, h, orig).expect("rgba buffer");
    img_buf.save(&tmp_png).expect("save temp synthetic png");
    let (prog_tx, _prog_rx) = std::sync::mpsc::channel();
    let cfg = anima_ai::MattingConfig {
        input_path: tmp_png.clone(),
        model_path: weights_path.clone(),
        model_kind: ModelKind::Auto,
        resolution: InferenceResolution::Detailed1024,
        params,
        auto_crop: true,
        ..Default::default()
    };
    let session_arc = std::sync::Arc::new(std::sync::Mutex::new(AiSessionManager::new()));
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let asset = anima_ai::run_matting_pipeline(cfg, session_arc, cancel, &prog_tx)
        .expect("run_matting_pipeline should succeed with Burn GPU");
    let _ = std::fs::remove_file(&tmp_png);
    println!(
        "pipeline output: {}x{}, {} frames, {} bytes",
        asset.width,
        asset.height,
        asset.frame_count,
        asset.bytes.len()
    );
    assert!(asset.width > 0 && asset.height > 0 && asset.width < w);
}

#[test]
fn test_burn_10_frame_batch_profiling() {
    assert!(
        std::env::var_os("ORT_DYLIB_PATH").is_none(),
        "test expects ORT_DYLIB_PATH to be unset"
    );

    let weights_path: PathBuf =
        detect_model_weights(None).expect("isnet-anime_1024.bpk should be detected automatically");
    assert!(weights_path.is_file());

    let w = 512u32;
    let h = 512u32;
    let base = build_synthetic_portrait(w, h);
    let frames: Vec<Vec<u8>> = (0..10)
        .map(|idx| {
            let mut f = base.clone();
            let delta = (idx * 3) as u8;
            for px in f.chunks_exact_mut(4) {
                px[0] = px[0].saturating_sub(delta % 7);
            }
            f
        })
        .collect();
    let refs: Vec<(&[u8], u32, u32)> = frames.iter().map(|f| (f.as_slice(), w, h)).collect();

    let mut mgr = AiSessionManager::new();

    // 1) Benchmark 10 frames at 512x512 (Fast512, FP16, batch=4).
    mgr.ensure_loaded(
        &weights_path,
        ModelKind::Auto,
        InferenceResolution::Fast512,
    )
    .expect("ensure_loaded(Fast512) failed");
    println!(
        "[bench-512] backend={:?}, summary={}",
        mgr.active_backend(),
        mgr.provider_summary()
    );
    assert!(mgr.active_backend().is_gpu());
    let _ = mgr
        .infer_mask_batch(&[(&frames[0], w, h)], ModelKind::Auto)
        .expect("warmup 512 failed");

    let t0 = Instant::now();
    let mut masks_512 = Vec::with_capacity(frames.len());
    for chunk in refs.chunks(4) {
        let mut out = mgr
            .infer_mask_batch(chunk, ModelKind::Auto)
            .expect("infer_mask_batch(512) failed");
        masks_512.append(&mut out);
    }
    let total_512_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let per_frame_512_ms = total_512_ms / frames.len() as f64;
    println!(
        "[bench-10f-512x512-fp16-batch4] total={total_512_ms:.1}ms, avg_per_frame={per_frame_512_ms:.1}ms ({:.2} fps)",
        1000.0 / per_frame_512_ms
    );
    assert_eq!(masks_512.len(), 10);
    for (idx, (mask, mw, mh)) in masks_512.iter().enumerate() {
        assert_eq!((*mw, *mh), (512, 512), "512 frame {idx} dims");
        assert_eq!(mask.len(), 512 * 512);
        assert!(mask.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    // 2) Benchmark 10 frames at 1024x1024 (Detailed1024, FP16, batch=4) & verify segmentation quality.
    mgr.ensure_loaded(
        &weights_path,
        ModelKind::Auto,
        InferenceResolution::Detailed1024,
    )
    .expect("ensure_loaded(Detailed1024) failed");
    println!(
        "[bench-1024] backend={:?}, summary={}",
        mgr.active_backend(),
        mgr.provider_summary()
    );
    let _ = mgr
        .infer_mask_batch(&[(&frames[0], w, h)], ModelKind::Auto)
        .expect("warmup 1024 failed");

    let t1 = Instant::now();
    let mut masks_1024 = Vec::with_capacity(frames.len());
    for chunk in refs.chunks(4) {
        let mut out = mgr
            .infer_mask_batch(chunk, ModelKind::Auto)
            .expect("infer_mask_batch(1024) failed");
        masks_1024.append(&mut out);
    }
    let total_1024_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let per_frame_1024_ms = total_1024_ms / frames.len() as f64;
    println!(
        "[bench-10f-1024x1024-fp16-batch4] total={total_1024_ms:.1}ms, avg_per_frame={per_frame_1024_ms:.1}ms ({:.2} fps)",
        1000.0 / per_frame_1024_ms
    );
    assert_eq!(masks_1024.len(), 10);
    for (idx, (mask, mw, mh)) in masks_1024.iter().enumerate() {
        assert_eq!((*mw, *mh), (1024, 1024), "1024 frame {idx} dims");
        assert_eq!(mask.len(), 1024 * 1024);
        let corner = mask[0];
        let center = mask[512 * 1024 + 512];
        assert!(
            corner < 0.15 && center > 0.75,
            "1024 frame {idx}: expected fg/bg separation, got corner={corner:.3}, center={center:.3}"
        );
    }
}

#[cfg(feature = "birefnet-cuda")]
#[test]
fn test_birefnet_cuda_lazy_load_pipeline_and_watchdog() {
    let Some(arts) = detect_birefnet_artifacts(None) else {
        eprintln!("skipping test_birefnet_cuda_lazy_load_pipeline_and_watchdog: artifacts not found");
        return;
    };
    if !BirefNetManager::is_cuda_available() {
        eprintln!("skipping test_birefnet_cuda_lazy_load_pipeline_and_watchdog: CUDA unavailable");
        return;
    }

    let mgr = BirefNetManager::with_idle_timeout(Duration::from_millis(800));
    assert!(!mgr.is_loaded(), "must start unloaded (lazy load)");
    assert_eq!(mgr.vram_bytes(), 0);

    // Build a 2-frame Animated WebP (with distinct frames so WebP keeps both frames).
    let w = 512u32;
    let h = 512u32;
    let orig0 = build_synthetic_portrait(w, h);
    let mut orig1 = orig0.clone();
    for px in orig1.chunks_exact_mut(4) {
        px[0] = px[0].saturating_sub(8);
        px[2] = px[2].saturating_sub(4);
    }
    let webp_bytes = encode_animated_webp(
        &[
            ProcessedFrame {
                w,
                h,
                rgba: orig0,
                delay_ms: 80,
            },
            ProcessedFrame {
                w,
                h,
                rgba: orig1,
                delay_ms: 80,
            },
        ],
        90.0,
    )
    .expect("encode 2-frame webp");
    let tmp_webp =
        std::env::temp_dir().join(format!("anima-birefnet-pipe-{}.webp", std::process::id()));
    std::fs::write(&tmp_webp, &webp_bytes).expect("write temp webp");

    let session_arc = Arc::new(Mutex::new(AiSessionManager::new()));
    let cancel = Arc::new(AtomicBool::new(false));
    let (prog_tx, prog_rx) = std::sync::mpsc::channel();

    let cfg = MattingConfig {
        input_path: tmp_webp.clone(),
        engine: SegmentationEngine::BiRefNetCuda,
        birefnet_plan_path: arts.plan_path.clone(),
        birefnet_weights_path: arts.weights_path.clone(),
        output_format: OutputFormat::AnimatedWebP,
        auto_crop: true,
        ..Default::default()
    };

    let asset = run_matting_pipeline_with_birefnet(
        cfg.clone(),
        Arc::clone(&session_arc),
        mgr.clone(),
        Arc::clone(&cancel),
        &prog_tx,
    )
    .expect("BiRefNet streaming pipeline failed");

    assert_eq!(asset.frame_count, 2);
    assert!(asset.width > 0 && asset.height > 0 && asset.width < w);
    assert!(mgr.is_loaded(), "BiRefNet should remain loaded right after inference");
    assert!(
        mgr.vram_bytes() > 1_800_000_000,
        "expected ~1.95 GiB VRAM allocation, got {}",
        mgr.vram_bytes()
    );

    let mut saw_started = false;
    let mut saw_frame_progress = false;
    let mut saw_preview = false;
    let mut saw_encoding = false;
    while let Ok(msg) = prog_rx.try_recv() {
        match msg {
            MattingProgress::Started { total_hint } => {
                assert_eq!(total_hint, Some(2));
                saw_started = true;
            }
            MattingProgress::FrameProgress {
                frames_done,
                total_hint,
                fps,
                ..
            } => {
                assert!(frames_done >= 1);
                assert_eq!(total_hint, Some(2));
                assert!(fps > 0.0);
                saw_frame_progress = true;
            }
            MattingProgress::PreviewFrame { .. } => {
                saw_preview = true;
            }
            MattingProgress::Encoding { frames_done, .. } => {
                assert_eq!(frames_done, 2);
                saw_encoding = true;
            }
            _ => {}
        }
    }
    assert!(saw_started && saw_frame_progress && saw_preview && saw_encoding);

    // Verify cancellation token aborts cleanly.
    let cancel_now = Arc::new(AtomicBool::new(true));
    let (cancel_tx, _cancel_rx) = std::sync::mpsc::channel();
    let cancelled = run_matting_pipeline_with_birefnet(
        cfg,
        session_arc,
        mgr.clone(),
        cancel_now,
        &cancel_tx,
    );
    assert!(cancelled.is_err());

    let _ = std::fs::remove_file(&tmp_webp);

    // Verify idle watchdog drops Option<BirefNetEngine> to None and frees VRAM.
    let deadline = Instant::now() + Duration::from_secs(3);
    while mgr.is_loaded() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        !mgr.is_loaded(),
        "idle watchdog should have unloaded BiRefNet VRAM"
    );
    assert_eq!(mgr.vram_bytes(), 0);
}
