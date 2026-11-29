use std::path::PathBuf;

use birefnet_cuda::{
    ComputePrecision, CublasOps, GraphPlan, StaticArena,
};
use cudarc::cublas::sys::cublasMath_t;
use cudarc::driver::CudaContext;
use cudarc::nvrtc::Ptx;
use half::f16;

fn cpu_matmul_f16(a: &[f16], b: &[f16], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[row * k + p].to_f32() * b[p * n + col].to_f32();
            }
            out[row * n + col] = acc;
        }
    }
    out
}

#[test]
fn test_ptx_build_and_cublas_fp16_matmul() {
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();

    // 1. Verify build.rs compiled kernels/smoke.cu -> $OUT_DIR/smoke.ptx with sm_75.
    let ptx_dir = PathBuf::from(env!("BIREFNET_PTX_DIR"));
    let smoke_ptx = ptx_dir.join("smoke.ptx");
    assert!(
        smoke_ptx.is_file(),
        "expected compiled PTX at {}",
        smoke_ptx.display()
    );
    let module = ctx
        .load_module(Ptx::from_file(&smoke_ptx))
        .expect("load compiled sm_75 smoke.ptx");
    let _func = module
        .load_function("birefnet_noop")
        .expect("load birefnet_noop kernel");

    // 2. Verify CublasOps uses CUBLAS_DEFAULT_MATH and computes accurate FP16 2D & batched MatMul.
    let cublas = CublasOps::with_precision(stream.clone(), ComputePrecision::F32Accum)
        .expect("init CudaBlas");
    assert_eq!(
        cublas.math_mode().expect("query cublas math mode"),
        cublasMath_t::CUBLAS_DEFAULT_MATH
    );

    // Synthetic arena plan for standalone 4D batched MatMul: [2, 3, 4, 5] @ [2, 3, 5, 6] -> [2, 3, 4, 6]
    let plan_json = r#"{
        "schema": "birefnet-aot-plan/v1",
        "source_model": "synthetic",
        "input": {"name": "a", "shape": [2, 3, 4, 5], "dtype": "float16"},
        "outputs": [{"name": "c", "shape": [2, 3, 4, 6], "dtype": "float16"}],
        "weights": {
            "file": "unused.bin",
            "alignment": 128,
            "file_bytes": 128,
            "fp16_bytes": 0,
            "native_bytes": 0,
            "unique_tensors": 0,
            "total_tensors": 0,
            "tensors": {}
        },
        "plans": {
            "1": {
                "batch_size": 1,
                "projected": false,
                "projection_note": null,
                "arena": {
                    "alignment": 256,
                    "peak_bytes": 1280,
                    "total_requested_bytes": 888,
                    "reuse_factor": 1.0,
                    "tensors": {
                        "a": {"shape": [2, 3, 4, 5], "dtype": "float16", "nbytes": 240, "offset": 0, "reserved": 256, "first_node": -1, "last_node": 0},
                        "b": {"shape": [2, 3, 5, 6], "dtype": "float16", "nbytes": 360, "offset": 256, "reserved": 512, "first_node": -1, "last_node": 0},
                        "c": {"shape": [2, 3, 4, 6], "dtype": "float16", "nbytes": 288, "offset": 768, "reserved": 512, "first_node": 0, "last_node": 1}
                    }
                },
                "input": {"name": "a", "shape": [2, 3, 4, 5], "dtype": "float16"},
                "outputs": [{"name": "c", "shape": [2, 3, 4, 6], "dtype": "float16"}],
                "nodes": []
            }
        }
    }"#;
    let plan: GraphPlan = serde_json::from_str(plan_json).expect("parse synthetic GraphPlan");
    let mut arena = StaticArena::from_plan_with_zeroed_weights(ctx, stream, &plan, 1)
        .expect("init synthetic arena");

    let a_host: Vec<f16> = (0..120)
        .map(|i| f16::from_f32(((i as f32) * 0.13).sin()))
        .collect();
    let b_host: Vec<f16> = (0..180)
        .map(|i| f16::from_f32(((i as f32) * 0.17).cos()))
        .collect();
    arena.upload_f16("a", &a_host).expect("upload a");
    arena.upload_f16("b", &b_host).expect("upload b");

    arena
        .with_output_name("c", |reads, out| {
            let a_view = reads.view_by_name("a")?;
            let b_view = reads.view_by_name("b")?;
            cublas.matmul(&a_view, &b_view, out)
        })
        .expect("batched fp16 matmul");

    let c_host = arena.download_f16("c").expect("download c");
    for batch in 0..6 {
        let a_slice = &a_host[batch * 20..(batch + 1) * 20];
        let b_slice = &b_host[batch * 30..(batch + 1) * 30];
        let expected = cpu_matmul_f16(a_slice, b_slice, 4, 5, 6);
        let got = &c_host[batch * 24..(batch + 1) * 24];
        for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            let diff = (g.to_f32() - e).abs();
            assert!(
                diff < 5e-3,
                "batch {batch} idx {idx}: got {}, expected {e} (diff={diff})",
                g.to_f32()
            );
        }
    }
}

#[test]
fn test_real_birefnet_arena_weights_and_matmul() {
    let plan_path = std::env::var("BIREFNET_PLAN_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/kali/models/test/build/graph_plan.json"));
    let weights_path = std::env::var("BIREFNET_WEIGHTS_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/kali/models/test/build/weights_fp16.bin"));

    if !plan_path.is_file() || !weights_path.is_file() {
        eprintln!(
            "skipping real model test: {} or {} not found",
            plan_path.display(),
            weights_path.display()
        );
        return;
    }

    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();
    let cublas = CublasOps::new(stream.clone()).expect("init CudaBlas");

    let mut arena = StaticArena::load(ctx, stream.clone(), &plan_path, &weights_path, 1)
        .expect("allocate static VRAM arena and upload weights_fp16.bin");

    assert_eq!(arena.arena_peak_bytes(), 1_461_714_944);
    assert_eq!(arena.weights_file_bytes(), 492_738_950);
    assert_eq!(arena.total_vram_bytes(), 1_954_453_894);

    // Resolve a real Gemm/MatMul pair from BiRefNet:
    // `_v_32308` [69696, 192] (activation) @ `onnx::MatMul_37293` [192, 576] (weight) -> `_v_32566` [69696, 576]
    let m = 69_696usize;
    let k = 192usize;
    let n = 576usize;

    let mut a_host = vec![f16::ZERO; m * k];
    // Populate first 4 rows with deterministic test pattern; remaining rows stay zero.
    for r in 0..4 {
        for c in 0..k {
            a_host[r * k + c] = f16::from_f32(((r * k + c) as f32 * 0.031).sin());
        }
    }
    arena
        .upload_f16("_v_32308", &a_host)
        .expect("upload activation _v_32308");

    // Download the real weight matrix slice on host for CPU reference check of the first 4 rows.
    let w_host = {
        let w_view = arena
            .resolve_by_name("onnx::MatMul_37293")
            .expect("resolve weight onnx::MatMul_37293");
        assert_eq!(w_view.shape(), &[k, n]);
        stream
            .clone_dtoh(&w_view.as_f16().expect("f16 weight"))
            .expect("download weight for reference")
    };

    arena
        .with_output_name("_v_32566", |reads, out| {
            let a_view = reads.view_by_name("_v_32308")?;
            let w_view = reads.view_by_name("onnx::MatMul_37293")?;
            cublas.matmul(&a_view, &w_view, out)
        })
        .expect("execute FP16 MatMul against real BiRefNet weight");

    let out_gpu = arena
        .download_f16("_v_32566")
        .expect("download _v_32566");
    let expected = cpu_matmul_f16(&a_host[..4 * k], &w_host, 4, k, n);

    for r in 0..4 {
        for c in 0..n {
            let idx = r * n + c;
            let got = out_gpu[idx].to_f32();
            let exp = expected[idx];
            let diff = (got - exp).abs();
            assert!(
                diff <= 1e-2 + exp.abs() * 2e-3,
                "mismatch at ({r}, {c}): got={got}, expected={exp}, diff={diff}"
            );
        }
    }
}
