use bellows_metal::{
    DetRng, GemmKind, GemmLayout, GemmRunParams, MetalGemmContext, T2GemmCase, compare_vs_f64,
    finite_diff_check_grads, gemm_ref_f64, select_dw_gemm_strategy, t2_gemm_cases,
};

#[test]
fn gemm_ref_f64_matches_nn_nt_tn_identities() {
    let m = 13usize;
    let k = 17usize;
    let n = 11usize;
    let mut rng = DetRng::new(12345);
    let x = rng.fill_vec(m * k, 1.0);
    let w = rng.fill_vec(k * n, 0.5);
    let g = rng.fill_vec(m * n, 0.25);

    // Build explicit transposes for cross-checking NT and TN against NN.
    let mut w_t = vec![0.0_f32; n * k];
    for r in 0..k {
        for c in 0..n {
            w_t[c * k + r] = w[r * n + c];
        }
    }
    let mut x_t = vec![0.0_f32; k * m];
    for r in 0..m {
        for c in 0..k {
            x_t[c * m + r] = x[r * k + c];
        }
    }

    // dX = G * W^T (physical W is [K, N], so W^T is [N, K]; wait: in NT, B_phys is [N_out, K_red])
    // For dX [M, K] = G [M, N] * W^T [N, K]: physical B in NT has shape [K_out=K, N_red=N] = W [K, N]!
    let dx_nt = gemm_ref_f64(GemmLayout::NT, m, k, n, &g, n, &w, n);
    let dx_nn = gemm_ref_f64(GemmLayout::NN, m, k, n, &g, n, &w_t, k);
    for (a, b) in dx_nt.iter().zip(&dx_nn) {
        assert!((a - b).abs() < 1e-12, "NT vs NN mismatch: {a} vs {b}");
    }

    // dW [K, N] = X^T [K, M] * G [M, N]: physical A in TN has shape [M_red=M, K_out=K] = X [M, K]!
    let dw_tn = gemm_ref_f64(GemmLayout::TN, k, n, m, &x, k, &g, n);
    let dw_nn = gemm_ref_f64(GemmLayout::NN, k, n, m, &x_t, m, &g, n);
    for (a, b) in dw_tn.iter().zip(&dw_nn) {
        assert!((a - b).abs() < 1e-12, "TN vs NN mismatch: {a} vs {b}");
    }
}

#[test]
fn finite_diff_oracle_passes_for_exact_f32_gradients() {
    let m = 24usize;
    let k = 19usize;
    let n = 15usize;
    let mut rng = DetRng::new(98765);
    let x = rng.fill_vec(m * k, 1.0);
    let w = rng.fill_vec(k * n, 0.1);
    let g = rng.fill_vec(m * n, 0.1);

    let dx_f32: Vec<f32> = gemm_ref_f64(GemmLayout::NT, m, k, n, &g, n, &w, n)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let dw_f32: Vec<f32> = gemm_ref_f64(GemmLayout::TN, k, n, m, &x, k, &g, n)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let (dx_res, dw_res) =
        finite_diff_check_grads(m, k, n, &x, &w, &g, &dx_f32, &dw_f32, 4, 1e-3, 1e-5);
    assert!(dx_res.passed, "dX FD failed: {dx_res:?}");
    assert!(dw_res.passed, "dW FD failed: {dw_res:?}");
}

#[test]
fn strided_sentinel_padding_does_not_corrupt_reference() {
    let mut case = T2GemmCase::contiguous(
        "test_strided",
        "test",
        "test",
        "fwd_Y",
        GemmLayout::NN,
        9,
        7,
        11,
        0,
        42,
        1.0,
        0.5,
    );
    let (a_contig, b_contig) = case.generate_inputs();
    let ref_contig = gemm_ref_f64(GemmLayout::NN, 9, 7, 11, &a_contig, 11, &b_contig, 7);

    case.lda = 16;
    case.ldb = 12;
    case.ldc = 12;
    let (a_str, b_str) = case.generate_inputs();
    let ref_str = gemm_ref_f64(GemmLayout::NN, 9, 7, 11, &a_str, 16, &b_str, 12);

    let ref_str_f32: Vec<f32> = ref_str.iter().map(|&v| v as f32).collect();
    let stats = compare_vs_f64(&ref_str_f32, 9, 7, 7, &ref_contig, 1e-6, 1e-6);
    assert!(stats.all_finite);
    assert!(stats.rel_l2 < 1e-6, "strided mismatch: {stats:?}");
}

#[test]
fn t2_primary_flops_match_training_step_budget() {
    let cases = t2_gemm_cases();
    let primary_flops: f64 = cases
        .iter()
        .filter(|c| c.group == "primary_b64_d512")
        .map(|c| c.flops() * (c.calls_per_step as f64))
        .sum();
    let mlp_flops: f64 = cases
        .iter()
        .filter(|c| {
            c.group == "primary_b64_d512" && (c.family == "mlp_fc1" || c.family == "mlp_fc2")
        })
        .map(|c| c.flops() * (c.calls_per_step as f64))
        .sum();
    // Exact linear GEMM FLOPs for B=64, T=128, L=4, D=512, F=2048, V=256:
    // 6 * 8192 * (4 * (4*512^2 + 2*512*2048) + 512*256) = 624,917,741,568
    let expected_linear = 624_917_741_568.0_f64;
    assert!(
        (primary_flops - expected_linear).abs() < 1.0,
        "primary_flops={primary_flops} expected={expected_linear}"
    );
    // MLP share of total step matmul FLOPs (650,687,545,344): 63.37%
    let total_step_flops = 650_687_545_344.0_f64;
    let mlp_pct = (mlp_flops / total_step_flops) * 100.0;
    assert!((mlp_pct - 63.37).abs() < 0.05, "mlp_pct={mlp_pct}");
}

#[test]
fn dw_strategy_routes_swap_t_and_splitk_as_qualified() {
    // Milestone 1 (allow_splitk = false):
    // fc1_dw (512x2048, K=8192) triggers MpsF32SwapT; fc2_dw, qkvo_dw, lm_dw use MpsF32.
    assert_eq!(
        select_dw_gemm_strategy(512, 2048, 8192, false, true),
        (GemmKind::MpsF32SwapT, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(2048, 512, 8192, false, true),
        (GemmKind::MpsF32, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(512, 512, 8192, false, true),
        (GemmKind::MpsF32, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(512, 256, 8192, false, true),
        (GemmKind::MpsF32, 1)
    );

    // Milestone 2 (allow_splitk = true, 16-byte aligned offsets):
    // Small-output tall-K dW shapes route to w64_f32 Split-K; large-output dW stays on MPS.
    assert_eq!(
        select_dw_gemm_strategy(512, 256, 8192, true, true),
        (GemmKind::W64F32_128x64, 16)
    );
    assert_eq!(
        select_dw_gemm_strategy(128, 512, 8192, true, true),
        (GemmKind::W64F32_64x64, 8)
    );
    assert_eq!(
        select_dw_gemm_strategy(512, 128, 8192, true, true),
        (GemmKind::W64F32_128x64, 16)
    );
    assert_eq!(
        select_dw_gemm_strategy(128, 128, 1024, true, true),
        (GemmKind::W64F32_64x64, 8)
    );
    assert_eq!(
        select_dw_gemm_strategy(512, 512, 8192, true, true),
        (GemmKind::MpsF32, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(512, 2048, 8192, true, true),
        (GemmKind::MpsF32SwapT, 1)
    );
    // Wide-output TN shapes with M < N && N >= 1024 must route to MpsF32SwapT even when
    // M * N <= 512 * 256, and tiny degenerate shapes stay on MpsF32.
    assert_eq!(
        select_dw_gemm_strategy(64, 2048, 8192, true, true),
        (GemmKind::MpsF32SwapT, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(16, 4096, 4096, true, true),
        (GemmKind::MpsF32SwapT, 1)
    );
    assert_eq!(
        select_dw_gemm_strategy(8, 8, 2048, true, true),
        (GemmKind::MpsF32, 1)
    );
    // Unaligned offsets disable w64_f32 Split-K safely.
    assert_eq!(
        select_dw_gemm_strategy(512, 256, 8192, true, false),
        (GemmKind::MpsF32, 1)
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_validation_rejects_zero_dims_bad_strides_and_zero_iters() {
    const HEADLESS_VEGA: u64 = 0x0000_0001_0000_0c47;
    let ctx = MetalGemmContext::new(HEADLESS_VEGA).expect("open headless Vega II");
    assert_eq!(ctx.info().registry_id_dec, HEADLESS_VEGA);
    assert_eq!(ctx.info().thread_execution_width, 64);

    let mut bad_zero = GemmRunParams::contiguous(GemmKind::W64F32_64x64, GemmLayout::NN, 0, 16, 16);
    bad_zero.warmup_iters = 0;
    bad_zero.bench_iters = 1;
    assert!(
        ctx.bench_gemm(&bad_zero, &[], &vec![0.0; 256]).is_err(),
        "M=0 should return Err"
    );

    let mut bad_k0 =
        GemmRunParams::contiguous(GemmKind::LlamaW64Nk32AccF32, GemmLayout::NN, 16, 16, 0);
    bad_k0.warmup_iters = 0;
    bad_k0.bench_iters = 1;
    assert!(
        ctx.bench_gemm(&bad_k0, &[], &[]).is_err(),
        "K=0 should return Err"
    );

    let mut bad_iters =
        GemmRunParams::contiguous(GemmKind::W64F32_64x64, GemmLayout::NN, 16, 16, 16);
    bad_iters.warmup_iters = 0;
    bad_iters.bench_iters = 0;
    assert!(
        ctx.bench_gemm(&bad_iters, &vec![1.0; 256], &vec![1.0; 256])
            .is_err(),
        "bench_iters=0 should return Err"
    );

    let mut bad_ld = GemmRunParams::contiguous(GemmKind::W64F32_64x64, GemmLayout::NN, 16, 16, 16);
    bad_ld.lda = 8; // smaller than K=16!
    bad_ld.warmup_iters = 0;
    bad_ld.bench_iters = 1;
    assert!(
        ctx.bench_gemm(&bad_ld, &vec![1.0; 256], &vec![1.0; 256])
            .is_err(),
        "lda < cols should return Err"
    );

    let mut bad_llama =
        GemmRunParams::contiguous(GemmKind::LlamaW64C7Bk64AccF32, GemmLayout::NT, 64, 64, 64);
    bad_llama.lda = 65;
    bad_llama.warmup_iters = 0;
    bad_llama.bench_iters = 1;
    let res = ctx.bench_gemm(&bad_llama, &vec![0.1; 64 * 65], &vec![0.1; 64 * 64]);
    assert!(
        res.is_err(),
        "llama C7 with unaligned lda=65 should return Err instead of unaligned float4 load"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_strict_fp32_edge_cases_and_splitk_on_vega() {
    const HEADLESS_VEGA: u64 = 0x0000_0001_0000_0c47;
    let ctx = MetalGemmContext::new(HEADLESS_VEGA).expect("open headless Vega II");

    // Tiny, non-aligned, K < split_k, and unaligned non-multiple-of-4 padded strides
    let shapes = [
        (
            "tiny_1x1x1",
            1usize,
            1usize,
            1usize,
            0usize,
            0usize,
            0usize,
            1usize,
        ),
        ("tiny_3x5x7", 3, 5, 7, 0, 0, 0, 1),
        ("k_lt_splitk", 131, 67, 5, 3, 5, 7, 16),
        ("unaligned_sk8", 133, 129, 77, 3, 5, 7, 8),
        ("large_k_odd_sk16", 131, 67, 1027, 5, 3, 9, 16),
    ];

    for (label, m, n, k, pad_a, pad_b, pad_c, sk) in shapes {
        for layout in [GemmLayout::NN, GemmLayout::NT, GemmLayout::TN] {
            let mut case = T2GemmCase::contiguous(
                label, "test", "test", "op", layout, m, n, k, 0, 0xABCD, 1.0, 0.2,
            );
            case.lda += pad_a;
            case.ldb += pad_b;
            case.ldc += pad_c;
            let (host_a, host_b) = case.generate_inputs();
            let ref_f64 = gemm_ref_f64(layout, m, n, k, &host_a, case.lda, &host_b, case.ldb);

            for kind in [
                GemmKind::MpsF32,
                GemmKind::MpsF32SwapT,
                GemmKind::W64F32_128x128,
                GemmKind::W64F32_128x64,
                GemmKind::W64F32_64x64,
            ] {
                let split_k = if kind.supports_split_k() { sk } else { 1 };
                let params = GemmRunParams {
                    kind,
                    layout,
                    m,
                    n,
                    k,
                    lda: case.lda,
                    ldb: case.ldb,
                    ldc: case.ldc,
                    split_k,
                    swizzle_w: 8,
                    warmup_iters: 1,
                    bench_iters: 1,
                };
                let (host_c, _) = ctx
                    .bench_gemm(&params, &host_a, &host_b)
                    .unwrap_or_else(|e| panic!("{label} {layout:?} {kind:?} sk={split_k}: {e}"));
                let stats = compare_vs_f64(&host_c, m, n, case.ldc, &ref_f64, 1e-4, 1e-3);
                assert!(
                    stats.all_finite && stats.rel_l2 <= 1e-5,
                    "{label} {layout:?} {kind:?} sk={split_k} failed: {stats:?}"
                );
                // Verify padded output columns [n..ldc) were never clobbered.
                for r in 0..m {
                    for c in n..case.ldc {
                        assert_eq!(
                            host_c[r * case.ldc + c],
                            0.0,
                            "{label} {layout:?} {kind:?} sk={split_k} clobbered C padding at ({r}, {c})"
                        );
                    }
                }
            }
        }
    }
}
