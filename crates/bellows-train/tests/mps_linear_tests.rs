use bellows_metal::DetRng;
use bellows_train::metal_linear::{
    LinearAccelMode, MetalOpMode, attn_accel_mode, bellows_causal_attn_tensor,
    bellows_embedding_tensor, bellows_linear_tensor, bias_grad_accel_mode, emb_bwd_accel_mode,
    linear_accel_mode, set_attn_accel_mode, set_bias_grad_accel_mode, set_emb_bwd_accel_mode,
    set_linear_accel_mode,
};
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use bellows_train::metal_linear::{
    PrecisionMode, bellows_amp_linear_tensor, bellows_amp_qkv_attn_tensor, bellows_gelu_tensor,
    bellows_layernorm_tensor, linear_accel_stats, reset_linear_accel_stats, set_gelu_accel_mode,
    set_ln_accel_mode, set_precision_mode, wgpu_metal_async_error_count,
    wgpu_metal_audit_t4_pipelines, wgpu_metal_audit_t5_pipelines,
};
use bellows_train::telemetry::make_flex_device;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::tensor::activation::gelu;
use burn::tensor::activation::softmax;
use burn::tensor::{Bool, Int, Tensor, TensorData};

fn to_vec_f32<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.to_data().try_to_vec::<f32>().expect("expected f32")
}

fn rel_l2_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x}, {y}");
        let d = (x as f64 - y as f64).abs();
        max_abs = max_abs.max(d);
        diff_sq += d * d;
        ref_sq += (y as f64) * (y as f64);
    }
    let rel = if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt()
    } else {
        diff_sq.sqrt()
    };
    (max_abs, rel)
}

#[test]
fn extension_matches_stock_linear_forward_and_backward_on_flex() {
    let device = make_flex_device();
    let mut rng = DetRng::new(0xBEEF_1001);
    let x_vals = rng.fill_vec(2 * 5 * 7, 1.0);
    let w_vals = rng.fill_vec(7 * 11, 0.2);
    let b_vals = rng.fill_vec(11, 0.1);
    let g_vals = rng.fill_vec(2 * 5 * 11, 0.3);

    for with_bias in [true, false] {
        let x_ref = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 5, 7]), &device)
            .require_grad();
        let w_ref = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [7, 11]), &device)
            .require_grad();
        let b_ref = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [11]), &device).require_grad()
        });
        let g = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 5, 11]), &device);

        let y_ref = burn::tensor::module::linear(x_ref.clone(), w_ref.clone(), b_ref.clone());
        let loss_ref = (y_ref.clone() * g.clone()).sum();
        let grads_ref = loss_ref.backward();

        let x_ext = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 5, 7]), &device)
            .require_grad();
        let w_ext = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [7, 11]), &device)
            .require_grad();
        let b_ext = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [11]), &device).require_grad()
        });

        let y_ext = bellows_linear_tensor(x_ext.clone(), w_ext.clone(), b_ext.clone());
        let loss_ext = (y_ext.clone() * g).sum();
        let grads_ext = loss_ext.backward();

        let (y_max, y_rel) = rel_l2_diff(&to_vec_f32(&y_ext), &to_vec_f32(&y_ref));
        assert!(y_max <= 1e-6 && y_rel <= 1e-6, "y diff {y_max} {y_rel}");

        let dx_ref = x_ref.grad(&grads_ref).unwrap();
        let dx_ext = x_ext.grad(&grads_ext).unwrap();
        let (dx_max, dx_rel) = rel_l2_diff(&to_vec_f32(&dx_ext), &to_vec_f32(&dx_ref));
        assert!(
            dx_max <= 1e-6 && dx_rel <= 1e-6,
            "dx diff {dx_max} {dx_rel}"
        );

        let dw_ref = w_ref.grad(&grads_ref).unwrap();
        let dw_ext = w_ext.grad(&grads_ext).unwrap();
        let (dw_max, dw_rel) = rel_l2_diff(&to_vec_f32(&dw_ext), &to_vec_f32(&dw_ref));
        assert!(
            dw_max <= 1e-6 && dw_rel <= 1e-6,
            "dw diff {dw_max} {dw_rel}"
        );

        if with_bias {
            let db_ref = b_ref.as_ref().unwrap().grad(&grads_ref).unwrap();
            let db_ext = b_ext.as_ref().unwrap().grad(&grads_ext).unwrap();
            let (db_max, db_rel) = rel_l2_diff(&to_vec_f32(&db_ext), &to_vec_f32(&db_ref));
            assert!(
                db_max <= 1e-6 && db_rel <= 1e-6,
                "db diff {db_max} {db_rel}"
            );
        }
    }
}

#[test]
fn extension_handles_frozen_parent_subsets_on_flex() {
    let device = make_flex_device();
    let mut rng = DetRng::new(0xBEEF_2002);
    let x_vals = rng.fill_vec(3 * 4, 1.0);
    let w_vals = rng.fill_vec(4 * 6, 0.25);
    let b_vals = rng.fill_vec(6, 0.1);
    let g_vals = rng.fill_vec(3 * 6, 0.5);

    // Test all 8 combinations of (x_req, w_req, b_req) with bias present.
    for mask in 1u8..8u8 {
        let req_x = (mask & 1) != 0;
        let req_w = (mask & 2) != 0;
        let req_b = (mask & 4) != 0;

        let make_t = |req_x: bool, req_w: bool, req_b: bool| {
            let mut x = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [3, 4]), &device);
            let mut w = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [4, 6]), &device);
            let mut b = Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [6]), &device);
            if req_x {
                x = x.require_grad();
            }
            if req_w {
                w = w.require_grad();
            }
            if req_b {
                b = b.require_grad();
            }
            (x, w, b)
        };

        let (xr, wr, br) = make_t(req_x, req_w, req_b);
        let (xe, we, be) = make_t(req_x, req_w, req_b);
        let g = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [3, 6]), &device);

        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
        let gr = (yr * g.clone()).sum().backward();

        let ye = bellows_linear_tensor(xe.clone(), we.clone(), Some(be.clone()));
        let ge = (ye * g).sum().backward();

        if req_x {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&ge).unwrap()),
                &to_vec_f32(&xr.grad(&gr).unwrap()),
            );
            assert!(rel <= 1e-6, "mask={mask} dx rel={rel}");
        }
        if req_w {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&ge).unwrap()),
                &to_vec_f32(&wr.grad(&gr).unwrap()),
            );
            assert!(rel <= 1e-6, "mask={mask} dw rel={rel}");
        }
        if req_b {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&ge).unwrap()),
                &to_vec_f32(&br.grad(&gr).unwrap()),
            );
            assert!(rel <= 1e-6, "mask={mask} db rel={rel}");
        }
    }
}

#[test]
fn linear_accel_mode_parsing_and_feature_guard() {
    assert_eq!(
        "stock".parse::<LinearAccelMode>().unwrap(),
        LinearAccelMode::Stock
    );
    assert_eq!(
        "mps".parse::<LinearAccelMode>().unwrap(),
        LinearAccelMode::Mps
    );
    assert_eq!(
        "mps-splitk".parse::<LinearAccelMode>().unwrap(),
        LinearAccelMode::MpsSplitK
    );
    assert!("invalid".parse::<LinearAccelMode>().is_err());

    let prev = linear_accel_mode();
    set_linear_accel_mode(LinearAccelMode::Stock).unwrap();
    assert_eq!(linear_accel_mode(), LinearAccelMode::Stock);
    #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
    {
        assert!(set_linear_accel_mode(LinearAccelMode::Mps).is_err());
        assert!(set_linear_accel_mode(LinearAccelMode::MpsSplitK).is_err());
    }
    let _ = set_linear_accel_mode(prev);
}

fn stock_causal_attn_ref(q: Tensor<3>, k: Tensor<3>, v: Tensor<3>, n_heads: usize) -> Tensor<3> {
    let [b, t, d] = q.dims();
    let dh = d / n_heads;
    let device = q.device();
    let q4 = q.reshape([b, t, n_heads, dh]).swap_dims(1, 2);
    let k4 = k.reshape([b, t, n_heads, dh]).swap_dims(1, 2);
    let v4 = v.reshape([b, t, n_heads, dh]).swap_dims(1, 2);
    let scale = 1.0_f32 / (dh as f32).sqrt();
    let scores = q4.matmul(k4.swap_dims(2, 3)).mul_scalar(scale);
    let mut mask_vals = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            mask_vals.push(j > i);
        }
    }
    let mask = Tensor::<4, Bool>::from_data(TensorData::new(mask_vals, [1, 1, t, t]), &device)
        .expand([b, n_heads, t, t]);
    let attn = softmax(scores.mask_fill(mask, -1.0e9_f32), 3);
    attn.matmul(v4).swap_dims(1, 2).reshape([b, t, d])
}

#[test]
fn t5_op_modes_causal_attn_and_embedding_match_stock_on_flex() {
    assert_eq!("stock".parse::<MetalOpMode>().unwrap(), MetalOpMode::Stock);
    assert_eq!("metal".parse::<MetalOpMode>().unwrap(), MetalOpMode::Metal);
    assert_eq!("off".parse::<MetalOpMode>().unwrap(), MetalOpMode::Stock);
    assert_eq!("on".parse::<MetalOpMode>().unwrap(), MetalOpMode::Metal);
    assert!("bogus".parse::<MetalOpMode>().is_err());

    let prev_a = attn_accel_mode();
    let prev_b = bias_grad_accel_mode();
    let prev_e = emb_bwd_accel_mode();
    set_attn_accel_mode(MetalOpMode::Stock).unwrap();
    set_bias_grad_accel_mode(MetalOpMode::Stock).unwrap();
    set_emb_bwd_accel_mode(MetalOpMode::Stock).unwrap();
    #[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
    {
        assert!(set_attn_accel_mode(MetalOpMode::Metal).is_err());
        assert!(set_bias_grad_accel_mode(MetalOpMode::Metal).is_err());
        assert!(set_emb_bwd_accel_mode(MetalOpMode::Metal).is_err());
    }
    let _ = set_attn_accel_mode(prev_a);
    let _ = set_bias_grad_accel_mode(prev_b);
    let _ = set_emb_bwd_accel_mode(prev_e);

    let device = make_flex_device();
    let mut rng = DetRng::new(0x7500_0001);
    for &(b, t, h, dh) in &[(1usize, 1, 2, 16), (2, 13, 3, 16), (2, 9, 2, 32)] {
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.7);
        let kv = rng.fill_vec(b * t * d, 0.7);
        let vv = rng.fill_vec(b * t * d, 0.7);
        let gv = rng.fill_vec(b * t * d, 0.5);

        let qr =
            Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device).require_grad();
        let kr =
            Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device).require_grad();
        let vr =
            Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device).require_grad();
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &device);
        let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
        let grads_r = (or.clone() * gr_t).sum().backward();

        let qe = Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device).require_grad();
        let ke = Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device).require_grad();
        let ve = Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device).require_grad();
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
        let grads_e = (oe.clone() * ge_t).sum().backward();

        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe), &to_vec_f32(&or));
        let (_, dq_rel) = rel_l2_diff(
            &to_vec_f32(&qe.grad(&grads_e).unwrap()),
            &to_vec_f32(&qr.grad(&grads_r).unwrap()),
        );
        let (_, dk_rel) = rel_l2_diff(
            &to_vec_f32(&ke.grad(&grads_e).unwrap()),
            &to_vec_f32(&kr.grad(&grads_r).unwrap()),
        );
        let (_, dv_rel) = rel_l2_diff(
            &to_vec_f32(&ve.grad(&grads_e).unwrap()),
            &to_vec_f32(&vr.grad(&grads_r).unwrap()),
        );
        assert!(
            o_rel < 1e-5 && dq_rel < 1e-5 && dk_rel < 1e-5 && dv_rel < 1e-5,
            "flex attn ({b},{t},{h},{dh}) mismatch: o={o_rel} dq={dq_rel} dk={dk_rel} dv={dv_rel}"
        );
    }

    // Embedding forward + backward parity on Flex (with heavy index collisions & unseen rows).
    let v_sz = 32usize;
    let d_sz = 19usize;
    let w_vals = rng.fill_vec(v_sz * d_sz, 0.5);
    let idx_vals: Vec<i32> = (0..64i32).map(|i| (i * 7) % 11).collect();
    let g_vals = rng.fill_vec(4 * 16 * d_sz, 0.3);

    let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [v_sz, d_sz]), &device)
        .require_grad();
    let idx_r = Tensor::<2, Int>::from_data(TensorData::new(idx_vals.clone(), [4, 16]), &device);
    let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [4, 16, d_sz]), &device);
    let yr = burn::tensor::module::embedding(wr.clone(), idx_r);
    let grads_r = (yr.clone() * gr_t).sum().backward();

    let we = Tensor::<2>::from_data(TensorData::new(w_vals, [v_sz, d_sz]), &device).require_grad();
    let idx_e = Tensor::<2, Int>::from_data(TensorData::new(idx_vals, [4, 16]), &device);
    let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals, [4, 16, d_sz]), &device);
    let ye = bellows_embedding_tensor(we.clone(), idx_e);
    let grads_e = (ye.clone() * ge_t).sum().backward();

    let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
    let (_, dw_rel) = rel_l2_diff(
        &to_vec_f32(&we.grad(&grads_e).unwrap()),
        &to_vec_f32(&wr.grad(&grads_r).unwrap()),
    );
    assert!(
        y_rel < 1e-6 && dw_rel < 1e-6,
        "flex emb: y={y_rel} dw={dw_rel}"
    );
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_mps_linear_adversarial_shapes_offsets_fusion_and_fallback_on_vega() {
    use bellows_train::telemetry::{make_wgpu_device, probe_device};

    let device = make_wgpu_device(0);
    let probe = probe_device(&device, "wgpu", Some(0));
    assert_eq!(
        probe.registry_entry_id_hex.as_deref(),
        Some("0x0000000100000c47"),
        "expected headless Vega II 0x0000000100000c47, got {probe:?}"
    );
    assert!(
        probe.wgpu_metal_interop_registered,
        "expected wgpu Metal interop registered"
    );

    let flex = make_flex_device();

    // 1. Test 2D, 3D, 4D, odd dims, bias=Some/None, Mps + MpsSplitK, and exact dispatch counters.
    for mode in [LinearAccelMode::Mps, LinearAccelMode::MpsSplitK] {
        set_linear_accel_mode(mode).unwrap();

        // 3D odd dimensions with and without bias (covers non-aligned tails).
        {
            let mut rng = DetRng::new(0xA110_0001);
            let x_vals = rng.fill_vec(3 * 13 * 131, 0.8);
            let w_vals = rng.fill_vec(131 * 259, 0.1);
            let b_vals = rng.fill_vec(259, 0.05);
            let g_vals = rng.fill_vec(3 * 13 * 259, 0.2);

            for with_bias in [true, false] {
                reset_linear_accel_stats();

                let xr =
                    Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [3, 13, 131]), &flex)
                        .require_grad();
                let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [131, 259]), &flex)
                    .require_grad();
                let br = with_bias.then(|| {
                    Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [259]), &flex)
                        .require_grad()
                });
                let gr_t =
                    Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [3, 13, 259]), &flex);
                let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), br.clone());
                let grads_r = (yr.clone() * gr_t).sum().backward();

                let xe =
                    Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [3, 13, 131]), &device)
                        .require_grad();
                let we =
                    Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [131, 259]), &device)
                        .require_grad();
                let be = with_bias.then(|| {
                    Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [259]), &device)
                        .require_grad()
                });
                let ge_t =
                    Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [3, 13, 259]), &device);
                let ye = bellows_linear_tensor(xe.clone(), we.clone(), be.clone());
                let grads_e = (ye.clone() * ge_t).sum().backward();
                device.sync().expect("sync after odd 3D backward");

                let stats = linear_accel_stats();
                assert_eq!(stats.mps_f32_fwd, 1, "{mode:?} with_bias={with_bias}");
                assert_eq!(stats.mps_f32_dx, 1, "{mode:?} with_bias={with_bias}");
                assert_eq!(
                    stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                    1,
                    "{mode:?} with_bias={with_bias}"
                );
                assert_eq!(stats.stock_fallbacks, 0, "{mode:?} with_bias={with_bias}");

                let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
                let (_, dx_rel) = rel_l2_diff(
                    &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                    &to_vec_f32(&xr.grad(&grads_r).unwrap()),
                );
                let (_, dw_rel) = rel_l2_diff(
                    &to_vec_f32(&we.grad(&grads_e).unwrap()),
                    &to_vec_f32(&wr.grad(&grads_r).unwrap()),
                );
                assert!(y_rel < 2e-5, "3D odd y_rel={y_rel}");
                assert!(dx_rel < 2e-5, "3D odd dx_rel={dx_rel}");
                assert!(dw_rel < 2e-5, "3D odd dw_rel={dw_rel}");
                if with_bias {
                    let (_, db_rel) = rel_l2_diff(
                        &to_vec_f32(&be.as_ref().unwrap().grad(&grads_e).unwrap()),
                        &to_vec_f32(&br.as_ref().unwrap().grad(&grads_r).unwrap()),
                    );
                    assert!(db_rel < 2e-5, "3D odd db_rel={db_rel}");
                }
            }
        }

        // 1b. 4D input [2, 3, 5, 19] @ [19, 13] with bias
        {
            let mut rng = DetRng::new(0xA110_004D);
            let x_vals = rng.fill_vec(2 * 3 * 5 * 19, 0.8);
            let w_vals = rng.fill_vec(19 * 13, 0.15);
            let b_vals = rng.fill_vec(13, 0.05);
            let g_vals = rng.fill_vec(2 * 3 * 5 * 13, 0.25);

            let xr = Tensor::<4>::from_data(TensorData::new(x_vals.clone(), [2, 3, 5, 19]), &flex)
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [19, 13]), &flex)
                .require_grad();
            let br =
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [13]), &flex).require_grad();
            let gr_t =
                Tensor::<4>::from_data(TensorData::new(g_vals.clone(), [2, 3, 5, 13]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<4>::from_data(TensorData::new(x_vals, [2, 3, 5, 19]), &device)
                .require_grad();
            let we =
                Tensor::<2>::from_data(TensorData::new(w_vals, [19, 13]), &device).require_grad();
            let be = Tensor::<1>::from_data(TensorData::new(b_vals, [13]), &device).require_grad();
            let ge_t = Tensor::<4>::from_data(TensorData::new(g_vals, [2, 3, 5, 13]), &device);
            let ye = bellows_linear_tensor(xe.clone(), we.clone(), Some(be.clone()));
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync after 4D backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.mps_f32_fwd, 1);
            assert_eq!(stats.mps_f32_dx, 1);
            assert_eq!(
                stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                1
            );
            assert_eq!(stats.stock_fallbacks, 0);

            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&grads_e).unwrap()),
                &to_vec_f32(&br.grad(&grads_r).unwrap()),
            );
            assert!(
                y_rel < 2e-5 && dx_rel < 2e-5 && dw_rel < 2e-5 && db_rel < 2e-5,
                "4D mismatch: y={y_rel} dx={dx_rel} dw={dw_rel} db={db_rel}"
            );
        }

        // 2. Non-contiguous inputs: transposed x, transposed weight, sliced x (non-zero byte offsets:
        //    including non-16-byte-aligned 4-byte slice offset!), and broadcast/expanded x!
        {
            let mut rng = DetRng::new(0xA110_0002);
            // Transposed x [4, 7, 19] -> swap_dims(0, 1) -> [7, 4, 19], transposed weight [23, 19] -> [19, 23]
            let x_vals = rng.fill_vec(4 * 7 * 19, 0.7);
            let w_vals = rng.fill_vec(23 * 19, 0.15);
            let b_vals = rng.fill_vec(23, 0.05);
            let g_vals = rng.fill_vec(7 * 4 * 23, 0.2);

            let xr = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [4, 7, 19]), &flex)
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [23, 19]), &flex)
                .require_grad();
            let br =
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &flex).require_grad();
            let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [7, 4, 23]), &flex);
            let yr = burn::tensor::module::linear(
                xr.clone().swap_dims(0, 1),
                wr.clone().transpose(),
                Some(br.clone()),
            );
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe =
                Tensor::<3>::from_data(TensorData::new(x_vals, [4, 7, 19]), &device).require_grad();
            let we =
                Tensor::<2>::from_data(TensorData::new(w_vals, [23, 19]), &device).require_grad();
            let be = Tensor::<1>::from_data(TensorData::new(b_vals, [23]), &device).require_grad();
            let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals, [7, 4, 23]), &device);
            let ye = bellows_linear_tensor(
                xe.clone().swap_dims(0, 1),
                we.clone().transpose(),
                Some(be.clone()),
            );
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync after non-contiguous backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.stock_fallbacks, 0);
            assert!(
                stats.contiguous_copies >= 2,
                "expected contiguous copies for transposed inputs, got {stats:?}"
            );
            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(y_rel < 2e-5 && dx_rel < 2e-5 && dw_rel < 2e-5);
        }

        // 3. Sliced tensor (row 1 of width 9 -> burn-cubecl materializes non-256B-aligned slices;
        //    true zero-copy 256B-aligned offsets and raw 36/12/20B MTLBuffer offsets are tested
        //    in the dedicated edge-case GPU tests below).
        {
            let mut rng = DetRng::new(0xA110_0003);
            let x_full = rng.fill_vec(6 * 9, 0.9);
            let w_vals = rng.fill_vec(9 * 13, 0.2);
            let g_vals = rng.fill_vec(4 * 13, 0.3);

            let xr = Tensor::<2>::from_data(TensorData::new(x_full.clone(), [6, 9]), &flex)
                .slice([1..5, 0..9])
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [9, 13]), &flex)
                .require_grad();
            let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [4, 13]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), None);
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe_base = Tensor::<2>::from_data(TensorData::new(x_full, [6, 9]), &device);
            let xe = xe_base.slice([1..5, 0..9]).require_grad();
            let we =
                Tensor::<2>::from_data(TensorData::new(w_vals, [9, 13]), &device).require_grad();
            let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [4, 13]), &device);
            let ye = bellows_linear_tensor(xe.clone(), we.clone(), None);
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync after sliced offset backward");

            let stats = linear_accel_stats();
            assert_eq!(
                stats.stock_fallbacks, 0,
                "sliced offset fell back: {stats:?}"
            );
            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(
                y_rel < 2e-5 && dx_rel < 2e-5 && dw_rel < 2e-5,
                "sliced offset mismatch: y={y_rel} dx={dx_rel} dw={dw_rel}"
            );
        }

        // 4. Broadcast/expanded input [1, 5, 11] -> expand([3, 5, 11]) + fused GELU + residual chain!
        {
            let mut rng = DetRng::new(0xA110_0004);
            let x_vals = rng.fill_vec(5 * 11, 0.7);
            let w1_vals = rng.fill_vec(11 * 17, 0.15);
            let b1_vals = rng.fill_vec(17, 0.05);
            let w2_vals = rng.fill_vec(17 * 11, 0.15);
            let b2_vals = rng.fill_vec(11, -0.02);
            let g_vals = rng.fill_vec(3 * 5 * 11, 0.25);

            let xr = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [1, 5, 11]), &flex)
                .require_grad();
            let w1r = Tensor::<2>::from_data(TensorData::new(w1_vals.clone(), [11, 17]), &flex)
                .require_grad();
            let b1r = Tensor::<1>::from_data(TensorData::new(b1_vals.clone(), [17]), &flex)
                .require_grad();
            let w2r = Tensor::<2>::from_data(TensorData::new(w2_vals.clone(), [17, 11]), &flex)
                .require_grad();
            let b2r = Tensor::<1>::from_data(TensorData::new(b2_vals.clone(), [11]), &flex)
                .require_grad();
            let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [3, 5, 11]), &flex);

            let x_exp_r = xr.clone().expand([3, 5, 11]);
            let h1r = gelu(burn::tensor::module::linear(
                x_exp_r.clone(),
                w1r.clone(),
                Some(b1r.clone()),
            ));
            let yr = x_exp_r + burn::tensor::module::linear(h1r, w2r.clone(), Some(b2r.clone()));
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe =
                Tensor::<3>::from_data(TensorData::new(x_vals, [1, 5, 11]), &device).require_grad();
            let w1e =
                Tensor::<2>::from_data(TensorData::new(w1_vals, [11, 17]), &device).require_grad();
            let b1e =
                Tensor::<1>::from_data(TensorData::new(b1_vals, [17]), &device).require_grad();
            let w2e =
                Tensor::<2>::from_data(TensorData::new(w2_vals, [17, 11]), &device).require_grad();
            let b2e =
                Tensor::<1>::from_data(TensorData::new(b2_vals, [11]), &device).require_grad();
            let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals, [3, 5, 11]), &device);

            let x_exp_e = xe.clone().expand([3, 5, 11]);
            let h1e = gelu(bellows_linear_tensor(
                x_exp_e.clone(),
                w1e.clone(),
                Some(b1e.clone()),
            ));
            let ye = x_exp_e + bellows_linear_tensor(h1e, w2e.clone(), Some(b2e.clone()));
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync after fused MLP block backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.mps_f32_fwd, 2);
            assert_eq!(stats.mps_f32_dx, 2);
            assert_eq!(
                stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                2
            );
            assert_eq!(stats.stock_fallbacks, 0);

            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw1_rel) = rel_l2_diff(
                &to_vec_f32(&w1e.grad(&grads_e).unwrap()),
                &to_vec_f32(&w1r.grad(&grads_r).unwrap()),
            );
            let (_, dw2_rel) = rel_l2_diff(
                &to_vec_f32(&w2e.grad(&grads_e).unwrap()),
                &to_vec_f32(&w2r.grad(&grads_r).unwrap()),
            );
            assert!(
                y_rel < 2e-5 && dx_rel < 2e-5 && dw1_rel < 2e-5 && dw2_rel < 2e-5,
                "fused chain mismatch: y={y_rel} dx={dx_rel} dw1={dw1_rel} dw2={dw2_rel}"
            );
        }

        // 5. Verify MpsF32SwapT trigger (dW shape 256x1024, K=64 -> M < N && N >= 1024)
        //    and W64 Split-K trigger (dW shape 128x256, K=1024 in MpsSplitK mode).
        {
            let mut rng = DetRng::new(0xA110_0005);
            let x_vals = rng.fill_vec(64 * 256, 0.5);
            let w_vals = rng.fill_vec(256 * 1024, 0.05);
            let g_vals = rng.fill_vec(64 * 1024, 0.05);

            let xr = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [64, 256]), &flex)
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [256, 1024]), &flex)
                .require_grad();
            let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [64, 1024]), &flex);
            let grads_r = (burn::tensor::module::linear(xr.clone(), wr.clone(), None) * gr_t)
                .sum()
                .backward();

            reset_linear_accel_stats();
            let xe =
                Tensor::<2>::from_data(TensorData::new(x_vals, [64, 256]), &device).require_grad();
            let we = Tensor::<2>::from_data(TensorData::new(w_vals, [256, 1024]), &device)
                .require_grad();
            let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [64, 1024]), &device);
            let grads_e = (bellows_linear_tensor(xe.clone(), we.clone(), None) * ge_t)
                .sum()
                .backward();
            device.sync().expect("sync after swap_t trigger");

            let stats = linear_accel_stats();
            assert_eq!(
                stats.mps_f32_swap_t_dw, 1,
                "expected MpsF32SwapT trigger for 256x1024 dW, got {stats:?}"
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(dw_rel < 2e-5, "swap_t dw_rel={dw_rel}");
        }

        if mode == LinearAccelMode::MpsSplitK {
            let mut rng = DetRng::new(0xA110_0006);
            let x_vals = rng.fill_vec(1024 * 128, 0.5);
            let w_vals = rng.fill_vec(128 * 256, 0.05);
            let g_vals = rng.fill_vec(1024 * 256, 0.05);

            let xr = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [1024, 128]), &flex)
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [128, 256]), &flex)
                .require_grad();
            let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [1024, 256]), &flex);
            let grads_r = (burn::tensor::module::linear(xr.clone(), wr.clone(), None) * gr_t)
                .sum()
                .backward();

            reset_linear_accel_stats();
            let xe = Tensor::<2>::from_data(TensorData::new(x_vals, [1024, 128]), &device)
                .require_grad();
            let we =
                Tensor::<2>::from_data(TensorData::new(w_vals, [128, 256]), &device).require_grad();
            let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [1024, 256]), &device);
            let grads_e = (bellows_linear_tensor(xe.clone(), we.clone(), None) * ge_t)
                .sum()
                .backward();
            device.sync().expect("sync after w64 splitk trigger");

            let stats = linear_accel_stats();
            assert_eq!(
                stats.w64_splitk_dw, 1,
                "expected w64_f32 Split-K trigger for 128x256 K=1024 dW, got {stats:?}"
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(dw_rel < 2e-5, "splitk dw_rel={dw_rel}");
        }
    }

    // 6. Verify bare linear -> Device::sync() -> immediate readback (freshly uploaded inputs,
    //    no preceding or trailing WGSL compute kernels) + reversible toggle OFF fallback.
    {
        let mut rng = DetRng::new(0xA110_0007);
        let x_vals = rng.fill_vec(16 * 32, 1.0);
        let w_vals = rng.fill_vec(32 * 24, 0.2);

        let xr = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [16, 32]), &flex);
        let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [32, 24]), &flex);
        let yr = burn::tensor::module::linear(xr, wr, None);

        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [16, 32]), &device);
        let we = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [32, 24]), &device);
        let ye_on = bellows_linear_tensor(xe, we, None);
        device.sync().expect("sync right after bare MPS linear");
        let stats_on = linear_accel_stats();
        assert_eq!(stats_on.mps_f32_fwd, 1);
        assert_eq!(stats_on.stock_fallbacks, 0);
        let (_, rel_on) = rel_l2_diff(&to_vec_f32(&ye_on), &to_vec_f32(&yr));
        assert!(rel_on < 2e-5, "bare MPS linear rel={rel_on}");

        // Toggle OFF -> verify stock fallback path works and records stock_fallbacks == 1.
        set_linear_accel_mode(LinearAccelMode::Stock).unwrap();
        reset_linear_accel_stats();
        let xe2 = Tensor::<2>::from_data(TensorData::new(x_vals, [16, 32]), &device);
        let we2 = Tensor::<2>::from_data(TensorData::new(w_vals, [32, 24]), &device);
        let ye_off = bellows_linear_tensor(xe2, we2, None);
        device.sync().expect("sync right after toggled-off linear");
        let stats_off = linear_accel_stats();
        assert_eq!(stats_off.mps_f32_fwd, 0);
        assert_eq!(stats_off.stock_fallbacks, 1);
        let (_, rel_off) = rel_l2_diff(&to_vec_f32(&ye_off), &to_vec_f32(&yr));
        assert!(rel_off < 2e-5, "toggled-off linear rel={rel_off}");
        assert_eq!(wgpu_metal_async_error_count(0), 0);
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_mps_linear_edge_cases_frozen_unaligned_and_pool_stress_on_vega() {
    use bellows_train::telemetry::{make_wgpu_device, probe_device};
    use burn::tensor::DType;

    let device = make_wgpu_device(0);
    let probe = probe_device(&device, "wgpu", Some(0));
    assert_eq!(
        probe.registry_entry_id_hex.as_deref(),
        Some("0x0000000100000c47")
    );
    let flex = make_flex_device();

    // 1. Standalone bellows_linear_x_backward (frozen weight), bellows_linear_weight_backward
    //    (frozen x), bias-only backward, and completely untracked forward on GPU.
    for mode in [LinearAccelMode::Mps, LinearAccelMode::MpsSplitK] {
        set_linear_accel_mode(mode).unwrap();
        let mut rng = DetRng::new(0xE110_0001);
        let x_vals = rng.fill_vec(2 * 9 * 17, 0.7);
        let w_vals = rng.fill_vec(17 * 23, 0.2);
        let b_vals = rng.fill_vec(23, 0.05);
        let g_vals = rng.fill_vec(2 * 9 * 23, 0.3);

        // 1a. Frozen weight -> exercises standalone bellows_linear_x_backward
        for with_bias in [true, false] {
            let xr = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &flex)
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &flex);
            let br = with_bias
                .then(|| Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &flex));
            let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr, br);
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &device)
                .require_grad();
            let we = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &device);
            let be = with_bias
                .then(|| Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &device));
            let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &device);
            let ye = bellows_linear_tensor(xe.clone(), we, be);
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync standalone x_backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.mps_f32_fwd, 1, "frozen-w {mode:?} bias={with_bias}");
            assert_eq!(stats.mps_f32_dx, 1, "frozen-w {mode:?} bias={with_bias}");
            assert_eq!(
                stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                0,
                "frozen-w must not compute dW: {stats:?}"
            );
            assert_eq!(stats.stock_fallbacks, 0, "{stats:?}");
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            assert!(dx_rel < 2e-5, "standalone dx_rel={dx_rel}");
        }

        // 1b. Frozen x -> exercises standalone bellows_linear_weight_backward
        for with_bias in [true, false] {
            let xr = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &flex);
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &flex)
                .require_grad();
            let br = with_bias.then(|| {
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &flex).require_grad()
            });
            let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &flex);
            let yr = burn::tensor::module::linear(xr, wr.clone(), br.clone());
            let grads_r = (yr.clone() * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &device);
            let we = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &device)
                .require_grad();
            let be = with_bias.then(|| {
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &device)
                    .require_grad()
            });
            let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &device);
            let ye = bellows_linear_tensor(xe, we.clone(), be.clone());
            let grads_e = (ye.clone() * ge_t).sum().backward();
            device.sync().expect("sync standalone weight_backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.mps_f32_fwd, 1, "frozen-x {mode:?} bias={with_bias}");
            assert_eq!(
                stats.mps_f32_dx, 0,
                "frozen-x must not compute dX: {stats:?}"
            );
            assert_eq!(
                stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                1,
                "{stats:?}"
            );
            assert_eq!(stats.stock_fallbacks, 0, "{stats:?}");
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(dw_rel < 2e-5, "standalone dw_rel={dw_rel}");
            if with_bias {
                let (_, db_rel) = rel_l2_diff(
                    &to_vec_f32(&be.as_ref().unwrap().grad(&grads_e).unwrap()),
                    &to_vec_f32(&br.as_ref().unwrap().grad(&grads_r).unwrap()),
                );
                assert!(db_rel < 2e-5, "standalone db_rel={db_rel}");
            }
        }

        // 1c. Bias-only tracked (x and weight frozen) + completely untracked forward
        {
            let xr = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &flex);
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &flex);
            let br =
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &flex).require_grad();
            let gr_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &flex);
            let yr = burn::tensor::module::linear(xr, wr, Some(br.clone()));
            let grads_r = (yr * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<3>::from_data(TensorData::new(x_vals.clone(), [2, 9, 17]), &device);
            let we = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [17, 23]), &device);
            let be = Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [23]), &device)
                .require_grad();
            let ge_t = Tensor::<3>::from_data(TensorData::new(g_vals.clone(), [2, 9, 23]), &device);
            let ye = bellows_linear_tensor(xe, we, Some(be.clone()));
            let grads_e = (ye * ge_t).sum().backward();
            device.sync().expect("sync bias-only backward");

            let stats = linear_accel_stats();
            assert_eq!(stats.mps_f32_fwd, 1);
            assert_eq!(stats.mps_f32_dx, 0);
            assert_eq!(
                stats.mps_f32_dw + stats.mps_f32_swap_t_dw + stats.w64_splitk_dw,
                0
            );
            assert_eq!(stats.stock_fallbacks, 0);
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&grads_e).unwrap()),
                &to_vec_f32(&br.grad(&grads_r).unwrap()),
            );
            assert!(db_rel < 2e-5, "bias-only db_rel={db_rel}");
        }
    }

    // 2. Standalone bellows_linear_weight_backward hitting MpsF32SwapT and W64F32 Split-K,
    //    PLUS non-16-byte-aligned sliced offsets hitting BOTH MpsF32SwapT (odd dims) and
    //    W64F32 Split-K downgrade-to-MpsF32!
    {
        set_linear_accel_mode(LinearAccelMode::MpsSplitK).unwrap();

        // 2a. Odd-width slice (`d_in=129, d_out=256, K=1024`) via standalone weight_backward
        //     (frozen x). Because 129*4=516 is not a multiple of Metal's 256-byte storage
        //     alignment, burn-cubecl materializes a fresh aligned slice and routes to w64_f32
        //     Split-K on odd M=129. Also test a true zero-copy 256-byte-aligned non-zero offset
        //     (`slice([1..1025, 0..64])`, offset_start=256, offset_end=256) below.
        let mut rng = DetRng::new(0xE110_0002);
        let x_full = rng.fill_vec(1025 * 129, 0.5);
        let w_vals = rng.fill_vec(129 * 256, 0.05);
        let g_vals = rng.fill_vec(1024 * 256, 0.05);

        let xr = Tensor::<2>::from_data(TensorData::new(x_full.clone(), [1025, 129]), &flex)
            .slice([1..1025, 0..129]);
        let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [129, 256]), &flex)
            .require_grad();
        let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [1024, 256]), &flex);
        let grads_r = (burn::tensor::module::linear(xr, wr.clone(), None) * gr_t)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(x_full, [1025, 129]), &device)
            .slice([1..1025, 0..129]);
        let we =
            Tensor::<2>::from_data(TensorData::new(w_vals, [129, 256]), &device).require_grad();
        let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [1024, 256]), &device);
        let grads_e = (bellows_linear_tensor(xe, we.clone(), None) * ge_t)
            .sum()
            .backward();
        device.sync().expect("sync odd splitk weight_backward");

        let stats = linear_accel_stats();
        assert_eq!(stats.mps_f32_fwd, 1, "odd splitk {stats:?}");
        assert_eq!(
            stats.w64_splitk_dw, 1,
            "expected w64_f32 Split-K on odd M=129: {stats:?}"
        );
        assert_eq!(stats.stock_fallbacks, 0, "{stats:?}");
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&grads_e).unwrap()),
            &to_vec_f32(&wr.grad(&grads_r).unwrap()),
        );
        assert!(dw_rel < 2e-5, "odd splitk dw_rel={dw_rel}");

        // 2a-ii. True zero-copy non-zero buffer offset (`offset_start = 256`, `offset_end = 256`)
        //        on both forward MPS and backward w64_f32 Split-K (`d_in=64, d_out=128, K=1024`).
        let x_zc = rng.fill_vec(1026 * 64, 0.5);
        let w_zc = rng.fill_vec(64 * 128, 0.1);
        let g_zc = rng.fill_vec(1024 * 128, 0.1);

        let xr_zc = Tensor::<2>::from_data(TensorData::new(x_zc.clone(), [1026, 64]), &flex)
            .slice([1..1025, 0..64])
            .require_grad();
        let wr_zc =
            Tensor::<2>::from_data(TensorData::new(w_zc.clone(), [64, 128]), &flex).require_grad();
        let gr_zc = Tensor::<2>::from_data(TensorData::new(g_zc.clone(), [1024, 128]), &flex);
        let yr_zc = burn::tensor::module::linear(xr_zc.clone(), wr_zc.clone(), None);
        let grads_r_zc = (yr_zc.clone() * gr_zc).sum().backward();

        reset_linear_accel_stats();
        let xe_zc = Tensor::<2>::from_data(TensorData::new(x_zc, [1026, 64]), &device)
            .slice([1..1025, 0..64])
            .require_grad();
        let we_zc =
            Tensor::<2>::from_data(TensorData::new(w_zc, [64, 128]), &device).require_grad();
        let ge_zc = Tensor::<2>::from_data(TensorData::new(g_zc, [1024, 128]), &device);
        let ye_zc = bellows_linear_tensor(xe_zc.clone(), we_zc.clone(), None);
        let grads_e_zc = (ye_zc.clone() * ge_zc).sum().backward();
        device.sync().expect("sync zero-copy 256B offset");

        let stats_zc = linear_accel_stats();
        assert_eq!(stats_zc.mps_f32_fwd, 1, "zc {stats_zc:?}");
        assert_eq!(stats_zc.mps_f32_dx, 1, "zc {stats_zc:?}");
        assert_eq!(stats_zc.w64_splitk_dw, 1, "zc {stats_zc:?}");
        assert_eq!(
            stats_zc.contiguous_copies, 0,
            "zero-copy slice should not copy: {stats_zc:?}"
        );
        assert_eq!(stats_zc.stock_fallbacks, 0, "zc {stats_zc:?}");
        let (_, y_zc_rel) = rel_l2_diff(&to_vec_f32(&ye_zc), &to_vec_f32(&yr_zc));
        let (_, dx_zc_rel) = rel_l2_diff(
            &to_vec_f32(&xe_zc.grad(&grads_e_zc).unwrap()),
            &to_vec_f32(&xr_zc.grad(&grads_r_zc).unwrap()),
        );
        let (_, dw_zc_rel) = rel_l2_diff(
            &to_vec_f32(&we_zc.grad(&grads_e_zc).unwrap()),
            &to_vec_f32(&wr_zc.grad(&grads_r_zc).unwrap()),
        );
        assert!(
            y_zc_rel < 2e-5 && dx_zc_rel < 2e-5 && dw_zc_rel < 2e-5,
            "zero-copy 256B offset mismatch: y={y_zc_rel} dx={dx_zc_rel} dw={dw_zc_rel}"
        );

        // 2b. Unaligned offset (257 * 4 = 1028 bytes, % 16 == 4) + odd dims hitting MpsF32SwapT
        //     via standalone weight_backward (d_in=257, d_out=1025, K=64).
        let x_full2 = rng.fill_vec(65 * 257, 0.5);
        let w_vals2 = rng.fill_vec(257 * 1025, 0.05);
        let g_vals2 = rng.fill_vec(64 * 1025, 0.05);

        let xr2 = Tensor::<2>::from_data(TensorData::new(x_full2.clone(), [65, 257]), &flex)
            .slice([1..65, 0..257]);
        let wr2 = Tensor::<2>::from_data(TensorData::new(w_vals2.clone(), [257, 1025]), &flex)
            .require_grad();
        let gr2 = Tensor::<2>::from_data(TensorData::new(g_vals2.clone(), [64, 1025]), &flex);
        let grads_r2 = (burn::tensor::module::linear(xr2, wr2.clone(), None) * gr2)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let xe2 = Tensor::<2>::from_data(TensorData::new(x_full2, [65, 257]), &device)
            .slice([1..65, 0..257]);
        let we2 =
            Tensor::<2>::from_data(TensorData::new(w_vals2, [257, 1025]), &device).require_grad();
        let ge2 = Tensor::<2>::from_data(TensorData::new(g_vals2, [64, 1025]), &device);
        let grads_e2 = (bellows_linear_tensor(xe2, we2.clone(), None) * ge2)
            .sum()
            .backward();
        device.sync().expect("sync unaligned odd swap_t");

        let stats2 = linear_accel_stats();
        assert_eq!(
            stats2.mps_f32_swap_t_dw, 1,
            "expected MpsF32SwapT: {stats2:?}"
        );
        assert_eq!(stats2.stock_fallbacks, 0, "{stats2:?}");
        let (_, dw_rel2) = rel_l2_diff(
            &to_vec_f32(&we2.grad(&grads_e2).unwrap()),
            &to_vec_f32(&wr2.grad(&grads_r2).unwrap()),
        );
        assert!(dw_rel2 < 2e-5, "unaligned odd swap_t dw_rel={dw_rel2}");
    }

    // 3. Same tracked tensor used for BOTH x and weight (`x @ x`) on GPU.
    {
        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        let mut rng = DetRng::new(0xE110_0003);
        let x_vals = rng.fill_vec(16 * 16, 0.4);
        let g_vals = rng.fill_vec(16 * 16, 0.3);

        let xr =
            Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [16, 16]), &flex).require_grad();
        let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [16, 16]), &flex);
        let grads_r = (burn::tensor::module::linear(xr.clone(), xr.clone(), None) * gr_t)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(x_vals, [16, 16]), &device).require_grad();
        let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [16, 16]), &device);
        let grads_e = (bellows_linear_tensor(xe.clone(), xe.clone(), None) * ge_t)
            .sum()
            .backward();
        device.sync().expect("sync self-multiply");

        let stats = linear_accel_stats();
        assert_eq!(stats.mps_f32_fwd, 1);
        assert_eq!(stats.mps_f32_dx, 1);
        assert_eq!(stats.mps_f32_dw, 1);
        assert_eq!(stats.stock_fallbacks, 0);
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&grads_e).unwrap()),
            &to_vec_f32(&xr.grad(&grads_r).unwrap()),
        );
        assert!(dx_rel < 2e-5, "self-multiply grad rel={dx_rel}");
    }

    // 4. Tiny 1x1x1 tensor (4 bytes < wgpu MIN_BUFFER_SIZE=32) -> WGSL add -> backward,
    //    AND back-to-back MPS linears -> immediate `.to_data()` WITHOUT explicit `Device::sync()`.
    {
        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        let xr =
            Tensor::<2>::from_data(TensorData::new(vec![1.75_f32], [1, 1]), &flex).require_grad();
        let wr =
            Tensor::<2>::from_data(TensorData::new(vec![-0.5_f32], [1, 1]), &flex).require_grad();
        let br = Tensor::<1>::from_data(TensorData::new(vec![0.25_f32], [1]), &flex).require_grad();
        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone())) + 2.0_f32;
        let grads_r = (yr.clone() * 3.0_f32).sum().backward();

        reset_linear_accel_stats();
        let xe =
            Tensor::<2>::from_data(TensorData::new(vec![1.75_f32], [1, 1]), &device).require_grad();
        let we =
            Tensor::<2>::from_data(TensorData::new(vec![-0.5_f32], [1, 1]), &device).require_grad();
        let be =
            Tensor::<1>::from_data(TensorData::new(vec![0.25_f32], [1]), &device).require_grad();
        let ye = bellows_linear_tensor(xe.clone(), we.clone(), Some(be.clone())) + 2.0_f32;
        let grads_e = (ye.clone() * 3.0_f32).sum().backward();

        // Immediate readback without Device::sync()
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&grads_e).unwrap()),
            &to_vec_f32(&xr.grad(&grads_r).unwrap()),
        );
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&grads_e).unwrap()),
            &to_vec_f32(&wr.grad(&grads_r).unwrap()),
        );
        assert!(
            y_rel < 1e-6 && dx_rel < 1e-6 && dw_rel < 1e-6,
            "1x1x1 mismatch"
        );

        // Back-to-back MPS linears with NO WGSL ops in between -> immediate readback
        let mut rng = DetRng::new(0xE110_0004);
        let x2 = rng.fill_vec(7 * 13, 0.8);
        let w1 = rng.fill_vec(13 * 19, 0.2);
        let w2 = rng.fill_vec(19 * 11, 0.2);
        let yr2 = burn::tensor::module::linear(
            burn::tensor::module::linear(
                Tensor::<2>::from_data(TensorData::new(x2.clone(), [7, 13]), &flex),
                Tensor::<2>::from_data(TensorData::new(w1.clone(), [13, 19]), &flex),
                None,
            ),
            Tensor::<2>::from_data(TensorData::new(w2.clone(), [19, 11]), &flex),
            None,
        );
        reset_linear_accel_stats();
        let ye2 = bellows_linear_tensor(
            bellows_linear_tensor(
                Tensor::<2>::from_data(TensorData::new(x2, [7, 13]), &device),
                Tensor::<2>::from_data(TensorData::new(w1, [13, 19]), &device),
                None,
            ),
            Tensor::<2>::from_data(TensorData::new(w2, [19, 11]), &device),
            None,
        );
        let (_, rel2) = rel_l2_diff(&to_vec_f32(&ye2), &to_vec_f32(&yr2));
        let stats2 = linear_accel_stats();
        assert_eq!(stats2.mps_f32_fwd, 2);
        assert_eq!(stats2.stock_fallbacks, 0);
        assert!(rel2 < 2e-5, "back-to-back MPS rel={rel2}");
    }

    // 5. Non-F32 dtype fallback (F16) on GPU -> must fall back cleanly to stock without error.
    {
        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        let mut rng = DetRng::new(0xE110_0005);
        let x_vals = rng.fill_vec(8 * 16, 0.5);
        let w_vals = rng.fill_vec(16 * 12, 0.2);

        let xr = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [8, 16]), &flex);
        let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [16, 12]), &flex);
        let yr = burn::tensor::module::linear(xr, wr, None);

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(x_vals, [8, 16]), &device).cast(DType::F16);
        let we =
            Tensor::<2>::from_data(TensorData::new(w_vals, [16, 12]), &device).cast(DType::F16);
        let ye = bellows_linear_tensor(xe, we, None).cast(DType::F32);
        device.sync().expect("sync F16 fallback");

        let stats = linear_accel_stats();
        assert_eq!(
            stats.mps_f32_fwd, 0,
            "F16 must not use F32 MPS path: {stats:?}"
        );
        assert_eq!(
            stats.stock_fallbacks, 1,
            "F16 must record stock fallback: {stats:?}"
        );
        let (_, rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
        assert!(rel < 5e-3, "F16 fallback rel={rel}");
    }

    // 6. BellowsInitRangeTracker & CubeCL pool reuse stress across 48 varying shapes + cleanup.
    {
        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        let mut rng = DetRng::new(0xE110_0006);
        for iter in 0..48usize {
            let m = 5 + (iter * 13) % 73;
            let k = 7 + (iter * 17) % 67;
            let n = 3 + (iter * 19) % 71;
            let x_vals = rng.fill_vec((m + 2) * k, 0.6);
            let w_vals = rng.fill_vec(k * n, 0.15);
            let b_vals = rng.fill_vec(n, 0.05);
            let g_vals = rng.fill_vec(m * n, 0.2);

            let xr = Tensor::<2>::from_data(TensorData::new(x_vals.clone(), [m + 2, k]), &flex)
                .slice([1..(m + 1), 0..k])
                .require_grad();
            let wr = Tensor::<2>::from_data(TensorData::new(w_vals.clone(), [k, n]), &flex)
                .require_grad();
            let br =
                Tensor::<1>::from_data(TensorData::new(b_vals.clone(), [n]), &flex).require_grad();
            let gr_t = Tensor::<2>::from_data(TensorData::new(g_vals.clone(), [m, n]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
            let grads_r = (yr.clone() * gr_t).sum().backward();

            let xe = Tensor::<2>::from_data(TensorData::new(x_vals, [m + 2, k]), &device)
                .slice([1..(m + 1), 0..k])
                .require_grad();
            let we =
                Tensor::<2>::from_data(TensorData::new(w_vals, [k, n]), &device).require_grad();
            let be = Tensor::<1>::from_data(TensorData::new(b_vals, [n]), &device).require_grad();
            let ge_t = Tensor::<2>::from_data(TensorData::new(g_vals, [m, n]), &device);
            let ye = bellows_linear_tensor(xe.clone(), we.clone(), Some(be.clone()));
            let grads_e = (ye.clone() * ge_t).sum().backward();

            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            assert!(
                y_rel < 2e-5 && dx_rel < 2e-5 && dw_rel < 2e-5,
                "pool stress iter={iter} ({m}x{k}x{n}): y={y_rel} dx={dx_rel} dw={dw_rel}"
            );
            if iter == 23 {
                device.sync().expect("sync before memory_cleanup");
                device.memory_cleanup();
            }
        }
        device.sync().expect("sync after pool stress");
    }

    // 7. Two threads concurrently invoking bellows_linear_tensor on the same wgpu device.
    {
        set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
        let handles: Vec<_> = (0..2usize)
            .map(|tid| {
                let dev = device.clone();
                let flx = flex.clone();
                std::thread::spawn(move || {
                    let mut rng = DetRng::new(0xE110_0700 + tid as u64);
                    for step in 0..8usize {
                        let m = 17 + tid * 5 + step;
                        let k = 29;
                        let n = 23 + tid * 3;
                        let xv = rng.fill_vec(m * k, 0.5);
                        let wv = rng.fill_vec(k * n, 0.2);
                        let gv = rng.fill_vec(m * n, 0.25);

                        let xr = Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, k]), &flx)
                            .require_grad();
                        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [k, n]), &flx)
                            .require_grad();
                        let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, n]), &flx);
                        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), None);
                        let gsr = (yr.clone() * gr).sum().backward();

                        let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, k]), &dev)
                            .require_grad();
                        let we = Tensor::<2>::from_data(TensorData::new(wv, [k, n]), &dev)
                            .require_grad();
                        let ge = Tensor::<2>::from_data(TensorData::new(gv, [m, n]), &dev);
                        let ye = bellows_linear_tensor(xe.clone(), we.clone(), None);
                        let gse = (ye.clone() * ge).sum().backward();

                        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
                        let (_, dw_rel) = rel_l2_diff(
                            &to_vec_f32(&we.grad(&gse).unwrap()),
                            &to_vec_f32(&wr.grad(&gsr).unwrap()),
                        );
                        assert!(
                            y_rel < 2e-5 && dw_rel < 2e-5,
                            "thread={tid} step={step}: y={y_rel} dw={dw_rel}"
                        );
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker thread panicked");
        }
        device.sync().expect("sync after multi-thread stress");
        assert_eq!(wgpu_metal_async_error_count(0), 0);
    }

    set_linear_accel_mode(LinearAccelMode::Stock).unwrap();
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_raw_unaligned_offsets_and_zero_dim_fallback_on_vega() {
    use bellows_metal::{
        GemmKind, GemmLayout, MetalExternalContext, RawGemmParams, compare_vs_f64, gemm_ref_f64,
    };
    use bellows_train::telemetry::make_wgpu_device;
    use cubecl_wgpu::wgpu;
    use std::ffi::c_void;

    // 1. Test zero-dimension tensor `[0, 16] @ [16, 8]` through bellows_linear_tensor on GPU.
    let device = make_wgpu_device(0);
    set_linear_accel_mode(LinearAccelMode::Mps).unwrap();
    reset_linear_accel_stats();
    let x_empty = Tensor::<2>::empty([0, 16], &device);
    let w_empty = Tensor::<2>::zeros([16, 8], &device);
    let y_empty = bellows_linear_tensor(x_empty, w_empty, None);
    assert_eq!(y_empty.dims(), [0, 8]);
    let y_empty_data = to_vec_f32(&y_empty);
    assert!(y_empty_data.is_empty());
    device.sync().expect("sync after zero-dim linear");
    let stats = linear_accel_stats();
    assert_eq!(stats.mps_f32_fwd, 0, "zero-dim must not invoke MPS");
    assert_eq!(stats.stock_fallbacks, 1, "zero-dim must fall back cleanly");
    set_linear_accel_mode(LinearAccelMode::Stock).unwrap();

    // 2. Test genuine non-16-byte-aligned raw MTLBuffer byte offsets (36, 12, 20 bytes)
    //    directly through MetalExternalContext::exec_gemm_raw on Vega II:
    //    - MpsF32 (NN, NT, TN) and MpsF32SwapT (TN) MUST succeed and match FP64 reference.
    //    - W64F32_64x64 MUST reject unaligned offsets cleanly with Err.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster_block_on(instance.enumerate_adapters(wgpu::Backends::METAL));
    let adapter = adapters
        .into_iter()
        .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .expect("discrete Vega II adapter");
    let (wdev, wqueue) =
        pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("request wgpu device");

    let mut ctx = unsafe {
        let raw_dev = {
            let h = wdev
                .as_hal::<wgpu_hal::api::Metal>()
                .expect("Metal HAL device");
            (&**h.raw_device()) as *const _ as *mut c_void
        };
        let raw_q = {
            let h = wqueue
                .as_hal::<wgpu_hal::api::Metal>()
                .expect("Metal HAL queue");
            h.as_raw() as *const _ as *mut c_void
        };
        MetalExternalContext::from_raw_device_and_queue(raw_dev, raw_q).expect("external ctx")
    };
    assert_eq!(ctx.info().registry_id_hex, "0x0000000100000c47");

    // Odd dims + genuinely non-16-byte-aligned byte offsets: a_off=36, b_off=12, c_off=20
    let (m, n, k) = (17usize, 29usize, 23usize);
    let (a_off, b_off, c_off) = (36u64, 12u64, 20u64);
    let mut rng = DetRng::new(0xFA11_0036);
    let a_vals = rng.fill_vec(k * m, 0.8); // TN physical A is [K, M]
    let b_vals = rng.fill_vec(k * n, 0.2); // TN physical B is [K, N]
    let ref_c = gemm_ref_f64(GemmLayout::TN, m, n, k, &a_vals, m, &b_vals, n);

    let make_buf = |size: u64, usage: wgpu::BufferUsages| {
        wdev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let a_bytes = (a_vals.len() * 4) as u64;
    let b_bytes = (b_vals.len() * 4) as u64;
    let c_bytes = (m * n * 4) as u64;
    let buf_a = make_buf(
        a_off + a_bytes + 64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let buf_b = make_buf(
        b_off + b_bytes + 64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let buf_c = make_buf(
        c_off + c_bytes + 64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    let buf_stg = make_buf(
        c_bytes,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &f in v {
            out.extend_from_slice(&f.to_ne_bytes());
        }
        out
    };
    wqueue.write_buffer(&buf_a, a_off, &f32_to_bytes(&a_vals));
    wqueue.write_buffer(&buf_b, b_off, &f32_to_bytes(&b_vals));
    // Initialize buf_c in wgpu-core and flush writes before raw Metal exec
    let mut init_enc = wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    init_enc.clear_buffer(&buf_c, 0, None);
    wqueue.submit([init_enc.finish()]);

    let (ptr_a, ptr_b, ptr_c) = unsafe {
        let pa =
            buf_a.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _ as *mut c_void;
        let pb =
            buf_b.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _ as *mut c_void;
        let pc =
            buf_c.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _ as *mut c_void;
        (pa, pb, pc)
    };

    // Unaligned W64F32 must be rejected cleanly with Err.
    let bad_w64 = RawGemmParams::contiguous(
        GemmKind::W64F32_64x64,
        GemmLayout::TN,
        m,
        n,
        k,
        a_off,
        b_off,
        c_off,
        1,
    );
    let w64_res = unsafe { ctx.exec_gemm_raw(&bad_w64, ptr_a, ptr_b, ptr_c, true, None) };
    assert!(
        w64_res.is_err(),
        "w64_f32 must reject non-16-byte-aligned offsets (36/12/20)"
    );

    // MpsF32 and MpsF32SwapT must both succeed accurately at 36/12/20 byte offsets!
    for kind in [GemmKind::MpsF32, GemmKind::MpsF32SwapT] {
        let params =
            RawGemmParams::contiguous(kind, GemmLayout::TN, m, n, k, a_off, b_off, c_off, 1);
        unsafe { ctx.exec_gemm_raw(&params, ptr_a, ptr_b, ptr_c, true, None) }
            .unwrap_or_else(|e| panic!("{kind:?} failed at 36/12/20 offset: {e}"));

        let mut enc = wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&buf_c, c_off, &buf_stg, 0, c_bytes);
        wqueue.submit([enc.finish()]);
        let slice = buf_stg.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = wdev.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().expect("map staging");
        let mapped = slice.get_mapped_range().expect("get mapped range");
        let got: Vec<f32> = mapped
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_ne_bytes(c))
            .collect();
        drop(mapped);
        buf_stg.unmap();

        let err = compare_vs_f64(&got, m, n, n, &ref_c, 1e-4, 1e-3);
        assert!(
            err.all_finite && err.rel_l2 < 1e-5,
            "{kind:?} at 36/12/20 offset failed: {err:?}"
        );
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_t5_ops_pso_audit_causality_accuracy_and_fallbacks_on_vega() {
    use bellows_train::telemetry::{make_wgpu_device, probe_device};

    let device = make_wgpu_device(0);
    let probe = probe_device(&device, "wgpu", Some(0));
    assert_eq!(
        probe.registry_entry_id_hex.as_deref(),
        Some("0x0000000100000c47")
    );
    assert!(probe.wgpu_metal_interop_registered);
    let flex = make_flex_device();

    // 1. Audit all 20 T5c Metal pipelines for wave64 and th_max >= 512 (zero VGPR spill cliff).
    let audit = wgpu_metal_audit_t5_pipelines(0).expect("audit T5c pipelines");
    assert_eq!(audit.len(), 20);
    println!("=== T5c PSO Audit (gfx906 / 0x0000000100000c47) ===");
    for (name, th_max, th_width) in &audit {
        println!("  {name:38} th_max={th_max:4}  th_width={th_width}");
        assert_eq!(*th_width, 64, "pipeline {name} expected wave64");
        assert!(
            *th_max >= 512,
            "pipeline {name} hit VGPR spill cliff: th_max={th_max} < 512"
        );
    }

    // 2. Fused Causal Self-Attention (DH = 16, 32, 64; tiny T=1, odd T=13/71, T=128/256).
    set_attn_accel_mode(MetalOpMode::Metal).unwrap();
    let mut rng = DetRng::new(0x75CA_0001);
    for &(b, t, h, dh) in &[
        (1usize, 1, 2, 16),
        (3, 13, 4, 16),
        (2, 71, 8, 32),
        (2, 128, 4, 64),
        (2, 256, 4, 32),
    ] {
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.8);
        let kv = rng.fill_vec(b * t * d, 0.8);
        let vv = rng.fill_vec(b * t * d, 0.8);
        let gv = rng.fill_vec(b * t * d, 0.4);

        let qr =
            Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &flex).require_grad();
        let kr =
            Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &flex).require_grad();
        let vr =
            Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &flex).require_grad();
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
        let grads_r = (or.clone() * gr_t).sum().backward();

        reset_linear_accel_stats();
        let qe = Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device).require_grad();
        let ke = Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device).require_grad();
        let ve = Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device).require_grad();
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
        let grads_e = (oe.clone() * ge_t).sum().backward();
        device.sync().expect("sync causal attn");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_attn_fwd, 1, "({b},{t},{h},{dh}) {stats:?}");
        assert_eq!(stats.metal_attn_bwd, 1, "({b},{t},{h},{dh}) {stats:?}");
        assert_eq!(stats.t5_op_fallbacks, 0, "({b},{t},{h},{dh}) {stats:?}");

        let (o_max, o_rel) = rel_l2_diff(&to_vec_f32(&oe), &to_vec_f32(&or));
        let (dq_max, dq_rel) = rel_l2_diff(
            &to_vec_f32(&qe.grad(&grads_e).unwrap()),
            &to_vec_f32(&qr.grad(&grads_r).unwrap()),
        );
        let (dk_max, dk_rel) = rel_l2_diff(
            &to_vec_f32(&ke.grad(&grads_e).unwrap()),
            &to_vec_f32(&kr.grad(&grads_r).unwrap()),
        );
        let (dv_max, dv_rel) = rel_l2_diff(
            &to_vec_f32(&ve.grad(&grads_e).unwrap()),
            &to_vec_f32(&vr.grad(&grads_r).unwrap()),
        );
        assert!(
            o_rel < 2e-5 && dq_rel < 2e-5 && dk_rel < 2e-5 && dv_rel < 2e-5,
            "gpu attn ({b},{t},{h},{dh}) mismatch: o=({o_max:.2e},{o_rel:.2e}) dq=({dq_max:.2e},{dq_rel:.2e}) dk=({dk_max:.2e},{dk_rel:.2e}) dv=({dv_max:.2e},{dv_rel:.2e})"
        );
    }

    // 2b. Exact strict causality check (mutating future positions t >= 35 must have ZERO effect on t < 35).
    {
        let (b, t, h, dh) = (2usize, 70, 4, 32);
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.8);
        let kv = rng.fill_vec(b * t * d, 0.8);
        let vv = rng.fill_vec(b * t * d, 0.8);
        let mut qv2 = qv.clone();
        let mut kv2 = kv.clone();
        let mut vv2 = vv.clone();
        for bi in 0..b {
            for ti in 35..t {
                for di in 0..d {
                    let idx = (bi * t + ti) * d + di;
                    qv2[idx] += 3.0;
                    kv2[idx] -= 2.5;
                    vv2[idx] += 4.0;
                }
            }
        }
        let o1 = to_vec_f32(&bellows_causal_attn_tensor(
            Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device),
            Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device),
            Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device),
            h,
        ));
        let o2 = to_vec_f32(&bellows_causal_attn_tensor(
            Tensor::<3>::from_data(TensorData::new(qv2, [b, t, d]), &device),
            Tensor::<3>::from_data(TensorData::new(kv2, [b, t, d]), &device),
            Tensor::<3>::from_data(TensorData::new(vv2, [b, t, d]), &device),
            h,
        ));
        for bi in 0..b {
            for ti in 0..35 {
                for di in 0..d {
                    let idx = (bi * t + ti) * d + di;
                    assert_eq!(
                        o1[idx], o2[idx],
                        "causal leakage at b={bi} t={ti} d={di}: {} vs {}",
                        o1[idx], o2[idx]
                    );
                }
            }
        }
    }

    // 2c. Unsupported head dim DH=24 falls back cleanly to stock with exact accuracy.
    {
        let (b, t, h, dh) = (2usize, 19, 3, 24);
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.6);
        let kv = rng.fill_vec(b * t * d, 0.6);
        let vv = rng.fill_vec(b * t * d, 0.6);
        let gv = rng.fill_vec(b * t * d, 0.4);

        let qr =
            Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &flex).require_grad();
        let kr =
            Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &flex).require_grad();
        let vr =
            Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &flex).require_grad();
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
        let grads_r = (or.clone() * gr_t).sum().backward();

        reset_linear_accel_stats();
        let qe = Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device).require_grad();
        let ke = Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device).require_grad();
        let ve = Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device).require_grad();
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
        let grads_e = (oe.clone() * ge_t).sum().backward();
        device.sync().expect("sync fallback attn");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_attn_fwd, 0);
        assert_eq!(stats.metal_attn_bwd, 0);
        assert_eq!(stats.t5_op_fallbacks, 2);
        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe), &to_vec_f32(&or));
        let (_, dq_rel) = rel_l2_diff(
            &to_vec_f32(&qe.grad(&grads_e).unwrap()),
            &to_vec_f32(&qr.grad(&grads_r).unwrap()),
        );
        assert!(o_rel < 2e-5 && dq_rel < 2e-5);
    }

    // 3. Fused & standalone linear bias gradient across split_m=1 and split_m>1 shapes.
    set_bias_grad_accel_mode(MetalOpMode::Metal).unwrap();
    for mode in [LinearAccelMode::Mps, LinearAccelMode::MpsSplitK] {
        set_linear_accel_mode(mode).unwrap();
        for &(m, k, n) in &[
            (1usize, 1, 1),
            (39, 131, 259),
            (8192, 512, 256),
            (1024, 128, 512),
        ] {
            let xv = rng.fill_vec(m * k, 0.5);
            let wv = rng.fill_vec(k * n, 0.08);
            let bv = rng.fill_vec(n, 0.05);
            let gv = rng.fill_vec(m * n, 0.2);

            let xr =
                Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, k]), &flex).require_grad();
            let wr =
                Tensor::<2>::from_data(TensorData::new(wv.clone(), [k, n]), &flex).require_grad();
            let br = Tensor::<1>::from_data(TensorData::new(bv.clone(), [n]), &flex).require_grad();
            let gr_t = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, n]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
            let grads_r = (yr * gr_t).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, k]), &device).require_grad();
            let we = Tensor::<2>::from_data(TensorData::new(wv, [k, n]), &device).require_grad();
            let be = Tensor::<1>::from_data(TensorData::new(bv, [n]), &device).require_grad();
            let ge_t = Tensor::<2>::from_data(TensorData::new(gv, [m, n]), &device);
            let ye = bellows_linear_tensor(xe.clone(), we.clone(), Some(be.clone()));
            let grads_e = (ye * ge_t).sum().backward();
            device.sync().expect("sync xwb backward");

            let stats = linear_accel_stats();
            assert_eq!(
                stats.metal_bias_grad_fused, 1,
                "{mode:?} ({m},{k},{n}) {stats:?}"
            );
            assert_eq!(stats.t5_op_fallbacks, 0, "{mode:?} ({m},{k},{n}) {stats:?}");

            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&grads_e).unwrap()),
                &to_vec_f32(&xr.grad(&grads_r).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&grads_e).unwrap()),
                &to_vec_f32(&wr.grad(&grads_r).unwrap()),
            );
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&grads_e).unwrap()),
                &to_vec_f32(&br.grad(&grads_r).unwrap()),
            );
            assert!(
                dx_rel < 2e-5 && dw_rel < 2e-5 && db_rel < 2e-5,
                "xwb ({m},{k},{n}) mismatch: dx={dx_rel} dw={dw_rel} db={db_rel}"
            );
        }

        // Standalone bias-only backward (x and weight frozen) -> exercises metal_bias_grad_standalone.
        let xv = rng.fill_vec(512 * 64, 0.5);
        let wv = rng.fill_vec(64 * 129, 0.1);
        let bv = rng.fill_vec(129, 0.05);
        let gv = rng.fill_vec(512 * 129, 0.2);

        let xr = Tensor::<2>::from_data(TensorData::new(xv.clone(), [512, 64]), &flex);
        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [64, 129]), &flex);
        let br = Tensor::<1>::from_data(TensorData::new(bv.clone(), [129]), &flex).require_grad();
        let gr_t = Tensor::<2>::from_data(TensorData::new(gv.clone(), [512, 129]), &flex);
        let grads_r = (burn::tensor::module::linear(xr, wr, Some(br.clone())) * gr_t)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(xv, [512, 64]), &device);
        let we = Tensor::<2>::from_data(TensorData::new(wv, [64, 129]), &device);
        let be = Tensor::<1>::from_data(TensorData::new(bv, [129]), &device).require_grad();
        let ge_t = Tensor::<2>::from_data(TensorData::new(gv, [512, 129]), &device);
        let grads_e = (bellows_linear_tensor(xe, we, Some(be.clone())) * ge_t)
            .sum()
            .backward();
        device.sync().expect("sync standalone bias grad");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_bias_grad_standalone, 1);
        assert_eq!(stats.t5_op_fallbacks, 0);
        let (_, db_rel) = rel_l2_diff(
            &to_vec_f32(&be.grad(&grads_e).unwrap()),
            &to_vec_f32(&br.grad(&grads_r).unwrap()),
        );
        assert!(db_rel < 2e-5, "standalone db_rel={db_rel}");
    }

    // 4. Deterministic zero-atomic embedding backward (heavy collisions, odd D, unseen rows, V>2048 fallback).
    set_emb_bwd_accel_mode(MetalOpMode::Metal).unwrap();
    for &(b, t, v, d) in &[(8usize, 128, 256, 131), (64, 128, 256, 512)] {
        let wv = rng.fill_vec(v * d, 0.2);
        // Restrict indices to 65 ASCII byte values (32..97) so rows 0..32 & 97..256 are unseen!
        let idxv: Vec<i32> = (0..(b * t))
            .map(|i| 32 + ((i * 37 + 13) % 65) as i32)
            .collect();
        let gv = rng.fill_vec(b * t * d, 0.15);

        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [v, d]), &flex).require_grad();
        let ir = Tensor::<2, Int>::from_data(TensorData::new(idxv.clone(), [b, t]), &flex);
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let grads_r = (burn::tensor::module::embedding(wr.clone(), ir) * gr_t)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let we = Tensor::<2>::from_data(TensorData::new(wv, [v, d]), &device).require_grad();
        let ie = Tensor::<2, Int>::from_data(TensorData::new(idxv, [b, t]), &device);
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let grads_e = (bellows_embedding_tensor(we.clone(), ie) * ge_t)
            .sum()
            .backward();
        device.sync().expect("sync embedding bwd");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_emb_bwd, 1);
        assert_eq!(stats.t5_op_fallbacks, 0);

        let dw_e = to_vec_f32(&we.grad(&grads_e).unwrap());
        let dw_r = to_vec_f32(&wr.grad(&grads_r).unwrap());
        let (dw_max, dw_rel) = rel_l2_diff(&dw_e, &dw_r);
        assert!(
            dw_rel < 2e-5,
            "emb bwd ({b},{t},{v},{d}) mismatch: max={dw_max:.2e} rel={dw_rel:.2e}"
        );
        // Verify unseen vocab rows are exact 0.0.
        for row in 0..32 {
            for c in 0..d {
                assert_eq!(dw_e[row * d + c], 0.0, "unseen row {row} non-zero");
            }
        }
    }

    // V=2049 (> 2048 gate) falls back cleanly.
    {
        let (b, t, v, d) = (2usize, 16, 2049, 16);
        let wv = rng.fill_vec(v * d, 0.1);
        let idxv: Vec<i32> = (0..(b * t)).map(|i| (i * 19 % v) as i32).collect();
        let gv = rng.fill_vec(b * t * d, 0.2);

        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [v, d]), &flex).require_grad();
        let ir = Tensor::<2, Int>::from_data(TensorData::new(idxv.clone(), [b, t]), &flex);
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let grads_r = (burn::tensor::module::embedding(wr.clone(), ir) * gr_t)
            .sum()
            .backward();

        reset_linear_accel_stats();
        let we = Tensor::<2>::from_data(TensorData::new(wv, [v, d]), &device).require_grad();
        let ie = Tensor::<2, Int>::from_data(TensorData::new(idxv, [b, t]), &device);
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let grads_e = (bellows_embedding_tensor(we.clone(), ie) * ge_t)
            .sum()
            .backward();
        device.sync().expect("sync embedding fallback");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_emb_bwd, 0);
        assert_eq!(stats.t5_op_fallbacks, 1);
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&grads_e).unwrap()),
            &to_vec_f32(&wr.grad(&grads_r).unwrap()),
        );
        assert!(dw_rel < 2e-5);
    }

    set_linear_accel_mode(LinearAccelMode::Stock).unwrap();
    set_attn_accel_mode(MetalOpMode::Stock).unwrap();
    set_bias_grad_accel_mode(MetalOpMode::Stock).unwrap();
    set_emb_bwd_accel_mode(MetalOpMode::Stock).unwrap();
    assert_eq!(wgpu_metal_async_error_count(0), 0);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_t5_adversarial_i64_extreme_logits_long_seq_and_frozen_qkv_on_vega() {
    use bellows_metal::MetalExternalContext;
    use bellows_train::telemetry::make_wgpu_device;
    use cubecl_wgpu::wgpu;
    use std::ffi::c_void;

    let device = make_wgpu_device(0);
    let flex = make_flex_device();
    let mut rng = DetRng::new(0xBAD5_7501);

    // 1. Causal attention: extreme large-magnitude logits (+-10.0 and +-50.0), T=513,
    //    frozen Q/K/V subsets, shared Q==K==V, and sliced/transposed non-contiguous Q/K/V!
    set_attn_accel_mode(MetalOpMode::Metal).unwrap();
    for &(b, t, h, dh, scale_mag) in &[
        (1usize, 65, 2, 32, 10.0_f32),
        (1, 65, 2, 32, 50.0_f32),
        (1, 33, 2, 64, 50.0_f32),
        (1, 513, 2, 32, 0.8_f32),
    ] {
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, scale_mag);
        let kv = rng.fill_vec(b * t * d, scale_mag);
        let vv = rng.fill_vec(b * t * d, 1.0);
        let gv = rng.fill_vec(b * t * d, 0.5);

        let qr =
            Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &flex).require_grad();
        let kr =
            Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &flex).require_grad();
        let vr =
            Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &flex).require_grad();
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
        let grads_r = (or.clone() * gr_t).sum().backward();

        reset_linear_accel_stats();
        let qe = Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device).require_grad();
        let ke = Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device).require_grad();
        let ve = Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device).require_grad();
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
        let grads_e = (oe.clone() * ge_t).sum().backward();
        device.sync().expect("sync extreme/long causal attn");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_attn_fwd, 1);
        assert_eq!(stats.metal_attn_bwd, 1);
        assert_eq!(stats.t5_op_fallbacks, 0);

        let oe_v = to_vec_f32(&oe);
        let dqe_v = to_vec_f32(&qe.grad(&grads_e).unwrap());
        let dke_v = to_vec_f32(&ke.grad(&grads_e).unwrap());
        let dve_v = to_vec_f32(&ve.grad(&grads_e).unwrap());
        assert!(
            oe_v.iter().all(|v| v.is_finite())
                && dqe_v.iter().all(|v| v.is_finite())
                && dke_v.iter().all(|v| v.is_finite())
                && dve_v.iter().all(|v| v.is_finite()),
            "non-finite output/grad for ({b},{t},{h},{dh}) mag={scale_mag}"
        );

        let (o_max, o_rel) = rel_l2_diff(&oe_v, &to_vec_f32(&or));
        let (dq_max, dq_rel) = rel_l2_diff(&dqe_v, &to_vec_f32(&qr.grad(&grads_r).unwrap()));
        let (dk_max, dk_rel) = rel_l2_diff(&dke_v, &to_vec_f32(&kr.grad(&grads_r).unwrap()));
        let (dv_max, dv_rel) = rel_l2_diff(&dve_v, &to_vec_f32(&vr.grad(&grads_r).unwrap()));
        println!(
            "  attn ({b},{t},{h},{dh}) mag={scale_mag:4.1}: o=({o_max:.2e},{o_rel:.2e}) dq=({dq_max:.2e},{dq_rel:.2e}) dk=({dk_max:.2e},{dk_rel:.2e}) dv=({dv_max:.2e},{dv_rel:.2e})"
        );
        let tol = if scale_mag >= 50.0 { 2e-4 } else { 2e-5 };
        let ok = |max_a: f64, rel: f64| max_a < 1e-6 || rel < tol;
        assert!(
            ok(o_max, o_rel) && ok(dq_max, dq_rel) && ok(dk_max, dk_rel) && ok(dv_max, dv_rel),
            "extreme/long attn ({b},{t},{h},{dh}) mag={scale_mag} mismatch (tol={tol:.1e}): o=({o_max:.2e},{o_rel:.2e}) dq=({dq_max:.2e},{dq_rel:.2e}) dk=({dk_max:.2e},{dk_rel:.2e}) dv=({dv_max:.2e},{dv_rel:.2e})"
        );
    }

    // 1b. Frozen Q/K/V subsets + shared Q==K==V + transposed/sliced non-contiguous inputs!
    {
        let (b, t, h, dh) = (2usize, 37, 2, 32);
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.7);
        let kv = rng.fill_vec(b * t * d, 0.7);
        let vv = rng.fill_vec(b * t * d, 0.7);
        let gv = rng.fill_vec(b * t * d, 0.4);

        for (track_q, track_k, track_v) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, true),
        ] {
            let mut qr = Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &flex);
            let mut kr = Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &flex);
            let mut vr = Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &flex);
            if track_q {
                qr = qr.require_grad();
            }
            if track_k {
                kr = kr.require_grad();
            }
            if track_v {
                vr = vr.require_grad();
            }
            let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
            let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
            let grads_r = (or * gr_t).sum().backward();

            let mut qe = Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device);
            let mut ke = Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device);
            let mut ve = Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device);
            if track_q {
                qe = qe.require_grad();
            }
            if track_k {
                ke = ke.require_grad();
            }
            if track_v {
                ve = ve.require_grad();
            }
            let ge_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &device);
            let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
            let grads_e = (oe * ge_t).sum().backward();
            device.sync().expect("sync frozen QKV");

            if track_q {
                let (_, rel) = rel_l2_diff(
                    &to_vec_f32(&qe.grad(&grads_e).unwrap()),
                    &to_vec_f32(&qr.grad(&grads_r).unwrap()),
                );
                assert!(
                    rel < 2e-5,
                    "frozen ({track_q},{track_k},{track_v}) dq={rel}"
                );
            }
            if track_k {
                let (_, rel) = rel_l2_diff(
                    &to_vec_f32(&ke.grad(&grads_e).unwrap()),
                    &to_vec_f32(&kr.grad(&grads_r).unwrap()),
                );
                assert!(
                    rel < 2e-5,
                    "frozen ({track_q},{track_k},{track_v}) dk={rel}"
                );
            }
            if track_v {
                let (_, rel) = rel_l2_diff(
                    &to_vec_f32(&ve.grad(&grads_e).unwrap()),
                    &to_vec_f32(&vr.grad(&grads_r).unwrap()),
                );
                assert!(
                    rel < 2e-5,
                    "frozen ({track_q},{track_k},{track_v}) dv={rel}"
                );
            }
        }

        // Shared Q == K == V + transposed non-contiguous input `[b, d, t].swap_dims(1, 2)`
        let xv = rng.fill_vec(b * d * t, 0.7);
        let xr =
            Tensor::<3>::from_data(TensorData::new(xv.clone(), [b, d, t]), &flex).require_grad();
        let xrt = xr.clone().swap_dims(1, 2);
        let gr_t = Tensor::<3>::from_data(TensorData::new(gv.clone(), [b, t, d]), &flex);
        let or = stock_causal_attn_ref(xrt.clone(), xrt.clone(), xrt, h);
        let grads_r = (or.clone() * gr_t).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<3>::from_data(TensorData::new(xv, [b, d, t]), &device).require_grad();
        let xet = xe.clone().swap_dims(1, 2);
        let ge_t = Tensor::<3>::from_data(TensorData::new(gv, [b, t, d]), &device);
        let oe = bellows_causal_attn_tensor(xet.clone(), xet.clone(), xet, h);
        let grads_e = (oe.clone() * ge_t).sum().backward();
        device.sync().expect("sync shared transposed QKV");
        let stats = linear_accel_stats();
        assert_eq!(stats.metal_attn_fwd, 1);
        assert_eq!(stats.metal_attn_bwd, 1);
        assert!(
            stats.contiguous_copies >= 3,
            "expected contiguous copies on transposed QKV: {stats:?}"
        );
        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe), &to_vec_f32(&or));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&grads_e).unwrap()),
            &to_vec_f32(&xr.grad(&grads_r).unwrap()),
        );
        assert!(
            o_rel < 2e-5 && dx_rel < 2e-5,
            "shared transposed QKV mismatch: o={o_rel} dx={dx_rel}"
        );
    }

    // 2. Direct MetalExternalContext tests:
    //    - exec_embedding_bwd_raw with is_i64=true (f4 and scalar), including negative,
    //      out-of-range, and 32-bit-wrapping indices `(1i64 << 32) + v`!
    //    - exec_bias_grad_raw & exec_embedding_bwd_raw at non-16B offsets (4/12B) with N%4==0, D%4==0
    //    - exec_causal_attn_fwd_raw rejecting non-16B offset cleanly
    {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster_block_on(instance.enumerate_adapters(wgpu::Backends::METAL));
        let adapter = adapters
            .into_iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .expect("discrete Vega II adapter");
        let (wdev, wqueue) =
            pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("request wgpu device");

        let mut ctx = unsafe {
            let raw_dev = {
                let h = wdev
                    .as_hal::<wgpu_hal::api::Metal>()
                    .expect("Metal HAL device");
                (&**h.raw_device()) as *const _ as *mut c_void
            };
            let raw_q = {
                let h = wqueue
                    .as_hal::<wgpu_hal::api::Metal>()
                    .expect("Metal HAL queue");
                h.as_raw() as *const _ as *mut c_void
            };
            MetalExternalContext::from_raw_device_and_queue(raw_dev, raw_q).expect("external ctx")
        };

        let make_buf = |size: u64, usage: wgpu::BufferUsages| {
            wdev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &f in v {
                out.extend_from_slice(&f.to_ne_bytes());
            }
            out
        };
        let i64_to_bytes = |v: &[i64]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 8);
            for &x in v {
                out.extend_from_slice(&x.to_ne_bytes());
            }
            out
        };
        let read_f32 = |buf: &wgpu::Buffer, offset: u64, count: usize| -> Vec<f32> {
            let bytes = (count * 4) as u64;
            let stg = make_buf(
                bytes,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );
            let mut enc = wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(buf, offset, &stg, 0, bytes);
            wqueue.submit([enc.finish()]);
            let slice = stg.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = wdev.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().expect("map staging");
            let mapped = slice.get_mapped_range().expect("get mapped range");
            let got: Vec<f32> = mapped
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_ne_bytes(c))
                .collect();
            drop(mapped);
            stg.unmap();
            got
        };

        // 2a. i64 embedding_bwd (both D=32 f4 fast path AND D=13 scalar path AND non-16B offset!)
        for &(d, g_off, dw_off) in &[(32usize, 0u64, 0u64), (13, 0, 0), (32, 4, 12)] {
            let m = 300usize;
            let v = 16usize;
            let mut idx_i64 = Vec::with_capacity(m);
            for i in 0..m {
                let val: i64 = match i % 10 {
                    0 => -1,
                    1 => -100,
                    2 => i64::MIN,
                    3 => v as i64,
                    4 => (1i64 << 32) + 3, // MUST NOT wrap to 3!
                    5 => 1i64 << 32,       // MUST NOT wrap to 0!
                    _ => (i % v) as i64,
                };
                idx_i64.push(val);
            }
            let g_vals = rng.fill_vec(m * d, 0.5);
            let mut ref_dw = vec![0.0_f64; v * d];
            for (r, &idx) in idx_i64.iter().enumerate() {
                if idx >= 0 && (idx as usize) < v {
                    let row = idx as usize;
                    for c in 0..d {
                        ref_dw[row * d + c] += g_vals[r * d + c] as f64;
                    }
                }
            }

            let idx_off = 8u64;
            let buf_idx = make_buf(
                idx_off + (m * 8) as u64 + 64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let buf_g = make_buf(
                g_off + (m * d * 4) as u64 + 64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let buf_dw = make_buf(
                dw_off + (v * d * 4) as u64 + 64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            wqueue.write_buffer(&buf_idx, idx_off, &i64_to_bytes(&idx_i64));
            wqueue.write_buffer(&buf_g, g_off, &f32_to_bytes(&g_vals));
            let mut init_enc =
                wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            init_enc.clear_buffer(&buf_dw, 0, None);
            wqueue.submit([init_enc.finish()]);

            let (pidx, pg, pdw) = unsafe {
                let a = buf_idx
                    .as_hal::<wgpu_hal::api::Metal>()
                    .unwrap()
                    .raw_handle() as *const _ as *mut c_void;
                let b = buf_g.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                    as *mut c_void;
                let c = buf_dw
                    .as_hal::<wgpu_hal::api::Metal>()
                    .unwrap()
                    .raw_handle() as *const _ as *mut c_void;
                (a, b, c)
            };
            unsafe {
                ctx.exec_embedding_bwd_raw(
                    m, v, d, true, pidx, idx_off, pg, g_off, pdw, dw_off, true, None,
                )
            }
            .unwrap_or_else(|e| {
                panic!("i64 embedding_bwd (d={d} off={g_off}/{dw_off}) failed: {e}")
            });

            let got = read_f32(&buf_dw, dw_off, v * d);
            let ref_f32: Vec<f32> = ref_dw.iter().map(|&x| x as f32).collect();
            let (max_abs, rel) = rel_l2_diff(&got, &ref_f32);
            assert!(
                rel < 1e-5,
                "i64 embedding_bwd (d={d}, g_off={g_off}, dw_off={dw_off}) mismatch: max_abs={max_abs:.2e} rel={rel:.2e}"
            );
        }

        // 2b. bias_grad_raw at non-16B offsets (g_off=4, db_off=12) with N=64 (N%4==0) & M=512
        {
            let (m, n, g_off, db_off) = (512usize, 64usize, 4u64, 12u64);
            let g_vals = rng.fill_vec(m * n, 0.5);
            let mut ref_db = vec![0.0_f64; n];
            for r in 0..m {
                for c in 0..n {
                    ref_db[c] += g_vals[r * n + c] as f64;
                }
            }
            let buf_g = make_buf(
                g_off + (m * n * 4) as u64 + 64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let buf_db = make_buf(
                db_off + (n * 4) as u64 + 64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            wqueue.write_buffer(&buf_g, g_off, &f32_to_bytes(&g_vals));
            let mut init_enc =
                wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            init_enc.clear_buffer(&buf_db, 0, None);
            wqueue.submit([init_enc.finish()]);
            let (pg, pdb) = unsafe {
                let a = buf_g.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                    as *mut c_void;
                let b = buf_db
                    .as_hal::<wgpu_hal::api::Metal>()
                    .unwrap()
                    .raw_handle() as *const _ as *mut c_void;
                (a, b)
            };
            unsafe { ctx.exec_bias_grad_raw(m, n, pg, g_off, pdb, db_off, true, None) }
                .expect("unaligned bias_grad_raw");
            let got = read_f32(&buf_db, db_off, n);
            let ref_f32: Vec<f32> = ref_db.iter().map(|&x| x as f32).collect();
            let (max_abs, rel) = rel_l2_diff(&got, &ref_f32);
            assert!(
                rel < 1e-5,
                "unaligned bias_grad mismatch: max_abs={max_abs:.2e} rel={rel:.2e}"
            );

            // 2c. causal_attn_fwd_raw MUST cleanly reject non-16B offset (q_off=4)
            let bad = unsafe {
                ctx.exec_causal_attn_fwd_raw(
                    1, 16, 1, 16, 0.25, pg, 4, pg, 0, pg, 0, pg, 0, pdb, 0, true, None,
                )
            };
            assert!(bad.is_err(), "causal_attn_fwd_raw must reject q_off=4");
        }
    }

    set_attn_accel_mode(MetalOpMode::Stock).unwrap();
    assert_eq!(wgpu_metal_async_error_count(0), 0);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn pollster_block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Comprehensive GPU verification of all 43 T4 Metal pipelines (PSO `th_max >= 512`, wave64),
/// fused LayerNorm (FP32 & FP16), fused GELU (FP32 & FP16), FP16-IO/FP32-internal Causal Attn
/// (DH=16/32/64, odd T, extreme logits, exact 0.0 causality), AMP Linear (transposed W_T, Split-K
/// dW, frozen subsets, odd-dim fallback), Fused AMP QKV+Attn, and live GPU GradScaler overflow
/// injection & recovery on Vega II (`DiscreteGpu(0)`).
///
/// Run sequentially under `tools/bellows-gpu-run` with `MTL_DEBUG_LAYER=1` and
/// `MTL_SHADER_VALIDATION=1`.
#[test]
#[ignore]
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn test_t4_mixed_precision_ops_and_pso_audit_on_vega() {
    use bellows_train::config::{ModelConfig, OptimConfig};
    use bellows_train::data::TrainSampler;
    use bellows_train::model::{CausalLm, CausalRuntimeCache};
    use bellows_train::optim::{GlobalClipAdamW, GradScalerConfig};
    use bellows_train::telemetry::make_wgpu_device;
    use burn::tensor::DType;

    let device = make_wgpu_device(0);
    let flex = make_flex_device();

    // 1. Audit ALL 43 T4 Metal compute pipelines: every PSO must be wave64 and th_max >= 512.
    let audit = wgpu_metal_audit_t4_pipelines(0).expect("audit_t4_pipelines");
    assert_eq!(audit.len(), 43, "expected 43 T4 pipelines");
    for (name, th_max, th_width) in &audit {
        eprintln!("  [t4-pso] {name:40} th_max={th_max:4} th_width={th_width}");
        assert_eq!(
            *th_width, 64,
            "pipeline {name} expected wave64, got {th_width}"
        );
        assert!(
            *th_max >= 512,
            "pipeline {name} spilled registers: th_max={th_max} < 512"
        );
    }
    eprintln!("[t4-test] 1/7 PSO audit PASSED (43/43 pipelines wave64, th_max>=512)");

    let mut rng = DetRng::new(0x7404_9001);

    // 2. Metal LayerNorm (FP32->FP32 and FP32->FP16, aligned D=512 & odd D=131, with/without beta,
    //    and frozen parent subsets).
    for &(m, d, out_f16, with_beta) in &[
        (128usize, 512usize, false, true),
        (128, 512, true, true),
        (17, 131, false, true),
        (17, 131, true, false),
    ] {
        let xv = rng.fill_vec(m * d, 1.5);
        let gv = rng
            .fill_vec(d, 0.5)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let bv = rng.fill_vec(d, 0.2);
        let dyv = rng.fill_vec(m * d, 0.4);

        let xr = Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d]), &flex).require_grad();
        let gr = Tensor::<1>::from_data(TensorData::new(gv.clone(), [d]), &flex).require_grad();
        let br = with_beta.then(|| {
            Tensor::<1>::from_data(TensorData::new(bv.clone(), [d]), &flex).require_grad()
        });
        let dyr = Tensor::<2>::from_data(TensorData::new(dyv.clone(), [m, d]), &flex);
        let mean_r = xr.clone().mean_dim(1);
        let centered_r = xr.clone() - mean_r;
        let var_r = centered_r.clone().square().mean_dim(1);
        let mut yr = centered_r / (var_r + 1e-5_f32).sqrt() * gr.clone().unsqueeze_dim::<2>(0);
        if let Some(ref b) = br {
            yr = yr + b.clone().unsqueeze_dim::<2>(0);
        }
        let gsr = (yr.clone() * dyr).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, d]), &device).require_grad();
        let ge = Tensor::<1>::from_data(TensorData::new(gv, [d]), &device).require_grad();
        let be = with_beta
            .then(|| Tensor::<1>::from_data(TensorData::new(bv, [d]), &device).require_grad());
        let dye = Tensor::<2>::from_data(TensorData::new(dyv, [m, d]), &device);
        let dye_in = if out_f16 { dye.cast(DType::F16) } else { dye };
        let ye = bellows_layernorm_tensor(xe.clone(), ge.clone(), be.clone(), 1e-5, out_f16);
        assert_eq!(ye.dtype(), if out_f16 { DType::F16 } else { DType::F32 });
        let gse = (ye.clone() * dye_in).cast(DType::F32).sum().backward();
        device.sync().expect("sync metal ln");

        let stats = linear_accel_stats();
        assert_eq!(
            stats.metal_ln_fwd, 1,
            "LN ({m}x{d}, f16={out_f16}): {stats:?}"
        );
        assert_eq!(
            stats.metal_ln_bwd, 1,
            "LN ({m}x{d}, f16={out_f16}): {stats:?}"
        );
        assert_eq!(stats.t4_op_fallbacks, 0, "LN fallback: {stats:?}");

        let tol = if out_f16 { 5e-3 } else { 2e-5 };
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye.cast(DType::F32)), &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap()),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (_, dg_rel) = rel_l2_diff(
            &to_vec_f32(&ge.grad(&gse).unwrap()),
            &to_vec_f32(&gr.grad(&gsr).unwrap()),
        );
        assert!(
            y_rel < tol && dx_rel < tol && dg_rel < tol,
            "LN ({m}x{d}, f16={out_f16}, beta={with_beta}) mismatch: y={y_rel:.2e} dx={dx_rel:.2e} dg={dg_rel:.2e}"
        );
        if with_beta {
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.unwrap().grad(&gse).unwrap()),
                &to_vec_f32(&br.unwrap().grad(&gsr).unwrap()),
            );
            assert!(db_rel < tol, "LN db mismatch: {db_rel:.2e}");
        }
    }
    eprintln!("[t4-test] 2/7 Metal LayerNorm PASSED");

    // 3. Metal GELU (FP32 and FP16, aligned 4096 and odd 1027).
    for &(n, is_f16) in &[
        (4096usize, false),
        (4096, true),
        (1027, false),
        (1027, true),
    ] {
        let xv = rng.fill_vec(n, 4.0);
        let dyv = rng.fill_vec(n, 0.5);

        let xr = Tensor::<1>::from_data(TensorData::new(xv.clone(), [n]), &flex).require_grad();
        let dyr = Tensor::<1>::from_data(TensorData::new(dyv.clone(), [n]), &flex);
        let yr = gelu(xr.clone());
        let gsr = (yr.clone() * dyr).sum().backward();

        reset_linear_accel_stats();
        let xe_base = Tensor::<1>::from_data(TensorData::new(xv, [n]), &device);
        let xe = if is_f16 {
            xe_base.cast(DType::F16).require_grad()
        } else {
            xe_base.require_grad()
        };
        let dye_base = Tensor::<1>::from_data(TensorData::new(dyv, [n]), &device);
        let dye = if is_f16 {
            dye_base.cast(DType::F16)
        } else {
            dye_base
        };
        let ye = bellows_gelu_tensor(xe.clone());
        assert_eq!(ye.dtype(), if is_f16 { DType::F16 } else { DType::F32 });
        let gse = (ye.clone() * dye).cast(DType::F32).sum().backward();
        device.sync().expect("sync metal gelu");

        let stats = linear_accel_stats();
        assert_eq!(
            stats.metal_gelu_fwd, 1,
            "GELU ({n}, f16={is_f16}): {stats:?}"
        );
        assert_eq!(
            stats.metal_gelu_bwd, 1,
            "GELU ({n}, f16={is_f16}): {stats:?}"
        );
        assert_eq!(stats.t4_op_fallbacks, 0, "{stats:?}");

        let tol = if is_f16 { 5e-3 } else { 2e-5 };
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye.cast(DType::F32)), &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        assert!(
            y_rel < tol && dx_rel < tol,
            "GELU ({n}, f16={is_f16}) mismatch: y={y_rel:.2e} dx={dx_rel:.2e}"
        );
    }
    eprintln!("[t4-test] 3/7 Metal GELU PASSED");

    // 4. FP16-IO / FP32-internal Causal Self-Attention (DH=16/32/64, odd T=1/13/128/257, extreme logits,
    //    and exact 0.0 causality leakage).
    for &(b, t, h, dh, scale) in &[
        (2usize, 1usize, 2usize, 16usize, 1.0_f32),
        (2, 13, 4, 16, 1.0),
        (2, 128, 4, 32, 1.0),
        (1, 257, 2, 64, 1.0),
        (2, 33, 2, 32, 8.0), // extreme Q/K magnitudes -> large pre-softmax logits
    ] {
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, scale);
        let kv = rng.fill_vec(b * t * d, scale);
        let vv = rng.fill_vec(b * t * d, 1.0);
        let dov = rng.fill_vec(b * t * d, 0.5);

        let qr =
            Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &flex).require_grad();
        let kr =
            Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &flex).require_grad();
        let vr =
            Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &flex).require_grad();
        let dor = Tensor::<3>::from_data(TensorData::new(dov.clone(), [b, t, d]), &flex);
        let or = stock_causal_attn_ref(qr.clone(), kr.clone(), vr.clone(), h);
        let gsr = (or.clone() * dor).sum().backward();

        reset_linear_accel_stats();
        let qe = Tensor::<3>::from_data(TensorData::new(qv, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ke = Tensor::<3>::from_data(TensorData::new(kv, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ve = Tensor::<3>::from_data(TensorData::new(vv, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let doe = Tensor::<3>::from_data(TensorData::new(dov, [b, t, d]), &device).cast(DType::F16);
        let oe = bellows_causal_attn_tensor(qe.clone(), ke.clone(), ve.clone(), h);
        assert_eq!(oe.dtype(), DType::F16);
        let gse = (oe.clone() * doe).cast(DType::F32).sum().backward();
        device.sync().expect("sync attn f16");

        let stats = linear_accel_stats();
        assert_eq!(
            stats.metal_attn_f16_fwd, 1,
            "attn16 ({b},{t},{h},{dh}): {stats:?}"
        );
        assert_eq!(
            stats.metal_attn_f16_bwd, 1,
            "attn16 ({b},{t},{h},{dh}): {stats:?}"
        );
        assert_eq!(stats.t4_op_fallbacks, 0, "{stats:?}");

        let tol = if scale > 2.0 { 2e-2 } else { 5e-3 };
        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe.cast(DType::F32)), &to_vec_f32(&or));
        let (_, dq_rel) = rel_l2_diff(
            &to_vec_f32(&qe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&qr.grad(&gsr).unwrap()),
        );
        let (_, dk_rel) = rel_l2_diff(
            &to_vec_f32(&ke.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&kr.grad(&gsr).unwrap()),
        );
        let (_, dv_rel) = rel_l2_diff(
            &to_vec_f32(&ve.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&vr.grad(&gsr).unwrap()),
        );
        assert!(
            o_rel < tol && dq_rel < tol && dk_rel < tol && dv_rel < tol,
            "attn16 ({b},{t},{h},{dh}, s={scale}) mismatch: o={o_rel:.2e} dq={dq_rel:.2e} dk={dk_rel:.2e} dv={dv_rel:.2e}"
        );
    }
    eprintln!("[t4-test] 4/7 FP16-IO Causal Attention PASSED");

    // 5. AMP Linear: fc1 (transposed W_T_f16), fc2 (F16->F32), qkvo (Batched Split-K sk=8),
    //    d128 (Batched Split-K sk=16), frozen parent subsets, and odd-dim clean fallback.
    for &(m, d_in, d_out, x_f16, out_f16, with_bias) in &[
        (64usize, 512usize, 2048usize, true, true, true), // fc1 W_T_f16
        (64, 2048, 512, true, false, true),               // fc2 F16->F32
        (1024, 512, 512, true, false, true),              // qkvo Split-K sk=8
        (2048, 128, 512, true, true, false),              // d128 Split-K sk=16, no bias
        (32, 64, 64, false, false, true),                 // F32->F32 through AMP
    ] {
        let xv = rng.fill_vec(m * d_in, 0.5);
        let wv = rng.fill_vec(d_in * d_out, 0.05);
        let bv = rng.fill_vec(d_out, 0.05);
        let gv = rng.fill_vec(m * d_out, 0.1);

        let xr =
            Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d_in]), &flex).require_grad();
        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [d_in, d_out]), &flex)
            .require_grad();
        let br = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bv.clone(), [d_out]), &flex).require_grad()
        });
        let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, d_out]), &flex);
        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), br.clone());
        let gsr = (yr.clone() * gr).sum().backward();

        reset_linear_accel_stats();
        let xe_base = Tensor::<2>::from_data(TensorData::new(xv, [m, d_in]), &device);
        let xe = if x_f16 {
            xe_base.cast(DType::F16).require_grad()
        } else {
            xe_base.require_grad()
        };
        let we = Tensor::<2>::from_data(TensorData::new(wv, [d_in, d_out]), &device).require_grad();
        let be = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bv, [d_out]), &device).require_grad());
        let ge_base = Tensor::<2>::from_data(TensorData::new(gv, [m, d_out]), &device);
        let ge = if out_f16 {
            ge_base.cast(DType::F16)
        } else {
            ge_base
        };
        let ye = bellows_amp_linear_tensor(xe.clone(), we.clone(), be.clone(), out_f16);
        assert_eq!(ye.dtype(), if out_f16 { DType::F16 } else { DType::F32 });
        let gse = (ye.clone() * ge).cast(DType::F32).sum().backward();
        device.sync().expect("sync amp linear");

        let stats = linear_accel_stats();
        assert_eq!(
            stats.amp_linear_fwd, 1,
            "amp_lin ({m}x{d_in}x{d_out}): {stats:?}"
        );
        assert_eq!(
            stats.amp_linear_bwd, 1,
            "amp_lin ({m}x{d_in}x{d_out}): {stats:?}"
        );
        assert_eq!(stats.t4_op_fallbacks, 0, "{stats:?}");

        let dw = we.grad(&gse).unwrap();
        assert_eq!(dw.dtype(), DType::F32, "AMP dW must be strict FP32");
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye.cast(DType::F32)), &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (_, dw_rel) = rel_l2_diff(&to_vec_f32(&dw), &to_vec_f32(&wr.grad(&gsr).unwrap()));
        assert!(
            y_rel < 5e-3 && dx_rel < 5e-3 && dw_rel < 5e-3,
            "amp_lin ({m}x{d_in}x{d_out}) mismatch: y={y_rel:.2e} dx={dx_rel:.2e} dw={dw_rel:.2e}"
        );
        if with_bias {
            let db = be.unwrap().grad(&gse).unwrap();
            assert_eq!(db.dtype(), DType::F32, "AMP dB must be strict FP32");
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&db),
                &to_vec_f32(&br.unwrap().grad(&gsr).unwrap()),
            );
            assert!(db_rel < 5e-3, "amp_lin dB mismatch: {db_rel:.2e}");
        }
    }

    // 5b. Odd-dim AMP linear (131 -> 259) must cleanly fall back with 0 crashes.
    {
        let (m, d_in, d_out) = (17usize, 131usize, 259usize);
        let xv = rng.fill_vec(m * d_in, 0.5);
        let wv = rng.fill_vec(d_in * d_out, 0.05);
        let gv = rng.fill_vec(m * d_out, 0.1);
        let xr =
            Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d_in]), &flex).require_grad();
        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [d_in, d_out]), &flex)
            .require_grad();
        let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, d_out]), &flex);
        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), None);
        let gsr = (yr.clone() * gr).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, d_in]), &device)
            .cast(DType::F16)
            .require_grad();
        let we = Tensor::<2>::from_data(TensorData::new(wv, [d_in, d_out]), &device).require_grad();
        let ge = Tensor::<2>::from_data(TensorData::new(gv, [m, d_out]), &device);
        let ye = bellows_amp_linear_tensor(xe.clone(), we.clone(), None, false);
        let gse = (ye.clone() * ge).sum().backward();
        device.sync().expect("sync odd amp fallback");
        let stats = linear_accel_stats();
        assert!(
            stats.t4_op_fallbacks >= 2,
            "odd dim must fall back cleanly: {stats:?}"
        );
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye), &to_vec_f32(&yr));
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&gse).unwrap()),
            &to_vec_f32(&wr.grad(&gsr).unwrap()),
        );
        assert!(
            y_rel < 5e-3 && dw_rel < 5e-3,
            "odd fallback mismatch: y={y_rel} dw={dw_rel}"
        );
    }
    // 5c. Frozen parent subsets on AMP Linear (x-only, w-only, b-only, x+b, w+b, x+w)
    for &(track_x, track_w, track_b) in &[
        (true, false, false),
        (false, true, false),
        (false, false, true),
        (true, false, true),
        (false, true, true),
        (true, true, false),
    ] {
        let (m, d_in, d_out) = (32usize, 64usize, 64usize);
        let xv = rng.fill_vec(m * d_in, 0.5);
        let wv = rng.fill_vec(d_in * d_out, 0.1);
        let bv = rng.fill_vec(d_out, 0.05);
        let gv = rng.fill_vec(m * d_out, 0.2);

        let mut xr = Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d_in]), &flex);
        let mut wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [d_in, d_out]), &flex);
        let mut br = Tensor::<1>::from_data(TensorData::new(bv.clone(), [d_out]), &flex);
        if track_x {
            xr = xr.require_grad();
        }
        if track_w {
            wr = wr.require_grad();
        }
        if track_b {
            br = br.require_grad();
        }
        let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, d_out]), &flex);
        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
        let gsr = (yr * gr).sum().backward();

        reset_linear_accel_stats();
        let mut xe =
            Tensor::<2>::from_data(TensorData::new(xv, [m, d_in]), &device).cast(DType::F16);
        let mut we = Tensor::<2>::from_data(TensorData::new(wv, [d_in, d_out]), &device);
        let mut be = Tensor::<1>::from_data(TensorData::new(bv, [d_out]), &device);
        if track_x {
            xe = xe.require_grad();
        }
        if track_w {
            we = we.require_grad();
        }
        if track_b {
            be = be.require_grad();
        }
        let ge = Tensor::<2>::from_data(TensorData::new(gv, [m, d_out]), &device);
        let ye = bellows_amp_linear_tensor(xe.clone(), we.clone(), Some(be.clone()), false);
        let gse = (ye * ge).sum().backward();
        device.sync().expect("sync frozen subset amp linear");

        let stats = linear_accel_stats();
        let expected_bwd = if (track_x ^ track_w) && track_b { 2 } else { 1 };
        assert_eq!(stats.amp_linear_fwd, 1);
        assert_eq!(stats.amp_linear_bwd, expected_bwd);
        assert_eq!(stats.t4_op_fallbacks, 0);
        if track_x {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
                &to_vec_f32(&xr.grad(&gsr).unwrap()),
            );
            assert!(
                rel < 5e-3,
                "frozen ({track_x},{track_w},{track_b}) dx rel={rel}"
            );
        }
        if track_w {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&gse).unwrap()),
                &to_vec_f32(&wr.grad(&gsr).unwrap()),
            );
            assert!(
                rel < 5e-3,
                "frozen ({track_x},{track_w},{track_b}) dw rel={rel}"
            );
        }
        if track_b {
            let (_, rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&gse).unwrap()),
                &to_vec_f32(&br.grad(&gsr).unwrap()),
            );
            assert!(
                rel < 5e-3,
                "frozen ({track_x},{track_w},{track_b}) db rel={rel}"
            );
        }
    }
    eprintln!("[t4-test] 5/7 AMP Linear (transposed/Split-K/fallback/frozen) PASSED");

    // 6. Fused AMP QKV + Causal Attention (D=128 H=4 and D=512 H=16, with & without bias).
    for &(b, t, d, h, with_bias) in &[
        (4usize, 64usize, 128usize, 4usize, true),
        (2, 128, 512, 16, true),
        (2, 32, 128, 4, false),
    ] {
        let xv = rng.fill_vec(b * t * d, 0.5);
        let wqv = rng.fill_vec(d * d, 0.05);
        let wkv = rng.fill_vec(d * d, 0.05);
        let wvv = rng.fill_vec(d * d, 0.05);
        let bqv = rng.fill_vec(d, 0.05);
        let bkv = rng.fill_vec(d, 0.05);
        let bvv = rng.fill_vec(d, 0.05);
        let dov = rng.fill_vec(b * t * d, 0.1);

        let xr =
            Tensor::<3>::from_data(TensorData::new(xv.clone(), [b, t, d]), &flex).require_grad();
        let wqr =
            Tensor::<2>::from_data(TensorData::new(wqv.clone(), [d, d]), &flex).require_grad();
        let wkr =
            Tensor::<2>::from_data(TensorData::new(wkv.clone(), [d, d]), &flex).require_grad();
        let wvr =
            Tensor::<2>::from_data(TensorData::new(wvv.clone(), [d, d]), &flex).require_grad();
        let bqr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bqv.clone(), [d]), &flex).require_grad()
        });
        let bkr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bkv.clone(), [d]), &flex).require_grad()
        });
        let bvr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bvv.clone(), [d]), &flex).require_grad()
        });
        let dor = Tensor::<3>::from_data(TensorData::new(dov.clone(), [b, t, d]), &flex);
        let qr = burn::tensor::module::linear(xr.clone(), wqr.clone(), bqr.clone());
        let kr = burn::tensor::module::linear(xr.clone(), wkr.clone(), bkr.clone());
        let vr = burn::tensor::module::linear(xr.clone(), wvr.clone(), bvr.clone());
        let or = stock_causal_attn_ref(qr, kr, vr, h);
        let gsr = (or.clone() * dor).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<3>::from_data(TensorData::new(xv, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let wqe = Tensor::<2>::from_data(TensorData::new(wqv, [d, d]), &device).require_grad();
        let wke = Tensor::<2>::from_data(TensorData::new(wkv, [d, d]), &device).require_grad();
        let wve = Tensor::<2>::from_data(TensorData::new(wvv, [d, d]), &device).require_grad();
        let bqe = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bqv, [d]), &device).require_grad());
        let bke = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bkv, [d]), &device).require_grad());
        let bve = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bvv, [d]), &device).require_grad());
        let biases_e = match (bqe.clone(), bke.clone(), bve.clone()) {
            (Some(q), Some(k), Some(v)) => Some([q, k, v]),
            _ => None,
        };
        let doe = Tensor::<3>::from_data(TensorData::new(dov, [b, t, d]), &device).cast(DType::F16);
        let oe = bellows_amp_qkv_attn_tensor(
            xe.clone(),
            wqe.clone(),
            wke.clone(),
            wve.clone(),
            biases_e,
            h,
        );
        let gse = (oe.clone() * doe).cast(DType::F32).sum().backward();
        device.sync().expect("sync amp qkv attn");

        let stats = linear_accel_stats();
        assert_eq!(stats.amp_qkv_fwd, 1, "amp_qkv ({b},{t},{d}): {stats:?}");
        assert_eq!(stats.amp_qkv_bwd, 1, "amp_qkv ({b},{t},{d}): {stats:?}");
        assert_eq!(stats.metal_attn_f16_fwd, 1);
        assert_eq!(stats.metal_attn_f16_bwd, 1);
        assert_eq!(stats.t4_op_fallbacks, 0);

        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe.cast(DType::F32)), &to_vec_f32(&or));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (_, dwq_rel) = rel_l2_diff(
            &to_vec_f32(&wqe.grad(&gse).unwrap()),
            &to_vec_f32(&wqr.grad(&gsr).unwrap()),
        );
        let (_, dwk_rel) = rel_l2_diff(
            &to_vec_f32(&wke.grad(&gse).unwrap()),
            &to_vec_f32(&wkr.grad(&gsr).unwrap()),
        );
        let (_, dwv_rel) = rel_l2_diff(
            &to_vec_f32(&wve.grad(&gse).unwrap()),
            &to_vec_f32(&wvr.grad(&gsr).unwrap()),
        );
        assert!(
            o_rel < 5e-3 && dx_rel < 5e-3 && dwq_rel < 5e-3 && dwk_rel < 5e-3 && dwv_rel < 5e-3,
            "amp_qkv ({b},{t},{d}, bias={with_bias}) mismatch: o={o_rel:.2e} dx={dx_rel:.2e} dwq={dwq_rel:.2e} dwk={dwk_rel:.2e} dwv={dwv_rel:.2e}"
        );
    }
    eprintln!("[t4-test] 6/7 Fused AMP QKV + Causal Attention PASSED");

    // 7. Live GPU GradScaler overflow injection & recovery on full CausalLm under AmpFp16!
    {
        set_precision_mode(PrecisionMode::AmpFp16);
        set_emb_bwd_accel_mode(MetalOpMode::Metal).unwrap();
        let cfg = ModelConfig::baseline();
        let optim_cfg = OptimConfig::baseline();
        let mut model = CausalLm::init_seeded(&cfg, &device);
        let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
        let mut optim =
            GlobalClipAdamW::new_with_scaler(&optim_cfg, GradScalerConfig::amp_default());
        let mut sampler = TrainSampler::new(42);
        let synth: Vec<u8> = (0..8192).map(|i| ((i * 29 + 7) % 256) as u8).collect();

        // Step 1: clean AMP step
        let b1 = sampler.next_batch(&synth, 4, cfg.max_seq_len);
        let (x1, y1) = b1.to_tensors(&device);
        let l1 = model.forward_loss_only(x1, y1, &cache);
        let g1 = optim.scale_loss(l1.clone()).backward();
        let st1 = optim
            .step_with_loss_consuming(&mut model, l1, g1, &device, true)
            .unwrap();
        assert!(!st1.skipped_overflow && st1.loss.is_finite() && st1.optimizer_step == 1);
        model.audit_device_placement(&device, true);
        optim.audit_device_placement(&device);

        // Step 2: inject FP16 overflow via extreme scale (1e38) -> must skip update cleanly!
        let w_before = model.export_host_weights();
        let adam_before = optim.export_host_states();
        optim.scaler_state.scale = 1e38_f32;
        let b2 = sampler.next_batch(&synth, 4, cfg.max_seq_len);
        let (x2, y2) = b2.to_tensors(&device);
        let l2 = model.forward_loss_only(x2, y2, &cache);
        let g2 = optim.scale_loss(l2.clone()).backward();
        let st2 = optim
            .step_with_loss_consuming(&mut model, l2, g2, &device, true)
            .unwrap();
        assert!(
            st2.skipped_overflow,
            "extreme scale must trigger overflow skip on GPU"
        );
        assert_eq!(st2.optimizer_step, 1);
        assert_eq!(optim.scaler_state.overflow_steps, 1);
        assert_eq!(optim.scaler_state.scale, 0.5e38_f32);
        let w_after = model.export_host_weights();
        let adam_after = optim.export_host_states();
        for (name, wb) in &w_before {
            assert_eq!(wb.data, w_after[name].data, "GPU overflow mutated {name}");
            assert_eq!(adam_before[name].time, adam_after[name].time);
            assert_eq!(
                adam_before[name].moment_1.data,
                adam_after[name].moment_1.data
            );
            assert_eq!(
                adam_before[name].moment_2.data,
                adam_after[name].moment_2.data
            );
        }

        // Step 3: restore scale -> clean recovery
        optim.scaler_state.scale = 1024.0;
        let b3 = sampler.next_batch(&synth, 4, cfg.max_seq_len);
        let (x3, y3) = b3.to_tensors(&device);
        let l3 = model.forward_loss_only(x3, y3, &cache);
        let g3 = optim.scale_loss(l3.clone()).backward();
        let st3 = optim
            .step_with_loss_consuming(&mut model, l3, g3, &device, true)
            .unwrap();
        assert!(!st3.skipped_overflow && st3.loss.is_finite() && st3.optimizer_step == 2);
        device.sync().expect("sync after amp recovery");
    }
    eprintln!("[t4-test] 7/7 Live GPU GradScaler overflow skip & recovery PASSED");

    set_precision_mode(PrecisionMode::Fp32);
    set_ln_accel_mode(MetalOpMode::Stock).unwrap();
    set_gelu_accel_mode(MetalOpMode::Stock).unwrap();
    set_emb_bwd_accel_mode(MetalOpMode::Stock).unwrap();
    assert_eq!(wgpu_metal_async_error_count(0), 0);
}

/// Adversarial GPU probe targeting T4 corner cases:
/// 1. Fused AMP QKV+Attn across DH=16/32/64, odd T=1/13/63/65/129, explicit dbq/dbk/dbv parity,
///    near-zero softmax key bias gradient (`|dbk| < 1e-6`), exact 0.0 causality, and frozen subsets.
/// 2. Causal attention Inf/NaN isolation (future Inf must not poison past tokens; valid NaN in a
///    sole active sub-block slot must propagate rather than be swallowed by `fmax(-INFINITY, NaN)`).
/// 3. AMP Linear non-multiple-of-4 even dims (`6x10`, `34x66`, `34x1026` swap_t), Split-K `M=1025/1028/1032/2048`,
///    scalar bias epilogues/grads, and non-contiguous/transposed/sliced inputs.
/// 4. Full `CausalLm` with `linear_bias = false` under `AmpFp16`.
/// 5. LayerNorm tiny/odd/boundary `D` & `M` (`split_m = 1` vs `> 1`), non-contiguous inputs, and
///    GELU tiny/odd counts + extreme values.
#[test]
#[ignore]
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn test_t4_adversarial_edge_cases_on_vega() {
    use bellows_train::config::{ModelConfig, OptimConfig};
    use bellows_train::data::TrainSampler;
    use bellows_train::model::{CausalLm, CausalRuntimeCache};
    use bellows_train::optim::{GlobalClipAdamW, GradScalerConfig};
    use bellows_train::telemetry::make_wgpu_device;
    use burn::tensor::DType;

    let device = make_wgpu_device(0);
    let flex = make_flex_device();
    let mut rng = DetRng::new(0x74AD_0001);

    // 1. Fused AMP QKV + Attn across DH=16/32/64, odd T=1/13/63/65/129, with explicit dbq/dbk/dbv checks!
    for &(b, t, h, dh, with_bias) in &[
        (2usize, 1usize, 2usize, 16usize, true),
        (2, 13, 4, 16, true),
        (2, 63, 2, 32, true),
        (2, 65, 2, 64, true),
        (1, 129, 2, 64, true),
        (2, 13, 2, 64, false),
    ] {
        let d = h * dh;
        let xv = rng.fill_vec(b * t * d, 0.5);
        let wqv = rng.fill_vec(d * d, 0.06);
        let wkv = rng.fill_vec(d * d, 0.06);
        let wvv = rng.fill_vec(d * d, 0.06);
        let bqv = rng.fill_vec(d, 0.05);
        let bkv = rng.fill_vec(d, 0.05);
        let bvv = rng.fill_vec(d, 0.05);
        let dov = rng.fill_vec(b * t * d, 0.2);

        let xr =
            Tensor::<3>::from_data(TensorData::new(xv.clone(), [b, t, d]), &flex).require_grad();
        let wqr =
            Tensor::<2>::from_data(TensorData::new(wqv.clone(), [d, d]), &flex).require_grad();
        let wkr =
            Tensor::<2>::from_data(TensorData::new(wkv.clone(), [d, d]), &flex).require_grad();
        let wvr =
            Tensor::<2>::from_data(TensorData::new(wvv.clone(), [d, d]), &flex).require_grad();
        let bqr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bqv.clone(), [d]), &flex).require_grad()
        });
        let bkr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bkv.clone(), [d]), &flex).require_grad()
        });
        let bvr = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bvv.clone(), [d]), &flex).require_grad()
        });
        let dor = Tensor::<3>::from_data(TensorData::new(dov.clone(), [b, t, d]), &flex);
        let qr = burn::tensor::module::linear(xr.clone(), wqr.clone(), bqr.clone());
        let kr = burn::tensor::module::linear(xr.clone(), wkr.clone(), bkr.clone());
        let vr = burn::tensor::module::linear(xr.clone(), wvr.clone(), bvr.clone());
        let or = stock_causal_attn_ref(qr, kr, vr, h);
        let gsr = (or.clone() * dor).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<3>::from_data(TensorData::new(xv, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let wqe = Tensor::<2>::from_data(TensorData::new(wqv, [d, d]), &device).require_grad();
        let wke = Tensor::<2>::from_data(TensorData::new(wkv, [d, d]), &device).require_grad();
        let wve = Tensor::<2>::from_data(TensorData::new(wvv, [d, d]), &device).require_grad();
        let bqe = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bqv, [d]), &device).require_grad());
        let bke = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bkv, [d]), &device).require_grad());
        let bve = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bvv, [d]), &device).require_grad());
        let biases_e = match (bqe.clone(), bke.clone(), bve.clone()) {
            (Some(q), Some(k), Some(v)) => Some([q, k, v]),
            _ => None,
        };
        let doe = Tensor::<3>::from_data(TensorData::new(dov, [b, t, d]), &device).cast(DType::F16);
        let oe = bellows_amp_qkv_attn_tensor(
            xe.clone(),
            wqe.clone(),
            wke.clone(),
            wve.clone(),
            biases_e,
            h,
        );
        let gse = (oe.clone() * doe).cast(DType::F32).sum().backward();
        device.sync().expect("sync adv amp qkv");

        let stats = linear_accel_stats();
        assert_eq!(stats.amp_qkv_fwd, 1, "({b},{t},{h},{dh}) {stats:?}");
        assert_eq!(stats.amp_qkv_bwd, 1, "({b},{t},{h},{dh}) {stats:?}");
        assert_eq!(stats.t4_op_fallbacks, 0, "({b},{t},{h},{dh}) {stats:?}");

        let (_, o_rel) = rel_l2_diff(&to_vec_f32(&oe.cast(DType::F32)), &to_vec_f32(&or));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (_, dwq_rel) = rel_l2_diff(
            &to_vec_f32(&wqe.grad(&gse).unwrap()),
            &to_vec_f32(&wqr.grad(&gsr).unwrap()),
        );
        let (_, dwk_rel) = rel_l2_diff(
            &to_vec_f32(&wke.grad(&gse).unwrap()),
            &to_vec_f32(&wkr.grad(&gsr).unwrap()),
        );
        let (_, dwv_rel) = rel_l2_diff(
            &to_vec_f32(&wve.grad(&gse).unwrap()),
            &to_vec_f32(&wvr.grad(&gsr).unwrap()),
        );
        assert!(
            o_rel < 5e-3 && dx_rel < 5e-3 && dwq_rel < 5e-3 && dwk_rel < 5e-3 && dwv_rel < 5e-3,
            "adv amp_qkv ({b},{t},{h},{dh}, bias={with_bias}): o={o_rel:.2e} dx={dx_rel:.2e} dwq={dwq_rel:.2e} dwk={dwk_rel:.2e} dwv={dwv_rel:.2e}"
        );
        if with_bias {
            let dbq_e = to_vec_f32(&bqe.unwrap().grad(&gse).unwrap());
            let dbq_r = to_vec_f32(&bqr.unwrap().grad(&gsr).unwrap());
            let dbk_e = to_vec_f32(&bke.unwrap().grad(&gse).unwrap());
            let dbv_e = to_vec_f32(&bve.unwrap().grad(&gse).unwrap());
            let dbv_r = to_vec_f32(&bvr.unwrap().grad(&gsr).unwrap());
            let (dbq_max, dbq_rel) = rel_l2_diff(&dbq_e, &dbq_r);
            let (dbv_max, dbv_rel) = rel_l2_diff(&dbv_e, &dbv_r);
            let dbk_max = dbk_e.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            assert!(
                dbq_rel < 5e-3 || dbq_max < 1e-4,
                "adv amp_qkv ({b},{t},{h},{dh}) dbq mismatch: max={dbq_max:.2e} rel={dbq_rel:.2e}"
            );
            assert!(
                dbv_rel < 5e-3 || dbv_max < 1e-4,
                "adv amp_qkv ({b},{t},{h},{dh}) dbv mismatch: max={dbv_max:.2e} rel={dbv_rel:.2e}"
            );
            assert!(
                dbk_max < 1e-4,
                "adv amp_qkv ({b},{t},{h},{dh}) dbk must cancel near zero, got max={dbk_max:.2e}"
            );
        }
    }
    eprintln!("[t4-adv] 1/5 Fused AMP QKV+Attn DH=16/32/64 odd-T + dbq/dbk/dbv PASSED");

    // 2. Causal attention Inf/NaN isolation & NaN propagation attack!
    {
        let (b, t, h, dh) = (1usize, 8usize, 1usize, 16usize);
        let d = h * dh;
        let qv = rng.fill_vec(b * t * d, 0.5);
        let kv = rng.fill_vec(b * t * d, 0.5);
        let vv = rng.fill_vec(b * t * d, 0.5);

        // 2a. Baseline output without Inf/NaN
        let o_base = to_vec_f32(
            &bellows_causal_attn_tensor(
                Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                h,
            )
            .cast(DType::F32),
        );

        // 2b. Put +INFINITY in future V[5] (same BQ=64 block!) -> past O[0..5] MUST stay finite & identical!
        let mut vv_inf = vv.clone();
        for c in 0..d {
            vv_inf[5 * d + c] = f32::INFINITY;
        }
        let o_vinf = to_vec_f32(
            &bellows_causal_attn_tensor(
                Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(vv_inf, [b, t, d]), &device)
                    .cast(DType::F16),
                h,
            )
            .cast(DType::F32),
        );
        for ti in 0..5 {
            for c in 0..d {
                let got = o_vinf[ti * d + c];
                let exp = o_base[ti * d + c];
                assert!(
                    got.is_finite() && (got - exp).abs() == 0.0,
                    "future V[5]=Inf poisoned past O[{ti}][{c}]: got={got} exp={exp}"
                );
            }
        }

        // 2c. Put NaN in K[4] (sole active element in j0=4..7 sub-block for q_idx=4) -> O[4] MUST be NaN,
        //     while past O[0..4] remain finite and bit-identical!
        let mut kv_nan = kv.clone();
        kv_nan[4 * d] = f32::NAN;
        let o_knan = to_vec_f32(
            &bellows_causal_attn_tensor(
                Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(kv_nan, [b, t, d]), &device)
                    .cast(DType::F16),
                Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device)
                    .cast(DType::F16),
                h,
            )
            .cast(DType::F32),
        );
        assert!(
            o_knan[4 * d].is_nan(),
            "valid K[4]=NaN was silently swallowed: O[4][0]={}",
            o_knan[4 * d]
        );
        for ti in 0..4 {
            assert!(
                o_knan[ti * d].is_finite() && (o_knan[ti * d] - o_base[ti * d]).abs() == 0.0,
                "future K[4]=NaN poisoned past O[{ti}][0]: got={} exp={}",
                o_knan[ti * d],
                o_base[ti * d]
            );
        }

        // 2d. Backward Inf isolation:
        //     - past dO[0]=Inf & Q[0]=Inf must not poison future dK[5]/dV[5] (k=5 only attends to q>=5).
        //     - future K[5]=Inf must not poison past dQ[0..5] (q<5 only attends to k<=q<5).
        let dov = rng.fill_vec(b * t * d, 0.25);
        let qe0 = Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ke0 = Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ve0 = Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let doe0 = Tensor::<3>::from_data(TensorData::new(dov.clone(), [b, t, d]), &device)
            .cast(DType::F16);
        let gs0 = (bellows_causal_attn_tensor(qe0.clone(), ke0.clone(), ve0.clone(), h) * doe0)
            .cast(DType::F32)
            .sum()
            .backward();
        let dq_base = to_vec_f32(&qe0.grad(&gs0).unwrap().cast(DType::F32));
        let dk_base = to_vec_f32(&ke0.grad(&gs0).unwrap().cast(DType::F32));
        let dv_base = to_vec_f32(&ve0.grad(&gs0).unwrap().cast(DType::F32));

        let mut dov_inf = dov.clone();
        let mut qv_inf = qv.clone();
        for c in 0..d {
            dov_inf[c] = f32::INFINITY; // q=0 < k=5
            qv_inf[c] = f32::INFINITY;
        }
        let qe1 = Tensor::<3>::from_data(TensorData::new(qv_inf, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ke1 = Tensor::<3>::from_data(TensorData::new(kv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ve1 = Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let doe1 =
            Tensor::<3>::from_data(TensorData::new(dov_inf, [b, t, d]), &device).cast(DType::F16);
        let gs1 = (bellows_causal_attn_tensor(qe1.clone(), ke1.clone(), ve1.clone(), h) * doe1)
            .cast(DType::F32)
            .sum()
            .backward();
        let dk_inf = to_vec_f32(&ke1.grad(&gs1).unwrap().cast(DType::F32));
        let dv_inf = to_vec_f32(&ve1.grad(&gs1).unwrap().cast(DType::F32));
        for c in 0..d {
            assert!(
                dk_inf[5 * d + c].is_finite()
                    && (dk_inf[5 * d + c] - dk_base[5 * d + c]).abs() == 0.0,
                "past Q[0]/dO[0]=Inf poisoned future dK[5][{c}]: got={} exp={}",
                dk_inf[5 * d + c],
                dk_base[5 * d + c]
            );
            assert!(
                dv_inf[5 * d + c].is_finite()
                    && (dv_inf[5 * d + c] - dv_base[5 * d + c]).abs() == 0.0,
                "past Q[0]/dO[0]=Inf poisoned future dV[5][{c}]: got={} exp={}",
                dv_inf[5 * d + c],
                dv_base[5 * d + c]
            );
        }

        let mut kv_inf = kv.clone();
        for c in 0..d {
            kv_inf[5 * d + c] = f32::INFINITY; // k=5 > q=4
        }
        let qe2 = Tensor::<3>::from_data(TensorData::new(qv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ke2 = Tensor::<3>::from_data(TensorData::new(kv_inf, [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let ve2 = Tensor::<3>::from_data(TensorData::new(vv.clone(), [b, t, d]), &device)
            .cast(DType::F16)
            .require_grad();
        let doe2 =
            Tensor::<3>::from_data(TensorData::new(dov, [b, t, d]), &device).cast(DType::F16);
        let gs2 = (bellows_causal_attn_tensor(qe2.clone(), ke2.clone(), ve2.clone(), h) * doe2)
            .cast(DType::F32)
            .sum()
            .backward();
        let dq_inf = to_vec_f32(&qe2.grad(&gs2).unwrap().cast(DType::F32));
        for ti in 0..5 {
            for c in 0..d {
                assert!(
                    dq_inf[ti * d + c].is_finite()
                        && (dq_inf[ti * d + c] - dq_base[ti * d + c]).abs() == 0.0,
                    "future K[5]=Inf poisoned past dQ[{ti}][{c}]: got={} exp={}",
                    dq_inf[ti * d + c],
                    dq_base[ti * d + c]
                );
            }
        }
    }
    eprintln!("[t4-adv] 2/5 Causal Attention Inf/NaN isolation & propagation PASSED");

    // 3. AMP Linear non-multiple-of-4 even dims (`6->10`, `34->66`, `34->1026` swap_t),
    //    Split-K M=1025/1028/1032, scalar bias paths, and transposed/sliced inputs.
    for &(m, d_in, d_out, x_f16, out_f16, with_bias) in &[
        (17usize, 6usize, 10usize, true, true, true),
        (19, 34, 66, true, false, true),
        (19, 34, 66, true, true, false),
        (33, 34, 1026, true, true, true), // store_t=true + non-mult4 even dims
        (1025, 64, 64, true, false, true), // M >= 1024, odd M -> sk=1
        (1028, 64, 64, true, false, true), // M % 4 == 0, M % 8 != 0 -> sk=4
        (1032, 64, 64, true, false, true), // M % 8 == 0 -> sk=8
    ] {
        let xv = rng.fill_vec(m * d_in, 0.5);
        let wv = rng.fill_vec(d_in * d_out, 0.06);
        let bv = rng.fill_vec(d_out, 0.05);
        let gv = rng.fill_vec(m * d_out, 0.1);

        let xr =
            Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d_in]), &flex).require_grad();
        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [d_in, d_out]), &flex)
            .require_grad();
        let br = with_bias.then(|| {
            Tensor::<1>::from_data(TensorData::new(bv.clone(), [d_out]), &flex).require_grad()
        });
        let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, d_out]), &flex);
        let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), br.clone());
        let gsr = (yr.clone() * gr).sum().backward();

        reset_linear_accel_stats();
        let xe_base = Tensor::<2>::from_data(TensorData::new(xv, [m, d_in]), &device);
        let xe = if x_f16 {
            xe_base.cast(DType::F16).require_grad()
        } else {
            xe_base.require_grad()
        };
        let we = Tensor::<2>::from_data(TensorData::new(wv, [d_in, d_out]), &device).require_grad();
        let be = with_bias
            .then(|| Tensor::<1>::from_data(TensorData::new(bv, [d_out]), &device).require_grad());
        let ge_base = Tensor::<2>::from_data(TensorData::new(gv, [m, d_out]), &device);
        let ge = if out_f16 {
            ge_base.cast(DType::F16)
        } else {
            ge_base
        };
        let ye = bellows_amp_linear_tensor(xe.clone(), we.clone(), be.clone(), out_f16);
        let gse = (ye.clone() * ge).cast(DType::F32).sum().backward();
        device.sync().expect("sync adv amp linear");

        let stats = linear_accel_stats();
        assert_eq!(stats.amp_linear_fwd, 1, "({m},{d_in},{d_out}) {stats:?}");
        assert_eq!(stats.amp_linear_bwd, 1, "({m},{d_in},{d_out}) {stats:?}");
        assert_eq!(stats.t4_op_fallbacks, 0, "({m},{d_in},{d_out}) {stats:?}");

        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye.cast(DType::F32)), &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&gse).unwrap()),
            &to_vec_f32(&wr.grad(&gsr).unwrap()),
        );
        assert!(
            y_rel < 5e-3 && dx_rel < 5e-3 && dw_rel < 5e-3,
            "adv amp_lin ({m}x{d_in}x{d_out}): y={y_rel:.2e} dx={dx_rel:.2e} dw={dw_rel:.2e}"
        );
        if with_bias {
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.unwrap().grad(&gse).unwrap()),
                &to_vec_f32(&br.unwrap().grad(&gsr).unwrap()),
            );
            assert!(
                db_rel < 5e-3,
                "adv amp_lin ({m}x{d_in}x{d_out}) db_rel={db_rel:.2e}"
            );
        }
    }
    eprintln!("[t4-adv] 3/5 AMP Linear scalar/non-mult4/Split-K edge cases PASSED");

    // 4. Full CausalLm with `linear_bias = false` under `AmpFp16` on GPU!
    {
        set_precision_mode(PrecisionMode::AmpFp16);
        set_emb_bwd_accel_mode(MetalOpMode::Metal).unwrap();
        let mut cfg = ModelConfig::baseline();
        cfg.linear_bias = false;
        let optim_cfg = OptimConfig::baseline();
        let mut model = CausalLm::init_seeded(&cfg, &device);
        let cache = CausalRuntimeCache::new(cfg.max_seq_len, &device);
        let mut optim =
            GlobalClipAdamW::new_with_scaler(&optim_cfg, GradScalerConfig::amp_default());
        let mut sampler = TrainSampler::new(77);
        let synth: Vec<u8> = (0..4096).map(|i| ((i * 37 + 13) % 256) as u8).collect();
        reset_linear_accel_stats();
        for _ in 0..3 {
            let batch = sampler.next_batch(&synth, 4, cfg.max_seq_len);
            let (x, y) = batch.to_tensors(&device);
            let loss = model.forward_loss_only(x, y, &cache);
            let grads = optim.scale_loss(loss.clone()).backward();
            let st = optim
                .step_with_loss_consuming(&mut model, loss, grads, &device, true)
                .unwrap();
            assert!(st.loss.is_finite() && !st.skipped_overflow);
        }
        device.sync().expect("sync bias=false amp");
        let stats = linear_accel_stats();
        assert_eq!(
            stats.t4_op_fallbacks, 0,
            "bias=false AMP fallbacks: {stats:?}"
        );
        assert!(stats.amp_qkv_fwd >= 12 && stats.amp_linear_fwd >= 36);
        set_precision_mode(PrecisionMode::Fp32);
        set_emb_bwd_accel_mode(MetalOpMode::Stock).unwrap();
    }
    eprintln!("[t4-adv] 4/5 Full CausalLm linear_bias=false under AmpFp16 PASSED");

    // 5. LayerNorm tiny/odd/boundary D & M + transposed input, and GELU tiny/odd/extreme values.
    for &(m, d, out_f16, with_beta) in &[
        (1usize, 1usize, false, true),
        (1, 3, true, true),
        (3, 5, false, false),
        (5, 63, true, true),
        (127, 65, true, false),
        (129, 65, true, true), // split_m > 1 with odd D
    ] {
        let xv = rng.fill_vec(m * d, 1.2);
        let gv = rng
            .fill_vec(d, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let bv = rng.fill_vec(d, 0.2);
        let dyv = rng.fill_vec(m * d, 0.3);

        let xr = Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, d]), &flex).require_grad();
        let gr = Tensor::<1>::from_data(TensorData::new(gv.clone(), [d]), &flex).require_grad();
        let br = with_beta.then(|| {
            Tensor::<1>::from_data(TensorData::new(bv.clone(), [d]), &flex).require_grad()
        });
        let dyr = Tensor::<2>::from_data(TensorData::new(dyv.clone(), [m, d]), &flex);
        let mean_r = xr.clone().mean_dim(1);
        let centered_r = xr.clone() - mean_r;
        let var_r = centered_r.clone().square().mean_dim(1);
        let mut yr = centered_r / (var_r + 1e-5_f32).sqrt() * gr.clone().unsqueeze_dim::<2>(0);
        if let Some(ref b) = br {
            yr = yr + b.clone().unsqueeze_dim::<2>(0);
        }
        let gsr = (yr.clone() * dyr).sum().backward();

        reset_linear_accel_stats();
        let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, d]), &device).require_grad();
        let ge = Tensor::<1>::from_data(TensorData::new(gv, [d]), &device).require_grad();
        let be = with_beta
            .then(|| Tensor::<1>::from_data(TensorData::new(bv, [d]), &device).require_grad());
        let dye = Tensor::<2>::from_data(TensorData::new(dyv, [m, d]), &device);
        let dye_in = if out_f16 { dye.cast(DType::F16) } else { dye };
        let ye = bellows_layernorm_tensor(xe.clone(), ge.clone(), be.clone(), 1e-5, out_f16);
        let gse = (ye.clone() * dye_in).cast(DType::F32).sum().backward();
        device.sync().expect("sync adv ln");

        let stats = linear_accel_stats();
        assert_eq!(stats.metal_ln_fwd, 1);
        assert_eq!(stats.metal_ln_bwd, 1);
        assert_eq!(stats.t4_op_fallbacks, 0);
        let tol = if out_f16 { 6e-3 } else { 3e-5 };
        let (y_max, y_rel) = rel_l2_diff(&to_vec_f32(&ye.cast(DType::F32)), &to_vec_f32(&yr));
        let (dx_max, dx_rel) = rel_l2_diff(
            &to_vec_f32(&xe.grad(&gse).unwrap()),
            &to_vec_f32(&xr.grad(&gsr).unwrap()),
        );
        let (dg_max, dg_rel) = rel_l2_diff(
            &to_vec_f32(&ge.grad(&gse).unwrap()),
            &to_vec_f32(&gr.grad(&gsr).unwrap()),
        );
        assert!(
            (y_rel < tol || y_max < tol)
                && (dx_rel < tol || dx_max < tol)
                && (dg_rel < tol || dg_max < tol),
            "adv LN ({m}x{d}, f16={out_f16}): y=({y_max:.2e},{y_rel:.2e}) dx=({dx_max:.2e},{dx_rel:.2e}) dg=({dg_max:.2e},{dg_rel:.2e})"
        );
    }

    // GELU tiny odd + extreme values
    for &is_f16 in &[false, true] {
        let vals = vec![-100.0_f32, -15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0, 100.0];
        let dyv = vec![0.5_f32; vals.len()];
        let xr = Tensor::<1>::from_data(TensorData::new(vals.clone(), [vals.len()]), &flex)
            .require_grad();
        let dyr = Tensor::<1>::from_data(TensorData::new(dyv.clone(), [vals.len()]), &flex);
        let yr = gelu(xr.clone());
        let gsr = (yr.clone() * dyr).sum().backward();

        let xe_base = Tensor::<1>::from_data(TensorData::new(vals.clone(), [vals.len()]), &device);
        let xe = if is_f16 {
            xe_base.cast(DType::F16).require_grad()
        } else {
            xe_base.require_grad()
        };
        let dye_base = Tensor::<1>::from_data(TensorData::new(dyv, [vals.len()]), &device);
        let dye = if is_f16 {
            dye_base.cast(DType::F16)
        } else {
            dye_base
        };
        let ye = bellows_gelu_tensor(xe.clone());
        let gse = (ye.clone() * dye).cast(DType::F32).sum().backward();
        device.sync().expect("sync adv gelu");
        let y_e = to_vec_f32(&ye.cast(DType::F32));
        let dx_e = to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32));
        assert!(
            y_e.iter().all(|v| v.is_finite()),
            "GELU extreme y non-finite: {y_e:?}"
        );
        assert!(
            dx_e.iter().all(|v| v.is_finite()),
            "GELU extreme dx non-finite: {dx_e:?}"
        );
        let tol = if is_f16 { 5e-3 } else { 2e-5 };
        let (_, y_rel) = rel_l2_diff(&y_e, &to_vec_f32(&yr));
        let (_, dx_rel) = rel_l2_diff(&dx_e, &to_vec_f32(&xr.grad(&gsr).unwrap()));
        assert!(
            y_rel < tol && dx_rel < tol,
            "adv GELU f16={is_f16}: y={y_rel} dx={dx_rel}"
        );
    }
    // 5b. Non-contiguous / transposed inputs to LayerNorm, GELU, and AMP Linear on GPU.
    {
        let (m, d_in, d_out) = (16usize, 32usize, 64usize);
        let xv_t = rng.fill_vec(d_in * m, 0.7); // [d_in, m] -> transpose to [m, d_in]
        let gv = vec![1.0_f32; d_in];
        let wv = rng.fill_vec(d_in * d_out, 0.08);
        let dyv = rng.fill_vec(m * d_out, 0.2);

        let xr = Tensor::<2>::from_data(TensorData::new(xv_t.clone(), [d_in, m]), &flex)
            .swap_dims(0, 1)
            .require_grad();
        let gr = Tensor::<1>::from_data(TensorData::new(gv.clone(), [d_in]), &flex).require_grad();
        let wr = Tensor::<2>::from_data(TensorData::new(wv.clone(), [d_in, d_out]), &flex)
            .require_grad();
        let dyr = Tensor::<2>::from_data(TensorData::new(dyv.clone(), [m, d_out]), &flex);
        let mean_r = xr.clone().mean_dim(1);
        let centered_r = xr.clone() - mean_r;
        let var_r = centered_r.clone().square().mean_dim(1);
        let ln_r = centered_r / (var_r + 1e-5_f32).sqrt() * gr.clone().unsqueeze_dim::<2>(0);
        let y_r = gelu(burn::tensor::module::linear(ln_r, wr.clone(), None));
        let gsr = (y_r.clone() * dyr).sum().backward();

        let xe = Tensor::<2>::from_data(TensorData::new(xv_t, [d_in, m]), &device)
            .swap_dims(0, 1)
            .require_grad();
        let ge = Tensor::<1>::from_data(TensorData::new(gv, [d_in]), &device).require_grad();
        let we = Tensor::<2>::from_data(TensorData::new(wv, [d_in, d_out]), &device).require_grad();
        let dye =
            Tensor::<2>::from_data(TensorData::new(dyv, [m, d_out]), &device).cast(DType::F16);
        let ln_e = bellows_layernorm_tensor(xe.clone(), ge.clone(), None, 1e-5, true);
        let y_e = bellows_gelu_tensor(bellows_amp_linear_tensor(ln_e, we.clone(), None, true));
        let gse = (y_e.clone() * dye).cast(DType::F32).sum().backward();
        device.sync().expect("sync non-contiguous t4 chain");
        let (_, y_rel) = rel_l2_diff(&to_vec_f32(&y_e.cast(DType::F32)), &to_vec_f32(&y_r));
        let (_, dw_rel) = rel_l2_diff(
            &to_vec_f32(&we.grad(&gse).unwrap()),
            &to_vec_f32(&wr.grad(&gsr).unwrap()),
        );
        assert!(
            y_rel < 5e-3 && dw_rel < 5e-3,
            "non-contiguous T4 chain mismatch: y={y_rel:.2e} dw={dw_rel:.2e}"
        );
    }

    // 5c. Raw LayerNorm backward with frozen gamma (`buf_dg = None`) and trainable beta (`buf_db = Some`)
    //     at both `split_m = 1` (`M = 16`) and `split_m > 1` (`M = 256`), verifying zero read/write aliasing.
    {
        use bellows_metal::MetalExternalContext;
        use cubecl_wgpu::wgpu;
        use std::ffi::c_void;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster_block_on(instance.enumerate_adapters(wgpu::Backends::METAL));
        let adapter = adapters
            .into_iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .expect("discrete Vega II adapter");
        let (wdev, wqueue) =
            pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("request wgpu device");
        let mut ctx = unsafe {
            let raw_dev = {
                let h = wdev.as_hal::<wgpu_hal::api::Metal>().unwrap();
                (&**h.raw_device()) as *const _ as *mut c_void
            };
            let raw_q = {
                let h = wqueue.as_hal::<wgpu_hal::api::Metal>().unwrap();
                h.as_raw() as *const _ as *mut c_void
            };
            MetalExternalContext::from_raw_device_and_queue(raw_dev, raw_q).expect("external ctx")
        };

        let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &f in v {
                out.extend_from_slice(&f.to_ne_bytes());
            }
            out
        };
        let make_buf = |size: u64, usage: wgpu::BufferUsages| {
            wdev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };

        for &m in &[16usize, 256usize] {
            let d = 64usize;
            let xv = rng.fill_vec(m * d, 0.8);
            let dyv = rng.fill_vec(m * d, 0.3);
            let gv = vec![1.0_f32; d];
            let mv = vec![0.0_f32; m];
            let rv = vec![1.0_f32; m];
            let mut exp_db = vec![0.0_f32; d];
            for r in 0..m {
                for c in 0..d {
                    exp_db[c] += dyv[r * d + c];
                }
            }

            let bx = make_buf(
                (m * d * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let bdy = make_buf(
                (m * d * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let bg = make_buf(
                (d * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let bm = make_buf(
                (m * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let br = make_buf(
                (m * 4) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let bdb = make_buf(
                (d * 4) as u64,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            let bstg = make_buf(
                (d * 4) as u64,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            );

            wqueue.write_buffer(&bx, 0, &f32_to_bytes(&xv));
            wqueue.write_buffer(&bdy, 0, &f32_to_bytes(&dyv));
            wqueue.write_buffer(&bg, 0, &f32_to_bytes(&gv));
            wqueue.write_buffer(&bm, 0, &f32_to_bytes(&mv));
            wqueue.write_buffer(&br, 0, &f32_to_bytes(&rv));
            let mut init_enc =
                wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            init_enc.clear_buffer(&bdb, 0, None);
            wqueue.submit([init_enc.finish()]);

            let (px, pdy, pg, pm, pr, pdb) = unsafe {
                (
                    bx.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                    bdy.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                    bg.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                    bm.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                    br.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                    bdb.as_hal::<wgpu_hal::api::Metal>().unwrap().raw_handle() as *const _
                        as *mut c_void,
                )
            };
            unsafe {
                ctx.exec_layernorm_bwd_raw(
                    m,
                    d,
                    1e-5,
                    false,
                    px,
                    0,
                    pdy,
                    0,
                    pg,
                    0,
                    pm,
                    0,
                    pr,
                    0,
                    None,
                    None,
                    Some((pdb, 0)),
                    true,
                    None,
                )
            }
            .expect("raw ln bwd frozen gamma");

            let mut enc = wdev.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(&bdb, 0, &bstg, 0, (d * 4) as u64);
            wqueue.submit([enc.finish()]);
            let slice = bstg.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = wdev.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().expect("map db staging");
            let mapped = slice.get_mapped_range().unwrap();
            let got: Vec<f32> = mapped
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_ne_bytes(c))
                .collect();
            drop(mapped);
            bstg.unmap();
            let (_, db_rel) = rel_l2_diff(&got, &exp_db);
            assert!(
                db_rel < 1e-5,
                "raw ln bwd frozen-gamma M={m} dbeta mismatch: rel={db_rel:.2e}"
            );
        }
    }

    eprintln!(
        "[t4-adv] 5/5 LayerNorm & GELU tiny/odd/extreme/non-contig/frozen-gamma edge cases PASSED"
    );
    assert_eq!(wgpu_metal_async_error_count(0), 0);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with -- --ignored --test-threads=1"]
fn gpu_t6_optim_grad_accum_and_mps_tiling_on_vega() {
    use bellows_metal::MetalExternalContext;
    use bellows_train::config::{ModelConfig, OptimConfig};
    use bellows_train::data::TrainSampler;
    use bellows_train::metal_linear::set_optim_accel_mode;
    use bellows_train::model::{CausalLm, CausalRuntimeCache};
    use bellows_train::optim::{
        ExtractedGrad, GlobalClipAdamW, GradAccumulator, GradScalerConfig, extract_grads_consuming,
    };
    use bellows_train::telemetry::{make_wgpu_device, probe_device};
    use burn::tensor::DType;
    use cubecl_wgpu::wgpu;
    use std::ffi::c_void;

    let device = make_wgpu_device(0);
    let probe = probe_device(&device, "wgpu", Some(0));
    assert_eq!(
        probe.registry_entry_id_hex.as_deref(),
        Some("0x0000000100000c47")
    );
    let flex = make_flex_device();

    // 1. Audit all 4 T6 wave64 PSOs (th_width == 64, th_max >= 512).
    {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster_block_on(instance.enumerate_adapters(wgpu::Backends::METAL));
        let adapter = adapters
            .into_iter()
            .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
            .expect("discrete Vega II adapter");
        let (wdev, wqueue) =
            pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("request wgpu device");
        let ctx = unsafe {
            let raw_dev = {
                let h = wdev.as_hal::<wgpu_hal::api::Metal>().unwrap();
                (&**h.raw_device()) as *const _ as *mut c_void
            };
            let raw_q = {
                let h = wqueue.as_hal::<wgpu_hal::api::Metal>().unwrap();
                h.as_raw() as *const _ as *mut c_void
            };
            MetalExternalContext::from_raw_device_and_queue(raw_dev, raw_q).expect("external ctx")
        };
        for name in [
            "t6_sq_norm_partial_f32_w64",
            "t6_sq_norm_finalize_f32_w64",
            "t6_adamw_step_f32_w64",
            "t6_grad_accum_add_f32_w64",
        ] {
            let (th_max, th_width) = ctx
                .audit_pipeline(name)
                .unwrap_or_else(|e| panic!("failed to audit {name}: {e}"));
            eprintln!("[t6-pso] {name}: th_max={th_max} th_width={th_width}");
            assert_eq!(th_width, 64, "{name} expected wave64");
            assert!(th_max >= 512, "{name} unexpected low th_max={th_max}");
        }
    }

    // 2. Multi-step AdamW + global sq-norm parity (Metal vs Stock Burn on Vega II),
    //    including non-multiple-of-4 tensor lengths, GradScaler inv_scale, clipping,
    //    2D decay vs 1D no-decay, and true in-place zero-copy buffer updates.
    set_precision_mode(PrecisionMode::Fp32);
    set_linear_accel_mode(LinearAccelMode::Stock).unwrap();
    set_attn_accel_mode(MetalOpMode::Stock).unwrap();
    set_bias_grad_accel_mode(MetalOpMode::Stock).unwrap();
    set_emb_bwd_accel_mode(MetalOpMode::Stock).unwrap();

    let model_cfg = ModelConfig {
        vocab_size: 257, // non-multiple-of-4
        max_seq_len: 16,
        n_layers: 2,
        d_model: 66, // non-multiple-of-4
        n_heads: 2,
        d_ff: 134, // non-multiple-of-4
        ln_eps: 1e-5,
        init_seed: 42,
        init_std: 0.02,
        linear_bias: true,
    };
    let optim_cfg = OptimConfig {
        lr: 1e-3,
        grad_clip_norm: 0.05, // triggers clipping
        ..OptimConfig::baseline()
    };
    let scaler_cfg = GradScalerConfig::fixed(1024.0).unwrap();
    let synth: Vec<u8> = (0..4096).map(|i| ((i * 47 + 13) % 256) as u8).collect();
    let cache = CausalRuntimeCache::new(model_cfg.max_seq_len, &device);

    let mut model_stock = CausalLm::init_seeded(&model_cfg, &device);
    let mut model_metal = CausalLm::init_seeded(&model_cfg, &device);
    let mut optim_stock = GlobalClipAdamW::new_with_scaler(&optim_cfg, scaler_cfg.clone());
    let mut optim_metal = GlobalClipAdamW::new_with_scaler(&optim_cfg, scaler_cfg);
    let mut sampler_stock = TrainSampler::new(77);
    let mut sampler_metal = TrainSampler::new(77);

    // Run 5 steps with Stock optimizer on Vega II.
    set_optim_accel_mode(MetalOpMode::Stock).unwrap();
    let mut stock_stats = Vec::new();
    for _ in 0..5usize {
        let batch = sampler_stock.next_batch(&synth, 4, model_cfg.max_seq_len);
        let (x, y) = batch.to_tensors(&device);
        let loss = model_stock.forward_loss_only(x, y, &cache);
        let grads = optim_stock.scale_loss(loss.clone()).backward();
        let st = optim_stock
            .step_with_loss_consuming(&mut model_stock, loss, grads, &device, true)
            .unwrap();
        stock_stats.push(st);
    }
    device.sync().expect("sync after stock 5 steps");

    // Run 5 identical steps with Metal optimizer on Vega II.
    set_optim_accel_mode(MetalOpMode::Metal).unwrap();
    reset_linear_accel_stats();
    let mut metal_stats = Vec::new();
    for _ in 0..5usize {
        let batch = sampler_metal.next_batch(&synth, 4, model_cfg.max_seq_len);
        let (x, y) = batch.to_tensors(&device);
        let loss = model_metal.forward_loss_only(x, y, &cache);
        let grads = optim_metal.scale_loss(loss.clone()).backward();
        let st = optim_metal
            .step_with_loss_consuming(&mut model_metal, loss, grads, &device, true)
            .unwrap();
        metal_stats.push(st);
    }
    device.sync().expect("sync after metal 5 steps");

    let stats = linear_accel_stats();
    eprintln!(
        "[t6-optim] 5-step stats: gn={} adamw={} inpl={} oop={} fb={}",
        stats.metal_global_norm,
        stats.metal_adamw,
        stats.metal_adamw_inplace_tensors,
        stats.metal_adamw_outofplace_tensors,
        stats.t6_optim_fallbacks
    );
    assert_eq!(stats.metal_global_norm, 5);
    assert_eq!(stats.metal_adamw, 5);
    assert_eq!(stats.t6_optim_fallbacks, 0);
    assert!(
        stats.metal_adamw_inplace_tensors > 0,
        "expected true in-place updates when model is uniquely owned: {stats:?}"
    );
    assert_eq!(
        stats.metal_adamw_outofplace_tensors, 0,
        "unexpected out-of-place fallback for uniquely owned model: {stats:?}"
    );

    for (i, (ms, ss)) in metal_stats.iter().zip(stock_stats.iter()).enumerate() {
        assert!(
            (ms.loss - ss.loss).abs() < 2e-5,
            "step {i} loss mismatch: metal={} stock={}",
            ms.loss,
            ss.loss
        );
        assert!(
            (ms.pre_clip_grad_norm - ss.pre_clip_grad_norm).abs() < 2e-4,
            "step {i} grad_norm mismatch: metal={} stock={}",
            ms.pre_clip_grad_norm,
            ss.pre_clip_grad_norm
        );
        assert!(
            (ms.clip_scale - ss.clip_scale).abs() < 2e-5,
            "step {i} clip_scale mismatch: metal={} stock={}",
            ms.clip_scale,
            ss.clip_scale
        );
    }

    let w_stock = model_stock.export_host_weights();
    let w_metal = model_metal.export_host_weights();
    let mut max_w_diff = 0.0_f32;
    for (name, ws) in &w_stock {
        let wm = &w_metal[name];
        for (&a, &b) in wm.data.iter().zip(ws.data.iter()) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }
    eprintln!("[t6-optim] 5-step Metal vs Stock max_w_diff={max_w_diff:.3e}");
    assert!(
        max_w_diff < 1e-5,
        "5-step Metal vs Stock weight diff too large: {max_w_diff:.3e}"
    );

    // 3. Alias safety: clone model_metal (refcount >= 2 -> can_mut() == false) and verify
    //    the cloned snapshot is BIT-EXACT unmodified while model_metal updates accurately.
    {
        let snapshot_model = model_metal.clone();
        let snapshot_before = snapshot_model.export_host_weights();
        reset_linear_accel_stats();

        let batch_s = sampler_stock.next_batch(&synth, 4, model_cfg.max_seq_len);
        let batch_m = sampler_metal.next_batch(&synth, 4, model_cfg.max_seq_len);
        assert_eq!(batch_s.offsets, batch_m.offsets);

        set_optim_accel_mode(MetalOpMode::Stock).unwrap();
        let (xs, ys) = batch_s.to_tensors(&device);
        let ls = model_stock.forward_loss_only(xs, ys, &cache);
        let gs = optim_stock.scale_loss(ls.clone()).backward();
        optim_stock
            .step_with_loss_consuming(&mut model_stock, ls, gs, &device, true)
            .unwrap();

        set_optim_accel_mode(MetalOpMode::Metal).unwrap();
        let (xm, ym) = batch_m.to_tensors(&device);
        let lm = model_metal.forward_loss_only(xm, ym, &cache);
        let gm = optim_metal.scale_loss(lm.clone()).backward();
        optim_metal
            .step_with_loss_consuming(&mut model_metal, lm, gm, &device, true)
            .unwrap();
        device.sync().expect("sync after aliased step");

        let st_alias = linear_accel_stats();
        assert_eq!(st_alias.metal_adamw, 1);
        assert!(
            st_alias.metal_adamw_outofplace_tensors > 0,
            "aliased model must use out-of-place buffers: {st_alias:?}"
        );
        let snapshot_after = snapshot_model.export_host_weights();
        for (name, before) in &snapshot_before {
            let after = &snapshot_after[name];
            assert_eq!(before.shape, after.shape);
            for (idx, (&b, &a)) in before.data.iter().zip(after.data.iter()).enumerate() {
                assert_eq!(
                    b.to_bits(),
                    a.to_bits(),
                    "aliased snapshot corrupted at {name}[{idx}]: before={b} after={a}"
                );
            }
        }
        let ws6 = model_stock.export_host_weights();
        let wm6 = model_metal.export_host_weights();
        let mut max_alias_diff = 0.0_f32;
        for (name, ws) in &ws6 {
            for (&a, &b) in wm6[name].data.iter().zip(ws.data.iter()) {
                max_alias_diff = max_alias_diff.max((a - b).abs());
            }
        }
        assert!(
            max_alias_diff < 1e-5,
            "aliased step Metal vs Stock diff={max_alias_diff:.3e}"
        );
        drop(snapshot_model);
    }

    // 4. Overflow skip test: inject Inf into a gradient tensor under Metal global sq-norm
    //    with dynamic GradScaler -> must skip step, halve loss scale, and keep weights bit-exact!
    {
        set_optim_accel_mode(MetalOpMode::Metal).unwrap();
        let mut m_ovf = CausalLm::init_seeded(&model_cfg, &device);
        let mut opt_ovf =
            GlobalClipAdamW::new_with_scaler(&optim_cfg, GradScalerConfig::amp_default());
        let w_before = m_ovf.export_host_weights();
        let batch = sampler_metal.next_batch(&synth, 2, model_cfg.max_seq_len);
        let (x, y) = batch.to_tensors(&device);
        let loss = m_ovf.forward_loss_only(x, y, &cache);
        let grads = opt_ovf.scale_loss(loss.clone()).backward();
        let mut extracted = extract_grads_consuming(&m_ovf, grads);
        // Poison first gradient tensor with +inf.
        if let ExtractedGrad::D1(ref mut t) = extracted[0].1 {
            let n = t.dims()[0];
            *t = Tensor::<1>::from_data(
                TensorData::new(vec![f32::INFINITY; n], [n]),
                &device.clone().without_autodiff(),
            );
        } else if let ExtractedGrad::D2(ref mut t) = extracted[0].1 {
            let [r, c] = t.dims();
            *t = Tensor::<2>::from_data(
                TensorData::new(vec![f32::INFINITY; r * c], [r, c]),
                &device.clone().without_autodiff(),
            );
        }
        let st_ovf = opt_ovf
            .step_with_extracted_grads(&mut m_ovf, loss, extracted, Some(&device), true, None)
            .unwrap();
        device.sync().expect("sync after overflow skip");
        assert!(
            st_ovf.skipped_overflow,
            "expected overflow skip on +inf grad"
        );
        assert_eq!(opt_ovf.scaler_state.overflow_steps, 1);
        assert_eq!(opt_ovf.current_loss_scale(), 512.0);
        let w_after = m_ovf.export_host_weights();
        for (name, wb) in &w_before {
            for (&b, &a) in wb.data.iter().zip(w_after[name].data.iter()) {
                assert_eq!(b.to_bits(), a.to_bits(), "overflow mutated weight {name}");
            }
        }
    }

    // 5. Gradient accumulation parity on Vega II (`B=2 x 3` with Metal grad_accum vs `B=6`).
    {
        set_optim_accel_mode(MetalOpMode::Metal).unwrap();
        let mut m_big = CausalLm::init_seeded(&model_cfg, &device);
        let mut m_acc = CausalLm::init_seeded(&model_cfg, &device);
        let mut o_big = GlobalClipAdamW::new(&optim_cfg);
        let mut o_acc = GlobalClipAdamW::new(&optim_cfg);
        let mut s_big = TrainSampler::new(303);
        let mut s_acc = TrainSampler::new(303);

        let b_big = s_big.next_batch(&synth, 6, model_cfg.max_seq_len);
        let (xb, yb) = b_big.to_tensors(&device);
        let lb = m_big.forward_loss_only(xb, yb, &cache);
        let gb = lb.clone().backward();
        o_big
            .step_with_loss_consuming(&mut m_big, lb, gb, &device, true)
            .unwrap();

        reset_linear_accel_stats();
        let mut acc = GradAccumulator::new();
        let mut loss_sum: Option<Tensor<1>> = None;
        for _ in 0..3usize {
            let bm = s_acc.next_batch(&synth, 2, model_cfg.max_seq_len);
            let (xm, ym) = bm.to_tensors(&device);
            let lm = m_acc.forward_loss_only(xm, ym, &cache);
            let gm = o_acc.scale_loss_for_accum(lm.clone(), 3).backward();
            acc.accumulate_consuming(&m_acc, gm);
            loss_sum = Some(match loss_sum.take() {
                Some(s) => s + lm,
                None => lm,
            });
        }
        let mean_l = loss_sum.unwrap().mul_scalar(1.0_f32 / 3.0_f32);
        o_acc
            .step_with_extracted_grads(
                &mut m_acc,
                mean_l,
                acc.into_grads(),
                Some(&device),
                true,
                None,
            )
            .unwrap();
        device.sync().expect("sync after Metal grad accum");

        let ga_stats = linear_accel_stats();
        assert_eq!(ga_stats.metal_grad_accum, 2);
        assert_eq!(ga_stats.t6_optim_fallbacks, 0);
        let wb = m_big.export_host_weights();
        let wa = m_acc.export_host_weights();
        let mut max_ga_diff = 0.0_f32;
        for (name, w1) in &wb {
            for (&a, &b) in wa[name].data.iter().zip(w1.data.iter()) {
                max_ga_diff = max_ga_diff.max((a - b).abs());
            }
        }
        eprintln!("[t6-accum] GPU B=2x3 vs B=6 max_w_diff={max_ga_diff:.3e}");
        assert!(max_ga_diff < 2e-5, "GPU grad accum diff={max_ga_diff:.3e}");
    }

    // 5b. Multi-microbatch GradScaler overflow injection (mb=0 +inf with finite mb=1..2,
    //     and mb=0 +inf with mb=1 -inf -> NaN in t6_grad_accum_add_f32_w64): must propagate
    //     through grad_accum and global sq-norm, skip update, halve scale, and keep weights bit-exact.
    for poison_mb1_neg_inf in [false, true] {
        set_optim_accel_mode(MetalOpMode::Metal).unwrap();
        let mut m_mo = CausalLm::init_seeded(&model_cfg, &device);
        let mut opt_mo =
            GlobalClipAdamW::new_with_scaler(&optim_cfg, GradScalerConfig::amp_default());
        let w_before = m_mo.export_host_weights();

        let mut acc = GradAccumulator::new();
        let mut loss_sum: Option<Tensor<1>> = None;
        for mb in 0..3usize {
            let bm = sampler_metal.next_batch(&synth, 2, model_cfg.max_seq_len);
            let (xm, ym) = bm.to_tensors(&device);
            let lm = m_mo.forward_loss_only(xm, ym, &cache);
            let l_inner = lm.clone().inner();
            let gm = opt_mo.scale_loss_for_accum(lm, 3).backward();
            let mut ex = extract_grads_consuming(&m_mo, gm);
            if mb == 0 || (mb == 1 && poison_mb1_neg_inf) {
                let val = if mb == 0 {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                };
                match &mut ex[0].1 {
                    ExtractedGrad::D1(t) => {
                        let n = t.dims()[0];
                        *t = Tensor::<1>::from_data(
                            TensorData::new(vec![val; n], [n]),
                            &device.clone().without_autodiff(),
                        );
                    }
                    ExtractedGrad::D2(t) => {
                        let [r, c] = t.dims();
                        *t = Tensor::<2>::from_data(
                            TensorData::new(vec![val; r * c], [r, c]),
                            &device.clone().without_autodiff(),
                        );
                    }
                }
            }
            // Merge poisoned/normal microbatch through Metal GradAccumulator.
            acc.accumulate_extracted(ex);
            loss_sum = Some(match loss_sum.take() {
                Some(s) => s + l_inner,
                None => l_inner,
            });
            if mb + 1 < 3 {
                device.sync().expect("sync between overflow microbatches");
            }
        }
        let mean_l = loss_sum.unwrap().mul_scalar(1.0_f32 / 3.0_f32);
        let st_mo = opt_mo
            .step_with_extracted_grads(
                &mut m_mo,
                mean_l,
                acc.into_grads(),
                Some(&device),
                true,
                None,
            )
            .unwrap();
        device.sync().expect("sync after multi-mb overflow skip");
        assert!(
            st_mo.skipped_overflow,
            "expected multi-microbatch overflow skip (neg_inf={poison_mb1_neg_inf})"
        );
        assert_eq!(opt_mo.scaler_state.overflow_steps, 1);
        assert_eq!(opt_mo.current_loss_scale(), 512.0);
        let w_after = m_mo.export_host_weights();
        for (name, wb) in &w_before {
            for (&b, &a) in wb.data.iter().zip(w_after[name].data.iter()) {
                assert_eq!(
                    b.to_bits(),
                    a.to_bits(),
                    "multi-mb overflow mutated weight {name} (neg_inf={poison_mb1_neg_inf})"
                );
            }
        }
    }

    // 5c. Sub-4-element (count = 1, 3) and non-16B-aligned offset (offset = 4B via slice)
    //     paths in t6_sq_norm_partial_f32_w64, t6_adamw_step_f32_w64, t6_grad_accum_add_f32_w64.
    {
        use bellows_train::metal_linear::BellowsOptimBackend;
        use burn::backend::Dispatch;

        set_optim_accel_mode(MetalOpMode::Metal).unwrap();
        let inner_dev = device.clone().without_autodiff();
        let inner_flex = flex.clone().without_autodiff();

        let mk_pair = |data: &[f32], slice_start: usize, len: usize| {
            #[allow(clippy::single_range_in_vec_init)]
            let range = [slice_start..(slice_start + len)];
            let td_g =
                Tensor::<1>::from_data(TensorData::new(data.to_vec(), [data.len()]), &inner_dev)
                    .slice(range.clone());
            let td_f =
                Tensor::<1>::from_data(TensorData::new(data.to_vec(), [data.len()]), &inner_flex)
                    .slice(range);
            (td_g, td_f)
        };
        let (w1_g, w1_f) = mk_pair(&[0.5, -0.25, 0.75, 0.125, -0.6], 1, 1); // count=1, sliced
        let (g1_g, g1_f) = mk_pair(&[0.1, 0.2, -0.3, 0.4, 0.5], 1, 1);
        let (w3_g, w3_f) = mk_pair(&[1.0, -0.5, 0.25, -0.75, 0.5], 1, 3); // count=3, sliced
        let (g3_g, g3_f) = mk_pair(&[0.2, -0.4, 0.6, -0.8, 0.1], 1, 3);
        let (g3b_g, g3b_f) = mk_pair(&[0.05, 0.15, -0.25, 0.35, -0.45], 1, 3);

        // Grad accum on count=1 and count=3
        reset_linear_accel_stats();
        let ga_g = Dispatch::bellows_grad_accum_multi(
            vec![g1_g.clone().into_dispatch(), g3_g.clone().into_dispatch()],
            vec![g1_g.clone().into_dispatch(), g3b_g.clone().into_dispatch()],
        );
        let ga_f = Dispatch::bellows_grad_accum_multi(
            vec![g1_f.clone().into_dispatch(), g3_f.clone().into_dispatch()],
            vec![g1_f.clone().into_dispatch(), g3b_f.clone().into_dispatch()],
        );
        // Global sq-norm on count=1 and count=3
        let sn_g = Tensor::<1>::from_dispatch(Dispatch::bellows_global_sq_norm(
            vec![g1_g.clone().into_dispatch(), g3_g.clone().into_dispatch()],
            0.5_f32,
        ));
        let sn_f = Tensor::<1>::from_dispatch(Dispatch::bellows_global_sq_norm(
            vec![g1_f.clone().into_dispatch(), g3_f.clone().into_dispatch()],
            0.5_f32,
        ));
        // AdamW on count=1 and count=3 (first_step=true, then step 2 in-place)
        let inv_bc1 = 1.0_f32 / (1.0 - 0.9);
        let inv_bc2 = 1.0_f32 / (1.0 - 0.99);
        let aw1_g = Dispatch::bellows_adamw_multi(
            vec![w1_g.into_dispatch(), w3_g.into_dispatch()],
            vec![g1_g.into_dispatch(), g3_g.into_dispatch()],
            Vec::new(),
            Vec::new(),
            vec![1.0, 0.999],
            true,
            1e-3,
            0.9,
            0.99,
            inv_bc1,
            inv_bc2,
            1e-8,
            0.5,
        );
        let aw1_f = Dispatch::bellows_adamw_multi(
            vec![w1_f.into_dispatch(), w3_f.into_dispatch()],
            vec![g1_f.into_dispatch(), g3_f.into_dispatch()],
            Vec::new(),
            Vec::new(),
            vec![1.0, 0.999],
            true,
            1e-3,
            0.9,
            0.99,
            inv_bc1,
            inv_bc2,
            1e-8,
            0.5,
        );
        inner_dev.sync().expect("sync after sub-4 T6 edge test");

        let st_sub = linear_accel_stats();
        assert_eq!(st_sub.metal_grad_accum, 1);
        assert_eq!(st_sub.metal_global_norm, 1);
        assert_eq!(st_sub.metal_adamw, 1);
        assert_eq!(st_sub.t6_optim_fallbacks, 0);

        for (ag, af) in ga_g.into_iter().zip(ga_f) {
            let vg = to_vec_f32(&Tensor::<1>::from_dispatch(ag));
            let vf = to_vec_f32(&Tensor::<1>::from_dispatch(af));
            assert_eq!(vg.len(), vf.len());
            for (a, b) in vg.iter().zip(vf.iter()) {
                assert!((a - b).abs() < 1e-6, "sub-4 grad_accum diff: {a} vs {b}");
            }
        }
        let sng = to_vec_f32(&sn_g)[0];
        let snf = to_vec_f32(&sn_f)[0];
        assert!(
            (sng - snf).abs() < 1e-6,
            "sub-4 sq_norm diff: {sng} vs {snf}"
        );
        for (ag, af) in aw1_g.into_iter().zip(aw1_f) {
            let vg = to_vec_f32(&Tensor::<1>::from_dispatch(ag));
            let vf = to_vec_f32(&Tensor::<1>::from_dispatch(af));
            assert_eq!(vg.len(), vf.len());
            for (a, b) in vg.iter().zip(vf.iter()) {
                assert!((a - b).abs() < 1e-6, "sub-4 adamw diff: {a} vs {b}");
            }
        }
    }

    // 6. T6 MPS > 3072 disjoint tiling (N=4096, rM=4096, 4096x4096 2D dW, uneven remainder N=3074)
    //    AND extended Batched Split-K (768x768 sk=8 at M=4096, 1024x1024 sk=4 at M=2048) vs CPU FP32!
    {
        set_optim_accel_mode(MetalOpMode::Stock).unwrap();
        set_precision_mode(PrecisionMode::AmpFp16);
        let mut rng = DetRng::new(0x7600_4096);

        // 6a: fc1 shape [64, 1024] @ [1024, 4096] (out_f16=true, store_w_transposed=true -> tileN=2048 fwd, tileM=2048 dW)
        // 6b: fc2 shape [64, 4096] @ [4096, 1024] (out_f16=false, store_w_transposed=false -> tileN=2048 dX, tileM=2048 dW)
        // 6c: uneven remainder [64, 512] @ [512, 3074] (tile0=2048 + tile1=1026 in fwd & dW!)
        // 6d: 2D >3072x>3072 [64, 3074] @ [3074, 3074] (tiles BOTH rM and rN in dW!)
        // 6e: attn proj [4096, 768] @ [768, 768] (extended Split-K sk=8 on dW)
        // 6f: attn proj [2048, 1024] @ [1024, 1024] (extended Split-K sk=4 on dW)
        for &(m, k, n, out_f16) in &[
            (64usize, 1024usize, 4096usize, true),
            (64usize, 4096usize, 1024usize, false),
            (64usize, 512usize, 3074usize, false),
            (64usize, 3074usize, 3074usize, false),
            (4096usize, 768usize, 768usize, false),
            (2048usize, 1024usize, 1024usize, false),
        ] {
            let xv = rng.fill_vec(m * k, 0.3);
            let wv = rng.fill_vec(k * n, 0.04);
            let bv = rng.fill_vec(n, 0.02);
            let gv = rng.fill_vec(m * n, 0.1);

            let xr =
                Tensor::<2>::from_data(TensorData::new(xv.clone(), [m, k]), &flex).require_grad();
            let wr =
                Tensor::<2>::from_data(TensorData::new(wv.clone(), [k, n]), &flex).require_grad();
            let br = Tensor::<1>::from_data(TensorData::new(bv.clone(), [n]), &flex).require_grad();
            let gr = Tensor::<2>::from_data(TensorData::new(gv.clone(), [m, n]), &flex);
            let yr = burn::tensor::module::linear(xr.clone(), wr.clone(), Some(br.clone()));
            let gsr = (yr.clone() * gr).sum().backward();

            reset_linear_accel_stats();
            let xe = Tensor::<2>::from_data(TensorData::new(xv, [m, k]), &device)
                .cast(DType::F16)
                .require_grad();
            let we = Tensor::<2>::from_data(TensorData::new(wv, [k, n]), &device).require_grad();
            let be = Tensor::<1>::from_data(TensorData::new(bv, [n]), &device).require_grad();
            let ge_f32 = Tensor::<2>::from_data(TensorData::new(gv, [m, n]), &device);
            let ge = if out_f16 {
                ge_f32.cast(DType::F16)
            } else {
                ge_f32
            };
            let ye = bellows_amp_linear_tensor(xe.clone(), we.clone(), Some(be.clone()), out_f16);
            let gse = (ye.clone() * ge).sum().backward();
            device
                .sync()
                .expect("sync after T6 tiled/splitk amp linear");

            let st = linear_accel_stats();
            assert_eq!(st.amp_linear_fwd, 1, "shape {m}x{k}x{n}: {st:?}");
            assert_eq!(st.amp_linear_bwd, 1, "shape {m}x{k}x{n}: {st:?}");
            assert_eq!(st.t4_op_fallbacks, 0, "shape {m}x{k}x{n}: {st:?}");

            let ye_f32 = if out_f16 { ye.cast(DType::F32) } else { ye };
            let (_, y_rel) = rel_l2_diff(&to_vec_f32(&ye_f32), &to_vec_f32(&yr));
            let (_, dx_rel) = rel_l2_diff(
                &to_vec_f32(&xe.grad(&gse).unwrap().cast(DType::F32)),
                &to_vec_f32(&xr.grad(&gsr).unwrap()),
            );
            let (_, dw_rel) = rel_l2_diff(
                &to_vec_f32(&we.grad(&gse).unwrap()),
                &to_vec_f32(&wr.grad(&gsr).unwrap()),
            );
            let (_, db_rel) = rel_l2_diff(
                &to_vec_f32(&be.grad(&gse).unwrap()),
                &to_vec_f32(&br.grad(&gsr).unwrap()),
            );
            eprintln!(
                "[t6-mps-tile] {m}x{k}x{n} out_f16={out_f16}: y_rel={y_rel:.2e} dx_rel={dx_rel:.2e} dw_rel={dw_rel:.2e} db_rel={db_rel:.2e}"
            );
            assert!(
                y_rel < 3e-3 && dx_rel < 3e-3 && dw_rel < 3e-3 && db_rel < 3e-3,
                "T6 tiled/splitk AMP mismatch on {m}x{k}x{n}: y={y_rel} dx={dx_rel} dw={dw_rel} db={db_rel}"
            );
        }
    }

    set_optim_accel_mode(MetalOpMode::Stock).unwrap();
    set_precision_mode(PrecisionMode::Fp32);
    assert_eq!(wgpu_metal_async_error_count(0), 0);
}
