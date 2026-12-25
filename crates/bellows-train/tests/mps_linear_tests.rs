use bellows_metal::DetRng;
use bellows_train::metal_linear::{
    LinearAccelMode, bellows_linear_tensor, linear_accel_mode, set_linear_accel_mode,
};
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use bellows_train::metal_linear::{
    linear_accel_stats, reset_linear_accel_stats, wgpu_metal_async_error_count,
};
use bellows_train::telemetry::make_flex_device;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::tensor::activation::gelu;
use burn::tensor::{Tensor, TensorData};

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
