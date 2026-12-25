use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use bellows_metal::{
    DetRng, FiniteDiffResult, GemmLayout, NumericalErrorStats, T2GemmCase, compare_vs_f64,
    finite_diff_check_grads, gemm_ref_f64, t2_gemm_cases,
};

use crate::telemetry::{
    BackgroundGpuSampler, DeviceProbeInfo, MetricSummary, VegaDieTelemetry, is_gpu_backend,
    probe_device, query_macos_vega_telemetry, summarize_f64, summarize_u64,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnGemmCaseRecord {
    pub case_id: String,
    pub group: String,
    pub family: String,
    pub op: String,
    pub layout: String,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub calls_per_step: usize,
    pub flops: f64,
    pub backend_arm: String,
    pub iter_wall_ms: MetricSummary,
    pub batched_wall_ms: f64,
    pub effective_tflops: f64,
    pub vs_f64: NumericalErrorStats,
    pub strict_fp32_qualified: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnFiniteDiffRecord {
    pub shape_name: String,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub backend_arm: String,
    pub dx_check: FiniteDiffResult,
    pub dw_check: FiniteDiffResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnGemmDieSummary {
    pub registry_id_hex: String,
    pub is_selected: bool,
    pub baseline_vram_bytes: Option<u64>,
    pub peak_vram_bytes: Option<u64>,
    pub max_vram_delta_bytes: Option<i64>,
    pub device_utilization_pct: Option<MetricSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnReconcileEntry {
    pub name: String,
    pub op: String,
    pub shape_desc: String,
    pub calls_per_step: usize,
    pub flops: f64,
    pub batched_wall_ms: f64,
    pub step_ms: f64,
    pub effective_tflops: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BurnGemmBenchReport {
    pub device_probe: DeviceProbeInfo,
    pub backend_arm: String,
    pub warmup_iters: usize,
    pub bench_iters: usize,
    pub single_die_corroborated: bool,
    pub die_summary: Vec<BurnGemmDieSummary>,
    pub records: Vec<BurnGemmCaseRecord>,
    pub finite_diff_checks: Vec<BurnFiniteDiffRecord>,
    #[serde(default)]
    pub reconcile_3d_and_attn: Vec<BurnReconcileEntry>,
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed creating dir: {e}"))?;
    }
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("failed writing {}: {e}", path.display()))
}

fn make_tensor_2d(
    data: Vec<f32>,
    rows: usize,
    cols: usize,
    ld: usize,
    device: &Device,
) -> Tensor<2> {
    let full = Tensor::<2>::from_data(TensorData::new(data, [rows, ld]), device);
    if ld == cols {
        full
    } else {
        full.slice([0..rows, 0..cols])
    }
}

fn exec_burn_gemm(layout: GemmLayout, a: &Tensor<2>, b: &Tensor<2>) -> Tensor<2> {
    match layout {
        GemmLayout::NN => a.clone().matmul(b.clone()),
        GemmLayout::NT => a.clone().matmul(b.clone().transpose()),
        GemmLayout::TN => a.clone().transpose().matmul(b.clone()),
    }
}

fn summarize_burn_dies(
    baseline: &[VegaDieTelemetry],
    samples: &[crate::telemetry::TelemetrySample],
    selected_id: Option<u64>,
    backend_mode: &str,
) -> (Vec<BurnGemmDieSummary>, bool) {
    let mut out = Vec::with_capacity(baseline.len());
    for b in baseline {
        let mut peak_vram = b.in_use_vram_bytes;
        let mut utils = Vec::new();
        for s in samples {
            if let Some(d) = s
                .vega_dies
                .iter()
                .find(|x| x.registry_id_dec == b.registry_id_dec)
            {
                if let Some(v) = d.in_use_vram_bytes {
                    peak_vram = Some(peak_vram.map_or(v, |p| p.max(v)));
                }
                if let Some(u) = d.device_utilization_pct {
                    utils.push(u);
                }
            }
        }
        let delta = match (peak_vram, b.in_use_vram_bytes) {
            (Some(p), Some(base)) => Some(p as i64 - base as i64),
            _ => None,
        };
        out.push(BurnGemmDieSummary {
            registry_id_hex: b.registry_id_hex.clone(),
            is_selected: selected_id == Some(b.registry_id_dec),
            baseline_vram_bytes: b.in_use_vram_bytes,
            peak_vram_bytes: peak_vram,
            max_vram_delta_bytes: delta,
            device_utilization_pct: summarize_u64(&utils),
        });
    }
    let corroborated = if !is_gpu_backend(backend_mode) || out.is_empty() {
        true
    } else {
        let sel_ok = out.iter().find(|d| d.is_selected).is_some_and(|d| {
            d.max_vram_delta_bytes.is_some_and(|v| v > 1_048_576)
                && d.device_utilization_pct
                    .as_ref()
                    .is_some_and(|u| u.max > 0.0)
        });
        let others_ok = out
            .iter()
            .filter(|d| !d.is_selected)
            .all(|d| d.max_vram_delta_bytes.unwrap_or(0) <= 16 * 1_048_576);
        sel_ok && others_ok
    };
    (out, corroborated)
}

pub fn run_burn_gemm_benchmark(
    device: &Device,
    backend_mode: &str,
    gpu_index: usize,
    warmup_iters: usize,
    bench_iters: usize,
    dump_dir: Option<&Path>,
    group_filter: Option<&str>,
) -> Result<BurnGemmBenchReport, String> {
    if bench_iters == 0 {
        return Err("--bench-iters must be >= 1".into());
    }
    let mut cases: Vec<T2GemmCase> = t2_gemm_cases();
    if let Some(g) = group_filter {
        cases.retain(|c| c.group == g);
        if cases.is_empty() {
            return Err(format!(
                "unknown --group '{g}' (expected one of: primary_b64_d512, control_b8_d128, control_b64_d128, edge_tail, edge_strided, edge_smallgrad)"
            ));
        }
    }

    let eval_dev = device.clone().without_autodiff();
    let probe = probe_device(
        &eval_dev,
        backend_mode,
        if is_gpu_backend(backend_mode) {
            Some(gpu_index)
        } else {
            None
        },
    );
    let backend_arm = format!(
        "burn_{}{}{}",
        backend_mode,
        if probe.fusion_enabled { "_fus" } else { "" },
        if probe.autotune_enabled { "_auto" } else { "" }
    );

    let baseline_dies = query_macos_vega_telemetry();
    let bg = BackgroundGpuSampler::start_after_delay(
        Duration::from_millis(100),
        Duration::from_millis(200),
    );

    let mut records = Vec::with_capacity(cases.len());
    for case in &cases {
        println!(
            "=== [{}] {} ({} {} M={} N={} K={}, {:.2} GFLOP) ===",
            backend_arm,
            case.id,
            case.family,
            case.op,
            case.m,
            case.n,
            case.k,
            case.flops() / 1e9
        );
        let (host_a, host_b) = case.generate_inputs();
        let ref_f64 = gemm_ref_f64(
            case.layout,
            case.m,
            case.n,
            case.k,
            &host_a,
            case.lda,
            &host_b,
            case.ldb,
        );

        let (a_rows, a_cols) = case.physical_a_dims();
        let (b_rows, b_cols) = case.physical_b_dims();
        let ta = make_tensor_2d(host_a, a_rows, a_cols, case.lda, &eval_dev);
        let tb = make_tensor_2d(host_b, b_rows, b_cols, case.ldb, &eval_dev);
        eval_dev
            .sync()
            .map_err(|e| format!("pre-warmup sync failed: {e:?}"))?;

        // Warmup (includes autotune selection and shader compilation)
        for _ in 0..warmup_iters {
            let out = exec_burn_gemm(case.layout, &ta, &tb);
            let _ = out;
            eval_dev
                .flush()
                .map_err(|e| format!("warmup flush failed: {e:?}"))?;
        }
        eval_dev
            .sync()
            .map_err(|e| format!("post-warmup sync failed: {e:?}"))?;

        // Per-iteration synced timing
        let mut iter_ms = Vec::with_capacity(bench_iters);
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let out = exec_burn_gemm(case.layout, &ta, &tb);
            eval_dev
                .sync()
                .map_err(|e| format!("iter sync failed: {e:?}"))?;
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            drop(out);
            iter_ms.push(dt);
        }

        // Uninterrupted batched timing (zero intermediate syncs)
        eval_dev
            .sync()
            .map_err(|e| format!("pre-batch sync failed: {e:?}"))?;
        let bt0 = Instant::now();
        let mut last_out: Option<Tensor<2>> = None;
        for _ in 0..bench_iters {
            let out = exec_burn_gemm(case.layout, &ta, &tb);
            eval_dev
                .flush()
                .map_err(|e| format!("batch flush failed: {e:?}"))?;
            last_out = Some(out);
        }
        eval_dev
            .sync()
            .map_err(|e| format!("post-batch sync failed: {e:?}"))?;
        let batched_ms = (bt0.elapsed().as_secs_f64() * 1000.0) / (bench_iters.max(1) as f64);

        let out_vec = last_out
            .expect("bench_iters >= 1")
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("readback f32 failed: {e:?}"))?;

        if let Some(dir) = dump_dir {
            write_f32_bin(&dir.join(format!("{}.bin", case.id)), &out_vec)?;
        }

        let vs_f64 = compare_vs_f64(&out_vec, case.m, case.n, case.n, &ref_f64, 1e-4, 1e-3);
        let strict_ok = vs_f64.all_finite && vs_f64.rel_l2 <= 1e-5;
        let iter_summary = summarize_f64(&iter_ms).ok_or("no bench iterations")?;
        let eff_tflops = if batched_ms > 0.0 {
            case.flops() / (batched_ms * 1e9)
        } else {
            0.0
        };
        println!(
            "  batched={:7.3} ms | iter_med={:7.3} ms | {:5.2} TFLOP/s | f64_rel={:.2e} max={:.2e} | strict_ok={}",
            batched_ms, iter_summary.median, eff_tflops, vs_f64.rel_l2, vs_f64.max_abs, strict_ok
        );

        records.push(BurnGemmCaseRecord {
            case_id: case.id.clone(),
            group: case.group.clone(),
            family: case.family.clone(),
            op: case.op.clone(),
            layout: case.layout.as_str().to_string(),
            m: case.m,
            n: case.n,
            k: case.k,
            lda: case.lda,
            ldb: case.ldb,
            ldc: case.ldc,
            calls_per_step: case.calls_per_step,
            flops: case.flops(),
            backend_arm: backend_arm.clone(),
            iter_wall_ms: iter_summary,
            batched_wall_ms: batched_ms,
            effective_tflops: eff_tflops,
            vs_f64,
            strict_fp32_qualified: strict_ok,
        });
    }

    // Finite-difference checks matching bellows-metal bench_gemm
    let fd_shapes = [
        ("c8_fc1", 1024usize, 128usize, 512usize, 3usize),
        ("e_tail", 1027, 131, 259, 3),
        ("p_lm", 8192, 512, 256, 2),
        ("p_fc1", 8192, 512, 2048, 2),
    ];
    let mut finite_diff_checks = Vec::new();
    for (name, m, k, n, probes) in fd_shapes {
        let mut rng = DetRng::new(0xFD00_0000 + (m as u64) * 17 + (k as u64) * 31 + (n as u64));
        let x = rng.fill_vec(m * k, 1.0);
        let w = rng.fill_vec(k * n, 0.05);
        let g = rng.fill_vec(m * n, 0.05);

        let tx = Tensor::<2>::from_data(TensorData::new(x.clone(), [m, k]), &eval_dev);
        let tw = Tensor::<2>::from_data(TensorData::new(w.clone(), [k, n]), &eval_dev);
        let tg = Tensor::<2>::from_data(TensorData::new(g.clone(), [m, n]), &eval_dev);

        let dx_gpu = tg
            .clone()
            .matmul(tw.transpose())
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("fd dX readback failed: {e:?}"))?;
        let dw_gpu = tx
            .transpose()
            .matmul(tg)
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("fd dW readback failed: {e:?}"))?;

        let (dx_check, dw_check) =
            finite_diff_check_grads(m, k, n, &x, &w, &g, &dx_gpu, &dw_gpu, probes, 1e-3, 1e-4);
        println!(
            "  [FD] {:8} {:20} dX_rel={:.2e} (pass={}) dW_rel={:.2e} (pass={})",
            name,
            backend_arm,
            dx_check.max_rel_diff,
            dx_check.passed,
            dw_check.max_rel_diff,
            dw_check.passed
        );
        finite_diff_checks.push(BurnFiniteDiffRecord {
            shape_name: name.to_string(),
            m,
            k,
            n,
            backend_arm: backend_arm.clone(),
            dx_check,
            dw_check,
        });
    }

    // Reconcile Burn's actual 3D Linear dispatch (MatmulTransformAction::Keep at B=64, T=128)
    // and 4D attention matmuls ([64, 16, 128, 32] x [64, 16, 32, 128]) against 2D GEMM timing.
    let mut reconcile_3d_and_attn = Vec::new();
    if group_filter.is_none() || group_filter == Some("primary_b64_d512") {
        let mut rng = DetRng::new(0x3D00_1234);
        let time_closure = |dev: &Device, f: &dyn Fn()| -> Result<f64, String> {
            for _ in 0..warmup_iters {
                f();
                dev.flush().map_err(|e| format!("flush failed: {e:?}"))?;
            }
            dev.sync().map_err(|e| format!("sync failed: {e:?}"))?;
            let t0 = Instant::now();
            for _ in 0..bench_iters {
                f();
                dev.flush().map_err(|e| format!("flush failed: {e:?}"))?;
            }
            dev.sync().map_err(|e| format!("sync failed: {e:?}"))?;
            Ok((t0.elapsed().as_secs_f64() * 1000.0) / (bench_iters.max(1) as f64))
        };

        // 3D Linear forward & dX (matching burn-backend linear.rs Keep path: [64, 128, K] @ [1, K, N])
        let linear_3d_specs = [
            (
                "p_fc1_fwd_3d",
                "fwd_Y_3d",
                64usize,
                128usize,
                512usize,
                2048usize,
                false,
                4usize,
            ),
            ("p_fc1_dx_3d", "bwd_dX_3d", 64, 128, 2048, 512, true, 4),
            ("p_fc2_fwd_3d", "fwd_Y_3d", 64, 128, 2048, 512, false, 4),
            ("p_fc2_dx_3d", "bwd_dX_3d", 64, 128, 512, 2048, true, 4),
            ("p_qkvo_fwd_3d", "fwd_Y_3d", 64, 128, 512, 512, false, 16),
            ("p_qkvo_dx_3d", "bwd_dX_3d", 64, 128, 512, 512, true, 16),
            ("p_lm_fwd_3d", "fwd_Y_3d", 64, 128, 512, 256, false, 1),
            ("p_lm_dx_3d", "bwd_dX_3d", 64, 128, 256, 512, true, 1),
        ];
        println!(
            "=== [{}] 3D Linear & 4D Attention Reconciliation (B=64, T=128, D=512) ===",
            backend_arm
        );
        for (name, op, b, t, k, n, trans_rhs, calls) in linear_3d_specs {
            let ta = Tensor::<3>::from_data(
                TensorData::new(rng.fill_vec(b * t * k, 0.5), [b, t, k]),
                &eval_dev,
            );
            let tb = if trans_rhs {
                Tensor::<2>::from_data(
                    TensorData::new(rng.fill_vec(n * k, 0.05), [n, k]),
                    &eval_dev,
                )
            } else {
                Tensor::<2>::from_data(
                    TensorData::new(rng.fill_vec(k * n, 0.05), [k, n]),
                    &eval_dev,
                )
            };
            let ms = time_closure(&eval_dev, &|| {
                let w = if trans_rhs {
                    tb.clone().transpose().unsqueeze::<3>()
                } else {
                    tb.clone().unsqueeze::<3>()
                };
                let _out = ta.clone().matmul(w);
            })?;
            let flops = 2.0 * ((b * t) as f64) * (k as f64) * (n as f64);
            let tf = if ms > 0.0 { flops / (ms * 1e9) } else { 0.0 };
            println!(
                "  {:18} x{:2} : {:7.3} ms/call ({:6.2} ms/step, {:5.2} TFLOP/s)",
                name,
                calls,
                ms,
                ms * (calls as f64),
                tf
            );
            reconcile_3d_and_attn.push(BurnReconcileEntry {
                name: name.to_string(),
                op: op.to_string(),
                shape_desc: format!("[{b},{t},{k}]@[1,{k},{n}]"),
                calls_per_step: calls,
                flops,
                batched_wall_ms: ms,
                step_ms: ms * (calls as f64),
                effective_tflops: tf,
            });
        }

        // 4D Attention matmuls: QK^T fwd + dQ + dK, and Attn*V fwd + dAttn + dV (4 layers)
        let (b, h, t, dh) = (64usize, 16usize, 128usize, 32usize);
        let tq = Tensor::<4>::from_data(
            TensorData::new(rng.fill_vec(b * h * t * dh, 0.5), [b, h, t, dh]),
            &eval_dev,
        );
        let tk = Tensor::<4>::from_data(
            TensorData::new(rng.fill_vec(b * h * t * dh, 0.5), [b, h, t, dh]),
            &eval_dev,
        );
        let tv = Tensor::<4>::from_data(
            TensorData::new(rng.fill_vec(b * h * t * dh, 0.5), [b, h, t, dh]),
            &eval_dev,
        );
        let ta_prob = Tensor::<4>::from_data(
            TensorData::new(rng.fill_vec(b * h * t * t, 0.05), [b, h, t, t]),
            &eval_dev,
        );
        let flops_attn = 2.0 * ((b * h * t * t * dh) as f64);

        let attn_ops: [(&str, &str, &str, &dyn Fn()); 6] = [
            (
                "attn_qkt_fwd",
                "attn_fwd",
                "[64,16,128,32]@[64,16,32,128]",
                &|| {
                    let _ = tq.clone().matmul(tk.clone().swap_dims(2, 3));
                },
            ),
            (
                "attn_av_fwd",
                "attn_fwd",
                "[64,16,128,128]@[64,16,128,32]",
                &|| {
                    let _ = ta_prob.clone().matmul(tv.clone());
                },
            ),
            (
                "attn_dq_bwd",
                "attn_bwd",
                "[64,16,128,128]@[64,16,128,32]",
                &|| {
                    let _ = ta_prob.clone().matmul(tk.clone());
                },
            ),
            (
                "attn_dk_bwd",
                "attn_bwd",
                "[64,16,128,128]^T@[64,16,128,32]",
                &|| {
                    let _ = ta_prob.clone().swap_dims(2, 3).matmul(tq.clone());
                },
            ),
            (
                "attn_da_bwd",
                "attn_bwd",
                "[64,16,128,32]@[64,16,32,128]",
                &|| {
                    let _ = tq.clone().matmul(tv.clone().swap_dims(2, 3));
                },
            ),
            (
                "attn_dv_bwd",
                "attn_bwd",
                "[64,16,128,128]^T@[64,16,128,32]",
                &|| {
                    let _ = ta_prob.clone().swap_dims(2, 3).matmul(tq.clone());
                },
            ),
        ];
        for (name, op, sdesc, func) in attn_ops {
            let ms = time_closure(&eval_dev, func)?;
            let tf = if ms > 0.0 {
                flops_attn / (ms * 1e9)
            } else {
                0.0
            };
            println!(
                "  {:18} x 4 : {:7.3} ms/call ({:6.2} ms/step, {:5.2} TFLOP/s)",
                name,
                ms,
                ms * 4.0,
                tf
            );
            reconcile_3d_and_attn.push(BurnReconcileEntry {
                name: name.to_string(),
                op: op.to_string(),
                shape_desc: sdesc.to_string(),
                calls_per_step: 4,
                flops: flops_attn,
                batched_wall_ms: ms,
                step_ms: ms * 4.0,
                effective_tflops: tf,
            });
        }
    }

    let samples = bg.stop_and_collect();
    let (die_summary, single_die_corroborated) = summarize_burn_dies(
        &baseline_dies,
        &samples,
        probe.registry_entry_id_dec,
        backend_mode,
    );

    Ok(BurnGemmBenchReport {
        device_probe: probe,
        backend_arm,
        warmup_iters,
        bench_iters,
        single_die_corroborated,
        die_summary,
        records,
        finite_diff_checks,
        reconcile_3d_and_attn,
    })
}
