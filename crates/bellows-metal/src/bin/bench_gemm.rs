use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Duration;

use bellows_hw::{
    BackgroundVegaSampler, MetricSummary, VegaDieTelemetry, query_macos_vega_telemetry,
    summarize_u64,
};
use bellows_metal::{
    DetRng, FiniteDiffResult, GemmKind, GemmLayout, GemmRunParams, GemmTimingResult,
    MetalDeviceInfo, MetalGemmContext, NumericalErrorStats, T2GemmCase, compare_f32_vs_f32,
    compare_vs_f64, finite_diff_check_grads, gemm_ref_f64, t2_gemm_cases,
};
use serde::{Deserialize, Serialize};

const DEFAULT_HEADLESS_VEGA_REG_ID: u64 = 0x0000_0001_0000_0c47;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GemmCaseRecord {
    case_id: String,
    group: String,
    family: String,
    op: String,
    layout: String,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    calls_per_step: usize,
    flops: f64,
    variant: String,
    kind: String,
    precision_class: String,
    split_k: usize,
    swizzle_w: usize,
    status: String,
    error_message: Option<String>,
    timing: Option<GemmTimingResult>,
    vs_f64: Option<NumericalErrorStats>,
    vs_wgsl: Option<NumericalErrorStats>,
    strict_fp32_qualified: bool,
    f16_staged_qualified: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FiniteDiffRecord {
    shape_name: String,
    m: usize,
    k: usize,
    n: usize,
    variant: String,
    precision_class: String,
    split_k_dw: usize,
    dx_check: FiniteDiffResult,
    dw_check: FiniteDiffResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DieCorroboration {
    registry_id_hex: String,
    is_selected: bool,
    baseline_vram_bytes: Option<u64>,
    peak_vram_bytes: Option<u64>,
    max_vram_delta_bytes: Option<i64>,
    device_utilization_pct: Option<MetricSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NativeBenchReport {
    device: MetalDeviceInfo,
    warmup_iters: usize,
    bench_iters: usize,
    single_die_corroborated: bool,
    die_corroboration: Vec<DieCorroboration>,
    records: Vec<GemmCaseRecord>,
    finite_diff_checks: Vec<FiniteDiffRecord>,
}

fn parse_hex_or_dec_u64(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex u64: {s}"))
    } else {
        s.parse::<u64>().map_err(|_| format!("invalid u64: {s}"))
    }
}

fn read_f32_bin(path: &Path) -> Option<Vec<f32>> {
    let bytes = fs::read(path).ok()?;
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Some(out)
}

fn pack_rows(src: &[f32], m: usize, n: usize, ldc: usize) -> Vec<f32> {
    if ldc == n {
        return src[..m * n].to_vec();
    }
    let mut out = Vec::with_capacity(m * n);
    for r in 0..m {
        out.extend_from_slice(&src[r * ldc..r * ldc + n]);
    }
    out
}

fn summarize_dies(
    baseline: &[VegaDieTelemetry],
    samples: &[bellows_hw::HardwareSample],
    selected_id: u64,
) -> (Vec<DieCorroboration>, bool) {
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
        out.push(DieCorroboration {
            registry_id_hex: b.registry_id_hex.clone(),
            is_selected: b.registry_id_dec == selected_id,
            baseline_vram_bytes: b.in_use_vram_bytes,
            peak_vram_bytes: peak_vram,
            max_vram_delta_bytes: delta,
            device_utilization_pct: summarize_u64(&utils),
        });
    }
    let corroborated = if out.is_empty() {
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

fn variants_for_case(case: &T2GemmCase) -> Vec<(GemmKind, usize)> {
    let mut v = vec![
        (GemmKind::MpsF32, 1),
        (GemmKind::W64F32_128x128, 1),
        (GemmKind::W64F32_128x64, 1),
        (GemmKind::W64F32_64x64, 1),
    ];
    if case.layout == GemmLayout::TN {
        v.insert(1, (GemmKind::MpsF32SwapT, 1));
    }
    if case.layout == GemmLayout::TN && case.k >= 1024 {
        for sk in [4usize, 8, 16] {
            v.push((GemmKind::W64F32_128x128, sk));
            v.push((GemmKind::W64F32_128x64, sk));
            v.push((GemmKind::W64F32_64x64, sk));
        }
        if case.k >= 4096 {
            v.push((GemmKind::W64F32_64x64, 32));
        }
    }

    // Reduced-precision F16-staged paths (explicitly separated from strict FP32)
    v.push((GemmKind::MpsF16Staged, 1));
    v.push((GemmKind::W64F16StgF32Acc128x128, 1));
    v.push((GemmKind::W64F16StgPk128x128, 1));
    if case.layout == GemmLayout::TN && case.k >= 1024 {
        v.push((GemmKind::W64F16StgF32Acc128x128, 8));
        v.push((GemmKind::W64F16StgPk128x128, 8));
        if case.k >= 4096 {
            v.push((GemmKind::W64F16StgPk128x128, 16));
        }
    }
    v.push((GemmKind::LlamaW64Nk32AccF32, 1));
    v.push((GemmKind::LlamaW64Nk32AccF16, 1));
    v.push((GemmKind::LlamaW64C7Bk64AccF32, 1));
    v.push((GemmKind::LlamaW64C7Bk64AccF16, 1));
    v
}

fn run_finite_diff_suite(ctx: &MetalGemmContext) -> Result<Vec<FiniteDiffRecord>, String> {
    let shapes = [
        ("c8_fc1", 1024usize, 128usize, 512usize, 3usize),
        ("e_tail", 1027, 131, 259, 3),
        ("p_lm", 8192, 512, 256, 2),
        ("p_fc1", 8192, 512, 2048, 2),
    ];

    let mut out = Vec::new();
    for (name, m, k, n, probes) in shapes {
        let mut rng = DetRng::new(0xFD00_0000 + (m as u64) * 17 + (k as u64) * 31 + (n as u64));
        let x = rng.fill_vec(m * k, 1.0);
        let w = rng.fill_vec(k * n, 0.05);
        let g = rng.fill_vec(m * n, 0.05);

        let configs: Vec<(String, GemmKind, GemmKind, usize)> = vec![
            ("mps_f32".into(), GemmKind::MpsF32, GemmKind::MpsF32, 1),
            (
                "mps_f32_swap_t".into(),
                GemmKind::MpsF32,
                GemmKind::MpsF32SwapT,
                1,
            ),
            (
                "w64_f32_128x128_sk8".into(),
                GemmKind::W64F32_128x128,
                GemmKind::W64F32_128x128,
                if m >= 1024 { 8 } else { 1 },
            ),
            (
                "w64_f32_64x64_sk16".into(),
                GemmKind::W64F32_64x64,
                GemmKind::W64F32_64x64,
                if m >= 1024 { 16 } else { 1 },
            ),
            (
                "w64_f16stg_pk_128x128_sk8".into(),
                GemmKind::W64F16StgPk128x128,
                GemmKind::W64F16StgPk128x128,
                if m >= 1024 { 8 } else { 1 },
            ),
            (
                "llama_w64_nk32_acc_f16".into(),
                GemmKind::LlamaW64Nk32AccF16,
                GemmKind::LlamaW64Nk32AccF16,
                1,
            ),
        ];

        for (label, dx_kind, dw_kind, sk_dw) in configs {
            let mut p_dx = GemmRunParams::contiguous(dx_kind, GemmLayout::NT, m, k, n);
            p_dx.warmup_iters = 1;
            p_dx.bench_iters = 1;
            let (dx_gpu, _) = ctx.bench_gemm(&p_dx, &g, &w)?;

            let mut p_dw = GemmRunParams::contiguous(dw_kind, GemmLayout::TN, k, n, m);
            p_dw.split_k = sk_dw;
            p_dw.warmup_iters = 1;
            p_dw.bench_iters = 1;
            let (dw_gpu, _) = ctx.bench_gemm(&p_dw, &x, &g)?;

            let rel_tol = match dx_kind.precision_class() {
                bellows_metal::PrecisionClass::StrictFp32 => 1e-4,
                bellows_metal::PrecisionClass::F16Staged => 5e-3,
            };
            let (dx_check, dw_check) = finite_diff_check_grads(
                m, k, n, &x, &w, &g, &dx_gpu, &dw_gpu, probes, 1e-3, rel_tol,
            );
            println!(
                "  [FD] {:8} {:26} dX_rel={:.2e} (pass={}) dW_rel={:.2e} (pass={})",
                name,
                label,
                dx_check.max_rel_diff,
                dx_check.passed,
                dw_check.max_rel_diff,
                dw_check.passed
            );
            out.push(FiniteDiffRecord {
                shape_name: name.to_string(),
                m,
                k,
                n,
                variant: label,
                precision_class: dx_kind.precision_class().as_str().to_string(),
                split_k_dw: sk_dw,
                dx_check,
                dw_check,
            });
        }
    }
    Ok(out)
}

fn write_csv(path: &Path, records: &[GemmCaseRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let mut s = String::from(
        "case_id,group,family,op,layout,M,N,K,calls_per_step,variant,precision_class,split_k,status,batched_total_gpu_ms,iter_median_gpu_ms,prep_gpu_ms,gemm_only_gpu_ms,effective_tflops,gemm_only_tflops,f64_max_abs,f64_rel_l2,wgsl_max_abs,wgsl_rel_l2,strict_fp32_qualified,f16_staged_qualified\n",
    );
    for r in records {
        let (bt, med, prep, go, tf, gtf) = match &r.timing {
            Some(t) => (
                format!("{:.6}", t.batched_total_gpu_ms),
                format!("{:.6}", t.iter_gpu_ms.median),
                format!("{:.6}", t.prep_gpu_ms),
                format!("{:.6}", t.gemm_only_gpu_ms),
                format!("{:.4}", t.effective_tflops),
                format!("{:.4}", t.gemm_only_tflops),
            ),
            None => (
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ),
        };
        let (f64_abs, f64_rel) = match &r.vs_f64 {
            Some(e) => (format!("{:.6e}", e.max_abs), format!("{:.6e}", e.rel_l2)),
            None => (String::new(), String::new()),
        };
        let (w_abs, w_rel) = match &r.vs_wgsl {
            Some(e) => (format!("{:.6e}", e.max_abs), format!("{:.6e}", e.rel_l2)),
            None => (String::new(), String::new()),
        };
        s.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            r.case_id,
            r.group,
            r.family,
            r.op,
            r.layout,
            r.m,
            r.n,
            r.k,
            r.calls_per_step,
            r.variant,
            r.precision_class,
            r.split_k,
            r.status,
            bt,
            med,
            prep,
            go,
            tf,
            gtf,
            f64_abs,
            f64_rel,
            w_abs,
            w_rel,
            r.strict_fp32_qualified,
            r.f16_staged_qualified
        ));
    }
    fs::write(path, s).map_err(|e| format!("failed writing {}: {e}", path.display()))
}

fn main() {
    let mut target_reg = DEFAULT_HEADLESS_VEGA_REG_ID;
    let mut warmup_iters = 5usize;
    let mut bench_iters = 20usize;
    let mut out_json = PathBuf::from("runs/t2/native_gemm_bench.json");
    let mut out_csv = PathBuf::from("runs/t2/native_gemm_bench.csv");
    let mut wgsl_dir: Option<PathBuf> = None;
    let mut group_filter: Option<String> = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--registry-id" => {
                let v = it.next().expect("missing --registry-id");
                target_reg = parse_hex_or_dec_u64(&v).expect("invalid --registry-id");
            }
            "--warmup-iters" => {
                warmup_iters = it
                    .next()
                    .expect("missing --warmup-iters")
                    .parse()
                    .expect("invalid --warmup-iters");
            }
            "--bench-iters" => {
                bench_iters = it
                    .next()
                    .expect("missing --bench-iters")
                    .parse()
                    .expect("invalid --bench-iters");
            }
            "--out" => out_json = PathBuf::from(it.next().expect("missing --out")),
            "--csv" => out_csv = PathBuf::from(it.next().expect("missing --csv")),
            "--wgsl-dir" => wgsl_dir = Some(PathBuf::from(it.next().expect("missing --wgsl-dir"))),
            "--group" => group_filter = Some(it.next().expect("missing --group")),
            other => {
                eprintln!("unknown argument: {other}");
                process::exit(2);
            }
        }
    }

    if bench_iters == 0 {
        eprintln!("ERROR: --bench-iters must be >= 1");
        process::exit(2);
    }

    let mut cases = t2_gemm_cases();
    if let Some(ref g) = group_filter {
        cases.retain(|c| c.group == *g);
        if cases.is_empty() {
            eprintln!(
                "ERROR: unknown --group '{g}' (expected one of: primary_b64_d512, control_b8_d128, control_b64_d128, edge_tail, edge_strided, edge_smallgrad)"
            );
            process::exit(2);
        }
    }

    let baseline_dies = query_macos_vega_telemetry();
    let ctx = MetalGemmContext::new(target_reg).unwrap_or_else(|e| {
        eprintln!("ERROR initializing MetalGemmContext: {e}");
        process::exit(1);
    });
    let dev_info = ctx.info().clone();
    println!(
        "Metal GEMM Bench on {} ({}) reg={} wave={} unified={} mps={}",
        dev_info.name,
        dev_info.arch_name,
        dev_info.registry_id_hex,
        dev_info.thread_execution_width,
        dev_info.has_unified_memory,
        dev_info.supports_mps
    );

    let bg = BackgroundVegaSampler::start_after_delay(
        Duration::from_millis(100),
        Duration::from_millis(200),
    );

    let mut records = Vec::new();
    for case in &cases {
        println!(
            "\n=== Case {} [{} {} {}] M={} N={} K={} (lda={}, ldb={}, ldc={}, {:.2} GFLOP) ===",
            case.id,
            case.group,
            case.family,
            case.op,
            case.m,
            case.n,
            case.k,
            case.lda,
            case.ldb,
            case.ldc,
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
        let wgsl_ref = wgsl_dir
            .as_ref()
            .and_then(|dir| read_f32_bin(&dir.join(format!("{}.bin", case.id))));

        for (kind, split_k) in variants_for_case(case) {
            let variant = if split_k > 1 {
                format!("{}_sk{}", kind.name(), split_k)
            } else {
                kind.name().to_string()
            };
            let params = GemmRunParams {
                kind,
                layout: case.layout,
                m: case.m,
                n: case.n,
                k: case.k,
                lda: case.lda,
                ldb: case.ldb,
                ldc: case.ldc,
                split_k,
                swizzle_w: 8,
                warmup_iters,
                bench_iters,
            };

            match ctx.bench_gemm(&params, &host_a, &host_b) {
                Ok((host_c, timing)) => {
                    let vs_f64 =
                        compare_vs_f64(&host_c, case.m, case.n, case.ldc, &ref_f64, 1e-4, 1e-3);
                    let vs_wgsl = wgsl_ref.as_ref().and_then(|w| {
                        let packed = pack_rows(&host_c, case.m, case.n, case.ldc);
                        if packed.len() == w.len() {
                            Some(compare_f32_vs_f32(&packed, w, 1e-4, 1e-3))
                        } else {
                            None
                        }
                    });
                    let strict_ok = kind.precision_class()
                        == bellows_metal::PrecisionClass::StrictFp32
                        && vs_f64.all_finite
                        && vs_f64.rel_l2 <= 1e-5;
                    let f16_ok = vs_f64.all_finite && vs_f64.rel_l2 <= 5e-3;
                    println!(
                        "  {:28} {:11} total={:7.3} ms (prep={:6.3}, gemm={:7.3}) {:6.2} TFLOP/s | f64_rel={:.2e} max={:.2e} | strict={} f16_ok={}",
                        variant,
                        kind.precision_class().as_str(),
                        timing.batched_total_gpu_ms,
                        timing.prep_gpu_ms,
                        timing.gemm_only_gpu_ms,
                        timing.effective_tflops,
                        vs_f64.rel_l2,
                        vs_f64.max_abs,
                        strict_ok,
                        f16_ok
                    );
                    records.push(GemmCaseRecord {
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
                        variant,
                        kind: kind.name().to_string(),
                        precision_class: kind.precision_class().as_str().to_string(),
                        split_k,
                        swizzle_w: 8,
                        status: "ok".to_string(),
                        error_message: None,
                        timing: Some(timing),
                        vs_f64: Some(vs_f64),
                        vs_wgsl,
                        strict_fp32_qualified: strict_ok,
                        f16_staged_qualified: f16_ok,
                    });
                }
                Err(err) => {
                    println!("  {:28} [UNSUPPORTED/ERR] {}", variant, err);
                    records.push(GemmCaseRecord {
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
                        variant,
                        kind: kind.name().to_string(),
                        precision_class: kind.precision_class().as_str().to_string(),
                        split_k,
                        swizzle_w: 8,
                        status: "unsupported".to_string(),
                        error_message: Some(err),
                        timing: None,
                        vs_f64: None,
                        vs_wgsl: None,
                        strict_fp32_qualified: false,
                        f16_staged_qualified: false,
                    });
                }
            }
        }
    }

    println!("\n=== Finite-Difference Gradient Checks (FP64 Central Diff) ===");
    let finite_diff_checks = run_finite_diff_suite(&ctx).unwrap_or_else(|e| {
        eprintln!("ERROR in finite-diff suite: {e}");
        process::exit(1);
    });

    let samples = bg.stop_and_collect();
    let (die_corroboration, single_die_corroborated) =
        summarize_dies(&baseline_dies, &samples, dev_info.registry_id_dec);

    println!(
        "\nSingle-die corroboration (reg={}): {}",
        dev_info.registry_id_hex, single_die_corroborated
    );
    for d in &die_corroboration {
        let mb = d
            .max_vram_delta_bytes
            .map(|b| (b as f64) / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        let u = d
            .device_utilization_pct
            .as_ref()
            .map(|s| format!("mean={:.1}% max={:.0}%", s.mean, s.max))
            .unwrap_or_else(|| "n/a".into());
        println!(
            "  die {} selected={:<5} vram_delta={:+7.1} MB util={}",
            d.registry_id_hex, d.is_selected, mb, u
        );
    }

    let report = NativeBenchReport {
        device: dev_info,
        warmup_iters,
        bench_iters,
        single_die_corroborated,
        die_corroboration,
        records: records.clone(),
        finite_diff_checks,
    };

    if let Some(parent) = out_json.parent() {
        fs::create_dir_all(parent).expect("failed creating output dir");
    }
    fs::write(&out_json, serde_json::to_string_pretty(&report).unwrap())
        .expect("failed writing JSON report");
    write_csv(&out_csv, &records).expect("failed writing CSV report");
    println!("Wrote {} and {}", out_json.display(), out_csv.display());
}
