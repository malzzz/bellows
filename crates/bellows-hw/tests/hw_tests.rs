use bellows_hw::{
    SafetyLimits, SmcTelemetry, VegaDieTelemetry, evaluate_safety, parse_macos_vega_ioreg,
    parse_macos_xgmi_hives, query_macos_applesmc, summarize_f64, summarize_u64,
};

#[test]
fn test_metric_summary_even_and_odd() {
    assert!(summarize_f64(&[]).is_none());

    let odd = summarize_f64(&[10.0, 2.0, 6.0, 4.0, 8.0]).unwrap();
    assert_eq!(odd.count, 5);
    assert_eq!(odd.min, 2.0);
    assert_eq!(odd.mean, 6.0);
    assert_eq!(odd.median, 6.0);
    assert_eq!(odd.p90, 10.0);
    assert_eq!(odd.max, 10.0);

    let even = summarize_u64(&[100, 10, 40, 20]).unwrap();
    assert_eq!(even.count, 4);
    assert_eq!(even.min, 10.0);
    assert_eq!(even.median, 30.0);
    assert_eq!(even.p90, 100.0);
    assert_eq!(even.max, 100.0);
}

#[test]
fn test_parse_macos_vega_ioreg_dedup_and_perf_section() {
    let sample = r#"
+-o AMDRadeonX5000_AMDVega20GraphicsAccelerator  <class AMDRadeonX5000_AMDVega20GraphicsAccelerator, id 0x100000c47, registered>
      "PerformanceStatisticsAccum" = {"Device Utilization %"=99,"inUseVidMemoryBytes"=999999}
      "PerformanceStatistics" = {"Device Utilization %"=43,"GPU Activity(%)"=0,"inUseVidMemoryBytes"=309912000,"vramFreeBytes"=33800000000,"orphanedReusableVidMemoryBytes"=12345,"Core Clock(MHz)"=0,"Memory Clock(MHz)"=0,"Total Power(W)"=0,"Temperature(C)"=0}
+-o AMDRadeonX5000_AMDVega20GraphicsAccelerator  <class AMDRadeonX5000_AMDVega20GraphicsAccelerator, id 0x100000c3e, registered>
      "PerformanceStatistics" = {"Device Utilization %"=4,"inUseVidMemoryBytes"=557210000,"vramFreeBytes"=33500000000}
+-o AMDRadeonX5000_AMDVega20GraphicsAccelerator  <class AMDRadeonX5000_AMDVega20GraphicsAccelerator, id 0x100000c47, registered>
      "PerformanceStatistics" = {"Device Utilization %"=0,"inUseVidMemoryBytes"=0}
+-o SomeOtherAccelerator <class OtherAccel, id 0x100000fff, registered>
      "PerformanceStatistics" = {"Device Utilization %"=100}
"#;

    let dies = parse_macos_vega_ioreg(sample);
    assert_eq!(dies.len(), 2);
    assert_eq!(dies[0].registry_id_hex, "0x0000000100000c3e");
    assert_eq!(dies[0].device_utilization_pct, Some(4));
    assert_eq!(dies[0].in_use_vram_bytes, Some(557_210_000));

    assert_eq!(dies[1].registry_id_hex, "0x0000000100000c47");
    assert_eq!(dies[1].device_utilization_pct, Some(43));
    assert_eq!(dies[1].in_use_vram_bytes, Some(309_912_000));
    assert_eq!(dies[1].orphaned_reusable_vram_bytes, Some(12_345));
}

#[test]
fn test_parse_macos_xgmi_hives() {
    let sample = r#"
+-o GFX0@0  <class IOPCIDevice, id 0x100000716, registered>
  |   "ATY,vram_base" = <0000000088000000>
  |   "XGMI_HiveID" = <2577e25143f38040>
  |   "XGMI_HiveSize" = 2
  | |   "ATY,InterGpu_MaxLinkRateGbps" = 21
+-o GFX0@0  <class IOPCIDevice, id 0x100000666, registered>
  |   "ATY,vram_base" = <0000000088000000>
  |   "XGMI_HiveID" = <f94e1339a3c3d181>
  |   "XGMI_HiveSize" = 2
  | |   "ATY,InterGpu_MaxLinkRateGbps" = 21
"#;

    let hives = parse_macos_xgmi_hives(sample);
    assert_eq!(hives.len(), 2);
    assert_eq!(hives[0].pci_registry_id_hex, "0x0000000100000666");
    assert_eq!(
        hives[0].xgmi_hive_id_hex.as_deref(),
        Some("0xf94e1339a3c3d181")
    );
    assert_eq!(hives[0].xgmi_hive_size, Some(2));
    assert_eq!(hives[0].inter_gpu_max_link_rate_gbps, Some(21));

    assert_eq!(hives[1].pci_registry_id_hex, "0x0000000100000716");
    assert_eq!(
        hives[1].xgmi_hive_id_hex.as_deref(),
        Some("0x2577e25143f38040")
    );
    assert_eq!(
        hives[1].vram_base_hex.as_deref(),
        Some("0x0000000088000000")
    );
}

fn healthy_smc() -> SmcTelemetry {
    SmcTelemetry {
        pdtr_w: Some(410.0),
        pstr_w: Some(405.0),
        pg0r_w: Some(98.0),
        pg2r_w: Some(97.0),
        tg0d_c: Some(54.0),
        tg1d_c: Some(50.0),
        tg2d_c: None, // absent on MacPro7,1
        tg3d_c: Some(55.0),
        tg4d_c: Some(50.0),
        tg2p_c: Some(50.0),
        tg3p_c: Some(51.0),
        tg4p_c: Some(52.0),
        tg6p_c: Some(53.0),
        f0ac_rpm: Some(500.0),
        f1ac_rpm: Some(600.0),
        f2ac_rpm: Some(550.0),
    }
}

fn healthy_die() -> VegaDieTelemetry {
    VegaDieTelemetry {
        registry_id_dec: 0x100000c47,
        registry_id_hex: "0x0000000100000c47".to_string(),
        device_utilization_pct: Some(0),
        gpu_activity_pct: Some(0),
        in_use_vram_bytes: Some(200_000_000),
        vram_free_bytes: Some(30_000_000_000),
        orphaned_reusable_vram_bytes: Some(0),
        core_clock_mhz: Some(0),
        mem_clock_mhz: Some(0),
        total_power_w: Some(0),
        temperature_c: Some(0),
    }
}

#[test]
fn test_smc_safety_boundaries() {
    let limits = SafetyLimits::default();
    let base = healthy_smc();
    let dies = vec![healthy_die()];

    assert!(evaluate_safety(&base, &dies, &limits).is_ok());
    assert_eq!(base.max_rail_w(), Some(410.0));
    assert_eq!(base.min_rail_w(), Some(405.0));
    assert_eq!(base.max_temp_c(), Some(55.0));

    let mut over_rail = base.clone();
    over_rail.pdtr_w = Some(1120.0);
    let errs = evaluate_safety(&over_rail, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "rail_guard"));

    let mut low_rail = base.clone();
    low_rail.pstr_w = Some(99.0);
    let errs = evaluate_safety(&low_rail, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "rail_guard"));

    let mut hot = base.clone();
    hot.tg4d_c = Some(82.0);
    let errs = evaluate_safety(&hot, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "temperature_guard"));

    let mut hot_tg2d = base.clone();
    hot_tg2d.tg2d_c = Some(83.0);
    let errs = evaluate_safety(&hot_tg2d, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "temperature_guard"));

    let mut missing = base.clone();
    missing.tg0d_c = None;
    let errs = evaluate_safety(&missing, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "missing_sensor"));

    let mut low_vram = healthy_die();
    low_vram.vram_free_bytes = Some(2 * (1 << 30)); // 2.0 GiB < 2.25 GiB
    let errs = evaluate_safety(&base, &[low_vram], &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "vram_guard"));

    // Empty dies list must not silently pass VRAM checks.
    let errs = evaluate_safety(&base, &[], &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "missing_ioreg"));

    // Non-finite optional TG2D reading must be rejected.
    let mut nan_tg2d = base.clone();
    nan_tg2d.tg2d_c = Some(f64::NAN);
    let errs = evaluate_safety(&nan_tg2d, &dies, &limits).unwrap_err();
    assert!(errs.iter().any(|e| e.kind == "invalid_sensor"));
}

#[test]
fn test_live_applesmc_smoke_when_present() {
    if let Some(smc) = query_macos_applesmc() {
        // On MacPro7,1, PDTR and PSTR must be positive and below the 1228 W SMC clamp.
        if let Some(pdtr) = smc.pdtr_w {
            assert!(pdtr > 50.0 && pdtr < 1228.0, "unexpected PDTR={pdtr}");
        }
        if let Some(temp) = smc.max_temp_c() {
            assert!(temp > 10.0 && temp < 110.0, "unexpected max_temp={temp}");
        }
    }
}
