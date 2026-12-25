use bellows_hw::{parse_macos_vega_ioreg, parse_macos_xgmi_hives, summarize_f64, summarize_u64};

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
