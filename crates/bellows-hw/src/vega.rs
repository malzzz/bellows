#[cfg(target_os = "macos")]
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct VegaDieTelemetry {
    pub registry_id_dec: u64,
    pub registry_id_hex: String,
    pub device_utilization_pct: Option<u64>,
    pub gpu_activity_pct: Option<u64>,
    pub in_use_vram_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub orphaned_reusable_vram_bytes: Option<u64>,
    pub core_clock_mhz: Option<u64>,
    pub mem_clock_mhz: Option<u64>,
    pub total_power_w: Option<u64>,
    pub temperature_c: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct VegaHiveInfo {
    pub pci_registry_id_dec: u64,
    pub pci_registry_id_hex: String,
    pub xgmi_hive_id_hex: Option<String>,
    pub xgmi_hive_size: Option<u64>,
    pub vram_base_hex: Option<String>,
    pub inter_gpu_max_link_rate_gbps: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HardwareSample {
    pub elapsed_secs: f64,
    pub label: String,
    pub vega_dies: Vec<VegaDieTelemetry>,
}

fn parse_u64_field(perf: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"=");
    let pos = perf.find(&needle)?;
    let rest = &perf[pos + needle.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

fn parse_u64_prop_line(block: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\" = ");
    let pos = block.find(&needle)?;
    let rest = &block[pos + needle.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

fn parse_hex_data_prop(block: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\" = <");
    let pos = block.find(&needle)?;
    let rest = &block[pos + needle.len()..];
    let end = rest.find('>')?;
    let hex = rest[..end].trim();
    if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("0x{}", hex.to_ascii_lowercase()))
}

fn parse_hex_id_from_header(line: &str) -> Option<u64> {
    let needle = ", id 0x";
    let pos = line.find(needle)?;
    let rest = &line[pos + needle.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    u64::from_str_radix(&rest[..end], 16).ok()
}

/// Parse macOS `ioreg -r -d 1 -w 0 -c IOAccelerator` output for all Vega II dies.
/// Deduplicates by `IORegistryEntryID` and sorts ascending so ordering is stable.
pub fn parse_macos_vega_ioreg(text: &str) -> Vec<VegaDieTelemetry> {
    let mut dies = Vec::new();
    let mut seen_ids = Vec::new();

    for block in text.split("+-o ").skip(1) {
        if !block.contains("AMDVega20GraphicsAccelerator") {
            continue;
        }
        let header = block.lines().next().unwrap_or("");
        let Some(reg_id) = parse_hex_id_from_header(header) else {
            continue;
        };
        if seen_ids.contains(&reg_id) {
            continue;
        }
        seen_ids.push(reg_id);

        // Extract `"PerformanceStatistics" = { ... }` (excluding PerformanceStatisticsAccum).
        let perf = block
            .find("\"PerformanceStatistics\" = {")
            .and_then(|start| {
                let sub = &block[start..];
                let end = sub.find('}')?;
                Some(&sub[..end])
            })
            .unwrap_or("");

        dies.push(VegaDieTelemetry {
            registry_id_dec: reg_id,
            registry_id_hex: format!("0x{reg_id:016x}"),
            device_utilization_pct: parse_u64_field(perf, "Device Utilization %"),
            gpu_activity_pct: parse_u64_field(perf, "GPU Activity(%)"),
            in_use_vram_bytes: parse_u64_field(perf, "inUseVidMemoryBytes"),
            vram_free_bytes: parse_u64_field(perf, "vramFreeBytes"),
            orphaned_reusable_vram_bytes: parse_u64_field(perf, "orphanedReusableVidMemoryBytes"),
            core_clock_mhz: parse_u64_field(perf, "Core Clock(MHz)"),
            mem_clock_mhz: parse_u64_field(perf, "Memory Clock(MHz)"),
            total_power_w: parse_u64_field(perf, "Total Power(W)"),
            temperature_c: parse_u64_field(perf, "Temperature(C)"),
        });
    }

    dies.sort_by_key(|d| d.registry_id_dec);
    dies
}

/// Parse macOS `ioreg -r -l -w 0 -n GFX0` output for XGMI hive topology on Vega II Duo modules.
pub fn parse_macos_xgmi_hives(text: &str) -> Vec<VegaHiveInfo> {
    let mut hives = Vec::new();
    let mut seen_ids = Vec::new();

    for block in text.split("+-o GFX0@0").skip(1) {
        let header = block.lines().next().unwrap_or("");
        let Some(reg_id) = parse_hex_id_from_header(header) else {
            continue;
        };
        if seen_ids.contains(&reg_id) {
            continue;
        }
        let xgmi_hive_id_hex = parse_hex_data_prop(block, "XGMI_HiveID");
        let xgmi_hive_size = parse_u64_prop_line(block, "XGMI_HiveSize");
        let vram_base_hex = parse_hex_data_prop(block, "ATY,vram_base");
        let inter_gpu_max_link_rate_gbps =
            parse_u64_prop_line(block, "ATY,InterGpu_MaxLinkRateGbps");

        if xgmi_hive_id_hex.is_none() && vram_base_hex.is_none() {
            continue;
        }
        seen_ids.push(reg_id);

        hives.push(VegaHiveInfo {
            pci_registry_id_dec: reg_id,
            pci_registry_id_hex: format!("0x{reg_id:016x}"),
            xgmi_hive_id_hex,
            xgmi_hive_size,
            vram_base_hex,
            inter_gpu_max_link_rate_gbps,
        });
    }

    hives.sort_by_key(|h| h.pci_registry_id_dec);
    hives
}

/// Query macOS IORegistry (`ioreg -r -d 1 -w 0 -c IOAccelerator`) for all Vega II dies.
#[cfg(target_os = "macos")]
pub fn query_macos_vega_telemetry() -> Vec<VegaDieTelemetry> {
    let Ok(output) = Command::new("ioreg")
        .args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_macos_vega_ioreg(&text)
}

#[cfg(not(target_os = "macos"))]
pub fn query_macos_vega_telemetry() -> Vec<VegaDieTelemetry> {
    Vec::new()
}

/// Query macOS IORegistry (`ioreg -r -l -w 0 -n GFX0`) for Vega II Duo XGMI hive pairs.
#[cfg(target_os = "macos")]
pub fn query_macos_xgmi_hives() -> Vec<VegaHiveInfo> {
    let Ok(output) = Command::new("ioreg")
        .args(["-r", "-l", "-w", "0", "-n", "GFX0"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_macos_xgmi_hives(&text)
}

#[cfg(not(target_os = "macos"))]
pub fn query_macos_xgmi_hives() -> Vec<VegaHiveInfo> {
    Vec::new()
}

/// Lightweight background sampler polling `ioreg` periodically during GPU execution to
/// corroborate which Vega II die shows utilization/VRAM deltas while other dies stay idle.
pub struct BackgroundVegaSampler {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Vec<HardwareSample>>>,
}

impl BackgroundVegaSampler {
    pub fn start(interval: Duration) -> Self {
        Self::start_after_delay(Duration::ZERO, interval)
    }

    /// Start background `ioreg` polling after an initial delay so post-sync idle gaps at
    /// `t = 0` do not contaminate steady-state GPU utilization averages.
    pub fn start_after_delay(initial_delay: Duration, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let t0 = Instant::now();
        let handle = thread::spawn(move || {
            let mut samples = Vec::new();
            let tick = Duration::from_millis(25);
            if !initial_delay.is_zero() {
                let delay_start = Instant::now();
                while delay_start.elapsed() < initial_delay && !stop_clone.load(Ordering::Relaxed) {
                    let rem = initial_delay.saturating_sub(delay_start.elapsed());
                    thread::sleep(rem.min(tick));
                }
            }
            while !stop_clone.load(Ordering::Relaxed) {
                let dies = query_macos_vega_telemetry();
                samples.push(HardwareSample {
                    elapsed_secs: t0.elapsed().as_secs_f64(),
                    label: "bg_poll".to_string(),
                    vega_dies: dies,
                });
                let wait_start = Instant::now();
                while wait_start.elapsed() < interval && !stop_clone.load(Ordering::Relaxed) {
                    let rem = interval.saturating_sub(wait_start.elapsed());
                    thread::sleep(rem.min(tick));
                }
            }
            if samples.is_empty() {
                let dies = query_macos_vega_telemetry();
                samples.push(HardwareSample {
                    elapsed_secs: t0.elapsed().as_secs_f64(),
                    label: "bg_poll_fallback".to_string(),
                    vega_dies: dies,
                });
            }
            samples
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }

    pub fn stop_and_collect(mut self) -> Vec<HardwareSample> {
        self.stop.store(true, Ordering::Relaxed);
        self.handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default()
    }
}
