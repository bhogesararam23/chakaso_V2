//! Hardware: what this host can run, what other devices offer, and what a configuration needs from them.
//!
//! * [`detect_host`] reports the CPU's vector and matrix extensions straight from CPUID (x86-64) or the OS
//!   feature registers (AArch64), the core count, memory, and the GEMM build the kernels selected.
//! * [`Catalog`] is `configs/hardware/devices.json`: GPUs, accelerators, SoCs, server CPUs and memory parts
//!   with sourced peak figures (docs/v2/hardware-targets.md). It is compiled in, and a caller can load another.
//! * [`roofline`] bounds decode and prefill on a device from bytes moved and arithmetic done per step. It is a
//!   ceiling for planning: it ignores kernel efficiency, launch overhead, interconnect and scheduling.

use serde::{Deserialize, Serialize};

use crate::config::DecoderConfig;
use crate::error::{CoreError, Result};

/// The catalog as committed, compiled into the binary.
pub const BUILTIN_CATALOG: &str = include_str!("../../../../configs/hardware/devices.json");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Device {
    pub id: String,
    pub vendor: String,
    pub kind: String,
    pub name: String,
    pub memory_gib: f64,
    pub bandwidth_gbs: f64,
    pub dense_bf16_tflops: Option<f64>,
    pub dense_fp8_tflops: Option<f64>,
    pub matrix_unit: Option<String>,
    pub programming: Option<String>,
    pub confirmed: bool,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub sources: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Catalog {
    pub schema: String,
    #[serde(default)]
    pub about: String,
    pub devices: Vec<Device>,
}

impl Catalog {
    pub fn builtin() -> Self {
        Self::from_json(BUILTIN_CATALOG).expect("the committed catalog parses")
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let c: Self = serde_json::from_str(text).map_err(|e| CoreError::Config(format!("hardware catalog: {e}")))?;
        if c.schema != "chakaso-hardware-catalog/1" {
            return Err(CoreError::Config(format!("unknown hardware catalog schema {:?}", c.schema)));
        }
        let mut seen = std::collections::HashSet::new();
        for d in &c.devices {
            if !seen.insert(d.id.as_str()) {
                return Err(CoreError::Config(format!("device id {} appears twice", d.id)));
            }
            if !(d.memory_gib > 0.0 && d.bandwidth_gbs > 0.0) {
                return Err(CoreError::Config(format!("{}: memory and bandwidth must be positive", d.id)));
            }
            if d.confirmed && d.sources.is_empty() {
                return Err(CoreError::Config(format!("{}: a confirmed figure needs a source", d.id)));
            }
        }
        Ok(c)
    }

    pub fn find(&self, id: &str) -> Option<&Device> {
        self.devices.iter().find(|d| d.id == id)
    }
}

/// Bytes per stored value for the planner's precision choices.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Precision {
    pub weight_bytes: f64,
    /// Per cached value, including the int8 scale's share when quantized.
    pub kv_bytes: f64,
}

impl Precision {
    pub fn parse(weights: &str, kv: &str, head_dim: usize) -> Result<Self> {
        let w = match weights {
            "f32" => 4.0,
            "bf16" | "f16" => 2.0,
            "fp8" | "int8" => 1.0,
            other => {
                return Err(CoreError::Config(format!("unknown weight precision {other:?} (f32, bf16, fp8, int8)")))
            }
        };
        let k = match kv {
            "f32" => 4.0,
            "bf16" | "f16" => 2.0,
            // one f32 scale per (position, head) row, as kvcache.rs stores it
            "int8" => 1.0 + 4.0 / head_dim as f64,
            other => return Err(CoreError::Config(format!("unknown kv precision {other:?} (f32, bf16, int8)"))),
        };
        Ok(Self { weight_bytes: w, kv_bytes: k })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Roofline {
    pub device: String,
    pub weight_bytes: f64,
    pub kv_bytes_per_sequence: f64,
    /// How many sequences of `context` positions fit beside the weights.
    pub sequences_fit: f64,
    pub fits: bool,
    /// Aggregate decode tokens/s across the batch, the lower of the bandwidth and compute bounds.
    pub decode_tokens_per_second: f64,
    /// "bandwidth" or "compute": which bound set the decode ceiling.
    pub decode_bound: &'static str,
    /// Prefill tokens/s if compute-bound, when the device lists a dense BF16 rate.
    pub prefill_tokens_per_second: Option<f64>,
}

/// Multiply-adds x 2 per generated token at position `context`: every weight once, plus attention scores and
/// the weighted sum over the cache (`4 * layers * context * d_model`).
pub fn flops_per_token(c: &DecoderConfig, context: usize) -> f64 {
    2.0 * c.parameter_count() as f64 + 4.0 * c.num_layers as f64 * context as f64 * c.d_model as f64
}

pub fn roofline(c: &DecoderConfig, d: &Device, context: usize, batch: usize, p: Precision) -> Roofline {
    let weights = c.parameter_count() as f64 * p.weight_bytes;
    let kv_seq = c.kv_bytes_per_token(p.kv_bytes) * context as f64;
    let capacity = d.memory_gib * 1024f64.powi(3);
    let sequences_fit = ((capacity - weights) / kv_seq).max(0.0);
    let bytes_per_step = weights + kv_seq * batch as f64;
    let bandwidth_time = bytes_per_step / (d.bandwidth_gbs * 1e9);
    let flops_step = flops_per_token(c, context) * batch as f64;
    let compute_time = d.dense_bf16_tflops.map(|t| flops_step / (t * 1e12)).unwrap_or(0.0);
    let (time, bound) =
        if compute_time > bandwidth_time { (compute_time, "compute") } else { (bandwidth_time, "bandwidth") };
    Roofline {
        device: d.id.clone(),
        weight_bytes: weights,
        kv_bytes_per_sequence: kv_seq,
        sequences_fit,
        fits: weights + kv_seq * batch as f64 <= capacity,
        decode_tokens_per_second: batch as f64 / time,
        decode_bound: bound,
        prefill_tokens_per_second: d.dense_bf16_tflops.map(|t| t * 1e12 / flops_per_token(c, context / 2)),
    }
}

/// What this machine is, as the kernels see it.
#[derive(Clone, Debug, Serialize)]
pub struct HostInfo {
    pub os: &'static str,
    pub arch: &'static str,
    pub cpu_vendor: Option<String>,
    pub cpu_brand: Option<String>,
    pub logical_cores: usize,
    pub memory_gib: Option<f64>,
    /// Extensions the CPU reports. On x86-64 AMX also needs the OS to grant tile state (Linux 5.16+).
    pub features: Vec<&'static str>,
    pub gemm_isa: String,
    /// Whether the AMX-BF16 GEMM can run: the CPU has it and the OS granted tile state (ADR-0059).
    pub bf16_amx_available: bool,
    /// The precision matrix multiplies currently use: "fp32" or "bf16-amx".
    pub gemm_precision: String,
    pub kernels: String,
}

pub fn detect_host() -> HostInfo {
    let (cpu_vendor, cpu_brand, features) = cpu_features();
    HostInfo {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_vendor,
        cpu_brand,
        logical_cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        memory_gib: memory_gib(),
        features,
        gemm_isa: chakaso_kernels::gemm_isa(),
        bf16_amx_available: chakaso_kernels::bf16_amx_available(),
        gemm_precision: chakaso_kernels::gemm_precision(),
        kernels: chakaso_kernels::build_info(),
    }
}

fn memory_gib() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib / 1024.0 / 1024.0)
}

#[cfg(target_arch = "x86_64")]
// CPUID is an `unsafe fn` on older toolchains and safe on newer ones; the blocks are needed on the former.
#[allow(unused_unsafe)]
fn cpu_features() -> (Option<String>, Option<String>, Vec<&'static str>) {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: CPUID exists on every x86-64 processor; leaves past the reported maximum are not queried.
    let leaf0 = unsafe { __cpuid(0) };
    let vendor: Vec<u8> = [leaf0.ebx, leaf0.edx, leaf0.ecx].iter().flat_map(|r| r.to_le_bytes()).collect();
    let max_ext = unsafe { __cpuid(0x8000_0000) }.eax;
    let brand = (max_ext >= 0x8000_0004).then(|| {
        let bytes: Vec<u8> = (0x8000_0002u32..=0x8000_0004)
            .flat_map(|l| {
                let r = unsafe { __cpuid(l) };
                [r.eax, r.ebx, r.ecx, r.edx].into_iter().flat_map(|x| x.to_le_bytes())
            })
            .collect();
        String::from_utf8_lossy(&bytes).trim_matches(char::from(0)).trim().to_string()
    });
    let mut f = Vec::new();
    for (name, on) in [
        ("sse4.2", is_x86_feature_detected!("sse4.2")),
        ("avx", is_x86_feature_detected!("avx")),
        ("avx2", is_x86_feature_detected!("avx2")),
        ("fma", is_x86_feature_detected!("fma")),
        ("f16c", is_x86_feature_detected!("f16c")),
        ("avx512f", is_x86_feature_detected!("avx512f")),
        ("avx512bw", is_x86_feature_detected!("avx512bw")),
        ("avx512vl", is_x86_feature_detected!("avx512vl")),
        ("avx512dq", is_x86_feature_detected!("avx512dq")),
        ("avx512vnni", is_x86_feature_detected!("avx512vnni")),
    ] {
        if on {
            f.push(name);
        }
    }
    if leaf0.eax >= 7 {
        let l7 = unsafe { __cpuid_count(7, 0) };
        let l7s1 = unsafe { __cpuid_count(7, 1) };
        for (name, on) in [
            ("avx512bf16", l7s1.eax & (1 << 5) != 0),
            ("avx512fp16", l7.edx & (1 << 23) != 0),
            ("amx-bf16", l7.edx & (1 << 22) != 0),
            ("amx-tile", l7.edx & (1 << 24) != 0),
            ("amx-int8", l7.edx & (1 << 25) != 0),
            ("amx-fp16", l7s1.eax & (1 << 21) != 0),
            ("avx-vnni", l7s1.eax & (1 << 4) != 0),
        ] {
            if on {
                f.push(name);
            }
        }
    }
    (Some(String::from_utf8_lossy(&vendor).into_owned()), brand, f)
}

#[cfg(target_arch = "aarch64")]
fn cpu_features() -> (Option<String>, Option<String>, Vec<&'static str>) {
    use std::arch::is_aarch64_feature_detected as has;
    let mut f = Vec::new();
    for (name, on) in [
        ("neon", has!("neon")),
        ("fp16", has!("fp16")),
        ("dotprod", has!("dotprod")),
        ("bf16", has!("bf16")),
        ("i8mm", has!("i8mm")),
        ("sve", has!("sve")),
        ("sve2", has!("sve2")),
    ] {
        if on {
            f.push(name);
        }
    }
    (None, None, f)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn cpu_features() -> (Option<String>, Option<String>, Vec<&'static str>) {
    (None, None, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_committed_catalog_is_valid_and_complete_enough_to_plan_with() {
        let c = Catalog::builtin();
        for id in ["nvidia-h100-sxm", "amd-mi300x", "intel-xeon-6980p", "apple-m4-max", "skhynix-hbm3e-12hi"] {
            assert!(c.find(id).is_some(), "{id}");
        }
        assert!(Catalog::from_json(&BUILTIN_CATALOG.replace("chakaso-hardware-catalog/1", "x")).is_err());
    }

    #[test]
    fn roofline_is_bandwidth_bound_at_batch_one_and_compute_bound_at_large_batch() {
        let c = DecoderConfig {
            context_length: 8192,
            d_model: 2048,
            num_layers: 24,
            num_heads: 16,
            feedforward_dim: 5632,
            vocab_size: 32000,
            num_kv_heads: Some(4),
            ..DecoderConfig::reference()
        };
        let catalog = Catalog::builtin();
        let h100 = catalog.find("nvidia-h100-sxm").unwrap();
        let p = Precision::parse("bf16", "int8", c.head_dim()).unwrap();
        let one = roofline(&c, h100, 2048, 1, p);
        assert_eq!(one.decode_bound, "bandwidth");
        // bandwidth bound: 3.35e12 B/s over ~1.74 GB of weights + KV is ~1,900 tok/s
        assert!(
            one.decode_tokens_per_second > 1500.0 && one.decode_tokens_per_second < 2100.0,
            "{}",
            one.decode_tokens_per_second
        );
        assert!(one.weight_bytes > one.kv_bytes_per_sequence, "at batch 1 the weights dominate the bytes read");
        // Long context, large batch: ~53 GB of int8 cache per step, so the cache, not compute, sets the pace.
        let long = roofline(&c, h100, 2048, 1024, p);
        assert_eq!(long.decode_bound, "bandwidth");
        assert!(long.kv_bytes_per_sequence * 1024.0 > 20.0 * long.weight_bytes);
        // Short context, large batch: weights are read once for 4,096 tokens and arithmetic takes over.
        let short = roofline(&c, h100, 128, 4096, p);
        assert_eq!(short.decode_bound, "compute");
    }

    #[test]
    fn host_detection_reports_the_selected_gemm_build() {
        let h = detect_host();
        assert!(h.logical_cores >= 1);
        assert!(["avx512", "avx2", "generic"].contains(&h.gemm_isa.as_str()));
        #[cfg(target_arch = "x86_64")]
        if h.gemm_isa == "avx512" {
            assert!(h.features.contains(&"avx512f"));
        }
    }
}
