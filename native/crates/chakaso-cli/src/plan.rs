//! `chakaso-rs kv-plan`: a configuration's weight and cache bytes, and its roofline on every catalogued device.
//!
//! Decode reads every weight once per step and every cached key/value once per sequence per step; the ceiling
//! is the slower of moving those bytes and doing the arithmetic. These are planning bounds, not predictions:
//! real kernels reach a fraction of either peak. Devices and their sources: configs/hardware/devices.json,
//! docs/v2/hardware-targets.md.

use chakaso_core::hardware::{roofline, Catalog, Precision};
use chakaso_core::DecoderConfig;

pub struct PlanArgs<'a> {
    pub context: usize,
    pub batch: usize,
    pub weights: &'a str,
    pub kv: &'a str,
    pub device: Option<&'a str>,
    pub json: bool,
}

pub fn print(c: &DecoderConfig, catalog: &Catalog, a: &PlanArgs) -> Result<(), Box<dyn std::error::Error>> {
    let p = Precision::parse(a.weights, a.kv, c.head_dim())?;
    let devices: Vec<_> = catalog
        .devices
        .iter()
        .filter(|d| {
            a.device
                .is_none_or(|sel| sel == "all" || d.id == sel || d.kind == sel || d.vendor.eq_ignore_ascii_case(sel))
        })
        .collect();
    if devices.is_empty() {
        return Err(format!("no catalogued device matches {:?}", a.device).into());
    }
    let rows: Vec<_> = devices.iter().map(|d| (d, roofline(c, d, a.context, a.batch, p))).collect();
    if a.json {
        let out: Vec<_> = rows.iter().map(|(d, r)| serde_json::json!({"device": d, "roofline": r})).collect();
        println!(
            "{}",
            serde_json::to_string_pretty(
                &serde_json::json!({"config": c, "context": a.context, "batch": a.batch, "precision": p, "devices": out})
            )?
        );
        return Ok(());
    }
    println!(
        "{} parameters, {} layers, {} heads / {} kv heads of width {}; context {}, batch {}; weights {}, kv {}",
        c.parameter_count(),
        c.num_layers,
        c.num_heads,
        c.kv_heads(),
        c.head_dim(),
        a.context,
        a.batch,
        a.weights,
        a.kv
    );
    let r0 = &rows[0].1;
    println!(
        "weights {:.2} MiB; KV {:.1} KiB per token, {:.2} MiB per sequence, {:.2} MiB for the batch\n",
        r0.weight_bytes / 1048576.0,
        c.kv_bytes_per_token(p.kv_bytes) / 1024.0,
        r0.kv_bytes_per_sequence / 1048576.0,
        r0.kv_bytes_per_sequence * a.batch as f64 / 1048576.0
    );
    println!(
        "{:<56} {:>8} {:>9} {:>5} {:>13} {:>10} {:>12} {:>10}",
        "device", "GiB", "GB/s", "fits", "decode tok/s", "bound", "prefill tok/s", "seqs fit"
    );
    for (d, r) in rows {
        println!(
            "{:<56} {:>8.0} {:>9.0} {:>5} {:>13.0} {:>10} {:>12} {:>10.0}{}",
            d.name,
            d.memory_gib,
            d.bandwidth_gbs,
            if r.fits { "yes" } else { "no" },
            r.decode_tokens_per_second,
            r.decode_bound,
            r.prefill_tokens_per_second.map_or("-".to_string(), |x| format!("{x:.0}")),
            r.sequences_fit,
            if d.confirmed { "" } else { "  (unconfirmed)" }
        );
    }
    println!("\nbounds ignore kernel efficiency; '-' = no dense BF16 figure catalogued; compute uses BF16 even for fp8 weights");
    Ok(())
}
