//! The memory planner: what a configuration needs, and what one memory part could hold and stream.
//!
//! Decode at batch size 1 reads every weight and every cached key/value once per token, so the ceiling on
//! tokens per second is `bandwidth / (weight bytes + KV bytes at that context)`. That ceiling ignores
//! compute, refresh, bank conflicts and controller efficiency — real parts reach some fraction of it — so it
//! is a planning bound, not a prediction. Part figures are in docs/v2/hardware-memory-plan.md with their
//! sources; `confirmed = false` marks a figure that is a vendor preview or not found in a primary source.

use chakaso_core::DecoderConfig;

pub struct Part {
    pub name: &'static str,
    pub capacity_gib: f64,
    pub bandwidth_gbs: f64,
    pub confirmed: bool,
}

pub const PARTS: &[Part] = &[
    Part {
        name: "SK hynix HBM3E 12-Hi stack (1024-bit, 9.6 Gb/s)",
        capacity_gib: 36.0,
        bandwidth_gbs: 1228.8,
        confirmed: true,
    },
    Part {
        name: "SK hynix HBM4 12-Hi stack (2048-bit, 8 Gb/s JEDEC)",
        capacity_gib: 36.0,
        bandwidth_gbs: 2048.0,
        confirmed: true,
    },
    Part {
        name: "SK hynix HBM4E 12-Hi sample (2048-bit, 16 Gb/s)",
        capacity_gib: 48.0,
        bandwidth_gbs: 4096.0,
        confirmed: false,
    },
    Part {
        name: "SK hynix GDDR6-AiM chip (x32, 16 Gb/s, PIM)",
        capacity_gib: 1.0,
        bandwidth_gbs: 64.0,
        confirmed: true,
    },
    Part {
        name: "SK hynix LPDDR5T package (x64, 9.6 Gb/s)",
        capacity_gib: 16.0,
        bandwidth_gbs: 76.8,
        confirmed: false,
    },
    Part { name: "SK hynix CXL CMM-DDR5 module", capacity_gib: 128.0, bandwidth_gbs: 64.0, confirmed: false },
];

pub fn print(c: &DecoderConfig, context: usize, batch: usize) {
    let weights = c.parameter_count() as f64;
    println!(
        "configuration: {} parameters, {} layers, {} heads / {} kv heads, head width {}",
        c.parameter_count(),
        c.num_layers,
        c.num_heads,
        c.kv_heads(),
        c.head_dim()
    );
    println!("context {context}, batch {batch}\n");
    println!("{:<10} {:>14} {:>16} {:>18}", "dtype", "weights", "KV per token", "KV at context x batch");
    let rows = [("f32", 4.0, 4.0), ("bf16", 2.0, 2.0), ("int8 kv", 4.0, 1.0 + 8.0 / c.head_dim() as f64)];
    for (name, wb, kb) in rows {
        let kv_tok = c.kv_bytes_per_token(kb);
        println!(
            "{:<10} {:>11.2} MiB {:>12.1} KiB {:>15.2} MiB",
            name,
            weights * wb / 1048576.0,
            kv_tok / 1024.0,
            kv_tok * (context * batch) as f64 / 1048576.0
        );
    }
    println!("\nbandwidth ceiling for batch-1 decode at the full context (weights f32, KV int8):");
    let per_token = weights * 4.0 + c.kv_bytes_per_token(1.0 + 8.0 / c.head_dim() as f64) * context as f64;
    let kv_seq = c.kv_bytes_per_token(1.0 + 8.0 / c.head_dim() as f64) * context as f64;
    println!("{:<52} {:>9} {:>10} {:>14} {:>9}", "part", "GiB", "GB/s", "tok/s ceiling", "seqs fit");
    for p in PARTS {
        let tps = p.bandwidth_gbs * 1e9 / per_token;
        let fit = ((p.capacity_gib * 1073741824.0 - weights * 4.0) / kv_seq).max(0.0);
        println!(
            "{:<52} {:>9.1} {:>10.1} {:>14.0} {:>9.0}{}",
            p.name,
            p.capacity_gib,
            p.bandwidth_gbs,
            tps,
            fit,
            if p.confirmed { "" } else { "  (unconfirmed figure)" }
        );
    }
}
