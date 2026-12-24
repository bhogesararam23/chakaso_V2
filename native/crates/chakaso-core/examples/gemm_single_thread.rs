//! Single-thread GEMM throughput of the C++ micro-kernel: `cargo run --release --example gemm_single_thread`.
use chakaso_kernels::{gemm, Mat};
use std::time::Instant;
fn main() {
    for &(m, n, k, tb) in &[
        (512usize, 512usize, 512usize, false),
        (512, 512, 512, true),
        (2048, 4096, 256, true),
        (256, 256, 2048, false),
    ] {
        let a = vec![0.5f32; m * k];
        let b = vec![0.25f32; n * k];
        let mut c = vec![0.0f32; m * n];
        let bm = if tb { Mat::t(&b, k) } else { Mat::n(&b, n) };
        gemm(m, n, k, 1.0, Mat::n(&a, k), bm, 0.0, &mut c, n);
        let t = Instant::now();
        let reps = 3;
        for _ in 0..reps {
            gemm(m, n, k, 1.0, Mat::n(&a, k), bm, 0.0, &mut c, n);
        }
        println!(
            "{m}x{n}x{k} tb={tb}: {:.1} GFLOPS single thread",
            2.0 * (m * n * k * reps) as f64 / t.elapsed().as_secs_f64() / 1e9
        );
    }
}
