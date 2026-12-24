//! Where a training step's time goes at the reference size: `cargo run --release --example profile`.
use chakaso_core::{Batch, Decoder, DecoderConfig, Weights};
use chakaso_kernels::Mat;
use std::time::Instant;

fn time<F: FnMut()>(label: &str, reps: usize, mut f: F) -> f64 {
    f();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    let s = t.elapsed().as_secs_f64() / reps as f64;
    println!("{label:<44} {:>9.2} ms", s * 1e3);
    s
}

fn main() {
    let c = DecoderConfig::reference();
    let (b, t, d, ff, v) = (8usize, 256usize, 256usize, 640usize, 4096usize);
    let rows = b * t;
    let m = Decoder::new(c.clone(), 1).unwrap();
    let ids: Vec<u32> = (0..rows).map(|i| ((i * 2654435761) % v) as u32).collect();
    let tg: Vec<i64> = ids.iter().map(|&x| ((x as usize + 1) % v) as i64).collect();
    let batch = Batch { input_ids: &ids, targets: &tg, segments: None, batch: b, length: t };
    let mut g = Weights::zeros(&c);
    time("forward (evaluate)", 3, || {
        m.evaluate(&batch).unwrap();
    });
    time("forward + backward", 3, || {
        m.forward_backward(&batch, &mut g, 1.0).unwrap();
    });
    let x = vec![0.1f32; rows * ff];
    let w = vec![0.1f32; v * d];
    let mut out = vec![0.0f32; rows * v];
    time("x W^T   2048x256 . 256x256", 10, || {
        chakaso_core::par::matmul(rows, d, d, 1.0, Mat::n(&x, d), Mat::t(&w, d), 0.0, &mut out, d)
    });
    time("dy W    2048x256 . 256x256", 10, || {
        chakaso_core::par::matmul(rows, d, d, 1.0, Mat::n(&x, d), Mat::n(&w, d), 0.0, &mut out, d)
    });
    time("dy^T x  256x2048 . 2048x256 (dW)", 10, || {
        chakaso_core::par::matmul(d, d, rows, 1.0, Mat::t(&x, d), Mat::n(&x, d), 1.0, &mut out, d)
    });
    time("head x W^T 2048x256 . 256x4096", 5, || {
        chakaso_core::par::matmul(rows, v, d, 1.0, Mat::n(&x, d), Mat::t(&w, d), 0.0, &mut out, v)
    });
    time("head dW 4096x2048 . 2048x256", 5, || {
        chakaso_core::par::matmul(v, d, rows, 1.0, Mat::t(&out, v), Mat::n(&x, d), 1.0, &mut w.clone(), d)
    });
    let mut lg = vec![0.01f32; rows * v];
    let mut losses = vec![0.0f32; rows];
    time("cross entropy (1 thread)", 3, || chakaso_kernels::cross_entropy(&mut lg, &tg, &mut losses, v, -100, 1.0));
    let q = vec![0.1f32; rows * d];
    let mut att = vec![0.0f32; rows * d];
    let mut probs = vec![0.0f32; t * t];
    let mut dq = vec![0.0f32; rows * d];
    let mut dk = vec![0.0f32; rows * d];
    let mut dv = vec![0.0f32; rows * d];
    let f = time("attention fwd, one head (1 thread)", 20, || unsafe {
        chakaso_kernels::attention_forward_raw(
            q.as_ptr(),
            d,
            q.as_ptr(),
            q.as_ptr(),
            d,
            att.as_mut_ptr(),
            d,
            probs.as_mut_ptr(),
            std::ptr::null(),
            t,
            32,
            0.17,
        )
    });
    let bk = time("attention bwd, one head (1 thread)", 20, || unsafe {
        chakaso_kernels::attention_backward_raw(
            q.as_ptr(),
            d,
            q.as_ptr(),
            q.as_ptr(),
            d,
            probs.as_ptr(),
            q.as_ptr(),
            d,
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            t,
            32,
            0.17,
        )
    });
    println!("=> attention per step (4 layers x 64 heads / 4 threads): {:.1} ms", (f + bk) * 4.0 * 64.0 / 4.0 * 1e3);
}
