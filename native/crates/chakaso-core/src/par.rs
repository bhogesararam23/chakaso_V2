//! Where work is split across cores. Every C++ kernel is single-threaded; this module decides the tiles.
//!
//! Splitting is by output rows when there are enough of them, and by output columns otherwise (a decode
//! step is a 1 x d activation against a d x n weight, so only the column split has any parallelism).
//! A matrix multiply below [`PARALLEL_FLOPS`] runs on the calling thread: the scheduling overhead would
//! cost more than it saves.

use chakaso_kernels::{amx_eligible, bf16_active, gemm, gemm_raw, AmxPackedB, Mat};
use rayon::prelude::*;

/// Below this many multiply-adds a GEMM is not worth distributing.
pub const PARALLEL_FLOPS: usize = 1 << 17;
const ROW_TILE: usize = 6;
const COL_TILE: usize = 64;

#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// # Safety
    /// The caller guarantees the offset is in bounds and concurrent users touch disjoint elements.
    pub unsafe fn at(self, offset: usize) -> *mut T {
        unsafe { self.0.add(offset) }
    }
}

/// `C[m,n] = alpha * op(A) op(B) + beta * C`, distributed over the rayon pool.
#[allow(clippy::too_many_arguments)]
pub fn matmul(m: usize, n: usize, k: usize, alpha: f32, a: Mat, b: Mat, beta: f32, c: &mut [f32], ldc: usize) {
    let threads = rayon::current_num_threads();
    if bf16_active() && amx_eligible(m, n, k) && m * n * k >= PARALLEL_FLOPS {
        matmul_amx(m, n, k, alpha, a, b, beta, c, ldc, threads);
        return;
    }
    if threads <= 1 || m * n * k < PARALLEL_FLOPS {
        gemm(m, n, k, alpha, a, b, beta, c, ldc);
        return;
    }
    if m >= threads * ROW_TILE * 2 {
        let chunks = threads * 2;
        let rows = m.div_ceil(chunks).div_ceil(ROW_TILE) * ROW_TILE;
        c[..(m - 1) * ldc + n].par_chunks_mut(rows * ldc).enumerate().for_each(|(i, cc)| {
            let r0 = i * rows;
            let mr = rows.min(m - r0);
            let a_sub =
                if a.trans { Mat { data: &a.data[r0..], ..a } } else { Mat { data: &a.data[r0 * a.ld..], ..a } };
            gemm(mr, n, k, alpha, a_sub, b, beta, cc, ldc);
        });
        return;
    }
    // Column split: disjoint column blocks of the same rows, so it needs raw pointers.
    assert!(c.len() >= (m - 1) * ldc + n);
    let cols = n.div_ceil(threads * 2).div_ceil(COL_TILE) * COL_TILE;
    let blocks = n.div_ceil(cols);
    let cptr = SendPtr(c.as_mut_ptr());
    (0..blocks).into_par_iter().for_each(|bi| {
        let j0 = bi * cols;
        let nc = cols.min(n - j0);
        let b_off = if b.trans { j0 * b.ld } else { j0 };
        let b_ptr = b.data[b_off..].as_ptr();
        // SAFETY: each block writes columns j0..j0+nc of every row, disjoint from every other block; the
        // operand extents are the ones `gemm` checks, offset by the block's first column.
        unsafe {
            gemm_raw(a.trans, b.trans, m, nc, k, alpha, a.data.as_ptr(), a.ld, b_ptr, b.ld, beta, cptr.at(j0), ldc);
        }
    });
}

/// The bf16 AMX path (ADR-0059): B is converted and packed once, in parallel over 32-column ranges, and the row
/// blocks then share it. Packing per row block, as a plain `ck_gemm` call does, repeated that conversion once per
/// thread chunk and cost most of AMX's advantage on the output head (docs/v2/PERFORMANCE.md).
#[allow(clippy::too_many_arguments)]
fn matmul_amx(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: Mat,
    b: Mat,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    threads: usize,
) {
    let packed = AmxPackedB::with_shape(n, k);
    let groups = packed.padded_n() / 32;
    let per = groups.div_ceil(threads * 2).max(1) * 32;
    (0..packed.padded_n()).step_by(per).collect::<Vec<_>>().into_par_iter().for_each(|begin| {
        // SAFETY: the ranges [begin, begin + per) are disjoint and start on multiples of 32.
        unsafe { packed.pack_columns_raw(b, begin, begin + per) };
    });
    let rows = m.div_ceil(threads * 2).div_ceil(32).max(1) * 32;
    c[..(m - 1) * ldc + n].par_chunks_mut(rows * ldc).enumerate().for_each(|(i, cc)| {
        let r0 = i * rows;
        let mr = rows.min(m - r0);
        let a_sub = if a.trans { Mat { data: &a.data[r0..], ..a } } else { Mat { data: &a.data[r0 * a.ld..], ..a } };
        packed.gemm(mr, alpha, a_sub, beta, cc, ldc);
    });
}

/// `y[rows, out] = x[rows, in] · W[out, in]^T (+ bias)` — `nn.Linear`.
pub fn linear(x: &[f32], w: &[f32], bias: Option<&[f32]>, y: &mut [f32], rows: usize, inp: usize, out: usize) {
    matmul(rows, out, inp, 1.0, Mat::n(x, inp), Mat::t(w, inp), 0.0, y, out);
    if let Some(b) = bias {
        y.par_chunks_mut(out).for_each(|row| {
            for (v, bb) in row.iter_mut().zip(b) {
                *v += bb;
            }
        });
    }
}

/// Backward of [`linear`]: `dx = dy·W` (overwritten, when asked), `dW += dy^T·x`, `db += Σ dy`.
#[allow(clippy::too_many_arguments)]
pub fn linear_backward(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dx: Option<&mut [f32]>,
    dx_accumulate: bool,
    dw: &mut [f32],
    db: Option<&mut [f32]>,
    rows: usize,
    inp: usize,
    out: usize,
) {
    if let Some(dx) = dx {
        matmul(rows, inp, out, 1.0, Mat::n(dy, out), Mat::n(w, inp), if dx_accumulate { 1.0 } else { 0.0 }, dx, inp);
    }
    matmul(out, inp, rows, 1.0, Mat::t(dy, out), Mat::n(x, inp), 1.0, dw, inp);
    if let Some(db) = db {
        let ones = vec![1.0f32; rows];
        matmul(1, out, rows, 1.0, Mat::n(&ones, rows), Mat::n(dy, out), 1.0, db, out);
    }
}
