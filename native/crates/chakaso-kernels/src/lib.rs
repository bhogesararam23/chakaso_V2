//! Safe Rust wrappers over the C++ kernels in `cpp/`.
//!
//! Each wrapper checks slice lengths before crossing the FFI boundary, so a shape mistake in the model
//! code panics with a message here and never becomes an out-of-bounds read in C++. The kernels are
//! single-threaded by contract; `chakaso-core::par` is where work is split across cores.

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::CStr;
use std::os::raw::{c_char, c_int};

mod ffi {
    use super::*;
    extern "C" {
        pub fn ck_gemm(
            ta: c_int,
            tb: c_int,
            m: i64,
            n: i64,
            k: i64,
            alpha: f32,
            a: *const f32,
            lda: i64,
            b: *const f32,
            ldb: i64,
            beta: f32,
            c: *mut f32,
            ldc: i64,
        );
        pub fn ck_rmsnorm_forward(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rstd: *mut f32,
            rows: i64,
            d: i64,
            eps: f32,
        );
        pub fn ck_rmsnorm_backward(
            dout: *const f32,
            x: *const f32,
            w: *const f32,
            rstd: *const f32,
            dx: *mut f32,
            dw: *mut f32,
            rows: i64,
            d: i64,
        );
        pub fn ck_gelu_forward(x: *const f32, out: *mut f32, n: i64);
        pub fn ck_gelu_backward(x: *const f32, dout: *const f32, dx: *mut f32, n: i64);
        pub fn ck_rope(
            x: *mut f32,
            positions: *const i64,
            tokens: i64,
            heads: i64,
            head_dim: i64,
            stride: i64,
            theta: f32,
            inverse: c_int,
        );
        pub fn ck_attention_forward(
            q: *const f32,
            q_stride: i64,
            k: *const f32,
            v: *const f32,
            kv_stride: i64,
            out: *mut f32,
            out_stride: i64,
            probs: *mut f32,
            segments: *const i32,
            t: i64,
            hd: i64,
            scale: f32,
        );
        pub fn ck_attention_backward(
            q: *const f32,
            q_stride: i64,
            k: *const f32,
            v: *const f32,
            kv_stride: i64,
            probs: *const f32,
            dout: *const f32,
            dout_stride: i64,
            dq: *mut f32,
            dk: *mut f32,
            dv: *mut f32,
            t: i64,
            hd: i64,
            scale: f32,
        );
        pub fn ck_attention_decode_f32(
            q: *const f32,
            k_blocks: *const *const f32,
            v_blocks: *const *const f32,
            n_tokens: i64,
            block_tokens: i64,
            hd: i64,
            scale: f32,
            out: *mut f32,
        );
        pub fn ck_attention_decode_i8(
            q: *const f32,
            k_blocks: *const *const i8,
            v_blocks: *const *const i8,
            k_scales: *const *const f32,
            v_scales: *const *const f32,
            n_tokens: i64,
            block_tokens: i64,
            hd: i64,
            scale: f32,
            out: *mut f32,
        );
        pub fn ck_quantize_i8(x: *const f32, out: *mut i8, scale: *mut f32, n: i64);
        pub fn ck_cross_entropy(
            logits: *mut f32,
            targets: *const i64,
            losses: *mut f32,
            rows: i64,
            vocab: i64,
            ignore_index: i64,
            grad_scale: f32,
        );
        pub fn ck_log_prob(logits: *const f32, targets: *const i64, out: *mut f32, rows: i64, vocab: i64);
        pub fn ck_adamw(
            param: *mut f32,
            grad: *const f32,
            m: *mut f32,
            v: *mut f32,
            n: i64,
            lr: f32,
            beta1: f32,
            beta2: f32,
            eps: f32,
            weight_decay: f32,
            step: i64,
        );
        pub fn ck_sum_squares(x: *const f32, n: i64) -> f64;
        pub fn ck_axpy(out: *mut f32, x: *const f32, alpha: f32, n: i64);
        pub fn ck_build_info() -> *const c_char;
        pub fn ck_gemm_isa() -> *const c_char;
        pub fn ck_gemm_set_isa(name: *const c_char) -> c_int;
        pub fn ck_gemm_set_precision(name: *const c_char) -> c_int;
        pub fn ck_gemm_precision() -> *const c_char;
        pub fn ck_bf16_amx_available() -> c_int;
        pub fn ck_gemm_bf16_active() -> c_int;
    }
    #[cfg(chakaso_amx)]
    extern "C" {
        pub fn ck_amx_packed_b_len(n: i64, k: i64) -> i64;
        pub fn ck_amx_pack_b(tb: c_int, n: i64, k: i64, b: *const f32, ldb: i64, out: *mut u16, begin: i64, end: i64);
        pub fn ck_gemm_amx_bf16_packed(
            ta: c_int,
            m: i64,
            n: i64,
            k: i64,
            alpha: f32,
            a: *const f32,
            lda: i64,
            bp: *const u16,
            beta: f32,
            c: *mut f32,
            ldc: i64,
        );
    }
}

/// Largest head width the decode kernels' stack accumulator holds.
pub const MAX_HEAD_DIM: usize = 512;

/// A matrix operand as stored: a slice, its row stride, and whether the kernel reads it transposed.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [f32],
    pub ld: usize,
    pub trans: bool,
}

impl<'a> Mat<'a> {
    pub fn n(data: &'a [f32], ld: usize) -> Self {
        Self { data, ld, trans: false }
    }
    pub fn t(data: &'a [f32], ld: usize) -> Self {
        Self { data, ld, trans: true }
    }
}

fn need(len: usize, rows: usize, cols: usize, ld: usize, what: &str) {
    if rows == 0 || cols == 0 {
        return;
    }
    let required = (rows - 1) * ld + cols;
    assert!(len >= required, "{what}: slice of {len} floats cannot hold {rows}x{cols} at stride {ld}");
}

/// `C[m,n] = alpha * op(A) * op(B) + beta * C` (row-major, C row stride `ldc`).
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, n: usize, k: usize, alpha: f32, a: Mat, b: Mat, beta: f32, c: &mut [f32], ldc: usize) {
    if a.trans {
        need(a.data.len(), k, m, a.ld, "gemm A^T")
    } else {
        need(a.data.len(), m, k, a.ld, "gemm A")
    }
    if b.trans {
        need(b.data.len(), n, k, b.ld, "gemm B^T")
    } else {
        need(b.data.len(), k, n, b.ld, "gemm B")
    }
    need(c.len(), m, n, ldc, "gemm C");
    // SAFETY: bounds checked above; the kernel reads/writes only inside those extents.
    unsafe {
        ffi::ck_gemm(
            a.trans as c_int,
            b.trans as c_int,
            m as i64,
            n as i64,
            k as i64,
            alpha,
            a.data.as_ptr(),
            a.ld as i64,
            b.data.as_ptr(),
            b.ld as i64,
            beta,
            c.as_mut_ptr(),
            ldc as i64,
        )
    }
}

/// # Safety
/// The raw form of [`gemm`] for callers that split one output matrix across threads by column blocks:
/// every pointer must address the extents `gemm` would check, and concurrent calls must write disjoint
/// parts of `c`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_raw(
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    beta: f32,
    c: *mut f32,
    ldc: usize,
) {
    unsafe {
        ffi::ck_gemm(
            ta as c_int,
            tb as c_int,
            m as i64,
            n as i64,
            k as i64,
            alpha,
            a,
            lda as i64,
            b,
            ldb as i64,
            beta,
            c,
            ldc as i64,
        )
    }
}

pub fn rmsnorm_forward(x: &[f32], w: &[f32], out: &mut [f32], rstd: &mut [f32], d: usize, eps: f32) {
    let rows = x.len() / d;
    assert!(x.len() == rows * d && out.len() == x.len() && w.len() == d && rstd.len() >= rows);
    unsafe {
        ffi::ck_rmsnorm_forward(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), rstd.as_mut_ptr(), rows as i64, d as i64, eps)
    }
}

pub fn rmsnorm_backward(
    dout: &[f32],
    x: &[f32],
    w: &[f32],
    rstd: &[f32],
    dx: &mut [f32],
    dw: Option<&mut [f32]>,
    d: usize,
) {
    let rows = x.len() / d;
    assert!(dout.len() == x.len() && dx.len() == x.len() && w.len() == d && rstd.len() >= rows);
    let dw_ptr = match dw {
        Some(s) => {
            assert!(s.len() == d);
            s.as_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        ffi::ck_rmsnorm_backward(
            dout.as_ptr(),
            x.as_ptr(),
            w.as_ptr(),
            rstd.as_ptr(),
            dx.as_mut_ptr(),
            dw_ptr,
            rows as i64,
            d as i64,
        )
    }
}

pub fn gelu_forward(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    unsafe { ffi::ck_gelu_forward(x.as_ptr(), out.as_mut_ptr(), x.len() as i64) }
}

pub fn gelu_backward(x: &[f32], dout: &[f32], dx: &mut [f32]) {
    assert!(x.len() == dout.len() && dx.len() == x.len());
    unsafe { ffi::ck_gelu_backward(x.as_ptr(), dout.as_ptr(), dx.as_mut_ptr(), x.len() as i64) }
}

/// Rotary rotation in place over `positions.len()` rows of `heads * head_dim` values at row stride `stride`.
pub fn rope(x: &mut [f32], positions: &[i64], heads: usize, head_dim: usize, stride: usize, theta: f32, inverse: bool) {
    assert!(head_dim % 2 == 0 && head_dim / 2 <= MAX_HEAD_DIM && heads * head_dim <= stride);
    need(x.len(), positions.len(), heads * head_dim, stride, "rope");
    unsafe {
        ffi::ck_rope(
            x.as_mut_ptr(),
            positions.as_ptr(),
            positions.len() as i64,
            heads as i64,
            head_dim as i64,
            stride as i64,
            theta,
            inverse as c_int,
        )
    }
}

/// Strided view of one head inside a `[T][heads*hd]` activation.
#[derive(Clone, Copy)]
pub struct HeadView {
    pub offset: usize,
    pub stride: usize,
}

/// # Safety
/// Pointers must address `t` rows of `hd` floats at the given strides, `probs` `t*t` floats, and
/// `segments` (when non-null) `t` values. Used by `chakaso-core::attention`, which derives every pointer
/// from a bounds-checked slice and gives each concurrent call disjoint output rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_forward_raw(
    q: *const f32,
    q_stride: usize,
    k: *const f32,
    v: *const f32,
    kv_stride: usize,
    out: *mut f32,
    out_stride: usize,
    probs: *mut f32,
    segments: *const i32,
    t: usize,
    hd: usize,
    scale: f32,
) {
    unsafe {
        ffi::ck_attention_forward(
            q,
            q_stride as i64,
            k,
            v,
            kv_stride as i64,
            out,
            out_stride as i64,
            probs,
            segments,
            t as i64,
            hd as i64,
            scale,
        )
    }
}

/// # Safety
/// As [`attention_forward_raw`]; `dk`/`dv` are accumulated, so concurrent calls must not share a kv head.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attention_backward_raw(
    q: *const f32,
    q_stride: usize,
    k: *const f32,
    v: *const f32,
    kv_stride: usize,
    probs: *const f32,
    dout: *const f32,
    dout_stride: usize,
    dq: *mut f32,
    dk: *mut f32,
    dv: *mut f32,
    t: usize,
    hd: usize,
    scale: f32,
) {
    unsafe {
        ffi::ck_attention_backward(
            q,
            q_stride as i64,
            k,
            v,
            kv_stride as i64,
            probs,
            dout,
            dout_stride as i64,
            dq,
            dk,
            dv,
            t as i64,
            hd as i64,
            scale,
        )
    }
}

/// One query (`q.len() == hd`) against `n_tokens` cached rows spread over float32 blocks.
pub fn attention_decode_f32(
    q: &[f32],
    k_blocks: &[&[f32]],
    v_blocks: &[&[f32]],
    n_tokens: usize,
    block_tokens: usize,
    scale: f32,
    out: &mut [f32],
) {
    let hd = q.len();
    assert!(hd <= MAX_HEAD_DIM && out.len() == hd);
    let blocks = n_tokens.div_ceil(block_tokens);
    assert!(k_blocks.len() >= blocks && v_blocks.len() >= blocks);
    for b in 0..blocks {
        assert!(k_blocks[b].len() >= block_tokens * hd && v_blocks[b].len() >= block_tokens * hd);
    }
    let kp: Vec<*const f32> = k_blocks[..blocks].iter().map(|s| s.as_ptr()).collect();
    let vp: Vec<*const f32> = v_blocks[..blocks].iter().map(|s| s.as_ptr()).collect();
    unsafe {
        ffi::ck_attention_decode_f32(
            q.as_ptr(),
            kp.as_ptr(),
            vp.as_ptr(),
            n_tokens as i64,
            block_tokens as i64,
            hd as i64,
            scale,
            out.as_mut_ptr(),
        )
    }
}

/// The int8 variant: one scale per cached row.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_i8(
    q: &[f32],
    k_blocks: &[&[i8]],
    v_blocks: &[&[i8]],
    k_scales: &[&[f32]],
    v_scales: &[&[f32]],
    n_tokens: usize,
    block_tokens: usize,
    scale: f32,
    out: &mut [f32],
) {
    let hd = q.len();
    assert!(hd <= MAX_HEAD_DIM && out.len() == hd);
    let blocks = n_tokens.div_ceil(block_tokens);
    for b in 0..blocks {
        assert!(k_blocks[b].len() >= block_tokens * hd && v_blocks[b].len() >= block_tokens * hd);
        assert!(k_scales[b].len() >= block_tokens && v_scales[b].len() >= block_tokens);
    }
    let kp: Vec<*const i8> = k_blocks[..blocks].iter().map(|s| s.as_ptr()).collect();
    let vp: Vec<*const i8> = v_blocks[..blocks].iter().map(|s| s.as_ptr()).collect();
    let ks: Vec<*const f32> = k_scales[..blocks].iter().map(|s| s.as_ptr()).collect();
    let vs: Vec<*const f32> = v_scales[..blocks].iter().map(|s| s.as_ptr()).collect();
    unsafe {
        ffi::ck_attention_decode_i8(
            q.as_ptr(),
            kp.as_ptr(),
            vp.as_ptr(),
            ks.as_ptr(),
            vs.as_ptr(),
            n_tokens as i64,
            block_tokens as i64,
            hd as i64,
            scale,
            out.as_mut_ptr(),
        )
    }
}

/// Symmetric int8 quantization of one row; returns its scale.
pub fn quantize_i8(x: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(x.len(), out.len());
    let mut s = 0.0f32;
    unsafe { ffi::ck_quantize_i8(x.as_ptr(), out.as_mut_ptr(), &mut s, x.len() as i64) };
    s
}

/// Per-row cross-entropy fused with its gradient (written over `logits`).
pub fn cross_entropy(
    logits: &mut [f32],
    targets: &[i64],
    losses: &mut [f32],
    vocab: usize,
    ignore_index: i64,
    grad_scale: f32,
) {
    let rows = targets.len();
    assert!(logits.len() == rows * vocab && losses.len() == rows);
    assert!(
        targets.iter().all(|&t| t == ignore_index || (t >= 0 && (t as usize) < vocab)),
        "target outside vocabulary"
    );
    unsafe {
        ffi::ck_cross_entropy(
            logits.as_mut_ptr(),
            targets.as_ptr(),
            losses.as_mut_ptr(),
            rows as i64,
            vocab as i64,
            ignore_index,
            grad_scale,
        )
    }
}

pub fn log_prob(logits: &[f32], targets: &[i64], out: &mut [f32], vocab: usize) {
    let rows = targets.len();
    assert!(logits.len() == rows * vocab && out.len() == rows);
    assert!(targets.iter().all(|&t| t >= 0 && (t as usize) < vocab));
    unsafe { ffi::ck_log_prob(logits.as_ptr(), targets.as_ptr(), out.as_mut_ptr(), rows as i64, vocab as i64) }
}

#[allow(clippy::too_many_arguments)]
pub fn adamw(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u64,
) {
    let n = param.len();
    assert!(grad.len() == n && m.len() == n && v.len() == n && step >= 1);
    unsafe {
        ffi::ck_adamw(
            param.as_mut_ptr(),
            grad.as_ptr(),
            m.as_mut_ptr(),
            v.as_mut_ptr(),
            n as i64,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step as i64,
        )
    }
}

pub fn sum_squares(x: &[f32]) -> f64 {
    unsafe { ffi::ck_sum_squares(x.as_ptr(), x.len() as i64) }
}

pub fn axpy(out: &mut [f32], x: &[f32], alpha: f32) {
    assert_eq!(out.len(), x.len());
    unsafe { ffi::ck_axpy(out.as_mut_ptr(), x.as_ptr(), alpha, x.len() as i64) }
}

/// The per-ISA GEMM build in use ("avx512", "avx2" or "generic").
pub fn gemm_isa() -> String {
    unsafe { CStr::from_ptr(ffi::ck_gemm_isa()) }.to_string_lossy().into_owned()
}

/// Force a GEMM build for this process. Returns false, changing nothing, when the CPU cannot run it. The
/// environment variable `CHAKASO_ISA` does the same at start-up.
pub fn set_gemm_isa(name: &str) -> bool {
    let Ok(c) = std::ffi::CString::new(name) else { return false };
    unsafe { ffi::ck_gemm_set_isa(c.as_ptr()) == 1 }
}

/// Set the GEMM precision for this process: "fp32" (the default) or "bf16" (bfloat16 inputs, float32
/// accumulation, on AMX; ADR-0059). Returns false, changing nothing, when "bf16" cannot run here. The
/// environment variable `CHAKASO_GEMM_PRECISION=bf16` does the same at start-up.
pub fn set_gemm_precision(name: &str) -> bool {
    let Ok(c) = std::ffi::CString::new(name) else { return false };
    unsafe { ffi::ck_gemm_set_precision(c.as_ptr()) == 1 }
}

/// The precision ck_gemm uses: "fp32" or "bf16-amx".
pub fn gemm_precision() -> String {
    unsafe { CStr::from_ptr(ffi::ck_gemm_precision()) }.to_string_lossy().into_owned()
}

/// Whether this CPU has AMX-BF16 and the OS granted the process tile state.
pub fn bf16_amx_available() -> bool {
    unsafe { ffi::ck_bf16_amx_available() == 1 }
}

/// Whether ck_gemm currently routes eligible multiplies to the AMX bf16 kernel.
pub fn bf16_active() -> bool {
    unsafe { ffi::ck_gemm_bf16_active() == 1 }
}

/// The smallest shape the AMX path takes: below it AMX tiles are mostly padding and float32 is used.
pub fn amx_eligible(m: usize, n: usize, k: usize) -> bool {
    m >= 16 && n >= 16 && k >= 32
}

/// op(B) converted to bfloat16 and packed into AMX tiles, shared by every row block of one multiply.
pub struct AmxPackedB {
    data: Vec<u16>,
    n: usize,
    k: usize,
}

#[cfg(chakaso_amx)]
impl AmxPackedB {
    /// An empty buffer for op(B) of k x n; fill it with [`AmxPackedB::pack_columns_raw`].
    pub fn with_shape(n: usize, k: usize) -> Self {
        let len = unsafe { ffi::ck_amx_packed_b_len(n as i64, k as i64) } as usize;
        Self { data: vec![0; len], n, k }
    }

    /// Columns padded to the tile width; ranges passed to `pack_columns_raw` should cover `0..padded_n()`.
    pub fn padded_n(&self) -> usize {
        self.n.div_ceil(32) * 32
    }

    /// # Safety
    /// `b` must be valid for op(B) of k x n at stride `ldb` (as [`gemm`] checks), `begin` a multiple of 16, and
    /// concurrent calls must use disjoint `[begin, end)` ranges: each range writes only its own tiles.
    pub unsafe fn pack_columns_raw(&self, b: Mat, begin: usize, end: usize) {
        if b.trans {
            need(b.data.len(), self.n, self.k, b.ld, "amx pack B^T")
        } else {
            need(b.data.len(), self.k, self.n, b.ld, "amx pack B")
        }
        assert!(begin % 16 == 0);
        unsafe {
            ffi::ck_amx_pack_b(
                b.trans as c_int,
                self.n as i64,
                self.k as i64,
                b.data.as_ptr(),
                b.ld as i64,
                self.data.as_ptr() as *mut u16,
                begin as i64,
                end as i64,
            )
        }
    }

    /// `C[m, n] = alpha * bf16(op(A)) * packed B + beta * C`.
    pub fn gemm(&self, m: usize, alpha: f32, a: Mat, beta: f32, c: &mut [f32], ldc: usize) {
        if a.trans {
            need(a.data.len(), self.k, m, a.ld, "amx A^T")
        } else {
            need(a.data.len(), m, self.k, a.ld, "amx A")
        }
        need(c.len(), m, self.n, ldc, "amx C");
        unsafe {
            ffi::ck_gemm_amx_bf16_packed(
                a.trans as c_int,
                m as i64,
                self.n as i64,
                self.k as i64,
                alpha,
                a.data.as_ptr(),
                a.ld as i64,
                self.data.as_ptr(),
                beta,
                c.as_mut_ptr(),
                ldc as i64,
            )
        }
    }
}

#[cfg(not(chakaso_amx))]
impl AmxPackedB {
    pub fn with_shape(_n: usize, _k: usize) -> Self {
        unreachable!("this build has no AMX kernel; bf16_active() is always false")
    }
    pub fn padded_n(&self) -> usize {
        unreachable!()
    }
    /// # Safety
    /// Never callable: this build has no AMX kernel.
    pub unsafe fn pack_columns_raw(&self, _b: Mat, _begin: usize, _end: usize) {
        unreachable!()
    }
    pub fn gemm(&self, _m: usize, _alpha: f32, _a: Mat, _beta: f32, _c: &mut [f32], _ldc: usize) {
        unreachable!()
    }
}

impl AmxPackedB {
    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.k)
    }
}

/// The compiler flags the kernels were built with.
pub fn build_info() -> String {
    unsafe { CStr::from_ptr(ffi::ck_build_info()) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn naive(
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
    ) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for p in 0..k {
                    let av = if ta { a[p * lda + i] } else { a[i * lda + p] };
                    let bv = if tb { b[j * ldb + p] } else { b[p * ldb + j] };
                    s += av as f64 * bv as f64;
                }
                c[i * n + j] = s as f32;
            }
        }
        c
    }

    /// GEMM tests change process-wide dispatch state (ISA, precision), so they run one at a time.
    static GEMM_STATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn round_bf16(x: f32) -> f32 {
        let bits = x.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(rounded)
    }

    struct Fp32OnDrop;
    impl Drop for Fp32OnDrop {
        fn drop(&mut self) {
            assert!(set_gemm_precision("fp32"));
        }
    }

    #[test]
    fn bf16_amx_gemm_equals_the_product_of_bf16_rounded_inputs() {
        let _lock = GEMM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !bf16_amx_available() {
            assert!(!set_gemm_precision("bf16"), "bf16 must be refused without AMX");
            eprintln!("AMX-BF16 not available here; refusal checked, kernel not exercised");
            return;
        }
        assert!(set_gemm_precision("bf16"));
        let _restore = Fp32OnDrop;
        assert_eq!(gemm_precision(), "bf16-amx");
        let mut seed = 23u64;
        for &(m, n, k) in &[(16, 16, 32), (17, 33, 45), (64, 64, 64), (50, 130, 300), (300, 40, 513), (96, 4100, 256)] {
            for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
                for &(alpha, beta) in &[(1.0f32, 0.0f32), (0.5, 1.0), (1.0, 0.25)] {
                    let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
                    let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
                    let c0: Vec<f32> = (0..m * n).map(|_| lcg(&mut seed)).collect();
                    let lda = if ta { m } else { k };
                    let ldb = if tb { k } else { n };
                    let ar: Vec<f32> = a.iter().map(|&x| round_bf16(x)).collect();
                    let br: Vec<f32> = b.iter().map(|&x| round_bf16(x)).collect();
                    let product = naive(ta, tb, m, n, k, &ar, lda, &br, ldb);
                    let magnitude = naive(
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        &ar.iter().map(|x| x.abs()).collect::<Vec<_>>(),
                        lda,
                        &br.iter().map(|x| x.abs()).collect::<Vec<_>>(),
                        ldb,
                    );
                    let mut got = c0.clone();
                    gemm(
                        m,
                        n,
                        k,
                        alpha,
                        Mat { data: &a, ld: lda, trans: ta },
                        Mat { data: &b, ld: ldb, trans: tb },
                        beta,
                        &mut got,
                        n,
                    );
                    for i in 0..m * n {
                        let want = alpha as f64 * product[i] as f64 + beta as f64 * c0[i] as f64;
                        // float32 accumulation of k exact bf16 x bf16 products: error bounded by k * eps * sum |a b|.
                        let tol = k as f64 * 1.2e-7 * magnitude[i] as f64 + 1e-6;
                        assert!(
                            (got[i] as f64 - want).abs() <= tol,
                            "{m}x{n}x{k} ta={ta} tb={tb} a={alpha} b={beta} [{i}]: {} vs {want}",
                            got[i]
                        );
                    }
                }
            }
        }
        // Below the AMX thresholds the float32 kernels run, so the result is float32-exact again.
        let (m, n, k) = (4, 64, 64);
        let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
        let want = naive(false, true, m, n, k, &a, k, &b, k);
        let mut got = vec![0.0f32; m * n];
        gemm(m, n, k, 1.0, Mat::n(&a, k), Mat::t(&b, k), 0.0, &mut got, n);
        for (x, y) in got.iter().zip(&want) {
            assert!((x - y).abs() < 1e-5, "small-m fallback: {x} vs {y}");
        }
    }

    #[test]
    fn every_gemm_build_this_cpu_runs_matches_naive() {
        let _lock = GEMM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut tested = Vec::new();
        for isa in ["generic", "avx2", "avx512"] {
            if !set_gemm_isa(isa) {
                continue;
            }
            assert_eq!(gemm_isa(), isa);
            check_gemm_shapes();
            tested.push(isa);
        }
        assert!(tested.contains(&"generic"));
        assert!(!set_gemm_isa("not-an-isa"));
        eprintln!("gemm builds tested: {tested:?}");
    }

    #[test]
    fn gemm_matches_naive_for_every_transpose_and_ragged_shape() {
        let _lock = GEMM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        check_gemm_shapes();
    }

    fn check_gemm_shapes() {
        let mut seed = 7u64;
        for &(m, n, k) in &[(1, 5, 3), (3, 17, 9), (7, 33, 300), (13, 2100, 40), (64, 64, 64), (2, 70, 513)] {
            for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
                let a: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
                let b: Vec<f32> = (0..k * n).map(|_| lcg(&mut seed)).collect();
                let lda = if ta { m } else { k };
                let ldb = if tb { k } else { n };
                let want = naive(ta, tb, m, n, k, &a, lda, &b, ldb);
                let mut got = vec![1.0f32; m * n];
                gemm(
                    m,
                    n,
                    k,
                    1.0,
                    Mat { data: &a, ld: lda, trans: ta },
                    Mat { data: &b, ld: ldb, trans: tb },
                    0.0,
                    &mut got,
                    n,
                );
                for (x, y) in got.iter().zip(&want) {
                    assert!(
                        (x - y).abs() < 1e-4 * (1.0 + y.abs()) * (k as f32).sqrt(),
                        "{m}x{n}x{k} {ta} {tb}: {x} vs {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn decode_attention_matches_explicit_softmax() {
        let mut seed = 11u64;
        let (hd, bt, n) = (32usize, 16usize, 37usize);
        let q: Vec<f32> = (0..hd).map(|_| lcg(&mut seed)).collect();
        let blocks = n.div_ceil(bt);
        let kb: Vec<Vec<f32>> = (0..blocks).map(|_| (0..bt * hd).map(|_| lcg(&mut seed)).collect()).collect();
        let vb: Vec<Vec<f32>> = (0..blocks).map(|_| (0..bt * hd).map(|_| lcg(&mut seed)).collect()).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let kr: Vec<&[f32]> = kb.iter().map(|v| v.as_slice()).collect();
        let vr: Vec<&[f32]> = vb.iter().map(|v| v.as_slice()).collect();
        let mut out = vec![0.0; hd];
        attention_decode_f32(&q, &kr, &vr, n, bt, scale, &mut out);
        let row = |t: usize, src: &Vec<Vec<f32>>| src[t / bt][(t % bt) * hd..(t % bt + 1) * hd].to_vec();
        let scores: Vec<f64> = (0..n)
            .map(|t| row(t, &kb).iter().zip(&q).map(|(a, b)| (*a * *b) as f64).sum::<f64>() * scale as f64)
            .collect();
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
        for d in 0..hd {
            let want: f64 = (0..n).map(|t| (scores[t] - mx).exp() / z * row(t, &vb)[d] as f64).sum();
            assert!((out[d] as f64 - want).abs() < 1e-5);
        }
    }
}
