// Chakaso v2 compute kernels: the C ABI the Rust layer calls.
//
// Every kernel here is single-threaded and row-major float32 (int8 where the name says so). Parallelism is
// the caller's job: the Rust layer (crates/chakaso-core) splits work across threads and calls one kernel
// per independent tile, head or row block. Keeping threads out of C++ means one scheduler (rayon) owns
// every core, with no oversubscription between an OpenMP pool and a Rust pool, and it means a kernel's
// result never depends on how many threads ran it.
//
// Numerical contract: each kernel matches the PyTorch reference in src/chakaso/training/decoder.py up to
// float32 rounding. scripts/native_parity.py checks that against torch.

#ifndef CHAKASO_KERNELS_H
#define CHAKASO_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// C[M,N] = alpha * op(A)[M,K] * op(B)[K,N] + beta * C.  op(X) = X when the flag is 0, X^T when it is 1.
// lda/ldb/ldc are row strides of the matrices *as stored*. beta == 0 overwrites C without reading it.
void ck_gemm(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float* a,
             int64_t lda, const float* b, int64_t ldb, float beta, float* c, int64_t ldc);

// Which per-ISA GEMM build ck_gemm uses ("avx512", "avx2" or "generic"), selecting it if none is yet.
const char* ck_gemm_isa(void);
// Force a GEMM build; returns 0 (and changes nothing) when this CPU or binary cannot run it.
int ck_gemm_set_isa(const char* name);

// GEMM precision (ADR-0059). "fp32" (default) or "bf16": bf16 inputs, float32 accumulation, on AMX. Returns 0,
// changing nothing, for "bf16" when AMX is absent or the OS refuses tile state. CHAKASO_GEMM_PRECISION=bf16 sets it
// at start-up.
int ck_gemm_set_precision(const char* name);
// "fp32" or "bf16-amx".
const char* ck_gemm_precision(void);
// 1 when this CPU has AMX-BF16 and the OS granted this process tile state.
int ck_bf16_amx_available(void);
// 1 when the bf16 precision is selected (so callers may pack B once and split rows; see ck_amx_pack_b).
int ck_gemm_bf16_active(void);
// The float32 GEMM whatever the precision setting (used by the attention kernels).
void ck_gemm_f32(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float* a,
                 int64_t lda, const float* b, int64_t ldb, float beta, float* c, int64_t ldc);
// AMX bf16 building blocks (x86-64 Linux builds with AMX support only). Length in uint16 of a packed op(B);
// packing of columns [col_begin, col_end) (col_begin a multiple of 16); the multiply over a packed B.
int64_t ck_amx_packed_b_len(int64_t n, int64_t k);
void ck_amx_pack_b(int trans_b, int64_t n, int64_t k, const float* b, int64_t ldb, uint16_t* out, int64_t col_begin,
                   int64_t col_end);
void ck_gemm_amx_bf16_packed(int trans_a, int64_t m, int64_t n, int64_t k, float alpha, const float* a, int64_t lda,
                             const uint16_t* bp, float beta, float* c, int64_t ldc);

// RMSNorm over rows of width d: out = x * rsqrt(mean(x^2) + eps) * w. Stores the per-row reciprocal.
void ck_rmsnorm_forward(const float* x, const float* w, float* out, float* rstd, int64_t rows, int64_t d,
                        float eps);
// dx = gradient w.r.t. x (overwritten); dw accumulates (+=) the gradient w.r.t. w.
void ck_rmsnorm_backward(const float* dout, const float* x, const float* w, const float* rstd, float* dx,
                         float* dw, int64_t rows, int64_t d);

// Exact (erf) GELU, the torch default.
void ck_gelu_forward(const float* x, float* out, int64_t n);
// dx = dout * gelu'(x), overwritten.
void ck_gelu_backward(const float* x, const float* dout, float* dx, int64_t n);

// Interleaved rotary embedding, in place, on rows laid out [tokens][heads][head_dim] with row stride
// `stride` floats. Pair i of a head turns by position / theta^(i / pairs). inverse != 0 rotates by the
// negative angle, which is exactly the backward pass of the forward rotation.
void ck_rope(float* x, const int64_t* positions, int64_t tokens, int64_t heads, int64_t head_dim,
             int64_t stride, float theta, int inverse);

// Causal attention for one (sequence, query head) during training or prefill-without-cache.
//   q: [T][hd] at row stride q_stride; k, v: [T][hd] at row stride kv_stride; out: [T][hd] at out_stride.
//   probs: [T][T] scratch the backward pass reads (row i holds softmax weights over keys 0..i).
//   segments: optional [T] document ids; a query attends only to keys of its own document.
void ck_attention_forward(const float* q, int64_t q_stride, const float* k, const float* v, int64_t kv_stride,
                          float* out, int64_t out_stride, float* probs, const int32_t* segments, int64_t t,
                          int64_t hd, float scale);
// Gradients for one (sequence, query head): dq is overwritten; dk and dv are accumulated (+=), because
// several query heads share a key/value head under grouped-query attention.
void ck_attention_backward(const float* q, int64_t q_stride, const float* k, const float* v, int64_t kv_stride,
                           const float* probs, const float* dout, int64_t dout_stride, float* dq,
                           float* dk, float* dv, int64_t t, int64_t hd, float scale);

// One query against a paged key/value cache (decode). Blocks are given as pointer arrays already offset to
// this kv head; each block holds `block_tokens` rows of hd values. Single pass, online softmax.
void ck_attention_decode_f32(const float* q, const float* const* k_blocks, const float* const* v_blocks,
                             int64_t n_tokens, int64_t block_tokens, int64_t hd, float scale, float* out);
// The same over an int8 cache with one scale per (token, kv head): value = int8 * scale.
void ck_attention_decode_i8(const float* q, const int8_t* const* k_blocks, const int8_t* const* v_blocks,
                            const float* const* k_scales, const float* const* v_scales, int64_t n_tokens,
                            int64_t block_tokens, int64_t hd, float scale, float* out);
// Symmetric per-row int8 quantization: scale = max|x| / 127 (1 when the row is zero).
void ck_quantize_i8(const float* x, int8_t* out, float* scale, int64_t n);

// Cross-entropy for rows of logits, ignoring target == ignore_index. Writes each row's loss (0 when ignored)
// and overwrites logits with grad_scale * (softmax - onehot) (zero rows when ignored).
void ck_cross_entropy(float* logits, const int64_t* targets, float* losses, int64_t rows, int64_t vocab,
                      int64_t ignore_index, float grad_scale);
// Log-softmax value of `target` per row without touching the logits (scoring, evaluation).
void ck_log_prob(const float* logits, const int64_t* targets, float* out, int64_t rows, int64_t vocab);

// torch.optim.AdamW step (decoupled decay) on n contiguous scalars. step counts from 1.
void ck_adamw(float* param, const float* grad, float* m, float* v, int64_t n, float lr, float beta1,
              float beta2, float eps, float weight_decay, int64_t step);

// Sum of squares, accumulated in double so a gradient norm over millions of scalars stays exact enough.
double ck_sum_squares(const float* x, int64_t n);

// out[i] += x[i] * alpha
void ck_axpy(float* out, const float* x, float alpha, int64_t n);

// The flags these kernels were compiled with, for describe()/bench output.
const char* ck_build_info(void);

#ifdef __cplusplus
}

// exp(x) for x <= 0 range-reduced to 2^n * p(r), |r| <= ln2/2, degree-6 polynomial: relative error < 2e-7
// (about one float32 ulp), branch-free so a loop over it vectorizes. Inputs below -87 return 0, which is
// what float32 exp underflows to. Used where softmax weights are formed; logits themselves never pass
// through it.
static inline float ck_fast_exp(float x) {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    const float n = __builtin_nearbyintf(x * 1.44269504088896341f);
    const float r = x - n * 0.693145751953125f - n * 1.428606765330187045e-06f;
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const int32_t bits = (static_cast<int32_t>(n) + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}
#endif

#endif
