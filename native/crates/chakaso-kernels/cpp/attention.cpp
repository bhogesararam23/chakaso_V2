// Attention kernels.
//
// Training/prefill (ck_attention_forward/backward) is the explicit softmax(QK^T * scale + mask) V of
// torch.nn.functional.scaled_dot_product_attention with the causal and document-boundary masks of
// ChakasoDecoder._validity_mask, for one (sequence, head), as blocked GEMMs. The probability matrix is
// kept for the backward pass; at the reference size (T = 256) that is 256 KiB per head, cheaper than
// recomputing it.
//
// Decode (ck_attention_decode_*) is one query against a paged cache in a single pass with an online
// softmax: every key/value byte is read exactly once, which is the property that matters on a
// bandwidth-bound memory system (docs/v2/hardware-memory-plan.md).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>
#include <vector>

#include "chakaso_kernels.h"

namespace {

constexpr int64_t kMaxHeadDim = 512;

inline float dot_lanes(const float* a, const float* b, int64_t n) {
    float lanes[16] = {0};
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int l = 0; l < 16; ++l) lanes[l] += a[i + l] * b[i + l];
    float sum = 0.0f;
    for (int l = 0; l < 16; ++l) sum += lanes[l];
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline float dot_i8(const float* a, const int8_t* b, int64_t n) {
    float lanes[16] = {0};
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int l = 0; l < 16; ++l) lanes[l] += a[i + l] * static_cast<float>(b[i + l]);
    float sum = 0.0f;
    for (int l = 0; l < 16; ++l) sum += lanes[l];
    for (; i < n; ++i) sum += a[i] * static_cast<float>(b[i]);
    return sum;
}

inline bool allowed(const int32_t* segments, int64_t i, int64_t j) {
    return j <= i && (segments == nullptr || segments[i] == segments[j]);
}

}  // namespace

// The multiplies here always run in float32 (ck_gemm_f32), whatever the GEMM precision: they are small (K is the
// head width), AMX would mostly pad them, and the softmax keeps full-precision scores (ADR-0059).
//
// Rows are processed in blocks of kRowBlock queries; block [i0, i0+R) only needs keys [0, i0+R), so the
// score and value GEMMs skip the masked upper triangle except inside the diagonal block. Each block is a
// GEMM from gemm.cpp (single-threaded, like every kernel here).
constexpr int64_t kRowBlock = 64;

extern "C" void ck_attention_forward(const float* q, int64_t q_stride, const float* k, const float* v,
                                     int64_t kv_stride, float* out, int64_t out_stride, float* probs,
                                     const int32_t* segments, int64_t t, int64_t hd, float scale) {
    for (int64_t i0 = 0; i0 < t; i0 += kRowBlock) {
        const int64_t rows = std::min(kRowBlock, t - i0);
        const int64_t keys = i0 + rows;
        float* p = probs + i0 * t;
        // S = scale * Q[i0:i0+rows] K[0:keys]^T
        ck_gemm_f32(0, 1, rows, keys, hd, scale, q + i0 * q_stride, q_stride, k, kv_stride, 0.0f, p, t);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t i = i0 + r;
            float* row = p + r * t;
            float mx = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j <= i; ++j) {
                if (allowed(segments, i, j)) mx = row[j] > mx ? row[j] : mx;
            }
            float sum = 0.0f;
            for (int64_t j = 0; j <= i; ++j) {
                const float e = allowed(segments, i, j) ? ck_fast_exp(row[j] - mx) : 0.0f;
                row[j] = e;
                sum += e;
            }
            const float inv = 1.0f / sum;
            for (int64_t j = 0; j <= i; ++j) row[j] *= inv;
            for (int64_t j = i + 1; j < t; ++j) row[j] = 0.0f;
        }
        // O[i0:i0+rows] = P[i0:i0+rows, 0:keys] V[0:keys]
        ck_gemm_f32(0, 0, rows, hd, keys, 1.0f, p, t, v, kv_stride, 0.0f, out + i0 * out_stride, out_stride);
    }
}

extern "C" void ck_attention_backward(const float* q, int64_t q_stride, const float* k, const float* v,
                                      int64_t kv_stride, const float* probs, const float* dout,
                                      int64_t dout_stride, float* dq, float* dk, float* dv, int64_t t,
                                      int64_t hd, float scale) {
    // dq, dk, dv use the same row strides as q and k/v respectively.
    thread_local std::vector<float> scratch;
    scratch.resize(static_cast<size_t>(t * t));
    float* ds = scratch.data();
    for (int64_t i0 = 0; i0 < t; i0 += kRowBlock) {
        const int64_t rows = std::min(kRowBlock, t - i0);
        const int64_t keys = i0 + rows;
        float* d = ds + i0 * t;
        const float* p = probs + i0 * t;
        // dP = dO V^T for this block of queries, then dS = P * (dP - rowsum(P * dP)).
        ck_gemm_f32(0, 1, rows, keys, hd, 1.0f, dout + i0 * dout_stride, dout_stride, v, kv_stride, 0.0f, d, t);
        for (int64_t r = 0; r < rows; ++r) {
            float* drow = d + r * t;
            const float* prow = p + r * t;
            float rowsum = 0.0f;
            for (int64_t j = 0; j < keys; ++j) rowsum += prow[j] * drow[j];
            for (int64_t j = 0; j < keys; ++j) drow[j] = prow[j] * (drow[j] - rowsum);
            for (int64_t j = keys; j < t; ++j) drow[j] = 0.0f;
        }
        // dQ = scale * dS K
        ck_gemm_f32(0, 0, rows, hd, keys, scale, d, t, k, kv_stride, 0.0f, dq + i0 * q_stride, q_stride);
    }
    for (int64_t j0 = 0; j0 < t; j0 += kRowBlock) {
        const int64_t cols = std::min(kRowBlock, t - j0);
        const int64_t queries = t - j0;  // only queries at or after j0 attend to these keys
        // dV[j0:j0+cols] += P[j0:t, j0:j0+cols]^T dO[j0:t]
        ck_gemm_f32(1, 0, cols, hd, queries, 1.0f, probs + j0 * t + j0, t, dout + j0 * dout_stride, dout_stride, 1.0f,
                dv + j0 * kv_stride, kv_stride);
        // dK[j0:j0+cols] += scale * dS[j0:t, j0:j0+cols]^T Q[j0:t]
        ck_gemm_f32(1, 0, cols, hd, queries, scale, ds + j0 * t + j0, t, q + j0 * q_stride, q_stride, 1.0f,
                dk + j0 * kv_stride, kv_stride);
    }
}

extern "C" void ck_attention_decode_f32(const float* q, const float* const* k_blocks,
                                        const float* const* v_blocks, int64_t n_tokens, int64_t block_tokens,
                                        int64_t hd, float scale, float* out) {
    float acc[kMaxHeadDim] = {0};
    float mx = -std::numeric_limits<float>::infinity();
    float denom = 0.0f;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t b = t / block_tokens;
        const int64_t r = t % block_tokens;
        const float* kt = k_blocks[b] + r * hd;
        const float* vt = v_blocks[b] + r * hd;
        const float s = dot_lanes(q, kt, hd) * scale;
        if (s > mx) {
            const float correction = ck_fast_exp(mx - s);
            for (int64_t d = 0; d < hd; ++d) acc[d] *= correction;
            denom *= correction;
            mx = s;
        }
        const float p = ck_fast_exp(s - mx);
        denom += p;
        for (int64_t d = 0; d < hd; ++d) acc[d] += p * vt[d];
    }
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    for (int64_t d = 0; d < hd; ++d) out[d] = acc[d] * inv;
}

extern "C" void ck_attention_decode_i8(const float* q, const int8_t* const* k_blocks,
                                       const int8_t* const* v_blocks, const float* const* k_scales,
                                       const float* const* v_scales, int64_t n_tokens, int64_t block_tokens,
                                       int64_t hd, float scale, float* out) {
    float acc[kMaxHeadDim] = {0};
    float mx = -std::numeric_limits<float>::infinity();
    float denom = 0.0f;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t b = t / block_tokens;
        const int64_t r = t % block_tokens;
        const int8_t* kt = k_blocks[b] + r * hd;
        const int8_t* vt = v_blocks[b] + r * hd;
        const float s = dot_i8(q, kt, hd) * k_scales[b][r] * scale;
        if (s > mx) {
            const float correction = ck_fast_exp(mx - s);
            for (int64_t d = 0; d < hd; ++d) acc[d] *= correction;
            denom *= correction;
            mx = s;
        }
        const float p = ck_fast_exp(s - mx);
        denom += p;
        const float pv = p * v_scales[b][r];
        for (int64_t d = 0; d < hd; ++d) acc[d] += pv * static_cast<float>(vt[d]);
    }
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
    for (int64_t d = 0; d < hd; ++d) out[d] = acc[d] * inv;
}
