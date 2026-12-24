// Blocked single-precision matrix multiply.
//
// Layout: the classic three-level blocking (N block x K panel, then MR x NR register tiles). B is packed
// into NR-wide panels, each KC x NR contiguous, so a micro-tile streams one cache line after another
// whatever B's transpose flag; A's MR rows are packed interleaved (k-major) with alpha folded in, so each
// step of the inner loop broadcasts MR adjacent floats.
//
// A small-M path (M <= 4 with B transposed: x * W^T for one decode token) skips packing entirely, because
// packing W^T would read the whole weight matrix twice to produce one row.

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__AVX__)
#include <immintrin.h>
#endif

#include "chakaso_kernels.h"

namespace {

// Register tile: MR rows x NR columns of C held in vector registers across the whole K panel.
// NR is two vectors wide: 2 x 16 floats with AVX-512 (12 zmm accumulators of 32), 2 x 8 with AVX2
// (12 ymm of 16). GCC/Clang vector extensions compile to whichever the -march allows, and to SSE pairs
// on a portable build, so there is one micro-kernel and no intrinsics.
#if defined(__AVX512F__)
constexpr int VEC = 16;
#else
constexpr int VEC = 8;
#endif
typedef float vf __attribute__((vector_size(VEC * sizeof(float))));
constexpr int64_t MR = 6;
constexpr int64_t NR = 2 * VEC;
constexpr int64_t KC = 256;   // A strip (MR x KC) and one B panel (KC x NR) stay in L1
constexpr int64_t NC = 1024;  // packed B block (KC x NC floats = 1 MiB) stays in L2
constexpr int64_t MC = 96;    // packed A block (MC x KC floats = 96 KiB) stays in L2

inline vf loadu(const float* p) {
    vf v;
    __builtin_memcpy(&v, p, sizeof(vf));
    return v;
}
inline void storeu(float* p, vf v) { __builtin_memcpy(p, &v, sizeof(vf)); }

// Broadcast a float from memory. With AVX this must be a memory-operand vbroadcastss (a load-port uop):
// the generic `vf{} + x` form compiles to a scalar add plus a register broadcast that competes with the
// FMAs for the same execution port and cost ~40% of the micro-kernel's throughput.
inline vf broadcast(const float* p) {
#if defined(__AVX512F__)
    return reinterpret_cast<vf>(_mm512_set1_ps(*p));
#elif defined(__AVX__)
    return reinterpret_cast<vf>(_mm256_set1_ps(*p));
#else
    return vf{} + *p;
#endif
}

inline float dot16(const float* a, const float* b, int64_t n) {
    float lanes[16] = {0};
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int l = 0; l < 16; ++l) lanes[l] += a[i + l] * b[i + l];
    }
    float sum = 0.0f;
    for (int l = 0; l < 16; ++l) sum += lanes[l];
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// C[0:mr, 0:nr] += Ap (kc x MR, interleaved) * Bp (kc x NR panel). Rows/cols past mr/nr are zero padding.
// first: this is the first K panel, so C becomes beta*C + acc (C is not read when beta == 0); later panels
// accumulate. That folds beta into the store and writes each C element once per K panel.
inline void micro(const float* __restrict ap, const float* __restrict bp, int64_t kc, float* c, int64_t ldc,
                  int64_t mr, int64_t nr, bool first, float beta) {
    vf acc[MR][2];
    for (int r = 0; r < MR; ++r) {
        acc[r][0] = vf{} ;
        acc[r][1] = vf{};
    }
    for (int64_t kk = 0; kk < kc; ++kk) {
        const vf b0 = loadu(bp + kk * NR);
        const vf b1 = loadu(bp + kk * NR + VEC);
        const float* a = ap + kk * MR;
        for (int r = 0; r < MR; ++r) {
            const vf av = broadcast(a + r);
            acc[r][0] += av * b0;
            acc[r][1] += av * b1;
        }
    }
    const float keep = first ? beta : 1.0f;
    if (mr == MR && nr == NR) {
        for (int r = 0; r < MR; ++r) {
            float* row = c + r * ldc;
            if (keep == 0.0f) {
                storeu(row, acc[r][0]);
                storeu(row + VEC, acc[r][1]);
            } else if (keep == 1.0f) {
                storeu(row, loadu(row) + acc[r][0]);
                storeu(row + VEC, loadu(row + VEC) + acc[r][1]);
            } else {
                storeu(row, loadu(row) * keep + acc[r][0]);
                storeu(row + VEC, loadu(row + VEC) * keep + acc[r][1]);
            }
        }
        return;
    }
    float tile[MR][NR];
    for (int r = 0; r < MR; ++r) {
        storeu(tile[r], acc[r][0]);
        storeu(tile[r] + VEC, acc[r][1]);
    }
    for (int64_t r = 0; r < mr; ++r)
        for (int64_t j = 0; j < nr; ++j)
            c[r * ldc + j] = (keep == 0.0f ? 0.0f : keep * c[r * ldc + j]) + tile[r][j];
}

}  // namespace

extern "C" void ck_gemm(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float* a,
                        int64_t lda, const float* b, int64_t ldb, float beta, float* c, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    const bool direct = trans_b && m <= 4;
    if (k <= 0 || alpha == 0.0f || direct) {
        for (int64_t i = 0; i < m; ++i) {
            float* row = c + i * ldc;
            if (beta == 0.0f) {
                std::memset(row, 0, sizeof(float) * static_cast<size_t>(n));
            } else if (beta != 1.0f) {
                for (int64_t j = 0; j < n; ++j) row[j] *= beta;
            }
        }
    }
    if (k <= 0 || alpha == 0.0f) return;

    if (direct) {
        std::vector<float> gathered;
        for (int64_t i = 0; i < m; ++i) {
            const float* arow = a + i * lda;
            if (trans_a) {
                gathered.resize(static_cast<size_t>(k));
                for (int64_t kk = 0; kk < k; ++kk) gathered[kk] = a[kk * lda + i];
                arow = gathered.data();
            }
            float* crow = c + i * ldc;
            for (int64_t j = 0; j < n; ++j) crow[j] += alpha * dot16(arow, b + j * ldb, k);
        }
        return;
    }

    thread_local std::vector<float> bpack;
    thread_local std::vector<float> apack;
    bpack.resize(static_cast<size_t>(KC * (NC + NR)));
    apack.resize(static_cast<size_t>(KC * (MC + MR)));
    float* bp = bpack.data();
    float* ap = apack.data();

    for (int64_t n0 = 0; n0 < n; n0 += NC) {
        const int64_t nc = std::min(NC, n - n0);
        const int64_t panels = (nc + NR - 1) / NR;
        for (int64_t k0 = 0; k0 < k; k0 += KC) {
            const int64_t kc = std::min(KC, k - k0);
            // Pack B[k0:k0+kc, n0:n0+nc] into NR-wide panels, each kc x NR contiguous, zero-padded.
            for (int64_t p = 0; p < panels; ++p) {
                float* dst = bp + p * kc * NR;
                const int64_t j0 = n0 + p * NR;
                const int64_t w = std::min(NR, n - j0);
                if (!trans_b) {
                    for (int64_t kk = 0; kk < kc; ++kk) {
                        const float* src = b + (k0 + kk) * ldb + j0;
                        float* d = dst + kk * NR;
                        for (int64_t j = 0; j < w; ++j) d[j] = src[j];
                        for (int64_t j = w; j < NR; ++j) d[j] = 0.0f;
                    }
                } else {
                    for (int64_t j = 0; j < w; ++j) {
                        const float* src = b + (j0 + j) * ldb + k0;
                        for (int64_t kk = 0; kk < kc; ++kk) dst[kk * NR + j] = src[kk];
                    }
                    for (int64_t kk = 0; kk < kc; ++kk)
                        for (int64_t j = w; j < NR; ++j) dst[kk * NR + j] = 0.0f;
                }
            }
            // A in MC-row blocks: each block is packed once as MR-row interleaved strips (L2-resident), then
            // every B micro-panel (L1-resident) is reused across all strips of the block.
            for (int64_t m0 = 0; m0 < m; m0 += MC) {
                const int64_t mc = std::min(MC, m - m0);
                const int64_t strips = (mc + MR - 1) / MR;
                for (int64_t s = 0; s < strips; ++s) {
                    float* dst = ap + s * kc * MR;
                    const int64_t i0 = m0 + s * MR;
                    const int64_t mr = std::min(MR, m - i0);
                    if (!trans_a) {
                        for (int64_t r = 0; r < MR; ++r) {
                            if (r < mr) {
                                const float* src = a + (i0 + r) * lda + k0;
                                for (int64_t kk = 0; kk < kc; ++kk) dst[kk * MR + r] = alpha * src[kk];
                            } else {
                                for (int64_t kk = 0; kk < kc; ++kk) dst[kk * MR + r] = 0.0f;
                            }
                        }
                    } else {
                        for (int64_t kk = 0; kk < kc; ++kk) {
                            const float* src = a + (k0 + kk) * lda + i0;
                            for (int64_t r = 0; r < MR; ++r) dst[kk * MR + r] = r < mr ? alpha * src[r] : 0.0f;
                        }
                    }
                }
                for (int64_t p = 0; p < panels; ++p) {
                    const int64_t nr = std::min(NR, nc - p * NR);
                    const float* bpanel = bp + p * kc * NR;
                    for (int64_t s = 0; s < strips; ++s) {
                        const int64_t i0 = m0 + s * MR;
                        const int64_t mr = std::min(MR, m - i0);
                        micro(ap + s * kc * MR, bpanel, kc, c + i0 * ldc + n0 + p * NR, ldc, mr, nr, k0 == 0, beta);
                    }
                }
            }
        }
    }
}

extern "C" double ck_sum_squares(const float* x, int64_t n) {
    double lanes[8] = {0};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; ++l) lanes[l] += static_cast<double>(x[i + l]) * x[i + l];
    double sum = 0.0;
    for (int l = 0; l < 8; ++l) sum += lanes[l];
    for (; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    return sum;
}

extern "C" void ck_axpy(float* out, const float* x, float alpha, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] += alpha * x[i];
}

#ifndef CK_BUILD_FLAGS
#define CK_BUILD_FLAGS "unknown"
#endif

extern "C" const char* ck_build_info(void) { return "chakaso-kernels C++17 " CK_BUILD_FLAGS; }
