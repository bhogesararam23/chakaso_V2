// BF16 GEMM on Intel AMX (Advanced Matrix Extensions): Sapphire Rapids and later Xeons.
//
// What it computes: C = alpha * bf16(op(A)) * bf16(op(B)) + beta * C, accumulating in float32. Inputs are rounded
// to bfloat16 (round to nearest even, as torch's float->bfloat16 conversion does); products and sums are float32.
// That is not the float32 GEMM: each input keeps 8 significant bits, so results differ from it by about 2^-8
// relative per term. It is therefore only used when the caller opts in (ck_gemm_set_precision("bf16"),
// CHAKASO_GEMM_PRECISION=bf16), never by default (ADR-0059).
//
// Layout. One AMX tile holds up to 16 rows x 64 bytes. TDPBF16PS multiplies a 16 x 32 bf16 tile of A by a B
// tile stored in "VNNI" order (16 rows, each holding 16 columns x 2 consecutive k values) into a 16 x 16 float32
// tile. The kernel keeps a 32 x 32 block of C in four accumulator tiles (tmm0-3), loads two A tiles (tmm4-5) and
// two B tiles (tmm6-7) per 32 values of k, and issues four multiplies. The whole of K is accumulated in the
// tiles, so C is written once.
//
// Packing. B is converted into VNNI tiles (zero-padded to multiples of 32 in k and n) by ck_amx_pack_b, which the
// Rust layer calls once per multiply, in parallel over column ranges, before splitting rows across threads; A is
// converted 32 rows at a time into row-major bf16 with the row length padded to a multiple of 32.
//
// The OS must grant the process AMX tile state (Linux 5.16+, arch_prctl ARCH_REQ_XCOMP_PERM); ck_amx_available()
// asks once and reports whether it was granted.

#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cpuid.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "chakaso_kernels.h"

namespace {

constexpr int64_t TILE_K = 32;  // bf16 values of k per tile row (64 bytes)
constexpr int64_t BLOCK = 32;   // rows and columns of C per register block (2 x 2 tiles of 16)

struct alignas(64) TileConfig {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};

inline uint16_t to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x40u);  // quiet NaN
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

bool request_amx() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    const bool tile = (edx >> 24) & 1u;
    const bool bf16 = (edx >> 22) & 1u;
    if (!tile || !bf16) return false;
#if defined(__linux__)
    constexpr long kArchReqXcompPerm = 0x1023;
    constexpr long kXfeatureXtiledata = 18;
    return syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtiledata) == 0;
#else
    return false;
#endif
}

void configure_tiles() {
    TileConfig cfg{};
    cfg.palette_id = 1;
    for (int t = 0; t < 8; ++t) {
        cfg.rows[t] = 16;
        cfg.colsb[t] = 64;
    }
    _tile_loadconfig(&cfg);
}

}  // namespace

extern "C" int ck_amx_available(void) {
    static std::once_flag once;
    static bool granted = false;
    std::call_once(once, [] { granted = request_amx(); });
    return granted ? 1 : 0;
}

extern "C" int64_t ck_amx_packed_b_len(int64_t n, int64_t k) {
    const int64_t kp = (k + TILE_K - 1) / TILE_K * TILE_K;
    const int64_t np = (n + BLOCK - 1) / BLOCK * BLOCK;
    return (np / 16) * (kp / TILE_K) * 16 * 32;
}

// Pack columns [col_begin, col_end) of op(B) (k x n) into VNNI bf16 tiles, zero-padding k and n. The range must
// start on a multiple of 16; disjoint ranges write disjoint parts of `out`, so callers may pack in parallel.
// Tile (j16, kb) is 16 rows x 32 bf16: row r, slot 2*j + e holds op(B)[kb*32 + 2r + e][j16*16 + j].
extern "C" void ck_amx_pack_b(int trans_b, int64_t n, int64_t k, const float* b, int64_t ldb, uint16_t* out,
                              int64_t col_begin, int64_t col_end) {
    const int64_t kp = (k + TILE_K - 1) / TILE_K * TILE_K;
    const int64_t np = (n + BLOCK - 1) / BLOCK * BLOCK;
    const int64_t kblocks = kp / TILE_K;
    col_end = std::min(col_end, np);
    for (int64_t j16 = col_begin / 16; j16 * 16 < col_end; ++j16) {
        std::memset(out + j16 * kblocks * 512, 0, sizeof(uint16_t) * static_cast<size_t>(kblocks * 512));
    }
    const int64_t last = std::min(col_end, n);
    if (!trans_b) {
        // Rows of B are contiguous in n: walk each row once, scattering pairs into its tiles.
        for (int64_t kk = 0; kk < k; ++kk) {
            const float* row = b + kk * ldb;
            const int64_t kb = kk / TILE_K, r = (kk % TILE_K) / 2, e = kk % 2;
            for (int64_t j16 = col_begin / 16; j16 * 16 < last; ++j16) {
                uint16_t* dst = out + ((j16 * kblocks + kb) * 16 + r) * 32 + e;
                const int64_t width = std::min<int64_t>(16, last - j16 * 16);
                const float* src = row + j16 * 16;
                for (int64_t j = 0; j < width; ++j) dst[2 * j] = to_bf16(src[j]);
            }
        }
    } else {
        // B^T: each column of op(B) is a contiguous row of B; walk it in k order.
        for (int64_t col = col_begin; col < last; ++col) {
            const float* src = b + col * ldb;
            uint16_t* tile_col = out + (col / 16) * kblocks * 512 + 2 * (col % 16);
            for (int64_t kk = 0; kk < k; ++kk) {
                tile_col[(kk / TILE_K) * 512 + ((kk % TILE_K) / 2) * 32 + (kk % 2)] = to_bf16(src[kk]);
            }
        }
    }
}

// C (m x n) = alpha * bf16(op(A)) * packed B + beta * C, with B packed by ck_amx_pack_b over all of its columns.
extern "C" void ck_gemm_amx_bf16_packed(int trans_a, int64_t m, int64_t n, int64_t k, float alpha, const float* a,
                                        int64_t lda, const uint16_t* bp, float beta, float* c, int64_t ldc) {
    const int64_t kp = (k + TILE_K - 1) / TILE_K * TILE_K;
    const int64_t kblocks = kp / TILE_K;

    thread_local std::vector<uint16_t> apack;
    apack.resize(static_cast<size_t>(BLOCK * kp));
    alignas(64) float out[BLOCK * BLOCK];

    configure_tiles();
    for (int64_t m0 = 0; m0 < m; m0 += BLOCK) {
        const int64_t mr = std::min(BLOCK, m - m0);
        for (int64_t r = 0; r < BLOCK; ++r) {
            uint16_t* dst = apack.data() + r * kp;
            if (r < mr) {
                if (!trans_a) {
                    const float* src = a + (m0 + r) * lda;
                    for (int64_t kk = 0; kk < k; ++kk) dst[kk] = to_bf16(src[kk]);
                }
                std::memset(dst + k, 0, sizeof(uint16_t) * static_cast<size_t>(kp - k));
            } else {
                std::memset(dst, 0, sizeof(uint16_t) * static_cast<size_t>(kp));
            }
        }
        if (trans_a) {
            // A^T: the block's 32 rows of op(A) are 32 adjacent floats of each row of A; read them row by row.
            for (int64_t kk = 0; kk < k; ++kk) {
                const float* src = a + kk * lda + m0;
                for (int64_t r = 0; r < mr; ++r) apack[r * kp + kk] = to_bf16(src[r]);
            }
        }
        const uint16_t* a0 = apack.data();
        const uint16_t* a1 = apack.data() + 16 * kp;
        const int64_t astride = kp * static_cast<int64_t>(sizeof(uint16_t));

        for (int64_t n0 = 0; n0 < n; n0 += BLOCK) {
            const int64_t nr = std::min(BLOCK, n - n0);
            const uint16_t* b0 = bp + (n0 / 16) * kblocks * 512;
            const uint16_t* b1 = b0 + kblocks * 512;
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            for (int64_t kb = 0; kb < kblocks; ++kb) {
                _tile_loadd(4, a0 + kb * TILE_K, astride);
                _tile_loadd(5, a1 + kb * TILE_K, astride);
                _tile_loadd(6, b0 + kb * 512, 64);
                _tile_loadd(7, b1 + kb * 512, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, out, BLOCK * 4);
            _tile_stored(1, out + 16, BLOCK * 4);
            _tile_stored(2, out + 16 * BLOCK, BLOCK * 4);
            _tile_stored(3, out + 16 * BLOCK + 16, BLOCK * 4);
            for (int64_t r = 0; r < mr; ++r) {
                float* crow = c + (m0 + r) * ldc + n0;
                const float* acc = out + r * BLOCK;
                if (beta == 0.0f) {
                    for (int64_t j = 0; j < nr; ++j) crow[j] = alpha * acc[j];
                } else {
                    for (int64_t j = 0; j < nr; ++j) crow[j] = alpha * acc[j] + beta * crow[j];
                }
            }
        }
    }
    _tile_release();
}

extern "C" void ck_gemm_amx_bf16(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
                                 const float* a, int64_t lda, const float* b, int64_t ldb, float beta, float* c,
                                 int64_t ldc) {
    thread_local std::vector<uint16_t> bpack;
    bpack.resize(static_cast<size_t>(ck_amx_packed_b_len(n, k)));
    ck_amx_pack_b(trans_b, n, k, b, ldb, bpack.data(), 0, INT64_MAX);
    ck_gemm_amx_bf16_packed(trans_a, m, n, k, alpha, a, lda, bpack.data(), beta, c, ldc);
}
