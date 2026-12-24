// GEMM dispatch, and the small reductions that live beside it.
//
// ck_gemm picks one of the per-ISA builds of gemm_kernel.inc the first time it is called: the widest the CPU
// reports, or the one named by CHAKASO_ISA (generic, avx2, avx512) for testing and for pinning a measurement.
// Results differ between ISAs only by float32 summation order.

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "chakaso_kernels.h"

using GemmFn = void (*)(int, int, int64_t, int64_t, int64_t, float, const float*, int64_t, const float*, int64_t,
                        float, float*, int64_t);

extern "C" void ck_gemm_generic(int, int, int64_t, int64_t, int64_t, float, const float*, int64_t, const float*,
                                int64_t, float, float*, int64_t);
#if CK_HAVE_X86_VARIANTS
extern "C" void ck_gemm_avx2(int, int, int64_t, int64_t, int64_t, float, const float*, int64_t, const float*,
                             int64_t, float, float*, int64_t);
extern "C" void ck_gemm_avx512(int, int, int64_t, int64_t, int64_t, float, const float*, int64_t, const float*,
                               int64_t, float, float*, int64_t);
#endif

namespace {

struct Variant {
    const char* name;
    GemmFn fn;
};

bool supported(const char* name) {
    if (std::strcmp(name, "generic") == 0) return true;
#if CK_HAVE_X86_VARIANTS
    __builtin_cpu_init();
    if (std::strcmp(name, "avx2") == 0) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (std::strcmp(name, "avx512") == 0)
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("fma");
#endif
    return false;
}

Variant lookup(const char* name) {
#if CK_HAVE_X86_VARIANTS
    if (std::strcmp(name, "avx512") == 0) return {"avx512", ck_gemm_avx512};
    if (std::strcmp(name, "avx2") == 0) return {"avx2", ck_gemm_avx2};
#endif
    (void)name;
    return {"generic", ck_gemm_generic};
}

Variant best() {
    if (const char* forced = std::getenv("CHAKASO_ISA")) {
        if (supported(forced)) return lookup(forced);
    }
    for (const char* name : {"avx512", "avx2"}) {
        if (supported(name)) return lookup(name);
    }
    return lookup("generic");
}

std::atomic<GemmFn> g_fn{nullptr};
std::atomic<const char*> g_name{"unselected"};

GemmFn current() {
    GemmFn fn = g_fn.load(std::memory_order_acquire);
    if (fn == nullptr) {
        const Variant v = best();
        g_name.store(v.name, std::memory_order_release);
        g_fn.store(v.fn, std::memory_order_release);
        fn = v.fn;
    }
    return fn;
}

}  // namespace

extern "C" void ck_gemm(int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, const float* a,
                        int64_t lda, const float* b, int64_t ldb, float beta, float* c, int64_t ldc) {
    current()(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

extern "C" const char* ck_gemm_isa(void) {
    current();
    return g_name.load(std::memory_order_acquire);
}

extern "C" int ck_gemm_set_isa(const char* name) {
    if (name == nullptr || !supported(name)) return 0;
    const Variant v = lookup(name);
    g_name.store(v.name, std::memory_order_release);
    g_fn.store(v.fn, std::memory_order_release);
    return 1;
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

