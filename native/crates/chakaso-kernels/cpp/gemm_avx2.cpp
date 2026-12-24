// GEMM for AVX2 with FMA: Intel Haswell and later, AMD Zen 1-3, client CPUs without AVX-512.
// Built with this ISA's flags only (build.rs); never called unless gemm.cpp's dispatcher selected it.
#define CK_GEMM_ENTRY ck_gemm_avx2
#include "gemm_kernel.inc"
