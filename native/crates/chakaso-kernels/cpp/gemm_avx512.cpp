// GEMM for AVX-512 (F, BW, VL, DQ) with FMA: Intel Xeon Skylake-SP and later, AMD Zen 4 and Zen 5.
// Built with this ISA's flags only (build.rs); never called unless gemm.cpp's dispatcher selected it.
#define CK_GEMM_ENTRY ck_gemm_avx512
#include "gemm_kernel.inc"
