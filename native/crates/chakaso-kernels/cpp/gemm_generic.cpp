// GEMM for the baseline of the target: SSE2 on x86-64, NEON on AArch64.
// Built with this ISA's flags only (build.rs); never called unless gemm.cpp's dispatcher selected it.
#define CK_GEMM_ENTRY ck_gemm_generic
#include "gemm_kernel.inc"
