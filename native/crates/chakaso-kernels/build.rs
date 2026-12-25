//! Compiles the C++ kernels.
//!
//! * The GEMM micro-kernel (`cpp/gemm_kernel.inc`) is built once per instruction set, each translation unit
//!   with its own flags, and `cpp/gemm.cpp` picks one at run time. On x86-64 that is AVX-512, AVX2+FMA and the
//!   SSE2 baseline, so a single binary uses the widest unit of whatever Intel or AMD CPU it lands on
//!   (ADR-0058). On other targets there is one build of it.
//! * Everything else (`gemm.cpp`, `ops.cpp`, `attention.cpp`) is built with `-march=native` by default, because
//!   auto-vectorized loops otherwise leave half the vector width unused; set `CHAKASO_PORTABLE=1` for a binary
//!   that runs on any CPU of the target architecture. With MSVC only the baseline is built.
fn main() {
    let portable = std::env::var("CHAKASO_PORTABLE").map(|v| v == "1").unwrap_or(false);
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").map(|e| e == "msvc").unwrap_or(false);
    let x86_variants = arch == "x86_64" && !msvc;

    let base = || {
        let mut b = cc::Build::new();
        b.cpp(true).std("c++17").include("include").include("cpp").opt_level(3).warnings(true);
        b.flag_if_supported("-ffp-contract=fast").flag_if_supported("-fno-math-errno");
        b
    };

    let mut flags = String::from("-O3 -ffp-contract=fast");
    let mut core = base();
    core.file("cpp/gemm.cpp").file("cpp/ops.cpp").file("cpp/attention.cpp");
    if !portable {
        core.flag_if_supported("-march=native");
        flags.push_str(" -march=native");
    } else {
        flags.push_str(" portable");
    }
    core.define("CK_HAVE_X86_VARIANTS", if x86_variants { "1" } else { "0" });
    // AMX needs x86-64 Linux (the OS must grant tile state) and a compiler that knows the AMX intrinsics
    // (GCC 11+, Clang 12+).
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let amx = x86_variants && target_os == "linux" && {
        let probe = base();
        probe.is_flag_supported("-mamx-tile").unwrap_or(false) && probe.is_flag_supported("-mamx-bf16").unwrap_or(false)
    };
    core.define("CK_HAVE_AMX", if amx { "1" } else { "0" });
    println!("cargo::rustc-check-cfg=cfg(chakaso_amx)");
    if amx {
        println!("cargo:rustc-cfg=chakaso_amx");
    }
    if x86_variants {
        flags.push_str("; gemm variants avx512, avx2, generic (runtime dispatch)");
        if amx {
            flags.push_str("; bf16 AMX gemm (opt-in)");
        }
    } else {
        flags.push_str("; gemm variant generic");
    }
    core.define("CK_BUILD_FLAGS", Some(format!("\"{flags}\"").as_str()));
    // The dispatcher references the variants, so it is linked first and the variants after it.
    core.compile("chakaso_kernels");

    let mut generic = base();
    generic.file("cpp/gemm_generic.cpp");
    if !portable && !x86_variants {
        generic.flag_if_supported("-march=native");
    }
    generic.compile("chakaso_kernels_generic");
    if x86_variants {
        let mut avx2 = base();
        avx2.file("cpp/gemm_avx2.cpp").flag("-mavx2").flag("-mfma");
        avx2.compile("chakaso_kernels_avx2");
        let mut avx512 = base();
        avx512
            .file("cpp/gemm_avx512.cpp")
            .flag("-mavx512f")
            .flag("-mavx512bw")
            .flag("-mavx512vl")
            .flag("-mavx512dq")
            .flag("-mavx2")
            .flag("-mfma");
        avx512.compile("chakaso_kernels_avx512");
    }
    if amx {
        let mut tiles = base();
        tiles.file("cpp/gemm_amx.cpp").flag("-mamx-tile").flag("-mamx-bf16").flag("-mavx512f");
        tiles.compile("chakaso_kernels_amx");
    }
    for f in [
        "cpp/gemm.cpp",
        "cpp/gemm_kernel.inc",
        "cpp/gemm_generic.cpp",
        "cpp/gemm_avx2.cpp",
        "cpp/gemm_avx512.cpp",
        "cpp/gemm_amx.cpp",
        "cpp/ops.cpp",
        "cpp/attention.cpp",
        "include/chakaso_kernels.h",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=CHAKASO_PORTABLE");
}
