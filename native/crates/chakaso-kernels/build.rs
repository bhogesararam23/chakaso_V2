//! Compiles the C++ kernels. `-march=native` by default, because a kernel built for a lowest-common-denominator
//! CPU leaves half the vector width unused; set `CHAKASO_PORTABLE=1` to build a binary that runs on any x86-64
//! (or the target's baseline), e.g. for a wheel that will be copied to another machine.
fn main() {
    let portable = std::env::var("CHAKASO_PORTABLE").map(|v| v == "1").unwrap_or(false);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("include")
        .file("cpp/gemm.cpp")
        .file("cpp/ops.cpp")
        .file("cpp/attention.cpp")
        .opt_level(3)
        .flag_if_supported("-ffp-contract=fast")
        .flag_if_supported("-fno-math-errno")
        .warnings(true);
    let mut flags = String::from("-O3 -ffp-contract=fast");
    if !portable {
        build.flag_if_supported("-march=native");
        flags.push_str(" -march=native");
    } else {
        flags.push_str(" portable");
    }
    build.define("CK_BUILD_FLAGS", Some(format!("\"{flags}\"").as_str()));
    build.compile("chakaso_kernels");
    for f in ["cpp/gemm.cpp", "cpp/ops.cpp", "cpp/attention.cpp", "include/chakaso_kernels.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=CHAKASO_PORTABLE");
}
