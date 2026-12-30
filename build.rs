/// Compiles the GPU kernels for the CPU when the `gpu-host` feature asks for it (tests).
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=gpu");
    #[cfg(feature = "gpu-host")]
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .flag("-xc++")
        // The kernels read the same memory as integers and as floats.
        .flag("-fno-strict-aliasing")
        .file("gpu/kernels.cu")
        .warnings(false)
        .compile("pfs_gpu_host");
}
