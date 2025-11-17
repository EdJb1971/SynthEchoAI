fn main() {
    // Link to the C++ library
    println!("cargo:rustc-link-lib=static=synth_echo_core_lib");
    println!("cargo:rustc-link-search=native=../cpp_core/build/Release");

    // Link ONNX Runtime
    println!("cargo:rustc-link-lib=onnxruntime");
    println!("cargo:rustc-link-search=native=../cpp_core/deps/onnxruntime-win-x64-1.16.3/lib");

    // TODO: Re-enable bindgen when network issues are resolved
    // println!("cargo:rerun-if-changed=wrapper.h");
    // let bindings = bindgen::Builder::default()
    //     .header("wrapper.h")
    //     .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
    //     .generate()
    //     .expect("Unable to generate bindings");
    // let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    // bindings
    //     .write_to_file(out_path.join("bindings.rs"))
    //     .expect("Couldn't write bindings!");
}