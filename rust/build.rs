fn main()
{
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = std::path::PathBuf::from(&crate_dir).join("include");
    std::fs::create_dir_all(&out_dir).unwrap();

    cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_language(cbindgen::Language::C)
        .with_include_guard("FASTEMBED_FFI_H")
        .with_pragma_once(false)
        .with_documentation(true)
        .rename_item("EmbedderHandle", "FembedHandle")
        .generate()
        .expect("cbindgen failed")
        .write_to_file(out_dir.join("fastembed_ffi.h"));

    // Re-run if FFI surface changes
    println!("cargo:rerun-if-changed=src/ffi.rs");
}
