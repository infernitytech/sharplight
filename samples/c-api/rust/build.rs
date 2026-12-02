//! Links the Sharplight library. SHARPLIGHT_LIB_DIR is the `lib/` folder of a C API package (sharplight-c-<version>-<rid>), or the
//! output of `dotnet publish src/Sharplight.Native`.
use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=SHARPLIGHT_LIB_DIR");
    let dir = env::var("SHARPLIGHT_LIB_DIR").expect("set SHARPLIGHT_LIB_DIR to the folder of the Sharplight library");
    println!("cargo:rustc-link-search=native={dir}");
    // libSharplight.Native.so / .dylib, or the import library Sharplight.Native.lib on Windows.
    println!("cargo:rustc-link-lib=dylib=Sharplight.Native");
    // Linux and macOS: find the library in that folder at run time. Windows: put the folder on PATH or copy the DLLs next to the program.
    if env::var("CARGO_CFG_TARGET_OS").map(|os| os != "windows").unwrap_or(true) {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
