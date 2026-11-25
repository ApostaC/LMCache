// SPDX-License-Identifier: Apache-2.0

//! Compiles the unmodified C++ `TTLLock` from `csrc/lmcache_native/` plus the
//! C ABI shim in `cpp/` into a static library linked into the extension.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let native = manifest.join("../../csrc/lmcache_native");
    let sources = [
        manifest.join("cpp/ttl_lock_ffi.cpp"),
        native.join("ttl_lock.cpp"),
    ];
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(&native)
        .files(&sources)
        .warnings(true)
        .compile("lmcache_ttl_lock_ffi");
    for path in sources.iter().chain([&native.join("ttl_lock.h")]) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}
