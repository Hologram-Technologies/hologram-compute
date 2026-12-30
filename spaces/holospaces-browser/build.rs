//! The x86-64 core's compiled blocks are added to this module's function table
//! as the guest runs (`PageBlocks` in `src/lib.rs`). The linker fixes the
//! table's size unless it is told to leave it growable.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        println!("cargo:rustc-link-arg=--growable-table");
    }
}
