//! Link with `link.ld` (one output section, entry first, no data sections)
//! into a non-PIE static image based at 0, so every internal reference is
//! resolved PC-relative at link time and the extracted bytes need no loader.
fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo:rustc-link-arg=-T{dir}/link.ld");
    println!("cargo:rustc-link-arg=--no-pie");
    println!("cargo:rustc-link-arg=--no-dynamic-linker");
    println!("cargo:rerun-if-changed=link.ld");
}
