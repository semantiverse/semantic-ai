//! Embeds `catalog/private.yaml` when it exists (it is git-ignored): writes
//! `$OUT_DIR/private_catalog.rs` with `PRIVATE: Option<&str>`.

use std::path::PathBuf;

fn main() {
    // A directory is scanned for any change, so adding or removing the file reruns this.
    println!("cargo:rerun-if-changed=catalog");
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let private = dir.join("catalog").join("private.yaml");
    let code = match private.is_file() {
        true => format!(
            "/// The private catalog file, embedded at build time.\n\
             pub const PRIVATE: Option<&str> = Some(include_str!({:?}));\n",
            private.display().to_string()
        ),
        false => "/// No private catalog file at build time.\n\
                  pub const PRIVATE: Option<&str> = None;\n"
            .to_string(),
    };
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("private_catalog.rs");
    if std::fs::read_to_string(&out).ok().as_deref() != Some(code.as_str()) {
        std::fs::write(out, code).unwrap();
    }
}
