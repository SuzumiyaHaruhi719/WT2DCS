use std::{env, fs, io, path::PathBuf};
fn main() -> io::Result<()> {
    let path = "../../../src/wt2dcs/fits";
    println!("cargo:rerun-if-changed={path}");
    let mut pairs = vec![];
    for f in fs::read_dir(path)? {
        let f = f?
            .file_name()
            .into_string()
            .map_err(|_| io::ErrorKind::InvalidData)?;
        if let Some(k) = f.strip_suffix(".json.gz") {
            pairs.push(format!(r#"{k:?} => Some(include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/{path}/{f}"))),"#));
        }
    }
    pairs.sort();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo build directory"));
    fs::write(
        out.join("fits.rs"),
        format!("match pair {{ {} _=>None }}", pairs.join("\n")),
    )
}
