//! Une `runtime/osir_io.c` al intérprete: un programa interpretado hace su entrada y salida con
//! el mismo código que uno compilado. Donde no se puede, `osir-run` se queda sin `io.*`.
use std::env::var;
use std::process::Command;

fn main() {
    let fuente = "../../runtime/osir_io.c";
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={fuente}");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rustc-check-cfg=cfg(con_es, con_jit)");
    let es = |v: &str, vs: &[&str]| var(v).is_ok_and(|x| vs.contains(&x.as_str()));
    // Dónde se sabe pedir memoria ejecutable y qué instrucciones poner en ella (`src/jit.rs`).
    if es("CARGO_CFG_TARGET_OS", &["macos", "linux", "android"]) && es("CARGO_CFG_TARGET_ARCH", &["aarch64", "x86_64"]) {
        println!("cargo:rustc-cfg=con_jit");
    }
    let hecho = es("CARGO_CFG_TARGET_OS", &["macos", "linux"])
        && es("CARGO_CFG_TARGET_ARCH", &["aarch64", "x86_64"])
        && var("HOST") == var("TARGET");
    if !hecho {
        return;
    }
    let sale = var("OUT_DIR").expect("OUT_DIR");
    let (objeto, junta) = (format!("{sale}/osir_io.o"), format!("{sale}/libosir_run_io.a"));
    let bien = |c: &mut Command| c.status().is_ok_and(|s| s.success());
    // `osirc` usa `clang`; `cc` está siempre, porque con él enlaza Rust.
    let compila = |cc: &str| bien(Command::new(cc).args(["-O2", "-fPIC", "-pthread", "-DOSIR_IO_NODES", "-c", fuente, "-o", &objeto]));
    let _ = std::fs::remove_file(&junta);
    let compilado = var("CC").is_ok_and(|cc| compila(&cc)) || compila("clang") || compila("cc");
    if compilado && bien(Command::new("ar").args(["crs", &junta, &objeto])) {
        println!("cargo:rustc-link-search=native={sale}");
        println!("cargo:rustc-link-lib=static=osir_run_io");
        println!("cargo:rustc-cfg=con_es");
    } else {
        println!("cargo:warning=osirc run compilará los programas con `io.*`: no se pudo compilar {fuente}");
    }
}
