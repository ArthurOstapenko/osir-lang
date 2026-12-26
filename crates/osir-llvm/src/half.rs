//! `f16` nativo en x86-64: hace falta AVX512-FP16 y un clang que sepa generarlo.
//!
//! clang 18 conoce las instrucciones, pero se cuelga (`SIGSEGV` en «Early Machine Loop Invariant Code
//! Motion») con casi cualquier operación vectorial entre un `f16` y una constante: `x * 0.5`, `x < 1`.
//! LLVM difunde la constante dentro de la instrucción y, al sacarla del bucle, no sabe con qué difundir
//! 16 bits. Una constante aparece también al integrar una función, así que no basta con cambiar lo que
//! emite OSIR. Con un clang así se trabaja como en las CPU sin AVX512-FP16, con enteros y `f32`.
use std::process::{Command, Stdio};

/// Dos bucles que cuelgan a clang 18.
const PROBE: &str = r"
define void @f(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %n) {
entry:
  br label %l
l:
  %i = phi i64 [ 0, %entry ], [ %j, %l ]
  %px = getelementptr inbounds half, ptr %x, i64 %i
  %a = load half, ptr %px
  %m = fmul half %a, 0xH3E66
  %py = getelementptr inbounds half, ptr %y, i64 %i
  store half %m, ptr %py
  %j = add nuw i64 %i, 1
  %e = icmp eq i64 %j, %n
  br i1 %e, label %p, label %l
p:
  br label %k
k:
  %u = phi i64 [ 0, %p ], [ %v, %k ]
  %qx = getelementptr inbounds half, ptr %x, i64 %u
  %b = load half, ptr %qx
  %c = fcmp olt half %b, 0xH3E66
  %o = zext i1 %c to i8
  %pz = getelementptr inbounds i8, ptr %z, i64 %u
  store i8 %o, ptr %pz
  %v = add nuw i64 %u, 1
  %g = icmp eq i64 %v, %n
  br i1 %g, label %d, label %k
d:
  ret void
}
";

/// La opción de clang que fija si se usa AVX512-FP16, la misma con la que cuenta el IR que se emite.
/// Vacía si la CPU no lo tiene. Hay que darla al compilar el IR.
///
/// Solo en las CPU que lo tienen se pregunta a clang, una vez por proceso. Si no se puede ejecutar, no se usa.
/// Hasta el 18 basta la versión: probarlo dejaría un volcado cada vez en los equipos que los guardan.
pub fn half_flags() -> &'static [&'static str] {
    if !crate::arch::is_x86_64() {
        return &[];
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512fp16") {
        static WORKS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let works = *WORKS.get_or_init(|| clang_version().is_some_and(|v| v > 18) && compiles_half("-march=native"));
        return if works { &["-mavx512fp16"] } else { &["-mno-avx512fp16"] };
    }
    &[]
}

/// ¿Hay que evitar las operaciones en `half`? En x86-64 solo AVX512-FP16 las tiene.
pub(crate) fn soft_half() -> bool {
    crate::arch::is_x86_64() && half_flags() != ["-mavx512fp16"]
}

/// El primer número de la versión de clang.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn clang_version() -> Option<u32> {
    let out = Command::new("clang").arg("--version").output().ok()?;
    major(&String::from_utf8_lossy(&out.stdout))
}

fn major(text: &str) -> Option<u32> {
    text.split_once("clang version ")?.1.split('.').next()?.parse().ok()
}

/// ¿Compila clang la sonda para la CPU de `arch`?
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn compiles_half(arch: &str) -> bool {
    use std::io::Write;
    let run = || {
        // Sin informes ni volcados: que se cuelgue es una de las dos respuestas.
        let mut clang = Command::new("clang")
            .current_dir(std::env::temp_dir())
            .args(["--target=x86_64-unknown-linux-gnu", arch, "-O3", "-w", "-Wno-override-module", "-fno-crash-diagnostics", "-S", "-x", "ir", "-", "-o", "-"])
            .envs([("LLVM_DISABLE_SYMBOLIZATION", "1"), ("LLVM_DISABLE_CRASH_REPORT", "1")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        // Si clang muere sin leerla, lo dice su salida.
        let _ = clang.stdin.take()?.write_all(PROBE.as_bytes());
        clang.wait_with_output().ok()
    };
    run().is_some_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("vmulph"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_version_of_clang() {
        assert_eq!(major("Ubuntu clang version 18.1.3 (1ubuntu1)\nTarget: x86_64-pc-linux-gnu"), Some(18));
        assert_eq!(major("clang version 20.1.0"), Some(20));
        assert_eq!(major("Apple clang version 21.0.0 (clang-2100.4.1.1)"), Some(21));
        assert_eq!(major("gcc (Ubuntu 13.2.0)"), None);
    }

    #[test]
    fn the_probe_tells_native_code_from_none() {
        if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("[skip] sin clang");
            return;
        }
        // Zen 3 no tiene AVX512-FP16, y una CPU que no existe no compila.
        assert!(!compiles_half("-march=znver3"));
        assert!(!compiles_half("-march=no-existe"));
        // Con Sapphire Rapids depende de clang: el 18 se cuelga. Que no haya más respuestas.
        let works = compiles_half("-march=sapphirerapids");
        assert_eq!(works, compiles_half("-march=sapphirerapids"));
        eprintln!("f16 nativo con este clang: {works}");
        if !cfg!(target_arch = "x86_64") {
            assert!(half_flags().is_empty() && !soft_half());
        }
    }
}
