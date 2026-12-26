//! Si los gathers de AVX2 y AVX-512 que LLVM elige con `-march=native` ganan en esta CPU, y dónde se guarda
//! la respuesta.
use crate::cache::user_cache;
use crate::tune::{ARCH_FLAG, Scratch};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::process::{Command, Stdio};

const PROBE: &str = include_str!("tune_gather.c");

/// LLVM los da por rápidos en Skylake y Zen 4 y no en Zen 3, pero en el i5-9500T hacen la capa de mDeBERTa
/// un 10 % más lenta (docs/07 §5.75). Se mide el acceso de la atención relativa (`tune_gather.c`) con y sin
/// ellos, y tienen que ganar por más de un 10 %. Si LLVM no los usa en esta CPU, no hay nada que medir.
///
/// La respuesta entra en la clave de los perfiles y de los objetos guardados. Si cada proceso midiera, en
/// una CPU donde sale ajustado cambiaría de uno a otro, y el perfil que uno calibra lo ignoraría el
/// siguiente. Se mide una vez por CPU y clang, y se guarda en `gather/` de la caché del usuario: borrar esa
/// carpeta hace que se mida otra vez. `OSIRC_GATHER=si|no` fija la respuesta sin medir ni guardar (una
/// construcción reproducible).
pub fn native_gather() -> bool {
    if !cfg!(target_arch = "x86_64") {
        return true;
    }
    match std::env::var("OSIRC_GATHER").as_deref() {
        Ok("si") => true,
        Ok("no") => false,
        _ => {
            let dir = user_cache().map(|c| c.join("gather")).filter(|d| fs::create_dir_all(d).is_ok());
            let file = dir.and_then(|d| Some(d.join(key(&d)?)));
            file.map_or_else(measure, |f| remembered(&f, measure)).unwrap_or(true)
        }
    }
}

/// Lo que puede cambiar la respuesta: la CPU con su microcódigo (el que corrige Downfall frena los
/// gathers), clang y la sonda.
fn key(dir: &Path) -> Option<String> {
    // -### escribe la versión de clang y las opciones de la CPU sin compilar nada. Esas opciones llevan el
    // directorio actual, que por eso es siempre el mismo.
    let clang = Command::new("clang")
        .current_dir(dir)
        .args(["-O3", ARCH_FLAG, "-###", "-S", "-x", "c", "-", "-o", "-"])
        .stdin(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let mut hash = Sha256::new();
    for part in [&b"osirc-gather-v1"[..], cpu().as_bytes(), PROBE.as_bytes(), &clang.stderr] {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    Some(format!("{:x}", hash.finalize()))
}

fn cpu() -> String {
    if cfg!(target_os = "macos") {
        let out = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string", "machdep.cpu.microcode_version"]).output();
        return out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    }
    // Basta el primer procesador, sin lo que cambia de un momento a otro, como la frecuencia.
    let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let stable = ["vendor_id", "cpu family", "model", "model name", "stepping", "microcode"];
    info.lines()
        .take_while(|l| !l.trim().is_empty())
        .filter(|l| l.split(':').next().is_some_and(|k| stable.contains(&k.trim())))
        .collect::<Vec<_>>()
        .join("\n")
}

/// La respuesta guardada en `file`; si no la hay, la de `measure`, que se guarda.
fn remembered(file: &Path, measure: impl FnOnce() -> Option<bool>) -> Option<bool> {
    let parse = |text: &str| match text {
        "si\n" => Some(true),
        "no\n" => Some(false),
        _ => None,
    };
    if let Some(v) = fs::read_to_string(file).ok().and_then(|t| parse(&t)) {
        return Some(v);
    }
    let Ok(mut f) = File::options().read(true).write(true).create(true).truncate(false).open(file) else {
        return measure();
    };
    // De varios procesos a la vez mide uno, y los demás esperan y leen lo que salió. El cerrojo se suelta al
    // cerrar el fichero, también si el proceso muere.
    let _ = f.lock();
    let mut text = String::new();
    if let (Ok(_), Some(v)) = (f.read_to_string(&mut text), parse(&text)) {
        return Some(v);
    }
    let v = measure()?;
    let _ = f.set_len(0).and_then(|()| f.rewind()).and_then(|()| f.write_all(if v { b"si\n" } else { b"no\n" }));
    Some(v)
}

fn measure() -> Option<bool> {
    let dir = std::env::temp_dir().join(format!("osirc-gather-{}", std::process::id()));
    fs::create_dir(&dir).ok()?;
    let scratch = Scratch(dir);
    let dir = &scratch.0;
    fs::write(dir.join("g.c"), PROBE).ok()?;
    let clang = |out: &str, extra: &[&str]| {
        Command::new("clang")
            .current_dir(dir)
            .args(["-O3", ARCH_FLAG, "g.c", "-o", out])
            .args(extra)
            .status()
            .ok()
            .filter(|s| s.success())
    };
    clang("g.s", &["-S"])?;
    if !fs::read_to_string(dir.join("g.s")).ok()?.contains("vgather") {
        return Some(true);
    }
    clang("con", &[])?;
    clang("sin", &["-mno-gather"])?;
    let run = |exe: &str| -> Option<f64> {
        let out = Command::new(dir.join(exe)).output().ok().filter(|o| o.status.success())?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    };
    let (mut con, mut sin) = (f64::MAX, f64::MAX);
    for _ in 0..3 {
        con = con.min(run("con")?);
        sin = sin.min(run("sin")?);
    }
    Some(con * 1.1 < sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    #[test]
    fn the_answer_is_measured_once_and_kept() {
        let tmp = tempfile::tempdir().unwrap();
        for v in [true, false] {
            let file = tmp.path().join(format!("{v}"));
            // Una medida que no se puede hacer no se guarda.
            assert_eq!(remembered(&file, || None), None);
            assert_eq!(remembered(&file, || Some(v)), Some(v));
            assert_eq!(remembered(&file, || panic!("se vuelve a medir")), Some(v));
            // Un fichero a medias o estropeado se vuelve a medir y se corrige.
            for bad in [&b""[..], b"s", b"si", b"no\nsi\n", b"\xff\xfe\n"] {
                fs::write(&file, bad).unwrap();
                assert_eq!(remembered(&file, || Some(!v)), Some(!v));
                assert_eq!(remembered(&file, || panic!("se vuelve a medir")), Some(!v));
            }
        }
        // Sin dónde guardarla, se mide cada vez.
        assert_eq!(remembered(&tmp.path().join("no/existe"), || Some(false)), Some(false));
    }

    #[test]
    fn everyone_gets_the_first_answer() {
        let tmp = tempfile::tempdir().unwrap();
        let (file, count) = (tmp.path().join("a"), AtomicUsize::new(0));
        let ask = |v: bool| {
            remembered(&file, || {
                count.fetch_add(1, Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(30));
                Some(v)
            })
        };
        let all: Vec<_> = std::thread::scope(|s| {
            let ts: Vec<_> = (0..8).map(|i| s.spawn(move || ask(i % 2 == 0))).collect();
            ts.into_iter().map(|t| t.join().unwrap().unwrap()).collect()
        });
        assert_eq!(count.load(Relaxed), 1);
        assert!(all.iter().all(|v| *v == all[0]), "{all:?}");
    }
}
