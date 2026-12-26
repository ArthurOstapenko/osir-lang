//! Las bibliotecas que `osirc run` guarda entre ejecuciones (spec/run.md §4). Cada una es una
//! carpeta con la clave por nombre, que aparece entera o no aparece.
use super::Fuente;
use sha2::{Digest, Sha256};
use std::fs::{self, DirBuilder, File};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};
use tempfile::TempDir;

/// Para qué se compila: una función, con su nombre detrás, o un programa, del que se sabe que tiene un
/// `main` que se puede ejecutar.
pub const FUNCION: &str = "funcion ";
pub const PROGRAMA: &str = "programa";
pub const BIBLIOTECA: &str = "biblioteca";

/// Una biblioteca enlazada, o el objeto del programa si se puede cargar así.
pub const LIB: &str = "programa.lib";
pub const CABECERA: &str = "programa.h";
/// Lo que hay en una entrada, sin contar la suma.
const FICHEROS: [&str; 2] = [LIB, CABECERA];
const SUMA: &str = "suma";
/// Prefijo de las que se están compilando.
const NUEVA: &str = "nueva-";

/// Lo que puede llevar sin cambios algo que se está compilando.
const MUERTA: Duration = Duration::from_secs(120);
const DIA: Duration = Duration::from_secs(24 * 3600);
/// Lo que se conserva una biblioteca sin usarla.
const CADUCA: Duration = Duration::from_secs(30 * 24 * 3600);
/// Lo que ocupan entre todas. Al pasarse se borran las que llevan más tiempo sin usarse.
const BYTES: u64 = 256 << 20;

pub struct Guardadas {
    dir: PathBuf,
    entrada: PathBuf,
}

impl Guardadas {
    /// `que` es [`FUNCION`] y su nombre, [`PROGRAMA`] o [`BIBLIOTECA`].
    pub fn de(dir: PathBuf, fu: &Fuente, que: &str) -> Option<Guardadas> {
        let entrada = dir.join(clave(fu, que)?);
        Some(Guardadas { dir, entrada })
    }

    /// Con la ruta de una entrada, que ya lleva la clave.
    pub fn en(entrada: PathBuf) -> Option<Guardadas> {
        Some(Guardadas { dir: entrada.parent()?.to_path_buf(), entrada })
    }

    pub fn entrada(&self) -> &Path {
        &self.entrada
    }

    /// Lo guardado se carga como código, así que nadie más puede escribir en la carpeta.
    fn segura(&self) -> bool {
        // SAFETY: geteuid no falla ni toca memoria.
        let yo = unsafe { libc::geteuid() };
        fs::metadata(&self.dir).is_ok_and(|m| m.is_dir() && m.uid() == yo && m.mode() & 0o022 == 0)
    }

    /// La ruta de la biblioteca, si está guardada y entera.
    pub fn busca(&self) -> Option<PathBuf> {
        if !self.segura() || !self.entrada.exists() {
            return None;
        }
        let guardada = fs::read_to_string(self.entrada.join(SUMA)).ok();
        if guardada.is_none() || guardada != suma(&self.entrada) {
            let _ = fs::remove_dir_all(&self.entrada);
            return None;
        }
        // La fecha de la carpeta dice cuándo se ha usado.
        let _ = File::open(&self.entrada).and_then(|d| d.set_modified(SystemTime::now()));
        Some(self.entrada.join(LIB)).filter(|p| p.is_file())
    }

    /// Carpeta para compilar. Está dentro para poder guardarla cambiándole el nombre.
    pub fn nueva(&self) -> Option<TempDir> {
        let _ = DirBuilder::new().recursive(true).mode(0o700).create(&self.dir);
        if self.segura() { TempDir::with_prefix_in(NUEVA, &self.dir).ok() } else { None }
    }

    /// Guarda lo compilado en la carpeta `d`, que dio [`Guardadas::nueva`]. Si no puede, la deja
    /// donde está.
    pub fn guarda(&self, d: &Path) -> bool {
        let publica = || {
            if !self.segura() || d.parent() != Some(&self.dir) {
                return None;
            }
            fs::write(d.join(SUMA), suma(d)?).ok()?;
            for e in fs::read_dir(d).ok()?.flatten() {
                if !FICHEROS.iter().chain(&[SUMA]).any(|n| e.file_name() == *n) {
                    let p = e.path();
                    if e.file_type().ok()?.is_dir() { fs::remove_dir_all(p) } else { fs::remove_file(p) }.ok()?;
                }
            }
            // Falla si otro `osirc run` la ha guardado antes.
            fs::rename(d, &self.entrada).ok()
        };
        let bien = publica().is_some();
        if bien {
            self.poda();
        }
        bien
    }

    /// Borra las que sobran y lo que dejó a medias un proceso muerto. Lo demás no se toca.
    fn poda(&self) {
        let mut es: Vec<(Duration, PathBuf)> = fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?.elapsed().unwrap_or_default(), e.path())))
            .collect();
        es.sort();
        let mut ocupan = 0;
        for (edad, p) in es {
            let n = p.file_name().unwrap_or_default().to_string_lossy();
            let sobra = if n.len() == 64 && n.bytes().all(|b| b.is_ascii_hexdigit()) {
                ocupan += FICHEROS.iter().filter_map(|f| fs::metadata(p.join(f)).ok()).map(|m| m.len()).sum::<u64>();
                p != self.entrada && (edad > CADUCA || ocupan > BYTES)
            } else {
                n.starts_with(NUEVA) && edad > DIA
            };
            if sobra {
                let _ = fs::remove_dir_all(&p);
            }
        }
    }
}

/// Cuántas se están compilando en la carpeta donde está `d`, incluida ella. Las que llevan más
/// de dos minutos sin cambios son restos de un proceso muerto.
pub fn en_marcha(d: &Path) -> usize {
    let viva = |e: &fs::DirEntry| {
        let edad = e.metadata().and_then(|m| m.modified()).map(|t| t.elapsed().unwrap_or_default());
        e.file_name().to_string_lossy().starts_with(NUEVA) && edad.is_ok_and(|t| t < MUERTA)
    };
    d.parent().and_then(|p| fs::read_dir(p).ok()).map_or(0, |es| es.flatten().filter(viva).count())
}

/// Borra una carpeta que se estaba compilando. Nunca otra cosa.
pub fn descarta(d: &Path) {
    if d.file_name().is_some_and(|n| n.to_string_lossy().starts_with(NUEVA)) {
        let _ = fs::remove_dir_all(d);
    }
}

fn suma(d: &Path) -> Option<String> {
    let mut h = Sha256::new();
    let mut hay = false;
    for f in FICHEROS {
        if let Ok(b) = fs::read(d.join(f)) {
            pon(&mut h, f.as_bytes());
            pon(&mut h, &b);
            hay = true;
        }
    }
    hay.then(|| format!("{:x}", h.finalize()))
}

/// Con la longitud delante, dos listas distintas no dan el mismo texto.
fn pon(h: &mut Sha256, b: &[u8]) {
    h.update((b.len() as u64).to_le_bytes());
    h.update(b);
}

/// Cambia si cambia algo de lo que depende lo compilado: el programa, `osirc`, `clang`, la
/// CPU (se compila para esta) o las variables que lee `osirc`.
fn clave(fu: &Fuente, que: &str) -> Option<String> {
    static EQUIPO: OnceLock<Option<String>> = OnceLock::new();
    let mut h = Sha256::new();
    pon(&mut h, b"osirc-run-5");
    pon(&mut h, EQUIPO.get_or_init(equipo).as_ref()?.as_bytes());
    pon(&mut h, que.as_bytes());
    for t in [&fu.osir, &fu.recetas, fu.unidades.as_ref().unwrap_or(&String::new())] {
        pon(&mut h, t.as_bytes());
    }
    Some(format!("{:x}", h.finalize()))
}

/// Con qué se compila y para qué CPU.
fn equipo() -> Option<String> {
    let mut h = Sha256::new();
    huella(&mut h, &std::env::current_exe().ok()?)?;
    for c in clangs() {
        if huella(&mut h, &c).is_none() {
            pon(&mut h, b"");
        }
    }
    let mut vars: Vec<_> = std::env::vars_os()
        .filter(|(n, _)| n.as_bytes().starts_with(b"OSIR") && n != super::super::GUARDADAS)
        .collect();
    vars.sort();
    for (n, v) in vars {
        pon(&mut h, n.as_bytes());
        pon(&mut h, v.as_bytes());
    }
    pon(&mut h, cpu().as_bytes());
    Some(format!("{:x}", h.finalize()))
}

/// Un ejecutable, por su ruta, su tamaño y su fecha: leerlo entero costaría milisegundos.
fn huella(h: &mut Sha256, p: &Path) -> Option<()> {
    let m = fs::metadata(p).ok()?;
    pon(h, p.as_os_str().as_bytes());
    pon(h, format!("{} {} {}", m.len(), m.mtime(), m.mtime_nsec()).as_bytes());
    Some(())
}

/// El `clang` del `PATH`. En macOS suele ser un lanzador del de Xcode, que también cuenta.
fn clangs() -> Vec<PathBuf> {
    let ruta = std::env::var_os("PATH").unwrap_or_default();
    let mut v: Vec<_> = std::env::split_paths(&ruta).map(|d| d.join("clang")).find(|p| p.is_file()).into_iter().collect();
    if cfg!(target_os = "macos") {
        let dev = std::env::var_os("DEVELOPER_DIR")
            .map(PathBuf::from)
            .or_else(|| fs::read_link("/var/db/xcode_select_link").ok())
            .unwrap_or_else(|| "/Applications/Xcode.app/Contents/Developer".into());
        v.extend(["Toolchains/XcodeDefault.xctoolchain/usr/bin/clang", "usr/bin/clang"].map(|c| dev.join(c)));
    }
    v
}

#[cfg(target_os = "macos")]
fn cpu() -> String {
    let mut b = [0u8; 128];
    let mut n = b.len();
    // SAFETY: el nombre acaba en 0 y `n` es el tamaño del búfer.
    let r = unsafe {
        libc::sysctlbyname(c"machdep.cpu.brand_string".as_ptr(), b.as_mut_ptr().cast(), &mut n, std::ptr::null_mut(), 0)
    };
    String::from_utf8_lossy(&b[..if r == 0 { n } else { 0 }]).into_owned()
}

/// Modelo e instrucciones del primer procesador.
#[cfg(target_os = "linux")]
fn cpu() -> String {
    use std::io::{BufRead, BufReader};
    let Ok(f) = File::open("/proc/cpuinfo") else { return String::new() };
    let claves = ["model name", "flags", "Features", "CPU implementer", "CPU variant", "CPU part"];
    let lineas = BufReader::new(f).lines().map_while(Result::ok).take_while(|l| !l.is_empty());
    lineas.filter(|l| claves.iter().any(|c| l.starts_with(c))).collect::<Vec<_>>().join("\n")
}
