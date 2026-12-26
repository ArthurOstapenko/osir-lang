//! El proceso que compila para `osirc run` (spec/run.md §4). Va aparte para que la biblioteca
//! quede guardada aunque el intérprete acabe antes: entonces termina solo, con un tiempo
//! máximo, y no deja nada a medias. Es este mismo `osirc` con una orden interna.
//!
//! Hace lo mismo que `build-lib`, con sus mismas órdenes por separado: `emit-llvm`, `emit-bindings` y
//! `clang -c`. Así van a la vez las que pueden y sobra el enlazador si el objeto se puede cargar
//! ([`Objeto`]). Si algo no sale, lo hace `build-lib` entero, que además dice por qué.
use super::guardadas::{self, CABECERA, Guardadas, LIB};
use super::objeto::{self, Objeto};
use super::{PASO, abre, quita_sobras};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Como `cache::MATH`: con `-lm`, en Linux se usan las `exp`, `log` y `pow` nuevas de glibc.
const MATES: &[&str] = if cfg!(target_os = "linux") { &["-Wl,--as-needed", "-lm"] } else { &[] };
const INTERNA: &str = "--vigila";
/// Otra orden interna, que escribe las opciones de `clang -c`.
const OPCIONES: &str = "--opciones";
/// Lo que puede seguir compilando cuando `osirc run` ya ha acabado.
const TOPE: Duration = Duration::from_secs(60);
/// Lo que puede tardar macOS en revisar la biblioteca, en segundos. Suele ser menos de uno.
const REVISION: u32 = 10;

/// Lo que se genera por el camino.
const LLVM: &str = "programa.ll";
const OBJETO: &str = "programa.o";
const IO: &str = "io.o";

/// La orden que compila en `dir` y guarda el resultado en `entrada`, si la hay. Faltan las opciones de
/// `osirc` para compilar. Con `padre` 0 nadie la espera. `que` dice para qué, como en
/// [`Guardadas::de`].
pub fn orden(dir: &Path, entrada: Option<&Path>, padre: u32, que: &str) -> std::io::Result<Command> {
    let mut o = Command::new(std::env::current_exe()?);
    o.args(["run", INTERNA, &padre.to_string(), &TOPE.as_millis().to_string()]);
    o.arg(dir).arg(entrada.unwrap_or(Path::new(""))).arg(que);
    Ok(o)
}

/// Si este proceso es un vigilante, hace su trabajo y devuelve el código de salida.
pub fn vigila() -> Option<i32> {
    let mut a = std::env::args_os().skip(1);
    if a.next()? != "run" {
        return None;
    }
    let orden = a.next()?;
    if orden == OPCIONES {
        print!("{}", super::opciones_clang().join("\n"));
        return Some(0);
    }
    if orden != INTERNA {
        return None;
    }
    Some(trabaja(a).unwrap_or(2))
}

fn trabaja(mut a: impl Iterator<Item = OsString>) -> Option<i32> {
    let mut numero = || a.next()?.to_str()?.parse::<u64>().ok();
    let (padre, tope) = (numero()?, Duration::from_millis(numero()?));
    let (dir, entrada, que) = (PathBuf::from(a.next()?), PathBuf::from(a.next()?), a.next()?);
    // SAFETY: setpgid no toca memoria. Quien lo lanza ya lo hace jefe de su grupo; se repite porque
    // `corta` acaba con el grupo entero.
    unsafe { libc::setpgid(0, 0) };
    let mut t = Trabajo { dir, entrada, opciones: a.collect(), padre, tope, desde: None };
    let codigo = t.compila(que.to_str()?)?;
    let guardada = codigo == 0 && Guardadas::en(t.entrada.clone()).is_some_and(|g| g.guarda(&t.dir));
    if t.solo() {
        let lib = t.entrada.join(LIB);
        if guardada && !fs::read(&lib).is_ok_and(|b| objeto::es(&b)) {
            // macOS revisa una biblioteca la primera vez que se carga. Mejor ahora que en la
            // próxima ejecución. Si la borran a mitad, `dlopen` no vuelve nunca: la alarma acaba
            // con este proceso, que ya no tiene nada pendiente.
            // SAFETY: signal y alarm no tocan memoria.
            unsafe {
                libc::signal(libc::SIGALRM, libc::SIG_DFL);
                libc::alarm(REVISION);
            }
            let _ = abre(&lib);
        }
        guardadas::descarta(&t.dir);
    }
    Some(codigo)
}

struct Trabajo {
    dir: PathBuf,
    entrada: PathBuf,
    opciones: Vec<OsString>,
    padre: u64,
    tope: Duration,
    /// Desde cuándo no lo espera nadie.
    desde: Option<Instant>,
}

/// Lo que sale de `osirc`, antes de compilarlo.
struct Generado {
    ll: String,
    /// Con qué se llama a `clang -c`.
    clang: Vec<String>,
    /// La cabecera, que se sigue haciendo.
    cabecera: Hijo,
}

/// Un proceso que, si ya no hace falta, se para.
struct Hijo(Child);

impl Drop for Hijo {
    fn drop(&mut self) {
        // Si ya ha acabado, no hace nada.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Trabajo {
    /// Deja la biblioteca y su cabecera en la carpeta. Da el código de salida de `osirc`.
    fn compila(&mut self, que: &str) -> Option<i32> {
        let enteros = quita_sobras(&self.dir, que);
        // La ablación necesita los descriptores del runtime, incluso con un solo hilo.
        let captura = std::env::var_os("OSIRC_ABLACION").is_some() && self.entrada.as_os_str().is_empty();
        if captura {
            self.opciones.push("--target=auto".into());
        }
        match if captura { None } else { self.genera() } {
            Some(g) => {
                if self.junta(g).is_some() {
                    return Some(0);
                }
            }
            // Por si el fallo es de lo que se ha quitado.
            None => enteros.into_iter().flatten().try_for_each(|(f, t)| fs::write(f, t)).ok()?,
        }
        let mut o = self.orden(std::env::current_exe().ok()?);
        o.arg("build-lib").arg("--advice=off").args(&self.opciones).arg("-o").arg(LIB);
        let mut h = Hijo(o.spawn().ok()?);
        Some(self.espera(&mut h)?.code().unwrap_or(1))
    }

    /// Los temporales de `osirc` y de `clang` van a la carpeta que se borra: si los matan a mitad, no
    /// los pueden borrar ellos.
    fn orden(&self, programa: impl AsRef<OsStr>) -> Command {
        let mut o = Command::new(programa);
        o.env("TMPDIR", &self.dir).current_dir(&self.dir);
        o
    }

    /// Lo que falle se repite con `build-lib`, y es él quien lo cuenta.
    fn lanza(&self, o: &mut Command) -> Option<Hijo> {
        o.stderr(Stdio::null()).spawn().ok().map(Hijo)
    }

    fn genera(&mut self) -> Option<Generado> {
        let osirc = std::env::current_exe().ok()?;
        let sin_unidades = self.opciones.iter().filter(|o| !o.as_encoded_bytes().starts_with(b"--units"));
        let mut o = self.orden(&osirc);
        let cabecera = self.lanza(o.args(["emit-bindings", "--lang=c"]).args(sin_unidades).args(["-o", CABECERA]))?;
        // En x86-64 las decide una prueba, que compila y mide: va aparte para poder pararla.
        let prueba = if cfg!(target_arch = "x86_64") {
            let mut o = self.orden(&osirc);
            o.args(["run", OPCIONES]).stdout(fs::File::create(self.dir.join("opciones")).ok()?);
            Some(self.lanza(&mut o)?)
        } else {
            None
        };
        let mut o = self.orden(&osirc);
        let ll = self.lanza(o.arg("emit-llvm").args(&self.opciones).args(["-o", LLVM]))?;
        let ll = self.acaba(ll);
        // Se espera aunque lo otro haya fallado: su `clang` seguiría escribiendo en la carpeta.
        let clang = match prueba.map(|h| self.acaba(h)) {
            Some(bien) => {
                bien?;
                fs::read_to_string(self.dir.join("opciones")).ok()?.lines().map(String::from).collect()
            }
            None => super::opciones_clang().into_iter().map(String::from).collect(),
        };
        ll?;
        Some(Generado { ll: fs::read_to_string(self.dir.join(LLVM)).ok()?, clang, cabecera })
    }

    /// Lo compila, y lo deja como se vaya a cargar.
    fn junta(&mut self, Generado { ll, clang, cabecera }: Generado) -> Option<()> {
        // El runtime de hilos, que también lleva la reutilización entre llamadas, lo pone `build-lib`.
        if ll.contains("@osir_rt_") {
            return None;
        }
        let mut o = self.orden("clang");
        let programa = self.lanza(o.args(&clang).args([LLVM, "-o", OBJETO]))?;
        self.acaba(programa)?;
        self.acaba(cabecera)?;
        let [programa, lib] = [OBJETO, LIB].map(|f| self.dir.join(f));
        if objeto::lee(&programa).and_then(|b| Objeto::carga(&b)).is_some() {
            return fs::rename(programa, lib).ok();
        }
        // La entrada y salida, como al cargarlo, es la que ya lleva `osirc`.
        let mut o = self.orden("clang");
        o.args(["-shared", "-pthread", OBJETO, "-o", LIB]);
        if ll.contains("@osir_io_") {
            fs::write(self.dir.join(IO), osir_run::OBJETO?).ok()?;
            o.arg(IO);
        }
        let enlaza = self.lanza(o.args(MATES))?;
        self.acaba(enlaza)
    }

    /// `None` si acaba mal.
    fn acaba(&mut self, mut h: Hijo) -> Option<()> {
        self.espera(&mut h)?.success().then_some(())
    }

    fn espera(&mut self, h: &mut Hijo) -> Option<ExitStatus> {
        loop {
            if let Some(e) = h.0.try_wait().ok()? {
                return Some(e);
            }
            if self.solo() && self.desde.get_or_insert_with(Instant::now).elapsed() > self.tope {
                corta(&self.dir, &mut h.0);
            }
            std::thread::sleep(PASO);
        }
    }

    fn solo(&self) -> bool {
        // SAFETY: getppid no toca memoria.
        unsafe { libc::getppid() as u64 != self.padre }
    }
}

/// Acaba con todo lo que ha lanzado y consigo mismo. `h` es a quien esperaba.
fn corta(dir: &Path, h: &mut Child) {
    // SAFETY: signal y kill no tocan memoria. El grupo 0 es el propio.
    unsafe {
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
        libc::kill(0, libc::SIGTERM);
    }
    // `clang` aprovecha para borrar sus temporales.
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(1) && matches!(h.try_wait(), Ok(None)) {
        std::thread::sleep(PASO);
    }
    guardadas::descarta(dir);
    // SAFETY: como arriba.
    unsafe { libc::kill(0, libc::SIGKILL) };
}
