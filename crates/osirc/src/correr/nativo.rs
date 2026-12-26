//! Paso de `osirc run` a código nativo (spec/run.md §4). Un hilo aparte lanza en otro proceso este
//! mismo `osirc`, que compila como `build-lib` ([`vigilante`]), carga lo compilado y repite la
//! llamada desde los argumentos originales. Mientras, el intérprete sigue: vale el que
//! acabe antes. La biblioteca se guarda para la próxima vez. Lo que el intérprete no admite
//! se compila sin esperar. Un programa con `main` no se puede repetir: se interpreta una vez y
//! sus funciones se cambian por las compiladas ([`programa`]). Aquí no se genera código ni se
//! cambia cómo lo hace `build-lib`.
mod guardadas;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod objeto;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[path = "nativo/sin_objeto.rs"]
mod objeto;
mod vigilante;

pub use vigilante::vigila;

use super::{Llamada, opciones_clang, recetas};
use guardadas::{BIBLIOTECA, FUNCION, Guardadas, LIB, PROGRAMA};
use objeto::Objeto;
use osir_run::abi::{self, Dado, Registros};
use osir_run::{Arg, Datos, Direccion, Firma, K, Llegada, Param, Programa};
use std::collections::HashSet;
use std::ffi::{CString, c_int, c_void};
use std::fs::{self, File};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// Lo que hay que haber ejecutado antes de compilar. Con 5 ms los programas largos acaban 5 ms antes,
/// pero los cortos ya lo notan.
const UMBRAL: Duration = Duration::from_millis(10);
/// Cada cuánto se mira si ha acabado un paso de la compilación.
const PASO: Duration = Duration::from_millis(1);
/// Lo mismo con una ejecución nativa, que puede durar mucho: se empieza en `PASO` y se dobla.
const PASO_LARGO: Duration = Duration::from_millis(32);
/// Desde cuánta memoria entre los dos se aparta el intérprete ([`aparta`]): lo que tiene de caché un M4, o cada
/// mitad de un Ryzen 5 3600. Con menos no se estorban.
const MUCHA: u64 = 16 << 20;
/// Compilaciones que pueden quedar a la vez cuando `osirc run` ya ha acabado.
const SUELTAS: usize = 2;

/// Lo que dice `build-lib`, en la carpeta donde se compila.
const AVISOS: &str = "avisos";

/// Descriptores en los que se busca algo pendiente al volver de una función con `io.post`.
const DESCRIPTORES: i32 = 1024;

/// Lo que hace falta para compilar el mismo programa.
pub struct Fuente {
    pub osir: String,
    pub recetas: String,
    pub unidades: Option<String>,
}

/// Los ficheros con los que se compila en una carpeta.
const OSIR: &str = "programa.osir";
const RECETAS: &str = "recetas.osir";

/// Deja en `dir` solo las funciones a las que llega lo que se va a ejecutar: compilarlas todas
/// costaría más. Devuelve los ficheros que cambia, como estaban.
fn quita_sobras(dir: &Path, que: &str) -> Option<[(PathBuf, String); 2]> {
    let raiz = if que == PROGRAMA { "main" } else { que.strip_prefix(FUNCION)? };
    let [osir, recetas] = [OSIR, RECETAS].map(|f| dir.join(f));
    let programa = fs::read_to_string(&osir).ok()?;
    // Sin recetas no hay fichero.
    let otras = fs::read_to_string(&recetas).unwrap_or_default();
    let [a, b] = recetas::sin_sobras(raiz, &programa, &otras)?;
    fs::write(&osir, a).ok()?;
    if !otras.is_empty() {
        fs::write(&recetas, b).ok()?;
    }
    Some([(osir, programa), (recetas, otras)])
}

/// Algo que compilar y dónde se guarda.
type Encargo = (Fuente, Guardadas);

/// Una ejecución nativa: lo que tarda, los valores devueltos y los slices escritos.
pub struct Vuelta {
    pub us: f64,
    pub rs: Vec<(K, u64)>,
    pub escritos: Vec<Option<Datos>>,
}

pub enum Fallo {
    /// Una comprobación del código nativo ha atrapado.
    Trampa,
    /// No se puede ejecutar en nativo, y por qué.
    NoHay(String),
}

pub struct Nativo {
    /// `true` cuando el intérprete ya sobra: el nativo ha acabado una ejecución, o la va a acabar él.
    pub para: Arc<AtomicBool>,
    compila: Arc<Mutex<Compilacion>>,
    pide: Sender<()>,
    llega: Receiver<Result<Vuelta, String>>,
    /// Hay una ejecución en marcha o sin recoger.
    pendiente: bool,
}

/// Lo que hay que deshacer si el intérprete acaba antes.
#[derive(Default)]
struct Compilacion {
    cancelada: bool,
    hijo: Option<Child>,
    dir: Option<TempDir>,
    /// Lo que se compila se va a guardar.
    guardable: bool,
}

impl Nativo {
    /// `dir` es donde se guardan las bibliotecas. Con `ya`, compila sin esperar a que el
    /// trabajo dure.
    pub fn nuevo(ll: Arc<Llamada>, fuente: Fuente, dir: Option<PathBuf>, ya: bool) -> Nativo {
        let (pide, pedido) = channel();
        let (deja, llega) = channel();
        let para = Arc::new(AtomicBool::new(false));
        let compila = Arc::new(Mutex::new(Compilacion::default()));
        let (listo, c, desde) = (para.clone(), compila.clone(), Instant::now());
        let trabajo = move || {
            let que = format!("{FUNCION}{}", ll.nombre);
            let g = dir.and_then(|d| Guardadas::de(d, &fuente, &que));
            let umbral = if ya { Duration::ZERO } else { UMBRAL };
            let f = match prepara(&ll, &fuente, (&que, g.as_ref()), umbral, &c, &pedido) {
                Ok(Some(f)) => f,
                Ok(None) => return,
                Err(e) => {
                    let _ = deja.send(Err(e));
                    return;
                }
            };
            trampas::instala();
            if !ya {
                aparta(&ll, desde.elapsed(), &listo);
            }
            loop {
                let v = f.llama(&ll);
                if deja.send(Ok(v)).is_err() {
                    return;
                }
                listo.store(true, SeqCst);
                if pedido.recv().is_err() {
                    return;
                }
            }
        };
        // La misma pila que tiene el hilo principal de un programa en C.
        let hilo = std::thread::Builder::new().stack_size(8 << 20).spawn(trabajo);
        // Sin hilo, `llega` queda desconectado y se sigue interpretando.
        drop(hilo);
        Nativo { para, compila, pide, llega, pendiente: true }
    }

    /// Espera a la ejecución nativa en marcha, o pide otra.
    pub fn vuelta(&mut self) -> Result<Vuelta, Fallo> {
        let no_hay = || Fallo::NoHay("no se pudo crear el hilo".into());
        if !self.pendiente {
            self.pide.send(()).map_err(|_| no_hay())?;
        }
        self.pendiente = false;
        let mut paso = PASO;
        loop {
            match self.llega.recv_timeout(paso) {
                Ok(r) => return r.map_err(Fallo::NoHay),
                Err(RecvTimeoutError::Disconnected) => return Err(no_hay()),
                Err(RecvTimeoutError::Timeout) if trampas::ha_atrapado() => return Err(Fallo::Trampa),
                Err(RecvTimeoutError::Timeout) => paso = PASO_LARGO.min(2 * paso),
            }
        }
    }
}

impl Drop for Nativo {
    /// Deja que la compilación termine por su cuenta si se va a guardar. Si no, la para y borra
    /// sus ficheros. Una llamada nativa no se puede detener: su hilo acaba con el proceso.
    fn drop(&mut self) {
        let mut c = bloquea(&self.compila);
        c.cancelada = true;
        if !c.suelta() {
            c.limpia();
        }
    }
}

impl Compilacion {
    fn suelta(&mut self) -> bool {
        let sigue = |d: &TempDir| self.guardable && guardadas::en_marcha(d.path()) <= SUELTAS;
        if self.hijo.is_none() || !self.dir.as_ref().is_some_and(sigue) {
            return false;
        }
        self.hijo = None;
        // El vigilante la guarda o la borra.
        let _ = self.dir.take().map(TempDir::keep);
        true
    }

    fn limpia(&mut self) {
        if let Some(mut h) = self.hijo.take() {
            // SAFETY: kill no toca memoria. El hijo es el jefe de su grupo y aún no se ha
            // recogido, así que su número no puede ser de otro proceso. Alcanza a `clang`.
            unsafe { libc::kill(-(h.id() as libc::pid_t), libc::SIGKILL) };
            let _ = h.wait();
        }
        self.dir = None;
    }
}

/// Con mucha memoria, el nativo y el intérprete se quitan la caché uno a otro y los dos tardan el doble.
/// El intérprete lleva `ventaja`: si en otro tanto no ha acabado, sigue solo el nativo.
fn aparta(ll: &Arc<Llamada>, ventaja: Duration, para: &Arc<AtomicBool>) {
    let (slices, pedidos) = ll.memoria();
    if slices <= MUCHA && pedidos.is_none() {
        return;
    }
    let (ll, para) = (ll.clone(), para.clone());
    // Sin hilo, se sigue como si no hubiera tanta.
    let _ = std::thread::Builder::new().spawn(move || {
        std::thread::sleep(ventaja);
        if slices + 2 * ll.memoria().1.unwrap_or(0) > MUCHA {
            para.store(true, SeqCst);
        }
    });
}

fn bloquea<T>(c: &Mutex<T>) -> MutexGuard<'_, T> {
    c.lock().unwrap_or_else(|e| e.into_inner())
}

/// Carga la biblioteca guardada, o la compila si el trabajo pasa del umbral, y busca la
/// función. `None` si el intérprete ha acabado.
fn prepara(
    ll: &Llamada,
    fu: &Fuente,
    (que, g): (&str, Option<&Guardadas>),
    umbral: Duration,
    c: &Mutex<Compilacion>,
    pedido: &Receiver<()>,
) -> Result<Option<Funcion>, String> {
    if !abi::admite(&ll.firma) {
        return Err("devuelve más de un valor o tiene demasiados parámetros".into());
    }
    if let Some(lib) = g.and_then(Guardadas::busca) {
        return carga(&lib, &ll.firma, &ll.nombre).map(Some);
    }
    if pedido.recv_timeout(umbral) != Err(RecvTimeoutError::Timeout) {
        return Ok(None);
    }
    interrupcion::instala();
    let r = compila_en(fu, || carpeta(g), c, que, || {})
        .and_then(|lib| lib.map(|l| carga(&l, &ll.firma, &ll.nombre)).transpose());
    // La biblioteca cargada ya no necesita el fichero.
    let mut c = bloquea(c);
    c.limpia();
    interrupcion::restaura();
    if c.cancelada { Ok(None) } else { r }
}

/// Lanza el vigilante que compila en `dir` y lo guarda en `entrada`. `padre`: el proceso
/// que lo espera, o 0 si nadie.
fn lanza(fu: &Fuente, dir: &Path, entrada: Option<&Path>, padre: u32, que: &str) -> std::io::Result<Child> {
    let (osir, recetas) = (dir.join(OSIR), dir.join(RECETAS));
    fs::write(&osir, &fu.osir)?;
    let mut orden = vigilante::orden(dir, entrada, padre, que)?;
    orden.arg("--threads=1");
    if !fu.recetas.is_empty() {
        fs::write(&recetas, &fu.recetas)?;
        orden.arg(format!("--recipes={}", recetas.display()));
    }
    orden.args(fu.unidades.iter().map(|u| format!("--units={u}")));
    orden.arg(&osir);
    orden.stdin(Stdio::null()).stdout(Stdio::null()).stderr(File::create(dir.join(AVISOS))?);
    orden.process_group(0).spawn()
}

/// Dónde compilar. Si puede ser dentro de las guardadas, también dónde se guarda.
fn carpeta(g: Option<&Guardadas>) -> std::io::Result<(TempDir, Option<&Path>)> {
    match g.and_then(|g| Some((g.nueva()?, g.entrada()))) {
        Some((d, entrada)) => Ok((d, Some(entrada))),
        None => Ok((TempDir::with_prefix("osirc-run-")?, None)),
    }
}

/// Compila en la carpeta que da `en` y espera a que acabe. `None` si ya no hace falta. `lanzada` se
/// llama en cuanto la compilación puede seguir sola, o no la va a haber.
fn compila_en<'a>(
    fu: &Fuente,
    en: impl FnOnce() -> std::io::Result<(TempDir, Option<&'a Path>)>,
    c: &Mutex<Compilacion>,
    que: &str,
    lanzada: impl FnOnce(),
) -> Result<Option<PathBuf>, String> {
    let es = |e: std::io::Error| e.to_string();
    let (ruta, entrada) = {
        let mut c = bloquea(c);
        if c.cancelada {
            return Ok(None);
        }
        // Con el cerrojo puesto: si no, el proceso podría acabar antes de saber que existe.
        let (dir, entrada) = en().map_err(es)?;
        c.guardable = entrada.is_some();
        let ruta = c.dir.insert(dir).path().to_path_buf();
        c.hijo = Some(lanza(fu, &ruta, entrada, std::process::id(), que).map_err(es)?);
        (ruta, entrada)
    };
    lanzada();
    let estado = loop {
        std::thread::sleep(PASO);
        let mut c = bloquea(c);
        if c.cancelada || interrupcion::recibida() != 0 {
            return Ok(None);
        }
        let Some(h) = &mut c.hijo else { return Ok(None) };
        if let Some(e) = h.try_wait().map_err(es)? {
            c.hijo = None;
            break e;
        }
    };
    if estado.success() {
        let guardada = entrada.map(|e| e.join(LIB)).filter(|l| l.is_file());
        return Ok(Some(guardada.unwrap_or(ruta.join(LIB))));
    }
    let e = fs::read_to_string(ruta.join(AVISOS)).unwrap_or_default();
    Err(format!("`build-lib` ha fallado: {}", e.trim()))
}

/// Si el programa está guardado, lo ejecuta y no vuelve. `args` empieza por su nombre.
pub fn guardado(fu: &Fuente, dir: Option<PathBuf>, args: &[String]) {
    let lib = || Guardadas::de(dir?, fu, PROGRAMA)?.busca();
    if let Some(f) = lib().and_then(|l| Main::de(&l)) {
        f.ejecuta(args);
    }
}

/// Las funciones de unas recetas que ya están compiladas, para cualquier programa que las use.
pub struct Biblioteca {
    /// Con qué se compilan, si aún no están.
    falta: Option<Encargo>,
    lib: Option<Cargada>,
}

impl Biblioteca {
    pub fn de(fu: &Fuente, dir: Option<PathBuf>) -> Biblioteca {
        let nada = Biblioteca { falta: None, lib: None };
        if fu.recetas.is_empty() {
            return nada;
        }
        let sola = Fuente {
            osir: format!("module biblioteca v1\n{}", fu.recetas),
            recetas: String::new(),
            unidades: fu.unidades.clone(),
        };
        let Some(g) = dir.and_then(|d| Guardadas::de(d, &sola, BIBLIOTECA)) else { return nada };
        match g.busca().and_then(|l| Cargada::de(&l).ok()) {
            Some(lib) => Biblioteca { falta: None, lib: Some(lib) },
            None => Biblioteca { falta: Some((sola, g)), lib: None },
        }
    }

    pub fn busca(&self, nombre: &str, f: &Firma) -> Option<Direccion> {
        self.lib.as_ref()?.busca(nombre, f)
    }

    /// Las funciones que lleva, por su nombre, si está compilada.
    pub fn funciones(&self) -> Option<HashSet<&str>> {
        let declaradas = self.lib.as_ref()?.cabecera.iter().filter(|l| l.ends_with(");"));
        Some(declaradas.filter_map(|l| l.split_once('(')?.0.rsplit(' ').next()).collect())
    }
}

/// Compila aparte, sin esperar, lo que servirá para otra vez.
fn encarga(falta: &Mutex<Option<Encargo>>) {
    // Hasta que esté en marcha no se suelta: el proceso puede estar acabando.
    let mut falta = bloquea(falta);
    let Some((fu, g)) = falta.take() else { return };
    interrupcion::instala();
    if let Some(d) = g.nueva().map(TempDir::keep) {
        // Sin padre: el vigilante la guarda o la borra él solo.
        if guardadas::en_marcha(&d) > SUELTAS || lanza(&fu, &d, Some(g.entrada()), 0, BIBLIOTECA).is_err() {
            guardadas::descarta(&d);
        }
    }
    interrupcion::restaura();
}

/// Ejecuta un programa con `main` y sale con su código. Solo vuelve si no se puede, y dice por
/// qué. `p` es el programa para el intérprete, o por qué no lo admite.
pub fn programa(
    fu: Fuente,
    dir: Option<PathBuf>,
    p: Result<Programa, String>,
    bib: Biblioteca,
    args: &[String],
    modo: &str,
) -> String {
    if modo == "off" {
        match p {
            Ok(p) => interpreta(&p, args, &sin_llegada(), || {}),
            Err(e) => return e,
        }
    }
    let g = dir.and_then(|d| Guardadas::de(d, &fu, PROGRAMA));
    // Con otras opciones se llega aquí sin haberlo buscado.
    if let Some(f) = g.as_ref().and_then(Guardadas::busca).and_then(|l| Main::de(&l)) {
        f.ejecuta(args);
    }
    let c = Arc::new(Mutex::new(Compilacion::default()));
    // Para otra vez, si el programa usa alguna de las recetas.
    let falta = bib.falta.filter(|_| p.is_ok() && recetas::Partes::de(&fu.recetas).usa(&fu.osir));
    let falta = Arc::new(Mutex::new(falta));
    let fu = Arc::new(fu);
    // Hasta que la compilación esté en marcha, una señal dejaría su carpeta sin nadie que la borre.
    interrupcion::instala();
    // Interpretarlo solo compensa si lo pesado se puede cambiar por lo compilado, y si lo que se
    // compile mientras se puede dejar acabando sin nadie.
    if modo == "auto"
        && let (Ok(p), Some(g)) = (&p, g.as_ref())
        && p.bucle_sin_compilar().is_none()
        && let Some(nueva) = g.nueva()
    {
        let llegada = Arc::new(Llegada::default());
        let (dentro, lanzada) = channel::<()>();
        let otras = falta.clone();
        let (fu, l, c2, entrada) = (fu.clone(), llegada.clone(), c.clone(), g.entrada().to_path_buf());
        let pendientes = p.pendientes().to_vec();
        let trabajo = move || {
            let lib = compila_en(&fu, || Ok((nueva, Some(entrada.as_path()))), &c2, PROGRAMA, || {
                interrupcion::restaura();
                drop(dentro);
            });
            // Si no se ha podido lanzar, aún no se había hecho.
            interrupcion::restaura();
            let fs = lib.ok().flatten().and_then(|lib| {
                let lib = Cargada::de(&lib).ok()?;
                pendientes.iter().map(|(n, f)| lib.busca(n, f)).collect::<Option<Vec<_>>>()
            });
            let bien = fs.is_some();
            l.llega(fs);
            // Antes habría retrasado al programa. Si no se puede compilar, tampoco ella.
            if bien { encarga(&otras) } else { *bloquea(&otras) = None }
            // Ya cargada, no hace falta el fichero.
            bloquea(&c2).limpia();
        };
        if std::thread::Builder::new().spawn(trabajo).is_ok() {
            interpreta(p, args, &llegada, || {
                // Lo que se compila tiene que estar en marcha para que acabe sin este proceso.
                let _ = lanzada.recv();
                encarga(&falta);
                let mut c = bloquea(&c);
                c.cancelada = true;
                if !c.suelta() {
                    c.limpia();
                }
            });
        }
    }
    let f = compila_en(&fu, || carpeta(g.as_ref()), &c, PROGRAMA, || {})
        .and_then(|l| Main::de(&l.ok_or("interrumpido")?).ok_or("no se puede cargar la biblioteca".into()));
    bloquea(&c).limpia();
    interrupcion::restaura();
    match (f, p) {
        (Ok(f), _) => {
            encarga(&falta);
            f.ejecuta(args)
        }
        // Sin `clang` aún queda el intérprete.
        (Err(_), Ok(p)) if modo == "auto" => interpreta(&p, args, &sin_llegada(), || {}),
        (Err(e), _) => e,
    }
}

/// No va a haber nada compilado.
fn sin_llegada() -> Llegada {
    let l = Llegada::default();
    l.llega(None);
    l
}

/// Los argumentos de un programa como los recibe `main` (spec/io.md §1): seguidos, y dónde
/// empieza cada uno, con el final.
fn argv(args: &[String]) -> [Datos; 2] {
    let mut donde = Datos::ceros(K::U64, args.len() + 1);
    let mut n = 0;
    for (i, a) in args.iter().enumerate() {
        n += a.len();
        donde.pon(i + 1, n as u64);
    }
    [Datos::de_bytes(K::U8, args.concat().as_bytes()).expect("son bytes"), donde]
}

/// Rust no hace caso de `SIGPIPE`; un programa en C acaba con ella.
fn como_en_c() {
    // SAFETY: signal no toca memoria.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
}

fn sale(codigo: u32) -> ! {
    std::process::exit(codigo.min(255) as i32)
}

/// `antes` se hace al acabar, con la salida del programa ya escrita.
fn interpreta(p: &Programa, args: &[String], llegada: &Llegada, antes: impl FnOnce()) -> ! {
    let [texto, donde] = argv(args);
    como_en_c();
    let r = p.ejecuta_programa(&mut [Arg::Lectura(&texto), Arg::Lectura(&donde)], llegada);
    if r.is_ok() {
        (0..DESCRIPTORES).for_each(osir_run::vacia);
    }
    antes();
    match r {
        Ok(rs) => sale(rs[0].1 as u32),
        Err(t) => {
            eprintln!("`main` se ha parado: {t}");
            // Compilado, el programa acaba con la señal de una instrucción ilegal.
            // SAFETY: signal y raise no tocan memoria.
            unsafe {
                let s = if cfg!(target_arch = "aarch64") { libc::SIGTRAP } else { libc::SIGILL };
                libc::signal(s, libc::SIG_DFL);
                libc::raise(s);
            }
            sale(1)
        }
    }
}

/// El `main` de un programa compilado.
struct Main(Funcion);

impl Main {
    /// La biblioteca viene de compilar un programa: su `main` tiene la firma de `build-exe`.
    fn de(lib: &Path) -> Option<Main> {
        let l = Cargada::de(lib).ok()?;
        Some(Main(Funcion { f: Direccion(l.simbolo("main")?), vacia: l.simbolo("osir_io_flush") }))
    }

    /// Como el `main` de C de `runtime/osir_io.c`, dentro de este proceso.
    fn ejecuta(self, args: &[String]) -> ! {
        let [texto, donde] = argv(args);
        como_en_c();
        let slice = |d: &Datos| Dado::Slice(d.puntero(), d.len() as u64);
        // SAFETY: es la firma de un `main` de OSIR en C.
        let codigo = unsafe { Registros::de([slice(&texto), slice(&donde)]).llama(self.0.f.0, Some(K::U32)) };
        self.0.vacia();
        sale(codigo as u32)
    }
}

/// Una función nativa cargada.
struct Funcion {
    f: Direccion,
    /// `osir_io_flush`, si la biblioteca usa `io.*`.
    vacia: Option<*const c_void>,
}

/// Lo compilado, cargado, con las líneas de su cabecera.
struct Cargada {
    l: Codigo,
    cabecera: HashSet<String>,
}

enum Codigo {
    /// Con `dlopen`.
    Enlazado(*mut c_void),
    Objeto(Objeto),
}
// SAFETY: `dlsym` se puede llamar desde cualquier hilo, y la biblioteca no se descarga.
unsafe impl Send for Cargada {}

impl Cargada {
    fn de(lib: &Path) -> Result<Cargada, String> {
        let h = fs::read_to_string(lib.with_extension("h")).map_err(|e| e.to_string())?;
        let l = match objeto::lee(lib) {
            Some(b) => Objeto::carga(&b).map(Codigo::Objeto),
            None => abre(lib).map(Codigo::Enlazado),
        };
        let l = l.ok_or("no se puede cargar la biblioteca")?;
        Ok(Cargada { l, cabecera: h.lines().map(String::from).collect() })
    }

    fn simbolo(&self, nombre: &str) -> Option<*const c_void> {
        let l = match &self.l {
            Codigo::Objeto(o) => return o.simbolo(nombre),
            Codigo::Enlazado(l) => *l,
        };
        let nombre = CString::new(nombre).ok()?;
        // SAFETY: `l` es una biblioteca cargada y el nombre acaba en 0.
        let f = unsafe { libc::dlsym(l, nombre.as_ptr()) };
        (!f.is_null()).then_some(f as *const c_void)
    }

    /// La cabecera describe la ABI de lo que se ha compilado. Si no es la esperada, no se llama.
    fn busca(&self, nombre: &str, f: &Firma) -> Option<Direccion> {
        if !self.cabecera.contains(&firma(nombre, f)?) {
            return None;
        }
        self.simbolo(nombre).map(Direccion)
    }
}

fn carga(lib: &Path, f: &Firma, nombre: &str) -> Result<Funcion, String> {
    let l = Cargada::de(lib)?;
    let f = l.busca(nombre, f).ok_or("su firma en C no es la habitual")?;
    Ok(Funcion { f, vacia: l.simbolo("osir_io_flush") })
}

fn abre(lib: &Path) -> Option<*mut c_void> {
    let ruta = CString::new(lib.as_os_str().as_bytes()).ok()?;
    // SAFETY: la ruta acaba en 0. La biblioteca la ha generado `build-lib`, no tiene
    // inicializadores y no se descarga.
    let l = unsafe { libc::dlopen(ruta.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    (!l.is_null()).then_some(l)
}

/// La declaración que `osir-bindings` escribe en la cabecera para esta función. `None` si
/// devuelve más de un valor, que la ABI de C no admite.
fn firma(nombre: &str, fi: &Firma) -> Option<String> {
    let r = match fi.retornos[..] {
        [] => "void",
        [k] => en_c(k),
        _ => return None,
    };
    let ps: Vec<_> = fi
        .params
        .iter()
        .map(|q| match q {
            Param::Escalar { nombre, k } => format!("{} {nombre}", en_c(*k)),
            Param::Slice { nombre, k, mutable } => {
                let c = if *mutable { "" } else { "const " };
                format!("{c}{}* {nombre}, int64_t {nombre}_len", en_c(*k))
            }
        })
        .collect();
    let ps = if ps.is_empty() { "void".into() } else { ps.join(", ") };
    Some(format!("{r} {nombre}({ps});"))
}

fn en_c(k: K) -> &'static str {
    match k {
        K::Bool => "bool",
        K::I8 => "int8_t",
        K::I16 => "int16_t",
        K::I32 => "int32_t",
        K::I64 => "int64_t",
        K::U8 => "uint8_t",
        K::U16 => "uint16_t",
        K::U32 => "uint32_t",
        K::U64 => "uint64_t",
        K::F32 => "float",
        K::F64 => "double",
    }
}

impl Funcion {
    fn llama(&self, ll: &Llamada) -> Vuelta {
        let mut escritos = ll.escritos();
        let args = ll.firma.params.iter().zip(&ll.valores).zip(&mut escritos).map(|((p, v), e)| match (p, v, e) {
            (_, _, Some(d)) => Dado::Slice(d.puntero_mut(), d.len() as u64),
            (_, super::Valor::Slice(d), None) => Dado::Slice(d.puntero(), d.len() as u64),
            (Param::Escalar { k, .. }, super::Valor::Escalar(v), None) => Dado::Escalar(*k, *v),
            _ => unreachable!("un número para un slice"),
        });
        let r = Registros::de(args);
        let k = ll.firma.retornos.first().copied();
        let t = Instant::now();
        // SAFETY: `carga` ha comprobado que la firma de `f` es la de estos parámetros. Los slices
        // que escribe son copias propias y los demás no los escribe nadie.
        let v = unsafe { r.llama(self.f.0, k) };
        let us = t.elapsed().as_secs_f64() * 1e6;
        self.vacia();
        Vuelta { us, rs: k.map(|k| (k, v)).into_iter().collect(), escritos }
    }

    /// Lo que quede de `io.post` sale antes de seguir: con el proceso se perdería.
    fn vacia(&self) {
        let Some(vacia) = self.vacia else { return };
        // SAFETY: es la firma de `osir_io_flush` (runtime/osir_io.c). Sin nada pendiente vuelve
        // enseguida, y admite un descriptor que no está abierto.
        let f = unsafe { std::mem::transmute::<*const c_void, unsafe extern "C" fn(i32) -> u32>(vacia) };
        for fd in 0..DESCRIPTORES {
            unsafe { f(fd) };
        }
    }
}

// ---------------------------------------------------------------------------
// Señales
// ---------------------------------------------------------------------------

/// Una comprobación que falla en código nativo es una instrucción ilegal, que mataría el
/// proceso. Su hilo se queda dormido y lo cuenta el intérprete, que se para en el mismo sitio.
mod trampas {
    use super::*;

    static HILO: AtomicUsize = AtomicUsize::new(0);
    static ATRAPADO: AtomicBool = AtomicBool::new(false);

    extern "C" fn anota(senal: c_int) {
        // SAFETY: pthread_self, pause y signal se pueden usar en un manejador.
        unsafe {
            if libc::pthread_self() as usize == HILO.load(SeqCst) {
                ATRAPADO.store(true, SeqCst);
                loop {
                    libc::pause();
                }
            }
            // De otro hilo no es cosa nuestra: al volver se repite y acaba el proceso.
            libc::signal(senal, libc::SIG_DFL);
        }
    }

    /// Para el hilo que la llama.
    pub fn instala() {
        // SAFETY: el manejador solo usa funciones permitidas.
        unsafe {
            HILO.store(libc::pthread_self() as usize, SeqCst);
            for s in [libc::SIGTRAP, libc::SIGILL] {
                libc::signal(s, anota as extern "C" fn(c_int) as libc::sighandler_t);
            }
        }
    }

    pub fn ha_atrapado() -> bool {
        ATRAPADO.load(SeqCst)
    }
}

/// Mientras hay ficheros temporales, un Ctrl-C solo se anota: antes de acabar hay que parar
/// `build-lib` y borrarlos.
mod interrupcion {
    use super::*;

    const SENALES: [c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];
    static RECIBIDA: AtomicI32 = AtomicI32::new(0);

    extern "C" fn anota(senal: c_int) {
        RECIBIDA.store(senal, SeqCst);
        // SAFETY: signal se puede usar en un manejador. La segunda señal acaba el proceso.
        unsafe { libc::signal(senal, libc::SIG_DFL) };
    }

    pub fn instala() {
        for s in SENALES {
            // SAFETY: el manejador solo hace una escritura atómica y un signal.
            unsafe {
                // Con `nohup` se sigue sin hacer caso.
                if libc::signal(s, anota as extern "C" fn(c_int) as libc::sighandler_t) == libc::SIG_IGN {
                    libc::signal(s, libc::SIG_IGN);
                }
            }
        }
    }

    /// Quita los manejadores. Si ha llegado una señal, acaba como si no los hubiera habido.
    pub fn restaura() {
        for s in SENALES {
            // SAFETY: como en `instala`.
            unsafe {
                if libc::signal(s, libc::SIG_DFL) == libc::SIG_IGN {
                    libc::signal(s, libc::SIG_IGN);
                }
            }
        }
        let s = recibida();
        if s != 0 {
            // SAFETY: raise no toca memoria.
            unsafe { libc::raise(s) };
            std::process::exit(128 + s);
        }
    }

    pub fn recibida() -> c_int {
        RECIBIDA.load(SeqCst)
    }
}
