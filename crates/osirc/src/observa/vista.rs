//! Lo que se le cuenta al agente: por dónde va cada hilo, dónde se va el tiempo, qué se espera y
//! qué se puede hacer. Sale del registro, en cualquier momento, sin parar el programa.
use super::equipo::Equipo;
use super::fases::{Fases, Paso};
use super::cuentas::Cuentas;
use super::json::{J, obj};
use super::registro::{NINGUNA, Pulso, Registro, Tramo};
use super::simbolos::{Binario, Sitio, funcion_de, legible_simbolo};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::path::Path;
use std::rc::Rc;

/// Los binarios y los ficheros de Python ya leídos, para no repetirlo en cada mirada.
#[derive(Default)]
pub struct Binarios(HashMap<(String, [u8; 16]), Rc<Binario>>, HashMap<String, Rc<Vec<String>>>);

impl Binarios {
    /// Resuelve una dirección en ejecución (p. ej. de `.mem` o de `perf`) contra las imágenes del proceso.
    pub fn resuelve_pc(&mut self, imagenes: &[super::registro::Imagen], pc: u64) -> (String, Option<Sitio>, Option<String>, bool) {
        let Some(img) = imagenes.iter().find(|i| pc >= i.inicio && pc < i.fin) else {
            return (format!("{pc:#x}"), None, None, false);
        };
        let bin = self.0.entry((img.ruta.clone(), img.uuid)).or_insert_with(|| Rc::new(Binario::abrir(Path::new(&img.ruta), &img.uuid))).clone();
        let dir = pc.wrapping_sub(img.base).saturating_sub(1);
        let sitio = bin.sitio(dir);
        let simbolo = bin.simbolo(dir).map(|(n, _)| n.to_string()).unwrap_or_else(|| format!("(sin nombre, en {})", corto(&img.ruta)));
        let funcion = sitio.as_ref().and_then(|s| bin.funcion(s).map(str::to_string)).unwrap_or_else(|| if simbolo.starts_with('(') { simbolo.clone() } else { legible_simbolo(&simbolo) });
        let texto = sitio.as_ref().and_then(|s| bin.texto(s)).map(|t| t.trim().to_string());
        (funcion, sitio, texto, img.programa)
    }
}

/// Registros y contexto capturados en el manejador de señales (`<pid>.crash`).
#[derive(Clone, Debug)]
pub struct CrashRegs {
    pub arch: String,
    pub sig: u32,
    pub si_code: i32,
    pub si_addr: u64,
    pub pc: u64,
    pub sp: u64,
    pub lr: u64,
    pub fp: u64,
    pub flags: u64,
    pub regs: Vec<(String, u64)>,
    pub pista: Option<String>,
}

/// Un punto de reserva de memoria (`malloc`/`calloc`/`realloc`/`free`) resuelto a función/línea.
#[derive(Clone, Debug)]
pub struct SitioMemoria {
    pub pc: u64,
    pub funcion: String,
    pub sitio: Option<Sitio>,
    pub texto: Option<String>,
    pub propio: bool,
    pub llamadas: u64,
    pub liberaciones: u64,
    pub bytes_totales: u64,
    pub bytes_vivos: u64,
    pub bytes_pico: u64,
}

/// Resumen dinámico de reservas de memoria (`<pid>.mem`, activado con `memoria: true` / `--memory`).
#[derive(Clone, Debug)]
pub struct MemoriaDinamica {
    pub llamadas: u64,
    pub liberaciones: u64,
    pub bytes_totales: u64,
    pub bytes_pico: u64,
    pub bytes_sin_liberar: u64,
    /// Liberaciones de lo que no se vio reservar, y reservas que no se han podido seguir.
    pub ajenas: u64,
    pub sin_apuntar: u64,
    pub sitios: Vec<SitioMemoria>,
}

#[derive(Clone, Debug)]
pub struct Marco {
    pub funcion: String,
    pub sitio: Option<Sitio>,
    /// Si fue copiada en línea en otra función, el sitio de llamada según DWARF.
    pub inline_llamada: Option<Sitio>,
    pub texto: Option<String>,
    /// En qué imagen del registro y en qué dirección de su fichero.
    lugar: Option<(usize, u64)>,
    /// De un programa o biblioteca propios, no del sistema.
    pub propio: bool,
    simbolo: String,
    trozo: Rc<str>,
    de: De,
}

/// De qué está hecho un marco.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum De {
    Nativo,
    /// Una línea de un programa en Python.
    Python,
    /// Código del propio intérprete de Python.
    Interprete,
}

impl Marco {
    /// La función que contiene el código. No es siempre la de la línea: una pequeña se copia dentro de quien la llama.
    fn trozo(&self) -> &str {
        &self.trozo
    }
}

/// Lo que trae Python o se instala con `pip`: no es del programa, como las bibliotecas del sistema.
fn de_biblioteca(fichero: &str) -> bool {
    fichero.starts_with('<') || fichero.contains("/lib/python3") || fichero.contains("/site-packages/") || fichero.contains("/dist-packages/")
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Clase {
    Calculo,
    /// Hilos del reparto girando: buscan trabajo o esperan a que acaben los demás.
    Reparto,
    Es,
    Hilo,
    Dormido,
    Gpu,
    SinTrabajo,
    /// Otro hilo está ejecutando Python, y solo puede uno a la vez.
    Gil,
    /// Puede seguir, pero no tiene núcleo donde hacerlo.
    Turno,
    Otra,
}

impl Clase {
    fn texto(self) -> &'static str {
        match self {
            Clase::Calculo => "calcula",
            Clase::Reparto => "gira esperando a otros hilos",
            Clase::Es => "entrada y salida",
            Clase::Hilo => "espera a otro hilo",
            Clase::Dormido => "dormido a propósito",
            Clase::Gpu => "espera a la GPU",
            Clase::SinTrabajo => "sin trabajo que hacer",
            Clase::Gil => "espera a que otro hilo suelte Python (GIL)",
            Clase::Turno => "listo, a falta de un núcleo libre",
            Clase::Otra => "espera",
        }
    }
}

fn clasifica(marcos: &[Marco], espera: bool) -> Clase {
    let Some(hoja) = marcos.first() else { return if espera { Clase::Otra } else { Clase::Calculo } };
    let s = hoja.simbolo.trim_start_matches('_');
    let alguno = |nombres: &[&str]| nombres.iter().any(|n| s.contains(n));
    let en = |nombre: &str| marcos.iter().any(|m| m.simbolo.contains(nombre));
    let parado = alguno(&["cvwait", "ulock_wait", "futex", "mutexwait", "semaphore", "psynch", "pthread_join", "workq_kernreturn", "cond_wait", "cond_timedwait"]);
    if !espera {
        // El sistema lo da por listo, pero sigue donde se paró: aún no ha vuelto a un núcleo.
        if parado {
            return Clase::Turno;
        }
        return if REPARTO[..4].contains(&s) { Clase::Reparto } else { Clase::Calculo };
    }
    if en("take_gil") {
        return Clase::Gil;
    }
    if parado && (en("osir_worker_main") || en("workq_thread") || en("start_wqthread")) {
        return Clase::SinTrabajo;
    }
    if en("waitUntilCompleted") || en("cuEventSynchronize") || en("cuStreamSynchronize") || en("cuCtxSynchronize") {
        return Clase::Gpu;
    }
    // Un hilo de lectura o de escritura de OSIR sin encargos no está frenando a nadie.
    if parado && marcos.iter().any(|m| m.simbolo.ends_with("reader_thread") || m.simbolo.ends_with("writer_thread")) {
        return Clase::SinTrabajo;
    }
    if parado {
        return Clase::Hilo;
    }
    if alguno(&["nanosleep", "semwait_signal", "wait_until", "clock_sleep"]) {
        return Clase::Dormido;
    }
    let lee = ["read", "write", "pread", "pwrite", "readv", "writev", "fsync", "open", "openat", "close", "recv", "send", "accept", "select", "poll", "kevent", "epoll", "fcntl", "ftruncate", "copy_file"];
    if lee.iter().any(|n| s.trim_start_matches("libc_").starts_with(n)) {
        return Clase::Es;
    }
    Clase::Otra
}

/// Por hilo, cuánto vale cada nanosegundo visto en marcha. Un hilo que trabaja a ratos más cortos que
/// el periodo sale bien repartido, pero no siempre con lo que gastó, y eso lo sabe el sistema.
fn ajustes(r: &Registro, parado: impl FnMut(&Tramo) -> bool) -> Vec<f64> {
    let mut parado = parado;
    // Del anillo pueden haberse ido los más viejos: `visto` los cuenta todos.
    let mut suma = vec![(0u64, 0u64); r.hilos.len()];
    for t in r.tramos.iter().filter(|t| !t.espera && !t.turno) {
        let ns = t.a - t.de;
        suma[t.hilo].0 += ns;
        suma[t.hilo].1 += if parado(t) { 0 } else { ns };
    }
    r.hilos.iter().zip(suma).map(|(h, (todo, corre))| {
        if h.cpu == 0 || corre == 0 {
            return 1.0;
        }
        h.cpu as f64 / (h.visto.max(todo) as f64 * corre as f64 / todo as f64)
    }).collect()
}

struct Traductor<'a> {
    r: &'a Registro,
    binarios: Vec<Option<Rc<Binario>>>,
    marcos: HashMap<u32, Marco>,
    pilas: HashMap<u32, Rc<Vec<Marco>>>,
    python: &'a mut HashMap<String, Rc<Vec<String>>>,
}

impl<'a> Traductor<'a> {
    fn de(r: &'a Registro, b: &'a mut Binarios) -> Self {
        let binarios = r
            .imagenes
            .iter()
            .map(|i| i.programa.then(|| b.0.entry((i.ruta.clone(), i.uuid)).or_insert_with(|| Rc::new(Binario::abrir(Path::new(&i.ruta), &i.uuid))).clone()))
            .collect();
        Self { r, binarios, marcos: HashMap::new(), pilas: HashMap::new(), python: &mut b.1 }
    }

    fn marco(&mut self, i: u32) -> Marco {
        if let Some(m) = self.marcos.get(&i) {
            return m.clone();
        }
        let pc = self.r.pc(i);
        if let Some((fichero, linea)) = self.r.python(&pc) {
            let lineas = self.python.entry(fichero.clone()).or_insert_with(|| {
                Rc::new(std::fs::read(&fichero).map_or(vec![], |b| String::from_utf8_lossy(&b).lines().map(|l| l.trim().to_string()).collect()))
            });
            let texto = lineas.get((linea as usize).wrapping_sub(1)).filter(|t| !t.is_empty()).cloned();
            let funcion = self.r.nombre(&pc).unwrap_or_else(|| "?".into());
            let m = Marco { simbolo: funcion.clone(), trozo: funcion.as_str().into(), funcion, texto, propio: !de_biblioteca(&fichero), sitio: Some(Sitio { fichero, linea }), inline_llamada: None, lugar: None, de: De::Python };
            self.marcos.insert(i, m.clone());
            return m;
        }
        let imagen = pc.imagen.map(|k| &self.r.imagenes[k]);
        // Ni el intérprete ni las extensiones que trae son del programa, estén donde estén instalados. Las bibliotecas de OSIR, sí.
        let de = if imagen.is_some_and(|m| corto(&m.ruta).trim_start_matches("lib").to_lowercase().starts_with("python")) { De::Interprete } else { De::Nativo };
        let osir = pc.imagen.and_then(|k| self.binarios[k].as_ref()).is_some_and(|b| b.con_lineas());
        let propio = de == De::Nativo && imagen.is_some_and(|m| m.programa && (osir || !de_biblioteca(&m.ruta)));
        let m = match pc.imagen.and_then(|k| self.binarios[k].as_ref()) {
            Some(b) => {
                let dir = pc.pc - self.r.imagenes[pc.imagen.expect("tiene imagen")].base;
                let simbolo = b.simbolo(dir).map_or_else(|| format!("{dir:#x}"), |s| s.0.to_string());
                let sitio = b.sitio(dir);
                let inline_llamada = b.inline_sitio(dir);
                let trozo = legible_simbolo(&simbolo);
                let funcion = sitio.as_ref().and_then(|s| b.funcion(s).map(str::to_string)).unwrap_or_else(|| trozo.clone());
                let texto = sitio.as_ref().and_then(|s| b.texto(s)).map(|t| t.trim().to_string());
                Marco { funcion, trozo: trozo.into(), sitio, inline_llamada, texto, propio, simbolo, lugar: pc.imagen.map(|k| (k, dir)), de }
            }
            None => {
                let simbolo = self.r.nombre(&pc).unwrap_or_else(|| format!("{:#x}", pc.pc));
                let funcion = legible_simbolo(&simbolo);
                Marco { trozo: funcion.as_str().into(), funcion, sitio: None, inline_llamada: None, texto: None, propio, simbolo, lugar: None, de }
            }
        };
        self.marcos.insert(i, m.clone());
        m
    }

    fn pila(&mut self, i: u32) -> Rc<Vec<Marco>> {
        if let Some(p) = self.pilas.get(&i) {
            return p.clone();
        }
        let p: Vec<Marco> = if i == NINGUNA { vec![] } else { self.r.pila(i).into_iter().map(|k| self.marco(k)).collect() };
        let p = Rc::new(p);
        self.pilas.insert(i, p.clone());
        p
    }
}

/// Por qué partes de `funcion` se pasa hasta llegar a la instrucción que se ejecuta: bloques, lo que llama y piezas del compilador.
/// Nada si la muestra no es de ella. Si se llama a sí misma, cuenta desde la primera vez.
fn camino_en(pila: &[Marco], funcion: &str, giran: bool, binarios: &[Option<Rc<Binario>>]) -> Option<Vec<Paso>> {
    let abre = |m: &Marco| m.lugar.and_then(|(k, dir)| binarios[k].as_ref().map(|b| (b.clone(), dir)));
    // Dónde empieza en ese marco: puede ser una copia dentro de otra función.
    let empieza = |m: &Marco| {
        let copias = abre(m).map_or(vec![], |(b, dir)| b.copias(dir).into_iter().map(|c| c.nombre.clone()).collect());
        let en = copias.iter().position(|n| n.as_deref().is_some_and(|n| n == funcion || funcion_de(n) == funcion));
        en.or_else(|| (m.funcion == funcion || m.trozo() == funcion).then_some(0))
    };
    let (i, desde) = pila.iter().enumerate().rev().filter(|(_, m)| m.propio).find_map(|(i, m)| Some((i, empieza(m)?)))?;
    let mut camino = vec![];
    let llama = |n: &str, camino: &mut Vec<Paso>| {
        // La pieza `f.bias` se enseña como `bias`. Ni el trozo que se reparte entre hilos ni quien lo reparte son una parte.
        let n = n.strip_prefix(funcion).and_then(|r| r.strip_prefix('.')).unwrap_or(n);
        let paso = Paso::Llama(n.to_string());
        if n != funcion && !es_trozo(n) && !REPARTO.contains(&n) && !camino.contains(&paso) {
            camino.push(paso);
        }
    };
    let bloques = |b: &Binario, s: &Sitio, v: &mut Vec<Paso>| v.extend(b.bloques(s).into_iter().map(|(de, a, t)| Paso::Bloque(de, a, t.to_string())));
    for (k, m) in pila[..=i].iter().enumerate().rev() {
        let Some((b, dir)) = abre(m) else {
            llama(m.trozo().trim_start_matches('_'), &mut camino);
            continue;
        };
        let copias = b.copias(dir);
        let suyas = copias.get(if k == i { desde } else { 0 }..).unwrap_or_default();
        if suyas.is_empty() {
            llama(m.trozo(), &mut camino);
        }
        for (j, c) in suyas.iter().enumerate() {
            if j > 0 && let Some(s) = b.llamada(c) {
                bloques(&b, &s, &mut camino);
            }
            llama(c.nombre.as_deref().unwrap_or(m.trozo()), &mut camino);
        }
        // Dentro de una pieza del compilador no hay líneas que separar.
        if let Some(s) = m.sitio.as_ref().filter(|s| m.propio && b.con_nombre(s, copias.last().and_then(|c| c.nombre.as_deref()))) {
            bloques(&b, s, &mut camino);
        }
    }
    if giran {
        camino.push(Paso::Llama("esperar girando a los demás hilos".into()));
    }
    Some(camino)
}

/// `k13` y `w71` son bucles de la función, sacados aparte para repartirlos.
fn es_trozo(pieza: &str) -> bool {
    pieza.len() > 1 && pieza.starts_with(['k', 'w']) && pieza[1..].bytes().all(|c| c.is_ascii_digit())
}

/// Lo que reparte los trozos de un bucle entre los hilos, y donde un hilo gira buscando trabajo.
const REPARTO: [&str; 5] = ["osir_worker_main", "osir_dispatch", "osir_dispatch_placed", "osir_run_parts", "osir_rt_par_for_parts"];

/// El marco que interesa: el primero con línea del programa, de OSIR o de Python; si no hay, el primero propio.
fn principal(p: &[Marco]) -> Option<&Marco> {
    p.iter().find(|m| m.sitio.is_some() && m.propio).or_else(|| p.iter().find(|m| m.propio)).or(p.first())
}

pub fn corto(ruta: &str) -> &str {
    ruta.rsplit('/').next().unwrap_or(ruta)
}

fn donde(m: &Marco) -> String {
    match &m.sitio {
        Some(s) => format!("{}:{}", corto(&s.fichero), s.linea),
        None => String::new(),
    }
}

#[derive(Default)]
pub struct Opciones {
    /// Solo los últimos segundos. Sin nada, desde el arranque.
    pub ultimos: Option<f64>,
    pub lineas: usize,
    /// Enseña el código máquina de esta función.
    pub maquina: Option<String>,
    /// Reparte el tiempo de esta función entre sus partes.
    pub fases: Option<String>,
}

pub struct Gasto {
    pub marco: Marco,
    pub ns: u64,
    /// Función del sistema en la que estaba por dentro, y cuánto.
    dentro: BTreeMap<String, u64>,
    /// Desde qué línea de otra función se la llamó o, sin línea, en qué función va en línea, y cuánto.
    /// Quién la llama, dónde, y si es que está copiada en él.
    desde: BTreeMap<(String, String, bool), u64>,
}

impl Gasto {
    /// Los sitios desde los que más se llega: función, dónde (vacío si va en línea) y qué parte.
    fn llegan(&self) -> Vec<(&str, &str, bool, f64)> {
        let mut v: Vec<_> = self.desde.iter().map(|((f, d, en), ns)| (f.as_str(), d.as_str(), *en, pct(*ns, self.ns))).filter(|x| x.3 >= 10.0).collect();
        v.sort_by(|a, b| b.3.total_cmp(&a.3));
        v.truncate(3);
        v
    }
}

pub struct Espera {
    pub clase: Clase,
    pub marco: Marco,
    pub hoja: String,
    pub hilo: usize,
    pub ns: u64,
}

struct HiloVisto {
    indice: usize,
    corre: u64,
    /// De eso, lo de la última ejecución.
    aqui: u64,
    pila: Rc<Vec<Marco>>,
    clase: Clase,
    espera: bool,
    lleva: u64,
}

struct Etapa {
    de: u64,
    a: u64,
    nucleos: f64,
    funciones: Vec<(String, f64)>,
}

pub struct Vista {
    pid: u32,
    estado: String,
    /// Lo que se vio del programa. Si son varias ejecuciones, la mediana.
    pub total: u64,
    /// Lo que se vio en cada ejecución, de menor a mayor.
    duran: Vec<u64>,
    /// Cuántas veces se ha ejecutado, y en cuántas acabó antes de poder mirarlo.
    pub ejecuciones: usize,
    pub sin_mirar: usize,
    de: u64,
    pub ventana: u64,
    muestras: u64,
    periodo: u64,
    coste: f64,
    parado: f64,
    pub cpu: u64,
    hilos: Vec<HiloVisto>,
    nombres: Vec<String>,
    pub lineas: Vec<Gasto>,
    pub funciones: Vec<(String, u64)>,
    /// Lo mismo contando también lo que cada una llama.
    pub dentro: Vec<(String, u64)>,
    pub esperas: Vec<Espera>,
    etapas: Vec<Etapa>,
    pasos: Vec<(u64, u64, String, String)>,
    /// Tiempo con ninguno, uno, o varios hilos trabajando.
    a_la_vez: [u64; 3],
    solos: Vec<(String, u64)>,
    giran: u64,
    pub(super) contadores: Option<Contadores>,
    con_lineas: bool,
    maquina: Option<Maquina>,
    fases: Option<Fases>,
    pub rotura: Option<(String, Rc<Vec<Marco>>, usize)>,
    pub crash_regs: Option<CrashRegs>,
    pub memoria_dinamica: Option<MemoriaDinamica>,
    max: usize,
    /// Las líneas que se pidieron, o 0.
    pedidas: usize,
    pub equipo: Option<Equipo>,
    pub salida: Option<String>,
    /// Qué sesiones antiguas se borraron para hacer sitio a esta.
    pub borradas: Option<String>,
    /// Si el programa cuenta, lo que lleva contado, que sustituye a los tiempos.
    pub cuentas: Option<Cuentas>,
}

/// Las instrucciones de una función donde se va el tiempo.
struct Maquina {
    funcion: String,
    codigo: Vec<Instruccion>,
    falta: Option<String>,
    /// Qué parte del tiempo de la función está en lo que se enseña.
    cubre: f64,
}

struct Instruccion {
    dir: u64,
    ns: u64,
    sitio: String,
    texto: String,
    /// No va justo detrás de la anterior.
    salto: bool,
}

/// Lo más que se enseña de una vez.
const INSTRUCCIONES: u64 = 80;

/// `calientes`: por imagen y dirección, el tiempo de cada instrucción de la función. Se enseñan los
/// tramos donde está el tiempo, aunque la función se haya copiado en varios sitios.
fn maquina(funcion: &str, calientes: &HashMap<(usize, u64), u64>, imagenes: &[(String, [u8; 16], Rc<Binario>)]) -> Maquina {
    let nada = |m: String| Maquina { funcion: funcion.to_string(), codigo: vec![], falta: Some(m), cubre: 0.0 };
    let mut puntos: Vec<((usize, u64), u64)> = calientes.iter().map(|(d, ns)| (*d, *ns)).collect();
    puntos.sort_by_key(|(d, ns)| (std::cmp::Reverse(*ns), *d));
    let total: u64 = puntos.iter().map(|p| p.1).sum();
    if total == 0 {
        return nada("no hay ninguna muestra en esa función".into());
    }
    // De la más cara a la más barata, con un poco alrededor, hasta llenar lo que se enseña.
    let mut tramos: Vec<(usize, u64, u64)> = vec![];
    for &((imagen, d), ns) in &puntos {
        let mut con = tramos.clone();
        con.push((imagen, d.saturating_sub(24), d + 20));
        con.sort_unstable();
        let mut juntos: Vec<(usize, u64, u64)> = vec![];
        for t in con {
            match juntos.last_mut() {
                Some(u) if u.0 == t.0 && t.1 <= u.2 + 16 => u.2 = u.2.max(t.2),
                _ => juntos.push(t),
            }
        }
        let largo: u64 = juntos.iter().map(|t| t.2 - t.1).sum();
        if !tramos.is_empty() && (largo > 4 * INSTRUCCIONES || 200 * ns < total) {
            break;
        }
        tramos = juntos;
    }
    // Desde el principio de la función: en x86-64 no se puede empezar a leer en cualquier sitio.
    let mut funciones: BTreeMap<(usize, u64), u64> = BTreeMap::new();
    for (imagen, de, a) in &mut tramos {
        let inicio = imagenes[*imagen].2.simbolo(*de + 24).map_or(*de, |s| s.1);
        *de = (*de).max(inicio);
        let hasta = funciones.entry((*imagen, inicio)).or_default();
        *hasta = (*hasta).max(*a);
    }
    let mut codigo = vec![];
    let mut cubre = 0;
    for ((imagen, inicio), hasta) in funciones {
        let (ruta, _, b) = &imagenes[imagen];
        let rango = [format!("--start-address={inicio:#x}"), format!("--stop-address={hasta:#x}")];
        let con = |que: &str| std::process::Command::new(que).args(["-d", "--no-show-raw-insn"]).args(&rango).arg(ruta).output().ok().filter(|o| o.status.success());
        let Some(o) = con("objdump").or_else(|| con("llvm-objdump")) else { return nada("hace falta objdump para verlo".into()) };
        let (mut antes, primera) = (None, codigo.len());
        for l in String::from_utf8_lossy(&o.stdout).lines() {
            let Some((dir, instruccion)) = l.trim_start().split_once(':') else { continue };
            let Ok(dir) = u64::from_str_radix(dir, 16) else { continue };
            let Some(tramo) = tramos.iter().position(|t| t.0 == imagen && dir >= t.1.max(inicio) && dir < t.2.min(hasta)) else { continue };
            let sitio = b.sitio(dir).map_or(String::new(), |s| format!("{}:{}", corto(&s.fichero), s.linea));
            codigo.push(Instruccion { dir, ns: 0, sitio, texto: instruccion.split_whitespace().collect::<Vec<_>>().join(" "), salto: antes.is_some_and(|x| x != tramo) || (antes.is_none() && !codigo.is_empty()) });
            antes = Some(tramo);
        }
        // Cada muestra es de la instrucción que la contiene: la de una llamada no cae en su principio.
        for &((_, d), ns) in puntos.iter().filter(|p| p.0.0 == imagen && tramos.iter().any(|t| t.0 == imagen && (t.1.max(inicio)..t.2.min(hasta)).contains(&p.0.1))) {
            let i = codigo[primera..].partition_point(|c| c.dir <= d);
            if i > 0 {
                codigo[primera + i - 1].ns += ns;
                cubre += ns;
            }
        }
    }
    Maquina { funcion: funcion.to_string(), codigo, falta: None, cubre: cubre as f64 / total as f64 }
}

pub(super) struct Contadores {
    dt: f64,
    d: Pulso,
    memoria: u64,
    hay_ciclos: bool,
    hay_tipos: bool,
}

impl Contadores {
    pub(super) fn ipc(&self, k: usize) -> Option<f64> {
        (self.hay_ciclos && self.d.ciclos[k] > 1_000_000).then(|| self.d.instrucciones[k] as f64 / self.d.ciclos[k] as f64)
    }
    pub(super) fn ghz(&self, k: usize) -> Option<f64> {
        (self.hay_tipos && self.d.por_tipo[k] > 1_000_000).then(|| self.d.ciclos[k] as f64 / self.d.por_tipo[k] as f64)
    }
    fn cpu(&self) -> f64 {
        (self.d.usuario + self.d.sistema) as f64
    }
}

fn resta(a: &Pulso, b: &Pulso) -> Pulso {
    let d = |f: fn(&Pulso) -> u64| f(b).saturating_sub(f(a));
    let dos = |f: fn(&Pulso) -> [u64; 2]| [f(b)[0].saturating_sub(f(a)[0]), f(b)[1].saturating_sub(f(a)[1])];
    Pulso {
        t: d(|p| p.t),
        usuario: d(|p| p.usuario),
        sistema: d(|p| p.sistema),
        ciclos: dos(|p| p.ciclos),
        instrucciones: dos(|p| p.instrucciones),
        por_tipo: dos(|p| p.por_tipo),
        sin_nucleo: d(|p| p.sin_nucleo),
        fallos: d(|p| p.fallos),
        fallos_disco: d(|p| p.fallos_disco),
        cambios: d(|p| p.cambios),
        expulsiones: d(|p| p.expulsiones),
        memoria: b.memoria,
        leido: d(|p| p.leido),
        escrito: d(|p| p.escrito),
        energia: d(|p| p.energia),
    }
}

fn mayores(m: HashMap<String, u64>) -> Vec<(String, u64)> {
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

pub fn senal(n: i32) -> String {
    let nombre = match n {
        libc::SIGTRAP => "SIGTRAP, una comprobación de OSIR que no se cumple",
        libc::SIGILL => "SIGILL, una comprobación de OSIR que no se cumple o una instrucción que esta CPU no tiene",
        libc::SIGSEGV => "SIGSEGV, memoria que no es suya",
        libc::SIGBUS => "SIGBUS, memoria que no es suya",
        libc::SIGFPE => "SIGFPE",
        libc::SIGABRT => "SIGABRT, abortó él mismo",
        libc::SIGKILL => "SIGKILL, lo mataron desde fuera",
        libc::SIGTERM => "SIGTERM, le pidieron terminar",
        libc::SIGINT => "SIGINT, interrumpido",
        _ => return format!("señal {n}"),
    };
    nombre.to_string()
}

fn mas(a: &Pulso, b: &Pulso) -> Pulso {
    let dos = |x: [u64; 2], y: [u64; 2]| [x[0] + y[0], x[1] + y[1]];
    Pulso {
        t: a.t + b.t,
        usuario: a.usuario + b.usuario,
        sistema: a.sistema + b.sistema,
        ciclos: dos(a.ciclos, b.ciclos),
        instrucciones: dos(a.instrucciones, b.instrucciones),
        por_tipo: dos(a.por_tipo, b.por_tipo),
        sin_nucleo: a.sin_nucleo + b.sin_nucleo,
        fallos: a.fallos + b.fallos,
        fallos_disco: a.fallos_disco + b.fallos_disco,
        cambios: a.cambios + b.cambios,
        expulsiones: a.expulsiones + b.expulsiones,
        memoria: a.memoria.max(b.memoria),
        leido: a.leido + b.leido,
        escrito: a.escrito + b.escrito,
        energia: a.energia + b.energia,
    }
}

/// Lo visto en una ejecución, o en varias iguales puestas una encima de otra desde su arranque.
#[derive(Default)]
pub struct Suma {
    pid: u32,
    estado: u32,
    /// Lo que se vio de cada ejecución.
    duran: Vec<u64>,
    /// La ventana: dónde empieza y acaba la más larga, y la suma de todas.
    de: Option<u64>,
    fin: u64,
    ventana: u64,
    muestras: u64,
    periodo: u64,
    observador: u64,
    parados: u64,
    corrido: u64,
    lineas: HashMap<(Option<Sitio>, String), Gasto>,
    funciones: HashMap<String, u64>,
    dentro: HashMap<String, u64>,
    esperas: HashMap<(Clase, String, String, usize), Espera>,
    hilos: BTreeMap<usize, HiloVisto>,
    vivos: Vec<bool>,
    nombres: Vec<String>,
    giran: u64,
    utiles: Vec<(u64, u64, String)>,
    a_la_vez: [u64; 3],
    solos: HashMap<String, u64>,
    pasos: Vec<(u64, u64, String, String)>,
    pub(super) contadores: Option<Contadores>,
    con_lineas: bool,
    rotura: Option<(String, Rc<Vec<Marco>>, usize)>,
    /// Por imagen y dirección, el tiempo de cada instrucción de la función pedida.
    calientes: HashMap<(usize, u64), u64>,
    fases: Option<Fases>,
    imagenes: Vec<(String, [u8; 16], Rc<Binario>)>,
}

impl Suma {
    pub fn suma(&mut self, r: &Registro, binarios: &mut Binarios, o: &Opciones) {
        let mut tr = Traductor::de(r, binarios);
        let fin = r.ahora;
        let primero = r.tramos.first().map_or(0, |t| t.de);
        let de = o.ultimos.map_or(0, |s| fin.saturating_sub((s * 1e9) as u64)).max(primero);
        let ventana = fin.saturating_sub(de).max(1);
        let tramos: Vec<Tramo> = r.tramos.iter().filter(|t| t.a > de).map(|t| Tramo { de: t.de.max(de), ..*t }).collect();
        self.pid = r.pid;
        self.estado = r.estado;
        self.duran.push(fin);
        self.de = Some(self.de.map_or(de, |d| d.min(de)));
        self.fin = self.fin.max(fin);
        self.ventana += ventana;
        self.muestras += r.muestras;
        self.periodo = r.periodo;
        self.observador += r.cpu_observador;
        self.parados += r.parados;
        self.con_lineas |= tr.binarios.iter().flatten().any(|b| b.con_lineas());
        // La misma biblioteca puede estar en otro puesto en cada ejecución.
        let imagenes: Vec<Option<usize>> = r
            .imagenes
            .iter()
            .zip(&tr.binarios)
            .map(|(i, b)| {
                let b = b.as_ref()?;
                Some(self.imagenes.iter().position(|x| x.0 == i.ruta && x.1 == i.uuid).unwrap_or_else(|| {
                    self.imagenes.push((i.ruta.clone(), i.uuid, b.clone()));
                    self.imagenes.len() - 1
                }))
            })
            .collect();
        for h in self.hilos.values_mut() {
            h.aqui = 0;
        }
        if let Some(f) = &o.fases {
            self.fases.get_or_insert_with(|| Fases::de(f));
        }
        let ajuste = ajustes(r, |t| t.turno || t.espera || clasifica(&tr.pila(t.pila), false) == Clase::Turno);
        let mut utiles: Vec<(u64, u64, String)> = vec![];
        for t in &tramos {
            let pila = tr.pila(t.pila);
            let clase = if t.turno { Clase::Turno } else { clasifica(&pila, t.espera) };
            let espera = t.espera || clase == Clase::Turno;
            let ns = t.a - t.de;
            let marco = principal(&pila).cloned().unwrap_or(Marco { funcion: "(sin dato)".into(), sitio: None, inline_llamada: None, texto: None, propio: false, simbolo: String::new(), trozo: "".into(), lugar: None, de: De::Nativo });
            let h = self.hilos.entry(t.hilo).or_insert(HiloVisto { indice: t.hilo, corre: 0, aqui: 0, pila: pila.clone(), clase, espera, lleva: 0 });
            // Lo que lleva parado en el mismo sitio, aunque empezara antes de la ventana.
            (h.lleva, h.pila, h.clase, h.espera) = (t.a - t.de, pila.clone(), clase, espera);
            if espera {
                let hoja = pila.first().map_or(String::new(), |m| m.trozo().trim_start_matches('_').to_string());
                let e = self.esperas.entry((clase, marco.funcion.clone(), donde(&marco), t.hilo)).or_insert(Espera { clase, marco, hoja, hilo: t.hilo, ns: 0 });
                e.ns += ns;
                continue;
            }
            let ns = (ns as f64 * ajuste[t.hilo]) as u64;
            h.corre += ns;
            h.aqui += ns;
            if clase == Clase::Reparto {
                self.giran += ns;
            } else {
                utiles.push((t.de, t.a, marco.funcion.clone()));
            }
            if let Some(m) = pila.iter().find(|m| m.propio)
                && let Some((i, dir)) = m.lugar
                && let Some(i) = imagenes[i]
                && o.maquina.as_ref().is_some_and(|f| *f == m.funcion || m.trozo() == f)
            {
                *self.calientes.entry((i, dir)).or_default() += ns;
            }
            if let Some(f) = &mut self.fases
                && let Some(c) = camino_en(&pila, &f.funcion, clase == Clase::Reparto, &tr.binarios)
            {
                f.suma(c, ns);
            }
            *self.funciones.entry(marco.funcion.clone()).or_default() += ns;
            for (i, m) in pila.iter().enumerate().filter(|(_, m)| m.propio) {
                // El símbolo es quien tiene el código; la línea dice de qué función salió.
                let trozo = m.trozo();
                for f in [Some(m.funcion.as_str()), (trozo != m.funcion).then_some(trozo)].into_iter().flatten() {
                    if !pila[..i].iter().any(|x| x.propio && (x.funcion == f || x.trozo() == f)) {
                        *self.dentro.entry(f.to_string()).or_default() += ns;
                    }
                }
            }
            let g = self.lineas.entry((marco.sitio.clone(), marco.funcion.clone())).or_insert(Gasto { marco, ns: 0, dentro: BTreeMap::new(), desde: BTreeMap::new() });
            g.ns += ns;
            let aqui = pila.iter().position(|m| m.sitio == g.marco.sitio && m.funcion == g.marco.funcion).unwrap_or(0);
            let trozo = pila.get(aqui).map_or("", |m| m.trozo());
            let llega = if trozo != g.marco.funcion {
                let donde_inline = pila.get(aqui).and_then(|m| m.inline_llamada.as_ref()).map(|s| format!("{}:{}", corto(&s.fichero), s.linea)).unwrap_or_default();
                Some((trozo.to_string(), donde_inline, true))
            } else {
                pila[aqui..].iter().find(|m| m.propio && m.funcion != g.marco.funcion).map(|m| (m.funcion.clone(), donde(m), false))
            };
            if let Some(k) = llega.filter(|k| !k.0.is_empty()) {
                *g.desde.entry(k).or_default() += ns;
            }
            // De una línea de Python, lo que llama; y si no sale de ahí, qué hace el intérprete.
            let dentro = pila[..aqui].iter().find(|m| m.de != De::Interprete).or(pila[..aqui].first());
            if let Some(hoja) = dentro.filter(|m| m.simbolo != g.marco.simbolo) {
                let sitio = donde(hoja);
                let nombre = hoja.trozo().trim_start_matches('_');
                *g.dentro.entry(if sitio.is_empty() { nombre.to_string() } else { format!("{nombre} {sitio}") }).or_default() += ns;
            }
        }

        // Cuántos hilos trabajan a la vez, y quién cuando trabaja uno solo.
        let mut cortes: Vec<(u64, bool, usize)> = utiles.iter().enumerate().flat_map(|(i, (x, y, _))| [(*x, true, i), (*y, false, i)]).collect();
        cortes.sort_by_key(|c| (c.0, c.1));
        let (mut activos, mut desde): (Vec<usize>, u64) = (vec![], de);
        for (t, entra, i) in cortes {
            let ns = t.saturating_sub(desde);
            self.a_la_vez[activos.len().min(2)] += ns;
            if let [uno] = activos[..] {
                *self.solos.entry(utiles[uno].2.clone()).or_default() += ns;
            }
            desde = t.max(desde);
            if entra { activos.push(i) } else { activos.retain(|&k| k != i) }
        }
        self.a_la_vez[0] += fin.saturating_sub(desde);
        self.utiles.append(&mut utiles);

        // Los últimos sitios por los que pasó el hilo que más trabaja.
        let guia = self.hilos.values().max_by_key(|h| h.aqui).map(|h| h.indice);
        self.pasos.clear();
        for t in tramos.iter().rev().filter(|t| Some(t.hilo) == guia) {
            let pila = tr.pila(t.pila);
            let Some(m) = principal(&pila) else { continue };
            let clase = if t.turno { Clase::Turno } else { clasifica(&pila, t.espera) };
            let que = if t.espera || clase == Clase::Turno { format!("{} ({})", m.funcion, clase.texto()) } else { m.funcion.clone() };
            let llenos = self.pasos.len() == 12;
            match self.pasos.last_mut() {
                Some(p) if p.2 == que => p.0 = t.de,
                _ if llenos => break,
                _ => self.pasos.push((t.de, t.a, que, donde(m))),
            }
        }
        self.pasos.reverse();

        // Contadores: del pulso anterior a la ventana al último.
        let ultimo = r.pulsos.last();
        let antes = r.pulsos.iter().rev().find(|p| p.t <= de).copied().unwrap_or_default();
        if let Some(u) = ultimo.filter(|u| u.t > antes.t) {
            let d = resta(&antes, u);
            let c = self.contadores.get_or_insert(Contadores { dt: 0.0, memoria: 0, hay_ciclos: r.hay_ciclos, hay_tipos: r.hay_tipos, d: Pulso::default() });
            c.dt += d.t as f64;
            c.memoria = c.memoria.max(u.memoria);
            c.d = mas(&c.d, &d);
        }
        // Sobre lo que han corrido entre todos.
        self.corrido += ultimo.map_or(0, |p| p.usuario + p.sistema);
        if r.estado == 3 {
            let mut pila = tr.pila(r.pila_rota).to_vec();
            if let Some(m) = pila.first_mut()
                && let Some((i, dir)) = m.lugar
                && m.sitio.is_some()
                && let Some(b) = tr.binarios[i].as_ref().filter(|b| b.sin_linea(dir))
            {
                let func = m.trozo().to_string();
                let cand = b.comprobaciones(&func);
                let detalle = if cand.is_empty() {
                    "una de sus comprobaciones: comparten la instrucción que para el programa, y no se sabe cuál fue".into()
                } else {
                    let lista: Vec<String> = cand.iter().take(4).map(|(f, l, t)| format!("{}:{} ({})", corto(f), l, recorta(t))).collect();
                    format!("una de sus comprobaciones: comparten la instrucción que para el programa (candidatas: {})", lista.join("; "))
                };
                (m.funcion, m.sitio, m.texto) = (func, None, Some(detalle));
            }
            self.rotura.get_or_insert_with(|| (senal(r.senal), Rc::new(pila), r.hilo_roto as usize));
        }
        self.vivos = r.hilos.iter().map(|h| h.vivo).collect();
        if r.hilos.len() > self.nombres.len() {
            self.nombres = r.hilos.iter().enumerate().map(|(i, h)| match (i, h.nombre.as_str()) {
                (0, _) => "principal".into(),
                (_, "") => format!("hilo {i}"),
                (_, n) => format!("hilo {i} «{n}»"),
            }).collect();
        }
    }

    /// La ventana en trozos iguales, juntando los seguidos que hacen lo mismo.
    fn etapas(&self) -> Vec<Etapa> {
        const TROZOS: u64 = 16;
        let (de, fin, veces) = (self.de.unwrap_or(0), self.fin, self.duran.len() as f64);
        let paso = fin.saturating_sub(de).max(1).div_ceil(TROZOS);
        let mut cubos: Vec<HashMap<&str, u64>> = vec![HashMap::new(); TROZOS as usize];
        for (x0, y0, f) in &self.utiles {
            for k in (x0 - de) / paso..=((y0 - de).saturating_sub(1) / paso).min(TROZOS - 1) {
                let (x, y) = (de + k * paso, de + (k + 1) * paso);
                *cubos[k as usize].entry(f).or_default() += y0.min(&y).saturating_sub(*x0.max(&x));
            }
        }
        let mut juntos: Vec<(u64, u64, HashMap<&str, u64>)> = vec![];
        for (k, c) in cubos.into_iter().enumerate() {
            let cabeza = |c: &HashMap<&str, u64>| c.iter().max_by_key(|(f, n)| (**n, **f)).map(|(f, _)| f.to_string());
            let (x, y) = (de + k as u64 * paso, (de + (k as u64 + 1) * paso).min(fin));
            if x >= fin {
                break;
            }
            match juntos.last_mut() {
                Some(u) if cabeza(&u.2) == cabeza(&c) => {
                    u.1 = y;
                    for (f, n) in c {
                        *u.2.entry(f).or_default() += n;
                    }
                }
                _ => juntos.push((x, y, c)),
            }
        }
        juntos
            .into_iter()
            .map(|(x, y, c)| {
                let suma: u64 = c.values().sum();
                let mut f: Vec<(String, f64)> = c.into_iter().map(|(f, n)| (f.to_string(), n as f64 / suma.max(1) as f64)).collect();
                f.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                f.retain(|f| f.1 >= 0.1);
                f.truncate(3);
                Etapa { de: x, a: y, nucleos: suma as f64 / (y - x).max(1) as f64 / veces, funciones: f }
            })
            .collect()
    }

    pub fn vista(self, o: &Opciones) -> Vista {
        let etapas = self.etapas();
        let mut lineas: Vec<Gasto> = self.lineas.into_values().collect();
        lineas.sort_by(|a, b| b.ns.cmp(&a.ns).then_with(|| (&a.marco.sitio, &a.marco.funcion).cmp(&(&b.marco.sitio, &b.marco.funcion))));
        let mut esperas: Vec<Espera> = self.esperas.into_values().collect();
        esperas.sort_by(|a, b| b.ns.cmp(&a.ns).then(a.hilo.cmp(&b.hilo)));
        let mut duran = self.duran;
        duran.sort_unstable();
        let visto: u64 = duran.iter().sum();
        Vista {
            pid: self.pid,
            estado: match self.estado {
                1 => "en marcha".into(),
                2 => "terminado".into(),
                _ => "roto".into(),
            },
            total: duran.get(duran.len() / 2).copied().unwrap_or(0),
            ejecuciones: duran.len(),
            sin_mirar: 0,
            duran,
            de: self.de.unwrap_or(0),
            ventana: self.ventana,
            muestras: self.muestras,
            periodo: self.periodo,
            coste: self.observador as f64 / visto.max(1) as f64,
            parado: self.parados as f64 / (self.parados + self.corrido).max(1) as f64,
            cpu: self.funciones.values().sum(),
            hilos: self.hilos.into_values().filter(|h| self.vivos.get(h.indice).is_some_and(|x| *x) || h.corre > 0).collect(),
            nombres: self.nombres,
            lineas,
            funciones: mayores(self.funciones),
            dentro: mayores(self.dentro),
            esperas,
            etapas,
            pasos: self.pasos,
            a_la_vez: self.a_la_vez,
            solos: mayores(self.solos),
            giran: self.giran,
            contadores: self.contadores,
            con_lineas: self.con_lineas,
            maquina: o.maquina.as_ref().map(|f| maquina(f, &self.calientes, &self.imagenes)),
            fases: self.fases,
            rotura: self.rotura,
            crash_regs: None,
            memoria_dinamica: None,
            max: if o.lineas == 0 { 12 } else { o.lineas },
            pedidas: o.lineas,
            equipo: None,
            salida: None,
            borradas: None,
            cuentas: None,
        }
    }
}

pub fn pct(a: u64, b: u64) -> f64 {
    100.0 * a as f64 / b.max(1) as f64
}

fn seg(ns: u64) -> String {
    let s = ns as f64 / 1e9;
    if s >= 10.0 { format!("{s:.1} s") } else if s >= 1.0 { format!("{s:.2} s") } else { format!("{:.1} ms", s * 1e3) }.replace('.', ",")
}

pub fn n(x: f64, cifras: usize) -> String {
    format!("{x:.cifras$}").replace('.', ",")
}

pub fn bytes(b: f64) -> String {
    let (v, u) = if b >= 1e9 { (b / 1e9, "GB") } else if b >= 1e6 { (b / 1e6, "MB") } else { (b / 1e3, "KB") };
    format!("{} {u}", n(v, if v < 10.0 { 1 } else { 0 }))
}

/// `a ← b ← c`, sin repetir ni pasar de unos cuantos.
fn camino(p: &[Marco]) -> String {
    let mut partes: Vec<String> = vec![];
    for m in p.iter().filter(|m| m.propio) {
        let d = donde(m);
        let s = if d.is_empty() { m.funcion.clone() } else { format!("{} ({d})", m.funcion) };
        if partes.last() != Some(&s) {
            partes.push(s);
        }
    }
    if partes.is_empty() {
        partes.extend(p.iter().take(3).map(|m| m.funcion.clone()));
    }
    partes.truncate(6);
    partes.join(" ← ")
}

pub fn recorta(s: &str) -> String {
    if s.chars().count() <= 90 { s.to_string() } else { s.chars().take(89).collect::<String>() + "…" }
}

impl Vista {
    /// Qué parte de la CPU del proceso está en las muestras, si se le ha visto entero.
    fn explica(&self) -> Option<f64> {
        let c = self.contadores.as_ref().filter(|c| c.cpu() >= 5e6 && c.dt >= 0.9 * self.ventana as f64)?;
        Some(100.0 * self.cpu as f64 / c.cpu())
    }

    /// Lo que las cifras dicen que merece la pena mirar, con la cifra delante.
    pub fn pistas(&self) -> Vec<String> {
        let mut p: Vec<String> = self.borradas.iter().cloned().collect();
        if let Some((s, pila, _)) = &self.rotura {
            p.push(format!("Se rompió ({s}) en {}.", camino(pila)));
        }
        if !self.con_lineas {
            let python = self.lineas.iter().any(|g| g.marco.de == De::Python) || self.esperas.iter().any(|e| e.marco.de == De::Python);
            p.push(if python {
                "De lo que llama Python solo se ven funciones: ninguna biblioteca trae líneas de OSIR. Compila la que te interese con --lines (no cambia el código).".into()
            } else {
                "Ningún binario trae líneas de OSIR: solo se ven funciones. Compila con --lines (no cambia el código) o pasa el .osir.".to_string()
            });
        }
        if let Some(p1) = self.explica().filter(|p| *p < 80.0) {
            p.push(format!("Las muestras solo explican el {} % de la CPU que ha gastado: el resto es del arranque y de lo que los hilos hacen al nacer y al acabar, entre dos miradas.", n(p1, 0)));
        }
        if self.cpu < 30_000_000 {
            p.push("Hay muy pocas muestras para fiarse del reparto: dale una entrada mayor, mira durante más tiempo o ejecútalo varias veces (--repeat, o veces en MCP).".into());
            return p;
        }
        let trabajan = self.hilos.iter().filter(|h| h.corre > self.ventana / 50).count();
        if trabajan > 1 && pct(self.a_la_vez[1], self.ventana) >= 20.0 {
            let quien: Vec<String> = self.solos.iter().take(2).map(|(f, ns)| format!("{f} {} %", n(pct(*ns, self.a_la_vez[1]), 0))).collect();
            p.push(format!("El {} % del tiempo trabaja un solo hilo ({}): eso no baja añadiendo hilos.", n(pct(self.a_la_vez[1], self.ventana), 0), quien.join(", ")));
        }
        if pct(self.giran, self.cpu) >= 10.0 {
            p.push(format!("El {} % de la CPU se va en hilos que giran esperando a los demás: el reparto es desigual o los trozos, muy pequeños.", n(pct(self.giran, self.cpu), 0)));
        }
        if let Some(e) = self.esperas.iter().find(|e| !matches!(e.clase, Clase::SinTrabajo) && e.hilo == 0 && pct(e.ns, self.ventana) >= 20.0) {
            p.push(format!("El hilo principal pasa el {} % del tiempo parado en {} ({}).", n(pct(e.ns, self.ventana), 0), e.marco.funcion, e.clase.texto()));
        }
        if let Some(c) = &self.contadores {
            if let Some(ipc) = c.ipc(0).filter(|i| *i < 1.0) {
                p.push(format!("{} instrucciones por ciclo es poco: suele ser espera a memoria o divisiones, no falta de cálculo.", n(ipc, 2)));
            }
            let total = c.d.por_tipo[0] + c.d.por_tipo[1];
            if c.hay_tipos && total > 0 && pct(c.d.por_tipo[1], total) >= 30.0 {
                p.push(format!("El {} % del trabajo cayó en núcleos de bajo consumo.", n(pct(c.d.por_tipo[1], total), 0)));
            }
            if c.d.sistema as f64 / c.cpu().max(1.0) >= 0.3 {
                let fallos = c.d.fallos as f64 / (c.dt / 1e9);
                let extra = if fallos > 20_000.0 { format!(" Hay {} páginas nuevas por segundo: reserva memoria una y otra vez.", n(fallos, 0)) } else { String::new() };
                p.push(format!("El {} % de la CPU es del sistema operativo, no del programa.{extra}", n(100.0 * c.d.sistema as f64 / c.cpu(), 0)));
            }
            if c.d.sin_nucleo as f64 / c.cpu().max(1.0) >= 0.15 {
                p.push(format!("Sus hilos esperaron {} a que quedara un núcleo libre: el equipo está cargado y los tiempos salen inflados.", seg(c.d.sin_nucleo)));
            }
        }
        if let Some(e) = &self.equipo {
            p.extend(e.avisos());
        }
        p
    }

    /// Los hilos parados en el mismo sitio y por lo mismo, juntos. El principal va aparte.
    fn paradas(&self) -> Vec<Vec<&Espera>> {
        let mut v: Vec<Vec<&Espera>> = vec![];
        for e in self.esperas.iter().filter(|e| e.clase != Clase::SinTrabajo && pct(e.ns, self.ventana) >= 1.0) {
            let igual = |x: &Espera| x.hilo != 0 && e.hilo != 0 && x.clase == e.clase && x.marco.funcion == e.marco.funcion && x.marco.sitio == e.marco.sitio;
            match v.iter_mut().find(|g| igual(g[0])) {
                Some(g) => g.push(e),
                None => v.push(vec![e]),
            }
        }
        v.sort_by_key(|g| std::cmp::Reverse(g.iter().map(|e| e.ns).sum::<u64>() / g.len() as u64));
        v
    }

    pub fn texto(&self) -> String {
        let mut s = String::new();
        if self.ejecuciones > 1 {
            let (menos, mas) = (self.duran.first().copied().unwrap_or(0), self.duran.last().copied().unwrap_or(0));
            let _ = write!(s, "{} ejecuciones: {}. Cada una, {} de mediana (entre {} y {}). ", self.ejecuciones, self.salida.as_deref().unwrap_or(&self.estado), seg(self.total), seg(menos), seg(mas));
            if self.sin_mirar > 0 {
                let _ = write!(s, "{} acabaron antes de poder mirarlas. ", self.sin_mirar);
            }
            s.truncate(s.trim_end().len());
            s.push('\n');
            s.push_str("Lo que sigue es la suma de todas. ");
        } else {
            let _ = writeln!(s, "Proceso {} {}. Se le ve durante {}.", self.pid, self.salida.as_deref().unwrap_or(&self.estado), seg(self.total));
            if self.cuentas.is_none() {
                let _ = write!(s, "Ventana: {} s a {} s. ", n(self.de as f64 / 1e9, 2), n((self.de + self.ventana) as f64 / 1e9, 2));
            }
        }
        if self.cuentas.is_none() {
            let _ = writeln!(
                s,
                "Se mira cada {} ms y cuesta el {} % de un núcleo; por mirarlo ha estado parado el {} % de lo que corre. {} muestras.",
                n(self.periodo as f64 / 1e6, 1), n(100.0 * self.coste, 1), n(100.0 * self.parado, 2), self.muestras
            );
        } else if self.ejecuciones > 1 {
            s.push('\n');
        }
        if let Some((senal, pila, h)) = &self.rotura {
            let _ = writeln!(s, "\nSE ROMPIÓ: {senal}\n  {}: {}", self.nombres.get(*h).map_or("?", |n| n), camino(pila));
            if let Some(m) = pila.first().filter(|m| m.propio && m.texto.is_some()).or_else(|| principal(pila))
                && let Some(t) = &m.texto
            {
                let _ = writeln!(s, "    | {}", recorta(t));
            }
            if let Some(cr) = &self.crash_regs {
                let _ = writeln!(s, "  Contexto ({}): pc={:#x} sp={:#x} addr={:#x} flags={:#x}", cr.arch, cr.pc, cr.sp, cr.si_addr, cr.flags);
                let top_regs: Vec<String> = cr.regs.iter().take(8).map(|(k, v)| format!("{k}={v:#x}")).collect();
                if !top_regs.is_empty() {
                    let _ = writeln!(s, "  Registros: {}", top_regs.join(" "));
                }
                if let Some(pista) = &cr.pista {
                    let _ = writeln!(s, "  Causa probable (registros): {pista}");
                }
            }
        }
        if self.estado == "en marcha" && self.salida.is_none() {
            let _ = writeln!(s, "\nAHORA");
            for h in &self.hilos {
                let que = if h.espera { format!("{} desde hace {}", h.clase.texto(), seg(h.lleva)) } else { h.clase.texto().to_string() };
                let _ = writeln!(s, "  {}: {que}. {}", self.nombres[h.indice], camino(&h.pila));
                if !h.espera && let Some(t) = principal(&h.pila).and_then(|m| m.texto.as_ref()) {
                    let _ = writeln!(s, "    | {}", recorta(t));
                }
            }
        }
        if let Some(c) = &self.cuentas {
            s.push_str(&c.texto(self.pedidas));
            return s;
        }
        let cada = if self.ejecuciones > 1 { format!("; {} de CPU en cada ejecución", seg(self.cpu / self.duran.len().max(1) as u64)) } else { String::new() };
        let _ = writeln!(s, "\nDÓNDE SE VA LA CPU ({} núcleos de media{cada})", n(self.cpu as f64 / self.ventana as f64, 2));
        for g in self.lineas.iter().take(self.max).filter(|g| pct(g.ns, self.cpu) >= 0.5) {
            let dentro = g.dentro.iter().max_by_key(|d| d.1).filter(|d| pct(*d.1, g.ns) >= 30.0).map_or(String::new(), |d| format!(" [en {}]", d.0));
            let llegan = g.llegan();
            let desde: Vec<String> = llegan.iter().map(|(f, d, en, p)| {
                let sitio = format!("{} {f} {d}", if *en { "en línea en" } else { "←" }).trim_end().to_string();
                if *p >= 90.0 { sitio } else { format!("{sitio} {} %", n(*p, 0)) }
            }).collect();
            let desde = if desde.is_empty() { String::new() } else { format!("  ({})", desde.join(", ")) };
            let _ = writeln!(s, "  {:>5} %  {:<24} {}{dentro}{desde}", n(pct(g.ns, self.cpu), 1), donde(&g.marco), g.marco.funcion);
            if let Some(t) = &g.marco.texto {
                let _ = writeln!(s, "           | {}", recorta(t));
            }
        }
        if self.funciones.len() > 1 {
            let f: Vec<String> = self.funciones.iter().take(8).filter(|f| pct(f.1, self.cpu) >= 1.0).map(|(f, ns)| format!("{f} {} %", n(pct(*ns, self.cpu), 1))).collect();
            let _ = writeln!(s, "  Por función: {}", f.join(", "));
        }
        if let Some(f) = &self.fases {
            s.push_str(&f.texto(self.cpu));
        }
        if let Some(m) = &self.maquina {
            let _ = writeln!(s, "\nCÓDIGO MÁQUINA DE {}", m.funcion);
            if let Some(f) = &m.falta {
                let _ = writeln!(s, "  {f}");
            } else {
                let _ = writeln!(s, "  El {} % de su tiempo está aquí. El de una instrucción lenta suele aparecer en la siguiente, que es la que la espera.", n(100.0 * m.cubre, 0));
            }
            for i in &m.codigo {
                let p = if i.ns > 0 { format!("{} %", n(pct(i.ns, self.cpu), 1)) } else { String::new() };
                let _ = writeln!(s, "{}  {p:>7}  {:x}  {:<44} {}", if i.salto { "  …\n" } else { "" }, i.dir, i.texto, i.sitio);
            }
        }
        let paradas = self.paradas();
        if !paradas.is_empty() {
            let _ = writeln!(s, "\nDÓNDE SE ESPERA");
            for g in paradas.iter().take(8) {
                let (e, media) = (g[0], pct(g.iter().map(|e| e.ns).sum::<u64>() / g.len() as u64, self.ventana));
                let quien = if g.len() == 1 { self.nombres[e.hilo].clone() } else { format!("{} hilos, de media", g.len()) };
                let _ = writeln!(s, "  {:>5} %  {quien}: {} en {} {} [{}]", n(media, 1), e.clase.texto(), e.marco.funcion, donde(&e.marco), e.hoja);
            }
        }
        let _ = writeln!(s, "\nPOR DÓNDE HA PASADO");
        for e in &self.etapas {
            let f: Vec<String> = e.funciones.iter().map(|(f, p)| format!("{f} {} %", n(100.0 * p, 0))).collect();
            let f = if f.is_empty() { "nadie calcula".to_string() } else { f.join(", ") };
            let _ = writeln!(s, "  {:>8}–{:<8} s  {} núcleos  {f}", n(e.de as f64 / 1e9, 3), n(e.a as f64 / 1e9, 3), n(e.nucleos, 1));
        }
        if self.pasos.len() > 1 {
            let _ = writeln!(s, "  Últimos pasos del hilo que más trabaja:");
            for (de, a, que, sitio) in &self.pasos {
                let _ = writeln!(s, "    {:>9} s  {:>9}  {que} {sitio}", n(*de as f64 / 1e9, 4), seg(a - de));
            }
        }
        let [cero, uno, varios] = self.a_la_vez.map(|x| n(pct(x, self.ventana), 0));
        let _ = writeln!(s, "  Hilos calculando a la vez: ninguno {cero} %, uno {uno} %, varios {varios} % del tiempo.");
        if let Some(c) = &self.contadores {
            let mut v = vec![format!("{} núcleos", n(c.cpu() / c.dt, 2)), format!("{} % del sistema operativo", n(100.0 * c.d.sistema as f64 / c.cpu().max(1.0), 0))];
            for (k, tipo) in [(0, if c.hay_tipos { "rápidos: " } else { "" }), (1, "de bajo consumo: ")] {
                if let Some(ipc) = c.ipc(k) {
                    let ghz = c.ghz(k).map_or(String::new(), |g| format!(" a {} GHz", n(g, 2)));
                    v.push(format!("{tipo}{} instrucciones por ciclo{ghz}", n(ipc, 2)));
                }
            }
            v.push(format!("{} de memoria", bytes(c.memoria as f64)));
            if c.d.leido + c.d.escrito > 1_000_000 {
                v.push(format!("disco: lee {}/s, escribe {}/s", bytes(c.d.leido as f64 / (c.dt / 1e9)), bytes(c.d.escrito as f64 / (c.dt / 1e9))));
            }
            if c.d.energia > 0 {
                v.push(format!("{} W", n(c.d.energia as f64 / c.dt, 1)));
            }
            let _ = writeln!(s, "\nPROCESADOR, PARA ESTE PROGRAMA\n  {}", v.join("; "));
        }
        if let Some(mem) = &self.memoria_dinamica {
            let _ = writeln!(
                s,
                "\nMEMORIA DINÁMICA\n  {} reservas y {} liberaciones; {} en total, {} como mucho a la vez y {} sin liberar",
                mem.llamadas, mem.liberaciones, bytes(mem.bytes_totales as f64), bytes(mem.bytes_pico as f64), bytes(mem.bytes_sin_liberar as f64)
            );
            for sm in mem.sitios.iter().take(self.max) {
                let d = sm.sitio.as_ref().map(|x| format!("{}:{}", corto(&x.fichero), x.linea)).unwrap_or_default();
                let fuga = if sm.bytes_vivos > 0 { format!(", sin liberar {}", bytes(sm.bytes_vivos as f64)) } else { String::new() };
                let _ = writeln!(
                    s,
                    "  {:>9}  {:>6} llamadas  pico {:>8}{fuga}  {:<24} {}",
                    bytes(sm.bytes_totales as f64), sm.llamadas, bytes(sm.bytes_pico as f64), d, sm.funcion
                );
                if let Some(t) = &sm.texto {
                    let _ = writeln!(s, "             | {}", recorta(t));
                }
            }
        }
        if let Some(e) = &self.equipo {
            let _ = write!(s, "\nEQUIPO\n{}", e.texto());
        }
        let p = self.pistas();
        if !p.is_empty() {
            let _ = writeln!(s, "\nPISTAS");
            for x in p {
                let _ = writeln!(s, "  - {x}");
            }
        }
        s
    }

    pub fn json(&self) -> J {
        let marco = |m: &Marco| {
            obj! {"funcion": m.funcion.clone(), "fichero": m.sitio.as_ref().map(|s| s.fichero.clone()),
                  "linea": m.sitio.as_ref().map(|s| s.linea), "texto": m.texto.clone()}
        };
        let pila = |p: &[Marco]| J::Lista(p.iter().filter(|m| m.propio).take(8).map(marco).collect());
        let con = |j: J, mas: J| match (j, mas) {
            (J::Obj(mut a), J::Obj(b)) => {
                a.extend(b);
                J::Obj(a)
            }
            (j, _) => j,
        };
        let porcentajes = |v: &[(String, u64)], total: u64| J::Lista(v.iter().take(self.max).map(|(f, ns)| obj! {"funcion": f.clone(), "porcentaje": pct(*ns, total)}).collect());
        let ahora = J::Lista(self.hilos.iter().map(|h| obj! {
            "hilo": self.nombres[h.indice].clone(), "hace": h.clase.texto(), "espera": h.espera,
            "lleva_ms": h.lleva as f64 / 1e6, "cpu_porcentaje": pct(h.corre, self.ventana), "pila": pila(&h.pila)}).collect());
        let rotura = self.rotura.as_ref().map(|(s, p, h)| {
            let regs_j = self.crash_regs.as_ref().map(|cr| obj! {
                "arch": cr.arch.clone(), "senal_num": cr.sig, "direccion_fallo": format!("{:#x}", cr.si_addr), "si_code": cr.si_code,
                "pc": format!("{:#x}", cr.pc), "sp": format!("{:#x}", cr.sp), "lr": format!("{:#x}", cr.lr), "fp": format!("{:#x}", cr.fp),
                "flags": format!("{:#x}", cr.flags), "pista": cr.pista.clone(),
                "gpr": J::Obj(cr.regs.iter().map(|(k, v)| (k.clone(), J::Txt(format!("{v:#x}")))).collect()),
            });
            obj! {"motivo": s.clone(), "hilo": self.nombres.get(*h).cloned(), "pila": pila(p), "registros": regs_j}
        });
        let mem_din_j = self.memoria_dinamica.as_ref().map(|mem| obj! {
            "llamadas": mem.llamadas, "liberaciones": mem.liberaciones,
            "bytes_totales": mem.bytes_totales, "bytes_pico": mem.bytes_pico,
            "bytes_sin_liberar": mem.bytes_sin_liberar, "liberadas_sin_verlas_reservar": mem.ajenas, "sin_apuntar": mem.sin_apuntar,
            "sitios": J::Lista(mem.sitios.iter().take(self.max).map(|sm| obj! {
                "pc": format!("{:#x}", sm.pc), "funcion": sm.funcion.clone(), "propio": sm.propio,
                "fichero": sm.sitio.as_ref().map(|x| x.fichero.clone()), "linea": sm.sitio.as_ref().map(|x| x.linea),
                "texto": sm.texto.clone(), "llamadas": sm.llamadas, "liberaciones": sm.liberaciones,
                "bytes_totales": sm.bytes_totales, "bytes_vivos": sm.bytes_vivos, "bytes_pico": sm.bytes_pico,
            }).collect()),
        });
        if let Some(c) = &self.cuentas {
            return obj! {
                "pid": self.pid, "estado": self.salida.clone().unwrap_or_else(|| self.estado.clone()), "segundos": self.total as f64 / 1e9,
                "ejecuciones": self.ejecuciones, "sin_mirar": self.sin_mirar, "rotura": rotura, "ahora": ahora, "cuentas": c.json(),
            };
        }
        obj! {
            "pid": self.pid,
            "estado": self.salida.clone().unwrap_or_else(|| self.estado.clone()),
            "segundos": self.total as f64 / 1e9,
            "ejecuciones": self.ejecuciones, "sin_mirar": self.sin_mirar,
            "entre_s": vec![self.duran.first().copied().unwrap_or(0) as f64 / 1e9, self.duran.last().copied().unwrap_or(0) as f64 / 1e9],
            "ventana": obj! {"desde_s": self.de as f64 / 1e9, "dura_s": self.ventana as f64 / 1e9},
            "observar": obj! {"cada_ms": self.periodo as f64 / 1e6, "cuesta_porcentaje_de_un_nucleo": 100.0 * self.coste, "hilos_parados_porcentaje": 100.0 * self.parado, "muestras": self.muestras,
                "explican_porcentaje_de_la_cpu": self.explica()},
            "rotura": rotura,
            "ahora": ahora,
            "nucleos_de_media": self.cpu as f64 / self.ventana as f64,
            "lineas": J::Lista(self.lineas.iter().take(self.max).map(|g| con(marco(&g.marco), obj! {
                "porcentaje": pct(g.ns, self.cpu), "segundos_cpu": g.ns as f64 / 1e9,
                "dentro_de": g.dentro.iter().max_by_key(|d| d.1).map(|d| d.0.clone()),
                "llamada_desde": J::Lista(g.llegan().into_iter().map(|(f, d, en, p)| obj! {"funcion": f, "donde": d, "en_linea": en, "porcentaje": p}).collect())})).collect()),
            "funciones": porcentajes(&self.funciones, self.cpu),
            "fases": self.fases.as_ref().map(|f| f.json(self.cpu)),
            "codigo_maquina": self.maquina.as_ref().map(|m| obj! {
                "funcion": m.funcion.clone(), "falta": m.falta.clone(), "cubre_porcentaje": 100.0 * m.cubre,
                "instrucciones": J::Lista(m.codigo.iter().map(|i| obj! {
                    "direccion": format!("{:#x}", i.dir), "porcentaje": pct(i.ns, self.cpu), "donde": i.sitio.clone(), "instruccion": i.texto.clone(), "salto": i.salto}).collect())}),
            "funciones_con_lo_que_llaman": porcentajes(&self.dentro, self.cpu),
            "esperas": J::Lista(self.esperas.iter().filter(|e| e.clase != Clase::SinTrabajo).take(self.max).map(|e| con(marco(&e.marco), obj! {
                "hilo": self.nombres[e.hilo].clone(), "motivo": e.clase.texto(), "en": e.hoja.clone(), "porcentaje_del_tiempo": pct(e.ns, self.ventana)})).collect()),
            "recorrido": J::Lista(self.etapas.iter().map(|e| obj! {
                "desde_s": e.de as f64 / 1e9, "hasta_s": e.a as f64 / 1e9, "nucleos": e.nucleos,
                "funciones": J::Lista(e.funciones.iter().map(|(f, p)| obj! {"funcion": f.clone(), "porcentaje": 100.0 * p}).collect())}).collect()),
            "ultimos_pasos": J::Lista(self.pasos.iter().map(|(de, a, que, d)| obj! {
                "desde_s": *de as f64 / 1e9, "dura_ms": (a - de) as f64 / 1e6, "que": que.clone(), "donde": d.clone()}).collect()),
            "hilos_a_la_vez": obj! {"ninguno": pct(self.a_la_vez[0], self.ventana), "uno": pct(self.a_la_vez[1], self.ventana),
                "varios": pct(self.a_la_vez[2], self.ventana), "quien_va_solo": porcentajes(&self.solos, self.a_la_vez[1])},
            "contadores": self.contadores.as_ref().map(|c| obj! {
                "nucleos": c.cpu() / c.dt, "sistema_porcentaje": 100.0 * c.d.sistema as f64 / c.cpu().max(1.0),
                "instrucciones_por_ciclo": c.ipc(0), "ghz": c.ghz(0),
                "bajo_consumo_instrucciones_por_ciclo": c.ipc(1), "bajo_consumo_ghz": c.ghz(1),
                "bajo_consumo_porcentaje": c.hay_tipos.then(|| pct(c.d.por_tipo[1], c.d.por_tipo[0] + c.d.por_tipo[1])),
                "espera_nucleo_s": c.d.sin_nucleo as f64 / 1e9, "memoria_mb": c.memoria as f64 / 1e6,
                "paginas_nuevas": c.d.fallos, "paginas_de_disco": c.d.fallos_disco, "cambios_de_hilo": c.d.cambios + c.d.expulsiones,
                "leido_mb": c.d.leido as f64 / 1e6, "escrito_mb": c.d.escrito as f64 / 1e6,
                "vatios": (c.d.energia > 0).then(|| c.d.energia as f64 / c.dt)}),
            "memoria_dinamica": mem_din_j,
            "equipo": self.equipo.as_ref().map(Equipo::json),
            "pistas": self.pistas(),
        }
    }
}
