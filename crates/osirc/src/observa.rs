//! `osirc observe`, `look`, `compare`, `gpu`, `machine` y `mcp` (spec/observe.md): ver por dónde va un
//! programa mientras se ejecuta, en qué se le va el tiempo y en qué equipo, y medir otras versiones.
//!
//! Nada de esto toca lo que se compila: el observador entra desde fuera, al arrancar el programa.
mod analisis;
mod comparar;
mod contadores;
mod charla;
mod cuentas;
mod duelo;
mod equipo;
mod fases;
mod freno;
mod gpu;
pub(crate) mod json;
mod mcp;
mod peticiones;
mod red;
mod registro;
mod remoto;
mod servidor;
mod sesion;
mod simbolos;
mod trazas;
mod vista;

use charla::Carga;
use comparar::Pedido;
use duelo::Duelo;
use equipo::Equipo;
use peticiones::Peticiones;
use servidor::Lado;
use sesion::{Orden, Sesion};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Error, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use vista::{Binarios, Opciones, Vista};

pub use sesion::espera;

pub struct Peticion<'a> {
    pub cmd: &'a str,
    pub entrada: Option<&'a str>,
    pub flags: &'a BTreeMap<&'a str, &'a str>,
    /// Lo que va tras `--`.
    pub args: Vec<String>,
    pub salida: Option<&'a str>,
}

/// Lo que tarda en mirarse la ocupación de los núcleos.
const OCUPACION: Duration = Duration::from_millis(150);

fn absoluta(p: impl AsRef<Path>) -> Result<PathBuf> {
    fs::canonicalize(&p).map_err(|e| Error::other(format!("{}: {e}", p.as_ref().display())))
}

/// Compila un `.osir` con sus líneas, o con los avisos de `--observe`. Si ya se hizo con el mismo texto y las mismas opciones, vale.
fn compilado(fuente: &Path, opciones: &[String]) -> Result<PathBuf> {
    let osirc = std::env::current_exe()?;
    let dir = guardado(fuente, &format!("{opciones:?}"), opciones.iter().find_map(|o| o.strip_prefix("--recipes=")))?;
    let exe = dir.join(fuente.file_stem().unwrap_or_default());
    if !dir.join("hecho").exists() {
        fs::create_dir_all(&dir)?;
        // Una copia con avisos no lleva líneas: los dos cambian el código.
        let lineas = (!opciones.iter().any(|o| o == "--observe")).then_some("--lines");
        let o = Command::new(osirc).arg("build-exe").args(lineas).args(opciones).arg(fuente).arg("-o").arg(&exe).output()?;
        if !o.status.success() {
            let _ = fs::remove_dir_all(&dir);
            let dice = String::from_utf8_lossy(&o.stderr);
            // Lo que se pidió contar no está: el programa sí compila.
            if let Some(cuenta) = dice.lines().find(|l| l.starts_with("--count: ")) {
                return Err(Error::other(cuenta.to_string()));
            }
            return Err(Error::other(format!("no se puede compilar {}:\n{}", fuente.display(), dice.trim())));
        }
    }
    fs::write(dir.join("hecho"), "")?;
    Ok(exe)
}

/// Dónde se guarda lo que sale de un `.osir`: otra carpeta si cambia él, lo que usa, las opciones o osirc.
fn guardado(fuente: &Path, opciones: &str, recetas: Option<&str>) -> Result<PathBuf> {
    let mut h = Sha256::new();
    for f in std::iter::once(fuente.to_path_buf()).chain(crate::lineas::ficheros(recetas).into_iter().map(Into::into)) {
        h.update(fs::read(&f).map_err(|e| Error::other(format!("{}: {e}", f.display())))?);
        h.update(f.as_os_str().as_encoded_bytes());
    }
    let m = fs::metadata(std::env::current_exe()?)?;
    h.update(format!("{opciones}{}{:?}", m.len(), m.modified()?));
    Ok(sesion::raiz()?.join("compilados").join(&format!("{:x}", h.finalize())[..16]))
}

/// Lo que escribe `osirc` con esos argumentos y el fichero. Si ya se hizo, lo guardado; si no se puede, nada.
fn del_compilador(fuente: &Path, args: &[&str], nombre: &str) -> String {
    let hace = || -> Result<String> {
        let en = guardado(fuente, &args.join(" "), None)?;
        let f = en.join(nombre);
        if let Ok(s) = fs::read_to_string(&f) {
            return Ok(s);
        }
        let o = Command::new(std::env::current_exe()?).args(args).arg(fuente).output()?;
        let s = String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).into_owned();
        fs::create_dir_all(&en)?;
        fs::write(&f, &s)?;
        fs::write(en.join("hecho"), "")?;
        Ok(s)
    };
    hace().unwrap_or_default()
}

/// Un programa que se busca como en la consola: si no lleva barras, en `PATH`.
fn busca(programa: &str) -> Result<PathBuf> {
    if !programa.contains('/') && !Path::new(programa).exists() {
        let en = std::env::var_os("PATH").unwrap_or_default();
        if let Some(p) = std::env::split_paths(&en).map(|d| d.join(programa)).find(|p| p.is_file()) {
            return Ok(p);
        }
    }
    // Sin resolver enlaces: hay programas que miran con qué nombre los llaman.
    if !Path::new(programa).is_file() {
        return Err(Error::other(format!("no existe el programa {programa}")));
    }
    std::path::absolute(programa)
}

/// El Python que se usaría en la consola, menos el de macOS, en el que el sistema no deja entrar.
fn python() -> Result<PathBuf> {
    let en = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&en)
        .filter(|d| !cfg!(target_os = "macos") || d != Path::new("/usr/bin"))
        .map(|d| d.join("python3"))
        .find(|p| p.is_file())
        .ok_or_else(|| Error::other("no hay python3 en PATH: observa el que uses y pásale el guion, observe RUTA/python3 -- guion.py"))
}

/// La orden para `programa`, compilándolo si es un `.osir`. Un `.py` se le da a Python.
fn orden(programa: &str, mut args: Vec<String>, opciones: Vec<String>) -> Result<Orden> {
    let carpeta = std::env::current_dir()?;
    if programa.ends_with(".py") && !opciones.iter().any(|o| o.starts_with("--count=")) {
        args.insert(0, busca(programa)?.display().to_string());
        return Ok(Orden { programa: python()?, args, carpeta, ..Default::default() });
    }
    if !programa.ends_with(".osir") {
        if opciones.iter().any(|o| o.starts_with("--count=")) {
            return Err(Error::other("para contar hay que compilar: hace falta el .osir, o un ejecutable hecho con build-exe --count"));
        }
        return Ok(Orden { programa: busca(programa)?, args, carpeta, ..Default::default() });
    }
    let fuente = absoluta(programa)?;
    Ok(Orden { programa: compilado(&fuente, &opciones)?, args, carpeta, fuente: Some(fuente), opciones, ..Default::default() })
}

/// Lo que cambia la compilación, tal como lo recibe `build-exe`.
fn de_compilar(flags: &BTreeMap<&str, &str>) -> Vec<String> {
    ["--recipes", "--threads", "--target", "--units", "--cpu-profile", "--count"].iter().filter_map(|f| flags.get(f).map(|v| format!("{f}={v}"))).collect()
}

/// Ejecuta entera la orden con el observador y dice lo que ha visto.
fn observada(o: &Orden, opciones: &Opciones, b: &mut Binarios) -> Result<Vista> {
    let s = Sesion::detras(o)?;
    while s.fin().is_none() && s.viva() {
        crate::optimizar::medir::go_on().inspect_err(|_| {
            let _ = s.parar();
            s.borrar();
        })?;
        std::thread::sleep(Duration::from_millis(5));
    }
    let v = s.mirar(b, opciones, None);
    s.borrar();
    v
}

/// Lo ejecuta varias veces. Lo que escribe no va a la consola: saldría repetido.
fn repetida(o: &Orden, opciones: &Opciones, b: &mut Binarios, cada: Option<Duration>, acaba: impl Fn(&Vista) -> Result<()>) -> Result<i32> {
    crate::optimizar::medir::stop_on_signals();
    let s = Sesion::detras(o)?;
    let equipo = std::thread::spawn(|| Equipo::mirar(None, OCUPACION));
    let mut visto = Instant::now();
    while s.viva() {
        crate::optimizar::medir::go_on().inspect_err(|_| {
            let _ = s.parar();
        })?;
        std::thread::sleep(Duration::from_millis(5));
        if cada.is_some_and(|c| visto.elapsed() >= c) {
            if let Ok(v) = s.mirar(b, opciones, None) {
                eprintln!("{}", v.texto());
            }
            visto = Instant::now();
        }
    }
    let mut v = s.mirar(b, opciones, None)?;
    v.equipo = equipo.join().ok();
    acaba(&v)?;
    Ok(s.fin().map_or(1, |f| f.codigo.unwrap_or_else(|| 128 + f.senal.unwrap_or(0))))
}

/// Mira una sesión, con el equipo si sigue en marcha.
fn mirada(s: &Sesion, b: &mut Binarios, o: &Opciones, pid: Option<u32>) -> Result<Vista> {
    let equipo = s.viva().then(|| Equipo::mirar(s.pid(), OCUPACION));
    let mut v = s.mirar(b, o, pid)?;
    v.equipo = equipo;
    Ok(v)
}

/// Una comparación. `actual` es un programa, una biblioteca, un `.osir` o el nombre de una sesión.
fn pedido(actual: &str, args: Vec<String>, opciones: Vec<String>) -> Result<Pedido> {
    if !Path::new(actual).exists() {
        let s = Sesion::abrir(actual).map_err(|e| Error::other(format!("{actual} no es un fichero ni una sesión: {e}")))?;
        let o = s.orden()?;
        // Contar no es parte del programa: lo que se mide es el de siempre.
        let opciones = if opciones.is_empty() { o.opciones.iter().filter(|o| !o.starts_with("--count=")).cloned().collect() } else { opciones };
        let args = if args.is_empty() { o.args.clone() } else { args };
        return Ok(Pedido { actual: o.fuente.clone().unwrap_or_else(|| o.programa.clone()), args, opciones, orden: o, ..Default::default() });
    }
    let orden = Orden { carpeta: std::env::current_dir()?, ..Default::default() };
    Ok(Pedido { actual: absoluta(actual)?, args, opciones, orden, ..Default::default() })
}

/// Un servidor: la dirección de uno en marcha, o el programa que lo arranca.
fn lado(que: &str, args: Vec<String>, entorno: Vec<(String, String)>, carpeta: Option<PathBuf>) -> Result<Lado> {
    if que.contains("://") {
        return red::Url::leer(que).map(Lado::Marcha);
    }
    let mut o = orden(que, args, vec![])?;
    o.entorno = entorno;
    if let Some(c) = carpeta {
        o.carpeta = c;
    }
    Ok(Lado::Orden(Box::new(o)))
}

/// Lo que cambia en la alternativa: el programa o la dirección, sus argumentos enteros y las variables
/// que se añaden.
struct Cambio<'a> {
    con: Option<&'a str>,
    args: Option<Vec<String>>,
    entorno: Vec<(String, String)>,
}

/// Dos servidores con la misma carga.
fn duelo(actual: &str, args: Vec<String>, entorno: Vec<(String, String)>, carpeta: Option<PathBuf>, otra: Cambio, carga: Carga) -> Result<Duelo> {
    let con = otra.con;
    if con.is_none() && otra.args.is_none() && otra.entorno.is_empty() {
        return Err(Error::other("falta qué cambia en la alternativa: otro programa o dirección, otros argumentos u otras variables de entorno"));
    }
    if con.is_none() && actual.contains("://") {
        return Err(Error::other("la actual ya está en marcha: la alternativa tiene que ser otra dirección o un programa"));
    }
    let mut suyo = entorno.clone();
    suyo.extend(otra.entorno);
    let otro = lado(con.unwrap_or(actual), otra.args.unwrap_or_else(|| args.clone()), suyo, carpeta.clone())?;
    Ok(Duelo { lados: [lado(actual, args, entorno, carpeta)?, otro], carga, rondas: 10, tope: Duration::from_secs(120), uno_cada_vez: None, espera_gpu: Duration::ZERO })
}

/// Qué hace la GPU con un programa, o con un servidor si se dice dónde va el puerto.
fn mira_gpu(programa: &str, args: Vec<String>, entorno: Vec<(String, String)>, carpeta: Option<PathBuf>, fuente: Option<PathBuf>, carga: Carga) -> Result<gpu::Pedido> {
    let servidor = programa.contains("://") || args.iter().chain(entorno.iter().map(|e| &e.1)).any(|a| a.contains(servidor::PUERTO));
    let suya = if programa.ends_with(".osir") { Some(absoluta(programa)?) } else { None };
    let exe = match &suya {
        Some(f) => compilado(f, &["--target=auto".into(), "--advice=off".into()])?.display().to_string(),
        None => programa.to_string(),
    };
    let que = lado(&exe, args, entorno, carpeta)?;
    let fuente = fuente.or(suya).or_else(|| {
        // Quien junta varios ficheros en un programa deja al lado lo que ha compilado. Si es más nuevo que él, ya es otro.
        let Lado::Orden(o) = &que else { return None };
        let f = PathBuf::from(format!("{}.osir", o.programa.display()));
        let hora = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
        (hora(&f)? <= hora(&o.programa)?).then_some(f)
    });
    Ok(gpu::Pedido { que, carga: servidor.then_some(carga), fuente, tope: Duration::from_secs(60) })
}

/// `--texts` y `--request` completan la carga.
fn carga_de(f: &BTreeMap<&str, &str>) -> Result<Carga> {
    let mut carga = Carga::leer(f.get("--load").unwrap_or(&"chat").trim_start_matches("chat")).ok_or_else(|| Error::other("--load es chat, o algo como users=4,turns=3,system=100,document=400,new=50,answer=48"))?;
    carga.textos = f.get("--texts").map_or(Ok(vec![]), |t| t.split(',').map(absoluta).collect())?;
    carga.extra = f.get("--request").map(|r| json::J::leer(r).map_err(|e| Error::other(format!("--request no es JSON: {e}")))).transpose()?.map_or(vec![], |j| servidor::extra(Some(&j)));
    carga.peticiones = match (f.get("--path"), f.get("--bodies")) {
        (Some(r), Some(c)) => Some(Peticiones::new(r, Peticiones::de_fichero(&absoluta(c)?)?)?),
        (None, None) => None,
        _ => return Err(Error::other("--path y --bodies van juntos: a qué ruta y qué peticiones")),
    };
    Ok(carga)
}

pub fn ejecutar(p: Peticion) -> i32 {
    match hacer(p) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn hacer(p: Peticion) -> Result<i32> {
    let f = p.flags;
    let en_json = f.contains_key("--format");
    let numero = |k: &str| f.get(k).map(|v| v.replace(',', ".").parse::<f64>().ok().filter(|n| *n > 0.0 && n.is_finite()).ok_or_else(|| Error::other(format!("{k} tiene que ser un número positivo")))).transpose();
    let opciones = Opciones { ultimos: numero("--last")?, lineas: numero("--top")?.map_or(0, |n| n as usize), maquina: f.get("--asm").map(|s| s.to_string()), fases: f.get("--phases").map(|s| s.to_string()) };
    let escribe = |v: &Vista| if en_json { v.json().to_string() + "\n" } else { v.texto() };
    let mut b = Binarios::default();
    match p.cmd {
        "machine" => {
            let e = Equipo::mirar(None, OCUPACION);
            if en_json {
                println!("{}", e.json());
            } else {
                print!("{}", e.texto());
                e.avisos().iter().for_each(|a| println!("  - {a}"));
            }
        }
        "mcp" => mcp::servir()?,
        "gpu" => {
            let mut g = mira_gpu(p.entrada.expect("hay programa"), p.args, vec![], None, f.get("--source").map(absoluta).transpose()?, carga_de(f)?)?;
            g.tope = numero("--max-seconds")?.map_or(g.tope, Duration::from_secs_f64);
            let i = gpu::mirada(&g)?;
            if en_json { println!("{}", i.json()) } else { print!("{}", i.texto()) }
        }
        "observe" => {
            let mut o = orden(p.entrada.expect("hay programa"), p.args, de_compilar(f))?;
            o.entrada = f.get("--stdin").map(absoluta).transpose()?;
            o.periodo_us = numero("--period-us")?.map(|n| n.max(100.0) as u32);
            o.salida = f.get("--stdout").map(std::path::absolute).transpose()?;
            o.veces = numero("--repeat")?.map_or(1, |n| n as u32);
            o.memoria = f.contains_key("--memory");
            if f.contains_key("--background") {
                println!("{}", Sesion::detras(&o)?.id);
                return Ok(0);
            }
            let cada = numero("--every")?.map(Duration::from_secs_f64);
            if o.veces > 1 {
                return repetida(&o, &opciones, &mut b, cada, |v| match p.salida {
                    Some(r) => fs::write(r, escribe(v)).map_err(|e| Error::other(format!("{r}: {e}"))),
                    None => {
                        eprint!("\n{}", escribe(v));
                        Ok(())
                    }
                });
            }
            let (mut visto, mut equipo) = (Instant::now(), None);
            let (s, fin) = Sesion::delante(&o, |s| {
                // El equipo se mira mientras el programa corre: después ya sería otro.
                equipo.get_or_insert_with(|| {
                    let pid = s.pid();
                    std::thread::spawn(move || Equipo::mirar(pid, OCUPACION))
                });
                if cada.is_some_and(|c| visto.elapsed() >= c) {
                    if let Ok(v) = s.mirar(&mut b, &opciones, None) {
                        eprintln!("{}", escribe(&v));
                    }
                    visto = Instant::now();
                }
            })?;
            let mut v = s.mirar(&mut b, &opciones, None)?;
            v.equipo = equipo.and_then(|e| e.join().ok());
            match p.salida {
                Some(r) => fs::write(r, escribe(&v)).map_err(|e| Error::other(format!("{r}: {e}")))?,
                None => eprint!("\n{}", escribe(&v)),
            }
            return Ok(fin.codigo.unwrap_or_else(|| 128 + fin.senal.unwrap_or(0)));
        }
        "look" => {
            let cual = p.entrada.expect("hay sesión");
            if cual == "all" {
                let v = json::J::Lista(Sesion::todas().iter().map(Sesion::resumen).collect());
                if en_json {
                    println!("{v}");
                } else if let json::J::Lista(v) = v {
                    v.iter().for_each(|s| println!("{:<32} {:<16} {:<24} {:>9}  {}", s.txt("sesion").unwrap_or(""), s.txt("de").unwrap_or(""), s.txt("estado").unwrap_or(""), s.txt("tamano").unwrap_or(""), s.txt("orden").unwrap_or("")));
                }
                return Ok(0);
            }
            let s = Sesion::abrir(cual)?;
            if let Some(n) = numero("--wait")? {
                let fin = Instant::now() + Duration::from_secs_f64(n);
                while s.viva() && Instant::now() < fin {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            if f.contains_key("--stop") {
                s.parar()?;
            }
            let v = mirada(&s, &mut b, &opciones, numero("--pid")?.map(|n| n as u32))?;
            if let Some(ref_id) = f.get("--diff") {
                let s_ref = Sesion::abrir(ref_id)?;
                let v_ref = mirada(&s_ref, &mut b, &opciones, None)?;
                let (t, j) = analisis::diff_sesiones(&s_ref.id, &v_ref, &s.id, &v, opciones.lineas);
                if en_json { println!("{j}") } else { print!("{t}") }
                return Ok(0);
            }
            if let Some(cnt_id) = f.get("--counts-from") {
                let s_cnt = Sesion::abrir(cnt_id)?;
                let v_cnt = mirada(&s_cnt, &mut b, &Opciones::default(), None)?;
                let (t, j) = analisis::coste_por_pasada((&s.orden()?, &v), (&s_cnt.orden()?, &v_cnt))?;
                if en_json {
                    println!("{}", json::obj! {"vista": v.json(), "coste_por_pasada": j});
                } else {
                    print!("{}{t}", v.texto());
                }
                return Ok(0);
            }
            print!("{}", escribe(&v));
        }
        "compare" if f.contains_key("--load") => {
            let variables = f.get("--with-env").map_or(Ok(vec![]), |v| v.split(',').map(|p| p.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).ok_or_else(|| Error::other("--with-env es NOMBRE=VALOR,..."))).collect::<Result<Vec<_>>>())?;
            let suyos = f.get("--with-args").map(|a| a.split_whitespace().map(str::to_string).collect());
            let mut d = duelo(p.entrada.expect("hay servidor"), p.args, vec![], None, Cambio { con: f.get("--with").copied(), args: suyos, entorno: variables }, carga_de(f)?)?;
            d.rondas = numero("--rounds")?.map_or(d.rondas, |n| n as usize).max(1);
            d.tope = numero("--max-seconds")?.map_or(d.tope, Duration::from_secs_f64);
            d.uno_cada_vez = f.contains_key("--one-at-a-time").then_some(true);
            let i = duelo::enfrentar(&d)?;
            if en_json { println!("{}", i.json()) } else { print!("{}", i.texto()) }
            return Ok(i32::from(!i.vale));
        }
        "compare" => {
            let mut c = pedido(p.entrada.expect("hay programa"), p.args, de_compilar(f))?;
            c.con = f.get("--with").map(absoluta).transpose()?;
            c.funcion = f.get("--function").map(|s| s.to_string());
            c.salidas = f.get("--outputs").map_or(vec![], |s| s.split(',').map(str::to_string).collect());
            if let Some(e) = f.get("--stdin") {
                c.orden.entrada = Some(absoluta(e)?);
            }
            c.rondas = numero("--rounds")?.map_or(15, |n| n as usize).max(1);
            c.tope = Duration::from_secs_f64(numero("--max-seconds")?.unwrap_or(30.0));
            let i = comparar::comparar(&c)?;
            if en_json { println!("{}", i.json()) } else { print!("{}", i.texto()) }
            return Ok(i32::from(!i.vale));
        }
        otro => unreachable!("{otro}"),
    }
    Ok(0)
}
