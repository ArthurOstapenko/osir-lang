//! `osirc compare`: cuánto tardaría otra versión del programa, o de una de sus funciones, frente a
//! la actual, con la misma entrada. Las dos se ejecutan por turnos junto a una copia de la actual,
//! que dice cuánto cambian los tiempos sin cambiar nada.
use super::json::{J, obj};
use super::sesion::Orden;
use super::vista::{Binarios, Opciones};
use crate::optimizar::medir::{Grupo, Guardia, drain, go_on, median, p95, reap, stop_on_signals, wait_exit};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::{self, File};
use std::io::{Error, Result};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Pedido {
    pub actual: PathBuf,
    /// Sin nada, solo dice cómo hay que declarar `funcion`.
    pub con: Option<PathBuf>,
    pub funcion: Option<String>,
    /// Con `{}` en algún sitio, la orden que carga la biblioteca que se compara.
    pub args: Vec<String>,
    pub orden: Orden,
    /// Lo que se le pasa a osirc al compilar: `--recipes=…`, `--threads=…`.
    pub opciones: Vec<String>,
    /// Ficheros que escribe, además de la salida.
    pub salidas: Vec<String>,
    pub rondas: usize,
    pub tope: Duration,
}

/// Con menos no hay forma de decir nada con un 95 % de confianza.
pub const MINIMO: usize = 6;

fn es_osir(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "osir")
}

/// Las funciones de un texto en OSIR: nombre y dónde empiezan y acaban, de línea a línea.
fn funciones(texto: &str) -> Vec<(&str, std::ops::Range<usize>)> {
    let mut v = vec![];
    let (mut a, mut abierta, mut hondo): (usize, Option<(&str, usize)>, i32) = (0, None, 0);
    for l in texto.split_inclusive('\n') {
        let codigo = l.split(';').next().unwrap_or("");
        if abierta.is_none()
            && let Some(r) = l.strip_prefix("fn ")
        {
            abierta = Some((r[..r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len())].trim(), a));
            hondo = 0;
        }
        a += l.len();
        if let Some((nombre, de)) = abierta {
            hondo += codigo.matches('{').count() as i32 - codigo.matches('}').count() as i32;
            if hondo == 0 && codigo.contains('}') {
                v.push((nombre, de..a));
                abierta = None;
            }
        }
    }
    v
}

/// Cambia una función del programa por la de otro texto, con las que esta use y el programa no
/// tenga.
fn cambia(textos: &mut [String], otra: &str, funcion: &str) -> Result<()> {
    let nuevas = funciones(otra);
    if !nuevas.iter().any(|f| f.0 == funcion) {
        return Err(Error::other(format!("la alternativa no define «fn {funcion}»")));
    }
    let hay: Vec<String> = textos.iter().flat_map(|t| funciones(t)).map(|f| f.0.to_string()).collect();
    let Some((texto, donde)) = textos.iter_mut().find_map(|t| {
        let r = funciones(t).into_iter().find(|f| f.0 == funcion)?.1;
        Some((t, r))
    }) else {
        return Err(Error::other(format!("el programa no tiene ninguna función «{funcion}»; tiene {}", hay.join(", "))));
    };
    let pone: String = nuevas.into_iter().filter(|(n, _)| *n == funcion || !hay.iter().any(|h| h == n)).map(|(_, r)| otra[r].to_string() + "\n").collect();
    texto.replace_range(donde, &(pone.trim_end_matches('\n').to_string() + "\n"));
    Ok(())
}

fn osirc(args: &[String]) -> Result<String> {
    let o = Command::new(std::env::current_exe()?).args(args).stdin(Stdio::null()).output()?;
    if !o.status.success() {
        return Err(Error::other(format!("osirc {}:\n{}{}", args.join(" "), String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))));
    }
    Ok(String::from_utf8_lossy(&o.stdout).into_owned())
}

impl Pedido {
    fn biblioteca(&self) -> bool {
        self.args.iter().any(|a| a.contains("{}"))
    }

    /// Deja listo un binario. `extra` son opciones solo suyas.
    fn compila(&self, fuente: &Path, opciones: &[String], extra: &[String], sale: PathBuf) -> Result<PathBuf> {
        if !es_osir(fuente) {
            return fs::canonicalize(fuente).map_err(|e| Error::other(format!("{}: {e}", fuente.display())));
        }
        let mut a = vec![if self.biblioteca() { "build-lib" } else { "build-exe" }.to_string(), "--lines".into()];
        a.extend(opciones.iter().cloned());
        a.extend(extra.iter().cloned());
        a.extend([fuente.display().to_string(), "-o".into(), sale.display().to_string()]);
        osirc(&a)?;
        Ok(sale)
    }

    /// La alternativa, compilada.
    fn otra(&self, tmp: &Path) -> Result<PathBuf> {
        let con = self.con.as_deref().expect("hay alternativa");
        let sale = tmp.join(if self.biblioteca() { format!("alternativa.{}", std::env::consts::DLL_EXTENSION) } else { "alternativa".into() });
        let Some(f) = &self.funcion else { return self.compila(con, &self.opciones, &[], sale) };
        if !es_osir(&self.actual) {
            return Err(Error::other("para cambiar una sola función hace falta el programa en .osir: un ejecutable ya enlazado no se puede volver a unir. Da su fuente, o compara dos ejecutables sin --function"));
        }
        if !es_osir(con) {
            return self.compila(&self.actual, &self.opciones, &[format!("--replace={f}:{}", con.display())], sale);
        }
        // En OSIR se cambia el texto: el compilador la optimiza junto con el resto.
        let recetas = self.opciones.iter().find_map(|o| o.strip_prefix("--recipes="));
        let ficheros: Vec<PathBuf> = std::iter::once(self.actual.clone()).chain(crate::lineas::ficheros(recetas).into_iter().map(Into::into)).collect();
        let lee = |p: &Path| fs::read_to_string(p).map_err(|e| Error::other(format!("{}: {e}", p.display())));
        let mut textos = ficheros.iter().map(|p| lee(p)).collect::<Result<Vec<_>>>()?;
        cambia(&mut textos, &lee(con)?, f)?;
        let mut rutas = vec![];
        for (i, t) in textos.iter().enumerate() {
            let p = tmp.join(format!("fuente{i}.osir"));
            fs::write(&p, t)?;
            rutas.push(p);
        }
        let mut opciones: Vec<String> = self.opciones.iter().filter(|o| !o.starts_with("--recipes=")).cloned().collect();
        if rutas.len() > 1 {
            opciones.push(format!("--recipes={}", rutas[1..].iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(",")));
        }
        self.compila(&rutas[0], &opciones, &[], sale)
    }

    /// La orden que ejecuta `binario`.
    fn con_binario(&self, binario: &Path) -> Orden {
        let mut o = self.orden.clone();
        if self.biblioteca() {
            let mut p = self.args.iter().map(|a| a.replace("{}", &binario.display().to_string()));
            o.programa = p.next().unwrap_or_default().into();
            o.args = p.collect();
        } else {
            o.programa = binario.to_path_buf();
            o.args = self.args.clone();
        }
        o
    }

    /// Cómo hay que declarar la función para dar otra en C o en ensamblador.
    fn declaracion(&self) -> Result<String> {
        let f = self.funcion.as_deref().ok_or_else(|| Error::other("falta --with=OTRA: el programa o la función con que comparar"))?;
        if !es_osir(&self.actual) {
            return Err(Error::other("para ver cómo se declara una función hace falta el programa en .osir"));
        }
        let con = |orden: &[&str]| {
            let mut a: Vec<String> = orden.iter().map(|s| s.to_string()).collect();
            a.extend(self.opciones.iter().cloned());
            a.push(self.actual.display().to_string());
            osirc(&a)
        };
        let ll = con(&["emit-llvm"])?;
        let marca = format!("@{f}(");
        let llvm = ll.lines().find(|l| l.starts_with("define ") && l.contains(&marca)).ok_or_else(|| Error::other(format!("el programa no tiene ninguna función «{f}»")))?;
        let mut a = vec!["emit-bindings".to_string(), "--lang=c".into()];
        a.extend(self.opciones.iter().filter(|o| o.starts_with("--recipes=")).cloned());
        a.push(self.actual.display().to_string());
        let marca = format!("{f}(");
        let c = osirc(&a).ok().and_then(|h| h.lines().find(|l| l.contains(&marca) && l.trim_end().ends_with(';')).map(str::to_string));
        let mut s = format!("La alternativa tiene que definir la misma función:\n  LLVM  {}\n", llvm.trim_end_matches(['{', ' ']));
        if let Some(c) = c {
            let _ = writeln!(s, "  C     {}", c.trim());
        }
        s.push_str("Tiene que cumplir lo que dice el LLVM: no escribir en lo que es readonly, no leer lo que es writeonly.\nDala con --with=FICHERO (.osir, .c, .ll, .s u .o).\n");
        Ok(s)
    }
}

/// Lo que deja una ejecución.
#[derive(Clone, Copy, Default, Debug)]
struct Toma {
    ms: f64,
    cpu: f64,
    memoria: u64,
    ciclos: u64,
    instrucciones: u64,
}

/// Ciclos e instrucciones de un proceso que ha acabado y no se ha recogido.
#[cfg(target_os = "macos")]
fn contadores(pid: i32) -> (u64, u64) {
    // SAFETY: `u` es del tipo que corresponde a la versión que se pide.
    unsafe {
        let mut u: libc::rusage_info_v4 = std::mem::zeroed();
        if libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, (&raw mut u).cast()) != 0 {
            return (0, 0);
        }
        (u.ri_cycles, u.ri_instructions)
    }
}

#[cfg(not(target_os = "macos"))]
fn contadores(_: i32) -> (u64, u64) {
    (0, 0)
}

struct Hecha {
    toma: Toma,
    /// Cómo acabó, y la huella de lo que escribió si se pidió.
    codigo: i32,
    huella: String,
}

/// Los ficheros de `--outputs` que ya había, apartados mientras se compara. Al acabar todo queda
/// como estaba.
struct Apartadas(Vec<(PathBuf, Option<PathBuf>)>);

fn es_fichero(p: &Path) -> bool {
    fs::symlink_metadata(p).is_ok_and(|m| m.is_file())
}

impl Apartadas {
    fn new(carpeta: &Path, salidas: &[String]) -> Result<Self> {
        let mut a = Self(vec![]);
        for s in salidas {
            let ruta = carpeta.join(s);
            let hay = fs::symlink_metadata(&ruta).is_ok();
            if hay && !es_fichero(&ruta) {
                return Err(Error::other(format!("{s} no es un fichero normal: --outputs no lo puede comparar")));
            }
            let mut copia = ruta.clone().into_os_string();
            copia.push(format!(".osirc-{}", std::process::id()));
            if hay {
                fs::rename(&ruta, &copia).map_err(|e| Error::other(format!("no se puede apartar {s}: {e}")))?;
            }
            a.0.push((ruta, hay.then(|| copia.into())));
        }
        Ok(a)
    }

    /// Antes de cada ejecución: hay programas que no escriben encima de lo que ya existe.
    fn quita(&self) {
        for (ruta, _) in self.0.iter().filter(|x| es_fichero(&x.0)) {
            let _ = fs::remove_file(ruta);
        }
    }
}

impl Drop for Apartadas {
    fn drop(&mut self) {
        self.quita();
        for (ruta, copia) in &self.0 {
            if let Some(c) = copia {
                let _ = fs::rename(c, ruta);
            }
        }
    }
}

fn ejecuta(o: &Orden, salidas: &Apartadas, limite: Duration, mira: bool) -> Result<Hecha> {
    go_on()?;
    salidas.quita();
    let mut c = o.limpia()?;
    c.stdout(if mira { Stdio::piped() } else { Stdio::null() }).stderr(Stdio::null()).process_group(0);
    let inicio = Instant::now();
    let mut hijo = c.spawn().map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", o.programa.display())))?;
    let pid = hijo.id() as i32;
    let (grupo, guardia) = (Grupo::new(hijo.id()), Guardia::new(-pid, limite));
    let mut h = Sha256::new();
    let leido = hijo.stdout.take().map_or(Ok(vec![]), |s| drain(s, &mut h, false));
    wait_exit(pid);
    let ms = inicio.elapsed().as_secs_f64() * 1e3;
    let (ciclos, instrucciones) = contadores(pid);
    let muerto = guardia.finish();
    drop(grupo);
    let uso = reap(pid);
    go_on()?;
    if muerto {
        return Err(Error::other(format!("no acaba en {:.0} s", limite.as_secs_f64())));
    }
    leido?;
    if mira {
        for (ruta, _) in &salidas.0 {
            h.update(ruta.as_os_str().as_encoded_bytes());
            File::open(ruta).and_then(|f| drain(f, &mut h, false)).map_err(|e| Error::other(format!("no ha escrito {}: {e}", ruta.display())))?;
        }
    }
    // En Linux un proceso hereda como memoria máxima la de quien lo lanza: por debajo no se sabe.
    let memoria = if cfg!(target_os = "linux") && uso.memoria <= 64 << 20 { 0 } else { uso.memoria };
    let toma = Toma { ms, cpu: uso.cpu_ms, memoria, ciclos, instrucciones };
    Ok(Hecha { toma, codigo: uso.estado, huella: format!("{:x}", h.finalize()) })
}

fn como_acaba(estado: i32) -> String {
    if libc::WIFSIGNALED(estado) { format!("acaba por {}", super::vista::senal(libc::WTERMSIG(estado))) } else { format!("sale con el código {}", libc::WEXITSTATUS(estado)) }
}

/// Entre qué valores está la mediana con un 95 % de confianza, sin suponer cómo se reparten.
pub fn intervalo(v: &[f64]) -> Option<(f64, f64)> {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let (mut p, mut acumulado, mut k) = (0.5f64.powi(n as i32), 0.0, 0);
    loop {
        acumulado += p;
        if 2.0 * acumulado > 0.05 {
            break;
        }
        p *= (n - k) as f64 / (k + 1) as f64;
        k += 1;
    }
    (k > 0).then(|| (v[k - 1], v[n - k]))
}

/// En qué orden van las tres en cada ronda.
const TURNOS: [[usize; 3]; 6] = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2]];

pub struct Informe {
    texto: String,
    json: J,
    /// Da lo mismo que la actual.
    pub vale: bool,
}

impl Informe {
    pub fn new(texto: String, json: J, vale: bool) -> Self {
        Self { texto, json, vale }
    }
    pub fn texto(&self) -> &str {
        &self.texto
    }
    pub fn json(&self) -> &J {
        &self.json
    }
}

pub fn n(x: f64, cifras: usize) -> String {
    format!("{x:.cifras$}").replace('.', ",")
}

pub fn ms(x: f64) -> String {
    if x >= 1000.0 { format!("{} s", n(x / 1e3, 3)) } else if x >= 10.0 { format!("{} ms", n(x, 1)) } else { format!("{} ms", n(x, 2)) }
}

pub fn comparar(p: &Pedido) -> Result<Informe> {
    if p.con.is_none() {
        let s = p.declaracion()?;
        return Ok(Informe { json: obj! {"declaracion": s.clone()}, texto: s, vale: true });
    }
    stop_on_signals();
    let tmp = tempfile::tempdir()?;
    let nombre = if p.biblioteca() { format!("actual.{}", std::env::consts::DLL_EXTENSION) } else { "actual".into() };
    let t0 = Instant::now();
    let (actual, otra) = std::thread::scope(|s| {
        let otra = s.spawn(|| p.otra(tmp.path()));
        (p.compila(&p.actual, &p.opciones, &[], tmp.path().join(nombre)), otra.join().unwrap_or_else(|_| Err(Error::other("no se puede compilar la alternativa"))))
    });
    let compilar_ms = t0.elapsed().as_secs_f64() * 1e3;
    let ordenes = [p.con_binario(&actual?), p.con_binario(&otra?)];
    // Primero, qué escriben. La actual va dos veces: si no se repite a sí misma, no hay con qué comparar.
    let t_ver = Instant::now();
    let largo = Duration::from_secs(600).max(p.tope);
    let salidas = Apartadas::new(&ordenes[0].carpeta, &p.salidas)?;
    let mira = |o: &Orden, limite| ejecuta(o, &salidas, limite, true);
    let una = mira(&ordenes[0], largo).map_err(|e| Error::other(format!("la actual {e}")))?;
    let limite = Duration::from_millis((una.toma.ms * 20.0) as u64).clamp(Duration::from_secs(10), largo);
    let dos = mira(&ordenes[0], largo).map_err(|e| Error::other(format!("la actual {e}")))?;
    let suya = mira(&ordenes[1], limite).map_err(|e| Error::other(format!("la alternativa {e}")))?;
    let verificar_ms = t_ver.elapsed().as_secs_f64() * 1e3;
    let repite = una.huella == dos.huella;
    let igual = una.codigo == suya.codigo && (!repite || una.huella == suya.huella);
    let mut s = String::new();
    let que = p.funcion.as_ref().map_or("la alternativa".to_string(), |f| format!("cambiar {f}"));
    if una.codigo != suya.codigo {
        let _ = writeln!(s, "NO VALE: la actual {} y la alternativa {}.", como_acaba(una.codigo), como_acaba(suya.codigo));
    } else if !igual {
        let _ = writeln!(s, "NO VALE: la alternativa no escribe lo mismo que la actual.");
    }
    if una.codigo != suya.codigo && suya.codigo != 0 {
        // Lo que tarda en fallar no dice nada.
        return Ok(Informe { texto: s, json: obj! {"misma_salida": false, "actual": como_acaba(una.codigo), "alternativa": como_acaba(suya.codigo)}, vale: false });
    }

    let mut tomas: [Vec<Toma>; 3] = Default::default();
    let inicio = Instant::now();
    while tomas[0].len() < p.rondas && (inicio.elapsed() < p.tope || tomas[0].len() < 3) {
        for k in TURNOS[tomas[0].len().min(tomas[2].len()) % 6] {
            let h = ejecuta(&ordenes[k / 2], &salidas, limite, false)?;
            // Una ejecución que falla no es una medida.
            if h.codigo != una.codigo {
                return Err(Error::other(format!("{} no acaba siempre igual: antes {} y ahora {}", ["la actual", "la alternativa"][k / 2], como_acaba(una.codigo), como_acaba(h.codigo))));
            }
            tomas[k].push(h.toma);
        }
    }
    let rondas = tomas[0].len();
    let medir_ms = inicio.elapsed().as_secs_f64() * 1e3;
    let columna = |k: usize, f: fn(&Toma) -> f64| tomas[k].iter().map(f).collect::<Vec<_>>();
    // La actual y su copia son lo mismo: entre las dos dan una referencia más firme en cada ronda.
    let ratios = |f: fn(&Toma) -> f64| -> Option<Vec<f64>> {
        let (a, c, b) = (columna(0, f), columna(1, f), columna(2, f));
        a.iter().chain(&c).chain(&b).all(|x| *x > 0.0).then(|| (0..rondas).map(|i| b[i] / (a[i] * c[i]).sqrt()).collect())
    };
    let pared: fn(&Toma) -> f64 = |t| t.ms;
    let control: Vec<f64> = tomas[1].iter().zip(&tomas[0]).map(|(c, a)| c.ms / a.ms).collect();
    let ruido = median(&control.iter().map(|r| (r.ln()).abs()).collect::<Vec<_>>()).exp() - 1.0;
    let sesgo = (median(&control) - 1.0).abs();
    let r = ratios(pared).ok_or_else(|| Error::other("no se han podido medir los tiempos"))?;
    let (mitad, entre) = (median(&r), intervalo(&r).filter(|_| rondas >= MINIMO));
    let gana = entre.is_some_and(|(_, a)| a < 1.0) && 1.0 - mitad > sesgo;
    let pierde = entre.is_some_and(|(d, _)| d > 1.0) && mitad - 1.0 > sesgo;
    // Con el equipo cargado el reloj no basta, pero lo que gasta de procesador se ve igual.
    let ciclos: fn(&Toma) -> f64 = if tomas.iter().flatten().all(|t| t.ciclos > 0) { |t| t.ciclos as f64 } else { |t| t.cpu };
    let gasto = ratios(ciclos).filter(|_| rondas >= MINIMO);
    let gasto = gasto.and_then(|r| Some((median(&r), intervalo(&r)?)));
    let casual = (gana || pierde) && casualidad(mitad, ruido, gasto.map(|g| g.1));
    let (gana, pierde) = (gana && !casual, pierde && !casual);
    let veredicto = if !igual { "no_vale" } else if gana { "mas_rapida" } else if pierde { "mas_lenta" } else if rondas < MINIMO { "pocas_rondas" } else { "no_se_distinguen" };

    let ambas = [columna(0, pared), columna(1, pared)].concat();
    let (antes, ahora) = (median(&ambas), median(&columna(2, pared)));
    let cambio = 100.0 * (mitad - 1.0);
    let _ = writeln!(s, "{}", match veredicto {
        "mas_rapida" => format!("Con {que}, el programa tarda un {} % menos: {} → {} ({}× de velocidad).", n(-cambio, 1), ms(antes), ms(ahora), n(1.0 / mitad, 2)),
        "mas_lenta" => format!("Con {que}, el programa tarda un {} % más: {} → {}.", n(cambio, 1), ms(antes), ms(ahora)),
        "no_vale" => format!("Así, el programa pasa de {} a {}, pero no hace lo mismo.", ms(antes), ms(ahora)),
        "pocas_rondas" => format!("Solo ha dado tiempo a {rondas} rondas, y hacen falta {MINIMO} para concluir. De momento: {} → {}. Sube --max-seconds.", ms(antes), ms(ahora)),
        _ => format!("No se distinguen: {} → {} ({}{} %), dentro de lo que cambian los tiempos por sí solos.", ms(antes), ms(ahora), if cambio > 0.0 { "+" } else { "" }, n(cambio, 1)),
    });
    if let Some((m, (d, a))) = gasto.filter(|(m, (d, a))| veredicto == "no_se_distinguen" && (*a < 0.98 && *m < 0.98 || *d > 1.02 && *m > 1.02)) {
        let _ = writeln!(s, "En procesador sí se distinguen: la alternativa gasta un {} % {} (entre {} y {} veces). Con el equipo libre, el tiempo debería ir detrás; repítelo entonces.", n(100.0 * (m - 1.0).abs(), 1), if m < 1.0 { "menos" } else { "más" }, n(d, 2), n(a, 2));
    }
    if casual && igual {
        let _ = writeln!(s, "El reloj parece ver un cambio, pero las dos gastan el mismo procesador y la actual sola ya varía más que eso. Repítelo con el equipo libre.");
    }
    let _ = writeln!(s, "\n  {:<24}{:>12}{:>14}{:>12}", "", "actual", "alternativa", "cambio");
    let mut medidas = vec![];
    let mut fila = |nombre: &str, clave: &str, f: fn(&Toma) -> f64, escribe: fn(f64) -> String, resumen: fn(&[f64]) -> f64| {
        let (a, b) = ([columna(0, f), columna(1, f)].concat(), columna(2, f));
        let (x, y) = (resumen(&a), resumen(&b));
        if x <= 0.0 || y <= 0.0 {
            return;
        }
        let r = if clave == "p95_ms" { y / x } else { ratios(f).map_or(y / x, |r| median(&r)) };
        let _ = writeln!(s, "  {nombre:<24}{:>12}{:>14}{:>10} %", escribe(x), escribe(y), format!("{:+.1}", 100.0 * (r - 1.0)).replace('.', ","));
        medidas.push((clave.to_string(), obj! {"actual": x, "alternativa": y, "cambio_porcentaje": 100.0 * (r - 1.0)}));
    };
    let millones: fn(f64) -> String = |x| format!("{} M", n(x / 1e6, 1));
    fila("tiempo, mediana", "mediana_ms", pared, ms, median);
    fila("tiempo, p95", "p95_ms", pared, ms, p95);
    fila("CPU de todos los hilos", "cpu_ms", |t| t.cpu, ms, median);
    fila("ciclos", "ciclos", |t| t.ciclos as f64, millones, median);
    fila("instrucciones", "instrucciones", |t| t.instrucciones as f64, millones, median);
    fila("memoria máxima", "memoria_bytes", |t| t.memoria as f64, super::vista::bytes, median);
    let _ = writeln!(s);
    if let Some((d, a)) = entre {
        let _ = writeln!(s, "  {rondas} rondas por turnos. Con un 95 % de confianza, la alternativa tarda entre {} y {} veces lo que la actual.", n(d, 3), n(a, 3));
    }
    let _ = writeln!(s, "  La actual comparada consigo misma cambia un {} % de una ejecución a otra.", n(100.0 * ruido, 1));
    let _ = writeln!(s, "  {}", if !repite {
        "La actual no escribe siempre lo mismo, así que no se ha podido comprobar que la alternativa dé el mismo resultado."
    } else if igual {
        "Las dos escriben lo mismo."
    } else {
        "No escriben lo mismo."
    });
    if antes < 20.0 {
        let _ = writeln!(s, "  Dura muy poco, y arrancar un programa ya cuesta unos milisegundos: con más trabajo se vería mejor.");
    }

    // Dónde se va el tiempo en cada una. Con el observador dentro, así que no cuenta para lo anterior.
    let t_obs = Instant::now();
    let mut peso = J::Nada;
    let mira = |o: &Orden| -> Result<_> {
        let mut o = o.clone();
        o.entrada.get_or_insert_with(|| "/dev/null".into());
        // Como al cronometrar: guardar lo que escribe puede costar más que hacerlo.
        o.salida.get_or_insert_with(|| "/dev/null".into());
        salidas.quita();
        let v = super::observada(&o, &Opciones::default(), &mut Binarios::default())?;
        Ok(v)
    };
    if let (Ok(a), Ok(b)) = (mira(&ordenes[0]), mira(&ordenes[1])) {
        let suyo = |v: &super::vista::Vista, f: &str| v.dentro.iter().find(|x| x.0 == f).map_or(0, |x| x.1) as f64;
        let nombres: Vec<String> = match &p.funcion {
            Some(f) => vec![f.clone()],
            None => a.funciones.iter().take(5).map(|f| f.0.clone()).collect(),
        };
        let mut lista = vec![];
        for f in nombres {
            let (x, y) = (suyo(&a, &f), suyo(&b, &f));
            let parte = |x: f64, v: &super::vista::Vista| 100.0 * x / v.cpu.max(1) as f64;
            let _ = if y > 0.0 {
                writeln!(s, "  {f}: del {} % de la CPU ({}) al {} % ({}), contando lo que llama.", n(parte(x, &a), 0), ms(x / 1e6), n(parte(y, &b), 0), ms(y / 1e6))
            } else {
                // Sin líneas, una función copiada dentro de quien la llama no se ve aparte.
                writeln!(s, "  {f}: era el {} % de la CPU ({}); en la alternativa no se ve aparte.", n(parte(x, &a), 0), ms(x / 1e6))
            };
            let hay = (y > 0.0).then_some(y);
            lista.push(obj! {"funcion": f, "actual_ms_cpu": x / 1e6, "alternativa_ms_cpu": hay.map(|y| y / 1e6), "actual_porcentaje": parte(x, &a), "alternativa_porcentaje": hay.map(|y| parte(y, &b))});
        }
        peso = J::Lista(lista);
    }
    let observar_ms = t_obs.elapsed().as_secs_f64() * 1e3;
    let _ = writeln!(s, "  Fases: compilar {}, comprobar salidas {}, medir {}, observar {}.", ms(compilar_ms), ms(verificar_ms), ms(medir_ms), ms(observar_ms));
    let json = obj! {
        "veredicto": veredicto, "misma_salida": repite.then_some(igual), "vale": igual, "rondas": rondas,
        "tarda_veces": mitad, "entre": entre.map(|(d, a)| vec![d, a]),
        "gasta_veces": gasto.map(|g| g.0), "gasta_entre": gasto.map(|(_, (d, a))| vec![d, a]), "ruido_porcentaje": 100.0 * ruido,
        "fases_ms": obj! {"compilar": compilar_ms, "verificar": verificar_ms, "medir": medir_ms, "observar": observar_ms},
        "medidas": J::Obj(medidas), "funciones": peso,
    };
    Ok(Informe { texto: s, json, vale: igual })
}

/// Un cambio de tiempo menor que lo que varía la actual consigo misma, y que el procesador no nota:
/// con el equipo ocupado, la mediana de unas decenas de rondas aún se mueve así por casualidad.
fn casualidad(mitad: f64, ruido: f64, gasto: Option<(f64, f64)>) -> bool {
    let lo_nota = gasto.is_none_or(|(d, a)| if mitad < 1.0 { a < 1.0 } else { d > 1.0 });
    !lo_nota && (mitad - 1.0).abs() < ruido
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn el_intervalo_necesita_seis_rondas() {
        let v: Vec<f64> = (1..=5).map(f64::from).collect();
        assert_eq!(intervalo(&v), None);
        let v: Vec<f64> = (1..=6).map(f64::from).collect();
        assert_eq!(intervalo(&v), Some((1.0, 6.0)));
        // La tabla de la prueba de los signos: con 15 muestras, de la cuarta a la duodécima.
        let v: Vec<f64> = (1..=15).map(f64::from).collect();
        assert_eq!(intervalo(&v), Some((4.0, 12.0)));
    }

    #[test]
    fn se_cambia_una_funcion_y_llegan_las_que_usa() {
        let programa = "module m v1\nfn a<>() -> (x: bool)\n{ ; no cuenta }\n  uno\n}\nfn b<>() -> (x: bool) {\n  dos\n}\n";
        let mut t = [programa.to_string(), "fn c<>() -> (x: bool) { tres }\n".to_string()];
        cambia(&mut t, "module m v1\nfn aux<>() -> (x: bool) { cuatro }\nfn b<>() -> (x: bool) { cinco }\nfn a<>() -> (x: bool) { aux }\n", "a").unwrap();
        assert_eq!(t[0], "module m v1\nfn aux<>() -> (x: bool) { cuatro }\n\nfn a<>() -> (x: bool) { aux }\nfn b<>() -> (x: bool) {\n  dos\n}\n");
        cambia(&mut t, "fn c<>() -> (x: bool) { seis }", "c").unwrap();
        assert_eq!(t[1], "fn c<>() -> (x: bool) { seis }\n");
        assert!(cambia(&mut t, "fn c<>() { }", "d").is_err());
        assert!(cambia(&mut t, "fn d<>() { }", "d").unwrap_err().to_string().contains("ninguna función «d»"));
    }

    #[test]
    fn los_turnos_reparten_los_puestos() {
        for puesto in 0..3 {
            for quien in 0..3 {
                assert_eq!(TURNOS.iter().filter(|t| t[puesto] == quien).count(), 2);
            }
        }
    }

    #[test]
    fn el_reloj_solo_no_basta_con_el_equipo_ocupado() {
        // Dos binarios que gastan lo mismo, con la actual variando un 50 % consigo misma.
        assert!(casualidad(0.87, 0.50, Some((0.97, 1.02))));
        assert!(casualidad(1.13, 0.50, Some((0.97, 1.02))));
        // El procesador lo confirma, o el equipo está libre y lo que baja es la espera.
        assert!(!casualidad(0.87, 0.50, Some((0.85, 0.92))));
        assert!(!casualidad(0.87, 0.01, Some((0.97, 1.02))));
        assert!(!casualidad(0.87, 0.50, None));
    }
}
