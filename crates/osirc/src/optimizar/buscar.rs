//! La búsqueda de `osirc optimize`: qué ejes hay, en qué orden y con qué se queda.

use super::Objetivo;
use super::carga::{Carga, Medida};
use super::medir::{Banco, Brazo, Grupo, Toma, go_on, launcher, median, p95, peak, stop_on_signals, title};
use super::observar::{DOWN, Observacion, UP, shares_work};
use super::perfil::{Decisiones, Perfil, Rondas, shown, source_key};
use crate::tune_graph::DEFAULT_GRAPH;
use osir_core::{Module, NodeId, NodeKind, variant_sites};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Error, Result};
use std::path::{Path, PathBuf};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::{env, fs};

/// Compilaciones a la vez.
const JOBS: usize = 4;
/// Menos muestras por ronda no dicen nada; más no cambian la decisión.
const SAMPLES: std::ops::RangeInclusive<usize> = 5..=31;
const SCREEN: std::ops::RangeInclusive<usize> = 3..=15;
/// Una mejora menor no se distingue del ruido y complica el perfil. Por lo mismo, lo que se lleva
/// menos parte del tiempo que esto no se prueba: aunque desapareciera, no se notaría.
const MIN_GAIN: f64 = 0.02;
/// Lo que puede subir el control frente a la referencia, como al validar.
const MAX_GUARD: f64 = 1.02;
/// Lo que puede empeorar un caso al cribar. Al validar es un 2 %; con tan pocas muestras, y mirando
/// el peor de todos los casos, ese límite echaría a versiones buenas.
const MAX_CASE: f64 = 1.05;

pub struct Orden<'a> {
    pub source: &'a str,
    pub recipes: Option<&'a str>,
    pub units: Option<&'a str>,
    pub graph_space: Option<&'a str>,
    pub workload: &'a str,
    pub objective: Objetivo,
    pub memory: Option<u64>,
    pub budget: Duration,
    pub threads: u32,
    /// Se admite mover el programa a la GPU.
    pub auto_target: bool,
    /// En qué se busca ([`super::AXES`]), si no es en todo.
    pub only: Option<Vec<&'a str>>,
    /// Solo observa y dice qué probaría.
    pub explain: bool,
    pub output: Option<&'a str>,
    /// Texto del fuente y de las recetas, para la huella.
    pub text: (&'a str, &'a str),
    /// El algoritmo de cada grafo que ha salido al compilar la referencia.
    pub graphs: &'a BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq)]
enum Eje {
    Opcion(usize),
    Hilos,
    Destino,
    Fusion,
    Constante(usize),
    Grafo(String),
    Cache(String, u64, u64),
    Variante(String, usize),
    HilosFuncion(String),
    Nucleo(String),
}

impl Eje {
    /// Su nombre en `--only`.
    fn family(&self) -> &'static str {
        match self {
            Eje::Opcion(_) => "options",
            Eje::Hilos | Eje::HilosFuncion(_) => "threads",
            Eje::Destino => "target",
            Eje::Fusion => "fusion",
            Eje::Constante(_) => "constants",
            Eje::Grafo(_) => "graphs",
            Eje::Cache(..) => "cache",
            Eje::Variante(..) => "variants",
            Eje::Nucleo(_) => "kernels",
        }
    }
}

struct Axis {
    kind: Eje,
    /// Parte del tiempo que toca, si se sabe.
    share: Option<f64>,
}

struct Taller<'a> {
    o: &'a Orden<'a>,
    m: &'a Module,
    carga: &'a Carga,
    source: String,
    dir: &'a Path,
    exe: PathBuf,
    is_program: bool,
    seen: Observacion,
    built: BTreeMap<Decisiones, Option<(PathBuf, String)>>,
    kernels: BTreeMap<(String, u32, String), Option<String>>,
    reference: Vec<Option<String>>,
    log: Vec<String>,
    /// Cuándo hay que dejar de buscar.
    end: Instant,
}

fn say(text: impl AsRef<str>) {
    println!("{}", text.as_ref());
}

fn ms(ns: u64) -> String {
    format!("{:.1} ms", ns as f64 / 1e6)
}

fn mib(b: u64) -> String {
    format!("{:.1} MiB", b as f64 / f64::from(1 << 20))
}

/// Con la unidad que mejor se lea: lo que va a la GPU son desde escalares hasta un modelo.
fn size(b: u64) -> String {
    match b {
        0..0x400 => format!("{b} B"),
        0x400..0x10_0000 => format!("{:.1} KiB", b as f64 / 1024.0),
        0x10_0000..0x4000_0000 => mib(b),
        _ => format!("{:.2} GiB", b as f64 / f64::from(1 << 30)),
    }
}

/// Los hilos que merece la pena probar por debajo de `max`.
fn fewer(max: u32) -> Vec<u32> {
    let mut v: Vec<u32> = [max.div_ceil(2), 2, 1].into_iter().filter(|&t| t < max).collect();
    v.dedup();
    v
}

/// Lo que sale de validar una candidata.
struct Validacion {
    rounds: Rondas,
    rss: u64,
    /// El primer caso que empeora.
    worse: Option<usize>,
}

/// Por qué no vale una candidata.
enum Fallo {
    No(String),
    /// Hace lo mismo, pero ocupa más de lo que se permite.
    Grande(u64, String),
}

/// Si las condiciones de un `variant` solo miran hilos y caché. Las demás (tamaños, parámetros, memoria,
/// GPU) dicen cuándo se **puede** usar una rama, no solo cuándo conviene: no se pueden quitar.
fn only_for_speed(m: &Module, site: NodeId) -> bool {
    let mut good = true;
    osir_core::facts::for_each_expr_in_kind(&m.node(site).kind, &mut |e| {
        let mut names = Vec::new();
        osir_core::facts::collect_expr_vars(e, &mut names);
        let speed = osir_core::facts::env_query(e).is_some_and(|q| matches!(osir_core::facts::ENV_QUERIES[q], "cpu_threads" | "cache_l2_bytes"));
        good &= speed || names.is_empty();
    });
    good
}

/// Que el perfil se pueda escribir donde se pide, antes de gastar el tiempo en buscarlo.
fn check_output(o: &Orden, output: &str) -> Result<()> {
    let real = |p: &str| fs::canonicalize(p).ok();
    if let Some(out) = real(output) {
        if out.is_dir() {
            return Err(Error::other(format!("-o {output} es un directorio")));
        }
        let inputs = [o.source, o.workload].into_iter().chain(o.recipes.into_iter().flat_map(|r| r.split(',')));
        if let Some(i) = inputs.into_iter().find(|i| real(i).as_ref() == Some(&out)) {
            return Err(Error::other(format!("-o {output} borraría {i}, que es una entrada")));
        }
    }
    let dir = Path::new(output).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    tempfile::NamedTempFile::new_in(dir).map(drop).map_err(|e| Error::other(format!("no se puede escribir en {}: {e}", dir.display())))
}

impl Taller<'_> {
    fn searches(&self, family: &str) -> bool {
        self.o.only.as_ref().is_none_or(|v| v.contains(&family))
    }

    /// Con `--target=auto` y sin buscar el destino, todas van con la GPU, también la referencia.
    fn always_auto(&self) -> bool {
        self.o.auto_target && !self.searches("target")
    }

    /// La referencia: sin decidir nada, con los grafos que han salido al compilarla.
    fn base(&self) -> Decisiones {
        if self.always_auto() { return Decisiones { auto_target: true, ..Default::default() }; }
        Decisiones { graphs: self.o.graphs.clone(), ..Default::default() }
    }

    /// Sin la decisión `i`. Un grafo vuelve al de la referencia.
    fn without(&self, d: &Decisiones, i: usize) -> Decisiones {
        let mut less = d.without(i);
        less.auto_target |= self.always_auto();
        if !d.auto_target {
            for (g, v) in self.o.graphs { less.graphs.entry(g.clone()).or_insert_with(|| v.clone()); }
        }
        less
    }

    fn chosen(&self, d: &Decisiones) -> BTreeMap<String, Vec<String>> {
        self.carga.options.iter()
            .map(|o| (o.name.clone(), d.options.get(&o.name).map_or_else(|| o.values[0].clone(), |(_, v)| v.clone())))
            .collect()
    }

    fn arm(&self, d: &Decisiones) -> Option<Brazo> {
        let (program, _) = self.built.get(&compiled(d))?.as_ref()?;
        Some(Brazo { program: program.clone(), chosen: self.chosen(d) })
    }

    fn command(&self, out: &Path, profile: &Path, observe: bool) -> Command {
        let mut c = Command::new(&self.exe);
        c.arg(if self.is_program { "build-exe" } else { "build-lib" }).arg(self.o.source).arg("-o").arg(out)
            .arg(format!("--threads={}", self.o.threads))
            .arg(format!("--cpu-profile={}", profile.display()))
            .arg("--advice=off");
        if let Some(r) = self.o.recipes { c.arg(format!("--recipes={r}")); }
        if let Some(u) = self.o.units { c.arg(format!("--units={u}")); }
        if observe { c.arg("--observe"); }
        // Lo que se deje a medias se borra con lo demás.
        c.env("TMPDIR", self.dir);
        c
    }

    /// El perfil con que se prueba una candidata. Aún no ha demostrado nada: sus medidas son de relleno.
    fn trial(&self, d: &Decisiones) -> Result<String> {
        let mut p = Perfil::new(self.o.threads, &self.source, self.o.objective, d.clone())?;
        p.rounds = Some(Rondas([[2.0, 2.0, 1.0, 1.0]; 3]));
        Ok(p.text())
    }

    fn library(&self, dir: &Path) -> PathBuf {
        // El mismo nombre siempre: la firma del ejecutable en macOS lo lleva dentro.
        dir.join(if self.is_program { "programa" } else if cfg!(target_os = "macos") { "libprograma.dylib" } else { "libprograma.so" })
    }

    /// Compila las que falten, varias a la vez. Una que no compila se queda en `None`.
    fn build(&mut self, all: &[Decisiones]) -> Result<()> {
        let mut pending: Vec<Decisiones> = all.iter().map(compiled).filter(|d| !self.built.contains_key(d)).collect();
        pending.sort();
        pending.dedup();
        for group in pending.chunks(JOBS) {
            go_on()?;
            let mut children = Vec::new();
            for (i, d) in group.iter().enumerate() {
                let dir = self.dir.join(format!("c{}", self.built.len() + i));
                fs::create_dir(&dir)?;
                let profile = dir.join("perfil");
                fs::write(&profile, self.trial(d)?)?;
                let out = self.library(&dir);
                let log = fs::File::create(dir.join("osirc.log"))?;
                let child = self.command(&out, &profile, false).stdout(log.try_clone()?).stderr(log).spawn();
                children.push((d.clone(), dir, out, child));
            }
            // Se espera a todas antes de mirar si alguna falló.
            let done: Vec<_> = children.into_iter().map(|(d, dir, out, c)| (d, dir, out, c.and_then(|mut c| c.wait()))).collect();
            go_on()?;
            for (d, dir, out, status) in done {
                let log = fs::read_to_string(dir.join("osirc.log")).unwrap_or_default();
                if log.contains("ignoring program profile") {
                    return Err(Error::other("osirc, clang o el fuente han cambiado durante la búsqueda"));
                }
                let good = status?.success();
                if !good && d == self.base() {
                    return Err(Error::other(format!("el programa no compila:\n{log}")));
                }
                let entry = if good { Some((out.clone(), format!("{:x}", Sha256::digest(fs::read(&out)?)))) } else { None };
                self.built.insert(d, entry);
            }
        }
        Ok(())
    }

    /// Comprueba que una candidata hace lo mismo que la referencia en todos los casos.
    fn check(&self, bench: &Banco, d: &Decisiones) -> std::result::Result<(), Fallo> {
        let arm = self.arm(d).ok_or(Fallo::No("no compila".into()))?;
        let mut big: Option<(u64, String)> = None;
        for (k, want) in self.reference.iter().enumerate() {
            let c = &self.carga.cases[k];
            let run = |check| bench.run(k, &arm, check, &[]).map_err(|e| Fallo::No(e.to_string()));
            let t = run(true)?;
            if t.output != *want {
                return Err(Fallo::No(format!("da otro resultado en «{}»", c.name)));
            }
            if let Some(limit) = self.o.memory {
                // Se comprueba con una copia, pero lo que cuenta es lo que ocupan todas a la vez.
                let rss = if c.parallel > 1 { run(false)?.rss } else { t.rss };
                if rss > limit.max(big.as_ref().map_or(0, |b| b.0)) {
                    big = Some((rss, format!("ocupa {} en «{}» y el límite es {}", mib(rss), c.name, mib(limit))));
                }
            }
        }
        big.map_or(Ok(()), |(rss, why)| Err(Fallo::Grande(rss, why)))
    }

    /// Los tamaños con que se llama de verdad a un núcleo, del que más tiempo se lleva al que menos.
    fn shapes(&self, f: &str) -> Vec<(u32, u32)> {
        let Some(seen) = self.seen.functions.get(f) else { return vec![] };
        let mut all: Vec<_> = seen.shapes.iter().collect();
        all.sort_by_key(|(_, (_, ns))| std::cmp::Reverse(*ns));
        let mut out = Vec::new();
        for (lens, _) in all {
            if let Some(s) = crate::tune_shapes::observed_shape(self.m, self.o.text, f, lens) && !out.contains(&s) {
                out.push(s);
            }
        }
        out.truncate(8);
        out
    }

    /// `tune-cpu` de una función con sus tamaños observados.
    fn espacios(&self, f: &str) -> Vec<String> {
        if let Some(modo) = self.o.graph_space && self.m.find_function(f).is_some_and(|func| osir_plan::row_kernel(self.m, func).is_none()) {
            if modo == "search" {
                return ["classic", "memory", "stages", "full"].map(String::from).to_vec();
            }
            if modo == "fusion" {
                return vec!["full".into()];
            }
            return vec![modo.into()];
        }
        vec![String::new()]
    }

    fn kernel(&mut self, f: &str, threads: u32, espacio: &str) -> Option<String> {
        let key = (f.to_string(), threads, espacio.to_owned());
        if let Some(k) = self.kernels.get(&key) {
            return k.clone();
        }
        let shapes: Vec<String> = self.shapes(f).iter().map(|(d, n)| format!("{d}x{n}")).collect();
        let path = self.dir.join(format!("nucleo{}.perfil", self.kernels.len()));
        let mut c = Command::new(&self.exe);
        c.arg("tune-cpu");
        if !espacio.is_empty() { c.arg(format!("--graph-space={espacio}")); }
        c.arg(self.o.source).arg(format!("--function={f}")).arg(format!("--threads={threads}"))
            .arg(format!("--shapes={}", shapes.join(","))).arg("-o").arg(&path);
        if let Some(r) = self.o.recipes { c.arg(format!("--recipes={r}")); }
        if let Some(u) = self.o.units { c.arg(format!("--units={u}")); }
        // Sus ficheros temporales van aquí: si se corta, se borran con lo demás.
        c.env("TMPDIR", self.dir).stdout(Stdio::null()).stderr(Stdio::null()).process_group(0);
        let done = c.spawn().ok().is_some_and(|mut p| {
            let group = Grupo::new(p.id());
            while !super::medir::exited(p.id()) && Instant::now() < self.end { std::thread::sleep(Duration::from_millis(20)); }
            drop(group);
            p.wait().is_ok_and(|s| s.success())
        });
        let text = done.then(|| fs::read_to_string(&path).ok()).flatten();
        self.kernels.insert(key, text.clone());
        text
    }

    fn label(&self, e: &Eje) -> String {
        match e {
            Eje::Opcion(i) if self.carga.options[*i].by_level => format!("opción {}, por nivel", self.carga.options[*i].name),
            Eje::Opcion(i) => format!("opción {}", self.carga.options[*i].name),
            Eje::Hilos => "hilos del programa".into(),
            Eje::Destino => "CPU o GPU".into(),
            Eje::Fusion => "fusión de bucles y memoria (graph-space)".into(),
            Eje::Constante(i) => format!("constante {}", self.m.tuned_constants[*i].name),
            Eje::Cache(f, ..) => format!("caché de {f}"),
            Eje::Grafo(g) => format!("algoritmo de {g}"),
            Eje::Variante(f, _) => format!("rama de {f}"),
            Eje::HilosFuncion(f) => format!("hilos de {f}"),
            Eje::Nucleo(f) => {
                let modos = self.espacios(f).join(",");
                if modos.is_empty() { format!("ajuste por tamaño de {f}") } else { format!("fusiones de {f} ({modos})") }
            }
        }
    }

    /// Las candidatas de un eje a partir de lo mejor hasta ahora. La primera es esa misma.
    fn arms(&mut self, e: &Eje, best: &Decisiones) -> Vec<(String, Decisiones)> {
        let threads = best.threads.unwrap_or(self.o.threads);
        let mut out: Vec<(String, Decisiones)> = Vec::new();
        let mut add = |label: String, change: &dyn Fn(&mut Decisiones)| {
            let mut d = best.clone();
            change(&mut d);
            out.push((label, d));
        };
        match e {
            Eje::Opcion(i) => for (k, v) in self.carga.options[*i].values.iter().enumerate() {
                let name = &self.carga.options[*i].name;
                add(shown(v), &|d| if k == 0 { d.options.remove(name); } else { d.options.insert(name.clone(), (k, v.clone())); });
            },
            Eje::Hilos => for t in std::iter::once(self.o.threads).chain(fewer(self.o.threads)) {
                add(t.to_string(), &|d| {
                    d.threads = (t != self.o.threads).then_some(t);
                    if t != threads {
                        // El ajuste por tamaño es de un número de hilos, y ninguna función usa más que el programa.
                        d.kernels.clear();
                        d.function_threads.retain(|_, f| *f < t);
                    }
                });
            },
            Eje::Destino => {
                add("CPU".into(), &|d| if d.auto_target { d.auto_target = false; d.graphs = self.o.graphs.clone(); });
                add("según convenga".into(), &|d| { d.auto_target = true; d.resources = Default::default(); d.kernels.clear(); d.graphs.clear(); d.cache.clear(); d.prefix.clear(); });
            }
            Eje::Fusion => {
                use osir_opt::graph_space::Resources;
                use osir_opt::par_for_fusion::{FusionMode, fuse_module};
                let mut modes = vec![None];
                let mut exact = self.m.clone();
                let mut safe = self.m.clone();
                let mut general = self.m.clone();
                let mut seen_src = vec![osir_core::print_module(self.m)];
                if fuse_module(&mut exact, FusionMode::Exact1to1).par_fors_fused > 0 {
                    let s = osir_core::print_module(&exact);
                    if !seen_src.contains(&s) {
                        seen_src.push(s);
                        modes.push(Some("1to1"));
                    }
                }
                if fuse_module(&mut safe, FusionMode::safe_rematerialize()).par_fors_fused > 0 {
                    let s = osir_core::print_module(&safe);
                    if !seen_src.contains(&s) {
                        seen_src.push(s);
                        modes.push(Some("safe"));
                    }
                }
                if fuse_module(&mut general, FusionMode::default()).par_fors_fused > 0 {
                    let s = osir_core::print_module(&general);
                    if !seen_src.contains(&s) {
                        seen_src.push(s);
                        modes.push(Some("auto"));
                    }
                }
                let joint = !best.auto_target && matches!(self.o.graph_space, Some("fusion" | "search"));
                let base = if joint { Resources::candidates(self.m) } else { vec![Resources::Original] };
                for mode in modes {
                    // Una fusión puede eliminar todos los temporales. No medir
                    // ni atribuirle una ganancia a una decisión ya vacía.
                    let available = match mode {
                        Some("1to1") if joint => Resources::candidates(&exact),
                        Some("safe") if joint => Resources::candidates(&safe),
                        Some(_) if joint => Resources::candidates(&general),
                        _ => base.clone(),
                    };
                    for &r in base.iter().filter(|r| available.contains(r)) {
                        let label = format!("{} · {}", mode.unwrap_or("sin fusión"), r.name());
                        add(label, &|d| {
                            d.fuse_loops = mode.map(String::from);
                            d.resources = r;
                        });
                    }
                }
            }
            Eje::Constante(i) => {
                let c = &self.m.tuned_constants[*i];
                for v in &c.values {
                    add(v.to_string(), &|d| if *v == c.values[0] { d.constants.remove(&c.name); } else { d.constants.insert(c.name.clone(), v.to_string()); });
                }
            }
            Eje::Grafo(g) => if !best.auto_target {
                let first = &self.o.graphs[g];
                let all = std::iter::once(DEFAULT_GRAPH).chain(self.m.schedules[g].algorithms.iter().map(String::as_str));
                for v in std::iter::once(first.as_str()).chain(all.filter(|v| v != first)) {
                    add(v.into(), &|d| { d.graphs.insert(g.clone(), v.into()); });
                }
            },
            Eje::Cache(f, limit, cap) => if !best.auto_target {
                add("sin caché".into(), &|d| { d.cache.remove(f); d.prefix.remove(f); });
                if *limit > 0 {
                    add(format!("reuse(last,{limit})"), &|d| { d.prefix.remove(f); d.cache.insert(f.clone(), *limit); });
                }
                if *cap > 0 {
                    add(format!("reuse(prefix,{cap})"), &|d| {
                        d.kernels.remove(f);
                        d.cache.remove(f);
                        d.prefix.insert(f.clone(), *cap);
                    });
                }
            },
            Eje::Variante(f, n) => {
                add("la que diga su condición".into(), &|d| { d.variants.remove(f); });
                for k in 0..*n {
                    add(format!("rama {k}"), &|d| { d.variants.insert(f.clone(), k); });
                }
            }
            Eje::HilosFuncion(f) => {
                add(threads.to_string(), &|d| { d.function_threads.remove(f); });
                for t in fewer(threads) {
                    add(t.to_string(), &|d| { d.function_threads.insert(f.clone(), t); d.kernels.remove(f); });
                }
            }
            Eje::Nucleo(f) => {
                add("sin ajuste".into(), &|d| { d.kernels.remove(f); });
                if !best.auto_target {
                    for espacio in self.espacios(f) {
                        if let Some(text) = self.kernel(f, threads, &espacio) {
                            let label = if espacio.is_empty() { "con ajuste".into() } else { format!("graph-space={espacio}") };
                            add(label, &|d| { d.prefix.remove(f); d.kernels.insert(f.clone(), text.clone()); d.function_threads.remove(f); });
                        }
                    }
                }
            }
        }
        if let Some(i) = out.iter().position(|(_, d)| d == best) {
            out.swap(0, i);
        } else if let Eje::Opcion(i) = e && let Some((_, v)) = best.options.get(&self.carga.options[*i].name) {
            // Con un valor en cada nivel no es ninguno de los que se dan.
            out.insert(0, (shown(v), best.clone()));
        }
        out
    }

    /// La opción `i` con lo mejor de cada nivel, sin medir nada más: en un caso, el programa usa el valor de su
    /// nivel. Un valor tiene que servir en todos, porque el programa se prepara para el mayor. Da lo elegido y,
    /// por cada caso de `search`, con cuál de `arms` se queda.
    fn per_level(&self, i: usize, arms: &[(String, Decisiones, Brazo)], search: &[usize], mut level: impl FnMut(&[usize]) -> usize) -> (Decisiones, Vec<usize>, String) {
        let o = &self.carga.options[i];
        let value = |k: usize, n: u32| at_level(&self.chosen(&arms[k].1)[&o.name][0], n).to_string();
        let mut picks = vec![0; search.len()];
        let mut table = Vec::new();
        let mut told = Vec::new();
        let levels: std::collections::BTreeSet<u32> = search.iter().filter_map(|&c| self.carga.cases[c].level).collect();
        for n in levels {
            let here: Vec<usize> = (0..search.len()).filter(|&j| self.carga.cases[search[j]].level == Some(n)).collect();
            let k = level(&here);
            for &j in &here { picks[j] = k; }
            told.push(format!("con {n}: {}", value(k, n)));
            table.push((n, value(k, n)));
        }
        let text = by_level(&table);
        let mut d = arms[0].1.clone();
        match o.values.iter().position(|v| v[0] == text) {
            Some(0) => { d.options.remove(&o.name); }
            Some(k) => { d.options.insert(o.name.clone(), (k, o.values[k].clone())); }
            // La posición no dice nada: no es uno de los valores.
            None => { d.options.insert(o.name.clone(), (0, vec![text])); }
        }
        (d, picks, told.join("; "))
    }

    /// Qué se puede decidir y cuánto pesa, de más a menos.
    fn axes(&self, ll: &str) -> (Vec<Axis>, Vec<String>) {
        let mut all = Vec::new();
        let mut apart = Vec::new();
        // El tiempo que se lleva una función no dice cuánta memoria mueve.
        let timed = self.o.objective != Objetivo::Memoria;
        let share = |f: &str| self.seen.share(f).filter(|_| timed);
        for i in 0..self.carga.options.len() { all.push(Axis { kind: Eje::Opcion(i), share: None }); }
        let parallel = self.o.threads > 1 && shares_work(ll);
        if parallel { all.push(Axis { kind: Eje::Hilos, share: None }); }
        if self.o.auto_target && self.searches("target") {
            // Ese reparto lo elige un concurso propio en cada compilación: no sería lo que se ha medido.
            if self.m.schedules.values().any(|s| s.gpu_share.is_some() && !s.algorithms.is_empty()) {
                apart.push("no se prueba la GPU: el programa ya elige su reparto con autotune al compilar".to_string());
            } else {
                all.push(Axis { kind: Eje::Destino, share: None });
            }
        }
        if self.searches("fusion") {
            let mut probe = self.m.clone();
            let r = osir_opt::par_for_fusion::fuse_module(
                &mut probe,
                osir_opt::par_for_fusion::FusionMode::default(),
            );
            let resources = !self.always_auto() && matches!(self.o.graph_space, Some("fusion" | "search"))
                && osir_opt::graph_space::Resources::candidates(self.m).len() > 1;
            if resources || r.par_fors_fused > 0 {
                all.push(Axis { kind: Eje::Fusion, share: None });
            }
        }
        for (i, c) in self.m.tuned_constants.iter().enumerate() {
            let owner = c.name.rsplit_once('.').map_or("", |(f, _)| f);
            all.push(Axis { kind: Eje::Constante(i), share: share(owner) });
        }
        for g in self.o.graphs.keys() {
            // Los que tienen un límite de calidad o miran otra cosa que el tiempo se quedan como salieron.
            if self.m.schedules.get(g).is_some_and(|s| s.quality.is_empty() && s.resource.is_none()) {
                all.push(Axis { kind: Eje::Grafo(g.clone()), share: share(g) });
            }
        }
        for f in &self.m.functions {
            let sites = variant_sites(self.m, f);
            let arms = sites.iter().filter_map(|&n| match &self.m.node(n).kind {
                NodeKind::Variant { arms, .. } => Some(arms.len() + 1),
                _ => None,
            }).min();
            let share = share(&f.name);
            // Retener datos entre peticiones es optativo. Solo si la carga
            // compara las salidas y hay llamadas o filas repetidas que caben.
            if self.o.only.as_ref().is_some_and(|v| v.contains(&"cache")) && !self.always_auto()
                && self.carga.cases.iter().all(|c| c.check_output || !c.outputs.is_empty())
                && let Some(v) = self.seen.functions.get(&f.name)
            {
                let mut limit = 0;
                if v.repeated > 0 && let Some([k, n]) = super::perfil::contrato(self.m, &f.name) {
                    limit = v.shapes.keys().filter_map(|lens| {
                        let &[x,w,y] = lens.as_slice() else { return None };
                        let cap = x.max(w).max(y);
                        (w == k*n && cap <= 65536 && x > 0 && x % k == 0 && x/k*n == y).then_some(cap)
                    }).max().unwrap_or(0);
                }
                let cap = if v.prefix_calls > 0 && super::perfil::filas(self.m, &f.name).is_some() { v.prefix_cap } else { 0 };
                if limit > 0 || cap > 0 {
                    all.push(Axis { kind: Eje::Cache(f.name.clone(), limit, cap), share });
                }
            }
            let free = sites.iter().all(|&n| only_for_speed(self.m, n));
            if arms.is_some() && !free {
                apart.push(format!("no se fija la rama de {}: su condición mira algo más que los hilos y la caché", f.name));
            }
            if let Some(n) = arms.filter(|_| free) { all.push(Axis { kind: Eje::Variante(f.name.clone(), n), share }); }
            // Con un solo reparto en todo el programa, sus hilos ya son un eje.
            let launches = self.seen.functions.get(&f.name).map_or(0, |s| s.launches);
            if parallel && launches > 0 { all.push(Axis { kind: Eje::HilosFuncion(f.name.clone()), share }); }
            if share.is_some_and(|s| s >= MIN_GAIN) {
                let shapes = self.shapes(&f.name);
                if !shapes.is_empty() { all.push(Axis { kind: Eje::Nucleo(f.name.clone()), share }); }
            }
        }
        if all.iter().filter(|a| matches!(a.kind, Eje::HilosFuncion(_))).count() == 1 {
            all.retain(|a| !matches!(a.kind, Eje::HilosFuncion(_)));
        }
        all.retain(|a| self.searches(a.kind.family()));
        let (keep, drop): (Vec<Axis>, Vec<Axis>) = all.into_iter().partition(|a| a.share.is_none_or(|s| s >= MIN_GAIN));
        let mut keep = keep;
        // Lo que no se sabe cuánto pesa puede ser todo.
        keep.sort_by(|a, b| b.share.unwrap_or(1.0).total_cmp(&a.share.unwrap_or(1.0)));
        let dropped: Vec<String> = drop.iter().map(|a| format!("{} ({:.1} % del tiempo)", self.label(&a.kind), a.share.unwrap_or(0.0) * 100.0)).collect();
        if !dropped.is_empty() { apart.push(format!("no puede mover el total y no se prueba: {}", dropped.join(", "))); }
        (keep, apart)
    }

    /// Mide una candidata en todos los casos, en tres rondas de `n` muestras, contra dos copias de la
    /// referencia: lo que se lleven entre ellas es lo que no significa nada.
    fn validate(&mut self, bench: &mut Banco, base: &Brazo, d: &Decisiones, n: usize) -> Result<Validacion> {
        // Con `runs` se comprueba en cada ejecución.
        if self.carga.runs.is_none() && let Err(Fallo::No(why)) = self.check(bench, d) {
            // Lo que ocupa se vuelve a mirar al medir.
            return Err(Error::other(why));
        }
        let every: Vec<usize> = (0..self.carga.cases.len()).collect();
        let arm = self.arm(d).ok_or_else(|| Error::other("la candidata no compila"))?;
        let trio = [base, &arm, base];
        let mut rounds = [[0.0; 4]; 3];
        let mut pooled: Vec<Vec<Vec<Toma>>> = vec![vec![Vec::new(); every.len()]; 3];
        let mut noise: f64 = 0.0;
        for r in &mut rounds {
            let mut s = Vec::new();
            for (k, x) in bench.compare(&trio, &every, n, &self.reference)?.into_iter().enumerate() {
                let x = x.ok_or_else(|| Error::other(format!("la candidata falla al validar: {}", bench.why[k])))?;
                s.push(bench.score(&x, &every));
                for (into, v) in pooled[k].iter_mut().zip(x) { into.extend(v); }
            }
            noise = noise.max((s[0].0 / s[2].0).max(s[2].0 / s[0].0) - 1.0);
            *r = [s[0].0.min(s[2].0), 0.0, s[1].0, 0.0];
        }
        // El control, con las tres rondas juntas: con menos de 20 tiempos, el p95 de una es el peor de ellos, y un
        // tropiezo del equipo echaría a la mejor.
        let control = |k: usize| bench.score(&pooled[k], &every).1;
        let (then, now) = (control(0).max(control(2)), control(1));
        for r in &mut rounds { (r[1], r[3]) = (then, now); }
        let rounds = Rondas(rounds);
        let all = |k: usize, c: usize| pooled[k][c].iter().flat_map(|t| t.ms.iter().copied()).collect::<Vec<f64>>();
        let mut worse = None;
        for (c, case) in self.carga.cases.iter().enumerate() {
            let (a, b, a2) = (all(0, c), all(1, c), all(2, c));
            let slow = median(&a).max(median(&a2));
            let both: Vec<f64> = a.iter().chain(&a2).copied().collect();
            let rate = |of: &[usize]| median(&of.iter().flat_map(|&k| pooled[k][c].iter().map(|t| t.rate)).collect::<Vec<_>>());
            let (then, now) = (rate(&[0, 2]), rate(&[1]));
            let rhythm = if then > 0.0 { format!(", {then:.1} → {now:.1} por segundo") } else { String::new() };
            self.note(format!("{}: {:.2} → {:.2} ms ({:.3}), p95 {:.2} → {:.2}{rhythm}, memoria {} → {}, {} muestras", title(case), median(&both), median(&b),
                median(&b) / median(&both), p95(&both), p95(&b), mib(peak(&pooled[0][c..=c])), mib(peak(&pooled[1][c..=c])), b.len()));
            if median(&b) > slow * MAX_GUARD { worse.get_or_insert(c); }
        }
        let each: Vec<String> = rounds.0.iter().map(|r| format!("{:.3}", r[2] / r[0])).collect();
        self.note(format!("en total, {:.3} de la referencia (por rondas: {}); la referencia frente a sí misma cambia hasta un {:.1} %", rounds.ratio(), each.join(", "), noise * 100.0));
        Ok(Validacion { rounds, rss: peak(&pooled[1]), worse })
    }

    fn note(&mut self, text: String) {
        say(format!("  {text}"));
        self.log.push(text);
    }

    /// Compila `d` con avisos. Da el programa y dónde deja lo que ve.
    fn watched(&self, d: &Decisiones, name: &str) -> Result<(Brazo, PathBuf)> {
        let dir = self.dir.join(name);
        fs::create_dir(&dir)?;
        let profile = dir.join("perfil");
        fs::write(&profile, self.trial(d)?)?;
        let watched = Brazo { program: self.library(&dir), chosen: self.chosen(d) };
        let built = self.command(&watched.program, &profile, true).output()?;
        if !built.status.success() {
            return Err(Error::other(format!("no se puede observar el programa:\n{}", String::from_utf8_lossy(&built.stderr))));
        }
        Ok((watched, dir.join("visto")))
    }

    /// Lo que haría con la GPU, si la referencia no la usa: solo las cuentas de la GPU, que el resto ya se ha
    /// visto en la referencia.
    fn watch_gpu(&mut self, bench: &mut Banco, base: &Decisiones, start: Instant) -> Result<()> {
        let (watched, raw) = self.watched(&Decisiones { auto_target: true, ..base.clone() }, "observa-gpu")?;
        let watch: Vec<usize> = (0..self.carga.cases.len()).filter(|&k| !self.carga.cases[k].holdout).collect();
        let mut seen = Observacion::default();
        for &k in &watch {
            // Cada caso, con su fichero: lo que deje uno que falla no es del siguiente.
            let raw = raw.with_extension(k.to_string());
            let left = (start + self.o.budget).saturating_duration_since(Instant::now()) / (4 * watch.len() as u32);
            let usual = bench.limits[k];
            bench.limits[k] = [usual[0].max(left); 2];
            let ran = bench.run(k, &watched, false, &[("OSIR_OBSERVE", raw.display().to_string())])
                .and_then(|_| seen.collect(&raw, self.carga.cases[k].weight));
            bench.limits[k] = usual;
            if let Err(e) = ran {
                go_on()?;
                say(format!("no se sabe qué haría en la GPU «{}»: {e}", self.carga.cases[k].name));
            }
        }
        self.seen.gpu = seen.gpu;
        Ok(())
    }

    /// Observa cada caso de la búsqueda: tiempos en una pasada, y entradas repetidas en otra, que las tiene que
    /// leer enteras. Da cuántas veces más lento va con los avisos.
    fn watch(&mut self, bench: &mut Banco, base: &Decisiones, cost: &[Duration], start: Instant) -> Result<f64> {
        let carga = self.carga;
        let (watched, raw) = self.watched(base, "observa")?;
        let mut repeated = Observacion::default();
        let mode = if self.o.only.as_ref().is_some_and(|v| v.contains(&"cache")) && !self.always_auto()
            && self.carga.cases.iter().all(|c| c.check_output || !c.outputs.is_empty()) { "2" } else { "1" };
        let mut slowdown = (0.0, 0.0);
        let watch: Vec<usize> = (0..carga.cases.len()).filter(|&k| !carga.cases[k].holdout).collect();
        for (i, &k) in watch.iter().enumerate() {
            let weight = carga.cases[k].weight;
            let at = ("OSIR_OBSERVE", raw.display().to_string());
            // Con los avisos puede ir decenas de veces más lento, y no es un fallo de nadie: se le deja más
            // tiempo, sin comerse el de buscar, y si no llega se sigue sin sus datos.
            let left = (start + self.o.budget).saturating_duration_since(Instant::now()) / (8 * (watch.len() - i) as u32);
            let limit = bench.limits[k][0].max(left);
            let usual = std::mem::replace(&mut bench.limits[k], [limit; 2]);
            let mut look = || -> Result<()> {
                // La primera vez que se ejecuta un binario el sistema lo revisa.
                bench.run(k, &watched, false, &[])?;
                let clock = Instant::now();
                bench.run(k, &watched, false, std::slice::from_ref(&at))?;
                let took = clock.elapsed().as_secs_f64();
                self.seen.collect(&raw, weight)?;
                slowdown.0 += took;
                slowdown.1 += cost[k].as_secs_f64();
                Ok(())
            };
            if let Err(e) = look() {
                go_on()?;
                self.seen.partial = true;
                say(format!("no se puede observar: {e}. Se busca sin saber cuánto pesa cada función"));
            } else if bench.run(k, &watched, false, &[at, ("OSIR_OBSERVE_REPEAT", mode.into())]).and_then(|_| repeated.collect(&raw, weight)).is_err() {
                go_on()?;
                say(format!("no se sabe si «{}» repite entradas: mirarlas tarda demasiado", carga.cases[k].name));
            }
            bench.limits[k] = usual;
        }
        for (name, f) in repeated.functions {
            let to = self.seen.functions.entry(name).or_default();
            (to.prefix_calls, to.prefix_rows, to.prefix_cap) = (f.prefix_calls, f.prefix_rows, f.prefix_cap);
            (to.looked, to.repeated, to.repeated_ns) = (f.looked, f.repeated, f.repeated_ns);
        }
        Ok(if slowdown.1 > 0.0 { slowdown.0 / slowdown.1 } else { 0.0 })
    }

    /// Lo que se ha visto, en pocas líneas.
    fn report(&self) -> Vec<String> {
        let all = self.seen.own_total().max(1);
        let mut out = Vec::new();
        for (name, f) in self.seen.hottest().into_iter().take(8).filter(|(_, f)| f.own_ns * 100 >= all) {
            let mut line = format!("{name}: {:.0} % del tiempo ({} propio, {} con lo que llama), {} llamadas", f.own_ns as f64 * 100.0 / all as f64, ms(f.own_ns), ms(f.total_ns), f.calls);
            if f.launches > 0 { line += &format!(", {} repartos entre hilos", f.launches); }
            if f.allocs > 0 { line += &format!(", {} reservas ({})", f.allocs, mib(f.bytes)); }
            if let Some((lens, (calls, ns))) = f.shapes.iter().max_by_key(|(_, (_, ns))| *ns).filter(|_| f.shapes.len() > 1 || f.calls > 1) {
                let lens: Vec<String> = lens.iter().map(u64::to_string).collect();
                line += &format!("; tamaños que más pesan {} ({calls} llamadas, {})", lens.join("×"), ms(*ns));
            }
            let from: Vec<String> = self.seen.calls.iter().filter(|((_, to), _)| to == name).map(|((from, _), n)| format!("{} ×{n}", if from == "-" { "fuera" } else { from })).collect();
            if !from.is_empty() && from.len() <= 4 { line += &format!("; la llama {}", from.join(", ")); }
            out.push(line);
        }
        for (name, f) in &self.seen.functions {
            if f.prefix_calls > 0 {
                out.push(format!("{name}: {} llamadas comparten {} filas de prefijo con la anterior del mismo hilo", f.prefix_calls, f.prefix_rows));
            }
            if f.looked > 1 && f.repeated * 10 >= f.looked && f.repeated_ns * 20 >= all {
                out.push(format!("{name}: {} de {} llamadas repiten una entrada reciente y suman {} ({:.0} % del tiempo). Guardar su resultado evitaría como mucho eso",
                    f.repeated, f.looked, ms(f.repeated_ns), (f.repeated_ns as f64 * 100.0 / all as f64).min(100.0)));
            }
        }
        out
    }

    /// Lo que se ha hecho con la GPU, empezando por la función que más bytes mueve.
    fn gpu_report(&self) -> Vec<String> {
        let all = self.seen.gpu_total();
        let work = all.of("calcula");
        if work.times == 0 {
            return vec![];
        }
        let (up, down, moved) = (all.up(), all.down(), all.moved());
        let mut order: Vec<_> = self.seen.gpu.iter().collect();
        order.sort_by_key(|(name, g)| (std::cmp::Reverse((g.moved(), g.of("calcula").ns)), name.as_str()));
        let mut out = vec![format!("calcula {} en {} núcleos, y el programa la espera {}", ms(work.ns), work.times, ms(all.of("espera").ns))];
        if moved == 0 {
            out.push("no se copia nada: usa la misma memoria que la CPU".into());
        } else {
            let most = order.iter().find(|(name, _)| *name != "-").filter(|(_, g)| g.moved() > 0);
            let most = most.map_or(String::new(), |(name, g)| format!(". La que más mueve es {name}, con el {:.0} %", g.moved() as f64 * 100.0 / moved as f64));
            out.push(format!("suben {} en {} copias ({}) y bajan {} en {} ({}){most}", size(up.bytes), up.times, ms(up.ns), size(down.bytes), down.times, ms(down.ns)));
        }
        if all.of("compila").times > 0 {
            out.push(format!("compilar para ella ha llevado {}, solo la primera vez", ms(all.of("compila").ns)));
        }
        for (name, g) in order.into_iter().filter(|(_, g)| g.moved() * 100 >= moved.max(1) || g.of("calcula").ns * 100 >= work.ns.max(1)).take(8) {
            let mut parts = Vec::new();
            let c = g.of("calcula");
            if c.times > 0 { parts.push(format!("{} en {} núcleos", ms(c.ns), c.times)); }
            for (verb, list) in [("sube", UP), ("baja", DOWN)] {
                for (what, why) in list {
                    let c = g.of(what);
                    if c.bytes * 100 < moved.max(1) { continue; }
                    let how = if c.times > 0 { format!("en {} copias ({})", c.times, ms(c.ns)) } else { "junto a lo de su lote".into() };
                    parts.push(format!("{verb} {} {how}, {why}", size(c.bytes)));
                }
            }
            if g.of("dentro").bytes > 0 { parts.push(format!("copia {} dentro de la GPU", size(g.of("dentro").bytes))); }
            let wait = g.of("espera").ns;
            if wait * 100 >= all.of("espera").ns.max(1) { parts.push(format!("la espera {}", ms(wait))); }
            out.push(format!("{}: {}", if name == "-" { "lo que no es de una función" } else { name }, parts.join("; ")));
        }
        out
    }
}

/// `4:5,3`: 5 con hasta 4 peticiones en marcha y 3 con más. Entre dos niveles medidos vale lo del mayor.
fn by_level(table: &[(u32, String)]) -> String {
    let mut out = String::new();
    for (k, (n, v)) in table.iter().enumerate() {
        match table.get(k + 1) {
            None => out.push_str(v),
            Some((_, next)) if next != v => out.push_str(&format!("{n}:{v},")),
            _ => {}
        }
    }
    out
}

/// El valor de un nivel en una tabla de [`by_level`], o en un valor suelto.
fn at_level(text: &str, level: u32) -> &str {
    text.split(',').find_map(|part| match part.split_once(':') {
        Some((until, v)) => (level <= until.parse().unwrap_or(0)).then_some(v),
        None => Some(part),
    }).unwrap_or(text)
}

/// Lo que cambia el binario: las opciones del programa no.
fn compiled(d: &Decisiones) -> Decisiones {
    Decisiones { options: BTreeMap::new(), ..d.clone() }
}

fn check_program(m: &Module, carga: &Carga) -> Result<bool> {
    let is_program = m.find_function("main").is_some();
    if !is_program && let Some(c) = carga.cases.iter().find(|c| c.command.is_none()) {
        return Err(Error::other(format!("el módulo no tiene `main`: es una biblioteca y «{}» necesita command, un cliente que la use con {{program}}", c.name)));
    }
    Ok(is_program)
}

pub fn optimize(m: &Module, ll: &str, o: &Orden) -> Result<()> {
    let start = Instant::now();
    if let Some(p) = o.output { check_output(o, p)?; }
    let carga = Carga::read(o.workload).map_err(Error::other)?;
    let is_program = check_program(m, &carga)?;
    let scratch = tempfile::tempdir()?;
    stop_on_signals();
    let mut t = Taller {
        o, m, carga: &carga, is_program,
        source: source_key(o.text.0, o.text.1),
        dir: scratch.path(),
        exe: env::current_exe()?,
        seen: Observacion::default(),
        built: BTreeMap::new(),
        kernels: BTreeMap::new(),
        reference: vec![],
        log: vec![],
        end: start + o.budget,
    };
    let mut bench = Banco { carga: &carga, tmp: scratch.path(), objective: o.objective, limits: vec![[o.budget.min(Duration::from_secs(3600)); 2]; carga.cases.len()], seed: 0x9E37_79B9_7F4A_7C15, launcher: launcher(scratch.path())?, why: vec![] };
    let base = t.base();
    t.build(std::slice::from_ref(&base))?;
    let base_arm = t.arm(&base).unwrap();

    say(format!("Referencia: el programa como está, con --threads={}", o.threads));
    // La referencia: lo que escribe y lo que tarda cada caso. Se ejecuta dos veces: si no se repite
    // a sí misma, no sirve para comparar.
    let every: Vec<usize> = (0..carga.cases.len()).collect();
    let mut cost = Vec::new();
    let mut base_rss = 0;
    for &k in &every {
        let c = &carga.cases[k];
        let first = bench.run(k, &base_arm, true, &[])?;
        let clock = Instant::now();
        let again = bench.run(k, &base_arm, true, &[])?;
        let checking = clock.elapsed();
        if first.output != again.output {
            return Err(Error::other(format!("«{}» no escribe siempre lo mismo. Si es a propósito, pon \"check\": \"status\"", c.name)));
        }
        base_rss = base_rss.max(first.rss).max(again.rss);
        let clock = Instant::now();
        // Con `runs`, medir y comprobar es lo mismo.
        let normal = match carga.runs { Some(_) if c.parallel == 1 => None, _ => Some(bench.run(k, &base_arm, false, &[])?) };
        cost.push(normal.as_ref().map_or(checking, |_| clock.elapsed()));
        let normal = normal.unwrap_or(again);
        base_rss = base_rss.max(normal.rss);
        if let Some(n) = carga.runs && normal.ms.len() * n < *SAMPLES.start() {
            return Err(Error::other(format!("con runs {n}, «{}» da {} tiempos por ronda y hacen falta {}: más peticiones por ejecución, o más runs", c.name, normal.ms.len() * n, SAMPLES.start())));
        }
        if o.objective == Objetivo::Servicio && c.measure == Medida::Declarada && normal.rate == 0.0 {
            return Err(Error::other(format!("--objective=serving: el cliente de «{}» no dice su ritmo (una línea «osir-per-second NÚMERO»)", c.name)));
        }
        t.reference.push(first.output);
        bench.limits[k] = [cost[k], checking].map(|t| (t * 10).max(Duration::from_secs(10)));
        say(format!("{}: {:.1} ms, {}{}", title(c), median(&normal.ms), mib(normal.rss), if c.weight > 1 { format!(", peso {}", c.weight) } else { String::new() }));
    }
    let over_memory = o.memory.is_some_and(|l| base_rss > l);
    if over_memory {
        say(format!("la referencia ocupa {} y el límite es {}: vale cualquier versión que quepa", mib(base_rss), mib(o.memory.unwrap())));
    }

    // Ni los ajustes del programa ni el destino miran dónde se va el tiempo. Con --explain se ha pedido verlo.
    let blind = !o.explain && o.only.as_ref().is_some_and(|v| v.iter().all(|a| matches!(*a, "options" | "target")));
    let seen = if blind { vec![] } else {
        let slowdown = t.watch(&mut bench, &base, &cost, start)?;
        say("\nLo que hace con esta carga:");
        let seen = t.report();
        if seen.is_empty() {
            say("  no se ha visto ninguna función: ¿usa el cliente {program}, y acaba con normalidad?");
        }
        for l in &seen { say(format!("  {l}")); }
        if slowdown > 0.0 {
            say(format!("  (con los avisos puestos tarda {slowdown:.2}×; solo ordenan la búsqueda)"));
        }
        if o.auto_target && o.explain && !base.auto_target { t.watch_gpu(&mut bench, &base, start)?; }
        let on_gpu = t.gpu_report();
        if o.auto_target && (o.explain || !on_gpu.is_empty()) {
            say(if base.auto_target { "\nLo que hace con la GPU:" } else { "\nLo que haría con la GPU:" });
            if on_gpu.is_empty() { say("  nada: con esta carga todo va en la CPU"); }
            for l in &on_gpu { say(format!("  {l}")); }
        }
        seen.into_iter().chain(on_gpu.into_iter().map(|l| format!("GPU: {l}"))).collect()
    };
    let (axes, apart) = t.axes(ll);
    for l in apart { say(format!("  {l}")); }
    if o.explain {
        say("\nLo que probaría:");
        for a in &axes {
            let what = match &a.kind {
                Eje::Nucleo(f) => t.shapes(f).iter().map(|(d, n)| format!("{d}x{n}")).collect::<Vec<_>>().join(", "),
                e => t.arms(e, &base).into_iter().map(|(l, _)| l).collect::<Vec<_>>().join(" | "),
            };
            say(format!("  {}: {what}", t.label(&a.kind)));
        }
        if axes.is_empty() { say("  nada: el programa no tiene decisiones abiertas para esta carga"); }
        return Ok(());
    }

    let search: Vec<usize> = every.iter().copied().filter(|&k| !carga.cases[k].holdout).collect();
    let lap = |cases: &[usize]| cases.iter().map(|&k| cost[k]).sum::<Duration>();
    if axes.is_empty() && let Some(v) = &o.only {
        return Err(Error::other(format!("--only={}: aquí no hay nada de eso que elegir", v.join(","))));
    }
    // Las muestras de cada ronda: las que diga la carga o, si no, las que quepan.
    let (screen, samples) = carga.runs.map_or((SCREEN, SAMPLES), |n| (n..=n, n..=n));
    let warm = usize::from(carga.runs.is_none());
    // Validar son tres rondas de tres versiones. Ese tiempo se reserva antes de buscar.
    let validation = lap(&every) * 9 * *samples.start() as u32;
    let deadline = start + o.budget;
    if start.elapsed() + validation + lap(&search) * 2 * (screen.start() + warm) as u32 > o.budget {
        return Err(Error::other(format!("el presupuesto no da: la carga tarda {:.1} s, solo validar son {:.0} s y preparar ha llevado {:.0} s",
            lap(&every).as_secs_f64(), validation.as_secs_f64(), start.elapsed().as_secs_f64())));
    }
    // Con lo que sobre se validará con más muestras.
    let more = lap(&every) * 9 * (samples.end() - samples.start()) as u32;
    t.end = deadline - validation - (deadline - Instant::now()).mul_f64(0.25).min(more);

    say("\nBúsqueda:");
    let mut best = base.clone();
    let mut exhausted = false;
    // Por dónde ha ido pasando.
    let mut steps: Vec<Decisiones> = Vec::new();
    // Si lo mejor hasta ahora cabe en el límite de memoria.
    let mut fits = !over_memory;
    // Lo que ya ha subido el control con lo elegido: entre todas las decisiones, un 2 %.
    let mut spent = 1.0;
    let mut spent_by_case = vec![1.0; search.len()];
    // Lo elegido al acabar de medir cada eje: si desde entonces no ha cambiado nada, repetirlo daría lo mismo.
    let mut after: Vec<Option<Decisiones>> = vec![None; axes.len()];
    for pass in 0..2 {
        let before = best.clone();
        for (i, a) in axes.iter().enumerate() {
            go_on()?;
            if steps.last() != Some(&best) { steps.push(best.clone()); }
            if after[i].as_ref() == Some(&best) { continue; }
            if Instant::now() >= t.end { exhausted = true; break; }
            let name = t.label(&a.kind);
            let arms = t.arms(&a.kind, &best);
            let all: Vec<Decisiones> = arms.iter().map(|(_, d)| d.clone()).collect();
            t.build(&all)?;
            // El mismo binario con las mismas opciones no se mide dos veces.
            let mut ids = Vec::new();
            let mut ready: Vec<(String, Decisiones, Brazo)> = Vec::new();
            let mut shown = Vec::new();
            let mut big: Vec<(u64, String, Decisiones)> = Vec::new();
            for (label, d) in arms {
                let id = t.built[&compiled(&d)].as_ref().map(|(_, h)| (h.clone(), t.chosen(&d)));
                if id.is_some() && ids.contains(&id) { shown.push(format!("{label}: igual")); continue; }
                // Lo mejor hasta ahora ya se comprobó, salvo que no quepa en memoria.
                // Con `runs`, medirla ya la comprueba.
                let known = fits && d == best || carga.runs.is_some();
                match if known { Ok(()) } else { t.check(&bench, &d) } {
                    Ok(()) => { ids.push(id); let arm = t.arm(&d).unwrap(); ready.push((label, d, arm)); }
                    Err(Fallo::No(why)) => shown.push(format!("{label}: {why}")),
                    Err(Fallo::Grande(rss, why)) => { ids.push(id); shown.push(format!("{label}: {why}")); big.push((rss, label, d)); }
                }
            }
            if ready.len() < 2 {
                if let [(l, d, _)] = &ready[..] {
                    if *d != best { best = d.clone(); shown.push(format!("{l}: cabe")); }
                    fits = true;
                } else if let Some((rss, l, d)) = big.iter().min_by_key(|b| b.0) && let Some((now, ..)) = big.iter().find(|b| b.2 == best) && (*rss as f64) < *now as f64 * (1.0 - MIN_GAIN) {
                    // Ninguna cabe todavía: la que menos ocupa puede caber con otra decisión.
                    best = d.clone();
                    shown.push(format!("{l}: la que menos ocupa"));
                }
                t.note(format!("{name}: {}", if shown.is_empty() { "nada que elegir".into() } else { shown.join(", ") }));
                continue;
            }
            let left = t.end.saturating_duration_since(Instant::now()) / (axes.len() - i) as u32;
            let round = lap(&search).as_secs_f64() * ready.len() as f64;
            let rounds = ((left.as_secs_f64() / round.max(1e-6)) as usize).saturating_sub(1).clamp(*screen.start(), *screen.end());
            if t.end.saturating_duration_since(Instant::now()).as_secs_f64() < round * (rounds + warm) as f64 { exhausted = true; break; }
            let refs: Vec<&Brazo> = ready.iter().map(|(_, _, a)| a).collect();
            let tomas = bench.compare(&refs, &search, rounds, &t.reference)?;
            let rank = bench.ranking(&tomas, &search, rounds);
            let current = rank[0].ok_or_else(|| Error::other("la referencia ha dejado de funcionar"))?;
            let guards = bench.guards(&tomas, &search, rounds);
            let by_case = bench.by_case(&tomas, &search, rounds);
            let over: Vec<Option<u64>> = tomas.iter().map(|x| x.as_ref().map(|x| peak(x)).filter(|&rss| o.memory.is_some_and(|l| rss > l))).collect();
            // Si la primera se pasa, cualquiera que quepa es mejor.
            let mut pick = if over[0].is_none() { 0 } else { (1..ready.len()).filter(|&k| over[k].is_none() && rank[k].is_some()).min_by(|&a, &b| rank[a].unwrap().total_cmp(&rank[b].unwrap())).unwrap_or(0) };
            fits = over[pick].is_none();
            for (k, (label, _, _)) in ready.iter().enumerate() {
                let slower = search.iter().zip(&by_case[k]).zip(&spent_by_case).find(|((_, r), s)| *r * *s > MAX_CASE).filter(|_| k > 0);
                match rank[k] {
                    None => shown.push(format!("{label}: {}", bench.why[k])),
                    Some(r) if let Some(rss) = over[k] => shown.push(format!("{label}: {:.3}, pero llega a {}", r / current, mib(rss))),
                    Some(r) if let Some(((&c, by), _)) = slower => {
                        shown.push(format!("{label}: {:.3}, pero «{}», {by:.3}", r / current, carga.cases[c].name));
                    }
                    Some(r) if spent * guards[k] > MAX_GUARD && k > 0 => {
                        shown.push(format!("{label}: {:.3}, pero el tiempo, {:.3}", r / current, guards[k]));
                    }
                    Some(r) => {
                        shown.push(format!("{label}: {:.3}", r / current));
                        if fits && r < rank[pick].unwrap() && r < current * (1.0 - MIN_GAIN) { pick = k; }
                    }
                }
            }
            let mut chosen = (ready[pick].1.clone(), vec![pick; search.len()], guards[pick], ready[pick].0.clone());
            // Un nivel se aparta del mejor valor para todos solo si ahí gana: así la tabla no lleva tramos que dan igual,
            // ni guarda los que ganaban antes de otra decisión.
            if let Eje::Opcion(o) = a.kind && carga.options[o].by_level && over[0].is_none() {
                let mut guard = f64::NEG_INFINITY;
                let fine = |k: usize| k == 0 || over[k].is_none() && rank[k].is_some() && spent * guards[k] <= MAX_GUARD && by_case[k].iter().zip(&spent_by_case).all(|(r, s)| r * s <= MAX_CASE);
                let common = (0..ready.len()).filter(|&k| fine(k) && !t.chosen(&ready[k].1)[&carga.options[o].name][0].contains(':'))
                    .min_by(|&a, &b| rank[a].unwrap().total_cmp(&rank[b].unwrap())).unwrap_or(pick);
                let (d, picks, told) = t.per_level(o, &ready, &search, |here| {
                    let cases: Vec<usize> = here.iter().map(|&j| search[j]).collect();
                    let part: Vec<_> = tomas.iter().map(|x| x.as_ref().map(|x| here.iter().map(|&j| x[j].clone()).collect::<Vec<_>>())).collect();
                    let (rank, guards) = (bench.ranking(&part, &cases, rounds), bench.guards(&part, &cases, rounds));
                    let better = |&k: &usize| over[k].is_none() && spent * guards[k] <= MAX_GUARD && here.iter().all(|&j| by_case[k][j] * spent_by_case[j] <= MAX_CASE)
                        && rank[k].is_some_and(|r| r < rank[common].unwrap() * (1.0 - MIN_GAIN));
                    let k = (0..ready.len()).filter(better).min_by(|&a, &b| rank[a].unwrap().total_cmp(&rank[b].unwrap())).unwrap_or(common);
                    guard = guard.max(guards[k]);
                    k
                });
                // Una tabla nueva no se ha ejecutado: puede que el programa no la entienda, o que juntos no quepan.
                let known = ready.iter().any(|(_, seen, _)| *seen == d);
                let text = t.chosen(&d)[&carga.options[o].name].join(" ");
                match if known { Ok(()) } else { t.check(&bench, &d) } {
                    Ok(()) => chosen = (d, picks, guard, format!("{text} ({told})")),
                    Err(Fallo::No(why) | Fallo::Grande(_, why)) => shown.push(format!("{text}: {why}")),
                }
            }
            let (d, picks, guard, text) = chosen;
            best = d;
            spent *= guard;
            for (j, s) in spent_by_case.iter_mut().enumerate() { *s *= by_case[picks[j]][j]; }
            t.note(format!("{name}: {} → {text}", shown.join(", ")));
            after[i] = Some(best.clone());
        }
        if exhausted || best == before || pass == 1 || axes.len() < 2 { break; }
    }
    if exhausted { t.note("se acabó el tiempo de búsqueda: quedan combinaciones sin probar".into()); }

    // Lo que no aporta se quita: un perfil corto depende menos de esta carga.
    let removable: Vec<(usize, String)> = best.names().into_iter().enumerate().filter(|(i, _)| t.without(&best, *i) != best).collect();
    if removable.len() > 1 && !over_memory {
        let arms: Vec<Decisiones> = std::iter::once(best.clone()).chain(removable.iter().map(|(i, _)| t.without(&best, *i))).collect();
        let rounds = carga.runs.unwrap_or(*SCREEN.start() + 2);
        if deadline.saturating_duration_since(Instant::now()) > validation + lap(&search) * (arms.len() * (rounds + warm)) as u32 {
            t.build(&arms)?;
            let ready: Vec<Brazo> = arms.iter().filter_map(|d| t.arm(d)).collect();
            if ready.len() == arms.len() {
                let tomas = bench.compare(&ready.iter().collect::<Vec<_>>(), &search, rounds, &t.reference)?;
                let rank = bench.ranking(&tomas, &search, rounds);
                let whole = rank[0].unwrap();
                let mut useless = Vec::new();
                let shown: Vec<String> = removable.iter().zip(&rank[1..]).map(|((i, n), r)| match r {
                    Some(r) => { if *r < whole * 1.01 { useless.push(*i); } format!("sin «{n}» {:.3}", r / whole) }
                    None => format!("sin «{n}» falla"),
                }).collect();
                t.note(format!("cuánto aporta cada una: {}", shown.join(", ")));
                // De atrás adelante, para que los números sigan valiendo. Si sobran todas, no se quita ninguna: van juntas.
                if useless.len() < removable.len() {
                    for i in useless.into_iter().rev() { best = t.without(&best, i); }
                }
                t.build(std::slice::from_ref(&best))?;
            }
        }
    }

    let mut p = Perfil::new(o.threads, &t.source, o.objective, base.clone())?;
    say("\nValidación en el programa completo:");
    // La búsqueda mide poco y puede pasarse de lista. Si la elegida no lo demuestra, se prueba lo que
    // llevaba justo antes. Más intentos acabarían aceptando a alguna por casualidad.
    steps.retain(|d| *d != best && *d != base);
    let tries: Vec<Decisiones> = (best != base).then_some(best).into_iter().chain(steps.pop()).collect();
    let mut verdict = if exhausted { "no ha dado tiempo a probarlo todo, y lo probado no mejora la referencia. Con más --budget se sigue" } else { "ninguna decisión mejora la referencia" }.to_string();
    for (i, d) in tries.iter().enumerate() {
        let left = deadline.saturating_duration_since(Instant::now());
        if i > 0 {
            if left < validation {
                t.note(format!("no da tiempo a validar lo anterior, {}: con más --budget se hace", d.names().join(", ")));
                break;
            }
            t.note(format!("se prueba lo anterior: {}", d.names().join(", ")));
        }
        t.build(std::slice::from_ref(d))?;
        let n = ((left.as_secs_f64() * 0.9 / ((tries.len() - i) as f64 * lap(&every).as_secs_f64() * 9.0).max(1e-6)) as usize).saturating_sub(1).clamp(*samples.start(), *samples.end());
        let seen = t.validate(&mut bench, &base_arm, d, n)?;
        let good;
        (good, verdict) = if o.memory.is_some_and(|l| seen.rss > l) {
            (false, format!("no se acepta: llega a ocupar {}", mib(seen.rss)))
        } else if over_memory {
            (true, format!("se acepta: la referencia no cabía en el límite de memoria{}", seen.worse.map_or(String::new(), |c| format!(", aunque «{}» va más lento", carga.cases[c].name))))
        } else if let Some(c) = seen.worse {
            let c = &carga.cases[c];
            (false, format!("no se acepta: empeora «{}»{}", c.name, if c.holdout { ", que la búsqueda no ha visto. Si es parte de la carga, quítale holdout" } else { "" }))
        } else if seen.rounds.wins() {
            (true, "se acepta: gana en las tres rondas".into())
        } else {
            (false, if seen.rounds.0.iter().all(|r| r[2] <= r[0] * 0.95) { "no se acepta: empeora el control más de un 2 %" } else { "no se acepta: no gana un 5 % en las tres rondas" }.into())
        };
        p.rounds = Some(seen.rounds);
        if good {
            p.over_memory = over_memory;
            p.decisions = d.clone();
            break;
        }
        if i + 1 < tries.len() { t.note(verdict.clone()); }
    }
    if p.decisions == base {
        p.decisions = Decisiones::default();
    }
    if over_memory && p.decisions == Decisiones::default() {
        t.note("ninguna versión cabe en el límite de memoria".into());
    }
    say(format!("  {verdict}"));
    p.notes = seen.into_iter().chain(t.log.iter().cloned()).chain([verdict, format!("carga {}, {:.0} s", carga.fingerprint, start.elapsed().as_secs_f64())]).collect();
    let output = o.output.unwrap();
    fs::write(output, p.text())?;
    if p.decisions == Decisiones::default() {
        say(format!("\nSe queda como está. {output} no decide nada: compila como hasta ahora, con --threads={}{}, que es lo que se ha medido.", o.threads, if t.always_auto() { " --target=auto" } else { "" }));
        return Ok(());
    }
    say("\nDecisiones:");
    for n in p.decisions.names() { say(format!("  {n}")); }
    let how = if is_program { "build-exe" } else { "build-lib" };
    say(format!("\nPara usarlas: osirc {how} --threads={} --cpu-profile={output}{} {}", o.threads, o.recipes.map_or(String::new(), |r| format!(" --recipes={r}")), o.source));
    if !p.decisions.options.is_empty() {
        let v: Vec<String> = p.decisions.options.iter().map(|(n, (_, v))| format!("{n} = {}", shown(v))).collect();
        say(format!("y ejecuta el programa con {}: eso no lo puede poner el compilador", v.join(", ")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_counts_go_down_without_repeats() {
        assert_eq!(fewer(8), [4, 2, 1]);
        assert_eq!(fewer(4), [2, 1]);
        assert_eq!(fewer(3), [2, 1]);
        assert_eq!(fewer(2), [1]);
        assert!(fewer(1).is_empty());
    }

    #[test]
    fn a_table_says_the_value_of_each_level() {
        let table = |v: &[(u32, &str)]| by_level(&v.iter().map(|(n, v)| (*n, v.to_string())).collect::<Vec<_>>());
        for (levels, text) in [
            (&[(1, "5"), (4, "5"), (8, "3")][..], "4:5,3"),
            (&[(1, "7"), (2, "5"), (4, "3"), (8, "5")], "1:7,2:5,4:3,5"),
            (&[(1, "3"), (8, "3")], "3"),
            (&[(1, "-1"), (255, "x y")], "1:-1,x y"),
        ] {
            assert_eq!(table(levels), text);
            assert!(levels.iter().all(|(n, v)| at_level(text, *n) == *v), "{text}");
        }
        // Entre dos niveles medidos, y por encima del último, lo del siguiente.
        assert_eq!([2, 4, 5, 200].map(|n| at_level("1:7,4:5,3", n)), ["5", "5", "3", "3"]);
    }

    #[test]
    fn program_options_do_not_change_the_binary() {
        let mut d = Decisiones { threads: Some(2), ..Default::default() };
        let c = compiled(&d);
        d.options.insert("k".into(), (1, vec!["-T1".into()]));
        assert_eq!(compiled(&d), c);
        assert_ne!(compiled(&d), d);
    }
}
