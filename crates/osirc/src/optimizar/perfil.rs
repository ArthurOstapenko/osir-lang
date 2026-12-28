//! El perfil de un programa entero: las decisiones que ganaron y las medidas que lo demuestran.
//! Compilar con él equivale a escribir esas decisiones a mano; sin él no cambia nada.

use super::Objetivo;
use osir_opt::graph_space::Resources;
use crate::tune::signature;
use crate::tune_constants::Choices;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Error, Result};

pub const MAGIC: &str = "osir-program-v1 ";
const MAX_BYTES: usize = 1 << 20;

/// Lo que se decide para el programa entero. Lo que no está, como en el fuente.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Decisiones {
    pub threads: Option<u32>,
    pub auto_target: bool,
    pub fuse_loops: Option<String>,
    pub resources: Resources,
    pub constants: Choices,
    /// Grafo → cuál de sus `algorithms`, o `default`. Van todos, también los que se quedan como
    /// salieron del concurso de la compilación: así no se repite.
    pub graphs: BTreeMap<String, String>,
    /// reuse(last,L), por hilo, solo para contracciones que marcó el parser.
    pub cache: BTreeMap<String, u64>,
    pub prefix: BTreeMap<String, u64>,
    pub variants: BTreeMap<String, usize>,
    pub function_threads: BTreeMap<String, u32>,
    /// Función → perfil de `tune-cpu` con los tamaños observados.
    pub kernels: BTreeMap<String, String>,
    /// Opción de la carga → (posición, argumentos). No es del compilador: se dice cómo ejecutar.
    pub options: BTreeMap<String, (usize, Vec<String>)>,
}

pub fn contrato(m: &osir_core::Module, name: &str) -> Option<[u64; 2]> {
    use osir_core::{NodeKind, TensorLayout};
    if m.schedules.contains_key(name) || m.memoized.contains_key(name) { return None; }
    let [id] = m.region(m.find_function(name)?.body).nodes[..] else { return None };
    let NodeKind::ParFor { body, .. } = m.node(id).kind else { return None };
    let t = m.tensor_loops.get(&body)?;
    (matches!(t.layout, TensorLayout::F32 | TensorLayout::Panel16) && t.k.checked_mul(t.n)? <= 65536)
        .then_some([t.k, t.n])
}

/// La entrada y la salida avanzan el mismo número de elementos por fila.
/// Los parámetros se comparan completos antes de consultar el prefijo.
pub fn filas(m: &osir_core::Module, name: &str) -> Option<(u64, Vec<u64>)> {
    if m.schedules.contains_key(name) || m.memoized.contains_key(name) { return None; }
    m.independent_graphs.get(name).cloned().or_else(|| {
        let [k, n] = contrato(m, name)?;
        (k > 0 && k == n).then(|| (k, vec![k*n]))
    })
}

impl Decisiones {
    pub fn aplica_cache(&self, m: &mut osir_core::Module) -> std::result::Result<(), String> {
        for (f, &limit) in &self.prefix {
            let Some((width, params)) = filas(m, f).filter(|(width, _)| !self.auto_target
                && (*width..=65536).contains(&limit) && !self.cache.contains_key(f)
                && !self.kernels.contains_key(f)) else {
                return Err(format!("«{f}» no admite reuse(prefix,{limit}) en este perfil"));
            };
            let total = params.iter().sum::<u64>();
            m.schedules.insert(f.clone(), osir_core::Schedule {
                row_cache: Some((osir_core::RowCache::CheckedPrefix, limit, width)),
                row_parameter_limit: (total > 0).then_some(total),
                row_parameters: params,
                ..Default::default()
            });
        }
        for (f, &limit) in &self.cache {
            let Some([k, n]) = contrato(m, f).filter(|[k, n]| !self.auto_target && (*k * *n..=65536).contains(&limit)) else {
                return Err(format!("«{f}» no admite reuse(last,{limit}) en este perfil"));
            };
            m.memoized.insert(f.clone(), [k,n,limit]);
        }
        if self.resources != Resources::Original && (self.auto_target || !Resources::candidates(m).contains(&self.resources)) {
            return Err("el perfil de recursos no se aplica a este programa en este destino".into());
        }
        Ok(())
    }

    /// Una línea por decisión, para el informe y para quitarlas de una en una.
    pub fn names(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(t) = self.threads {
            out.push(format!("--threads={t}"));
        }
        if self.auto_target {
            out.push("--target=auto".into());
        }
        if let Some(f) = &self.fuse_loops {
            out.push(format!("--fuse-loops={f}"));
        }
        if self.resources != Resources::Original {
            out.push(format!("graph-space: {}", self.resources.name()));
        }
        out.extend(self.constants.iter().map(|(n, v)| format!("{n} = {v}")));
        out.extend(self.graphs.iter().map(|(g, v)| format!("{g}: algoritmo {v}")));
        out.extend(self.prefix.iter().map(|(f, k)| format!("{f}: reuse(prefix,{k})")));
        out.extend(self.cache.iter().map(|(f, k)| format!("{f}: reuse(last,{k})")));
        out.extend(self.variants.iter().map(|(f, k)| format!("{f}: rama {k}")));
        out.extend(self.function_threads.iter().map(|(f, t)| format!("{f}: {t} {}", if *t == 1 { "hilo" } else { "hilos" })));
        out.extend(self.kernels.keys().map(|f| format!("{f}: ajuste por tamaño")));
        out.extend(self.options.iter().map(|(o, (_, v))| format!("{o}: {}", shown(v))));
        out
    }

    /// Si el módulo tiene todo lo que se decide. La huella ya dice que es el mismo programa: esto
    /// solo falla con un perfil retocado a mano.
    pub fn fits(&self, m: &osir_core::Module) -> std::result::Result<(), String> {
        for (name, v) in &self.constants {
            if !m.tuned_constants.iter().any(|c| c.name == *name && c.values.iter().any(|x| x.to_string() == *v)) {
                return Err(format!("{name} = {v} no está en ningún autotune(...) del programa"));
            }
        }
        for (g, v) in &self.graphs {
            if v != crate::tune_graph::DEFAULT_GRAPH && !m.schedules.get(g).is_some_and(|s| s.algorithms.contains(v)) {
                return Err(format!("{v} no está en ningún autotune(algorithms(...)) de {g}"));
            }
        }
        for f in self.variants.keys().chain(self.function_threads.keys()).chain(self.kernels.keys()) {
            if m.find_function(f).is_none() {
                return Err(format!("no hay ninguna función «{f}»"));
            }
        }
        Ok(())
    }

    /// Las mismas sin la que ocupa el lugar `i` de [`Self::names`].
    pub fn without(&self, i: usize) -> Self {
        let mut d = self.clone();
        let mut k = 0;
        let mut hit = |here: usize| {
            let at = (k..k + here).contains(&i).then(|| i - k);
            k += here;
            at
        };
        if hit(usize::from(d.threads.is_some())).is_some() { d.threads = None; }
        if hit(usize::from(d.auto_target)).is_some() { d.auto_target = false; }
        if hit(usize::from(d.fuse_loops.is_some())).is_some() { d.fuse_loops = None; }
        if hit(usize::from(d.resources != Resources::Original)).is_some() { d.resources = Resources::Original; }
        macro_rules! quitar { ($($m:ident),*) => { $(
            if let Some(j) = hit(d.$m.len()) && let Some(key) = d.$m.keys().nth(j).cloned() { d.$m.remove(&key); }
        )* } }
        quitar!(constants, graphs, prefix, cache, variants, function_threads, kernels, options);
        d
    }
}

pub fn shown(args: &[String]) -> String {
    if args.is_empty() { "(nada)".into() } else { args.join(" ") }
}

/// Las tres rondas de validación: (objetivo, control) de la referencia y de la candidata. El control es el de las tres juntas.
#[derive(Clone, Debug, PartialEq)]
pub struct Rondas(pub [[f64; 4]; 3]);

impl Rondas {
    /// Un 5 % mejor en el objetivo, en las tres, y como mucho un 2 % peor en el control.
    pub fn wins(&self) -> bool {
        self.0.iter().all(|[b, bg, c, cg]| *c <= b * 0.95 && *cg <= bg * 1.02)
    }

    /// Lo que queda del objetivo, sumando las tres.
    pub fn ratio(&self) -> f64 {
        self.0.iter().map(|r| r[2]).sum::<f64>() / self.0.iter().map(|r| r[0]).sum::<f64>()
    }
}

/// Un perfil leído, sin comprobar aún a qué equipo y programa pertenece.
#[derive(Clone, Debug, PartialEq)]
pub struct Perfil {
    pub key: String,
    pub threads: u32,
    pub objective: Objetivo,
    pub rounds: Option<Rondas>,
    /// La referencia no cabía en el límite de memoria: basta con caber.
    pub over_memory: bool,
    pub decisions: Decisiones,
    pub notes: Vec<String>,
}

pub fn source_key(src: &str, recipes: &str) -> String {
    format!("{:x}", Sha256::new().chain_update(src).chain_update([0]).chain_update(recipes).finalize())
}

fn full_key(threads: u32, source: &str) -> Result<String> {
    let mut key = format!("{} source={source}", signature(MAGIC.trim_end(), threads)?);
    for flag in ["OSIR_METAL_CORTAS", "OSIR_METAL_ACUMULA"] {
        if std::env::var(flag).as_deref() == Ok("0") {
            key.push_str(&format!(" {flag}=0"));
        }
    }
    Ok(key)
}

fn encode(args: &[String]) -> String {
    args.iter().map(|a| a.bytes().map(|b| format!("{b:02x}")).collect::<String>()).map(|h| format!("x{h}")).collect::<Vec<_>>().join(" ")
}

fn decode(words: &[&str]) -> Option<Vec<String>> {
    words.iter().map(|w| {
        let h = w.strip_prefix('x').filter(|h| h.is_ascii() && h.len().is_multiple_of(2))?;
        let bytes = (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).ok()).collect::<Option<Vec<u8>>>()?;
        String::from_utf8(bytes).ok()
    }).collect()
}

impl Perfil {
    pub fn new(threads: u32, source: &str, objective: Objetivo, decisions: Decisiones) -> Result<Self> {
        Ok(Self { key: full_key(threads, source)?, threads, objective, rounds: None, over_memory: false, decisions, notes: vec![] })
    }

    pub fn text(&self) -> String {
        let d = &self.decisions;
        let mut out = format!("{}\nobjective {}{}\n", self.key, self.objective.name(), if self.over_memory { " over-memory" } else { "" });
        if let Some(r) = &self.rounds {
            let all: Vec<String> = r.0.iter().flatten().map(|v| format!("{v:e}")).collect();
            out.push_str(&format!("measures {}\n", all.join(" ")));
        }
        for n in &self.notes {
            out.push_str(&format!("# {}\n", n.replace('\n', " ")));
        }
        if let Some(t) = d.threads { out.push_str(&format!("threads {t}\n")); }
        if d.auto_target { out.push_str("target auto\n"); }
        if let Some(f) = &d.fuse_loops { out.push_str(&format!("fuse-loops {f}\n")); }
        if d.resources != Resources::Original { out.push_str(&format!("graph-resources {}\n", d.resources.name())); }
        for (n, v) in &d.constants { out.push_str(&format!("constant {n} {v}\n")); }
        for (g, v) in &d.graphs { out.push_str(&format!("graph {g} {v}\n")); }
        for (f, k) in &d.prefix { out.push_str(&format!("prefix {f} {k}\n")); }
        for (f, k) in &d.cache { out.push_str(&format!("cache {f} {k}\n")); }
        for (f, k) in &d.variants { out.push_str(&format!("variant {f} {k}\n")); }
        for (f, t) in &d.function_threads { out.push_str(&format!("function-threads {f} {t}\n")); }
        for (o, (i, v)) in &d.options { out.push_str(format!("option {o} {i} {}", encode(v)).trim_end()); out.push('\n'); }
        for (f, text) in &d.kernels {
            out.push_str(&format!("kernel {f} {}\n", text.lines().count()));
            for l in text.lines() { out.push_str(l); out.push('\n'); }
        }
        out
    }

    /// Lo que `osirc plan` cuenta de un perfil aceptado.
    pub fn explain(&self, d: &Decisiones) -> String {
        let mut out = format!("#\n# Perfil de osirc optimize: objetivo {}, medido con --threads={}\n", self.objective.name(), self.threads);
        if let Some(r) = &self.rounds {
            out.push_str(&format!("#   el programa entero, {:.3} de la referencia\n", r.ratio()));
        }
        if d.names().is_empty() {
            out.push_str("#   no decide nada: ninguna versión demostró que mejora\n");
        }
        for n in d.names() { out.push_str(&format!("#   {n}\n")); }
        for n in &self.notes { out.push_str(&format!("#     {n}\n")); }
        out
    }

    pub fn parse(text: &str) -> Result<Self> {
        let bad = |l: &str| Error::other(format!("línea incorrecta en el perfil: {l}"));
        if text.len() > MAX_BYTES {
            return Err(Error::other("perfil demasiado grande"));
        }
        let mut lines = text.lines();
        let key = lines.next().unwrap_or_default().to_string();
        let threads = key.split(' ').find_map(|w| w.strip_prefix("threads=")).and_then(|t| t.parse().ok()).filter(|t| (1..=64).contains(t)).ok_or_else(|| bad(&key))?;
        let head = lines.next().unwrap_or_default();
        let (objective, over_memory) = match head.split(' ').collect::<Vec<_>>()[..] {
            ["objective", o] => (Objetivo::parse(o), false),
            ["objective", o, "over-memory"] => (Objetivo::parse(o), true),
            _ => (None, false),
        };
        let mut p = Self { key, threads, objective: objective.ok_or_else(|| bad(head))?, rounds: None, over_memory, decisions: Decisiones::default(), notes: vec![] };
        let d = &mut p.decisions;
        while let Some(line) = lines.next() {
            if let Some(n) = line.strip_prefix("# ") {
                p.notes.push(n.to_string());
                continue;
            }
            let w: Vec<&str> = line.split(' ').collect();
            let fresh = match w[..] {
                ["measures", ref v @ ..] if v.len() == 12 && p.rounds.is_none() => {
                    let v = v.iter().map(|x| x.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0)).collect::<Option<Vec<_>>>().ok_or_else(|| bad(line))?;
                    p.rounds = Some(Rondas(std::array::from_fn(|r| std::array::from_fn(|k| v[4 * r + k]))));
                    true
                }
                ["threads", t] => d.threads.replace(t.parse().ok().filter(|t| (1..=threads).contains(t)).ok_or_else(|| bad(line))?).is_none(),
                ["target", "auto"] => !std::mem::replace(&mut d.auto_target, true),
                ["fuse-loops", m @ ("1to1" | "safe" | "auto")] => d.fuse_loops.replace((*m).into()).is_none(),
                ["graph-resources", name] if d.resources == Resources::Original => {
                    d.resources = [Resources::Buffers, Resources::Tile, Resources::Both]
                        .into_iter().find(|r| r.name() == name).ok_or_else(|| bad(line))?;
                    true
                }
                ["constant", n, v] => d.constants.insert(n.into(), v.parse::<u64>().map_err(|_| bad(line))?.to_string()).is_none(),
                ["graph", g, v] => d.graphs.insert(g.into(), v.into()).is_none(),
                ["prefix", f, k] => d.prefix.insert(f.into(), k.parse().ok().filter(|k| (1..=65536).contains(k)).ok_or_else(|| bad(line))?).is_none(),
                ["cache", f, k] => d.cache.insert(f.into(), k.parse().ok().filter(|k| (1..=65536).contains(k)).ok_or_else(|| bad(line))?).is_none(),
                ["variant", f, k] => d.variants.insert(f.into(), k.parse().map_err(|_| bad(line))?).is_none(),
                ["function-threads", f, t] => d.function_threads.insert(f.into(), t.parse().ok().filter(|t| (1..=threads).contains(t)).ok_or_else(|| bad(line))?).is_none(),
                ["option", o, i, ref v @ ..] => d.options.insert(o.into(), (i.parse().map_err(|_| bad(line))?, decode(v).ok_or_else(|| bad(line))?)).is_none(),
                ["kernel", f, n] => {
                    let n: usize = n.parse().ok().filter(|n| (2..=4096).contains(n)).ok_or_else(|| bad(line))?;
                    let body: Vec<&str> = lines.by_ref().take(n).collect();
                    if body.len() != n { return Err(bad(line)); }
                    d.kernels.insert(f.into(), body.join("\n") + "\n").is_none()
                }
                _ => false,
            };
            if !fresh { return Err(bad(line)); }
        }
        Ok(p)
    }

    /// Lo que hay que aplicar, si el perfil es de este equipo, compilador y programa y sus medidas
    /// demuestran la mejora.
    pub fn accepted(&self, threads: Option<u32>, source: &str) -> Result<Decisiones> {
        if threads.is_some_and(|t| t != self.threads) {
            return Err(Error::other(format!("se midió con --threads={}", self.threads)));
        }
        if self.key != full_key(self.threads, source)? {
            return Err(Error::other("han cambiado el programa, la CPU, los hilos o el compilador"));
        }
        let proven = self.over_memory || self.rounds.as_ref().is_some_and(Rondas::wins);
        Ok(if proven { self.decisions.clone() } else { Decisiones::default() })
    }
}

/// `None` si el fichero no es un perfil de programa.
pub fn open(path: &str) -> Option<Result<Perfil>> {
    let text = std::fs::read(path).ok()?;
    text.starts_with(MAGIC.as_bytes()).then(|| String::from_utf8(text).map_err(Error::other).and_then(|t| Perfil::parse(&t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Perfil {
        Perfil {
            key: format!("{MAGIC}cpu threads=8 build=1 source=2"),
            threads: 8,
            objective: Objetivo::Latencia,
            rounds: Some(Rondas([[100.0, 110.0, 80.0, 111.0]; 3])),
            over_memory: false,
            decisions: Decisiones {
                threads: Some(4),
                auto_target: true,
                fuse_loops: None,
                resources: Resources::Original,
                constants: BTreeMap::from([("main.B".into(), "7".into())]),
                graphs: BTreeMap::from([("p".into(), "default".into())]),
                prefix: BTreeMap::new(),
                cache: BTreeMap::new(),
                variants: BTreeMap::from([("f".into(), 1)]),
                function_threads: BTreeMap::from([("g".into(), 1)]),
                kernels: BTreeMap::from([("k".into(), "k\nclave\n8 8 0 1\n".into())]),
                options: BTreeMap::from([("nada".into(), (1, vec![])), ("raro".into(), (2, vec!["a b".into(), String::new()]))]),
            },
            notes: vec!["una nota".into()],
        }
    }

    #[test]
    fn a_profile_survives_the_round_trip() {
        let p = sample();
        assert_eq!(Perfil::parse(&p.text()).unwrap(), p);
        assert_eq!(p.decisions.names().len(), 9);
        for i in 0..9 {
            let less = p.decisions.without(i);
            let mut names = p.decisions.names();
            names.remove(i);
            assert_eq!(less.names(), names);
        }
    }

    #[test]
    fn graph_resources_round_trip_and_reject_unknown_or_duplicate_values() {
        for r in [Resources::Tile, Resources::Buffers, Resources::Both] {
            let mut p = sample();
            p.decisions.resources = r;
            let text = p.text();
            assert_eq!(Perfil::parse(&text).unwrap(), p);
            assert!(Perfil::parse(&format!("{text}graph-resources buffers\n")).is_err());
            assert!(Perfil::parse(&text.replace("graph-resources ", "graph-resources not-")).is_err());
            assert_eq!(p.decisions.without(2), sample().decisions);
            assert!(p.explain(&p.decisions).contains(r.name()));
        }
    }

    #[test]
    fn damaged_or_unproven_profiles_decide_nothing() {
        let good = sample().text();
        for (from, to) in [("threads 4", "threads 9"), ("variant f 1", "variant f x"), ("constant main.B 7", "constant main.B 7\nconstant main.B 8"),
            ("kernel k 3", "kernel k 9"), ("8e1", "NaN"), ("objective latency", "objective suerte"), ("target auto", "target luna")] {
            assert!(good.contains(from), "{from}");
            assert!(Perfil::parse(&good.replacen(from, to, 1)).is_err(), "{to}");
        }
        // Lo mismo con medidas diminutas: un cliente puede dar bytes por segundo.
        let tiny = Perfil { rounds: Some(Rondas([[2.5e-10, 1.0, 1.0e-10, 1.0]; 3])), ..sample() };
        assert_eq!(Perfil::parse(&tiny.text()).unwrap(), tiny);
        assert!(Rondas([[100.0, 110.0, 95.0, 112.0]; 3]).wins());
        assert!(!Rondas([[100.0, 110.0, 80.0, 111.0], [100.0, 110.0, 96.0, 111.0], [100.0, 110.0, 80.0, 111.0]]).wins());
        assert!(!Rondas([[100.0, 110.0, 80.0, 113.0]; 3]).wins());
    }
}

#[cfg(test)]
#[test]
fn cache_acotada_solo_en_contracciones_sin_politica() {
    let texto = "module cache v1\ntensor f = contract_tensor(specialize(2, 4), f32)\n";
    let mut m = osir_core::parse_module(texto).unwrap();
    assert_eq!(contrato(&m, "f"), Some([2,4]));
    let mut d = Decisiones::default();
    d.cache.insert("f".into(), 7);
    assert!(d.aplica_cache(&mut m).is_err());
    d.cache.insert("f".into(), 8);
    assert_eq!(d.without(0), Decisiones::default());
    d.aplica_cache(&mut m).unwrap();
    assert_eq!(m.memoized["f"], [2,4,8]);
    assert!(d.aplica_cache(&mut m).is_err());
}

#[test]
fn prefijo_solo_con_filas_independientes_y_sin_otras_politicas() {
    let parse = |src: &str| osir_core::parse_module(&format!("module p v1\n{src}\n")).unwrap();
    let mut m = parse("tensor l = contract_tensor(specialize(2,2), f32)\npipeline f = graph(2) { z = l(x) y = relu(z) output(y) }");
    assert_eq!(filas(&m, "f"), Some((2, vec![4])));
    assert_eq!(filas(&parse("tensor f = contract_tensor(specialize(2,4), f32)"), "f"), None);
    assert_eq!(filas(&parse("pipeline f = graph(2) { y = attention(x,x,x) output(y) }"), "f"), None);
    assert_eq!(filas(&parse("schedule s { reuse(prefix,32) }\npipeline f using s = graph(2) { y = relu(x) output(y) }"), "f"), None);
    let mut d = Decisiones::default();
    for cap in [1, 65537] {
        d.prefix.insert("f".into(), cap);
        assert!(d.aplica_cache(&mut m).is_err());
    }
    d.prefix.insert("f".into(), 32);
    d.auto_target = true;
    assert!(d.aplica_cache(&mut m).is_err());
    d.auto_target = false;
    d.cache.insert("f".into(), 32);
    assert!(d.aplica_cache(&mut m).is_err());
    d.cache.clear();
    assert_eq!(d.without(0), Decisiones::default());
    d.aplica_cache(&mut m).unwrap();
    assert_eq!(m.schedules["f"].row_parameters, [4]);
    assert!(d.aplica_cache(&mut m).is_err());
}
