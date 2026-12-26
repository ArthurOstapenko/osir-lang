//! Calibra las constantes `autotune(...)` de las plantillas con una función de banco del
//! propio programa. El autor da los valores: el perfil solo elige entre ellos.
use crate::tune::{Scratch, signature, stable_improvement};
use osir_core::{Module, TunedConstant, TypeExpr};
use std::collections::BTreeMap;
use std::io::{Error, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

pub const MAGIC: &str = "osir-constants-v1 ";
const ROUNDS: usize = 15;
const FINAL: usize = 31;
/// Bibliotecas que se compilan a la vez.
const JOBS: usize = 4;

pub type Choices = BTreeMap<String, String>;

fn key(threads: u32) -> Result<String> {
    signature(MAGIC.trim_end(), threads)
}

fn write(threads: u32, measures: &str, choices: &Choices) -> Result<String> {
    let mut text = format!("{}\nmedidas {measures}\n", key(threads)?);
    for (name, value) in choices {
        text.push_str(&format!("{name} {value}\n"));
    }
    Ok(text)
}

/// Lo que elige un perfil para las constantes de este módulo. Un perfil vale para todos los
/// programas que llevan la misma plantilla, así que se saltan los nombres que aquí no están.
fn read(text: &str, key: &str, constants: &[TunedConstant]) -> Result<Choices> {
    let mut lines = text.lines();
    if lines.next() != Some(key) {
        return Err(Error::other("CPU, threads or compiler changed"));
    }
    let measures = lines
        .next()
        .and_then(|l| l.strip_prefix("medidas "))
        .ok_or_else(|| Error::other("missing measurements"))?;
    let wins = stable_improvement(measures.split_whitespace())?;
    let mut choices = Choices::new();
    for line in lines {
        let (name, value) = line.split_once(' ').ok_or_else(|| Error::other("invalid constant"))?;
        let n: u64 = value.parse().map_err(|_| Error::other("invalid constant"))?;
        if let Some(c) = constants.iter().find(|c| c.name == name)
            && (!c.values.contains(&n) || choices.insert(name.to_string(), value.to_string()).is_some())
        {
            return Err(Error::other(format!("{name}: {n} is not in its autotune list")));
        }
    }
    Ok(if wins { choices } else { Choices::new() })
}

/// `None` si el fichero no es un perfil de constantes.
pub fn load(path: &str, threads: u32, constants: &[TunedConstant]) -> Option<Result<Choices>> {
    let text = fs::read_to_string(path).ok()?;
    if !text.starts_with(MAGIC) {
        return None;
    }
    Some(if text.len() > 65536 {
        Err(Error::other("oversized constant profile"))
    } else {
        key(threads).and_then(|k| read(&text, &k, constants))
    })
}

struct Bench<'a> {
    dir: &'a Path,
    source: PathBuf,
    recipes: Option<&'a str>,
    function: &'a str,
    threads: u32,
    exe: PathBuf,
    built: BTreeMap<Choices, Option<PathBuf>>,
}

/// Lo que mide el banco de una biblioteca.
#[derive(Clone, Copy)]
struct Sample {
    result: u64,
    /// El banco hace siempre el mismo trabajo: lo que pase del mínimo lo pone el equipo.
    low: f64,
    median: f64,
    p95: f64,
}

impl Bench<'_> {
    /// Compila con `build-lib`, igual que se hará después con el perfil. `None` si el
    /// verificador o clang rechazan la candidata.
    fn build(&mut self, all: &[Choices]) -> Result<()> {
        let pending: Vec<_> = all.iter().filter(|c| !self.built.contains_key(*c)).cloned().collect();
        for group in pending.chunks(JOBS) {
            let mut children = Vec::new();
            for choices in group {
                let id = self.built.len() + children.len();
                let (profile, lib) = (self.dir.join(format!("{id}.profile")), self.dir.join(format!("{id}.lib")));
                // Una candidata aún no ha demostrado nada: las medidas son de relleno.
                fs::write(&profile, write(self.threads, &"100 100 50 50 ".repeat(3), choices)?)?;
                let mut command = Command::new(&self.exe);
                command.arg("build-lib").arg(&self.source).arg("-o").arg(&lib)
                    .arg(format!("--threads={}", self.threads))
                    .arg(format!("--cpu-profile={}", profile.display()))
                    .arg("--advice=off");
                if let Some(r) = self.recipes {
                    command.arg(format!("--recipes={r}"));
                }
                let log = fs::File::create(self.dir.join(format!("{id}.log")))?;
                children.push((choices.clone(), lib, command.stdout(log.try_clone()?).stderr(log).spawn()));
            }
            // Se espera a todas antes de mirar si alguna falló.
            let done: Vec<_> = children.into_iter().map(|(c, lib, child)| (c, lib, child.and_then(|mut c| c.wait()))).collect();
            for (choices, lib, status) in done {
                let log = fs::read_to_string(lib.with_extension("log")).unwrap_or_default();
                // Sin su perfil compilaría los valores del fuente y todas medirían lo mismo.
                if log.contains("ignoring constant profile") {
                    return Err(Error::other("osirc or clang changed while calibrating"));
                }
                self.built.insert(choices, status?.success().then_some(lib));
            }
        }
        Ok(())
    }

    /// Mide todas a la vez, por turnos. `None` si no compila, atrapa o no repite su resultado.
    fn measure(&mut self, all: &[Choices], rounds: usize) -> Result<Vec<Option<Sample>>> {
        self.build(all)?;
        let libs: Vec<_> = all.iter().map(|c| self.built[c].clone()).collect();
        let out = Command::new(self.dir.join("bench"))
            .args([rounds.to_string(), u32::from(self.threads == 1).to_string(), self.function.to_string()])
            .args(libs.iter().flatten())
            .output()?;
        if !out.status.success() {
            return Err(Error::other(format!("cannot measure `{}`: {}", self.function, out.status)));
        }
        let text = String::from_utf8(out.stdout).map_err(Error::other)?;
        let mut lines = text.lines();
        libs.iter()
            .map(|lib| {
                if lib.is_none() {
                    return Ok(None);
                }
                let invalid = || Error::other("invalid constant measurements");
                let line = lines.next().ok_or_else(invalid)?;
                if line == "x" {
                    return Ok(None);
                }
                let (result, times) = line.split_once(' ').ok_or_else(invalid)?;
                let t: Vec<f64> = times.split(' ').filter_map(|v| v.parse().ok()).collect();
                let [low, median, p95] = t[..] else { return Err(invalid()) };
                Ok(Some(Sample { result: result.parse().map_err(|_| invalid())?, low, median, p95 }))
            })
            .collect()
    }
}

/// `f<>(s: st<world>) -> (r: u64, s: st<world>)`, con o sin el token.
fn is_bench(m: &Module, name: &str) -> bool {
    let world = |t: &TypeExpr| matches!(t, TypeExpr::StateToken(r) if r == "world");
    m.find_function(name).is_some_and(|f| {
        f.params.iter().all(|(_, t)| world(t))
            && f.returns.iter().filter(|(_, t)| !world(t)).count() == 1
            && f.returns.iter().any(|(_, t)| matches!(t, TypeExpr::Int { signed: false, width: osir_core::IntWidth::W64, .. }))
    })
}

pub fn calibrate(m: &Module, source: &str, recipes: Option<&str>, function: &str, output: &str, threads: u32) -> Result<()> {
    if m.tuned_constants.is_empty() {
        return Err(Error::other("no template constant is declared with autotune(...)"));
    }
    if m.tuned_constants.len() > 64 {
        return Err(Error::other("at most 64 autotune constants"));
    }
    if !is_bench(m, function) {
        return Err(Error::other(format!("`{function}` must be `fn {function}<>(s: st<world>) -> (r: u64<wrap>, s': st<world>)`")));
    }
    let path = env::temp_dir().join(format!("osirc-constants-{}", std::process::id()));
    fs::create_dir(&path)?;
    let scratch = Scratch(path);
    let dir = &scratch.0;
    fs::write(dir.join("bench.c"), include_str!("tune_constants.c"))?;
    let built = Command::new("clang").current_dir(dir).args(["-O2", "-pthread", "bench.c", "-o", "bench"]).status()?;
    if !built.success() {
        return Err(Error::other("cannot build the constant bench"));
    }
    let mut bench = Bench {
        dir,
        source: fs::canonicalize(source)?,
        recipes,
        function,
        threads,
        exe: env::current_exe()?,
        built: BTreeMap::new(),
    };
    let initial = Choices::new();
    let reference = bench.measure(std::slice::from_ref(&initial), 1)?[0]
        .ok_or_else(|| Error::other(format!("`{function}` fails with the first value of each constant")))?
        .result;
    // Descenso por coordenadas: una constante cada vez, dos pasadas como mucho.
    let mut best = initial.clone();
    for pass in 0..2 {
        let before = best.clone();
        for c in &m.tuned_constants {
            let with = |v: u64| {
                let mut choices = best.clone();
                // El primer valor es el de sin perfil: no se guarda.
                if v == c.values[0] { choices.remove(&c.name); } else { choices.insert(c.name.clone(), v.to_string()); }
                choices
            };
            let all: Vec<_> = c.values.iter().map(|&v| with(v)).collect();
            let current = all.iter().position(|x| *x == best).unwrap_or(0);
            let samples = bench.measure(&all, ROUNDS)?;
            let base = samples[current].ok_or_else(|| Error::other("the chosen constants stopped working"))?.low;
            let mut winner = (current, base * 0.99);
            let mut shown = Vec::new();
            for (i, (v, s)) in c.values.iter().zip(&samples).enumerate() {
                match s {
                    // Dar otro resultado no es ir más rápido.
                    Some(s) if s.result != reference => shown.push(format!("{v}: otro resultado")),
                    Some(s) => {
                        shown.push(format!("{v}: {:.3}", s.low / base));
                        if i != current && s.low < winner.1 { winner = (i, s.low); }
                    }
                    None => shown.push(format!("{v}: no vale")),
                }
            }
            best = all[winner.0].clone();
            println!("{} {} -> {}", c.name, shown.join(", "), c.values[winner.0]);
        }
        if best == before || pass == 1 { break; }
    }
    // Tres rondas aparte contra los valores del fuente, con el umbral de las demás calibraciones.
    let mut measures = String::new();
    if best != initial {
        for _ in 0..3 {
            let s = bench.measure(&[initial.clone(), best.clone()], FINAL)?;
            let (Some(a), Some(b)) = (s[0], s[1]) else { return Err(Error::other("the chosen constants stopped working")) };
            measures.push_str(&format!("{:.0} {:.0} {:.0} {:.0} ", a.median, a.p95.max(a.median), b.median, b.p95.max(b.median)));
        }
    }
    if measures.is_empty() || !stable_improvement(measures.split_whitespace())? {
        if measures.is_empty() { measures = "1 1 1 1 ".repeat(3); }
        println!("sin cambios: los valores del fuente quedan a menos de un 5 %");
        best = initial;
    } else {
        let t: Vec<f64> = measures.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        println!("{}: {:.3} del tiempo con los valores del fuente", function, (t[2] + t[6] + t[10]) / (t[0] + t[4] + t[8]));
    }
    fs::write(output, write(threads, measures.trim_end(), &best)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_only_picks_declared_values_that_won() {
        let c = vec![TunedConstant { name: "f.N".into(), values: vec![8, 4, 16], chosen: 8 }];
        let good = "100 110 90 100 ".repeat(3);
        let read = |m: &str, rest: &str| read(&format!("k\nmedidas {m}\n{rest}"), "k", &c);
        assert_eq!(read(&good, "f.N 4\n").unwrap(), Choices::from([("f.N".into(), "4".into())]));
        // Otro programa con la misma plantilla puede no llevar todas las constantes.
        assert_eq!(read(&good, "g.M 5\nf.N 16\n").unwrap().len(), 1);
        assert!(read(&"100 110 96 100 ".repeat(3), "f.N 4\n").unwrap().is_empty());
        for bad in ["f.N 5\n", "f.N\n", "f.N x\n", "f.N 4\nf.N 16\n"] {
            assert!(read(&good, bad).is_err(), "{bad}");
        }
        assert!(read("100 110 90", "f.N 4\n").is_err());
        assert!(super::read(&format!("otra\nmedidas {good}\n"), "k", &c).is_err());
    }
}
