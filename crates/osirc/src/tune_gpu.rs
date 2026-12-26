//! `osirc tune-gpu`: mide en la GPU de esta máquina las formas de un producto con `mma(auto)` y guarda las que ganan.
//!
//! Se prueban pocas y por eliminación: las que caben en los registros, unas vueltas de todas, y más vueltas de las que quedan cerca de la
//! mejor con algún número de filas, también con otros bloques. Cada una se compara antes con el producto elemento a elemento:
//! la que no da lo que debe no entra en el perfil. El perfil vale para el núcleo que se midió, este compilador y esta GPU: la función
//! puede estar en otro módulo, con más cosas alrededor.
use crate::tune::Scratch;
use osir_core::{Expr, FloatWidth, FnDecl, IntWidth, Literal, MmaPolicy, MmaShape, Module, NodeKind, TypeExpr};
use osir_llvm::MmaCase;
use std::collections::{BTreeMap, hash_map::DefaultHasher};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::io::{Error, Result};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::{env, fs};

const MAGIC: &str = "osir-gpu-v2";
/// Bibliotecas que se compilan a la vez.
const JOBS: usize = 4;
/// Lo que se aleja de la mejor una forma que se sigue midiendo, y lo que tiene que ganar para cambiar la de menos filas.
const CERCA: f64 = 1.12;
const CAMBIA: f64 = 1.015;

pub struct Options<'a> {
    pub function: &'a str,
    pub params: &'a str,
    pub rows: &'a str,
    /// Cuántos lotes, si los pesos cambian de unas filas de entrada a otras: `rows` son entonces las de cada uno.
    pub batches: u64,
    pub budget: Duration,
    pub candidates: usize,
    pub copies: u64,
    pub min_blocks: u32,
    pub sustain_ms: u64,
}

fn mal(e: impl Into<String>) -> Error {
    Error::other(e.into())
}

/// `kernel`: el CUDA C de la función con las formas de serie.
fn key(kernel: &str) -> Result<String> {
    let mut hash = DefaultHasher::new();
    fs::read(env::current_exe()?)?.hash(&mut hash);
    let compiler = hash.finish();
    let mut hash = DefaultHasher::new();
    kernel.hash(&mut hash);
    Ok(format!("{MAGIC} compiler={compiler:016x} kernel={:016x}", hash.finish()))
}

/// `16x8-1x4`, con `+aparte`, los bits y de dónde salen los pesos si los lleva: lo que entiende OSIR_GPU_COOP.
fn name(s: &MmaShape) -> String {
    let bits = if s.bits == 0 { String::new() } else { format!("+{}b", s.bits) };
    format!("{}x{}-{}x{}{bits}{}{}", s.weights, s.inputs, s.block[0], s.block[1], if s.split { "+aparte" } else { "" }, osir_llvm::mma_weights(s))
}

/// `k=4096,n=1024`.
pub fn parse_params(text: &str) -> Result<BTreeMap<String, u64>> {
    let mut out = BTreeMap::new();
    for t in text.split(',').filter(|t| !t.is_empty()) {
        let (k, v) = t.split_once('=').ok_or_else(|| mal(format!("«{t}» no es NOMBRE=NÚMERO")))?;
        let v = v.trim().parse().map_err(|_| mal(format!("«{t}» no es NOMBRE=NÚMERO")))?;
        if out.insert(k.trim().to_string(), v).is_some() {
            return Err(mal(format!("{k} está dos veces")));
        }
    }
    Ok(out)
}

/// Números de filas, crecientes.
pub fn parse_rows(text: &str) -> Result<Vec<u64>> {
    let rows: Option<Vec<u64>> = text.split(',').map(|t| t.trim().parse().ok().filter(|r| (1..=65536).contains(r))).collect();
    rows.filter(|r| r.windows(2).all(|p| p[0] < p[1]) && r.len() <= 16).ok_or_else(|| mal("hasta 16 números de filas crecientes, de 1 a 65536"))
}

/// Los números que la función calcula antes de sus bucles a partir de sus parámetros.
fn scalars(m: &Module, f: &FnDecl, params: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
    let mut known = params.clone();
    for id in &m.region(f.body).nodes {
        let node = m.node(*id);
        let NodeKind::PrimOp { name, args, .. } = &node.kind else { continue };
        let value = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(c), _) => Some(*c),
            Expr::Var(v) => known.get(v).copied(),
            _ => None,
        };
        let (Some(a), Some(b), [out]) = (args.first().and_then(value), args.get(1).and_then(value), node.bindings.as_slice()) else { continue };
        let r = match name.as_str() {
            "u64.add" => a.checked_add(b),
            "u64.sub" => a.checked_sub(b),
            "u64.mul" => a.checked_mul(b),
            "u64.div" => a.checked_div(b),
            "u64.rem" => a.checked_rem(b),
            "u64.shl" => (b < 64).then(|| a << b),
            "u64.shr" => a.checked_shr(b as u32),
            _ => None,
        };
        if let Some(r) = r {
            known.insert(out.clone(), r);
        }
    }
    known
}

/// Los números de fuera, con `rows` filas en cada lote.
fn with_batch(known: &BTreeMap<String, u64>, batch: &str, rows: u64) -> BTreeMap<String, u64> {
    let mut known = known.clone();
    known.insert(batch.to_string(), rows);
    known
}

/// El `variants.h` del banco para `rows` filas de entrada.
fn header(f: &FnDecl, case: &MmaCase, known: &BTreeMap<String, u64>, rows: u64) -> Result<String> {
    let (weights, sizes) = case.sizes(rows, &|v| known.get(v).copied()).ok_or_else(|| {
        let names: Vec<_> = f.params.iter().filter(|p| matches!(p.1, TypeExpr::Int { .. })).map(|p| p.0.as_str()).collect();
        mal(format!("no sé los tamaños con {rows} filas: hacen falta números que valgan para {} en --params", names.join(", ")))
    })?;
    let (mut types, mut args, mut slices, mut output, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), None, 0u64);
    for (p, t) in &f.params {
        match t {
            TypeExpr::Slice { elem, cap, .. } => {
                let (kind, size) = match &**elem {
                    TypeExpr::Float { width, .. } => ('f', match width { FloatWidth::F16 => 2u64, FloatWidth::F32 => 4, FloatWidth::F64 => 8 }),
                    TypeExpr::Int { width, .. } if *width != IntWidth::W128 => ('i', match width { IntWidth::W8 => 1, IntWidth::W16 => 2, IntWidth::W32 => 4, _ => 8 }),
                    _ => return Err(mal(format!("no sé rellenar `{p}`"))),
                };
                let n = match cap {
                    osir_core::CapMode::Shr => sizes.get(p).copied().unwrap_or(1),
                    _ if output.is_none() => {
                        output = Some(slices.len());
                        rows.checked_mul(weights).ok_or_else(|| mal("la salida no cabe"))?
                    }
                    _ => return Err(mal("la función escribe en más de un sitio")),
                };
                bytes = n.checked_mul(size).and_then(|b| bytes.checked_add(b)).ok_or_else(|| mal("los datos no caben"))?;
                types.push("const void *, int64_t".to_string());
                args.push(format!("p[{}], INT64_C({n})", slices.len()));
                slices.push(format!("{{UINT64_C({n}), {size}, '{kind}'}}"));
            }
            TypeExpr::Int { signed: false, width: IntWidth::W64, .. } => {
                let v = known.get(p).ok_or_else(|| mal(format!("falta {p}=NÚMERO en --params")))?;
                types.push("uint64_t".into());
                args.push(format!("UINT64_C({v})"));
            }
            TypeExpr::StateToken(_) => {}
            _ => return Err(mal(format!("no sé qué darle a `{p}`: valen slices y u64"))),
        }
    }
    let output = output.ok_or_else(|| mal("la función no escribe en ninguna slice"))?;
    let mut h = format!("#define FN \"{}\"\n#define SLICES {}\n#define SALIDA {output}\n#define salida slices[SALIDA]\n", f.name, slices.len());
    let _ = writeln!(h, "typedef void Kernel({});\n#define ARGS {}", types.join(", "), args.join(", "));
    let _ = writeln!(h, "static const struct {{ uint64_t n; int bytes; char tipo; }} slices[] = {{{}}};\nstatic void *p[SLICES];", slices.join(", "));
    Ok(h)
}

/// Unas filas de entrada: cuántas, sin núcleos tensor y con cada forma.
type Measured = (u64, Sample, Vec<Option<Sample>>);

/// La mediana y el p95 en ns de una llamada, y lo que se aleja de la referencia respecto a su mayor valor.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sample {
    median: f64,
    p95: f64,
    off: f64,
}

fn samples(text: &str, count: usize) -> Result<Vec<Option<Sample>>> {
    let read = |l: &str| -> Option<Option<Sample>> {
        if l == "x" {
            return Some(None);
        }
        let v: Vec<f64> = l.split(' ').map(|t| t.parse().ok()).collect::<Option<_>>()?;
        let [median, p95, off] = v[..] else { return None };
        (median > 0.0 && p95 >= median && median.is_finite()).then_some(Some(Sample { median, p95, off }))
    };
    let out: Option<Vec<_>> = text.lines().map(read).collect();
    out.filter(|v| v.len() == count).ok_or_else(|| mal("medidas incorrectas"))
}

struct Bench<'a> {
    source: PathBuf,
    recipes: Option<&'a str>,
    dir: PathBuf,
    until: Instant,
    libs: BTreeMap<String, PathBuf>,
}

impl Bench<'_> {
    fn left(&self) -> Duration {
        self.until.saturating_duration_since(Instant::now())
    }

    /// Compila las que falten, igual que lo hará después `build-lib`, y se para si quedan menos de `reserve` del presupuesto.
    fn build(&mut self, names: &[String], reserve: Duration) -> Result<()> {
        let pending: Vec<_> = names.iter().filter(|n| !self.libs.contains_key(*n)).cloned().collect();
        for (i, group) in pending.chunks(JOBS).enumerate() {
            if i > 0 && self.left() < reserve {
                println!("  presupuesto: se quedan sin probar {} formas", pending.len() - i * JOBS);
                break;
            }
            let mut children = Vec::new();
            for name in group {
                let lib = self.dir.join(format!("l{}.so", self.libs.len() + children.len()));
                let mut c = Command::new(env::current_exe()?);
                c.arg("build-lib").arg(&self.source).arg("-o").arg(&lib).args(["--target=auto", "--threads=1", "--advice=off"]).env("OSIR_GPU_COOP", name).env_remove("OSIR_GPU_PROFILE");
                if let Some(r) = self.recipes {
                    c.arg(format!("--recipes={r}"));
                }
                children.push((name.clone(), lib, c.stdout(Stdio::null()).stderr(Stdio::piped()).spawn()));
            }
            for (name, lib, child) in children {
                let out = child.and_then(|c| c.wait_with_output())?;
                if !out.status.success() {
                    return Err(mal(format!("no compila con {name}: {}", String::from_utf8_lossy(&out.stderr))));
                }
                self.libs.insert(name, lib);
            }
        }
        Ok(())
    }

    /// Mide las que estén compiladas, con la referencia delante. Las demás salen como `None`.
    fn run(&self, header: &str, names: &[String], rounds: u32, copies: u64, sustain_ms: u64) -> Result<(Sample, Vec<Option<Sample>>)> {
        let config = format!("#define COPIAS {copies}\n#define SOSTENIDO_MS {sustain_ms}\n{header}");
        fs::write(self.dir.join("variants.h"), config)?;
        fs::write(self.dir.join("bench.c"), include_str!("tune_gpu.c"))?;
        let ok = Command::new("clang").current_dir(&self.dir).args(["-O2", "-D_GNU_SOURCE", "-o", "bench", "bench.c", "-lm", "-ldl"]).status()?.success();
        if !ok {
            return Err(mal("no se puede compilar el banco"));
        }
        let ready: Vec<_> = names.iter().filter(|n| self.libs.contains_key(*n)).collect();
        let mut child = Command::new(self.dir.join("bench"))
            .arg(rounds.to_string())
            .arg(&self.libs["0"])
            .args(ready.iter().map(|n| &self.libs[*n]))
            .stdout(Stdio::piped())
            .spawn()?;
        while child.try_wait()?.is_none() {
            if self.left().is_zero() {
                child.kill()?;
                child.wait()?;
                return Err(mal("se ha acabado el presupuesto a mitad de una medida: hace falta más, o menos filas"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(mal(format!("el banco no ha podido medir ({})", out.status)));
        }
        let mut got = samples(&String::from_utf8(out.stdout).map_err(Error::other)?, ready.len() + 1)?.into_iter();
        let base = got.next().flatten().ok_or_else(|| mal("la referencia no corre en la GPU"))?;
        Ok((base, names.iter().map(|n| if self.libs.contains_key(n) { got.next().flatten() } else { None }).collect()))
    }
}

/// La forma de serie para estas filas, si se compiló y se puede
/// seleccionar sin consultar la residencia de los bloques en ejecución.
fn stock(rows: u64, shapes: &[MmaShape], auto: &[MmaShape]) -> Option<usize> {
    let a = auto.iter().rev().find(|s| u64::from(s.from) <= rows)?;
    if a.once { return None; }
    shapes.iter().position(|s| name(s) == name(a))
}

/// En la validación con varias copias o carga sostenida, una diferencia
/// dentro del margen de cambio no justifica sustituir la forma de serie.
/// Sin esta opción se conserva el desempate por la forma anterior.
fn choose(measured: &[Measured], shapes: &[MmaShape], auto: &[MmaShape]) -> Vec<Option<usize>> {
    let mut out: Vec<Option<usize>> = Vec::new();
    for (rows, base, all) in measured {
        let time = |i: usize| all[i].map(|s| s.median);
        let best = (0..all.len()).filter(|&i| time(i).is_some()).min_by(|&a, &b| time(a).unwrap().total_cmp(&time(b).unwrap()));
        let pick = best.map(|b| {
            let fastest = all[b].unwrap();
            if let Some(i) = stock(*rows, shapes, auto)
                && let Some(s) = all[i]
                && s.median < base.median && s.median <= fastest.median * CAMBIA
                && s.p95 <= fastest.p95 * CAMBIA
            {
                return i;
            }
            match out.last().copied().flatten() {
                Some(p) if time(p).is_some_and(|t| t <= fastest.median * CAMBIA) => p,
                _ => b,
            }
        });
        out.push(pick.filter(|&p| time(p).unwrap() < base.median));
    }
    out
}

/// Lo que puede alejarse una suma de `products` productos de números entre -1 y 1, cada uno con un error relativo de `eps`: los errores llevan
/// el signo del producto, así que crecen con la raíz, y los redondeos de la suma, con su tamaño.
fn tolerance(eps: f64, products: u64) -> f64 {
    let n = products as f64;
    2.0 * (eps + n.sqrt() * f64::from(f32::EPSILON)) * n.sqrt().max(1.0)
}

pub fn calibrate(m: &Module, source: &str, recipes: Option<&str>, o: &Options, output: &str) -> Result<()> {
    let start = Instant::now();
    let func = m.find_function(o.function).ok_or_else(|| mal(format!("no hay ninguna función `{}`", o.function)))?;
    let (case, kernel) = osir_llvm::mma_kernel(m, func).map_err(mal)?;
    if case.eps.is_some() && case.grouped {
        return Err(mal(format!("`{}` hace algo con la suma de cada grupo de productos aproximados, y no se sabe cuánto puede alejarse el resultado: las formas se dan a mano, con `mma(…)`", func.name)));
    }
    let gpu = crate::nvidia::identity().ok_or_else(|| mal("no hay una GPU de NVIDIA en esta máquina: las formas se miden donde se van a usar"))?;
    let known = scalars(m, func, &parse_params(o.params)?);
    let rows = parse_rows(o.rows)?;
    let headers = rows.iter().map(|&r| {
        let Some(batch) = case.batch() else { return header(func, &case, &known, r) };
        if !func.params.iter().any(|p| p.0 == batch) {
            return Err(mal(format!("las filas de cada lote salen de `{batch}`, que no es un argumento")));
        }
        header(func, &case, &with_batch(&known, batch, r), r * o.batches)
    }).collect::<Result<Vec<_>>>()?;
    let of_one = case.batch().map_or_else(|| known.clone(), |b| with_batch(&known, b, 1));
    let weights = case.sizes(1, &|v| of_one.get(v).copied()).map_or(0, |s| s.0);

    // Las de `mma(auto)` y, por turnos según las filas de entrada, las demás.
    let mut shapes: Vec<MmaShape> = Vec::new();
    let add = |s: &MmaShape, shapes: &mut Vec<MmaShape>, max: usize| {
        let s = MmaShape { from: 1, once: false, ..*s };
        if shapes.len() < max && u64::from(s.weights) <= weights && !shapes.contains(&s) {
            if o.min_blocks > 0 && !case.auto.iter().any(|a| name(a) == name(&s)) {
                let (regs, blocks) = case.occupancy(&s);
                if blocks < o.min_blocks {
                    println!("  se descarta {}: estima {regs} registros y {blocks} bloques residentes", name(&s));
                    return;
                }
            }
            shapes.push(s);
        }
    };
    case.auto.iter().for_each(|s| add(s, &mut shapes, o.candidates));
    let mut turns: BTreeMap<u32, Vec<&MmaShape>> = BTreeMap::new();
    case.shapes.iter().rev().for_each(|(s, _)| turns.entry(s.inputs).or_default().push(s));
    while turns.values().any(|l| !l.is_empty()) {
        turns.values_mut().filter_map(Vec::pop).for_each(|s| add(s, &mut shapes, o.candidates));
    }
    if shapes.is_empty() {
        return Err(mal(format!("con {weights} filas de pesos no cabe ninguna tesela")));
    }
    println!("{gpu}: `{}` con {} formas y {} números de filas", func.name, shapes.len(), rows.len());

    let dir = env::temp_dir().join(format!("osirc-gpu-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let mut bench = Bench { source: fs::canonicalize(source)?, recipes, dir: scratch.0.clone(), until: start + o.budget, libs: BTreeMap::new() };
    bench.build(&["0".to_string()], Duration::ZERO)?;
    let names = |shapes: &[MmaShape]| shapes.iter().map(name).collect::<Vec<_>>();
    bench.build(&names(&shapes), o.budget / 2)?;

    // Se aleja más de lo que admite el contrato con datos entre -1 y 1: el núcleo está mal, y se dice.
    let products = case.products(&|v| of_one.get(v).copied()).ok_or_else(|| mal("no sé cuántos productos lleva cada elemento"))?;
    let limit = case.eps.map_or(0.0, |eps| tolerance(eps, products));
    let measure = |bench: &Bench, shapes: &[MmaShape], rounds: u32, sustain_ms: u64| -> Result<Vec<Measured>> {
        let mut out = Vec::new();
        for (&r, h) in rows.iter().zip(&headers) {
            let (base, all) = bench.run(h, &names(shapes), rounds, o.copies, sustain_ms)?;
            if let Some((s, bad)) = shapes.iter().zip(&all).find_map(|(s, x)| x.filter(|x| x.off > limit).map(|x| (s, x))) {
                return Err(mal(format!("{} con {r} filas se aleja {:.2e} de la referencia y con ese error por producto no debería pasar de {:.2e}: o el cuerpo lo amplía después de sumar, o es un fallo del compilador", name(s), bad.off, limit)));
            }
            out.push((r, base, all));
        }
        Ok(out)
    };
    let first = measure(&bench, &shapes, 5, 0)?;
    let auto = if o.copies > 1 || o.sustain_ms > 0 { case.auto.as_slice() } else { &[] };
    let mut near: Vec<usize> = Vec::new();
    for (rows, _, all) in &first {
        // La primera ronda en ráfagas no puede eliminar la referencia
        // que se quiere comparar a temperatura sostenida.
        if let Some(i) = stock(*rows, &shapes, auto) && all[i].is_some() { near.push(i); }
        let best = all.iter().flatten().map(|s| s.median).fold(f64::INFINITY, f64::min);
        near.extend(all.iter().enumerate().filter(|(_, s)| s.is_some_and(|s| s.median <= best * CERCA)).map(|(i, _)| i));
    }
    near.sort_unstable();
    near.dedup();
    let mut finalists: Vec<MmaShape> = near.iter().map(|&i| shapes[i]).collect();
    let max = finalists.len() + o.candidates / 2;
    let mut winners: Vec<usize> = choose(&first, &shapes, &[]).into_iter().flatten().collect();
    winners.dedup();
    // Las instrucciones que traen los pesos por adelantado se quedan solo donde ganen: en una L4, que va al límite de vatios, no lo hacen.
    for &i in &winners {
        case.ahead(&shapes[i]).for_each(|s| add(&s, &mut finalists, max));
    }
    for i in winners {
        MmaCase::blocks(&shapes[i]).for_each(|s| add(&s, &mut finalists, max));
    }
    println!("  quedan {} de {}, y se prueban {} con los pesos por adelantado o con otros bloques", near.len(), shapes.len(), finalists.len() - near.len());
    bench.build(&names(&finalists), o.budget / 4)?;
    let last = measure(&bench, &finalists, 15, o.sustain_ms)?;

    let mut text = format!("{}\ngpu {gpu}\nfunction {} {}\n", key(&kernel)?, func.name, o.params);
    if o.min_blocks > 0 {
        let _ = writeln!(text, "residency {}", o.min_blocks);
    }
    if o.copies > 1 || o.sustain_ms > 0 {
        let _ = writeln!(text, "workload {} {}", o.copies, o.sustain_ms);
    }
    for (r, base, all) in &last {
        let _ = writeln!(text, "base {r} {:.0} {:.0}", base.median, base.p95);
        for (s, x) in finalists.iter().zip(all) {
            if let Some(x) = x {
                let _ = writeln!(text, "row {r} {} {:.0} {:.0} {:.3e}", name(s), x.median, x.p95, x.off);
            }
        }
    }
    let picks = choose(&last, &finalists, auto);
    let mut policy: Vec<MmaShape> = Vec::new();
    for ((r, base, all), pick) in last.iter().zip(&picks) {
        let Some(i) = *pick else {
            println!("  {r} filas: ninguna gana a {:.1} µs elemento a elemento", base.median / 1e3);
            continue;
        };
        let x = all[i].unwrap();
        println!("  {r} filas: {} {:.1} µs (p95 {:.1}; sin núcleos tensor, {:.1})", name(&finalists[i]), x.median / 1e3, x.p95 / 1e3, base.median / 1e3);
        let from = if policy.is_empty() { 1 } else { *r as u32 };
        if policy.last().is_none_or(|p| name(p) != name(&finalists[i])) && policy.len() < 8 {
            policy.push(MmaShape { from, ..finalists[i] });
        }
    }
    if policy.is_empty() {
        return Err(mal("ninguna forma gana a los núcleos de siempre: no hay nada que guardar"));
    }
    for s in &policy {
        let _ = writeln!(text, "mma {} {}", s.from, name(s));
    }
    println!("  {:.0} s de {:.0}", start.elapsed().as_secs_f64(), o.budget.as_secs_f64());
    fs::write(output, text)
}

/// Lee un perfil: la función y sus formas. Cada forma tiene que estar medida con las filas desde las que se usa.
fn read(text: &str, key: &str, gpu: Option<&str>) -> Result<(String, String, Vec<MmaShape>)> {
    let mut lines = text.lines();
    if lines.next() != Some(key) {
        return Err(mal("cambió la función o el compilador"));
    }
    let of = lines.next().and_then(|l| l.strip_prefix("gpu ")).ok_or_else(|| mal("falta la GPU"))?;
    if gpu.is_some_and(|g| g != of) {
        return Err(mal(format!("es de otra GPU ({of})")));
    }
    let function = lines.next().and_then(|l| l.strip_prefix("function ")?.split(' ').next()).ok_or_else(|| mal("falta la función"))?;
    let (mut rows, mut shapes): (Vec<(u32, &str)>, Vec<MmaShape>) = Default::default();
    for l in lines {
        let f: Vec<_> = l.split(' ').collect();
        let number = |t: &str| t.parse::<u32>().map_err(|_| mal(format!("línea incorrecta: {l}")));
        match f[..] {
            ["residency", min] if (1..=16).contains(&number(min)?) => {}
            ["workload", copies, ms] if (1..=16).contains(&number(copies)?) && number(ms)? <= 5000 => {}
            ["base", r, _, _] => drop(number(r)?),
            ["row", r, shape, median, p95, _] if median.parse::<f64>().is_ok_and(|m| m > 0.0) && p95.parse::<f64>().is_ok() => rows.push((number(r)?, shape)),
            ["mma", from, shape] => {
                let from = number(from)?;
                let measured = rows.iter().any(|r| r.1 == shape && (r.0 == from || shapes.is_empty()));
                let s = osir_llvm::mma_shape(from, shape).filter(|_| measured && shapes.last().map_or(from == 1, |p| p.from < from) && shapes.len() < 8);
                shapes.push(s.ok_or_else(|| mal(format!("forma incorrecta o sin medir: {l}")))?);
            }
            _ => return Err(mal(format!("línea incorrecta: {l}"))),
        }
    }
    if shapes.is_empty() {
        return Err(mal("no tiene formas"));
    }
    Ok((function.to_string(), of.to_string(), shapes))
}

/// Pone las formas de un perfil en la función que se midió, si sigue con `mma(auto)`. Nada si el módulo no la tiene.
pub fn apply(path: &str, m: &mut Module) -> Result<Option<String>> {
    if fs::metadata(path)?.len() > 1048576 {
        return Err(mal("es demasiado grande"));
    }
    let text = fs::read_to_string(path)?;
    // La función va antes que lo demás: la primera línea depende de su núcleo.
    let function = text.lines().nth(2).and_then(|l| l.strip_prefix("function ")?.split(' ').next()).ok_or_else(|| mal("falta la función"))?;
    let Some(func) = m.find_function(function) else { return Ok(None) };
    let (_, kernel) = osir_llvm::mma_kernel(m, func).map_err(mal)?;
    let (function, gpu, shapes) = read(&text, &key(&kernel)?, crate::nvidia::identity().as_deref())?;
    m.schedules.get_mut(&function).ok_or_else(|| mal(format!("`{function}` no tiene `mma(auto)`")))?.mma = Some(MmaPolicy::Shapes(shapes));
    let carga = text.lines().find_map(|l| l.strip_prefix("workload ")?.split_once(' '))
        .map(|(n, ms)| format!(", {n} copias de las entradas, {ms} ms sostenidos")).unwrap_or_default();
    let filtro = text.lines().find_map(|l| l.strip_prefix("residency "))
        .map(|n| format!(", filtro de {n} bloques residentes")).unwrap_or_default();
    Ok(Some(format!("# {function}: formas medidas en {gpu}{carga}{filtro}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = include_str!("../../../examples/tensor_cores.osir");

    fn case(rows: u64, params: &str) -> Result<String> {
        let auto = SRC.replace("  mma(1, 16, 8, 1, 4)\n  mma(24, 64, 16, 4, 2)\n", "  mma(auto)\n");
        let m = osir_core::parse_module(&auto).unwrap();
        let f = m.find_function("scores").unwrap();
        let case = osir_llvm::mma_case(&m, f).unwrap();
        for (s, regs) in &case.shapes {
            let (r, b) = case.occupancy(s);
            assert_eq!(r, *regs);
            assert!(b <= 16);
        }
        assert!(case.auto.len() == 6 && case.shapes.len() > 8 && case.eps == Some(0.0001));
        header(f, &case, &scalars(&m, f, &parse_params(params).unwrap()), rows)
    }

    #[test]
    fn data_covers_every_read() {
        let h = case(9, "dim=512,n=100").unwrap();
        assert!(h.contains("p[0], INT64_C(4608), p[1], INT64_C(51200), p[2], INT64_C(900), UINT64_C(512), UINT64_C(100)"), "{h}");
        for bad in ["dim=512", "n=100", "dim=0,n=100", "dim=9223372036854775808,n=100"] {
            assert!(case(9, bad).is_err(), "{bad}");
        }
        assert!(osir_llvm::mma_case(&osir_core::parse_module(SRC).unwrap(), osir_core::parse_module(SRC).unwrap().find_function("scores").unwrap()).is_err());
    }

    /// Con la ganadora se prueba a traer sus pesos por adelantado, si caben, y su nombre se lee igual que se escribe.
    #[test]
    fn a_winner_is_also_tried_with_its_weights_ahead() {
        let auto = SRC.replace("  mma(1, 16, 8, 1, 4)\n  mma(24, 64, 16, 4, 2)\n", "  mma(auto)\n");
        let m = osir_core::parse_module(&auto).unwrap();
        let case = osir_llvm::mma_case(&m, m.find_function("scores").unwrap()).unwrap();
        let of = |n: &str| case.ahead(&osir_llvm::mma_shape(1, n).unwrap()).collect::<Vec<_>>();
        assert_eq!(of("16x8-1x4+copial1").iter().map(name).collect::<Vec<_>>(), ["16x8-1x4+l2", "16x8-1x4+copia"]);
        assert_eq!(of("256x8-2x4").iter().map(name).collect::<Vec<_>>(), ["256x8-2x4+l2"]);
        for n in ["16x8-1x4+l2x8+copia", "64x16-4x2+8b+aparte+l2+copial1"] {
            assert_eq!(name(&osir_llvm::mma_shape(1, n).unwrap()), n);
        }
        assert!(osir_llvm::mma_shape(1, "16x8-1x4+l2x9").is_none() && osir_llvm::mma_shape(1, "16x8-1x4+copial3").is_none());
    }

    /// El límite sale de los productos de cada elemento, no de lo que ocupan los datos.
    #[test]
    fn a_result_of_zeros_is_out_of_tolerance() {
        let auto = SRC.replace("  mma(1, 16, 8, 1, 4)\n  mma(24, 64, 16, 4, 2)\n", "  mma(auto)\n");
        let m = osir_core::parse_module(&auto).unwrap();
        let c = osir_llvm::mma_case(&m, m.find_function("scores").unwrap()).unwrap();
        for (dim, n) in [(512, 512), (4096, 4096), (4100, 4100)] {
            // Las columnas que no llenan una vuelta van aparte.
            let p = c.products(&|v| (v == "dim").then_some(dim)).unwrap();
            assert!(p >= n && p < n + 256, "{dim}: {p}");
            // Con números entre -1 y 1, la suma se aleja de 0 un tercio de la raíz.
            let t = tolerance(0.0001, p);
            assert!(t > 0.0001 && t < 0.02 * (p as f64).sqrt() / 3.0, "{dim}: {t}");
        }
        assert!(c.products(&|_| None).is_none());
    }

    /// Con lotes, `rows` son las filas de cada uno, y los datos llegan hasta el último.
    #[test]
    fn batched_products_are_sized_by_batch() {
        let src = format!("{}\n{}", include_str!("../../../lib/llm/decode.osir"), include_str!("../../../lib/llm/trozos.osir").split_once('\n').unwrap().1);
        let m = osir_core::parse_module(&src).unwrap();
        let f = m.find_function("llm_trozo_valores").unwrap();
        let case = osir_llvm::mma_case(&m, f).unwrap();
        assert!(case.batch() == Some("b") && case.shapes.iter().all(|s| s.0.weights >= 128), "{:?}", case.shapes);
        // 3 trozos de 256 posiciones y 4 cabezas de claves, con 5 consultas en cada una.
        let known = with_batch(&parse_params("dh=128,nkv=4,c=256").unwrap(), "b", 5);
        let h = header(f, &case, &known, 5 * 12).unwrap();
        for n in [60 * 256, 3 * 256 * 4 * 128, 60 * 128] {
            assert!(h.contains(&format!("INT64_C({n})")), "{n}: {h}");
        }
        let f = m.find_function("llm_trozo_puntua").unwrap();
        let known = with_batch(&parse_params("dh=128,nkv=4,c=256,j0=0,l=700,nt=5,p0=9,izq=9,der=1").unwrap(), "b", 5);
        let h = header(f, &osir_llvm::mma_case(&m, f).unwrap(), &known, 5 * 12).unwrap();
        for n in [20 * 128, 3 * 256 * 4 * 128, 60 * 256] {
            assert!(h.contains(&format!("INT64_C({n})")), "{n}: {h}");
        }
    }

    /// El banco, con bibliotecas de mentira: una lenta de referencia, una buena, una que falla en un elemento y una que no corre.
    #[test]
    fn the_bench_times_and_compares_each_library() {
        const STUB: &str = r#"
#include <stdint.h>
#include <unistd.h>
int osir_rt_gpu(char *a, uint64_t b, uint64_t *c, uint64_t *d) { *c = *d = 0; return 0; }
int osir_rt_residente(const void *p, uint64_t n) { return 0; }
int osir_rt_residente_sube(const void *p) { return 0; }
void osir_rt_residente_trae(const void *p, uint64_t n) {}
void osir_rt_residente_cambia(const void *p, uint64_t n) {}
int osir_rt_lote_inicio(void) { return 0; }
int osir_rt_lote_fin(void) { return FIN; }
void scores(const _Float16 *q, int64_t ql, const _Float16 *w, int64_t wl, float *y, int64_t yl, uint64_t dim, uint64_t n) {
    for (int64_t e = 0; e < yl; ++e) {
        float s = 0;
        for (uint64_t d = 0; d < dim; ++d) s += (float)q[e / n * dim + d] * (float)w[e % n * dim + d];
        y[e] = e == 3 ? s + MAL : s;
    }
    usleep(ESPERA);
}
"#;
        let dir = env::temp_dir().join(format!("osirc-gpu-prueba-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let scratch = Scratch(dir);
        fs::write(scratch.0.join("stub.c"), STUB).unwrap();
        let mut bench = Bench { source: PathBuf::new(), recipes: None, dir: scratch.0.clone(), until: Instant::now() + Duration::from_secs(60), libs: BTreeMap::new() };
        for (name, fin, bad, wait) in [("0", 0, "0", 40000), ("buena", 0, "0", 2000), ("mal", 0, "0.5f", 100), ("no", -1, "0", 100)] {
            let lib = scratch.0.join(name);
            let ok = Command::new("clang").current_dir(&scratch.0).args(["-O1", "-shared", "-fPIC", "stub.c", "-o"]).arg(&lib)
                .args([format!("-DFIN={fin}"), format!("-DMAL={bad}"), format!("-DESPERA={wait}")]).status().unwrap();
            assert!(ok.success());
            bench.libs.insert(name.into(), lib);
        }
        let names = ["buena", "mal", "sin compilar", "no"].map(String::from);
        let h = case(5, "dim=64,n=32").unwrap();
        let (_, con_copias) = bench.run(&h, &names, 5, 3, 10).unwrap();
        assert_eq!(con_copias[0].unwrap().off, 0.0);
        assert!(con_copias[1].unwrap().off > 1e-2 && con_copias[3].is_none());
        let (base, all) = bench.run(&h, &names, 5, 1, 0).unwrap();
        let good = all[0].unwrap();
        assert!(good.off == 0.0 && good.median >= 2e6 && base.median > 1.5 * good.median, "{base:?} {all:?}");
        assert!(all[1].unwrap().off > 1e-2 && all[2].is_none() && all[3].is_none(), "{all:?}");
    }

    #[test]
    fn the_same_shape_stays_unless_another_clearly_wins() {
        let s = |t: f64| Some(Sample { median: t, p95: t, off: 0.0 });
        let base = s(100.0).unwrap();
        let all = [(1, base, vec![s(10.0), s(20.0)]), (8, base, vec![s(10.1), s(10.0)]), (16, base, vec![s(30.0), s(20.0)]), (32, base, vec![None, s(200.0)])];
        assert_eq!(choose(&all, &[], &[]), [Some(0), Some(0), Some(1), None]);
        assert_eq!(samples("5 6 0\nx\n", 2).unwrap(), [Some(Sample { median: 5.0, p95: 6.0, off: 0.0 }), None]);
        for bad in ["5 6 0\n", "5 4 0\nx\n", "0 1 0\nx\n", "a b c\nx\n", "5 6\nx\n"] {
            assert!(samples(bad, 2).is_err(), "{bad}");
        }
    }

    #[test]
    fn empate_en_128_filas_con_pesos_en_cache() {
        let m = osir_core::parse_module(include_str!("../../../lib/llm/gemv_e16.osir")).unwrap();
        let case = osir_llvm::mma_case(&m, m.find_function("llm_linear_q4f_e16").unwrap()).unwrap();
        let shapes = ["64x16-2x4", "64x32-2x4"].map(|s| osir_llvm::mma_shape(1, s).unwrap());
        assert_eq!(stock(128, &shapes, &case.auto), Some(1));
        assert_eq!(stock(1, &shapes, &case.auto), None);
        // Medianas de la L4 del 24-12. El p95 es sintético.
        let s = |t| Sample { median: t, p95: 260.0, off: 0.0 };
        let measure = |other, auto| choose(&[(128, s(255.0), vec![Some(s(242.4)), other])], &shapes, auto);
        assert_eq!(measure(Some(s(243.1)), &[]), [Some(0)]);
        assert_eq!(measure(Some(s(243.1)), &case.auto), [Some(1)]);
        assert_eq!(measure(Some(s(248.0)), &case.auto), [Some(0)]);
        assert_eq!(measure(Some(Sample { p95: 280.0, ..s(243.1) }), &case.auto), [Some(0)]);
        assert_eq!(measure(None, &case.auto), [Some(0)]);
    }

    #[test]
    fn a_profile_only_counts_where_it_was_measured() {
        let good = "k\ngpu A\nfunction f k=1\nbase 1 9 9\nrow 1 16x8-1x4 5 6 0e0\nrow 32 64x16-4x2 5 6 0e0\nmma 1 16x8-1x4\nmma 32 64x16-4x2\n";
        let (f, gpu, shapes) = read(good, "k", Some("A")).unwrap();
        assert!((f.as_str(), gpu.as_str(), shapes.len(), shapes[1].from) == ("f", "A", 2, 32));
        assert!(read(good, "k", None).is_ok());
        let carga = |t: &str| read(&good.replace("base 1", &format!("workload {t}\nbase 1")), "k", None);
        assert!(carga("4 1500").is_ok() && carga("17 1").is_err() && carga("1 5001").is_err());
        assert!(read(good, "otra", None).is_err() && read(good, "k", Some("B")).is_err());
        for (a, b) in [("mma 32", "mma 33"), ("mma 1 ", "mma 2 "), ("mma 32 64x16-4x2", "mma 32 64x24-4x2"), ("mma 1 16x8-1x4\nmma 32 64x16-4x2\n", ""), ("base", "otra"), ("row 1 16x8-1x4 5", "row 1 16x8-1x4 x")] {
            assert!(read(&good.replace(a, b), "k", None).is_err(), "{a}");
        }
        // Y pone sus formas en la función, si sigue con `mma(auto)`.
        let auto = SRC.replace("  mma(1, 16, 8, 1, 4)\n  mma(24, 64, 16, 4, 2)\n", "  mma(auto)\n");
        let path = env::temp_dir().join(format!("osirc-gpu-perfil-{}", std::process::id()));
        // El mismo núcleo en otro módulo, con más funciones delante, y con otra cuenta.
        let i = auto.find("fn scores").unwrap();
        let more = format!("{}{}\n{}", &auto[..i], auto[i..auto[i..].find("\n}\n").unwrap() + i + 3].replace("fn scores", "fn otra"), &auto[i..]);
        let changed = auto.replace("    yield %r\n", "    %dos = f32.add<ieee754>(%r, %r)\n    yield %dos\n");
        let [mut m, mut fixed, mut wide, mut other, mut none] = [&auto, SRC, &more, &changed, &auto.replace("scores", "sin")].map(|s| osir_core::parse_module(s).unwrap());
        let kernel = osir_llvm::mma_kernel(&m, m.find_function("scores").unwrap()).unwrap().1;
        fs::write(&path, good.replacen('k', &key(&kernel).unwrap(), 1).replace("function f", "function scores")).unwrap();
        let put = |m: &mut Module| apply(path.to_str().unwrap(), m);
        let (applied, in_more, absent) = (put(&mut m), put(&mut wide), put(&mut none));
        // Con las formas puestas ya no es `mma(auto)`; con otra cuenta, no es lo que se midió.
        let refused = [put(&mut m), put(&mut fixed), put(&mut other)];
        fs::remove_file(&path).unwrap();
        if crate::nvidia::identity().is_none() {
            assert_eq!(applied.unwrap().unwrap(), "# scores: formas medidas en A");
            assert!(in_more.unwrap().is_some());
            assert_eq!([&m, &wide].map(|m| m.schedules["scores"].mma.clone()), [Some(MmaPolicy::Shapes(shapes.clone())), Some(MmaPolicy::Shapes(shapes))]);
        }
        assert!(refused.iter().all(|r| r.is_err()) && absent.unwrap().is_none());
        assert!(refused[2].as_ref().unwrap_err().to_string().contains("cambió la función"), "{:?}", refused[2]);
        assert!(parse_rows("1,8,8").is_err() && parse_rows("0").is_err() && parse_rows("").is_err() && parse_rows("1,8,300").is_ok());
        assert!(parse_params("a=1,a=2").is_err() && parse_params("a").is_err());
    }

    /// Lo medido con `gemv_e16.osir` vale en la biblioteca del motor, que lo junta con los demás módulos: el kernel es el mismo.
    #[test]
    fn a_kernel_is_the_same_inside_the_engine_library() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine");
        let package = fs::read_to_string(root.join("osir.json")).unwrap();
        let list = &package[package.find("\"llm_lote\", \"sources\"").unwrap()..];
        let all: Vec<PathBuf> = list[..list.find(']').unwrap()].split('"').filter(|s| s.ends_with(".osir")).map(PathBuf::from).collect();
        let one = PathBuf::from("../lib/llm/gemv_e16.osir");
        assert!(all.len() > 10 && all.contains(&one));
        let kernels = [&all[..], &[one]].map(|files| {
            let m = osir_core::parse_module(&crate::instalar::join_modules(&root, files).unwrap()).unwrap();
            ["llm_linear_q4f_e16", "llm_linear_bf16_aprox"].map(|f| osir_llvm::mma_kernel(&m, m.find_function(f).unwrap()).unwrap().1)
        });
        assert!(kernels[0] == kernels[1] && kernels[0][0] != kernels[0][1]);
    }
}
