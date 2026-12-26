//! `osirc run` (spec/run.md): cada primitiva, por bloques y vuelta a vuelta, y cada
//! construcción, frente al intérprete de referencia. Los programas aleatorios y los de la
//! gramática se contrastan en differential.rs y coverage.rs.
use osir_core::*;
use osir_eval::{EvalError, Value, eval_function};
use osir_run::prepara;
use osir_verify::verify_module;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/sin_compilar.rs"]
mod sin_compilar;
use sin_compilar::{compara, parecidos};

const RAIZ: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

fn modulo(src: &str) -> Module {
    let r = verify_module(parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}")));
    assert!(!r.has_errors(), "{:#?}\n{src}", r.diagnostics);
    r.module
}

fn args(m: &Module, f: &str, vs: Vec<(&str, Value)>) -> HashMap<String, Value> {
    let mut a: HashMap<String, Value> = vs.into_iter().map(|(n, v)| (n.to_string(), v)).collect();
    for (n, t) in &m.find_function(f).unwrap().params {
        if t.is_erased() {
            a.insert(n.clone(), Value::Token);
        }
    }
    a
}

/// Ejecuta en los dos y compara; devuelve si atrapan.
fn prueba(m: &Module, f: &str, vs: Vec<(&str, Value)>, rel: f64) -> bool {
    let a = args(m, f, vs);
    let r = eval_function(m, f, a.clone(), false);
    match compara(m, f, &a, &r, |e, v| parecidos(e, v, rel)) {
        Ok(Ok(())) => matches!(r, Err(EvalError::Trap(_))),
        Ok(Err(e)) | Err(e) => panic!("{e}\n{a:?}"),
    }
}

// ---------------------------------------------------------------------------
// Primitivas
// ---------------------------------------------------------------------------

struct Prim {
    nombre: String,
    /// Tipos de los operandos y del resultado, y la expresión sobre `%a`, `b[%i]` y `c[%i]`.
    de: Vec<String>,
    a: String,
    expr: String,
}

const ENTEROS: [&str; 8] = ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"];

fn primitivas() -> Vec<Prim> {
    let mut v = vec![];
    let mut pon = |nombre: String, de: &[&str], a: &str, expr: String| {
        v.push(Prim { nombre, de: de.iter().map(|t| t.to_string()).collect(), a: a.into(), expr })
    };
    let b = "bool";
    for t in ENTEROS {
        for s in ["wrap", "trap", "sat"] {
            let ts = &format!("{t}<{s}>")[..];
            for o in ["add", "sub", "mul", "div", "rem", "and", "or", "xor", "min", "max", "shl", "shr"] {
                if s == "sat" && o.starts_with("sh") {
                    continue; // Sin desplazamientos que saturen.
                }
                pon(format!("{o}_{t}_{s}"), &[ts, ts], ts, format!("{t}.{o}<{s}>(%a, b[%i])"));
            }
            for o in ["neg", "abs", "not", "popcount", "clz", "ctz"] {
                pon(format!("{o}_{t}_{s}"), &[ts], ts, format!("{t}.{o}<{s}>(%a)"));
            }
            for d in ENTEROS {
                pon(format!("cast_{t}_{d}_{s}"), &[ts], &format!("{d}<{s}>"), format!("cast<{d}<{s}>>(%a)"));
            }
            for f in ["f32", "f64"] {
                pon(format!("cast_{f}_{t}_{s}"), &[&format!("{f}<ieee754>")], ts, format!("cast<{ts}>(%a)"));
            }
        }
        let ts = &format!("{t}<wrap>")[..];
        for o in ["eq", "ne", "lt", "le", "gt", "ge"] {
            pon(format!("{o}_{t}"), &[ts, ts], b, format!("{t}.{o}(%a, b[%i])"));
        }
        pon(format!("select_{t}"), &[b, ts, ts], ts, "select(%a, b[%i], c[%i])".into());
        pon(format!("cast_bool_{t}"), &[b], ts, format!("cast<{ts}>(%a)"));
        for f in ["f32", "f64"] {
            let fs = &format!("{f}<ieee754>")[..];
            pon(format!("cast_{t}_{f}"), &[ts], fs, format!("cast<{fs}>(%a)"));
        }
    }
    for (t, u) in [("f32", "u32<wrap>"), ("f64", "u64<wrap>")] {
        let ts = &format!("{t}<ieee754>")[..];
        for o in ["add", "sub", "mul", "div", "rem", "pow", "min", "max"] {
            pon(format!("{o}_{t}"), &[ts, ts], ts, format!("{t}.{o}<ieee754>(%a, b[%i])"));
        }
        for o in ["neg", "abs", "sqrt", "floor", "ceil", "exp", "log"] {
            pon(format!("{o}_{t}"), &[ts], ts, format!("{t}.{o}<ieee754>(%a)"));
        }
        for o in ["is_nan", "is_inf", "is_finite"] {
            pon(format!("{o}_{t}"), &[ts], b, format!("{t}.{o}<ieee754>(%a)"));
        }
        for o in ["eq", "ne", "lt", "le", "gt", "ge"] {
            pon(format!("{o}_{t}"), &[ts, ts], b, format!("{t}.{o}<ieee754>(%a, b[%i])"));
        }
        pon(format!("fma_{t}"), &[ts, ts, ts], ts, format!("{t}.fma<ieee754>(%a, b[%i], c[%i])"));
        pon(format!("select_{t}"), &[b, ts, ts], ts, "select(%a, b[%i], c[%i])".into());
        pon(format!("to_bits_{t}"), &[ts], u, format!("{t}.to_bits(%a)"));
        pon(format!("from_bits_{t}"), &[u], ts, format!("{t}.from_bits(%a)"));
        for d in ["f32", "f64"] {
            pon(format!("cast_{t}_{d}"), &[ts], &format!("{d}<ieee754>"), format!("cast<{d}<ieee754>>(%a)"));
        }
    }
    for o in ["and", "or", "xor", "eq", "ne"] {
        pon(format!("{o}_bool"), &[b, b], b, format!("bool.{o}(%a, b[%i])"));
    }
    pon("not_bool".into(), &[b], b, "bool.not(%a)".into());
    pon("select_bool".into(), &[b, b, b], b, "select(%a, b[%i], c[%i])".into());
    v
}

/// Los valores que más fallan de cada tipo.
fn valores(t: &str) -> Vec<Value> {
    if t == "bool" {
        return vec![Value::Bool(false), Value::Bool(true)];
    }
    let fs = [
        0.0, -0.0, 1.0, -1.0, 0.5, -2.5, 3.75, 127.0, 127.5, 128.0, -128.9, -129.0, 255.9, 256.0, 32767.6, -32769.0,
        65536.0, 2147483648.0, -2147483648.0, 4294967296.0, 9223372036854775808.0, -9223372036854775808.0,
        18446744073709551616.0, 1e-40, 1e30, -1e30, 1e300, f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
    ];
    if t.starts_with("f32") {
        return fs.iter().map(|&x| Value::F32(x as f32)).collect();
    }
    if t.starts_with("f64") {
        return fs.iter().map(|&x| Value::F64(x)).collect();
    }
    let (n, s) = t.split_once('<').unwrap();
    let ancho: u32 = n[1..].parse().unwrap();
    let w = [IntWidth::W8, IntWidth::W16, IntWidth::W32, IntWidth::W64][ancho.trailing_zeros() as usize - 3];
    let sem = [("wrap>", IntSem::Wrap), ("trap>", IntSem::Trap), ("sat>", IntSem::Sat)].iter().find(|x| x.0 == s).unwrap().1;
    let max = (1u128 << (ancho - 1)) as i128;
    [0, 1, 2, 3, 7, 31, 100, max - 1, max, max + 1, 2 * max - 1, ancho as i128 - 1, ancho as i128, 0x5a5a5a5a5a5a5a5a]
        .iter()
        .map(|&v| Value::int(v, n.starts_with('i'), w, sem))
        .collect()
}

#[test]
fn primitivas_por_bloques_y_vuelta_a_vuelta() {
    let ps = primitivas();
    let programa = |p: &Prim| {
        let mut src = "module run.prim v1\n".to_string();
        let (mut regs, mut pars, mut toks, mut donde) = (String::new(), String::new(), String::new(), String::new());
        for (n, t) in ["a", "b", "c"].iter().zip(&p.de) {
            regs += &format!("R{n}, ");
            pars += &format!("{n}: slice<R{n}, shr, {t}>, ");
            donde += &format!("disjoint(R{n}, O), len({n}) == len(y), ");
        }
        toks += "s: st<Ra>, t: st<O>";
        let (n, r, e) = (&p.nombre, &p.a, &p.expr);
        let cabeza = |modo: &str| {
            format!("fn {modo}_{n}<{regs}O>({pars}y: slice<O, mut, {r}>, {toks}) -> (s': st<Ra>, t': st<O>)\nwhere {}\n", donde.trim_end_matches(", "))
        };
        src += &format!(
            "{}{{\n  (%p, %q) = par_map<Ra, O>(in = (a, s), out = (y, t)) |%i, %a| {{\n    %r = {e}\n    yield %r\n  }}\n  return (%p, %q)\n}}\n",
            cabeza("bloque")
        );
        src += &format!(
            "{}{{\n  (%z, %p, %q) = theta_seq<Ra, O>(in = (a, s), out = (y, t), init = 0:u64<wrap>) |%i, %k, %a| {{\n    %r = {e}\n    yield (write_out = %r, next_acc = %k)\n  }}\n  return (%p, %q)\n}}\n",
            cabeza("vuelta")
        );
        modulo(&src)
    };
    let hilos = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let sig = std::sync::atomic::AtomicUsize::new(0);
    let (trampas, casos) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..hilos {
            s.spawn(|| {
                use std::sync::atomic::Ordering::Relaxed;
                while let Some(p) = ps.get(sig.fetch_add(1, Relaxed)) {
                    let m = programa(p);
                    let vs: Vec<Vec<Value>> = p.de.iter().map(|t| valores(t)).collect();
                    let total: usize = vs.iter().map(Vec::len).product();
                    // La `fma` tiene 27.000 combinaciones: basta una de cada 29.
                    let paso = if total > 2000 { 29 } else { 1 };
                    let combina = |mut i: usize| -> Vec<Value> {
                        vs.iter().map(|v| { let x = v[i % v.len()].clone(); i /= v.len(); x }).collect()
                    };
                    let cero = |n: usize| Value::Slice(vec![valores(&p.a)[0].clone(); n]);
                    let mut buenas = vec![];
                    for modo in ["bloque", "vuelta"] {
                        let f = format!("{modo}_{}", p.nombre);
                        let motivo = |z: &osir_run::Zona| z.bloques == (modo == "bloque");
                        assert!(prepara(&m, &f).unwrap().zonas().iter().all(motivo), "{f}");
                        buenas.clear();
                        // De una en una: cada combinación atrapa o no por su cuenta.
                        for i in (0..total).step_by(paso) {
                            let c = combina(i);
                            let mut a: Vec<_> = ["a", "b", "c"].into_iter().zip(c.iter().map(|x| Value::Slice(vec![x.clone()]))).collect();
                            a.push(("y", cero(1)));
                            if prueba(&m, &f, a, 0.0) {
                                trampas.fetch_add(1, Relaxed);
                            } else {
                                buenas.push(c);
                            }
                            casos.fetch_add(1, Relaxed);
                        }
                        // Y las que no atrapan juntas, en más de un bloque.
                        let n = 523;
                        let mut a: Vec<_> = (0..p.de.len())
                            .map(|j| (["a", "b", "c"][j], Value::Slice((0..n).map(|i| buenas[i % buenas.len()][j].clone()).collect())))
                            .collect();
                        a.push(("y", cero(n)));
                        assert!(!prueba(&m, &f, a, 0.0));
                    }
                }
            });
        }
    });
    let (t, c) = (trampas.into_inner(), casos.into_inner());
    eprintln!("{} primitivas, {c} casos, {t} atrapan en los dos", ps.len());
    assert!(ps.len() > 600 && t > 1000 && c > 10 * t / 9);
}

/// Con el segundo operando fijo, que al traducir va dentro de la instrucción.
#[test]
fn primitivas_con_un_numero() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let ps: Vec<Prim> = primitivas().into_iter().filter(|p| p.de.len() == 2 && p.de[0] != "bool" && !p.de[0].starts_with('f')).collect();
    let hilos = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let (sig, casos) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..hilos {
            s.spawn(|| {
                while let Some(p) = ps.get(sig.fetch_add(1, Relaxed)) {
                    let (t, r) = (&p.de[0], &p.a);
                    let vs = valores(t);
                    let mut src = "module run.fijo v1\n".to_string();
                    for (k, v) in vs.iter().enumerate() {
                        // No hay literales negativos.
                        let Value::Int { bits: n, signed, width, .. } = v else { unreachable!() };
                        if *signed && n >> ((8 << *width as u32) - 1) != 0 {
                            continue;
                        }
                        for (lado, e) in [("d", p.expr.replace("b[%i]", &format!("{n}:{t}"))), ("i", p.expr.replace("%a", &format!("{n}:{t}")).replace("b[%i]", "%a"))] {
                            src += &format!(
                                "fn {lado}{k}<R, O>(a: slice<R, shr, {t}>, y: slice<O, mut, {r}>, s: st<R>, t: st<O>) -> (s': st<R>, t': st<O>)\nwhere disjoint(R, O), len(a) == len(y)\n{{\n  (%z, %p, %q) = theta_seq<R, O>(in = (a, s), out = (y, t), init = 0:u64<wrap>) |%i, %k, %a| {{\n    %r = {e}\n    yield (write_out = %r, next_acc = %k)\n  }}\n  return (%p, %q)\n}}\n"
                            );
                        }
                    }
                    let m = modulo(&src);
                    for f in m.functions.iter().map(|f| f.name.clone()) {
                        for v in &vs {
                            prueba(&m, &f, vec![("a", Value::Slice(vec![v.clone()])), ("y", Value::Slice(vec![valores(r)[0].clone()]))], 0.0);
                            casos.fetch_add(1, Relaxed);
                        }
                    }
                }
            });
        }
    });
    eprintln!("{} primitivas, {} casos", ps.len(), casos.load(Relaxed));
    assert!(ps.len() > 250 && casos.into_inner() > 50_000);
}

/// Dentro de un `gamma`, por bloques: una vuelta que no entra en la rama no atrapa aunque sus
/// operandos sean los peores, y la que entra, sí.
#[test]
fn primitivas_en_una_rama() {
    let ps = primitivas();
    let programa = |p: &Prim| {
        let (mut regs, mut pars, mut donde) = (String::new(), String::new(), String::new());
        for (n, t) in ["a", "b", "c"].iter().zip(&p.de) {
            regs += &format!("R{n}, ");
            pars += &format!("{n}: slice<R{n}, shr, {t}>, ");
            donde += &format!("disjoint(R{n}, O), len({n}) == len(y), ");
        }
        let (r, e) = (&p.a, &p.expr);
        modulo(&format!(
            "module run.rama v1\nfn f<{regs}M, O>({pars}m: slice<M, shr, bool>, z: {r}, y: slice<O, mut, {r}>, s: st<Ra>, t: st<O>) -> (s': st<Ra>, t': st<O>)\nwhere {donde}disjoint(M, O), len(m) == len(y)\n{{\n  (%p, %q) = par_map<Ra, O>(in = (a, s), out = (y, t)) |%i, %a| {{\n    %k = bool.not(m[%i])\n    %r = gamma(%k, then = {{\n      yield z\n    }}, else = {{\n      %v = {e}\n      yield %v\n    }})\n    yield %r\n  }}\n  return (%p, %q)\n}}\n"
        ))
    };
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let hilos = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let (sig, con_trampa) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..hilos {
            s.spawn(|| {
                while let Some(p) = ps.get(sig.fetch_add(1, Relaxed)) {
                    let m = programa(p);
                    assert!(prepara(&m, "f").unwrap().zonas().iter().all(|z| z.bloques), "{}", p.nombre);
                    let vs: Vec<Vec<Value>> = p.de.iter().map(|t| valores(t)).collect();
                    let total: usize = vs.iter().map(Vec::len).product();
                    // Unas 200 combinaciones de cada una, sin repetir el paso de ningún operando.
                    let cs: Vec<Vec<Value>> = (0..total)
                        .step_by((total / 200).max(1) | 1)
                        .map(|mut i| vs.iter().map(|v| { let x = v[i % v.len()].clone(); i /= v.len(); x }).collect())
                        .collect();
                    let z = valores(&p.a)[1].clone();
                    let corre = |filas: &[&Vec<Value>], entra: &dyn Fn(usize) -> bool| {
                        let mut a: Vec<_> = (0..p.de.len())
                            .map(|j| (["a", "b", "c"][j], Value::Slice(filas.iter().map(|c| c[j].clone()).collect())))
                            .collect();
                        a.push(("m", Value::Slice((0..filas.len()).map(|i| Value::Bool(entra(i))).collect())));
                        a.push(("z", z.clone()));
                        a.push(("y", Value::Slice(vec![z.clone(); filas.len()])));
                        prueba(&m, "f", a, 0.0)
                    };
                    let mala: Vec<bool> = cs.iter().map(|c| corre(&[c], &|_| true)).collect();
                    let filas: Vec<_> = (0..523).map(|i| &cs[i % cs.len()]).collect();
                    let buena = |i: usize| !mala[i % cs.len()];
                    assert!(!corre(&filas, &buena));
                    assert!(!corre(&filas, &|i| buena(i) && i % 9 == 4));
                    assert!(!corre(&filas, &|i| buena(i) && (40..300).contains(&i)));
                    assert!(!corre(&filas, &|_| false));
                    if let Some(k) = (0..filas.len()).rev().find(|&i| !buena(i)) {
                        con_trampa.fetch_add(1, Relaxed);
                        assert!(corre(&filas, &|i| buena(i) || i == k), "{}", p.nombre);
                        assert!(corre(&filas, &|i| i == k), "{}", p.nombre);
                    }
                }
            });
        }
    });
    let t = con_trampa.into_inner();
    eprintln!("{} primitivas, {t} pueden atrapar", ps.len());
    assert!(t > 100);
}

/// Cuerpos al azar con `gamma` anidados: aritmética, divisiones, conversiones y lecturas que se
/// salen, casi siempre detrás de la condición que las evita y a veces sin ella.
struct Ramas {
    r: u64,
    n: usize,
    /// Si puede haber bucles dentro.
    bucles: bool,
}

impl Ramas {
    fn azar(&mut self, n: usize) -> usize {
        self.r ^= self.r << 13;
        self.r ^= self.r >> 7;
        self.r ^= self.r << 17;
        ((self.r >> 20) % n as u64) as usize
    }
    fn nombre(&mut self) -> String {
        self.n += 1;
        format!("%v{}", self.n)
    }
    /// `v`: los nombres que se ven de cada tipo, `[i32, f32, bool, u64]`.
    fn uno(&mut self, v: &[Vec<String>; 4], t: usize) -> String {
        let k = self.azar(v[t].len());
        v[t][k].clone()
    }
    fn cuerpo(&mut self, sale: &mut String, v: &mut [Vec<String>; 4], hondo: usize, pasos: usize) {
        let pon = |sale: &mut String, l: String| *sale += &format!("{}{l}\n", "  ".repeat(hondo + 2));
        for _ in 0..pasos {
            let d = self.nombre();
            let (i, j) = (self.uno(v, 0), self.uno(v, 0));
            let (f, g) = (self.uno(v, 1), self.uno(v, 1));
            let (b, c, u) = (self.uno(v, 2), self.uno(v, 2), self.uno(v, 3));
            let caso = self.azar(20);
            let (t, e) = match caso {
                0..=2 => (0, format!("i32.{}<wrap>({i}, {j})", ["add", "sub", "mul", "xor", "min"][self.azar(5)])),
                3 => (1, format!("f32.{}<ieee754>({f}, {g})", ["add", "mul", "div", "pow"][self.azar(4)])),
                4 => (1, format!("f32.{}<ieee754>({f})", ["exp", "sqrt", "neg", "floor"][self.azar(4)])),
                5 => (1, format!("cast<f32<ieee754>>({i})")),
                6 => (2, format!("i32.{}({i}, {j})", ["lt", "ne", "ge"][self.azar(3)])),
                7 => (2, format!("bool.{}({b}, {c})", ["and", "or", "xor"][self.azar(3)])),
                8 => (0, format!("select({b}, {i}, {j})")),
                9 => (3, format!("u64.{}<wrap>({u}, {}:u64<wrap>)", ["add", "sub"][self.azar(2)], [1, 2, 255, 300][self.azar(4)])),
                // Con la condición que las evita, menos una de cada cinco veces.
                10..=13 => {
                    let k = self.nombre();
                    let w = self.nombre();
                    let (cond, hace, t) = match caso {
                        10 => (format!("i32.ne({j}, 0:i32<wrap>)"), format!("i32.{}<wrap>({i}, {j})", ["div", "rem"][self.azar(2)]), 0),
                        11 => (format!("u64.lt({u}, %n)"), format!("i32.add<wrap>(x[{u}], {i})"), 0),
                        12 => ("u64.lt(d, %n)".into(), format!("i32.xor<wrap>(x[d], {i})"), 0),
                        _ => {
                            let q = self.nombre();
                            pon(sale, format!("{q} = u32.and(j[%i], 511:u32<wrap>)"));
                            (format!("u32.lt({q}, %n32)"), format!("i32.sub<wrap>(x[{q}], {i})"), 0)
                        }
                    };
                    let cond = if self.azar(5) == 0 { "bool.or(true, false)".into() } else { cond };
                    pon(sale, format!("{k} = {cond}"));
                    (t, format!("gamma({k}, then = {{\n      {w} = {hace}\n      yield {w}\n    }}, else = {{\n      yield {j}\n    }})"))
                }
                14 | 15 if self.bucles && hondo < 2 => {
                    let [e, k, p, q] = [0; 4].map(|_| self.nombre());
                    let max = [0, 1, 3, 9][self.azar(4)];
                    let mut l = format!("({d}, {e}) = theta_while(max = {max}:u64<wrap>, init = ({i}, {f})) |{k}, ({p}, {q})| {{\n");
                    let mut w = v.clone();
                    for (t, x) in [(0, &p), (1, &q), (3, &k)] {
                        w[t].extend([x.clone(), x.clone()]);
                    }
                    let pasos = 1 + self.azar(5);
                    self.cuerpo(&mut l, &mut w, hondo + 1, pasos);
                    let sigue = if self.azar(2) == 0 { "true".into() } else { self.uno(&w, 2) };
                    let (x, y) = (self.uno(&w, 0), self.uno(&w, 1));
                    l += &format!("yield (continue = {sigue}, next_{} = {x}, next_{} = {y})\n}}", &p[1..], &q[1..]);
                    pon(sale, l);
                    v[0].push(d);
                    v[1].push(e);
                    continue;
                }
                _ if hondo < 3 => {
                    let e = self.nombre();
                    let mut l = format!("({d}, {e}) = gamma({b}, then = {{\n");
                    for rama in 0..2 {
                        let mut w = v.clone();
                        let pasos = self.azar(3);
                        self.cuerpo(&mut l, &mut w, hondo + 1, pasos);
                        l += &format!("{}yield ({}, {})\n", "  ".repeat(hondo + 3), self.uno(&w, 0), self.uno(&w, 1));
                        l += &"  ".repeat(hondo + 2);
                        l += if rama == 0 { "}, else = {\n" } else { "})" };
                    }
                    pon(sale, l);
                    v[0].push(d);
                    v[1].push(e);
                    continue;
                }
                _ => (0, format!("i32.abs<wrap>({i})")),
            };
            pon(sale, format!("{d} = {e}"));
            v[t].push(d);
        }
    }
}

/// Escribe el programa si la prueba falla.
struct Dice<'a>(&'a str);
impl Drop for Dice<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("{}", self.0);
        }
    }
}

#[test]
fn ramas_al_azar_por_bloques() {
    let hilos = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as u64;
    // Para buscar más a fondo: `OSIR_SEMILLAS=5000`.
    let semillas = std::env::var("OSIR_SEMILLAS").map_or(240, |v| v.parse().unwrap());
    let cuentas = std::sync::Mutex::new([0usize; 4]);
    std::thread::scope(|s| {
        for h in 0..hilos {
            let cuentas = &cuentas;
            s.spawn(move || {
                for semilla in (h..semillas).step_by(hilos as usize) {
                    let mut g = Ramas { r: 0x9e3779b97f4a7c15 ^ (semilla + 1) << 24, n: 0, bucles: false };
                    let de = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
                    let mut v = [de(&["%v", "7:i32<wrap>", "0:i32<wrap>"]), de(&["%f", "e"]), de(&["%c", "b"]), de(&["%i"])];
                    let mut cuerpo = String::new();
                    let pasos = 2 + g.azar(4);
                    g.cuerpo(&mut cuerpo, &mut v, 0, pasos);
                    let (p, q) = (v[0].last().unwrap().clone(), v[1].last().unwrap().clone());
                    let src = format!(
                        "module run.ramas v1\nfn f<R, J, O>(x: slice<R, shr, i32<wrap>>, j: slice<J, shr, u32<wrap>>, y: slice<O, mut, i32<wrap>>, d: u64<wrap>, b: bool, e: f32<ieee754>, s: st<R>, t: st<O>) -> (m: f32<ieee754>, s': st<R>, t': st<O>)\nwhere disjoint(R, O), disjoint(J, O), len(x) == len(y), len(x) == len(j)\n{{\n  %n = slice.len(x)\n  %n32 = cast<u32<wrap>>(%n)\n  (%m, %p, %q) = par_map_reduce<R, O, max, f32<ieee754>>(in = (x, s), out = (y, t), init = 0.0:f32<ieee754>) |%i, %v| {{\n    %f = cast<f32<ieee754>>(%v)\n    %c = i32.lt(%v, 40:i32<wrap>)\n{cuerpo}    yield (write_out = {p}, accum = {q})\n  }}\n  return (%m, %p, %q)\n}}\n"
                    );
                    let m = modulo(&src);
                    let _dice = Dice(&src);
                    let bloques = prepara(&m, "f").unwrap().zonas().iter().all(|z| z.bloques);
                    let mut c = [bloques as usize, 1, 0, 0];
                    for n in [0usize, 1, 7, 257, 300] {
                        for d in [0u64, 280] {
                            let r = azar(2 * n, semilla + n as u64);
                            let x = r[..n].iter().map(|&v| if v % 11 == 0 { v as i32 } else { (v % 97) as i32 - 8 });
                            let a = vec![
                                ("x", i32s(x)),
                                ("j", u32s(r[n..].iter().copied())),
                                ("y", i32s(vec![9; n])),
                                ("d", Value::u64(d)),
                                ("b", Value::Bool(d > 0)),
                                ("e", Value::F32(1.5)),
                            ];
                            c[if prueba(&m, "f", a, 0.0) { 2 } else { 3 }] += 1;
                        }
                    }
                    let mut t = cuentas.lock().unwrap();
                    t.iter_mut().zip(c).for_each(|(t, c)| *t += c);
                }
            });
        }
    });
    let [bloques, todos, atrapan, acaban] = cuentas.into_inner().unwrap();
    eprintln!("{bloques} de {todos} cuerpos por bloques; {atrapan} casos atrapan en los dos y {acaban} acaban igual");
    assert!(bloques * 10 > todos * 9 && atrapan > 100 && acaban > 1000);
}

/// Bucles secuenciales con otros dentro, ramas, llamadas y muchos valores vivos a la vez: lo que
/// decide en qué registro de la CPU va cada uno.
#[test]
fn bucles_al_azar_traducidos() {
    let hilos = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as u64;
    let semillas = std::env::var("OSIR_SEMILLAS").map_or(400, |v| v.parse().unwrap());
    let cuentas = std::sync::Mutex::new([0usize; 2]);
    std::thread::scope(|s| {
        for h in 0..hilos {
            let cuentas = &cuentas;
            s.spawn(move || {
                for semilla in (h..semillas).step_by(hilos as usize) {
                    let mut g = Ramas { r: 0x9e3779b97f4a7c15 ^ (semilla + 7) << 22, n: 0, bucles: true };
                    let de = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
                    let mut v = [de(&["%v", "%a", "7:i32<wrap>", "0:i32<wrap>"]), de(&["%f", "%g", "e"]), de(&["%c", "b"]), de(&["%i"])];
                    let mut cuerpo = String::new();
                    let pasos = 2 + g.azar([6, 60][(semilla % 2) as usize]);
                    g.cuerpo(&mut cuerpo, &mut v, 0, pasos);
                    // Todo lo calculado se usa al final, para que siga vivo.
                    let (mut p, mut q) = ("%a".to_string(), "%g".to_string());
                    for (k, x) in v[0].clone().into_iter().chain(v[2].clone()).enumerate() {
                        let mut x = x;
                        if v[2].contains(&x) {
                            cuerpo += &format!("    %b{k} = select({x}, 5:i32<wrap>, 3:i32<wrap>)\n");
                            x = format!("%b{k}");
                        }
                        cuerpo += &format!("    %s{k} = i32.mul<wrap>({p}, 31:i32<wrap>)\n    %t{k} = i32.xor<wrap>(%s{k}, {x})\n");
                        p = format!("%t{k}");
                    }
                    for (k, x) in v[1].clone().into_iter().enumerate() {
                        cuerpo += &format!("    %w{k} = f32.max<ieee754>({q}, {x})\n");
                        q = format!("%w{k}");
                    }
                    let src = format!(
                        "module run.bucles v1\nfn f<R, J, O>(x: slice<R, shr, i32<wrap>>, j: slice<J, shr, u32<wrap>>, y: slice<O, mut, i32<wrap>>, d: u64<wrap>, b: bool, e: f32<ieee754>, t: st<O>) -> (r: i32<wrap>, m: f32<ieee754>, t': st<O>)\nwhere disjoint(R, O), disjoint(J, O), len(x) == len(y), len(x) == len(j)\n{{\n  %n = slice.len(x)\n  %n32 = cast<u32<wrap>>(%n)\n  (%r, %m, %q) = theta_while(max = %n, init = (1:i32<wrap>, 0.0:f32<ieee754>, t)) |%i, (%a, %g, %u)| {{\n    %v = i32.add<wrap>(x[%i], 0:i32<wrap>)\n    %f = cast<f32<ieee754>>(%v)\n    %c = i32.lt(%v, 40:i32<wrap>)\n{cuerpo}    %u1 = store<O>(y, %i, {p}, %u)\n    yield (continue = true, next_a = {p}, next_g = {q}, next_u = %u1)\n  }}\n  return (%r, %m, %q)\n}}\n"
                    );
                    let m = modulo(&src);
                    let _dice = Dice(&src);
                    let mut c = [0, 0];
                    for n in [0usize, 1, 7, 40] {
                        for d in [0u64, 280] {
                            let r = azar(2 * n, semilla + n as u64);
                            let x = r[..n].iter().map(|&v| if v % 11 == 0 { v as i32 } else { (v % 97) as i32 - 8 });
                            let a = vec![
                                ("x", i32s(x)),
                                ("j", u32s(r[n..].iter().copied())),
                                ("y", i32s(vec![9; n])),
                                ("d", Value::u64(d)),
                                ("b", Value::Bool(d > 0)),
                                ("e", Value::F32(1.5)),
                            ];
                            c[!prueba(&m, "f", a, 0.0) as usize] += 1;
                        }
                    }
                    let mut t = cuentas.lock().unwrap();
                    t.iter_mut().zip(c).for_each(|(t, c)| *t += c);
                }
            });
        }
    });
    let [atrapan, acaban] = cuentas.into_inner().unwrap();
    eprintln!("{atrapan} casos atrapan en los dos y {acaban} acaban igual");
    assert!(atrapan > 100 && acaban > 1000);
}

/// Un bucle hasta `len(x)` no vuelve a comprobar `x[%i]`. Los demás slices sí, si no se sabe que
/// miden lo mismo.
#[test]
fn indices_que_ya_acota_el_bucle() {
    let mut atrapan = 0;
    for (donde, sabe) in [("", false), (", len(x) == len(z)", false), (", len(x) == len(y), len(x) == len(z)", true)] {
        for (lee, escribe) in [("x[%i]", "%i"), ("y[%i]", "%i"), ("x[%i]", "%j"), ("x[%j]", "%i")] {
            let src = format!(
                "module run.acota v1\nfn f<R, S, O>(x: slice<R, shr, u32<wrap>>, y: slice<S, shr, u32<wrap>>, z: slice<O, mut, u32<wrap>>, m: u64<wrap>, t: st<O>) -> (r: u32<wrap>, t': st<O>)\nwhere disjoint(R, O), disjoint(S, O){donde}\n{{\n  %n = slice.len(x)\n  (%r, %q) = theta_while(max = %n, init = (0:u32<wrap>, t)) |%i, (%a, %u)| {{\n    %j = u64.add<wrap>(%i, m)\n    %v = u32.add<wrap>({lee}, %a)\n    %w = u32.mul<wrap>(%v, 31:u32<wrap>)\n    %u1 = store<O>(z, {escribe}, %w, %u)\n    yield (continue = true, next_a = %w, next_u = %u1)\n  }}\n  return (%r, %q)\n}}\n"
            );
            let m = modulo(&src);
            let _dice = Dice(&src);
            for (nx, ny, nz) in [(0, 0, 0), (40, 40, 40), (40, 39, 40), (40, 40, 39), (39, 40, 40), (40, 0, 40), (3, 40, 40)] {
                for desde in [0u64, 1] {
                    let v = |n: usize| u32s(azar(n, 7));
                    let a = vec![("x", v(nx)), ("y", v(ny)), ("z", v(nz)), ("m", Value::u64(desde))];
                    atrapan += !prueba(&m, "f", a, 0.0) as usize;
                }
            }
            assert!(sabe || atrapan > 0);
        }
    }
    assert!(atrapan > 50, "{atrapan}");
}

/// Una rama corta se calcula sin saltar, menos si puede atrapar: entonces solo cuenta en las vueltas
/// que entran.
#[test]
fn ramas_de_una_operacion() {
    let mut casos = [0; 2];
    for op in ["add<trap>(%v, 4294967290:u32<wrap>)", "sub<trap>(%v, 6:u32<wrap>)", "mul<trap>(%v, %v)", "div<trap>(100:u32<wrap>, %v)",
        "rem<trap>(100:u32<wrap>, %v)", "shl<trap>(1:u32<wrap>, %v)", "add<wrap>(%v, 4294967290:u32<wrap>)", "min(%v, 7:u32<wrap>)"] {
        for si in [true, false] {
            for corte in ["lt(%v, 6:u32<wrap>)", "gt(%v, 5:u32<wrap>)", "eq(%v, 0:u32<wrap>)"] {
                let hace = format!("{{\n      %z = u32.{op}\n      %z1 = cast<u32<wrap>>(%z)\n      yield %z1\n    }}");
                let nada = "{\n      yield %v\n    }".to_string();
                let (entonces, sino) = if si { (&hace, &nada) } else { (&nada, &hace) };
                let src = format!(
                    "module run.rama v1\nfn f<R>(x: slice<R, shr, u32<wrap>>) -> (r: u32<wrap>)\n{{\n  %n = slice.len(x)\n  %r = theta_while(max = %n, init = 0:u32<wrap>) |%i, %a| {{\n    %v = u32.add<wrap>(x[%i], 0:u32<wrap>)\n    %c = u32.{corte}\n    %w = gamma(%c, then = {entonces}, else = {sino})\n    %b = u32.xor(%a, %w)\n    yield (continue = true, next_acc = %b)\n  }}\n  return (%r)\n}}\n"
                );
                let m = modulo(&src);
                let _dice = Dice(&src);
                for v in [vec![0, 1, 5], vec![6, 7, 31], vec![0, 6, 32, 70000], (0..40).collect(), (1..32).collect()] {
                    casos[prueba(&m, "f", vec![("x", u32s(v))], 0.0) as usize] += 1;
                }
            }
        }
    }
    assert!(casos.iter().all(|&c| c > 40), "{casos:?}");
}

// ---------------------------------------------------------------------------
// Bucles, reducciones y memoria
// ---------------------------------------------------------------------------

fn f32s(v: impl IntoIterator<Item = f32>) -> Value {
    Value::Slice(v.into_iter().map(Value::F32).collect())
}
fn u32s(v: impl IntoIterator<Item = u32>) -> Value {
    Value::Slice(v.into_iter().map(|x| Value::int(x as i128, false, IntWidth::W32, IntSem::Wrap)).collect())
}
fn u8s(v: impl IntoIterator<Item = u8>) -> Value {
    Value::Slice(v.into_iter().map(|x| Value::int(x as i128, false, IntWidth::W8, IntSem::Wrap)).collect())
}
fn i32s(v: impl IntoIterator<Item = i32>) -> Value {
    Value::Slice(v.into_iter().map(|x| Value::int(x as i128, true, IntWidth::W32, IntSem::Wrap)).collect())
}
/// Valores sin patrón, siempre los mismos.
fn azar(n: usize, semilla: u64) -> Vec<u32> {
    let mut s = semilla | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 16) as u32
        })
        .collect()
}

#[test]
fn reducciones_de_todos_los_tipos() {
    let mut src = "module run.fold v1\n".to_string();
    let mut fs = vec![];
    for t in ENTEROS.iter().flat_map(|t| ["wrap", "trap", "sat"].map(|s| format!("{t}<{s}>"))) {
        for (o, n) in [("+", "add"), ("*", "mul"), ("min", "min"), ("max", "max"), ("bitand", "and"), ("bitor", "or"), ("bitxor", "xor")] {
            fs.push((t.clone(), o, n));
        }
    }
    for t in ["f32<ieee754>", "f64<ieee754>", "f32<reassoc(ulp=4)>", "f64<reassoc(ulp=4)>"] {
        for (o, n) in [("+", "add"), ("*", "mul"), ("min", "min"), ("max", "max")] {
            fs.push((t.into(), o, n));
        }
    }
    for (j, (t, o, _)) in fs.iter().enumerate() {
        src += &format!(
            "fn f{j}<R>(x: slice<R, shr, {t}>, a: u64<wrap>, b: u64<wrap>, z: {t}) -> (r: {t})\n{{\n  %r = fold<{o}, {t}>(a..b, init = z) |%i| {{\n    yield x[%i]\n  }}\n  return (%r)\n}}\n"
        );
    }
    let m = modulo(&src);
    let mut atrapan = 0;
    for (j, (t, _, _)) in fs.iter().enumerate() {
        let vs = valores(t);
        let suelto = t.contains("reassoc");
        for n in [0usize, 1, 31, 32, 33, 300] {
            // Con `reassoc` se puede sumar en otro orden: solo valores pequeños y exactos.
            let elige = |i: usize| match (suelto, t.starts_with("f32")) {
                (false, _) => vs[(i * 5 + n) % vs.len()].clone(),
                (true, true) => Value::F32(1.0 + (i % 3) as f32 * 0.001),
                (true, false) => Value::F64(1.0 + (i % 3) as f64 * 0.001),
            };
            let chico = |i: usize| vs[i % 2 + 1].clone();
            for datos in [(0..n).map(elige).collect::<Vec<_>>(), (0..n).map(chico).collect()] {
                if suelto && datos.iter().any(|v| matches!(v, Value::F32(x) if *x < 0.0) || matches!(v, Value::F64(x) if *x < 0.0)) {
                    continue;
                }
                for (a, b) in [(0, n), (n / 2, n), (n, 0), (0, n + 1)] {
                    let v = vec![
                        ("x", Value::Slice(datos.clone())),
                        ("a", Value::u64(a as u64)),
                        ("b", Value::u64(b as u64)),
                        ("z", elige(1)),
                    ];
                    atrapan += prueba(&m, &format!("f{j}"), v, if suelto { 1e-4 } else { 0.0 }) as usize;
                }
            }
        }
    }
    assert!(atrapan > 1000, "{atrapan}");
}

const BUCLES: &str = r#"
module run.bucles v1

fn salteado<R, J, O>(x: slice<R, shr, f32<ieee754>>, j: slice<J, shr, u32<wrap>>, y: slice<O, mut, f32<ieee754>>, k: u64<wrap>, t: st<O>) -> (t': st<O>)
where disjoint(R, O), disjoint(J, O)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    %a = u64.add<wrap>(%i, k)
    %b = u64.sub<wrap>(%a, 1:u64<wrap>)
    %c = u64.mul<wrap>(%i, 3:u64<wrap>)
    %p = f32.add<ieee754>(x[j[%i]], x[%b])
    %q = f32.add<ieee754>(%p, x[%c])
    %r = f32.add<ieee754>(%q, x[k])
    yield %r
  }
  return (%t1)
}

fn cuenta<O>(y: slice<O, mut, u8<wrap>>, t: st<O>) -> (t': st<O>)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    %a = cast<u8<wrap>>(%i)
    yield %a
  }
  return (%t1)
}

fn indice<O>(y: slice<O, mut, u64<wrap>>, t: st<O>) -> (t': st<O>)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    yield %i
  }
  return (%t1)
}

fn constante<O>(y: slice<O, mut, f32<ieee754>>, v: f32<ieee754>, t: st<O>) -> (t': st<O>)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    yield v
  }
  return (%t1)
}

fn estrecho<R>(x: slice<R, shr, i32<wrap>>, a: i8<wrap>, b: i8<wrap>) -> (r: i32<wrap>)
{
  %r = fold<+, i32<wrap>>(a..b, init = 0:i32<wrap>) |%i| {
    %k = i8.add<wrap>(%i, 3:i8<wrap>)
    yield x[%k]
  }
  return (%r)
}

fn ramas<R, O>(x: slice<R, shr, i32<wrap>>, y: slice<O, mut, i32<wrap>>, s: st<R>, t: st<O>) -> (m: i32<wrap>, s': st<R>, t': st<O>)
where disjoint(R, O), len(x) == len(y)
{
  (%m, %a, %b) = par_map_reduce<R, O, max, i32<wrap>>(in = (x, s), out = (y, t), init = 0:i32<wrap>) |%i, %v| {
    %c = i32.lt(%v, 0:i32<wrap>)
    (%p, %q) = gamma(%c, then = {
      %n = i32.neg<wrap>(%v)
      yield (%n, %v)
    }, else = {
      yield (%v, 5:i32<wrap>)
    })
    yield (write_out = %p, accum = %q)
  }
  return (%m, %a, %b)
}

fn filas<R, O>(x: slice<R, shr, f32<ieee754>>, y: slice<O, mut, f32<ieee754>>, d: u64<wrap>, t: st<O>) -> (t': st<O>)
where disjoint(R, O)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    %b = u64.mul<wrap>(%i, d)
    %s = fold<+, f32<ieee754>>(0..d, init = 0.0:f32<ieee754>) |%j| {
      %k = u64.add<wrap>(%b, %j)
      %p = f32.mul<ieee754>(x[%k], x[%j])
      yield %p
    }
    %r = f32.sqrt<ieee754>(%s)
    yield %r
  }
  return (%t1)
}

fn cruza<R>(x: slice<R, shr, u32<wrap>>) -> (a: u32<wrap>, b: u32<wrap>, c: u32<wrap>)
{
  %n = slice.len(x)
  (%a, %b, %c) = theta_while(max = %n, init = (1:u32<wrap>, 2:u32<wrap>, 3:u32<wrap>)) |%i, (%p, %q, %r)| {
    %s = u32.add<wrap>(%p, x[%i])
    %g = u32.ne(x[%i], 77:u32<wrap>)
    yield (continue = %g, next_p = %q, next_q = %r, next_r = %s)
  }
  return (%a, %b, %c)
}

fn bandera<R>(x: slice<R, shr, u32<wrap>>) -> (v: bool, k: u64<wrap>)
{
  %n = slice.len(x)
  (%v, %k) = theta_while(max = %n, init = (true, 0:u64<wrap>)) |%i, (%b, %c)| {
    %d = u32.gt(x[%i], 9:u32<wrap>)
    %e = u64.add<wrap>(%c, 1:u64<wrap>)
    yield (continue = %b, next_b = %d, next_c = %e)
  }
  return (%v, %k)
}

fn local<R>(x: slice<R, shr, i32<wrap>>, w: st<world>) -> (r: i32<wrap>, w': st<world>)
{
  %n = slice.len(x)
  (%r, %w1) = theta_while(max = %n, init = (0:i32<wrap>, w)) |%i, (%acc, %w0)| {
    %m = u64.sub<wrap>(%n, %i)
    (%b, %s0) = region.alloc<L>(%m, i32<wrap>)
    (%cero, %s1) = load<L>(%b, 0:u64<wrap>, %s0)
    %s2 = par_for<L>(out = (%b, %s1)) |%j| {
      %v = i32.add<wrap>(x[%j], %cero)
      yield %v
    }
    (%f, %s3) = region.freeze<L -> F>(%b, %s2)
    %t = fold<bitxor, i32<wrap>>(0:u64<wrap>..%m, init = %acc) |%j| {
      yield %f[%j]
    }
    %w2 = region.escape(F -> world, %s3, %w0)
    yield (continue = true, next_acc = %t, next_w0 = %w2)
  }
  return (%r, %w1)
}

fn doble<O>(v: f32<ieee754>, y: slice<O, mut, f32<ieee754>>, t: st<O>) -> (r: f32<ieee754>, t': st<O>)
where len(y) >= 2
{
  %t1 = call constante<O>(y, v, t)
  %t2 = store<O>(y, 1:u64<wrap>, 4.0, %t1)
  (%w, %t3) = load<O>(y, 1:u64<wrap>, %t2)
  %r = f32.mul<ieee754>(%w, 2.0)
  return (%r, %t3)
}

fn invariante<R, Q, O>(x: slice<R, shr, i32<wrap>>, z: slice<Q, shr, i32<wrap>>, y: slice<O, mut, i32<wrap>>, d: i32<wrap>, t: st<O>) -> (t': st<O>)
where disjoint(R, O), disjoint(Q, O), len(x) == len(y)
{
  %t1 = par_for<O>(out = (y, t)) |%i| {
    %q = i32.div<wrap>(100:i32<wrap>, d)
    %w = i32.add<wrap>(%q, z[0:u64<wrap>])
    %r = i32.add<wrap>(%w, x[%i])
    yield %r
  }
  return (%t1)
}

fn borde<R, O>(x: slice<R, shr, i32<wrap>>, y: slice<O, mut, i32<wrap>>, k: u64<wrap>, todas: bool, t: st<O>) -> (t': st<O>)
where disjoint(R, O), len(x) == len(y)
{
  %n = slice.len(x)
  %t1 = par_for<O>(out = (y, t)) |%i| {
    %a = u64.sub<wrap>(%i, k)
    %b = u64.add<wrap>(%i, k)
    %hay = u64.ge(%i, k)
    %cabe = u64.lt(%b, %n)
    %c = bool.or(%hay, todas)
    %p = gamma(%c, then = {
      yield x[%a]
    }, else = {
      yield 0:i32<wrap>
    })
    %q = gamma(%cabe, then = {
      %w = i32.sub<wrap>(x[%b], %p)
      yield %w
    }, else = {
      yield %p
    })
    ; `%s` se usa como número solo dentro de las ramas, y una no se hace nunca. `%a`, solo para leer.
    %s = u64.sub<wrap>(%i, 7:u64<wrap>)
    %z = gamma(todas, then = {
      %e = cast<i32<wrap>>(%s)
      yield %e
    }, else = {
      %e = cast<i32<wrap>>(%s)
      %g = i32.not<wrap>(%e)
      yield %g
    })
    %r = i32.xor<wrap>(%q, %z)
    yield %r
  }
  return (%t1)
}
"#;

#[test]
fn bucles_por_bloques_y_vuelta_a_vuelta() {
    let m = modulo(BUCLES);
    let u = |x: u64| Value::u64(x);
    for n in [0usize, 1, 2, 255, 256, 257, 700] {
        let r = azar(3 * n + 40, 7);
        let x: Vec<f32> = r.iter().map(|&v| (v % 1000) as f32 / 8.0 - 30.0).collect();
        let xi: Vec<i32> = r.iter().map(|&v| v as i32).collect();
        let j = || r.iter().take(n).map(|v| v % (3 * n + 40) as u32);
        for k in [1u64, 5, 40, 41, 3000, u64::MAX, 0] {
            let v = vec![("x", f32s(x.clone())), ("j", u32s(j())), ("y", f32s(vec![9.0; n])), ("k", u(k))];
            let atrapa = prueba(&m, "salteado", v, 0.0);
            // Lee x[k-1..k-1+n] y x[k].
            let largo = 3 * n as u64 + 40;
            let cabe = (1..largo).contains(&k) && k + (n as u64) < largo + 2;
            assert_eq!(atrapa, n > 0 && !cabe, "{n} {k}");
        }
        if n > 0 {
            // Un índice malo en la última posición de `j`.
            let malos = j().take(n - 1).chain([3 * n as u32 + 40]);
            assert!(prueba(&m, "salteado", vec![("x", f32s(x.clone())), ("j", u32s(malos)), ("y", f32s(vec![9.0; n])), ("k", u(1))], 0.0));
        }
        prueba(&m, "cuenta", vec![("y", u8s(vec![3; n]))], 0.0);
        prueba(&m, "indice", vec![("y", Value::Slice(vec![u(9); n]))], 0.0);
        prueba(&m, "constante", vec![("y", f32s(vec![9.0; n])), ("v", Value::F32(f32::NAN))], 0.0);
        for sobran in [0, 1] {
            prueba(&m, "ramas", vec![("x", i32s(xi[..n].to_vec())), ("y", i32s(vec![9; n + sobran]))], 0.0);
        }
        if n > 0 {
            assert!(prueba(&m, "ramas", vec![("x", i32s(xi[..n].to_vec())), ("y", i32s(vec![9; n - 1]))], 0.0));
        }
        for d in [0u64, 1, 7, 300] {
            let filas = (3 * n + 40) / (d as usize).max(1);
            assert!(!prueba(&m, "filas", vec![("x", f32s(x.clone())), ("y", f32s(vec![9.0; filas.min(50)])), ("d", u(if filas == 0 { 0 } else { d }))], 0.0));
            if d > 0 {
                assert!(prueba(&m, "filas", vec![("x", f32s(x.clone())), ("y", f32s(vec![9.0; filas + 1])), ("d", u(d))], 0.0));
            }
        }
        for k in [0u64, 1, 3, 256, 700, u64::MAX] {
            for todas in [false, true] {
                let v = vec![("x", i32s(xi[..n].to_vec())), ("y", i32s(vec![9; n])), ("k", u(k)), ("todas", Value::Bool(todas))];
                // Con `todas`, la vuelta 0 lee `x[-k]`. Con k = -1, `x[i + 1]` se sale en la última.
                assert_eq!(prueba(&m, "borde", v, 0.0), todas && n > 0 && k != 0, "{n} {k} {todas}");
            }
        }
        for marca in [None, Some(n / 2)] {
            let mut v: Vec<u32> = r[..n].iter().map(|x| x % 13).collect();
            if let Some(p) = marca.filter(|&p| p < n) {
                v[p] = 77;
            }
            prueba(&m, "cruza", vec![("x", u32s(v.clone()))], 0.0);
            prueba(&m, "bandera", vec![("x", u32s(v))], 0.0);
        }
        let n = n.min(60);
        prueba(&m, "local", vec![("x", i32s(xi[..n].to_vec()))], 0.0);
        assert_eq!(prueba(&m, "doble", vec![("y", f32s(vec![9.0; n])), ("v", Value::F32(3.0))], 0.0), n < 2);
        for (d, z) in [(3, 1usize), (0, 1), (3, 0)] {
            let v = vec![
                ("x", i32s(xi[..n].to_vec())),
                ("z", i32s(vec![5; z])),
                ("y", i32s(vec![9; n])),
                ("d", Value::int(d, true, IntWidth::W32, IntSem::Wrap)),
            ];
            // Sin ninguna vuelta no hay división entre cero ni lectura de `z[0]`.
            assert_eq!(prueba(&m, "invariante", v, 0.0), n > 0 && (d == 0 || z == 0), "{n} {d} {z}");
        }
    }
    for b in [-128i128, -3, -2, 0, 9, 124, 125, 127] {
        let i8_ = |v| Value::int(v, true, IntWidth::W8, IntSem::Wrap);
        let v = vec![("x", i32s(0..300)), ("a", i8_(-3)), ("b", i8_(b))];
        prueba(&m, "estrecho", v, 0.0);
    }
    let bloques = |f: &str| prepara(&m, f).unwrap().zonas().iter().map(|z| z.bloques).collect::<Vec<_>>();
    for f in ["salteado", "cuenta", "indice", "constante", "invariante", "estrecho", "ramas", "borde"] {
        assert_eq!(bloques(f), [true], "{f}");
    }
    for f in ["cruza", "bandera"] {
        assert_eq!(bloques(f), [false], "{f}");
    }
    assert_eq!(bloques("filas"), [false, true]);
}

/// Leer o escribir un `u64` byte a byte va en una sola instrucción. Con programas al azar: los
/// bytes en cualquier orden, con otra escritura por medio, y casi siempre con algo cambiado que
/// ya no es una palabra.
#[test]
fn palabras_de_ocho_bytes() {
    let mut juntas = [0; 2];
    for semilla in 0..600 {
        let mut suerte = azar(200, semilla).into_iter();
        let mut elige = |n: usize| suerte.next().unwrap() as usize % n;
        let escribe = elige(2) == 1;
        // Posición y desplazamiento de cada byte. El principio puede dar la vuelta.
        let base = [0u64, 5, u64::MAX - 2][elige(3)];
        let mut bytes: Vec<(u64, usize)> = (0..8).map(|k| (base.wrapping_add(k), 8 * k as usize)).collect();
        for k in (1..8).rev() {
            bytes.swap(k, elige(k + 1));
        }
        let (cambio, cual) = (elige(6), elige(8));
        match cambio {
            0 => bytes[cual].0 = base.wrapping_add(elige(10) as u64),
            1 => bytes[cual].1 = elige(64),
            _ => {}
        }
        let mut t = "module run.palabras v1\nfn f<X, Y>(x: slice<X, shr, u8<wrap>>, y: slice<Y, mut, u8<wrap>>, \
            p: u64<wrap>, q: u64<wrap>, v: u64<wrap>, t0: st<Y>) -> (r: u64<wrap>, t': st<Y>)\nwhere disjoint(X, Y)\n{\n"
            .to_string();
        let mut token = "t0".to_string();
        for (k, (en, bits)) in bytes.iter().enumerate() {
            t += &format!("  %i{k} = u64.add<wrap>(p, {en}:u64<wrap>)\n");
            if escribe {
                let de = if cambio == 2 && k == cual { "q" } else { "v" };
                let (mueve, de) = match bits {
                    0 => (String::new(), de.to_string()),
                    _ => (format!("  %s{k} = u64.shr<wrap>({de}, {bits}:u64<wrap>)\n"), format!("%s{k}")),
                };
                t += &format!("{mueve}  %b{k} = cast<u8<wrap>>({de})\n");
            } else if cambio == 3 {
                // De `y`, que se escribe entre las lecturas y su uso.
                t += &format!("  (%b{k}, %t{k}) = load<Y>(y, %i{k}, {token})\n");
                token = format!("%t{k}");
                if k == cual {
                    t += &format!("  %u = store<Y>(y, q, 7:u8<wrap>, {token})\n");
                    token = "%u".into();
                }
            } else {
                t += &format!("  %b{k} = cast<u8<wrap>>(x[%i{k}])\n");
            }
            if !escribe {
                t += &format!("  %w{k} = cast<u64<wrap>>(%b{k})\n  %d{k} = u64.shl<wrap>(%w{k}, {bits}:u64<wrap>)\n");
            }
        }
        let mut r = "v".to_string();
        if escribe {
            for (k, _) in bytes.iter().enumerate() {
                if cambio == 4 && k == cual {
                    t += &format!("  %m = store<Y>(y, q, 9:u8<wrap>, {token})\n");
                    token = "%m".into();
                }
                t += &format!("  %t{k} = store<Y>(y, %i{k}, %b{k}, {token})\n");
                token = format!("%t{k}");
            }
        } else {
            let mut quedan: Vec<_> = (0..8).map(|k| format!("%d{k}")).collect();
            while quedan.len() > 1 {
                let (a, b) = (quedan.swap_remove(elige(quedan.len())), quedan.swap_remove(elige(quedan.len())));
                t += &format!("  %o{} = u64.or({a}, {b})\n", quedan.len());
                quedan.push(format!("%o{}", quedan.len()));
            }
            r = quedan.remove(0);
            if cambio == 4 {
                // Un byte que hace falta también fuera de la palabra.
                t += &format!("  %z = u64.add<wrap>({r}, %w{cual})\n");
                r = "%z".into();
            }
        }
        t += &format!("  return ({r}, {token})\n}}\n");
        let m = modulo(&t);
        // Si no hay nada en medio, y sin dar la vuelta, tiene que fundirse. Si no, no puede.
        let en_medio = match cambio {
            2 => escribe,
            3 => !escribe,
            4 => !escribe || cual > 0,
            _ => false,
        };
        bytes.sort_by_key(|b| b.1);
        let palabra = base < 99 && (0..8).all(|k| bytes[k] == (base + k as u64, 8 * k)) && !en_medio;
        let junta = prepara(&m, "f").unwrap().instrucciones() < 6;
        assert_eq!(junta, palabra, "{t}");
        juntas[escribe as usize] += junta as usize;
        let largo = 24u64;
        for d in [0, 1, largo - 9, largo - 8, largo - 7, largo, largo + 3, u64::MAX, u64::MAX - 7] {
            let v = vec![
                ("x", u8s((0..largo).map(|k| 200 - 7 * k as u8))),
                ("y", u8s((0..largo).map(|k| 3 * k as u8))),
                ("p", Value::u64(d.wrapping_sub(base))),
                ("q", Value::u64(d.wrapping_add(cual as u64) % largo)),
                ("v", Value::u64(0x8182_8384_f5f6_f7f8)),
            ];
            prueba(&m, "f", v, 0.0);
        }
    }
    assert!(juntas.iter().all(|&n| n > 40), "{juntas:?}");
}

/// Traduce sin fallos todas las funciones del repositorio, o dice por qué no.
#[test]
fn traduce_los_programas_del_repositorio() {
    let (mut si, mut no) = (0, 0);
    let mut dirs: Vec<_> = ["examples", "lib", "benchmarks"].iter().map(|d| Path::new(RAIZ).join(d)).collect();
    while let Some(d) = dirs.pop() {
        for e in fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "osir") {
                let Ok(m) = parse_module(&fs::read_to_string(&p).unwrap()) else { continue };
                let r = verify_module(m);
                if r.has_errors() {
                    continue;
                }
                for f in &r.module.functions {
                    match prepara(&r.module, &f.name) {
                        Ok(_) => si += 1,
                        Err(e) => {
                            assert!(e.contains("osirc run aún no admite"), "{}: {e}", p.display());
                            no += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("{si} funciones traducidas, {no} sin admitir");
    assert!(si > 100, "{si} de {}", si + no);
}

// ---------------------------------------------------------------------------
// Separación de la parte compilada y línea de comandos
// ---------------------------------------------------------------------------

/// Nada de lo que genera código puede depender de `osir-run`, ni al revés.
#[test]
fn la_generacion_de_codigo_no_depende_de_osir_run() {
    let crates = Path::new(RAIZ).join("crates");
    let depende = |c: &str, de: &str| fs::read_to_string(crates.join(c).join("Cargo.toml")).unwrap().contains(&format!("{de} = "));
    for e in fs::read_dir(&crates).unwrap() {
        let c = e.unwrap().file_name().into_string().unwrap();
        if crates.join(&c).join("Cargo.toml").exists() {
            assert_eq!(depende(&c, "osir-run"), c == "osirc", "{c}");
        }
    }
    let propias = fs::read_to_string(crates.join("osir-run/Cargo.toml")).unwrap();
    assert_eq!(propias.split("[dependencies]").nth(1).unwrap().trim(), r#"osir-core = { path = "../osir-core" }"#);
    // En osirc solo lo usa `correr.rs`, que solo se llama con la orden `run`.
    for e in fs::read_dir(crates.join("osirc/src")).unwrap() {
        let p = e.unwrap().path();
        if p.is_file() {
            assert_eq!(fs::read_to_string(&p).unwrap().contains("osir_run"), p.ends_with("correr.rs"), "{}", p.display());
        }
    }
    let main = fs::read_to_string(crates.join("osirc/src/main.rs")).unwrap();
    let (antes, rama) = main.split_once("    if cmd == \"run\" {\n").unwrap();
    let (rama, despues) = rama.split_once("\n    }\n").unwrap();
    assert!(rama.contains("tiempos.salir(correr::run("));
    // Fuera solo está la entrada del vigilante, que no hace nada con las demás órdenes.
    let vigila = "fn main() {\n    if let Some(codigo) = correr::vigila() {\n        process::exit(codigo);\n    }\n";
    assert_eq!((antes.to_string() + despues).replace(vigila, "").matches("correr::").count(), 0);
    // El paso a nativo lanza las órdenes normales: no usa por dentro nada que genere código.
    for f in ["nativo.rs", "recetas.rs", "nativo/guardadas.rs", "nativo/objeto.rs", "nativo/vigilante.rs", "sin_nativo.rs"] {
        let t = fs::read_to_string(crates.join("osirc/src/correr").join(f)).unwrap();
        for otro in ["osir_llvm", "osir_plan", "osir_opt", "crate::"] {
            assert!(!t.contains(otro), "{f}: {otro}");
        }
    }
}

fn osirc(args: &[&str], codigo: i32) -> (String, String) {
    let o: Output = Command::new(env!("CARGO_BIN_EXE_osirc")).args(args).env("OSIRC_RUN_CACHE", "0").output().unwrap();
    assert_eq!(o.status.code(), Some(codigo), "{args:?}: {o:?}");
    (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
}

#[test]
fn linea_de_comandos() {
    let vs = &format!("{RAIZ}/examples/vector_search.osir");
    let rh = &format!("{RAIZ}/examples/rolling_hash.osir");
    let dir = tempfile::tempdir().unwrap();
    let (q, o) = (dir.path().join("q.bin"), dir.path().join("o.bin"));
    fs::write(&q, [1f32, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    let a = format!("--args=query=@{},db=[1,0,0, 0.5,-1,2],scores=zeros:2,dim=3", q.display());
    let (s, e) = osirc(&["run", &a, &format!("--out=scores={}", o.display()), vs], 0);
    assert_eq!((s.as_str(), e.as_str()), ("scores[2] = 1, 4.5\n", ""));
    assert_eq!(fs::read(&o).unwrap(), [1f32, 4.5].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());

    let (s, _) = osirc(&["run", "--args=x=[7,8]", "--repeat=3", rh], 0);
    assert!(s.starts_with("h = 1186\nmediana ") && s.contains("p95") && s.ends_with("3 ejecuciones\n"), "{s}");
    let (s, _) = osirc(&["run", "--explain", vs], 0);
    assert!(s.contains("fold por bloques") && s.contains("par_for vuelta a vuelta: el cuerpo tiene un `fold`"), "{s}");

    let (_, e) = osirc(&["run", "--args=query=[1],db=[1],scores=zeros:2,dim=1", vs], 1);
    assert_eq!(e, "`batch_dot_f32` se ha parado: índice fuera de un slice\n");
    for (a, dice) in [
        ("--args=query=[1]", "Falta el argumento `db`"),
        ("--args=nada=1", "no tiene `nada`"),
        ("--args=query=1,db=[],scores=[],dim=1", "un slice se da como"),
        ("--args=query=[],db=[],scores=[],dim=-1", "no es un valor de u64"),
        ("--repeat=0", "--repeat"),
        ("--function=otra", "no hay ninguna función `otra`"),
    ] {
        let codigo = if a.starts_with("--function") { 1 } else { 2 };
        let (_, e) = osirc(&["run", a, vs], codigo);
        assert!(e.contains(dice), "{a}: {e}");
    }
    let (_, e) = osirc(&["run", "--args=x=zeros:4", "--out=x=/dev/null", rh], 2);
    assert!(e.contains("`x` no es un slice que `rolling_hash` pueda escribir"), "{e}");
}

// ---------------------------------------------------------------------------
// Paso a código nativo
// ---------------------------------------------------------------------------

/// Parámetros de todos los tipos, en registros y en la pila, y un retorno de cada clase.
const FIRMAS: &str = "module run.firmas v1

fn escalares(a: i8<wrap>, b: f32<ieee754>, c: u64<wrap>, d: f64<ieee754>, e: bool, f: i16<wrap>, g: u32<wrap>, h: i64<wrap>, i: u8<wrap>, j: i32<wrap>, k: i8<wrap>, l: u16<wrap>, m: bool, n: f32<ieee754>, o: f32<ieee754>, p: f64<ieee754>, q: f32<ieee754>, r: f32<ieee754>, s: f64<ieee754>, t: f32<ieee754>, u: f64<ieee754>, v: i8<wrap>, w: i64<wrap>) -> (z: f64<ieee754>)
{
  %z0 = cast<f64<ieee754>>(a)
  %p0 = f64.mul<ieee754>(%z0, 3.0:f64<ieee754>)
  %c0 = cast<f64<ieee754>>(b)
  %z1 = f64.add<ieee754>(%p0, %c0)
  %p1 = f64.mul<ieee754>(%z1, 3.0:f64<ieee754>)
  %c1 = cast<f64<ieee754>>(f)
  %z2 = f64.add<ieee754>(%p1, %c1)
  %p2 = f64.mul<ieee754>(%z2, 3.0:f64<ieee754>)
  %c2 = cast<f64<ieee754>>(i)
  %z3 = f64.add<ieee754>(%p2, %c2)
  %p3 = f64.mul<ieee754>(%z3, 3.0:f64<ieee754>)
  %c3 = cast<f64<ieee754>>(j)
  %z4 = f64.add<ieee754>(%p3, %c3)
  %p4 = f64.mul<ieee754>(%z4, 3.0:f64<ieee754>)
  %c4 = cast<f64<ieee754>>(k)
  %z5 = f64.add<ieee754>(%p4, %c4)
  %p5 = f64.mul<ieee754>(%z5, 3.0:f64<ieee754>)
  %c5 = cast<f64<ieee754>>(l)
  %z6 = f64.add<ieee754>(%p5, %c5)
  %p6 = f64.mul<ieee754>(%z6, 3.0:f64<ieee754>)
  %c6 = cast<f64<ieee754>>(t)
  %z7 = f64.add<ieee754>(%p6, %c6)
  %p7 = f64.mul<ieee754>(%z7, 3.0:f64<ieee754>)
  %z8 = f64.add<ieee754>(%p7, u)
  %p8 = f64.mul<ieee754>(%z8, 3.0:f64<ieee754>)
  %c8 = cast<f64<ieee754>>(v)
  %z9 = f64.add<ieee754>(%p8, %c8)
  %p9 = f64.mul<ieee754>(%z9, 3.0:f64<ieee754>)
  %c9 = cast<f64<ieee754>>(w)
  %z10 = f64.add<ieee754>(%p9, %c9)
  %zb = select(m, %z10, 0.0:f64<ieee754>)
  return (%zb)
}

fn slices<R, Q, O, P>(x: slice<R, shr, i16<wrap>>, z: slice<Q, shr, bool>, y: slice<O, mut, f64<ieee754>>, w: slice<P, mut, u8<wrap>>, k: i16<wrap>, t: st<O>, u: st<P>) -> (r: i16<wrap>, t': st<O>, u': st<P>)
where disjoint(R, O), disjoint(Q, O), disjoint(R, P), disjoint(Q, P), disjoint(O, P)
{
  %t2 = par_for<O>(out = (y, t)) |%i| {
    %v = i16.mul<wrap>(x[%i], k)
    %r = cast<f64<ieee754>>(%v)
    yield %r
  }
  %u2 = par_for<P>(out = (w, u)) |%i| {
    %r = select(z[%i], 7:u8<wrap>, 9:u8<wrap>)
    yield %r
  }
  %n = slice.len(x)
  %s = fold<+, i16<wrap>>(0..%n, init = 0:i16<wrap>) |%i| { yield x[%i] }
  return (%s, %t2, %u2)
}

fn pregunta<R>(x: slice<R, shr, f32<ieee754>>, v: f32<ieee754>) -> (r: bool)
{
  %a = f32.lt(x[0], v)
  return (%a)
}

fn medio(v: f32<ieee754>) -> (r: f32<ieee754>)
{
  %a = f32.mul<ieee754>(v, 0.5:f32<ieee754>)
  return (%a)
}

fn ramas<R, O>(x: slice<R, shr, i32<wrap>>, y: slice<O, mut, i32<wrap>>, t: st<O>) -> (t': st<O>)
where disjoint(R, O)
{
  %t2 = par_for<O>(out = (y, t)) |%i| {
    %v = i32.add<wrap>(x[%i], 0:i32<wrap>)
    %c = i32.gt(%v, 100:i32<wrap>)
    %r = gamma(%c, then = {
      %d = i32.mul<wrap>(%v, 3:i32<wrap>)
      yield %d
    }, else = {
      %e = i32.add<wrap>(%v, 5:i32<wrap>)
      yield %e
    })
    yield %r
  }
  return (%t2)
}
";

fn en(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_osirc"));
    c.arg("run").args(args).env("TMPDIR", dir).env("OSIRC_RUN_CACHE", "0");
    c
}

fn vacio(dir: &Path) {
    let hay: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    assert!(hay.is_empty(), "quedan {hay:?}");
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn el_nativo_da_lo_mismo_que_el_interprete() {
    modulo(FIRMAS);
    let (dir, tmp) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let f = dir.path().join("firmas.osir");
    fs::write(&f, FIRMAS).unwrap();
    let f = f.to_str().unwrap();
    let casos = [
        ("escalares", "a=-5,b=1.5,c=7,d=-2.25,e=true,f=-300,g=4000000000,h=-9,i=200,j=-70000,k=-128,l=65535,m=true,n=0.5,o=-8,p=3.25,q=6,r=7.5,s=-1,t=2.5,u=9.75,v=-1,w=-4"),
        ("slices", "x=[-300,5,32767],z=[true,false],y=zeros:3,w=zeros:2,k=-7"),
        ("pregunta", "x=[1.5],v=2"),
        ("pregunta", "x=[1.5],v=1"),
        ("medio", "v=-3"),
        ("ramas", "x=[100,101,-7],y=zeros:3"),
        // Se paran: el motivo tiene que ser el mismo.
        ("pregunta", "x=[],v=1"),
        ("ramas", "x=[1],y=zeros:2"),
    ];
    std::thread::scope(|s| {
        for (n, a) in casos {
            let tmp = tmp.path();
            s.spawn(move || {
                let corre = |modo| {
                    let modo = format!("--native={modo}");
                    let o = en(tmp, &[&modo, &format!("--function={n}"), &format!("--args={a}"), f]).output().unwrap();
                    (o.status.code(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
                };
                let (i, v) = (corre("off"), corre("only"));
                assert!(matches!(i.0, Some(0 | 1)), "{n}: {i:?}");
                assert_eq!(i, v, "{n} {a}");
            });
        }
    });
    vacio(tmp.path());
}

/// LLVM resuelve estas sumas con una fórmula. Interpretadas tardarían minutos.
const LARGAS: &str = "module run.largas v1

fn seguida(n: u64<wrap>) -> (h: u64<wrap>)
{
  %h = theta_while(max = n, init = 0:u64<wrap>) |%i, %a| {
    %b = u64.add<wrap>(%a, %i)
    yield (continue = true, next_acc = %b)
  }
  return (%h)
}

fn bloques(n: u64<wrap>) -> (h: u64<wrap>)
{
  %h = fold<+, u64<wrap>>(0..n, init = 0:u64<wrap>) |%i| { yield %i }
  return (%h)
}
";

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn pasa_a_nativo_si_el_trabajo_dura() {
    modulo(LARGAS);
    let (dir, tmp) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let f = dir.path().join("largas.osir");
    fs::write(&f, LARGAS).unwrap();
    let n = 5_000_000_000_000u64;
    let suma = (n as u128 * (n as u128 - 1) / 2) as u64;
    std::thread::scope(|s| {
        for nombre in ["seguida", "bloques"] {
            let (tmp, f) = (tmp.path(), f.to_str().unwrap());
            s.spawn(move || {
                // La primera cambia a medias; las otras empiezan ya en nativo.
                let a = [&format!("--function={nombre}")[..], &format!("--args=n={n}"), "--repeat=3", f];
                let o = en(tmp, &a).output().unwrap();
                let s = String::from_utf8(o.stdout).unwrap();
                assert!(s.starts_with(&format!("h = {suma}\nmediana ")), "{s}");
                assert!(s.ends_with(" 3 ejecuciones, 3 en nativo\n"), "{s}");
            });
        }
    });
    vacio(tmp.path());
}

/// Da `pasadas` por un buffer de `n` bytes y lee en `i`: atrapa al final si no existe.
const MUCHA_MEMORIA: &str = "module run.mucha v1

fn recibida<C>(c: slice<C, mut, u8<wrap>>, pasadas: u64<wrap>, i: u64<wrap>, t: st<C>) -> (r: u8<wrap>, t': st<C>)
{
  %n = slice.len(c)
  %t1 = theta_while(max = pasadas, init = t) |%k, %u| {
    %u1 = theta_while(max = %n, init = %u) |%j, %b| {
      (%v, %b0) = load<C>(c, %j, %b)
      %p = cast<u8<wrap>>(%k)
      %x = u8.xor(%v, %p)
      %v1 = u8.mul<wrap>(%x, 5:u8<wrap>)
      %b1 = store<C>(c, %j, %v1, %b0)
      yield (continue = true, next_acc = %b1)
    }
    yield (continue = true, next_acc = %u1)
  }
  (%r, %t2) = load<C>(c, i, %t1)
  return (%r, %t2)
}

fn pedida(n: u64<wrap>, pasadas: u64<wrap>, i: u64<wrap>, w: st<world>) -> (r: u8<wrap>, w': st<world>)
{
  (%c, %s) = region.alloc<L>(n, u8<wrap>)
  (%r, %s1) = call recibida<L>(%c, pasadas, i, %s)
  %w1 = region.escape(L -> world, %s1, w)
  return (%r, %w1)
}
";

/// Con mucha memoria, el intérprete se aparta si el nativo ya está en marcha. Acabe quien acabe, el
/// resultado, y el motivo si atrapa, son los de siempre.
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn con_mucha_memoria_da_lo_mismo() {
    modulo(MUCHA_MEMORIA);
    let dir = tempfile::tempdir().unwrap();
    let (f, g) = (dir.path().join("mucha.osir"), dir.path().join("guardadas"));
    fs::write(&f, MUCHA_MEMORIA).unwrap();
    let corre = |modo: &str, funcion: &str, args: &str| {
        let a = [&format!("--native={modo}")[..], &format!("--function={funcion}"), &format!("--args={args}"), "--repeat=1", f.to_str().unwrap()];
        let o = en(dir.path(), &a).env("OSIRC_RUN_CACHE", &g).output().unwrap();
        (o.status.code(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
    };
    let n = 8 << 20;
    for (funcion, c) in [("recibida", format!("c=zeros:{n}")), ("pedida", format!("n={n}"))] {
        // Deja la biblioteca guardada: las siguientes empiezan con los dos a la vez.
        assert_eq!(corre("only", funcion, &format!("{},pasadas=1,i=0", c.replace(&n.to_string(), "1"))).0, Some(0));
        let r = |s: &str| s.lines().next().unwrap().to_string();
        let (bien, espera) = (format!("{c},pasadas=60,i=7"), corre("off", funcion, &format!("{c},pasadas=60,i=7")));
        let (codigo, s, _) = corre("auto", funcion, &bien);
        assert_eq!((codigo, r(&s)), (Some(0), r(&espera.1)), "{funcion}");
        let mal = corre("auto", funcion, &format!("{c},pasadas=20,i={n}"));
        assert!(mal.0 == Some(1) && mal.2.contains("índice"), "{funcion}: {mal:?}");
    }
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn sin_clang_o_interrumpido() {
    use std::time::Duration;
    let (nada, tmp) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let h = format!("{RAIZ}/examples/rolling_hash.osir");
    // Sin clang se sigue interpretando, y `only` dice qué falta.
    let o = en(tmp.path(), &["--args=x=zeros:3000000", &h]).env("PATH", nada.path()).output().unwrap();
    assert!(o.status.success() && o.stderr.is_empty(), "{o:?}");
    let o = en(tmp.path(), &["--native=only", "--args=x=[1]", &h]).env("PATH", nada.path()).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8(o.stderr).unwrap().contains("clang"));
    vacio(tmp.path());

    // Con la compilación en marcha, la señal acaba con todo y no deja ficheros. El `clang`
    // de mentira deja un temporal, como el de verdad, no termina nunca y dice cuándo ha arrancado.
    let falso = tempfile::tempdir().unwrap();
    let (clang, listo) = (falso.path().join("clang"), falso.path().join("listo"));
    fs::write(&clang, format!("#!/bin/sh\n: > \"$TMPDIR/a-medias.o\"\necho $$ > {0}.n && mv {0}.n {0}\nexec sleep 600\n", listo.display())).unwrap();
    use std::os::unix::{fs::PermissionsExt, process::{CommandExt, ExitStatusExt}};
    fs::set_permissions(&clang, fs::Permissions::from_mode(0o755)).unwrap();
    let ruta = format!("{}:/usr/bin:/bin", falso.path().display());
    for senal in ["INT", "TERM"] {
        let _ = fs::remove_file(&listo);
        let mut c = en(tmp.path(), &["--native=only", "--args=x=[1]", &h]);
        // Quien lanza las pruebas en segundo plano deja SIGINT ignorada, y `run` lo respeta.
        // SAFETY: signal se puede usar entre fork y exec.
        unsafe {
            c.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                Ok(())
            });
        }
        // También cuando compila dentro de la carpeta de las guardadas.
        let g = nada.path().join("guardadas");
        if senal == "TERM" {
            c.env("OSIRC_RUN_CACHE", &g);
        }
        let mut p = c.env("PATH", &ruta).spawn().unwrap();
        while !listo.exists() {
            assert!(p.try_wait().unwrap().is_none());
            std::thread::sleep(Duration::from_millis(5));
        }
        let pid = fs::read_to_string(&listo).unwrap();
        let manda = |s: &str, a: &str| Command::new("kill").args([s, a.trim()]).output().unwrap().status.success();
        assert!(manda(&format!("-{senal}"), &p.id().to_string()));
        let desde = std::time::Instant::now();
        let e = loop {
            if let Some(e) = p.try_wait().unwrap() {
                break e;
            }
            assert!(desde.elapsed() < Duration::from_secs(60), "{senal} no lo para");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(e.signal(), Some(if senal == "INT" { 2 } else { 15 }));
        // Con la máquina cargada, el sistema tarda un momento en retirarlo.
        let desde = std::time::Instant::now();
        while manda("-0", &pid) {
            assert!(desde.elapsed() < Duration::from_secs(60), "sigue el proceso {pid}");
            std::thread::sleep(Duration::from_millis(5));
        }
        vacio(tmp.path());
        assert_eq!(g.exists(), senal == "TERM");
        if g.exists() {
            vacio(&g);
        }
    }
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn guarda_la_biblioteca_para_la_proxima_vez() {
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, SystemTime};
    let t = tempfile::tempdir().unwrap();
    let [tmp, bin, g] = ["tmp", "bin", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    fs::create_dir(&bin).unwrap();
    // Un `clang` que apunta cada llamada y llama al de verdad.
    let de_verdad = Command::new("sh").args(["-c", "command -v clang"]).output().unwrap().stdout;
    let (clang, notas) = (bin.join("clang"), t.path().join("notas"));
    let guion = "#!/bin/sh\necho x >> 'NOTAS'\nexec 'CLANG' \"$@\"\n"
        .replace("NOTAS", notas.to_str().unwrap())
        .replace("CLANG", String::from_utf8(de_verdad).unwrap().trim());
    fs::write(&clang, guion).unwrap();
    fs::set_permissions(&clang, fs::Permissions::from_mode(0o755)).unwrap();
    let ruta = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let f = t.path().join("p.osir");
    let fuente = fs::read_to_string(format!("{RAIZ}/examples/rolling_hash.osir")).unwrap();
    fs::write(&f, &fuente).unwrap();

    let orden = || {
        let mut c = en(&tmp, &["--native=only", "--args=x=[7,8]", f.to_str().unwrap()]);
        c.env("PATH", &ruta).env("OSIRC_RUN_CACHE", &g);
        c
    };
    let bien = |o: Output| assert_eq!(String::from_utf8(o.stdout).unwrap(), "h = 1186\n", "{:?}", String::from_utf8(o.stderr));
    // Ejecuta y dice si ha compilado.
    let compila = || {
        let n = || fs::read(&notas).map_or(0, |b| b.len());
        let antes = n();
        bien(orden().output().unwrap());
        vacio(&tmp);
        n() > antes
    };
    let entradas = || {
        let mut v: Vec<_> = fs::read_dir(&g).unwrap().map(|e| e.unwrap().path()).collect();
        v.sort();
        v
    };

    // Varios a la vez: todos bien, una sola entrada y nada a medias.
    let ps: Vec<_> = (0..4).map(|_| orden().stdout(std::process::Stdio::piped()).spawn().unwrap()).collect();
    ps.into_iter().for_each(|p| bien(p.wait_with_output().unwrap()));
    vacio(&tmp);
    let una = entradas();
    assert_eq!(una.len(), 1, "{una:?}");
    let mut hay: Vec<_> = fs::read_dir(&una[0]).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    hay.sort();
    assert_eq!(hay, ["programa.h", "programa.lib", "suma"]);
    assert!(!compila(), "tenía que usar la guardada");

    // Un fichero dañado se descarta sin cargarlo.
    let lib = una[0].join("programa.lib");
    let b = fs::read(&lib).unwrap();
    fs::write(&lib, &b[..b.len() / 2]).unwrap();
    assert!(compila() && !compila());
    assert_eq!(entradas(), una);

    // Otro programa va aparte. Al guardarlo se borra lo que lleva mucho sin usarse, y nada más.
    let hace = |dias: u64| SystemTime::now() - Duration::from_secs(dias * 24 * 3600);
    let ponle = |p: &Path, t| fs::File::open(p).unwrap().set_modified(t).unwrap();
    for n in ["nueva-vieja", "nueva-reciente", "ajena"] {
        fs::create_dir(g.join(n)).unwrap();
    }
    ponle(&g.join("nueva-vieja"), hace(2));
    ponle(&g.join("ajena"), hace(400));
    ponle(&una[0], hace(29));
    assert!(!compila(), "usarla la renueva");
    fs::write(&f, format!("{fuente}\n; otro\n")).unwrap();
    assert!(compila());
    assert!(una[0].exists() && !g.join("nueva-vieja").exists());
    assert_eq!(entradas().len(), 4);
    ponle(&una[0], hace(31));
    fs::write(&f, format!("{fuente}\n; y otro\n")).unwrap();
    assert!(compila());
    assert!(!una[0].exists() && g.join("ajena").exists() && g.join("nueva-reciente").exists());

    // Si otros pueden escribir en la carpeta, ni se usa ni se guarda nada.
    let antes = entradas();
    fs::set_permissions(&g, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(compila() && compila());
    assert_eq!(entradas(), antes);
}

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn clang_termina_aunque_run_acabe_antes() {
    use std::os::unix::{fs::PermissionsExt, process::ExitStatusExt};
    use std::time::{Duration, Instant};
    let t = tempfile::tempdir().unwrap();
    let [tmp, bin, g] = ["tmp", "bin", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    fs::create_dir(&bin).unwrap();
    let h = format!("{RAIZ}/examples/rolling_hash.osir");
    // Un `clang` que apunta quién es, deja un temporal y no empieza hasta que existe `sigue`.
    let de_verdad = Command::new("sh").args(["-c", "command -v clang"]).output().unwrap().stdout;
    let (clang, notas, sigue) = (bin.join("clang"), t.path().join("notas"), t.path().join("sigue"));
    let guion = "#!/bin/sh\n: > \"$TMPDIR/a-medias.o\"\necho $$ >> 'NOTAS'\nwhile [ ! -e 'SIGUE' ]; do sleep 0.02; done\nexec 'CLANG' \"$@\"\n"
        .replace("NOTAS", notas.to_str().unwrap())
        .replace("SIGUE", sigue.to_str().unwrap())
        .replace("CLANG", String::from_utf8(de_verdad).unwrap().trim());
    fs::write(&clang, guion).unwrap();
    fs::set_permissions(&clang, fs::Permissions::from_mode(0o755)).unwrap();
    let ruta = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let orden = |args: &[&str]| {
        let mut c = en(&tmp, args);
        c.env("PATH", &ruta).env("OSIRC_RUN_CACHE", &g);
        c
    };
    let espera = |que: &str, f: &dyn Fn() -> bool| {
        let desde = Instant::now();
        while !f() {
            assert!(desde.elapsed() < Duration::from_secs(60), "{que}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let hay = || -> Vec<String> {
        let mut v: Vec<_> = fs::read_dir(&g).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    };
    let pids = || fs::read_to_string(&notas).unwrap_or_default();
    let vivos = || {
        let vive = |p: &&str| Command::new("kill").args(["-0", *p]).output().unwrap().status.success();
        pids().lines().filter(vive).count()
    };
    // Dura más del umbral y acaba, porque `clang` no avanza.
    let largo = ["--args=x=zeros:10000000", &h];
    let bien = |o: Output| {
        assert!(o.status.success() && o.stdout.starts_with(b"h = ") && o.stderr.is_empty(), "{o:?}");
        o.stdout
    };

    // `run` vuelve con el resultado y la compilación queda a medias. Al terminar, se guarda.
    let salida = bien(orden(&largo).output().unwrap());
    let a_medias = hay();
    assert!(a_medias.len() == 1 && a_medias[0].starts_with("nueva-"), "{a_medias:?}");
    fs::write(&sigue, "").unwrap();
    espera("no se guarda", &|| hay().iter().all(|n| n.len() == 64));
    assert_eq!(hay().len(), 1);
    espera("sigue vivo", &|| vivos() == 0);
    let antes = pids();
    assert_eq!(bien(orden(&["--native=only", largo[0], largo[1]]).output().unwrap()), salida);
    assert_eq!(pids(), antes, "tenía que usar la guardada");
    vacio(&tmp);
    fs::remove_dir_all(&g).unwrap();
    fs::remove_file(&sigue).unwrap();

    // Con otras dos en marcha no se deja una tercera.
    for n in ["nueva-a", "nueva-b"] {
        fs::create_dir_all(g.join(n)).unwrap();
    }
    fs::set_permissions(&g, fs::Permissions::from_mode(0o700)).unwrap();
    bien(orden(&largo).output().unwrap());
    assert_eq!(hay(), ["nueva-a", "nueva-b"]);
    espera("sigue vivo", &|| vivos() == 0);

    // Un vigilante sin padre corta al pasar el tiempo máximo, con todo lo que cuelga de él.
    let vigila = |dir: &Path, tope: &str| {
        let [d, e] = [dir.to_path_buf(), g.join("0".repeat(64))].map(|p| p.display().to_string());
        orden(&["--vigila", "0", tope, &d, &e, "biblioteca", "--threads=1", &h]).output().unwrap()
    };
    let antes = pids().lines().count();
    assert_eq!(vigila(&g.join("nueva-a"), "300").status.signal(), Some(9));
    assert!(pids().lines().count() > antes, "no ha llegado a `clang`");
    espera("sigue vivo", &|| vivos() == 0);
    assert_eq!(hay(), ["nueva-b"]);

    // Si la compilación falla, tampoco queda nada. Y nunca borra una carpeta que no es suya.
    fs::write(&clang, "#!/bin/sh\nexit 1\n").unwrap();
    assert_eq!(vigila(&g.join("nueva-b"), "60000").status.code(), Some(1));
    let ajena = t.path().join("ajena");
    fs::create_dir(&ajena).unwrap();
    vigila(&ajena, "60000");
    assert!(ajena.exists());
    vacio(&g);
    vacio(&tmp);
}

/// Escribe sus argumentos y 16 bytes de la entrada, y sale con el número de argumentos más dos.
/// Atrapa con menos de dos.
const PROGRAMA: &str = "module run.programa v1

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  (%n, %e0, %w0) = io.write(1:i32<wrap>, argv, w)
  %dos = u64.min(argi[3:u64<wrap>], 0:u64<wrap>)
  (%b, %s0) = region.alloc<B>(16:u64<wrap>, u8<wrap>)
  (%k, %e1, %s1, %w1) = io.read(0:i32<wrap>, %b, 0:u64<wrap>, %s0, %w0)
  (%m, %e2, %s2, %w2) = io.write(1:i32<wrap>, %b, %s1, %w1)
  %e3 = u32.or(%e0, %e1)
  %e4 = u32.or(%e3, %e2)
  %bien = u32.eq(%e4, 0:u32<wrap>)
  %l = slice.len(argi)
  %lq = u64.add<wrap>(%l, %dos)
  %c = cast<u32<wrap>>(%lq)
  %code = select(%bien, %c, 200:u32<wrap>)
  %w3 = region.escape(B -> world, %s2, %w2)
  return (%code, sa, %w3)
}
";

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn ejecuta_un_programa_con_main() {
    use std::io::{Read, Write};
    use std::os::unix::{fs::MetadataExt, process::ExitStatusExt};
    use std::process::Stdio;
    let t = tempfile::tempdir().unwrap();
    let [tmp, g] = ["tmp", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    let f = t.path().join("p.osir");
    fs::write(&f, PROGRAMA).unwrap();
    let f = f.to_str().unwrap();
    let corre = |guarda: bool, args: &[&str]| {
        let mut c = en(&tmp, &[f, "--"]);
        if guarda {
            c.env("OSIRC_RUN_CACHE", &g);
        }
        let mut p = c.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        // El programa que atrapa no la lee.
        let _ = p.stdin.take().unwrap().write_all(b"hola");
        p.wait_with_output().unwrap()
    };
    let libs = || {
        let v: Vec<_> = guardadas(&g).iter().map(|n| fs::metadata(g.join(n).join("programa.lib")).unwrap().ino()).collect();
        assert_eq!(v.len(), 1, "{v:?}");
        v
    };
    // Compilado sin guardarlo, interpretado mientras se compila y ya guardado: siempre lo mismo.
    for vez in 0..3 {
        let guarda = vez > 0;
        let o = corre(guarda, &["uno", "--dos", "a b"]);
        assert_eq!(o.status.code(), Some(5), "{o:?}");
        assert_eq!(o.stdout, format!("{f}uno--dosa bhola{}", "\0".repeat(12)).into_bytes());
        assert!(o.stderr.is_empty(), "{o:?}");
        assert_eq!(g.exists(), guarda);
        if vez == 1 {
            espera_a_guardarlas(&g, 1);
        }
        // Una trampa acaba como en el ejecutable de `build-exe`.
        let antes = guarda.then(libs);
        let o = corre(guarda, &[]);
        assert!(matches!(o.status.signal(), Some(libc::SIGTRAP | libc::SIGILL)), "{o:?}");
        assert_eq!((&o.stdout[..], &o.stderr[..]), (f.as_bytes(), &b""[..]));
        vacio(&tmp);
        assert_eq!(antes, guarda.then(libs), "se ha vuelto a compilar");
    }
    let o = en(&tmp, &["--native=off", f]).stdin(Stdio::null()).output().unwrap();
    assert!(matches!(o.status.signal(), Some(libc::SIGTRAP | libc::SIGILL)), "{o:?}");
    assert_eq!(String::from_utf8(o.stderr).unwrap(), "`main` se ha parado: índice fuera de un slice\n");

    // Una señal acaba con el programa y no deja nada: compilado, interpretado y ya guardado.
    let otra = t.path().join("otra");
    for guarda in [None, Some(&otra), Some(&g)] {
        let mut c = en(&tmp, &[f, "--", "uno", "dos"]);
        if let Some(g) = guarda {
            c.env("OSIRC_RUN_CACHE", g);
        }
        let mut p = c.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (entrada, mut salida) = (p.stdin.take().unwrap(), p.stdout.take().unwrap());
        // Ya está en marcha: espera su entrada, que no llega.
        salida.read_exact(&mut [0]).unwrap();
        assert!(Command::new("kill").args(["-TERM", &p.id().to_string()]).status().unwrap().success());
        assert_eq!(p.wait().unwrap().signal(), Some(libc::SIGTERM));
        let mut resto = vec![];
        salida.read_to_end(&mut resto).unwrap();
        assert_eq!(resto, format!("{f}unodos").as_bytes()[1..]);
        drop(entrada);
        vacio(&tmp);
    }
    // Lo que se estaba compilando se guarda igual.
    espera_a_guardarlas(&otra, 1);

    let (s, _) = osirc(&["run", "--explain", f], 0);
    assert!(s.starts_with("main: se interpreta mientras se compila\nmain: "), "{s}");
    for (a, codigo, dice) in [
        (&["--args=argv=[]", f][..], 2, "`main` es un programa y no admite --args"),
        (&["--repeat=2", f], 2, "no admite --repeat"),
        (&["--native=off", "--args=argv=[],argi=[]", f], 2, "`main` es un programa y no admite --args"),
        (&[&format!("{RAIZ}/examples/rolling_hash.osir"), "--", "x"], 2, "Usa --args"),
    ] {
        let (_, e) = osirc(&[&["run"], a].concat(), codigo);
        assert!(e.contains(dice), "{a:?}: {e}");
    }
    let nada = tempfile::tempdir().unwrap();
    // Sin `clang` se interpreta, y si se pide solo nativo, se dice.
    let sin = |a: &[&str]| en(&tmp, a).env("PATH", nada.path()).stdin(Stdio::null()).output().unwrap();
    assert_eq!(sin(&[f, "--", "uno", "dos"]).status.code(), Some(4));
    let o = sin(&["--native=only", f]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8(o.stderr).unwrap().contains("`main`: `build-lib` ha fallado"));
    vacio(&tmp);
}

/// Las bibliotecas guardadas y las que están a medias.
fn guardadas(g: &Path) -> Vec<String> {
    let hay = fs::read_dir(g).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap());
    hay.collect()
}

/// Espera a que haya `n` bibliotecas guardadas o más, y nada a medias.
fn espera_a_guardarlas(g: &Path, n: usize) {
    let desde = std::time::Instant::now();
    loop {
        let hay = guardadas(g);
        if hay.len() >= n && hay.iter().all(|x| x.len() == 64) {
            return;
        }
        assert!(desde.elapsed().as_secs() < 90, "{hay:?}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Una biblioteca, y un programa que escribe la suma de los números de 0 a N.
const TRIANGULO: &str = "
fn triangulo(n: u64<wrap>) -> (s: u64<wrap>)
{
  %s = fold<+, u64<wrap>>(0:u64<wrap>..n, init = 0:u64<wrap>) |%i| {
    yield %i
  }
  return (%s)
}

; Nadie usa sobra.
fn sobra(n: u64<wrap>) -> (s: u64<wrap>)
{
  return (n)
}

template doble(VECES) {
fn result(n: u64<wrap>) -> (s: u64<wrap>)
{
  %s = u64.mul<wrap>(n, VECES:u64<wrap>)
  return (%s)
}
}
specialize doble_2 = doble(2)
";
const USA_TRIANGULO: &str = "module run.usa v1

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  (%b, %s0) = region.alloc<B>(1:u64<wrap>, u64<wrap>)
  %t = call triangulo(N:u64<wrap>)
  %s1 = store<B>(%b, 0:u64<wrap>, %t, %s0)
  (%x, %u0) = region.view<B -> V, u8<wrap>>(%b, %s1)
  (%k, %e, %u1, %w1) = io.write(1:i32<wrap>, %x, %u0, w)
  %w2 = region.escape(V -> world, %u1, %w1)
  return (%e, sa, %w2)
}
";

/// Un programa nuevo empieza sin esperar a `clang`, y su biblioteca solo se compila una vez.
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn la_biblioteca_de_un_programa_se_compila_una_vez() {
    use std::os::unix::fs::PermissionsExt;
    let t = tempfile::tempdir().unwrap();
    let [tmp, bin, g] = ["tmp", "bin", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    fs::create_dir(&bin).unwrap();
    let recetas = t.path().join("r.osir");
    fs::write(&recetas, TRIANGULO).unwrap();
    let recetas = format!("--recipes={}", recetas.display());
    // Un `clang` que apunta cada llamada y no empieza hasta que existe `sigue`.
    let de_verdad = Command::new("sh").args(["-c", "command -v clang"]).output().unwrap().stdout;
    let (clang, notas, sigue) = (bin.join("clang"), t.path().join("notas"), t.path().join("sigue"));
    let guion = "#!/bin/sh\nprintf x >> 'NOTAS'\nwhile [ ! -e 'SIGUE' ]; do sleep 0.02; done\nexec 'CLANG' \"$@\"\n"
        .replace("NOTAS", notas.to_str().unwrap())
        .replace("SIGUE", sigue.to_str().unwrap())
        .replace("CLANG", String::from_utf8(de_verdad).unwrap().trim());
    fs::write(&clang, guion).unwrap();
    fs::set_permissions(&clang, fs::Permissions::from_mode(0o755)).unwrap();
    let ruta = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let corre = |n: u64, args: &[&str]| {
        let f = t.path().join(format!("p{n}.osir"));
        fs::write(&f, USA_TRIANGULO.replace("N:", &format!("{n}:"))).unwrap();
        let o = en(&tmp, args).arg(&recetas).arg(&f).env("PATH", &ruta).env("OSIRC_RUN_CACHE", &g).output().unwrap();
        assert!(o.status.success() && o.stderr.is_empty(), "{o:?}");
        o.stdout
    };
    let suma = |n: u64| (n * (n - 1) / 2).to_le_bytes().to_vec();
    let a_medias = || guardadas(&g).iter().filter(|n| n.len() < 64).count();
    let falta = |n| String::from_utf8(corre(n, &["--explain"])).unwrap().contains("por compilar: triangulo");

    assert!(falta(1000));
    assert_eq!(corre(1000, &[]), suma(1000));
    assert_eq!(a_medias(), 2, "el programa y la biblioteca");
    fs::write(&sigue, "").unwrap();
    espera_a_guardarlas(&g, 2);
    fs::remove_file(&sigue).unwrap();
    // La biblioteca lleva todas sus funciones; el programa, sin las que no nombra nadie.
    let cabeceras = || guardadas(&g).into_iter().filter_map(|n| fs::read_to_string(g.join(n).join("programa.h")).ok());
    let mut cuales: Vec<_> = cabeceras().map(|h| ["main(", "triangulo(", "sobra(", "doble_2("].map(|f| h.contains(f))).collect();
    cuales.sort();
    assert_eq!(cuales, [[false, true, true, true], [true, true, false, true]]);
    // Otro programa la encuentra hecha: solo falta el suyo.
    assert!(!falta(2000));
    assert_eq!(corre(2000, &[]), suma(2000));
    assert_eq!(a_medias(), 1, "el programa");
    fs::write(&sigue, "").unwrap();
    espera_a_guardarlas(&g, 3);
    // Los demás tampoco compilan más que lo suyo.
    let llamadas = || fs::read(&notas).unwrap().len();
    let antes = llamadas();
    assert_eq!(corre(3000, &["--native=only"]), suma(3000));
    let una = llamadas() - antes;
    assert_eq!(corre(4000, &["--native=only"]), suma(4000));
    assert_eq!(llamadas() - antes - una, una);
    // Una para el programa y otra para enlazarlo, que en macOS con ARM64 no hace falta. En x86-64 también
    // se llama para elegir las opciones.
    let clang = if cfg!(target_arch = "x86_64") { una } else { 1 + !cfg!(target_os = "macos") as usize };
    assert_eq!(una, clang);
    assert_eq!((corre(1000, &[]), corre(2000, &[]), corre(3000, &[])), (suma(1000), suma(2000), suma(3000)));
    assert_eq!(llamadas(), antes + 2 * una);
    let hay = guardadas(&g).into_iter().flat_map(|n| fs::read_dir(g.join(n)).unwrap());
    let mut hay: Vec<_> = hay.map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    hay.sort();
    assert_eq!(hay, [vec!["programa.h"; 5], vec!["programa.lib"; 5], vec!["suma"; 5]].concat());
    vacio(&tmp);
}

/// Una función que llama a otra, y otra aparte.
const VARIAS: &str = "module run.varias v1

fn doble(n: u64<wrap>) -> (r: u64<wrap>)
{
  %r = u64.add<wrap>(n, n)
  return (%r)
}

fn cuadruple(n: u64<wrap>) -> (r: u64<wrap>)
{
  %a = call doble(n)
  %r = call doble(%a)
  return (%r)
}

fn triple(n: u64<wrap>) -> (r: u64<wrap>)
{
  %r = u64.mul<wrap>(n, 3:u64<wrap>)
  return (%r)
}
";

/// Solo se compila aquello a lo que llega la función, y cada una se guarda aparte.
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn de_un_modulo_solo_se_compila_lo_que_se_ejecuta() {
    modulo(VARIAS);
    let t = tempfile::tempdir().unwrap();
    let [tmp, g] = ["tmp", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    let f = t.path().join("p.osir");
    fs::write(&f, VARIAS).unwrap();
    let corre = |n: &str| {
        let o = en(&tmp, &["--native=only", &format!("--function={n}"), "--args=n=50000", f.to_str().unwrap()])
            .env("OSIRC_RUN_CACHE", &g).output().unwrap();
        assert!(o.status.success() && o.stderr.is_empty(), "{o:?}");
        String::from_utf8(o.stdout).unwrap()
    };
    let cuales = || {
        let hay = guardadas(&g).into_iter().map(|n| fs::read_to_string(g.join(n).join("programa.h")).unwrap());
        let mut v: Vec<_> = hay.map(|h| ["doble(", "cuadruple(", "triple("].map(|f| h.contains(&format!(" {f}")))).collect();
        v.sort();
        v
    };
    assert_eq!(corre("cuadruple"), "r = 200000\n");
    assert_eq!(cuales(), [[true, true, false]]);
    for _ in 0..2 {
        assert_eq!(corre("triple"), "r = 150000\n");
        assert_eq!(cuales(), [[false, false, true], [true, true, false]]);
    }

    // Lo que necesita el runtime de hilos lo compila y lo enlaza `build-lib`, y se usa igual.
    let lista = |n: usize, f: &dyn Fn(usize) -> f32| (0..n).map(|i| f(i).to_string()).collect::<Vec<_>>().join(",");
    let a = format!("--args=x=[{}],w3=[{}],y=zeros:32", lista(16, &|i| i as f32 / 8.0), lista(32, &|i| (i % 7) as f32 / 8.0));
    let red = |modo: &str| {
        let o = en(&tmp, &[modo, "--function=packed", &a, &format!("{RAIZ}/examples/reuse_workspace.osir")]).env("OSIRC_RUN_CACHE", &g).output().unwrap();
        assert!(o.status.success() && o.stdout.starts_with(b"y[32] = ") && o.stderr.is_empty(), "{o:?}");
        o.stdout
    };
    let bien = red("--native=off");
    for _ in 0..2 {
        assert_eq!(red("--native=only"), bien);
        assert_eq!(guardadas(&g).len(), 3);
    }
    vacio(&tmp);
}

/// Con la biblioteca ya compilada solo se leen las firmas de sus funciones. No cambia ni lo que se
/// ejecuta ni lo que se dice.
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn lo_ya_compilado_no_se_vuelve_a_comprobar() {
    use std::io::Write;
    use std::process::Stdio;
    let t = tempfile::tempdir().unwrap();
    let [tmp, g] = ["tmp", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    // Sin `module`, las bibliotecas valen como declaraciones comunes. `pasa` va con su cuerpo: lo que
    // llama usa `io.*`.
    let mut recetas: String = ["texto", "consola"]
        .map(|m| fs::read_to_string(format!("{RAIZ}/lib/texto/{m}.osir")).unwrap().split_once('\n').unwrap().1.to_string())
        .concat();
    recetas += "
fn pasa<B>(buf: slice<B, mut, u8<wrap>>, sb: st<B>, w: st<world>) -> (e: u32<wrap>, sb': st<B>, w': st<world>)
{
  (%e, %s1, %w1) = call consola_escribe<B>(1:i32<wrap>, buf, 1:u64<wrap>, sb, w)
  return (%e, %s1, %w1)
}
";
    let r = t.path().join("r.osir");
    fs::write(&r, &recetas).unwrap();
    let corre = |a: &[&str], programa: &str, entrada: &str| {
        let f = t.path().join("p.osir");
        fs::write(&f, programa).unwrap();
        let mut c = en(&tmp, a);
        c.arg(format!("--recipes={}", r.display())).arg(&f).env("OSIRC_RUN_CACHE", &g);
        let mut p = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let _ = p.stdin.take().unwrap().write_all(entrada.as_bytes());
        let o = p.wait_with_output().unwrap();
        (o.status.code(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
    };
    let ejemplo = |n: &str| fs::read_to_string(format!("{RAIZ}/examples/consola/{n}.osir")).unwrap();
    // Un programa con algo más que funciones se comprueba entero.
    let entero = |p: &str| format!("{p}\ntype Nada = record<repr_c> {{\n  x: u32<wrap>,\n}}\n");
    let hechas = |s: &str| -> (Vec<String>, String) {
        let (a, b): (Vec<_>, Vec<_>) = s.lines().partition(|l| l.contains("sin volver a comprobarlas: "));
        (a.iter().flat_map(|l| l.split_once(": ").unwrap().1.split(", ")).map(String::from).collect(), b.join("\n"))
    };
    let suma = ejemplo("suma");
    assert_eq!(hechas(&corre(&["--explain"], &suma, "").1).0, [""; 0], "la biblioteca aún no está");
    assert_eq!(corre(&[], &suma, "1 2 39\n"), (Some(0), "42\n".into(), String::new()));
    // El programa y la biblioteca.
    espera_a_guardarlas(&g, 2);

    for (n, usa) in [("suma", 3), ("numeros", 3), ("lineas", 2), ("dialogo", 3), ("avance", 1)] {
        let p = ejemplo(n);
        let (codigo, dice, _) = corre(&["--explain"], &p, "");
        let (con, a) = hechas(&dice);
        let (sin, b) = hechas(&corre(&["--explain"], &entero(&p), "").1);
        assert_eq!((codigo, con.len(), sin.len()), (Some(0), usa, 0), "{n}: {dice}");
        assert_eq!(a, b, "{n}");
        let [uno, otro] = [&[][..], &["--native=off"]].map(|a| corre(a, &p, "7 8\n9\n"));
        if n == "avance" {
            // Descarta las líneas que no se leen a tiempo, y dice cuántas antes del resultado.
            let fijo = |(c, _, e): &(Option<i32>, String, String)| (*c, e.split_once(' ').unwrap().1.to_string());
            assert_eq!(fijo(&uno), fijo(&otro));
        } else {
            assert_eq!(uno, otro, "{n}");
        }
    }
    let pasa = "module run.pasa v1

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  (%b, %s0) = region.alloc<B>(1:u64<wrap>, u8<wrap>)
  %s1 = store<B>(%b, 0:u64<wrap>, 72:u8<wrap>, %s0)
  (%e, %s2, %w1) = call pasa<B>(%b, %s1, w)
  %w2 = region.escape(B -> world, %s2, %w1)
  return (%e, sa, %w2)
}
";
    assert_eq!(hechas(&corre(&["--explain"], pasa, "").1).0, [""; 0], "usa `io.*`");
    assert_eq!(corre(&[], pasa, ""), (Some(0), "H".into(), String::new()));

    // También se guarda la biblioteca si lo que se usa de ella no tiene ningún bucle.
    espera_a_guardarlas(&g, 0);
    let antes = guardadas(&g).len();
    // Una que devuelve dos valores va con su cuerpo: no se puede llamar desde fuera.
    let nueva = "
fn siete(x: u32<wrap>) -> (r: u32<wrap>)
{
  %r = u32.or(x, 7:u32<wrap>)
  return (%r)
}
fn dos(x: u32<wrap>) -> (a: u32<wrap>, b: u32<wrap>)
{
  %b = call siete(x)
  return (x, %b)
}
";
    fs::write(&r, nueva).unwrap();
    let llama = "(%cero, %siete) = call dos(0:u32<wrap>)\n  %code = select(";
    let siete = PROGRAMA.replace("%code = select(", llama).replace(", %c, 200", ", %siete, 200");
    assert_eq!(corre(&[], &siete, "").0, None, "sin argumentos atrapa");
    espera_a_guardarlas(&g, antes + 2);
    assert_eq!(hechas(&corre(&["--explain"], &siete, "").1).0, ["siete"]);
    let con = |a: &[&str]| corre(&[a, &["--native=auto"]].concat(), &siete.replace("argi[3:", "argi[1:"), "").0;
    assert_eq!((con(&[]), con(&[])), (Some(7), Some(7)));
    fs::write(&r, recetas).unwrap();

    // Los errores del programa se ven, y se dicen con las mismas palabras.
    let llama = "call texto_cierra_u64<";
    assert_eq!(suma.matches(llama).count(), 1);
    for (de, a, que) in [
        (llama, "call texto_cierra_u65<", "E102"),
        (llama, "call texto_cierra_u64<B, ", "E1"),
        ("fn main<", "fn texto_cierra_u64() -> ()\n{\n  return ()\n}\n\nfn main<", ""),
        ("fn main<", "fn main main<", ""),
    ] {
        let mal = suma.replace(de, a);
        let (codigo, _, dice) = corre(&[], &mal, "1\n");
        let (otro, _, igual) = corre(&["--native=off"], &mal, "1\n");
        assert_eq!((codigo, &dice), (otro, &igual), "{a}");
        assert!(que.is_empty() || codigo == Some(1) && dice.contains(que), "{a}: {dice}");
    }
    vacio(&tmp);
}

/// Un bucle largo junto a `io.*` no se puede cambiar por el compilado: se compila antes.
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn un_bucle_que_no_se_puede_cambiar_se_compila_antes() {
    let t = tempfile::tempdir().unwrap();
    let f = t.path().join("p.osir");
    let bucle = "%t = fold<+, u64<wrap>>(0:u64<wrap>..N:u64<wrap>, init = 0:u64<wrap>) |%i| {\n    yield %i\n  }";
    for (n, dice) in [(4096, "main: se interpreta mientras se compila\n"), (4097, "main: se compila antes de ejecutarlo, por el bucle de la línea 6")] {
        let p = USA_TRIANGULO.replace("%t = call triangulo(N:u64<wrap>)", &bucle.replace("N:", &format!("{n}:")));
        fs::write(&f, p).unwrap();
        let (s, _) = osirc(&["run", "--explain", f.to_str().unwrap()], 0);
        assert!(s.starts_with(dice), "{s}");
    }
    // Con `io.*` en cada vuelta manda la entrada y salida. Si es solo en algunas, no.
    let bucle = "(%w1, %e) = theta_while(max = 9000:u64<wrap>, init = (w, 0:u32<wrap>)) |%i, (%x, %y)| {
    CUERPO
    yield (continue = true, next_x = %x1, next_y = %y1)
  }";
    let siempre = "(%y1, %x1) = io.close(77:i32<wrap>, %x)";
    let a_veces = "%k = u64.and(%i, 1023:u64<wrap>)
    %c = u64.eq(%k, 0:u64<wrap>)
    (%y1, %x1) = gamma(%c, then = {
      (%a, %b) = io.close(77:i32<wrap>, %x)
      yield (%a, %b)
    }, else = {
      yield (%y, %x)
    })";
    for (cuerpo, dice) in [(siempre, "main: se interpreta mientras se compila\n"), (a_veces, "main: se compila antes de ejecutarlo, por el bucle de la línea 5")] {
        let (cabeza, _) = USA_TRIANGULO.split_once("  (%b, %s0)").unwrap();
        fs::write(&f, format!("{cabeza}  {}\n  return (%e, sa, %w1)\n}}\n", bucle.replace("CUERPO", cuerpo))).unwrap();
        let (s, _) = osirc(&["run", "--explain", f.to_str().unwrap()], 0);
        assert!(s.starts_with(dice), "{s}");
    }
}

/// `revuelve` cambia el slice y devuelve algo que depende de él.
const REVUELVE: &str = "module run.revuelve v1

fn revuelve<B>(x: slice<B, mut, u64<wrap>>, vueltas: u64<wrap>, sb: st<B>) -> (h: u64<wrap>, sb': st<B>)
{
  (%h9, %s9) = theta_while(max = vueltas, init = (0:u64<wrap>, sb)) |%i, (%h, %s)| {
    %k = u64.and(%i, 7:u64<wrap>)
    (%v, %s1) = load<B>(x, %k, %s)
    %a = u64.mul<wrap>(%v, 6364136223846793005:u64<wrap>)
    %b = u64.add<wrap>(%a, %i)
    %s2 = store<B>(x, %k, %b, %s1)
    %h1 = u64.xor(%h, %b)
    yield (continue = true, next_h = %h1, next_s = %s2)
  }
  return (%h9, %s9)
}

fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
{
  (%b, %s0) = region.alloc<B>(LARGO:u64<wrap>, u64<wrap>)
  %s1 = store<B>(%b, 3:u64<wrap>, 5:u64<wrap>, %s0)
  (%x, %s2) = call revuelve<B>(%b, 1000:u64<wrap>, %s1)
  (%y, %s3) = call revuelve<B>(%b, VUELTAS:u64<wrap>, %s2)
  (%z, %s4) = call revuelve<B>(%b, 1000:u64<wrap>, %s3)
  (%q, %s5) = load<B>(%b, 3:u64<wrap>, %s4)
  %c0 = u64.xor(%x, %y)
  %c1 = u64.xor(%c0, %z)
  %c2 = u64.xor(%c1, %q)
  %c3 = u64.and(%c2, 4294967295:u64<wrap>)
  %code = cast<u32<wrap>>(%c3)
  %w1 = region.escape(B -> world, %s5, w)
  return (%code, sa, %w1)
}
";

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn cambia_a_lo_compilado_a_mitad_de_una_llamada() {
    use osir_run::{Arg, Datos, Direccion, K, Llegada, prepara_programa};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static LLAMADAS: AtomicUsize = AtomicUsize::new(0);
    const SIN_FIN: u64 = 1 << 60;
    /// La misma función en Rust, pero de las que no acaban hace solo diez vueltas.
    extern "C" fn compilada(x: *mut u64, n: i64, vueltas: u64) -> u64 {
        LLAMADAS.fetch_add(1, SeqCst);
        let x = unsafe { std::slice::from_raw_parts_mut(x, n as usize) };
        (0..if vueltas == SIN_FIN { 10 } else { vueltas }).fold(0, |h, i| {
            let v = &mut x[i as usize & 7];
            *v = v.wrapping_mul(6364136223846793005).wrapping_add(i);
            h ^ *v
        })
    }
    let f = Direccion(compilada as *const std::ffi::c_void);
    // Las instrucciones que se interpretan antes de pasar a código de la CPU.
    let tras = std::cell::Cell::new(0);
    let corre = |largo: u64, vueltas: u64, ya: bool, llegada: &Llegada| {
        let m = modulo(&REVUELVE.replace("LARGO", &largo.to_string()).replace("VUELTAS", &vueltas.to_string()));
        let mut p = prepara_programa(&m, "main", &|n, _| (ya && n == "revuelve").then_some(f), &Default::default()).unwrap();
        assert_eq!(p.pendientes().len(), !ya as usize);
        assert_eq!(p.bucle_sin_compilar(), None);
        let (a, i) = (Datos::ceros(K::U8, 0), Datos::ceros(K::U64, 1));
        LLAMADAS.store(0, SeqCst);
        match tras.get() {
            0 => p.sin_traducir(),
            1 => _ = p.traduce(),
            n => p.traduce_tras(n),
        }
        let r = p.ejecuta_programa(&mut [Arg::Lectura(&a), Arg::Lectura(&i)], llegada).unwrap();
        (r[0].1, LLAMADAS.load(SeqCst))
    };
    let nunca = Llegada::default();
    nunca.llega(None);
    let tarda = |largo: u64| {
        let llegada = Llegada::default();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(200));
                llegada.llega(Some(vec![f]));
            });
            corre(largo, SIN_FIN, false, &llegada)
        })
    };
    // Interpretando, traducido desde el principio y pasando antes, durante y después de la llamada
    // que se cambia.
    let mut bien = None;
    for n in [0, 1, 2, 40, 100, 1_000, 30_000, 10_000_000] {
        tras.set(n);
        // Sin nada compilado, con diez vueltas de verdad.
        let (v, n) = corre(8, 10, false, &nunca);
        assert_eq!(n, 0);
        let bien = *bien.get_or_insert(v);
        assert_eq!(v, bien);
        // Compilada desde el principio.
        assert_eq!(corre(8, SIN_FIN, true, &nunca), (bien, 3));
        // Llega a mitad de la segunda llamada: la deshace y la repite.
        assert_eq!(tarda(8), (bien, 2), "tras {}", tras.get());
    }
    // Copiar 72 MB para poder deshacer no compensa: espera antes de la primera.
    assert_eq!(tarda(9_000_000), (bien.unwrap(), 3));
}

/// Funciones que el intérprete no admite.
const SOLO_NATIVAS: &str = "module run.solo_nativas v1

fn tamano(fd: i32<wrap>, w: st<world>) -> (n: u64<wrap>, w': st<world>)
{
  (%n, %err, %w1) = io.size(fd, w)
  %bien = u32.eq(%err, 0:u32<wrap>)
  %r = select(%bien, %n, 0:u64<wrap>)
  return (%r, %w1)
}

fn avisa<B>(buf: slice<B, mut, u8<wrap>>, veces: u64<wrap>, sb: st<B>, w: st<world>) -> (e: u32<wrap>, sb': st<B>, w': st<world>)
{
  %n = slice.len(buf)
  (%e9, %s9, %w9) = theta_while(max = veces, init = (0:u32<wrap>, sb, w)) |%i, (%e, %s, %ww)| {
    (%k, %e1, %s1, %w1) = io.post(1:i32<wrap>, buf, 0:u64<wrap>, %n, %s, %ww)
    %e2 = u32.or(%e, %e1)
    yield (continue = true, next_e = %e2, next_s = %s1, next_ww = %w1)
  }
  return (%e9, %s9, %w9)
}

fn elemento<R>(x: slice<R, shr, f32<ieee754>>, i: u64<wrap>) -> (r: f32<ieee754>)
{
  %h = cast<f16<ieee754>>(x[i])
  %r = cast<f32<ieee754>>(%h)
  return (%r)
}

fn media(v: f16<ieee754>) -> (r: f16<ieee754>)
{
  return (v)
}
";

const PAREJA: &str = "module run.pareja v1

fn pareja(v: f32<ieee754>) -> (a: f32<ieee754>, b: f32<ieee754>)
{
  %h = cast<f16<ieee754>>(v)
  %r = cast<f32<ieee754>>(%h)
  return (%r, v)
}
";

#[cfg(all(any(target_os = "macos", target_os = "linux"), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn compila_lo_que_el_interprete_no_admite() {
    use std::process::Stdio;
    let t = tempfile::tempdir().unwrap();
    let [tmp, g] = ["tmp", "guardadas"].map(|n| t.path().join(n));
    fs::create_dir(&tmp).unwrap();
    let (f, seis) = (t.path().join("p.osir"), t.path().join("seis"));
    fs::write(&f, SOLO_NATIVAS).unwrap();
    fs::write(&seis, "123456").unwrap();
    let f = f.to_str().unwrap();
    let corre = |args: &[&str], codigo: i32| {
        let o = en(&tmp, &[args, &[f]].concat()).env("OSIRC_RUN_CACHE", &g).stdin(fs::File::open(&seis).unwrap()).output().unwrap();
        assert_eq!(o.status.code(), Some(codigo), "{args:?}: {o:?}");
        (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
    };
    let bien = |s: &str| (s.to_string(), String::new());
    let pareja = t.path().join("pareja.osir");
    fs::write(&pareja, PAREJA).unwrap();
    assert_eq!(corre(&["--function=tamano", "--args=fd=0"], 0), bien("n = 6\n"));
    let (s, _) = corre(&["--function=tamano", "--args=fd=0", "--repeat=3"], 0);
    assert!(s.starts_with("n = 6\nmediana ") && s.ends_with(" 3 ejecuciones, 3 en nativo\n"), "{s}");
    // 1,1 redondeado a 16 bits.
    assert_eq!(corre(&["--function=elemento", "--args=x=[1.1],i=0"], 0), bien("r = 1.0996094\n"));
    // Lo encargado con `io.post` sale entero y antes que el resultado.
    let dice = "hola\n".repeat(50_000) + "e = 0\nbuf[5] = 104, 111, 108, 97, 10\n";
    assert_eq!(corre(&["--function=avisa", "--args=buf=[104,111,108,97,10],veces=50000"], 0), bien(&dice));

    for (a, dice) in [
        (&["--function=elemento", "--args=x=[1],i=1"][..], "`elemento` se ha parado: ha fallado una comprobación"),
        (&["--function=tamano", "--args=fd=0", "--native=off"], "(`io.*`). Sin --native=off se compila"),
        (&["--function=media", "--args=v=1"], "`media`: osirc run aún no admite `f16`"),
    ] {
        let (s, e) = corre(a, 1);
        assert!(s.is_empty() && e.contains(dice), "{a:?}: {e}");
    }
    let (_, e) = osirc(&["run", "--args=v=1", pareja.to_str().unwrap()], 1);
    assert!(e.contains("aún no admite `f16`, y tampoco se puede ejecutar en nativo: devuelve más de un valor"), "{e}");
    let (s, _) = corre(&["--function=elemento", "--explain"], 0);
    assert_eq!(s, "`elemento`: osirc run aún no admite `f16`: se compila y se ejecuta en nativo\n");
    vacio(&tmp);
    let nada = tempfile::tempdir().unwrap();
    let o = en(&tmp, &["--function=tamano", "--args=fd=0", f]).env("PATH", nada.path()).stdin(Stdio::null()).output().unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8(o.stderr).unwrap().contains("(`io.*`), y tampoco se puede ejecutar en nativo: `build-lib` ha fallado"));
    vacio(&tmp);
}

/// `@FICHERO` lee en su sitio, y también vale para una tubería.
#[test]
fn argumentos_de_fichero() {
    let t = tempfile::tempdir().unwrap();
    let f = t.path().join("p.osir");
    fs::write(&f, "module run.f v1\nfn suma<R, Q>(x: slice<R, shr, u32<wrap>>, z: slice<Q, shr, bool>) -> (s: u32<wrap>, n: u64<wrap>)\n{\n  %n = slice.len(x)\n  %s = fold<+, u32<wrap>>(0:u64<wrap>..%n, init = 0:u32<wrap>) |%i| { yield x[%i] }\n  %m = slice.len(z)\n  return (%s, %m)\n}\n").unwrap();
    let f = f.to_str().unwrap();
    let dato = |n: &str, b: &[u8]| {
        fs::write(t.path().join(n), b).unwrap();
        format!("@{}", t.path().join(n).display())
    };
    let x = dato("x", &(0..100_000u32).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let (z, vacio) = (dato("z", &[0, 1, 1]), dato("vacio", &[]));
    let (s, _) = osirc(&["run", &format!("--args=x={x},z={z}"), f], 0);
    assert_eq!(s, format!("s = {}\nn = 3\n", 100_000u64 * 99_999 / 2 % (1 << 32)));
    let (s, _) = osirc(&["run", &format!("--args=x={vacio},z={vacio}"), f], 0);
    assert_eq!(s, "s = 0\nn = 0\n");
    for (a, dice) in [
        (format!("x={},z={z}", dato("cojo", &[1; 7])), "`x`: 7 bytes no son un número entero de elementos de 4"),
        (format!("x={x},z={}", dato("dos", &[0, 2])), "un `bool` tiene que ser un byte 0 o 1"),
        (format!("x={x},z=@{}", t.path().join("no").display()), "error reading"),
    ] {
        let (_, e) = osirc(&["run", &format!("--args={a}"), f], 2);
        assert!(e.contains(dice), "{a}: {e}");
    }
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::process::Stdio;
        let mut p = en(t.path(), &[&format!("--args=x=@/dev/stdin,z={z}"), f]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        p.stdin.take().unwrap().write_all(&[1, 0, 0, 0, 2, 0, 0, 0]).unwrap();
        assert_eq!(p.wait_with_output().unwrap().stdout, b"s = 3\nn = 3\n");
    }
}
