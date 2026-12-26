//! Lo que sobra de cada bucle en x86-64. LLVM hace vectorial el grupo de cuatro registros y deja el
//! resto, hasta 31 `f32`, de uno en uno: sumar 31 costaba cinco veces más que sumar 32. Aquí cada
//! bucle sencillo se parte, sobre el texto ya emitido:
//!
//! 1. los grupos de cuatro registros, con el bucle y las pistas de siempre;
//! 2. los registros enteros que quedan, de uno en uno;
//! 3. un último registro que acaba justo en el límite y repite posiciones ya hechas. Si el bucle
//!    escribe, vuelve a escribir lo mismo; si suma, las repetidas se cambian por el neutro;
//! 4. menos de un registro en total: dos trozos de 16, 8 o 4 elementos, solapados igual;
//! 5. de una a tres vueltas: el bucle escalar.
//!
//! Los pasos 3 y 4 solo valen si repetir una posición da lo mismo: la salida tiene que ser una
//! memoria aparte (`noalias`) que el bucle no lee. Si no, lo que sobra va con el bucle escalar.
//!
//! Solo entran bucles de un bloque que recorren la memoria seguida, sin trampas dentro, y con
//! operaciones que en AVX2 compensan por registros. Las sumas en coma flotante, solo con `reassoc`.
//! Los elementos de un registro los pone el tipo más ancho que se lee, se escribe o se acumula.
//!
//! Un `gamma` llega como un salto, y el bucle ya no es de un bloque. Si las dos ramas se pueden hacer
//! siempre y son cortas, se cambia por `select` ([`without_branches`]), que es lo que hace LLVM en los
//! grupos. Si ni así se puede partir, el bucle se queda como estaba. Con ramas largas no compensa: si
//! casi nunca se toma la de 48 operaciones, tres vueltas tardaban diez veces más.

use crate::generic::SPEC_MAX_NODES;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

/// Bytes de un registro.
const REGISTER: usize = 32;
/// Registros que LLVM lleva a la vez en el bucle principal.
const COPIES: usize = 4;
/// La pista de los bucles con ocho copias, que solo hacen grupos enteros.
const LONG: &str = "556";
/// La de los mapas que leen `half` y ya piden ocho elementos por registro.
const HALF: &str = "158";

/// ¿Es una máquina en la que se ha medido? Con AVX-512 el bucle principal usa registros de 64 bytes
/// y el reparto sería otro.
pub(crate) fn applies() -> bool {
    if !crate::arch::is_x86_64() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2") && !std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn mem_bytes(ty: &str) -> Option<usize> {
    match ty {
        "i8" => Some(1),
        "i16" | "half" => Some(2),
        "i32" | "float" => Some(4),
        "i64" | "double" => Some(8),
        _ => None,
    }
}

/// Los nombres (`%x`) de una línea.
fn names(line: &str) -> impl Iterator<Item = &str> {
    line.split('%').skip(1).map(|s| &s[..s.find(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_').unwrap_or(s.len())])
}

/// `  %r = op…` como (`r`, `op…`).
fn def(line: &str) -> Option<(&str, &str)> {
    line.trim_start().strip_prefix('%')?.split_once(" = ")
}

/// Pone `suffix` detrás de los nombres que cumplen `inside`.
fn rename(line: &str, suffix: &str, inside: impl Fn(&str) -> bool) -> String {
    let mut out = String::with_capacity(line.len() + 16);
    let mut parts = line.split('%');
    out.push_str(parts.next().unwrap_or_default());
    for p in parts {
        let end = p.find(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_').unwrap_or(p.len());
        out.push('%');
        out.push_str(&p[..end]);
        if inside(&p[..end]) {
            out.push_str(suffix);
        }
        out.push_str(&p[end..]);
    }
    out
}

/// Operaciones de datos que en AVX2 van por registros. Sin productos, `clz` ni recuentos de 64 bits:
/// de uno en uno salen antes.
fn vector_op(op: &str) -> bool {
    let word = op.split(' ').next().unwrap_or_default();
    if let Some(call) = op.strip_prefix("call ") {
        let Some((name, _)) = call.split_once("@llvm.").and_then(|(_, n)| n.split_once('(')) else { return false };
        let Some((name, ty)) = name.rsplit_once('.') else { return false };
        return match ty {
            "f32" | "f64" => ["fabs", "sqrt", "floor", "ceil", "minnum", "maxnum", "minimumnum", "maximumnum", "copysign", "fma", "fmuladd"].contains(&name),
            "i32" => ["umin", "umax", "smin", "smax", "abs"].contains(&name),
            "i8" | "i16" => ["umin", "umax", "smin", "smax", "abs", "ctpop", "uadd.sat", "usub.sat", "sadd.sat", "ssub.sat"].contains(&name),
            _ => false,
        };
    }
    match word {
        "fadd" | "fsub" | "fmul" | "fdiv" | "fneg" | "fcmp" | "select" | "and" | "or" | "xor" | "add" | "sub" | "icmp" | "freeze" | "bitcast" | "shl" | "lshr" => {
            (!op.contains("half") || word == "bitcast") && !op.contains("i128") && !op.contains('<')
        }
        "ashr" => [" i8 ", " i16 ", " i32 "].iter().any(|t| op.contains(t)),
        "mul" => [" i8 ", " i16 ", " i32 "].iter().any(|t| op.contains(t)),
        "sitofp" | "uitofp" => [" i8 ", " i16 ", " i32 "].iter().any(|t| op.contains(t)) && !op.contains("half"),
        "fpext" | "fptrunc" => ["half", "float"].iter().any(|a| op.contains(a)) && !(op.contains("half") && op.contains("double")),
        "fptosi" => op.starts_with("fptosi float ") && op.ends_with(" to i32"),
        "zext" | "sext" | "trunc" => !op.contains("i128") && !op.contains('<'),
        _ => false,
    }
}

/// Funciones escalares sin saltos ni memoria: LLVM las mete en el bucle y las hace por registros.
fn scalar_functions(text: &str) -> HashSet<&str> {
    let mut found: HashSet<&str> = HashSet::new();
    let mut open: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut lines = text.lines();
    while let Some(l) = lines.next() {
        let Some(name) = l.strip_prefix("define ").and_then(|l| l.split_once('@')).and_then(|(_, n)| n.split_once('(')).map(|(n, _)| n) else { continue };
        let body: Vec<&str> = lines.by_ref().take_while(|l| *l != "}").collect();
        if !l.contains("ptr ") && body.first() == Some(&"entry:") && body.last().is_some_and(|l| l.starts_with("  ret float ")) {
            open.push((name, body[1..body.len() - 1].to_vec()));
        }
    }
    // Una puede llamar a otra que va detrás.
    loop {
        let before = found.len();
        open.retain(|(name, body)| {
            let ok = body.iter().all(|l| def(l).is_some_and(|(_, op)| vector_op(op) || calls(op, &found)));
            if ok {
                found.insert(name);
            }
            !ok
        });
        if found.len() == before {
            return found;
        }
    }
}

fn calls(op: &str, functions: &HashSet<&str>) -> bool {
    op.starts_with("call float @") && op.split_once('@').and_then(|(_, n)| n.split_once('(')).is_some_and(|(n, _)| functions.contains(n))
}

/// De dónde sale cada puntero de una función, para saber si dos pueden compartir memoria.
#[derive(Default)]
struct Pointers<'a> {
    /// Parámetros, y si son `noalias`.
    params: HashMap<&'a str, bool>,
    /// Reservas de la propia función.
    owned: HashSet<&'a str>,
    /// Lo que devuelve una llamada que no recibe punteros: no sale de ninguno de los demás.
    given: HashSet<&'a str>,
    /// Los demás, con el puntero del que salen.
    from: HashMap<&'a str, &'a str>,
}

impl<'a> Pointers<'a> {
    fn header(line: &'a str) -> Self {
        let mut p = Self::default();
        for part in line.split_once('(').map_or("", |(_, r)| r).split(", ") {
            if part.starts_with("ptr ") && let Some(n) = names(part).next() {
                p.params.insert(n, part.contains(" noalias "));
            }
        }
        p
    }

    fn see(&mut self, line: &'a str) {
        let Some((r, op)) = def(line) else { return };
        if op.starts_with("getelementptr ") {
            if let Some(base) = names(op).next() {
                self.from.insert(r, base);
            }
        } else if op.starts_with("alloca ") || op.starts_with("call noalias ptr ") {
            self.owned.insert(r);
        } else if op.starts_with("call ptr @") && !op.contains("(ptr ") && !op.contains(", ptr ") {
            self.given.insert(r);
        }
    }

    fn root(&self, mut p: &'a str) -> &'a str {
        while let Some(q) = self.from.get(p) {
            p = q;
        }
        p
    }

    /// Escribir en `out` no cambia lo que se lee de `input`, ni al revés.
    fn apart(&self, out: &'a str, input: &'a str) -> bool {
        let (o, i) = (self.root(out), self.root(input));
        let known = |p| self.owned.contains(p) || self.given.contains(p) || self.params.contains_key(p);
        // Basta con que uno de los dos sea el único camino a su memoria.
        let own = |p| self.owned.contains(p) || self.params.get(p).copied().unwrap_or(false);
        o != i && known(o) && known(i) && (own(o) || own(i))
    }
}

/// Qué hace un acumulador con el valor de cada posición.
#[derive(Clone, PartialEq)]
enum Join {
    /// `next = op acc, x`, con el neutro de `op`. `again`: repetir una posición da lo mismo.
    Op { op: String, neutral: String, again: bool },
    /// Mínimo o máximo en coma flotante, con una comparación y un `select`: cada parte sigue con el
    /// acumulador de la anterior.
    Extreme,
}

struct Acc<'a> {
    phi: &'a str,
    ty: &'a str,
    init: &'a str,
    next: &'a str,
    join: Join,
}

struct Loop<'a> {
    k: &'a str,
    lo: &'a str,
    hi: &'a str,
    /// Bloque que entra en el bucle.
    pre: &'a str,
    /// La condición con la que sale.
    fin: &'a str,
    hint: &'a str,
    /// No se parte: solo cambia la pista.
    whole: bool,
    body: Vec<&'a str>,
    accs: Vec<Acc<'a>>,
    /// Elementos de un registro.
    lanes: usize,
    /// Repetir una posición escribe lo mismo.
    repeats: bool,
    /// `(resultado, tipo, entrada, acumulador)` de cada `phi` de la salida.
    results: Vec<(&'a str, &'a str, &'a str, usize)>,
    /// Línea siguiente a la última `phi` de la salida.
    end: usize,
}

/// `phi T [ a, %b ], [ c, %d ]` como (`T`, `(a, b)`, `(c, d)`).
#[allow(clippy::type_complexity)]
fn phi(op: &str) -> Option<(&str, (&str, &str), (&str, &str))> {
    let (ty, edges) = op.strip_prefix("phi ")?.split_once(' ')?;
    let (a, c) = edges.split_once("], [")?;
    let (a, c) = (a.trim().strip_prefix("[ ")?, c.trim().strip_suffix(" ]")?);
    Some((ty, a.trim().split_once(", %")?, c.trim().split_once(", %")?))
}

/// ¿`next` junta `phi` con un valor que no depende de él, y nadie más mira ninguno de los dos?
fn join_of(body: &[&str], phi: &str, next: &str, ty: &str) -> Option<Join> {
    let uses: Vec<&str> = body.iter().filter(|l| names(l.split_once(" = ").map_or(l, |(_, r)| r)).any(|n| n == phi)).copied().collect();
    if body.iter().any(|l| names(l.split_once(" = ").map_or(l, |(_, r)| r)).any(|n| n == next)) {
        return None;
    }
    let (last, op) = def(uses.last()?)?;
    if last != next {
        return None;
    }
    if let [cmp, _] = uses.as_slice() {
        let (c, cmp) = def(cmp)?;
        let x = cmp.strip_prefix("fcmp ")?.strip_suffix(&format!(", %{phi}"))?.rsplit(' ').next()?;
        let alone = body.iter().filter(|l| names(l).any(|n| n == c)).count() == 2;
        let picks = op.starts_with("select ") && op.ends_with(&format!(" i1 %{c}, {ty} {x}, {ty} %{phi}"));
        return (alone && picks).then_some(Join::Extreme);
    }
    if uses.len() != 1 || names(op).filter(|n| *n == phi).count() != 1 {
        return None;
    }
    if let Some(call) = op.strip_prefix("call ") {
        let (name, bits) = call.strip_prefix(ty)?.strip_prefix(" @llvm.")?.split_once('(')?.0.split_once(".i")?;
        let bits: u32 = bits.parse().ok().filter(|b| [8, 16, 32].contains(b))?;
        let neutral = match name {
            "smax" => -(1i64 << (bits - 1)),
            "smin" => (1i64 << (bits - 1)) - 1,
            "umax" => 0,
            "umin" => -1,
            _ => return None,
        };
        return Some(Join::Op { op: format!("call {ty} @llvm.{name}.{ty}"), neutral: neutral.to_string(), again: true });
    }
    let (head, _) = op.split_once(&format!(" {ty} "))?;
    let (neutral, again) = match head.split(' ').next()? {
        "fadd" if head.contains(" reassoc") => ("-0.0", false),
        "fmul" if head.contains(" reassoc") => ("1.0", false),
        // Con `nuw` o `nsw` no se puede cambiar el orden.
        "add" if head == "add" => ("0", false),
        "mul" if head == "mul" && ["i8", "i16", "i32"].contains(&ty) => ("1", false),
        "xor" => ("0", false),
        "or" if head == "or" => ("0", true),
        "and" => ("-1", true),
        _ => return None,
    };
    Some(Join::Op { op: head.into(), neutral: neutral.into(), again })
}

impl<'a> Loop<'a> {
    /// El bucle cuya cabecera es `lines[at]`, si es de los que se parten.
    fn read(lines: &[&'a str], at: usize, pre: &'a str, functions: &HashSet<&str>, pointers: &Pointers<'a>) -> Option<Self> {
        let k = lines[at].strip_prefix("loop")?.strip_suffix(':')?;
        if !k.bytes().all(|c| c.is_ascii_digit()) || lines[at - 1] != format!("  br label %loop{k}") {
            return None;
        }
        let jump = format!("  br label %latch{k}");
        let len = lines[at + 1..].iter().position(|l| !l.starts_with("  ") || *l == jump)?;
        let (all, rest) = (&lines[at + 1..at + 1 + len], &lines[at + 1 + len..]);
        let [j, latch, step, test, back, done, ..] = rest else { return None };
        let (iv, ivn) = (format!("iv{k}"), format!("ivn{k}"));
        if *j != jump || *latch != format!("latch{k}:") || *step != format!("  %{ivn} = add nuw i64 %{iv}, 1") || *done != format!("done{k}:") {
            return None;
        }
        let (fin, test) = def(test)?;
        let hi = test.strip_prefix(&format!("icmp eq i64 %{ivn}, "))?;
        let hint = back.strip_prefix(&format!("  br i1 %{fin}, label %done{k}, label %loop{k}, !llvm.loop !"))?;
        // Sin pistas propias, o con las copias que piden las cadenas largas. Con ocho copias no sobra nada.
        if !["407", "428", LONG, HALF].contains(&hint) {
            return None;
        }
        let heads = all.iter().take_while(|l| def(l).is_some_and(|(_, o)| o.starts_with("phi "))).count();
        let (phis, body) = all.split_at(heads);
        let (v, first) = def(phis.first()?)?;
        let ("i64", (lo, from), _) = phi(first)? else { return None };
        if v != iv || from != pre {
            return None;
        }
        // Con las vueltas a la vista, LLVM ya hace lo que toca.
        let whole = hint == LONG || lo.parse::<u64>().is_ok() && hi.parse::<u64>().is_ok();
        let (lanes, repeats) = shape(body, &iv, phis, functions, pointers)?;
        if phis.len() == 1 && library_call(body, repeats) {
            return None;
        }
        // Al leer `half`, LLVM 18 no pasa de cuatro elementos por registro: hay que decirle el ancho. Solo
        // si ninguna vuelta usa lo que escribió otra: LLVM baja el ancho al que es seguro, pero no las copias.
        let writes = body.iter().filter(|l| l.starts_with("  store ")).count();
        let half = lanes == 8 && repeats && writes <= 1 && body.iter().any(|l| l.contains(" = load half, "));
        // Al solo escribirlos, cuatro van igual de bien, y sin registros de 256 bits que limpiar.
        let lanes = if lanes == 8 && !half && phis.len() == 1 && body.iter().any(|l| l.starts_with("  store half ")) { 4 } else { lanes };
        let hint = match (half, hint, whole) {
            (false, _, true) => return None,
            (false, HALF, _) => return None,
            (false, h, false) => h,
            (true, HALF, true) => return None,
            (true, LONG, _) => "972",
            (true, _, true) => "971",
            (true, _, false) => "970",
        };
        let mut accs = Vec::new();
        for p in &phis[1..] {
            let (phi_name, op) = def(p)?;
            let (ty, (init, _), (next, _)) = phi(op)?;
            let next = next.strip_prefix('%')?;
            accs.push(Acc { phi: phi_name, ty, init, next, join: join_of(body, phi_name, next, ty)? });
        }
        // En `u, w = u + w, u + w`, lo que se junta con cada acumulador es el otro: no hay partes que valgan.
        if accs.iter().enumerate().any(|(i, a)| accs[..i].iter().any(|b| b.next == a.next)) {
            return None;
        }
        let mut results = Vec::new();
        for l in rest[6..].iter().take_while(|l| def(l).is_some_and(|(_, o)| o.starts_with("phi "))) {
            let (r, op) = def(l)?;
            let (ty, _, (next, _)) = phi(op)?;
            let i = accs.iter().position(|a| next.strip_prefix('%') == Some(a.next))?;
            results.push((r, ty, &op[op.find('[')?..op.find(']')? + 1], i));
        }
        let end = at + 1 + len + 6 + results.len();
        Some(Self { k, lo, hi, pre, fin, hint, whole, body: body.to_vec(), accs, lanes, repeats, results, end })
    }

    /// Una de las partes: recorre `[from, to)` desde el bloque `pre` y sale a `exit`.
    #[allow(clippy::too_many_arguments)]
    fn part(&self, out: &mut String, x: &str, (from, to): (&str, &str), pre: &str, inits: &[String], exit: &str, hint: &str, mask: Option<(&str, usize)>) {
        let (k, fin) = (self.k, self.fin);
        let defs: HashSet<&str> = self.body.iter().filter_map(|l| def(l)).map(|(r, _)| r).chain(self.accs.iter().map(|a| a.phi)).collect();
        let iv = format!("iv{k}");
        let inside = |n: &str| n == iv || defs.contains(n);
        let _ = writeln!(out, "loop{k}{x}:\n  %iv{k}{x} = phi i64 [ {from}, %{pre} ], [ %ivn{k}{x}, %loop{k}{x} ]");
        for (a, init) in self.accs.iter().zip(inits) {
            let _ = writeln!(out, "  %{}{x} = phi {} [ {init}, %{pre} ], [ %{}{x}, %loop{k}{x} ]", a.phi, a.ty, a.next);
        }
        if let Some((rest, size)) = mask {
            // De las `size` posiciones, las primeras ya están hechas: faltan `rest`.
            let (it, m) = (format!("i{}", REGISTER * 8 / self.lanes), format!("%tail{k}.m"));
            let skip = match self.lanes - size {
                0 => format!("%iv{k}{x}, {from}"),
                n => {
                    let _ = writeln!(out, "  {m}h{x} = add nuw i64 %iv{k}{x}, {n}");
                    format!("{m}h{x}, {from}")
                }
            };
            let _ = writeln!(
                out,
                "  {m}i{x} = sub nuw i64 {skip}\n  {m}j{x} = add nuw i64 {m}i{x}, {rest}\n  {m}p{x} = getelementptr inbounds {it}, ptr @osir.tail.{it}, i64 {m}j{x}\n  \
                 {m}w{x} = load {it}, ptr {m}p{x}, align {}\n  {m}c{x} = icmp slt {it} {m}w{x}, 0",
                REGISTER / self.lanes
            );
        }
        for l in &self.body {
            let line = rename(l, x, inside);
            let acc = mask.and(def(l)).and_then(|(r, _)| self.accs.iter().position(|a| a.next == r));
            if let Some(i) = acc
                && let Join::Op { op, neutral, again: false } = &self.accs[i].join
            {
                let a = &self.accs[i];
                let other = other_operand(l, a, op).map(|o| rename(o, x, inside)).expect("operando de la reducción");
                let _ = writeln!(out, "  %tail{k}.ms.{i}{x} = select i1 %tail{k}.mc{x}, {ty} {other}, {ty} {neutral}\n  %{}{x} = {op} {ty} %{}{x}, %tail{k}.ms.{i}{x}", a.next, a.phi, ty = a.ty);
            } else {
                out.push_str(&line);
                out.push('\n');
            }
        }
        let _ = writeln!(
            out,
            "  %ivn{k}{x} = add nuw i64 %iv{k}{x}, 1\n  %{fin}{x} = icmp eq i64 %ivn{k}{x}, {to}\n  br i1 %{fin}{x}, label %{exit}, label %loop{k}{x}, !llvm.loop !{hint}"
        );
    }

    /// Junta lo acumulado hasta ahora (`so_far`) con lo de una parte que empezó en el neutro.
    fn join(&self, out: &mut String, so_far: &[String], x: &str, name: &str) -> Vec<String> {
        let k = self.k;
        self.accs
            .iter()
            .enumerate()
            .map(|(i, a)| match &a.join {
                Join::Extreme => format!("%{}{x}", a.next),
                Join::Op { op, .. } => {
                    let (r, ty) = (format!("%tail{k}.{name}.{i}"), a.ty);
                    let (old, new) = (&so_far[i], format!("%{}{x}", a.next));
                    let _ = match op.starts_with("call ") {
                        true => writeln!(out, "  {r} = {op}({ty} {old}, {ty} {new})"),
                        false => writeln!(out, "  {r} = {op} {ty} {old}, {new}"),
                    };
                    r
                }
            })
            .collect()
    }

    fn split(&self, out: &mut String) {
        let (k, lo, hi, n) = (self.k, self.lo, self.hi, self.lanes);
        let phis = |out: &mut String, name: &str, edges: &[(&[String], &str)]| -> Vec<String> {
            self.accs
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let from: Vec<String> = edges.iter().map(|(v, b)| format!("[ {}, %{b} ]", v[i])).collect();
                    let _ = writeln!(out, "  %tail{k}.{name}.{i} = phi {} {}", a.ty, from.join(", "));
                    format!("%tail{k}.{name}.{i}")
                })
                .collect()
        };
        let init: Vec<String> = self.accs.iter().map(|a| a.init.to_string()).collect();
        // Con qué empieza una parte cuyo resultado se junta después.
        let fresh = |so_far: &[String]| -> Vec<String> {
            self.accs.iter().zip(so_far).map(|(a, s)| if let Join::Op { neutral, .. } = &a.join { neutral.clone() } else { s.clone() }).collect()
        };
        let ends = |x: &str| -> Vec<String> { self.accs.iter().map(|a| format!("%{}{x}", a.next)).collect() };
        let group = n * COPIES;
        let [wide, wide_end, short, ones, ones_in, ones_end, last, last_in, last_end, few] =
            ["wide", "wide.end", "short", "ones", "ones.in", "ones.end", "last", "last.in", "last.end", "few"].map(|s| format!("tail{k}.{s}"));
        // Grupos de cuatro registros. El `umax` no cambia el valor: le dice a LLVM que hay al menos uno.
        // Sin él deja un bucle escalar que no se ejecuta nunca y un salto más en cada llamada.
        let _ = writeln!(
            out,
            "  %tail{k}.n = sub nuw i64 {hi}, {lo}\n  %tail{k}.s = icmp ult i64 %tail{k}.n, {group}\n  br i1 %tail{k}.s, label %{short}, label %{wide}\n\
             {wide}:\n  %tail{k}.w.0 = and i64 %tail{k}.n, -{group}\n  %tail{k}.w = call i64 @llvm.umax.i64(i64 %tail{k}.w.0, i64 {group})\n  %tail{k}.m = add nuw i64 {lo}, %tail{k}.w\n  br label %loop{k}.four"
        );
        self.part(out, ".four", (lo, &format!("%tail{k}.m")), &wide, &init, &wide_end, self.hint, None);
        // Los que no llegan a un registro van en dos partes solapadas de 16, 8 o 4, y quedan de 1 a 3 sueltos.
        let halves: Vec<usize> = [16, 8, 4].into_iter().filter(|h| self.repeats && *h < n && n > 4).collect();
        let below = halves.first().map_or(few.clone(), |h| format!("tail{k}.half{h}"));
        let _ = writeln!(
            out,
            "{wide_end}:\n  %tail{k}.q = and i64 %tail{k}.n, {}\n  %tail{k}.z = icmp eq i64 %tail{k}.q, 0\n  br i1 %tail{k}.z, label %done{k}, label %{ones}\n\
             {short}:\n  %tail{k}.k = icmp ult i64 %tail{k}.n, {n}\n  br i1 %tail{k}.k, label %{below}, label %{ones}\n\
             {ones}:\n  %tail{k}.b = phi i64 [ %tail{k}.m, %{wide_end} ], [ {lo}, %{short} ]",
            group - 1
        );
        // Registros enteros.
        let from_wide = ends(".four");
        let a = phis(out, "a", &[(&from_wide, &wide_end), (&init, &short)]);
        let _ = writeln!(
            out,
            "  %tail{k}.g = and i64 %tail{k}.n, {}\n  %tail{k}.e = add nuw i64 %tail{k}.b, %tail{k}.g\n  %tail{k}.y = icmp eq i64 %tail{k}.g, 0\n  br i1 %tail{k}.y, label %{last}, label %{ones_in}\n\
             {ones_in}:\n  br label %loop{k}.one",
            group - n
        );
        self.part(out, ".one", (&format!("%tail{k}.b"), &format!("%tail{k}.e")), &ones_in, &fresh(&a), &ones_end, &(910 + n).to_string(), None);
        let _ = writeln!(out, "{ones_end}:");
        let joined = self.join(out, &a, ".one", "u");
        let _ = writeln!(out, "  br label %{last}\n{last}:");
        let d = phis(out, "d", &[(&a, &ones), (&joined, &ones_end)]);
        let _ = writeln!(out, "  %tail{k}.r = and i64 %tail{k}.n, {}\n  %tail{k}.x = icmp eq i64 %tail{k}.r, 0", n - 1);
        // Lo que falta para `hi`.
        let mut exits: Vec<(Vec<String>, String)> = vec![(from_wide, wide_end), (d.clone(), last.clone())];
        let masked = self.accs.iter().any(|a| matches!(a.join, Join::Op { again: false, .. }));
        // El bloque del que se pasa a las sueltas sin nada hecho.
        let mut small = short.clone();
        // Y con algo ya hecho.
        let before_few = if self.repeats {
            // Si solo falta uno, suelto tarda menos que un registro con máscara.
            let one = format!("tail{k}.one");
            let rest = if masked { &one } else { &last_in };
            let _ = writeln!(out, "  br i1 %tail{k}.x, label %done{k}, label %{rest}");
            if masked {
                let _ = writeln!(out, "{one}:\n  %tail{k}.o = icmp eq i64 %tail{k}.r, 1\n  br i1 %tail{k}.o, label %{few}, label %{last_in}");
            }
            let _ = writeln!(out, "{last_in}:\n  %tail{k}.l = sub nuw i64 {hi}, {n}\n  br label %loop{k}.over");
            self.part(out, ".over", (&format!("%tail{k}.l"), hi), &last_in, &fresh(&d), &last_end, &(920 + n).to_string(), masked.then_some((&format!("%tail{k}.r"), n)));
            let _ = writeln!(out, "{last_end}:");
            let all = self.join(out, &d, ".over", "v");
            let _ = writeln!(out, "  br label %done{k}");
            exits.push((all, last_end));
            for (i, &h) in halves.iter().enumerate() {
                let (here, next) = (format!("tail{k}.half{h}"), halves.get(i + 1).map_or(few.clone(), |h| format!("tail{k}.half{h}")));
                let (low, high, hint) = (format!(".low{h}"), format!(".high{h}"), (920 + h).to_string());
                let _ = writeln!(
                    out,
                    "{here}:\n  %{here}.s = icmp ult i64 %tail{k}.n, {h}\n  br i1 %{here}.s, label %{next}, label %{here}.in\n\
                     {here}.in:\n  %{here}.m = add nuw i64 {lo}, {h}\n  br label %loop{k}{low}"
                );
                self.part(out, &low, (lo, &format!("%{here}.m")), &format!("{here}.in"), &init, &format!("{here}.mid"), &hint, None);
                let _ = writeln!(out, "{here}.mid:\n  %{here}.l = sub nuw i64 {hi}, {h}\n  %{here}.r = sub nuw i64 %tail{k}.n, {h}\n  br label %loop{k}{high}");
                let half = ends(&low);
                self.part(out, &high, (&format!("%{here}.l"), hi), &format!("{here}.mid"), &fresh(&half), &format!("{here}.end"), &hint, masked.then_some((&format!("%{here}.r"), h)));
                let _ = writeln!(out, "{here}.end:");
                let all = self.join(out, &half, &high, &format!("h{h}"));
                let _ = writeln!(out, "  br label %done{k}");
                exits.push((all, format!("{here}.end")));
                small = here;
            }
            let _ = writeln!(out, "{few}:");
            masked.then_some(one)
        } else {
            let _ = writeln!(out, "  br i1 %tail{k}.x, label %done{k}, label %{few}\n{few}:");
            Some(last)
        };
        // Las sueltas: todas, si no llegan a un registro, o las que quedan.
        let (mut start, mut inits) = (lo.to_string(), init);
        if let Some(from) = before_few {
            start = format!("%tail{k}.f");
            let _ = writeln!(out, "  {start} = phi i64 [ {lo}, %{small} ], [ %tail{k}.e, %{from} ]");
            inits = phis(out, "c", &[(&inits, &small), (&d, &from)]);
        }
        let _ = writeln!(out, "  br label %loop{k}");
        self.part(out, "", (&start, hi), &few, &inits, &format!("done{k}"), "930", None);
        exits.push((ends(""), format!("loop{k}")));
        let _ = writeln!(out, "done{k}:");
        for (r, ty, entry, i) in &self.results {
            let from: String = exits.iter().map(|(v, b)| format!(", [ {}, %{b} ]", v[*i])).collect();
            let _ = writeln!(out, "  %{r} = phi {ty} {entry}{from}");
        }
    }
}

/// El operando de la reducción `line` que no es el acumulador.
fn other_operand<'a>(line: &'a str, a: &Acc, op: &str) -> Option<&'a str> {
    let (x, y) = def(line)?.1.strip_prefix(op)?.strip_prefix(&format!(" {} ", a.ty))?.split_once(", ")?;
    let acc = format!("%{}", a.phi);
    Some(if x == acc { y } else { x })
}

/// Elementos por registro y si se puede repetir una posición, si el cuerpo es de los que se parten.
/// ¿Solo copia o rellena con un mismo byte? LLVM lo cambia por `memcpy` o `memset`, que ya eligen
/// según la longitud; partido, haría varias llamadas.
fn library_call(body: &[&str], apart: bool) -> bool {
    let from = |v: &str| v.strip_prefix('%').and_then(|v| body.iter().filter_map(|l| def(l)).find(|(r, _)| *r == v)).map(|(_, op)| op);
    body.iter().filter_map(|l| l.strip_prefix("  store ")?.split_once(", ptr %")?.0.split_once(' ')).all(|(ty, v)| match from(v) {
        Some(op) => apart && op.starts_with("load "),
        None => ty == "i8" || ["0", "-1", "0x0000000000000000", "0xH0000"].contains(&v),
    })
}

fn shape<'a>(body: &[&'a str], iv: &'a str, phis: &[&'a str], functions: &HashSet<&str>, pointers: &Pointers<'a>) -> Option<(usize, bool)> {
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        /// Avanza uno en cada vuelta.
        Step,
        /// Puntero a la posición de esta vuelta.
        Here,
        Data,
    }
    let mut kinds: HashMap<&str, Kind> = phis.iter().filter_map(|l| def(l)).map(|(r, _)| (r, Kind::Data)).collect();
    kinds.insert(iv, Kind::Step);
    let mut fixed: HashSet<&str> = HashSet::new();
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    // El ancho lo pone el tipo más grande que se lee, se escribe o se acumula: es como elige LLVM.
    let mut bytes = phis[1..].iter().filter_map(|l| mem_bytes(def(l)?.1.split(' ').nth(1)?)).max().unwrap_or(0);
    let mut bases: HashMap<&str, &str> = HashMap::new();
    let mut access = |ty: &str| {
        bytes = bytes.max(mem_bytes(ty)?);
        Some(())
    };
    for l in body {
        if let Some(store) = l.strip_prefix("  store ") {
            let (value, to) = store.split_once(", ptr %")?;
            access(value.split(' ').next()?)?;
            let to = to.split(',').next()?;
            if to.contains(' ') || store.contains("!nontemporal") || kinds.get(to) != Some(&Kind::Here) {
                return None;
            }
            writes.push(*bases.get(to)?);
            continue;
        }
        let (r, op) = def(l)?;
        let varies = names(op).any(|n| kinds.contains_key(n));
        if let Some(load) = op.strip_prefix("load ") {
            let (ty, from) = load.split_once(", ptr %")?;
            access(ty)?;
            let from = from.split(',').next()?;
            match kinds.get(from) {
                Some(Kind::Here) => reads.push(*bases.get(from)?),
                None => reads.push(bases.get(from).copied().unwrap_or(from)),
                _ => return None,
            }
            // Aunque la dirección no cambie, lo leído puede cambiar.
            kinds.insert(r, Kind::Data);
            continue;
        }
        if op.starts_with("getelementptr ") {
            let (_, rest) = op.split_once(", ptr %")?;
            let (base, index) = rest.split_once(", i64 ")?;
            if kinds.contains_key(base) || fixed.contains(base) {
                return None;
            }
            bases.insert(r, base);
            match index.strip_prefix('%').and_then(|i| kinds.get(i)) {
                Some(Kind::Step) => drop(kinds.insert(r, Kind::Here)),
                None => drop(fixed.insert(r)),
                _ => return None,
            }
            continue;
        }
        if !varies {
            // Fuera del bucle una sola vez: da igual lo que cueste, si no puede fallar.
            if !["add ", "sub ", "mul ", "shl ", "and "].iter().any(|p| op.starts_with(p)) && !vector_op(op) {
                return None;
            }
            fixed.insert(r);
            continue;
        }
        let step = |n: &str| kinds.get(n) == Some(&Kind::Step);
        if let Some((_, args)) = op.split_once(" i64 ")
            && let Some((x, y)) = args.split_once(", ")
            && (op.starts_with("add ") || op.starts_with("sub "))
        {
            let name = |s: &'a str| s.strip_prefix('%').unwrap_or("");
            let (x, y) = (name(x), name(y));
            if (step(x) && !kinds.contains_key(y)) || (op.starts_with("add ") && step(y) && !kinds.contains_key(x)) {
                kinds.insert(r, Kind::Step);
                continue;
            }
        }
        if !vector_op(op) && !calls(op, functions) {
            return None;
        }
        // Con 8 y 16 bits solo hay desplazamientos iguales para todo el registro.
        if ["shl i8 ", "shl i16 ", "lshr i8 ", "lshr i16 ", "ashr i8 ", "ashr i16 "].iter().any(|s| op.starts_with(s)) && op.rsplit(", ").next().is_some_and(|by| names(by).any(|n| kinds.contains_key(n))) {
            return None;
        }
        // El índice como dato: no hay conversiones de 64 bits en AVX2.
        if names(op).any(step) {
            return None;
        }
        kinds.insert(r, Kind::Data);
    }
    let apart = writes.iter().all(|w| reads.iter().all(|r| pointers.apart(w, r)));
    let lanes = REGISTER.checked_div(bytes)?;
    // LLVM ya hace un segundo escalón de medio registro con 8 y 16 bits: solo se le gana solapando.
    (apart || lanes < 16).then_some((lanes, apart))
}

/// El bucle cuya cabecera es `lines[at]` con sus `gamma` cambiados por `select`: las líneas hasta el
/// salto a `latch`, sin él, y dónde está ese salto. `None` si no tiene ninguno, si algo de una rama no
/// se puede hacer cuando no toca, si entre todas pasan de [`SPEC_MAX_NODES`] o si el autor ha dicho cuál
/// es la probable.
fn without_branches(lines: &[&str], at: usize, functions: &HashSet<&str>) -> Option<(Vec<String>, usize)> {
    let k = lines[at].strip_prefix("loop")?.strip_suffix(':')?;
    let jump = format!("  br label %latch{k}");
    let mut out = vec![lines[at].to_string()];
    // De cada `gamma` abierto: su condición, su número y dónde acabó la primera rama.
    let mut open: Vec<(&str, &str, Option<&str>)> = Vec::new();
    let (mut label, mut any, mut extra) = (lines[at].strip_suffix(':')?, false, 0);
    // Posiciones de memoria, y las que ya se han leído en todas las vueltas, con su tipo.
    let (mut places, mut read): (HashMap<&str, &str>, HashSet<(&str, &str)>) = Default::default();
    let mut i = at + 1;
    loop {
        let l = *lines.get(i)?;
        i += 1;
        if l == jump {
            return (any && open.is_empty()).then_some((out, i - 1));
        }
        let block = |at: usize, name: &str, id: &str| lines.get(at)?.strip_suffix(':').filter(|l| l.strip_prefix(name) == Some(id));
        if let Some(to) = l.strip_prefix("  br i1 %") {
            let (cond, id) = to.split_once(", label %gamma_a")?;
            let (id, other) = id.split_once(", label %gamma_b")?;
            if id != other {
                return None;
            }
            label = block(i, "gamma_a", id)?;
            open.push((cond, id, None));
            i += 1;
            continue;
        }
        if let Some(to) = l.strip_prefix("  br label %gamma_m") {
            let (cond, id, first) = open.pop()?;
            if to != id {
                return None;
            }
            let Some(first) = first else {
                open.push((cond, id, Some(label)));
                label = block(i, "gamma_b", id)?;
                i += 1;
                continue;
            };
            let second = label;
            label = block(i, "gamma_m", id)?;
            i += 1;
            while let Some((r, op)) = lines.get(i).and_then(|l| def(l)).filter(|(_, op)| op.starts_with("phi ")) {
                let (ty, (a, from), (b, other)) = phi(op)?;
                if (from, other) != (first, second) {
                    return None;
                }
                out.push(format!("  %{r} = select i1 %{cond}, {ty} {a}, {ty} {b}"));
                i += 1;
            }
            any = true;
            continue;
        }
        if !l.starts_with("  ") {
            return None;
        }
        if let Some((r, op)) = def(l) {
            let load = op.strip_prefix("load ").and_then(|l| l.split_once(", ptr %")).and_then(|(ty, p)| Some((ty, *places.get(p)?)));
            if let Some(place) = op.strip_prefix("getelementptr ") {
                places.insert(r, place);
            } else if open.is_empty() {
                read.extend(load);
            } else if extra == SPEC_MAX_NODES || !(vector_op(op) || calls(op, functions) || load.is_some_and(|l| read.contains(&l))) {
                return None;
            } else {
                extra += 1;
            }
        } else if !open.is_empty() {
            return None;
        }
        out.push(l.to_string());
    }
}

/// Escribe partido el bucle cuya cabecera es `lines[at]`, si es de los que se parten, y devuelve la
/// línea en que sigue el texto y cuántas `phi` tenía su salida.
fn rewrite<'a>(lines: &[&'a str], at: usize, pre: &'a str, functions: &HashSet<&str>, pointers: &Pointers<'a>, out: &mut String) -> Option<(usize, usize)> {
    let lp = Loop::read(lines, at, pre, functions, pointers)?;
    debug_assert_eq!(lp.pre, pre);
    // El salto al bucle ya está puesto.
    if lp.whole {
        let (from, to) = (lines[at..lp.end].join("\n"), format!("!llvm.loop !{}\ndone", lp.hint));
        let (head, tail) = from.split_once("!llvm.loop !").expect("la pista del bucle");
        let _ = writeln!(out, "{head}{to}{}", tail.split_once("\ndone").expect("la salida del bucle").1);
    } else {
        out.truncate(out.len() - lines[at - 1].len() - 1);
        lp.split(out);
    }
    Some((lp.end, lp.results.len()))
}

/// [`rewrite`] con el bucle sin saltos.
fn rewrite_flat(lines: &[&str], at: usize, pre: &str, functions: &HashSet<&str>, pointers: &Pointers, out: &mut String) -> Option<(usize, usize)> {
    let (flat, jump) = without_branches(lines, at, functions)?;
    let exits = lines.get(jump + 6..)?.iter().take_while(|l| def(l).is_some_and(|(_, o)| o.starts_with("phi "))).count();
    let all: Vec<&str> = [lines[at - 1]].into_iter().chain(flat.iter().map(String::as_str)).chain(lines[jump..jump + 6 + exits].iter().copied()).collect();
    let (end, results) = rewrite(&all, 1, pre, functions, pointers, out)?;
    Some((jump + end - 1 - flat.len(), results))
}

/// Parte los bucles de `text`, que son las funciones de un módulo, y añade a `decls` sus pistas.
pub(crate) fn split(text: String, decls: &mut BTreeSet<String>) -> String {
    let functions = scalar_functions(&text);
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::with_capacity(text.len() + text.len() / 4);
    let (mut at, mut label, mut any) = (0, "", false);
    let mut pointers = Pointers::default();
    while at < lines.len() {
        let l = lines[at];
        if l.starts_with("define ") {
            pointers = Pointers::header(l);
        } else if l.starts_with("loop")
            && at > 0
            && let Some((end, results)) =
                rewrite(&lines, at, label, &functions, &pointers, &mut out).or_else(|| rewrite_flat(&lines, at, label, &functions, &pointers, &mut out))
        {
            any = true;
            label = lines[end - results - 1].trim_end_matches(':');
            at = end;
            continue;
        } else if l.starts_with("  ") {
            pointers.see(l);
        }
        if !l.starts_with(' ') && let Some(name) = l.strip_suffix(':') {
            label = name;
        }
        out.push_str(l);
        out.push('\n');
        at += 1;
    }
    if !any {
        return text;
    }
    decls.insert("declare i64 @llvm.umax.i64(i64, i64)".into());
    for n in [4, 8, 16, 32] {
        let simd = format!(r#"!{{!"llvm.loop.vectorize.enable", i1 true}}, !{{!"llvm.loop.vectorize.width", i32 {n}}}, !{{!"llvm.loop.interleave.count", i32 1}}"#);
        if out.contains(&format!("!llvm.loop !{}\n", 910 + n)) {
            decls.insert(format!(r#"!{0} = distinct !{{!{0}, {simd}, !{{!"llvm.loop.align", i32 32}}}}"#, 910 + n));
        }
        // Una sola vuelta: sin desenrollar antes de vectorizar.
        if out.contains(&format!("!llvm.loop !{}\n", 920 + n)) {
            decls.insert(format!(
                r#"!{0} = distinct !{{!{0}, !{{!"llvm.loop.unroll.disable"}}, {simd}, !{{!"llvm.loop.vectorize.followup_vectorized", !{{!"llvm.loop.isvectorized", i32 1}}}}}}"#,
                920 + n
            ));
        }
        let ty = format!("i{}", REGISTER * 8 / n);
        if out.contains(&format!("ptr @osir.tail.{ty},")) {
            let words: Vec<String> = (0..2 * n).map(|i| format!("{ty} {}", if i < n { 0 } else { -1 })).collect();
            decls.insert(format!("@osir.tail.{ty} = private unnamed_addr constant [{} x {ty}] [{}], align 64", 2 * n, words.join(", ")));
        }
    }
    let align = r#"!{!"llvm.loop.align", i32 64}"#;
    for (id, copies) in [(970, 4), (971, 0), (972, 8)] {
        if out.contains(&format!("!llvm.loop !{id}\n")) {
            let copies = if copies == 0 { String::new() } else { format!(r#", !{{!"llvm.loop.interleave.count", i32 {copies}}}"#) };
            decls.insert(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.vectorize.width", i32 8}}{copies}, {align}}}"#));
        }
    }
    decls.insert(r#"!930 = distinct !{!930, !{!"llvm.loop.vectorize.enable", i1 false}, !{!"llvm.loop.unroll.runtime.disable"}}"#.into());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    const SUM: &str = "  %ld = load float, ptr %ep\n  %n = fadd reassoc float %acc, %ld\n";

    /// Un bucle como los de `loop_begin` y `loop_end`. `accs`: (tipo, valor inicial, siguiente).
    fn function(name: &str, params: &str, accs: &[(&str, &str, &str)], body: &str) -> String {
        let names = ["acc", "acc2", "acc3"];
        let (mut heads, mut ends) = (String::new(), String::new());
        for (a, (ty, init, next)) in names.iter().zip(accs) {
            heads += &format!("  %{a} = phi {ty} [ {init}, %ph1 ], [ %{next}, %latch1 ]\n");
            ends += &format!("  %r{a} = phi {ty} [ {init}, %entry ], [ %{next}, %latch1 ]\n");
        }
        let (ret, out) = accs.first().map_or(("void", "ret void".into()), |(ty, ..)| (*ty, format!("ret {ty} %racc")));
        // En C, lo que sobra del registro con 8 y 16 bits tiene que ir a cero.
        let ret = if ["i8", "i16"].contains(&ret) { format!("zeroext {ret}") } else { ret.into() };
        format!(
            "define {ret} @{name}({params}, i64 %a, i64 %e) {{\nentry:\n  %empty = icmp uge i64 %a, %e\n  br i1 %empty, label %done1, label %ph1\nph1:\n  br label %loop1\nloop1:\n  \
             %iv1 = phi i64 [ %a, %ph1 ], [ %ivn1, %latch1 ]\n{heads}{body}  br label %latch1\nlatch1:\n  %ivn1 = add nuw i64 %iv1, 1\n  %fin = icmp eq i64 %ivn1, %e\n  \
             br i1 %fin, label %done1, label %loop1, !llvm.loop !407\ndone1:\n{ends}  {out}\n}}\n\n"
        )
    }

    fn at(ty: &str, value: &str, base: &str) -> String {
        format!("  %p{value} = getelementptr inbounds {ty}, ptr %{base}, i64 %iv1\n  %{value} = load {ty}, ptr %p{value}\n")
    }

    fn put(ty: &str, value: &str) -> String {
        format!("  %q = getelementptr inbounds {ty}, ptr %y, i64 %iv1\n  store {ty} %{value}, ptr %q\n")
    }

    const APART: &str = "ptr noalias readonly %x, ptr noalias %y";
    const SHARED: &str = "ptr %x, ptr %y";

    fn parted(text: &str) -> String {
        split(text.to_string(), &mut BTreeSet::new())
    }

    /// (función, tipos en C de `x` e `y`, tipo del resultado).
    fn cases() -> Vec<(String, String, &'static str)> {
        let mut v = Vec::new();
        let mut add = |name: &str, c: &str, ret: &'static str, params: &str, accs: &[(&str, &str, &str)], body: String| {
            let c = if c.contains(',') { c.to_string() } else { format!("{c}, {c}") };
            v.push((function(name, params, accs, &body), c, ret));
        };
        for (ty, c) in [("i8", "uint8_t"), ("i16", "uint16_t")] {
            for op in ["add", "mul", "xor", "or", "and"] {
                add(&format!("{op}_{ty}"), c, c, APART, &[(ty, "5", "n")], at(ty, "v", "x") + &format!("  %n = {op} {ty} %acc, %v\n"));
            }
            for op in ["umax", "umin", "smax", "smin"] {
                add(&format!("{op}_{ty}"), c, c, APART, &[(ty, "5", "n")], at(ty, "v", "x") + &format!("  %n = call {ty} @llvm.{op}.{ty}({ty} %acc, {ty} %v)\n"));
            }
            let mix = at(ty, "v", "x") + &format!("  %s = lshr {ty} %v, 3\n  %m = mul {ty} %s, 37\n  %w = call {ty} @llvm.uadd.sat.{ty}({ty} %m, {ty} %v)\n") + &put(ty, "w");
            add(&format!("mix_{ty}"), c, "void", APART, &[], mix);
            let both = at(ty, "v", "x") + &format!("  %z = sub {ty} 9, %v\n") + &put(ty, "z") + &format!("  %n = add {ty} %acc, %z\n");
            add(&format!("both_{ty}"), c, c, APART, &[(ty, "1", "n")], both);
            // Lee en un ancho y acumula o escribe en otro.
            let wide = |to: &str| at(ty, "v", "x") + &format!("  %w = sext {ty} %v to {to}\n  %n = add {to} %acc, %w\n");
            add(&format!("sum_{ty}_i32"), c, "uint32_t", APART, &[("i32", "7", "n")], wide("i32"));
            add(&format!("sum_{ty}_i64"), c, "uint64_t", APART, &[("i64", "7", "n")], wide("i64"));
            let to_float = at(ty, "v", "x") + &format!("  %w = uitofp {ty} %v to float\n") + &put("float", "w");
            add(&format!("{ty}_to_float"), &format!("{c}, float"), "void", APART, &[], to_float);
            let from_i32 = at("i32", "v", "x") + &format!("  %s = ashr i32 %v, 5\n  %w = trunc i32 %s to {ty}\n") + &put(ty, "w");
            add(&format!("i32_to_{ty}"), &format!("uint32_t, {c}"), "void", APART, &[], from_i32);
        }
        // De `y` salen -1, 1 y 2, en `half` o en `i8`.
        for (name, ty, c, cast) in [("half", "half", "_Float16", "fpext"), ("i8", "i8", "signo8", "sitofp")] {
            let dot = at("float", "v", "x") + &at(ty, "w", "y") + &format!("  %f = {cast} {ty} %w to float\n  %m = fmul float %v, %f\n  %n = fadd reassoc float %acc, %m\n");
            add(&format!("dot_float_{name}"), &format!("float, {c}"), "float", APART, &[("float", "0.0", "n")], dot);
        }
        for (from, to, cast, c) in [("half", "float", "fpext", "_Float16, float"), ("float", "half", "fptrunc", "float, _Float16"), ("float", "double", "fpext", "float, double"), ("double", "float", "fptrunc", "double, float")] {
            let body = at(from, "v", "x") + &format!("  %w = {cast} {from} %v to {to}\n") + &put(to, "w");
            add(&format!("{from}_to_{to}"), c, "void", APART, &[], body);
        }
        for (ty, c) in [("float", "float"), ("double", "double")] {
            for (op, init) in [("fadd", "3.0"), ("fmul", "2.0")] {
                add(&format!("{op}_{ty}"), c, c, APART, &[(ty, init, "n")], at(ty, "v", "x") + &format!("  %n = {op} reassoc contract {ty} %acc, %v\n"));
            }
            let dot = at(ty, "v", "x") + &at(ty, "w", "y") + &format!("  %m = fmul {ty} %v, %w\n  %n = fadd reassoc {ty} %acc, %m\n");
            add(&format!("dot_{ty}"), c, c, APART, &[(ty, "0.0", "n")], dot);
            let axpy = at(ty, "v", "x") + &format!("  %m = fmul {ty} %v, 2.5\n  %w = fadd {ty} %m, 1.25\n") + &put(ty, "w");
            add(&format!("axpy_{ty}"), c, "void", APART, &[], axpy.clone());
            add(&format!("shared_{ty}"), c, "void", SHARED, &[], axpy);
            let extreme = at(ty, "v", "x") + &format!("  %c = fcmp nnan nsz ogt {ty} %v, %acc\n  %n = select nnan nsz i1 %c, {ty} %v, {ty} %acc\n");
            add(&format!("max_{ty}"), c, c, APART, &[(ty, "0.0", "n")], extreme);
            // En el sitio: lee y escribe `y`.
            let update = at(ty, "v", "x") + &at(ty, "w", "y") + &format!("  %z = fadd {ty} %v, %w\n") + &put(ty, "z");
            add(&format!("update_{ty}"), c, "void", APART, &[], update);
            // Suma y escribe a la vez.
            let both = at(ty, "v", "x") + &format!("  %z = fneg {ty} %v\n") + &put(ty, "z") + &format!("  %n = fadd reassoc {ty} %acc, %v\n");
            add(&format!("both_{ty}"), c, c, APART, &[(ty, "1.0", "n")], both);
        }
        for (ty, c) in [("i32", "uint32_t"), ("i64", "uint64_t")] {
            for op in ["add", "xor", "or", "and"] {
                add(&format!("{op}_{ty}"), c, c, APART, &[(ty, "5", "n")], at(ty, "v", "x") + &format!("  %n = {op} {ty} %acc, %v\n"));
            }
            let mix = at(ty, "v", "x") + &format!("  %s = lshr {ty} %v, 3\n  %w = xor {ty} %s, %v\n") + &put(ty, "w");
            add(&format!("mix_{ty}"), c, "void", APART, &[], mix);
        }
        add("mul_i32", "uint32_t", "uint32_t", APART, &[("i32", "3", "n")], at("i32", "v", "x") + "  %n = mul i32 %acc, %v\n");
        add("smin_i32", "uint32_t", "uint32_t", APART, &[("i32", "3", "n")], at("i32", "v", "x") + "  %n = call i32 @llvm.smin.i32(i32 %acc, i32 %v)\n");
        // Dos acumuladores: uno se puede repetir y el otro no.
        let two = at("i32", "v", "x") + "  %n = add i32 %v, %acc\n  %o = or i32 %acc2, %v\n";
        add("two_i32", "uint32_t", "uint32_t", APART, &[("i32", "1", "n"), ("i32", "2", "o")], two);
        // Un `gamma` con las dos ramas baratas, otro dentro de otro y uno que vuelve a leer lo mismo.
        let branch = |id: u32, cond: &str, ty: &str, (a, x): (&str, &str), (b, y): (&str, &str), ends: (u32, u32), r: &str| {
            let end = |own: &str, id: u32, inner: u32| if inner == 0 { format!("gamma_{own}{id}") } else { format!("gamma_m{inner}") };
            format!(
                "  br i1 %{cond}, label %gamma_a{id}, label %gamma_b{id}\ngamma_a{id}:\n{a}  br label %gamma_m{id}\ngamma_b{id}:\n{b}  br label %gamma_m{id}\ngamma_m{id}:\n  \
                 %{r} = phi {ty} [ {x}, %{} ], [ {y}, %{} ]\n",
                end("a", id, ends.0),
                end("b", id, ends.1)
            )
        };
        let cheap = branch(2, "c", "i32", ("  %t = mul i32 %v, 3\n", "%t"), ("  %u = sub i32 %v, 5\n", "%u"), (0, 0), "w");
        let sign = at("i32", "v", "x") + "  %c = icmp slt i32 %v, 0\n";
        add("gamma_sum", "uint32_t", "uint32_t", APART, &[("i32", "7", "n")], sign.clone() + &cheap + "  %n = add i32 %acc, %w\n");
        add("gamma_map", "uint32_t", "void", APART, &[], sign.clone() + &cheap + &put("i32", "w"));
        let inner = "  %d = icmp ugt i32 %v, 9\n".to_string() + &branch(3, "d", "i32", ("", "%v"), ("  %u = xor i32 %v, 5\n", "%u"), (0, 0), "z");
        let nested = branch(2, "c", "i32", ("  %t = mul i32 %v, 3\n", "%t"), (&inner, "%z"), (0, 3), "w");
        add("gamma_nested", "uint32_t", "uint32_t", APART, &[("i32", "7", "n")], sign.clone() + &nested + &put("i32", "w") + "  %n = add i32 %acc, %w\n");
        let again = at("float", "v", "x") + "  %c = fcmp olt float %v, 0.0\n";
        let twice = at("float", "u", "x") + "  %t = fdiv float 1.0, %u\n";
        add("gamma_again", "float", "void", APART, &[], again + &branch(2, "c", "float", (&twice, "%t"), ("", "2.5"), (0, 0), "w") + &put("float", "w"));
        // Contiguo, pero desde una base.
        let row = "  %b = mul i64 %a, 2\n  %b2 = sub i64 %a, %b\n  %i = add i64 %b2, %iv1\n  %i2 = add i64 %i, %a\n  %ep = getelementptr inbounds float, ptr %x, i64 %i2\n";
        add("row_float", "float", "float", APART, &[("float", "0.0", "n")], row.to_string() + SUM);
        v
    }

    #[test]
    fn every_length_matches_the_original() {
        let cases = cases();
        if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("[skip] clang not found");
            return;
        }
        let mut c = String::from(DRIVER);
        let (mut old, mut calls) = (String::new(), String::new());
        for (text, ty, ret) in &cases {
            let name = text.split_once('@').and_then(|(_, n)| n.split_once('(')).unwrap().0;
            assert!(parted(text).contains("tail1.wide:"), "{name}\n{}", parted(text));
            old += &text.replace(&format!("@{name}("), &format!("@{name}_old("));
            let _ = writeln!(c, "{ret} {name}(void*, void*, int64_t, int64_t); {ret} {name}_old(void*, void*, int64_t, int64_t);");
            let _ = match *ret {
                "void" => writeln!(calls, "    MAP({name}, {ty})"),
                _ => writeln!(calls, "    FOLD({name}, {ty}, {ret})"),
            };
        }
        let _ = writeln!(c, "int main(void) {{\n  for (int64_t n = 0; n < 270; ++n) for (int64_t a = 0; a < 3 && a <= n; ++a) {{\n{calls}  }}\n  puts(bad ? \"bad\" : \"ok\");\n  return 0;\n}}");
        let mut decls = BTreeSet::new();
        let new = split(cases.iter().map(|(t, ..)| t.as_str()).collect(), &mut decls);
        decls.insert("!407 = distinct !{!407}".into());
        for l in old.lines().filter_map(|l| l.split_once(" = call ")) {
            let (ty, call) = l.1.split_once(" @llvm.").unwrap();
            decls.insert(format!("declare {ty} @llvm.{}({ty}, {ty})", call.split_once('(').unwrap().0));
        }
        let decls: Vec<String> = decls.into_iter().collect();
        let dir = std::env::temp_dir().join(format!("osir-tails-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in [("t.ll", format!("{}\n{new}{old}", decls.join("\n"))), ("d.c", c)] {
            std::fs::write(dir.join(file), text).unwrap();
        }
        let tune = if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" };
        let built = Command::new("clang").args(["-O3", tune, "-ffp-contract=off", "-w"]).args([dir.join("d.c"), dir.join("t.ll")]).arg("-o").arg(dir.join("t")).output().unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(dir.join("t")).output().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let out = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success() && out.trim() == "ok", "{:?}\n{out}", run.status);
    }

    /// Los datos acaban justo antes de una página sin acceso. Las sumas y los productos son de
    /// enteros pequeños: cualquier orden da lo mismo. Los mapas llevan NaN, infinitos y `-0`.
    const DRIVER: &str = r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
static int bad;
static char* junto(int k, size_t bytes) {
  static char* m[3]; size_t pg = (size_t)getpagesize();
  if (!m[k]) { m[k] = mmap(0, 2 * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); if (m[k] == MAP_FAILED || mprotect(m[k] + pg, pg, PROT_NONE)) exit(3); }
  memset(m[k], 0x5A, pg);
  return m[k] + pg - bytes;
}
#define IS_F(t) ((t)0.5 != 0)
#define LLENA(p, t, n, raro) for (int64_t i = 0; i < n; ++i) { uint64_t h = (i + 7) * 0x9E3779B97F4A7C15u; \
  p[i] = IS_F(t) ? (raro && h >> 61 == 0 ? (t)__builtin_nan("") : raro && h >> 61 == 1 ? (t)-__builtin_inf() : raro && h >> 61 == 2 ? (t)-0.0 : h >> 60 == 9 ? (t)2 : h >> 63 ? (t)1 : (t)-1) : (t)(h >> 7); }
#define IGUAL(a, b, t) (!memcmp(&(a), &(b), sizeof(t)) || (IS_F(t) && (a) != (a) && (b) != (b)))
#define FALLA(f, n, a) if (bad++ < 9) printf(#f " de %lld a %lld\n", (long long)a, (long long)n);
typedef int8_t signo8;
#define FOLD(f, t, u, r) { t *x = (t*)junto(0, n * sizeof(t)); u *y = (u*)junto(1, n * sizeof(u)); LLENA(x, t, n, 0) LLENA(y, u, n, 0) \
  if (_Generic(*y, signo8: 1, default: 0)) for (int64_t i = 0; i < n; ++i) y[i] = i % 7 ? i % 3 ? 1 : -1 : 2; \
  r p = f##_old(x, y, a, n), q = f(x, y, a, n); if (!IGUAL(p, q, r)) FALLA(f, n, a) }
#define MAP(f, t, u) { t *x = (t*)junto(0, n * sizeof(t)); u *y = (u*)junto(1, n * sizeof(u)), *z = (u*)junto(2, n * sizeof(u)); LLENA(x, t, n, 1) LLENA(y, u, n, 1) LLENA(z, u, n, 1) \
  f##_old(x, y, a, n); f(x, z, a, n); int m = 0; for (int64_t i = 0; i < n; ++i) m |= !IGUAL(y[i], z[i], u); \
  size_t pg = (size_t)getpagesize(); m |= memcmp((char*)(y + n) - pg, (char*)(z + n) - pg, pg - n * sizeof(u)); if (m) FALLA(f, n, a) }
"#;

    /// El resto del compilador usa prefijos cortos con el mismo contador (`%tq152`, `%mp7`) y sufijos
    /// como `.a`. Todo lo que añade el pase tiene que distinguirse de eso.
    #[test]
    fn new_names_are_only_ours() {
        let defined = |text: &str| -> Vec<String> {
            text.lines().filter_map(|l| def(l).map(|(n, _)| n).or(l.strip_suffix(':'))).map(String::from).collect()
        };
        for (text, ..) in cases() {
            let old: HashSet<String> = defined(&text).into_iter().collect();
            let new = defined(&parted(&text));
            assert_eq!(new.iter().collect::<HashSet<_>>().len(), new.len(), "{new:?}");
            for n in new.iter().filter(|n| !old.contains(*n)) {
                let parts = [".four", ".one", ".over", ".low16", ".high16", ".low8", ".high8", ".low4", ".high4"];
                assert!(n.starts_with("tail1.") || parts.iter().any(|s| n.ends_with(s)), "{n}");
            }
        }
    }

    /// Lo último va solapado si la salida es una memoria aparte que no se lee; si no, suelto.
    #[test]
    fn only_separate_outputs_are_written_twice() {
        let cases = cases();
        let text = |name: &str| parted(&cases.iter().find(|(t, ..)| t.contains(&format!("@{name}("))).unwrap().0);
        for (name, overlaps, masked) in [
            ("axpy_float", true, false),
            ("shared_float", false, false),
            ("update_float", false, false),
            ("both_float", true, true),
            ("fadd_float", true, true),
            ("max_float", true, false),
            ("or_i32", true, false),
            ("two_i32", true, true),
        ] {
            let t = text(name);
            assert_eq!(t.contains("loop1.over:"), overlaps, "{name}\n{t}");
            assert_eq!(t.contains("@osir.tail."), masked, "{name}\n{t}");
        }
        // Memoria de trabajo del runtime: no sale de ningún parámetro.
        let body = at("float", "v", "x") + "  %w = fneg float %v\n" + &put("float", "w");
        let f = |params: &str, from: &str| {
            parted(&function("f", params, &[], &body.replace("ptr %y", "ptr %s")).replace("entry:\n", &format!("entry:\n  %s = {from}\n")))
        };
        let own = "ptr noalias %x";
        assert!(f(own, "call ptr @osir_rt_scratch_take(i64 64)").contains("loop1.over:"));
        assert!(f("ptr %x", "call noalias ptr @malloc(i64 64)").contains("loop1.over:"));
        assert!(!f("ptr %x", "call ptr @osir_rt_scratch_take(i64 64)").contains("loop1.over:"));
        for from in ["getelementptr float, ptr %x, i64 9", "call ptr @other(ptr %x)", "load ptr, ptr %x"] {
            let t = f(own, from);
            assert!(t.contains("loop1.one:") && !t.contains("loop1.over:"), "{from}\n{t}");
        }
    }

    #[test]
    fn other_loops_stay_as_they_are() {
        let sum = |body: &str| function("f", APART, &[("float", "0.0", "n")], &(at("float", "v", "x") + body));
        let add = "  %n = fadd reassoc float %acc, %v\n";
        assert_ne!(parted(&sum(add)), sum(add));
        let map = |ty: &str, body: &str| function("f", APART, &[], &(at(ty, "v", "x") + body + &put(ty, "w")));
        let pair = |join: &str| function("f", APART, &[("i32", "1", "n"), ("i32", "2", "n")], &(at("i32", "v", "x") + join + &put("i32", "v")));
        let half = |fixed: bool| {
            let f = sum("  %f = fpext half %v to float\n  %n = fadd reassoc float %acc, %f\n").replace("float, ptr %x", "half, ptr %x").replace("load float", "load half");
            if fixed { f.replace("%a, %ph1", "0, %ph1").replace("%ivn1, %e", "%ivn1, 64") } else { f }
        };
        // Con dos escrituras, o una en lo que se lee, una vuelta puede depender de otra cercana: sin copias a la fuerza.
        let twice = map("half", "  %w = fpext half %v to float\n  %j = add i64 %iv1, 3\n  %r = getelementptr inbounds float, ptr %y, i64 %j\n  store float %w, ptr %r\n").replace("half, ptr %y", "float, ptr %y").replace("store half", "store float");
        let near = map("half", "  %e1 = fpext half %v to float\n  %w = fneg float %e1\n").replace("noalias ", "").replace("half, ptr %y", "float, ptr %y").replace("store half", "store float");
        for text in [twice, near] {
            let t = parted(&text);
            assert!(t.contains("loop1.four") && !t.contains("!llvm.loop !97"), "{t}");
        }
        // Al leer `half` se pide el ancho, aunque no se parta.
        assert!(parted(&half(false)).contains("br i1 %fin.four, label %tail1.wide.end, label %loop1.four, !llvm.loop !970"));
        assert_eq!(parted(&half(true)), half(true).replace("!407", "!971"));
        assert_eq!(parted(&half(false).replace("!407", "!556")), half(false).replace("!407", "!972"));
        let fill = |ty: &str, with: &str| map(ty, "").replace(&format!("store {ty} %w"), &format!("store {ty} {with}"));
        // Con más de un byte distinto no hay `memset`, ni `memcpy` si pueden solaparse.
        for text in [fill("i32", "7"), fill("float", "%b"), fill("float", "%v").replace("noalias ", "")] {
            assert_ne!(parted(&text), text);
        }
        let branch = |hint: &str, arm: &str, value: &str| {
            sum(&format!(
                "  %c = fcmp olt float %v, 0.0\n  br i1 %c, label %gamma_a2, label %gamma_b2{hint}\ngamma_a2:\n{arm}  br label %gamma_m2\ngamma_b2:\n  br label %gamma_m2\ngamma_m2:\n  \
                 %w = phi float [ {value}, %gamma_a2 ], [ %v, %gamma_b2 ]\n  %n = fadd reassoc float %acc, %w\n"
            ))
        };
        // `%u`, después de `n` operaciones.
        let chain = |n: usize| (0..n).map(|i| format!("  %{} = fneg float %{}\n", if i + 1 == n { "u".into() } else { format!("o{i}") }, if i == 0 { "v".into() } else { format!("o{}", i - 1) })).collect::<String>();
        assert!(parted(&branch("", &chain(SPEC_MAX_NODES), "%u")).contains("tail1.wide:"));
        let split = parted(&branch("", "  %u = fneg float %v\n", "%u"));
        assert!(split.contains("tail1.wide:") && split.contains("%w.four = select i1 %c.four, float %u.four, float %v.four") && !split.contains("gamma_"), "{split}");
        let same = [
            // LLVM los cambia por `memcpy` y `memset`.
            fill("float", "%v"),
            fill("i8", "%v"),
            fill("float", "0x0000000000000000"),
            fill("i32", "-1"),
            fill("i8", "7"),
            fill("i8", "%a8"),
            // El orden de la suma importa.
            sum("  %n = fadd float %acc, %v\n"),
            // Alguien más mira lo acumulado.
            sum(&(add.to_string() + &put("float", "acc"))),
            sum(&(add.to_string() + &put("float", "n"))),
            sum("  %n = fsub reassoc float %v, %acc\n"),
            sum("  %n = fadd reassoc float %acc, %acc\n"),
            // Parece un máximo y no lo es.
            sum("  %c = fcmp ogt float %v, 1.0\n  %s = fadd reassoc float %acc, %v\n  %n = select i1 %c, float %s, float %acc\n"),
            sum("  %c = fcmp ogt float %v, %acc\n  %n = select i1 %c, float %acc, float %v\n"),
            // Cada acumulador depende del otro.
            pair("  %n = add i32 %acc, %acc2\n"),
            pair("  %n = call i32 @llvm.smax.i32(i32 %acc, i32 %acc2)\n"),
            // Con 8 y 16 bits, LLVM ya hace algo parecido si no se puede solapar.
            map("i8", "  %w = add i8 %v, 1\n").replace("noalias ", ""),
            // Cada posición desplaza lo suyo: no hay instrucción.
            map("i16", "  %w = lshr i16 9, %v\n"),
            // El orden importa también al leer `half`, con cualquier pista.
            half(false).replace("reassoc ", ""),
            half(false).replace("reassoc ", "").replace("!407", "!556"),
            // De uno en uno salen antes.
            map("i64", "  %w = mul i64 %v, %v\n"),
            map("i64", "  %w = call i64 @llvm.ctlz.i64(i64 %v, i1 false)\n"),
            // Función con efectos, o desconocida.
            map("float", "  %w = call float @other(float %v)\n"),
            // Una posición que no es la siguiente.
            map("float", "  %w = fneg float %v\n").replace("ptr %x, i64 %iv1", "ptr %x, i64 %far").replace("  %pv =", "  %far = mul i64 %iv1, 3\n  %pv ="),
            // Escribe siempre en el mismo sitio.
            map("float", "  %w = fneg float %v\n").replace("ptr %y, i64 %iv1", "ptr %y, i64 %a"),
            map("float", "  %w = fneg float %v\n").replace("ptr %q\n", "ptr %q, align 4, !nontemporal !9\n"),
            // Vueltas a la vista: LLVM ya hace lo que toca.
            sum(add).replace("%a, %ph1", "0, %ph1").replace("%ivn1, %e", "%ivn1, 12"),
            // Pistas propias.
            sum(add).replace("!407", "!556"),
            // Una rama que lee lo que las demás vueltas no leen, que puede fallar, que escribe o que lee de `y`.
            branch("", &(at("float", "u", "x").replace("%iv1", "%a")), "%u"),
            branch("", "  %b1 = fptosi float %v to i32\n  %b2 = sdiv i32 9, %b1\n  %u = sitofp i32 %b2 to float\n", "%u"),
            branch("", &(at("float", "u", "x") + "  store float %u, ptr %pu\n"), "%u"),
            branch("", &at("float", "u", "y"), "%u"),
            // Demasiadas operaciones para hacerlas siempre.
            branch("", &chain(SPEC_MAX_NODES + 1), "%u"),
            // El autor ha dicho cuál es la probable.
            branch(", !prof !3", "  %u = fneg float %v\n", "%u"),
            // Solo se acumula en una de las ramas.
            branch("", "  %u = fadd reassoc float %acc, %v\n", "%u").replace("%n = fadd reassoc float %acc, %w", "%n = fadd reassoc float %w, 0.0"),
        ];
        for text in same {
            assert_eq!(parted(&text), text);
        }
        // Una función sin saltos ni memoria sí entra en el bucle por registros.
        let twice = "define float @other(float %v) {\nentry:\n  %r = fadd float %v, %v\n  ret float %r\n}\n\n";
        let call = map("float", "  %w = call float @other(float %v)\n");
        assert!(parted(&format!("{call}{twice}")).contains("loop1.over:"));
    }
}
