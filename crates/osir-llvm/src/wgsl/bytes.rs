//! Productos de bytes y reducciones por subgrupos en WGSL.
//!
//! WebGPU no tiene memoria de 8 bits: cada lectura de un `u8` o un `i8` es un índice de 64 bits emulado, su comprobación, una
//! palabra y un desplazamiento. En `fold<+, i32<wrap>> { a · b }` con `a` y `b` seguidos en memoria se leen palabras enteras y
//! se multiplican los cuatro bytes a la vez con `dot` de `vec4`. La comprobación se hace una vez, antes del bucle: si algo no
//! cabe se sigue por el bucle de siempre, que además recoge la cola y las trampas. Una fila que no empieza en múltiplo de cuatro
//! junta los finales de dos palabras seguidas.
//!
//! El código que sale vale para cualquier navegador. Lo que alguno puede no tener va detrás de `// @osir-si CARACTERÍSTICA`, en
//! líneas que empiezan por `//| `, y lo portable que sustituye, entre `// @osir-si-no` y `// @osir-fin`. `adaptaWgsl` de
//! `tools/osir-web/osir-wgsl.js` activa lo que tenga el navegador.
use super::*;
use osir_core::facts::for_each_expr_in_kind;

/// `with`, que necesita `feature`, y `without`, que es lo activo si nadie lo cambia.
fn optional(feature: &str, with: &str, without: &str) -> String {
    let mut s = format!("// @osir-si {feature}\n");
    for l in with.lines() {
        let _ = writeln!(s, "//| {l}");
    }
    s + "// @osir-si-no\n" + without + "// @osir-fin\n"
}

/// Suma de cuatro productos de bytes, según el signo de cada operando.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Dot4 {
    Signed,
    Unsigned,
    /// El primero sin signo y el segundo con él.
    Mixed,
}

impl Dot4 {
    fn name(self) -> &'static str {
        match self {
            Dot4::Signed => "osir_dot4_i8",
            Dot4::Unsigned => "osir_dot4_u8",
            Dot4::Mixed => "osir_dot4_us",
        }
    }
    /// El tipo de la suma.
    fn ty(self) -> &'static str {
        if self == Dot4::Unsigned { "u32" } else { "i32" }
    }
}

/// La directiva de los subgrupos, que va delante de cualquier declaración.
pub(super) fn enable_subgroups() -> String {
    optional("subgroups", "enable subgroups;\n", "")
}

/// La función de cada producto. `dot4I8Packed` no va más rápida que extender los bytes en vectores (medido en un M4).
pub(super) fn helpers(dots: &BTreeSet<Dot4>) -> String {
    let mut s = String::new();
    for &d in dots {
        let signed = |x: &str| format!("(bitcast<vec4<i32>>(vec4<u32>({x}) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u))");
        let unsigned = |x: &str| format!("((vec4<u32>({x}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xffu))");
        let (a, b) = match d {
            Dot4::Signed => (signed("a"), signed("b")),
            Dot4::Unsigned => (unsigned("a"), unsigned("b")),
            Dot4::Mixed => (format!("vec4<i32>{}", unsigned("a")), signed("b")),
        };
        let _ = writeln!(s, "fn {}(a: u32, b: u32) -> {} {{ return dot({a}, {b}); }}", d.name(), d.ty());
    }
    s
}

/// Operación sobre los cuatro bytes sin signo de una palabra.
enum Step {
    Shr(u32),
    /// Lo que se desplaza se calcula fuera del bucle.
    ShrVar(Expr),
    And(u32),
}

struct Lane {
    slice: String,
    /// Lo que se suma al índice del bucle.
    base: Option<Expr>,
    steps: Vec<Step>,
    range: (i64, i64),
}

const I8: (i64, i64) = (-128, 127);
const U8: (i64, i64) = (0, 255);

fn within(x: (i64, i64), y: (i64, i64)) -> bool {
    y.0 <= x.0 && x.1 <= y.1
}

fn literal(e: &Expr) -> Option<u64> {
    if let Expr::Lit(Literal::UInt(k), _) = e { Some(*k) } else { None }
}

fn count_reads(e: &Expr) -> usize {
    match e {
        Expr::Index(b, i) => 1 + count_reads(b) + count_reads(i),
        Expr::Field(b, _) => count_reads(b),
        _ => 0,
    }
}

impl KernelBuilder<'_> {
    fn byte_lane(&self, e: &Expr, defs: &HashMap<&str, &NodeKind>, idx_var: &str, depth: u32) -> Option<Lane> {
        if depth > 12 {
            return None;
        }
        // Un valor de fuera del bucle: lo de dentro está en `defs`.
        let outer = |e: &Expr| match e {
            Expr::Var(v) => v != idx_var && !defs.contains_key(v.as_str()),
            Expr::Lit(..) => true,
            _ => false,
        };
        match e {
            Expr::Index(s, x) => {
                let (Expr::Var(s), Expr::Var(x)) = (&**s, &**x) else { return None };
                let Some(TypeExpr::Slice { cap, elem, .. }) = self.outer.get(s) else { return None };
                let TypeExpr::Int { signed, width: IntWidth::W8, .. } = **elem else { return None };
                if !matches!(wgsl_atomic_ty(*cap, elem), Ok(None)) {
                    return None;
                }
                let is_idx = |e: &Expr| matches!(e, Expr::Var(v) if v == idx_var);
                let base = if x == idx_var {
                    None
                } else {
                    let NodeKind::PrimOp { name, args, .. } = defs.get(x.as_str())? else { return None };
                    match args.as_slice() {
                        [i, b] | [b, i] if name == "u64.add" && is_idx(i) && outer(b) => Some(b.clone()),
                        _ => return None,
                    }
                };
                Some(Lane { slice: s.clone(), base, steps: Vec::new(), range: if signed { I8 } else { U8 } })
            }
            Expr::Var(v) => match defs.get(v.as_str())? {
                NodeKind::Cast { target_ty, value } => {
                    let l = self.byte_lane(value, defs, idx_var, depth + 1)?;
                    let (signed, bits, _) = int_parts(target_ty)?;
                    let bits = bits.min(32);
                    let holds = if signed { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { (0, (1i64 << bits) - 1) };
                    within(l.range, holds).then_some(l)
                }
                NodeKind::PrimOp { name, args, .. } => {
                    let (ty, op) = name.split_once('.')?;
                    let (_, bits, _) = int_parts(&prefix_type(ty)?)?;
                    let [x, y] = args.as_slice() else { return None };
                    if bits > 32 {
                        return None;
                    }
                    let (x, y) = if op == "and" && literal(y).is_none() { (y, x) } else { (x, y) };
                    let mut l = self.byte_lane(x, defs, idx_var, depth + 1)?;
                    if l.range.0 < 0 {
                        return None;
                    }
                    match (op, literal(y)) {
                        ("and", Some(m)) => {
                            l.steps.push(Step::And((m & 255) as u32));
                            l.range.1 = l.range.1.min((m & 255) as i64);
                        }
                        ("shr", Some(k)) => {
                            let k = (k as u32) & (bits - 1);
                            l.steps.push(Step::Shr(k));
                            l.range.1 >>= k.min(8);
                        }
                        ("shr", None) if ty == "u32" && outer(y) => l.steps.push(Step::ShrVar(y.clone())),
                        _ => return None,
                    }
                    Some(l)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Los dos operandos si el cuerpo es `a · b` con bytes seguidos y nada más puede parar ni leer.
    fn byte_product(&self, op: ReduceOp, acc_ty: &TypeExpr, idx_var: &str, body: RegionId) -> Option<(Lane, Lane)> {
        if op != ReduceOp::Add || !matches!(acc_ty, TypeExpr::Int { width: IntWidth::W32, sem: IntSem::Wrap, .. }) || self.inline_depth > 0 {
            return None;
        }
        let reg = self.m.region(body);
        let (mut defs, mut reads): (HashMap<&str, &NodeKind>, usize) = (HashMap::new(), 0);
        for &n in &reg.nodes {
            let n = self.m.node(n);
            let pure = match &n.kind {
                NodeKind::Const { .. } => true,
                NodeKind::PrimOp { sem, .. } => matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))),
                NodeKind::Cast { target_ty, .. } => matches!(target_ty, TypeExpr::Int { sem: IntSem::Wrap, .. }),
                _ => false,
            };
            if !pure {
                return None;
            }
            for_each_expr_in_kind(&n.kind, &mut |e| reads += count_reads(e));
            defs.insert(n.bindings.first()?, &n.kind);
        }
        let [Expr::Var(p)] = terminator_exprs(&reg.term).as_slice() else { return None };
        let NodeKind::PrimOp { name, args, .. } = defs.get(p.as_str())? else { return None };
        let [x, y] = args.as_slice() else { return None };
        if !matches!(name.as_str(), "i32.mul" | "u32.mul") || reads != 2 {
            return None;
        }
        Some((self.byte_lane(x, &defs, idx_var, 0)?, self.byte_lane(y, &defs, idx_var, 0)?))
    }

    /// Delante del bucle de un `fold` desde cero hasta `end`: las palabras que se puedan, y deja en `at` por dónde seguir.
    pub(super) fn byte_words(&mut self, op: ReduceOp, acc_ty: &TypeExpr, (end, idx_var, body): (&str, &str, RegionId), acc: &str, at: &str) -> WResult<()> {
        let Some((a, b)) = self.byte_product(op, acc_ty, idx_var, body) else { return Ok(()) };
        let (dot, a, b) = match (within(a.range, I8), within(b.range, I8)) {
            (true, true) => (Dot4::Signed, a, b),
            _ if a.range.0 >= 0 && b.range.0 >= 0 => (Dot4::Unsigned, a, b),
            (false, _) => (Dot4::Mixed, a, b),
            _ => (Dot4::Mixed, b, a),
        };
        let n = self.fresh();
        let mut fits = vec![format!("{end}.x > 3u && {end}.y == 0u")];
        // La palabra de cada operando, si las dos filas empiezan en múltiplo de cuatro y si no.
        let (mut whole, mut split, mut skew) = (Vec::new(), Vec::new(), Vec::new());
        for l in [&a, &b] {
            let (sl, ..) = self.read_slice(&l.slice)?;
            let (len, buf) = (format!("{sl}_len"), format!("{}_{sl}", self.pfx));
            // Con más de 2^32 elementos la mitad baja no basta para comprobar el límite.
            fits.push(format!("{len}.y == 0u"));
            let (aligned, any) = match &l.base {
                None => {
                    fits.push(format!("{end}.x <= {len}.x"));
                    (format!("{buf}[{n}]"), format!("{buf}[{n}]"))
                }
                Some(e) => {
                    let v = self.expr(e, Some(&TypeExpr::u64_wrap()))?.0;
                    let v = self.tmp("vec2<u32>", v);
                    fits.push(format!("{v}.y == 0u && {v}.x <= {len}.x && {end}.x <= {len}.x - {v}.x"));
                    let from = self.tmp("u32", format!("{v}.x >> 2u"));
                    let bits = self.tmp("u32", format!("({v}.x & 3u) << 3u"));
                    let word = format!("{buf}[{from} + {n}]");
                    // Desplazar 32 de una vez no deja cero: con `bits` a cero la segunda palabra tiene que desaparecer.
                    let any = format!("(({word} >> {bits}) | (({buf}[{from} + {n} + 1u] << 1u) << (31u - {bits})))");
                    skew.push(bits);
                    (word, any)
                }
            };
            let mut words = [aligned, any];
            for s in &l.steps {
                let (k, m) = match s {
                    Step::Shr(0) => continue,
                    Step::Shr(k) if *k > 7 => ("0u".into(), "0u".into()),
                    Step::Shr(k) => (format!("{k}u"), format!("0x{:08x}u", (0xff >> k) * 0x0101_0101u32)),
                    Step::And(m) => ("0u".into(), format!("0x{:08x}u", m * 0x0101_0101)),
                    Step::ShrVar(e) => {
                        let v = self.expr(e, None)?.0;
                        let k = self.tmp("u32", format!("{v} & 31u"));
                        let m = self.tmp("u32", format!("select((0xffu >> {k}) * 0x01010101u, 0u, {k} > 7u)"));
                        (k, m)
                    }
                };
                for w in &mut words {
                    *w = if k == "0u" { format!("({w} & {m})") } else { format!("(({w} >> {k}) & {m})") };
                }
            }
            let [aligned, any] = words;
            whole.push(aligned);
            split.push(any);
        }
        self.dots.insert(dot);
        let acc_t = self.ty(acc_ty)?;
        let turns = |w: &[String]| {
            let sum = format!("{}({}, {})", dot.name(), w[0], w[1]);
            let sum = if acc_t == dot.ty() { sum } else { format!("bitcast<{acc_t}>({sum})") };
            format!("for (var {n}: u32 = 0u; {n} < ({end}.x >> 2u); {n}++) {{ {acc} += {sum}; }}")
        };
        let (whole, split) = (turns(&whole), turns(&split));
        self.push(format!("if ({}) {{", fits.join(" && ")));
        if skew.is_empty() {
            self.push(format!("\t{whole}"));
        } else {
            self.push(format!("\tif (({}) == 0u) {{", skew.join(" | ")));
            self.push(format!("\t\t{whole}"));
            self.push("\t} else {");
            self.push(format!("\t\t{split}"));
            self.push("\t}");
        }
        self.push(format!("\t{at} = vec2<u32>({end}.x & 0xfffffffcu, 0u);"));
        self.push("}");
        Ok(())
    }
}

/// `{pfx}_junta`: lo que suma un grupo de trabajo, solo para enteros de 32 bits, en los que el orden no cambia el resultado.
/// Cada subgrupo reduce lo suyo con una instrucción y lo deja en un atómico: una barrera en lugar de una por nivel del árbol.
pub(super) fn subgroup_reduce(pfx: &str, op: ReduceOp, ty: &str, identity: &str, comb: &str, shared: &str, tg: u32) -> Option<String> {
    if !matches!(ty, "i32" | "u32") {
        return None;
    }
    let (sub, atomic, from_zero) = match op {
        ReduceOp::Add => ("subgroupAdd", "atomicAdd", true),
        ReduceOp::BitOr => ("subgroupOr", "atomicOr", true),
        ReduceOp::BitXor => ("subgroupXor", "atomicXor", true),
        ReduceOp::BitAnd => ("subgroupAnd", "atomicAnd", false),
        ReduceOp::Min => ("subgroupMin", "atomicMin", false),
        ReduceOp::Max => ("subgroupMax", "atomicMax", false),
        ReduceOp::Mul => return None,
    };
    // La memoria del grupo empieza a cero, que no es el neutro de estas.
    let start = if from_zero { String::new() } else { format!("\tif (lid == 0u) {{ atomicStore(&{pfx}_total, {identity}); }}\n\tworkgroupBarrier();\n") };
    let sig = format!("fn {pfx}_junta(x: {ty}, lid: u32) -> {ty} {{\n");
    let with = format!(
        "var<workgroup> {pfx}_total: atomic<{ty}>;\n\
         {sig}{start}\tlet s: {ty} = {sub}(x);\n\
         \tif (subgroupElect()) {{ {atomic}(&{pfx}_total, s); }}\n\
         \tworkgroupBarrier();\n\
         \treturn atomicLoad(&{pfx}_total);\n\
         }}\n"
    );
    let without = format!(
        "{shared}{sig}\t{pfx}_shared[lid] = x;\n\
         \tworkgroupBarrier();\n\
         \tfor (var s: u32 = {tg}u >> 1u; s > 0u; s = s >> 1u) {{\n\
         \t\tif (lid < s) {{ {pfx}_shared[lid] = {comb}; }}\n\
         \t\tworkgroupBarrier();\n\
         \t}}\n\
         \treturn {pfx}_shared[0u];\n\
         }}\n"
    );
    Some(optional("subgroups", &with, &without))
}
