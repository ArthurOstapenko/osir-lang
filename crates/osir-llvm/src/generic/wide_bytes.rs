//! `fold<+, f32<reassoc>>` corto cuyo cuerpo pasa bytes a `f32` (pesos de 4, 5, 6 u 8 bits por
//! entradas `f32`, en grupos de 32), en ARM64.
//!
//! LLVM vectoriza estos bucles de 16 en 16, pero al pasar cada cuatro bytes a `f32` gasta tres
//! instrucciones en ensancharlos (`zip`, `bic`, `ushll`) y otra en convertirlos. Con una tabla
//! (`tbl`) cada byte cae ya en su sitio de un registro de 32 bits: una instrucción y la conversión.
//! En el M4, con un hilo, los productos Q4_K, Q5_K y Q6_K de un GGUF van 1,4× más rápidos y el
//! Q8_0 1,8×.
//!
//! Aquí el cuerpo sale ya de 16 en 16, operación por operación y en el mismo orden que el bucle de
//! uno en uno: las cuentas enteras se hacen en bytes, que es donde caben, y las de coma flotante
//! llevan las marcas de siempre. La suma empieza y acaba como la deja LLVM (el neutro `-0.0` en
//! los carriles que no llevan el valor inicial y `llvm.vector.reduce.fadd` al final), así que el
//! resultado es el mismo bit a bit que antes.
//!
//! Eso solo es así en los bucles con un tope a la vista, `min(n, 16)` o `min(n, 32)`, y cuando dan
//! todas las vueltas del tope (los grupos de 32 de un GGUF): ahí LLVM suma con un solo acumulador
//! de 16, o con dos que al juntarse dan lo mismo. Con menos vueltas termina con trozos de 8 o de
//! 4, y sin tope reparte la suma entre varios acumuladores: el resultado sería otro, y en los
//! bucles largos y sencillos esta forma pierde (0,85× con 4.096 elementos). Todo eso sigue por el
//! bucle de siempre, sin tocar.
//!
//! Solo entran cuerpos sin saltos, llamadas ni escrituras, con todas las lecturas seguidas
//! (`s[base + i]`, comprobadas una vez delante) y con al menos una conversión de byte a `f32`.
//! De cada entero se sigue entre qué valores está: un desplazamiento a la derecha, una
//! comparación o una conversión solo valen si el valor entero cabe en el byte.
use super::byte_floats::hoisted_base;
use super::*;

const LANES: u64 = 16;
/// El tope más largo con el que la suma de LLVM da lo mismo que un solo acumulador de 16.
const MOST: u64 = 32;
/// Lo que se cambia por el nombre de cada trozo de 16 al generarlo: hasta entonces no se gasta
/// un número. `HERE` más `i` es por dónde empieza el trozo.
const HERE: &str = "%wb@.";
/// Lo mismo para lo que se calcula una vez delante.
const ONCE: &str = "%wb@once.";

/// Lo que vale un nombre del cuerpo, ya de 16 en 16.
#[derive(Clone)]
enum Wide {
    /// Índice `base + i` de una lectura: solo sirve para leer.
    Index,
    /// `<16 x i8>` con los ocho bits bajos del entero y, si se sabe, entre qué valores está.
    Bytes(String, Option<(i128, i128)>),
    /// `<16 x float>`.
    Floats(String),
    /// `<16 x i1>`: una comparación entre bytes.
    Mask(String),
}

pub(super) struct WideBytes {
    /// Delante del bucle: punteros y valores repetidos en los 16 carriles.
    pre: Vec<String>,
    /// Un trozo: los 16 elementos desde `%wb@.i`.
    body: Vec<String>,
    term: String,
    /// Las vueltas del tope: solo con todas va por aquí.
    turns: u64,
}

struct Walk<'a> {
    b: &'a Body,
    hoists: &'a [(Rc<SliceV>, Hoist)],
    idx_var: &'a str,
    vals: HashMap<&'a str, Wide>,
    pre: Vec<String>,
    body: Vec<String>,
    loads: HashMap<(String, String), String>,
    splats: HashMap<(&'static str, String), String>,
    n: u32,
    converted: bool,
}

/// Valores que caben en un entero del tipo.
fn range(signed: bool, width: IntWidth) -> (i128, i128) {
    let bits = int_bits(width);
    if signed { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits.min(126)) - 1) }
}

/// El menor `2^n - 1` que no baja de `x`.
fn ones(x: i128) -> i128 {
    let mut m = 0;
    while m < x {
        m = m * 2 + 1;
    }
    m
}

fn int_of(name: &str) -> Option<(bool, IntWidth, &str)> {
    let (ty, op) = name.split_once('.')?;
    let width = match &ty[1..] {
        "8" => IntWidth::W8,
        "16" => IntWidth::W16,
        "32" => IntWidth::W32,
        "64" => IntWidth::W64,
        _ => return None,
    };
    match &ty[..1] {
        "u" => Some((false, width, op)),
        "i" => Some((true, width, op)),
        _ => None,
    }
}

impl<'a> Walk<'a> {
    fn reg(&mut self) -> String {
        self.n += 1;
        format!("{HERE}{}", self.n)
    }

    fn line(&mut self, op: String) -> String {
        let r = self.reg();
        self.body.push(format!("{r} = {op}"));
        r
    }

    fn before(&mut self, op: String) -> String {
        self.n += 1;
        let r = format!("{ONCE}{}", self.n);
        self.pre.push(format!("{r} = {op}"));
        r
    }

    /// `value` en los 16 carriles.
    fn splat(&mut self, lt: &'static str, value: &str) -> String {
        if let Some(r) = self.splats.get(&(lt, value.to_string())) {
            return r.clone();
        }
        let one = self.before(format!("insertelement <{LANES} x {lt}> poison, {lt} {value}, i32 0"));
        let all = self.before(format!("shufflevector <{LANES} x {lt}> {one}, <{LANES} x {lt}> poison, <{LANES} x i32> zeroinitializer"));
        self.splats.insert((lt, value.to_string()), all.clone());
        all
    }

    /// `s[i]` de 16 en 16, si `i` es `base + iv` y ya está comprobado.
    fn read(&mut self, s: &Expr, i: &Expr) -> Option<Wide> {
        let (Expr::Var(s), Expr::Var(i)) = (s, i) else { return None };
        let V::Slice(sv) = self.b.vals.get(s)? else { return None };
        let Mem::Scalar(ptr) = &sv.mem else { return None };
        if sv.atomic.is_some() {
            return None;
        }
        let base = hoisted_base(self.hoists, sv, i, self.idx_var)?;
        let (lt, align, bytes) = match &sv.elem {
            TypeExpr::Float { width: FloatWidth::F32, .. } => ("float", 4, None),
            TypeExpr::Int { signed, width: IntWidth::W8, .. } => ("i8", 1, Some(range(*signed, IntWidth::W8))),
            _ => return None,
        };
        let key = (ptr.clone(), base.clone());
        let v = match self.loads.get(&key) {
            Some(v) => v.clone(),
            None => {
                let p = self.before(format!("getelementptr inbounds {lt}, ptr {ptr}, i64 {base}"));
                let q = self.line(format!("getelementptr inbounds {lt}, ptr {p}, i64 {HERE}i"));
                let v = self.line(format!("load <{LANES} x {lt}>, ptr {q}, align {align}"));
                self.loads.insert(key, v.clone());
                v
            }
        };
        Some(if bytes.is_some() { Wide::Bytes(v, bytes) } else { Wide::Floats(v) })
    }

    fn bytes(&mut self, e: &Expr) -> Option<(String, Option<(i128, i128)>)> {
        match e {
            Expr::Var(v) => match self.vals.get(v.as_str()) {
                Some(Wide::Bytes(r, at)) => Some((r.clone(), *at)),
                Some(_) => None,
                // De fuera del bucle: sus ocho bits bajos en los 16. Solo de un byte se sabe el valor.
                None => match self.b.vals.get(v)? {
                    V::S(r, TypeExpr::Int { signed, width, .. }) => {
                        let low = if *width == IntWidth::W8 { r.clone() } else { self.before(format!("trunc {} {r} to i8", int_lty(*width))) };
                        Some((self.splat("i8", &low), (*width == IntWidth::W8).then(|| range(*signed, IntWidth::W8))))
                    }
                    _ => None,
                },
            },
            Expr::Index(s, i) => match self.read(s, i)? {
                Wide::Bytes(r, at) => Some((r, at)),
                _ => None,
            },
            Expr::Lit(Literal::UInt(c), _) => {
                let r = self.splat("i8", &(*c as u8 as i8).to_string());
                Some((r, Some((*c as i128, *c as i128))))
            }
            _ => None,
        }
    }

    fn floats(&mut self, e: &Expr) -> Option<String> {
        match e {
            Expr::Var(v) => match self.vals.get(v.as_str()) {
                Some(Wide::Floats(r)) => Some(r.clone()),
                Some(_) => None,
                // De fuera del bucle: el mismo en los 16.
                None => match self.b.vals.get(v)? {
                    V::S(r, TypeExpr::Float { width: FloatWidth::F32, .. }) => Some(self.splat("float", &r.clone())),
                    _ => None,
                },
            },
            Expr::Index(s, i) => match self.read(s, i)? {
                Wide::Floats(r) => Some(r),
                _ => None,
            },
            Expr::Lit(lit @ Literal::Float(_), _) => {
                let c = fmt_llvm_lit(lit, &TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 })?;
                Some(self.splat("float", &c))
            }
            _ => None,
        }
    }

    /// Cuentas con enteros, en bytes. Sumar, restar, desplazar a la izquierda y las operaciones
    /// de bits dan los ocho bits bajos correctos aunque el entero no quepa en un byte.
    fn int_op(&mut self, (signed, width, op): (bool, IntWidth, &str), args: &[Expr]) -> Option<Wide> {
        let [x, y] = args else { return None };
        let fits = range(signed, width);
        let inside = |at: Option<(i128, i128)>| at.filter(|&(lo, hi)| fits.0 <= lo && hi <= fits.1);
        let bits = int_bits(width) as u64;
        // Comparar bytes es comparar los enteros solo si los dos caben, sin signo o con él.
        if matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
            let ((a, ra), (c, rc)) = (self.bytes(x)?, self.bytes(y)?);
            let (lo, hi) = ra.zip(rc).map(|(p, q)| (p.0.min(q.0), p.1.max(q.1)))?;
            let sign = if 0 <= lo && hi <= 255 { "u" } else if -128 <= lo && hi <= 127 { "s" } else { return None };
            let pred = if matches!(op, "eq" | "ne") { op.to_string() } else { format!("{sign}{op}") };
            return Some(Wide::Mask(self.line(format!("icmp {pred} <{LANES} x i8> {a}, {c}"))));
        }
        if matches!(op, "shl" | "shr") {
            let (r, at) = self.bytes(x)?;
            // El valor completo tiene que estar en el byte para que entren ceros por arriba.
            let whole = at.filter(|&(lo, hi)| 0 <= lo && hi <= 255);
            if op == "shr" && (signed || whole.is_none()) {
                return None;
            }
            let t = format!("<{LANES} x i8>");
            return match y {
                Expr::Lit(Literal::UInt(k), _) => {
                    let k = k % bits;
                    let llvm = if op == "shl" { "shl" } else { "lshr" };
                    let v = if k >= 8 { "zeroinitializer".to_string() } else { let by = self.splat("i8", &k.to_string()); self.line(format!("{llvm} {t} {r}, {by}")) };
                    let at = at.and_then(|(lo, hi)| if op == "shl" { (lo >= 0 && k < 64).then(|| (lo << k, hi << k)) } else { Some((lo >> k.min(100), hi >> k.min(100))) });
                    Some(Wide::Bytes(v, inside(at)))
                }
                // Un desplazamiento que llega de fuera: de 8 en adelante no queda nada.
                Expr::Var(k) if op == "shr" && !self.vals.contains_key(k.as_str()) => {
                    let V::S(k, TypeExpr::Int { width: kw, .. }) = self.b.vals.get(k)? else { return None };
                    if *kw != width {
                        return None;
                    }
                    let lt = int_lty(width);
                    let m = self.before(format!("and {lt} {k}, {}", bits - 1));
                    let big = self.before(format!("icmp ugt {lt} {m}, 7"));
                    let low = self.before(format!("and {lt} {m}, 7"));
                    let low = if width == IntWidth::W8 { low } else { self.before(format!("trunc {lt} {low} to i8")) };
                    let by = self.splat("i8", &low);
                    let v = self.line(format!("lshr {t} {r}, {by}"));
                    let v = self.line(format!("select i1 {big}, {t} zeroinitializer, {t} {v}"));
                    Some(Wide::Bytes(v, whole.map(|(_, hi)| (0, hi))))
                }
                _ => None,
            };
        }
        let (a, ra) = self.bytes(x)?;
        let (c, rc) = self.bytes(y)?;
        let positive = |at: Option<(i128, i128)>| at.filter(|&(lo, _)| lo >= 0);
        let (llvm, at) = match op {
            "and" => ("and", match (positive(ra), positive(rc)) {
                (Some((_, p)), Some((_, q))) => Some((0, p.min(q))),
                (Some((_, p)), None) | (None, Some((_, p))) => Some((0, p)),
                _ => None,
            }),
            "or" | "xor" => (op, positive(ra).zip(positive(rc)).map(|((_, p), (_, q))| (0, ones(p.max(q))))),
            "add" => ("add", ra.zip(rc).map(|((p, q), (r, s))| (p + r, q + s))),
            "sub" => ("sub", ra.zip(rc).map(|((p, q), (r, s))| (p - s, q - r))),
            _ => return None,
        };
        let v = self.line(format!("{llvm} <{LANES} x i8> {a}, {c}"));
        Some(Wide::Bytes(v, inside(at)))
    }

    /// `select(c, x, y)` carril a carril, de bytes o de `f32`.
    fn select(&mut self, args: &[Expr]) -> Option<Wide> {
        let [Expr::Var(c), x, y] = args else { return None };
        let Wide::Mask(m) = self.vals.get(c.as_str())?.clone() else { return None };
        if let (Some((a, ra)), Some((c, rc))) = (self.bytes(x), self.bytes(y)) {
            let v = self.line(format!("select <{LANES} x i1> {m}, <{LANES} x i8> {a}, <{LANES} x i8> {c}"));
            return Some(Wide::Bytes(v, ra.zip(rc).map(|(p, q)| (p.0.min(q.0), p.1.max(q.1)))));
        }
        let (a, c) = (self.floats(x)?, self.floats(y)?);
        Some(Wide::Floats(self.line(format!("select <{LANES} x i1> {m}, <{LANES} x float> {a}, <{LANES} x float> {c}"))))
    }

    /// Los 16 bytes, cada uno en su registro de 32 bits con una tabla, y de ahí a `f32`. Un valor
    /// sin signo va en el byte bajo. Uno con signo va en el alto, y la conversión lo divide por 2^24.
    fn convert(&mut self, r: &str, (lo, hi): (i128, i128)) -> Option<String> {
        let unsigned = 0 <= lo && hi <= 255;
        if !unsigned && !(-128 <= lo && hi <= 127) {
            return None;
        }
        let mut parts = Vec::new();
        for q in 0..LANES / 4 {
            let places = (0..4)
                .flat_map(|j| {
                    let from = (q * 4 + j) as i64;
                    if unsigned { [from, -1, -1, -1] } else { [-1, -1, -1, from] }
                })
                .map(|i| format!("i8 {i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let t = self.line(format!("call <16 x i8> @llvm.aarch64.neon.tbl1.v16i8(<16 x i8> {r}, <16 x i8> <{places}>)"));
            let w = self.line(format!("bitcast <16 x i8> {t} to <4 x i32>"));
            parts.push(if unsigned {
                self.line(format!("uitofp <4 x i32> {w} to <4 x float>"))
            } else {
                self.line(format!("call <4 x float> @llvm.aarch64.neon.vcvtfxs2fp.v4f32.v4i32(<4 x i32> {w}, i32 24)"))
            });
        }
        let seq = |n: u64| (0..n).map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", ");
        let lo = self.line(format!("shufflevector <4 x float> {}, <4 x float> {}, <8 x i32> <{}>", parts[0], parts[1], seq(8)));
        let hi = self.line(format!("shufflevector <4 x float> {}, <4 x float> {}, <8 x i32> <{}>", parts[2], parts[3], seq(8)));
        self.converted = true;
        Some(self.line(format!("shufflevector <8 x float> {lo}, <8 x float> {hi}, <{LANES} x i32> <{}>", seq(LANES))))
    }

    fn cast(&mut self, target: &TypeExpr, value: &Expr) -> Option<Wide> {
        let from = match value {
            Expr::Index(s, i) => self.read(s, i)?,
            Expr::Var(v) => self.vals.get(v.as_str())?.clone(),
            _ => return None,
        };
        match (target, from) {
            (TypeExpr::Int { signed, width, sem: IntSem::Wrap }, Wide::Bytes(r, at)) => {
                let fits = range(*signed, *width);
                Some(Wide::Bytes(r, at.filter(|&(lo, hi)| fits.0 <= lo && hi <= fits.1)))
            }
            (TypeExpr::Float { width: FloatWidth::F32, .. }, Wide::Bytes(r, at)) => Some(Wide::Floats(self.convert(&r, at?)?)),
            (TypeExpr::Float { width: FloatWidth::F32, .. }, f @ Wide::Floats(_)) => Some(f),
            _ => None,
        }
    }
}

impl Em<'_> {
    /// El cuerpo de 16 en 16, si es de los que entran. `end` es el final del bucle.
    pub(super) fn wide_bytes_of(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), end: &str, body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<WideBytes> {
        let turns = match b.idx_defs.get(end)? {
            IdxDef::Min(x, y) => [x, y].iter().filter_map(|v| v.parse::<u64>().ok()).find(|n| *n % LANES == 0 && (LANES..=MOST).contains(n))?,
            _ => return None,
        };
        if !crate::arch::is_aarch64_le()
            || op != ReduceOp::Add
            || !matches!(acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { .. } })
            || self.plan.cpu_schedule.is_some()
            || b.spec.is_some()
            || b.defer.is_some()
            || !b.gates.is_empty()
            || hoists.is_empty()
            || !hoists.iter().all(|(_, h)| matches!(h, Hoist::Iv | Hoist::Off { .. }))
        {
            return None;
        }
        let reg = self.module.region(body);
        let indexes: HashSet<&str> = hoists.iter().filter_map(|(_, h)| if let Hoist::Off { var, .. } = h { Some(var.as_str()) } else { None }).collect();
        let mut w = Walk { b, hoists, idx_var, vals: HashMap::new(), pre: vec![], body: vec![], loads: HashMap::new(), splats: HashMap::new(), n: 0, converted: false };
        for &id in &reg.nodes {
            if b.fixed.contains_key(&id) {
                return None;
            }
            let node = self.module.node(id);
            let [name] = node.bindings.as_slice() else { return None };
            let v = match &node.kind {
                NodeKind::PrimOp { .. } if indexes.contains(name.as_str()) => Wide::Index,
                NodeKind::PrimOp { name: op, args, sem: Some(OpSem::Float(sem)) } => {
                    let llvm = match op.as_str() {
                        "f32.mul" => "fmul",
                        "f32.add" => "fadd",
                        "f32.sub" => "fsub",
                        _ => return None,
                    };
                    let [x, y] = args.as_slice() else { return None };
                    let (x, y) = (w.floats(x)?, w.floats(y)?);
                    Wide::Floats(w.line(format!("{llvm} {}<{LANES} x float> {x}, {y}", fp_flags(*sem))))
                }
                NodeKind::PrimOp { name: op, args, .. } if op == "select" => w.select(args)?,
                NodeKind::PrimOp { name: op, args, sem: None | Some(OpSem::Int(IntSem::Wrap)) } => w.int_op(int_of(op)?, args)?,
                NodeKind::Cast { target_ty, value } => w.cast(target_ty, value)?,
                _ => return None,
            };
            w.vals.insert(name.as_str(), v);
        }
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, Expr::Var(out))] = items.as_slice() else { return None };
        let Wide::Floats(term) = w.vals.get(out.as_str())? else { return None };
        // Sin conversiones, LLVM ya lo hace bien.
        w.converted.then(|| WideBytes { pre: w.pre.clone(), body: w.body.clone(), term: term.clone(), turns })
    }

    /// Con todas las vueltas del tope, de 16 en 16 y sin bucle; con menos, el bucle de siempre,
    /// sin tocar.
    ///
    /// La suma va escrita como queda en LLVM el bucle vectorizado con dos acumuladores, el
    /// segundo desde el neutro: `t1 + (t0 + inicial)`, con el valor inicial en un carril y `-0.0`
    /// en los demás. El orden importa: de él sale qué producto se funde con la suma (`fmla`) y
    /// cuál se redondea antes. Con `(inicial + t0) + t1` el resultado ya no es el de antes bit a
    /// bit (medido en Q8_0 y en `llm_linear_q4b32z`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gen_wide_bytes(&mut self, b: &mut Body, w: &WideBytes, (op, acc_ty): (ReduceOp, &TypeExpr), (start, end, init): (&Expr, &Expr, &Expr), (e, init_r): (&str, &str), idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)], body: RegionId) -> LResult<V> {
        let TypeExpr::Float { sem, .. } = acc_ty else { unreachable!("solo sumas de f32") };
        let flags = fp_flags(*sem);
        let p = format!("wb{}", self.id());
        let vt = format!("<{LANES} x float>");
        self.decl("declare <16 x i8> @llvm.aarch64.neon.tbl1.v16i8(<16 x i8>, <16 x i8>)".into());
        self.decl("declare <4 x float> @llvm.aarch64.neon.vcvtfxs2fp.v4f32.v4i32(<4 x i32>, i32)".into());
        self.decl(format!("declare float @llvm.vector.reduce.fadd.v{LANES}f32(float, {vt})"));
        emit(b, format!("%{p}.full = icmp eq i64 {e}, {}", w.turns));
        emit(b, format!("br i1 %{p}.full, label %{p}.wide, label %{p}.rest"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        block(b, &format!("{p}.wide"));
        self.hoist_checks(b, "0", &w.turns.to_string(), hoists, body);
        b.pending.retain(|(_, _, r)| *r != body);
        let once = format!("%{p}.");
        for l in &w.pre {
            emit(b, l.replace(ONCE, &once));
        }
        let neutral = vec!["float -0.000000e+00"; LANES as usize].join(", ");
        emit(b, format!("%{p}.init = insertelement {vt} <{neutral}>, float {init_r}, i32 0"));
        // Los trozos, del último al primero, y después las sumas: en ese orden los deja LLVM.
        let parts = w.turns / LANES;
        let named = |s: &str, part: u64| s.replace(&format!("{HERE}i"), &(part * LANES).to_string()).replace(HERE, &format!("%{p}.t{part}.")).replace(ONCE, &once);
        for part in (0..parts).rev() {
            for l in &w.body {
                emit(b, named(l, part));
            }
        }
        let mut sum = format!("%{p}.init");
        for part in 0..parts {
            // El trozo delante y lo acumulado detrás.
            emit(b, format!("%{p}.sum{part} = fadd {flags}{vt} {}, {sum}", named(&w.term, part)));
            sum = format!("%{p}.sum{part}");
        }
        emit(b, format!("%{p}.red = call {flags}float @llvm.vector.reduce.fadd.v{LANES}f32(float -0.000000e+00, {vt} {sum})"));
        let wide = b.cur.clone();
        emit(b, format!("br label %{p}.join"));
        (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        block(b, &format!("{p}.rest"));
        b.plain_folds.insert(body);
        let rest = self.gen_fold(b, op, acc_ty, start, end, init, idx_var, body);
        b.plain_folds.remove(&body);
        let V::S(rest, _) = rest? else { return Err(self.err("`fold` yields a scalar")) };
        let from = b.cur.clone();
        emit(b, format!("br label %{p}.join"));
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        block(b, &format!("{p}.join"));
        emit(b, format!("%{p}.all = phi float [ %{p}.red, %{wide} ], [ {rest}, %{from} ]"));
        self.chosen.push(Strategy::WideBytes);
        Ok(V::S(format!("%{p}.all"), acc_ty.clone()))
    }
}
