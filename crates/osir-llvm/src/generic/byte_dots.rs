//! Producto escalar de enteros que caben en un byte: `fold<+, i32<wrap>> { a · b }` donde `a` y
//! `b` se leen seguidos de memoria como `u8` o `i8` y como mucho se desplazan, se enmascaran o
//! se les suma una constante.
//!
//! LLVM extiende cada valor a 32 bits antes de multiplicar. Aquí se opera en bytes y se usa la
//! instrucción que multiplica y suma varios a la vez: `vpmaddubsw` o `vpmaddwd` en x86-64,
//! `sdot`, `udot` o `usdot` en ARM64, `i32x4.dot_i16x8_s` en WebAssembly. El resultado es exacto: los
//! intervalos de `a` y `b` se siguen por el cuerpo y `vpmaddubsw` solo se usa si la suma de dos
//! productos cabe en 16 bits. En WebAssembly, `osirc build-lib --wasm-relaxed-simd` cambia además
//! [`WASM_DOT_I7`] por `i32x4.relaxed_dot_i8x16_i7x16_add_s`: aquí se demuestra que un operando está
//! en `[0, 127]`, el único intervalo en que da lo mismo en todos los navegadores.
//!
//! Lo que no llena un registro va en otro que acaba justo en el límite, con las posiciones ya
//! sumadas a cero. Si hay menos de uno, se junta con dos trozos de 16, 8 o 4 bytes: los primeros y
//! los últimos. Solo quedan sueltos de 1 a 3.
use super::*;

/// Operación sobre bytes, sin signo o con la constante ya reducida a 8 bits.
#[derive(Clone, PartialEq)]
pub(super) enum Step {
    /// Desplaza a la derecha un valor sin signo: literal, o el parámetro de fuera del bucle.
    ShrLit(u64),
    ShrVar(String),
    And(u64),
    Add(i64),
}

#[derive(Clone)]
pub(super) struct Lane {
    pub(super) slice: Rc<SliceV>,
    /// Desplazamiento del índice respecto a la variable del bucle.
    pub(super) base: String,
    pub(super) signed: bool,
    pub(super) steps: Vec<Step>,
    range: (i64, i64),
}

/// Producto que da un registro de sumas parciales en vez de su suma.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum LaneSums {
    #[default]
    No,
    Wanted,
    /// Con cuántos carriles.
    Given(u64),
}

pub(super) struct ByteDot {
    a: Lane,
    b: Lane,
}

#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)] // cada arquitectura usa las suyas
enum How {
    /// `vpmaddubsw` y `vpmaddwd` con unos; `true` si el operando sin signo es el segundo.
    Bytes(bool),
    /// Extender a 16 bits y `vpmaddwd`.
    Words,
    Sdot,
    Udot,
    /// `true` si el operando sin signo es el segundo.
    Usdot(bool),
    /// WebAssembly: cómo se extiende cada operando a 16 bits.
    Wasm(Ext, Ext),
}

/// Lo que se sabe de un byte en WebAssembly.
#[derive(Clone, Copy, PartialEq)]
enum Ext {
    /// En `[0, 127]`: vale extenderlo con signo o sin él.
    Seven,
    Signed,
    Unsigned,
}

impl Ext {
    fn of(r: (i64, i64)) -> Self {
        if within(r, I7) {
            Ext::Seven
        } else if within(r, I8) {
            Ext::Signed
        } else {
            Ext::Unsigned
        }
    }
    fn letter(self) -> char {
        match self {
            Ext::Seven => '7',
            Ext::Signed => 's',
            Ext::Unsigned => 'u',
        }
    }
}

/// `acc + Σ a · b` por grupos de cuatro bytes, con `a` en `i8` y `b` en `[0, 127]`. Su cuerpo es SIMD de
/// 128 bits normal y se puede cambiar por la instrucción relajada, que toma los operandos en este orden.
pub const WASM_DOT_I7: &str = "osir.wasm.dot.s7";

const I8: (i64, i64) = (-128, 127);
const U8: (i64, i64) = (0, 255);
const I7: (i64, i64) = (0, 127);

fn within(x: (i64, i64), y: (i64, i64)) -> bool {
    y.0 <= x.0 && x.1 <= y.1
}

/// Si este equipo tiene la instrucción para cualquier pareja de bytes.
pub(super) fn multiplies_bytes() -> bool {
    how(U8, I8).is_some()
}

fn how(a: (i64, i64), b: (i64, i64)) -> Option<How> {
    if crate::arch::is_wasm32() {
        return Some(How::Wasm(Ext::of(a), Ext::of(b)));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return None;
        }
        let pairs = |u: (i64, i64), s: (i64, i64)| within(u, U8) && within(s, I8) && 2 * u.1 * s.0.abs().max(s.1.abs()) <= i64::from(i16::MAX);
        Some(if pairs(a, b) {
            How::Bytes(false)
        } else if pairs(b, a) {
            How::Bytes(true)
        } else {
            How::Words
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return None;
        }
        let mixed = std::arch::is_aarch64_feature_detected!("i8mm");
        if within(a, I8) && within(b, I8) {
            Some(How::Sdot)
        } else if within(a, U8) && within(b, U8) {
            Some(How::Udot)
        } else {
            mixed.then_some(How::Usdot(within(b, U8)))
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (a, b);
        None
    }
}

/// Un registro de 256 bits en dos de 128, que se devuelven igual con AVX y sin él.
const HALVES: &str = "{ <4 x i32>, <4 x i32> }";

/// Posiciones `from, from + 1, …` para `shufflevector`.
fn positions(from: u32, len: u32) -> String {
    let p: Vec<_> = (from..from + len).map(|i| format!("i32 {i}")).collect();
    format!("<{}>", p.join(", "))
}

impl Em<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn byte_dot_of(&self, b: &Body, op: ReduceOp, acc_ty: &TypeExpr, turns: Option<u64>, body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<ByteDot> {
        if op != ReduceOp::Add || !matches!(acc_ty, TypeExpr::Int { width: IntWidth::W32, sem: IntSem::Wrap, .. }) || turns.is_some_and(|n| n < 16) || b.spec.is_some() || b.defer.is_some() {
            return None;
        }
        let reg = self.module.region(body);
        let mut defs: HashMap<&str, &NodeKind> = HashMap::new();
        for &n in &reg.nodes {
            let n = self.module.node(n);
            // Nada más puede parar ni leer: solo cuentas.
            let pure = match &n.kind {
                NodeKind::Const { .. } => true,
                NodeKind::PrimOp { sem, .. } => matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))),
                NodeKind::Cast { target_ty, .. } => matches!(target_ty, TypeExpr::Int { sem: IntSem::Wrap, .. }),
                _ => false,
            };
            if !pure {
                return None;
            }
            defs.insert(n.bindings.first()?, &n.kind);
        }
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, Expr::Var(p))] = items.as_slice() else { return None };
        let NodeKind::PrimOp { name, args, .. } = defs.get(p.as_str())? else { return None };
        let [x, y] = args.as_slice() else { return None };
        if !matches!(name.as_str(), "i32.mul" | "u32.mul") {
            return None;
        }
        let a = self.byte_lane(b, x, &defs, idx_var, hoists, 0)?;
        let c = self.byte_lane(b, y, &defs, idx_var, hoists, 0)?;
        // Todo lo que se lee está en las dos cadenas.
        let mut reads = Vec::new();
        for &n in &reg.nodes {
            for_each_expr_in_kind(&self.module.node(n).kind, &mut |e| index_pairs(e, &mut reads));
        }
        if reads.iter().any(|(s, _)| *s != a.slice.name && *s != c.slice.name) || reads.len() > 2 {
            return None;
        }
        how(a.range, c.range)?;
        Some(ByteDot { a, b: c })
    }

    pub(super) fn byte_lane(&self, b: &Body, e: &Expr, defs: &HashMap<&str, &NodeKind>, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)], depth: u32) -> Option<Lane> {
        if depth > 12 {
            return None;
        }
        let lane = |e: &Expr| self.byte_lane(b, e, defs, idx_var, hoists, depth + 1);
        let fits = |l: Lane| (within(l.range, I8) || within(l.range, U8)).then_some(l);
        match e {
            Expr::Index(s, x) => {
                let (Expr::Var(s), Expr::Var(x)) = (&**s, &**x) else { return None };
                let V::Slice(sv) = b.vals.get(s)? else { return None };
                let TypeExpr::Int { signed, width: IntWidth::W8, .. } = sv.elem else { return None };
                if !matches!(sv.mem, Mem::Scalar(_)) || sv.atomic.is_some() {
                    return None;
                }
                let base = byte_floats::hoisted_base(hoists, sv, x, idx_var)?;
                Some(Lane { slice: sv.clone(), base, signed, steps: Vec::new(), range: if signed { I8 } else { U8 } })
            }
            Expr::Var(v) => match defs.get(v.as_str())? {
                NodeKind::Cast { target_ty: TypeExpr::Int { signed, width, .. }, value } => {
                    let l = lane(value)?;
                    let bits = match width {
                        IntWidth::W8 => 8,
                        IntWidth::W16 => 16,
                        _ => 32,
                    };
                    // Solo si el valor cabe: así el resto de cuentas sigue siendo el mismo.
                    let holds = if *signed { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) } else { (0, (1i64 << bits) - 1) };
                    within(l.range, holds).then_some(l)
                }
                NodeKind::PrimOp { name, args, .. } => {
                    let (ty, op) = name.split_once('.')?;
                    let TypeExpr::Int { signed, width, .. } = prefix_scalar(ty)? else { return None };
                    let bits: u32 = match width {
                        IntWidth::W8 => 8,
                        IntWidth::W16 => 16,
                        IntWidth::W32 => 32,
                        _ => return None,
                    };
                    let [x, y] = args.as_slice() else { return None };
                    let lit = |e: &Expr| match e {
                        Expr::Lit(Literal::UInt(k), _) => i64::try_from(*k).ok(),
                        _ => None,
                    };
                    match (op, lit(x), lit(y)) {
                        ("and", _, Some(m)) | ("and", Some(m), _) if m >= 0 => {
                            let mut l = lane(if lit(y).is_some() { x } else { y })?;
                            if l.range.0 < 0 {
                                return None;
                            }
                            l.steps.push(Step::And(m as u64 & 255));
                            l.range = (0, l.range.1.min(m));
                            Some(l)
                        }
                        ("shr", None, k) => {
                            let mut l = lane(x)?;
                            if l.range.0 < 0 {
                                return None;
                            }
                            if let Some(k) = k {
                                let k = (k & i64::from(bits - 1)) as u64;
                                l.range.1 >>= k.min(8);
                                l.steps.push(Step::ShrLit(k));
                            } else if let Expr::Var(k) = y
                                && !defs.contains_key(k.as_str())
                                && let Some(V::S(r, TypeExpr::Int { .. })) = b.vals.get(k)
                                && bits == 32
                            {
                                l.steps.push(Step::ShrVar(r.clone()));
                            } else {
                                return None;
                            }
                            Some(l)
                        }
                        ("add" | "sub", _, Some(c)) | ("add", Some(c), _) if c.abs() < 512 => {
                            let mut l = lane(if lit(y).is_some() { x } else { y })?;
                            let c = if op == "sub" { -c } else { c };
                            l.range = (l.range.0 + c, l.range.1 + c);
                            // Sin signo no puede bajar de cero, y con 8 bits puede dar la vuelta.
                            if !signed && l.range.0 < 0 || bits == 8 && !within(l.range, if signed { I8 } else { U8 }) {
                                return None;
                            }
                            l.steps.push(Step::Add(c));
                            fits(l)
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// `init + Σ a · b` para `iv` en `[s, e)`.
    pub(super) fn gen_byte_dot(&mut self, b: &mut Body, d: &ByteDot, (s, e, init): (&str, &str, &str), hoists: &[(Rc<SliceV>, Hoist)], body: RegionId) -> LResult<String> {
        let how = how(d.a.range, d.b.range).ok_or_else(|| self.err("byte product"))?;
        let (step, _, lanes) = how.shape();
        // Sin cola: todas las vueltas llenan registros.
        let whole = b.lane_sums == LaneSums::Wanted && (s, init) == ("0", "0") && e.parse::<u64>().is_ok_and(|n| n > 0 && n % step == 0);
        let kernel = self.byte_dot_kernel(d, how, whole);
        let rt = if whole { format!("<{lanes} x i32>") } else { "i32".into() };
        let k = self.id();
        let v = |s: &str| format!("%bd{k}.{s}");
        emit(b, format!("{} = icmp ult i64 {s}, {e}", v("some")));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {}, label %bd{k}.in, label %bd{k}.done", v("some")));
        block(b, &format!("bd{k}.in"));
        self.hoist_checks(b, s, e, hoists, body);
        b.pending.retain(|(_, _, r)| *r != body);
        emit(b, format!("{} = sub nuw i64 {e}, {s}", v("n")));
        let mut args = Vec::new();
        for (l, n) in [(&d.a, "a"), (&d.b, "b")] {
            let Mem::Scalar(p) = &l.slice.mem else { return Err(self.err("byte product")) };
            emit(b, format!("{} = add i64 {}, {s}", v(&format!("{n}.i")), l.base));
            emit(b, format!("{} = getelementptr inbounds i8, ptr {p}, i64 {}", v(&format!("{n}.p")), v(&format!("{n}.i"))));
            args.push(format!("ptr {}", v(&format!("{n}.p"))));
        }
        args.push(format!("i64 {}", v("n")));
        args.extend(d.shifts().map(|r| format!("i32 {r}")));
        if whole && lanes == 8 {
            // Por mitades: sin `-march=native` quien llama no usa registros de 256 bits.
            emit(b, format!("{} = call {HALVES} @{kernel}({})", v("two"), args.join(", ")));
            for j in 0..2 {
                emit(b, format!("{} = extractvalue {HALVES} {}, {j}", v(&format!("h{j}")), v("two")));
            }
            emit(b, format!("{} = shufflevector <4 x i32> {}, <4 x i32> {}, <8 x i32> {}", v("sum"), v("h0"), v("h1"), positions(0, 8)));
        } else {
            emit(b, format!("{} = call {rt} @{kernel}({})", v("sum"), args.join(", ")));
        }
        if whole {
            b.lane_sums = LaneSums::Given(lanes);
            emit(b, format!("br label %bd{k}.done"));
            block(b, &format!("bd{k}.done"));
            emit(b, format!("{} = phi {rt} [ zeroinitializer, %{pre} ], [ {}, %bd{k}.in ]", v("r"), v("sum")));
            self.chosen.push(Strategy::ByteDot);
            return Ok(v("r"));
        }
        emit(b, format!("{} = add i32 {init}, {}", v("acc"), v("sum")));
        let end = b.cur.clone();
        emit(b, format!("br label %bd{k}.done"));
        block(b, &format!("bd{k}.done"));
        emit(b, format!("{} = phi i32 [ {init}, %{pre} ], [ {}, %{end} ]", v("r"), v("acc")));
        self.chosen.push(Strategy::ByteDot);
        Ok(v("r"))
    }

    fn byte_dot_kernel(&mut self, d: &ByteDot, how: How, whole: bool) -> String {
        // La instrucción y el signo de lo que se suma, también: con los mismos bits puede cambiar el rango.
        let mut name = match how {
            How::Bytes(second) => format!("osir.bytes.b{}", u8::from(second)),
            How::Words => "osir.bytes.w".to_string(),
            How::Sdot => "osir.bytes.s".to_string(),
            How::Udot => "osir.bytes.u".to_string(),
            How::Usdot(second) => format!("osir.bytes.us{}", u8::from(second)),
            How::Wasm(x, y) => format!("osir.bytes.wasm{}{}", x.letter(), y.letter()),
        };
        for l in [&d.a, &d.b] {
            name += if l.signed { ".i8" } else { ".u8" };
            for s in &l.steps {
                match s {
                    Step::ShrLit(k) => name += &format!(".s{k}"),
                    Step::ShrVar(_) => name += ".s",
                    Step::And(m) => name += &format!(".m{m}"),
                    Step::Add(c) => name += &format!(".a{c}"),
                }
            }
        }
        if whole {
            name += ".lanes";
        }
        let (step, regs, lanes) = how.shape();
        let (bt, vt) = (format!("<{step} x i8>"), format!("<{lanes} x i32>"));
        let shifts = d.shifts().count();
        let mut s = String::new();
        let mut w = |l: String| {
            s.push_str(&l);
            s.push('\n');
        };
        let needs = match how {
            How::Bytes(_) | How::Words => " \"target-features\"=\"+avx2\"",
            How::Usdot(_) => " \"target-features\"=\"+dotprod,+i8mm\"",
            How::Wasm(..) => "",
            _ => " \"target-features\"=\"+dotprod\"",
        };
        let params: String = (0..shifts).map(|i| format!(", i32 %sh{i}")).collect();
        let halves = whole && lanes == 8;
        let rt = if halves { HALVES } else if whole { &vt } else { "i32" };
        w(format!("define internal {rt} @{name}(ptr readonly %a, ptr readonly %b, i64 %n{params}) nounwind inlinehint{needs} {{"));
        // En WebAssembly, menos de un registro va por el bucle sencillo, que LLVM vectoriza de ocho en ocho: con la cola
        // enmascarada una fila de 8 bytes tardaba 1,5 veces más.
        let short = matches!(how, How::Wasm(..)) && !whole;
        w(if short { "begin:" } else { "entry:" }.into());
        for i in 0..shifts {
            // En bytes no se puede desplazar 8 o más: entonces no queda nada.
            w(format!("  %sh{i}.k = and i32 %sh{i}, 31"));
            w(format!("  %sh{i}.b = trunc i32 %sh{i}.k to i8"));
            w(format!("  %sh{i}.ok = icmp ult i32 %sh{i}.k, 8"));
            w(format!("  %sh{i}.c = select i1 %sh{i}.ok, i8 %sh{i}.b, i8 0"));
            w(format!("  %sh{i}.m = sext i1 %sh{i}.ok to i8"));
            for (x, t) in [("c", "v"), ("m", "w")] {
                w(format!("  %sh{i}.{t}1 = insertelement {bt} poison, i8 %sh{i}.{x}, i64 0"));
                w(format!("  %sh{i}.{t} = shufflevector {bt} %sh{i}.{t}1, {bt} poison, <{step} x i32> zeroinitializer"));
            }
        }
        if short {
            w(format!("  %few.yes = icmp ult i64 %n, {step}\n  br i1 %few.yes, label %few, label %entry\nentry:"));
        }
        // Los bytes de `l` que ya están en `{x}.0`, operados: vectores o uno solo.
        let steps = |w: &mut dyn FnMut(String), l: &Lane, x: &str, first: usize, vector: bool| -> String {
            let t = if vector { bt.as_str() } else { "i8" };
            let all = |k: u64| if vector { format!("splat (i8 {})", k as u8 as i8) } else { format!("{}", k as u8 as i8) };
            let mut r = format!("{x}.0");
            let mut var = first;
            for (j, step) in l.steps.iter().enumerate() {
                let n = format!("{x}.{}", j + 1);
                match step {
                    Step::ShrLit(k) if *k >= 8 => w(format!("  {n} = and {t} {r}, {}", all(0))),
                    Step::ShrLit(k) => w(format!("  {n} = lshr {t} {r}, {}", all(*k))),
                    Step::ShrVar(_) => {
                        let (c, m) = if vector { ("v", "w") } else { ("c", "m") };
                        w(format!("  {n}.s = lshr {t} {r}, %sh{var}.{c}"));
                        w(format!("  {n} = and {t} {n}.s, %sh{var}.{m}"));
                        var += 1;
                    }
                    Step::And(m) => w(format!("  {n} = and {t} {r}, {}", all(*m))),
                    Step::Add(c) => w(format!("  {n} = add {t} {r}, {}", all(*c as u64))),
                }
                r = n;
            }
            r
        };
        let read = |w: &mut dyn FnMut(String), t: &str, p: &str, i: &str, x: &str| {
            w(format!("  {x}.p = getelementptr inbounds i8, ptr {p}, i64 {i}"));
            w(format!("  {x}.0 = load {t}, ptr {x}.p, align 1"));
        };
        let lane = |w: &mut dyn FnMut(String), l: &Lane, p: &str, i: &str, x: &str, first: usize, vector: bool| -> String {
            read(w, if vector { bt.as_str() } else { "i8" }, p, i, x);
            steps(w, l, x, first, vector)
        };
        let second = d.a.steps.iter().filter(|s| matches!(s, Step::ShrVar(_))).count();
        let ext = |l: &Lane| if l.range.0 < 0 { "sext" } else { "zext" };
        let multiply = |w: &mut dyn FnMut(String), (x, y): (String, String), tag: &str, acc: &str| {
            let r = format!("%s{tag}");
            match how {
                How::Bytes(swap) => {
                    let (u, i) = if swap { (&y, &x) } else { (&x, &y) };
                    w(format!("  {r}.h = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> {u}, <32 x i8> {i})"));
                    w(format!("  {r}.w = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> {r}.h, <16 x i16> splat (i16 1))"));
                    w(format!("  {r} = add <8 x i32> {acc}, {r}.w"));
                }
                How::Words => {
                    for h in 0..2 {
                        let mask: Vec<String> = (0..16).map(|j| format!("i32 {}", 16 * h + j)).collect();
                        for (v, l, n) in [(&x, &d.a, "x"), (&y, &d.b, "y")] {
                            w(format!("  {r}.{n}{h}.b = shufflevector <32 x i8> {v}, <32 x i8> poison, <16 x i32> <{}>", mask.join(", ")));
                            w(format!("  {r}.{n}{h} = {} <16 x i8> {r}.{n}{h}.b to <16 x i16>", ext(l)));
                        }
                        w(format!("  {r}.w{h} = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> {r}.x{h}, <16 x i16> {r}.y{h})"));
                    }
                    w(format!("  {r}.t = add <8 x i32> {r}.w0, {r}.w1"));
                    w(format!("  {r} = add <8 x i32> {acc}, {r}.t"));
                }
                How::Wasm(..) => {
                    let (f, x, y) = wasm_dot(d.a.range, d.b.range, &x, &y);
                    w(format!("  {r} = call <4 x i32> @{f}(<4 x i32> {acc}, <16 x i8> {x}, <16 x i8> {y})"));
                }
                _ => {
                    let (f, x, y) = match how {
                        How::Sdot => ("sdot", &x, &y),
                        How::Udot => ("udot", &x, &y),
                        How::Usdot(true) => ("usdot", &y, &x),
                        _ => ("usdot", &x, &y),
                    };
                    w(format!("  {r} = call <4 x i32> @llvm.aarch64.neon.{f}.v4i32.v16i8(<4 x i32> {acc}, <16 x i8> {x}, <16 x i8> {y})"));
                }
            }
        };
        let product = |w: &mut dyn FnMut(String), at: &str, tag: &str, acc: &str| {
            let x = lane(w, &d.a, "%a", at, &format!("%x{tag}"), 0, true);
            let y = lane(w, &d.b, "%b", at, &format!("%y{tag}"), second, true);
            multiply(w, (x, y), tag, acc);
        };
        let long = step * regs;
        w(format!("  %n.long = and i64 %n, -{long}"));
        w(format!("  %n.all = and i64 %n, -{step}"));
        w("  %long.no = icmp eq i64 %n.long, 0".into());
        w("  br i1 %long.no, label %mid.in, label %long".into());
        w("long:".into());
        w("  %i = phi i64 [ 0, %entry ], [ %i.n, %long ]".into());
        for r in 0..regs {
            w(format!("  %l{r} = phi {vt} [ zeroinitializer, %entry ], [ %sl{r}, %long ]"));
        }
        for r in 0..regs {
            w(format!("  %i{r} = add nuw i64 %i, {}", r * step));
            product(&mut w, &format!("%i{r}"), &format!("l{r}"), &format!("%l{r}"));
        }
        w(format!("  %i.n = add nuw i64 %i, {long}"));
        w("  %i.f = icmp eq i64 %i.n, %n.long".into());
        w(format!("  br i1 %i.f, label %join, label %long{}", align_loop(&mut self.decls)));
        w("join:".into());
        let mut sum = "%sl0".to_string();
        for r in 1..regs {
            w(format!("  %j{r} = add {vt} {sum}, %sl{r}"));
            sum = format!("%j{r}");
        }
        w("  br label %mid.in".into());
        w("mid.in:".into());
        w(format!("  %v0 = phi {vt} [ zeroinitializer, %entry ], [ {sum}, %join ]"));
        w("  %mid.no = icmp eq i64 %n.long, %n.all".into());
        w("  br i1 %mid.no, label %tail.in, label %mid".into());
        w("mid:".into());
        w("  %m = phi i64 [ %n.long, %mid.in ], [ %m.n, %mid ]".into());
        w(format!("  %v = phi {vt} [ %v0, %mid.in ], [ %sm, %mid ]"));
        product(&mut w, "%m", "m", "%v");
        w(format!("  %m.n = add nuw i64 %m, {step}"));
        w("  %m.f = icmp eq i64 %m.n, %n.all".into());
        w(format!("  br i1 %m.f, label %tail.in, label %mid{}", align_loop(&mut self.decls)));
        w("tail.in:".into());
        w(format!("  %u = phi {vt} [ %v0, %mid.in ], [ %sm, %mid ]"));
        if whole {
            if halves {
                for j in 0..2 {
                    w(format!("  %u{j} = shufflevector {vt} %u, {vt} poison, <4 x i32> {}", positions(4 * j, 4)));
                }
                w(format!("  %u.h = insertvalue {HALVES} poison, <4 x i32> %u0, 0"));
                w(format!("  %u.r = insertvalue {HALVES} %u.h, <4 x i32> %u1, 1\n  ret {HALVES} %u.r\n}}"));
            } else {
                w(format!("  ret {vt} %u\n}}"));
            }
            self.byte_dot_decls(d, how);
            self.decl(s);
            return name;
        }
        w("  %tail.no = icmp eq i64 %n.all, %n".into());
        w("  br i1 %tail.no, label %sum, label %rest".into());
        w("rest:".into());
        w(format!("  %over.no = icmp ult i64 %n, {step}"));
        // De dónde sale el último registro: de una vez, o en dos trozos de `h` bytes.
        let pieces: Vec<u64> = [16, 8, 4].into_iter().filter(|h| *h < step && !short).collect();
        w(pieces.first().map_or("  br label %over".into(), |h| format!("  br i1 %over.no, label %h{h}, label %over")));
        w("over:".into());
        w(format!("  %over.l = sub nuw i64 %n, {step}"));
        w("  %over.r = sub nuw i64 %n, %n.all".into());
        w(format!("  %over.p = getelementptr inbounds i8, ptr @osir.bytes.keep, i64 %over.r\n  %over.k = load {bt}, ptr %over.p, align 1"));
        read(&mut w, &bt, "%a", "%over.l", "%over.x");
        read(&mut w, &bt, "%b", "%over.l", "%over.y");
        w("  br label %last".into());
        let mut from = vec!["over".to_string()];
        for (at, &h) in pieces.iter().enumerate() {
            let next = pieces.get(at + 1).map_or("few".into(), |h| format!("h{h}"));
            let ht = format!("<{h} x i8>");
            w(format!("h{h}:\n  %h{h}.no = icmp ult i64 %n, {h}\n  br i1 %h{h}.no, label %{next}, label %h{h}.in\nh{h}.in:"));
            w(format!("  %h{h}.r = sub nuw i64 %n, {h}\n  %h{h}.o = add nuw i64 %h{h}.r, {}", step - h));
            w(format!("  %h{h}.p = getelementptr inbounds i8, ptr @osir.bytes.keep, i64 %h{h}.o\n  %h{h}.m = load {ht}, ptr %h{h}.p, align 1"));
            // Las posiciones 0..2h son los dos trozos; las demás, el primer byte de un cero.
            let both = |w: &mut dyn FnMut(String), r: &str, low: &str, high: &str| {
                let two: Vec<String> = (0..2 * h).map(|i| format!("i32 {i}")).collect();
                let all: Vec<String> = (0..step).map(|i| format!("i32 {}", i.min(2 * h))).collect();
                w(format!("  {r}.two = shufflevector {ht} {low}, {ht} {high}, <{} x i32> <{}>", 2 * h, two.join(", ")));
                w(format!("  {r} = shufflevector <{0} x i8> {r}.two, <{0} x i8> zeroinitializer, <{step} x i32> <{1}>", 2 * h, all.join(", ")));
            };
            for (p, l) in [("%a", "x"), ("%b", "y")] {
                read(&mut w, &ht, p, "0", &format!("%h{h}.{l}.low"));
                read(&mut w, &ht, p, &format!("%h{h}.r"), &format!("%h{h}.{l}.high"));
                both(&mut w, &format!("%h{h}.{l}.0"), &format!("%h{h}.{l}.low.0"), &format!("%h{h}.{l}.high.0"));
            }
            both(&mut w, &format!("%h{h}.k"), "splat (i8 -1)", &format!("%h{h}.m"));
            w("  br label %last".into());
            from.push(format!("h{h}"));
        }
        w("last:".into());
        for (r, l) in [("%x.0", "x.0"), ("%y.0", "y.0"), ("%keep", "k")] {
            let edges: Vec<String> = from.iter().map(|f| format!("[ %{f}.{l}, %{} ]", if f == "over" { f.clone() } else { format!("{f}.in") })).collect();
            w(format!("  {r} = phi {bt} {}", edges.join(", ")));
        }
        let x = steps(&mut w, &d.a, "%x", 0, true);
        let y = steps(&mut w, &d.b, "%y", second, true);
        w(format!("  %x.k = and {bt} {x}, %keep"));
        multiply(&mut w, ("%x.k".into(), y), "e", "%u");
        w("  br label %sum".into());
        w("sum:".into());
        w(format!("  %w = phi {vt} [ %u, %tail.in ], [ %se, %last ]"));
        w(format!("  %w.s = call i32 @llvm.vector.reduce.add.v{lanes}i32({vt} %w)"));
        w("  ret i32 %w.s".into());
        w("few:".into());
        w("  br label %tail".into());
        w("tail:".into());
        w("  %t = phi i64 [ 0, %few ], [ %t.n, %tail ]".into());
        w("  %t.a = phi i32 [ 0, %few ], [ %t.s, %tail ]".into());
        let x = lane(&mut w, &d.a, "%a", "%t", "%tx", 0, false);
        let y = lane(&mut w, &d.b, "%b", "%t", "%ty", second, false);
        w(format!("  %tx.w = {} i8 {x} to i32", ext(&d.a)));
        w(format!("  %ty.w = {} i8 {y} to i32", ext(&d.b)));
        w("  %t.p = mul i32 %tx.w, %ty.w".into());
        w("  %t.s = add i32 %t.a, %t.p".into());
        w("  %t.n = add nuw i64 %t, 1".into());
        w("  %t.f = icmp eq i64 %t.n, %n".into());
        // Tres como mucho: que LLVM no lo vectorice otra vez.
        w(format!("  br i1 %t.f, label %done, label %tail{}", if short { "" } else { ", !llvm.loop !406" }));
        w("done:".into());
        w("  ret i32 %t.s".into());
        w("}".into());
        self.decl(format!("declare i32 @llvm.vector.reduce.add.v{lanes}i32({vt})"));
        self.decl(r#"!406 = distinct !{!406, !{!"llvm.loop.vectorize.enable", i1 false}, !{!"llvm.loop.unroll.disable"}}"#.into());
        let keep: Vec<String> = (0..2 * step).map(|i| format!("i8 {}", if i < step { 0 } else { -1 })).collect();
        self.decl(format!("@osir.bytes.keep = private unnamed_addr constant [{} x i8] [{}], align 64", 2 * step, keep.join(", ")));
        self.byte_dot_decls(d, how);
        self.decl(s);
        name
    }

    fn byte_dot_decls(&mut self, d: &ByteDot, how: How) {
        match how {
            How::Wasm(..) => {
                let (name, a, b) = wasm_dot(d.a.range, d.b.range, d.a.range, d.b.range);
                self.decl("declare <4 x i32> @llvm.wasm.dot(<8 x i16>, <8 x i16>)".into());
                self.decl(wasm_dot_body(name, Ext::of(a), Ext::of(b)));
            }
            How::Bytes(_) => {
                self.decl("declare <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8>, <32 x i8>)".into());
                self.decl("declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)".into());
            }
            How::Words => self.decl("declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)".into()),
            _ => {
                let f = match how {
                    How::Sdot => "sdot",
                    How::Udot => "udot",
                    _ => "usdot",
                };
                self.decl(format!("declare <4 x i32> @llvm.aarch64.neon.{f}.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)"));
            }
        }
    }

    /// Las sumas de `lanes` registros de `lanes` carriles, en uno: en árbol, con tres operaciones
    /// por cada dos registros en vez de una suma horizontal por registro.
    /// `add`: la suma, con sus marcas; `lt`: el tipo de cada carril.
    pub(super) fn sum_lanes(&mut self, b: &mut Body, mut regs: Vec<String>, lanes: u64, (add, lt): (&str, &str)) -> String {
        let vt = format!("<{lanes} x {lt}>");
        // Los dos barajados que se suman en cada nivel.
        let levels: &[[&[u32]; 2]] = if lanes == 8 {
            &[
                [&[0, 8, 1, 9, 4, 12, 5, 13], &[2, 10, 3, 11, 6, 14, 7, 15]],
                [&[0, 1, 8, 9, 4, 5, 12, 13], &[2, 3, 10, 11, 6, 7, 14, 15]],
                [&[0, 1, 2, 3, 12, 13, 14, 15], &[4, 5, 6, 7, 8, 9, 10, 11]],
            ]
        } else {
            &[[&[0, 2, 4, 6], &[1, 3, 5, 7]], [&[0, 2, 4, 6], &[1, 3, 5, 7]]]
        };
        for level in levels {
            regs = regs
                .chunks(2)
                .map(|p| {
                    let half = level.map(|mask| {
                        let (h, mask) = (self.tmp("sl"), mask.iter().map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", "));
                        emit(b, format!("{h} = shufflevector {vt} {}, {vt} {}, <{lanes} x i32> <{mask}>", p[0], p[1]));
                        h
                    });
                    let r = self.tmp("sl");
                    emit(b, format!("{r} = {add} {vt} {}, {}", half[0], half[1]));
                    r
                })
                .collect();
        }
        regs.swap_remove(0)
    }
}

/// La función que suma un registro de productos en WebAssembly y sus operandos en orden: con uno en `[0, 127]` y otro
/// en `i8`, [`WASM_DOT_I7`].
fn wasm_dot<T>(a: (i64, i64), b: (i64, i64), x: T, y: T) -> (&'static str, T, T) {
    match (Ext::of(a), Ext::of(b)) {
        (Ext::Signed | Ext::Seven, Ext::Seven) => (WASM_DOT_I7, x, y),
        (Ext::Seven, Ext::Signed) => (WASM_DOT_I7, y, x),
        (Ext::Signed, Ext::Signed) => ("osir.wasm.dot.ss", x, y),
        (Ext::Unsigned, Ext::Unsigned) => ("osir.wasm.dot.uu", x, y),
        (_, Ext::Unsigned) => ("osir.wasm.dot.su", x, y),
        (Ext::Unsigned, _) => ("osir.wasm.dot.su", y, x),
    }
}

/// Cada operando se extiende a 16 bits por mitades y `i32x4.dot_i16x8_s` suma los productos de dos en dos: el mayor,
/// 2 · 255 · 255, cabe de sobra en 32.
fn wasm_dot_body(name: &str, a: Ext, b: Ext) -> String {
    let mut s = format!("define internal <4 x i32> @{name}(<4 x i32> %acc, <16 x i8> %a, <16 x i8> %b) alwaysinline nounwind {{\n");
    for (v, e) in [("a", a), ("b", b)] {
        // LLVM sabe que un valor enmascarado no es negativo y cambiaría su extensión con signo por una sin signo: con las dos
        // mezcladas V8 tarda el doble. `asm` no genera código, solo se lo oculta. En `su` el segundo es siempre sin signo.
        let from = if e == Ext::Unsigned {
            format!("%{v}")
        } else {
            let _ = writeln!(s, "  %{v}.k = call <16 x i8> asm \"\", \"=r,0\"(<16 x i8> %{v})");
            format!("%{v}.k")
        };
        for (h, at) in [("l", 0), ("h", 8)] {
            let _ = writeln!(s, "  %{v}.{h}b = shufflevector <16 x i8> {from}, <16 x i8> poison, <8 x i32> {}", positions(at, 8));
            let _ = writeln!(s, "  %{v}.{h} = {} <8 x i8> %{v}.{h}b to <8 x i16>", if e == Ext::Unsigned { "zext" } else { "sext" });
        }
    }
    s + "  %l = call <4 x i32> @llvm.wasm.dot(<8 x i16> %a.l, <8 x i16> %b.l)\n  %h = call <4 x i32> @llvm.wasm.dot(<8 x i16> %a.h, <8 x i16> %b.h)\n\
         \x20 %s = add <4 x i32> %acc, %l\n  %r = add <4 x i32> %s, %h\n  ret <4 x i32> %r\n}"
}

impl How {
    /// Bytes por registro, registros por vuelta larga y carriles de cada suma.
    fn shape(self) -> (u64, u64, u64) {
        if matches!(self, How::Bytes(_) | How::Words) { (32, 2, 8) } else { (16, 4, 4) }
    }
}

impl ByteDot {
    fn shifts(&self) -> impl Iterator<Item = &String> {
        self.a.steps.iter().chain(&self.b.steps).filter_map(|s| match s {
            Step::ShrVar(r) => Some(r),
            _ => None,
        })
    }
}
