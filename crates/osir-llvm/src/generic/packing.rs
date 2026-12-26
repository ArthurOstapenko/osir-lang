//! Bucles que estrechan, con AVX2: `cast` a un tipo más corto, comparaciones que se
//! guardan como bytes, `select` con una máscara de otro ancho y desplazamientos de 16 bits.
//!
//! LLVM elige el ancho del vector por el tipo más ancho del cuerpo y recoloca los
//! elementos después de cada `vpack`. Aquí el cuerpo escalar de un bucle puro, ya
//! generado, se traduce a registros enteros: los `vpack` van seguidos y se recoloca una
//! sola vez al final. La última vuelta se solapa con la anterior, así que no hay cola
//! escalar: repetir elementos no cambia nada, porque la salida no se lee.
//!
//! Si el cuerpo tiene algo que no se conoce, el bucle se queda como estaba. Con AVX-512BW
//! no se usa: `vpmov` ya estrecha en una instrucción.

use super::*;

const LANE: u32 = 256;

/// Función interna que convierte un `half` saturando: `…i32(half %x)`. Fuera de estos bucles
/// es el cuerpo escalar de siempre; aquí se escribe por registros.
pub(super) const HALF_SAT: &str = "@osir.half.sat.";

/// ¿La máquina tiene AVX2 y no las instrucciones que estrechan de AVX-512?
fn packs() -> bool {
    if !crate::arch::is_x86_64() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2") && !std::arch::is_x86_feature_detected!("avx512bw");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Intervalo de un entero leído con signo.
type Range = (i128, i128);

/// `x` recortado a `[lo, hi]`; `None` es un lado sin recortar.
#[derive(Clone)]
struct Clamp {
    of: Vec<String>,
    range: Range,
    lo: Option<i128>,
    hi: Option<i128>,
}

#[derive(Clone)]
enum Val {
    /// Dirección `base + iv` de un elemento.
    Ptr(String),
    /// Elementos en memoria, aún sin leer: al ensanchar se leen por trozos.
    Mem(String),
    /// Un registro `<256/bits x ty>` por cada `256/bits` elementos.
    Regs { regs: Vec<String>, range: Range, clamp: Option<Clamp> },
    /// Comparación de elementos de `bits` bits: registros `<256/bits x i1>`. Con `not`, lo
    /// contrario: AVX2 solo tiene `==` y `>`, y se niega una vez, ya con todo junto.
    Mask { bits: u32, regs: Vec<String>, not: bool },
}

/// Cómo se estrecha un entero.
#[derive(Clone, Copy, PartialEq)]
enum Pack {
    /// El valor cabe en el destino con signo, o se satura a él.
    Signed,
    /// Lo mismo sin signo.
    Unsigned,
    /// Se queda con los bits bajos.
    Low,
}

/// Traduce el cuerpo de una vuelta a `w` elementos.
struct Wide<'a> {
    prefix: String,
    n: u32,
    w: u32,
    iv: &'a str,
    /// Inducción de esta copia del cuerpo.
    at: String,
    out: String,
    /// Código previo al bucle: constantes repetidas de valores de fuera.
    pre: &'a mut String,
    splats: &'a mut HashMap<String, String>,
    decls: &'a mut Vec<String>,
    vals: HashMap<String, Val>,
    types: HashMap<String, String>,
    /// Operación y operandos de cada nombre, tal como se escribieron.
    code: HashMap<String, (String, String)>,
    /// Acumuladores: nombre escalar → registro actual.
    accs: HashMap<String, (String, String)>,
    /// ¿Se traducen las funciones aproximadas?
    calls: bool,
    /// ¿Van las escrituras alineadas y sin pasar por la caché?
    stream: bool,
    packed: bool,
}

/// Una salida que puede no caber en la caché. `big` dice si se escribe sin pasar por ella.
struct Stream {
    big: String,
    /// Principio de la salida, tipo de sus elementos y longitud.
    base: String,
    ty: String,
    out: String,
    len: String,
}

fn full(bits: u32) -> Range {
    if bits >= 127 { (i128::MIN, i128::MAX) } else { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) }
}

fn int_literal(s: &str) -> Option<i128> {
    s.parse().ok()
}

/// `T %x` o `T K` con el tipo delante.
fn typed(s: &str) -> Option<(&str, &str)> {
    s.trim().split_once(' ').map(|(t, v)| (t, v.trim()))
}

impl Wide<'_> {
    fn name(&mut self) -> String {
        self.n += 1;
        format!("%{}.{}", self.prefix, self.n)
    }

    fn put(&mut self, code: String) -> String {
        let r = self.name();
        let _ = writeln!(self.out, "  {r} = {code}");
        r
    }

    fn lanes(ty: &str) -> u32 {
        LANE / bit_width(ty)
    }

    fn chunks(&self, ty: &str) -> usize {
        (self.w * bit_width(ty) / LANE) as usize
    }

    fn vty(ty: &str) -> String {
        format!("<{} x {ty}>", Self::lanes(ty))
    }

    /// Constante o valor de fuera del bucle, repetido en todos los elementos.
    fn splat(&mut self, ty: &str, v: &str, lanes: u32) -> Option<String> {
        if !v.starts_with('%') {
            let e = format!("{ty} {v}");
            return Some(format!("<{}>", vec![e; lanes as usize].join(", ")));
        }
        if self.vals.contains_key(v) || self.accs.contains_key(v) || v == self.iv {
            return None;
        }
        let key = format!("{ty} {v} {lanes}");
        if let Some(r) = self.splats.get(&key) {
            return Some(r.clone());
        }
        let (one, all) = (format!("%{}.s{}", self.prefix, 2 * self.splats.len()), format!("%{}.s{}", self.prefix, 2 * self.splats.len() + 1));
        let vt = format!("<{lanes} x {ty}>");
        let _ = writeln!(self.pre, "  {one} = insertelement {vt} poison, {ty} {v}, i64 0");
        let _ = writeln!(self.pre, "  {all} = shufflevector {vt} {one}, {vt} poison, <{lanes} x i32> zeroinitializer");
        self.splats.insert(key, all.clone());
        Some(all)
    }

    fn load(&mut self, base: &str, ty: &str, first: u32, lanes: u32) -> String {
        let bytes = bit_width(ty) / 8;
        let at = self.at.clone();
        let i = if first == 0 { at } else { self.put(format!("add nuw i64 {at}, {first}")) };
        let p = self.put(format!("getelementptr inbounds {ty}, ptr {base}, i64 {i}"));
        self.put(format!("load <{lanes} x {ty}>, ptr {p}, align {bytes}"))
    }

    /// Los registros enteros de un operando.
    fn regs(&mut self, ty: &str, v: &str) -> Option<Vec<String>> {
        let k = self.chunks(ty);
        match self.vals.get(v).cloned() {
            None => self.splat(ty, v, Self::lanes(ty)).map(|r| vec![r; k]),
            Some(Val::Regs { regs, .. }) => Some(regs),
            Some(Val::Mem(base)) => {
                let n = Self::lanes(ty);
                let regs: Vec<_> = (0..k as u32).map(|j| self.load(&base, ty, j * n, n)).collect();
                self.vals.insert(v.into(), Val::Regs { regs: regs.clone(), range: full(bit_width(ty)), clamp: None });
                Some(regs)
            }
            _ => None,
        }
    }

    fn range(&self, ty: &str, v: &str) -> Range {
        if let Some(k) = int_literal(v) {
            return (k, k);
        }
        match self.vals.get(v) {
            Some(Val::Regs { range, .. }) => *range,
            _ => full(bit_width(ty)),
        }
    }

    /// Los elementos de un operando en trozos de `lanes`, para ensancharlos.
    fn pieces(&mut self, ty: &str, v: &str, lanes: u32) -> Option<Vec<String>> {
        let n = Self::lanes(ty);
        if lanes >= n {
            return self.regs(ty, v);
        }
        let count = self.w / lanes;
        if let Some(Val::Mem(base)) = self.vals.get(v).cloned() {
            return Some((0..count).map(|j| self.load(&base, ty, j * lanes, lanes)).collect());
        }
        if !v.starts_with('%') {
            return self.splat(ty, v, lanes).map(|r| vec![r; count as usize]);
        }
        let regs = self.regs(ty, v)?;
        Some(self.split(ty, &regs, lanes))
    }

    fn split(&mut self, ty: &str, regs: &[String], lanes: u32) -> Vec<String> {
        let n = Self::lanes(ty);
        let mut out = Vec::new();
        for r in regs {
            for first in (0..n).step_by(lanes as usize) {
                let idx: Vec<_> = (first..first + lanes).map(|i| format!("i32 {i}")).collect();
                out.push(self.put(format!("shufflevector <{n} x {ty}> {r}, <{n} x {ty}> poison, <{lanes} x i32> <{}>", idx.join(", "))));
            }
        }
        out
    }

    /// Une trozos hasta llenar registros enteros.
    fn join(&mut self, ty: &str, mut parts: Vec<String>, mut lanes: u32) -> Vec<String> {
        while lanes < Self::lanes(ty) {
            let idx: Vec<_> = (0..2 * lanes).map(|i| format!("i32 {i}")).collect();
            parts = parts
                .chunks(2)
                .map(|p| self.put(format!("shufflevector <{lanes} x {ty}> {}, <{lanes} x {ty}> {}, <{} x i32> <{}>", p[0], p[1], 2 * lanes, idx.join(", "))))
                .collect();
            lanes *= 2;
        }
        parts
    }

    fn pack_call(&mut self, from: u32, signed: bool, a: &str, b: &str) -> String {
        let (n, m) = (LANE / from, LANE / (from / 2));
        let kind = match (from, signed) {
            (32, true) => "packssdw",
            (32, false) => "packusdw",
            (_, true) => "packsswb",
            (_, false) => "packuswb",
        };
        self.avx2(kind, (n, from), (m, from / 2), a, b)
    }

    /// Instrucción de AVX2 de dos operandos, dentro de una función interna que la exige:
    /// el IR se puede compilar sin `-march=native`, y con él la función se funde aquí. Los
    /// registros van por mitades, que se pasan igual con AVX y sin él.
    fn avx2(&mut self, name: &str, (n, from): (u32, u32), (m, to): (u32, u32), a: &str, b: &str) -> String {
        let (v, h, o, oh) = (format!("<{n} x i{from}>"), format!("<{} x i{from}>", n / 2), format!("<{m} x i{to}>"), format!("<{} x i{to}>", m / 2));
        let list = |from: u32, len: u32| (from..from + len).map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", ");
        let half = |x: &str, ty: &str, len: u32, j: u32| format!("shufflevector {ty} {x}, {ty} poison, <{len} x i32> <{}>", list(j * len, len));
        let join = |p: &str, q: &str, ty: &str, len: u32| format!("shufflevector {ty} {p}, {ty} {q}, <{} x i32> <{}>", 2 * len, list(0, 2 * len));
        self.decls.push(format!("declare {o} @llvm.x86.avx2.{name}({v}, {v})"));
        self.decls.push(format!(
            "define internal {{ {oh}, {oh} }} @osir.avx2.{name}({h} %a0, {h} %a1, {h} %b0, {h} %b1) nounwind memory(none) \"target-features\"=\"+avx2\" {{
  %a = {}
  %b = {}
  %r = call {o} @llvm.x86.avx2.{name}({v} %a, {v} %b)
  %r0 = {}
  %r1 = {}
  %s = insertvalue {{ {oh}, {oh} }} poison, {oh} %r0, 0
  %t = insertvalue {{ {oh}, {oh} }} %s, {oh} %r1, 1
  ret {{ {oh}, {oh} }} %t
}}",
            join("%a0", "%a1", &h, n / 2),
            join("%b0", "%b1", &h, n / 2),
            half("%r", &o, m / 2, 0),
            half("%r", &o, m / 2, 1)
        ));
        let parts: Vec<_> = [(a, 0), (a, 1), (b, 0), (b, 1)].iter().map(|(x, j)| self.put(half(x, &v, n / 2, *j))).collect();
        let args: Vec<_> = parts.iter().map(|p| format!("{h} {p}")).collect();
        let r = self.put(format!("call {{ {oh}, {oh} }} @osir.avx2.{name}({})", args.join(", ")));
        let lo = self.put(format!("extractvalue {{ {oh}, {oh} }} {r}, 0"));
        let hi = self.put(format!("extractvalue {{ {oh}, {oh} }} {r}, 1"));
        self.put(join(&lo, &hi, &oh, m / 2))
    }

    fn cast_reg(&mut self, r: &str, from: u32, to: u32) -> String {
        if from == to {
            return r.into();
        }
        self.put(format!("bitcast <{} x i{from}> {r} to <{} x i{to}>", LANE / from, LANE / to))
    }

    /// Estrecha registros de `i{from}` a `i{to}`.
    fn narrow(&mut self, regs: &[String], from: u32, to: u32, how: Pack) -> Vec<String> {
        if from == to {
            return regs.to_vec();
        }
        self.packed = true;
        let ratio = (from / to) as usize;
        let mut out = Vec::new();
        for group in regs.chunks(ratio) {
            let mut cur = group.to_vec();
            let mut bits = from;
            if bits == 64 {
                // La mitad baja de cada elemento de dos registros, en una mezcla.
                cur = cur
                    .chunks(2)
                    .map(|p| {
                        let (a, b) = (self.cast_reg(&p[0], 64, 32), self.cast_reg(&p[1], 64, 32));
                        self.put(format!("shufflevector <8 x i32> {a}, <8 x i32> {b}, <8 x i32> <i32 0, i32 2, i32 8, i32 10, i32 4, i32 6, i32 12, i32 14>"))
                    })
                    .collect();
                bits = 32;
            }
            if how == Pack::Low && bits > to {
                let m = self.splat(&format!("i{bits}"), &((1u64 << to) - 1).to_string(), LANE / bits).expect("literal");
                cur = cur.iter().map(|r| self.put(format!("and <{} x i{bits}> {r}, {m}", LANE / bits))).collect();
            }
            while bits > to {
                // Un paso intermedio siempre cabe con signo; el último satura al destino.
                let signed = how == Pack::Signed || bits / 2 > to;
                cur = cur.chunks(2).map(|p| self.pack_call(bits, signed, &p[0], &p[1])).collect();
                bits /= 2;
            }
            out.push(self.straighten(&cur[0], to, ratio as u32));
        }
        out
    }

    /// Tras `vpack`, cada mitad de 128 bits tiene su parte de todos los registros. Las
    /// pone en orden.
    fn straighten(&mut self, r: &str, to: u32, ratio: u32) -> String {
        if ratio < 8 {
            // Grupos de 64 bits (2 registros) o de 32 (4 registros).
            let e = 128 / ratio;
            let v = self.cast_reg(r, to, e);
            let (n, half) = (LANE / e, ratio);
            let idx: Vec<_> = (0..n).map(|i| format!("i32 {}", i / 2 + (i % 2) * half)).collect();
            let v = self.put(format!("shufflevector <{n} x i{e}> {v}, <{n} x i{e}> poison, <{n} x i32> <{}>", idx.join(", ")));
            return self.cast_reg(&v, e, to);
        }
        // Ocho registros: primero grupos de 64 bits y luego de 16 dentro de cada mitad.
        let v = self.cast_reg(r, to, 64);
        let v = self.put(format!("shufflevector <4 x i64> {v}, <4 x i64> poison, <4 x i32> <i32 0, i32 2, i32 1, i32 3>"));
        let v = self.cast_reg(&v, 64, 8);
        let idx: Vec<_> = (0..32).map(|i| format!("i8 {}", (i % 16) / 4 * 2 + (i % 4) / 2 * 8 + i % 2)).collect();
        self.avx2("pshuf.b", (32, 8), (32, 8), &v, &format!("<{}>", idx.join(", ")))
    }

    /// Una máscara como enteros de `to` bits que valen 0 o −1.
    fn mask_ints(&mut self, v: &str, to: u32) -> Option<Vec<String>> {
        let (ints, not) = self.mask_or_not(v, to)?;
        if !not {
            return Some(ints);
        }
        let (ones, vt) = (self.splat(&format!("i{to}"), "-1", LANE / to)?, format!("<{} x i{to}>", LANE / to));
        Some(ints.iter().map(|r| self.put(format!("xor {vt} {r}, {ones}"))).collect())
    }

    /// Los registros de una máscara, negados si hace falta.
    fn mask_regs(&mut self, v: &str) -> Option<(u32, Vec<String>)> {
        let Val::Mask { bits, regs, not } = self.vals.get(v)?.clone() else { return None };
        if !not {
            return Some((bits, regs));
        }
        let (n, ones) = (LANE / bits, self.splat("i1", "true", LANE / bits)?);
        Some((bits, regs.iter().map(|r| self.put(format!("xor <{n} x i1> {r}, {ones}"))).collect()))
    }

    /// [`Em::mask_ints`] sin negar: da también si falta hacerlo.
    fn mask_or_not(&mut self, v: &str, to: u32) -> Option<(Vec<String>, bool)> {
        let Val::Mask { bits, regs, not } = self.vals.get(v)?.clone() else { return None };
        if to > bits {
            let (n, m) = (LANE / bits, LANE / to);
            let mut out = Vec::new();
            for r in &regs {
                let x = self.put(format!("sext <{n} x i1> {r} to <{n} x i{bits}>"));
                for p in self.split(&format!("i{bits}"), &[x], m) {
                    out.push(self.put(format!("sext <{m} x i{bits}> {p} to <{m} x i{to}>")));
                }
            }
            return Some((out, not));
        }
        let n = LANE / bits;
        let ints: Vec<_> = regs.iter().map(|r| self.put(format!("sext <{n} x i1> {r} to <{n} x i{bits}>"))).collect();
        Some((self.narrow(&ints, bits, to, Pack::Signed), not))
    }

    /// Una máscara repartida para elementos de `to` bits.
    fn mask_bools(&mut self, v: &str, to: u32) -> Option<Vec<String>> {
        if matches!(self.vals.get(v), Some(Val::Mask { bits, .. }) if *bits == to) {
            return self.mask_regs(v).map(|(_, regs)| regs);
        }
        let n = LANE / to;
        let ints = self.mask_ints(v, to)?;
        Some(ints.iter().map(|r| self.put(format!("icmp slt <{n} x i{to}> {r}, zeroinitializer"))).collect())
    }

    fn set(&mut self, dst: &str, ty: &str, regs: Vec<String>, range: Range) -> Option<()> {
        self.types.insert(dst.into(), ty.into());
        self.vals.insert(dst.into(), Val::Regs { regs, range, clamp: None });
        Some(())
    }

    /// `1 << (n & 15)` en cada elemento de 16 bits, con una tabla por byte.
    fn pow2_16(&mut self, n: &str) -> String {
        let t: Vec<_> = (0..32).map(|i| format!("i8 {}", if i % 16 < 8 { 1u8 << (i % 8) } else { 0 } as i8)).collect();
        let lit = |k: i32| format!("<{}>", vec![format!("i16 {k}"); 16].join(", "));
        let a = self.put(format!("and <16 x i16> {n}, {}", lit(15)));
        let h = self.put(format!("shl <16 x i16> {a}, {}", lit(8)));
        let o = self.put(format!("or <16 x i16> {a}, {h}"));
        let x = self.put(format!("xor <16 x i16> {o}, {}", lit(0x0800)));
        let x = self.cast_reg(&x, 16, 8);
        let r = self.avx2("pshuf.b", (32, 8), (32, 8), &format!("<{}>", t.join(", ")), &x);
        self.cast_reg(&r, 8, 16)
    }

    /// AVX2 no desplaza 16 bits por elemento: se multiplica por una potencia de dos. La
    /// cantidad ya viene entre 0 y 15; fuera de ahí el resultado no se usa.
    fn shift16(&mut self, op: &str, x: &str, n: &str) -> String {
        let lit = |k: i32| format!("<{}>", vec![format!("i16 {k}"); 16].join(", "));
        self.packed = true;
        if op == "shl" {
            let p = self.pow2_16(n);
            return self.put(format!("mul <16 x i16> {x}, {p}"));
        }
        let arith = op == "ashr";
        let u = if arith { self.put(format!("xor <16 x i16> {x}, {}", lit(-32768))) } else { x.into() };
        let neg = self.put(format!("sub <16 x i16> zeroinitializer, {n}"));
        let p = self.pow2_16(&neg);
        let h = self.avx2("pmulhu.w", (16, 16), (16, 16), &u, &p);
        let z = self.put(format!("icmp eq <16 x i16> {n}, zeroinitializer"));
        let r = self.put(format!("select <16 x i1> {z}, <16 x i16> {u}, <16 x i16> {h}"));
        if !arith {
            return r;
        }
        let k = self.put(format!("xor <16 x i16> {n}, {}", lit(15)));
        let half = self.pow2_16(&k);
        self.put(format!("sub <16 x i16> {r}, {half}"))
    }

    fn line(&mut self, line: &str) -> Option<()> {
        if let Some(rest) = line.strip_prefix("store ") {
            let (value, ptr) = rest.split_once(", ptr ")?;
            let (ty, v) = typed(value)?;
            let Some(Val::Ptr(base)) = self.vals.get(ptr).cloned() else {
                return None;
            };
            let (n, bytes) = (Self::lanes(ty), bit_width(ty) / 8);
            for (j, r) in self.regs(ty, v)?.into_iter().enumerate() {
                let (at, first) = (self.at.clone(), j as u32 * n);
                let i = if first == 0 { at } else { self.put(format!("add nuw i64 {at}, {first}")) };
                let p = self.put(format!("getelementptr inbounds {ty}, ptr {base}, i64 {i}"));
                let how = if self.stream { format!("{}, !nontemporal !{{i32 1}}", LANE / 8) } else { bytes.to_string() };
                let _ = writeln!(self.out, "  store <{n} x {ty}> {r}, ptr {p}, align {how}");
            }
            return Some(());
        }
        let (dst, rhs) = line.split_once(" = ")?;
        let (op, rest) = rhs.split_once(' ')?;
        self.code.insert(dst.into(), (op.into(), rest.into()));
        match op {
            "getelementptr" => {
                let rest = rest.strip_prefix("inbounds ")?;
                let (_, rest) = rest.split_once(", ptr ")?;
                let (base, idx) = rest.split_once(", i64 ")?;
                (idx == self.iv && !self.vals.contains_key(base)).then_some(())?;
                self.vals.insert(dst.into(), Val::Ptr(base.into()));
                Some(())
            }
            "load" => {
                let (ty, ptr) = rest.split_once(", ptr ")?;
                (bit_width(ty) >= 8 && bit_width(ty) <= 64).then_some(())?;
                let Some(Val::Ptr(base)) = self.vals.get(ptr).cloned() else {
                    return None;
                };
                self.types.insert(dst.into(), ty.into());
                self.vals.insert(dst.into(), Val::Mem(base));
                Some(())
            }
            "add" | "sub" | "mul" | "and" | "or" | "xor" | "shl" | "lshr" | "ashr" | "fadd" | "fsub" | "fmul" | "fdiv" => {
                self.binary(dst, op, rest)
            }
            "icmp" | "fcmp" => {
                let (pred, rest) = rest.split_once(' ')?;
                let (a, y) = rest.split_once(", ")?;
                let (ty, x) = typed(a)?;
                (bit_width(ty) >= 8 && bit_width(ty) <= 64).then_some(())?;
                let (xs, ys) = (self.regs(ty, x)?, self.regs(ty, y)?);
                let vt = Self::vty(ty);
                // `ne`, `le` y `ge` se hacen negando. Sin signo y hasta 32 bits, `le` y `ge`
                // sí son directas (`vpminu` y `==`), y sus contrarias se niegan.
                let direct = bit_width(ty) < 64;
                let (pred, not) = match (op, pred) {
                    ("icmp", "ne") => ("eq", true),
                    ("icmp", "sle") => ("sgt", true),
                    ("icmp", "sge") => ("slt", true),
                    ("icmp", "ule") if !direct => ("ugt", true),
                    ("icmp", "uge") if !direct => ("ult", true),
                    ("icmp", "ugt") if direct => ("ule", true),
                    ("icmp", "ult") if direct => ("uge", true),
                    _ => (pred, false),
                };
                let regs = xs.iter().zip(&ys).map(|(x, y)| self.put(format!("{op} {pred} {vt} {x}, {y}"))).collect();
                self.vals.insert(dst.into(), Val::Mask { bits: bit_width(ty), regs, not });
                Some(())
            }
            "select" => {
                let mut it = rest.split(", ");
                let (ct, c) = typed(it.next()?)?;
                let ((ty, x), (_, y)) = (typed(it.next()?)?, typed(it.next()?)?);
                (ct == "i1" && ty != "i1" && ty != "ptr").then_some(())?;
                let ms = self.mask_bools(c, bit_width(ty))?;
                let (xs, ys) = (self.regs(ty, x)?, self.regs(ty, y)?);
                let ((a, b), (c, d)) = (self.range(ty, x), self.range(ty, y));
                let (n, vt) = (Self::lanes(ty), Self::vty(ty));
                let regs = ms.iter().zip(xs.iter().zip(&ys)).map(|(m, (x, y))| self.put(format!("select <{n} x i1> {m}, {vt} {x}, {vt} {y}"))).collect();
                self.set(dst, ty, regs, (a.min(c), b.max(d)))
            }
            "freeze" | "fneg" => {
                let (ty, x) = typed(rest)?;
                (ty != "i1").then_some(())?;
                let (xs, range, vt) = (self.regs(ty, x)?, self.range(ty, x), Self::vty(ty));
                let regs = xs.iter().map(|x| self.put(format!("{op} {vt} {x}"))).collect();
                self.set(dst, ty, regs, range)
            }
            "zext" | "sext" | "trunc" | "fpext" | "fptrunc" | "sitofp" | "uitofp" | "fptosi" | "fptoui" | "bitcast" => {
                let (from, to) = rest.split_once(" to ")?;
                let (ft, x) = typed(from)?;
                self.convert(dst, op, ft, x, to)
            }
            "call" => self.call(dst, rest),
            _ => None,
        }
    }

    fn binary(&mut self, dst: &str, op: &str, rest: &str) -> Option<()> {
        let (a, y) = rest.split_once(", ")?;
        let (ty, x) = typed(a)?;
        if ty.contains(' ') || x.contains(' ') {
            return None; // `nuw`, `nsw`…: no salen en estos cuerpos.
        }
        if ty == "i1" {
            let bits = [x, y].iter().find_map(|v| match self.vals.get(*v) {
                Some(Val::Mask { bits, .. }) => Some(*bits),
                _ => None,
            })?;
            let n = LANE / bits;
            if op == "xor" && y == "true" && self.vals.contains_key(x) {
                let Val::Mask { bits, regs, not } = self.vals.get(x)?.clone() else { return None };
                self.vals.insert(dst.into(), Val::Mask { bits, regs, not: !not });
                return Some(());
            }
            // `!a & !b` es `!(a | b)`, y al revés.
            if let (Some(Val::Mask { bits: p, regs: xs, not: true }), Some(Val::Mask { bits: q, regs: ys, not: true })) = (self.vals.get(x).cloned(), self.vals.get(y).cloned())
                && p == q
                && matches!(op, "and" | "or")
            {
                let dual = if op == "and" { "or" } else { "and" };
                let regs = xs.iter().zip(&ys).map(|(x, y)| self.put(format!("{dual} <{n} x i1> {x}, {y}"))).collect();
                self.vals.insert(dst.into(), Val::Mask { bits, regs, not: true });
                return Some(());
            }
            let mut side = |v: &str| match v {
                "true" | "false" => self.splat("i1", v, n).map(|r| vec![r; (self.w / n) as usize]),
                _ => self.mask_bools(v, bits),
            };
            let (xs, ys) = (side(x)?, side(y)?);
            let regs = xs.iter().zip(&ys).map(|(x, y)| self.put(format!("{op} <{n} x i1> {x}, {y}"))).collect();
            self.vals.insert(dst.into(), Val::Mask { bits, regs, not: false });
            return Some(());
        }
        // `mul<trap>` con signo o de 32 bits: LLVM saca las dos mitades del producto sin
        // ensanchar (`vpmullw` y `vpmulhw`, `vpmulld` y `vpmuldq`), y gana.
        let widened = |r: Range| r != full(bit_width(ty));
        if op == "mul" && !self.accs.is_empty() && (ty == "i64" || self.range(ty, x).0 < 0 && widened(self.range(ty, x))) {
            return None;
        }
        let vt = Self::vty(ty);
        if let Some((_, cur)) = self.accs.get(x).cloned() {
            // Fallos acumulados: todos los registros en uno.
            (op == "or").then_some(())?;
            let mut cur = cur;
            for r in self.regs(ty, y)? {
                cur = self.put(format!("or {vt} {cur}, {r}"));
            }
            self.accs.insert(dst.into(), (ty.into(), cur));
            return Some(());
        }
        if self.accs.contains_key(y) {
            return None;
        }
        let (xs, ys) = (self.regs(ty, x)?, self.regs(ty, y)?);
        if op == "sub" && ty == "i16" && let Some(i) = self.signed_magnitude(x, y) {
            // `vpsignw`: niega donde `i` es negativo (y da cero donde es cero, como `|i|`).
            let (mags, is) = (self.regs(ty, &i.0)?, self.regs(ty, &i.1)?);
            self.packed = true;
            let regs = mags.iter().zip(&is).map(|(m, i)| self.avx2("psign.w", (16, 16), (16, 16), m, i)).collect();
            return self.set(dst, ty, regs, full(16));
        }
        let shift = matches!(op, "shl" | "lshr" | "ashr");
        let regs = xs
            .iter()
            .zip(&ys)
            .map(|(x, y)| {
                if shift && ty == "i16" && y.starts_with('%') { self.shift16(op, x, y) } else { self.put(format!("{op} {vt} {x}, {y}")) }
            })
            .collect();
        let (rx, ry, whole) = (self.range(ty, x), self.range(ty, y), full(bit_width(ty)));
        let range = match op {
            "and" if ry.0 >= 0 || rx.0 >= 0 => (0, [rx, ry].iter().filter(|r| r.0 >= 0).map(|r| r.1).min().unwrap_or(whole.1)),
            _ => whole,
        };
        self.set(dst, ty, regs, range)
    }

    /// `(|i|, i)` si `x - y` es `(|i| ^ s) - s` con `s = i >> 15`, y `|i|` son los bits sin signo.
    fn signed_magnitude(&self, x: &str, y: &str) -> Option<(String, String)> {
        let code = |v: &str| self.code.get(v).map(|(op, rest)| (op.as_str(), rest.as_str()));
        let ("ashr", s) = code(y)? else { return None };
        let i = s.strip_prefix("i16 ")?.strip_suffix(", 15")?;
        let ("xor", f) = code(x)? else { return None };
        let m = f.strip_prefix("i16 ")?.strip_suffix(y)?.strip_suffix(", ")?;
        (code(m)? == ("and", &format!("i16 {i}, 32767"))).then(|| (m.into(), i.into()))
    }

    /// `half` a un entero de 32 o 64 bits saturado. `vcvttps2dq` da `INT_MIN` con lo que no
    /// cabe; en el IR eso no está definido y habría que recortar antes. Todo `half` finito
    /// cabe en `i32`, así que solo pueden dar `INT_MIN` los infinitos y NaN.
    fn half_sat(&mut self, dst: &str, x: &str, to: &str) -> Option<()> {
        let (signed, wide) = (to.starts_with('i'), to.ends_with("64"));
        let (mut out, sign) = (Vec::new(), self.splat("i32", "31", 8)?);
        for h in self.pieces("half", x, 8)? {
            // `zip32` junta mitades dentro de cada carril de 128 bits: los pares del medio se
            // cambian aquí, con una instrucción, y no después, con dos por registro.
            let h = if wide { self.put(format!("shufflevector <8 x half> {h}, <8 x half> poison, <8 x i32> <i32 0, i32 1, i32 4, i32 5, i32 2, i32 3, i32 6, i32 7>")) } else { h };
            let f = self.put(format!("fpext <8 x half> {h} to <8 x float>"));
            if !signed {
                // NaN y los negativos pasan a cero (`vmaxps`).
                let c = self.put(format!("fcmp ogt <8 x float> {f}, zeroinitializer"));
                let z = self.put(format!("select <8 x i1> {c}, <8 x float> {f}, <8 x float> zeroinitializer"));
                // `top` es todo unos en lo que no cabe, y vale de mitad alta: los demás son
                // positivos.
                let [r, top] = self.truncate(
                    "cvtt.uns",
                    "  %r = call <8 x i32> @llvm.x86.avx.cvtt.ps2dq.256(<8 x float> %x)
  %t.f = call <8 x float> @llvm.x86.avx.cmp.ps.256(<8 x float> %x, <8 x float> splat (float 0x41E0000000000000), i8 13)
  %t = bitcast <8 x float> %t.f to <8 x i32>",
                    ["r", "t"],
                    &z,
                );
                let low = self.put(format!("or <8 x i32> {r}, {top}"));
                if wide {
                    out.extend(self.zip32(&low, &top));
                } else {
                    out.push(low);
                }
                continue;
            }
            // NaN pasa a cero y `top` es todo unos en `+inf`. Con `fcmp`, LLVM compararía los
            // `half`, que no tienen instrucción propia, uno a uno.
            let [r, top] = self.truncate(
                "cvtt.sat",
                "  %o = call <8 x float> @llvm.x86.avx.cmp.ps.256(<8 x float> %x, <8 x float> %x, i8 7)
  %o.i = bitcast <8 x float> %o to <8 x i32>
  %x.i = bitcast <8 x float> %x to <8 x i32>
  %z.i = and <8 x i32> %x.i, %o.i
  %z = bitcast <8 x i32> %z.i to <8 x float>
  %r = call <8 x i32> @llvm.x86.avx.cvtt.ps2dq.256(<8 x float> %z)
  %t.f = call <8 x float> @llvm.x86.avx.cmp.ps.256(<8 x float> %x, <8 x float> splat (float 0x7FF0000000000000), i8 0)
  %t = bitcast <8 x float> %t.f to <8 x i32>",
                ["r", "t"],
                &f,
            );
            let low = self.put(format!("xor <8 x i32> {r}, {top}"));
            if !wide {
                out.push(low);
                continue;
            }
            // Mitades de 64 bits: en los infinitos, la alta es el resultado de 32 y la baja, su
            // relleno; en los demás, el signo y el propio valor.
            let min = self.splat("i32", "-2147483648", 8)?;
            let full = self.put(format!("icmp eq <8 x i32> {r}, {min}"));
            let ext = self.put(format!("ashr <8 x i32> {r}, {sign}"));
            let high = self.put(format!("select <8 x i1> {full}, <8 x i32> {low}, <8 x i32> {ext}"));
            let low = self.put(format!("select <8 x i1> {full}, <8 x i32> {top}, <8 x i32> {r}"));
            out.extend(self.zip32(&low, &high));
        }
        self.packed = true;
        self.set(dst, &format!("i{}", &to[1..]), out, full(if wide { 64 } else { 32 }))
    }

    /// Ocho enteros de 64 bits a partir de sus mitades, que llegan en el orden 0, 1, 4, 5, 2, 3,
    /// 6, 7: así basta un `vpunpck` por registro.
    fn zip32(&mut self, low: &str, high: &str) -> [String; 2] {
        [[0, 1, 4, 5], [2, 3, 6, 7]].map(|part| {
            let idx: Vec<_> = part.iter().flat_map(|i| [format!("i32 {i}"), format!("i32 {}", i + 8)]).collect();
            let r = self.put(format!("shufflevector <8 x i32> {low}, <8 x i32> {high}, <8 x i32> <{}>", idx.join(", ")));
            self.cast_reg(&r, 32, 64)
        })
    }

    /// `body` deja en `outs` los resultados de un registro `%x`, por mitades como [`Wide::avx2`].
    fn truncate<const N: usize>(&mut self, name: &str, body: &str, outs: [&str; N], x: &str) -> [String; N] {
        const HALF: &str = "<4 x i32> <i32 0, i32 1, i32 2, i32 3>";
        const REST: &str = "<4 x i32> <i32 4, i32 5, i32 6, i32 7>";
        const BOTH: &str = "<8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>";
        self.decls.push("declare <8 x i32> @llvm.x86.avx.cvtt.ps2dq.256(<8 x float>)".into());
        self.decls.push("declare <8 x float> @llvm.x86.avx.cmp.ps.256(<8 x float>, <8 x float>, i8 immarg)".into());
        let ty = format!("{{ {} }}", vec!["<4 x i32>"; 2 * N].join(", "));
        let mut text = format!("define internal {ty} @osir.avx2.{name}(<4 x float> %x0, <4 x float> %x1) nounwind memory(none) \"target-features\"=\"+avx2\" {{\n  %x = shufflevector <4 x float> %x0, <4 x float> %x1, {BOTH}\n{body}\n");
        let mut all = "poison".to_string();
        for (i, (o, mask)) in outs.iter().flat_map(|o| [(o, HALF), (o, REST)]).enumerate() {
            let _ = write!(text, "  %h{i} = shufflevector <8 x i32> %{o}, <8 x i32> poison, {mask}\n  %s{i} = insertvalue {ty} {all}, <4 x i32> %h{i}, {i}\n");
            all = format!("%s{i}");
        }
        self.decls.push(format!("{text}  ret {ty} {all}\n}}"));
        let [x0, x1] = [HALF, REST].map(|m| self.put(format!("shufflevector <8 x float> {x}, <8 x float> poison, {m}")));
        let r = self.put(format!("call {ty} @osir.avx2.{name}(<4 x float> {x0}, <4 x float> {x1})"));
        std::array::from_fn(|i| {
            let [r0, r1] = [2 * i, 2 * i + 1].map(|i| self.put(format!("extractvalue {ty} {r}, {i}")));
            self.put(format!("shufflevector <4 x i32> {r0}, <4 x i32> {r1}, {BOTH}"))
        })
    }

    fn convert(&mut self, dst: &str, op: &str, ft: &str, x: &str, to: &str) -> Option<()> {
        let (fb, tb) = (bit_width(ft), bit_width(to));
        ((8..=64).contains(&tb) && fb <= 64).then_some(())?;
        if ft == "i1" {
            if op == "sext" {
                let ints = self.mask_ints(x, tb)?;
                return self.set(dst, to, ints, (-1, 0));
            }
            (op == "zext").then_some(())?;
            let (ints, not) = self.mask_or_not(x, tb)?;
            let (one, vt) = (self.splat(to, "1", Self::lanes(to))?, Self::vty(to));
            // De 0 o −1 a 0 o 1; y al revés, sumando uno.
            let make = if not { "add" } else { "and" };
            let regs = ints.iter().map(|r| self.put(format!("{make} {vt} {r}, {one}"))).collect();
            return self.set(dst, to, regs, (0, 1));
        }
        let range = self.range(ft, x);
        match op {
            "bitcast" => {
                (fb == tb).then_some(())?;
                let xs = self.regs(ft, x)?;
                let (a, b) = (Self::vty(ft), Self::vty(to));
                let regs = xs.iter().map(|r| self.put(format!("bitcast {a} {r} to {b}"))).collect();
                self.set(dst, to, regs, full(tb))
            }
            "zext" | "sext" | "fpext" => {
                let n = Self::lanes(to);
                let xs = self.pieces(ft, x, n)?;
                let regs = xs.iter().map(|r| self.put(format!("{op} <{n} x {ft}> {r} to <{n} x {to}>"))).collect();
                let range = match op {
                    "sext" => range,
                    _ if range.0 >= 0 => range,
                    _ => (0, (1i128 << fb) - 1),
                };
                self.set(dst, to, regs, if tb == 64 && range.1 > full(64).1 { full(64) } else { range })
            }
            "trunc" => {
                let (lo, hi) = full(tb);
                let top = (1i128 << tb) - 1;
                // Un recorte justo a los límites del destino lo hace el propio `vpack`.
                if fb <= 32
                    && let Some(Val::Regs { clamp: Some(c), .. }) = self.vals.get(x).cloned()
                {
                    let fits = |a: i128, z: i128| c.lo.map_or(c.range.0 >= a, |l| l == a) && c.hi.map_or(c.range.1 <= z, |h| h == z);
                    let how = if fits(lo, hi) { Some(Pack::Signed) } else if fits(0, top) { Some(Pack::Unsigned) } else { None };
                    if let Some(how) = how {
                        let regs = self.narrow(&c.of, fb, tb, how);
                        return self.set(dst, to, regs, if how == Pack::Signed { (lo, hi) } else { full(tb) });
                    }
                }
                let xs = self.regs(ft, x)?;
                let how = if range.0 >= lo && range.1 <= hi {
                    Pack::Signed
                } else if range.0 >= 0 && range.1 <= top {
                    Pack::Unsigned
                } else {
                    Pack::Low
                };
                let regs = self.narrow(&xs, fb, tb, how);
                self.set(dst, to, regs, if how == Pack::Signed { range } else { full(tb) })
            }
            "fptrunc" => {
                let (n, xs) = (Self::lanes(ft), self.regs(ft, x)?);
                let parts = xs.iter().map(|r| self.put(format!("fptrunc <{n} x {ft}> {r} to <{n} x {to}>"))).collect();
                let regs = self.join(to, parts, n);
                self.set(dst, to, regs, full(tb))
            }
            "sitofp" | "uitofp" => {
                (matches!(to, "float" | "double") && fb < 64 && (fb < tb || op == "sitofp")).then_some(())?;
                let n = Self::lanes(to);
                let mut xs = self.pieces(ft, x, n)?;
                let mut signed = op == "sitofp";
                if fb < 32 {
                    let ext = if signed { "sext" } else { "zext" };
                    xs = xs.iter().map(|r| self.put(format!("{ext} <{n} x {ft}> {r} to <{n} x i32>"))).collect();
                    signed = true;
                }
                signed.then_some(())?;
                let regs = xs.iter().map(|r| self.put(format!("sitofp <{n} x i32> {r} to <{n} x {to}>"))).collect();
                self.set(dst, to, regs, full(tb))
            }
            "fptosi" | "fptoui" => {
                // Por `i32`, que siempre contiene el resultado definido.
                (matches!(ft, "float" | "double") && (tb < 32 || tb == 32 && op == "fptosi")).then_some(())?;
                let (n, xs) = (Self::lanes(ft), self.regs(ft, x)?);
                let parts = xs.iter().map(|r| self.put(format!("fptosi <{n} x {ft}> {r} to <{n} x i32>"))).collect();
                let ints = self.join("i32", parts, n);
                let how = if op == "fptosi" { Pack::Signed } else { Pack::Unsigned };
                let regs = self.narrow(&ints, 32, tb, how);
                self.set(dst, to, regs, full(tb))
            }
            _ => None,
        }
    }

    fn call(&mut self, dst: &str, rest: &str) -> Option<()> {
        if let Some((to, x)) = rest.split_once(HALF_SAT).and_then(|(_, r)| r.strip_suffix(')')?.split_once("(half ")) {
            return self.half_sat(dst, x, to);
        }
        if self.calls
            && let Some((name, x)) = rest.strip_prefix("float @").and_then(|r| r.strip_suffix(')')?.split_once("(float "))
        {
            let (wide, text) = approx::wide_log(name)?;
            self.decls.extend([
                "!898 = !{!\"branch_weights\", i32 2000, i32 1}".into(),
                "declare <8 x float> @llvm.fma.v8f32(<8 x float>, <8 x float>, <8 x float>)".into(),
                text,
            ]);
            let regs = self.regs("float", x)?;
            let regs = regs.iter().map(|x| self.put(format!("call <8 x float> @{wide}(<8 x float> {x})"))).collect();
            self.packed = true;
            return self.set(dst, "float", regs, full(32));
        }
        let (ty, rest) = rest.split_once(" @llvm.")?;
        let (f, args) = rest.strip_suffix(')')?.split_once('(')?;
        let (name, suffix) = f.rsplit_once('.')?;
        let known = matches!(
            name,
            "smin" | "smax" | "umin" | "umax" | "abs" | "uadd.sat" | "usub.sat" | "sadd.sat" | "ssub.sat" | "fabs" | "sqrt" | "floor" | "ceil" | "fma" | "copysign"
        );
        (known && ty != "half" && !ty.contains(' ') && (8..=64).contains(&bit_width(ty))).then_some(())?;
        let args: Vec<_> = args.split(", ").map(typed).collect::<Option<_>>()?;
        let (n, vt) = (Self::lanes(ty), Self::vty(ty));
        let mut columns = Vec::new();
        for (t, v) in &args {
            columns.push(match *t {
                "i1" => vec![format!("i1 {v}"); self.chunks(ty)],
                t if t == ty => self.regs(ty, v)?.into_iter().map(|r| format!("{vt} {r}")).collect(),
                _ => return None,
            });
        }
        let types: Vec<_> = args.iter().map(|(t, _)| if *t == "i1" { "i1".to_string() } else { vt.clone() }).collect();
        self.decls.push(format!("declare {vt} @llvm.{name}.v{n}{suffix}({})", types.join(", ")));
        let regs: Vec<_> = (0..self.chunks(ty))
            .map(|j| {
                let a: Vec<_> = columns.iter().map(|c| c[j].clone()).collect();
                self.put(format!("call {vt} @llvm.{name}.v{n}{suffix}({})", a.join(", ")))
            })
            .collect();
        let whole = full(bit_width(ty));
        let mut range = whole;
        let mut clamp = None;
        if args.len() == 2
            && let Some(k) = int_literal(args[1].1)
        {
            let r = self.range(ty, args[0].1);
            range = match name {
                "smin" => (r.0.min(k), r.1.min(k)),
                "smax" => (r.0.max(k), r.1.max(k)),
                "umin" if k >= 0 && r.0 >= 0 => (r.0.min(k), r.1.min(k)),
                "umin" if k >= 0 => (0, k),
                _ => whole,
            };
            if matches!(name, "smin" | "smax") {
                let mut c = match self.vals.get(args[0].1).cloned() {
                    Some(Val::Regs { clamp: Some(c), .. }) => c,
                    _ => Clamp { of: self.regs(ty, args[0].1)?, range: r, lo: None, hi: None },
                };
                let side = if name == "smin" { &mut c.hi } else { &mut c.lo };
                // Un segundo recorte del mismo lado no cuenta como uno justo.
                if side.is_none() {
                    *side = Some(k);
                    clamp = Some(c);
                }
            }
        }
        self.types.insert(dst.into(), ty.into());
        self.vals.insert(dst.into(), Val::Regs { regs, range, clamp });
        Some(())
    }
}

impl Em<'_> {
    /// ¿Es `lp` un `par_map` o `par_for` cuyo cuerpo solo calcula con lecturas `s[i]`, y
    /// cuya salida no puede coincidir con lo que lee?
    pub(super) fn packs_loop(&self, b: &Body, lp: &LoopParts, out: &SliceV) -> bool {
        if !packs()
            || !matches!(lp.kind, LoopKind::Map | LoopKind::For)
            || lp.acc_ty.is_some()
            || !lp.extra_accs.is_empty()
            || lp.segment.is_some()
            || b.spec.is_some()
            || self.nt == Some(true)
            || !self.writes_apart(b, lp, out)
        {
            return false;
        }
        let reg = self.module.region(lp.body);
        let plain = |e: &Expr| self.reads_only_iv(b, e, &lp.idx_var);
        reg.nodes.iter().all(|&nid| {
            let kind = &self.module.node(nid).kind;
            let mut ok = matches!(kind, NodeKind::Const { .. } | NodeKind::Cast { .. } | NodeKind::PrimOp { .. });
            for_each_expr_in_kind(kind, &mut |e| ok &= plain(e));
            ok
        }) && matches!(&reg.term, Terminator::Yield(items) if items.iter().all(|(_, e)| plain(e)))
    }

    /// Pone delante del bucle escalar escrito en `b.out` desde `start` otro con AVX2.
    /// `lo` y `hi` son sus límites y `k` el número de sus etiquetas.
    pub(super) fn pack_loop(&mut self, b: &mut Body, start: usize, k: &str, lo: &str, hi: &str) {
        let text = b.out.split_off(start);
        let stream = self.stream_of(b, &text);
        let Some(new) = self.packed_text(&text, (k, lo, hi), false, stream.as_ref()) else {
            b.out.push_str(&text);
            return;
        };
        if let Some(s) = stream.filter(|_| new.contains("!nontemporal")) {
            self.ask_size(b, &s);
        }
        b.out.push_str(&new);
        self.count_packed();
    }

    /// Lo mismo con un bucle que llama a funciones aproximadas, si todas tienen versión de
    /// ocho elementos. El bucle escrito es el primero de `b.out[start..]`. Con `large` la salida
    /// no cabe en la caché.
    pub(super) fn pack_calls(&mut self, b: &mut Body, start: usize, lo: &str, hi: &str, large: bool) -> bool {
        let text = &b.out[start..];
        let Some(k) = text.split_once("  br label %loop").and_then(|(_, r)| r.lines().next()).map(str::to_string) else {
            return false;
        };
        let stream = if large { self.stream_of(b, text).map(|s| Stream { big: "true".into(), ..s }) } else { None };
        if large && stream.is_none() {
            return false;
        }
        let Some(new) = self.packed_text(&b.out[start..], (&k, lo, hi), true, stream.as_ref()) else {
            return false;
        };
        b.out.truncate(start);
        b.out.push_str(&new);
        self.count_packed();
        true
    }

    /// La salida del bucle `text`, si escribe un solo slice y sus elementos no son más cortos
    /// que los que lee: entonces escribir cuesta tanto como calcular.
    fn stream_of(&self, b: &Body, text: &str) -> Option<Stream> {
        let mut stores = text.lines().filter_map(|l| l.trim().strip_prefix("store "));
        let (value, ptr) = stores.next()?.split_once(", ptr ")?;
        let (ty, _) = typed(value)?;
        let short = |l: &str| l.split_once(" = load ").and_then(|(_, r)| r.split_once(',')).is_none_or(|(t, _)| bit_width(t) <= bit_width(ty));
        if stores.next().is_some() || !text.lines().all(short) {
            return None;
        }
        let at = text.lines().find_map(|l| l.trim().strip_prefix(ptr)?.strip_prefix(" = getelementptr inbounds ")?.split_once(", ptr "))?;
        let base = at.1.split_once(',')?.0;
        let slices = b.vals.iter().filter_map(|(name, v)| match v {
            V::Slice(s) if matches!(&s.mem, Mem::Scalar(p) if p == base) => Some((name, s.len.clone())),
            _ => None,
        });
        let (out, len) = slices.min()?;
        Some(Stream { big: format!("%big{}", self.next), base: base.into(), ty: ty.into(), out: out.clone(), len })
    }

    /// Compara el tamaño de la salida con el de la caché, delante del bucle.
    fn ask_size(&mut self, b: &mut Body, s: &Stream) {
        let bytes = u64::from(bit_width(&s.ty) / 8);
        let least = if self.plan.cpu_threads > 1 { NT_MIN_BYTES_MT } else { NT_MIN_BYTES_1T };
        let c = least / bytes;
        let only = osir_plan::length_range(self.module, self.func, &s.out).and_then(|(_, v)| if v.hi < c { Some(false) } else { (v.lo >= c).then_some(true) });
        let most = if let Some(large) = only {
            self.nt_sites.push(NonTemporal { out: s.out.clone(), min_elems: Some(c), only });
            emit(b, format!("{} = icmp eq i1 {large}, true", s.big));
            return;
        } else if self.plan.runtime_table {
            let t = self.table_value(b, TableKind::NtMinBytes, least);
            let q = self.tmp("ntmin");
            emit(b, format!("{q} = udiv i64 {t}, {bytes}"));
            q
        } else {
            self.nt_sites.push(NonTemporal { out: s.out.clone(), min_elems: Some(c), only });
            c.to_string()
        };
        emit(b, format!("{} = icmp uge i64 {}, {most}", s.big, s.len));
    }

    fn count_packed(&mut self) {
        self.packed_loops += 1;
        if !self.chosen.contains(&Strategy::PackedNarrowing) {
            self.chosen.push(Strategy::PackedNarrowing);
        }
    }

    fn packed_text(&mut self, text: &str, (k, lo, hi): (&str, &str, &str), calls: bool, stream: Option<&Stream>) -> Option<String> {
        let (head, latch, done) = (format!("loop{k}:\n"), format!("  br label %latch{k}\nlatch{k}:\n"), format!("done{k}:\n"));
        let enter = format!("  br label %loop{k}\n{head}");
        let a = text.find(&enter)?;
        let body_at = a + enter.len();
        let body_end = body_at + text[body_at..].find(&latch)?;
        let done_at = body_end + text[body_end..].find(&done)?;
        let iv = format!("%iv{k}");
        let mut accs: Vec<(String, String, String)> = Vec::new(); // tipo, phi, último
        let mut lines = Vec::new();
        for l in text[body_at..body_end].lines() {
            let l = l.trim();
            if l.ends_with(':') || l.starts_with("br ") {
                return None;
            }
            if let Some((dst, phi)) = l.split_once(" = phi ") {
                if dst == iv {
                    continue;
                }
                let (ty, rest) = phi.split_once(" [ 0, ")?;
                let last = rest.split_once("[ ")?.1.split(',').next()?;
                accs.push((ty.into(), dst.into(), last.into()));
            } else {
                lines.push(l);
            }
        }
        // Tantos elementos por vuelta como caben en un registro del tipo más corto, aunque solo salga
        // en medio: `select i1 %c, i8 3, i8 %k` y luego a `double`.
        let mut least = 64;
        let mut stored = Vec::new();
        for l in &lines {
            if let Some(rest) = l.strip_prefix("store ") {
                least = least.min(bit_width(rest.split(' ').next()?));
                stored.push(rest.split_once(", ptr ")?.1);
            } else if let Some((_, rest)) = l.split_once(" = load ") {
                least = least.min(bit_width(rest.split(',').next()?));
            } else if let Some((_, to)) = l.split_once(" to ") {
                least = least.min(bit_width(to.trim()).max(8));
            }
            let types = l.split([' ', ',', '(', ')']).map(bit_width).filter(|n| *n >= 8);
            least = types.fold(least, u32::min);
        }
        (least >= 8).then_some(())?;
        let w = LANE / least;
        let id = self.id();
        let (mut pre, mut splats, mut decls) = (String::new(), HashMap::new(), Vec::new());
        let mut copies = Vec::new();
        // Con acumuladores no hay versión para salidas grandes.
        let stream = stream.filter(|_| accs.is_empty());
        let mut parts = vec![("m", format!("%vi{id}")), ("t", format!("%vlast{id}"))];
        if stream.is_some() {
            parts.extend([("h", lo.to_string()), ("s", format!("%vsi{id}"))]);
        }
        for (c, at) in parts {
            let mut e = Wide {
                prefix: format!("v{id}{c}"),
                n: 0,
                w,
                iv: &iv,
                at,
                out: String::new(),
                pre: &mut pre,
                splats: &mut splats,
                decls: &mut decls,
                vals: HashMap::new(),
                types: HashMap::new(),
                code: HashMap::new(),
                accs: HashMap::new(),
                calls,
                stream: c == "s",
                packed: false,
            };
            for (j, (ty, phi, _)) in accs.iter().enumerate() {
                let r = if c == "m" { format!("%vacc{id}.{j}") } else { "zeroinitializer".into() };
                e.accs.insert(phi.clone(), (ty.clone(), r));
            }
            for l in &lines {
                e.line(l)?;
            }
            if !e.packed {
                return None;
            }
            // La salida no se puede leer en el mismo bucle.
            let base = |v: &str| match e.vals.get(v) {
                Some(Val::Ptr(b)) => Some(b.clone()),
                _ => None,
            };
            let outs: Vec<_> = stored.iter().filter_map(|p| base(p)).collect();
            for l in &lines {
                if let Some((_, rest)) = l.split_once(" = load ")
                    && outs.contains(&base(rest.split_once(", ptr ")?.1)?)
                {
                    return None;
                }
            }
            let ends: Vec<_> = accs.iter().map(|(_, _, last)| e.accs.get(last).map(|(_, r)| r.clone())).collect::<Option<_>>()?;
            copies.push((e.out, ends));
        }
        for d in decls {
            self.decl(d);
        }
        let mut t = String::with_capacity(2 * text.len());
        t.push_str(&text[..a]);
        let (n, small) = (format!("%vn{id}"), format!("%vsmall{id}"));
        let _ = writeln!(t, "  {n} = sub i64 {hi}, {lo}\n  {small} = icmp ult i64 {n}, {w}");
        let _ = writeln!(t, "  br i1 {small}, label %loop{k}, label %vgo{id}");
        t.push_str(&text[a + enter.len() - head.len()..done_at]);
        let _ = write!(t, "vgo{id}:\n{pre}");
        let _ = writeln!(t, "  %vlast{id} = sub i64 {hi}, {w}\n  %vtrip{id} = and i64 {n}, -{w}\n  %vend{id} = add i64 {lo}, %vtrip{id}");
        let mut from = "vgo";
        if let Some(Stream { big, base, ty, .. }) = stream {
            // El primer registro, sin alinear, y desde el primer límite de 32 bytes los demás. Lo
            // que se escribe dos veces vale lo mismo.
            from = "vm";
            self.decl("declare void @llvm.x86.sse.sfence()".into());
            let _ = writeln!(t, "  br i1 {big}, label %vs{id}, label %vm{id}\nvs{id}:");
            t.push_str(&copies[2].0);
            let _ = writeln!(t, "  %vsp{id} = getelementptr inbounds {ty}, ptr {base}, i64 {lo}\n  %vsq{id} = ptrtoint ptr %vsp{id} to i64\n  %vsn{id} = sub i64 0, %vsq{id}");
            let _ = writeln!(t, "  %vsm{id} = and i64 %vsn{id}, {}\n  %vsk{id} = lshr i64 %vsm{id}, {}", LANE / 8 - 1, (bit_width(ty) / 8).ilog2());
            let _ = writeln!(t, "  %vsb{id} = add i64 {lo}, %vsk{id}\n  %vsl{id} = sub i64 {hi}, %vsb{id}\n  %vst{id} = and i64 %vsl{id}, -{w}\n  %vse{id} = add i64 %vsb{id}, %vst{id}");
            let _ = writeln!(t, "  %vsz{id} = icmp eq i64 %vst{id}, 0\n  br i1 %vsz{id}, label %vm{id}, label %vsloop{id}");
            let _ = writeln!(t, "vsloop{id}:\n  %vsi{id} = phi i64 [ %vsb{id}, %vs{id} ], [ %vsx{id}, %vsloop{id} ]");
            t.push_str(&copies[3].0);
            let _ = writeln!(t, "  %vsx{id} = add nuw i64 %vsi{id}, {w}\n  %vsf{id} = icmp eq i64 %vsx{id}, %vse{id}");
            let _ = writeln!(t, "  br i1 %vsf{id}, label %vsend{id}, label %vsloop{id}{}", align_loop(&mut self.decls));
            // Que otro hilo no vea el aviso de que se ha acabado antes que los datos.
            let _ = writeln!(t, "vsend{id}:\n  call void @llvm.x86.sse.sfence()\n  %vsa{id} = icmp eq i64 %vse{id}, {hi}\n  br i1 %vsa{id}, label %vexit{id}, label %vover{id}\nvm{id}:");
        }
        let _ = writeln!(t, "  br label %vloop{id}\nvloop{id}:\n  %vi{id} = phi i64 [ {lo}, %{from}{id} ], [ %vin{id}, %vloop{id} ]");
        for (j, (ty, _, _)) in accs.iter().enumerate() {
            let _ = writeln!(t, "  %vacc{id}.{j} = phi {} [ zeroinitializer, %{from}{id} ], [ {}, %vloop{id} ]", Wide::vty(ty), copies[0].1[j]);
        }
        t.push_str(&copies[0].0);
        let _ = writeln!(t, "  %vin{id} = add nuw i64 %vi{id}, {w}\n  %vfin{id} = icmp eq i64 %vin{id}, %vend{id}");
        let _ = writeln!(t, "  br i1 %vfin{id}, label %vtail{id}, label %vloop{id}{}", align_loop(&mut self.decls));
        let _ = writeln!(t, "vtail{id}:\n  %vall{id} = icmp eq i64 %vend{id}, {hi}\n  br i1 %vall{id}, label %vexit{id}, label %vover{id}");
        let _ = write!(t, "vover{id}:\n{}  br label %vexit{id}\nvexit{id}:\n", copies[1].0);
        for (j, (ty, _, _)) in accs.iter().enumerate() {
            let vt = Wide::vty(ty);
            let _ = writeln!(t, "  %vx{id}.{j} = phi {vt} [ zeroinitializer, %vtail{id} ], [ {}, %vover{id} ]", copies[1].1[j]);
        }
        for (j, (ty, _, _)) in accs.iter().enumerate() {
            let (vt, n) = (Wide::vty(ty), Wide::lanes(ty));
            self.decl(format!("declare {ty} @llvm.vector.reduce.or.v{n}{ty}({vt})"));
            let _ = writeln!(t, "  %vy{id}.{j} = or {vt} %vx{id}.{j}, {}", copies[0].1[j]);
            let _ = writeln!(t, "  %vred{id}.{j} = call {ty} @llvm.vector.reduce.or.v{n}{ty}({vt} %vy{id}.{j})");
        }
        let _ = writeln!(t, "  br label %done{k}");
        // Las `phi` de la salida reciben también lo acumulado aquí.
        let mut rest = &text[done_at..];
        t.push_str(&done);
        rest = &rest[done.len()..];
        while let Some((l, more)) = rest.split_once('\n')
            && l.contains(" = phi ")
        {
            let j = accs.iter().position(|(_, _, last)| l.contains(&format!("[ {last}, %latch{k} ]")))?;
            let _ = writeln!(t, "{l}, [ %vred{id}.{j}, %vexit{id} ]");
            rest = more;
        }
        t.push_str(rest);
        Some(t)
    }
}
