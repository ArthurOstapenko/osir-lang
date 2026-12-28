//! Productos de matrices escritos como un `par_for` cuyo elemento es un `fold` de
//! productos (`nn.Linear`, q·kᵀ, P·V): se bajan a un micronúcleo de `MR × NR` por
//! bloques, con B empaquetado en paneles (como BLIS), y el resto del cuerpo se aplica a
//! cada bloque mientras está en caché.
//!
//! El índice de salida `e` se descompone en dígitos de base mixta: cocientes y restos
//! por constantes o parámetros (`e / n`, `e - (e / n)·n`, `e >> 9`, `e & 511`). Cada
//! índice de lectura del `fold` es afín en esos dígitos y en la variable del `fold`. Los
//! dígitos que solo usa A son filas (M), los que solo usa B, columnas (N), y los que
//! usan los dos, lotes (la cabeza de la atención). La licencia `reassoc` del `fold`
//! permite sumar con FMA en otro orden (spec/numeric-semantics.md).
//! Sin ella (`ieee754`) se suma en el orden de K y con dos redondeos, como en el bucle.
//!
//! Una guarda en ejecución comprueba que la descomposición es exacta, que ningún índice
//! se sale ni desborda y que hay memoria para el panel; si no, se usa el bucle de
//! siempre, así que la semántica no cambia (docs/07 §5.71).
use super::*;
mod amx;
mod byte_rows;
mod direct;
pub(super) mod nibble;
mod shared_rows;
mod transpose;

/// Filas de A y columnas de B del micronúcleo: 12 vectores de 8 `f32` (12 registros
/// AVX2, o 24 NEON de 128 bits). En WebAssembly los navegadores reservan registros
/// vectoriales: con 4 filas no salen acumuladores a la pila.
#[inline]
pub(super) fn mr() -> u64 { if crate::arch::is_wasm32() { 4 } else { 6 } }
pub(super) const NR: u64 = 16;
/// Filas de A por bloque del núcleo de SME: dos teselas de ZA de 16 (un vector de
/// streaming de 512 bits son 16 `f32`) contra dos paneles de B.
pub(super) const SR: u64 = 32;

/// Filas de A hasta las que no compensa empaquetar B: `f32`, convertido a `f32` e `i8`;
/// después, lo mismo si el panel pasa de [`BIG_PANEL`]
/// (`benchmarks/results/2026-12-23-productos-pocas-filas.md`; `i8` en ARM64, `2026-12-26-smmla.md`).
#[inline]
fn few_rows() -> [[u64; 3]; 2] {
    if crate::arch::is_x86_64() { [[5, 5, 0], [12, 8, 0]] } else { [[3, 3, 6], [3, 3, 6]] }
}
/// Bytes de un panel que ya no se queda en la caché entre escribirlo y leerlo.
const BIG_PANEL: u64 = 4 << 20;
/// Productos por parte en los productos escalares directos: despertar a un hilo cuesta más
/// que un producto pequeño.
const DIRECT_GRAIN: u64 = 500_000;
/// Salida hasta la que los bloques escriben en ella sin franja. En Zen 2, con 16 MiB de L3,
/// gana siempre hasta 10 MiB (1,7× con K = 16) y desde 12 depende de la forma: seis filas
/// separadas que faltan en la caché frenan al núcleo, y con 16 MiB llega a perder un 25 %.
const PLACED_BYTES: u64 = 8 << 20;
/// Salida que se llena antes de aplicarle el resto del cuerpo ([`Em::gemm_sums_fit`]): cabe con
/// holgura en la L2 de los M, de 16 MiB para cuatro núcleos.
const LATE_BYTES: u64 = 1 << 20;
/// Y de cuántas en cuántas filas. Divide a `SR`.
const LATE_ROWS: u64 = 8;
/// ¿Van por bloques las sumas en orden (`ieee754`)? Medido en ARM64; en x86-64 siguen con
/// [`super::row_folds`] hasta medirlo.
#[inline]
fn ordered_gemm() -> bool { crate::arch::is_aarch64() }
/// ¿Van por columnas las pocas filas cuando las de B están seguidas ([`Em::gemm_few_across`])?
/// También medido solo en ARM64.
#[inline]
fn across_gemm() -> bool { crate::arch::is_aarch64() }
/// Lo que tarda en arrancar un producto con las sumas en orden, en productos del micronúcleo
/// ([`Em::gemm_ordered_pays`]): reservar y llamar, con un hilo; además, preparar el transpuesto si
/// las columnas de B no están seguidas; y, con varios hilos, repartir dos veces (empaquetar y
/// multiplicar).
const ORDERED_START: [u64; 3] = [1 << 12, 1 << 15, 1 << 22];
/// Con pocos hilos y ambas entradas contiguas en K, el panel se transpone en registros
/// y se reutiliza en varias teselas. Ver benchmarks/results/2026-12-26-cpu-mlp.md.
const ORDERED_CONTIGUOUS_START: u64 = 1 << 19;
/// Columnas por bloque al convertir pesos: 16 filas ocupan 8 KiB, un cuarto de una L1 de 32.
const DECODED: u64 = 128;

/// ¿Tiene esta máquina productos de enteros de 8 o 16 bits que suman a 32?
fn integer_dots() -> bool {
    if crate::arch::is_wasm32() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

/// Etapa del producto: empaquetar B en paneles de `NR` columnas, empaquetar A en paneles
/// de `SR` filas (solo SME), los bloques con el resto del cuerpo como epílogo o, con pocas
/// filas, productos escalares sin empaquetar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    PackB,
    PackA,
    Tiles,
    Direct,
}
/// Prefijo de las variables simbólicas que son la longitud de un slice.
const LEN: &str = "len ";

/// Monomio `lit · v1 · v2 ...` en variables `u64` invariantes del bucle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Mono {
    lit: u64,
    vars: Vec<String>,
}

impl Mono {
    fn lit(c: u64) -> Self {
        Mono { lit: c, vars: Vec::new() }
    }
    fn var(v: &str) -> Self {
        Mono { lit: 1, vars: vec![v.to_string()] }
    }
    fn mul(&self, o: &Mono) -> Option<Mono> {
        let mut vars = self.vars.clone();
        vars.extend(o.vars.iter().cloned());
        vars.sort();
        Some(Mono { lit: self.lit.checked_mul(o.lit)?, vars })
    }
    /// `self / o` si `o` lo divide (el literal y el multiconjunto de variables).
    fn div(&self, o: &Mono) -> Option<Mono> {
        if o.lit == 0 || !self.lit.is_multiple_of(o.lit) {
            return None;
        }
        let mut vars = self.vars.clone();
        for v in &o.vars {
            let i = vars.iter().position(|x| x == v)?;
            vars.remove(i);
        }
        Some(Mono { lit: self.lit / o.lit, vars })
    }
    fn is_one(&self) -> bool {
        self.lit == 1 && self.vars.is_empty()
    }
}

/// Suma de monomios sin ceros y sin dos con las mismas variables.
#[derive(Clone, Debug, PartialEq, Default)]
pub(super) struct Poly(Vec<Mono>);

impl Poly {
    fn mono(m: Mono) -> Poly {
        if m.lit == 0 { Poly(Vec::new()) } else { Poly(vec![m]) }
    }
    fn lit(c: u64) -> Poly {
        Poly::mono(Mono::lit(c))
    }
    pub(super) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    fn as_mono(&self) -> Option<&Mono> {
        match self.0.as_slice() {
            [m] => Some(m),
            _ => None,
        }
    }
    pub(super) fn as_lit(&self) -> Option<u64> {
        match self.0.as_slice() {
            [] => Some(0),
            [m] if m.vars.is_empty() => Some(m.lit),
            _ => None,
        }
    }
    fn add(&self, o: &Poly) -> Option<Poly> {
        let mut out = self.0.clone();
        for m in &o.0 {
            match out.iter_mut().find(|x| x.vars == m.vars) {
                Some(x) => x.lit = x.lit.checked_add(m.lit)?,
                None => out.push(m.clone()),
            }
        }
        out.retain(|m| m.lit != 0);
        Some(Poly(out))
    }
    fn mul(&self, o: &Poly) -> Option<Poly> {
        let mut acc = Poly::default();
        for a in &self.0 {
            for b in &o.0 {
                acc = acc.add(&Poly::mono(a.mul(b)?))?;
            }
        }
        Some(acc)
    }
}

/// `(e / place) mod range` (`range = None`: sin módulo).
#[derive(Clone, Debug, PartialEq)]
struct Dig {
    place: Mono,
    range: Option<Mono>,
}

/// `konst + Σ coef·átomo` sin desbordar; el átomo `None` es la variable del `fold`.
#[derive(Clone, Debug)]
struct Aff {
    terms: Vec<(Poly, Option<Dig>)>,
    konst: Poly,
}

impl Aff {
    fn konst(p: Poly) -> Aff {
        Aff { terms: Vec::new(), konst: p }
    }
    fn atom(a: Option<Dig>) -> Aff {
        Aff { terms: vec![(Poly::lit(1), a)], konst: Poly::default() }
    }
    fn as_poly(&self) -> Option<&Poly> {
        self.terms.is_empty().then_some(&self.konst)
    }
    /// El dígito, si el valor es exactamente uno (coeficiente 1, sin constante).
    fn single(&self) -> Option<&Dig> {
        match self.terms.as_slice() {
            [(c, Some(d))] if c.as_lit() == Some(1) && self.konst.is_zero() => Some(d),
            _ => None,
        }
    }
    fn add(&self, o: &Aff) -> Option<Aff> {
        let mut terms = self.terms.clone();
        for (c, a) in &o.terms {
            match terms.iter_mut().find(|(_, x)| x == a) {
                Some((x, _)) => *x = x.add(c)?,
                None => terms.push((c.clone(), a.clone())),
            }
        }
        terms.retain(|(c, _)| !c.is_zero());
        Some(Aff { terms, konst: self.konst.add(&o.konst)? })
    }
    fn scale(&self, p: &Poly) -> Option<Aff> {
        let mut terms = Vec::new();
        for (c, a) in &self.terms {
            let c = c.mul(p)?;
            if !c.is_zero() {
                terms.push((c, a.clone()));
            }
        }
        Some(Aff { terms, konst: self.konst.mul(p)? })
    }
}

fn lit_u64(e: &Expr) -> Option<u64> {
    match e {
        Expr::Lit(Literal::UInt(c), _) => Some(*c),
        _ => None,
    }
}

/// Valor de un operando: literal, valor analizado o variable invariante de fuera.
fn abs_expr(e: &Expr, env: &HashMap<String, Aff>, bound: &HashSet<String>) -> Option<Aff> {
    match e {
        Expr::Lit(Literal::UInt(c), _) => Some(Aff::konst(Poly::lit(*c))),
        Expr::Var(v) => match env.get(v) {
            Some(a) => Some(a.clone()),
            None if !bound.contains(v) => Some(Aff::konst(Poly::mono(Mono::var(v)))),
            None => None,
        },
        _ => None,
    }
}

fn div_dig(d: &Dig, s: &Mono) -> Option<Dig> {
    if s.lit == 0 {
        return None;
    }
    Some(Dig {
        place: d.place.mul(s)?,
        range: match &d.range {
            None => None,
            Some(q) => Some(q.div(s)?),
        },
    })
}

fn mod_dig(d: &Dig, s: &Mono) -> Option<Dig> {
    if s.lit == 0 {
        return None;
    }
    if let Some(q) = &d.range {
        q.div(s)?;
    }
    Some(Dig { place: d.place.clone(), range: Some(s.clone()) })
}

/// Operaciones `u64 wrap` con resultado afín en los dígitos.
fn abs_op(name: &str, sem: Option<&OpSem>, args: &[Expr], env: &HashMap<String, Aff>, bound: &HashSet<String>) -> Option<Aff> {
    if !matches!(sem, Some(OpSem::Int(IntSem::Wrap))) || !name.starts_with("u64.") {
        return None;
    }
    let a = abs_expr(args.first()?, env, bound)?;
    let b = args.get(1).map(|e| abs_expr(e, env, bound));
    let pow2 = |c: u64| (c < 64).then(|| 1u64 << c);
    match &name[4..] {
        "add" => a.add(&b??),
        "mul" => {
            let b = b??;
            match (a.as_poly(), b.as_poly()) {
                (_, Some(p)) => a.scale(p),
                (Some(p), _) => b.scale(p),
                _ => None,
            }
        }
        "shl" => a.scale(&Poly::lit(pow2(lit_u64(&args[1])?)?)),
        "sub" => {
            let b = b??;
            if b.konst.is_zero() && b.terms.is_empty() {
                return Some(a);
            }
            // a - (a / s)·s = a mod s
            let d = a.single()?;
            let [(s, Some(db))] = b.terms.as_slice() else { return None };
            let s = s.as_mono()?;
            if !b.konst.is_zero() || *db != div_dig(d, s)? {
                return None;
            }
            Some(Aff::atom(Some(mod_dig(d, s)?)))
        }
        "div" => {
            let s = b??;
            let s = s.as_poly()?.as_mono()?.clone();
            Some(Aff::atom(Some(div_dig(a.single()?, &s)?)))
        }
        "shr" => Some(Aff::atom(Some(div_dig(a.single()?, &Mono::lit(pow2(lit_u64(&args[1])?)?))?))),
        "rem" => {
            let s = b??;
            let s = s.as_poly()?.as_mono()?.clone();
            Some(Aff::atom(Some(mod_dig(a.single()?, &s)?)))
        }
        "and" => {
            let m = lit_u64(&args[1])?;
            let s = m.checked_add(1)?;
            if !s.is_power_of_two() {
                return None;
            }
            Some(Aff::atom(Some(mod_dig(a.single()?, &Mono::lit(s))?)))
        }
        _ => None,
    }
}

/// El dígito `t` si `coef` es exactamente ese dígito (coeficiente 1, los demás 0).
fn single_digit(coef: &[Poly]) -> Option<usize> {
    let mut found = None;
    for (t, c) in coef.iter().enumerate() {
        match c.as_lit() {
            Some(0) => {}
            Some(1) if found.is_none() => found = Some(t),
            _ => return None,
        }
    }
    found
}

/// Precisión de entrada/acumulación de un producto de matrices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum GemmKind {
    /// `f32 × f32 → f32` (microkernel NEON/AVX o SME `FMOPA`).
    F32,
    /// `f16 × f16 → f32` (solo SME `FMOPA.wide.nxv8f16`, 2 elementos por palabra de 32 bits).
    F16,
    /// `i8 × i8 → i32` (solo SME `SMOPA.wide.nxv16i8`, 4 elementos por palabra de 32 bits).
    I8,
}

impl GemmKind {
    fn wide(self) -> u64 {
        match self {
            GemmKind::F32 => 1,
            GemmKind::F16 => 2,
            GemmKind::I8 => 4,
        }
    }
    fn in_ty(self) -> &'static str {
        match self {
            GemmKind::F32 => "float",
            GemmKind::F16 => "half",
            GemmKind::I8 => "i8",
        }
    }
    fn in_align(self) -> u64 {
        match self {
            GemmKind::F32 => 4,
            GemmKind::F16 => 2,
            GemmKind::I8 => 1,
        }
    }
    fn acc_ty(self) -> &'static str {
        match self {
            GemmKind::F32 | GemmKind::F16 => "float",
            GemmKind::I8 => "i32",
        }
    }
    fn zero(self) -> &'static str {
        match self {
            GemmKind::F32 | GemmKind::F16 => "0.0",
            GemmKind::I8 => "0",
        }
    }
}

/// Un producto de matrices reconocido.
#[derive(Clone)]
pub(super) struct Gemm {
    pub kind: GemmKind,
    /// El `fold` y su tipo de acumulador.
    pub fold: NodeId,
    pub acc_ty: TypeExpr,
    /// Slices de A y de B, y la longitud K del `fold`.
    pub a: String,
    pub b: String,
    pub k: Expr,
    /// Posición de cada dígito fino de `e` (de menor a mayor); cada uno llega hasta el
    /// siguiente y el último, hasta `len(out)`.
    pub cuts: Vec<Mono>,
    /// Índice de A: `a_konst + Σ a_coef[t]·dígito_t + a_d·d` (igual para B).
    pub a_coef: Vec<Poly>,
    pub a_konst: Poly,
    pub a_d: Poly,
    pub b_coef: Vec<Poly>,
    pub b_konst: Poly,
    pub b_d: Poly,
    /// Dígito de las filas (solo en A) y de las columnas (solo en B).
    pub m: usize,
    pub n: usize,
    /// Nodos `u64` del cuerpo afines en los dígitos: se calculan sin dividir.
    pub fixed: Vec<(NodeId, Vec<Poly>, Poly)>,
    /// Variables de fuera que son la longitud de un slice (`%n = slice.len(s)`): `n -> s`.
    pub len_slices: HashMap<String, String>,
    /// B ya viene pre-empaquetado en formato ancho `[N/16, K/W, 16, W]` (`F16`/`I8`).
    pub packed_b_wide: bool,
    /// Los pesos se guardan en otro formato y el `fold` los convierte a `f32`: se convierten
    /// una vez, al empaquetar.
    pub decode: Option<Rc<Decode>>,
    /// Sumas `ieee754`: el micronúcleo multiplica y suma por separado y en el orden de K, así
    /// que da los mismos bits que el bucle.
    pub ordered: bool,
}

/// Conversión de un peso: nodos puros del `fold`, en orden, que parten de `b[index]`.
#[derive(Clone)]
pub(super) struct Decode {
    pub nodes: Vec<NodeId>,
    /// Variable con el índice leído y la que tiene el valor en `f32`.
    pub index: String,
    pub value: String,
}

/// Formato de los pesos que lee el transpuesto por registros ([`Em::gemm_pack_t8_kernel`]).
#[derive(Clone, Copy, PartialEq)]
enum Stored {
    F32,
    F16,
    /// Los 16 bits altos de un `f32`.
    Bf16,
}

impl Stored {
    fn ty(self) -> &'static str {
        match self {
            Stored::F32 => "float",
            Stored::F16 => "half",
            Stored::Bf16 => "i16",
        }
    }
    fn suffix(self) -> &'static str {
        match self {
            Stored::F32 => "",
            Stored::F16 => ".f16",
            Stored::Bf16 => ".bf16",
        }
    }
    /// Lee `n` pesos de `p` en `to`, ya en `f32`.
    fn load(self, to: &str, p: &str, n: usize) -> String {
        let v = |t: &str| if n == 1 { t.to_string() } else { format!("<{n} x {t}>") };
        let (raw, float, word) = (v(self.ty()), v("float"), v("i32"));
        let sixteen = if n == 1 { "16".to_string() } else { format!("<{}>", vec!["i32 16"; n].join(", ")) };
        match self {
            Stored::F32 => format!("  {to} = load {raw}, ptr {p}, align 4"),
            Stored::F16 => format!("  {to}.r = load {raw}, ptr {p}, align 2\n  {to} = fpext {raw} {to}.r to {float}"),
            Stored::Bf16 => format!(
                "  {to}.r = load {raw}, ptr {p}, align 2\n  {to}.z = zext {raw} {to}.r to {word}\n  {to}.s = shl {word} {to}.z, {sixteen}\n  {to} = bitcast {word} {to}.s to {float}"
            ),
        }
    }
}

impl Gemm {
    /// Cantidad real de lotes que quedan después de `merge_panel_digit`.
    /// Con `has_packed_b()`: 1 en 2D (`cuts.len() == 3`) o `r[3]` en 3D (`cuts.len() == 4`).
    fn packed_b_batches<'a>(&self, sz: &'a Sizes) -> &'a str {
        if self.cuts.len() == 4 {
            sz.r[3].as_str()
        } else {
            "1"
        }
    }

    /// B ya ocupa paneles `[N/NR, K, NR]` (F32), `[N/NR, K/W, NR, W]` (F16/I8), o con lote
    /// `[B, N/NR, K[/W], NR[, W]]` (`cuts.len() == 4`). Los dígitos de salida son
    /// `(columna del panel, panel, fila[, lote])`; A solo depende de la fila, lote y d.
    fn has_packed_b(&self) -> bool {
        if self.decode.is_some()
            || (self.cuts.len() != 3 && self.cuts.len() != 4)
            || self.n != 0
            || self.m != 2
            || self.cuts[1] != Mono::lit(NR)
            || !self.a_coef[1].is_zero()
            || !self.b_konst.is_zero()
            || self.b_coef[1].is_zero()
        {
            return false;
        }
        match self.kind {
            GemmKind::F32 => {
                if self.packed_b_wide || self.b_coef[0] != Poly::lit(1) || self.b_d != Poly::lit(NR) {
                    return false;
                }
            }
            GemmKind::F16 | GemmKind::I8 => {
                if !self.packed_b_wide || self.b_coef[0] != Poly::lit(self.kind.wide()) {
                    return false;
                }
            }
        }
        let k = match &self.k {
            Expr::Var(v) => Mono::var(v),
            Expr::Lit(Literal::UInt(c), _) => Mono::lit(*c),
            _ => return false,
        };
        let Some(stride) = k.mul(&Mono::lit(NR)) else {
            return false;
        };
        if self.b_coef[1] != Poly::mono(stride.clone()) {
            return false;
        }
        if self.cuts.len() == 4 {
            let Some(npan_cut) = self.cuts[2].div(&self.cuts[1]) else {
                return false;
            };
            let Some(bstride) = stride.mul(&npan_cut) else {
                return false;
            };
            if self.b_coef[3] != Poly::mono(bstride) {
                return false;
            }
        }
        true
    }

    /// Solo para Tiles y después de comprobar los límites con los índices
    /// originales. La columna lógica es panel * NR + columna del panel.
    fn merge_panel_digit(&mut self) {
        self.cuts.remove(1);
        self.a_coef.remove(1);
        self.b_coef.remove(1);
        self.m = 1;
        // Los valores que necesitan los dígitos separados se recalculan
        // desde e con las operaciones originales del epílogo.
        self.fixed.retain_mut(|(_, coef, _)| {
            if coef[0].mul(&Poly::lit(NR)).as_ref() != Some(&coef[1]) {
                return false;
            }
            coef.remove(1);
            true
        });
    }

    pub(super) fn batch(&self) -> Vec<usize> {
        (0..self.cuts.len()).filter(|t| *t != self.m && *t != self.n).collect()
    }
}

/// Coeficientes por dígito fino de un valor afín sin la variable del `fold`
/// (`None` si algún dígito no encaja en los cortes).
fn refine(a: &Aff, cuts: &[Mono]) -> Option<(Vec<Poly>, Poly, Poly)> {
    let mut coef = vec![Poly::default(); cuts.len()];
    let mut dcoef = Poly::default();
    for (c, atom) in &a.terms {
        let Some(dig) = atom else {
            dcoef = dcoef.add(c)?;
            continue;
        };
        let lo = cuts.iter().position(|x| *x == dig.place)?;
        let hi = match &dig.range {
            None => cuts.len(),
            Some(q) => {
                let top = dig.place.mul(q)?;
                if lo + 1 == cuts.len() {
                    return None;
                }
                cuts.iter().position(|x| *x == top)?
            }
        };
        if hi <= lo {
            return None;
        }
        for (t, slot) in coef.iter_mut().enumerate().take(hi).skip(lo) {
            let w = cuts[t].div(&dig.place)?;
            *slot = slot.add(&c.mul(&Poly::mono(w))?)?;
        }
    }
    Some((coef, a.konst.clone(), dcoef))
}

pub(super) fn classify(module: &Module, lp: &LoopParts) -> Option<Gemm> {
    classify_as(module, lp, false)
}

/// ¿Es la semántica de un producto por bloques? Con licencia para sumar en otro orden o, si
/// `ordered`, estricta.
fn sum_ok(sem: &FloatSem, ordered: bool) -> bool {
    if ordered { matches!(sem, FloatSem::Ieee754) } else { matches!(sem, FloatSem::Reassoc { .. } | FloatSem::Approx { .. }) }
}

fn classify_as(module: &Module, lp: &LoopParts, ordered: bool) -> Option<Gemm> {
    if lp.kind != LoopKind::For || lp.in_slice.is_some() {
        return None;
    }
    let reg = module.region(lp.body);
    let mut bound = HashSet::new();
    collect_bound_names(module, lp.body, &mut bound);
    let mut env: HashMap<String, Aff> = HashMap::new();
    env.insert(lp.idx_var.clone(), Aff::atom(Some(Dig { place: Mono::lit(1), range: None })));
    #[allow(clippy::type_complexity)]
    let mut found: Option<(NodeId, TypeExpr, Expr, Product)> = None;
    let mut affine_nodes: Vec<(NodeId, String)> = Vec::new();
    for &id in &reg.nodes {
        let node = module.node(id);
        match &node.kind {
            NodeKind::Const { lit: Literal::UInt(c), .. } if node.bindings.len() == 1 => {
                env.insert(node.bindings[0].clone(), Aff::konst(Poly::lit(*c)));
            }
            // La longitud de un slice de fuera es invariante: se calcula antes del bucle.
            NodeKind::SliceLen { slice: Expr::Var(sl) } if node.bindings.len() == 1 && !bound.contains(sl) => {
                env.insert(node.bindings[0].clone(), Aff::konst(Poly::mono(Mono::var(&format!("{LEN}{sl}")))));
            }
            NodeKind::PrimOp { name, sem, args } if node.bindings.len() == 1 => {
                if let Some(a) = abs_op(name, sem.as_ref(), args, &env, &bound)
                    && a.terms.iter().all(|(_, x)| x.is_some())
                {
                    env.insert(node.bindings[0].clone(), a);
                    affine_nodes.push((id, node.bindings[0].clone()));
                }
            }
            NodeKind::Fold { op: ReduceOp::Add, acc_ty, start, end, init, idx_var, body, .. }
                if found.is_none() && node.bindings.len() == 1 =>
            {
                let is_f32 = matches!(acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem } if sum_ok(sem, ordered))
                    && matches!(init, Expr::Lit(Literal::Float(z), _) if *z == 0.0 && z.is_sign_positive());
                let is_i32 = matches!(acc_ty, TypeExpr::Int { signed: true, width: IntWidth::W32, sem: IntSem::Wrap })
                    && matches!(init, Expr::Lit(Literal::UInt(0), _));
                if lit_u64(start) != Some(0) || (!is_f32 && (!is_i32 || ordered)) {
                    continue;
                }
                match end {
                    Expr::Lit(Literal::UInt(_), _) => {}
                    Expr::Var(v) if !bound.contains(v) => {}
                    _ => continue,
                }
                let Some(product) = fold_product(module, *body, idx_var, &env, &bound, is_i32, ordered) else { continue };
                found = Some((id, acc_ty.clone(), end.clone(), product));
            }
            _ => {}
        }
    }
    let (fold, acc_ty, k, Product { kind, a, b, ia, ib, packed_b_wide, decode }) = found?;
    // Cortes: 1, la posición de cada dígito y donde acaba.
    let mut cuts = vec![Mono::lit(1)];
    for (_, atom) in ia.terms.iter().chain(&ib.terms) {
        let Some(d) = atom else { continue };
        cuts.push(d.place.clone());
        if let Some(q) = &d.range {
            cuts.push(d.place.mul(q)?);
        }
    }
    cuts.sort_by_key(|x| (x.vars.len(), x.lit));
    cuts.dedup();
    if cuts.windows(2).any(|w| w[1].div(&w[0]).is_none_or(|q| q.is_one())) {
        return None;
    }
    let (a_coef, a_konst, a_d) = refine(&ia, &cuts)?;
    let (b_coef, b_konst, mut b_d) = refine(&ib, &cuts)?;
    if a_d.is_zero() || (!packed_b_wide && b_d.is_zero()) || (packed_b_wide && !b_d.is_zero()) {
        return None;
    }
    if packed_b_wide {
        b_d = Poly::lit(1);
    }
    let only = |x: &[Poly], y: &[Poly]| (0..cuts.len()).find(|&t| !x[t].is_zero() && y[t].is_zero());
    let m = only(&a_coef, &b_coef)?;
    let n = only(&b_coef, &a_coef)?;
    let mut fixed = Vec::new();
    for (id, name) in affine_nodes {
        if let Some((coef, konst, d)) = refine(&env[&name], &cuts)
            && d.is_zero()
        {
            fixed.push((id, coef, konst));
        }
    }
    Some(Gemm { kind, fold, acc_ty, a, b, k, cuts, a_coef, a_konst, a_d, b_coef, b_konst, b_d, m, n, fixed, len_slices: HashMap::new(), packed_b_wide, decode, ordered })
}

/// Cuerpo del `fold`: índices `u64` afines y un único producto de dos lecturas:
/// - `f32.mul<reassoc|approx>(a[ia], b[ib])` → `GemmKind::F32`
/// - `f32.mul<reassoc|approx>(cast<f32>(a[ia]), cast<f32>(b[ib]))` → `GemmKind::F16`, o `F32` si ya
///   son `f32` y solo cambia la semántica (`try_gemm`)
/// - `i32.mul<wrap>(cast<i32>(a[ia]), cast<i32>(b[ib]))` → `GemmKind::I8`
///   (`try_gemm` confirma que los tipos de los slices coinciden con `GemmKind`).
/// - `f32.mul<reassoc|approx>(a[ia], w)` con `w` convertido de `b[ib]` por nodos puros
///   (`bf16`, `f16` o `i8` a `f32`) → `GemmKind::F32` con [`Decode`]
fn fold_product(
    module: &Module,
    body: RegionId,
    d: &str,
    outer: &HashMap<String, Aff>,
    bound: &HashSet<String>,
    is_i32: bool,
    ordered: bool,
) -> Option<Product> {
    let reg = module.region(body);
    let mut env = outer.clone();
    env.insert(d.to_string(), Aff::atom(None));
    // Patrón ancho pre-empaquetado para B: base + ((d >> s) << (4 + s)) + (d & ((1 << s) - 1)).
    let mut d_shr: HashMap<String, u64> = HashMap::new();
    let mut d_and: HashMap<String, u64> = HashMap::new();
    let mut d_grp: HashMap<String, u64> = HashMap::new();
    let mut d_off: HashMap<String, u64> = HashMap::new();
    let mut base_grp: HashMap<String, (Aff, u64)> = HashMap::new();
    let mut base_and: HashMap<String, (Aff, u64)> = HashMap::new();
    let mut wide_idx: HashMap<String, (Aff, u64)> = HashMap::new();
    let mut casts: HashMap<String, (String, Expr)> = HashMap::new();
    let mut pure: HashMap<String, Converted> = HashMap::new();
    let mut product = None;
    let resolve_load = |arg: &Expr, casts: &HashMap<String, (String, Expr)>, expect_cast: bool| -> Option<(String, Expr)> {
        match arg {
            Expr::Index(x, idx) if !expect_cast => {
                let Expr::Var(s) = x.as_ref() else { return None };
                (!bound.contains(s)).then(|| (s.clone(), (**idx).clone()))
            }
            Expr::Var(v) => casts.get(v).cloned(),
            _ => None,
        }
    };
    let resolve_wide = |idx: &Expr, wide_idx: &HashMap<String, (Aff, u64)>| -> Option<(Aff, u64)> {
        match idx {
            Expr::Var(v) => wide_idx.get(v).cloned(),
            _ => None,
        }
    };
    let is_wrap_u64 = |sem: &Option<OpSem>| matches!(sem, Some(OpSem::Int(IntSem::Wrap)));
    fn var_of(e: &Expr) -> Option<&str> {
        match e {
            Expr::Var(v) => Some(v.as_str()),
            _ => None,
        }
    }
    for &id in &reg.nodes {
        let node = module.node(id);
        let [bnd] = node.bindings.as_slice() else { return None };
        let converted = if is_i32 { None } else { converted(id, node, &pure, bound) };
        if let Some(c) = &converted {
            pure.insert(bnd.clone(), c.clone());
        }
        match &node.kind {
            NodeKind::Cast { target_ty, value: Expr::Index(x, idx) } => {
                let ok_ty = if is_i32 {
                    matches!(target_ty, TypeExpr::Int { signed: true, width: IntWidth::W32, sem: IntSem::Wrap })
                } else {
                    matches!(target_ty, TypeExpr::Float { width: FloatWidth::F32, sem } if sum_ok(sem, ordered))
                };
                let Expr::Var(s) = x.as_ref() else { return None };
                if !ok_ty && converted.is_some() {
                    continue;
                }
                if !ok_ty || bound.contains(s) {
                    return None;
                }
                casts.insert(bnd.clone(), (s.clone(), (**idx).clone()));
            }
            NodeKind::PrimOp { name, sem, args } if !is_i32 && name == "f32.mul" && product.is_none() => {
                if !matches!(sem, Some(OpSem::Float(s)) if sum_ok(s, ordered)) {
                    return None;
                }
                let [ea, eb] = args.as_slice() else { return None };
                // Un factor leído tal cual y otro que se convierte.
                let sides = [(ea, eb), (eb, ea)].into_iter().find_map(|(x, w)| {
                    let (Expr::Index(..), Expr::Var(w)) = (x, w) else { return None };
                    let c = pure.get(w).filter(|c| c.float)?;
                    Some((resolve_load(x, &casts, false)?, c.clone(), w.clone()))
                });
                if let Some(((sa, ia_e), c, value)) = sides {
                    let decode = Rc::new(Decode { nodes: c.nodes, index: c.index.clone(), value });
                    let (ia, ib) = (abs_expr(&ia_e, &env, bound)?, abs_expr(&Expr::Var(c.index), &env, bound)?);
                    product = Some((bnd.clone(), Product { kind: GemmKind::F32, a: sa, b: c.slice, ia, ib, packed_b_wide: false, decode: Some(decode) }));
                    continue;
                }
                let (kind, (sa, ia_e), (sb, ib_e)) = if let (Some(a), Some(b)) = (resolve_load(ea, &casts, false), resolve_load(eb, &casts, false))
                    && matches!(ea, Expr::Index(..)) && matches!(eb, Expr::Index(..))
                {
                    (GemmKind::F32, a, b)
                } else if let (Some(a), Some(b)) = (resolve_load(ea, &casts, true), resolve_load(eb, &casts, true)) {
                    (GemmKind::F16, a, b)
                } else {
                    return None;
                };
                let ia = abs_expr(&ia_e, &env, bound)?;
                let (ib, packed_w) = if let Some(b) = abs_expr(&ib_e, &env, bound) {
                    (b, false)
                } else if kind == GemmKind::F16
                    && let Some((b, w)) = resolve_wide(&ib_e, &wide_idx)
                    && w == kind.wide()
                {
                    (b, true)
                } else {
                    return None;
                };
                product = Some((bnd.clone(), Product { kind, a: sa, b: sb, ia, ib, packed_b_wide: packed_w, decode: None }));
            }
            NodeKind::PrimOp { name, sem, args } if is_i32 && name == "i32.mul" && product.is_none() => {
                if !matches!(sem, Some(OpSem::Int(IntSem::Wrap))) {
                    return None;
                }
                let [ea, eb] = args.as_slice() else { return None };
                let (sa, ia_e) = resolve_load(ea, &casts, true)?;
                let (sb, ib_e) = resolve_load(eb, &casts, true)?;
                let ia = abs_expr(&ia_e, &env, bound)?;
                let (ib, packed_w) = if let Some(b) = abs_expr(&ib_e, &env, bound) {
                    (b, false)
                } else if let Some((b, w)) = resolve_wide(&ib_e, &wide_idx)
                    && w == GemmKind::I8.wide()
                {
                    (b, true)
                } else {
                    return None;
                };
                product = Some((bnd.clone(), Product { kind: GemmKind::I8, a: sa, b: sb, ia, ib, packed_b_wide: packed_w, decode: None }));
            }
            NodeKind::PrimOp { name, sem, args } => {
                if let Some(a) = abs_op(name, sem.as_ref(), args, &env, bound) {
                    env.insert(bnd.clone(), a);
                    continue;
                }
                if converted.is_some() {
                    continue;
                }
                // Reconoce expresiones de índice ancho pre-empaquetado de `B`.
                let recognized = match (name.as_str(), args.as_slice()) {
                    ("u64.shr", [ea, eb]) if is_wrap_u64(sem) && var_of(ea) == Some(d) => {
                        if let Some(s @ (1 | 2)) = lit_u64(eb) {
                            d_shr.insert(bnd.clone(), s);
                            true
                        } else {
                            false
                        }
                    }
                    ("u64.and", [ea, eb]) => {
                        let pair = match (var_of(ea), lit_u64(eb), var_of(eb), lit_u64(ea)) {
                            (Some(v), Some(m), _, _) if v == d => Some(m),
                            (_, _, Some(v), Some(m)) if v == d => Some(m),
                            _ => None,
                        };
                        match pair {
                            Some(1) => {
                                d_and.insert(bnd.clone(), 1);
                                true
                            }
                            Some(3) => {
                                d_and.insert(bnd.clone(), 2);
                                true
                            }
                            _ => false,
                        }
                    }
                    ("u64.shl", [ea, eb]) if is_wrap_u64(sem) => {
                        if let (Some(v), Some(sh)) = (var_of(ea), lit_u64(eb))
                            && let Some(&s) = d_shr.get(v)
                            && sh == 4 + s
                        {
                            d_grp.insert(bnd.clone(), s);
                            true
                        } else {
                            false
                        }
                    }
                    ("u64.mul", [ea, eb]) if is_wrap_u64(sem) => {
                        let pair = match (var_of(ea), lit_u64(eb), var_of(eb), lit_u64(ea)) {
                            (Some(v), Some(c), _, _) => Some((v, c)),
                            (_, _, Some(v), Some(c)) => Some((v, c)),
                            _ => None,
                        };
                        if let Some((v, c)) = pair
                            && let Some(&s) = d_shr.get(v)
                            && c == (NR << s)
                        {
                            d_grp.insert(bnd.clone(), s);
                            true
                        } else {
                            false
                        }
                    }
                    ("u64.add", [ea, eb]) if is_wrap_u64(sem) => {
                        let va = var_of(ea);
                        let vb = var_of(eb);
                        let mut ok = false;
                        // grp + and
                        if let (Some(x), Some(y)) = (va, vb) {
                            if let (Some(&s1), Some(&s2)) = (d_grp.get(x), d_and.get(y))
                                && s1 == s2
                            {
                                d_off.insert(bnd.clone(), s1);
                                ok = true;
                            } else if let (Some(&s1), Some(&s2)) = (d_and.get(x), d_grp.get(y))
                                && s1 == s2
                            {
                                d_off.insert(bnd.clone(), s1);
                                ok = true;
                            }
                        }
                        // base + off (or commuted)
                        if !ok {
                            for (be, oe) in [(ea, eb), (eb, ea)] {
                                if let Some(ov) = var_of(oe)
                                    && let Some(&s) = d_off.get(ov)
                                    && let Some(base) = abs_expr(be, &env, bound)
                                    && base.terms.iter().all(|(_, t)| t.is_some())
                                {
                                    wide_idx.insert(bnd.clone(), (base, 1u64 << s));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                        // base + grp (or commuted)
                        if !ok {
                            for (be, ge) in [(ea, eb), (eb, ea)] {
                                if let Some(gv) = var_of(ge)
                                    && let Some(&s) = d_grp.get(gv)
                                    && let Some(base) = abs_expr(be, &env, bound)
                                    && base.terms.iter().all(|(_, t)| t.is_some())
                                {
                                    base_grp.insert(bnd.clone(), (base, s));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                        // base + and (or commuted)
                        if !ok {
                            for (be, ae) in [(ea, eb), (eb, ea)] {
                                if let Some(av) = var_of(ae)
                                    && let Some(&s) = d_and.get(av)
                                    && let Some(base) = abs_expr(be, &env, bound)
                                    && base.terms.iter().all(|(_, t)| t.is_some())
                                {
                                    base_and.insert(bnd.clone(), (base, s));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                        // (base + grp) + and (or commuted)
                        if !ok {
                            for (bge, ae) in [(ea, eb), (eb, ea)] {
                                if let (Some(bgv), Some(av)) = (var_of(bge), var_of(ae))
                                    && let Some((base, s1)) = base_grp.get(bgv)
                                    && let Some(&s2) = d_and.get(av)
                                    && *s1 == s2
                                {
                                    wide_idx.insert(bnd.clone(), (base.clone(), 1u64 << *s1));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                        // (base + and) + grp (or commuted)
                        if !ok {
                            for (bae, ge) in [(ea, eb), (eb, ea)] {
                                if let (Some(bav), Some(gv)) = (var_of(bae), var_of(ge))
                                    && let Some((base, s1)) = base_and.get(bav)
                                    && let Some(&s2) = d_grp.get(gv)
                                    && *s1 == s2
                                {
                                    wide_idx.insert(bnd.clone(), (base.clone(), 1u64 << *s1));
                                    ok = true;
                                    break;
                                }
                            }
                        }
                        ok
                    }
                    _ => false,
                };
                if !recognized {
                    return None;
                }
            }
            _ if converted.is_some() => {}
            _ => return None,
        }
    }
    let (m, product) = product?;
    match terminator_exprs(&reg.term).as_slice() {
        [Expr::Var(y)] if *y == m => Some(product),
        _ => None,
    }
}

/// Producto encontrado en un `fold`: los dos factores y sus índices.
struct Product {
    kind: GemmKind,
    a: String,
    b: String,
    ia: Aff,
    ib: Aff,
    packed_b_wide: bool,
    decode: Option<Rc<Decode>>,
}

/// Valor que solo depende de `slice[index]` y de literales.
#[derive(Clone)]
struct Converted {
    slice: String,
    index: String,
    nodes: Vec<NodeId>,
    /// Es un `f32`.
    float: bool,
}

/// ¿Es `node` un paso puro, sin fallos posibles, de la conversión de un peso?
fn converted(id: NodeId, node: &Node, pure: &HashMap<String, Converted>, bound: &HashSet<String>) -> Option<Converted> {
    let (args, ty) = match &node.kind {
        NodeKind::Cast { target_ty, value } => (std::slice::from_ref(value), Some(target_ty)),
        NodeKind::PrimOp { name, args, sem } => {
            let op = name.split_once('.')?.1;
            let safe = match sem {
                Some(OpSem::Float(_)) => matches!(op, "from_bits" | "add" | "sub" | "mul"),
                Some(OpSem::Int(IntSem::Wrap)) => matches!(op, "shl" | "shr" | "add" | "sub" | "mul"),
                None => matches!(op, "from_bits" | "and" | "or" | "xor"),
                _ => false,
            };
            if !safe {
                return None;
            }
            (args.as_slice(), None)
        }
        _ => return None,
    };
    let float = match (ty, &node.kind) {
        (Some(TypeExpr::Float { width, .. }), _) => *width == FloatWidth::F32,
        (Some(TypeExpr::Int { sem: IntSem::Wrap, .. }), _) => false,
        (None, NodeKind::PrimOp { name, .. }) => name.starts_with("f32."),
        _ => return None,
    };
    let mut from: Option<Converted> = None;
    for a in args {
        let next = match a {
            Expr::Lit(..) => continue,
            Expr::Var(v) => pure.get(v)?.clone(),
            Expr::Index(s, i) => match (&**s, &**i) {
                (Expr::Var(s), Expr::Var(i)) if !bound.contains(s) => Converted { slice: s.clone(), index: i.clone(), nodes: Vec::new(), float: false },
                _ => return None,
            },
            _ => return None,
        };
        match &mut from {
            None => from = Some(next),
            Some(f) if f.slice == next.slice && f.index == next.index => {
                for n in next.nodes {
                    if !f.nodes.contains(&n) {
                        f.nodes.push(n);
                    }
                }
                f.nodes.sort_by_key(|n| n.0);
            }
            Some(_) => return None,
        }
    }
    let mut c = from?;
    c.nodes.push(id);
    c.float = float;
    Some(c)
}

/// Registros del epílogo de una franja ([`Em::gemm_epilogue`]).
/// Franja de una unidad de bloques: `mc` filas desde `mlo` (`span` válidas) de los
/// paneles `p0..p1`; `obase` es el desplazamiento del lote en la salida.
struct Strip<'a> {
    /// `None`: las sumas ya están en la salida y se transforman en su sitio.
    strip: Option<&'a str>,
    mc: u64,
    mlo: &'a str,
    span: &'a str,
    p0: &'a str,
    p1: &'a str,
    obase: &'a str,
    /// Lo que ya está en la salida, si el núcleo ha escrito en ella.
    placed: Option<&'a Placed>,
}

/// Paneles que el núcleo escribe en la salida sin pasar por la franja.
struct Placed {
    /// Hasta qué panel (sin incluirlo), y qué filas: `0..rows`, o todas.
    to: String,
    rows: Option<String>,
    /// Primer panel con algo que copiar de la franja.
    left: String,
    /// Dirección del elemento (primera fila de la unidad, columna cero) y paso entre filas.
    out: String,
    stride: String,
}

struct Epilogue<'a> {
    strip: Option<&'a str>,
    /// Primera fila de la franja que falta por copiar.
    from: &'a str,
    plm: &'a str,
    mlo: &'a str,
    span: &'a str,
    n0: &'a str,
    cols: &'a str,
    obase: &'a str,
}

/// Sufijo de LLVM del vector escalable `vt`.
fn p_suffix(vt: &str) -> String {
    let (n, t) = vt.trim_start_matches("<vscale x ").trim_end_matches('>').split_once(" x ").expect("scalable vector");
    format!("nxv{n}{}", match t { "float" => "f32", "half" => "f16", t => t })
}

/// Resultado de [`Em::gemm_guard`].
#[derive(Clone)]
pub(super) struct GemmGuard {
    pub ok: String,
    pub sz: Sizes,
    pub bytes: String,
    pub units_p: String,
    pub units_t: String,
    pub sme: Option<(String, String)>,
}

/// Tamaños de un producto, en registros.
#[derive(Clone)]
pub(super) struct Sizes {
    /// Posición y número de valores de cada dígito fino.
    pub c: Vec<String>,
    pub r: Vec<String>,
    pub k: String,
    pub npan: String,
    pub nbeta: String,
    pub nmb: String,
    pub npg: String,
}

impl Em<'_> {
    pub(super) fn gemm_mono(&mut self, b: &mut Body, m: &Mono, ovf: &mut Option<Vec<String>>) -> LResult<String> {
        let mut acc = m.lit.to_string();
        for v in &m.vars {
            let r = match (v.strip_prefix(LEN), b.vals.get(v)) {
                (Some(sl), _) => self.slice_of(b, &Expr::Var(sl.to_string()))?.len.clone(),
                (None, Some(V::S(r, _))) => r.clone(),
                _ => return Err(self.err(format!("gemm: `{v}` is not an integer"))),
            };
            acc = self.gemm_mul(b, &acc, &r, ovf);
        }
        Ok(acc)
    }

    pub(super) fn gemm_mul(&mut self, b: &mut Body, x: &str, y: &str, ovf: &mut Option<Vec<String>>) -> String {
        if x == "1" {
            return y.to_string();
        }
        if y == "1" {
            return x.to_string();
        }
        match ovf {
            Some(flags) => {
                self.decl("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)".into());
                let (t, r, f) = (self.tmp("gm"), self.tmp("gmv"), self.tmp("gmo"));
                emit(b, format!("{t} = call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {x}, i64 {y})"));
                emit(b, format!("{r} = extractvalue {{ i64, i1 }} {t}, 0"));
                emit(b, format!("{f} = extractvalue {{ i64, i1 }} {t}, 1"));
                flags.push(f);
                r
            }
            None => {
                let r = self.tmp("gm");
                emit(b, format!("{r} = mul i64 {x}, {y}"));
                r
            }
        }
    }

    pub(super) fn gemm_add(&mut self, b: &mut Body, x: &str, y: &str, ovf: &mut Option<Vec<String>>) -> String {
        if x == "0" {
            return y.to_string();
        }
        if y == "0" {
            return x.to_string();
        }
        match ovf {
            Some(flags) => {
                self.decl("declare { i64, i1 } @llvm.uadd.with.overflow.i64(i64, i64)".into());
                let (t, r, f) = (self.tmp("ga"), self.tmp("gav"), self.tmp("gao"));
                emit(b, format!("{t} = call {{ i64, i1 }} @llvm.uadd.with.overflow.i64(i64 {x}, i64 {y})"));
                emit(b, format!("{r} = extractvalue {{ i64, i1 }} {t}, 0"));
                emit(b, format!("{f} = extractvalue {{ i64, i1 }} {t}, 1"));
                flags.push(f);
                r
            }
            None => {
                let r = self.tmp("ga");
                emit(b, format!("{r} = add i64 {x}, {y}"));
                r
            }
        }
    }

    pub(super) fn gemm_poly(&mut self, b: &mut Body, p: &Poly, ovf: &mut Option<Vec<String>>) -> LResult<String> {
        let mut acc = "0".to_string();
        for m in &p.0 {
            let r = self.gemm_mono(b, m, ovf)?;
            acc = self.gemm_add(b, &acc, &r, ovf);
        }
        Ok(acc)
    }

    /// `konst + Σ coef[t]·v[t]` sobre los dígitos con valor (sin comprobar
    /// desbordamientos): con solo los de lote, el desplazamiento de la unidad.
    pub(super) fn gemm_affine(&mut self, b: &mut Body, coef: &[Poly], konst: &Poly, v: &[Option<String>]) -> LResult<String> {
        let mut acc = self.gemm_poly(b, konst, &mut None)?;
        for (c, x) in coef.iter().zip(v) {
            let Some(x) = x else { continue };
            if c.is_zero() {
                continue;
            }
            let cr = self.gemm_poly(b, c, &mut None)?;
            let t = self.gemm_mul(b, &cr, x, &mut None);
            acc = self.gemm_add(b, &acc, &t, &mut None);
        }
        Ok(acc)
    }

    pub(super) fn umin(&mut self, b: &mut Body, x: &str, y: &str) -> String {
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let r = self.tmp("gmin");
        emit(b, format!("{r} = call i64 @llvm.umin.i64(i64 {x}, i64 {y})"));
        r
    }

    pub(super) fn ceil_div(&mut self, b: &mut Body, x: &str, d: u64) -> String {
        let (t, r) = (self.tmp("gcd"), self.tmp("gcq"));
        emit(b, format!("{t} = add i64 {x}, {}", d - 1));
        emit(b, format!("{r} = udiv i64 {t}, {d}"));
        r
    }

    /// Bloque de filas, grupo de paneles y lote de la unidad `u`. Con `skip` se evita la
    /// división por 1.
    fn gemm_unit_digits(&mut self, kb: &mut Body, sz: &Sizes, u: &str, skip: bool) -> [String; 3] {
        let (mb, rest) = self.gemm_split(kb, u, &sz.nmb, skip);
        let (pgi, beta) = self.gemm_split(kb, &rest, &sz.npg, skip);
        [mb, pgi, beta]
    }

    /// `(x % n, x / n)`. En un producto pequeño `n` suele ser 1, y en Zen 2 la división de 64 bits
    /// por un divisor que no se conoce al compilar tarda más que el salto que la evita (`skip`).
    /// No sirve si los bucles del producto van en la misma función: LLVM deja entonces las
    /// direcciones en la pila, unas 60 instrucciones más por cada cuatro salidas, y un producto
    /// de dos filas cuesta hasta un 52 % más en Zen 2 y un 29 % en el M4.
    fn gemm_split(&mut self, b: &mut Body, x: &str, n: &str, skip: bool) -> (String, String) {
        let [r, q] = ["gsr", "gsq"].map(|n| self.tmp(n));
        if !skip || !crate::arch::is_x86_64() || n.parse::<u64>().is_ok() {
            emit(b, format!("{r} = urem i64 {x}, {n}"));
            emit(b, format!("{q} = udiv i64 {x}, {n}"));
            return (r, q);
        }
        let [one, r0, q0] = ["gso", "gsr", "gsq"].map(|n| self.tmp(n));
        let (l_div, l_done) = (self.lbl("gsdiv"), self.lbl("gsdone"));
        emit(b, format!("{one} = icmp eq i64 {n}, 1"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {one}, label %{l_done}, label %{l_div}"));
        block(b, &l_div);
        emit(b, format!("{r0} = urem i64 {x}, {n}"));
        emit(b, format!("{q0} = udiv i64 {x}, {n}"));
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        emit(b, format!("{r} = phi i64 [ 0, %{pre} ], [ {r0}, %{l_div} ]"));
        emit(b, format!("{q} = phi i64 [ {x}, %{pre} ], [ {q0}, %{l_div} ]"));
        (r, q)
    }

    /// ¿Va con SME? Las sumas en orden, no: `FMOPA` redondea una vez el producto y la suma.
    pub(super) fn gemm_with_sme(&self, g: &Gemm) -> bool {
        self.plan.gemm_sme && !g.ordered
    }

    /// `(mc, kc, pg)` del plan: `mc` múltiplo de `MR`, todos al menos 1.
    pub(super) fn gemm_tune(&self, sme: bool) -> (u64, u64, u64) {
        let [mc, kc, pg] = self.gemm_block;
        if sme {
            // Con SME, bloques de `SR` filas y K entera en ZA (sin tramos).
            return (mc.clamp(1, 6016).div_ceil(SR) * SR, kc.max(1), pg.max(1));
        }
        let m = mr();
        (mc.clamp(m, 6000) / m * m, kc.max(1), pg.max(1))
    }

    /// Tamaños del producto. Con `ovf` también va comprobando desbordamientos; el
    /// último dígito se divide entre una posición que puede ser 0 (la guarda lo ve).
    pub(super) fn gemm_sizes(&mut self, b: &mut Body, lp: &LoopParts, g: &Gemm, ovf: &mut Option<Vec<String>>) -> LResult<Sizes> {
        let total = self.slice_of(b, &lp.out_slice)?.len.clone();
        let (k, _) = self.eval_scalar(b, &g.k, Some(&TypeExpr::u64_wrap()))?;
        let mut c = Vec::new();
        for m in &g.cuts {
            c.push(self.gemm_mono(b, m, ovf)?);
        }
        let mut r = Vec::new();
        for (t, ct) in c.iter().enumerate() {
            if t + 1 < g.cuts.len() {
                let q = g.cuts[t + 1].div(&g.cuts[t]).expect("divisible cuts");
                r.push(self.gemm_mono(b, &q, &mut None)?);
            } else {
                let top = ct.clone();
                let (z, d, q) = (self.tmp("gz"), self.tmp("gd"), self.tmp("gtop"));
                emit(b, format!("{z} = icmp eq i64 {top}, 0"));
                emit(b, format!("{d} = select i1 {z}, i64 1, i64 {top}"));
                emit(b, format!("{q} = udiv i64 {total}, {d}"));
                r.push(q);
            }
        }
        let (mc, _, pg) = self.gemm_tune(self.gemm_with_sme(g));
        let npan = self.ceil_div(b, &r[g.n], NR);
        let nmb = self.ceil_div(b, &r[g.m], mc);
        let npg = self.ceil_div(b, &npan, pg);
        let mut nbeta = "1".to_string();
        for t in g.batch() {
            nbeta = self.gemm_mul(b, &nbeta, &r[t].clone(), ovf);
        }
        Ok(Sizes { c, r, k, npan, nbeta, nmb, npg })
    }

    /// Valores de los dígitos de lote de la unidad `beta` (de menor a mayor).
    pub(super) fn gemm_batch_digits(&mut self, b: &mut Body, g: &Gemm, sz: &Sizes, beta: &str) -> Vec<Option<String>> {
        let mut v = vec![None; g.cuts.len()];
        let mut rest = beta.to_string();
        let batch = g.batch();
        for (j, &t) in batch.iter().enumerate() {
            if j + 1 == batch.len() {
                v[t] = Some(rest.clone());
            } else {
                let (x, q) = (self.tmp("gbd"), self.tmp("gbq"));
                emit(b, format!("{x} = urem i64 {rest}, {}", sz.r[t]));
                emit(b, format!("{q} = udiv i64 {rest}, {}", sz.r[t]));
                v[t] = Some(x);
                rest = q;
            }
        }
        v
    }

    pub(super) fn slice_ptr(&mut self, b: &mut Body, name: &str) -> LResult<(String, String)> {
        let sv = self.slice_of(b, &Expr::Var(name.to_string()))?;
        match &sv.mem {
            Mem::Scalar(p) => Ok((p.clone(), sv.len.clone())),
            _ => Err(self.err("gemm: operand is not a scalar slice")),
        }
    }

    /// Guarda del producto: descomposición exacta, sin desbordar y dentro de A y de B.
    /// También los bytes del panel de B, las unidades de cada etapa y, con `sme`, las de
    /// A empaquetada y sus bytes.
    pub(super) fn gemm_guard(&mut self, b: &mut Body, lp: &LoopParts, g: &Gemm, sme: bool) -> LResult<GemmGuard> {
        let mut ovf = Some(Vec::new());
        let sz = self.gemm_sizes(b, lp, g, &mut ovf)?;
        let total = self.slice_of(b, &lp.out_slice)?.len.clone();
        let top = sz.c.last().expect("cuts").clone();
        let mut conds = Vec::new();
        let (nz, rem, exact, ne, kz) = (self.tmp("gnz"), self.tmp("grem"), self.tmp("gex"), self.tmp("gne"), self.tmp("gk"));
        emit(b, format!("{nz} = icmp ne i64 {top}, 0"));
        let d = self.tmp("gdv");
        emit(b, format!("{d} = select i1 {nz}, i64 {top}, i64 1"));
        emit(b, format!("{rem} = urem i64 {total}, {d}"));
        emit(b, format!("{exact} = icmp eq i64 {rem}, 0"));
        emit(b, format!("{ne} = icmp ne i64 {total}, 0"));
        emit(b, format!("{kz} = icmp ne i64 {}, 0", sz.k));
        conds.extend([nz, exact, ne, kz]);
        let k_grp = if g.kind == GemmKind::F32 { sz.k.clone() } else { self.ceil_div(b, &sz.k.clone(), g.kind.wide()) };
        let is_pb = g.has_packed_b();
        let real_nbeta = if is_pb { g.packed_b_batches(&sz).to_string() } else { sz.nbeta.clone() };
        if g.packed_b_wide {
            let wmask = self.tmp("gwm");
            let wzero = self.tmp("gwz");
            emit(b, format!("{wmask} = and i64 {}, {}", sz.k, g.kind.wide() - 1));
            emit(b, format!("{wzero} = icmp eq i64 {wmask}, 0"));
            conds.push(wzero);
        }
        let km1 = self.tmp("gkm");
        emit(b, format!("{km1} = sub i64 {}, 1", sz.k));
        for (idx_op, (coef, konst, dk, name)) in [
            (g.a_coef.clone(), g.a_konst.clone(), g.a_d.clone(), g.a.clone()),
            (g.b_coef.clone(), g.b_konst.clone(), g.b_d.clone(), g.b.clone()),
        ]
        .into_iter()
        .enumerate()
        {
            if idx_op == 1 && g.packed_b_wide {
                let npan_b = sz.r[1].clone();
                let bp_cnt = self.gemm_mul(b, &real_nbeta, &npan_b, &mut ovf);
                let bp_k = self.gemm_mul(b, &bp_cnt, &sz.k, &mut ovf);
                let bp_tot = self.gemm_mul(b, &bp_k, &NR.to_string(), &mut ovf);
                let (_, len) = self.slice_ptr(b, &name)?;
                let inb = self.tmp("gin");
                emit(b, format!("{inb} = icmp ule i64 {bp_tot}, {len}"));
                conds.push(inb);
                continue;
            }
            let mut acc = self.gemm_poly(b, &konst, &mut ovf)?;
            for (t, cpoly) in coef.iter().enumerate() {
                if cpoly.is_zero() {
                    continue;
                }
                let cr = self.gemm_poly(b, cpoly, &mut ovf)?;
                let rm = self.tmp("grm");
                emit(b, format!("{rm} = sub i64 {}, 1", sz.r[t]));
                let p = self.gemm_mul(b, &cr, &rm, &mut ovf);
                acc = self.gemm_add(b, &acc, &p, &mut ovf);
            }
            let dr = self.gemm_poly(b, &dk, &mut ovf)?;
            let p = self.gemm_mul(b, &dr, &km1, &mut ovf);
            acc = self.gemm_add(b, &acc, &p, &mut ovf);
            let (_, len) = self.slice_ptr(b, &name)?;
            let inb = self.tmp("gin");
            emit(b, format!("{inb} = icmp ult i64 {acc}, {len}"));
            conds.push(inb);
        }
        // Bytes del panel: nbeta · npan · ⌈K/wide⌉ · NR · 4.
        let pb = self.gemm_mul(b, &sz.nbeta.clone(), &sz.npan.clone(), &mut ovf);
        let pb = self.gemm_mul(b, &pb, &k_grp, &mut ovf);
        let bytes = self.gemm_mul(b, &pb, &(NR * 4).to_string(), &mut ovf);
        let units_t = self.gemm_mul(b, &sz.nbeta.clone(), &sz.nmb.clone(), &mut ovf);
        let units_t = self.gemm_mul(b, &units_t, &sz.npg.clone(), &mut ovf);
        let units_p = self.gemm_mul(b, &sz.nbeta.clone(), &sz.npan.clone(), &mut ovf);
        // Con SME, A en paneles de `SR` filas: real_nbeta · ⌈M/SR⌉ · ⌈K/wide⌉ · SR · 4 bytes.
        let sme = sme.then(|| {
            let nap = self.ceil_div(b, &sz.r[g.m].clone(), SR);
            let units_a = if is_pb && g.cuts.len() == 3 {
                nap
            } else {
                self.gemm_mul(b, &real_nbeta, &nap, &mut ovf)
            };
            let ab = self.gemm_mul(b, &units_a, &k_grp, &mut ovf);
            let abytes = self.gemm_mul(b, &ab, &(SR * 4).to_string(), &mut ovf);
            (units_a, abytes)
        });
        let mut ok = self.tmp("gok");
        emit(b, format!("{ok} = icmp eq i1 true, true"));
        for f in ovf.take().unwrap_or_default() {
            let (nf, a) = (self.tmp("gnf"), self.tmp("gok"));
            emit(b, format!("{nf} = xor i1 {f}, true"));
            emit(b, format!("{a} = and i1 {ok}, {nf}"));
            ok = a;
        }
        for c in conds {
            let a = self.tmp("gok");
            emit(b, format!("{a} = and i1 {ok}, {c}"));
            ok = a;
        }
        Ok(GemmGuard { ok, sz, bytes, units_p, units_t, sme })
    }

    /// Los bloques leen A y B mientras ya se han escrito otros elementos: la salida tiene
    /// que ser un parámetro `noalias` (o un `slice.sub` suyo) o un buffer de `region.alloc`
    /// (o un `slice.sub` suyo) sin solapamiento con ninguna lectura del cuerpo.
    fn gemm_out_private(&self, b: &Body, lp: &LoopParts) -> bool {
        let Expr::Var(out) = &lp.out_slice else { return false };
        self.slice_private_to_loop(b, lp, out)
            && matches!(b.vals.get(out), Some(V::Slice(s)) if s.atomic.is_none() && matches!(s.mem, Mem::Scalar(_)))
    }

    /// Intenta bajar el `par_for` como producto de matrices. `false`: no es uno.
    pub(super) fn try_gemm(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<bool> {
        let ordered = || classify_as(self.module, lp, true).filter(|g| ordered_gemm() && g.kind == GemmKind::F32);
        let Some(mut g) = classify(self.module, lp).or_else(ordered) else { return Ok(false) };
        if crate::layout::civic::verify_cpu_gemm_tile(mr(), NR, g.kind.wide(), g.ordered).is_none() {
            return Ok(false);
        }
        // Los pliegues de más irían elemento a elemento en el epílogo; por filas, a la vez.
        let folds = self.module.region(lp.body).nodes.iter().filter(|&&n| matches!(self.module.node(n).kind, NodeKind::Fold { .. })).count();
        if g.ordered && folds > 1 {
            return Ok(false);
        }
        g.len_slices = b.len_of.clone();
        // Dos lecturas de `f32` convertidas a la semántica de la suma: la conversión no cambia el valor.
        let is_f32 = |x: &String| matches!(b.vals.get(x), Some(V::Slice(s)) if matches!(s.elem, TypeExpr::Float { width: FloatWidth::F32, .. }));
        if g.kind == GemmKind::F16 && !g.packed_b_wide && is_f32(&g.a) && is_f32(&g.b) {
            g.kind = GemmKind::F32;
        }
        let op_ok = |v: Option<&V>, raw: bool| {
            let Some(V::Slice(s)) = v else { return false };
            if s.atomic.is_some() || !matches!(s.mem, Mem::Scalar(_)) {
                return false;
            }
            if raw {
                return true;
            }
            match g.kind {
                GemmKind::F32 => matches!(s.elem, TypeExpr::Float { width: FloatWidth::F32, .. }),
                GemmKind::F16 => matches!(s.elem, TypeExpr::Float { width: FloatWidth::F16, .. }),
                GemmKind::I8 => matches!(s.elem, TypeExpr::Int { signed: true, width: IntWidth::W8, .. }),
            }
        };
        let out_name = match &lp.out_slice {
            Expr::Var(v) => v.as_str(),
            _ => return Ok(false),
        };
        let out_ok = self.gemm_out_private(b, lp);
        if !op_ok(b.vals.get(&g.a), false) || !op_ok(b.vals.get(&g.b), g.decode.is_some()) || !out_ok || self.loop_reads_out(lp) {
            return Ok(false);
        }
        // Los productos solo se hacen en la CPU. Los que hay que convertir ganan más con el
        // bucle de siempre, que se reparte con la GPU.
        if self.plan.dynamic_devices && g.decode.is_some() {
            return Ok(false);
        }
        let rows = g.a_d.as_lit() == Some(1) && g.b_d.as_lit() == Some(1) && !g.has_packed_b();
        let direct = rows && !g.ordered && (g.kind == GemmKind::F32 || (g.kind == GemmKind::I8 && integer_dots()));
        // Sin SME, los enteros van siempre en directo: los bloques no tendrían menos productos.
        let only_direct = g.kind != GemmKind::F32 && !self.plan.gemm_sme;
        if only_direct {
            if crate::arch::is_x86_linux() && g.kind == GemmKind::I8 && self.try_amx(b, lp, &g, out_name)? {
                return Ok(true);
            }
            if !direct || self.plan.dynamic_devices {
                return Ok(false);
            }
        }
        let mut gd = self.gemm_guard(b, lp, &g, self.gemm_with_sme(&g))?;
        // En medio de un lote, la GPU tendría que acabar lo encolado y esperar a la CPU. Si el bucle tiene código de GPU, sigue en ella,
        // y una fila da los mismos bits vaya sola o con otras (docs/07 §5.266).
        if self.plan.dynamic_devices && self.device_fits(b, lp) {
            self.decl("declare i32 @osir_rt_en_lote()".into());
            let [lote, fuera, ok] = ["glote", "gfuera", "gok"].map(|n| self.tmp(n));
            emit(b, format!("{lote} = call i32 @osir_rt_en_lote()"));
            emit(b, format!("{fuera} = icmp eq i32 {lote}, 0"));
            emit(b, format!("{ok} = and i1 {}, {fuera}", gd.ok));
            gd.ok = ok;
        }
        // Con las columnas de B seguidas, las pocas filas van por columnas y sin copiar nada.
        let across = across_gemm() && !g.ordered && g.kind == GemmKind::F32 && g.decode.is_none() && !g.has_packed_b() && g.cuts.len() == 2 && g.n == 0 && g.b_coef[0].as_lit() == Some(1);
        if across {
            let few = self.gemm_few_across(b, &g, &gd.sz);
            let ok = self.tmp("gok");
            emit(b, format!("{ok} = select i1 {few}, i1 false, i1 {}", gd.ok));
            gd.ok = ok;
        }
        if g.ordered && !g.has_packed_b() {
            let pays = self.gemm_ordered_pays(b, &g, &gd.sz);
            let ok = self.tmp("gok");
            emit(b, format!("{ok} = and i1 {}, {pays}", gd.ok));
            gd.ok = ok;
        }
        let (l_go, l_alt, l_join) = (self.lbl("gemm"), self.lbl("gemm_alt"), self.lbl("gemm_end"));
        emit(b, format!("br i1 {}, label %{l_go}, label %{l_alt}", gd.ok));
        block(b, &l_go);
        // Con pocas filas de A, empaquetar B (y convertirlo) cuesta más que el producto. Si las
        // filas de A y de B son contiguas en d, van productos escalares de cuatro en cuatro.
        if direct {
            let (l_few, l_many) = (self.lbl("gemm_few"), if only_direct { l_alt.clone() } else { self.lbl("gemm_many") });
            if only_direct {
                emit(b, format!("br label %{l_few}"));
            } else {
                let [big, most, few] = ["gbig", "gmost", "gfew"].map(|n| self.tmp(n));
                emit(b, format!("{big} = icmp ugt i64 {}, {BIG_PANEL}", gd.bytes));
                let of = if g.kind == GemmKind::I8 { 2 } else { g.decode.is_some() as usize };
                let fr = few_rows();
                emit(b, format!("{most} = select i1 {big}, i64 {}, i64 {}", fr[1][of], fr[0][of]));
                emit(b, format!("{few} = icmp ule i64 {}, {most}", gd.sz.r[g.m]));
                emit(b, format!("br i1 {few}, label %{l_few}, label %{l_many}"));
            }
            block(b, &l_few);
            let grain = if self.plan.cpu_threads > 1 {
                let (_, _, pg) = self.gemm_tune(self.gemm_with_sme(&g));
                let w = self.gemm_mul(b, &gd.sz.k, &gd.sz.r[g.m], &mut None);
                let w = self.gemm_mul(b, &w, &(pg * NR).to_string(), &mut None);
                let (q, n) = (self.tmp("ngr"), self.tmp("ngrain"));
                emit(b, format!("{q} = udiv i64 {DIRECT_GRAIN}, {w}"));
                emit(b, format!("{n} = add i64 {q}, 1"));
                Some(n)
            } else {
                None
            };
            let direct = Kernel::Gemm { lp: lp.clone(), g: Rc::new(g.clone()), stage: Stage::Direct, bp: "null".into(), ap: None };
            let done = self.outline_full(b, direct, &gd.units_t, None, grain, None)?.is_some();
            emit(b, format!("br label %{}", if done { &l_join } else { &l_many }));
            if !only_direct {
                block(b, &l_many);
            }
        }
        // The panel digit counts NR columns. Compare panel counts directly,
        // without multiplying an untrusted runtime dimension or narrowing it.
        if !only_direct {
            let packed = g.has_packed_b();
            let cols = &gd.sz.r[if packed { 1 } else { g.n }];
            for (&(k, n), &tile) in &self.plan.gemm_shapes {
                if tile == self.gemm_block || (packed && !(n as u64).is_multiple_of(NR)) {
                    continue;
                }
                let count = if packed { n as u64 / NR } else { n as u64 };
                let (ks, ns, hit) = (self.tmp("gk_eq"), self.tmp("gn_eq"), self.tmp("gshape"));
                emit(b, format!("{ks} = icmp eq i64 {}, {k}", gd.sz.k));
                emit(b, format!("{ns} = icmp eq i64 {cols}, {count}"));
                emit(b, format!("{hit} = and i1 {ks}, {ns}"));
                let (local, next) = (self.lbl("gemm_shape"), self.lbl("gemm_next"));
                emit(b, format!("br i1 {hit}, label %{local}, label %{next}"));
                block(b, &local);
                self.gemm_block = tile;
                // Only the number of tile units changes. All extents are positive,
                // and their product is the already validated output length.
                let (mc, _, pg) = self.gemm_tune(self.gemm_with_sme(&g));
                let mut selected = gd.clone();
                let sz = &mut selected.sz;
                sz.nmb = self.ceil_div(b, &sz.r[g.m], mc);
                if !packed {
                    sz.npg = self.ceil_div(b, &sz.npan, pg);
                    let units = self.gemm_mul(b, &sz.nbeta, &sz.nmb, &mut None);
                    selected.units_t = self.gemm_mul(b, &units, &sz.npg, &mut None);
                }
                self.emit_guarded_gemm(b, lp, g.clone(), selected, &l_alt, &l_join)?;
                self.gemm_block = self.plan.gemm_block;
                block(b, &next);
            }
            self.emit_guarded_gemm(b, lp, g, gd, &l_alt, &l_join)?;
        }
        block(b, &l_alt);
        let saved = b.vals.clone();
        self.across = across;
        let done = self.gen_loop_maybe_parallel(b, lp);
        self.across = false;
        done?;
        b.vals = saved;
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        Ok(true)
    }

    /// Un valor `u64` o `i1` con el que se decide el camino de un producto. Con tamaños que
    /// desborden, solo cambia el camino elegido.
    fn gemm_op(&mut self, b: &mut Body, text: String) -> String {
        let r = self.tmp("gpay");
        emit(b, format!("{r} = {text}"));
        r
    }

    /// Grupos de columnas seguidas que calcula [`super::row_folds`] en cada fila: de 32 en 32 y,
    /// lo que sobra, 16, 8, 4 y de una en una. Todos tardan lo mismo, porque lo que espera es la
    /// suma anterior. Con menos de ocho columnas va el bucle de siempre, que `thin` valora.
    fn gemm_column_groups(&mut self, b: &mut Body, cols: &str, thin: &str) -> String {
        self.decl("declare i64 @llvm.ctpop.i64(i64)".into());
        let halves = self.gemm_op(b, format!("and i64 {cols}, 28"));
        let halves = self.gemm_op(b, format!("call i64 @llvm.ctpop.i64(i64 {halves})"));
        let whole = self.gemm_op(b, format!("lshr i64 {cols}, 5"));
        let single = self.gemm_op(b, format!("and i64 {cols}, 3"));
        let groups = self.gemm_op(b, format!("add i64 {halves}, {whole}"));
        let groups = self.gemm_op(b, format!("add i64 {groups}, {single}"));
        let few = self.gemm_op(b, format!("icmp ult i64 {cols}, 8"));
        self.gemm_op(b, format!("select i1 {few}, i64 {thin}, i64 {groups}"))
    }

    /// ¿Compensan los bloques con las sumas en orden? Por filas ([`super::row_folds`]) no se
    /// copia nada. En productos del micronúcleo, que siempre calcula `NR` columnas:
    /// - con las columnas de B seguidas, un grupo de 32 ([`Self::gemm_column_groups`]) son 32; los
    ///   demás, 20 o menos si K es pequeña y se solapan; y empaquetar un peso, 3. Desde 256 KiB
    ///   de pesos y 8 filas, siempre: por filas se recorren enteros cada vez;
    /// - si no, hay que transponer: dos por columna, cinco veces más las que no llenan un
    ///   registro (tres si K es pequeña) o si son menos de ocho, y empaquetar, 2.
    ///
    /// (`benchmarks/results/2026-12-24-productos-estrictos.md`).
    fn gemm_ordered_pays(&mut self, b: &mut Body, g: &Gemm, sz: &Sizes) -> String {
        let (rows, cols) = (&sz.r[g.m], &sz.r[g.n]);
        let across = g.b_coef[g.n].as_lit() == Some(1) && g.decode.is_none();
        let by_rows = if across {
            let groups = self.gemm_column_groups(b, cols, cols);
            let whole = self.gemm_op(b, format!("lshr i64 {cols}, 5"));
            let small = self.gemm_op(b, format!("sub i64 {groups}, {whole}"));
            let each = self.gemm_op(b, format!("lshr i64 {}, 3", sz.k));
            let each = self.umin(b, &each, "20");
            let small = self.gemm_op(b, format!("mul i64 {small}, {each}"));
            let whole = self.gemm_op(b, format!("shl i64 {whole}, 5"));
            self.gemm_op(b, format!("add i64 {whole}, {small}"))
        } else {
            let rest = self.gemm_op(b, format!("and i64 {cols}, 3"));
            let thin = self.gemm_op(b, format!("icmp ult i64 {cols}, 8"));
            let slow = self.gemm_op(b, format!("select i1 {thin}, i64 {cols}, i64 {rest}"));
            let long = self.gemm_op(b, format!("icmp uge i64 {}, 128", sz.k));
            let extra = self.gemm_op(b, format!("select i1 {long}, i64 2, i64 1"));
            let slow = self.gemm_op(b, format!("shl i64 {slow}, {extra}"));
            let by_rows = self.gemm_op(b, format!("add i64 {cols}, {slow}"));
            self.gemm_op(b, format!("shl i64 {by_rows}, 1"))
        };
        let wide = self.gemm_op(b, format!("mul i64 {}, {NR}", sz.npan));
        let saved = self.gemm_op(b, format!("sub i64 {by_rows}, {wide}"));
        let saved = self.gemm_op(b, format!("mul i64 {rows}, {saved}"));
        let packed = self.gemm_op(b, format!("mul i64 {wide}, {}", if across { 3 } else { 2 }));
        let saved = self.gemm_op(b, format!("sub i64 {saved}, {packed}"));
        let deep = self.gemm_op(b, format!("mul i64 {}, {}", sz.k, sz.nbeta));
        let saved = self.gemm_op(b, format!("mul i64 {saved}, {deep}"));
        let start = ORDERED_START[if self.plan.cpu_threads > 1 { 2 } else { usize::from(!across) }];
        let start = if (2..=4).contains(&self.plan.cpu_threads)
            && g.cuts.len() == 2 && g.a_d.as_lit() == Some(1) && g.b_d.as_lit() == Some(1) && !across
        {
            // Con pocas filas o paneles el reparto sigue dominando. Las formas pequeñas
            // y las que no amortizan el empaquetado conservan el producto por filas.
            let tall = self.gemm_op(b, format!("icmp uge i64 {rows}, 32"));
            let wide = self.gemm_op(b, format!("icmp uge i64 {cols}, 64"));
            let full = self.gemm_op(b, format!("and i1 {tall}, {wide}"));
            self.gemm_op(b, format!("select i1 {full}, i64 {ORDERED_CONTIGUOUS_START}, i64 {start}"))
        } else {
            start.to_string()
        };
        let pays = self.gemm_op(b, format!("icmp sgt i64 {saved}, {start}"));
        if !across {
            return pays;
        }
        let size = self.gemm_op(b, format!("mul i64 {cols}, {}", sz.k));
        let big = self.gemm_op(b, format!("icmp uge i64 {size}, 65536"));
        let many = self.gemm_op(b, format!("icmp uge i64 {rows}, 8"));
        let far = self.gemm_op(b, format!("and i1 {big}, {many}"));
        self.gemm_op(b, format!("or i1 {pays}, {far}"))
    }

    /// ¿Son tan pocas filas que compensa no empaquetar B? Con sus columnas seguidas van por
    /// grupos ([`Self::gemm_column_groups`]). La unidad es un paso de K en uno, y va todo por 16:
    /// - con SME, arrancar son 1.400 y empaquetar 16 columnas, uno; las filas casi no cuentan;
    /// - con NEON, 40 y uno, y cada cuatro filas cuestan como volver a empaquetar.
    ///
    /// Si los pesos no caben en la caché, recorrerlos otra vez cuesta más que la copia: solo una
    /// fila (`benchmarks/results/2026-12-24-productos-estrictos.md`).
    fn gemm_few_across(&mut self, b: &mut Body, g: &Gemm, sz: &Sizes) -> String {
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        let sme = self.gemm_with_sme(g);
        let (rows, cols, k) = (&sz.r[g.m], &sz.r[g.n], &sz.k);
        let thin = self.gemm_op(b, format!("call i64 @llvm.umax.i64(i64 {cols}, i64 2)"));
        let groups = self.gemm_column_groups(b, cols, &thin);
        let steps = self.gemm_op(b, format!("mul i64 {rows}, {k}"));
        let steps = self.gemm_op(b, format!("mul i64 {steps}, {groups}"));
        let steps = self.gemm_op(b, format!("shl i64 {steps}, 4"));
        let strip = if sme { 2 * NR } else { NR };
        let full = self.gemm_op(b, format!("add i64 {cols}, {}", strip - 1));
        let full = self.gemm_op(b, format!("and i64 {full}, -{strip}"));
        let copied = self.gemm_op(b, format!("mul i64 {full}, {k}"));
        let blocks = if sme {
            self.gemm_op(b, format!("add i64 {copied}, 22400"))
        } else {
            let tiles = self.gemm_op(b, format!("mul i64 {copied}, {rows}"));
            let tiles = self.gemm_op(b, format!("lshr i64 {tiles}, 2"));
            let sum = self.gemm_op(b, format!("add i64 {copied}, {tiles}"));
            self.gemm_op(b, format!("add i64 {sum}, 640"))
        };
        let cheap = self.gemm_op(b, format!("icmp ule i64 {steps}, {blocks}"));
        let size = self.gemm_op(b, format!("mul i64 {cols}, {k}"));
        let near = self.gemm_op(b, format!("icmp ult i64 {size}, {}", if sme { 1 << 20 } else { 1 << 16 }));
        let one = self.gemm_op(b, format!("icmp eq i64 {rows}, 1"));
        let once = self.gemm_op(b, format!("or i1 {near}, {one}"));
        self.gemm_op(b, format!("and i1 {cheap}, {once}"))
    }

    fn emit_guarded_gemm(&mut self, b: &mut Body, lp: &LoopParts, mut g: Gemm, gd: GemmGuard,
                         l_alt: &str, l_join: &str) -> LResult<()> {
        let (bytes, units_p, units_t, sme) = (gd.bytes, gd.units_p, gd.units_t, gd.sme);
        if g.has_packed_b() {
            let (bp, _) = self.slice_ptr(b, &g.b)?;
            // La guarda ya comprobó nbeta * nmb * paneles, que acota nbeta * nmb * grupos.
            let groups = self.ceil_div(b, &gd.sz.r[1], self.gemm_tune(self.gemm_with_sme(&g)).2);
            let u0 = self.gemm_mul(b, &gd.sz.nmb, &groups, &mut None);
            let units = if g.cuts.len() == 4 {
                self.gemm_mul(b, g.packed_b_batches(&gd.sz), &u0, &mut None)
            } else {
                u0
            };
            g.merge_panel_digit();
            let g = Rc::new(g);
            let grain = (self.plan.cpu_threads > 1).then(|| "1".to_string());
            if let Some((units_a, abytes)) = &sme {
                let (alloc_fn, free_fn) = self.pack_fns();
                let (ap, anull, l_arun) = (self.tmp("gap"), self.tmp("ganull"), self.lbl("gemm_arun"));
                emit(b, format!("{ap} = call noalias ptr {alloc_fn}(i64 {abytes})"));
                emit(b, format!("{anull} = icmp eq ptr {ap}, null"));
                emit(b, format!("br i1 {anull}, label %{l_alt}, label %{l_arun}"));
                block(b, &l_arun);
                let stages = [
                    (Kernel::Gemm { lp: lp.clone(), g: g.clone(), stage: Stage::PackA, bp: bp.clone(), ap: Some(ap.clone()) }, units_a.clone()),
                    (Kernel::Gemm { lp: lp.clone(), g: g.clone(), stage: Stage::Tiles, bp: bp.clone(), ap: Some(ap.clone()) }, units),
                ];
                let mut outlined = true;
                for (k, u) in stages {
                    if outlined && self.outline_full(b, k, &u, None, grain.clone(), None)?.is_none() {
                        outlined = false;
                    }
                }
                emit(b, format!("call void {free_fn}(ptr {ap})"));
                if !outlined {
                    let saved = b.vals.clone();
                    self.gen_loop_maybe_parallel(b, lp)?;
                    b.vals = saved;
                }
                emit(b, format!("br label %{l_join}"));
            } else {
                let tiles = Kernel::Gemm { lp: lp.clone(), g, stage: Stage::Tiles, bp, ap: None };
                if self.outline_full(b, tiles, &units, None, grain, None)?.is_some() {
                    emit(b, format!("br label %{l_join}"));
                } else {
                    emit(b, format!("br label %{l_alt}"));
                }
            }
            return Ok(());
        }
        let g = Rc::new(g);
        let (alloc_fn, free_fn) = self.pack_fns();
        let bp = self.tmp("gbp");
        emit(b, format!("{bp} = call noalias ptr {alloc_fn}(i64 {bytes})"));
        let (isnull, l_run) = (self.tmp("gnull"), self.lbl("gemm_run"));
        emit(b, format!("{isnull} = icmp eq ptr {bp}, null"));
        emit(b, format!("br i1 {isnull}, label %{l_alt}, label %{l_run}"));
        block(b, &l_run);
        let ap = match &sme {
            Some((_, abytes)) => {
                let (ap, anull, l_arun) = (self.tmp("gap"), self.tmp("ganull"), self.lbl("gemm_arun"));
                let l_afail = self.lbl("gemm_afail");
                emit(b, format!("{ap} = call noalias ptr {alloc_fn}(i64 {abytes})"));
                emit(b, format!("{anull} = icmp eq ptr {ap}, null"));
                emit(b, format!("br i1 {anull}, label %{l_afail}, label %{l_arun}"));
                block(b, &l_afail);
                emit(b, format!("call void {free_fn}(ptr {bp})"));
                emit(b, format!("br label %{l_alt}"));
                block(b, &l_arun);
                Some(ap)
            }
            None => None,
        };
        let grain = (self.plan.cpu_threads > 1).then(|| "1".to_string());
        let kern = |stage| Kernel::Gemm { lp: lp.clone(), g: g.clone(), stage, bp: bp.clone(), ap: ap.clone() };
        let mut stages = vec![(kern(Stage::PackB), units_p.clone())];
        if let Some((units_a, _)) = &sme {
            stages.push((kern(Stage::PackA), units_a.clone()));
        }
        stages.push((kern(Stage::Tiles), units_t.clone()));
        // Si el cuerpo no se puede extraer (valores que no viajan en el contexto), el
        // bucle de siempre: los empaquetados no escriben nada que se lea después.
        let mut outlined = true;
        for (k, units) in stages {
            if outlined && self.outline_full(b, k, &units, None, grain.clone(), None)?.is_none() {
                outlined = false;
            }
        }
        if !outlined {
            let saved = b.vals.clone();
            self.gen_loop_maybe_parallel(b, lp)?;
            b.vals = saved;
        }
        if let Some(ap) = &ap {
            emit(b, format!("call void {free_fn}(ptr {ap})"));
        }
        emit(b, format!("call void {free_fn}(ptr {bp})"));
        emit(b, format!("br label %{l_join}"));
        Ok(())
    }

    /// Kernel de empaquetado: unidades `beta·npan + p`. Panel `p` del lote `beta`:
    /// `bp[(u·K + d)·NR + s] = B[boff + (p·NR + s)·bn + d·bd]`, ceros fuera de N.
    pub(super) fn gemm_pack_body(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm) -> LResult<()> {
        let sz = self.gemm_sizes(kb, lp, g, &mut None)?;
        let (bptr, _) = self.slice_ptr(kb, &g.b)?;
        let bn = self.gemm_poly(kb, &g.b_coef[g.n], &mut None)?;
        let bd = self.gemm_poly(kb, &g.b_d, &mut None)?;
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], lp.body);
        let u = f.iv.clone();
        let (p, beta) = (self.tmp("gp"), self.tmp("gbeta"));
        emit(kb, format!("{p} = urem i64 {u}, {}", sz.npan));
        emit(kb, format!("{beta} = udiv i64 {u}, {}", sz.npan));
        let v = self.gemm_batch_digits(kb, g, &sz, &beta);
        let boff = self.gemm_affine(kb, &g.b_coef, &g.b_konst, &v)?;
        if g.kind != GemmKind::F32 {
            let n0 = self.tmp("gn0");
            emit(kb, format!("{n0} = mul i64 {p}, {NR}"));
            self.gemm_pack_panel_wide(kb, lp, g.kind, &bptr, &boff, &bn, &bd, &sz.r[g.n], &sz.k, &n0, "%bp", &u, NR)?;
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        if let Some(decode) = &g.decode
            && g.b_d.as_lit() == Some(1)
        {
            self.gemm_pack_decoded(kb, lp, g, &sz, decode, (&p, &u), (&boff, &bn))?;
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        if g.b_d.as_lit() == Some(1) {
            // Filas de B contiguas en d (`nn.Linear`, kᵀ en las puntuaciones): se transponen
            // por bloques, en ZA o en registros (copia, mismos bits).
            let (n0, nb, o, src, rows0, uk, ukn, dst) =
                (self.tmp("gn0"), self.tmp("gnb"), self.tmp("go"), self.tmp("gsrc"), self.tmp("grw"), self.tmp("guk"), self.tmp("gukn"), self.tmp("gdst"));
            emit(kb, format!("{n0} = mul i64 {p}, {NR}"));
            emit(kb, format!("{nb} = mul i64 {n0}, {bn}"));
            emit(kb, format!("{o} = add i64 {boff}, {nb}"));
            emit(kb, format!("{src} = getelementptr inbounds float, ptr {bptr}, i64 {o}"));
            emit(kb, format!("{rows0} = sub i64 {}, {n0}", sz.r[g.n]));
            let rows = self.umin(kb, &rows0, &NR.to_string());
            emit(kb, format!("{uk} = mul i64 {u}, {}", sz.k));
            emit(kb, format!("{ukn} = mul i64 {uk}, {NR}"));
            emit(kb, format!("{dst} = getelementptr inbounds float, ptr %bp, i64 {ukn}"));
            let tk = self.gemm_transpose_kernel(NR);
            emit(kb, format!("call void @{tk}(ptr {src}, i64 {bn}, i64 {rows}, i64 {}, ptr {dst}, i64 {NR})", sz.k));
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        let (dst0, n0) = (self.tmp("gdst"), self.tmp("gn0"));
        let uk = self.tmp("guk");
        emit(kb, format!("{uk} = mul i64 {u}, {}", sz.k));
        let ukn = self.tmp("gukn");
        emit(kb, format!("{ukn} = mul i64 {uk}, {NR}"));
        emit(kb, format!("{dst0} = getelementptr inbounds float, ptr %bp, i64 {ukn}"));
        emit(kb, format!("{n0} = mul i64 {p}, {NR}"));
        if g.b_coef[g.n].as_lit() == Some(1) && g.decode.is_none() {
            // Columnas de B contiguas en N (p. ej. V[j*768 + h*64 + d] en atención):
            // copia 16 floats contiguos por fila de K sin transposición.
            let (end_n, full, l_full, l_part, l_done) =
                (self.tmp("gen"), self.tmp("gfl"), self.lbl("gcpf"), self.lbl("gcpp"), self.lbl("gcpd"));
            emit(kb, format!("{end_n} = add i64 {n0}, {NR}"));
            emit(kb, format!("{full} = icmp ule i64 {end_n}, {}", sz.r[g.n]));
            emit(kb, format!("br i1 {full}, label %{l_full}, label %{l_part}"));
            block(kb, &l_full);
            let fd = self.loop_begin(kb, "0", &sz.k, "i64", false, &[], &[], lp.body);
            let (db, r0, src_row, o, dst_row) = (self.tmp("gdb"), self.tmp("gr0"), self.tmp("gsr"), self.tmp("go"), self.tmp("gdr"));
            emit(kb, format!("{db} = mul i64 {}, {bd}", fd.iv));
            emit(kb, format!("{r0} = add i64 {boff}, {db}"));
            let r1 = self.tmp("gr1");
            emit(kb, format!("{r1} = add i64 {r0}, {n0}"));
            emit(kb, format!("{src_row} = getelementptr inbounds float, ptr {bptr}, i64 {r1}"));
            emit(kb, format!("{o} = mul i64 {}, {NR}", fd.iv));
            emit(kb, format!("{dst_row} = getelementptr inbounds float, ptr {dst0}, i64 {o}"));
            let fs = self.loop_begin(kb, "0", &NR.to_string(), "i64", false, &[], &[], lp.body);
            let (sp, dp, x) = (self.tmp("gsp"), self.tmp("gdp"), self.tmp("gx"));
            emit(kb, format!("{sp} = getelementptr inbounds float, ptr {src_row}, i64 {}", fs.iv));
            emit(kb, format!("{x} = load float, ptr {sp}, align 4"));
            emit(kb, format!("{dp} = getelementptr inbounds float, ptr {dst_row}, i64 {}", fs.iv));
            emit(kb, format!("store float {x}, ptr {dp}, align 4"));
            self.loop_end(kb, fs, &[]);
            self.loop_end(kb, fd, &[]);
            emit(kb, format!("br label %{l_done}"));
            block(kb, &l_part);
            let fd = self.loop_begin(kb, "0", &sz.k, "i64", false, &[], &[], lp.body);
            let (db, r0, o) = (self.tmp("gdb"), self.tmp("gr0"), self.tmp("go"));
            emit(kb, format!("{db} = mul i64 {}, {bd}", fd.iv));
            emit(kb, format!("{r0} = add i64 {boff}, {db}"));
            emit(kb, format!("{o} = mul i64 {}, {NR}", fd.iv));
            let fs = self.loop_begin(kb, "0", &NR.to_string(), "i64", false, &[], &[], lp.body);
            let (n, valid, ix, ixs, src, x, sel, os, dst) = (
                self.tmp("gn"), self.tmp("gval"), self.tmp("gix"), self.tmp("gixs"),
                self.tmp("gsrc"), self.tmp("gx"), self.tmp("gsel"), self.tmp("gos"), self.tmp("gdp"),
            );
            emit(kb, format!("{n} = add i64 {n0}, {}", fs.iv));
            emit(kb, format!("{valid} = icmp ult i64 {n}, {}", sz.r[g.n]));
            emit(kb, format!("{ix} = add i64 {r0}, {n}"));
            emit(kb, format!("{ixs} = select i1 {valid}, i64 {ix}, i64 {boff}"));
            emit(kb, format!("{src} = getelementptr inbounds float, ptr {bptr}, i64 {ixs}"));
            emit(kb, format!("{x} = load float, ptr {src}, align 4"));
            emit(kb, format!("{sel} = select i1 {valid}, float {x}, float 0.0"));
            emit(kb, format!("{os} = add i64 {o}, {}", fs.iv));
            emit(kb, format!("{dst} = getelementptr inbounds float, ptr {dst0}, i64 {os}"));
            emit(kb, format!("store float {sel}, ptr {dst}, align 4"));
            self.loop_end(kb, fs, &[]);
            self.loop_end(kb, fd, &[]);
            emit(kb, format!("br label %{l_done}"));
            block(kb, &l_done);
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        // s fuera y d dentro: con d contiguo en B se lee seguido.
        let fs = self.loop_begin(kb, "0", &NR.to_string(), "i64", false, &[], &[], lp.body);
        let n = self.tmp("gn");
        emit(kb, format!("{n} = add i64 {n0}, {}", fs.iv));
        let valid = self.tmp("gval");
        emit(kb, format!("{valid} = icmp ult i64 {n}, {}", sz.r[g.n]));
        let nb = self.tmp("gnb");
        emit(kb, format!("{nb} = mul i64 {n}, {bn}"));
        let row = self.tmp("grow");
        emit(kb, format!("{row} = add i64 {boff}, {nb}"));
        let fd = self.loop_begin(kb, "0", &sz.k, "i64", false, &[], &[], lp.body);
        let (db, ix, src, x, sel) = (self.tmp("gdb"), self.tmp("gix"), self.tmp("gsrc"), self.tmp("gx"), self.tmp("gsel"));
        emit(kb, format!("{db} = mul i64 {}, {bd}", fd.iv));
        emit(kb, format!("{ix} = add i64 {row}, {db}"));
        // Fuera de N se lee la fila 0 del lote (siempre dentro) y se guarda un cero.
        let ixs = self.tmp("gixs");
        emit(kb, format!("{ixs} = select i1 {valid}, i64 {ix}, i64 {boff}"));
        let x = if let Some(decode) = &g.decode {
            self.gemm_decode(kb, g, decode, &ixs)?
        } else {
            emit(kb, format!("{src} = getelementptr inbounds float, ptr {bptr}, i64 {ixs}"));
            emit(kb, format!("{x} = load float, ptr {src}, align 4"));
            x
        };
        emit(kb, format!("{sel} = select i1 {valid}, float {x}, float 0.0"));
        let (o, dst) = (self.tmp("go"), self.tmp("gdp"));
        emit(kb, format!("{o} = mul i64 {}, {NR}", fd.iv));
        let os = self.tmp("gos");
        emit(kb, format!("{os} = add i64 {o}, {}", fs.iv));
        emit(kb, format!("{dst} = getelementptr inbounds float, ptr {dst0}, i64 {os}"));
        emit(kb, format!("store float {sel}, ptr {dst}, align 4"));
        self.loop_end(kb, fd, &[]);
        self.loop_end(kb, fs, &[]);
        self.loop_end(kb, f, &[]);
        Ok(())
    }

    /// El peso `b[ix]` convertido a `f32`; `ix` ya está dentro de B.
    fn gemm_decode(&mut self, kb: &mut Body, g: &Gemm, decode: &Decode, ix: &str) -> LResult<String> {
        let name = self.slice_of(kb, &Expr::Var(g.b.clone()))?.name.clone();
        kb.proven.insert((name, ix.to_string()));
        kb.vals.insert(decode.index.clone(), V::S(ix.to_string(), TypeExpr::u64_wrap()));
        for &id in &decode.nodes {
            let node = self.module.node(id);
            let v = self.gen_node(kb, node)?;
            kb.vals.insert(node.bindings[0].clone(), v.into_iter().next().expect("un valor"));
        }
        Ok(self.eval_scalar(kb, &Expr::Var(decode.value.clone()), None)?.0)
    }

    /// Convierte `rows` filas de B por las columnas `d0..d0 + cols`, contiguas en d, y las
    /// deja seguidas en `tmp`, separadas [`DECODED`]. `row0` es el índice de la primera.
    #[allow(clippy::too_many_arguments)]
    fn gemm_decode_block(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, decode: &Decode, tmp: &str, (row0, bn, rows): (&str, &str, &str), (d0, cols): (&str, &str)) -> LResult<()> {
        let fs = self.loop_begin(kb, "0", rows, "i64", false, &[], &[], lp.body);
        let [nb, row, at, line] = ["gnb", "grow", "gat", "gline"].map(|n| self.tmp(n));
        emit(kb, format!("{nb} = mul i64 {}, {bn}", fs.iv));
        emit(kb, format!("{row} = add i64 {row0}, {nb}"));
        emit(kb, format!("{at} = add i64 {row}, {d0}"));
        emit(kb, format!("{line} = mul i64 {}, {DECODED}", fs.iv));
        let fd = self.loop_begin(kb, "0", cols, "i64", false, &[], &[], lp.body);
        let [ix, os, out] = ["gix", "gos", "gdp"].map(|n| self.tmp(n));
        emit(kb, format!("{ix} = add i64 {at}, {}", fd.iv));
        let x = self.gemm_decode(kb, g, decode, &ix)?;
        emit(kb, format!("{os} = add i64 {line}, {}", fd.iv));
        emit(kb, format!("{out} = getelementptr inbounds float, ptr {tmp}, i64 {os}"));
        emit(kb, format!("store float {x}, ptr {out}, align 4"));
        self.loop_end(kb, fd, &[]);
        self.loop_end(kb, fs, &[]);
        Ok(())
    }

    /// Conversión que el transpuesto por registros sabe hacer al cargar.
    fn gemm_stored(&self, decode: &Decode, elem: &TypeExpr) -> Option<Stored> {
        let nodes: Vec<&NodeKind> = decode.nodes.iter().map(|&id| &self.module.node(id).kind).collect();
        let u32_wrap = |t: &TypeExpr| matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W32, .. });
        match (elem, nodes.as_slice()) {
            (TypeExpr::Float { width: FloatWidth::F16, .. }, [NodeKind::Cast { target_ty: TypeExpr::Float { width: FloatWidth::F32, .. }, value: Expr::Index(..) }]) => Some(Stored::F16),
            (
                TypeExpr::Int { signed: false, width: IntWidth::W16, .. },
                [NodeKind::Cast { target_ty, value: Expr::Index(..) }, NodeKind::PrimOp { name: shl, args, .. }, NodeKind::PrimOp { name: bits, .. }],
            ) if u32_wrap(target_ty) && shl == "u32.shl" && bits == "f32.from_bits" && args.get(1).and_then(lit_u64) == Some(16) => Some(Stored::Bf16),
            _ => None,
        }
    }

    /// Panel `p` de B convertido a `f32`, con las filas contiguas en d: cada bloque de
    /// columnas se convierte en la pila, seguido, y se transpone como los demás.
    #[allow(clippy::too_many_arguments)]
    fn gemm_pack_decoded(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, decode: &Decode, (p, u): (&str, &str), (boff, bn): (&str, &str)) -> LResult<()> {
        let [n0, rows0, uk, ukn, dst, nb, row0] = ["gn0", "grw", "guk", "gukn", "gdst", "gnb", "grow"].map(|n| self.tmp(n));
        emit(kb, format!("{n0} = mul i64 {p}, {NR}"));
        emit(kb, format!("{rows0} = sub i64 {}, {n0}", sz.r[g.n]));
        let rows = self.umin(kb, &rows0, &NR.to_string());
        emit(kb, format!("{uk} = mul i64 {u}, {}", sz.k));
        emit(kb, format!("{ukn} = mul i64 {uk}, {NR}"));
        emit(kb, format!("{dst} = getelementptr inbounds float, ptr %bp, i64 {ukn}"));
        emit(kb, format!("{nb} = mul i64 {n0}, {bn}"));
        emit(kb, format!("{row0} = add i64 {boff}, {nb}"));
        let weights = self.slice_of(kb, &Expr::Var(g.b.clone()))?;
        let l_end = self.lbl("gdend");
        if let (Some(stored), Mem::Scalar(mem)) = (self.gemm_stored(decode, &weights.elem), &weights.mem) {
            // Se convierte al cargar cada registro: nada pasa por la pila. En x86, las 16 filas
            // no caben a la vez en la L1 si van separadas un múltiplo de 4 KiB (todas caen en
            // el mismo conjunto): entonces se convierten de una en una.
            let (l_load, l_rows) = (self.lbl("gdload"), self.lbl("gdrows"));
            let far = crate::arch::is_x86_64();
            if far {
                let [low, same] = ["gsl", "gss"].map(|n| self.tmp(n));
                emit(kb, format!("{low} = and i64 {bn}, 2047"));
                emit(kb, format!("{same} = icmp eq i64 {low}, 0"));
                emit(kb, format!("br i1 {same}, label %{l_rows}, label %{l_load}"));
                block(kb, &l_load);
            }
            let src = self.tmp("gsrc");
            emit(kb, format!("{src} = getelementptr inbounds {}, ptr {mem}, i64 {row0}", stored.ty()));
            let tk = Self::gemm_pack_t8_kernel(&mut self.decls, NR, stored);
            emit(kb, format!("call void @{tk}(ptr {src}, i64 {bn}, i64 {rows}, i64 {}, ptr {dst}, i64 {NR})", sz.k));
            if !far {
                return Ok(());
            }
            emit(kb, format!("br label %{l_end}"));
            block(kb, &l_rows);
        }
        let tmp = self.tmp("gdec");
        let _ = writeln!(kb.entry_allocas, "  {tmp} = alloca [{} x float], align 32", NR * DECODED);
        let blocks = self.ceil_div(kb, &sz.k.clone(), DECODED);
        let fb = self.loop_begin(kb, "0", &blocks, "i64", false, &[], &[], lp.body);
        let [d0, left, o, to] = ["gd0", "gleft", "go", "gto"].map(|n| self.tmp(n));
        emit(kb, format!("{d0} = mul i64 {}, {DECODED}", fb.iv));
        emit(kb, format!("{left} = sub i64 {}, {d0}", sz.k));
        let cols = self.umin(kb, &left, &DECODED.to_string());
        self.gemm_decode_block(kb, lp, g, decode, &tmp, (&row0, bn, &rows), (&d0, &cols))?;
        emit(kb, format!("{o} = mul i64 {d0}, {NR}"));
        emit(kb, format!("{to} = getelementptr inbounds float, ptr {dst}, i64 {o}"));
        // Siempre en registros: la unidad SME lee mal lo que el núcleo acaba de escribir en
        // la pila (en el M4, ocho veces más lento).
        let tk = Self::gemm_pack_t8_kernel(&mut self.decls, NR, Stored::F32);
        emit(kb, format!("call void @{tk}(ptr {tmp}, i64 {DECODED}, i64 {rows}, i64 {cols}, ptr {to}, i64 {NR})"));
        self.loop_end(kb, fb, &[]);
        emit(kb, format!("br label %{l_end}"));
        block(kb, &l_end);
        Ok(())
    }

    /// Pocas filas: cada panel de 16 columnas sale de productos escalares sobre las filas de
    /// B. Las unidades y el resto del cuerpo son los de [`Self::gemm_tiles_body`].
    pub(super) fn gemm_direct_body(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm) -> LResult<()> {
        let sz = self.gemm_sizes(kb, lp, g, &mut None)?;
        let sme = self.gemm_with_sme(g);
        let strip = self.gemm_strip_alloca(kb, sme);
        let (mc, _, pg) = self.gemm_tune(sme);
        let (aptr, _) = self.slice_ptr(kb, &g.a)?;
        let am = self.gemm_poly(kb, &g.a_coef[g.m], &mut None)?;
        let bn = self.gemm_poly(kb, &g.b_coef[g.n], &mut None)?;
        let out_sv = self.slice_of(kb, &lp.out_slice)?;
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], lp.body);
        let u = f.iv.clone();
        let [mb, pgi, beta] = self.gemm_unit_digits(kb, &sz, &u, false);
        let [mlo, mhi0, span, p0, p1x] = ["gmlo", "gmhi", "gspan", "gp0", "gp1"].map(|n| self.tmp(n));
        let mut v = self.gemm_batch_digits(kb, g, &sz, &beta);
        let aoff = self.gemm_affine(kb, &g.a_coef, &g.a_konst, &v)?;
        let boff = self.gemm_affine(kb, &g.b_coef, &g.b_konst, &v)?;
        let mut obase = "0".to_string();
        for t in g.batch() {
            let x = v[t].clone().expect("batch digit");
            let p = self.gemm_mul(kb, &sz.c[t].clone(), &x, &mut None);
            obase = self.gemm_add(kb, &obase, &p, &mut None);
        }
        emit(kb, format!("{mlo} = mul i64 {mb}, {mc}"));
        emit(kb, format!("{mhi0} = add i64 {mlo}, {mc}"));
        let mhi = self.umin(kb, &mhi0, &sz.r[g.m].clone());
        emit(kb, format!("{span} = sub i64 {mhi}, {mlo}"));
        emit(kb, format!("{p0} = mul i64 {pgi}, {pg}"));
        emit(kb, format!("{p1x} = add i64 {p0}, {pg}"));
        let p1 = self.umin(kb, &p1x, &sz.npan.clone());
        let placed = if self.gemm_stores_sum(g, lp, &out_sv)? {
            Some(self.gemm_place(kb, g, &sz, &out_sv, (&p0, &p1), (&mlo, &obase), 4, None, None, false)?)
        } else {
            None
        };
        // Un bucle para los paneles que van a la salida y otro para el que va por la franja:
        // elegir el destino dentro, con `select`, cuesta en el M4 más que toda la franja.
        let split = placed.as_ref().map_or(p0.clone(), |w| w.to.clone());
        for (from, to, out) in [(&p0, &split, placed.as_ref()), (&split, &p1, None)] {
            if from == to {
                continue;
            }
            let fp = self.loop_begin(kb, from, to, "i64", false, &[], &[], lp.body);
            let [n0, rows0, nb, row0, pl, co, cp] = ["gn0", "grw", "gnb", "grow", "gpl", "gco", "gcp"].map(|n| self.tmp(n));
            emit(kb, format!("{n0} = mul i64 {}, {NR}", fp.iv));
            emit(kb, format!("{rows0} = sub i64 {}, {n0}", sz.r[g.n]));
            let rows = self.umin(kb, &rows0, &NR.to_string());
            emit(kb, format!("{nb} = mul i64 {n0}, {bn}"));
            emit(kb, format!("{row0} = add i64 {boff}, {nb}"));
            let step = if let Some(w) = out {
                emit(kb, format!("{cp} = getelementptr float, ptr {}, i64 {n0}", w.out));
                w.stride.clone()
            } else {
                emit(kb, format!("{pl} = sub i64 {}, {p0}", fp.iv));
                emit(kb, format!("{co} = mul i64 {pl}, {}", mc * NR));
                emit(kb, format!("{cp} = getelementptr inbounds float, ptr {strip}, i64 {co}"));
                NR.to_string()
            };
            if g.kind == GemmKind::I8 && g.decode.is_none() && crate::arch::is_aarch64() {
                // Todas las filas de A en una llamada: van de cuatro en cuatro.
                let [mm, a0, ap, src] = ["gmm", "gao", "gap", "gsrc"].map(|n| self.tmp(n));
                let (bptr, _) = self.slice_ptr(kb, &g.b)?;
                emit(kb, format!("{mm} = mul i64 {mlo}, {am}"));
                emit(kb, format!("{a0} = add i64 {aoff}, {mm}"));
                emit(kb, format!("{ap} = getelementptr inbounds i8, ptr {aptr}, i64 {a0}"));
                emit(kb, format!("{src} = getelementptr inbounds i8, ptr {bptr}, i64 {row0}"));
                let dots = byte_rows::kernel(&mut self.decls);
                emit(kb, format!("call void @{dots}(ptr {ap}, i64 {am}, i64 {span}, ptr {src}, i64 {bn}, i64 {rows}, i64 {}, ptr {cp}, i64 {step})", sz.k));
                self.loop_end(kb, fp, &[]);
                continue;
            }
            let fr = self.loop_begin(kb, "0", &span, "i64", false, &[], &[], lp.body);
            let [m, mm, a0, ap, ro, rp] = ["gm", "gmm", "gao", "gap", "gro", "grp"].map(|n| self.tmp(n));
            emit(kb, format!("{m} = add i64 {mlo}, {}", fr.iv));
            emit(kb, format!("{mm} = mul i64 {m}, {am}"));
            emit(kb, format!("{a0} = add i64 {aoff}, {mm}"));
            emit(kb, format!("{ap} = getelementptr inbounds {}, ptr {aptr}, i64 {a0}", g.kind.in_ty()));
            emit(kb, format!("{ro} = mul i64 {}, {step}", fr.iv));
            emit(kb, format!("{rp} = getelementptr float, ptr {cp}, i64 {ro}"));
            if let Some(decode) = &g.decode {
                self.gemm_dot_decoded(kb, lp, g, decode, &ap, (&row0, &bn, &rows), &sz.k, &rp)?;
            } else {
                let (bptr, _) = self.slice_ptr(kb, &g.b)?;
                let src = self.tmp("gsrc");
                emit(kb, format!("{src} = getelementptr inbounds {}, ptr {bptr}, i64 {row0}", g.kind.in_ty()));
                let dot = Self::gemm_dot_kernel(&mut self.decls, g.kind);
                emit(kb, format!("call void @{dot}(ptr {ap}, ptr {src}, i64 {bn}, i64 {rows}, i64 {}, ptr {rp})", sz.k));
            }
            self.loop_end(kb, fr, &[]);
            self.loop_end(kb, fp, &[]);
        }
        let st = Strip { strip: Some(&strip), mc, mlo: &mlo, span: &span, p0: &p0, p1: &p1, obase: &obase, placed: placed.as_ref() };
        self.gemm_strip_epilogue(kb, lp, g, &sz, &mut v, &st, &out_sv)?;
        self.loop_end(kb, f, &[]);
        Ok(())
    }

    /// Como [`Self::gemm_dot_kernel`], con los pesos convertidos al leerlos: cuatro sumas en
    /// un bucle que LLVM vectoriza.
    #[allow(clippy::too_many_arguments)]
    fn gemm_dot_decoded(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, decode: &Decode, a: &str, (row0, bn, rows): (&str, &str, &str), k: &str, c: &str) -> LResult<()> {
        self.decl("declare float @llvm.fmuladd.f32(float, float, float)".into());
        let fours = self.ceil_div(kb, rows, 4);
        let last = self.tmp("glast");
        emit(kb, format!("{last} = sub i64 {rows}, 1"));
        let fs = self.loop_begin(kb, "0", &fours, "i64", false, &[], &[], lp.body);
        let s0 = self.tmp("gs");
        emit(kb, format!("{s0} = shl i64 {}, 2", fs.iv));
        let mut starts = Vec::new();
        for r in 0..4 {
            // Las filas que faltan repiten la última; su resultado no se lee.
            let [s, o, start] = ["gsr", "gso", "gst"].map(|n| self.tmp(n));
            emit(kb, format!("{s} = add i64 {s0}, {r}"));
            let s = self.umin(kb, &s, &last);
            emit(kb, format!("{o} = mul i64 {s}, {bn}"));
            emit(kb, format!("{start} = add i64 {row0}, {o}"));
            starts.push(start);
        }
        let zero = vec![("0.0".to_string(), "float"); 4];
        let mut fd = self.loop_begin(kb, "0", k, "i64", false, &zero, &[], lp.body);
        (fd.vector_width, fd.interleave) = (8, 2);
        let [xp, x] = ["gxp", "gx"].map(|n| self.tmp(n));
        emit(kb, format!("{xp} = getelementptr inbounds float, ptr {a}, i64 {}", fd.iv));
        emit(kb, format!("{x} = load float, ptr {xp}, align 4"));
        let mut next = Vec::new();
        for (r, start) in starts.iter().enumerate() {
            let [ix, n] = ["gix", "gacc"].map(|n| self.tmp(n));
            emit(kb, format!("{ix} = add i64 {start}, {}", fd.iv));
            let w = self.gemm_decode(kb, g, decode, &ix)?;
            emit(kb, format!("{n} = call reassoc contract float @llvm.fmuladd.f32(float {x}, float {w}, float {})", fd.accs[r].0));
            next.push(n);
        }
        let sums = self.loop_end(kb, fd, &next);
        for (r, sum) in sums.iter().enumerate() {
            let [o, p] = ["gso", "gsp"].map(|n| self.tmp(n));
            emit(kb, format!("{o} = add i64 {s0}, {r}"));
            emit(kb, format!("{p} = getelementptr inbounds float, ptr {c}, i64 {o}"));
            emit(kb, format!("store float {sum}, ptr {p}, align 4"));
        }
        self.loop_end(kb, fs, &[]);
        Ok(())
    }

    /// `c[s] = Σ_j a[j] · b[s·ldb + j]` para `s < rows` (hasta 16) y `j < k`: cuatro filas de
    /// B a la vez con varias sumas cada una, para no esperar a la anterior.
    fn gemm_dot_kernel(decls: &mut BTreeSet<String>, kind: GemmKind) -> String {
        let int = kind == GemmKind::I8;
        let name = if int { "osir.gemm.dot4.i8" } else { "osir.gemm.dot4" };
        let neon = int && crate::arch::is_aarch64();
        // Elementos por carga, sumas por fila y carriles de cada suma.
        let (step, sums, lanes) = if int { (16, 2, if neon { 4 } else { 8 }) } else { (8, 3, 8) };
        let (et, st) = (kind.in_ty(), kind.acc_ty());
        let (load, vt) = (format!("<{step} x {et}>"), format!("<{lanes} x {st}>"));
        let add = if int { "add" } else { "fadd reassoc" };
        let wide = step * sums;
        // A de cada carga, ya extendida si hace falta, y su producto sumado a `acc`.
        let prepare = |x: &str| if int && !neon { format!("  {x}.w = sext {load} {x} to <{step} x i16>\n") } else { String::new() };
        let accumulate = |to: &str, x: &str, y: &str, acc: &str| {
            if !int {
                format!("  {to} = call {vt} @llvm.fmuladd.v8f32({vt} {x}, {vt} {y}, {vt} {acc})\n")
            } else if neon {
                format!("  {to} = call {vt} @llvm.aarch64.neon.sdot.v4i32.v16i8({vt} {acc}, {load} {x}, {load} {y})\n")
            } else {
                format!("  {y}.w = sext {load} {y} to <16 x i16>\n  {to}.p = call {vt} @llvm.x86.avx2.pmadd.wd(<16 x i16> {x}.w, <16 x i16> {y}.w)\n  {to} = add {vt} {acc}, {to}.p\n")
            }
        };
        let mut s = String::new();
        let mut w = |l: String| {
            s.push_str(&l);
            s.push('\n');
        };
        // La función declara lo que usa: el IR también se puede compilar sin `-march=native`.
        let needs = match (int, neon) {
            (false, _) => "",
            (true, true) => " \"target-features\"=\"+dotprod\"",
            (true, false) => " \"target-features\"=\"+avx2\"",
        };
        w(format!("define internal void @{name}(ptr noalias readonly %a, ptr noalias readonly %b, i64 %ldb, i64 %rows, i64 %k, ptr noalias %c) nounwind{needs} {{"));
        w("entry:".into());
        w("  %last = add i64 %rows, -1".into());
        w(format!("  %k8 = and i64 %k, -{step}"));
        w(format!("  %kw.n = udiv i64 %k, {wide}"));
        w(format!("  %kw = mul nuw i64 %kw.n, {wide}"));
        w("  %nowide = icmp eq i64 %kw, 0".into());
        w("  br label %four".into());
        w("four:".into());
        w("  %s = phi i64 [ 0, %entry ], [ %s.next, %sum ]".into());
        for r in 0..4 {
            // Las filas que faltan repiten la última; su resultado no se lee.
            w(format!("  %r{r}.i = add i64 %s, {r}"));
            w(format!("  %r{r}.c = call i64 @llvm.umin.i64(i64 %r{r}.i, i64 %last)"));
            w(format!("  %r{r}.o = mul i64 %r{r}.c, %ldb"));
            w(format!("  %b{r} = getelementptr {et}, ptr %b, i64 %r{r}.o"));
        }
        w("  br i1 %nowide, label %mid.in, label %loop".into());
        w("loop:".into());
        w("  %j = phi i64 [ 0, %four ], [ %j.next, %loop ]".into());
        for r in 0..4 {
            for u in 0..sums {
                w(format!("  %v{r}{u} = phi {vt} [ zeroinitializer, %four ], [ %n{r}{u}, %loop ]"));
            }
        }
        for u in 0..sums {
            w(format!("  %x{u}.j = add nuw i64 %j, {}", u * step));
            w(format!("  %x{u}.p = getelementptr inbounds {et}, ptr %a, i64 %x{u}.j"));
            w(format!("  %x{u} = load {load}, ptr %x{u}.p, align {}\n{}", kind.in_align(), prepare(&format!("%x{u}"))));
            for r in 0..4 {
                w(format!("  %y{r}{u}.p = getelementptr inbounds {et}, ptr %b{r}, i64 %x{u}.j"));
                w(format!("  %y{r}{u} = load {load}, ptr %y{r}{u}.p, align {}", kind.in_align()));
                w(accumulate(&format!("%n{r}{u}"), &format!("%x{u}"), &format!("%y{r}{u}"), &format!("%v{r}{u}")));
            }
        }
        w(format!("  %j.next = add nuw i64 %j, {wide}"));
        w("  %j.done = icmp eq i64 %j.next, %kw".into());
        // Con `k` constante LLVM lo desenrolla entero, saca las cargas de A del bucle de filas y,
        // sin registros para todas, las guarda y las vuelve a leer de la pila. De dos en dos,
        // solo desaparece el bucle de las filas más cortas.
        let whole = if crate::arch::is_aarch64() { "" } else { ", !llvm.loop !405" };
        w(format!("  br i1 %j.done, label %join, label %loop{whole}"));
        w("join:".into());
        for r in 0..4 {
            w(format!("  %w{r}.1 = {add} {vt} %n{r}0, %n{r}1"));
            w(format!("  %w{r}.2 = {add} {vt} %w{r}.1, {}", if sums == 3 { format!("%n{r}2") } else { "zeroinitializer".into() }));
        }
        w("  br label %mid.in".into());
        w("mid.in:".into());
        for r in 0..4 {
            w(format!("  %m{r} = phi {vt} [ zeroinitializer, %four ], [ %w{r}.2, %join ]"));
        }
        w("  %mid.none = icmp eq i64 %kw, %k8".into());
        w("  br i1 %mid.none, label %tail.in, label %mid".into());
        w("mid:".into());
        w("  %i = phi i64 [ %kw, %mid.in ], [ %i.next, %mid ]".into());
        for r in 0..4 {
            w(format!("  %q{r} = phi {vt} [ %m{r}, %mid.in ], [ %qn{r}, %mid ]"));
        }
        w(format!("  %x.p = getelementptr inbounds {et}, ptr %a, i64 %i"));
        w(format!("  %x = load {load}, ptr %x.p, align {}\n{}", kind.in_align(), prepare("%x")));
        for r in 0..4 {
            w(format!("  %z{r}.p = getelementptr inbounds {et}, ptr %b{r}, i64 %i"));
            w(format!("  %z{r} = load {load}, ptr %z{r}.p, align {}", kind.in_align()));
            w(accumulate(&format!("%qn{r}"), "%x", &format!("%z{r}"), &format!("%q{r}")));
        }
        w(format!("  %i.next = add nuw i64 %i, {step}"));
        w("  %i.done = icmp eq i64 %i.next, %k8".into());
        w("  br i1 %i.done, label %tail.in, label %mid".into());
        w("tail.in:".into());
        for r in 0..4 {
            w(format!("  %h{r} = phi {vt} [ %m{r}, %mid.in ], [ %qn{r}, %mid ]"));
        }
        // Suma horizontal de los cuatro a la vez, dentro de cada mitad de 128 bits.
        let mask = |odd: usize| (0..lanes).map(|i| format!("i32 {}", i / 4 * 4 + i % 4 % 2 * 2 + odd + if i % 4 < 2 { 0 } else { lanes })).collect::<Vec<_>>().join(", ");
        let half = if lanes == 8 { "%hc.8" } else { "%head" };
        for (to, x, y) in [("%ha", "%h0", "%h1"), ("%hb", "%h2", "%h3"), (half, "%ha", "%hb")] {
            w(format!("  {to}.e = shufflevector {vt} {x}, {vt} {y}, <{lanes} x i32> <{}>", mask(0)));
            w(format!("  {to}.o = shufflevector {vt} {x}, {vt} {y}, <{lanes} x i32> <{}>", mask(1)));
            w(format!("  {to} = {add} {vt} {to}.e, {to}.o"));
        }
        if lanes == 8 {
            w(format!("  %lo = shufflevector {vt} {half}, {vt} poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>"));
            w(format!("  %hi = shufflevector {vt} {half}, {vt} poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>"));
            w(format!("  %head = {add} <4 x {st}> %lo, %hi"));
        }
        w("  %tail.none = icmp eq i64 %k8, %k".into());
        w("  br i1 %tail.none, label %sum, label %tail".into());
        w("tail:".into());
        w("  %l = phi i64 [ %k8, %tail.in ], [ %l.next, %tail ]".into());
        w(format!("  %g = phi <4 x {st}> [ %head, %tail.in ], [ %g.next, %tail ]"));
        let scalar = |to: &str, p: &str| {
            if int {
                format!("  {to}.b = load i8, ptr {p}, align 1\n  {to} = sext i8 {to}.b to i32")
            } else {
                format!("  {to} = load float, ptr {p}, align 4")
            }
        };
        w(format!("  %e.p = getelementptr inbounds {et}, ptr %a, i64 %l"));
        w(scalar("%e", "%e.p"));
        w(format!("  %e.i = insertelement <4 x {st}> poison, {st} %e, i32 0"));
        w(format!("  %e.v = shufflevector <4 x {st}> %e.i, <4 x {st}> poison, <4 x i32> zeroinitializer"));
        let mut v = "poison".to_string();
        for r in 0..4 {
            w(format!("  %f{r}.p = getelementptr inbounds {et}, ptr %b{r}, i64 %l"));
            w(scalar(&format!("%f{r}"), &format!("%f{r}.p")));
            w(format!("  %f{r}.v = insertelement <4 x {st}> {v}, {st} %f{r}, i32 {r}"));
            v = format!("%f{r}.v");
        }
        if int {
            w(format!("  %g.p = mul <4 x i32> %e.v, {v}\n  %g.next = add <4 x i32> %g, %g.p"));
        } else {
            w(format!("  %g.next = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %e.v, <4 x float> {v}, <4 x float> %g)"));
        }
        w("  %l.next = add nuw i64 %l, 1".into());
        w("  %l.done = icmp eq i64 %l.next, %k".into());
        w("  br i1 %l.done, label %sum, label %tail".into());
        w("sum:".into());
        w(format!("  %all = phi <4 x {st}> [ %head, %tail.in ], [ %g.next, %tail ]"));
        w(format!("  %c.p = getelementptr inbounds {st}, ptr %c, i64 %s"));
        w(format!("  store <4 x {st}> %all, ptr %c.p, align 4"));
        w("  %s.next = add nuw i64 %s, 4".into());
        w("  %s.more = icmp ult i64 %s.next, %rows".into());
        w("  br i1 %s.more, label %four, label %exit".into());
        w("exit:".into());
        w("  ret void".into());
        w("}".into());
        decls.insert("declare i64 @llvm.umin.i64(i64, i64)".into());
        if !whole.is_empty() {
            let align = loop_align();
            decls.insert(format!(r#"!405 = distinct !{{!405, !{{!"llvm.loop.unroll.count", i32 2}}{align}}}"#));
        }
        if !int {
            decls.insert("declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)".into());
            decls.insert("declare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>)".into());
        } else if neon {
            decls.insert("declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)".into());
        } else {
            decls.insert("declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)".into());
        }
        decls.insert(s);
        name.to_string()
    }

    /// Kernel de bloques: unidad `(β·npg + pg)·nmb + mb`, con `mc` filas de A contra un
    /// grupo de `pg` paneles de B. Las unidades seguidas (las que corren a la vez) comparten
    /// paneles, que quedan en la L3, y un índice de lote (una cabeza de la atención) se
    /// termina antes de pasar al siguiente: lo que el resto del cuerpo lee de esa cabeza
    /// (c2p y p2c en las puntuaciones de DeBERTa) también sigue en la L3. Cada panel se recorre en tramos de `kc` de K (el
    /// micropanel de B cabe en la L1) acumulando en una franja de `mc × NR`, y después
    /// cada elemento de la franja pasa por el resto del cuerpo.
    pub(super) fn gemm_tiles_body(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm) -> LResult<()> {
        let sz = self.gemm_sizes(kb, lp, g, &mut None)?;
        let strip = self.gemm_strip_alloca(kb, false);
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], lp.body);
        let u = f.iv.clone();
        let [mb, pgi, beta] = self.gemm_unit_digits(kb, &sz, &u, true);
        self.gemm_unit(kb, lp, g, &sz, &strip, (&beta, &pgi, &mb), "%bp")?;
        self.loop_end(kb, f, &[]);
        Ok(())
    }

    /// Franja de `mc × NR·pg` del kernel de bloques (en el bloque de entrada).
    pub(super) fn gemm_strip_alloca(&mut self, kb: &mut Body, sme: bool) -> String {
        let (mc, _, pg) = self.gemm_tune(sme);
        let strip = self.tmp("gstrip");
        let _ = writeln!(kb.entry_allocas, "  {strip} = alloca [{} x float], align 32", mc * NR * pg);
        self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
        strip
    }

    /// Franja de `mc × NR·pge` del kernel SME (en el bloque de entrada, `pge` par).
    pub(super) fn gemm_strip_alloca_sme(&mut self, kb: &mut Body) -> String {
        let (mc, _, pg) = self.gemm_tune(true);
        let pge = pg + (pg & 1);
        let strip = self.tmp("gstrip");
        let _ = writeln!(kb.entry_allocas, "  {strip} = alloca [{} x float], align 64", mc * NR * pge);
        strip
    }

    /// Empaqueta `span` filas (`mlo .. mlo + span`) del lote `beta` de `g.a` en `ap_unit`
    /// como `⌈span/SR⌉` paneles `[K, SR]` contiguos (para [`Self::gemm_unit_sme`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_pack_a_unit(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, beta: &str, mlo: &str, span: &str, ap_unit: &str) -> LResult<()> {
        let (aptr, _) = self.slice_ptr(kb, &g.a)?;
        let am = self.gemm_poly(kb, &g.a_coef[g.m], &mut None)?;
        let ad = self.gemm_poly(kb, &g.a_d, &mut None)?;
        let v = self.gemm_batch_digits(kb, g, sz, beta);
        let aoff = self.gemm_affine(kb, &g.a_coef, &g.a_konst, &v)?;
        let ngr = self.ceil_div(kb, span, SR);
        let fq = self.loop_begin(kb, "0", &ngr, "i64", false, &[], &[], lp.body);
        let q = fq.iv.clone();
        let (qsr, qk, qkn, dst0) = (self.tmp("gqsr"), self.tmp("gqk"), self.tmp("gqkn"), self.tmp("gdst"));
        emit(kb, format!("{qsr} = mul i64 {q}, {SR}"));
        emit(kb, format!("{qk} = mul i64 {q}, {}", sz.k));
        emit(kb, format!("{qkn} = mul i64 {qk}, {SR}"));
        emit(kb, format!("{dst0} = getelementptr inbounds float, ptr {ap_unit}, i64 {qkn}"));
        if g.a_d.as_lit() == Some(1) {
            let (m0, mm, o, src, rows0) = (self.tmp("gm0"), self.tmp("gmm"), self.tmp("go"), self.tmp("gsrc"), self.tmp("grw"));
            emit(kb, format!("{m0} = add i64 {mlo}, {qsr}"));
            emit(kb, format!("{mm} = mul i64 {m0}, {am}"));
            emit(kb, format!("{o} = add i64 {aoff}, {mm}"));
            // Sin `inbounds`: en `auto_chain`, `aptr` puede ser `tsh` desplazado.
            emit(kb, format!("{src} = getelementptr float, ptr {aptr}, i64 {o}"));
            emit(kb, format!("{rows0} = sub i64 {span}, {qsr}"));
            let rows = self.umin(kb, &rows0, &SR.to_string());
            let tk = self.gemm_transpose_kernel(SR);
            emit(kb, format!("call void @{tk}(ptr {src}, i64 {am}, i64 {rows}, i64 {}, ptr {dst0}, i64 {SR})", sz.k));
        } else {
            let safe_mm = self.tmp("gsmm");
            emit(kb, format!("{safe_mm} = mul i64 {mlo}, {am}"));
            let safe_row = self.tmp("gsrw");
            emit(kb, format!("{safe_row} = add i64 {aoff}, {safe_mm}"));
            let fs = self.loop_begin(kb, "0", &SR.to_string(), "i64", false, &[], &[], lp.body);
            let (mrel, valid, m, mm, row, rows) =
                (self.tmp("gmr"), self.tmp("gval"), self.tmp("gm"), self.tmp("gmm"), self.tmp("grow"), self.tmp("grows"));
            emit(kb, format!("{mrel} = add i64 {qsr}, {}", fs.iv));
            emit(kb, format!("{valid} = icmp ult i64 {mrel}, {span}"));
            emit(kb, format!("{m} = add i64 {mlo}, {mrel}"));
            emit(kb, format!("{mm} = mul i64 {m}, {am}"));
            emit(kb, format!("{row} = add i64 {aoff}, {mm}"));
            emit(kb, format!("{rows} = select i1 {valid}, i64 {row}, i64 {safe_row}"));
            let fd = self.loop_begin(kb, "0", &sz.k, "i64", false, &[], &[], lp.body);
            let (db, ix, src, x, sel) = (self.tmp("gdb"), self.tmp("gix"), self.tmp("gsrc"), self.tmp("gx"), self.tmp("gsel"));
            emit(kb, format!("{db} = mul i64 {}, {ad}", fd.iv));
            emit(kb, format!("{ix} = add i64 {rows}, {db}"));
            emit(kb, format!("{src} = getelementptr float, ptr {aptr}, i64 {ix}"));
            emit(kb, format!("{x} = load float, ptr {src}, align 4"));
            emit(kb, format!("{sel} = select i1 {valid}, float {x}, float 0.0"));
            let (o, os, dst) = (self.tmp("go"), self.tmp("gos"), self.tmp("gdp"));
            emit(kb, format!("{o} = mul i64 {}, {SR}", fd.iv));
            emit(kb, format!("{os} = add i64 {o}, {}", fs.iv));
            emit(kb, format!("{dst} = getelementptr inbounds float, ptr {dst0}, i64 {os}"));
            emit(kb, format!("store float {sel}, ptr {dst}, align 4"));
            self.loop_end(kb, fd, &[]);
            self.loop_end(kb, fs, &[]);
        }
        self.loop_end(kb, fq, &[]);
        Ok(())
    }

    /// Una unidad del kernel SME con A ya empaquetado en `ap_unit` para las filas
    /// `mb·mc..` del lote `beta` (usada por [`super::auto_chain`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_unit_sme(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, strip: &str, (beta, pgi, mb): (&str, &str, &str), bp: &str, ap_unit: &str) -> LResult<()> {
        let (mc, _, pg) = self.gemm_tune(true);
        let mk = self.gemm_sme_kernel();
        let out_sv = self.slice_of(kb, &lp.out_slice)?;
        let mut v = self.gemm_batch_digits(kb, g, sz, beta);
        let mut obase = "0".to_string();
        for t in g.batch() {
            let x = v[t].clone().expect("batch digit");
            let p = self.gemm_mul(kb, &sz.c[t].clone(), &x, &mut None);
            obase = self.gemm_add(kb, &obase, &p, &mut None);
        }
        let (mlo, mhi0) = (self.tmp("gmlo"), self.tmp("gmhi"));
        emit(kb, format!("{mlo} = mul i64 {mb}, {mc}"));
        emit(kb, format!("{mhi0} = add i64 {mlo}, {mc}"));
        let mhi = self.umin(kb, &mhi0, &sz.r[g.m].clone());
        let span = self.tmp("gspan");
        emit(kb, format!("{span} = sub i64 {mhi}, {mlo}"));
        let ngr = self.ceil_div(kb, &span, SR);
        let (p0, p1x, npl) = (self.tmp("gp0"), self.tmp("gp1"), self.tmp("gnpl"));
        emit(kb, format!("{p0} = mul i64 {pgi}, {pg}"));
        emit(kb, format!("{p1x} = add i64 {p0}, {pg}"));
        let p1 = self.umin(kb, &p1x, &sz.npan.clone());
        emit(kb, format!("{npl} = sub i64 {p1}, {p0}"));
        let (bx, by, bz, bzn, bpp) = (self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbzn"), self.tmp("gbpp"));
        emit(kb, format!("{bx} = mul i64 {beta}, {}", sz.npan));
        emit(kb, format!("{by} = add i64 {bx}, {p0}"));
        emit(kb, format!("{bz} = mul i64 {by}, {}", sz.k));
        emit(kb, format!("{bzn} = mul i64 {bz}, {NR}"));
        emit(kb, format!("{bpp} = getelementptr inbounds float, ptr {bp}, i64 {bzn}"));
        let whole_out = self.gemm_stores_sum(g, lp, &out_sv)?;
        let placed = self.gemm_sme_tiles(kb, g, sz, &out_sv, &mk, [ap_unit, &bpp, strip], &sz.k, [&ngr, &npl, &span], (&p0, &p1), (&mlo, &obase), whole_out)?;
        let st = Strip { strip: Some(strip), mc, mlo: &mlo, span: &span, p0: &p0, p1: &p1, obase: &obase, placed: placed.as_ref() };
        self.gemm_strip_epilogue(kb, lp, g, sz, &mut v, &st, &out_sv)
    }

    /// ¿Caben las sumas en la salida, seguidas por columnas? Entonces el núcleo de SME las deja
    /// allí y el resto del cuerpo se aplica después, en su sitio: una franja por bloque obliga a
    /// pasar de la unidad de SME al núcleo cada 32 KiB, y en el M4 eso cuesta más que el producto
    /// si K es pequeña (0,131 ms frente a 0,056 con K = 64, M = 256 y N = 1.024;
    /// benchmarks/results/2026-12-28-onnx-velocidad.md).
    fn gemm_sums_fit(&self, g: &Gemm, out: &SliceV) -> LResult<bool> {
        let same = matches!(out.mem, Mem::Scalar(_)) && !matches!(out.elem, TypeExpr::Named(_)) && ["float", "i32"].contains(&self.lty(&out.elem)?);
        Ok(same && g.cuts[g.n].vars.is_empty() && g.cuts[g.n].lit == 1)
    }

    /// Los productos de una unidad de SME: `ngr` grupos de `SR` filas de `a` por `npl` paneles de
    /// `b`. Con `whole_out`, los grupos y los pares de paneles enteros van directos a la salida, y
    /// a la franja, solo lo que sobra.
    #[allow(clippy::too_many_arguments)]
    fn gemm_sme_tiles(
        &mut self,
        kb: &mut Body,
        g: &Gemm,
        sz: &Sizes,
        out: &SliceV,
        mk: &str,
        [a, b, strip]: [&str; 3],
        k: &str,
        [ngr, npl, span]: [&str; 3],
        (p0, p1): (&str, &str),
        (mlo, obase): (&str, &str),
        whole_out: bool,
    ) -> LResult<Option<Placed>> {
        let mc = self.gemm_tune(true).0;
        let acc = g.kind.acc_ty();
        if !whole_out {
            emit(kb, format!("call void @{mk}(ptr {a}, i64 {ngr}, ptr {b}, i64 {npl}, i64 {k}, ptr {strip}, i64 {}, i64 {NR})", mc * NR));
            return Ok(None);
        }
        let [rows, whole] = ["gwr", "gwg"].map(|n| self.tmp(n));
        emit(kb, format!("{rows} = and i64 {span}, {}", -(SR as i64)));
        emit(kb, format!("{whole} = udiv i64 {span}, {SR}"));
        let w = self.gemm_place(kb, g, sz, out, (p0, p1), (mlo, obase), NR, None, Some((&rows, span)), true)?;
        let [n, n0, c, left, ka, a1, c1, over, kb1, b1, c2, at] = ["gwn", "gwn", "gwc", "gwg", "gwk", "gwa", "gwc", "gwn", "gwk", "gwb", "gwc", "gwt"].map(|n| self.tmp(n));
        emit(kb, format!("{n} = sub i64 {}, {p0}", w.to));
        emit(kb, format!("{n0} = mul i64 {p0}, {NR}"));
        emit(kb, format!("{c} = getelementptr {acc}, ptr {}, i64 {n0}", w.out));
        // Filas que sobran, de esos paneles.
        emit(kb, format!("{left} = sub i64 {ngr}, {whole}"));
        emit(kb, format!("{ka} = mul i64 {k}, {rows}"));
        emit(kb, format!("{a1} = getelementptr inbounds i32, ptr {a}, i64 {ka}"));
        emit(kb, format!("{at} = mul i64 {rows}, {NR}"));
        emit(kb, format!("{c1} = getelementptr inbounds {acc}, ptr {strip}, i64 {at}"));
        // Paneles que sobran, con todas las filas.
        emit(kb, format!("{over} = sub i64 {npl}, {n}"));
        let nk = self.gemm_mul(kb, &n, k, &mut None);
        emit(kb, format!("{kb1} = mul i64 {nk}, {NR}"));
        emit(kb, format!("{b1} = getelementptr inbounds i32, ptr {b}, i64 {kb1}"));
        let past = self.gemm_mul(kb, &n, &(mc * NR).to_string(), &mut None);
        emit(kb, format!("{c2} = getelementptr inbounds {acc}, ptr {strip}, i64 {past}"));
        let (pan, nr) = ((mc * NR).to_string(), NR.to_string());
        let calls = [(a, whole.as_str(), b, n.as_str(), c.as_str(), nr.as_str(), w.stride.as_str()), (&a1, &left, b, &n, &c1, &pan, &nr), (a, ngr, &b1, &over, &c2, &pan, &nr)];
        for (a, groups, b, panels, c, pan, rs) in calls {
            // Entrar en modo streaming para nada cuesta.
            let (l_do, l_next) = (self.lbl("gwdo"), self.lbl("gwskip"));
            let [some, x] = ["gwx", "gwx"].map(|n| self.tmp(n));
            emit(kb, format!("{x} = call i64 @llvm.umin.i64(i64 {groups}, i64 {panels})"));
            emit(kb, format!("{some} = icmp ne i64 {x}, 0"));
            emit(kb, format!("br i1 {some}, label %{l_do}, label %{l_next}"));
            block(kb, &l_do);
            emit(kb, format!("call void @{mk}(ptr {a}, i64 {groups}, ptr {b}, i64 {panels}, i64 {k}, ptr {c}, i64 {pan}, i64 {rs})"));
            emit(kb, format!("br label %{l_next}"));
            block(kb, &l_next);
        }
        Ok(Some(w))
    }

    /// ¿El cuerpo solo guarda la suma, seguida por columnas? Entonces la franja no hace falta:
    /// el núcleo puede escribir los paneles enteros en la salida, que es disjunta de A y de B
    /// ([`Self::gemm_out_private`]).
    fn gemm_stores_sum(&self, g: &Gemm, lp: &LoopParts, out: &SliceV) -> LResult<bool> {
        let reg = self.module.region(lp.body);
        let same = matches!(out.mem, Mem::Scalar(_)) && !matches!(out.elem, TypeExpr::Named(_)) && self.lty(&out.elem)? == g.kind.acc_ty();
        let packed = g.cuts[g.n].vars.is_empty() && g.cuts[g.n].lit == 1;
        let sum = self.module.node(g.fold).bindings.first();
        let mut ends = terminator_exprs(&reg.term).into_iter();
        let (Some(Expr::Var(mut v)), None) = (ends.next().cloned(), ends.next()) else { return Ok(false) };
        // Cambiar la semántica de un `f32` no toca sus bits.
        let mut casts = Vec::new();
        while Some(&v) != sum {
            let Some(&id) = reg.nodes.iter().find(|&&id| self.module.node(id).bindings.first() == Some(&v)) else { return Ok(false) };
            let NodeKind::Cast { target_ty: to @ TypeExpr::Float { .. }, value: Expr::Var(from), .. } = &self.module.node(id).kind else { return Ok(false) };
            if self.lty(to)? != g.kind.acc_ty() || casts.contains(&id) {
                return Ok(false);
            }
            casts.push(id);
            v = from.clone();
        }
        let quiet = |id: NodeId| {
            let kind = &self.module.node(id).kind;
            let mut index = false;
            for_each_expr_in_kind(kind, &mut |e| index |= expr_has_index(e));
            !index && match kind {
                NodeKind::Const { .. } | NodeKind::SliceLen { .. } => true,
                NodeKind::PrimOp { name, sem, .. } => primop_cannot_trap(name, sem.as_ref()),
                _ => false,
            }
        };
        Ok(same && packed && reg.nodes.iter().all(|&id| id == g.fold || casts.contains(&id) || g.fixed.iter().any(|f| f.0 == id) || quiet(id)))
    }

    /// Los paneles enteros de `p0..p1` van a la salida, si `when` (un `i1`, o siempre); de las
    /// `span` filas, las primeras `rows`, o todas si no se dan. El último panel también cuenta
    /// como entero si sus columnas son un múltiplo de `lanes`, lo que escribe el núcleo de una vez.
    /// Con `pairs`, un número par de paneles.
    #[allow(clippy::too_many_arguments)]
    fn gemm_place(&mut self, kb: &mut Body, g: &Gemm, sz: &Sizes, out: &SliceV, (p0, p1): (&str, &str), (mlo, obase): (&str, &str), lanes: u64, when: Option<&str>, rows: Option<(&str, &str)>, pairs: bool) -> LResult<Placed> {
        let Mem::Scalar(mem) = &out.mem else { return Err(self.err("gemm: output is not a scalar slice")) };
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        let mut full = self.tmp("gwp");
        emit(kb, format!("{full} = udiv i64 {}, {NR}", sz.r[g.n]));
        if lanes < NR {
            let [over, even, some] = ["gwp", "gwp", "gwp"].map(|n| self.tmp(n));
            emit(kb, format!("{over} = and i64 {}, {}", sz.r[g.n], lanes - 1));
            emit(kb, format!("{even} = icmp eq i64 {over}, 0"));
            emit(kb, format!("{some} = select i1 {even}, i64 {}, i64 {full}", sz.npan));
            full = some;
        }
        if let Some(when) = when {
            let some = self.tmp("gwp");
            emit(kb, format!("{some} = select i1 {when}, i64 {full}, i64 0"));
            full = some;
        }
        let end = self.umin(kb, &full, p1);
        let mut to = self.tmp("gwt");
        emit(kb, format!("{to} = call i64 @llvm.umax.i64(i64 {end}, i64 {p0})"));
        if pairs {
            let [n, even, last] = ["gwt", "gwt", "gwt"].map(|n| self.tmp(n));
            emit(kb, format!("{n} = sub i64 {to}, {p0}"));
            emit(kb, format!("{even} = and i64 {n}, -2"));
            emit(kb, format!("{last} = add i64 {p0}, {even}"));
            to = last;
        }
        let mut left = to.clone();
        if let Some((rows, span)) = rows {
            let all = self.tmp("gwa");
            left = self.tmp("gwl");
            emit(kb, format!("{all} = icmp eq i64 {rows}, {span}"));
            emit(kb, format!("{left} = select i1 {all}, i64 {to}, i64 {p0}"));
        }
        let stride = sz.c[g.m].clone();
        let at = self.gemm_mul(kb, mlo, &stride, &mut None);
        let at = self.gemm_add(kb, obase, &at, &mut None);
        let ptr = self.tmp("gwo");
        // Sin `inbounds`: en `auto_chain` la salida del primer producto es `tsh`, desplazada.
        emit(kb, format!("{ptr} = getelementptr {}, ptr {mem}, i64 {at}", g.kind.acc_ty()));
        Ok(Placed { to, rows: rows.map(|r| r.0.to_string()), left, out: ptr, stride })
    }

    /// Una unidad del kernel de bloques: las filas `mb·mc..` del lote `beta` contra el
    /// grupo de paneles `pgi` (de `bp`), y el resto del cuerpo para cada elemento. A y la
    /// salida se leen de `kb.vals` al generar (la cadena de [`super::auto_chain`] los
    /// cambia por su bloque de filas).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_unit(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, strip: &str, (beta, pgi, mb): (&str, &str, &str), bp: &str) -> LResult<()> {
        let (mc, kc, pg) = self.gemm_tune(false);
        let (aptr, _) = self.slice_ptr(kb, &g.a)?;
        let am = self.gemm_poly(kb, &g.a_coef[g.m], &mut None)?;
        let ad = self.gemm_poly(kb, &g.a_d, &mut None)?;
        let unit_stride = g.a_d.as_lit() == Some(1);
        let mk = Self::gemm_microkernel(&mut self.decls, unit_stride, false, g.ordered);
        let out_sv = self.slice_of(kb, &lp.out_slice)?;
        let mut v = self.gemm_batch_digits(kb, g, sz, beta);
        let aoff = self.gemm_affine(kb, &g.a_coef, &g.a_konst, &v)?;
        let mut obase = "0".to_string();
        for t in g.batch() {
            let x = v[t].clone().expect("batch digit");
            let p = self.gemm_mul(kb, &sz.c[t].clone(), &x, &mut None);
            obase = self.gemm_add(kb, &obase, &p, &mut None);
        }
        let (mlo, mhi0) = (self.tmp("gmlo"), self.tmp("gmhi"));
        emit(kb, format!("{mlo} = mul i64 {mb}, {mc}"));
        emit(kb, format!("{mhi0} = add i64 {mlo}, {mc}"));
        let mhi = self.umin(kb, &mhi0, &sz.r[g.m].clone());
        let span = self.tmp("gspan");
        emit(kb, format!("{span} = sub i64 {mhi}, {mlo}"));
        let bpb = {
            let (x, y, z, p) = (self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbpb"));
            emit(kb, format!("{x} = mul i64 {beta}, {}", sz.npan));
            emit(kb, format!("{y} = mul i64 {x}, {}", sz.k));
            emit(kb, format!("{z} = mul i64 {y}, {NR}"));
            emit(kb, format!("{p} = getelementptr inbounds float, ptr {bp}, i64 {z}"));
            p
        };
        let nkb = self.ceil_div(kb, &sz.k.clone(), kc);
        let (p0, p1x) = (self.tmp("gp0"), self.tmp("gp1"));
        emit(kb, format!("{p0} = mul i64 {pgi}, {pg}"));
        emit(kb, format!("{p1x} = add i64 {p0}, {pg}"));
        let p1 = self.umin(kb, &p1x, &sz.npan.clone());
        let (npl, zb) = (self.tmp("gnpl"), self.tmp("gzb"));
        emit(kb, format!("{npl} = sub i64 {p1}, {p0}"));
        // Una o dos filas de resto (`tail`) van aparte, desde `first`.
        let mr = mr();
        let [over, less, few, tail, first] = ["gtl", "gtm", "gfew", "gtail", "gtf"].map(|n| self.tmp(n));
        emit(kb, format!("{over} = urem i64 {span}, {mr}"));
        emit(kb, format!("{less} = sub i64 {over}, 1"));
        emit(kb, format!("{few} = icmp ult i64 {less}, 2"));
        emit(kb, format!("{tail} = select i1 {few}, i64 {over}, i64 0"));
        emit(kb, format!("{first} = sub i64 {span}, {tail}"));
        // Con un solo tramo de K no hay nada que acumular entre llamadas al núcleo.
        let placed = if self.gemm_stores_sum(g, lp, &out_sv)? {
            let [km, once, near, when] = ["gwk", "gwk", "gwk", "gwk"].map(|n| self.tmp(n));
            emit(kb, format!("{km} = sub i64 {}, 1", sz.k));
            emit(kb, format!("{once} = icmp ult i64 {km}, {kc}"));
            emit(kb, format!("{near} = icmp ule i64 {}, {}", out_sv.len, PLACED_BYTES / 4));
            emit(kb, format!("{when} = and i1 {once}, {near}"));
            Some(self.gemm_place(kb, g, sz, &out_sv, (&p0, &p1), (&mlo, &obase), NR, Some(&when), Some((&first, &span)), false)?)
        } else {
            None
        };
        // Solo se pone a cero la parte de la franja que usan estas filas y estos paneles.
        // El núcleo de ancho fijo también acumula en el relleno de la
        // última tesela. mc es múltiplo de MR y el epílogo solo lee span.
        let (zero_rows, bytes) = if Self::fixed_panel(unit_stride) {
            (self.ceil_div(kb, &span, mr), mr * NR * 4)
        } else {
            (span.clone(), NR * 4)
        };
        emit(kb, format!("{zb} = mul i64 {zero_rows}, {bytes}"));
        let mut from = "0".to_string();
        if let Some(w) = &placed {
            from = self.tmp("gwz");
            emit(kb, format!("{from} = sub i64 {}, {p0}", w.left));
        }
        let fz = self.loop_begin(kb, &from, &npl, "i64", false, &[], &[], lp.body);
        let (zo, zp) = (self.tmp("gzo"), self.tmp("gzp"));
        emit(kb, format!("{zo} = mul i64 {}, {}", fz.iv, mc * NR));
        emit(kb, format!("{zp} = getelementptr inbounds float, ptr {strip}, i64 {zo}"));
        emit(kb, format!("call void @llvm.memset.p0.i64(ptr align 32 {zp}, i8 0, i64 {zb}, i1 false)"));
        self.loop_end(kb, fz, &[]);
        // Con zancadas múltiplo de 256 floats (p. ej. K = 3072, 12 KiB), las filas de A
        // caen en el mismo conjunto de L1. Copiamos el bloque `span × kl` una vez por tramo
        // de K a un búfer en pila con zancada `kc + 8`.
        let apack_stride = kc + 8;
        let use_apack = g.a_d.as_lit() == Some(1) && mc * apack_stride * 4 <= 98304;
        let (apack, need_pack) = if use_apack {
            self.decl(crate::MEMCPY.into());
            let ap = self.tmp("gapack");
            let _ = writeln!(kb.entry_allocas, "  {ap} = alloca [{} x float], align 32", mc * apack_stride);
            let (am_lo, am_z, am_big, npg_u, npg_ge2, np0, np) = (
                self.tmp("gaml"), self.tmp("gamz"), self.tmp("gamb"),
                self.tmp("gnpu"), self.tmp("gnp2"), self.tmp("gnp0"), self.tmp("gnpk"),
            );
            emit(kb, format!("{am_lo} = and i64 {am}, 255"));
            emit(kb, format!("{am_z} = icmp eq i64 {am_lo}, 0"));
            emit(kb, format!("{am_big} = icmp uge i64 {am}, 512"));
            emit(kb, format!("{npg_u} = sub i64 {p1}, {p0}"));
            emit(kb, format!("{npg_ge2} = icmp uge i64 {npg_u}, 2"));
            emit(kb, format!("{np0} = and i1 {am_z}, {am_big}"));
            emit(kb, format!("{np} = and i1 {np0}, {npg_ge2}"));
            (Some(ap), Some(np))
        } else {
            (None, None)
        };
        // Tramos de K por fuera: el bloque de A del tramo (mc × kc) se queda en la L2
        // para todos los paneles del grupo.
        let fk = self.loop_begin(kb, "0", &nkb, "i64", false, &[], &[], lp.body);
        let (k0, kl0, kbp, ak) = (self.tmp("gk0"), self.tmp("gkl"), self.tmp("gkbp"), self.tmp("gak"));
        emit(kb, format!("{k0} = mul i64 {}, {kc}", fk.iv));
        emit(kb, format!("{kl0} = sub i64 {}, {k0}", sz.k));
        let kl = self.umin(kb, &kl0, &kc.to_string());
        let kad = self.tmp("gkad");
        emit(kb, format!("{kad} = mul i64 {k0}, {ad}"));
        emit(kb, format!("{ak} = add i64 {aoff}, {kad}"));
        let packed_a = if let (Some(apack), Some(need_pack)) = (&apack, &need_pack) {
            let (mlo_am, a_base, a_raw) = (self.tmp("gmla"), self.tmp("gabo"), self.tmp("garaw"));
            emit(kb, format!("{mlo_am} = mul i64 {mlo}, {am}"));
            emit(kb, format!("{a_base} = add i64 {ak}, {mlo_am}"));
            // Sin `inbounds`: con `auto_chain`, `aptr` puede ser `tsh` desplazado.
            emit(kb, format!("{a_raw} = getelementptr float, ptr {aptr}, i64 {a_base}"));
            let (l_pk, l_pkdone) = (self.lbl("gpacka"), self.lbl("gpackad"));
            emit(kb, format!("br i1 {need_pack}, label %{l_pk}, label %{l_pkdone}"));
            block(kb, &l_pk);
            let kl_bytes = self.tmp("gklb");
            emit(kb, format!("{kl_bytes} = shl i64 {kl}, 2"));
            let fr = self.loop_begin(kb, "0", &span, "i64", false, &[], &[], lp.body);
            let (sro, dro, sp, dp) = (self.tmp("gsro"), self.tmp("gdro"), self.tmp("gsp"), self.tmp("gdp"));
            emit(kb, format!("{sro} = mul i64 {}, {am}", fr.iv));
            emit(kb, format!("{dro} = mul i64 {}, {apack_stride}", fr.iv));
            emit(kb, format!("{sp} = getelementptr float, ptr {a_raw}, i64 {sro}"));
            emit(kb, format!("{dp} = getelementptr inbounds float, ptr {apack}, i64 {dro}"));
            emit(kb, format!("call void @llvm.memcpy.p0.p0.i64(ptr align 4 {dp}, ptr align 4 {sp}, i64 {kl_bytes}, i1 false)"));
            self.loop_end(kb, fr, &[]);
            emit(kb, format!("br label %{l_pkdone}"));
            block(kb, &l_pkdone);
            let (cur_aptr, cur_am) = (self.tmp("gcap"), self.tmp("gcam"));
            emit(kb, format!("{cur_aptr} = select i1 {need_pack}, ptr {apack}, ptr {a_raw}"));
            emit(kb, format!("{cur_am} = select i1 {need_pack}, i64 {apack_stride}, i64 {am}"));
            Some((cur_aptr, cur_am))
        } else {
            None
        };
        // Uno o dos restos de fila dan, en un panel, para dos o cuatro sumas a la vez y cada
        // una espera a la anterior: se hacen aparte, con cuatro o dos paneles juntos y las
        // sumas en el mismo orden.
        let p0 = &p0;
        let ngr = {
            let [g_all, log, groups, row, ar, aq] = ["gga", "gtlg", "gtg", "gtr", "gtar", "gta"].map(|n| self.tmp(n));
            emit(kb, format!("{log} = sub i64 3, {tail}"));
            emit(kb, format!("{g_all} = lshr i64 {npl}, {log}"));
            emit(kb, format!("{groups} = select i1 {few}, i64 {g_all}, i64 0"));
            // Principio de la primera fila del resto.
            let am_row = if let Some((cur, cur_am)) = &packed_a {
                emit(kb, format!("{ar} = mul i64 {first}, {cur_am}"));
                emit(kb, format!("{aq} = getelementptr float, ptr {cur}, i64 {ar}"));
                cur_am.clone()
            } else {
                let at = self.tmp("gtat");
                emit(kb, format!("{row} = add i64 {mlo}, {first}"));
                emit(kb, format!("{ar} = mul i64 {row}, {am}"));
                emit(kb, format!("{at} = add i64 {ak}, {ar}"));
                emit(kb, format!("{aq} = getelementptr float, ptr {aptr}, i64 {at}"));
                am.clone()
            };
            let [co, cq, k16, bq, pitch] = ["gtco", "gtc", "gtk0", "gtb", "gtpi"].map(|n| self.tmp(n));
            emit(kb, format!("{co} = mul i64 {first}, {NR}"));
            emit(kb, format!("{cq} = getelementptr inbounds float, ptr {strip}, i64 {co}"));
            emit(kb, format!("{k16} = mul i64 {k0}, {NR}"));
            emit(kb, format!("{bq} = getelementptr inbounds float, ptr {bpb}, i64 {k16}"));
            emit(kb, format!("{pitch} = mul i64 {}, {NR}", sz.k));
            let done = self.tmp("gtdn");
            emit(kb, format!("{done} = shl i64 {groups}, {log}"));
            // Primero los grupos de paneles; luego, los paneles sueltos.
            let small = Self::gemm_few_rows_kernels(&mut self.decls, g.ordered);
            for grouped in [true, false] {
                let end = self.tmp("gte");
                if grouped {
                    emit(kb, format!("{end} = add i64 {groups}, 0"));
                } else {
                    emit(kb, format!("{end} = select i1 {few}, i64 {npl}, i64 {done}"));
                }
                let from = if grouped { "0" } else { done.as_str() };
                let fq = self.loop_begin(kb, from, &end, "i64", false, &[], &[], lp.body);
                let [pl, p, bo, bp, c0, cp] = ["gtl", "gtp", "gtbo", "gtbp", "gtc0", "gtcp"].map(|n| self.tmp(n));
                if grouped {
                    emit(kb, format!("{pl} = shl i64 {}, {log}", fq.iv));
                } else {
                    emit(kb, format!("{pl} = add i64 {}, 0", fq.iv));
                }
                emit(kb, format!("{p} = add i64 {p0}, {pl}"));
                emit(kb, format!("{bo} = mul i64 {p}, {pitch}"));
                emit(kb, format!("{bp} = getelementptr inbounds float, ptr {bq}, i64 {bo}"));
                emit(kb, format!("{c0} = mul i64 {pl}, {}", mc * NR));
                emit(kb, format!("{cp} = getelementptr inbounds float, ptr {cq}, i64 {c0}"));
                if grouped {
                    emit(kb, format!("call void @{small}(ptr {aq}, i64 {am_row}, i64 {tail}, i64 {ad}, ptr {bp}, i64 {pitch}, i64 {kl}, ptr {cp}, i64 {})", mc * NR));
                } else {
                    emit(kb, format!("call void @{mk}(ptr {aq}, i64 {am_row}, i64 {tail}, i64 {ad}, ptr {bp}, i64 {kl}, ptr {cp})"));
                }
                self.loop_end(kb, fq, &[]);
            }
            self.ceil_div(kb, &first, mr)
        };
        let fp = self.loop_begin(kb, p0, &p1, "i64", false, &[], &[], lp.body);
        let (pk, pkn, bpp, k16) = (self.tmp("gpk"), self.tmp("gpkn"), self.tmp("gbpp"), self.tmp("gk16"));
        emit(kb, format!("{pk} = mul i64 {}, {}", fp.iv, sz.k));
        emit(kb, format!("{pkn} = mul i64 {pk}, {NR}"));
        emit(kb, format!("{bpp} = getelementptr inbounds float, ptr {bpb}, i64 {pkn}"));
        emit(kb, format!("{k16} = mul i64 {k0}, {NR}"));
        emit(kb, format!("{kbp} = getelementptr inbounds float, ptr {bpp}, i64 {k16}"));
        let (pl, plm) = (self.tmp("gpl"), self.tmp("gplm"));
        emit(kb, format!("{pl} = sub i64 {}, {p0}", fp.iv));
        emit(kb, format!("{plm} = mul i64 {pl}, {}", mc * NR));
        let fg = self.loop_begin(kb, "0", &ngr, "i64", false, &[], &[], lp.body);
        let (m0, rows0, a0, ct) = (self.tmp("gm0"), self.tmp("grw"), self.tmp("ga0"), self.tmp("gct"));
        let g6 = self.tmp("gg6");
        emit(kb, format!("{g6} = mul i64 {}, {mr}", fg.iv));
        emit(kb, format!("{m0} = add i64 {mlo}, {g6}"));
        emit(kb, format!("{rows0} = sub i64 {mhi}, {m0}"));
        let rows = self.umin(kb, &rows0, &mr.to_string());
        let call_am = if let Some((cur_aptr, cur_am)) = &packed_a {
            let g6am = self.tmp("ggam");
            emit(kb, format!("{g6am} = mul i64 {g6}, {cur_am}"));
            emit(kb, format!("{a0} = getelementptr float, ptr {cur_aptr}, i64 {g6am}"));
            cur_am.as_str()
        } else {
            let (mam, ao) = (self.tmp("gmam"), self.tmp("gao"));
            emit(kb, format!("{mam} = mul i64 {m0}, {am}"));
            emit(kb, format!("{ao} = add i64 {ak}, {mam}"));
            emit(kb, format!("{a0} = getelementptr inbounds float, ptr {aptr}, i64 {ao}"));
            am.as_str()
        };
        let (g96, go) = (self.tmp("gg96"), self.tmp("ggo"));
        emit(kb, format!("{g96} = mul i64 {g6}, {NR}"));
        emit(kb, format!("{go} = add i64 {plm}, {g96}"));
        emit(kb, format!("{ct} = getelementptr inbounds float, ptr {strip}, i64 {go}"));
        let l_next = self.lbl("gwnext");
        if let Some(w) = &placed {
            let (l_out, l_strip) = (self.lbl("gwout"), self.lbl("gwstrip"));
            let direct = Self::gemm_microkernel(&mut self.decls, unit_stride, true, g.ordered);
            let [here, n0, r0, at, to] = ["gwh", "gwn", "gwr", "gwx", "gwp"].map(|n| self.tmp(n));
            emit(kb, format!("{here} = icmp ult i64 {}, {}", fp.iv, w.to));
            emit(kb, format!("br i1 {here}, label %{l_out}, label %{l_strip}"));
            block(kb, &l_out);
            emit(kb, format!("{n0} = mul i64 {}, {NR}", fp.iv));
            emit(kb, format!("{r0} = mul i64 {g6}, {}", w.stride));
            emit(kb, format!("{at} = add i64 {r0}, {n0}"));
            emit(kb, format!("{to} = getelementptr float, ptr {}, i64 {at}", w.out));
            emit(kb, format!("call void @{direct}(ptr {a0}, i64 {call_am}, i64 {rows}, i64 {ad}, ptr {kbp}, i64 {kl}, ptr {to}, i64 {})", w.stride));
            emit(kb, format!("br label %{l_next}"));
            block(kb, &l_strip);
        }
        emit(kb, format!("call void @{mk}(ptr {a0}, i64 {call_am}, i64 {rows}, i64 {ad}, ptr {kbp}, i64 {kl}, ptr {ct})"));
        if placed.is_some() {
            emit(kb, format!("br label %{l_next}"));
            block(kb, &l_next);
        }
        self.loop_end(kb, fg, &[]);
        self.loop_end(kb, fp, &[]);
        self.loop_end(kb, fk, &[]);
        let strip = Strip { strip: Some(strip), mc, mlo: &mlo, span: &span, p0, p1: &p1, obase: &obase, placed: placed.as_ref() };
        self.gemm_strip_epilogue(kb, lp, g, sz, &mut v, &strip, &out_sv)
    }

    /// Nodos `u64.min(%col, %last)` en el cuerpo del epílogo donde `%col` es el dígito de
    /// columna `g.n` y `%last = len(s) - 1` para algún slice `s` indexado con ese valor.
    /// Si `n0 + NR <= len(s)`, el recorte es la identidad y el acceso `s[%col]` está
    /// garantizado dentro de límites.
    fn clamped_col_nodes(&self, kb: &Body, lp: &LoopParts, g: &Gemm) -> Vec<(NodeId, String, String)> {
        let col_vars: HashSet<String> = g
            .fixed
            .iter()
            .filter(|(_, coef, konst)| konst.is_zero() && single_digit(coef) == Some(g.n))
            .filter_map(|(id, _, _)| self.module.node(*id).bindings.first().cloned())
            .collect();
        if col_vars.is_empty() {
            return Vec::new();
        }
        let out_name = match &lp.out_slice {
            Expr::Var(s) => s.as_str(),
            _ => "",
        };
        let mut out = Vec::new();
        for &nid in &self.module.region(lp.body).nodes {
            let node = self.module.node(nid);
            let [_res] = node.bindings.as_slice() else { continue };
            let NodeKind::PrimOp { name, args, .. } = &node.kind else { continue };
            if name != "u64.min" || args.len() != 2 {
                continue;
            }
            let last_var = match (&args[0], &args[1]) {
                (Expr::Var(a), Expr::Var(b)) if col_vars.contains(a) => b,
                (Expr::Var(a), Expr::Var(b)) if col_vars.contains(b) => a,
                _ => continue,
            };
            let Some(V::S(last_reg, _)) = kb.vals.get(last_var) else { continue };
            let Some(IdxDef::Dec(len_reg)) = kb.idx_defs.get(last_reg) else { continue };
            // Encuentra los slices del cuerpo cuyo `sv.len` coincide con `len_reg`.
            let mut matched = Vec::new();
            for (name, v) in &kb.vals {
                if let V::Slice(sv) = v
                    && sv.len == *len_reg
                    && name != out_name
                {
                    matched.push(sv.name.clone());
                }
            }
            if matched.is_empty() {
                continue;
            }
            for sl in matched {
                out.push((nid, sl, len_reg.clone()));
            }
        }
        out
    }

    /// Slices declarados `len(s) == len(target)` en las cláusulas `where` de la función.
    fn equal_len_slices(&self, target: &str) -> Vec<String> {
        self.func
            .where_clauses
            .iter()
            .filter_map(|c| match c {
                WhereClause::LenCmp { left, op: CmpOp::Eq, right: LenExpr::LenOf(r) } if left == target => Some(r.clone()),
                WhereClause::LenCmp { left, op: CmpOp::Eq, right: LenExpr::LenOf(r) } if r == target => Some(left.clone()),
                _ => None,
            })
            .collect()
    }

    /// Comprobaciones elevables al bloque completo (`gfull_fast`) para eliminar `trap`
    /// dentro del bucle vectorizado de columnas del epílogo:
    /// - R1: `s[m]` (solo dígito fila `g.m`, p. ej. `sx_s[%t]`).
    /// - R2: `s[beta*M + m]` (dígito lote + fila, p. ej. `df[%row]`).
    /// - R3: `s[i + (L - 1) - j]` (diferencia relativa `idx[%di]` en DeBERTa).
    /// - R4: `s[(beta*R + d)*stride + (x & mask)]` (`c2p`/`p2c` en DeBERTa).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn epilogue_hoist_checks(
        &mut self,
        kb: &mut Body,
        lp: &LoopParts,
        g: &Gemm,
        sz: &Sizes,
        v: &[Option<String>],
        st: &Strip,
        n0: &str,
        out_name: &str,
    ) -> LResult<(Vec<String>, Vec<(NodeId, String)>)> {
        let mut conds: Vec<String> = Vec::new();
        let mut proven: Vec<(NodeId, String)> = Vec::new();
        let mut ovf = Some(Vec::new());

        let nodes = &self.module.region(lp.body).nodes;
        let mut fixed_by_name: HashMap<&str, (NodeId, &[Poly], &Poly)> = HashMap::new();
        for (fid, coef, konst) in &g.fixed {
            if let Some(name) = self.module.node(*fid).bindings.first() {
                fixed_by_name.insert(name.as_str(), (*fid, coef.as_slice(), konst));
            }
        }
        let mut def_by_name: HashMap<&str, NodeId> = HashMap::new();
        for &nid in nodes {
            if let Some(name) = self.module.node(nid).bindings.first() {
                def_by_name.insert(name.as_str(), nid);
            }
        }

        // Recolecta todos los accesos `sl[idx_expr]` del cuerpo del epílogo.
        let mut reads: Vec<(String, Expr)> = Vec::new();
        for &nid in nodes {
            for_each_expr_in_kind(&self.module.node(nid).kind, &mut |e| {
                fn collect(ex: &Expr, out: &mut Vec<(String, Expr)>) {
                    match ex {
                        Expr::Index(base, idx) => {
                            if let Expr::Var(s) = base.as_ref() {
                                out.push((s.clone(), (**idx).clone()));
                            }
                            collect(base, out);
                            collect(idx, out);
                        }
                        Expr::Field(base, _) => collect(base, out),
                        Expr::Var(_) | Expr::Lit(..) => {}
                    }
                }
                collect(e, &mut reads);
            });
        }

        let mut seen_proven: HashSet<(NodeId, String)> = HashSet::new();
        let mut push_proven = |nid: NodeId, sl: &str| {
            let key = (nid, sl.to_string());
            if seen_proven.insert(key.clone()) {
                proven.push(key);
            }
        };

        let is_lit_poly = |p: &Poly| p.as_lit();
        let single_batch_row = |coef: &[Poly], dim: usize| -> Option<(Option<usize>, u64)> {
            let stride = coef[dim].as_lit()?;
            if stride == 0 {
                return None;
            }
            let mut batch: Option<usize> = None;
            for (t, c) in coef.iter().enumerate() {
                if t == dim || c.is_zero() {
                    continue;
                }
                if t == g.m || t == g.n || batch.is_some() {
                    return None;
                }
                batch = Some(t);
            }
            Some((batch, stride))
        };

        for (sl, idx_expr) in reads {
            if sl == out_name || sl == g.a || sl == g.b {
                continue;
            }
            let Expr::Var(idx_var) = idx_expr else { continue };
            let Some(V::Slice(sv)) = kb.vals.get(&sl) else { continue };
            let slen = sv.len.clone();

            // R1 & R2: variable fija en los dígitos (p. ej. sx_s[%t], df[%row]).
            if let Some(&(fid, coef, konst)) = fixed_by_name.get(idx_var.as_str())
                && konst.is_zero()
            {
                if single_digit(coef) == Some(g.m) {
                    // R1: mlo + span <= len(sl).
                    let end = self.gemm_add(kb, st.mlo, st.span, &mut ovf);
                    let c = self.tmp("gr1c");
                    emit(kb, format!("{c} = icmp ule i64 {end}, {slen}"));
                    conds.push(c);
                    push_proven(fid, &sl);
                    continue;
                }
                if single_digit(coef) == Some(g.n) {
                    // La columna (`bias[%o]`, `scale[%o]`): n0 + 16 <= len(sl).
                    let end = self.gemm_add(kb, n0, &NR.to_string(), &mut ovf);
                    let c = self.tmp("gr0c");
                    emit(kb, format!("{c} = icmp ule i64 {end}, {slen}"));
                    conds.push(c);
                    push_proven(fid, &sl);
                    continue;
                }
                if let Some((Some(bt), 1)) = single_batch_row(coef, g.m)
                    && let Some(beta_reg) = v.get(bt).and_then(|x| x.as_deref())
                {
                    let cbt = self.gemm_poly(kb, &coef[bt], &mut ovf)?;
                    let eq = self.tmp("gr2e");
                    emit(kb, format!("{eq} = icmp eq i64 {cbt}, {}", sz.r[g.m]));
                    conds.push(eq);
                    let bbase = self.gemm_mul(kb, beta_reg, &sz.r[g.m].clone(), &mut ovf);
                    let row_end = self.gemm_add(kb, &bbase, st.mlo, &mut ovf);
                    let row_end = self.gemm_add(kb, &row_end, st.span, &mut ovf);
                    let c = self.tmp("gr2c");
                    emit(kb, format!("{c} = icmp ule i64 {row_end}, {slen}"));
                    conds.push(c);
                    push_proven(fid, &sl);
                    continue;
                }
            }

            let Some(&def_id) = def_by_name.get(idx_var.as_str()) else { continue };
            let def_node = self.module.node(def_id);
            let NodeKind::PrimOp { name, args, .. } = &def_node.kind else { continue };

            // R3: `idx[i + (L - 1) - j]`.
            if name == "u64.sub"
                && let [Expr::Var(xv), Expr::Var(yv)] = args.as_slice()
                && let Some(&(_, ycoef, ykonst)) = fixed_by_name.get(yv.as_str())
                && ykonst.is_zero()
                && single_digit(ycoef) == Some(g.n)
                && let Some(&xid) = def_by_name.get(xv.as_str())
                && let NodeKind::PrimOp { name: xname, args: xargs, .. } = &self.module.node(xid).kind
                && xname == "u64.add"
                && let [Expr::Var(xa), Expr::Var(xb)] = xargs.as_slice()
            {
                let mut matched_r3 = None;
                for (iv, lv) in [(xa, xb), (xb, xa)] {
                    if let Some(&(_, icoef, ikonst)) = fixed_by_name.get(iv.as_str())
                        && ikonst.is_zero()
                        && single_digit(icoef) == Some(g.m)
                    {
                        if let Some(V::S(lreg, _)) = kb.vals.get(lv)
                            && let Some(IdxDef::Dec(len_l)) = kb.idx_defs.get(lreg)
                        {
                            matched_r3 = Some(len_l.clone());
                            break;
                        }
                        // También busca `%lm1 = u64.sub(l, 1)` en el cuerpo de la función
                        // envolvente (en workers extraídos `%lm1` entra como parámetro).
                        let fn_nodes = &self.module.region(self.func.body).nodes;
                        if let Some(l_reg) = fn_nodes.iter().find_map(|&fid| {
                            let fn_node = self.module.node(fid);
                            if fn_node.bindings.first().map(String::as_str) != Some(lv.as_str()) {
                                return None;
                            }
                            let NodeKind::PrimOp { name: fname, args: fargs, .. } = &fn_node.kind else {
                                return None;
                            };
                            if fname != "u64.sub" {
                                return None;
                            }
                            let [Expr::Var(lvar), one] = fargs.as_slice() else {
                                return None;
                            };
                            if lit_u64(one) != Some(1) {
                                return None;
                            }
                            match kb.vals.get(lvar) {
                                Some(V::S(r, _)) => Some(r.clone()),
                                _ => None,
                            }
                        }) {
                            matched_r3 = Some(l_reg);
                            break;
                        }
                    }
                }
                if let Some(len_l) = matched_r3 {
                    let l_m = sz.r[g.m].clone();
                    let l_n = sz.r[g.n].clone();
                    let (eq1, eq2, ge1) = (self.tmp("gr3e"), self.tmp("gr3e"), self.tmp("gr3g"));
                    emit(kb, format!("{eq1} = icmp eq i64 {l_m}, {l_n}"));
                    emit(kb, format!("{eq2} = icmp eq i64 {len_l}, {l_m}"));
                    emit(kb, format!("{ge1} = icmp uge i64 {l_m}, 1"));
                    let two_l = self.gemm_mul(kb, &l_m, "2", &mut ovf);
                    let need = self.tmp("gr3n");
                    emit(kb, format!("{need} = sub i64 {two_l}, 1"));
                    let le = self.tmp("gr3l");
                    emit(kb, format!("{le} = icmp ule i64 {need}, {slen}"));
                    conds.extend([eq1, eq2, ge1, le]);
                    push_proven(def_id, &sl);
                    continue;
                }
            }

            // R4: `s[(beta*R + dim)*stride + (r & mask)]` (`c2p`/`p2c`).
            if name == "u64.add"
                && let [Expr::Var(xa), Expr::Var(xb)] = args.as_slice()
            {
                let mut matched_r4 = false;
                for (bv, mv) in [(xa, xb), (xb, xa)] {
                    let Some(&mid) = def_by_name.get(mv.as_str()) else { continue };
                    let NodeKind::PrimOp { name: mname, args: margs, .. } = &self.module.node(mid).kind else { continue };
                    if mname != "u64.and" {
                        continue;
                    }
                    let mask = match margs.as_slice() {
                        [_, Expr::Lit(Literal::UInt(m), _)] | [Expr::Lit(Literal::UInt(m), _), _] => *m,
                        [_, Expr::Var(mv2)] => match self.module.node(*def_by_name.get(mv2.as_str()).unwrap_or(&mid)).kind {
                            NodeKind::Const { lit: Literal::UInt(m), .. } => m,
                            _ => continue,
                        },
                        _ => continue,
                    };
                    let Some(need_stride) = mask.checked_add(1) else { continue };
                    let Some(&(_, bcoef, bkonst)) = fixed_by_name.get(bv.as_str()) else { continue };
                    if !bkonst.is_zero() {
                        continue;
                    }
                    for (dim, end_dim) in [(g.m, None), (g.n, Some(n0))] {
                        if let Some((bt_opt, stride)) = single_batch_row(bcoef, dim)
                            && stride >= need_stride
                        {
                            let mut row_end = if let Some(n_start) = end_dim {
                                self.gemm_add(kb, n_start, &NR.to_string(), &mut ovf)
                            } else {
                                self.gemm_add(kb, st.mlo, st.span, &mut ovf)
                            };
                            if let Some(bt) = bt_opt {
                                let Some(beta_reg) = v.get(bt).and_then(|x| x.as_deref()) else { continue };
                                let cbt = self.gemm_poly(kb, &bcoef[bt], &mut ovf)?;
                                let expected = self.gemm_mul(kb, &sz.r[dim].clone(), &stride.to_string(), &mut ovf);
                                let eq = self.tmp("gr4e");
                                emit(kb, format!("{eq} = icmp eq i64 {cbt}, {expected}"));
                                conds.push(eq);
                                let bbase = self.gemm_mul(kb, beta_reg, &sz.r[dim].clone(), &mut ovf);
                                row_end = self.gemm_add(kb, &bbase, &row_end, &mut ovf);
                            }
                            let _ = is_lit_poly(&bcoef[dim]);
                            let max_off = self.gemm_mul(kb, &row_end, &stride.to_string(), &mut ovf);
                            let le = self.tmp("gr4l");
                            emit(kb, format!("{le} = icmp ule i64 {max_off}, {slen}"));
                            conds.push(le);
                            push_proven(def_id, &sl);
                            matched_r4 = true;
                            break;
                        }
                    }
                    if matched_r4 {
                        break;
                    }
                }
                let _ = matched_r4;
            }
        }

        if let Some(ovf_bits) = ovf {
            for f in ovf_bits {
                let nf = self.tmp("ghnf");
                emit(kb, format!("{nf} = xor i1 {f}, true"));
                conds.push(nf);
            }
        }
        Ok((conds, proven))
    }

    /// Resto del cuerpo para cada elemento de la franja: paneles `p0..p1`, con `mc`
    /// filas cada uno.
    #[allow(clippy::too_many_arguments)]
    fn gemm_strip_epilogue(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, v: &mut [Option<String>], st: &Strip, out_sv: &SliceV) -> LResult<()> {
        let (strip, mc, mlo, span, p0, p1, obase) = (st.strip, st.mc, st.mlo, st.span, st.p0, st.p1, st.obase);
        let clamped = self.clamped_col_nodes(kb, lp, g);
        let start = st.placed.map_or(p0, |w| &w.left);
        let fp = self.loop_begin(kb, start, p1, "i64", false, &[], &[], lp.body);
        let mut from = "0".to_string();
        if let Some((w, rows)) = st.placed.and_then(|w| Some((w, w.rows.as_ref()?))) {
            let here = self.tmp("gwh");
            from = self.tmp("gwf");
            emit(kb, format!("{here} = icmp ult i64 {}, {}", fp.iv, w.to));
            emit(kb, format!("{from} = select i1 {here}, i64 {rows}, i64 0"));
        }
        let from = from.as_str();
        let (n0, cols0) = (self.tmp("gn0"), self.tmp("gcl"));
        emit(kb, format!("{n0} = mul i64 {}, {NR}", fp.iv));
        emit(kb, format!("{cols0} = sub i64 {}, {n0}", sz.r[g.n]));
        let cols = self.umin(kb, &cols0, &NR.to_string());
        let (pl, plm) = (self.tmp("gpl"), self.tmp("gplm"));
        emit(kb, format!("{pl} = sub i64 {}, {p0}", fp.iv));
        emit(kb, format!("{plm} = mul i64 {pl}, {}", mc * NR));
        // Paneles completos con 16 columnas fijas (LLVM vectoriza el bucle entero; con un
        // número de vueltas desconocido pide al menos 32 y se queda en el resto escalar)
        // y el borde aparte.
        let (full, l_full, l_part, l_join) = (self.tmp("gfull"), self.lbl("gfull"), self.lbl("gpart"), self.lbl("gjoin"));
        emit(kb, format!("{full} = icmp eq i64 {cols}, {NR}"));
        emit(kb, format!("br i1 {full}, label %{l_full}, label %{l_part}"));
        block(kb, &l_full);
        let (hoist_conds, hoist_proven) = self.epilogue_hoist_checks(kb, lp, g, sz, v, st, &n0, &out_sv.name)?;
        if !clamped.is_empty() || !hoist_conds.is_empty() {
            let mut inb = self.tmp("gcinb");
            emit(kb, format!("{inb} = icmp eq i1 true, true"));
            if !clamped.is_empty() {
                let cend = self.tmp("gcend");
                emit(kb, format!("{cend} = add i64 {n0}, {NR}"));
                let mut seen_lens = HashSet::new();
                for (_, _, slen) in &clamped {
                    if seen_lens.insert(slen.as_str()) {
                        let c = self.tmp("gcb");
                        let a = self.tmp("gcinb");
                        emit(kb, format!("{c} = icmp ule i64 {cend}, {slen}"));
                        emit(kb, format!("{a} = and i1 {inb}, {c}"));
                        inb = a;
                    }
                }
            }
            for hc in &hoist_conds {
                let a = self.tmp("gcinb");
                emit(kb, format!("{a} = and i1 {inb}, {hc}"));
                inb = a;
            }
            let (l_fast, l_slow) = (self.lbl("gfull_fast"), self.lbl("gfull_slow"));
            emit(kb, format!("br i1 {inb}, label %{l_fast}, label %{l_slow}"));
            let unclamp: Vec<(NodeId, String)> = clamped.iter().map(|(id, sl, _)| (*id, sl.clone())).collect();
            for (lbl, uc, use_hoist) in [(l_fast, unclamp.as_slice(), true), (l_slow, &[][..], false)] {
                block(kb, &lbl);
                let snap = (kb.vals.clone(), kb.proven.clone(), kb.pending.clone(), kb.len_of.clone(), kb.proven_nodes.clone());
                if use_hoist {
                    for (nid, sl) in &hoist_proven {
                        kb.proven_nodes.entry(*nid).or_default().push(sl.clone());
                    }
                }
                let ep = Epilogue { strip, from, plm: &plm, mlo, span, n0: &n0, cols: &NR.to_string(), obase };
                self.gemm_epilogue(kb, lp, g, sz, v, &ep, out_sv, uc)?;
                (kb.vals, kb.proven, kb.pending, kb.len_of, kb.proven_nodes) = snap;
                emit(kb, format!("br label %{l_join}"));
            }
        } else {
            let snap = (kb.vals.clone(), kb.proven.clone(), kb.pending.clone(), kb.len_of.clone(), kb.proven_nodes.clone());
            let ep = Epilogue { strip, from, plm: &plm, mlo, span, n0: &n0, cols: &NR.to_string(), obase };
            self.gemm_epilogue(kb, lp, g, sz, v, &ep, out_sv, &[])?;
            (kb.vals, kb.proven, kb.pending, kb.len_of, kb.proven_nodes) = snap;
            emit(kb, format!("br label %{l_join}"));
        }
        block(kb, &l_part);
        let snap = (kb.vals.clone(), kb.proven.clone(), kb.pending.clone(), kb.len_of.clone(), kb.proven_nodes.clone());
        let ep = Epilogue { strip, from, plm: &plm, mlo, span, n0: &n0, cols: &cols, obase };
        self.gemm_epilogue(kb, lp, g, sz, v, &ep, out_sv, &[])?;
        (kb.vals, kb.proven, kb.pending, kb.len_of, kb.proven_nodes) = snap;
        emit(kb, format!("br label %{l_join}"));
        block(kb, &l_join);
        self.loop_end(kb, fp, &[]);
        Ok(())
    }

    /// Empaquetado de A para SME: unidades `beta·⌈M/SR⌉ + q`. Panel `q` del lote `beta`:
    /// `ap[(u·K + d)·SR + s] = A[aoff + (q·SR + s)·am + d·ad]`, ceros fuera de M.
    pub(super) fn gemm_pack_a_body(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm) -> LResult<()> {
        let sz = self.gemm_sizes(kb, lp, g, &mut None)?;
        let (aptr, _) = self.slice_ptr(kb, &g.a)?;
        let am = self.gemm_poly(kb, &g.a_coef[g.m], &mut None)?;
        let ad = self.gemm_poly(kb, &g.a_d, &mut None)?;
        let nap = self.ceil_div(kb, &sz.r[g.m].clone(), SR);
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], lp.body);
        let u = f.iv.clone();
        let (q, beta) = (self.tmp("gq"), self.tmp("gbeta"));
        emit(kb, format!("{q} = urem i64 {u}, {nap}"));
        emit(kb, format!("{beta} = udiv i64 {u}, {nap}"));
        let v = self.gemm_batch_digits(kb, g, &sz, &beta);
        let aoff = self.gemm_affine(kb, &g.a_coef, &g.a_konst, &v)?;
        if g.kind != GemmKind::F32 {
            let m0 = self.tmp("gm0");
            emit(kb, format!("{m0} = mul i64 {q}, {SR}"));
            self.gemm_pack_panel_wide(kb, lp, g.kind, &aptr, &aoff, &am, &ad, &sz.r[g.m], &sz.k, &m0, "%ap", &u, SR)?;
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        let (uk, ukn, dst0, m0) = (self.tmp("guk"), self.tmp("gukn"), self.tmp("gdst"), self.tmp("gm0"));
        emit(kb, format!("{uk} = mul i64 {u}, {}", sz.k));
        emit(kb, format!("{ukn} = mul i64 {uk}, {SR}"));
        emit(kb, format!("{dst0} = getelementptr inbounds float, ptr %ap, i64 {ukn}"));
        emit(kb, format!("{m0} = mul i64 {q}, {SR}"));
        if g.a_d.as_lit() == Some(1) {
            // Filas de A contiguas en d (`nn.Linear`, las probabilidades de la atención):
            // se transponen en ZA, 16 × 16 de una vez.
            let (mm, o, src, rows0) = (self.tmp("gmm"), self.tmp("go"), self.tmp("gsrc"), self.tmp("grw"));
            emit(kb, format!("{mm} = mul i64 {m0}, {am}"));
            emit(kb, format!("{o} = add i64 {aoff}, {mm}"));
            emit(kb, format!("{src} = getelementptr inbounds float, ptr {aptr}, i64 {o}"));
            emit(kb, format!("{rows0} = sub i64 {}, {m0}", sz.r[g.m]));
            let rows = self.umin(kb, &rows0, &SR.to_string());
            let tk = self.gemm_transpose_kernel(SR);
            emit(kb, format!("call void @{tk}(ptr {src}, i64 {am}, i64 {rows}, i64 {}, ptr {dst0}, i64 {SR})", sz.k));
            self.loop_end(kb, f, &[]);
            return Ok(());
        }
        // s fuera y d dentro: con d contiguo en A (`nn.Linear`) se lee seguido.
        let fs = self.loop_begin(kb, "0", &SR.to_string(), "i64", false, &[], &[], lp.body);
        let (m, valid, mm, row, rows) = (self.tmp("gm"), self.tmp("gval"), self.tmp("gmm"), self.tmp("grow"), self.tmp("grows"));
        emit(kb, format!("{m} = add i64 {m0}, {}", fs.iv));
        emit(kb, format!("{valid} = icmp ult i64 {m}, {}", sz.r[g.m]));
        emit(kb, format!("{mm} = mul i64 {m}, {am}"));
        emit(kb, format!("{row} = add i64 {aoff}, {mm}"));
        // Fuera de M se lee la fila 0 del lote (siempre dentro) y se guarda un cero.
        emit(kb, format!("{rows} = select i1 {valid}, i64 {row}, i64 {aoff}"));
        let fd = self.loop_begin(kb, "0", &sz.k, "i64", false, &[], &[], lp.body);
        let (db, ix, src, x, sel) = (self.tmp("gdb"), self.tmp("gix"), self.tmp("gsrc"), self.tmp("gx"), self.tmp("gsel"));
        emit(kb, format!("{db} = mul i64 {}, {ad}", fd.iv));
        emit(kb, format!("{ix} = add i64 {rows}, {db}"));
        emit(kb, format!("{src} = getelementptr inbounds float, ptr {aptr}, i64 {ix}"));
        emit(kb, format!("{x} = load float, ptr {src}, align 4"));
        emit(kb, format!("{sel} = select i1 {valid}, float {x}, float 0.0"));
        let (o, os, dst) = (self.tmp("go"), self.tmp("gos"), self.tmp("gdp"));
        emit(kb, format!("{o} = mul i64 {}, {SR}", fd.iv));
        emit(kb, format!("{os} = add i64 {o}, {}", fs.iv));
        emit(kb, format!("{dst} = getelementptr inbounds float, ptr {dst0}, i64 {os}"));
        emit(kb, format!("store float {sel}, ptr {dst}, align 4"));
        self.loop_end(kb, fd, &[]);
        self.loop_end(kb, fs, &[]);
        self.loop_end(kb, f, &[]);
        Ok(())
    }

    /// Empaqueta un panel `w` (`NR=16` o `SR=32`) de entrada `f16` (`wide=2`) o `i8`
    /// (`wide=4`) en `[⌈K/wide⌉, w, wide]` (4 bytes por grupo de `wide` elementos). Con
    /// `d_stride == 1` y `stride % wide == 0`, los `K / wide` grupos completos se
    /// transponen en ZA con `osir.gemm.sme.packt` (32 bits por palabra).
    #[allow(clippy::too_many_arguments)]
    fn gemm_pack_panel_wide(
        &mut self,
        kb: &mut Body,
        lp: &LoopParts,
        kind: GemmKind,
        src_ptr: &str,
        base_off: &str,
        stride: &str,
        d_stride: &str,
        total_rows: &str,
        k: &str,
        row0: &str,
        dst_base: &str,
        u: &str,
        w: u64,
    ) -> LResult<()> {
        let wide = kind.wide();
        let in_ty = kind.in_ty();
        let align = kind.in_align();
        let zero = kind.zero();
        let k_grp = self.ceil_div(kb, k, wide);
        let (uk, ukw, dst0) = (self.tmp("guk"), self.tmp("gukw"), self.tmp("gdst"));
        emit(kb, format!("{uk} = mul i64 {u}, {k_grp}"));
        emit(kb, format!("{ukw} = mul i64 {uk}, {w}"));
        emit(kb, format!("{dst0} = getelementptr inbounds i32, ptr {dst_base}, i64 {ukw}"));
        let (s_left, is_d1, al_mask, al_ok, fast_cond) = (self.tmp("gsl"), self.tmp("gd1"), self.tmp("gam"), self.tmp("gao"), self.tmp("gpf"));
        emit(kb, format!("{s_left} = sub i64 {total_rows}, {row0}"));
        let rows = self.umin(kb, &s_left, &w.to_string());
        emit(kb, format!("{is_d1} = icmp eq i64 {d_stride}, 1"));
        emit(kb, format!("{al_mask} = and i64 {stride}, {}", wide - 1));
        emit(kb, format!("{al_ok} = icmp eq i64 {al_mask}, 0"));
        emit(kb, format!("{fast_cond} = and i1 {is_d1}, {al_ok}"));
        let (l_fast, l_tail, l_slow, l_done) = (self.lbl("gpf"), self.lbl("gpt"), self.lbl("gps"), self.lbl("gpd"));
        emit(kb, format!("br i1 {fast_cond}, label %{l_fast}, label %{l_slow}"));

        // Ruta rápida: transposición ZA de los `k_full = K / wide` grupos de 32 bits.
        block(kb, &l_fast);
        let (k_full, has_full, l_tr, l_tr_d) = (self.tmp("gkf"), self.tmp("ghf"), self.lbl("gptr"), self.lbl("gptrd"));
        emit(kb, format!("{k_full} = lshr i64 {k}, {}", wide.trailing_zeros()));
        emit(kb, format!("{has_full} = icmp ne i64 {k_full}, 0"));
        emit(kb, format!("br i1 {has_full}, label %{l_tr}, label %{l_tr_d}"));
        block(kb, &l_tr);
        let (rm, ro, sp, stw) = (self.tmp("grm"), self.tmp("gro"), self.tmp("gsp"), self.tmp("gstw"));
        emit(kb, format!("{rm} = mul i64 {row0}, {stride}"));
        emit(kb, format!("{ro} = add i64 {base_off}, {rm}"));
        emit(kb, format!("{sp} = getelementptr inbounds {in_ty}, ptr {src_ptr}, i64 {ro}"));
        emit(kb, format!("{stw} = lshr i64 {stride}, {}", wide.trailing_zeros()));
        let tk = self.gemm_sme_pack_kernel();
        emit(kb, format!("call void @{tk}(ptr {sp}, i64 {stw}, i64 {rows}, i64 {k_full}, ptr {dst0}, i64 {w})"));
        emit(kb, format!("br label %{l_tr_d}"));
        block(kb, &l_tr_d);
        let (rem, has_rem) = (self.tmp("grem"), self.tmp("ghr"));
        emit(kb, format!("{rem} = and i64 {k}, {}", wide - 1));
        emit(kb, format!("{has_rem} = icmp ne i64 {rem}, 0"));
        emit(kb, format!("br i1 {has_rem}, label %{l_tail}, label %{l_done}"));
        block(kb, &l_tail);
        let (kf_w, dst_tail, d_base) = (self.tmp("gkfw"), self.tmp("gdtl"), self.tmp("gdb"));
        emit(kb, format!("{kf_w} = mul i64 {k_full}, {}", w * wide));
        emit(kb, format!("{dst_tail} = getelementptr inbounds {in_ty}, ptr {dst0}, i64 {kf_w}"));
        emit(kb, format!("{d_base} = mul i64 {k_full}, {wide}"));
        let fs = self.loop_begin(kb, "0", &w.to_string(), "i64", false, &[], &[], lp.body);
        let (ridx, rval, rm2, row2, srow) = (self.tmp("gri"), self.tmp("grv"), self.tmp("grm2"), self.tmp("grw2"), self.tmp("gsrw"));
        emit(kb, format!("{ridx} = add i64 {row0}, {}", fs.iv));
        emit(kb, format!("{rval} = icmp ult i64 {ridx}, {total_rows}"));
        emit(kb, format!("{rm2} = mul i64 {ridx}, {stride}"));
        emit(kb, format!("{row2} = add i64 {base_off}, {rm2}"));
        emit(kb, format!("{srow} = select i1 {rval}, i64 {row2}, i64 {base_off}"));
        let fsub = self.loop_begin(kb, "0", &wide.to_string(), "i64", false, &[], &[], lp.body);
        let (sval, ok, d_cl, dp, srcp, x, sel, ds, doff, outp) = (
            self.tmp("gsv"), self.tmp("gok"), self.tmp("gdc"), self.tmp("gdp"),
            self.tmp("gsrp"), self.tmp("gx"), self.tmp("gsel"), self.tmp("gds"),
            self.tmp("gdo"), self.tmp("gop"),
        );
        emit(kb, format!("{sval} = icmp ult i64 {}, {rem}", fsub.iv));
        emit(kb, format!("{ok} = and i1 {rval}, {sval}"));
        emit(kb, format!("{d_cl} = select i1 {ok}, i64 {}, i64 0", fsub.iv));
        emit(kb, format!("{dp} = add i64 {d_base}, {d_cl}"));
        let ix = self.tmp("gix");
        emit(kb, format!("{ix} = add i64 {srow}, {dp}"));
        emit(kb, format!("{srcp} = getelementptr inbounds {in_ty}, ptr {src_ptr}, i64 {ix}"));
        emit(kb, format!("{x} = load {in_ty}, ptr {srcp}, align {align}"));
        emit(kb, format!("{sel} = select i1 {ok}, {in_ty} {x}, {in_ty} {zero}"));
        emit(kb, format!("{ds} = mul i64 {}, {wide}", fs.iv));
        emit(kb, format!("{doff} = add i64 {ds}, {}", fsub.iv));
        emit(kb, format!("{outp} = getelementptr inbounds {in_ty}, ptr {dst_tail}, i64 {doff}"));
        emit(kb, format!("store {in_ty} {sel}, ptr {outp}, align {align}"));
        self.loop_end(kb, fsub, &[]);
        self.loop_end(kb, fs, &[]);
        emit(kb, format!("br label %{l_done}"));

        // Ruta general escalar (stride no múltiplo de `wide` o `d_stride != 1`).
        block(kb, &l_slow);
        let fs = self.loop_begin(kb, "0", &w.to_string(), "i64", false, &[], &[], lp.body);
        let (ridx, rval, rm2, row2, srow) = (self.tmp("gri"), self.tmp("grv"), self.tmp("grm2"), self.tmp("grw2"), self.tmp("gsrw"));
        emit(kb, format!("{ridx} = add i64 {row0}, {}", fs.iv));
        emit(kb, format!("{rval} = icmp ult i64 {ridx}, {total_rows}"));
        emit(kb, format!("{rm2} = mul i64 {ridx}, {stride}"));
        emit(kb, format!("{row2} = add i64 {base_off}, {rm2}"));
        emit(kb, format!("{srow} = select i1 {rval}, i64 {row2}, i64 {base_off}"));
        let fg = self.loop_begin(kb, "0", &k_grp, "i64", false, &[], &[], lp.body);
        let (g_d0, gw_base, g_dst) = (self.tmp("ggd"), self.tmp("ggw"), self.tmp("gds"));
        emit(kb, format!("{g_d0} = mul i64 {}, {wide}", fg.iv));
        emit(kb, format!("{gw_base} = mul i64 {}, {}", fg.iv, w * wide));
        let sw = self.tmp("gswo");
        emit(kb, format!("{sw} = mul i64 {}, {wide}", fs.iv));
        emit(kb, format!("{g_dst} = add i64 {gw_base}, {sw}"));
        let fsub = self.loop_begin(kb, "0", &wide.to_string(), "i64", false, &[], &[], lp.body);
        let (d, dval, ok, d_cl, d_off, ix, sp, x, sel, doff, outp) = (
            self.tmp("gd"), self.tmp("gdv"), self.tmp("gok"), self.tmp("gdc"),
            self.tmp("gdf"), self.tmp("gix"), self.tmp("gsp"), self.tmp("gx"),
            self.tmp("gsel"), self.tmp("gdo"), self.tmp("gop"),
        );
        emit(kb, format!("{d} = add i64 {g_d0}, {}", fsub.iv));
        emit(kb, format!("{dval} = icmp ult i64 {d}, {k}"));
        emit(kb, format!("{ok} = and i1 {rval}, {dval}"));
        emit(kb, format!("{d_cl} = select i1 {ok}, i64 {d}, i64 0"));
        emit(kb, format!("{d_off} = mul i64 {d_cl}, {d_stride}"));
        emit(kb, format!("{ix} = add i64 {srow}, {d_off}"));
        emit(kb, format!("{sp} = getelementptr inbounds {in_ty}, ptr {src_ptr}, i64 {ix}"));
        emit(kb, format!("{x} = load {in_ty}, ptr {sp}, align {align}"));
        emit(kb, format!("{sel} = select i1 {ok}, {in_ty} {x}, {in_ty} {zero}"));
        emit(kb, format!("{doff} = add i64 {g_dst}, {}", fsub.iv));
        emit(kb, format!("{outp} = getelementptr inbounds {in_ty}, ptr {dst0}, i64 {doff}"));
        emit(kb, format!("store {in_ty} {sel}, ptr {outp}, align {align}"));
        self.loop_end(kb, fsub, &[]);
        self.loop_end(kb, fg, &[]);
        self.loop_end(kb, fs, &[]);
        emit(kb, format!("br label %{l_done}"));

        block(kb, &l_done);
        Ok(())
    }

    /// Bloques con SME: la misma unidad que [`Self::gemm_tiles_body`], pero los `mc × pg·NR`
    /// productos los hace una sola llamada en modo streaming (teselas de ZA con `FMOPA`,
    /// `FMOPA.wide.nxv8f16` o `SMOPA.wide.nxv16i8`).
    pub(super) fn gemm_tiles_sme_body(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm) -> LResult<()> {
        let (mc, _, pg) = self.gemm_tune(true);
        // Los paneles van de dos en dos: con un número impar, el último par escribe en
        // un panel de más de la franja, que el epílogo no lee.
        let pge = pg + (pg & 1);
        let sz = self.gemm_sizes(kb, lp, g, &mut None)?;
        let k_grp = if g.kind == GemmKind::F32 { sz.k.clone() } else { self.ceil_div(kb, &sz.k.clone(), g.kind.wide()) };
        let nap = self.ceil_div(kb, &sz.r[g.m].clone(), SR);
        let mk = self.gemm_sme_kernel_for(g.kind);
        let acc_ty = g.kind.acc_ty();
        let strip = self.tmp("gstrip");
        let _ = writeln!(kb.entry_allocas, "  {strip} = alloca [{} x {acc_ty}], align 64", mc * NR * pge);
        let out_sv = self.slice_of(kb, &lp.out_slice)?;
        let whole_out = self.gemm_sums_fit(g, &out_sv)?;
        // Con más cuerpo que la suma, se aplica cada `LATE_BYTES` de salida.
        let late = whole_out && !self.gemm_stores_sum(g, lp, &out_sv)?;
        let fg = late.then(|| {
            let [n, up, end, base, top] = ["gwu", "gwu", "gwu", "gwu", "gwu"].map(|n| self.tmp(n));
            let units = (LATE_BYTES / (mc * NR * pg * 4)).max(1);
            emit(kb, format!("{n} = sub i64 %hi, %lo"));
            let groups = self.ceil_div(kb, &n, units);
            let f = self.loop_begin(kb, "0", &groups, "i64", false, &[], &[], lp.body);
            emit(kb, format!("{up} = mul i64 {}, {units}", f.iv));
            emit(kb, format!("{base} = add i64 %lo, {up}"));
            emit(kb, format!("{top} = add i64 {base}, {units}"));
            emit(kb, format!("{end} = call i64 @llvm.umin.i64(i64 {top}, i64 %hi)"));
            (f, base, end)
        });
        let (lo, hi) = fg.as_ref().map_or(("%lo", "%hi"), |(_, a, b)| (a, b));
        for after in [false, true] {
            if after && !late {
                break;
            }
            let f = self.loop_begin(kb, lo, hi, "i64", false, &[], &[], lp.body);
            let u = f.iv.clone();
            let [mb, pgi, beta] = self.gemm_unit_digits(kb, &sz, &u, true);
            let mut v = self.gemm_batch_digits(kb, g, &sz, &beta);
            let mut obase = "0".to_string();
            for t in g.batch() {
                let x = v[t].clone().expect("batch digit");
                let p = self.gemm_mul(kb, &sz.c[t].clone(), &x, &mut None);
                obase = self.gemm_add(kb, &obase, &p, &mut None);
            }
            let (mlo, mhi0) = (self.tmp("gmlo"), self.tmp("gmhi"));
            emit(kb, format!("{mlo} = mul i64 {mb}, {mc}"));
            emit(kb, format!("{mhi0} = add i64 {mlo}, {mc}"));
            let mhi = self.umin(kb, &mhi0, &sz.r[g.m].clone());
            let span = self.tmp("gspan");
            emit(kb, format!("{span} = sub i64 {mhi}, {mlo}"));
            let (p0, p1x) = (self.tmp("gp0"), self.tmp("gp1"));
            emit(kb, format!("{p0} = mul i64 {pgi}, {pg}"));
            emit(kb, format!("{p1x} = add i64 {p0}, {pg}"));
            let p1 = self.umin(kb, &p1x, &sz.npan.clone());
            if after {
                let rows = self.tmp("gwr");
                emit(kb, format!("{rows} = and i64 {span}, {}", -(SR as i64)));
                let w = self.gemm_place(kb, g, &sz, &out_sv, (&p0, &p1), (&mlo, &obase), NR, None, None, true)?;
                // De pocas en pocas filas: todas las de la unidad, con una zancada múltiplo de
                // 4 KiB, caen en los mismos conjuntos de la L1 y se echan unas a otras.
                let [nb, at, from] = ["gwr", "gwr", "gwr"].map(|n| self.tmp(n));
                emit(kb, format!("{nb} = udiv i64 {rows}, {LATE_ROWS}"));
                let fb = self.loop_begin(kb, "0", &nb, "i64", false, &[], &[], lp.body);
                emit(kb, format!("{at} = mul i64 {}, {LATE_ROWS}", fb.iv));
                emit(kb, format!("{from} = add i64 {mlo}, {at}"));
                let span = LATE_ROWS.to_string();
                let st = Strip { strip: None, mc, mlo: &from, span: &span, p0: &p0, p1: &w.to, obase: &obase, placed: None };
                self.gemm_strip_epilogue(kb, lp, g, &sz, &mut v, &st, &out_sv)?;
                self.loop_end(kb, fb, &[]);
                self.loop_end(kb, f, &[]);
                continue;
            }
            let ngr = self.ceil_div(kb, &span, SR);
            let npl = self.tmp("gnpl");
            emit(kb, format!("{npl} = sub i64 {p1}, {p0}"));
            // Paneles de B del grupo: bp + ((beta·npan + p0)·k_grp)·NR palabras de 32 bits.
            let (bx, by, bz, bpp) = (self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbb"), self.tmp("gbpp"));
            emit(kb, format!("{bx} = mul i64 {beta}, {}", sz.npan));
            emit(kb, format!("{by} = add i64 {bx}, {p0}"));
            emit(kb, format!("{bz} = mul i64 {by}, {k_grp}"));
            let bzn = self.tmp("gbzn");
            emit(kb, format!("{bzn} = mul i64 {bz}, {NR}"));
            emit(kb, format!("{bpp} = getelementptr inbounds i32, ptr %bp, i64 {bzn}"));
            // Paneles de A del bloque: ap + ((beta·nap + mlo/SR)·k_grp)·SR palabras de 32 bits.
            let (ax, aq, ay, az, azn, app) = (self.tmp("gab"), self.tmp("gaq"), self.tmp("gab"), self.tmp("gab"), self.tmp("gazn"), self.tmp("gapp"));
            emit(kb, format!("{ax} = mul i64 {beta}, {nap}"));
            emit(kb, format!("{aq} = udiv i64 {mlo}, {SR}"));
            emit(kb, format!("{ay} = add i64 {ax}, {aq}"));
            emit(kb, format!("{az} = mul i64 {ay}, {k_grp}"));
            emit(kb, format!("{azn} = mul i64 {az}, {SR}"));
            emit(kb, format!("{app} = getelementptr inbounds i32, ptr %ap, i64 {azn}"));
            let placed = self.gemm_sme_tiles(kb, g, &sz, &out_sv, &mk, [&app, &bpp, &strip], &k_grp, [&ngr, &npl, &span], (&p0, &p1), (&mlo, &obase), whole_out)?;
            let st = Strip { strip: Some(&strip), mc, mlo: &mlo, span: &span, p0: &p0, p1: &p1, obase: &obase, placed: placed.as_ref() };
            self.gemm_strip_epilogue(kb, lp, g, &sz, &mut v, &st, &out_sv)?;
            self.loop_end(kb, f, &[]);
        }
        if let Some((f, ..)) = fg {
            self.loop_end(kb, f, &[]);
        }
        Ok(())
    }

    /// Núcleo que transpone un panel con d contiguo: con SME, el de ZA
    /// ([`Self::gemm_sme_pack_kernel`]); si no, el de registros ([`Self::gemm_pack_t8_kernel`]).
    /// En el M4, con la máquina cargada, los dos quedaron a ±5 % y se queda el de ZA, el
    /// que se midió con calma (docs/07 §5.77).
    fn gemm_transpose_kernel(&mut self, w: u64) -> String {
        if self.plan.gemm_sme { self.gemm_sme_pack_kernel() } else { Self::gemm_pack_t8_kernel(&mut self.decls, w, Stored::F32) }
    }

    /// Transposición en registros: `dst[d·w + r] = src[r·stride + d]` para las `w` filas
    /// (múltiplo de 8; las que pasan de `rows` son ceros) y `d < k`. Cada grupo de 8 filas
    /// se lee de 8 en 8 columnas y se transpone como un bloque de 8 × 8 con
    /// `shufflevector` (en x86, `vunpcklps`/`vunpckhps`, `vshufps` y `vperm2f128`); las
    /// columnas que sobran de `k` van de una en una. Es una copia: los mismos bits.
    fn gemm_pack_t8_kernel(decls: &mut BTreeSet<String>, w: u64, stored: Stored) -> String {
        let name = format!("osir.gemm.pack.t8x{w}{}", stored.suffix());
        let et = stored.ty();
        let vt = "<8 x float>";
        let mut s = String::new();
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %src, i64 %stride, i64 %rows, i64 %k, ptr noalias %dst, i64 %w) nounwind {{");
        let _ = writeln!(s, "entry:");
        let _ = writeln!(s, "  %rm1 = add i64 %rows, -1");
        for r in 0..w {
            // Fuera de las filas válidas, la última válida (dentro) y un cero.
            let _ = writeln!(s, "  %rc{r} = call i64 @llvm.umin.i64(i64 {r}, i64 %rm1)");
            let _ = writeln!(s, "  %ro{r} = mul i64 %rc{r}, %stride");
            let _ = writeln!(s, "  %p{r} = getelementptr inbounds {et}, ptr %src, i64 %ro{r}");
            let _ = writeln!(s, "  %ok{r} = icmp ult i64 {r}, %rows");
        }
        let _ = writeln!(s, "  %k8 = and i64 %k, -8");
        let _ = writeln!(s, "  %e8 = icmp eq i64 %k8, 0");
        let _ = writeln!(s, "  br i1 %e8, label %tail, label %loop");
        let _ = writeln!(s, "loop:");
        let _ = writeln!(s, "  %d = phi i64 [ 0, %entry ], [ %dn, %loop ]");
        let lo = "<i32 0, i32 8, i32 1, i32 9, i32 4, i32 12, i32 5, i32 13>";
        let hi = "<i32 2, i32 10, i32 3, i32 11, i32 6, i32 14, i32 7, i32 15>";
        let s44 = "<i32 0, i32 1, i32 8, i32 9, i32 4, i32 5, i32 12, i32 13>";
        let see = "<i32 2, i32 3, i32 10, i32 11, i32 6, i32 7, i32 14, i32 15>";
        let p20 = "<i32 0, i32 1, i32 2, i32 3, i32 8, i32 9, i32 10, i32 11>";
        let p31 = "<i32 4, i32 5, i32 6, i32 7, i32 12, i32 13, i32 14, i32 15>";
        for gr in 0..w / 8 {
            let v = |i: u64| format!("%v{}", gr * 8 + i);
            for i in 0..8 {
                let r = gr * 8 + i;
                let _ = writeln!(s, "  %q{r} = getelementptr inbounds {et}, ptr %p{r}, i64 %d");
                let _ = writeln!(s, "{}", stored.load(&format!("%l{r}"), &format!("%q{r}"), 8));
                let _ = writeln!(s, "  %v{r} = select i1 %ok{r}, {vt} %l{r}, {vt} zeroinitializer");
            }
            // t: pares de filas entrelazados; u: cuartetos; c_j: la columna j de las 8 filas.
            for i in 0..4 {
                let (a, b) = (v(2 * i), v(2 * i + 1));
                let _ = writeln!(s, "  %t{gr}_{} = shufflevector {vt} {a}, {vt} {b}, <8 x i32> {lo}", 2 * i);
                let _ = writeln!(s, "  %t{gr}_{} = shufflevector {vt} {a}, {vt} {b}, <8 x i32> {hi}", 2 * i + 1);
            }
            for (o, x, y, m) in [(0, 0, 2, s44), (1, 0, 2, see), (2, 1, 3, s44), (3, 1, 3, see), (4, 4, 6, s44), (5, 4, 6, see), (6, 5, 7, s44), (7, 5, 7, see)] {
                let _ = writeln!(s, "  %u{gr}_{o} = shufflevector {vt} %t{gr}_{x}, {vt} %t{gr}_{y}, <8 x i32> {m}");
            }
            for j in 0..4 {
                let _ = writeln!(s, "  %c{gr}_{j} = shufflevector {vt} %u{gr}_{j}, {vt} %u{gr}_{}, <8 x i32> {p20}", j + 4);
                let _ = writeln!(s, "  %c{gr}_{} = shufflevector {vt} %u{gr}_{j}, {vt} %u{gr}_{}, <8 x i32> {p31}", j + 4, j + 4);
            }
            for j in 0..8 {
                let _ = writeln!(s, "  %dj{gr}_{j} = add i64 %d, {j}");
                let _ = writeln!(s, "  %dw{gr}_{j} = mul i64 %dj{gr}_{j}, {w}");
                let _ = writeln!(s, "  %do{gr}_{j} = add i64 %dw{gr}_{j}, {}", gr * 8);
                let _ = writeln!(s, "  %dp{gr}_{j} = getelementptr inbounds float, ptr %dst, i64 %do{gr}_{j}");
                let _ = writeln!(s, "  store {vt} %c{gr}_{j}, ptr %dp{gr}_{j}, align 4");
            }
        }
        let _ = writeln!(s, "  %dn = add nuw i64 %d, 8");
        let _ = writeln!(s, "  %dd = icmp eq i64 %dn, %k8");
        let _ = writeln!(s, "  br i1 %dd, label %tail, label %loop{}", align_loop(decls));
        let _ = writeln!(s, "tail:");
        let _ = writeln!(s, "  %rest = icmp ult i64 %k8, %k");
        let _ = writeln!(s, "  br i1 %rest, label %tl, label %done");
        let _ = writeln!(s, "tl:");
        let _ = writeln!(s, "  %dt = phi i64 [ %k8, %tail ], [ %dtn, %tl ]");
        let _ = writeln!(s, "  %dtw = mul i64 %dt, {w}");
        for r in 0..w {
            let _ = writeln!(s, "  %sq{r} = getelementptr inbounds {et}, ptr %p{r}, i64 %dt");
            let _ = writeln!(s, "{}", stored.load(&format!("%sx{r}"), &format!("%sq{r}"), 1));
            let _ = writeln!(s, "  %sv{r} = select i1 %ok{r}, float %sx{r}, float 0.0");
            let _ = writeln!(s, "  %so{r} = add i64 %dtw, {r}");
            let _ = writeln!(s, "  %sp{r} = getelementptr inbounds float, ptr %dst, i64 %so{r}");
            let _ = writeln!(s, "  store float %sv{r}, ptr %sp{r}, align 4");
        }
        let _ = writeln!(s, "  %dtn = add nuw i64 %dt, 1");
        let _ = writeln!(s, "  %dtd = icmp eq i64 %dtn, %k");
        let _ = writeln!(s, "  br i1 %dtd, label %done, label %tl");
        let _ = writeln!(s, "done:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        decls.insert("declare i64 @llvm.umin.i64(i64, i64)".into());
        decls.insert(s);
        name
    }

    /// Transposición en ZA, en modo streaming: `dst[d·w + r] = src[r·stride + d]` para las
    /// `w` filas (16 o 32; las que pasan de `rows` son ceros) y `d < k`. Cada bloque de
    /// 16 × 16 entra por filas en la tesela 0 (las posiciones inactivas de la carga quedan a
    /// cero) y sale por columnas.
    fn gemm_sme_pack_kernel(&mut self) -> String {
        let name = "osir.gemm.sme.packt";
        let pt = "<vscale x 4 x i1>";
        let mut s = String::new();
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %src, i64 %stride, i64 %rows, i64 %k, ptr noalias %dst, i64 %w) #405 {{");
        let _ = writeln!(s, "entry:");
        let _ = writeln!(s, "  %pt = call {pt} @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)");
        let _ = writeln!(s, "  %nh = lshr i64 %w, 4");
        let _ = writeln!(s, "  br label %hl");
        let _ = writeln!(s, "hl:");
        let _ = writeln!(s, "  %h = phi i64 [ 0, %entry ], [ %hn, %dle ]");
        let _ = writeln!(s, "  %h16 = shl i64 %h, 4");
        let _ = writeln!(s, "  br label %dl");
        let _ = writeln!(s, "dl:");
        let _ = writeln!(s, "  %d0 = phi i64 [ 0, %hl ], [ %d0n, %ste ]");
        let _ = writeln!(s, "  %pk = call {pt} @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64 %d0, i64 %k)");
        let _ = writeln!(s, "  br label %ll");
        let _ = writeln!(s, "ll:");
        let _ = writeln!(s, "  %i = phi i32 [ 0, %dl ], [ %in, %ll ]");
        let _ = writeln!(s, "  %i64 = zext i32 %i to i64");
        let _ = writeln!(s, "  %r = add i64 %h16, %i64");
        let _ = writeln!(s, "  %ok = icmp ult i64 %r, %rows");
        // Fuera de las filas válidas, la fila 0 (dentro) con el predicado vacío: ceros.
        let _ = writeln!(s, "  %rr = select i1 %ok, i64 %r, i64 0");
        let _ = writeln!(s, "  %pl = select i1 %ok, {pt} %pk, {pt} zeroinitializer");
        let _ = writeln!(s, "  %ro = mul i64 %rr, %stride");
        let _ = writeln!(s, "  %ro2 = add i64 %ro, %d0");
        let _ = writeln!(s, "  %sp = getelementptr inbounds float, ptr %src, i64 %ro2");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.ld1w.horiz({pt} %pl, ptr %sp, i32 0, i32 %i)");
        let _ = writeln!(s, "  %in = add nuw i32 %i, 1");
        let _ = writeln!(s, "  %id = icmp eq i32 %in, 16");
        let _ = writeln!(s, "  br i1 %id, label %st, label %ll");
        let _ = writeln!(s, "st:");
        let _ = writeln!(s, "  %kr = sub i64 %k, %d0");
        let _ = writeln!(s, "  %jn = call i64 @llvm.umin.i64(i64 %kr, i64 16)");
        let _ = writeln!(s, "  br label %sl");
        let _ = writeln!(s, "sl:");
        let _ = writeln!(s, "  %j = phi i64 [ 0, %st ], [ %jnx, %sl ]");
        let _ = writeln!(s, "  %dj = add i64 %d0, %j");
        let _ = writeln!(s, "  %dw = mul i64 %dj, %w");
        let _ = writeln!(s, "  %do = add i64 %dw, %h16");
        let _ = writeln!(s, "  %dp = getelementptr inbounds float, ptr %dst, i64 %do");
        let _ = writeln!(s, "  %j32 = trunc i64 %j to i32");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.vert({pt} %pt, ptr %dp, i32 0, i32 %j32)");
        let _ = writeln!(s, "  %jnx = add nuw i64 %j, 1");
        let _ = writeln!(s, "  %jd = icmp eq i64 %jnx, %jn");
        let _ = writeln!(s, "  br i1 %jd, label %ste, label %sl");
        let _ = writeln!(s, "ste:");
        let _ = writeln!(s, "  %d0n = add i64 %d0, 16");
        let _ = writeln!(s, "  %dd = icmp ult i64 %d0n, %k");
        let _ = writeln!(s, "  br i1 %dd, label %dl, label %dle");
        let _ = writeln!(s, "dle:");
        let _ = writeln!(s, "  %hn = add nuw i64 %h, 1");
        let _ = writeln!(s, "  %hd = icmp eq i64 %hn, %nh");
        let _ = writeln!(s, "  br i1 %hd, label %done, label %hl");
        let _ = writeln!(s, "done:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        self.gemm_sme_decls();
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.decl(format!("declare {pt} @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64, i64)"));
        self.decl(format!("declare void @llvm.aarch64.sme.ld1w.horiz({pt}, ptr, i32 immarg, i32)"));
        self.decl(format!("declare void @llvm.aarch64.sme.st1w.vert({pt}, ptr, i32 immarg, i32)"));
        self.decl(s);
        name.to_string()
    }

    fn gemm_sme_decls(&mut self) {
        let (vt, pt) = ("<vscale x 4 x float>", "<vscale x 4 x i1>");
        // El código es para la CPU en que se compila (`-mcpu=native`): `gemm_sme` solo está
        // con SME y vectores de streaming de 512 bits (`vscale` = 4), sin guarda ni
        // alternativa para otras CPU.
        self.decl(r#"attributes #405 = { nounwind noinline vscale_range(4,4) "aarch64_pstate_sm_body" "aarch64_new_za" }"#.into());
        self.decl(format!("declare {pt} @llvm.aarch64.sve.ptrue.nxv4i1(i32 immarg)"));
        self.decl("declare void @llvm.aarch64.sme.zero(i32 immarg)".into());
        self.decl(format!("declare void @llvm.aarch64.sme.mopa.nxv4f32(i32 immarg, {pt}, {pt}, {vt}, {vt})"));
        self.decl(format!("declare void @llvm.aarch64.sme.st1w.horiz({pt}, ptr, i32 immarg, i32)"));
    }

    fn gemm_sme_kernel_for(&mut self, kind: GemmKind) -> String {
        match kind {
            GemmKind::F32 => self.gemm_sme_kernel(),
            GemmKind::F16 => self.gemm_sme_wide_kernel(
                "osir.gemm.sme.f16",
                "<vscale x 8 x half>",
                "<vscale x 8 x i1>",
                "half",
                2,
                "nxv8i1",
                "@llvm.aarch64.sme.mopa.wide.nxv8f16",
                "float",
            ),
            GemmKind::I8 => self.gemm_sme_wide_kernel(
                "osir.gemm.sme.i8",
                "<vscale x 16 x i8>",
                "<vscale x 16 x i1>",
                "i8",
                1,
                "nxv16i1",
                "@llvm.aarch64.sme.smopa.wide.nxv16i8",
                "i32",
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_sme_wide_kernel(
        &mut self,
        name: &str,
        vt: &str,
        pt: &str,
        elem: &str,
        align: u64,
        pt_suf: &str,
        mopa: &str,
        out_ty: &str,
    ) -> String {
        let wide = 4 / align;
        let pt4 = "<vscale x 4 x i1>";
        let mut s = String::new();
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %a, i64 %ngr, ptr noalias readonly %bp, i64 %npl, i64 %kg, ptr noalias %c, i64 %pan, i64 %rs) #405 {{");
        let _ = writeln!(s, "entry:");
        let _ = writeln!(s, "  %p4 = call {pt4} @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)");
        let _ = writeln!(s, "  %pw = call {pt} @llvm.aarch64.sve.ptrue.{pt_suf}(i32 31)");
        let _ = writeln!(s, "  %kb = mul i64 %kg, {}", NR * wide);
        let _ = writeln!(s, "  %ka = mul i64 %kg, {}", SR * wide);
        let _ = writeln!(s, "  %rs16 = shl i64 %rs, 4");
        let _ = writeln!(s, "  %rs32 = shl i64 %rs, 5");
        let _ = writeln!(s, "  %np1 = add i64 %npl, 1");
        let _ = writeln!(s, "  %npp = lshr i64 %np1, 1");
        let _ = writeln!(s, "  %e0 = icmp eq i64 %npp, 0");
        let _ = writeln!(s, "  %e1 = icmp eq i64 %ngr, 0");
        let _ = writeln!(s, "  %e = or i1 %e0, %e1");
        let _ = writeln!(s, "  br i1 %e, label %done, label %pp");
        let _ = writeln!(s, "pp:");
        let _ = writeln!(s, "  %q = phi i64 [ 0, %entry ], [ %qn, %ppe ]");
        let _ = writeln!(s, "  %q2 = shl i64 %q, 1");
        let _ = writeln!(s, "  %b0o = mul i64 %q2, %kb");
        let _ = writeln!(s, "  %b0 = getelementptr inbounds {elem}, ptr %bp, i64 %b0o");
        let _ = writeln!(s, "  %q21 = add i64 %q2, 1");
        let _ = writeln!(s, "  %has1 = icmp ult i64 %q21, %npl");
        let _ = writeln!(s, "  %b1x = getelementptr inbounds {elem}, ptr %b0, i64 %kb");
        let _ = writeln!(s, "  %b1 = select i1 %has1, ptr %b1x, ptr %b0");
        let _ = writeln!(s, "  %s0o = mul i64 %q2, %pan");
        let _ = writeln!(s, "  %s0 = getelementptr inbounds {out_ty}, ptr %c, i64 %s0o");
        let _ = writeln!(s, "  %s1 = getelementptr inbounds {out_ty}, ptr %s0, i64 %pan");
        let _ = writeln!(s, "  br label %gr");
        let _ = writeln!(s, "gr:");
        let _ = writeln!(s, "  %gi = phi i64 [ 0, %pp ], [ %gin, %ste ]");
        let _ = writeln!(s, "  %ao = mul i64 %gi, %ka");
        let _ = writeln!(s, "  %ag = getelementptr inbounds {elem}, ptr %a, i64 %ao");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.zero(i32 255)");
        self.gemm_sme_k_loop(&mut s, "%kg", vt, pt, "%pw", elem, wide, align, mopa);
        let _ = writeln!(s, "st:");
        let _ = writeln!(s, "  %r0 = mul i64 %gi, %rs32");
        let _ = writeln!(s, "  %t0 = getelementptr inbounds {out_ty}, ptr %s0, i64 %r0");
        let _ = writeln!(s, "  %t1 = getelementptr inbounds {out_ty}, ptr %s1, i64 %r0");
        let _ = writeln!(s, "  br label %sl");
        let _ = writeln!(s, "sl:");
        let _ = writeln!(s, "  %x = phi i32 [ 0, %st ], [ %xn, %sl ]");
        let _ = writeln!(s, "  %x64 = zext i32 %x to i64");
        let _ = writeln!(s, "  %xo = mul i64 %x64, %rs");
        let _ = writeln!(s, "  %y0 = getelementptr inbounds {out_ty}, ptr %t0, i64 %xo");
        let _ = writeln!(s, "  %y2 = getelementptr inbounds {out_ty}, ptr %y0, i64 %rs16");
        let _ = writeln!(s, "  %y1 = getelementptr inbounds {out_ty}, ptr %t1, i64 %xo");
        let _ = writeln!(s, "  %y3 = getelementptr inbounds {out_ty}, ptr %y1, i64 %rs16");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.horiz({pt4} %p4, ptr %y0, i32 0, i32 %x)");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.horiz({pt4} %p4, ptr %y1, i32 1, i32 %x)");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.horiz({pt4} %p4, ptr %y2, i32 2, i32 %x)");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.horiz({pt4} %p4, ptr %y3, i32 3, i32 %x)");
        let _ = writeln!(s, "  %xn = add nuw i32 %x, 1");
        let _ = writeln!(s, "  %xd = icmp eq i32 %xn, 16");
        let _ = writeln!(s, "  br i1 %xd, label %ste, label %sl");
        let _ = writeln!(s, "ste:");
        let _ = writeln!(s, "  %gin = add nuw i64 %gi, 1");
        let _ = writeln!(s, "  %gd = icmp eq i64 %gin, %ngr");
        let _ = writeln!(s, "  br i1 %gd, label %ppe, label %gr");
        let _ = writeln!(s, "ppe:");
        let _ = writeln!(s, "  %qn = add nuw i64 %q, 1");
        let _ = writeln!(s, "  %qd = icmp eq i64 %qn, %npp");
        let _ = writeln!(s, "  br i1 %qd, label %done, label %pp");
        let _ = writeln!(s, "done:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        self.gemm_sme_decls();
        self.decl(format!("declare {pt} @llvm.aarch64.sve.ptrue.{pt_suf}(i32 immarg)"));
        self.decl(format!("declare void {mopa}(i32 immarg, {pt}, {pt}, {vt}, {vt})"));
        self.decl(s);
        name.to_string()
    }

    /// El bucle de K de los núcleos de SME, desde `gr` hasta `st`: en cada paso, dos vectores
    /// de A, dos de B y cuatro teselas. Con SME2 se cargan cuatro vectores por instrucción: con
    /// K = 128 el M4 pasa de 1.785 a 1.985 GFLOP/s, y con K = 512, de 1.954 a 1.997
    /// (benchmarks/results/2026-12-28-onnx-velocidad.md). El orden de las sumas es el mismo.
    #[allow(clippy::too_many_arguments)]
    fn gemm_sme_k_loop(&mut self, s: &mut String, k: &str, vt: &str, pt: &str, p: &str, elem: &str, wide: u64, align: u64, mopa: &str) {
        let (sr, nr, one) = (SR * wide, NR * wide, 16 * wide);
        let tiles = |s: &mut String, [a0, a1, v0, v1]: [&str; 4]| {
            for (t, x, y) in [(0, a0, v0), (1, a0, v1), (2, a1, v0), (3, a1, v1)] {
                let _ = writeln!(s, "  call void {mopa}(i32 {t}, {pt} {p}, {pt} {p}, {vt} {x}, {vt} {y})");
            }
        };
        let (mut from, mut pred) = ("0", "gr");
        if self.plan.gemm_sme2 {
            (from, pred) = ("%k4", "kr");
            let (c, v4) = ("target(\"aarch64.svcount\")", format!("{{ {vt}, {vt}, {vt}, {vt} }}"));
            let sfx = &p_suffix(vt);
            let _ = writeln!(s, "  %pc = call {c} @llvm.aarch64.sve.ptrue.c{}()\n  %k4 = and i64 {k}, -4\n  %e4 = icmp eq i64 %k4, 0\n  br i1 %e4, label %kr, label %kq", 8 * align);
            let _ = writeln!(s, "kq:\n  %f = phi i64 [ 0, %gr ], [ %fn, %kq ]\n  %fa = mul i64 %f, {sr}\n  %fb = mul i64 %f, {nr}");
            let _ = writeln!(s, "  %qa0 = getelementptr inbounds {elem}, ptr %ag, i64 %fa\n  %qa1 = getelementptr inbounds {elem}, ptr %qa0, i64 {}", 4 * one);
            let _ = writeln!(s, "  %qb0 = getelementptr inbounds {elem}, ptr %b0, i64 %fb\n  %qb1 = getelementptr inbounds {elem}, ptr %b1, i64 %fb");
            for v in ["a0", "a1", "b0", "b1"] {
                let _ = writeln!(s, "  %w{v} = call {v4} @llvm.aarch64.sve.ld1.pn.x4.{sfx}({c} %pc, ptr %q{v})");
                for i in 0..4 {
                    let _ = writeln!(s, "  %w{v}{i} = extractvalue {v4} %w{v}, {i}");
                }
            }
            for i in 0..4 {
                let (h, j) = (i / 2, 2 * (i % 2));
                tiles(s, [&format!("%wa{h}{j}"), &format!("%wa{h}{}", j + 1), &format!("%wb0{i}"), &format!("%wb1{i}")]);
            }
            let _ = writeln!(s, "  %fn = add nuw i64 %f, 4\n  %fd = icmp eq i64 %fn, %k4\n  br i1 %fd, label %kr, label %kq");
            let _ = writeln!(s, "kr:\n  %er = icmp eq i64 %k4, {k}\n  br i1 %er, label %st, label %kl");
            self.decl(format!("declare {c} @llvm.aarch64.sve.ptrue.c{}()", 8 * align));
            self.decl(format!("declare {v4} @llvm.aarch64.sve.ld1.pn.x4.{sfx}({c}, ptr)"));
        } else {
            let _ = writeln!(s, "  br label %kl");
        }
        let _ = writeln!(s, "kl:\n  %d = phi i64 [ {from}, %{pred} ], [ %dn, %kl ]\n  %da = mul i64 %d, {sr}\n  %db = mul i64 %d, {nr}");
        let _ = writeln!(s, "  %pa0 = getelementptr inbounds {elem}, ptr %ag, i64 %da\n  %pa1 = getelementptr inbounds {elem}, ptr %pa0, i64 {one}");
        let _ = writeln!(s, "  %pb0 = getelementptr inbounds {elem}, ptr %b0, i64 %db\n  %pb1 = getelementptr inbounds {elem}, ptr %b1, i64 %db");
        for (v, q) in [("a0", "pa0"), ("a1", "pa1"), ("v0", "pb0"), ("v1", "pb1")] {
            let _ = writeln!(s, "  %{v} = load {vt}, ptr %{q}, align {align}");
        }
        tiles(s, ["%a0", "%a1", "%v0", "%v1"]);
        let _ = writeln!(s, "  %dn = add nuw i64 %d, 1\n  %dd = icmp eq i64 %dn, {k}\n  br i1 %dd, label %st, label %kl");
    }

    /// Núcleo de SME, en modo streaming y con ZA propio: para cada par de paneles de B
    /// (`npl` paneles de `K × NR`) y cada grupo de `SR` filas de A (`ngr` paneles de
    /// `K × SR`), `c[panel · pan + fila · rs + s] = Σ_d a[d][fila] · b[d][s]` con cuatro teselas
    /// de 16×16 y `FMOPA` en el orden de `d`, desde cero: un redondeo por paso, como la FMA
    /// del micronúcleo de NEON. `c` es la franja (`pan` = `mc · NR`, `rs` = `NR`) o la propia
    /// salida ([`Self::gemm_sme_tiles`]).
    fn gemm_sme_kernel(&mut self) -> String {
        let name = "osir.gemm.sme32";
        let vt = "<vscale x 4 x float>";
        let pt = "<vscale x 4 x i1>";
        let mut s = String::new();
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %a, i64 %ngr, ptr noalias readonly %bp, i64 %npl, i64 %k, ptr noalias %c, i64 %pan, i64 %rs) #405 {{");
        let _ = writeln!(s, "entry:");
        let _ = writeln!(s, "  %pt = call {pt} @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)");
        let _ = writeln!(s, "  %kb = mul i64 %k, {NR}");
        let _ = writeln!(s, "  %ka = mul i64 %k, {SR}");
        let _ = writeln!(s, "  %rs16 = shl i64 %rs, 4");
        let _ = writeln!(s, "  %rs32 = shl i64 %rs, 5");
        let _ = writeln!(s, "  %np1 = add i64 %npl, 1");
        let _ = writeln!(s, "  %npp = lshr i64 %np1, 1");
        let _ = writeln!(s, "  %e0 = icmp eq i64 %npp, 0");
        let _ = writeln!(s, "  %e1 = icmp eq i64 %ngr, 0");
        let _ = writeln!(s, "  %e = or i1 %e0, %e1");
        let _ = writeln!(s, "  br i1 %e, label %done, label %pp");
        let _ = writeln!(s, "pp:");
        let _ = writeln!(s, "  %q = phi i64 [ 0, %entry ], [ %qn, %ppe ]");
        let _ = writeln!(s, "  %q2 = shl i64 %q, 1");
        let _ = writeln!(s, "  %b0o = mul i64 %q2, %kb");
        let _ = writeln!(s, "  %b0 = getelementptr inbounds float, ptr %bp, i64 %b0o");
        let _ = writeln!(s, "  %q21 = add i64 %q2, 1");
        let _ = writeln!(s, "  %has1 = icmp ult i64 %q21, %npl");
        let _ = writeln!(s, "  %b1x = getelementptr inbounds float, ptr %b0, i64 %kb");
        let _ = writeln!(s, "  %b1 = select i1 %has1, ptr %b1x, ptr %b0");
        let _ = writeln!(s, "  %s0o = mul i64 %q2, %pan");
        let _ = writeln!(s, "  %s0 = getelementptr inbounds float, ptr %c, i64 %s0o");
        let _ = writeln!(s, "  %s1 = getelementptr inbounds float, ptr %s0, i64 %pan");
        let _ = writeln!(s, "  br label %gr");
        let _ = writeln!(s, "gr:");
        let _ = writeln!(s, "  %gi = phi i64 [ 0, %pp ], [ %gin, %ste ]");
        let _ = writeln!(s, "  %ao = mul i64 %gi, %ka");
        let _ = writeln!(s, "  %ag = getelementptr inbounds float, ptr %a, i64 %ao");
        let _ = writeln!(s, "  call void @llvm.aarch64.sme.zero(i32 255)");
        self.gemm_sme_k_loop(&mut s, "%k", vt, pt, "%pt", "float", 1, 4, "@llvm.aarch64.sme.mopa.nxv4f32");
        // Filas de ZA a la franja: las teselas 0 y 2 son las filas 0..15 y 16..31 del
        // primer panel; la 1 y la 3, las del segundo.
        let _ = writeln!(s, "st:");
        let _ = writeln!(s, "  %r0 = mul i64 %gi, %rs32");
        let _ = writeln!(s, "  %t0 = getelementptr inbounds float, ptr %s0, i64 %r0");
        let _ = writeln!(s, "  %t1 = getelementptr inbounds float, ptr %s1, i64 %r0");
        let _ = writeln!(s, "  br label %sl");
        let _ = writeln!(s, "sl:");
        let _ = writeln!(s, "  %x = phi i32 [ 0, %st ], [ %xn, %sl ]");
        let _ = writeln!(s, "  %x64 = zext i32 %x to i64");
        let _ = writeln!(s, "  %xo = mul i64 %x64, %rs");
        let _ = writeln!(s, "  %y0 = getelementptr inbounds float, ptr %t0, i64 %xo");
        let _ = writeln!(s, "  %y2 = getelementptr inbounds float, ptr %y0, i64 %rs16");
        let _ = writeln!(s, "  %y1 = getelementptr inbounds float, ptr %t1, i64 %xo");
        let _ = writeln!(s, "  %y3 = getelementptr inbounds float, ptr %y1, i64 %rs16");
        for t in 0..4 {
            let _ = writeln!(s, "  call void @llvm.aarch64.sme.st1w.horiz({pt} %pt, ptr %y{t}, i32 {t}, i32 %x)");
        }
        let _ = writeln!(s, "  %xn = add nuw i32 %x, 1");
        let _ = writeln!(s, "  %xd = icmp eq i32 %xn, 16");
        let _ = writeln!(s, "  br i1 %xd, label %ste, label %sl");
        let _ = writeln!(s, "ste:");
        let _ = writeln!(s, "  %gin = add nuw i64 %gi, 1");
        let _ = writeln!(s, "  %gd = icmp eq i64 %gin, %ngr");
        let _ = writeln!(s, "  br i1 %gd, label %ppe, label %gr");
        let _ = writeln!(s, "ppe:");
        let _ = writeln!(s, "  %qn = add nuw i64 %q, 1");
        let _ = writeln!(s, "  %qd = icmp eq i64 %qn, %npp");
        let _ = writeln!(s, "  br i1 %qd, label %done, label %pp");
        let _ = writeln!(s, "done:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        self.gemm_sme_decls();
        self.decl(s);
        name.to_string()
    }

    /// Resto del cuerpo para cada elemento de una franja de `span` filas por `cols`
    /// columnas del panel que empieza en la columna `n0`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_epilogue(&mut self, kb: &mut Body, lp: &LoopParts, g: &Gemm, sz: &Sizes, v: &mut [Option<String>], ep: &Epilogue, out_sv: &SliceV, unclamp: &[(NodeId, String)]) -> LResult<()> {
        let mut fr = self.loop_begin(kb, ep.from, ep.span, "i64", false, &[], &[], lp.body);
        // Con filas de ancho fijo y paneles completos, LLVM puede desenrollar
        // las columnas y vectorizar entre filas, dispersando lecturas y escrituras.
        // Mantener la vectorización en las columnas contiguas del panel.
        if g.n == 0 && g.cuts.get(1).is_some_and(|n| n.vars.is_empty() && n.lit >= NR && n.lit.is_multiple_of(NR)) {
            fr.vector_width = 1;
        }
        let mut fc = self.loop_begin(kb, "0", ep.cols, "i64", false, &[], &[], lp.body);
        let (vm, vn) = (self.tmp("gvm"), self.tmp("gvn"));
        emit(kb, format!("{vm} = add i64 {}, {}", ep.mlo, fr.iv));
        emit(kb, format!("{vn} = add i64 {}, {}", ep.n0, fc.iv));
        v[g.m] = Some(vm.clone());
        v[g.n] = Some(vn.clone());
        let em = self.gemm_mul(kb, &vm, &sz.c[g.m].clone(), &mut None);
        let en = self.gemm_mul(kb, &vn, &sz.c[g.n].clone(), &mut None);
        let e1 = self.gemm_add(kb, ep.obase, &em, &mut None);
        let e = self.gemm_add(kb, &e1, &en, &mut None);
        let (ti, tp, dot) = (self.tmp("gti"), self.tmp("gtp"), self.tmp("gdot"));
        let acc_ty = g.kind.acc_ty();
        if let Some(strip) = ep.strip {
            let r16 = self.tmp("gr16");
            emit(kb, format!("{r16} = mul i64 {}, {NR}", fr.iv));
            let ti0 = self.tmp("gti0");
            emit(kb, format!("{ti0} = add i64 {r16}, {}", fc.iv));
            emit(kb, format!("{ti} = add i64 {ti0}, {}", ep.plm));
            emit(kb, format!("{tp} = getelementptr inbounds {acc_ty}, ptr {strip}, i64 {ti}"));
        } else {
            let Mem::Scalar(mem) = &out_sv.mem else { return Err(self.err("gemm: output is not a scalar slice")) };
            emit(kb, format!("{tp} = getelementptr inbounds {acc_ty}, ptr {mem}, i64 {e}"));
        }
        emit(kb, format!("{dot} = load {acc_ty}, ptr {tp}, align 4"));
        // Un registro nuevo para `e` (los nombres del cuerpo pueden ser constantes).
        let ev = self.tmp("ge");
        emit(kb, format!("{ev} = add i64 {e}, 0"));
        kb.vals.insert(lp.idx_var.clone(), V::S(ev.clone(), TypeExpr::u64_wrap()));
        // Los slices declarados `len(s) == len(out)` en `where` comparten el límite de `e`.
        for s in self.equal_len_slices(&out_sv.name) {
            kb.proven.insert((s, ev.clone()));
        }
        for (id, coef, konst) in &g.fixed {
            let r = self.gemm_affine(kb, coef, konst, v)?;
            let rr = self.tmp("gfx");
            emit(kb, format!("{rr} = add i64 {r}, 0"));
            // Un dígito fino que va de 0 a `len(s)` está dentro de `s` (`b[%o]` en
            // `nn.Linear`, con `%o = e mod len(b)`): sin comprobación por elemento.
            if konst.is_zero()
                && let Some(t) = single_digit(coef)
                && t + 1 < g.cuts.len()
                && let Some(q) = g.cuts[t + 1].div(&g.cuts[t])
                && let [v1] = q.vars.as_slice()
                && q.lit == 1
                && let Some(sl) = v1.strip_prefix(LEN).or(g.len_slices.get(v1).map(String::as_str))
            {
                kb.proven.insert((sl.to_string(), rr.clone()));
                for eq in self.equal_len_slices(sl) {
                    kb.proven.insert((eq, rr.clone()));
                }
            }
            kb.fixed.insert(*id, V::S(rr, TypeExpr::u64_wrap()));
        }
        for (min_id, sl) in unclamp {
            kb.fixed.insert(*min_id, V::S(vn.clone(), TypeExpr::u64_wrap()));
            kb.proven.insert((sl.clone(), vn.clone()));
            for eq in self.equal_len_slices(sl) {
                kb.proven.insert((eq, vn.clone()));
            }
        }
        kb.fixed.insert(g.fold, V::S(dot, g.acc_ty.clone()));
        kb.depth += 1;
        let vals = self.gen_region(kb, lp.body);
        kb.depth -= 1;
        kb.fixed.clear();
        let vals: Vec<V> = vals?.into_iter().filter(|x| !matches!(x, V::Tok)).collect();
        match vals.first() {
            Some(V::S(w, wty)) if !matches!(out_sv.elem, TypeExpr::Named(_)) => {
                let (w, wty) = (w.clone(), wty.clone());
                self.store_at(kb, out_sv, &ev, &w, &wty, false)?;
            }
            Some(val) if matches!(out_sv.elem, TypeExpr::Named(_)) => {
                let val = val.clone();
                self.store_record(kb, out_sv, &ev, &val, false)?;
            }
            _ => return Err(self.err("gemm: loop body must yield the value to write")),
        }
        // Sin comprobaciones dentro (índices acotados, o ya probados arriba) LLVM vectoriza
        // las columnas; con alguna, la pista no hace nada. En el panel completo, un vector de
        // 16: LLVM lo parte en dos de 8 y deja juntas las dos mitades de cada operación, así
        // que dos cadenas largas (el erfc de la GELU) avanzan a la vez.
        fc.vector_width = if ep.cols == NR.to_string() { 16 } else { 8 };
        self.loop_end(kb, fc, &[]);
        self.loop_end(kb, fr, &[]);
        Ok(())
    }

    // En x86 con A contigua, un solo bucle permite integrar el núcleo en el
    // llamador. El caso de una o dos filas con varios paneles sigue aparte.
    fn fixed_panel(unit_stride: bool) -> bool {
        crate::arch::is_x86_64() && unit_stride
    }

    /// Micronúcleo `MR × NR`: `c[r][s] += Σ_d a[fila r][d·sa] · bp[d][s]`. Con `fresh` no suma
    /// lo que hubiera en `c`, y sus filas están separadas `%ldc` (son las de la salida).
    /// El panel fijo repite la última fila válida en el relleno privado.
    /// El resto de núcleos solo recorre las filas presentes. Con `ordered`, la multiplicación y
    /// la suma se redondean por separado, como en el bucle.
    fn gemm_microkernel(decls: &mut BTreeSet<String>, unit_stride: bool, fresh: bool, ordered: bool) -> String {
        let mr = mr();
        let name = format!(
            "osir.gemm.mk6x16{}{}{}",
            if ordered { "o" } else { "a" },
            if unit_stride { ".s1" } else { "" },
            if fresh { ".out" } else { "" }
        );
        let mut s = String::new();
        let ldc = if fresh { ", i64 %ldc" } else { "" };
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %a, i64 %lda, i64 %rows, i64 %sa, ptr noalias readonly %bp, i64 %k, ptr noalias %c{ldc}) nounwind {{");
        let _ = writeln!(s, "entry:");
        let fixed = Self::fixed_panel(unit_stride);
        // Direcciones de las `mr` filas de A y, con `fresh`, de la salida. Con `clamp`, las que
        // faltan repiten la última, con sus mismos valores y en su mismo sitio.
        let places = |s: &mut String, t: &str, clamp: bool| {
            for r in 0..mr {
                let row = if clamp {
                    let _ = writeln!(s, "  %{t}rc{r} = call i64 @llvm.umin.i64(i64 {r}, i64 %last)");
                    format!("%{t}rc{r}")
                } else {
                    r.to_string()
                };
                let _ = writeln!(s, "  %{t}ro{r} = mul i64 {row}, %lda");
                let _ = writeln!(s, "  %{t}a{r} = getelementptr float, ptr %a, i64 %{t}ro{r}");
                if fresh {
                    let _ = writeln!(s, "  %{t}co{r} = mul i64 {row}, %ldc");
                    let _ = writeln!(s, "  %{t}c{r} = getelementptr float, ptr %c, i64 %{t}co{r}");
                }
            }
        };
        if fixed {
            decls.insert("declare i64 @llvm.umin.i64(i64, i64)".into());
            // Casi siempre están todas: los mínimos se pagan solo en el último grupo.
            let _ = writeln!(s, "  %whole = icmp uge i64 %rows, {mr}\n  br i1 %whole, label %all, label %some\nall:");
            places(&mut s, "w.", false);
            let _ = writeln!(s, "  br label %rows.in\nsome:\n  %last = sub i64 %rows, 1");
            places(&mut s, "l.", true);
            let _ = writeln!(s, "  br label %rows.in\nrows.in:");
            for x in if fresh { &["a", "c"][..] } else { &["a"] } {
                for r in 0..mr {
                    let _ = writeln!(s, "  %{x}{r} = phi ptr [ %w.{x}{r}, %all ], [ %l.{x}{r}, %some ]");
                }
            }
        } else {
            places(&mut s, "", false);
        }
        let _ = writeln!(s, "  %empty = icmp eq i64 %k, 0");
        if fixed {
            let _ = writeln!(s, "  br i1 %empty, label %exit, label %r{mr}");
        } else {
            let _ = writeln!(s, "  br i1 %empty, label %exit, label %pick");
            let _ = writeln!(s, "pick:");
            // De 32 bits: un `switch i64` es siempre el de las versiones por tamaño (el plan).
            let cases: Vec<String> = (1..mr).map(|n| format!("i32 {n}, label %r{n}")).collect();
            let _ = writeln!(s, "  %count = trunc i64 %rows to i32");
            let _ = writeln!(s, "  switch i32 %count, label %r{mr} [ {} ]", cases.join(" "));
        }
        let first = if fixed { mr } else { 1 };
        for n in first..=mr {
            let columns: Vec<(String, u64)> = (0..NR / 8).map(|q| ("%bp".into(), q * 8)).collect();
            let rows: Vec<String> = (0..n).map(|r| format!("%a{r}")).collect();
            let to: Vec<(String, u64)> = (0..n)
                .flat_map(|r| (0..NR / 8).map(move |q| if fresh { (format!("%c{r}"), q * 8) } else { ("%c".into(), r * NR + q * 8) }))
                .collect();
            Self::gemm_kernel_loop(&mut s, &format!("r{n}"), &rows, unit_stride, &columns, &to, (fresh, ordered));
        }
        let _ = writeln!(s, "exit:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        Self::gemm_kernel_decls(decls);
        decls.insert(s);
        name
    }

    /// Una fila de A contra cuatro paneles de B, o dos contra dos, según `%rows`. Los paneles
    /// están separados `%pitch` y sus resultados, `%cs`.
    fn gemm_few_rows_kernels(decls: &mut BTreeSet<String>, ordered: bool) -> String {
        let name = if ordered { "osir.gemm.mkfewo" } else { "osir.gemm.mkfew" };
        let mut s = String::new();
        let _ = writeln!(s, "define internal void @{name}(ptr noalias readonly %a, i64 %lda, i64 %rows, i64 %sa, ptr noalias readonly %bp, i64 %pitch, i64 %k, ptr noalias %c, i64 %cs) nounwind {{");
        let _ = writeln!(s, "entry:");
        let _ = writeln!(s, "  %a1 = getelementptr float, ptr %a, i64 %lda");
        for p in 0..4 {
            let _ = writeln!(s, "  %po{p} = mul i64 {p}, %pitch");
            let _ = writeln!(s, "  %bp{p} = getelementptr float, ptr %bp, i64 %po{p}");
            let _ = writeln!(s, "  %co{p} = mul i64 {p}, %cs");
            let _ = writeln!(s, "  %c{p} = getelementptr float, ptr %c, i64 %co{p}");
        }
        let _ = writeln!(s, "  %empty = icmp eq i64 %k, 0");
        let _ = writeln!(s, "  br i1 %empty, label %exit, label %pick");
        let _ = writeln!(s, "pick:");
        let _ = writeln!(s, "  %one = icmp eq i64 %rows, 1");
        let _ = writeln!(s, "  br i1 %one, label %r1, label %r2");
        for rows in [1, 2] {
            let panels = 4 / rows;
            let each = |base: &str, from: u64| (0..panels).flat_map(|p| (0..NR / 8).map(move |q| (p, from + q * 8))).map(|(p, o)| (format!("%{base}{p}"), o)).collect::<Vec<_>>();
            let to: Vec<(String, u64)> = (0..rows).flat_map(|r| each("c", r * NR)).collect();
            let a = ["%a".to_string(), "%a1".to_string()];
            Self::gemm_kernel_loop(&mut s, &format!("r{rows}"), &a[..rows as usize], false, &each("bp", 0), &to, (false, ordered));
        }
        let _ = writeln!(s, "exit:");
        let _ = writeln!(s, "  ret void");
        let _ = writeln!(s, "}}");
        Self::gemm_kernel_decls(decls);
        decls.insert(s);
        name.to_string()
    }

    fn gemm_kernel_decls(decls: &mut BTreeSet<String>) {
        let align = loop_align();
        decls.insert(format!(r#"!404 = distinct !{{!404, !{{!"llvm.loop.unroll.count", i32 4}}{align}}}"#));
        decls.insert("declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)".into());
    }

    /// Bucle de un micronúcleo desde el bloque `t`: cada fila de `rows` por las columnas
    /// `columns` (puntero y desplazamiento de cada vector de B), sumado en `to` (fila a fila,
    /// un vector por columna) o, con `fresh`, guardado sin leer lo que hubiera. Con `ordered`,
    /// sin FMA. Acaba saltando a `exit`.
    fn gemm_kernel_loop(s: &mut String, t: &str, rows: &[String], unit_stride: bool, columns: &[(String, u64)], to: &[(String, u64)], (fresh, ordered): (bool, bool)) {
        let nv = columns.len();
        let _ = writeln!(s, "{t}:");
        for (i, (p, o)) in to.iter().enumerate() {
            let _ = writeln!(s, "  %{t}.t{i} = getelementptr inbounds float, ptr {p}, i64 {o}");
            if !fresh {
                let _ = writeln!(s, "  %{t}.i{i} = load <8 x float>, ptr %{t}.t{i}, align 32");
            }
        }
        let _ = writeln!(s, "  br label %{t}.loop");
        let _ = writeln!(s, "{t}.loop:");
        let _ = writeln!(s, "  %{t}.d = phi i64 [ 0, %{t} ], [ %{t}.dn, %{t}.loop ]");
        // B avanza como puntero: al desenrollar, sus desplazamientos son constantes.
        let mut bases: Vec<&String> = columns.iter().map(|(p, _)| p).collect();
        bases.dedup();
        for (i, p) in bases.iter().enumerate() {
            let _ = writeln!(s, "  %{t}.bpd{i} = phi ptr [ {p}, %{t} ], [ %{t}.bpn{i}, %{t}.loop ]");
        }
        for i in 0..to.len() {
            let init = if fresh { "zeroinitializer".to_string() } else { format!("%{t}.i{i}") };
            let _ = writeln!(s, "  %{t}.c{i} = phi <8 x float> [ {init}, %{t} ], [ %{t}.n{i}, %{t}.loop ]");
        }
        for (q, (p, o)) in columns.iter().enumerate() {
            let at = bases.iter().position(|b| *b == p).expect("base");
            let _ = writeln!(s, "  %{t}.bq{q} = getelementptr inbounds float, ptr %{t}.bpd{at}, i64 {o}");
            let _ = writeln!(s, "  %{t}.b{q} = load <8 x float>, ptr %{t}.bq{q}, align 4");
        }
        for i in 0..bases.len() {
            let _ = writeln!(s, "  %{t}.bpn{i} = getelementptr inbounds float, ptr %{t}.bpd{i}, i64 {NR}");
        }
        let ad = if unit_stride { format!("%{t}.d") } else {
            let _ = writeln!(s, "  %{t}.ad = mul i64 %{t}.d, %sa");
            format!("%{t}.ad")
        };
        for (r, a) in rows.iter().enumerate() {
            let _ = writeln!(s, "  %{t}.p{r} = getelementptr inbounds float, ptr {a}, i64 {ad}");
            let _ = writeln!(s, "  %{t}.x{r} = load float, ptr %{t}.p{r}, align 4");
            let _ = writeln!(s, "  %{t}.y{r} = insertelement <8 x float> poison, float %{t}.x{r}, i64 0");
            let _ = writeln!(s, "  %{t}.v{r} = shufflevector <8 x float> %{t}.y{r}, <8 x float> poison, <8 x i32> zeroinitializer");
            for q in 0..nv {
                let i = r * nv + q;
                if ordered {
                    let _ = writeln!(s, "  %{t}.m{i} = fmul <8 x float> %{t}.v{r}, %{t}.b{q}");
                    let _ = writeln!(s, "  %{t}.n{i} = fadd <8 x float> %{t}.c{i}, %{t}.m{i}");
                    continue;
                }
                let _ = writeln!(s, "  %{t}.n{i} = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %{t}.v{r}, <8 x float> %{t}.b{q}, <8 x float> %{t}.c{i})");
            }
        }
        let _ = writeln!(s, "  %{t}.dn = add nuw i64 %{t}.d, 1");
        let _ = writeln!(s, "  %{t}.done = icmp eq i64 %{t}.dn, %k");
        // Desenrollado ×4: sin él, x86 gasta 24 µops por paso para 12 FMA (el contador y la
        // dirección de B), justo el límite del front-end; con él, los desplazamientos de B
        // son constantes y el contador se paga una vez cada cuatro pasos.
        let _ = writeln!(s, "  br i1 %{t}.done, label %{t}.store, label %{t}.loop, !llvm.loop !404");
        let _ = writeln!(s, "{t}.store:");
        for i in 0..to.len() {
            let _ = writeln!(s, "  store <8 x float> %{t}.n{i}, ptr %{t}.t{i}, align {}", if fresh { 4 } else { 32 });
        }
        let _ = writeln!(s, "  br label %exit");
    }
}

pub(crate) fn attention_kernels(decls: &mut BTreeSet<String>) {
    Em::gemm_pack_t8_kernel(decls, NR, Stored::F32);
    Em::gemm_microkernel(decls, true, false, false);
}

/// Un producto de matrices `f16 × f16 → f32` con licencia `approx` en el acumulador,
/// para los Tensor Cores de CUDA (`crate::metal`). Los polinomios van como listas de
/// monomios `(literal, variables)`; una variable `"len x"` es la longitud del slice `x`.
pub(crate) struct TcGemm {
    pub fold: NodeId,
    pub a: String,
    pub b: String,
    pub k: Expr,
    pub cuts: Vec<TcMono>,
    pub a_coef: Vec<TcPoly>,
    pub a_konst: TcPoly,
    pub a_d: TcPoly,
    pub b_coef: Vec<TcPoly>,
    pub b_konst: TcPoly,
    pub b_d: TcPoly,
    pub m: usize,
    pub n: usize,
}

pub(crate) type TcMono = (u64, Vec<String>);
pub(crate) type TcPoly = Vec<TcMono>;

/// Prefijo de las variables que son la longitud de un slice (ver [`TcGemm`]).
pub(crate) const TC_LEN: &str = LEN;

/// El `par_for` sobre `out_slice` con índice `idx_var` y cuerpo `body`.
pub(crate) fn tc_gemm(module: &Module, out_slice: &Expr, idx_var: &str, body: RegionId) -> Option<TcGemm> {
    let lp = LoopParts {
        kind: LoopKind::For,
        in_slice: None,
        out_slice: out_slice.clone(),
        idx_var: idx_var.to_string(),
        elem_var: None,
        acc_var: None,
        init: None,
        acc_ty: None,
        extra_accs: Vec::new(),
        segment: None,
        spans: None,
        body,
    };
    let g = classify(module, &lp)?;
    let approx = matches!(g.acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { .. } });
    if g.kind != GemmKind::F16 || !approx {
        return None;
    }
    let mono = |m: &Mono| (m.lit, m.vars.clone());
    let poly = |p: &Poly| p.0.iter().map(mono).collect::<Vec<_>>();
    Some(TcGemm {
        fold: g.fold,
        a: g.a.clone(),
        b: g.b.clone(),
        k: g.k.clone(),
        cuts: g.cuts.iter().map(mono).collect(),
        a_coef: g.a_coef.iter().map(poly).collect(),
        a_konst: poly(&g.a_konst),
        a_d: poly(&g.a_d),
        b_coef: g.b_coef.iter().map(poly).collect(),
        b_konst: poly(&g.b_konst),
        b_d: poly(&g.b_d),
        m: g.m,
        n: g.n,
    })
}
