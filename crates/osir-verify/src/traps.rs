//! `W701`: una operación que para el programa siempre que se ejecuta
//! (`spec/verifier-invariants.md` §2.2). Como los demás avisos, solo habla.
//!
//! De cada entero se sabe entre qué valores está y, si es otro nombre más una constante,
//! cuál: `len(x) + 1`. Los nombres no cambian de valor dentro de su ámbito, así que lo que
//! se averigua de ellos (`where`, una condición, los límites de un bucle) vale hasta el final.
//!
//! Un bucle se mira tres veces: una vuelta cualquiera, la primera y la última. Las dos
//! últimas se dan siempre que el bucle da alguna, y ahí es donde se salen los índices de
//! `0..len(x) + 1` y de `x[i - 1]`. En ellas solo cuenta lo que se ejecuta sin condiciones.

use super::*;
use std::hash::{BuildHasherDefault, Hasher};

/// Ningún slice llega a tantos elementos: no cabe en memoria.
const MAX_LEN: i128 = i64::MAX as i128;
/// Por encima de esto una cota no sirve para comparar índices con longitudes.
const FAR: i128 = 1 << 62;
/// Tope de pasos al buscar una relación entre dos valores.
const STEPS: u32 = 64;
const NONE: u32 = u32::MAX;

/// La operación de la que se avisa.
#[derive(Clone, Copy)]
enum What<'a> {
    Op(&'a str),
    Read,
    Atomic,
    Io,
}

/// Lo que se ha encontrado en una función: dónde, qué pasa y cómo se arregla.
pub(crate) struct Found {
    pub node: Option<NodeId>,
    pub span: Span,
    pub message: String,
    pub expected: String,
}

pub(crate) fn guaranteed(m: &Module, f: &FnDecl) -> Vec<Found> {
    analyze(m, f, false)
}

pub(crate) fn analyze(m: &Module, f: &FnDecl, report: bool) -> Vec<Found> {
    let mut t = Traps {
        report,
        nonzero: Vec::new(),
        m,
        f,
        env: HashMap::default(),
        syms: vec![Sym { lo: 0, hi: 0, edges: NONE, name: Name::None }],
        edges: Vec::new(),
        conds: Vec::new(),
        undo: Vec::new(),
        pass: Pass::Any,
        at: (Site::Region(f.body), f.span),
        muted: false,
        window: None,
        seen: HashSet::new(),
        obligations: HashSet::new(),
        out: Vec::new(),
    };
    t.function();
    t.out
}

/// Los nombres son cortos y salen del propio programa: no hace falta más que mezclarlos.
#[derive(Default)]
struct NameHasher(u64);

impl Hasher for NameHasher {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    fn finish(&self) -> u64 {
        // La tabla usa los bits bajos, que son los que menos se mezclan al multiplicar.
        self.0.rotate_left(26)
    }
}

/// `base + add`. La base 0 es el cero, así que ahí `add` es el valor.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Lin {
    base: u32,
    add: i128,
}

impl Lin {
    fn known(v: i128) -> Self {
        Lin { base: 0, add: v }
    }

    fn plus(self, k: i128) -> Self {
        Lin { add: self.add.saturating_add(k), ..self }
    }
}

#[derive(Clone, Copy)]
enum Name<'a> {
    None,
    Value(&'a str),
    Len(&'a str),
}

/// Un valor que no se conoce: sus límites y la lista de `este >= otro + k`.
struct Sym<'a> {
    lo: i128,
    hi: i128,
    edges: u32,
    name: Name<'a>,
}

struct Edge {
    to: u32,
    k: i128,
    next: u32,
}

#[derive(Clone, Copy)]
enum Cond {
    Known(bool),
    Unknown,
    /// `a >= b`.
    Ge(Lin, Lin),
    Eq(Lin, Lin),
    Not(u32),
    And(u32, u32),
    Or(u32, u32),
}

#[derive(Clone, Copy)]
enum Val {
    /// La semántica de su tipo, si se conoce: una operación sin anotar usa la de su operando.
    Int(Lin, Option<IntSem>),
    Bool(Cond),
    /// Un literal ya redondeado a su tipo.
    Float(f64),
    /// Longitud y bytes de cada elemento.
    Slice(Lin, Option<u64>),
    Other,
}

/// Lo que sale de un ámbito cuando sus nombres dejan de existir.
#[derive(Clone, Copy)]
enum Left {
    Int { same: Option<Lin>, lo: i128, hi: i128, sem: Option<IntSem> },
    Bool(bool),
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Any,
    First,
    Last,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Site {
    Node(NodeId),
    /// La última línea de una región: su `yield` o su `return`.
    Region(RegionId),
}

enum Undo<'a> {
    Name(&'a str, Option<Val>),
    Sym { sym: u32, lo: i128, hi: i128, edges: u32 },
}

struct Mark {
    syms: usize,
    edges: usize,
    conds: usize,
    undo: usize,
}

/// Un bucle sobre `start..end`.
struct Loop<'a> {
    idx: &'a str,
    start: Lin,
    end: Lin,
    sem: Option<IntSem>,
    /// Acumuladores y su valor inicial.
    accs: &'a [String],
    inits: &'a [Expr],
    elem: Option<&'a str>,
    segment: Option<&'a str>,
    /// La salida de un `theta_seq`: solo se puede leer lo ya escrito.
    window: Option<&'a str>,
    /// Con salida temprana, o si cada vuelta avanza lo que quiere, no se sabe cuál es la última.
    has_last: bool,
    body: RegionId,
}

struct Traps<'a> {
    nonzero: Vec<Lin>,
    report: bool,
    m: &'a Module,
    f: &'a FnDecl,
    env: HashMap<&'a str, Val, BuildHasherDefault<NameHasher>>,
    syms: Vec<Sym<'a>>,
    edges: Vec<Edge>,
    conds: Vec<Cond>,
    undo: Vec<Undo<'a>>,
    pass: Pass,
    at: (Site, Span),
    /// Lo que genera una declaración no está en el texto del autor.
    muted: bool,
    window: Option<(&'a str, Lin)>,
    seen: HashSet<Site>,
    obligations: HashSet<(Site, String)>,
    out: Vec<Found>,
}

fn int_range(signed: bool, bits: u32) -> (i128, i128) {
    match (signed, bits) {
        (false, 128) => (0, i128::MAX),
        (true, 128) => (i128::MIN, i128::MAX),
        (false, n) => (0, (1i128 << n) - 1),
        (true, n) => (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1),
    }
}

fn width_bits(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    }
}

/// `(con signo, bits)` de `u64`, `i8`...
fn int_prefix(p: &str) -> Option<(bool, u32)> {
    let bits = match p.get(1..)? {
        "8" => 8,
        "16" => 16,
        "32" => 32,
        "64" => 64,
        "128" => 128,
        _ => return None,
    };
    match p.as_bytes()[0] {
        b'u' => Some((false, bits)),
        b'i' => Some((true, bits)),
        _ => None,
    }
}

/// El valor que queda en `bits` bits.
fn wrapped(v: i128, signed: bool, bits: u32) -> i128 {
    if bits == 128 {
        return v;
    }
    let low = v & ((1i128 << bits) - 1);
    if signed && low >> (bits - 1) != 0 { low - (1i128 << bits) } else { low }
}

impl<'a> Traps<'a> {
    fn function(&mut self) {
        let f = self.f;
        for (name, ty) in &f.params {
            let v = self.param(name, ty);
            self.env.insert(name, v);
        }
        for w in &f.where_clauses {
            if let WhereClause::Index { index, slice } = w
                && let Some(&Val::Int(i, _)) = self.env.get(index.as_str())
                && let Some(len) = self.len_named(slice) {
                let c = self.compare(CmpOp::Lt, i, len);
                self.assume(c, true);
            }
            if let WhereClause::Nonzero(n) = w
                && let Some(&Val::Int(v, _)) = self.env.get(n.as_str()) {
                self.nonzero.push(v);
                let c = self.compare(CmpOp::Ne, v, Lin::known(0));
                self.assume(c, true);
            }
            let WhereClause::LenCmp { left, op, right } = w else { continue };
            let Some(l) = self.len_named(left) else { continue };
            let r = match right {
                LenExpr::Const(c) => Lin::known(*c as i128),
                LenExpr::LenOf(n) => match self.len_named(n) {
                    Some(r) => r,
                    None => continue,
                },
            };
            let c = self.compare(*op, l, r);
            self.assume(c, true);
        }
        self.region(f.body);
    }

    fn param(&mut self, name: &'a str, ty: &TypeExpr) -> Val {
        match ty {
            TypeExpr::Int { signed, width, sem } => {
                let (lo, hi) = int_range(*signed, width_bits(*width));
                Val::Int(self.fresh(lo, hi, Name::Value(name)), Some(*sem))
            }
            TypeExpr::Slice { elem, .. } => Val::Slice(self.fresh(0, MAX_LEN, Name::Len(name)), elem.view_bytes()),
            _ => Val::Other,
        }
    }

    fn len_named(&self, name: &str) -> Option<Lin> {
        match self.env.get(name) {
            Some(Val::Slice(len, _)) => Some(*len),
            _ => None,
        }
    }

    // --- Valores y relaciones ---------------------------------------------------------

    fn fresh(&mut self, lo: i128, hi: i128, name: Name<'a>) -> Lin {
        if lo == hi {
            return Lin::known(lo);
        }
        self.syms.push(Sym { lo, hi, edges: NONE, name });
        Lin { base: self.syms.len() as u32 - 1, add: 0 }
    }

    fn range(&self, l: Lin) -> (i128, i128) {
        let s = &self.syms[l.base as usize];
        (s.lo.saturating_add(l.add), s.hi.saturating_add(l.add))
    }

    /// Los límites de un operando de este tipo. `None` si lo que se sabe se contradice: es que
    /// por aquí no se pasa.
    fn operand(&self, l: Lin, (t_lo, t_hi): (i128, i128)) -> Option<(i128, i128)> {
        let (lo, hi) = self.range(l);
        let (lo, hi) = (lo.max(t_lo), hi.min(t_hi));
        (lo <= hi).then_some((lo, hi))
    }

    fn constant(&self, l: Lin) -> Option<i128> {
        let (lo, hi) = self.range(l);
        (lo == hi).then_some(lo)
    }

    /// `a >= b` para todos los valores posibles.
    fn proves(&self, a: Lin, b: Lin) -> bool {
        let mut steps = STEPS;
        self.reaches(a.base, b.base, b.add.saturating_sub(a.add), 5, &mut steps)
    }

    /// `from >= to + k`, siguiendo relaciones conocidas.
    fn reaches(&self, from: u32, to: u32, k: i128, depth: u32, steps: &mut u32) -> bool {
        if from == to {
            return k <= 0;
        }
        let s = &self.syms[from as usize];
        if s.lo >= self.syms[to as usize].hi.saturating_add(k) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let mut e = s.edges;
        while e != NONE && *steps > 0 {
            *steps -= 1;
            let edge = &self.edges[e as usize];
            if self.reaches(edge.to, to, k.saturating_sub(edge.k), depth - 1, steps) {
                return true;
            }
            e = edge.next;
        }
        false
    }

    fn save(&mut self, sym: u32) {
        let s = &self.syms[sym as usize];
        self.undo.push(Undo::Sym { sym, lo: s.lo, hi: s.hi, edges: s.edges });
    }

    fn narrow(&mut self, sym: u32, lo: i128, hi: i128) {
        let s = &self.syms[sym as usize];
        if sym != 0 && (lo > s.lo || hi < s.hi) {
            self.save(sym);
            let s = &mut self.syms[sym as usize];
            s.lo = s.lo.max(lo);
            s.hi = s.hi.min(hi);
        }
    }

    /// Desde aquí `a >= b`. `false` si contradice lo que ya se sabe: por ahí no se pasa.
    fn learn(&mut self, a: Lin, b: Lin) -> bool {
        if self.proves(b, a.plus(1)) {
            return false;
        }
        if a.base == b.base {
            return true;
        }
        let k = b.add.saturating_sub(a.add);
        let (lo, hi) = (self.syms[b.base as usize].lo, self.syms[a.base as usize].hi);
        self.narrow(a.base, lo.saturating_add(k), i128::MAX);
        self.narrow(b.base, i128::MIN, hi.saturating_sub(k));
        if a.base != 0 && b.base != 0 && (-FAR..FAR).contains(&k) {
            self.save(a.base);
            let next = self.syms[a.base as usize].edges;
            self.edges.push(Edge { to: b.base, k, next });
            self.syms[a.base as usize].edges = self.edges.len() as u32 - 1;
        }
        true
    }

    fn mark(&self) -> Mark {
        Mark { syms: self.syms.len(), edges: self.edges.len(), conds: self.conds.len(), undo: self.undo.len() }
    }

    fn leave(&mut self, mark: Mark) {
        while self.undo.len() > mark.undo {
            match self.undo.pop() {
                Some(Undo::Name(n, Some(v))) => {
                    self.env.insert(n, v);
                }
                Some(Undo::Name(n, None)) => {
                    self.env.remove(n);
                }
                Some(Undo::Sym { sym, lo, hi, edges }) => {
                    let s = &mut self.syms[sym as usize];
                    (s.lo, s.hi, s.edges) = (lo, hi, edges);
                }
                None => break,
            }
        }
        self.syms.truncate(mark.syms);
        self.edges.truncate(mark.edges);
        self.conds.truncate(mark.conds);
    }

    fn bind(&mut self, name: &'a str, v: Val) {
        let old = self.env.insert(name, v);
        self.undo.push(Undo::Name(name, old));
    }

    /// Lo que se puede contar de `v` fuera del ámbito que empezó en `mark`.
    fn export(&self, v: Val, mark: &Mark) -> Left {
        match v {
            Val::Int(l, sem) => {
                let (lo, hi) = self.range(l);
                Left::Int { same: ((l.base as usize) < mark.syms).then_some(l), lo, hi, sem }
            }
            Val::Bool(c) => self.decide(c).map_or(Left::Other, Left::Bool),
            _ => Left::Other,
        }
    }

    fn import(&mut self, v: Left) -> Val {
        match v {
            Left::Int { same: Some(l), sem, .. } => Val::Int(l, sem),
            Left::Int { lo, hi, sem, .. } => Val::Int(self.fresh(lo, hi, Name::None), sem),
            Left::Bool(b) => Val::Bool(Cond::Known(b)),
            Left::Other => Val::Other,
        }
    }

    // --- Condiciones -------------------------------------------------------------------

    fn cond(&mut self, c: Cond) -> u32 {
        self.conds.push(c);
        self.conds.len() as u32 - 1
    }

    fn not(&mut self, c: Cond) -> Cond {
        match c {
            Cond::Known(b) => Cond::Known(!b),
            Cond::Unknown => Cond::Unknown,
            Cond::Not(c) => self.conds[c as usize],
            c => Cond::Not(self.cond(c)),
        }
    }

    fn compare(&mut self, op: CmpOp, a: Lin, b: Lin) -> Cond {
        match op {
            CmpOp::Ge => Cond::Ge(a, b),
            CmpOp::Le => Cond::Ge(b, a),
            CmpOp::Lt => self.not(Cond::Ge(a, b)),
            CmpOp::Gt => self.not(Cond::Ge(b, a)),
            CmpOp::Eq => Cond::Eq(a, b),
            CmpOp::Ne => self.not(Cond::Eq(a, b)),
        }
    }

    fn decide(&self, c: Cond) -> Option<bool> {
        self.decide_within(c, 8)
    }

    fn decide_within(&self, c: Cond, depth: u32) -> Option<bool> {
        if depth == 0 {
            return None;
        }
        let sub = |c: u32| self.decide_within(self.conds[c as usize], depth - 1);
        match c {
            Cond::Known(b) => Some(b),
            Cond::Unknown => None,
            Cond::Ge(a, b) if self.proves(a, b) => Some(true),
            Cond::Ge(a, b) => self.proves(b, a.plus(1)).then_some(false),
            Cond::Eq(a, b) if a == b => Some(true),
            Cond::Eq(a, b) if self.proves(a, b.plus(1)) || self.proves(b, a.plus(1)) => Some(false),
            Cond::Eq(a, b) => (self.proves(a, b) && self.proves(b, a)).then_some(true),
            Cond::Not(c) => sub(c).map(|b| !b),
            Cond::And(a, b) => match (sub(a), sub(b)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Cond::Or(a, b) => match (sub(a), sub(b)) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
        }
    }

    /// Desde aquí `c` vale `is`. `false` si no puede ser.
    fn assume(&mut self, c: Cond, is: bool) -> bool {
        self.assume_within(c, is, 8)
    }

    fn assume_within(&mut self, c: Cond, is: bool, depth: u32) -> bool {
        if depth == 0 {
            return true;
        }
        match (c, is) {
            (Cond::Known(b), _) => b == is,
            (Cond::Unknown, _) => true,
            (Cond::Ge(a, b), true) => self.learn(a, b),
            (Cond::Ge(a, b), false) => self.learn(b, a.plus(1)),
            (Cond::Eq(a, b), true) => self.learn(a, b) && self.learn(b, a),
            (Cond::Eq(a, b), false) if self.proves(a, b) => self.learn(a, b.plus(1)),
            (Cond::Eq(a, b), false) if self.proves(b, a) => self.learn(b, a.plus(1)),
            (Cond::Eq(..), false) => true,
            (Cond::Not(c), _) => self.assume_within(self.conds[c as usize], !is, depth - 1),
            (Cond::And(a, b), true) | (Cond::Or(a, b), false) => {
                self.assume_within(self.conds[a as usize], is, depth - 1)
                    && self.assume_within(self.conds[b as usize], is, depth - 1)
            }
            // De «no las dos» o «al menos una» solo se saca algo si ya se conoce una.
            (Cond::And(a, b), false) | (Cond::Or(a, b), true) => {
                let (a, b) = (self.conds[a as usize], self.conds[b as usize]);
                let other = if self.decide(a) == Some(!is) {
                    b
                } else if self.decide(b) == Some(!is) {
                    a
                } else {
                    return true;
                };
                self.assume_within(other, is, depth - 1)
            }
        }
    }

    // --- Expresiones ---------------------------------------------------------------------

    /// El valor de `e`. De paso, avisa de las lecturas `x[i]` que lleva dentro.
    fn expr(&mut self, e: &'a Expr) -> Val {
        match e {
            Expr::Var(n) => self.env.get(n.as_str()).copied().unwrap_or(Val::Other),
            Expr::Lit(lit, ty) => self.literal(lit, ty.as_ref()),
            Expr::Index(base, idx) => {
                self.element(What::Read, base, idx);
                Val::Other
            }
            Expr::Field(base, _) => {
                self.expr(base);
                Val::Other
            }
        }
    }

    fn literal(&mut self, lit: &Literal, ty: Option<&TypeExpr>) -> Val {
        match (lit, ty) {
            (Literal::Bool(b), _) => Val::Bool(Cond::Known(*b)),
            (Literal::UInt(u), Some(TypeExpr::Int { signed, width, sem })) => {
                Val::Int(Lin::known(wrapped(*u as i128, *signed, width_bits(*width))), Some(*sem))
            }
            (Literal::UInt(u), None) => Val::Int(Lin::known(*u as i128), None),
            (Literal::UInt(u), Some(TypeExpr::Float { width, .. })) => float(*u as f64, *width),
            (Literal::Float(x), Some(TypeExpr::Float { width, .. })) => float(*x, *width),
            (Literal::Float(x), None) => Val::Float(*x),
            _ => Val::Other,
        }
    }

    /// `e` como entero entre `lo` y `hi`, que son los límites de su tipo.
    fn int(&mut self, e: &'a Expr, (lo, hi): (i128, i128)) -> (Lin, Option<IntSem>) {
        match self.expr(e) {
            Val::Int(l, sem) => {
                let (l_lo, l_hi) = self.range(l);
                if l_lo < lo || l_hi > hi {
                    self.narrow(l.base, lo.saturating_sub(l.add), hi.saturating_sub(l.add));
                }
                (l, sem)
            }
            _ => {
                let name = match e {
                    Expr::Var(n) => Name::Value(n),
                    _ => Name::None,
                };
                let l = self.fresh(lo, hi, name);
                // El mismo nombre es siempre el mismo valor.
                if let Expr::Var(n) = e
                    && matches!(self.env.get(n.as_str()), Some(Val::Other))
                {
                    self.bind(n, Val::Int(l, None));
                }
                (l, None)
            }
        }
    }

    /// Un índice o una longitud.
    fn size(&mut self, e: &'a Expr) -> Lin {
        self.int(e, (i128::MIN, i128::MAX)).0
    }

    fn boolean(&mut self, e: &'a Expr) -> Cond {
        match self.expr(e) {
            Val::Bool(c) => c,
            _ => Cond::Unknown,
        }
    }

    fn slice(&mut self, e: &'a Expr) -> (Lin, Option<u64>) {
        match self.expr(e) {
            Val::Slice(len, bytes) => (len, bytes),
            _ => {
                let name = match e {
                    Expr::Var(n) => Name::Len(n),
                    _ => Name::None,
                };
                let len = self.fresh(0, MAX_LEN, name);
                if let Expr::Var(n) = e
                    && matches!(self.env.get(n.as_str()), Some(Val::Other))
                {
                    self.bind(n, Val::Slice(len, None));
                }
                (len, None)
            }
        }
    }

    /// Condiciones de `alt`, `variant` y `contract`, con cortocircuito.
    fn bool_expr(&mut self, b: &'a BoolExpr) -> Cond {
        match b {
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
                let and = matches!(b, BoolExpr::And(..));
                let a = self.bool_expr(l);
                let known = self.decide(a);
                if known == Some(!and) {
                    return Cond::Known(!and);
                }
                // La derecha solo se mira a veces: en la primera o la última vuelta no cuenta.
                let quiet = self.muted;
                self.muted |= known.is_none() && self.pass != Pass::Any;
                let c = self.bool_expr(r);
                self.muted = quiet;
                let (a, c) = (self.cond(a), self.cond(c));
                if and { Cond::And(a, c) } else { Cond::Or(a, c) }
            }
            BoolExpr::Not(x) => {
                let c = self.bool_expr(x);
                self.not(c)
            }
            BoolExpr::Cmp { left, op, right } => match (self.expr(left), self.expr(right)) {
                (Val::Int(a, _), Val::Int(b, _)) => self.compare(*op, a, b),
                _ => Cond::Unknown,
            },
            BoolExpr::Prim { name, args } => match self.primop(name, None, args) {
                Val::Bool(c) => c,
                _ => Cond::Unknown,
            },
        }
    }

    // --- Avisos ----------------------------------------------------------------------------

    fn warn(&mut self, what: What, why: String, expected: &str) {
        if self.report || self.muted || !self.seen.insert(self.at.0) {
            return;
        }
        let when = match self.pass {
            Pass::Any => "always traps",
            Pass::First => "traps in the first iteration of the loop",
            Pass::Last => "traps in the last iteration of the loop",
        };
        let what = match what {
            What::Op(name) => format!("`{name}`"),
            What::Read => "This read".into(),
            What::Io => "This `io` operation".into(),
            What::Atomic => "This atomic operation".into(),
        };
        self.out.push(Found {
            node: match self.at.0 {
                Site::Node(n) => Some(n),
                Site::Region(_) => None,
            },
            span: self.at.1,
            message: format!("{what} {when}: {why}."),
            expected: expected.to_string(),
        });
    }

    // Las pasadas de la primera y última vuelta solo buscan fallos
    // seguros. Para una obligación interesa la vuelta arbitraria.
    fn pending(&mut self, message: String, expected: &str) {
        if self.muted || self.pass != Pass::Any || !self.obligations.insert((self.at.0, message.clone())) {
            return;
        }
        self.out.push(Found {
            node: match self.at.0 { Site::Node(n) => Some(n), Site::Region(_) => None },
            span: self.at.1,
            message,
            expected: expected.to_string(),
        });
    }

    fn show(&self, l: Lin) -> Option<String> {
        if let Some(c) = self.constant(l) {
            return Some(c.to_string());
        }
        let name = match self.syms[l.base as usize].name {
            Name::None => return None,
            Name::Value(n) => n.to_string(),
            Name::Len(n) => format!("len({n})"),
        };
        Some(match l.add {
            0 => name,
            k if k > 0 => format!("{name} + {k}"),
            k => format!("{name} - {}", k.unsigned_abs()),
        })
    }

    /// `l`, o que como poco vale tanto.
    fn at_least(&self, l: Lin) -> String {
        self.show(l).unwrap_or_else(|| format!("at least {}", self.range(l).0))
    }

    /// `x[i]`, un `load`, un `store`... `false` si seguro que se sale.
    fn element(&mut self, what: What, slice: &'a Expr, index: &'a Expr) {
        let (len, _) = self.slice(slice);
        let i = self.size(index);
        let name = match slice {
            Expr::Var(n) => n.as_str(),
            _ => "the slice",
        };
        if self.report {
            let idx = self.show(i).unwrap_or_else(|| "index".into());
            if self.range(i).0 < 0 || !self.proves(len, i.plus(1)) {
                self.pending(format!("Unproven access to `{name}`: need 0 <= {idx} < len({name})."),
                    "Check the index or give the required minimum length.");
            } else if let Some((out, cur)) = self.window && out == name && !self.proves(cur, i.plus(1)) {
                self.pending(format!("Unproven access to `{name}`: {idx} must precede the current position."), "Read only the written prefix.");
            }
            return;
        }
        if self.range(i).1 < 0 {
            let why = format!("index {} is negative", self.at_least(i));
            self.warn(what, why, "Use an index from 0 to the length minus 1.");
        } else if self.beyond(i, len) {
            let below = if self.range(i).0 > MAX_LEN { " (a subtraction went below 0)" } else { "" };
            let why = match self.constant(len) {
                Some(0) => format!("`{name}` is empty"),
                Some(n) => format!("index {}{below} is out of bounds, the length of `{name}` is {n}", self.at_least(i)),
                None if i == len => format!("the index is the length of `{name}`"),
                None => format!("index {}{below} is never below the length of `{name}`", self.at_least(i)),
            };
            self.warn(what, why, "The last valid index is the length minus 1.");
        } else if let Some((out, cur)) = self.window
            && out == name
            && self.beyond(i, cur)
        {
            let why = format!("`{name}` can only read what the loop has already written, and that position comes later");
            self.warn(what, why, "Read a position before the current one, or carry the value in an accumulator.");
        }
    }

    fn length(&self, len: Lin) -> String {
        self.show(len).unwrap_or_else(|| format!("at most {}", self.range(len).1))
    }

    /// `i >= len` siempre. Si también se puede probar lo contrario, por aquí no se pasa.
    fn beyond(&self, i: Lin, len: Lin) -> bool {
        self.proves(i, len) && !self.proves(len, i.plus(1))
    }

    /// El tramo `x[at..at + n)` de un slice de `len`. Si puede caber, se queda sabido; si no,
    /// da `false`.
    fn span(&mut self, what: What, len: Lin, at: Lin, n: Lin) -> bool {
        let (at_lo, _) = self.range(at);
        let (n_lo, _) = self.range(n);
        let end = match (self.constant(at), self.constant(n)) {
            (Some(k), _) => n.plus(k),
            (_, Some(k)) => at.plus(k),
            _ => at.plus(n_lo.max(0)),
        };
        if self.beyond(end, len.plus(1)) || self.beyond(n.plus(at_lo.max(0)), len.plus(1)) || self.beyond(at, len.plus(1)) {
            let why = match (self.show(at), self.show(n)) {
                (Some(a), Some(n)) if a == "0" => format!("{n} elements do not fit in {}", self.length(len)),
                (Some(a), Some(n)) => format!("{n} elements from {a} do not fit in {}", self.length(len)),
                _ => format!("it needs at least {} elements and there are {}", self.range(end).0, self.length(len)),
            };
            self.warn(what, why, "The start plus the length must not exceed the length of the slice.");
            return false;
        }
        self.learn(len, end);
        true
    }

    /// Los `n` bloques de `w` elementos de una salida de `par_blocks`, que tienen que caber en `len`.
    fn blocks(&mut self, len: Lin, n: Lin, w: Lin) {
        let (n_lo, w_lo) = (self.range(n).0.max(0), self.range(w).0.max(0));
        if n_lo.saturating_mul(w_lo) <= self.range(len).1
            && (n_lo == 0 || !self.beyond(w, len.plus(1)))
            && (w_lo == 0 || !self.beyond(n, len.plus(1)))
        {
            return;
        }
        let why = match (self.show(n), self.show(w)) {
            (Some(n), Some(w)) => format!("{n} blocks of {w} elements do not fit in {}", self.length(len)),
            _ => format!("it needs at least {} elements and there are {}", n_lo.saturating_mul(w_lo), self.length(len)),
        };
        self.warn(What::Op("par_blocks"), why, "The number of blocks times their size must not exceed the length of the slice.");
    }

    // --- Regiones --------------------------------------------------------------------------

    fn region(&mut self, rid: RegionId) -> Vec<Val> {
        let m = self.m;
        let reg = m.region(rid);
        for &nid in &reg.nodes {
            let node = m.node(nid);
            self.at = (Site::Node(nid), node.span);
            // Lo que genera una declaración lleva la posición de esa declaración.
            self.muted = node.span == self.f.span;
            let (a, b) = self.node(node);
            for (k, name) in node.bindings.iter().enumerate() {
                self.bind(name, [a, b].get(k).copied().unwrap_or(Val::Other));
            }
            self.at.1 = node.span;
        }
        // Una expresión no tiene posición propia: la de la última operación.
        self.at.0 = Site::Region(rid);
        self.muted = self.at.1 == self.f.span;
        terminator_exprs(&reg.term).into_iter().map(|e| self.expr(e)).collect()
    }

    /// Una rama bajo `cond == is`. `None` si por ahí no se pasa nunca.
    fn branch(&mut self, rid: RegionId, cond: Cond, is: bool) -> Option<Vec<Left>> {
        let (mark, at) = (self.mark(), self.at);
        let vals = self.assume(cond, is).then(|| {
            let vals = self.region(rid);
            vals.into_iter().map(|v| self.export(v, &mark)).collect()
        });
        self.leave(mark);
        self.at = at;
        vals
    }

    /// Ramas en orden: la primera cuya condición se cumple, o la última.
    fn choose(&mut self, arms: &[(Cond, RegionId)], otherwise: RegionId) -> Vec<Val> {
        let outer = self.mark();
        let mut all: Vec<Vec<Left>> = Vec::new();
        for &(c, rid) in arms.iter().chain([&(Cond::Known(true), otherwise)]) {
            match self.decide(c) {
                Some(false) => continue,
                Some(true) => {
                    all.extend(self.branch(rid, Cond::Known(true), true));
                    break;
                }
                // En la primera o la última vuelta solo cuenta lo que se ejecuta seguro.
                None if self.pass != Pass::Any => {
                    all.clear();
                    break;
                }
                None => all.extend(self.branch(rid, c, true)),
            }
            if !self.assume(c, false) {
                break;
            }
        }
        // Los valores que salen no pueden nombrar nada de lo supuesto aquí dentro.
        let joined = all.into_iter().reduce(|a, b| a.into_iter().zip(b).map(|(a, b)| join(a, b)).collect());
        self.leave(outer);
        joined.unwrap_or_default().into_iter().map(|v| self.import(v)).collect()
    }

    fn looped(&mut self, l: &Loop<'a>) {
        // Un bucle que no da ninguna vuelta no para nada.
        if self.proves(l.start, l.end) {
            return;
        }
        let (at, pass, muted, window) = (self.at, self.pass, self.muted, self.window);
        let runs = self.proves(l.end, l.start.plus(1));
        let passes: &[Pass] = match pass {
            Pass::Any if l.has_last => &[Pass::Any, Pass::First, Pass::Last],
            Pass::Any => &[Pass::Any, Pass::First],
            _ if !runs => &[],
            Pass::Last if l.has_last => &[Pass::Last],
            _ => &[Pass::First],
        };
        for &p in passes {
            let mark = self.mark();
            self.at = at;
            self.muted = muted;
            // Dentro de una última vuelta se sigue en ella, aunque del bucle interior se mire la primera.
            self.pass = if pass == Pass::Any { p } else { pass };
            let runs = self.learn(l.end, l.start.plus(1));
            let i = match p {
                Pass::First => l.start,
                Pass::Last => l.end.plus(-1),
                Pass::Any => {
                    let (lo, hi) = (self.range(l.start).0, self.range(l.end).1.saturating_sub(1));
                    let i = self.fresh(lo, hi.max(lo), Name::Value(l.idx));
                    self.learn(i, l.start);
                    self.learn(l.end, i.plus(1));
                    i
                }
            };
            if runs {
                // Los bucles de dentro siguen leyendo la misma salida.
                if let Some(w) = l.window {
                    self.window = Some((w, i));
                }
                if let Some(j) = l.segment {
                    let j_val = if p == Pass::First { Lin::known(0) } else { self.fresh(0, MAX_LEN, Name::Value(j)) };
                    self.bind(j, Val::Int(j_val, Some(IntSem::Wrap)));
                }
                // En la primera vuelta los acumuladores valen lo que dice `init`.
                let inits = if p == Pass::First { l.inits } else { &[] };
                let mut inits: Vec<Val> = inits.iter().map(|e| self.expr(e)).collect();
                inits.resize(l.accs.len(), Val::Other);
                for (name, v) in l.accs.iter().zip(inits) {
                    self.bind(name, v);
                }
                self.bind(l.idx, Val::Int(i, l.sem));
                if let Some(v) = l.elem {
                    self.bind(v, Val::Other);
                }
                self.region(l.body);
            }
            self.leave(mark);
            self.window = window;
        }
        (self.at, self.pass, self.muted) = (at, pass, muted);
    }

    // --- Nodos -----------------------------------------------------------------------------

    /// Los dos primeros resultados: los demás son tokens.
    fn node(&mut self, node: &'a Node) -> (Val, Val) {
        const WRAP: Option<IntSem> = Some(IntSem::Wrap);
        let one = |v: Val| (v, Val::Other);
        let first = node.bindings.first().map_or(Name::None, |n| Name::Value(n));
        match &node.kind {
            NodeKind::Const { lit, ty } => one(self.literal(lit, Some(ty))),
            NodeKind::PrimOp { name, sem, args } => {
                let sem = match sem {
                    Some(OpSem::Int(s)) => Some(*s),
                    _ => None,
                };
                let v = self.primop(name, sem, args);
                self.name(v, first);
                one(v)
            }
            NodeKind::Cast { target_ty, value } => {
                let v = self.cast(target_ty, value);
                self.name(v, first);
                one(v)
            }
            NodeKind::FieldGet { base, .. } => {
                self.expr(base);
                one(Val::Other)
            }
            NodeKind::SliceLen { slice } => one(Val::Int(self.slice(slice).0, WRAP)),
            NodeKind::SliceSub { slice, at, len } => {
                let (whole, bytes) = self.slice(slice);
                let (at, n) = (self.size(at), self.size(len));
                one(if self.span(What::Op("slice.sub"), whole, at, n) { Val::Slice(n, bytes) } else { Val::Other })
            }
            NodeKind::Load { slice, index, .. } => {
                self.element(What::Op("load"), slice, index);
                one(Val::Other)
            }
            NodeKind::Store { slice, index, value, .. } => {
                self.expr(value);
                self.element(What::Op("store"), slice, index);
                one(Val::Other)
            }
            NodeKind::AtomicRmw { slice, index, value, .. } => {
                self.expr(value);
                self.element(What::Atomic, slice, index);
                one(Val::Other)
            }
            NodeKind::AtomicCas { slice, index, expected, new, .. } => {
                self.expr(expected);
                self.expr(new);
                self.element(What::Op("atomic.cas"), slice, index);
                one(Val::Other)
            }
            NodeKind::RegionAlloc { len, elem_ty, .. } => {
                let n = self.size(len);
                one(Val::Slice(n, elem_ty.view_bytes()))
            }
            NodeKind::RegionSplit { slice, at, .. } => {
                let (whole, bytes) = self.slice(slice);
                let k = self.size(at);
                if self.beyond(k, whole.plus(1)) {
                    let why = format!("position {} is past the end, the length is {}", self.at_least(k), self.length(whole));
                    self.warn(What::Op("region.split"), why, "The position must not exceed the length of the slice.");
                    return one(Val::Other);
                }
                self.learn(whole, k);
                let rest = self.minus(whole, k);
                (Val::Slice(k, bytes), Val::Slice(rest, bytes))
            }
            NodeKind::RegionFreeze { slice, .. } => {
                let (len, bytes) = self.slice(slice);
                one(Val::Slice(len, bytes))
            }
            NodeKind::RegionBytes { data, .. } => one(Val::Slice(Lin::known(data.len() as i128), Some(1))),
            NodeKind::RegionView { elem_ty, slice, .. } => one(self.view(slice, elem_ty)),
            NodeKind::RegionEscape { .. } | NodeKind::RegionUnview { .. } | NodeKind::RegionJoin { .. } => one(Val::Other),
            NodeKind::Gamma { cond, then_region, else_region } => {
                let c = self.boolean(cond);
                let vals = self.choose(&[(c, *then_region)], *else_region);
                self.results(node, vals)
            }
            NodeKind::Contract { tag, pred, fast, fallback, .. } => {
                let c = match (tag, pred) {
                    (EpistemicTag::Proven, _) => Cond::Known(true),
                    (_, PredExpr::Bool(b)) => self.bool_expr(b),
                    _ => Cond::Unknown,
                };
                let vals = self.choose(&[(c, *fast)], *fallback);
                self.results(node, vals)
            }
            NodeKind::Alt { branches, select, .. } => {
                let Some(sel) = select else {
                    let Some((&main, rest)) = branches.split_first() else { return one(Val::Other) };
                    // Todas calculan lo mismo; cuál se ejecuta lo decide el compilador.
                    let arms: Vec<_> = rest.iter().map(|&r| (Cond::Unknown, r)).collect();
                    let arms = if self.pass == Pass::Any { &arms[..] } else { &[] };
                    let vals = self.choose(arms, main);
                    return self.results(node, vals);
                };
                let mut arms = Vec::new();
                for (c, k) in &sel.arms {
                    let c = self.bool_expr(c);
                    arms.extend(branches.get(*k).map(|&r| (c, r)));
                }
                let Some(&otherwise) = branches.get(sel.default) else { return one(Val::Other) };
                let vals = self.choose(&arms, otherwise);
                self.results(node, vals)
            }
            NodeKind::Variant { arms, otherwise, .. } => {
                let arms: Vec<_> = arms.iter().map(|(c, r)| (self.bool_expr(c), *r)).collect();
                let vals = self.choose(&arms, *otherwise);
                self.results(node, vals)
            }
            NodeKind::ThetaSeq { in_slice, out_slice, spans, segment, inits, idx_var, acc_vars, elem_var, body, .. } => {
                let (len, _) = self.slice(in_slice);
                self.slice(out_slice);
                if let Some((l, _)) = segment {
                    let l = self.size(l);
                    let runs = self.pass == Pass::Any || self.proves(len, Lin::known(1));
                    if self.constant(l) == Some(0) && runs && !self.proves(Lin::known(0), len) {
                        self.warn(What::Op("theta_seq"), "its segments are 0 long".into(), "`segment` must be at least 1.");
                    }
                }
                self.looped(&Loop {
                    idx: idx_var,
                    start: Lin::known(0),
                    end: len,
                    sem: WRAP,
                    accs: acc_vars,
                    inits,
                    elem: Some(elem_var),
                    segment: segment.as_ref().map(|(_, j)| j.as_str()),
                    window: match out_slice {
                        Expr::Var(n) => Some(n),
                        _ => None,
                    },
                    has_last: spans.is_none(),
                    body: *body,
                });
                one(Val::Other)
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                let end = self.size(max);
                self.looped(&Loop {
                    idx: idx_var,
                    start: Lin::known(0),
                    end,
                    sem: WRAP,
                    accs: acc_vars,
                    inits,
                    elem: None,
                    segment: None,
                    window: None,
                    has_last: false,
                    body: *body,
                });
                one(Val::Other)
            }
            NodeKind::ParMap { in_slice, idx_var, elem_var, body, .. }
            | NodeKind::ParMapReduce { in_slice, idx_var, elem_var, body, .. }
            | NodeKind::ParCompact { in_slice, idx_var, elem_var, body, .. } => {
                let (len, _) = self.slice(in_slice);
                self.parallel(len, idx_var, Some(elem_var), *body);
                if let NodeKind::ParCompact { out_slice, .. } = &node.kind {
                    let (room, _) = self.slice(out_slice);
                    let n = self.fresh(0, self.range(len).1.min(self.range(room).1).max(0), first);
                    self.learn(len, n);
                    self.learn(room, n);
                    return one(Val::Int(n, WRAP));
                }
                one(Val::Other)
            }
            NodeKind::ParFor { out_slice, idx_var, body, .. } => {
                let (len, _) = self.slice(out_slice);
                self.parallel(len, idx_var, None, *body);
                one(Val::Other)
            }
            NodeKind::ParBlocks { count, outs, idx_var, body } => {
                let n = self.size(count);
                let mark = self.mark();
                for o in outs {
                    let ((len, bytes), w) = (self.slice(&o.slice), self.size(&o.size));
                    self.blocks(len, n, w);
                    self.bind(&o.slice_var, Val::Slice(w, bytes));
                }
                self.parallel(n, idx_var, None, *body);
                self.leave(mark);
                one(Val::Other)
            }
            NodeKind::Fold { start, end, init, idx_var, body, .. } => {
                let (end, sem) = self.int(end, (i128::MIN, i128::MAX));
                let start = self.size(start);
                self.expr(init);
                self.looped(&Loop {
                    idx: idx_var,
                    start,
                    end,
                    sem,
                    accs: &[],
                    inits: &[],
                    elem: None,
                    segment: None,
                    window: None,
                    has_last: true,
                    body: *body,
                });
                one(Val::Other)
            }
            NodeKind::Io { op, args, .. } => {
                // El tramo del búfer que se pide: dónde empiezan su principio y su longitud.
                let part = match op {
                    IoOp::Post | IoOp::ReadSome | IoOp::WriteSome | IoOp::ReadAt => Some((1, Some(2), 3)),
                    IoOp::ReadStart | IoOp::ReadAhead | IoOp::PwriteStart => Some((1, None, 3)),
                    IoOp::WriteStart => Some((1, None, 2)),
                    IoOp::Poll => Some((0, None, 1)),
                    _ => None,
                };
                if let Some((buf, at, n)) = part
                    && let (Some(buf), Some(n)) = (args.get(buf), args.get(n))
                {
                    let (len, _) = self.slice(buf);
                    let at = at.and_then(|k| args.get(k)).map_or(Lin::known(0), |e| self.size(e));
                    let n = self.size(n);
                    self.span(What::Io, len, at, n);
                }
                one(Val::Other)
            }
            NodeKind::Call { args, .. } | NodeKind::ForeignCall { args, .. } => {
                for a in args {
                    self.expr(a);
                }
                one(Val::Other)
            }
        }
    }

    fn parallel(&mut self, end: Lin, idx: &'a str, elem: Option<&'a str>, body: RegionId) {
        self.looped(&Loop {
            idx,
            start: Lin::known(0),
            end,
            sem: Some(IntSem::Wrap),
            accs: &[],
            inits: &[],
            elem,
            segment: None,
            window: None,
            has_last: true,
            body,
        });
    }

    /// Para los mensajes: el nombre de quien lo calculó, si aún no tenía.
    fn name(&mut self, v: Val, name: Name<'a>) {
        if let Val::Int(l, _) = v
            && l.add == 0
            && l.base != 0
            && l.base as usize == self.syms.len() - 1
            && let s = &mut self.syms[l.base as usize]
            && matches!(s.name, Name::None)
        {
            s.name = name;
        }
    }

    fn results(&mut self, node: &Node, vals: Vec<Val>) -> (Val, Val) {
        let mut vals = vals.into_iter();
        // El orden de los resultados es el del `yield`; más de dos no hacen falta.
        match node.bindings.len() {
            0 => (Val::Other, Val::Other),
            _ => (vals.next().unwrap_or(Val::Other), vals.next().unwrap_or(Val::Other)),
        }
    }

    /// `whole - k`, sabiendo que cabe.
    fn minus(&mut self, whole: Lin, k: Lin) -> Lin {
        if whole.base == k.base {
            return Lin::known(whole.add.saturating_sub(k.add).max(0));
        }
        let ((w_lo, w_hi), (k_lo, k_hi)) = (self.range(whole), self.range(k));
        if k_lo == k_hi {
            return whole.plus(-k_lo);
        }
        let rest = self.fresh(w_lo.saturating_sub(k_hi).max(0), w_hi.saturating_sub(k_lo.max(0)).max(0), Name::None);
        self.learn(whole, rest.plus(k_lo.max(0)));
        self.learn(rest, whole.plus(k_hi.saturating_neg()));
        rest
    }

    fn view(&mut self, slice: &'a Expr, to: &TypeExpr) -> Val {
        let (len, from) = self.slice(slice);
        let (Some(from), Some(to)) = (from, to.view_bytes()) else { return Val::Other };
        let (from, to) = (from as i128, to as i128);
        if let Some(n) = self.constant(len) {
            if n.saturating_mul(from) % to != 0 {
                let why = format!("{} bytes are not a whole number of {to}-byte elements", n.saturating_mul(from));
                self.warn(What::Op("region.view"), why, "The length in bytes must be a multiple of the size of the new element.");
            }
            return Val::Slice(Lin::known(n.saturating_mul(from) / to), Some(to as u64));
        }
        if from == to {
            return Val::Slice(len, Some(to as u64));
        }
        let (lo, hi) = self.range(len);
        let n = self.fresh(lo.saturating_mul(from) / to, hi.saturating_mul(from) / to, Name::None);
        if from > to { self.learn(n, len) } else { self.learn(len, n) };
        Val::Slice(n, Some(to as u64))
    }

    // --- Operaciones -------------------------------------------------------------------------

    fn primop(&mut self, name: &'a str, sem: Option<IntSem>, args: &'a [Expr]) -> Val {
        if name == "select" {
            let [c, a, b] = args else { return Val::Other };
            let c = self.boolean(c);
            let (a, b) = (self.expr(a), self.expr(b));
            return match self.decide(c) {
                Some(true) => a,
                Some(false) => b,
                None => match (a, b) {
                    (Val::Int(x, sem), Val::Int(y, _)) if x == y => Val::Int(x, sem),
                    (Val::Int(x, sem), Val::Int(y, other)) => {
                        let ((x_lo, x_hi), (y_lo, y_hi)) = (self.range(x), self.range(y));
                        Val::Int(self.fresh(x_lo.min(y_lo), x_hi.max(y_hi), Name::None), sem.or(other))
                    }
                    _ => Val::Other,
                },
            };
        }
        let Some((prefix, op)) = name.split_once('.') else { return Val::Other };
        if prefix == "bool" {
            return Val::Bool(self.logic(op, args));
        }
        let Some((signed, bits)) = int_prefix(prefix) else {
            for a in args {
                self.expr(a);
            }
            return Val::Other;
        };
        let ty = int_range(signed, bits);
        let what = What::Op(name);
        match args {
            [a] => {
                let (a, own) = self.int(a, ty);
                self.unary(what, op, (signed, bits), sem.or(own), a)
            }
            [a, b] => {
                let (a_val, own) = self.int(a, ty);
                let (b_val, other) = self.int(b, ty);
                let cmp = match op {
                    "eq" => CmpOp::Eq,
                    "ne" => CmpOp::Ne,
                    "lt" => CmpOp::Lt,
                    "le" => CmpOp::Le,
                    "gt" => CmpOp::Gt,
                    "ge" => CmpOp::Ge,
                    _ => {
                        // Un literal sin tipo toma el del otro operando.
                        let own = if matches!(a, Expr::Lit(_, None)) { other } else { own };
                        return self.binary(what, op, (signed, bits), sem.or(own), a_val, b_val);
                    }
                };
                Val::Bool(self.compare(cmp, a_val, b_val))
            }
            _ => Val::Other,
        }
    }

    fn logic(&mut self, op: &str, args: &'a [Expr]) -> Cond {
        match args {
            [a] if op == "not" => {
                let a = self.boolean(a);
                self.not(a)
            }
            [a, b] => {
                let (a, b) = (self.boolean(a), self.boolean(b));
                match op {
                    "and" => Cond::And(self.cond(a), self.cond(b)),
                    "or" => Cond::Or(self.cond(a), self.cond(b)),
                    _ => match (self.decide(a), self.decide(b)) {
                        (Some(a), Some(b)) => Cond::Known((a == b) == (op == "eq")),
                        _ => Cond::Unknown,
                    },
                }
            }
            _ => Cond::Unknown,
        }
    }

    /// Un valor nuevo del tipo, entre `lo` y `hi`.
    fn within(&mut self, (signed, bits): (bool, u32), lo: i128, hi: i128, sem: Option<IntSem>) -> Val {
        let (t_lo, t_hi) = int_range(signed, bits);
        let lo = lo.clamp(t_lo, t_hi);
        Val::Int(self.fresh(lo, hi.clamp(lo, t_hi), Name::None), sem)
    }

    fn unary(&mut self, what: What, op: &str, ty: (bool, u32), sem: Option<IntSem>, a: Lin) -> Val {
        let (signed, bits) = ty;
        let (t_lo, t_hi) = int_range(signed, bits);
        let Some((lo, hi)) = self.operand(a, (t_lo, t_hi)) else { return self.within(ty, t_lo, t_hi, sem) };
        // Los bits que hacen falta para escribir `x`.
        let used = |x: i128| 128 - x.leading_zeros() as i128;
        match op {
            "clz" if lo >= 0 && bits < 128 => self.within(ty, bits as i128 - used(hi), bits as i128 - used(lo), sem),
            "popcount" if lo >= 0 && bits < 128 => {
                let one = if lo == hi { lo.count_ones() as i128 } else { (lo > 0) as i128 };
                self.within(ty, one, if lo == hi { one } else { used(hi) }, sem)
            }
            "ctz" if lo == hi && lo > 0 => Val::Int(Lin::known(lo.trailing_zeros() as i128), sem),
            "popcount" | "clz" | "ctz" => self.within(ty, 0, bits as i128, sem),
            "not" if lo == hi && bits < 128 => Val::Int(Lin::known(wrapped(!lo, signed, bits)), sem),
            "neg" | "abs" if bits < 128 => {
                let (r_lo, r_hi) = match op {
                    "neg" => (-hi, -lo),
                    _ if lo >= 0 => return Val::Int(a, sem),
                    _ if hi <= 0 => (-hi, -lo),
                    _ => (0, hi.max(-lo)),
                };
                if r_lo > t_hi || r_hi < t_lo {
                    if sem == Some(IntSem::Trap) {
                        let why = format!("the result for {} does not fit in its type", self.at_least(a));
                        self.warn(what, why, "Use a wider type, or another semantics such as `wrap` or `sat`.");
                    }
                    return self.within(ty, t_lo, t_hi, sem);
                }
                if r_lo >= t_lo && r_hi <= t_hi || sem == Some(IntSem::Trap) {
                    return self.within(ty, r_lo.max(t_lo), r_hi.min(t_hi), sem);
                }
                self.within(ty, t_lo, t_hi, sem)
            }
            _ => self.within(ty, t_lo, t_hi, sem),
        }
    }

    fn binary(&mut self, what: What, op: &str, ty: (bool, u32), sem: Option<IntSem>, a: Lin, b: Lin) -> Val {
        let (signed, bits) = ty;
        let (t_lo, t_hi) = int_range(signed, bits);
        let t = (t_lo, t_hi);
        if self.report && matches!(op, "div" | "rem") {
            let divisor = self.show(b).unwrap_or_else(|| "divisor".into());
            if !self.nonzero.contains(&b) && self.operand(b, t).is_none_or(|(lo, hi)| lo <= 0 && hi >= 0) {
                self.pending(format!("Unproven {op}: need {divisor} != 0."), "Check the divisor before this operation.");
            }
            if signed && op == "div" && matches!(sem, Some(IntSem::Trap | IntSem::Wrap))
                && self.range(a).0 <= t_lo && self.range(b).0 <= -1 && self.range(b).1 >= -1 {
                self.pending("Unproven signed division: minimum value divided by -1.".into(), "Check both operands.");
            }
        }
        let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (self.operand(a, t), self.operand(b, t)) else {
            return self.within(ty, t_lo, t_hi, sem);
        };
        let natural = a_lo >= 0 && b_lo >= 0;
        if matches!(op, "div" | "rem") {
            if (b_lo, b_hi) == (0, 0) {
                self.warn(what, "the divisor is 0".into(), "Divide by something that cannot be 0.");
                return self.within(ty, t_lo, t_hi, sem);
            }
            if op == "div" && signed && (a_lo, a_hi) == (t_lo, t_lo) && (b_lo, b_hi) == (-1, -1) {
                if matches!(sem, Some(IntSem::Wrap | IntSem::Trap)) {
                    let why = "the smallest value divided by -1 does not fit in its type".into();
                    self.warn(what, why, "Use a wider type, or `sat`.");
                }
                return self.within(ty, t_lo, t_hi, sem);
            }
        }
        if matches!(op, "shl" | "shr") {
            return self.shift(what, op, ty, sem, a, b);
        }
        // Los de 128 bits no caben en estas cuentas.
        if bits == 128 {
            return self.within(ty, t_lo, t_hi, sem);
        }
        match op {
            "add" | "sub" | "mul" => {
                let exact = match op {
                    "add" => Some((a_lo + b_lo, a_hi + b_hi)),
                    "sub" if a.base == b.base => Some((a.add.saturating_sub(b.add), a.add.saturating_sub(b.add))),
                    "sub" => Some((a_lo - b_hi, a_hi - b_lo)),
                    _ => {
                        let c = [a_lo.checked_mul(b_lo), a_lo.checked_mul(b_hi), a_hi.checked_mul(b_lo), a_hi.checked_mul(b_hi)];
                        c.into_iter().collect::<Option<Vec<_>>>().and_then(|c| Some((*c.iter().min()?, *c.iter().max()?)))
                    }
                };
                let Some((lo, hi)) = exact else { return self.within(ty, t_lo, t_hi, sem) };
                if lo > t_hi || hi < t_lo {
                    return match sem {
                        Some(IntSem::Trap) => {
                            let sign = match op {
                                "add" => "+",
                                "sub" => "-",
                                _ => "*",
                            };
                            let why = match (self.show(a), self.show(b)) {
                                (Some(a), Some(b)) => format!("{a} {sign} {b} does not fit in its type"),
                                _ => "the result does not fit in its type".to_string(),
                            };
                            self.warn(what, why, "Use a wider type, or another semantics such as `wrap` or `sat`.");
                            self.within(ty, t_lo, t_hi, sem)
                        }
                        Some(IntSem::Sat) => Val::Int(Lin::known(if lo > t_hi { t_hi } else { t_lo }), sem),
                        Some(IntSem::Wrap) if lo == hi => Val::Int(Lin::known(wrapped(lo, signed, bits)), sem),
                        _ => self.within(ty, t_lo, t_hi, sem),
                    };
                }
                let fits = lo >= t_lo && hi <= t_hi;
                if !fits && sem != Some(IntSem::Trap) {
                    let (lo, hi) = if sem == Some(IntSem::Sat) { (lo, hi) } else { (t_lo, t_hi) };
                    return self.within(ty, lo, hi, sem);
                }
                // Con `trap`, si sigue es que cabía: vale la cuenta exacta.
                self.exact(op, ty, sem, [(a, a_lo, a_hi), (b, b_lo, b_hi)], (lo.max(t_lo), hi.min(t_hi)))
            }
            "div" if natural => {
                let v = self.within(ty, a_lo / b_hi.max(1), a_hi / b_lo.max(1), sem);
                self.relate(v, |r| vec![(a, r)])
            }
            "rem" if natural => {
                if self.proves(b, a.plus(1)) {
                    return Val::Int(a, sem);
                }
                let v = self.within(ty, 0, a_hi.min(b_hi - 1), sem);
                self.relate(v, |r| vec![(a, r), (b, r.plus(1))])
            }
            "min" if self.proves(b, a) => Val::Int(a, sem),
            "min" if self.proves(a, b) => Val::Int(b, sem),
            "min" => {
                let v = self.within(ty, a_lo.min(b_lo), a_hi.min(b_hi), sem);
                self.relate(v, |r| vec![(a, r), (b, r)])
            }
            "max" if self.proves(a, b) => Val::Int(a, sem),
            "max" if self.proves(b, a) => Val::Int(b, sem),
            "max" => {
                let v = self.within(ty, a_lo.max(b_lo), a_hi.max(b_hi), sem);
                self.relate(v, |r| vec![(r, a), (r, b)])
            }
            "and" | "or" | "xor" if a_lo == a_hi && b_lo == b_hi => {
                let v = match op {
                    "and" => a_lo & b_lo,
                    "or" => a_lo | b_lo,
                    _ => a_lo ^ b_lo,
                };
                Val::Int(Lin::known(v), sem)
            }
            "and" if natural => {
                let v = self.within(ty, 0, a_hi.min(b_hi), sem);
                self.relate(v, |r| vec![(a, r), (b, r)])
            }
            "or" | "xor" if natural => {
                let top = (a_hi.max(b_hi) as u128 + 1).next_power_of_two() as i128 - 1;
                self.within(ty, if op == "or" { a_lo.max(b_lo) } else { 0 }, top, sem)
            }
            _ => self.within(ty, t_lo, t_hi, sem),
        }
    }

    /// Una cuenta que no se desborda.
    fn exact(&mut self, op: &str, ty: (bool, u32), sem: Option<IntSem>, args: [(Lin, i128, i128); 2], (lo, hi): (i128, i128)) -> Val {
        let [(a, a_lo, a_hi), (b, b_lo, b_hi)] = args;
        match op {
            "add" if b_lo == b_hi => {
                let r = a.plus(b_lo);
                self.narrow(r.base, lo.saturating_sub(r.add), hi.saturating_sub(r.add));
                Val::Int(r, sem)
            }
            "add" if a_lo == a_hi => {
                let r = b.plus(a_lo);
                self.narrow(r.base, lo.saturating_sub(r.add), hi.saturating_sub(r.add));
                Val::Int(r, sem)
            }
            "sub" if b_lo == b_hi => {
                let r = a.plus(-b_lo);
                self.narrow(r.base, lo.saturating_sub(r.add), hi.saturating_sub(r.add));
                Val::Int(r, sem)
            }
            "sub" if a.base == b.base => Val::Int(Lin::known(lo), sem),
            "add" => {
                let v = self.within(ty, lo, hi, sem);
                self.relate(v, |r| vec![(r, a.plus(b_lo)), (r, b.plus(a_lo)), (a, r.plus(-b_hi)), (b, r.plus(-a_hi))])
            }
            "sub" => {
                let v = self.within(ty, lo, hi, sem);
                self.relate(v, |r| vec![(r, a.plus(-b_hi)), (a, r.plus(b_lo))])
            }
            _ => {
                let v = self.within(ty, lo, hi, sem);
                self.relate(v, |r| {
                    let mut known = Vec::new();
                    if a_lo >= 0 && b_lo >= 1 {
                        known.push((r, a));
                    }
                    if b_lo >= 0 && a_lo >= 1 {
                        known.push((r, b));
                    }
                    known
                })
            }
        }
    }

    /// Guarda las relaciones `x >= y` de un resultado, menos las que no dicen nada.
    fn relate(&mut self, v: Val, known: impl FnOnce(Lin) -> Vec<(Lin, Lin)>) -> Val {
        if let Val::Int(r, _) = v
            && r.base != 0
        {
            for (x, y) in known(r) {
                if (-FAR..FAR).contains(&x.add) && (-FAR..FAR).contains(&y.add) {
                    self.learn(x, y);
                }
            }
        }
        v
    }

    fn shift(&mut self, what: What, op: &str, ty: (bool, u32), sem: Option<IntSem>, a: Lin, k: Lin) -> Val {
        let (signed, bits) = ty;
        let (t_lo, t_hi) = int_range(signed, bits);
        let t = (t_lo, t_hi);
        let (Some((a_lo, a_hi)), Some((k_lo, k_hi))) = (self.operand(a, t), self.operand(k, t)) else {
            return self.within(ty, t_lo, t_hi, sem);
        };
        let n = bits as i128;
        if sem == Some(IntSem::Trap) && (k_lo >= n || k_hi < 0) {
            let why = format!("it shifts a value of {bits} bits by {}", self.at_least(k));
            self.warn(what, why, "Shift fewer positions than the width of the type.");
            return self.within(ty, t_lo, t_hi, sem);
        }
        // Con `wrap` cuenta el resto de dividir entre el ancho.
        let (k_lo, k_hi) = match (k_lo == k_hi, k_lo >= 0 && k_hi < n) {
            (_, true) => (k_lo, k_hi),
            (true, _) => (k_lo.rem_euclid(n), k_lo.rem_euclid(n)),
            _ => (0, n - 1),
        };
        if a_lo < 0 || bits == 128 {
            return self.within(ty, t_lo, t_hi, sem);
        }
        if op == "shr" {
            let v = self.within(ty, a_lo >> k_hi, a_hi >> k_lo, sem);
            return self.relate(v, |r| vec![(a, r)]);
        }
        match (a_lo.checked_mul(1 << k_lo), a_hi.checked_mul(1 << k_hi)) {
            (Some(lo), Some(hi)) if hi <= t_hi => {
                let v = self.within(ty, lo, hi, sem);
                self.relate(v, |r| vec![(r, a)])
            }
            (Some(lo), Some(hi)) if lo == hi => Val::Int(Lin::known(wrapped(lo, signed, bits)), sem),
            _ => self.within(ty, t_lo, t_hi, sem),
        }
    }

    fn cast(&mut self, target: &TypeExpr, value: &'a Expr) -> Val {
        let v = match value {
            // Sin tipo toma el del destino.
            Expr::Lit(lit, None) => self.literal(lit, Some(target)),
            _ => self.expr(value),
        };
        let (signed, bits, sem) = match target {
            TypeExpr::Int { signed, width, sem } => (*signed, width_bits(*width), *sem),
            TypeExpr::Float { width, .. } => {
                return match v {
                    Val::Float(x) => float(x, *width),
                    _ => Val::Other,
                };
            }
            _ => return v,
        };
        let (t_lo, t_hi) = int_range(signed, bits);
        let own = Some(sem);
        let expected = "Use a wider type, or another semantics such as `sat`.";
        match v {
            Val::Int(l, _) => {
                let (lo, hi) = self.range(l);
                if lo >= t_lo && hi <= t_hi {
                    return Val::Int(l, own);
                }
                if lo > t_hi || hi < t_lo {
                    return match sem {
                        IntSem::Trap => {
                            self.warn(What::Op("cast"), format!("{} does not fit in the target type", self.at_least(l)), expected);
                            self.within((signed, bits), t_lo, t_hi, own)
                        }
                        IntSem::Sat => Val::Int(Lin::known(if lo > t_hi { t_hi } else { t_lo }), own),
                        IntSem::Wrap if lo == hi => Val::Int(Lin::known(wrapped(lo, signed, bits)), own),
                        IntSem::Wrap => self.within((signed, bits), t_lo, t_hi, own),
                    };
                }
                match sem {
                    // Si sigue, es que cabía.
                    IntSem::Trap => {
                        self.narrow(l.base, t_lo.saturating_sub(l.add), t_hi.saturating_sub(l.add));
                        Val::Int(l, own)
                    }
                    IntSem::Sat => self.within((signed, bits), lo, hi, own),
                    IntSem::Wrap => self.within((signed, bits), t_lo, t_hi, own),
                }
            }
            Val::Bool(c) => match self.decide(c) {
                Some(b) => Val::Int(Lin::known(b as i128), own),
                None => self.within((signed, bits), 0, 1, own),
            },
            Val::Float(x) => {
                let n = bits as i32;
                let (lo, hi) = if signed { (-(2f64.powi(n - 1)), 2f64.powi(n - 1)) } else { (0.0, 2f64.powi(n)) };
                let whole = x.trunc();
                if whole >= lo && whole < hi && whole.abs() < 1e18 {
                    return Val::Int(Lin::known(whole as i128), own);
                }
                if (x.is_nan() || whole < lo || whole >= hi) && sem != IntSem::Sat {
                    self.warn(What::Op("cast"), format!("{x} does not fit in the target type"), expected);
                }
                self.within((signed, bits), t_lo, t_hi, own)
            }
            _ => Val::Int(self.fresh(t_lo, t_hi, Name::None), own),
        }
    }
}

fn float(x: f64, width: FloatWidth) -> Val {
    match width {
        FloatWidth::F64 => Val::Float(x),
        FloatWidth::F32 => Val::Float(x as f32 as f64),
        FloatWidth::F16 => Val::Other,
    }
}

/// Lo que se sabe de un valor que sale de una rama o de otra.
fn join(a: Left, b: Left) -> Left {
    match (a, b) {
        (Left::Int { same: x, lo, hi, sem }, Left::Int { same: y, lo: b_lo, hi: b_hi, sem: b_sem }) => Left::Int {
            same: if x == y { x } else { None },
            lo: lo.min(b_lo),
            hi: hi.max(b_hi),
            sem: sem.or(b_sem),
        },
        (Left::Bool(a), Left::Bool(b)) if a == b => Left::Bool(a),
        _ => Left::Other,
    }
}
