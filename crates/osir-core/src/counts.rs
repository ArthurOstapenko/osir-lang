//! Avisos para contar cuántas veces pasa el programa por una línea y con qué valores
//! (`--count`, spec/observe.md).
//!
//! Cada aviso es un nodo más del módulo, una llamada externa a [`COUNT`]. Como cualquier otra
//! llamada externa, no se puede quitar, repetir ni adelantar, así que lo que cuenta es lo que hace
//! el programa vuelta a vuelta, aunque sin avisos el compilador lo hiciera de otra manera.
use crate::facts::child_regions;
use crate::*;

/// Función externa de los avisos: `osir.count(número)`, `osir.count(número, valor)`,
/// `osir.count(número, valor, cond, op, umbral)` (el valor, solo si se cumple) y `osir.count(número, a, b)`.
pub const COUNT: &str = "osir.count";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PointKind {
    /// El programa pasa por la línea.
    Line,
    /// Empieza una vuelta del bucle que hay en la línea.
    Turn,
    /// Un nombre toma un valor.
    Value,
    /// Un par de nombres se registra conjuntamente en una tabla 2D.
    Pair,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondOp {
    Lt = 1,
    Le = 2,
    Eq = 3,
    Ne = 4,
    Gt = 5,
    Ge = 6,
}

/// Con qué se compara: un entero o un número con decimales (sus bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threshold {
    Int(i64),
    Real(u64),
}

/// Condición sobre otro valor en ámbito (`si %cond < umbral`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueCond {
    pub var: String,
    pub op: CondOp,
    pub imm: Threshold,
}

impl std::fmt::Display for ValueCond {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let op = ["<", "<=", "==", "!=", ">", ">="][self.op as usize - 1];
        write!(f, "%{} {op} ", self.var)?;
        match self.imm {
            Threshold::Int(n) => write!(f, "{n}"),
            Threshold::Real(b) => write!(f, "{:?}", f64::from_bits(b)),
        }
    }
}

/// La misma condición sobre un entero, con un umbral entero que quepa: o el resultado, si no depende del valor.
pub fn int_threshold(op: u64, imm: &Literal, signed: bool) -> Result<(u64, i64), bool> {
    let siempre = |mayor: bool| if mayor { matches!(op, 1 | 2 | 4) } else { matches!(op, 4..=6) };
    let (op, n) = match imm {
        Literal::Float(x) if x.is_nan() => return Err(op == 4),
        Literal::Float(x) if *x >= 9.2e18 => return Err(siempre(true)),
        Literal::Float(x) if *x <= -9.2e18 => return Err(siempre(false)),
        Literal::Float(x) if x.fract() != 0.0 => match op {
            1 | 2 => (2, x.floor() as i64),
            5 | 6 => (6, x.ceil() as i64),
            _ => return Err(op == 4),
        },
        Literal::Float(x) => (op, *x as i64),
        Literal::UInt(n) => (op, *n as i64),
        Literal::Bool(b) => (op, i64::from(*b)),
    };
    if !signed && n < 0 { Err(siempre(false)) } else { Ok((op, n)) }
}

/// Especificación de un par de valores `a/b` dentro de una función.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairSpec {
    pub function: String,
    pub a: String,
    pub b: String,
}

/// Un sitio donde se cuenta. Paso (`Line`/`Turn`), valor (`Value`) y par (`Pair`) se numeran aparte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Point {
    pub kind: PointKind,
    pub function: String,
    pub line: usize,
    /// De un valor, su nombre, con su condición si la lleva; de un par, `a/b`.
    pub name: String,
}

/// Pone los avisos que `wanted` acepte y dice cuáles son, en su orden dentro de cada numeración.
pub fn instrument(m: &mut Module, wanted: impl Fn(&Point) -> bool) -> Vec<Point> {
    let todos = |p: &Point| if wanted(p) { vec![None] } else { vec![] };
    instrument_ext(m, &wanted, todos, &[]).0
}

/// Dónde se pedía contar con una condición sobre un nombre que ahí no existe, y los que sí.
pub type Missing = (Point, ValueCond, Vec<String>);

/// [`instrument`] con condiciones y pares `a/b`. De cada valor cuenta una vez por condición de `conds_for`; `None`, siempre. Devuelve también las que
/// piden un nombre que no existe donde se toma el valor, con los que sí.
pub fn instrument_ext(
    m: &mut Module,
    wanted: impl Fn(&Point) -> bool,
    conds_for: impl Fn(&Point) -> Vec<Option<ValueCond>>,
    pairs: &[PairSpec],
) -> (Vec<Point>, Vec<Missing>) {
    let functions: Vec<_> = m.functions.iter().map(|f| (f.name.clone(), f.body, f.span, f.params.clone())).collect();
    let mut w = Writer { m, wanted, conds_for, pairs, points: vec![], missing: vec![], steps: 0, values: 0, pairs_n: 0, function: String::new() };
    for (name, body, span, params) in functions {
        w.function = name;
        let mut entry = vec![];
        let mut scope = vec![];
        w.step(PointKind::Line, span, &mut entry);
        for (p, ty) in &params {
            if !ty.is_erased() {
                scope.push(p.clone());
                w.value(p, span, &scope, &mut entry);
            }
        }
        w.region(body, entry, &mut vec![span.line], &mut scope);
    }
    (w.points, w.missing)
}

struct Writer<'a, F, C> {
    m: &'a mut Module,
    wanted: F,
    conds_for: C,
    pairs: &'a [PairSpec],
    points: Vec<Point>,
    missing: Vec<(Point, ValueCond, Vec<String>)>,
    steps: u64,
    values: u64,
    pairs_n: u64,
    function: String,
}

fn strip_sigil(s: &str) -> &str {
    s.trim_start_matches('%')
}

impl<F: Fn(&Point) -> bool, C: Fn(&Point) -> Vec<Option<ValueCond>>> Writer<'_, F, C> {
    fn call(&mut self, kind: PointKind, name: &str, span: Span, args: impl FnOnce(u64) -> Vec<Expr>, out: &mut Vec<NodeId>) {
        let point = Point { kind, function: self.function.clone(), line: span.line, name: name.into() };
        if !(self.wanted)(&point) {
            return;
        }
        self.points.push(point);
        let next = match kind {
            PointKind::Value => &mut self.values,
            PointKind::Pair => &mut self.pairs_n,
            PointKind::Line | PointKind::Turn => &mut self.steps,
        };
        let args = args(*next);
        *next += 1;
        let kind = NodeKind::ForeignCall { abi: "C".into(), callee: COUNT.into(), region_args: vec![], args, lend: vec![] };
        out.push(self.m.alloc_node(Node { bindings: vec![], kind, span }));
    }

    fn step(&mut self, kind: PointKind, span: Span, out: &mut Vec<NodeId>) {
        self.call(kind, "", span, |id| vec![Expr::Lit(Literal::UInt(id), None)], out);
    }

    fn value(&mut self, name: &str, span: Span, scope: &[String], out: &mut Vec<NodeId>) {
        let point = Point { kind: PointKind::Value, function: self.function.clone(), line: span.line, name: name.into() };
        for cond in (self.conds_for)(&point) {
            let mut args = vec![Expr::Lit(Literal::UInt(self.values), None), Expr::Var(name.into())];
            let mut point = point.clone();
            if let Some(c) = cond {
                let Some(actual) = scope.iter().rev().find(|s| strip_sigil(s) == c.var) else {
                    self.missing.push((point, c, scope.to_vec()));
                    continue;
                };
                let imm = match c.imm {
                    Threshold::Int(n) => Literal::UInt(n as u64),
                    Threshold::Real(b) => Literal::Float(f64::from_bits(b)),
                };
                args.extend([Expr::Var(actual.clone()), Expr::Lit(Literal::UInt(c.op as u64), None), Expr::Lit(imm, None)]);
                point.name = format!("{name} si {c}");
            }
            self.points.push(point);
            self.values += 1;
            let kind = NodeKind::ForeignCall { abi: "C".into(), callee: COUNT.into(), region_args: vec![], args, lend: vec![] };
            out.push(self.m.alloc_node(Node { bindings: vec![], kind, span }));
        }
        // Si algún par `a/b` se completa con este nombre y el otro ya está en ámbito, regístralo.
        let mut matched = vec![];
        for p in self.pairs {
            if p.function != self.function {
                continue;
            }
            let norm = strip_sigil(name);
            let other = if strip_sigil(&p.a) == norm {
                scope.iter().rev().find(|s| strip_sigil(s) == strip_sigil(&p.b)).map(|ob| (name.to_string(), ob.clone(), format!("{}/{}", p.a, p.b)))
            } else if strip_sigil(&p.b) == norm {
                scope.iter().rev().find(|s| strip_sigil(s) == strip_sigil(&p.a)).map(|oa| (oa.clone(), name.to_string(), format!("{}/{}", p.a, p.b)))
            } else {
                None
            };
            if let Some(m) = other {
                matched.push(m);
            }
        }
        for (va, vb, label) in matched {
            self.call(PointKind::Pair, &label, span, |id| vec![Expr::Lit(Literal::UInt(id), None), Expr::Var(va), Expr::Var(vb)], out);
        }
    }

    /// `seen` son las líneas de los bloques que contienen a este: un bloque escrito en la misma
    /// línea que lo que lo contiene no cuenta otra vez.
    fn region(&mut self, r: RegionId, mut out: Vec<NodeId>, seen: &mut Vec<usize>, scope: &mut Vec<String>) {
        let outer = seen.len();
        let outer_scope = scope.len();
        for id in self.m.region(r).nodes.clone() {
            let Node { bindings, kind, span } = self.m.node(id).clone();
            if !seen.contains(&span.line) {
                seen.push(span.line);
                self.step(PointKind::Line, span, &mut out);
            }
            let turns = turns(&kind);
            for child in child_regions(&kind) {
                let mut first = vec![];
                let child_scope_start = scope.len();
                if let Some(names) = &turns {
                    self.step(PointKind::Turn, span, &mut first);
                    for n in names {
                        scope.push(n.clone());
                        self.value(n, span, scope, &mut first);
                    }
                }
                self.region(child, first, seen, scope);
                scope.truncate(child_scope_start);
            }
            out.push(id);
            // El valor de una constante ya está escrito en la línea.
            if !matches!(kind, NodeKind::Const { .. }) {
                for b in &bindings {
                    scope.push(b.clone());
                    self.value(b, span, scope, &mut out);
                }
            }
        }
        seen.truncate(outer);
        scope.truncate(outer_scope);
        self.m.region_mut(r).nodes = out;
    }
}

/// De un bucle, los nombres que toman un valor nuevo en cada vuelta.
fn turns(kind: &NodeKind) -> Option<Vec<String>> {
    Some(match kind {
        NodeKind::ThetaSeq { idx_var, acc_vars, elem_var, .. } => {
            [idx_var].into_iter().chain(acc_vars).chain([elem_var]).cloned().collect()
        }
        NodeKind::ThetaWhile { idx_var, acc_vars, .. } => [idx_var].into_iter().chain(acc_vars).cloned().collect(),
        NodeKind::ParMap { idx_var, elem_var, .. }
        | NodeKind::ParCompact { idx_var, elem_var, .. }
        | NodeKind::ParMapReduce { idx_var, elem_var, .. } => vec![idx_var.clone(), elem_var.clone()],
        NodeKind::ParFor { idx_var, .. } | NodeKind::ParBlocks { idx_var, .. } | NodeKind::Fold { idx_var, .. } => {
            vec![idx_var.clone()]
        }
        _ => return None,
    })
}
