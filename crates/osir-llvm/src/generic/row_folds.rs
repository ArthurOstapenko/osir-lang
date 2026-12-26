//! Reducciones estrictas por filas: `par_map`/`par_for` cuyo cuerpo recorre una fila con
//! `fold<+>` o `fold<*>` de flotantes `ieee754`.
//!
//! El orden de cada suma no se puede tocar, así que dentro de una fila hay una cadena que
//! espera a cada suma. Las filas sí son independientes: aquí se suman varias a la vez, una
//! por carril. Si los elementos de la misma columna no están juntos, se juntan transponiendo
//! bloques de la entrada. Las filas que sobran, y las que se saldrían de su slice, las hace
//! el bucle de siempre.
//!
//! En un bucle por filas y columnas (`tiles.rs`), los carriles son las columnas de una fila:
//! es el producto de matrices en orden estricto.
//!
//! Los bucles seguidos que reducen las mismas filas (la suma, la suma de cuadrados, el mínimo y el
//! máximo) se hacen en una pasada: leer y transponer cuesta más que reducir
//! ([`Em::gen_twin_folds`]).

use super::auto_chain::{region_pure, region_reads, uses_of, RowChain};
use super::*;

/// Con filas más cortas la preparación pesa más que la suma.
const MIN_WIDTH: u64 = 8;
/// Reducciones que se hacen en la misma pasada. Con dos grupos de filas, los acumuladores ocupan
/// la mitad de los 16 registros de AVX2.
const MAX_TWINS: usize = 4;

/// Índice `base + lane·carril + col·j`, con registros o literales. `None`: no depende.
#[derive(Clone, Default, PartialEq)]
struct Index {
    base: Vec<String>,
    lane: Option<String>,
    col: Option<String>,
}

/// Cómo llegan a los carriles los elementos de una lectura.
#[derive(Clone, Copy, PartialEq)]
enum Read {
    /// El mismo elemento en todas las vueltas.
    Fixed,
    /// Uno por carril, seguidos, que no cambia con la columna.
    PerLane,
    /// El mismo para todos los carriles.
    Column,
    /// Seguidos en cada columna.
    Across,
    /// Seguidos en cada fila: se transponen.
    Row,
}

/// Una lectura: la expresión `(slice, índice)`, el slice, la forma del índice y cómo llega.
type Source = ((String, String), Rc<SliceV>, Index, Read);

/// Un bucle y su reducción, con el slice en el que escribe.
type Job<'a> = (&'a LoopParts, &'a RowFold, &'a Rc<SliceV>);

/// Lecturas distintas de varias reducciones y, para cada una de las suyas, cuál es.
fn shared_reads<'a>(folds: &[&'a RowFold]) -> (Vec<&'a Source>, Vec<Vec<usize>>) {
    let mut all: Vec<&Source> = Vec::new();
    let at = folds.iter().map(|f| {
        f.reads.iter().map(|r| {
            let same = |o: &&Source| o.0.0 == r.0.0 && o.2 == r.2 && o.3 == r.3;
            all.iter().position(same).unwrap_or_else(|| {
                all.push(r);
                all.len() - 1
            })
        }).collect()
    }).collect();
    (all, at)
}

/// Qué cuenta los carriles cuando no es el índice del bucle: la columna de una fila.
pub(super) struct Lane<'a> {
    pub(super) cols: &'a [(NodeId, String)],
    /// Índice de la columna cero.
    pub(super) start: &'a str,
}

pub(super) struct RowFold {
    fold: NodeId,
    start: u64,
    end: String,
    init: String,
    op: ReduceOp,
    lt: &'static str,
    /// Licencias de la suma: sin ninguna, en orden y con dos redondeos.
    flags: &'static str,
    reads: Vec<Source>,
    /// Nodos de la reducción que solo calculan índices.
    indices: HashSet<String>,
    /// Nombres del cuerpo que cambian con el carril.
    inside: HashSet<String>,
}

impl Em<'_> {
    pub(super) fn row_fold_of(&mut self, b: &mut Body, lp: &LoopParts, out: &SliceV, lane: Option<&Lane>) -> LResult<Option<RowFold>> {
        // Un mínimo o un máximo solos van mejor por columnas dentro de cada fila.
        Ok(self.any_row_fold_of(b, lp, out, lane)?.filter(|f| matches!(f.op, ReduceOp::Add | ReduceOp::Mul)))
    }

    fn any_row_fold_of(&mut self, b: &mut Body, lp: &LoopParts, out: &SliceV, lane: Option<&Lane>) -> LResult<Option<RowFold>> {
        if !matches!(lp.kind, LoopKind::Map | LoopKind::For)
            || lp.init.is_some()
            || lp.in_slice.is_some()
            || !lp.extra_accs.is_empty()
            || lp.segment.is_some()
            || lp.spans.is_some()
            || b.spec.is_some()
            || (lane.is_none() && !b.fixed.is_empty())
            || self.whole
            || self.size_chain.is_some()
            || !self.writes_apart(b, lp, out)
            || out.atomic.is_some()
        {
            return Ok(None);
        }
        let module = self.module;
        let reg = module.region(lp.body);
        let one = || Some("1".to_string());
        let mut forms: HashMap<&str, Index> = HashMap::new();
        forms.insert(&lp.idx_var, Index { base: lane.iter().map(|l| l.start.to_string()).collect(), lane: one(), col: None });
        for (_, name) in lane.iter().flat_map(|l| l.cols) {
            forms.insert(name, Index { lane: one(), ..Index::default() });
        }
        let mut inside: HashSet<String> = HashSet::from([lp.idx_var.clone()]);
        let mut fold = None;
        for &id in &reg.nodes {
            if b.fixed.contains_key(&id) {
                continue;
            }
            let node = module.node(id);
            match &node.kind {
                NodeKind::Fold { .. } if fold.is_none() => fold = Some(id),
                NodeKind::Const { .. } | NodeKind::Cast { .. } | NodeKind::PrimOp { .. } => {
                    if let [dst] = node.bindings.as_slice()
                        && !forms.contains_key(dst.as_str())
                        && let Some(f) = self.index_form(b, &node.kind, &forms, &inside)
                    {
                        forms.insert(dst, f);
                    }
                }
                _ => return Ok(None),
            }
            inside.extend(node.bindings.iter().cloned());
        }
        let Some(fold) = fold else { return Ok(None) };
        let NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, .. } = &module.node(fold).kind else {
            return Ok(None);
        };
        let TypeExpr::Float { sem, width: FloatWidth::F32 | FloatWidth::F64 } = acc_ty else {
            return Ok(None);
        };
        if *sem != FloatSem::Ieee754 && !self.across {
            return Ok(None);
        }
        let (Expr::Lit(Literal::UInt(start), _), ReduceOp::Add | ReduceOp::Mul | ReduceOp::Min | ReduceOp::Max) = (start, op) else {
            return Ok(None);
        };
        let Some(end) = self.outer_u64(b, end, &inside) else { return Ok(None) };
        if end.parse::<u64>().is_ok_and(|n| n < start + MIN_WIDTH) {
            return Ok(None);
        }
        // El mínimo de una fila parte de su primer elemento y sigue en el segundo.
        let first = match init {
            Expr::Index(s, x) if matches!(op, ReduceOp::Min | ReduceOp::Max) && *start == 1 => match (&**s, &**x) {
                (Expr::Var(s), Expr::Var(x)) => forms.get(x.as_str()).map(|at| (s.clone(), at.clone())),
                _ => None,
            },
            _ => None,
        };
        let mut vars = Vec::new();
        collect_expr_vars(init, &mut vars);
        if first.is_none() && (vars.iter().any(|v| inside.contains(v)) || !matches!(init, Expr::Var(_) | Expr::Lit(..))) {
            return Ok(None);
        }
        // Lecturas y forma del cuerpo.
        let inner = module.region(*body);
        // Otro bucle ya generado puede haber dejado valores con los mismos nombres.
        inside.insert(idx_var.clone());
        inside.extend(inner.nodes.iter().flat_map(|&id| module.node(id).bindings.iter().cloned()));
        forms.insert(idx_var, Index { col: one(), ..Index::default() });
        let mut indices = HashSet::new();
        let mut pairs = Vec::new();
        for &id in &inner.nodes {
            let node = module.node(id);
            if let [dst] = node.bindings.as_slice()
                && let Some(f) = self.index_form(b, &node.kind, &forms, &inside)
            {
                forms.insert(dst, f);
                indices.insert(dst.clone());
            }
            for_each_expr_in_kind(&node.kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&inner.term) {
            index_pairs(e, &mut pairs);
        }
        let mut reads: Vec<Source> = Vec::new();
        for (s, x) in pairs {
            let Some(V::Slice(sv)) = b.vals.get(&s) else { return Ok(None) };
            if sv.atomic.is_some() || !matches!(sv.mem, Mem::Scalar(_)) || !same_float(&sv.elem, acc_ty) {
                return Ok(None);
            }
            let Some(at) = forms.get(x.as_str()).cloned().or_else(|| self.outer_u64(b, &Expr::Var(x.clone()), &inside).map(|r| Index { base: vec![r], ..Index::default() })) else {
                return Ok(None);
            };
            let read = match (at.lane.as_deref(), at.col.as_deref()) {
                (None, None) => Read::Fixed,
                (Some("1"), None) => Read::PerLane,
                (None, Some(_)) => Read::Column,
                (Some("1"), Some(_)) => Read::Across,
                (Some(_), Some("1")) => Read::Row,
                _ => return Ok(None),
            };
            if !reads.iter().any(|(k, ..)| *k == (s.clone(), x.clone())) {
                reads.push(((s, x), sv.clone(), at, read));
            }
        }
        if reads.iter().all(|(_, _, at, _)| at.lane.is_none()) {
            return Ok(None);
        }
        // El cuerpo se tiene que poder escribir por registros: se prueba en vacío.
        let lt = self.lty(acc_ty)?;
        let mut dry = Lanes { n: 2, lt, out: String::new(), env: HashMap::new(), next: 0, id: 0 };
        for (k, ..) in &reads {
            dry.env.insert(Key::Read(k.clone()), "%x".into());
        }
        let Some(value) = self.lanes_body(b, &mut dry, *body, &indices, &inside) else { return Ok(None) };
        let (start, init) = match first {
            // Es lo mismo que partir del infinito y empezar en el primero.
            Some((s, at)) => {
                let [((of, _), _, read, Read::Row)] = reads.as_slice() else { return Ok(None) };
                if value != "%x" || *of != s || read.col.as_deref() != Some("1") || at.col.is_some() || (&read.base, &read.lane) != (&at.base, &at.lane) {
                    return Ok(None);
                }
                (0, if *op == ReduceOp::Min { "0x7FF0000000000000" } else { "0xFFF0000000000000" }.to_string())
            }
            None => (*start, self.eval_scalar(b, init, Some(acc_ty))?.0),
        };
        Ok(Some(RowFold { fold, start, end, init, op: *op, lt, flags: fp_flags(*sem), reads, indices, inside }))
    }

    /// Un nodo que suma índices o multiplica uno por un paso fijo.
    fn index_form(&self, b: &Body, kind: &NodeKind, forms: &HashMap<&str, Index>, inside: &HashSet<String>) -> Option<Index> {
        let NodeKind::PrimOp { name, args, sem: sem @ (None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap))) } = kind else { return None };
        let [x, y] = args.as_slice() else { return None };
        let fixed = |e: &Expr| self.outer_u64(b, e, inside);
        let form = |e: &Expr| match e {
            Expr::Var(v) if forms.contains_key(v.as_str()) => forms.get(v.as_str()).cloned(),
            _ => fixed(e).map(|r| Index { base: vec![r], ..Index::default() }),
        };
        match name.as_str() {
            "u64.add" => {
                let (x, y) = (form(x)?, form(y)?);
                // Las sumas de varias bases dan la vuelta sin atrapar.
                let bases = !x.base.is_empty() && !y.base.is_empty();
                if (x.lane.is_some() && y.lane.is_some()) || (x.col.is_some() && y.col.is_some()) || (bases && !matches!(sem, Some(OpSem::Int(IntSem::Wrap)))) {
                    return None;
                }
                Some(Index { base: [x.base, y.base].concat(), lane: x.lane.or(y.lane), col: x.col.or(y.col) })
            }
            "u64.mul" => {
                let (x, by) = match (fixed(x), fixed(y)) {
                    (None, Some(by)) => (form(x)?, by),
                    (Some(by), None) => (form(y)?, by),
                    _ => return None,
                };
                match (x.base.is_empty(), x.lane.as_deref(), x.col.as_deref()) {
                    (true, Some("1"), None) => Some(Index { lane: Some(by), ..Index::default() }),
                    (true, None, Some("1")) => Some(Index { col: Some(by), ..Index::default() }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Un `u64` literal o de fuera del bucle.
    fn outer_u64(&self, b: &Body, e: &Expr, inside: &HashSet<String>) -> Option<String> {
        match e {
            Expr::Lit(Literal::UInt(n), _) => Some(n.to_string()),
            Expr::Var(v) if !inside.contains(v) => match b.vals.get(v) {
                Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
                _ => None,
            },
            _ => None,
        }
    }

    /// Escribe el cuerpo de la reducción por registros y devuelve lo que aporta.
    fn lanes_body(&self, b: &Body, l: &mut Lanes, body: RegionId, indices: &HashSet<String>, inside: &HashSet<String>) -> Option<String> {
        let reg = self.module.region(body);
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let [dst] = node.bindings.as_slice() else { return None };
            if indices.contains(dst) {
                continue;
            }
            let v = match &node.kind {
                NodeKind::Const { lit, ty } => l.splat(&fmt_llvm_lit(lit, ty)?, ty)?,
                NodeKind::Cast { target_ty, value } if self.lty(target_ty).ok()? == l.lt => self.lanes_arg(b, l, value, inside)?,
                NodeKind::PrimOp { name, args, sem } => {
                    let args = args.iter().map(|a| self.lanes_arg(b, l, a, inside)).collect::<Option<Vec<_>>>()?;
                    let flags = match sem {
                        Some(OpSem::Float(sem)) => fp_flags(*sem),
                        None => "",
                        _ => return None,
                    };
                    let vt = l.ty();
                    let (prefix, op) = name.split_once('.')?;
                    if prefix != float_suffix(l.lt) {
                        return None;
                    }
                    match (op, args.as_slice()) {
                        ("add" | "sub" | "mul" | "div", [x, y]) => l.push(format!("f{op} {flags}{vt} {x}, {y}")),
                        ("abs", [x]) => l.push(format!("call {vt} @llvm.fabs.v{}{prefix}({vt} {x})", l.n)),
                        ("sqrt", [x]) => l.push(format!("call {vt} @llvm.sqrt.v{}{prefix}({vt} {x})", l.n)),
                        ("fma", [x, y, z]) => l.push(format!("call {vt} @llvm.fma.v{}{prefix}({vt} {x}, {vt} {y}, {vt} {z})", l.n)),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            l.env.insert(Key::Var(dst.clone()), v);
        }
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, e)] = items.as_slice() else { return None };
        self.lanes_arg(b, l, e, inside)
    }

    fn lanes_arg(&self, b: &Body, l: &mut Lanes, e: &Expr, inside: &HashSet<String>) -> Option<String> {
        match e {
            Expr::Lit(lit, ty) => {
                let ty = ty.clone().unwrap_or(if l.lt == "float" { TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 } } else { TypeExpr::Float { width: FloatWidth::F64, sem: FloatSem::Ieee754 } });
                l.splat(&fmt_llvm_lit(lit, &ty)?, &ty)
            }
            Expr::Var(v) => l.env.get(&Key::Var(v.clone())).cloned().or_else(|| match b.vals.get(v) {
                Some(V::S(r, ty @ TypeExpr::Float { .. })) if !inside.contains(v) => l.splat(r, ty),
                _ => None,
            }),
            Expr::Index(s, x) => match (&**s, &**x) {
                (Expr::Var(s), Expr::Var(x)) => l.env.get(&Key::Read((s.clone(), x.clone()))).cloned(),
                _ => None,
            },
            _ => None,
        }
    }

    /// Cuántos carriles de `[0, hi)` leen dentro de su slice en todas las columnas.
    fn lanes_that_fit(&mut self, b: &mut Body, (len, at): (&str, &Index), last: &str, hi: &str) -> String {
        let mut ok = Vec::new();
        let mut far = match at.col.as_deref() {
            None => "0".to_string(),
            Some("1") => last.to_string(),
            Some(by) => {
                self.decl("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)".into());
                let [m, v, o] = ["fm", "fv", "fo"].map(|n| self.tmp(n));
                emit(b, format!("{m} = call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {last}, i64 {by})"));
                emit(b, format!("{v} = extractvalue {{ i64, i1 }} {m}, 0"));
                emit(b, format!("{o} = extractvalue {{ i64, i1 }} {m}, 1"));
                ok.push(o);
                v
            }
        };
        if let Some(base) = self.index_base(b, at) {
            let [v, o] = ["fv", "fo"].map(|n| self.tmp(n));
            emit(b, format!("{v} = add i64 {far}, {base}"));
            emit(b, format!("{o} = icmp ult i64 {v}, {base}"));
            ok.push(o);
            far = v;
        }
        let mut bad = self.tmp("fbad");
        emit(b, format!("{bad} = icmp uge i64 {far}, {len}"));
        for o in ok {
            let r = self.tmp("fbad");
            emit(b, format!("{r} = or i1 {bad}, {o}"));
            bad = r;
        }
        let lanes = match at.lane.as_deref() {
            None => hi.to_string(),
            Some("1") => {
                let r = self.tmp("froom");
                emit(b, format!("{r} = sub i64 {len}, {far}"));
                r
            }
            Some(by) => {
                let [n, room, z, d, q, m, r] = ["fn", "froom", "fz", "fd", "fq", "fm", "ffit"].map(|n| self.tmp(n));
                emit(b, format!("{n} = sub i64 {len}, {far}"));
                emit(b, format!("{room} = sub i64 {n}, 1"));
                emit(b, format!("{z} = icmp eq i64 {by}, 0"));
                emit(b, format!("{d} = select i1 {z}, i64 1, i64 {by}"));
                emit(b, format!("{q} = udiv i64 {room}, {d}"));
                emit(b, format!("{m} = add i64 {q}, 1"));
                emit(b, format!("{r} = select i1 {z}, i64 {hi}, i64 {m}"));
                r
            }
        };
        let r = self.tmp("ffit");
        emit(b, format!("{r} = select i1 {bad}, i64 0, i64 {lanes}"));
        r
    }

    /// Suma de las partes del índice que no cambian.
    fn index_base(&mut self, b: &mut Body, at: &Index) -> Option<String> {
        let mut parts = at.base.iter();
        let mut sum = parts.next()?.clone();
        for p in parts {
            let r = self.tmp("fbase");
            emit(b, format!("{r} = add i64 {sum}, {p}"));
            sum = r;
        }
        Some(sum)
    }

    /// Hace los carriles de `[lo, hi)` que llenan registros y devuelve por dónde sigue el
    /// bucle de siempre.
    pub(super) fn gen_row_folds(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), f: &RowFold, out: &Rc<SliceV>, lane: Option<&Lane>) -> LResult<String> {
        let limit = self.row_folds_limit(b, &[f], hi);
        self.gen_row_groups(b, &[(lp, f, out)], (lo, &limit), lane)
    }

    /// Primer carril de `[0, hi)` que no cabe en alguna lectura: de él se ocupa el bucle de
    /// siempre, que atrapa.
    fn row_folds_limit(&mut self, b: &mut Body, folds: &[&RowFold], hi: &str) -> String {
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        let f = folds[0];
        let [some, last, all] = ["fsome", "flast", "flim"].map(|n| self.tmp(n));
        emit(b, format!("{some} = icmp ugt i64 {}, {}", f.end, f.start));
        emit(b, format!("{last} = sub i64 {}, 1", f.end));
        emit(b, format!("{all} = select i1 {some}, i64 {hi}, i64 0"));
        let mut limit = all;
        for (_, slice, at, _) in shared_reads(folds).0 {
            let fits = self.lanes_that_fit(b, (&slice.len, at), &last, hi);
            let m = self.tmp("flim");
            emit(b, format!("{m} = call i64 @llvm.umin.i64(i64 {limit}, i64 {fits})"));
            limit = m;
        }
        limit
    }

    /// Los carriles de `[lo, limit)` en grupos de registros, con todas las reducciones a la vez.
    fn gen_row_groups(&mut self, b: &mut Body, jobs: &[Job], (lo, limit): (&str, &str), lane: Option<&Lane>) -> LResult<String> {
        let folds: Vec<&RowFold> = jobs.iter().map(|j| j.1).collect();
        let f = folds[0];
        let bits = bit_width(f.lt);
        let q = (128 / bits) as usize; // columnas por bloque
        let n = (prefix::lane_bits() / bits) as usize; // carriles por registro
        // Varios registros a la vez para no esperar a cada suma; luego de uno en uno. Al
        // transponer hacen falta más registros y más punteros.
        let turned = f.reads.iter().any(|(.., r)| *r == Read::Row);
        let groups: &[usize] = match (n == q, turned) {
            (true, true) => &[4, 2, 1],
            (true, false) if jobs.len() > 1 => &[4, 2, 1],
            // Con 16 columnas, dos registros esperarían a cada suma casi todo el tiempo. Con
            // sumas cortas no se nota.
            (true, false) if self.across || lane.is_some() && f.end.parse::<u64>().map_or(true, |n| n >= 64) => &[8, 4, 2, 1],
            (true, false) => &[8, 2, 1],
            (false, true) => &[2, 1],
            (false, false) => &[4, 1],
        };
        let module = self.module;
        let mut from = lo.to_string();
        for &g in groups {
            let k = self.id();
            let rows = g * n;
            let [left, blocks, count, end, none, e, next, fin] = ["left", "blocks", "count", "end", "none", "e", "next", "fin"].map(|s| format!("%rf{k}.{s}"));
            emit(b, format!("{left} = call i64 @llvm.usub.sat.i64(i64 {limit}, i64 {from})"));
            emit(b, format!("{blocks} = udiv i64 {left}, {rows}"));
            emit(b, format!("{count} = mul nuw i64 {blocks}, {rows}"));
            emit(b, format!("{end} = add i64 {from}, {count}"));
            emit(b, format!("{none} = icmp eq i64 {blocks}, 0"));
            emit(b, format!("br i1 {none}, label %rf{k}.done, label %rf{k}.ph"));
            block(b, &format!("rf{k}.ph"));
            emit(b, format!("br label %rf{k}.rows"));
            block(b, &format!("rf{k}.rows"));
            emit(b, format!("{e} = phi i64 [ {from}, %rf{k}.ph ], [ {next}, %rf{k}.latch ]"));
            let sums = self.row_fold_block(b, &folds, k, &e, g, (n, q));
            // Índice de salida del carril `r`.
            let index = |s: &mut Self, b: &mut Body, r: usize| {
                let c = s.tmp("rfc");
                emit(b, format!("{c} = add nuw i64 {e}, {r}"));
                match lane {
                    None => (c.clone(), c),
                    Some(l) => {
                        let i = s.tmp("rfe");
                        emit(b, format!("{i} = add nuw i64 {}, {c}", l.start));
                        (c, i)
                    }
                }
            };
            for ((lp, f, out), (h, sum)) in jobs.iter().zip(&sums).flat_map(|(j, s)| s.iter().enumerate().map(move |s| (j, s))) {
                let node = module.node(f.fold);
                let NodeKind::Fold { acc_ty, .. } = &node.kind else { unreachable!("reducción") };
                // Si la suma se escribe tal cual, se guarda el registro entero.
                let direct = matches!(&module.region(lp.body).term, Terminator::Yield(v) if matches!(v.as_slice(), [(_, Expr::Var(v))] if *v == node.bindings[0]));
                let to = match &out.mem {
                    Mem::Scalar(p) if direct && self.nt != Some(true) && same_float(&out.elem, acc_ty) => Some(p.clone()),
                    _ => None,
                };
                if let Some(to) = &to {
                    let (_, i) = index(self, b, h * n);
                    let p = self.tmp("rfp");
                    emit(b, format!("{p} = getelementptr inbounds {}, ptr {to}, i64 {i}", f.lt));
                    emit(b, format!("store <{n} x {}> {sum}, ptr {p}, align {}", f.lt, mem_bytes(f.lt)));
                    continue;
                }
                // Lo que va detrás de la reducción, carril a carril.
                for r in 0..n {
                    let (c, i) = index(self, b, h * n + r);
                    let x = self.tmp("rfs");
                    emit(b, format!("{x} = extractelement <{n} x {}> {sum}, i32 {r}", f.lt));
                    b.vals.insert(lp.idx_var.clone(), V::S(i.clone(), TypeExpr::u64_wrap()));
                    for (id, name) in lane.iter().flat_map(|l| l.cols) {
                        let v = V::S(c.clone(), TypeExpr::u64_wrap());
                        b.vals.insert(name.clone(), v.clone());
                        b.fixed.insert(*id, v);
                    }
                    b.fixed.insert(f.fold, V::S(x, acc_ty.clone()));
                    b.depth += 1;
                    let vals = self.gen_region(b, lp.body);
                    b.depth -= 1;
                    b.fixed.remove(&f.fold);
                    for (id, _) in lane.iter().flat_map(|l| l.cols) {
                        b.fixed.remove(id);
                    }
                    let vals = vals?;
                    let [V::S(w, ty)] = vals.as_slice() else {
                        return Err(self.err("loop body must yield a scalar to write"));
                    };
                    self.store_at(b, out, &i, w, ty, self.nt == Some(true))?;
                }
            }
            emit(b, format!("br label %rf{k}.latch"));
            block(b, &format!("rf{k}.latch"));
            emit(b, format!("{next} = add nuw i64 {e}, {rows}"));
            emit(b, format!("{fin} = icmp eq i64 {next}, {end}"));
            emit(b, format!("br i1 {fin}, label %rf{k}.done, label %rf{k}.rows"));
            block(b, &format!("rf{k}.done"));
            from = end;
        }
        self.chosen.push(Strategy::RowFolds);
        Ok(from)
    }

    /// Reduce `g` grupos de `n` carriles desde `e` y devuelve, por reducción, un registro por grupo.
    fn row_fold_block(&mut self, b: &mut Body, folds: &[&RowFold], k: u32, e: &str, g: usize, (n, q): (usize, usize)) -> Vec<Vec<String>> {
        let f = folds[0];
        let (reads, uses) = shared_reads(folds);
        let (lt, vt) = (f.lt, format!("<{n} x {}>", f.lt));
        let part = format!("<{q} x {lt}>");
        let t = |s: String| format!("%rf{k}.{s}");
        let splat = |b: &mut Body, r: String, from: &str| {
            emit(b, format!("{r}.i = insertelement {vt} poison, {lt} {from}, i32 0"));
            emit(b, format!("{r} = shufflevector {vt} {r}.i, {vt} poison, <{n} x i32> zeroinitializer"));
            r
        };
        // Principio de cada lectura y valores que no cambian con la columna.
        for (a, (_, slice, at, read)) in reads.iter().enumerate() {
            let Mem::Scalar(mem) = &slice.mem else { unreachable!("slice de escalares") };
            let base = self.index_base(b, at).unwrap_or("0".into());
            let p = t(format!("p{a}"));
            emit(b, format!("{p} = getelementptr inbounds {lt}, ptr {mem}, i64 {base}"));
            match read {
                Read::Column => {}
                Read::Fixed => {
                    emit(b, format!("{p}.x = load {lt}, ptr {p}"));
                    splat(b, t(format!("u{a}")), &format!("{p}.x"));
                }
                Read::PerLane | Read::Across => {
                    if let Some(by) = &at.col && prefetched(by, q, lt) {
                        emit(b, format!("{p}.by = call i64 asm \"\", \"=r,0\"(i64 {by})"));
                    }
                    for h in 0..g {
                        emit(b, format!("{p}_{h}.i = add nuw i64 {e}, {}", h * n));
                        emit(b, format!("{p}_{h} = getelementptr inbounds {lt}, ptr {p}, i64 {p}_{h}.i"));
                        if *read == Read::PerLane {
                            emit(b, format!("{} = load {vt}, ptr {p}_{h}, align {}", t(format!("u{a}_{h}")), mem_bytes(lt)));
                        }
                    }
                }
                Read::Row => {
                    let stride = at.lane.as_deref().expect("paso entre filas");
                    for r in 0..g * n {
                        emit(b, format!("{p}_{r}.i = add nuw i64 {e}, {r}"));
                        emit(b, format!("{p}_{r}.o = mul i64 {p}_{r}.i, {stride}"));
                        emit(b, format!("{p}_{r} = getelementptr inbounds {lt}, ptr {p}, i64 {p}_{r}.o"));
                    }
                }
            }
        }
        let mut acc: Vec<String> = Vec::new();
        for (w, f) in folds.iter().enumerate() {
            let init = splat(b, t(if w == 0 { "init".into() } else { format!("init{w}") }), &f.init);
            acc.extend(vec![init; g]);
        }
        emit(b, format!("{} = call i64 @llvm.usub.sat.i64(i64 {}, i64 {})", t("cols".into()), f.end, f.start));
        let mut from = f.start.to_string();
        // Bloques de `q` columnas y, si sobran, de una en una.
        for step in [q, 1] {
            let p = |s: String| format!("%rf{k}.c{step}.{s}");
            let lab = |s: &str| format!("rf{k}.c{step}.{s}");
            let pre = b.cur.clone();
            if step == q {
                emit(b, format!("{} = udiv i64 {}, {q}", p("n".into()), t("cols".into())));
                emit(b, format!("{} = mul nuw i64 {}, {q}", p("whole".into()), p("n".into())));
                emit(b, format!("{} = add nuw i64 {from}, {}", p("end".into()), p("whole".into())));
                emit(b, format!("{} = icmp eq i64 {}, 0", p("none".into()), p("n".into())));
            } else {
                emit(b, format!("{} = call i64 @llvm.umax.i64(i64 {from}, i64 {})", p("end".into()), f.end));
                self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
                emit(b, format!("{} = icmp eq i64 {from}, {}", p("none".into()), p("end".into())));
            }
            emit(b, format!("br i1 {}, label %{}, label %{}", p("none".into()), lab("done"), lab("loop")));
            block(b, &lab("loop"));
            emit(b, format!("{} = phi i64 [ {from}, %{pre} ], [ {}, %{} ]", p("j".into()), p("jn".into()), lab("loop")));
            for (h, a) in acc.iter().enumerate() {
                emit(b, format!("{} = phi {vt} [ {a}, %{pre} ], [ {}, %{} ]", p(format!("a{h}")), p(format!("z{h}")), lab("loop")));
            }
            // cols[lectura][grupo][columna]
            let mut cols: Vec<Vec<Vec<String>>> = Vec::new();
            for (a, (_, _, at, read)) in reads.iter().enumerate() {
                let start = t(format!("p{a}"));
                let mut per = Vec::new();
                // Desplazamiento de cada columna.
                let offsets: Vec<String> = match (read, at.col.as_deref()) {
                    (Read::Column | Read::Across, Some(by)) => (0..step)
                        .map(|c| {
                            let r = p(format!("o{a}_{c}"));
                            let by = if *read == Read::Across && prefetched(by, q, lt) { format!("{start}.by") } else { by.to_string() };
                            emit(b, format!("{r}.j = add nuw i64 {}, {c}", p("j".into())));
                            emit(b, format!("{r} = mul i64 {r}.j, {by}"));
                            r
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                match read {
                    Read::Fixed => per.extend(vec![vec![t(format!("u{a}")); step]; g]),
                    Read::PerLane => per.extend((0..g).map(|h| vec![t(format!("u{a}_{h}")); step])),
                    // NEON multiplica por un carril de otro registro.
                    Read::Column if step == q && n == q && at.col.as_deref() == Some("1") => {
                        emit(b, format!("{} = getelementptr inbounds {lt}, ptr {start}, i64 {}", p(format!("q{a}")), p("j".into())));
                        emit(b, format!("{} = load {part}, ptr {}, align {}", p(format!("w{a}")), p(format!("q{a}")), mem_bytes(lt)));
                        let one: Vec<String> = (0..step)
                            .map(|c| {
                                let r = p(format!("s{a}_{c}"));
                                emit(b, format!("{r} = shufflevector {part} {}, {part} poison, <{n} x i32> <{}>", p(format!("w{a}")), vec![format!("i32 {c}"); n].join(", ")));
                                r
                            })
                            .collect();
                        per.extend(vec![one; g]);
                    }
                    Read::Column => {
                        let one: Vec<String> = offsets
                            .iter()
                            .enumerate()
                            .map(|(c, o)| {
                                emit(b, format!("{o}.p = getelementptr inbounds {lt}, ptr {start}, i64 {o}"));
                                emit(b, format!("{o}.x = load {lt}, ptr {o}.p"));
                                splat(b, p(format!("s{a}_{c}")), &format!("{o}.x"))
                            })
                            .collect();
                        per.extend(vec![one; g]);
                    }
                    Read::Across => {
                        for h in 0..g {
                            per.push(
                                offsets
                                    .iter()
                                    .map(|o| {
                                        emit(b, format!("{o}.p{h} = getelementptr inbounds {lt}, ptr {start}_{h}, i64 {o}"));
                                        emit(b, format!("{o}.x{h} = load {vt}, ptr {o}.p{h}, align {}", mem_bytes(lt)));
                                        format!("{o}.x{h}")
                                    })
                                    .collect(),
                            );
                        }
                    }
                    Read::Row => {
                        for h in 0..g {
                            let row = |r: usize| h * n + r;
                            for r in 0..n {
                                emit(b, format!("{} = getelementptr inbounds {lt}, ptr {start}_{}, i64 {}", p(format!("q{a}_{}", row(r))), row(r), p("j".into())));
                            }
                            if step == 1 {
                                let mut v = "poison".to_string();
                                for r in 0..n {
                                    let (x, y) = (p(format!("x{a}_{}", row(r))), p(format!("y{a}_{}", row(r))));
                                    emit(b, format!("{x} = load {lt}, ptr {}", p(format!("q{a}_{}", row(r)))));
                                    emit(b, format!("{y} = insertelement {vt} {v}, {lt} {x}, i32 {r}"));
                                    v = y;
                                }
                                per.push(vec![v]);
                                continue;
                            }
                            for r in 0..n {
                                emit(b, format!("{} = load {part}, ptr {}, align {}", p(format!("x{a}_{}", row(r))), p(format!("q{a}_{}", row(r))), mem_bytes(lt)));
                            }
                            // Fila `i` de cada mitad en el mismo registro.
                            let wide: Vec<String> = (0..q)
                                .map(|i| {
                                    let lowest = p(format!("x{a}_{}", row(i)));
                                    if n == q {
                                        return lowest;
                                    }
                                    let r = p(format!("y{a}_{}", row(i)));
                                    let mask: Vec<String> = (0..n).map(|j| format!("i32 {j}")).collect();
                                    emit(b, format!("{r} = shufflevector {part} {lowest}, {part} {}, <{n} x i32> <{}>", p(format!("x{a}_{}", row(i + q))), mask.join(", ")));
                                    r
                                })
                                .collect();
                            per.push(transpose(b, &p(format!("t{a}_{h}")), &vt, n, q, wide));
                        }
                    }
                }
                cols.push(per);
            }
            let mut last: Vec<String> = (0..acc.len()).map(|h| p(format!("a{h}"))).collect();
            #[allow(clippy::needless_range_loop)]
            for c in 0..step {
                for (h, w) in (0..last.len()).map(|x| (x, x / g)) {
                    let f = folds[w];
                    let NodeKind::Fold { body, .. } = &self.module.node(f.fold).kind else { unreachable!("reducción") };
                    let mut l = Lanes { n, lt, out: String::new(), env: HashMap::new(), next: 0, id: self.id() };
                    for ((key, ..), &a) in f.reads.iter().zip(&uses[w]) {
                        l.env.insert(Key::Read(key.clone()), cols[a][h % g][c].clone());
                    }
                    let v = self.lanes_body(b, &mut l, *body, &f.indices, &f.inside).expect("comprobado al reconocerla");
                    b.out.push_str(&l.out);
                    let r = if c + 1 == step { p(format!("z{h}")) } else { p(format!("m{h}_{c}")) };
                    match f.op {
                        ReduceOp::Add => emit(b, format!("{r} = fadd {}{vt} {}, {v}", f.flags, last[h])),
                        ReduceOp::Mul => emit(b, format!("{r} = fmul {}{vt} {}, {v}", f.flags, last[h])),
                        op => self.lanes_extreme(b, op == ReduceOp::Min, (n, lt), &last[h], &v, &r),
                    }
                    last[h] = r;
                }
            }
            emit(b, format!("{} = add nuw i64 {}, {step}", p("jn".into()), p("j".into())));
            emit(b, format!("{} = icmp eq i64 {}, {}", p("fin".into()), p("jn".into()), p("end".into())));
            emit(b, format!("br i1 {}, label %{}, label %{}{}", p("fin".into()), lab("done"), lab("loop"), align_loop(&mut self.decls)));
            block(b, &lab("done"));
            for (h, a) in acc.iter_mut().enumerate() {
                let r = p(format!("r{h}"));
                emit(b, format!("{r} = phi {vt} [ {a}, %{pre} ], [ {}, %{} ]", last[h], lab("loop")));
                *a = r;
            }
            from = p("end".into());
        }
        for name in ["fabs", "sqrt"] {
            self.decl(format!("declare {vt} @llvm.{name}.v{n}{}({vt})", float_suffix(lt)));
        }
        self.decl(format!("declare {vt} @llvm.fma.v{n}{}({vt}, {vt}, {vt})", float_suffix(lt)));
        acc.chunks(g).map(<[_]>::to_vec).collect()
    }

    /// `minimum` o `maximum` de dos registros ([`Em::extreme`] con un elemento).
    fn lanes_extreme(&mut self, b: &mut Body, min: bool, (n, lt): (usize, &str), x: &str, y: &str, r: &str) {
        let vt = format!("<{n} x {lt}>");
        if !crate::arch::is_x86_64() {
            let name = format!("@llvm.{}.v{n}{}", if min { "minimum" } else { "maximum" }, float_suffix(lt));
            self.decl(format!("declare {vt} {name}({vt}, {vt})"));
            emit(b, format!("{r} = call {vt} {name}({vt} {x}, {vt} {y})"));
            return;
        }
        // `vminps(x, y)` da el segundo si hay un NaN o dos ceros: en los dos órdenes.
        let (it, pred) = (format!("<{n} x i{}>", bit_width(lt)), if min { "olt" } else { "ogt" });
        for (o, p, q) in [("p", x, y), ("q", y, x)] {
            emit(b, format!("{r}.{o}c = fcmp {pred} {vt} {p}, {q}"));
            emit(b, format!("{r}.{o} = select <{n} x i1> {r}.{o}c, {vt} {p}, {vt} {q}"));
            emit(b, format!("{r}.{o}i = bitcast {vt} {r}.{o} to {it}"));
        }
        emit(b, format!("{r}.oi = or {it} {r}.pi, {r}.qi"));
        if min {
            emit(b, format!("{r} = bitcast {it} {r}.oi to {vt}"));
            return;
        }
        // Los bits en que difieren, restados: `-0 - -0` es `+0`, y un NaN lo sigue siendo.
        emit(b, format!("{r}.o = bitcast {it} {r}.oi to {vt}"));
        emit(b, format!("{r}.xi = xor {it} {r}.pi, {r}.qi"));
        emit(b, format!("{r}.x = bitcast {it} {r}.xi to {vt}"));
        emit(b, format!("{r} = fsub {vt} {r}.o, {r}.x"));
    }

    /// Los bucles seguidos de [`find_twin_folds`]: si las filas caben enteras en lo que leen, se
    /// reducen a la vez. Si no, uno detrás de otro, y atrapa el que toque con lo de antes ya
    /// escrito.
    pub(super) fn gen_twin_folds(&mut self, b: &mut Body, rc: &RowChain) -> LResult<()> {
        let mut lps: Vec<&LoopParts> = rc.rows.iter().chain([&rc.final_seg]).collect();
        let one_by_one = |s: &mut Self, b: &mut Body, loops: &[NodeId]| {
            for &id in loops {
                let node = s.module.node(id).clone();
                s.cur_node = Some(id);
                s.gen_node(b, &node)?;
            }
            Ok(())
        };
        let mut outs = Vec::new();
        // Los primeros que se puedan juntar. Con varios hilos o un plan del autor, cada bucle se
        // reparte por su cuenta.
        let mut folds: Vec<RowFold> = Vec::new();
        if self.plan.cpu_threads <= 1 && self.plan.cpu_schedule.is_none() {
            for lp in &lps {
                let out = self.slice_of(b, &lp.out_slice)?;
                let Some(f) = self.any_row_fold_of(b, lp, &out, None)? else { break };
                if let Some(first) = folds.first() {
                    let some: Vec<&RowFold> = folds.iter().collect();
                    let all: Vec<&RowFold> = folds.iter().chain([&f]).collect();
                    let shares = shared_reads(&all).0.len() < shared_reads(&some).0.len() + f.reads.len();
                    if !shares || (f.start, &f.end, f.lt) != (first.start, &first.end, first.lt) {
                        break;
                    }
                }
                folds.push(f);
                outs.push(out);
            }
        }
        if folds.len() < 2 {
            self.forget_twins(rc);
            return one_by_one(self, b, &rc.loops);
        }
        lps.truncate(folds.len());
        let (joined, rest) = rc.loops.split_at(folds.len());
        let all: Vec<&RowFold> = folds.iter().collect();
        let len = outs[0].len.clone();
        let limit = self.row_folds_limit(b, &all, &len);
        let mut ok = self.tmp("twf");
        emit(b, format!("{ok} = icmp uge i64 {limit}, {len}"));
        for out in &outs[1..] {
            let [same, both] = ["twl", "two"].map(|n| self.tmp(n));
            emit(b, format!("{same} = icmp eq i64 {len}, {}", out.len));
            emit(b, format!("{both} = and i1 {ok}, {same}"));
            ok = both;
        }
        // Una fila vacía no tiene mínimo: el bucle da su primer elemento, o atrapa.
        if folds.iter().any(|f| matches!(f.op, ReduceOp::Min | ReduceOp::Max)) && folds[0].end.parse::<u64>().is_err() {
            let [some, both] = ["twn", "two"].map(|n| self.tmp(n));
            emit(b, format!("{some} = icmp ne i64 {}, 0", folds[0].end));
            emit(b, format!("{both} = and i1 {ok}, {some}"));
            ok = both;
        }
        let [l_both, l_each, l_join] = ["twins", "twin_each", "twin_end"].map(|n| self.lbl(n));
        emit(b, format!("br i1 {ok}, label %{l_both}, label %{l_each}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        block(b, &l_both);
        let jobs: Vec<Job> = lps.iter().zip(&folds).zip(&outs).map(|((lp, f), out)| (*lp, f, out)).collect();
        let from = self.gen_row_groups(b, &jobs, ("0", &limit), None)?;
        // Las filas que sobran no llenan un registro.
        let whole = std::mem::replace(&mut self.whole, true);
        let nt = self.nt.replace(false);
        for lp in lps {
            (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
            self.gen_slice_loop(b, lp, Some(&from), Some(&len), None)?;
        }
        (self.whole, self.nt) = (whole, nt);
        emit(b, format!("br label %{l_join}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        block(b, &l_each);
        one_by_one(self, b, joined)?;
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        one_by_one(self, b, rest)
    }

    /// Los bucles no se juntan: que el plan no lo diga.
    fn forget_twins(&mut self, rc: &RowChain) {
        let span = self.module.node(rc.loops[0]).span;
        self.strategies.retain(|s| *s != (span, Strategy::RowChain));
    }
}

/// Hasta [`MAX_TWINS`] `par_for` seguidos desde `nodes[start]` que reducen las filas de los mismos
/// slices, y ninguno escribe nada que lea otro. El primero suma o multiplica en orden: sin
/// ninguno así, transponer no compensa.
pub(super) fn find_twin_folds(
    m: &Module, rid: RegionId, start: usize, occupied: &HashSet<NodeId>,
    apart: impl Fn(&str, &str) -> bool,
) -> Option<RowChain> {
    let nodes = &m.region(rid).nodes;
    let part = |id: NodeId, extremes: bool| {
        let kind = &m.node(id).kind;
        let NodeKind::ParFor { .. } = kind else { return None };
        let lp = loop_parts(kind)?;
        let strict = |&n: &NodeId| match &m.node(n).kind {
            NodeKind::Fold { op, acc_ty: TypeExpr::Float { sem: FloatSem::Ieee754, .. }, .. } => matches!(op, ReduceOp::Add | ReduceOp::Mul) || extremes && matches!(op, ReduceOp::Min | ReduceOp::Max),
            _ => false,
        };
        let folds = m.region(lp.body).nodes.iter().filter(|n| strict(n)).count();
        (lp.kind == LoopKind::For && lp.in_slice.is_none() && folds == 1 && !occupied.contains(&id) && region_pure(m, lp.body)).then_some(lp)
    };
    let reads = |lp: &LoopParts| {
        let mut r = Vec::new();
        region_reads(m, lp.body, &mut r);
        r.into_iter().map(|(s, ..)| s).collect::<BTreeSet<_>>()
    };
    let mut loops: Vec<(LoopParts, BTreeSet<String>, String)> = Vec::new();
    for (k, &id) in nodes[start..].iter().take(MAX_TWINS).enumerate() {
        let Some(lp) = part(id, k > 0) else { break };
        let Expr::Var(to) = &lp.out_slice else { break };
        let (from, to) = (reads(&lp), to.clone());
        // No usa el resultado de los anteriores.
        let uses = uses_of(m, &[id], rid, false);
        let free = nodes[start..start + k].iter().all(|&n| m.node(n).bindings.iter().all(|v| !uses.contains(v)));
        let joins = |(_, r, o): &(LoopParts, BTreeSet<String>, String)| !r.is_disjoint(&from) && apart(o, &to) && from.iter().all(|s| apart(o, s)) && r.iter().all(|s| apart(&to, s));
        if !free || !loops.iter().all(joins) {
            break;
        }
        loops.push((lp, from, to));
    }
    let ids = nodes[start..start + loops.len()].to_vec();
    let mut rows: Vec<LoopParts> = loops.into_iter().map(|(lp, ..)| lp).collect();
    let final_seg = rows.pop().filter(|_| !rows.is_empty())?;
    Some(RowChain { rows, final_seg, twins: true, ext_rows: Vec::new(), per_row: Vec::new(), per_row_allocs: Vec::new(), loops: ids, between: Vec::new() })
}

/// ¿Pediría LLVM por adelantado lo que se lee cada `q` pasos de `by` elementos? En ARM64 lo hace
/// si están a una distancia fija de 2 KiB o más, también detrás de la última fila, y en el M4
/// pedir una página que no existe cuesta más que un producto pequeño: 4× con 64 × 256. El paso
/// se le esconde.
fn prefetched(by: &str, q: usize, lt: &str) -> bool {
    crate::arch::is_aarch64() && by.parse::<u64>().is_ok_and(|n| n.saturating_mul(q as u64 * mem_bytes(lt)) >= 2048)
}

/// Transpone bloques de `q × q` dentro de cada mitad de 128 bits.
fn transpose(b: &mut Body, p: &str, vt: &str, n: usize, q: usize, rows: Vec<String>) -> Vec<String> {
    let mut mix = |name: String, x: &str, y: &str, pick: &dyn Fn(usize) -> usize| {
        // `pick(j)` da el carril dentro de la mitad; desde `q`, el del segundo operando.
        let mask: Vec<String> = (0..n)
            .map(|j| {
                let (half, k) = (j / q * q, pick(j % q));
                format!("i32 {}", if k < q { half + k } else { n + half + k - q })
            })
            .collect();
        emit(b, format!("{p}{name} = shufflevector {vt} {x}, {vt} {y}, <{n} x i32> <{}>", mask.join(", ")));
        format!("{p}{name}")
    };
    if q == 2 {
        let lo = mix("l".into(), &rows[0], &rows[1], &|j| [0, 2][j]);
        let hi = mix("h".into(), &rows[0], &rows[1], &|j| [1, 3][j]);
        return vec![lo, hi];
    }
    let (lo, hi) = (|j: usize| [0, 4, 1, 5][j], |j: usize| [2, 6, 3, 7][j]);
    let a = mix("a".into(), &rows[0], &rows[1], &lo);
    let c = mix("b".into(), &rows[0], &rows[1], &hi);
    let d = mix("c".into(), &rows[2], &rows[3], &lo);
    let e = mix("d".into(), &rows[2], &rows[3], &hi);
    let (first, second) = (|j: usize| [0, 1, 4, 5][j], |j: usize| [2, 3, 6, 7][j]);
    vec![mix("0".into(), &a, &d, &first), mix("1".into(), &a, &d, &second), mix("2".into(), &c, &e, &first), mix("3".into(), &c, &e, &second)]
}

fn same_float(a: &TypeExpr, b: &TypeExpr) -> bool {
    matches!((a, b), (TypeExpr::Float { width: x, .. }, TypeExpr::Float { width: y, .. }) if x == y)
}

#[derive(PartialEq, Eq, Hash)]
enum Key {
    Var(String),
    Read((String, String)),
}

/// Texto de un cuerpo escrito por registros de `n` carriles.
struct Lanes {
    n: usize,
    lt: &'static str,
    out: String,
    env: HashMap<Key, String>,
    next: u32,
    id: u32,
}

impl Lanes {
    fn ty(&self) -> String {
        format!("<{} x {}>", self.n, self.lt)
    }

    fn push(&mut self, op: String) -> String {
        self.next += 1;
        let r = format!("%rl{}.{}", self.id, self.next);
        let _ = writeln!(self.out, "  {r} = {op}");
        r
    }

    /// Un escalar del mismo tipo en todos los carriles.
    fn splat(&mut self, r: &str, ty: &TypeExpr) -> Option<String> {
        let TypeExpr::Float { width, .. } = ty else { return None };
        if !matches!((width, self.lt), (FloatWidth::F32, "float") | (FloatWidth::F64, "double")) {
            return None;
        }
        if !r.starts_with('%') {
            return Some(format!("<{}>", vec![format!("{} {r}", self.lt); self.n].join(", ")));
        }
        let vt = self.ty();
        let one = self.push(format!("insertelement {vt} poison, {} {r}, i32 0", self.lt));
        Some(self.push(format!("shufflevector {vt} {one}, {vt} poison, <{} x i32> zeroinitializer", self.n)))
    }
}
