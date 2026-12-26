//! Hechos estáticos derivables de las cláusulas `where` de una función y
//! utilidades de recorrido del RVSDG compartidas por verificador, optimizador
//! y planificador.
//!
//! - `RegionFacts`: cierre de `disjoint` (con herencia por `subregion`) y cierre
//!   transitivo/simétrico de `len(a) == len(b)` y cotas de longitud de las llamadas.
//! - `for_each_expr_in_kind` / `child_regions` / `count_var_uses`: recorridos
//!   exhaustivos (sin comodín `_`) para que añadir un `NodeKind` nuevo obligue a
//!   actualizar todos los análisis que dependen de ellos.

mod lengths;

use crate::ir::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
pub struct RegionFacts {
    disjoint: HashSet<(String, String)>,
    subregions: HashSet<(String, String)>,
    /// Clases de equivalencia de longitudes (`len(a) == len(b)`), representadas
    /// como mapa nombre -> representante (union-find sin compresión, tamaño pequeño).
    len_parent: HashMap<String, String>,
    scalar: Vec<WhereClause>,
    lengths: Vec<(String, CmpOp, LenExpr)>,
    /// Regiones ya cedidas a `world` con `region.escape` en este camino: sus slices
    /// pueden pasarse a `foreign.call`. Lo cedido dentro de una rama o de un cuerpo
    /// no cuenta fuera de él (los hechos se restauran al salir).
    escaped: HashSet<String>,
}

impl RegionFacts {
    pub fn has_scalar(&self, clause: &WhereClause) -> bool {
        self.scalar.contains(clause)
    }

    pub fn from_where(clauses: &[WhereClause]) -> Self {
        let mut f = Self::default();
        for c in clauses {
            match c {
                WhereClause::Disjoint(a, b) => f.add_disjoint(a, b),
                WhereClause::Subregion(a, b) => {
                    f.subregions.insert((a.clone(), b.clone()));
                }
                WhereClause::LenCmp {
                    left,
                    op: CmpOp::Eq,
                    right: LenExpr::LenOf(r),
                } => f.add_len_eq(left, r),
                WhereClause::LenCmp { left, op, right } => {
                    f.lengths.push((left.clone(), *op, right.clone()));
                }
                WhereClause::Index { .. } | WhereClause::Nonzero(_) => f.scalar.push(c.clone()),
                WhereClause::Compress { .. } => {}
            }
        }
        // An in-bounds unsigned index entails a minimum slice length.
        for c in &f.scalar {
            if let WhereClause::Index { index, slice } = c {
                let min = if f.scalar.contains(&WhereClause::Nonzero(index.clone())) { 2 } else { 1 };
                f.lengths.push((slice.clone(), CmpOp::Ge, LenExpr::Const(min)));
            }
        }
        f.close_disjoint();
        f
    }

    pub fn add_disjoint(&mut self, a: &str, b: &str) {
        if a == b {
            return;
        }
        self.disjoint.insert((a.to_string(), b.to_string()));
        self.disjoint.insert((b.to_string(), a.to_string()));
    }

    /// `region.split<R -> R1, R2>`: `R1` y `R2` son subregiones disjuntas de `R` y
    /// heredan todas sus disjunciones.
    pub fn add_split(&mut self, parent: &str, left: &str, right: &str) {
        for sub in [left, right] {
            self.subregions.insert((sub.to_string(), parent.to_string()));
        }
        self.add_disjoint(left, right);
        self.close_disjoint();
        if self.escaped.contains(parent) {
            self.escaped.insert(left.to_string());
            self.escaped.insert(right.to_string());
        }
    }

    /// `region.view<R -> V>`: `V` es toda la memoria de `R` con otro tipo. Hereda lo que se
    /// sabe de `R` y se solapa con ella.
    pub fn add_view(&mut self, region: &str, view: &str) {
        self.subregions.insert((view.to_string(), region.to_string()));
        self.close_disjoint();
        if self.escaped.contains(region) {
            self.escaped.insert(view.to_string());
        }
    }

    /// `a` es `b` o una subregión suya (directa o no).
    pub fn is_subregion(&self, a: &str, b: &str) -> bool {
        let mut cur = vec![a.to_string()];
        let mut seen = HashSet::new();
        while let Some(r) = cur.pop() {
            if r == b {
                return true;
            }
            if seen.insert(r.clone()) {
                cur.extend(self.subregions.iter().filter(|(s, _)| *s == r).map(|(_, p)| p.clone()));
            }
        }
        false
    }

    /// Por qué ninguna llamada puede cumplir a la vez `clauses`, de las que salen estos hechos.
    /// `disjoint(R, R)` no se guarda como hecho, así que se mira en las cláusulas.
    pub fn contradiction(&self, clauses: &[WhereClause]) -> Option<String> {
        let regions = || {
            clauses.iter().flat_map(|c| match c {
                WhereClause::Disjoint(a, b) | WhereClause::Subregion(a, b) => vec![a, b],
                _ => vec![],
            })
        };
        for c in clauses {
            let WhereClause::Disjoint(a, b) = c else { continue };
            if a == b {
                return Some(format!("`{a}` cannot be disjoint from itself"));
            }
            if !self.subregions.is_empty()
                && let Some(r) = regions().find(|r| self.is_subregion(r, a) && self.is_subregion(r, b))
            {
                return Some(format!("`{r}` is inside both `{a}` and `{b}`, which are declared disjoint"));
            }
        }
        (clauses.iter().any(|c| matches!(c, WhereClause::LenCmp { .. })) && self.lengths_contradict(clauses))
            .then(|| "no lengths meet all of them".to_string())
    }

    pub fn remove_disjoint(&mut self, a: &str, b: &str) {
        self.disjoint.remove(&(a.to_string(), b.to_string()));
        self.disjoint.remove(&(b.to_string(), a.to_string()));
    }

    /// Herencia de disjunción: `R1 <= R2 && disjoint(R2, R3) => disjoint(R1, R3)`.
    fn close_disjoint(&mut self) {
        let mut changed = true;
        while changed {
            changed = false;
            let subs: Vec<_> = self.subregions.iter().cloned().collect();
            let disjs: Vec<_> = self.disjoint.iter().cloned().collect();
            for (r1, r2) in &subs {
                for (d1, d2) in &disjs {
                    if r2 == d1 && r1 != d2 && !self.disjoint.contains(&(r1.clone(), d2.clone())) {
                        self.add_disjoint(r1, d2);
                        changed = true;
                    }
                }
            }
        }
    }

    pub fn mark_escaped(&mut self, r: &str) {
        self.escaped.insert(r.to_string());
    }

    pub fn is_escaped(&self, r: &str) -> bool {
        r == "world" || self.escaped.contains(r)
    }

    pub fn is_disjoint(&self, a: &str, b: &str) -> bool {
        a != b && self.disjoint.contains(&(a.to_string(), b.to_string()))
    }

    /// Conserva solo las disjunciones que también valen en `other`. Se usa para
    /// unir los hechos tras ramas alternativas (`gamma`, `contract`, `alt`) o tras
    /// un cuerpo que puede ejecutarse cero o más veces: lo que una rama invalida
    /// (p. ej. `region.escape`) deja de ser cierto después del nodo.
    pub fn intersect_disjoint(&mut self, other: &RegionFacts) {
        self.disjoint.retain(|pair| other.disjoint.contains(pair));
    }

    fn len_root(&self, a: &str) -> String {
        let mut cur = a.to_string();
        while let Some(p) = self.len_parent.get(&cur) {
            if *p == cur {
                break;
            }
            cur = p.clone();
        }
        cur
    }

    pub fn add_len_eq(&mut self, a: &str, b: &str) {
        let ra = self.len_root(a);
        let rb = self.len_root(b);
        if ra != rb {
            self.len_parent.insert(ra, rb);
        }
    }

    /// `len(a) == len(b)` derivable (reflexivo, simétrico y transitivo).
    pub fn has_len_eq(&self, a: &str, b: &str) -> bool {
        a == b || self.len_root(a) == self.len_root(b)
    }
}

/// ¿Puede `io.stream` llamar a `feed` a la vez que a `drain`? Sí, si uno solo lee ficheros y el
/// otro solo los escribe: su memoria ya es disjunta. Con cualquier otro efecto van por turnos.
pub fn stream_overlaps(m: &Module, names: &[String]) -> bool {
    let only = |name: Option<&String>, allowed: &[IoOp]| {
        let mut seen = HashSet::new();
        let mut todo: Vec<RegionId> = name.and_then(|n| m.find_function(n)).map(|f| f.body).into_iter().collect();
        let known = !todo.is_empty();
        while let Some(r) = todo.pop() {
            if !seen.insert(r) {
                continue;
            }
            for &nid in &m.region(r).nodes {
                let kind = &m.node(nid).kind;
                match kind {
                    NodeKind::Io { op, .. } if !allowed.contains(op) => return false,
                    NodeKind::ForeignCall { .. } | NodeKind::AtomicRmw { .. } | NodeKind::AtomicCas { .. } => return false,
                    NodeKind::Call { callee, .. } => match m.find_function(callee) {
                        Some(f) => todo.push(f.body),
                        None => return false,
                    },
                    _ => {}
                }
                todo.extend(child_regions(kind));
            }
        }
        known
    };
    only(names.first(), &[IoOp::Read, IoOp::ReadAt]) && only(names.last(), &[IoOp::Write])
}

/// La región de cada slice de la función, por su nombre.
pub fn slice_regions(m: &Module, f: &FnDecl) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (name, ty) in &f.params {
        if let TypeExpr::Slice { region, .. } = ty {
            out.insert(name.clone(), region.clone());
        }
    }
    let mut stack = vec![f.body];
    while let Some(r) = stack.pop() {
        for &nid in &m.region(r).nodes {
            let node = m.node(nid);
            if let NodeKind::SliceSub { slice: Expr::Var(x), .. } = &node.kind
                && let (Some(r), Some(y)) = (out.get(x).cloned(), node.bindings.first())
            {
                out.insert(y.clone(), r);
            }
            let regions: Vec<&String> = match &node.kind {
                NodeKind::RegionAlloc { region, .. } | NodeKind::RegionBytes { region, .. } => vec![region],
                NodeKind::RegionSplit { left, right, .. } => vec![left, right],
                NodeKind::RegionFreeze { frozen, .. } => vec![frozen],
                NodeKind::RegionView { view, .. } => vec![view],
                NodeKind::Io { op: IoOp::Map | IoOp::MapOut, regions, .. } => vec![&regions[0]],
                _ => vec![],
            };
            for (b, r) in node.bindings.iter().zip(regions) {
                out.insert(b.clone(), r.clone());
            }
            if let NodeKind::ParBlocks { outs, .. } = &node.kind {
                out.extend(outs.iter().map(|o| (o.slice_var.clone(), o.block.clone())));
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    out
}

/// Subregiones anidadas directamente en un nodo.
pub fn child_regions(kind: &NodeKind) -> Vec<RegionId> {
    match kind {
        NodeKind::Const { .. }
        | NodeKind::PrimOp { .. }
        | NodeKind::FieldGet { .. }
        | NodeKind::SliceLen { .. }
        | NodeKind::SliceSub { .. }
        | NodeKind::Load { .. }
        | NodeKind::Store { .. }
        | NodeKind::RegionAlloc { .. }
        | NodeKind::RegionEscape { .. }
        | NodeKind::RegionSplit { .. }
        | NodeKind::RegionFreeze { .. }
        | NodeKind::RegionBytes { .. }
        | NodeKind::RegionView { .. }
        | NodeKind::RegionUnview { .. }
        | NodeKind::RegionJoin { .. }
        | NodeKind::AtomicRmw { .. }
        | NodeKind::AtomicCas { .. }
        | NodeKind::ForeignCall { .. }
        | NodeKind::Io { .. }
        | NodeKind::Call { .. }
        | NodeKind::Cast { .. } => vec![],
        NodeKind::Gamma {
            then_region,
            else_region,
            ..
        } => vec![*then_region, *else_region],
        NodeKind::ThetaSeq { body, .. }
        | NodeKind::ParMap { body, .. }
        | NodeKind::ParCompact { body, .. }
        | NodeKind::ParMapReduce { body, .. }
        | NodeKind::ParFor { body, .. }
        | NodeKind::ParBlocks { body, .. }
        | NodeKind::ThetaWhile { body, .. }
        | NodeKind::Fold { body, .. } => vec![*body],
        NodeKind::Contract { fast, fallback, .. } => vec![*fast, *fallback],
        NodeKind::Alt { branches, .. } => branches.clone(),
        NodeKind::Variant { arms, otherwise, .. } => arms.iter().map(|(_, r)| *r).chain([*otherwise]).collect(),
    }
}

/// Consultas `env.*` que admiten las condiciones de `variant` (hoja de ruta, punto 12),
/// con su código en el runtime (`osir_rt_env`). Todas son `u64<wrap>`.
pub const ENV_QUERIES: [&str; 8] = [
    "mem_available", "mem_total", "cpu_threads", "cache_l2_bytes",
    "gpu", "gpu_memory_bytes", "gpu_free_bytes", "gpu_unified",
];

/// La consulta `env.q` de una condición de `variant`, si `e` lo es: su código en
/// [`ENV_QUERIES`]. `env` no es un nombre ligado: el verificador lo comprueba.
pub fn env_query(e: &Expr) -> Option<usize> {
    match e {
        Expr::Field(base, q) if matches!(base.as_ref(), Expr::Var(v) if v == "env") => {
            ENV_QUERIES.iter().position(|x| x == q)
        }
        _ => None,
    }
}

/// Nodos `variant` de una función en orden: recorrido en preorden de las regiones, en el
/// orden de los nodos. El número de sitio de cada `variant` es su posición aquí; lo usan
/// el intérprete, el backend y la ABI (`osir_variante_*`).
pub fn variant_sites(m: &Module, f: &FnDecl) -> Vec<NodeId> {
    fn walk(m: &Module, r: RegionId, out: &mut Vec<NodeId>) {
        for &nid in &m.region(r).nodes {
            let k = &m.node(nid).kind;
            if matches!(k, NodeKind::Variant { .. }) {
                out.push(nid);
            }
            for c in child_regions(k) {
                walk(m, c, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(m, f.body, &mut out);
    out
}

/// Visita todas las expresiones de operandos de un nodo (sin entrar en subregiones),
/// incluidas las del predicado de un `contract`.
pub fn for_each_expr_in_kind(kind: &NodeKind, f: &mut dyn FnMut(&Expr)) {
    match kind {
        NodeKind::Const { .. } => {}
        NodeKind::Alt { select, .. } => {
            for (c, _) in select.iter().flat_map(|s| &s.arms) {
                for_each_expr_in_bool(c, f);
            }
        }
        NodeKind::Variant { arms, .. } => {
            for (c, _) in arms {
                for_each_expr_in_bool(c, f);
            }
        }
        NodeKind::PrimOp { args, .. }
        | NodeKind::Io { args, .. } => args.iter().for_each(&mut *f),
        NodeKind::ForeignCall { args, lend, .. } | NodeKind::Call { args, lend, .. } => args.iter().chain(lend).for_each(&mut *f),
        NodeKind::FieldGet { base, .. } => f(base),
        NodeKind::SliceLen { slice } => f(slice),
        NodeKind::SliceSub { slice, at, len } => {
            f(slice);
            f(at);
            f(len);
        }
        NodeKind::Cast { value, .. } => f(value),
        NodeKind::Load {
            slice,
            index,
            state,
            ..
        } => {
            f(slice);
            f(index);
            f(state);
        }
        NodeKind::Store {
            slice,
            index,
            value,
            state,
            ..
        } => {
            f(slice);
            f(index);
            f(value);
            f(state);
        }
        NodeKind::RegionAlloc { len, .. } => f(len),
        NodeKind::RegionEscape {
            state, world_state, ..
        } => {
            f(state);
            f(world_state);
        }
        NodeKind::RegionSplit { slice, at, state, .. } => {
            f(slice);
            f(at);
            f(state);
        }
        NodeKind::RegionFreeze { slice, state, .. } | NodeKind::RegionView { slice, state, .. } => {
            f(slice);
            f(state);
        }
        NodeKind::RegionUnview { state, .. } => f(state),
        NodeKind::RegionBytes { .. } => {}
        NodeKind::RegionJoin {
            left_state,
            right_state,
            ..
        } => {
            f(left_state);
            f(right_state);
        }
        NodeKind::AtomicRmw {
            slice,
            index,
            value,
            state,
            ..
        } => {
            f(slice);
            f(index);
            f(value);
            f(state);
        }
        NodeKind::AtomicCas {
            slice,
            index,
            expected,
            new,
            state,
            ..
        } => {
            f(slice);
            f(index);
            f(expected);
            f(new);
            f(state);
        }
        NodeKind::Gamma { cond, .. } => f(cond),
        NodeKind::ParMap {
            in_slice,
            in_state,
            out_slice,
            out_state,
            ..
        }
        | NodeKind::ParCompact {
            in_slice,
            in_state,
            out_slice,
            out_state,
            ..
        } => {
            f(in_slice);
            f(in_state);
            f(out_slice);
            f(out_state);
        }
        NodeKind::ParMapReduce {
            in_slice,
            in_state,
            out_slice,
            out_state,
            init,
            ..
        }
        => {
            f(in_slice);
            f(in_state);
            f(out_slice);
            f(out_state);
            f(init);
        }
        NodeKind::ThetaSeq {
            in_slice,
            in_state,
            out_slice,
            out_state,
            spans,
            segment,
            inits,
            ..
        } => {
            f(in_slice);
            f(in_state);
            f(out_slice);
            f(out_state);
            if let Some(e) = spans {
                f(e);
            }
            if let Some((l, _)) = segment {
                f(l);
            }
            for e in inits {
                f(e);
            }
        }
        NodeKind::ParFor {
            out_slice,
            out_state,
            ..
        } => {
            f(out_slice);
            f(out_state);
        }
        NodeKind::ParBlocks { count, outs, .. } => {
            f(count);
            for o in outs {
                f(&o.slice);
                f(&o.state);
                f(&o.size);
            }
        }
        NodeKind::Fold {
            start, end, init, lend, ..
        } => {
            f(start);
            f(end);
            f(init);
            lend.iter().for_each(&mut *f);
        }
        NodeKind::ThetaWhile { max, inits, .. } => {
            f(max);
            inits.iter().for_each(&mut *f);
        }
        NodeKind::Contract { pred, .. } => for_each_expr_in_pred(pred, f),
    }
}

/// Variables que un nodo liga para sus subregiones (índice, elemento, acumulador
/// de los bucles y variable de un `forall`).
pub fn node_binders(kind: &NodeKind) -> Vec<String> {
    match kind {
        NodeKind::ParMap {
            idx_var, elem_var, ..
        }
        | NodeKind::ParCompact {
            idx_var, elem_var, ..
        }
        | NodeKind::ParMapReduce {
            idx_var, elem_var, ..
        } => vec![idx_var.clone(), elem_var.clone()],
        NodeKind::ThetaSeq {
            idx_var,
            acc_vars,
            elem_var,
            segment,
            ..
        } => {
            let mut v = vec![idx_var.clone()];
            v.extend(acc_vars.iter().cloned());
            v.push(elem_var.clone());
            if let Some((_, j)) = segment {
                v.push(j.clone());
            }
            v
        }
        NodeKind::ParFor { idx_var, .. } | NodeKind::Fold { idx_var, .. } => {
            vec![idx_var.clone()]
        }
        NodeKind::ThetaWhile { idx_var, acc_vars, .. } => {
            let mut v = vec![idx_var.clone()];
            v.extend(acc_vars.iter().cloned());
            v
        }
        NodeKind::ParBlocks { idx_var, outs, .. } => {
            let mut v = vec![idx_var.clone()];
            v.extend(outs.iter().flat_map(|o| [o.slice_var.clone(), o.state_var.clone()]));
            v
        }
        NodeKind::Contract {
            pred: PredExpr::ForAll { var, .. },
            ..
        } => vec![var.clone()],
        _ => vec![],
    }
}

/// Visita todas las expresiones de un predicado de contrato.
pub fn for_each_expr_in_pred(pred: &PredExpr, f: &mut dyn FnMut(&Expr)) {
    match pred {
        PredExpr::ForAll {
            start, end, body, ..
        } => {
            f(start);
            f(end);
            for_each_expr_in_bool(body, f);
        }
        PredExpr::Bool(b) => for_each_expr_in_bool(b, f),
    }
}

fn for_each_expr_in_bool(b: &BoolExpr, f: &mut dyn FnMut(&Expr)) {
    match b {
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
            for_each_expr_in_bool(l, f);
            for_each_expr_in_bool(r, f);
        }
        BoolExpr::Not(x) => for_each_expr_in_bool(x, f),
        BoolExpr::Cmp { left, right, .. } => {
            f(left);
            f(right);
        }
        BoolExpr::Prim { args, .. } => args.iter().for_each(f),
    }
}

/// Expresiones del terminador de una región.
pub fn terminator_exprs(term: &Terminator) -> Vec<&Expr> {
    match term {
        Terminator::Return(es) => es.iter().collect(),
        Terminator::Yield(items) => items.iter().map(|(_, e)| e).collect(),
    }
}

/// Nombres de variables referenciadas por una expresión.
pub fn collect_expr_vars(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Var(n) => out.push(n.clone()),
        Expr::Lit(..) => {}
        Expr::Index(b, i) => {
            collect_expr_vars(b, out);
            collect_expr_vars(i, out);
        }
        Expr::Field(b, _) => collect_expr_vars(b, out),
    }
}

impl NodeKind {
    /// Un nodo solo es eliminable si no tiene efectos y no puede atrapar. Una lectura
    /// indexada `a[i]` comprueba límites en tiempo de ejecución (puede atrapar).
    pub fn is_removable(&self) -> bool {
        let mut indexes = false;
        for_each_expr_in_kind(self, &mut |e| indexes |= e.has_index());
        if indexes {
            return false;
        }
        match self {
            NodeKind::Const { .. }
            | NodeKind::FieldGet { .. }
            | NodeKind::SliceLen { .. }
            | NodeKind::Cast { .. } => true,
            NodeKind::PrimOp { name, sem, .. } => {
                let traps = matches!(sem, Some(OpSem::Int(IntSem::Trap)));
                let int_div = (name.starts_with('i') || name.starts_with('u'))
                    && (name.ends_with(".div") || name.ends_with(".rem"));
                !traps && !int_div
            }
            NodeKind::Load { .. }
            | NodeKind::Store { .. }
            | NodeKind::SliceSub { .. }
            | NodeKind::RegionAlloc { .. }
            | NodeKind::RegionEscape { .. }
            | NodeKind::RegionSplit { .. }
            | NodeKind::RegionFreeze { .. }
            | NodeKind::RegionBytes { .. }
            | NodeKind::RegionView { .. }
            | NodeKind::RegionUnview { .. }
            | NodeKind::RegionJoin { .. }
            | NodeKind::AtomicRmw { .. }
            | NodeKind::AtomicCas { .. }
            | NodeKind::Gamma { .. }
            | NodeKind::ThetaSeq { .. }
            | NodeKind::ParMap { .. }
            | NodeKind::ParCompact { .. }
            | NodeKind::ParMapReduce { .. }
            | NodeKind::ParFor { .. }
            | NodeKind::ParBlocks { .. }
            | NodeKind::ThetaWhile { .. }
            | NodeKind::Fold { .. }
            | NodeKind::Contract { .. }
            | NodeKind::Alt { .. }
            | NodeKind::Variant { .. }
            | NodeKind::ForeignCall { .. }
            | NodeKind::Io { .. }
            | NodeKind::Call { .. } => false,
        }
    }
}

impl Expr {
    /// Si lee memoria por índice (`a[i]`, también dentro de un campo).
    pub fn has_index(&self) -> bool {
        match self {
            Expr::Index(..) => true,
            Expr::Field(b, _) => b.has_index(),
            Expr::Var(_) | Expr::Lit(..) => false,
        }
    }
}

/// Cuenta cuántas veces se referencia cada variable en una región y en todas
/// sus subregiones (operandos, predicados y terminadores).
pub fn count_var_uses(m: &Module, rid: RegionId) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    count_var_uses_into(m, rid, &mut counts);
    counts
}

fn count_var_uses_into(m: &Module, rid: RegionId, counts: &mut HashMap<String, usize>) {
    let reg = m.region(rid);
    let mut vars = Vec::new();
    for &nid in &reg.nodes {
        let kind = &m.node(nid).kind;
        for_each_expr_in_kind(kind, &mut |e| collect_expr_vars(e, &mut vars));
        for sub in child_regions(kind) {
            count_var_uses_into(m, sub, counts);
        }
    }
    for e in terminator_exprs(&reg.term) {
        collect_expr_vars(e, &mut vars);
    }
    for v in vars {
        *counts.entry(v).or_insert(0) += 1;
    }
}

/// Todos los nombres ligados (bindings) en una región y sus subregiones,
/// incluidas las variables de índice/elemento/acumulador de los bucles.
pub fn collect_bound_names(m: &Module, rid: RegionId, out: &mut HashSet<String>) {
    for &nid in &m.region(rid).nodes {
        let node = m.node(nid);
        out.extend(node.bindings.iter().cloned());
        out.extend(node_binders(&node.kind));
        for sub in child_regions(&node.kind) {
            collect_bound_names(m, sub, out);
        }
    }
}
