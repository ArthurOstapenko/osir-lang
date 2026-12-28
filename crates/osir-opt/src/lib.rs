//! `osir-opt`: Optimizador sobre el RVSDG en arenas de `OSIR-Core`.
//!
//! Implementa pasadas que deben preservar la semántica observable del módulo
//! verificado (el driver `osirc` vuelve a verificar el resultado):
//!   1. **Simplificación algebraica direccional** (lección de Cranelift: reglas
//!      direccionales rápidas en O(N)): `x * 1.0 -> x` y `x + 0.0 -> x`, solo bajo
//!      `reassoc`/`approx` (en `ieee754` estricto `-0.0 + 0.0` es `+0.0`).
//!   2. **Fusión productor-consumidor (`par_map_fusion`)**: cuando un `par_map` o un
//!      `par_map_reduce` escribe en un buffer intermedio `tmp` y el siguiente (`par_map`
//!      o `par_map_reduce`, como mucho uno de los dos con reducción) lo lee, fusiona
//!      ambos cuerpos eliminando `tmp`. Solo es legal si `tmp` es un buffer **local**
//!      (`region.alloc` en la propia función) sin ningún otro uso: si `tmp` es un
//!      parámetro, el llamador observa su contenido y la fusión cambiaría la semántica.
//!      La reducción ve los mismos valores en el mismo espacio de índices.
//!   3. **Eliminación de subexpresiones comunes (CSE)** dentro de cada región: un nodo
//!      puro igual a otro anterior de la misma región se quita y sus usos pasan al
//!      anterior (hoja de ruta, punto 15).
//!   4. **Eliminación de nodos muertos (DCE)** en tiempo lineal O(N), conservando
//!      cualquier nodo con efectos o que pueda atrapar (`trap`).

mod egraph;
mod frozen_map;
pub mod graph_space;
mod motion;
pub mod par_for_fusion;

use osir_core::facts::{
    child_regions, collect_bound_names, collect_expr_vars, count_var_uses, for_each_expr_in_kind,
    terminator_exprs,
};
use osir_core::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OptOptions {
    pub par_for_fusion: par_for_fusion::FusionMode,
}

#[derive(Debug, Default, Clone)]
pub struct OptStats {
    pub par_maps_fused: usize,
    pub par_fors_fused: usize,
    pub algebraic_rewrites: usize,
    pub common_subexpressions: usize,
    pub dead_nodes_removed: usize,
    pub fusion_details: Vec<String>,
}

/// Ejecuta el pipeline de optimización RVSDG sobre un módulo ya verificado.
pub fn optimize_module(module: &mut Module) -> OptStats {
    optimize_module_with(
        module,
        OptOptions {
            par_for_fusion: par_for_fusion::FusionMode::None,
        },
    )
}

/// Ejecuta el pipeline de optimización RVSDG con opciones explícitas (incluyendo la
/// fusión automática de `par_for` productor-consumidor del espacio `graph-space`).
pub fn optimize_module_with(module: &mut Module, opts: OptOptions) -> OptStats {
    let mut stats = OptStats::default();
    if opts.par_for_fusion != par_for_fusion::FusionMode::None {
        let rep = par_for_fusion::fuse_module(module, opts.par_for_fusion);
        stats.par_fors_fused = rep.par_fors_fused;
        stats.fusion_details = rep.details.clone();
        module.row_demand.extend(rep.details);
    }
    egraph::apply(module);
    let fns: Vec<(RegionId, Vec<WhereClause>)> = module
        .functions
        .iter()
        .map(|f| (f.body, f.where_clauses.clone()))
        .collect();
    for (rid, where_clauses) in fns {
        let facts = RegionFacts::from_where(&where_clauses);
        fuse_adjacent_par_maps(module, rid, &facts, &mut stats);
        simplify_region_algebraic(module, rid, &mut stats);
        eliminate_common_subexpressions(module, rid, &mut stats);
        eliminate_dead_nodes(module, rid, &mut stats);
    }
    motion::apply(module);
    stats
}

// ---------------------------------------------------------------------------
// 1. Fusión de par_map
// ---------------------------------------------------------------------------

/// Fusión de dos bucles paralelos consecutivos sobre un buffer local (dos `par_map`, o
/// un `par_map` y un `par_map_reduce` en cualquier orden; ver [`try_fuse_pair`]):
///   (%tmp, %st0)       = region.alloc<R_tmp>(%n, T)
///   (%s_in1, %st1)     = par_map<R_in, R_tmp>(in=(x, s_in), out=(%tmp, %st0)) |%i, %a| { body1; yield %v1 }
///   (%st2, %s_out1)    = par_map<R_tmp, R_out>(in=(%tmp, %st1), out=(out, s_out)) |%j, %b| { body2; yield %v2 }
///   ... uso posterior de %st2 ...
/// se convierte en:
///   (%s_in1, %s_out1)  = par_map<R_in, R_out>(in=(x, s_in), out=(out, s_out)) |%i, %a| {
///       body1; body2[%b := %v1, %j := %i]; yield %v2
///   }
///   ... uso posterior de %st0 (el token de `R_tmp` nunca escrito) ...
fn fuse_adjacent_par_maps(
    module: &mut Module,
    rid: RegionId,
    facts: &RegionFacts,
    stats: &mut OptStats,
) {
    let mut i = 0;
    // La fusión acorta la región. Consultar su longitud sin copiarla por cada par.
    while i + 1 < module.region(rid).nodes.len() {
        if frozen_map::fuse(module, rid, i, facts) || try_fuse_pair(module, rid, i, facts) {
            stats.par_maps_fused += 1;
            // El nodo fusionado ocupa la posición `i`: intentar encadenar otra fusión.
            continue;
        }
        i += 1;
    }
}

/// Vista común de `par_map` y `par_map_reduce` para la fusión: la reducción (operador,
/// tipo del acumulador e `init`) solo existe en `par_map_reduce`.
struct MapView<'a> {
    in_region: &'a String,
    out_region: &'a String,
    in_slice: &'a Expr,
    in_state: &'a Expr,
    out_slice: &'a Expr,
    out_state: &'a Expr,
    idx_var: &'a String,
    elem_var: &'a String,
    body: RegionId,
    reduce: Option<(&'a ReduceOp, &'a TypeExpr, &'a Expr)>,
}

fn map_view(kind: &NodeKind) -> Option<MapView<'_>> {
    match kind {
        NodeKind::ParMap { in_region, out_region, in_slice, in_state, out_slice, out_state, idx_var, elem_var, body } => {
            Some(MapView {
                in_region,
                out_region,
                in_slice,
                in_state,
                out_slice,
                out_state,
                idx_var,
                elem_var,
                body: *body,
                reduce: None,
            })
        }
        NodeKind::ParMapReduce {
            in_region,
            out_region,
            op,
            acc_ty,
            in_slice,
            in_state,
            out_slice,
            out_state,
            init,
            idx_var,
            elem_var,
            body,
        } => Some(MapView {
            in_region,
            out_region,
            in_slice,
            in_state,
            out_slice,
            out_state,
            idx_var,
            elem_var,
            body: *body,
            reduce: Some((op, acc_ty, init)),
        }),
        _ => None,
    }
}

/// Valor escrito y acumulado del `yield` de un cuerpo de `par_map` (un valor) o de
/// `par_map_reduce` (`write_out` y `accum`, con nombre o por posición).
fn map_yield(term: &Terminator, reduce: bool) -> Option<(Expr, Option<Expr>)> {
    let Terminator::Yield(items) = term else { return None };
    match (reduce, items.as_slice()) {
        (false, [(_, w)]) => Some((w.clone(), None)),
        (true, [(nw, w), (na, a)])
            if nw.as_deref().is_none_or(|n| n == "write_out") && na.as_deref().is_none_or(|n| n == "accum") =>
        {
            Some((w.clone(), Some(a.clone())))
        }
        _ => None,
    }
}

// A gamma can move into the producer only when both branches are
// effect-free. Reject checked loads, conversions and trapping arithmetic.
fn pure_gamma(m: &Module, kind: &NodeKind) -> bool {
    let NodeKind::Gamma { cond, then_region, else_region } = kind else { return false };
    !cond.has_index() && [then_region, else_region].into_iter().all(|&rid| {
        let r = m.region(rid);
        r.nodes.iter().all(|&id| {
            let k = &m.node(id).kind;
            match k {
                NodeKind::Gamma { .. } => pure_gamma(m, k),
                NodeKind::Cast { .. } => false,
                _ => k.is_removable(),
            }
        }) && terminator_exprs(&r.term).into_iter().all(|e| !e.has_index())
    })
}

// Clone the complete consumer tree. Never rewrite a branch in the
// original arena in place: another node may still refer to that region.
fn clone_consumer(m: &mut Module, rid: RegionId, subst: &HashMap<String, Expr>) -> Region {
    let mut r = m.region(rid).clone();
    for id in &mut r.nodes {
        let mut n = m.node(*id).clone();
        subst_kind_exprs(&mut n.kind, subst);
        if let NodeKind::Gamma { then_region, else_region, .. } = &mut n.kind {
            for branch in [then_region, else_region] {
                let child = clone_consumer(m, *branch, subst);
                *branch = m.alloc_region(child);
            }
        }
        *id = m.alloc_node(n);
    }
    for hint in &mut r.hints {
        if let Hint::Likely { expr, .. } = hint {
            subst_expr(expr, subst);
        }
    }
    subst_terminator(&mut r.term, subst);
    r
}

/// Fusiona el nodo `i` con el `i + 1` si el primero escribe un buffer local que solo lee
/// el segundo. Cada uno puede ser `par_map` o `par_map_reduce` (como mucho uno de los
/// dos reduce: el nodo fusionado lleva esa reducción). La reducción se hace sobre los
/// mismos valores en el mismo espacio de índices, así que el resultado es el mismo.
fn try_fuse_pair(module: &mut Module, rid: RegionId, i: usize, facts: &RegionFacts) -> bool {
    let nodes = &module.region(rid).nodes;
    let n1 = module.node(nodes[i]).clone();
    let n2 = module.node(nodes[i + 1]).clone();
    let (Some(p), Some(c)) = (map_view(&n1.kind), map_view(&n2.kind)) else {
        return false;
    };
    if p.reduce.is_some() && c.reduce.is_some() {
        return false;
    }
    let (Expr::Var(tmp_name1), Expr::Var(tmp_name2)) = (p.out_slice, c.in_slice) else {
        return false;
    };
    let (r_tmp1, r_tmp2) = (p.out_region, c.in_region);

    // (1) Productor-consumidor sobre el mismo buffer y la misma región.
    if r_tmp1 != r_tmp2 || tmp_name1 != tmp_name2 {
        return false;
    }
    // (2) El consumidor lee exactamente el token producido por el productor. Los tokens
    //     son las dos últimas ligaduras (`par_map_reduce` liga antes el acumulador).
    let want = |v: &MapView| if v.reduce.is_some() { 3 } else { 2 };
    if n1.bindings.len() != want(&p) || n2.bindings.len() != want(&c) {
        return false;
    }
    let p_tmp_token = n1.bindings.last().unwrap();
    let c_tmp_token = &n2.bindings[n2.bindings.len() - 2];
    if *c.in_state != Expr::Var(p_tmp_token.clone()) {
        return false;
    }
    // (3) `tmp` debe ser un buffer local (`region.alloc` en esta región, antes del productor):
    //     un parámetro `mut` es observable por el llamador tras el retorno.
    let tmp_is_local = nodes[..i].iter().any(|&nid| {
        let n = module.node(nid);
        matches!(&n.kind, NodeKind::RegionAlloc { region, .. } if region == r_tmp1)
            && n.bindings.first() == Some(tmp_name1)
    });
    if !tmp_is_local {
        return false;
    }
    // (4) Ningún otro uso de `tmp` en toda la función (solo `out` del productor e `in` del consumidor).
    let uses = count_var_uses(module, rid);
    if uses.get(tmp_name1).copied().unwrap_or(0) != 2 {
        return false;
    }
    // (5) El bucle fusionado `R_in -> R_out` exige disjunción y longitudes demostrables.
    if !facts.is_disjoint(p.in_region, c.out_region) {
        return false;
    }
    // (6) Consumidor plano o con gamma puro y `yield` de la forma esperada.
    let reg1 = module.region(p.body).clone();
    let reg2 = module.region(c.body).clone();
    if reg2
        .nodes
        .iter()
        .any(|&nid| {
            let k = &module.node(nid).kind;
            !child_regions(k).is_empty() && !pure_gamma(module, k)
        })
    {
        return false;
    }
    let Some((yield1_expr, accum1)) = map_yield(&reg1.term, p.reduce.is_some()) else {
        return false;
    };
    if map_yield(&reg2.term, c.reduce.is_some()).is_none() {
        return false;
    }
    // (7) Higiene de nombres: los nombres del cuerpo consumidor no pueden colisionar con
    //     los del productor ni capturar variables del `yield` sustituido (ni del
    //     acumulado del productor, que pasa al `yield` fusionado).
    let mut names1: HashSet<String> = HashSet::new();
    collect_bound_names(module, p.body, &mut names1);
    names1.insert(p.idx_var.clone());
    names1.insert(p.elem_var.clone());
    let mut names2: HashSet<String> = HashSet::new();
    collect_bound_names(module, c.body, &mut names2);
    let mut yield_vars = Vec::new();
    collect_expr_vars(&yield1_expr, &mut yield_vars);
    if let Some(a) = &accum1 {
        collect_expr_vars(a, &mut yield_vars);
    }
    if names2
        .iter()
        .any(|n| names1.contains(n) || yield_vars.contains(n) || n == c.elem_var || n == c.idx_var)
    {
        return false;
    }
    let free2: HashSet<String> = count_var_uses(module, c.body)
        .into_keys()
        .filter(|v| !names2.contains(v) && v != c.idx_var && v != c.elem_var)
        .collect();
    if free2.iter().any(|v| names1.contains(v)) {
        return false;
    }

    // --- Construcción del nodo fusionado ---
    let mut subst = HashMap::new();
    subst.insert(c.elem_var.clone(), yield1_expr);
    subst.insert(c.idx_var.clone(), Expr::Var(p.idx_var.clone()));

    let consumer = clone_consumer(module, c.body, &subst);
    let mut fused_body_nodes = reg1.nodes;
    fused_body_nodes.extend(consumer.nodes);
    let mut fused_term = consumer.term;
    // Si reducía el productor, su acumulado acompaña al valor que escribe el consumidor.
    if let (Some(a), Terminator::Yield(items)) = (accum1, &mut fused_term) {
        let w = items.pop().unwrap().1;
        *items = vec![(Some("write_out".to_string()), w), (Some("accum".to_string()), a)];
    }
    let mut fused_hints = reg1.hints.clone();
    fused_hints.extend(consumer.hints);
    let fused_body = module.alloc_region(Region {
        nodes: fused_body_nodes,
        hints: fused_hints,
        term: fused_term,
        term_at: Default::default(),
    });

    let (in_region, out_region) = (p.in_region.clone(), c.out_region.clone());
    let (in_slice, in_state) = (p.in_slice.clone(), p.in_state.clone());
    let (out_slice, out_state) = (c.out_slice.clone(), c.out_state.clone());
    let (idx_var, elem_var) = (p.idx_var.clone(), p.elem_var.clone());
    let p_out_state = p.out_state.clone();
    let (kind, bindings) = match (p.reduce, c.reduce) {
        (None, None) => (
            NodeKind::ParMap { in_region, out_region, in_slice, in_state, out_slice, out_state, idx_var, elem_var, body: fused_body },
            vec![n1.bindings[0].clone(), n2.bindings[1].clone()],
        ),
        (r1, r2) => {
            let (op, acc_ty, init) = r1.or(r2).unwrap();
            let acc = if r1.is_some() { &n1.bindings[0] } else { &n2.bindings[0] };
            (
                NodeKind::ParMapReduce {
                    in_region,
                    out_region,
                    op: *op,
                    acc_ty: acc_ty.clone(),
                    in_slice,
                    in_state,
                    out_slice,
                    out_state,
                    init: init.clone(),
                    idx_var,
                    elem_var,
                    body: fused_body,
                },
                vec![acc.clone(), n1.bindings[n1.bindings.len() - 2].clone(), n2.bindings.last().unwrap().clone()],
            )
        }
    };
    let c_tmp_token = c_tmp_token.clone();
    let fused_node = module.alloc_node(Node { bindings, kind, span: n1.span });

    let nodes = &mut module.region_mut(rid).nodes;
    nodes[i] = fused_node;
    nodes.remove(i + 1);

    // Recablear el token lineal de `R_tmp`: el token que salía del consumidor (`%st2`)
    // pasa a ser el token que entraba al productor (`%st0`), consumido exactamente una vez.
    let mut token_subst = HashMap::new();
    token_subst.insert(c_tmp_token, p_out_state);
    subst_region_tail(module, rid, i + 1, &token_subst);
    true
}

/// Sustituye variables en los nodos `start..` de una región (y sus subregiones) y en
/// su terminador, respetando el sombreado: una clave deja de sustituirse en cuanto un
/// nodo la vuelve a ligar.
fn subst_region_tail(
    module: &mut Module,
    rid: RegionId,
    start: usize,
    subst: &HashMap<String, Expr>,
) {
    let mut active = subst.clone();
    let nodes = module.region(rid).nodes.clone();
    for &nid in nodes.iter().skip(start) {
        if active.is_empty() {
            return;
        }
        let mut kind = module.node(nid).kind.clone();
        subst_kind_exprs(&mut kind, &active);
        let subs = child_regions(&kind);
        module.node_mut(nid).kind = kind;
        for sub in subs {
            subst_region_tail(module, sub, 0, &active);
        }
        for b in module.node(nid).bindings.clone() {
            active.remove(&b);
        }
    }
    if !active.is_empty() {
        let mut term = module.region(rid).term.clone();
        subst_terminator(&mut term, &active);
        module.region_mut(rid).term = term;
    }
}

/// Sustituye variables en todos los operandos de un nodo (sin entrar en subregiones).
fn subst_kind_exprs(kind: &mut NodeKind, subst: &HashMap<String, Expr>) {
    let s = |e: &mut Expr| subst_expr(e, subst);
    match kind {
        NodeKind::Const { .. } => {}
        NodeKind::Alt { select, .. } => {
            for (c, _) in select.iter_mut().flat_map(|s| &mut s.arms) {
                subst_bool(c, subst);
            }
        }
        NodeKind::Variant { arms, .. } => {
            for (c, _) in arms.iter_mut() {
                subst_bool(c, subst);
            }
        }
        NodeKind::PrimOp { args, .. }
        | NodeKind::Io { args, .. } => args.iter_mut().for_each(s),
        NodeKind::ForeignCall { args, lend, .. } | NodeKind::Call { args, lend, .. } => args.iter_mut().chain(lend).for_each(s),
        NodeKind::FieldGet { base, .. } => s(base),
        NodeKind::SliceLen { slice } => s(slice),
        NodeKind::SliceSub { slice, at, len } => {
            for e in [slice, at, len] {
                subst_expr(e, subst);
            }
        }
        NodeKind::Cast { value, .. } => s(value),
        NodeKind::Load {
            slice,
            index,
            state,
            ..
        } => {
            for e in [slice, index, state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::Store {
            slice,
            index,
            value,
            state,
            ..
        } => {
            for e in [slice, index, value, state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::RegionAlloc { len, .. } => s(len),
        NodeKind::RegionEscape {
            state, world_state, ..
        } => {
            subst_expr(state, subst);
            subst_expr(world_state, subst);
        }
        NodeKind::RegionSplit { slice, at, state, .. } => {
            for e in [slice, at, state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::RegionFreeze { slice, state, .. } | NodeKind::RegionView { slice, state, .. } => {
            subst_expr(slice, subst);
            subst_expr(state, subst);
        }
        NodeKind::RegionUnview { state, .. } => subst_expr(state, subst),
        NodeKind::RegionBytes { .. } => {}
        NodeKind::RegionJoin {
            left_state,
            right_state,
            ..
        } => {
            subst_expr(left_state, subst);
            subst_expr(right_state, subst);
        }
        NodeKind::AtomicRmw {
            slice,
            index,
            value,
            state,
            ..
        } => {
            for e in [slice, index, value, state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::AtomicCas {
            slice,
            index,
            expected,
            new,
            state,
            ..
        } => {
            for e in [slice, index, expected, new, state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::Gamma { cond, .. } => s(cond),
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
            for e in [in_slice, in_state, out_slice, out_state] {
                subst_expr(e, subst);
            }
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
            for e in [in_slice, in_state, out_slice, out_state, init] {
                subst_expr(e, subst);
            }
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
            for e in [in_slice, in_state, out_slice, out_state] {
                subst_expr(e, subst);
            }
            if let Some(e) = spans {
                subst_expr(e, subst);
            }
            if let Some((l, _)) = segment {
                subst_expr(l, subst);
            }
            for e in inits {
                subst_expr(e, subst);
            }
        }
        NodeKind::ParFor {
            out_slice,
            out_state,
            ..
        } => {
            for e in [out_slice, out_state] {
                subst_expr(e, subst);
            }
        }
        NodeKind::Fold {
            start, end, init, lend, ..
        } => {
            for e in [start, end, init].into_iter().chain(lend) {
                subst_expr(e, subst);
            }
        }
        NodeKind::ParBlocks { count, outs, .. } => {
            subst_expr(count, subst);
            for o in outs {
                for e in [&mut o.slice, &mut o.state, &mut o.size] {
                    subst_expr(e, subst);
                }
            }
        }
        NodeKind::ThetaWhile { max, inits, .. } => {
            subst_expr(max, subst);
            for e in inits {
                subst_expr(e, subst);
            }
        }
        NodeKind::Contract { pred, .. } => subst_pred(pred, subst),
    }
}

fn subst_pred(pred: &mut PredExpr, subst: &HashMap<String, Expr>) {
    match pred {
        PredExpr::ForAll {
            var,
            start,
            end,
            body,
        } => {
            subst_expr(start, subst);
            subst_expr(end, subst);
            let mut inner = subst.clone();
            inner.remove(var);
            subst_bool(body, &inner);
        }
        PredExpr::Bool(b) => subst_bool(b, subst),
    }
}

fn subst_bool(b: &mut BoolExpr, subst: &HashMap<String, Expr>) {
    match b {
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
            subst_bool(l, subst);
            subst_bool(r, subst);
        }
        BoolExpr::Not(x) => subst_bool(x, subst),
        BoolExpr::Cmp { left, right, .. } => {
            subst_expr(left, subst);
            subst_expr(right, subst);
        }
        BoolExpr::Prim { args, .. } => args.iter_mut().for_each(|a| subst_expr(a, subst)),
    }
}

fn subst_terminator(term: &mut Terminator, subst: &HashMap<String, Expr>) {
    match term {
        Terminator::Return(es) => es.iter_mut().for_each(|e| subst_expr(e, subst)),
        Terminator::Yield(items) => items.iter_mut().for_each(|(_, e)| subst_expr(e, subst)),
    }
}

fn subst_expr(expr: &mut Expr, subst: &HashMap<String, Expr>) {
    match expr {
        Expr::Var(name) => {
            if let Some(rep) = subst.get(name) {
                *expr = rep.clone();
            }
        }
        Expr::Index(b, i) => {
            subst_expr(b, subst);
            subst_expr(i, subst);
        }
        Expr::Field(b, _) => subst_expr(b, subst),
        Expr::Lit(_, _) => {}
    }
}

// ---------------------------------------------------------------------------
// 2. Simplificación algebraica
// ---------------------------------------------------------------------------

/// Simplificación algebraica direccional respetando contratos numéricos:
/// solo reescribe `x * 1.0 -> x` y `x + 0.0 -> x` bajo `reassoc`/`approx`
/// (en `ieee754` estricto `-0.0 + 0.0` difiere de `-0.0`). El resultado conserva
/// el ancho y la semántica numérica originales de la operación.
fn simplify_region_algebraic(module: &mut Module, rid: RegionId, stats: &mut OptStats) {
    for i in 0..module.region(rid).nodes.len() {
        let nid = module.region(rid).nodes[i];
        for sub in child_regions(&module.node(nid).kind) {
            simplify_region_algebraic(module, sub, stats);
        }
        let NodeKind::PrimOp {
            name,
            sem: Some(OpSem::Float(fsem @ (FloatSem::Reassoc { .. } | FloatSem::Approx { .. }))),
            args,
        } = &module.node(nid).kind
        else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let width = match name.split('.').next() {
            Some("f64") => FloatWidth::F64,
            Some("f32") => FloatWidth::F32,
            _ => continue,
        };
        let op = name.split('.').nth(1).unwrap_or("");
        let is_identity =
            |e: &Expr, v: f64| matches!(e, Expr::Lit(Literal::Float(x), _) if *x == v);
        let neutral = match op {
            "mul" => 1.0,
            "add" => 0.0,
            _ => continue,
        };
        if is_identity(&args[1], neutral) {
            module.node_mut(nid).kind = NodeKind::Cast {
                target_ty: TypeExpr::Float { width, sem: *fsem },
                value: args[0].clone(),
            };
            stats.algebraic_rewrites += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Eliminación de subexpresiones comunes
// ---------------------------------------------------------------------------

/// Nodos que dan siempre el mismo valor con los mismos operandos: constantes,
/// `slice.len`, `field.get`, `cast` y operaciones primitivas sin lecturas indexadas (una
/// lectura de memoria puede ver una escritura entre medias). Las que pueden atrapar
/// también: si la primera no atrapó, la segunda, igual, tampoco.
fn is_cse_candidate(kind: &NodeKind) -> bool {
    let mut indexes = false;
    for_each_expr_in_kind(kind, &mut |e| indexes |= e.has_index());
    !indexes
        && matches!(
            kind,
            NodeKind::Const { .. }
                | NodeKind::SliceLen { .. }
                | NodeKind::FieldGet { .. }
                | NodeKind::Cast { .. }
                | NodeKind::PrimOp { .. }
        )
}

/// Clave exacta de un nodo candidato: dos nodos con la misma clave dan el mismo valor.
/// Los flotantes van por sus bits (`-0.0` y `0.0` no son lo mismo, aunque `==` diga que
/// sí) y los tipos y semánticas por su forma impresa. Mucho más barata que imprimir el
/// nodo entero, que hacía la pasada un 19–38 % del tiempo de `osirc` sin encontrar nada.
fn cse_key(kind: &NodeKind, out: &mut String) {
    use std::fmt::Write as _;
    fn lit(l: &Literal, out: &mut String) {
        let _ = match l {
            Literal::Bool(b) => write!(out, "b{}", u8::from(*b)),
            Literal::UInt(u) => write!(out, "u{u}"),
            Literal::Float(f) => write!(out, "f{:x}", f.to_bits()),
        };
    }
    fn expr(e: &Expr, out: &mut String) {
        match e {
            Expr::Var(n) => {
                out.push('v');
                out.push_str(n);
            }
            Expr::Lit(l, t) => {
                out.push('l');
                lit(l, out);
                if let Some(t) = t {
                    let _ = write!(out, ":{t:?}");
                }
            }
            Expr::Field(b, f) => {
                out.push('.');
                expr(b, out);
                out.push('.');
                out.push_str(f);
            }
            Expr::Index(b, i) => {
                out.push('[');
                expr(b, out);
                out.push(',');
                expr(i, out);
            }
        }
        out.push(';');
    }
    match kind {
        NodeKind::Const { lit: l, ty } => {
            out.push('c');
            lit(l, out);
            let _ = write!(out, ":{ty:?}");
        }
        NodeKind::SliceLen { slice } => {
            out.push('n');
            expr(slice, out);
        }
        NodeKind::FieldGet { base, field } => {
            out.push('g');
            expr(base, out);
            out.push_str(field);
        }
        NodeKind::Cast { target_ty, value } => {
            let _ = write!(out, "k{target_ty:?};");
            expr(value, out);
        }
        NodeKind::PrimOp { name, sem, args } => {
            out.push('p');
            out.push_str(name);
            let _ = match sem {
                None => Ok(()),
                Some(OpSem::Int(IntSem::Wrap)) => write!(out, "<w>"),
                Some(OpSem::Int(IntSem::Trap)) => write!(out, "<t>"),
                Some(OpSem::Int(IntSem::Sat)) => write!(out, "<s>"),
                Some(OpSem::Float(FloatSem::Ieee754)) => write!(out, "<i>"),
                Some(OpSem::Float(FloatSem::Reassoc { ulp })) => write!(out, "<r{ulp}>"),
                Some(OpSem::Float(FloatSem::Approx { eps })) => write!(out, "<a{:x}>", eps.to_bits()),
            };
            out.push('(');
            for a in args {
                expr(a, out);
            }
        }
        _ => out.push('?'),
    }
}

/// CSE dentro de cada región (y por separado en cada subregión): un nodo candidato de un
/// solo valor igual a otro anterior de la misma región se quita, y sus usos (en los
/// nodos siguientes, sus subregiones y el terminador) pasan al anterior. No se quitan
/// los valores que nombra una pista: la pista quedaría colgando.
///
/// Un nombre se liga una sola vez por región (E103) y, dentro de la región, nombra ese
/// valor en todos sus nodos (también si fuera hay otro igual): el verificador ordena los
/// nodos por sus dependencias. Así una clave nombra siempre los mismos valores.
///
/// Tiempo lineal: los renombres se aplican en la misma pasada (un primer intento
/// sustituía en el resto de la región a cada acierto: cuadrático).
fn eliminate_common_subexpressions(module: &mut Module, rid: RegionId, stats: &mut OptStats) {
    for nid in module.region(rid).nodes.clone() {
        for sub in child_regions(&module.node(nid).kind) {
            eliminate_common_subexpressions(module, sub, stats);
        }
    }
    let mut hinted = Vec::new();
    hint_vars(module, rid, &mut hinted);
    let hinted: HashSet<String> = hinted.into_iter().collect();
    let nodes = module.region(rid).nodes.clone();
    // Clave → nombre del valor; valores quitados → el que los sustituye.
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut rename: HashMap<String, Expr> = HashMap::new();
    let mut keep = Vec::with_capacity(nodes.len());
    let mut key = String::new();
    for &nid in &nodes {
        if !rename.is_empty() {
            let mut kind = module.node(nid).kind.clone();
            subst_kind_exprs(&mut kind, &rename);
            for sub in child_regions(&kind) {
                let used = count_var_uses(module, sub);
                let local: HashMap<String, Expr> =
                    rename.iter().filter(|(k, _)| used.contains_key(*k)).map(|(k, v)| (k.clone(), v.clone())).collect();
                if !local.is_empty() {
                    subst_region_tail(module, sub, 0, &local);
                }
            }
            module.node_mut(nid).kind = kind;
        }
        let node = module.node(nid);
        if node.bindings.len() != 1 || !is_cse_candidate(&node.kind) {
            keep.push(nid);
            continue;
        }
        key.clear();
        cse_key(&node.kind, &mut key);
        let name = &node.bindings[0];
        match seen.get(&key) {
            Some(orig) if !hinted.contains(name) => {
                rename.insert(name.clone(), Expr::Var(orig.clone()));
                stats.common_subexpressions += 1;
            }
            Some(_) => keep.push(nid),
            None => {
                seen.insert(key.clone(), name.clone());
                keep.push(nid);
            }
        }
    }
    if !rename.is_empty() {
        let mut term = module.region(rid).term.clone();
        subst_terminator(&mut term, &rename);
        module.region_mut(rid).term = term;
    }
    module.region_mut(rid).nodes = keep;
}

// ---------------------------------------------------------------------------
// 4. Eliminación de nodos muertos
// ---------------------------------------------------------------------------

/// Variables que nombran las pistas de una región y de sus subregiones.
fn hint_vars(module: &Module, rid: RegionId, out: &mut Vec<String>) {
    let reg = module.region(rid);
    for h in &reg.hints {
        if let Hint::TypicalRange { expr, .. } | Hint::Volume { expr, .. } | Hint::Likely { expr, .. } = h {
            collect_expr_vars(expr, out);
        }
    }
    for &nid in &reg.nodes {
        for sub in child_regions(&module.node(nid).kind) {
            hint_vars(module, sub, out);
        }
    }
}

/// Eliminación de nodos puros muertos (sin efectos ni usos) en la región de nivel
/// superior. Los usos se recogen de **todos** los operandos (incluidos `store`,
/// `load`, predicados de contratos y subregiones anidadas).
fn eliminate_dead_nodes(module: &mut Module, rid: RegionId, stats: &mut OptStats) {
    let reg = module.region(rid);
    let mut used: HashSet<String> = HashSet::new();
    let mut vars = Vec::new();
    for e in terminator_exprs(&reg.term) {
        collect_expr_vars(e, &mut vars);
    }
    // Las pistas de tamaño cuentan como uso: sin el valor, la pista quedaría colgando
    // (E505) y el planificador perdería la volumetría (CPU frente a GPU, versiones por
    // tamaño). Un `slice.len` no cuesta nada.
    hint_vars(module, rid, &mut vars);
    used.extend(vars.drain(..));

    // Quien convierte el código de error de un `io.*` se queda aunque nadie mire el
    // resultado: sin ese uso, el módulo ya no pasaría la verificación (E601).
    let errores: HashSet<&String> = (reg.nodes.iter().map(|&nid| module.node(nid)))
        .filter_map(|n| if let NodeKind::Io { op, .. } = &n.kind { n.bindings.get(op.err_index()) } else { None })
        .collect();
    let mut live_rev = Vec::new();
    for &nid in reg.nodes.iter().rev() {
        let node = module.node(nid);
        for_each_expr_in_kind(&node.kind, &mut |e| collect_expr_vars(e, &mut vars));
        let needed = !node.kind.is_removable() || node.bindings.iter().any(|b| used.contains(b)) || vars.iter().any(|v| errores.contains(v));
        if needed {
            for sub in child_regions(&node.kind) {
                used.extend(count_var_uses(module, sub).into_keys());
            }
            used.extend(vars.drain(..));
            live_rev.push(nid);
        } else {
            vars.clear();
            stats.dead_nodes_removed += 1;
        }
    }
    live_rev.reverse();
    module.region_mut(rid).nodes = live_rev;
}
