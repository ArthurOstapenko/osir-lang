//! Fusión general productor-consumidor de `par_for` sobre buffers locales en RVSDG.
//!
//! Elimina buffers intermedios (`region.alloc` + `par_for` + opcional `region.freeze`)
//! cuando un único consumidor posterior (`par_for`, `par_map` o `par_map_reduce`) lee
//! ese buffer exclusivamente mediante accesos indexados `tmp[idx]` — incluso dentro de
//! `fold` o `gamma` (p. ej. `SwiGLU → e16_entrada`, `RMSNorm → e16_entrada`, `RMSNorm → GEMM`
//! o cadenas residuales) — sin reconocer nombres de funciones ni modelos y conservando
//! bit a bit el contrato IEEE / `reassoc` / `approx` del programa original.

use super::*;

/// Política de fusión de `par_for` productor-consumidor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusionMode {
    /// Sin fusión de `par_for`.
    None,
    /// Solo fusión 1:1 en el mismo índice (`tmp[j]` con `len(tmp) == len(out)`):
    /// cero aritmética extra, elimina un recorrido completo y el buffer local.
    Exact1to1,
    /// Fusión con rematerialización acotada en accesos indexados generales (incluso
    /// dentro de `fold` o con varias lecturas por elemento, p. ej. `SwiGLU → e16` o
    /// `RMSNorm → GEMM`). Conserva exactamente los bits y las comprobaciones de límites.
    /// Con `preserve_gemm = true`, evita rematerializar dentro de una contracción 2D
    /// `fold<+>` reconocible por `auto_gemm` (para no destruir microkernels SME/NEON ni
    /// repetir el productor `N` veces).
    Rematerialize {
        max_producer_nodes: usize,
        max_reads: usize,
        preserve_gemm: bool,
    },
}

impl FusionMode {
    /// Fusión 1:1 más rematerialización acotada que respeta contracciones 2D GEMM.
    pub fn safe_rematerialize() -> Self {
        Self::Rematerialize {
            max_producer_nodes: 32,
            max_reads: 16,
            preserve_gemm: true,
        }
    }
}

impl Default for FusionMode {
    fn default() -> Self {
        Self::Rematerialize {
            max_producer_nodes: 32,
            max_reads: 16,
            preserve_gemm: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FusionReport {
    pub par_fors_fused: usize,
    pub buffers_eliminated: usize,
    pub reads_inlined: usize,
    pub details: Vec<String>,
}

/// Aplica fusión productor-consumidor de `par_for` en todas las funciones del módulo
/// hasta alcanzar punto fijo.
pub fn fuse_module(module: &mut Module, mode: FusionMode) -> FusionReport {
    let mut report = FusionReport::default();
    if mode == FusionMode::None {
        return report;
    }
    let fn_info: Vec<(String, RegionId, Vec<WhereClause>)> = module
        .functions
        .iter()
        .filter(|f| !module.schedules.contains_key(&f.name) && !module.memoized.contains_key(&f.name))
        .map(|f| (f.name.clone(), f.body, f.where_clauses.clone()))
        .collect();
    for (fn_name, rid, where_clauses) in fn_info {
        let facts = RegionFacts::from_where(&where_clauses);
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 16 {
            changed = false;
            rounds += 1;
            let len = module.region(rid).nodes.len();
            for alloc_idx in 0..len {
                if let Some((buf_name, reads)) =
                    try_fuse_from_alloc(module, &fn_name, rid, alloc_idx, &facts, mode)
                {
                    report.par_fors_fused += 1;
                    report.buffers_eliminated += 1;
                    report.reads_inlined += reads;
                    report.details.push(format!(
                        "{fn_name}: fused par_for producer `{buf_name}` ({reads} read site{})",
                        if reads == 1 { "" } else { "s" }
                    ));
                    changed = true;
                    break;
                }
            }
        }
    }
    report
}

/// Comprueba que una región productora es pura, sin bucles ni efectos y con
/// tamaño dentro del presupuesto.
fn producer_is_pure(module: &Module, rid: RegionId, max_nodes: usize, allow_calls: bool) -> bool {
    let reg = module.region(rid);
    if !reg.hints.is_empty() || reg.nodes.len() > max_nodes {
        return false;
    }
    for &nid in &reg.nodes {
        let kind = &module.node(nid).kind;
        let ok = match kind {
            NodeKind::Const { .. }
            | NodeKind::PrimOp { .. }
            | NodeKind::Cast { .. }
            | NodeKind::FieldGet { .. }
            | NodeKind::SliceLen { .. } => true,
            NodeKind::Call { callee, region_args, lend, .. } => {
                allow_calls
                    && region_args.is_empty()
                    && lend.is_empty()
                    && module
                        .find_function(callee)
                        .is_some_and(|f| producer_is_pure(module, f.body, max_nodes, false))
            }
            NodeKind::Gamma { then_region, else_region, .. } => {
                producer_is_pure(module, *then_region, max_nodes, allow_calls)
                    && producer_is_pure(module, *else_region, max_nodes, allow_calls)
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    matches!(&reg.term, Terminator::Yield(items) if items.len() == 1)
}

/// Cuenta todas las apariciones de `var` dentro de una región (y subregiones),
/// distinguiendo lecturas directas `Expr::Index(Var(var), idx)` de cualquier otro uso.
pub(super) fn analyze_slice_uses(
    module: &Module,
    rid: RegionId,
    var: &str,
) -> (usize, usize, Vec<Expr>) {
    let mut direct_reads = 0usize;
    let mut other_uses = 0usize;
    let mut indices = Vec::new();

    fn walk_expr(
        e: &Expr,
        var: &str,
        direct: &mut usize,
        other: &mut usize,
        indices: &mut Vec<Expr>,
    ) {
        match e {
            Expr::Index(base, idx) => {
                if matches!(base.as_ref(), Expr::Var(v) if v == var) {
                    *direct += 1;
                    indices.push((**idx).clone());
                } else {
                    walk_expr(base, var, direct, other, indices);
                }
                walk_expr(idx, var, direct, other, indices);
            }
            Expr::Var(v) if v == var => {
                *other += 1;
            }
            Expr::Field(b, _) => walk_expr(b, var, direct, other, indices),
            Expr::Var(_) | Expr::Lit(_, _) => {}
        }
    }

    fn walk_region(
        module: &Module,
        rid: RegionId,
        var: &str,
        direct: &mut usize,
        other: &mut usize,
        indices: &mut Vec<Expr>,
    ) {
        let reg = module.region(rid);
        for &nid in &reg.nodes {
            let kind = &module.node(nid).kind;
            for_each_expr_in_kind(kind, &mut |e| walk_expr(e, var, direct, other, indices));
            for sub in child_regions(kind) {
                walk_region(module, sub, var, direct, other, indices);
            }
        }
        for e in terminator_exprs(&reg.term) {
            walk_expr(e, var, direct, other, indices);
        }
    }

    walk_region(module, rid, var, &mut direct_reads, &mut other_uses, &mut indices);
    (direct_reads, other_uses, indices)
}

/// Revisa que ninguna escritura intermedia en `nodes[start..end]` toque las regiones
/// que lee el cuerpo del productor (al ser todas `shr` de fuera o congeladas antes,
/// basta comprobar que ningún slice leído por el productor se modifica entre productor y consumidor).
fn producer_read_slices(module: &Module, rid: RegionId) -> HashSet<String> {
    let mut out = HashSet::new();
    fn walk_e(e: &Expr, out: &mut HashSet<String>) {
        match e {
            Expr::Index(b, i) => {
                if let Expr::Var(s) = b.as_ref() {
                    out.insert(s.clone());
                }
                walk_e(b, out);
                walk_e(i, out);
            }
            Expr::Field(b, _) => walk_e(b, out),
            _ => {}
        }
    }
    fn walk_r(module: &Module, rid: RegionId, out: &mut HashSet<String>) {
        let reg = module.region(rid);
        for &nid in &reg.nodes {
            let k = &module.node(nid).kind;
            for_each_expr_in_kind(k, &mut |e| walk_e(e, out));
            for sub in child_regions(k) {
                walk_r(module, sub, out);
            }
        }
        for e in terminator_exprs(&reg.term) {
            walk_e(e, out);
        }
    }
    walk_r(module, rid, &mut out);
    out
}

/// Si un nodo escribe en alguno de los slices de `slices`.
fn node_writes_any(kind: &NodeKind, slices: &HashSet<String>) -> bool {
    let hits = |e: &Expr| matches!(e, Expr::Var(v) if slices.contains(v));
    match kind {
        NodeKind::Store { slice, .. }
        | NodeKind::AtomicRmw { slice, .. }
        | NodeKind::AtomicCas { slice, .. } => hits(slice),
        NodeKind::ParFor { out_slice, .. }
        | NodeKind::ParMap { out_slice, .. }
        | NodeKind::ParMapReduce { out_slice, .. }
        | NodeKind::ParCompact { out_slice, .. }
        | NodeKind::ThetaSeq { out_slice, .. } => hits(out_slice),
        NodeKind::ParBlocks { outs, .. } => outs.iter().any(|o| hits(&o.slice)),
        NodeKind::Call { args, .. } | NodeKind::ForeignCall { args, .. } => args.iter().any(hits),
        _ => false,
    }
}

/// Comprueba si la longitud `alloc_len` coincide con la longitud del slice de salida `out_var`.
fn same_length(
    module: &Module,
    rid: RegionId,
    alloc_len: &Expr,
    out_var: &str,
    facts: &RegionFacts,
) -> bool {
    // Caso 1: `out_var` procede de otro `region.alloc` con exactamente la misma expresión `len`.
    for &nid in &module.region(rid).nodes {
        let n = module.node(nid);
        if n.bindings.first().is_some_and(|b| b == out_var)
            && let NodeKind::RegionAlloc { len, .. } = &n.kind
            && len == alloc_len
        {
            return true;
        }
    }
    // Caso 2: `alloc_len` es `%n = slice.len(s)` con `s == out_var` o `len(s) == len(out_var)`.
    let Expr::Var(len_var) = alloc_len else {
        return false;
    };
    for &nid in &module.region(rid).nodes {
        let n = module.node(nid);
        if n.bindings.first().is_some_and(|b| b == len_var)
            && let NodeKind::SliceLen { slice: Expr::Var(s) } = &n.kind
            && (s == out_var || facts.has_len_eq(s, out_var))
        {
            return true;
        }
    }
    false
}

/// Comprueba si un `par_for` productor usa un slice de entrada con longitud igual a `alloc_len`
/// en `idx_var` (lo cual garantiza que cualquier `idx >= len(tmp)` seguirá atrapando en el slice
/// de entrada al inlinear el productor).
fn producer_preserves_bounds(
    module: &Module,
    rid: RegionId,
    prod_body: RegionId,
    prod_idx: &str,
    alloc_len: &Expr,
    facts: &RegionFacts,
) -> bool {
    let mut direct_slices = HashSet::new();
    fn walk_e(e: &Expr, idx_var: &str, out: &mut HashSet<String>) {
        match e {
            Expr::Index(b, i) => {
                if let (Expr::Var(s), Expr::Var(iv)) = (b.as_ref(), i.as_ref())
                    && iv == idx_var
                {
                    out.insert(s.clone());
                }
                walk_e(b, idx_var, out);
                walk_e(i, idx_var, out);
            }
            Expr::Field(b, _) => walk_e(b, idx_var, out),
            _ => {}
        }
    }
    fn walk_r(module: &Module, rid: RegionId, idx_var: &str, out: &mut HashSet<String>) {
        let reg = module.region(rid);
        for &nid in &reg.nodes {
            let k = &module.node(nid).kind;
            for_each_expr_in_kind(k, &mut |e| walk_e(e, idx_var, out));
            // No contar lecturas condicionales dentro de gamma para garantizar trampa incondicional.
        }
        for e in terminator_exprs(&reg.term) {
            walk_e(e, idx_var, out);
        }
    }
    walk_r(module, prod_body, prod_idx, &mut direct_slices);
    direct_slices
        .iter()
        .any(|s| same_length(module, rid, alloc_len, s, facts))
}

/// Intenta fusionar el buffer local creado en `nodes[alloc_idx]`.
fn try_fuse_from_alloc(
    module: &mut Module,
    fn_name: &str,
    rid: RegionId,
    alloc_idx: usize,
    facts: &RegionFacts,
    mode: FusionMode,
) -> Option<(String, usize)> {
    let nodes = module.region(rid).nodes.clone();
    let alloc_node = module.node(nodes[alloc_idx]).clone();
    let NodeKind::RegionAlloc {
        region: r_tmp,
        len: alloc_len,
        ..
    } = &alloc_node.kind
    else {
        return None;
    };
    let [tmp_name, s0_name] = alloc_node.bindings.as_slice() else {
        return None;
    };

    // Buscar el productor `par_for` inmediatamente siguiente (o saltando nodos puros que no tocan `tmp`).
    let prod_idx = (alloc_idx + 1..nodes.len()).find(|&k| {
        matches!(
            &module.node(nodes[k]).kind,
            NodeKind::ParFor { out_region, out_slice: Expr::Var(s), out_state: Expr::Var(st), .. }
            if out_region == r_tmp && s == tmp_name && st == s0_name
        )
    })?;
    let prod_node = module.node(nodes[prod_idx]).clone();
    let NodeKind::ParFor {
        idx_var: prod_iv,
        body: prod_body,
        ..
    } = &prod_node.kind
    else {
        return None;
    };
    let [s1_name] = prod_node.bindings.as_slice() else {
        return None;
    };

    let (max_nodes, max_reads) = match mode {
        FusionMode::None => return None,
        FusionMode::Exact1to1 => (32, 16),
        FusionMode::Rematerialize {
            max_producer_nodes,
            max_reads,
            ..
        } => (max_producer_nodes, max_reads),
    };
    if !producer_is_pure(module, *prod_body, max_nodes, true) {
        return None;
    }

    // Buscar opcional `region.freeze<R_tmp -> R_z>(tmp, s1)`.
    let freeze_idx = (prod_idx + 1..nodes.len()).find(|&k| {
        matches!(
            &module.node(nodes[k]).kind,
            NodeKind::RegionFreeze { region, slice: Expr::Var(s), state: Expr::Var(st), .. }
            if region == r_tmp && s == tmp_name && st == s1_name
        )
    });

    let fi = freeze_idx?;
    let fn_node = module.node(nodes[fi]).clone();
    let NodeKind::RegionFreeze { frozen, .. } = &fn_node.kind else {
        return None;
    };
    let [z_name, z0_name] = fn_node.bindings.as_slice() else {
        return None;
    };
    let (read_slice_name, read_region_name, read_token_name, after_prod) =
        (z_name.clone(), frozen.clone(), z0_name.clone(), fi + 1);

    // Comprobar que `tmp_name` solo se usa en el productor y en el freeze (2 usos).
    let total_uses = count_var_uses(module, rid);
    if total_uses.get(tmp_name).copied().unwrap_or(0) != 2 {
        return None;
    }

    // Buscar el único consumidor de `read_slice_name` tras `freeze`.
    let mut consumer_idx: Option<usize> = None;
    let mut total_direct = 0usize;
    let mut all_indices = Vec::new();
    for (k, &nid) in nodes.iter().enumerate().skip(after_prod) {
        let kind = &module.node(nid).kind;
        let mut d = 0usize;
        let mut o = 0usize;
        let mut idxs = Vec::new();
        for_each_expr_in_kind(kind, &mut |e| {
            let mut vars = Vec::new();
            collect_expr_vars(e, &mut vars);
            if vars.iter().any(|v| v == &read_slice_name) {
                o += 1;
            }
        });
        for sub in child_regions(kind) {
            let (sd, so, sidxs) = analyze_slice_uses(module, sub, &read_slice_name);
            d += sd;
            o += so;
            idxs.extend(sidxs);
        }
        if d > 0 || o > 0 {
            if o > 0 || consumer_idx.is_some() {
                return None;
            }
            consumer_idx = Some(k);
            total_direct = d;
            all_indices = idxs;
        }
    }
    let cons_idx = consumer_idx?;
    // `read_slice_name` no puede aparecer en el terminador de la función.
    if terminator_exprs(&module.region(rid).term).into_iter().any(|e| {
        let mut vars = Vec::new();
        collect_expr_vars(e, &mut vars);
        vars.iter().any(|v| v == &read_slice_name)
    }) {
        return None;
    }
    if total_direct == 0 || total_direct > max_reads {
        return None;
    }

    // El consumidor debe ser un `par_for` (el caso general CPU + GPU).
    let cons_node = module.node(nodes[cons_idx]).clone();
    let NodeKind::ParFor {
        out_slice: Expr::Var(cons_out),
        idx_var: cons_iv,
        body: cons_body,
        ..
    } = &cons_node.kind
    else {
        return None;
    };

    // Verificar que ningún slice leído por el productor se modifica entre `prod_idx` y `cons_idx`
    // (ni es el propio `cons_out` del consumidor).
    let prod_reads = producer_read_slices(module, *prod_body);
    if prod_reads.contains(cons_out) {
        return None;
    }
    for &nid in &nodes[prod_idx + 1..cons_idx] {
        if node_writes_any(&module.node(nid).kind, &prod_reads) {
            return None;
        }
    }

    // Verificar modo 1:1 vs Rematerialize y preservación de límites.
    // En 1:1 todas las lecturas están en el mismo índice `cons_iv` (se comparten mediante
    // CSE local en la región consumidora, con cero aritmética repetida) y el productor
    // conserva exactamente los límites de `alloc_len`.
    let all_same_iv = !all_indices.is_empty()
        && all_indices
            .iter()
            .all(|e| matches!(e, Expr::Var(v) if v == cons_iv));
    let bounds_ok = same_length(module, rid, alloc_len, cons_out, facts)
        || producer_preserves_bounds(module, rid, *prod_body, prod_iv, alloc_len, facts);
    let is_1to1 = all_same_iv && bounds_ok;

    match mode {
        FusionMode::None => return None,
        FusionMode::Exact1to1 => {
            if !is_1to1 {
                return None;
            }
        }
        FusionMode::Rematerialize { preserve_gemm, .. } => {
            if !bounds_ok {
                return None;
            }
            if preserve_gemm
                && !is_1to1
                && consumer_is_gemm_contraction(module, *cons_body, cons_iv, &read_slice_name)
            {
                return None;
            }
        }
    }

    // Buscar el `region.escape(R_z -> world, z0, w)` que cierra el token congelado.
    let escape_idx = (after_prod..nodes.len()).find(|&k| {
        matches!(
            &module.node(nodes[k]).kind,
            NodeKind::RegionEscape { from_region, state: Expr::Var(st), .. }
            if from_region == &read_region_name && st == &read_token_name
        )
    })?;
    // Asegurar que `z0` solo se usa en ese `region.escape` (1 uso).
    if total_uses.get(&read_token_name).copied().unwrap_or(0) != 1 {
        return None;
    }

    // Higiene: recoger todos los nombres ya usados en la función para generar temporales frescos.
    let mut used_names = HashSet::new();
    collect_bound_names(module, rid, &mut used_names);
    if let Some(f) = module.find_function(fn_name) {
        for (p, _) in &f.params {
            used_names.insert(p.clone());
        }
    }

    // Inlinear el cuerpo del productor en cada lectura `read_slice_name[idx]` dentro de `cons_body`
    // compartiendo el cálculo cuando el mismo índice aparece varias veces en la misma región.
    let mut counter = 0usize;
    let mut memo = Vec::new();
    let new_cons_body = inline_reads_in_region(
        module,
        *cons_body,
        &read_slice_name,
        *prod_body,
        prod_iv,
        &mut used_names,
        &mut counter,
        &mut memo,
    )?;
    if counter != total_direct {
        return None;
    }

    // Actualizar el cuerpo del consumidor.
    if let NodeKind::ParFor { body, .. } = &mut module.node_mut(nodes[cons_idx]).kind {
        *body = new_cons_body;
    }

    // Extraer la cadena de mundo de `region.escape(R_z -> world, z0, w_in)` para eliminar
    // por completo el `region.alloc`, el productor, el `region.freeze` y el `region.escape`.
    let escape_node = module.node(nodes[escape_idx]).clone();
    let w_out = escape_node.bindings.first()?.clone();
    let NodeKind::RegionEscape { world_state: w_in, .. } = escape_node.kind else {
        return None;
    };

    // Eliminar los 4 nodos obsoletos en orden descendente de índice.
    let mut to_remove = vec![alloc_idx, prod_idx, freeze_idx.unwrap(), escape_idx];
    to_remove.sort_unstable();
    to_remove.dedup();
    let reg_nodes = &mut module.region_mut(rid).nodes;
    for idx in to_remove.into_iter().rev() {
        reg_nodes.remove(idx);
    }

    // Re-cablear cualquier uso posterior de `w_out` a `w_in` en la región y su terminador.
    let mut w_subst = HashMap::new();
    w_subst.insert(w_out, w_in);
    subst_region_deep(module, rid, &w_subst);

    Some((tmp_name.clone(), counter))
}

fn subst_region_deep(module: &mut Module, rid: RegionId, subst: &HashMap<String, Expr>) {
    let nodes = module.region(rid).nodes.clone();
    for nid in nodes {
        let sub_regs = {
            let k = &mut module.node_mut(nid).kind;
            subst_kind_exprs(k, subst);
            child_regions(k)
        };
        for sub in sub_regs {
            subst_region_deep(module, sub, subst);
        }
    }
    subst_terminator(&mut module.region_mut(rid).term, subst);
}

fn fresh_name(used: &mut HashSet<String>, base: &str, counter: &mut usize) -> String {
    let clean = base.trim_start_matches('%');
    loop {
        let cand = format!("%pf_{}_{clean}", *counter);
        *counter += 1;
        if used.insert(cand.clone()) {
            return cand;
        }
    }
}

/// Clona una región productora sustituyendo `prod_iv := idx_expr` y renombrando todas
/// sus ligaduras locales de forma higiénica. Devuelve `(nodos_clonados, expr_yield)`.
fn clone_producer_at(
    module: &mut Module,
    prod_body: RegionId,
    prod_iv: &str,
    idx_expr: &Expr,
    used: &mut HashSet<String>,
    counter: &mut usize,
) -> Option<(Vec<NodeId>, Expr)> {
    let mut subst = HashMap::new();
    subst.insert(prod_iv.to_string(), idx_expr.clone());
    clone_region_nodes(module, prod_body, &mut subst, used, counter)
}

fn clone_region_nodes(
    module: &mut Module,
    rid: RegionId,
    subst: &mut HashMap<String, Expr>,
    used: &mut HashSet<String>,
    counter: &mut usize,
) -> Option<(Vec<NodeId>, Expr)> {
    let reg = module.region(rid).clone();
    let mut out_nodes = Vec::with_capacity(reg.nodes.len());
    for nid in reg.nodes {
        let mut node = module.node(nid).clone();
        subst_kind_exprs(&mut node.kind, subst);
        if let NodeKind::Gamma {
            then_region,
            else_region,
            ..
        } = &mut node.kind
        {
            for branch in [then_region, else_region] {
                let mut b_subst = subst.clone();
                let (bnodes, byield) =
                    clone_region_nodes(module, *branch, &mut b_subst, used, counter)?;
                let breg = Region {
                    nodes: bnodes,
                    hints: vec![],
                    term: Terminator::Yield(vec![(None, byield)]),
                    term_at: Default::default(),
                };
                *branch = module.alloc_region(breg);
            }
        }
        let mut new_bindings = Vec::with_capacity(node.bindings.len());
        for b in &node.bindings {
            let nb = fresh_name(used, b, counter);
            subst.insert(b.clone(), Expr::Var(nb.clone()));
            new_bindings.push(nb);
        }
        node.bindings = new_bindings;
        out_nodes.push(module.alloc_node(node));
    }
    let mut term = reg.term.clone();
    subst_terminator(&mut term, subst);
    let Terminator::Yield(mut items) = term else {
        return None;
    };
    if items.len() != 1 {
        return None;
    }
    Some((out_nodes, items.pop()?.1))
}

/// Recorre `rid` (y sus subregiones `fold`, `gamma`, `theta_while`, etc.) sustituyendo
/// cada `Expr::Index(Var(target_slice), idx)` por los nodos clonados del productor,
/// compartiendo el valor ya calculado si el mismo `idx` se lee más de una vez en la misma región.
#[allow(clippy::too_many_arguments)]
fn inline_reads_in_region(
    module: &mut Module,
    rid: RegionId,
    target_slice: &str,
    prod_body: RegionId,
    prod_iv: &str,
    used: &mut HashSet<String>,
    counter: &mut usize,
    memo: &mut Vec<(Expr, Expr)>,
) -> Option<RegionId> {
    let reg = module.region(rid).clone();
    let mut new_nodes = Vec::with_capacity(reg.nodes.len());
    let mut name_seq = *counter + 100;

    for nid in reg.nodes {
        let mut node = module.node(nid).clone();
        let mut prefix = Vec::new();

        // Primero reescribir expresiones del propio nodo.
        rewrite_kind_reads(
            module,
            &mut node.kind,
            target_slice,
            prod_body,
            prod_iv,
            used,
            &mut name_seq,
            counter,
            &mut prefix,
            memo,
        )?;

        // Después descender en subregiones (`Fold`, `Gamma`, `ThetaWhile`, etc.) con copia de `memo`
        // (lo ligado antes domina a las subregiones; lo ligado dentro no escapa).
        match &mut node.kind {
            NodeKind::Fold { body, .. }
            | NodeKind::ParFor { body, .. }
            | NodeKind::ParMap { body, .. }
            | NodeKind::ParMapReduce { body, .. }
            | NodeKind::ParCompact { body, .. }
            | NodeKind::ThetaSeq { body, .. }
            | NodeKind::ThetaWhile { body, .. }
            | NodeKind::ParBlocks { body, .. } => {
                let mut child_memo = memo.clone();
                *body = inline_reads_in_region(
                    module,
                    *body,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut child_memo,
                )?;
            }
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => {
                let mut m1 = memo.clone();
                *then_region = inline_reads_in_region(
                    module,
                    *then_region,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut m1,
                )?;
                let mut m2 = memo.clone();
                *else_region = inline_reads_in_region(
                    module,
                    *else_region,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut m2,
                )?;
            }
            NodeKind::Contract { fast, fallback, .. } => {
                let mut m1 = memo.clone();
                *fast = inline_reads_in_region(
                    module,
                    *fast,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut m1,
                )?;
                let mut m2 = memo.clone();
                *fallback = inline_reads_in_region(
                    module,
                    *fallback,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut m2,
                )?;
            }
            NodeKind::Alt { branches, .. } => {
                for b in branches {
                    let mut mb = memo.clone();
                    *b = inline_reads_in_region(
                        module,
                        *b,
                        target_slice,
                        prod_body,
                        prod_iv,
                        used,
                        counter,
                        &mut mb,
                    )?;
                }
            }
            NodeKind::Variant { arms, otherwise, .. } => {
                for (_, b) in arms {
                    let mut mb = memo.clone();
                    *b = inline_reads_in_region(
                        module,
                        *b,
                        target_slice,
                        prod_body,
                        prod_iv,
                        used,
                        counter,
                        &mut mb,
                    )?;
                }
                let mut mo = memo.clone();
                *otherwise = inline_reads_in_region(
                    module,
                    *otherwise,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    counter,
                    &mut mo,
                )?;
            }
            _ => {}
        }

        new_nodes.extend(prefix);
        new_nodes.push(module.alloc_node(node));
    }

    let mut term = reg.term.clone();
    let mut term_prefix = Vec::new();
    match &mut term {
        Terminator::Return(es) => {
            for e in es {
                rewrite_expr_reads(
                    module,
                    e,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    &mut name_seq,
                    counter,
                    &mut term_prefix,
                    memo,
                )?;
            }
        }
        Terminator::Yield(items) => {
            for (_, e) in items {
                rewrite_expr_reads(
                    module,
                    e,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    &mut name_seq,
                    counter,
                    &mut term_prefix,
                    memo,
                )?;
            }
        }
    }
    new_nodes.extend(term_prefix);

    Some(module.alloc_region(Region {
        nodes: new_nodes,
        hints: reg.hints,
        term,
        term_at: reg.term_at,
    }))
}

#[allow(clippy::too_many_arguments)]
fn rewrite_expr_reads(
    module: &mut Module,
    expr: &mut Expr,
    target_slice: &str,
    prod_body: RegionId,
    prod_iv: &str,
    used: &mut HashSet<String>,
    name_seq: &mut usize,
    counter: &mut usize,
    prefix: &mut Vec<NodeId>,
    memo: &mut Vec<(Expr, Expr)>,
) -> Option<()> {
    match expr {
        Expr::Index(base, idx) => {
            rewrite_expr_reads(
                module,
                idx,
                target_slice,
                prod_body,
                prod_iv,
                used,
                name_seq,
                counter,
                prefix,
                memo,
            )?;
            if matches!(base.as_ref(), Expr::Var(v) if v == target_slice) {
                if let Some((_, cached)) = memo.iter().find(|(k, _)| k == idx.as_ref()) {
                    *expr = cached.clone();
                    *counter += 1;
                } else {
                    let (cloned_nodes, val_expr) =
                        clone_producer_at(module, prod_body, prod_iv, idx, used, name_seq)?;
                    prefix.extend(cloned_nodes);
                    memo.push(((**idx).clone(), val_expr.clone()));
                    *expr = val_expr;
                    *counter += 1;
                }
            } else {
                rewrite_expr_reads(
                    module,
                    base,
                    target_slice,
                    prod_body,
                    prod_iv,
                    used,
                    name_seq,
                    counter,
                    prefix,
                    memo,
                )?;
            }
        }
        Expr::Field(base, _) => {
            rewrite_expr_reads(
                module,
                base,
                target_slice,
                prod_body,
                prod_iv,
                used,
                name_seq,
                counter,
                prefix,
                memo,
            )?;
        }
        Expr::Var(_) | Expr::Lit(_, _) => {}
    }
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn rewrite_kind_reads(
    module: &mut Module,
    kind: &mut NodeKind,
    target_slice: &str,
    prod_body: RegionId,
    prod_iv: &str,
    used: &mut HashSet<String>,
    name_seq: &mut usize,
    counter: &mut usize,
    prefix: &mut Vec<NodeId>,
    memo: &mut Vec<(Expr, Expr)>,
) -> Option<()> {
    let mut go = |e: &mut Expr| {
        rewrite_expr_reads(
            module,
            e,
            target_slice,
            prod_body,
            prod_iv,
            used,
            name_seq,
            counter,
            prefix,
            memo,
        )
    };
    match kind {
        NodeKind::PrimOp { args, .. }
        | NodeKind::Call { args, .. }
        | NodeKind::ForeignCall { args, .. }
        | NodeKind::Io { args, .. } => {
            for a in args {
                go(a)?;
            }
        }
        NodeKind::Cast { value, .. } => go(value)?,
        NodeKind::FieldGet { base, .. } => go(base)?,
        NodeKind::Gamma { cond, .. } => go(cond)?,
        NodeKind::Fold {
            start, end, init, ..
        } => {
            go(start)?;
            go(end)?;
            go(init)?;
        }
        NodeKind::ThetaWhile { max, inits, .. } => {
            go(max)?;
            for i in inits {
                go(i)?;
            }
        }
        NodeKind::Store { index, value, .. } => {
            go(index)?;
            go(value)?;
        }
        NodeKind::Load { index, .. } => go(index)?,
        _ => {}
    }
    Some(())
}

/// Detecta si el `par_for` consumidor tiene forma de contracción 2D (producto de matrices):
/// parte su índice `cons_iv` en coordenadas `(fila, columna)` (`div`/`rem` o `shr`/`and`)
/// y lee `read_slice` junto con al menos otro slice dentro de un `fold<+>`. Rematerializar
/// un productor dentro de ese `fold<+>` rompe `auto_gemm` y multiplica el trabajo del
/// productor por el número de columnas `N`.
fn consumer_is_gemm_contraction(
    module: &Module,
    cons_body: RegionId,
    cons_iv: &str,
    read_slice: &str,
) -> bool {
    let reg = module.region(cons_body);
    let mut has_row_div = false;
    let mut has_col_rem = false;
    let mut has_gemm_fold = false;
    for &nid in &reg.nodes {
        match &module.node(nid).kind {
            NodeKind::PrimOp { name, args, .. }
                if args.first().is_some_and(|e| matches!(e, Expr::Var(v) if v == cons_iv)) =>
            {
                if matches!(name.as_str(), "u64.div" | "u64.shr") {
                    has_row_div = true;
                }
                if matches!(name.as_str(), "u64.rem" | "u64.and") {
                    has_col_rem = true;
                }
            }
            NodeKind::Fold {
                op: ReduceOp::Add,
                body: fold_body,
                ..
            } => {
                let slices = producer_read_slices(module, *fold_body);
                if slices.contains(read_slice) && slices.len() >= 2 {
                    has_gemm_fold = true;
                }
            }
            _ => {}
        }
    }
    has_row_div && has_col_rem && has_gemm_fold
}
