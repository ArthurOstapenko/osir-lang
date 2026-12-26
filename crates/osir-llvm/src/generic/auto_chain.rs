//! Cadena «producto → filas → producto» sobre buffers locales, por bloques de filas: la
//! atención de un transformer escrita como una función (puntuaciones `s = q·kᵀ + sesgo`,
//! su máximo, sus exponenciales `e` y su suma por fila, y el contexto `e·v / suma`).
//!
//! Escrita así, cada paso lee y escribe `s` y `e` enteros (12·L² `f32`: 25 MB con
//! L = 723), y casi todo ese tiempo es memoria. Aquí cada unidad hace un bloque de `mc`
//! filas de una cabeza de principio a fin: el primer producto escribe sus filas en un
//! bloque propio (mc·L `f32`, que cabe en la L2), los pasos por fila lo recorren allí y el
//! segundo producto lo usa como A. B de los dos productos se empaqueta una sola vez.
//!
//! Cada paso se genera con el mismo código que si fuera solo (el mismo micronúcleo, los
//! mismos tramos de K, el mismo cuerpo de cada bucle por fila), así que el resultado es
//! el mismo bit a bit. Solo cambia dónde están `s` y `e`: los buffers grandes se ven, en
//! cada unidad, a través de un puntero desplazado al bloque. Eso es válido porque cada
//! paso solo toca las filas de la unidad, y se comprueba antes:
//!
//! - el primer producto escribe `s[(β·M + m)·N + n]` (dígitos `n`, `m` y como mucho un
//!   lote `β`);
//! - un paso por fila es un `par_for` sobre las filas `r` que lee los buffers grandes solo
//!   como `x[r·N + j]` dentro de un `fold` sobre `j` en `0..N`, o un `theta_seq` con
//!   `segment = (N, %r)` de un buffer grande a otro; los buffers por fila se leen en `%r`;
//! - el segundo producto lee como A un buffer grande en `(β·M + m)·N + d` con `d` la
//!   variable del `fold` (`K = N`) y los buffers por fila en `β·M + m`;
//! - después de la cadena nadie usa los buffers grandes.
//!
//! Lo que depende de los tamaños (que `N`, `M`, el lote y `K` coincidan) se comprueba al
//! ejecutar; si algo falla, la ruta de siempre (cada bucle entero, con `s` y `e` en el
//! heap). Con SME no se fusiona todavía.
use super::auto_gemm::{Gemm, Poly, Stage};
use super::*;

/// Un paso entre los dos productos.
pub(super) enum Step {
    /// `par_for` sobre las filas que escribe un buffer por fila. `row_len` es la `N` de
    /// `%b = r·N` y `fold_len`, el final de su `fold`.
    Rows { lp: LoopParts, row_len: Expr, fold_len: Expr },
    /// `theta_seq` con `segment = (N, %r)` de un buffer grande a otro.
    Segs { lp: LoopParts, seg_len: Expr },
}

/// Una cadena reconocida en una región.
pub(super) struct Chain {
    pub lp1: LoopParts,
    pub g1: Rc<Gemm>,
    pub steps: Vec<Step>,
    pub lp2: LoopParts,
    pub g2: Rc<Gemm>,
    /// Nodos del segundo producto que dan el índice de fila `β·M + m` de los buffers por
    /// fila, con su coeficiente del lote (que tiene que ser `M`).
    pub row_coef2: Vec<Poly>,
    /// Los buffers grandes y sus alias de `region.freeze`, con el buffer de origen.
    pub big: Vec<(String, String)>,
    /// `region.alloc` de los buffers grandes: en la ruta fusionada no se reservan.
    pub big_allocs: Vec<NodeId>,
    /// Los bucles de la cadena en orden (el primero dispara la cadena).
    pub loops: Vec<NodeId>,
    /// Nodos que no son bucles entre el primer producto y el segundo, en orden.
    pub between: Vec<NodeId>,
}

/// Lecturas indexadas `(slice, índice)` de una expresión.
fn index_reads(e: &Expr, out: &mut Vec<(String, Expr)>) {
    match e {
        Expr::Index(base, idx) => {
            if let Expr::Var(n) = base.as_ref() {
                out.push((n.clone(), (**idx).clone()));
            }
            index_reads(base, out);
            index_reads(idx, out);
        }
        Expr::Field(base, _) => index_reads(base, out),
        Expr::Var(_) | Expr::Lit(..) => {}
    }
}

/// Lecturas indexadas de una región (a cualquier profundidad), con la región en la que
/// está cada una.
pub(super) fn region_reads(m: &Module, rid: RegionId, out: &mut Vec<(String, Expr, RegionId)>) {
    let reg = m.region(rid);
    for &nid in &reg.nodes {
        let kind = &m.node(nid).kind;
        let mut v = Vec::new();
        for_each_expr_in_kind(kind, &mut |e| index_reads(e, &mut v));
        out.extend(v.into_iter().map(|(s, i)| (s, i, rid)));
        for sub in child_regions(kind) {
            region_reads(m, sub, out);
        }
    }
    let mut v = Vec::new();
    for e in terminator_exprs(&reg.term) {
        index_reads(e, &mut v);
    }
    out.extend(v.into_iter().map(|(s, i)| (s, i, rid)));
}

/// Nada en la región escribe memoria ni llama a código que pueda hacerlo (una llamada sin
/// regiones es pura).
pub(super) fn region_pure(m: &Module, rid: RegionId) -> bool {
    m.region(rid).nodes.iter().all(|&nid| {
        let kind = &m.node(nid).kind;
        let ok = match kind {
            NodeKind::Store { .. }
            | NodeKind::AtomicRmw { .. }
            | NodeKind::AtomicCas { .. }
            | NodeKind::ForeignCall { .. }
            | NodeKind::Io { .. }
            | NodeKind::RegionAlloc { .. }
            | NodeKind::ParFor { .. }
            | NodeKind::ParMap { .. }
            | NodeKind::ParMapReduce { .. }
            | NodeKind::ParCompact { .. }
            | NodeKind::ThetaSeq { .. } => false,
            NodeKind::Call { region_args, .. } => region_args.is_empty(),
            _ => true,
        };
        ok && child_regions(kind).into_iter().all(|r| region_pure(m, r))
    })
}

/// Una expresión que se puede evaluar fuera del bucle: literal o variable de fuera.
fn outer_expr(e: &Expr, bound: &HashSet<String>) -> bool {
    match e {
        Expr::Lit(Literal::UInt(_), _) => true,
        Expr::Var(v) => !bound.contains(v),
        _ => false,
    }
}

/// Operandos de un `u64.mul`/`u64.add` `wrap` binario.
fn u64_bin<'a>(kind: &'a NodeKind, op: &str) -> Option<(&'a Expr, &'a Expr)> {
    match kind {
        NodeKind::PrimOp { name, args, .. } if name == op && args.len() == 2 => Some((&args[0], &args[1])),
        _ => None,
    }
}

/// Paso por filas: `par_for` sobre `r` que escribe `out[r]` y lee los buffers grandes
/// solo como `x[r·N + j]` en un `fold` sobre `j` en `0..N'`; los buffers por fila, en `r`.
fn rows_step(m: &Module, lp: &LoopParts, big: &HashSet<String>, per_row: &HashSet<String>) -> Option<Step> {
    if lp.kind != LoopKind::For || lp.in_slice.is_some() || !region_pure(m, lp.body) {
        return None;
    }
    let r = &lp.idx_var;
    let mut bound = HashSet::new();
    collect_bound_names(m, lp.body, &mut bound);
    let body = m.region(lp.body);
    // `%b = r·N` en la región del cuerpo.
    let mut bases: HashMap<String, Expr> = HashMap::new();
    for &nid in &body.nodes {
        let node = m.node(nid);
        if let Some((x, y)) = u64_bin(&node.kind, "u64.mul")
            && let [b] = node.bindings.as_slice()
        {
            let other = match (x, y) {
                (Expr::Var(v), o) | (o, Expr::Var(v)) if v == r => o,
                _ => continue,
            };
            if outer_expr(other, &bound) {
                bases.insert(b.clone(), other.clone());
            }
        }
    }
    // `fold` de la región del cuerpo: `%k = b + j` en el suyo.
    let mut keys: HashMap<String, (RegionId, Expr, Expr)> = HashMap::new(); // k -> (región, N, final)
    for &nid in &body.nodes {
        let NodeKind::Fold { start, end, idx_var, body: fb, .. } = &m.node(nid).kind else { continue };
        if !matches!(start, Expr::Lit(Literal::UInt(0), _)) || !outer_expr(end, &bound) {
            continue;
        }
        for &kid in &m.region(*fb).nodes {
            let node = m.node(kid);
            if let Some((x, y)) = u64_bin(&node.kind, "u64.add")
                && let [k] = node.bindings.as_slice()
                && let (Expr::Var(p), Expr::Var(q)) = (x, y)
            {
                let base = if q == idx_var { p } else if p == idx_var { q } else { continue };
                if let Some(n) = bases.get(base) {
                    keys.insert(k.clone(), (*fb, n.clone(), end.clone()));
                }
            }
        }
    }
    let mut reads = Vec::new();
    region_reads(m, lp.body, &mut reads);
    let mut lens: Option<(Expr, Expr)> = None;
    for (s, idx, rid) in &reads {
        if big.contains(s) {
            let Expr::Var(k) = idx else { return None };
            let (fb, n, end) = keys.get(k)?;
            if fb != rid || lens.as_ref().is_some_and(|(a, b)| a != n || b != end) {
                return None;
            }
            lens = Some((n.clone(), end.clone()));
        } else if per_row.contains(s) && !matches!(idx, Expr::Var(v) if v == r) {
            return None;
        }
    }
    let (row_len, fold_len) = lens?;
    Some(Step::Rows { lp: lp.clone(), row_len, fold_len })
}

/// Paso por segmentos: `theta_seq` con `segment = (N, %r)` de un buffer grande a otro,
/// sin más lecturas de buffers grandes y con los buffers por fila leídos en `%r`.
fn segs_step(m: &Module, node: &Node, lp: &LoopParts, big: &HashSet<String>, per_row: &HashSet<String>) -> Option<Step> {
    let (seg_len, r) = lp.segment.clone()?;
    if lp.spans.is_some() || !region_pure(m, lp.body) {
        return None;
    }
    let NodeKind::ThetaSeq { inits, .. } = &node.kind else { return None };
    let mut bound = HashSet::new();
    collect_bound_names(m, lp.body, &mut bound);
    if !outer_expr(&seg_len, &bound) {
        return None;
    }
    let mut reads = Vec::new();
    region_reads(m, lp.body, &mut reads);
    let mut ir = Vec::new();
    for e in inits {
        index_reads(e, &mut ir);
    }
    let all = reads.iter().map(|(s, i, _)| (s, i)).chain(ir.iter().map(|(s, i)| (s, i)));
    for (s, idx) in all {
        if big.contains(s) || (per_row.contains(s) && !matches!(idx, Expr::Var(v) if *v == r)) {
            return None;
        }
    }
    Some(Step::Segs { lp: lp.clone(), seg_len })
}

/// Variables que usan los nodos de `ids` (con sus regiones) y el terminador de `rid` si
/// `term`.
pub(super) fn uses_of(m: &Module, ids: &[NodeId], rid: RegionId, term: bool) -> HashSet<String> {
    let mut out = HashSet::new();
    for &nid in ids {
        let kind = &m.node(nid).kind;
        let mut v = Vec::new();
        for_each_expr_in_kind(kind, &mut |e| collect_expr_vars(e, &mut v));
        out.extend(v);
        for sub in child_regions(kind) {
            out.extend(count_var_uses(m, sub).into_keys());
        }
    }
    if term {
        let mut v = Vec::new();
        for e in terminator_exprs(&m.region(rid).term) {
            collect_expr_vars(e, &mut v);
        }
        out.extend(v);
    }
    out
}

/// Busca una cadena que empiece en el nodo `start` de la región `rid`.
fn find_chain(m: &Module, rid: RegionId, start: usize, prior: &HashMap<&str, NodeId>) -> Option<Chain> {
    let nodes = &m.region(rid).nodes;
    let first = m.node(nodes[start]);
    let NodeKind::ParFor { .. } = &first.kind else { return None };
    let lp1 = loop_parts(&first.kind)?;
    let g1 = auto_gemm::classify(m, &lp1)?;
    if g1.kind != auto_gemm::GemmKind::F32 || g1.decode.is_some() {
        return None;
    }
    // s[(β·M + m)·N + n]: n el dígito fino, m el siguiente y como mucho un lote encima.
    if g1.n != 0 || g1.m != 1 || g1.cuts.len() > 3 {
        return None;
    }
    let Expr::Var(s) = &lp1.out_slice else { return None };
    let f32_alloc = |nid: NodeId| {
        matches!(&m.node(nid).kind, NodeKind::RegionAlloc { elem_ty: TypeExpr::Float { width: FloatWidth::F32, .. }, .. })
    };
    let alloc_s = prior.get(s.as_str()).copied().filter(|&id| f32_alloc(id))?;
    let mut big: Vec<(String, String)> = vec![(s.clone(), s.clone())];
    let mut big_allocs = vec![alloc_s];
    let mut per_row: HashSet<String> = HashSet::new();
    let mut allocs: HashMap<String, NodeId> = HashMap::new();
    let mut steps = Vec::new();
    let mut loops = vec![nodes[start]];
    let mut between = Vec::new();
    let mut second = None;
    for (i, &nid) in nodes.iter().enumerate().skip(start + 1) {
        let node = m.node(nid);
        let bigset: HashSet<String> = big.iter().map(|(n, _)| n.clone()).collect();
        match &node.kind {
            NodeKind::RegionFreeze { slice: Expr::Var(x), .. } => {
                let b = node.bindings.first()?.clone();
                if let Some((_, root)) = big.iter().find(|(n, _)| n == x) {
                    let root = root.clone();
                    big.push((b, root));
                } else if per_row.contains(x) {
                    per_row.insert(b);
                }
                between.push(nid);
            }
            NodeKind::RegionAlloc { .. } => {
                allocs.insert(node.bindings.first()?.clone(), nid);
                between.push(nid);
            }
            NodeKind::SliceLen { .. } | NodeKind::Const { .. } | NodeKind::PrimOp { .. } | NodeKind::Cast { .. } => between.push(nid),
            NodeKind::ParFor { .. } => {
                let lp = loop_parts(&node.kind)?;
                if let Some(g2) = auto_gemm::classify(m, &lp)
                    && g2.kind == auto_gemm::GemmKind::F32 && g2.decode.is_none()
                    && bigset.contains(&g2.a)
                {
                    second = Some((i, lp, g2));
                    break;
                }
                let Expr::Var(out) = &lp.out_slice else { return None };
                if !allocs.contains_key(out) || bigset.contains(out) {
                    return None;
                }
                per_row.insert(out.clone());
                steps.push(rows_step(m, &lp, &bigset, &per_row)?);
                loops.push(nid);
            }
            NodeKind::ThetaSeq { .. } => {
                let lp = loop_parts(&node.kind)?;
                let (Some(Expr::Var(x)), Expr::Var(out)) = (&lp.in_slice, &lp.out_slice) else { return None };
                let out_alloc = *allocs.get(out)?;
                if !bigset.contains(x) || !f32_alloc(out_alloc) {
                    return None;
                }
                steps.push(segs_step(m, node, &lp, &bigset, &per_row)?);
                // Los acumuladores del `theta_seq` (lo que no son tokens) no se usan después.
                let after: Vec<NodeId> = nodes[i + 1..].to_vec();
                let used = uses_of(m, &after, rid, true);
                if node.bindings.iter().take(lp.extra_accs.len() + 1).any(|b| used.contains(b)) {
                    return None;
                }
                big.push((out.clone(), out.clone()));
                big_allocs.push(out_alloc);
                loops.push(nid);
            }
            _ => return None,
        }
    }
    let (end, lp2, g2) = second?;
    if steps.is_empty() {
        return None;
    }
    let bigset: HashSet<String> = big.iter().map(|(n, _)| n.clone()).collect();
    // Segundo producto: A = buffer grande en (β·M + m)·N + d, K = N (lo comprueba la guarda).
    if !g2.a_konst.is_zero() || g2.a_d.as_lit() != Some(1) || !g2.a_coef[g2.n].is_zero() || g2.batch().len() != g1.batch().len() {
        return None;
    }
    if bigset.contains(&g2.b) || per_row.contains(&g2.b) {
        return None;
    }
    if let Expr::Var(o) = &lp2.out_slice
        && (bigset.contains(o) || per_row.contains(o))
    {
        return None;
    }
    // Lecturas del segundo producto: los buffers grandes solo en el `fold` (A); los de
    // fila, en un índice afín `β·M + m`.
    let fold_body = match &m.node(g2.fold).kind {
        NodeKind::Fold { body, .. } => *body,
        _ => return None,
    };
    let mut reads = Vec::new();
    region_reads(m, lp2.body, &mut reads);
    let fixed: HashMap<&String, (&Vec<Poly>, &Poly)> =
        g2.fixed.iter().filter_map(|(id, c, k)| m.node(*id).bindings.first().map(|b| (b, (c, k)))).collect();
    let mut row_coef2 = Vec::new();
    for (sl, idx, r) in &reads {
        if bigset.contains(sl) {
            if *sl != g2.a || *r != fold_body {
                return None;
            }
        } else if per_row.contains(sl) {
            let Expr::Var(x) = idx else { return None };
            let (coef, konst) = fixed.get(x)?;
            let ok = konst.is_zero()
                && coef[g2.m].as_lit() == Some(1)
                && (0..coef.len()).all(|t| t == g2.m || g2.batch().contains(&t) || coef[t].is_zero());
            if !ok {
                return None;
            }
            if let Some(&t) = g2.batch().first() {
                row_coef2.push(coef[t].clone());
            }
        }
    }
    // El primer producto no lee nada de la cadena.
    let mut r1 = Vec::new();
    region_reads(m, lp1.body, &mut r1);
    if r1.iter().any(|(sl, _, _)| bigset.contains(sl) || per_row.contains(sl)) {
        return None;
    }
    // Nadie más usa los buffers grandes: ni entre su `region.alloc` y el primer producto,
    // ni después del segundo.
    let pre: Vec<NodeId> = nodes[..start].iter().copied().filter(|n| *n != alloc_s).collect();
    let post: Vec<NodeId> = nodes[end + 1..].to_vec();
    let mut used = uses_of(m, &post, rid, true);
    used.extend(uses_of(m, &pre, rid, false));
    if bigset.iter().any(|b| used.contains(b)) {
        return None;
    }
    // Entre los dos productos, los buffers grandes solo se congelan o se miden.
    for &nid in &between {
        let node = m.node(nid);
        if matches!(node.kind, NodeKind::RegionFreeze { .. } | NodeKind::SliceLen { .. }) {
            continue;
        }
        if uses_of(m, &[nid], rid, false).iter().any(|v| bigset.contains(v)) {
            return None;
        }
    }
    loops.push(nodes[end]);
    Some(Chain { lp1, g1: Rc::new(g1), steps, lp2, g2: Rc::new(g2), row_coef2, big, big_allocs, loops, between })
}

/// Solo un `par_for` puede abrir una cadena. Indexar las reservas anteriores
/// una vez por recorrido, incluidas las que caen dentro de una cadena ya
/// elegida. Los nombres SSA son únicos dentro de la región verificada.
fn scan_chains<T>(
    m: &Module, rid: RegionId,
    mut find: impl FnMut(usize, &HashMap<&str, NodeId>) -> Option<(NodeId, T)>,
) -> Vec<Rc<T>> {
    let mut prior = HashMap::new();
    let mut through = None;
    let mut out = Vec::new();
    for (i, &id) in m.region(rid).nodes.iter().enumerate() {
        let node = m.node(id);
        if matches!(node.kind, NodeKind::RegionAlloc { .. })
            && let Some(name) = node.bindings.first()
        {
            prior.insert(name.as_str(), id);
        }
        if through == Some(id) {
            through = None;
        } else if through.is_none() && matches!(node.kind, NodeKind::ParFor { .. })
            && let Some((last, chain)) = find(i, &prior)
        {
            through = Some(last);
            out.push(Rc::new(chain));
        }
    }
    out
}

/// Cadenas de una región: el nodo que dispara cada una y los `region.alloc` que no se
/// reservan.
pub(super) fn find_chains(m: &Module, rid: RegionId) -> Vec<Rc<Chain>> {
    scan_chains(m, rid, |i, prior| {
        let chain = find_chain(m, rid, i, prior)?;
        Some((*chain.loops.last()?, chain))
    })
}

impl Em<'_> {
    /// Evalúa una expresión de fuera del bucle (literal o variable) como `i64`.
    fn chain_scalar(&mut self, b: &mut Body, e: &Expr) -> LResult<String> {
        Ok(self.eval_scalar(b, e, Some(&TypeExpr::u64_wrap()))?.0)
    }

    fn chain_eq(&mut self, b: &mut Body, conds: &mut Vec<String>, x: &str, y: &str) {
        let c = self.tmp("ceq");
        emit(b, format!("{c} = icmp eq i64 {x}, {y}"));
        conds.push(c);
    }

    /// Genera la cadena: los nodos de en medio que no son bucles, y después la ruta
    /// fusionada o, si la guarda falla, cada bucle entero con los buffers grandes en el
    /// heap. Los valores de los bucles son tokens (ya ligados por quien llama).
    pub(super) fn gen_chain(&mut self, b: &mut Body, mut ch: Rc<Chain>, gen_between: &mut dyn FnMut(&mut Self, &mut Body, NodeId) -> LResult<()>) -> LResult<()> {
        for &nid in &ch.between.clone() {
            gen_between(self, b, nid)?;
        }
        // Las longitudes de slices de fuera que ya se conocen (como en `try_gemm`).
        if let Some(c) = Rc::get_mut(&mut ch) {
            for g in [&mut c.g1, &mut c.g2] {
                if let Some(g) = Rc::get_mut(g) {
                    g.len_slices = b.len_of.clone();
                }
            }
        }
        let ch = &ch;
        // Guarda: los dos productos y que los tamaños de la cadena coincidan.
        let gd1 = self.gemm_guard(b, &ch.lp1, &ch.g1, false)?;
        let gd2 = self.gemm_guard(b, &ch.lp2, &ch.g2, false)?;
        let (n1, m1) = (gd1.sz.r[ch.g1.n].clone(), gd1.sz.r[ch.g1.m].clone());
        let mut conds = vec![gd1.ok.clone(), gd2.ok.clone()];
        for st in &ch.steps {
            match st {
                Step::Rows { row_len, fold_len, .. } => {
                    let (x, y) = (self.chain_scalar(b, row_len)?, self.chain_scalar(b, fold_len)?);
                    self.chain_eq(b, &mut conds, &x, &n1);
                    self.chain_eq(b, &mut conds, &y, &n1);
                }
                Step::Segs { seg_len, .. } => {
                    let x = self.chain_scalar(b, seg_len)?;
                    self.chain_eq(b, &mut conds, &x, &n1);
                }
            }
        }
        let (k2, mm2) = (gd2.sz.k.clone(), gd2.sz.r[ch.g2.m].clone());
        self.chain_eq(b, &mut conds, &k2, &n1);
        self.chain_eq(b, &mut conds, &mm2, &m1);
        let (nb1, nb2) = (gd1.sz.nbeta.clone(), gd2.sz.nbeta.clone());
        self.chain_eq(b, &mut conds, &nb1, &nb2);
        let am2 = self.gemm_poly(b, &ch.g2.a_coef[ch.g2.m], &mut None)?;
        self.chain_eq(b, &mut conds, &am2, &n1);
        if let Some(&t) = ch.g2.batch().first() {
            let ab2 = self.gemm_poly(b, &ch.g2.a_coef[t], &mut None)?;
            let mn = self.tmp("cmn");
            emit(b, format!("{mn} = mul i64 {m1}, {n1}"));
            self.chain_eq(b, &mut conds, &ab2, &mn);
            for c in ch.row_coef2.clone() {
                let r = self.gemm_poly(b, &c, &mut None)?;
                self.chain_eq(b, &mut conds, &r, &m1);
            }
        }
        if self.plan.gemm_sme {
            self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
            let (mc, _, _) = self.gemm_tune(self.plan.gemm_sme);
            let kmax = self.tmp("ckmax");
            emit(b, format!("{kmax} = call i64 @llvm.umax.i64(i64 {}, i64 {k2})", gd1.sz.k));
            let mut ovf = Some(Vec::new());
            let ab = self.gemm_mul(b, &kmax, &(mc * 4).to_string(), &mut ovf);
            let _ = self.gemm_add(b, &ab, "64", &mut ovf);
            for f in ovf.take().unwrap_or_default() {
                let nf = self.tmp("cnf");
                emit(b, format!("{nf} = xor i1 {f}, true"));
                conds.push(nf);
            }
        }
        // Los buffers grandes miden lo mismo (filas · N, por la guarda del primero).
        let len0 = self.slice_of(b, &Expr::Var(ch.big[0].0.clone()))?.len.clone();
        for (name, root) in ch.big.clone() {
            if name == root {
                let l = self.slice_of(b, &Expr::Var(name))?.len.clone();
                self.chain_eq(b, &mut conds, &l, &len0);
            }
        }
        let mut ok = self.tmp("cok");
        emit(b, format!("{ok} = icmp eq i1 true, true"));
        for c in conds {
            let a = self.tmp("cok");
            emit(b, format!("{a} = and i1 {ok}, {c}"));
            ok = a;
        }
        let (l_go, l_run, l_alt, l_join) = (self.lbl("chain"), self.lbl("chain_run"), self.lbl("chain_alt"), self.lbl("chain_end"));
        emit(b, format!("br i1 {ok}, label %{l_go}, label %{l_alt}"));
        block(b, &l_go);
        let (alloc_fn, free_fn) = self.pack_fns();
        let (bp1, bp2, n1z, n2z, anyz) = (self.tmp("cbp"), self.tmp("cbp"), self.tmp("cnull"), self.tmp("cnull"), self.tmp("cnull"));
        emit(b, format!("{bp1} = call noalias ptr {alloc_fn}(i64 {})", gd1.bytes));
        emit(b, format!("{bp2} = call noalias ptr {alloc_fn}(i64 {})", gd2.bytes));
        emit(b, format!("{n1z} = icmp eq ptr {bp1}, null"));
        emit(b, format!("{n2z} = icmp eq ptr {bp2}, null"));
        emit(b, format!("{anyz} = or i1 {n1z}, {n2z}"));
        let l_nomem = self.lbl("chain_nomem");
        emit(b, format!("br i1 {anyz}, label %{l_nomem}, label %{l_run}"));
        block(b, &l_nomem);
        emit(b, format!("call void {free_fn}(ptr {bp1})"));
        emit(b, format!("call void {free_fn}(ptr {bp2})"));
        emit(b, format!("br label %{l_alt}"));
        block(b, &l_run);
        let grain = (self.plan.cpu_threads > 1).then(|| "1".to_string());
        let pack = |lp: &LoopParts, g: &Rc<Gemm>, bp: &String| Kernel::Gemm { lp: lp.clone(), g: g.clone(), stage: Stage::PackB, bp: bp.clone(), ap: None };
        let units = self.gemm_mul(b, &gd1.sz.nbeta.clone(), &gd1.sz.nmb.clone(), &mut None);
        let stages = [
            (pack(&ch.lp1, &ch.g1, &bp1), gd1.units_p.clone()),
            (pack(&ch.lp2, &ch.g2, &bp2), gd2.units_p.clone()),
            (Kernel::Chain { ch: ch.clone(), bp: bp1.clone(), bp2: bp2.clone() }, units),
        ];
        // Si algo no se puede extraer, la ruta de siempre (los empaquetados no escriben nada
        // que se lea después).
        let mut outlined = true;
        for (k, units) in stages {
            if outlined && self.outline_full(b, k, &units, None, grain.clone(), None)?.is_none() {
                outlined = false;
            }
        }
        emit(b, format!("call void {free_fn}(ptr {bp1})"));
        emit(b, format!("call void {free_fn}(ptr {bp2})"));
        if outlined {
            emit(b, format!("br label %{l_join}"));
        } else {
            emit(b, format!("br label %{l_alt}"));
        }
        // Ruta de siempre: los buffers grandes en el heap y cada bucle entero.
        block(b, &l_alt);
        let saved: Vec<(String, Option<V>)> = ch.big.iter().map(|(n, _)| (n.clone(), b.vals.get(n).cloned())).collect();
        let mut real: HashMap<String, String> = HashMap::new();
        // Orden de reserva: el LLVM emitido no depende del hash del mapa.
        let mut reservas: Vec<String> = Vec::new();
        for (name, root) in ch.big.clone() {
            if name != root {
                continue;
            }
            let sv = self.slice_of(b, &Expr::Var(name.clone()))?;
            let len = sv.len.clone();
            let ptr = self.alloc_buffer(b, &len, false, false, 4);
            self.last_alloc.pop();
            reservas.push(ptr.clone());
            real.insert(name, ptr);
        }
        for (name, root) in ch.big.clone() {
            let sv = self.slice_of(b, &Expr::Var(name.clone()))?;
            let nv = SliceV { mem: Mem::Scalar(real[&root].clone()), ..(*sv).clone() };
            b.vals.insert(name, V::Slice(Rc::new(nv)));
        }
        for &nid in &ch.loops {
            let node = self.module.node(nid).clone();
            self.cur_node = Some(nid);
            self.gen_node(b, &node)?;
        }
        for ptr in &reservas {
            self.free_buffer(b, ptr);
        }
        for (n, v) in saved {
            match v {
                Some(v) => b.vals.insert(n, v),
                None => b.vals.remove(&n),
            };
        }
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        Ok(())
    }

    /// Cuerpo del kernel de la cadena: unidades `β·nmb + mb`. Cada una hace las filas
    /// `mb·mc..` de la cabeza `β` con los buffers grandes en su bloque.
    pub(super) fn chain_body(&mut self, kb: &mut Body, ch: &Chain) -> LResult<()> {
        let (mc, _, _) = self.gemm_tune(self.plan.gemm_sme);
        let sz1 = self.gemm_sizes(kb, &ch.lp1, &ch.g1, &mut None)?;
        let sz2 = self.gemm_sizes(kb, &ch.lp2, &ch.g2, &mut None)?;
        let strip = if self.plan.gemm_sme { self.gemm_strip_alloca_sme(kb) } else { self.gemm_strip_alloca(kb, false) };
        let (n1, m1) = (sz1.r[ch.g1.n].clone(), sz1.r[ch.g1.m].clone());
        let (alloc_fn, free_fn) = self.pack_fns();
        let (tb0, tbytes, tile, tok) = (self.tmp("ctb"), self.tmp("ctb"), self.tmp("ctile"), self.tmp("ctok"));
        emit(kb, format!("{tb0} = mul i64 {n1}, {}", mc * 4));
        emit(kb, format!("{tbytes} = add i64 {tb0}, 64"));
        emit(kb, format!("{tile} = call noalias ptr {alloc_fn}(i64 {tbytes})"));
        emit(kb, format!("{tok} = icmp ne ptr {tile}, null"));
        self.trap_unless(kb, &tok);
        let ap_unit = if self.plan.gemm_sme {
            self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
            let (kmax, ab0, abytes, ap, aok) = (self.tmp("ckmax"), self.tmp("cab"), self.tmp("cab"), self.tmp("cap"), self.tmp("caok"));
            emit(kb, format!("{kmax} = call i64 @llvm.umax.i64(i64 {}, i64 {})", sz1.k, sz2.k));
            emit(kb, format!("{ab0} = mul i64 {kmax}, {}", mc * 4));
            emit(kb, format!("{abytes} = add i64 {ab0}, 64"));
            emit(kb, format!("{ap} = call noalias ptr {alloc_fn}(i64 {abytes})"));
            emit(kb, format!("{aok} = icmp ne ptr {ap}, null"));
            self.trap_unless(kb, &aok);
            Some(ap)
        } else {
            None
        };
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], ch.lp1.body);
        let u = f.iv.clone();
        let (mb, beta) = (self.tmp("cmb"), self.tmp("cbeta"));
        emit(kb, format!("{mb} = urem i64 {u}, {}", sz1.nmb));
        emit(kb, format!("{beta} = udiv i64 {u}, {}", sz1.nmb));
        let (mlo, mhi0) = (self.tmp("cmlo"), self.tmp("cmhi"));
        emit(kb, format!("{mlo} = mul i64 {mb}, {mc}"));
        emit(kb, format!("{mhi0} = add i64 {mlo}, {mc}"));
        let mhi = self.umin(kb, &mhi0, &m1);
        let (span, bm, r0, r1, off, neg, tsh) =
            (self.tmp("cspan"), self.tmp("cbm"), self.tmp("cr0"), self.tmp("cr1"), self.tmp("coff"), self.tmp("cneg"), self.tmp("ctsh"));
        emit(kb, format!("{span} = sub i64 {mhi}, {mlo}"));
        emit(kb, format!("{bm} = mul i64 {beta}, {m1}"));
        emit(kb, format!("{r0} = add i64 {bm}, {mlo}"));
        emit(kb, format!("{r1} = add i64 {r0}, {span}"));
        emit(kb, format!("{off} = mul i64 {r0}, {n1}"));
        emit(kb, format!("{neg} = sub i64 0, {off}"));
        emit(kb, format!("{tsh} = getelementptr float, ptr {tile}, i64 {neg}"));
        // Los buffers grandes, vistos a través del bloque: `x[k]` es `tile[k - r0·N]`.
        let saved: Vec<(String, Option<V>)> = ch.big.iter().map(|(n, _)| (n.clone(), kb.vals.get(n).cloned())).collect();
        for (name, _) in &ch.big {
            let sv = self.slice_of(kb, &Expr::Var(name.clone()))?;
            let nv = SliceV { mem: Mem::Scalar(tsh.clone()), ..(*sv).clone() };
            kb.vals.insert(name.clone(), V::Slice(Rc::new(nv)));
        }
        let snap = |kb: &Body| (kb.vals.clone(), kb.proven.clone(), kb.pending.clone(), kb.len_of.clone());
        // Primer producto: todos los grupos de paneles de la unidad.
        let s0 = snap(kb);
        if let Some(ap) = &ap_unit {
            self.gemm_pack_a_unit(kb, &ch.lp1, &ch.g1, &sz1, &beta, &mlo, &span, ap)?;
            (kb.vals, kb.proven, kb.pending, kb.len_of) = s0.clone();
        }
        let fp = self.loop_begin(kb, "0", &sz1.npg, "i64", false, &[], &[], ch.lp1.body);
        let pg = fp.iv.clone();
        if let Some(ap) = &ap_unit {
            self.gemm_unit_sme(kb, &ch.lp1, &ch.g1, &sz1, &strip, (&beta, &pg, &mb), "%bp", ap)?;
        } else {
            self.gemm_unit(kb, &ch.lp1, &ch.g1, &sz1, &strip, (&beta, &pg, &mb), "%bp")?;
        }
        self.loop_end(kb, fp, &[]);
        (kb.vals, kb.proven, kb.pending, kb.len_of) = s0;
        // Pasos por fila sobre las filas r0..r1, sin escrituras no temporales.
        let nt = self.nt.replace(false);
        for st in &ch.steps {
            let s1 = snap(kb);
            match st {
                Step::Rows { lp, .. } => {
                    self.gen_slice_loop(kb, lp, Some(&r0), Some(&r1), None)?;
                }
                Step::Segs { lp, .. } => {
                    let (l, n) = self.seg_len_and_total(kb, lp)?;
                    let inits = self.seg_inits(kb, lp, &r0)?;
                    let lts = inits.iter().map(|(r, t)| Ok((r.clone(), self.lty(t)?))).collect::<LResult<Vec<_>>>()?;
                    self.seg_loop(kb, lp, &l, &n, &r0, &r1, lts)?;
                }
            }
            (kb.vals, kb.proven, kb.pending, kb.len_of) = s1;
        }
        self.nt = nt;
        // Segundo producto con A en el bloque.
        if let Some(ap) = &ap_unit {
            let s2 = snap(kb);
            self.gemm_pack_a_unit(kb, &ch.lp2, &ch.g2, &sz2, &beta, &mlo, &span, ap)?;
            (kb.vals, kb.proven, kb.pending, kb.len_of) = s2;
        }
        let fp = self.loop_begin(kb, "0", &sz2.npg, "i64", false, &[], &[], ch.lp2.body);
        let pg = fp.iv.clone();
        if let Some(ap) = &ap_unit {
            self.gemm_unit_sme(kb, &ch.lp2, &ch.g2, &sz2, &strip, (&beta, &pg, &mb), "%bp2", ap)?;
        } else {
            self.gemm_unit(kb, &ch.lp2, &ch.g2, &sz2, &strip, (&beta, &pg, &mb), "%bp2")?;
        }
        self.loop_end(kb, fp, &[]);
        for (n, v) in saved {
            match v {
                Some(v) => kb.vals.insert(n, v),
                None => kb.vals.remove(&n),
            };
        }
        self.loop_end(kb, f, &[]);
        if let Some(ap) = &ap_unit {
            emit(kb, format!("call void {free_fn}(ptr {ap})"));
        }
        emit(kb, format!("call void {free_fn}(ptr {tile})"));
        Ok(())
    }
}

/// Cadena de reducciones por fila → `theta_seq` segmentado sobre buffers locales por
/// fila (p. ej. `LayerNorm`: `mean` → `rstd` → `normalize_seg`). Cada unidad hace una
/// fila completa manteniendo `mean[r]`/`rstd[r]` en un registro de pila (sin heap y con
/// una sola barrera paralela).
///
/// Un bucle por fila intermedio también puede escribir un slice de fuera
/// (`ext_rows`; p. ej. la salida `o = q·S` de una actualización de estado `S → S'`): cada
/// fila se guarda en su sitio. Es válido si nada de la cadena usa su token ni una vista
/// congelada suya, y su región es disjunta de la entrada, la salida y las demás de fuera.
/// Las lecturas indexadas ya son disjuntas de todo lo que se escribe (E207).
pub(super) struct RowChain {
    pub rows: Vec<LoopParts>,
    pub final_seg: LoopParts,
    /// Reducciones de las mismas filas (`row_folds.rs`): `rows` y `final_seg`, que entonces es
    /// otro bucle por filas. Lo demás queda vacío.
    pub twins: bool,
    /// Slices de fuera que escribe un bucle por fila: un elemento por segmento.
    pub ext_rows: Vec<String>,
    /// Buffers por fila y sus alias de `region.freeze`, con el buffer de origen.
    pub per_row: Vec<(String, String)>,
    /// `region.alloc` de los buffers por fila: en la ruta fusionada no se reservan.
    pub per_row_allocs: Vec<NodeId>,
    /// Bucles de la cadena en orden (el primero dispara la cadena).
    pub loops: Vec<NodeId>,
    /// Nodos que no son bucles entre el primer y el último bucle, en orden.
    pub between: Vec<NodeId>,
}

/// `true` si las regiones de los slices `a` y `b` son disjuntas: las de dos parámetros,
/// por las cláusulas `where`; una reserva local es disjunta de un parámetro.
fn slices_disjoint(f: &FnDecl, facts: &RegionFacts, is_local: impl Fn(&str) -> bool, a: &str, b: &str) -> bool {
    let param = |n: &str| f.params.iter().find_map(|(p, t)| match t {
        TypeExpr::Slice { region, .. } if p == n => Some(region.as_str()),
        _ => None,
    });
    match (param(a), param(b)) {
        (Some(ra), Some(rb)) => facts.is_disjoint(ra, rb),
        (Some(_), None) => is_local(b),
        (None, Some(_)) => is_local(a),
        (None, None) => false,
    }
}

/// Busca una cadena de filas que empiece en el nodo `start` de la región `rid`.
fn find_row_chain(m: &Module, f: &FnDecl, rid: RegionId, start: usize, occupied: &HashSet<NodeId>, prior: &HashMap<&str, NodeId>) -> Option<RowChain> {
    let nodes = &m.region(rid).nodes;
    if occupied.contains(&nodes[start]) {
        return None;
    }
    let first = m.node(nodes[start]);
    let NodeKind::ParFor { .. } = &first.kind else { return None };
    let lp0 = loop_parts(&first.kind)?;
    if lp0.kind != LoopKind::For || lp0.in_slice.is_some() || !region_pure(m, lp0.body) {
        return None;
    }
    let Expr::Var(out0) = &lp0.out_slice else { return None };
    let scalar_alloc = |nid: NodeId| {
        matches!(&m.node(nid).kind, NodeKind::RegionAlloc { elem_ty, .. } if mem_ty(elem_ty).is_some())
    };
    let alloc0 = prior.get(out0.as_str()).copied().filter(|id| !occupied.contains(id) && scalar_alloc(*id))?;
    let mut per_row: Vec<(String, String)> = vec![(out0.clone(), out0.clone())];
    let mut per_row_allocs = vec![alloc0];
    let mut allocs: HashMap<String, NodeId> = HashMap::new();
    let mut rows = vec![lp0];
    let mut loops = vec![nodes[start]];
    let mut between = Vec::new();
    let mut final_info = None;
    let mut ext_rows: Vec<String> = Vec::new();
    // Tokens que devuelven los bucles de `ext_rows`: nadie los usa dentro de la cadena.
    let mut ext_toks: HashSet<String> = HashSet::new();

    for (i, &nid) in nodes.iter().enumerate().skip(start + 1) {
        if occupied.contains(&nid) {
            return None;
        }
        let node = m.node(nid);
        if !ext_toks.is_empty() && uses_of(m, &[nid], rid, false).iter().any(|v| ext_toks.contains(v)) {
            return None;
        }
        let prset: HashSet<String> = per_row.iter().map(|(n, _)| n.clone()).collect();
        match &node.kind {
            NodeKind::RegionFreeze { slice: Expr::Var(x), .. } => {
                let b = node.bindings.first()?.clone();
                if let Some((_, root)) = per_row.iter().find(|(n, _)| n == x) {
                    let root = root.clone();
                    per_row.push((b, root));
                }
                between.push(nid);
            }
            NodeKind::RegionAlloc { .. } => {
                allocs.insert(node.bindings.first()?.clone(), nid);
                between.push(nid);
            }
            NodeKind::SliceLen { .. } | NodeKind::Const { .. } | NodeKind::PrimOp { .. } | NodeKind::Cast { .. } => {
                between.push(nid);
            }
            NodeKind::ParFor { .. } => {
                let lp = loop_parts(&node.kind)?;
                if lp.kind != LoopKind::For || lp.in_slice.is_some() || !region_pure(m, lp.body) {
                    return None;
                }
                let Expr::Var(out) = &lp.out_slice else { return None };
                let out_alloc = allocs.get(out).copied();
                match out_alloc {
                    Some(a) if prset.contains(out) || !scalar_alloc(a) => return None,
                    // Un slice de fuera: tiene que ser un parámetro `mut` de escalares.
                    None if ext_rows.contains(out) || !f.params.iter().any(|(p, t)| {
                        p == out && matches!(t, TypeExpr::Slice { cap: CapMode::Mut | CapMode::Own, elem, .. } if mem_ty(elem).is_some())
                    }) => return None,
                    _ => {}
                }
                let mut reads = Vec::new();
                region_reads(m, lp.body, &mut reads);
                if reads.iter().any(|(s, idx, _)| prset.contains(s) && !matches!(idx, Expr::Var(v) if *v == lp.idx_var)) {
                    return None;
                }
                if let Some(a) = out_alloc {
                    per_row.push((out.clone(), out.clone()));
                    per_row_allocs.push(a);
                } else {
                    ext_rows.push(out.clone());
                    ext_toks.extend(node.bindings.iter().cloned());
                }
                rows.push(lp);
                loops.push(nid);
            }
            NodeKind::ThetaSeq { inits, .. } => {
                let lp = loop_parts(&node.kind)?;
                let (seg_len, r) = lp.segment.clone()?;
                if lp.spans.is_some() || !region_pure(m, lp.body) {
                    return None;
                }
                let mut bound = HashSet::new();
                collect_bound_names(m, lp.body, &mut bound);
                if !outer_expr(&seg_len, &bound) {
                    return None;
                }
                if let Expr::Var(o) = &lp.out_slice
                    && prset.contains(o)
                {
                    return None;
                }
                if let Some(Expr::Var(inp)) = &lp.in_slice
                    && prset.contains(inp)
                {
                    return None;
                }
                // Los acumuladores (lo que no son tokens) no se usan después.
                let after: Vec<NodeId> = nodes[i + 1..].to_vec();
                let used_after = uses_of(m, &after, rid, true);
                if node.bindings.iter().take(lp.extra_accs.len() + 1).any(|b| used_after.contains(b)) {
                    return None;
                }
                let mut reads = Vec::new();
                region_reads(m, lp.body, &mut reads);
                let mut ir = Vec::new();
                for e in inits {
                    index_reads(e, &mut ir);
                }
                let uses_pr = reads.iter().any(|(s, _, _)| prset.contains(s)) || ir.iter().any(|(s, _)| prset.contains(s));
                if !uses_pr {
                    return None;
                }
                let all_ok = reads.iter().map(|(s, idx, _)| (s, idx)).chain(ir.iter().map(|(s, idx)| (s, idx)))
                    .all(|(s, idx)| !prset.contains(s) || matches!(idx, Expr::Var(v) if *v == r));
                if !all_ok {
                    return None;
                }
                final_info = Some((i, lp));
                break;
            }
            _ => return None,
        }
    }

    let (end, final_seg) = final_info?;
    let prset: HashSet<String> = per_row.iter().map(|(n, _)| n.clone()).collect();
    if !ext_rows.is_empty() {
        let facts = RegionFacts::from_where(&f.where_clauses);
        // Memoria propia de la función: `region.alloc` y sus vistas congeladas.
        let mut locals: HashSet<String> = HashSet::new();
        for &nid in &nodes[..end] {
            let node = m.node(nid);
            let own = match &node.kind {
                NodeKind::RegionAlloc { .. } => true,
                NodeKind::RegionFreeze { slice: Expr::Var(x), .. } => locals.contains(x),
                _ => false,
            };
            if own {
                locals.extend(node.bindings.first().cloned());
            }
        }
        let Expr::Var(out) = &final_seg.out_slice else { return None };
        let mut others = vec![out.clone()];
        match &final_seg.in_slice {
            Some(Expr::Var(inp)) => others.push(inp.clone()),
            Some(_) => return None,
            None => {}
        }
        for (i, e) in ext_rows.iter().enumerate() {
            if !others.iter().chain(&ext_rows[i + 1..]).all(|o| slices_disjoint(f, &facts, |s| locals.contains(s), e, o)) {
                return None;
            }
        }
    }
    // El primer bucle no lee ningún buffer de la cadena.
    let mut r0 = Vec::new();
    region_reads(m, rows[0].body, &mut r0);
    if r0.iter().any(|(s, _, _)| prset.contains(s)) {
        return None;
    }
    // Nadie más usa los buffers por fila fuera de la cadena.
    let pre: Vec<NodeId> = nodes[..start].iter().copied().filter(|n| *n != alloc0).collect();
    let post: Vec<NodeId> = nodes[end + 1..].to_vec();
    let mut used = uses_of(m, &post, rid, true);
    used.extend(uses_of(m, &pre, rid, false));
    if prset.iter().any(|b| used.contains(b)) {
        return None;
    }
    for &nid in &between {
        let node = m.node(nid);
        if matches!(node.kind, NodeKind::RegionFreeze { .. } | NodeKind::SliceLen { .. }) {
            continue;
        }
        if uses_of(m, &[nid], rid, false).iter().any(|v| prset.contains(v)) {
            return None;
        }
    }
    loops.push(nodes[end]);
    Some(RowChain { rows, final_seg, twins: false, ext_rows, per_row, per_row_allocs, loops, between })
}

/// Cadenas de filas de una región que no solapan `occupied`.
pub(super) fn find_row_chains(m: &Module, f: &FnDecl, rid: RegionId, occupied: &HashSet<NodeId>) -> Vec<Rc<RowChain>> {
    let facts = std::cell::LazyCell::new(|| RegionFacts::from_where(&f.where_clauses));
    scan_chains(m, rid, |i, prior| {
        let chain = find_row_chain(m, f, rid, i, occupied, prior).or_else(|| {
            row_folds::find_twin_folds(m, rid, i, occupied, |p, q| {
                slices_disjoint(f, &facts, |s| prior.contains_key(s), p, q)
            })
        })?;
        Some((*chain.loops.last()?, chain))
    })
}

impl Em<'_> {
    /// Genera una cadena de filas fusionada ([`RowChain`]) o, si la guarda falla o no
    /// puede extraerse el kernel, ejecuta cada bucle con sus buffers en el heap.
    pub(super) fn gen_row_chain(
        &mut self,
        b: &mut Body,
        rc: Rc<RowChain>,
        gen_between: &mut dyn FnMut(&mut Self, &mut Body, NodeId) -> LResult<()>,
    ) -> LResult<()> {
        if rc.twins {
            return self.gen_twin_folds(b, &rc);
        }
        for &nid in &rc.between.clone() {
            gen_between(self, b, nid)?;
        }
        let (seg_len, total) = self.seg_len_and_total(b, &rc.final_seg)?;
        let (lz, nz, d, rem, ex) = (self.tmp("rlz"), self.tmp("rnz"), self.tmp("rdv"), self.tmp("rrem"), self.tmp("rex"));
        emit(b, format!("{lz} = icmp ne i64 {seg_len}, 0"));
        emit(b, format!("{nz} = icmp ne i64 {total}, 0"));
        emit(b, format!("{d} = select i1 {lz}, i64 {seg_len}, i64 1"));
        emit(b, format!("{rem} = urem i64 {total}, {d}"));
        emit(b, format!("{ex} = icmp eq i64 {rem}, 0"));
        let nseg = self.tmp("rnseg");
        emit(b, format!("{nseg} = udiv i64 {total}, {d}"));
        let mut conds = vec![lz, nz, ex];
        for (name, root) in rc.per_row.clone() {
            if name == root {
                let len = self.slice_of(b, &Expr::Var(name))?.len.clone();
                self.chain_eq(b, &mut conds, &len, &nseg);
            }
        }
        for name in rc.ext_rows.clone() {
            let len = self.slice_of(b, &Expr::Var(name))?.len.clone();
            self.chain_eq(b, &mut conds, &len, &nseg);
        }
        let mut ok = self.tmp("rok");
        emit(b, format!("{ok} = icmp eq i1 true, true"));
        for c in conds {
            let a = self.tmp("rok");
            emit(b, format!("{a} = and i1 {ok}, {c}"));
            ok = a;
        }
        let (l_go, l_alt, l_join) = (self.lbl("rchain"), self.lbl("rchain_alt"), self.lbl("rchain_end"));
        emit(b, format!("br i1 {ok}, label %{l_go}, label %{l_alt}"));
        block(b, &l_go);
        let grain = (self.plan.cpu_threads > 1).then(|| "8".to_string());
        if self.outline_full(b, Kernel::RowChain { rc: rc.clone() }, &nseg, None, grain, None)?.is_some() {
            emit(b, format!("br label %{l_join}"));
        } else {
            emit(b, format!("br label %{l_alt}"));
        }
        block(b, &l_alt);
        let saved: Vec<(String, Option<V>)> = rc.per_row.iter().map(|(n, _)| (n.clone(), b.vals.get(n).cloned())).collect();
        let mut real: HashMap<String, String> = HashMap::new();
        // Orden de reserva: el LLVM emitido no depende del hash del mapa.
        let mut reservas: Vec<String> = Vec::new();
        for (name, root) in rc.per_row.clone() {
            if name != root {
                continue;
            }
            let sv = self.slice_of(b, &Expr::Var(name.clone()))?;
            let len = sv.len.clone();
            let lt = self.lty(&sv.elem)?;
            let ptr = self.alloc_buffer(b, &len, false, false, mem_bytes(lt));
            self.last_alloc.pop();
            reservas.push(ptr.clone());
            real.insert(name, ptr);
        }
        for (name, root) in rc.per_row.clone() {
            let sv = self.slice_of(b, &Expr::Var(name.clone()))?;
            let nv = SliceV { mem: Mem::Scalar(real[&root].clone()), ..(*sv).clone() };
            b.vals.insert(name, V::Slice(Rc::new(nv)));
        }
        for &nid in &rc.loops {
            let node = self.module.node(nid).clone();
            self.cur_node = Some(nid);
            self.gen_node(b, &node)?;
        }
        for ptr in &reservas {
            self.free_buffer(b, ptr);
        }
        for (n, v) in saved {
            match v {
                Some(v) => b.vals.insert(n, v),
                None => b.vals.remove(&n),
            };
        }
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        Ok(())
    }

    /// Cuerpo del kernel de [`RowChain`]: cada iteración `r` en `%lo..%hi` calcula los
    /// valores por fila en ranuras escalares de pila y ejecuta el `theta_seq` del segmento
    /// `r` con esos valores.
    pub(super) fn row_chain_body(&mut self, kb: &mut Body, rc: &RowChain) -> LResult<()> {
        let mut slots: HashMap<String, String> = HashMap::new();
        for (name, root) in &rc.per_row {
            if name != root {
                continue;
            }
            let sv = self.slice_of(kb, &Expr::Var(name.clone()))?;
            let mt = mem_ty(&sv.elem).ok_or_else(|| self.err("row chain buffer must be scalar"))?;
            let slot = self.tmp("rslot");
            let _ = writeln!(kb.entry_allocas, "  {slot} = alloca {mt}, align 8");
            slots.insert(name.clone(), slot);
        }
        let f = self.loop_begin(kb, "%lo", "%hi", "i64", false, &[], &[], rc.final_seg.body);
        let r = f.iv.clone();
        let r1 = self.tmp("rr1");
        emit(kb, format!("{r1} = add nuw i64 {r}, 1"));
        let saved: Vec<(String, Option<V>)> = rc.per_row.iter().map(|(n, _)| (n.clone(), kb.vals.get(n).cloned())).collect();
        let saved_sub = kb.slice_base_sub.clone();
        for (name, root) in &rc.per_row {
            let sv = self.slice_of(kb, &Expr::Var(name.clone()))?;
            kb.slice_base_sub.insert(sv.name.clone(), r.clone());
            kb.slice_base_sub.insert(name.clone(), r.clone());
            let nv = SliceV { mem: Mem::Scalar(slots[root].clone()), ..(*sv).clone() };
            kb.vals.insert(name.clone(), V::Slice(Rc::new(nv)));
        }
        let snap = |kb: &Body| (kb.vals.clone(), kb.proven.clone(), kb.pending.clone(), kb.len_of.clone());
        let nt = self.nt.replace(false);
        // De fila en fila no hay varias que juntar ni un ancho que repetir.
        let whole = std::mem::replace(&mut self.whole, true);
        for lp in &rc.rows {
            let s = snap(kb);
            self.gen_slice_loop(kb, lp, Some(&r), Some(&r1), None)?;
            (kb.vals, kb.proven, kb.pending, kb.len_of) = s;
        }
        self.whole = whole;
        self.nt = nt;
        let s = snap(kb);
        let (l, n) = self.seg_len_and_total(kb, &rc.final_seg)?;
        let inits = self.seg_inits(kb, &rc.final_seg, &r)?;
        let lts = inits.iter().map(|(reg, t)| Ok((reg.clone(), self.lty(t)?))).collect::<LResult<Vec<_>>>()?;
        self.seg_loop(kb, &rc.final_seg, &l, &n, &r, &r1, lts)?;
        (kb.vals, kb.proven, kb.pending, kb.len_of) = s;
        kb.slice_base_sub = saved_sub;
        for (n, v) in saved {
            match v {
                Some(v) => kb.vals.insert(n, v),
                None => kb.vals.remove(&n),
            };
        }
        self.loop_end(kb, f, &[]);
        Ok(())
    }
}
