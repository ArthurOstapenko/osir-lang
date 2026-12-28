//! Autodiff inverso nativo sobre el RVSDG de OSIR-Core v1 (`osirc grad`).
//!
//! Transforma una función `OSIR-Core v1` en su función de gradientes inversos (VJP / pérdida escalar)
//! emitiendo exclusivamente IR `OSIR-Core v1` estándar — sin cambios de sintaxis — verificable por
//! `osir-verify` y bajable a CPU (`auto_gemm`, hilos, SIMD/SME) y GPU.
//!
//! Cobertura general (sin reconocer nombres de funciones ni modelos):
//! - Primitivas `f32`/`f64` conservando el contrato numérico (`ieee754`, `reassoc`, `approx`):
//!   `add`, `sub`, `mul`, `div`, `fma`, `neg`, `abs`, `sqrt`, `exp`, `log`, `pow`, `min`, `max`,
//!   `select`, y `cast` entre flotantes.
//! - Control estructurado `gamma` e inlining higiénico de llamadas escalares puras del mismo módulo.
//! - Reducciones `fold<+, F>`, `fold<max, F>`, `fold<*, F>` (p. ej. MSE, RMSNorm, softmax,
//!   entropía cruzada).
//! - Bucles paralelos `par_for` con cinta directa sobre `region.alloc` + `region.freeze`:
//!   - Contracciones bilineales afines 2D (`y[r*N+c] = Σ_k a[r*K+k] * b[c*K+k]` + post-ops):
//!     genera GEMMs traspuestos paralelos `par_for` + `fold<+>` reconocibles por `auto_gemm`.
//!   - Reducciones por fila (`r = i`, `fold` sobre `0..K` leyendo `x[r*K+k]`):
//!     genera `par_for` paralelo sin carreras.
//!   - Operaciones 1:1 y broadcast por fila/columna (`x[i]`, `s[i / K]`, `g[i % K]`):
//!     genera `par_for` / `fold` paralelos sin carreras.
//!   - Accesos indexados arbitrarios / gather (`emb[idx]`):
//!     genera acumulación determinista `theta_while` sin carreras de datos.

use crate::facts::{child_regions, collect_expr_vars, for_each_expr_in_kind};
use crate::ir::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Opciones para diferenciar en modo inverso una función de un módulo OSIR v1.
#[derive(Clone, Debug)]
pub struct GradOptions {
    /// Nombre de la función a diferenciar.
    pub fn_name: String,
    /// Nombres de los parámetros respecto a los cuales calcular el gradiente.
    pub wrt: Vec<String>,
    /// Nombre opcional de la función generada (por defecto `<fn_name>_grad`).
    pub grad_name: Option<String>,
}

/// Diferencia `opts.fn_name` en modo inverso y devuelve la declaración `FnDecl` generada
/// (sin modificar `module`).
pub fn reverse_diff(module: &Module, opts: &GradOptions) -> Result<FnDecl, String> {
    let mut scratch = module.clone();
    let idx = add_reverse_diff_impl(&mut scratch, opts)?;
    Ok(scratch.functions[idx].clone())
}

/// Diferencia `opts.fn_name` en modo inverso y añade la función generada directamente a `module`,
/// devolviendo su nombre.
pub fn add_reverse_diff(module: &mut Module, opts: &GradOptions) -> Result<String, String> {
    let idx = add_reverse_diff_impl(module, opts)?;
    Ok(module.functions[idx].name.clone())
}

// ---------------------------------------------------------------------------
// Infraestructura de tipos y construcción de nodos
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct FloatTy {
    width: FloatWidth,
    sem: FloatSem,
}

impl FloatTy {
    fn from_type(ty: &TypeExpr) -> Option<Self> {
        match ty {
            TypeExpr::Float { width, sem } => Some(Self {
                width: *width,
                sem: *sem,
            }),
            _ => None,
        }
    }

    fn elem_of(ty: &TypeExpr) -> Option<Self> {
        match ty {
            TypeExpr::Float { width, sem } => Some(Self {
                width: *width,
                sem: *sem,
            }),
            TypeExpr::Slice { elem, .. } => Self::from_type(elem),
            _ => None,
        }
    }

    fn to_type(self) -> TypeExpr {
        TypeExpr::Float {
            width: self.width,
            sem: self.sem,
        }
    }

    fn prefix(self) -> &'static str {
        match self.width {
            FloatWidth::F16 => "f16",
            FloatWidth::F32 => "f32",
            FloatWidth::F64 => "f64",
        }
    }

    fn lit(self, v: f64) -> Expr {
        Expr::Lit(Literal::Float(v), Some(self.to_type()))
    }

    fn op_name(self, op: &str) -> String {
        format!("{}.{op}", self.prefix())
    }
}

fn u64_lit(v: u64) -> Expr {
    Expr::Lit(Literal::UInt(v), Some(TypeExpr::u64_wrap()))
}

struct Builder<'a> {
    module: &'a mut Module,
    used: HashSet<String>,
    seq: usize,
    reg_seq: usize,
}

impl<'a> Builder<'a> {
    fn new(module: &'a mut Module, seed_names: impl IntoIterator<Item = String>) -> Self {
        Self {
            module,
            used: seed_names.into_iter().collect(),
            seq: 0,
            reg_seq: 0,
        }
    }

    fn fresh(&mut self, hint: &str) -> String {
        let base: String = hint
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        let base = if base.is_empty() { "v" } else { &base };
        loop {
            self.seq += 1;
            let cand = format!("%ad_{}_{base}", self.seq);
            if self.used.insert(cand.clone()) {
                return cand;
            }
        }
    }

    fn fresh_region(&mut self, hint: &str) -> String {
        let clean: String = hint
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
            .to_ascii_uppercase();
        let base = if clean.is_empty() { "R".into() } else { clean };
        loop {
            self.reg_seq += 1;
            let cand = format!("AD_{base}_{}", self.reg_seq);
            if self.used.insert(cand.clone()) {
                return cand;
            }
        }
    }

    fn push(&mut self, nodes: &mut Vec<NodeId>, bindings: Vec<String>, kind: NodeKind) {
        let nid = self.module.alloc_node(Node {
            bindings,
            kind,
            span: Span::default(),
        });
        nodes.push(nid);
    }

    fn prim(
        &mut self,
        nodes: &mut Vec<NodeId>,
        hint: &str,
        name: impl Into<String>,
        sem: Option<OpSem>,
        args: Vec<Expr>,
    ) -> Expr {
        let b = self.fresh(hint);
        self.push(
            nodes,
            vec![b.clone()],
            NodeKind::PrimOp {
                name: name.into(),
                sem,
                args,
            },
        );
        Expr::Var(b)
    }

    fn fbin(&mut self, nodes: &mut Vec<NodeId>, fty: FloatTy, op: &str, a: Expr, b: Expr) -> Expr {
        self.prim(
            nodes,
            op,
            fty.op_name(op),
            Some(OpSem::Float(fty.sem)),
            vec![a, b],
        )
    }

    fn funary(&mut self, nodes: &mut Vec<NodeId>, fty: FloatTy, op: &str, a: Expr) -> Expr {
        let sem = if matches!(op, "neg" | "abs") {
            None
        } else {
            Some(OpSem::Float(fty.sem))
        };
        self.prim(nodes, op, fty.op_name(op), sem, vec![a])
    }

    fn fcmp(&mut self, nodes: &mut Vec<NodeId>, fty: FloatTy, op: &str, a: Expr, b: Expr) -> Expr {
        self.prim(nodes, op, fty.op_name(op), None, vec![a, b])
    }

    fn select(&mut self, nodes: &mut Vec<NodeId>, cond: Expr, t: Expr, f: Expr) -> Expr {
        self.prim(nodes, "sel", "select", None, vec![cond, t, f])
    }

    fn u64_bin(&mut self, nodes: &mut Vec<NodeId>, op: &str, a: Expr, b: Expr) -> Expr {
        let sem = if matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
            None
        } else {
            Some(OpSem::Int(IntSem::Wrap))
        };
        self.prim(nodes, op, format!("u64.{op}"), sem, vec![a, b])
    }

    fn slice_len(&mut self, nodes: &mut Vec<NodeId>, slice: &str) -> Expr {
        let b = self.fresh("len");
        self.push(
            nodes,
            vec![b.clone()],
            NodeKind::SliceLen {
                slice: Expr::Var(slice.to_string()),
            },
        );
        Expr::Var(b)
    }

    fn alloc_slice(
        &mut self,
        nodes: &mut Vec<NodeId>,
        reg_hint: &str,
        len: Expr,
        ty: TypeExpr,
    ) -> (String, String, String) {
        let reg = self.fresh_region(reg_hint);
        let slice = self.fresh(reg_hint);
        let st = self.fresh(&format!("s_{reg_hint}"));
        self.push(
            nodes,
            vec![slice.clone(), st.clone()],
            NodeKind::RegionAlloc {
                region: reg.clone(),
                len,
                elem_ty: ty,
            },
        );
        (reg, slice, st)
    }

    fn freeze_slice(
        &mut self,
        nodes: &mut Vec<NodeId>,
        reg: &str,
        slice: &str,
        st: &str,
        hint: &str,
    ) -> (String, String, String) {
        let freg = self.fresh_region(&format!("{hint}_F"));
        let fslice = self.fresh(&format!("{hint}_r"));
        let fst = self.fresh(&format!("s_{hint}_r"));
        self.push(
            nodes,
            vec![fslice.clone(), fst.clone()],
            NodeKind::RegionFreeze {
                region: reg.to_string(),
                frozen: freg.clone(),
                slice: Expr::Var(slice.to_string()),
                state: Expr::Var(st.to_string()),
            },
        );
        (freg, fslice, fst)
    }
}

// ---------------------------------------------------------------------------
// Inferencia de tipos locales en una región
// ---------------------------------------------------------------------------

fn infer_expr_ty(e: &Expr, env: &HashMap<String, TypeExpr>) -> Option<TypeExpr> {
    match e {
        Expr::Var(v) => env.get(v).cloned(),
        Expr::Lit(_, Some(t)) => Some(t.clone()),
        Expr::Lit(Literal::Bool(_), None) => Some(TypeExpr::Bool),
        Expr::Index(base, _) => match infer_expr_ty(base, env)? {
            TypeExpr::Slice { elem, .. } => Some(*elem),
            _ => None,
        },
        Expr::Field(_, _) | Expr::Lit(_, None) => None,
    }
}

fn infer_node_types(
    module: &Module,
    node: &Node,
    env: &mut HashMap<String, TypeExpr>,
) {
    match &node.kind {
        NodeKind::Const { ty, .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), ty.clone());
            }
        }
        NodeKind::Cast { target_ty, .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), target_ty.clone());
            }
        }
        NodeKind::SliceLen { .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), TypeExpr::u64_wrap());
            }
        }
        NodeKind::SliceSub { slice, .. } => {
            if let Some(b) = node.bindings.first()
                && let Some(t) = infer_expr_ty(slice, env)
            {
                env.insert(b.clone(), t);
            }
        }
        NodeKind::RegionAlloc {
            region, elem_ty, ..
        } => {
            if let [s, st] = node.bindings.as_slice() {
                env.insert(
                    s.clone(),
                    TypeExpr::Slice {
                        region: region.clone(),
                        cap: CapMode::Mut,
                        elem: Box::new(elem_ty.clone()),
                    },
                );
                env.insert(st.clone(), TypeExpr::StateToken(region.clone()));
            }
        }
        NodeKind::RegionFreeze {
            frozen, slice, ..
        } => {
            if let [s, st] = node.bindings.as_slice()
                && let Some(TypeExpr::Slice { elem, .. }) = infer_expr_ty(slice, env)
            {
                env.insert(
                    s.clone(),
                    TypeExpr::Slice {
                        region: frozen.clone(),
                        cap: CapMode::Shr,
                        elem,
                    },
                );
                env.insert(st.clone(), TypeExpr::StateToken(frozen.clone()));
            }
        }
        NodeKind::RegionEscape { .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), TypeExpr::StateToken("world".into()));
            }
        }
        NodeKind::ParFor { out_region, .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), TypeExpr::StateToken(out_region.clone()));
            }
        }
        NodeKind::Fold { acc_ty, .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), acc_ty.clone());
            }
        }
        NodeKind::PrimOp { name, sem, args } => {
            if let Some(b) = node.bindings.first() {
                let ty = if name == "select" {
                    args.get(1).and_then(|a| infer_expr_ty(a, env))
                } else if let Some((prefix, op)) = name.split_once('.') {
                    if matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "is_finite" | "is_nan" | "is_inf") {
                        Some(TypeExpr::Bool)
                    } else {
                        match prefix {
                            "f32" => {
                                let fsem = match sem {
                                    Some(OpSem::Float(s)) => *s,
                                    _ => args
                                        .first()
                                        .and_then(|a| infer_expr_ty(a, env))
                                        .and_then(|t| FloatTy::from_type(&t))
                                        .map_or(FloatSem::Ieee754, |f| f.sem),
                                };
                                Some(TypeExpr::Float {
                                    width: FloatWidth::F32,
                                    sem: fsem,
                                })
                            }
                            "f64" => {
                                let fsem = match sem {
                                    Some(OpSem::Float(s)) => *s,
                                    _ => args
                                        .first()
                                        .and_then(|a| infer_expr_ty(a, env))
                                        .and_then(|t| FloatTy::from_type(&t))
                                        .map_or(FloatSem::Ieee754, |f| f.sem),
                                };
                                Some(TypeExpr::Float {
                                    width: FloatWidth::F64,
                                    sem: fsem,
                                })
                            }
                            "u64" => Some(TypeExpr::u64_wrap()),
                            "i64" => Some(TypeExpr::Int {
                                signed: true,
                                width: IntWidth::W64,
                                sem: IntSem::Wrap,
                            }),
                            "u32" => Some(TypeExpr::Int {
                                signed: false,
                                width: IntWidth::W32,
                                sem: IntSem::Wrap,
                            }),
                            "i32" => Some(TypeExpr::Int {
                                signed: true,
                                width: IntWidth::W32,
                                sem: IntSem::Wrap,
                            }),
                            "bool" => Some(TypeExpr::Bool),
                            _ => args.first().and_then(|a| infer_expr_ty(a, env)),
                        }
                    }
                } else {
                    None
                };
                if let Some(t) = ty {
                    env.insert(b.clone(), t);
                }
            }
        }
        NodeKind::Gamma { then_region, .. } => {
            let mut sub_env = env.clone();
            populate_region_types(module, *then_region, &mut sub_env);
            if let Terminator::Yield(items) = &module.region(*then_region).term {
                for (b, (_, e)) in node.bindings.iter().zip(items) {
                    if let Some(t) = infer_expr_ty(e, &sub_env) {
                        env.insert(b.clone(), t);
                    }
                }
            }
        }
        NodeKind::Load { slice, region, .. } => {
            if let [v, st] = node.bindings.as_slice() {
                if let Some(TypeExpr::Slice { elem, .. }) = infer_expr_ty(slice, env) {
                    env.insert(v.clone(), *elem);
                }
                env.insert(st.clone(), TypeExpr::StateToken(region.clone()));
            }
        }
        NodeKind::Store { region, .. } => {
            if let Some(b) = node.bindings.first() {
                env.insert(b.clone(), TypeExpr::StateToken(region.clone()));
            }
        }
        NodeKind::Call { callee, .. } => {
            if let Some(f) = module.find_function(callee) {
                for (b, (_, rty)) in node.bindings.iter().zip(&f.returns) {
                    env.insert(b.clone(), rty.clone());
                }
            }
        }
        _ => {}
    }
}

fn populate_region_types(module: &Module, rid: RegionId, env: &mut HashMap<String, TypeExpr>) {
    for &nid in &module.region(rid).nodes {
        infer_node_types(module, module.node(nid), env);
    }
}

// ---------------------------------------------------------------------------
// Sustitución y clonación higiénica (inlining de helpers puros y recomputación)
// ---------------------------------------------------------------------------

fn subst_expr(e: &mut Expr, map: &HashMap<String, Expr>) {
    match e {
        Expr::Var(v) => {
            if let Some(rep) = map.get(v) {
                *e = rep.clone();
            }
        }
        Expr::Index(b, i) => {
            subst_expr(b, map);
            subst_expr(i, map);
        }
        Expr::Field(b, _) => subst_expr(b, map),
        Expr::Lit(_, _) => {}
    }
}

fn subst_kind(kind: &mut NodeKind, map: &HashMap<String, Expr>) {
    match kind {
        NodeKind::PrimOp { args, .. }
        | NodeKind::Call { args, .. }
        | NodeKind::ForeignCall { args, .. }
        | NodeKind::Io { args, .. } => {
            for a in args {
                subst_expr(a, map);
            }
        }
        NodeKind::Cast { value, .. } => subst_expr(value, map),
        NodeKind::FieldGet { base, .. } => subst_expr(base, map),
        NodeKind::SliceLen { slice } => subst_expr(slice, map),
        NodeKind::SliceSub { slice, at, len } => {
            subst_expr(slice, map);
            subst_expr(at, map);
            subst_expr(len, map);
        }
        NodeKind::Load {
            slice,
            index,
            state,
            ..
        } => {
            subst_expr(slice, map);
            subst_expr(index, map);
            subst_expr(state, map);
        }
        NodeKind::Store {
            slice,
            index,
            value,
            state,
            ..
        } => {
            subst_expr(slice, map);
            subst_expr(index, map);
            subst_expr(value, map);
            subst_expr(state, map);
        }
        NodeKind::RegionAlloc { len, .. } => subst_expr(len, map),
        NodeKind::RegionFreeze { slice, state, .. } => {
            subst_expr(slice, map);
            subst_expr(state, map);
        }
        NodeKind::RegionEscape {
            state, world_state, ..
        } => {
            subst_expr(state, map);
            subst_expr(world_state, map);
        }
        NodeKind::Gamma { cond, .. } => subst_expr(cond, map),
        NodeKind::ParFor {
            out_slice,
            out_state,
            ..
        } => {
            subst_expr(out_slice, map);
            subst_expr(out_state, map);
        }
        NodeKind::Fold {
            start,
            end,
            init,
            lend,
            ..
        } => {
            subst_expr(start, map);
            subst_expr(end, map);
            subst_expr(init, map);
            for l in lend {
                subst_expr(l, map);
            }
        }
        NodeKind::ThetaWhile { max, inits, .. } => {
            subst_expr(max, map);
            for i in inits {
                subst_expr(i, map);
            }
        }
        _ => {}
    }
}

fn clone_region_into(
    b: &mut Builder<'_>,
    rid: RegionId,
    subst: &mut HashMap<String, Expr>,
    out_nodes: &mut Vec<NodeId>,
) -> Vec<Expr> {
    let reg = b.module.region(rid).clone();
    for nid in reg.nodes {
        let mut node = b.module.node(nid).clone();
        subst_kind(&mut node.kind, subst);
        match &mut node.kind {
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => {
                for br in [then_region, else_region] {
                    let mut bsub = subst.clone();
                    let mut bnodes = Vec::new();
                    let ys = clone_region_into(b, *br, &mut bsub, &mut bnodes);
                    let r = b.module.alloc_region(Region {
                        nodes: bnodes,
                        hints: vec![],
                        term: Terminator::Yield(ys.into_iter().map(|e| (None, e)).collect()),
                        term_at: Default::default(),
                    });
                    *br = r;
                }
            }
            NodeKind::Fold { idx_var, body, .. } => {
                let mut fsub = subst.clone();
                let new_iv = b.fresh(idx_var);
                fsub.insert(idx_var.clone(), Expr::Var(new_iv.clone()));
                *idx_var = new_iv;
                let mut fnodes = Vec::new();
                let ys = clone_region_into(b, *body, &mut fsub, &mut fnodes);
                *body = b.module.alloc_region(Region {
                    nodes: fnodes,
                    hints: vec![],
                    term: Terminator::Yield(ys.into_iter().map(|e| (None, e)).collect()),
                    term_at: Default::default(),
                });
            }
            _ => {}
        }
        let mut new_binds = Vec::with_capacity(node.bindings.len());
        for old in &node.bindings {
            let nb = b.fresh(old);
            subst.insert(old.clone(), Expr::Var(nb.clone()));
            new_binds.push(nb);
        }
        node.bindings = new_binds;
        let new_nid = b.module.alloc_node(node);
        out_nodes.push(new_nid);
    }
    match reg.term {
        Terminator::Return(mut es) => {
            for e in &mut es {
                subst_expr(e, subst);
            }
            es
        }
        Terminator::Yield(mut items) => items
            .drain(..)
            .map(|(_, mut e)| {
                subst_expr(&mut e, subst);
                e
            })
            .collect(),
    }
}

/// Expande en línea llamadas escalares puras dentro de una región (y subregiones)
/// para que la diferenciación inversa vea el cuerpo completo de cualquier helper.
fn inline_pure_calls_region(b: &mut Builder<'_>, rid: RegionId, depth: usize) -> RegionId {
    if depth > 8 {
        return rid;
    }
    let reg = b.module.region(rid).clone();
    let mut new_nodes = Vec::with_capacity(reg.nodes.len());
    let mut alias: HashMap<String, Expr> = HashMap::new();

    for nid in reg.nodes {
        let mut node = b.module.node(nid).clone();
        subst_kind(&mut node.kind, &alias);

        if let NodeKind::Call {
            callee,
            region_args,
            args,
            lend,
        } = &node.kind
            && region_args.is_empty()
            && lend.is_empty()
            && let Some(target_fn) = b.module.find_function(callee).cloned()
            && target_fn.region_params.is_empty()
        {
            let inlined_body = inline_pure_calls_region(b, target_fn.body, depth + 1);
            let mut subst = HashMap::new();
            for ((pname, _), arg) in target_fn.params.iter().zip(args) {
                subst.insert(pname.clone(), arg.clone());
            }
            let rets = clone_region_into(b, inlined_body, &mut subst, &mut new_nodes);
            for (bind, val) in node.bindings.iter().zip(rets) {
                alias.insert(bind.clone(), val);
            }
            continue;
        }

        match &mut node.kind {
            NodeKind::ParFor { body, .. } | NodeKind::Fold { body, .. } => {
                let mut sub = alias.clone();
                if !sub.is_empty() {
                    let mut tmp = Vec::new();
                    let ys = clone_region_into(b, *body, &mut sub, &mut tmp);
                    *body = b.module.alloc_region(Region {
                        nodes: tmp,
                        hints: vec![],
                        term: Terminator::Yield(ys.into_iter().map(|e| (None, e)).collect()),
                        term_at: Default::default(),
                    });
                }
                *body = inline_pure_calls_region(b, *body, depth + 1);
            }
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => {
                *then_region = inline_pure_calls_region(b, *then_region, depth + 1);
                *else_region = inline_pure_calls_region(b, *else_region, depth + 1);
            }
            _ => {}
        }

        let new_nid = b.module.alloc_node(node);
        new_nodes.push(new_nid);
    }

    let mut term = reg.term;
    if !alias.is_empty() {
        match &mut term {
            Terminator::Return(es) => {
                for e in es {
                    subst_expr(e, &alias);
                }
            }
            Terminator::Yield(items) => {
                for (_, e) in items {
                    subst_expr(e, &alias);
                }
            }
        }
    }

    b.module.alloc_region(Region {
        nodes: new_nodes,
        hints: reg.hints,
        term,
        term_at: reg.term_at,
    })
}

// ---------------------------------------------------------------------------
// Diferenciación inversa de regiones escalares (primitivas, cast, gamma, fold)
// ---------------------------------------------------------------------------

/// Contribución de gradiente a una lectura `slice[idx]` generada al diferenciar una región.
#[derive(Clone, Debug)]
struct SliceReadGrad {
    slice: String,
    index: Expr,
    cotangent: Expr,
    fty: FloatTy,
}

#[derive(Default)]
struct ScalarRevResult {
    /// Cotangentes acumulados por variable escalar (externa o parámetro).
    var_grads: HashMap<String, Expr>,
    /// Cotangentes de lecturas directas `slice[idx]` en el nivel actual.
    slice_grads: Vec<SliceReadGrad>,
    /// Cotangentes recibidos por nodos `Fold` locales (`binding -> cotangent`).
    fold_grads: Vec<(NodeId, Expr)>,
}

fn add_grad(
    b: &mut Builder<'_>,
    nodes: &mut Vec<NodeId>,
    grads: &mut HashMap<String, Expr>,
    var: &str,
    contrib: Expr,
    fty: FloatTy,
) {
    if let Some(prev) = grads.get(var).cloned() {
        let sum = b.fbin(nodes, fty, "add", prev, contrib);
        grads.insert(var.to_string(), sum);
    } else {
        grads.insert(var.to_string(), contrib);
    }
}

fn acc_expr_grad(
    b: &mut Builder<'_>,
    nodes: &mut Vec<NodeId>,
    res: &mut ScalarRevResult,
    e: &Expr,
    cotangent: Expr,
    fty: FloatTy,
) {
    match e {
        Expr::Var(v) => add_grad(b, nodes, &mut res.var_grads, v, cotangent, fty),
        Expr::Index(base, idx) => {
            if let Expr::Var(s) = base.as_ref() {
                res.slice_grads.push(SliceReadGrad {
                    slice: s.clone(),
                    index: (**idx).clone(),
                    cotangent,
                    fty,
                });
            }
        }
        Expr::Lit(_, _) | Expr::Field(_, _) => {}
    }
}

/// Diferencia en modo inverso los nodos escalares de `rid` (con los valores primales ya en ámbito),
/// propagando los cotangentes `seed_grads` hacia atrás.
/// Los nodos `Fold` dentro de `rid` se registran en `res.fold_grads` si se solicita `defer_folds`,
/// o se diferencian en línea si `defer_folds == false`.
fn reverse_scalar_nodes(
    b: &mut Builder<'_>,
    nodes_in: &[NodeId],
    env: &HashMap<String, TypeExpr>,
    seed: HashMap<String, Expr>,
    out_nodes: &mut Vec<NodeId>,
    defer_folds: bool,
) -> Result<ScalarRevResult, String> {
    let mut res = ScalarRevResult {
        var_grads: seed,
        slice_grads: Vec::new(),
        fold_grads: Vec::new(),
    };

    for &nid in nodes_in.iter().rev() {
        let node = b.module.node(nid).clone();
        match &node.kind {
            NodeKind::Const { .. }
            | NodeKind::SliceLen { .. }
            | NodeKind::SliceSub { .. }
            | NodeKind::RegionAlloc { .. }
            | NodeKind::RegionFreeze { .. }
            | NodeKind::RegionEscape { .. } => {}

            NodeKind::PrimOp { name, args, .. } => {
                let Some(y_var) = node.bindings.first() else {
                    continue;
                };
                let Some(dy) = res.var_grads.remove(y_var) else {
                    continue;
                };
                let Some(y_ty) = env.get(y_var).and_then(FloatTy::from_type) else {
                    continue;
                };
                let y = Expr::Var(y_var.clone());

                if name == "select" {
                    let cond = args[0].clone();
                    let zero = y_ty.lit(0.0);
                    let da = b.select(out_nodes, cond.clone(), dy.clone(), zero.clone());
                    let db = b.select(out_nodes, cond, zero, dy);
                    acc_expr_grad(b, out_nodes, &mut res, &args[1], da, y_ty);
                    acc_expr_grad(b, out_nodes, &mut res, &args[2], db, y_ty);
                    continue;
                }

                let op = name.rsplit('.').next().unwrap_or("");
                match op {
                    "add" => {
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], dy.clone(), y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], dy, y_ty);
                    }
                    "sub" => {
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], dy.clone(), y_ty);
                        let ndy = b.funary(out_nodes, y_ty, "neg", dy);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], ndy, y_ty);
                    }
                    "mul" => {
                        let da = b.fbin(out_nodes, y_ty, "mul", dy.clone(), args[1].clone());
                        let db = b.fbin(out_nodes, y_ty, "mul", dy, args[0].clone());
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                    }
                    "div" => {
                        let da = b.fbin(out_nodes, y_ty, "div", dy.clone(), args[1].clone());
                        let num = b.fbin(out_nodes, y_ty, "mul", dy, args[0].clone());
                        let nnum = b.funary(out_nodes, y_ty, "neg", num);
                        let b2 = b.fbin(out_nodes, y_ty, "mul", args[1].clone(), args[1].clone());
                        let db = b.fbin(out_nodes, y_ty, "div", nnum, b2);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                    }
                    "fma" => {
                        let da = b.fbin(out_nodes, y_ty, "mul", dy.clone(), args[1].clone());
                        let db = b.fbin(out_nodes, y_ty, "mul", dy.clone(), args[0].clone());
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[2], dy, y_ty);
                    }
                    "neg" => {
                        let da = b.funary(out_nodes, y_ty, "neg", dy);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                    }
                    "abs" => {
                        let ge0 = b.fcmp(out_nodes, y_ty, "ge", args[0].clone(), y_ty.lit(0.0));
                        let ndy = b.funary(out_nodes, y_ty, "neg", dy.clone());
                        let da = b.select(out_nodes, ge0, dy, ndy);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                    }
                    "sqrt" => {
                        let two_y = b.fbin(out_nodes, y_ty, "mul", y_ty.lit(2.0), y);
                        let da = b.fbin(out_nodes, y_ty, "div", dy, two_y);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                    }
                    "exp" => {
                        let da = b.fbin(out_nodes, y_ty, "mul", dy, y);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                    }
                    "log" => {
                        let da = b.fbin(out_nodes, y_ty, "div", dy, args[0].clone());
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                    }
                    "pow" => {
                        // d(a^b)/da = b * a^(b-1) = b * y / a; d(a^b)/db = y * log(a)
                        let b_y = b.fbin(out_nodes, y_ty, "mul", args[1].clone(), y.clone());
                        let da0 = b.fbin(out_nodes, y_ty, "div", b_y, args[0].clone());
                        let da = b.fbin(out_nodes, y_ty, "mul", dy.clone(), da0);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        if !matches!(args[1], Expr::Lit(_, _)) {
                            let la = b.funary(out_nodes, y_ty, "log", args[0].clone());
                            let db0 = b.fbin(out_nodes, y_ty, "mul", y, la);
                            let db = b.fbin(out_nodes, y_ty, "mul", dy, db0);
                            acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                        }
                    }
                    "max" => {
                        let cond = b.fcmp(out_nodes, y_ty, "ge", args[0].clone(), args[1].clone());
                        let zero = y_ty.lit(0.0);
                        let da = b.select(out_nodes, cond.clone(), dy.clone(), zero.clone());
                        let db = b.select(out_nodes, cond, zero, dy);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                    }
                    "min" => {
                        let cond = b.fcmp(out_nodes, y_ty, "le", args[0].clone(), args[1].clone());
                        let zero = y_ty.lit(0.0);
                        let da = b.select(out_nodes, cond.clone(), dy.clone(), zero.clone());
                        let db = b.select(out_nodes, cond, zero, dy);
                        acc_expr_grad(b, out_nodes, &mut res, &args[0], da, y_ty);
                        acc_expr_grad(b, out_nodes, &mut res, &args[1], db, y_ty);
                    }
                    "floor" | "ceil" => {} // derivada casi en todas partes 0
                    other => {
                        return Err(format!(
                            "autodiff: primitiva flotante no diferenciable `{name}` ({other})"
                        ));
                    }
                }
            }

            NodeKind::Cast { value, .. } => {
                let Some(y_var) = node.bindings.first() else {
                    continue;
                };
                let Some(dy) = res.var_grads.remove(y_var) else {
                    continue;
                };
                if let Some(src_ty) = infer_expr_ty(value, env)
                    && let Some(src_fty) = FloatTy::from_type(&src_ty)
                {
                    let cast_b = b.fresh("dcast");
                    b.push(
                        out_nodes,
                        vec![cast_b.clone()],
                        NodeKind::Cast {
                            target_ty: src_ty,
                            value: dy,
                        },
                    );
                    acc_expr_grad(b, out_nodes, &mut res, value, Expr::Var(cast_b), src_fty);
                }
            }

            NodeKind::Gamma {
                cond,
                then_region,
                else_region,
            } => {
                // Recoger los cotangentes de salida de `gamma`.
                let mut out_cotangents: Vec<(usize, Expr, FloatTy)> = Vec::new();
                for (i, bind) in node.bindings.iter().enumerate() {
                    if let Some(dy) = res.var_grads.remove(bind)
                        && let Some(fty) = env.get(bind).and_then(FloatTy::from_type)
                    {
                        out_cotangents.push((i, dy, fty));
                    }
                }
                if out_cotangents.is_empty() {
                    continue;
                }

                // Diferenciar ambas ramas recomputando sus primales locales dentro del gamma inverso.
                let (t_nodes, t_rev) =
                    reverse_gamma_branch(b, *then_region, env, &out_cotangents)?;
                let (e_nodes, e_rev) =
                    reverse_gamma_branch(b, *else_region, env, &out_cotangents)?;

                if !t_rev.slice_grads.is_empty() || !e_rev.slice_grads.is_empty() {
                    // Si alguna rama lee slices, propagarlos con condición `cond` / `!cond`.
                    for sg in t_rev.slice_grads {
                        let masked = b.select(out_nodes, cond.clone(), sg.cotangent, sg.fty.lit(0.0));
                        res.slice_grads.push(SliceReadGrad {
                            cotangent: masked,
                            ..sg
                        });
                    }
                    for sg in e_rev.slice_grads {
                        let masked = b.select(out_nodes, cond.clone(), sg.fty.lit(0.0), sg.cotangent);
                        res.slice_grads.push(SliceReadGrad {
                            cotangent: masked,
                            ..sg
                        });
                    }
                }

                // Unir el conjunto ordenado de variables externas diferenciables tocadas por alguna rama.
                let mut touched: BTreeMap<String, FloatTy> = BTreeMap::new();
                for k in t_rev.var_grads.keys().chain(e_rev.var_grads.keys()) {
                    if let Some(fty) = env.get(k).and_then(FloatTy::from_type) {
                        touched.insert(k.clone(), fty);
                    }
                }
                if touched.is_empty() {
                    continue;
                }

                let mut t_yield = Vec::with_capacity(touched.len());
                let mut e_yield = Vec::with_capacity(touched.len());
                let mut gamma_binds = Vec::with_capacity(touched.len());
                let touched_vec: Vec<(String, FloatTy)> = touched.into_iter().collect();
                for (v, fty) in &touched_vec {
                    t_yield.push((
                        None,
                        t_rev.var_grads.get(v).cloned().unwrap_or_else(|| fty.lit(0.0)),
                    ));
                    e_yield.push((
                        None,
                        e_rev.var_grads.get(v).cloned().unwrap_or_else(|| fty.lit(0.0)),
                    ));
                    gamma_binds.push(b.fresh(&format!("dg_{}", v.trim_start_matches('%'))));
                }

                let t_reg = b.module.alloc_region(Region {
                    nodes: t_nodes,
                    hints: vec![],
                    term: Terminator::Yield(t_yield),
                    term_at: Default::default(),
                });
                let e_reg = b.module.alloc_region(Region {
                    nodes: e_nodes,
                    hints: vec![],
                    term: Terminator::Yield(e_yield),
                    term_at: Default::default(),
                });
                b.push(
                    out_nodes,
                    gamma_binds.clone(),
                    NodeKind::Gamma {
                        cond: cond.clone(),
                        then_region: t_reg,
                        else_region: e_reg,
                    },
                );
                for ((v, fty), gb) in touched_vec.into_iter().zip(gamma_binds) {
                    add_grad(b, out_nodes, &mut res.var_grads, &v, Expr::Var(gb), fty);
                }
            }

            NodeKind::Fold {
                op,
                acc_ty,
                start,
                end,
                init,
                idx_var,
                body,
                ..
            } => {
                let Some(f_var) = node.bindings.first() else {
                    continue;
                };
                let Some(df) = res.var_grads.remove(f_var) else {
                    continue;
                };
                let Some(fty) = FloatTy::from_type(acc_ty) else {
                    continue;
                };
                if defer_folds {
                    res.fold_grads.push((nid, df.clone()));
                }
                // Propagar siempre cotangentes escalares (`init` y dependencias escalares externas
                // como `%mx` usado dentro de un `fold` posterior, p. ej. log-sum-exp / softmax).
                match op {
                    ReduceOp::Add => {
                        acc_expr_grad(b, out_nodes, &mut res, init, df.clone(), fty);
                    }
                    ReduceOp::Max => {
                        let eq = b.fcmp(out_nodes, fty, "eq", init.clone(), Expr::Var(f_var.clone()));
                        let di = b.select(out_nodes, eq, df.clone(), fty.lit(0.0));
                        acc_expr_grad(b, out_nodes, &mut res, init, di, fty);
                    }
                    ReduceOp::Mul => {
                        let prod = b.fbin(out_nodes, fty, "mul", df.clone(), Expr::Var(f_var.clone()));
                        let di = b.fbin(out_nodes, fty, "div", prod, init.clone());
                        acc_expr_grad(b, out_nodes, &mut res, init, di, fty);
                    }
                    _ => {
                        return Err(format!("autodiff: reducción fold<{op:?}> no soportada"));
                    }
                }
                // Si el cuerpo del fold depende de variables escalares flotantes externas, emitir un fold
                // inverso por cada variable escalar tocada.
                let mut f_env = env.clone();
                f_env.insert(idx_var.clone(), TypeExpr::u64_wrap());
                populate_region_types(b.module, *body, &mut f_env);
                let probe_vars = collect_fold_scalar_deps(b.module, *body, env);
                for (dep_var, dep_fty) in probe_vars {
                    let mut fnodes = Vec::new();
                    let new_k = b.fresh(idx_var);
                    let mut sub = HashMap::new();
                    sub.insert(idx_var.clone(), Expr::Var(new_k.clone()));
                    let ys = clone_region_into(b, *body, &mut sub, &mut fnodes);
                    let elem_e = ys[0].clone();
                    let mut local_env = env.clone();
                    local_env.insert(new_k.clone(), TypeExpr::u64_wrap());
                    for &fnid in &fnodes {
                        infer_node_types(b.module, b.module.node(fnid), &mut local_env);
                    }
                    let d_elem = fold_elem_cotangent(b, &mut fnodes, *op, fty, &elem_e, &Expr::Var(f_var.clone()), &df)?;
                    let mut inner_seed = HashMap::new();
                    let mut inner_slice = Vec::new();
                    match &elem_e {
                        Expr::Var(v) => {
                            inner_seed.insert(v.clone(), d_elem);
                        }
                        Expr::Index(base, idx) => {
                            if let Expr::Var(s) = base.as_ref() {
                                inner_slice.push(SliceReadGrad {
                                    slice: s.clone(),
                                    index: (**idx).clone(),
                                    cotangent: d_elem,
                                    fty,
                                });
                            }
                        }
                        _ => {}
                    }
                    let fnodes_snap = fnodes.clone();
                    let sub_rev = reverse_scalar_nodes(b, &fnodes_snap, &local_env, inner_seed, &mut fnodes, false)?;
                    let _ = inner_slice;
                    let contrib = sub_rev
                        .var_grads
                        .get(&dep_var)
                        .cloned()
                        .unwrap_or_else(|| dep_fty.lit(0.0));
                    let fbody = b.module.alloc_region(Region {
                        nodes: fnodes,
                        hints: vec![],
                        term: Terminator::Yield(vec![(None, contrib)]),
                        term_at: Default::default(),
                    });
                    let acc_name = b.fresh(&format!("df_{}", dep_var.trim_start_matches('%')));
                    b.push(
                        out_nodes,
                        vec![acc_name.clone()],
                        NodeKind::Fold {
                            op: ReduceOp::Add,
                            acc_ty: dep_fty.to_type(),
                            start: start.clone(),
                            end: end.clone(),
                            init: dep_fty.lit(0.0),
                            idx_var: new_k,
                            body: fbody,
                            lend: vec![],
                        },
                    );
                    add_grad(b, out_nodes, &mut res.var_grads, &dep_var, Expr::Var(acc_name), dep_fty);
                }
            }

            _ => {}
        }
    }

    Ok(res)
}

fn fold_elem_cotangent(
    b: &mut Builder<'_>,
    nodes: &mut Vec<NodeId>,
    op: ReduceOp,
    fty: FloatTy,
    elem_e: &Expr,
    fold_val: &Expr,
    df: &Expr,
) -> Result<Expr, String> {
    match op {
        ReduceOp::Add => Ok(df.clone()),
        ReduceOp::Max => {
            let eq = b.fcmp(nodes, fty, "eq", elem_e.clone(), fold_val.clone());
            Ok(b.select(nodes, eq, df.clone(), fty.lit(0.0)))
        }
        ReduceOp::Mul => {
            let num = b.fbin(nodes, fty, "mul", df.clone(), fold_val.clone());
            Ok(b.fbin(nodes, fty, "div", num, elem_e.clone()))
        }
        _ => Err(format!("autodiff: reducción fold<{op:?}> no soportada")),
    }
}

fn collect_fold_scalar_deps(
    module: &Module,
    rid: RegionId,
    outer_env: &HashMap<String, TypeExpr>,
) -> Vec<(String, FloatTy)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    fn walk(
        module: &Module,
        rid: RegionId,
        outer_env: &HashMap<String, TypeExpr>,
        seen: &mut HashSet<String>,
        out: &mut Vec<(String, FloatTy)>,
    ) {
        let reg = module.region(rid);
        for &nid in &reg.nodes {
            let k = &module.node(nid).kind;
            for_each_expr_in_kind(k, &mut |e| {
                let mut vs = Vec::new();
                collect_expr_vars(e, &mut vs);
                for v in vs {
                    if let Some(fty) = outer_env.get(&v).and_then(FloatTy::from_type)
                        && seen.insert(v.clone())
                    {
                        out.push((v, fty));
                    }
                }
            });
            for sub in child_regions(k) {
                walk(module, sub, outer_env, seen, out);
            }
        }
        let mut visit = |e: &Expr| {
            let mut vs = Vec::new();
            collect_expr_vars(e, &mut vs);
            for v in vs {
                if let Some(fty) = outer_env.get(&v).and_then(FloatTy::from_type)
                    && seen.insert(v.clone())
                {
                    out.push((v, fty));
                }
            }
        };
        match &reg.term {
            Terminator::Return(es) => es.iter().for_each(&mut visit),
            Terminator::Yield(items) => items.iter().for_each(|(_, e)| visit(e)),
        }
    }
    walk(module, rid, outer_env, &mut seen, &mut out);
    out
}

fn reverse_gamma_branch(
    b: &mut Builder<'_>,
    branch_rid: RegionId,
    outer_env: &HashMap<String, TypeExpr>,
    out_cotangents: &[(usize, Expr, FloatTy)],
) -> Result<(Vec<NodeId>, ScalarRevResult), String> {
    let mut bnodes = Vec::new();
    let mut sub = HashMap::new();
    let ys = clone_region_into(b, branch_rid, &mut sub, &mut bnodes);
    let mut local_env = outer_env.clone();
    for &nid in &bnodes {
        infer_node_types(b.module, b.module.node(nid), &mut local_env);
    }
    let mut seed = HashMap::new();
    let mut extra_slices = Vec::new();
    for (idx, dy, fty) in out_cotangents {
        if let Some(e) = ys.get(*idx) {
            match e {
                Expr::Var(v) => add_grad(b, &mut bnodes, &mut seed, v, dy.clone(), *fty),
                Expr::Index(base, idx_e) => {
                    if let Expr::Var(s) = base.as_ref() {
                        extra_slices.push(SliceReadGrad {
                            slice: s.clone(),
                            index: (**idx_e).clone(),
                            cotangent: dy.clone(),
                            fty: *fty,
                        });
                    }
                }
                _ => {}
            }
        }
    }
    let bnodes_snap = bnodes.clone();
    let mut rev = reverse_scalar_nodes(b, &bnodes_snap, &local_env, seed, &mut bnodes, false)?;
    rev.slice_grads.extend(extra_slices);
    Ok((bnodes, rev))
}

// ---------------------------------------------------------------------------
// Reconocimiento estructural de índices afines en `par_for` / `fold`
// ---------------------------------------------------------------------------

/// Forma estructural de un índice entero dentro de un `par_for` (`idx_var = %i`)
/// y un `fold` opcional (`k_var = %k`).
#[derive(Clone, Debug)]
enum IdxPattern {
    /// Directo 1:1 (`%i`).
    Direct,
    /// Fila de descomposición 2D: `%i / stride`.
    Row { stride: Expr },
    /// Columna de descomposición 2D: `%i % stride`.
    Col { stride: Expr },
    /// Fila × K + k: `(%i / N) * K + %k` (o `%i * K + %k` si no hay descomposición 2D).
    RowK {
        n_stride: Option<Expr>,
        k_stride: Expr,
    },
    /// Columna × K + k: `(%i % N) * K + %k`.
    ColK { n_stride: Expr, k_stride: Expr },
    /// Genérico (gather/scatter arbitrario).
    General,
}

fn classify_index(
    expr: &Expr,
    iv: &str,
    k_var: Option<&str>,
    defs: &HashMap<String, NodeKind>,
) -> IdxPattern {
    // Auxiliar: ¿es `e` exactamente `v`?
    let is_var = |e: &Expr, name: &str| matches!(e, Expr::Var(s) if s == name);

    // Auxiliar: ¿es `e` una división `iv / N` o residuo `iv % N`?
    let as_div = |e: &Expr| -> Option<Expr> {
        let Expr::Var(v) = e else { return None };
        let NodeKind::PrimOp { name, args, .. } = defs.get(v)? else {
            return None;
        };
        if name == "u64.div" && args.len() == 2 && is_var(&args[0], iv) {
            Some(args[1].clone())
        } else {
            None
        }
    };
    let as_rem = |e: &Expr| -> Option<Expr> {
        let Expr::Var(v) = e else { return None };
        let NodeKind::PrimOp { name, args, .. } = defs.get(v)? else {
            return None;
        };
        if name == "u64.rem" && args.len() == 2 && is_var(&args[0], iv) {
            Some(args[1].clone())
        } else {
            None
        }
    };
    let as_mul = |e: &Expr| -> Option<(Expr, Expr)> {
        let Expr::Var(v) = e else { return None };
        let NodeKind::PrimOp { name, args, .. } = defs.get(v)? else {
            return None;
        };
        if name == "u64.mul" && args.len() == 2 {
            Some((args[0].clone(), args[1].clone()))
        } else {
            None
        }
    };

    if k_var.is_none() {
        if is_var(expr, iv) {
            return IdxPattern::Direct;
        }
        if let Some(stride) = as_div(expr) {
            return IdxPattern::Row { stride };
        }
        if let Some(stride) = as_rem(expr) {
            return IdxPattern::Col { stride };
        }
        return IdxPattern::General;
    }

    let kv = k_var.unwrap();
    let Expr::Var(v) = expr else {
        return IdxPattern::General;
    };
    let Some(NodeKind::PrimOp { name, args, .. }) = defs.get(v) else {
        return IdxPattern::General;
    };
    if name != "u64.add" || args.len() != 2 {
        return IdxPattern::General;
    }
    let base = if is_var(&args[1], kv) {
        &args[0]
    } else if is_var(&args[0], kv) {
        &args[1]
    } else {
        return IdxPattern::General;
    };

    if let Some((a, b)) = as_mul(base) {
        // Caso `%i * K + %k`
        if is_var(&a, iv) {
            return IdxPattern::RowK {
                n_stride: None,
                k_stride: b,
            };
        }
        if is_var(&b, iv) {
            return IdxPattern::RowK {
                n_stride: None,
                k_stride: a,
            };
        }
        // Caso `(%i / N) * K + %k`
        if let Some(n) = as_div(&a) {
            return IdxPattern::RowK {
                n_stride: Some(n),
                k_stride: b,
            };
        }
        if let Some(n) = as_div(&b) {
            return IdxPattern::RowK {
                n_stride: Some(n),
                k_stride: a,
            };
        }
        // Caso `(%i % N) * K + %k`
        if let Some(n) = as_rem(&a) {
            return IdxPattern::ColK {
                n_stride: n,
                k_stride: b,
            };
        }
        if let Some(n) = as_rem(&b) {
            return IdxPattern::ColK {
                n_stride: n,
                k_stride: a,
            };
        }
    }

    IdxPattern::General
}

/// Detecta una contracción bilineal pura `fold<+, F>(0..K, init = 0) |%k| { a[idx_a] * b[idx_b] }`
/// (para bajar ambos gradientes a GEMMs paralelos reconocibles por `osir-llvm::auto_gemm`).
struct BilinearGemm {
    k_end: Expr,
    n_stride: Expr,
    a_slice: String,
    b_slice: String,
    fty: FloatTy,
}

fn detect_bilinear_gemm(
    module: &Module,
    fold_node: &Node,
    par_iv: &str,
    par_defs: &HashMap<String, NodeKind>,
) -> Option<BilinearGemm> {
    let NodeKind::Fold {
        op: ReduceOp::Add,
        acc_ty,
        start,
        end,
        init,
        idx_var: k_var,
        body,
        ..
    } = &fold_node.kind
    else {
        return None;
    };
    let fty = FloatTy::from_type(acc_ty)?;
    if !matches!(start, Expr::Lit(Literal::UInt(0), _))
        || !matches!(init, Expr::Lit(Literal::Float(v), _) if *v == 0.0)
    {
        return None;
    }

    let reg = module.region(*body);
    let Terminator::Yield(items) = &reg.term else {
        return None;
    };
    if items.len() != 1 {
        return None;
    }
    let mut defs = par_defs.clone();
    for &nid in &reg.nodes {
        let n = module.node(nid);
        if let Some(b) = n.bindings.first() {
            defs.insert(b.clone(), n.kind.clone());
        }
    }

    // Buscar el producto `f32.mul(s1[idx1], s2[idx2])` que produce el yield.
    let Expr::Var(y_var) = &items[0].1 else {
        return None;
    };
    let NodeKind::PrimOp { name, args, .. } = defs.get(y_var)? else {
        return None;
    };
    if name.rsplit('.').next() != Some("mul") || args.len() != 2 {
        return None;
    }
    let (Expr::Index(b0, i0), Expr::Index(b1, i1)) = (&args[0], &args[1]) else {
        return None;
    };
    let (Expr::Var(s0), Expr::Var(s1)) = (b0.as_ref(), b1.as_ref()) else {
        return None;
    };

    let p0 = classify_index(i0, par_iv, Some(k_var), &defs);
    let p1 = classify_index(i1, par_iv, Some(k_var), &defs);

    match (p0, p1) {
        (
            IdxPattern::RowK {
                n_stride: Some(n1),
                k_stride: k1,
            },
            IdxPattern::ColK {
                n_stride: n2,
                k_stride: k2,
            },
        ) if n1 == n2 && k1 == *end && k2 == *end => Some(BilinearGemm {
            k_end: end.clone(),
            n_stride: n1,
            a_slice: s0.clone(),
            b_slice: s1.clone(),
            fty,
        }),
        (
            IdxPattern::ColK {
                n_stride: n1,
                k_stride: k1,
            },
            IdxPattern::RowK {
                n_stride: Some(n2),
                k_stride: k2,
            },
        ) if n1 == n2 && k1 == *end && k2 == *end => Some(BilinearGemm {
            k_end: end.clone(),
            n_stride: n1,
            a_slice: s1.clone(),
            b_slice: s0.clone(),
            fty,
        }),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Acumulador de gradientes de slices (paralelo sin carreras ni freeze en mut)
// ---------------------------------------------------------------------------

struct SliceGradCollector {
    /// Para cada slice diferenciable (`x`, `%tmp_r`, etc.): lista de slices congelados que
    /// contribuyen a su gradiente (`(frozen_slice, frozen_region, frozen_token)`).
    contribs: HashMap<String, Vec<(String, String, String)>>,
    /// Longitud de cada slice diferenciable (`slice -> Expr`).
    lengths: HashMap<String, Expr>,
    /// Tipo flotante de cada slice diferenciable (`slice -> FloatTy`).
    ftys: HashMap<String, FloatTy>,
    /// Tokens congelados pendientes de escapar al final de la función.
    pending_escapes: Vec<(String, String)>,
}

impl SliceGradCollector {
    fn new() -> Self {
        Self {
            contribs: HashMap::new(),
            lengths: HashMap::new(),
            ftys: HashMap::new(),
            pending_escapes: Vec::new(),
        }
    }

    fn register(&mut self, slice: &str, len: Expr, fty: FloatTy) {
        self.lengths.insert(slice.to_string(), len);
        self.ftys.insert(slice.to_string(), fty);
    }

    fn push_frozen(&mut self, target_slice: &str, freg: String, fslice: String, ftok: String) {
        self.contribs
            .entry(target_slice.to_string())
            .or_default()
            .push((fslice, freg, ftok));
    }

    /// Materializa el gradiente acumulado de un slice local intermedio como un único slice congelado
    /// para que su productor `par_for` lo lea en modo inverso. Devuelve `None` si no recibió gradientes.
    fn materialize_local_cotangent(
        &mut self,
        b: &mut Builder<'_>,
        nodes: &mut Vec<NodeId>,
        slice: &str,
    ) -> Option<String> {
        let list = self.contribs.remove(slice)?;
        if list.is_empty() {
            return None;
        }
        if list.len() == 1 {
            let (fs, fr, ft) = list.into_iter().next().unwrap();
            self.pending_escapes.push((fr, ft));
            return Some(fs);
        }
        let len = self.lengths.get(slice)?.clone();
        let fty = *self.ftys.get(slice)?;
        let (reg, out_s, st0) = b.alloc_slice(nodes, "dsum", len, fty.to_type());
        let iv = b.fresh("i");
        let mut body_nodes = Vec::new();
        let mut acc = Expr::Index(
            Box::new(Expr::Var(list[0].0.clone())),
            Box::new(Expr::Var(iv.clone())),
        );
        for (fs, _, _) in &list[1..] {
            let rhs = Expr::Index(Box::new(Expr::Var(fs.clone())), Box::new(Expr::Var(iv.clone())));
            acc = b.fbin(&mut body_nodes, fty, "add", acc, rhs);
        }
        let body = b.module.alloc_region(Region {
            nodes: body_nodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, acc)]),
            term_at: Default::default(),
        });
        let st1 = b.fresh("sdsum");
        b.push(
            nodes,
            vec![st1.clone()],
            NodeKind::ParFor {
                out_region: reg.clone(),
                out_slice: Expr::Var(out_s.clone()),
                out_state: Expr::Var(st0),
                idx_var: iv,
                body,
            },
        );
        let (freg, fslice, ftok) = b.freeze_slice(nodes, &reg, &out_s, &st1, "dsum");
        for (_, fr, ft) in list {
            self.pending_escapes.push((fr, ft));
        }
        self.pending_escapes.push((freg, ftok));
        Some(fslice)
    }

    /// Escribe el gradiente acumulado final de un parámetro `wrt` en su slice de salida `d_param`.
    #[allow(clippy::too_many_arguments)]
    fn write_param_grad(
        &mut self,
        b: &mut Builder<'_>,
        nodes: &mut Vec<NodeId>,
        param: &str,
        d_reg: &str,
        d_slice: &str,
        d_state: &str,
        fty: FloatTy,
    ) -> String {
        let list = self.contribs.remove(param).unwrap_or_default();
        let iv = b.fresh("i");
        let mut body_nodes = Vec::new();
        let val = if list.is_empty() {
            fty.lit(0.0)
        } else {
            let mut acc = Expr::Index(
                Box::new(Expr::Var(list[0].0.clone())),
                Box::new(Expr::Var(iv.clone())),
            );
            for (fs, _, _) in &list[1..] {
                let rhs =
                    Expr::Index(Box::new(Expr::Var(fs.clone())), Box::new(Expr::Var(iv.clone())));
                acc = b.fbin(&mut body_nodes, fty, "add", acc, rhs);
            }
            acc
        };
        let body = b.module.alloc_region(Region {
            nodes: body_nodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, val)]),
            term_at: Default::default(),
        });
        let st_out = b.fresh(&format!("s_d{param}"));
        b.push(
            nodes,
            vec![st_out.clone()],
            NodeKind::ParFor {
                out_region: d_reg.to_string(),
                out_slice: Expr::Var(d_slice.to_string()),
                out_state: Expr::Var(d_state.to_string()),
                idx_var: iv,
                body,
            },
        );
        for (_, fr, ft) in list {
            self.pending_escapes.push((fr, ft));
        }
        st_out
    }
}

/// Emite la acumulación de una contribución `(slice, idx_expr, cotangent)` procedente de un bucle
/// `par_for` o `fold` en `collector`, eligiendo automáticamente la estrategia paralela sin carreras
/// (1:1 `par_for`, reducción por fila/columna, o `theta_while` determinista si es un gather general).
#[allow(clippy::too_many_arguments)]
fn emit_loop_slice_contribution(
    b: &mut Builder<'_>,
    out_nodes: &mut Vec<NodeId>,
    collector: &mut SliceGradCollector,
    target_slice: &str,
    target_fty: FloatTy,
    outer_len: &Expr,
    outer_iv: &str,
    outer_body: RegionId,
    outer_defs: &HashMap<String, NodeKind>,
    inner_fold: Option<(NodeId, &Expr, &str, RegionId, ReduceOp, FloatTy)>,
    idx_pat: &IdxPattern,
    d_out_slice: Option<&str>,
    d_scalar_cotangent: Option<&Expr>,
    env: &HashMap<String, TypeExpr>,
) -> Result<(), String> {
    let Some(target_len) = collector.lengths.get(target_slice).cloned() else {
        return Ok(());
    };

    // Auxiliar: construye el cálculo del cotangente total dirigido a `target_slice` en una iteración
    // dada `(outer_iv_val, inner_k_val)` dentro de `body_nodes`.
    let build_cotangent_at = |b: &mut Builder<'_>,
                              body_nodes: &mut Vec<NodeId>,
                              iv_val: Expr,
                              k_val: Option<Expr>,
                              only_matching_pattern: bool|
     -> Result<(Expr, Option<Expr>), String> {
        let mut sub = HashMap::new();
        sub.insert(outer_iv.to_string(), iv_val.clone());
        let ys = clone_region_into(b, outer_body, &mut sub, body_nodes);
        let mut local_env = env.clone();
        local_env.insert(outer_iv.to_string(), TypeExpr::u64_wrap());
        for &nid in body_nodes.iter() {
            infer_node_types(b.module, b.module.node(nid), &mut local_env);
        }

        let seed_dy = match (d_out_slice, d_scalar_cotangent) {
            (Some(ds), _) => Expr::Index(Box::new(Expr::Var(ds.to_string())), Box::new(iv_val)),
            (None, Some(dc)) => dc.clone(),
            _ => target_fty.lit(1.0),
        };
        let mut seed = HashMap::new();
        let mut direct_sgs = Vec::new();
        if let Some(ye) = ys.first() {
            let y_fty = infer_expr_ty(ye, &local_env)
                .and_then(|t| FloatTy::from_type(&t))
                .unwrap_or(target_fty);
            match ye {
                Expr::Var(v) => {
                    seed.insert(v.clone(), seed_dy);
                }
                Expr::Index(base, idx) => {
                    if let Expr::Var(s) = base.as_ref() {
                        direct_sgs.push(SliceReadGrad {
                            slice: s.clone(),
                            index: (**idx).clone(),
                            cotangent: seed_dy,
                            fty: y_fty,
                        });
                    }
                }
                _ => {}
            }
        }

        let rev = reverse_scalar_nodes(
            b,
            &body_nodes.clone(),
            &local_env,
            seed,
            body_nodes,
            inner_fold.is_some(),
        )?;
        let mut total: Option<Expr> = None;
        let mut first_idx: Option<Expr> = None;

        if inner_fold.is_none() {
            for sg in direct_sgs.into_iter().chain(rev.slice_grads) {
                if sg.slice == target_slice {
                    if first_idx.is_none() {
                        first_idx = Some(sg.index.clone());
                    }
                    total = Some(match total {
                        Some(prev) => b.fbin(body_nodes, target_fty, "add", prev, sg.cotangent),
                        None => sg.cotangent,
                    });
                }
            }
        } else if let Some((orig_fnid, _, orig_k, orig_fbody, fop, ffty)) = inner_fold {
            // Encontrar el cotangente del nodo `Fold` clonado correspondiente.
            // Como `clone_region_into` clonó en orden, buscamos el `Fold` cuyo índice coincide
            // con el orden del `orig_fnid` en `outer_body`.
            let orig_pos = b
                .module
                .region(outer_body)
                .nodes
                .iter()
                .filter(|&&n| matches!(b.module.node(n).kind, NodeKind::Fold { .. }))
                .position(|&n| n == orig_fnid)
                .unwrap_or(0);
            let mut seen_f = 0usize;
            let mut matched_fold: Option<(NodeId, Expr)> = None;
            for &(fnid, ref df) in &rev.fold_grads {
                // `rev.fold_grads` está en orden inverso, así que comprobamos contra `body_nodes`.
                let pos = body_nodes
                    .iter()
                    .filter(|&&n| matches!(b.module.node(n).kind, NodeKind::Fold { .. }))
                    .position(|&n| n == fnid);
                if pos == Some(orig_pos) {
                    matched_fold = Some((fnid, df.clone()));
                    break;
                }
                seen_f += 1;
            }
            let _ = seen_f;
            if let Some((cloned_fnid, df)) = matched_fold
                && let Some(kv) = k_val
            {
                let fval_var = b.module.node(cloned_fnid).bindings[0].clone();
                let mut fsub = sub.clone();
                fsub.insert(orig_k.to_string(), kv);
                let mut f_body_nodes = Vec::new();
                let fys = clone_region_into(b, orig_fbody, &mut fsub, &mut f_body_nodes);
                for &fnid in &f_body_nodes {
                    infer_node_types(b.module, b.module.node(fnid), &mut local_env);
                }
                body_nodes.extend(f_body_nodes.iter().copied());
                let elem_e = fys[0].clone();
                let d_elem = fold_elem_cotangent(
                    b,
                    body_nodes,
                    fop,
                    ffty,
                    &elem_e,
                    &Expr::Var(fval_var),
                    &df,
                )?;
                let mut fseed = HashMap::new();
                let mut f_direct = Vec::new();
                match &elem_e {
                    Expr::Var(v) => {
                        fseed.insert(v.clone(), d_elem);
                    }
                    Expr::Index(base, idx) => {
                        if let Expr::Var(s) = base.as_ref() {
                            f_direct.push(SliceReadGrad {
                                slice: s.clone(),
                                index: (**idx).clone(),
                                cotangent: d_elem,
                                fty: ffty,
                            });
                        }
                    }
                    _ => {}
                }
                let frev = reverse_scalar_nodes(
                    b,
                    &f_body_nodes,
                    &local_env,
                    fseed,
                    body_nodes,
                    false,
                )?;
                for sg in f_direct.into_iter().chain(frev.slice_grads) {
                    if sg.slice == target_slice {
                        if first_idx.is_none() {
                            first_idx = Some(sg.index.clone());
                        }
                        total = Some(match total {
                            Some(prev) => b.fbin(body_nodes, target_fty, "add", prev, sg.cotangent),
                            None => sg.cotangent,
                        });
                    }
                }
            }
        }
        let _ = only_matching_pattern;
        Ok((total.unwrap_or_else(|| target_fty.lit(0.0)), first_idx))
    };

    let _ = outer_defs;

    match idx_pat {
        // Caso A: Biyección 1:1 `target[i]` → `par_for` paralelo sin carreras.
        IdxPattern::Direct if inner_fold.is_none() => {
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let iv = b.fresh("i");
            let mut bnodes = Vec::new();
            let (contrib, _) = build_cotangent_at(b, &mut bnodes, Expr::Var(iv.clone()), None, true)?;
            let body = b.module.alloc_region(Region {
                nodes: bnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: iv,
                    body,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso B1: Broadcast de fila `target[i / stride]` (p. ej. `inv_rms[r]` leído en `i = r*K + k`).
        // El gradiente suma sobre `k in 0..stride`: `par_for |%r| { fold<+>(0..stride) |%k| ... }`.
        IdxPattern::Row { stride } if inner_fold.is_none() => {
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let r_iv = b.fresh("r");
            let k_iv = b.fresh("k");
            let mut pnodes = Vec::new();
            let r_base = b.u64_bin(&mut pnodes, "mul", Expr::Var(r_iv.clone()), stride.clone());
            let mut fnodes = Vec::new();
            let flat_i = b.u64_bin(&mut fnodes, "add", r_base, Expr::Var(k_iv.clone()));
            let (contrib, _) = build_cotangent_at(b, &mut fnodes, flat_i, None, true)?;
            let fbody = b.module.alloc_region(Region {
                nodes: fnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let acc = b.fresh("acc");
            b.push(
                &mut pnodes,
                vec![acc.clone()],
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: target_fty.to_type(),
                    start: u64_lit(0),
                    end: stride.clone(),
                    init: target_fty.lit(0.0),
                    idx_var: k_iv,
                    body: fbody,
                    lend: vec![],
                },
            );
            let pbody = b.module.alloc_region(Region {
                nodes: pnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: r_iv,
                    body: pbody,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso B2: Broadcast de columna `target[i % stride]` (p. ej. `bias[c]` o `gamma[k]`).
        // El gradiente suma sobre `r in 0..(outer_len / stride)`: `par_for |%c| { fold<+>(0..M) |%r| ... }`.
        IdxPattern::Col { stride } if inner_fold.is_none() => {
            let m_rows = b.u64_bin(out_nodes, "div", outer_len.clone(), stride.clone());
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let c_iv = b.fresh("c");
            let r_iv = b.fresh("r");
            let mut pnodes = Vec::new();
            let mut fnodes = Vec::new();
            let r_base = b.u64_bin(&mut fnodes, "mul", Expr::Var(r_iv.clone()), stride.clone());
            let flat_i = b.u64_bin(&mut fnodes, "add", r_base, Expr::Var(c_iv.clone()));
            let (contrib, _) = build_cotangent_at(b, &mut fnodes, flat_i, None, true)?;
            let fbody = b.module.alloc_region(Region {
                nodes: fnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let acc = b.fresh("acc");
            b.push(
                &mut pnodes,
                vec![acc.clone()],
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: target_fty.to_type(),
                    start: u64_lit(0),
                    end: m_rows,
                    init: target_fty.lit(0.0),
                    idx_var: r_iv,
                    body: fbody,
                    lend: vec![],
                },
            );
            let pbody = b.module.alloc_region(Region {
                nodes: pnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: c_iv,
                    body: pbody,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso C: Reducción por fila `target[r * K + k]` con `r = %i` (RMSNorm, Softmax, Cross-Entropy).
        // Cada `idx = r * K + k` pertenece a un único `(r, k)` → `par_for` 100% paralelo!
        IdxPattern::RowK {
            n_stride: None,
            k_stride,
        } if inner_fold.is_some() => {
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let flat_iv = b.fresh("idx");
            let mut bnodes = Vec::new();
            let r_val = b.u64_bin(&mut bnodes, "div", Expr::Var(flat_iv.clone()), k_stride.clone());
            let k_val = b.u64_bin(&mut bnodes, "rem", Expr::Var(flat_iv.clone()), k_stride.clone());
            let (contrib, _) = build_cotangent_at(b, &mut bnodes, r_val, Some(k_val), true)?;
            let body = b.module.alloc_region(Region {
                nodes: bnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: flat_iv,
                    body,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso C2: `target[(i / N) * K + k]` dentro de `par_for` 2D + `fold` general → `par_for |idx| { fold<+>(0..N) |%c| ... }`
        IdxPattern::RowK {
            n_stride: Some(n_stride),
            k_stride,
        } if inner_fold.is_some() => {
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let flat_iv = b.fresh("idx");
            let c_iv = b.fresh("c");
            let mut pnodes = Vec::new();
            let r_val = b.u64_bin(&mut pnodes, "div", Expr::Var(flat_iv.clone()), k_stride.clone());
            let k_val = b.u64_bin(&mut pnodes, "rem", Expr::Var(flat_iv.clone()), k_stride.clone());
            let r_n = b.u64_bin(&mut pnodes, "mul", r_val, n_stride.clone());
            let mut fnodes = Vec::new();
            let i_val = b.u64_bin(&mut fnodes, "add", r_n, Expr::Var(c_iv.clone()));
            let (contrib, _) = build_cotangent_at(b, &mut fnodes, i_val, Some(k_val), true)?;
            let fbody = b.module.alloc_region(Region {
                nodes: fnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let acc = b.fresh("acc");
            b.push(
                &mut pnodes,
                vec![acc.clone()],
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: target_fty.to_type(),
                    start: u64_lit(0),
                    end: n_stride.clone(),
                    init: target_fty.lit(0.0),
                    idx_var: c_iv,
                    body: fbody,
                    lend: vec![],
                },
            );
            let pbody = b.module.alloc_region(Region {
                nodes: pnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: flat_iv,
                    body: pbody,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso C3: `target[(i % N) * K + k]` dentro de `par_for` 2D + `fold` general → `par_for |idx| { fold<+>(0..M) |%r| ... }`
        IdxPattern::ColK { n_stride, k_stride } if inner_fold.is_some() => {
            let m_rows = b.u64_bin(out_nodes, "div", outer_len.clone(), n_stride.clone());
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            let flat_iv = b.fresh("idx");
            let r_iv = b.fresh("r");
            let mut pnodes = Vec::new();
            let c_val = b.u64_bin(&mut pnodes, "div", Expr::Var(flat_iv.clone()), k_stride.clone());
            let k_val = b.u64_bin(&mut pnodes, "rem", Expr::Var(flat_iv.clone()), k_stride.clone());
            let mut fnodes = Vec::new();
            let r_n = b.u64_bin(&mut fnodes, "mul", Expr::Var(r_iv.clone()), n_stride.clone());
            let i_val = b.u64_bin(&mut fnodes, "add", r_n, c_val);
            let (contrib, _) = build_cotangent_at(b, &mut fnodes, i_val, Some(k_val), true)?;
            let fbody = b.module.alloc_region(Region {
                nodes: fnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, contrib)]),
                term_at: Default::default(),
            });
            let acc = b.fresh("acc");
            b.push(
                &mut pnodes,
                vec![acc.clone()],
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: target_fty.to_type(),
                    start: u64_lit(0),
                    end: m_rows,
                    init: target_fty.lit(0.0),
                    idx_var: r_iv,
                    body: fbody,
                    lend: vec![],
                },
            );
            let pbody = b.module.alloc_region(Region {
                nodes: pnodes,
                hints: vec![],
                term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
                term_at: Default::default(),
            });
            let st1 = b.fresh("sp");
            b.push(
                out_nodes,
                vec![st1.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: flat_iv,
                    body: pbody,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }

        // Caso D: Gather / scatter arbitrario → `theta_while` secuencial determinista (cero carreras).
        _ => {
            let (reg, s, st0) = b.alloc_slice(out_nodes, target_slice, target_len, target_fty.to_type());
            // Inicializar a 0.0.
            let z_iv = b.fresh("zi");
            let z_body = b.module.alloc_region(Region {
                nodes: vec![],
                hints: vec![],
                term: Terminator::Yield(vec![(None, target_fty.lit(0.0))]),
                term_at: Default::default(),
            });
            let st_zero = b.fresh("szero");
            b.push(
                out_nodes,
                vec![st_zero.clone()],
                NodeKind::ParFor {
                    out_region: reg.clone(),
                    out_slice: Expr::Var(s.clone()),
                    out_state: Expr::Var(st0),
                    idx_var: z_iv,
                    body: z_body,
                },
            );

            let o_iv = b.fresh("wi");
            let st_acc = b.fresh("ws");
            let mut wnodes = Vec::new();
            let final_st = if let Some((_, k_end, _, _, _, _)) = inner_fold {
                let ik_iv = b.fresh("wk");
                let ist_acc = b.fresh("wks");
                let mut inodes = Vec::new();
                let (contrib, idx_opt) = build_cotangent_at(
                    b,
                    &mut inodes,
                    Expr::Var(o_iv.clone()),
                    Some(Expr::Var(ik_iv.clone())),
                    false,
                )?;
                let st_next = if let Some(idx_e) = idx_opt {
                    let old_v = b.fresh("old");
                    let st_ld = b.fresh("sld");
                    b.push(
                        &mut inodes,
                        vec![old_v.clone(), st_ld.clone()],
                        NodeKind::Load {
                            region: reg.clone(),
                            slice: Expr::Var(s.clone()),
                            index: idx_e.clone(),
                            state: Expr::Var(ist_acc.clone()),
                        },
                    );
                    let sum = b.fbin(&mut inodes, target_fty, "add", Expr::Var(old_v), contrib);
                    let st_st = b.fresh("sst");
                    b.push(
                        &mut inodes,
                        vec![st_st.clone()],
                        NodeKind::Store {
                            region: reg.clone(),
                            slice: Expr::Var(s.clone()),
                            index: idx_e,
                            value: sum,
                            state: Expr::Var(st_ld),
                        },
                    );
                    st_st
                } else {
                    ist_acc.clone()
                };
                let ibody = b.module.alloc_region(Region {
                    nodes: inodes,
                    hints: vec![],
                    term: Terminator::Yield(vec![
                        (Some("continue".into()), Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool))),
                        (Some("next_acc".into()), Expr::Var(st_next)),
                    ]),
                    term_at: Default::default(),
                });
                let st_after = b.fresh("ws_k");
                b.push(
                    &mut wnodes,
                    vec![st_after.clone()],
                    NodeKind::ThetaWhile {
                        max: k_end.clone(),
                        inits: vec![Expr::Var(st_acc.clone())],
                        idx_var: ik_iv,
                        acc_vars: vec![ist_acc],
                        body: ibody,
                    },
                );
                st_after
            } else {
                let (contrib, idx_opt) =
                    build_cotangent_at(b, &mut wnodes, Expr::Var(o_iv.clone()), None, false)?;
                if let Some(idx_e) = idx_opt {
                    let old_v = b.fresh("old");
                    let st_ld = b.fresh("sld");
                    b.push(
                        &mut wnodes,
                        vec![old_v.clone(), st_ld.clone()],
                        NodeKind::Load {
                            region: reg.clone(),
                            slice: Expr::Var(s.clone()),
                            index: idx_e.clone(),
                            state: Expr::Var(st_acc.clone()),
                        },
                    );
                    let sum = b.fbin(&mut wnodes, target_fty, "add", Expr::Var(old_v), contrib);
                    let st_st = b.fresh("sst");
                    b.push(
                        &mut wnodes,
                        vec![st_st.clone()],
                        NodeKind::Store {
                            region: reg.clone(),
                            slice: Expr::Var(s.clone()),
                            index: idx_e,
                            value: sum,
                            state: Expr::Var(st_ld),
                        },
                    );
                    st_st
                } else {
                    st_acc.clone()
                }
            };
            let wbody = b.module.alloc_region(Region {
                nodes: wnodes,
                hints: vec![],
                term: Terminator::Yield(vec![
                    (Some("continue".into()), Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool))),
                    (Some("next_acc".into()), Expr::Var(final_st)),
                ]),
                term_at: Default::default(),
            });
            let st_done = b.fresh("ws_done");
            b.push(
                out_nodes,
                vec![st_done.clone()],
                NodeKind::ThetaWhile {
                    max: outer_len.clone(),
                    inits: vec![Expr::Var(st_zero)],
                    idx_var: o_iv,
                    acc_vars: vec![st_acc],
                    body: wbody,
                },
            );
            let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st_done, target_slice);
            collector.push_frozen(target_slice, freg, fslice, ftok);
        }
    }

    Ok(())
}

/// Emite los dos GEMMs traspuestos puros (`d_a` y `d_b`) reconocibles por `osir-llvm::auto_gemm`
/// para una contracción bilineal `y[r*N+c] = Σ_k a[r*K+k] * b[c*K+k]`, recibiendo el cotangente
/// congelado `d_dot_slice` (de forma `M × N`).
#[allow(clippy::too_many_arguments)]
fn emit_gemm_adjoints(
    b: &mut Builder<'_>,
    out_nodes: &mut Vec<NodeId>,
    collector: &mut SliceGradCollector,
    gemm: &BilinearGemm,
    outer_len: &Expr,
    d_dot_slice: &str,
    diff_slices: &HashSet<String>,
) {
    let fty = gemm.fty;
    let m_rows = b.u64_bin(out_nodes, "div", outer_len.clone(), gemm.n_stride.clone());

    // d_a[r * K + k] = Σ_{c=0..N} d_dot[r * N + c] * b[c * K + k]
    if diff_slices.contains(&gemm.a_slice)
        && let Some(a_len) = collector.lengths.get(&gemm.a_slice).cloned()
    {
        let (reg, s, st0) = b.alloc_slice(out_nodes, &gemm.a_slice, a_len, fty.to_type());
        let idx_iv = b.fresh("idx");
        let c_iv = b.fresh("c");
        let mut pnodes = Vec::new();
        let r = b.u64_bin(&mut pnodes, "div", Expr::Var(idx_iv.clone()), gemm.k_end.clone());
        let k = b.u64_bin(&mut pnodes, "rem", Expr::Var(idx_iv.clone()), gemm.k_end.clone());
        let r_n = b.u64_bin(&mut pnodes, "mul", r, gemm.n_stride.clone());
        let mut fnodes = Vec::new();
        let di = b.u64_bin(&mut fnodes, "add", r_n, Expr::Var(c_iv.clone()));
        let c_k = b.u64_bin(&mut fnodes, "mul", Expr::Var(c_iv.clone()), gemm.k_end.clone());
        let bi = b.u64_bin(&mut fnodes, "add", c_k, k);
        let prod = b.fbin(
            &mut fnodes,
            fty,
            "mul",
            Expr::Index(Box::new(Expr::Var(d_dot_slice.to_string())), Box::new(di)),
            Expr::Index(Box::new(Expr::Var(gemm.b_slice.clone())), Box::new(bi)),
        );
        let fbody = b.module.alloc_region(Region {
            nodes: fnodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, prod)]),
            term_at: Default::default(),
        });
        let acc = b.fresh("da_acc");
        b.push(
            &mut pnodes,
            vec![acc.clone()],
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: fty.to_type(),
                start: u64_lit(0),
                end: gemm.n_stride.clone(),
                init: fty.lit(0.0),
                idx_var: c_iv,
                body: fbody,
                lend: vec![],
            },
        );
        let pbody = b.module.alloc_region(Region {
            nodes: pnodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
            term_at: Default::default(),
        });
        let st1 = b.fresh("sda");
        b.push(
            out_nodes,
            vec![st1.clone()],
            NodeKind::ParFor {
                out_region: reg.clone(),
                out_slice: Expr::Var(s.clone()),
                out_state: Expr::Var(st0),
                idx_var: idx_iv,
                body: pbody,
            },
        );
        let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, &gemm.a_slice);
        collector.push_frozen(&gemm.a_slice, freg, fslice, ftok);
    }

    // d_b[c * K + k] = Σ_{r=0..M} d_dot[r * N + c] * a[r * K + k]
    if diff_slices.contains(&gemm.b_slice)
        && let Some(b_len) = collector.lengths.get(&gemm.b_slice).cloned()
    {
        let (reg, s, st0) = b.alloc_slice(out_nodes, &gemm.b_slice, b_len, fty.to_type());
        let idx_iv = b.fresh("idx");
        let r_iv = b.fresh("r");
        let mut pnodes = Vec::new();
        let c = b.u64_bin(&mut pnodes, "div", Expr::Var(idx_iv.clone()), gemm.k_end.clone());
        let k = b.u64_bin(&mut pnodes, "rem", Expr::Var(idx_iv.clone()), gemm.k_end.clone());
        let mut fnodes = Vec::new();
        let r_n = b.u64_bin(&mut fnodes, "mul", Expr::Var(r_iv.clone()), gemm.n_stride.clone());
        let di = b.u64_bin(&mut fnodes, "add", r_n, c);
        let r_k = b.u64_bin(&mut fnodes, "mul", Expr::Var(r_iv.clone()), gemm.k_end.clone());
        let ai = b.u64_bin(&mut fnodes, "add", r_k, k);
        let prod = b.fbin(
            &mut fnodes,
            fty,
            "mul",
            Expr::Index(Box::new(Expr::Var(d_dot_slice.to_string())), Box::new(di)),
            Expr::Index(Box::new(Expr::Var(gemm.a_slice.clone())), Box::new(ai)),
        );
        let fbody = b.module.alloc_region(Region {
            nodes: fnodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, prod)]),
            term_at: Default::default(),
        });
        let acc = b.fresh("db_acc");
        b.push(
            &mut pnodes,
            vec![acc.clone()],
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: fty.to_type(),
                start: u64_lit(0),
                end: m_rows,
                init: fty.lit(0.0),
                idx_var: r_iv,
                body: fbody,
                lend: vec![],
            },
        );
        let pbody = b.module.alloc_region(Region {
            nodes: pnodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, Expr::Var(acc))]),
            term_at: Default::default(),
        });
        let st1 = b.fresh("sdb");
        b.push(
            out_nodes,
            vec![st1.clone()],
            NodeKind::ParFor {
                out_region: reg.clone(),
                out_slice: Expr::Var(s.clone()),
                out_state: Expr::Var(st0),
                idx_var: idx_iv,
                body: pbody,
            },
        );
        let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, &gemm.b_slice);
        collector.push_frozen(&gemm.b_slice, freg, fslice, ftok);
    }
}

/// Analiza qué slices diferenciables se leen directamente en `body` (y en qué patrón de índice)
/// y qué `Fold`s internos leen slices diferenciables.
fn collect_loop_reads(
    module: &Module,
    rid: RegionId,
    iv: &str,
    k_var: Option<&str>,
    defs: &HashMap<String, NodeKind>,
    diff_slices: &HashSet<String>,
) -> BTreeMap<String, IdxPattern> {
    let mut found: BTreeMap<String, IdxPattern> = BTreeMap::new();
    let mut local_defs = defs.clone();
    let reg = module.region(rid);
    for &nid in &reg.nodes {
        let n = module.node(nid);
        if let Some(b) = n.bindings.first() {
            local_defs.insert(b.clone(), n.kind.clone());
        }
    }

    fn walk_expr(
        e: &Expr,
        iv: &str,
        k_var: Option<&str>,
        defs: &HashMap<String, NodeKind>,
        diff_slices: &HashSet<String>,
        found: &mut BTreeMap<String, IdxPattern>,
    ) {
        match e {
            Expr::Index(base, idx) => {
                if let Expr::Var(s) = base.as_ref()
                    && diff_slices.contains(s)
                {
                    let pat = classify_index(idx, iv, k_var, defs);
                    found
                        .entry(s.clone())
                        .and_modify(|prev| {
                            if !matches!(
                                (&*prev, &pat),
                                (IdxPattern::Direct, IdxPattern::Direct)
                                    | (IdxPattern::Row { .. }, IdxPattern::Row { .. })
                                    | (IdxPattern::Col { .. }, IdxPattern::Col { .. })
                                    | (IdxPattern::RowK { .. }, IdxPattern::RowK { .. })
                                    | (IdxPattern::ColK { .. }, IdxPattern::ColK { .. })
                            ) {
                                *prev = IdxPattern::General;
                            }
                        })
                        .or_insert(pat);
                }
                walk_expr(base, iv, k_var, defs, diff_slices, found);
                walk_expr(idx, iv, k_var, defs, diff_slices, found);
            }
            Expr::Field(b, _) => walk_expr(b, iv, k_var, defs, diff_slices, found),
            _ => {}
        }
    }

    for &nid in &reg.nodes {
        let kind = &module.node(nid).kind;
        for_each_expr_in_kind(kind, &mut |e| {
            walk_expr(e, iv, k_var, &local_defs, diff_slices, &mut found)
        });
        if let NodeKind::Gamma {
            then_region,
            else_region,
            ..
        } = kind
        {
            for sub in [*then_region, *else_region] {
                for (s, p) in collect_loop_reads(module, sub, iv, k_var, &local_defs, diff_slices) {
                    found.entry(s).or_insert(p);
                }
            }
        }
    }
    match &reg.term {
        Terminator::Return(es) => es
            .iter()
            .for_each(|e| walk_expr(e, iv, k_var, &local_defs, diff_slices, &mut found)),
        Terminator::Yield(items) => items
            .iter()
            .for_each(|(_, e)| walk_expr(e, iv, k_var, &local_defs, diff_slices, &mut found)),
    }
    found
}

/// Diferencia un `par_for` o un `fold` raíz sobre slices y acumula sus contribuciones en `collector`
/// y en `scalar_grads`.
#[allow(clippy::too_many_arguments)]
fn reverse_parallel_stage(
    b: &mut Builder<'_>,
    out_nodes: &mut Vec<NodeId>,
    collector: &mut SliceGradCollector,
    scalar_grads: &mut HashMap<String, Expr>,
    diff_slices: &HashSet<String>,
    outer_len: &Expr,
    outer_iv: &str,
    outer_body: RegionId,
    d_out_slice: Option<&str>,
    d_scalar_cotangent: Option<&Expr>,
    env: &HashMap<String, TypeExpr>,
) -> Result<(), String> {
    let body_reg = b.module.region(outer_body).clone();
    let mut par_defs: HashMap<String, NodeKind> = HashMap::new();
    for &nid in &body_reg.nodes {
        let n = b.module.node(nid);
        if let Some(bind) = n.bindings.first() {
            par_defs.insert(bind.clone(), n.kind.clone());
        }
    }

    // 1) Lecturas directas (fuera de `fold`) a slices diferenciables.
    let direct_reads = collect_loop_reads(b.module, outer_body, outer_iv, None, &par_defs, diff_slices);
    for (target_slice, pat) in direct_reads {
        let Some(&target_fty) = collector.ftys.get(&target_slice) else {
            continue;
        };
        emit_loop_slice_contribution(
            b,
            out_nodes,
            collector,
            &target_slice,
            target_fty,
            outer_len,
            outer_iv,
            outer_body,
            &par_defs,
            None,
            &pat,
            d_out_slice,
            d_scalar_cotangent,
            env,
        )?;
    }

    // 2) Nodos `fold` internos dentro de `outer_body`.
    let inner_folds: Vec<NodeId> = body_reg
        .nodes
        .iter()
        .copied()
        .filter(|&nid| matches!(b.module.node(nid).kind, NodeKind::Fold { .. }))
        .collect();

    for fnid in inner_folds {
        let fnode = b.module.node(fnid).clone();
        let NodeKind::Fold {
            op,
            acc_ty,
            end,
            idx_var: k_var,
            body: fbody,
            ..
        } = &fnode.kind
        else {
            continue;
        };
        let Some(ffty) = FloatTy::from_type(acc_ty) else {
            continue;
        };

        // Ruta rápida GEMM (`auto_gemm`-compatible): `y[r*N+c] = post(Σ_k a[r*K+k] * b[c*K+k])`.
        if let Some(gemm) = detect_bilinear_gemm(b.module, &fnode, outer_iv, &par_defs)
            && (diff_slices.contains(&gemm.a_slice) || diff_slices.contains(&gemm.b_slice))
        {
            // Comprobar si el cuerpo tiene post-ops tras el `fold` (p. ej. `+ bias`, `relu`).
            let pure_yield_of_fold = match &body_reg.term {
                Terminator::Yield(items) if items.len() == 1 => {
                    matches!(&items[0].1, Expr::Var(v) if fnode.bindings.first().is_some_and(|fb| fb == v))
                }
                _ => false,
            };

            let d_dot_frozen = if pure_yield_of_fold
                && let Some(d_out) = d_out_slice
            {
                d_out.to_string()
            } else {
                // Materializar `d_fold` una vez en un buffer temporal congelado (M × N)
                // para alimentar ambos GEMMs traspuestos con un único producto en el `fold`.
                let (reg, s, st0) = b.alloc_slice(out_nodes, "ddot", outer_len.clone(), ffty.to_type());
                let iv = b.fresh("i");
                let mut dnodes = Vec::new();
                let mut sub = HashMap::new();
                sub.insert(outer_iv.to_string(), Expr::Var(iv.clone()));
                let ys = clone_region_into(b, outer_body, &mut sub, &mut dnodes);
                let mut local_env = env.clone();
                local_env.insert(outer_iv.to_string(), TypeExpr::u64_wrap());
                for &dn in &dnodes {
                    infer_node_types(b.module, b.module.node(dn), &mut local_env);
                }
                let seed_dy = match (d_out_slice, d_scalar_cotangent) {
                    (Some(ds), _) => Expr::Index(
                        Box::new(Expr::Var(ds.to_string())),
                        Box::new(Expr::Var(iv.clone())),
                    ),
                    (None, Some(dc)) => dc.clone(),
                    _ => ffty.lit(1.0),
                };
                let mut seed = HashMap::new();
                if let Some(Expr::Var(v)) = ys.first() {
                    seed.insert(v.clone(), seed_dy);
                }
                let rev = reverse_scalar_nodes(b, &dnodes.clone(), &local_env, seed, &mut dnodes, true)?;
                let orig_pos = body_reg
                    .nodes
                    .iter()
                    .filter(|&&n| matches!(b.module.node(n).kind, NodeKind::Fold { .. }))
                    .position(|&n| n == fnid)
                    .unwrap_or(0);
                let df_val = rev
                    .fold_grads
                    .iter()
                    .find(|(cfnid, _)| {
                        dnodes
                            .iter()
                            .filter(|&&n| matches!(b.module.node(n).kind, NodeKind::Fold { .. }))
                            .position(|&n| n == *cfnid)
                            == Some(orig_pos)
                    })
                    .map(|(_, e)| e.clone())
                    .unwrap_or_else(|| ffty.lit(0.0));

                let dbody = b.module.alloc_region(Region {
                    nodes: dnodes,
                    hints: vec![],
                    term: Terminator::Yield(vec![(None, df_val)]),
                    term_at: Default::default(),
                });
                let st1 = b.fresh("sddot");
                b.push(
                    out_nodes,
                    vec![st1.clone()],
                    NodeKind::ParFor {
                        out_region: reg.clone(),
                        out_slice: Expr::Var(s.clone()),
                        out_state: Expr::Var(st0),
                        idx_var: iv,
                        body: dbody,
                    },
                );
                let (freg, fslice, ftok) = b.freeze_slice(out_nodes, &reg, &s, &st1, "ddot");
                collector.pending_escapes.push((freg, ftok));
                fslice
            };

            emit_gemm_adjoints(b, out_nodes, collector, &gemm, outer_len, &d_dot_frozen, diff_slices);
            continue;
        }

        // Ruta general para cualquier `fold` interno (RMSNorm, softmax, cross-entropy, etc.).
        let fold_reads = collect_loop_reads(
            b.module,
            *fbody,
            outer_iv,
            Some(k_var),
            &par_defs,
            diff_slices,
        );
        for (target_slice, pat) in fold_reads {
            let Some(&target_fty) = collector.ftys.get(&target_slice) else {
                continue;
            };
            emit_loop_slice_contribution(
                b,
                out_nodes,
                collector,
                &target_slice,
                target_fty,
                outer_len,
                outer_iv,
                outer_body,
                &par_defs,
                Some((fnid, end, k_var, *fbody, *op, ffty)),
                &pat,
                d_out_slice,
                d_scalar_cotangent,
                env,
            )?;
        }
    }

    // 3) Dependencias de parámetros escalares flotantes externos dentro de `outer_body`.
    let scalar_deps = collect_fold_scalar_deps(b.module, outer_body, env);
    for (dep_var, dep_fty) in scalar_deps {
        let iv = b.fresh("si");
        let mut fnodes = Vec::new();
        let mut sub = HashMap::new();
        sub.insert(outer_iv.to_string(), Expr::Var(iv.clone()));
        let ys = clone_region_into(b, outer_body, &mut sub, &mut fnodes);
        let mut local_env = env.clone();
        local_env.insert(outer_iv.to_string(), TypeExpr::u64_wrap());
        for &fnid in &fnodes {
            infer_node_types(b.module, b.module.node(fnid), &mut local_env);
        }
        let seed_dy = match (d_out_slice, d_scalar_cotangent) {
            (Some(ds), _) => Expr::Index(
                Box::new(Expr::Var(ds.to_string())),
                Box::new(Expr::Var(iv.clone())),
            ),
            (None, Some(dc)) => dc.clone(),
            _ => dep_fty.lit(1.0),
        };
        let mut seed = HashMap::new();
        if let Some(Expr::Var(v)) = ys.first() {
            seed.insert(v.clone(), seed_dy);
        }
        let rev = reverse_scalar_nodes(b, &fnodes.clone(), &local_env, seed, &mut fnodes, false)?;
        let contrib = rev
            .var_grads
            .get(&dep_var)
            .cloned()
            .unwrap_or_else(|| dep_fty.lit(0.0));
        let fbody = b.module.alloc_region(Region {
            nodes: fnodes,
            hints: vec![],
            term: Terminator::Yield(vec![(None, contrib)]),
            term_at: Default::default(),
        });
        let acc = b.fresh(&format!("d_{}", dep_var.trim_start_matches('%')));
        b.push(
            out_nodes,
            vec![acc.clone()],
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: dep_fty.to_type(),
                start: u64_lit(0),
                end: outer_len.clone(),
                init: dep_fty.lit(0.0),
                idx_var: iv,
                body: fbody,
                lend: vec![],
            },
        );
        add_grad(b, out_nodes, scalar_grads, &dep_var, Expr::Var(acc), dep_fty);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Orquestación principal a nivel de función
// ---------------------------------------------------------------------------

fn add_reverse_diff_impl(module: &mut Module, opts: &GradOptions) -> Result<usize, String> {
    let orig = module
        .find_function(&opts.fn_name)
        .ok_or_else(|| format!("autodiff: no existe la función `{}`", opts.fn_name))?
        .clone();

    if opts.wrt.is_empty() {
        return Err("autodiff: `--wrt` debe indicar al menos un parámetro".into());
    }
    let mut wrt_seen = HashSet::new();
    let mut wrt_params: Vec<(String, TypeExpr, FloatTy)> = Vec::new();
    for w in &opts.wrt {
        if !wrt_seen.insert(w.clone()) {
            return Err(format!("autodiff: parámetro `{w}` repetido en `--wrt`"));
        }
        let Some((_, ty)) = orig.params.iter().find(|(p, _)| p == w) else {
            return Err(format!(
                "autodiff: la función `{}` no tiene parámetro `{w}`",
                orig.name
            ));
        };
        let Some(fty) = FloatTy::elem_of(ty) else {
            return Err(format!(
                "autodiff: el parámetro `{w}` no es flotante ni slice flotante"
            ));
        };
        if matches!(ty, TypeExpr::Slice { cap: CapMode::Mut, .. }) {
            return Err(format!(
                "autodiff: `{w}` es un slice `mut` de salida; indica parámetros de entrada (`shr` o escalares)"
            ));
        }
        wrt_params.push((w.clone(), ty.clone(), fty));
    }

    // Identificar el tipo de salida diferenciable: escalar flotante (modo pérdida) o slice `mut` (modo VJP).
    let scalar_ret = orig
        .returns
        .iter()
        .enumerate()
        .find_map(|(i, (_, ty))| FloatTy::from_type(ty).map(|f| (i, f)));

    // Slices `mut` de salida en parámetros (modo VJP si no hay retorno escalar flotante).
    let mut_out_slices: Vec<(String, String, FloatTy)> = orig
        .params
        .iter()
        .filter_map(|(p, ty)| match ty {
            TypeExpr::Slice {
                region,
                cap: CapMode::Mut,
                elem,
            } => FloatTy::from_type(elem).map(|f| (p.clone(), region.clone(), f)),
            _ => None,
        })
        .collect();

    if scalar_ret.is_none() && mut_out_slices.is_empty() {
        return Err(format!(
            "autodiff: `{}` no devuelve ningún escalar flotante ni escribe un slice flotante `mut`",
            orig.name
        ));
    }

    let grad_name = opts
        .grad_name
        .clone()
        .unwrap_or_else(|| format!("{}_grad", orig.name));
    if module.find_function(&grad_name).is_some() {
        return Err(format!(
            "autodiff: ya existe una función `{grad_name}` en el módulo"
        ));
    }

    // Sembrar nombres usados para higiene estricta.
    let mut seed_names: Vec<String> = orig.region_params.clone();
    for (p, _) in &orig.params {
        seed_names.push(p.clone());
    }
    collect_region_names(module, orig.body, &mut seed_names);

    let mut b = Builder::new(module, seed_names);
    let inlined_body = inline_pure_calls_region(&mut b, orig.body, 0);

    // Poblar tipos de todo el cuerpo inlined.
    let mut env: HashMap<String, TypeExpr> = HashMap::new();
    for (p, ty) in &orig.params {
        env.insert(p.clone(), ty.clone());
    }
    populate_region_types(b.module, inlined_body, &mut env);

    let body_reg = b.module.region(inlined_body).clone();

    // Construir el paso hacia adelante conservando la cinta local y difiriendo los `region.escape`
    // de buffers congelados hasta el final del paso inverso.
    let mut out_nodes: Vec<NodeId> = Vec::new();
    let mut deferred_escapes: Vec<(String, String)> = Vec::new();
    let mut world_var: Option<String> = orig
        .params
        .iter()
        .find_map(|(p, ty)| matches!(ty, TypeExpr::StateToken(r) if r == "world").then(|| p.clone()));
    let orig_had_world = world_var.is_some();

    // Mapeos de la cinta directa:
    // `alloc_len_of[tmp_slice] = (len_expr, fty)`
    // `freeze_of[tmp_slice] = frozen_slice`
    // `unfreeze_of[frozen_slice] = tmp_slice`
    let mut alloc_info: HashMap<String, (Expr, FloatTy)> = HashMap::new();
    let mut freeze_of: HashMap<String, String> = HashMap::new();
    let mut forward_nodes_kept: Vec<NodeId> = Vec::new();
    let mut escape_subst: HashMap<String, Expr> = HashMap::new();

    for &nid in &body_reg.nodes {
        let mut node = b.module.node(nid).clone();
        subst_kind(&mut node.kind, &escape_subst);
        match &node.kind {
            NodeKind::RegionAlloc { len, elem_ty, .. } => {
                if let (Some(s), Some(fty)) = (node.bindings.first(), FloatTy::from_type(elem_ty)) {
                    alloc_info.insert(s.clone(), (len.clone(), fty));
                }
                let new_nid = b.module.alloc_node(node);
                out_nodes.push(new_nid);
                forward_nodes_kept.push(new_nid);
            }
            NodeKind::RegionFreeze {
                slice: Expr::Var(orig_s),
                ..
            } => {
                if let Some(fs) = node.bindings.first() {
                    freeze_of.insert(orig_s.clone(), fs.clone());
                }
                let new_nid = b.module.alloc_node(node);
                out_nodes.push(new_nid);
                forward_nodes_kept.push(new_nid);
            }
            NodeKind::RegionEscape {
                from_region,
                state: Expr::Var(st),
                world_state,
            } => {
                // Diferir el escape hasta después de la pasada inversa para mantener viva la cinta.
                deferred_escapes.push((from_region.clone(), st.clone()));
                if let Some(w_bind) = node.bindings.first() {
                    escape_subst.insert(w_bind.clone(), world_state.clone());
                }
                if let Expr::Var(wv) = world_state {
                    world_var = Some(wv.clone());
                }
            }
            _ => {
                let new_nid = b.module.alloc_node(node);
                out_nodes.push(new_nid);
                forward_nodes_kept.push(new_nid);
            }
        }
    }

    let mut forward_rets = match &body_reg.term {
        Terminator::Return(es) => es.clone(),
        Terminator::Yield(items) => items.iter().map(|(_, e)| e.clone()).collect(),
    };
    for e in &mut forward_rets {
        subst_expr(e, &escape_subst);
    }

    // Recopilar todos los slices diferenciables: parámetros `wrt` de tipo slice + buffers locales congelados.
    let mut diff_slices: HashSet<String> = HashSet::new();
    let mut collector = SliceGradCollector::new();

    for (p, ty, fty) in &wrt_params {
        if matches!(ty, TypeExpr::Slice { .. }) {
            diff_slices.insert(p.clone());
            let len = b.slice_len(&mut out_nodes, p);
            collector.register(p, len, *fty);
        }
    }
    for (orig_s, (len, fty)) in &alloc_info {
        if let Some(fs) = freeze_of.get(orig_s) {
            diff_slices.insert(fs.clone());
            collector.register(fs, len.clone(), *fty);
        }
    }

    // Sembrar cotangentes iniciales:
    // - Si hay retorno escalar flotante: `d_loss = 1.0`.
    // - Si no hay retorno escalar flotante (modo VJP): parámetros `dy_<out>` de entrada `shr`.
    let mut scalar_grads: HashMap<String, Expr> = HashMap::new();
    let mut vjp_cotangent_params: Vec<(String, String, FloatTy)> = Vec::new();
    let mut mut_cotangent_map: HashMap<String, String> = HashMap::new();

    if let Some((ret_idx, fty)) = scalar_ret {
        if let Some(Expr::Var(v)) = forward_rets.get(ret_idx) {
            scalar_grads.insert(v.clone(), fty.lit(1.0));
        }
    } else {
        for (out_name, _, fty) in &mut_out_slices {
            let dy_reg = b.fresh_region(&format!("DY_{out_name}"));
            let dy_name = format!("dy_{out_name}");
            mut_cotangent_map.insert(out_name.clone(), dy_name.clone());
            vjp_cotangent_params.push((dy_name, dy_reg, *fty));
        }
    }

    // Recorrido inverso sobre los nodos del cuerpo principal.
    for &nid in forward_nodes_kept.iter().rev() {
        let node = b.module.node(nid).clone();
        match &node.kind {
            NodeKind::ParFor {
                out_slice: Expr::Var(out_s),
                idx_var,
                body,
                ..
            } => {
                // Determinar el cotangente entrante de `out_s`:
                // 1) Si es un parámetro `mut` en modo VJP → `dy_<out_s>`.
                // 2) Si es un buffer local congelado → materializar `collector[frozen_s]`.
                let d_out_opt = if let Some(dy) = mut_cotangent_map.get(out_s) {
                    Some(dy.clone())
                } else if let Some(fs) = freeze_of.get(out_s) {
                    collector.materialize_local_cotangent(&mut b, &mut out_nodes, fs)
                } else {
                    None
                };

                if let Some(d_out) = d_out_opt {
                    let outer_len = if let Some((len, _)) = alloc_info.get(out_s) {
                        len.clone()
                    } else {
                        b.slice_len(&mut out_nodes, out_s)
                    };
                    reverse_parallel_stage(
                        &mut b,
                        &mut out_nodes,
                        &mut collector,
                        &mut scalar_grads,
                        &diff_slices,
                        &outer_len,
                        idx_var,
                        *body,
                        Some(&d_out),
                        None,
                        &env,
                    )?;
                }
            }

            NodeKind::Fold {
                op,
                acc_ty,
                start,
                end,
                init,
                idx_var,
                body,
                ..
            } => {
                let Some(f_var) = node.bindings.first() else {
                    continue;
                };
                let Some(df) = scalar_grads.remove(f_var) else {
                    continue;
                };
                let Some(fty) = FloatTy::from_type(acc_ty) else {
                    continue;
                };
                if !matches!(start, Expr::Lit(Literal::UInt(0), _)) {
                    return Err("autodiff: solo se admiten `fold` raíz comenzando en 0".into());
                }
                match op {
                    ReduceOp::Add => {
                        if let Expr::Var(iv) = init {
                            add_grad(&mut b, &mut out_nodes, &mut scalar_grads, iv, df.clone(), fty);
                        }
                        reverse_parallel_stage(
                            &mut b,
                            &mut out_nodes,
                            &mut collector,
                            &mut scalar_grads,
                            &diff_slices,
                            end,
                            idx_var,
                            *body,
                            None,
                            Some(&df),
                            &env,
                        )?;
                    }
                    ReduceOp::Max | ReduceOp::Mul => {
                        // Diferenciar el cuerpo con `d_elem` en función de `fold_val` y propagar.
                        let mut one_seed = HashMap::new();
                        one_seed.insert(f_var.clone(), df);
                        let rev = reverse_scalar_nodes(
                            &mut b,
                            &[nid],
                            &env,
                            one_seed,
                            &mut out_nodes,
                            false,
                        )?;
                        for (k, v) in rev.var_grads {
                            if let Some(kfty) = env.get(&k).and_then(FloatTy::from_type) {
                                add_grad(&mut b, &mut out_nodes, &mut scalar_grads, &k, v, kfty);
                            }
                        }
                    }
                    _ => return Err(format!("autodiff: reducción fold<{op:?}> no soportada")),
                }
            }

            NodeKind::PrimOp { .. } | NodeKind::Cast { .. } | NodeKind::Gamma { .. } => {
                let rev = reverse_scalar_nodes(
                    &mut b,
                    &[nid],
                    &env,
                    std::mem::take(&mut scalar_grads),
                    &mut out_nodes,
                    false,
                )?;
                scalar_grads = rev.var_grads;
                if !rev.slice_grads.is_empty() {
                    // Lecturas escalares directas `slice[const_idx]` en el nivel superior.
                    for sg in rev.slice_grads {
                        if !diff_slices.contains(&sg.slice) {
                            continue;
                        }
                        let Some(len) = collector.lengths.get(&sg.slice).cloned() else {
                            continue;
                        };
                        let (reg, s, st0) =
                            b.alloc_slice(&mut out_nodes, &sg.slice, len, sg.fty.to_type());
                        let iv = b.fresh("i");
                        let mut bnodes = Vec::new();
                        let hit = b.u64_bin(&mut bnodes, "eq", Expr::Var(iv.clone()), sg.index);
                        let v = b.select(&mut bnodes, hit, sg.cotangent, sg.fty.lit(0.0));
                        let pbody = b.module.alloc_region(Region {
                            nodes: bnodes,
                            hints: vec![],
                            term: Terminator::Yield(vec![(None, v)]),
                            term_at: Default::default(),
                        });
                        let st1 = b.fresh("sp");
                        b.push(
                            &mut out_nodes,
                            vec![st1.clone()],
                            NodeKind::ParFor {
                                out_region: reg.clone(),
                                out_slice: Expr::Var(s.clone()),
                                out_state: Expr::Var(st0),
                                idx_var: iv,
                                body: pbody,
                            },
                        );
                        let (freg, fslice, ftok) =
                            b.freeze_slice(&mut out_nodes, &reg, &s, &st1, &sg.slice);
                        collector.push_frozen(&sg.slice, freg, fslice, ftok);
                    }
                }
            }

            _ => {}
        }
    }

    // Escribir los gradientes de salida para cada parámetro `wrt` de tipo slice.
    let mut new_region_params = orig.region_params.clone();
    let mut new_params = orig.params.clone();
    let mut new_where = orig.where_clauses.clone();
    let mut new_returns = Vec::new();
    let mut new_ret_exprs = Vec::new();

    // Conservar los retornos originales (reemplazando `st<world>` al final si corresponde).
    let mut world_ret_slot: Option<usize> = None;
    for (i, ((rname, rty), rexpr)) in orig.returns.iter().zip(&forward_rets).enumerate() {
        if matches!(rty, TypeExpr::StateToken(r) if r == "world") {
            world_ret_slot = Some(i);
        }
        new_returns.push((rname.clone(), rty.clone()));
        new_ret_exprs.push(rexpr.clone());
    }

    // Añadir parámetros VJP `dy_<out>` (si es modo VJP).
    for (dy_name, dy_reg, fty) in &vjp_cotangent_params {
        new_region_params.push(dy_reg.clone());
        new_params.push((
            dy_name.clone(),
            TypeExpr::Slice {
                region: dy_reg.clone(),
                cap: CapMode::Shr,
                elem: Box::new(fty.to_type()),
            },
        ));
    }

    // Añadir slices de salida `d_<p>` + tokens `s_d_<p>` para cada parámetro `wrt` de tipo slice,
    // y retornos escalares `d_<p>` para cada parámetro `wrt` escalar.
    let mut out_grad_regions: Vec<String> = Vec::new();
    for (p, ty, fty) in &wrt_params {
        match ty {
            TypeExpr::Slice { .. } => {
                let dreg = b.fresh_region(&format!("D_{p}"));
                let dslice = format!("d_{p}");
                let dstate = format!("s_d_{p}");
                new_region_params.push(dreg.clone());
                out_grad_regions.push(dreg.clone());
                new_params.push((
                    dslice.clone(),
                    TypeExpr::Slice {
                        region: dreg.clone(),
                        cap: CapMode::Mut,
                        elem: Box::new(fty.to_type()),
                    },
                ));
                new_params.push((dstate.clone(), TypeExpr::StateToken(dreg.clone())));
                let st_out = collector.write_param_grad(
                    &mut b,
                    &mut out_nodes,
                    p,
                    &dreg,
                    &dslice,
                    &dstate,
                    *fty,
                );
                new_returns.push((Some(format!("s_d_{p}'")), TypeExpr::StateToken(dreg)));
                new_ret_exprs.push(Expr::Var(st_out));
            }
            TypeExpr::Float { .. } => {
                let g = scalar_grads
                    .get(p)
                    .cloned()
                    .unwrap_or_else(|| fty.lit(0.0));
                new_returns.push((Some(format!("d_{p}")), fty.to_type()));
                new_ret_exprs.push(g);
            }
            _ => {}
        }
    }

    // Declarar `where disjoint(...)` entre las regiones VJP `dy` y las regiones mutables originales,
    // y entre todas las regiones de gradiente `mut` y las demás regiones.
    for (_, dy_reg, _) in &vjp_cotangent_params {
        for (_, out_reg, _) in &mut_out_slices {
            new_where.push(WhereClause::Disjoint(dy_reg.clone(), out_reg.clone()));
        }
    }
    for (i, dreg) in out_grad_regions.iter().enumerate() {
        for r in &orig.region_params {
            new_where.push(WhereClause::Disjoint(r.clone(), dreg.clone()));
        }
        for (_, dy_reg, _) in &vjp_cotangent_params {
            new_where.push(WhereClause::Disjoint(dy_reg.clone(), dreg.clone()));
        }
        for other in &out_grad_regions[i + 1..] {
            new_where.push(WhereClause::Disjoint(dreg.clone(), other.clone()));
        }
    }

    // Escapar todas las regiones locales diferidas y las creadas durante la pasada inversa.
    let all_escapes: Vec<(String, String)> = deferred_escapes
        .into_iter()
        .chain(collector.pending_escapes)
        .collect();

    if !all_escapes.is_empty() {
        let mut cur_w = match world_var {
            Some(wv) => wv,
            None => {
                let wname = "w_ad".to_string();
                new_params.push((wname.clone(), TypeExpr::StateToken("world".into())));
                wname
            }
        };
        for (reg, tok) in all_escapes {
            let next_w = b.fresh("w");
            b.push(
                &mut out_nodes,
                vec![next_w.clone()],
                NodeKind::RegionEscape {
                    from_region: reg,
                    state: Expr::Var(tok),
                    world_state: Expr::Var(cur_w),
                },
            );
            cur_w = next_w;
        }
        if let Some(slot) = world_ret_slot {
            new_ret_exprs[slot] = Expr::Var(cur_w);
        } else if !orig_had_world {
            new_returns.push((Some("w_ad'".into()), TypeExpr::StateToken("world".into())));
            new_ret_exprs.push(Expr::Var(cur_w));
        }
    }

    let grad_body = b.module.alloc_region(Region {
        nodes: out_nodes,
        hints: vec![],
        term: Terminator::Return(new_ret_exprs),
        term_at: Default::default(),
    });

    let grad_fn = FnDecl {
        name: grad_name,
        region_params: new_region_params,
        params: new_params,
        returns: new_returns,
        where_clauses: new_where,
        body: grad_body,
        span: Span::default(),
    };

    let idx = b.module.functions.len();
    b.module.functions.push(grad_fn);
    Ok(idx)
}

fn collect_region_names(module: &Module, rid: RegionId, out: &mut Vec<String>) {
    let reg = module.region(rid);
    for &nid in &reg.nodes {
        let n = module.node(nid);
        out.extend(n.bindings.iter().cloned());
        match &n.kind {
            NodeKind::RegionAlloc { region, .. } => out.push(region.clone()),
            NodeKind::RegionFreeze { frozen, .. } => out.push(frozen.clone()),
            NodeKind::ParFor { idx_var, .. } | NodeKind::Fold { idx_var, .. } => {
                out.push(idx_var.clone())
            }
            NodeKind::ThetaWhile {
                idx_var, acc_vars, ..
            } => {
                out.push(idx_var.clone());
                out.extend(acc_vars.iter().cloned());
            }
            _ => {}
        }
        for sub in child_regions(&n.kind) {
            collect_region_names(module, sub, out);
        }
    }
}
