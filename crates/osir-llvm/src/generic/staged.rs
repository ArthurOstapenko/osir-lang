//! Un `fold 0..n` de pocas vueltas con otros `fold` dentro, en dos bucles: el primero guarda
//! en la pila lo que da cada `fold` de dentro y el segundo hace las demás cuentas leyéndolo.
//! Con un bucle dentro LLVM no puede vectorizar el de fuera. El segundo ya no tiene ninguno.
//! Es la suma por grupos de los pesos comprimidos cuando solo hay una fila de entrada.

use super::byte_dots::LaneSums;
use super::*;

/// Vueltas del `fold` de fuera: lo que se guarda ocupa como mucho 512 bytes por `fold`.
const TURNS: std::ops::RangeInclusive<u64> = 4..=64;
/// Vueltas que se escriben seguidas.
const FEW: u64 = 16;

pub(super) struct Staged {
    /// `fold` de dentro, con el tipo de lo que dan.
    folds: Vec<(NodeId, TypeExpr, &'static str)>,
    /// Nodos del primer bucle, en orden: los `fold` y lo que necesitan.
    first: Vec<NodeId>,
}

impl Staged {
    /// Una vez leído el producto entero, su hueco sirve para el término
    /// escalado. Así se vectorizan las escalas sin cambiar el orden de la
    /// suma exterior, que puede perder muchos bits por cancelación.
    pub(super) fn scaled_terms(&self, acc_ty: &TypeExpr) -> bool {
        crate::arch::is_x86_64()
            && matches!(acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { .. } })
            && matches!(self.folds.as_slice(), [(_, _, "i32")])
    }
}

impl Em<'_> {
    pub(super) fn staged_fold(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), turns: Option<u64>, body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<Staged> {
        let free = match acc_ty {
            TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. } => op == ReduceOp::Add,
            TypeExpr::Int { sem: IntSem::Wrap, .. } => true,
            _ => false,
        };
        if !free || !turns.is_some_and(|n| TURNS.contains(&n)) || self.module.region(body).nodes.iter().any(|n| b.fixed.contains_key(n)) || !b.gates.is_empty() || b.spec.is_some() || b.defer.is_some() {
            return None;
        }
        let reg = self.module.region(body);
        let mut folds = Vec::new();
        let mut makes: HashMap<&str, NodeId> = HashMap::new();
        let mut reads = Vec::new();
        for &id in &reg.nodes {
            let node = self.module.node(id);
            match &node.kind {
                NodeKind::Fold { start: Expr::Lit(Literal::UInt(0), _), acc_ty, body, .. } if self.region_is_streaming(*body) => {
                    folds.push((id, acc_ty.clone(), mem_ty(acc_ty)?));
                }
                // Lo que puede atrapar deja un salto en el bucle.
                NodeKind::PrimOp { sem: Some(OpSem::Int(IntSem::Trap)), .. } | NodeKind::Cast { target_ty: TypeExpr::Int { sem: IntSem::Trap, .. }, .. } => return None,
                kind @ (NodeKind::Const { .. } | NodeKind::PrimOp { .. } | NodeKind::Cast { .. }) => {
                    for_each_expr_in_kind(kind, &mut |e| index_pairs(e, &mut reads));
                }
                _ => return None,
            }
            let [name] = node.bindings.as_slice() else { return None };
            makes.insert(name, id);
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut reads);
        }
        let checked = |s: &str, x: &str| {
            hoists.iter().any(|(sv, h)| {
                sv.name == s
                    && match h {
                        Hoist::Iv => x == idx_var,
                        Hoist::Off { var, .. } | Hoist::Rev { var, .. } | Hoist::Affine { var, .. } | Hoist::Stride { var, .. } | Hoist::Step { var, window: None, .. } => var == x,
                        Hoist::Step { .. } => false,
                    }
            })
        };
        let slice = |s: &str| match b.vals.get(s) {
            Some(V::Slice(sv)) => Some(sv.name.clone()),
            _ => None,
        };
        // Dentro de un bucle por filas solo con sumas enteras. Con `f32` no gana nada: en un Zen 2,
        // `llm_linear_q4g` con 8 grupos va igual o hasta un 2 % peor.
        if !b.fixed.is_empty() && !folds.iter().all(|(_, ty, _)| matches!(ty, TypeExpr::Int { .. })) {
            return None;
        }
        if folds.is_empty() || !reads.iter().all(|(s, x)| slice(s).is_some_and(|s| checked(&s, x))) {
            return None;
        }
        // Lo que necesitan los `fold`, hacia atrás.
        let mut needed: HashSet<NodeId> = HashSet::new();
        let mut pending: Vec<NodeId> = folds.iter().map(|f| f.0).collect();
        while let Some(id) = pending.pop() {
            if !needed.insert(id) {
                continue;
            }
            let mut vars = Vec::new();
            self.kind_vars(&self.module.node(id).kind, &mut vars);
            pending.extend(vars.iter().filter_map(|v| makes.get(v.as_str()).copied()));
        }
        let first = reg.nodes.iter().copied().filter(|id| needed.contains(id)).collect();
        Some(Staged { folds, first })
    }

    /// Los nombres que lee un nodo, con los de sus regiones.
    fn kind_vars(&self, kind: &NodeKind, out: &mut Vec<String>) {
        for_each_expr_in_kind(kind, &mut |e| collect_expr_vars(e, out));
        if let NodeKind::Fold { body, .. } = kind {
            let reg = self.module.region(*body);
            for &id in &reg.nodes {
                self.kind_vars(&self.module.node(id).kind, out);
            }
            for e in terminator_exprs(&reg.term) {
                collect_expr_vars(e, out);
            }
        }
    }

    /// El primer bucle. Devuelve dónde queda lo que da cada `fold` de dentro, que
    /// [`Em::staged_load`] lee en cada vuelta del segundo.
    pub(super) fn staged_first(&mut self, b: &mut Body, st: &Staged, (end, turns): (&str, u64), idx_var: &str, body: RegionId, hoists: &[(Rc<SliceV>, Hoist)]) -> LResult<Vec<String>> {
        let slots: Vec<String> = st.folds.iter().map(|_| self.tmp("stage")).collect();
        for (p, (_, _, lt)) in slots.iter().zip(&st.folds) {
            let _ = writeln!(b.entry_allocas, "  {p} = alloca [{turns} x {lt}], align 32");
        }
        // Los productos que guardan un registro por vuelta: `fold`, dónde y carriles.
        let mut wide: Vec<(usize, String, u64)> = Vec::new();
        let mut f = self.loop_begin(b, "0", end, "i64", false, &[], hoists, body);
        b.vals.insert(idx_var.to_string(), V::S(f.iv.clone(), TypeExpr::u64_wrap()));
        b.depth += 1;
        for &id in &st.first {
            let fold = st.folds.iter().position(|(n, ..)| *n == id);
            if fold.is_some() {
                b.lane_sums = LaneSums::Wanted;
            }
            let made = self.gen_bind_node(b, body, id, &HashSet::new(), &mut Vec::new());
            let sums = std::mem::take(&mut b.lane_sums);
            made?;
            if let Some(k) = fold {
                let Some(V::S(v, _)) = b.vals.get(&self.module.node(id).bindings[0]).cloned() else {
                    return Err(self.err("inner `fold` yields a scalar"));
                };
                if let LaneSums::Given(lanes) = sums {
                    let [to, p] = ["stage", "sp"].map(|x| self.tmp(x));
                    let _ = writeln!(b.entry_allocas, "  {to} = alloca [{turns} x <{lanes} x {}>], align 32", st.folds[k].2);
                    let lt = st.folds[k].2;
                    // Dos grupos seguidos pueden leer los mismos bytes.
                    f.unrolled |= lt == "float" && turns <= FEW;
                    emit(b, format!("{p} = getelementptr inbounds <{lanes} x {lt}>, ptr {to}, i64 {}", f.iv));
                    emit(b, format!("store <{lanes} x {lt}> {v}, ptr {p}, align 16"));
                    wide.push((k, to, lanes));
                    continue;
                }
                let (p, lt) = (self.tmp("sp"), st.folds[k].2);
                emit(b, format!("{p} = getelementptr inbounds {lt}, ptr {}, i64 {}", slots[k], f.iv));
                emit(b, format!("store {lt} {v}, ptr {p}, align {}", mem_bytes(lt)));
            }
        }
        b.depth -= 1;
        self.loop_end(b, f, &[]);
        b.pending.retain(|(_, _, r)| *r != body);
        for (k, from, lanes) in wide {
            let (_, ty, lt) = &st.folds[k];
            let vt = format!("<{lanes} x {lt}>");
            let add = match ty {
                TypeExpr::Float { sem, .. } => format!("fadd {}", fp_flags(*sem)),
                _ => "add".into(),
            };
            for g in (0..turns).step_by(lanes as usize) {
                // Los que faltan para llenar el último registro son ceros.
                let regs = (g..g + lanes)
                    .map(|j| {
                        if j >= turns {
                            return "zeroinitializer".to_string();
                        }
                        let [p, r] = ["sp", "sr"].map(|x| self.tmp(x));
                        emit(b, format!("{p} = getelementptr inbounds {vt}, ptr {from}, i64 {j}"));
                        emit(b, format!("{r} = load {vt}, ptr {p}, align 16"));
                        r
                    })
                    .collect();
                let sums = self.sum_lanes(b, regs, lanes, (add.trim_end(), lt));
                let p = self.tmp("sp");
                emit(b, format!("{p} = getelementptr inbounds {lt}, ptr {}, i64 {g}", slots[k]));
                let fits = turns - g;
                if fits >= lanes {
                    emit(b, format!("store {vt} {sums}, ptr {p}, align 4"));
                    continue;
                }
                let (v, list) = (self.tmp("sr"), (0..fits).map(|j| format!("i32 {j}")).collect::<Vec<_>>().join(", "));
                emit(b, format!("{v} = shufflevector {vt} {sums}, {vt} poison, <{fits} x i32> <{list}>"));
                emit(b, format!("store <{fits} x {lt}> {v}, ptr {p}, align 4"));
            }
        }
        Ok(slots)
    }

    /// Lo guardado para la vuelta `iv`, ya como valor de cada `fold` de dentro.
    pub(super) fn staged_load(&mut self, b: &mut Body, st: &Staged, slots: &[String], iv: &str) {
        for (p, (id, ty, lt)) in slots.iter().zip(&st.folds) {
            let [at, v] = ["sp", "sv"].map(|x| self.tmp(x));
            emit(b, format!("{at} = getelementptr inbounds {lt}, ptr {p}, i64 {iv}"));
            emit(b, format!("{v} = load {lt}, ptr {at}, align {}", mem_bytes(lt)));
            b.fixed.insert(*id, V::S(v, ty.clone()));
        }
    }
}
