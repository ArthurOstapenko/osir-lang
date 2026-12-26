//! Sumas que LLVM no puede vectorizar porque leen posiciones que salen de los datos
//! (`x[idx[j]]`) y comprueban sus límites en cada vuelta: con un acumulador, cada vuelta espera
//! a la suma anterior. Si la suma se puede reordenar (`reassoc`), aquí van cuatro a la vez, con
//! las posiciones de las cuatro calculadas y comprobadas antes de la primera lectura.
use super::*;

const WAYS: u64 = 4;
/// Cuerpos más largos ya tienen con qué llenar la espera.
const MAX_NODES: usize = 16;

pub(super) struct Ways {
    /// Lecturas `(slice, posición)` con la posición sacada de los datos.
    reads: Vec<(String, String)>,
    /// Nodos que hacen falta para calcular esas posiciones, en orden.
    first: Vec<NodeId>,
}

impl Em<'_> {
    pub(super) fn sums_in_ways(&self, b: &Body, (op, acc_ty): (ReduceOp, &TypeExpr), turns: Option<u64>, body: RegionId, idx_var: &str, hoists: &[(Rc<SliceV>, Hoist)]) -> Option<Ways> {
        let reg = self.module.region(body);
        if op != ReduceOp::Add
            || !matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. })
            || turns.is_some_and(|n| n < 2 * WAYS)
            || reg.nodes.len() > MAX_NODES
            || !self.region_is_streaming(body)
            || !b.fixed.is_empty()
            || b.spec.is_some()
            || b.defer.is_some()
            // El ancho ya lo ha elegido el autor.
            || self.plan.cpu_schedule.is_some_and(|s| s.width != 0 || s.interleave != 0)
            // Y con `prefetch`, el recorrido.
            || self.module.region(self.func.body).hints.iter().any(|h| matches!(h, Hint::Prefetch { .. }))
        {
            return None;
        }
        // Un índice que se lee dentro del cuerpo.
        let mut read: HashSet<&str> = HashSet::new();
        let mut pairs = Vec::new();
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let before = pairs.len();
            let mut vars = Vec::new();
            for_each_expr_in_kind(&node.kind, &mut |e| {
                index_pairs(e, &mut pairs);
                collect_expr_vars(e, &mut vars);
            });
            if pairs.len() > before || vars.iter().any(|v| read.contains(v.as_str())) {
                read.extend(node.bindings.iter().map(String::as_str));
            }
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        let checked = |s: &str, x: &str| {
            hoists.iter().any(|(sv, h)| {
                sv.name == s
                    && match h {
                        Hoist::Iv => x == idx_var,
                        Hoist::Off { var, .. } | Hoist::Rev { var, .. } | Hoist::Affine { var, .. } | Hoist::Stride { var, .. } | Hoist::Step { var, .. } => var == x,
                    }
            })
        };
        pairs.retain(|(s, x)| read.contains(x.as_str()) && !checked(s, x));
        pairs.dedup();
        if pairs.is_empty() {
            return None;
        }
        // Los nodos que dan esas posiciones, hacia atrás.
        let mut first = HashSet::new();
        let mut pending: Vec<String> = pairs.iter().flat_map(|(s, x)| match b.gates.get(&(s.clone(), x.clone())) {
            Some((ok, off)) => vec![ok.clone(), off.clone()],
            None => vec![x.clone()],
        }).collect();
        while let Some(v) = pending.pop() {
            if let Some(&id) = reg.nodes.iter().find(|&&id| self.module.node(id).bindings.contains(&v))
                && first.insert(id)
            {
                for_each_expr_in_kind(&self.module.node(id).kind, &mut |e| collect_expr_vars(e, &mut pending));
            }
        }
        Some(Ways { reads: pairs, first: reg.nodes.iter().copied().filter(|id| first.contains(id)).collect() })
    }

    /// El `fold` entero: las vueltas de cuatro en cuatro y las que sobran.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gen_ways(&mut self, b: &mut Body, w: &Ways, (op, acc_ty): (ReduceOp, &TypeExpr), (lo, hi): (&str, &str), init: &str, idx_var: &str, body: RegionId, hoists: &[(Rc<SliceV>, Hoist)]) -> LResult<String> {
        let lt = self.lty(acc_ty)?;
        let k = self.id();
        let (l_in, l_done) = (format!("ways{k}"), format!("waysd{k}"));
        let empty = self.tmp("empty");
        emit(b, format!("{empty} = icmp uge i64 {lo}, {hi}"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_in}"));
        block(b, &l_in);
        // Las lecturas seguidas se comprueban una vez, para todas las vueltas.
        let known = self.hoist_checks(b, lo, hi, hoists, body);
        b.near.retain(|(_, _, r, ..)| *r != body);
        let (groups, upto, all) = self.whole_turns(b, (lo, hi), WAYS);
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone());
        let inits: Vec<_> = (0..WAYS).map(|k| (if k == 0 { init.to_string() } else { "-0.0".into() }, lt)).collect();
        let mut f = self.loop_begin(b, "0", &groups, "i64", false, &inits, &[], body);
        // Desenrollado, LLVM adelanta todas las comprobaciones y se queda sin registros.
        f.rolled = true;
        let at = self.tmp("wat");
        emit(b, format!("{at} = shl nuw i64 {}, {}", f.iv, WAYS.ilog2()));
        let mut ways = Vec::new();
        let mut inside: Option<String> = None;
        for k in 0..WAYS {
            (b.vals, b.proven, b.pending) = snap.clone();
            let [j, i] = ["wj", "wi"].map(|n| self.tmp(n));
            emit(b, format!("{j} = or i64 {at}, {k}"));
            emit(b, format!("{i} = add i64 {lo}, {j}"));
            b.proven.extend(known.iter().map(|name| (name.clone(), i.clone())));
            b.vals.insert(idx_var.to_string(), V::S(i.clone(), TypeExpr::u64_wrap()));
            let mut made = HashMap::new();
            b.depth += 1;
            for &id in &w.first {
                self.gen_bind_node(b, body, id, &HashSet::new(), &mut Vec::new())?;
                if let Some(v) = b.vals.get(&self.module.node(id).bindings[0]) {
                    made.insert(id, v.clone());
                }
            }
            b.depth -= 1;
            for (s, x) in &w.reads {
                let gate = b.gates.get(&(s.clone(), x.clone())).map(|(ok, _)| ok.clone());
                let c = match (&gate, b.vals.get(s).cloned()) {
                    (Some(ok), _) => b.vals.get(ok).and_then(|v| if let V::S(r, _) = v { Some(r.clone()) } else { None }),
                    (None, Some(V::Slice(sv))) => {
                        let Some(V::S(r, _)) = b.vals.get(x).cloned() else { continue };
                        let c = self.bounds_cond(b, &sv, &r);
                        b.proven.insert((sv.name.clone(), r));
                        c
                    }
                    _ => None,
                };
                inside = match (inside, c) {
                    (Some(p), Some(c)) => {
                        let all = self.tmp("wok");
                        emit(b, format!("{all} = and i1 {p}, {c}"));
                        Some(all)
                    }
                    (p, c) => p.or(c),
                };
            }
            ways.push((i, made, (b.vals.clone(), b.proven.clone(), b.pending.clone())));
        }
        if let Some(c) = inside {
            self.trap_unless(b, &c);
        }
        let mut nexts = Vec::new();
        for ((acc, ..), (i, made, seen)) in f.accs.iter().zip(ways) {
            (b.vals, b.proven, b.pending) = seen;
            b.fixed = made;
            nexts.push(self.way(b, (op, acc_ty), acc, &i, &known, idx_var, body)?);
            b.fixed.clear();
        }
        let sums = self.loop_end(b, f, &nexts);
        let low = self.reduce(b, op, acc_ty, &sums[0], &sums[1])?;
        let high = self.reduce(b, op, acc_ty, &sums[2], &sums[3])?;
        let mut sum = self.reduce(b, op, acc_ty, &low, &high)?;
        if !all {
            (b.vals, b.proven, b.pending) = snap.clone();
            let f = self.loop_begin(b, &upto, hi, "i64", false, &[(sum, lt)], &[], body);
            let next = self.way(b, (op, acc_ty), &f.accs[0].0, &f.iv, &known, idx_var, body)?;
            sum = self.loop_end(b, f, &[next]).swap_remove(0);
        }
        (b.vals, b.proven, b.pending) = snap;
        b.pending.retain(|(_, _, r)| *r != body);
        let end = b.cur.clone();
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        let r = self.tmp("wsum");
        emit(b, format!("{r} = phi {lt} [ {init}, %{pre} ], [ {sum}, %{end} ]"));
        Ok(r)
    }

    /// Cuántos grupos de `ways` vueltas (potencia de dos) hay en `lo..hi`, que no está vacío,
    /// hasta dónde llegan y si se sabe que no sobra ninguna.
    pub(super) fn whole_turns(&mut self, b: &mut Body, (lo, hi): (&str, &str), ways: u64) -> (String, String, bool) {
        if let (Ok(l), Ok(h)) = (lo.parse::<u64>(), hi.parse::<u64>())
            && h >= l
        {
            let n = (h - l) / ways;
            return (n.to_string(), (l + n * ways).to_string(), l + n * ways == h);
        }
        let [span, groups, whole, upto] = ["wsp", "wgr", "wwh", "wto"].map(|n| self.tmp(n));
        emit(b, format!("{span} = sub i64 {hi}, {lo}"));
        emit(b, format!("{groups} = lshr i64 {span}, {}", ways.ilog2()));
        emit(b, format!("{whole} = and i64 {span}, {}", -(ways as i64)));
        emit(b, format!("{upto} = add i64 {lo}, {whole}"));
        (groups, upto, false)
    }

    /// Una vuelta en la posición `i`, sumada a `acc`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn way(&mut self, b: &mut Body, (op, acc_ty): (ReduceOp, &TypeExpr), acc: &str, i: &str, known: &[String], idx_var: &str, body: RegionId) -> LResult<String> {
        for name in known {
            b.proven.insert((name.clone(), i.to_string()));
        }
        b.vals.insert(idx_var.to_string(), V::S(i.to_string(), TypeExpr::u64_wrap()));
        b.depth += 1;
        let vals = self.gen_region(b, body);
        b.depth -= 1;
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        let [V::S(c, _)] = vals.as_slice() else {
            return Err(self.err("`fold` body must yield exactly one scalar"));
        };
        self.reduce(b, op, acc_ty, acc, c)
    }
}
