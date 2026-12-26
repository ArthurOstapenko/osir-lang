//! Filas y columnas de una suma por grupos: un `fold` corto con otro `fold` dentro, como el de
//! los pesos de 4 bits con una escala cada 32 ([`staged`](super::staged)).
//!
//! Cada columna lee muchas tablas pequeñas y comprobar sus límites cuesta tanto como sumar. Las
//! posiciones son `fila + k·columna` con `k` literal, así que si cabe la última columna caben
//! todas: se mira una vez por fila, y dentro del bucle se dice con `llvm.assume`.

use super::*;

/// Dónde empieza lo que se lee en una columna: `row + col · columna`.
#[derive(Clone, Default)]
struct Start {
    row: Option<String>,
    col: u64,
}

/// `count` elementos seguidos de un slice desde `base`.
pub(super) struct Window {
    len: String,
    base: String,
    at: Start,
    count: u64,
}

impl Em<'_> {
    /// ¿Es una suma que se puede reordenar, de vueltas contadas desde cero y con otra dentro?
    pub(super) fn sums_groups(&self, kind: &NodeKind) -> bool {
        let NodeKind::Fold { op, acc_ty, start: Expr::Lit(Literal::UInt(0), _), body, .. } = kind else { return false };
        let free = match acc_ty {
            TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. } => *op == ReduceOp::Add,
            TypeExpr::Int { sem: IntSem::Wrap, .. } => true,
            _ => false,
        };
        free && self.size_chain.is_none() && self.module.region(*body).nodes.iter().any(|&n| matches!(self.module.node(n).kind, NodeKind::Fold { .. }))
    }

    /// Calcula los índices de la columna `col` y devuelve lo que lee el `fold` de esa columna.
    /// Los nodos calculados quedan en `b.fixed`: `made` dice cuáles.
    pub(super) fn column_windows(&mut self, b: &mut Body, lp: &LoopParts, roles: &[(NodeId, String, Role)], col: &str, made: &mut Vec<NodeId>) -> LResult<Vec<Window>> {
        let module = self.module;
        let mut starts: HashMap<String, Start> = HashMap::new();
        let mut windows = Vec::new();
        for &id in &module.region(lp.body).nodes {
            let node = module.node(id);
            let [dst] = node.bindings.as_slice() else { continue };
            if let Some((_, _, role)) = roles.iter().find(|(n, ..)| *n == id) {
                let Some(V::S(r, _)) = b.vals.get(dst) else { continue };
                let at = if *role == Role::Col { Start { row: None, col: 1 } } else { Start { row: Some(r.clone()), col: 0 } };
                starts.insert(if *role == Role::Col { col.to_string() } else { r.clone() }, at);
                continue;
            }
            if let NodeKind::Fold { end, idx_var, body, .. } = &node.kind {
                let mut vars = Vec::new();
                collect_expr_vars(end, &mut vars);
                if !vars.iter().all(|v| b.vals.contains_key(v)) {
                    continue;
                }
                let (n, _) = self.eval_scalar(b, end, Some(&TypeExpr::u64_wrap()))?;
                let Some(n) = n.parse::<u64>().ok().filter(|n| (1..=1 << 31).contains(n)) else { continue };
                let mut hoists = self.hoist_candidates(b, *body, idx_var, "0", false);
                hoists.extend(self.step_hoists(b, *body, idx_var, n, &hoists));
                for (sv, h) in hoists {
                    let (base, count) = match h {
                        Hoist::Off { base, .. } => (base, n),
                        Hoist::Step { base, count, .. } => (base, count),
                        _ => continue,
                    };
                    if let Some(at) = starts.get(&base).filter(|_| count <= 1 << 31) {
                        windows.push(Window { len: sv.len.clone(), at: at.clone(), base, count });
                    }
                }
                continue;
            }
            let NodeKind::PrimOp { name, args, sem: None | Some(OpSem::Int(IntSem::Wrap)) } = &node.kind else { continue };
            let [x, y] = args.as_slice() else { continue };
            let known = |e: &Expr| match e {
                Expr::Lit(Literal::UInt(k), _) => Some(k.to_string()),
                Expr::Var(v) => match b.vals.get(v) {
                    Some(V::S(r, _)) => Some(r.clone()),
                    _ => None,
                },
                _ => None,
            };
            let (Some(x), Some(y)) = (known(x), known(y)) else { continue };
            let literal = |r: &str| r.parse::<u64>().ok();
            let scaled = |r: &str, k: Option<u64>| {
                let s = starts.get(r).filter(|s| s.row.is_none())?;
                let col = s.col.checked_mul(k?).filter(|c| *c <= 1 << 31)?;
                Some(Start { row: None, col })
            };
            let at = match name.as_str() {
                "u64.mul" => scaled(&x, literal(&y)).or_else(|| scaled(&y, literal(&x))),
                "u64.shl" => scaled(&x, literal(&y).filter(|k| *k < 32).map(|k| 1 << k)),
                "u64.add" => match (starts.get(&x), starts.get(&y)) {
                    (Some(p), Some(q)) if p.row.is_none() || q.row.is_none() => Some(Start { row: p.row.clone().or(q.row.clone()), col: p.col + q.col }).filter(|s| s.col <= 1 << 31),
                    _ => None,
                },
                _ => None,
            };
            let Some(at) = at else { continue };
            self.gen_bind_node(b, lp.body, id, &HashSet::new(), &mut Vec::new())?;
            let Some(v @ V::S(r, _)) = b.vals.get(dst) else { continue };
            starts.insert(r.clone(), at);
            b.fixed.insert(id, v.clone());
            made.push(id);
        }
        Ok(windows)
    }

    /// Atrapa si la última de las `n` columnas de la fila no cabe: esa vuelta atraparía.
    pub(super) fn check_last_column(&mut self, b: &mut Body, windows: &[Window], n: &str) {
        let last = self.tmp("glast");
        emit(b, format!("{last} = sub i64 {n}, 1"));
        for w in windows {
            let row = w.at.row.as_deref().unwrap_or("0");
            let [far, need, c1, room, c2, ok] = ["gfar", "gneed", "hb", "room", "hb", "hb"].map(|n| self.tmp(n));
            emit(b, format!("{far} = mul nuw i64 {last}, {}", w.at.col));
            emit(b, format!("{need} = add nuw i64 {far}, {}", w.count));
            emit(b, format!("{c1} = icmp ule i64 {row}, {}", w.len));
            emit(b, format!("{room} = sub i64 {}, {row}", w.len));
            emit(b, format!("{c2} = icmp ule i64 {need}, {room}"));
            emit(b, format!("{ok} = and i1 {c1}, {c2}"));
            self.trap_unless(b, &ok);
        }
    }

    /// Lo que ya se sabe de esta columna, como lo preguntan [`Em::hoist_checks`] y los bucles.
    pub(super) fn assume_windows(&mut self, b: &mut Body, windows: &[Window]) {
        self.decl("declare void @llvm.assume(i1)".into());
        for w in windows {
            let [c1, room, c2] = ["ga", "room", "ga"].map(|n| self.tmp(n));
            emit(b, format!("{c1} = icmp ule i64 {}, {}", w.base, w.len));
            emit(b, format!("call void @llvm.assume(i1 {c1})"));
            emit(b, format!("{room} = sub i64 {}, {}", w.len, w.base));
            emit(b, format!("{c2} = icmp ule i64 {}, {room}", w.count));
            emit(b, format!("call void @llvm.assume(i1 {c2})"));
        }
    }
}
