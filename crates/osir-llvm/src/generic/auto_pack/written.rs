//! Prueba de que un productor local define el prefijo que devuelve.
//! Un cursor certificado p implica que [0,p) ya está escrito en toda
//! ejecución que llega aquí. La memoria es privada y nunca se lee.
use super::*;

#[derive(Clone, Default)]
struct Written {
    ends: HashSet<String>,
    // Pares (p,k) para los que p+k es un cursor certificado.
    sums: Vec<(Expr, Expr)>,
}

impl Written {
    fn has(&self, x: &Expr) -> bool {
        number(x) == Some(0) || matches!(x, Expr::Var(v) if self.ends.contains(v))
    }
}

pub(super) fn prefix(m: &Module, f: &FnDecl) -> bool {
    let dst = var(&f.params[2].0);
    // El productor se ha limitado antes a operaciones locales. Acotar también
    // el coste de demostrar invariantes y de seguir llamadas a auxiliares.
    let mut budget = 4096;
    if !packed_spans::unique(m, f.body, &f.params.iter().map(|p| p.0.clone()).collect()) {
        return false;
    }
    prove(m, f.body, &dst, Written::default(), &mut budget, 0)
        .is_some_and(|result| result.first() == Some(&true))
}

// Una vuelta que siempre continúa y escribe p+i cubre [p,p+max).
// Tener éxito en todas las guardas descarta el desbordamiento de p+max.
// Exigir la suma justo antes de la escritura evita buscar definiciones.
fn sequential_base(m: &Module, r: &Region, dst: &Expr, idx: &str) -> Option<Expr> {
    let Terminator::Yield(items) = &r.term else {
        return None;
    };
    if !matches!(items.first(), Some((_, Expr::Lit(Literal::Bool(true), _)))) {
        return None;
    }
    let [.., add, write] = r.nodes.as_slice() else {
        return None;
    };
    let NodeKind::Store { slice, index, .. } = &m.node(*write).kind else {
        return None;
    };
    let add = m.node(*add);
    let NodeKind::PrimOp { args, .. } = &add.kind else {
        return None;
    };
    let base = args.first()?;
    (slice == dst && result(add)? == *index && op(add, "u64.add", base, &var(idx)))
        .then(|| base.clone())
}

fn prove(
    m: &Module,
    rid: RegionId,
    dst: &Expr,
    mut written: Written,
    budget: &mut usize,
    depth: usize,
) -> Option<Vec<bool>> {
    if depth > 32 {
        return None;
    }
    let r = m.region(rid);
    fn mentions(e: &Expr, dst: &Expr) -> usize {
        match e {
            Expr::Index(v, i) => mentions(v, dst) + mentions(i, dst),
            Expr::Field(v, _) => mentions(v, dst),
            _ => usize::from(e == dst),
        }
    }
    for &id in &r.nodes {
        *budget = budget.checked_sub(1)?;
        let n = m.node(id);
        let mut uses = 0;
        for_each_expr_in_kind(&n.kind, &mut |e| uses += mentions(e, dst));
        let established = match &n.kind {
            NodeKind::Store { slice, index, .. } if slice == dst && uses == 1 => {
                if written.has(index) {
                    // La guarda del store prueba que p+1 cabe, aun con wrap.
                    let one = Expr::Lit(Literal::UInt(1), Some(TypeExpr::u64_wrap()));
                    written.sums.push((index.clone(), one));
                }
                continue;
            }
            NodeKind::SliceLen { slice } if slice == dst => continue,
            NodeKind::Call { callee, args, .. } if uses == 1 => {
                let at = args.iter().position(|v| v == dst)?;
                let f = m.find_function(callee)?;
                let names = f.params.iter().map(|p| p.0.clone()).collect();
                if !packed_spans::unique(m, f.body, &names) {
                    return None;
                }
                let mut local = Written::default();
                for ((name, _), arg) in f.params.iter().zip(args) {
                    if written.has(arg) {
                        local.ends.insert(name.clone());
                    }
                }
                prove(
                    m,
                    f.body,
                    &var(&f.params.get(at)?.0),
                    local,
                    budget,
                    depth + 1,
                )?
            }
            // Rechazar cualquier lectura, alias, paso indirecto o escape.
            _ if uses != 0 => return None,
            NodeKind::PrimOp { name, args, .. } if name == "u64.add" => {
                let [a, b] = args.as_slice() else { return None };
                if written.sums.iter().any(|(x, y)| x == a && y == b) {
                    written.ends.insert(n.bindings.first()?.clone());
                }
                continue;
            }
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => {
                let a = prove(m, *then_region, dst, written.clone(), budget, depth + 1)?;
                let b = prove(m, *else_region, dst, written.clone(), budget, depth + 1)?;
                a.into_iter().zip(b).map(|(x, y)| x && y).collect()
            }
            NodeKind::ThetaWhile {
                body,
                inits,
                acc_vars,
                idx_var,
                max,
            } => {
                // Invariante conjunta, desde la vuelta cero. Eliminar hipótesis
                // no conservadas y repetir hasta demostrar todas las restantes.
                let mut valid = inits.iter().map(|v| written.has(v)).collect::<Vec<_>>();
                loop {
                    let mut inner = written.clone();
                    for (name, known) in acc_vars.iter().zip(&valid) {
                        if *known {
                            inner.ends.insert(name.clone());
                        }
                    }
                    let next = prove(m, *body, dst, inner, budget, depth + 1)?;
                    if next.len() != valid.len() + 1 {
                        return None;
                    }
                    let mut changed = false;
                    for (v, &ok) in valid.iter_mut().zip(next.get(1..)?) {
                        changed |= *v && !ok;
                        *v &= ok;
                    }
                    if !changed {
                        break;
                    }
                }
                if let Some(base) = sequential_base(m, m.region(*body), dst, idx_var)
                    && written.has(&base)
                {
                    written.sums.push((base, max.clone()));
                }
                valid
            }
            _ => continue,
        };
        for (binding, ok) in n.bindings.iter().zip(established) {
            if ok {
                written.ends.insert(binding.clone());
            }
        }
    }
    let values = terminator_exprs(&r.term);
    if values.iter().any(|v| mentions(v, dst) != 0) {
        return None;
    }
    Some(values.into_iter().map(|v| written.has(v)).collect())
}
