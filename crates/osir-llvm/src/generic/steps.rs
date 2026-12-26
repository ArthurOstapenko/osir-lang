//! Límites de lecturas por grupos en un `fold 0..n` con `n` constante.
//!
//! `s[base + g / 8]` avanza a escalones, y `s[base + (g / 2) · 32 + l]` lee una ventana en
//! cada vuelta. En las dos, lo que se suma a `base` empieza en 0 y no baja: basta comprobar
//! delante la última posición. Sin comprobaciones dentro, LLVM puede juntar las vueltas.

use super::*;

/// Con más recorrido que esto, `base + max` podría dar la vuelta y caer dentro.
const REACH: u64 = 1 << 48;

/// Posición de una vuelta: `base` más algo que va de 0 a `max` sin bajar.
struct Climb {
    /// Registro o literal, si no es 0.
    base: Option<String>,
    max: u64,
}

impl Em<'_> {
    /// Comprobaciones que se pueden sacar de `fold 0..n`, además de `known`: las de sus índices y
    /// las de las ventanas que leen los `fold` de dentro.
    pub(super) fn step_hoists(&self, b: &Body, body: RegionId, idx_var: &str, n: u64, known: &[(Rc<SliceV>, Hoist)]) -> Vec<(Rc<SliceV>, Hoist)> {
        let reg = self.module.region(body);
        let mut defs: HashMap<&str, &NodeKind> = HashMap::new();
        for &id in reg.nodes.iter().filter(|id| !b.fixed.contains_key(id)) {
            let node = self.module.node(id);
            defs.extend(node.bindings.iter().map(|v| (v.as_str(), &node.kind)));
        }
        let slice = |s: &str| match b.vals.get(s) {
            Some(V::Slice(sv)) => Some(sv.clone()),
            _ => None,
        };
        let covered = |s: &Rc<SliceV>, x: &str| {
            x == idx_var
                || known.iter().any(|(k, h)| {
                    k.name == s.name && matches!(h, Hoist::Off { var, .. } | Hoist::Rev { var, .. } | Hoist::Affine { var, .. } | Hoist::Stride { var, .. } | Hoist::Step { var, .. } if var == x)
                })
        };
        let mut out: Vec<(Rc<SliceV>, Hoist)> = Vec::new();
        let mut pairs = Vec::new();
        for &id in reg.nodes.iter().filter(|id| !b.fixed.contains_key(id)) {
            for_each_expr_in_kind(&self.module.node(id).kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        for (s, x) in pairs {
            if let Some(sv) = slice(&s)
                && !covered(&sv, &x)
                && let Some(c) = climb(b, &defs, &x, idx_var, n, 0)
                && let Some(count) = c.max.checked_add(1).filter(|&n| n < REACH)
                && !out.iter().any(|(o, h)| o.name == sv.name && matches!(h, Hoist::Step { var, .. } if *var == x))
            {
                out.push((sv, Hoist::Step { base: c.base.unwrap_or_else(|| "0".into()), count, var: x, window: None }));
            }
        }
        for &id in reg.nodes.iter().filter(|id| !b.fixed.contains_key(id)) {
            let kind = &self.module.node(id).kind;
            // `s[q + l]` en un `fold l in 0..m`, con `q` de este cuerpo.
            let NodeKind::Fold { start: Expr::Lit(Literal::UInt(0), _), end, idx_var: l, body: inner, .. } = kind else { continue };
            let m = match end {
                Expr::Lit(Literal::UInt(m), _) => Some(*m),
                Expr::Var(v) if !defs.contains_key(v.as_str()) => match b.vals.get(v) {
                    Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => r.parse().ok(),
                    _ => None,
                },
                _ => None,
            };
            let Some(m) = m.filter(|&m| m > 0) else { continue };
            let within = self.module.region(*inner);
            let mut adds: HashMap<&str, &str> = HashMap::new();
            for &k in &within.nodes {
                let node = self.module.node(k);
                if let (NodeKind::PrimOp { name, sem, args }, [x]) = (&node.kind, node.bindings.as_slice())
                    && name == "u64.add"
                    && wraps(sem)
                    && let [Expr::Var(p), Expr::Var(q)] = args.as_slice()
                {
                    if q == l {
                        adds.insert(x, p);
                    } else if p == l {
                        adds.insert(x, q);
                    }
                }
            }
            let mut pairs = Vec::new();
            for &k in &within.nodes {
                for_each_expr_in_kind(&self.module.node(k).kind, &mut |e| index_pairs(e, &mut pairs));
            }
            for e in terminator_exprs(&within.term) {
                index_pairs(e, &mut pairs);
            }
            for (s, x) in pairs {
                if let Some(sv) = slice(&s)
                    && let Some(&q) = adds.get(x.as_str())
                    && defs.contains_key(q)
                    && let Some(c) = climb(b, &defs, q, idx_var, n, 0)
                    && let Some(count) = c.max.checked_add(m).filter(|&n| n < REACH)
                    && !out.iter().any(|(o, h)| o.name == sv.name && matches!(h, Hoist::Step { var, .. } if var == q))
                {
                    out.push((sv, Hoist::Step { base: c.base.unwrap_or_else(|| "0".into()), count, var: q.into(), window: Some(m) }));
                }
            }
        }
        out
    }
}

fn wraps(sem: &Option<OpSem>) -> bool {
    matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
}

/// `x` como [`Climb`], si lo es para `idx_var` en `0..n`.
fn climb(b: &Body, defs: &HashMap<&str, &NodeKind>, x: &str, idx_var: &str, n: u64, depth: u8) -> Option<Climb> {
    if x == idx_var {
        return Some(Climb { base: None, max: n.checked_sub(1)? });
    }
    let NodeKind::PrimOp { name, sem, args } = defs.get(x).filter(|_| depth < 8)? else { return None };
    let [p, q] = args.as_slice() else { return None };
    if !wraps(sem) {
        return None;
    }
    let walk = |e: &Expr| match e {
        Expr::Var(v) => climb(b, defs, v, idx_var, n, depth + 1),
        _ => None,
    };
    // Lo que no cambia en el bucle.
    let outer = |e: &Expr| match e {
        Expr::Var(v) if v != idx_var && !defs.contains_key(v.as_str()) => match b.vals.get(v) {
            Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
            _ => None,
        },
        Expr::Lit(Literal::UInt(k), _) => Some(k.to_string()),
        _ => None,
    };
    let lit = |e: &Expr| outer(e).and_then(|r| r.parse::<u64>().ok());
    // Se escala solo lo que no lleva base: la base podría dar la vuelta.
    let scaled = |c: Climb, f: &dyn Fn(u64) -> Option<u64>| {
        if c.base.is_some() {
            return None;
        }
        Some(Climb { base: None, max: f(c.max)? })
    };
    match name.as_str() {
        "u64.shr" => {
            let k = lit(q).filter(|&k| k < 64)?;
            scaled(walk(p)?, &|m| Some(m >> k))
        }
        "u64.shl" => {
            let k = lit(q).filter(|&k| k < 32)?;
            scaled(walk(p)?, &|m| m.checked_mul(1 << k))
        }
        "u64.mul" => {
            let (c, k) = if let Some(k) = lit(q) { (walk(p)?, k) } else { (walk(q)?, lit(p)?) };
            scaled(c, &|m| m.checked_mul(k))
        }
        "u64.add" => match (walk(p), walk(q)) {
            (Some(c), Some(d)) => {
                let base = match (c.base, d.base) {
                    (Some(_), Some(_)) => return None,
                    (x, y) => x.or(y),
                };
                Some(Climb { base, max: c.max.checked_add(d.max)? })
            }
            (Some(c), None) if c.base.is_none() => Some(Climb { base: Some(outer(q)?), max: c.max }),
            (None, Some(c)) if c.base.is_none() => Some(Climb { base: Some(outer(p)?), max: c.max }),
            _ => None,
        },
        _ => None,
    }
}
