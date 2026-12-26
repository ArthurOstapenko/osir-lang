//! Rematerialize a cheap, total point operation at one or two indexed
//! reads of its unique consumer. The source must be a shared parameter.
//! Keep the allocation and escape tokens paired. LLVM already elides an
//! allocation with no remaining slice uses.

use super::*;

pub(super) fn fuse(m: &mut Module, rid: RegionId, at: usize, facts: &RegionFacts) -> bool {
    let ids = &m.region(rid).nodes;
    let [a, p, f, c, e, ..] = &ids[at..] else {
        return false;
    };
    let (a, p, f, c, e) = (m.node(*a), m.node(*p), m.node(*f), m.node(*c), m.node(*e));
    let NodeKind::RegionAlloc {
        region,
        len: Expr::Var(n),
        elem_ty,
    } = &a.kind
    else {
        return false;
    };
    let NodeKind::ParMap {
        in_region,
        in_slice: Expr::Var(x),
        in_state,
        out_region,
        out_slice,
        out_state,
        body: producer,
        elem_var,
        ..
    } = &p.kind
    else {
        return false;
    };
    let NodeKind::RegionFreeze {
        region: owned,
        frozen,
        slice,
        state,
    } = &f.kind
    else {
        return false;
    };
    let NodeKind::ParFor {
        out_region: dst,
        out_slice: Expr::Var(y),
        out_state: token,
        idx_var,
        body,
    } = &c.kind
    else {
        return false;
    };
    let NodeKind::RegionEscape {
        from_region,
        state: released,
        world_state,
    } = &e.kind
    else {
        return false;
    };
    let ([tmp, t0], [input, t1], [z, z0], [output]) = (
        a.bindings.as_slice(),
        p.bindings.as_slice(),
        f.bindings.as_slice(),
        c.bindings.as_slice(),
    ) else {
        return false;
    };
    let var = |s: &String| Expr::Var(s.clone());
    if region != out_region
        || region != owned
        || frozen != from_region
        || *out_slice != var(tmp)
        || *out_state != var(t0)
        || *slice != var(tmp)
        || *state != var(t1)
        || *released != var(z0)
        || !facts.has_len_eq(x, y)
        || !facts.is_disjoint(in_region, dst)
        || !ids[..at].iter().any(|&id| {
            let node = m.node(id);
            node.bindings.first() == Some(n)
                && matches!(&node.kind, NodeKind::SliceLen {slice} if *slice == var(x))
        })
    {
        return false;
    }
    let Some(func) = m.functions.iter().find(|f| f.body == rid) else {
        return false;
    };
    if m.schedules.contains_key(&func.name)
        || !func.params.iter().any(|(name, ty)| {
            name == x && matches!(ty,TypeExpr::Slice {cap:CapMode::Shr,elem,..} if **elem==*elem_ty)
        })
    {
        return false;
    }
    let src = m.region(*producer);
    let mut dst_body = m.region(*body).clone();
    if !src.hints.is_empty() || !dst_body.hints.is_empty() || elem_var == idx_var {
        return false;
    }
    let [op] = src.nodes.as_slice() else {
        return false;
    };
    let op = m.node(*op).clone();
    let NodeKind::PrimOp { name, args, .. } = &op.kind else {
        return false;
    };
    if !matches!(
        name.as_str(),
        "f32.add"
            | "f32.sub"
            | "f32.mul"
            | "f32.neg"
            | "f32.abs"
            | "f64.add"
            | "f64.sub"
            | "f64.mul"
            | "f64.neg"
            | "f64.abs"
    ) || !args.contains(&var(elem_var))
        || !args
            .iter()
            .all(|v| matches!(v, Expr::Lit(..)) || *v == var(elem_var))
        || map_yield(&src.term, false) != Some((var(&op.bindings[0]), None))
        || !dst_body.nodes.iter().all(|&id| {
            matches!(
                m.node(id).kind,
                NodeKind::PrimOp { .. } | NodeKind::Cast { .. }
            )
        })
        || count_var_uses(m, *body).contains_key(elem_var)
        || dst_body
            .nodes
            .iter()
            .any(|&id| m.node(id).bindings.contains(elem_var))
    {
        return false;
    }
    let uses = count_var_uses(m, rid);
    let count = uses.get(z).copied().unwrap_or(0);
    if uses.get(tmp) != Some(&2) || !(1..=2).contains(&count) {
        return false;
    }

    // Build off to the side, and publish only if ALL uses were direct
    // scalar reads. Reject indirect uses, escaped slices and shared consumers.
    let mut bound = HashSet::new();
    collect_bound_names(m, rid, &mut bound);
    let mut rewritten = Vec::new();
    let mut replaced = 0;
    for &id in &dst_body.nodes {
        let mut node = m.node(id).clone();
        if let NodeKind::PrimOp { args, .. } = &mut node.kind {
            for arg in args {
                let Expr::Index(s, idx) = arg else { continue };
                if **s != var(z) || !matches!(&**idx, Expr::Var(_) | Expr::Lit(..)) {
                    continue;
                }
                let value = if **idx == var(idx_var) {
                    var(elem_var)
                } else {
                    Expr::Index(Box::new(var(x)), idx.clone())
                };
                let key = format!("%fused_{}_{}", at, replaced);
                if bound.contains(&key) {
                    return false;
                }
                let mut copy = op.clone();
                copy.bindings[0] = key.clone();
                subst_kind_exprs(&mut copy.kind, &HashMap::from([(elem_var.clone(), value)]));
                rewritten.push(copy);
                *arg = Expr::Var(key);
                replaced += 1;
            }
        }
        rewritten.push(node);
    }
    if replaced != count {
        return false;
    }
    let mut mapped = Node {
        bindings: vec![input.clone(), output.clone()],
        kind: NodeKind::ParMap {
            in_region: in_region.clone(),
            out_region: dst.clone(),
            in_slice: var(x),
            in_state: in_state.clone(),
            out_slice: var(y),
            out_state: token.clone(),
            idx_var: idx_var.clone(),
            elem_var: elem_var.clone(),
            body: *body,
        },
        span: c.span,
    };
    let escape = Node {
        bindings: e.bindings.clone(),
        kind: NodeKind::RegionEscape {
            from_region: region.clone(),
            state: var(t0),
            world_state: world_state.clone(),
        },
        span: e.span,
    };
    dst_body.nodes = rewritten.into_iter().map(|n| m.alloc_node(n)).collect();
    if let NodeKind::ParMap { body, .. } = &mut mapped.kind {
        *body = m.alloc_region(dst_body)
    }
    let pair = [m.alloc_node(mapped), m.alloc_node(escape)];
    m.region_mut(rid).nodes.splice(at + 1..at + 5, pair);
    true
}
