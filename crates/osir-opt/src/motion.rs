//! Move total operations across loop and branch boundaries. Each operand
//! must have a unique definition visible at the destination. Never speculate
//! indexed reads, floating operations, division or trapping arithmetic.
use super::*;
use osir_core::facts::node_binders;

pub(super) fn unique_names(m: &Module, root: RegionId, mut seen: HashSet<String>) -> HashSet<String> {
    let mut repeated = HashSet::new();
    let mut todo = vec![root];
    while let Some(r) = todo.pop() {
        for &id in &m.region(r).nodes {
            let node = m.node(id);
            for name in node.bindings.iter().chain(&node_binders(&node.kind)) {
                if !seen.insert(name.clone()) {
                    repeated.insert(name.clone());
                }
            }
            todo.extend(child_regions(&node.kind));
        }
    }
    let mut hints = vec![];
    hint_vars(m, root, &mut hints);
    seen.retain(|name| !repeated.contains(name));
    for name in hints {
        seen.remove(&name);
    }
    seen
}

fn movable(node: &Node, unique: &HashSet<String>, visible: &HashSet<String>) -> bool {
    let NodeKind::PrimOp { name, sem, args } = &node.kind else {
        return false;
    };
    let Some((ty, op)) = name.split_once('.') else {
        return false;
    };
    let total = if ty == "bool" {
        matches!(op, "and" | "or" | "xor" | "not" | "eq" | "ne")
    } else if ty.starts_with(['u', 'i']) {
        match op {
            "add" | "sub" | "mul" => matches!(sem, Some(OpSem::Int(IntSem::Wrap | IntSem::Sat))),
            "and" | "or" | "xor" | "not" | "popcount" | "ctz" | "clz" | "min" | "max" | "eq"
            | "ne" | "lt" | "le" | "gt" | "ge" => true,
            _ => false,
        }
    } else {
        false
    };
    total
        && node.bindings.len() == 1
        && unique.contains(&node.bindings[0])
        && args.iter().all(|arg| match arg {
            Expr::Lit(..) => true,
            Expr::Var(v) => visible.contains(v) && unique.contains(v),
            _ => false,
        })
}

pub(super) fn apply(m: &mut Module) {
    for index in 0..m.functions.len() {
        let f = &m.functions[index];
        let Some(policy) = m
            .schedules
            .get(&f.name)
            .map(|p| p.motion)
            .filter(|p| *p != ScalarMotion::default())
        else {
            continue;
        };
        let root = f.body;
        let name = f.name.clone();
        let mut params: HashSet<_> = f.params.iter().map(|(p, _)| p.clone()).collect();
        let unique = unique_names(m, root, params.clone());
        let mut moved = ScalarMotionCounts::default();
        apply_region(m, root, policy, &unique, &mut params, &mut moved);
        m.row_demand.push(format!(
            "{name}: scalar motion hoist={} sink={} rematerialize={} (total integer and boolean operations)",
            moved.hoist, moved.sink, moved.rematerialize
        ));
    }
}

fn apply_region(
    m: &mut Module,
    root: RegionId,
    policy: ScalarMotion,
    unique: &HashSet<String>,
    visible: &mut HashSet<String>,
    moved: &mut ScalarMotionCounts,
) {
    let original = m.region(root).nodes.clone();
    let mut outer = Vec::new();
    let mut local = Vec::new();
    for &id in &original {
        let kind = &m.node(id).kind;
        let loop_body = match kind {
            NodeKind::ThetaWhile { body, .. }
            | NodeKind::ThetaSeq { body, .. }
            | NodeKind::ParFor { body, .. }
            | NodeKind::ParMap { body, .. }
            | NodeKind::ParMapReduce { body, .. }
            | NodeKind::Fold { body, .. } => Some(*body),
            _ => None,
        };
        if loop_body.is_some() || matches!(kind, NodeKind::Gamma { .. }) {
            let binders = node_binders(kind);
            visible.extend(binders.iter().cloned());
            for sub in child_regions(kind) {
                apply_region(m, sub, policy, unique, visible, moved);
            }
            for v in binders {
                visible.remove(&v);
            }
        }
        // The current induction variable is out of scope here. A previously
        // hoisted value may feed later members of the same invariant chain.
        if policy.hoist
            && let Some(body) = loop_body
        {
            let mut inner = Vec::new();
            for &child in &m.region(body).nodes {
                if movable(m.node(child), unique, visible) {
                    let v = m.node(child).bindings[0].clone();
                    visible.insert(v.clone());
                    local.push(v);
                    outer.push(child);
                    moved.hoist += 1;
                } else {
                    inner.push(child);
                }
            }
            m.region_mut(body).nodes = inner;
        }
        for v in &m.node(id).bindings {
            if unique.contains(v) {
                local.push(v.clone());
                visible.insert(v.clone());
            }
        }
        outer.push(id);
    }
    m.region_mut(root).nodes = outer;
    for v in local {
        visible.remove(&v);
    }
    if (policy.sink || policy.rematerialize)
        && original
            .iter()
            .any(|&id| matches!(m.node(id).kind, NodeKind::Gamma { .. }))
    {
        // A move is legal iff every use belongs to this one gamma.
        // Accumulate targets by name instead of rescanning for each node.
        let uses = count_var_uses(m, root);
        let mut targets = HashMap::new();
        for &id in &original {
            let NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } = m.node(id).kind
            else {
                continue;
            };
            for arm in [then_region, else_region] {
                for (var, count) in count_var_uses(m, arm) {
                    let list = targets.entry(var).or_insert_with(Vec::new);
                    list.push((id, arm, count));
                }
            }
        }
        let mut remove = HashSet::new();
        let mut insert: HashMap<RegionId, Vec<NodeId>> = HashMap::new();
        for id in original {
            let node = m.node(id);
            if !movable(node, unique, unique) {
                continue;
            }
            let v = &node.bindings[0];
            let Some(arms) = targets.get(v) else { continue };
            if arms.iter().map(|entry| entry.2).sum::<usize>() != uses[v] {
                continue;
            }
            match arms.as_slice() {
                [(_, arm, _)] if policy.sink => {
                    insert.entry(*arm).or_default().push(id);
                    moved.sink += 1;
                }
                [(g, left, _), (h, right, _)] if policy.rematerialize && g == h => {
                    let copy = m.alloc_node(node.clone());
                    insert.entry(*left).or_default().push(id);
                    insert.entry(*right).or_default().push(copy);
                    moved.rematerialize += 1;
                }
                _ => continue,
            }
            remove.insert(id);
        }
        m.region_mut(root).nodes.retain(|id| !remove.contains(id));
        for (arm, nodes) in insert {
            m.region_mut(arm).nodes.splice(..0, nodes);
        }
    }
}

#[derive(Default)]
struct ScalarMotionCounts {
    hoist: usize,
    sink: usize,
    rematerialize: usize,
}
