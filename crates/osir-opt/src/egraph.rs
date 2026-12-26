//! Extract short, single-use affine chains inside a verified RVSDG region.
//! Keep the destination binding, and let ordinary DCE remove dead producers.
use super::*;
use osir_core::egraph::{Processor, WrapOp, optimize_wrap};

struct Chain {
    source: String,
    width: IntWidth,
    ids: Vec<NodeId>,
    ops: Vec<WrapOp>,
}

fn operand(node: &Node) -> Option<(&str, IntWidth, WrapOp)> {
    let NodeKind::PrimOp {
        name,
        sem: Some(OpSem::Int(IntSem::Wrap)),
        args,
    } = &node.kind
    else {
        return None;
    };
    let [Expr::Var(input), Expr::Lit(Literal::UInt(c), _)] = args.as_slice() else {
        return None;
    };
    let (ty, op) = name.split_once('.')?;
    let width = match ty {
        "u32" => IntWidth::W32,
        "u64" => IntWidth::W64,
        _ => return None,
    };
    let op = match op {
        "mul" => WrapOp::Mul(*c),
        "shl" => WrapOp::Shl(*c),
        "add" => WrapOp::Add(*c),
        "sub" => WrapOp::Sub(*c),
        _ => return None,
    };
    Some((input, width, op))
}

pub(super) fn apply(m: &mut Module) {
    for index in 0..m.functions.len() {
        let f = &m.functions[index];
        let Some(cpu) = m
            .schedules
            .get(&f.name)
            .filter(|s| s.strategy.is_none())
            .and_then(|s| s.egraph_cpu)
        else {
            continue;
        };
        let name = f.name.clone();
        let unique = motion::unique_names(m, f.body, f.params.iter().map(|(name, _)| name.clone()).collect());
        let uses = count_var_uses(m, f.body);
        let mut todo = vec![f.body];
        let mut explored = 0;
        let mut selected = 0;
        let mut costs = (0, 0);
        let mut proof = String::new();
        let mut bounded = false;
        'regions: while let Some(rid) = todo.pop() {
            let mut chains = Vec::<Chain>::new();
            let mut prior = HashMap::<String, usize>::new();
            for &id in &m.region(rid).nodes {
                let node = m.node(id);
                todo.extend(child_regions(&node.kind));
                let Some((source, width, op)) = operand(node) else {
                    continue;
                };
                let Some(dst) = node.bindings.first() else {
                    continue;
                };
                let parent = prior
                    .get(source)
                    .copied()
                    .filter(|&i| chains[i].width == width && chains[i].ops.len() < 8);
                let idx = parent.unwrap_or_else(|| {
                    chains.push(Chain {
                        source: source.into(),
                        width,
                        ids: vec![],
                        ops: vec![],
                    });
                    chains.len() - 1
                });
                chains[idx].ids.push(id);
                chains[idx].ops.push(op);
                if uses.get(dst) == Some(&1) && unique.contains(dst) {
                    prior.insert(dst.clone(), idx);
                }
            }
            for chain in chains {
                if chain.ops.len() == 1 && !matches!(chain.ops[0],WrapOp::Mul(k) if k.is_power_of_two()) {
                    continue;
                }
                if explored >= 64 {
                    bounded = true;
                    break 'regions;
                }
                explored += 1;
                if let Some(choice) = rewrite(m, chain, cpu) {
                    selected += 1;
                    costs.0 += choice.before;
                    costs.1 += choice.after;
                    if proof.is_empty() {
                        proof = choice.proof;
                    }
                }
            }
        }
        let mut report = format!(
            "{name}: egraph wrap cpu({}) explored={explored} selected={selected}",
            cpu.name()
        );
        if selected == 0 {
            report.push_str(", retained original");
        } else {
            report.push_str(&format!(
                ", predicted work {} -> {} points on selected chains, first proof: {proof}",
                costs.0, costs.1
            ));
        }
        if bounded {
            report.push_str(", chain budget reached");
        }
        m.row_demand.push(report);
    }
}

fn rewrite(m: &mut Module, chain: Chain, cpu: Processor) -> Option<osir_core::egraph::WrapChoice> {
    let (prefix, bits) = if chain.width == IntWidth::W32 {
        ("u32", 32)
    } else {
        ("u64", 64)
    };
    let choice = optimize_wrap(&chain.ops, bits, cpu)?;
    let ty = TypeExpr::Int {
        signed: false,
        width: chain.width,
        sem: IntSem::Wrap,
    };
    let mut source = chain.source;
    for (&id, op) in chain.ids[chain.ids.len() - choice.ops.len()..].iter().zip(&choice.ops) {
        let (op, constant) = op.parts();
        let node = m.node_mut(id);
        node.kind = NodeKind::PrimOp {
            name: format!("{prefix}.{op}"),
            sem: Some(OpSem::Int(IntSem::Wrap)),
            args: vec![Expr::Var(source), Expr::Lit(Literal::UInt(constant), Some(ty.clone()))],
        };
        source = node.bindings[0].clone();
    }
    Some(choice)
}
