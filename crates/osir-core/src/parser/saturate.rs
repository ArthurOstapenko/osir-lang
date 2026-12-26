//! Bounded equality saturation over complete DAGs. A state retains the
//! sharing and parameter order of a particular expansion. Only proven
//! passes can add a state to the equivalence class of the original graph.
use super::*;
use std::collections::HashSet;

const MAX_STATES: usize = 64;
const MAX_NODES: usize = 32768;

// Liveness at the graph boundary, before fusion and physical slot allocation.
// The peak counts elements for one row, excluding input and final output.
fn score(nodes: &[Node], peak_first: bool) -> (u128, u128) {
    let mut last = vec![0; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        for &arg in &node.inputs {
            last[arg] = i;
        }
    }
    let mut live = 0u128;
    let mut peak = 0;
    for (i, node) in nodes.iter().enumerate().skip(1) {
        if i + 1 < nodes.len() {
            live += node.width as u128;
        }
        peak = peak.max(live);
        for &arg in &node.inputs {
            if arg != 0 && last[arg] == i {
                live -= nodes[arg].width as u128;
                last[arg] = 0;
            }
        }
    }
    let count = (nodes.len() - 1) as u128;
    if peak_first {
        (peak, count)
    } else {
        (count, peak)
    }
}

fn key(nodes: &[Node]) -> Vec<(String, Vec<usize>, u64, bool)> {
    nodes
        .iter()
        .map(|n| (n.op.clone(), n.inputs.clone(), n.width, n.full.is_some()))
        .collect()
}

type State = (Vec<Node>, Vec<String>);

// The bounded path retains no separate hash index. Count allocated capacities
// rather than lengths, including the strings owned by nodes and proof paths.
fn retained(nodes: &Vec<Node>, path: &Vec<String>) -> u64 {
    let mut bytes = nodes.capacity() * size_of::<Node>() + path.capacity() * size_of::<String>();
    for node in nodes {
        bytes += node.name.capacity() + node.op.capacity()
            + node.inputs.capacity() * size_of::<usize>()
            + node.full.as_ref().map_or(0, String::capacity);
    }
    bytes += path.iter().map(String::capacity).sum::<usize>();
    bytes as u64
}

fn equivalent_state(a: &[Node], b: &[Node]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a,b)| {
        a.op == b.op && a.inputs == b.inputs && a.width == b.width
            && a.full.is_some() == b.full.is_some()
    })
}

// Ordinals always refer to the breadth-first enumeration, even when a
// more expensive intermediate state loses the static cost comparison.
// min_by_key retains the first occurrence on ties, as in the original pass.
fn extract(states: &[State], policy: &Schedule) -> (usize, (u128, u128)) {
    let cost = |i: usize| score(&states[i].0, policy.peak_first);
    match policy.search_state {
        Some(i) if i < states.len() => (i, cost(i)),
        Some(_) => (0, cost(0)), // The parser rejects unavailable ordinals.
        None => (0..states.len()).map(|i| (i, cost(i)))
            .min_by_key(|&(_, value)| value).expect("initial graph"),
    }
}

pub(super) fn search(
    nodes: &mut Vec<Node>,
    policy: &Schedule,
    recipes: &recipes::Recipes,
) -> (String, usize) {
    if nodes.len() > MAX_NODES {
        return ("node budget exceeded, retained original".into(), 0);
    }
    let budget = policy.saturation_budget;
    let start = budget.map(|_| std::time::Instant::now());
    let expired = || start.zip(budget).is_some_and(|(t,(ms,_))| {
        t.elapsed() >= std::time::Duration::from_millis(ms)
    });
    let mut bytes = 0;
    let mut memory_bound = false;
    let mut states = Vec::<State>::new();
    if let Some((_,limit)) = budget {
        let original = retained(nodes, &Vec::new());
        if original + (MAX_STATES * size_of::<State>()) as u64 > limit {
            return (format!("memory budget {limit} bytes, retained original"), 0);
        }
        states.reserve_exact(MAX_STATES);
        bytes = original + (states.capacity() * size_of::<State>()) as u64;
        if bytes > limit {
            return (format!("memory budget {limit} bytes, retained original"), 0);
        }
    }
    let initial = score(nodes, policy.peak_first);
    let mut seen = budget.is_none().then(|| HashSet::from([key(nodes)]));
    let limit = nodes.len() + 8192;
    let mut total = nodes.len();
    states.push((std::mem::take(nodes), Vec::new()));
    let mut cursor = 0;
    let mut bounded = false;
    'search: while cursor < states.len() {
        for name in &policy.saturation {
            if expired() { break 'search; }
            if states.len() >= MAX_STATES {
                bounded = true;
                break 'search;
            }
            let mut next = states[cursor].0.clone();
            match recipes.patterns[name].apply(&mut next, limit) {
                Ok(0) => continue,
                Err(_) => {
                    bounded = true;
                    continue;
                }
                Ok(_) => (),
            }
            if total + next.len() > MAX_NODES {
                bounded = true;
                continue;
            }
            if let Some(seen) = &mut seen {
                if !seen.insert(key(&next)) { continue; }
            } else if states.iter().any(|(old,_)| equivalent_state(old, &next)) {
                continue;
            }
            let mut path = states[cursor].1.clone();
            path.push(name.clone());
            if let Some((_,limit)) = budget {
                let more = retained(&next, &path);
                if more > limit - bytes {
                    memory_bound = true;
                    continue;
                }
                bytes += more;
            }
            total += next.len();
            states.push((next, path));
        }
        cursor += 1;
    }
    let (best, best_cost) = extract(&states, policy);
    if let Some((ms,_)) = budget && expired() {
        *nodes = states.swap_remove(0).0;
        return (format!("time budget {ms} ms, retained original"), 0);
    }
    let cost_report = budget.map_or_else(String::new, |(ms,limit)| {
        format!(", retained {bytes}/{limit} bytes, time budget {ms} ms")
    });
    let count = states.len();
    let (chosen, path) = states.swap_remove(best);
    *nodes = chosen;
    let objective = if policy.peak_first {
        "peak,ops"
    } else {
        "ops,peak"
    };
    let report = format!(
        "{} alternatives, cost({objective}) {initial:?} -> {best_cost:?}, path [{}], {}{cost_report}",
        count,
        path.join(","),
        if memory_bound {
            "memory budget reached"
        } else if bounded {
            "budget reached"
        } else {
            "fixed point"
        }
    );
    (report, count)
}

// Keep parameter-bearing operations and row-mixing boundaries distinct. A
// solution must still have the original parameter order and row demand.
pub(super) fn egraph(
    nodes: &mut Vec<Node>,
    policy: &Schedule,
    recipes: &recipes::Recipes,
    cpu: crate::egraph::Processor,
    selected: bool,
) -> String {
    use crate::egraph::{MAX_NODES, Term, search};
    let label = format!("egraph cpu({})", cpu.name());
    if nodes.len() > MAX_NODES {
        return format!("{label} node budget, retained original");
    }
    let rules = policy
        .saturation
        .iter()
        .map(|name| recipes.patterns[name].equation(name))
        .collect::<Vec<_>>();
    let mut anchors = Vec::new();
    let input = nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let op = if node.pointwise() && recipes::shareable(&node.op) {
                node.op.clone()
            } else {
                anchors.push(i);
                format!("#{i}")
            };
            Term {
                op,
                args: node.inputs.clone(),
                width: node.width,
                full: node.full.is_some(),
            }
        })
        .collect();
    let choice = match search(input, &rules, cpu) {
        Ok(choice) => choice,
        Err(reason) => return format!("{label} {reason}, retained original"),
    };
    let report = format!(
        "{label} predicted work {} -> {} points, {}",
        choice.before, choice.after, choice.report
    );
    if choice.after >= choice.before {
        return format!("{report}, retained original");
    }
    let mut next = Vec::new();
    let mut order = Vec::new();
    for (i, t) in choice.terms.iter().enumerate() {
        let (name, op, parameter) = if let Some(id) = t.op.strip_prefix('#') {
            let id = id.parse::<usize>().unwrap();
            order.push(id);
            (nodes[id].name.clone(), nodes[id].op.clone(), Some(id))
        } else {
            (format!("egraph#{i}"), t.op.clone(), None)
        };
        next.push(Node {
            parameter,
            name,
            op,
            width: t.width,
            inputs: t.args.clone(),
            full: None,
            relative: None,
            whole: parameter.is_some_and(|id| nodes[id].whole),
        });
    }
    if order != anchors
        || propagate(&mut next, selected).is_err()
        || next
            .iter()
            .zip(&choice.terms)
            .any(|(node, t)| node.full.is_some() != t.full)
    {
        return format!("{report}, parameter order or demand changed, retained original");
    }
    next.last_mut().unwrap().name.clone_from(&nodes.last().unwrap().name);
    let count = nodes.len() - 1;
    *nodes = next;
    format!("{report}, selected {count} -> {} operations", nodes.len() - 1)
}
