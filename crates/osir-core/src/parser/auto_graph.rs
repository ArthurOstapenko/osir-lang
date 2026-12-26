//! Automatic exact simplification of unscheduled CPU graphs.
use super::*;
use std::collections::BTreeMap;
use std::sync::OnceLock;

// Keep the library in a private parser. User declarations cannot shadow a
// proof or enable an unrequested rewrite. Verify once per compiler process.
fn library() -> Result<&'static recipes::Recipes, &'static ParseError> {
    static RULES: OnceLock<Result<recipes::Recipes, ParseError>> = OnceLock::new();
    RULES
        .get_or_init(|| {
            let src = concat!(
                "module optim.automatic v1\n",
                include_str!("../../../../lib/optim/laws.osirlib"),
                "\n",
                include_str!("../../../../lib/optim/strategies.osirlib"),
            );
            parse_sources(src, "", &Default::default(), UnitMode::Check, false).map(|p| p.recipes)
        })
        .as_ref()
}

// A consumer redirected to a shared producer must not turn a selected
// computation into a full one (or vice versa). Rebuild demand from scratch.
fn same_demand(nodes: &mut [Node], selected: bool) -> bool {
    let full: Vec<_> = nodes.iter_mut().map(|n| n.full.take().is_some()).collect();
    propagate(nodes, selected).is_ok()
        && nodes
            .iter()
            .zip(full)
            .all(|(n, was)| n.full.is_some() == was)
}

#[derive(Default)]
struct Changes {
    shared: usize,
    rules: BTreeMap<String, usize>,
}

fn reduce(
    nodes: &mut Vec<Node>,
    selected: bool,
    share: bool,
    rewrite: bool,
) -> Result<Changes, &'static str> {
    let mut changes = Changes::default();
    let common = Schedule {
        reuse: share,
        ..Schedule::default()
    };
    let rules = library().map_err(|_| "library proof failed")?;
    let limit = nodes.len();
    // Anchor each ABI parameter to its original position, including independent
    // calls of the same projection. Index shifts must not rename bias or weights.
    for (i, n) in nodes.iter_mut().enumerate().skip(1) {
        if !recipes::shareable(&n.op) {
            n.parameter = Some(i);
        }
    }
    let anchors: Vec<_> = nodes.iter().filter_map(|n| n.parameter).collect();
    for _ in 0..8 {
        let before = nodes.len();
        *nodes = simplify(std::mem::take(nodes), &common);
        if nodes.len() < before {
            changes.shared += before - nodes.len();
            if !same_demand(nodes, selected) {
                return Err("sharing changed demand");
            }
        }
        let mut matched = false;
        for (id, rule) in rules.patterns.iter().filter(|_| rewrite) {
            let Some(root) = rule.reducing_root() else {
                continue;
            };
            if !nodes.iter().any(|n| n.op == root) {
                continue;
            }
            let count = rule.apply(nodes, limit)?;
            if count > 0 {
                if !same_demand(nodes, selected) {
                    return Err("rewrite changed demand");
                }
                *changes.rules.entry(id.clone()).or_default() += count;
                matched = true;
            }
        }
        if !matched {
            if nodes.iter().filter_map(|n| n.parameter).ne(anchors) {
                return Err("parameter order changed");
            }
            return Ok(changes);
        }
    }
    Err("rewrite round limit")
}

pub(super) fn choose(
    name: &str,
    nodes: &mut Vec<Node>,
    layers: &Layers,
    selected: bool,
) -> (String, Schedule, [String; 2]) {
    let (code, policy, report, slots) = automatic_temporaries(name, nodes, &Env::plain(layers), selected);
    let fallback = |reason: &str| {
        (
            code,
            policy,
            [
                format!("auto CPU graph: {reason}, retained original"),
                report,
            ],
        )
    };
    if nodes.len() > crate::egraph::MAX_NODES {
        return fallback("node budget");
    }
    let mut candidate = nodes.clone();
    let changes = match reduce(&mut candidate, selected, true, true) {
        Ok(changes) => changes,
        Err(reason) => return fallback(reason),
    };
    if candidate.len() >= nodes.len() {
        return fallback("no reduction");
    }
    let (code, mut policy, report, needed) =
        automatic_temporaries(name, &candidate, &Env::plain(layers), selected);
    if needed > slots {
        return fallback("more temporary slots");
    }
    policy.reuse = changes.shared > 0;
    policy.graph_rules = changes.rules.keys().cloned().collect();
    let mut decision = format!(
        "auto CPU graph: {} -> {} operations, reuse(common) shared {}",
        nodes.len() - 1,
        candidate.len() - 1,
        changes.shared
    );
    for (rule, count) in changes.rules {
        decision += &format!(", verified {rule} matched {count}");
    }
    *nodes = candidate;
    (code, policy, [decision, report])
}

/// Only closed graph expansions can enter the native calibration process.
pub struct GraphFamily(DispatchGraph, BTreeMap<String, Workload>);

pub fn graph_family(src: &str, recipes: &str, name: &str) -> Result<GraphFamily, String> {
    let mut p = parse_sources(src, recipes, &Default::default(), UnitMode::Check, false)
        .map_err(|e| e.to_string())?;
    if p.module.schedules.contains_key(name) {
        return Err("graph tuning requires a graph without an explicit schedule".into());
    }
    let g = p
        .recipes
        .dispatch_graphs
        .remove(name)
        .ok_or("expected an unscheduled f32 graph or a reassociable row reduction")?;
    if g.lowered.len() > crate::egraph::MAX_NODES {
        return Err("graph exceeds automatic node budget".into());
    }
    Ok(GraphFamily(g, p.recipes.workloads))
}

impl GraphFamily {
    /// Legality is independent of the scheduling heuristic. The first
    /// slice and output advance together. Other arguments are immutable
    /// whole-row vectors and never indexed by the worker offset.
    pub fn row_local_width(&self) -> Option<u32> {
        let g = &self.0;
        let width = g.lowered[0].width;
        if g.selected
            || width == 0
            || !g.layers.is_empty()
            || !g.lowered.iter().skip(1).all(|n| {
                n.width == width
                    && n.relative.is_none()
                    && (recipes::shareable(&n.op) || matches!(n.op.as_str(), "layernorm" | "bias"))
                    && n.inputs.iter().enumerate().all(|(port, _)| !n.mixes(port))
                    && n.op != "attention"
            })
        {
            return None;
        }
        let width = u32::try_from(width).ok()?;
        self.sample(width, 1)
            .ok()?
            .params
            .iter()
            .all(|&n| n == u64::from(width))
            .then_some(width)
    }

    /// Keep a single pointwise map on its fused path. Reductions and
    /// boundaries between otherwise fusible groups can amortize a split.
    pub fn independent_rows(&self) -> Option<u32> {
        let width = self.row_local_width()?;
        let nodes = &self.0.lowered;
        (nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "softmax" | "layernorm"))
            || nodes.len() > 3 && nodes.iter().any(|n| n.op == "bias"))
        .then_some(width)
    }

    /// Ancho de una fila de la entrada.
    pub fn width(&self) -> u32 {
        u32::try_from(self.0.lowered[0].width).unwrap_or(0)
    }

    pub fn sample(&self, width: u32, rows: u32) -> Result<GraphSample, &'static str> {
        let g = &self.0;
        if u64::from(width) != g.lowered[0].width || rows == 0 {
            return Err("expected graph input width x rows");
        }
        sample_layout(&g.lowered, &Env::plain(&g.layers), g.selected, &[rows], SAMPLE_WORK)
    }

    /// The same sequence and joint workspace bound as explicit graph autotune.
    pub fn workload(&self, name: &str) -> Result<Schedule, &'static str> {
        let work = self.1.get(name).ok_or("unknown graph workload")?;
        let g = &self.0;
        if (!g.selected && work.selection.is_some())
            || !work.sparse_rows.is_empty()
            || work.column_stride.is_some()
        {
            return Err("workload incompatible with graph input");
        }
        let sample = sample_layout(&g.lowered, &Env::plain(&g.layers), g.selected, &work.rows, SAMPLE_WORK)?;
        Ok(Schedule {
            sample,
            sample_width: g.lowered[0].width as u32,
            sample_rows: work.rows.clone(),
            workload: Some(work.clone()),
            ..Schedule::default()
        })
    }

    /// Zero is the static fallback. Other IDs cross the eight combinations of
    /// sharing, laws and fusion with nine storage policies (three low bits first).
    pub const LAST: u8 = 72;
    pub fn variant(&self, id: u8) -> Result<Module, String> {
        self.variant_with_rows(id, None)
    }

    /// Make the same row policy visible during expansion and LLVM emission.
    pub fn variant_with_rows(&self, id: u8, rows: Option<GraphRows>) -> Result<Module, String> {
        let g = &self.0;
        let mut nodes = g.lowered.clone();
        let name = "candidate_kernel";
        let (code, mut policy) = if id == 0 {
            let (code, policy, _) = choose(name, &mut nodes, &g.layers, g.selected);
            (code, policy)
        } else {
            let bits = id - 1;
            if id > Self::LAST {
                return Err("unknown graph policy".into());
            }
            let mut changes = reduce(&mut nodes, g.selected, bits & 1 != 0, bits & 2 != 0)?;
            // Spend the bounded search only on the fully fused candidate.
            // A non-reducing root is a reason to search, never a proof.
            if id == Self::LAST
                && !g.selected
                && nodes.len() <= 256
                && nodes
                    .iter()
                    .skip(1)
                    .all(|n| recipes::shareable(&n.op) && n.op != "attention")
            {
                let lib = library().map_err(|_| "invalid automatic rules")?;
                if lib.patterns.values().any(|r| {
                    r.expanding_root()
                        .is_some_and(|op| nodes.iter().any(|n| n.op == op))
                }) {
                    let policy = Schedule {
                        saturation: lib.patterns.keys().cloned().collect(),
                        ..Schedule::default()
                    };
                    let mut trial = nodes.clone();
                    let (_, visited) = saturate::search(&mut trial, &policy, lib);
                    if visited > 1 && trial.len() < nodes.len() && same_demand(&mut trial, false) {
                        nodes = trial;
                        changes.rules.insert("saturate".into(), visited);
                    }
                }
            }
            let storage = bits / 8;
            let mut policy = Schedule {
                graph_rows: rows,
                reuse_buffers: storage != 0,
                reuse_inplace: matches!(storage, 2 | 6..=8),
                scratch_limit: (storage >= 3).then_some(4 * 1024 * 1024),
                workspace: matches!(storage, 4 | 5 | 7 | 8),
                workspaces: matches!(storage, 5 | 8),
                inferred_temporaries: true,
                reuse: changes.shared != 0,
                graph_rules: changes.rules.into_keys().collect(),
                reuse_scalars: bits & 4 != 0,
                ..Schedule::default()
            };
            let mut slots = policy.clone();
            let lowered = lower(
                name,
                &nodes,
                &Env::plain(&g.layers),
                g.selected,
                &policy,
                policy.reuse_buffers.then_some(&mut slots),
            );
            policy.inplace_transfers = slots.inplace_transfers;
            policy.buffer_sources = slots.buffer_sources;
            policy.scratch_group = slots.scratch_group;
            policy.extra_scratch_groups = slots.extra_scratch_groups;
            if policy.scratch_group.is_empty() {
                policy.scratch_limit = None;
            }
            policy.reuse_buffers =
                !policy.buffer_sources.is_empty() || policy.scratch_limit.is_some();
            policy.reuse_scalars &= lowered.fused > 0;
            (lowered.code, policy)
        };
        let before = sample_layout(&g.lowered, &Env::plain(&g.layers), g.selected, &[1], SAMPLE_WORK)?;
        let after = sample_layout(&nodes, &Env::plain(&g.layers), g.selected, &[1], SAMPLE_WORK)?;
        if before.params != after.params || before.output_width != after.output_width {
            return Err("graph candidate changed ABI".into());
        }
        let mut m =
            parse_module(&format!("module graph.tune v1\n{code}")).map_err(|e| e.to_string())?;
        policy.graph_rows = rows;
        m.schedules.insert(name.into(), policy);
        Ok(m)
    }
}
