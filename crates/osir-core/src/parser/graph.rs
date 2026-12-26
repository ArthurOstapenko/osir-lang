//! A pure tensor DAG. The order of declarations is a topological ordering.
//! Full demand wins at joins; a single gather feeds all compact consumers.
use super::*;
use std::collections::HashMap;

#[path = "rewrite.rs"]
mod rewrite;
#[path = "saturate.rs"]
mod saturate;
#[path = "approx.rs"]
mod approx;
pub(in crate::parser) use approx::Operations;
use approx::Env;
#[path = "auto_graph.rs"]
mod auto_graph;
pub use auto_graph::{GraphFamily, graph_family};
pub(in crate::parser) use rewrite::{Law, VerifiedRule};

// Quality needs the size of the real layer, not a small synthetic matrix.
const SAMPLE_WORK: u128 = 1 << 26;
const REAL_WORK: u128 = 1 << 31;

#[derive(Clone)]
struct Node {
    // Preserve public parameter names across e-graph extraction.
    parameter: Option<usize>,
    name: String,
    op: String,
    width: u64,
    inputs: Vec<usize>,
    full: Option<String>,
    relative: Option<(u64, u64)>,
    // A library operation: it reads and computes every row.
    whole: bool,
}

// Keep the source term as well as the result of verified transformations.
pub(in crate::parser) struct DispatchGraph {
    original: Stage,
    layers: Layers,
    lowered: Vec<Node>,
    selected: bool,
    functions: std::ops::Range<usize>,
}

// Free parameters are positional. Two applications of the same layer have
// independent weights, even when both applications consume the same input.
// Include the physical weight layout: equal element counts do not suffice.
fn expression(nodes: &[Node], layers: &Layers) -> Stage {
    let mut slot = 0;
    let calls = nodes.iter().skip(1).map(|n| {
        let op = if let Some(l) = layers.get(&n.op) {
            let tile = match l.weight {
                Weight::Dense => 0,
                Weight::Frozen(width) => width,
                _ => unreachable!("only dense f32 projections are graph layers"),
            };
            let key = format!("projection@{slot}:{}:{}:{tile}:{}:{}", l.k, l.n, l.bias, l.relu);
            slot += 1 + usize::from(l.bias);
            key
        } else if matches!(n.op.as_str(), "bias" | "layernorm") {
            let key = format!("{}@{slot}:{}", n.op, n.width);
            slot += if n.op == "bias" { 1 } else { 2 };
            key
        } else {
            n.op.clone()
        };
        (op, n.inputs.clone())
    }).collect();
    Stage { arity: 1, calls }
}

impl DispatchGraph {
    pub(super) fn prove(&self, other: &Self, rows: &[u32], axis: DispatchAxis)
        -> Result<(u32, GraphSample), &'static str>
    {
        let width = self.lowered[0].width;
        if width != other.lowered[0].width || self.selected != other.selected {
            return Err("dispatch requires equal input widths and row selection");
        }
        let mut sample = sample_layout(&self.lowered, &Env::plain(&self.layers), self.selected, rows, SAMPLE_WORK)?;
        let second = sample_layout(&other.lowered, &Env::plain(&other.layers), other.selected, rows, SAMPLE_WORK)?;
        if sample.params != second.params || sample.output_width != second.output_width {
            return Err("dispatch requires identical parameter and output shapes");
        }
        let mut terms = rewrite::Terms::default();
        let mut roots = |g: &Self| {
            let mut root = |s: &Stage| *terms.classes(s).last().unwrap();
            [root(&g.original), root(&expression(&g.lowered, &g.layers))]
        };
        let left = roots(self);
        let right = roots(other);
        if !left.iter().any(|id| right.contains(id)) {
            return Err("cannot prove dispatch equivalence under ordered floating-point semantics");
        }
        sample.work = sample.work.max(second.work);
        sample.target = SampleTarget::Dispatch {
            branches: [self.functions.clone(), other.functions.clone()], axis,
        };
        Ok((width as u32, sample))
    }
}

// Parameter order follows the topological expansion of the public graph.
// Use wide counters before narrowing: a legal u32 dimension squared can
// overflow a u64 as soon as it is multiplied by the number of rows.
fn sample_layout(
    nodes: &[Node],
    env: &Env,
    selected: bool,
    rows: &[u32],
    budget: u128,
) -> Result<GraphSample, &'static str> {
    let count = u128::from(rows.iter().sum::<u32>());
    let params: Vec<_> = match env.abi {
        Some(abi) => abi.iter().map(|(_, len)| *len).collect(),
        None => env.parameters(nodes).into_iter().map(|p| p.len).collect(),
    };
    let mut work = 0u128;
    let mut storage = 0u128;
    for (i, n) in nodes.iter().enumerate() {
        let w = u128::from(n.width);
        let size = count * w;
        if size > 8388608 || n.relative.is_some() {
            return Err("unsupported or oversized graph sample");
        }
        work += size;
        if i == 0 {
            continue;
        }
        if n.whole {
            // Only the author knows the cost of a library operation.
            work += n.inputs.iter().map(|&j| count * u128::from(nodes[j].width)).sum::<u128>();
        } else if let Some(layer) = env.layers.get(&n.op) {
            if !matches!(layer.weight, Weight::Dense | Weight::Frozen(_)) {
                return Err("graph calibration requires f32 weights");
            }
            work += size * u128::from(layer.k);
        } else {
            match n.op.as_str() {
                "bias" | "layernorm" | SELECT => (),
                "attention" => {
                    let scores = rows.iter().map(|&r| u128::from(r).pow(2)).sum::<u128>();
                    work += scores * (2 * w + 4);
                }
                op if recipes::shareable(op) => (),
                _ => return Err("unsupported graph calibration operation"),
            }
        }
        if params.len() > 64 || work > budget {
            return Err("autotune graph sample exceeds workspace budget");
        }
    }
    for &p in &params {
        storage += u128::from(p);
    }
    if storage > 8388608 {
        return Err("autotune parameter budget exceeded");
    }
    Ok(GraphSample {
        target: SampleTarget::Rows,
        ell_indices: None,
        selected,
        params,
        output_width: nodes.last().unwrap().width as u32,
        work: work.min(u128::from(u32::MAX)) as u32,
    })
}

impl Node {
    fn pointwise(&self) -> bool {
        self.op == "bias"
            || (recipes::shareable(&self.op)
                && !matches!(self.op.as_str(), "softmax" | "attention"))
    }

    fn mixes(&self, port: usize) -> bool {
        self.whole || self.op == SELECT || (self.op == "attention" && port != 0)
    }
}

// Internal node: copies the requested rows after an operation that computes
// all of them. The space keeps it out of reach of user declarations.
const SELECT: &str = "selected rows";

/// The union of two demands is either the common runtime index vector or
/// the whole matrix. Every user has already been visited when we reach i.
fn propagate(nodes: &mut [Node], selected: bool) -> Result<(), String> {
    if !selected {
        nodes.last_mut().unwrap().full = Some("complete output".into());
    }
    let mut used = vec![false; nodes.len()];
    *used.last_mut().unwrap() = true;
    for i in (0..nodes.len()).rev() {
        if !used[i] {
            return Err(format!("unused graph node '{}'", nodes[i].name));
        }
        if nodes[i].whole && nodes[i].full.is_none() {
            nodes[i].full = Some("library operations compute all rows".into());
        }
        for port in 0..nodes[i].inputs.len() {
            let j = nodes[i].inputs[port];
            used[j] = true;
            if nodes[i].relative.is_some() {
                nodes[j].full = Some(format!("{}.P2C reads all keys", nodes[i].name));
            } else if nodes[i].whole {
                nodes[j].full = Some(format!("{} reads all rows", nodes[i].name));
            } else if nodes[i].op == "attention" && port != 0 {
                let role = if port == 1 { "K" } else { "V" };
                nodes[j].full = Some(format!("{}.{role} reads all rows", nodes[i].name));
            } else if nodes[i].full.is_some() && nodes[j].full.is_none() {
                nodes[j].full = Some(format!("required by {}", nodes[i].name));
            }
        }
    }
    Ok(())
}

// Inputs are slots 0..arity, then one slot per call in evaluation order.
// Expanding a stage remaps slots, never duplicates an argument expression.
#[derive(Clone)]
pub(in crate::parser) struct Stage {
    arity: usize,
    calls: Vec<(String, Vec<usize>)>,
}

fn unary_math(op: &str) -> bool {
    matches!(
        op,
        "abs" | "neg" | "sqrt" | "floor" | "ceil" | "exp" | "log"
    )
}

fn builtin(op: &str) -> Option<usize> {
    match op {
        "attention" | "fma" => Some(3),
        op if unary_math(op) => Some(1),
        "add" | "minimum" | "maximum" | "sub" | "mul" | "div" | "rem" | "pow" => Some(2),
        "relu" | "gelu" | "layernorm" | "softmax" | "bias" => Some(1),
        _ => None,
    }
}

impl Parser {
    pub(super) fn graph_name_taken(&self, name: &str, layers: &Layers) -> bool {
        builtin(name).is_some()
            || name == "relative_bias"
            || layers.contains_key(name)
            || self.recipes.stages.contains_key(name)
            || self.recipes.operations.contains_key(name)
    }

    pub(in crate::parser) fn stage_decl(&mut self, layers: &Layers) -> Result<(), ParseError> {
        self.expect_kw("stage")?;
        let name = self.expect_ident()?.0;
        if self.graph_name_taken(&name, layers) {
            return Err(self.err("duplicate or reserved stage name"));
        }
        self.expect(TokKind::LParen)?;
        let mut ids = HashMap::new();
        loop {
            let arg = self.expect_ident()?.0;
            if ids.insert(arg, ids.len()).is_some() {
                return Err(self.err("duplicate stage input"));
            }
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Eq)?;
        let mut body = Stage {
            arity: ids.len(),
            calls: vec![],
        };
        self.graph_call(layers, &ids, &mut body, 0)?;
        let mut used = vec![false; ids.len()];
        for &i in body.calls.iter().flat_map(|(_, args)| args) {
            if i < used.len() {
                used[i] = true;
            }
        }
        if used.contains(&false) {
            return Err(self.err("unused stage input"));
        }
        self.recipes.stages.insert(name, body);
        Ok(())
    }

    fn graph_call(
        &mut self,
        layers: &Layers,
        ids: &HashMap<String, usize>,
        body: &mut Stage,
        depth: usize,
    ) -> Result<usize, ParseError> {
        if depth >= 32 {
            return Err(self.err("graph expression too deep"));
        }
        let op = self.expect_ident()?.0;
        let arity = builtin(&op)
            .or_else(|| self.recipes.stages.get(&op).map(|s| s.arity))
            .or_else(|| self.recipes.operations.get(&op).map(|o| o.inputs.len()));
        let n = match (arity, layers.contains_key(&op)) {
            (Some(_), true) => {
                return Err(self.err(format!("layer '{op}' conflicts with a graph operation")));
            }
            (Some(n), false) => n,
            (None, true) => 1,
            _ => return Err(self.err(format!("unknown graph operation '{op}'"))),
        };
        self.expect(TokKind::LParen)?;
        let mut args = vec![];
        for j in 0..n {
            if j != 0 {
                self.expect(TokKind::Comma)?;
            }
            args.push(if self.peek_kind(1) == &TokKind::LParen {
                self.graph_call(layers, ids, body, depth + 1)?
            } else {
                let arg = self.expect_ident()?.0;
                *ids.get(&arg)
                    .ok_or_else(|| self.err(format!("unknown graph input '{arg}'")))?
            });
        }
        self.expect(TokKind::RParen)?;
        let stage = self.recipes.stages.get(&op);
        if body.calls.len() + stage.map_or(1, |s| s.calls.len()) > 1024 {
            return Err(self.err("graph expression exceeds 1024 operations"));
        }
        if let Some(stage) = stage {
            for (name, slots) in &stage.calls {
                // A later layer must not shadow a builtin captured in a recipe.
                if (builtin(name).is_some() || self.recipes.operations.contains_key(name))
                    && layers.contains_key(name)
                {
                    return Err(
                        self.err(format!("layer '{name}' conflicts with a graph operation"))
                    );
                }
                let inputs = slots.iter().map(|&i| args[i]).collect();
                args.push(body.arity + body.calls.len());
                body.calls.push((name.clone(), inputs));
            }
        } else {
            body.calls.push((op, args));
        }
        Ok(body.arity + body.calls.len() - 1)
    }

    pub(super) fn parse_graph(
        &mut self,
        name: &str,
        layers: &Layers,
        span: Span,
    ) -> Result<(), ParseError> {
        self.expect_kw("graph")?;
        self.expect(TokKind::LParen)?;
        let width = self.dimension()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::LBrace)?;
        let mut nodes = vec![Node {
            parameter: None,
            name: "x".into(),
            op: "input".into(),
            width,
            inputs: vec![],
            full: None,
            relative: None,
            whole: false,
        }];
        let mut ids = HashMap::from([("x".to_string(), 0usize)]);
        while !self.is_kw("gather") && !self.is_kw("output") {
            let (id, _) = self.expect_ident()?;
            if ids.contains_key(&id) {
                return Err(self.err(format!("duplicate graph node '{id}'")));
            }
            self.expect(TokKind::Eq)?;
            let mut body = Stage {
                arity: nodes.len(),
                calls: vec![],
            };
            // A unary relative_bias may also name a user-defined projection.
            let relative = if self.is_kw("relative_bias") && self.peek_kind(3) == &TokKind::Comma {
                if nodes.len() != 1 {
                    return Err(self.err("relative_bias requires the input P2C table"));
                }
                self.bump();
                self.expect(TokKind::LParen)?;
                self.expect_kw("x")?;
                self.expect(TokKind::Comma)?;
                let heads = self.dimension()?;
                self.expect(TokKind::Comma)?;
                let dim = self.dimension()?;
                self.expect(TokKind::RParen)?;
                if !self.is_kw("gather") {
                    return Err(self.err("relative_bias must be followed by gather"));
                }
                body.calls.push(("relative_bias".into(), vec![0]));
                Some((heads, dim))
            } else {
                self.graph_call(layers, &ids, &mut body, 0)?;
                None
            };
            let last = nodes.len() + body.calls.len() - 1;
            ids.insert(id.clone(), last);
            for (op, inputs) in body.calls {
                let widths: Vec<_> = inputs.iter().map(|&i| nodes[i].width).collect();
                let operations = &self.recipes.operations;
                let whole = relative.is_none() && operations.contains_key(&op);
                let width = if relative.is_some() {
                    widths[0]
                } else {
                    Env { layers, operations, abi: None }
                        .width(&op, &widths)
                        .map_err(|why| self.err(format!("{why} at '{id}'")))?
                };
                let name = if nodes.len() == last {
                    id.clone()
                } else {
                    format!("{id}#{}", nodes.len())
                };
                nodes.push(Node {
                    parameter: None,
                    name,
                    op,
                    width,
                    inputs,
                    full: None,
                    relative,
                    whole,
                });
            }
        }
        let selected = self.is_kw("gather");
        self.bump();
        self.expect(TokKind::LParen)?;
        let out = self.expect_ident()?.0;
        if nodes.len() < 2 || out != nodes.last().unwrap().name {
            return Err(self.err("the graph must return its final operation"));
        }
        if selected {
            self.expect(TokKind::Comma)?;
            self.expect_kw("rows")?;
        }
        self.expect(TokKind::RParen)?;
        // From here on the graph is the one that will be compiled.
        let abi = self.approximate(name, &mut nodes, layers, span)?;
        let approximated = abi.is_some();
        if nodes.len() < 2 {
            return Err(self.err("the substitution removes every operation"));
        }
        if selected && nodes.last().unwrap().whole {
            let last = nodes.last().unwrap();
            nodes.push(Node {
                parameter: None,
                name: format!("{}#rows", last.name),
                op: SELECT.into(),
                width: last.width,
                inputs: vec![nodes.len() - 1],
                full: None,
                relative: None,
                whole: false,
            });
        }
        let operations = self.recipes.operations.clone();
        let env = &Env { layers, operations: &operations, abi: abi.as_deref() };
        if let Some(policy) = self.module.schedules.get_mut(name)
            && !policy.algorithms.is_empty()
        {
            if policy.workload.as_ref().is_some_and(|w| w.column_stride.is_some()) {
                return Err(self.err("column_stride requires ELL calibration"));
            }
            if policy.algorithms.iter().any(|id| self.recipes.schedules[id].reuse_prepared) {
                return Err(self.err("reuse(prepared) requires a frozen projection"));
            }
            if !selected && policy.workload.as_ref().is_some_and(|w| w.selection.is_some()) {
                return Err(self.err("workload selection requires gather"));
            }
            let budget = if policy.quality.is_empty() { SAMPLE_WORK } else { REAL_WORK };
            policy.sample =
                sample_layout(&nodes, env, selected, &policy.sample_rows, budget).map_err(|why| {
                    ParseError {
                        message: why.into(),
                        span,
                    }
                })?;
            policy.sample_width = width as u32;
        }
        if let Some(policy) = self.module.schedules.get(name) {
            // Check every alternative before the timing process is allowed to
            // run, including those that will not be chosen on this machine.
            let alternative_cap = policy.algorithms.iter()
                .filter_map(|id| self.recipes.schedules[id].row_cache)
                .map(|(_, cap, _)| cap)
                .min();
            if alternative_cap.is_some() && (policy.workload.is_none() || policy.sample_rows.len() < 2) {
                return Err(self.err("row cache alternatives require a workload of at least two calls"));
            }
            for candidate in std::iter::once(policy).chain(policy.algorithms.iter().map(|id| &self.recipes.schedules[id])) {
                if candidate.dependency_bytes.is_some() && candidate.row_cache.is_some() {
                    return Err(self.err("conflicting graph caches"));
                }
                let Some((mode, cap, _)) = candidate.row_cache else { continue };
                if nodes.last().unwrap().relative.is_some() {
                    if mode != RowCache::Memo || candidate.row_parameter_limit.is_some()
                        || cap < width || !policy.algorithms.is_empty()
                    {
                        return Err(self.err("relative_bias requires explicit whole-call memo without parameters"));
                    }
                    continue;
                }
                if selected || width > cap || nodes.iter().any(|n| n.whole) || nodes.last().unwrap().width != width
                    || nodes.iter().any(|n| n.op == "attention" && mode != RowCache::Memo) {
                    return Err(self.err("row cache requires independent rows and output of the input width"));
                }
                if let Some(limit) = candidate.row_parameter_limit {
                    let sample = sample_layout(&nodes, env, false, &[1], SAMPLE_WORK).map_err(|why| self.err(why))?;
                    if sample.params.is_empty() || sample.params.iter().sum::<u64>() > limit {
                        return Err(self.err("row cache requires parameters within the declared budget"));
                    }
                } else if nodes.iter().skip(1).any(|n| layers.contains_key(&n.op) || !recipes::shareable(&n.op)) {
                    return Err(self.err("row cache parameters require an explicit parameter budget"));
                }
            }
        }
        if let Some(policy) = self.module.schedules.get_mut(name)
            && let Some((mode, cap, _)) = policy.row_cache
        {
            if nodes.last().unwrap().relative.is_some() {
                policy.mask_memo = Some(cap);
                policy.row_cache = None;
                self.module.row_demand.push(format!(
                    "{name}: whole relative_bias memo, compare P2C, rows, C2P and positions, {cap} words per entry"
                ));
            } else {
                if policy.row_parameter_limit.is_some() {
                    let sample = sample_layout(&nodes, env, false, &[1], SAMPLE_WORK).map_err(|why| ParseError { span, message: why.into() })?;
                    let count = sample.params.iter().sum::<u64>();
                    self.module.row_demand.push(format!("{name}: compare and copy {count} parameter elements by bits"));
                    policy.row_parameters = sample.params;
                }
                policy.row_cache = Some((mode, cap, width));
                self.module.row_demand.push(format!(
                    "{name}: {mode:?} row cache, width {width}, capacity {cap} elements"
                ));
                if nodes.iter().any(|n| n.op == "attention") {
                    self.module.row_demand.push(format!("{name}: whole attention memo, all keys and values required"));
                }
            }
        }
        // Dispatch may only choose between graphs with the same result.
        let unary = !selected && !approximated && nodes.iter().skip(1).all(|n| recipes::shareable(&n.op));
        if unary {
            self.recipes.unary_graphs.insert(name.into(), width);
        }
        if let Some(policy) = self.module.schedules.get_mut(name)
            && let Some(bytes) = policy.dependency_bytes
        {
            policy.dependency_graph = true;
            self.module.row_demand.push(format!(
                "{name}: reuse(dependencies,{bytes}) full invalidation on input, parameters, masks or selection"
            ));
        }
        // The automatic paths assume equal results and only built-in operations.
        let plain = !approximated && nodes.iter().all(|n| !n.whole);
        let original = (plain && nodes.iter().all(|n| n.relative.is_none())).then(|| expression(&nodes, layers));
        propagate(&mut nodes, selected).map_err(|reason| self.err(reason))?;
        while self.is_kw("require_selected") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let id = self.expect_ident()?.0;
            self.expect(TokKind::RParen)?;
            if !ids.contains_key(&id) {
                return Err(self.err(format!("unknown graph node '{id}'")));
            }
            // A substitution can move the node or make it unnecessary.
            if let Some(reason) = nodes.iter().find(|n| n.name == id).and_then(|n| n.full.as_ref()) {
                return Err(self.err(format!("require_selected({id}) failed: {reason}")));
            }
        }
        self.expect(TokKind::RBrace)?;
        for node in nodes.iter().rev() {
            let status = node
                .full
                .as_ref()
                .map_or_else(|| "selected".into(), |r| format!("full ({r})"));
            if node.op == "attention" {
                let q = if node.full.is_some() {
                    "full"
                } else {
                    "selected"
                };
                self.module.row_demand.push(format!(
                    "{name}.{} ports: Q={q}, K=full, V=full (softmax over all keys)",
                    node.name
                ));
            }
            self.module
                .row_demand
                .push(format!("{name}.{}: {status} [{}]", node.name, node.op));
        }
        let code = if let Some((heads, dim)) = nodes.last().unwrap().relative {
            // The projections have already been computed by the caller. Only
            // the selected C2P rows are passed; P2C keeps its transposed layout.
            let scale = (1.0 / (3.0 * dim as f64).sqrt()) as f32;
            format!(
                include_str!("relative_bias.inc"),
                name = name,
                stride = heads * width,
                buckets = width,
                scale = scale
            )
        } else if plain && self.cpu_graphs.as_ref().is_some_and(|explicit| !explicit.contains(name))
            && !self.module.schedules.contains_key(name)
        {
            let (code, policy, reports) = auto_graph::choose(name, &mut nodes, layers, selected);
            self.module.row_demand.extend(reports.map(|report| format!("{name}: {report}")));
            if policy.reuse_buffers || policy.reuse_scalars || policy.reuse || !policy.graph_rules.is_empty() {
                self.module.schedules.insert(name.into(), policy);
            }
            code
        } else {
            let policy = self.module.schedules.get(name).cloned().unwrap_or_default();
            if let Some(strategy) = &policy.strategy {
                let report = if let Some(cpu) = policy.egraph_cpu {
                    saturate::egraph(&mut nodes, &policy, &self.recipes, cpu, selected)
                } else if !policy.saturation.is_empty() {
                    let (report, count) = saturate::search(&mut nodes, &policy, &self.recipes);
                    if let Some(index) = policy.search_state {
                        if index != 0 && index >= count {
                            return Err(self.err("strategy search could not reproduce requested state"));
                        }
                        let active = self.module.schedules.get_mut(name).unwrap();
                        active.algorithms.retain(|id| self.recipes.schedules[id].search_state.is_some_and(|i|i<count));
                        format!("{report}, {} combinations plus baseline", active.algorithms.len())
                    } else { report }
                } else {
                    format!("{} calibration alternatives plus baseline", policy.algorithms.len())
                };
                let message = format!("strategy {strategy}: {report}");
                self.module.row_demand.push(format!("{name}: {message}"));
                self.module.schedules.get_mut(name).unwrap().strategy_report = Some((span, message));
            }
            if !policy.graph_rules.is_empty() || policy.reuse || !policy.shared_ops.is_empty() {
                let old = nodes.len();
                for rule in &policy.graph_rules {
                    let hits = self.recipes.patterns[rule]
                        .apply(&mut nodes, old + 8192)
                        .map_err(|why| self.err(format!("rewrite {rule}: {why}")))?;
                    self.module
                        .row_demand
                        .push(format!("{name}: rewrite {rule} matched {hits}"));
                }
                nodes = simplify(nodes, &policy);
                let action = if old >= nodes.len() {
                    "eliminated"
                } else {
                    "added"
                };
                self.module.row_demand.push(format!(
                    "{name}: {action} {} graph operations",
                    old.abs_diff(nodes.len())
                ));
            }
            if !policy.row_parameters.is_empty() {
                let after = sample_layout(&nodes, env, selected, &[1], SAMPLE_WORK)
                    .map_err(|why| self.err(why))?;
                if after.params != policy.row_parameters
                    || u64::from(after.output_width) != width
                    || (nodes.iter().any(|n| n.op == "attention")
                        && !matches!(policy.row_cache, Some((RowCache::Memo, _, _))))
                {
                    return Err(self.err("expansion changed row cache dependencies"));
                }
            }
            if !policy.algorithms.is_empty() {
                let after = sample_layout(&nodes, env, selected, &policy.sample_rows, REAL_WORK)
                    .map_err(|why| self.err(why))?;
                if after.params != policy.sample.params
                    || after.output_width != policy.sample.output_width
                {
                    return Err(self.err("autotune expansion changed graph parameters"));
                }
            }
            // `autotune` ya compara políticas: no hay nada que proponer.
            if policy.algorithms.is_empty() {
                let scheduled = self.module.schedules.contains_key(name);
                let found = savings(name, &nodes, env, selected, &policy, scheduled, span);
                self.module.graph_savings.extend(found);
            }
            let slots = self
                .module
                .schedules
                .get_mut(name)
                .filter(|s| s.reuse_buffers);
            let Lowered { code, fused, .. } = lower(name, &nodes, env, selected, &policy, slots);
            if policy.reuse_scalars {
                self.module
                    .row_demand
                    .push(format!("{name}: {fused} intermediate values kept scalar"));
            }
            if let Some(limit) = policy.scratch_limit {
                let schedule = &self.module.schedules[name];
                let group = schedule.scratch_group.len();
                if schedule.workspaces {
                    let sizes = std::iter::once(group).chain(schedule.extra_scratch_groups.iter().map(|g| g.len())).collect::<Vec<_>>();
                    self.module.row_demand.push(format!("{name}: workspace slots by shape {sizes:?} before fusion"));
                }
                self.module.row_demand.push(format!("{name}: scratch group {group}, retain up to {limit} bytes per thread before fusion"));
            }
            if policy.reuse_buffers {
                let n = self.module.schedules[name].buffer_sources.len();
                self.module
                    .row_demand
                    .push(format!("{name}: {n} buffer reuse candidates before fusion"));
            }
            code
        };
        let first = self.module.functions.len();
        self.expand_functions(&code, span)?;
        if let Some(policy) = self.module.schedules.get(name)
            && let Some(bytes) = policy.dependency_bytes {
            let slices = self.module.find_function(name).unwrap().params.iter()
                .filter(|(_,ty)| matches!(ty,TypeExpr::Slice {..})).count();
            if bytes < 40 + 12 * slices as u64 || policy.row_cache.is_some() {
                return Err(self.err("dependency storage too small or conflicting row cache"));
            }
        }
        if let Some(original) = original {
            // Only row-local f32 operations. Check after lowering, with the
            // actual parameter order and the same bounds as reuse(prefix).
            if !selected && !approximated && (1..=65536).contains(&width)
                && !self.module.schedules.contains_key(name)
                && nodes.iter().skip(1).all(|n| !n.whole && n.relative.is_none()
                    && (layers.contains_key(&n.op) || recipes::shareable(&n.op)
                        || matches!(n.op.as_str(), "layernorm" | "bias"))
                    && n.op != "attention" && n.inputs.iter().enumerate().all(|(port, _)| !n.mixes(port)))
                && let Ok(sample) = sample_layout(&nodes, env, false, &[1], SAMPLE_WORK)
                && u64::from(sample.output_width) == width
                && sample.params.iter().sum::<u64>() <= 65536
            {
                self.module.independent_graphs.insert(name.into(), (width, sample.params));
            }
            self.recipes.dispatch_graphs.insert(name.into(), DispatchGraph {
                original,
                // Resolve layers at declaration time. A later tensor can have
                // the same name as a builtin used by this graph.
                layers: nodes.iter().skip(1).filter_map(|n| {
                    layers.get(&n.op).map(|&layer| (n.op.clone(), layer))
                }).collect(),
                lowered: nodes,
                selected,
                functions: first..self.module.functions.len(),
            });
        }
        if let Some(policy) = self.module.schedules.get_mut(name)
            && !policy.algorithms.is_empty()
        {
            // Capture only declarations created here, never a user function
            // that happens to have the same prefix as the graph.
            policy.sample_functions = first..self.module.functions.len();
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Buffer {
    value: String,
    region: String,
}
// Only map creates candidates: its par_for writes every element before freeze.
// Equal symbolic lengths and release after the last consumer prove that
// one allocation can back both regions without clearing or sharing live data.
#[derive(Default)]
struct Slots {
    inplace_transfers: usize,
    live: HashMap<usize, (String, String)>,
    free: HashMap<(String, String), Vec<usize>>,
    sources: std::collections::BTreeMap<String, String>,
    groups: std::collections::BTreeMap<(String, String), Vec<String>>,
}

// Only literal widths with exactly the same row count have a proven ordering.
// Dynamic attention widths stay in their own exact-match class.
fn literal_width(width: &str) -> Option<u64> {
    width.strip_suffix(":u64<wrap>")?.parse().ok()
}

impl Slots {
    fn take(&mut self, shape: &(String, String)) -> Option<usize> {
        if let Some(id) = self.free.get_mut(shape).and_then(Vec::pop) {
            return Some(id);
        }
        let needed = literal_width(&shape.1)?;
        self.free
            .iter_mut()
            .filter(|((rows, _), ids)| rows == &shape.0 && !ids.is_empty())
            .filter_map(|((_, width), ids)| Some((literal_width(width)?, ids)))
            .filter(|(width, _)| *width >= needed)
            .min_by_key(|(width, _)| *width)
            .and_then(|(_, ids)| ids.pop())
    }
}

enum Scores {
    General,
    Squared,
    Private,
}

struct Emit {
    slots: Option<Slots>,
    code: String,
    world: String,
    next: usize,
    params: Vec<(String, &'static str)>,
}
impl Emit {
    fn param(&mut self, id: &str, ty: &'static str) -> Buffer {
        self.params.push((id.into(), ty));
        Buffer {
            value: id.into(),
            region: format!("R{id}"),
        }
    }
    // The function comes from a library. It is only known to write inside its
    // output, so its buffer is never recycled without clearing it.
    fn operation(&mut self, op: &approx::Operation, node: usize, count: &str, args: &[Buffer], last: bool) -> Buffer {
        let i = self.next;
        let mut args = args.to_vec();
        for j in 0..op.weights.len() {
            args.push(self.param(&format!("op{node}_{j}"), FP));
        }
        let (buf, r, t) = self.alloc(count, &dim(op.width), last);
        let regions: String = args.iter().map(|a| format!("{}, ", a.region)).collect();
        let values: String = args.iter().map(|a| format!("{}, ", a.value)).collect();
        let (out, token) = if op.world {
            let previous = std::mem::replace(&mut self.world, format!("%after{i}"));
            (format!("(%written{i}, %after{i})"), format!(", {previous}"))
        } else {
            (format!("%written{i}"), String::new())
        };
        self.code +=
            &format!("\n{out} = call {}<{regions}{r}>({values}{buf}, {t}{token})\n", op.function);
        if last {
            return Buffer { value: buf, region: r };
        }
        self.code +=
            &format!("(%v{i}, %f{i}) = region.freeze<T{i} -> F{i}>(%buf{i}, %written{i})\n");
        Buffer { value: format!("%v{i}"), region: format!("F{i}") }
    }
    fn alloc(&mut self, count: &str, width: &str, last: bool) -> (String, String, String) {
        if last {
            return ("y".into(), "RY".into(), "sy".into());
        }
        let i = self.next;
        self.next += 1;
        self.code += &format!(
            "\n%len{i} = u64.mul<trap>({count}, {width})
            (%buf{i}, %t{i}) = region.alloc<T{i}>(%len{i}, {FP})\n"
        );
        (format!("%buf{i}"), format!("T{i}"), format!("%t{i}"))
    }
    fn map(&mut self, count: &str, width: &str, last: bool, body: String) -> Buffer {
        let i = self.next;
        let (buf, r, t) = self.alloc(count, width, last);
        if !last && let Some(slots) = &mut self.slots {
            let shape = (count.to_owned(), width.to_owned());
            if let Some(src) = slots.take(&shape) {
                slots.sources.insert(buf.clone(), format!("%buf{src}"));
            } else {
                slots
                    .groups
                    .entry(shape.clone())
                    .or_default()
                    .push(buf.clone());
            }
            slots.live.insert(i, shape);
        }
        self.code +=
            &format!("\n%written{i} = par_for<{r}>(out = ({buf}, {t})) |%e| {{ {body} }}\n");
        if last {
            return Buffer {
                value: buf,
                region: r,
            };
        }
        self.code +=
            &format!("(%v{i}, %f{i}) = region.freeze<T{i} -> F{i}>(%buf{i}, %written{i})\n");
        Buffer {
            value: format!("%v{i}"),
            region: format!("F{i}"),
        }
    }
    fn release(&mut self, b: &Buffer) {
        if let Some(i) = b.region.strip_prefix('F') {
            if let Some(slots) = &mut self.slots
                && let Ok(id) = i.parse::<usize>()
                && let Some(shape) = slots.live.remove(&id)
            {
                slots.free.entry(shape).or_default().push(id);
            }
            self.code += &format!(
                "%world{i} = region.escape(F{i} -> world, %f{i}, {})\n",
                self.world
            );
            self.world = format!("%world{i}");
        }
    }
    fn gather(&mut self, b: &Buffer, k: u64) -> Buffer {
        let x = &b.value;
        self.map(
            "%count",
            &dim(k),
            false,
            format!("{}\n            yield {x}[%at]", gather_index(k)),
        )
    }
}
fn gather_index(k: u64) -> String {
    format!(
        "
            %r = u64.div<wrap>(%e, {k}:u64<wrap>)
            %c = u64.rem<wrap>(%e, {k}:u64<wrap>)
            %source = cast<u64<wrap>>(rows[%r])
            %start = u64.mul<wrap>(%source, {k}:u64<wrap>)
            %at = u64.add<wrap>(%start, %c)"
    )
}

fn dim(k: u64) -> String {
    format!("{k}:u64<wrap>")
}

// A group has one output. All other producers must have their final use
// inside the same loop, including every arm of a fork. Bound the search
// and generated loop size independently of the size of the graph.
fn scalar_end(nodes: &[Node], ends: &[usize], start: usize) -> usize {
    let first = &nodes[start];
    let mut end = start;
    let mut required = start;
    for (i, n) in nodes.iter().enumerate().skip(start).take(64) {
        if n.width != first.width || n.full.is_some() != first.full.is_some() || !n.pointwise() {
            break;
        }
        if required <= i {
            end = i;
        }
        required = required.max(ends[i]);
    }
    end
}

fn scalar_body(
    name: &str,
    nodes: &[Node],
    start: usize,
    end: usize,
    args: &[Buffer],
    direct: bool,
) -> String {
    let mut external = args.iter();
    let mut body = if direct {
        gather_index(nodes[0].width)
    } else {
        String::new()
    };
    let index = if direct { "%at" } else { "%e" };
    for (i, n) in nodes.iter().enumerate().take(end + 1).skip(start) {
        let mut operands = n
            .inputs
            .iter()
            .map(|&j| {
                if j < start {
                    format!("{}[{index}]", external.next().unwrap().value)
                } else {
                    format!("%scalar{j}")
                }
            })
            .collect::<Vec<_>>();
        let op = match n.op.as_str() {
            "gelu" => {
                body += &format!("\n%scalar{i} = call {name}_gelu<>({})", operands[0]);
                continue;
            }
            "bias" => {
                body += &format!("\n%c{i} = u64.rem<wrap>(%e, {})", dim(n.width));
                operands.push(format!("bias{}[%c{i}]", n.parameter.unwrap_or(i)));
                "add"
            }
            "relu" => {
                operands.push(format!("0.0:{FP}"));
                "max"
            }
            "minimum" => "min",
            "maximum" => "max",
            op => op,
        };
        body += &format!("\n%scalar{i} = f32.{op}<ieee754>({})", operands.join(", "));
    }
    body + &format!("\nyield %scalar{end}")
}

struct Lowered {
    code: String,
    fused: usize,
    temporaries: usize,
}

// Compare the actual expansions, including existing unary epilogues and
// compact row copies. Each has a separate last-use analysis, so a deleted
// temporary can never supply storage in the chosen expansion.
fn automatic_temporaries(
    name: &str,
    nodes: &[Node],
    env: &Env,
    selected: bool,
) -> (String, Schedule, String, usize) {
    let expand = |reuse_scalars| {
        let policy = Schedule { reuse_scalars, ..Schedule::default() };
        let mut slots = Schedule { inferred_temporaries: true, ..Schedule::default() };
        let result = lower(name, nodes, env, selected, &policy, Some(&mut slots));
        slots.reuse_scalars = reuse_scalars;
        slots.reuse_buffers = !slots.buffer_sources.is_empty();
        let owners = result.temporaries - slots.buffer_sources.len();
        (result, slots, owners)
    };
    let (mut result, mut policy, mut owners) = expand(false);
    let original = result.temporaries;
    if original > 0 && nodes.windows(2).any(|p| p[0].pointwise() && p[1].pointwise()) {
        let (scalar, slots, needed) = expand(true);
        if scalar.temporaries < original && needed <= owners {
            (result, policy, owners) = (scalar, slots, needed);
        }
    }
    let removed = original - result.temporaries;
    let reused = policy.buffer_sources.len();
    let mut report = format!("auto CPU temporaries: {original} original");
    if removed > 0 {
        report += &format!(", reuse(scalars) removes {removed}");
    }
    if reused > 0 {
        report += &format!(", reuse(buffers) recycles {reused} after last use");
    }
    if removed + reused == 0 {
        report += ", unchanged (no temporary savings)";
    } else {
        report += &format!(", {owners} slots before LLVM fusion");
    }
    (result.code, policy, report, owners)
}

fn lower(
    name: &str,
    nodes: &[Node],
    env: &Env,
    selected: bool,
    policy: &Schedule,
    sources: Option<&mut Schedule>,
) -> Lowered {
    let mut fused = 0;
    let mut e = Emit {
        slots: sources.as_ref().map(|_| Slots::default()),
        code: String::new(),
        world: "sw".into(),
        next: 0,
        params: Vec::new(),
    };
    let x = e.param("x", FP);
    let mut buffers = vec![x];
    let mut compact = vec![None; nodes.len()];
    let mut ends = vec![0; nodes.len()];
    let mut uses = vec![0; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        for &j in &node.inputs {
            ends[j] = i;
            uses[j] += 1;
        }
    }
    let k = nodes[0].width;
    e.code += &format!("%nx = slice.len(x)\n%total = u64.div<wrap>(%nx, {k}:u64<wrap>)\n");
    if selected {
        e.param("rows", U32);
        e.code += "%count = slice.len(rows)\n";
    }
    // Keep a value in the producing loop when the next operation is its only
    // consumer. We cannot fuse a shared value or cross an attention boundary.
    let mut skip_until = 0;
    for (i, node) in nodes.iter().enumerate().skip(1) {
        if i <= skip_until {
            buffers.push(buffers[i - 1].clone());
            continue;
        }
        let mut end = if policy.reuse_scalars {
            scalar_end(nodes, &ends, i)
        } else {
            i
        };
        let scalar = end > i;
        if !scalar
            && !policy.full
            && !node.whole
            && !matches!(node.op.as_str(), "attention" | "softmax" | "layernorm" | SELECT)
        {
            while let Some(next) = nodes.get(end + 1) {
                if uses[end] != 1
                    || next.inputs != [end]
                    || !(unary_math(&next.op)
                        || matches!(next.op.as_str(), "bias" | "relu" | "gelu"))
                {
                    break;
                }
                end += 1;
            }
        }
        skip_until = end;
        let last = end + 1 == nodes.len();
        let count = if node.full.is_some() {
            "%total"
        } else {
            "%count"
        };
        let mut args = vec![];
        let external;
        let inputs = if scalar {
            fused += end - i;
            external = nodes[i..=end]
                .iter()
                .flat_map(|n| n.inputs.iter().copied())
                .filter(|&j| j < i)
                .collect::<Vec<_>>();
            &external
        } else {
            &node.inputs
        };
        // Only a group spanning the graph has no other compact consumers.
        let direct = scalar && selected && i == 1 && last;
        for (port, &j) in inputs.iter().enumerate() {
            let b = &buffers[j];
            let pick =
                node.full.is_none() && !node.mixes(port) && (j == 0 || nodes[j].full.is_some());
            args.push(if pick && !direct {
                compact[j]
                    .get_or_insert_with(|| e.gather(b, nodes[j].width))
                    .clone()
            } else {
                b.clone()
            });
        }
        let w = dim(node.width);
        // Only pointwise maps read all operands at their own output index
        // before storing. Transfer one expiring private slot to this map.
        // Removing the old owner from live prevents a second release below.
        if policy.reuse_inplace
            && !last
            && node.pointwise()
            && let Some(slots) = &mut e.slots
        {
            for (&j, arg) in inputs.iter().zip(&args) {
                if (i..=end).contains(&ends[j])
                    && let Some(id) = arg
                        .region
                        .strip_prefix('F')
                        .and_then(|s| s.parse::<usize>().ok())
                    && slots
                        .live
                        .get(&id)
                        .is_some_and(|(rows, width)| rows == count && width == &w)
                {
                    slots.inplace_transfers += 1;
                    let shape = slots.live.remove(&id).unwrap();
                    slots.free.entry(shape).or_default().push(id);
                    break;
                }
            }
        }
        let a = &args[0].value;
        let param = node.parameter.unwrap_or(i);
        let result = match node.op.as_str() {
            _ if scalar => {
                for (j, stage) in nodes.iter().enumerate().take(end + 1).skip(i) {
                    if stage.op == "bias" {
                        e.param(&format!("bias{}", stage.parameter.unwrap_or(j)), FP);
                    }
                }
                e.map(
                    count,
                    &w,
                    last,
                    scalar_body(name, nodes, i, end, &args, direct),
                )
            }
            _ if node.whole => e.operation(&env.operations[&node.op], i, count, &args, last),
            SELECT => e.map(count, &w, last, format!("{}\nyield {a}[%at]", gather_index(node.width))),
            "layernorm" => e.norm(count, &w, a, last, param),
            "softmax" => {
                let src = &nodes[inputs[0]];
                let squared = cfg!(target_arch = "x86_64")
                    && policy.graph_rows.is_some_and(|r| r.single_row)
                    && src.op == "mul"
                    && matches!(src.inputs.as_slice(), [a, b] if a == b);
                let scores = if squared { Scores::Squared } else { Scores::General };
                e.softmax(name, count, &w, &args[0], last, scores)
            }
            "attention" => e.attention(name, count, &w, &args, last),
            op => {
                let mut body = String::new();
                let mut value = match op {
                    "fma" => {
                        body += &format!(
                            "%sum = f32.fma<ieee754>({a}[%e], {}[%e], {}[%e])\n",
                            args[1].value, args[2].value
                        );
                        "%sum".into()
                    }
                    op if unary_math(op) => format!("{a}[%e]"),
                    "add" | "minimum" | "maximum" | "sub" | "mul" | "div" | "rem" | "pow" => {
                        let instr = match op {
                            "minimum" => "min",
                            "maximum" => "max",
                            _ => op,
                        };
                        body += &format!(
                            "%sum = f32.{instr}<ieee754>({a}[%e], {}[%e])\n",
                            args[1].value
                        );
                        "%sum".into()
                    }
                    "bias" | "relu" | "gelu" => format!("{a}[%e]"),
                    _ => {
                        let layer = &env.layers[op];
                        let k = layer.k;
                        e.param(&format!("w{param}"), FP);
                        body += &format!(
                            "
                            %t = u64.div<wrap>(%e, {w})
                            %o = u64.rem<wrap>(%e, {w})
                            %xb = u64.mul<wrap>(%t, {k}:u64<wrap>)"
                        );
                        body += &dense_reduction(layer.weight, k, layer.n, a, &format!("w{param}"), "ieee754");
                        if layer.bias {
                            e.param(&format!("bias{param}"), FP);
                            body += &format!("\n%b = f32.add<ieee754>(%acc, bias{param}[%o])\n");
                            if layer.relu {
                                body += "%act = f32.max<ieee754>(%b, 0.0:f32<ieee754>)\n";
                                "%act".into()
                            } else {
                                "%b".into()
                            }
                        } else {
                            "%acc".into()
                        }
                    }
                };
                for (j, stage) in nodes.iter().enumerate().take(end + 1).skip(i) {
                    let expression = match stage.op.as_str() {
                        "bias" => {
                            e.param(&format!("bias{}", stage.parameter.unwrap_or(j)), FP);
                            body += &format!("\n%c{j} = u64.rem<wrap>(%e, {w})\n");
                            format!("f32.add<ieee754>({value}, bias{}[%c{j}])", stage.parameter.unwrap_or(j))
                        }
                        op if unary_math(op) => format!("f32.{op}<ieee754>({value})"),
                        "relu" => format!("f32.max<ieee754>({value}, 0.0:{FP})"),
                        "gelu" => format!("call {name}_gelu<>({value})"),
                        _ => continue,
                    };
                    value = format!("%ep{j}");
                    body += &format!("\n{value} = {expression}\n");
                }
                body += &format!("\nyield {value}");
                e.map(count, &w, last, body)
            }
        };
        buffers.push(result);
        for &j in inputs {
            if (i..=end).contains(&ends[j]) {
                ends[j] = 0;
                e.release(&buffers[j]);
                if let Some(b) = compact[j].take() {
                    e.release(&b);
                }
            }
        }
    }
    if let (Some(out), Some(slots)) = (sources, e.slots) {
        out.inplace_transfers = slots.inplace_transfers;
        out.buffer_sources = slots.sources;
        // A single slab can hold all physical slots of one symbolic shape.
        // Prefer the group that eliminates the most allocation calls.
        if out.workspace {
            // Sum literal widths only for a common symbolic row count.
            let mut rows = std::collections::BTreeMap::<_, Vec<_>>::new();
            for ((count, width), names) in &slots.groups {
                if let Some(w) = literal_width(width).filter(|w| *w > 0) {
                    rows.entry(count)
                        .or_default()
                        .extend(names.iter().map(|n| (n.clone(), w)));
                } else if out.workspaces {
                    // Dynamic widths only share with the exact same symbolic shape.
                    // Each slot occupies one whole computed length (count * width).
                    out.extra_scratch_groups.push(names.iter().map(|n| (n.clone(), 1)).collect());
                }
            }
            if out.workspaces {
                out.extra_scratch_groups.extend(rows.into_values().map(|g| g.into_iter().collect()));
                if let Some(group) = out.extra_scratch_groups.pop() {
                    out.scratch_group = group;
                }
            } else if let Some(group) = rows.into_values().max_by_key(Vec::len) {
                out.scratch_group.extend(group);
            }
        }
        if out.scratch_limit.is_some()
            && out.scratch_group.is_empty()
            && let Some(group) = slots.groups.into_values().max_by_key(Vec::len)
        {
            out.scratch_group
                .extend(group.into_iter().map(|name| (name, 1)));
        }
    }
    let mut code = String::new();
    if nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "attention" | "softmax" | "gelu"))
    {
        code += &include_str!("graph_exp.inc").replace("NAME", name);
    }
    if nodes.iter().any(|n| n.op == "gelu") {
        code += &include_str!("graph_gelu.inc").replace("NAME", name);
    }
    let mut params = e.params;
    if let Some(abi) = env.abi {
        // Restore the order of the original signature, with what is no longer
        // read in its place and new parameters at the end.
        let ids: HashMap<_, _> = env.parameters(nodes).into_iter().map(|p| (p.key, p.id)).collect();
        params.truncate(1 + usize::from(selected));
        params.extend(abi.iter().enumerate().map(|(i, (key, _))| {
            (ids.get(key).cloned().unwrap_or_else(|| format!("unused{i}")), FP)
        }));
    }
    let join = |f: &dyn Fn(&str, &str) -> String| params.iter().map(|(id, ty)| f(id, ty)).collect::<String>();
    let code = code
        + &format!(
            "fn {name}<{}RY>({}y: slice<RY, mut, {FP}>, sy: st<RY>, sw: st<world>)
       -> (sy': st<RY>, sw': st<world>) where {} {{\n{}
        return (%written{}, {})\n}}\n",
            join(&|id, _| format!("R{id}, ")),
            join(&|id, ty| format!("{id}: slice<R{id}, shr, {ty}>, ")),
            &join(&|id, _| format!(", disjoint(R{id}, RY)"))[2..],
            e.code,
            e.next,
            e.world
        );
    Lowered { code, fused, temporaries: e.next }
}

impl Emit {
    fn norm(&mut self, count: &str, w: &str, x: &str, last: bool, i: usize) -> Buffer {
        let gamma = self.param(&format!("gamma{i}"), FP).value;
        let bias = self.param(&format!("bias{i}"), FP).value;
        let mean = self.map(
            count,
            &dim(1),
            false,
            format!(
                "
            %base = u64.mul<wrap>(%e, {w})
            %sum = fold<+, {FP}>(0..{w}, init = 0.0:{FP}) |%j| {{
                %at = u64.add<wrap>(%base, %j)
                yield {x}[%at]
            }}
            %d = cast<{FP}>({w})
            %avg = f32.div<ieee754>(%sum, %d)
            yield %avg"
            ),
        );
        let m = &mean.value;
        let inv = self.map(
            count,
            &dim(1),
            false,
            format!(
                "
            %base = u64.mul<wrap>(%e, {w})
            %sum = fold<+, {FP}>(0..{w}, init = 0.0:{FP}) |%j| {{
                %at = u64.add<wrap>(%base, %j)
                %v = f32.sub<ieee754>({x}[%at], {m}[%e])
                %sq = f32.mul<ieee754>(%v, %v)
                yield %sq
            }}
            %d = cast<{FP}>({w})
            %var = f32.div<ieee754>(%sum, %d)
            %ve = f32.add<ieee754>(%var, 0.00001:{FP})
            %sd = f32.sqrt<ieee754>(%ve)
            %inv = f32.div<ieee754>(1.0:{FP}, %sd)
            yield %inv"
            ),
        );
        let result = self.map(
            count,
            w,
            last,
            format!(
                "
            %r = u64.div<wrap>(%e, {w})
            %c = u64.rem<wrap>(%e, {w})
            %v = f32.sub<ieee754>({x}[%e], {m}[%r])
            %z = f32.mul<ieee754>(%v, {}[%r])
            %g = f32.mul<ieee754>(%z, {gamma}[%c])
            %out = f32.add<ieee754>(%g, {bias}[%c])
            yield %out",
                inv.value
            ),
        );
        self.release(&inv);
        self.release(&mean);
        result
    }

    // Consume a private matrix once, with one segment per row.
    // The initializer also runs for empty slices; read the row only in the body.
    fn segment(&mut self, input: &Buffer, body: &str) -> Buffer {
        let i = self.next;
        self.next += 1;
        let src = input
            .region
            .strip_prefix('F')
            .expect("private attention buffer");
        self.code+=&format!("
            %len{i} = slice.len({x})
            (%buf{i}, %t{i}) = region.alloc<T{i}>(%len{i}, {FP})
            (%acc{i}, %read{i}, %written{i}) = theta_seq<F{src}, T{i}>(in = ({x}, %f{src}), out = (%buf{i}, %t{i}), segment = (%total, %row), init = 0:u64<wrap>) |%index, %carry, %element| {{
                {body}
                yield (%result, %carry)
            }}
            (%v{i}, %f{i}) = region.freeze<T{i} -> F{i}>(%buf{i}, %written{i})
            %world{src} = region.escape(F{src} -> world, %read{i}, {world})
        ", x=input.value, world=self.world);
        self.world = format!("%world{src}");
        Buffer {
            value: format!("%v{i}"),
            region: format!("F{i}"),
        }
    }
    fn softmax(
        &mut self,
        name: &str,
        count: &str,
        w: &str,
        input: &Buffer,
        last: bool,
        scores: Scores,
    ) -> Buffer {
        let x = &input.value;
        let private_scores = matches!(scores, Scores::Private);
        // A square can only be nonnegative (including +0) or a quiet NaN.
        // Clearing the sign maps NaNs of either sign above +infinity. The
        // unsigned maximum of these bits is exactly the IEEE maximum.
        let body = if matches!(scores, Scores::Squared) {
            format!("
            %base = u64.mul<wrap>(%e, {w})
            %bits = fold<max, u32<wrap>>(0..{w}, init = 0:u32<wrap>) |%j| {{
                %at = u64.add<wrap>(%base, %j)
                %mag = f32.abs<ieee754>({x}[%at])
                %key = f32.to_bits<wrap>(%mag)
                yield %key
            }}
            %mx = f32.from_bits<ieee754>(%bits)
            yield %mx")
        } else {
            format!("
            %base = u64.mul<wrap>(%e, {w})
            %mx = fold<max, {FP}>(0..{w}, init = -340282346638528859811704183484516925440.0:{FP}) |%j| {{
                %at = u64.add<wrap>(%base, %j)
                yield {x}[%at]
            }}
            yield %mx")
        };
        let max = self.map(count, &dim(1), false, body);
        let exp = if private_scores {
            self.segment(
                input,
                &format!(
                    "%dx = f32.sub<ieee754>(%element, {}[%row])\n%result = call {name}_exp<>(%dx)",
                    max.value
                ),
            )
        } else {
            self.map(
                count,
                w,
                false,
                format!(
                    "
            %r = u64.div<wrap>(%e, {w})
            %dx = f32.sub<ieee754>({x}[%e], {}[%r])
            %ex = call {name}_exp<>(%dx)
            yield %ex",
                    max.value
                ),
            )
        };
        self.release(&max);
        let sum = self.map(
            count,
            &dim(1),
            false,
            format!(
                "
            %base = u64.mul<wrap>(%e, {w})
            %den = fold<+, {FP}>(0..{w}, init = 0.0:{FP}) |%j| {{
                %at = u64.add<wrap>(%base, %j)
                yield {}[%at]
            }}
            yield %den",
                exp.value
            ),
        );
        if private_scores {
            let result = self.segment(
                &exp,
                &format!("%result = f32.div<ieee754>(%element, {}[%row])", sum.value),
            );
            self.release(&sum);
            return result;
        }
        let result = self.map(
            count,
            w,
            last,
            format!(
                "
            %r = u64.div<wrap>(%e, {w})
            %p = f32.div<ieee754>({}[%e], {}[%r])
            yield %p",
                exp.value, sum.value
            ),
        );
        self.release(&exp);
        self.release(&sum);
        result
    }

    fn attention(
        &mut self,
        name: &str,
        count: &str,
        w: &str,
        args: &[Buffer],
        last: bool,
    ) -> Buffer {
        let (q, k, v) = (&args[0].value, &args[1].value, &args[2].value);
        let scores = self.map(
            count,
            "%total",
            false,
            format!(
                "
            %r = u64.div<wrap>(%e, %total)
            %c = u64.rem<wrap>(%e, %total)
            %qb = u64.mul<wrap>(%r, {w})
            %kb = u64.mul<wrap>(%c, {w})
            %dot = fold<+, {FP}>(0..{w}, init = 0.0:{FP}) |%j| {{
                %qi = u64.add<wrap>(%qb, %j)
                %ki = u64.add<wrap>(%kb, %j)
                %p = f32.mul<ieee754>({q}[%qi], {k}[%ki])
                yield %p
            }}
            %d = cast<{FP}>({w})
            %scale = f32.sqrt<ieee754>(%d)
            %scaled = f32.div<ieee754>(%dot, %scale)
            yield %scaled"
            ),
        );
        let prob = self.softmax(name, count, "%total", &scores, false, Scores::Private);
        let out = self.map(
            count,
            w,
            last,
            format!(
                "
            %r = u64.div<wrap>(%e, {w})
            %c = u64.rem<wrap>(%e, {w})
            %base = u64.mul<wrap>(%r, %total)
            %dot = fold<+, {FP}>(0..%total, init = 0.0:{FP}) |%j| {{
                %pi = u64.add<wrap>(%base, %j)
                %vb = u64.mul<wrap>(%j, {w})
                %vi = u64.add<wrap>(%vb, %c)
                %p = f32.mul<ieee754>({}[%pi], {v}[%vi])
                yield %p
            }}
            yield %dot",
                prob.value
            ),
        );
        self.release(&prob);
        out
    }
}

/// Lo que ahorraría el grafo con una política que no pide. No cambia el módulo: `osirc
/// advise` lo enseña y el autor decide. Las políticas de temporales solo se cuentan en
/// un grafo sin `schedule`: con uno, el autor ya ha elegido, y `reuse(auto,…)` no se
/// puede combinar con otras opciones.
fn savings(
    name: &str,
    nodes: &[Node],
    env: &Env,
    selected: bool,
    policy: &Schedule,
    scheduled: bool,
    span: Span,
) -> Option<GraphSavings> {
    // `reuse(prepared)` y `reuse(last,N)` no admiten `reuse(common)` en el mismo schedule.
    let repeated: Vec<_> = if policy.reuse_prepared || policy.cache_limit.is_some() {
        Vec::new()
    } else {
        let common = Schedule { reuse: true, ..Default::default() };
        let kept: std::collections::HashSet<_> =
            simplify(nodes.to_vec(), &common).into_iter().map(|n| n.name).collect();
        nodes.iter().filter(|n| !kept.contains(&n.name)).map(|n| n.name.clone()).collect()
    };
    let (mut buffers, mut scalars, mut recycled) = (0, 0, 0);
    if !scheduled {
        let allocs = |policy: &Schedule| {
            lower(name, nodes, env, selected, policy, None).temporaries
        };
        buffers = allocs(policy);
        scalars = buffers.saturating_sub(allocs(&Schedule { reuse_scalars: true, ..policy.clone() }));
        let mut slots = Schedule { reuse_buffers: true, ..policy.clone() };
        lower(name, nodes, env, selected, &slots.clone(), Some(&mut slots));
        recycled = slots.buffer_sources.len();
    }
    (!repeated.is_empty() || scalars > 0 || recycled > 0).then(|| GraphSavings {
        function: name.into(),
        span,
        repeated,
        buffers,
        scalars,
        recycled,
    })
}

// Only parameter-free pure operations share results. Two applications of
// the same projection or layernorm can receive different weights at the ABI.
fn simplify(nodes: Vec<Node>, policy: &Schedule) -> Vec<Node> {
    let mut ids = Vec::new();
    let mut result: Vec<Node> = Vec::new();
    let mut seen = HashMap::new();
    for mut node in nodes {
        for arg in &mut node.inputs {
            *arg = ids[*arg];
        }
        if (policy.reuse || policy.shared_ops.contains(&node.op)) && recipes::shareable(&node.op) {
            let key = (node.op.clone(), node.inputs.clone(), node.width, node.full.is_some());
            if let Some(&j) = seen.get(&key) {
                ids.push(j);
                continue;
            }
            seen.insert(key, result.len());
        }
        ids.push(result.len());
        result.push(node);
    }
    result
}
