//! Graph operations supplied by a library and substitutions that change the
//! result. They are never mixed with the verified equations: `rewrite` keeps
//! its proof obligation, and an approximate rule can only run when a policy
//! names it. The public parameters keep their position, so the same caller and
//! the same weights serve both versions.
use super::rewrite::VerifiedRule;
use super::*;
use std::collections::BTreeMap;

/// A library function used as a graph node. Each input and the output have a
/// fixed width and the same number of rows. Nothing is assumed about which rows
/// it reads, so it always receives and computes all of them.
#[derive(Clone)]
pub(in crate::parser) struct Operation {
    pub inputs: Vec<u64>,
    pub weights: Vec<(String, u64)>,
    pub width: u64,
    pub function: String,
    /// The function takes the world token to close its temporaries.
    pub world: bool,
}
pub(in crate::parser) type Operations = BTreeMap<String, Operation>;

pub(super) struct Param {
    pub key: String,
    pub id: String,
    pub len: u64,
}

/// What a graph needs to know about the operations that are not built in. With
/// `abi`, the signature keeps the parameters of the original graph in order.
#[derive(Clone, Copy)]
pub(super) struct Env<'a> {
    pub layers: &'a Layers,
    pub operations: &'a Operations,
    pub abi: Option<&'a [(String, u64)]>,
}

impl<'a> Env<'a> {
    /// A graph whose operations are all built in, with its own signature.
    pub fn plain(layers: &'a Layers) -> Self {
        static NONE: Operations = BTreeMap::new();
        Env { layers, operations: &NONE, abi: None }
    }

    pub fn width(&self, op: &str, inputs: &[u64]) -> Result<u64, &'static str> {
        if let Some(custom) = self.operations.get(op) {
            return if custom.inputs == inputs {
                Ok(custom.width)
            } else {
                Err("wrong input width")
            };
        }
        if inputs.iter().any(|w| *w != inputs[0]) {
            return Err("incompatible widths");
        }
        match self.layers.get(op) {
            Some(layer) if layer.k != inputs[0] => Err("wrong input width"),
            Some(layer) => Ok(layer.n),
            None => Ok(inputs[0]),
        }
    }

    /// In the order in which `lower` declares them. The key survives a
    /// substitution, the identifier depends on the position of the node.
    pub fn parameters(&self, nodes: &[Node]) -> Vec<Param> {
        let mut out = Vec::new();
        for (i, n) in nodes.iter().enumerate().skip(1) {
            // Sharing nodes shifts positions, not the names of the parameters.
            let at = n.parameter.unwrap_or(i);
            let mut add = |part: &str, id: String, len| {
                out.push(Param { key: format!("{}.{}.{part}", n.name, n.op), id, len })
            };
            if n.relative.is_some() {
                continue;
            } else if let Some(custom) = self.operations.get(&n.op) {
                for (j, (part, len)) in custom.weights.iter().enumerate() {
                    add(part, format!("op{i}_{j}"), *len);
                }
            } else if let Some(layer) = self.layers.get(&n.op) {
                add("w", format!("w{at}"), layer.k * layer.n);
                if layer.bias {
                    add("bias", format!("bias{at}"), layer.n);
                }
            } else if n.op == "layernorm" {
                add("gamma", format!("gamma{at}"), n.width);
                add("bias", format!("bias{at}"), n.width);
            } else if n.op == "bias" {
                add("bias", format!("bias{at}"), n.width);
            }
        }
        out
    }
}

impl Parser {
    /// `operation NAME(q: 64, k: 64) weights(t: 128) -> 64 = FUNCTION`
    pub(in crate::parser) fn operation_decl(&mut self, layers: &Layers) -> Result<(), ParseError> {
        self.expect_kw("operation")?;
        let name = self.expect_ident()?.0;
        if self.graph_name_taken(&name, layers) {
            return Err(self.err("duplicate or reserved operation name"));
        }
        let ports = self.sized_list()?;
        let weights = if self.is_kw("weights") {
            self.bump();
            self.sized_list()?
        } else {
            vec![]
        };
        self.expect(TokKind::Arrow)?;
        let width = self.dimension()?;
        self.expect(TokKind::Eq)?;
        let function = self.expect_ident()?.0;
        let f = self
            .module
            .find_function(&function)
            .ok_or_else(|| self.err("operation requires a previous function"))?;
        let world = operation_signature(f, ports.len() + weights.len()).map_err(|why| self.err(why))?;
        if !effect_free(&self.module, f, &mut vec![]) {
            return Err(self.err("operation cannot perform I/O or call foreign code"));
        }
        let inputs = ports.into_iter().map(|(_, w)| w).collect();
        self.recipes.operations.insert(name, Operation { inputs, weights, width, function, world });
        Ok(())
    }

    fn sized_list(&mut self) -> Result<Vec<(String, u64)>, ParseError> {
        self.expect(TokKind::LParen)?;
        let mut out: Vec<(String, u64)> = vec![];
        loop {
            let id = self.expect_ident()?.0;
            self.expect(TokKind::Colon)?;
            let len = self.dimension()?;
            if out.len() >= 16 || out.iter().any(|(other, _)| *other == id) {
                return Err(self.err("expected up to 16 distinct names"));
            }
            out.push((id, len));
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RParen)?;
        Ok(out)
    }

    /// `approximate NAME = pattern -> replacement`. No proof is attempted: the
    /// name of the declaration states that the result changes.
    pub(in crate::parser) fn approximate_decl(&mut self, layers: &Layers) -> Result<(), ParseError> {
        self.expect_kw("approximate")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::Eq)?;
        let ids = self.free_variables()?;
        let mut lhs = Stage { arity: ids.len(), calls: vec![] };
        self.graph_call(layers, &ids, &mut lhs, 0)?;
        self.expect(TokKind::Arrow)?;
        let mut rhs = Stage { arity: ids.len(), calls: vec![] };
        // A bare variable removes the matched operations.
        let output = if self.peek_kind(1) == &TokKind::LParen {
            self.graph_call(layers, &ids, &mut rhs, 0)?
        } else {
            let id = self.expect_ident()?.0;
            *ids.get(&id).ok_or_else(|| self.err(format!("unknown graph input '{id}'")))?
        };
        let rule = VerifiedRule::unproven(lhs, rhs, output);
        if self.recipes.approximations.insert(name, rule).is_some() {
            return Err(self.err("duplicate approximate rule"));
        }
        Ok(())
    }

    /// `substitute(RULE [, first(N) | last(N) | at(NODE, ...)])`
    pub(in crate::parser) fn substitution(&mut self) -> Result<Substitution, ParseError> {
        let rule = self.expect_ident()?.0;
        if !self.recipes.approximations.contains_key(&rule) {
            return Err(self.err("substitute expects an approximate rule"));
        }
        let mut scope = Scope::All;
        if self.cur().kind == TokKind::Comma {
            self.bump();
            let key = self.expect_ident()?.0;
            self.expect(TokKind::LParen)?;
            scope = match key.as_str() {
                "first" => Scope::First(self.dimension()?),
                "last" => Scope::Last(self.dimension()?),
                "at" => {
                    let mut names = vec![self.expect_ident()?.0];
                    while self.cur().kind == TokKind::Comma {
                        self.bump();
                        names.push(self.expect_ident()?.0);
                    }
                    Scope::At(names)
                }
                _ => return Err(self.err("expected first, last or at")),
            };
            self.expect(TokKind::RParen)?;
        }
        Ok(Substitution { rule, scope })
    }

    /// Runs before demand propagation and before any verified equation. Returns
    /// the parameters of the public signature when a rule was applied.
    pub(super) fn approximate(
        &mut self,
        name: &str,
        nodes: &mut Vec<Node>,
        layers: &Layers,
        span: Span,
    ) -> Result<Option<Vec<(String, u64)>>, ParseError> {
        let Some(policy) = self.module.schedules.get(name) else { return Ok(None) };
        if policy.substitutions.is_empty() {
            return Ok(None);
        }
        let checked = !policy.quality.is_empty();
        let env = Env { layers, operations: &self.recipes.operations, abi: None };
        let mut abi: Vec<_> = env.parameters(nodes).into_iter().map(|p| (p.key, p.len)).collect();
        let original = abi.len();
        let limit = nodes.len() + 8192;
        let mut applied = vec![];
        for Substitution { rule, scope } in &policy.substitutions {
            let pattern = &self.recipes.approximations[rule];
            let found = pattern.roots(nodes, &env);
            let chosen: Vec<_> = match scope {
                Scope::All => found.clone(),
                Scope::First(n) => found.iter().copied().take(*n as usize).collect(),
                Scope::Last(n) => found[found.len().saturating_sub(*n as usize)..].to_vec(),
                // A declaration that expands a stage owns the nodes inside it.
                Scope::At(names) => {
                    let owner = |i: usize| nodes[i].name.split('#').next().unwrap().to_owned();
                    for id in names {
                        if !found.iter().any(|&i| owner(i) == *id) {
                            return Err(self.err(format!("substitute({rule}): '{id}' does not match the rule")));
                        }
                    }
                    found.iter().copied().filter(|&i| names.contains(&owner(i))).collect()
                }
            };
            let sites = chosen.iter().map(|&i| nodes[i].name.clone()).collect();
            pattern
                .substitute(nodes, &chosen, rule, limit, &env)
                .map_err(|why| self.err(format!("substitute({rule}): {why}")))?;
            applied.push(Approximation {
                function: name.into(),
                span,
                rule: rule.clone(),
                sites,
                candidates: found.len(),
                checked,
            });
        }
        // New parameters go after the existing ones. Those that are no longer
        // read stay in the signature, so that the caller does not change.
        let current = env.parameters(nodes);
        let unused = abi.iter().filter(|(key, _)| current.iter().all(|p| p.key != *key)).count();
        for p in current {
            if abi.iter().all(|(key, _)| *key != p.key) {
                abi.push((p.key, p.len));
            }
        }
        for a in &applied {
            self.module.row_demand.push(format!(
                "{name}: approximate {} replaced {} of {} [{}], the result changes",
                a.rule, a.sites.len(), a.candidates, a.sites.join(",")
            ));
        }
        self.module.row_demand.push(format!(
            "{name}: parameters {original} original ({unused} unused), {} new at the end",
            abi.len() - original
        ));
        self.module.approximations.extend(applied);
        Ok(Some(abi))
    }
}

/// `(shr f32)*, mut f32, st<RY> [, st<world>] -> st<RY> [, st<world>]`.
/// Returns whether the world token is present.
fn operation_signature(f: &FnDecl, inputs: usize) -> Result<bool, &'static str> {
    const WHY: &str = "operation requires fn(f32 inputs and weights, f32 output, st<output>[, st<world>]) returning the same tokens";
    let f32 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
    let slice = |ty: &TypeExpr, m: CapMode| match ty {
        TypeExpr::Slice { region, cap, elem } if *cap == m && **elem == f32 => Some(region.clone()),
        _ => None,
    };
    if f.params.len() < inputs + 2 {
        return Err(WHY);
    }
    let mut regions = f.params[..inputs]
        .iter()
        .map(|(_, ty)| slice(ty, CapMode::Shr))
        .collect::<Option<Vec<_>>>()
        .ok_or(WHY)?;
    let out = slice(&f.params[inputs].1, CapMode::Mut).ok_or(WHY)?;
    let tokens: Vec<_> = f.params[inputs + 1..].iter().map(|(_, ty)| ty).collect();
    let state = TypeExpr::StateToken(out.clone());
    let world = TypeExpr::StateToken("world".into());
    if tokens != [&state] && tokens != [&state, &world] {
        return Err(WHY);
    }
    if !f.returns.iter().map(|(_, ty)| ty).eq(tokens.iter().copied()) {
        return Err(WHY);
    }
    regions.push(out.clone());
    if regions != f.region_params {
        return Err("operation requires one region per slice, in parameter order");
    }
    // Two inputs may be the same matrix. Lengths depend on the number of rows.
    if !f.where_clauses.iter().all(|w| matches!(w, WhereClause::Disjoint(a, b) if a == &out || b == &out)) {
        return Err("operation only accepts disjoint(input, output) requirements");
    }
    Ok(tokens.len() == 2)
}

/// The world token also orders I/O and foreign calls. A graph node must be a
/// function of its inputs, so neither can appear in it or in what it calls.
fn effect_free<'a>(m: &'a Module, f: &'a FnDecl, seen: &mut Vec<&'a str>) -> bool {
    if seen.contains(&f.name.as_str()) {
        return true;
    }
    seen.push(&f.name);
    let mut regions = vec![f.body];
    while let Some(r) = regions.pop() {
        for &id in &m.region(r).nodes {
            let kind = &m.node(id).kind;
            let ok = match kind {
                NodeKind::ForeignCall { .. } | NodeKind::Io { .. } => false,
                NodeKind::Call { callee, .. } => m
                    .find_function(callee)
                    .is_some_and(|callee| effect_free(m, callee, seen)),
                _ => true,
            };
            if !ok {
                return false;
            }
            regions.extend(crate::facts::child_regions(kind));
        }
    }
    true
}
