//! Proof by congruence over ordered, pure graph expressions. A successful
//! proof permits only verified graph changes, never executable recipe code.
use super::*;

#[path = "laws.rs"]
mod laws;
pub(in crate::parser) use laws::Law;

pub(in crate::parser) struct VerifiedRule {
    lhs: Stage,
    rhs: Stage,
    embed: bool,
    output: usize,
    // Slots in the pattern, not indices into the user's graph.
    edits: Vec<(usize, Vec<usize>)>,
}

impl Parser {
    /// Free variables of the call that starts here, without consuming it.
    pub(super) fn free_variables(&self) -> Result<HashMap<String, usize>, ParseError> {
        // Infer the free variables of the first call before assigning stage
        // slots. graph_call checks the actual syntax, arities and nesting.
        let mut ids = HashMap::new();
        let mut depth = 0;
        for i in 0.. {
            match self.peek_kind(i) {
                TokKind::LParen => depth += 1,
                TokKind::RParen if depth > 0 => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                TokKind::Ident(id) if self.peek_kind(i + 1) != &TokKind::LParen => {
                    let slot = ids.len();
                    ids.entry(id.clone()).or_insert(slot);
                }
                TokKind::Ident(_) | TokKind::Comma => {}
                _ => return Err(self.err("expected a graph call on the left of ->")),
            }
        }
        Ok(ids)
    }

    fn equation(&mut self) -> Result<(Stage, Stage), ParseError> {
        let ids = self.free_variables()?;
        let side = |parser: &mut Parser| {
            let mut stage = Stage {
                arity: ids.len(),
                calls: vec![],
            };
            parser.graph_call(&Layers::new(), &ids, &mut stage, 0)?;
            if stage.calls.iter().any(|(op, _)| !recipes::shareable(op)) {
                return Err(parser.err("rewrite requires pure operations without parameters"));
            }
            Ok(stage)
        };
        let lhs = side(self)?;
        self.expect(TokKind::Arrow)?;
        let rhs = side(self)?;
        Ok((lhs, rhs))
    }

    pub(in crate::parser) fn verified_rule(&mut self) -> Result<VerifiedRule, ParseError> {
        if self.is_kw("apply")
            && self.peek_kind(3) == &TokKind::RParen
            && self.peek_kind(4) != &TokKind::Arrow
        {
            self.bump();
            self.expect(TokKind::LParen)?;
            let name = self.expect_ident()?.0;
            self.expect(TokKind::RParen)?;
            let law = self
                .recipes
                .laws
                .get(&name)
                .ok_or_else(|| self.err("unknown law"))?;
            return Ok(law.as_rule());
        }
        let (lhs, rhs) = self.equation()?;
        if self.is_kw("by") {
            self.bump();
            self.expect_kw("laws")?;
            return Ok(self.derive_law(lhs, rhs)?.as_rule());
        }
        VerifiedRule::prove(lhs, rhs).map_err(|why| self.err(why))
    }
}

// Intern exact terms, not samples or fingerprints. Free slots have distinct
// identities. ReLU is idempotent, including on signed zero and NaN. No
// reassociation, operand swapping or real-number arithmetic is assumed.
#[derive(Default)]
pub(super) struct Terms {
    table: HashMap<(String, Vec<usize>), usize>,
    relus: std::collections::HashSet<usize>,
}

impl Terms {
    pub(super) fn classes(&mut self, stage: &Stage) -> Vec<usize> {
        let mut values: Vec<_> = (0..stage.arity).collect();
        for (op, args) in &stage.calls {
            let inputs: Vec<_> = args.iter().map(|&i| values[i]).collect();
            let next = stage.arity + self.table.len();
            let id = if op == "relu" && self.relus.contains(&inputs[0]) {
                inputs[0]
            } else {
                *self.table.entry((op.clone(), inputs)).or_insert(next)
            };
            if op == "relu" {
                self.relus.insert(id);
            }
            values.push(id);
        }
        values
    }
}

impl VerifiedRule {
    pub(super) fn expanding_root(&self)->Option<&str>{
        (self.rhs.calls.len()>self.lhs.calls.len()).then(||self.lhs.calls.last().unwrap().0.as_str())
    }
    // The static pass only reduces terms. The measured candidate can
    // also use bounded saturation with verified expanding steps.
    pub(super) fn reducing_root(&self) -> Option<&str> {
        (self.rhs.calls.len() < self.lhs.calls.len()).then(|| self.lhs.calls.last().unwrap().0.as_str())
    }

    pub(super) fn equation(&self, name: &str) -> crate::egraph::Equation {
        crate::egraph::Equation {
            name: name.into(),
            arity: self.lhs.arity,
            lhs: self.lhs.calls.clone(),
            rhs: self.rhs.calls.clone(),
        }
    }

    fn prove(lhs: Stage, rhs: Stage) -> Result<Self, &'static str> {
        let mut terms = Terms::default();
        let before = terms.classes(&lhs);
        let after = terms.classes(&rhs);
        if before.last() != after.last() {
            return Err("cannot prove rewrite equivalence under ordered floating-point semantics");
        }
        if rhs.calls.len() >= lhs.calls.len() {
            return Err("rewrite must strictly reduce the operation count");
        }
        // Embed the replacement into the source DAG. Prefer an existing
        // equivalent producer, even when it also feeds another branch.
        let mut slots: Vec<_> = (0..lhs.arity).collect();
        let mut taken = vec![false; before.len()];
        let root = before.len() - 1;
        let mut edits = vec![];
        for (op, args) in &rhs.calls {
            let inputs: Vec<_> = args.iter().map(|&j| slots[j]).collect();
            let dst = (lhs.arity..=root)
                .find(|&j| {
                    !taken[j] && before[j] == after[slots.len()] && inputs.iter().all(|&k| k < j)
                })
                .ok_or("replacement must embed into the original graph")?;
            let (old_op, old_args) = &lhs.calls[dst - lhs.arity];
            if old_op != op {
                return Err("incompatible replacement operation");
            }
            if *old_args != inputs {
                edits.push((dst, inputs));
            }
            taken[dst] = true;
            slots.push(dst);
        }
        Ok(Self {
            lhs,
            edits,
            rhs,
            embed: true,
            output: *slots.last().unwrap(),
        })
    }

    fn match_at(&self, nodes: &[Node], root: usize) -> Option<Vec<usize>> {
        let n = self.lhs.arity;
        let mut slots = vec![usize::MAX; n + self.lhs.calls.len()];
        *slots.last_mut()? = root;
        for (i, (op, args)) in self.lhs.calls.iter().enumerate().rev() {
            let node = nodes.get(slots[n + i])?;
            if node.op != *op || node.full.is_some() != nodes[root].full.is_some() {
                return None;
            }
            for (&slot, &actual) in args.iter().zip(&node.inputs) {
                if slots[slot] != usize::MAX && slots[slot] != actual {
                    return None;
                }
                slots[slot] = actual;
            }
        }
        // Law replacements build fresh nodes, so aliases are safe.
        if !self.embed {
            return Some(slots);
        }
        // Separate branches may have been declared in a different order.
        // Never introduce a back edge or edit a shared slot twice.
        let mut unique = std::collections::HashSet::new();
        if !slots[n..].iter().all(|&i| unique.insert(i))
            || self
                .edits
                .iter()
                .any(|(dst, args)| args.iter().any(|&a| slots[a] >= slots[*dst]))
        {
            return None;
        }
        Some(slots)
    }

    /// A declared approximation. It shares the matcher with the equations, but
    /// only `substitute` applies it: no verified pass can reach it.
    pub(super) fn unproven(lhs: Stage, rhs: Stage, output: usize) -> Self {
        Self {
            lhs,
            rhs,
            embed: false,
            output,
            edits: vec![],
        }
    }

    /// Matches whose replacement has valid widths, in topological order.
    pub(super) fn roots(&self, nodes: &[Node], env: &Env) -> Vec<usize> {
        let rhs = &self.rhs;
        let last = &self.lhs.calls.last().unwrap().0;
        (1..nodes.len())
            .filter(|&root| {
                let Some(slots) = (nodes[root].op == *last)
                    .then(|| self.match_at(nodes, root))
                    .flatten()
                else {
                    return false;
                };
                let mut widths: Vec<_> = slots[..self.lhs.arity]
                    .iter()
                    .map(|&i| nodes[i].width)
                    .collect();
                for (op, args) in &rhs.calls {
                    let inputs: Vec<_> = args.iter().map(|&i| widths[i]).collect();
                    match env.width(op, &inputs) {
                        Ok(w) => widths.push(w),
                        Err(_) => return false,
                    }
                }
                widths[self.output] == nodes[root].width
            })
            .collect()
    }

    pub(super) fn substitute(
        &self,
        nodes: &mut Vec<Node>,
        roots: &[usize],
        rule: &str,
        limit: usize,
        env: &Env,
    ) -> Result<usize, &'static str> {
        let rhs = &self.rhs;
        self.replace(nodes, rhs, limit, rule, |i| roots.contains(&i), |op, inputs| {
            Ok((env.width(op, inputs)?, env.operations.contains_key(op)))
        })
    }

    // Match only the original graph. Other users keep their intermediates;
    // pruning after the pass removes precisely the unreachable producers.
    fn replace(
        &self,
        nodes: &mut Vec<Node>,
        rhs: &Stage,
        limit: usize,
        tag: &str,
        accept: impl Fn(usize) -> bool,
        shape: impl Fn(&str, &[u64]) -> Result<(u64, bool), &'static str>,
    ) -> Result<usize, &'static str> {
        let n = self.lhs.arity;
        let mut hits = 0;
        let mut result: Vec<Node> = Vec::with_capacity(nodes.len());
        let mut mapped: Vec<usize> = Vec::with_capacity(nodes.len());
        for (root, node) in nodes.iter().enumerate() {
            if node.op == self.lhs.calls.last().unwrap().0
                && accept(root)
                && let Some(slots) = self.match_at(nodes, root)
            {
                if result.len() + rhs.calls.len() > limit + nodes.len() {
                    return Err("law expansion exceeds graph budget");
                }
                let mut values: Vec<_> = slots[..n].iter().map(|&i| mapped[i]).collect();
                // Keep exact subexpressions from the match. Do not search outside
                // the pattern or merge independent parameters. The old root is
                // excluded so deliberate expansion remains possible.
                let mut available = HashMap::new();
                for &slot in &slots[n..slots.len() - 1] {
                    let id = mapped[slot];
                    let producer = &result[id];
                    available.insert((producer.op.clone(), producer.inputs.clone()), id);
                }
                for (j, (op, args)) in rhs.calls.iter().enumerate() {
                    let inputs: Vec<_> = args.iter().map(|&i| values[i]).collect();
                    if let Some(&id) = available.get(&(op.clone(), inputs.clone())) {
                        values.push(id);
                        continue;
                    }
                    let widths: Vec<_> = inputs.iter().map(|&i| result[i].width).collect();
                    let (width, whole) = shape(op, &widths)?;
                    values.push(result.len());
                    result.push(Node {
                        parameter: None,
                        name: if j + 1 == rhs.calls.len() {
                            node.name.clone()
                        } else {
                            format!("{}#{tag}{j}", node.name)
                        },
                        op: op.clone(),
                        inputs,
                        width,
                        full: node.full.clone(),
                        relative: None,
                        whole,
                    });
                }
                // Without calls the result is one of the pattern's inputs.
                mapped.push(if rhs.calls.is_empty() {
                    values[self.output]
                } else {
                    *values.last().unwrap()
                });
                hits += 1;
            } else {
                mapped.push(result.len());
                result.push(Node {
                    parameter: node.parameter,
                    name: node.name.clone(),
                    op: node.op.clone(),
                    width: node.width,
                    inputs: node.inputs.iter().map(|&i| mapped[i]).collect(),
                    full: node.full.clone(),
                    relative: node.relative,
                    whole: node.whole,
                });
            }
        }
        if hits > 0 {
            prune(&mut result, *mapped.last().unwrap());
            if result.len() > limit {
                return Err("law expansion exceeds graph budget");
            }
            *nodes = result;
        }
        Ok(hits)
    }
    pub(super) fn apply(&self, nodes: &mut Vec<Node>, limit: usize) -> Result<usize, &'static str> {
        if !self.embed {
            // Equations only contain pointwise-width pure operations.
            return self.replace(nodes, &self.rhs, limit, "law", |_| true, |_, w| Ok((w[0], false)));
        }
        let mut hits = 0;
        let op = &self.lhs.calls.last().unwrap().0;
        let mut forwarded: Vec<_> = (0..nodes.len()).collect();
        for root in 1..nodes.len() {
            for arg in &mut nodes[root].inputs {
                *arg = forwarded[*arg];
            }
            if nodes[root].op != *op {
                continue;
            }
            if let Some(slots) = self.match_at(nodes, root) {
                for (dst, args) in &self.edits {
                    nodes[slots[*dst]].inputs = args.iter().map(|&a| slots[a]).collect();
                }
                forwarded[root] = slots[self.output];
                hits += 1;
            }
        }
        if hits > 0 {
            prune(nodes, forwarded[nodes.len() - 1]);
        }
        Ok(hits)
    }
}

// A matched intermediate can still be needed by another branch.
fn prune(nodes: &mut Vec<Node>, output: usize) {
    let mut live = vec![false; nodes.len()];
    live[output] = true;
    for i in (0..nodes.len()).rev() {
        if live[i] {
            for &j in &nodes[i].inputs {
                live[j] = true;
            }
        }
    }
    let mut ids = Vec::new();
    let mut next = 0;
    nodes.retain_mut(|node| {
        let keep = live[ids.len()];
        ids.push(next);
        if keep {
            for i in &mut node.inputs {
                *i = ids[*i];
            }
            next += 1;
        }
        keep
    });
}
