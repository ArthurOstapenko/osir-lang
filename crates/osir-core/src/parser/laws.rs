//! Checked pointwise equations. Only this module constructs a Law.
//! Proofs run on symbolic expressions, never on a user-supplied sample.
use super::*;

pub(in crate::parser) struct Law {
    lhs: Stage,
    rhs: Stage,
}

impl Parser {
    pub(in crate::parser) fn law_decl(&mut self, name: String) -> Result<(), ParseError> {
        let (lhs, rhs) = self.equation()?;
        self.expect_kw("by")?;
        let proof = self.expect_ident()?.0;
        let law = match proof.as_str() {
            "laws" => self.derive_law(lhs, rhs)?,
            "lattice" | "signs" | "bits" => {
                let check = match proof.as_str() {
                    "lattice" => lattice,
                    "bits" => bits,
                    _ => signs,
                };
                check(&lhs, &rhs).map_err(|why| self.err(format!("law {name}: {why}")))?;
                Law { lhs, rhs }
            }
            _ => return Err(self.err("expected lattice, bits, signs or laws(...)")),
        };
        if self.recipes.laws.insert(name, law).is_some() {
            return Err(self.err("duplicate law"));
        }
        Ok(())
    }

    pub(super) fn derive_law(&mut self, lhs: Stage, rhs: Stage) -> Result<Law, ParseError> {
        if lhs
            .calls
            .iter()
            .chain(&rhs.calls)
            .any(|(op, _)| op == "attention")
        {
            return Err(self.err("law proofs cannot change attention demand"));
        }
        self.expect(TokKind::LParen)?;
        let mut steps = Vec::new();
        loop {
            let name = self.expect_ident()?.0;
            self.recipes
                .laws
                .get(&name)
                .ok_or_else(|| self.err(format!("unknown law {name}")))?;
            steps.push(name);
            if steps.len() > 32 {
                return Err(self.err("at most 32 proof steps"));
            }
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RParen)?;
        let steps: Vec<_> = steps.iter().map(|name| &self.recipes.laws[name]).collect();
        derive(&lhs, &rhs, &steps).map_err(|why| self.err(why))?;
        Ok(Law { lhs, rhs })
    }
}

// For every threshold t in the IEEE non-NaN order (-0 < +0), the predicate
// v >= t maps minimum to AND and maximum to OR. ReLU is max(v,+0).
// Equality for every Boolean assignment therefore implies exact equality.
// NaNs propagate separately: every input must occur on both sides.
fn lattice(lhs: &Stage, rhs: &Stage) -> Result<(), &'static str> {
    let n = lhs.arity;
    if n > 12 {
        return Err("lattice supports up to 12 inputs");
    }
    let mut used = vec![false; n];
    for &arg in rhs.calls.iter().flat_map(|(_, args)| args) {
        if arg < n {
            used[arg] = true;
        }
    }
    if used.contains(&false) {
        return Err("law drops a possible NaN source");
    }
    // Check 64 threshold assignments in parallel, including a bit for +0.
    let eval = |s: &Stage, base: usize| {
        let bit = |i: usize| -> u64 {
            if i >= 6 {
                return if base & (1 << i) != 0 { u64::MAX } else { 0 };
            }
            [
                0xaaaaaaaaaaaaaaaa,
                0xcccccccccccccccc,
                0xf0f0f0f0f0f0f0f0,
                0xff00ff00ff00ff00,
                0xffff0000ffff0000,
                0xffffffff00000000,
            ][i]
        };
        let mut values: Vec<_> = (0..n).map(bit).collect();
        for (op, a) in &s.calls {
            values.push(match op.as_str() {
                "minimum" => values[a[0]] & values[a[1]],
                "maximum" => values[a[0]] | values[a[1]],
                "relu" => values[a[0]] | bit(n),
                _ => return Err("lattice accepts only minimum, maximum and relu"),
            });
        }
        Ok(*values.last().unwrap())
    };
    for base in (0..(1usize << (n + 1))).step_by(64) {
        if eval(lhs, base)? != eval(rhs, base)? {
            return Err("threshold truth tables differ");
        }
    }
    Ok(())
}

// abs/neg leave the low 31 bits untouched. Track both possible outputs
// of the sign bit, without interpreting a float (even a signaling NaN).
fn bits(lhs: &Stage, rhs: &Stage) -> Result<(), &'static str> {
    let image = |stage: &Stage| {
        let mut values: Vec<_> = (0..stage.arity).map(|id| (id, false, true)).collect();
        for (op, args) in &stage.calls {
            let (id, pos, neg) = values[args[0]];
            values.push(match op.as_str() {
                "abs" => (id, false, false),
                "neg" => (id, !pos, !neg),
                _ => return Err("bits accepts only abs and neg"),
            });
        }
        Ok(*values.last().unwrap())
    };
    if image(lhs)? != image(rhs)? {
        return Err("sign-bit functions differ");
    }
    Ok(())
}

// Preserve the ordered tree except where a sign proof removes an identity.
fn signs(lhs: &Stage, rhs: &Stage) -> Result<(), &'static str> {
    let mut proof = Proof {
        inputs: lhs.arity,
        ..Proof::default()
    };
    let mut eval = |s: &Stage| {
        let mut values: Vec<_> = (0..s.arity).map(|i| (i, false, true)).collect();
        for (op, args) in &s.calls {
            let positive = |i: usize| values[args[i]].1;
            if op == "relu" && positive(0) && !values[args[0]].2 {
                values.push(values[args[0]]);
                continue;
            }
            if op == "add" {
                let [a, b] = [values[args[0]], values[args[1]]];
                if let Some(value) = [(a, b), (b, a)].into_iter().find_map(|(value, other)| {
                    let (id, nonnegative, signaling) = value;
                    (nonnegative && !signaling && proof.neutral_addend(other.0, id))
                        .then_some(value)
                }) {
                    values.push(value);
                    continue;
                }
            }
            // abs and neg operate on the sign bit alone. Unlike arithmetic
            // they may preserve a signaling NaN from the graph input.
            let signaling = matches!(op.as_str(), "abs" | "neg") && values[args[0]].2;
            let nonnegative = match op.as_str() {
                "relu" => true,
                "add" | "minimum" => positive(0) && positive(1),
                "maximum" => positive(0) || positive(1),
                "abs" => true,
                // Equal symbolic operands, not equal variable names: x*x
                // rounds to +0 on underflow and x-x is +0 or quiet NaN.
                "mul" | "div" => {
                    values[args[0]].0 == values[args[1]].0 || (positive(0) && positive(1))
                }
                "sub" => values[args[0]].0 == values[args[1]].0,
                "exp" => true,
                "sqrt" | "floor" | "ceil" => positive(0),
                "gelu" | "neg" | "rem" | "pow" | "log" | "fma" => false,
                _ => return Err("signs requires pointwise expressions"),
            };
            let id = proof.intern(op, args.iter().map(|&i| values[i].0).collect())?;
            values.push((id, nonnegative, signaling));
        }
        Ok(values.last().unwrap().0)
    };
    if eval(lhs)? != eval(rhs)? {
        return Err("sign facts do not prove this equation");
    }
    Ok(())
}

impl Law {
    pub(super) fn as_rule(&self) -> VerifiedRule {
        VerifiedRule {
            lhs: self.lhs.clone(),
            rhs: self.rhs.clone(),
            embed: false,
            edits: vec![],
            output: 0,
        }
    }
}

// A proof step rewrites the first matching term in topological order.
// Intern ordered terms to handle shared stages without expanding them into trees.
#[derive(Default)]
struct Proof {
    inputs: usize,
    terms: Vec<(String, Vec<usize>)>,
    ids: HashMap<(String, Vec<usize>), usize>,
}

impl Proof {
    // min(max(x,+0),max(-x,+0)) is +0 for every number, including
    // infinities and both zeros. For NaN it is NaN, so the retained term
    // must propagate that same symbolic input. Do not infer this for pow.
    fn neutral_addend(&self, addend: usize, retained: usize) -> bool {
        let term = |id: usize| self.terms.get(id.checked_sub(self.inputs)?);
        let unary = |id, name: &str| {
            let (op, args) = term(id)?;
            (op == name).then_some(args[0])
        };
        let Some((op, args)) = term(addend) else {
            return false;
        };
        if op != "minimum" {
            return false;
        }
        let (Some(a), Some(b)) = (unary(args[0], "relu"), unary(args[1], "relu")) else {
            return false;
        };
        let x = if unary(b, "neg") == Some(a) {
            a
        } else if unary(a, "neg") == Some(b) {
            b
        } else {
            return false;
        };
        retained == x
            || term(retained).is_some_and(|(op, inputs)| {
                matches!(op.as_str(), "mul" | "div" | "add" | "sub" | "relu") && inputs.contains(&x)
            })
    }

    fn intern(&mut self, op: &str, args: Vec<usize>) -> Result<usize, &'static str> {
        let term = (op.to_owned(), args);
        if let Some(&id) = self.ids.get(&term) {
            return Ok(id);
        }
        if self.terms.len() >= 8192 {
            return Err("law proof exceeds 8192 symbolic operations");
        }
        let id = self.inputs + self.terms.len();
        self.terms.push(term.clone());
        self.ids.insert(term, id);
        Ok(id)
    }

    fn instantiate(
        &mut self,
        stage: &Stage,
        mut values: Vec<usize>,
    ) -> Result<usize, &'static str> {
        for (op, args) in &stage.calls {
            let inputs = args.iter().map(|&i| values[i]).collect();
            values.push(self.intern(op, inputs)?);
        }
        Ok(*values.last().unwrap())
    }

    fn bindings(&self, pattern: &Stage, root: usize) -> Option<Vec<usize>> {
        let mut slots = vec![usize::MAX; pattern.arity + pattern.calls.len()];
        *slots.last_mut()? = root;
        for (i, (op, args)) in pattern.calls.iter().enumerate().rev() {
            let id = slots[pattern.arity + i].checked_sub(self.inputs)?;
            let (actual, inputs) = self.terms.get(id)?;
            if actual != op {
                return None;
            }
            for (&slot, &term) in args.iter().zip(inputs) {
                if slots[slot] != usize::MAX && slots[slot] != term {
                    return None;
                }
                slots[slot] = term;
            }
        }
        slots.truncate(pattern.arity);
        Some(slots)
    }

    fn step(&mut self, root: usize, law: &Law) -> Result<usize, &'static str> {
        let mut live = vec![false; root + 1];
        live[root] = true;
        for id in (self.inputs..=root).rev() {
            if live[id] {
                for &arg in &self.terms[id - self.inputs].1 {
                    live[arg] = true;
                }
            }
        }
        let mut mapped: Vec<_> = (0..=root).collect();
        let mut applied = false;
        for id in self.inputs..=root {
            if !live[id] {
                continue;
            }
            let (op, args) = &self.terms[id - self.inputs];
            if !applied {
                if op == &law.lhs.calls.last().unwrap().0
                    && let Some(bindings) = self.bindings(&law.lhs, id)
                {
                    mapped[id] = self.instantiate(&law.rhs, bindings)?;
                    applied = true;
                }
            } else if args.iter().any(|&a| mapped[a] != a) {
                let op = op.clone();
                let args = args.iter().map(|&a| mapped[a]).collect();
                mapped[id] = self.intern(&op, args)?;
            }
        }
        applied
            .then_some(mapped[root])
            .ok_or("law proof step does not match")
    }
}

fn derive(lhs: &Stage, rhs: &Stage, steps: &[&Law]) -> Result<(), &'static str> {
    let mut proof = Proof {
        inputs: lhs.arity,
        ..Proof::default()
    };
    let mut root = proof.instantiate(lhs, (0..lhs.arity).collect())?;
    for law in steps {
        root = proof.step(root, law)?;
    }
    if root != proof.instantiate(rhs, (0..lhs.arity).collect())? {
        return Err("law proof does not reach the right-hand side");
    }
    Ok(())
}
