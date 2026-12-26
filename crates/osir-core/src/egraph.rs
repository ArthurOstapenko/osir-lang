//! Bounded equality saturation for pure, ordered expressions. IDs remain
//! stable even after a merge. Every merge carries a replayable justification.
use std::collections::HashMap;

mod affine;
pub use affine::{WrapChoice, WrapOp, optimize_wrap};

pub(crate) const MAX_NODES: usize = 4096;
const MAX_ROUNDS: usize = 32;
const MAX_WORK: usize = 262144;
const MAX_PATTERN: usize = 64;

/// Explicit target assumptions, independent of the host running the parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Processor {
    Scalar,
    AppleM4,
    Avx2,
}

impl Processor {
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::AppleM4 => "apple_m4",
            Self::Avx2 => "avx2",
        }
    }

    // Relative work per row before fusion. Include a setup cost for each pass,
    // a vector tail, and separate weights for arithmetic and special functions.
    fn cost(self, term: &Term) -> u64 {
        let op = term.op.as_str();
        if op.starts_with('#') {
            return 0;
        }
        if let Some((kind, _)) = op.split_once(':') {
            return match (kind, self) {
                ("mul", Self::Avx2) => 3,
                ("mul", _) => 4,
                _ => 1,
            };
        }
        let (lanes, setup, div) = match self {
            Self::Scalar => (1, 1, 12),
            Self::AppleM4 => (4, 8, 8),
            Self::Avx2 => (8, 12, 14),
        };
        let weight = match op {
            "neg" | "abs" => 1,
            "relu" | "minimum" | "maximum" => 3,
            "div" | "sqrt" => div,
            "exp" | "log" | "rem" | "pow" | "gelu" => 32,
            _ => 2,
        };
        setup + term.width.div_ceil(lanes) * (weight + term.args.len() as u64 + 1)
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(crate) struct Term {
    pub op: String,
    pub args: Vec<usize>,
    pub width: u64,
    pub full: bool,
}

type Calls = Vec<(String, Vec<usize>)>;

// Only built after checking a law in the recipe parser or an affine identity
// modulo the integer width. Neither the parser nor the CLI accepts raw unions.
pub(crate) struct Equation {
    pub name: String,
    pub arity: usize,
    pub lhs: Calls,
    pub rhs: Calls,
}

struct Classes {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl Classes {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn extend(&mut self, id: usize) {
        self.parent.push(id);
        self.size.push(1);
    }

    fn find(&self, mut i: usize) -> usize {
        while self.parent[i] != i {
            i = self.parent[i];
        }
        i
    }

    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        // Union by size bounds find() by log2(MAX_NODES), including replay.
        let (large, small) = if self.size[a] >= self.size[b] { (a, b) } else { (b, a) };
        self.parent[small] = large;
        self.size[large] += self.size[small];
        true
    }

    fn key(&self, term: &Term) -> Term {
        let mut key = term.clone();
        for arg in &mut key.args {
            *arg = self.find(*arg);
        }
        key
    }
}

#[derive(Debug)]
enum Step {
    Congruence(usize, usize),
    Rule {
        index: usize,
        reverse: bool,
        lhs: Vec<usize>,
        rhs: Vec<usize>,
    },
}

impl Equation {
    fn sides(&self, reverse: bool) -> (&Calls, &Calls) {
        if reverse {
            (&self.rhs, &self.lhs)
        } else {
            (&self.lhs, &self.rhs)
        }
    }
}

struct Graph<'a> {
    rules: &'a [Equation],
    terms: Vec<Term>,
    classes: Classes,
    proof: Vec<Step>,
    remaining: usize,
}

type Result<T> = std::result::Result<T, &'static str>;

impl Graph<'_> {
    fn charge(&mut self, work: usize) -> Result<()> {
        self.remaining = self.remaining.checked_sub(work).ok_or("work budget")?;
        Ok(())
    }

    // Rebuild hash-consing after unions until parent applications agree.
    fn rebuild(&mut self) -> Result<HashMap<Term, usize>> {
        loop {
            self.charge(self.terms.len())?;
            let mut memo = HashMap::new();
            let mut changed = false;
            for (id, term) in self.terms.iter().enumerate() {
                let other = *memo.entry(self.classes.key(term)).or_insert(id);
                if self.classes.join(id, other) {
                    self.proof.push(Step::Congruence(id, other));
                    changed = true;
                }
            }
            if !changed {
                return Ok(memo);
            }
        }
    }

    // Reverse topological matching. A repeated variable denotes a class,
    // not necessarily the same original producer. Each slot retains its witness.
    fn matches(&mut self, pattern: &Calls, arity: usize, members: &[Vec<usize>]) -> Result<Vec<Vec<usize>>> {
        let size = arity + pattern.len();
        self.charge(self.terms.len())?;
        let mut stack = Vec::new();
        let mut hits = Vec::new();
        for root in 0..members.len() {
            if members[root].is_empty() {
                continue;
            }
            let mut slots = vec![usize::MAX; size];
            slots[size - 1] = root;
            stack.push((pattern.len(), slots));
            while let Some((left, slots)) = stack.pop() {
                if left == 0 {
                    if !slots.contains(&usize::MAX) {
                        hits.push(slots);
                    }
                    continue;
                }
                let slot = arity + left - 1;
                if slots[slot] == usize::MAX {
                    continue;
                }
                let (op, args) = &pattern[left - 1];
                for &id in &members[slots[slot]] {
                    self.charge(1)?;
                    let node = &self.terms[id];
                    if node.op != *op
                        || node.args.len() != args.len()
                        || node.width != self.terms[root].width
                        || node.full != self.terms[root].full
                    {
                        continue;
                    }
                    self.charge(size)?;
                    let mut next = slots.clone();
                    next[slot] = id;
                    let ok = args.iter().zip(&self.terms[id].args).all(|(&var, &arg)| {
                        let class = self.classes.find(arg);
                        if next[var] == usize::MAX {
                            next[var] = class;
                        }
                        next[var] == class
                    });
                    if ok {
                        stack.push((left - 1, next));
                    }
                }
            }
        }
        Ok(hits)
    }

    fn saturate(&mut self) -> Result<usize> {
        for round in 1..=MAX_ROUNDS {
            let mut memo = self.rebuild()?;
            let mut members = vec![vec![]; self.terms.len()];
            for id in 0..self.terms.len() {
                members[self.classes.find(id)].push(id);
            }
            // Match on a snapshot. Instantiations never invalidate the snapshot.
            let mut pending = Vec::new();
            for (index, rule) in self.rules.iter().enumerate() {
                for reverse in [false, true] {
                    // Growing inverses seed the search once. Repeating e.g.
                    // abs(x) -> abs(neg(x)) manufactures unbounded fresh x.
                    if reverse && round > 1 && rule.lhs.len() > rule.rhs.len() {
                        continue;
                    }
                    let (lhs, _) = rule.sides(reverse);
                    let hits = self.matches(lhs, rule.arity, &members)?;
                    pending.extend(hits.into_iter().map(|slots| (index, reverse, slots)));
                }
            }
            let before = self.proof.len();
            for (index, reverse, lhs) in pending {
                let rule = &self.rules[index];
                let (_, pattern) = rule.sides(reverse);
                let root = *lhs.last().unwrap();
                let mut rhs = lhs[..rule.arity].to_vec();
                self.charge(pattern.len())?;
                for (op, args) in pattern {
                    let term = Term {
                        op: op.clone(),
                        args: args.iter().map(|&i| self.classes.find(rhs[i])).collect(),
                        width: self.terms[root].width,
                        full: self.terms[root].full,
                    };
                    let id = if let Some(&id) = memo.get(&term) {
                        id
                    } else {
                        let id = self.terms.len();
                        if id >= MAX_NODES {
                            return Err("node budget");
                        }
                        memo.insert(term.clone(), id);
                        self.terms.push(term);
                        self.classes.extend(id);
                        id
                    };
                    rhs.push(id);
                }
                if self.classes.join(root, *rhs.last().unwrap()) {
                    self.proof.push(Step::Rule {
                        index,
                        reverse,
                        lhs,
                        rhs,
                    });
                }
            }
            if before == self.proof.len() {
                return Ok(round);
            }
        }
        Err("round budget")
    }

    // Replay from singleton classes without using the search table or matcher.
    // Every witness must implement the stated side, under the same substitution.
    fn replay(&self) -> Result<Classes> {
        let mut uf = Classes::new(self.terms.len());
        for step in &self.proof {
            let (a, b) = match step {
                Step::Congruence(a, b) => {
                    if *a >= self.terms.len()
                        || *b >= self.terms.len()
                        || uf.key(&self.terms[*a]) != uf.key(&self.terms[*b])
                    {
                        return Err("invalid congruence");
                    }
                    (*a, *b)
                }
                Step::Rule {
                    index,
                    reverse,
                    lhs,
                    rhs,
                } => {
                    let rule = self.rules.get(*index).ok_or("invalid rule")?;
                    let (l, r) = rule.sides(*reverse);
                    let n = rule.arity;
                    if lhs.len() != n + l.len()
                        || rhs.len() != n + r.len()
                        || lhs[..n] != rhs[..n]
                        || lhs.iter().chain(rhs).any(|&i| i >= self.terms.len())
                    {
                        return Err("invalid substitution");
                    }
                    let a = *lhs.last().unwrap();
                    let b = *rhs.last().unwrap();
                    let root = &self.terms[a];
                    for (calls, slots) in [(l, lhs), (r, rhs)] {
                        for ((op, args), &id) in calls.iter().zip(&slots[n..]) {
                            let t = &self.terms[id];
                            if t.op != *op
                                || t.width != root.width
                                || t.full != root.full
                                || !t
                                    .args
                                    .iter()
                                    .map(|&j| uf.find(j))
                                    .eq(args.iter().map(|&j| uf.find(slots[j])))
                            {
                                return Err("invalid equation witness");
                            }
                        }
                    }
                    (a, b)
                }
            };
            if !uf.join(a, b) {
                return Err("redundant merge");
            }
        }
        if (0..self.terms.len()).any(|i| uf.find(i) != self.classes.find(i)) {
            return Err("incomplete proof");
        }
        Ok(uf)
    }

    // Positive costs and a depth tie-breaker prevent cyclic representatives.
    // Charge a shared node once in the final, materialized DAG comparison.
    fn extract(&mut self, root: usize, cpu: Processor) -> Result<Vec<Term>> {
        let uf = self.replay()?;
        let mut best = vec![None; self.terms.len()];
        loop {
            self.charge(self.terms.len())?;
            let mut changed = false;
            for (id, t) in self.terms.iter().enumerate() {
                let mut cost = cpu.cost(t);
                let mut depth = 1usize;
                if !t.args.iter().all(|&a| {
                    let Some((c, d, _)) = best[uf.find(a)] else {
                        return false;
                    };
                    cost = cost.saturating_add(c);
                    depth = depth.max(d + 1);
                    true
                }) {
                    continue;
                }
                let entry = &mut best[uf.find(id)];
                let candidate = (cost, depth, id);
                if entry.is_none_or(|old| candidate < old) {
                    *entry = Some(candidate);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut out = vec![];
        let mut ids = vec![None; best.len()];
        let mut stack = vec![(uf.find(root), false)];
        while let Some((class, ready)) = stack.pop() {
            if ids[class].is_some() {
                continue;
            }
            let (_, _, id) = best[class].ok_or("no finite representative")?;
            let t = &self.terms[id];
            if !ready {
                stack.push((class, true));
                stack.extend(t.args.iter().rev().map(|&i| (uf.find(i), false)));
            } else {
                let mut term = t.clone();
                for a in &mut term.args {
                    *a = ids[uf.find(*a)].ok_or("invalid extraction")?;
                }
                ids[class] = Some(out.len());
                out.push(term);
            }
        }
        Ok(out)
    }
}

pub(crate) struct Choice {
    pub terms: Vec<Term>,
    pub before: u64,
    pub after: u64,
    pub report: String,
}

pub(crate) fn search(input: Vec<Term>, rules: &[Equation], cpu: Processor) -> Result<Choice> {
    if input.is_empty() || input.len() > MAX_NODES {
        return Err("node budget");
    }
    if rules.iter().any(|r| r.arity + r.lhs.len() + r.rhs.len() > MAX_PATTERN) {
        return Err("pattern budget");
    }
    let n = input.len();
    let mut g = Graph {
        rules,
        terms: input,
        classes: Classes::new(n),
        proof: vec![],
        remaining: MAX_WORK,
    };
    let rounds = g.saturate()?;
    let terms = g.extract(n - 1, cpu)?;
    let score = |nodes: &[Term]| nodes.iter().map(|t| cpu.cost(t)).sum::<u64>();
    let before = score(&g.terms[..n]);
    let after = score(&terms);
    let path = g
        .proof
        .iter()
        .map(|s| match s {
            Step::Rule {
                index,
                reverse,
                lhs,
                rhs,
            } => {
                format!(
                    "{}{}({}={})",
                    if *reverse { "-" } else { "" },
                    rules[*index].name,
                    lhs.last().unwrap(),
                    rhs.last().unwrap()
                )
            }
            Step::Congruence(a, b) => format!("congruence({a}={b})"),
        })
        .take(24)
        .collect::<Vec<_>>()
        .join(",");
    let report = format!(
        "{} e-nodes, {} classes, {rounds} rounds, proof replayed {} merges [{path}], fixed point",
        g.terms.len(),
        g.terms.len() - g.proof.len(),
        g.proof.len()
    );
    Ok(Choice {
        terms,
        before,
        after,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(op: &str, args: &[usize]) -> Term {
        Term {
            op: op.into(),
            args: args.to_vec(),
            width: 8,
            full: true,
        }
    }

    #[test]
    fn replay_checks_each_equation_and_its_congruence_parents() {
        let terms = vec![
            term("#x", &[]),
            term("relu", &[0]),
            term("relu", &[1]),
            term("neg", &[1]),
            term("neg", &[2]),
        ];
        let rules = [Equation {
            name: "once".into(),
            arity: 1,
            lhs: vec![("relu".into(), vec![0]), ("relu".into(), vec![1])],
            rhs: vec![("relu".into(), vec![0])],
        }];
        let mut g = Graph {
            rules: &rules,
            classes: Classes::new(terms.len()),
            terms,
            proof: vec![],
            remaining: MAX_WORK,
        };
        g.saturate().unwrap();
        let checked = g.replay().unwrap();
        assert_eq!(checked.find(3), checked.find(4));
        let prior = g.proof.pop().unwrap();
        assert!(g.replay().is_err());
        g.proof.push(prior);
        let Step::Rule { rhs, .. } = &mut g.proof[0] else {
            panic!("expected equation")
        };
        rhs[0] = 1;
        assert!(g.replay().is_err());
        g.proof[0] = Step::Congruence(0, 1);
        assert!(g.replay().is_err());
        g.proof[0] = Step::Congruence(0, usize::MAX);
        assert!(g.replay().is_err());
    }

    #[test]
    fn budget_exhaustion_cannot_publish_partial_results() {
        let t = term("#x", &[]);
        assert!(matches!(
            search(vec![t.clone(); MAX_NODES + 1], &[], Processor::Scalar),
            Err("node budget")
        ));
        let mut g = Graph {
            rules: &[],
            classes: Classes::new(1),
            terms: vec![t],
            proof: vec![],
            remaining: 0,
        };
        assert_eq!(g.saturate(), Err("work budget"));
    }

    #[test]
    fn wrap_synthesis_checks_the_word_width_and_target() {
        use WrapOp::*;
        let ops = [Add(1), Mul(64), Sub(64)];
        for bits in [32, 64] {
            let selected = optimize_wrap(&ops, bits, Processor::AppleM4).unwrap();
            assert_eq!(selected.ops, [Shl(6)]);
            assert_eq!((selected.before, selected.after), (6, 1));
            assert_eq!(optimize_wrap(&ops, bits, Processor::Avx2).unwrap().before, 5);
            assert!(optimize_wrap(&[Shl(bits.into()), Add(1)], bits, Processor::Scalar).is_none());
        }
        assert_eq!(
            optimize_wrap(&[Add(u32::MAX.into()), Add(3)], 32, Processor::Scalar)
                .unwrap()
                .ops,
            [Add(2)]
        );
        assert!(optimize_wrap(&[Add(u64::MAX), Add(2)], 32, Processor::Scalar).is_none());
    }
}
