//! Integer difference bounds for call preconditions. Edges (a,b,d) mean
//! len(b) >= len(a) + d. Vertex 0 is the constant zero. All source lengths
//! are u64, but distances must also represent -2^64 and +2^64.
use super::*;

#[derive(Default)]
struct Bounds {
    names: HashMap<String, usize>,
    edges: Vec<(usize, usize, i128)>,
    different: Vec<(usize, usize, i128)>,
}

impl Bounds {
    fn vertex(&mut self, name: String) -> usize {
        let next = self.names.len() + 1;
        *self.names.entry(name).or_insert(next)
    }

    fn operand(&mut self, facts: &RegionFacts, rhs: &LenExpr) -> (usize, i128) {
        match rhs {
            LenExpr::LenOf(name) => (self.vertex(facts.len_root(name)), 0),
            LenExpr::Const(n) => (0, i128::from(*n)),
        }
    }

    // Longest provable lower bound along simple paths. Unreachable is
    // different from a zero bound. A cycle cannot make the loop unbounded.
    fn lower(&self, start: usize, end: usize) -> Option<i128> {
        let mut dist = vec![None; self.names.len() + 1];
        dist[start] = Some(0i128);
        for _ in 0..self.names.len() {
            let mut changed = false;
            for &(a, b, d) in &self.edges {
                if let Some(x) = dist[a]
                    && dist[b].is_none_or(|old| old < x + d)
                {
                    dist[b] = Some(x + d);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        dist[end]
    }

    /// Si no hay longitudes que cumplan todas las cotas: alguna acabaría exigiéndose mayor
    /// que ella misma.
    fn impossible(&self) -> bool {
        let mut dist = vec![0i128; self.names.len() + 1];
        for _ in 0..=dist.len() {
            let mut changed = false;
            for &(a, b, d) in &self.edges {
                if dist[b] < dist[a] + d {
                    dist[b] = dist[a] + d;
                    changed = true;
                }
            }
            if !changed {
                return false;
            }
        }
        true
    }
}

impl RegionFacts {
    pub fn add_len_const(&mut self, name: &str, value: u64) {
        self.lengths
            .push((name.to_owned(), CmpOp::Eq, LenExpr::Const(value)));
    }

    /// Use the current equivalence classes, including locally allocated
    /// and frozen slices. A disequality alone never implies an ordering.
    pub fn proves_len(&self, left: &str, op: CmpOp, right: &LenExpr) -> bool {
        use CmpOp::*;
        if let LenExpr::LenOf(b) = right
            && self.has_len_eq(left, b)
        {
            return matches!(op, Eq | Le | Ge);
        }
        let mut graph = Bounds::default();
        let x = graph.vertex(self.len_root(left));
        let (y, offset) = graph.operand(self, right);
        self.fill(&mut graph);
        let ge = graph.lower(y, x).map(|d| d - offset);
        let le = graph.lower(x, y).map(|d| d + offset);
        let ne = ge.is_some_and(|d| d > 0)
            || le.is_some_and(|d| d > 0)
            || graph.different.contains(&(x, y, offset))
            || graph.different.contains(&(y, x, -offset));
        let ge = ge.is_some_and(|d| d >= 0);
        let le = le.is_some_and(|d| d >= 0);
        match op {
            Eq => ge && le,
            Ne => ne,
            Ge => ge,
            Gt => ge && ne,
            Le => le,
            Lt => le && ne,
        }
    }

    /// Las cotas conocidas entre longitudes, y que todas caben en un `u64`.
    fn fill(&self, graph: &mut Bounds) {
        use CmpOp::*;
        for (lhs, cmp, rhs) in &self.lengths {
            let a = graph.vertex(self.len_root(lhs));
            let (b, d) = graph.operand(self, rhs);
            if matches!(cmp, Eq | Ge | Gt) {
                graph.edges.push((b, a, d + i128::from(*cmp == Gt)));
            }
            if matches!(cmp, Eq | Le | Lt) {
                graph.edges.push((a, b, -d + i128::from(*cmp == Lt)));
            }
            if *cmp == Ne {
                graph.different.push((a, b, d));
            }
        }
        for i in 1..=graph.names.len() {
            graph.edges.push((0, i, 0));
            graph.edges.push((i, 0, -i128::from(u64::MAX)));
        }
    }

    /// Ninguna combinación de longitudes cumple los hechos de `clauses`.
    pub(super) fn lengths_contradict(&self, clauses: &[WhereClause]) -> bool {
        let mut graph = Bounds::default();
        self.fill(&mut graph);
        graph.impossible()
            || clauses.iter().any(|c| {
                matches!(c, WhereClause::LenCmp { left, op: CmpOp::Ne, right } if self.proves_len(left, CmpOp::Eq, right))
            })
    }
}
