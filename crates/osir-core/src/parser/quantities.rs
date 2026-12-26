//! Erase units before lowering. Operand dependencies become ordinary SSA edges.
use super::{ParseError, Parser, Span, TokKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UnitMode {
    Check,
    Observe,
    Off,
}

pub struct UnitReport {
    pub function: String,
    pub status: &'static str,
    pub detail: String,
    pub confidence: Confidence,
}

type Powers = BTreeMap<String, i32>;
type Dimension = Option<Powers>;

fn product(a: Dimension, b: Dimension, divide: bool, span: Span) -> Result<Dimension, ParseError> {
    let (Some(mut a), Some(b)) = (a, b) else {
        return Ok(None);
    };
    for (name, n) in b {
        let v = a.entry(name).or_default();
        *v = if divide {
            v.checked_sub(n)
        } else {
            v.checked_add(n)
        }
        .ok_or_else(|| ParseError {
            span,
            message: "unit exponent overflow".into(),
        })?;
    }
    a.retain(|_, v| *v != 0);
    if a.len() > 64 {
        return Err(ParseError {
            span,
            message: "too many unit factors".into(),
        });
    }
    Ok(Some(a))
}

fn atom(s: String) -> Dimension {
    match s.as_str() {
        "unknown" => None,
        "scalar" => Some(Powers::new()),
        _ => Some(BTreeMap::from([(s, 1)])),
    }
}

fn display(unit: &Dimension) -> String {
    match unit {
        None => "unknown".into(),
        Some(powers) if powers.is_empty() => "scalar".into(),
        Some(powers) => powers
            .iter()
            .map(|(name, n)| {
                if *n == 1 {
                    name.clone()
                } else {
                    format!("{name}^{n}")
                }
            })
            .collect::<Vec<_>>()
            .join("*"),
    }
}

type Weighted<T> = Vec<(T, f64)>;
type Choices = Weighted<Dimension>;

enum Source {
    Input(Choices),
    Step {
        op: String,
        left: usize,
        right: usize,
        expected: Option<Dimension>,
    },
}

struct Binding {
    name: String,
    expr: String,
    source: Source,
    span: Span,
}

/// How two values are expected to be combined, whatever program does it.
struct Link {
    kind: String,
    op: &'static str,
    a: usize,
    b: usize,
}

impl Link {
    // The step that joins them has one value on each side, directly or through earlier
    // steps. Steps the output does not need are no evidence.
    fn holds(&self, nodes: &[Binding], reach: &[Vec<bool>], output: usize) -> bool {
        nodes.iter().enumerate().any(|(step, node)| {
            let Source::Step {
                op, left, right, ..
            } = &node.source
            else {
                return false;
            };
            let (l, r) = (&reach[*left], &reach[*right]);
            let joins = |a: usize, b: usize| l[a] && !l[b] && r[b] && !r[a];
            reach[output][step]
                && op == self.op
                && (joins(self.a, self.b) || commutes(self.op) && joins(self.b, self.a))
        })
    }
}

fn commutes(op: &str) -> bool {
    matches!(op, "add" | "mul")
}

/// `reach[i][j]`: value `i` is `j` or depends on it.
fn reach(nodes: &[Binding]) -> Vec<Vec<bool>> {
    let mut rows: Vec<Vec<bool>> = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let mut row = vec![false; nodes.len()];
        if let Source::Step { left, right, .. } = &node.source {
            for (j, to) in row.iter_mut().enumerate().take(i) {
                *to = rows[*left][j] || rows[*right][j];
            }
        }
        row[i] = true;
        rows.push(row);
    }
    rows
}

#[derive(Default)]
struct Evidence {
    conflict: Option<ParseError>,
    unknown: bool,
}

impl Evidence {
    fn compare(&mut self, a: &Dimension, b: &Dimension, label: &str, span: Span) -> Dimension {
        match (a, b) {
            (Some(x), Some(y)) if x == y => a.clone(),
            (Some(x), Some(y)) => {
                self.conflict.get_or_insert_with(|| ParseError {
                    message: format!("incompatible units at {label}: {x:?} versus {y:?}"),
                    span,
                });
                None
            }
            _ => {
                self.unknown = true;
                None
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Confidence {
    pub compatible: f64,
    pub unknown: f64,
    pub conflict: f64,
    pub semantic: f64,
    pub score: f64,
    pub accepted: bool,
}

// Enumerate assignments, not paths: two uses of the same input are correlated.
fn analyze(
    nodes: &[Binding],
    output: usize,
    goal: &Choices,
    span: Span,
    semantic: f64,
    threshold: f64,
) -> Result<(Confidence, &'static str, Option<ParseError>, String), ParseError> {
    let heaviest = |choices: &Choices| {
        (1..choices.len()).fold(0, |k, i| if choices[i].1 > choices[k].1 { i } else { k })
    };
    // The trace shows the most likely assignment. `likely` indexes it as the cursor below.
    let (mut count, mut likely) = (1, 0);
    for node in nodes {
        if let Source::Input(choices) = &node.source {
            likely += heaviest(choices) * count;
            count *= choices.len();
            if count * goal.len() > 512 {
                return Err(ParseError {
                    span: node.span,
                    message: "more than 512 unit assignments".into(),
                });
            }
        }
    }
    likely += heaviest(goal) * count;
    count *= goal.len();
    let mut mass = [0.; 3];
    // A product of small weights can round to zero, so the mass does not tell whether
    // an assignment exists.
    let mut seen = [false; 3];
    let mut first_error = None;
    let mut trace = String::new();
    for index in 0..count {
        let mut state = Evidence::default();
        let mut dims: Vec<Dimension> = Vec::with_capacity(nodes.len());
        let mut cursor = index;
        let mut weight = 1.;
        for node in nodes {
            let unit = match &node.source {
                Source::Input(choices) => {
                    let (u, p) = &choices[cursor % choices.len()];
                    cursor /= choices.len();
                    weight *= p;
                    u.clone()
                }
                Source::Step {
                    op,
                    left,
                    right,
                    expected,
                } => {
                    let (a, b) = (&dims[*left], &dims[*right]);
                    let d = if matches!(op.as_str(), "add" | "sub") {
                        state.compare(a, b, &node.name, node.span)
                    } else {
                        product(a.clone(), b.clone(), op == "div", node.span)?
                    };
                    if let Some(target) = expected {
                        state.compare(&d, target, &node.name, node.span);
                    }
                    if index == likely {
                        write!(
                            trace,
                            " {}={op}({},{})[{}]",
                            node.name,
                            nodes[*left].name,
                            nodes[*right].name,
                            display(&d)
                        )
                        .unwrap();
                    }
                    d
                }
            };
            dims.push(unit);
        }
        let (target, p) = &goal[cursor];
        state.compare(&dims[output], target, "output", span);
        if index == likely {
            write!(
                trace,
                " output({})[{}]",
                nodes[output].name,
                display(&dims[output])
            )
            .unwrap();
        }
        let kind = if let Some(e) = state.conflict {
            first_error.get_or_insert(e);
            2
        } else if state.unknown {
            1
        } else {
            0
        };
        mass[kind] += weight * p;
        seen[kind] = true;
    }
    let total: f64 = mass.iter().sum();
    let [compatible, unknown, conflict] = mass.map(|p| p / total);
    let score = ((compatible + 0.5 * unknown) * semantic).clamp(0., 1.);
    let status = match seen {
        [false, false, _] => "conflict",
        [true, false, false] => "compatible",
        [false, true, false] => "unknown",
        _ => "mixed",
    };
    let accepted = status != "conflict" && score >= threshold;
    Ok((
        Confidence {
            compatible,
            unknown,
            conflict,
            semantic,
            score,
            accepted,
        },
        status,
        first_error,
        trace,
    ))
}

impl Parser {
    fn unit_dimension(&mut self) -> Result<Dimension, ParseError> {
        let (first, span) = self.expect_ident()?;
        let mut d = if self.units == UnitMode::Off {
            None
        } else {
            atom(first)
        };
        while matches!(self.cur().kind, TokKind::Star | TokKind::Slash) {
            let divide = self.bump().kind == TokKind::Slash;
            let name = self.expect_ident()?.0;
            if self.units != UnitMode::Off {
                d = product(d, atom(name), divide, span)?;
            }
        }
        Ok(d)
    }

    fn probability(&mut self) -> Result<f64, ParseError> {
        let p = match self.cur().kind {
            TokKind::UInt(0 | 1) => self.expect_uint()? as f64,
            _ => self.expect_float()?,
        };
        if !(0.0..=1.0).contains(&p) {
            return Err(self.err("expected probability in [0,1]"));
        }
        Ok(p)
    }

    /// `x`, or `likely(x, p, y, q, ...)` with 2 to 8 weights that sum to one.
    fn weighted<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, ParseError>,
    ) -> Result<Weighted<T>, ParseError> {
        if !self.is_kw("likely") || self.peek_kind(1) != &TokKind::LParen {
            return Ok(vec![(item(self)?, 1.)]);
        }
        self.bump();
        self.bump();
        let mut choices = Vec::new();
        let mut sum = 0.;
        loop {
            let x = item(self)?;
            self.expect(TokKind::Comma)?;
            let p = self.probability()?;
            if p == 0. || choices.len() >= 8 {
                return Err(self.err("expected 2 to 8 positive weights"));
            }
            choices.push((x, p));
            sum += p;
            if self.cur().kind != TokKind::Comma {
                break;
            }
            self.bump();
        }
        self.expect(TokKind::RParen)?;
        if choices.len() < 2 || (sum - 1.0_f64).abs() > 1e-12 {
            return Err(self.err("alternatives must sum to one"));
        }
        Ok(choices)
    }

    fn reference(&mut self, ids: &HashMap<String, usize>) -> Result<usize, ParseError> {
        let (name, span) = self.expect_ssa_id()?;
        ids.get(&name).copied().ok_or_else(|| ParseError {
            span,
            message: format!("expected earlier quantity or step {name}"),
        })
    }

    fn relation_kind(&mut self) -> Result<(String, &'static str), ParseError> {
        let (kind, span) = self.expect_ident()?;
        let op = match kind.as_str() {
            "total" => "add",
            "remaining" => "sub",
            "groups" => "mul",
            "rate" => "div",
            _ => {
                return Err(ParseError {
                    span,
                    message: "unknown semantic relation".into(),
                });
            }
        };
        Ok((kind, op))
    }

    /// `kind(%a, %b)` between two independent values, or `unknown`.
    fn link(
        &mut self,
        ids: &HashMap<String, usize>,
        reach: &[Vec<bool>],
    ) -> Result<Option<Link>, ParseError> {
        if self.is_kw("unknown") {
            self.bump();
            return Ok(None);
        }
        let (kind, op) = self.relation_kind()?;
        self.expect(TokKind::LParen)?;
        let a = self.reference(ids)?;
        self.expect(TokKind::Comma)?;
        let b = self.reference(ids)?;
        if reach[a][b] || reach[b][a] {
            return Err(self.err("relation requires two values that do not depend on each other"));
        }
        self.expect(TokKind::RParen)?;
        Ok(Some(Link { kind, op, a, b }))
    }

    /// `kind, %step, %a, %b, weight`: what one step of this program is expected to do.
    fn step_relation(
        &mut self,
        ids: &HashMap<String, usize>,
        nodes: &[Binding],
        trace: &mut String,
    ) -> Result<(usize, f64), ParseError> {
        let (kind, required) = self.relation_kind()?;
        self.expect(TokKind::Comma)?;
        let target = self.reference(ids)?;
        self.expect(TokKind::Comma)?;
        let a = self.reference(ids)?;
        self.expect(TokKind::Comma)?;
        let b = self.reference(ids)?;
        self.expect(TokKind::Comma)?;
        let weight = self.probability()?;
        let Source::Step {
            op, left, right, ..
        } = &nodes[target].source
        else {
            return Err(self.err("relation requires a step as its target"));
        };
        if a >= target || b >= target {
            return Err(self.err("relation operands must precede its target"));
        }
        if self.units == UnitMode::Off {
            return Ok((target, 1.));
        }
        let matches = op == required
            && ((a, b) == (*left, *right) || commutes(required) && (b, a) == (*left, *right));
        if self.units == UnitMode::Observe {
            write!(
                trace,
                " {kind}({},{},{})={matches}@{weight}",
                nodes[target].name, nodes[a].name, nodes[b].name
            )
            .unwrap();
        }
        Ok((target, if matches { 1. } else { 1. - weight }))
    }

    // A counterexample is an ordinary step. The original operands stay in the
    // graph, so shared consumers and the dimensional checks are unchanged.
    fn negative_step(
        &mut self,
        ids: &HashMap<String, usize>,
        nodes: &[Binding],
    ) -> Result<(String, usize, usize), ParseError> {
        self.expect_kw("negative")?;
        self.expect(TokKind::LParen)?;
        let target = self.reference(ids)?;
        let Source::Step {
            op, left, right, ..
        } = &nodes[target].source
        else {
            return Err(self.err("negative requires a step"));
        };
        let (mut a, mut b) = (*left, *right);
        let mut operation = op.clone();
        self.expect(TokKind::Comma)?;
        match self.expect_ident()?.0.as_str() {
            "swap_args" => std::mem::swap(&mut a, &mut b),
            "replace_op" => {
                self.expect(TokKind::Comma)?;
                operation = self.expect_ident()?.0;
            }
            "rebind_input" => {
                self.expect(TokKind::Comma)?;
                let slot = self.expect_ident()?.0;
                self.expect(TokKind::Comma)?;
                let source = self.reference(ids)?;
                if source >= target || !matches!(nodes[source].source, Source::Input(_)) {
                    return Err(self.err("rebind_input requires an input preceding the step"));
                }
                match slot.as_str() {
                    "left" => a = source,
                    "right" => b = source,
                    _ => return Err(self.err("expected left or right")),
                }
            }
            _ => return Err(self.err("expected swap_args, replace_op or rebind_input")),
        }
        let same = |x: usize, y: usize| nodes[x].expr == nodes[y].expr;
        if operation == *op
            && ((same(a, *left) && same(b, *right))
                || (commutes(op) && same(b, *left) && same(a, *right)))
        {
            return Err(self.err("negative leaves the operation unchanged"));
        }
        Ok((operation, a, b))
    }

    pub(super) fn quantities_decl(&mut self) -> Result<(), ParseError> {
        let span = self.expect_kw("quantities")?;
        let name = self.expect_ident()?.0;
        self.expect(TokKind::Colon)?;
        let ty = self.expect_ident()?.0;
        if !matches!(ty.as_str(), "f32" | "f64") {
            return Err(self.err("quantities require f32 or f64"));
        }
        self.expect(TokKind::LBrace)?;
        let mut args = Vec::new();
        let mut params = HashSet::new();
        let mut nodes: Vec<Binding> = Vec::new();
        let mut ids = HashMap::new();
        let mut body = String::new();
        while matches!(self.cur().kind, TokKind::SsaId(_)) {
            if nodes.len() >= 256 {
                return Err(self.err("at most 256 quantity bindings"));
            }
            let (id, loc) = self.expect_ssa_id()?;
            if ids.contains_key(&id) {
                return Err(self.err(format!("duplicate quantity {id}")));
            }
            self.expect(TokKind::Eq)?;
            let (expr, source) = if self.is_kw("quantity") {
                self.bump();
                self.expect(TokKind::LParen)?;
                let expr = match self.bump().kind {
                    TokKind::Ident(param) if !matches!(param.as_str(), "true" | "false") => {
                        if !params.insert(param.clone()) {
                            return Err(self.err("duplicate quantity parameter"));
                        }
                        args.push(format!("{param}: {ty}<ieee754>"));
                        param
                    }
                    TokKind::UInt(n) if n <= (1u64 << if ty == "f32" { 24 } else { 53 }) => {
                        format!("{n}.0:{ty}<ieee754>")
                    }
                    TokKind::Float(v)
                        if v.is_finite() && (ty == "f64" || (v as f32).is_finite()) =>
                    {
                        let mut text = v.to_string();
                        if !text.contains('.') {
                            text.push_str(".0")
                        }
                        format!("{text}:{ty}<ieee754>")
                    }
                    _ => {
                        return Err(
                            self.err("expected parameter or representable quantity literal")
                        );
                    }
                };
                self.expect(TokKind::Comma)?;
                (expr, Source::Input(self.weighted(Self::unit_dimension)?))
            } else {
                let (op, left, right) = if self.is_kw("negative") {
                    self.negative_step(&ids, &nodes)?
                } else {
                    self.expect_kw("step")?;
                    self.expect(TokKind::LParen)?;
                    let op = self.expect_ident()?.0;
                    self.expect(TokKind::Comma)?;
                    let left = self.reference(&ids)?;
                    self.expect(TokKind::Comma)?;
                    (op, left, self.reference(&ids)?)
                };
                let expected = if self.cur().kind == TokKind::Comma {
                    self.bump();
                    Some(self.unit_dimension()?)
                } else {
                    None
                };
                if !matches!(op.as_str(), "add" | "sub" | "mul" | "div") {
                    return Err(self.err("expected add, sub, mul or div"));
                }
                writeln!(
                    body,
                    "{id} = {ty}.{op}<ieee754>({}, {})",
                    nodes[left].expr, nodes[right].expr
                )
                .unwrap();
                (
                    id.clone(),
                    Source::Step {
                        op,
                        left,
                        right,
                        expected,
                    },
                )
            };
            self.expect(TokKind::RParen)?;
            ids.insert(id.clone(), nodes.len());
            nodes.push(Binding {
                name: id,
                expr,
                source,
                span: loc,
            });
        }
        let mut semantic = 1.;
        // Mass of each relation in the order they are written, only for the report.
        let mut masses: Vec<f64> = Vec::new();
        let mut targets = HashSet::new();
        let mut links: Vec<(usize, Weighted<Option<Link>>)> = Vec::new();
        let mut relation_trace = String::new();
        let reach = if self.is_kw("relation") {
            reach(&nodes)
        } else {
            Vec::new()
        };
        while self.is_kw("relation") {
            if masses.len() >= 256 {
                return Err(self.err("at most 256 relations"));
            }
            self.bump();
            self.expect(TokKind::LParen)?;
            if self.peek_kind(1) == &TokKind::Comma {
                let (target, factor) = self.step_relation(&ids, &nodes, &mut relation_trace)?;
                if !targets.insert(target) {
                    return Err(self.err("duplicate relation for step"));
                }
                semantic *= factor;
                masses.push(factor);
            } else {
                links.push((masses.len(), self.weighted(|p| p.link(&ids, &reach))?));
                masses.push(1.);
            }
            self.expect(TokKind::RParen)?;
        }
        let threshold = if self.is_kw("confidence") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let p = self.probability()?;
            self.expect(TokKind::RParen)?;
            Some(p)
        } else {
            None
        };
        let mut experts = Vec::new();
        let mut names = HashSet::new();
        while self.is_kw("expert") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let id = self.expect_ident()?.0;
            self.expect(TokKind::Comma)?;
            let input = self.expect_ident()?.0;
            if experts.len() >= 32 || !names.insert(id.clone()) || !params.insert(input.clone()) {
                return Err(self.err("expected at most 32 distinct experts with fresh inputs"));
            }
            self.expect(TokKind::Comma)?;
            let cut = self.probability()?;
            self.expect(TokKind::RParen)?;
            args.push(format!("{input}: {ty}<ieee754>"));
            experts.push((id, input, cut));
        }
        let relay = if !experts.is_empty() {
            self.expect_kw("relay")?;
            self.expect(TokKind::LParen)?;
            let layer = self.expect_ident()?.0;
            self.expect(TokKind::Comma)?;
            let first = self.expect_uint()?;
            self.expect(TokKind::Comma)?;
            let last = self.expect_uint()?;
            self.expect(TokKind::Comma)?;
            let bound = self.expect_float()?;
            self.expect(TokKind::RParen)?;
            if !params.insert(layer.clone())
                || first > last
                || last > u32::MAX as u64
                || !bound.is_finite()
                || bound <= 0.
                || (ty == "f32" && (!(bound as f32).is_finite() || bound as f32 == 0.))
            {
                return Err(self.err("relay requires a fresh layer input, ordered u32 limits and a positive finite bound"));
            }
            args.push(format!("{layer}: u32<wrap>"));
            Some((layer, first, last, bound))
        } else {
            None
        };
        let out = self.expect_kw("output")?;
        self.expect(TokKind::LParen)?;
        let key = self.reference(&ids)?;
        self.expect(TokKind::Comma)?;
        let goal = self.weighted(Self::unit_dimension)?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::RBrace)?;
        if self.units != UnitMode::Off {
            for (position, choices) in &links {
                let mut mass = 0_f64;
                let mut terms = Vec::new();
                for (link, p) in choices {
                    let holds = link.as_ref().is_none_or(|l| l.holds(&nodes, &reach, key));
                    if holds {
                        mass += p;
                    }
                    if self.units == UnitMode::Observe {
                        terms.push(match link {
                            Some(Link { kind, a, b, .. }) => {
                                format!("{kind}({},{})={holds}@{p}", nodes[*a].name, nodes[*b].name)
                            }
                            None => format!("unknown@{p}"),
                        });
                    }
                }
                let mass = mass.min(1.);
                semantic *= mass;
                masses[*position] = mass;
                if self.units == UnitMode::Observe {
                    write!(relation_trace, " relation({})={mass}", terms.join(",")).unwrap();
                }
            }
            let (scores, status, error, trace) =
                analyze(&nodes, key, &goal, out, semantic, threshold.unwrap_or(0.))?;
            // The factor that lowers the score the most explains a rejection.
            let weakest = masses.iter().enumerate().fold(
                (
                    "units".to_string(),
                    scores.compatible + 0.5 * scores.unknown,
                ),
                |low, (i, p)| {
                    if *p < low.1 {
                        (format!("relation#{}", i + 1), *p)
                    } else {
                        low
                    }
                },
            );
            let weakest = format!("{}@{}", weakest.0, weakest.1);
            if self.units == UnitMode::Check {
                if status == "conflict"
                    && let Some(e) = error
                {
                    return Err(e);
                }
                if !scores.accepted {
                    return Err(ParseError {
                        span: out,
                        message: format!(
                            "confidence {} below requested threshold, weakest factor {weakest}",
                            scores.score
                        ),
                    });
                }
            } else {
                let mut detail = error.map(|e| e.message).unwrap_or_default();
                detail.push_str(&trace);
                if let Some((layer, first, last, bound)) = &relay {
                    for (id, input, cut) in &experts {
                        write!(detail, " expert({id},{input},min={cut})").unwrap();
                    }
                    write!(detail, " relay({layer},{first}..={last},bound={bound})").unwrap();
                }
                detail.push_str(&relation_trace);
                let weighted = goal.len() > 1
                    || nodes
                        .iter()
                        .any(|n| matches!(&n.source, Source::Input(c) if c.len() > 1));
                if weighted || !targets.is_empty() || !links.is_empty() || threshold.is_some() {
                    write!(detail," compatible={} unknown={} conflict={} semantic={} confidence={} accepted={}",
                           scores.compatible,scores.unknown,scores.conflict,scores.semantic,scores.score,scores.accepted).unwrap();
                    if !scores.accepted {
                        write!(detail, " weakest={weakest}").unwrap();
                    }
                }
                self.reports.push(UnitReport {
                    function: name.clone(),
                    status,
                    detail,
                    confidence: scores,
                });
            }
        }
        let expr = &nodes[key].expr;
        let params = args.join(", ");
        let mut accepted = String::new();
        let mut values = expr.clone();
        if let Some((layer, first, last, bound)) = relay {
            // No persistent state: every invocation validates all scores and bounds.
            let mut next = 0;
            let mut emit = |rhs: String| loop {
                next += 1;
                let id = format!("%gate{next}");
                if !ids.contains_key(&id) {
                    writeln!(body, "{id} = {rhs}").unwrap();
                    break id;
                }
            };
            let fp = format!("{ty}<ieee754>");
            let mut ok = emit(format!("u32.le({first}:u32<wrap>, {layer})"));
            let upper = emit(format!("u32.le({layer}, {last}:u32<wrap>)"));
            ok = emit(format!("bool.and({ok}, {upper})"));
            let mut ranges = experts
                .iter()
                .map(|(_, input, cut)| (input, *cut, 1.))
                .collect::<Vec<_>>();
            ranges.push((expr, -bound, bound));
            for (input, low, high) in ranges {
                for (cmp, limit) in [("ge", low), ("le", high)] {
                    let mut literal = limit.to_string();
                    if !literal.contains('.') {
                        literal.push_str(".0");
                    }
                    let pass = emit(format!("{ty}.{cmp}<ieee754>({input}, {literal}:{fp})"));
                    ok = emit(format!("bool.and({ok}, {pass})"));
                }
            }
            let value = emit(format!("select({ok}, {expr}, 0.0:{fp})"));
            accepted = format!(
                "fn {name}_accepted({params}) -> (accepted: bool) {{\n{body}yield ({ok})\n}}"
            );
            values = value;
        }
        self.expand_functions(
            &format!("fn {name}({params}) -> (result: {ty}<ieee754>) {{\n{body}yield ({values})\n}}\n{accepted}"),
            span,
        )?;
        Ok(())
    }
}
