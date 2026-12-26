//! Closed synthesis for x ↦ ax+b over unsigned wrap arithmetic. A word's
//! coefficient and constant determine its value for every input, including
//! overflow. No indexed reads, division, saturating or trapping operations.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WrapOp {
    Add(u64),
    Sub(u64),
    Mul(u64),
    Shl(u64),
}

impl WrapOp {
    pub fn parts(self) -> (&'static str, u64) {
        match self {
            Self::Add(x) => ("add", x),
            Self::Sub(x) => ("sub", x),
            Self::Mul(x) => ("mul", x),
            Self::Shl(x) => ("shl", x),
        }
    }

    fn key(self) -> String {
        let (op, k) = self.parts();
        format!("{op}:{k}")
    }
}

fn coefficients(ops: &[WrapOp], bits: u32) -> (u64, u64) {
    let mask = u64::MAX >> (64 - bits);
    let (mut a, mut b) = (1u64, 0u64);
    for &op in ops {
        match op {
            WrapOp::Add(k) => b = b.wrapping_add(k),
            WrapOp::Sub(k) => b = b.wrapping_sub(k),
            WrapOp::Mul(k) => {
                a = a.wrapping_mul(k);
                b = b.wrapping_mul(k);
            }
            WrapOp::Shl(k) => {
                a <<= k;
                b <<= k;
            }
        }
        a &= mask;
        b &= mask;
    }
    (a, b)
}

fn calls(ops: &[WrapOp]) -> Calls {
    ops.iter().enumerate().map(|(i, op)| (op.key(), vec![i])).collect()
}

pub struct WrapChoice {
    pub ops: Vec<WrapOp>,
    pub before: u64,
    pub after: u64,
    pub proof: String,
}

pub fn optimize_wrap(ops: &[WrapOp], bits: u32, cpu: Processor) -> Option<WrapChoice> {
    use WrapOp::*;
    if !matches!(bits, 32 | 64)
        || ops.is_empty()
        || ops.len() > 8
        || ops
            .iter()
            .any(|op| matches!(op,Shl(k) if *k>=u64::from(bits)) || (bits == 32 && op.parts().1 > u32::MAX as u64))
    {
        return None;
    }
    let mut rules = vec![];
    let mut available = HashMap::new();
    let mut prove = |name: &str, lhs: &[WrapOp], rhs: &[WrapOp]| {
        if lhs != rhs && coefficients(lhs, bits) == coefficients(rhs, bits) {
            for op in lhs.iter().chain(rhs) {
                available.insert(op.key(), *op);
            }
            rules.push(Equation {
                name: name.into(),
                arity: 1,
                lhs: calls(lhs),
                rhs: calls(rhs),
            });
        }
    };
    let (a, b) = coefficients(ops, bits);
    let mut normal = vec![];
    if a != 1 {
        normal.push(Mul(a));
    }
    if b != 0 || normal.is_empty() {
        normal.push(Add(b));
    }
    if ops.len() > 1 {
        prove("affine", ops, &normal);
    }
    for op in ops.iter().chain(&normal) {
        if let Mul(k) = *op
            && k.is_power_of_two()
            && k > 1
        {
            prove("power_of_two", &[*op], &[Shl(k.trailing_zeros().into())]);
        }
    }
    if rules.is_empty() {
        return None;
    }
    let mut input = vec![Term {
        op: "#x".into(),
        args: vec![],
        width: 1,
        full: true,
    }];
    input.extend(calls(ops).into_iter().map(|(op, args)| Term {
        op,
        args,
        width: 1,
        full: true,
    }));
    let choice = search(input, &rules, cpu).ok()?;
    if choice.after >= choice.before || choice.terms.len() > ops.len() + 1 {
        return None;
    }
    let result = choice.terms[1..]
        .iter()
        .map(|t| available.get(&t.op).copied())
        .collect::<Option<Vec<_>>>()?;
    if coefficients(&result, bits) != (a, b) {
        return None;
    }
    Some(WrapChoice {
        ops: result,
        before: choice.before,
        after: choice.after,
        proof: choice.report,
    })
}
