//! Replay two closed proof formats. Neither accepts assumptions, code or paths.
//! The proof never controls the sizes of integers or the set of inputs.
use super::*;

type Check<T> = Result<T, &'static str>;
const MAX_BYTES: usize = 512;
const MAX_STEPS: usize = 64;
const MAX_INPUTS: usize = 8;
const LIMIT: &str = "certificate resource limit exceeded";
const INVALID: &str = "certificate does not prove this obligation";
const UNSUPPORTED: &str = "outside the supported proof fragment";
pub(super) const TRIVIAL: &str = "order1:bool:2:2";

fn check_size(cert: &str) -> Check<()> {
    if cert.len() > MAX_BYTES {
        return Err(LIMIT);
    }
    if cert.is_empty() || !cert.is_ascii() {
        return Err(INVALID);
    }
    Ok(())
}

fn word(t: &TypeExpr) -> Check<(&'static str, u64)> {
    let TypeExpr::Int {
        signed: false,
        sem: IntSem::Wrap,
        width,
    } = t
    else {
        return Err(UNSUPPORTED);
    };
    Ok(match width {
        IntWidth::W8 => ("u8", u8::MAX.into()),
        IntWidth::W16 => ("u16", u16::MAX.into()),
        IntWidth::W32 => ("u32", u32::MAX.into()),
        IntWidth::W64 => ("u64", u64::MAX),
        IntWidth::W128 => return Err(UNSUPPORTED),
    })
}

// A predicate certificate is a postorder truth table for the three possible
// orderings of a single pair. Bits 0,1,2 mean less, equal and greater.
fn reverse(mask: u8) -> u8 {
    (mask & 1) << 2 | (mask & 2) | (mask >> 2)
}

fn domain(a: &Expr, b: &Expr, max: u64) -> u8 {
    let constant = |e: &Expr| match e {
        Expr::Lit(Literal::UInt(n), _) => Some(*n),
        Expr::Lit(Literal::Bool(v), _) => Some(u64::from(*v)),
        _ => None,
    };
    if a == b {
        return 2;
    }
    match (constant(a), constant(b)) {
        (Some(x), Some(y)) => match x.cmp(&y) {
            std::cmp::Ordering::Less => 1,
            std::cmp::Ordering::Equal => 2,
            std::cmp::Ordering::Greater => 4,
        },
        (Some(0), _) => 3,
        (_, Some(x)) if x == max => 3,
        (Some(x), _) if x == max => 6,
        (_, Some(0)) => 6,
        _ => 7,
    }
}

fn operand_ty(e: &Expr, env: &Env) -> Check<Option<TypeExpr>> {
    match e {
        Expr::Var(v) => Ok(Some(env.get(v).ok_or(UNSUPPORTED)?.clone())),
        Expr::Lit(Literal::UInt(_) | Literal::Bool(_), ty) => Ok(ty.clone()),
        _ => Err(UNSUPPORTED),
    }
}

pub(super) fn predicate(cert: Option<&str>, pred: &PredExpr, env: &Env) -> Check<()> {
    let cert = cert.ok_or("missing certificate")?;
    check_size(cert)?;
    let PredExpr::Bool(root) = pred else {
        return Err(UNSUPPORTED);
    };
    let mut stack = vec![(root, false)];
    let mut pair = None;
    let mut table = String::new();
    let mut values = vec![];
    let mut steps = 0;
    while let Some((expr, ready)) = stack.pop() {
        if !ready {
            steps += 1;
            if steps > MAX_STEPS {
                return Err(LIMIT);
            }
            stack.push((expr, true));
            match expr {
                BoolExpr::And(a, b) | BoolExpr::Or(a, b) => stack.extend([(b.as_ref(), false), (a.as_ref(), false)]),
                BoolExpr::Not(a) => stack.push((a, false)),
                _ => (),
            }
            continue;
        }
        let mask: u8 = match expr {
            BoolExpr::Cmp { left, op, right } => {
                let t = operand_ty(left, env)?
                    .or(operand_ty(right, env)?)
                    .unwrap_or_else(|| match left {
                        Expr::Lit(l, _) => default_lit_type(l),
                        _ => unreachable!(),
                    });
                let (name, max) = if t == TypeExpr::Bool {
                    if !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                        return Err(UNSUPPORTED);
                    }
                    ("bool", 1)
                } else {
                    word(&t)?
                };
                for arg in [left, right] {
                    if operand_ty(arg, env)?.is_some_and(|ty| ty != t)
                        || matches!(arg, Expr::Lit(l,_) if !literal_fits(l,&t))
                    {
                        return Err(UNSUPPORTED);
                    }
                }
                let (a, b, _, _) = *pair.get_or_insert((left, right, name, domain(left, right, max)));
                let m = match op {
                    CmpOp::Lt => 1,
                    CmpOp::Eq => 2,
                    CmpOp::Le => 3,
                    CmpOp::Gt => 4,
                    CmpOp::Ne => 5,
                    CmpOp::Ge => 6,
                };
                if (left, right) == (a, b) {
                    m
                } else if (right, left) == (a, b) {
                    reverse(m)
                } else {
                    return Err(UNSUPPORTED);
                }
            }
            BoolExpr::Not(_) => 7 ^ values.pop().ok_or(INVALID)?,
            BoolExpr::And(_, _) => values.pop().ok_or(INVALID)? & values.pop().ok_or(INVALID)?,
            BoolExpr::Or(_, _) => values.pop().ok_or(INVALID)? | values.pop().ok_or(INVALID)?,
            BoolExpr::Prim { .. } => return Err(UNSUPPORTED),
        };
        table.push(char::from(b'0' + mask));
        values.push(mask);
    }
    let (_, _, ty, possible) = pair.ok_or(INVALID)?;
    if values.len() != 1 || values[0] & possible != possible || cert != format!("order1:{ty}:{possible}:{table}") {
        return Err(INVALID);
    }
    Ok(())
}

// The first slot is the constant, the rest correspond to free SSA inputs
// in order of first use across ALL branches. Local bindings are branch-specific.
type Form = [u64; MAX_INPUTS + 1];

struct Basis<'a> {
    env: &'a Env,
    ty: TypeExpr,
    names: Vec<String>,
}

impl Basis<'_> {
    fn value(&mut self, e: &Expr, local: &HashMap<String, Form>) -> Check<Form> {
        let mut form = [0; MAX_INPUTS + 1];
        match e {
            Expr::Lit(Literal::UInt(n), ty)
                if ty.as_ref().is_none_or(|t| t == &self.ty) && literal_fits(&Literal::UInt(*n), &self.ty) =>
            {
                form[0] = *n
            }
            Expr::Var(v) => {
                if let Some(value) = local.get(v) {
                    return Ok(*value);
                }
                if self.env.get(v) != Some(&self.ty) {
                    return Err(UNSUPPORTED);
                }
                let i = self.names.iter().position(|name| name == v).unwrap_or(self.names.len());
                if i == MAX_INPUTS {
                    return Err(LIMIT);
                }
                if i == self.names.len() {
                    self.names.push(v.clone());
                }
                form[i + 1] = 1;
            }
            _ => return Err(UNSUPPORTED),
        }
        Ok(form)
    }
}

pub(super) fn alternatives(
    cert: &str,
    m: &Module,
    branches: &[RegionId],
    env: &Env,
    outputs: &[TypeExpr],
) -> Check<()> {
    check_size(cert)?;
    if branches.len() > 8 {
        return Err(LIMIT);
    }
    let [ty] = outputs else {
        return Err(UNSUPPORTED);
    };
    if branches.len() < 2 {
        return Err(INVALID);
    }
    let (prefix, mask) = word(ty)?;
    let mut basis = Basis {
        env,
        ty: ty.clone(),
        names: vec![],
    };
    let mut remaining = MAX_STEPS;
    let mut common = None;
    for &rid in branches {
        let region = m.region(rid);
        remaining = remaining.checked_sub(region.nodes.len()).ok_or(LIMIT)?;
        let mut local = HashMap::new();
        // Inspect even dead producers: an unobserved operation could trap or write.
        for &id in &region.nodes {
            let node = m.node(id);
            let [dst] = node.bindings.as_slice() else {
                return Err(UNSUPPORTED);
            };
            let NodeKind::PrimOp {
                name,
                sem: Some(OpSem::Int(IntSem::Wrap)),
                args,
            } = &node.kind
            else {
                return Err(UNSUPPORTED);
            };
            let (kind, op) = name.split_once('.').ok_or(UNSUPPORTED)?;
            if kind != prefix || env.contains_key(dst) || local.contains_key(dst) {
                return Err(UNSUPPORTED);
            }
            let [a, b] = args.as_slice() else {
                return Err(UNSUPPORTED);
            };
            let x = basis.value(a, &local)?;
            let y = basis.value(b, &local)?;
            let mut z = [0; MAX_INPUTS + 1];
            for i in 0..z.len() {
                z[i] = mask
                    & match op {
                        "add" => x[i].wrapping_add(y[i]),
                        "sub" => x[i].wrapping_sub(y[i]),
                        "mul" if matches!(b, Expr::Lit(..)) => x[i].wrapping_mul(y[0]),
                        "shl" if matches!(b, Expr::Lit(..)) && y[0] < mask.count_ones().into() => x[i] << y[0],
                        _ => return Err(UNSUPPORTED),
                    };
            }
            local.insert(dst.clone(), z);
        }
        let Terminator::Yield(items) = &region.term else {
            return Err(UNSUPPORTED);
        };
        let [(_, e)] = items.as_slice() else {
            return Err(UNSUPPORTED);
        };
        let result = basis.value(e, &local)?;
        if *common.get_or_insert(result) != result {
            return Err(INVALID);
        }
    }
    let form = common.ok_or(INVALID)?;
    let witness = form[..=basis.names.len()]
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    if cert != format!("affine1:{prefix}:{}:{witness}", branches.len()) {
        return Err(INVALID);
    }
    Ok(())
}
