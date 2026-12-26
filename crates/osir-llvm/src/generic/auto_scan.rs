//! Análisis de dependencias de theta_seq. La composición de funciones afines
//! sobre enteros modulares sigue siendo afín, incluso si cambia el coeficiente
//! en cada iteración. El runtime resume cada bloque y propaga su estado inicial.
use super::*;

// ABI de osir_rt_scan. La identidad también es una traslación de cero.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    Independent = 0,
    Translation = 1,
    Reset = 2,
    Affine = 3,
    Identity = 4,
}

pub(super) struct Scan {
    pub kind: Form,
    pub replay: bool,
    pub sum_input: Option<String>,
}

fn form(e: &Expr, forms: &HashMap<String, Form>) -> Option<Form> {
    match e {
        Expr::Var(v) => Some(*forms.get(v).unwrap_or(&Form::Independent)),
        Expr::Lit(..) => Some(Form::Independent),
        // Nunca especular con un índice que dependa de la semilla.
        Expr::Index(..) | Expr::Field(..) => {
            let mut vars = Vec::new();
            collect_expr_vars(e, &mut vars);
            vars.iter().all(|v| !forms.contains_key(v)).then_some(Form::Independent)
        }
    }
}

fn classify(module: &Module, lp: &LoopParts) -> Option<Scan> {
    use Form::*;
    let reg = module.region(lp.body);
    let mut forms = HashMap::from([(lp.acc_var.clone()?, Identity)]);
    for &id in &reg.nodes {
        let node = module.node(id);
        let [dst] = node.bindings.as_slice() else { return None };
        let f = match &node.kind {
            NodeKind::Const { .. } => Independent,
            NodeKind::PrimOp { name, sem, args } => {
                let ops = args.iter().map(|e| form(e, &forms)).collect::<Option<Vec<_>>>()?;
                if ops.iter().all(|x| *x == Independent) {
                    Independent
                } else if name == "select" {
                    match ops.as_slice() {
                        [Independent, Identity, Identity] => Identity,
                        [
                            Independent,
                            Independent | Reset | Identity,
                            Independent | Reset | Identity,
                        ] => Reset,
                        [Independent, Translation | Identity, Translation | Identity] => Translation,
                        [Independent, _, _] => Affine,
                        _ => return None,
                    }
                } else if matches!(sem, Some(OpSem::Int(IntSem::Wrap))) {
                    match (name.split_once('.')?.1, ops.as_slice()) {
                        ("add" | "sub", [Identity | Translation, Independent])
                        | ("add", [Independent, Identity | Translation]) => Translation,
                        ("add" | "sub", [_, _]) | ("mul", [Independent, _] | [_, Independent]) => Affine,
                        _ => return None,
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        forms.remove(dst);
        if f != Independent {
            forms.insert(dst.clone(), f);
        }
    }
    let Terminator::Yield(items) = &reg.term else {
        return None;
    };
    let [(_, write), (_, next)] = items.as_slice() else {
        return None;
    };
    let kind = match form(next, &forms)? {
        Identity => Translation,
        other => other,
    };
    Some(Scan {
        kind,
        replay: form(write, &forms)? != Independent,
        sum_input: None,
    })
}

// Solo un paso a' = a + x, con salida a o a'. Sin operaciones
// adicionales que puedan atrapar o depender del estado del bloque.
fn prefix_sum(module: &Module, lp: &LoopParts) -> bool {
    let reg = module.region(lp.body);
    let ([id], Some(a), Some(x), Terminator::Yield(items)) =
        (reg.nodes.as_slice(), &lp.acc_var, &lp.elem_var, &reg.term)
    else {
        return false;
    };
    let node = module.node(*id);
    let NodeKind::PrimOp {
        name,
        args,
        sem: Some(OpSem::Int(IntSem::Wrap)),
    } = &node.kind
    else {
        return false;
    };
    let ([Expr::Var(l), Expr::Var(r)], [sum], [(_, Expr::Var(write)), (_, Expr::Var(next))]) =
        (args.as_slice(), node.bindings.as_slice(), items.as_slice())
    else {
        return false;
    };
    name.ends_with(".add")
        && ((l == a && r == x) || (r == a && l == x))
        && next == sum
        && (write == a || write == sum)
}

impl Em<'_> {
    pub(super) fn try_auto_scan(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        input: &str,
        output: &str,
    ) -> LResult<Option<V>> {
        // El verificador exige E207 para lecturas indexadas, pero theta_seq
        // admite entrada implícita solapada. Exigir la misma prueba que par_map.
        let Some(f) = self.module.find_function(&self.fname) else {
            return Ok(None);
        };
        if !RegionFacts::from_where(&f.where_clauses).is_disjoint(input, output) {
            return Ok(None);
        }
        let (Some(src @ Expr::Var(_)), Expr::Var(_), Some(init @ (Expr::Var(_) | Expr::Lit(..)))) =
            (&lp.in_slice, &lp.out_slice, &lp.init)
        else {
            return Ok(None);
        };
        let Some(mut scan) = classify(self.module, lp) else {
            return Ok(None);
        };
        let src = self.slice_of(b, src)?;
        let dst = self.slice_of(b, &lp.out_slice)?;
        if src.atomic.is_some()
            || dst.atomic.is_some()
            || !matches!(src.mem, Mem::Scalar(_))
            || !matches!(dst.mem, Mem::Scalar(_))
            || count_var_uses(self.module, lp.body)
                .keys()
                .any(|v| matches!(b.vals.get(v), Some(V::Slice(s)) if s.atomic.is_some()))
        {
            return Ok(None);
        }
        let (r, ty) = self.eval_scalar(b, init, None)?;
        if !matches!(
            ty,
            TypeExpr::Int {
                sem: IntSem::Wrap,
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32 | IntWidth::W64,
                ..
            }
        ) {
            return Ok(None);
        }
        if scan.kind == Form::Translation
            && scan.replay
            && ty == src.elem
            && ty == dst.elem
            && prefix_sum(self.module, lp)
            && let Mem::Scalar(ptr) = &src.mem
        {
            scan.sum_input = Some(ptr.clone());
        }
        let seeds = self.tmp("seeds");
        let lt = self.lty(&ty)?;
        let _ = writeln!(b.entry_allocas, "  {seeds} = alloca [{MAX_PARTS} x {lt}]");
        let kernel = Kernel::Scan(lp.clone(), scan);
        let init = Some((r, ty, ReduceOp::Add));
        Ok(self
            .outline_full(b, kernel, &src.len, init, Some("16384".into()), Some(seeds))?
            .and_then(|(v, _)| v))
    }
}
