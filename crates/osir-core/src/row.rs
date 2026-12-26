use crate::*;

/// A void kernel with two read-only f32 slices, one output and optionally a
/// separate row width. Only accept one pure parallel loop with a single
/// reassociable inner sum. Strict reductions and external calls are excluded.
/// Returns whether the row width is an explicit parameter.
pub fn row_kernel(m: &Module, f: &FnDecl) -> Option<bool> {
    row_shape(m, f).map(|s| s.explicit)
}

/// Ejes de las formas `dim × filas` de una función de filas ([`row_kernel`]): los
/// valores que las nombran dentro de la función, para leer su volumetría.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowShape {
    /// `dim` es un parámetro `u64` propio (si no, es `slice.len` de la primera entrada).
    pub explicit: bool,
    /// Valor que da `dim`: el `%k` del `fold 0..%k` de cada fila.
    pub dim: String,
    /// Salida que escribe el bucle de filas: tiene una posición por fila.
    pub out: String,
    /// Valores ligados a `slice.len` de la salida, es decir, al número de filas.
    pub rows: Vec<String>,
}

/// Como [`row_kernel`], pero con los valores que nombran cada eje de la forma.
pub fn row_shape(m: &Module, f: &FnDecl) -> Option<RowShape> {
    let params: Vec<_> = f.params.iter().filter(|(_, ty)| !ty.is_linear()).collect();
    if !(3..=4).contains(&params.len()) || f.returns.iter().any(|(_, t)| !t.is_linear()) {
        return None;
    }
    for (p, mode) in params
        .iter()
        .zip([CapMode::Shr, CapMode::Shr, CapMode::Mut])
    {
        if !matches!(&p.1, TypeExpr::Slice { cap, elem, .. }
            if *cap == mode && matches!(**elem, TypeExpr::Float { width: FloatWidth::F32, .. }))
        {
            return None;
        }
    }
    let explicit = params.len() == 4;
    if explicit && params[3].1 != TypeExpr::u64_wrap() {
        return None;
    }
    let mut dim = explicit.then(|| params[3].0.clone());
    // El `%k` del `fold` aceptado (un `slice.len` posterior cambiaría `dim`).
    let mut fold_dim: Option<String> = None;
    let mut rows = Vec::new();
    for &id in &m.region(f.body).nodes {
        let node = m.node(id);
        match &node.kind {
            NodeKind::SliceLen {
                slice: Expr::Var(x),
            } => {
                if !explicit && *x == params[0].0 {
                    dim = node.bindings.first().cloned();
                }
                if *x == params[2].0 {
                    rows.extend(node.bindings.first().cloned());
                }
            }
            NodeKind::ParFor {
                out_slice: Expr::Var(y),
                body,
                ..
            } if *y == params[2].0 && fold_dim.is_none() => {
                for &n in &m.region(*body).nodes {
                    match &m.node(n).kind {
                        NodeKind::Fold {
                            op: ReduceOp::Add,
                            start: Expr::Lit(Literal::UInt(0), _),
                            end: Expr::Var(d),
                            acc_ty:
                                TypeExpr::Float {
                                    width: FloatWidth::F32,
                                    sem: FloatSem::Reassoc { .. },
                                },
                            body: inner,
                            ..
                        } if fold_dim.is_none() && dim.as_ref() == Some(d) => {
                            if !m
                                .region(*inner)
                                .nodes
                                .iter()
                                .all(|&i| scalar(&m.node(i).kind))
                            {
                                return None;
                            }
                            fold_dim = Some(d.clone());
                        }
                        op if scalar(op) => {}
                        _ => return None,
                    }
                }
                fold_dim.as_ref()?;
            }
            _ => return None,
        }
    }
    Some(RowShape {
        explicit,
        dim: fold_dim?,
        out: params[2].0.clone(),
        rows,
    })
}

fn scalar(k: &NodeKind) -> bool {
    matches!(
        k,
        NodeKind::PrimOp { .. } | NodeKind::Cast { .. } | NodeKind::Const { .. }
    )
}
