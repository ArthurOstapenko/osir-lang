//! Decisión compartida por LLVM, Metal y los generadores de ABI.
use osir_core::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Generic,
    BatchDotF32,
}

pub(super) fn select(m: &Module, f: &FnDecl) -> Kernel {
    // `evaluate_orders` ya no tiene plantilla: la suya mezclaba bloques rápidos y de
    // fallback, lo que CHUNK-ABORT prohíbe (spec §4.1; medido en docs/07 §5.10).
    if batch_wrapper(m, f) {
        Kernel::BatchDotF32
    } else {
        Kernel::Generic
    }
}

// La ABI compacta sustituye las tres longitudes por m y dim. Solo se puede
// utilizar si m es exactamente len(scores) y el wrapper no hace nada más.
fn batch_wrapper(m: &Module, f: &FnDecl) -> bool {
    let reg = m.region(f.body);
    let [len, call] = reg.nodes.as_slice() else {
        return false;
    };
    let len = m.node(*len);
    let call = m.node(*call);
    let NodeKind::Call {
        callee,
        region_args,
        args,
        ..
    } = &call.kind
    else {
        return false;
    };
    let [q, db, out, dim, sq, sd, so] = f.params.as_slice() else {
        return false;
    };
    let [n] = len.bindings.as_slice() else {
        return false;
    };
    let var = |s: &String| Expr::Var(s.clone());
    callee == BATCH_DOT_F32
        && region_args == &f.region_params
        && matches!(&len.kind, NodeKind::SliceLen { slice } if slice == &var(&out.0))
        && args
            == &[
                var(&q.0),
                var(&db.0),
                var(&out.0),
                var(&dim.0),
                var(n),
                var(&sq.0),
                var(&sd.0),
                var(&so.0),
            ]
        && call.bindings.len() == 3
        && reg.term == Terminator::Return(call.bindings.iter().map(var).collect())
        && f.returns.iter().map(|(_, t)| t).eq([&sq.1, &sd.1, &so.1])
}

/// Cada par consume el mismo buffer y exactamente el estado recién producido.
/// La adyacencia impide que una lectura u otro efecto observe la salida sin activar.
pub(super) fn dot_relu_pairs(m: &Module, f: &FnDecl) -> Vec<(NodeId, NodeId)> {
    let mut pairs = Vec::new();
    for pair in m.region(f.body).nodes.windows(2) {
        let dot = m.node(pair[0]);
        let relu = m.node(pair[1]);
        let NodeKind::Call {
            callee,
            args,
            region_args,
            ..
        } = &dot.kind
        else {
            continue;
        };
        if callee != BATCH_DOT_F32 || dot.bindings.len() != 3 || args.len() != 8 {
            continue;
        }
        let NodeKind::Call {
            callee,
            args: inputs,
            region_args: regions,
            ..
        } = &relu.kind
        else {
            continue;
        };
        if callee == RELU_F32
            && relu.bindings.len() == 1
            && matches!(regions.as_slice(), [r] if Some(r) == region_args.get(2))
            && matches!(inputs.as_slice(), [out, Expr::Var(state)]
                if out == &args[2] && state == &dot.bindings[2])
        {
            pairs.push((pair[0], pair[1]));
        }
    }
    pairs
}
