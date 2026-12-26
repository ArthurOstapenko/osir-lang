//! Los bytes de un mismo entero escritos uno detrás de otro en posiciones seguidas.
//!
//! Core no tiene una escritura de 8 bytes en un slice de bytes: son ocho `store`. LLVM suele
//! juntarlos, pero deja de hacerlo en cuanto hay otra escritura de un byte al lado. Aquí salen
//! ya como una sola, sin alinear.
use super::*;
use osir_core::facts::child_regions;

/// Lo que le toca a cada `store` de un grupo.
#[derive(Clone)]
pub(super) enum WideStore {
    /// El primero comprueba el límite y escribe los `bytes` bajos de `value`.
    Whole { value: Expr, ty: TypeExpr, bytes: u64 },
    /// Ya lo ha escrito el primero.
    Done,
}

/// Grupos de 2, 4 u 8 `store` seguidos, cada uno con el testigo del anterior, que ponen los bytes
/// `0..n` de `out[0..n)` en ese orden de la máquina. El primero tiene que ser el del último byte:
/// así, si no caben, se atrapa antes de escribir ninguno, igual que uno a uno.
pub(super) fn wide_stores(m: &Module, body: RegionId) -> HashMap<NodeId, WideStore> {
    let mut found = HashMap::new();
    let mut pending = vec![body];
    while let Some(rid) = pending.pop() {
        let nodes = &m.region(rid).nodes;
        let defs: HashMap<&str, &NodeKind> =
            nodes.iter().map(|&n| m.node(n)).filter_map(|n| Some((n.bindings.first()?.as_str(), &n.kind))).collect();
        let mut i = 0;
        while i < nodes.len() {
            pending.extend(child_regions(&m.node(nodes[i]).kind));
            let run = [8, 4, 2].into_iter().find_map(|n| Some((n, whole(m, nodes.get(i..i + n)?, &defs)?)));
            let Some((n, w)) = run else {
                i += 1;
                continue;
            };
            found.insert(nodes[i], w);
            found.extend(nodes[i + 1..i + n].iter().map(|&k| (k, WideStore::Done)));
            i += n;
        }
    }
    found
}

fn whole(m: &Module, run: &[NodeId], defs: &HashMap<&str, &NodeKind>) -> Option<WideStore> {
    let n = run.len() as u64;
    let mut seen = 0u64;
    let mut whole: Option<(&Expr, &Expr, u64)> = None;
    let mut token: Option<&str> = None;
    for &id in run {
        let node = m.node(id);
        let NodeKind::Store { slice, index: Expr::Lit(Literal::UInt(k), _), value: Expr::Var(byte), state, .. } = &node.kind else { return None };
        if *k >= n || seen >> k & 1 == 1 || (seen == 0 && *k != n - 1) {
            return None;
        }
        if token.is_some_and(|t| !matches!(state, Expr::Var(s) if s == t)) {
            return None;
        }
        let NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap }, value: part } = defs.get(byte.as_str())? else {
            return None;
        };
        // El byte `k` es `v >> 8·k`. El primero que se mira nunca es el 0, así que da el ancho.
        let (value, bits) = match part {
            Expr::Var(p) if *k > 0 => match defs.get(p.as_str())? {
                NodeKind::PrimOp { name, args, .. } => match (name.as_str(), args.as_slice()) {
                    ("u16.shr" | "u32.shr" | "u64.shr", [v, Expr::Lit(Literal::UInt(by), _)]) if *by == 8 * k => (v, name[1..3].parse().ok()?),
                    _ => return None,
                },
                _ => return None,
            },
            v @ Expr::Var(_) => (v, whole?.2),
            _ => return None,
        };
        match whole {
            None if 8 * n <= bits => whole = Some((slice, value, bits)),
            Some(w) if w == (slice, value, bits) => {}
            _ => return None,
        }
        seen |= 1 << k;
        token = Some(node.bindings.first()?);
    }
    let (_, value, bits) = whole?;
    let width = match bits {
        16 => IntWidth::W16,
        32 => IntWidth::W32,
        _ => IntWidth::W64,
    };
    Some(WideStore::Whole { value: value.clone(), ty: TypeExpr::Int { signed: false, width, sem: IntSem::Wrap }, bytes: n })
}

impl Em<'_> {
    /// `None` si este `store` va por su cuenta.
    pub(super) fn wide_store(&mut self, b: &mut Body, slice: &Expr) -> LResult<Option<Vec<V>>> {
        let Some(w) = self.cur_node.and_then(|n| self.wide.get(&n)).cloned() else { return Ok(None) };
        let sv = self.slice_of(b, slice)?;
        let Mem::Scalar(p) = &sv.mem else { return Ok(None) };
        if sv.atomic.is_some() || b.position_cache.is_some() || b.defer.is_some() || b.spec.is_some() {
            return Ok(None);
        }
        let WideStore::Whole { value, ty, bytes } = w else { return Ok(Some(vec![V::Tok])) };
        self.check_bounds(b, &sv, &(bytes - 1).to_string());
        let (mut v, vty) = self.eval_scalar(b, &value, Some(&ty))?;
        let (from, to) = (self.lty(&vty)?, format!("i{}", 8 * bytes));
        if from != to {
            let t = self.tmp("wst");
            emit(b, format!("{t} = trunc {from} {v} to {to}"));
            v = t;
        }
        emit(b, format!("store {to} {v}, ptr {p}, align 1"));
        Ok(Some(vec![V::Tok]))
    }
}
