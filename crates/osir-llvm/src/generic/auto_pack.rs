//! Productores de bloques con longitud variable. Solo el prefijo y la copia
//! dependen de la posición de salida. La tabla se reinicia en cada vuelta.
//! El destino se reinicia o se demuestra que se escribe el prefijo publicado.
mod written;
use super::*;

fn uint(width: IntWidth) -> TypeExpr {
    TypeExpr::Int {
        signed: false,
        width,
        sem: IntSem::Wrap,
    }
}

fn var(x: &str) -> Expr {
    Expr::Var(x.into())
}

fn number(x: &Expr) -> Option<u64> {
    match x {
        Expr::Lit(Literal::UInt(n), Some(t)) if *t == TypeExpr::u64_wrap() => Some(*n),
        _ => None,
    }
}

fn yields(r: &Region, expected: &[Expr]) -> bool {
    matches!(&r.term, Terminator::Yield(items) if items.iter().map(|(_,e)|e).eq(expected))
}

fn result(n: &Node) -> Option<Expr> {
    let [v] = n.bindings.as_slice() else {
        return None;
    };
    Some(var(v))
}

fn op(n: &Node, name: &str, a: &Expr, b: &Expr) -> bool {
    matches!(&n.kind, NodeKind::PrimOp{name: p,args,sem} if p == name
        && (p == "u64.min" || *sem == Some(OpSem::Int(IntSem::Wrap)))
        && args.iter().eq([a,b]))
}

fn reset(m: &Module, n: &Node, buf: &Expr) -> bool {
    let NodeKind::ParFor { out_slice, body, .. } = &n.kind else {
        return false;
    };
    let r = m.region(*body);
    out_slice == buf
        && r.nodes.is_empty()
        && matches!(&r.term,
        Terminator::Yield(items) if matches!(items.as_slice(), [(_, Expr::Lit(Literal::UInt(0),_))]))
}

// El productor solo recibe una entrada compartida y dos regiones privadas.
// Verificar también los auxiliares: no admitir efectos externos, selección
// de variante, accesos atómicos ni llamadas indirectas.
fn local(m: &Module, id: RegionId, seen: &mut HashSet<RegionId>) -> bool {
    if !seen.insert(id) {
        return true;
    }
    m.region(id).nodes.iter().all(|&nid| {
        let k = &m.node(nid).kind;
        match k {
            NodeKind::Call { callee, .. } => m.find_function(callee).is_some_and(|f| local(m, f.body, seen)),
            NodeKind::PrimOp { .. }
            | NodeKind::Const { .. }
            | NodeKind::Cast { .. }
            | NodeKind::SliceLen { .. }
            | NodeKind::Load { .. }
            | NodeKind::Store { .. }
            | NodeKind::Gamma { .. }
            | NodeKind::ThetaWhile { .. } => child_regions(k).into_iter().all(|r| local(m, r, seen)),
            _ => false,
        }
    })
}

fn scratch(m: &Module, region: RegionId, node: &Node, elem: TypeExpr, uses: usize) -> Option<(Expr, u64)> {
    let NodeKind::RegionAlloc { len, elem_ty, .. } = &node.kind else {
        return None;
    };
    let [v, _] = node.bindings.as_slice() else {
        return None;
    };
    let n = number(len)?;
    let max_elems = if elem == TypeExpr::u64_wrap() { 1048576 } else { 8388608 };
    (elem_ty == &elem && (1..=max_elems).contains(&n) && count_var_uses(m, region).get(v) == Some(&uses))
        .then(|| (var(v), n))
}

fn slice<'a>(f: &'a FnDecl, b: &Body, e: &Expr, cap: CapMode, ty: TypeExpr) -> Option<(&'a str, String)> {
    let Expr::Var(v) = e else { return None };
    let V::Slice(s) = b.vals.get(v)? else {
        return None;
    };
    let Mem::Scalar(p) = &s.mem else { return None };
    let (_, TypeExpr::Slice { region, cap: c, elem }) = f.params.iter().find(|(n, _)| n == v)? else {
        return None;
    };
    (*c == cap && **elem == ty && s.atomic.is_none()).then(|| (region.as_str(), format!("ptr {p}, i64 {}", s.len)))
}

fn copy_loop(m: &Module, n: &Node, size: &Expr, buf: &Expr, pos: &Expr) -> Option<Expr> {
    let NodeKind::ThetaWhile { max, idx_var, body, .. } = &n.kind else {
        return None;
    };
    let r = m.region(*body);
    let [read, add, write] = r.nodes.as_slice() else {
        return None;
    };
    let read = m.node(*read);
    let add = m.node(*add);
    let write = m.node(*write);
    let NodeKind::Load { slice, index, .. } = &read.kind else {
        return None;
    };
    let [byte, token] = read.bindings.as_slice() else {
        return None;
    };
    let NodeKind::Store {
        slice: dst,
        index: at,
        value,
        ..
    } = &write.kind
    else {
        return None;
    };
    let k = var(idx_var);
    (max == size
        && slice == buf
        && index == &k
        && op(add, "u64.add", pos, &k)
        && *at == result(add)?
        && *value == var(byte)
        && yields(
            r,
            &[
                Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool)),
                var(token),
                result(write)?,
            ],
        ))
    .then(|| dst.clone())
}

impl Em<'_> {
    pub(super) fn can_pack(&self) -> bool {
        self.plan.auto_scan
            || (self.plan.auto_gemm && self.plan.storage.compressed_bytes > 0)
    }

    // Both verified producers and fused spans use the same private representation.
    pub(super) fn pack_call(&mut self, args: String, written: bool) -> String {
        let policy = self.plan.storage;
        let mode = (u32::from(written) << 30)
            | u32::from(policy.layout)
            | (u32::from(policy.compress) << 1)
            | (policy.compressed_bytes << 2)
            | (u32::from(policy.compressed_bytes != 0 && !policy.compressed_with_input) << 29);
        let signature = "ptr, i64, ptr, i64, ptr, i64, i64, i64, i64, i64, i64, i64, ptr";
        if mode == 0 {
            self.decl(format!("declare i64 @osir_rt_pack({signature})"));
            format!("call i64 @osir_rt_pack({args})")
        } else {
            self.decl(format!("declare i64 @osir_rt_pack_auto({signature}, i32)"));
            format!("call i64 @osir_rt_pack_auto({args}, i32 {mode})")
        }
    }

    pub(super) fn pack_blocks(
        &self,
        b: &Body,
        region: RegionId,
        tmp: &Node,
        work: NodeId,
        outer: NodeId,
    ) -> Option<(String, bool)> {
        let m = self.module;
        let f = m.find_function(&self.fname)?;
        let NodeKind::ThetaWhile {
            max,
            inits,
            idx_var,
            acc_vars,
            body,
        } = &m.node(outer).kind
        else {
            return None;
        };
        let [pos, _, _, _, _, _] = acc_vars.as_slice() else {
            return None;
        };
        let pos = var(pos);
        let Expr::Var(count) = max else { return None };
        let V::S(count, count_ty) = b.vals.get(count)? else {
            return None;
        };
        if inits.len() != 6
            || *count_ty != TypeExpr::u64_wrap()
            || number(inits.first()?)? != 0
            || !inits[1..4]
                .iter()
                .all(|e| matches!(e, Expr::Var(v) if matches!(b.vals.get(v),Some(V::Tok))))
            || inits[4] != var(tmp.bindings.get(1)?)
            || inits[5] != var(m.node(work).bindings.get(1)?)
        {
            return None;
        }
        let r = m.region(*body);
        let [
            offset,
            split,
            left,
            len,
            part,
            clear,
            zero @ ..,
            call,
            join,
            restore,
            index,
            copy,
            advance,
        ] = r.nodes.as_slice()
        else {
            return None;
        };
        if zero.len() > 1 { return None; }
        let (buf, stride) = scratch(m, region, tmp, uint(IntWidth::W8), 2 + zero.len())?;
        // Tabla de enteros sin signo de 16, 32 o 64 bits; el runtime la reserva y la pone a cero.
        let (table, entries, entry_bytes) = [(IntWidth::W64, 8), (IntWidth::W32, 4), (IntWidth::W16, 2)]
            .into_iter()
            .find_map(|(w, bytes)| scratch(m, region, m.node(work), uint(w), 2).map(|(t, e)| (t, e, bytes)))?;
        let j = var(idx_var);
        let offset = m.node(*offset);
        let split = m.node(*split);
        let NodeKind::RegionSplit { slice: src, at, .. } = &split.kind else {
            return None;
        };
        let [_, tail, _, _] = split.bindings.as_slice() else {
            return None;
        };
        let left = m.node(*left);
        let len = m.node(*len);
        let part = m.node(*part);
        let [piece, _, _, _] = part.bindings.as_slice() else {
            return None;
        };
        // The clipped length determines the stride. A wrap shift proves the
        // same offset only for the exact power of two, with the same index.
        let NodeKind::PrimOp { args, .. } = &len.kind else { return None };
        let width = args.get(1)?;
        let block = number(width)?;
        let scaled = op(offset, "u64.mul", &j, width)
            || (block.is_power_of_two()
                && op(offset, "u64.shl", &j, &Expr::Lit(
                    Literal::UInt(block.trailing_zeros().into()), Some(TypeExpr::u64_wrap()),
                )));
        if !(1..=u32::MAX as u64).contains(&block)
            || !scaled
            || *at != result(offset)?
            || !matches!(&left.kind,NodeKind::SliceLen{slice} if *slice==var(tail))
            || !op(len, "u64.min", &result(left)?, width)
            || !matches!(&part.kind,NodeKind::RegionSplit{slice,at,..} if *slice==var(tail) && *at==result(len)?)
            || !reset(m, m.node(*clear), &table)
            || zero.first().is_some_and(|id| !reset(m, m.node(*id), &buf))
            || !matches!(m.node(*join).kind, NodeKind::RegionJoin { .. })
            || !matches!(m.node(*restore).kind, NodeKind::RegionJoin { .. })
        {
            return None;
        }
        let call = m.node(*call);
        let NodeKind::Call { callee, args, .. } = &call.kind else {
            return None;
        };
        let [size, table_done, _] = call.bindings.as_slice() else {
            return None;
        };
        let size = var(size);
        let producer = m.find_function(callee)?;
        let [
            (_, TypeExpr::Slice { cap: CapMode::Shr, .. }),
            (_, TypeExpr::Slice { cap: CapMode::Mut, .. }),
            (_, TypeExpr::Slice { cap: CapMode::Mut, .. }),
            (_, TypeExpr::StateToken(_)),
            (_, TypeExpr::StateToken(_)),
        ] = producer.params.as_slice()
        else {
            return None;
        };
        if args[..3] != [var(piece), table, buf.clone()]
            || !matches!(producer.returns.as_slice(), [(_, t), (_,TypeExpr::StateToken(_)), (_,TypeExpr::StateToken(_))] if *t == TypeExpr::u64_wrap())
            || !local(m, producer.body, &mut HashSet::new())
        {
            return None;
        }
        let initialized = zero.is_empty();
        if initialized && !written::prefix(m, producer) {
            // Si el destino depende de vueltas anteriores hay que ejecutar
            // el bucle original en orden, no repartir bloques independientes.
            return None;
        }
        let idx = m.node(*index);
        let NodeKind::Store {
            slice: starts,
            index,
            value,
            ..
        } = &idx.kind
        else {
            return None;
        };
        let copy = m.node(*copy);
        let [read, written] = copy.bindings.as_slice() else {
            return None;
        };
        let dst = copy_loop(m, copy, &size, &buf, &pos)?;
        let advance = m.node(*advance);
        if *index != j
            || *value != pos
            || !op(advance, "u64.add", &pos, &size)
            || !yields(
                r,
                &[
                    Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool)),
                    result(advance)?,
                    result(m.node(*restore))?,
                    result(idx)?,
                    var(written),
                    var(read),
                    var(table_done),
                ],
            )
        {
            return None;
        }
        let (a, src) = slice(f, b, src, CapMode::Shr, uint(IntWidth::W8))?;
        let (d, dst) = slice(f, b, &dst, CapMode::Mut, uint(IntWidth::W8))?;
        let (s, starts) = slice(f, b, starts, CapMode::Mut, TypeExpr::u64_wrap())?;
        let facts = RegionFacts::from_where(&f.where_clauses);
        if !facts.is_disjoint(a, d) || !facts.is_disjoint(a, s) || !facts.is_disjoint(d, s) {
            return None;
        }
        Some((format!(
            "{src}, {starts}, {dst}, i64 {count}, i64 {block}, i64 {entries}, i64 {entry_bytes}, i64 {stride}, i64 {}, ptr @{callee}",
            self.plan.cpu_threads
        ), initialized))
    }
}
