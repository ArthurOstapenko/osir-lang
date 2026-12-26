//! Two independent transformations of dense par_for loops. Both work on
//! the worker's own half-open interval, including partial first/last rows.
use super::*;

// Short rows can be specialized by the exact-shape dispatcher. Do not
// expand their IR past its inline budget (graph_shapes::split_rows).
const WIDE: u64 = 65;

impl Em<'_> {
    fn row_value(&mut self, b: &mut Body, inst: impl AsRef<str>) -> String {
        let v = self.tmp("row");
        emit(b, format!("{v} = {}", inst.as_ref()));
        v
    }

    fn row_min(&mut self, b: &mut Body, a: &str, c: &str) -> String {
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.row_value(b, format!("call i64 @llvm.umin.i64(i64 {a}, i64 {c})"))
    }

    // Restrict splitting to the leading division/remainder pair. In
    // particular, a zero divisor must trap only on a nonempty interval.
    pub(super) fn emit_segments(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        out: &SliceV,
        lo: &str,
        hi: &str,
    ) -> LResult<bool> {
        if !matches!(out.mem, Mem::Scalar(_)) || out.atomic.is_some() {
            return Ok(false);
        }
        let reg = self.module.region(lp.body);
        let mut ops = Vec::new();
        let mut divisor = None;
        for &id in reg.nodes.iter().take(2) {
            let n = self.module.node(id);
            let NodeKind::PrimOp { name, args, .. } = &n.kind else {
                break;
            };
            let [Expr::Var(i), d] = args.as_slice() else {
                break;
            };
            if !matches!(name.as_str(), "u64.div" | "u64.rem")
                || i != &lp.idx_var
                || divisor.is_some_and(|v| v != d)
            {
                break;
            }
            match d {
                Expr::Lit(Literal::UInt(WIDE..), _) => (),
                Expr::Var(v)
                    if v != i
                        && matches!(
                            b.vals.get(v),
                            Some(V::S(
                                _,
                                TypeExpr::Int {
                                    width: IntWidth::W64,
                                    signed: false,
                                    ..
                                }
                            ))
                        ) => {}
                _ => break,
            }
            divisor = Some(d);
            ops.push((id, n.bindings[0].clone(), name == "u64.rem"));
        }
        let Some(divisor) = divisor else {
            return Ok(false);
        };
        let mut bounds = Vec::new();
        for (_, name, rem) in &ops {
            for (s, kind) in self.hoist_candidates(b, lp.body, name, lo, false) {
                if matches!(kind, Hoist::Iv) {
                    bounds.push((s, *rem));
                }
            }
        }
        // An isolated division by a constant is already cheap. Split
        // dynamic matrices for nested coordinates and for the common
        // flattened remainder i - (i / width) * width. LLVM can then
        // eliminate the row base from that subtraction.
        if bounds.is_empty() && !reg.nodes.iter().any(|&id| {
            matches!(&self.module.node(id).kind, NodeKind::PrimOp {name,args,..}
            if (name == "u64.div" || (name == "u64.mul" && matches!(divisor, Expr::Var(_))))
                && matches!(args.as_slice(), [Expr::Var(q), d] if d == divisor && ops.iter().any(|(_,v,rem)| !rem && q == v)))
        }) {
            return Ok(false);
        }
        let width = self.index_reg(b, divisor)?;
        let done = self.lbl("rows_done");
        let start = self.lbl("rows_start");
        let empty = self.row_value(b, format!("icmp uge i64 {lo}, {hi}"));
        emit(b, format!("br i1 {empty}, label %{done}, label %{start}"));
        block(b, &start);
        let nz = self.row_value(b, format!("icmp ne i64 {width}, 0"));
        self.trap_unless(b, &nz);
        let first = self.row_value(b, format!("udiv i64 {lo}, {width}"));
        let last = self.row_value(b, format!("sub nuw i64 {hi}, 1"));
        let q = self.row_value(b, format!("udiv i64 {last}, {width}"));
        let end = self.row_value(b, format!("add nuw i64 {q}, 1"));
        let outer = self.loop_begin(b, &first, &end, "i64", false, &[], &[], lp.body);
        let row = &outer.iv;
        let base = self.row_value(b, format!("mul nuw i64 {row}, {width}"));
        let offset = self.row_value(b, format!("sub i64 {lo}, {base}"));
        let is_first = self.row_value(b, format!("icmp eq i64 {row}, {first}"));
        let col0 = self.row_value(b, format!("select i1 {is_first}, i64 {offset}, i64 0"));
        let left = self.row_value(b, format!("sub nuw i64 {hi}, {base}"));
        let cols = self.row_min(b, &left, &width);
        let mut safe = cols.clone();
        for (s, rem) in &bounds {
            if *rem {
                safe = self.row_min(b, &safe, &s.len);
            } else {
                let ok = self.row_value(b, format!("icmp ult i64 {row}, {}", s.len));
                self.trap_unless(b, &ok);
            }
        }
        // A flat read at row*width+col is valid through length-base.
        // Cut the last row short before trapping, preserving its valid prefix.
        let mut flat = Vec::new();
        for (s, kind) in self.hoist_candidates(b, lp.body, &lp.idx_var, lo, false) {
            if matches!(kind, Hoist::Iv) {
                self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
                let room = self.row_value(
                    b,
                    format!("call i64 @llvm.usub.sat.i64(i64 {}, i64 {base})", s.len),
                );
                safe = self.row_min(b, &safe, &room);
                flat.push(s.name.clone());
            }
        }
        let inner = self.loop_begin(b, &col0, &safe, "i64", false, &[], &[], lp.body);
        let iv = self.row_value(b, format!("add nuw i64 {base}, {}", inner.iv));
        for name in flat {
            b.proven.insert((name, iv.clone()));
        }
        for (id, _, rem) in &ops {
            let value = if *rem { &inner.iv } else { row };
            b.fixed
                .insert(*id, V::S(value.clone(), TypeExpr::u64_wrap()));
        }
        for (s, rem) in bounds {
            b.proven.insert((
                s.name.clone(),
                if rem { inner.iv.clone() } else { row.clone() },
            ));
        }
        b.vals
            .insert(lp.idx_var.clone(), V::S(iv.clone(), TypeExpr::u64_wrap()));
        b.depth += 1;
        let vals = self.gen_region(b, lp.body)?;
        b.depth -= 1;
        for (id, _, _) in ops {
            b.fixed.remove(&id);
        }
        let Some(V::S(w, t)) = vals.iter().find(|v| !matches!(v, V::Tok)) else {
            return Err(self.err("expected a scalar row result"));
        };
        self.store_at(b, out, &iv, w, t, self.nt == Some(true))?;
        self.loop_end(b, inner, &[]);
        if safe != cols {
            let ok = self.row_value(b, format!("icmp eq i64 {safe}, {cols}"));
            self.trap_unless(b, &ok);
        }
        self.loop_end(b, outer, &[]);
        emit(b, format!("br label %{done}"));
        block(b, &done);
        self.chosen.push(Strategy::RowSegments);
        Ok(true)
    }
}

// Require every potentially trapping access to be at base + j or row.
// No scatter, calls, integer division, side effects or dependent folds.
fn row_reads(
    m: &Module,
    rid: RegionId,
    skip: usize,
    reads: &mut Vec<(String, String)>,
) -> bool {
    let reg = m.region(rid);
    let mut valid = true;
    let mut check = |e: &Expr| match e {
        Expr::Index(s, i) => match (&**s, &**i) {
            (Expr::Var(s), Expr::Var(i)) => reads.push((s.clone(), i.clone())),
            _ => valid = false,
        },
        Expr::Field(..) => valid = false,
        _ => (),
    };
    for &id in &reg.nodes[skip..] {
        let kind = &m.node(id).kind;
        match kind {
            NodeKind::PrimOp { name, .. } if name.starts_with("f32.") => (),
            NodeKind::Cast {
                target_ty: TypeExpr::Float { .. },
                ..
            } => (),
            _ => return false,
        }
        for_each_expr_in_kind(kind, &mut check);
    }
    for e in terminator_exprs(&reg.term) {
        check(e);
    }
    valid
}

impl Em<'_> {
    pub(super) fn emit_row_folds(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        out: &SliceV,
        lo: &str,
        hi: &str,
    ) -> LResult<Option<String>> {
        let reg = self.module.region(lp.body);
        let &[base, fold, ..] = reg.nodes.as_slice() else {
            return Ok(None);
        };
        let mul = self.module.node(base);
        let NodeKind::PrimOp { name, args, .. } = &mul.kind else {
            return Ok(None);
        };
        let [
            Expr::Var(i),
            Expr::Lit(Literal::UInt(width @ WIDE..=65536), _),
        ] = args.as_slice()
        else {
            return Ok(None);
        };
        if name != "u64.mul"
            || i != &lp.idx_var
            || out.atomic.is_some()
            // Eight reads precede the first store. Never use a potentially
            // aliased output or a kernel already specialized for one row.
            || !matches!(&lp.out_slice, Expr::Var(v) if self.local_allocs.contains(v)
                || self.plan.param_attrs.get(v).is_some_and(|a| a.noalias))
            || self.module.schedules.get(&self.fname)
                .and_then(|s| s.graph_rows).is_some_and(|r| r.single_row)
            || !matches!(out.mem, Mem::Scalar(_))
        {
            return Ok(None);
        }
        let NodeKind::Fold {
            op,
            acc_ty,
            start: Expr::Lit(Literal::UInt(first @ 0..=1), _),
            end: Expr::Lit(Literal::UInt(k), _),
            init,
            idx_var,
            body,
            ..
        } = &self.module.node(fold).kind
        else {
            return Ok(None);
        };
        // `min` y `max` no redondean: se reparten dentro de la fila, sin juntar ocho lecturas
        // sueltas por registro.
        if matches!(op, ReduceOp::Min | ReduceOp::Max)
            || k != width
            || !matches!(
                acc_ty,
                TypeExpr::Float {
                    width: FloatWidth::F32,
                    sem: FloatSem::Ieee754
                }
            )
            || *acc_ty != out.elem
        {
            return Ok(None);
        }
        let inner = self.module.region(*body);
        let Some(&add) = inner.nodes.first() else {
            return Ok(None);
        };
        let plus = self.module.node(add);
        let NodeKind::PrimOp { name, args, .. } = &plus.kind else {
            return Ok(None);
        };
        let [Expr::Var(lhs), Expr::Var(rhs)] = args.as_slice() else {
            return Ok(None);
        };
        if name != "u64.add"
            || lhs != &mul.bindings[0]
            || rhs != idx_var
            || reg.nodes.len() > 10
            || inner.nodes.len() > 5
        {
            return Ok(None);
        }
        let mut reads = Vec::new();
        if !row_reads(self.module, *body, 1, &mut reads) || reads.is_empty() {
            return Ok(None);
        }
        let mut inputs = Vec::new();
        for (s, index) in &reads {
            let Some(V::Slice(sv)) = b.vals.get(s) else {
                return Ok(None);
            };
            if sv.atomic.is_some() || !matches!(sv.mem, Mem::Scalar(_)) || sv.elem != *acc_ty {
                return Ok(None);
            }
            let by_row = index == &lp.idx_var;
            if !by_row && index != &plus.bindings[0] {
                return Ok(None);
            }
            inputs.push((sv.clone(), by_row));
        }
        // The leading multiplication must be bounded by a full matrix
        // access. A fold reading only one scalar per row proves no such bound.
        if inputs.iter().all(|(_, by_row)| *by_row) {
            return Ok(None);
        }
        let mut post = Vec::new();
        if !row_reads(self.module, lp.body, 2, &mut post) || !post.is_empty() {
            return Ok(None);
        }
        match init {
            Expr::Lit(..) => (),
            Expr::Index(s, i) if matches!((&**s,&**i),(Expr::Var(s),Expr::Var(v)) if v==lhs && reads.iter().any(|(x,j)| x==s && j==&plus.bindings[0])) => {}
            _ => return Ok(None),
        }
        // Bound both the eight-row groups and the scalar remainder by
        // the number of complete rows in every input.
        let mut limit = hi.to_owned();
        for (sv, by_row) in &inputs {
            let n = if *by_row {
                sv.len.clone()
            } else {
                self.row_value(b, format!("udiv i64 {}, {width}", sv.len))
            };
            limit = self.row_min(b, &limit, &n);
        }
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        // A complete scalar row in the tail has the very same proof.
        // Keep the original loop at the first unproven row.
        let mut lo = lo.to_owned();
        for lanes in [8, 1] {
            let n = self.row_value(
                b,
                format!("call i64 @llvm.usub.sat.i64(i64 {limit}, i64 {lo})"),
            );
            let blocks = self.row_value(b, format!("udiv i64 {n}, {lanes}"));
            let save = b.vals.clone();
            let outer = self.loop_begin(b, "0", &blocks, "i64", false, &[], &[], lp.body);
            let first_row = self.row_value(b, format!("mul nuw i64 {}, {lanes}", outer.iv));
            let first_row = self.row_value(b, format!("add nuw i64 {lo}, {first_row}"));
            let mut rows = Vec::new();
            let mut inits = Vec::new();
            for lane in 0..lanes {
                let r = self.row_value(b, format!("add nuw i64 {first_row}, {lane}"));
                let start = self.row_value(b, format!("mul nuw i64 {r}, {width}"));
                for (s, by_row) in &inputs {
                    b.proven.insert((
                        s.name.clone(),
                        if *by_row { r.clone() } else { start.clone() },
                    ));
                }
                b.vals
                    .insert(lhs.clone(), V::S(start.clone(), TypeExpr::u64_wrap()));
                inits.push((self.eval_scalar(b, init, Some(acc_ty))?.0, "float"));
                rows.push((r, start));
            }
            let f = self.loop_begin(
                b,
                &first.to_string(),
                &width.to_string(),
                "i64",
                false,
                &inits,
                &[],
                *body,
            );
            // Reuse the scalar emitter for each independent accumulator.
            // LLVM may group rows, but never reassociate a row's arithmetic.
            let mut next = Vec::new();
            b.depth += 1;
            for ((r, start), acc) in rows.iter().zip(&f.accs) {
                let at = self.row_value(b, format!("add nuw i64 {start}, {}", f.iv));
                for (s, by_row) in &inputs {
                    if !by_row {
                        b.proven.insert((s.name.clone(), at.clone()));
                    }
                }
                b.vals
                    .insert(lp.idx_var.clone(), V::S(r.clone(), TypeExpr::u64_wrap()));
                b.vals
                    .insert(lhs.clone(), V::S(start.clone(), TypeExpr::u64_wrap()));
                b.vals
                    .insert(idx_var.clone(), V::S(f.iv.clone(), TypeExpr::u64_wrap()));
                b.fixed.insert(add, V::S(at, TypeExpr::u64_wrap()));
                let values = self.gen_region(b, *body)?;
                let [V::S(term, _)] = values.as_slice() else {
                    return Err(self.err("expected scalar fold term"));
                };
                next.push(self.reduce(b, *op, acc_ty, &acc.0, term)?);
            }
            b.fixed.remove(&add);
            let sums = self.loop_end(b, f, &next);
            for ((r, start), sum) in rows.into_iter().zip(sums) {
                b.vals
                    .insert(lp.idx_var.clone(), V::S(r.clone(), TypeExpr::u64_wrap()));
                b.fixed.insert(base, V::S(start, TypeExpr::u64_wrap()));
                b.fixed.insert(fold, V::S(sum, acc_ty.clone()));
                let values = self.gen_region(b, lp.body)?;
                let [V::S(v, t)] = values.as_slice() else {
                    return Err(self.err("expected scalar row"));
                };
                self.store_at(b, out, &r, v, t, false)?;
            }
            b.fixed.remove(&base);
            b.fixed.remove(&fold);
            b.depth -= 1;
            b.vals = save;
            self.loop_end(b, outer, &[]);
            let processed = self.row_value(b, format!("mul nuw i64 {blocks}, {lanes}"));
            lo = self.row_value(b, format!("add nuw i64 {lo}, {processed}"));
        }
        self.chosen.push(Strategy::EightRows);
        Ok(Some(lo))
    }
}
