//! Conteo por claves de un byte con cuatro tablas.
//!
//! Con una sola, dos claves iguales seguidas esperan a que la suma anterior llegue a memoria.
//! Aquí cada una de cuatro vueltas seguidas suma en la suya y al final se juntan: las sumas
//! `wrap` conmutan y [`auto_table::histogram`] ya prueba que nada más lee la tabla. La salida
//! no depende de ella, así que se escribe aparte, por bloques, y LLVM la vectoriza.
use super::*;

/// Tablas.
const ROWS: u64 = 4;
/// Copias del cuerpo por vuelta: los bytes que se leen de una vez, en un registro entero.
const WORD: u64 = 8;
/// Claves de un byte.
const KEYS: u64 = 256;
/// Con menos elementos no compensa poner a cero y sumar las tablas.
const MIN: u64 = 1024;
/// Elementos entre escribir la salida y contar: la entrada sigue en la L1.
const BLOCK: u64 = 2048;

pub(super) struct Counts {
    table: Rc<SliceV>,
    name: String,
    /// Nodos que tocan la tabla; la salida se calcula sin ellos.
    counting: Vec<NodeId>,
}

impl Em<'_> {
    pub(super) fn counts_of(&self, b: &Body, lp: &LoopParts, input: Option<&Rc<SliceV>>, out: &SliceV) -> Option<Counts> {
        if !matches!(lp.kind, LoopKind::Seq) || lp.init.is_some() || !lp.extra_accs.is_empty() || b.spec.is_some() || b.defer.is_some() || !matches!(out.mem, Mem::Scalar(_)) {
            return None;
        }
        let nodes = &self.module.region(lp.body).nodes;
        let (token, name, key) = nodes.iter().find_map(|&n| match &self.module.node(n).kind {
            NodeKind::Load { slice: Expr::Var(name), index: Expr::Var(key), state: Expr::Var(token), .. } => Some((token, name, key)),
            _ => None,
        })?;
        auto_table::histogram(self.module, b, lp, token)?;
        let V::Slice(table) = b.vals.get(name)? else { return None };
        // La clave sale de un byte: siempre cabe en las tablas privadas.
        let def = |v: &str| nodes.iter().map(|&n| self.module.node(n)).find(|n| n.bindings.iter().any(|x| x == v));
        let NodeKind::Cast { value: Expr::Var(byte), .. } = &def(key)?.kind else { return None };
        let is_byte = match def(byte) {
            Some(n) => matches!(&n.kind, NodeKind::PrimOp { name, .. } if name.starts_with("u8.")),
            None => lp.elem_var.as_ref() == Some(byte) && input.is_some_and(|sv| mem_ty(&sv.elem) == Some("i8") && matches!(sv.elem, TypeExpr::Int { signed: false, .. })),
        };
        if !is_byte || !matches!(table.mem, Mem::Scalar(_)) || table.atomic.is_some() {
            return None;
        }
        // La suma es la única operación que usa lo leído.
        let old = nodes.iter().find_map(|&n| match &self.module.node(n).kind {
            NodeKind::Load { .. } => self.module.node(n).bindings.first(),
            _ => None,
        })?;
        let counting = nodes
            .iter()
            .copied()
            .filter(|&n| match &self.module.node(n).kind {
                NodeKind::Load { .. } | NodeKind::Store { .. } => true,
                NodeKind::PrimOp { args, .. } => args.iter().any(|a| matches!(a, Expr::Var(v) if v == old)),
                _ => false,
            })
            .collect();
        Some(Counts { table: table.clone(), name: name.clone(), counting })
    }

    /// Hace todas las vueltas de `[lo, hi)` si son bastantes y la tabla tiene sitio para
    /// cualquier byte; devuelve por dónde sigue el bucle de siempre.
    pub(super) fn gen_counts(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), c: &Counts, input: Option<&Rc<SliceV>>, out: &Rc<SliceV>) -> LResult<String> {
        let mt = mem_ty(&c.table.elem).ok_or_else(|| self.err("count table"))?;
        let Mem::Scalar(table) = &c.table.mem else { return Err(self.err("count table")) };
        let bytes = mem_bytes(mt);
        let nodes = self.module.region(lp.body).nodes.clone();
        for f in ["umin", "usub.sat"] {
            self.decl(format!("declare i64 @llvm.{f}.i64(i64, i64)"));
        }
        self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
        let k = self.id();
        let v = |s: &str| format!("%ct{k}.{s}");
        let l = |s: &str| format!("ct{k}.{s}");
        let _ = writeln!(b.entry_allocas, "  {} = alloca [{} x {mt}], align 64", v("rows"), ROWS * KEYS);
        emit(b, format!("{} = call i64 @llvm.usub.sat.i64(i64 {hi}, i64 {lo})", v("total")));
        emit(b, format!("{} = icmp uge i64 {}, {MIN}", v("many"), v("total")));
        emit(b, format!("{} = icmp uge i64 {}, {KEYS}", v("fits"), c.table.len));
        emit(b, format!("{} = and i1 {}, {}", v("go"), v("many"), v("fits")));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {}, label %{}, label %{}", v("go"), l("ph"), l("done")));
        block(b, &l("ph"));
        emit(b, format!("call void @llvm.memset.p0.i64(ptr align 64 {}, i8 0, i64 {}, i1 false)", v("rows"), ROWS * KEYS * bytes));
        emit(b, format!("br label %{}", l("block")));
        block(b, &l("block"));
        emit(b, format!("{} = phi i64 [ {lo}, %{} ], [ {}, %{} ]", v("at"), l("ph"), v("next"), l("end")));
        emit(b, format!("{} = sub nuw i64 {hi}, {}", v("left"), v("at")));
        emit(b, format!("{} = call i64 @llvm.umin.i64(i64 {}, i64 {BLOCK})", v("n"), v("left")));
        let saved = b.vals.clone();
        // 1. La salida, sin la tabla.
        let f = self.loop_begin(b, "0", &v("n"), "i64", false, &[], &[], lp.body);
        self.counts_vars(b, lp, &v("at"), &f.iv, input)?;
        b.depth += 1;
        for &n in nodes.iter().filter(|n| !c.counting.contains(n)) {
            self.gen_bind_node(b, lp.body, n, &HashSet::new(), &mut Vec::new())?;
        }
        b.depth -= 1;
        let Terminator::Yield(items) = &self.module.region(lp.body).term else { return Err(self.err("loop body must yield")) };
        let write = items[0].1.clone();
        let (w, wty) = self.eval_scalar(b, &write, Some(&out.elem))?;
        let i = self.tmp("ci");
        emit(b, format!("{i} = add nuw i64 {}, {}", v("at"), f.iv));
        self.store_at(b, out, &i, &w, &wty, false)?;
        self.loop_end(b, f, &[]);
        // 2. El conteo, de ocho en ocho; las que sobran, en la primera tabla.
        emit(b, format!("{} = udiv i64 {}, {WORD}", v("words"), v("n")));
        emit(b, format!("{} = mul nuw i64 {}, {WORD}", v("even"), v("words")));
        let word = lp.elem_var.as_ref().zip(input).filter(|(_, sv)| cfg!(target_endian = "little") && sv.atomic.is_none() && mem_ty(&sv.elem) == Some("i8"));
        for (from, to, copies) in [("0".to_string(), v("words"), WORD), (v("even"), v("n"), 1)] {
            let f = self.loop_begin(b, &from, &to, "i64", false, &[], &[], lp.body);
            b.depth += 1;
            let mut all = None;
            for j in 0..copies {
                let (scaled, i, row) = (self.tmp("cs"), self.tmp("cj"), self.tmp("cr"));
                emit(b, format!("{scaled} = mul nuw i64 {}, {copies}", f.iv));
                emit(b, format!("{i} = add nuw i64 {scaled}, {j}"));
                match (word, &all) {
                    (Some((name, sv)), Some(all)) => {
                        self.counts_vars(b, lp, &v("at"), &i, None)?;
                        let [far, x] = ["cb", "cb"].map(|n| self.tmp(n));
                        emit(b, format!("{far} = lshr i64 {all}, {}", 8 * j));
                        emit(b, format!("{x} = trunc i64 {far} to i8"));
                        b.vals.insert(name.clone(), V::S(x, sv.elem.clone()));
                    }
                    _ => self.counts_vars(b, lp, &v("at"), &i, input)?,
                }
                if let (0, true, Some((_, sv)), Some(V::S(at, _))) = (j, copies == WORD, word, b.vals.get(&lp.idx_var))
                    && let Mem::Scalar(src) = &sv.mem
                {
                    let (at, [p, w]) = (at.clone(), ["cw", "cw"].map(|n| self.tmp(n)));
                    emit(b, format!("{p} = getelementptr inbounds i8, ptr {src}, i64 {at}"));
                    emit(b, format!("{w} = load i64, ptr {p}, align 1"));
                    all = Some(w);
                }
                emit(b, format!("{row} = getelementptr inbounds {mt}, ptr {}, i64 {}", v("rows"), j % ROWS * KEYS));
                let private = SliceV { mem: Mem::Scalar(row), len: KEYS.to_string(), attrs: PtrAttrs::default(), ..(*c.table).clone() };
                b.vals.insert(c.name.clone(), V::Slice(Rc::new(private)));
                for &n in &nodes {
                    self.gen_bind_node(b, lp.body, n, &HashSet::new(), &mut Vec::new())?;
                }
            }
            b.depth -= 1;
            self.loop_end(b, f, &[]);
        }
        b.vals = saved;
        b.pending.retain(|(_, _, r)| *r != lp.body);
        emit(b, format!("{} = add nuw i64 {}, {}", v("next"), v("at"), v("n")));
        emit(b, format!("{} = icmp eq i64 {}, {hi}", v("fin"), v("next")));
        emit(b, format!("br label %{}", l("end")));
        block(b, &l("end"));
        emit(b, format!("br i1 {}, label %{}, label %{}", v("fin"), l("merge"), l("block")));
        // 3. Las cuatro tablas, en la del programa.
        block(b, &l("merge"));
        let f = self.loop_begin(b, "0", &KEYS.to_string(), "i64", false, &[], &[], lp.body);
        let p = self.tmp("cp");
        emit(b, format!("{p} = getelementptr inbounds {mt}, ptr {table}, i64 {}", f.iv));
        let mut sum = self.tmp("cv");
        emit(b, format!("{sum} = load {mt}, ptr {p}"));
        for j in 0..ROWS {
            let [at, q, x, s] = ["cq", "cq", "cx", "cv"].map(|n| self.tmp(n));
            emit(b, format!("{at} = add nuw i64 {}, {}", f.iv, j * KEYS));
            emit(b, format!("{q} = getelementptr inbounds {mt}, ptr {}, i64 {at}", v("rows")));
            emit(b, format!("{x} = load {mt}, ptr {q}"));
            emit(b, format!("{s} = add {mt} {sum}, {x}"));
            sum = s;
        }
        emit(b, format!("store {mt} {sum}, ptr {p}"));
        self.loop_end(b, f, &[]);
        let end = b.cur.clone();
        emit(b, format!("br label %{}", l("done")));
        block(b, &l("done"));
        emit(b, format!("{} = phi i64 [ {lo}, %{pre} ], [ {hi}, %{end} ]", v("rest")));
        self.chosen.push(Strategy::Counts);
        Ok(v("rest"))
    }

    /// Índice y elemento de la vuelta `at + i`.
    fn counts_vars(&mut self, b: &mut Body, lp: &LoopParts, at: &str, i: &str, input: Option<&Rc<SliceV>>) -> LResult<()> {
        let whole = self.tmp("ci");
        emit(b, format!("{whole} = add nuw i64 {at}, {i}"));
        b.vals.insert(lp.idx_var.clone(), V::S(whole.clone(), TypeExpr::u64_wrap()));
        if let (Some(ev), Some(sv)) = (&lp.elem_var, input) {
            let x = self.load_at(b, sv, None, &whole)?;
            b.vals.insert(ev.clone(), x);
        }
        Ok(())
    }
}
