//! Filas elegidas con una lista: `x[lista[fila] · C + columna]`.
//!
//! El M4 adivina la fila siguiente cuando van seguidas, no cuando las dice una lista: con
//! una tabla que no cabe en la caché, cada fila espera a la memoria. Aquí, al empezar una fila,
//! se pide la que toca [`ROWS`] después. Pedir memoria no falla ni cambia nada, así que quien la
//! lee después comprueba sus límites como siempre.
//!
//! Si la tabla cabe en la caché no hay nada que esperar: se decide una vez, antes del bucle, y a
//! cada fila le queda una comparación. Tampoco se pide una fila larga vecina de la anterior: esa ya la
//! trae el procesador, y pedirla dos veces cuesta (en el M4, un tercio de la velocidad).

use super::*;

/// Filas de adelanto. Con 8, 12, 24 y 32 se gana lo mismo en unas anchuras y menos en otras.
const ROWS: u64 = 16;
/// Con tablas más pequeñas no se pide nada: caben en la caché, o casi.
const TABLE_BYTES: u64 = 8 << 20;
/// Solo en los procesadores de Apple. En un Ryzen 5 3600, con líneas de 64 bytes, casi siempre
/// pierde (0,63–1,24×): esas filas ya le llegan a tiempo.
fn helps() -> bool { crate::arch::is_apple_arm() }
/// Línea de la caché.
const LINE: u64 = 128;
/// De una fila más larga que esto se pide el principio; con lo demás ya acierta el procesador.
const ROW_BYTES: u64 = 4096;
/// Una fila tan corta se pide siempre: mirar si es vecina de la anterior cuesta más.
const CHEAP_BYTES: u64 = 256;

/// Una lectura cuya fila sale de una lista.
pub(super) struct Listed {
    slice: Rc<SliceV>,
    /// Posición de la columna 0, calculada por `nodes`.
    index: String,
    nodes: Vec<NodeId>,
    lists: Vec<Rc<SliceV>>,
}

/// Lo que hace falta dentro del bucle de filas.
pub(super) struct Ahead {
    reads: Vec<(Listed, String)>,
}

impl Em<'_> {
    /// Lecturas de `lp` en posiciones que salen de `lista[fila]`, y solo con cuentas que no paran.
    fn listed_reads(&self, b: &Body, lp: &LoopParts, t: &Tile) -> Vec<Listed> {
        let reg = self.module.region(lp.body);
        let role: HashMap<&str, Role> = t.roles.iter().map(|(_, name, r)| (name.as_str(), *r)).collect();
        let mut defs: HashMap<&str, NodeId> = HashMap::new();
        let mut pairs = Vec::new();
        for &id in &reg.nodes {
            defs.extend(self.module.node(id).bindings.iter().map(|n| (n.as_str(), id)));
            for_each_expr_in_kind(&self.module.node(id).kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        pairs.sort();
        pairs.dedup();
        let slice = |s: &str| if let Some(V::Slice(sv)) = b.vals.get(s) { Some(sv.clone()) } else { None };
        let digit = |v: &str| matches!(role.get(v), Some(Role::Quot | Role::Base | Role::Col));
        pairs
            .iter()
            .filter(|(_, x)| *x != lp.idx_var && !matches!(role.get(x.as_str()), Some(Role::Quot | Role::Base | Role::Col | Role::Row)))
            .filter_map(|(s, index)| {
                let table = slice(s).filter(|sv| matches!(sv.mem, Mem::Scalar(_)) && self.prefetch_distance(b, sv).is_none())?;
                let (mut used, mut lists, mut pending) = (HashSet::new(), Vec::new(), vec![index.clone()]);
                while let Some(v) = pending.pop() {
                    if v == lp.idx_var {
                        return None;
                    }
                    let Some(&id) = defs.get(v.as_str()) else { continue };
                    if digit(&v) || !used.insert(id) {
                        continue;
                    }
                    let kind = &self.module.node(id).kind;
                    match kind {
                        NodeKind::Const { .. } | NodeKind::Cast { target_ty: TypeExpr::Int { sem: IntSem::Wrap, .. }, .. } => {}
                        NodeKind::PrimOp { name, sem: Some(OpSem::Int(IntSem::Wrap)), .. } if !name.ends_with(".div") && !name.ends_with(".rem") => {}
                        _ => return None,
                    }
                    let mut inner = Vec::new();
                    for_each_expr_in_kind(kind, &mut |e| match e {
                        Expr::Var(v) => pending.push(v.clone()),
                        e => index_pairs(e, &mut inner),
                    });
                    for (list, at) in inner {
                        if role.get(at.as_str()) != Some(&Role::Quot) {
                            return None;
                        }
                        lists.push(slice(&list).filter(|l| matches!(l.elem, TypeExpr::Int { .. }))?);
                    }
                }
                let nodes = reg.nodes.iter().copied().filter(|id| used.contains(id)).collect();
                (!lists.is_empty()).then_some(Listed { slice: table, index: index.clone(), nodes, lists })
            })
            .collect()
    }

    /// Antes del bucle de filas `[_, end)`: hasta qué fila se pide la de más adelante.
    pub(super) fn rows_ahead(&mut self, b: &mut Body, lp: &LoopParts, t: &Tile, end: &str) -> Ahead {
        let mut reads = Vec::new();
        for l in if helps() { self.listed_reads(b, lp, t) } else { Vec::new() } {
            let Some(mt) = mem_ty(&l.slice.elem) else { continue };
            for f in ["umin", "usub.sat"] {
                self.decl(format!("declare i64 @llvm.{f}.i64(i64, i64)"));
            }
            let mut last = end.to_string();
            for list in &l.lists {
                let m = self.tmp("pfend");
                emit(b, format!("{m} = call i64 @llvm.umin.i64(i64 {last}, i64 {})", list.len));
                last = m;
            }
            let [stop, big, upto] = ["pfstop", "pfbig", "pfupto"].map(|n| self.tmp(n));
            emit(b, format!("{stop} = call i64 @llvm.usub.sat.i64(i64 {last}, i64 {ROWS})"));
            emit(b, format!("{big} = icmp ugt i64 {}, {}", l.slice.len, TABLE_BYTES / mem_bytes(mt)));
            emit(b, format!("{upto} = select i1 {big}, i64 {stop}, i64 0"));
            reads.push((l, upto));
        }
        Ahead { reads }
    }

    /// Posición de la columna 0 de la fila `row`, que está dentro de las listas.
    fn row_start(&mut self, b: &mut Body, t: &Tile, l: &Listed, row: &str, width: u64) -> LResult<String> {
        let saved = (b.vals.clone(), b.pending.clone(), b.fixed.clone(), b.proven.clone(), self.cur_node);
        let start = self.tmp("pfstart");
        emit(b, format!("{start} = mul nuw i64 {row}, {width}"));
        for (_, name, role) in &t.roles {
            let v = match role {
                Role::Quot => row,
                Role::Base => &start,
                Role::Col => "0",
                Role::Row | Role::Elem => continue,
            };
            b.vals.insert(name.clone(), V::S(v.to_string(), TypeExpr::u64_wrap()));
        }
        for list in &l.lists {
            b.proven.insert((list.name.clone(), row.to_string()));
        }
        for &id in &l.nodes {
            let node = self.module.node(id).clone();
            let v = self.gen_node(b, &node)?;
            b.vals.extend(node.bindings.iter().cloned().zip(v));
        }
        let at = self.index_reg(b, &Expr::Var(l.index.clone()))?;
        (b.vals, b.pending, b.fixed, b.proven, self.cur_node) = saved;
        Ok(at)
    }

    /// Al empezar la fila `row`, pide la que toca [`ROWS`] después.
    pub(super) fn ask_ahead(&mut self, b: &mut Body, t: &Tile, ahead: &Ahead, row: &str, width: u64) -> LResult<()> {
        for (l, upto) in &ahead.reads {
            let (Mem::Scalar(base), Some(mt)) = (&l.slice.mem, mem_ty(&l.slice.elem)) else { continue };
            let [l_go, l_ask, l_done] = ["ahead", "ahead_ask", "ahead_end"].map(|n| self.lbl(n));
            let [go, before, next, jump, far, apart] = ["pfgo", "pfprev", "pfrow", "pfjump", "pffar", "pfapart"].map(|n| self.tmp(n));
            emit(b, format!("{go} = icmp ult i64 {row}, {upto}"));
            emit(b, format!("br i1 {go}, label %{l_go}, label %{l_done}"));
            block(b, &l_go);
            emit(b, format!("{next} = add nuw i64 {row}, {ROWS}"));
            let at = self.row_start(b, t, l, &next, width)?;
            let bytes = width * mem_bytes(mt);
            if bytes > CHEAP_BYTES {
                // Entre -1 y 1 filas de distancia: van seguidas.
                emit(b, format!("{before} = add nuw i64 {row}, {}", ROWS - 1));
                let prev = self.row_start(b, t, l, &before, width)?;
                emit(b, format!("{jump} = sub i64 {at}, {prev}"));
                emit(b, format!("{far} = add i64 {jump}, {width}"));
                emit(b, format!("{apart} = icmp ugt i64 {far}, {}", 2 * width));
                emit(b, format!("br i1 {apart}, label %{l_ask}, label %{l_done}"));
                block(b, &l_ask);
            }
            // Puede caer fuera de la tabla, así que sin `inbounds`.
            let first = self.tmp("pfptr");
            emit(b, format!("{first} = getelementptr {mt}, ptr {base}, i64 {at}"));
            self.decl("declare void @llvm.prefetch.p0(ptr, i32 immarg, i32 immarg, i32 immarg)".into());
            for k in 0..bytes.min(ROW_BYTES).div_ceil(LINE) {
                let p = self.tmp("pfptr");
                emit(b, format!("{p} = getelementptr i8, ptr {first}, i64 {}", k * LINE));
                emit(b, format!("call void @llvm.prefetch.p0(ptr {p}, i32 0, i32 3, i32 1)"));
            }
            emit(b, format!("br label %{l_done}"));
            block(b, &l_done);
        }
        if !ahead.reads.is_empty() {
            self.chosen.push(Strategy::RowsAhead);
        }
        Ok(())
    }
}
