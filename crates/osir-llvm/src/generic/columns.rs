//! Campos de un `record` de C en x86-64: ocho registros cada vez, o cuatro si los campos son de
//! 64 bits.
//!
//! LLVM lee los registros enteros y junta cada campo con permutaciones de 256 bits: con
//! registros de 12 y 16 bytes tarda más que elemento a elemento. Aquí se leen los ocho por
//! ventanas de cuatro palabras y se trasponen solo los campos que usa el bucle. Quedan en la
//! pila, y el bucle de dentro los lee como si fueran `slice`s. LLVM lo vectoriza y lo
//! desenrolla del todo: la pila desaparece y quedan los registros.
use super::stream_blocks::Part;
use super::*;
use osir_core::record::{c_layout, c_offset, scalar_size};

const REG: u64 = 32;

/// Un campo que lee el bloque y la copia seguida de sus valores.
#[derive(Clone)]
pub(super) struct Column {
    ptr: String,
    /// Bytes de un registro, y desde su principio hasta el campo.
    size: u64,
    offset: u64,
    buf: String,
}

impl Em<'_> {
    /// Dirección del campo en su columna, si se lee del registro `iv` del bloque.
    pub(super) fn column_ptr(&mut self, b: &mut Body, sv: &SliceV, path: &[String], idx: &str, ty: &TypeExpr) -> Option<String> {
        let Some(Part::Columns { base, iv, count, columns, safe, .. }) = &self.stream_part else { return None };
        let (Mem::Aos { ptr, .. }, TypeExpr::Named(name)) = (&sv.mem, &sv.elem) else { return None };
        let bytes = REG / *count as u64;
        let (size, _) = c_layout(self.module, name)?;
        // Con dos palabras por registro LLVM ya lo hace bien.
        if idx != iv || !safe.contains(&sv.name) || scalar_size(ty) != Some(bytes) || size < 3 * bytes || size % bytes != 0 {
            return None;
        }
        let offset = c_offset(self.module, name, path)?;
        let found = columns.iter().find(|c| c.ptr == *ptr && c.offset == offset).map(|c| c.buf.clone());
        let (ptr, base) = (ptr.clone(), base.clone());
        let buf = found.unwrap_or_else(|| {
            let buf = self.tmp("col");
            let _ = writeln!(b.entry_allocas, "  {buf} = alloca [{REG} x i8], align {REG}");
            if let Some(Part::Columns { columns, .. }) = &mut self.stream_part {
                columns.push(Column { ptr, size, offset, buf: buf.clone() });
            }
            buf
        });
        let (k, at) = (self.tmp("ck"), self.tmp("fp"));
        emit(b, format!("{k} = sub nuw i64 {idx}, {base}"));
        emit(b, format!("{at} = getelementptr inbounds {}, ptr {buf}, i64 {k}", mem_ty(ty)?));
        Some(at)
    }

    /// ¿Lee el bucle algún `record` con el layout de C?
    pub(super) fn reads_records(&self, b: &Body, lp: &LoopParts) -> bool {
        let aos = |v: &str| matches!(b.vals.get(v), Some(V::Slice(s)) if matches!(s.mem, Mem::Aos { .. }));
        let region = self.module.region(lp.body);
        let mut read = Vec::new();
        for &n in &region.nodes {
            for_each_expr_in_kind(&self.module.node(n).kind, &mut |e| index_pairs(e, &mut read));
        }
        for e in terminator_exprs(&region.term) {
            index_pairs(e, &mut read);
        }
        matches!(&lp.in_slice, Some(Expr::Var(v)) if aos(v)) || read.iter().any(|(s, _)| aos(s))
    }

    /// El bucle entero, por bloques de registros. `None`, y nada escrito, si no hay campos que
    /// trasponer.
    pub(super) fn gen_columns(&mut self, b: &mut Body, lp: &LoopParts, lo: Option<&str>, hi: Option<&str>) -> LResult<Option<LoopOut>> {
        let (at, allocas, cur) = (b.out.len(), b.entry_allocas.len(), b.cur.clone());
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        for count in [8, 4] {
            if self.column_blocks(b, lp, (lo, hi), count)? {
                return Ok(Some((None, None)));
            }
            b.out.truncate(at);
            b.entry_allocas.truncate(allocas);
            b.cur = cur.clone();
            (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        }
        Ok(None)
    }

    /// El bucle con bloques de `count`. Falso si no lee ninguna columna.
    fn column_blocks(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (Option<&str>, Option<&str>), count: u32) -> LResult<bool> {
        let len = match &lp.in_slice {
            Some(e) => self.slice_of(b, e)?.len.clone(),
            None => self.slice_of(b, &lp.out_slice)?.len.clone(),
        };
        let (lo, hi) = (lo.unwrap_or("0"), hi.unwrap_or(&len));
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        let k = self.id();
        let [l_main, l_blk, l_next, l_rest] = ["cmain", "cblk", "cnext", "crest"].map(|n| format!("{n}{k}"));
        let [span, whole, mid, none, base, next, fin] = ["csp", "cwh", "cmi", "cno", "cb", "cbn", "cfn"].map(|n| self.tmp(n));
        emit(b, format!("{span} = call i64 @llvm.usub.sat.i64(i64 {hi}, i64 {lo})"));
        emit(b, format!("{whole} = and i64 {span}, -{count}"));
        emit(b, format!("{mid} = add i64 {lo}, {whole}"));
        emit(b, format!("{none} = icmp eq i64 {whole}, 0"));
        emit(b, format!("br i1 {none}, label %{l_rest}, label %{l_main}"));
        block(b, &l_main);
        emit(b, format!("br label %{l_blk}"));
        block(b, &l_blk);
        emit(b, format!("{base} = phi i64 [ {lo}, %{l_main} ], [ {next}, %{l_next} ]"));
        emit(b, format!("{next} = add nuw i64 {base}, {count}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        let part = Part::Columns { base: base.clone(), iv: String::new(), count, columns: Vec::new(), safe: Vec::new(), at: 0 };
        let (columns, here) = match self.stream_part(b, lp, (&base, &next), false, Some(part))? {
            Some(Part::Columns { columns, at, .. }) => (columns, at),
            _ => (Vec::new(), 0),
        };
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        emit(b, format!("br label %{l_next}"));
        block(b, &l_next);
        emit(b, format!("{fin} = icmp eq i64 {next}, {mid}"));
        emit(b, format!("br i1 {fin}, label %{l_rest}, label %{l_blk}"));
        block(b, &l_rest);
        self.stream_part(b, lp, (&mid, hi), false, Some(Part::Loose))?;
        if columns.is_empty() {
            return Ok(false);
        }
        let after = b.out.split_off(here);
        self.transpose_columns(b, &columns, &base, count);
        b.out.push_str(&after);
        Ok(true)
    }

    /// Las columnas de los `count` registros desde `base`, por ventanas de cuatro palabras.
    fn transpose_columns(&mut self, b: &mut Body, columns: &[Column], base: &str, count: u32) {
        let bytes = REG / count as u64;
        let mut left: Vec<&Column> = columns.iter().collect();
        left.sort_by_key(|c| (&c.ptr, c.offset));
        while let Some(first) = left.first() {
            let (ptr, size) = (first.ptr.clone(), first.size);
            // Sin salirse del registro si caben cuatro palabras.
            let start = first.offset.min(size.saturating_sub(4 * bytes));
            let (now, later): (Vec<_>, Vec<_>) = left.into_iter().partition(|c| c.ptr == ptr && c.offset < start + 4 * bytes);
            left = later;
            let (from, row) = (self.tmp("cr"), self.tmp("cp"));
            emit(b, format!("{from} = mul nuw i64 {base}, {size}"));
            emit(b, format!("{row} = getelementptr inbounds i8, ptr {ptr}, i64 {from}"));
            let word = |c: &Column| ((c.offset - start) / bytes) as usize;
            let shuffle = |s: &mut Self, b: &mut Body, lanes: usize, x: &str, y: &str, order: &[u32]| {
                let r = s.tmp("cs");
                let (t, list) = (format!("<{lanes} x i{}>", 8 * bytes), order.iter().map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", "));
                emit(b, format!("{r} = shufflevector {t} {x}, {t} {y}, <{} x i32> <{list}>", order.len()));
                r
            };
            let rows: Vec<String> = (0..count as u64)
                .map(|k| {
                    // Un registro de tres palabras se lee con la primera del siguiente. El último
                    // del bloque, que puede no tener siguiente, con la anterior y girado.
                    let last = size < 4 * bytes && k + 1 == count as u64;
                    let at = k * size + start - if last { bytes } else { 0 };
                    let (p, r) = (self.tmp("cp"), self.tmp("cw"));
                    emit(b, format!("{p} = getelementptr inbounds i8, ptr {row}, i64 {at}"));
                    emit(b, format!("{r} = load <4 x i{}>, ptr {p}, align {bytes}", 8 * bytes));
                    if last { shuffle(self, b, 4, &r, &r, &[1, 2, 3, 0]) } else { r }
                })
                .collect();
            // Los registros `k` y `k + 4` comparten cada registro de 256 bits.
            let quads: Vec<String> = match count {
                8 => (0..4).map(|k| shuffle(self, b, 4, &rows[k], &rows[k + 4], &[0, 1, 2, 3, 4, 5, 6, 7])).collect(),
                _ => rows,
            };
            // Los pares de palabras que se entrelazan, y cómo queda cada una después.
            let (pairs, half): ([&[u32]; 2], _) = match count {
                8 => ([&[0, 8, 1, 9, 4, 12, 5, 13], &[2, 10, 3, 11, 6, 14, 7, 15]], [(0, 0), (0, 1), (1, 0), (1, 1)]),
                _ => ([&[0, 4, 2, 6], &[1, 5, 3, 7]], [(0, 0), (1, 0), (0, 1), (1, 1)]),
            };
            let ends: [&[u32]; 2] = match count {
                8 => [&[0, 1, 8, 9, 4, 5, 12, 13], &[2, 3, 10, 11, 6, 7, 14, 15]],
                _ => [&[0, 1, 4, 5], &[2, 3, 6, 7]],
            };
            let lanes = count as usize;
            let mut mixed: [Option<[String; 2]>; 2] = [None, None];
            for c in now {
                let (pair, end) = half[word(c)];
                if mixed[pair].is_none() {
                    mixed[pair] = Some([0, 2].map(|q| shuffle(self, b, lanes, &quads[q], &quads[q + 1], pairs[pair])));
                }
                let [x, y] = mixed[pair].clone().expect("recién calculado");
                let v = shuffle(self, b, lanes, &x, &y, ends[end]);
                emit(b, format!("store <{lanes} x i{}> {v}, ptr {}, align {REG}", 8 * bytes, c.buf));
            }
        }
    }
}
