//! Salidas mayores que la caché en x86-64: los elementos se calculan de 32 en 32 bytes y cada
//! registro se escribe en la salida, alineado y sin pasar por la caché.
//!
//! LLVM no vectoriza un bucle con escrituras no temporales si no sabe que cada registro cae
//! alineado, y lo dejaba elemento a elemento. Cada bloque se calcula en la pila con un bucle
//! de vueltas fijas, que LLVM vectoriza y desenrolla del todo: la pila desaparece y queda el
//! registro. Los elementos de antes del primer límite de 32 bytes y los que sobran van con el
//! bucle normal.
use super::*;

const BLOCK: u64 = 32;
/// Lo que cabe en un registro de los bucles normales.
fn register() -> u64 { if crate::arch::is_aarch64() { 16 } else { 32 } }

/// Qué parte del bucle se está generando.
#[derive(Clone)]
pub(super) enum Part {
    /// Los pocos elementos sueltos del principio y del final.
    Loose,
    /// Un bloque de `count` elementos: `base + k` va a la posición `k` de `buf`.
    Block { buf: String, base: String, count: u32 },
    /// Vueltas de `ways` registros a la vez.
    Wide { ways: u32 },
    /// `count` registros desde `base`: los campos se leen de sus columnas ([`Em::gen_columns`]).
    /// Solo los de `safe`, los `slice`s con los límites comprobados para todo el bloque. Hasta
    /// generar el cuerpo no se sabe qué campos lee: las columnas se insertan luego en `at`, el
    /// sitio que sigue a esas comprobaciones.
    Columns { base: String, iv: String, count: u32, columns: Vec<columns::Column>, safe: Vec<String>, at: usize },
}

/// ¿Hay un bucle o una llamada en `region` o en sus ramas?
fn loops_inside(m: &Module, region: RegionId) -> bool {
    m.region(region).nodes.iter().any(|&n| {
        let kind = &m.node(n).kind;
        let branches = matches!(kind, NodeKind::Gamma { .. } | NodeKind::Contract { .. } | NodeKind::Alt { .. } | NodeKind::Variant { .. });
        let inner = osir_core::facts::child_regions(kind);
        matches!(kind, NodeKind::Call { .. } | NodeKind::ForeignCall { .. }) || !branches && !inner.is_empty() || inner.iter().any(|&r| loops_inside(m, r))
    })
}

/// Operaciones que LLVM calcula de una en una: juntar luego los elementos en la pila cuesta más
/// que traer la salida a la caché. Son el producto de 64 bits que mira si desborda, las
/// comparaciones y divisiones de 128 y las que llaman a la biblioteca de C.
fn one_by_one(kind: &NodeKind) -> bool {
    let NodeKind::PrimOp { name, sem, .. } = kind else { return false };
    let Some((ty, op)) = name.split_once('.') else { return false };
    match ty {
        "u64" | "i64" => op == "mul" && matches!(sem, Some(OpSem::Int(IntSem::Trap | IntSem::Sat))),
        "u128" | "i128" => matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "div" | "rem"),
        "f16" | "f32" | "f64" => matches!(op, "exp" | "log" | "pow" | "rem") && !matches!(sem, Some(OpSem::Float(FloatSem::Approx { .. }))),
        _ => false,
    }
}

impl Em<'_> {
    /// ¿Se puede escribir `lp` por bloques? Un valor escalar por vuelta, y nada que pase de
    /// una vuelta a otra.
    pub(super) fn streams_in_blocks(&self, b: &Body, lp: &LoopParts, guard: &GuardArg<'_>, out: &SliceV) -> bool {
        // Los bucles por filas escriben ellos la salida, fila a fila.
        let rows = || self.tile_of(b, lp, out).is_some() || self.transpose_of(b, lp, out).is_some() || self.shared_rows_of(b, lp, out).is_some();
        // De `f32` a `u64` tampoco compensa. Las demás conversiones a 64 bits sí ganan.
        let f32s = matches!(&lp.in_slice, Some(Expr::Var(v)) if matches!(b.vals.get(v), Some(V::Slice(s)) if mem_ty(&s.elem) == Some("float")));
        let to_u64 = |k: &NodeKind| f32s && matches!(k, NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width, .. }, .. } if int_bits(*width) == 64);
        let scalar = || self.module.region(lp.body).nodes.iter().map(|&n| &self.module.node(n).kind).any(|k| one_by_one(k) || to_u64(k));
        // Con otro bucle o una llamada dentro, cada elemento se calcula por su cuenta: juntarlos
        // costaría más de lo que se gana al escribir.
        let nested = || loops_inside(self.module, lp.body);
        guard.is_none() && lp.init.is_none() && lp.extra_accs.is_empty() && matches!(out.mem, Mem::Scalar(_)) && !nested() && !scalar() && !rows()
    }

    /// Registros que conviene llevar a la vez en un bucle que hace muchas operaciones por
    /// elemento, o 0 si da igual: ver [`chain`].
    pub(super) fn chain_ways(&mut self, b: &mut Body, lp: &LoopParts, guard: &GuardArg<'_>) -> LResult<u32> {
        let plain = guard.is_none() && lp.init.is_none() && lp.extra_accs.is_empty() && self.plan.target == TargetDevice::Cpu && !self.fixed_width();
        if !plain || chain::float_ops(self.module, lp.body).is_none_or(|n| n < chain::long()) {
            return Ok(0);
        }
        let out = self.slice_of(b, &lp.out_slice)?;
        let Some(mt @ ("float" | "double")) = mem_ty(&out.elem) else { return Ok(0) };
        let same = |s: &SliceV| matches!(s.mem, Mem::Scalar(_)) && mem_ty(&s.elem).is_some_and(|t| mem_bytes(t) == mem_bytes(mt));
        let input = match &lp.in_slice {
            Some(e) => same(&*self.slice_of(b, e)?),
            None => true,
        };
        // Las demás lecturas, seguidas: las sueltas LLVM las hace de una en una.
        let mut reads = Vec::new();
        let region = self.module.region(lp.body);
        for &n in &region.nodes {
            for_each_expr_in_kind(&self.module.node(n).kind, &mut |e| index_pairs(e, &mut reads));
        }
        for e in terminator_exprs(&region.term) {
            index_pairs(e, &mut reads);
        }
        let in_a_row = |(s, x): &(String, String)| *x == lp.idx_var && matches!(b.vals.get(s), Some(V::Slice(sv)) if same(sv));
        Ok(if same(&out) && input && reads.iter().all(in_a_row) { chain::ways() } else { 0 })
    }

    /// El bucle entero, para una salida grande: sueltos, bloques y sueltos.
    pub(super) fn gen_stream_blocks(&mut self, b: &mut Body, lp: &LoopParts, lo: Option<&str>, hi: Option<&str>) -> LResult<LoopOut> {
        let out = self.slice_of(b, &lp.out_slice)?;
        let mt = mem_ty(&out.elem).ok_or_else(|| self.err("non-scalar element"))?;
        let Mem::Scalar(p) = &out.mem else {
            return Err(self.err("a record slice cannot be streamed in blocks"));
        };
        let count = BLOCK / mem_bytes(mt);
        let len = match &lp.in_slice {
            Some(e) => self.slice_of(b, e)?.len.clone(),
            None => out.len.clone(),
        };
        let (lo, hi) = (lo.unwrap_or("0"), hi.unwrap_or(&len));
        if self.gen_calls(b, lp, &out, (lo, hi), true)? {
            return Ok((None, None));
        }
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        self.decl("declare void @llvm.x86.sse.sfence()".into());

        let k = self.id();
        let [l_rest, l_main, l_blk, l_next, l_end, l_done] = ["srest", "smain", "sblk", "snext", "send", "sdone"].map(|n| format!("{n}{k}"));
        let [at, addr, neg, mis, skip, span, head, first, left, whole, end, only, to] =
            ["sat", "sad", "sng", "smi", "ssk", "ssp", "shd", "sfi", "slf", "swh", "sen", "son", "sto"].map(|n| self.tmp(n));
        emit(b, format!("{at} = getelementptr inbounds {mt}, ptr {p}, i64 {lo}"));
        emit(b, format!("{addr} = ptrtoint ptr {at} to i64"));
        emit(b, format!("{neg} = sub i64 0, {addr}"));
        emit(b, format!("{mis} = and i64 {neg}, {}", BLOCK - 1));
        emit(b, format!("{skip} = lshr i64 {mis}, {}", mem_bytes(mt).ilog2()));
        emit(b, format!("{span} = call i64 @llvm.usub.sat.i64(i64 {hi}, i64 {lo})"));
        emit(b, format!("{head} = call i64 @llvm.umin.i64(i64 {span}, i64 {skip})"));
        emit(b, format!("{first} = add i64 {lo}, {head}"));
        emit(b, format!("{left} = sub i64 {span}, {head}"));
        emit(b, format!("{whole} = and i64 {left}, {}", -(count as i64)));
        emit(b, format!("{end} = add i64 {first}, {whole}"));
        emit(b, format!("{only} = icmp eq i64 {whole}, 0"));
        emit(b, format!("{to} = select i1 {only}, i64 {hi}, i64 {first}"));
        let pre = b.cur.clone();
        emit(b, format!("br label %{l_rest}"));

        // Los sueltos, dos veces: `lo..first` y, después de los bloques, `end..hi`.
        block(b, &l_rest);
        let [from, upto, last] = ["srl", "srh", "sla"].map(|n| self.tmp(n));
        emit(b, format!("{from} = phi i64 [ {lo}, %{pre} ], [ {end}, %{l_end} ]"));
        emit(b, format!("{upto} = phi i64 [ {to}, %{pre} ], [ {hi}, %{l_end} ]"));
        emit(b, format!("{last} = phi i1 [ {only}, %{pre} ], [ true, %{l_end} ]"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        self.stream_part(b, lp, (&from, &upto), false, Some(Part::Loose))?;
        (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        emit(b, format!("br i1 {last}, label %{l_done}, label %{l_main}"));

        block(b, &l_main);
        let buf = self.tmp("sbuf");
        let _ = writeln!(b.entry_allocas, "  {buf} = alloca [{BLOCK} x i8], align {BLOCK}");
        emit(b, format!("br label %{l_blk}"));
        block(b, &l_blk);
        let [base, next, v, dst, fin] = ["sb", "sbn", "sv", "sds", "sfn"].map(|n| self.tmp(n));
        emit(b, format!("{base} = phi i64 [ {first}, %{l_main} ], [ {next}, %{l_next} ]"));
        emit(b, format!("{next} = add nuw i64 {base}, {count}"));
        self.stream_part(b, lp, (&base, &next), true, Some(Part::Block { buf: buf.clone(), base: base.clone(), count: count as u32 }))?;
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        emit(b, format!("br label %{l_next}"));
        block(b, &l_next);
        emit(b, format!("{v} = load <{BLOCK} x i8>, ptr {buf}, align {BLOCK}"));
        emit(b, format!("{dst} = getelementptr inbounds {mt}, ptr {p}, i64 {base}"));
        emit(b, format!("store <{BLOCK} x i8> {v}, ptr {dst}, align {BLOCK}, !nontemporal !{{i32 1}}"));
        emit(b, format!("{fin} = icmp eq i64 {next}, {end}"));
        emit(b, format!("br i1 {fin}, label %{l_end}, label %{l_blk}"));
        block(b, &l_end);
        // Estas escrituras no guardan orden con las demás: que otro hilo no vea el aviso de
        // que se ha acabado antes que los datos.
        emit(b, "call void @llvm.x86.sse.sfence()");
        emit(b, format!("br label %{l_rest}"));
        block(b, &l_done);
        Ok((None, None))
    }

    /// El bucle normal, con `ways` registros por vuelta mientras quepan. LLVM sabe repartirlo,
    /// pero deja las vueltas que sobran de una en una: aquí van en su propio bucle. Con menos de
    /// `from` grupos no compensa.
    pub(super) fn gen_wide_first(&mut self, b: &mut Body, lp: &LoopParts, lo: Option<&str>, hi: Option<&str>, (ways, from): (u32, u64), nt: bool) -> LResult<LoopOut> {
        let out = self.slice_of(b, &lp.out_slice)?;
        let mt = mem_ty(&out.elem).ok_or_else(|| self.err("non-scalar element"))?;
        let group = ways as u64 * register() / mem_bytes(mt).max(4);
        let len = match &lp.in_slice {
            Some(e) => self.slice_of(b, e)?.len.clone(),
            None => out.len.clone(),
        };
        let (lo, hi) = (lo.unwrap_or("0"), hi.unwrap_or(&len));
        if self.gen_calls(b, lp, &out, (lo, hi), false)? {
            return Ok((None, None));
        }
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        let [span, groups, long, whole, mid] = ["wsp", "wgr", "wlo", "wwh", "wmi"].map(|n| self.tmp(n));
        emit(b, format!("{span} = call i64 @llvm.usub.sat.i64(i64 {hi}, i64 {lo})"));
        emit(b, format!("{groups} = and i64 {span}, {}", -(group as i64)));
        emit(b, format!("{long} = icmp uge i64 {span}, {}", from * group));
        emit(b, format!("{whole} = select i1 {long}, i64 {groups}, i64 0"));
        emit(b, format!("{mid} = add i64 {lo}, {whole}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        self.stream_part(b, lp, (lo, &mid), nt, Some(Part::Wide { ways }))?;
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        self.stream_part(b, lp, (&mid, hi), nt, None)?;
        Ok((None, None))
    }

    /// El bucle entero con las funciones aproximadas de ocho en ocho ([`Em::pack_calls`]), si
    /// todas tienen esa versión. Si no, no deja nada escrito.
    fn gen_calls(&mut self, b: &mut Body, lp: &LoopParts, out: &SliceV, (lo, hi): (&str, &str), large: bool) -> LResult<bool> {
        if !self.packs_loop(b, lp, out) {
            return Ok(false);
        }
        let (at, allocas, cur) = (b.out.len(), b.entry_allocas.len(), b.cur.clone());
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        self.stream_part(b, lp, (lo, hi), false, Some(Part::Loose))?;
        if self.pack_calls(b, at, lo, hi, large) {
            return Ok(true);
        }
        b.out.truncate(at);
        b.entry_allocas.truncate(allocas);
        b.cur = cur;
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        Ok(false)
    }

    /// Una parte del bucle. Devuelve `part` como queda tras generarla.
    pub(super) fn stream_part(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), nt: bool, part: Option<Part>) -> LResult<Option<Part>> {
        self.nt = Some(nt);
        self.stream_part = part;
        let r = self.gen_slice_loop_g(b, lp, Some(lo), Some(hi), None, None);
        self.nt = None;
        let part = self.stream_part.take();
        r.map(|_| part)
    }
}
