//! `par_compact` por bloques: el cuerpo se calcula entero para 256 elementos, con la
//! condición y el valor de cada uno en la pila, y luego se juntan los elegidos de registro en
//! registro con una tabla de permutaciones.
//!
//! En un solo bucle la posición de escritura depende de la vuelta anterior y LLVM no puede
//! vectorizar. El último registro se pasa del último elegido, y detrás de él la salida no se
//! puede tocar: como antes de juntar ya se sabe cuántos son, se guardan los elementos que se
//! van a pisar y luego se reponen. Con hilos, o si no hay sitio detrás, los elegidos se juntan
//! en la pila y se copian. Si el valor es el propio elemento, se leen de la entrada.
use super::*;

/// Elementos por bloque: dos tampones que caben de sobra en la L1.
const BLOCK: u64 = 256;

/// Cómo permuta la máquina los elementos de un registro.
#[derive(Clone, Copy)]
#[allow(dead_code)] // cada arquitectura usa las suyas
enum Shuffle {
    /// `vpermd`.
    Avx2,
    /// `pshufb`.
    Ssse3,
    /// `tbl`.
    Neon,
}

fn shuffle(bytes: u64) -> Option<Shuffle> {
    if crate::arch::is_wasm32() {
        let _ = bytes;
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    return (std::arch::is_x86_feature_detected!("avx2") && bytes <= 8).then_some(if bytes >= 4 { Shuffle::Avx2 } else { Shuffle::Ssse3 });
    #[cfg(target_arch = "aarch64")]
    return (bytes <= 8).then_some(Shuffle::Neon);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = bytes;
        None
    }
}

impl Em<'_> {
    /// Si el autor dice que quedan muy pocos y el valor hay que calcularlo, es más rápido saltar.
    fn compacts_few(&self, lp: &LoopParts, input: Option<&Rc<SliceV>>, out: &SliceV) -> bool {
        // En Zen 2 el salto gana con un 1 % y pierde con un 5 %. En el M4 gana hasta el 20 %.
        let few = if crate::arch::is_x86_64() { 0.02 } else { SPEC_MIN_P };
        self.plan.cpu_hints_off.is_none()
            && mem_ty(&out.elem).is_some_and(|mt| self.compacts_itself(lp, input, mt).is_none())
            && matches!(&self.module.region(lp.body).term, Terminator::Yield(items)
                if osir_plan::selectivity(self.module, self.func, lp.body, &items[0].1).is_some_and(|p| p < few))
    }

    pub(super) fn compacts_in_blocks(&self, b: &Body, lp: &LoopParts, input: Option<&Rc<SliceV>>, out: &SliceV) -> bool {
        matches!(lp.kind, LoopKind::Compact { write: true })
            && !self.compacts_few(lp, input, out)
            && lp.extra_accs.is_empty()
            && b.spec.is_none()
            && b.defer.is_none()
            && matches!(out.mem, Mem::Scalar(_))
            && out.atomic.is_none()
            && mem_ty(&out.elem).is_some_and(|t| shuffle(mem_bytes(t)).is_some())
            && self.region_is_streaming(lp.body)
    }

    /// La entrada, si lo que se guarda es el elemento tal cual.
    fn compacts_itself(&self, lp: &LoopParts, input: Option<&Rc<SliceV>>, mt: &str) -> Option<String> {
        let Terminator::Yield(items) = &self.module.region(lp.body).term else { return None };
        let [_, (_, Expr::Var(w))] = items.as_slice() else { return None };
        let sv = input?;
        match &sv.mem {
            Mem::Scalar(p) if lp.elem_var.as_ref() == Some(w) && sv.atomic.is_none() && mem_ty(&sv.elem) == Some(mt) => Some(p.clone()),
            _ => None,
        }
    }

    /// Compacta `[lo, hi)` desde la posición `pos` de la salida y devuelve la final. `alone`:
    /// nadie más escribe en la salida mientras tanto.
    pub(super) fn gen_compact_blocks(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi, pos): (&str, &str, &str), input: Option<&Rc<SliceV>>, out: &Rc<SliceV>, alone: bool) -> LResult<String> {
        let mt = mem_ty(&out.elem).ok_or_else(|| self.err("`par_compact` needs a scalar output"))?;
        let Mem::Scalar(dst) = &out.mem else { return Err(self.err("`par_compact` needs a scalar output")) };
        let bytes = mem_bytes(mt);
        let kernel = self.compact_kernel(bytes)?;
        let itself = self.compacts_itself(lp, input, mt);
        // Con AVX2 la condición ocupa lo que el elemento: la máscara sale de los signos.
        let (kt, kb) = if matches!(shuffle(bytes), Some(Shuffle::Avx2)) { (format!("i{}", 8 * bytes), bytes) } else { ("i8".to_string(), 1) };
        for f in ["umin", "usub.sat"] {
            self.decl(format!("declare i64 @llvm.{f}.i64(i64, i64)"));
        }
        self.decl("declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)".into());
        let k = self.id();
        let v = |s: &str| format!("%cb{k}.{s}");
        let l = |s: &str| format!("cb{k}.{s}");
        // La condición necesita un registro de más para completar con ceros.
        let _ = writeln!(b.entry_allocas, "  {} = alloca [{BLOCK} x {mt}], align 32", v("vals"));
        let _ = writeln!(b.entry_allocas, "  {} = alloca [{} x {kt}], align 32", v("keep"), BLOCK + 8);
        let hoists = self.hoist_candidates(b, lp.body, &lp.idx_var, lo, false);
        emit(b, format!("{} = icmp ult i64 {lo}, {hi}", v("some")));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {}, label %{}, label %{}", v("some"), l("ph"), l("done")));
        block(b, &l("ph"));
        let inside = self.hoist_checks(b, lo, hi, &hoists, lp.body);
        let ph = b.cur.clone();
        emit(b, format!("br label %{}", l("block")));
        block(b, &l("block"));
        emit(b, format!("{} = phi i64 [ {lo}, %{ph} ], [ {}, %{} ]", v("at"), v("next"), l("end")));
        emit(b, format!("{} = phi i64 [ {pos}, %{ph} ], [ {}, %{} ]", v("pos"), v("upto"), l("end")));
        emit(b, format!("{} = sub nuw i64 {hi}, {}", v("left"), v("at")));
        emit(b, format!("{} = call i64 @llvm.umin.i64(i64 {}, i64 {BLOCK})", v("n"), v("left")));
        // Cuántos hay, en el ancho de la condición para que quepa en los mismos registros.
        let ct = if kb >= 4 { kt.as_str() } else { "i32" };
        let accs: &[(String, &'static str)] = if alone { &[("0".to_string(), if kb == 8 { "i64" } else { "i32" })] } else { &[] };
        let f = self.loop_begin(b, "0", &v("n"), "i64", false, accs, &[], lp.body);
        let i = self.tmp("ci");
        emit(b, format!("{i} = add nuw i64 {}, {}", v("at"), f.iv));
        b.proven.extend(inside.into_iter().map(|name| (name, i.clone())));
        b.vals.insert(lp.idx_var.clone(), V::S(i.clone(), TypeExpr::u64_wrap()));
        if let (Some(ev), Some(sv)) = (&lp.elem_var, input) {
            let x = if matches!(sv.elem, TypeExpr::Named(_)) { V::Rec(sv.clone(), i.clone(), Vec::new()) } else { self.load_at(b, sv, None, &i)? };
            b.vals.insert(ev.clone(), x);
        }
        b.depth += 1;
        let vals = self.gen_region(b, lp.body);
        b.depth -= 1;
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        let [V::S(keep, _), V::S(w, wty)] = vals.as_slice() else {
            return Err(self.err("`par_compact` must yield a bool and a scalar"));
        };
        if mem_ty(wty) != Some(mt) {
            return Err(self.err("`value` of `par_compact` has the wrong type"));
        }
        let mut w = w.clone();
        if *wty == TypeExpr::Bool {
            let z = self.tmp("zb");
            emit(b, format!("{z} = zext i1 {w} to i8"));
            w = z;
        }
        let [kz, kp, wp] = ["ck", "ckp", "cwp"].map(|n| self.tmp(n));
        emit(b, format!("{kz} = {} i1 {keep} to {kt}", if kb > 1 { "sext" } else { "zext" }));
        emit(b, format!("{kp} = getelementptr inbounds {kt}, ptr {}, i64 {}", v("keep"), f.iv));
        emit(b, format!("store {kt} {kz}, ptr {kp}"));
        if itself.is_none() {
            emit(b, format!("{wp} = getelementptr inbounds {mt}, ptr {}, i64 {}", v("vals"), f.iv));
            emit(b, format!("store {mt} {w}, ptr {wp}"));
        }
        let mut sums = Vec::new();
        if alone {
            let (z, sum) = (self.tmp("cz"), self.tmp("csum"));
            emit(b, format!("{z} = zext i1 {keep} to {ct}"));
            emit(b, format!("{sum} = add nuw nsw {ct} {}, {z}", f.accs[0].0));
            sums.push(sum);
        }
        let marked = self.loop_end(b, f, &sums).into_iter().next();
        b.pending.retain(|(_, _, r)| *r != lp.body);
        emit(b, format!("{} = getelementptr inbounds {kt}, ptr {}, i64 {}", v("pad"), v("keep"), v("n")));
        emit(b, format!("store <8 x {kt}> zeroinitializer, ptr {}, align {kb}", v("pad")));
        // El núcleo lee registros enteros: el último trozo de la entrada, si no los llena, pasa
        // por la pila.
        let from = match &itself {
            Some(src) => {
                let here = b.cur.clone();
                emit(b, format!("{} = getelementptr inbounds {mt}, ptr {src}, i64 {}", v("in"), v("at")));
                emit(b, format!("{} = icmp eq i64 {}, {BLOCK}", v("full"), v("n")));
                emit(b, format!("br i1 {}, label %{}, label %{}", v("full"), l("pack"), l("last")));
                block(b, &l("last"));
                emit(b, format!("{} = mul nuw i64 {}, {bytes}", v("rest"), v("n")));
                emit(b, format!("call void @llvm.memcpy.p0.p0.i64(ptr align 32 {}, ptr align {bytes} {}, i64 {}, i1 false)", v("vals"), v("in"), v("rest")));
                emit(b, format!("br label %{}", l("pack")));
                block(b, &l("pack"));
                emit(b, format!("{} = phi ptr [ {}, %{here} ], [ {}, %{} ]", v("from"), v("in"), v("vals"), l("last")));
                v("from")
            }
            None => v("vals"),
        };
        emit(b, format!("{} = getelementptr inbounds {mt}, ptr {dst}, i64 {}", v("to"), v("pos")));
        let call = |to: &str| format!("call i64 @{kernel}(ptr {to}, ptr {from}, ptr {}, i64 {})", v("keep"), v("n"));
        if let Some(marked) = marked {
            // Ningún registro tiene más de ocho elementos.
            let wide = format!("<8 x {mt}>");
            emit(b, if ct == "i64" { format!("{} = add i64 {marked}, 0", v("kept")) } else { format!("{} = zext {ct} {marked} to i64", v("kept")) });
            emit(b, format!("{} = add nuw i64 {}, {}", v("upto"), v("pos"), v("kept")));
            emit(b, format!("{} = add nuw i64 {}, 8", v("reach"), v("upto")));
            emit(b, format!("{} = icmp ule i64 {}, {}", v("room"), v("reach"), out.len));
            emit(b, format!("br i1 {}, label %{}, label %{}", v("room"), l("direct"), l("stack")));
            block(b, &l("direct"));
            emit(b, format!("{} = getelementptr inbounds {mt}, ptr {dst}, i64 {}", v("tail"), v("upto")));
            emit(b, format!("{} = load {wide}, ptr {}, align {bytes}", v("after"), v("tail")));
            emit(b, format!("{} = {}", v("same"), call(&v("to"))));
            emit(b, format!("store {wide} {}, ptr {}, align {bytes}", v("after"), v("tail")));
            emit(b, format!("br label %{}", l("written")));
            block(b, &l("stack"));
            emit(b, format!("{} = {}", v("again"), call(&v("vals"))));
        } else {
            emit(b, format!("{} = {}", v("kept"), call(&v("vals"))));
            emit(b, format!("{} = add nuw i64 {}, {}", v("upto"), v("pos"), v("kept")));
        }
        emit(b, format!("{} = mul nuw i64 {}, {bytes}", v("size"), v("kept")));
        emit(b, format!("call void @llvm.memcpy.p0.p0.i64(ptr align {bytes} {}, ptr align 32 {}, i64 {}, i1 false)", v("to"), v("vals"), v("size")));
        if alone {
            emit(b, format!("br label %{}", l("written")));
            block(b, &l("written"));
        }
        emit(b, format!("{} = add nuw i64 {}, {}", v("next"), v("at"), v("n")));
        emit(b, format!("{} = icmp eq i64 {}, {hi}", v("fin"), v("next")));
        emit(b, format!("br label %{}", l("end")));
        block(b, &l("end"));
        emit(b, format!("br i1 {}, label %{}, label %{}", v("fin"), l("done"), l("block")));
        block(b, &l("done"));
        emit(b, format!("{} = phi i64 [ {pos}, %{pre} ], [ {}, %{} ]", v("total"), v("upto"), l("end")));
        self.chosen.push(Strategy::Compact);
        Ok(v("total"))
    }

    /// Junta en `%v` los elementos de `%x` que marca `%k` y devuelve cuántos son. Escribe
    /// registros enteros, hasta ocho elementos detrás del último. `%x` puede ser `%v`: solo
    /// escribe sobre lo ya leído.
    ///
    /// Con AVX2, `%k` tiene un elemento de ceros o de unos por cada uno y la máscara son sus
    /// signos. En el resto tiene un byte, 0 o 1, y va de ocho en ocho: con los ocho en un
    /// entero, un producto deja la máscara en el byte alto y otro deja en el byte `i` cuántos
    /// hay entre los `i + 1` primeros.
    fn compact_kernel(&mut self, bytes: u64) -> LResult<String> {
        let how = shuffle(bytes).ok_or_else(|| self.err("`par_compact` element"))?;
        let name = format!("osir.compact{}", bytes * 8);
        // Elementos por registro, y bytes de cada fila de la tabla.
        let (lanes, row) = match how {
            Shuffle::Avx2 => (32 / bytes, 8),
            Shuffle::Neon if bytes >= 4 => (16 / bytes, 16),
            _ => (8, 8),
        };
        // Fila `m`: los elementos cuyo bit está en `m`, en orden. Son posiciones de `unit`
        // en `unit`: de 4 en 4 bytes con `vpermd`, de elemento en elemento con 2 bytes (se
        // amplían después) y de byte en byte en el resto.
        let unit = match how {
            Shuffle::Avx2 => bytes / 4,
            _ if bytes == 2 => 1,
            _ => bytes,
        };
        let mut table = Vec::new();
        for m in 0..1u64 << lanes {
            let mut line: Vec<u64> = (0..lanes).filter(|i| m >> i & 1 == 1).flat_map(|i| (0..unit).map(move |b| i * unit + b)).collect();
            line.resize(row, 0);
            table.extend(line.iter().map(|x| format!("i8 {x}")));
        }
        self.decl(format!("@{name}.table = private unnamed_addr constant [{} x i8] [{}], align 64", table.len(), table.join(", ")));
        let needs = if matches!(how, Shuffle::Neon) { "" } else { " \"target-features\"=\"+avx2,+popcnt\"" };
        let (xt, half) = match how {
            Shuffle::Avx2 => ("<8 x i32>", false),
            _ => ("<16 x i8>", bytes == 1),
        };
        let bits = bytes * 8;
        let list = |f: &dyn Fn(u64) -> u64, n: u64| (0..n).map(|i| format!("i32 {}", f(i))).collect::<Vec<_>>().join(", ");
        let mut s = String::new();
        let mut w = |l: String| {
            s.push_str(&l);
            s.push('\n');
        };
        w(format!("define internal i64 @{name}(ptr nocapture %v, ptr nocapture readonly %x, ptr noalias nocapture readonly %k, i64 %n) nounwind{needs} {{"));
        w("entry:".into());
        w("  %none = icmp eq i64 %n, 0".into());
        w("  br i1 %none, label %done, label %loop".into());
        w("loop:".into());
        w("  %i = phi i64 [ 0, %entry ], [ %i.n, %loop ]".into());
        w("  %pos = phi i64 [ 0, %entry ], [ %pos.n, %loop ]".into());
        let signs = matches!(how, Shuffle::Avx2);
        if !signs {
            w("  %kp = getelementptr inbounds i8, ptr %k, i64 %i".into());
            w("  %kb = load i64, ptr %kp, align 1".into());
            w(format!("  %mm = mul i64 %kb, {}", 0x0102_0408_1020_4080u64));
            w("  %m = lshr i64 %mm, 56".into());
            w(format!("  %sum = mul i64 %kb, {}", 0x0101_0101_0101_0101u64));
        }
        for g in 0..8 / lanes {
            let first = g * lanes;
            if signs {
                self.decls.insert("declare i64 @llvm.ctpop.i64(i64)".into());
                w(format!("  %k{g}.i = add nuw i64 %i, {first}"));
                w(format!("  %k{g}.p = getelementptr inbounds i{bits}, ptr %k, i64 %k{g}.i"));
                w(format!("  %k{g} = load <{lanes} x i{bits}>, ptr %k{g}.p, align 32"));
                w(format!("  %k{g}.s = icmp slt <{lanes} x i{bits}> %k{g}, zeroinitializer"));
                w(format!("  %k{g}.m = bitcast <{lanes} x i1> %k{g}.s to i{lanes}"));
                w(format!("  %m{g} = zext i{lanes} %k{g}.m to i64"));
                w(format!("  %n{g} = call i64 @llvm.ctpop.i64(i64 %m{g})"));
            } else {
                w(format!("  %m{g}.s = lshr i64 %m, {first}"));
                w(format!("  %m{g} = and i64 %m{g}.s, {}", (1u64 << lanes) - 1));
            }
            w(format!("  %tp{g} = getelementptr inbounds [{row} x i8], ptr @{name}.table, i64 %m{g}"));
            w(format!("  %tb{g} = load <{row} x i8>, ptr %tp{g}, align {row}"));
            w(format!("  %i{g} = add nuw i64 %i, {first}"));
            w(format!("  %vp{g} = getelementptr inbounds i{bits}, ptr %x, i64 %i{g}"));
            if half {
                w(format!("  %x{g}.h = load <8 x i8>, ptr %vp{g}, align 1"));
                w(format!("  %x{g} = shufflevector <8 x i8> %x{g}.h, <8 x i8> poison, <16 x i32> <{}>", list(&|i| i % 8, 16)));
            } else {
                w(format!("  %x{g} = load {xt}, ptr %vp{g}, align {bytes}"));
            }
            match how {
                Shuffle::Avx2 => {
                    self.decls.insert("declare <8 x i32> @llvm.x86.avx2.permd(<8 x i32>, <8 x i32>)".into());
                    w(format!("  %t{g} = zext <8 x i8> %tb{g} to <8 x i32>"));
                    w(format!("  %y{g} = call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %x{g}, <8 x i32> %t{g})"));
                }
                _ => {
                    let t = if row == 16 {
                        format!("%tb{g}")
                    } else if bytes == 2 {
                        // De elementos a bytes: 2·i y 2·i + 1.
                        w(format!("  %t{g}.2 = shl <8 x i8> %tb{g}, splat (i8 1)"));
                        w(format!("  %t{g}.3 = or <8 x i8> %t{g}.2, splat (i8 1)"));
                        w(format!("  %t{g} = shufflevector <8 x i8> %t{g}.2, <8 x i8> %t{g}.3, <16 x i32> <{}>", list(&|i| i / 2 + 8 * (i % 2), 16)));
                        format!("%t{g}")
                    } else {
                        w(format!("  %t{g} = shufflevector <8 x i8> %tb{g}, <8 x i8> poison, <16 x i32> <{}>", list(&|i| i % 8, 16)));
                        format!("%t{g}")
                    };
                    let f = if matches!(how, Shuffle::Neon) { "aarch64.neon.tbl1.v16i8" } else { "x86.ssse3.pshuf.b.128" };
                    self.decls.insert(format!("declare <16 x i8> @llvm.{f}(<16 x i8>, <16 x i8>)"));
                    w(format!("  %y{g} = call <16 x i8> @llvm.{f}(<16 x i8> %x{g}, <16 x i8> {t})"));
                }
            }
            // Los que hay delante de este registro.
            let at = if g == 0 {
                "%pos".to_string()
            } else if signs {
                w(format!("  %pos{g} = add nuw i64 {}, %n{}", if g == 1 { "%pos".to_string() } else { format!("%pos{}", g - 1) }, g - 1));
                format!("%pos{g}")
            } else {
                w(format!("  %c{g}.s = lshr i64 %sum, {}", 8 * (first - 1)));
                w(format!("  %c{g} = and i64 %c{g}.s, 255"));
                w(format!("  %pos{g} = add nuw i64 %pos, %c{g}"));
                format!("%pos{g}")
            };
            w(format!("  %op{g} = getelementptr inbounds i{bits}, ptr %v, i64 {at}"));
            if half {
                w(format!("  %y{g}.h = shufflevector <16 x i8> %y{g}, <16 x i8> poison, <8 x i32> <{}>", list(&|i| i, 8)));
                w(format!("  store <8 x i8> %y{g}.h, ptr %op{g}, align 1"));
            } else {
                w(format!("  store {xt} %y{g}, ptr %op{g}, align {bytes}"));
            }
        }
        if signs {
            let last = 8 / lanes - 1;
            w(format!("  %pos.n = add nuw i64 {}, %n{last}", if last == 0 { "%pos".to_string() } else { format!("%pos{last}") }));
        } else {
            w("  %c = lshr i64 %sum, 56".into());
            w("  %pos.n = add nuw i64 %pos, %c".into());
        }
        w("  %i.n = add nuw i64 %i, 8".into());
        w("  %fin = icmp uge i64 %i.n, %n".into());
        w(format!("  br i1 %fin, label %done, label %loop{}", align_loop(&mut self.decls)));
        w("done:".into());
        w("  %r = phi i64 [ 0, %entry ], [ %pos.n, %loop ]".into());
        w("  ret i64 %r".into());
        w("}".into());
        self.decls.insert(s);
        Ok(name)
    }
}
