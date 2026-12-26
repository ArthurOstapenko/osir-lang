//! Transposiciones: `par_map`/`par_for` que copia `x[i]`, con `i` afín en los dígitos del
//! índice de salida, cuando el dígito rápido salta filas de `x` y el siguiente avanza de uno
//! en uno. Es la transposición de una matriz y también el empaquetado de pesos en paneles.
//!
//! De uno en uno, cada elemento es una lectura suelta. Aquí se transponen bloques cuadrados
//! en registros y se consume entera cada línea de caché de la entrada. Es una copia: los
//! mismos bits. Los extremos del rango y lo que se saldría de `x` van en el bucle de siempre.
use super::*;

/// Con menos filas de `x` no se llena un bloque.
const MIN_ROWS: u64 = 8;
/// Filas de `x` por pasada: con más, los saltos entre filas agotan la TLB. Ni pedirlas por
/// adelantado ni pasar por un tampón contiguo mejora las matrices que no caben en la caché
/// (`benchmarks/results/2026-12-23-productos-estrictos-y-transposicion.md`).
const PASS: u64 = 256;
/// Bytes de una línea de caché, que se consume entera en cada fila.
const LINE: u64 = 64;

pub(in crate::generic) struct Transpose {
    index: String,
    slice: Rc<SliceV>,
    /// Filas de `x` que entran en cada tramo de la salida.
    rows: Mono,
    /// Columnas seguidas de `x`, si después empieza otra fila.
    run: Option<Mono>,
    stride: Poly,
}

impl Em<'_> {
    pub(in crate::generic) fn transpose_of(&self, b: &Body, lp: &LoopParts, out: &SliceV) -> Option<Transpose> {
        if !matches!(lp.kind, LoopKind::Map | LoopKind::For)
            || lp.in_slice.is_some()
            || lp.init.is_some()
            || !lp.extra_accs.is_empty()
            || lp.segment.is_some()
            || lp.spans.is_some()
            || b.spec.is_some()
            || !b.fixed.is_empty()
            || self.whole
            || out.atomic.is_some()
            || !self.writes_apart(b, lp, out)
        {
            return None;
        }
        let reg = self.module.region(lp.body);
        let Terminator::Yield(items) = &reg.term else { return None };
        let [(_, Expr::Index(x, ix))] = items.as_slice() else { return None };
        let (Expr::Var(x), Expr::Var(index)) = (&**x, &**ix) else { return None };
        let Some(V::Slice(slice)) = b.vals.get(x) else { return None };
        if slice.atomic.is_some() || !matches!((&slice.mem, &out.mem), (Mem::Scalar(_), Mem::Scalar(_))) || self.lty(&slice.elem).ok()? != self.lty(&out.elem).ok()? {
            return None;
        }
        let mut bound = HashSet::new();
        collect_bound_names(self.module, lp.body, &mut bound);
        let mut env = HashMap::from([(lp.idx_var.clone(), Aff::atom(Some(Dig { place: Mono::lit(1), range: None })))]);
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let [name] = node.bindings.as_slice() else { return None };
            let form = match &node.kind {
                NodeKind::Const { lit: Literal::UInt(c), .. } => Aff::konst(Poly::lit(*c)),
                NodeKind::PrimOp { name, sem, args } => abs_op(name, sem.as_ref(), args, &env, &bound)?,
                _ => return None,
            };
            env.insert(name.clone(), form);
        }
        let at = env.get(index)?;
        let mut cuts = vec![Mono::lit(1)];
        for (_, atom) in &at.terms {
            let d = atom.as_ref()?;
            cuts.push(d.place.clone());
            if let Some(q) = &d.range {
                cuts.push(d.place.mul(q)?);
            }
        }
        cuts.sort_by_key(|x| (x.vars.len(), x.lit));
        cuts.dedup();
        if cuts.len() < 2 || cuts.windows(2).any(|w| w[1].div(&w[0]).is_none_or(|q| q.is_one())) {
            return None;
        }
        let (coef, _, _) = refine(at, &cuts)?;
        let few = |m: &Mono| m.vars.is_empty() && m.lit < MIN_ROWS;
        let run = cuts.get(2).and_then(|c| c.div(&cuts[1]));
        if coef[0].is_zero() || coef[0].as_lit() == Some(1) || coef[1].as_lit() != Some(1) || few(&cuts[1]) || run.as_ref().is_some_and(few) {
            return None;
        }
        Some(Transpose { index: index.clone(), slice: slice.clone(), rows: cuts[1].clone(), run, stride: coef[0].clone() })
    }

    /// Transpone los tramos enteros de `[lo, hi)` y devuelve por dónde sigue el bucle de
    /// siempre.
    pub(in crate::generic) fn gen_transpose(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), t: &Transpose, out: &Rc<SliceV>) -> LResult<String> {
        let lt = self.lty(&out.elem)?;
        let (Mem::Scalar(src), Mem::Scalar(dst)) = (&t.slice.mem, &out.mem) else { return Err(self.err("transposition needs scalar slices")) };
        let mut ovf = Some(Vec::new());
        let rows = self.gemm_mono(b, &t.rows, &mut ovf)?;
        let run = t.run.as_ref().map(|m| self.gemm_mono(b, m, &mut ovf)).transpose()?;
        let stride = self.gemm_poly(b, &t.stride, &mut ovf)?;
        let k = self.id();
        let v = |s: &str| format!("%tr{k}.{s}");
        let l = |s: &str| format!("tr{k}.{s}");
        // Tramos enteros, y anchos que llenan un bloque.
        let mut bad = v("small");
        emit(b, format!("{bad} = icmp ult i64 {rows}, {MIN_ROWS}"));
        let mut also = |b: &mut Body, s: &mut Self, c: String| {
            let r = s.tmp("trb");
            emit(b, format!("{r} = or i1 {bad}, {c}"));
            bad = r;
        };
        for o in ovf.into_iter().flatten() {
            also(b, self, o);
        }
        if let Some(run) = &run {
            emit(b, format!("{} = icmp ult i64 {run}, {MIN_ROWS}", v("thin")));
            also(b, self, v("thin"));
        }
        let pre = b.cur.clone();
        emit(b, format!("br i1 {bad}, label %{}, label %{}", l("done"), l("in")));
        block(b, &l("in"));
        emit(b, format!("{} = udiv i64 {hi}, {rows}", v("q1")));
        let (mut q0, mut begin) = ("0".to_string(), "0".to_string());
        if lo != "0" {
            // Hasta el primer tramo entero, de uno en uno.
            q0 = v("q0");
            emit(b, format!("{} = udiv i64 {lo}, {rows}", v("ql")));
            emit(b, format!("{} = mul i64 {}, {rows}", v("low"), v("ql")));
            emit(b, format!("{} = icmp ne i64 {}, {lo}", v("cut"), v("low")));
            emit(b, format!("{} = zext i1 {} to i64", v("up"), v("cut")));
            emit(b, format!("{q0} = add nuw i64 {}, {}", v("ql"), v("up")));
            emit(b, format!("{} = mul i64 {q0}, {rows}", v("first")));
            let head = self.umin(b, &v("first"), hi);
            self.whole = true;
            let done = self.gen_slice_loop_g(b, lp, Some(lo), Some(&head), None, None);
            self.whole = false;
            done?;
            begin = head;
        }
        emit(b, format!("{} = icmp ult i64 {q0}, {}", v("some"), v("q1")));
        let ph = b.cur.clone();
        emit(b, format!("br i1 {}, label %{}, label %{}", v("some"), l("run"), l("done")));
        block(b, &l("run"));
        emit(b, format!("{} = phi i64 [ {q0}, %{ph} ], [ {}, %{} ]", v("q"), v("next"), l("go")));
        emit(b, format!("{} = mul nuw i64 {}, {rows}", v("e"), v("q")));
        emit(b, format!("{} = sub nuw i64 {}, {}", v("left"), v("q1"), v("q")));
        let cols = if let Some(run) = &run {
            emit(b, format!("{} = urem i64 {}, {run}", v("in.run"), v("q")));
            emit(b, format!("{} = sub nuw i64 {run}, {}", v("to.end"), v("in.run")));
            self.umin(b, &v("to.end"), &v("left"))
        } else {
            v("left")
        };
        // Índice del primer elemento del bloque, y el último dentro de `x`.
        b.vals.insert(lp.idx_var.clone(), V::S(v("e"), TypeExpr::u64_wrap()));
        for &id in &self.module.region(lp.body).nodes {
            let node = self.module.node(id).clone();
            self.cur_node = Some(id);
            let vals = self.gen_node(b, &node)?;
            for (name, x) in node.bindings.iter().zip(vals) {
                b.vals.insert(name.clone(), x);
            }
        }
        let Some(V::S(base, _)) = b.vals.get(&t.index).cloned() else { return Err(self.err("transposition index")) };
        let mut ovf = Some(Vec::new());
        emit(b, format!("{} = sub i64 {rows}, 1", v("r1")));
        let far = self.gemm_mul(b, &v("r1"), &stride, &mut ovf);
        let far = self.gemm_add(b, &far, &base, &mut ovf);
        let far = self.gemm_add(b, &far, &cols, &mut ovf);
        let mut ok = v("fits");
        emit(b, format!("{ok} = icmp ule i64 {far}, {}", t.slice.len));
        for o in ovf.into_iter().flatten() {
            let [n, r] = ["trn", "tra"].map(|n| self.tmp(n));
            emit(b, format!("{n} = xor i1 {o}, true"));
            emit(b, format!("{r} = and i1 {ok}, {n}"));
            ok = r;
        }
        let run_end = b.cur.clone();
        emit(b, format!("br i1 {ok}, label %{}, label %{}", l("go"), l("done")));
        block(b, &l("go"));
        emit(b, format!("{} = getelementptr inbounds {lt}, ptr {src}, i64 {base}", v("from")));
        emit(b, format!("{} = getelementptr inbounds {lt}, ptr {dst}, i64 {}", v("to"), v("e")));
        let kernel = Self::transpose_kernel(&mut self.decls, mem_bytes(lt), [stride.as_str(), rows.as_str(), rows.as_str()], false);
        emit(b, format!("call void @{kernel}(ptr {}, i64 {stride}, i64 {rows}, i64 {cols}, ptr {}, i64 {rows})", v("from"), v("to")));
        emit(b, format!("{} = add nuw i64 {}, {cols}", v("next"), v("q")));
        emit(b, format!("{} = mul nuw i64 {}, {rows}", v("end"), v("next")));
        emit(b, format!("{} = icmp ult i64 {}, {}", v("more"), v("next"), v("q1")));
        emit(b, format!("br i1 {}, label %{}, label %{}", v("more"), l("run"), l("done")));
        block(b, &l("done"));
        emit(b, format!("{} = phi i64 [ {lo}, %{pre} ], [ {begin}, %{ph} ], [ {}, %{run_end} ], [ {}, %{} ]", v("rest"), v("e"), v("end"), l("go")));
        self.chosen.push(Strategy::Transpose);
        Ok(v("rest"))
    }

    /// `dst[d·step + r] = src[r·stride + d]` para `r < rows` y `d < cols`, con elementos de
    /// `w` bytes. Bloques de N × N en registros, varios seguidos por línea de caché.
    ///
    /// Cada juego de medidas conocidas (`stride`, `rows`, `step`) tiene su copia con ellas
    /// puestas: con una sola para todos, LLVM deja de propagarlas y cuesta un 22 % más en
    /// x86-64. Quien transponga trozos cortos pasa las tres vacías y comparte la general.
    ///
    /// Con `bands`, un bloque de filas cada vez por todas las columnas, en vez de una línea de
    /// caché de cada fila: lo mejor si la entrada y la salida caben en la L2.
    pub(super) fn transpose_kernel(decls: &mut BTreeSet<String>, w: u64, sizes: [&str; 3], bands: bool) -> String {
        let known = sizes.map(|v| v.parse::<u64>().ok());
        let mut name = format!("osir.transpose{}{}", w * 8, if bands { ".bands" } else { "" });
        if known.iter().any(Option::is_some) {
            for v in known {
                let _ = write!(name, ".{}", v.map_or("x".to_string(), |v| v.to_string()));
            }
        }
        let (n, et) = match w {
            1 => (16u64, "i8"),
            2 => (8, "i16"),
            4 => (8, "float"),
            _ => (4, "double"),
        };
        let vt = format!("<{n} x {et}>");
        // En Zen 2, un bucle de bloques a caballo entre dos líneas cuesta 1,15×.
        let align = loop_align();
        let aligned = if align.is_empty() {
            ""
        } else {
            decls.insert(format!("!896 = distinct !{{!896{align}}}"));
            ", !llvm.loop !896"
        };
        let mut s = String::new();
        let mut p = |l: String| {
            s.push_str(&l);
            s.push('\n');
        };
        p(format!("define internal void @{name}(ptr noalias readonly %src, i64 %stride, i64 %rows, i64 %cols, ptr noalias %dst, i64 %step) nounwind {{"));
        p("entry:".into());
        p("  br label %pass".into());
        // Pasadas de PASS filas.
        p("pass:".into());
        p("  %rb = phi i64 [ 0, %entry ], [ %re, %pass.end ]".into());
        p("  %left = sub nuw i64 %rows, %rb".into());
        p(format!("  %now = call i64 @llvm.umin.i64(i64 %left, i64 {})", if bands { n } else { PASS }));
        p("  %re = add nuw i64 %rb, %now".into());
        p(format!("  %blk = and i64 %now, -{n}"));
        p("  %rv = add nuw i64 %rb, %blk".into());
        p("  %no.blk = icmp eq i64 %blk, 0".into());
        p("  br label %w0".into());
        // Grupos de columnas: los de una línea de caché y luego los de un bloque.
        let widths = if bands { vec![n] } else { vec![LINE / w, n] };
        let last = widths.len() - 1;
        for (g, width) in widths.into_iter().enumerate() {
            let after = if g < last { "w1".to_string() } else { "ones".to_string() };
            p(format!("w{g}:"));
            let from = if g == 0 { "0".to_string() } else { "%d0".to_string() };
            let pre = if g == 0 { "pass" } else { "w0" };
            p(format!("  %d{g} = phi i64 [ {from}, %{pre} ], [ %d{g}.n, %w{g}.end ]"));
            p(format!("  %d{g}.n = add nuw i64 %d{g}, {width}"));
            p(format!("  %d{g}.out = icmp ugt i64 %d{g}.n, %cols"));
            p(format!("  br i1 %d{g}.out, label %{after}, label %w{g}.in"));
            p(format!("w{g}.in:"));
            p(format!("  %d{g}.m = mul i64 %d{g}, %step"));
            p(format!("  %d{g}.o = add i64 %d{g}.m, %rb"));
            p(format!("  %d{g}.p = getelementptr inbounds {et}, ptr %dst, i64 %d{g}.o"));
            p(format!("  br i1 %no.blk, label %w{g}.end, label %w{g}.r"));
            p(format!("w{g}.r:"));
            if bands {
                p(format!("  %r{g} = add nuw i64 %rb, 0"));
            } else {
                p(format!("  %r{g} = phi i64 [ %rb, %w{g}.in ], [ %r{g}.n, %w{g}.r ]"));
            }
            p(format!("  %at{g} = sub nuw i64 %r{g}, %rb"));
            for i in 0..n {
                p(format!("  %s{g}.{i} = add nuw i64 %r{g}, {i}"));
                p(format!("  %s{g}.{i}.m = mul i64 %s{g}.{i}, %stride"));
                p(format!("  %s{g}.{i}.o = add i64 %s{g}.{i}.m, %d{g}"));
                p(format!("  %s{g}.{i}.p = getelementptr inbounds {et}, ptr %src, i64 %s{g}.{i}.o"));
            }
            for c in 0..width / n {
                let at = |x: String| format!("%x{g}.{c}.{x}");
                let mut v: Vec<String> = Vec::new();
                for i in 0..n {
                    let r = at(format!("l{i}"));
                    p(format!("  {r}.p = getelementptr inbounds {et}, ptr %s{g}.{i}.p, i64 {}", c * n));
                    p(format!("  {r} = load {vt}, ptr {r}.p, align {w}"));
                    v.push(r);
                }
                let mut mix = |name: String, a: &str, b: &str, pick: &dyn Fn(u64) -> u64| {
                    let mask: Vec<String> = (0..n).map(|j| format!("i32 {}", pick(j))).collect();
                    let r = at(name);
                    p(format!("  {r} = shufflevector {vt} {a}, {vt} {b}, <{n} x i32> <{}>", mask.join(", ")));
                    r
                };
                if w >= 4 {
                    // Dentro de cada mitad de 128 bits, y al final se cruzan las mitades.
                    let q = n / 2;
                    let low = |j: u64| j / q * q + j % q / 2 + if j.is_multiple_of(2) { 0 } else { n };
                    let mut t: Vec<String> = Vec::new();
                    for i in 0..n / 2 {
                        let (x, y) = (&v[2 * i as usize], &v[2 * i as usize + 1]);
                        t.push(mix(format!("t{i}l"), x, y, &low));
                        t.push(mix(format!("t{i}h"), x, y, &|j| low(j) + q / 2));
                    }
                    if w == 4 {
                        let pair = |j: u64| j / 4 * 4 + j % 2 + if j % 4 < 2 { 0 } else { n };
                        let mut u: Vec<String> = Vec::new();
                        for h in 0..2usize {
                            for k in 0..2 {
                                let (x, y) = (&t[4 * h + k], &t[4 * h + k + 2]);
                                u.push(mix(format!("u{h}{k}l"), x, y, &pair));
                                u.push(mix(format!("u{h}{k}h"), x, y, &|j| pair(j) + 2));
                            }
                        }
                        t = u;
                    }
                    let half = |j: u64| if j < q { j } else { n + j - q };
                    let h = t.len() / 2;
                    v = (0..2usize).flat_map(|top| (0..h).map(move |i| (top, i))).map(|(top, i)| mix(format!("c{top}{i}"), &t[i], &t[i + h], &|j| half(j) + if top == 1 { q } else { 0 })).collect();
                } else {
                    // Cada ronda entrelaza la fila `i` con la `i + N/2`.
                    for round in 0..n.ilog2() {
                        let h = v.len() / 2;
                        v = (0..h)
                            .flat_map(|i| {
                                let lo = mix(format!("z{round}.{i}l"), &v[i], &v[i + h], &|j| j / 2 + if j.is_multiple_of(2) { 0 } else { n });
                                let hi = mix(format!("z{round}.{i}h"), &v[i], &v[i + h], &|j| n / 2 + j / 2 + if j.is_multiple_of(2) { 0 } else { n });
                                [lo, hi]
                            })
                            .collect();
                    }
                }
                for (j, x) in v.iter().enumerate() {
                    let r = at(format!("o{j}"));
                    if !bands {
                        p(format!("  {r}.m = mul i64 %step, {}", c * n + j as u64));
                        p(format!("  {r}.i = add i64 {r}.m, %at{g}"));
                        p(format!("  {r}.p = getelementptr inbounds {et}, ptr %d{g}.p, i64 {r}.i"));
                    } else if j == 0 {
                        p(format!("  {r}.p = getelementptr inbounds {et}, ptr %d{g}.p, i64 0"));
                    } else {
                        // De una fila de la salida a la siguiente: un producto por fila y bloque
                        // cuesta tanto como barajarlo.
                        p(format!("  {r}.p = getelementptr inbounds {et}, ptr {}.p, i64 %step", at(format!("o{}", j - 1))));
                    }
                    p(format!("  store {vt} {x}, ptr {r}.p, align {w}"));
                }
            }
            if bands {
                p(format!("  br label %w{g}.end"));
            } else {
                p(format!("  %r{g}.n = add nuw i64 %r{g}, {n}"));
                p(format!("  %r{g}.f = icmp eq i64 %r{g}.n, %rv"));
                p(format!("  br i1 %r{g}.f, label %w{g}.end, label %w{g}.r{aligned}"));
            }
            p(format!("w{g}.end:"));
            p(format!("  br label %w{g}{}", if bands { aligned } else { "" }));
        }
        // Columnas sueltas de las filas en bloques y filas sueltas enteras.
        // Sin filas sueltas, las columnas en bloques ya están: ni se recorren.
        p("ones:".into());
        p("  %r.even = icmp eq i64 %rv, %re".into());
        p(format!("  %c.from = select i1 %r.even, i64 %d{last}, i64 0"));
        p("  br label %one.c".into());
        p("one.c:".into());
        p("  %c = phi i64 [ %c.from, %ones ], [ %c.n, %one.next ]".into());
        p("  %c.out = icmp uge i64 %c, %cols".into());
        p("  br i1 %c.out, label %pass.end, label %one.in".into());
        p("one.in:".into());
        p(format!("  %c.done = icmp ult i64 %c, %d{last}"));
        p("  %r.from = select i1 %c.done, i64 %rv, i64 %rb".into());
        p("  %c.m = mul i64 %c, %step".into());
        p("  %r.none = icmp eq i64 %r.from, %re".into());
        p("  br i1 %r.none, label %one.next, label %one.r".into());
        p("one.r:".into());
        p("  %r = phi i64 [ %r.from, %one.in ], [ %r.n, %one.r ]".into());
        p("  %y.m = mul i64 %r, %stride".into());
        p("  %y.i = add i64 %y.m, %c".into());
        p(format!("  %y.p = getelementptr inbounds {et}, ptr %src, i64 %y.i"));
        p(format!("  %y = load {et}, ptr %y.p, align {w}"));
        p("  %z.i = add i64 %c.m, %r".into());
        p(format!("  %z.p = getelementptr inbounds {et}, ptr %dst, i64 %z.i"));
        p(format!("  store {et} %y, ptr %z.p, align {w}"));
        p("  %r.n = add nuw i64 %r, 1".into());
        p("  %r.f = icmp eq i64 %r.n, %re".into());
        p("  br i1 %r.f, label %one.next, label %one.r".into());
        p("one.next:".into());
        p("  %c.n = add nuw i64 %c, 1".into());
        p("  br label %one.c".into());
        p("pass.end:".into());
        p("  %all = icmp eq i64 %re, %rows".into());
        p("  br i1 %all, label %exit, label %pass".into());
        p("exit:".into());
        p("  ret void".into());
        p("}".into());
        decls.insert("declare i64 @llvm.umin.i64(i64, i64)".into());
        // Las medidas conocidas, dentro del cuerpo; la cabecera es la misma para todas.
        let (head, body) = s.split_once('\n').expect("cabecera del núcleo");
        let mut body = body.to_string();
        for (param, v) in ["%stride", "%rows", "%step"].iter().zip(known) {
            if let Some(v) = v {
                body = body.replace(&format!("{param},"), &format!("{v},")).replace(&format!("{param}\n"), &format!("{v}\n"));
            }
        }
        decls.insert(format!("{head}\n{body}"));
        name
    }
}
