//! Prefijos de enteros (`theta_seq` con `acc = acc ⊕ x[i]`) por registros enteros.
//!
//! La operación es asociativa sobre enteros, así que el prefijo de un registro se calcula
//! con desplazamientos de 1, 2, 4… carriles y luego se le suma lo acumulado. La cadena
//! entre vueltas es una sola operación por registro, en vez de una por elemento. Los
//! elementos que sobran los hace el bucle escalar, que sigue desde lo acumulado.

use super::*;

/// Bits de un registro: 256 con AVX2 y 128 en los demás.
pub(super) fn lane_bits() -> u32 {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::is_x86_64() && std::arch::is_x86_feature_detected!("avx2") {
        return 256;
    }
    128
}

/// `acc = acc ⊕ x[i]`, con `x[i]` ensanchado si hace falta.
struct Shape {
    op: &'static str,
    /// Neutro de `op`.
    neutral: String,
    ty: &'static str,
    /// Tipo del elemento leído, si es más corto, y la instrucción que lo ensancha.
    narrow: Option<(&'static str, &'static str)>,
    /// Escribe lo acumulado antes de sumar el elemento.
    exclusive: bool,
}

fn shape(module: &Module, lp: &LoopParts, elem: &TypeExpr, out: &TypeExpr) -> Option<Shape> {
    let (LoopKind::Seq, Some(acc), Some(x)) = (lp.kind, &lp.acc_var, &lp.elem_var) else {
        return None;
    };
    let TypeExpr::Int { signed, width, .. } = lp.acc_ty.as_ref().unwrap_or(out) else {
        return None;
    };
    let reg = module.region(lp.body);
    let (cast, id) = match reg.nodes.as_slice() {
        [id] => (None, *id),
        [c, id] => (Some(*c), *id),
        _ => return None,
    };
    let TypeExpr::Int { signed: es, width: ew, .. } = elem else {
        return None;
    };
    let (mut term, mut narrow) = (x.as_str(), None);
    if let Some(c) = cast {
        let node = module.node(c);
        let (NodeKind::Cast { value: Expr::Var(v), target_ty: TypeExpr::Int { width: to, sem, .. }, .. }, [dst]) = (&node.kind, node.bindings.as_slice()) else {
            return None;
        };
        if v != x || to != width || int_bits(*to) < int_bits(*ew) || *sem != IntSem::Wrap {
            return None;
        }
        term = dst;
        narrow = (to != ew).then(|| (int_lty(*ew), if *es { "sext" } else { "zext" }));
    } else if ew != width {
        return None;
    }
    let node = module.node(id);
    let (NodeKind::PrimOp { name, args, sem }, [sum]) = (&node.kind, node.bindings.as_slice()) else {
        return None;
    };
    let [Expr::Var(l), Expr::Var(r)] = args.as_slice() else {
        return None;
    };
    if !((l == acc && r == term) || (r == acc && l == term)) {
        return None;
    }
    let (prefix, op) = name.split_once('.')?;
    if !matches!(prefix_scalar(prefix)?, TypeExpr::Int { signed: s, width: w, .. } if s == *signed && w == *width) {
        return None;
    }
    let bits = int_bits(*width);
    let top = if *signed { (1i128 << (bits - 1)) - 1 } else { -1 };
    let (op, neutral) = match op {
        "add" if matches!(sem, Some(OpSem::Int(IntSem::Wrap))) => ("add", 0),
        "xor" => ("xor", 0),
        "or" => ("or", 0),
        "and" => ("and", -1),
        "min" => (if *signed { "smin" } else { "umin" }, top),
        "max" => (if *signed { "smax" } else { "umax" }, if *signed { -top - 1 } else { 0 }),
        _ => return None,
    };
    let Terminator::Yield(items) = &reg.term else {
        return None;
    };
    let [(_, Expr::Var(write)), (_, Expr::Var(next))] = items.as_slice() else {
        return None;
    };
    (next == sum && (write == sum || write == acc)).then(|| Shape {
        op,
        neutral: neutral.to_string(),
        ty: int_lty(*width),
        narrow,
        exclusive: write == acc,
    })
}

impl Em<'_> {
    /// Hace los registros enteros de `[lo, hi)` y devuelve por dónde sigue el bucle
    /// escalar y con qué acumulado.
    pub(super) fn scan_prefix(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), acc: &str, input: Option<&SliceV>, out: &SliceV) -> Option<(String, String)> {
        let input = input?;
        let plain = |s: &SliceV| s.atomic.is_none();
        if !lp.extra_accs.is_empty() || lp.segment.is_some() || lp.spans.is_some() || b.spec.is_some() || self.nt == Some(true) || !self.writes_apart(b, lp, out) || !plain(input) || !plain(out) {
            return None;
        }
        let (Mem::Scalar(from), Mem::Scalar(to)) = (&input.mem, &out.mem) else {
            return None;
        };
        let s = shape(self.module, lp, &input.elem, &out.elem)?;
        let bits = bit_width(s.ty);
        if mem_ty(&out.elem) != Some(s.ty) {
            return None;
        }
        // Con dos carriles por registro sale igual que de uno en uno.
        let n = lane_bits() / bits;
        if n < 4 || bits > 64 {
            return None;
        }
        let vt = format!("<{n} x {}>", s.ty);
        self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
        let p = format!("vp{}", self.id());
        let pre = b.cur.clone();
        emit(b, format!("%{p}.n = call i64 @llvm.usub.sat.i64(i64 {hi}, i64 {lo})"));
        emit(b, format!("%{p}.whole = and i64 %{p}.n, -{n}"));
        emit(b, format!("%{p}.none = icmp eq i64 %{p}.whole, 0"));
        emit(b, format!("br i1 %{p}.none, label %{p}.join, label %{p}.ph"));
        block(b, &format!("{p}.ph"));
        emit(b, format!("%{p}.end = add i64 {lo}, %{p}.whole"));
        emit(b, format!("%{p}.seed = insertelement {vt} poison, {} {acc}, i32 0", s.ty));
        emit(b, format!("%{p}.c0 = shufflevector {vt} %{p}.seed, {vt} poison, <{n} x i32> zeroinitializer"));
        // El exclusivo es el inclusivo una posición más allá. Así se escriben todos los
        // registros menos el último, que se saldría.
        let (stop, last) = if s.exclusive { (format!("%{p}.stop"), format!("{p}.tail")) } else { (format!("%{p}.end"), format!("{p}.done")) };
        if s.exclusive {
            emit(b, format!("%{p}.stop = sub i64 %{p}.end, {n}"));
            emit(b, format!("%{p}.first = getelementptr inbounds {}, ptr {to}, i64 {lo}", s.ty));
            emit(b, format!("store {} {acc}, ptr %{p}.first, align {}", s.ty, bits / 8));
            emit(b, format!("%{p}.one = icmp eq i64 %{p}.stop, {lo}"));
            emit(b, format!("br i1 %{p}.one, label %{last}, label %{p}.loop"));
        } else {
            emit(b, format!("br label %{p}.loop"));
        }
        block(b, &format!("{p}.loop"));
        emit(b, format!("%{p}.i = phi i64 [ {lo}, %{p}.ph ], [ %{p}.in, %{p}.loop ]"));
        emit(b, format!("%{p}.c = phi {vt} [ %{p}.c0, %{p}.ph ], [ %{p}.cn, %{p}.loop ]"));
        self.prefix_block(b, &s, &p, (from, to), n, s.exclusive);
        emit(b, format!("%{p}.in = add nuw i64 %{p}.i, {n}"));
        emit(b, format!("%{p}.fin = icmp eq i64 %{p}.in, {stop}"));
        emit(b, format!("br i1 %{p}.fin, label %{last}, label %{p}.loop{}", align_loop(&mut self.decls)));
        let mut total = format!("%{p}.cn");
        if s.exclusive {
            let q = format!("{p}t");
            block(b, &last);
            emit(b, format!("%{q}.i = phi i64 [ {lo}, %{p}.ph ], [ %{p}.in, %{p}.loop ]"));
            emit(b, format!("%{q}.c = phi {vt} [ %{p}.c0, %{p}.ph ], [ %{p}.cn, %{p}.loop ]"));
            self.prefix_block(b, &s, &q, (from, to), n, false);
            emit(b, format!("br label %{p}.done"));
            total = format!("%{q}.cn");
        }
        block(b, &format!("{p}.done"));
        emit(b, format!("%{p}.last = extractelement {vt} {total}, i32 0"));
        emit(b, format!("br label %{p}.join"));
        block(b, &format!("{p}.join"));
        emit(b, format!("%{p}.lo = phi i64 [ {lo}, %{pre} ], [ %{p}.end, %{p}.done ]"));
        emit(b, format!("%{p}.acc = phi {} [ {acc}, %{pre} ], [ %{p}.last, %{p}.done ]", s.ty));
        if !self.chosen.contains(&Strategy::VectorPrefix) {
            self.chosen.push(Strategy::VectorPrefix);
        }
        Some((format!("%{p}.lo"), format!("%{p}.acc")))
    }

    /// Un registro del prefijo: lee desde `%p.i`, escribe el resultado y deja en `%p.cn` lo
    /// acumulado, que empezó en `%p.c`. Con `ahead` escribe el inclusivo una posición más allá.
    fn prefix_block(&mut self, b: &mut Body, s: &Shape, p: &str, (from, to): (&str, &str), n: u32, ahead: bool) {
        let bits = bit_width(s.ty);
        let vt = format!("<{n} x {}>", s.ty);
        let half = 128 / bits; // carriles que se desplazan juntos con una instrucción
        let list = |f: &dyn Fn(u32) -> u32| (0..n).map(|j| format!("i32 {}", f(j))).collect::<Vec<_>>().join(", ");
        let neutral = format!("<{}>", vec![format!("{} {}", s.ty, s.neutral); n as usize].join(", "));
        if s.op.len() == 4 {
            self.decl(format!("declare {vt} @llvm.{}.v{n}{}({vt}, {vt})", s.op, s.ty));
        }
        let join = |x: &str, y: &str| {
            if s.op.len() == 4 { format!("call {vt} @llvm.{}.v{n}{}({vt} {x}, {vt} {y})", s.op, s.ty) } else { format!("{} {vt} {x}, {y}", s.op) }
        };
        let mt = s.narrow.map_or(s.ty, |(t, _)| t);
        emit(b, format!("%{p}.from = getelementptr inbounds {mt}, ptr {from}, i64 %{p}.i"));
        emit(b, format!("%{p}.x = load <{n} x {mt}>, ptr %{p}.from, align {}", mem_bytes(mt)));
        let mut v = format!("%{p}.x");
        if let Some((t, ext)) = s.narrow {
            emit(b, format!("%{p}.w = {ext} <{n} x {t}> {v} to {vt}"));
            v = format!("%{p}.w");
        }
        let x = v.clone();
        let step = |b: &mut Body, name: String, v: &str, mask: String| {
            emit(b, format!("%{p}.{name}s = shufflevector {vt} {neutral}, {vt} {v}, <{n} x i32> <{mask}>"));
            emit(b, format!("%{p}.{name} = {}", join(v, &format!("%{p}.{name}s"))));
            format!("%{p}.{name}")
        };
        let mut k = 1;
        while k < half.min(n) {
            v = step(b, format!("s{k}"), &v, list(&|j| if j % half < k { j } else { n + j - k }));
            k *= 2;
        }
        if n > half {
            // Repetir el último de la primera mitad y luego pasarlo a la segunda, como dos
            // mitades de 128 bits: de una vez, LLVM añade una mezcla que no hace falta.
            let halves = format!("<4 x i{}>", n * bits / 4);
            let last = (0..n).map(|j| if j < half { format!("i32 {}", half - 1) } else { "i32 poison".into() }).collect::<Vec<_>>().join(", ");
            emit(b, format!("%{p}.hl = shufflevector {vt} {v}, {vt} poison, <{n} x i32> <{last}>"));
            emit(b, format!("%{p}.hq = bitcast {vt} %{p}.hl to {halves}"));
            emit(b, format!("%{p}.hz = shufflevector {halves} bitcast ({vt} {neutral} to {halves}), {halves} %{p}.hq, <4 x i32> <i32 0, i32 1, i32 4, i32 5>"));
            emit(b, format!("%{p}.hs = bitcast {halves} %{p}.hz to {vt}"));
            emit(b, format!("%{p}.h = {}", join(&v, &format!("%{p}.hs"))));
            v = format!("%{p}.h");
        }
        let undo = match s.op {
            "add" => Some("sub"),
            "xor" => Some("xor"),
            _ => None,
        };
        let c = format!("%{p}.c");
        match undo {
            _ if !s.exclusive || ahead => emit(b, format!("%{p}.o = {}", join(&v, &c))),
            // Sin el propio elemento: se quita del inclusivo, que no cruza carriles.
            Some(undo) => {
                emit(b, format!("%{p}.i1 = {}", join(&v, &c)));
                emit(b, format!("%{p}.o = {undo} {vt} %{p}.i1, {x}"));
            }
            None => {
                emit(b, format!("%{p}.sh = shufflevector {vt} {neutral}, {vt} {v}, <{n} x i32> <{}>", list(&|j| if j == 0 { 0 } else { n + j - 1 })));
                emit(b, format!("%{p}.o = {}", join(&format!("%{p}.sh"), &c)));
            }
        }
        let at = if ahead { format!("%{p}.i1") } else { format!("%{p}.i") };
        if ahead {
            emit(b, format!("{at} = add nuw i64 %{p}.i, 1"));
        }
        emit(b, format!("%{p}.to = getelementptr inbounds {}, ptr {to}, i64 {at}", s.ty));
        emit(b, format!("store {vt} %{p}.o, ptr %{p}.to, align {}", bits / 8));
        // Lo acumulado avanza con el último del prefijo, sin esperar a lo escrito.
        emit(b, format!("%{p}.l = shufflevector {vt} {v}, {vt} poison, <{n} x i32> <{}>", list(&|_| n - 1)));
        emit(b, format!("%{p}.cn = {}", join(&format!("%{p}.c"), &format!("%{p}.l"))));
    }
}
