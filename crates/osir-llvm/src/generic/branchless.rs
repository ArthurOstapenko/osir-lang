//! Primitivas sin saltos, para que LLVM vectorice el bucle que las contiene.
//!
//! - **Fallos acumulados.** En un bucle paralelo de operaciones puras, cada operación
//!   que puede atrapar deja una *palabra de fallo* (con el signo puesto, o distinta de
//!   cero, si falló) y el bucle las junta con `or`. Se atrapa al terminar el bucle,
//!   antes de cualquier otro efecto. Con un salto por elemento LLVM no vectoriza.
//! - **`f16` en x86-64 sin AVX512-FP16.** LLVM hace en `half`, de uno en uno, lo que
//!   sabe estrechar a `half`. Aquí se opera con los bits como enteros o en `f32`. `fma`
//!   se redondea una sola vez: la de LLVM 18 pasa por `f32` y redondea dos.
//! - **División entera de hasta 32 bits.** x86 no divide vectores de enteros, pero el
//!   cociente truncado en `f32` (hasta 16 bits) o `f64` (32 bits) es exacto: `x/y` dista
//!   del entero siguiente al menos `2^-17` o `2^-33` en términos relativos.
//! - **`min` y `max` de flotantes en x86-64.** `vminps` no trata ni los NaN ni el signo del
//!   cero, y LLVM lo arregla con tres mezclas. Aquí sale de comparar en los dos sentidos.
//!   En una reducción, el NaN y el signo van en acumuladores aparte o se codifican
//!   en la clave entera del máximo.
use super::*;
use crate::half::soft_half;

/// Acumuladores de fallo del bucle que se está generando.
#[derive(Default)]
pub(super) struct Defer {
    accs: Vec<Acc>,
}

struct Acc {
    lt: &'static str,
    /// Falla si queda negativo; si no, falla si queda distinto de cero.
    sign: bool,
    phi: String,
    last: String,
}

const MARK: &str = "  ; fallos acumulados\n";

/// Operaciones por `clz` de 64 bits, contándolo, con las que aún compensa no vectorizar. En AVX2
/// caben cuatro carriles y basta una más para que deje de compensar.
fn clz_alone() -> usize { if neon() { 10 } else { 1 } }

/// ¿Hay `clz` vectorial de 64 bits? Solo con AVX-512CD.
fn wide_clz() -> bool {
    if !crate::arch::is_x86_64() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx512cd");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Lo emitido desde la cabecera del bucle `f`.
fn loop_text<'a>(b: &'a Body, f: &Frame) -> Option<&'a str> {
    b.out.rfind(&format!("\n{}:\n", f.l_loop)).map(|at| &b.out[at + 1..])
}

#[inline]
fn x86() -> bool { crate::arch::is_x86_64() }
#[inline]
fn neon() -> bool { crate::arch::is_aarch64() }

/// ¿Se separa la reducción `op` sobre `ty` en tres acumuladores?
pub(super) fn splits_extremes(op: ReduceOp, ty: &TypeExpr) -> bool {
    x86() && matches!(op, ReduceOp::Min | ReduceOp::Max) && matches!(ty, TypeExpr::Float { width: FloatWidth::F32 | FloatWidth::F64, .. })
}

/// Valor de una constante flotante de LLVM escrita como `0x…`.
fn constant(x: &str) -> Option<f64> {
    u64::from_str_radix(x.strip_prefix("0x")?, 16).ok().map(f64::from_bits)
}

/// Entero del ancho del flotante `lt`.
fn int_of(lt: &str) -> &'static str {
    if lt == "double" { "i64" } else { "i32" }
}

fn is_half(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { width: FloatWidth::F16, .. })
}

impl Em<'_> {
    // -----------------------------------------------------------------------
    // Fallos acumulados
    // -----------------------------------------------------------------------

    /// El cuerpo de `lp` solo tiene operaciones puras y lecturas `s[i]` con la variable
    /// del bucle, y alguna puede atrapar: sus fallos se pueden acumular. Solo en bucles
    /// paralelos, donde el orden de las escrituras no es observable.
    pub(super) fn defers_traps(&self, b: &Body, lp: &LoopParts) -> bool {
        if b.spec.is_some()
            || b.defer.is_some()
            || lp.segment.is_some()
            || lp.spans.is_some()
            || !lp.extra_accs.is_empty()
        {
            return false;
        }
        match (&lp.kind, &lp.acc_ty) {
            (LoopKind::Map | LoopKind::For, _) => {}
            // La suma `trap` atrapa según el orden: su salto se queda.
            (LoopKind::Reduce(ReduceOp::Add | ReduceOp::Mul), Some(TypeExpr::Int { sem: IntSem::Trap, .. })) => return false,
            (LoopKind::Reduce(_), _) => {}
            _ => return false,
        }
        let plain = |e: &Expr| self.reads_only_iv(b, e, &lp.idx_var);
        let reg = self.module.region(lp.body);
        let mut any = false;
        // Lo que hace cada valor del cuerpo si se desborda, para las operaciones que no lo dicen.
        let mut sems: HashMap<&str, IntSem> = HashMap::new();
        let int = |t: &TypeExpr| if let TypeExpr::Int { sem, .. } = t { Some(*sem) } else { None };
        sems.insert(&lp.idx_var, IntSem::Wrap);
        if let (Some(v), Some(Expr::Var(s))) = (&lp.elem_var, &lp.in_slice)
            && let Some(V::Slice(sv)) = b.vals.get(s)
            && let Some(s) = int(&sv.elem)
        {
            sems.insert(v, s);
        }
        if let (Some(v), Some(s)) = (&lp.acc_var, lp.acc_ty.as_ref().and_then(int)) {
            sems.insert(v, s);
        }
        for &nid in &reg.nodes {
            let kind = &self.module.node(nid).kind;
            let mut ok = true;
            for_each_expr_in_kind(kind, &mut |e| ok &= plain(e));
            let of = |e: &Expr| match e {
                Expr::Lit(_, t) => t.as_ref().and_then(int),
                Expr::Var(v) => sems.get(v.as_str()).copied().or_else(|| match b.vals.get(v) {
                    Some(V::S(_, t)) => int(t),
                    _ => None,
                }),
                Expr::Index(s, _) => match &**s {
                    Expr::Var(v) => match b.vals.get(v) {
                        Some(V::Slice(sv)) => int(&sv.elem),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            let made = match kind {
                NodeKind::Const { ty, .. } => int(ty),
                NodeKind::Cast { target_ty, .. } => int(target_ty),
                NodeKind::PrimOp { sem: Some(OpSem::Int(s)), .. } => Some(*s),
                NodeKind::PrimOp { args, .. } => args.iter().find_map(of),
                _ => None,
            };
            match kind {
                NodeKind::Const { .. } => {}
                NodeKind::Cast { target_ty, .. } => match target_ty {
                    TypeExpr::Int { width: IntWidth::W128, .. } => return false,
                    TypeExpr::Int { sem, .. } => any |= *sem != IntSem::Sat,
                    _ => {}
                },
                NodeKind::PrimOp { name, sem, .. } => {
                    let Some((prefix, op)) = name.split_once('.') else {
                        ok &= name == "select";
                        if !ok {
                            return false;
                        }
                        continue;
                    };
                    if let Some(TypeExpr::Int { width, .. }) = prefix_scalar(prefix) {
                        let trap = matches!(sem, Some(OpSem::Int(IntSem::Trap)));
                        let div = matches!(op, "div" | "rem");
                        // Sin decirlo la operación, manda el tipo del operando. Si no se sabe, no se difiere.
                        let may = trap || !matches!(made, Some(IntSem::Wrap | IntSem::Sat)) && matches!(op, "add" | "sub" | "mul" | "shl" | "shr" | "neg" | "abs");
                        if (may || div) && width == IntWidth::W128
                            || may && op == "mul" && width == IntWidth::W64
                            || div && (!x86() || width == IntWidth::W64)
                        {
                            return false;
                        }
                        any |= trap || div;
                    }
                }
                _ => return false,
            }
            if !ok {
                return false;
            }
            if let (Some(s), [name]) = (made, self.module.node(nid).bindings.as_slice()) {
                sems.insert(name, s);
            }
        }
        let Terminator::Yield(items) = &reg.term else {
            return false;
        };
        any && items.iter().all(|(_, e)| plain(e))
    }

    /// `minimum` o `maximum` de `f32` y `f64` en x86-64. `vminps(x, y)` es `x < y ? x : y`:
    /// con un NaN o con dos ceros da el segundo. Con los operandos en los dos órdenes, el
    /// `or` de los bits conserva el NaN y el `-0`. Para el máximo, `+0` sale de restar los
    /// bits en que difieren.
    pub(super) fn extreme(&mut self, b: &mut Body, min: bool, lt: &'static str, x: &str, y: &str, r: &str) {
        let (it, pred) = (int_of(lt), if min { "olt" } else { "ogt" });
        // Con una constante `k` en medio: `k < x ? k : x` ya da `x` si es un NaN, y solo
        // queda por arreglar `max(-0, +0)`: `-0 + 0` es `+0` y no cambia a ningún otro.
        if let Some((k, kv, v)) = [(x, y), (y, x)].into_iter().find_map(|(k, v)| Some((k, constant(k)?, v)))
            && !kv.is_nan()
            && !(min && kv == 0.0 && kv.is_sign_negative())
        {
            let fix = !min && kv == 0.0 && kv.is_sign_positive();
            let (c, m) = (self.tmp("xc"), if fix { self.tmp("xm") } else { r.to_string() });
            emit(b, format!("{c} = fcmp {pred} {lt} {k}, {v}"));
            emit(b, format!("{m} = select i1 {c}, {lt} {k}, {lt} {v}"));
            if fix {
                emit(b, format!("{r} = fadd {lt} {m}, 0.0"));
            }
            return;
        }
        let mut bits = Vec::new();
        for (p, q) in [(x, y), (y, x)] {
            let (c, m, i) = (self.tmp("xc"), self.tmp("xm"), self.tmp("xi"));
            emit(b, format!("{c} = fcmp {pred} {lt} {p}, {q}"));
            emit(b, format!("{m} = select i1 {c}, {lt} {p}, {lt} {q}"));
            emit(b, format!("{i} = bitcast {lt} {m} to {it}"));
            bits.push(i);
        }
        let o = self.tmp("xo");
        if min {
            emit(b, format!("{o} = or {it} {}, {}", bits[0], bits[1]));
            emit(b, format!("{r} = bitcast {it} {o} to {lt}"));
            return;
        }
        let (d, df, of) = (self.tmp("xd"), self.tmp("xdf"), self.tmp("xof"));
        emit(b, format!("{d} = xor {it} {}, {}", bits[0], bits[1]));
        emit(b, format!("{o} = or {it} {}, {d}", bits[0]));
        emit(b, format!("{df} = bitcast {it} {d} to {lt}"));
        emit(b, format!("{of} = bitcast {it} {o} to {lt}"));
        emit(b, format!("{r} = fsub {lt} {of}, {df}"));
    }

    /// Los bits de −∞, o los de `c` si es NaN: `vminps(-inf, c)` da su segundo operando cuando no
    /// se pueden comparar. Juntos con `or`, la mantisa dice si hubo un NaN. Con un `i1`, LLVM
    /// estrecha la máscara en cada vuelta.
    fn nan_word(&mut self, b: &mut Body, lt: &str, c: &str) -> String {
        let inf = format!("0x{:016X}", f64::NEG_INFINITY.to_bits());
        let [u, w, i] = ["xu", "xw", "xn"].map(|n| self.tmp(n));
        emit(b, format!("{u} = fcmp olt {lt} {inf}, {c}"));
        emit(b, format!("{w} = select i1 {u}, {lt} {inf}, {lt} {c}"));
        emit(b, format!("{i} = bitcast {lt} {w} to {}", int_of(lt)));
        i
    }

    /// Para máximos cortos en una fila, AVX2 reduce una sola clave con
    /// vpmaxsd en vez de combinar tres acumuladores al terminar.
    pub(super) fn use_max_key(&self, op: ReduceOp, ty: &TypeExpr, turns: Option<u64>) -> bool {
        #[cfg(target_arch = "x86_64")]
        let avx2 = x86() && std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        avx2 && op == ReduceOp::Max
            && matches!(ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 })
            && matches!(turns, Some(8..=64))
            && self.module.schedules.get(&self.func.name).and_then(|s| s.graph_rows).is_some()
    }

    /// El orden con signo coincide con el de IEEE, incluido −0 < +0, al
    /// invertir la magnitud de los negativos. La inversa es la misma operación.
    fn flip_negative_f32(&mut self, b: &mut Body, bits: &str) -> String {
        let [sign, mask, key] = ["sign", "mask", "ordered"].map(|n| self.tmp(n));
        emit(b, format!("{sign} = ashr i32 {bits}, 31"));
        emit(b, format!("{mask} = lshr i32 {sign}, 1"));
        emit(b, format!("{key} = xor i32 {bits}, {mask}"));
        key
    }

    pub(super) fn maximum_key(&mut self, b: &mut Body, value: &str) -> String {
        let [bits, nan, rank] = ["bits", "unordered", "max_key"].map(|n| self.tmp(n));
        emit(b, format!("{bits} = bitcast float {value} to i32"));
        let key = self.flip_negative_f32(b, &bits);
        // Ambos signos de NaN dominan a +∞. INT_MAX da un NaN silencioso.
        emit(b, format!("{nan} = fcmp uno float {value}, {value}"));
        emit(b, format!("{rank} = select i1 {nan}, i32 2147483647, i32 {key}"));
        rank
    }

    pub(super) fn maximum_value(&mut self, b: &mut Body, key: &str) -> String {
        let bits = self.flip_negative_f32(b, key);
        let value = self.tmp("max_value");
        emit(b, format!("{value} = bitcast i32 {bits} to float"));
        value
    }

    /// Valores iniciales de una reducción separada: el extremo sin mirar NaN ni signos de
    /// cero, si hubo un NaN ([`Em::nan_word`]) y los bits de todos los elementos juntos (`or` para el mínimo,
    /// `and` para el máximo), que dan el signo cuando el resultado es cero.
    pub(super) fn extremes_init(&mut self, b: &mut Body, lt: &'static str, init: &str) -> [(String, &'static str); 3] {
        let (n, s) = (self.nan_word(b, lt, init), self.tmp("xs"));
        emit(b, format!("{s} = bitcast {lt} {init} to {}", int_of(lt)));
        [(init.to_string(), lt), (n, int_of(lt)), (s, int_of(lt))]
    }

    /// Junta `c` a los tres acumuladores.
    pub(super) fn extremes_next(&mut self, b: &mut Body, min: bool, lt: &'static str, accs: [&str; 3], c: &str) -> [String; 3] {
        let (it, pred, join) = (int_of(lt), if min { "olt" } else { "ogt" }, if min { "or" } else { "and" });
        let [cmp, m, n, i, s] = ["xc", "xm", "xn", "xi", "xs"].map(|n| self.tmp(n));
        // Con un NaN esto es `poison`, pero entonces no se elige al salir.
        emit(b, format!("{cmp} = fcmp nnan nsz {pred} {lt} {c}, {}", accs[0]));
        emit(b, format!("{m} = select nnan nsz i1 {cmp}, {lt} {c}, {lt} {}", accs[0]));
        let u = self.nan_word(b, lt, c);
        emit(b, format!("{n} = or {it} {}, {u}", accs[1]));
        emit(b, format!("{i} = bitcast {lt} {c} to {it}"));
        emit(b, format!("{s} = {join} {it} {}, {i}", accs[2]));
        [m, n, s]
    }

    /// Resultado de los tres acumuladores al salir del bucle.
    pub(super) fn extremes_end(&mut self, b: &mut Body, lt: &'static str, accs: [&str; 3]) -> String {
        let sfx = float_suffix(lt);
        self.decl(format!("declare {lt} @llvm.copysign.{sfx}({lt}, {lt})"));
        let [k, u, v, z, f, zs, r] = ["xk", "xu", "xv", "xz", "xf", "xzs", "red"].map(|n| self.tmp(n));
        let mantissa = if lt == "double" { (1u64 << 52) - 1 } else { (1 << 23) - 1 };
        emit(b, format!("{k} = and {} {}, {mantissa}", int_of(lt), accs[1]));
        emit(b, format!("{u} = icmp ne {} {k}, 0", int_of(lt)));
        // Sin `freeze`: LLVM lo mete en el bucle y ya no reconoce la reducción.
        emit(b, format!("{v} = select i1 {u}, {lt} 0x7FF8000000000000, {lt} {}", accs[0]));
        emit(b, format!("{z} = fcmp oeq {lt} {v}, 0.0"));
        emit(b, format!("{f} = bitcast {} {} to {lt}", int_of(lt), accs[2]));
        emit(b, format!("{zs} = call {lt} @llvm.copysign.{sfx}({lt} 0.0, {lt} {f})"));
        emit(b, format!("{r} = select i1 {z}, {lt} {zs}, {lt} {v}"));
        r
    }

    pub(super) fn reads_only_iv(&self, b: &Body, e: &Expr, iv: &str) -> bool {
        match e {
            Expr::Var(_) | Expr::Lit(..) => true,
            Expr::Index(s, i) => {
                matches!(&**i, Expr::Var(v) if v == iv)
                    && matches!(&**s, Expr::Var(v) if matches!(b.vals.get(v), Some(V::Slice(sv))
                        if sv.atomic.is_none() && matches!(sv.mem, Mem::Scalar(_))))
            }
            _ => false,
        }
    }

    /// Empieza a acumular fallos. Va justo detrás de las `phi` de la cabecera.
    pub(super) fn defer_open(&mut self, b: &mut Body) {
        b.out.push_str(MARK);
        b.defer = Some(Defer::default());
    }

    /// Cierra la acumulación en el bloque de salida del bucle, detrás de sus `phi`:
    /// atrapa si alguna vuelta falló. `(pre, ph, latch)` son los bloques de los que
    /// llegan el bucle vacío, la primera vuelta y las siguientes.
    pub(super) fn defer_close(&mut self, b: &mut Body, d: Defer, pre: &str, ph: &str, latch: &str) {
        let mut phis = String::new();
        for a in &d.accs {
            let _ = writeln!(phis, "  {} = phi {} [ 0, %{ph} ], [ {}, %{latch} ]", a.phi, a.lt, a.last);
        }
        let at = b.out.rfind(MARK).expect("marca de fallos acumulados");
        b.out.replace_range(at..at + MARK.len(), &phis);
        if d.accs.is_empty() {
            return;
        }
        let mut ends = Vec::new();
        for a in &d.accs {
            let r = self.tmp("dres");
            emit(b, format!("{r} = phi {} [ 0, %{pre} ], [ {}, %{latch} ]", a.lt, a.last));
            ends.push(r);
        }
        for (a, r) in d.accs.iter().zip(ends) {
            let ok = self.tmp("dok");
            let pred = if a.sign { "sge" } else { "eq" };
            emit(b, format!("{ok} = icmp {pred} {} {r}, 0", a.lt));
            self.trap_unless(b, &ok);
        }
        if !self.chosen.contains(&Strategy::DeferredTraps) {
            self.chosen.push(Strategy::DeferredTraps);
        }
    }

    /// Junta una palabra de fallo. `freeze`: tras un fallo anterior puede ser `poison`.
    fn fail_word(&mut self, b: &mut Body, lt: &'static str, word: &str, sign: bool) {
        let (fz, next) = (self.tmp("dfz"), self.tmp("dor"));
        let fresh = self.tmp("dacc");
        let d = b.defer.as_mut().expect("acumulación de fallos abierta");
        let k = d.accs.iter().position(|a| a.lt == lt && a.sign == sign).unwrap_or_else(|| {
            d.accs.push(Acc { lt, sign, phi: fresh.clone(), last: fresh });
            d.accs.len() - 1
        });
        let cur = std::mem::replace(&mut d.accs[k].last, next.clone());
        emit(b, format!("{fz} = freeze {lt} {word}"));
        emit(b, format!("{next} = or {lt} {cur}, {fz}"));
    }

    /// `x op y` (`add`, `sub`, `mul`) en `r`, con el desbordamiento en una palabra.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn deferred_arith(&mut self, b: &mut Body, op: &str, signed: bool, width: IntWidth, r: &str, x: &str, y: &str) {
        let (lt, bits) = (int_lty(width), int_bits(width));
        let bytes = op == "mul" && !signed && width == IntWidth::W8;
        if !bytes {
            emit(b, format!("{r} = {op} {lt} {x}, {y}"));
        }
        let w = self.tmp("dw");
        // Suma y resta saturadas: una instrucción hasta 16 bits en x86 y siempre en NEON.
        let sat = neon() || bits < if signed { 32 } else { 64 };
        match (op, signed) {
            ("mul", _) => {
                let wide = match width {
                    IntWidth::W8 => "i16",
                    IntWidth::W16 => "i32",
                    _ => "i64",
                };
                let ext = if signed { "sext" } else { "zext" };
                let [xe, ye, p, h, hi] = ["dxe", "dye", "dp", "dh", "dhi"].map(|n| self.tmp(n));
                emit(b, format!("{xe} = {ext} {lt} {x} to {wide}"));
                emit(b, format!("{ye} = {ext} {lt} {y} to {wide}"));
                emit(b, format!("{p} = mul {wide} {xe}, {ye}"));
                if bytes {
                    // No hay producto de bytes: las dos mitades salen del mismo.
                    emit(b, format!("{r} = trunc {wide} {p} to {lt}"));
                    if !neon() {
                        // La mitad alta se acumula tal cual: estrecharla costaría un `vpackuswb`
                        // y un `vpermq` más por registro.
                        emit(b, format!("{w} = and i16 {p}, -256"));
                        return self.fail_word(b, "i16", &w, false);
                    }
                }
                emit(b, format!("{h} = lshr {wide} {p}, {bits}"));
                emit(b, format!("{hi} = trunc {wide} {h} to {lt}"));
                if signed {
                    let s = self.tmp("ds");
                    emit(b, format!("{s} = ashr {lt} {r}, {}", bits - 1));
                    emit(b, format!("{w} = xor {lt} {s}, {hi}"));
                    self.fail_word(b, lt, &w, false);
                } else {
                    self.fail_word(b, lt, &hi, false);
                }
            }
            (_, false) if sat => {
                // `usub.sat(p, q)` no es cero si p > q: suma con acarreo (x > r) o resta
                // con préstamo (y > x).
                let (p, q) = if op == "add" { (x, r) } else { (y, x) };
                self.decl(format!("declare {lt} @llvm.usub.sat.{lt}({lt}, {lt})"));
                emit(b, format!("{w} = call {lt} @llvm.usub.sat.{lt}({lt} {p}, {lt} {q})"));
                self.fail_word(b, lt, &w, false);
            }
            (_, true) if sat => {
                let s = self.tmp("ds");
                self.decl(format!("declare {lt} @llvm.s{op}.sat.{lt}({lt}, {lt})"));
                emit(b, format!("{s} = call {lt} @llvm.s{op}.sat.{lt}({lt} {x}, {lt} {y})"));
                emit(b, format!("{w} = xor {lt} {s}, {r}"));
                self.fail_word(b, lt, &w, false);
            }
            (_, false) => {
                // Acarreo del bit alto. En la suma, si `x` y `r` tienen el mismo signo es el de
                // `y`; si no, el de `x`. En la resta, si `x` e `y` tienen el mismo signo el
                // préstamo es el de `r`; si no, el de `y`. Dos instrucciones: `xor` y `blendv`.
                // Comparar (`r < x`) serían cuatro en AVX2, y LLVM lo convierte en
                // `uadd.with.overflow` y ya no vectoriza el bucle.
                let (m, c) = (self.tmp("dm"), self.tmp("dc"));
                let (other, differ, same) = if op == "add" { (r, x, y) } else { (y, y, r) };
                emit(b, format!("{m} = xor {lt} {x}, {other}"));
                emit(b, format!("{c} = icmp slt {lt} {m}, 0"));
                emit(b, format!("{w} = select i1 {c}, {lt} {differ}, {lt} {same}"));
                self.fail_word(b, lt, &w, true);
            }
            (_, true) => {
                // Suma: los operandos tienen el mismo signo y el resultado, otro. Resta:
                // tienen distinto signo y el resultado no tiene el de `x`.
                let (p, q) = (self.tmp("da"), self.tmp("do"));
                let other = if op == "add" { r } else { y };
                let same = if op == "add" { y } else { x };
                emit(b, format!("{p} = xor {lt} {x}, {other}"));
                emit(b, format!("{q} = xor {lt} {same}, {r}"));
                emit(b, format!("{w} = and {lt} {p}, {q}"));
                self.fail_word(b, lt, &w, true);
            }
        }
    }

    /// Falla si `v` tiene algún bit a uno por encima de los `low` más bajos.
    pub(super) fn deferred_high_bits(&mut self, b: &mut Body, lt: &'static str, v: &str, low: u32) {
        let w = self.tmp("dw");
        emit(b, format!("{w} = and {lt} {v}, -{}", 1u128 << low));
        self.fail_word(b, lt, &w, false);
    }

    /// Falla si `x == MIN` con signo o `x != 0` sin signo, con `r = -x`.
    pub(super) fn deferred_neg(&mut self, b: &mut Body, lt: &'static str, signed: bool, r: &str, x: &str) {
        if signed {
            let w = self.tmp("dw");
            emit(b, format!("{w} = and {lt} {r}, {x}"));
            self.fail_word(b, lt, &w, true);
        } else {
            self.fail_word(b, lt, x, false);
        }
    }

    /// Falla si `v` es negativo.
    pub(super) fn deferred_negative(&mut self, b: &mut Body, lt: &'static str, v: &str) {
        self.fail_word(b, lt, v, true);
    }

    /// División o resto de enteros de hasta 32 bits con el divisor en un registro, por
    /// coma flotante. Falla si `y == 0` y, en `div` sin `sat`, si `MIN / -1`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn deferred_div(&mut self, b: &mut Body, op: &str, signed: bool, width: IntWidth, isem: IntSem, r: &str, x: &str, y: &str) {
        let (lt, bits) = (int_lty(width), int_bits(width));
        let (min_c, max_c) = int_min_max(signed, width);
        let ft = if bits == 32 { "double" } else { "float" };
        let s = if signed { "s" } else { "u" };
        let [xf, yf, qf, qi, q32] = ["dxf", "dyf", "dqf", "dqi", "dq"].map(|n| self.tmp(n));
        // AVX2 no convierte `u32`: se le resta 2^31 al entero (el bit alto) y se suma después,
        // exacto en `double`. A la vuelta, al revés, con el cociente ya sin decimales.
        let shifted = x86() && !signed && bits == 32;
        for (f, v) in [(&xf, x), (&yf, y)] {
            if shifted {
                let [i, d] = ["dsi", "dsf"].map(|n| self.tmp(n));
                emit(b, format!("{i} = xor i32 {v}, -2147483648"));
                emit(b, format!("{d} = sitofp i32 {i} to double"));
                emit(b, format!("{f} = fadd double {d}, 2147483648.0"));
            } else {
                emit(b, format!("{f} = {s}itofp {lt} {v} to {ft}"));
            }
        }
        emit(b, format!("{qf} = fdiv {ft} {xf}, {yf}"));
        // Hasta 16 bits el cociente cabe con signo, que en x86 es una instrucción.
        let qs = if bits < 32 { "s" } else { s };
        if shifted {
            let [t, d, i] = ["dqr", "dqd", "dqs"].map(|n| self.tmp(n));
            self.decl("declare double @llvm.trunc.f64(double)".into());
            emit(b, format!("{t} = call double @llvm.trunc.f64(double {qf})"));
            emit(b, format!("{d} = fadd double {t}, -2147483648.0"));
            emit(b, format!("{i} = fptosi double {d} to i32"));
            emit(b, format!("{qi} = xor i32 {i}, -2147483648"));
        } else {
            emit(b, format!("{qi} = fpto{qs}i {ft} {qf} to i32"));
        }
        // Sin representación (divisor 0, o MIN / -1 en 32 bits): un valor cualquiera, que
        // se descarta o se corrige abajo.
        emit(b, format!("{q32} = freeze i32 {qi}"));
        // El resto no se corrige por debajo de 32 bits: el cociente de `MIN / -1` está en el
        // registro, y sus bits bajos dan `MIN - MIN·(-1) = 0`.
        let exact = op == "rem" && signed && bits < 32;
        let q = if bits == 32 {
            q32
        } else {
            // En x86 estrechar saturando es una instrucción, y quedarse con los bits bajos, tres.
            // El cociente que no cabe se corrige o se rechaza; el resto sí lo quiere entero.
            let mut q = q32;
            if x86() && !exact {
                let (lo, hi) = if signed { (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1) } else { (0, (1i128 << bits) - 1) };
                q = self.int_clamp(b, "smax", "i32", &q, lo);
                q = self.int_clamp(b, "smin", "i32", &q, hi);
            }
            let t = self.tmp("dqt");
            emit(b, format!("{t} = trunc i32 {q} to {lt}"));
            t
        };
        let (z, zw) = (self.tmp("dz"), self.tmp("dzw"));
        emit(b, format!("{z} = icmp eq {lt} {y}, 0"));
        emit(b, format!("{zw} = sext i1 {z} to {lt}"));
        self.fail_word(b, lt, &zw, false);
        // `MIN / -1` no cabe. Donde el resultado se corrige, con comparaciones.
        let ov = (signed && !exact && (op == "rem" || isem == IntSem::Sat)).then(|| {
            let [a, c, ov] = ["dmin", "dm1", "dov"].map(|n| self.tmp(n));
            emit(b, format!("{a} = icmp eq {lt} {x}, {min_c}"));
            emit(b, format!("{c} = icmp eq {lt} {y}, -1"));
            emit(b, format!("{ov} = and i1 {a}, {c}"));
            ov
        });
        match (op, ov) {
            ("div", None) => {
                if signed {
                    self.deferred_div_overflow(b, lt, x, y, &q);
                }
                emit(b, format!("{r} = add {lt} {q}, 0"));
            }
            ("div", Some(ov)) => emit(b, format!("{r} = select i1 {ov}, {lt} {max_c}, {lt} {q}")),
            (_, ov) => {
                let (p, m) = (self.tmp("dp"), self.tmp("dm"));
                emit(b, format!("{p} = mul {lt} {q}, {y}"));
                emit(b, format!("{m} = sub {lt} {x}, {p}"));
                match ov {
                    // `MIN rem -1 = 0`: el cociente no cabe.
                    Some(ov) => emit(b, format!("{r} = select i1 {ov}, {lt} 0, {lt} {m}")),
                    None => emit(b, format!("{r} = add {lt} {m}, 0")),
                }
            }
        }
    }

    /// Falla con `MIN / -1`. Con el bit de signo: LLVM 18 no vectoriza un `or` acumulado
    /// de dos comparaciones unidas con `and`.
    fn deferred_div_overflow(&mut self, b: &mut Body, lt: &'static str, x: &str, y: &str, q: &str) {
        let (xy, w) = (self.tmp("dxy"), self.tmp("dw"));
        if x86() && lt != "i32" {
            // El cociente viene saturado. `!MIN` y `-1` son los únicos que juntos dan todo a unos.
            let max = if lt == "i8" { 127 } else { 32767 };
            let [nx, m, c] = ["dnx", "dm", "dc"].map(|n| self.tmp(n));
            emit(b, format!("{nx} = xor {lt} {x}, {max}"));
            emit(b, format!("{m} = and {lt} {nx}, {y}"));
            emit(b, format!("{c} = icmp eq {lt} {m}, -1"));
            emit(b, format!("{w} = sext i1 {c} to {lt}"));
            return self.fail_word(b, lt, &w, false);
        }
        emit(b, format!("{xy} = and {lt} {x}, {y}"));
        if lt != "i32" {
            // El cociente de dos negativos solo es negativo si no cupo.
            emit(b, format!("{w} = and {lt} {xy}, {q}"));
        } else {
            // En 32 bits el cociente que no cabe no vale nada. `x` y `-x` son negativos
            // solo si `x == MIN`; `y` lo es e `y + 1` no, solo si `y == -1`.
            let [nx, y1, ny1, m] = ["dnx", "dy1", "dny", "dm"].map(|n| self.tmp(n));
            emit(b, format!("{nx} = sub i32 0, {x}"));
            emit(b, format!("{y1} = add i32 {y}, 1"));
            emit(b, format!("{ny1} = xor i32 {y1}, -1"));
            emit(b, format!("{m} = and i32 {nx}, {ny1}"));
            emit(b, format!("{w} = and i32 {xy}, {m}"));
        }
        self.fail_word(b, lt, &w, true);
    }

    // -----------------------------------------------------------------------
    // Enteros saturados
    // -----------------------------------------------------------------------

    fn int_clamp(&mut self, b: &mut Body, op: &str, lt: &str, x: &str, k: i128) -> String {
        let r = self.tmp("sm");
        self.decl(format!("declare {lt} @llvm.{op}.{lt}({lt}, {lt})"));
        emit(b, format!("{r} = call {lt} @llvm.{op}.{lt}({lt} {x}, {lt} {k})"));
        r
    }

    /// `cast<iN<sat>>` de un entero: se recorta en el tipo de origen y luego se cambia el
    /// ancho. Con mínimos y máximos LLVM usa las instrucciones que saturan al estrechar.
    pub(super) fn sat_int_cast(&mut self, b: &mut Body, v: &str, (ss, mut ws): (bool, u32), (ds, wd): (bool, u32)) -> String {
        let mut c = v.to_string();
        // NEON satura a la mitad del ancho en una instrucción (`sqxtn`, `uqxtn`).
        while neon() && ws > 2 * wd {
            c = self.sat_step(b, &c, (ss, ws), (ss, ws / 2));
            ws /= 2;
        }
        self.sat_step(b, &c, (ss, ws), (ds, wd))
    }

    fn sat_step(&mut self, b: &mut Body, v: &str, (ss, ws): (bool, u32), (ds, wd): (bool, u32)) -> String {
        let (sl, dl) = (format!("i{ws}"), format!("i{wd}"));
        if (ss, ds, ws, wd) == (false, true, 64, 64) {
            // Sin mínimo de 64 bits en el equipo, pero se pasa justo cuando hay signo. Con
            // `slt` LLVM lo escribe como un mínimo sin signo, que en AVX2 son tres instrucciones.
            let [n, r] = ["fit", "cv"].map(|n| self.tmp(n));
            emit(b, format!("{n} = icmp sge i64 {v}, 0"));
            emit(b, format!("{r} = select i1 {n}, i64 {v}, i64 {}", i64::MAX));
            return r;
        }
        let limits = |signed: bool, w: u32| if signed { (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1) } else { (0, (1i128 << w) - 1) };
        let ((slo, shi), (dlo, dhi)) = (limits(ss, ws), limits(ds, wd));
        let mut c = v.to_string();
        if shi > dhi {
            c = self.int_clamp(b, if ss { "smin" } else { "umin" }, &sl, &c, dhi);
        }
        if slo < dlo {
            c = self.int_clamp(b, "smax", &sl, &c, dlo);
        }
        if ws == wd {
            return c;
        }
        let r = self.tmp("cv");
        let ins = if wd < ws { "trunc" } else if ss && ds { "sext" } else { "zext" };
        emit(b, format!("{r} = {ins} {sl} {c} to {dl}"));
        r
    }

    /// `mul<sat>` de hasta 64 bits. Hasta 32 se multiplica al doble de ancho, donde el
    /// producto cabe, y se recorta. LLVM no vectoriza bien `llvm.{s,u}mul.fix.sat`.
    pub(super) fn mul_sat(&mut self, b: &mut Body, r: &str, signed: bool, bits: u32, x: &str, y: &str) {
        let lt = format!("i{bits}");
        if bits == 64 {
            let s = if signed { "s" } else { "u" };
            let [pair, p, ov] = ["ov", "mp", "o"].map(|n| self.tmp(n));
            self.decl(format!("declare {{ i64, i1 }} @llvm.{s}mul.with.overflow.i64(i64, i64)"));
            emit(b, format!("{pair} = call {{ i64, i1 }} @llvm.{s}mul.with.overflow.i64(i64 {x}, i64 {y})"));
            emit(b, format!("{p} = extractvalue {{ i64, i1 }} {pair}, 0"));
            emit(b, format!("{ov} = extractvalue {{ i64, i1 }} {pair}, 1"));
            let limit = if signed {
                // El signo del producto exacto elige el límite.
                let [xy, sg, lim] = ["xy", "sg", "lim"].map(|n| self.tmp(n));
                emit(b, format!("{xy} = xor i64 {x}, {y}"));
                emit(b, format!("{sg} = ashr i64 {xy}, 63"));
                emit(b, format!("{lim} = xor i64 {sg}, {}", i64::MAX));
                lim
            } else {
                "-1".into()
            };
            emit(b, format!("{r} = select i1 {ov}, i64 {limit}, i64 {p}"));
            return;
        }
        let (wide, ext) = (format!("i{}", 2 * bits), if signed { "sext" } else { "zext" });
        let [wx, wy, p] = ["wx", "wy", "wp"].map(|n| self.tmp(n));
        emit(b, format!("{wx} = {ext} {lt} {x} to {wide}"));
        emit(b, format!("{wy} = {ext} {lt} {y} to {wide}"));
        emit(b, format!("{p} = mul {wide} {wx}, {wy}"));
        let top = (1i128 << (bits - u32::from(signed))) - 1;
        let mut c = self.int_clamp(b, if signed { "smin" } else { "umin" }, &wide, &p, top);
        if signed {
            c = self.int_clamp(b, "smax", &wide, &c, -top - 1);
        }
        emit(b, format!("{r} = trunc {wide} {c} to {lt}"));
    }

    // -----------------------------------------------------------------------
    // Flotante → entero
    // -----------------------------------------------------------------------

    /// Flotante → entero que atrapa, acumulando el fallo: `|v|` como entero no puede
    /// pasar del mayor valor cuyo truncado cabe en el destino. Un NaN siempre pasa.
    pub(super) fn deferred_float_to_int(&mut self, b: &mut Body, v: &str, src: FloatWidth, signed: bool, width: IntWidth) -> String {
        let (sl, it, mant, inf): (_, &'static str, u32, u64) = match src {
            FloatWidth::F16 => ("half", "i16", 11, 0x7c00),
            FloatWidth::F32 => ("float", "i32", 24, 0x7f80_0000),
            FloatWidth::F64 => ("double", "i64", 53, 0x7ff0_0000_0000_0000),
        };
        let n = int_bits(width) as i32;
        if src == FloatWidth::F16 && n >= 32 && soft_half() {
            return self.deferred_half_to_wide(b, v, signed, width);
        }
        // Bits del flotante `x`, o los de infinito si no cabe en el formato.
        let bits = |x: f64| match src {
            FloatWidth::F16 => u64::from(osir_core::half::f16_from_f64(x)),
            FloatWidth::F32 => u64::from((x as f32).to_bits()),
            FloatWidth::F64 => x.to_bits(),
        };
        let top = 2f64.powi(n - i32::from(signed));
        let above = bits(top).min(inf) - 1;
        let below = match signed {
            false => bits(1.0) - 1,
            // `-(top + 1)` es el primero que no cabe, si es representable.
            true if (n as u32) <= mant => bits(top + 1.0) - 1,
            true => bits(top).min(inf - 1),
        };
        let [i, a, neg, lim, w] = ["dbi", "dab", "dng", "dlim", "dw"].map(|n| self.tmp(n));
        emit(b, format!("{i} = bitcast {sl} {v} to {it}"));
        emit(b, format!("{a} = and {it} {i}, {}", (1u64 << (bit_width(it) - 1)) - 1));
        emit(b, format!("{neg} = icmp slt {it} {i}, 0"));
        emit(b, format!("{lim} = select i1 {neg}, {it} {below}, {it} {above}"));
        emit(b, format!("{w} = sub {it} {lim}, {a}"));
        self.fail_word(b, it, &w, true);
        if src == FloatWidth::F16 {
            let t = self.half_to_i32(b, v);
            return self.resize_i32(b, &t, width);
        }
        let (q, r) = (self.tmp("dq"), self.tmp("cv"));
        let (s, dl) = (if signed { "s" } else { "u" }, int_lty(width));
        emit(b, format!("{q} = fpto{s}i {sl} {v} to {dl}"));
        emit(b, format!("{r} = freeze {dl} {q}"));
        r
    }

    /// Trunca un `half` a `i32`: todos los finitos caben. Con NaN o ∞ da un valor cualquiera.
    fn half_to_i32(&mut self, b: &mut Body, v: &str) -> String {
        let [w, q, t] = ["hw", "hq", "hi"].map(|n| self.tmp(n));
        emit(b, format!("{w} = fpext half {v} to float"));
        emit(b, format!("{q} = fptosi float {w} to i32"));
        emit(b, format!("{t} = freeze i32 {q}"));
        t
    }

    fn resize_i32(&mut self, b: &mut Body, t: &str, width: IntWidth) -> String {
        let ins = match int_bits(width) {
            32 => return t.to_string(),
            n if n < 32 => "trunc",
            _ => "sext",
        };
        let r = self.tmp("cv");
        emit(b, format!("{r} = {ins} i32 {t} to {}", int_lty(width)));
        r
    }

    // -----------------------------------------------------------------------
    // `f16` con los bits como enteros
    // -----------------------------------------------------------------------

    /// `(bits, |x|)` de un `half` como `i16`.
    fn half_bits(&mut self, b: &mut Body, x: &str) -> (String, String) {
        let (i, a) = (self.tmp("hb"), self.tmp("ha"));
        emit(b, format!("{i} = bitcast half {x} to i16"));
        emit(b, format!("{a} = and i16 {i}, 32767"));
        (i, a)
    }

    /// `i1`: ninguno de los dos `|x|`, `|y|` es NaN.
    fn half_ordered(&mut self, b: &mut Body, ax: &str, ay: &str) -> String {
        let (m, o) = (self.tmp("hmx"), self.tmp("hord"));
        self.decl("declare i16 @llvm.umax.i16(i16, i16)".into());
        emit(b, format!("{m} = call i16 @llvm.umax.i16(i16 {ax}, i16 {ay})"));
        emit(b, format!("{o} = icmp ule i16 {m}, 31744"));
        o
    }

    /// Signo y magnitud a complemento a dos, con `-0 == +0`: `(clave, |x|)`.
    fn half_key(&mut self, b: &mut Body, x: &str) -> (String, String) {
        let (i, a) = self.half_bits(b, x);
        let [m, f, k] = ["hm", "hf", "hk"].map(|n| self.tmp(n));
        emit(b, format!("{m} = ashr i16 {i}, 15"));
        emit(b, format!("{f} = xor i16 {a}, {m}"));
        emit(b, format!("{k} = sub i16 {f}, {m}"));
        (k, a)
    }

    /// Invierte la magnitud de los negativos: ordena como enteros, con `-0 < +0`. Es su
    /// propia inversa.
    fn half_flip(&mut self, b: &mut Body, i: &str) -> String {
        let [m, h, k] = ["hm", "hn", "hk"].map(|n| self.tmp(n));
        emit(b, format!("{m} = ashr i16 {i}, 15"));
        emit(b, format!("{h} = and i16 {m}, 32767"));
        emit(b, format!("{k} = xor i16 {i}, {h}"));
        k
    }

    fn half_to_float(&mut self, b: &mut Body, x: &str) -> String {
        let w = self.tmp("hw");
        emit(b, format!("{w} = fpext half {x} to float"));
        w
    }

    /// Operación `f16` que LLVM haría de una en una, en `r`: da su tipo. `None`: que la
    /// haga LLVM.
    pub(super) fn half_op(&mut self, b: &mut Body, op: &str, fsem: FloatSem, regs: &[&str], r: &str) -> Option<TypeExpr> {
        if !soft_half() {
            return None;
        }
        let float = TypeExpr::Float { width: FloatWidth::F16, sem: fsem };
        match (op, regs) {
            ("is_nan" | "is_inf" | "is_finite", [x]) => {
                let (_, a) = self.half_bits(b, x);
                let pred = match op {
                    "is_nan" => "ugt",
                    "is_inf" => "eq",
                    _ => "ult",
                };
                emit(b, format!("{r} = icmp {pred} i16 {a}, 31744"));
                Some(TypeExpr::Bool)
            }
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) => {
                let ((kx, ax), (ky, ay)) = (self.half_key(b, x), self.half_key(b, y));
                let ord = self.half_ordered(b, &ax, &ay);
                let pred = match op {
                    "eq" | "ne" => "eq",
                    "lt" => "slt",
                    "le" => "sle",
                    "gt" => "sgt",
                    _ => "sge",
                };
                let c = self.tmp("hc");
                emit(b, format!("{c} = icmp {pred} i16 {kx}, {ky}"));
                if op == "ne" {
                    let e = self.tmp("he");
                    emit(b, format!("{e} = and i1 {c}, {ord}"));
                    emit(b, format!("{r} = xor i1 {e}, true"));
                } else {
                    emit(b, format!("{r} = and i1 {c}, {ord}"));
                }
                Some(TypeExpr::Bool)
            }
            ("min" | "max", [x, y]) => {
                let ((ix, ax), (iy, ay)) = (self.half_bits(b, x), self.half_bits(b, y));
                let (kx, ky) = (self.half_flip(b, &ix), self.half_flip(b, &iy));
                let [k, v] = ["hk", "hv"].map(|n| self.tmp(n));
                self.decl(format!("declare i16 @llvm.s{op}.i16(i16, i16)"));
                emit(b, format!("{k} = call i16 @llvm.s{op}.i16(i16 {kx}, i16 {ky})"));
                let best = self.half_flip(b, &k);
                let ord = self.half_ordered(b, &ax, &ay);
                emit(b, format!("{v} = select i1 {ord}, i16 {best}, i16 32256"));
                emit(b, format!("{r} = bitcast i16 {v} to half"));
                Some(float)
            }
            ("neg" | "abs", [x]) => {
                // Con los bits: pasar por `f32` cambiaría un NaN señalizador.
                let (i, a) = self.half_bits(b, x);
                let v = if op == "neg" {
                    let v = self.tmp("hv");
                    emit(b, format!("{v} = xor i16 {i}, -32768"));
                    v
                } else {
                    a
                };
                emit(b, format!("{r} = bitcast i16 {v} to half"));
                Some(float)
            }
            ("sqrt", [x]) => {
                // En `f32` y redondeada a `f16` da lo mismo: 24 >= 2*11 + 2 bits.
                let w = self.half_to_float(b, x);
                let q = self.tmp("hq");
                self.decl("declare float @llvm.sqrt.f32(float)".into());
                emit(b, format!("{q} = call float @llvm.sqrt.f32(float {w})"));
                emit(b, format!("{r} = fptrunc float {q} to half"));
                Some(float)
            }
            ("exp" | "log" | "pow", _) => {
                // La función de `f32`, elemento a elemento ([`Em::half_width`]). Con la de
                // `half`, LLVM reparte las llamadas entre registros vectoriales.
                let args: Vec<String> = regs.iter().map(|x| format!("float {}", self.half_to_float(b, x))).collect();
                let q = self.tmp("hq");
                self.decl(format!("declare float @llvm.{op}.f32({})", vec!["float"; regs.len()].join(", ")));
                emit(b, format!("{q} = call float @llvm.{op}.f32({})", args.join(", ")));
                emit(b, format!("{r} = fptrunc float {q} to half"));
                Some(float)
            }
            ("floor" | "ceil", [x]) => {
                // El `copysign` no cambia el resultado, que ya tiene el signo de `x`. Está
                // para que LLVM no estreche la operación a `half`.
                let w = self.half_to_float(b, x);
                let (q, c) = (self.tmp("hq"), self.tmp("hc"));
                self.decl(format!("declare float @llvm.{op}.f32(float)"));
                self.decl("declare float @llvm.copysign.f32(float, float)".into());
                emit(b, format!("{q} = call float @llvm.{op}.f32(float {w})"));
                emit(b, format!("{c} = call float @llvm.copysign.f32(float {q}, float {w})"));
                emit(b, format!("{r} = fptrunc float {c} to half"));
                Some(float)
            }
            ("fma", [x, y, z]) => {
                // `x*y` es exacto en `f32` (22 bits). La suma se redondea ahí y su error,
                // también exacto, dice hacia dónde: con el último bit a uno, el paso a
                // `f16` da el redondeo del valor exacto.
                let [xw, yw, zw] = [x, y, z].map(|v| self.half_to_float(b, v));
                let [p, s, t, d, e1, e2, e] = ["hp", "hs", "ht", "hd", "he", "he", "he"].map(|n| self.tmp(n));
                emit(b, format!("{p} = fmul float {xw}, {yw}"));
                emit(b, format!("{s} = fadd float {p}, {zw}"));
                emit(b, format!("{t} = fsub float {s}, {p}"));
                emit(b, format!("{d} = fsub float {s}, {t}"));
                emit(b, format!("{e1} = fsub float {p}, {d}"));
                emit(b, format!("{e2} = fsub float {zw}, {t}"));
                emit(b, format!("{e} = fadd float {e1}, {e2}"));
                let odd = self.float_to_odd(b, &s, &e);
                emit(b, format!("{r} = fptrunc float {odd} to half"));
                Some(float)
            }
            _ => None,
        }
    }

    /// `s` es el redondeo a `f32` de `s + e` (`e`, exacto o al menos con su signo). Da el
    /// redondeo a impar: si no es exacto, el vecino con el último bit a uno. Así el
    /// redondeo siguiente, a `f16`, no se hace dos veces (Boldo y Melquiond, 2008).
    fn float_to_odd(&mut self, b: &mut Body, s: &str, e: &str) -> String {
        let [si, ei, x, m, near, odd, inexact, o, r] =
            ["osi", "oei", "ox", "om", "one", "ood", "oin", "oo", "or"].map(|n| self.tmp(n));
        emit(b, format!("{si} = bitcast float {s} to i32"));
        emit(b, format!("{ei} = bitcast float {e} to i32"));
        // Si el error tiene el signo contrario a `s`, el valor exacto está por debajo en
        // magnitud. El vecino impar de ese lado es `(s - 1) | 1`, y del otro, `s | 1`.
        emit(b, format!("{x} = xor i32 {ei}, {si}"));
        emit(b, format!("{m} = ashr i32 {x}, 31"));
        emit(b, format!("{near} = add i32 {si}, {m}"));
        emit(b, format!("{odd} = or i32 {near}, 1"));
        // `one` es falso con NaN: con operandos no finitos `s` ya está bien.
        emit(b, format!("{inexact} = fcmp one float {e}, 0.0"));
        emit(b, format!("{o} = select i1 {inexact}, i32 {odd}, i32 {si}"));
        emit(b, format!("{r} = bitcast i32 {o} to float"));
        r
    }

    /// `r = select c, x, y`: los `half` se eligen como enteros.
    pub(super) fn emit_select(&mut self, b: &mut Body, r: &str, c: &str, lt: &str, x: &str, y: &str) {
        if lt != "half" || !soft_half() {
            emit(b, format!("{r} = select i1 {c}, {lt} {x}, {lt} {y}"));
            return;
        }
        let [xi, yi, v] = ["hx", "hy", "hv"].map(|n| self.tmp(n));
        emit(b, format!("{xi} = bitcast half {x} to i16"));
        emit(b, format!("{yi} = bitcast half {y} to i16"));
        emit(b, format!("{v} = select i1 {c}, i16 {xi}, i16 {yi}"));
        emit(b, format!("{r} = bitcast i16 {v} to half"));
    }

    /// Conversiones con `f16` que LLVM haría de una en una o con una llamada. `None`: que
    /// las haga LLVM.
    pub(super) fn half_cast(&mut self, b: &mut Body, v: &str, src: &TypeExpr, dst: &TypeExpr) -> Option<String> {
        if !soft_half() || !(is_half(src) || is_half(dst)) {
            return None;
        }
        match (src, dst) {
            (TypeExpr::Float { width: FloatWidth::F64, .. }, _) => {
                let [s, w, e, ef] = ["hs", "hw", "he", "hef"].map(|n| self.tmp(n));
                emit(b, format!("{s} = fptrunc double {v} to float"));
                emit(b, format!("{w} = fpext float {s} to double"));
                emit(b, format!("{e} = fsub double {v}, {w}"));
                let odd = self.float_to_odd_f64(b, &s, &e, &ef);
                let r = self.tmp("cv");
                emit(b, format!("{r} = fptrunc float {odd} to half"));
                Some(r)
            }
            (TypeExpr::Int { signed, width, .. }, _) if int_bits(*width) >= 32 + 32 * u32::from(*signed) => {
                // Desde 65520 ya es infinito: se recorta antes a 2^17, que cabe en `i32`.
                let lt = int_lty(*width);
                let m = if *signed { "smin" } else { "umin" };
                let [lo, t, r] = ["hlo", "ht", "cv"].map(|n| self.tmp(n));
                self.decl(format!("declare {lt} @llvm.{m}.{lt}({lt}, {lt})"));
                emit(b, format!("{lo} = call {lt} @llvm.{m}.{lt}({lt} {v}, {lt} 131072)"));
                let mut c = lo;
                if *signed {
                    let hi = self.tmp("hhi");
                    self.decl(format!("declare {lt} @llvm.smax.{lt}({lt}, {lt})"));
                    emit(b, format!("{hi} = call {lt} @llvm.smax.{lt}({lt} {c}, {lt} -131072)"));
                    c = hi;
                }
                if int_bits(*width) == 32 {
                    emit(b, format!("{t} = freeze i32 {c}"));
                } else {
                    emit(b, format!("{t} = trunc {lt} {c} to i32"));
                }
                emit(b, format!("{r} = sitofp i32 {t} to half"));
                Some(r)
            }
            (_, TypeExpr::Int { signed, width, sem: IntSem::Sat }) if matches!(width, IntWidth::W32 | IntWidth::W64) => Some(self.half_sat_call(b, v, *signed, *width)),
            (_, TypeExpr::Int { signed, width, sem: IntSem::Sat }) if int_bits(*width) >= 32 => Some(self.half_to_wide_sat(b, v, *signed, *width)),
            (_, TypeExpr::Int { signed, width, sem: IntSem::Sat }) => {
                let (dl, n) = (int_lty(*width), int_bits(*width));
                let (min_c, max_c) = int_min_max(*signed, *width);
                let (i, a) = self.half_bits(b, v);
                let mut t = self.half_to_i32(b, v);
                // Recorte en `i32` con los límites que ahí caben.
                let top = (1i64 << (n.min(32) - u32::from(*signed))) - 1;
                let clamps = [
                    (n < 32).then_some(("smin", top)),
                    (n < 32 || !signed).then_some(("smax", if *signed { -top - 1 } else { 0 })),
                ];
                for (f, c) in clamps.into_iter().flatten() {
                    let k = self.tmp("hcl");
                    self.decl(format!("declare i32 @llvm.{f}.i32(i32, i32)"));
                    emit(b, format!("{k} = call i32 @llvm.{f}.i32(i32 {t}, i32 {c})"));
                    t = k;
                }
                let t = self.resize_i32(b, &t, *width);
                let [neg, inf, nan, s, fin, r] = ["hng", "hin", "hna", "hs", "hfi", "cv"].map(|n| self.tmp(n));
                emit(b, format!("{neg} = icmp slt i16 {i}, 0"));
                emit(b, format!("{inf} = select i1 {neg}, {dl} {min_c}, {dl} {max_c}"));
                emit(b, format!("{nan} = icmp ugt i16 {a}, 31744"));
                emit(b, format!("{s} = select i1 {nan}, {dl} 0, {dl} {inf}"));
                emit(b, format!("{fin} = icmp ult i16 {a}, 31744"));
                emit(b, format!("{r} = select i1 {fin}, {dl} {t}, {dl} {s}"));
                Some(r)
            }
            _ => None,
        }
    }

    /// La misma conversión en una función con nombre propio, para que `packing.rs` la
    /// reconozca y la escriba con registros enteros. LLVM la pega donde se llama.
    fn half_sat_call(&mut self, b: &mut Body, v: &str, signed: bool, width: IntWidth) -> String {
        let (lt, ty) = (int_lty(width), if signed { 'i' } else { 'u' });
        let name = format!("{}{ty}{}", packing::HALF_SAT, int_bits(width));
        // El texto no puede depender de cuántos nombres lleva ya la función que la usa.
        let (next, out) = (std::mem::take(&mut self.next), std::mem::take(&mut b.out));
        let r = self.half_to_wide_sat(b, "%x", signed, width);
        let text = std::mem::replace(&mut b.out, out);
        self.next = next;
        self.decl(format!("define internal {lt} {name}(half %x) alwaysinline nounwind memory(none) {{\n{text}  ret {lt} {r}\n}}"));
        let r = self.tmp("cv");
        emit(b, format!("{r} = call {lt} {name}(half {v})"));
        r
    }

    /// `half` a un entero de 32 bits o más, saturado: todo finito cabe en `i32`, así que solo
    /// hay que tratar NaN e infinito. Se miran en los bits del `float`, con carriles del mismo
    /// ancho que el resultado; en los del `half` habría que ensanchar cada máscara.
    fn half_to_wide_sat(&mut self, b: &mut Body, v: &str, signed: bool, width: IntWidth) -> String {
        const INF: u32 = 0x7f80_0000;
        if signed && int_bits(width) == 32 {
            // -2^31 es exacto en `float`: por abajo basta recortar. Por arriba, +∞ y NaN dan
            // cero, y a +∞ se le pone luego el máximo.
            let [w, i, c, z, d, x, q, inf, ones, top, r] = ["hw", "hb", "hlt", "hz", "hgt", "hx", "hq", "hin", "hs", "hk", "cv"].map(|n| self.tmp(n));
            let lit = |x: f64| format!("0x{:016X}", x.to_bits());
            emit(b, format!("{w} = fpext half {v} to float"));
            emit(b, format!("{i} = bitcast float {w} to i32"));
            emit(b, format!("{c} = fcmp olt float {w}, {}", lit(65536.0)));
            emit(b, format!("{z} = select i1 {c}, float {w}, float 0.0"));
            emit(b, format!("{d} = fcmp ogt float {z}, {}", lit(-2147483648.0)));
            emit(b, format!("{x} = select i1 {d}, float {z}, float {}", lit(-2147483648.0)));
            emit(b, format!("{q} = fptosi float {x} to i32"));
            emit(b, format!("{inf} = icmp eq i32 {i}, {INF}"));
            emit(b, format!("{ones} = sext i1 {inf} to i32"));
            emit(b, format!("{top} = lshr i32 {ones}, 1"));
            emit(b, format!("{r} = or i32 {q}, {top}"));
            return r;
        }
        let [w, i, m, num, z, f, q, t, inf] = ["hw", "hb", "ha", "hord", "hz", "hf", "hq", "hi", "hin"].map(|n| self.tmp(n));
        emit(b, format!("{w} = fpext half {v} to float"));
        emit(b, format!("{i} = bitcast float {w} to i32"));
        // Sin signo, los negativos ya son cero; con signo, basta la magnitud.
        if signed {
            emit(b, format!("{m} = and i32 {i}, 2147483647"));
        } else {
            self.decl("declare i32 @llvm.smax.i32(i32, i32)".into());
            emit(b, format!("{m} = call i32 @llvm.smax.i32(i32 {i}, i32 0)"));
        }
        emit(b, format!("{num} = icmp sle i32 {m}, {INF}"));
        emit(b, format!("{z} = select i1 {num}, i32 {}, i32 0", if signed { &i } else { &m }));
        emit(b, format!("{f} = bitcast i32 {z} to float"));
        emit(b, format!("{q} = fptosi float {f} to i32"));
        emit(b, format!("{t} = freeze i32 {q}"));
        emit(b, format!("{inf} = icmp eq i32 {m}, {INF}"));
        if !signed {
            // Todo unos en 32 bits, extendido con signo, es el máximo de cualquier ancho.
            let [ones, r] = ["hs", "hcl"].map(|n| self.tmp(n));
            emit(b, format!("{ones} = sext i1 {inf} to i32"));
            emit(b, format!("{r} = or i32 {t}, {ones}"));
            return self.resize_i32(b, &r, width);
        }
        // El infinito pasa a ser su signo, 0 o -1, y luego se le da la vuelta a los demás bits.
        let dl = int_lty(width);
        let (_, max) = int_min_max(true, width);
        let [s, e, k, x, r] = ["hng", "hs", "hk", "hx", "cv"].map(|n| self.tmp(n));
        emit(b, format!("{s} = ashr i32 {i}, 31"));
        emit(b, format!("{e} = select i1 {inf}, i32 {s}, i32 {t}"));
        let e = self.resize_i32(b, &e, width);
        emit(b, format!("{k} = sext i1 {inf} to {dl}"));
        emit(b, format!("{x} = and {dl} {k}, {max}"));
        emit(b, format!("{r} = xor {dl} {e}, {x}"));
        r
    }

    /// `half` a un entero de 32 bits o más que atrapa: todo finito cabe en `i32`. Solo falla
    /// un exponente lleno o, sin signo, un resultado negativo, que ya lleva su bit. Va en
    /// carriles del `float`, que hay que calcular de todas formas.
    fn deferred_half_to_wide(&mut self, b: &mut Body, v: &str, signed: bool, width: IntWidth) -> String {
        const INF: u32 = 0x7f80_0000;
        let [w, i, m, e, q, t] = ["hw", "hb", "ha", "he", "hq", "hi"].map(|n| self.tmp(n));
        emit(b, format!("{w} = fpext half {v} to float"));
        emit(b, format!("{i} = bitcast float {w} to i32"));
        // Solo el exponente: con toda la magnitud, LLVM haría el valor absoluto en `half` y
        // lo convertiría aparte.
        emit(b, format!("{m} = and i32 {i}, {INF}"));
        emit(b, format!("{e} = add i32 {m}, {}", INF & INF.wrapping_neg()));
        emit(b, format!("{q} = fptosi float {w} to i32"));
        emit(b, format!("{t} = freeze i32 {q}"));
        let bad = if signed {
            e
        } else {
            let o = self.tmp("ho");
            emit(b, format!("{o} = or i32 {t}, {e}"));
            o
        };
        self.fail_word(b, "i32", &bad, true);
        self.resize_i32(b, &t, width)
    }

    /// Si hay que mandarle a LLVM vectorizar un bucle recto de enteros de 64 bits, o prohibírselo,
    /// porque su cuenta de costes se equivoca:
    ///
    /// - `clz`: ni NEON ni AVX2 tienen el de 64 bits y lo imitan con muchas instrucciones. De uno
    ///   en uno es una sola, y gana mientras el bucle no haga mucho más.
    /// - `abs` y `neg` que atrapan, en NEON: cree que con dos carriles no compensa. Luego los
    ///   vectoriza sueltos y pasa cada valor a un registro entero para acumular los fallos.
    ///
    /// Solo sin acumuladores en coma flotante: mandarle vectorizar le deja reordenar sus sumas.
    pub(super) fn vectorize(&self, b: &Body, f: &Frame) -> Option<bool> {
        if f.accs.iter().any(|(.., lt)| !lt.starts_with('i')) {
            return None;
        }
        let body = loop_text(b, f)?;
        if !body.lines().skip(1).all(|l| l.starts_with(' ')) {
            return None;
        }
        let ops = || body.lines().filter_map(|l| l.split_once(" = ")).map(|(_, r)| r).filter(|r| !["phi ", "getelementptr ", "load ", "freeze "].iter().any(|p| r.starts_with(p)));
        let clz = ops().filter(|r| r.starts_with("call i64 @llvm.ctlz.i64(")).count();
        if clz > 0 && !wide_clz() {
            return (ops().count() <= clz_alone() * clz).then_some(false);
        }
        let simple = |r: &str| ["add i64 ", "sub i64 ", "and i64 ", "or i64 ", "xor i64 ", "call i64 @llvm.abs.i64("].iter().any(|p| r.starts_with(p));
        (neon() && body.contains(" = freeze i64 ") && ops().all(simple)).then_some(true)
    }

    /// Un bucle que solo pasa por `float` los `half` de cada posición: con registros de 256
    /// bits hace 8 a la vez. LLVM ve el mismo coste por elemento con 128 y se queda ahí. Sin
    /// sumas en coma flotante: pedir un ancho le deja reordenarlas.
    pub(super) fn half_width(&self, b: &Body, f: &Frame) -> u32 {
        if !x86() || !soft_half() || f.accs.iter().any(|(.., lt)| !lt.starts_with('i')) {
            return 0;
        }
        let Some(body) = loop_text(b, f) else { return 0 };
        // De 32 bits o menos a `half`, LLVM ya elige los registros de 256 bits, y de dos en
        // dos; no si antes hay que recortar.
        let wide = [" = load i64, ", " = call i32 @llvm.umin.i32("].iter().any(|l| body.contains(l));
        let narrows = |l: &str| l.ends_with(" to half") && !l.contains(" = bitcast ") && wide;
        let converts = body.lines().any(|l| l.contains(" = fpext half ") || narrows(l));
        // Un solo bloque y todo por posiciones seguidas; nada de `double`, que irían 4.
        let straight = body.lines().skip(1).all(|l| l.starts_with(' ') && !l.contains(" double ") && !l.contains("i128"));
        // Funciones de `libm`: se llaman de una en una, pero se convierten cuatro cada vez. De ocho
        // en ocho, juntar los resultados cuesta más que lo que ahorra.
        if converts && straight && ["exp", "log", "pow"].iter().any(|g| body.contains(&format!("@llvm.{g}.f32("))) {
            return 4;
        }
        let index = format!(", i64 {}", f.iv);
        // Las del tampón de un bloque también son seguidas.
        let staged = match &self.stream_part {
            Some(stream_blocks::Part::Block { buf, .. }) => format!(", ptr {buf}, "),
            _ => "\n".into(),
        };
        let direct = body.lines().filter(|l| l.contains(" = getelementptr ") && !l.contains(&staged)).all(|l| l.ends_with(&index));
        if converts && straight && direct { 8 } else { 0 }
    }

    /// [`Em::float_to_odd`] con el error `e` en `f64`: solo importan su signo y si es cero.
    fn float_to_odd_f64(&mut self, b: &mut Body, s: &str, e: &str, ef: &str) -> String {
        let (nz, one) = (self.tmp("hnz"), self.tmp("hon"));
        // `±1` con el signo del error, o 0 si es cero o NaN (origen no finito).
        self.decl("declare double @llvm.copysign.f64(double, double)".into());
        emit(b, format!("{one} = call double @llvm.copysign.f64(double 1.0, double {e})"));
        emit(b, format!("{nz} = fcmp one double {e}, 0.0"));
        let sel = self.tmp("hse");
        emit(b, format!("{sel} = select i1 {nz}, double {one}, double 0.0"));
        emit(b, format!("{ef} = fptrunc double {sel} to float"));
        self.float_to_odd(b, s, ef)
    }
}
