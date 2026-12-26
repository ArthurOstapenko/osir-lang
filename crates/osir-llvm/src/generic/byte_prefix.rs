//! Prefijos de dos ventanas y búsquedas de un byte invariante.
use super::*;

pub(super) enum Prefix {
    Windows {
        x_ptr: String,
        y_ptr: String,
        left: String,
        right: String,
    },
    Scan {
        ptr: String,
        base: String,
        needle: String,
        stop_on_equal: bool,
        /// El máximo es un literal de 128 o más. Si no, el bucle escalar va delante.
        fixed: bool,
    },
}

/// Bytes que mira el bucle escalar antes de pasar a los registros anchos, si el máximo
/// solo se sabe en ejecución: una salida temprana cuesta lo mismo que sin ellos.
pub(super) const LEAD: u64 = 4;
/// Máximo desde el que compensa seguir con registros anchos.
pub(super) const WIDE: u64 = 64;

/// Bytes por registro.
fn width() -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::is_x86_64() && std::arch::is_x86_feature_detected!("avx2") {
        return 32;
    }
    16
}

// Las bases deben ser precisamente las que comprueba gen_theta_while.
pub(super) fn recognize(
    module: &Module,
    env: &Body,
    body: RegionId,
    index: &str,
    accs: &[String],
    hoists: &[(Rc<SliceV>, Hoist)],
    max: &Expr,
) -> Option<Prefix> {
    let [acc] = accs else { return None };
    let [(x, hx), rest @ ..] = hoists else {
        return None;
    };
    if rest.len() > 1 {
        return None;
    }
    let region = module.region(body);
    let [before @ .., cmp, inc, sel] = region.nodes.as_slice() else {
        return None;
    };
    // `%w = cast<u8>(x[%k])` solo da nombre al byte leído.
    let mut named: HashMap<&str, &Expr> = HashMap::new();
    let mut offsets = Vec::new();
    for id in before {
        let node = module.node(*id);
        match (&node.kind, node.bindings.as_slice()) {
            (NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width: IntWidth::W8, .. }, value: e @ Expr::Index(..), .. }, [v]) => {
                named.insert(v, e);
            }
            _ => offsets.push(*id),
        }
    }
    let mut names = HashSet::new();
    for (slice, h) in hoists {
        names.insert(slice.name.as_str());
        if slice.atomic.is_some()
            || !matches!(
                slice.elem,
                TypeExpr::Int {
                    signed: false,
                    width: IntWidth::W8,
                    ..
                }
            )
        {
            return None;
        }
        if let Hoist::Off { base_var, .. } = h {
            names.insert(base_var);
        }
    }
    let Mem::Scalar(x_ptr) = &x.mem else {
        return None;
    };
    if !names.insert(index) || !names.insert(acc) {
        return None;
    }
    for &id in &region.nodes {
        let [v] = module.node(id).bindings.as_slice() else {
            return None;
        };
        if !names.insert(v) {
            return None;
        }
    }
    let var = |s: &str| Expr::Var(s.to_string());
    let op = |id, op: &str, expected: &[Expr]| {
        let node = module.node(id);
        let NodeKind::PrimOp { name, args, sem } = &node.kind else {
            return None;
        };
        let args = args.iter().map(|a| match a {
            Expr::Var(v) => named.get(v.as_str()).copied().unwrap_or(a),
            _ => a,
        });
        (name == op && args.eq(expected) && matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))))
            .then(|| var(&node.bindings[0]))
    };
    // Cada suma del cuerpo debe corresponder a una base comprobada.
    // Un acceso directo por el índice usa la base cero sin consumir suma.
    let mut sums = offsets.into_iter();
    let mut window = |slice: &SliceV, h: &Hoist| {
        let (base, subscript) = match h {
            Hoist::Iv => ("0".to_owned(), index),
            Hoist::Off {
                base,
                var: sub,
                base_var,
            } => {
                if op(sums.next()?, "u64.add", &[var(base_var), var(index)])? != var(sub) {
                    return None;
                }
                (base.clone(), sub.as_str())
            }
            Hoist::Rev { .. } | Hoist::Affine { .. } | Hoist::Stride { .. } | Hoist::Step { .. } => return None,
        };
        Some((
            base,
            Expr::Index(Box::new(var(&slice.name)), Box::new(var(subscript))),
        ))
    };
    let (left, a) = window(x, hx)?;
    let (condition, prefix) = if let [(y, hy)] = rest {
        let Mem::Scalar(y_ptr) = &y.mem else {
            return None;
        };
        let (right, b) = window(y, hy)?;
        (
            op(*cmp, "u8.eq", &[a, b])?,
            Prefix::Windows {
                x_ptr: x_ptr.clone(),
                y_ptr: y_ptr.clone(),
                left,
                right,
            },
        )
    } else {
        // Con un límite corto se conserva el bucle escalar: LLVM ya lo desenrolla.
        let fixed = match max {
            Expr::Lit(Literal::UInt(n), _) if *n < 128 => return None,
            Expr::Lit(..) => true,
            _ => false,
        };
        let NodeKind::PrimOp { name, args, .. } = &module.node(*cmp).kind else {
            return None;
        };
        let [lhs, rhs] = args.as_slice() else {
            return None;
        };
        let read = |e: &Expr| matches!(e, Expr::Var(v) if named.get(v.as_str()) == Some(&&a)) || *e == a;
        let needle = if read(lhs) {
            rhs
        } else if read(rhs) {
            lhs
        } else {
            return None;
        };
        // El byte buscado no puede depender del índice, el acumulador ni un valor local.
        let needle = match needle {
            Expr::Lit(Literal::UInt(n), _) if *n <= 255 => n.to_string(),
            Expr::Var(v) if !names.contains(v.as_str()) => {
                let V::S(
                    value,
                    TypeExpr::Int {
                        signed: false,
                        width: IntWidth::W8,
                        ..
                    },
                ) = env.vals.get(v)?
                else {
                    return None;
                };
                value.clone()
            }
            _ => return None,
        };
        let stop_on_equal = match name.as_str() {
            "u8.ne" => true,
            "u8.eq" => false,
            _ => return None,
        };
        let args: Vec<Expr> = args.iter().map(|e| if read(e) { a.clone() } else { e.clone() }).collect();
        (
            op(*cmp, name, &args)?,
            Prefix::Scan {
                ptr: x_ptr.clone(),
                base: left,
                needle,
                stop_on_equal,
                fixed,
            },
        )
    };
    if sums.next().is_some() {
        return None;
    }
    let one = Expr::Lit(Literal::UInt(1), Some(TypeExpr::u64_wrap()));
    let plus = op(*inc, "u64.add", &[var(acc), one])?;
    let next = op(*sel, "select", &[condition.clone(), plus, var(acc)])?;
    let Terminator::Yield(items) = &region.term else {
        return None;
    };
    if !items.iter().map(|(_, v)| v).eq([&condition, &next]) {
        return None;
    }
    Some(prefix)
}

impl Em<'_> {
    // La guarda exterior prueba que los m bytes son válidos; m >= 128.
    // Al final podemos releer bytes ya descartados, nunca salir de la ventana.
    fn byte_scan(
        &mut self,
        b: &mut Body,
        m: &str,
        ptr: &str,
        base: &str,
        needle: &str,
        stop_on_equal: bool,
    ) -> Vec<V> {
        let cmp = if stop_on_equal { "eq" } else { "ne" };
        let count = if cfg!(target_endian = "little") {
            "cttz"
        } else {
            "ctlz"
        };
        self.decl(format!("declare i16 @llvm.{count}.i16(i16, i1)"));
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let wide = self.declare_wide_scan(stop_on_equal);
        let p = format!("scan{}", self.id());
        let mut incoming = Vec::new();
        // Evitar preparar el vector si se sale en los primeros bytes.
        const LEAD: usize = 4;
        for j in 0..LEAD {
            let at = format!("{p}.at{j}");
            incoming.push(format!("[ {j}, %{} ]", b.cur));
            emit(b, format!("%{at}.idx = add nuw i64 {base}, {j}"));
            emit(
                b,
                format!("%{at}.ptr = getelementptr inbounds i8, ptr {ptr}, i64 %{at}.idx"),
            );
            emit(b, format!("%{at}.byte = load i8, ptr %{at}.ptr"));
            emit(
                b,
                format!("%{at}.stop = icmp {cmp} i8 %{at}.byte, {needle}"),
            );
            emit(b, format!("br i1 %{at}.stop, label %{p}.join, label %{at}"));
            block(b, &at);
        }
        let pre = b.cur.clone();
        emit(
            b,
            format!(
                r#"%{p}.a = getelementptr inbounds i8, ptr {ptr}, i64 {base}
  %{p}.seed = insertelement <16 x i8> poison, i8 {needle}, i32 0
  %{p}.broadcast = shufflevector <16 x i8> %{p}.seed, <16 x i8> poison, <16 x i32> zeroinitializer
  %{p}.last = sub nuw i64 {m}, 16
  %{p}.last64 = sub nuw i64 {m}, 64
  br label %{p}.loop
{p}.loop:
  %{p}.k = phi i64 [ {LEAD}, %{pre} ], [ %{p}.next, %{p}.step1 ]
  %{p}.pos = getelementptr inbounds i8, ptr %{p}.a, i64 %{p}.k
  %{p}.x = load <16 x i8>, ptr %{p}.pos, align 1
  %{p}.stop = icmp {cmp} <16 x i8> %{p}.x, %{p}.broadcast
  %{p}.mask = bitcast <16 x i1> %{p}.stop to i16
  %{p}.none = icmp eq i16 %{p}.mask, 0
  %{p}.more = icmp ult i64 %{p}.k, %{p}.last
  %{p}.again = and i1 %{p}.none, %{p}.more
  %{p}.step = add nuw i64 %{p}.k, 16
  %{p}.next = call i64 @llvm.umin.i64(i64 %{p}.step, i64 %{p}.last)
  br i1 %{p}.again, label %{p}.step1, label %{p}.done
{p}.step1:
  %{p}.long = icmp uge i64 %{p}.step, 64
  %{p}.left = icmp ule i64 %{p}.step, %{p}.last64
  %{p}.go = and i1 %{p}.long, %{p}.left
  br i1 %{p}.go, label %{p}.far, label %{p}.loop
{p}.far:
  %{p}.rest = call i64 @{wide}(ptr %{p}.a, i64 %{p}.step, i64 {m}, i8 {needle})
  br label %{p}.join"#
            ),
        );
        incoming.push(format!("[ %{p}.rest, %{p}.far ]"));
        block(b, &format!("{p}.done"));
        emit(
            b,
            format!("%{p}.lane = call i16 @llvm.{count}.i16(i16 %{p}.mask, i1 false)"),
        );
        emit(b, format!("%{p}.bytes = zext i16 %{p}.lane to i64"));
        emit(b, format!("%{p}.len = add nuw i64 %{p}.k, %{p}.bytes"));
        incoming.push(format!("[ %{p}.len, %{} ]", b.cur));
        emit(b, format!("br label %{p}.join"));
        block(b, &format!("{p}.join"));
        emit(b, format!("%{p}.result = phi i64 {}", incoming.join(", ")));
        vec![V::S(format!("%{p}.result"), TypeExpr::u64_wrap())]
    }

    /// Función que sigue una búsqueda desde `%k0`: un registro, y luego cuatro por vuelta en
    /// direcciones alineadas. Exige `%m >= 64`, `%k0 <= %m - 32` y que los bytes anteriores a
    /// `%k0` no la detengan.
    fn declare_wide_scan(&mut self, stop_on_equal: bool) -> String {
        let (w, cmp) = (width(), if stop_on_equal { "eq" } else { "ne" });
        let count = if cfg!(target_endian = "little") { "cttz" } else { "ctlz" };
        let name = format!("osir.scan.{cmp}");
        self.decl(format!("declare i1 @llvm.vector.reduce.or.v{w}i1(<{w} x i1>)"));
        self.decl(format!("declare i{w} @llvm.{count}.i{w}(i{w}, i1)"));
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let mut body = String::new();
        for j in 0..4 {
            let _ = writeln!(body, "  %p{j} = getelementptr inbounds i8, ptr %p, i64 {}", j * w);
            let _ = writeln!(body, "  %x{j} = load <{w} x i8>, ptr %p{j}, align 1");
            let _ = writeln!(body, "  %c{j} = icmp {cmp} <{w} x i8> %x{j}, %v");
        }
        let block4 = 4 * w;
        // En x86, la posición sale de las dos máscaras de 64 bits; en NEON, juntar bits cuesta
        // más que volver a mirar los registros de uno en uno.
        let (found, extra) = if w == 32 {
            let idx = |r: std::ops::Range<usize>| r.map(|i| format!("i32 {i}")).collect::<Vec<_>>().join(", ");
            self.decl(format!("declare i64 @llvm.{count}.i64(i64, i1)"));
            (
                "hit",
                format!(
                    r#"hit:
  %h0 = shufflevector <32 x i1> %c0, <32 x i1> %c1, <64 x i32> <{pair}>
  %h1 = shufflevector <32 x i1> %c2, <32 x i1> %c3, <64 x i32> <{pair}>
  %m0 = bitcast <64 x i1> %h0 to i64
  %m1 = bitcast <64 x i1> %h1 to i64
  %first = icmp ne i64 %m0, 0
  %hm = select i1 %first, i64 %m0, i64 %m1
  %hb = select i1 %first, i64 0, i64 64
  %hl = call i64 @llvm.{count}.i64(i64 %hm, i1 true)
  %hk = add nuw i64 %k, %hb
  %hr = add nuw i64 %hk, %hl
  ret i64 %hr
"#,
                    pair = idx(0..64)
                ),
            )
        } else {
            ("tail", String::new())
        };
        let align = align_loop(&mut self.decls);
        let from_wide = if found == "tail" { ", [ %k, %wide ]" } else { "" };
        self.decl(format!(
            r#"define internal i64 @{name}(ptr readonly %a, i64 %k0, i64 %m, i8 %needle) noinline nounwind willreturn memory(argmem: read) {{
entry:
  %seed = insertelement <{w} x i8> poison, i8 %needle, i32 0
  %v = shufflevector <{w} x i8> %seed, <{w} x i8> poison, <{w} x i32> zeroinitializer
  %last = sub nuw i64 %m, {w}
  %q0 = getelementptr inbounds i8, ptr %a, i64 %k0
  %y0 = load <{w} x i8>, ptr %q0, align 1
  %d0 = icmp {cmp} <{w} x i8> %y0, %v
  %mask0 = bitcast <{w} x i1> %d0 to i{w}
  %none0 = icmp eq i{w} %mask0, 0
  br i1 %none0, label %start, label %done
start:
  %q1 = getelementptr inbounds i8, ptr %q0, i64 {w}
  %qi = ptrtoint ptr %q1 to i64
  %off = and i64 %qi, {off}
  %k0w = add nuw i64 %k0, {w}
  %k1 = sub nuw i64 %k0w, %off
  %room = sub nuw i64 %m, %k1
  %big = icmp uge i64 %room, {block4}
  %stop = sub i64 %m, {block4}
  br i1 %big, label %wide, label %tail
wide:
  %k = phi i64 [ %k1, %start ], [ %kn, %more ]
  %p = getelementptr inbounds i8, ptr %a, i64 %k
{body}  %c01 = or <{w} x i1> %c0, %c1
  %c23 = or <{w} x i1> %c2, %c3
  %cs = or <{w} x i1> %c01, %c23
  %any = call i1 @llvm.vector.reduce.or.v{w}i1(<{w} x i1> %cs)
  br i1 %any, label %{found}, label %more
more:
  %kn = add nuw i64 %k, {block4}
  %again = icmp ule i64 %kn, %stop
  br i1 %again, label %wide, label %tail{align}
{extra}tail:
  %ks = phi i64 [ %k1, %start ], [ %kn, %more ]{from_wide}
  %t0 = call i64 @llvm.umin.i64(i64 %ks, i64 %last)
  br label %one
one:
  %t = phi i64 [ %t0, %tail ], [ %tn, %one ]
  %q = getelementptr inbounds i8, ptr %a, i64 %t
  %y = load <{w} x i8>, ptr %q, align 1
  %d = icmp {cmp} <{w} x i8> %y, %v
  %mask = bitcast <{w} x i1> %d to i{w}
  %none = icmp eq i{w} %mask, 0
  %rest = icmp ult i64 %t, %last
  %go = and i1 %none, %rest
  %ts = add nuw i64 %t, {w}
  %tn = call i64 @llvm.umin.i64(i64 %ts, i64 %last)
  br i1 %go, label %one, label %done
done:
  %dk = phi i64 [ %k0, %entry ], [ %t, %one ]
  %dm = phi i{w} [ %mask0, %entry ], [ %mask, %one ]
  %lane = call i{w} @llvm.{count}.i{w}(i{w} %dm, i1 false)
  %bytes = zext i{w} %lane to i64
  %len = add nuw i64 %dk, %bytes
  ret i64 %len
}}"#,
            off = w - 1
        ));
        name
    }

    /// Búsqueda con el máximo dinámico `m`, tras los primeros `LEAD` bytes. `head` es lo
    /// que contó el bucle escalar hasta `min(m, LEAD)`.
    pub(super) fn byte_scan_rest(&mut self, b: &mut Body, m: &str, prefix: &Prefix, head: &str) -> Vec<V> {
        let Prefix::Scan { ptr, base, needle, stop_on_equal, .. } = prefix else {
            unreachable!("solo las búsquedas")
        };
        let wide = self.declare_wide_scan(*stop_on_equal);
        let p = format!("scan{}", self.id());
        let pre = b.cur.clone();
        emit(b, format!("%{p}.full = icmp eq i64 {head}, {LEAD}"));
        emit(b, format!("%{p}.long = icmp uge i64 {m}, {WIDE}"));
        emit(b, format!("%{p}.go = and i1 %{p}.full, %{p}.long"));
        emit(b, format!("br i1 %{p}.go, label %{p}.far, label %{p}.join"));
        block(b, &format!("{p}.far"));
        emit(b, format!("%{p}.a = getelementptr inbounds i8, ptr {ptr}, i64 {base}"));
        emit(b, format!("%{p}.rest = call i64 @{wide}(ptr %{p}.a, i64 {LEAD}, i64 {m}, i8 {needle})"));
        emit(b, format!("br label %{p}.join"));
        block(b, &format!("{p}.join"));
        emit(b, format!("%{p}.result = phi i64 [ {head}, %{pre} ], [ %{p}.rest, %{p}.far ]"));
        vec![V::S(format!("%{p}.result"), TypeExpr::u64_wrap())]
    }

    // Ambas ventanas caben y m >= 8. La última palabra puede solaparse
    // con la anterior: los bytes que se vuelven a leer ya eran iguales.
    pub(super) fn byte_prefix(&mut self, b: &mut Body, m: &str, prefix: Prefix) -> Vec<V> {
        let (x_ptr, y_ptr, left, right) = match prefix {
            Prefix::Windows {
                x_ptr,
                y_ptr,
                left,
                right,
            } => (x_ptr, y_ptr, left, right),
            Prefix::Scan {
                ptr,
                base,
                needle,
                stop_on_equal,
                ..
            } => return self.byte_scan(b, m, &ptr, &base, &needle, stop_on_equal),
        };
        let count = if cfg!(target_endian = "little") {
            "cttz"
        } else {
            "ctlz"
        };
        self.decl(format!("declare i64 @llvm.{count}.i64(i64, i1)"));
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.declare_prefix_v64(count);
        let p = format!("prefix{}", self.id());
        let pre = b.cur.clone();
        emit(
            b,
            format!(
                r#"%{p}.a = getelementptr inbounds i8, ptr {x_ptr}, i64 {left}
  %{p}.b = getelementptr inbounds i8, ptr {y_ptr}, i64 {right}
  %{p}.x0 = load i64, ptr %{p}.a, align 1
  %{p}.y0 = load i64, ptr %{p}.b, align 1
  %{p}.d0 = xor i64 %{p}.x0, %{p}.y0
  %{p}.ne0 = icmp ne i64 %{p}.d0, 0
  %{p}.eq8 = icmp eq i64 {m}, 8
  %{p}.early = or i1 %{p}.ne0, %{p}.eq8
  br i1 %{p}.early, label %{p}.done, label %{p}.cont
{p}.cont:
  %{p}.lt16 = icmp ult i64 {m}, 16
  br i1 %{p}.lt16, label %{p}.tail8, label %{p}.prep16
{p}.tail8:
  %{p}.last8 = sub nuw i64 {m}, 8
  %{p}.tpa = getelementptr inbounds i8, ptr %{p}.a, i64 %{p}.last8
  %{p}.tpb = getelementptr inbounds i8, ptr %{p}.b, i64 %{p}.last8
  %{p}.tx = load i64, ptr %{p}.tpa, align 1
  %{p}.ty = load i64, ptr %{p}.tpb, align 1
  %{p}.td = xor i64 %{p}.tx, %{p}.ty
  br label %{p}.done
{p}.prep16:
  %{p}.last16 = sub nuw i64 {m}, 16
  %{p}.kinit = call i64 @llvm.umin.i64(i64 8, i64 %{p}.last16)
  %{p}.ge88 = icmp uge i64 {m}, 88
  br label %{p}.loop
{p}.loop:
  %{p}.k = phi i64 [ %{p}.kinit, %{p}.prep16 ], [ %{p}.next, %{p}.stepbb ]
  %{p}.pa0 = getelementptr inbounds i8, ptr %{p}.a, i64 %{p}.k
  %{p}.pb0 = getelementptr inbounds i8, ptr %{p}.b, i64 %{p}.k
  %{p}.k8 = add nuw i64 %{p}.k, 8
  %{p}.pa1 = getelementptr inbounds i8, ptr %{p}.a, i64 %{p}.k8
  %{p}.pb1 = getelementptr inbounds i8, ptr %{p}.b, i64 %{p}.k8
  %{p}.ax0 = load i64, ptr %{p}.pa0, align 1
  %{p}.ax1 = load i64, ptr %{p}.pa1, align 1
  %{p}.bx0 = load i64, ptr %{p}.pb0, align 1
  %{p}.bx1 = load i64, ptr %{p}.pb1, align 1
  %{p}.ld0 = xor i64 %{p}.ax0, %{p}.bx0
  %{p}.ld1 = xor i64 %{p}.ax1, %{p}.bx1
  %{p}.any = or i64 %{p}.ld0, %{p}.ld1
  %{p}.same = icmp eq i64 %{p}.any, 0
  %{p}.more = icmp ult i64 %{p}.k, %{p}.last16
  %{p}.again = and i1 %{p}.same, %{p}.more
  %{p}.step = add nuw i64 %{p}.k, 16
  %{p}.next = call i64 @llvm.umin.i64(i64 %{p}.step, i64 %{p}.last16)
  br i1 %{p}.again, label %{p}.stepbb, label %{p}.done16
{p}.stepbb:
  br i1 %{p}.ge88, label %{p}.call64, label %{p}.loop
{p}.done16:
  %{p}.feq = icmp eq i64 %{p}.ld0, 0
  %{p}.kfin = select i1 %{p}.feq, i64 %{p}.k8, i64 %{p}.k
  %{p}.dfin = select i1 %{p}.feq, i64 %{p}.ld1, i64 %{p}.ld0
  br label %{p}.done"#
            ),
        );
        block(b, &format!("{p}.done"));
        emit(
            b,
            format!(
                "%{p}.kd = phi i64 [ 0, %{pre} ], [ %{p}.last8, %{p}.tail8 ], [ %{p}.kfin, %{p}.done16 ]"
            ),
        );
        emit(
            b,
            format!(
                "%{p}.diff = phi i64 [ %{p}.d0, %{pre} ], [ %{p}.td, %{p}.tail8 ], [ %{p}.dfin, %{p}.done16 ]"
            ),
        );
        // Con diff=0 el intrínseco devuelve 64: la última palabra cuenta entera.
        emit(
            b,
            format!("%{p}.bits = call i64 @llvm.{count}.i64(i64 %{p}.diff, i1 false)"),
        );
        emit(b, format!("%{p}.bytes = lshr i64 %{p}.bits, 3"));
        emit(b, format!("%{p}.len = add nuw i64 %{p}.kd, %{p}.bytes"));
        emit(b, format!("br label %{p}.join"));
        block(b, &format!("{p}.call64"));
        emit(
            b,
            format!("%{p}.v64res = call i64 @osir.prefix.v64(ptr %{p}.a, ptr %{p}.b, i64 {m})"),
        );
        emit(b, format!("br label %{p}.join"));
        block(b, &format!("{p}.join"));
        emit(
            b,
            format!("%{p}.res = phi i64 [ %{p}.len, %{p}.done ], [ %{p}.v64res, %{p}.call64 ]"),
        );
        vec![V::S(format!("%{p}.res"), TypeExpr::u64_wrap())]
    }

    fn declare_prefix_v64(&mut self, count: &str) {
        let body = if width() == 32 {
            self.decl("declare i64 @llvm.vector.reduce.or.v4i64(<4 x i64>)".into());
            PREFIX_32
        } else {
            PREFIX_16
        };
        self.decl(format!(
            r#"define internal i64 @osir.prefix.v64(ptr readonly %a, ptr readonly %b, i64 %m) noinline cold nounwind willreturn memory(argmem: read) {{
entry:
  %vlim = sub nuw i64 %m, 64
  %last16 = sub nuw i64 %m, 16
  br label %v64
v64:
  %vk = phi i64 [ 24, %entry ], [ %vkn, %v64 ]
{body}  %vok = icmp eq i64 %vany, 0
  %vkn = add nuw i64 %vk, 64
  %vmore = icmp ule i64 %vkn, %vlim
  %vgo = and i1 %vok, %vmore
  br i1 %vgo, label %v64, label %v64done
v64done:
  %kpost = select i1 %vok, i64 %vkn, i64 %vk
  %kinit = call i64 @llvm.umin.i64(i64 %kpost, i64 %last16)
  br label %tail16
tail16:
  %k = phi i64 [ %kinit, %v64done ], [ %next, %tail16 ]
  %pa0 = getelementptr inbounds i8, ptr %a, i64 %k
  %pb0 = getelementptr inbounds i8, ptr %b, i64 %k
  %k8 = add nuw i64 %k, 8
  %pa1 = getelementptr inbounds i8, ptr %a, i64 %k8
  %pb1 = getelementptr inbounds i8, ptr %b, i64 %k8
  %ax0 = load i64, ptr %pa0, align 1
  %ax1 = load i64, ptr %pa1, align 1
  %bx0 = load i64, ptr %pb0, align 1
  %bx1 = load i64, ptr %pb1, align 1
  %ld0 = xor i64 %ax0, %bx0
  %ld1 = xor i64 %ax1, %bx1
  %any = or i64 %ld0, %ld1
  %same = icmp eq i64 %any, 0
  %more = icmp ult i64 %k, %last16
  %again = and i1 %same, %more
  %step = add nuw i64 %k, 16
  %next = call i64 @llvm.umin.i64(i64 %step, i64 %last16)
  br i1 %again, label %tail16, label %done
done:
  %feq = icmp eq i64 %ld0, 0
  %kfin = select i1 %feq, i64 %k8, i64 %k
  %dfin = select i1 %feq, i64 %ld1, i64 %ld0
  %bits = call i64 @llvm.{count}.i64(i64 %dfin, i1 false)
  %bytes = lshr i64 %bits, 3
  %len = add nuw i64 %kfin, %bytes
  ret i64 %len
}}"#
        ));
    }
}

/// Una vuelta de 64 bytes de `osir.prefix.v64`: `%vany` es cero si coinciden.
const PREFIX_16: &str = r#"  %vpa0 = getelementptr inbounds i8, ptr %a, i64 %vk
  %vpb0 = getelementptr inbounds i8, ptr %b, i64 %vk
  %vpa1 = getelementptr inbounds i8, ptr %vpa0, i64 16
  %vpb1 = getelementptr inbounds i8, ptr %vpb0, i64 16
  %vpa2 = getelementptr inbounds i8, ptr %vpa0, i64 32
  %vpb2 = getelementptr inbounds i8, ptr %vpb0, i64 32
  %vpa3 = getelementptr inbounds i8, ptr %vpa0, i64 48
  %vpb3 = getelementptr inbounds i8, ptr %vpb0, i64 48
  %va0 = load <16 x i8>, ptr %vpa0, align 1
  %vb0 = load <16 x i8>, ptr %vpb0, align 1
  %vx0 = xor <16 x i8> %va0, %vb0
  %va1 = load <16 x i8>, ptr %vpa1, align 1
  %vb1 = load <16 x i8>, ptr %vpb1, align 1
  %vx1 = xor <16 x i8> %va1, %vb1
  %va2 = load <16 x i8>, ptr %vpa2, align 1
  %vb2 = load <16 x i8>, ptr %vpb2, align 1
  %vx2 = xor <16 x i8> %va2, %vb2
  %va3 = load <16 x i8>, ptr %vpa3, align 1
  %vb3 = load <16 x i8>, ptr %vpb3, align 1
  %vx3 = xor <16 x i8> %va3, %vb3
  %vo01 = or <16 x i8> %vx0, %vx1
  %vo23 = or <16 x i8> %vx2, %vx3
  %vo = or <16 x i8> %vo01, %vo23
  %v2 = bitcast <16 x i8> %vo to <2 x i64>
  %vlo = extractelement <2 x i64> %v2, i32 0
  %vhi = extractelement <2 x i64> %v2, i32 1
  %vany = or i64 %vlo, %vhi
"#;
const PREFIX_32: &str = r#"  %vk0 = add nuw i64 %vk, 0
  %vk1 = add nuw i64 %vk, 32
  %vpa0 = getelementptr inbounds i8, ptr %a, i64 %vk0
  %vpb0 = getelementptr inbounds i8, ptr %b, i64 %vk0
  %va0 = load <4 x i64>, ptr %vpa0, align 1
  %vb0 = load <4 x i64>, ptr %vpb0, align 1
  %vx0 = xor <4 x i64> %va0, %vb0
  %vpa1 = getelementptr inbounds i8, ptr %a, i64 %vk1
  %vpb1 = getelementptr inbounds i8, ptr %b, i64 %vk1
  %va1 = load <4 x i64>, ptr %vpa1, align 1
  %vb1 = load <4 x i64>, ptr %vpb1, align 1
  %vx1 = xor <4 x i64> %va1, %vb1
  %vo = or <4 x i64> %vx0, %vx1
  %vany = call i64 @llvm.vector.reduce.or.v4i64(<4 x i64> %vo)
"#;
