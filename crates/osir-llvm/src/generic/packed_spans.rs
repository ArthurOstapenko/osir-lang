//! Tramos con dos longitudes en un byte, extensiones de 255 y distancia LE16.
//! Se exige el DAG completo, incluidos los resultados y las ramas sin extensión.
//! Ningún nombre del programa ni de sus funciones interviene en la selección.
use super::*;

struct Pattern<'a> {
    module: &'a Module,
    region: &'a Region,
    nodes: std::slice::Iter<'a, NodeId>,
}

fn num(n: u64) -> Expr {
    Expr::Lit(Literal::UInt(n), Some(TypeExpr::u64_wrap()))
}

impl<'a> Pattern<'a> {
    fn new(module: &'a Module, id: RegionId) -> Self {
        let region = module.region(id);
        Self {
            module,
            region,
            nodes: region.nodes.iter(),
        }
    }

    fn next(&mut self) -> Option<&'a Node> {
        Some(self.module.node(*self.nodes.next()?))
    }

    fn result(node: &Node) -> Option<Expr> {
        let [v] = node.bindings.as_slice() else {
            return None;
        };
        Some(Expr::Var(v.clone()))
    }

    fn end(self, expected: &[Expr]) -> Option<()> {
        let Terminator::Yield(items) = &self.region.term else {
            return None;
        };
        (self.nodes.len() == 0 && items.iter().map(|(_, e)| e).eq(expected)).then_some(())
    }

    fn byte(&mut self, src: &Expr, index: &Expr) -> Option<Expr> {
        let n = self.next()?;
        let NodeKind::Cast {
            target_ty,
            value: Expr::Index(s, i),
        } = &n.kind
        else {
            return None;
        };
        if *target_ty != TypeExpr::u64_wrap() || **s != *src || **i != *index {
            return None;
        }
        Self::result(n)
    }

    fn op(&mut self, op: &str, x: &Expr, y: &Expr) -> Option<Expr> {
        let n = self.next()?;
        let NodeKind::PrimOp { name, sem, args } = &n.kind else {
            return None;
        };
        let [a, b] = args.as_slice() else { return None };
        if name != op || a != x || b != y || !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))) {
            return None;
        }
        Self::result(n)
    }

    fn gamma<const N: usize>(
        &mut self,
        test: &Expr,
        other: &[Expr; N],
    ) -> Option<(Self, [Expr; N])> {
        let n = self.next()?;
        let NodeKind::Gamma {
            cond,
            then_region,
            else_region,
        } = &n.kind
        else {
            return None;
        };
        if cond != test {
            return None;
        }
        Self::new(self.module, *else_region).end(other)?;
        let vars: &[String; N] = n.bindings.as_slice().try_into().ok()?;
        Some((
            Self::new(self.module, *then_region),
            vars.clone().map(Expr::Var),
        ))
    }

    // Con max>0 y el primer byte <255 el bucle ejecuta exactamente una vuelta.
    fn extension(&mut self, src: &Expr, at: &Expr, nibble: &Expr) -> Option<([Expr; 2], Expr)> {
        let test = self.op("u64.eq", nibble, &num(15))?;
        let (mut yes, outputs) = self.gamma(&test, &[at.clone(), num(0)])?;
        let n = yes.next()?;
        let NodeKind::ThetaWhile {
            max,
            inits,
            acc_vars,
            body,
            ..
        } = &n.kind
        else {
            return None;
        };
        let [p, sum] = acc_vars.as_slice() else {
            return None;
        };
        let [end, total] = n.bindings.as_slice() else {
            return None;
        };
        if inits != &[at.clone(), num(0)] {
            return None;
        }
        let mut step = Self::new(self.module, *body);
        let pos = Expr::Var(p.clone());
        let byte = step.byte(src, &pos)?;
        let add = step.op("u64.add", &Expr::Var(sum.clone()), &byte)?;
        let more = step.op("u64.eq", &byte, &num(255))?;
        let inc = step.op("u64.add", &pos, &num(1))?;
        step.end(&[more, inc, add])?;
        yes.end(&[Expr::Var(end.clone()), Expr::Var(total.clone())])?;
        Some((outputs, max.clone()))
    }
}

// Las expresiones del patrón comparan identificadores. Se admite que dos
// ramas hermanas reutilicen nombres, pero no ocultar un valor de un ancestro.
pub(super) fn unique(module: &Module, id: RegionId, outer: &HashSet<String>) -> bool {
    let mut names = outer.clone();
    for &nid in &module.region(id).nodes {
        let n = module.node(nid);
        if !n.bindings.iter().all(|v| names.insert(v.clone())) {
            return false;
        }
        let mut inner = names.clone();
        if !facts::node_binders(&n.kind)
            .into_iter()
            .all(|v| inner.insert(v))
            || !facts::child_regions(&n.kind)
                .into_iter()
                .all(|rid| unique(module, rid, &inner))
        {
            return false;
        }
    }
    true
}

pub(super) fn recognize(module: &Module, lp: &LoopParts, b: &Body) -> Option<(String, String)> {
    let (size, j) = lp.segment.as_ref()?;
    if *size != num(65536) || !lp.extra_accs.is_empty() {
        return None;
    }
    let src = lp.spans.as_ref()?;
    let ip = Expr::Var(lp.acc_var.clone()?);
    let mut r = Pattern::new(module, lp.body);
    let t = r.byte(src, &ip)?;
    let start = r.op("u64.add", &ip, &num(1))?;
    let high = r.op("u64.shr", &t, &num(4))?;
    let low = r.op("u64.and", &t, &num(15))?;
    let ([p, ext], max) = r.extension(src, &start, &high)?;
    let len = r.op("u64.add", &high, &ext)?;
    let off = r.op("u64.add", &p, &len)?;
    let base = r.op("u64.shl", &Expr::Var(j.clone()), &num(16))?;
    let end = r.op("u64.add", &base, &num(65536))?;
    let NodeKind::PrimOp { args, .. } = &module.node(*r.nodes.as_slice().first()?).kind else {
        return None;
    };
    let limit = args.get(1)?;
    let hi = r.op("u64.min", &end, limit)?;
    let room = r.op("u64.sub", &hi, &Expr::Var(lp.idx_var.clone()))?;
    let last = r.op("u64.ge", &len, &room)?;
    let branch = r.next()?;
    let NodeKind::Gamma {
        cond,
        then_region,
        else_region,
    } = &branch.kind
    else {
        return None;
    };
    let [next, dist, count] = branch.bindings.as_slice() else {
        return None;
    };
    if *cond != last {
        return None;
    }
    Pattern::new(module, *then_region).end(&[off.clone(), num(0), num(0)])?;
    let mut m = Pattern::new(module, *else_region);
    let a = m.byte(src, &off)?;
    let one = m.op("u64.add", &off, &num(1))?;
    let z = m.byte(src, &one)?;
    let upper = m.op("u64.shl", &z, &num(8))?;
    let d = m.op("u64.or", &a, &upper)?;
    let two = m.op("u64.add", &off, &num(2))?;
    let ([after, mx], max2) = m.extension(src, &two, &low)?;
    if max != max2 {
        return None;
    }
    let min = m.op("u64.add", &low, &num(4))?;
    let amount = m.op("u64.add", &min, &mx)?;
    m.end(&[after, d, amount])?;
    r.end(&[
        p,
        len,
        Expr::Var(dist.clone()),
        Expr::Var(count.clone()),
        Expr::Var(next.clone()),
    ])?;
    let scalar = |e: &Expr| {
        let Expr::Var(v) = e else { return None };
        let V::S(reg, ty) = b.vals.get(v)? else {
            return None;
        };
        (*ty == TypeExpr::u64_wrap()).then(|| reg.clone())
    };
    let (Expr::Var(src), Expr::Var(max_name), Expr::Var(end_name)) = (src, &max, limit) else {
        return None;
    };
    let mut outer = HashSet::from([src.clone(), max_name.clone(), end_name.clone()]);
    for v in [j, &lp.idx_var, lp.acc_var.as_ref()?, lp.elem_var.as_ref()?] {
        if !outer.insert(v.clone()) {
            return None;
        }
    }
    if !unique(module, lp.body, &outer) {
        return None;
    }
    Some((scalar(&max)?, scalar(limit)?))
}

impl Em<'_> {
    // Para d < 16, los d bytes anteriores determinan toda la coincidencia.
    // Una máscara por vector evita releer lo que acaba de escribir el anterior.
    fn repeat_short_period(&mut self, b: &mut Body, p: &str, to: &str) {
        let masks = (1..16)
            .flat_map(|d| (0..96).map(move |i| format!("i8 {}", i % d)))
            .collect::<Vec<_>>();
        self.decl(format!(
            "@.osir.span.period = private constant [1440 x i8] [{}], align 16",
            masks.join(", ")
        ));
        self.decl_byte_shuffle();
        emit(b, format!("%{p}.neg = sub i64 0, %{p}.d"));
        emit(
            b,
            format!("%{p}.seed = getelementptr i8, ptr {to}, i64 %{p}.neg"),
        );
        // La carga cabe en el margen de salida. TBL ignora las vías sin inicializar.
        emit(
            b,
            format!("%{p}.v = load <16 x i8>, ptr %{p}.seed, align 1"),
        );
        emit(b, format!("%{p}.prefix = freeze <16 x i8> %{p}.v"));
        emit(
            b,
            format!("%{p}.row = getelementptr [96 x i8], ptr @.osir.span.period, i64 %{p}.dm"),
        );
        for offset in (0..96).step_by(16) {
            let v = format!("%{p}.repeat{offset}");
            emit(
                b,
                format!("{v}.mask = getelementptr i8, ptr %{p}.row, i64 {offset}"),
            );
            emit(
                b,
                format!("{v}.idx = load <16 x i8>, ptr {v}.mask, align 16"),
            );
            emit(
                b,
                format!(
                    "{v} = call <16 x i8> @{}(<16 x i8> %{p}.prefix, <16 x i8> {v}.idx)", super::shuffle_fn()
                ),
            );
            emit(
                b,
                format!("{v}.dst = getelementptr inbounds i8, ptr {to}, i64 {offset}"),
            );
            emit(b, format!("store <16 x i8> {v}, ptr {v}.dst, align 1"));
        }
    }

    // Un segmento sin referencias tiene una representación de la
    // longitud determinada por su tamaño: q bytes 255 y un resto.
    // Verificar el prefijo completo antes de escribir, incluyendo el
    // límite de iteraciones del programa y el final calculado en el cuerpo.
    // Los segmentos cortos o que no coinciden mantienen el recorrido normal.
    pub(super) fn declare_literal_block(&mut self) {
        self.decl(r#"define internal i64 @osir.literal.block(ptr %src, i64 %size, i64 %ip, ptr %out, i64 %lo, i64 %hi, i64 %limit, i64 %max) noinline nounwind {
entry:
  %len = sub i64 %hi, %lo
  %nominal = add i64 %lo, 65536
  %earlier = icmp ult i64 %limit, %nominal
  %bound = select i1 %earlier, i64 %limit, i64 %nominal
  %fits = icmp eq i64 %bound, %hi
  %large = icmp uge i64 %len, 2055
  %valid = icmp ult i64 %ip, %size
  %ok = and i1 %fits, %large
  %read = and i1 %valid, %ok
  br i1 %read, label %head, label %fail
head:
  %start = getelementptr inbounds i8, ptr %src, i64 %ip
  %token = load i8, ptr %start
  %long = icmp uge i8 %token, -16
  br i1 %long, label %check, label %fail
check:
  %extra = sub nuw i64 %len, 15
  %q = udiv i64 %extra, 255
  %r = urem i64 %extra, 255
  %last = trunc i64 %r to i8
  %header = add nuw i64 %q, 2
  %need = add nuw i64 %len, %header
  %avail = sub nuw i64 %size, %ip
  %enough = icmp uge i64 %avail, %need
  %iterations = icmp ult i64 %q, %max
  %safe = and i1 %enough, %iterations
  br i1 %safe, label %tail, label %fail
tail:
  %ext = getelementptr inbounds i8, ptr %start, i64 1
  %final = getelementptr inbounds i8, ptr %ext, i64 %q
  %x = load i8, ptr %final
  %same = icmp eq i8 %x, %last
  %end = sub nuw i64 %q, 8
  br i1 %same, label %loop, label %fail
loop:
  %i = phi i64 [0, %tail], [%next, %body]
  %p = getelementptr inbounds i8, ptr %ext, i64 %i
  %v = load i64, ptr %p, align 1
  %match = icmp eq i64 %v, -1
  br i1 %match, label %body, label %fail
body:
  %inc = add nuw i64 %i, 8
  %full = icmp ule i64 %inc, %end
  %next = select i1 %full, i64 %inc, i64 %end
  %more = icmp ult i64 %i, %end
  br i1 %more, label %loop, label %copy
copy:
  %bytes = getelementptr inbounds i8, ptr %start, i64 %header
  %dst = getelementptr inbounds i8, ptr %out, i64 %lo
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %bytes, i64 %len, i1 false)
  ret i64 %need
fail:
  ret i64 0
}"#.into());
    }

    /// Con 101 bytes de entrada caben token, extensión, 96 literales,
    /// distancia y extensión de coincidencia. Los 192 de salida permiten
    /// hasta 96 literales y 96 bytes de coincidencia. Con ese margen los
    /// literales no agotan la salida. Si la coincidencia supera los 96
    /// bytes, se retoma el cuerpo original.
    /// Este solo lee el origen disjunto y el prefijo anterior a iv, de modo
    /// que repetir la copia de literales no cambia lo que se observa.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn packed_span(
        &mut self,
        b: &mut Body,
        k: u32,
        ip: &str,
        data: &str,
        size: &str,
        out: &str,
        iv: &str,
        lo: &str,
        hi: &str,
        max: &str,
        limit: &str,
    ) {
        let p = format!("packed{k}");
        b.needs_trap = true;
        emit(
            b,
            format!(
                r#"%{p}.in = icmp ult i64 {ip}, {size}
  br i1 %{p}.in, label %{p}.head, label %trap
{p}.head:
  %{p}.src = getelementptr inbounds i8, ptr {data}, i64 {ip}
  %{p}.token = load i8, ptr %{p}.src
  %{p}.t = zext i8 %{p}.token to i64
  %{p}.h = lshr i64 %{p}.t, 4
  %{p}.l = and i64 %{p}.t, 15
  %{p}.avail = sub i64 {size}, {ip}
  %{p}.room = sub i64 {hi}, {iv}
  %{p}.read = icmp uge i64 %{p}.avail, 101
  %{p}.write = icmp uge i64 %{p}.room, 192
  %{p}.space = and i1 %{p}.read, %{p}.write
  %{p}.loop = icmp ne i64 {max}, 0
  %{p}.end = icmp uge i64 {limit}, {hi}
  %{p}.bounds = and i1 %{p}.loop, %{p}.end
  %{p}.ok = and i1 %{p}.space, %{p}.bounds
  br i1 %{p}.ok, label %{p}.lit, label %{p}.slow, !prof !{{!"branch_weights", i32 99, i32 1}}
{p}.lit:
  %{p}.dst = getelementptr inbounds i8, ptr {out}, i64 {iv}
  %{p}.first = add i64 {ip}, 1
  %{p}.long = icmp eq i64 %{p}.h, 15
  br i1 %{p}.long, label %{p}.ext, label %{p}.simple
{p}.simple:
  %{p}.a = getelementptr inbounds i8, ptr {data}, i64 %{p}.first
  call void @llvm.memcpy.p0.p0.i64(ptr %{p}.dst, ptr %{p}.a, i64 16, i1 false)
  br label %{p}.offset
{p}.ext:
  %{p}.x = getelementptr inbounds i8, ptr {data}, i64 %{p}.first
  %{p}.xb = load i8, ptr %{p}.x
  %{p}.extra = zext i8 %{p}.xb to i64
  %{p}.len = add i64 %{p}.extra, 15
  %{p}.fits = icmp ule i64 %{p}.len, 96
  br i1 %{p}.fits, label %{p}.wide, label %{p}.slow
{p}.wide:
  %{p}.second = add i64 {ip}, 2
  %{p}.b = getelementptr inbounds i8, ptr {data}, i64 %{p}.second
  call void @llvm.memcpy.p0.p0.i64(ptr %{p}.dst, ptr %{p}.b, i64 96, i1 false)
  br label %{p}.offset
{p}.offset:
  %{p}.c = phi i64 [ %{p}.h, %{p}.simple ], [ %{p}.len, %{p}.wide ]
  %{p}.at = phi i64 [ %{p}.first, %{p}.simple ], [ %{p}.second, %{p}.wide ]
  %{p}.i = add i64 %{p}.at, %{p}.c
  %{p}.ptr = getelementptr inbounds i8, ptr {data}, i64 %{p}.i
  %{p}.pair = load i16, ptr %{p}.ptr, align 1
  %{p}.d = zext i16 %{p}.pair to i64
  %{p}.i2 = add i64 %{p}.i, 2
  %{p}.op = add i64 {iv}, %{p}.c
  %{p}.written = sub i64 %{p}.op, {lo}
  %{p}.dm = sub i64 %{p}.d, 1
  %{p}.valid = icmp ult i64 %{p}.dm, %{p}.written
  %{p}.more = icmp eq i64 %{p}.l, 15
  br i1 %{p}.more, label %{p}.extra_m, label %{p}.short
{p}.extra_m:
  %{p}.e = getelementptr inbounds i8, ptr {data}, i64 %{p}.i2
  %{p}.eb = load i8, ptr %{p}.e
  %{p}.em = zext i8 %{p}.eb to i64
  %{p}.mlong = add i64 %{p}.em, 19
  %{p}.i3 = add i64 %{p}.i, 3
  %{p}.fits_m = icmp ule i64 %{p}.mlong, 96
  br i1 %{p}.fits_m, label %{p}.wide_m, label %{p}.slow
{p}.wide_m:
  br i1 %{p}.valid, label %{p}.copy_long, label %trap
{p}.short:
  %{p}.mshort = add i64 %{p}.l, 4
  br i1 %{p}.valid, label %{p}.copy_short, label %trap"#
            ),
        );
        // Para 4..18 bytes mantenemos dos vectores sin bifurcar por distancia.
        let distance = format!("%{p}.d");
        block(b, &format!("{p}.copy_short"));
        let short = self.tmp("spto");
        emit(
            b,
            format!("{short} = getelementptr inbounds i8, ptr {out}, i64 %{p}.op"),
        );
        self.copy_blocks(b, &short, &distance, true, 32);
        emit(b, format!("br label %{p}.copy"));

        // Para 19..96 bytes, a partir de d=16 cada carga ya está definida
        // si se respeta el orden de copia. No hace falta aplicar TBL.
        block(b, &format!("{p}.copy_long"));
        let to = self.tmp("spto");
        emit(
            b,
            format!("{to} = getelementptr inbounds i8, ptr {out}, i64 %{p}.op"),
        );
        emit(b, format!("%{p}.near = icmp ult i64 %{p}.d, 16"));
        emit(
            b,
            format!(
                r#"br i1 %{p}.near, label %{p}.period, label %{p}.direct, !prof !{{!"branch_weights", i32 1, i32 9}}"#
            ),
        );
        block(b, &format!("{p}.period"));
        self.repeat_short_period(b, &p, &to);
        emit(b, format!("br label %{p}.long_done"));
        block(b, &format!("{p}.direct"));
        self.copy_blocks(b, &to, &distance, false, 96);
        emit(b, format!("br label %{p}.long_done"));
        block(b, &format!("{p}.long_done"));
        emit(b, format!("br label %{p}.copy"));
        block(b, &format!("{p}.copy"));
        emit(
            b,
            format!(
                "%{p}.m = phi i64 [ %{p}.mshort, %{p}.copy_short ], [ %{p}.mlong, %{p}.long_done ]"
            ),
        );
        emit(
            b,
            format!("%{p}.ip = phi i64 [ %{p}.i2, %{p}.copy_short ], [ %{p}.i3, %{p}.long_done ]"),
        );
        emit(b, format!("%{p}.next = add i64 %{p}.op, %{p}.m"));
        emit(b, format!("br label %splatch{k}"));
        block(b, &format!("{p}.slow"));
    }
}
