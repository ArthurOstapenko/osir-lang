//! Cada hilo avanza por un segmento. Solo el último publica los acumuladores.
use super::*;

impl FnLowerer<'_> {
    pub(super) fn span_loop(
        &mut self,
        nid: NodeId,
        types: &HashMap<String, TypeExpr>,
    ) -> MResult<()> {
        let NodeKind::ThetaSeq {
            in_slice,
            out_slice,
            spans: Some(src),
            segment,
            inits,
            idx_var,
            acc_vars,
            elem_var,
            body,
            ..
        } = &self.m.node(nid).kind
        else {
            unreachable!()
        };
        if cuda() {
            return Err(self.err("theta_seq with spans requires Metal or CPU"));
        }
        let name = self.next_name("spans");
        let (input, inty) = self.slice_of(in_slice, types, "input")?;
        let (output, outty) = self.slice_of(out_slice, types, "output")?;
        let (source, _) = self.slice_of(src, types, "spans")?;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.limites = self.out.limites.as_ref();
        k.window = Some(output.clone());
        let u = TypeExpr::u64_wrap();
        let ty = k.ty(&outty)?;
        let mut buffers = vec![
            MetalBuffer::Slice {
                name: output.clone(),
                write: true,
            },
            MetalBuffer::Len(input.clone()),
            MetalBuffer::Len(output.clone()),
        ];
        let mut params = String::new();
        let width = if let Some((w, j)) = segment {
            let width = k.expr(w, Some(&u))?.0;
            k.locals.insert(j.clone(), ("seg".into(), u.clone()));
            width
        } else {
            "n".into()
        };
        k.traps = true;
        k.push(format!("const ulong width = {width};"));
        k.push("if (n && !width) { atomic_fetch_or_explicit(trap, 4u, memory_order_relaxed); return; }");
        k.push("if (n > capacity) { atomic_fetch_or_explicit(trap, 1u, memory_order_relaxed); return; }");
        k.push("if (n ? seg > (n - 1ul) / width : seg != 0ul) return;");
        k.push("const ulong lo = seg * width, hi = lo + min(n - lo, width);");
        let mut hints = vec![Some(u.clone()); 4];
        for (i, (init, var)) in inits.iter().zip(acc_vars).enumerate() {
            let (v, t) = k.expr(init, None)?;
            let mt = k.ty(&t)?;
            let _ = writeln!(
                params,
                "\tdevice {mt}* result{i} [[buffer({})]],",
                buffers.len()
            );
            buffers.push(MetalBuffer::SpanResult(i));
            k.push(format!("{mt} acc{i} = {v};"));
            hints.push(Some(t.clone()));
            k.locals.insert(var.clone(), (format!("acc{i}"), t));
        }
        k.locals.insert(idx_var.clone(), ("pos".into(), u));
        k.locals
            .insert(elem_var.clone(), ("elem".into(), inty.clone()));
        k.push("for (ulong pos = lo; pos < hi;) {");
        k.depth += 1;
        let start = k.lines.len();
        let ys = k.body(*body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err("invalid spans yield"));
        }
        for (v, (e, _)) in ["at", "lit", "dist", "back"].iter().zip(&ys) {
            k.push(format!("const ulong {v} = {e};"));
        }
        let (buf, _) = k.read_slice(&source)?;
        let load = k.load_expr(&source, &buf, "at + j")?;
        k.push(format!(
            "if ((!lit && !back) || lit > hi - pos || back > hi - pos - lit ||
                at > {buf}_len || lit > {buf}_len - at ||
                (back && (!dist || dist > (pos - lo) + lit))) {{
                atomic_fetch_or_explicit(trap, 1u, memory_order_relaxed); return;
            }}"
        ));
        k.push(format!(
            "for (ulong j = 0; j < lit; ++j) dst[pos + j] = {load};"
        ));
        for (i, (e, t)) in ys[4..].iter().enumerate() {
            k.push(format!("const {} next{i} = {e};", k.ty(t)?));
        }
        // La copia hacia delante repite los dist elementos previos. Leer solo ese
        // período evita la dependencia entre iteraciones y una lectura incorrecta
        // en Metal (M4) con índices ulong y distancia dinámica, incluso si dist=1.
        k.push("pos += lit;");
        k.push("for (ulong j = 0, q = 0; j < back; ++j) {");
        k.push("    dst[pos + j] = dst[(pos - dist) + q];");
        k.push("    q = (q + 1 == dist) ? 0 : q + 1;");
        k.push("}");
        k.push("pos += back;");
        for i in 0..inits.len() {
            k.push(format!("acc{i} = next{i};"));
        }
        if reads(&k.lines, "elem") > 0 {
            let (s, _) = k.read_slice(&input)?;
            let load = k.load_expr(&input, &s, "pos")?;
            k.lines.insert(
                start,
                format!("{}const {} elem = {load};", k.ind(), k.ty(&inty)?),
            );
        }
        k.depth -= 1;
        k.push("}");
        for i in 0..inits.len() {
            k.push(format!("if (hi == n) result{i}[0] = acc{i};"));
        }
        k.finish();
        let (extra, xb) = k.extra_params(buffers.len())?;
        buffers.extend(xb);
        let (pre, post) = k.subn_wrap("\t");
        let _ = writeln!(
            self.out.body,
            "
// theta_seq spans. One thread per segment, at least one thread for init.
// Buffers: {}
kernel void {name}(device {ty}* dst [[buffer(0)]], constant ulong& n [[buffer(1)]],
    constant ulong& capacity [[buffer(2)]],
{params}{extra}    uint gid [[thread_position_in_grid]]) {{
    const ulong seg = gid;
{pre}{}
{post}}}",
            describe(&buffers),
            k.lines.join("\n")
        );
        self.out.f32_ops |= k.subn;
        self.out.kernels.push(MetalKernel {
            name,
            function: self.func.name.clone(),
            node: nid,
            kind: MetalKernelKind::Spans,
            threads: MetalThreads::Segments {
                input,
                width: segment.as_ref().map(|(w, _)| w.clone()),
            },
            buffers,
            lanes: 1,
            tile: 0,
        });
        Ok(())
    }
}
