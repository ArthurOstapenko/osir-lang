//! Fast paths for the direct products expanded by the tensor parser. The
//! expansion supplies the layout and shape. All actual lengths are checked
//! before executing a worker; on a miss the original loop still handles
//! partial rows, empty outputs and short inputs (including traps).
use super::*;
use TensorLayout::*;

impl Em<'_> {
    pub(in crate::generic) fn try_tensor_loop(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
    ) -> LResult<bool> {
        let Some(&spec) = self.module.tensor_loops.get(&lp.body) else {
            return Ok(false);
        };
        let TensorLoop { k, n, layout } = spec;

        if self.plan.target != TargetDevice::Cpu
            || !self.gemm_out_private(b, lp)
            || self.plan.gemm_block != Schedule::default().block
            || !self.plan.gemm_shapes.is_empty()
            || self.plan.materialize_full
        {
            return Ok(false);
        }
        // En x86-64 las rutas generales ya tienen un núcleo para una fila, y es más rápido: 1,2×
        // en f32, 1,6× en Q4G-A8 y 2,3× con paneles.
        let x86 = crate::arch::is_x86_64();
        if x86 && (matches!(layout, F32 | Panel16 | Q4gA8) || layout == Q4g && !n.is_multiple_of(16)) {
            return Ok(false);
        }
        let total = self.slice_of(b, &lp.out_slice)?.len.clone();
        let mut lengths = Vec::new();
        let (units, work, strategy, len) = match layout {
            Prepare16 => {
                lengths.push(("w", k * n));
                (n / 16, k * 16, Strategy::PanelPack, k * n)
            }
            Q4g | Q4gA8 => {
                lengths.extend([
                    ("qs", k * n / 2),
                    ("sc", k * n / 32),
                    ("mn", k * n / 32),
                    ("d", k * n / 256),
                    ("dm", k * n / 256),
                ]);
                let step = if layout == Q4g && n.is_multiple_of(16) {
                    16
                } else {
                    1
                };
                (n / step, k * step, Strategy::GroupDot, n)
            }
            _ => {
                let step = if layout == Panel16 { 16 } else { 4 };
                if !n.is_multiple_of(step) || (layout != Panel16 && !k.is_multiple_of(8)) {
                    return Ok(false);
                }
                lengths.extend([("x", k), ("w", k * n)]);
                if layout == I8 {
                    lengths.push(("scale", n));
                }
                (n / step, k * step, Strategy::Gemv, n)
            }
        };
        let mut ok = self.tmp("tensor_ok");
        if matches!(layout, Q4g | Q4gA8) {
            let rem = self.tmp("qrem");
            let rows = self.tmp("qrows");
            emit(b, format!("{rem} = urem i64 {total}, {n}"));
            emit(b, format!("{ok} = icmp eq i64 {rem}, 0"));
            emit(b, format!("{rows} = udiv i64 {total}, {n}"));
            if x86 {
                // Aquí solo gana la tesela de seis filas (1,5×). El resto va por la ruta general.
                let tail = self.tensor_value(b, format!("urem i64 {rows}, 6"));
                let full = self.tensor_value(b, format!("icmp eq i64 {tail}, 0"));
                let large = self.tensor_value(b, format!("icmp uge i64 {rows}, 24"));
                let tile = self.tensor_value(b, format!("and i1 {large}, {full}"));
                ok = self.tensor_value(b, format!("and i1 {ok}, {tile}"));
            }
            for (name, width) in [("x", k), ("xs", k / 32), ("sx", k / 32)] {
                if name == "sx" && layout == Q4g {
                    continue;
                }
                let (_, size) = self.slice_ptr(b, name)?;
                let cap = self.tmp("qcap");
                let fits = self.tmp("qfits");
                let next = self.tmp("qok");
                emit(b, format!("{cap} = udiv i64 {size}, {width}"));
                emit(b, format!("{fits} = icmp ule i64 {rows}, {cap}"));
                emit(b, format!("{next} = and i1 {ok}, {fits}"));
                ok = next;
            }
        } else {
            emit(b, format!("{ok} = icmp eq i64 {total}, {len}"));
        }
        for (name, need) in lengths {
            let (_, size) = self.slice_ptr(b, name)?;
            let fits = self.tmp("fits");
            let next = self.tmp("tensor_ok");
            emit(b, format!("{fits} = icmp uge i64 {size}, {need}"));
            emit(b, format!("{next} = and i1 {ok}, {fits}"));
            ok = next;
        }
        let (fast, slow, end) = (
            self.lbl("tensor_direct"),
            self.lbl("tensor_general"),
            self.lbl("tensor_done"),
        );
        emit(b, format!("br i1 {ok}, label %{fast}, label %{slow}"));
        block(b, &fast);
        let grain = (self.plan.cpu_threads > 1).then(|| (16384 / work).max(1).to_string());
        let done = self
            .outline_full(
                b,
                Kernel::Tensor(lp.clone(), spec),
                &units.to_string(),
                None,
                grain,
                None,
            )?
            .is_some();
        if done {
            self.chosen.push(strategy);
        }
        emit(b, format!("br label %{}", if done { &end } else { &slow }));
        block(b, &slow);
        if self.try_gemm(b, lp)? {
            self.chosen.push(Strategy::Gemm);
        } else {
            let saved = b.vals.clone();
            self.gen_loop_maybe_parallel(b, lp)?;
            b.vals = saved;
        }
        emit(b, format!("br label %{end}"));
        block(b, &end);
        Ok(true)
    }

    fn tensor_value(&mut self, b: &mut Body, value: impl AsRef<str>) -> String {
        let reg = self.tmp("tv");
        emit(b, format!("{reg} = {}", value.as_ref()));
        reg
    }

    fn tensor_ptr(&mut self, b: &mut Body, elem: &str, ptr: &str, offset: &str) -> String {
        self.tensor_value(
            b,
            format!("getelementptr inbounds {elem}, ptr {ptr}, i64 {offset}"),
        )
    }

    pub(in crate::generic) fn tensor_body(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        spec: TensorLoop,
    ) -> LResult<()> {
        let TensorLoop { k, layout, .. } = spec;
        if matches!(layout, Q4g | Q4gA8) {
            return self.q4_pairs(b, lp, spec);
        }
        let (y, _) = self.slice_ptr(b, "y")?;
        let outer = self.loop_begin(b, "%lo", "%hi", "i64", false, &[], &[], lp.body);
        let unit = &outer.iv;
        let (w, _) = self.slice_ptr(b, "w")?;
        if layout == Prepare16 {
            let at = self.tensor_value(b, format!("mul i64 {unit}, {}", k * 16));
            let src = self.tensor_ptr(b, "float", &w, &at);
            let dst = self.tensor_ptr(b, "float", &y, &at);
            let pack = Self::gemm_pack_t8_kernel(&mut self.decls, 16, Stored::F32);
            emit(
                b,
                format!(
                    "call void @{pack}(ptr {src}, i64 {k}, i64 16, i64 {k}, ptr {dst}, i64 16)"
                ),
            );
        } else {
            let (x, _) = self.slice_ptr(b, "x")?;
            self.gemv_block(b, lp, spec, unit, &x, &w, &y)?;
        }
        self.loop_end(b, outer, &[]);
        Ok(())
    }

    // One vector of x feeds four independent reductions. With an already
    // transposed panel we broadcast each scalar instead; there is no horizontal
    // reduction or temporary strip in that case.
    #[allow(clippy::too_many_arguments)]
    fn gemv_block(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        spec: TensorLoop,
        unit: &str,
        x: &str,
        w: &str,
        y: &str,
    ) -> LResult<()> {
        let TensorLoop { k, layout, .. } = spec;
        const V: &str = "<8 x float>";
        let panel = layout == Panel16;
        let count = if panel { 2 } else { 4 };
        let step = if panel { 16 } else { 4 };
        let o = self.tensor_value(b, format!("mul i64 {unit}, {step}"));
        let base = self.tensor_value(b, format!("mul i64 {o}, {k}"));
        let (elem, align) = match layout {
            F16 => ("half", 2),
            Bf16 => ("i16", 2),
            I8 => ("i8", 1),
            _ => ("float", 4),
        };
        let limit = if panel { k } else { k / 8 };
        let init = vec![("zeroinitializer".into(), V); count];
        let f = self.loop_begin(
            b,
            "0",
            &limit.to_string(),
            "i64",
            false,
            &init,
            &[],
            lp.body,
        );
        let j = &f.iv;
        let ix = if panel {
            j.clone()
        } else {
            self.tensor_value(b, format!("mul i64 {j}, 8"))
        };
        let xp = self.tensor_ptr(b, "float", x, &ix);
        let xv = if panel {
            let scalar = self.tensor_value(b, format!("load float, ptr {xp}, align 4"));
            let e = self.tensor_value(
                b,
                format!("insertelement {V} poison, float {scalar}, i64 0"),
            );
            self.tensor_value(
                b,
                format!("shufflevector {V} {e}, {V} poison, <8 x i32> zeroinitializer"),
            )
        } else {
            self.tensor_value(b, format!("load {V}, ptr {xp}, align 4"))
        };
        let offset = if panel {
            self.tensor_value(b, format!("mul i64 {j}, 16"))
        } else {
            ix
        };
        let pos = self.tensor_value(b, format!("add i64 {base}, {offset}"));
        let mut next = Vec::new();
        for (i, (acc, ..)) in f.accs.iter().enumerate() {
            let stride = if panel { 8 } else { k };
            let idx = self.tensor_value(b, format!("add i64 {pos}, {}", i as u64 * stride));
            let wp = self.tensor_ptr(b, elem, w, &idx);
            let z = self.tensor_value(b, format!("load <8 x {elem}>, ptr {wp}, align {align}"));
            let wf = match layout {
                F16 => self.tensor_value(b, format!("fpext <8 x half> {z} to {V}")),
                Bf16 => {
                    let u = self.tensor_value(b, format!("zext <8 x i16> {z} to <8 x i32>"));
                    let bits = self.tensor_value(
                        b,
                        format!("shl <8 x i32> {u}, <{}>", ["i32 16"; 8].join(", ")),
                    );
                    self.tensor_value(b, format!("bitcast <8 x i32> {bits} to {V}"))
                }
                I8 => self.tensor_value(b, format!("sitofp <8 x i8> {z} to {V}")),
                _ => z,
            };
            let prod = self.tensor_value(b, format!("fmul reassoc contract {V} {xv}, {wf}"));
            next.push(self.tensor_value(b, format!("fadd reassoc contract {V} {acc}, {prod}")));
        }
        let sums = self.loop_end(b, f, &next);
        for (i, sum) in sums.iter().enumerate() {
            let offset = if panel { i * 8 } else { i };
            let idx = self.tensor_value(b, format!("add i64 {o}, {offset}"));
            let yp = self.tensor_ptr(b, "float", y, &idx);
            if panel {
                emit(b, format!("store {V} {sum}, ptr {yp}, align 4"));
            } else {
                let mut value = self.tensor_fsum(b, sum);
                if layout == I8 {
                    let (scale, _) = self.slice_ptr(b, "scale")?;
                    let p = self.tensor_ptr(b, "float", &scale, &idx);
                    let s = self.tensor_value(b, format!("load float, ptr {p}, align 4"));
                    value = self.tensor_value(b, format!("fmul float {value}, {s}"));
                }
                emit(b, format!("store float {value}, ptr {yp}, align 4"));
            }
        }
        Ok(())
    }

    fn tensor_fsum(&mut self, b: &mut Body, sum: &str) -> String {
        self.decl("declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)".into());
        self.tensor_value(
            b,
            format!(
                "call reassoc float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> {sum})"
            ),
        )
    }
}

impl Em<'_> {
    fn q4_load(&mut self, b: &mut Body, name: &str, elem: &str, index: &str) -> LResult<String> {
        let (ptr, _) = self.slice_ptr(b, name)?;
        let p = self.tensor_ptr(b, elem, &ptr, index);
        let align = if elem == "float" { 4 } else { 1 };
        Ok(self.tensor_value(b, format!("load {elem}, ptr {p}, align {align}")))
    }

    fn q4_pairs(&mut self, b: &mut Body, lp: &LoopParts, spec: TensorLoop) -> LResult<()> {
        let TensorLoop { k, n, layout } = spec;
        let (y, total) = self.slice_ptr(b, "y")?;
        let (x, _) = self.slice_ptr(b, "x")?;
        let (qs, _) = self.slice_ptr(b, "qs")?;
        let rows = self.tensor_value(b, format!("udiv i64 {total}, {n}"));
        let mut lo = "%lo".into();
        let mut hi = "%hi".into();
        let done = self.lbl("q4_done");
        if layout == Q4g && n.is_multiple_of(16) {
            let large = self.tensor_value(b, format!("icmp uge i64 {rows}, 24"));
            let tail = self.tensor_value(b, format!("urem i64 {rows}, 6"));
            let full = self.tensor_value(b, format!("icmp eq i64 {tail}, 0"));
            let use_tile = self.tensor_value(b, format!("and i1 {large}, {full}"));
            let (tile, single) = (self.lbl("q4_tile"), self.lbl("q4_rows"));
            emit(
                b,
                format!("br i1 {use_tile}, label %{tile}, label %{single}"),
            );
            block(b, &tile);
            let pack = Self::gemm_pack_t8_kernel(&mut self.decls, 16, Stored::F32);
            let mk = Self::gemm_microkernel(&mut self.decls, true, false, false);
            self.decl(
                include_str!("q4_tile.ll.in")
                    .replace("$MASK", &["i8 15"; 32].join(", "))
                    .replace("$SHIFT", &["i8 4"; 32].join(", "))
                    .replace("$MK", &mk)
                    .replace("$PACK", &pack),
            );
            let (xs, _) = self.slice_ptr(b, "xs")?;
            let (sc, _) = self.slice_ptr(b, "sc")?;
            let (mn, _) = self.slice_ptr(b, "mn")?;
            let (d, _) = self.slice_ptr(b, "d")?;
            let (dm, _) = self.slice_ptr(b, "dm")?;
            emit(
                b,
                format!(
                    "call void @osir.q4.tile(ptr {x}, ptr {xs}, ptr {qs}, ptr {sc}, ptr {mn}, ptr {d}, ptr {dm}, ptr {y}, i64 {k}, i64 {n}, i64 {rows}, i64 %lo, i64 %hi)"
                ),
            );
            emit(b, format!("br label %{done}"));
            block(b, &single);
            lo = self.tensor_value(b, "mul i64 %lo, 16");
            hi = self.tensor_value(b, "mul i64 %hi, 16");
        }
        let row = self.loop_begin(b, "0", &rows, "i64", false, &[], &[], lp.body);
        let out = self.loop_begin(b, &lo, &hi, "i64", false, &[], &[], lp.body);
        let col = &out.iv;
        let g = self.loop_begin(
            b,
            "0",
            &(k / 64).to_string(),
            "i64",
            false,
            &[("0.0".into(), "float")],
            &[],
            lp.body,
        );
        let mut sum = g.accs[0].0.clone();
        let stride = |em: &mut Self, b: &mut Body, base: &str, step: u64, delta: &str| {
            let at = em.tensor_value(b, format!("mul i64 {base}, {step}"));
            em.tensor_value(b, format!("add i64 {at}, {delta}"))
        };
        let pair = stride(self, b, col, k / 64, &g.iv);
        let xpair = stride(self, b, &row.iv, k / 64, &g.iv);
        let superblock = self.tensor_value(b, format!("lshr i64 {pair}, 2"));
        let d = self.q4_load(b, "d", "float", &superblock)?;
        let dm = self.q4_load(b, "dm", "float", &superblock)?;
        let qi = self.tensor_value(b, format!("mul i64 {pair}, 32"));
        let qp = self.tensor_ptr(b, "i8", &qs, &qi);
        let packed = self.tensor_value(b, format!("load <32 x i8>, ptr {qp}, align 1"));
        for high in [false, true] {
            let code = self.tensor_nibble(b, &packed, high);
            let delta = if high { "1" } else { "0" };
            let gi = stride(self, b, &pair, 2, delta);
            let xg = stride(self, b, &xpair, 2, delta);
            let xi = self.tensor_value(b, format!("mul i64 {xg}, 32"));
            let dot = if layout == Q4gA8 {
                let xp = self.tensor_ptr(b, "i8", &x, &xi);
                let xv = self.tensor_value(b, format!("load <32 x i8>, ptr {xp}, align 1"));
                let integer = self.q4_byte_dot(b, &code, &xv);
                let f = self.tensor_value(b, format!("sitofp i32 {integer} to float"));
                let sx = self.q4_load(b, "sx", "float", &xg)?;
                self.tensor_value(b, format!("fmul float {f}, {sx}"))
            } else {
                let xp = self.tensor_ptr(b, "float", &x, &xi);
                self.tensor_qdot(b, &xp, &code, "0.0")
            };
            let sc = self.q4_load(b, "sc", "i8", &gi)?;
            let mn = self.q4_load(b, "mn", "i8", &gi)?;
            let xs = self.q4_load(b, "xs", "float", &xg)?;
            let sf = self.tensor_value(b, format!("uitofp i8 {sc} to float"));
            let mf = self.tensor_value(b, format!("uitofp i8 {mn} to float"));
            let scale = self.tensor_value(b, format!("fmul float {sf}, {d}"));
            let min = self.tensor_value(b, format!("fmul float {mf}, {dm}"));
            let pos = self.tensor_value(b, format!("fmul contract float {scale}, {dot}"));
            let neg = self.tensor_value(b, format!("fmul contract float {min}, {xs}"));
            let term = self.tensor_value(b, format!("fsub contract float {pos}, {neg}"));
            sum = self.tensor_value(b, format!("fadd reassoc contract float {sum}, {term}"));
        }
        let sum = self.loop_end(b, g, &[sum]);
        let at = stride(self, b, &row.iv, n, col);
        let dst = self.tensor_ptr(b, "float", &y, &at);
        emit(b, format!("store float {}, ptr {dst}, align 4", sum[0]));
        self.loop_end(b, out, &[]);
        self.loop_end(b, row, &[]);
        emit(b, format!("br label %{done}"));
        block(b, &done);
        Ok(())
    }

    // q is in 0..15: a signed dot is exact too, and two adjacent products
    // have magnitude <=3840 so the saturating AVX2 instruction cannot clip.
    fn q4_byte_dot(&mut self, b: &mut Body, q: &str, x: &str) -> String {
        #[cfg(target_arch = "aarch64")]
        if crate::arch::is_aarch64() && std::arch::is_aarch64_feature_detected!("dotprod") {
            let (op, feature) = if std::arch::is_aarch64_feature_detected!("i8mm") {
                ("usdot", "+i8mm")
            } else {
                ("sdot", "+dotprod")
            };
            let name = format!("llvm.aarch64.neon.{op}.v4i32.v16i8");
            self.decl(format!(
                "declare <4 x i32> @{name}(<4 x i32>, <16 x i8>, <16 x i8>)"
            ));
            self.decl("declare i32 @llvm.vector.reduce.add.v4i32(<4 x i32>)".into());
            let mask = |lo| {
                (lo..lo + 16)
                    .map(|i| format!("i32 {i}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            self.decl(format!(r#"define internal i32 @osir.q4.dot(<32 x i8> %q, <32 x i8> %x) nounwind "target-features"="{feature}" {{
  %q0 = shufflevector <32 x i8> %q, <32 x i8> poison, <16 x i32> <{low}>
  %q1 = shufflevector <32 x i8> %q, <32 x i8> poison, <16 x i32> <{high}>
  %x0 = shufflevector <32 x i8> %x, <32 x i8> poison, <16 x i32> <{low}>
  %x1 = shufflevector <32 x i8> %x, <32 x i8> poison, <16 x i32> <{high}>
  %a = call <4 x i32> @{name}(<4 x i32> zeroinitializer, <16 x i8> %q0, <16 x i8> %x0)
  %b = call <4 x i32> @{name}(<4 x i32> %a, <16 x i8> %q1, <16 x i8> %x1)
  %s = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %b)
  ret i32 %s
}}"#, low=mask(0),high=mask(16)));
            return self.tensor_value(
                b,
                format!("call i32 @osir.q4.dot(<32 x i8> {q}, <32 x i8> {x})"),
            );
        }
        #[cfg(target_arch = "x86_64")]
        if crate::arch::is_x86_64() && std::arch::is_x86_feature_detected!("avx2") {
            self.decl("declare <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8>, <32 x i8>)".into());
            self.decl("declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)".into());
            self.decl("declare i32 @llvm.vector.reduce.add.v8i32(<8 x i32>)".into());
            // A generic x86-64 caller passes 256-bit vectors in pairs of XMM
            // registers. An AVX2 callee expects YMM registers instead. Keep
            // this boundary at 128 bits, even when compiling without -march.
            let mask = |offset| {
                (offset..offset + 16)
                    .map(|i| format!("i32 {i}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let full = format!("{}, {}", mask(0), mask(16));
            self.decl(format!(r#"define internal i32 @osir.q4.dot(<16 x i8> %ql, <16 x i8> %qh, <16 x i8> %xl, <16 x i8> %xh) nounwind "target-features"="+avx2" {{
  %q = shufflevector <16 x i8> %ql, <16 x i8> %qh, <32 x i32> <{full}>
  %x = shufflevector <16 x i8> %xl, <16 x i8> %xh, <32 x i32> <{full}>
  %a = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %q, <32 x i8> %x)
  %b = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %a, <16 x i16> <{}>)
  %s = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %b)
  ret i32 %s
}}"#,["i16 1";16].join(", ")));
            let mut args = Vec::with_capacity(4);
            for value in [q, x] {
                for off in [0, 16] {
                    let part = self.tensor_value(
                        b,
                        format!(
                            "shufflevector <32 x i8> {value}, <32 x i8> poison, <16 x i32> <{}>",
                            mask(off)
                        ),
                    );
                    args.push(format!("<16 x i8> {part}"));
                }
            }
            return self.tensor_value(b, format!("call i32 @osir.q4.dot({})", args.join(", ")));
        }
        let a = self.tensor_value(b, format!("zext <32 x i8> {q} to <32 x i32>"));
        let v = self.tensor_value(b, format!("sext <32 x i8> {x} to <32 x i32>"));
        let p = self.tensor_value(b, format!("mul <32 x i32> {a}, {v}"));
        self.decl("declare i32 @llvm.vector.reduce.add.v32i32(<32 x i32>)".into());
        self.tensor_value(
            b,
            format!("call i32 @llvm.vector.reduce.add.v32i32(<32 x i32> {p})"),
        )
    }
}

impl Em<'_> {
    /// Recognize a single 32-code reduction in handwritten Core. Both index
    /// definitions must be proved base + iv by the normal hoist analysis.
    /// No intervening writes: two adjacent folds over the low and high
    /// nibbles can therefore share the same 32-byte load in LLVM.
    pub(in crate::generic) fn try_nibble_fold(
        &mut self,
        b: &mut Body,
        body: RegionId,
        hoists: &[(Rc<SliceV>, Hoist)],
        init: &str,
    ) -> Option<String> {
        let reg = self.module.region(body);
        let [a, c, byte, decode, convert, product] = reg.nodes[..] else {
            return None;
        };
        let [
            (
                qs,
                Hoist::Off {
                    base: qb, var: qi, ..
                },
            ),
            (
                x,
                Hoist::Off {
                    base: xb, var: xi, ..
                },
            ),
        ] = hoists
        else {
            return None;
        };
        if qs.atomic.is_some()
            || x.atomic.is_some()
            || !matches!(
                qs.elem,
                TypeExpr::Int {
                    signed: false,
                    width: IntWidth::W8,
                    ..
                }
            )
            || !matches!(
                x.elem,
                TypeExpr::Float {
                    width: FloatWidth::F32,
                    ..
                }
            )
        {
            return None;
        }
        let (Mem::Scalar(qptr), Mem::Scalar(xptr)) = (&qs.mem, &x.mem) else {
            return None;
        };
        let node = |id| self.module.node(id);
        let var = |id| Some(Expr::Var(node(id).bindings.first()?.clone()));
        let indexed = |expr: &Expr, sv: &Rc<SliceV>, idx: &str| {
            let Expr::Index(s, i) = expr else {
                return false;
            };
            let (Expr::Var(v), Expr::Var(j)) = (s.as_ref(), i.as_ref()) else {
                return false;
            };
            j == idx && matches!(b.vals.get(v), Some(V::Slice(known)) if Rc::ptr_eq(known, sv))
        };
        if !matches!((node(a).bindings.as_slice(),node(c).bindings.as_slice()),([i],[j]) if i==qi && j==xi && i!=j)
        {
            return None;
        }
        let NodeKind::Cast {
            target_ty:
                TypeExpr::Int {
                    signed: false,
                    width: IntWidth::W32,
                    ..
                },
            value,
        } = &node(byte).kind
        else {
            return None;
        };
        if !indexed(value, qs, qi) {
            return None;
        }
        let NodeKind::PrimOp { name, args, .. } = &node(decode).kind else {
            return None;
        };
        let [v, mask] = args.as_slice() else {
            return None;
        };
        if v != &var(byte)? {
            return None;
        }
        let high = match (name.as_str(), lit_u64(mask)) {
            ("u32.and", Some(15)) => false,
            ("u32.shr", Some(4)) => true,
            _ => return None,
        };
        let NodeKind::Cast {
            target_ty:
                TypeExpr::Float {
                    width: FloatWidth::F32,
                    ..
                },
            value,
        } = &node(convert).kind
        else {
            return None;
        };
        if value != &var(decode)? {
            return None;
        }
        let NodeKind::PrimOp {
            name,
            args,
            sem: Some(OpSem::Float(FloatSem::Reassoc { .. })),
        } = &node(product).kind
        else {
            return None;
        };
        let [lhs, rhs] = args.as_slice() else {
            return None;
        };
        if name != "f32.mul" || lhs != &var(convert)? || !indexed(rhs, x, xi) {
            return None;
        }
        let Terminator::Yield(items) = &reg.term else {
            return None;
        };
        if !matches!(items.as_slice(),[(None,v)] if v==&var(product)?) {
            return None;
        }
        self.hoist_checks(b, "0", "32", hoists, body);
        b.pending.retain(|(_, _, r)| *r != body);
        let qp = self.tensor_ptr(b, "i8", qptr, qb);
        let packed = self.tensor_value(b, format!("load <32 x i8>, ptr {qp}, align 1"));
        let code = self.tensor_nibble(b, &packed, high);
        let xp = self.tensor_ptr(b, "float", xptr, xb);
        Some(self.tensor_qdot(b, &xp, &code, init))
    }
}

impl Em<'_> {
    fn tensor_nibble(&mut self, b: &mut Body, packed: &str, high: bool) -> String {
        self.tensor_value(
            b,
            if high {
                format!("lshr <32 x i8> {packed}, <{}>", ["i8 4"; 32].join(", "))
            } else {
                format!("and <32 x i8> {packed}, <{}>", ["i8 15"; 32].join(", "))
            },
        )
    }
    // All sixteen integers are exactly representable in the top two bytes
    // of an f32. On NEON, two table lookups and a widening shift avoid the
    // byte -> short -> int -> float conversions for each four lanes.
    fn tensor_qfloat(&mut self, b: &mut Body, code: &str) -> String {
        if !crate::arch::is_aarch64_le() || byte_shuffle().is_none()
        {
            return self.tensor_value(b, format!("uitofp <32 x i8> {code} to <32 x float>"));
        }
        self.decl_byte_shuffle();
        let lut = |j: usize| {
            (0..16)
                .map(|v| format!("i8 {}", (v as f32).to_le_bytes()[j]))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let zip = (0..16)
            .flat_map(|i| [i, i + 16])
            .map(|v| format!("i32 {v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut halves = Vec::new();
        for offset in [0, 16] {
            let mask = (offset..offset + 16)
                .map(|v| format!("i32 {v}"))
                .collect::<Vec<_>>()
                .join(", ");
            let idx = self.tensor_value(
                b,
                format!("shufflevector <32 x i8> {code}, <32 x i8> poison, <16 x i32> <{mask}>"),
            );
            let [lo, hi] = [2, 3].map(|j| {
                self.tensor_value(
                    b,
                    format!(
                        "call <16 x i8> @{}(<16 x i8> <{}>, <16 x i8> {idx})",
                        shuffle_fn(),
                        lut(j)
                    ),
                )
            });
            let bytes = self.tensor_value(
                b,
                format!("shufflevector <16 x i8> {lo}, <16 x i8> {hi}, <32 x i32> <{zip}>"),
            );
            halves.push(self.tensor_value(b, format!("bitcast <32 x i8> {bytes} to <16 x i16>")));
        }
        let concat = (0..32)
            .map(|v| format!("i32 {v}"))
            .collect::<Vec<_>>()
            .join(", ");
        let words = self.tensor_value(
            b,
            format!(
                "shufflevector <16 x i16> {}, <16 x i16> {}, <32 x i32> <{concat}>",
                halves[0], halves[1]
            ),
        );
        let wide = self.tensor_value(b, format!("zext <32 x i16> {words} to <32 x i32>"));
        let bits = self.tensor_value(
            b,
            format!("shl <32 x i32> {wide}, <{}>", ["i32 16"; 32].join(", ")),
        );
        self.tensor_value(b, format!("bitcast <32 x i32> {bits} to <32 x float>"))
    }

    fn tensor_qdot(&mut self, b: &mut Body, xp: &str, code: &str, init: &str) -> String {
        let xv = self.tensor_value(b, format!("load <32 x float>, ptr {xp}, align 4"));
        let q = self.tensor_qfloat(b, code);
        let prod = self.tensor_value(b, format!("fmul reassoc contract <32 x float> {xv}, {q}"));
        self.decl("declare float @llvm.vector.reduce.fadd.v32f32(float, <32 x float>)".into());
        self.tensor_value(b,format!("call reassoc float @llvm.vector.reduce.fadd.v32f32(float {init}, <32 x float> {prod})"))
    }
}
