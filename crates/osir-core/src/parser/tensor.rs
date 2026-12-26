//! Declaraciones de contracción. La expansión entra en la misma arena que las
//! funciones escritas a mano, antes de verificar, optimizar o imprimir el módulo.
use super::*;
#[path = "graph.rs"]
mod graph;
pub use graph::{GraphFamily, graph_family};
#[path = "algorithms.rs"]
mod algorithms;
pub(super) use graph::{DispatchGraph, Law, Operations, Stage, VerifiedRule};

const FP: &str = "f32<ieee754>";
const U32: &str = "u32<wrap>";

#[derive(Clone, Copy, PartialEq)]
enum Weight {
    Dense,
    Half,
    Bfloat,
    Frozen(u64),
    Q8,
    I8I8,
    Q4,
    Q4A8,
    Csr,
    CsrFixed(u64),
    Ell(u64),
}

// Solo se propaga demanda por capas independientes por fila. Una función
// arbitraria puede mezclar filas, tener efectos o consumir otros tokens.
#[derive(Clone, Copy)]
pub(super) struct Layer {
    k: u64,
    n: u64,
    bias: bool,
    relu: bool,
    weight: Weight,
}
pub(super) type Layers = std::collections::HashMap<String, Layer>;

impl Parser {
    fn dimension(&mut self) -> Result<u64, ParseError> {
        let v = self.expect_uint()?;
        if !(1..=u32::MAX as u64).contains(&v) {
            return Err(self.err("tensor dimension must be a positive u32"));
        }
        Ok(v)
    }

    fn csr_samples(&mut self, name: &str, k: u64, n: u64, epilogue: bool) -> Result<(), ParseError> {
        let policy = &self.module.schedules[name];
        let work = policy.workload.as_ref().filter(|w| !w.sparse_rows.is_empty())
            .ok_or_else(|| self.err("CSR calibration requires workload with sparse_rows"))?;
        if epilogue || work.selection.is_some() {
            return Err(self.err("CSR calibration requires full rows without an epilogue"));
        }
        if work.column_stride.is_some_and(|s| u64::from(s) >= k)
            || work.sparse_rows.len() as u64 > n
            || work.sparse_rows.iter().any(|&v| u64::from(v) > k)
        {
            return Err(self.err("invalid CSR sample dimensions or column_stride"));
        }
        for id in &policy.algorithms {
            let alt = &self.recipes.schedules[id];
            if (alt.prefetch.is_none() && alt.sparse_width.is_none())
                || alt.sparse_width.is_some_and(|v| u64::from(v) > k)
                || alt.prefetch.as_ref().is_some_and(|(s, _)| !matches!(s.as_str(), "x" | "w" | "ptr" | "idx"))
                || *alt != (Schedule { sparse_width: alt.sparse_width, prefetch: alt.prefetch.clone(), ..Schedule::default() })
            {
                return Err(self.err("expected CSR specialization and/or prefetch on x, w, ptr or idx"));
            }
        }
        // Count a cyclic pattern arithmetically, even for an enormous rejected N.
        let lengths = &work.sparse_rows;
        let period = lengths.len() as u64;
        let entries = lengths.iter().enumerate().map(|(i, &v)| {
            u128::from(v) * u128::from(n / period + u64::from((i as u64) < n % period))
        }).sum::<u128>();
        let calls = policy.sample_rows.iter().map(|&r| u128::from(r)).sum::<u128>();
        let inputs = calls * u128::from(k);
        let outputs = calls * u128::from(n);
        let cost = inputs + outputs + entries * calls;
        if inputs > 8_388_608 || outputs > 8_388_608 || 2 * entries + u128::from(n) + 1 > 8_388_608
            || cost > 67_108_864
        {
            return Err(self.err("CSR calibration exceeds the sample budget"));
        }
        let first = self.module.functions.len();
        let policy = self.module.schedules.get_mut(name).unwrap();
        policy.sample_width = k as u32;
        policy.sample_functions = first..first + 1;
        policy.sample = GraphSample {
            target: SampleTarget::Csr(entries as u32),
            params: vec![entries as u64],
            output_width: n as u32,
            work: cost as u32,
            ..GraphSample::default()
        };
        Ok(())
    }

    fn pipeline_samples(&mut self, name: &str, first: usize, k: u64, n: u64, params: Vec<u64>, target: SampleTarget) -> Result<(), ParseError> {
        let Some(policy) = self.module.schedules.get(name).filter(|s| !s.algorithms.is_empty()) else { return Ok(()) };
        let chain = matches!(target, SampleTarget::Chain(_));
        if policy.workload.as_ref().is_some_and(|w| w.column_stride.is_some() || (!chain && w.selection.is_some())) {
            return Err(self.err("incompatible workload for these pipeline inputs"));
        }
        for id in &policy.algorithms {
            let alt = &self.recipes.schedules[id];
            let allowed = Schedule {
                threads: alt.threads, affinity: alt.affinity,
                gpu_share: alt.gpu_share, device_bytes: alt.device_bytes,
                ..Schedule::default()
            };
            if *alt != allowed {
                return Err(self.err("unsupported policy for typed or pipeline calibration"));
            }
        }
        let rows: u128 = policy.sample_rows.iter().map(|&r| u128::from(r)).sum();
        let width = u128::from(k);
        let out = u128::from(n);
        let input = width * rows;
        let output = out * rows;
        let weights: u128 = params.iter().map(|&len| u128::from(len)).sum();
        let work = rows * weights + input + output;
        if params.len() > 64 || weights > 8388608 || input > 8388608 || output > 8388608 || work > 67108864 {
            return Err(self.err("pipeline calibration exceeds the sample budget"));
        }
        let end = self.module.functions.len().max(first+1);
        let policy = self.module.schedules.get_mut(name).unwrap();
        policy.sample_width = k as u32;
        policy.sample_functions = first..end;
        policy.sample = GraphSample {
            target, params, selected: chain, output_width: n as u32,
            work: work as u32, ..GraphSample::default()
        };
        Ok(())
    }

    pub(super) fn parse_tensor(&mut self, layers: &mut Layers) -> Result<(), ParseError> {
        let pipeline = self.is_kw("pipeline");
        let span = self.bump().span;
        let (name, _) = self.expect_ident()?;
        if self.is_kw("using") {
            if pipeline && let TokKind::Ident(id) = self.peek_kind(1)
                && let Some(&policy) = self.recipes.streams.get(id)
            {
                return self.stream_pipeline(&name, span, policy);
            }
            self.bind_schedule(&name)?;
        }
        self.expect(TokKind::Eq)?;
        if self.module.schedules.get(&name).is_some_and(|p| p.strategy.is_some() || !p.substitutions.is_empty() || !p.graph_rules.is_empty() || p.reuse || p.reuse_scalars || p.reuse_buffers || !p.shared_ops.is_empty()) && !self.is_kw("graph") {
            return Err(self.err("graph rewrites require a graph"));
        }
        if self.is_kw("scan") {
            return self.scan_decl(&name, span);
        }
        if self.is_kw("dispatch") {
            return self.dispatch_decl(&name, span);
        }
        if pipeline && !self.is_kw("graph") && !self.is_kw("chain") && !self.is_kw("relative_attention") {
            return Err(self.err("expected a graph, chain or relative_attention pipeline"));
        }
        if self.is_kw("relative_attention") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let h = self.dimension()?;
            self.expect(TokKind::Comma)?;
            let d = self.dimension()?;
            self.expect(TokKind::Comma)?;
            let b = self.dimension()?;
            self.expect(TokKind::RParen)?;
            if h > 1024 || d > 1024 || !(16..=65536).contains(&b) || !b.is_power_of_two() {
                return Err(self.err("expected H,D <= 1024 and 16..65536 power-of-two buckets"));
            }
            let mut code = include_str!("relative_attention.inc").replace("@name", &name);
            for (key,n) in [("@panel", d*16), ("@mask", b-1), ("@hd", b*d), ("@hb", h*b),
                            ("@w", h*d), ("@h", h), ("@d", d), ("@b", b)] {
                code = code.replace(key, &n.to_string());
            }
            let start = self.module.functions.len();
            self.expand_functions(&code, span)?;
            if let Some(policy) = self.module.schedules.get_mut(&name)
                && !policy.algorithms.is_empty()
            {
                if policy.algorithms.iter().any(|id| {
                    let s = &self.recipes.schedules[id];
                    !s.tiled_attention || *s != Schedule {
                        tiled_attention: true, block: s.block, softmax_interleave: s.softmax_interleave,
                        threads: s.threads, ..Schedule::default()
                    }
                }) || policy.workload.as_ref().is_some_and(|w| {
                    *w != Workload { rows: w.rows.clone(), ..Workload::default() }
                }) {
                    return Err(self.err("relative_attention requires tiled alternatives and plain row sizes"));
                }
                let width = h*d;
                let rows = policy.sample_rows.iter().map(|&r| u64::from(r)).sum::<u64>();
                let mut work = 0u128;
                for &r in &policy.sample_rows {
                    let r = u128::from(r);
                    work += 2 * r * u128::from(width) * (r + u128::from(b));
                    let temporary = 2*u128::from(h*b)*r + u128::from(h)*r*r + u128::from(width)*r;
                    if temporary > 8388608 {
                        return Err(self.err("relative attention temporary budget exceeded"));
                    }
                }
                if work > 67108864 || 2*width*(b+rows) > 8388608 {
                    return Err(self.err("relative attention calibration budget exceeded"));
                }
                policy.sample_width = width as u32;
                policy.sample_functions = start..self.module.functions.len();
                policy.sample = GraphSample {
                    target: SampleTarget::RelativeAttention([h,d,b]),
                    output_width: width as u32,
                    work: work as u32,
                    ..GraphSample::default()
                };
            }
            self.module.relative_attention.insert(name, [h,d,b]);
            return Ok(());
        }
        if self.is_kw("reduce_rows") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let id = self.expect_ident()?.0;
            self.expect(TokKind::Comma)?;
            let width = self.dimension()?;
            self.expect(TokKind::RParen)?;
            let fields = self.recipes.reductions.get(&id).ok_or_else(||self.err("unknown reduce_state"))?;
            return self.expand_functions(&state_code(&name, width, fields), span);
        }
        if self.is_kw("graph") {
            return self.parse_graph(&name, layers, span);
        }
        if self.is_kw("chain") {
            self.bump();
            self.expect(TokKind::LParen)?;
            let mut chain: Vec<(String, &Layer)> = Vec::new();
            while !self.is_kw("demand") {
                let (stage, _) = self.expect_ident()?;
                let layer = layers.get(&stage).ok_or_else(|| self.err(
                    format!("expected an earlier dense f32 or prepared layer without demand, got '{stage}'")))?;
                if let Some((_, prev)) = chain.last()
                    && prev.n != layer.k
                {
                    return Err(self.err("incompatible dimensions in tensor chain"));
                }
                chain.push((stage, layer));
                self.expect(TokKind::Comma)?;
            }
            if chain.len() < 2 {
                return Err(self.err("chain requires at least two layers"));
            }
            self.expect_kw("demand")?;
            self.expect(TokKind::LParen)?;
            self.expect_kw("rows")?;
            self.expect(TokKind::RParen)?;
            self.expect(TokKind::RParen)?;
            for (stage, _) in chain.iter().rev() {
                self.module
                    .row_demand
                    .push(format!("{name}.{stage}: selected (row independent)"));
            }
            let first = self.module.functions.len();
            self.expand_functions(&chain_code(&name, &chain), span)?;
            let mut params = vec![];
            let mut calls = vec![];
            for (id, layer) in &chain {
                params.push(layer.k * layer.n);
                if layer.bias { params.push(layer.n); }
                if !calls.contains(id) { calls.push(id.clone()); }
            }
            return self.pipeline_samples(&name, first, chain[0].1.k, chain.last().unwrap().1.n, params, SampleTarget::Chain(calls));
        }
        self.expect_kw("contract_tensor")?;
        self.expect(TokKind::LParen)?;
        self.expect_kw("specialize")?;
        self.expect(TokKind::LParen)?;
        let k = self.dimension()?;
        self.expect(TokKind::Comma)?;
        let n = self.dimension()?;
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Comma)?;
        let weight = match self.expect_ident()?.0.as_str() {
            "f32" => Weight::Dense,
            "bf16" => Weight::Bfloat,
            "f16" => Weight::Half,
            "layout" => {
                self.expect(TokKind::LParen)?;
                let id = self.expect_ident()?.0;
                self.expect(TokKind::RParen)?;
                let width = *self.recipes.layouts.get(&id).ok_or_else(|| self.err("unknown panel layout"))?;
                if !n.is_multiple_of(width) {return Err(self.err("layout must divide N"));}
                Weight::Frozen(width)
            }
            "invariant" => {
                self.expect(TokKind::LParen)?;
                self.expect_kw("weights")?;
                self.expect(TokKind::Comma)?;
                let width = self.dimension()?;
                self.expect(TokKind::RParen)?;
                if !width.is_power_of_two() || !n.is_multiple_of(width) || k * n > 65536 {
                    return Err(self.err("invariant weights require a power-of-two panel dividing N and K*N <= 65536"));
                }
                // Cache the preparation only. A later `optimize` still owns the
                // execution policy of the contraction.
                self.module.prepared_caches.insert(format!("{name}_prepare"), k * n);
                self.module.row_demand.push(format!("{name}: invariant weights, cached panels of {width}"));
                Weight::Frozen(width)
            }
            "frozen" => {
                self.expect_kw("prepare")?;
                self.expect(TokKind::LParen)?;
                self.expect_kw("tile")?;
                self.expect(TokKind::Eq)?;
                let width = self.dimension()?;
                self.expect(TokKind::RParen)?;
                if !width.is_power_of_two() || !n.is_multiple_of(width) {
                    return Err(self.err("tile must be a power of two dividing N"));
                }
                Weight::Frozen(width)
            }
            "quantized" => {
                self.expect(TokKind::LAngle)?;
                let w = match self.expect_ident()?.0.as_str() {
                    "i8" => Weight::Q8,
                    "i8_i8" => Weight::I8I8,
                    "q4g" if k.is_multiple_of(256) => Weight::Q4,
                    "q4g_a8" if k.is_multiple_of(256) => Weight::Q4A8,
                    "q4g" | "q4g_a8" => return Err(self.err("q4g requires K divisible by 256")),
                    _ => return Err(self.err("expected i8, i8_i8, q4g or q4g_a8")),
                };
                self.expect(TokKind::RAngle)?;
                w
            }
            "sparse" => {
                self.expect(TokKind::LAngle)?;
                let format = if self.is_kw("ell") {
                    self.bump();
                    self.expect(TokKind::Comma)?;
                    let count = self.dimension()?;
                    if count > k {
                        return Err(self.err("ELL count exceeds K"));
                    }
                    Weight::Ell(count)
                } else {
                    self.expect_kw("csr")?;
                    Weight::Csr
                };
                self.expect(TokKind::RAngle)?;
                format
            }
            _ => return Err(self.err("unknown tensor weight format")),
        };
        let mut groups = None;
        let mut probe = false;
        let mut rows = false;
        let mut bias = false;
        let mut relu = false;
        while self.cur().kind == TokKind::Comma {
            self.bump();
            match self.expect_ident()?.0.as_str() {
                "groups" if groups.is_none() => {
                    self.expect(TokKind::LParen)?;
                    let g = self.dimension()?;
                    self.expect(TokKind::RParen)?;
                    if k % g != 0 || n % g != 0 {
                        return Err(self.err("groups must divide both K and N"));
                    }
                    groups = Some(g);
                }
                "probe" if !probe => {
                    self.expect(TokKind::LParen)?;
                    self.expect_kw("products")?;
                    self.expect(TokKind::RParen)?;
                    probe = true;
                }
                "demand" if !rows => {
                    self.expect(TokKind::LParen)?;
                    self.expect_kw("rows")?;
                    self.expect(TokKind::RParen)?;
                    rows = true;
                }
                "fuse" if !bias => {
                    self.expect(TokKind::LParen)?;
                    self.expect_kw("bias")?;
                    if self.cur().kind == TokKind::Comma {
                        self.bump();
                        self.expect_kw("relu")?;
                        relu = true;
                    }
                    self.expect(TokKind::RParen)?;
                    bias = true;
                }
                _ => return Err(self.err("unknown or repeated tensor option")),
            }
        }
        self.expect(TokKind::RParen)?;
        if (groups.is_some() || probe) && weight != Weight::Dense {
            return Err(self.err("groups and probe require f32 weights"));
        }
        let specialize = self.module.schedules.get(&name).and_then(|p| p.sparse_width);
        if weight == Weight::Csr {
            if let Some(width) = specialize {
                if u64::from(width) > k {
                    return Err(self.err("sparse specialization exceeds K"));
                }
                self.recipes.specialized_csr.insert(name.clone());
                self.module.row_demand.push(format!(
                    "{name}: specialize(sparse,{width}) guarded by ptr[o+1]-ptr[o], fixed length or CSR fallback"
                ));
            }
            if self.module.schedules.get(&name).is_some_and(|p| !p.algorithms.is_empty()) {
                self.csr_samples(&name, k, n, rows || bias)?;
            }
        }
        let format = match weight {
            Weight::Q8 => Some(WeightFormat::I8),
            Weight::I8I8 => Some(WeightFormat::I8I8),
            Weight::Q4 => Some(WeightFormat::Q4G),
            Weight::Q4A8 => Some(WeightFormat::Q4GA8),
            Weight::Half => Some(WeightFormat::Half),
            Weight::Bfloat => Some(WeightFormat::Bfloat),
            _ => None,
        };
        if let Some(format) = format
            && let Some(policy) = self.module.schedules.get_mut(&name)
            && !policy.algorithms.is_empty()
        {
            if groups.unwrap_or(1) > 1 || probe || rows || bias || policy.workload.as_ref().is_some_and(|w| {
                *w != Workload { rows: w.rows.clone(), ..Workload::default() }
            }) || policy.algorithms.iter().any(|id| {
                let s = &self.recipes.schedules[id];
                *s != Schedule {
                    threads: s.threads, affinity: s.affinity, gpu_share: s.gpu_share,
                    device_bytes: s.device_bytes, ..Schedule::default()
                }
            }) {
                return Err(self.err("typed calibration requires plain rows, placement schedules and no demand or epilogue"));
            }
            let calls = policy.sample_rows.iter().map(|&r| u128::from(r)).sum::<u128>();
            let entries = u128::from(k)*u128::from(n);
            let inputs = calls*u128::from(k);
            let outputs = calls*u128::from(n);
            let work = calls*entries + inputs + outputs;
            // Count all auxiliary scales and sums. Avoid making a large
            // static bank even when a type is narrower than four bytes.
            let extra = match format {
                WeightFormat::I8 => u128::from(n),
                WeightFormat::Q4G => inputs/32,
                WeightFormat::Q4GA8 => inputs + inputs/16,
                WeightFormat::I8I8 => inputs,
                _ => 0,
            };
            if inputs > 8_388_608 || outputs > 8_388_608 || entries + extra > 8_388_608
                || work > 67_108_864
            {
                return Err(self.err("typed contraction exceeds the sample budget"));
            }
            let first = self.module.functions.len();
            policy.sample_width = k as u32;
            policy.sample_functions = first..first+1;
            policy.sample = GraphSample {
                target: SampleTarget::Contraction(format),
                output_width: n as u32,
                work: work as u32,
                ..GraphSample::default()
            };
        }
        if let Weight::Ell(count) = weight
            && let Some(policy) = self.module.schedules.get(&name)
            && !policy.algorithms.is_empty()
        {
            // Only the generated x,w,idx,y kernel is eligible. Validate every
            // alternative, even when reading an earlier calibration decision.
            if rows || bias || policy.workload.as_ref().is_some_and(|w| w.selection.is_some()) {
                return Err(self.err("ELL calibration requires full rows without an epilogue"));
            }
            if policy.workload.as_ref().and_then(|w| w.column_stride).is_some_and(|s| u64::from(s) >= k) {
                return Err(self.err("column_stride must be smaller than K"));
            }
            for id in &policy.algorithms {
                let alt = &self.recipes.schedules[id];
                let Some((slice, _)) = &alt.prefetch else {
                    return Err(self.err("ELL calibration requires prefetch alternatives"));
                };
                if !matches!(slice.as_str(), "x" | "w" | "idx")
                    || *alt != (Schedule { prefetch: alt.prefetch.clone(), ..Schedule::default() })
                {
                    return Err(self.err("expected only prefetch on x, w or idx for ELL calibration"));
                }
            }
            let calls = policy.sample_rows.iter().map(|&r| u128::from(r)).sum::<u128>();
            let entries = u128::from(n) * u128::from(count);
            let inputs = calls * u128::from(k);
            let outputs = calls * u128::from(n);
            let work = inputs + outputs + entries * calls;
            if inputs > 8_388_608 || outputs > 8_388_608 || 2 * entries > 8_388_608
                || work > 67_108_864
            {
                return Err(self.err("ELL calibration exceeds the sample budget"));
            }
            let first = self.module.functions.len();
            let policy = self.module.schedules.get_mut(&name).unwrap();
            policy.sample_width = k as u32;
            policy.sample_functions = first..first + 1;
            policy.sample = GraphSample {
                target: SampleTarget::Rows,
                ell_indices: Some(entries as u32),
                selected: false,
                params: vec![entries as u64],
                output_width: n as u32,
                work: work as u32,
            };
        }
        let groups = groups.unwrap_or(1);
        let grouped = groups > 1;
        if let Some(cap) = self.module.schedules.get(&name).and_then(|p| p.cache_limit) {
            if grouped || rows || bias || !matches!(weight, Weight::Dense | Weight::Frozen(_)) || k*n > cap {
                return Err(self.err("reuse(last,limit) requires ungrouped f32, K*N <= limit, no demand or epilogue"));
            }
            self.module.memoized.insert(name.clone(), [k,n,cap]);
        }
        if weight == Weight::Dense
            && self.module.schedules.get(&name).is_some_and(|s| !s.algorithms.is_empty()) {
            if rows || grouped || bias || probe {
                return Err(self.err("dense calibration requires a direct contraction without epilogue"));
            }
            self.pipeline_samples(&name, self.module.functions.len(), k, n, vec![k*n], SampleTarget::Rows)?;
        }
        if weight == Weight::I8I8 {
            if rows || bias {
                return Err(self.err("i8_i8 returns raw i32 accumulators and takes no epilogue"));
            }
            return self.expand_functions(
                &format!(include_str!("i8.inc"), name = name, k = k, n = n),
                span,
            );
        }
        let mut code = String::new();
        if let Weight::Frozen(width) = weight {
            if let Some(policy) = self.module.schedules.get_mut(&name)
                && !policy.algorithms.is_empty()
            {
                // Calibrate only the compiler-generated panel preparation. Each
                // call consumes exactly N weight rows of K elements.
                let keep = Schedule { reuse_prepared: true, ..Schedule::default() };
                let tiles = Schedule { reuse_tiles: true, ..keep.clone() };
                let alternatives = &policy.algorithms;
                if self.module.prepared_caches.contains_key(&format!("{name}_prepare"))
                    || k*n > 65536 || alternatives.len() > 2
                    || alternatives.iter().any(|id| {
                        let s = &self.recipes.schedules[id];
                        s != &keep && s != &tiles
                    })
                    || (alternatives.len() == 2 && self.recipes.schedules[&alternatives[0]]
                        == self.recipes.schedules[&alternatives[1]])
                    || policy.sample_rows.len() < 2
                    || policy.sample_rows.iter().any(|&r| u64::from(r) != n)
                    || !policy.workload.as_ref().is_some_and(|w| w.selection.is_none() && w.column_stride.is_none())
                {
                    return Err(self.err("preparation calibration requires frozen panels, K*N <= 65536, reuse(prepared) or reuse(tiles) and a workload of full matrices"));
                }
                let first = self.module.functions.len();
                policy.sample_width = k as u32;
                policy.sample_functions = first..first + 1;
                policy.sample = GraphSample {
                    target: SampleTarget::Prepare,
                    output_width: k as u32,
                    work: (k*n) as u32 * policy.sample_rows.len() as u32,
                    ..GraphSample::default()
                };
            }
            if let Some(policy) = self.module.schedules.get(&name).filter(|s| s.reuse_prepared) {
                if k * n > 65536 {
                    return Err(self.err("preparation cache requires K*N <= 65536"));
                }
                let prepare = format!("{name}_prepare");
                if policy.reuse_tiles {
                    if self.module.prepared_caches.contains_key(&prepare) {
                        return Err(self.err("reuse(tiles) conflicts with invariant(weights,P)"));
                    }
                    self.module.prepared_tiles.insert(prepare.clone(), k * width);
                    self.module.row_demand.push(format!("{prepare}: compare {} independent panels of {} elements by bits", n / width, k * width));
                } else {
                    self.module.row_demand.push(format!("{prepare}: compare all {} weight elements by bits", k * n));
                }
                self.module.prepared_caches.insert(prepare, k * n);
            }
            let body = format!(
                "
                %lane = u64.rem<wrap>(%e, {width}:u64<wrap>)
                %block = u64.div<wrap>(%e, {width}:u64<wrap>)
                %col = u64.rem<wrap>(%block, {k}:u64<wrap>)
                %panel = u64.div<wrap>(%block, {k}:u64<wrap>)
                %base = u64.mul<wrap>(%panel, {width}:u64<wrap>)
                %row = u64.add<wrap>(%base, %lane)
                %offset = u64.mul<wrap>(%row, {k}:u64<wrap>)
                %idx = u64.add<wrap>(%offset, %col)
                yield w[%idx]"
            );
            code += &kernel(&format!("{name}_prepare"), &[("w", FP)], &body, None);
        }
        let mut args = if weight == Weight::Q4A8 {
            vec![("x", "i8<wrap>"), ("sx", FP)]
        } else {
            vec![("x", FP)]
        };
        match weight {
            Weight::Q4 | Weight::Q4A8 => args.extend([
                ("xs", FP),
                ("qs", "u8<wrap>"),
                ("sc", "u8<wrap>"),
                ("mn", "u8<wrap>"),
                ("d", FP),
                ("dm", FP),
            ]),
            Weight::Q8 => args.extend([("w", "i8<wrap>"), ("scale", FP)]),
            Weight::Ell(_) => args.extend([("w", FP), ("idx", U32)]),
            Weight::Csr => args.extend([("w", FP), ("ptr", U32), ("idx", U32)]),
            Weight::Bfloat => args.push(("w", "u16<wrap>")),
            Weight::Half => args.push(("w", "f16<ieee754>")),
            _ => args.push(("w", FP)),
        }
        let mut body = format!(
            "
            %t = u64.div<wrap>(%e, {n}:u64<wrap>)
            %tb = u64.mul<wrap>(%t, {n}:u64<wrap>)
            %o = u64.sub<wrap>(%e, %tb)"
        );
        // El índice indirecto dentro del fold impide reconocer la GEMM.
        // Reunir las filas una vez permite reutilizarlas en todos los paneles.
        let gather = rows && matches!(weight, Weight::Dense | Weight::Frozen(_));
        if rows {
            args.push(("rows", U32));
        }
        let row = if rows && !gather {
            body += "\n%selected = cast<u64<wrap>>(rows[%t])";
            "%selected"
        } else {
            "%t"
        };
        let width = k / groups;
        let input_offsets = |row: &str| if grouped {
            format!("
                %rowbase = u64.mul<wrap>({row}, {k}:u64<wrap>)
                %group = u64.div<wrap>(%o, {}:u64<wrap>)
                %start = u64.mul<wrap>(%group, {width}:u64<wrap>)
                %xb = u64.add<wrap>(%rowbase, %start)", n / groups)
        } else {
            format!("\n%xb = u64.mul<wrap>({row}, {k}:u64<wrap>)")
        };
        // La sonda usa índices de la salida lógica y lee X sin materializar el gather.
        if probe {
            let selected = if rows {
                "%selected = cast<u64<wrap>>(rows[%t])"
            } else {
                ""
            };
            let products = format!("
                %q = u64.div<wrap>(%e, {width}:u64<wrap>)
                %j = u64.rem<wrap>(%e, {width}:u64<wrap>)
                %flat = cast<u64<wrap>>(indices[%q])
                %t = u64.div<wrap>(%flat, {n}:u64<wrap>)
                %o = u64.rem<wrap>(%flat, {n}:u64<wrap>)
                {selected}
                {}
                %wb = u64.mul<wrap>(%o, {width}:u64<wrap>)
                %wi = u64.add<wrap>(%wb, %j)
                %xi = u64.add<wrap>(%xb, %j)
                %product = f32.mul<ieee754>(x[%xi], w[%wi])
                yield %product", input_offsets(if rows { "%selected" } else { "%t" }));
            let mut inputs = args.clone();
            inputs.push(("indices", U32));
            code += &kernel(&format!("{name}_products"), &inputs, &products, None);
        }
        body += &input_offsets(row);
        if let (Weight::Csr, Some(count)) = (weight, specialize) {
            body += &specialized_csr(k, count);
        } else {
            body += &reduction(weight, width, n, if gather { "%compact" } else { "x" });
        }
        body += "\n%result = cast<f32<ieee754>>(%acc)";
        if bias {
            args.push(("bias", FP));
            body += "\n%biased = f32.add<ieee754>(%result, bias[%o])";
            if relu {
                body += "\n%active = f32.max<ieee754>(%biased, 0.0:f32<ieee754>)\nyield %active";
            } else {
                body += "\nyield %biased";
            }
        } else {
            body += "\nyield %result";
        }
        code += &kernel(&name, &args, &body, gather.then_some((k, n)));
        if !grouped && !rows && matches!(weight, Weight::Dense | Weight::Frozen(_)) {
            layers.insert(
                name,
                Layer {
                    k,
                    n,
                    bias,
                    relu,
                    weight,
                },
            );
        }
        let first = self.module.functions.len();
        self.expand_functions(&code, span)?;
        // Key by the generated loop body, not by the exported symbol. Auxiliary
        // functions (preparation and probes) always precede the contraction.
        let last = self.module.functions.len() - 1;
        let mut mark = |index: usize, layout| {
            let root = self.module.functions[index].body;
            if let [id] = self.module.region(root).nodes[..]
                && let NodeKind::ParFor { body, .. } = self.module.node(id).kind
            {
                self.module.tensor_loops.insert(body, TensorLoop { k, n, layout });
            }
        };
        if weight == Weight::Frozen(16) {
            mark(first, TensorLayout::Prepare16);
        }
        if !grouped && !rows && !bias {
            let layout = match weight {
                Weight::Dense => TensorLayout::F32,
                Weight::Half => TensorLayout::F16,
                Weight::Bfloat => TensorLayout::Bf16,
                Weight::Q8 => TensorLayout::I8,
                Weight::Frozen(16) => TensorLayout::Panel16,
                Weight::Q4 => TensorLayout::Q4g,
                Weight::Q4A8 => TensorLayout::Q4gA8,
                _ => return Ok(()),
            };
            mark(last, layout);
        }
        Ok(())
    }
}

fn kernel(name: &str, args: &[(&str, &str)], body: &str, gather: Option<(u64, u64)>) -> String {
    let mut regions = String::new();
    let mut params = String::new();
    let mut facts = vec![];
    for (i, (arg, ty)) in args.iter().enumerate() {
        regions += &format!("R{i}, ");
        params += &format!("{arg}: slice<R{i}, shr, {ty}>, ");
        facts.push(format!("disjoint(R{i}, RY)"));
    }
    let facts = facts.join(", ");
    let (state, result, setup, finish) = if let Some((k, n)) = gather {
        (
            ", sw: st<world>",
            ", sw': st<world>",
            gather_rows(k, n),
            "%done = region.escape(Ready -> world, %ready, sw) return (%s, %done)",
        )
    } else {
        ("", "", String::new(), "return (%s)")
    };
    format!(
        "fn {name}<{regions}RY>({params}y: slice<RY, mut, {FP}>, sy: st<RY>{state})
        -> (sy': st<RY>{result}) where {facts} {{
        {setup}
        %s = par_for<RY>(out = (y, sy)) |%e| {{ {body} }}
        {finish}
    }}\n"
    )
}

fn reduction(weight: Weight, k: u64, n: u64, input: &str) -> String {
    if matches!(weight, Weight::Q4 | Weight::Q4A8) {
        let (fold, product, rescale) = if weight == Weight::Q4A8 {
            (
                "%idot = fold<+, i32<wrap>>(0..%gl, init = 0:i32<wrap>)",
                "%qi32 = cast<i32<wrap>>(%q)
              %xv = cast<i32<wrap>>(x[%xi])
              %p = i32.mul<wrap>(%qi32, %xv)",
                "%xsg = u64.add<wrap>(%xgb, %g)
              %df = cast<f32<reassoc(ulp=4)>>(%idot)
              %dot = f32.mul<reassoc(ulp=4)>(%df, sx[%xsg])",
            )
        } else {
            (
                "%dot = fold<+, f32<reassoc(ulp=4)>>(0..%gl, init = 0.0:f32<reassoc(ulp=4)>)",
                "%qf = cast<f32<reassoc(ulp=4)>>(%q)
              %p = f32.mul<reassoc(ulp=4)>(%qf, x[%xi])",
                "",
            )
        };
        return include_str!("q4g.inc")
            .replace("$K", &format!("{k}:u64<wrap>"))
            .replace("$FOLD", fold)
            .replace("$PRODUCT", product)
            .replace("$RESCALE", rescale);
    }
    dense_reduction(weight, k, n, input, "w", "reassoc(ulp=4)")
}

/// Con `n == T` hay un solo panel, que es la matriz transpuesta: se lee como tal para que el
/// producto por bloques la reconozca.
fn dense_reduction(weight: Weight, k: u64, n: u64, input: &str, weights: &str, sem: &str) -> String {
    let mut setup = format!("\n%wb = u64.mul<wrap>(%o, {k}:u64<wrap>)");
    let mut range = format!("0..{k}:u64<wrap>");
    let mut index = "
        %xi = u64.add<wrap>(%xb, %j)
        %wi = u64.add<wrap>(%wb, %j)"
        .to_string();
    let load = match weight {
        Weight::Frozen(width) if width == n => {
            setup.clear();
            index = format!(
                "
                %xi = u64.add<wrap>(%xb, %j)
                %woff = u64.mul<wrap>(%j, {width}:u64<wrap>)
                %wi = u64.add<wrap>(%woff, %o)"
            );
            ""
        }
        Weight::Frozen(width) => {
            setup = format!(
                "
                %panel = u64.shr<wrap>(%o, {}:u64<wrap>)
                %lane = u64.and<wrap>(%o, {}:u64<wrap>)
                %wb = u64.mul<wrap>(%panel, {k}:u64<wrap>)",
                width.trailing_zeros(),
                width - 1
            );
            index = format!(
                "
                %xi = u64.add<wrap>(%xb, %j)
                %wr = u64.add<wrap>(%wb, %j)
                %woff = u64.mul<wrap>(%wr, {width}:u64<wrap>)
                %wi = u64.add<wrap>(%woff, %lane)"
            );
            ""
        }
        Weight::Ell(count) | Weight::CsrFixed(count) => {
            setup = if matches!(weight, Weight::Ell(_)) {
                format!("\n%wb = u64.mul<wrap>(%o, {count}:u64<wrap>)")
            } else {
                "\n%wb = cast<u64<wrap>>(ptr[%o])".into()
            };
            range = format!("0..{count}:u64<wrap>");
            index = format!("
                %wi = u64.add<wrap>(%wb, %j)
                %col = cast<u64<wrap>>(idx[%wi])
                %ok = u64.lt(%col, {k}:u64<wrap>)
                %off = u64.add<wrap>(%xb, %col)
                %xi = select(%ok, %off, 18446744073709551615:u64<wrap>)");
            ""
        }
        Weight::Csr => {
            setup = "
                %next = u64.add<wrap>(%o, 1:u64<wrap>)
                %lo = cast<u64<wrap>>(ptr[%o])
                %hi = cast<u64<wrap>>(ptr[%next])"
                .into();
            range = "%lo..%hi".into();
            index = format!(
                "
                %col = cast<u64<wrap>>(idx[%j])
                %ok = u64.lt(%col, {k}:u64<wrap>)
                %off = u64.add<wrap>(%xb, %col)
                %xi = select(%ok, %off, 18446744073709551615:u64<wrap>)
                %wi = u64.add<wrap>(%j, 0:u64<wrap>)"
            );
            ""
        }
        Weight::Half | Weight::Q8 => "%wf = cast<f32<ieee754>>(w[%wi])",
        Weight::Bfloat => {
            "
            %wu = cast<u32<wrap>>(w[%wi])
            %bits = u32.shl<wrap>(%wu, 16:u32<wrap>)
            %wf = f32.from_bits<ieee754>(%bits)"
        }
        _ => "",
    };
    let w = if load.is_empty() {
        format!("{weights}[%wi]")
    } else {
        "%wf".into()
    };
    let (acc, scale) = if weight == Weight::Q8 {
        ("%raw", "%acc = f32.mul<reassoc(ulp=4)>(%raw, scale[%o])")
    } else {
        ("%acc", "")
    };
    format!(
        "{setup}
        {acc} = fold<+, f32<{sem}>>({range}, init = 0.0:f32<{sem}>) |%j| {{
            {index}
            {load}
            %p = f32.mul<{sem}>({input}[%xi], {w})
            yield %p
        }}
        {scale}"
    )
}

// Only the iteration count is specialized. CSR values and indices stay
// in place, including duplicates, explicit zeros and nonzero row offsets.
fn specialized_csr(k: u64, count: u32) -> String {
    let fixed = dense_reduction(Weight::CsrFixed(u64::from(count)), k, 0, "x", "w", "reassoc(ulp=4)");
    let general = dense_reduction(Weight::Csr, k, 0, "x", "w", "reassoc(ulp=4)");
    format!("
        %next = u64.add<wrap>(%o, 1:u64<wrap>)
        %lo = cast<u64<wrap>>(ptr[%o])
        %hi = cast<u64<wrap>>(ptr[%next])
        %end = u64.add<wrap>(%lo, {count}:u64<wrap>)
        %fixed = u64.eq(%hi, %end)
        %acc = gamma(%fixed, then = {{ {fixed}\nyield %acc }}, else = {{ {general}\nyield %acc }})")
}

fn gather_rows(k: u64, n: u64) -> String {
    format!(
        "
            %ny = slice.len(y)
            %rounded = u64.add<trap>(%ny, {}:u64<wrap>)
            %count = u64.div<wrap>(%rounded, {n}:u64<wrap>)
            %size = u64.mul<trap>(%count, {k}:u64<wrap>)
            (%buffer, %init) = region.alloc<Tmp>(%size, f32<ieee754>)
            %filled = par_for<Tmp>(out = (%buffer, %init)) |%i| {{
                %r = u64.div<wrap>(%i, {k}:u64<wrap>)
                %c = u64.rem<wrap>(%i, {k}:u64<wrap>)
                %source = cast<u64<wrap>>(rows[%r])
                %start = u64.mul<wrap>(%source, {k}:u64<wrap>)
                %at = u64.add<wrap>(%start, %c)
                yield x[%at]
            }}
            (%compact, %ready) = region.freeze<Tmp -> Ready>(%buffer, %filled)
        ",
        n - 1
    )
}

// El número de filas de la salida limita cada temporal. El único gather
// queda antes de la primera capa incluso si la demanda se declara al final.
fn chain_code(name: &str, layers: &[(String, &Layer)]) -> String {
    use std::fmt::Write;
    let mut params = format!("x: slice<RX, shr, {FP}>, rows: slice<RI, shr, {U32}>");
    let mut regions = "RX, RI".to_string();
    let mut facts = "disjoint(RX, RY), disjoint(RI, RY)".to_string();
    let mut body = gather_rows(layers[0].1.k, layers.last().unwrap().1.n);
    let mut input = "%compact".to_string();
    let mut region = "Ready".to_string();
    let mut token = "%ready".to_string();
    let mut world = "sw".to_string();
    for (i, (callee, layer)) in layers.iter().enumerate() {
        let last = i + 1 == layers.len();
        let mut rs = region.clone();
        let mut args = input.clone();
        for arg in if layer.bias {
            &["w", "bias"][..]
        } else {
            &["w"][..]
        } {
            let r = format!("R{arg}{i}");
            write!(params, ", {arg}{i}: slice<{r}, shr, {FP}>").unwrap();
            write!(regions, ", {r}").unwrap();
            write!(
                facts,
                ", disjoint({r}, RY), disjoint(RX, {r}), disjoint(RI, {r})"
            )
            .unwrap();
            write!(rs, ", {r}").unwrap();
            write!(args, ", {arg}{i}").unwrap();
        }
        if last {
            writeln!(body, "%s = call {callee}<{rs}, RY>({args}, y, sy)").unwrap();
        } else {
            writeln!(
                body,
                "
              %len{i} = u64.mul<trap>(%count, {}:u64<wrap>)
              (%buf{i}, %t{i}) = region.alloc<T{i}>(%len{i}, {FP})
              %written{i} = call {callee}<{rs}, T{i}>({args}, %buf{i}, %t{i})
              (%x{i}, %f{i}) = region.freeze<T{i} -> F{i}>(%buf{i}, %written{i})",
                layer.n
            )
            .unwrap();
        }
        writeln!(
            body,
            "%world{i} = region.escape({region} -> world, {token}, {world})"
        )
        .unwrap();
        world = format!("%world{i}");
        token = format!("%f{i}");
        input = format!("%x{i}");
        region = format!("F{i}");
    }
    format!(
        "fn {name}<{regions}, RY>({params}, y: slice<RY, mut, {FP}>, sy: st<RY>, sw: st<world>)
        -> (sy': st<RY>, sw': st<world>) where {facts} {{
        {body}
        return (%s, {world})
    }}"
    )
}

// One independent result slice per state field. Ordered folds are also
// available to the interpreter and do not assume FP associativity.
fn state_code(name: &str, width: u64, fields: &[String]) -> String {
    let mut params = format!("x: slice<RX, shr, {FP}>");
    let mut regions = "RX".to_string();
    let mut facts = vec![];
    let mut result = vec![];
    let mut tokens = vec![];
    let mut body = String::new();
    for (i, field) in fields.iter().enumerate() {
        regions += &format!(", R{i}");
        params += &format!(", {field}: slice<R{i}, mut, {FP}>, t{i}: st<R{i}>");
        facts.push(format!("disjoint(RX, R{i})"));
        for j in 0..i {
            facts.push(format!("disjoint(R{j}, R{i})"));
        }
        result.push(format!("t{i}': st<R{i}>"));
        tokens.push(format!("%s{i}"));
        let (op, init, first) = match field.as_str() {
            "min" | "max" => (field.as_str(), format!("x[%b{i}]"), 1),
            "product" => ("*", format!("1.0:{FP}"), 0),
            _ => ("+", format!("0.0:{FP}"), 0),
        };
        let term = if field == "squares" {
            format!("%sq{i} = f32.mul<ieee754>(x[%p{i}], x[%p{i}]) yield %sq{i}")
        } else {
            format!("yield x[%p{i}]")
        };
        body += &format!("
            %s{i} = par_for<R{i}>(out = ({field}, t{i})) |%r{i}| {{
                %b{i} = u64.mul<trap>(%r{i}, {width}:u64<wrap>)
                %v{i} = fold<{op}, {FP}>({first}..{width}:u64<wrap>, init = {init}) |%j{i}| {{
                    %p{i} = u64.add<trap>(%b{i}, %j{i})
                    {term}
                }}
                yield %v{i}
            }}");
    }
    format!("fn {name}<{regions}>({params}) -> ({}) where {} {{ {body} return ({}) }}",
        result.join(", "), facts.join(", "), tokens.join(", "))
}

// A multi-accumulator reduction with an explicit, deterministic merge order.
// Each field sees the entire prior state, never another field's new value.
impl Parser {
    pub(super) fn block_reduction(&mut self, name: &str, span: Span) -> Result<(), ParseError> {
        self.expect_kw("blocks")?;
        self.expect(TokKind::LParen)?;
        let width = self.dimension()?;
        self.expect(TokKind::Comma)?;
        let finish = self.expect_ident()?.0;
        let mut init = Vec::new();
        let mut update = Vec::new();
        let mut merge = Vec::new();
        loop {
            self.expect(TokKind::Comma)?;
            self.expect(TokKind::LParen)?;
            let seed = self.expect_float()? as f32;
            if !seed.is_finite() || init.len() == 16 {
                return Err(self.err("expected up to 16 finite f32 seeds"));
            }
            init.push(format!("{seed:?}:{FP}"));
            self.expect(TokKind::Comma)?;
            update.push(self.expect_ident()?.0);
            self.expect(TokKind::Comma)?;
            merge.push(self.expect_ident()?.0);
            self.expect(TokKind::RParen)?;
            if self.cur().kind != TokKind::Comma {break;}
        }
        self.expect(TokKind::RParen)?;
        let list = |prefix:&str| (0..init.len()).map(|i|format!("%{prefix}{i}")).collect::<Vec<_>>().join(", ");
        let group = |s:String| if init.len()>1 {format!("({s})")} else {s};
        let step = |prefix:&str, state:&str, funcs:&[String], args:String| {
            let mut s = String::new();
            for (i,func) in funcs.iter().enumerate() {
                s += &format!("%{prefix}{i} = call {func}<>({args})\n");
            }
            let values = (0..init.len()).map(|i|format!("next_{state}{i} = %{prefix}{i}")).collect::<Vec<_>>().join(", ");
            s + &format!("yield (continue = true, {values})")
        };
        let code = format!("fn {name}<RX>(x: slice<RX, shr, {FP}>) -> (result: {FP}) {{
            %n = slice.len(x)
            %up = u64.add<trap>(%n, {extra}:u64<wrap>)
            %blocks = u64.div<wrap>(%up, {width}:u64<wrap>)
            {result} = theta_while(max = %blocks, init = {seed}) |%i, {outer}| {{
                %base = u64.mul<wrap>(%i, {width}:u64<wrap>)
                %left = u64.sub<wrap>(%n, %base)
                %len = u64.min(%left, {width}:u64<wrap>)
                {partial} = theta_while(max = %len, init = {seed}) |%j, {inner}| {{
                    %at = u64.add<wrap>(%base, %j)
                    {advance}
                }}
                {combine}
            }}
            %final = call {finish}<>({args})
            return (%final)
        }}", extra=width-1,result=group(list("r")), seed=group(init.join(", ")),
            outer=group(list("a")),partial=group(list("p")),inner=group(list("b")),
            advance=step("u","b",&update,format!("{}, x[%at]",list("b"))),
            combine=step("m","a",&merge,format!("{}, {}",list("a"),list("p"))),args=list("r"));
        self.expand_functions(&code, span)
    }
}
