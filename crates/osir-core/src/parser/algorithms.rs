//! Declarative algorithms lowered to verified Core, including a serial path.
use super::*;

impl Parser {
    pub(super) fn scan_decl(&mut self, name: &str, span: Span) -> Result<(), ParseError> {
        self.expect_kw("scan")?;
        self.expect(TokKind::LParen)?;
        let op = self.expect_ident()?.0;
        self.expect(TokKind::Comma)?;
        let ty = self.expect_ident()?.0;
        let mode = if self.cur().kind == TokKind::Comma {
            self.bump();
            self.expect_ident()?.0
        } else {
            "inclusive".into()
        };
        self.expect(TokKind::RParen)?;
        let float = matches!(ty.as_str(), "f32" | "f64");
        if !float && !matches!(ty.as_str(), "u8" | "u16" | "u32" | "u64") {
            return Err(self.err("expected unsigned integer or f32/f64"));
        }
        let sem = if float { "ieee754" } else { "wrap" };
        let (instr, seed) = match op.as_str() {
            "sum" => ("add", 0),
            "product" => ("mul", 1),
            "xor" if !float => ("xor", 0),
            _ => return Err(self.err("expected sum, product or integer xor")),
        };
        let write = match mode.as_str() {
            "inclusive" => "%next",
            "exclusive" => "%acc",
            _ => return Err(self.err("expected inclusive or exclusive")),
        };
        let seed = if float {
            format!("{seed}.0")
        } else {
            seed.to_string()
        };
        let t = format!("{ty}<{sem}>");
        if let Some(policy) = self.module.schedules.get_mut(name)
            && !policy.algorithms.is_empty()
        {
            if float || op != "sum" || policy.workload.is_some()
                || policy.algorithms.iter().any(|id| {
                    let alt = &self.recipes.schedules[id];
                    alt.threads.is_none() || *alt != (Schedule { threads: alt.threads, ..Schedule::default() })
                })
            {
                return Err(self.err("scan calibration requires unsigned sum, parallel alternatives and rows"));
            }
            let bits = ty[1..].parse::<u8>().unwrap();
            let work = policy.sample_rows.iter().sum::<u32>();
            if (work + policy.sample_rows.len() as u32) * u32::from(bits / 8) > 32 * 1024 * 1024 {
                return Err(self.err("scan calibration exceeds the sample budget"));
            }
            let first = self.module.functions.len();
            policy.sample_width = 1;
            policy.sample_functions = first..first + 1;
            policy.sample = GraphSample {
                target: SampleTarget::Scan(bits),
                output_width: 1,
                work,
                ..GraphSample::default()
            };
        }
        let operation = if instr == "xor" {
            "xor".into()
        } else {
            format!("{instr}<{sem}>")
        };
        self.module
            .row_demand
            .push(format!("{name}: {mode} scan {op} {ty}"));
        self.expand_functions(
            &format!(
                "fn {name}<A,B>(x: slice<A,shr,{t}>, y: slice<B,mut,{t}>, sx: st<A>, sy: st<B>)
        -> (total:{t}, sx1:st<A>, sy1:st<B>) where disjoint(A,B), len(x) == len(y) {{
          (%total,%a,%b) = theta_seq<A,B>(in=(x,sx),out=(y,sy),init={seed}:{t}) |%i,%acc,%v| {{
            %next = {ty}.{operation}(%acc,%v)
            yield (write_out = {write}, next_acc = %next)
          }}
          return (%total,%a,%b)
        }}"
            ),
            span,
        )
    }

    pub(super) fn dispatch_decl(&mut self, name: &str, span: Span) -> Result<(), ParseError> {
        self.expect_kw("dispatch")?;
        self.expect(TokKind::LParen)?;
        let axis = self.expect_ident()?.0;
        self.expect(TokKind::LParen)?;
        let mut policy = Schedule::default();
        let mut measured = DispatchAxis::Rows;
        let limit = if axis == "autotune" {
            let key = self.expect_ident()?.0;
            if key != "rows" {
                if !matches!(key.as_str(), "threads" | "l2") {
                    return Err(self.err("expected rows, threads(...) or l2(...)"));
                }
                self.expect(TokKind::LParen)?;
                let mut values = Vec::new();
                loop {
                    let v = self.dimension()?;
                    if values.len() == 16 || (key == "threads" && v > 64) {
                        return Err(self.err("expected up to 16 budgets and at most 64 threads"));
                    }
                    values.push(v as u32);
                    if self.cur().kind != TokKind::Comma {
                        break;
                    }
                    self.bump();
                }
                self.expect(TokKind::RParen)?;
                measured = if key == "threads" {
                    DispatchAxis::Threads(values)
                } else {
                    DispatchAxis::L2(values)
                };
            }
            self.expect(TokKind::Comma)?;
            self.sample_spec(&mut policy)?;
            self.graph_objective(&mut policy)?;
            None
        } else {
            Some(self.dimension()?)
        };
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Comma)?;
        let first = self.expect_ident()?.0;
        self.expect(TokKind::Comma)?;
        let second = self.expect_ident()?.0;
        self.expect(TokKind::RParen)?;
        let Some(limit) = limit else {
            return self.tune_dispatch(name, [&first, &second], measured, policy, span);
        };
        let graphs = &self.recipes.unary_graphs;
        let width = *graphs
            .get(&first)
            .ok_or_else(|| self.err("dispatch requires earlier parameter-free output graphs"))?;
        if graphs.get(&second) != Some(&width) || first == second {
            return Err(self.err("dispatch requires distinct graphs with equal widths"));
        }
        let (query, value) = match axis.as_str() {
            "rows" => ("%length", limit * width),
            "threads" => ("env.cpu_threads", limit),
            "l2" => ("env.cache_l2_bytes", limit),
            _ => return Err(self.err("expected rows, threads or l2")),
        };
        let setup = if axis == "rows" {
            "%length = slice.len(x)"
        } else {
            ""
        };
        self.module.row_demand.push(format!(
            "{name}: dispatch {axis} <= {limit} to {first}, else {second}"
        ));
        self.expand_functions(
            &format!(
                "fn {name}<Rx,RY>(x:slice<Rx,shr,{FP}>,y:slice<RY,mut,{FP}>,sy:st<RY>,sw:st<world>)
            -> (sy1:st<RY>,sw1:st<world>) where disjoint(Rx,RY) {{
            {setup}
            (%a,%b) = variant(when {query} <= {value}:u64<wrap> => {{
                (%a0,%b0) = call {first}<Rx,RY>(x,y,sy,sw)
                yield (%a0,%b0)
            }}, else => {{
                (%a1,%b1) = call {second}<Rx,RY>(x,y,sy,sw)
                yield (%a1,%b1)
            }} | select = per_call)
            return (%a,%b)
        }}"
            ),
            span,
        )?;
        self.recipes.unary_graphs.insert(name.into(), width);
        Ok(())
    }

    fn tune_dispatch(&mut self, name: &str, [first, second]: [&str; 2],
                     axis: DispatchAxis, mut policy: Schedule, span: Span) -> Result<(), ParseError> {
        if first == second || self.module.schedules.contains_key(name)
            || policy.workload.as_ref().is_some_and(|w| w.column_stride.is_some())
        {
            return Err(self.err("automatic dispatch requires distinct graphs and its own policy"));
        }
        let branch = |id: &str| {
            if self.module.schedules.get(id).is_some_and(|s| !s.algorithms.is_empty()) {
                return Err(self.err("dispatch calibration requires static branch policies"));
            }
            self.recipes.dispatch_graphs.get(id)
                .ok_or_else(|| self.err("dispatch calibration requires direct graph branches"))
        };
        let (key, mut sizes, query) = match &axis {
            DispatchAxis::Rows => ("rows", policy.sample_rows.clone(), None),
            DispatchAxis::Threads(v) => ("threads", v.clone(), Some("env.cpu_threads")),
            DispatchAxis::L2(v) => ("l2", v.clone(), Some("env.cache_l2_bytes")),
        };
        if sizes.len() != policy.sample_rows.len() {
            return Err(self.err("dispatch needs one environment budget per call"));
        }
        (policy.sample_width, policy.sample) = branch(first)?
            .prove(branch(second)?, &policy.sample_rows, axis)
            .map_err(|why| self.err(why))?;
        if !policy.sample.selected && policy.workload.as_ref().is_some_and(|w| w.selection.is_some()) {
            return Err(self.err("workload selection requires gather"));
        }
        // Only observed partitions matter. Keep the workload in call order.
        sizes.sort_unstable();
        sizes.dedup();
        sizes.pop();
        if sizes.len() >= 8 {
            return Err(self.err("dispatch calibration supports up to eight distinct axis values"));
        }
        policy.algorithms.push("second".into());
        policy.algorithms.extend(sizes.iter().map(|t| format!("{key}_{t}")));
        let choice = self.choices.remove(name);
        let selected = match choice {
            None => 0,
            Some(id) => policy.algorithms.iter().position(|a| a == &id)
                .ok_or_else(|| self.err("undeclared dispatch choice"))? + 1,
        };

        // Same ABI as graph::lower, including the read-only row indices before
        // the weights. Only the output has to be disjoint from all inputs.
        let mut regions = String::new();
        let mut params = String::new();
        let mut facts = Vec::new();
        let mut args = String::new();
        let mut input = |id: &str, ty: &str| {
            regions += &format!("R{id},");
            params += &format!("{id}:slice<R{id},shr,{ty}>,");
            args += &format!("{id},");
            facts.push(format!("disjoint(R{id},RY)"));
        };
        input("x", FP);
        if policy.sample.selected {
            input("rows", U32);
        }
        for i in 0..policy.sample.params.len() {
            input(&format!("p{i}"), FP);
        }
        let call = |branch| format!("call {branch}<{regions}RY>({args}y,sy,sw)");
        let fixed = if selected == 0 { first } else { second };
        let cut = selected.checked_sub(2).map(|i| sizes[i]);
        let report = match cut {
            Some(t) => format!("{key} <= {t} to {first}, else {second}"),
            None => format!("fixed {fixed}"),
        };
        let arms = |start: &str, middle: &str, end: &str| format!("
            (%a,%b) = {start} {{
                (%a0,%b0) = {}
                yield (%a0,%b0)
            }}, {middle} {{
                (%a1,%b1) = {}
                yield (%a1,%b1)
            }}{end}", call(first), call(second));
        let body = if let Some(env) = query {
            // Keep a stable variant site (including branch numbering) even
            // when a constant wins or calibration is disabled.
            let predicate = match cut {
                Some(t) => format!("{env} <= {t}:u64<wrap>"),
                None => format!("{selected}:u64<wrap> <= 0:u64<wrap>"),
            };
            arms(&format!("variant(when {predicate} =>"), "else =>", " | select = per_call)")
        } else if let Some(t) = cut {
            let elements = u64::from(t) * u64::from(policy.sample_width);
            format!("%length = slice.len(x)
                %small = u64.le(%length, {elements}:u64<wrap>)
                {}", arms("gamma(%small, then =", "else =", ")"))
        } else {
            format!("(%a,%b) = {}", call(fixed))
        };
        self.module.row_demand.push(format!(
            "{name}: dispatch verified equivalent {first} and {second}, {report}, axis={key}, parameters={}",
            policy.sample.params.len()
        ));
        let index = self.module.functions.len();
        self.expand_functions(&format!(
            "fn {name}<{regions}RY>({params}y:slice<RY,mut,{FP}>,sy:st<RY>,sw:st<world>)
            -> (sy1:st<RY>,sw1:st<world>) where {} {{
                {body}
                return (%a,%b)
            }}", facts.join(",")
        ), span)?;
        if self.recipes.unary_graphs.contains_key(first) && self.recipes.unary_graphs.contains_key(second) {
            self.recipes.unary_graphs.insert(name.into(), u64::from(policy.sample_width));
        }
        policy.sample_functions = index..index+1;
        self.module.schedules.insert(name.into(), policy);
        Ok(())
    }
}
