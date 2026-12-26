//! Avisos sobre código que verifica pero casi seguro no hace lo que su autor quería
//! (`W201`, `W202`, `W203`) o que para siempre (`W701`, en `traps`). Solo hablan: ni cambian el módulo ni lo que se genera de él.
//!
//! Van aparte de `verify_module` porque solo los pide quien se los va a enseñar al autor.
//! `osirc run` y las compilaciones internas no pagan por ellos.

use super::*;

impl VerifyOutput {
    /// Obligaciones pendientes en accesos individuales y divisiones enteras.
    /// Son información, incluso con --strict. No cambian los avisos W701.
    pub fn pending_traps(&self) -> Vec<Diagnostic> {
        let m = &self.module;
        let mut out = vec![];
        for f in m.functions.iter().filter(|f| !m.library_functions.contains(&f.name)) {
            for t in traps::analyze(m, f, true) {
                out.push(Diagnostic {
                    code: "I702",
                    severity: Severity::Info,
                    module: m.name.clone(),
                    function: f.name.clone(),
                    node_id: t.node.map(|n| n.0),
                    span: t.span,
                    message: t.message,
                    expected: t.expected,
                    related: Vec::new(),
                    merged: 0,
                    file: None,
                });
            }
        }
        out
    }


    /// Los avisos del módulo, por posición en el fuente. Hay que pedirlos antes de optimizar:
    /// el optimizador quita justo lo que aquí se busca. Lo que viene de `--recipes` y lo que
    /// expande una declaración no se mira, porque no está en el texto del autor.
    pub fn lints(&self) -> Vec<Diagnostic> {
        self.lints_of(|_| true)
    }

    /// Los de unas funciones: las que se pidieron a [`verify_functions`].
    pub fn lints_of(&self, wanted: impl Fn(&FnDecl) -> bool) -> Vec<Diagnostic> {
        let m = &self.module;
        let mut out = Vec::new();
        for f in m.functions.iter().filter(|f| !m.library_functions.contains(&f.name) && wanted(f)) {
            let mut uses = count_var_uses(m, f.body);
            hint_uses(m, f.body, &mut uses);
            let mut lint = Lint { m, f, uses, out: &mut out };
            lint.region(f.body);
            for t in traps::guaranteed(m, f) {
                // Un resultado `%_…` que nadie usa es la forma de parar a propósito.
                let name = t.node.and_then(|n| m.node(n).bindings.first());
                if name.is_some_and(|n| n.starts_with("%_") && !lint.uses.contains_key(n)) {
                    continue;
                }
                lint.out.push(Diagnostic {
                    code: "W701",
                    severity: Severity::Warning,
                    module: m.name.clone(),
                    function: f.name.clone(),
                    node_id: t.node.map(|n| n.0),
                    span: t.span,
                    message: t.message,
                    expected: t.expected,
                    related: Vec::new(),
                    merged: 0,
                    file: None,
                });
            }
        }
        let own = |d: &&Diagnostic| {
            let f = m.find_function(&d.function);
            !m.library_functions.contains(&d.function) && f.is_some_and(|f| f.span != d.span)
        };
        out.extend(self.positional_yields.iter().filter(own).cloned());
        out.sort_by_key(|d| (d.span.line, d.span.col, d.code));
        out
    }
}

struct Lint<'a> {
    m: &'a Module,
    f: &'a FnDecl,
    uses: HashMap<String, usize>,
    out: &'a mut Vec<Diagnostic>,
}

impl Lint<'_> {
    fn region(&mut self, rid: RegionId) {
        for &nid in &self.m.region(rid).nodes {
            let node = self.m.node(nid);
            // Lo que genera una declaración lleva la posición de esa declaración.
            if node.span != self.f.span {
                self.node(nid, node);
            }
            for r in child_regions(&node.kind) {
                self.region(r);
            }
        }
    }

    fn node(&mut self, nid: NodeId, node: &Node) {
        if let [name] = node.bindings.as_slice()
            && !self.uses.contains_key(name)
            && !name.starts_with("%_")
            && node.kind.is_removable()
            && !self.discards_result(&node.kind)
        {
            self.warn(
                "W201",
                nid,
                node.span,
                format!("`{name}` is computed but never used."),
                format!("Remove it, use it, or name it `%_{}` if it is on purpose.", name.trim_start_matches('%')),
            );
        }
        let NodeKind::PrimOp { name, args, .. } = &node.kind else { return };
        if let [_, a, b] = args.as_slice()
            && name == "select"
            && a == b
        {
            self.warn(
                "W202",
                nid,
                node.span,
                "Both values of this `select` are the same.".into(),
                "Use the value directly, or fix the one that is wrong.".into(),
            );
        }
        // En flotantes `x == x` y `x - x` distinguen NaN e infinitos.
        if let Some((ty, op)) = name.split_once('.')
            && let [a @ (Expr::Var(_) | Expr::Index(..) | Expr::Field(..)), b] = args.as_slice()
            && a == b
            && ty.starts_with(['i', 'u'])
            && matches!(op, "sub" | "div" | "rem" | "xor" | "and" | "or" | "min" | "max" | "eq" | "ne" | "lt" | "le" | "gt" | "ge")
        {
            self.warn(
                "W202",
                nid,
                node.span,
                format!("Both operands of `{name}` are the same, so its result is known."),
                "Use the result directly, or fix the operand that is wrong.".into(),
            );
        }
    }

    /// Un `cast` del código de error de un `io.*` o de lo que devuelve C es la forma de decir que
    /// no hace falta: sin ningún uso, el de un `io.*` sería `E601`.
    fn discards_result(&self, kind: &NodeKind) -> bool {
        let NodeKind::Cast { value: Expr::Var(first), .. } = kind else { return false };
        let mut names = vec![first.clone()];
        // Dos ramas pueden repetir nombres, así que cada uno se busca una sola vez.
        let mut next = 0;
        while let Some(name) = names.get(next).cloned() {
            next += 1;
            let mut stack = vec![self.f.body];
            while let Some(rid) = stack.pop() {
                for &nid in &self.m.region(rid).nodes {
                    let node = self.m.node(nid);
                    if node.bindings.contains(&name) {
                        match &node.kind {
                            NodeKind::Io { .. } | NodeKind::ForeignCall { .. } => return true,
                            NodeKind::Cast { value: Expr::Var(n), .. } if !names.contains(n) => names.push(n.clone()),
                            _ => {}
                        }
                    }
                    stack.extend(child_regions(&node.kind));
                }
            }
        }
        false
    }

    fn warn(&mut self, code: &'static str, nid: NodeId, span: Span, message: String, expected: String) {
        self.out.push(Diagnostic {
            code,
            severity: Severity::Warning,
            module: self.m.name.clone(),
            function: self.f.name.clone(),
            node_id: Some(nid.0),
            span,
            message,
            expected,
            related: Vec::new(),
            merged: 0,
            file: None,
        });
    }
}

/// Lo que nombra una pista también se usa, aunque la pista no cambie el resultado.
fn hint_uses(m: &Module, rid: RegionId, uses: &mut HashMap<String, usize>) {
    let region = m.region(rid);
    for h in &region.hints {
        let mut vars = Vec::new();
        match h {
            Hint::TypicalRange { expr, .. } | Hint::Volume { expr, .. } | Hint::Likely { expr, .. } => {
                collect_expr_vars(expr, &mut vars)
            }
            // Un campo o una condición, que se escribe sin `%`.
            Hint::Selectivity { field, .. } => vars.extend([field.clone(), format!("%{field}")]),
            Hint::Prefetch { slice, .. } => vars.push(slice.clone()),
            Hint::Strategy { .. } | Hint::Inline { .. } => {}
        }
        for v in vars {
            *uses.entry(v).or_insert(0) += 1;
        }
    }
    for &nid in &region.nodes {
        for r in child_regions(&m.node(nid).kind) {
            hint_uses(m, r, uses);
        }
    }
}
