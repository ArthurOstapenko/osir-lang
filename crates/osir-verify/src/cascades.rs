//! Un fallo, un error (docs/47, fase 4).
//!
//! Lo que solo se debe a un error ya dicho no se vuelve a contar: se añade a ese error como otro
//! sitio donde se nota. Aquí nunca se pierde el primero, así que un programa con fallos sigue
//! teniendo al menos un error.
use super::*;

/// Otro sitio que tiene que ver con un error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Related {
    /// Qué pasa en él: `also at`, `consumed at`, `bound at`, `token dropped at`…
    pub what: &'static str,
    pub node_id: Option<u32>,
    pub span: Span,
}

/// Lo que ya se ha dicho de una función.
#[derive(Default)]
pub(crate) struct Reported {
    /// Primer diagnóstico de la función en la lista del módulo.
    pub first: usize,
    /// Errores encontrados, también los que se juntaron con otro.
    pub errors: usize,
    /// Nodos con un error de tipos y, si es `true`, sin ningún resultado de fiar.
    pub failed: HashMap<u32, bool>,
    /// Los que tienen algún error de tipos, aunque sus resultados sean de fiar.
    pub bad: HashSet<u32>,
    /// Hechos sin demostrar ya dichos: en qué diagnóstico.
    pub facts: HashMap<String, usize>,
    /// Parejas que le faltan al `where` de la función, y el diagnóstico que las reúne.
    pub pairs: Vec<(String, String)>,
    pub pairs_at: Option<usize>,
}

/// Cuántos errores de tipo de una misma operación se cuentan enteros.
const PER_NODE: usize = 3;

impl FnVerifier<'_> {
    /// Apunta un diagnóstico, o lo junta con el que ya cuenta el mismo fallo.
    pub(crate) fn report(&mut self, d: Diagnostic) {
        if d.severity != Severity::Error {
            self.diags.push(d);
            return;
        }
        self.said.errors += 1;
        if let (Some(nid), "E104" | "E502") = (d.node_id, d.code) {
            *self.said.failed.entry(nid).or_default() |= d.code == "E502";
            self.said.bad.insert(nid);
        }
        let said = &mut self.diags[self.said.first..];
        // El mismo error en otro sitio.
        if let Some(old) = said.iter_mut().find(|o| o.code == d.code && o.message == d.message) {
            old.also_at(d.node_id, d.span);
            old.related.extend(d.related.into_iter().filter(|r| r.what == "also at"));
            return;
        }
        // Otro error de tipos de la misma operación.
        if d.code == "E104"
            && d.node_id.is_some()
            && let Some(old) = said.iter_mut().find(|o| o.code == "E104" && o.node_id == d.node_id && o.span == d.span)
        {
            old.merged += 1;
            if old.merged < PER_NODE {
                old.message = format!("{} {}", old.message, d.message);
            }
            return;
        }
        self.diags.push(d);
    }

    /// Al cerrar la función ya se sabe qué errores salen de otro, vayan en el orden que vayan.
    pub(crate) fn settle(&mut self, frozen: &HashSet<String>, slices: &HashMap<String, String>) {
        let mine = self.diags.split_off(self.said.first);
        if mine.len() < 2 {
            self.diags.extend(mine);
            return;
        }
        let mismatch = |n: Option<u32>| mine.iter().position(|d| d.code == "E104" && d.node_id.is_some() && d.node_id == n);
        let undefined = mine.iter().position(|d| d.code == "E101" || d.code == "E102" && d.message.starts_with("Undefined identifier"));
        // Lo que escriben de verdad las operaciones sin errores.
        let mut written = Vec::new();
        let placed = nodes_of(self.module, self.function_body);
        for (n, _) in placed.iter().filter(|(n, _)| !self.said.bad.contains(&n.0)) {
            written_by_node(self.module, *n, frozen, slices, &mut written);
        }
        let inside = |n: Option<u32>, of: Option<u32>| {
            placed.iter().any(|(m, path)| Some(m.0) == n && path.iter().any(|(p, _)| Some(p.0) == of))
        };
        // De cada error, el que lo causa y cómo se cuenta en él.
        let cause = |d: &Diagnostic| match d.code {
            // Un token donde iba otra cosa: lo raro no es que ya se hubiera gastado.
            "E201" => {
                let spent = d.related.iter().find(|r| r.what == "consumed at").and_then(|r| r.node_id);
                mismatch(d.node_id).or_else(|| mismatch(spent)).map(|at| (at, "token used again at"))
            }
            // Se quedó sin usar porque en su sitio se puso uno ya gastado. O falta la operación que lo
            // gastaba, y con ella lo que devolvía.
            "E202" => {
                let token = d.message.split('`').nth(1).map(|t| format!("Use `{t}`,"));
                let instead = token.and_then(|t| mine.iter().position(|o| o.code == "E201" && o.expected.starts_with(&t)));
                instead.map(|at| (at, "")).or(undefined.map(|at| (at, "token dropped at")))
            }
            "E601" => undefined.map(|at| (at, "error code unused at")),
            // La operación que cierra un ciclo no gasta el token que le tocaba a su rama.
            "E502" => mine.iter().position(|o| o.code == "E101" && inside(o.node_id, d.node_id)).map(|at| (at, "")),
            // Solo escribe ahí una llamada con las regiones mal puestas.
            "E207" => {
                let wrong = !self.said.pairs_at.is_some_and(|at| std::ptr::eq(d, &mine[at - self.said.first]))
                    && !written.iter().any(|w| d.message.ends_with(&format!(" `{w}`.")) || d.message.contains(&format!(" `{w}`, ")));
                mine.iter().position(|d| d.code == "E104" && d.node_id.is_some()).filter(|_| wrong).map(|at| (at, ""))
            }
            _ => None,
        };
        let causes: Vec<_> = mine.iter().map(cause).collect();
        let mut kept: Vec<Option<Diagnostic>> = mine.into_iter().map(Some).collect();
        for (k, c) in causes.into_iter().enumerate() {
            let Some((at, what)) = c else { continue };
            let Some(d) = kept[k].take() else { continue };
            if let Some(old) = kept[at].as_mut().filter(|o| !what.is_empty() && o.span != d.span) {
                old.related.push(Related { what, node_id: d.node_id, span: d.span });
            }
        }
        let failed = kept.iter().flatten().any(|d| d.severity == Severity::Error) || self.said.errors > 0;
        self.diags.extend(kept.into_iter().flatten());
        let left = self.diags[self.said.first..].iter().any(|d| d.severity == Severity::Error);
        debug_assert_eq!(failed, left, "se ha perdido el error que causa los demás");
    }

    /// Hay un ciclo entre las operaciones de una región. `stuck` son las que no se pueden ordenar: las
    /// del ciclo y las que dependen de ellas. Se señala la que usa un valor de más abajo.
    pub(crate) fn report_cycle(&mut self, nodes: &[NodeId], stuck: &[usize], succs: &[Vec<usize>]) {
        let mut ring: BTreeSet<usize> = stuck.iter().copied().collect();
        let own = |k: usize| self.node_free_vars(nodes[k]).iter().any(|v| self.module.node(nodes[k]).bindings.contains(v));
        while let Some(&last) = ring.iter().find(|&&k| !own(k) && !succs[k].iter().any(|s| ring.contains(s))) {
            ring.remove(&last);
        }
        let closes = ring.iter().find_map(|&k| {
            let mut used: Vec<_> = self.node_free_vars(nodes[k]).into_iter().collect();
            used.sort();
            let later = |v: &String| ring.range(k..).copied().find(|&d| self.module.node(nodes[d]).bindings.contains(v));
            used.into_iter().find_map(|v| later(&v).map(|d| (k, d, v)))
        });
        // En un ciclo siempre hay una operación que usa algo que aún no se ha escrito.
        let (user, from, name) = closes.unwrap_or_else(|| (stuck[0], stuck[0], String::new()));
        let (id, span) = self.use_site(nodes[user], &name);
        let message = if user == from {
            format!("Dependency cycle inside a region: `{name}` is used in its own definition.")
        } else {
            format!("Dependency cycle inside a region: this operation uses `{name}`, which depends on it.")
        };
        let mut d = self.diagnostic("E101", Severity::Error, Some(id.0), span, message, "Use a value computed before it, or `theta_seq` to iterate.");
        let at = self.module.node(nodes[from]).span;
        if at != span {
            d.related.push(Related { what: "bound at", node_id: Some(nodes[from].0), span: at });
        }
        self.report(d);
    }

    /// La operación más interior de `nid` que usa `name`.
    fn use_site(&self, nid: NodeId, name: &str) -> (NodeId, Span) {
        let node = self.module.node(nid);
        for child in child_regions(&node.kind) {
            let nodes = &self.module.region(child).nodes;
            if let Some(&n) = nodes.iter().find(|n| self.node_free_vars(**n).contains(name)) {
                return self.use_site(n, name);
            }
        }
        (nid, node.span)
    }

    /// Una rama no casa con otra. Si dentro de ellas ya hay un error, es por eso. No se sabe cuál de
    /// las dos está mal, así que se dice dónde da cada una sus resultados.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn branches_differ(
        &mut self, errors_before: usize, id: Option<u32>, span: Span, bodies: [RegionId; 2], message: &str, why: String,
        expected: &str,
    ) {
        if self.said.errors == errors_before {
            let mut d = self.diagnostic("E502", Severity::Error, id, span, format!("{message}: {why}."), expected);
            let ends = bodies.map(|b| self.yield_at(b, span)).into_iter().filter(|at| *at != span);
            d.related.extend(ends.map(|span| Related { what: "yields at", node_id: None, span }));
            self.report(d);
        } else if let Some(nid) = id {
            self.said.failed.insert(nid, true);
        }
    }

    /// Dónde está el `yield` o el `return` de una región.
    pub(crate) fn yield_at(&self, body: RegionId, otherwise: Span) -> Span {
        match self.module.region(body).term_at.0 {
            at if at == Span::default() => otherwise,
            at => at,
        }
    }

    /// Los tokens que solo gastó una de las ramas no dan más errores después.
    pub(crate) fn forget_tokens(&self, a: &mut Linear, b: &Linear, env: &mut Env) {
        for token in a.symmetric_difference(b).cloned().collect::<Vec<_>>() {
            a.remove(&token);
            env.insert(token, error_ty());
        }
    }

    /// Los resultados de una operación con un error de tipos no sirven para acusar a las siguientes:
    /// ni sus regiones ni, si es una elección entre ramas, sus tipos.
    pub(crate) fn distrust(&self, nid: NodeId, tys: &mut [TypeExpr]) {
        let Some(&all) = self.said.failed.get(&nid.0) else { return };
        for t in tys {
            if all || matches!(t, TypeExpr::Slice { .. } | TypeExpr::StateToken(_)) {
                *t = error_ty();
            }
        }
    }

    /// Faltan estos `disjoint` (`E203`, `E207`). Los que se arreglan en el `where` de la función van
    /// todos en un error, que dice la cláusula entera.
    pub(crate) fn unproven_disjoint(
        &mut self, code: &'static str, pairs: Vec<(String, String)>, id: Option<u32>, span: Span, message: String, expected: &str,
    ) {
        let sorted = |(a, b): (String, String)| if a <= b { (a, b) } else { (b, a) };
        let (mut fixable, mut other) = (Vec::new(), Vec::new());
        for p in pairs.into_iter().map(sorted) {
            let named = |r: &String| r == "world" || self.region_params.contains(r);
            let list = if p.0 != p.1 && named(&p.0) && named(&p.1) { &mut fixable } else { &mut other };
            if !list.contains(&p) {
                list.push(p);
            }
        }
        self.said.errors += 1;
        if other.is_empty() {
            let at = *self.said.pairs_at.get_or_insert(self.diags.len());
            for p in fixable {
                if !self.said.pairs.contains(&p) {
                    self.said.pairs.push(p);
                }
            }
            let expected = format!("Add {} to `{}`, or use regions that do not overlap.", self.where_clause(), self.fn_name);
            match self.diags.get_mut(at) {
                Some(old) => {
                    old.expected = expected;
                    old.also_at(id, span);
                }
                None => {
                    let d = self.diagnostic(code, Severity::Error, id, span, message, expected);
                    self.diags.push(d);
                }
            }
            return;
        }
        let key = |(a, b): &(String, String)| format!("disjoint({a}, {b})");
        if let Some(&at) = other.iter().map(key).find_map(|k| self.said.facts.get(&k)) {
            self.diags[at].also_at(id, span);
        } else {
            let d = self.diagnostic(code, Severity::Error, id, span, message, expected);
            self.diags.push(d);
        }
        for k in other.iter().map(key) {
            let at = self.diags.len() - 1;
            self.said.facts.entry(k).or_insert(at);
        }
    }

    /// `where disjoint(A, B, C)` si faltan todas las parejas de esas regiones; si no, una a una.
    fn where_clause(&self) -> String {
        let pairs = &self.said.pairs;
        let regions: BTreeSet<&String> = pairs.iter().flat_map(|(a, b)| [a, b]).collect();
        let list = if regions.len() * (regions.len() - 1) / 2 == pairs.len() {
            format!("disjoint({})", regions.into_iter().cloned().collect::<Vec<_>>().join(", "))
        } else {
            pairs.iter().map(|(a, b)| format!("disjoint({a}, {b})")).collect::<Vec<_>>().join(", ")
        };
        format!("`where {list}`")
    }

    /// Falta una relación entre longitudes, que se dice una vez por función.
    pub(crate) fn unproven_len(
        &mut self, fact: String, names: &[String], id: Option<u32>, span: Span, message: String, otherwise: &str,
    ) {
        let declared = !names.is_empty() && names.iter().all(|n| self.params.contains(n));
        let expected = if declared {
            format!("Add `where {fact}` to `{}`, or {otherwise}.", self.fn_name)
        } else {
            format!("Prove it with a `where`, or {otherwise}.")
        };
        self.unproven_fact("E204", fact, id, span, message, &expected);
    }

    /// Falta un hecho, que se dice una vez por función.
    pub(crate) fn unproven_fact(
        &mut self, code: &'static str, fact: String, id: Option<u32>, span: Span, message: String, expected: &str,
    ) {
        self.said.errors += 1;
        if let Some(&at) = self.said.facts.get(&fact) {
            self.diags[at].also_at(id, span);
            return;
        }
        self.said.facts.insert(fact, self.diags.len());
        let d = self.diagnostic(code, Severity::Error, id, span, message, expected);
        self.diags.push(d);
    }

    /// Un nombre que no llega aquí: puede estar mal escrito o quedarse dentro de otra región.
    pub(crate) fn undefined(&mut self, name: &str, env: &Env, nid: Option<u32>, span: Span) {
        let message = format!("Undefined identifier `{name}`.");
        let mut d = self.diagnostic("E102", Severity::Error, nid, span, message, "Declare or pass the value in scope.");
        // Lo demás solo hace falta la primera vez.
        if !self.diags[self.said.first..].iter().any(|o| o.code == d.code && o.message == d.message) {
            let bound = nodes_of(self.module, self.function_body).into_iter().find(|(n, _)| self.module.node(*n).bindings.iter().any(|b| b == name));
            if let Some((n, _)) = bound {
                d.expected = format!("`{name}` belongs to another region: `yield` it from there and use the result.");
                d.related.push(Related { what: "bound at", node_id: Some(n.0), span: self.module.node(n).span });
            } else if let Some(s) = similar(name, env.keys()) {
                d.expected = format!("Did you mean `{s}`?");
            }
        }
        self.report(d);
    }

    pub(crate) fn similar_function(&self, name: &str, otherwise: &str) -> String {
        let known = self.module.functions.iter().map(|f| &f.name).chain(self.module.foreigns.iter().map(|f| &f.name));
        similar(name, known).map_or_else(|| otherwise.into(), |s| format!("Did you mean `{s}`?"))
    }

    /// Las regiones de una llamada que no casa con sus argumentos. Si ellos dicen cuáles son, da un
    /// solo error con la llamada bien escrita y sigue con esas.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_region_args(
        &mut self, id: Option<u32>, span: Span, f: &FnDecl, given: &[String], map: HashMap<String, String>,
        passed: &[(TypeExpr, TypeExpr)], lent: &[String],
    ) -> HashMap<String, String> {
        let args = || f.params.iter().zip(passed).map(|((_, pty), (_, t))| (pty, t));
        let wrong = |map: &HashMap<String, String>| {
            let tokens = token_regions(f, map);
            args().filter(|(pty, t)| {
                let pty = subst_regions(pty, map);
                !is_error(t) && as_passed(t, &pty, &tokens, lent) != &pty
            }).count()
        };
        let mut real: HashMap<String, String> = HashMap::new();
        let mut clear = true;
        for (pty, t) in args() {
            if let (TypeExpr::Slice { region: p, .. }, TypeExpr::Slice { region: r, .. }) | (TypeExpr::StateToken(p), TypeExpr::StateToken(r)) = (pty, t)
                && f.region_params.contains(p)
            {
                clear &= real.entry(p.clone()).or_insert_with(|| r.clone()) == r;
            }
        }
        let regions: Vec<String> = f.region_params.iter().map_while(|p| real.get(p).cloned()).collect();
        let known = clear && regions.len() == f.region_params.len();
        let name = &f.name;
        let write = format!("Write `{name}<{}>(...)`.", regions.join(", "));
        if given.len() != f.region_params.len() {
            let hint = if known { &write } else { "Pass one region per region parameter." };
            self.type_error(id, span, format!("`{name}` takes {} region argument(s), got {}.", f.region_params.len(), given.len()), hint);
        } else if known && wrong(&real) < wrong(&map) {
            let k = regions.iter().zip(given).position(|(r, g)| r != g).unwrap_or_default();
            let message = format!("Call to `{name}<{}>`: the arguments for `{}` live in region `{}`.", given.join(", "), f.region_params[k], regions[k]);
            self.type_error(id, span, message, write);
        } else {
            return map;
        }
        if !known {
            return map;
        }
        // Con las regiones buenas, lo que devuelve la llamada vuelve a ser de fiar.
        if let Some(n) = id {
            self.said.failed.remove(&n);
        }
        real
    }

    /// El nodo que gastó antes el token `var` en el camino que lleva a `nid`.
    pub(crate) fn consumer(&self, var: &str, nid: Option<u32>) -> Option<Related> {
        let nodes = nodes_of(self.module, self.function_body);
        let here = nid.and_then(|n| nodes.iter().find(|(m, _)| m.0 == n)).map(|(_, path)| path.as_slice()).unwrap_or_default();
        let on_the_way = |path: &[(NodeId, usize)]| path.iter().zip(here).all(|(a, b)| a.0 != b.0 || a.1 == b.1);
        nodes.iter().filter(|(n, path)| Some(n.0) != nid && on_the_way(path)).find_map(|(n, _)| {
            let node = self.module.node(*n);
            let mut vars = Vec::new();
            for_each_expr_in_kind(&node.kind, &mut |e| collect_expr_vars(e, &mut vars));
            vars.iter().any(|v| v == var).then_some(Related { what: "consumed at", node_id: Some(n.0), span: node.span })
        })
    }
}

impl Diagnostic {
    fn also_at(&mut self, node_id: Option<u32>, span: Span) {
        if span != self.span && !self.related.iter().any(|r| r.span == span) {
            self.related.push(Related { what: "also at", node_id, span });
        }
    }
}

/// En qué se diferencian dos ramas.
pub(crate) fn difference(names: [&str; 2], tys: [&[TypeExpr]; 2], left: [&Linear; 2]) -> String {
    let [a, b] = names.map(|n| if n.contains(' ') { n.to_string() } else { format!("`{n}`") });
    if tys[0].len() != tys[1].len() {
        return format!("{a} yields {} value(s) and {b} yields {}", tys[0].len(), tys[1].len());
    }
    let mut spent: Vec<_> = left[0].symmetric_difference(left[1]).collect();
    spent.sort();
    if let Some(token) = spent.first() {
        return format!("only {} consumes `{token}`", if left[0].contains(*token) { b } else { a });
    }
    let differs = |(x, y): (&TypeExpr, &TypeExpr)| x != y && !is_error(x) && !is_error(y);
    match tys[0].iter().zip(tys[1]).position(differs) {
        Some(k) => format!("value {} is `{}` in {a} and `{}` in {b}", k + 1, ty_str(&tys[0][k]), ty_str(&tys[1][k])),
        None => "their results differ".into(),
    }
}

/// Regiones cuyo token consume la llamada.
pub(crate) fn token_regions(f: &FnDecl, map: &HashMap<String, String>) -> HashSet<String> {
    let token = |(_, t): &(String, TypeExpr)| match subst_regions(t, map) {
        TypeExpr::StateToken(r) => Some(r),
        _ => None,
    };
    f.params.iter().filter_map(token).collect()
}

/// El tipo con el que llega un argumento. Un slice `mut` u `own` puede pasarse donde el llamado
/// espera `shr` si la llamada también recibe o toma prestado el token de su región, porque eso la
/// ordena después de las escrituras previas y antes de las siguientes. Y uno `own` (de
/// `region.alloc`) puede todo lo que puede uno `mut`.
pub(crate) fn as_passed<'t>(t: &'t TypeExpr, param: &'t TypeExpr, tokens: &HashSet<String>, lent: &[String]) -> &'t TypeExpr {
    let (TypeExpr::Slice { region, cap, elem }, TypeExpr::Slice { region: pr, cap: pc, elem: pe }) = (t, param) else { return t };
    let ordered = matches!(cap, CapMode::Mut | CapMode::Own) && *pc == CapMode::Shr && (tokens.contains(region) || lent.contains(region));
    let owned = *cap == CapMode::Own && *pc == CapMode::Mut;
    if region == pr && elem == pe && (ordered || owned) { param } else { t }
}

/// Un nodo y el camino hasta él: qué nodos lo contienen y en qué región de cada uno.
type Placed = (NodeId, Vec<(NodeId, usize)>);

/// Los nodos de una región y de las que llevan dentro.
fn nodes_of(m: &Module, body: RegionId) -> Vec<Placed> {
    fn walk(m: &Module, r: RegionId, path: &mut Vec<(NodeId, usize)>, out: &mut Vec<Placed>) {
        for &n in &m.region(r).nodes {
            out.push((n, path.clone()));
            for (k, sub) in child_regions(&m.node(n).kind).into_iter().enumerate() {
                path.push((n, k));
                walk(m, sub, path, out);
                path.pop();
            }
        }
    }
    let mut out = Vec::new();
    walk(m, body, &mut Vec::new(), &mut out);
    out
}

/// El nombre que más se parece a `name`, si hay uno solo y se parece de verdad.
pub(crate) fn similar<'a>(name: &str, known: impl IntoIterator<Item = &'a String>) -> Option<String> {
    let bare = |s: &str| s.trim_start_matches('%').to_string();
    let target = bare(name);
    let mut best: Option<(usize, &String)> = None;
    let mut tie = false;
    for k in known.into_iter().filter(|k| *k != name) {
        let d = distance(&target, &bare(k));
        if best.is_none_or(|(b, _)| d < b) {
            (best, tie) = (Some((d, k)), false);
        } else if best.is_some_and(|(b, k0)| d == b && k0 != k) {
            tie = true;
        }
    }
    best.filter(|(d, _)| !tie && *d <= target.chars().count() / 3).map(|(_, k)| k.clone())
}

/// Letras que hay que poner, quitar, cambiar o intercambiar con la de al lado.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut rows = vec![(0..=b.len()).collect::<Vec<_>>()];
    for i in 1..=a.len() {
        let mut row = vec![i];
        for j in 1..=b.len() {
            let swap = (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]).then(|| rows[i - 2][j - 2] + 1);
            let change = rows[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]);
            row.push(change.min(rows[i - 1][j] + 1).min(row[j - 1] + 1).min(swap.unwrap_or(usize::MAX)));
        }
        rows.push(row);
    }
    rows[a.len()][b.len()]
}
