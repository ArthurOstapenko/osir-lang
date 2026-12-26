//! Declaraciones que no pueden ser correctas en ningún programa: nombres repetidos (`E106`)
//! y tipos que no existen o no tienen representación (`E107`). Las contradicciones de los
//! `where` (`E210`) se miran con los hechos de cada función, en `verify_function`.

use super::*;

/// Un programa se forma juntando ficheros, así que dos pueden traer el mismo nombre. Las
/// búsquedas por nombre cogen el primero en silencio: el intérprete ejecutaría una función
/// y LLVM rechazaría el módulo.
pub(super) fn check(m: &Module, diags: &mut Vec<Diagnostic>) {
    let mut emit = |code, name: &str, span, message: String, expected: &str| {
        diags.push(Diagnostic {
            code,
            severity: Severity::Error,
            module: m.name.clone(),
            function: name.to_string(),
            node_id: None,
            span,
            message,
            expected: expected.to_string(),
            related: Vec::new(),
            merged: 0,
            file: None,
        });
    };
    let known: HashMap<&str, &TypeDecl> = m.types.iter().rev().map(|t| (t.name.as_str(), t)).collect();

    // Funciones OSIR y externas comparten los símbolos del binario.
    let mut seen: HashMap<&str, Span> = HashMap::new();
    let foreigns = m.foreigns.iter().map(|f| (&f.name, f.span));
    for (name, span) in foreigns.chain(m.functions.iter().map(|f| (&f.name, f.span))) {
        if let Some(first) = seen.get(name.as_str()) {
            emit(
                "E106",
                name,
                span,
                format!("Function `{name}` is already declared at line {}.", first.line),
                "Rename one of them, or keep a single declaration.",
            );
        } else {
            seen.insert(name, span);
        }
    }

    for t in &m.types {
        // Dos ficheros pueden repetir la misma declaración: es el mismo tipo.
        let first = known[t.name.as_str()];
        if (first.layout, &first.fields) != (t.layout, &t.fields) {
            emit(
                "E106",
                &t.name,
                t.span,
                format!("Type `{}` is already declared at line {} with other fields or layout.", t.name, first.span.line),
                "Rename one of the types, or make both declarations equal.",
            );
        }
        for name in repeated(t.fields.iter().map(|(n, _)| n)) {
            emit(
                "E106",
                &t.name,
                t.span,
                format!("Type `{}` has more than one field `{name}`.", t.name),
                "Use a different name for each field.",
            );
        }
        for (field, ty) in &t.fields {
            let bad = match ty {
                TypeExpr::Named(n) if !known.contains_key(n.as_str()) => format!("has the undeclared type `{n}`"),
                TypeExpr::Named(n) if contains(&known, n, &t.name) => "makes the record contain itself".to_string(),
                TypeExpr::Named(_) | TypeExpr::Bool | TypeExpr::Int { .. } | TypeExpr::Float { .. } => continue,
                other => format!("has type `{}`", ty_str(other)),
            };
            emit(
                "E107",
                &t.name,
                t.span,
                format!("Field `{field}` of `{}` {bad}.", t.name),
                "Record fields hold scalars or other declared records.",
            );
        }
    }

    let foreigns = m.foreigns.iter().map(|f| (&f.name, f.span, &f.params, f.returns.iter().collect::<Vec<_>>()));
    let functions = m.functions.iter().map(|f| (&f.name, f.span, &f.params, f.returns.iter().map(|(_, t)| t).collect()));
    for (name, span, params, returns) in foreigns.chain(functions) {
        for p in repeated(params.iter().map(|(n, _)| n)) {
            emit(
                "E106",
                name,
                span,
                format!("`{name}` has more than one parameter `{p}`."),
                "Use a different name for each parameter.",
            );
        }
        let mut undeclared = BTreeSet::new();
        for ty in params.iter().map(|(_, t)| t).chain(returns) {
            undeclared.extend(record_name(ty).filter(|n| !known.contains_key(n)));
        }
        for ty in undeclared {
            emit(
                "E107",
                name,
                span,
                format!("The signature of `{name}` uses the undeclared type `{ty}`."),
                "Declare it with `type`, or use an existing type.",
            );
        }
    }
    for f in &m.functions {
        for r in repeated(f.region_params.iter()) {
            emit(
                "E106",
                &f.name,
                f.span,
                format!("`{}` has more than one region parameter `{r}`.", f.name),
                "Use a different name for each region.",
            );
        }
    }
}

/// Nombre del registro que guarda `ty`, directamente o como elemento de un slice.
pub(super) fn record_name(ty: &TypeExpr) -> Option<&str> {
    match ty {
        TypeExpr::Named(n) => Some(n),
        TypeExpr::Slice { elem, .. } => record_name(elem),
        _ => None,
    }
}

/// Los nombres que salen más de una vez, cada uno una sola vez.
fn repeated<'a>(names: impl Iterator<Item = &'a String>) -> Vec<&'a String> {
    let mut seen = HashSet::new();
    let mut out: Vec<&String> = names.filter(|n| !seen.insert(*n)).collect();
    out.dedup();
    out
}

/// Si `inner` es `outer` o lo contiene, a cualquier profundidad.
fn contains(types: &HashMap<&str, &TypeDecl>, inner: &str, outer: &str) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![inner];
    while let Some(n) = stack.pop() {
        if n == outer {
            return true;
        }
        if seen.insert(n)
            && let Some(t) = types.get(n)
        {
            stack.extend(t.fields.iter().filter_map(|(_, f)| if let TypeExpr::Named(f) = f { Some(f.as_str()) } else { None }));
        }
    }
    false
}
