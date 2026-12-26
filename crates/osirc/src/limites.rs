//! `osirc verify --target`: qué partes del programa no admite la GPU (spec/verifier-invariants.md §2.4).
//! Quien lo sabe es el generador. Aquí solo se cuenta como un diagnóstico más.
use osir_core::{Module, Span};
use osir_llvm::{CpuLoop, CpuReason, GpuLimit, LowerError};
use osir_verify::{Diagnostic, Related, Severity};
use std::collections::BTreeSet;

fn diagnostico(m: &Module, code: &'static str, function: &str, at: Option<Span>, message: String, expected: String) -> Diagnostic {
    Diagnostic {
        code,
        severity: if code.starts_with('I') { Severity::Info } else { Severity::Error },
        module: m.name.clone(),
        function: function.to_string(),
        node_id: None,
        span: at.or_else(|| m.find_function(function).map(|f| f.span)).unwrap_or_default(),
        message,
        expected,
        related: Vec::new(),
        merged: 0,
        file: None,
    }
}

fn tambien(what: &'static str, sitios: impl IntoIterator<Item = Span>) -> impl Iterator<Item = Related> {
    sitios.into_iter().map(move |span| Related { what, node_id: None, span })
}

/// Con `--target=metal` o `cuda`, un error por función y motivo.
pub fn errores(m: &Module, limites: Vec<GpuLimit>) -> Vec<Diagnostic> {
    limites.into_iter().map(|l| {
        let usada = match l.callers.len() {
            0 => String::new(),
            _ => format!("It runs inside a parallel loop of {}.", nombres(&l.callers)),
        };
        let mut d = diagnostico(m, "E801", &l.error.function, l.error.at, l.error.message, usada);
        d.related.extend(tambien("also at", l.also));
        d
    }).collect()
}

/// Con `--target=auto`, una nota por cada bucle que se queda en la CPU.
pub fn notas(m: &Module, bucles: Vec<CpuLoop>) -> Vec<Diagnostic> {
    let mut out: Vec<Diagnostic> = Vec::new();
    for b in bucles {
        let mut donde = Vec::new();
        let why = match b.why {
            CpuReason::Other(why) => why,
            CpuReason::Limits(limites) => {
                // El mismo motivo en varias funciones llamadas desde el bucle sale una vez.
                let mut motivos: Vec<(String, bool, BTreeSet<String>)> = Vec::new();
                for l in limites {
                    let i = motivos.iter().position(|(m, ..)| *m == l.error.message).unwrap_or_else(|| {
                        motivos.push((l.error.message, false, BTreeSet::new()));
                        motivos.len() - 1
                    });
                    if l.error.function == b.function {
                        motivos[i].1 = true;
                        donde.extend(l.error.at.into_iter().chain(l.also).filter(|at| *at != b.at));
                    } else {
                        motivos[i].2.insert(l.error.function);
                    }
                }
                let textos = motivos.into_iter().map(|(m, aqui, de)| match de.len() {
                    0 => m,
                    _ => format!("{m} ({}in {})", if aqui { "also " } else { "" }, nombres(&de)),
                });
                textos.collect::<Vec<_>>().join("; ")
            }
        };
        let mut d = diagnostico(m, "I801", &b.function, Some(b.at), format!("This loop stays on the CPU: {why}"), String::new());
        d.related.extend(tambien("because of", donde));
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out
}

/// Lo que impide compilar el programa también para la CPU.
pub fn sin_codigo(m: &Module, e: LowerError) -> Diagnostic {
    diagnostico(m, "E802", &e.function, e.at, e.message, String::new())
}

fn nombres(de: &BTreeSet<String>) -> String {
    de.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ")
}
