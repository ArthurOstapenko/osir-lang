//! Runtime shape selection for calibrated generic row functions. Every variant
//! passes through the normal lowering, including the default bounds checks.
use super::{generic::GenericLlvmEmitter, *};
use std::collections::BTreeMap;

pub(super) fn emit(
    m: &Module,
    f: &FnDecl,
    plan: &FunctionPlan,
    out: &mut String,
    decls: &mut BTreeSet<String>,
) -> Result<(), LowerError> {
    let explicit = row_kernel(m, f).ok_or_else(|| LowerError {
        function: f.name.clone(),
        message: "incompatible row profile".into(),
        at: None,
    })?;
    let tail = if explicit { ", i64 %dim" } else { "" };
    let args = format!("ptr %x, i64 %d, ptr %w, i64 %len, ptr %y, i64 %n{tail}");
    let d = if explicit { "%dim" } else { "%d" };
    let mut schedules = BTreeMap::new();
    let _ = writeln!(out, "define void @{}({args}) {{\nentry:", f.name);
    // One dispatch per call. Keep both full ABI lengths so a large input
    // cannot alias a profile entry after truncation. LLVM selects the search.
    let _ = writeln!(
        out,
        "  %wide = zext i64 {d} to i128
  %high = shl i128 %wide, 64
  %low = zext i64 %n to i128
  %shape = or i128 %high, %low
  switch i128 %shape, label %fallback ["
    );
    for v in &plan.cpu_variants {
        let next = schedules.len();
        let k = schedules.entry(v.schedule).or_insert(next);
        let shape = (u128::from(v.dim) << 64) | u128::from(v.rows);
        let _ = writeln!(out, "    i128 {shape}, label %variant{k}");
    }
    out.push_str("  ]\nfallback:\n");
    let _ = writeln!(out, "  call void @{}.default({args})\n  ret void", f.name);
    for k in 0..schedules.len() {
        let _ = writeln!(
            out,
            "variant{k}:\n  call void @{}.cpu{k}({args})\n  ret void",
            f.name
        );
    }
    out.push_str("}\n");
    let mut variant = f.clone();
    let mut p = plan.clone();
    p.cpu_variants.clear();
    let variants = schedules
        .into_iter()
        .map(|(s, k)| (Some(s), format!("cpu{k}")));
    for (choice, suffix) in std::iter::once((None, "default".to_owned())).chain(variants) {
        variant.name = format!("{}.{suffix}", f.name);
        p.fn_name.clone_from(&variant.name);
        p.cpu_threads = choice.map_or(plan.cpu_threads, |s| s.threads);
        p.cpu_schedule = choice;
        let lowered = GenericLlvmEmitter::emit_with_linkage(m, &variant, &p, "internal ")?;
        out.push_str(&lowered.ir);
        decls.extend(lowered.decls);
    }
    Ok(())
}
