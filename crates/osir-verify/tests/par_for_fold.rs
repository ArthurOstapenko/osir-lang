//! `par_for`, `fold` y lecturas indexadas `a[k]` (`spec/type-and-effect-rules.md`
//! §3.1–§3.2, diagnóstico `E207`).

use osir_core::{parse_module, print_module};
use osir_verify::{Diagnostic, Severity, verify_module};

fn errors(src: &str) -> Vec<Diagnostic> {
    verify_module(parse_module(src).expect("parse"))
        .diagnostics
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect()
}

#[track_caller]
fn assert_clean(src: &str) {
    let errs = errors(src);
    assert!(errs.is_empty(), "unexpected errors: {errs:#?}");
}

#[track_caller]
fn assert_has(src: &str, code: &str, needle: &str) {
    let errs = errors(src);
    assert!(
        errs.iter()
            .any(|d| d.code == code && d.message.contains(needle)),
        "expected {code} containing {needle:?}, got: {errs:#?}"
    );
}

/// `out[i] = sum_{d < dim} a[d] * b[i*dim + d]` con parámetros sustituibles.
fn dot(where_: &str, acc: &str, yield_ty: &str, out_cap: &str) -> String {
    format!(
        r#"
module t.dot v1
fn dot<R_a, R_b, R_out>(
  a:   slice<R_a, shr, f32<ieee754>>,
  b:   slice<R_b, shr, f32<ieee754>>,
  out: slice<R_out, {out_cap}, f32<ieee754>>,
  dim: u64<wrap>,
  s_out: st<R_out>
) -> (st<R_out>)
{where_}
{{
  %s1 = par_for<R_out>(out = (out, s_out)) |%i| {{
    %base = u64.mul<wrap>(%i, dim)
    %d = fold<+, {acc}>(0..dim, init = 0.0:{acc}) |%k| {{
      %j = u64.add<wrap>(%base, %k)
      %p = f32.mul<{yield_ty}>(a[%k], b[%j])
      yield %p
    }}
    yield %d
  }}
  return (%s1)
}}
"#
    )
}

const DISJOINT: &str = "where disjoint(R_a, R_out), disjoint(R_b, R_out)";

#[test]
fn dot_product_verifies_and_roundtrips() {
    let src = dot(DISJOINT, "f32<reassoc(ulp=4)>", "reassoc(ulp=4)", "mut");
    assert_clean(&src);
    let printed = print_module(&verify_module(parse_module(&src).unwrap()).module);
    assert!(printed.contains("par_for<R_out>(out = (out, s_out)) |%i|"), "{printed}");
    assert!(printed.contains("fold<+, f32<reassoc(ulp=4)>>(0..dim, init = "), "{printed}");
    assert_clean(&printed);

    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let ex = std::fs::read_to_string(format!("{manifest_dir}/../../examples/vector_search.osir"))
        .unwrap();
    assert_clean(&ex);
}

#[test]
fn fold_contribution_must_match_the_accumulator_exactly() {
    // El cuerpo produce `f32<ieee754>`, el acumulador es `reassoc`: relajar la semántica
    // de la acumulación debe ser explícito.
    let src = dot(DISJOINT, "f32<reassoc(ulp=4)>", "ieee754", "mut");
    assert_has(&src, "E104", "Value folded by `fold`");
}

#[test]
fn fold_init_and_bounds_are_typed() {
    let src = r#"
module t v1
fn f(n: u32<wrap>, m: u64<wrap>) -> (u32<wrap>, u32<wrap>) {
  %a = fold<+, u32<wrap>>(0..n, init = 0:u32<wrap>) |%d| {
    yield %d
  }
  %b = fold<+, u32<wrap>>(0:u64<wrap>..m, init = 0.5) |%d| {
    %c = cast<u32<wrap>>(%d)
    yield %c
  }
  return (%a, %b)
}
"#;
    let errs = errors(src);
    // `0..n` adopta `u32` (sin error); `0:u64..m` es válido; `init = 0.5` no cabe en u32.
    assert!(
        errs.iter().any(|d| d.code == "E104" && d.message.contains("`init` of `fold`")),
        "{errs:#?}"
    );
    assert_eq!(errs.len(), 1, "{errs:#?}");

    assert_has(
        r#"
module t v1
fn f(n: u32<wrap>, m: u64<wrap>) -> (u64<wrap>) {
  %a = fold<+, u64<wrap>>(n..m, init = 0:u64<wrap>) |%d| {
    yield %d
  }
  return (%a)
}
"#,
        "E104",
        "`fold` range bounds differ",
    );
}

#[test]
fn fold_and_par_for_bodies_are_pure() {
    let src = r#"
module t v1
foreign "C" fn tick(s_w: st<world>) -> (st<world>)
fn f(n: u64<wrap>, s_w: st<world>) -> (u64<wrap>, st<world>) {
  %a = fold<+, u64<wrap>>(0..n, init = 0:u64<wrap>) |%d| {
    %s2 = foreign.call "C" tick(s_w)
    yield %d
  }
  return (%a, s_w)
}
"#;
    assert_has(src, "E401", "Impure `foreign.call` to `tick`");
}

#[test]
fn par_for_writes_a_mutable_slice_with_its_element_type() {
    assert_has(
        &dot(DISJOINT, "f32<reassoc(ulp=4)>", "reassoc(ulp=4)", "shr"),
        "E104",
        "",
    );
    let src = r#"
module t v1
fn f<R>(out: slice<R, mut, f64<ieee754>>, s: st<R>) -> (st<R>) {
  %s1 = par_for<R>(out = (out, s)) |%i| {
    yield %i
  }
  return (%s1)
}
"#;
    assert_has(src, "E104", "Value written by `par_for`");
}

#[test]
fn indexed_reads_need_disjointness_from_written_regions() {
    // Sin `disjoint`, `a[%k]` podría leer lo que `par_for` está escribiendo.
    let src = dot("", "f32<reassoc(ulp=4)>", "reassoc(ulp=4)", "mut");
    // Es un solo error, que dice todo lo que hay que añadir.
    let e207: Vec<_> = errors(&src).into_iter().filter(|d| d.code == "E207").collect();
    assert_eq!(e207.len(), 1, "{e207:#?}");
    assert!(e207[0].message.contains("Indexed read `a[...]` reads region `R_a`"), "{e207:#?}");
    assert!(e207[0].expected.contains("`where disjoint(R_a, R_out), disjoint(R_b, R_out)`"), "{e207:#?}");

    // Con solo una de las dos cláusulas, solo la otra lectura es un error.
    let src = dot(
        "where disjoint(R_a, R_out)",
        "f32<reassoc(ulp=4)>",
        "reassoc(ulp=4)",
        "mut",
    );
    let e207: Vec<_> = errors(&src).into_iter().filter(|d| d.code == "E207").collect();
    assert_eq!(e207.len(), 1, "{e207:#?}");
    assert!(e207[0].message.contains("`b[...]`"), "{e207:#?}");
}

#[test]
fn contract_predicate_reads_are_ordered_too() {
    let src = r#"
module t v1
fn f<R_x, R_out>(
  x: slice<R_x, shr, f64<ieee754>>,
  out: slice<R_out, mut, f64<ieee754>>,
  s_x: st<R_x>,
  s_out: st<R_out>
) -> (st<R_x>, st<R_out>)
where len(x) == len(out)
{
  %n = slice.len(x)
  (%sx1, %so1) = contract<claim>(
    pred = forall i in 0..%n: f64.is_finite(x[i]),
    fast = {
      (%a, %b) = par_map<R_x, R_out>(in = (x, s_x), out = (out, s_out)) |%i, %v| {
        yield %v
      }
      yield (%a, %b)
    },
    fallback = { yield (s_x, s_out) }
  )
  return (%sx1, %so1)
}
"#;
    assert_has(src, "E207", "Contract predicate `x[...]` reads region `R_x`");
    assert_clean(&src.replace(
        "where len(x) == len(out)",
        "where len(x) == len(out), disjoint(R_x, R_out)",
    ));
}
