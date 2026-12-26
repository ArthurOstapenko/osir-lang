//! Lagunas del verificador detectadas en la revisión de 2026-12-16: cada test
//! fija una regla de `spec/type-and-effect-rules.md` / `spec/verifier-invariants.md`
//! que antes se aceptaba sin diagnóstico.

use osir_core::{parse_module, print_module};
use osir_verify::{Diagnostic, Severity, verify_module};

fn errors(src: &str) -> Vec<Diagnostic> {
    verify_module(parse_module(src).expect("parse"))
        .diagnostics
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect()
}

fn codes(src: &str) -> Vec<&'static str> {
    errors(src).iter().map(|d| d.code).collect()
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

#[test]
fn variant_sizes_propagate_through_forward_and_repeated_dependencies() {
    let src = r#"
module t v1
fn pick<R>(x: slice<R, shr, u64<wrap>>, k: u64<wrap>) -> (r: u64<wrap>) {
  %limit = u64.add<wrap>(%twice, %n)
  %twice = u64.add<wrap>(%n, %n)
  %n = slice.len(x)
  %r = variant(when %limit > k => { yield k }, else => { yield %n } | select = per_call)
  return (%r)
}
"#;
    assert_clean(src);
    let read = src.replace("slice.len(x)", "u64.add<wrap>(x[k], k)");
    assert_has(&read, "E510", "%limit");
    let cycle = src.replace("slice.len(x)", "u64.add<wrap>(%limit, k)");
    assert_has(&cycle, "E101", "cycle");
    assert_has(&cycle, "E510", "%limit");
}

#[test]
fn nested_selection_requires_every_definition_to_be_a_size() {
    let src = r#"
module t v1
fn pick<R>(x: slice<R, shr, u64<wrap>>, k: u64<wrap>) -> (r: u64<wrap>) {
  %r = variant(when k > 0:u64<wrap> => {
    %n = slice.len(x)
    %s = variant(when %n > k => { yield k }, else => { yield %n } | select = per_call)
    yield %s
  }, else => {
    %n = u64.add<wrap>(k, k)
    yield %n
  } | select = per_call)
  return (%r)
}
"#;
    assert_clean(src);
    assert_has(&src.replace("(k, k)", "(k, x[k])"), "E510", "%n");
}

// ---------------------------------------------------------------------------
// INV-3: tipado exacto (E104 / E105)
// ---------------------------------------------------------------------------

#[test]
fn primop_operands_must_match_the_primitive_type() {
    let src = r#"
module t v1
fn f(a: u64<wrap>, b: bool) -> (f64<ieee754>) {
  %r = f64.add<ieee754>(a, b)
  return (%r)
}
"#;
    assert_has(src, "E104", "Operand 1 of `f64.add`: found `u64<wrap>`");
    assert_has(src, "E104", "Operand 2 of `f64.add`: found `bool`");
}

#[test]
fn signedness_width_and_literal_fit_are_checked() {
    assert_has(
        r#"
module t v1
fn f(a: u64<wrap>) -> (i64<wrap>) {
  %r = i64.add<wrap>(a, 1.5)
  return (%r)
}
"#,
        "E104",
        "Operand 1 of `i64.add`: found `u64<wrap>`",
    );
    assert_has(
        r#"
module t v1
fn f(a: f32<ieee754>) -> (f64<ieee754>) {
  %r = f64.mul<ieee754>(a, a)
  return (%r)
}
"#,
        "E104",
        "found `f32<ieee754>`, expected `f64<ieee754>`",
    );
    assert_has(
        r#"
module t v1
fn f() -> (u8<wrap>) {
  %c = 300:u8<wrap>
  return (%c)
}
"#,
        "E104",
        "Literal `300` does not fit type `u8<wrap>`",
    );
}

#[test]
fn return_types_are_checked_including_numeric_semantics() {
    assert_has(
        r#"
module t v1
fn f(a: u64<wrap>) -> (f64<ieee754>) {
  return (a)
}
"#,
        "E104",
        "Return value 1 of `f`: found `u64<wrap>`, expected `f64<ieee754>`",
    );
    // reassoc -> ieee754 exige un `cast` explícito (spec: E104).
    let relaxed = r#"
module t v1
fn f(a: f64<ieee754>) -> (f64<ieee754>) {
  %r = f64.mul<reassoc(ulp=4)>(a, a)
  return (%r)
}
"#;
    assert_has(
        relaxed,
        "E104",
        "found `f64<reassoc(ulp=4)>`, expected `f64<ieee754>`",
    );
    assert_clean(&relaxed.replace(
        "  return (%r)",
        "  %q = cast<f64<ieee754>>(%r)\n  return (%q)",
    ));
}

#[test]
fn untyped_literals_adopt_the_expected_type() {
    assert_clean(
        r#"
module t v1
fn f(a: f32<ieee754>, c: bool) -> (f32<ieee754>, f32<reassoc(ulp=4)>, u8<wrap>) {
  %x = f32.mul<ieee754>(a, 2.0)
  %y = f32.mul<reassoc(ulp=4)>(a, a)
  %z = select(c, %y, 0.0)
  %k = u8.add<wrap>(7:u8<wrap>, 1)
  return (%x, %z, %k)
}
"#,
    );
}

#[test]
fn conditions_casts_fields_and_indices_are_typed() {
    assert_has(
        r#"
module t v1
fn f(a: f64<ieee754>) -> (f64<ieee754>) {
  %r = gamma(a, then = { yield a }, else = { yield a })
  return (%r)
}
"#,
        "E104",
        "Condition of `gamma`: found `f64<ieee754>`, expected `bool`",
    );
    assert_has(
        r#"
module t v1
fn f(a: f64<ieee754>) -> (bool) {
  %r = cast<bool>(a)
  return (%r)
}
"#,
        "E104",
        "Invalid cast from `f64<ieee754>` to `bool`",
    );
    assert_has(
        r#"
module t v1
type P = record<repr_c> { x: f64<ieee754> }
fn f<R>(p: slice<R, shr, P>, s: st<R>) -> (st<R>) {
  %e = load<R>(p, 0:u64<wrap>, s)
  return (%e)
}
"#,
        "E104",
        "Node produces 2 value(s) but binds 1",
    );
    assert_has(
        r#"
module t v1
fn f<R>(x: slice<R, shr, f64<ieee754>>, s: st<R>) -> (f64<ieee754>, st<R>) {
  (%v, %s1) = load<R>(x, 1.5, s)
  return (%v, %s1)
}
"#,
        "E104",
        "`load` index has type `f64<ieee754>`, expected an integer",
    );
}

#[test]
fn unknown_primitives_are_rejected() {
    assert_eq!(
        codes(
            r#"
module t v1
fn f(a: f64<ieee754>) -> (f64<ieee754>) {
  %r = f64.frobnicate<ieee754>(a, a)
  return (%r)
}
"#
        ),
        vec!["E105"]
    );
}

#[test]
fn loop_bodies_and_reductions_are_typed() {
    let base = r#"
module t v1
fn f<R_in, R_out>(x: slice<R_in, shr, f64<ieee754>>, out: slice<R_out, mut, f32<ieee754>>, s_in: st<R_in>, s_out: st<R_out>) -> (st<R_in>, st<R_out>)
where disjoint(R_in, R_out), len(x) == len(out)
{
  (%a, %b) = par_map<R_in, R_out>(in = (x, s_in), out = (out, s_out)) |%i, %v| { yield %v }
  return (%a, %b)
}
"#;
    assert_has(
        base,
        "E104",
        "Value written by `par_map`: found `f64<ieee754>`, expected `f32<ieee754>`",
    );
    assert_clean(&base.replace("yield %v", "%w = cast<f32<ieee754>>(%v)\n    yield %w"));

    let reduce = r#"
module t v1
fn f<R_in, R_out>(x: slice<R_in, shr, f64<ieee754>>, out: slice<R_out, mut, f64<ieee754>>, s_in: st<R_in>, s_out: st<R_out>) -> (f64<reassoc(ulp=4)>, st<R_in>, st<R_out>)
where disjoint(R_in, R_out), len(x) == len(out)
{
  (%t, %a, %b) = par_map_reduce<R_in, R_out, +, f64<reassoc(ulp=4)>>(in = (x, s_in), out = (out, s_out), init = 0.0:f64<ieee754>) |%i, %v| {
    yield (write_out = %v, accum = %v)
  }
  return (%t, %a, %b)
}
"#;
    assert_has(
        reduce,
        "E104",
        "`init` of `par_map_reduce`: found `f64<ieee754>`",
    );
    assert_has(
        reduce,
        "E104",
        "`accum` of `par_map_reduce`: found `f64<ieee754>`",
    );
    assert_has(
        &reduce.replace("+, f64<reassoc(ulp=4)>>", "bitxor, f64<reassoc(ulp=4)>>"),
        "E104",
        "Reduction `BitXor` is not defined on `f64<reassoc(ulp=4)>`",
    );
}

#[test]
fn stores_respect_capability_and_element_type() {
    let src = r#"
module t v1
fn f<R>(x: slice<R, shr, f64<ieee754>>, a: f32<ieee754>, s: st<R>) -> (st<R>) {
  %s1 = store<R>(x, 0:u64<wrap>, a, s)
  return (%s1)
}
"#;
    assert_has(src, "E104", "`store` through a slice with capability `Shr`");
    assert_has(
        src,
        "E104",
        "Value stored: found `f32<ieee754>`, expected `f64<ieee754>`",
    );
}

#[test]
fn calls_check_arguments_and_callee_preconditions() {
    let src = r#"
module t v1
fn copy<A, B>(x: slice<A, shr, f64<ieee754>>, y: slice<B, mut, f64<ieee754>>, sa: st<A>, sb: st<B>) -> (st<A>, st<B>)
where disjoint(A, B), len(x) == len(y)
{
  (%a, %b) = par_map<A, B>(in = (x, sa), out = (y, sb)) |%i, %v| { yield %v }
  return (%a, %b)
}
fn caller<R1, R2>(p: slice<R1, shr, f64<ieee754>>, q: slice<R2, mut, f64<ieee754>>, s1: st<R1>, s2: st<R2>) -> (st<R1>, st<R2>)
{
  (%a, %b) = call copy<R1, R2>(p, q, s1, s2)
  return (%a, %b)
}
"#;
    // El llamador no demuestra las precondiciones `where` del llamado.
    assert_has(src, "E203", "Call to `copy` requires `disjoint(R1, R2)`");
    assert_has(src, "E204", "Call to `copy` requires `len(p) == len(q)`");
    assert_clean(&src.replace(
        "s2: st<R2>) -> (st<R1>, st<R2>)\n{",
        "s2: st<R2>) -> (st<R1>, st<R2>)\nwhere disjoint(R1, R2), len(p) == len(q)\n{",
    ));
    assert_has(
        &src.replace(
            "call copy<R1, R2>(p, q, s1, s2)",
            "call copy<R1, R2>(q, q, s1, s2)",
        ),
        "E104",
        "Argument `x` of call to `copy`",
    );
    assert_has(
        &src.replace("call copy<", "call nope<"),
        "E102",
        "Undefined function `nope`",
    );
}

#[test]
fn foreign_call_arguments_are_typed() {
    assert_has(
        r#"
module t v1
foreign "C" fn audit(count: u64<wrap>, s_w: st<world>) -> (st<world>)
fn f(x: f64<ieee754>, s_w: st<world>) -> (st<world>) {
  %s1 = foreign.call "C" audit(x, s_w)
  return (%s1)
}
"#,
        "E104",
        "Argument `count` of foreign call `audit`: found `f64<ieee754>`",
    );
}

// ---------------------------------------------------------------------------
// EPI-PURE: predicados de contrato (E501) y su tipado
// ---------------------------------------------------------------------------

const PRED_FN: &str = r#"
module t v1
foreign "C" fn probe(v: f64<ieee754>) -> (bool)
fn f<R_in, R_out>(x: slice<R_in, shr, f64<ieee754>>, out: slice<R_out, mut, f64<ieee754>>, a: f64<ieee754>, s_in: st<R_in>, s_out: st<R_out>) -> (f64<ieee754>, st<R_in>, st<R_out>)
where disjoint(R_in, R_out), len(x) == len(out)
{
  %n = slice.len(x)
  %r = contract<claim>(pred = PRED, fast = { yield a }, fallback = { yield a })
  return (%r, s_in, s_out)
}
"#;

fn with_pred(p: &str) -> String {
    PRED_FN.replace("PRED", p)
}

#[test]
fn contract_predicates_must_be_pure() {
    assert_clean(&with_pred(
        "forall i in 0..%n: f64.is_finite(x[i]) & (x[i] > 0.0)",
    ));
    assert_has(
        &with_pred("forall i in 0..%n: f64.is_finite(out[i])"),
        "E501",
        "reads `out`",
    );
    assert_has(
        &with_pred("(s_in == s_in)"),
        "E501",
        "uses linear token `s_in`",
    );
    assert_has(&with_pred("probe(a)"), "E501", "calls function `probe`");
}

#[test]
fn contract_predicates_are_typed_and_scoped() {
    assert_has(
        &with_pred("f64.is_finite(%n)"),
        "E104",
        "Operand of `f64.is_finite`: found `u64<wrap>`",
    );
    assert_has(&with_pred("(a > %n)"), "E104", "Comparison operands differ");
    assert_has(
        &with_pred("f64.is_shiny(a)"),
        "E105",
        "Unknown predicate primitive `f64.is_shiny`",
    );
    assert_has(
        &with_pred("f64.is_finite(%missing)"),
        "E102",
        "Undefined identifier `%missing`",
    );
}

// ---------------------------------------------------------------------------
// Hechos sobre regiones
// ---------------------------------------------------------------------------

#[test]
fn escape_in_one_branch_does_not_leak_into_the_other() {
    // La rama `then` hace escapar R_a; la rama `else` todavía puede usar
    // disjoint(R_a, world) antes de su propio escape. Antes daba un E203 falso.
    assert_clean(
        r#"
module t v1
fn f<R_a>(c: bool, a: slice<R_a, shr, f64<ieee754>>, w: slice<world, mut, f64<ieee754>>, s_a: st<R_a>, s_w: st<world>) -> (st<world>)
where disjoint(R_a, world), len(a) == len(w)
{
  %r = gamma(c,
    then = {
      %w1 = region.escape(R_a -> world, s_a, s_w)
      yield %w1
    },
    else = {
      (%sa1, %sw1) = par_map<R_a, world>(in = (a, s_a), out = (w, s_w)) |%i, %v| { yield %v }
      %w2 = region.escape(R_a -> world, %sa1, %sw1)
      yield %w2
    }
  )
  return (%r)
}
"#,
    );
}

#[test]
fn region_alloc_cannot_reuse_an_existing_region() {
    // Reutilizar R_out en `region.alloc` lo declaraba disjunto de R_in y el
    // `par_map` siguiente se aceptaba aunque x y out puedan solaparse.
    let errs = codes(
        r#"
module t v1
fn f<R_in, R_out>(x: slice<R_in, shr, f64<ieee754>>, out: slice<R_out, mut, f64<ieee754>>, s_in: st<R_in>, s_out: st<R_out>) -> (st<R_in>, st<R_out>)
where len(x) == len(out)
{
  %n = slice.len(x)
  (%tmp, %s_tmp) = region.alloc<R_out>(%n, f64<ieee754>)
  (%a, %b) = par_map<R_in, R_out>(in = (x, s_in), out = (out, s_out)) |%i, %v| { yield %v }
  %w = region.escape(R_out -> world, %s_tmp, %b)
  return (%a, %w)
}
"#,
    );
    assert!(errs.contains(&"E206"), "{errs:?}");
    assert!(
        errs.contains(&"E203"),
        "par_map must not be accepted: {errs:?}"
    );
}

// ---------------------------------------------------------------------------
// LIN-DROP (E202) dentro de regiones anidadas
// ---------------------------------------------------------------------------

#[test]
fn tokens_created_in_nested_regions_cannot_be_dropped() {
    let errs = errors(
        r#"
module t v1
fn f<R_in, R_out>(x: slice<R_in, shr, f64<ieee754>>, out: slice<R_out, mut, f64<ieee754>>, s_in: st<R_in>, s_out: st<R_out>) -> (st<R_in>, st<R_out>)
where disjoint(R_in, R_out), len(x) == len(out)
{
  (%a, %b) = par_map<R_in, R_out>(in = (x, s_in), out = (out, s_out)) |%i, %v| {
    (%buf, %s_buf) = region.alloc<R_t>(4:u64<wrap>, f64<ieee754>)
    yield %v
  }
  return (%a, %b)
}
"#,
    );
    assert!(
        errs.iter()
            .any(|d| d.code == "E202" && d.message.contains("%s_buf")),
        "{errs:#?}"
    );
}

// ---------------------------------------------------------------------------
// E101: ciclos; el orden textual no importa si el DAG es válido
// ---------------------------------------------------------------------------

#[test]
fn dependency_cycles_are_rejected() {
    assert_has(
        r#"
module t v1
fn f(x: f64<ieee754>) -> (f64<ieee754>) {
  %a = f64.add<ieee754>(%b, x)
  %b = f64.add<ieee754>(%a, x)
  return (%b)
}
"#,
        "E101",
        "this operation uses `%b`, which depends on it",
    );
    assert_has(
        r#"
module t v1
fn f(x: f64<ieee754>) -> (f64<ieee754>) {
  %a = f64.add<ieee754>(%a, x)
  return (%a)
}
"#,
        "E101",
        "`%a` is used in its own definition",
    );
}

#[test]
fn out_of_order_regions_are_normalized_to_topological_order() {
    let out = verify_module(
        parse_module(
            r#"
module t v1
fn f(x: f64<ieee754>) -> (f64<ieee754>) {
  %b = f64.mul<ieee754>(%a, %a)
  %a = f64.add<ieee754>(x, x)
  return (%b)
}
"#,
        )
        .unwrap(),
    );
    assert!(!out.has_errors(), "{:#?}", out.diagnostics);
    let printed = print_module(&out.module);
    let (pa, pb) = (printed.find("%a =").unwrap(), printed.find("%b =").unwrap());
    assert!(
        pa < pb,
        "nodes must be reordered so definitions precede uses:\n{printed}"
    );
}
