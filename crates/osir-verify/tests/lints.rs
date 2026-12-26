//! Avisos sobre código que verifica: valor sin usar (`W201`), operandos iguales (`W202`) y
//! `yield` de `theta_seq` sin nombres (`W203`).

use osir_core::parse_module;
use osir_verify::verify_module;

fn lints(body: &str) -> Vec<(&'static str, usize)> {
    let out = verify_module(parse_module(&format!("module t v1\n{body}")).expect("parse"));
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    out.lints().iter().map(|d| (d.code, d.span.line)).collect()
}

fn scalar(line: &str) -> Vec<(&'static str, usize)> {
    lints(&format!("fn f(a: u32<wrap>, b: u32<wrap>, x: f32<ieee754>, c: bool) -> (r: u32<wrap>) {{\n  {line}\n  return (a)\n}}\n"))
}

#[test]
fn unused_pure_values() {
    assert_eq!(scalar("%z = u32.add<wrap>(a, b)"), [("W201", 3)]);
    assert_eq!(scalar("%z = cast<u64<wrap>>(a)"), [("W201", 3)]);
    // El autor dice que es a propósito.
    assert_eq!(scalar("%_z = u32.add<wrap>(a, b)"), []);
    // Puede parar el programa, y eso puede ser lo que se busca.
    assert_eq!(scalar("%z = u32.add<trap>(1:u32<trap>, 2:u32<trap>)"), []);
    assert_eq!(scalar("%z = u32.div<wrap>(a, b)"), []);
}

#[test]
fn unused_reads_may_be_a_bounds_check() {
    assert_eq!(lints("fn f<R>(x: slice<R, shr, u32<wrap>>, i: u64<wrap>) -> (r: u64<wrap>) {\n  %v = u32.add<wrap>(x[i], 1:u32<wrap>)\n  return (i)\n}\n"), []);
}

#[test]
fn a_use_inside_a_nested_region_counts() {
    assert_eq!(
        lints("fn f(a: u64<wrap>, c: bool) -> (r: u64<wrap>) {\n  %z = u64.add<wrap>(a, 1:u64<wrap>)\n  (%v) = gamma(c, then = {\n    yield (%z)\n  }, else = {\n    yield (a)\n  })\n  return (%v)\n}\n"),
        []
    );
}

#[test]
fn discarding_the_error_of_io_is_on_purpose() {
    // Sin ese `cast`, el código de error no se usaría y sería E601.
    let close = |l: &str| format!("fn f(d: i32<wrap>, w: st<world>) -> (w': st<world>) {{\n  (%e, %w1) = io.close(d, w)\n{l}  return (%w1)\n}}\n");
    assert_eq!(lints(&close("  %v = cast<u64<wrap>>(%e)\n")), []);
    assert_eq!(lints(&close("  %v = cast<u64<wrap>>(%e)\n  %k = cast<i32<wrap>>(d)\n")), [("W201", 5)]);
}

#[test]
fn casts_with_names_repeated_in_two_branches_end() {
    // `%p` sale de `%q` en una rama y al revés en la otra: buscar el origen no puede dar vueltas.
    let src = "fn f(a: u64<wrap>, c: bool) -> (r: u64<wrap>) {\n  (%v) = gamma(c, then = {\n    %q = cast<u64<wrap>>(a)\n    %p = cast<u64<wrap>>(%q)\n    yield (a)\n  }, else = {\n    %p = cast<u64<wrap>>(a)\n    %q = cast<u64<wrap>>(%p)\n    yield (a)\n  })\n  return (%v)\n}\n";
    // Los usos se cuentan por nombre en toda la función: como los dos se usan en alguna rama, calla.
    assert_eq!(lints(src), []);
    let src = src.replace("yield (a)\n  }, else", "%k = cast<u32<wrap>>(%p)\n    yield (a)\n  }, else");
    assert_eq!(lints(&src), [("W201", 6)]);
}

#[test]
fn equal_operands() {
    let used = |e: &str| lints(&format!("fn f(a: u32<wrap>, b: u32<wrap>, c: bool) -> (r: u32<wrap>) {{\n  %z = {e}\n  return (%z)\n}}\n"));
    assert_eq!(used("u32.sub<wrap>(a, a)"), [("W202", 3)]);
    assert_eq!(used("u32.min(b, b)"), [("W202", 3)]);
    assert_eq!(used("select(c, a, a)"), [("W202", 3)]);
    assert_eq!(used("u32.sub<wrap>(a, b)"), []);
    // Doblar o elevar al cuadrado no es un error.
    assert_eq!(used("u32.add<wrap>(a, a)"), []);
    assert_eq!(used("u32.mul<wrap>(a, a)"), []);
    // Dos literales iguales suelen salir de una plantilla.
    assert_eq!(used("u32.sub<wrap>(3:u32<wrap>, 3:u32<wrap>)"), []);
}

#[test]
fn comparing_a_float_with_itself_finds_nan() {
    assert_eq!(lints("fn f(x: f32<ieee754>) -> (r: bool) {\n  %z = f32.ne(x, x)\n  return (%z)\n}\n"), []);
}

fn theta(acc: &str, elem: &str, y: &str) -> Vec<(&'static str, usize)> {
    lints(&format!(
        "fn f<R, Q>(x: slice<R, shr, {elem}>, y: slice<Q, mut, {elem}>, s: st<R>, t: st<Q>) -> (r: {acc}, s': st<R>, t': st<Q>)\nwhere disjoint(R, Q), len(x) == len(y)\n{{\n  (%m, %a, %b) = theta_seq<R, Q>(in = (x, s), out = (y, t), init = 0:{acc}) |%i, %acc, %v| {{\n    yield {y}\n  }}\n  return (%m, %a, %b)\n}}\n"
    ))
}

#[test]
fn positional_yield_of_two_equal_types() {
    assert_eq!(theta("u32<wrap>", "u32<wrap>", "(%v, %acc)"), [("W203", 5)]);
    assert_eq!(theta("u32<wrap>", "u32<wrap>", "(write_out = %v, next_acc = %acc)"), []);
    // Con tipos distintos, cambiarlos de sitio ya es E104.
    assert_eq!(theta("u64<wrap>", "u32<wrap>", "(%v, %acc)"), []);
}

#[test]
fn lints_are_not_diagnostics() {
    // `osirc run` deja su camino rápido si hay algún diagnóstico: los avisos no pueden contar.
    let m = parse_module("module t v1\nfn f(a: u32<wrap>) -> (r: u32<wrap>) {\n  %z = u32.add<wrap>(a, a)\n  return (a)\n}\n").unwrap();
    let out = verify_module(m);
    assert!(out.diagnostics.is_empty());
    assert_eq!(out.lints().len(), 1);
}
