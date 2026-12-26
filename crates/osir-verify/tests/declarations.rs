//! Declaraciones que no pueden ser correctas: nombres repetidos (`E106`), tipos que no existen
//! o no tienen representación (`E107`) y `where` que ninguna llamada cumple (`E210`).

use osir_core::parse_module;
use osir_verify::{Diagnostic, verify_module};

fn errors(src: &str) -> Vec<Diagnostic> {
    verify_module(parse_module(src).expect("parse")).diagnostics
}

#[track_caller]
fn rejects(body: &str, code: &str, line: usize, needle: &str) {
    let errs = errors(&format!("module t v1\n{body}"));
    assert!(
        errs.iter().any(|d| d.code == code && d.span.line == line && d.message.contains(needle)),
        "falta {code} en la línea {line} con {needle:?}: {errs:#?}"
    );
}

#[track_caller]
fn accepts(body: &str) {
    let errs = errors(&format!("module t v1\n{body}"));
    assert!(errs.is_empty(), "{errs:#?}");
}

const ID: &str = "(a: u32<wrap>) -> (r: u32<wrap>) {\n  return (a)\n}\n";

#[test]
fn repeated_functions() {
    rejects(&format!("fn f{ID}fn f{ID}"), "E106", 5, "`f` is already declared at line 2");
    // Una función externa ocupa el mismo símbolo.
    let ext = "foreign \"C\" fn f(a: u32<wrap>, w: st<world>) -> (u32<wrap>, st<world>)\n";
    rejects(&format!("{ext}fn f{ID}"), "E106", 3, "`f` is already declared at line 2");
    rejects(&format!("{ext}{ext}"), "E106", 3, "`f` is already declared at line 2");
    accepts(&format!("fn f{ID}fn g{ID}"));
}

#[test]
fn repeated_parameters_and_regions() {
    rejects("fn f(a: u32<wrap>, a: u32<wrap>) -> (r: u32<wrap>) {\n  return (a)\n}\n", "E106", 2, "parameter `a`");
    rejects("fn f<R, R>(x: slice<R, shr, u8<wrap>>) -> (r: u64<wrap>) {\n  %n = slice.len(x)\n  return (%n)\n}\n", "E106", 2, "region parameter `R`");
}

#[test]
fn repeated_types() {
    let a = "type A = record<layout_free> { x: u32<wrap> }\n";
    rejects(&format!("{a}type A = record<layout_free> {{ y: u8<wrap> }}\n"), "E106", 3, "`A` is already declared at line 2");
    rejects("type A = record<layout_free> { x: u32<wrap>, x: u32<wrap> }\n", "E106", 2, "field `x`");
    // La misma declaración en dos ficheros que se juntan es el mismo tipo.
    accepts(&format!("{a}{a}"));
}

#[test]
fn types_without_a_representation() {
    rejects("type A = record<layout_free> { x: u32<wrap>, y: A }\n", "E107", 2, "contain itself");
    rejects("type A = record<layout_free> { y: B }\ntype B = record<layout_free> { x: A }\n", "E107", 2, "contain itself");
    rejects("type A = record<layout_free> { y: B }\ntype B = record<layout_free> { x: A }\n", "E107", 3, "contain itself");
    rejects("type A = record<layout_free> { x: Nada }\n", "E107", 2, "undeclared type `Nada`");
    rejects("fn f(a: Nada) -> (r: u32<wrap>) {\n  return (0:u32<wrap>)\n}\n", "E107", 2, "undeclared type `Nada`");
    rejects("fn f<R>(a: slice<R, shr, Nada>) -> (r: u64<wrap>) {\n  %n = slice.len(a)\n  return (%n)\n}\n", "E107", 2, "undeclared type `Nada`");
    accepts("type A = record<layout_free> { y: B, z: B }\ntype B = record<layout_free> { x: u32<wrap> }\n");
}

#[test]
fn allocation_of_an_undeclared_type() {
    rejects(
        "fn f() -> (r: u64<wrap>) {\n  (%b, %s) = region.alloc<T>(4:u64<wrap>, Nada)\n  %n = slice.len(%b)\n  return (%n)\n}\n",
        "E107", 3, "undeclared type `Nada`",
    );
}

#[test]
fn slice_index_of_128_bits() {
    let f = |w: &str| {
        format!("fn f<R>(x: slice<R, shr, u32<wrap>>, i: u{w}<wrap>) -> (r: u32<wrap>) {{\n  %v = u32.add<wrap>(x[i], 1:u32<wrap>)\n  return (%v)\n}}\n")
    };
    rejects(&f("128"), "E107", 3, "`u128<wrap>`");
    accepts(&f("64"));
    accepts(&f("8"));
}

fn where_clauses(clauses: &str) -> Vec<Diagnostic> {
    errors(&format!(
        "module t v1\nfn f<R, Q, S>(x: slice<R, shr, u8<wrap>>, y: slice<Q, shr, u8<wrap>>, z: slice<S, shr, u8<wrap>>) -> (r: u64<wrap>)\nwhere {clauses}\n{{\n  %n = slice.len(x)\n  return (%n)\n}}\n"
    ))
}

#[test]
fn contradictory_regions() {
    for bad in ["disjoint(R, R)", "subregion(R, Q), disjoint(R, Q)", "subregion(R, Q), subregion(R, S), disjoint(Q, S)"] {
        let errs = where_clauses(bad);
        assert!(errs.iter().any(|d| d.code == "E210"), "{bad}: {errs:#?}");
    }
    for good in ["disjoint(R, Q), disjoint(Q, R)", "subregion(R, Q), disjoint(Q, S)", "subregion(R, Q), subregion(S, Q), disjoint(R, S)"] {
        let errs = where_clauses(good);
        assert!(errs.is_empty(), "{good}: {errs:#?}");
    }
}

/// Un error solo vale si es seguro: en condiciones al azar, `E210` sale justo cuando ninguna
/// combinación de longitudes pequeñas las cumple.
#[test]
fn contradictory_lengths_match_brute_force() {
    let mut seed = 20_261_224u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    type Test = (usize, usize, Option<usize>, u64);
    let ops = ["==", "!=", "<", "<=", ">", ">="];
    let holds = |(l, op, r, k): &Test, v: &[u64; 3]| {
        let (a, b) = (v[*l], r.map_or(*k, |r| v[r]));
        [a == b, a != b, a < b, a <= b, a > b, a >= b][*op]
    };
    let (mut impossible, mut possible) = (0, 0);
    for _ in 0..3000 {
        let tests: Vec<Test> = (0..1 + next(5))
            .map(|_| {
                let l = next(3) as usize;
                // Con un literal o con la longitud de otro slice.
                let r = (next(2) == 0).then(|| (l + 1 + next(2) as usize) % 3);
                (l, next(6) as usize, r, next(5))
            })
            .collect();
        let text: Vec<String> = tests
            .iter()
            .map(|(l, op, r, k)| {
                let name = |i: usize| format!("len({})", ["x", "y", "z"][i]);
                format!("{} {} {}", name(*l), ops[*op], r.map_or(k.to_string(), name))
            })
            .collect();
        // Con literales menores que 5, si hay solución la hay con longitudes de hasta 12.
        let satisfiable = (0..13u64.pow(3)).any(|i| {
            let v = [i % 13, i / 13 % 13, i / 169];
            tests.iter().all(|t| holds(t, &v))
        });
        let found = where_clauses(&text.join(", ")).iter().any(|d| d.code == "E210");
        assert!(!(found && satisfiable), "falsa alarma: {text:?}");
        if satisfiable {
            possible += 1;
        } else if found {
            impossible += 1;
        } else {
            // Lo que no se ve necesita combinar desigualdades `!=`, y solo eso.
            assert!(tests.iter().any(|t| t.1 == 1), "sin detectar: {text:?}");
        }
    }
    assert!(impossible > 300 && possible > 300, "{impossible} imposibles, {possible} posibles");
}
