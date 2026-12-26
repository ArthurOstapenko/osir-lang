//! Cross-product tests for v1. The keyword inventory alone cannot check
//! token boundaries, option permutations or implication at a call site.
use osir_core::{Module, parse_module, print_module};
use osir_eval::{Value, eval_function};
use osir_verify::{Severity, verify_module};
use std::collections::HashMap;

fn checked(src: &str) -> Module {
    let v = verify_module(parse_module(src).unwrap());
    assert!(!v.has_errors(), "{src}\n{:?}", v.diagnostics);
    v.module
}

fn rejects(src: &str, code: &str) {
    let v = verify_module(parse_module(src).unwrap());
    assert!(
        v.diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error && d.code == code),
        "{src}\n{:?}",
        v.diagnostics
    );
}

#[test]
fn projections_include_parameters_nested_indices_and_tuple_boundaries() {
    let src = r#"module test.fields v1
type Point = record<repr_c> { x: f32<ieee754> }
type Pair = record<repr_c> { p: Point }
fn read(a: Pair) -> (f32<ieee754>) {
  %p = a.p
  %x = %p.x
  %y = a.p.x
  (%u, %v) = gamma(true, then = { yield (%x, %y) }, else = { yield (%y, %x) })
  %t = f32.add<ieee754>(%u, %v)
  %r = f32.add(%t, a.p.x)
  return (%r)
}"#;
    let m = checked(src);
    let point = Value::Record(HashMap::from([("x".into(), Value::F32(2.0))]));
    let pair = Value::Record(HashMap::from([("p".into(), point)]));
    let args = HashMap::from([("a".into(), pair)]);
    let result = eval_function(&m, "read", args, false).unwrap();
    assert!(matches!(result.returns[0], Value::F32(6.0)));
    checked(&print_module(&m));
    let example = include_str!("../../../examples/grammar_v1.osir");
    checked(&print_module(&checked(example)));
    assert!(parse_module(&example.replace("].first.x", "]")).is_err());
    assert!(verify_module(parse_module(&src.replace("%p.x", "%p.missing")).unwrap()).has_errors());
}

#[test]
fn predicate_annotations_canonicalize_and_preserve_ieee_tests() {
    for width in ["f16", "f32", "f64"] {
        for test in ["is_nan", "is_inf", "is_finite"] {
            let src=format!("module test.pred v1
fn f(x: {width}<ieee754>) -> (bool) {{
  %ok = contract<guarded>(pred = {width}.{test}(x), fast = {{ yield true }}, fallback = {{ yield false }})
  return (%ok)
}}");
            let annotated = src.replace(&format!("{test}("), &format!("{test}<ieee754>("));
            let m = checked(&annotated);
            assert_eq!(print_module(&m), print_module(&checked(&src)));
            checked(&print_module(&m));
            for bad in ["wrap", "approx(eps=0.1)", "reassoc(ulp=2)"] {
                assert!(
                    parse_module(
                        &annotated.replace(&format!("{test}<ieee754>"), &format!("{test}<{bad}>"))
                    )
                    .is_err()
                );
            }
            for n in [-0.0f32, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let x = match width {
                    "f16" => Value::F16(osir_core::half::f16_from_f64(n as f64)),
                    "f32" => Value::F32(n),
                    _ => Value::F64(n as f64),
                };
                let expected = match test {
                    "is_nan" => n.is_nan(),
                    "is_inf" => n.is_infinite(),
                    _ => n.is_finite(),
                };
                let value =
                    eval_function(&m, "f", HashMap::from([("x".into(), x)]), false).unwrap();
                assert_eq!(value.returns[0].as_bool(), expected, "{width}.{test}({n})");
            }
        }
    }
}

#[test]
fn streaming_order_and_endpoint_matrix() {
    // Expand the finite stream subgrammar itself. Its terminal strings
    // have no spaces, and a single representative size suffices for order.
    fn expand(rules: &HashMap<&str, &str>, symbol: &str, depth: u8) -> Vec<String> {
        assert!(depth < 8, "cycle in stream grammar");
        if symbol == "uint" {
            return vec!["16".into()];
        }
        if symbol.starts_with('"') {
            return vec![symbol.trim_matches('"').into()];
        }
        let mut choices = Vec::new();
        for arm in rules[symbol].split('|') {
            let mut rows = vec![String::new()];
            for token in arm.split_whitespace().filter(|s| *s != ",") {
                let ends = expand(rules, token, depth + 1);
                rows = rows
                    .iter()
                    .flat_map(|start| ends.iter().map(move |end| format!("{start}{end}")))
                    .collect();
            }
            choices.extend(rows);
        }
        choices
    }
    let grammar = include_str!("../../../spec/grammar.ebnf");
    let start = grammar
        .lines()
        .find(|line| line.starts_with("stream_options"))
        .unwrap();
    let start = grammar.find(start).unwrap();
    let rules = grammar[start..]
        .split(';')
        .filter_map(|s| s.split_once('='))
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect();
    let mut declared = expand(&rules, "stream_options", 0);
    assert_eq!(declared.len(), 31);
    // All nonempty subsets and permutations, plus one repeated option.
    fn walk(options: &[&str], order: &mut Vec<usize>, declared: &mut Vec<String>) -> usize {
        let mut valid = 0;
        if !order.is_empty() {
            let ok = order.contains(&0)
                && order.contains(&1) == order.contains(&4)
                && order.contains(&2) == (order.contains(&3) || order.contains(&4))
                && !(order.contains(&3) && order.contains(&4));
            let body = order
                .iter()
                .map(|&i| options[i])
                .collect::<Vec<_>>()
                .join(" ");
            let src = format!("module test.order v1 schedule s {{ {body} }}");
            assert_eq!(parse_module(&src).is_ok(), ok, "{src}");
            if ok {
                valid += 1;
                let found = declared
                    .iter()
                    .position(|v| *v == body.replace(' ', ""))
                    .expect("missing order in EBNF");
                declared.swap_remove(found);
                for &i in order.iter() {
                    let duplicate = format!(
                        "module test.order v1 schedule s {{ {body} {} }}",
                        options[i]
                    );
                    assert!(parse_module(&duplicate).is_err(), "{duplicate}");
                }
            }
        }
        for i in 0..options.len() {
            if !order.contains(&i) {
                order.push(i);
                valid += walk(options, order, declared);
                order.pop();
            }
        }
        valid
    }
    let options = [
        "stream(input,16)",
        "double_buffer(input)",
        "double_buffer(output)",
        "pipeline(compute,write)",
        "pipeline(read,compute,write)",
    ];
    assert_eq!(walk(&options, &mut Vec::new(), &mut declared), 1 + 6 + 24);
    assert!(declared.is_empty());
}

fn call(required: &str, given: &str) -> String {
    let clause = if given.is_empty() {
        String::new()
    } else {
        format!("where {given}")
    };
    format!("module test.call v1
fn inner<A,B>(x:slice<A,shr,u8<wrap>>,y:slice<B,shr,u8<wrap>>) -> (u64<wrap>)
where {required} {{ %n = slice.len(x) return (%n) }}
fn outer<P,Q,M>(a:slice<P,shr,u8<wrap>>,b:slice<Q,shr,u8<wrap>>,c:slice<M,shr,u8<wrap>>) -> (u64<wrap>)
{clause} {{ %r = call inner<P,Q>(a,b) return (%r) }}")
}

#[test]
fn calls_require_subregion_proofs_after_substitution() {
    let required = "subregion(A,B)";
    checked(&call(required, "subregion(P,M), subregion(M,Q)"));
    checked(&call(required, "").replace("inner<P,Q>(a,b)", "inner<P,P>(a,a)"));
    for given in [
        "",
        "subregion(Q,P)",
        "disjoint(P,Q)",
        "subregion(P,M), subregion(M,P)",
    ] {
        rejects(&call(required, given), "E209");
    }
    rejects(&call(required, "subregion(P,Mystery)"), "E104");
    let split = r#"module test.split v1
fn part<U,V>(x:slice<U,mut,u8<wrap>>,s:st<U>)->(st<U>)
where subregion(U,V) { return (s) }
fn run<R>(x:slice<R,mut,u8<wrap>>,s:st<R>)->(st<R>) {
  (%a,%b,%sa,%sb) = region.split<R -> A,B>(x,0:u64<wrap>,s)
  %s1 = call part<A,R>(%a,%sa)
  %s2 = region.join<A,B -> R>(%s1,%sb)
  return (%s2)
}"#;
    checked(split);
    rejects(&split.replace("part<A,R>", "part<A,B>"), "E209");
}

#[test]
fn comparison_matrix_checks_implication_in_both_directions() {
    // A bit for each possible ordering (<, =, >).
    let ops = [
        ("<", 1),
        ("==", 2),
        ("<=", 3),
        (">", 4),
        ("!=", 5),
        (">=", 6),
    ];
    for (want, mask) in ops {
        for (given, bits) in ops {
            for (lhs, rhs, premise) in [
                ("len(x)", "len(y)", format!("len(a) {given} len(b)")),
                ("len(y)", "len(x)", format!("len(b) {given} len(a)")),
                ("len(x)", "8", format!("len(a) {given} 8")),
            ] {
                let src = call(&format!("{lhs} {want} {rhs}"), &premise);
                if bits & mask == bits {
                    checked(&src);
                } else {
                    rejects(&src, "E204");
                }
            }
        }
    }
}

#[test]
fn lengths_follow_aliases_transitivity_and_unsigned_bounds() {
    for (need, have) in [
        ("len(x) < len(y)", "len(b) >= len(c), len(c) > len(a)"),
        ("len(x) == len(y)", "len(a) == 42, len(b) == 42"),
        ("len(x) > 7", "len(a) >= 8"),
        ("len(x) >= 8", "len(a) > 7"),
        ("len(x) < len(y)", "len(a) <= len(b), len(b) != len(a)"),
        ("len(x) != 8", "len(a) == len(c), len(c) != 8"),
        ("len(x) >= 0", ""),
        ("len(x) <= 18446744073709551615", ""),
    ] {
        checked(&call(need, have));
    }
    for (need, have) in [
        ("len(x) < 0", ""),
        ("len(x) > 18446744073709551615", ""),
        ("len(x) != 0", "len(a) >= 0"),
        ("len(x) == 8", "len(b) == 8"),
        ("len(x) < len(y)", "len(a) != len(b)"),
        ("len(x) == len(y)", "len(b) >= len(a)"),
    ] {
        rejects(&call(need, have), "E204");
    }
    rejects(&call("len(x) == len(y)", "len(a) == len(missing)"), "E104");
}

#[test]
fn lengths_of_local_allocations_are_proven_without_trusting_unknown_values() {
    let source = r#"module test.alloc v1
fn require<R>(x: slice<R, mut, u8<wrap>>, s: st<R>) -> (st<R>)
where len(x) == 8 { return (s) }
fn allocate(n: u64<wrap>, w: st<world>) -> (st<world>) {
  %size = 8:u64<wrap>
  (%buf, %s) = region.alloc<T>(%size, u8<wrap>)
  %s1 = call require<T>(%buf, %s)
  %w1 = region.escape(T -> world, %s1, w)
  return (%w1)
}"#;
    checked(source);
    checked(&source.replace("(%size,", "(8:u64<wrap>,"));
    rejects(&source.replace("(%size,", "(n,"), "E204");
    rejects(&source.replace("8:u64", "9:u64"), "E204");
}

#[test]
fn record_arguments_match_generated_bindings_and_native_calls() {
    use osir_bindings::{RustOptions, emit_c_header, emit_java_ffm, emit_rust};
    use osir_plan::{PlanOptions, plan_module};
    use std::{fs, process::Command};

    let src = include_str!("../../../examples/grammar_v1.osir").to_owned()
        + r#"
fn collision(pair: Pair, pair_field0: f32<ieee754>) -> (f32<ieee754>) {
  %y = call span_y(pair)
  %v = f32.add<ieee754>(%y, pair_field0)
  return (%v)
}"#;
    let m = checked(&src);
    let plan = plan_module(&m, PlanOptions::default());
    let ir = osir_llvm::emit_llvm_ir(&m, &plan).unwrap();
    let header = emit_c_header(&m, &plan);
    assert!(header.contains(
        "float span_y(float pair_field0, float pair_field1, float pair_field2, float pair_field3)"
    ));
    assert!(emit_java_ffm(&m, &plan, "Fields").contains("float pair_field3"));
    assert!(emit_rust(&m, &plan, "Fields", &RustOptions::default()).contains("pair_field3: f32"));

    // The full record must still be available at a call through a layout_free slice.
    let flexible = checked(&src.replace("repr_c", "layout_free"));
    osir_llvm::emit_llvm_ir(&flexible, &plan_module(&flexible, PlanOptions::default())).unwrap();

    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    fs::write(d.join("pair.ll"), ir).unwrap();
    fs::write(d.join("pair.h"), header).unwrap();
    fs::write(
        d.join("test.c"),
        r#"
#include "pair.h"
#include <math.h>
int main(void) {
    Pair p = {{-0.0f,2.0f},{19.0f,7.0f}};
    if (!signbit(sample(&p,1))) return 1;
    p.first.x = NAN;
    if (sample(&p,1) != 0.0f) return 2;
    if (span_y(0,2,19,7) != 5 || first_span_y(&p,1) != 5) return 3;
    return collision(0,2,19,7,10) != 15;
}"#,
    )
    .unwrap();
    let out = Command::new("clang")
        .current_dir(d)
        .args([
            "-O2",
            "-Wno-override-module",
            "test.c",
            "pair.ll",
            "-o",
            "check",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(Command::new(d.join("check")).status().unwrap().success());
}
