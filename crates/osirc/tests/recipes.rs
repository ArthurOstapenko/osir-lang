use osir_core::{parse_module, parser::parse_with_recipes, print_module};
use osir_eval::{Value, eval_function};
use osir_llvm::emit_llvm_ir;
use osir_plan::{PlanOptions, plan_module};
use osir_verify::verify_module;

const DEMO: &str = include_str!("../../../examples/recipes.osir");
const LIB: &str = include_str!("../../../lib/optim/attention.osirlib");

#[test]
fn shared_schedule_and_canonical_core() {
    let v = verify_module(parse_module(DEMO).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    assert!(
        v.module
            .row_demand
            .join("\n")
            .contains("eliminated 2 graph operations")
    );
    let core = print_module(&v.module);
    let read = verify_module(parse_module(&core).unwrap());
    assert!(!read.has_errors(), "{:?}", read.diagnostics);
    assert_eq!(print_module(&read.module), core);
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(8));
    let run = plan.functions.iter().find(|f| f.fn_name == "run").unwrap();
    assert_eq!(run.gemm_block, [32, 128, 4]);
    assert_eq!(run.cpu_threads, 4);
    assert_eq!(v.module.schedules["batch_dot_f32"].widths, [1, 4, 8]);
    assert!(v.module.find_function("project_prepare").is_some());
    let dot = plan
        .functions
        .iter()
        .find(|f| f.fn_name == "batch_dot_f32")
        .unwrap();
    assert_eq!(dot.cpu_threads, 2);
}

#[test]
fn partial_block_and_row_states() {
    let m = parse_module(DEMO).unwrap();
    for n in [1, 31, 32, 33, 65] {
        let x = Value::Slice((1..=n).map(|i| Value::F32(i as f32)).collect());
        let res = eval_function(&m, "average", [("x".into(), x)].into(), false).unwrap();
        assert_eq!(res.returns[0], Value::F32((n + 1) as f32 / 2.0));
    }
    let mut args = std::collections::HashMap::new();
    args.insert(
        "x".into(),
        Value::Slice((1..=16).map(|i| Value::F32(i as f32)).collect()),
    );
    for key in ["sum", "min", "max", "squares"] {
        args.insert(key.into(), Value::Slice(vec![Value::F32(0.0); 2]));
    }
    let res = eval_function(&m, "stats", args, false).unwrap();
    for (field, expected) in [
        ("sum", [36., 100.]),
        ("squares", [204., 1292.]),
        ("max", [8., 16.]),
        ("min", [1., 9.]),
    ] {
        assert_eq!(res.out_slices[field], expected.map(Value::F32));
    }
}

#[test]
fn rewrites_preserve_results_and_weight_parameters() {
    let program = "module g v1
        rewrite clean = relu(relu(x)) -> relu(x)
        schedule fast { rewrite(clean) reuse(common) }
        tensor project = contract_tensor(specialize(2,2), f32)
        pipeline run using fast = graph(2) {
            a = project(x) b = project(x) c = relu(a) d = relu(c)
            e = relu(a) f = add(d,e) g = add(b,f) output(g)
        }";
    for src in [program.to_string(), program.replace("using fast", "")] {
        let v = verify_module(parse_module(&src).unwrap());
        assert!(!v.has_errors(), "{:?}", v.diagnostics);
        let arr = |x: &[f32]| Value::Slice(x.iter().copied().map(Value::F32).collect());
        let res = eval_function(
            &v.module,
            "run",
            [
                ("x".into(), arr(&[-1., 2.])),
                ("w1".into(), arr(&[1., 0., 0., 1.])),
                ("w2".into(), arr(&[2., 0., 0., 2.])),
                ("y".into(), arr(&[0., 0.])),
            ]
            .into(),
            false,
        )
        .unwrap();
        assert_eq!(res.out_slices["y"], [Value::F32(-2.), Value::F32(8.)]);
    }
}

#[test]
fn vector_tiles_share_the_guard_and_keep_the_core_fallback() {
    let lib = include_str!("../../../lib/optim/attention_vector.osirlib");
    let src = "module attention v1
        specialize a = disentangled_vector(1,16,16)
        specialize b = disentangled_vector(3,48,128)
        specialize odd = disentangled_vector(2,17,64)";
    let v = verify_module(parse_with_recipes(src, lib).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    for threads in [1, 4] {
        let mut plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(threads));
        let ll = emit_llvm_ir(&v.module, &plan).unwrap();
        assert_eq!(plan.to_yaml().matches("relative_attention: vector_6x16").count(), 2);
        assert!(plan.to_yaml().contains("relative_attention: core"));
        for name in ["a", "b"] {
            assert!(ll.contains(&format!("call void @{name}.reference(")));
            assert!(ll.contains(&format!("define internal void @{name}.heads(")));
            assert!(ll.contains(&format!("call float @{name}_exp(float %dx)")));
        }
        assert!(ll.contains(&format!("i64 3,i64 {threads},i64 1,ptr @b.heads")));
        assert_eq!(ll.matches("define internal void @osir.gemm.mk6x16a.s1(").count(), 1);
        #[cfg(target_arch = "x86_64")]
        {
            let kernel = ll.split_once("define internal void @osir.gemm.mk6x16a.s1(").unwrap().1;
            let body = kernel.split_once("\n}").unwrap().0;
            assert!(body.contains("call i64 @llvm.umin.i64(i64 5, i64 %last)"));
            assert!(!body.contains("switch i32"));
            assert!(ll.contains("store [96 x float] zeroinitializer, ptr %tmp"));
        }
        assert!(!ll.contains("@odd.heads("));
        assert!(!ll.contains('$'));
        assert!(!ll.contains("llvm.aarch64.sme"));
        for f in &mut plan.functions {
            f.auto_gemm = false;
        }
        assert!(!emit_llvm_ir(&v.module, &plan).unwrap().contains(".heads("));
    }
    for bad in ["tile(6,32,64)", "tile(6,16,64) interleave(softmax,4)", "tile(32,16,64)"] {
        assert!(parse_with_recipes(src, &lib.replace("tile(6,16,64)", bad)).is_err());
    }
}

#[test]
fn portable_reference_and_guarded_tiles() {
    let src = "module reuse v1 specialize tiny = disentangled(2,32,64)
        schedule multi { tile(32,32,64) rewrite(fuse) interleave(softmax,4) }
        pipeline overlap using multi = relative_attention(2,32,64)
        specialize other = disentangled(3,64,256)
        specialize unsupported = disentangled(2,24,64)";
    let v = verify_module(parse_with_recipes(src, LIB).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    let mut plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    let scalar = emit_llvm_ir(&v.module, &plan).unwrap();
    assert!(!scalar.contains("@osir.tile.pack"));
    assert!(!plan.to_yaml().contains("relative_attention_overlap"));
    for f in &mut plan.functions {
        f.gemm_sme = true;
    }
    let ir = emit_llvm_ir(&v.module, &plan).unwrap();
    assert_eq!(
        ir.matches("define internal void @osir.tile.pack(").count(),
        1
    );
    for name in ["tiny", "other"] {
        assert!(ir.contains(&format!("call void @{name}.reference(")));
        assert!(ir.contains(&format!("define internal void @{name}.heads(")));
    }
    assert_eq!(
        ir.matches("define internal <4 x float> @osir.tile.exp(")
            .count(),
        1
    );
    assert!(ir.contains("call float @osir.tile.normalize.u4("));
    assert!(ir.contains("call float @osir.tile.normalize("));
    assert_eq!(
        plan.to_yaml()
            .matches("relative_attention_overlap: previous_row_softmax")
            .count(),
        1
    );
    let heads = |name: &str| {
        ir.split_once(&format!("define internal void @{name}.heads("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0
    };
    let overlap = heads("overlap");
    assert!(overlap.contains("@osir.tile.normalize.u4.step("));
    assert!(overlap.contains("@overlap.bias.step("));
    assert!(overlap.contains("@osir.tile.normalize.u4.tail("));
    assert!(overlap.contains("!llvm.loop !204"));
    assert!(!heads("tiny").contains(".step("));
    assert!(heads("tiny").contains("call float @osir.tile.normalize("));
    assert!(ir.contains("!\"llvm.loop.unroll.count\", i32 4"));
    for k in [0, 1, 3, 9] {
        assert!(
            parse_with_recipes(&src.replace("softmax,4", &format!("softmax,{k}")), LIB).is_err()
        );
    }
    assert!(parse_with_recipes(&src.replace("rewrite(fuse)", ""), LIB).is_err());
    assert!(!ir.contains("@unsupported.heads("));
    assert!(!ir.contains('$'));
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("tiles.ll");
    std::fs::write(&file, ir).unwrap();
    let output = std::process::Command::new("clang")
        .args([
            "-x",
            "ir",
            "-march=armv9-a+sme",
            "-S",
            "-emit-llvm",
            "-o",
            "-",
        ])
        .arg(&file)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn rejected_recipes() {
    for s in [
        "schedule p { tile(32,33,64) }",
        "schedule p { parallel(0) }",
        "schedule p { autotune(2) }",
        "schedule p { reuse(unknown) }",
        "schedule p { materialize(full) materialize(tile) }",
        "layout p = panels(3)",
        "reduce_state m = (sum,sum)",
        "rewrite r = relu(relu(x)) -> relu(y)",
        "rewrite r = relu(x) -> x",
        "optimize missing using stream",
        "specialize a = disentangled(2,32,33)",
        "specialize a = disentangled(2,32)",
        "specialize a = disentangled(0,32,64)",
        "template a(K,K) { tensor result = graph(K) {} }",
        "pipeline a using stream = graph(1) { z = relu(x) output(z) }",
    ] {
        assert!(
            parse_with_recipes(&format!("module bad v1 {s}"), LIB).is_err(),
            "{s}"
        );
    }
}

#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn cache_invalidates_same_pointer_and_bypasses_oversized_inputs() {
    use std::{fs, process::Command};
    let d = tempfile::tempdir().unwrap();
    let v = verify_module(parse_module(DEMO).unwrap());
    assert!(!v.has_errors());
    let ir = emit_llvm_ir(&v.module, &plan_module(&v.module, PlanOptions::default())).unwrap();
    assert!(ir.contains("@cached.equal"));
    fs::write(d.path().join("m.ll"), ir).unwrap();
    fs::write(
        d.path().join("test.c"),
        r#"
#include <assert.h>
#include <stdint.h>
extern void cached(float*,int64_t,float*,int64_t,float*,int64_t);
extern float average(float*,int64_t);
int main(void) {
    float x[66]={1,2}, w[]={1,0,0,1}, y[66]={0};
    for (int i=0;i<3;i++) {
        y[0]=y[1]=-1;
        cached(x,2,w,4,y,2);
        assert(y[0]==1 && y[1]==2);
    }
    w[0]=5;
    cached(x,2,w,4,y,2);
    assert(y[0]==5);
    x[0]=3;
    cached(x,2,w,4,y,2);
    assert(y[0]==15);
    x[65]=4;
    cached(x,66,w,4,y,66);
    assert(y[65]==4 && y[0]==15);
    for (int i=0;i<66;i++) x[i]=i;
    assert(average(x,66)==32.5f);
}
"#,
    )
    .unwrap();
    let rt = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime/osir_rt.c");
    let build = Command::new("clang")
        .current_dir(d.path())
        .args(["-O2", "m.ll", "test.c"])
        .arg(rt)
        .args(["-lm", "-pthread", "-o", "run"])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(
        Command::new(d.path().join("run"))
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn stages_expand_once_per_argument_before_demand_and_selective_rewrites() {
    let lib = "
        rewrite clean = relu(relu(v)) -> relu(v)
        rewrite same = share(relu, softmax)
        schedule fast { rewrite(clean, same) }
        stage twice(u) = add(u,u)
        stage branch(u,v) = add(twice(relu(relu(u))),relu(v))";
    let src = "module g v1
        tensor proj = contract_tensor(specialize(2,2), f32)
        pipeline run using fast = graph(2) {
            a = proj(x)
            b = branch(a,a)
            c = twice(proj(b))
            d = add(add(c,c),add(c,c))
            gather(d,rows) require_selected(a)
        }";
    let m = parse_with_recipes(src, lib).unwrap();
    let report = m.row_demand.join("\n");
    assert!(report.contains("eliminated 2 graph operations"), "{report}");
    assert_eq!(report.matches("[proj]").count(), 2);
    let flat = parse_module(
        "module g v1
        tensor proj = contract_tensor(specialize(2,2), f32)
        pipeline run = graph(2) {
            a = proj(x) r = relu(a) t = add(r,r) b = add(t,r)
            p = proj(b) c = add(p,p) l = add(c,c) h = add(c,c)
            d = add(l,h) gather(d,rows)
        }",
    )
    .unwrap();
    assert_eq!(print_module(&m), print_module(&flat));
    assert!(!verify_module(m).has_errors());
}

#[test]
fn stage_boundaries_preserve_attention_demand() {
    let src = "module g v1
        stage attend(q,kv) = attention(q,kv,kv)
        pipeline run = graph(8) {
            a = gelu(x) k = relu(x) z = attend(a,k)
            gather(z,rows) require_selected(a)
        }";
    let m = parse_module(src).unwrap();
    assert!(
        m.row_demand
            .join("\n")
            .contains("Q=selected, K=full, V=full")
    );
    assert!(parse_module(&src.replace("selected(a)", "selected(k)")).is_err());
}

#[test]
fn reject_unsafe_or_unbounded_compositions() {
    for decl in [
        "stage f(a) = relu(a) tensor relu = contract_tensor(specialize(2,2), f32)
         pipeline run = graph(2) { z = f(x) output(z) }",
        "stage selfref(a) = selfref(a)",
        "stage add(a) = gelu(a)",
        "stage f(a,a) = add(a,a)",
        "stage f(a,b) = gelu(a)",
        "stage f(a) = add(a,x)",
        "stage f(a) = relu(a) pipeline p = graph(2) { z = f(x,x) output(z) }",
        "rewrite r = share(bias)",
        "rewrite r = share(layernorm)",
        "rewrite r = share(relu) schedule p { rewrite(r,missing) }",
        "schedule p { autotune(threads(0)) }",
        "schedule p { autotune(parts(65)) }",
        "schedule p { autotune(widths(4),widths(1)) }",
        "schedule p { autotune(threads(1,1)) }",
    ] {
        assert!(
            parse_module(&format!("module bad v1 {decl}")).is_err(),
            "{decl}"
        );
    }
    let mut src = String::from("module huge v1 stage f0(x) = relu(x)");
    for i in 0..11 {
        src.push_str(&format!(" stage f{}(x) = f{i}(f{i}(x))", i + 1));
    }
    assert!(parse_module(&src).unwrap_err().message.contains("1024"));
}

const VERIFIED: &str = include_str!("../../../lib/optim/verified.osirlib");

#[test]
fn equations_from_a_library_reduce_to_the_hand_written_core() {
    let source = "module g v1 pipeline run using simplify_rows = graph(8) {
        a = add(softmax(x),softmax(x))
        b = add(add(gelu(x),a),gelu(x))
        c = gelu(relu(relu(b)))
        gather(c,rows)
    }";
    let m = parse_with_recipes(source, VERIFIED).unwrap();
    let report = m.row_demand.join("\n");
    for rule in ["nested_relu", "residual_gelu", "paired_softmax"] {
        assert!(
            report.contains(&format!("rewrite {rule} matched 1")),
            "{report}"
        );
    }
    assert!(report.contains("eliminated 3 graph operations"));
    let manual = parse_module(
        "module g v1 pipeline run = graph(8) {
        p = softmax(x) a = add(p,p) g = gelu(x) b = add(add(g,a),g)
        c = gelu(relu(b)) gather(c,rows)
    }",
    )
    .unwrap();
    assert_eq!(print_module(&m), print_module(&manual));
    let v = verify_module(m);
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
}

#[test]
fn proof_requires_exact_ordered_equivalence_and_a_smaller_dag() {
    for eq in [
        "add(add(x,y),z) -> add(x,add(y,z))",
        "add(relu(relu(x)),y) -> add(y,relu(x))",
        "add(softmax(x),softmax(y)) -> twice(softmax(x))",
        "add(softmax(x),softmax(x)) -> twice(softmax(z))",
        "gelu(gelu(x)) -> gelu(x)",
        "softmax(softmax(x)) -> softmax(x)",
        "attention(relu(relu(q)),k,v) -> attention(relu(q),v,k)",
        "add(bias(x),bias(x)) -> twice(bias(x))",
        "add(norm(x),norm(x)) -> twice(norm(x))",
        "relu(x) -> relu(x)",
        "relu(x) -> relu(relu(x))",
    ] {
        let src = format!("module bad v1 stage norm(a) = layernorm(a) rewrite bad = {eq}");
        assert!(parse_with_recipes(&src, VERIFIED).is_err(), "{eq}");
    }
}

#[test]
fn repeated_variables_and_external_consumers_survive_rewriting() {
    let src = "module g v1 pipeline run using simplify_rows = graph(8) {
        a = softmax(x) b = softmax(x) c = add(a,b) d = add(b,c) output(d)
    }";
    let m = parse_with_recipes(src, VERIFIED).unwrap();
    assert!(
        m.row_demand
            .join("\n")
            .contains("eliminated 0 graph operations")
    );
    let expected = parse_module(
        &src.replace(" using simplify_rows", "")
            .replace("add(a,b)", "add(a,a)"),
    )
    .unwrap();
    assert_eq!(print_module(&m), print_module(&expected));
    let different = src.replace("b = softmax(x)", "b = softmax(relu(x))");
    let other = parse_with_recipes(&different, VERIFIED).unwrap();
    assert!(
        other
            .row_demand
            .join("\n")
            .contains("paired_softmax matched 0")
    );
}

#[test]
fn rule_execution_preserves_values_and_independent_weights() {
    let src = "module g v1 tensor p = contract_tensor(specialize(2,2),f32)
        stage twice(a) = add(a,a)
        rewrite r = add(relu(x),relu(x)) -> twice(relu(x))
        schedule local { rewrite(r) }
        pipeline run using local = graph(2) {
            a = p(x) b = p(x) c = add(relu(a),relu(a))
            d = add(relu(a),relu(b)) e = add(c,d) output(e)
        }";
    let m = parse_module(src).unwrap();
    assert!(m.row_demand.join("\n").contains("rewrite r matched 1"));
    let base = parse_module(&src.replace(" using local", "")).unwrap();
    for x in [
        [-0., 0.],
        [-1., 2.],
        [1e-37, 1e20],
        [f32::NAN, f32::INFINITY],
    ] {
        let arr = |s: &[f32]| Value::Slice(s.iter().copied().map(Value::F32).collect());
        let run = |module| {
            let r = eval_function(
                module,
                "run",
                [
                    ("x".into(), arr(&x)),
                    ("w1".into(), arr(&[1., 0., 0., 1.])),
                    ("w2".into(), arr(&[2., 0., 0., 2.])),
                    ("y".into(), arr(&[0., 0.])),
                ]
                .into(),
                false,
            )
            .unwrap();
            r.out_slices["y"]
                .iter()
                .map(|v| match v {
                    Value::F32(f) => f.to_bits(),
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&m), run(&base));
    }
}

#[test]
fn forwarding_a_repeated_subterm_keeps_the_original_producer() {
    for (body, expected) in [
        (
            "a = relu(x) b = relu(a) c = add(a,b) output(c)",
            "a = relu(x) c = add(a,a) output(c)",
        ),
        ("a = relu(relu(relu(x))) output(a)", "a = relu(x) output(a)"),
    ] {
        let header = "module g v1 rewrite fold = relu(relu(t)) -> relu(t)
            schedule s { rewrite(fold) } pipeline run using s = graph(8)";
        let actual = parse_module(&format!("{header} {{ {body} }}")).unwrap();
        let manual = parse_module(&format!("{header} {{ {expected} }}")).unwrap();
        assert_eq!(print_module(&actual), print_module(&manual));
    }
}

#[test]
fn equations_skip_back_edges_and_incompatible_row_demands() {
    for source in [
        "module g v1
         stage both(u) = add(gelu(u),relu(u))
         rewrite r = add(gelu(softmax(x)),relu(softmax(x))) -> both(softmax(x))
         schedule s { rewrite(r) }
         pipeline run using s = graph(8) {
             a = softmax(x) b = relu(a) c = softmax(x) d = gelu(c)
             y = add(d,b) output(y)
         }",
        "module g v1
         stage both(u) = attention(u,u,u)
         rewrite r = attention(relu(x),relu(x),relu(x)) -> both(relu(x))
         schedule s { rewrite(r) }
         pipeline run using s = graph(8) {
             y = attention(relu(x),relu(x),relu(x)) gather(y,rows)
         }",
    ] {
        let with = parse_module(source).unwrap();
        let without = parse_module(&source.replace(" using s", "")).unwrap();
        assert!(with.row_demand.join("\n").contains("rewrite r matched 0"));
        assert_eq!(print_module(&with), print_module(&without));
    }
}

const LAWS: &str = include_str!("../../../lib/optim/laws.osirlib");

#[test]
fn law_proofs_compose_and_preserve_shared_values() {
    let source = "module g v1 pipeline run using positive_rows = graph(2) {
        a = relu(x) b = relu(gelu(x)) m = minimum(a,b)
        c = relu(m) y = maximum(c,m) output(y)
    }";
    let m = parse_with_recipes(source, LAWS).unwrap();
    assert!(m.row_demand.join("\n").contains("fold_min matched 1"));
    let manual = parse_module(
        "module g v1 pipeline run = graph(2) {
        a = relu(x) b = relu(gelu(x)) m = minimum(a,b)
        y = maximum(m,m) output(y)
    }",
    )
    .unwrap();
    assert_eq!(print_module(&m), print_module(&manual));
    assert!(!verify_module(m).has_errors());
}

#[test]
fn temporary_growth_unlocks_later_rules_and_sharing() {
    let src = "module g v1
        rewrite expand = apply(distribute_relu)
        rewrite fold = apply(once_positive)
        schedule s { rewrite(expand,fold) reuse(common) }
        pipeline run using s = graph(2) {
            a = relu(x) b = relu(gelu(x)) y = relu(minimum(a,b)) output(y)
        }";
    let m = parse_with_recipes(src, LAWS).unwrap();
    let plan = m.row_demand.join("\n");
    assert!(
        plan.contains("expand matched 1") && plan.contains("fold matched 2"),
        "{plan}"
    );
    assert!(plan.contains("eliminated 1 graph operations"));
    let bigger = parse_with_recipes(&src.replace("expand,fold", "expand"), LAWS).unwrap();
    assert!(
        bigger
            .row_demand
            .join("\n")
            .contains("added 1 graph operations")
    );
}

#[test]
fn laws_preserve_ieee_values_including_signed_zero() {
    let src = "module g v1
        law swap = maximum(a,b) -> maximum(b,a) by lattice
        rewrite r = maximum(a,b) -> maximum(b,a) by laws(swap)
        schedule s { rewrite(r,fold_sum) }
        pipeline run using s = graph(2) {
            a = minimum(x,x) b = relu(add(relu(x),relu(a)))
            y = maximum(a,b) output(y)
        }";
    let fast = parse_with_recipes(src, LAWS).unwrap();
    let plain = parse_with_recipes(&src.replace(" using s", ""), LAWS).unwrap();
    for x in [
        [-0., 0.],
        [-1., 2.],
        [f32::NEG_INFINITY, f32::INFINITY],
        [f32::NAN, f32::MAX],
        [f32::from_bits(1), -1e-37],
    ] {
        let run = |m| {
            let arr = |s: [f32; 2]| Value::Slice(s.into_iter().map(Value::F32).collect());
            let r = eval_function(
                m,
                "run",
                [("x".into(), arr(x)), ("y".into(), arr([0.; 2]))].into(),
                false,
            )
            .unwrap();
            r.out_slices["y"]
                .iter()
                .map(|v| match v {
                    Value::F32(f) => f.to_bits(),
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&fast), run(&plain));
    }
}

#[test]
fn invalid_laws_fail_even_when_unused() {
    for decl in [
        "law r = minimum(a,b) -> maximum(a,b) by lattice",
        "law r = minimum(a,maximum(a,b)) -> minimum(a,a) by lattice",
        "law r = relu(add(a,b)) -> add(a,b) by signs",
        "law r = add(add(a,b),c) -> add(a,add(b,c)) by signs",
        "law r = relu(a) -> gelu(a) by laws(once_positive)",
        "law r = relu(relu(a)) -> gelu(a) by laws(once_positive)",
        "law r = softmax(a) -> relu(a) by signs",
        "law r = relu(a) -> relu(a) by laws(r)",
        "rewrite r = apply(missing)",
        "law once_positive = relu(a) -> relu(a) by lattice",
    ] {
        assert!(
            parse_with_recipes(&format!("module bad v1 {decl}"), LAWS).is_err(),
            "{decl}"
        );
    }
}

#[test]
fn law_accepts_shared_producers_and_selected_rows() {
    let source = "module g v1
        law meet = minimum(relu(a),relu(a)) -> relu(a) by lattice
        stage normalize(a) = softmax(relu(a))
        law collapse = normalize(relu(a)) -> normalize(a) by laws(once_positive)
        rewrite compact = apply(meet)
        rewrite fold = apply(collapse)
        schedule s { rewrite(compact,fold) }
        pipeline run using s = graph(8) {
            a = relu(x) b = minimum(a,a) c = normalize(b)
            d = attention(c,x,x) gather(d,rows)
        }";
    let m = parse_with_recipes(source, LAWS).unwrap();
    let plan = m.row_demand.join("\n");
    assert!(
        plan.contains("compact matched 1")
            && plan.contains("fold matched 1")
            && plan.contains("Q=selected, K=full, V=full"),
        "{plan}"
    );
    assert!(!verify_module(m).has_errors());
}

#[test]
fn repeated_expansion_is_bounded_and_never_implicit() {
    let source = format!(
        "module g v1
        law double = relu(a) -> relu(relu(a)) by lattice
        rewrite grow = apply(double)
        schedule s {{ rewrite({}) }}
        pipeline run using s = graph(8) {{ a = relu(x) output(a) }}",
        vec!["grow"; 14].join(",")
    );
    assert!(
        parse_module(&source)
            .unwrap_err()
            .message
            .contains("graph budget")
    );
    assert!(parse_module(&source.replace(" using s", "")).is_ok());
}

#[test]
fn pointwise_graph_arithmetic_matches_scalar_core_and_fuses() {
    for (op, expr, expected) in [
        ("neg", "neg(x)", -2.0f32),
        ("abs", "abs(neg(x))", 2.),
        ("sqrt", "sqrt(x)", 2f32.sqrt()),
        ("floor", "floor(sqrt(x))", 1.),
        ("ceil", "ceil(sqrt(x))", 2.),
        ("exp", "exp(x)", 2f32.exp()),
        ("log", "log(x)", 2f32.ln()),
        ("sub", "sub(x,x)", 0.),
        ("mul", "mul(x,x)", 4.),
        ("div", "div(x,x)", 1.),
        ("rem", "rem(x,x)", 0.),
        ("pow", "pow(x,x)", 4.),
        ("fma", "fma(x,x,x)", 6.),
    ] {
        let src = format!("module m v1 pipeline run = graph(1) {{ y = {expr} output(y) }}");
        let v = verify_module(parse_module(&src).unwrap());
        assert!(!v.has_errors(), "{op}: {:?}", v.diagnostics);
        let m = v.module;
        let arr = |x| Value::Slice(vec![Value::F32(x)]);
        let result = eval_function(
            &m,
            "run",
            [("x".into(), arr(2.)), ("y".into(), arr(0.))].into(),
            false,
        )
        .unwrap();
        let Value::F32(y) = result.out_slices["y"][0] else {
            panic!()
        };
        assert_eq!(y.to_bits(), expected.to_bits(), "{op}");
        assert_eq!(print_module(&m).matches("par_for").count(), 1);
        emit_llvm_ir(&m, &plan_module(&m, PlanOptions::default())).unwrap();
    }
}

#[test]
fn sign_proof_keeps_negative_zero_and_fma_rounding() {
    let law = "law positive = relu(sqrt(abs(x))) -> sqrt(abs(x)) by signs";
    assert!(parse_module(&format!("module m v1 {law}")).is_ok());
    for decl in [
        "law bad = relu(abs(x)) -> abs(x) by signs",
        "law bad = relu(sqrt(x)) -> sqrt(x) by signs",
        "law bad = fma(x,y,z) -> add(mul(x,y),z) by signs",
        "law bad = relu(mul(x,y)) -> mul(x,y) by signs",
    ] {
        assert!(parse_module(&format!("module m v1 {decl}")).is_err());
    }
}

#[test]
fn graph_recycling_uses_two_disjoint_buffers_and_frees_each_once() {
    let source = include_str!("../../../benchmarks/tensor/buffers.osir");
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    let m = v.module;
    assert_eq!(m.schedules["recycled"].buffer_sources.len(), 3);
    for threads in [1, 4] {
        let ir = emit_llvm_ir(
            &m,
            &plan_module(&m, PlanOptions::default().with_cpu_threads(threads)),
        )
        .unwrap();
        for (name, expected) in [("plain", 5), ("recycled", 2), ("inplace", 1)] {
            let body = ir
                .split_once(&format!("define void @{name}("))
                .unwrap()
                .1
                .split_once("\n}")
                .unwrap()
                .0;
            assert_eq!(body.replace("@malloc(", "@calloc(").matches("call noalias ptr @calloc(").count(), expected);
            assert_eq!(body.matches("call void @free(").count(), expected);
        }
    }
    for bad in [
        "schedule p { reuse(buffers) reuse(buffers) }",
        "schedule p { reuse(inplace) reuse(inplace) }",
        "schedule p { reuse(buffers) } tensor t using p = contract_tensor(specialize(2,2),f32)",
    ] {
        assert!(parse_module(&format!("module m v1 {bad}")).is_err());
    }
}

#[test]
fn graph_workspace_respects_width_lifetimes_and_calibration_choices() {
    use osir_core::parser::parse_with_algorithms;
    let src = include_str!("../../../examples/reuse_auto.osir");
    let policy = parse_module(src).unwrap().schedules.remove("run").unwrap();
    assert_eq!(policy.algorithms.len(), 8);
    assert_eq!((policy.sample_width, policy.sample_rows), (8, vec![4096]));
    assert!(!policy.reuse_buffers);
    let select = |name: &str| parse_with_algorithms(src, "", &[("run".into(), name.into())].into());
    assert!(select("other").is_err());
    let compact = select("best:compact").unwrap();
    let p = &compact.schedules["run"];
    assert!(p.workspace && p.reuse_inplace && p.reuse_scalars && p.reuse);
    assert_eq!(p.scratch_limit, Some(2097152));
    let inplace = select("best:inplace").unwrap();
    assert_eq!(inplace.schedules["run"].buffer_sources.len(), 4);
    let m = select("best:retained").unwrap();
    assert_eq!(m.schedules["run"].scratch_group.len(), 2);
    assert_eq!(m.schedules["run"].buffer_sources.len(), 3);
    let ir = emit_llvm_ir(&m, &plan_module(&m, PlanOptions::default())).unwrap();
    assert_eq!(ir.matches("call ptr @osir_rt_scratch_take").count(), 1);
    assert_eq!(ir.matches("call void @osir_rt_scratch_give").count(), 1);
    assert!(!ir.contains("call noalias ptr @calloc(") && !ir.contains("call noalias ptr @malloc("));
    let graph = "module m v1
        tensor down = contract_tensor(specialize(8,4),f32)
        schedule p { reuse(buffers,1024) }
        pipeline run using p = graph(8) {
            a = add(x,x) b = mul(a,x) c = down(b) y = mul(c,c) output(y)
        }";
    assert_eq!(
        parse_module(graph).unwrap().schedules["run"]
            .buffer_sources
            .len(),
        1
    );
    let branch = graph
        .replace("reuse(buffers,1024)", "reuse(inplace)")
        .replace("c = down(b) y = mul(c,c)", "c = add(a,b) y = mul(c,x)");
    let m = parse_module(&branch).unwrap();
    let slots = &m.schedules["run"].buffer_sources;
    assert!(!slots.contains_key("%buf1"));
    assert_eq!(slots["%buf2"], "%buf0");
    // Exactly 2^26 units of work is within the calibration budget.
    assert!(
        parse_module(&graph.replace("reuse(buffers,1024)", "reuse(auto,rows(1048576))")).is_ok()
    );
    let wider = graph.replace("8,4", "8,16");
    assert!(
        parse_module(&wider).unwrap().schedules["run"]
            .buffer_sources
            .is_empty()
    );
    let shared = graph.replace("y = mul(c,c)", "d = down(a) y = mul(c,d)");
    assert!(
        !parse_module(&shared).unwrap().schedules["run"]
            .buffer_sources
            .contains_key("%buf2")
    );
    for bad in [
        src.replace("2097152", "67108865"),
        src.replace("4096", "0"),
        src.replace("4096", "1,0"),
        src.replace("4096", "1048576,1"),
        src.replace("4096", &vec!["1"; 17].join(",")),
        src.replace("add(e,x)", "attention(e,x,x)"),
        src.replace("graph(8)", "graph(4096)"),
        src.replace("reuse(auto", "parallel(2) reuse(auto"),
        graph.replace("reuse(buffers,1024)", "reuse(auto,rows(1048576,1))"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
}

#[test]
fn compiler_measures_graphs_and_emits_only_one_implementation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graph.osir");
    let src = include_str!("../../../examples/reuse_auto.osir").replace(
        "schedule best { reuse(auto, rows(4096), bytes(2097152)) }",
        "schedule a { reuse(buffers) } schedule b { reuse(buffers,65536) }
         schedule best { autotune(algorithms(a,b),rows(1,128,129,1)) }",
    );
    for invalid in [src.replace("a,b", "b,b"), src.replace("a,b", "missing")] {
        assert!(parse_module(&invalid).is_err());
    }
    std::fs::write(&path, src).unwrap();
    for baseline in [false, true] {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"));
        cmd.args(["emit-llvm", "--threads=1"]);
        if baseline {
            cmd.arg("--no-opt");
        }
        let out = cmd.arg(&path).output().unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{log}");
        assert_eq!(log.contains("finalist="), !baseline, "{log}");
        assert_eq!(log.contains("8x1+128+129+1"), !baseline, "{log}");
        let ir = String::from_utf8(out.stdout).unwrap();
        assert_eq!(ir.matches("define void @run(").count(), 1);
        assert!(!ir.contains("candidate_") && !ir.contains("@variants"));
        assert_eq!(
            ir.contains("@osir_rt_scratch_take"),
            log.contains("selected b")
        );
        let count = if log.contains("selected b") {
            0
        } else if log.contains("selected a") {
            2
        } else {
            5
        };
        assert_eq!(
            ir.replace("@malloc(", "@calloc(").matches("call noalias ptr @calloc(").count(),
            count,
            "{log}"
        );
    }
}

#[test]
fn scalar_reuse_keeps_shared_values_and_respects_boundaries() {
    let src = "module m v1
        schedule p { reuse(common) reuse(scalars) reuse(buffers,4096) }
        pipeline run using p = graph(1) {
          a = mul(x,x) b = add(a,x) c = sub(a,x)
          d = fma(a,b,c) y = maximum(neg(d),minimum(b,c)) output(y)
        }";
    let check = |src: &str| {
        let v = verify_module(parse_module(src).unwrap());
        assert!(!v.has_errors(), "{:?}", v.diagnostics);
        let m = v.module;
        let ir = emit_llvm_ir(&m, &plan_module(&m, PlanOptions::default())).unwrap();
        (m, ir)
    };
    let (m, ir) = check(src);
    let core = print_module(&m);
    assert_eq!(core.matches("par_for").count(), 1);
    assert_eq!(core.matches("f32.mul<").count(), 1);
    assert!(!ir.contains("@calloc(") && !ir.contains("@malloc(") && !ir.contains("@osir_rt_scratch_take"));
    let (compact, ir) = check(&src.replace("output(y)", "gather(y,rows)"));
    assert_eq!(print_module(&compact).matches("par_for").count(), 1);
    assert!(!ir.contains("@calloc(") && !ir.contains("@malloc(") && !ir.contains("@osir_rt_scratch_take"));
    let (base, _) = check(&src.replace(" using p", ""));
    let evaluate = |module: &osir_core::Module| {
        let input = [
            0.,
            -0.,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.3,
            -1.7,
            f32::from_bits(1),
        ];
        let x = Value::Slice(input.into_iter().map(Value::F32).collect());
        let y = Value::Slice(vec![Value::F32(0.); input.len()]);
        let r = eval_function(
            module,
            "run",
            [("x".into(), x), ("y".into(), y)].into(),
            false,
        )
        .unwrap();
        r.out_slices["y"]
            .iter()
            .map(|v| match v {
                Value::F32(f) if f.is_nan() => f32::NAN.to_bits(),
                Value::F32(f) => f.to_bits(),
                _ => panic!(),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(evaluate(&m), evaluate(&base));
    let mixed = src.replace("c = sub(a,x)", "c = softmax(b)");
    let (m, _) = check(&mixed);
    assert!(print_module(&m).matches("par_for").count() >= 3);
    for bad in [
        "reuse(scalars) reuse(scalars)",
        "reuse(scalars) materialize(full)",
    ] {
        assert!(parse_module(&format!("module m v1 schedule p {{ {bad} }}")).is_err());
    }
    let long = (1..=65)
        .map(|i| format!(" v{i} = add(v{},x)", i - 1))
        .collect::<String>();
    let (m, _) = check(&format!(
        "module m v1 schedule p {{ reuse(scalars) }}
        pipeline run using p = graph(1) {{ v0 = mul(x,x) {long} output(v65) }}"
    ));
    assert_eq!(print_module(&m).matches("par_for").count(), 2);
}

#[test]
fn graph_tuning_collapses_duplicates_and_isolates_activation_helpers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graph.osir");
    let compile = |src: &str| {
        std::fs::write(&path, src).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .args(["emit-llvm", "--threads=4"])
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{log}");
        let ir = String::from_utf8(out.stdout).unwrap();
        assert!(!ir.contains("candidate_kernel") && !ir.contains("@candidate_"));
        (log, ir)
    };
    let (log, _) = compile(
        "module m v1 schedule s { reuse(auto,rows(32)) }
        pipeline run using s = graph(8) { y = add(x,x) output(y) }",
    );
    assert!(
        log.contains("distinct kernels 1/9") && log.contains("selected default"),
        "{log}"
    );
    assert!(!log.contains("finalist="));

    let src = include_str!("../../../examples/reuse_activations.osir")
        .replace("rows(1024)", "rows(32)")
        .replace(
            "schedule best",
            "pipeline run_extra = graph(32) { y = gelu(x) output(y) }
            schedule best",
        );
    let m = parse_module(&src).unwrap();
    let names = m.functions[m.schedules["run"].sample_functions.clone()]
        .iter()
        .map(|f| f.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, ["run_exp", "run_gelu", "run"]);
    let (log, ir) = compile(&src);
    assert!(
        log.contains("finalist=") && !log.contains("failed"),
        "{log}"
    );
    assert_eq!(ir.matches("define void @run(").count(), 1);
    assert_eq!(ir.matches("define float @run_gelu(").count(), 1);
    assert!(ir.contains("define void @run_extra("));
}

#[test]
fn fused_bias_preserves_independent_parameters_and_gelu() {
    let src = "module m v1 schedule s { reuse(common) reuse(scalars) }
        pipeline run using s = graph(2) {
            a = bias(x) b = bias(x) c = gelu(a) d = add(b,c) y = sub(d,a) output(y)
        }";
    let evaluate = |src: &str| {
        let v = verify_module(parse_module(src).unwrap());
        assert!(!v.has_errors(), "{:?}", v.diagnostics);
        let m = v.module;
        let arr = |s: &[f32]| Value::Slice(s.iter().copied().map(Value::F32).collect());
        let res = eval_function(
            &m,
            "run",
            [
                ("x".into(), arr(&[-1., 2., 3., -4.])),
                ("bias1".into(), arr(&[0.5, -1.])),
                ("bias2".into(), arr(&[2., -3.])),
                ("y".into(), arr(&[0.; 4])),
            ]
            .into(),
            false,
        )
        .unwrap();
        (res.out_slices["y"].clone(), print_module(&m))
    };
    let (y, core) = evaluate(src);
    assert_eq!(core.matches("par_for").count(), 1);
    assert_eq!(y, evaluate(&src.replace(" using s", "")).0);
    assert!(
        parse_module(&src.replace("reuse(common) reuse(scalars)", "reuse(auto,rows(8))")).is_ok()
    );
}

#[test]
fn autotune_uses_the_graph_abi_and_bounds_quadratic_work() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graph.osir");
    let source = include_str!("../../../examples/reuse_attention.osir");
    let module = parse_module(source).unwrap();
    let sample = &module.schedules["selected"].sample;
    assert!(sample.selected);
    assert_eq!(sample.params, [16, 16, 16, 4, 4]);
    assert!(parse_module(&source.replace("1,17,128", "8192")).is_err());
    let projection = "module example.panel v1
        tensor up = contract_tensor(specialize(4,8), frozen prepare(tile=4), fuse(bias,relu))
        schedule best { reuse(auto,rows(1,17,128)) }
        pipeline run using best = graph(4) {
           a = up(x) b = bias(a) c = mul(b,a) y = add(b,c) output(y)
        }";
    let module = parse_module(projection).unwrap();
    assert_eq!(module.schedules["run"].sample.params, [32, 8, 8]);
    assert_eq!(module.schedules["run"].sample.output_width, 8);
    for src in [source, projection] {
        std::fs::write(&path, src).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env_remove("OSIRC_CACHE")
            .args(["emit-llvm", "--threads=1"])
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success() && log.contains("finalist="), "{log}");
        assert!(
            !String::from_utf8(out.stdout)
                .unwrap()
                .contains("@candidate_")
        );
    }
}

#[test]
fn independent_row_caches() {
    let source = include_str!("../../../examples/reuse_partial.osir");
    for invalid in [
        source.replace("partial,65536", "partial,31"),
        source.replace("partial,65536", "partial,65537"),
        source.replace("partial,65536", "partial,32) reuse(prefix,32"),
        source.replace("output(y)", "gather(y, rows)"),
        source.replace("act(x)", "attention(x,x,x)"),
        source.replace("act(x)", "bias(x)"),
    ] {
        assert!(parse_module(&invalid).is_err(), "{invalid}");
    }
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    assert_eq!(ll.matches("call void @osir_rt_reuse_rows").count(), 4);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows.ll");
    let exe = dir.path().join("run");
    std::fs::write(&path, ll).unwrap();
    let build = std::process::Command::new("clang")
        .arg(path)
        .args([
            "-O2",
            "../../runtime/osir_rt.c",
            "../../benchmarks/tensor/partial.c",
            "-lm",
            "-pthread",
            "-o",
        ])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(std::process::Command::new(exe).status().unwrap().success());
}

#[test]
fn workspace_groups_different_widths_with_the_same_rows() {
    let source = include_str!("../../../examples/reuse_workspace.osir");
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    let slots = &v.module.schedules["packed"].scratch_group;
    assert_eq!(slots.values().copied().collect::<Vec<_>>(), [4, 4, 8]);
    let plan = plan_module(&v.module, PlanOptions::default());
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    let packed = ll
        .split("define void @packed(")
        .nth(1)
        .unwrap()
        .split("\n}")
        .next()
        .unwrap();
    assert!(packed.contains("i64 16, i64 2097152)"));
    assert!(!packed.contains("@calloc"));
    for bad in [
        "workspace,0",
        "workspace,67108865",
        "workspace) reuse(buffers",
    ] {
        assert!(parse_module(&source.replace("workspace,2097152", bad)).is_err());
    }
}

#[test]
fn graph_tail_latency_objective() {
    let source = include_str!("../../../examples/reuse_p95.osir");
    assert!(parse_module(source).unwrap().schedules["run"].optimize_p95);
    assert!(parse_module(&source.replace("p95", "p99")).is_err());
    let automatic = include_str!("../../../examples/reuse_auto.osir");
    for options in ["objective(p95)", "bytes(1024),objective(p95)"] {
        let src = automatic.replace("bytes(2097152)", options);
        assert!(parse_module(&src).unwrap().schedules["run"].optimize_p95);
    }
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
        .env_remove("OSIRC_CACHE")
        .args(["plan", "--threads=1", "../../examples/reuse_p95.osir"])
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && log.contains("objective=p95") && log.contains("finalist="),
        "{log}"
    );
}

#[test]
fn shape_tiles_are_bounded_and_keep_the_default_path() {
    let src = include_str!("../../../examples/optim/gemm_shapes.osir");
    let v = verify_module(parse_module(src).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    for (limit, expected) in [(1, 1), (2, 2), (8, 4)] {
        let mut plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(limit));
        let f = &plan.functions[0];
        assert_eq!(f.cpu_threads, expected);
        assert_eq!(f.gemm_shapes[&(31, 17)], [12, 8, 1]);
        assert_eq!(f.gemm_shapes[&(128, 64)], [24, 64, 4]);
        let ll = emit_llvm_ir(&v.module, &plan).unwrap();
        assert!(ll.contains("icmp eq i64 %k, 31"));
        assert!(ll.contains("icmp eq i64 %n, 17"));
        assert_eq!(ll.matches("label %gemm_shape").count(), 2);
        plan.functions[0].drop_cpu_hints("--ignore-cpu-hints");
        let fallback = src.lines().filter(|l| !l.contains("for_shape")).collect::<Vec<_>>().join("\n");
        let plain = verify_module(parse_module(&fallback).unwrap());
        let plain_plan = plan_module(&plain.module, PlanOptions::default().with_cpu_threads(limit));
        assert_eq!(emit_llvm_ir(&v.module, &plan).unwrap(),
                   emit_llvm_ir(&plain.module, &plain_plan).unwrap());
    }
    for bad in [
        "for_shape(0,17,tile(12,16,8))",
        "for_shape(31,17,tile(12,17,8))",
        "for_shape(31,17,tile(12,16,513))",
        "for_shape(31,17,tile(12,16,8),threads(2))",
        "for_shape(31,17,tile(12,16,8)) for_shape(31,17,tile(24,16,8))",
        "for_shape(31,17,tile(12,16,8)) for_shape(16,8,threads(2))",
        "autotune(1,4) for_shape(31,17,tile(12,16,8))",
    ] {
        assert!(parse_module(&format!("module bad v1 schedule s {{ {bad} }}")).is_err(), "{bad}");
    }
    let cases: String = (1..=9).map(|k| format!("for_shape({k},17,tile(12,16,8)) ")).collect();
    assert!(parse_module(&format!("module bad v1 schedule s {{ {cases} }}")).is_err());
}

#[test]
fn invariant_leaves_the_contraction_schedule_available() {
    let src = "module panels v1
        schedule small { tile(24,64,128) parallel(2) }
        tensor packed = contract_tensor(specialize(4,4),invariant(weights,2))
        optimize packed using small";
    let v = verify_module(parse_module(src).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    let projection = plan.functions.iter().find(|f| f.fn_name == "packed").unwrap();
    assert_eq!(projection.gemm_block, [24, 128, 4]);
    assert_eq!(projection.cpu_threads, 2);
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    assert_eq!(ll.matches("call void @osir_rt_reuse_rows").count(), 1);
    assert!(ll.contains("ptr @packed_prepare.compute"));
    let inline = src.replace("tensor packed =", "tensor packed using small =");
    assert!(parse_module(&inline).is_err());
    assert!(parse_module(&format!("{src} optimize packed using small")).is_err());
    let inline = inline.split("optimize").next().unwrap();
    let v = verify_module(parse_module(inline).unwrap());
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    assert_eq!(ll, emit_llvm_ir(&v.module, &plan).unwrap());
}

#[test]
fn prepared_cache_only_wraps_the_pack_function() {
    let source = include_str!("../../../examples/reuse_prepared.osir");
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    let ll = emit_llvm_ir(&v.module, &plan_module(&v.module, PlanOptions::default())).unwrap();
    assert_eq!(ll.matches("call void @osir_rt_reuse_rows").count(), 1);
    assert!(ll.contains("ptr @cached_prepare.compute"));
    assert!(parse_module(&source.replace("256,256", "257,256")).is_err());
    assert!(parse_module(&source.replace("frozen prepare(tile=16)", "f32")).is_err());
}

const SEQUENCES: &str = include_str!("../../../examples/optim/sequence_tuning.osir");

#[test]
fn sequence_tuning_is_scoped_to_the_verified_entry() {
    use osir_core::{SampleTarget, parser::parse_with_algorithms};
    let m = parse_module(SEQUENCES).unwrap();
    let pack = &m.schedules["layer"];
    assert_eq!(pack.sample.target, SampleTarget::Prepare);
    assert_eq!(m.functions[pack.sample_functions.start].name, "layer_prepare");
    assert_eq!(pack.sample_functions.len(), 1);
    assert_eq!(pack.sample.output_width, 32);
    assert_eq!(m.schedules["prefix"].sample.target, SampleTarget::Scan(64));
    assert!(m.prepared_caches.is_empty());
    let choices = [
        ("layer".into(), "retain".into()),
        ("prefix".into(), "serial".into()),
        ("updated".into(), "edits".into()),
    ].into();
    let m = parse_with_algorithms(SEQUENCES, "", &choices).unwrap();
    assert_eq!(m.prepared_caches.len(), 1);
    assert_eq!(m.prepared_caches["layer_prepare"], 2048);
    let v = verify_module(m);
    assert!(!v.has_errors());
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    assert!(ll.contains("@layer_prepare.compute") && ll.contains("@updated.compute"));
    assert!(!ll.contains("@layer.compute") && !ll.contains("@osir_rt_scan_sum"));
}

#[test]
fn sequence_tuning_rejects_mismatched_shapes_and_alternatives() {
    for bad in [
        SEQUENCES.replace("cycle(2)", "cycle(0)"),
        SEQUENCES.replace("cycle(2)", "cycle(6)"),
        SEQUENCES.replace("cycle(2)", "cycle(2) repetition(0.5)"),
        SEQUENCES.replace("cycle(2)", "cycle(2) changed_rows(0.2)"),
        SEQUENCES.replace("128,128,128", "128,128,127"),
        SEQUENCES.replace("suffix_rows(104)", "suffix_rows(105)"),
        SEQUENCES.replace("suffix_rows(104)", "suffix_rows(0)"),
        SEQUENCES.replace("120,128,120,128", "120"),
        SEQUENCES.replace("64,64,64,64,64", "64,63"),
        SEQUENCES.replace("64,64,64,64,64", "64"),
        SEQUENCES.replace("32,64", "1025,64"),
        SEQUENCES.replace("frozen prepare(tile=16)", "invariant(weights,16)"),
        SEQUENCES.replace("reuse(prepared)", "reuse(prepared) parallel(2)"),
        SEQUENCES.replace("algorithms(retain)", "algorithms(retain,pair)"),
        SEQUENCES.replace("rows_cache,leading", "retain,leading"),
        SEQUENCES.replace("scan(sum,u64)", "scan(sum,f64)"),
        SEQUENCES.replace("scan(sum,u64)", "scan(product,u64)"),
        SEQUENCES.replace("parallel(2)", "parallel(2) reuse(scalars)"),
        SEQUENCES.replace("257,65536", "1048576,1048576,1048576,1048576"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
}

#[test]
fn sequence_tuning_native_validation_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sequence.osir");
    let extra = ["u8", "u16", "u32"].map(|ty| {
        format!("tensor other_{ty} using workers = scan(sum,{ty},exclusive)")
    }).join("\n");
    std::fs::write(&file, format!("{SEQUENCES}\n{extra}")).unwrap();
    let run = |cmd| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env("OSIRC_CACHE", dir.path())
            .args([cmd, "--threads=4"]).arg(&file).output().unwrap();
        let log = String::from_utf8(o.stderr).unwrap();
        assert!(o.status.success(), "{log}");
        (String::from_utf8(o.stdout).unwrap(), log)
    };
    let (_, log) = run("plan");
    assert_eq!(log.matches("finalist=").count(), 7, "{log}");
    assert!(log.contains("layer_prepare width=32") && log.contains("scan sum u64 lengths="));
    let (ir, replay) = run("emit-llvm");
    assert_eq!(replay.matches("decision cache hit").count(), 7);
    assert_eq!(ir.contains("@layer_prepare.compute"), log.contains("layer: selected retain"));
    assert!(!ir.contains("candidate_kernel") && !ir.contains("@layer_prepare_reset"));
}

#[test]
fn independent_cpu_ranges_respect_limits_and_fallbacks() {
    let src = include_str!("../../../examples/optim/motion.osir");
    for invalid in ["partition(0)", "partition(65)", "group(0)", "batch(4294967296)", "sink(weights)"] {
        assert!(parse_module(&src.replace("partition(8)", invalid)).is_err());
    }
    let v = verify_module(parse_module(src).unwrap());
    assert!(!v.has_errors());
    let mut plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(8));
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    let call = ll.lines().find(|line| line.contains("call i64 @osir_rt_grouped_parts(")).unwrap();
    assert!(call.contains("i64 4,") && call.ends_with("i64 8, i64 64, i64 8192)"), "{call}");
    assert!(plan.to_yaml().contains("cpu_ranges_requested: { partition: 8, group: 64, batch: 8192 }"));
    for f in &mut plan.functions {
        f.drop_cpu_hints("--baseline");
    }
    assert!(!emit_llvm_ir(&v.module, &plan).unwrap().contains("@osir_rt_grouped_parts"));
    let single = plan_module(&v.module, PlanOptions::default().with_cpu_threads(1));
    assert!(!emit_llvm_ir(&v.module, &single).unwrap().contains("@osir_rt_grouped_parts"));
    // The policy composes with existing ELL specialization and prefetch.
    let ell = "module t v1
      schedule r { prefetch(w,16) partition(3) group(4) batch(128) }
      template sparse_layer(K) { tensor result using r = contract_tensor(specialize(K,256),sparse<ell,4>) }
      specialize product = sparse_layer(64)";
    let e = verify_module(parse_module(ell).unwrap());
    assert!(!e.has_errors(), "{:?}", e.diagnostics);
    let p = plan_module(&e.module, PlanOptions::default().with_cpu_threads(4));
    let llvm = emit_llvm_ir(&e.module, &p).unwrap();
    assert!(llvm.contains("llvm.prefetch"));
    // Relaxed FP has its own existing partition boundaries.
    assert!(!llvm.contains("call i64 @osir_rt_grouped_parts("));
}

#[test]
fn workspaces_partition_full_selected_and_dynamic_shapes() {
    let source = include_str!("../../../examples/reuse_workspaces.osir");
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    let sched = &v.module.schedules["grouped"];
    let groups = std::iter::once(&sched.scratch_group).chain(&sched.extra_scratch_groups);
    let mut widths: Vec<_> = groups.map(|g| g.values().sum::<u64>()).collect();
    widths.sort();
    assert_eq!(widths, [1, 12, 16]);
    let plan = plan_module(&v.module, PlanOptions::default());
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    for (name, count) in [("original", 1), ("grouped", 3)] {
        let marker = format!("define void @{name}(");
        let body = ll.split(&marker).nth(1).unwrap().split("\n}").next().unwrap();
        assert_eq!(body.matches("call ptr @osir_rt_scratch_take(").count(), count);
        assert_eq!(body.matches("call void @osir_rt_scratch_give(").count(), count);
        assert_eq!(body.matches("i64 65536)").count(), 2 * count);
    }
    for bad in ["workspaces,0", "workspaces,67108865", "workspaces) reuse(workspace"] {
        assert!(parse_module(&source.replace("workspaces,65536", bad)).is_err());
    }
}

#[test]
fn parameter_snapshots_invalidate_every_cached_row() {
    let source = include_str!("../../../examples/reuse_parameters.osir");
    for bad in [
        source.replace(",4096,28", ",4096,27"),
        source.replace(",4096,28", ",4096,65537"),
        source.replace(",4096,28", ",4096"),
        source.replace("specialize(4,4)", "specialize(4,8)"),
        source.replace("gelu(norm)", "attention(norm,norm,norm)"),
        source.replace("output(act)", "gather(act, rows)"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
    check_parameter_snapshots(source);
    check_parameter_snapshots(&source.replace("prefix,4096", "memo,4096")
        .replace("incremental,4096", "partial,4096"));
}

fn check_parameter_snapshots(source: &str) {
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors());
    for name in ["prefix", "edits"] {
        assert_eq!(v.module.schedules[name].row_parameters, [16, 4, 4, 4]);
    }
    let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
    let ll = emit_llvm_ir(&v.module, &plan).unwrap();
    assert_eq!(ll.matches("call void @osir_rt_reuse_rows").count(), 2);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("params.ll");
    let exe = dir.path().join("run");
    std::fs::write(&path, ll).unwrap();
    let build = std::process::Command::new("clang")
        .arg(&path)
        .args(["-O2", "../../runtime/osir_rt.c", "../../benchmarks/tensor/params.c", "-lm", "-pthread", "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
    assert!(std::process::Command::new(exe).status().unwrap().success());
}

#[test]
fn throughput_competes_on_full_sequences_and_has_a_distinct_cache_key() {
    let source = include_str!("../../../examples/reuse_throughput.osir");
    let strategy = include_str!("../../../examples/optim/delta_workload.osir")
        .replace("cost(median)", "cost(throughput)");
    for s in [source, &strategy] {
        let policy = &parse_module(s).unwrap().schedules["run"];
        assert!(policy.optimize_throughput && !policy.optimize_p95);
    }
    assert!(parse_module(&source.replace("throughput)", "throughput),objective(p95)")).is_err());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graph.osir");
    for (objective, hit) in [("p95", false), ("throughput", false), ("throughput", true)] {
        std::fs::write(&path, source.replace("objective(throughput)", &format!("objective({objective})"))).unwrap();
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env("OSIRC_CACHE", dir.path())
            .args(["plan", "--threads=1"])
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && log.contains(&format!("objective={objective}")), "{log}");
        assert_eq!(log.contains("decision cache hit"), hit, "{log}");
        if !hit {
            assert!(log.contains("finalist="), "{log}");
            assert_eq!(log.contains("p95 mean"), objective == "throughput");
        }
    }
}

#[test]
fn tiles_repack_changed_panels_only_with_exact_matrix_and_panel_shapes() {
    let source = include_str!("../../../examples/reuse_tiles.osir");
    let alias = source.to_owned() + "
        fn wrong<R>(x: slice<R, mut, f32<ieee754>>, s: st<R>) -> (s2: st<R>) {
            (%done) = call tiled_prepare<R,R>(x,x,s)
            return (%done)
        }";
    let rejected = verify_module(parse_module(&alias).unwrap());
    assert!(rejected.diagnostics.iter().any(|d| d.code == "E203"));
    for bad in [
        source.replace("256,256", "257,256"),
        source.replace("tile=16", "tile=3"),
        source.replace("frozen prepare(tile=16)", "f32"),
        source.replace("frozen prepare(tile=16)", "invariant(weights,16)"),
        source.replace("reuse(invariant)", "reuse(prepared) reuse(tiles)"),
        source.replace("reuse(tiles)", "reuse(prepared)"),
        source.replace("256,256,256,256", "256,256,255,256"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
    let choices = [("tuned".into(), "parts".into())].into();
    let m = osir_core::parser::parse_with_algorithms(source, "", &choices).unwrap();
    assert_eq!(m.prepared_tiles.len(), 2);
    assert_eq!(m.prepared_tiles["tiled_prepare"], 4096);
    assert_eq!(m.prepared_tiles["tuned_prepare"], 4096);
    let v = verify_module(m);
    assert!(!v.has_errors());
    let ll = emit_llvm_ir(&v.module, &plan_module(&v.module, PlanOptions::default())).unwrap();
    assert_eq!(ll.matches("i64 4096, i64 65536, i64 0, ptr @").count(), 2);
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("tiles.ll");
    let exe = tmp.path().join("run");
    std::fs::write(&path, ll).unwrap();
    let build = std::process::Command::new("clang")
        .arg(&path)
        .args(["-DTILES", "-O2", "../../runtime/osir_rt.c",
               "../../benchmarks/tensor/prepared.c", "-lm", "-pthread", "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(build.status.success(), "{}", String::from_utf8_lossy(&build.stderr));
    assert!(std::process::Command::new(exe).status().unwrap().success());
}

#[test]
fn resource_objectives_measure_the_candidate_and_reject_missing_or_stalled_meters() {
    use osir_core::ResourceObjective::*;
    let src = include_str!("../../../examples/reuse_resources.osir");
    let parsed = parse_module(src).unwrap();
    assert_eq!(parsed.schedules["memory"].resource, Some(PeakMemory));
    assert_eq!(parsed.schedules["compact"].resource, Some(BinarySize));
    assert_eq!(parsed.schedules["power"].resource, Some(Energy));
    assert!(parse_module(&src.replace("cost(energy)", "cost(unverified)")).is_err());
    let dir = tempfile::tempdir().unwrap();
    let meter = dir.path().join("counter");
    let run = |sensor: bool| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"));
        cmd.env("OSIRC_CACHE", dir.path()).env_remove("OSIR_ENERGY_UJ");
        if sensor {
            cmd.env("OSIR_ENERGY_UJ", &meter);
        }
        let output = cmd.args(["plan", "--threads=1", "../../examples/reuse_resources.osir"])
            .output().unwrap();
        let log = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(output.status.success() && log.contains("selected default"), "{log}");
        log
    };
    let initial = run(false);
    assert!(initial.contains("energy requires a readable"), "{initial}");
    assert!(initial.contains("default binary_size (object bytes)"), "{initial}");
    assert!(initial.contains("default peak_memory (process RSS bytes)"), "{initial}");
    std::fs::write(&meter, "1000\n").unwrap();
    let stale = run(true);
    assert!(stale.contains("counter unavailable, stopped or wrapped"), "{stale}");
    assert_eq!(stale.matches("decision cache hit").count(), 1);
    assert!(stale.contains("memory: default peak_memory"), "{stale}");
}

#[test]
fn relative_attention_tunes_bounded_exact_sequences() {
    let source = include_str!("../../../examples/optim/relative_tuning.osir");
    let module = parse_module(source).unwrap();
    let policy = &module.schedules["run"];
    assert_eq!(policy.sample_width, 64);
    assert_eq!(policy.sample_rows, [1, 7, 32, 33]);
    assert!(!policy.tiled_attention);
    let choices = [("run".into(), "lanes".into())].into();
    let selected = osir_core::parser::parse_with_algorithms(source, "", &choices).unwrap();
    assert!(selected.schedules["run"].tiled_attention);
    assert_eq!(selected.relative_attention["run"], [2, 32, 64]);
    let choices = [("run".into(), "overlap".into())].into();
    let selected = osir_core::parser::parse_with_algorithms(source, "", &choices).unwrap();
    assert_eq!(selected.schedules["run"].softmax_interleave, 2);
    for bad in [
        source.replace("1,7,32,33", "1024"),
        source.replace("1,7,32,33", "1048576"),
        source.replace("relative_attention(2,32,64)", "graph(64) { y = add(x,x) output(y) }"),
        source.replace("tile(6,16,32) materialize(tile) rewrite(packed)", "reuse(buffers)"),
        source.replace("rewrite(packed)", "rewrite(packed) reuse(scalars)"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("attention.osir");
    std::fs::write(&input, source).unwrap();
    for command in ["plan", "emit-llvm"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env("OSIRC_CACHE", dir.path())
            .args([command, "--threads=1"])
            .arg(&input)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && log.contains("relative attention H=2 D=32 B=64"), "{log}");
        if command == "plan" {
            assert!(log.contains("distinct kernels") && log.contains("finalist="), "{log}");
        } else {
            assert!(log.contains("decision cache hit"), "{log}");
            assert!(!String::from_utf8_lossy(&out.stdout).contains("candidate_kernel"));
        }
    }
}
