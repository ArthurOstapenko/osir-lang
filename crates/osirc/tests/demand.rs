use osir_core::{parse_module, print_module};
use osir_verify::verify_module;
use std::process::Command;

const SRC: &str = include_str!("../../../examples/demand.osir");

fn both() -> String {
    let graph = &SRC[SRC.find("tensor selected").unwrap()..SRC.find("    gather").unwrap()];
    format!(
        "{SRC}\n{}    output(result)\n}}\n",
        graph.replace("tensor selected", "tensor complete")
    )
}

#[test]
fn propagation_and_guards() {
    let module = parse_module(&both()).unwrap();
    let plan = module.row_demand.join("\n");
    for expected in [
        "selected.query: selected",
        "selected.value: full (context.V",
        "selected.key: full (context.K",
        "selected.shared: full",
        "complete.query: full",
    ] {
        assert!(plan.contains(expected), "{plan}");
    }
    let core = print_module(&module);
    assert_eq!(
        core.matches("rows[").count(),
        1,
        "one gather shared between Q and residual"
    );
    let v = verify_module(parse_module(&core).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    assert_eq!(print_module(&v.module), core);
    let fail = SRC.replace("require_selected(query)", "require_selected(key)");
    assert!(
        parse_module(&fail)
            .unwrap_err()
            .message
            .contains("context.K")
    );
    for bad in ["missing", "shared", "value", "x"] {
        assert!(
            parse_module(&SRC.replace(
                "require_selected(query)",
                &format!("require_selected({bad})")
            ))
            .is_err()
        );
    }
    for bad in ["unknown(x)", "add(x, query)", "relu(shared)"] {
        assert!(parse_module(&SRC.replace("relu(x)", bad)).is_err());
    }
    let twice = SRC.replace(
        "result = softmax(active)",
        "again = attention(active, active, active)\n result = softmax(again)",
    );
    assert!(parse_module(&twice).is_err());
    let wrong = SRC.replace("specialize(4, 4)", "specialize(4, 2)");
    assert!(parse_module(&wrong).is_err());
}

#[test]
fn cli_plan() {
    let p = Command::new(env!("CARGO_BIN_EXE_osirc"))
        .args(["plan", "../../examples/demand.osir"])
        .output()
        .unwrap();
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    let out = String::from_utf8(p.stdout).unwrap();
    assert!(out.contains("selected.query: selected"));
    assert!(out.contains("context.K reads all rows"));
}

#[test]
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn native_exact_rows() {
    let dir = tempfile::tempdir().unwrap();
    let run = |cmd: &mut Command| {
        let o = cmd.current_dir(dir.path()).output().unwrap();
        assert!(
            o.status.success(),
            "{cmd:?} {:?} {}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        );
    };
    let src = both()
        + "\nschedule keep { reuse(buffers,2097152) }\n"
        + &SRC[SRC.find("tensor selected").unwrap()..].replace("tensor selected =", "tensor reused using keep =")
        + "
tensor plain = graph(4) {
    b = bias(x)
    c = add(b, x)
    result = relu(c)
    gather(result, rows)
    require_selected(x)
}
schedule workspace { reuse(common) reuse(buffers) }
pipeline pooled using workspace = graph(4) {
    a = add(x,x) b = mul(a,x) c = sub(b,x)
    d = add(c,a) e = mul(d,x) y = add(e,x) gather(y,rows)
}
schedule scalar { reuse(scalars) reuse(buffers,1024) }
pipeline compact using scalar = graph(4) {
    a = add(x,x) b = mul(a,x) c = sub(b,x)
    d = add(c,a) e = mul(d,x) y = add(e,x) gather(y,rows)
}
tensor uniform = graph(4) {
    a = attention(x, x, x)
    gather(a, rows)
}";
    std::fs::write(dir.path().join("graph.osir"), src).unwrap();
    std::fs::write(
        dir.path().join("test.c"),
        r#"
#include "libgraph.h"
#include <assert.h>
#include <math.h>
#include <string.h>
int main(void){
    float x[260],w[16],k[16],v[16],g[]={1,2,3,4},b[]={-.2f,.1f,.3f,-.5f};
    float full[260],small[20];
    for(int i=0;i<16;i++){w[i]=(i%7-3)*.125f; k[i]=(i%5-2)*.08f; v[i]=(i%3-1)*.27f;}
    for(int i=0;i<260;i++) x[i]=(i*17%37-18)*.23f;
    for(int n=1;n<=65;n+=4){
        uint32_t rows[]={n-1,0,n/2,0,n-1};
        complete(x,n*4,w,16,k,16,v,16,g,4,b,4,full,n*4);
        selected(x,n*4,rows,5,w,16,k,16,v,16,g,4,b,4,small,20);
        float check[20];
        reused(x,n*4,rows,5,w,16,k,16,v,16,g,4,b,4,check,20);
        assert(!memcmp(check,small,sizeof check));
        for(int i=0;i<5;i++){
            assert(!memcmp(small+4*i,full+4*rows[i],4*sizeof(float)));
            float sum=0;
            for(int j=0;j<4;j++) sum+=small[i*4+j];
            assert(fabsf(sum-1)<1e-5f);
        }
        float fused[20];
        compact(x,n*4,rows,5,fused,20);
        pooled(x,n*4,rows,5,small,20);
        assert(!memcmp(fused,small,sizeof fused));
        for(int i=0;i<20;i++){
            float z=x[4*rows[i/4]+i%4];
            float a=z+z, prod=a*z, c=prod-z, d=c+a, e=d*z;
            assert(small[i]==e+z);
        }
        plain(x,n*4,rows,5,b,4,small,20);
        for(int i=0;i<20;i++){
            float z=x[4*rows[i/4]+i%4];
            assert(small[i]==fmaxf((z+b[i%4])+z,0));
        }
    }
    uint32_t zero=0;
    float input[]={0,0,0,0,2,4,6,8};
    uniform(input,8,&zero,1,small,4);
    for(int i=0;i<4;i++)assert(small[i]==i+1);
    small[0]=42;
    selected(x,260,&zero,0,w,16,k,16,v,16,g,4,b,4,small,0);
    reused(x,260,&zero,0,w,16,k,16,v,16,g,4,b,4,small,0);
    uniform(input,0,&zero,0,small,0);
    pooled(input,0,&zero,0,small,0);
    compact(input,0,&zero,0,small,0);
    complete(x,0,w,16,k,16,v,16,g,4,b,4,small,0);
    assert(small[0]==42);
}
"#,
    )
    .unwrap();
    let lib = if cfg!(target_os = "macos") {
        "libgraph.dylib"
    } else {
        "libgraph.so"
    };
    for threads in ["--threads=1", "--threads=4"] {
        run(Command::new(env!("CARGO_BIN_EXE_osirc")).args([
            "build-lib",
            threads,
            "graph.osir",
            "-o",
            lib,
        ]));
        run(Command::new("clang").args(["test.c", "-ffp-contract=off", "-L.", "-lgraph", "-lm", "-o", "check"]));
        run(Command::new(dir.path().join("check")).env("LD_LIBRARY_PATH", dir.path()));
    }
}

#[test]
fn fused_prepared_with_bounds() {
    use osir_core::{IntSem, IntWidth};
    use osir_eval::{Value, eval_function};
    let src = "module regression v1
      tensor packed = contract_tensor(specialize(2, 2), frozen prepare(tile=2), fuse(bias))
      tensor compact = graph(2) {
        a = packed(x)
        b = bias(a)
        c = relu(b)
        gather(c, rows)
        require_selected(a)
      }";
    let m = parse_module(src).unwrap();
    let core = print_module(&m);
    assert_eq!(
        core.split("fn compact")
            .last()
            .unwrap()
            .matches("region.alloc")
            .count(),
        1
    );
    let v = verify_module(m);
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    let floats = |xs: &[f32]| Value::Slice(xs.iter().copied().map(Value::F32).collect());
    let run = |row| {
        eval_function(
            &v.module,
            "compact",
            [
                ("x".into(), floats(&[1., 2., 3., 4.])),
                (
                    "rows".into(),
                    Value::Slice(vec![Value::int(row, false, IntWidth::W32, IntSem::Wrap)]),
                ),
                ("w1".into(), floats(&[2., -3., 1., 2.])),
                ("bias1".into(), floats(&[1., 0.])),
                ("bias2".into(), floats(&[-2., 0.])),
                ("y".into(), floats(&[0., 0.])),
            ]
            .into(),
            false,
        )
    };
    assert_eq!(
        run(1).unwrap().out_slices["y"],
        [Value::F32(9.), Value::F32(0.)]
    );
    assert!(matches!(run(2), Err(osir_eval::EvalError::Trap(_))));
}

#[test]
fn shared_branches_and_second_attention() {
    // The second layer needs all rows of the first layer for keys and values.
    // The first layer's query cannot use the final row selection.
    let src = "module two v1
        tensor f = graph(2) {
            q = relu(x)
            first = attention(q, x, x)
            q2 = relu(first)
            second = attention(q2, first, first)
            skip = add(second, first)
            result = add(skip, skip)
            gather(result, rows)
            require_selected(q2)
        }";
    let m = parse_module(src).unwrap();
    let report = m.row_demand.join("\n");
    assert!(report.contains("f.first ports: Q=full, K=full, V=full"));
    assert!(report.contains("f.second ports: Q=selected, K=full, V=full"));
    assert!(report.contains("f.q: full"));
    assert_eq!(print_module(&m).matches("rows[").count(), 1);
    let v = verify_module(m);
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    assert!(parse_module(&src.replace("require_selected(q2)", "require_selected(q)")).is_err());
}

#[test]
fn plan_config_keeps_demand() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scenario.json");
    std::fs::write(&path, r#"{"osir_config":1,"module":"example.demand","scenarios":{"cpu":{"values":{},"machine":{"threads":2,"target":"cpu"},"goal":"latency"}}}"#).unwrap();
    let p = Command::new(env!("CARGO_BIN_EXE_osirc"))
        .args([
            "plan",
            &format!("--config={}", path.display()),
            "--scenario=cpu",
            "../../examples/demand.osir",
        ])
        .output()
        .unwrap();
    assert!(p.status.success(), "{}", String::from_utf8_lossy(&p.stderr));
    assert!(
        String::from_utf8(p.stdout)
            .unwrap()
            .contains("Q=selected, K=full, V=full")
    );
}

#[test]
fn relative_bias_preserves_row_order_and_key_extent() {
    use osir_core::{IntSem, IntWidth};
    use osir_eval::{Value, eval_function};
    let src = "module bias v1
        tensor mask = graph(4) {
            b = relative_bias(x, 2, 3)
            gather(b, rows)
            require_selected(b)
        }";
    for bad in [
        src.replace("selected(b)", "selected(x)"),
        src.replace("gather(b, rows)", "output(b)"),
        src.replace("2, 3", "0, 3"),
        src.replace("2, 3", "2, 0"),
        src.replace("b = relative_bias(x", "a = relu(x) b = relative_bias(a"),
        src.replace("gather(b, rows)", "c = relu(b) gather(c, rows)"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
    let m = parse_module(src).unwrap();
    assert!(
        m.row_demand
            .join("\n")
            .contains("mask.x: full (b.P2C reads all keys)")
    );
    let v = verify_module(parse_module(&print_module(&m)).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    let ints = |xs: &[i128]| {
        Value::Slice(
            xs.iter()
                .map(|&x| Value::int(x, false, IntWidth::W32, IntSem::Wrap))
                .collect(),
        )
    };
    let seq = |n| Value::Slice((0..n).map(|i| Value::F32(i as f32)).collect());
    let run = |rows: &[i128], idx: &[i128]| {
        eval_function(
            &v.module,
            "mask",
            [
                ("x".into(), seq(24)),
                ("rows".into(), ints(rows)),
                ("c2p".into(), seq(24)),
                ("positions".into(), ints(idx)),
                ("scratch".into(), seq(18)),
                ("y".into(), seq(18)),
            ]
            .into(),
            false,
        )
    };
    let rows = [2, 0, 2];
    let idx = [0, 1, 2, 3, 3];
    let got = run(&rows, &idx).unwrap();
    let mut expected = vec![];
    for h in 0..2 {
        for (r, &row) in rows.iter().enumerate() {
            for j in 0..3 {
                let b = idx[row as usize + 2 - j] as usize;
                let c = (h * 3 + r) * 4 + b;
                let p = (h * 4 + b) * 3 + j;
                expected.push(Value::F32((c + p) as f32 * (1.0 / 3.0)));
            }
        }
    }
    assert_eq!(got.out_slices["y"], expected);
    assert!(run(&[3, 0, 2], &idx).is_err());
    assert!(run(&rows, &[0, 1, 2, 3, 4]).is_err());
}

#[test]
fn relative_example_and_legacy_layer_name() {
    let source = include_str!("../../../benchmarks/deberta/relative.osir");
    let module = parse_module(source).unwrap();
    let core = print_module(&module);
    assert_eq!(core.matches("theta_seq<").count(), 1);
    assert!(!core.contains("region.alloc"));
    assert!(
        module
            .row_demand
            .iter()
            .any(|s| s.contains("decide_mask.mask: selected"))
    );
    let v = verify_module(module);
    assert!(!v.has_errors(), "{:?}", v.diagnostics);

    // A one-argument use of a previously declared contraction keeps its meaning.
    let old = "module old v1
        tensor relative_bias = contract_tensor(specialize(2, 4), f32)
        tensor predict = graph(2) {
            b = relative_bias(x)
            gather(b, rows)
            require_selected(x)
        }";
    let m = parse_module(old).unwrap();
    assert!(!print_module(&m).contains("theta_seq<"));
    let v = verify_module(m);
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
}
