use osir_core::{IntSem, IntWidth, parse_module, print_module};
use osir_eval::{Value, eval_function};
use osir_verify::verify_module;

const SRC: &str = include_str!("../../../examples/tensor.osir");

#[test]
fn expand_and_roundtrip() {
    let m = parse_module(SRC).unwrap();
    let core = print_module(&m);
    assert!(!core.contains("contract_tensor"));
    let v = verify_module(parse_module(&core).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    assert_eq!(print_module(&v.module), core);
}

#[test]
fn malformed_declarations() {
    assert!(
        parse_module(&format!(
            "{SRC}\ntensor packed_prepare = contract_tensor(specialize(2,2), f32)"
        ))
        .is_err()
    );
    for spec in [
        "specialize(0,4), f32",
        "specialize(256,3), frozen prepare(tile=2)",
        "specialize(3,6), frozen prepare(tile=3)",
        "specialize(32,8), quantized<q4g>",
        "specialize(1,1), f32, demand(rows), demand(rows)",
        "specialize(1,1), quantized<u7>",
    ] {
        assert!(
            parse_module(&format!("module bad v1 tensor a = contract_tensor({spec})")).is_err()
        );
    }
    for chain in [
        "chain(up, up, demand(rows))",
        "chain(packed, down, demand(rows))",
        "chain(up, demand(rows))",
        "chain(up, unknown, demand(rows))",
    ] {
        assert!(parse_module(&format!("{SRC}\ntensor bad = {chain}")).is_err());
    }
    for hint in [
        "hint.prefetch(i, 1)",
        "hint.prefetch(x, 1) hint.prefetch(x, 2)",
    ] {
        assert!(
            verify_module(parse_module(&SRC.replace("hint.prefetch(x, 16)", hint)).unwrap())
                .has_errors()
        );
    }
}

#[test]
fn selected_rows_and_bounds() {
    let v = verify_module(parse_module(SRC).unwrap());
    assert!(!v.has_errors());
    let floats = |a: &[f32]| Value::Slice(a.iter().copied().map(Value::F32).collect());
    let ints = |a: &[i128]| {
        Value::Slice(
            a.iter()
                .map(|&x| Value::int(x, false, IntWidth::W32, IntSem::Wrap))
                .collect(),
        )
    };
    let x = floats(&[1., 2., 3., 4., 5., 6.]);
    let w = floats(&[1., 0., 0., 0., 1., 0., 0., 0., 1., -1., -1., -1.]);
    let prepared = eval_function(
        &v.module,
        "packed_prepare",
        [("w".into(), w), ("y".into(), floats(&[0.; 12]))].into(),
        false,
    )
    .unwrap();
    let run = |rows: &[i128]| {
        eval_function(
            &v.module,
            "packed",
            [
                ("x".into(), x.clone()),
                ("w".into(), Value::Slice(prepared.out_slices["y"].clone())),
                ("bias".into(), floats(&[1., 0., -2., 0.])),
                ("rows".into(), ints(rows)),
                ("y".into(), floats(&[0.; 12])),
            ]
            .into(),
            false,
        )
    };
    assert_eq!(
        run(&[1, 0, 1]).unwrap().out_slices["y"],
        [5., 5., 4., 0., 2., 2., 1., 0., 5., 5., 4., 0.].map(Value::F32)
    );
    assert!(matches!(
        run(&[0, 2, 1]),
        Err(osir_eval::EvalError::Trap(_))
    ));
    assert!(run(&[0]).is_err());
    let bad = eval_function(
        &v.module,
        "sparse_weights",
        [
            ("x".into(), x),
            ("w".into(), floats(&[1.])),
            ("ptr".into(), ints(&[0, 1, 1, 1, 1])),
            ("idx".into(), ints(&[3])),
            ("y".into(), floats(&[0.; 4])),
        ]
        .into(),
        false,
    );
    assert!(matches!(bad, Err(osir_eval::EvalError::Trap(_))));
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn native_tensor() {
    use std::process::Command;
    let dir = tempfile::tempdir().unwrap();
    let run = |cmd: &mut Command| {
        let o = cmd
            .current_dir(dir.path())
            .env("OSIRC_RUNTIME_CACHE", "0")
            .output()
            .unwrap();
        assert!(
            o.status.success(),
            "{cmd:?} {:?} {}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8(o.stdout).unwrap()
    };
    let compiler = || Command::new(env!("CARGO_BIN_EXE_osirc"));
    std::fs::write(dir.path().join("tensor.osir"), SRC).unwrap();
    let ir = run(compiler().args(["emit-llvm", "tensor.osir"]));
    assert!(ir.contains("call void @llvm.prefetch.p0"));
    let lib = if cfg!(target_os = "macos") {
        "libtensor.dylib"
    } else {
        "libtensor.so"
    };
    std::fs::write(
        dir.path().join("check.c"),
        r#"
#include "libtensor.h"
#include <assert.h>
#include <string.h>
int main(void) {
    float x[6]={1,2,3,4,5,6}, w[12]={1,0,0,0,1,0,0,0,1,-1,-1,-1}, y[12], p[12];
    float expected[8]={1,2,3,-6,4,5,6,-15};
    assert(room(x,6,2)==4 && room(x,6,7)==0 && read_ahead(x,6,5)==6);
    linear(x,6,w,12,y,8);
    assert(!memcmp(y,expected,sizeof expected));
    packed_prepare(w,12,p,12);
    uint32_t rows[]={1,0,1};
    float bias[]={1,0,-2,0}, selected[]={5,5,4,0,2,2,1,0,5,5,4,0};
    packed(x,6,p,12,rows,3,bias,4,y,12);
    assert(!memcmp(y,selected,sizeof selected));
    float second[8]={1,1,1,1,1,-1,0,0};
    ffn(x,6,rows,3,p,12,bias,4,second,8,y,6);
    float ff_expected[6]={14,0,5,0,14,0};
    assert(!memcmp(y,ff_expected,sizeof ff_expected));
    int8_t ax[64*32],aw[64*32]; int32_t ay[32*32];
    for(int i=0;i<64*32;i++){ax[i]=i%255-127; aw[i]=i%131-65;}
    signed_dot(ax,64*32,aw,64*32,ay,32*32);
    for(int i=0;i<32*32;i++){
        int32_t ref=0;
        for(int j=0;j<64;j++) ref+=ax[i/32*64+j]*aw[i%32*64+j];
        assert(ay[i]==ref);
    }
    _Float16 h[12]; uint16_t b[12]; int8_t q[12]; float scale[]={2,2,2,2};
    for(int i=0;i<12;i++){
        h[i]=w[i]; b[i]=w[i]==0?0:w[i]>0?0x3f80:0xbf80; q[i]=w[i];
    }
    half_weights(x,6,h,12,y,8);
    assert(!memcmp(y,expected,sizeof expected));
    brain(x,6,b,12,y,8);
    assert(!memcmp(y,expected,sizeof expected));
    int8_weights(x,6,q,12,scale,4,y,8);
    for(int i=0;i<8;i++) assert(y[i]==2*expected[i]);
    float vals[]={1,1,1,-1,-1,-1};
    uint32_t ptr[]={0,1,2,3,6}, idx[]={0,1,2,0,1,2};
    sparse_weights(x,6,vals,6,ptr,5,idx,6,y,8);
    assert(!memcmp(y,expected,sizeof expected));
    float a[256],xs[8],sx[8],d[]={1,2,3,4},dm[]={1,1,1,1};
    int8_t a8[256]; uint8_t qs[512],sc[32],mn[32];
    memset(qs,0x31,sizeof qs); memset(sc,2,sizeof sc); memset(mn,1,sizeof mn);
    for(int i=0;i<256;i++){a[i]=1; a8[i]=-2;}
    for(int i=0;i<8;i++){xs[i]=32; sx[i]=0.5;}
    int4_weights(a,256,xs,8,qs,512,sc,32,mn,32,d,4,dm,4,y,4);
    for(int i=0;i<4;i++) assert(y[i]==1024*d[i]-256);
    for(int i=0;i<8;i++) xs[i]=-32;
    int4_a8(a8,256,sx,8,xs,8,qs,512,sc,32,mn,32,d,4,dm,4,y,4);
    for(int i=0;i<4;i++) assert(y[i]==256-1024*d[i]);
    float weights[2048],panels[2048],input[64*37],out[32*37];
    for(int i=0;i<2048;i++) weights[i]=i%13-6;
    projection_prepare(weights,2048,panels,2048);
    for(int rep=0;rep<2;rep++){
        for(int i=0;i<64*37;i++) input[i]=(i+rep)%11-5;
        projection(input,64*37,panels,2048,out,32*37);
        for(int i=0;i<32*37;i++){
            float ref=0;
            for(int j=0;j<64;j++) ref+=input[i/32*64+j]*weights[i%32*64+j];
            assert(out[i]==ref);
        }
    }
}
"#,
    )
    .unwrap();
    for threads in ["--threads=1", "--threads=4"] {
        run(compiler().args(["build-lib", "tensor.osir", threads, "-o", lib]));
        run(Command::new("clang").args(["check.c", "-L.", "-ltensor", "-o", "check"]));
        run(Command::new(dir.path().join("check")).env("LD_LIBRARY_PATH", dir.path()));
    }
}

#[test]
fn grouped_products_and_demand() {
    let source = include_str!("../../../examples/intervencion.osir");
    let v = verify_module(parse_module(source).unwrap());
    assert!(!v.has_errors(), "{:?}", v.diagnostics);
    let floats = |a: &[f32]| Value::Slice(a.iter().copied().map(Value::F32).collect());
    let ints = |a: &[i128]| {
        Value::Slice(
            a.iter()
                .map(|&x| Value::int(x, false, IntWidth::W32, IntSem::Wrap))
                .collect(),
        )
    };
    let inputs = || {
        [
            ("x".into(), floats(&[1., 2., 3., 4., 5., 6., 7., 8.])),
            ("w".into(), floats(&[1., 2., 3., 4., 5., 6., 7., 8.])),
            ("rows".into(), ints(&[1, 0])),
        ]
    };
    let run = |func, extra: (_, Value), size| {
        let mut args = std::collections::HashMap::from(inputs());
        args.insert(extra.0, extra.1);
        args.insert("y".into(), floats(&vec![0.; size]));
        eval_function(&v.module, func, args, false)
    };
    assert_eq!(
        run("blocks", ("bias".into(), floats(&[-10., 0., 1., 0.])), 8)
            .unwrap()
            .out_slices["y"],
        [7., 39., 84., 113., 0., 11., 40., 53.].map(Value::F32)
    );
    assert_eq!(
        run("blocks_products", ("indices".into(), ints(&[2, 4, 2])), 5)
            .unwrap()
            .out_slices["y"],
        [35., 48., 1., 4., 35.].map(Value::F32)
    );
    assert!(run("blocks_products", ("indices".into(), ints(&[8])), 1).is_err());
    assert!(!print_module(&parse_module(SRC).unwrap()).contains("_products"));
    for spec in [
        "f32, groups(0)",
        "f32, groups(3)",
        "f32, groups(2), groups(2)",
        "f32, probe(products), probe(products)",
        "bf16, probe(products)",
        "f32, probe(weights)",
        "sparse<csr>, groups(2)",
    ] {
        assert!(
            parse_module(&format!(
                "module bad v1 tensor a = contract_tensor(specialize(4,4), {spec})"
            ))
            .is_err()
        );
    }
}

const PREFETCH: &str = include_str!("../../../examples/optim/prefetch.osir");

#[test]
fn ell_calibration_validates_the_whole_search_before_timing() {
    use osir_core::parser::parse_with_algorithms;
    let m = parse_module(PREFETCH).unwrap();
    let policy = &m.schedules["product"];
    assert_eq!(policy.sample.ell_indices, Some(1024));
    assert_eq!(policy.sample.params, vec![1024]);
    assert_eq!(policy.sample_rows, [1, 17, 257]);
    assert_eq!(policy.workload.as_ref().unwrap().column_stride, Some(16));
    assert_eq!(policy.sample_functions.len(), 1);
    assert!(policy.prefetch.is_none());
    let choices = [("product".into(), "indices".into())].into();
    let selected = parse_with_algorithms(PREFETCH, "", &choices).unwrap();
    assert!(print_module(&selected).contains("hint.prefetch(idx, 64)"));
    assert!(!print_module(&m).contains("hint.prefetch"));
    for bad in [
        PREFETCH.replace("w,256", "y,256"),
        PREFETCH.replace("w,256", "unknown,256"),
        PREFETCH.replace("w,256", "w,0"),
        PREFETCH.replace("prefetch(w,256)", "reuse(scalars)"),
        PREFETCH.replace("prefetch(w,256)", "prefetch(w,256) parallel(2)"),
        PREFETCH.replace("ell,4>", "ell,4>,demand(rows)"),
        PREFETCH.replace("ell,4>", "ell,4>,fuse(bias)"),
        PREFETCH.replace("ell,4", "csr"),
        PREFETCH.replace("rows(1,17,257)", "rows(1) selection(0.5)"),
        PREFETCH.replace("column_stride(16)", "column_stride(0)"),
        PREFETCH.replace("column_stride(16)", "column_stride(64)"),
        PREFETCH.replace("column_stride(16)", "column_stride(1) column_stride(2)"),
        include_str!("../../../examples/workload.osir").replace("repetition(0.5)", "column_stride(1)"),
        PREFETCH.replace("64,256", "4294967295,4294967295"),
        PREFETCH.replace("64,256", "64,1048577").replace("1,17,257", "1"),
        PREFETCH.replace("1,17,257", "1048576"),
    ] {
        assert!(parse_module(&bad).is_err(), "{bad}");
    }
}

#[test]
fn ell_prefetch_is_guarded_and_grouped_only_for_short_contiguous_runs() {
    use osir_llvm::emit_llvm_ir;
    use osir_plan::{PlanOptions, plan_module};
    for (slice, count, grouped) in [("w", 4, true), ("idx", 16, true), ("w", 17, false), ("x", 4, false)] {
        let source = format!("module sample v1
            schedule hint {{ prefetch({slice},4294967295) }}
            tensor product using hint = contract_tensor(specialize(64,256),sparse<ell,{count}>)");
        let v = verify_module(parse_module(&source).unwrap());
        assert!(!v.has_errors());
        let plan = plan_module(&v.module, PlanOptions::default().with_cpu_threads(4));
        let ll = emit_llvm_ir(&v.module, &plan).unwrap();
        assert_eq!(ll.matches("call void @llvm.prefetch.p0").count(), 1);
        let (before, _) = ll.split_once("call void @llvm.prefetch.p0").unwrap();
        assert!(before.contains("icmp ugt i64 %pfroom"));
        assert!(before.contains("select i1 %pffits"));
        assert!(before.contains("4294967295"));
        assert_eq!(!before.contains("phi float"), grouped, "{slice} {count}");
    }
}

#[test]
fn ell_autotune_competes_with_the_baseline_and_replays_its_choice() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.osir");
    std::fs::write(&path, PREFETCH).unwrap();
    let run = |cmd| {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env("OSIRC_CACHE", dir.path())
            .args([cmd, "--threads=1"])
            .arg(&path)
            .output()
            .unwrap();
        let log = String::from_utf8(result.stderr).unwrap();
        assert!(result.status.success(), "{log}");
        (String::from_utf8(result.stdout).unwrap(), log)
    };
    let (plan, log) = run("plan");
    assert!(log.contains("ELL K=64 N=256 L=4 rows=[1, 17, 257] columns=column_stride(16)"), "{log}");
    assert!(log.contains("distinct kernels 4/4") && log.contains("finalist="), "{log}");
    let (ll, replay) = run("emit-llvm");
    assert!(replay.contains("decision cache hit"), "{replay}");
    let picked = !log.contains("selected default");
    assert_eq!(plan.contains("product: prefetch "), picked);
    assert_eq!(ll.contains("call void @llvm.prefetch.p0"), picked);
    std::fs::write(&path, PREFETCH.replace("column_stride(16)", "")).unwrap();
    let (_, uniform) = run("plan");
    assert!(uniform.contains("columns=uniform") && !uniform.contains("decision cache hit"), "{uniform}");
}

const CSR_SEARCH: &str = include_str!("../../../examples/optim/sparse.osir");

#[test]
fn csr_specialization_guards_each_row_and_preserves_stored_products() {
    use osir_core::parser::parse_with_algorithms;
    let src = CSR_SEARCH.replace("256,4096", "16,4");
    let floats = |a: &[f32]| Value::Slice(a.iter().copied().map(Value::F32).collect());
    let ints = |a: &[u32]| Value::Slice(a.iter().map(|&x|
        Value::int(i128::from(x), false, IntWidth::W32, IntSem::Wrap)).collect());
    let mut x = [1.0; 16];
    x[..4].copy_from_slice(&[-0.0, f32::INFINITY, f32::NAN, -2.0]);
    let run = |choice: &str, bad: bool| {
        let choices = if choice.is_empty() { Default::default() }
            else { [("product".into(), choice.into())].into() };
        let m = parse_with_algorithms(&src, "", &choices).unwrap();
        let core = print_module(&m);
        assert_eq!(core.contains("gamma("), matches!(choice, "fixed" | "both"));
        let v = verify_module(parse_module(&core).unwrap());
        assert!(!v.has_errors(), "{:?}", v.diagnostics);
        let mut idx = [0, 3, 3, 0, 3, 2, 0, 1, 0, 0, 3];
        if bad { idx[1] = 16; }
        eval_function(&v.module, "product", [
            ("x".into(), floats(&x)), ("w".into(), floats(&[1.,2.,3.,1.,1.,1.,1.,0.,1.,1.,1.])),
            ("ptr".into(), ints(&[1,5,5,7,11])), ("idx".into(), ints(&idx)),
            ("y".into(), floats(&[0.;4])),
        ].into(), false).map(|r| r.out_slices["y"].iter().map(|v| {
            let Value::F32(f) = v else { panic!() };
            f.to_bits()
        }).collect::<Vec<_>>())
    };
    let expected = run("", false).unwrap();
    assert_eq!(&expected[..2], &[(-12f32).to_bits(), 0]);
    assert!(expected[2..].iter().all(|&b| f32::from_bits(b).is_nan()));
    for choice in ["fixed", "ahead", "both"] {
        assert_eq!(run(choice, false).unwrap(), expected);
        assert!(run(choice, true).is_err());
    }
}

#[test]
fn csr_calibration_checks_alternatives_and_invalidates_changed_lengths() {
    for invalid in [
        CSR_SEARCH.replace("sparse_rows(4,4,0,8)", ""),
        CSR_SEARCH.replace("4,4,0,8", "257"),
        CSR_SEARCH.replace("sparse,4", "sparse,0"),
        CSR_SEARCH.replace("sparse,4", "sparse,257"),
        CSR_SEARCH.replace("idx,32", "y,32"),
        CSR_SEARCH.replace("idx,32)", "idx,32) parallel(2)"),
        CSR_SEARCH.replace("256,4096", "256,2097152"),
        "module t v1 schedule f { specialize(sparse,4) } schedule tune { autotune(algorithms(f),rows(1)) }
            pipeline g using tune = graph(8) { y = abs(x) output(y) }".into(),
        CSR_SEARCH.replace("sparse<csr>", "sparse<ell,4>"),
        CSR_SEARCH.replace("sparse<csr>", "sparse<csr>,demand(rows)"),
        "module t v1 schedule f { specialize(sparse,4) } tensor x using f = contract_tensor(specialize(4,4),f32)".into(),
    ] {
        assert!(parse_module(&invalid).is_err(), "{invalid}");
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("csr.osir");
    let run = |source: &str, cmd| {
        std::fs::write(&path, source).unwrap();
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_osirc"))
            .env("OSIRC_CACHE", dir.path()).args([cmd, "--threads=1"]).arg(&path).output().unwrap();
        let log = String::from_utf8(result.stderr).unwrap();
        assert!(result.status.success() && !log.contains("reverting"), "{log}");
        (String::from_utf8(result.stdout).unwrap(), log)
    };
    let sample = CSR_SEARCH.replace("256,4096","256,257");
    let (plan, log) = run(&sample, "plan");
    assert!(log.contains("entries=1028") && log.contains("distinct kernels 4/4") && log.contains("finalist="), "{log}");
    let (ir, replay) = run(&sample, "emit-llvm");
    assert!(replay.contains("decision cache hit"), "{replay}");
    assert_eq!(plan.contains("specialize(sparse,4)"), log.contains("selected fixed") || log.contains("selected both"));
    assert_eq!(ir.contains("call void @llvm.prefetch"), log.contains("selected ahead") || log.contains("selected both"));
    let (_, changed) = run(&sample.replace("4,4,0,8","0"), "plan");
    assert!(changed.contains("entries=0") && !changed.contains("decision cache hit") && changed.contains("finalist="), "{changed}");
}
