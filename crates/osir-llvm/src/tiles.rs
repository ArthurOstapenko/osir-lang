//! Guarded lowering for the closed relative_attention pipeline. Selection
//! depends on parser provenance, never on a user-chosen function name.
use std::collections::BTreeSet;
use std::fmt::Write;

pub fn emit(
    name: &str,
    [h, d, b]: [u64; 3],
    threads: u32,
    interleave: u32,
    vector: bool,
    decls: &mut BTreeSet<String>,
) -> String {
    let mut checks = String::new();
    for (i, (arg, expected)) in [
        ("nq", "%full"),
        ("nk", "%full"),
        ("npk", "$WEIGHTS"),
        ("npq", "$WEIGHTS"),
        ("ni", "%len"),
        ("nv", "%full"),
        ("ny", "%full"),
    ]
    .iter()
    .enumerate()
    {
        let prev = if i == 0 {
            String::new()
        } else {
            (i - 1).to_string()
        };
        writeln!(
            checks,
            "  %valid{i} = icmp eq i64 %{arg},{expected}\n  %ok{i} = and i1 %ok{prev},%valid{i}"
        )
        .unwrap();
    }
    let mut load = String::new();
    let mut store = String::new();
    for (i, arg) in [
        "xq", "xk", "pk", "pq", "idx", "v", "y", "n", "scale", "sorted",
    ]
    .iter()
    .enumerate()
    {
        let ty = match *arg {
            "n" => "i64",
            "scale" => "float",
            "sorted" => "i1",
            _ => "ptr",
        };
        let gep = format!("  %slot{i} = getelementptr i64,ptr %args,i64 {i}");
        writeln!(store, "{gep}\n  store {ty} %{arg},ptr %slot{i},align 8").unwrap();
        writeln!(load, "{gep}\n  %{arg} = load {ty},ptr %slot{i},align 8").unwrap();
    }
    decls.extend(include_str!("tiles/common.inc").lines().map(str::to_owned));
    let mut ir = if vector {
        crate::generic::attention_kernels(decls);
        include_str!("tiles/vector.ll").to_string()
    } else {
        sme(b, interleave, decls)
    };
    ir.push_str(include_str!("tiles/guard.ll"));
    ir = ir
        .replace("$CHECK", &checks)
        .replace("$LOAD", &load)
        .replace("$STORE", &store)
        .replace("$FN", name);
    for (key, n) in [
        ("$HEADS", h),
        ("$PITCH", b + 16),
        ("$SPACE", 2 * d + b + 16 + 6),
        ("$FIXED", 6 * (b + 16)),
        ("$THREADS", threads as u64),
        ("$WEIGHTS", h * d * b),
        ("$TILE", d * 32),
        ("$HALF", d * 16),
        ("$STRIP", d + 64 + b),
        ("$BIAS", 32 * b),
        ("$B", b),
        ("$W", h * d),
        ("$D", d),
    ] {
        ir = ir.replace(key, &n.to_string());
    }
    ir
}

fn sme(b: u64, interleave: u32, decls: &mut BTreeSet<String>) -> String {
    decls.extend(
        include_str!("tiles/declarations.inc")
            .lines()
            .map(str::to_owned),
    );
    decls.insert(include_str!("tiles/matrix.ll").into());
    let mut exp = include_str!("tiles/softmax.ll").to_string();
    for (key, value) in [
        ("LOG", std::f64::consts::LOG2_E),
        ("HI", 0.693359375),
        ("LO", -0.000212194440),
        ("C0", 0.00019875691500),
        ("C1", 0.0013981999507),
        ("C2", 0.0083334519073),
        ("C3", 0.041665795894),
        ("C4", 0.16666665459),
        ("C5", 0.50000001201),
    ] {
        exp = exp.replace(
            &format!("${key}"),
            &format!("0x{:016X}", (value as f32 as f64).to_bits()),
        );
    }
    // Each policy needs a distinct normalization loop. Share the polynomial.
    decls.insert(exp);
    let mut normalize = include_str!("tiles/normalize.ll").to_string();
    let mut symbol = "osir.tile.normalize".to_owned();
    let mut hint = String::new();
    if interleave != 0 {
        let id = 200 + interleave;
        decls.insert(format!(
            r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.unroll.count", i32 {interleave}}}}}"#
        ));
        hint = format!(", !llvm.loop !{id}");
        symbol += &format!(".u{interleave}");
        normalize = normalize.replace("osir.tile.normalize", &symbol);
    }
    decls.insert(normalize.replace("$UNROLL", &hint));
    let mut gather = String::new();
    for i in 0..4 {
        let prev = if i == 0 {
            "poison".into()
        } else {
            format!("%bias{}", i - 1)
        };
        writeln!(
            gather,
            "  %idx{i} = getelementptr i32,ptr %ip,i64 {}
  %b{i} = load i32,ptr %idx{i},align 4
  %r{i} = zext i32 %b{i} to i64
  %c{i} = getelementptr float,ptr %c,i64 %r{i}
  %a{i} = add i64 %r{i},{}
  %p{i} = getelementptr float,ptr %pp,i64 %a{i}
  %cv{i} = load float,ptr %c{i},align 4
  %pv{i} = load float,ptr %p{i},align 4
  %s{i} = fadd float %cv{i},%pv{i}
  %bias{i} = insertelement <4 x float> {prev},float %s{i},i32 {i}",
            -(i as i64),
            i * b
        )
        .unwrap();
    }
    let rows = if interleave == 0 {
        include_str!("tiles/score_rows.inc")
    } else {
        include_str!("tiles/overlap.inc")
    };
    include_str!("tiles/relative.ll")
        .replace("$ROWS", rows)
        .replace("$UNROLL", &hint)
        .replace("osir.tile.normalize", &symbol)
        .replace("$GATHER", &gather)
}
