use osir_core::parse_module;
use osir_llvm::emit_llvm_ir;
use osir_plan::{CpuSchedule, CpuVariant, PlanOptions, plan_module, row_kernel};
use osir_verify::verify_module;
use std::{fs, path::PathBuf, process::Command};

const SEARCH: &str = include_str!("../../../examples/vector_search.osir");
const MLP: &str = include_str!("../../../examples/mlp_relu.osir");

fn variant(dim: u32, rows: u32, threads: u32, width: u32) -> CpuVariant {
    CpuVariant {
        dim,
        rows,
        schedule: CpuSchedule {
            affinity: Default::default(),
            threads,
            parts_per_thread: if threads > 1 { 4 } else { 0 },
            width,
            interleave: if width == 8 { 2 } else { 0 },
        },
    }
}

#[test]
fn profiles_are_structural_and_exclude_strict_reductions() {
    let m = parse_module(&MLP.replace("dense_relu", "renamed")).unwrap();
    assert_eq!(row_kernel(&m, &m.functions[0]), Some(false));
    assert_eq!(row_kernel(&m, &m.functions[1]), None);
    let strict_src = SEARCH.replace("reassoc(ulp=4)", "ieee754");
    assert!(parse_module(&strict_src).unwrap_err().message.contains("autotune"));
    let strict = parse_module(strict_src.split_once("schedule tune_rows").unwrap().0).unwrap();
    assert_eq!(row_kernel(&strict, &strict.functions[0]), None);
    let m = parse_module(SEARCH).unwrap();
    assert_eq!(row_kernel(&m, &m.functions[0]), Some(true));
}

#[test]
fn llvm_dispatch_preserves_explicit_dimension_and_fallback() {
    let res = verify_module(parse_module(SEARCH).unwrap());
    assert!(!res.has_errors());
    let m = res.module;
    let mut plan = plan_module(&m, PlanOptions::default().with_cpu_threads(8));
    plan.functions[0].cpu_variants = vec![
        variant(3, 2, 1, 4),
        variant(3, 3, 1, 4),
        variant(4, 4, 2, 8),
        variant(7, 1, 1, 1),
    ];
    let ir = emit_llvm_ir(&m, &plan).unwrap();
    assert_eq!(
        ir.matches("define internal void @batch_dot_f32.cpu0(")
            .count(),
        1
    );
    assert!(!ir.contains("@batch_dot_f32.cpu3("));
    assert!(ir.contains("zext i64 %dim to i128"));
    assert!(ir.contains("udiv i64 %scores_len, 8"));
    assert!(ir.contains("llvm.loop.interleave.count\", i32 2"));
    assert!(ir.contains("llvm.loop.vectorize.width\", i32 8"));
    assert!(ir.contains("llvm.loop.vectorize.enable\", i1 false"));
    assert!(ir.contains("call void @batch_dot_f32.default("));
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cpu_dispatch");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("search.ll"), ir).unwrap();
    fs::write(
        dir.join("driver.c"),
        r#"
#include <stdint.h>
void batch_dot_f32(const float*,int64_t,const float*,int64_t,float*,int64_t,int64_t);
int main(void) {
    float x[]={1,2,3,4,5,6,7}, w[64], y[8];
    for(int i=0;i<64;i++) w[i]=i%5-2;
    for(int d=1;d<=7;d++) for(int n=0;n<=7;n++) {
        for(int i=0;i<8;i++) y[i]=-999;
        batch_dot_f32(x,7,w,64,y,n,d);
        for(int i=0;i<n;i++) {
            float sum=0;
            for(int j=0;j<d;j++) sum+=x[j]*w[d*i+j];
            if(y[i]!=sum) return 1;
        }
        if(y[n]!=-999) return 2;
    }
    return 0;
}
"#,
    )
    .unwrap();
    let status = Command::new("clang")
        .current_dir(&dir)
        .args([
            "-O3",
            "-pthread",
            "-Wno-override-module",
            "driver.c",
            "search.ll",
        ])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../runtime/osir_rt.c"
        ))
        .args(["-o", "run"])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(Command::new(dir.join("run")).status().unwrap().success());
}

#[test]
fn cli_calibrates_reuses_and_rejects_stale_profiles() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("calibrate_rows");
    fs::create_dir_all(&dir).unwrap();
    let src = dir.join("rows.osir");
    let file = dir.join("schedule.txt");
    fs::write(&src, MLP).unwrap();
    let cli = env!("CARGO_BIN_EXE_osirc");
    let output = Command::new(cli)
        .args([
            "tune-cpu",
            "--threads=2",
            "--function=dense_relu",
            "--shapes=7x513",
            "-o",
        ])
        .arg(&file)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Sin volumetría, la salida y el perfil son los de siempre: todas las formas.
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("7x513: ") && stdout.lines().count() == 1, "{stdout}");
    let text = fs::read_to_string(&file).unwrap();
    assert!(text.lines().nth(2).unwrap().starts_with("7 513 "));
    assert_eq!(profile_shapes(&file), vec![(7, 513)]);
    let invoke = |arg: &str| {
        let run = Command::new(cli)
            .args(["plan", arg])
            .arg(format!("--cpu-profile={}", file.display()))
            .arg(&src)
            .output()
            .unwrap();
        assert!(run.status.success());
        (
            String::from_utf8(run.stdout).unwrap(),
            String::from_utf8(run.stderr).unwrap(),
        )
    };
    assert!(invoke("--threads=2").1.is_empty());
    // Use fixed measurements to test a winner independently of host load.
    let header = text.lines().take(2).collect::<Vec<_>>().join("\n");
    fs::write(
        &file,
        format!("{header}\n7 513 1 100 120 80 90 100 120 80 90 100 120 80 90\n8 513 1 100 120 80 90 100 120 80 90 100 120 80 90\n"),
    )
    .unwrap();
    let selected = invoke("--threads=2").0;
    assert!(selected.contains("dim: 7, rows: 513, strategy: default"));
    assert!(!selected.contains("dim: 7, rows: 513, threads: 1"));
    assert!(selected.contains("dim: 8, rows: 513, threads: 1"));
    assert!(selected.contains("source: profile"));
    assert!(invoke("--threads=1").1.contains("ignoring CPU profile"));
    fs::write(&src, format!("{MLP}\n; changed source\n")).unwrap();
    let (plan, warning) = invoke("--threads=2");
    assert!(!plan.contains("cpu_variants:"));
    assert!(warning.contains("ignoring CPU profile"));
}

/// La medida de los gathers entra en la clave del perfil. En una CPU donde sale ajustada cambiaba de un
/// proceso a otro, y el siguiente ignoraba el perfil recién calibrado. Aquí cambia siempre: la sonda la
/// contesta un `clang` falso, que una vez dice que pierden y a la siguiente que ganan.
#[test]
#[cfg(target_arch = "x86_64")]
fn a_profile_survives_a_gather_probe_that_changes_its_mind() {
    let found = Command::new("sh").args(["-c", "command -v clang"]).output().unwrap();
    if !found.status.success() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let (dir, probes) = (tmp.path(), tmp.path().join("medidas"));
    fs::create_dir(dir.join("bin")).unwrap();
    let fake = dir.join("bin/clang");
    let script = r#"#!/bin/sh
exe() { printf '#!/bin/sh\necho %s\n' "$2" > "$1"; chmod +x "$1"; }
case " $* " in
*" g.c -o g.s "*) echo vgather > g.s ;;
*" g.c -o sin "*) exe sin 100 ;;
*" g.c -o con "*) echo >> MEDIDAS; exe con $(($(wc -l < MEDIDAS) % 2 * 150 + 50)) ;;
*) exec CLANG "$@" ;;
esac
"#;
    let script = script.replace("MEDIDAS", probes.to_str().unwrap()).replace("CLANG", String::from_utf8_lossy(&found.stdout).trim());
    fs::write(&fake, script).unwrap();
    fs::set_permissions(&fake, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    fs::write(dir.join("rows.osir"), MLP).unwrap();
    let path = format!("{}:{}", dir.join("bin").display(), std::env::var("PATH").unwrap());
    let osirc = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_osirc"))
            .current_dir(dir)
            .env("PATH", &path)
            .env("HOME", dir)
            .env_remove("XDG_CACHE_HOME")
            .env_remove("OSIRC_GATHER")
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    osirc(&["tune-cpu", "--threads=2", "--function=dense_relu", "--shapes=7x513", "-o", "p.txt", "rows.osir"]);
    for _ in 0..2 {
        assert_eq!(osirc(&["plan", "--threads=2", "--cpu-profile=p.txt", "rows.osir"]), "");
    }
    assert_eq!(fs::read_to_string(&probes).unwrap().lines().count(), 1);
}

fn profile_shapes(file: &PathBuf) -> Vec<(u32, u32)> {
    let text = fs::read_to_string(file).unwrap();
    let shape = |l: &str| {
        let mut f = l.split_whitespace().map(|x| x.parse().unwrap());
        (f.next().unwrap(), f.next().unwrap())
    };
    text.lines().skip(2).map(shape).collect()
}

fn tune(src: &str, name: &str, shapes: &str) -> (std::process::Output, PathBuf) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::create_dir_all(&dir).unwrap();
    let (input, file) = (dir.join("rows.osir"), dir.join("schedule.txt"));
    fs::write(&input, src).unwrap();
    let _ = fs::remove_file(&file);
    let output = Command::new(env!("CARGO_BIN_EXE_osirc"))
        .args(["tune-cpu", "--threads=2", "--function=dense_relu"])
        .arg(format!("--shapes={shapes}"))
        .arg("-o")
        .arg(&file)
        .arg(&input)
        .output()
        .unwrap();
    (output, file)
}

/// `MLP` con una pista tras `%d = slice.len(x)`.
fn mlp_with(hint: &str) -> String {
    let with = MLP.replacen("  %d = slice.len(x)\n", &format!("  %d = slice.len(x)\n  {hint}\n"), 1);
    assert!(with.contains(hint));
    with
}

#[test]
fn volume_keeps_shapes_outside_the_declared_range_out_of_the_profile() {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let (output, file) = tune(
        &mlp_with("hint.volume(%d, 8..4096)"),
        "calibrate_volume",
        "7x513,8x513,4096x2,4097x1",
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    // Dice qué recorta y por qué, como la tabla de `osirc plan`.
    for line in [
        "# Volumetría de las formas que calibra tune-cpu",
        "# dense_relu",
        "#   dim (`%d`, la K de `fold 0..%d`): 8..4096, de hint.volume(%d, 8..4096)",
        "#   filas (longitud de `y`): sin volumetría declarada",
        "#   formas que no se calibran (2 de 4):",
        "#     forma   por qué",
        "#     7×513   dim = 7 cae fuera de 8..4096",
        "#     4097×1  dim = 4097 cae fuera de 8..4096",
    ] {
        assert!(stdout.lines().any(|l| l == line), "{line}\n{stdout}");
    }
    let measured: Vec<_> = stdout.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(measured.len(), 2, "{stdout}");
    assert!(measured[0].starts_with("8x513: ") && measured[1].starts_with("4096x2: "), "{stdout}");
    // Las formas recortadas no están en el perfil, y el perfil vale para `plan`.
    assert_eq!(profile_shapes(&file), vec![(8, 513), (4096, 2)]);
    let src = file.with_file_name("rows.osir");
    let plan = Command::new(env!("CARGO_BIN_EXE_osirc"))
        .args(["plan", "--threads=2"])
        .arg(format!("--cpu-profile={}", file.display()))
        .arg(&src)
        .output()
        .unwrap();
    assert!(plan.status.success() && plan.stderr.is_empty());
    let plan = String::from_utf8(plan.stdout).unwrap();
    assert!(plan.contains("`osirc tune-cpu` no calibra formas con dim fuera de 8..4096"), "{plan}");
}

#[test]
fn volume_on_rows_and_nothing_left_to_calibrate() {
    // Sin formas dentro de la volumetría no compila nada ni escribe el perfil.
    let src = mlp_with("%n = slice.len(y)\n  hint.volume(%n, 1000..2000)");
    let (output, file) = tune(&src, "calibrate_volume_rows", "7x513,16384x4");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(1), "{stdout}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("todas las formas pedidas caen fuera de la volumetría declarada"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!file.exists());
    assert!(stdout.contains("#   dim (`%d`, la K de `fold 0..%d`): sin volumetría declarada\n"), "{stdout}");
    assert!(stdout.contains("#   filas (`%n = slice.len(y)`): 1000..2000, de hint.volume(%n, 1000..2000)\n"), "{stdout}");
    assert!(stdout.contains("#     7×513    513 filas caen fuera de 1000..2000 (`%n`)\n"), "{stdout}");
    assert!(stdout.contains("#     16384×4  4 filas caen fuera de 1000..2000 (`%n`)\n"), "{stdout}");
    // Una volumetría que lo abarca todo no recorta nada y lo dice.
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let (output, file) = tune(&mlp_with("hint.typical_range(%d, 1..16384)"), "calibrate_volume_all", "7x513");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    assert!(stdout.contains("#   formas que no se calibran: ninguna (la forma pedida cae en la volumetría)\n7x513: "), "{stdout}");
    assert_eq!(profile_shapes(&file), vec![(7, 513)]);
}

#[test]
fn author_strategy_roundtrips_and_dispatches_only_for_exact_shapes() {
    let source = MLP.replacen("cpu = default", "cpu = serial", 1).replacen(
        "cpu = default",
        "cpu = split",
        1,
    );
    let parsed = parse_module(&source).unwrap();
    let printed = osir_core::print_module(&parsed);
    assert!(printed.contains("hint.strategy(cpu = serial, dim = 7, rows = 513)"));
    let res = verify_module(parse_module(&printed).unwrap());
    assert!(!res.has_errors(), "{:?}", res.diagnostics);
    let options = PlanOptions::default().with_cpu_threads(8);
    let mut plan = plan_module(&res.module, options);
    plan.functions[0].add_profile(vec![variant(7, 513, 2, 8)]);
    let rules = &plan.functions[0].cpu_variants;
    assert_eq!(rules.len(), 2);
    assert_eq!(rules[0].schedule.threads, 1);
    assert_eq!(rules[1].schedule.threads, 8);
    assert_eq!(rules[1].schedule.parts_per_thread, 1);
    assert!(plan.to_yaml().contains("source: author"));
    let ir = emit_llvm_ir(&res.module, &plan).unwrap();
    assert!(ir.contains("zext i64 %d to i128"));
    assert_eq!(ir.matches("switch i128 %shape").count(), 1);
    assert!(ir.contains(&format!("i128 {}, label %variant0", (7u128 << 64) | 513)));
    assert!(ir.contains("call void @dense_relu.default("));
    let m = parse_module(MLP).unwrap();
    let base = emit_llvm_ir(&m, &plan_module(&m, options)).unwrap();
    assert!(!base.contains("@dense_relu.default("));
}

#[test]
fn reject_invalid_strategy_scope_shape_or_algorithm() {
    for invalid in [
        "cpu = unknown",
        "cpu = serial, dim = 0, rows = 5",
        "cpu = split, dim = 4294967296, rows = 1",
    ] {
        let s = MLP.replace("cpu = default, dim = 7, rows = 513", invalid);
        assert!(parse_module(&s).is_err());
    }
    for s in [
        MLP.replace("dim = 7, rows = 513", "dim = 16384, rows = 4"),
        MLP.replace(
            "    %base =",
            "    hint.strategy(cpu = split, dim = 1, rows = 1)\n    %base =",
        ),
        MLP.split_once("schedule tune_rows").unwrap().0.replace("reassoc(ulp=4)", "ieee754"),
    ] {
        let res = verify_module(parse_module(&s).unwrap());
        assert!(
            res.diagnostics
                .iter()
                .any(|d| d.message.contains("CPU strategy"))
        );
    }
}

#[test]
fn local_schedule_only_overrides_the_exact_shape() {
    let source = SEARCH.replace(
        "schedule tune_rows {",
        "schedule tune_rows {
        for_shape(64,65536,threads(2),parts(2),widths(4),interleave(2))
        for_shape(8,65536,threads(1))",
    );
    let m = parse_module(&source).unwrap();
    let mut p = plan_module(&m, PlanOptions::default().with_cpu_threads(4));
    p.functions[0].add_profile(vec![variant(64, 65536, 1, 1), variant(64, 65537, 1, 8)]);
    let local = p.functions[0]
        .cpu_variants
        .iter()
        .find(|v| v.dim == 64 && v.rows == 65536)
        .unwrap();
    assert_eq!(
        (
            local.schedule.threads,
            local.schedule.parts_per_thread,
            local.schedule.width,
            local.schedule.interleave
        ),
        (2, 2, 4, 2)
    );
    assert_eq!(p.functions[0].cpu_variants.len(), 3);
    assert!(p.to_yaml().contains("source: profile"));
    assert!(p.to_yaml().contains("source: author"));
    let ir = emit_llvm_ir(&m, &p).unwrap();
    assert_eq!(
        ir.matches(&format!("i128 {}, label", (64u128 << 64) | 65536))
            .count(),
        1
    );
    assert!(ir.contains("call void @batch_dot_f32.default("));
    let limited = plan_module(&m, PlanOptions::default().with_cpu_threads(1));
    assert_eq!(limited.functions[0].cpu_variants.len(), 1);
    assert_eq!(limited.functions[0].cpu_variants[0].dim, 8);
    p.functions[0].drop_cpu_hints("test");
    assert!(!p.functions[0].is_author_variant(64, 65536));
    assert!(p.functions[0].cpu_variants.is_empty());
    assert!(parse_module(&source.replace("reassoc(ulp=4)", "ieee754")).is_err());
    for bad in [
        "for_shape(64,65536,threads(1))",
        "for_shape(1,1,threads(1,2))",
        "for_shape(1,1,threads(4),parts(17))",
        "for_shape(2,2,widths(4))",
        "for_shape(1,1,threads(1),interleave(3))",
    ] {
        assert!(
            parse_module(&source.replace(
                "schedule tune_rows {",
                &format!("schedule tune_rows {{ {bad}")
            ))
            .is_err(),
            "{bad}"
        );
    }
    assert!(
        parse_module(&MLP.replace(
            "schedule tune_rows {",
            "schedule tune_rows { for_shape(7,513,threads(1))"
        ))
        .is_err()
    );
}

#[test]
fn nested_row_folds_share_work_without_splitting_a_row() {
    let source = "module t.nested v1
fn f<X, Y>(x: slice<X, shr, f32<ieee754>>, y: slice<Y, mut, f32<ieee754>>, n: u64<wrap>, sy: st<Y>) -> (sy': st<Y>)
where disjoint(X, Y)
{
  %r = par_for<Y>(out = (y, sy)) |%i| {
    %a = fold<+, f32<ieee754>>(0..n, init = 0.0:f32<ieee754>) |%j| {
      %b = fold<+, f32<ieee754>>(0..n, init = 0.0:f32<ieee754>) |%k| {
        %z = u64.add<wrap>(%j, %k)
        yield x[%z]
      }
      yield %b
    }
    yield %a
  }
  return (%r)
}";
    let check = |src: &str, threads| {
        let res = verify_module(parse_module(src).unwrap());
        assert!(!res.has_errors(), "{:?}", res.diagnostics);
        let plan = plan_module(&res.module, PlanOptions::default().with_cpu_threads(threads));
        let ll = emit_llvm_ir(&res.module, &plan).unwrap();
        ll.lines().any(|l| l.contains("lshr i64 %gper") && l.ends_with(", 2"))
    };
    assert!(check(source, 4));
    assert!(!check(source, 1));
    assert!(!check(SEARCH, 4));
}
