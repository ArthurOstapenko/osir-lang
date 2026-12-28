//! Offline CPU calibration. Profiles are data only. No benchmark or file access
//! occurs in the generated inference path.
use crate::tiempos::Tiempos;
use osir_core::parse_module;
use osir_llvm::emit_llvm_ir;
use osir_plan::{PlanOptions, plan_module};
use osir_verify::verify_module;
use std::collections::{BTreeSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::io::{Error, Result};
use std::process::Command;
use std::sync::OnceLock;
use std::{env, fs, path::PathBuf};

pub const RUNTIME: &str = concat!(
    include_str!("../../../runtime/osir_rt.c"),
    "\n",
    include_str!("../../../runtime/osir_amx.c")
);
pub const ARCH_FLAG: &str = if cfg!(target_arch = "x86_64") {
    "-march=native"
} else {
    "-mcpu=native"
};
const LIMIT: usize = 64;

/// Las banderas de clang para la CPU en que corre osirc, que es para la que se compila:
/// `-march=native` (`-mcpu=native` en ARM) y, si en esta CPU pierden, sin gathers
/// (`tune_gather::native_gather`). Con AVX512-FP16, además, si clang sabe usarlo (`osir_llvm::half_flags`).
pub fn arch_flags() -> &'static [&'static str] {
    static FLAGS: OnceLock<Vec<&'static str>> = OnceLock::new();
    FLAGS.get_or_init(|| {
        let mut flags = vec![ARCH_FLAG];
        if !crate::tune_gather::native_gather() {
            flags.push("-mno-gather");
        }
        flags.extend(osir_llvm::half_flags());
        flags
    })
}

/// Lo mismo para el enlazador, que con `-flto` es quien genera el código. En macOS clang no se lo
/// dice, y sin esto un ejecutable sale para un M1: sin SME2, `i8mm` ni `bf16`, y con un error si
/// el programa los usa. `None` si no hace falta (en Linux lo pasa clang) o no se sabe.
pub fn linker_arch_flag() -> Option<&'static str> {
    static FLAG: OnceLock<Option<String>> = OnceLock::new();
    FLAG.get_or_init(|| {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let out = Command::new("clang").args(arch_flags()).args(["-###", "-c", "-x", "ir", "-", "-o", "-"]).output().ok()?;
        target_cpu(&String::from_utf8_lossy(&out.stderr)).map(|cpu| format!("-Wl,-mcpu,{cpu}"))
    })
    .as_deref()
}

/// La CPU que `clang -###` dice que usará en lugar de `native`.
fn target_cpu(invocation: &str) -> Option<&str> {
    let (_, rest) = invocation.split_once("\"-target-cpu\" \"")?;
    rest.split_once('"').map(|(cpu, _)| cpu).filter(|cpu| !cpu.is_empty())
}

#[test]
fn reads_the_cpu_clang_resolves() {
    assert_eq!(target_cpu(r#" "clang" "-cc1" "-target-cpu" "apple-m4" "-target-feature" "+sme""#), Some("apple-m4"));
    assert_eq!(target_cpu("error: unknown argument"), None);
    assert_eq!(target_cpu(r#""-target-cpu" """#), None);
}

/// La CPU en que corre osirc, que es para la que se compila (`-mcpu=native`), tiene SME
/// con vectores de streaming de 512 bits, los del núcleo de `FMOPA` de los productos de
/// matrices (el M4). Se decide aquí, al compilar: el código no lleva guarda.
/// `OSIRC_SME=no` lo apaga (para medir o probar el micronúcleo de NEON).
pub fn native_sme() -> bool {
    if !cfg!(target_arch = "aarch64") || std::env::var("OSIRC_SME").is_ok_and(|v| v == "no") {
        return false;
    }
    if cfg!(target_os = "macos") {
        return sysctl(c"hw.optional.arm.FEAT_SME") == Some(1)
            && sysctl(c"hw.optional.arm.sme_max_svl_b") == Some(64);
    }
    cpuinfo_has("sme") && fs::read_to_string("/proc/sys/abi/sme_default_vector_length").is_ok_and(|s| s.trim() == "64")
}

/// Además tiene SME2 (`LUTI4` y los `FMLA` de varios vectores sobre ZA).
pub fn native_sme2() -> bool {
    native_sme()
        && if cfg!(target_os = "macos") {
            sysctl(c"hw.optional.arm.FEAT_SME2") == Some(1)
        } else {
            cpuinfo_has("sme2")
        }
}

/// El código es para esta CPU: con SME, los productos de matrices van con `FMOPA`.
pub fn use_native_sme(plan: &mut osir_plan::ModulePlan) {
    if plan.options.arch != osir_plan::CpuArch::Host { return; }
    static FEATURES: OnceLock<(bool,bool)> = OnceLock::new();
    let (sme, sme2) = *FEATURES.get_or_init(|| (native_sme(), native_sme2()));
    if !sme { return; }
    for p in &mut plan.functions {
        p.gemm_sme = p.auto_gemm;
        p.gemm_sme2 = p.auto_gemm && sme2;
    }
}

/// Un entero de `sysctl`. Preguntar con el programa `sysctl` costaba 1,5 ms por dato.
#[cfg(target_os = "macos")]
fn sysctl(name: &std::ffi::CStr) -> Option<u64> {
    // Los hay de 4 y de 8 bytes, y en los dos casos el primero es el de menos peso.
    let (mut v, mut n) = (0u64, size_of::<u64>());
    // SAFETY: el nombre acaba en 0 y `n` es el tamaño de `v`.
    let r = unsafe { libc::sysctlbyname(name.as_ptr(), (&raw mut v).cast(), &mut n, std::ptr::null_mut(), 0) };
    (r == 0).then_some(v)
}

#[cfg(not(target_os = "macos"))]
fn sysctl(_: &std::ffi::CStr) -> Option<u64> {
    None
}

fn cpuinfo_has(feature: &str) -> bool {
    fs::read_to_string("/proc/cpuinfo").is_ok_and(|s| {
        s.lines().any(|l| l.starts_with("Features") && l.split_whitespace().any(|w| w == feature))
    })
}

// Read the same sharing lists used by the Linux worker pool. A cpuset
// may contain only part of a group, or exclude the first CPU in its list.
#[cfg(target_os = "linux")]
fn topology() -> Option<(usize, usize, u64)> {
    let status = fs::read_to_string("/proc/thread-self/status").ok()?;
    let cpus = status.lines().find_map(|s| s.strip_prefix("Cpus_allowed_list:"))?.trim();
    let mut groups = BTreeSet::new();
    let mut hash = DefaultHasher::new();
    let mut count = 0;
    for range in cpus.split(',') {
        let (lo, hi) = range.split_once('-').unwrap_or((range, range));
        let hi: usize = hi.parse().ok()?;
        if hi >= libc::CPU_SETSIZE as usize {
            return None;
        }
        for cpu in lo.parse::<usize>().ok()?..=hi {
            let root = format!("/sys/devices/system/cpu/cpu{cpu}");
            let index = (0..16).find(|i| {
                fs::read_to_string(format!("{root}/cache/index{i}/level"))
                    .is_ok_and(|s| s.trim() == "3")
            })?;
            let group = fs::read_to_string(format!("{root}/cache/index{index}/shared_cpu_list")).ok()?;
            let core = fs::read_to_string(format!("{root}/topology/thread_siblings_list")).ok()?;
            (cpu, &group, core).hash(&mut hash);
            groups.insert(group);
            count += 1;
        }
    }
    Some((count, groups.len(), hash.finish()))
}

#[cfg(not(target_os = "linux"))]
fn topology() -> Option<(usize, usize, u64)> {
    None
}

fn placement() -> Option<(usize, usize, u64)> {
    static TOPOLOGY: OnceLock<Option<(usize, usize, u64)>> = OnceLock::new();
    *TOPOLOGY.get_or_init(topology)
}

pub(super) fn affinity_key() -> String {
    format!(
        "topology={:?} quota={:?} active={:?} threads={:?}",
        placement(),
        fs::read_to_string("/sys/fs/cgroup/cpu.max").ok(),
        env::var("OSIR_MAX_ACTIVE_THREADS").ok(),
        env::var("OSIR_ENV_CPU_THREADS").ok()
    )
}

pub(super) fn effective_affinity(policy: osir_core::CpuAffinity) -> osir_core::CpuAffinity {
    use osir_core::CpuAffinity::*;
    if policy == System {
        return System;
    }
    match placement() {
        Some((2.., 2.., _)) => policy,
        Some((2.., 1, _)) => L3,
        _ => System,
    }
}

type Shape = (u32, u32);

pub(super) fn signature(kind: &str, threads: u32) -> Result<String> {
    let output = Command::new("clang")
        .args(["-###", "-O3"])
        .args(arch_flags())
        .args(["-S", "-x", "c", "-", "-o", "-"])
        .output()?;
    let text = String::from_utf8_lossy(&output.stderr);
    let cpu = text
        .split_once("\"-target-cpu\" \"")
        .and_then(|(_, v)| v.split('"').next())
        .filter(|s| !s.is_empty() && *s != "generic" && output.status.success())
        .ok_or_else(|| Error::other("cannot identify clang native CPU"))?;
    let mut hash = DefaultHasher::new();
    fs::read(env::current_exe()?)?.hash(&mut hash);
    // xcrun puede anteponer avisos con hora y PID al cambiar TMPDIR.
    // La identidad es la versión de clang y su destino, nunca esos avisos.
    for line in text.lines().filter(|l| l.contains("clang version ") || l.starts_with("Target:")).take(2) {
        line.hash(&mut hash);
    }
    for feature in text.split("\"-target-feature\" \"").skip(1) {
        feature.split('"').next().hash(&mut hash);
    }
    Ok(format!(
        "{kind} {cpu} threads={threads} build={:016x}",
        hash.finish()
    ))
}

pub(super) fn valid_shape((d, n): Shape) -> bool {
    (1..=1048576).contains(&d)
        && (1..=1048576).contains(&n)
        && u64::from(d) * u64::from(n) <= 33554432
}

fn winners(profile: &str, key: &str) -> Result<Vec<Shape>> {
    let mut lines = profile.lines();
    if lines.next() != Some(key) {
        return Err(Error::other(
            "incompatible CPU, threads, build or profile version",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut accepted = Vec::new();
    for line in lines {
        let invalid = || Error::other("invalid dot-ReLU measurements");
        let mut fields = line.split_whitespace();
        let shape = (
            fields
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(invalid)?,
            fields
                .next()
                .and_then(|x| x.parse().ok())
                .ok_or_else(invalid)?,
        );
        if !valid_shape(shape) || !seen.insert(shape) || seen.len() > LIMIT {
            return Err(invalid());
        }
        let win = stable_improvement(fields)?;
        if win {
            accepted.push(shape);
        }
    }
    if seen.is_empty() {
        return Err(Error::other("empty calibration"));
    }
    Ok(accepted)
}

pub fn load(path: &str, threads: u32) -> Result<Vec<Shape>> {
    if fs::metadata(path)?.len() > 65536 {
        return Err(Error::other("oversized profile"));
    }
    winners(
        &fs::read_to_string(path)?,
        &signature("osir-dot-relu-v1", threads)?,
    )
}

pub(super) struct Scratch(pub PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn calibrate(shapes: &str, output: &str, opts: PlanOptions, tiempos: &Tiempos) -> Result<()> {
    let requested = parse_shapes(shapes)?;
    let key = tiempos.medir("clang", || signature("osir-dot-relu-v1", opts.cpu_threads))?;
    let dir = env::temp_dir().join(format!("osirc-tune-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let dir = &scratch.0;
    for (name, fuse) in [("separate", false), ("fused", true)] {
        let src = include_str!("tune_layer.osir").replace("fn layer<", &format!("fn {name}<"));
        let module = tiempos
            .medir("parsear", || parse_module(&src))
            .map_err(|e| Error::other(format!("{e:?}")))?;
        let verified = tiempos.medir("verificar", || verify_module(module));
        if verified.has_errors() {
            return Err(Error::other("invalid calibration layer"));
        }
        let m = &verified.module;
        let plan = tiempos.medir("planificar", || {
            plan_module(
                m,
                PlanOptions {
                    fuse_dot_relu: fuse,
                    ..opts
                },
            )
        });
        if plan.functions[0].dot_relu_pairs.len() != usize::from(fuse) {
            return Err(Error::other("unexpected calibration plan"));
        }
        fs::write(
            dir.join(format!("{name}.ll")),
            tiempos
                .medir("bajar a LLVM", || emit_llvm_ir(m, &plan))
                .map_err(Error::other)?,
        )?;
    }
    fs::write(dir.join("bench.c"), include_str!("tune_layer.c"))?;
    fs::write(dir.join("rt.c"), RUNTIME)?;
    let status = tiempos.medir("clang", || {
        Command::new("clang")
            .current_dir(dir)
            .arg("-O3")
            .args(arch_flags())
            .args([
                "-Wno-override-module",
                "-pthread",
                "bench.c",
                "rt.c",
                "separate.ll",
                "fused.ll",
                "-o",
                "bench",
            ])
            .status()
    })?;
    if !status.success() {
        return Err(Error::other("cannot build calibration driver"));
    }
    let mut data = format!("{key}\n");
    for (d, n) in requested {
        let run = tiempos.medir("calibrar", || {
            Command::new(dir.join("bench"))
                .args([d.to_string(), n.to_string()])
                .output()
        })?;
        if !run.status.success() {
            return Err(Error::other(format!(
                "calibration failed for {d}x{n}: {}",
                run.status
            )));
        }
        data.push_str(&String::from_utf8(run.stdout).map_err(Error::other)?);
        let win = winners(&data, &key)?.contains(&(d, n));
        println!("{d}x{n}: {}", if win { "fused" } else { "separate" });
    }
    fs::write(output, data)
}

pub(super) fn parse_shapes(shapes: &str) -> Result<BTreeSet<Shape>> {
    let mut requested = BTreeSet::new();
    for spec in shapes.split(',') {
        let shape = spec
            .split_once('x')
            .and_then(|(d, n)| Some((d.parse().ok()?, n.parse().ok()?)))
            .filter(|s| valid_shape(*s))
            .ok_or_else(|| {
                Error::other("expected DxN, each axis 1..1048576 and at most 33554432 weights")
            })?;
        requested.insert(shape);
        if requested.len() > LIMIT {
            return Err(Error::other("at most 64 shapes per profile"));
        }
    }
    Ok(requested)
}

// Both tuners use independent validation rounds after candidate selection.
pub(super) fn stable_improvement(fields: std::str::SplitWhitespace<'_>) -> Result<bool> {
    validate_improvement(fields, false)
}

pub(super) fn validate_improvement(
    mut fields: std::str::SplitWhitespace<'_>,
    p95: bool,
) -> Result<bool> {
    let invalid = || Error::other("invalid CPU measurements");
    let mut win = true;
    for _ in 0..3 {
        let mut measure = || {
            fields
                .next()
                .and_then(|x| x.parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or_else(invalid)
        };
        let (base, base95, candidate, candidate95) =
            (measure()?, measure()?, measure()?, measure()?);
        if base95 < base || candidate95 < candidate {
            return Err(invalid());
        }
        win &= candidate <= base * 0.95 && candidate95 <= base95 * (if p95 { 0.95 } else { 1.02 });
    }
    if fields.next().is_some() {
        return Err(invalid());
    }
    Ok(win)
}

#[test]
fn tail_objective_requires_both_gains_in_every_round() {
    let passing = "100 200 95 190 ".repeat(3);
    assert!(validate_improvement(passing.split_whitespace(), true).unwrap());
    for last in ["100 200 95 191", "100 200 96 180"] {
        let data = "100 200 95 190 ".repeat(2) + last;
        assert!(!validate_improvement(data.split_whitespace(), true).unwrap());
    }
    let median_only = "100 200 95 204 ".repeat(3);
    assert!(stable_improvement(median_only.split_whitespace()).unwrap());
    assert!(!validate_improvement(median_only.split_whitespace(), true).unwrap());
}
