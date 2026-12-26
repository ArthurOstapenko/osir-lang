//! Offline calibration of unscheduled graphs. Profiles carry measurements and
//! bounded policy IDs, never code. Rebuild winners from the verified graph.
pub mod program;
use crate::tune::{self, RUNTIME, arch_flags, parse_shapes};
use osir_core::{
    GraphSample, Module, Schedule,
    parser::{GraphFamily, graph_family},
};
use osir_plan::{GraphKernel, GraphProfile, ModulePlan, PlanOptions, plan_module};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::io::{Error, Result};
use std::path::Path;
use std::time::Instant;
use std::{fs, process::Command};

pub const MAGIC: &str = "osir-graph-cpu-v3 ";

fn family(src: &str, name: &str) -> Result<GraphFamily> {
    let (source, library) = src.split_once('\0').unwrap_or((src, ""));
    graph_family(source, library, name).map_err(Error::other)
}

fn key(src: &str, opts: PlanOptions, name: &str) -> Result<String> {
    let mut hash = DefaultHasher::new();
    "row-params-saturation-1".hash(&mut hash);
    src.hash(&mut hash);
    name.hash(&mut hash);
    format!("{opts:?}").hash(&mut hash);
    tune::native_sme().hash(&mut hash);
    tune::native_sme2().hash(&mut hash);
    tune::affinity_key().hash(&mut hash);
    Ok(format!(
        "{} source={:016x}",
        tune::signature("graph", opts.cpu_threads)?,
        hash.finish()
    ))
}

fn limits(max: u32) -> BTreeSet<u32> {
    BTreeSet::from([max, max.div_ceil(2), 1])
}

// Low seven bits identify the graph expansion. Bit seven permits a
// direct input negation. The high byte selects the parallel decomposition.
fn policies(max: u32, space: &str, independent: Option<u32>) -> Vec<(u32, u32)> {
    let mut ids = Vec::new();
    for t in limits(max).into_iter().rev() {
        for id in 0..=16 {
            ids.push((id, t));
        }
    }
    if space == "classic" {
        return ids;
    }
    for t in limits(max).into_iter().rev() {
        // Preserve the full v1 space. Cross storage with the original,
        // fusion alone, both simplifications and the fully fused graph.
        for storage in 2..=8 {
            for bits in [0, 4, 3, 7] {
                ids.push((1 + 8 * storage + bits, t));
            }
        }
        // Try distribution with and without a shared workspace.
        for id in [0, 72] {
            for loads in [0, 128] {
                if loads != 0 && space == "memory" {
                    continue;
                }
                if loads != 0 {
                    ids.push((id + loads, t));
                }
                if t > 1 {
                    for split in 1..=4 {
                        if split == 2 && t > 16 {
                            continue;
                        }
                        ids.push((id + loads + 256 * split, t));
                    }
                }
            }
        }
    }
    // Keep every default split ahead of explicit partitions. Deduplication
    // must keep the default when both compile to the same loop.
    if space == "full" && independent.is_none() {
        ids.sort_by_key(|(id, _)| id >> 8 != 0);
    }
    if let Some(width) = independent
        && space == "full"
    {
        for t in limits(max).into_iter().rev().filter(|&t| t > 1) {
            for id in [0, 72] {
                for split in 5..=6 {
                    if split == 6 && t > 16 {
                        continue;
                    }
                    ids.push((id + 128 + 256 * split, t));
                }
            }
        }
        if width <= 64 {
            for t in limits(max).into_iter().rev() {
                for id in [0, 72] {
                    ids.push((id + 128 + 7 * 256, t));
                    if (2..=16).contains(&t) {
                        ids.push((id + 128 + 8 * 256, t));
                    }
                }
            }
        }
    }
    ids
}

// Policy 16 fuses scalar and buffer reuse. Splits 7 and 8 use the
// fully optimized single-row body with one or four parts per worker.
fn pilot_policy(id: u32) -> bool {
    matches!(id, 0 | 16)
        || (id & 255 == 128 + u32::from(GraphFamily::LAST) && matches!(id >> 8, 7 | 8))
}

// Require explicit splits to beat a validated automatic distribution.
// When the entire graph can be split, keep all stage policies as controls.
fn control(mode: &str, family: &GraphFamily) -> &'static str {
    match (mode, family.independent_rows()) {
        ("full", Some(_)) => "stages",
        ("full", None) => "auto_split",
        _ => "classic",
    }
}

fn control_prefix<'a>(space: &'a [(u32, u32)], reference: &str) -> &'a [(u32, u32)] {
    let count = space
        .iter()
        .take_while(|(id, _)| match reference {
            "stages" => *id >> 8 <= 4,
            "auto_split" => *id >> 8 == 0,
            _ => *id <= 16,
        })
        .count();
    &space[..count]
}

// A worker can take another block when its neighbours fall behind.
// Only compare identical bodies with the same thread limit. On mixed
// cores a slow worker can also hold up an entire multi-row interval.
fn balanced_splits(space: &[(u32, u32)]) -> Vec<usize> {
    space
        .iter()
        .enumerate()
        .map(|(i, &(id, t))| {
            let rows = cfg!(all(target_arch = "aarch64", target_vendor = "apple"))
                && id >> 8 == 5;
            if t > 1 && (id >> 8 == 7 || rows) {
                space
                    .iter()
                    .position(|&pair| pair == (id + 256, t))
                    .unwrap_or(i)
            } else {
                i
            }
        })
        .collect()
}

fn kernel(family: &GraphFamily, id: u32, opts: PlanOptions) -> Result<(Module, ModulePlan)> {
    let split = id >> 8;
    let mut inner = opts;
    let rows = if matches!(split, 5..=8) {
        let width = family
            .independent_rows()
            .ok_or_else(|| Error::other("graph rows are not independent"))?;
        let t = opts.cpu_threads;
        let parts = if matches!(split, 5 | 7) { t } else { t * 4 };
        if (t < 2 && split != 7) || parts > 64 || (split >= 7 && width > 64) {
            return Err(Error::other("invalid row partition"));
        }
        inner = opts.with_cpu_threads(1);
        Some(osir_core::GraphRows {
            width,
            threads: t,
            parts,
            single_row: split >= 7,
        })
    } else {
        None
    };
    let mut m = family.variant_with_rows((id & 127) as u8, rows).map_err(Error::other)?;
    let policy = m.schedules.get_mut("candidate_kernel").unwrap();
    policy.direct_input_neg = id & 128 != 0;
    if matches!(split, 3 | 4) {
        policy.ranges = osir_core::RangePolicy {
            partition: opts.cpu_threads,
            group: 64,
            batch: if split == 4 { 8192 } else { 1 },
        };
    }
    let mut v = osir_verify::verify_module(m);
    if v.has_errors() {
        return Err(Error::other("invalid graph candidate"));
    }
    osir_opt::optimize_module(&mut v.module);
    let v = osir_verify::verify_module(v.module);
    if v.has_errors() {
        return Err(Error::other("invalid optimized graph candidate"));
    }
    let mut plan = plan_module(&v.module, inner);
    if matches!(split, 1 | 2) {
        plan.functions.last_mut().unwrap().cpu_schedule = Some(osir_plan::CpuSchedule {
            threads: opts.cpu_threads,
            parts_per_thread: if split == 1 { 1 } else { 4 },
            affinity: Default::default(),
            width: 0,
            interleave: 0,
        });
    }
    tune::use_native_sme(&mut plan);
    Ok((v.module, plan))
}

fn label(m: &Module, id: u32, threads: u32) -> String {
    let p = &m.schedules["candidate_kernel"];
    let stack_bytes = osir_llvm::generic::row_stack_bytes(p);
    let memory = if stack_bytes.is_some() {
        "row_stack"
    } else if p.scratch_limit.is_some() {
        if p.workspaces {
            "workspaces"
        } else if p.workspace {
            "workspace"
        } else {
            "retained"
        }
    } else if p.reuse_buffers {
        "local"
    } else {
        "separate"
    };
    let split = [
        "auto",
        "parts(1)",
        "parts(4)",
        "group(64)",
        "group(64)+batch(8192)",
        "rows(1)",
        "rows(4)",
        "single_row(1)",
        "single_row(4)",
    ][(id >> 8) as usize];
    format!(
        "threads={threads} common={} laws=[{}] scalars={} buffers={} memory={memory} inplace={} transfers={} split={split} direct_neg={} row_stack_bytes={}",
        p.reuse,
        p.graph_rules.join(","),
        p.reuse_scalars,
        p.buffer_sources.len(),
        p.reuse_inplace,
        p.inplace_transfers,
        p.direct_input_neg,
        stack_bytes.unwrap_or(0)
    )
}

fn lengths(sample: &GraphSample, width: u32, rows: u32, selection: Option<f64>) -> Vec<u64> {
    let mut lens = vec![u64::from(width) * u64::from(rows)];
    let count = if sample.selected {
        let n = selection.map_or_else(|| rows.div_ceil(4), |f| (f * f64::from(rows)).ceil() as u32);
        lens.push(u64::from(n));
        n
    } else {
        rows
    };
    lens.extend(&sample.params);
    lens.push(u64::from(sample.output_width) * u64::from(count));
    lens
}

/// La forma que `tune-cpu --shapes` entiende, a partir de las longitudes con que se llamó de verdad
/// a una función. `None` si no es un núcleo que se calibre o si esa llamada no es una forma suya.
pub fn observed_shape(m: &Module, text: (&str, &str), name: &str, lens: &[u64]) -> Option<(u32, u32)> {
    let f = m.find_function(name)?;
    let (&first, &last) = (lens.first()?, lens.last()?);
    let shape = if osir_plan::row_kernel(m, f).is_some() {
        (lens == [first, first.checked_mul(last)?, last]).then_some((first, last))
    } else {
        // Un grafo escrito por su autor ya tiene su política.
        let family = graph_family(text.0, text.1, name).ok()?;
        let width = u64::from(family.width()).max(1);
        let (w, rows) = (u32::try_from(width).ok()?, u32::try_from(first / width).ok()?);
        let sample = family.sample(w, rows).ok()?;
        (lengths(&sample, w, rows, None) == lens).then_some((width, u64::from(rows)))
    }?;
    let shape = (u32::try_from(shape.0).ok()?, u32::try_from(shape.1).ok()?);
    tune::valid_shape(shape).then_some(shape)
}

// The previous search may already beat the static policy. A new
// finalist has to beat that confirmed winner too, in all three rounds.
fn select(values: &str, goal: &str, extended: bool, auto_split: Option<[u32; 3]>) -> Result<usize> {
    let v = values.split_whitespace().collect::<Vec<_>>();
    let n = if extended { 3 } else { 2 };
    let wins = |a: usize, b: usize| {
        // A smaller parallel team can win the median just by keeping the
        // output hot. Demand a measured tail gain before shrinking it.
        let shrink = goal == "median" && auto_split.is_some_and(|t| t[a] > 1 && t[a] < t[b]);
        crate::tune_graph::wins(&v, n, a, b, goal == "p95" || shrink, goal == "throughput")
    };
    let previous = wins(1, 0)?;
    if extended && wins(2, 0)? && (!previous || wins(2, 1)?) {
        return Ok(2);
    }
    Ok(usize::from(previous))
}

fn goal_valid(g: &str) -> bool {
    matches!(g, "median" | "p95" | "throughput")
}

fn digest(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn sealed(data: &str) -> String {
    format!("{data}checksum {}\n", digest(data))
}

pub fn apply(text: &str, src: &str, m: &Module, plan: &mut ModulePlan) -> Result<()> {
    let invalid = || Error::other("invalid graph CPU profile");
    let (body, sum) = text.rsplit_once("checksum ").ok_or_else(invalid)?;
    if sum.trim() != digest(body) {
        return Err(invalid());
    }
    let mut lines = body.lines();
    let header = lines
        .next()
        .and_then(|line| line.strip_prefix(MAGIC))
        .ok_or_else(invalid)?;
    let [name, goal, work, mode] = header.split_whitespace().collect::<Vec<_>>()[..] else {
        return Err(invalid());
    };
    let opts = plan.options;
    if !matches!(mode, "classic" | "memory" | "stages" | "full")
        || !goal_valid(goal)
        || opts.runtime_table
        || lines.next() != Some(&key(src, opts, name)?)
    {
        return Err(Error::other(
            "CPU, threads, compiler, options or source changed",
        ));
    }
    let stats = lines
        .next()
        .filter(|s| s.starts_with("kernels="))
        .ok_or_else(invalid)?;
    let f = m.find_function(name).ok_or_else(invalid)?;
    let family = family(src, name)?;
    let workload = (work != "-")
        .then(|| family.workload(work))
        .transpose()
        .map_err(Error::other)?;
    let mut seen = BTreeSet::new();
    let mut winners = BTreeMap::new();
    let mut profile = GraphProfile {
        name: name.into(),
        kernels: vec![],
        reports: vec![format!(
            "profile v3 space={mode} objective={goal} workload={work} {stats}"
        )],
    };
    let space = policies(opts.cpu_threads, mode, family.independent_rows());
    let reference = control(mode, &family);
    let controls = control_prefix(&space, reference);
    for line in lines {
        let mut fields = line.split_whitespace();
        let mut next = || {
            fields
                .next()
                .and_then(|x| x.parse::<u32>().ok())
                .ok_or_else(invalid)
        };
        let (width, rows, id, threads) = (next()?, next()?, next()?, next()?);
        if !space.contains(&(id, threads)) {
            return Err(invalid());
        }
        let previous = if mode == "classic" {
            (id, threads)
        } else {
            (next()?, next()?)
        };
        if !controls.contains(&previous) {
            return Err(invalid());
        }
        let (sizes, selection) = if let Some(policy) = &workload {
            if rows != 0 || policy.sample_width != width {
                return Err(invalid());
            }
            (
                policy.sample_rows.iter().copied().collect::<BTreeSet<_>>(),
                policy.workload.as_ref().unwrap().selection,
            )
        } else {
            (BTreeSet::from([rows]), None)
        };
        let values = fields.collect::<Vec<_>>().join(" ");
        let teams = (reference == "auto_split").then_some([opts.cpu_threads, previous.1, threads]);
        let rank = select(&values, goal, mode != "classic", teams)?;
        let finalist = (id, threads);
        let (id, threads) = match rank {
            2 => finalist,
            1 => previous,
            _ => (0, opts.cpu_threads),
        };
        let accepted = (id, threads) != (0, opts.cpu_threads);
        let mut choice = "static (no stable improvement)".to_owned();
        let winner = if accepted {
            let index = if let Some(&i) = winners.get(&(id, threads)) {
                i
            } else {
                let (module, p) = kernel(&family, id, opts.with_cpu_threads(threads))?;
                if module
                    .find_function("candidate_kernel")
                    .is_none_or(|entry| entry.params != f.params)
                {
                    return Err(Error::other("incompatible graph ABI"));
                }
                let i = profile.kernels.len();
                profile.kernels.push(GraphKernel {
                    module,
                    functions: p.functions,
                    lengths: vec![],
                });
                winners.insert((id, threads), i);
                i
            };
            choice = format!(
                "graph{index} {}",
                label(&profile.kernels[index].module, id, threads)
            );
            Some(index)
        } else {
            None
        };
        for r in sizes {
            if !tune::valid_shape((width, r)) || !seen.insert(r) || seen.len() > 64 {
                return Err(invalid());
            }
            let sample = family.sample(width, r).map_err(Error::other)?;
            if let Some(i) = winner {
                profile.kernels[i]
                    .lengths
                    .push(lengths(&sample, width, r, selection));
            }
            profile
                .reports
                .push(format!("autotune CPU {width}x{r}: {choice}"));
        }
        let order = if mode == "classic" {
            "base / classic"
        } else if reference == "stages" {
            "base / stages / finalist"
        } else if reference == "auto_split" {
            "base / auto_split / finalist"
        } else {
            "base / classic / finalist"
        };
        let reason = match rank {
            0 => "no stable improvement over static",
            1 if mode == "classic" || previous == finalist => "control beat static",
            1 => "finalist failed to beat both controls",
            _ => "finalist passed all required comparisons",
        };
        let guard = if teams.is_some() && goal == "median" {
            ", smaller parallel teams require 5% p95 gain"
        } else {
            ""
        };
        profile.reports.push(format!("{reference}={previous:?} finalist={finalist:?} selected={rank} ({reason}){guard}, ns [{order}] x3 median p95 (then mean for throughput) {values}"));
    }
    if seen.is_empty() && !stats.starts_with("kernels=0 exhausted=") {
        return Err(invalid());
    }
    plan.graph_profiles.push(profile);
    Ok(())
}

fn clang(dir: &Path) -> Command {
    let mut cmd = Command::new("clang");
    cmd.current_dir(dir)
        .args([
            "-O3",
            "-pthread",
            "-Wno-override-module",
            "-Wno-pass-failed",
        ])
        .args(arch_flags());
    cmd
}

fn build(cmd: &mut Command) -> Result<()> {
    if !cmd.status()?.success() {
        return Err(Error::other("cannot build graph calibration"));
    }
    Ok(())
}

// Keep at most one batch of LLVM texts in flight. Join in policy order:
// equal kernels must keep the original representative, even on a busy host.
fn ordered_batch<T: Sync, R: Send>(
    batch: &[T],
    f: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    if batch.len() <= 1 {
        return batch.iter().map(f).collect();
    }
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for item in batch {
            let f = &f;
            handles.push(
                std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || f(item))?,
            );
        }
        // scope also joins outstanding workers on an error, before the
        // temporary directory can be dropped or any benchmark can start.
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| Error::other("graph worker panicked"))?
            })
            .collect()
    })
}

fn compile_objects(
    dir: &Path,
    symbols: &[String],
    runtime: bool,
    jobs: usize,
) -> Result<Vec<String>> {
    let mut objects: Vec<_> = symbols.iter().map(|s| format!("{s}.o")).collect();
    let mut sources: Vec<_> = symbols.iter().map(|s| format!("{s}.ll")).collect();
    if runtime {
        fs::write(dir.join("rt.c"), RUNTIME)?;
        sources.insert(0, "rt.c".into());
        objects.push("rt.o".into());
    }
    let count = jobs.min(sources.len());
    let groups: Vec<_> = (0..count).collect();
    ordered_batch(&groups, |&i| {
        build(
            clang(dir)
                .arg("-c")
                .args(sources.iter().skip(i).step_by(count)),
        )
    })?;
    Ok(objects)
}

struct Budget {
    ms: u64,
    bytes: usize,
    count: usize,
}
impl Budget {
    fn parse(spec: &str) -> Result<Self> {
        let bad =
            || Error::other("expected positive ms,LLVM bytes,kernels (max 600000,268435456,256)");
        let v = spec
            .split(',')
            .map(str::parse::<usize>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| bad())?;
        let [ms, bytes, count] = v[..] else {
            return Err(bad());
        };
        if v.contains(&0) || ms > 600000 || bytes > 268435456 || count > 256 {
            return Err(bad());
        }
        Ok(Self {
            ms: ms as u64,
            bytes,
            count,
        })
    }
}

pub fn calibrate(
    m: &Module,
    src: &str,
    name: &str,
    flags: &BTreeMap<&str, &str>,
    output: &str,
    opts: PlanOptions,
) -> Result<()> {
    calibrate_inner(m, src, name, flags, output, opts, None).map(|_| ())
}

fn calibrate_inner(
    m: &Module,
    src: &str,
    name: &str,
    flags: &BTreeMap<&str, &str>,
    output: &str,
    opts: PlanOptions,
    program_start: Option<Instant>,
) -> Result<bool> {
    let start = Instant::now();
    let family = family(src, name)?;
    let goal = flags.get("--objective").copied().unwrap_or("median");
    if !goal_valid(goal) {
        return Err(Error::other("expected median, p95 or throughput"));
    }
    let spec = flags
        .get("--graph-budget")
        .copied()
        .unwrap_or("120000,67108864,192");
    let budget = Budget::parse(spec)?;
    let work = flags.get("--workload").copied().unwrap_or("-");
    let samples = if flags.contains_key("--workload") {
        vec![(0, family.workload(work).map_err(Error::other)?)]
    } else {
        parse_shapes(flags["--shapes"])?
            .into_iter()
            .map(|(width, rows)| {
                Ok((
                    rows,
                    Schedule {
                        sample: family.sample(width, rows).map_err(Error::other)?,
                        sample_width: width,
                        sample_rows: vec![rows],
                        ..Schedule::default()
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?
    };
    if samples.iter().any(|(_, p)| {
        p.sample_rows
            .iter()
            .any(|&r| !tune::valid_shape((p.sample_width, r)))
    }) {
        return Err(Error::other("workload exceeds graph profile dimensions"));
    }
    let mode = flags.get("--graph-space").copied().unwrap_or("full");
    if !matches!(mode, "classic" | "memory" | "stages" | "full") {
        return Err(Error::other("expected classic, memory, stages or full"));
    }
    let header = format!(
        "{MAGIC}{name} {goal} {work} {mode}\n{}\n",
        key(src, opts, name)?
    );
    let pilot = flags.contains_key("pilot");
    let key = digest(format!(
        "{header}{spec} {:?} pilot={pilot}",
        flags.get("--shapes")
    ));
    let cache = crate::cache::directory(flags).map(|p| p.join("graph-shapes-v3").join(&key));
    if let Some(path) = &cache
        && fs::metadata(path).is_ok_and(|s| s.len() <= 65536)
        && let Ok(text) = fs::read_to_string(path)
        && let Some(data) = text.strip_prefix(&format!("{key}\n"))
        && data.starts_with(&header)
        && apply(data, src, m, &mut plan_module(m, opts)).is_ok()
    {
        eprintln!("autotune {name}: validated graph profile cache hit");
        return crate::cache::publish(Path::new(output), data.as_bytes()).map(|_| true);
    }
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut seen = HashSet::new();
    let mut choices = Vec::new();
    let mut symbols = Vec::new();

    let mut runtime = false;
    let mut bytes = 0;
    let mut skipped = 0;
    let mut duplicate = 0;
    let expired = || program_start.unwrap_or(start).elapsed().as_millis() >= u128::from(budget.ms);
    let fallback = |reason: &str| {
        eprintln!("autotune {name}: {reason} budget exhausted, retained static policy");
        let body = format!("{header}kernels=0 exhausted={reason} budget={spec}\n");
        crate::cache::publish(Path::new(output), sealed(&body).as_bytes()).map(|_| false)
    };
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let mut space = policies(opts.cpu_threads, mode, family.independent_rows());
    if pilot { space.retain(|&(id, _)| pilot_policy(id)); }
    for batch in space.chunks(jobs) {
        if expired() {
            return fallback("time");
        }
        let generated = ordered_batch(batch, |&(id, threads)| {
            let (module, p) = match kernel(&family, id, opts.with_cpu_threads(threads)) {
                Ok(k) => k,
                Err(e) if id != 0 => return Ok(Err(e)),
                Err(e) => return Err(e),
            };
            let ir = osir_llvm::emit_llvm_ir(&module, &p).map_err(Error::other)?;
            Ok(Ok((digest(&ir), ir, label(&module, id, threads))))
        })?;
        for (&(id, threads), result) in batch.iter().zip(generated) {
            let (hash, ir, description) = match result {
                Ok(k) => k,
                Err(e) => {
                    eprintln!("autotune {name}: skipped policy {id} ({e})");
                    skipped += 1;
                    continue;
                }
            };
            if !seen.insert(hash) {
                duplicate += 1;
                continue;
            }
            bytes += ir.len();
            if bytes > budget.bytes {
                return fallback("LLVM");
            }
            if symbols.len() >= budget.count {
                return fallback("kernels");
            }
            let symbol = format!("candidate_{}", choices.len());
            runtime |= ir.contains("@osir_rt_");
            fs::write(
                dir.join(format!("{symbol}.ll")),
                ir.replace("@candidate_kernel", &format!("@{symbol}")),
            )?;
            choices.push((id, threads, description));
            symbols.push(symbol);
        }
    }
    eprintln!(
        "autotune {name}: {} distinct graph kernels, {duplicate} duplicates",
        symbols.len()
    );
    if expired() {
        return fallback("time");
    }
    let objects = compile_objects(dir, &symbols, runtime, jobs)?;
    fs::write(dir.join("bench.c"), include_str!("tune_cpu.c"))?;
    let mut rows_text = String::new();
    let space = choices
        .iter()
        .map(|&(id, t, _)| (id, t))
        .collect::<Vec<_>>();
    let comparison = control(mode, &family);
    let count = control_prefix(&space, comparison).len();
    let trials = if mode == "full" { 101 } else { 31 };
    let mut small_trials = trials;
    for (rows, policy) in samples {
        if expired() {
            return fallback("time");
        }
        let width = policy.sample_width;
        let (mut h, n, _) = crate::tune_graph::sample_header(&policy);
        h += "#define OSIR_GRAPH_PROFILE 1\n";
        // For short graphs the sixth largest sample is sensitive to
        // scheduling jitter. Estimate p95 from a larger, fixed sample,
        // chosen before seeing any timings. Keep workloads indivisible.
        let elements = u64::from(rows) * u64::from(width);
        let fixed = mode == "full" && goal == "median" && rows != 0;
        let small_split = fixed && family.independent_rows().is_some() && elements <= 1024;
        let samples_per_round = if fixed && elements <= 512 * 1024 / 4 {
            small_trials = 501;
            small_trials
        } else {
            trials
        };
        h += &format!("#define OSIR_TRIALS {samples_per_round}\n");
        if mode != "classic" {
            if mode == "full" && goal == "median" {
                // On Apple silicon a migration between core types can
                // change which split looks fastest for a tiny call.
                let mixed = cfg!(all(target_arch = "aarch64", target_vendor = "apple"));
                if mixed {
                    h += "#define OSIR_MIXED_CORES 1\n";
                }
                let rounds = if mixed && small_split && rows == 1 { 101 } else { 31 };
                h += &format!("#define OSIR_SCREEN_ROUNDS {rounds}\n");
                let workers = space
                    .iter()
                    .map(|&(_, t)| t.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                h += &format!("static const unsigned workers[] = {{{workers}}};\n");
                if small_split {
                    h += "#define OSIR_SMALL_SPLITS 1\n";
                }
                if family.independent_rows().is_none() {
                    h += "#define OSIR_SERIAL_CONTROL 1\n";
                }
            }
            h += &format!("#define OSIR_CONTROL_COUNT {count}\n");
        }
        if mode == "full" && goal == "median" && family.independent_rows().is_some() {
            let peers = balanced_splits(&space);
            h += &format!(
                "#define OSIR_BALANCED_SPLITS 1\nstatic const int balanced[] = {{{}}};\n",
                peers
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        if policy.workload.is_none() {
            h += "#define INPUT_LOW -1.0f\n#define INPUT_HIGH 1.0f\n";
        }
        match goal {
            "p95" => h += "#define OSIR_P95 1\n",
            "throughput" => h += "#define OSIR_THROUGHPUT 1\n",
            _ => (),
        }
        for s in &symbols {
            h += &format!("extern Kernel {s};\n");
        }
        h += &format!(
            "static Kernel *variants[] = {{ {} }};\n",
            symbols.join(", ")
        );
        fs::write(dir.join("variants.h"), h)?;
        build(
            clang(dir)
                .args(&objects)
                .args(["bench.c", "-lm", "-o", "bench"]),
        )?;
        if expired() {
            return fallback("time");
        }
        let run = Command::new(dir.join("bench"))
            .args(["1".into(), n.to_string(), "1".repeat(symbols.len())])
            .output()?;
        if !run.status.success() {
            return Err(Error::other(format!(
                "graph calibration failed for {width}x{rows}: {}",
                run.status
            )));
        }
        if !run.stderr.is_empty() {
            skipped += 1;
            eprint!("autotune {name}: {}", String::from_utf8_lossy(&run.stderr));
        }
        let result = String::from_utf8(run.stdout).map_err(Error::other)?;
        let (index, values) = result
            .trim()
            .split_once(' ')
            .ok_or_else(|| Error::other("missing graph times"))?;
        let index = index.parse::<usize>().map_err(Error::other)?;
        let (prev, values) = if mode == "classic" {
            (index, values)
        } else {
            let (prev, rest) = values
                .split_once(' ')
                .ok_or_else(|| Error::other("missing graph control"))?;
            (prev.parse::<usize>().map_err(Error::other)?, rest)
        };
        let (id, threads, _) = choices
            .get(index)
            .ok_or_else(|| Error::other("invalid graph finalist"))?;
        let (old, limit, _) = choices
            .get(prev)
            .ok_or_else(|| Error::other("invalid graph control"))?;
        let reference = if mode == "classic" {
            String::new()
        } else {
            format!("{old} {limit} ")
        };
        let teams = (comparison == "auto_split").then_some([opts.cpu_threads, *limit, *threads]);
        let rank = select(values, goal, mode != "classic", teams)?;
        let selected = [0, prev, index][rank];
        let label = &choices[selected].2;
        let accepted = selected != 0;
        let shape = if rows == 0 {
            format!("{width}x{:?}", policy.sample_rows)
        } else {
            format!("{width}x{rows}")
        };
        println!(
            "{shape}: {} ({label})",
            if accepted { "selected" } else { "static" }
        );
        rows_text += &format!("{width} {rows} {id} {threads} {reference}{values}\n");
    }
    if expired() {
        return fallback("time");
    }
    let data = sealed(&format!(
        "{header}kernels={} duplicates={duplicate} skipped={skipped} trials={trials} small_trials={small_trials} llvm_bytes={bytes} elapsed_ms={} budget={spec}\n{rows_text}",
        symbols.len(),
        start.elapsed().as_millis()
    ));
    if data.len() > 65536 {
        return Err(Error::other("oversized graph profile"));
    }
    apply(&data, src, m, &mut plan_module(m, opts))?;
    if expired() {
        return fallback("time");
    }
    crate::cache::publish(Path::new(output), data.as_bytes())?;
    if let Some(path) = cache
        && skipped == 0
    {
        let saved = fs::create_dir_all(path.parent().unwrap())
            .and_then(|_| crate::cache::publish(&path, format!("{key}\n{data}").as_bytes()));
        if let Err(e) = saved {
            eprintln!("autotune {name}: cannot cache graph profile: {e}");
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_batches_preserve_order_and_finish_before_returning_errors() {
        let batch = [3, 1, 2, 0];
        let values = ordered_batch(&batch, |&i| Ok(i * 2)).unwrap();
        assert_eq!(values, [6, 2, 4, 0]);
        let finished = std::sync::atomic::AtomicUsize::new(0);
        use std::sync::atomic::Ordering;
        let result = ordered_batch(&batch, |&i| {
            if i == 3 {
                return Err(Error::other("failed"));
            }
            finished.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(finished.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn bounded_space_keeps_the_old_control_and_respects_limits() {
        for max in 1..=64 {
            let ids = policies(max, "full", Some(32));
            assert!(ids.starts_with(&policies(max, "classic", None)));
            assert_eq!(ids[0], (0, max));
            let stages = policies(max, "stages", None);
            assert_eq!(control_prefix(&ids, "stages"), stages);
            let default = policies(max, "full", None);
            let unsplit = stages
                .iter()
                .copied()
                .filter(|(id, _)| id >> 8 == 0)
                .collect::<Vec<_>>();
            assert_eq!(control_prefix(&default, "auto_split"), unsplit);
            assert_eq!(
                default.into_iter().collect::<BTreeSet<_>>(),
                stages.into_iter().collect::<BTreeSet<_>>()
            );
            assert_eq!(ids.len(), ids.iter().collect::<BTreeSet<_>>().len());
            assert!(ids.len() <= 192);
            for (id, t) in ids {
                assert!(t <= max && t > 0);
                assert!(!matches!(id >> 8, 2 | 6 | 8) || t * 4 <= 64);
                assert!(t > 1 || matches!(id >> 8, 0 | 7));
                assert!(id & 127 <= u32::from(GraphFamily::LAST));
            }
        }
        for spec in ["0,1,1", "1,0,1", "1,1,0", "1,1,257", "1,2", "1,1,1,1"] {
            assert!(Budget::parse(spec).is_err());
        }
    }

    #[test]
    fn balance_uses_only_the_matching_retained_symbol() {
        let single = 7 * 256 + 128;
        let four = single + 256;
        let ids = [
            (0, 4),
            (single, 4),
            (single, 1),
            (four, 2),
            (single + 72, 4),
            (four, 4),
        ];
        assert_eq!(balanced_splits(&ids), [0, 5, 2, 3, 4, 5]);
        let rows = 5 * 256 + 128;
        let ids = [(rows, 4), (rows + 256, 2), (rows + 257, 4), (rows + 256, 4)];
        let peer = if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
            3
        } else {
            0
        };
        assert_eq!(balanced_splits(&ids), [peer, 1, 2, 3]);
    }

    #[test]
    fn only_a_direct_load_can_skip_the_signed_zero_fence() {
        let f = family(
            "module m v1 pipeline z = graph(8) {
            a = fma(x,x,x) b = neg(a) y = add(b,neg(x)) output(y)
        }",
            "z",
        )
        .unwrap();
        let lower = |id| {
            let (m, p) = kernel(&f, id, PlanOptions::default().with_cpu_threads(1)).unwrap();
            osir_llvm::emit_llvm_ir(&m, &p).unwrap()
        };
        let regular = lower(0);
        let direct = lower(128);
        assert!(!regular.contains("input_neg"));
        assert!(direct.contains("input_neg"));
        assert_eq!(direct.contains("call float @llvm.arithmetic.fence.f32"), cfg!(target_arch = "aarch64"));
        assert!(direct.contains("call float @llvm.fma.f32"));
        assert!(!direct.contains("fneg fast"));
    }

    #[test]
    fn winner_beats_both_static_and_confirmed_previous() {
        let rank = |round: &str, goal| select(&format!("{round} ").repeat(3), goal, true, None).unwrap();
        assert_eq!(rank("100 120 80 110 79 109", "median"), 1);
        assert_eq!(rank("100 120 80 110 70 115", "median"), 1);
        assert_eq!(rank("100 120 80 110 70 110", "p95"), 1);
        assert_eq!(rank("100 120 80 110 70 100", "p95"), 2);
        assert_eq!(rank("100 120 100 120 80 125", "median"), 0);
        assert_eq!(rank("100 120 110 80 110 85 70 99 84", "throughput"), 1);
        assert_eq!(rank("100 120 110 80 110 85 70 99 75", "throughput"), 2);
        assert!(select("1 2 NaN", "median", true, None).is_err());
    }

    #[test]
    fn smaller_parallel_team_must_also_improve_tail_in_every_round() {
        let rank = |samples: &str, teams| select(samples, "median", true, Some(teams)).unwrap();
        let tied = "100 120 110 130 80 119 ";
        let fast = "100 120 110 130 80 110 ";
        assert_eq!(rank(&fast.repeat(3), [4, 1, 2]), 2);
        assert_eq!(rank(&(fast.repeat(2) + tied), [4, 1, 2]), 0);
        assert_eq!(rank(&tied.repeat(3), [4, 1, 1]), 2);
        assert_eq!(rank(&tied.repeat(3), [4, 1, 4]), 2);
        let prior = "100 120 90 119 110 130 ".repeat(3);
        assert_eq!(rank(&prior, [4, 2, 4]), 0);
        assert_eq!(rank(&prior, [4, 1, 4]), 1);
    }
}
