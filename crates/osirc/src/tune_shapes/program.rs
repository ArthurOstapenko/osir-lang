//! Recheck the emitted entry points after shape dispatch and linking.
use super::*;
use std::fmt::Write as _;

const CHECK: &str = include_str!("check.c");

#[derive(Clone)]
struct Call {
    name: String,
    width: u32,
    rows: u32,
    lens: Vec<u64>,
    gather: bool,
    chained: bool,
    work: u32,
}
impl Call {
    fn new(family: &GraphFamily, name: &str, width: u32, rows: u32) -> Result<Self> {
        let layout = family.sample(width, rows).map_err(Error::other)?;
        Ok(Self {
            name: name.into(),
            width,
            rows,
            lens: lengths(&layout, width, rows, None),
            gather: layout.selected,
            chained: false,
            work: layout.work,
        })
    }
}

// Emit calls only for verified graphs. All arguments in this ABI are
// (pointer, length) pairs. No source text is interpolated into executable C.
fn harness(calls: &[Call], direct: Option<&str>) -> Result<String> {
    let mut head = String::new();
    let mut steps = String::new();
    let mut names = String::new();
    let mut elements = 0u64;
    let mut work = 0u64;
    for (i, c) in calls.iter().enumerate() {
        let n = c.lens.len() - 1;
        elements += c.lens.iter().sum::<u64>() + c.lens[n];
        work += u64::from(c.work);
        let id = |s: &str| {
            s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
        };
        if !id(&c.name) || direct.is_some_and(|s| !id(s)) || n > 66 || elements > 33554432 {
            return Err(Error::other("program validation ABI or workspace limit"));
        }
        let args = (0..n)
            .map(|a| format!("s->arg[{a}],(int64_t)s->len[{a}],"))
            .collect::<String>();
        let proto = "void*,int64_t,".repeat(n);
        writeln!(head,"static void call{i}(struct step *s,int k,void *y) {{ ((void (*)({proto}void*,int64_t))s->fn[k])({args}y,(int64_t)s->len[{n}]); }}").unwrap();
        let lens = c
            .lens
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            steps,
            "{{.invoke=call{i},.len={{{lens}}},.count={n},.rows={},.chained={},.gather={}}},",
            c.rows,
            u8::from(i > 0 && c.chained),
            u8::from(c.gather)
        )
        .unwrap();
        writeln!(
            names,
            "{{\"{0}\",\"{0}\",\"{0}\",\"{1}\"}},",
            c.name,
            direct.unwrap_or(&c.name)
        )
        .unwrap();
    }
    let reps = (50000 / work.max(1)).clamp(1, 64);
    Ok(format!(
        "{head}\nenum {{ STEPS={}, REPS={reps} }};\nstatic struct step steps[STEPS]={{{steps}}};\nstatic const char *names[STEPS][4]={{{names}}};",
        calls.len()
    ))
}

fn library(dir: &Path, tag: &str, ir: &str) -> Result<u64> {
    fs::write(dir.join("module.ll"), ir)?;
    build(clang(dir).args(["-fPIC", "-c", "module.ll", "-o", "module.o"]))?;
    build(clang(dir).args(["-shared", "module.o", "rt.o", "-lm", "-o", tag]))?;
    Ok(fs::metadata(dir.join("module.o"))?.len())
}

/// Shared acceptance criterion for native dispatch and caller-owned ABIs.
pub(crate) fn wins_round(base: (f64, f64), trial: (f64, f64)) -> bool {
    trial.0 <= base.0 * 0.95 && trial.1 <= base.1 * 1.02
}

struct Measurement {
    times: Vec<f64>,
    rss: u64,
    count: usize,
}

impl Measurement {
    fn wins(&self, k: usize, b: usize) -> bool {
        self.times
            .chunks_exact(2 * self.count)
            .all(|s| wins_round((s[2 * b], s[2 * b + 1]), (s[2 * k], s[2 * k + 1])))
    }
    fn median(&self, k: usize) -> f64 {
        let mut v = [0, 1, 2].map(|i| self.times[2 * (i * self.count + k)]);
        v.sort_by(f64::total_cmp);
        v[1]
    }
}

fn measure(
    dir: &Path,
    calls: &[Call],
    seed: u32,
    direct: Option<&str>,
    libs: &[&str],
) -> Result<Measurement> {
    fs::write(dir.join("calls.h"), harness(calls, direct)?)?;
    build(clang(dir).args(["check.c", "-ldl", "-o", "check"]))?;
    let run = Command::new(dir.join("check"))
        .current_dir(dir)
        .arg(seed.to_string())
        .args(libs.iter().map(|name| format!("./{name}")))
        .output()?;
    if !run.status.success() {
        return Err(Error::other(format!(
            "final ABI validation failed {} {}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        )));
    }
    let raw = String::from_utf8(run.stdout).map_err(Error::other)?;
    let mut times = raw
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(Error::other)?;
    let rss = times.pop().unwrap_or_default() as u64;
    if times.len() != 6 * libs.len() || times.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(Error::other("invalid final measurements"));
    }
    Ok(Measurement {
        times,
        rss: rss * if cfg!(target_os = "macos") { 1 } else { 1024 },
        count: libs.len(),
    })
}

// A profile retains the original measurements for the rows that survive.
// A deleted row always falls through to the module's static implementation.
fn restrict(text: &str, rows: &BTreeSet<u32>) -> String {
    let mut body = String::new();
    for (i, line) in text.lines().enumerate() {
        if i < 3
            || line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse().ok())
                .is_some_and(|r: u32| rows.contains(&r))
        {
            writeln!(body, "{line}").unwrap();
        }
    }
    sealed(&body)
}

struct Context<'a> {
    dir: &'a Path,
    m: &'a Module,
    opts: PlanOptions,
    src: &'a str,
    start: Instant,
    budget: Budget,
}

impl Context<'_> {
    fn expired(&self) -> bool {
        self.start.elapsed().as_millis() >= u128::from(self.budget.ms)
    }
    fn ir(&self, profiles: &[String]) -> Result<(String, ModulePlan)> {
        let mut p = plan_module(self.m, self.opts);
        tune::use_native_sme(&mut p);
        for text in profiles {
            apply(text, self.src, self.m, &mut p)?;
        }
        Ok((
            osir_llvm::emit_llvm_ir(self.m, &p).map_err(Error::other)?,
            p,
        ))
    }
    fn validate(
        &self,
        name: &str,
        text: &str,
        calls: &[Call],
        prior: bool,
    ) -> Result<Option<String>> {
        let mut keep: BTreeSet<_> = calls.iter().map(|c| c.rows).collect();
        let family = family(self.src, name)?;
        let mut seed = 0x5aa5_0181u32;
        // Rebuild after pruning. Never publish an untested last iteration.
        for _ in 0..4 {
            if keep.is_empty() || self.expired() {
                return Ok(None);
            }
            let data = restrict(text, &keep);
            let (ir, plan) = self.ir(std::slice::from_ref(&data))?;
            let profile = &plan.graph_profiles[0];
            if profile.kernels.is_empty() {
                return Ok(None);
            }
            library(self.dir, "trial", &ir)?;
            let mut lost = BTreeSet::new();
            for c in calls.iter().filter(|c| keep.contains(&c.rows)) {
                let Some(i) = profile
                    .kernels
                    .iter()
                    .position(|k| k.lengths.contains(&c.lens))
                else {
                    continue;
                };
                if self.expired() {
                    return Ok(None);
                }
                seed = seed.wrapping_add(127);
                let mut libs = vec!["base", "trial"];
                if prior {
                    libs.push("prior");
                }
                let sample = measure(self.dir, std::slice::from_ref(c), seed, None, &libs)?;
                let ok = sample.wins(1, 0) && (!prior || sample.wins(1, 2));
                eprintln!(
                    "final {name} {}x{} passed={ok} ns per round [base trial prior?] median,p95 {:?}",
                    c.width, c.rows, sample.times
                );
                if !ok {
                    lost.insert(c.rows);
                    // Expose an otherwise private entry only in a diagnostic copy.
                    let symbol = format!("{name}.graph{i}");
                    let probe = ir.replace(
                        &format!("define internal void @{symbol}("),
                        &format!("define void @{symbol}("),
                    );
                    if probe != ir {
                        library(self.dir, "probe", &probe)?;
                        let m = measure(
                            self.dir,
                            std::slice::from_ref(c),
                            seed,
                            Some(&symbol),
                            &["base", "trial", "base", "probe"],
                        )?;
                        eprintln!(
                            "direct {name} {}x{} dispatched_ns={} direct_ns={}",
                            c.width,
                            c.rows,
                            m.median(1),
                            m.median(3)
                        );
                    }
                }
            }
            if !lost.is_empty() {
                keep.retain(|r| !lost.contains(r));
                continue;
            }
            // Unknown sizes must use the static path, even next to a winner.
            let mut checked = BTreeSet::new();
            for c in calls.iter().filter(|c| keep.contains(&c.rows)) {
                for r in [c.rows - 1, c.rows + 1] {
                    if keep.contains(&r) || !tune::valid_shape((c.width, r)) || !checked.insert(r) {
                        continue;
                    }
                    if self.expired() {
                        return Ok(None);
                    }
                    if let Ok(neighbor) = Call::new(&family, name, c.width, r) {
                        let m = measure(self.dir, &[neighbor], seed ^ r, None, &["base", "trial"])?;
                        if m.times
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .all(|s| s[2] > s[0] * 1.05 || s[3] > s[1] * 1.02)
                        {
                            eprintln!("final {name} neighbor {r} regression");
                            lost.insert(c.rows);
                        }
                    }
                }
            }
            if lost.is_empty() {
                return Ok(Some(data));
            }
            keep.retain(|r| !lost.contains(r));
        }
        Ok(None)
    }
}

fn amortize(ns: u128, saving: f64) -> Option<u64> {
    if !saving.is_finite() || saving <= 0. {
        return None;
    }
    let calls = (ns as f64 / saving).ceil();
    (calls < u64::MAX as f64).then_some(calls as u64)
}

fn stat(text: &str, name: &str) -> usize {
    text.lines()
        .nth(2)
        .unwrap_or_default()
        .split_whitespace()
        .find_map(|s| s.strip_prefix(name)?.parse().ok())
        .unwrap_or_default()
}

struct Search {
    remaining: Budget,
    cold_ms: usize,
    lookup_us: u128,
    hits: usize,
}

impl Search {
    fn run(
        &mut self,
        ctx: &Context<'_>,
        name: &str,
        flags: &BTreeMap<&str, &str>,
        pilot: bool,
    ) -> Result<Option<String>> {
        let path = ctx.dir.join("search.profile");
        let mut f = flags.clone();
        let ms = self
            .remaining
            .ms
            .saturating_sub(ctx.start.elapsed().as_millis() as u64);
        if ms == 0 || self.remaining.bytes == 0 || self.remaining.count == 0 {
            return Ok(None);
        }
        // Keep the requested budget in the cache key stable across runs.
        let spec = format!(
            "{},{},{}",
            self.remaining.ms, self.remaining.bytes, self.remaining.count
        );
        f.insert("--graph-budget", &spec);
        if pilot {
            f.insert("pilot", "1");
        }
        let before = Instant::now();
        let cached = calibrate_inner(
            ctx.m,
            ctx.src,
            name,
            &f,
            path.to_str()
                .ok_or_else(|| Error::other("temporary directory must be UTF-8"))?,
            ctx.opts,
            Some(ctx.start),
        )?;
        let text = fs::read_to_string(path)?;
        if stat(&text, "kernels=") == 0 {
            self.remaining.count = 0;
            return Ok(None);
        }
        self.cold_ms = self.cold_ms.saturating_add(stat(&text, "elapsed_ms="));
        if cached {
            self.hits += 1;
            self.lookup_us += before.elapsed().as_micros();
        }
        self.remaining.count = self.remaining.count.saturating_sub(stat(&text, "kernels="));
        self.remaining.bytes = self
            .remaining
            .bytes
            .saturating_sub(stat(&text, "llvm_bytes="));
        Ok(Some(text))
    }
}

pub const MAGIC: &str = "osir-program-cpu-v1 ";
const SEP: &str = "\n--graph--\n";

// Each member carries its own source/target identity, checksum and proof
// replay. Unscheduled graphs are closed, so dropping one is independent.
pub fn load(text: &str, src: &str, m: &Module, plan: &mut ModulePlan) -> Result<()> {
    let bad = || Error::other("invalid program profile");
    let mut parts = text.split(SEP);
    let meta = parts
        .next()
        .and_then(|s| s.strip_prefix(MAGIC))
        .ok_or_else(bad)?;
    let (stats, hash) = meta.split_once('\n').ok_or_else(bad)?;
    if digest(stats) != hash
        || stats.len() > 4096
        || !stats.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
    {
        return Err(bad());
    }
    let mut names = BTreeSet::new();
    let mut entries = Vec::new();
    for (i, member) in parts.enumerate() {
        if i >= 8 || member.len() > 65536 {
            return Err(bad());
        }
        let mut one = plan_module(m, plan.options);
        if let Err(e) = apply(member, src, m, &mut one) {
            eprintln!("warning: ignored independent graph profile {}: {e}", i + 1);
            continue;
        }
        let profile = one.graph_profiles.pop().ok_or_else(bad)?;
        if !names.insert(profile.name.clone()) {
            return Err(bad());
        }
        entries.push(profile);
    }
    plan.graph_profiles.push(GraphProfile {
        name: "program".into(),
        reports: vec![format!("{stats} loaded={}", entries.len())],
        kernels: vec![],
    });
    plan.graph_profiles.extend(entries);
    Ok(())
}

fn package(stats: &str, members: &[String]) -> String {
    let mut out = format!("{MAGIC}{stats}\n{}", digest(stats));
    for text in members {
        out.push_str(SEP);
        out.push_str(text);
    }
    out
}

fn accounting(dir: &Path, calls: &[Call], ir: &str) -> Result<String> {
    fs::write(dir.join("calls.h"), harness(calls, None)?)?;
    fs::write(dir.join("module.ll"), ir)?;
    build(clang(dir).args([
        "-DOSIR_PROGRAM_STATS",
        "-shared",
        "-fPIC",
        "module.ll",
        "rt.c",
        "-lm",
        "-o",
        "account",
    ]))?;
    build(clang(dir).args(["check.c", "-ldl", "-o", "check"]))?;
    let run = Command::new(dir.join("check"))
        .current_dir(dir)
        .args(["0", "./account", "./account"])
        .output()?;
    if !run.status.success() {
        return Err(Error::other("cannot measure memory and worker entries"));
    }
    String::from_utf8(run.stdout).map_err(Error::other)
}

pub fn calibrate_program(
    m: &Module,
    src: &str,
    names: &str,
    flags: &BTreeMap<&str, &str>,
    output: &str,
    opts: PlanOptions,
) -> Result<()> {
    let start = Instant::now();
    let invalid = || {
        Error::other(
            "expected 1..8 distinct unscheduled f32 graphs, median, 1..64 calls and a positive --program-calls",
        )
    };
    let horizon = flags["--program-calls"]
        .parse::<u64>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(invalid)?;
    if flags.contains_key("--workload") || flags.get("--objective").is_some_and(|s| *s != "median")
    {
        return Err(invalid());
    }
    let mut jobs = vec![];
    let mut sequence = vec![];
    let mut used = BTreeSet::new();
    for name in names.split(',') {
        if !used.insert(name) || used.len() > 8 {
            return Err(invalid());
        }
        let family = family(src, name)?;
        let mut calls = vec![];
        let mut seen = BTreeSet::new();
        for shape in flags["--shapes"].split(',') {
            let (w, r) = parse_shapes(shape)?
                .into_iter()
                .next()
                .ok_or_else(invalid)?;
            let c = Call::new(&family, name, w, r)?;
            if seen.insert((w, r)) {
                calls.push(c.clone());
            }
            sequence.push(c);
            if sequence.len() > 64 {
                return Err(invalid());
            }
        }
        jobs.push((name, calls));
    }
    let flow = flags
        .get("--program-flow")
        .copied()
        .unwrap_or("independent");
    if flow == "chain" {
        let n = jobs.len();
        let count = sequence.len() / n;
        let mut ordered = Vec::with_capacity(sequence.len());
        for pos in 0..count {
            for j in 0..n {
                let mut c = sequence[j * count + pos].clone();
                if j > 0 {
                    let prev = &sequence[(j - 1) * count + pos];
                    if prev.gather || prev.lens.last() != c.lens.first() {
                        return Err(Error::other("incompatible program chain lengths"));
                    }
                    c.chained = true;
                }
                ordered.push(c);
            }
        }
        sequence = ordered;
    } else if flow != "independent" {
        return Err(invalid());
    }
    harness(&sequence, None)?;
    let budget = || {
        Budget::parse(
            flags
                .get("--graph-budget")
                .copied()
                .unwrap_or("120000,67108864,192"),
        )
    };
    let root = tempfile::tempdir()?;
    let dir = root.path();
    let ctx = Context {
        dir,
        m,
        opts,
        src,
        start,
        budget: budget()?,
    };
    let mut search = Search {
        remaining: budget()?,
        cold_ms: 0,
        lookup_us: 0,
        hits: 0,
    };
    fs::write(dir.join("rt.c"), RUNTIME)?;
    fs::write(dir.join("check.c"), CHECK)?;
    build(clang(dir).args(["-c", "-fPIC", "rt.c", "-o", "rt.o"]))?;
    let (base, _) = ctx.ir(&[])?;
    let base_bytes = library(dir, "base", &base)?;
    let mut prior = vec![];
    if let Some(path) = flags.get("--previous-profile") {
        if fs::metadata(path)?.len() > 1048576 {
            return Err(invalid());
        }
        let old = fs::read_to_string(path)?;
        if old.starts_with(MAGIC) {
            let mut p = plan_module(m, opts);
            load(&old, src, m, &mut p)?;
            for member in old.split(SEP).skip(1) {
                if ctx.ir(&[member.to_string()]).is_ok() {
                    prior.push(member.to_string())
                }
            }
        } else if old.len() <= 65536 {
            prior.push(old)
        } else {
            return Err(invalid());
        }
        let (ir, plan) = ctx.ir(&prior)?;
        if plan
            .graph_profiles
            .iter()
            .any(|p| !used.contains(p.name.as_str()))
        {
            return Err(invalid());
        }
        library(dir, "prior", &ir)?;
    }
    let publish = |stats: &str, profiles: &[String]| {
        eprintln!("program {stats}");
        crate::cache::publish(Path::new(output), package(stats, profiles).as_bytes())
    };
    let keep_prior =
        !prior.is_empty() && measure(dir, &sequence, 14243, None, &["base", "prior"])?.wins(1, 0);
    let mut members = vec![];
    let mut isolated = BTreeMap::new();
    for (name, calls) in &jobs {
        let mut winner = None;
        for pilot in [true, false] {
            let Some(text) = search.run(&ctx, name, flags, pilot)? else {
                break;
            };
            let Some(data) = ctx.validate(name, &text, calls, !prior.is_empty())? else {
                continue;
            };
            let (ir, _) = ctx.ir(std::slice::from_ref(&data))?;
            library(dir, "single", &ir)?;
            let individual: Vec<_> = sequence
                .iter()
                .filter(|c| c.name == *name)
                .cloned()
                .map(|mut c| {
                    c.chained = false;
                    c
                })
                .collect();
            let t = measure(dir, &individual, 20481, None, &["base", "single"])?;
            let saved = t.median(0) - t.median(1);
            if t.wins(1, 0) && winner.as_ref().is_none_or(|(best, _)| saved > *best) {
                winner = Some((saved, data));
            }
            // If the cheap trial already wins, pay for more candidates only
            // when the remaining horizon can recover an additional search.
            if pilot
                && winner.is_some()
                && saved * (horizon as f64) < start.elapsed().as_nanos() as f64 * 4.
            {
                break;
            }
        }
        if let Some((saved, data)) = winner {
            isolated.insert(*name, saved);
            members.push(data);
        }
    }
    let static_result = |why: &str| {
        if keep_prior {
            return publish(&format!("retained=previous reason={why}"), &prior);
        }
        publish(
            &format!(
                "static={why} elapsed_ms={} cold_search_ms={} cache_hits={} cache_lookup_us={} base_object_bytes={base_bytes}",
                start.elapsed().as_millis(),
                search.cold_ms,
                search.hits,
                search.lookup_us
            ),
            &[],
        )
    };
    if ctx.expired() || search.remaining.count == 0 && members.is_empty() {
        return static_result("budget");
    }
    if members.is_empty() {
        return static_result("no_stable_gain");
    }
    let mut libs = vec!["base", "joint"];
    if !prior.is_empty() {
        libs.push("prior")
    }
    // A changed layout may alter the cost of the same symbol. Only prune
    // the failing shapes, then rebuild and retest the resulting dispatcher.
    let mut rounds = 0;
    let (ir, bytes) = loop {
        if ctx.expired() {
            return static_result("budget");
        }
        let (ir, plan) = ctx.ir(&members)?;
        let bytes = library(dir, "joint", &ir)?;
        if members.len() == 1 && rounds == 0 {
            break (ir, bytes);
        }
        let mut failed = BTreeSet::new();
        let mut checked = BTreeSet::new();
        for call in &sequence {
            if !checked.insert((&call.name, call.rows))
                || !plan.graph_profiles.iter().any(|p| {
                    p.name == call.name && p.kernels.iter().any(|k| k.lengths.contains(&call.lens))
                })
            {
                continue;
            }
            if ctx.expired() {
                return static_result("budget");
            }
            let t = measure(dir, std::slice::from_ref(call), 77343 + rounds, None, &libs)?;
            if !t.wins(1, 0) || (!prior.is_empty() && !t.wins(1, 2)) {
                failed.insert((&call.name, call.rows));
            }
        }
        if failed.is_empty() {
            break (ir, bytes);
        }
        rounds += 1;
        if rounds >= 4 {
            return static_result("joint_limit");
        }
        let mut next = Vec::new();
        for (profile, member) in plan.graph_profiles.iter().zip(&members) {
            let rows: BTreeSet<_> = sequence
                .iter()
                .filter(|c| {
                    c.name == profile.name
                        && !failed.contains(&(&c.name, c.rows))
                        && profile.kernels.iter().any(|k| k.lengths.contains(&c.lens))
                })
                .map(|c| c.rows)
                .collect();
            if !rows.is_empty() {
                next.push(restrict(member, &rows));
            } else {
                isolated.remove(profile.name.as_str());
            }
        }
        if next.is_empty() {
            return static_result("joint_shape");
        }
        members = next;
    };
    let sample = measure(dir, &sequence, 77179, None, &libs)?;
    eprintln!("joint sequence median,p95 ns x3 {:?}", sample.times);
    let prior_wins = !prior.is_empty() && sample.wins(2, 0);
    if !sample.wins(1, 0) || (!prior.is_empty() && !sample.wins(1, 2)) {
        if prior_wins {
            return publish("retained=previous", &prior);
        }
        return static_result("joint_validation");
    }
    let counters = accounting(dir, &sequence, &ir)?;
    let control_stats = accounting(dir, &sequence, &base)?
        .replace("pool_entries", "static_pool_entries")
        .replace("retained_bytes", "static_retained_bytes")
        .replace("peak_idle_bytes", "static_peak_idle_bytes");
    let cost = start.elapsed().as_nanos();
    let saved = sample.median(if prior_wins { 2 } else { 0 }) - sample.median(1);
    let threshold = amortize(cost, saved);
    if ctx.expired() {
        return static_result("budget");
    }
    let accepted = threshold.is_some_and(|n| n <= horizon);
    let status = if accepted {
        "selected"
    } else if prior_wins {
        "previous"
    } else {
        "static"
    };
    let stats = format!(
        "decision={status} flow={flow} calls={horizon} sequence_len={} elapsed_ms={} cold_search_ms={} cache_hits={} cache_lookup_us={} base_object_bytes={base_bytes} object_bytes={bytes} validation_rss_bytes={} isolated_before_pruning_ns={:.1} prune_rounds={rounds} saved_ns={saved:.1} break_even={} {counters} {control_stats}",
        sequence.len(),
        cost / 1000000,
        search.cold_ms,
        search.hits,
        search.lookup_us,
        sample.rss,
        isolated.values().sum::<f64>(),
        threshold.map_or("never".into(), |n| n.to_string())
    );
    publish(
        &stats,
        if accepted {
            &members
        } else if prior_wins {
            &prior
        } else {
            &[]
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn costs_and_three_rounds_are_conservative() {
        assert_eq!(amortize(101, 2.), Some(51));
        for n in [0., -1., f64::NAN, f64::INFINITY] {
            assert_eq!(amortize(17, n), None);
        }
        let mut sample = Measurement {
            times: [100., 200., 95., 204., 98., 199.].repeat(3),
            rss: 0,
            count: 3,
        };
        assert!(sample.wins(1, 0));
        assert!(!sample.wins(1, 2));
        sample.times[15] = 205.;
        assert!(!sample.wins(1, 0));
    }
    #[test]
    fn pruning_preserves_the_surviving_evidence() {
        let text = sealed("head\nkey\nkernels=4\n3 7 11 1 measured\n3 8 22 2 rejected\n");
        assert_eq!(
            restrict(&text, &BTreeSet::from([7])),
            sealed("head\nkey\nkernels=4\n3 7 11 1 measured\n")
        );
    }
    #[test]
    fn both_entries_replay_and_a_bad_checksum_drops_only_one() {
        if Command::new("clang").arg("--version").output().is_err() {
            return;
        }
        let src = include_str!("../../../../examples/optim/program.osir");
        let m = osir_core::parse_module(src).unwrap();
        let opts = PlanOptions::default().with_cpu_threads(4);
        let entry = |name: &str| {
            let key = key(src, opts, name).unwrap();
            let times = "100 120 100 120 70 80 ".repeat(3);
            sealed(&format!(
                "{}{name} median - full\n{key}\nkernels=3\n32 17 1992 4 0 4 {times}\n",
                super::super::MAGIC
            ))
        };
        let a = entry("encode");
        let b = entry("classify");
        let pack = package("test", &[a.clone(), b.clone()]);
        let mut plan = plan_module(&m, opts);
        load(&pack, src, &m, &mut plan).unwrap();
        let ir = osir_llvm::emit_llvm_ir(&m, &plan).unwrap();
        for n in ["encode", "classify"] {
            assert!(ir.contains(&format!("@{n}.graph0.rows")));
        }
        assert!(ir.contains("ptr %p3, i64 32"));
        assert!(ir.contains("%eq544_5"));
        // Force two selected, parameterized row kernels regardless of the
        // host's timing noise. Validate their chain and a neighboring shape.
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        fs::write(dir.join("rt.c"), RUNTIME).unwrap();
        fs::write(dir.join("check.c"), CHECK).unwrap();
        build(clang(dir).args(["-c", "-fPIC", "rt.c", "-o", "rt.o"])).unwrap();
        library(
            dir,
            "base",
            &osir_llvm::emit_llvm_ir(&m, &plan_module(&m, opts)).unwrap(),
        )
        .unwrap();
        library(dir, "joint", &ir).unwrap();
        let mut calls = Vec::new();
        for r in [17, 18] {
            for name in ["encode", "classify"] {
                let mut call = Call::new(&family(src, name).unwrap(), name, 32, r).unwrap();
                call.chained = name == "classify";
                calls.push(call);
            }
        }
        let result = measure(dir, &calls, 125, None, &["base", "joint"]).unwrap();
        assert_eq!(result.times.len(), 12);
        let counters = accounting(dir, &calls, &ir).unwrap();
        assert!(counters.contains("pool_entries="));
        let mut plan = plan_module(&m, opts);
        load(
            &pack.replacen("kernels=3", "kernels=7", 1),
            src,
            &m,
            &mut plan,
        )
        .unwrap();
        assert_eq!(plan.graph_profiles.len(), 2);
        assert_eq!(plan.graph_profiles[1].name, "classify");
        let mut plan = plan_module(&m, opts.with_cpu_threads(1));
        load(&pack, src, &m, &mut plan).unwrap();
        assert_eq!(plan.graph_profiles.len(), 1);
        assert!(
            load(
                &package("test", &[a.clone(), a]),
                src,
                &m,
                &mut plan_module(&m, opts)
            )
            .is_err()
        );
        assert!(load(&pack.replace("test", "bad"), src, &m, &mut plan).is_err());
    }
}
