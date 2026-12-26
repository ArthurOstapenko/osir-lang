//! Offline competition among verified compiler-generated kernels.
//! Only the selected expansion reaches the normal optimizer and final linker.
use crate::tune_resources as resources;
use osir_core::ResourceObjective;
use crate::tune::{RUNTIME, arch_flags, validate_improvement};
use osir_core::{DispatchAxis, Metric, Module, NodeKind, SampleTarget, parser::{UnitMode, parse_for_cpu}};
use osir_plan::{PlanOptions, plan_module};
use std::collections::BTreeMap;
use std::io::{Error, Result};
use std::{fs, process::Command};

/// Functions outside the graph that it calls, directly or not.
fn operations(m: &Module, own: &[String]) -> Vec<String> {
    let mut found: Vec<String> = vec![];
    let mut pending = own.to_vec();
    while let Some(name) = pending.pop() {
        let Some(f) = m.find_function(&name) else { continue };
        let mut regions = vec![f.body];
        while let Some(r) = regions.pop() {
            for &id in &m.region(r).nodes {
                let kind = &m.node(id).kind;
                if let NodeKind::Call { callee, .. } = kind
                    && !own.contains(callee)
                    && !found.contains(callee)
                {
                    found.push(callee.clone());
                    pending.push(callee.clone());
                }
                regions.extend(osir_core::facts::child_regions(kind));
            }
        }
    }
    found
}

/// Files with the author's data for one function: the inputs of all the sizes
/// in `rows(...)` one after another, the parameters in signature order and, with
/// `gather`, the requested rows. The sizes come from the compiler.
struct Samples {
    prefix: std::path::PathBuf,
    data: Vec<Vec<u8>>,
}

impl Samples {
    fn read(dir: &std::path::Path, name: &str, sizes: [u64; 3]) -> Result<Self> {
        let prefix = std::path::absolute(dir)?.join(name);
        let mut data = vec![];
        for (part, elements) in ["x.f32", "params.f32", "rows.u32"].into_iter().zip(sizes) {
            if elements == 0 {
                continue;
            }
            let path = dir.join(format!("{name}.{part}"));
            let bytes = fs::read(&path).map_err(|e| Error::other(format!("{}: {e}", path.display())))?;
            if bytes.len() as u64 != elements * 4 {
                return Err(Error::other(format!(
                    "{}: expected {} bytes ({elements} elements), found {}",
                    path.display(), elements * 4, bytes.len()
                )));
            }
            data.push(bytes);
        }
        Ok(Self { prefix, data })
    }
}

// Only explicitly scheduled maps participate in a measured split.
// Keep helpers of a calibrated pipeline on their measured CPU path.
pub(super) fn dynamic_devices(m: &Module, name: &str) -> bool {
    if let Some(share) = m.schedules.get(name).and_then(|s|s.gpu_share) {
        return share > 0;
    }
    !m.schedules.values().any(|s|s.gpu_share.is_some() && (
        m.functions.get(s.sample_functions.clone()).is_some_and(|fs|fs.iter().any(|f| f.name == name))
        || matches!(&s.sample.target,SampleTarget::Chain(ids) if ids.iter().any(|id| id == name))
    ))
}

fn candidate(mut m: Module, name: &str, opts: PlanOptions) -> Result<(String, bool, usize)> {
    // Never link foreign declarations into the timing process. Besides the code
    // generated for the graph, only library operations and what they call are
    // needed, and the parser has checked that they have no external effects.
    let policy = m
        .schedules
        .remove(name)
        .ok_or_else(|| Error::other("missing policy"))?;
    // Emit with a fixed namespace so identical LLVM can be measured once.
    let symbol = "candidate_kernel";
    let prepare = policy.sample.target == SampleTarget::Prepare;
    let relative = match policy.sample.target {
        SampleTarget::RelativeAttention(shape) => Some(shape),
        _ => None,
    };
    let cached_entry = policy.row_cache.is_some() || policy.dependency_bytes.is_some() || policy.reuse_prepared;
    let entry_name = if prepare {
        format!("{name}_prepare")
    } else {
        name.to_owned()
    };
    let mut isolated = Vec::new();
    let mut schedules = BTreeMap::new();
    let mut resets = Vec::new();
    if let SampleTarget::Chain(callees) = &policy.sample.target {
        for callee in callees {
            let f = m.find_function(callee).ok_or_else(|| Error::other("missing generated layer"))?;
            isolated.push(f.clone());
            if let Some(s) = m.schedules.remove(callee) {
                if !s.algorithms.is_empty() || s.cache_limit.is_some() {
                    return Err(Error::other("nested chain calibration"));
                }
                schedules.insert(format!("{symbol}_helper_{}", isolated.len()-1), s);
            }
        }
    }
    if let SampleTarget::Dispatch { branches: ranges, .. } = &policy.sample.target {
        for range in ranges {
            let branch = m.functions.get(range.clone())
                .ok_or_else(|| Error::other("invalid dispatch graph range"))?;
            isolated.extend_from_slice(branch);
            let entry = branch.last().ok_or_else(|| Error::other("missing dispatch branch"))?;
            if let Some(schedule) = m.schedules.remove(&entry.name) {
                let id = format!("{symbol}_helper_{}", isolated.len() - 1);
                if schedule.row_cache.is_some() || schedule.dependency_bytes.is_some() {
                    resets.push(id.clone());
                }
                schedules.insert(id, schedule);
            }
        }
    }
    isolated.extend_from_slice(m.functions.get(policy.sample_functions.clone())
        .ok_or_else(|| Error::other("invalid graph range"))?);
    // Only the graphs of `operation` call functions outside their own range.
    let library = if policy.sample.target == SampleTarget::Rows {
        operations(&m, &isolated.iter().map(|f| f.name.clone()).collect::<Vec<_>>())
    } else {
        vec![]
    };
    let (entry, helpers) = isolated
        .split_last_mut()
        .filter(|(entry, _)| entry.name == entry_name)
        .ok_or_else(|| Error::other("missing graph"))?;
    entry.name = symbol.into();
    // Rename calls simultaneously, including when a source name happens
    // to coincide with another helper's temporary name.
    let mut names = BTreeMap::new();
    for (i, h) in helpers.iter_mut().enumerate() {
        let renamed = if relative.is_some() && i == 0 {
            // The closed lowering calls its generated exponential helper.
            format!("{symbol}_exp")
        } else {
            format!("{symbol}_helper_{i}")
        };
        let old = std::mem::replace(&mut h.name, renamed);
        names.insert(old, h.name.clone());
    }
    for node in &mut m.nodes {
        if let NodeKind::Call { callee, .. } = &mut node.kind
            && let Some(new) = names.get(callee)
        {
            callee.clone_from(new);
        }
    }
    for (i, name) in library.iter().enumerate() {
        let mut f = m.find_function(name).expect("called function").clone();
        // Every candidate carries its own copy in the same executable.
        f.name = format!("{symbol}_library_{i}");
        for node in &mut m.nodes {
            if let NodeKind::Call { callee, .. } = &mut node.kind
                && callee == name
            {
                callee.clone_from(&f.name);
            }
        }
        isolated.insert(0, f);
    }
    m.functions = isolated;
    let cached = m.prepared_caches.remove(&entry_name).filter(|_| prepare);
    // A user can independently cap the generated helper's worker count.
    // Keep that policy for both sides of the comparison.
    let entry_policy = if prepare { m.schedules.remove(&entry_name) } else { Some(policy) };
    m.schedules = schedules;
    if let Some(schedule) = entry_policy {
        m.schedules.insert(symbol.into(), schedule);
    }
    // Collapse unavailable placements before deduplicating the generated IR.
    for schedule in m.schedules.values_mut() {
        schedule.affinity = crate::tune::effective_affinity(schedule.affinity);
    }
    if library.is_empty() {
        m.types.clear();
    }
    m.foreigns.clear();
    m.relative_attention.clear();
    if let Some(shape) = relative {
        m.relative_attention.insert(symbol.to_owned(), shape);
    }
    m.memoized.clear();
    let panel = m.prepared_tiles.remove(&entry_name).filter(|_| prepare);
    m.prepared_tiles.clear();
    if let Some(width) = panel {
        m.prepared_tiles.insert(symbol.into(), width);
    }
    m.prepared_caches.clear();
    if let Some(len) = cached {
        m.prepared_caches.insert(symbol.into(), len);
    }
    let mut v = osir_verify::verify_module(m);
    if v.has_errors() {
        return Err(Error::other("invalid isolated graph"));
    }
    osir_opt::optimize_module(&mut v.module);
    let v = osir_verify::verify_module(v.module);
    if v.has_errors() {
        return Err(Error::other("invalid optimized graph"));
    }
    let mut plan = plan_module(&v.module, opts);
    for f in &mut plan.functions {
        f.dynamic_devices = matches!(opts.target, osir_plan::TargetDevice::Auto { .. })
            && v.module.schedules.get(&f.fn_name).and_then(|s| s.gpu_share).is_some_and(|q|q>0);
    }
    osir_plan::mark_loop_env(&v.module, &mut plan);
    let mut ir = osir_llvm::emit_llvm_ir(&v.module, &plan).map_err(Error::other)?;
    let original_len = ir.len();
    let needs_reset = cached_entry || !resets.is_empty();
    if cached_entry {
        ir += &osir_llvm::row_cache_reset_ir(symbol);
    } else if !resets.is_empty() {
        for helper in &resets {
            ir.push_str(&osir_llvm::row_cache_reset_ir(helper));
        }
        ir += &format!("\ndefine void @{symbol}_reset() {{\n");
        for helper in resets {
            ir += &format!("  call void @{helper}_reset()\n");
        }
        ir += "  ret void\n}\n";
    }
    Ok((ir, needs_reset, original_len))
}

// Construct the C signature from compiler-checked dimensions only. Each
// parameter gets separate storage, even if a projection is called twice.
pub(super) fn sample_header(policy: &osir_core::Schedule) -> (String, u32, [u64; 3]) {
    let layout = &policy.sample;
    let scan = matches!(layout.target, SampleTarget::Scan(_));
    let mut signature = String::from("const float*,int64_t");
    let mut args = String::from("x+xi,nx");
    if layout.selected {
        signature += ",const uint32_t*,int64_t";
        args += ",indices+ri,nr";
    }
    let mut offset = 0;
    for &len in &layout.params {
        signature += ",const float*,int64_t";
        args += &format!(",weights+{offset},{len}");
        offset += len;
    }
    let work = policy.workload.clone().unwrap_or_default();
    let mut samples = String::new();
    let (mut xi, mut ri, mut yi) = (0, 0, 0);
    for &rows in &policy.sample_rows {
        let nx = rows * policy.sample_width;
        let nr = if layout.selected {
            work.selection.map_or_else(|| rows.div_ceil(4), |fraction|
                (fraction * f64::from(rows)).ceil() as u32)
        } else {
            rows
        };
        let ny = nr * layout.output_width;
        samples += &format!("{{{xi},{nx},{ri},{nr},{yi},{ny},{rows}}},");
        xi += nx;
        ri += nr;
        // A scan returns a final accumulator as well as writing the array.
        yi += ny + u32::from(scan);
    }
    let mut csr = String::new();
    let indices = if let SampleTarget::RelativeAttention([h,d,b]) = layout.target {
        let max_rows = policy.sample_rows.iter().copied().max().unwrap();
        let table = h*d*b;
        offset = 2*table + 2*u64::from(xi);
        signature += ",const float*,int64_t,const float*,int64_t,const float*,int64_t,const uint32_t*,int64_t,const float*,int64_t";
        args += &format!(",weights+{twice}+xi,nx,weights,{table},weights+{table},{table},indices+{max_rows}-samples[s].rows,2*samples[s].rows-1,weights+{twice}+{xi}+xi,nx", twice=2*table);
        csr = format!("#define RELATIVE_BUCKETS {b}\n#define RELATIVE_CENTER {}\n",max_rows-1);
        2*max_rows-1
    } else if let SampleTarget::Csr(len) = layout.target {
        let n = layout.output_width;
        signature += ",const uint32_t*,int64_t,const uint32_t*,int64_t";
        args += &format!(",row_ptr,{},indices,{len}", n + 1);
        let lengths = work.sparse_rows.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        csr = format!("#define CSR_ROWS {n}\nstatic uint32_t row_ptr[CSR_ROWS+1];\nstatic const uint32_t lengths[] = {{{lengths}}};\n");
        len
    } else if let Some(len) = layout.ell_indices {
        signature += ",const uint32_t*,int64_t";
        args += &format!(",indices,{len}");
        len
    } else if layout.selected {
        ri
    } else {
        0
    };
    let (prototype, call) = if let SampleTarget::Contraction(format) = layout.target {
        use osir_core::WeightFormat::*;
        let tag = match format {
            I8 => "I8", I8I8 => "I8I8", Q4G => "Q4G", Q4GA8 => "Q4GA8",
            Half => "HALF", Bfloat => "BFLOAT",
        };
        let typed = include_str!("tune_typed.h");
        let k = policy.sample_width;
        let n = layout.output_width;
        (format!("#define TYPED_{tag} 1\n#define TYPED_K {k}\n#define TYPED_N {n}\n#define TYPED_X {xi}\n{typed}"),
         "variants[k](TYPED_ARGS,y+yi,ny)".into())
    } else if let SampleTarget::RelativeAttention([_,d,_]) = layout.target {
        (
            format!("typedef void Kernel({signature},float*,int64_t,float);"),
            format!("variants[k]({args},y+yi,ny,sqrtf({}.0f))",3*d),
        )
    } else if let SampleTarget::Scan(bits) = layout.target {
        (
            format!("#define OSIR_SCAN uint{bits}_t\ntypedef OSIR_SCAN Kernel(const OSIR_SCAN*,int64_t,OSIR_SCAN*,int64_t);"),
            "y[yi+ny] = variants[k](x+xi,nx,y+yi,ny)".to_owned(),
        )
    } else {
        (
            format!("typedef void Kernel({signature},float*,int64_t);"),
            format!("variants[k]({args},y+yi,ny)"),
        )
    };
    let mut header = format!(
        "#define OSIR_GRAPH 1
#include <stdint.h>
{prototype}
enum {{ INPUTS={xi}, WEIGHTS={offset}, INDICES={indices}, WORK={work} }};
static float weights[WEIGHTS ? WEIGHTS : 1];
static uint32_t indices[INDICES ? INDICES : 1];
static const struct {{ int64_t xi,nx,ri,nr,yi,ny,rows; }} samples[] = {{{samples}}};
#define RUN_GRAPH(k) {call}
",
        work = layout.work
    );
    header += &csr;
    if layout.ell_indices.is_some() || matches!(layout.target, SampleTarget::Csr(_)) {
        header += &format!("#define ELL_WIDTH {}\n", policy.sample_width);
        if let Some(stride) = work.column_stride {
            header += &format!("#define ELL_STRIDE {stride}\n");
        }
    }
    if let Some((lo,hi))=work.range {
        header+=&format!("#define INPUT_LOW {lo:e}f\n#define INPUT_HIGH {hi:e}f\n");
    }
    if work.selection.is_some() {header+="#define CUSTOM_SELECTION 1\n";}
    if policy.workload.is_some() {
        header += &format!("#define PREFIX_ROWS {}\n", work.prefix_rows);
        header += &format!("#define SUFFIX_ROWS {}\n", work.suffix_rows);
        if let Some(p) = work.cycle {
            header += &format!("#define INPUT_CYCLE {p}\n");
        }
        header+=&format!("#define REPEAT_RATE {:.17e}\n#define CHANGE_RATE {:.17e}\n",work.repetition,work.changed_rows.unwrap_or(1.0));
    }
    if !policy.quality.is_empty() {
        let limits: Vec<_> = Metric::ALL
            .iter()
            .map(|(metric, _)| policy.quality.iter().find(|(m, _)| m == metric).map_or(-1.0, |(_, v)| *v))
            .map(|v| format!("{v:.17e}"))
            .collect();
        header += &format!(
            "#define QUALITY 1\nenum {{ OUTPUT_WIDTH={} }};\nstatic const double limits[] = {{ {} }};\n",
            layout.output_width,
            limits.join(", ")
        );
    }
    (header, yi, [u64::from(xi), offset, u64::from(indices)])
}
fn parse_for_target(
    opts: PlanOptions, src: &str, recipes: &str, choices: &BTreeMap<String, String>, units: UnitMode,
) -> Result<Module> {
    let parse = if matches!(opts.target, osir_plan::TargetDevice::Auto { .. }) {
        osir_core::parser::parse_with_units
    } else {
        parse_for_cpu
    };
    parse(src, recipes, choices, units).map(|(m, _)|m).map_err(Error::other)
}

// A module may contain several budgeted saturate/explore strategies.
// Charge each distinct IR before writing it. Unrelated explicit algorithms
// do not spend this budget. Child processes finish before the next check.
struct Trials {
    complete: bool,
    started: Option<std::time::Instant>,
    remaining: std::time::Duration,
    bytes: usize,
    kernels: usize,
}

impl Trials {
    fn new() -> Self {
        Self {
            complete: true,
            started: None,
            remaining: std::time::Duration::from_secs(120),
            bytes: 64 * 1024 * 1024,
            kernels: 192,
        }
    }

    fn check(&self) -> Result<()> {
        if self.started.is_some_and(|t| t.elapsed() >= self.remaining) {
            return Err(Error::other("module calibration time budget exhausted"));
        }
        Ok(())
    }

    fn charge(&mut self, len: usize) -> Result<()> {
        if self.started.is_some() {
            self.check()?;
            if self.kernels == 0 || len > self.bytes {
                return Err(Error::other("module calibration kernel or LLVM budget exhausted"));
            }
            self.bytes -= len;
            self.kernels -= 1;
        }
        Ok(())
    }

    fn finish(&mut self, name: &str) {
        if let Some(start) = self.started.take() {
            self.remaining = self.remaining.saturating_sub(start.elapsed());
            eprintln!("autotune {name}: module remaining {} ms, {} LLVM bytes, {} kernels",
                self.remaining.as_millis(), self.bytes, self.kernels);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compete(src: &str, recipes: &str, m: &Module, name: &str, opts: PlanOptions, units: UnitMode, samples: Option<&Samples>, trials: &mut Trials) -> Result<usize> {
    let policy = &m.schedules[name];
    let (mut header, elements, _) = sample_header(policy);
    let dispatch = matches!(policy.sample.target, SampleTarget::Dispatch { .. });
    if let SampleTarget::Dispatch { axis, .. } = &policy.sample.target {
        header += "#define OSIR_DISPATCH 1\n";
        let env = match axis {
            DispatchAxis::Rows => None,
            DispatchAxis::Threads(v) => Some((2, v)),
            DispatchAxis::L2(v) => Some((3, v)),
        };
        if let Some((q, values)) = env {
            let values = values.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
            header += &format!("#define OSIR_ENV_AXIS {q}\nstatic const uint32_t budgets[] = {{{values}}};\n");
        }
    }
    if let Some(work) = &policy.workload {
        eprintln!("autotune {name}: {work:?}");
    }
    if policy.optimize_throughput {
        header += "#define OSIR_THROUGHPUT 1\n";
    }
    if policy.optimize_p95 {
        header += "#define OSIR_P95 1\n";
        eprintln!("autotune {name}: objective=p95");
    }
    if policy.resource.is_some() {
        header += "#define OSIR_RESOURCE 1\n";
    }
    if policy.resource == Some(ResourceObjective::Energy)
        && !std::env::var_os("OSIR_ENERGY_UJ").is_some_and(|p| std::path::Path::new(&p).is_file())
    {
        return Err(Error::other("energy requires a readable OSIR_ENERGY_UJ counter"));
    }
    let mut sizes = Vec::new();
    let count = policy.algorithms.len() + 1;
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut cmd = Command::new("clang");
    cmd.current_dir(dir).args([
        "-O3",
        "-pthread",
        "-Wno-override-module",
        "-Wno-pass-failed",
    ]);
    let mut needs_runtime = false;
    let mut symbols = Vec::new();
    let mut resets = Vec::new();
    let mut shares = Vec::new();
    let mut ids = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in 0..count {
        trials.check()?;
        let module = if i == 0 {
            m.clone()
        } else {
            let choices = BTreeMap::from([(name.to_owned(), policy.algorithms[i - 1].clone())]);
            parse_for_target(opts, src, recipes, &choices, units)?
        };
        let share = module.schedules[name].gpu_share.unwrap_or(0);
        if share > 0 && (!matches!(opts.target, osir_plan::TargetDevice::Auto { .. })
            || std::env::var_os("OSIR_GPU_PERCENT").is_some()) {
            trials.complete = false;
            eprintln!("autotune {name}: skipped {share}% GPU, requires --target=auto without OSIR_GPU_PERCENT");
            continue;
        }
        let (ir, needs_reset, original_len) = candidate(module, name, opts)?;
        if share > 0 && !ir.contains("call i64 @osir_rt_loop_cached(") {
            trials.complete = false;
            eprintln!("autotune {name}: skipped {share}% GPU, no eligible map");
            continue;
        }
        if seen.contains(&ir) {
            continue;
        }
        trials.charge(ir.len())?;
        if policy.resource == Some(ResourceObjective::BinarySize) {
            sizes.push(resources::object_size(dir, &ir[..original_len])?);
        }
        needs_runtime |= ir.contains("@osir_rt_");
        // Each environment dispatch also exports the two variant API symbols.
        let unique = ir.replace("@candidate_kernel", &format!("@candidate_{i}"))
            .replace("@osir_variante_", &format!("@candidate_{i}_variante_"));
        seen.insert(ir);
        shares.push(share);
        ids.push(i);
        let file = format!("candidate_{i}.ll");
        fs::write(dir.join(&file), unique)?;
        cmd.arg(file);
        header.push_str(&format!("extern Kernel candidate_{i};\n"));
        if needs_reset {
            header.push_str(&format!("extern void candidate_{i}_reset(void);\n"));
            resets.push(format!("candidate_{i}_reset"));
        } else {
            resets.push("0".to_owned());
        }
        symbols.push(format!("candidate_{i}"));
    }
    eprintln!("autotune {name}: distinct kernels {}/{count}", ids.len());
    let count = ids.len();
    if dispatch && count != policy.algorithms.len() + 1 {
        return Err(Error::other("incomplete dispatch calibration"));
    }
    if count == 1 {
        return Ok(0);
    }
    if seen.iter().any(|ir| ir.contains("@osir_rt_affinity_parts") || ir.contains("@osir_rt_grouped_affinity")) {
        header.push_str("#define OSIR_TUNE_AFFINITY 1\n");
    }
    let device_ir = seen.iter().find(|ir| ir.contains("call i64 @osir_rt_loop_cached("));
    if device_ir.is_some() {
        header.push_str(&format!("#define OSIR_DEVICE 1\nstatic const unsigned shares[] = {{ {} }};\n",
            shares.iter().map(u32::to_string).collect::<Vec<_>>().join(",")));
    }
    header.push_str(&format!(
        "static Kernel *variants[] = {{ {} }};\n",
        symbols.join(", ")
    ));
    if resets.iter().any(|reset| reset != "0") {
        header.push_str(&format!(
            "#define OSIR_COLD_SEQUENCE 1\nstatic void (*resets[])(void) = {{ {} }};\n",
            resets.join(", ")
        ));
    }
    fs::write(dir.join("variants.h"), header)?;
    fs::write(dir.join("bench.c"), include_str!("tune_cpu.c"))?;
    cmd.args(arch_flags());
    if needs_runtime {
        fs::write(dir.join("rt.c"), RUNTIME)?;
        cmd.arg("rt.c");
    }
    cmd.args(["bench.c", "-lm", "-o", "bench"]);
    trials.check()?;
    if !crate::cache::link_library(&mut cmd, device_ir.map_or("", String::as_str), None)?.success()
    {
        return Err(Error::other("cannot compile graph alternatives"));
    }
    trials.check()?;
    let mut bench = Command::new(dir.join("bench"));
    bench.args(["1".into(), elements.to_string(), "1".repeat(count)]);
    if let Some(samples) = samples {
        bench.arg(&samples.prefix);
    }
    let scores = if let Some(kind) = policy.resource {
        let data = resources::collect(dir, elements, kind, &ids, &sizes)?;
        for (&idx, &values) in ids.iter().zip(&data) {
            let label = if idx == 0 { "default" } else { &policy.algorithms[idx - 1] };
            eprintln!("autotune {name}: {label} {} = {values:?}", resources::label(kind));
            bench.arg(resources::median(values).to_string());
        }
        Some(data)
    } else {
        None
    };
    trials.check()?;
    let run = bench.output()?;
    trials.check()?;
    if !run.stderr.is_empty() {
        trials.complete = false;
        eprint!("autotune {name}: {}", String::from_utf8_lossy(&run.stderr));
    }
    if !run.status.success() {
        return Err(Error::other(format!(
            "graph calibration failed: {}",
            run.status
        )));
    }
    let text = String::from_utf8(run.stdout).map_err(Error::other)?;
    let (quality, rows): (Vec<_>, Vec<_>) = text.lines().partition(|line| line.starts_with("quality "));
    for line in quality {
        let fields: Vec<_> = line.split_whitespace().skip(1).collect();
        let [k, values @ .., verdict] = fields.as_slice() else { continue };
        let label = k.parse::<usize>().ok().and_then(|k| ids.get(k)).map_or("?", |&id| {
            if id == 0 { "default" } else { &policy.algorithms[id - 1] }
        });
        let values: Vec<_> = Metric::ALL.iter().zip(values).map(|((_, m), v)| format!("{m}={v}")).collect();
        eprintln!("autotune {name}: {label}: {} {verdict}", values.join(" "));
    }
    let row = rows.join("\n");
    let mut fields = row.split_whitespace();
    let id = fields
        .next()
        .and_then(|x| x.parse::<usize>().ok())
        .filter(|&i| i < count)
        .ok_or_else(|| Error::other("invalid graph candidate"))?;
    let rank = id;
    let id = ids[rank];
    let label = if id == 0 {
        "default"
    } else {
        &policy.algorithms[id - 1]
    };
    let measures = fields.collect::<Vec<_>>();
    let throughput = policy.optimize_throughput;
    let suffix = if throughput { " mean" } else { "" };
    if dispatch {
        let selected = dispatch_winner(id, &measures, policy.optimize_p95, throughput)?;
        eprintln!(
            "autotune {name}: finalist={label}, ns [first p95{suffix} second p95{suffix} finalist p95{suffix}] x3: {}",
            measures.join(" ")
        );
        if let Some(data) = &scores
            && selected != 0
            && (!resources::improves(data, selected, 0)
                || (selected > 1 && !resources::improves(data, selected, 1)))
        {
            eprintln!("autotune {name}: rejected split, insufficient resource saving");
            return Ok(0);
        }
        return Ok(selected);
    }
    let stable = wins(&measures, 2, 1, 0, policy.optimize_p95, throughput)?
        && scores.as_ref().is_none_or(|data| resources::improves(data, rank, 0));
    eprintln!(
        "autotune {name} {}x{}: finalist={label}, ns [base p95{suffix} candidate p95{suffix}] x3: {}",
        policy.sample_width,
        policy
            .sample_rows
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join("+"),
        measures.join(" ")
    );
    if !stable && id != 0 {
        eprintln!("autotune {name}: rejected {label}, insufficient improvement in median, p95 or objective");
    }
    Ok(if stable { id } else { 0 })
}

// Keep the latency gates even when ranking by work per second. The mean
// may exceed p95, so it must not be passed as a median to the validator.
pub(super) fn wins(
    measures: &[&str],
    routes: usize,
    candidate: usize,
    base: usize,
    p95: bool,
    throughput: bool,
) -> Result<bool> {
    let width = if throughput { 3 } else { 2 };
    let stride = routes * width;
    if measures.len() != 3 * stride {
        return Err(Error::other("invalid graph measurements"));
    }
    let mut times = Vec::new();
    let mut sustained = true;
    for round in measures.chunks_exact(stride) {
        let b = base * width;
        let c = candidate * width;
        times.extend([round[b], round[b + 1], round[c], round[c + 1]]);
        if throughput {
            let mean = |i: usize| {
                round[i + 2].parse::<f64>().ok()
                    .filter(|t| t.is_finite() && *t > 0.)
                    .ok_or_else(|| Error::other("invalid mean time"))
            };
            sustained &= mean(c)? <= mean(b)? * 0.95;
        }
    }
    Ok(validate_improvement(times.join(" ").split_whitespace(), p95)? && sustained)
}

// Never adopt a split just because it won against the slower fixed branch.
fn dispatch_winner(id: usize, measures: &[&str], p95: bool, throughput: bool) -> Result<usize> {
    let better = |candidate, base| wins(measures, 3, candidate, base, p95, throughput);
    if id > 1 && better(2, 0)? && better(2, 1)? {
        return Ok(id);
    }
    Ok(usize::from(better(1, 0)?))
}

/// El grafo como está escrito, sin ninguno de sus `algorithms`.
pub(super) const DEFAULT_GRAPH: &str = "default";

/// Elige un algoritmo para cada grafo con `autotune(algorithms(...))` y dice cuál. No mide los de
/// `fixed`; `constants` son las constantes con que se ha leído `m`.
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    src: &str,
    recipes: &str,
    m: Module,
    opts: PlanOptions,
    units: UnitMode,
    cache_dir: Option<&std::path::Path>,
    samples_dir: Option<&std::path::Path>,
    fixed: &BTreeMap<String, String>,
    constants: &BTreeMap<String, String>,
) -> (Module, BTreeMap<String, String>) {
    let cache =
        cache_dir.and_then(|dir| crate::cache::Decisions::new(dir, src, recipes, opts).ok());
    let mut choices = BTreeMap::new();
    let mut decided = BTreeMap::new();
    let mut trials = Trials::new();
    for (name, policy) in &m.schedules {
        if policy.algorithms.is_empty() {
            continue;
        }
        // Un perfil de `osirc optimize` ya dice cuál: no se vuelve a medir.
        if let Some(winner) = fixed.get(name) {
            decided.insert(name.clone(), winner.clone());
            if winner != DEFAULT_GRAPH { choices.insert(name.clone(), winner.clone()); }
            continue;
        }
        decided.insert(name.clone(), DEFAULT_GRAPH.to_string());
        if matches!(opts.target, osir_plan::TargetDevice::Auto { .. }) && policy.gpu_share.is_none() {
            continue;
        }
        match policy.sample.target {
            SampleTarget::Prepare => eprintln!(
                "autotune {name}: {name}_prepare width={} rows={:?}",
                policy.sample_width, policy.sample_rows
            ),
            SampleTarget::Scan(bits) => eprintln!(
                "autotune {name}: scan sum u{bits} lengths={:?}", policy.sample_rows
            ),
            SampleTarget::Chain(_) =>
                eprintln!("autotune {name}: {:?} rows={:?} work={}", policy.sample.target, policy.sample_rows,policy.sample.work),
            SampleTarget::Rows => (),
            SampleTarget::Contraction(format) => eprintln!(
                "autotune {name}: {format:?} K={} N={} rows={:?} choices=default,{}",
                policy.sample_width, policy.sample.output_width, policy.sample_rows, policy.algorithms.join(",")
            ),
            SampleTarget::RelativeAttention([h,d,b]) => eprintln!(
                "autotune {name}: relative attention H={h} D={d} B={b} rows={:?}", policy.sample_rows
            ),
            SampleTarget::Csr(entries) => {
                let w = policy.workload.as_ref().unwrap();
                eprintln!("autotune {name}: CSR K={} N={} entries={entries} rows={:?} sparse_rows={:?} column_stride={:?} choices=default,{}",
                    policy.sample_width, policy.sample.output_width, policy.sample_rows,
                    w.sparse_rows, w.column_stride, policy.algorithms.join(","));
            }
            SampleTarget::Dispatch { ref axis, .. } => eprintln!(
                "autotune {name}: verified dispatch, rows={:?}, axis={axis:?}, parameters={:?}, choices=default,{}",
                policy.sample_rows, policy.sample.params, policy.algorithms.join(",")
            ),
        }
        if let Some(entries) = policy.sample.ell_indices {
            let columns = match policy.workload.as_ref().and_then(|w| w.column_stride) {
                Some(s) => format!("column_stride({s})"),
                None => "uniform".to_owned(),
            };
            let n = policy.sample.output_width;
            eprintln!(
                "autotune {name}: ELL K={} N={n} L={} rows={:?} columns={columns}",
                policy.sample_width, entries / n, policy.sample_rows
            );
        }
        if policy.optimize_throughput {
            eprintln!("autotune {name}: objective=throughput, mean ns/sequence and median must fall >=5%, p95 <= +2% in all 3 rounds");
        }
        if let Some(kind) = policy.resource {
            eprintln!("autotune {name}: objective={}", resources::label(kind));
        }
        // Meter identity and ambient load are external to the build.
        let cache = cache.as_ref().filter(|_| {
            policy.saturation_budget.is_none()
                && (policy.gpu_share.is_none() || (matches!(opts.target, osir_plan::TargetDevice::Auto { .. })
                    && std::env::var_os("OSIR_GPU_PERCENT").is_none()))
                && !matches!(policy.resource, Some(ResourceObjective::Energy | ResourceObjective::PeakMemory))
        });
        // Synthetic inputs say nothing about the quality of an approximation.
        let samples = if policy.quality.is_empty() {
            None
        } else {
            let limits: Vec<_> = policy.quality.iter().map(|(m, v)| {
                format!("{}({v})", Metric::ALL.iter().find(|(id, _)| id == m).unwrap().1)
            }).collect();
            let limits = limits.join(", ");
            let Some(dir) = samples_dir else {
                eprintln!("autotune {name}: verify({limits}) needs --samples=DIR with real data; keeping the original graph");
                continue;
            };
            match Samples::read(dir, name, sample_header(policy).2) {
                Ok(samples) => {
                    eprintln!("autotune {name}: verify({limits}) with {}", dir.display());
                    Some(samples)
                }
                Err(e) => {
                    eprintln!("autotune {name}: {e}; keeping the original graph");
                    continue;
                }
            }
        };
        let data = samples.as_ref().map_or(&[][..], |s| &s.data);
        let decision = if let Some(id) = cache
            .and_then(|c| c.read(name, data, policy.algorithms.len()))
        {
            eprintln!("autotune {name}: decision cache hit");
            Ok(id)
        } else {
            trials.complete = true;
            trials.started = policy.saturation_budget.map(|_| std::time::Instant::now());
            let result = compete(src, recipes, &m, name, opts, units, samples.as_ref(), &mut trials);
            trials.finish(name);
            if trials.complete && let (Ok(id), Some(cache)) = (&result, cache)
                && let Err(e) = cache.write(name, data, *id)
            {
                eprintln!("autotune {name}: cannot cache decision: {e}");
            }
            result
        };
        match decision {
            Ok(0) => eprintln!("autotune {name}: selected default"),
            Ok(i) => {
                let winner = policy.algorithms[i - 1].clone();
                eprintln!("autotune {name}: selected {winner}");
                decided.insert(name.clone(), winner.clone());
                choices.insert(name.clone(), winner);
            }
            Err(e) => eprintln!("autotune {name}: {e}; selected default"),
        }
    }
    if choices.is_empty() {
        return (m, decided);
    }
    // Se vuelve a leer el fuente: las constantes ya elegidas tienen que seguir puestas.
    choices.extend(constants.clone());
    match parse_for_target(opts, src, recipes, &choices, units) {
        Ok(chosen) => (chosen, decided),
        Err(e) => {
            eprintln!("autotune: {e}; reverting to default");
            for v in decided.values_mut() { *v = DEFAULT_GRAPH.to_string(); }
            (m, decided)
        }
    }
}

#[test]
fn preparation_candidates_keep_the_helpers_thread_limit() {
    let source = "module bench v1
        workload inputs { rows(256,256) repetition(1) }
        schedule cache { reuse(prepared) }
        schedule choose { autotune(algorithms(cache),workload(inputs)) }
        schedule serial { parallel(1) }
        tensor project using choose = contract_tensor(specialize(256,256),frozen prepare(tile=16))";
    let serial = format!("{source} optimize project_prepare using serial");
    let opts = PlanOptions::default().with_cpu_threads(4);
    for choices in [BTreeMap::new(), BTreeMap::from([("project".into(), "cache".into())])] {
        let emit = |src| {
            let m = osir_core::parser::parse_with_algorithms(src, "", &choices).unwrap();
            candidate(m, "project", opts).unwrap().0
        };
        let pool = "call i64 @osir_rt_par_for_parts";
        assert!(emit(source).contains(pool));
        let isolated = emit(&serial);
        assert!(!isolated.contains(pool));
        assert_eq!(isolated.contains("@candidate_kernel.state ="), !choices.is_empty());
    }
}

#[test]
fn split_must_beat_both_fixed_branches_in_every_validation_round() {
    let choose = |row: &str, tail| {
        let fields = row.split_whitespace().cycle().take(18).collect::<Vec<_>>();
        dispatch_winner(3, &fields, tail, false).unwrap()
    };
    assert_eq!(choose("100 110 90 100 80 98", false), 3);
    assert_eq!(choose("100 110 90 100 80 98", true), 1);
    assert_eq!(choose("100 110 80 100 85 95", false), 1);
    assert_eq!(choose("80 100 100 110 85 95", false), 0);
    let data = "100 110 90 100 80 95 100 110 90 100 80 95 100 110 90 100 89 99";
    let fields = data.split_whitespace().collect::<Vec<_>>();
    assert_eq!(dispatch_winner(2, &fields, false, false).unwrap(), 1);
    assert!(dispatch_winner(2, &fields[1..], false, false).is_err());
}

#[test]
fn throughput_keeps_latency_guards_and_checks_every_mean() {
    let accept = |sample: &str| {
        let data = sample.split_whitespace().cycle().take(18).collect::<Vec<_>>();
        wins(&data, 2, 1, 0, false, true)
    };
    assert!(accept("100 110 200 95 112 190").unwrap());
    assert!(!accept("100 110 200 95 113 180").unwrap());
    assert!(!accept("100 110 200 96 100 180").unwrap());
    assert!(!accept("100 110 200 95 100 180 100 110 200 95 100 191").unwrap());
    for bad in ["NaN", "inf", "0", "-1"] {
        assert!(accept(&format!("100 110 200 95 100 {bad}")).is_err());
    }
    let split = |sample: &str| {
        let fields = sample.split_whitespace().cycle().take(27).collect::<Vec<_>>();
        dispatch_winner(2, &fields, false, true).unwrap()
    };
    assert_eq!(split("100 110 120 90 100 100 80 90 96"), 1);
    assert_eq!(split("100 110 120 90 100 100 80 90 95"), 2);
}

#[test]
fn bounded_strategies_share_a_module_budget() {
    let mut trials = Trials::new();
    trials.bytes = 10;
    trials.kernels = 2;
    trials.started = Some(std::time::Instant::now());
    trials.charge(6).unwrap();
    trials.finish("first");
    trials.charge(1024).unwrap(); // unrelated schedule
    trials.started = Some(std::time::Instant::now());
    assert!(trials.charge(5).is_err());
    trials.charge(4).unwrap();
    assert!(trials.charge(0).is_err());
    trials.remaining = std::time::Duration::ZERO;
    assert!(trials.check().is_err());
}
