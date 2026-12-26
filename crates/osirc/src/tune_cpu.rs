//! Offline calibration of the verified generic row function selected by the user.
use crate::tune::{
    RUNTIME, Scratch, arch_flags, parse_shapes, signature, stable_improvement, valid_shape,
};
use osir_core::{FnDecl, Module};
use osir_plan::{
    CpuSchedule, CpuVariant, ModulePlan, PlanOptions, ShapeVolumes, plan_module, row_kernel,
};
use std::collections::{BTreeSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::io::{Error, Result};
use std::{env, fs, process::Command};

fn schedules(max: u32, policy: Option<&osir_core::Schedule>) -> Result<Vec<CpuSchedule>> {
    let default = osir_core::Schedule::default();
    let policy = policy.unwrap_or(&default);
    let max = policy.threads.unwrap_or(max).min(max);
    let threads = if policy.thread_choices.is_empty() {
        BTreeSet::from([1, 2.min(max), max.div_ceil(2), max])
    } else {
        policy
            .thread_choices
            .iter()
            .copied()
            .filter(|&t| t <= max)
            .collect()
    };
    let mut list = Vec::new();
    for t in threads {
        let splits: &[u32] = if t == 1 {
            &[0]
        } else if policy.parts.is_empty() {
            &[1, 4]
        } else {
            &policy.parts
        };
        for &parts in splits {
            if t * parts > 64 {
                continue;
            }
            for width in [0, 1, 4, 8] {
                if policy.widths.is_empty() || policy.widths.contains(&width) {
                    let factors: &[u32] = if policy.interleave.is_empty() {
                        &[0]
                    } else {
                        &policy.interleave
                    };
                    for &interleave in factors {
                        let fixed = [policy.affinity];
                        let affinity_choices = if policy.affinity_choices.is_empty() || t == 1 {
                            &fixed[..]
                        } else {
                            &policy.affinity_choices
                        };
                        let mut seen = BTreeSet::new();
                        for &requested in affinity_choices {
                            let affinity = crate::tune::effective_affinity(requested);
                            if !seen.insert(affinity) {
                                continue;
                            }
                            list.push(CpuSchedule {
                                affinity,
                                threads: t,
                                parts_per_thread: parts,
                                width,
                                interleave,
                            });
                        }
                    }
                }
            }
        }
    }
    if list.is_empty() || list.len() > 128 {
        return Err(Error::other(
            "autotune requires 1..=128 feasible schedules after thread and partition limits",
        ));
    }
    Ok(list)
}

fn key(src: &str, threads: u32, policy: Option<&osir_core::Schedule>) -> Result<String> {
    let mut hash = DefaultHasher::new();
    src.hash(&mut hash);
    format!("{policy:?}").hash(&mut hash);
    if policy.is_some_and(|p| !p.affinity_choices.is_empty() || p.affinity != osir_core::CpuAffinity::System) {
        crate::tune::affinity_key().hash(&mut hash);
    }
    Ok(format!(
        "{} source={:016x}",
        signature("osir-cpu-v3", threads)?,
        hash.finish()
    ))
}

// Each row contains an exact shape, a candidate ID and three independently
// measured (base median, base p95, candidate median, candidate p95) sets.
fn parse(data: &str, expected: &str, choices: &[CpuSchedule]) -> Result<Vec<CpuVariant>> {
    let mut lines = data.lines();
    if lines.next() != Some(expected) {
        return Err(Error::other("CPU, threads, compiler or source changed"));
    }
    let mut seen = BTreeSet::new();
    let mut variants = Vec::new();
    for line in lines {
        let invalid = || Error::other("invalid CPU profile row");
        let mut fields = line.split_whitespace();
        let mut number = || {
            fields
                .next()
                .and_then(|v| v.parse::<u32>().ok())
                .ok_or_else(invalid)
        };
        let (dim, rows, id) = (number()?, number()?, number()?);
        if !valid_shape((dim, rows))
            || !seen.insert((dim, rows))
            || seen.len() > 64
            || id as usize > choices.len()
        {
            return Err(invalid());
        }
        if stable_improvement(fields)? && id != 0 && choices[id as usize - 1].fits_work(dim, rows) {
            variants.push(CpuVariant {
                dim,
                rows,
                schedule: choices[id as usize - 1],
            });
        }
    }
    if seen.is_empty() {
        return Err(Error::other("no CPU measurements"));
    }
    Ok(variants)
}

pub fn apply(path: &str, src: &str, m: &Module, plan: &mut ModulePlan) -> Result<()> {
    if fs::metadata(path)?.len() > 1048576 {
        return Err(Error::other("oversized CPU profile"));
    }
    apply_any(&fs::read_to_string(path)?, src, m, plan)
}

/// Un perfil de `tune-cpu` de cualquier clase, ya leído.
pub fn apply_any(text: &str, src: &str, m: &Module, plan: &mut ModulePlan) -> Result<()> {
    if text.starts_with(crate::tune_shapes::program::MAGIC) {
        return crate::tune_shapes::program::load(text,src,m,plan);
    }
    if text.len()>65536 {return Err(Error::other("oversized CPU profile"))}
    if text.starts_with(crate::tune_shapes::MAGIC) {
        return crate::tune_shapes::apply(text, src, m, plan);
    }
    apply_text(text, src, m, plan)
}

pub fn apply_text(text: &str, src: &str, m: &Module, plan: &mut ModulePlan) -> Result<()> {
    if text.starts_with(crate::tune_shapes::MAGIC) {
        return Err(Error::other("automatic graph profiles require --cpu-profile without --config"));
    }
    let (name, data) = text
        .split_once('\n')
        .ok_or_else(|| Error::other("missing function"))?;
    let i = m
        .functions
        .iter()
        .position(|f| f.name == name && row_kernel(m, f).is_some())
        .ok_or_else(|| Error::other("incompatible row function"))?;
    let threads = plan.options.cpu_threads;
    plan.functions[i].add_profile(parse(
        data,
        &format!("{} fn={name}", key(src, threads, m.schedules.get(name))?),
        &schedules(threads, m.schedules.get(name))?,
    )?);
    Ok(())
}

fn compile(
    m: &Module,
    func: &FnDecl,
    opts: PlanOptions,
    choices: &[CpuSchedule],
    dir: &std::path::Path,
) -> Result<()> {
    let explicit = row_kernel(m, func).ok_or_else(|| {
        Error::other("expected two shared f32 slices, mutable f32 output, optional u64 dim and a par_for with a reassociable f32 sum")
    })?;
    let count = choices.len() + 1;
    let (define, dim) = if explicit {
        ("#define EXPLICIT_DIM\n", ",int64_t")
    } else {
        ("", "")
    };
    let mut header = format!(
        "{define}typedef void Kernel(const float*,int64_t,const float*,int64_t,float*,int64_t{dim});\n"
    );
    let names: Vec<_> = (0..count).map(|i| format!("candidate_{i}")).collect();
    for name in &names {
        header.push_str(&format!("extern Kernel {name};\n"));
    }
    header.push_str(&format!(
        "static Kernel *variants[] = {{ {} }};\n",
        names.join(", ")
    ));
    if choices.iter().any(|s| s.affinity != osir_core::CpuAffinity::System) {
        header.push_str("#define OSIR_TUNE_AFFINITY 1\n");
    }
    fs::write(dir.join("variants.h"), header)?;
    fs::write(dir.join("bench.c"), include_str!("tune_cpu.c"))?;
    fs::write(dir.join("rt.c"), RUNTIME)?;
    // Compilar las candidatas es casi todo el tiempo de `tune-cpu` (docs/07 §5.16) y
    // `clang` compila cada módulo en un solo hilo: se reparten, por turnos, en un módulo
    // por núcleo y se compilan a la vez. Solo `candidate_i` tiene enlace externo, así
    // que los módulos se enlazan sin choques, y cada función se baja igual que en un
    // módulo único (docs/07 §5.17).
    let jobs = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(count);
    let mut sources = vec!["bench.c".to_string(), "rt.c".to_string()];
    for g in 0..jobs {
        let ids: Vec<usize> = (g..count).step_by(jobs).collect();
        let mut isolated = m.clone();
        isolated.foreigns.clear();
        isolated.schedules.clear();
        if let Some(policy) = m.schedules.get(&func.name) {
            for &i in &ids {
                isolated.schedules.insert(names[i].clone(), policy.clone());
            }
        }
        isolated.functions = ids
            .iter()
            .map(|&i| FnDecl {
                name: names[i].clone(),
                ..func.clone()
            })
            .collect();
        let mut plan = plan_module(&isolated, opts);
        for (p, &i) in plan.functions.iter_mut().zip(&ids) {
            p.cpu_variants.clear();
            p.cpu_rules.clear();
            p.local_shapes.clear();
            // La candidata 0 es el compilador sin tocar.
            if let Some(&s) = i.checked_sub(1).and_then(|k| choices.get(k)) {
                p.cpu_threads = s.threads;
                p.cpu_schedule = Some(s);
            }
        }
        let ir = osir_llvm::emit_llvm_ir(&isolated, &plan).map_err(Error::other)?;
        let file = format!("variants{g}.ll");
        fs::write(dir.join(&file), ir)?;
        sources.push(file);
    }
    let flags = [
        &["-O3"][..],
        arch_flags(),
        &["-pthread", "-Wno-override-module", "-Wno-pass-failed"],
    ]
    .concat();
    let mut objects = Vec::new();
    let mut children = Vec::new();
    for src in &sources {
        let object = format!(
            "{}.o",
            src.rsplit_once('.').map_or(src.as_str(), |(stem, _)| stem)
        );
        let child = Command::new("clang")
            .current_dir(dir)
            .args(&flags)
            .args(["-c", src, "-o", &object])
            .spawn();
        objects.push(object);
        children.push(child);
    }
    // Se espera a todos antes de mirar si alguno falló.
    let statuses: Vec<_> = children
        .into_iter()
        .map(|c| c.and_then(|mut c| c.wait()))
        .collect();
    let mut built = true;
    for status in statuses {
        built &= status?.success();
    }
    built = built
        && Command::new("clang")
            .current_dir(dir)
            .args(["-pthread", "-o", "bench"])
            .args(&objects)
            .status()?
            .success();
    if !built {
        return Err(Error::other("cannot build generic CPU candidates"));
    }
    Ok(())
}

pub fn calibrate(
    m: &Module,
    src: &str,
    name: &str,
    shapes: &str,
    output: &str,
    opts: PlanOptions,
) -> Result<()> {
    let func = m
        .find_function(name)
        .ok_or_else(|| Error::other("unknown function"))?;
    let mut requested = parse_shapes(shapes)?;
    // Las formas fuera de la volumetría declarada no se calibran (hoja de ruta, punto
    // 9). Sin volumetría, la salida y el perfil son los de siempre.
    if let Some(volumes) = ShapeVolumes::of(m, func).filter(|v| !v.is_empty()) {
        let all: Vec<_> = requested.iter().copied().collect();
        print!("{}", volumes.explain_text(name, &all));
        requested.retain(|&(d, n)| volumes.outside(d, n).is_none());
        if requested.is_empty() {
            return Err(Error::other(
                "todas las formas pedidas caen fuera de la volumetría declarada: no hay nada que calibrar",
            ));
        }
    }
    let key = format!("{} fn={name}", key(src, opts.cpu_threads, m.schedules.get(name))?);
    let path = env::temp_dir().join(format!("osirc-cpu-{}", std::process::id()));
    fs::create_dir(&path)?;
    let scratch = Scratch(path);
    let choices = schedules(opts.cpu_threads, m.schedules.get(name))?;
    compile(m, func, opts, &choices, &scratch.0)?;
    let mut data = format!("{key}\n");
    for (d, n) in requested {
        // Candidate zero is the unmodified compiler, always eligible.
        let mut eligible = String::from("1");
        for s in &choices {
            eligible.push(if s.fits_work(d, n) { '1' } else { '0' });
        }
        let run = Command::new(scratch.0.join("bench"))
            .args([d.to_string(), n.to_string(), eligible])
            .output()?;
        if !run.status.success() {
            return Err(Error::other(format!("failed for {d}x{n}: {}", run.status)));
        }
        let row = String::from_utf8(run.stdout).map_err(Error::other)?;
        data.push_str(&format!("{d} {n} {row}"));
        let variants = parse(&data, &key, &choices)?;
        if let Some(v) = variants.iter().find(|v| v.dim == d && v.rows == n) {
            println!("{d}x{n}: {:?}", v.schedule);
        } else {
            println!("{d}x{n}: default");
        }
    }
    fs::write(output, format!("{name}\n{data}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_accept_stable_winners_for_the_exact_build() {
        let space = schedules(8, None).unwrap();
        let row = "7 513 3 100 110 90 100 100 110 90 100 100 110 90 100";
        let data = format!("key\n{row}\n");
        let choices = parse(&data, "key", &space).unwrap();
        assert_eq!(choices.len(), 1);
        // Even a seemingly fast 8-way split must not bypass the work floor.
        assert!(
            parse(&data.replace("513 3", "513 21"), "key", &space)
                .unwrap()
                .is_empty()
        );
        assert_eq!(choices[0].schedule.width, 4);
        assert_eq!(choices[0].schedule.threads, 1);
        for bad in ["99 100", "90 113"] {
            assert!(
                parse(&data.replacen("90 100", bad, 1), "key", &space)
                    .unwrap()
                    .is_empty()
            );
        }
        assert!(parse(&data, "other CPU", &space).is_err());
        assert!(parse(&format!("{data}{row}"), "key", &space).is_err());
        assert!(parse(&data.replace("90", "NaN"), "key", &space).is_err());
        assert!(parse(&data.replace("513 3", "513 99"), "key", &space).is_err());
        assert!(
            parse(&data.replace("513 3", "513 0"), "key", &space)
                .unwrap()
                .is_empty()
        );
    }
}

#[cfg(test)]
#[test]
fn profile_ids_use_the_same_constrained_grid_as_compilation() {
    let mut policy = osir_core::Schedule {
        threads: Some(5),
        thread_choices: vec![3, 5, 6],
        parts: vec![2, 16, 32],
        widths: vec![4],
        ..Default::default()
    };
    let grid = schedules(8, Some(&policy)).unwrap();
    assert_eq!(
        grid.iter()
            .map(|s| (s.threads, s.parts_per_thread, s.width))
            .collect::<Vec<_>>(),
        [(3, 2, 4), (3, 16, 4), (5, 2, 4)]
    );
    assert_eq!(schedules(4, Some(&policy)).unwrap(), grid[..2]);
    assert!(schedules(2, Some(&policy)).is_err());
    let data = "key\n64 65536 3 100 110 90 100 100 110 90 100 100 110 90 100";
    assert_eq!(parse(data, "key", &grid).unwrap()[0].schedule, grid[2]);
    assert!(parse(data, "key", &grid[..2]).is_err());
    policy.interleave = vec![0, 2, 4];
    let expanded = schedules(8, Some(&policy)).unwrap();
    assert_eq!(expanded.len(), grid.len() * 3);
    assert_eq!(
        parse(data, "key", &expanded).unwrap()[0]
            .schedule
            .interleave,
        4
    );
    policy.threads = None;
    policy.widths.clear();
    policy.thread_choices = (1..=64).collect();
    policy.parts = (1..=64).collect();
    assert!(schedules(64, Some(&policy)).is_err());
}
