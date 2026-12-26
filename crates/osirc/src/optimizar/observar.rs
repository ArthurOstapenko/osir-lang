//! Lo que el programa hace de verdad con su carga: pone avisos en el LLVM ya generado
//! (`--observe`), lee lo que escribe `observa.c` y lo resume por función.
//!
//! Los avisos no cambian el resultado. Sí el tiempo: por eso solo sirven para ordenar la
//! búsqueda y saber los tamaños, nunca para decidir qué versión gana.

use osir_core::facts::child_regions;
use osir_core::{CapMode, FnDecl, Module, NodeKind, RegionId, TypeExpr};
use osir_plan::ModulePlan;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::io::{Error, Result};
use std::path::Path;

pub const RUNTIME: &str = include_str!("observa.c");

/// Lo que puede tardar: bucles, reservas y E/S. Una función pequeña que se llama dentro de un
/// bucle se cuenta en quien la llama; avisar en ella costaría más que ella.
fn worth_watching(m: &Module, r: RegionId) -> bool {
    m.region(r).nodes.iter().any(|&n| {
        let k = &m.node(n).kind;
        matches!(k, NodeKind::RegionAlloc { .. } | NodeKind::Io { .. } | NodeKind::ForeignCall { .. }
            | NodeKind::ThetaSeq { .. } | NodeKind::ThetaWhile { .. } | NodeKind::Fold { .. } | NodeKind::ParMap { .. }
            | NodeKind::ParFor { .. } | NodeKind::ParBlocks { .. } | NodeKind::ParCompact { .. } | NodeKind::ParMapReduce { .. })
            || child_regions(k).into_iter().any(|c| worth_watching(m, c))
    })
}

/// Trozos de una lista separada por comas, sin partir `{ i64, i64 }` ni `(...)`.
fn split_params(text: &str) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0i32, 0);
    for (i, c) in text.char_indices() {
        match c {
            '{' | '(' | '[' | '<' => depth += 1,
            '}' | ')' | ']' | '>' => depth -= 1,
            ',' if depth == 0 => {
                out.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if !text[start..].trim().is_empty() {
        out.push(text[start..].trim());
    }
    out
}

/// Los argumentos de una llamada a `callee` en una línea de LLVM.
fn call_args<'a>(line: &'a str, callee: &str) -> Option<Vec<&'a str>> {
    let at = line.find(&format!("{callee}("))? + callee.len() + 1;
    if !line[..at].contains("call ") {
        return None;
    }
    let mut depth = 1;
    let end = line[at..].char_indices().find_map(|(i, c)| {
        depth += match c {
            '(' => 1,
            ')' => -1,
            _ => 0,
        };
        (depth == 0).then_some(at + i)
    })?;
    Some(split_params(&line[at..end]))
}

/// Un valor escalar de LLVM llevado a `i64`.
fn widened(ty: &str, name: &str, id: usize) -> Option<(String, String)> {
    let w = format!("%obs.w{id}");
    Some(match ty {
        "i64" => (String::new(), name.to_string()),
        "ptr" => (format!("  {w} = ptrtoint ptr {name} to i64\n"), w),
        "i1" | "i8" | "i16" | "i32" => (format!("  {w} = zext {ty} {name} to i64\n"), w),
        "double" => (format!("  {w} = bitcast double {name} to i64\n"), w),
        "float" | "half" => {
            let int = if ty == "float" { "i32" } else { "i16" };
            (format!("  {w}.i = bitcast {ty} {name} to {int}\n  {w} = zext {int} {w}.i to i64\n"), w)
        }
        _ => return None,
    })
}

/// El aviso de entrada de una función y sus tipos para el descriptor.
fn entry_hook(m: &Module, f: &FnDecl, plan: Option<&osir_plan::FunctionPlan>, id: usize, header: &str) -> (String, String) {
    let params = header.find('(').and_then(|a| header.rfind(") ").map(|b| split_params(&header[a + 1..b]))).unwrap_or_default();
    let part = |p: &str| -> Option<(String, String)> {
        let (ty, name) = (p.split_whitespace().next()?, p.split_whitespace().last()?);
        name.starts_with('%').then(|| (ty.to_string(), name.to_string()))
    };
    let params: Vec<_> = params.into_iter().filter_map(part).collect();
    // Con reloj, ficheros o atómicos, la misma entrada no da siempre lo mismo.
    let mut pure = !f.params.iter().any(|(_, t)| match t {
        TypeExpr::StateToken(r) => r == "world",
        TypeExpr::Slice { cap, .. } => !matches!(cap, CapMode::Shr | CapMode::Mut),
        TypeExpr::EffectToken(_) | TypeExpr::Opaque(_) => true,
        _ => false,
    });
    let (mut code, mut kinds, mut values) = (String::new(), String::new(), Vec::new());
    let mut i = 0;
    while i < params.len() && values.len() < 60 {
        let (ty, name) = &params[i];
        i += 1;
        let source = &name[1..];
        if ty == "ptr" {
            if params.get(i).is_none_or(|(t, n)| t != "i64" || *n != format!("{name}_len")) {
                pure = false;
                continue;
            }
            let bytes = f.params.iter().find(|(n, _)| n == source).and_then(|(_, t)| match t {
                TypeExpr::Slice { elem, .. } => elem.view_bytes(),
                _ => None,
            });
            let written = plan.and_then(|p| p.param_attrs.get(source)).is_some_and(|a| a.writeonly);
            match bytes {
                Some(b) if !written => { let _ = write!(kinds, " L{b}"); }
                _ => {
                    pure &= written;
                    kinds.push_str(" E");
                }
            }
            let (line, v) = widened("ptr", name, values.len()).unwrap();
            code.push_str(&line);
            values.push(v);
            values.push(format!("{name}_len"));
            i += 1;
        } else if let Some((line, v)) = widened(ty, name, values.len()) {
            code.push_str(&line);
            values.push(v);
            kinds.push_str(" S");
        } else {
            pure = false;
        }
    }
    // Sin entradas no hay nada que repetir.
    pure &= kinds.contains('L') || kinds.contains('S');
    // Los grafos con temporales llevan st<world> por sus reservas.
    // Solo la prueba de independencia del parser habilita P.
    if let Some((width, params)) = super::perfil::filas(m, &f.name)
        && params.len() <= 6 && kinds == format!("{} E", " L4".repeat(params.len() + 1))
    {
        let _ = write!(kinds, " P{width}");
    }
    let n = values.len().max(1);
    let _ = writeln!(code, "  %obs.v = alloca [{n} x i64], align 8");
    for (k, v) in values.iter().enumerate() {
        let _ = writeln!(code, "  %obs.p{k} = getelementptr inbounds i64, ptr %obs.v, i64 {k}\n  store i64 {v}, ptr %obs.p{k}, align 8");
    }
    let _ = writeln!(code, "  call void @osir_obs_entra(ptr @osir_obs_desc, i32 {id}, ptr %obs.v)");
    (code, format!("{} {}{kinds}", f.name, if pure { '+' } else { '-' }))
}

/// Las llamadas del runtime que despiertan a otros hilos.
const SHARING: [&str; 17] = ["@osir_rt_par_for", "@osir_rt_par_for_parts", "@osir_rt_auto_parts", "@osir_rt_grouped_parts",
    "@osir_rt_affinity_parts", "@osir_rt_grouped_affinity", "@osir_rt_scan", "@osir_rt_scan_sum", "@osir_rt_histogram", "@osir_rt_table",
    "@osir_rt_table_cached", "@osir_rt_pack", "@osir_rt_pack_auto", "@osir_rt_dot", "@osir_rt_relu", "@osir_rt_loop", "@osir_rt_loop_cached"];

/// Si el módulo reparte trabajo entre hilos en algún sitio.
pub fn shares_work(ll: &str) -> bool {
    ll.lines().any(|l| call_args(l, "@pthread_create").is_some() || SHARING.iter().any(|s| call_args(l, s).is_some()))
}

/// El módulo con avisos en cada función con bucles, reservas o E/S.
pub fn instrument(m: &Module, plan: &ModulePlan, ll: &str) -> String {
    let watched: HashMap<&str, (usize, &FnDecl)> = m.functions.iter().enumerate()
        .filter(|(_, f)| !f.name.contains(char::is_whitespace) && f.name.len() < 120 && worth_watching(m, f.body))
        .map(|(i, f)| (f.name.as_str(), (i, f))).collect();
    let mut desc: Vec<String> = Vec::new();
    let mut out = String::with_capacity(ll.len() + ll.len() / 8);
    // Dentro de una función vigilada: su número y si falta el aviso de entrada.
    let mut inside: Option<(usize, Option<String>)> = None;
    for line in ll.split_inclusive('\n') {
        let text = line.trim_end();
        if line.starts_with("define ") && text.ends_with('{') {
            let name = line.find('@').map(|a| &line[a + 1..]).and_then(|r| r.split('(').next()).unwrap_or_default().trim_matches('"');
            inside = watched.get(name).map(|&(i, f)| {
                let id = desc.len();
                let (code, d) = entry_hook(m, f, plan.functions.get(i), id, text);
                desc.push(d);
                (id, Some(code))
            });
            out.push_str(line);
            continue;
        }
        if text == "}" {
            inside = None;
        }
        let Some((id, pending)) = &mut inside else {
            out.push_str(line);
            continue;
        };
        let is_label = !line.starts_with(' ') && text.split(" ;").next().is_some_and(|t| t.trim_end().ends_with(':'));
        if is_label || text.is_empty() {
            out.push_str(line);
            continue;
        }
        if let Some(code) = pending.take() {
            out.push_str(&code);
        }
        let body = text.trim_start();
        if body.starts_with("ret ") {
            let _ = writeln!(out, "  call void @osir_obs_sale(i32 {id})");
        } else if body.contains("call ") {
            let count = |a: &str| a.split_whitespace().last().filter(|_| a.starts_with("i64")).map(str::to_string);
            if let Some([n, size]) = call_args(body, "@calloc").as_deref() && let (Some(n), Some(size)) = (count(n), count(size)) {
                let _ = writeln!(out, "  call void @osir_obs_reserva(i32 {id}, i64 {n}, i64 {size})");
            }
            for callee in ["@malloc", "@osir_io_alloc", "@osir_rt_scratch_alloc", "@osir_rt_pack_alloc"] {
                if let Some(n) = call_args(body, callee).and_then(|a| a.first().and_then(|a| count(a))) {
                    let _ = writeln!(out, "  call void @osir_obs_reserva(i32 {id}, i64 {n}, i64 1)");
                }
            }
            if SHARING.iter().any(|s| call_args(body, s).is_some()) {
                let _ = writeln!(out, "  call void @osir_obs_reparte(i32 {id})");
            }
        }
        out.push_str(line);
    }
    let text = desc.iter().map(|d| format!("{d}\n")).collect::<String>();
    let quoted: String = text.bytes().map(|b| if b.is_ascii_graphic() && b != b'"' && b != b'\\' || b == b' ' { (b as char).to_string() } else { format!("\\{b:02X}") }).collect();
    let _ = write!(
        out,
        "\n@osir_obs_desc = internal constant [{} x i8] c\"{quoted}\\00\", align 1\ndeclare void @osir_obs_entra(ptr, i32, ptr) nounwind\ndeclare void @osir_obs_sale(i32) nounwind\ndeclare void @osir_obs_reserva(i32, i64, i64) nounwind\ndeclare void @osir_obs_reparte(i32) nounwind\n",
        text.len() + 1
    );
    out
}

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Funcion {
    pub calls: u64,
    pub own_ns: u64,
    pub total_ns: u64,
    pub allocs: u64,
    pub bytes: u64,
    pub launches: u64,
    /// Longitudes de sus slices → (llamadas, ns).
    pub shapes: BTreeMap<Vec<u64>, (u64, u64)>,
    /// Llamadas miradas, las que repiten una entrada y el tiempo de esas.
    pub looked: u64,
    pub repeated: u64,
    pub repeated_ns: u64,
    pub prefix_calls: u64,
    pub prefix_rows: u64,
    pub prefix_cap: u64,
}

/// Veces, bytes y nanosegundos de algo que se ha hecho con la GPU.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Cuenta {
    pub times: u64,
    pub bytes: u64,
    pub ns: u64,
}

impl Cuenta {
    fn add(&mut self, o: &Cuenta) {
        self.times += o.times;
        self.bytes += o.bytes;
        self.ns += o.ns;
    }
}

/// Lo que sube a la GPU y lo que baja, cada cosa con su motivo, como lo escribe `observa.c`.
pub const UP: [(&str, &str); 4] = [
    ("sube_zona", "memoria residente, la primera vez"),
    ("sube_cambio", "memoria residente que el programa ha cambiado"),
    ("sube_suelto", "memoria que no es residente: se copia en cada llamada"),
    ("sube_paso", "escalares y otros argumentos pequeños"),
];
pub const DOWN: [(&str, &str); 4] = [
    ("baja_salida", "la salida de un bucle, en cada llamada"),
    ("baja_pide", "lo que el programa pide"),
    ("baja_cpu", "lo que va a tocar la CPU"),
    ("baja_trampa", "si algo ha fallado"),
];
/// Lo demás: kernels, esperas del host, compilaciones para la GPU y copias dentro de ella.
const REST: [&str; 4] = ["calcula", "espera", "compila", "dentro"];

/// Lo que una función ha hecho con la GPU.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Gpu(BTreeMap<&'static str, Cuenta>);

impl Gpu {
    pub fn of(&self, what: &str) -> Cuenta {
        self.0.get(what).copied().unwrap_or_default()
    }

    fn sum(&self, what: &[(&str, &str)]) -> Cuenta {
        let mut all = Cuenta::default();
        what.iter().for_each(|(w, _)| all.add(&self.of(w)));
        all
    }

    pub fn up(&self) -> Cuenta {
        self.sum(&UP)
    }

    pub fn down(&self) -> Cuenta {
        self.sum(&DOWN)
    }

    /// Lo que cruza entre el host y la GPU, en los dos sentidos.
    pub fn moved(&self) -> u64 {
        self.up().bytes + self.down().bytes
    }

    fn add(&mut self, o: &Gpu) {
        o.0.iter().for_each(|(k, c)| self.0.entry(k).or_default().add(c));
    }
}

/// Lo observado, sumado entre procesos, hilos y casos.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Observacion {
    pub functions: BTreeMap<String, Funcion>,
    /// (quien llama, a quién) → llamadas. «-» es el programa o un hilo de trabajo.
    pub calls: BTreeMap<(String, String), u64>,
    /// Con `--target=auto`, lo de cada función en la GPU. «-» es lo que no es de ninguna: lo que se espera y se
    /// copia para un lote entero, o lo que pide el programa.
    pub gpu: BTreeMap<String, Gpu>,
    /// Lo que han durado los procesos por dentro: en cada uno, su hilo más ocupado.
    pub busy_ns: u64,
    /// Algún caso no se ha podido observar: lo visto no dice lo que pesa cada función.
    pub partial: bool,
}

impl Observacion {
    /// Suma un fichero de `observa.c`, con su peso.
    pub fn add(&mut self, text: &str, weight: u64) -> Result<()> {
        let invalid = || Error::other("observación incompleta o dañada");
        let mut lines = text.lines();
        if lines.next() != Some("osir-observe-v1") || text.lines().last() != Some("fin") {
            return Err(invalid());
        }
        for line in lines.take_while(|l| *l != "fin") {
            let f: Vec<&str> = line.split(' ').collect();
            let nums = |from: usize| f.get(from..).unwrap_or_default().iter().map(|v| v.parse::<u64>().map_err(|_| invalid())).collect::<Result<Vec<u64>>>();
            let name = f.get(1).ok_or_else(invalid)?.to_string();
            if f[0] == "a" {
                let to = f.get(2).ok_or_else(invalid)?.to_string();
                *self.calls.entry((name, to)).or_default() += nums(3)?.first().ok_or_else(invalid)? * weight;
                continue;
            }
            if f[0] == "g" {
                let what = f.get(2).ok_or_else(invalid)?;
                let what = UP.iter().chain(&DOWN).map(|(w, _)| *w).chain(REST).find(|w| w == what).ok_or_else(invalid)?;
                let &[times, bytes, ns] = &nums(3)?[..] else { return Err(invalid()) };
                let all = Cuenta { times: times * weight, bytes: bytes * weight, ns: ns * weight };
                self.gpu.entry(name).or_default().0.entry(what).or_default().add(&all);
                continue;
            }
            if f[0] == "d" {
                self.busy_ns += nums(2)?.first().ok_or_else(invalid)? * weight;
                continue;
            }
            let e = self.functions.entry(name).or_default();
            match (f[0], &nums(2)?[..]) {
                ("f", &[calls, own, total, allocs, bytes, launches]) => {
                    for (to, v) in [(&mut e.calls, calls), (&mut e.own_ns, own), (&mut e.total_ns, total), (&mut e.allocs, allocs), (&mut e.bytes, bytes), (&mut e.launches, launches)] {
                        *to += v * weight;
                    }
                }
                ("t", [calls, ns, lens @ ..]) if !lens.is_empty() => {
                    let s = e.shapes.entry(lens.to_vec()).or_default();
                    s.0 += calls * weight;
                    s.1 += ns * weight;
                }
                ("r", &[looked, repeated, ns]) => {
                    e.looked += looked * weight;
                    e.repeated += repeated * weight;
                    e.repeated_ns += ns * weight;
                }
                ("p", &[calls, rows, cap]) if cap <= 65536 => {
                    e.prefix_calls += calls * weight;
                    e.prefix_rows += rows * weight;
                    e.prefix_cap = e.prefix_cap.max(cap);
                }
                ("o", [_]) => {}
                _ => return Err(invalid()),
            }
        }
        Ok(())
    }

    /// Los ficheros `base.<pid>` que ha dejado una ejecución. Los borra al leerlos.
    pub fn collect(&mut self, base: &Path, weight: u64) -> Result<usize> {
        let dir = base.parent().ok_or_else(|| Error::other("ruta de observación sin directorio"))?;
        let prefix = format!("{}.", base.file_name().unwrap_or_default().to_string_lossy());
        let mut n = 0;
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                self.add(&std::fs::read_to_string(entry.path())?, weight)?;
                std::fs::remove_file(entry.path())?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Tiempo propio de todas: el que se reparte entre funciones, sumando hilos.
    pub fn own_total(&self) -> u64 {
        self.functions.values().map(|f| f.own_ns).sum()
    }

    /// Parte del tiempo que pasa dentro de una función, con lo que llama. `None` si no se la
    /// ha visto: no se sabe, que no es lo mismo que cero. Con varios hilos vale la mayor de dos: la
    /// del trabajo de todos y la de lo que dura el programa, donde un tramo en serie pesa más.
    pub fn share(&self, name: &str) -> Option<f64> {
        let f = self.functions.get(name).filter(|_| !self.partial)?;
        let all = self.own_total().min(if self.busy_ns > 0 { self.busy_ns } else { u64::MAX });
        (all > 0).then(|| (f.total_ns as f64 / all as f64).min(1.0))
    }

    /// Lo de la GPU entre todas.
    pub fn gpu_total(&self) -> Gpu {
        let mut all = Gpu::default();
        self.gpu.values().for_each(|g| all.add(g));
        all
    }

    /// Las que más tiempo propio tienen, de mayor a menor.
    pub fn hottest(&self) -> Vec<(&str, &Funcion)> {
        let mut v: Vec<_> = self.functions.iter().map(|(n, f)| (n.as_str(), f)).collect();
        v.sort_by(|a, b| b.1.own_ns.cmp(&a.1.own_ns).then(a.0.cmp(b.0)));
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_keep_nested_commas_together() {
        assert_eq!(split_params("ptr noalias %a, { i64, i64 } %b, i64 %c"), ["ptr noalias %a", "{ i64, i64 } %b", "i64 %c"]);
        assert_eq!(call_args("%x = call noalias ptr @calloc(i64 %n, i64 1)", "@calloc").unwrap(), ["i64 %n", "i64 1"]);
        assert!(call_args("declare ptr @calloc(i64, i64)", "@calloc").is_none());
        assert!(call_args("call void @osir_rt_par_for_parts(i64 1)", "@osir_rt_par_for").is_none());
        assert!(shares_work("  %r = call i64 @osir_rt_par_for_parts(i64 1)\n") && shares_work("  call void @osir_rt_scan(i64 1)\n"));
        assert!(!shares_work("declare i64 @osir_rt_par_for_parts(i64)\n  call void @osir_rt_scratch_free(ptr %p)\n"));
    }

    #[test]
    fn reports_add_up_and_damaged_ones_are_refused() {
        let text = "osir-observe-v1\nf g 2 60 100 1 4096 3\nt g 2 100 8 16\na - g 2\nr g 2 1 50\nfin\n";
        let mut o = Observacion::default();
        o.add(text, 1).unwrap();
        o.add(text, 3).unwrap();
        let g = &o.functions["g"];
        assert_eq!((g.calls, g.own_ns, g.total_ns, g.bytes, g.launches), (8, 240, 400, 16384, 12));
        assert_eq!(g.shapes[&vec![8, 16]], (8, 400));
        assert_eq!((g.looked, g.repeated, g.repeated_ns), (8, 4, 200));
        assert_eq!(o.calls[&("-".into(), "g".into())], 8);
        assert_eq!(o.share("g"), Some(1.0));
        assert_eq!(o.share("nadie"), None);
        for bad in ["", "osir-observe-v1\nf g 1\nfin\n", "osir-observe-v1\nf g 2 60 100 1 4096 3\n", "osir-observe-v1\nf g x 1 1 1 1 1\nfin\n"] {
            assert!(Observacion::default().add(bad, 1).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_goes_to_the_gpu_adds_up_by_function() {
        let mut o = Observacion::default();
        let text = "osir-observe-v1\ng f calcula 3 0 900\ng f sube_suelto 2 4096 10\ng f baja_salida 1 8 1\ng - espera 1 0 700\nfin\n";
        o.add(text, 1).unwrap();
        o.add(text, 2).unwrap();
        let f = &o.gpu["f"];
        assert_eq!((f.up().bytes, f.down().bytes, f.moved()), (12288, 24, 12312));
        assert_eq!(f.of("calcula"), Cuenta { times: 9, bytes: 0, ns: 2700 });
        assert_eq!((o.gpu_total().of("espera").ns, o.gpu_total().moved()), (2100, 12312));
        for bad in ["g f calcula 1 0", "g f nada 1 0 0", "g f", "g f calcula 1 0 0 0"] {
            assert!(Observacion::default().add(&format!("osir-observe-v1\n{bad}\nfin\n"), 1).is_err(), "{bad}");
        }
    }

    /// Los nombres y su orden están en tres sitios: aquí, en `observa.c` y en el runtime de dispositivos.
    #[test]
    fn the_runtime_and_the_reader_name_the_same_things() {
        let list = |text: &str, from: &str, to: &str| -> Vec<String> {
            let text = text.split_once(from).unwrap().1.split_once(to).unwrap().0;
            text.split(',').map(|w| w.trim().trim_matches('"').to_string()).collect()
        };
        let written = list(RUNTIME, "GPU_QUE[] = {", "};");
        let mut known: Vec<&str> = UP.iter().chain(&DOWN).map(|(w, _)| *w).chain(REST).collect();
        let codes = list(include_str!("../../../../runtime/osir_dot.c"), "enum { OBS_", " };");
        let codes: Vec<String> = codes.iter().map(|c| c.trim_start_matches("OBS_").to_lowercase()).collect();
        assert_eq!(codes.len(), written.len());
        for (code, name) in codes.iter().zip(&written) {
            assert!(name == code || name.split_once('_').is_some_and(|(_, w)| w == code), "{code} no es {name}");
        }
        let mut sorted = written.clone();
        sorted.sort();
        known.sort_unstable();
        assert_eq!(sorted, known);
    }

    /// Diez hilos trabajan 0,9 s mientras uno solo hace los 0,1 s de antes: ese tramo es el 10 % de lo
    /// que dura el programa, aunque del trabajo sea un 1 %.
    #[test]
    fn a_serial_stretch_weighs_what_it_lasts() {
        let mut o = Observacion::default();
        o.add("osir-observe-v1\nd - 1000\nf serie 1 100 100 0 0 0\nf reparte 10 9000 9000 0 0 0\nfin\n", 1).unwrap();
        assert_eq!(o.share("serie"), Some(0.1));
        assert_eq!(o.share("reparte"), Some(1.0));
        assert_eq!(o.share("otra"), None);
        o.partial = true;
        assert_eq!(o.share("serie"), None);
    }
}
