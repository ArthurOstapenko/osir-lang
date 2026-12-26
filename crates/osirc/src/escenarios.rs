//! `osirc plan --config` (PLAN.md, «Escenarios de despliegue parametrizables (JSON)»,
//! paso 2): qué decidiría el compilador en cada escenario y en qué se diferencian.
//!
//! Cada escenario se prepara como un `osirc plan` normal: el módulo con las pistas del
//! escenario ([`Scenario::apply`]), las mismas opciones con sus hilos y su destino
//! ([`Scenario::options`]), y el backend CPU baja cada función de verdad para decir
//! qué versiones por tamaño y qué escritura no temporal emite.

use crate::tiempos::Tiempos;
use osir_core::{FnDecl, Module};
use osir_llvm::generic::GenericLlvmEmitter;
use osir_plan::{Config, ModulePlan, NonTemporal, PlanOptions, Scenario, decisions, diff_text};
use std::collections::HashMap;
use std::fs;
use std::fmt::Write;

/// Carga una sola vez cada perfil y lo incluye en la huella del binario.
pub fn load(path: &str, module: &Module) -> Result<(Config, HashMap<String, String>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("error reading {path}: {e}"))?;
    let mut config = Config::parse(&text, module).map_err(|e| format!("{path}:{e}"))?;
    let mut profiles = HashMap::new();
    let root = fs::canonicalize(path).map_err(|e| e.to_string())?;
    let dir = root.parent().ok_or("La configuración requiere un directorio")?;
    for name in config.scenarios.iter().filter_map(|s| s.cpu_profile.as_ref()) {
        if profiles.contains_key(name) {
            continue;
        }
        let file = dir.join(name).canonicalize().map_err(|e| format!("{name}: {e}"))?;
        if !file.starts_with(dir) || !file.is_file() || file.metadata().map_err(|e| e.to_string())?.len() > 65536 {
            return Err(format!("Perfil de CPU fuera del directorio o demasiado grande: {name}"));
        }
        let data = fs::read_to_string(file).map_err(|e| format!("{name}: {e}"))?;
        for byte in (data.len() as u64).to_le_bytes().into_iter().chain(data.bytes()) {
            config.fingerprint = (config.fingerprint ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        profiles.insert(name.clone(), data);
    }
    Ok((config, profiles))
}

/// Un subdirectorio por escenario evita colisiones en las clases y cabeceras.
pub fn build_all(args: &[String], config: &Config, output: &str) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let base = std::path::Path::new(output);
    let file = base.file_name().ok_or("Falta el nombre de la biblioteca")?;
    let mut children = args.to_vec();
    let flag = children.iter().position(|a| a == "--all-scenarios").ok_or("Falta --all-scenarios")?;
    let dest = children.iter().position(|a| a == "-o").ok_or("Falta -o")? + 1;
    let mut seen = std::collections::HashSet::new();
    for s in &config.scenarios {
        let path = base.with_file_name(&s.name);
        fs::create_dir_all(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let real = path.canonicalize().map_err(|e| e.to_string())?;
        if path.is_symlink() || !seen.insert(real) {
            return Err(format!("Directorio de escenario ambiguo: {}", path.display()));
        }
    }
    for s in &config.scenarios {
        let out = base.with_file_name(&s.name).join(file);
        children[flag] = format!("--scenario={}", s.name);
        children[dest] = out.to_string_lossy().to_string();
        let status = std::process::Command::new(&exe).args(&children).status().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("Falló la compilación del escenario {}", s.name));
        }
    }
    Ok(())
}

type Prepare<'a> = dyn Fn(Module, PlanOptions, Option<&str>) -> (Module, ModulePlan) + 'a;

/// Texto de `osirc plan --config`. Con `only`, ese escenario y su plan completo (YAML
/// y explicación); sin él, todos los escenarios y sus diferencias.
#[allow(clippy::too_many_arguments)]
pub fn plan(
    module: &Module,
    config: &Config,
    path: &str,
    only: Option<&str>,
    note: Option<&str>,
    base: PlanOptions,
    prepare: &Prepare<'_>,
    tiempos: &Tiempos,
) -> String {
    let mut out = config.header_text(path);
    out.push_str(note.unwrap_or_default());
    let mut all = Vec::new();
    for s in config.scenarios.iter().filter(|s| only.is_none_or(|o| o == s.name)) {
        let (m, plan, sites) = scenario_plan(module, s, base, prepare, tiempos);
        if let Some(name) = &s.cpu_profile {
            let _ = writeln!(out, "# {}: cpu_profile = {name}", s.name);
        }
        let nt = tiempos.medir("bajar a LLVM", || nontemporal_writes(&m, &plan, &sites));
        let ds = decisions(&m, &plan, s, &nt);
        out.push_str(&s.explain_text(module, &ds));
        if only.is_some() {
            out.push_str("#\n# Plan del escenario\n");
            out.push_str(&plan.to_yaml());
            out.push('\n');
            out.push_str(&plan.explain_text());
        }
        all.push((s, ds));
    }
    if only.is_none() {
        out.push_str(&diff_text(&all));
    }
    out
}

fn scenario_plan(
    module: &Module,
    s: &Scenario,
    base: PlanOptions,
    prepare: &Prepare<'_>,
    tiempos: &Tiempos,
) -> (Module, ModulePlan, HashMap<String, Vec<NonTemporal>>) {
    let (m, mut plan) = prepare(s.apply(module), s.options(base), s.cpu_profile.as_deref());
    // La escritura no temporal de cada función la cuenta el backend al bajarla, en la
    // misma bajada que las versiones por tamaño ([`nontemporal_writes`]).
    let mut nt = HashMap::new();
    plan.explain(&m, |f, p| {
        tiempos.medir("bajar a LLVM", || {
            GenericLlvmEmitter::emit_function(&m, f, p).map(|l| {
                nt.insert(f.name.clone(), l.nontemporal);
                l.size_versions
            })
        })
    });
    (m, plan, nt)
}

/// Escritura no temporal de cada función CPU, tal como la cuenta el backend: una
/// entrada por parámetro slice que escribe algún bucle con versión no temporal. `nt` es
/// el de [`scenario_plan`]; las funciones que no están (las que `explain` no baja) se
/// bajan aquí.
fn nontemporal_writes(
    m: &Module,
    plan: &ModulePlan,
    nt: &HashMap<String, Vec<NonTemporal>>,
) -> HashMap<String, Vec<NonTemporal>> {
    let mut out = HashMap::new();
    for (f, p) in m.functions.iter().zip(&plan.functions) {
        if p.target != osir_plan::TargetDevice::Cpu {
            continue;
        }
        let lowered;
        let sites = match nt.get(&f.name) {
            Some(sites) => sites,
            None => {
                let Ok(l) = GenericLlvmEmitter::emit_function(m, f, p) else { continue };
                lowered = l.nontemporal;
                &lowered
            }
        };
        let writes = by_slice(f, sites);
        if !writes.is_empty() {
            out.insert(f.name.clone(), writes);
        }
    }
    out
}

/// Una entrada por parámetro slice: el mismo bucle sale en cada versión (por tamaño,
/// con y sin hilos) y, si no todas dicen lo mismo, el umbral o la versión única quedan
/// sin saber (`None`).
fn by_slice(f: &FnDecl, sites: &[NonTemporal]) -> Vec<NonTemporal> {
    let mut out: Vec<NonTemporal> = Vec::new();
    for s in sites {
        if !f.params.iter().any(|(p, ty)| *p == s.out && matches!(ty, osir_core::TypeExpr::Slice { .. })) {
            continue;
        }
        match out.iter_mut().find(|o| o.out == s.out) {
            Some(o) => {
                if o.min_elems != s.min_elems {
                    o.min_elems = None;
                }
                if o.only != s.only {
                    o.only = None;
                }
            }
            None => out.push(s.clone()),
        }
    }
    out
}

// --- Paso 3: código de un escenario, con su huella ---------------------------------

/// Prefijo de la huella que lleva el binario de un escenario. La versión es la del
/// formato de la huella, no la del esquema.
const MARK: &str = "osir_scenario:1;";

/// Huella de un escenario (PLAN.md, escenarios, regla 3): el binario lleva el módulo,
/// el escenario y la huella del JSON, y `osirc plan --binary` los lee. Solo depende del
/// código y del JSON, así que el mismo código y el mismo JSON dan el mismo binario.
pub struct Mark {
    /// Símbolo exportado: `osir_scenario_<módulo>`, para leerlo también desde C.
    pub symbol: String,
    pub text: String,
}

impl Mark {
    pub fn new(module: &Module, s: &Scenario, config: &Config) -> Self {
        let id: String = module.name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        Self {
            symbol: format!("osir_scenario_{id}"),
            text: format!("{MARK}module={};scenario={};config={:016x}", module.name, s.name, config.fingerprint),
        }
    }

    /// La constante en LLVM IR, para añadirla al módulo.
    pub fn llvm(&self) -> String {
        let mut bytes = String::new();
        for b in self.text.bytes() {
            if b.is_ascii_graphic() && b != b'"' && b != b'\\' || b == b' ' {
                bytes.push(b as char);
            } else {
                bytes.push_str(&format!("\\{b:02X}"));
            }
        }
        format!(
            "\n; Escenario con que se generó este código (osirc --config --scenario).\n@{} = constant [{} x i8] c\"{bytes}\\00\", align 1\n",
            self.symbol,
            self.text.len() + 1
        )
    }

    /// La declaración para la cabecera C, antes del cierre de `extern "C"`.
    pub fn c_header(&self, header: &str) -> String {
        let decl = format!(
            "/* Escenario con que se compiló la biblioteca: \"{}\". */\nextern const char {}[];\n\n",
            self.text, self.symbol
        );
        match header.rfind("#ifdef __cplusplus\n}") {
            Some(i) => format!("{}{decl}{}", &header[..i], &header[i..]),
            None => format!("{header}{decl}"),
        }
    }
}

/// La huella de un binario, si la lleva: (módulo, escenario, huella del JSON).
pub fn read_mark(bytes: &[u8]) -> Option<(String, String, u64)> {
    let start = bytes.windows(MARK.len()).position(|w| w == MARK.as_bytes())? + MARK.len();
    let end = start + bytes[start..].iter().position(|&b| b == 0)?;
    let text = std::str::from_utf8(&bytes[start..end]).ok()?;
    let mut fields = text.split(';').map(|f| f.split_once('='));
    let (Some(("module", m)), Some(("scenario", s)), Some(("config", c))) = (fields.next()?, fields.next()?, fields.next()?)
    else {
        return None;
    };
    Some((m.to_string(), s.to_string(), u64::from_str_radix(c, 16).ok()?))
}

/// Nota de `osirc plan --binary`: qué escenario lleva el binario y si el JSON es el
/// mismo con que se compiló. Devuelve el escenario.
pub fn binary_scenario(path: &str, module: &Module, config: &Config, config_path: &str) -> Result<(String, String), String> {
    let bytes = fs::read(path).map_err(|e| format!("error reading {path}: {e}"))?;
    let Some((m, s, fingerprint)) = read_mark(&bytes) else {
        return Err(format!("{path} no lleva huella de escenario: se compiló sin --config"));
    };
    if m != module.name {
        return Err(format!("{path} es del módulo «{m}» y el programa es «{}»", module.name));
    }
    if config.scenario(&s).is_none() {
        return Err(format!("{path} es del escenario «{s}», que no está en {config_path}"));
    }
    let same = if fingerprint == config.fingerprint {
        format!("la misma que la de {config_path}")
    } else {
        format!(
            "distinta de la de {config_path} ({:016x}): el fichero cambió después de compilar y este plan es el de ahora",
            config.fingerprint
        )
    };
    let note = format!("# Binario {path}: escenario «{s}», huella {fingerprint:016x}, {same}\n");
    Ok((s, note))
}
