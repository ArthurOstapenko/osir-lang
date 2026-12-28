//! `osirc optimize`: decide para el programa entero con su carga real (spec/optimize.md).
//!
//! 1. **Observa** el programa con esa carga: dónde se va el tiempo, con qué tamaños, cuánto
//!    reserva y reparte, quién llama a quién y qué entradas se repiten.
//! 2. **Busca** una decisión cada vez, empezando por lo que más puede mover. Lo que no puede
//!    mover el total no se prueba.
//! 3. **Valida** lo elegido en el programa completo, con muestras nuevas y dos copias de la
//!    referencia: la mejora tiene que superar lo que cambia una versión comparada consigo misma.
//!
//! Cada candidata es el programa compilado con su perfil, igual que lo compilará después el
//! usuario. Si nada gana, el perfil no decide nada.

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod carga;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod medir;
pub mod observar;
pub mod perfil;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objetivo {
    Latencia,
    Cola,
    Rendimiento,
    /// La latencia y el rendimiento por igual, para un servidor.
    Servicio,
    Memoria,
}

impl Objetivo {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "latency" => Self::Latencia,
            "p95" => Self::Cola,
            "throughput" => Self::Rendimiento,
            "serving" => Self::Servicio,
            "memory" => Self::Memoria,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Latencia => "latency",
            Self::Cola => "p95",
            Self::Rendimiento => "throughput",
            Self::Servicio => "serving",
            Self::Memoria => "memory",
        }
    }
}

/// Los ejes en los que se puede buscar, con el nombre que llevan en `--only`.
pub const AXES: [&str; 9] = ["options", "threads", "target", "constants", "graphs", "variants", "kernels", "fusion", "cache"];

/// `options,threads`: en qué se busca. Lo demás se queda como está.
pub fn only(s: &str) -> Option<Vec<&str>> {
    let v: Vec<&str> = s.split(',').collect();
    v.iter().enumerate().all(|(i, a)| AXES.contains(a) && !v[..i].contains(a)).then_some(v)
}

/// `90s`, `30m`, `2h`.
pub fn duration(s: &str) -> Option<std::time::Duration> {
    let (n, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit())?);
    let scale = match unit { "s" => 1, "m" => 60, "h" => 3600, _ => return None };
    let n: u64 = n.parse().ok()?;
    (1..=7 * 86400).contains(&n.checked_mul(scale)?).then(|| std::time::Duration::from_secs(n * scale))
}

/// `512MB`, `22GB`, `22GiB`: con «i», de 1024 en 1024.
pub fn bytes(s: &str) -> Option<u64> {
    let (n, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit())?);
    let scale: u64 = match unit {
        "KB" => 1000, "MB" => 1_000_000, "GB" => 1_000_000_000,
        "KiB" => 1 << 10, "MiB" => 1 << 20, "GiB" => 1 << 30,
        _ => return None,
    };
    n.parse::<u64>().ok()?.checked_mul(scale).filter(|v| *v > 0)
}

/// Pone en el plan lo que decide un perfil: ramas, hilos y núcleos por función.
pub fn apply(d: &perfil::Decisiones, src: &str, m: &osir_core::Module, plan: &mut osir_plan::ModulePlan) -> Result<(), String> {
    for (f, k) in &d.variants {
        crate::apply_variant_force(m, plan, &format!("{f}:{k}"))?;
    }
    for p in &mut plan.functions {
        if let Some(&t) = d.function_threads.get(&p.fn_name) && t < p.cpu_threads {
            p.cpu_threads = t;
            p.auto_scan &= t > 1;
            p.cpu_variants.retain(|v| v.schedule.threads <= t);
        }
    }
    for (f, text) in &d.kernels {
        crate::tune_cpu::apply_any(text, src, m, plan).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use buscar::optimize;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod buscar;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_carry_their_unit() {
        assert_eq!(duration("90s"), duration("90s"));
        assert_eq!(duration("30m").unwrap().as_secs(), 1800);
        assert_eq!(bytes("22GB"), Some(22_000_000_000));
        assert_eq!(bytes("1GiB"), Some(1 << 30));
        assert_eq!(only("options,threads"), Some(vec!["options", "threads"]));
        for bad in ["", "options,", "hilos", "threads,threads"] {
            assert!(only(bad).is_none(), "{bad}");
        }
        for bad in ["", "30", "m", "0s", "1.5h", "3d", "-1s"] {
            assert!(duration(bad).is_none(), "{bad}");
        }
        for bad in ["", "22", "GB", "0GB", "22gb", "99999999999999999999GB"] {
            assert!(bytes(bad).is_none(), "{bad}");
        }
    }
}
