//! Análisis avanzados para `osirc observe` / `look` / `mcp`:
//! - diff línea a línea y función a función entre dos sesiones;
//! - coste medio por pasada cruzando muestras de CPU y `--count`;
//! - observación de GPU y reservas mediante `--observe`;
//! - desglose estático de instrucciones (LLVM, Metal, CUDA/PTX) y ablación de kernels;
//! - diff de código generado entre dos compiladores `osirc`;
//! - verificación numérica diferencial (`--baseline` / intérprete frente a optimizado/GPU);
//! - contadores hardware PMU y observación de PID vivo en Linux.
use super::json::{J, obj};
use super::sesion::Orden;
use super::vista::{Vista, bytes, corto, n, pct};
use crate::optimizar::observar::{DOWN, Observacion, UP};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::io::{Error, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Ejecuta `osirc` (el binario actual o uno indicado) con `args` y devuelve `(stdout, stderr, codigo)`.
pub fn ejecuta_osirc(bin: Option<&str>, args: &[String], carpeta: Option<&Path>) -> Result<(String, String, i32)> {
    let exe = match bin {
        Some(b) => std::path::PathBuf::from(b),
        None => std::env::current_exe()?,
    };
    let mut c = Command::new(&exe);
    c.args(args).stdin(Stdio::null());
    if let Some(d) = carpeta {
        c.current_dir(d);
    }
    let o = c.output().map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", exe.display())))?;
    let codigo = o.status.code().unwrap_or(1);
    Ok((String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned(), codigo))
}

/// Diferencia entre dos sesiones: `a` es la referencia y `b`, la nueva.
pub fn diff_sesiones(id_a: &str, a: &Vista, id_b: &str, b: &Vista, max: usize) -> (String, J) {
    let max = if max == 0 { 15 } else { max };
    let mut s = String::new();
    let (ta, tb) = (a.total as f64 / 1e6, b.total as f64 / 1e6);
    let (ca, cb) = (a.cpu as f64 / 1e6, b.cpu as f64 / 1e6);
    let delta_pct = |x: f64, y: f64| if x > 0.0 { 100.0 * (y - x) / x } else { 0.0 };
    let _ = writeln!(s, "COMPARACIÓN DE SESIONES: {id_a} → {id_b}");
    let _ = writeln!(s, "  Tiempo total: {} ms → {} ms ({:+.1} %)", n(ta, 1), n(tb, 1), delta_pct(ta, tb));
    let _ = writeln!(s, "  CPU acumulada: {} ms → {} ms ({:+.1} %)", n(ca, 1), n(cb, 1), delta_pct(ca, cb));

    // Por función.
    let fa: BTreeMap<&str, u64> = a.funciones.iter().map(|(f, ns)| (f.as_str(), *ns)).collect();
    let fb: BTreeMap<&str, u64> = b.funciones.iter().map(|(f, ns)| (f.as_str(), *ns)).collect();
    let nombres: BTreeSet<&str> = fa.keys().chain(fb.keys()).copied().collect();
    let mut funcs: Vec<(String, f64, f64, f64, f64, f64)> = nombres
        .into_iter()
        .map(|f| {
            let na = *fa.get(f).unwrap_or(&0);
            let nb = *fb.get(f).unwrap_or(&0);
            let pa = pct(na, a.cpu);
            let pb = pct(nb, b.cpu);
            (f.to_string(), na as f64 / 1e6, nb as f64 / 1e6, (nb as f64 - na as f64) / 1e6, pa, pb)
        })
        .collect();
    funcs.sort_by(|x, y| y.3.abs().total_cmp(&x.3.abs()).then_with(|| x.0.cmp(&y.0)));
    funcs.truncate(max);
    if !funcs.is_empty() {
        let _ = writeln!(s, "\nPOR FUNCIÓN (ms de CPU y % del total)");
        for (f, ma, mb, d, pa, pb) in &funcs {
            let _ = writeln!(s, "  {f:<28} {:>8} ms ({:>4}%) → {:>8} ms ({:>4}%)  [{:+.1} ms]", n(*ma, 1), n(*pa, 1), n(*mb, 1), n(*pb, 1), d);
        }
    }

    // Línea a línea.
    type Clave = (String, String, u32);
    let clave = |g: &super::vista::Gasto| -> Clave {
        let (fi, li) = g.marco.sitio.as_ref().map_or((String::new(), 0), |st| (corto(&st.fichero).to_string(), st.linea));
        (g.marco.funcion.clone(), fi, li)
    };
    let la: BTreeMap<Clave, (u64, Option<String>)> = a.lineas.iter().map(|g| (clave(g), (g.ns, g.marco.texto.clone()))).collect();
    let lb: BTreeMap<Clave, (u64, Option<String>)> = b.lineas.iter().map(|g| (clave(g), (g.ns, g.marco.texto.clone()))).collect();
    let claves: BTreeSet<Clave> = la.keys().chain(lb.keys()).cloned().collect();
    let mut lineas: Vec<_> = claves
        .into_iter()
        .map(|k| {
            let (na, ta_txt) = la.get(&k).cloned().unwrap_or((0, None));
            let (nb, tb_txt) = lb.get(&k).cloned().unwrap_or((0, None));
            (k, na as f64 / 1e6, nb as f64 / 1e6, (nb as f64 - na as f64) / 1e6, pct(na, a.cpu), pct(nb, b.cpu), tb_txt.or(ta_txt))
        })
        .collect();
    lineas.sort_by(|x, y| y.3.abs().total_cmp(&x.3.abs()));
    lineas.truncate(max);
    if !lineas.is_empty() {
        let _ = writeln!(s, "\nPOR LÍNEA (mayores cambios en CPU)");
        for ((f, fi, li), _, _, d, pa, pb, txt) in &lineas {
            let donde = if fi.is_empty() { String::new() } else { format!("{fi}:{li}") };
            let _ = writeln!(s, "  {:>+8} ms  {:<22} {:<20} ({}% → {}%)", n(*d, 1), donde, f, n(*pa, 1), n(*pb, 1));
            if let Some(t) = txt {
                let _ = writeln!(s, "               | {}", super::vista::recorta(t));
            }
        }
    }

    let j = obj! {
        "referencia": id_a, "nueva": id_b,
        "tiempo_ms": obj! {"antes": ta, "despues": tb, "cambio_porcentaje": delta_pct(ta, tb)},
        "cpu_ms": obj! {"antes": ca, "despues": cb, "cambio_porcentaje": delta_pct(ca, cb)},
        "funciones": J::Lista(funcs.into_iter().map(|(f, ma, mb, d, pa, pb)| obj! {
            "funcion": f, "antes_ms": ma, "despues_ms": mb, "delta_ms": d, "antes_porcentaje": pa, "despues_porcentaje": pb, "delta_porcentaje": pb - pa
        }).collect()),
        "lineas": J::Lista(lineas.into_iter().map(|((f, fi, li), ma, mb, d, pa, pb, txt)| obj! {
            "funcion": f, "fichero": (!fi.is_empty()).then_some(fi), "linea": (li > 0).then_some(li),
            "antes_ms": ma, "despues_ms": mb, "delta_ms": d, "antes_porcentaje": pa, "despues_porcentaje": pb, "texto": txt
        }).collect()),
    };
    (s, j)
}

/// Cruza las muestras de tiempo de `v` con las pasadas exactas de `vc` para estimar ns y ciclos por pasada. Las dos sesiones pueden haber
/// ejecutado el programa otras veces, pero tiene que ser el mismo trabajo.
pub fn coste_por_pasada((o, v): (&Orden, &Vista), (oc, vc): (&Orden, &Vista)) -> Result<(String, J)> {
    let c = vc.cuentas.as_ref().ok_or_else(|| Error::other("la sesión de las cuentas no tiene cuentas (--count)"))?;
    if (&o.args, &o.entrada, &o.fuente, &o.entorno) != (&oc.args, &oc.entrada, &oc.fuente, &oc.entorno) {
        let que = |o: &Orden| format!("{} {}{}", o.fuente.as_ref().unwrap_or(&o.programa).display(), o.args.join(" "), o.entrada.as_ref().map_or(String::new(), |e| format!(" < {}", e.display())));
        return Err(Error::other(format!("las dos sesiones no hacen el mismo trabajo, así que el coste por pasada saldría falso: una es «{}» y la de las cuentas «{}»", que(o), que(oc))));
    }
    let (ejec, ejec_c) = (v.ejecuciones.max(1) as f64, vc.ejecuciones.max(1) as f64);
    let pasadas = c.pasadas_por_linea();
    let ghz = v.contadores.as_ref().and_then(|ct| ct.ghz(0));
    let mut filas = vec![];
    for g in &v.lineas {
        let Some(sitio) = &g.marco.sitio else { continue };
        let Some(&n_pasadas) = pasadas.get(&(g.marco.funcion.clone(), sitio.linea as usize)) else { continue };
        if n_pasadas == 0 {
            continue;
        }
        let ns_pasada = (g.ns as f64 / ejec) / (n_pasadas as f64 / ejec_c);
        let ciclos = ghz.map(|f| ns_pasada * f);
        filas.push((g.marco.funcion.clone(), corto(&sitio.fichero).to_string(), sitio.linea, g.ns, n_pasadas, ns_pasada, ciclos, g.marco.texto.clone()));
    }
    filas.sort_by_key(|f| std::cmp::Reverse(f.3));
    let mut s = String::from("\nCOSTE MEDIO POR PASADA (muestras CPU / cuentas)\n");
    if filas.is_empty() {
        s.push_str("  No coinciden líneas entre las muestras de CPU y las cuentas de la sesión indicada.\n");
    }
    for (f, fi, li, ns, veces, nsp, cyc, txt) in &filas {
        let cstr = cyc.map_or(String::new(), |c| format!(" (~{} ciclos)", n(c, 1)));
        let _ = writeln!(s, "  {:>7} ns/pasada{cstr}  {fi}:{li} {f}  ({} pasadas, {} ms CPU)", n(*nsp, 2), veces, n(*ns as f64 / 1e6, 2));
        if let Some(t) = txt {
            let _ = writeln!(s, "      | {}", super::vista::recorta(t));
        }
    }
    let j = J::Lista(filas.into_iter().map(|(f, fi, li, ns, veces, nsp, cyc, txt)| obj! {
        "funcion": f, "fichero": fi, "linea": li, "cpu_ms": ns as f64 / 1e6, "pasadas": veces,
        "ns_por_pasada": nsp, "ciclos_por_pasada": cyc, "texto": txt
    }).collect());
    Ok((s, j))
}

/// Compila un `.osir` con `--observe` (y opcionalmente `--target=auto`), lo ejecuta y resume GPU, reservas y repeticiones.
#[allow(clippy::too_many_arguments)]
pub fn observar_gpu(
    fuente: &Path,
    args: &[String],
    opciones: &[String],
    carpeta: &Path,
    entrada: Option<&Path>,
    entorno: &[(String, String)],
    repetir: bool,
    auto_gpu: bool,
) -> Result<(String, J)> {
    let tmp = tempfile::tempdir()?;
    let exe = tmp.path().join("prog_obs");
    let mut build_args = vec!["build-exe".to_string(), "--observe".into(), "--advice=off".into()];
    if auto_gpu && !opciones.iter().any(|o| o.starts_with("--target")) {
        build_args.push("--target=auto".into());
    }
    build_args.extend(opciones.iter().filter(|o| !o.starts_with("--lines") && !o.starts_with("--count")).cloned());
    build_args.push(fuente.display().to_string());
    build_args.push("-o".into());
    build_args.push(exe.display().to_string());
    let (_, err, cod) = ejecuta_osirc(None, &build_args, Some(carpeta))?;
    if cod != 0 {
        return Err(Error::other(format!("build-exe --observe falló:\n{}", err.trim())));
    }
    let obs_base = tmp.path().join("obs");
    let mut cmd = Command::new(&exe);
    cmd.args(args)
        .current_dir(carpeta)
        .envs(entorno.iter().map(|(k, v)| (k, v)))
        .env("OSIR_OBSERVE", &obs_base)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if repetir {
        cmd.env("OSIR_OBSERVE_REPEAT", "1");
    }
    if let Some(inp) = entrada {
        cmd.stdin(Stdio::from(fs::File::open(inp)?));
    } else {
        cmd.stdin(Stdio::null());
    }
    let out = cmd.output()?;
    let mut obs = Observacion::default();
    let ficheros = obs.collect(&obs_base, 1)?;
    if ficheros == 0 {
        return Err(Error::other(format!(
            "el programa terminó con código {} sin escribir datos de --observe.\nstderr: {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    Ok(formatea_observacion(&obs, out.status.code().unwrap_or(0), &out.stdout, &out.stderr))
}

fn formatea_observacion(obs: &Observacion, codigo: i32, stdout: &[u8], stderr: &[u8]) -> (String, J) {
    let mut s = String::new();
    let _ = writeln!(s, "OBSERVACIÓN DE FUNCIONES, RESERVAS Y GPU (compilado con --observe; el tiempo incluye avisos)");
    let _ = writeln!(s, "  Código de salida: {codigo}; ocupado: {} ms", n(obs.busy_ns as f64 / 1e6, 2));
    let gpu_tot = obs.gpu_total();
    let gpu_ms = gpu_tot.of("calcula").ns as f64 / 1e6;
    let esp_ms = gpu_tot.of("espera").ns as f64 / 1e6;
    let mut gpu_funcs = vec![];
    if !obs.gpu.is_empty() {
        let _ = writeln!(
            s,
            "\nGPU: calcula {} ms en {} núcleos, espera {} ms; sube {} ({} copias) y baja {} ({} copias)",
            n(gpu_ms, 2), gpu_tot.of("calcula").times, n(esp_ms, 2),
            bytes(gpu_tot.up().bytes as f64), gpu_tot.up().times,
            bytes(gpu_tot.down().bytes as f64), gpu_tot.down().times
        );
        for (fname, g) in &obs.gpu {
            let calc = g.of("calcula");
            let esp = g.of("espera");
            let comp = g.of("compila");
            let up = g.up();
            let dn = g.down();
            let mut motivos = vec![];
            for (k, desc) in UP.iter().chain(&DOWN) {
                let c = g.of(k);
                if c.times > 0 {
                    motivos.push(format!("{k}: {} en {} ({} ms; {desc})", bytes(c.bytes as f64), c.times, n(c.ns as f64 / 1e6, 2)));
                }
            }
            let _ = writeln!(
                s,
                "  {fname}: calcula {} ms ({} núcleos), espera {} ms, compila {} ms; sube {}, baja {}",
                n(calc.ns as f64 / 1e6, 2), calc.times, n(esp.ns as f64 / 1e6, 2), n(comp.ns as f64 / 1e6, 2),
                bytes(up.bytes as f64), bytes(dn.bytes as f64)
            );
            for m in &motivos {
                let _ = writeln!(s, "    - {m}");
            }
            gpu_funcs.push(obj! {
                "funcion": fname.clone(),
                "calcula_ms": calc.ns as f64 / 1e6, "nucleos": calc.times,
                "espera_ms": esp.ns as f64 / 1e6, "compila_ms": comp.ns as f64 / 1e6,
                "sube_bytes": up.bytes, "sube_copias": up.times, "sube_ms": up.ns as f64 / 1e6,
                "baja_bytes": dn.bytes, "baja_copias": dn.times, "baja_ms": dn.ns as f64 / 1e6,
                "sube_suelto_bytes": g.of("sube_suelto").bytes, "baja_cpu_bytes": g.of("baja_cpu").bytes,
            });
        }
    } else {
        s.push_str("\nGPU: no se lanzaron kernels en GPU en esta ejecución.\n");
    }

    let _ = writeln!(s, "\nFUNCIONES, RESERVAS Y REPETICIONES");
    let mut funcs_json = vec![];
    for (fname, f) in obs.hottest() {
        let rep_txt = if f.looked > 0 {
            format!("; repite {}/{} ({} ms)", f.repeated, f.looked, n(f.repeated_ns as f64 / 1e6, 2))
        } else {
            String::new()
        };
        let _ = writeln!(
            s,
            "  {fname:<28} {} llamadas, propio {} ms, total {} ms, reservas {} ({}), hilos {}{rep_txt}",
            f.calls, n(f.own_ns as f64 / 1e6, 2), n(f.total_ns as f64 / 1e6, 2),
            f.allocs, bytes(f.bytes as f64), f.launches
        );
        let shapes: Vec<J> = f.shapes.iter().take(8).map(|(sh, (k, ns))| obj! {
            "forma": sh.iter().map(|x| J::Num(*x as f64)).collect::<Vec<_>>(), "llamadas": *k, "ms": *ns as f64 / 1e6
        }).collect();
        funcs_json.push(obj! {
            "funcion": fname, "llamadas": f.calls, "propio_ms": f.own_ns as f64 / 1e6, "total_ms": f.total_ns as f64 / 1e6,
            "reservas": f.allocs, "bytes_reservados": f.bytes, "repartos_hilos": f.launches,
            "entradas_miradas": f.looked, "entradas_repetidas": f.repeated, "repetidas_ms": f.repeated_ns as f64 / 1e6,
            "formas": J::Lista(shapes),
        });
    }
    let j = obj! {
        "codigo": codigo,
        "ocupado_ms": obs.busy_ns as f64 / 1e6,
        "gpu": obj! {
            "calcula_ms": gpu_ms, "nucleos": gpu_tot.of("calcula").times, "espera_ms": esp_ms,
            "sube_bytes": gpu_tot.up().bytes, "baja_bytes": gpu_tot.down().bytes,
            "por_funcion": J::Lista(gpu_funcs),
        },
        "funciones": J::Lista(funcs_json),
        "salida": String::from_utf8_lossy(&stdout[..stdout.len().min(2000)]).into_owned(),
        "errores": String::from_utf8_lossy(&stderr[..stderr.len().min(2000)]).into_owned(),
    };
    (s, j)
}

/// Extrae una función de LLVM IR o de Metal/CUDA/PTX si se pidió `funcion`.
pub fn filtra_codigo(tipo: &str, codigo: &str, funcion: Option<&str>) -> Result<String> {
    let Some(f) = funcion else { return Ok(codigo.to_string()) };
    let mut out = String::new();
    let mut dentro = false;
    let mut hondo: i32 = 0;
    for linea in codigo.lines() {
        let t = linea.trim();
        if !dentro {
            let empieza = match tipo {
                "llvm" => t.starts_with("define ") && (t.contains(&format!("@{f}(")) || t.contains(&format!("@\"{f}\"")) || t.contains(&format!("@{f}."))),
                "ptx" => t.contains(".entry ") && t.contains(f),
                _ => (t.starts_with("kernel ") || t.starts_with("__global__") || t.starts_with("extern \"C\" __global__") || t.contains(&format!(" {f}(")) || t.contains(&format!(" {f}_"))) && t.contains(f),
            };
            if empieza {
                dentro = true;
                hondo = 0;
            }
        }
        if dentro {
            out.push_str(linea);
            out.push('\n');
            hondo += t.matches('{').count() as i32 - t.matches('}').count() as i32;
            if hondo <= 0 && t.contains('}') {
                dentro = false;
            }
        }
    }
    if out.is_empty() {
        let hay: Vec<String> = trozos(codigo).into_iter().map(|t| t.0.to_string()).collect();
        return Err(Error::other(format!("«{f}» no está en el código generado; hay {}", if hay.is_empty() { "ninguna función".into() } else { hay.join(", ") })));
    }
    Ok(out)
}

/// Las funciones y los núcleos de un código generado, con su nombre.
fn trozos(codigo: &str) -> Vec<(&str, &str)> {
    let mut v = vec![];
    let (mut a, mut abierto) = (0, None);
    for l in codigo.split_inclusive('\n') {
        let cabeza = || {
            let r = if l.starts_with("define ") { l.split_once('@')?.1 } else if l.starts_with("kernel ") || l.contains("__global__ void ") { l.split_once("void ")?.1 } else { l.split_once(".entry ")?.1 };
            Some(r.split(['(', ' ', '\n']).next()?.trim_matches('"'))
        };
        if abierto.is_none() {
            abierto = cabeza().map(|n| (n, a));
        }
        a += l.len();
        if l.starts_with('}')
            && let Some((n, de)) = abierto.take()
        {
            v.push((n, &codigo[de..a]));
        }
    }
    v
}

/// Qué funciones o núcleos son distintos, y la primera línea en que lo son.
fn que_cambia(a: &str, b: &str) -> Vec<String> {
    let (va, vb): (BTreeMap<_, _>, BTreeMap<_, _>) = (trozos(a).into_iter().collect(), trozos(b).into_iter().collect());
    let mut v = vec![];
    for (n, ta) in &va {
        match vb.get(n) {
            None => v.push(format!("{n}: ya no está")),
            Some(tb) if ta != tb => {
                let (la, lb): (Vec<&str>, Vec<&str>) = (ta.lines().collect(), tb.lines().collect());
                let i = (0..la.len().max(lb.len())).find(|&i| la.get(i) != lb.get(i)).unwrap_or(0);
                let l = |v: &[&str]| v.get(i).map_or("(nada)", |l| l.trim()).to_string();
                v.push(format!("{n}: {} → {} líneas; la primera distinta es la {}: «{}» → «{}»", la.len(), lb.len(), i + 1, l(&la), l(&lb)));
            }
            _ => {}
        }
    }
    v.extend(vb.keys().filter(|n| !va.contains_key(*n)).map(|n| format!("{n}: es nueva")));
    v
}

/// Desglose estático por clase de instrucción en LLVM IR, Metal MSL, CUDA C o PTX.
pub fn desglose_codigo(tipo: &str, codigo: &str, funcion: Option<&str>) -> (String, J) {
    let tramo = filtra_codigo(tipo, codigo, funcion).unwrap_or_default();
    let (mut lineas_cod, mut fma, mut mul, mut add_sub, mut div64, mut div_otro) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut cargas, mut escrituras, mut ramas, mut trampas, mut heap, mut barreras, mut locales) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut funciones_vistas = vec![];
    for l in tramo.lines() {
        let t = l.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with("//") {
            continue;
        }
        if tipo == "llvm" && t.starts_with("define ") {
            if let Some(nm) = t.find('@').map(|a| &t[a + 1..]).and_then(|r| r.split('(').next()) {
                funciones_vistas.push(nm.trim_matches('"').to_string());
            }
            continue;
        }
        if (tipo == "metal" || tipo == "cuda") && (t.starts_with("kernel ") || t.contains("__global__")) {
            funciones_vistas.push(t.split('(').next().unwrap_or(t).trim().to_string());
        }
        lineas_cod += 1;
        match tipo {
            "llvm" => {
                if t.contains("llvm.fma.") || t.contains("llvm.fmuladd.") { fma += 1; }
                if t.contains(" = fmul ") || t.contains(" = mul ") { mul += 1; }
                if t.contains(" = fadd ") || t.contains(" = fsub ") || t.contains(" = add ") || t.contains(" = sub ") { add_sub += 1; }
                if t.contains("udiv i64") || t.contains("sdiv i64") || t.contains("urem i64") || t.contains("srem i64") { div64 += 1; }
                else if t.contains("fdiv ") || t.contains("udiv ") || t.contains("sdiv ") || t.contains("urem ") || t.contains("srem ") { div_otro += 1; }
                if t.contains(" = load ") { cargas += 1; }
                if t.starts_with("store ") { escrituras += 1; }
                if t.starts_with("br ") || t.starts_with("switch ") { ramas += 1; }
                if t.contains("llvm.trap") || t.contains("osir_trap") || t == "unreachable" { trampas += 1; }
                if t.contains("@malloc(") || t.contains("@calloc(") || t.contains("@osir_io_alloc(") || t.contains("@osir_rt_scratch_alloc(") { heap += 1; }
                if t.contains(" = alloca ") { locales += 1; }
            }
            "ptx" => {
                if t.starts_with("fma.") || t.starts_with("mad.") || t.starts_with("mma.") { fma += 1; }
                if t.starts_with("mul.") { mul += 1; }
                if t.starts_with("add.") || t.starts_with("sub.") { add_sub += 1; }
                if t.starts_with("div.") && t.contains("64") || t.starts_with("rem.") && t.contains("64") { div64 += 1; }
                else if t.starts_with("div.") || t.starts_with("rem.") { div_otro += 1; }
                if t.starts_with("ld.") { cargas += 1; }
                if t.starts_with("st.") { escrituras += 1; }
                if t.starts_with("bra") || t.starts_with("@") { ramas += 1; }
                if t.starts_with("trap") { trampas += 1; }
                if t.starts_with("bar.") { barreras += 1; }
                if t.starts_with(".reg ") { locales += 1; }
            }
            _ => {
                // Metal MSL / CUDA C
                if t.contains("fma(") || t.contains("fmaf(") || t.contains("__fmaf") || t.contains("simdgroup_multiply_accumulate") || t.contains("mma.sync") { fma += 1; }
                if t.contains(" * ") { mul += 1; }
                if t.contains(" + ") || t.contains(" - ") { add_sub += 1; }
                if (t.contains(" / ") || t.contains(" % ")) && (t.contains("ulong") || t.contains("uint64_t") || t.contains("int64_t") || t.contains("unsigned long")) { div64 += 1; }
                else if t.contains(" / ") || t.contains(" % ") { div_otro += 1; }
                if t.contains('[') && t.contains(']') && !t.starts_with("threadgroup ") && !t.starts_with("__shared__ ") {
                    if t.split('=').next().is_some_and(|lhs| lhs.contains('[')) { escrituras += 1; } else { cargas += 1; }
                }
                if t.starts_with("if ") || t.starts_with("if(") || t.starts_with("for ") || t.starts_with("for(") || t.starts_with("while") { ramas += 1; }
                if t.contains("trap") || t.contains("atomic_store") && t.contains("err") || t.contains("bounds") || (t.starts_with("if") && t.contains("return;")) { trampas += 1; }
                if t.contains("threadgroup_barrier") || t.contains("__syncthreads") { barreras += 1; }
                if t.starts_with("threadgroup ") || t.starts_with("__shared__ ") { locales += 1; }
            }
        }
    }
    let mut pistas = vec![];
    if div64 > 0 && tipo != "llvm" {
        pistas.push(format!("Hay {div64} divisiones/restos de 64 bits: en GPU suelen emularse por software y cuestan decenas de ciclos."));
    }
    if mul >= 4 && add_sub >= 4 && fma == 0 {
        pistas.push(format!("Hay {mul} multiplicaciones y {add_sub} sumas/restas sin ninguna FMA explícita: revisa si se pueden fusionar (cambia redondeo si es ieee754)."));
    }
    if trampas >= 4 {
        pistas.push(format!("Hay {trampas} comprobaciones/trampas: revisa si pueden elevarse fuera del bucle."));
    }
    if heap > 0 {
        pistas.push(format!("Hay {heap} sitios de reserva en heap: revisa reuse(buffers) o fusión en plan."));
    }
    let mut s = format!("DESGLOSE DE CÓDIGO ({tipo}{})\n", funcion.map_or(String::new(), |f| format!(", función {f}")));
    let _ = writeln!(
        s,
        "  Líneas: {lineas_cod}; FMA: {fma}, mul: {mul}, add/sub: {add_sub}, div64: {div64}, otras div: {div_otro}\n  Cargas: {cargas}, escrituras: {escrituras}, ramas: {ramas}, trampas/checks: {trampas}, barreras: {barreras}, locales/shared: {locales}, heap: {heap}"
    );
    for p in &pistas {
        let _ = writeln!(s, "  - {p}");
    }
    let j = obj! {
        "tipo": tipo, "funcion": funcion, "funciones_vistas": funciones_vistas,
        "lineas": lineas_cod, "fma": fma, "mul": mul, "add_sub": add_sub, "div64": div64, "div_otros": div_otro,
        "cargas": cargas, "escrituras": escrituras, "ramas": ramas, "comprobaciones_trampas": trampas,
        "barreras": barreras, "locales_o_shared": locales, "reservas_heap": heap, "pistas": pistas,
    };
    (s, j)
}

/// Compara el código generado por dos compiladores `osirc` sobre uno o más programas `.osir`.
#[allow(clippy::too_many_arguments)]
pub fn diff_compiladores(
    comp_a: &str,
    comp_b: &str,
    programas: &[String],
    tipo: &str,
    funcion: Option<&str>,
    hilos: Option<u32>,
    destino: Option<&str>,
    opciones: &[String],
) -> Result<(String, J)> {
    let mut args_base = match tipo {
        "metal" | "cuda" | "ptx" => vec!["emit-gpu".to_string(), format!("--target={tipo}")],
        _ => vec!["emit-llvm".to_string()],
    };
    if let Some(h) = hilos && tipo == "llvm" {
        args_base.push(format!("--threads={h}"));
    }
    if let Some(d) = destino && tipo == "llvm" {
        args_base.push(format!("--target={d}"));
    }
    if let Some(f) = funcion && tipo != "llvm" {
        args_base.push(format!("--function={f}"));
    }
    args_base.extend(opciones.iter().cloned());

    let mut texto = format!("DIFF DE COMPILADORES ({tipo}): {comp_a} → {comp_b}\n");
    let mut resultados = vec![];
    let mut distintos = 0usize;
    for prog in programas {
        let mut a_args = args_base.clone();
        a_args.push(prog.clone());
        let (out_a, err_a, cod_a) = ejecuta_osirc(Some(comp_a), &a_args, None)?;
        let (out_b, err_b, cod_b) = ejecuta_osirc(Some(comp_b), &a_args, None)?;
        if cod_a != 0 || cod_b != 0 {
            let msg = format!("error al compilar {prog}: A({cod_a})={} | B({cod_b})={}", err_a.trim(), err_b.trim());
            let _ = writeln!(texto, "  {prog}: {msg}");
            resultados.push(obj! {"programa": prog.clone(), "error": msg});
            continue;
        }
        let (fa, fb) = match filtra_codigo(tipo, &out_a, funcion).and_then(|a| Ok((a, filtra_codigo(tipo, &out_b, funcion)?))) {
            Ok(x) => x,
            Err(e) => {
                let _ = writeln!(texto, "  {prog}: {e}");
                resultados.push(obj! {"programa": prog.clone(), "error": e.to_string()});
                continue;
            }
        };
        let cambian = que_cambia(&fa, &fb);
        let igual = fa == fb;
        if !igual {
            distintos += 1;
        }
        let (_, ja) = desglose_codigo(tipo, &fa, None);
        let (_, jb) = desglose_codigo(tipo, &fb, None);
        let d = |k: &str| jb.num(k).unwrap_or(0.0) - ja.num(k).unwrap_or(0.0);
        let (dl, dt, dh, dd64) = (d("lineas") as i64, d("comprobaciones_trampas") as i64, d("reservas_heap") as i64, d("div64") as i64);

        // Además comparamos `osirc plan` (estrategias, hilos, reservas en heap y reparto de dispositivos).
        let mut plan_args = vec!["plan".to_string()];
        if let Some(h) = hilos { plan_args.push(format!("--threads={h}")); }
        if let Some(dest) = destino { plan_args.push(format!("--target={dest}")); }
        for o in opciones {
            if o.starts_with("--recipes=") || o.starts_with("--cpu-profile=") || o.starts_with("--gpu-profile=") || o == "--baseline" || o == "--no-opt" {
                plan_args.push(o.clone());
            }
        }
        plan_args.push(prog.clone());
        let (pa, _, ca) = ejecuta_osirc(Some(comp_a), &plan_args, None)?;
        let (pb, _, cb) = ejecuta_osirc(Some(comp_b), &plan_args, None)?;
        let sin_plan = ca != 0 || cb != 0;
        let (plan_identico, plan_cambios) = if !sin_plan {
            let la: Vec<&str> = pa.lines().collect();
            let lb: Vec<&str> = pb.lines().collect();
            let mut cambios = vec![];
            let sa: BTreeSet<&str> = la.iter().copied().collect();
            let sb: BTreeSet<&str> = lb.iter().copied().collect();
            for l in &la {
                if !sb.contains(l) && !l.trim().is_empty() {
                    cambios.push(format!("- {l}"));
                }
            }
            for l in &lb {
                if !sa.contains(l) && !l.trim().is_empty() {
                    cambios.push(format!("+ {l}"));
                }
            }
            cambios.truncate(40);
            (pa == pb, cambios)
        } else {
            (true, vec![])
        };
        if igual && !plan_identico {
            distintos += 1;
        }
        let plan_txt = if plan_identico { "" } else { "; plan cambia" };
        let estado = if igual && sin_plan {
            format!("código idéntico; el plan no se ha podido comparar: osirc plan da {ca} en A y {cb} en B")
        } else if igual && plan_identico {
            "idéntico (código y plan)".to_string()
        } else if igual {
            format!("código idéntico{plan_txt} ({} líneas de plan)", plan_cambios.len())
        } else {
            format!("cambia (líneas {dl:+}, trampas {dt:+}, heap {dh:+}, div64 {dd64:+}{plan_txt})")
        };
        let _ = writeln!(texto, "  {prog}: {estado}");
        for c in cambian.iter().take(12) {
            let _ = writeln!(texto, "    {c}");
        }
        for c in plan_cambios.iter().take(12) {
            let _ = writeln!(texto, "    plan {c}");
        }
        resultados.push(obj! {
            "programa": prog.clone(), "identico": igual, "plan_identico": (!sin_plan).then_some(plan_identico),
            "plan_cambios": plan_cambios,
            "cambian": cambian,
            "delta_lineas": dl, "delta_trampas": dt, "delta_heap": dh, "delta_div64": dd64,
            "antes": ja, "despues": jb,
        });
    }
    let j = obj! {
        "compilador_a": comp_a, "compilador_b": comp_b, "tipo": tipo,
        "total": programas.len(), "distintos": distintos, "programas": J::Lista(resultados),
    };
    Ok((texto, j))
}

mod captura;

/// Extrae un kernel GPU y analiza el peso de comprobaciones, divisiones 64-bit y accesos a memoria.
/// Si `dinamico` es true, además compila y cronometra variantes reales en la GPU local (Metal en macOS, CUDA en Linux).
#[allow(clippy::too_many_arguments)]
pub fn ablacion_kernel(
    fuente: &Path,
    funcion: &str,
    destino: &str,
    recetas: Option<&str>,
    dinamico: bool,
    tamano: Option<usize>,
    rondas: usize,
    valores: &[(String, f64)],
    argumentos: Option<&str>,
    carpeta: &Path,
) -> Result<(String, J)> {
    let mut args = vec!["emit-gpu".to_string(), format!("--target={destino}"), format!("--function={funcion}")];
    if let Some(r) = recetas {
        args.push(format!("--recipes={r}"));
    }
    args.push(fuente.display().to_string());
    let (codigo, err, cod) = ejecuta_osirc(None, &args, Some(carpeta))?;
    if cod != 0 {
        return Err(Error::other(format!("emit-gpu --function={funcion} falló:\n{}", err.trim())));
    }
    let tipo = if destino == "ptx" || destino == "cuda" { "cuda" } else { "metal" };
    let (resumen, base_j) = desglose_codigo(tipo, &codigo, None);
    let total_ops = base_j.num("lineas").unwrap_or(1.0).max(1.0);
    let sin_trampas_est: String = codigo
        .lines()
        .filter(|l| {
            let t = l.trim();
            !(t.contains("trap") || (t.starts_with("if") && t.contains("return;")))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let (_, j_sin_trampas) = desglose_codigo(tipo, &sin_trampas_est, None);
    let l_trampas = base_j.num("lineas").unwrap_or(0.0) - j_sin_trampas.num("lineas").unwrap_or(0.0);
    let div64 = base_j.num("div64").unwrap_or(0.0);
    let cargas = base_j.num("cargas").unwrap_or(0.0);
    let escrituras = base_j.num("escrituras").unwrap_or(0.0);

    let mut s = resumen;
    let _ = writeln!(s, "\nABLACIÓN ESTÁTICA DE COSTES DEL KERNEL {funcion} ({destino})");
    let _ = writeln!(s, "  Comprobaciones/trampas: {} líneas ({} % del cuerpo)", l_trampas as i64, n(100.0 * l_trampas / total_ops, 1));
    let _ = writeln!(s, "  Divisiones/restos 64-bit: {} operaciones", div64 as i64);
    let _ = writeln!(s, "  Accesos a memoria: {} cargas, {} escrituras ({} % del cuerpo)", cargas as i64, escrituras as i64, n(100.0 * (cargas + escrituras) / total_ops, 1));

    let din_j = if dinamico {
        let captura = argumentos.map(|a| captura::prepara(fuente, carpeta, funcion, recetas, a, &codigo, tipo)).transpose()?;
        let (dt, mut dj) = ablacion_dinamica_gpu(&codigo, tipo, tamano, rondas.clamp(3, 100), valores, captura.as_ref());
        if let Some(c) = captura {
            let _ = writeln!(s, "  Argumentos de una llamada real ({} filas).", c.filas);
            if let J::Obj(v) = &mut dj {
                if matches!(v.iter().find(|x| x.0 == "disponible").map(|x| &x.1), Some(J::Si(true))) {
                    v.push(("repeticiones_iguales".into(), J::Num(3.0)));
                }
                v.push(("captura".into(), obj!{"filas": c.filas, "bytes": c.bytes.iter().sum::<usize>()}));
            }
        }
        s.push('\n');
        s.push_str(&dt);
        dj
    } else {
        J::Nada
    };

    let j = obj! {
        "funcion": funcion, "destino": destino,
        "desglose": base_j,
        "ablacion": obj! {
            "lineas_trampas": l_trampas,
            "porcentaje_trampas": 100.0 * l_trampas / total_ops,
            "div64": div64,
            "cargas": cargas,
            "escrituras": escrituras,
            "porcentaje_memoria": 100.0 * (cargas + escrituras) / total_ops,
        },
        "ablacion_dinamica": din_j,
        "codigo": codigo,
    };
    Ok((s, j))
}

#[derive(Clone, Debug)]
struct KernelArgSpec {
    kind: &'static str, // "slice", "len", "count", "trap", "partial", "scalar"
    elem_bytes: usize,
    elem_kind: &'static str, // "f32", "f16", "f64", "int"
    nombre: String,
}

/// Un núcleo generado: cómo se llama, qué pide y cómo se reparte el trabajo.
struct Nucleo {
    nombre: String,
    /// Los hilos de cada fila, tesela o bloque.
    carriles: usize,
    /// Cuántos elementos calcula cada grupo de esos hilos.
    tesela: usize,
    /// `n` son bloques, y no elementos de la salida.
    bloques: bool,
    reduce: bool,
    args: Vec<KernelArgSpec>,
}

fn parse_gpu_kernel_sig(codigo: &str, tipo: &str) -> Option<Nucleo> {
    let es_cuda = tipo == "cuda";
    let mut kname = None;
    let mut header = String::new();
    let mut in_hdr = false;
    // El comentario de antes dice cómo se llama cada uno en el programa: «3=`a`, 4=len(`a`), 5=`dim`».
    let mut suyos: BTreeMap<usize, String> = BTreeMap::new();
    for l in codigo.lines() {
        let t = l.trim();
        if !in_hdr {
            if let Some(b) = t.strip_prefix("// Buffers: ") {
                suyos = b.split(", ").filter_map(|x| x.split_once('=')).filter_map(|(k, x)| Some((k.parse().ok()?, x.split('`').nth(1)?.trim_start_matches('%').to_string()))).collect();
            }
            let hit = if es_cuda {
                t.contains("__global__ void ")
            } else {
                t.starts_with("kernel void ")
            };
            if hit {
                let after = if es_cuda { t.split("__global__ void ").nth(1)? } else { t.strip_prefix("kernel void ")? };
                let nm = after.split('(').next()?.trim().to_string();
                kname = Some(nm);
                if let Some(p) = t.find('(') {
                    header.push_str(&t[p + 1..]);
                    header.push('\n');
                    if t[p + 1..].contains(") {") { break; }
                    in_hdr = true;
                }
            }
        } else {
            if let Some(p) = t.find(") {") {
                header.push_str(&t[..p]);
                break;
            }
            header.push_str(t);
            header.push('\n');
        }
    }
    let kname = kname?;
    // El reparto va dentro del núcleo. Puede haber otros detrás.
    let abre = if es_cuda { "__global__ void " } else { "kernel void " };
    let suyo = codigo.split(abre).skip(1).find(|t| t.split('(').next().is_some_and(|x| x.trim() == kname))?;
    let marca = |m: &str| suyo.split(m).nth(1).and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok()).unwrap_or(1).max(1);
    let (carriles, tesela) = (marca("// osir-lanes "), marca("// osir-tile "));
    let (bloques, reduce) = (kname.contains("_par_blocks_"), suyo.contains("partial[tgid]"));
    let mut args = vec![];
    for raw in header.lines() {
        let clean = raw.split("//").next().unwrap_or("").trim().trim_end_matches(',');
        if clean.is_empty() { continue; }
        if !es_cuda && !clean.contains("[[buffer(") { continue; }
        let before_attr = clean.split("[[").next().unwrap_or(clean).trim();
        let nombre = before_attr.split_whitespace().last().unwrap_or("").trim_start_matches('*').trim_start_matches('&');
        let (elem_bytes, elem_kind) = if before_attr.contains("double") { (8, "f64") }
            else if before_attr.contains("float") { (4, "f32") }
            else if before_attr.contains("half") { (2, "f16") }
            else if before_attr.contains("ulong") || before_attr.contains("long") { (8, "int") }
            else if before_attr.contains("ushort") || before_attr.contains("short") { (2, "int") }
            else if before_attr.contains("uchar") || before_attr.contains("schar") || before_attr.contains("char") || before_attr.contains("bool") { (1, "int") }
            else { (4, "int") };
        let kind = if nombre == "trap" {
            "trap"
        } else if nombre == "partial" {
            "partial"
        } else if nombre == "n" || nombre == "n_p" {
            "count"
        } else if nombre.ends_with("_len") || nombre.ends_with("_len_p") {
            "len"
        } else if before_attr.contains("constant ") || (es_cuda && nombre.ends_with("_p")) {
            "scalar"
        } else {
            "slice"
        };
        let nombre = suyos.get(&args.len()).cloned().unwrap_or_else(|| nombre.trim_end_matches("_p").trim_end_matches("_len").to_string());
        args.push(KernelArgSpec { kind, elem_bytes, elem_kind, nombre });
    }
    Some(Nucleo { nombre: kname, carriles, tesela, bloques, reduce, args })
}

fn genera_variantes_gpu(codigo: &str, tipo: &str) -> Vec<(&'static str, &'static str, String)> {
    let mut out = vec![("original", "kernel exacto emitido por osirc", codigo.to_string())];
    // 1) sin_trampas: neutraliza comprobaciones de subnormales y escrituras/ramas de trampas
    let mut sin_trampas = String::with_capacity(codigo.len());
    for l in codigo.lines() {
        let t = l.trim();
        if t.contains("osir_subn(float ") && t.contains("return ") {
            sin_trampas.push_str("static inline __attribute__((unused)) uint osir_subn(float x) { (void)x; return 0u; }\n");
        } else if t.contains("osir_subn2(float ") && t.contains("return ") {
            sin_trampas.push_str("static inline __attribute__((unused)) uint osir_subn2(float a, float b) { (void)a; (void)b; return 0u; }\n");
        } else if t.contains("atomic_fetch_or_explicit(trap,") {
            let ind: String = l.chars().take_while(|c| c.is_whitespace()).collect();
            sin_trampas.push_str(&format!("{ind}(void)trap;\n"));
        } else {
            sin_trampas.push_str(l);
            sin_trampas.push('\n');
        }
    }
    if sin_trampas != codigo {
        out.push(("sin_trampas", "neutraliza comprobaciones de subnormales f32 y escrituras/ramas de trampa", sin_trampas));
    }
    // 2) con_fma_fast (Metal) / con_fmad (CUDA)
    if tipo == "metal" {
        let fast = codigo
            .replace("#pragma METAL fp math_mode(safe)", "#pragma METAL fp math_mode(fast)")
            .replace("#pragma METAL fp contract(off)", "#pragma METAL fp contract(on)");
        if fast != codigo {
            out.push(("fma_y_fast_math", "activa fp contract(on) y math_mode(fast) en Metal (relaja IEEE)", fast));
        }
    } else {
        out.push(("con_fmad", "compila en NVRTC con --fmad=true (contrae a*b+c en FMA)", codigo.to_string()));
    }
    // 3) sin_div64 (si usa osir_div64 / osir_rem64)
    if codigo.contains("osir_div64(") || codigo.contains("osir_rem64(") {
        let sin_d64 = codigo
            .replace("T osir_div64(T a, T b) { return a / b; }", "T osir_div64(T a, T b) { return static_cast<T>(static_cast<uint>(a) / max(1u, static_cast<uint>(b))); }")
            .replace("T osir_rem64(T a, T b) { return a % b; }", "T osir_rem64(T a, T b) { return static_cast<T>(static_cast<uint>(a) % max(1u, static_cast<uint>(b))); }");
        if sin_d64 != codigo {
            out.push(("sin_div64", "sustituye división/resto 64-bit por 32-bit en software", sin_d64));
        }
    }
    // 4) sin_opaco (si usa volatile uint osir_zv = 0u;)
    if codigo.contains("volatile uint osir_zv = 0u;") {
        let sin_op = codigo.replace("volatile uint osir_zv = 0u;", "const uint osir_zv = 0u;");
        out.push(("sin_cero_opaco", "quita volatile osir_zv usado para evitar conversiones half no-IEEE", sin_op));
    }
    out
}

#[cfg(target_os = "macos")]
const METAL_ABLATOR_MM: &str = r#"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

struct ArgDesc { std::string kind; size_t bytes; std::string ekind; uint64_t val; };

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void fill_buf(void* ptr, size_t bytes, const std::string& ekind) {
    if (ekind == "f32") {
        float* p = static_cast<float*>(ptr);
        size_t n = bytes / 4;
        for (size_t i = 0; i < n; ++i) p[i] = 1.0f + float(i & 7u) * 0.125f;
    } else if (ekind == "f16") {
        uint16_t* p = static_cast<uint16_t*>(ptr);
        size_t n = bytes / 2;
        for (size_t i = 0; i < n; ++i) p[i] = 0x3c00u; // 1.0h
    } else if (ekind == "f64") {
        double* p = static_cast<double*>(ptr);
        size_t n = bytes / 8;
        for (size_t i = 0; i < n; ++i) p[i] = 1.0;
    } else {
        std::memset(ptr, 1, bytes);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 8) return 2;
        alarm(120); // Un núcleo que se sale de su memoria puede dejar la GPU sin contestar.
        std::string kname = argv[1];
        uint64_t rows = std::strtoull(argv[2], nullptr, 10);
        uint64_t lanes = std::strtoull(argv[3], nullptr, 10);
        int reduce = std::atoi(argv[4]);
        int warmup = std::atoi(argv[5]);
        int rounds = std::atoi(argv[6]);
        std::string spec_path = argv[7];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::printf("{\"sin_gpu\":true,\"motivo\":\"no hay dispositivo Metal\"}\n"); return 0; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        std::string dev_name = dev.name ? dev.name.UTF8String : "Metal";

        std::vector<ArgDesc> args;
        std::ifstream sf(spec_path);
        std::string line;
        while (std::getline(sf, line)) {
            if (line.empty()) continue;
            std::istringstream ls(line);
            ArgDesc d{};
            ls >> d.kind >> d.bytes >> d.ekind >> d.val;
            args.push_back(d);
        }

        uint64_t threads = rows * std::max<uint64_t>(1, lanes);
        uint64_t groups = (threads + 255) / 256;
        std::vector<id<MTLBuffer>> bufs;
        for (const auto& a : args) {
            size_t len = std::max<size_t>(a.bytes, 16);
            if (a.kind == "partial") len = std::max<size_t>(groups * a.bytes, 16);
            id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!b) return 3;
            std::memset(b.contents, 0, len);
            if (a.ekind == "real") {
                std::ifstream f("0000.arg" + std::to_string(bufs.size()), std::ios::binary);
                if (!f.read(static_cast<char*>(b.contents), a.bytes)) return 3;
            } else if (a.kind == "slice") fill_buf(b.contents, a.bytes, a.ekind);
            else if (a.kind == "count") { uint32_t v = (uint32_t)a.val; std::memcpy(b.contents, &v, 4); }
            else if (a.kind == "len") { uint64_t v = a.val; std::memcpy(b.contents, &v, 8); }
            else if (a.kind == "scalar") {
                std::memcpy(b.contents, &a.val, std::min<size_t>(a.bytes, 8));
            }
            bufs.push_back(b);
        }

        // Un par_for capturado solo escribe su salida y trap. El resto son
        // entradas const. Las tres primeras pasadas comprueban determinismo.
        const bool real = !args.empty() && args[0].ekind == "real";
        std::string inicial, primera;
        if (real) inicial.assign(static_cast<char*>(bufs[0].contents), args[0].bytes);
        struct VarPipe {
            std::string name;
            id<MTLComputePipelineState> ps;
            double comp_ms;
            std::string err;
            std::vector<double> us;
            uint32_t trampa;
        };
        std::vector<VarPipe> vpipes;
        for (int vi = 8; vi < argc; ++vi) {
            std::string arg = argv[vi];
            size_t colon = arg.find(':');
            VarPipe vp{arg.substr(0, colon), nil, 0.0, "", {}, 0};
            std::string vpath = arg.substr(colon + 1);
            auto t0 = std::chrono::steady_clock::now();
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:slurp(vpath).c_str()];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (!lib) { vp.err = "compilacion Metal fallida"; vpipes.push_back(vp); continue; }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kname.c_str()]];
            vp.ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            vp.comp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!vp.ps) vp.err = "no se pudo crear pipeline";
            vpipes.push_back(vp);
        }
        // Calentamiento + rondas alternando el orden entre variantes para equilibrar frecuencia GPU.
        for (int r = 0; r < warmup + rounds; ++r) {
            for (size_t vi = 0; vi < vpipes.size(); ++vi) {
                size_t idx = (r & 1) ? (vpipes.size() - 1 - vi) : vi;
                auto& vp = vpipes[idx];
                if (!vp.ps || !vp.err.empty()) continue;
                unsigned long tg = std::min<unsigned long>(256, vp.ps.maxTotalThreadsPerThreadgroup);
                for (size_t i = 0; i < args.size(); ++i) {
                    if (args[i].kind == "trap") std::memset(bufs[i].contents, 0, 4);
                }
                if (real) std::memcpy(bufs[0].contents, inicial.data(), inicial.size());
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:vp.ps];
                for (size_t i = 0; i < bufs.size(); ++i) [enc setBuffer:bufs[i] offset:0 atIndex:i];
                if (reduce || lanes > 1) {
                    uint64_t g = (threads + tg - 1) / tg;
                    [enc dispatchThreadgroups:MTLSizeMake(g, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                } else {
                    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                }
                [enc endEncoding];
                auto w0 = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                double wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - w0).count();
                if (cb.status != MTLCommandBufferStatusCompleted) { vp.err = "fallo al ejecutar en GPU"; continue; }
                for (size_t i = 0; i < args.size(); ++i) {
                    if (args[i].kind == "trap") vp.trampa |= *static_cast<uint32_t*>(bufs[i].contents);
                }
                if (real && idx == 0 && r < warmup) {
                    std::string datos(static_cast<char*>(bufs[0].contents), inicial.size());
                    for (size_t i = 0; i < args.size(); ++i)
                        if (args[i].kind == "trap") datos.append(static_cast<char*>(bufs[i].contents), 4);
                    if (!r) primera = datos;
                    else if (primera != datos) {
                        auto pos = std::mismatch(primera.begin(), primera.end(), datos.begin()).first - primera.begin();
                        std::printf("{\"cambio_byte\":%zu}\n", (size_t)pos);
                        return 0;
                    }
                }
                if (r >= warmup) {
                    double gpu_us = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1e6 : wall_us;
                    vp.us.push_back(gpu_us);
                }
            }
        }
        std::printf("{\"dispositivo\":\"%s\",\"hilos\":%llu,\"rondas\":%d,\"variantes\":[",
                    dev_name.c_str(), (unsigned long long)threads, rounds);
        for (size_t vi = 0; vi < vpipes.size(); ++vi) {
            if (vi > 0) std::printf(",");
            auto& vp = vpipes[vi];
            if (!vp.err.empty() || vp.us.empty()) {
                std::printf("{\"nombre\":\"%s\",\"error\":\"%s\"}", vp.name.c_str(), vp.err.empty() ? "sin muestras" : vp.err.c_str());
                continue;
            }
            std::sort(vp.us.begin(), vp.us.end());
            double med = vp.us[vp.us.size() / 2];
            double p95 = vp.us[(size_t)std::min<size_t>(vp.us.size() - 1, (vp.us.size() * 95) / 100)];
            double mn = vp.us.front();
            std::printf("{\"nombre\":\"%s\",\"compila_ms\":%.2f,\"mediana_us\":%.2f,\"p95_us\":%.2f,\"min_us\":%.2f,\"trampa\":%u,\"simd_ancho\":%lu,\"max_hilos_tg\":%lu}",
                        vp.name.c_str(), vp.comp_ms, med, p95, mn, vp.trampa,
                        (unsigned long)vp.ps.threadExecutionWidth, (unsigned long)vp.ps.maxTotalThreadsPerThreadgroup);
        }
        std::printf("]}\n");
    }
    return 0;
}
"#;

#[cfg(target_os = "linux")]
const CUDA_ABLATOR_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef uint64_t CUdeviceptr;
typedef struct { char kind[16]; size_t bytes; char ekind[8]; uint64_t val; } ArgDesc;

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0;
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 8) return 2;
    alarm(120);
    const char *kname = argv[1];
    uint64_t rows = strtoull(argv[2], NULL, 10);
    uint64_t lanes = strtoull(argv[3], NULL, 10);
    int warmup = atoi(argv[5]);
    int rounds = atoi(argv[6]);
    const char *spec_path = argv[7];

    void *libcu = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!libcu) libcu = dlopen("libcuda.so", RTLD_LAZY);
    void *libnv = dlopen("libnvrtc.so", RTLD_LAZY);
    if (!libnv) libnv = dlopen("libnvrtc.so.12", RTLD_LAZY);
    if (!libnv) libnv = dlopen("libnvrtc.so.11.2", RTLD_LAZY);
    if (!libcu || !libnv) {
        printf("{\"sin_gpu\":true,\"motivo\":\"no se encontró libcuda.so o libnvrtc.so\"}\n");
        return 0;
    }
    int (*cuInit)(unsigned) = dlsym(libcu, "cuInit");
    int (*cuDeviceGet)(int *, int) = dlsym(libcu, "cuDeviceGet");
    int (*cuDeviceGetName)(char *, int, int) = dlsym(libcu, "cuDeviceGetName");
    int (*cuCtxCreate)(void **, unsigned, int) = dlsym(libcu, "cuCtxCreate_v2");
    int (*cuMemAlloc)(CUdeviceptr *, size_t) = dlsym(libcu, "cuMemAlloc_v2");
    int (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t) = dlsym(libcu, "cuMemcpyHtoD_v2");
    int (*cuModuleLoadData)(void **, const void *) = dlsym(libcu, "cuModuleLoadData");
    int (*cuModuleGetFunction)(void **, void *, const char *) = dlsym(libcu, "cuModuleGetFunction");
    int (*cuModuleUnload)(void *) = dlsym(libcu, "cuModuleUnload");
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = dlsym(libcu, "cuLaunchKernel");
    int (*cuEventCreate)(void **, unsigned) = dlsym(libcu, "cuEventCreate");
    int (*cuEventRecord)(void *, void *) = dlsym(libcu, "cuEventRecord");
    int (*cuEventSynchronize)(void *) = dlsym(libcu, "cuEventSynchronize");
    int (*cuEventElapsedTime)(float *, void *, void *) = dlsym(libcu, "cuEventElapsedTime");
    int (*nvrtcCreateProgram)(void **, const char *, const char *, int, const char *const *, const char *const *) = dlsym(libnv, "nvrtcCreateProgram");
    int (*nvrtcCompileProgram)(void *, int, const char *const *) = dlsym(libnv, "nvrtcCompileProgram");
    int (*nvrtcGetPTXSize)(void *, size_t *) = dlsym(libnv, "nvrtcGetPTXSize");
    int (*nvrtcGetPTX)(void *, char *) = dlsym(libnv, "nvrtcGetPTX");
    int (*nvrtcDestroyProgram)(void **) = dlsym(libnv, "nvrtcDestroyProgram");
    if (!cuInit || !cuDeviceGet || !cuCtxCreate || !cuMemAlloc || !cuLaunchKernel || !nvrtcCreateProgram) {
        printf("{\"sin_gpu\":true,\"motivo\":\"símbolos CUDA/NVRTC incompletos\"}\n");
        return 0;
    }
    int dev = 0; void *ctx = NULL; char dname[128] = "CUDA";
    if (cuInit(0) || cuDeviceGet(&dev, 0) || cuCtxCreate(&ctx, 0, dev)) {
        printf("{\"sin_gpu\":true,\"motivo\":\"no hay GPU CUDA disponible\"}\n");
        return 0;
    }
    if (cuDeviceGetName) cuDeviceGetName(dname, sizeof dname, dev);

    ArgDesc args[64]; int nargs = 0;
    FILE *sf = fopen(spec_path, "r");
    while (sf && nargs < 64 && fscanf(sf, "%15s %zu %7s %llu", args[nargs].kind, &args[nargs].bytes, args[nargs].ekind, (unsigned long long *)&args[nargs].val) == 4) ++nargs;
    if (sf) fclose(sf);

    uint64_t threads = rows * (lanes ? lanes : 1);
    uint64_t groups = (threads + 255) / 256;
    char *inicial = NULL, *primera = NULL, *datos = NULL;
    CUdeviceptr dptrs[64] = {0};
    void *params[64] = {0};
    for (int i = 0; i < nargs; ++i) {
        size_t len = args[i].bytes < 16 ? 16 : args[i].bytes;
        if (!strcmp(args[i].kind, "partial")) len = groups * args[i].bytes < 16 ? 16 : groups * args[i].bytes;
        char *h = calloc(1, len);
        if (!h) return 3;
        if (!strcmp(args[i].ekind, "real")) {
            char path[40];
            snprintf(path, sizeof path, "0000.arg%d", i);
            FILE *f = fopen(path, "rb");
            if (!f || fread(h, 1, args[i].bytes, f) != args[i].bytes) return 3;
            fclose(f);
        } else if (!strcmp(args[i].kind, "slice") && !strcmp(args[i].ekind, "f32")) {
            float *p = (float *)h;
            for (size_t k = 0; k < args[i].bytes / 4; ++k) p[k] = 1.0f + (float)(k & 7u) * 0.125f;
        } else if (!strcmp(args[i].kind, "slice")) {
            memset(h, 1, args[i].bytes);
        } else if (!strcmp(args[i].kind, "count")) {
            uint32_t v = (uint32_t)args[i].val; memcpy(h, &v, 4);
        } else if (!strcmp(args[i].kind, "len")) {
            uint64_t v = args[i].val; memcpy(h, &v, 8);
        } else if (!strcmp(args[i].kind, "scalar")) {
            memcpy(h, &args[i].val, args[i].bytes > 8 ? 8 : args[i].bytes);
        }
        if (cuMemAlloc(&dptrs[i], len) || cuMemcpyHtoD(dptrs[i], h, len)) return 3;
        if (!i && !strcmp(args[i].ekind, "real")) {
            inicial = h;
            primera = malloc(len + 4);
            datos = malloc(len + 4);
            if (!primera || !datos) return 3;
        } else free(h);
        params[i] = &dptrs[i];
    }
    int (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t) = dlsym(libcu, "cuMemcpyDtoH_v2");
    void *ev0 = NULL, *ev1 = NULL;
    cuEventCreate(&ev0, 0); cuEventCreate(&ev1, 0);

    if (inicial && !cuMemcpyDtoH) return 3;
    printf("{\"dispositivo\":\"%s\",\"hilos\":%llu,\"rondas\":%d,\"variantes\":[", dname, (unsigned long long)threads, rounds);
    for (int vi = 8; vi < argc; ++vi) {
        char *colon = strchr(argv[vi], ':');
        if (!colon) continue;
        *colon = 0;
        const char *vname = argv[vi], *vpath = colon + 1;
        if (vi > 8) printf(",");
        char *src = slurp(vpath);
        void *prog = NULL;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        const char *opts[1] = { strcmp(vname, "con_fmad") == 0 ? "--fmad=true" : "--fmad=false" };
        if (!src || nvrtcCreateProgram(&prog, src, "k.cu", 0, NULL, NULL) || nvrtcCompileProgram(prog, 1, opts)) {
            printf("{\"nombre\":\"%s\",\"error\":\"compilacion NVRTC fallida\"}", vname);
            if (prog) nvrtcDestroyProgram(&prog);
            free(src);
            continue;
        }
        size_t psz = 0; nvrtcGetPTXSize(prog, &psz);
        char *ptx = malloc(psz); nvrtcGetPTX(prog, ptx); nvrtcDestroyProgram(&prog); free(src);
        void *mod = NULL, *fn = NULL;
        int bad = cuModuleLoadData(&mod, ptx) || cuModuleGetFunction(&fn, mod, kname);
        free(ptx);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double comp_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        if (bad) {
            printf("{\"nombre\":\"%s\",\"error\":\"carga PTX fallida\"}", vname);
            if (mod) cuModuleUnload(mod);
            continue;
        }
        double *us = calloc((size_t)rounds, sizeof(double));
        int ok = 1;
        uint32_t trampa = 0, cero = 0;
        for (int i = 0; i < nargs; ++i) if (!strcmp(args[i].kind, "trap")) cuMemcpyHtoD(dptrs[i], &cero, 4);
        for (int r = 0; r < warmup + rounds; ++r) {
            if (inicial) {
                if (cuMemcpyHtoD(dptrs[0], inicial, args[0].bytes)) return 3;
                for (int i = 0; i < nargs; ++i)
                    if (!strcmp(args[i].kind, "trap") && cuMemcpyHtoD(dptrs[i], &cero, 4)) return 3;
            }
            cuEventRecord(ev0, NULL);
            if (cuLaunchKernel(fn, (unsigned)groups, 1, 1, 256, 1, 1, 0, NULL, params, NULL)) { ok = 0; break; }
            cuEventRecord(ev1, NULL);
            if (cuEventSynchronize(ev1)) { ok = 0; break; }
            if (inicial && vi == 8) {
                const size_t n = args[0].bytes;
                memset(datos + n, 0, 4);
                for (int i = 0; i < nargs; ++i)
                    if (!strcmp(args[i].kind, "trap") && cuMemcpyDtoH(datos + n, dptrs[i], 4)) return 3;
                uint32_t bits;
                memcpy(&bits, datos + n, 4);
                trampa |= bits;
                if (r < warmup) {
                    if (cuMemcpyDtoH(datos, dptrs[0], n)) return 3;
                    if (!r) memcpy(primera, datos, n + 4);
                    else if (memcmp(primera, datos, n + 4)) {
                        size_t pos = 0;
                        while (pos < n + 4 && primera[pos] == datos[pos]) ++pos;
                        printf("],\"cambio_byte\":%zu}\n", pos);
                        return 0;
                    }
                }
            }
            float ms = 0; cuEventElapsedTime(&ms, ev0, ev1);
            if (r >= warmup) us[r - warmup] = (double)ms * 1000.0;
        }
        for (int i = 0; i < nargs; ++i) if (!strcmp(args[i].kind, "trap") && cuMemcpyDtoH) { uint32_t v = 0; cuMemcpyDtoH(&v, dptrs[i], 4); trampa |= v; }
        cuModuleUnload(mod);
        if (!ok) { free(us); printf("{\"nombre\":\"%s\",\"error\":\"fallo al lanzar kernel\"}", vname); continue; }
        qsort(us, (size_t)rounds, sizeof(double), cmp_dbl);
        printf("{\"nombre\":\"%s\",\"compila_ms\":%.2f,\"mediana_us\":%.2f,\"p95_us\":%.2f,\"min_us\":%.2f,\"trampa\":%u}",
               vname, comp_ms, us[rounds / 2], us[(rounds * 95) / 100 >= rounds ? rounds - 1 : (rounds * 95) / 100], us[0], trampa);
        free(us);
    }
    printf("]}\n");
    return 0;
}
"#;

fn compila_ablator_gpu(tipo: &str) -> Result<PathBuf> {
    let dir = super::sesion::raiz()?.join("ablate");
    fs::create_dir_all(&dir)?;
    #[cfg(target_os = "macos")]
    if tipo == "metal" {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        METAL_ABLATOR_MM.hash(&mut h);
        let bin = dir.join(format!("metal_ablate_{:016x}", h.finish()));
        if bin.is_file() { return Ok(bin); }
        let src = dir.join(format!("metal_ablate_{:016x}.mm", h.finish()));
        fs::write(&src, METAL_ABLATOR_MM)?;
        let out = Command::new("clang++")
            .args(["-O2", "-std=c++17", "-framework", "Metal", "-framework", "Foundation"])
            .arg(&src)
            .arg("-o")
            .arg(&bin)
            .output()?;
        let _ = fs::remove_file(&src);
        if !out.status.success() {
            return Err(Error::other(format!("no se pudo compilar lanzador Metal: {}", String::from_utf8_lossy(&out.stderr))));
        }
        return Ok(bin);
    }
    #[cfg(target_os = "linux")]
    if tipo == "cuda" {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        CUDA_ABLATOR_C.hash(&mut h);
        let bin = dir.join(format!("cuda_ablate_{:016x}", h.finish()));
        if bin.is_file() { return Ok(bin); }
        let src = dir.join(format!("cuda_ablate_{:016x}.c", h.finish()));
        fs::write(&src, CUDA_ABLATOR_C)?;
        let out = Command::new("clang")
            .args(["-O2"])
            .arg(&src)
            .args(["-ldl", "-o"])
            .arg(&bin)
            .output()?;
        let _ = fs::remove_file(&src);
        if !out.status.success() {
            return Err(Error::other(format!("no se pudo compilar lanzador CUDA: {}", String::from_utf8_lossy(&out.stderr))));
        }
        return Ok(bin);
    }
    let _ = tipo;
    Err(Error::other(format!("la ablación dinámica de {tipo} no está disponible en este sistema operativo")))
}

fn ablacion_dinamica_gpu(codigo: &str, tipo: &str, tamano: Option<usize>, rondas: usize, valores: &[(String, f64)], captura: Option<&captura::Captura>) -> (String, J) {
    let Some(Nucleo { nombre: kname, carriles, tesela, bloques, reduce, args }) = parse_gpu_kernel_sig(codigo, tipo) else {
        let msg = "No se pudo analizar la firma del kernel GPU para la ablación dinámica.".to_string();
        return (msg.clone(), obj! {"disponible": false, "motivo": msg});
    };
    // Con otros valores el núcleo haría otro trabajo: sin saberlos no se mide.
    let dado = |a: &KernelArgSpec| valores.iter().find(|(k, _)| *k == a.nombre).map(|x| x.1);
    let nombres = |k: &str| args.iter().filter(|a| a.kind == k).map(|a| a.nombre.as_str()).collect::<Vec<_>>().join(", ");
    let faltan: Vec<&str> = args.iter().filter(|a| captura.is_none() && a.kind == "scalar" && dado(a).is_none()).map(|a| a.nombre.as_str()).collect();
    if !faltan.is_empty() || valores.iter().any(|(k, _)| !args.iter().any(|a| a.nombre == *k)) {
        let msg = if faltan.is_empty() {
            format!("«valores» lleva algo que el núcleo no usa; usa {} y, con su largo, {}", nombres("scalar"), nombres("slice"))
        } else {
            format!("no se mide sin saber con qué valores trabaja: faltan en «valores» {}. También admite el largo de {}; si no se da, {}", faltan.join(", "), nombres("slice"), tamano.unwrap_or(262_144))
        };
        return (format!("ABLACIÓN DINÁMICA GPU: {msg}\n"), obj! {"disponible": false, "motivo": msg, "faltan": faltan.iter().map(|s| s.to_string()).collect::<Vec<_>>()});
    }
    // Lo que calcula es el largo de su salida, que es el primero. Con bloques no: cada uno escribe los que sean.
    let salida = args.first().filter(|a| a.kind == "slice" && !bloques).and_then(dado).map(|v| v as usize);
    let mal = match (tamano, salida) {
        (None, _) if bloques => Some("este núcleo va por bloques: di en «tamano» cuántos, y en «valores», el largo de lo que escribe".to_string()),
        (Some(t), Some(s)) if t != s => Some(format!("«tamano» dice {t} elementos, y el largo de {}, que es lo que escribe, {s}", args[0].nombre)),
        _ => None,
    };
    if let Some(msg) = mal {
        return (format!("ABLACIÓN DINÁMICA GPU: {msg}\n"), obj! {"disponible": false, "motivo": msg});
    }
    let tamano = captura.map(|c| c.filas).or(tamano).or(salida).unwrap_or(262_144).max(1);
    let largo = |a: &KernelArgSpec| dado(a).map_or(tamano, |v| v as usize);
    let bin = match compila_ablator_gpu(tipo) {
        Ok(b) => b,
        Err(e) => {
            let msg = e.to_string();
            return (format!("ABLACIÓN DINÁMICA GPU: {msg}\n"), obj! {"disponible": false, "motivo": msg});
        }
    };
    let Ok(tmp) = tempfile::tempdir() else {
        return ("Error creando directorio temporal.".into(), obj! {"disponible": false});
    };
    let spec_path = tmp.path().join("spec.txt");
    let mut spec_txt = String::new();
    for (i, a) in args.iter().enumerate() {
        if let Some(c) = captura {
            let _ = writeln!(spec_txt, "{} {} real 0", a.kind, c.bytes[i]);
            continue;
        }
        let (bytes, val) = match a.kind {
            "slice" => (largo(a).max(64) * a.elem_bytes, largo(a) as u64),
            "len" => (8, largo(a) as u64),
            "count" => (4, tamano as u64),
            "trap" => (4, 0),
            "partial" => (a.elem_bytes, 0),
            _ => (a.elem_bytes, match (dado(a).unwrap_or(0.0), a.elem_kind) {
                (v, "f64") => v.to_bits(),
                (v, "f32") => u64::from((v as f32).to_bits()),
                // Solo los que un `half` representa con potencias de dos y pocos bits; basta para un factor.
                (v, "f16") => u64::from(medio(v)),
                (v, _) if v < 0.0 => v as i64 as u64,
                (v, _) => v as u64,
            }),
        };
        let _ = writeln!(spec_txt, "{} {} {} {}", a.kind, bytes, a.elem_kind, val);
    }
    if fs::write(&spec_path, &spec_txt).is_err() {
        return ("Error escribiendo especificación de buffers.".into(), obj! {"disponible": false});
    }
    let mut variantes = genera_variantes_gpu(codigo, tipo);
    let lecturas = captura.map(|_| captura::lecturas(codigo, &args)).unwrap_or_default();
    variantes.extend(lecturas.iter().map(|(n, d, src)| (n.as_str(), d.as_str(), src.clone())));
    let mut cmd = Command::new(&bin);
    if let Some(c) = captura {
        cmd.current_dir(c.dir.path());
    }
    cmd.args([
        kname.as_str(),
        &tamano.div_ceil(tesela).to_string(),
        &carriles.to_string(),
        if reduce { "1" } else { "0" },
        "3",
        &rondas.to_string(),
    ])
    .arg(&spec_path);
    let mut descs: BTreeMap<&str, &str> = BTreeMap::new();
    for (vname, vdesc, vsrc) in &variantes {
        let vp = tmp.path().join(format!("{vname}.gpu"));
        if fs::write(&vp, vsrc).is_ok() {
            cmd.arg(format!("{vname}:{}", vp.display()));
            descs.insert(*vname, *vdesc);
        }
    }
    let out = match cmd.output() {
        Ok(o) => o,
        Err(e) => return (format!("Fallo ejecutando lanzador GPU: {e}\n"), obj! {"disponible": false, "motivo": e.to_string()}),
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let Ok(raw) = J::leer(stdout.trim()) else {
        let err = String::from_utf8_lossy(&out.stderr);
        use std::os::unix::process::ExitStatusExt;
        let msg = if out.status.signal() == Some(libc::SIGALRM) { "la GPU no ha acabado en 120 s: menos elementos, o revisa «valores»".into() } else { format!("Lanzador GPU sin JSON válido: {} {}", stdout.trim(), err.trim()) };
        return (format!("ABLACIÓN DINÁMICA GPU: {msg}\n"), obj! {"disponible": false, "motivo": msg});
    };
    if matches!(raw.get("sin_gpu"), Some(J::Si(true))) {
        let mot = raw.txt("motivo").unwrap_or("sin GPU");
        return (format!("ABLACIÓN DINÁMICA GPU: no disponible ({mot})\n"), obj! {"disponible": false, "motivo": mot});
    }
    if let Some(pos) = raw.num("cambio_byte") {
        let msg = format!("el original cambia al repetir desde los mismos datos, byte {pos} de salida seguida de trampa. Posible carrera");
        return (format!("{msg}\n"), obj!{"disponible": false, "motivo": msg, "determinista": false, "cambio_byte": pos});
    }
    let disp = raw.txt("dispositivo").unwrap_or(tipo);
    let mut s = format!("ABLACIÓN DINÁMICA REAL EN GPU ({disp}, kernel {kname}, {tamano} elementos, {rondas} rondas)\n");
    // Un núcleo que se para en una comprobación no ha hecho su trabajo.
    if let Some(J::Lista(vs)) = raw.get("variantes")
        && vs.iter().any(|v| v.txt("nombre") == Some("original") && v.num("trampa").is_some_and(|t| t != 0.0))
    {
        let msg = format!("el núcleo se para en una comprobación con esos valores, así que lo medido no vale: revisa «valores» y el largo de {} (ahora {tamano})", nombres("slice"));
        return (format!("ABLACIÓN DINÁMICA GPU: {msg}\n"), obj! {"disponible": false, "motivo": msg, "trampa": true});
    }
    let mut base_us: Option<f64> = None;
    let mut vars_out = vec![];
    if let Some(J::Lista(vs)) = raw.get("variantes") {
        for v in vs {
            let nm = v.txt("nombre").unwrap_or("?");
            let desc = descs.get(nm).copied().unwrap_or("");
            if let Some(err) = v.txt("error") {
                let _ = writeln!(s, "  {nm:<18} ERROR ({err})");
                vars_out.push(obj! {"nombre": nm, "descripcion": desc, "error": err});
                continue;
            }
            let med = v.num("mediana_us").unwrap_or(0.0);
            let p95 = v.num("p95_us").unwrap_or(0.0);
            let mn = v.num("min_us").unwrap_or(0.0);
            let comp = v.num("compila_ms").unwrap_or(0.0);
            if nm == "original" {
                base_us = Some(med);
            }
            let delta_pct = base_us.filter(|&b| b > 0.0 && nm != "original").map(|b| 100.0 * (med - b) / b);
            let factor = base_us.filter(|_| med > 0.0 && nm != "original").map(|b| b / med);
            let d_txt = match (delta_pct, factor) {
                (Some(dp), Some(f)) => format!(" ({dp:+.1} %, {f:.2}×)"),
                _ => String::new(),
            };
            let _ = writeln!(s, "  {nm:<18} mediana {:>7} µs (min {}, p95 {}){d_txt}  [compila {} ms] — {desc}", n(med, 1), n(mn, 1), n(p95, 1), n(comp, 1));
            vars_out.push(obj! {
                "nombre": nm, "descripcion": desc,
                "mediana_us": med, "min_us": mn, "p95_us": p95, "compila_ms": comp,
                "cambio_pct": delta_pct, "aceleracion_x": factor,
                "simd_ancho": v.num("simd_ancho"), "max_hilos_tg": v.num("max_hilos_tg"),
            });
        }
    }
    if base_us.is_none() {
        return (s, obj! {"disponible": false, "motivo": "no se pudo medir el original", "variantes": J::Lista(vars_out)});
    }
    let j = obj! {
        "disponible": true, "dispositivo": disp, "kernel": kname,
        "elementos": tamano, "hilos": raw.num("hilos"), "rondas": rondas, "variantes": J::Lista(vars_out),
    };
    (s, j)
}

/// Los bits de un `half`, redondeando hacia cero.
fn medio(v: f64) -> u16 {
    let b = (v as f32).to_bits();
    let (s, e, m) = ((b >> 16 & 0x8000) as u16, (b >> 23 & 0xff) as i32 - 112, (b >> 13 & 0x3ff) as u16);
    match e {
        ..=0 => s,
        31.. => s | 0x7c00,
        _ => s | (e as u16) << 10 | m,
    }
}

/// Compara elemento a elemento dos buffers binarios (`f32`, `f64`, `i64`, `u64`, `u8`/`bytes`).
pub fn compara_buffers(a: &[u8], b: &[u8], tipo: &str) -> (String, J) {
    if a.len() != b.len() {
        let msg = format!("distinto tamaño: referencia {} bytes frente a candidata {} bytes", a.len(), b.len());
        return (msg.clone(), obj! {"iguales": false, "motivo": msg, "bytes_ref": a.len(), "bytes_cand": b.len()});
    }
    // Lo que no llega a un elemento también cuenta: con ese tipo no se puede leer, así que va byte a byte.
    let ancho = match tipo { "f32" => 4, "f64" | "i64" | "u64" => 8, _ => 1 };
    if !a.len().is_multiple_of(ancho) {
        let (t, j) = compara_buffers(a, b, "u8");
        return (format!("{} bytes no son un número entero de {tipo}: se compara byte a byte. {t}", a.len()), j);
    }
    match tipo {
        "f32" => compara_f32(a, b),
        "f64" => compara_f64(a, b),
        "i64" | "u64" => compara_u64(a, b, tipo == "i64"),
        _ => {
            let mut difs = 0usize;
            let mut primero = None;
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if x != y {
                    difs += 1;
                    primero.get_or_insert((i, *x, *y));
                }
            }
            let igual = difs == 0;
            let s = if igual {
                format!("Idénticos byte a byte ({} bytes).", a.len())
            } else {
                let (i, x, y) = primero.unwrap();
                format!("Difieren en {difs}/{} bytes; primero en índice {i}: ref={x:#04x}, cand={y:#04x}.", a.len())
            };
            (s, obj! {"iguales": igual, "tipo": "u8", "total": a.len(), "diferentes": difs,
                "primer_indice": primero.map(|p| p.0), "ref_primero": primero.map(|p| u32::from(p.1)), "cand_primero": primero.map(|p| u32::from(p.2))})
        }
    }
}

fn compara_f32(a: &[u8], b: &[u8]) -> (String, J) {
    let n_el = a.len() / 4;
    let (mut difs, mut nan_d, mut nan_bits, mut inf_d, mut cero_sig) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut max_abs, mut max_rel, mut max_ulp) = (0.0f64, 0.0f64, 0u32);
    let mut primero = None;
    for i in 0..n_el {
        let ba = u32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap());
        let bb = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        if ba == bb {
            continue;
        }
        let (fa, fb) = (f32::from_bits(ba), f32::from_bits(bb));
        if fa == 0.0 && fb == 0.0 {
            cero_sig += 1;
            difs += 1;
            primero.get_or_insert((i, fa as f64, fb as f64, 0u32));
            continue;
        }
        if fa.is_nan() || fb.is_nan() {
            if fa.is_nan() && fb.is_nan() {
                nan_bits += 1;
            } else {
                nan_d += 1;
                difs += 1;
                primero.get_or_insert((i, fa as f64, fb as f64, u32::MAX));
            }
            continue;
        }
        if fa.is_infinite() || fb.is_infinite() {
            inf_d += 1;
            difs += 1;
            primero.get_or_insert((i, fa as f64, fb as f64, u32::MAX));
            continue;
        }
        difs += 1;
        let abs = (fa as f64 - fb as f64).abs();
        let rel = abs / (fa as f64).abs().max((fb as f64).abs()).max(1e-38);
        let ulp = ulp_f32(fa, fb);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        max_ulp = max_ulp.max(ulp);
        primero.get_or_insert((i, fa as f64, fb as f64, ulp));
    }
    let igual = difs == 0;
    let s = if igual {
        iguales_salvo_nan(n_el, "f32", nan_bits)
    } else {
        let (i, x, y, u) = primero.unwrap();
        format!("Difieren {difs}/{n_el} f32; primero en [{i}]: ref={x}, cand={y} (ULP={u}); max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, max_ulp={max_ulp}, nan={nan_d}, inf={inf_d}, cero_signo={cero_sig}.")
    };
    (s, obj! {
        "iguales": igual, "tipo": "f32", "total": n_el, "diferentes": difs,
        "primer_indice": primero.map(|p| p.0), "max_abs_err": max_abs, "max_rel_err": max_rel, "max_ulp": max_ulp,
        "nan_discrepancias": nan_d, "nan_con_otros_bits": nan_bits, "inf_discrepancias": inf_d, "cero_signo_discrepancias": cero_sig,
    })
}

/// Los bits de un NaN no son parte del resultado, pero decir «bit a bit» sería falso.
fn iguales_salvo_nan(n_el: usize, tipo: &str, nan_bits: usize) -> String {
    match nan_bits {
        0 => format!("Idénticos bit a bit ({n_el} elementos {tipo})."),
        k => format!("Iguales ({n_el} elementos {tipo}); en {k} los dos dan NaN con otros bits."),
    }
}

fn ulp_f32(a: f32, b: f32) -> u32 {
    let ord = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 { 0x8000_0000u32 as i64 - (bits as u32) as i64 } else { bits as i64 }
    };
    (ord(a) - ord(b)).unsigned_abs().min(u32::MAX as u64) as u32
}

fn compara_f64(a: &[u8], b: &[u8]) -> (String, J) {
    let n_el = a.len() / 8;
    let (mut difs, mut nan_d, mut nan_bits, mut inf_d, mut cero_sig) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut max_abs, mut max_rel) = (0.0f64, 0.0f64);
    let mut primero = None;
    for i in 0..n_el {
        let ba = u64::from_le_bytes(a[i * 8..i * 8 + 8].try_into().unwrap());
        let bb = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
        if ba == bb {
            continue;
        }
        let (fa, fb) = (f64::from_bits(ba), f64::from_bits(bb));
        if fa == 0.0 && fb == 0.0 {
            cero_sig += 1;
            difs += 1;
            primero.get_or_insert((i, fa, fb));
            continue;
        }
        if fa.is_nan() || fb.is_nan() {
            if fa.is_nan() && fb.is_nan() {
                nan_bits += 1;
            } else {
                nan_d += 1;
                difs += 1;
                primero.get_or_insert((i, fa, fb));
            }
            continue;
        }
        if fa.is_infinite() || fb.is_infinite() {
            inf_d += 1;
            difs += 1;
            primero.get_or_insert((i, fa, fb));
            continue;
        }
        difs += 1;
        let abs = (fa - fb).abs();
        let rel = abs / fa.abs().max(fb.abs()).max(1e-300);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        primero.get_or_insert((i, fa, fb));
    }
    let igual = difs == 0;
    let s = if igual {
        iguales_salvo_nan(n_el, "f64", nan_bits)
    } else {
        let (i, x, y) = primero.unwrap();
        format!("Difieren {difs}/{n_el} f64; primero en [{i}]: ref={x}, cand={y}; max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, nan={nan_d}, inf={inf_d}, cero_signo={cero_sig}.")
    };
    (s, obj! {
        "iguales": igual, "tipo": "f64", "total": n_el, "diferentes": difs,
        "primer_indice": primero.map(|p| p.0), "max_abs_err": max_abs, "max_rel_err": max_rel,
        "nan_discrepancias": nan_d, "nan_con_otros_bits": nan_bits, "inf_discrepancias": inf_d, "cero_signo_discrepancias": cero_sig,
    })
}

fn compara_u64(a: &[u8], b: &[u8], signo: bool) -> (String, J) {
    let n_el = a.len() / 8;
    let (mut difs, mut max_abs) = (0usize, 0.0f64);
    let mut primero = None;
    for i in 0..n_el {
        let xa = u64::from_le_bytes(a[i * 8..i * 8 + 8].try_into().unwrap());
        let xb = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
        if xa != xb {
            difs += 1;
            let diff = if signo { ((xa as i64) as f64 - (xb as i64) as f64).abs() } else { (xa as f64 - xb as f64).abs() };
            max_abs = max_abs.max(diff);
            primero.get_or_insert((i, xa, xb));
        }
    }
    let igual = difs == 0;
    let tipo = if signo { "i64" } else { "u64" };
    let s = if igual {
        format!("Idénticos ({n_el} elementos {tipo}).")
    } else {
        let (i, x, y) = primero.unwrap();
        format!("Difieren {difs}/{n_el} {tipo}; primero en [{i}]: ref={x}, cand={y}; max_abs={max_abs}.")
    };
    (s, obj! {"iguales": igual, "tipo": tipo, "total": n_el, "diferentes": difs, "primer_indice": primero.map(|p| p.0), "max_abs_err": max_abs})
}

/// Los parámetros `slice<…, mut, …>` de una función: lo que escribe.
fn slices_de_salida(fuente: &str, funcion: &str) -> Vec<String> {
    let sin_notas: String = fuente.lines().map(|l| l.split(';').next().unwrap_or("")).collect::<Vec<_>>().join("\n");
    let Some(i) = [format!("fn {funcion}<"), format!("fn {funcion}(")].iter().find_map(|f| sin_notas.find(f.as_str())) else { return vec![] };
    let Some(j) = sin_notas[i..].find("->") else { return vec![] };
    let firma = &sin_notas[i..i + j];
    firma
        .match_indices(": slice<")
        .filter(|(k, _)| firma[*k..].split('>').next().is_some_and(|t| t.split(',').nth(1).is_some_and(|m| m.trim() == "mut")))
        .filter_map(|(k, _)| firma[..k].rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().map(str::to_string))
        .collect()
}

/// Verificación numérica diferencial: referencia (`--baseline` o `run --native=off`) frente a candidata.
#[allow(clippy::too_many_arguments)]
pub fn verifica_numerica(
    programa: &Path,
    alternativa: Option<&Path>,
    funcion: Option<&str>,
    args_funcion: Option<&str>,
    args_main: &[String],
    salida_slice: Option<&str>,
    tipo_dato: &str,
    opciones_cand: &[String],
    recetas: Option<&str>,
    carpeta: &Path,
) -> Result<(String, J)> {
    let tmp = tempfile::tempdir()?;
    if !["f32", "f64", "i64", "u64", "u8", "bytes"].contains(&tipo_dato) {
        return Err(Error::other(format!("tipo_dato «{tipo_dato}» no vale: f32, f64, i64, u64 o u8")));
    }
    if let Some(func) = funcion {
        if !opciones_cand.is_empty() {
            return Err(Error::other("con «funcion» se compara el intérprete con el código nativo de osirc run, que no admite «opciones». Para compararla con hilos o con la GPU, deja «funcion» vacía y da un programa con main"));
        }
        // Modo función con `osirc run`: intérprete (`--native=off`) frente a nativo (`--native=only`).
        let mut base_args = vec!["run".to_string(), "--native=off".into(), format!("--function={func}")];
        let mut cand_args = vec!["run".to_string(), "--native=only".into(), format!("--function={func}")];
        if let Some(r) = recetas {
            base_args.push(format!("--recipes={r}"));
            cand_args.push(format!("--recipes={r}"));
        }
        if let Some(af) = args_funcion {
            base_args.push(format!("--args={af}"));
            cand_args.push(format!("--args={af}"));
        }
        let (out_a_path, out_b_path) = (tmp.path().join("ref.bin"), tmp.path().join("cand.bin"));
        // Lo que `osirc run` escribe va recortado: se comparan los slices enteros.
        let salidas = match salida_slice {
            Some(sl) => vec![sl.to_string()],
            None => slices_de_salida(&fs::read_to_string(carpeta.join(programa))?, func),
        };
        if !salidas.is_empty() {
            let van = |a: &Path| salidas.iter().enumerate().map(|(i, s)| format!("{s}={}.{i}", a.display())).collect::<Vec<_>>().join(",");
            base_args.push(format!("--out={}", van(&out_a_path)));
            cand_args.push(format!("--out={}", van(&out_b_path)));
        }
        base_args.push(programa.display().to_string());
        cand_args.push(alternativa.unwrap_or(programa).display().to_string());
        let (sa, ea, ca) = ejecuta_osirc(None, &base_args, Some(carpeta))?;
        let (sb, eb, cb) = ejecuta_osirc(None, &cand_args, Some(carpeta))?;
        if ca != 0 || cb != 0 {
            return Err(Error::other(format!("fallo al ejecutar {func}: ref({ca})={} | cand({cb})={}", ea.trim(), eb.trim())));
        }
        // Los números que devuelve van en la salida; de los slices, ahí solo sale el principio.
        let numeros = |t: &str| t.lines().filter(|l| !salidas.iter().any(|s| l.trim_start().starts_with(&format!("{s}[")))).collect::<Vec<_>>().join("\n");
        let (na, nb) = (numeros(&sa), numeros(&sb));
        let mut igual = na == nb;
        let mut t = format!("VERIFICACIÓN NUMÉRICA DE {func} (intérprete frente a nativo)\n");
        let _ = writeln!(t, "  Lo que devuelve: {}", if igual { format!("igual. {}", na.trim()) } else { format!("distinto.\n    ref:  {}\n    cand: {}", na.trim(), nb.trim()) });
        let mut slices = vec![];
        for (i, s) in salidas.iter().enumerate() {
            let de = |p: &Path| fs::read(format!("{}.{i}", p.display()));
            let (txt, j) = compara_buffers(&de(&out_a_path)?, &de(&out_b_path)?, tipo_dato);
            igual &= matches!(j.get("iguales"), Some(J::Si(true)));
            let _ = writeln!(t, "  {s}: {txt}");
            slices.push(obj! {"slice": s.clone(), "comparacion": j});
        }
        return Ok((t, obj! {"iguales": igual, "referencia": na.trim(), "candidata": nb.trim(), "slices": J::Lista(slices)}));
    }

    // Modo programa entero: `build-exe --baseline` frente a `build-exe` con opciones candidatas.
    let (exe_ref, exe_cand) = (tmp.path().join("ref_exe"), tmp.path().join("cand_exe"));
    let mut b_ref = vec!["build-exe".to_string(), "--baseline".into(), "--advice=off".into()];
    let mut b_cand = vec!["build-exe".to_string(), "--advice=off".into()];
    if let Some(r) = recetas {
        b_ref.push(format!("--recipes={r}"));
        b_cand.push(format!("--recipes={r}"));
    }
    b_cand.extend(opciones_cand.iter().cloned());
    b_ref.extend([programa.display().to_string(), "-o".into(), exe_ref.display().to_string()]);
    b_cand.extend([alternativa.unwrap_or(programa).display().to_string(), "-o".into(), exe_cand.display().to_string()]);
    let (_, er, cr) = ejecuta_osirc(None, &b_ref, Some(carpeta))?;
    if cr != 0 {
        return Err(Error::other(format!("compilación baseline falló:\n{}", er.trim())));
    }
    let (_, ec, cc) = ejecuta_osirc(None, &b_cand, Some(carpeta))?;
    if cc != 0 {
        return Err(Error::other(format!("compilación candidata falló:\n{}", ec.trim())));
    }
    let out_r = Command::new(&exe_ref).args(args_main).current_dir(carpeta).stdin(Stdio::null()).output()?;
    let out_c = Command::new(&exe_cand).args(args_main).current_dir(carpeta).stdin(Stdio::null()).output()?;
    let (t, j) = compara_buffers(&out_r.stdout, &out_c.stdout, tipo_dato);
    let cod_igual = out_r.status.code() == out_c.status.code();
    let igual = cod_igual && matches!(j.get("iguales"), Some(J::Si(true)));
    let msg = format!(
        "VERIFICACIÓN NUMÉRICA (--baseline vs candidata)\n  Códigos: ref={:?}, cand={:?}\n  {t}\n",
        out_r.status.code(), out_c.status.code()
    );
    Ok((msg, obj! {"iguales": igual, "codigos_iguales": cod_igual, "codigo_ref": out_r.status.code(), "codigo_cand": out_c.status.code(), "salida": j}))
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn desglose_detecta_fma_div64_y_trampas() {
        let msl = "kernel void k(device float* a [[buffer(0)]]) {\n  if (idx >= n) return;\n  ulong q = idx / 7;\n  float x = a[idx] * 2.0f;\n  float y = x + 1.0f;\n  a[idx] = y;\n}\n";
        let (t, j) = desglose_codigo("metal", msl, None);
        assert!(t.contains("div64: 1"), "{t}");
        assert_eq!(j.num("div64"), Some(1.0));
        assert_eq!(j.num("comprobaciones_trampas"), Some(1.0));
        assert_eq!(j.num("mul"), Some(1.0));
    }

    #[test]
    fn compara_f32_mide_ulp_nan_y_cero_con_signo() {
        let pack = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (_, j) = compara_buffers(&pack(&[1.0, 2.0]), &pack(&[1.0, 2.0]), "f32");
        assert_eq!(j.get("iguales"), Some(&J::Si(true)));
        let (_, j2) = compara_buffers(&pack(&[0.0, 1.0]), &pack(&[-0.0, f32::from_bits(1.0f32.to_bits() + 2)]), "f32");
        assert_eq!(j2.get("iguales"), Some(&J::Si(false)));
        assert_eq!(j2.num("cero_signo_discrepancias"), Some(1.0));
        assert_eq!(j2.num("max_ulp"), Some(2.0));
    }

    #[test]
    fn compara_tambien_la_cola_y_los_bits_de_un_nan() {
        let (a, mut b) = (vec![7u8; 20], vec![7u8; 20]);
        b[19] = 8;
        for tipo in ["f32", "f64", "u64", "u8"] {
            let (t, j) = compara_buffers(&a, &b, tipo);
            assert_eq!(j.get("iguales"), Some(&J::Si(false)), "{tipo}: {t}");
        }
        let (n, m) = (f32::from_bits(0x7fc0_0000), f32::from_bits(0x7fc0_0001));
        let (t, j) = compara_buffers(&n.to_le_bytes(), &m.to_le_bytes(), "f32");
        assert!(matches!(j.get("iguales"), Some(J::Si(true))) && !t.contains("bit a bit") && t.contains("otros bits"), "{t}");
        let (n, m) = (f64::from_bits(0x7ff8 << 48), f64::from_bits((0x7ff8 << 48) + 1));
        assert!(!compara_buffers(&n.to_le_bytes(), &m.to_le_bytes(), "f64").0.contains("bit a bit"));
        assert!(!compara_buffers(&1.0f64.to_le_bytes(), &n.to_le_bytes(), "f64").0.contains("dénticos"));
    }

    #[test]
    fn un_medio_se_escribe_con_sus_bits() {
        for (v, b) in [(0.0, 0), (1.0, 0x3c00), (-2.0, 0xc000), (0.5, 0x3800), (1.5, 0x3e00), (65504.0, 0x7bff), (1e9, 0x7c00)] {
            assert_eq!(medio(v), b, "{v}");
        }
    }

    #[test]
    fn se_dice_que_nucleo_cambia() {
        let nucleo = |n: &str, c: &str| format!("// Buffers: 0=`y`\nkernel void {n}(\n  device float* y) {{\n  y[0] = {c};\n}}\n");
        let (a, b) = (nucleo("uno", "1") + &nucleo("dos", "2") + &nucleo("tres", "3"), nucleo("uno", "1") + &nucleo("dos", "7") + &nucleo("nuevo", "3"));
        let v = que_cambia(&a, &b);
        assert_eq!(v, ["dos: 4 → 4 líneas; la primera distinta es la 3: «y[0] = 2;» → «y[0] = 7;»", "tres: ya no está", "nuevo: es nueva"]);
    }
}

#[test]
fn el_reparto_de_un_nucleo_sale_de_su_codigo() {
    let nucleo = |nombre: &str, marcas: &str| format!("// Buffers: 0=`y` (escrito), 1=n, 2=trap\nkernel void {nombre}(\n\tdevice float* out_buf [[buffer(0)]],\n\tconstant uint& n [[buffer(1)]],\n\tdevice atomic_uint* trap [[buffer(2)]],\n\tuint osir_tid [[thread_position_in_grid]]) {{\n{marcas}\tif (gid >= n) return;\n}}\n");
    let otro = nucleo("f_par_for_1", "\t// osir-lanes 256: ocho grupos SIMD por fila\n");
    let lee = |nombre: &str, marcas: &str| {
        let k = parse_gpu_kernel_sig(&(nucleo(nombre, marcas) + &otro), "metal").unwrap();
        (k.nombre, k.carriles, k.tesela, k.bloques, k.args.len())
    };
    // Las marcas del segundo no son del primero.
    assert_eq!(lee("f_par_for_0", ""), ("f_par_for_0".into(), 1, 1, false, 3));
    assert_eq!(lee("f_par_for_0", "\t// osir-lanes 32: un grupo SIMD por fila\n"), ("f_par_for_0".into(), 32, 1, false, 3));
    assert_eq!(lee("f_par_for_0", "\t// osir-lanes 32: un warp por tesela\n\t// osir-tile 8, datos: 1 filas\n"), ("f_par_for_0".into(), 32, 8, false, 3));
    let k = nucleo("f_par_blocks_0", "\t// osir-lanes 32: un grupo SIMD por bloque\n");
    assert!(parse_gpu_kernel_sig(&k, "metal").unwrap().bloques);
    // Con bloques, el largo de la salida no dice cuántos son: se piden.
    let (t, _) = ablacion_dinamica_gpu(&k, "metal", None, 3, &[("y".into(), 64.0)], None);
    assert!(t.contains("di en «tamano» cuántos"), "{t}");
}
