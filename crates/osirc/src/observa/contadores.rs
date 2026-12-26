//! Lo que solo da Linux: los contadores del procesador, con el sitio de cada fallo de caché, salto mal previsto o página nueva
//! (`perf_event_open`), y engancharse a un programa ya en marcha (`/proc` y `ptrace`).
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]
use super::json::{J, obj};
use super::sesion::Orden;
use super::simbolos::{Binario, legible_simbolo};
#[cfg(target_os = "linux")]
use super::vista::{bytes, corto, n};
use std::collections::BTreeMap;
use std::io::{Error, Result};
use std::path::Path;

/// Un trozo ejecutable de un fichero, cargado en memoria.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Mapa {
    inicio: u64,
    fin: u64,
    desplazamiento: u64,
    ruta: String,
}

/// Los de `/proc/<pid>/maps`.
fn mapas(texto: &str) -> Vec<Mapa> {
    texto
        .lines()
        .filter_map(|l| {
            let mut p = l.split_whitespace();
            let (rango, permisos, desplazamiento) = (p.next()?, p.next()?, p.next()?);
            let ruta = p.skip(2).collect::<Vec<_>>().join(" ");
            let (a, b) = rango.split_once('-')?;
            let n = |t| u64::from_str_radix(t, 16).ok();
            let m = Mapa { inicio: n(a)?, fin: n(b)?, desplazamiento: n(desplazamiento)?, ruta };
            (permisos.contains('x') && m.ruta.starts_with('/')).then_some(m)
        })
        .collect()
}

/// Lo que deja el núcleo en un anillo de `perf`.
#[derive(Debug, PartialEq)]
enum Dato {
    /// Dónde estaba el programa: dirección y proceso.
    Muestra(u64, u32),
    /// Se ha cargado un fichero en un proceso.
    Carga(u32, Mapa),
    Perdidas(u64),
}

/// Los registros entre `cola` y `cabeza`, con `PERF_SAMPLE_IP | PERF_SAMPLE_TID`.
fn lee_anillo(anillo: &[u8], cabeza: u64, cola: u64) -> Vec<Dato> {
    let mut v = vec![];
    let mut o = cola;
    let trozo = |de: u64, n: usize| -> Vec<u8> { (0..n as u64).map(|k| anillo[((de + k) % anillo.len() as u64) as usize]).collect() };
    while o + 8 <= cabeza {
        let c = trozo(o, 8);
        let (tipo, largo) = (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), u16::from_le_bytes([c[6], c[7]]) as usize);
        if largo < 8 || o + largo as u64 > cabeza {
            break;
        }
        let d = trozo(o + 8, largo - 8);
        let u32_en = |a: usize| d.get(a..a + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().expect("son cuatro")));
        let u64_en = |a: usize| d.get(a..a + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().expect("son ocho")));
        match tipo {
            // PERF_RECORD_MMAP: pid, tid, dirección, largo, desplazamiento y nombre.
            1 => {
                let ruta = String::from_utf8_lossy(d.get(32..).unwrap_or(&[])).trim_end_matches('\0').to_string();
                let inicio = u64_en(8);
                v.push(Dato::Carga(u32_en(0), Mapa { inicio, fin: inicio.saturating_add(u64_en(16)), desplazamiento: u64_en(24), ruta }));
            }
            // PERF_RECORD_LOST: identificador y cuántas.
            2 => v.push(Dato::Perdidas(u64_en(8))),
            9 => v.push(Dato::Muestra(u64_en(0), u32_en(8))),
            _ => {}
        }
        o += largo as u64;
    }
    v
}

type Lugar = (String, Option<String>, Option<u32>);

/// La función y la línea de una dirección. Si algo se ha cargado encima de otra cosa, vale lo último.
fn lugar(mapas: &[Mapa], bins: &mut BTreeMap<String, Binario>, pc: u64) -> Lugar {
    let Some(m) = mapas.iter().rev().find(|e| (e.inicio..e.fin).contains(&pc)) else { return (format!("{pc:#x}"), None, None) };
    let b = bins.entry(m.ruta.clone()).or_insert_with(|| Binario::abrir(Path::new(&m.ruta), &[0; 16]));
    let dir = b.de_fichero(pc - m.inicio + m.desplazamiento);
    let sitio = b.sitio(dir);
    let simbolo = b.simbolo(dir).map_or_else(|| format!("(sin nombre, en {})", super::vista::corto(&m.ruta)), |s| legible_simbolo(s.0));
    let funcion = sitio.as_ref().and_then(|s| b.funcion(s).map(str::to_string)).unwrap_or(simbolo);
    (funcion, sitio.as_ref().map(|s| s.fichero.clone()), sitio.map(|s| s.linea))
}

#[cfg(not(target_os = "linux"))]
pub fn pmu(_: &Orden, _: bool) -> Result<(String, J)> {
    let msg = "Los fallos de caché, los saltos mal previstos y el sitio de cada uno solo se pueden leer en Linux: aquí el sistema no deja sin ser administrador. Sin «pmu», osir_observa da las instrucciones por ciclo, los GHz, la memoria y las páginas nuevas.";
    Ok((format!("{msg}\n"), obj! {"disponible": false, "plataforma": std::env::consts::OS, "motivo": msg}))
}

#[cfg(not(target_os = "linux"))]
pub fn proceso(pid: u32, _: f64) -> Result<(String, J)> {
    let msg = "Engancharse a un programa que ya está en marcha solo se puede en Linux. Aquí hay que arrancarlo con osir_observa.";
    Err(Error::other(format!("proceso {pid}: {msg}")))
}

#[cfg(target_os = "linux")]
pub use linux::{pmu, proceso};

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::fs;
    use std::io::{Read, Write as _};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    use std::process::Stdio;
    use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};
    use std::time::Duration;

    /// `struct perf_event_attr`, hasta donde hace falta.
    #[repr(C)]
    #[derive(Default)]
    struct Pide {
        tipo: u32,
        largo: u32,
        config: u64,
        periodo: u64,
        muestra: u64,
        lee: u64,
        como: u64,
        resto: [u64; 9],
    }

    // Parado hasta el `exec`, con los hijos, sin lo que hace el sistema ni un hipervisor.
    const COMO: u64 = 1 | 1 << 1 | 1 << 5 | 1 << 6 | 1 << 12;
    const CON_CARGAS: u64 = 1 << 8;
    const PROCESADOR: u32 = 0;
    const SISTEMA: u32 = 1;
    const CUENTA: [(&str, u32, u64); 8] = [
        ("ciclos", PROCESADOR, 0),
        ("instrucciones", PROCESADOR, 1),
        ("accesos_cache", PROCESADOR, 2),
        ("fallos_cache", PROCESADOR, 3),
        ("saltos", PROCESADOR, 4),
        ("saltos_mal_previstos", PROCESADOR, 5),
        ("cpu_ns", SISTEMA, 1),
        ("paginas_nuevas", SISTEMA, 2),
    ];
    /// De qué se apunta el sitio, y cada cuántos.
    const SITUA: [(&str, u32, u64, u64); 3] = [("fallos_cache", PROCESADOR, 3, 1000), ("saltos_mal_previstos", PROCESADOR, 5, 1000), ("paginas_nuevas", SISTEMA, 2, 1)];

    fn abre(p: &Pide, pid: u32, cpu: i32) -> Result<OwnedFd> {
        const CERRAR_AL_EJECUTAR: u64 = 8;
        // SAFETY: `Pide` empieza como `perf_event_attr` y dice cuánto mide.
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, p as *const Pide, pid as libc::pid_t, cpu, -1, CERRAR_AL_EJECUTAR) };
        if fd < 0 {
            return Err(Error::last_os_error());
        }
        // SAFETY: es nuestro y nadie más lo cierra.
        Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) })
    }

    /// Las muestras de un contador en un núcleo: una página de datos y el anillo.
    struct Anillo {
        que: usize,
        _fd: OwnedFd,
        base: *mut u8,
        pagina: usize,
    }

    const PAGINAS: usize = 16;

    impl Anillo {
        fn nuevo(que: usize, fd: OwnedFd) -> Option<Self> {
            // SAFETY: solo pregunta un número.
            let pagina = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            // SAFETY: es lo que pide `perf_event_open`: una página más una potencia de dos.
            let base = unsafe { libc::mmap(std::ptr::null_mut(), (1 + PAGINAS) * pagina, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd.as_raw_fd(), 0) };
            (base != libc::MAP_FAILED).then_some(Self { que, _fd: fd, base: base.cast(), pagina })
        }

        /// Lo que haya, y se deja sitio para lo siguiente.
        fn vacia(&self) -> Vec<Dato> {
            // SAFETY: `data_head` y `data_tail` están en 1024 y 1032 de la primera página, que sigue proyectada.
            let (cabeza, cola) = unsafe { (AtomicU64::from_ptr(self.base.add(1024).cast()), AtomicU64::from_ptr(self.base.add(1032).cast())) };
            let hasta = cabeza.load(Acquire);
            // SAFETY: el núcleo no escribe entre la cola y la cabeza hasta que se mueve la cola.
            let v = lee_anillo(unsafe { std::slice::from_raw_parts(self.base.add(self.pagina), PAGINAS * self.pagina) }, hasta, cola.load(Acquire));
            cola.store(hasta, Release);
            v
        }
    }

    impl Drop for Anillo {
        fn drop(&mut self) {
            // SAFETY: es lo que se proyectó en `nuevo`.
            unsafe { libc::munmap(self.base.cast(), (1 + PAGINAS) * self.pagina) };
        }
    }

    /// Ejecuta el programa hasta el final y da sus contadores.
    pub fn pmu(o: &Orden, situar: bool) -> Result<(String, J)> {
        let mut c = o.limpia()?;
        c.stderr(Stdio::null()).stdout(match &o.salida {
            Some(r) => Stdio::from(fs::File::create(r)?),
            None => Stdio::null(),
        });
        // El hijo dice quién es y espera antes de `exec`; `spawn` no vuelve hasta que lo haga, así que va en otro hilo.
        let (mut quien, dice) = std::io::pipe()?;
        let (espera, mut sigue) = std::io::pipe()?;
        let (dice_fd, espera_fd) = (dice.as_raw_fd(), espera.as_raw_fd());
        // SAFETY: `getpid`, `write` y `read` se pueden llamar entre `fork` y `exec`.
        unsafe {
            c.pre_exec(move || {
                let yo = libc::getpid();
                let mut b = 0u8;
                if libc::write(dice_fd, (&raw const yo).cast(), 4) != 4 || libc::read(espera_fd, (&raw mut b).cast(), 1) != 1 {
                    return Err(Error::other("quien mide ha acabado"));
                }
                Ok(())
            });
        }
        let lanza = std::thread::spawn(move || {
            let r = c.spawn();
            // Si no ha arrancado, esto despierta a quien espera su número.
            drop((dice, espera));
            r
        });
        let mut b = [0u8; 4];
        let hay = quien.read_exact(&mut b).is_ok();
        let pid = u32::from_ne_bytes(b);
        let (mut contadores, mut anillos, mut negado, mut no_tiene) = (vec![], vec![], false, false);
        if hay {
            let mut pide = |p: Pide, cpu: i32| match abre(&p, pid, cpu) {
                Ok(fd) => Some(fd),
                Err(e) => {
                    match e.raw_os_error() {
                        Some(libc::EACCES | libc::EPERM) => negado = true,
                        Some(libc::ENOENT | libc::EOPNOTSUPP | libc::ENODEV) if cpu < 0 => no_tiene = true,
                        _ => {}
                    }
                    None
                }
            };
            let largo = size_of::<Pide>() as u32;
            for (nombre, tipo, config) in CUENTA {
                // Con cuánto tiempo ha estado contando: si no caben todos a la vez, el núcleo los turna.
                contadores.extend(pide(Pide { tipo, largo, config, lee: 3, como: COMO, ..Pide::default() }, -1).map(|fd| (nombre, fd)));
            }
            // SAFETY: solo pregunta un número.
            let nucleos = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as i32;
            for (que, (_, tipo, config, periodo)) in SITUA.into_iter().enumerate().filter(|_| situar) {
                for cpu in 0..nucleos {
                    // Uno por núcleo: con los hijos, el sistema no deja proyectar uno para todos.
                    let fd = pide(Pide { tipo, largo, config, periodo, muestra: 3, como: COMO | CON_CARGAS, ..Pide::default() }, cpu);
                    anillos.extend(fd.and_then(|fd| Anillo::nuevo(que, fd)));
                }
            }
            let _ = sigue.write_all(&[1]);
        }
        let mut hijo = lanza.join().map_err(|_| Error::other("no se ha podido lanzar"))?.map_err(|e| Error::other(format!("no se puede ejecutar {}: {e}", o.programa.display())))?;

        let mut donde: HashMap<(u32, u64), [u64; 3]> = HashMap::new();
        let mut cargas: BTreeMap<u32, Vec<Mapa>> = BTreeMap::new();
        let mut perdidas = 0;
        let mut recoge = || {
            for a in &anillos {
                for d in a.vacia() {
                    match d {
                        Dato::Muestra(pc, pid) => donde.entry((pid, pc)).or_default()[a.que] += 1,
                        // Los avisos llegan por todos los contadores.
                        Dato::Carga(pid, m) => {
                            let v = cargas.entry(pid).or_default();
                            if !v.contains(&m) {
                                v.push(m);
                            }
                        }
                        Dato::Perdidas(n) => perdidas += n,
                    }
                }
            }
        };
        let fin = loop {
            recoge();
            if let Some(f) = hijo.try_wait()? {
                recoge();
                break f;
            }
            std::thread::sleep(Duration::from_millis(2));
        };

        let mut valores = BTreeMap::new();
        let mut turnado: f64 = 1.0;
        for (nombre, fd) in contadores {
            let mut b = [0u8; 24];
            if fs::File::from(fd).read(&mut b).is_ok_and(|n| n == 24) {
                let [valor, pedido, contado] = [0, 8, 16].map(|a| u64::from_ne_bytes(b[a..a + 8].try_into().expect("son ocho")) as f64);
                if contado > 0.0 {
                    valores.insert(nombre, valor * pedido / contado);
                    turnado = turnado.min(contado / pedido);
                }
            }
        }
        let motivo = if negado {
            Some("El sistema no deja leer los contadores: hace falta kernel.perf_event_paranoid en 2 o menos, y en un contenedor el permiso CAP_PERFMON.")
        } else if no_tiene || !valores.contains_key("ciclos") {
            Some("Esta máquina no enseña los contadores del procesador, como pasa en muchas virtuales: no hay ciclos, fallos de caché ni saltos.")
        } else {
            None
        };
        let acaba = fin.code().map_or_else(|| format!("señal {}", fin.signal().unwrap_or(0)), |c| format!("código {c}"));
        let mut s = format!("CONTADORES DEL PROCESADOR (el programa ha acabado con {acaba})\n");
        if let Some(m) = motivo {
            let _ = writeln!(s, "  {m}");
        }
        for (k, v) in &valores {
            let _ = writeln!(s, "  {k:<22} {v:.0}");
        }
        if turnado < 0.99 {
            let _ = writeln!(s, "  No caben todos a la vez: alguno ha contado el {} % del tiempo y el total es una estimación.", n(100.0 * turnado, 0));
        }
        let entre = |a: &str, b: &str| Some(valores.get(a)? / valores.get(b).filter(|b| **b > 0.0)?);
        let (ipc, cache, saltos) = (entre("instrucciones", "ciclos"), entre("fallos_cache", "accesos_cache").map(|x| 100.0 * x), entre("saltos_mal_previstos", "saltos").map(|x| 100.0 * x));
        for (que, v, u) in [("Instrucciones por ciclo", ipc, ""), ("Fallos de caché", cache, " %"), ("Saltos mal previstos", saltos, " %")] {
            if let Some(v) = v {
                let _ = writeln!(s, "  {que}: {}{u}", n(v, 2));
            }
        }

        // Por línea; lo que no la tiene, por función.
        let mut bins = BTreeMap::new();
        let mut sitios: BTreeMap<Lugar, [u64; 3]> = BTreeMap::new();
        for ((pid, pc), k) in donde {
            let e = sitios.entry(lugar(cargas.get(&pid).map_or(&[], Vec::as_slice), &mut bins, pc)).or_default();
            (0..3).for_each(|i| e[i] += k[i]);
        }
        let mut sitios: Vec<_> = sitios.into_iter().collect();
        let total = sitios.iter().fold([0; 3], |t, x| [0, 1, 2].map(|i| t[i] + x.1[i]));
        // Cada clase pesa lo mismo: una muestra son mil fallos de caché, pero una sola página.
        let peso = |k: &[u64; 3]| (0..3).map(|i| 1_000_000 * k[i] / total[i].max(1)).max().unwrap_or(0);
        sitios.sort_by_key(|x| std::cmp::Reverse(peso(&x.1)));
        sitios.truncate(20);
        let mut lista = vec![];
        if !sitios.is_empty() {
            let _ = writeln!(s, "\nDÓNDE (porcentaje de cada cosa)\n  {:>8} {:>8} {:>8}", "caché", "saltos", "páginas");
            for ((funcion, fichero, linea), k) in &sitios {
                let p = [0, 1, 2].map(|i| 100.0 * k[i] as f64 / total[i].max(1) as f64);
                let d = fichero.as_ref().zip(*linea).map_or(String::new(), |(f, l)| format!("{}:{l}", corto(f)));
                let _ = writeln!(s, "  {:>8} {:>8} {:>8}  {d:<28} {funcion}", n(p[0], 1), n(p[1], 1), n(p[2], 1));
                lista.push(obj! {"funcion": funcion.clone(), "fichero": fichero.clone(), "linea": *linea,
                    "fallos_cache_porcentaje": p[0], "saltos_mal_previstos_porcentaje": p[1], "paginas_nuevas_porcentaje": p[2], "muestras": k.to_vec()});
            }
        }
        if perdidas > 0 {
            let _ = writeln!(s, "  Se han perdido {perdidas} muestras: llegaban más deprisa de lo que se leían.");
        }
        Ok((s, obj! {
            "disponible": motivo.is_none(), "motivo": motivo, "codigo": fin.code(), "senal": fin.signal(), "instrucciones_por_ciclo": ipc,
            "fallos_cache_porcentaje": cache, "saltos_mal_previstos_porcentaje": saltos, "ha_contado_porcentaje": 100.0 * turnado,
            "contadores": J::Obj(valores.into_iter().map(|(k, v)| (k.to_string(), J::Num(v))).collect()),
            "sitios": J::Lista(lista), "muestras_perdidas": perdidas,
        }))
    }

    /// Dónde está un hilo ahora mismo: su instrucción y las de quienes lo han llamado. Lo para unos microsegundos.
    fn pila(tid: libc::pid_t) -> Result<Vec<u64>> {
        // SAFETY: con `PTRACE_SEIZE` solo se leen los registros y la memoria, y se suelta siempre.
        unsafe {
            if libc::ptrace(libc::PTRACE_SEIZE, tid, 0usize, 0usize) != 0 {
                return Err(Error::last_os_error());
            }
            let mut v = vec![];
            let mut st = 0;
            if libc::ptrace(libc::PTRACE_INTERRUPT, tid, 0usize, 0usize) == 0 && libc::waitpid(tid, &mut st, libc::__WALL) == tid && libc::WIFSTOPPED(st) {
                let mut r = [0u64; 40];
                let mut iov = libc::iovec { iov_base: r.as_mut_ptr().cast(), iov_len: size_of_val(&r) };
                if libc::ptrace(libc::PTRACE_GETREGSET, tid, 1usize, &raw mut iov) == 0 {
                    // El contador de programa y el puntero de marco en `user_regs_struct`.
                    let (pc, mut marco) = if cfg!(target_arch = "x86_64") { (r[16], r[4]) } else { (r[32], r[29]) };
                    // En ARM, los bits altos de una vuelta pueden ser su firma.
                    let limpia = |a: u64| if cfg!(target_arch = "aarch64") { a & 0xffff_ffff_ffff } else { a };
                    v.push(pc);
                    while v.len() < 16 && marco >= 4096 && marco & 7 == 0 {
                        let mut m = [0u64; 2];
                        let (aqui, alli) = (libc::iovec { iov_base: m.as_mut_ptr().cast(), iov_len: 16 }, libc::iovec { iov_base: marco as *mut _, iov_len: 16 });
                        if libc::process_vm_readv(tid, &aqui, 1, &alli, 1, 0) != 16 || m[1] < 4096 {
                            break;
                        }
                        // La vuelta cae después de la llamada.
                        v.push(limpia(m[1]) - 1);
                        if m[0] <= marco {
                            break;
                        }
                        marco = m[0];
                    }
                }
            }
            libc::ptrace(libc::PTRACE_DETACH, tid, 0usize, 0usize);
            Ok(v)
        }
    }

    /// Mira unos segundos un programa que ya está en marcha.
    pub fn proceso(pid: u32, segundos: f64) -> Result<(String, J)> {
        let dir = Path::new("/proc").join(pid.to_string());
        let lee = |p: &Path, f: &str| fs::read_to_string(p.join(f)).unwrap_or_default().trim().to_string();
        if !dir.exists() {
            return Err(Error::other(format!("no hay ningún proceso {pid}")));
        }
        let nombre = lee(&dir, "comm");
        let mut bins = BTreeMap::new();
        let mut hilos: BTreeMap<u32, (String, String, u64, Vec<String>)> = BTreeMap::new();
        let mut calientes: BTreeMap<Lugar, u64> = BTreeMap::new();
        let mut negado = None;
        let vueltas = (segundos.clamp(0.1, 10.0) * 20.0) as u64;
        let mut hechas = 0;
        for _ in 0..vueltas {
            let Ok(tareas) = fs::read_dir(dir.join("task")) else { break };
            hechas += 1;
            let mapas = mapas(&lee(&dir, "maps"));
            for t in tareas.flatten() {
                let Ok(tid) = t.file_name().to_string_lossy().parse::<u32>() else { continue };
                let estado = lee(&t.path(), "status").lines().find_map(|l| l.strip_prefix("State:")).unwrap_or("").trim().to_string();
                let corre = estado.starts_with('R');
                let h = hilos.entry(tid).or_default();
                (h.0, h.1) = (estado, if corre { String::new() } else { lee(&t.path(), "wchan") });
                h.2 += u64::from(corre);
                if negado.is_some() {
                    continue;
                }
                match pila(tid as i32) {
                    Ok(v) => {
                        let v: Vec<Lugar> = v.into_iter().map(|pc| lugar(&mapas, &mut bins, pc)).collect();
                        if let Some(p) = v.first().filter(|_| corre) {
                            *calientes.entry(p.clone()).or_default() += 1;
                        }
                        h.3 = v.into_iter().map(|(f, fich, l)| fich.zip(l).map_or(f.clone(), |(x, l)| format!("{f} ({}:{l})", corto(&x)))).collect();
                    }
                    // El hilo puede haber acabado entre medias.
                    Err(e) if e.raw_os_error() == Some(libc::EPERM) => negado = Some("El sistema no deja mirar las pilas de otro proceso: hace falta ser su dueño y kernel.yama.ptrace_scope en 0, y en un contenedor el permiso CAP_SYS_PTRACE."),
                    Err(_) => {}
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let memoria = lee(&dir, "status").lines().find_map(|l| l.strip_prefix("VmRSS:")?.split_whitespace().next()?.parse::<u64>().ok()).unwrap_or(0) * 1024;
        let mut s = format!("PROCESO {pid} ({nombre}), {} de memoria, mirado {hechas} veces\n", bytes(memoria as f64));
        if let Some(m) = negado {
            let _ = writeln!(s, "  {m}");
        }
        let mut lista = vec![];
        for (tid, (estado, espera, corre, pila)) in &hilos {
            let espera = Some(espera.as_str()).filter(|e| !e.is_empty() && *e != "0");
            let p = 100.0 * *corre as f64 / hechas.max(1) as f64;
            let _ = writeln!(s, "  hilo {tid}: {estado}{}, calculando el {} % de las veces{}", espera.map_or(String::new(), |e| format!(" en {e}")), n(p, 0), if pila.is_empty() { String::new() } else { format!(". {}", pila.iter().take(4).cloned().collect::<Vec<_>>().join(" ← ")) });
            lista.push(obj! {"hilo": *tid, "estado": estado.clone(), "espera": espera, "calcula_porcentaje": p, "pila": pila.clone()});
        }
        let mut calientes: Vec<_> = calientes.into_iter().collect();
        calientes.sort_by_key(|c| std::cmp::Reverse(c.1));
        let total: u64 = calientes.iter().map(|c| c.1).sum();
        calientes.truncate(12);
        let mut sitios = vec![];
        if total > 0 {
            s.push_str("\nDÓNDE CALCULA\n");
        }
        for ((f, fichero, linea), k) in calientes {
            let p = 100.0 * k as f64 / total as f64;
            let d = fichero.as_ref().zip(linea).map_or(String::new(), |(f, l)| format!("{}:{l}", corto(f)));
            let _ = writeln!(s, "  {:>5} %  {d:<28} {f}", n(p, 1));
            sitios.push(obj! {"funcion": f, "fichero": fichero, "linea": linea, "porcentaje": p, "muestras": k});
        }
        Ok((s, obj! {"pid": pid, "nombre": nombre, "memoria_bytes": memoria, "miradas": hechas, "falta": negado, "hilos": lista, "sitios": sitios}))
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    #[test]
    fn mapas_de_proc() {
        let t = "\
55aa00000000-55aa00001000 r--p 00000000 08:01 12 /tmp/un programa
55aa00001000-55aa00005000 r-xp 00001000 08:01 12 /tmp/un programa
7fff00000000-7fff00002000 r-xp 00000000 00:00 0 [vdso]
7f0000000000-7f0000002000 rwxp 00000000 00:00 0
7f1234000000-7f1234020000 r-xp 00020000 08:01 34 /usr/lib/libfoo.so
";
        let v = mapas(t);
        assert_eq!(v.len(), 2, "{v:?}");
        assert_eq!(v[0], Mapa { inicio: 0x55aa_0000_1000, fin: 0x55aa_0000_5000, desplazamiento: 0x1000, ruta: "/tmp/un programa".into() });
        assert_eq!(v[1].ruta, "/usr/lib/libfoo.so");
    }

    #[test]
    fn el_anillo_da_la_vuelta() {
        let mut anillo = vec![0u8; 128];
        let mut pon = |o: u64, tipo: u32, datos: &[u8]| {
            let mut r = tipo.to_le_bytes().to_vec();
            r.extend([0, 0]);
            r.extend((8 + datos.len() as u16).to_le_bytes());
            r.extend(datos);
            for (k, b) in r.iter().enumerate() {
                anillo[(o as usize + k) % 128] = *b;
            }
            o + r.len() as u64
        };
        let muestra = |pc: u64, pid: u32| [pc.to_le_bytes().as_slice(), &pid.to_le_bytes(), &pid.to_le_bytes()].concat();
        let carga = [&7u32.to_le_bytes()[..], &7u32.to_le_bytes(), &0x4000u64.to_le_bytes(), &0x1000u64.to_le_bytes(), &0x200u64.to_le_bytes(), b"/a.so\0\0\0"].concat();
        // Empieza cerca del final: el segundo da la vuelta.
        let a = pon(228, 9, &muestra(0x1234, 7));
        let b = pon(a, 1, &carga);
        let c = pon(b, 5, &[0; 8]);
        let d = pon(c, 2, &[1u64.to_le_bytes(), 3u64.to_le_bytes()].concat());
        let v = lee_anillo(&anillo, d, 228);
        assert_eq!(v, vec![Dato::Muestra(0x1234, 7), Dato::Carga(7, Mapa { inicio: 0x4000, fin: 0x5000, desplazamiento: 0x200, ruta: "/a.so".into() }), Dato::Perdidas(3)]);
        // Uno a medias no se lee.
        assert_eq!(lee_anillo(&anillo, a - 1, 228), vec![]);
    }
}
