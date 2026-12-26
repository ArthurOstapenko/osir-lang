//! El equipo en este momento: qué núcleos tiene, cómo de ocupados están, memoria, temperatura,
//! GPU y qué otros programas compiten.
use super::json::{J, obj};
use super::vista::bytes;
use std::collections::{BTreeMap, BTreeSet};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct Tipo {
    pub nombre: String,
    pub nucleos: usize,
    /// Caché de datos de primer nivel y de segundo, en bytes.
    pub l1: u64,
    pub l2: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Equipo {
    pub cpu: String,
    pub sistema: String,
    pub tipos: Vec<Tipo>,
    /// De 0 a 1, y el tipo de núcleo si se sabe.
    pub ocupacion: Vec<(f64, Option<usize>)>,
    pub carga: f64,
    pub memoria: u64,
    pub libre: u64,
    pub en_disco: u64,
    pub apuro: bool,
    /// Sin nada si va a su ritmo normal.
    pub freno: Option<String>,
    pub gpu: Vec<String>,
    pub usan_gpu: Vec<Uso>,
    pub instrucciones: Vec<String>,
    pub otros: Vec<(u32, f64, String)>,
}

fn salida(orden: &str, args: &[&str]) -> String {
    Command::new(orden).args(args).stdin(Stdio::null()).stderr(Stdio::null()).output().map_or(String::new(), |o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// Los que más CPU gastan ahora, sin contar `propio`.
fn otros(propio: Option<u32>) -> Vec<(u32, f64, String)> {
    let args: &[&str] = if cfg!(target_os = "macos") { &["-Aceo", "pid=,pcpu=,comm=", "-r"] } else { &["-eo", "pid=,pcpu=,comm=", "--sort=-pcpu"] };
    let yo = std::process::id();
    salida("ps", args)
        .lines()
        .filter_map(|l| {
            let l = l.trim();
            let (pid, resto) = l.split_once(' ')?;
            let (cpu, nombre) = resto.trim_start().split_once(' ')?;
            Some((pid.parse().ok()?, cpu.replace(',', ".").parse().ok()?, nombre.trim().to_string()))
        })
        .filter(|(pid, cpu, nombre): &(u32, f64, String)| *cpu >= 15.0 && Some(*pid) != propio && *pid != yo && nombre != "ps")
        .take(4)
        .collect()
}

/// Un programa que usa la GPU: su número, qué parte del tiempo la tiene trabajando, de 0 a 1, y su nombre.
pub type Uso = (u32, f64, String);

/// Lo que lleva gastado cada programa en la GPU, en nanosegundos. El sistema lo cuenta sin ser administrador.
fn gasto_gpu(ioreg: &str) -> BTreeMap<u32, (u64, String)> {
    let mut m: BTreeMap<u32, (u64, String)> = BTreeMap::new();
    // Cada conexión de un programa con la GPU es un bloque, con sus colas en una línea y de quién es en otra.
    for bloque in ioreg.split("+-o ") {
        let Some((pid, nombre)) = bloque.split("\"IOUserClientCreator\" = \"pid ").nth(1).and_then(|r| r.split('"').next()).and_then(|r| r.split_once(", ")) else { continue };
        let Ok(pid) = pid.parse() else { continue };
        let ns = bloque.split("\"accumulatedGPUTime\"=").skip(1).filter_map(|r| r.split(|c: char| !c.is_ascii_digit()).next()?.parse::<u64>().ok()).sum::<u64>();
        m.entry(pid).or_insert_with(|| (0, nombre.to_string())).0 += ns;
    }
    m
}

/// `raices` y todos los programas que han arrancado, según la lista de `ps` (cada uno con el que lo arrancó).
fn con_hijos(raices: &[u32], ps: &str) -> BTreeSet<u32> {
    let padres: Vec<(u32, u32)> = ps.lines().filter_map(|l| l.trim().split_once(' ').and_then(|(a, b)| Some((a.parse().ok()?, b.trim().parse().ok()?)))).collect();
    let mut v: BTreeSet<u32> = raices.iter().copied().collect();
    loop {
        let n = v.len();
        v.extend(padres.iter().filter(|p| v.contains(&p.1)).map(|p| p.0).collect::<Vec<_>>());
        if v.len() == n {
            return v;
        }
    }
}

/// Qué programas ajenos usan la GPU mientras se mide. Solo se sabe en un Mac.
pub struct Ajenos {
    antes: BTreeMap<u32, (u64, String)>,
    suma: BTreeMap<u32, (u64, String)>,
    desde: Instant,
}

impl Ajenos {
    fn gasto() -> BTreeMap<u32, (u64, String)> {
        if cfg!(target_os = "macos") { gasto_gpu(&salida("ioreg", &["-rc", "AGXDeviceUserClient", "-w0"])) } else { BTreeMap::new() }
    }

    pub fn disponible(&self) -> bool {
        !self.antes.is_empty()
    }

    pub fn empieza() -> Self {
        Self { antes: Self::gasto(), suma: BTreeMap::new(), desde: Instant::now() }
    }

    #[cfg(test)]
    pub fn con(pid: u32, nombre: &str) -> Self {
        Self { suma: BTreeMap::from([(pid, (u64::MAX / 2, nombre.into()))]), ..Self::empieza() }
    }

    /// Suma lo gastado desde la última mirada por quien no es de `nuestros` ni lo han arrancado ellos.
    pub fn mira(&mut self, nuestros: &[u32]) {
        let ahora = Self::gasto();
        if ahora.is_empty() {
            self.antes.clear();
        } else {
            self.suma_a(ahora, &con_hijos(nuestros, &salida("ps", &["-Axo", "pid=,ppid="])));
        }
    }

    fn suma_a(&mut self, ahora: BTreeMap<u32, (u64, String)>, nuestros: &BTreeSet<u32>) {
        for (pid, (ns, nombre)) in ahora.iter().filter(|x| !nuestros.contains(x.0)) {
            // Si cierra una de sus conexiones, su cuenta baja.
            let mas = ns.saturating_sub(self.antes.get(pid).map_or(0, |x| x.0));
            self.suma.entry(*pid).or_insert_with(|| (0, nombre.clone())).0 += mas;
        }
        self.antes = ahora;
    }

    /// Los que la han usado al menos el 1 % del tiempo, primero el que más.
    pub fn acaba(&self) -> Vec<Uso> {
        self.en(self.desde.elapsed())
    }

    fn en(&self, rato: Duration) -> Vec<Uso> {
        let mut v: Vec<Uso> = self.suma.iter().map(|(pid, (ns, nombre))| (*pid, (*ns as f64 / rato.as_nanos().max(1) as f64).min(1.0), nombre.clone())).filter(|x| x.1 >= 0.01).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}

/// Entre todos, de 0 a 1. A la vez no pueden pasar de todo el tiempo, pero el sistema cuenta el de cada uno aparte.
pub fn parte_gpu(v: &[Uso]) -> f64 {
    v.iter().map(|x| x.1).sum::<f64>().min(1.0)
}

pub fn nombres_gpu(v: &[Uso]) -> String {
    v.iter().take(3).map(|(pid, x, n)| format!("{n} ({pid}) {:.0} %", 100.0 * x)).collect::<Vec<_>>().join(", ")
}

/// Un aviso si la usan lo bastante para que se note.
pub fn aviso_gpu(v: &[Uso]) -> Option<String> {
    (parte_gpu(v) >= 0.05).then(|| format!("Otros programas usan la GPU el {:.0} % del tiempo: {}. Los tiempos de la GPU salen peores y cambian más de una vez a otra: repítelo sin ellos.", 100.0 * parte_gpu(v), nombres_gpu(v)))
}

pub fn json_gpu(v: &[Uso]) -> J {
    J::Lista(v.iter().map(|(p, x, n)| obj! {"pid": *p, "gpu_porcentaje": (x * 1000.0).round() / 10.0, "nombre": n.clone()}).collect())
}

/// El nombre del procesador. Solo lo usa lo que cuenta la GPU en un Mac.
#[cfg(target_os = "macos")]
pub fn chip() -> String {
    Equipo::fijo().cpu
}

/// La memoria usada y la total de la tarjeta de NVIDIA, en bytes. En un Mac es la del equipo.
pub fn memoria_gpu() -> Option<(u64, u64)> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let s = salida("nvidia-smi", &["--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]);
    let (a, b) = s.lines().next()?.split_once(',')?;
    Some((a.trim().parse::<u64>().ok()? << 20, b.trim().parse::<u64>().ok()? << 20))
}

impl Equipo {
    /// Lo que se puede ocupar sin pasar nada a disco, en bytes. 0 si no se sabe.
    pub fn memoria_disponible() -> u64 {
        if cfg!(target_os = "macos") {
            // `libre` no cuenta lo que el sistema soltaría: la presión sí.
            let s = salida("memory_pressure", &["-Q"]);
            let parte: u64 = s.split("percentage:").nth(1).and_then(|p| p.trim().trim_end_matches('%').parse().ok()).unwrap_or(0);
            return Self::fijo().memoria / 100 * parte;
        }
        Self::fijo().libre
    }

    /// Tarda lo que `espera`: la ocupación se mide entre dos miradas.
    pub fn mirar(propio: Option<u32>, espera: Duration) -> Self {
        let mut e = Self::fijo();
        let antes = tics();
        let mut ajenos = Ajenos::empieza();
        std::thread::scope(|s| {
            let otros = s.spawn(|| otros(propio));
            let gpu = s.spawn(gpu);
            std::thread::sleep(espera);
            e.otros = otros.join().unwrap_or_default();
            e.gpu = gpu.join().unwrap_or_default();
        });
        ajenos.mira(&propio.into_iter().collect::<Vec<_>>());
        e.usan_gpu = ajenos.acaba();
        let tipos = std::mem::take(&mut e.ocupacion);
        e.ocupacion = tics()
            .iter()
            .zip(&antes)
            .enumerate()
            .map(|(i, (d, a))| {
                let (usado, todo) = (d.0.saturating_sub(a.0), d.1.saturating_sub(a.1));
                (usado as f64 / todo.max(1) as f64, tipos.get(i).and_then(|t| t.1))
            })
            .collect();
        e
    }

    pub fn nucleos(&self) -> usize {
        if self.ocupacion.is_empty() { self.tipos.iter().map(|t| t.nucleos).sum() } else { self.ocupacion.len() }
    }

    fn ocupados(&self) -> f64 {
        self.ocupacion.iter().map(|o| o.0).sum()
    }

    pub fn avisos(&self) -> Vec<String> {
        let mut v = vec![];
        let ajeno: f64 = self.otros.iter().map(|o| o.1 / 100.0).sum();
        if ajeno >= 0.2 * self.nucleos() as f64 {
            let nombres: Vec<String> = self.otros.iter().take(3).map(|(pid, cpu, n)| format!("{n} ({pid}) {cpu:.0} %")).collect();
            v.push(format!("Otros programas ocupan unos {ajeno:.0} de los {} núcleos: {}. Los tiempos de ahora no sirven para comparar con otro día.", self.nucleos(), nombres.join(", ")));
        }
        v.extend(aviso_gpu(&self.usan_gpu));
        if let Some(f) = &self.freno {
            v.push(format!("El procesador va frenado ({f}): los tiempos salen peores de lo normal."));
        }
        if self.apuro {
            v.push(format!("Falta memoria en el equipo ({} pasados a disco): puede haber parones que no son del programa.", bytes(self.en_disco as f64)));
        }
        v
    }

    fn por_tipo(&self) -> Vec<(String, f64, usize)> {
        let mut m: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
        for (o, t) in &self.ocupacion {
            let x = m.entry(t.unwrap_or(usize::MAX)).or_default();
            x.0 += o;
            x.1 += 1;
        }
        m.into_iter().map(|(t, (o, n))| (self.tipos.get(t).map_or("núcleos".into(), |t| t.nombre.clone()), o, n)).collect()
    }

    pub fn texto(&self) -> String {
        let tipos: Vec<String> = self.tipos.iter().map(|t| format!("{} {} (L1 {} KB, L2 {})", t.nucleos, t.nombre, t.l1 >> 10, if t.l2 >> 20 > 0 { format!("{} MB", t.l2 >> 20) } else { format!("{} KB", t.l2 >> 10) })).collect();
        let mut s = format!("  {}, {}: {}; {} de memoria.\n", self.cpu, self.sistema, tipos.join(", "), bytes(self.memoria as f64));
        let uso: Vec<String> = self.por_tipo().into_iter().map(|(t, o, n)| format!("{o:.1} de {n} {t}").replace('.', ",")).collect();
        let barras: String = self.ocupacion.iter().map(|(o, _)| "▁▂▃▄▅▆▇█".chars().nth((o * 7.99) as usize).unwrap_or('█')).collect();
        s.push_str(&format!("  Ocupados ahora: {} {barras}. Carga {}. Libres {} de memoria.\n", uso.join(", "), format!("{:.1}", self.carga).replace('.', ","), bytes(self.libre as f64)));
        for g in &self.gpu {
            s.push_str(&format!("  GPU: {g}\n"));
        }
        if !self.usan_gpu.is_empty() {
            s.push_str(&format!("  La usan: {}\n", nombres_gpu(&self.usan_gpu)));
        }
        if !self.otros.is_empty() {
            let v: Vec<String> = self.otros.iter().map(|(pid, cpu, n)| format!("{n} ({pid}) {cpu:.0} %")).collect();
            s.push_str(&format!("  Otros programas: {}\n", v.join(", ")));
        }
        s
    }

    pub fn json(&self) -> J {
        obj! {
            "cpu": self.cpu.clone(), "sistema": self.sistema.clone(), "nucleos": self.nucleos(),
            "tipos": J::Lista(self.tipos.iter().map(|t| obj! {"nombre": t.nombre.clone(), "nucleos": t.nucleos, "l1_kb": t.l1 >> 10, "l2_kb": t.l2 >> 10}).collect()),
            "instrucciones": self.instrucciones.clone(),
            "ocupacion": J::Lista(self.ocupacion.iter().enumerate().map(|(i, (o, t))| obj! {
                "nucleo": i, "tipo": t.and_then(|t| self.tipos.get(t)).map(|t| t.nombre.clone()), "porcentaje": (o * 100.0).round()}).collect()),
            "nucleos_ocupados": self.ocupados(), "carga": self.carga,
            "memoria_mb": self.memoria / 1_000_000, "memoria_libre_mb": self.libre / 1_000_000, "memoria_en_disco_mb": self.en_disco / 1_000_000,
            "falta_memoria": self.apuro, "frenado": self.freno.clone(), "gpu": self.gpu.clone(), "usan_la_gpu": json_gpu(&self.usan_gpu),
            "otros_programas": J::Lista(self.otros.iter().map(|(p, c, n)| obj! {"pid": *p, "cpu_porcentaje": *c, "nombre": n.clone()}).collect()),
        }
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use std::ffi::CString;

    fn leer(nombre: &str, b: &mut [u8]) -> Option<usize> {
        let nombre = CString::new(nombre).ok()?;
        let mut n = b.len();
        // SAFETY: `b` tiene `n` bytes y `nombre` acaba en cero.
        let r = unsafe { libc::sysctlbyname(nombre.as_ptr(), b.as_mut_ptr().cast(), &mut n, std::ptr::null_mut(), 0) };
        (r == 0).then_some(n)
    }

    fn numero(nombre: &str) -> u64 {
        let mut b = [0u8; 8];
        leer(nombre, &mut b).map_or(0, |_| u64::from_le_bytes(b))
    }

    fn texto(nombre: &str) -> String {
        let mut b = [0u8; 256];
        let n = leer(nombre, &mut b).unwrap_or(0);
        String::from_utf8_lossy(&b[..n]).trim_end_matches('\0').to_string()
    }

    unsafe extern "C" {
        fn notify_register_check(nombre: *const libc::c_char, aviso: *mut libc::c_int) -> u32;
        fn notify_get_state(aviso: libc::c_int, estado: *mut u64) -> u32;
        fn notify_cancel(aviso: libc::c_int) -> u32;
    }

    fn freno() -> Option<String> {
        let (mut aviso, mut estado) = (0, 0u64);
        // SAFETY: los punteros son de variables nuestras y el aviso se cancela aquí mismo.
        unsafe {
            if notify_register_check(c"com.apple.system.thermalpressurelevel".as_ptr(), &mut aviso) != 0 {
                return None;
            }
            notify_get_state(aviso, &mut estado);
            notify_cancel(aviso);
        }
        let nivel = ["", "algo caliente", "caliente", "muy caliente", "a punto de pararse por calor"].get(estado as usize)?;
        (estado > 0).then(|| nivel.to_string())
    }

    pub fn tics() -> Vec<(u64, u64)> {
        let (mut n, mut info, mut cuantos) = (0, std::ptr::null_mut(), 0);
        // SAFETY: `info` lo reserva el sistema, con `n` entradas, y se devuelve al acabar.
        unsafe {
            #[allow(deprecated)]
            let (yo, tarea) = (libc::mach_host_self(), libc::mach_task_self());
            if libc::host_processor_info(yo, libc::PROCESSOR_CPU_LOAD_INFO, &mut n, &mut info, &mut cuantos) != 0 {
                return vec![];
            }
            let v = std::slice::from_raw_parts(info.cast::<[u32; 4]>(), n as usize).iter().map(|t| (u64::from(t[0]) + u64::from(t[1]) + u64::from(t[3]), t.iter().map(|&x| u64::from(x)).sum())).collect();
            libc::vm_deallocate(tarea, info as usize, cuantos as usize * 4);
            v
        }
    }

    pub fn gpu() -> Vec<String> {
        let s = salida("ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"]);
        let tras = |clave: &str| s.split(clave).nth(1).map(|r| r.trim_start_matches([' ', '=', '"']).chars().take_while(|c| !"\",}\n".contains(*c)).collect::<String>());
        let Some(uso) = tras("\"Device Utilization %\"") else { return vec![] };
        let memoria = tras("\"In use system memory\"").and_then(|m| m.parse::<f64>().ok()).map_or(String::new(), |m| format!(", {} de memoria en uso", bytes(m)));
        vec![format!("{} ({} núcleos) al {uso} %{memoria}", tras("\"model\"").unwrap_or_default(), tras("\"gpu-core-count\"").unwrap_or_default())]
    }

    impl Equipo {
        pub(super) fn fijo() -> Self {
            let tipos: Vec<Tipo> = (0..numero("hw.nperflevels").max(1))
                .map(|k| {
                    let c = |que: &str| numero(&format!("hw.perflevel{k}.{que}"));
                    let nombre = match texto(&format!("hw.perflevel{k}.name")).as_str() {
                        "Performance" => "rápidos".into(),
                        "Efficiency" => "de bajo consumo".into(),
                        "" => "núcleos".into(),
                        otro => otro.to_string(),
                    };
                    let nucleos = if c("logicalcpu") > 0 { c("logicalcpu") } else { numero("hw.logicalcpu") };
                    Tipo { nombre, nucleos: nucleos as usize, l1: c("l1dcachesize"), l2: c("l2cachesize") }
                })
                .collect();
            // `cluster-type` va con su `logical-cpu-id`, en cualquier orden dentro de cada núcleo.
            let arbol = salida("ioreg", &["-p", "IODeviceTree", "-l"]);
            let (mut de, mut letra, mut id) = (BTreeMap::new(), None, None);
            for l in arbol.lines() {
                if l.contains("+-o ") {
                    (letra, id) = (None, None);
                } else if let Some(r) = l.split("\"cluster-type\" = <\"").nth(1) {
                    letra = r.chars().next();
                } else if let Some(r) = l.split("\"logical-cpu-id\" = ").nth(1) {
                    id = r.trim().parse::<usize>().ok();
                }
                if let (Some(c), Some(i)) = (letra, id) {
                    de.insert(i, usize::from(c == 'E'));
                }
            }
            let n = numero("hw.logicalcpu") as usize;
            let ocupacion = (0..n).map(|i| (0.0, if tipos.len() < 2 { Some(0) } else { de.get(&i).copied() })).collect();
            let mut carga = [0f64; 3];
            // SAFETY: `carga` tiene sitio para los tres valores.
            unsafe { libc::getloadavg(carga.as_mut_ptr(), 3) };
            let pagina = numero("hw.pagesize").max(4096);
            let paginas = |que: &str| numero(que) & 0xffff_ffff;
            let mut cambio = [0u8; 32];
            let _ = leer("vm.swapusage", &mut cambio);
            Equipo {
                cpu: texto("machdep.cpu.brand_string"),
                sistema: format!("macOS {}", texto("kern.osproductversion")),
                tipos,
                ocupacion,
                carga: carga[0],
                memoria: numero("hw.memsize"),
                libre: (paginas("vm.page_free_count") + paginas("vm.page_purgeable_count")) * pagina,
                en_disco: u64::from_le_bytes(cambio[16..24].try_into().expect("ocho bytes")),
                apuro: numero("kern.memorystatus_vm_pressure_level") & 0xffff_ffff >= 2,
                freno: freno(),
                instrucciones: ["DotProd", "FP16", "BF16", "I8MM", "SME", "SME2"].iter().filter(|x| numero(&format!("hw.optional.arm.FEAT_{x}")) & 0xffff_ffff == 1).map(|x| x.to_string()).collect(),
                ..Default::default()
            }
        }
    }
}
#[cfg(target_os = "macos")]
use mac::{gpu, tics};

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::fs;

    fn leer(ruta: &str) -> String {
        fs::read_to_string(ruta).unwrap_or_default().trim().to_string()
    }

    /// `32K`, `4M`, `4096 kB`.
    fn tamano(s: &str) -> u64 {
        let s = s.trim();
        let n: u64 = s.chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap_or(0);
        n << match s.trim_start_matches(|c: char| c.is_ascii_digit() || c == ' ').chars().next() {
            Some('K' | 'k') => 10,
            Some('M') => 20,
            _ => 0,
        }
    }

    pub fn tics() -> Vec<(u64, u64)> {
        leer("/proc/stat")
            .lines()
            .filter(|l| l.starts_with("cpu") && !l.starts_with("cpu "))
            .map(|l| {
                let v: Vec<u64> = l.split_whitespace().skip(1).take(8).map(|x| x.parse().unwrap_or(0)).collect();
                let todo: u64 = v.iter().sum();
                (todo - v.get(3).unwrap_or(&0) - v.get(4).unwrap_or(&0), todo)
            })
            .collect()
    }

    pub fn gpu() -> Vec<String> {
        salida("nvidia-smi", &["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"])
            .lines()
            .filter_map(|l| {
                let c: Vec<&str> = l.split(',').map(str::trim).collect();
                (c.len() == 6).then(|| format!("{} al {} %, {} de {} MiB, {} °C, {} MHz", c[0], c[1], c[2], c[3], c[4], c[5]))
            })
            .collect()
    }

    impl Equipo {
        pub(super) fn fijo() -> Self {
            let info = leer("/proc/cpuinfo");
            let campo = |k: &str| info.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_once(':')).map(|x| x.1.trim().to_string());
            let cpus: Vec<usize> = leer("/proc/stat").lines().filter_map(|l| l.strip_prefix("cpu")?.split(' ').next()?.parse().ok()).collect();
            // Un tipo por cada velocidad máxima y caché distintas.
            let mut tipos: Vec<((u64, u64), Tipo)> = vec![];
            let mut ocupacion = vec![];
            for &i in &cpus {
                let raiz = format!("/sys/devices/system/cpu/cpu{i}");
                let cache = |nivel: &str| {
                    (0..5).map(|k| format!("{raiz}/cache/index{k}")).find(|d| leer(&format!("{d}/level")) == nivel && leer(&format!("{d}/type")) != "Instruction").map_or(0, |d| tamano(&leer(&format!("{d}/size"))))
                };
                let l2 = cache("2");
                let clave = (leer(&format!("{raiz}/cpu_capacity")).parse().unwrap_or(0), l2);
                let t = tipos.iter().position(|t| t.0 == clave).unwrap_or_else(|| {
                    tipos.push((clave, Tipo { nombre: "núcleos".into(), nucleos: 0, l1: cache("1"), l2 }));
                    tipos.len() - 1
                });
                tipos[t].1.nucleos += 1;
                ocupacion.push((0.0, Some(t)));
            }
            if tipos.len() > 1 {
                for ((capacidad, l2), t) in &mut tipos {
                    t.nombre = if *capacidad > 0 { format!("núcleos de capacidad {capacidad}") } else { format!("núcleos con L2 de {} KB", *l2 >> 10) };
                }
            }
            let memoria = leer("/proc/meminfo");
            let mem = |k: &str| memoria.lines().find_map(|l| l.strip_prefix(k)).map_or(0, |r| tamano(r.trim_start_matches(':')));
            let (libre, total) = (mem("MemAvailable"), mem("MemTotal"));
            let marcas = campo("flags").or_else(|| campo("Features")).unwrap_or_default();
            let interesan = ["avx2", "fma", "avx512f", "avx512vnni", "avx512_vnni", "avx512_bf16", "avx_vnni", "amx_tile", "asimddp", "i8mm", "bf16", "sve", "sve2", "sme"];
            let (max, hoy) = ("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq");
            let khz = |r: &str| leer(r).parse::<f64>().unwrap_or(0.0);
            let freno = match leer("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").as_str() {
                "powersave" if leer("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver") != "intel_pstate" && !leer("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver").starts_with("amd") => Some("modo de ahorro".into()),
                _ if khz(hoy) > 0.0 && khz(hoy) < 0.95 * khz(max) => Some(format!("limitado a {:.1} GHz", khz(hoy) / 1e6)),
                _ => None,
            };
            Equipo {
                cpu: campo("model name").unwrap_or_else(|| std::env::consts::ARCH.into()),
                sistema: format!("Linux {}", leer("/proc/sys/kernel/osrelease")),
                tipos: tipos.into_iter().map(|t| t.1).collect(),
                ocupacion,
                carga: leer("/proc/loadavg").split(' ').next().and_then(|c| c.parse().ok()).unwrap_or(0.0),
                memoria: total,
                libre,
                en_disco: mem("SwapTotal").saturating_sub(mem("SwapFree")),
                apuro: libre < total / 20,
                freno,
                instrucciones: marcas.split_whitespace().filter(|m| interesan.contains(m)).map(str::to_string).collect(),
                ..Default::default()
            }
        }
    }
}
#[cfg(target_os = "linux")]
use linux::{gpu, tics};

#[test]
fn el_equipo_tiene_nucleos_y_memoria() {
    let e = Equipo::mirar(None, Duration::from_millis(120));
    assert!(!e.cpu.is_empty() && e.memoria > 1 << 28 && e.libre <= e.memoria);
    assert!(e.nucleos() > 0 && e.ocupacion.iter().all(|o| (0.0..=1.0).contains(&o.0)));
    assert_eq!(e.tipos.iter().map(|t| t.nucleos).sum::<usize>(), e.nucleos());
}

#[test]
fn se_sabe_quien_usa_la_gpu() {
    let bloque = |pid: u32, nombre: &str, ns: &[u64]| {
        let colas: Vec<String> = ns.iter().map(|x| format!("{{\"API\"=\"Metal\",\"lastSubmittedTime\"=65439,\"accumulatedGPUTime\"={x}}}")).collect();
        format!("+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x100000d00, active>\n    {{\n      \"AppUsage\" = ({})\n      \"IOUserClientCreator\" = \"pid {pid}, {nombre}\"\n    }}\n\n", colas.join(","))
    };
    let antes = bloque(7, "replayd", &[100, 50]) + &bloque(7, "replayd", &[]) + &bloque(8, "el de antes", &[900]) + &bloque(20, "el medido", &[0]);
    assert_eq!(gasto_gpu(&antes), BTreeMap::from([(7, (150, "replayd".into())), (8, (900, "el de antes".into())), (20, (0, "el medido".into()))]));
    // El 20 es el que se mide, y el 21 lo ha arrancado él. El 8 ha cerrado una conexión y el 9 es nuevo.
    let ahora = bloque(7, "replayd", &[100, 650]) + &bloque(8, "el de antes", &[100]) + &bloque(9, "otro", &[0, 200]) + &bloque(20, "el medido", &[700]) + &bloque(21, "su hijo", &[700]) + &bloque(5, "casi nada", &[5]);
    let nuestros = con_hijos(&[20], "    1     0\n   7   1\n  22 21\n   21   20\n");
    assert_eq!(nuestros, BTreeSet::from([20, 21, 22]));
    let mut a = Ajenos { antes: gasto_gpu(&antes), suma: BTreeMap::new(), desde: Instant::now() };
    a.suma_a(gasto_gpu(&ahora), &nuestros);
    a.suma_a(gasto_gpu(&bloque(7, "replayd", &[850])), &nuestros);
    let v = a.en(Duration::from_nanos(1000));
    assert_eq!(v, [(7, 0.7, "replayd".to_string()), (9, 0.2, "otro".to_string())]);
    // Lo que lanza un programa a la vez se cuenta entero cada vez: sale más tiempo del que ha pasado.
    assert_eq!(a.en(Duration::from_nanos(500))[0].1, 1.0);
    let dice = aviso_gpu(&v).unwrap();
    assert!(dice.contains("el 90 % del tiempo: replayd (7) 70 %, otro (9) 20 %."), "{dice}");
    assert_eq!((aviso_gpu(&v[..0]), aviso_gpu(&[(1, 0.04, String::new())]), parte_gpu(&[(1, 0.8, String::new()), (2, 0.9, String::new())])), (None, None, 1.0));
}
