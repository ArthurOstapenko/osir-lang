//! Qué frena a la GPU mientras trabaja: los vatios, la temperatura, la memoria, el propio cálculo o
//! el programa, que no le da trabajo a tiempo.
//!
//! En NVIDIA lo dice `nvidia-smi`, mirado cada décima de segundo. En un Mac, los contadores que el
//! sistema deja leer sin ser administrador (IOReport, los que usa `powermetrics`).
use super::equipo::{Ajenos, Uso, json_gpu, nombres_gpu, parte_gpu};
use super::json::{J, obj};
use super::vista::n;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::thread::JoinHandle;

/// Lo visto en un rato. De 0 a 1 las partes; nada en lo que no se sabe.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Limites {
    /// Qué parte del tiempo tenía algo que hacer. Lo demás se cuenta solo mientras lo tenía.
    pub activa: Option<f64>,
    pub vatios: Option<f64>,
    pub tope_vatios: Option<f64>,
    /// El reloj, frente al máximo. En un Mac, qué parte del tiempo va al máximo.
    pub ritmo: Option<f64>,
    /// Qué parte del tiempo se está leyendo o escribiendo en la memoria (NVIDIA).
    pub memoria: Option<f64>,
    pub gbs: Option<f64>,
    pub gbs_max: Option<f64>,
    pub grados: Option<f64>,
    /// Qué parte del tiempo baja el ritmo por los vatios y por la temperatura.
    pub baja_por_vatios: Option<f64>,
    pub baja_por_calor: Option<f64>,
    /// Los otros programas que la usaban a la vez. Solo se sabe en un Mac.
    pub otros: Vec<Uso>,
    pub de: &'static str,
}

/// Desde aquí, una de las causas manda.
const MANDA: f64 = 0.3;
const LLENA: f64 = 0.7;

fn porciento(x: f64) -> String {
    format!("{} %", n(100.0 * x, 0))
}

impl Limites {
    /// Cuánto de lo que puede dar la memoria se usa mientras la GPU trabaja.
    fn llena(&self) -> Option<f64> {
        self.memoria.or_else(|| Some(self.gbs? / self.gbs_max?))
    }

    /// Una clave para el agente y la frase.
    pub fn dice(&self) -> (&'static str, String) {
        let Some(activa) = self.activa else {
            return ("no_se_sabe", "No se sabe qué la frena: ni nvidia-smi ni el sistema dan datos de la GPU.".into());
        };
        let al_tope = self.vatios.zip(self.tope_vatios).is_some_and(|(v, t)| v >= 0.97 * t);
        let (clave, frase) = if parte_gpu(&self.otros) >= MANDA {
            ("otro_programa", format!("Otro programa: la GPU no es toda para este. La usan {}", nombres_gpu(&self.otros)))
        } else if activa < LLENA {
            ("programa", format!("El programa: la GPU está parada el {} del tiempo, sin nada que hacer", porciento(1.0 - activa)))
        } else if self.baja_por_vatios.is_some_and(|x| x >= MANDA) || al_tope {
            ("vatios", format!("Los vatios: la GPU baja el ritmo para no pasarse{}", self.baja_por_vatios.map_or(String::new(), |x| format!(", el {} del tiempo", porciento(x)))))
        } else if self.baja_por_calor.is_some_and(|x| x >= MANDA) {
            ("temperatura", format!("La temperatura: baja el ritmo el {} del tiempo para no calentarse más", porciento(self.baja_por_calor.unwrap_or(0.0))))
        } else if self.llena().is_some_and(|x| x >= LLENA) {
            ("memoria", "La memoria: la GPU pasa el rato leyéndola".into())
        } else if self.llena().is_some() {
            ("calculo", "El cálculo: ni los vatios ni la memoria llegan a su tope".into())
        } else {
            ("calculo_o_memoria", "El cálculo o la memoria: los vatios no son, y no se sabe cuánto da la memoria de esta GPU".into())
        };
        (clave, format!("{frase}. {}", self.datos()))
    }

    fn datos(&self) -> String {
        let mut v = vec![];
        if let Some(x) = self.activa {
            v.push(format!("ocupada el {}", porciento(x)));
        }
        if let Some(x) = self.vatios {
            v.push(format!("{} W{}", n(x, 1), self.tope_vatios.map_or(String::new(), |t| format!(" de {}", n(t, 0)))));
        }
        if let Some(x) = self.ritmo {
            v.push(if self.de == "metal" { format!("al ritmo máximo el {}", porciento(x)) } else { format!("reloj al {}", porciento(x)) });
        }
        if let Some(x) = self.memoria {
            v.push(format!("memoria en uso el {}", porciento(x)));
        }
        if let Some(x) = self.gbs {
            v.push(format!("{} GB/s{}", n(x, 0), self.gbs_max.map_or(String::new(), |t| format!(" de {}", n(t, 0)))));
        }
        if let Some(x) = self.grados {
            v.push(format!("{} °C", n(x, 0)));
        }
        let mut s = v.join(", ");
        if let Some(c) = s.get(..1) {
            s = c.to_uppercase() + &s[1..];
        }
        s + "."
    }

    /// Lo que en este equipo no se puede saber así.
    pub fn no_se_sabe(&self) -> Option<&'static str> {
        match self.de {
            "metal" => Some("En Metal, sin ser administrador, no se sabe cuántos vatios tiene de tope ni qué espera cada núcleo por dentro (aritmética, registros o caché): eso lo dan powermetrics e Instruments."),
            "nvidia" => Some("nvidia-smi dice qué parte del tiempo se usa la memoria, no cuántos GB/s."),
            _ => None,
        }
    }

    pub fn json(&self) -> J {
        let (clave, frase) = self.dice();
        obj! {
            "frena": clave, "dice": frase, "ocupada": self.activa, "vatios": self.vatios, "tope_vatios": self.tope_vatios, "ritmo": self.ritmo, "memoria_en_uso": self.memoria,
            "gb_s": self.gbs, "gb_s_max": self.gbs_max, "grados": self.grados, "baja_por_vatios": self.baja_por_vatios, "baja_por_temperatura": self.baja_por_calor,
            "otros_programas": json_gpu(&self.otros),
        }
    }
}

const CAMPOS: [&str; 7] = ["utilization.gpu", "power.draw", "power.limit", "clocks.sm", "clocks.max.sm", "utilization.memory", "temperature.gpu"];
/// Por qué baja el reloj. El segundo nombre es el de los controladores más nuevos.
const MOTIVOS: [&str; 2] = ["clocks_throttle_reasons.active", "clocks_event_reasons.active"];

type Fila = [Option<f64>; 8];

fn fila(l: &str) -> Option<Fila> {
    let v: Vec<Option<f64>> = l.split(',').map(str::trim).map(|c| c.strip_prefix("0x").map_or_else(|| c.parse().ok(), |h| u64::from_str_radix(h, 16).ok().map(|x| x as f64))).collect();
    v.try_into().ok()
}

fn media(v: impl Iterator<Item = f64>) -> Option<f64> {
    let (s, k) = v.fold((0.0, 0), |(s, k), x| (s + x, k + 1));
    (k > 0).then(|| s / k as f64)
}

/// Lo que cuentan las líneas de `nvidia-smi`.
fn de_nvidia(v: &[Fila]) -> Limites {
    // Mientras trabajaba. La potencia es la media del último segundo o menos, según la tarjeta.
    let con: Vec<&Fila> = v.iter().filter(|f| f[0].is_some_and(|u| u > 0.0)).collect();
    let de = |k: usize| media(con.iter().filter_map(|f| f[k]));
    let bits = |b: u64| media(con.iter().filter_map(|f| f[7]).map(|m| f64::from(u8::from(m as u64 & b != 0))));
    Limites {
        activa: media(v.iter().filter_map(|f| f[0])).map(|x| x / 100.0),
        vatios: de(1),
        tope_vatios: de(2),
        ritmo: media(con.iter().filter_map(|f| Some(f[3]? / f[4].filter(|m| *m > 0.0)?))),
        memoria: de(5).map(|x| x / 100.0),
        grados: de(6),
        // sw_power_cap y hw_power_brake; sw_thermal, hw_thermal.
        baja_por_vatios: bits(0x4 | 0x80),
        baja_por_calor: bits(0x20 | 0x40),
        de: "nvidia",
        ..Default::default()
    }
}

struct Nvidia {
    hijo: Child,
    lee: JoinHandle<Vec<Fila>>,
}

impl Nvidia {
    fn empieza() -> Option<Self> {
        // La primera que ve el programa, que es la que usa.
        let cual = std::env::var("CUDA_VISIBLE_DEVICES").ok().and_then(|v| v.split(',').next().map(|s| s.trim().to_string())).filter(|s| !s.is_empty()).unwrap_or("0".into());
        let orden = |motivo: &str| {
            let mut c = Command::new("nvidia-smi");
            c.args([&format!("--query-gpu={},{motivo}", CAMPOS.join(",")), "--format=csv,noheader,nounits", "-i", &cual]).stdin(Stdio::null()).stderr(Stdio::null());
            c
        };
        let motivo = MOTIVOS.iter().find(|m| orden(m).output().is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).lines().any(|l| fila(l).is_some())))?;
        let mut hijo = orden(motivo).args(["-lms", "100"]).stdout(Stdio::piped()).spawn().ok()?;
        let sale = hijo.stdout.take()?;
        Some(Self { hijo, lee: std::thread::spawn(move || BufReader::new(sale).lines().map_while(Result::ok).filter_map(|l| fila(&l)).collect()) })
    }

    fn acaba(mut self) -> Limites {
        let _ = self.hijo.kill();
        let _ = self.hijo.wait();
        de_nvidia(&self.lee.join().unwrap_or_default())
    }
}

/// Mira la GPU desde que se crea hasta que se le pregunta.
pub struct Vigia {
    /// Con una NVIDIA no se sabe.
    ajenos: Option<Ajenos>,
    nvidia: Option<Nvidia>,
    #[cfg(target_os = "macos")]
    apple: Option<apple::Cuentas>,
}

impl Vigia {
    pub fn empieza() -> Self {
        let nvidia = Nvidia::empieza();
        Self {
            ajenos: nvidia.is_none().then(Ajenos::empieza),
            #[cfg(target_os = "macos")]
            apple: if nvidia.is_some() { None } else { apple::Cuentas::empieza() },
            nvidia,
        }
    }

    /// `nuestros` es lo que se mide. Los demás que usen la GPU le quitan sitio.
    pub fn acaba(mut self, nuestros: &[u32]) -> Limites {
        let otros = self.ajenos.take().map_or(vec![], |mut a| {
            a.mira(nuestros);
            a.acaba()
        });
        Limites { otros, ..self.limites() }
    }

    fn limites(self) -> Limites {
        if let Some(x) = self.nvidia {
            return x.acaba();
        }
        #[cfg(target_os = "macos")]
        if let Some(a) = self.apple {
            return a.acaba();
        }
        Limites::default()
    }
}

#[cfg(target_os = "macos")]
mod apple {
    use super::Limites;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::time::Instant;

    type Cf = *const c_void;

    /// IOReport no sale en la documentación de Apple: si en otra versión no está, no se sabe y ya.
    struct Io {
        texto: unsafe extern "C" fn(Cf, *const c_char, u32) -> Cf,
        lee: unsafe extern "C" fn(Cf, *mut c_char, isize, u32) -> u8,
        valor: unsafe extern "C" fn(Cf, Cf) -> Cf,
        cuantos: unsafe extern "C" fn(Cf) -> isize,
        en: unsafe extern "C" fn(Cf, isize) -> Cf,
        suelta: unsafe extern "C" fn(Cf),
        canales: unsafe extern "C" fn(Cf, Cf, u64, u64, u64) -> Cf,
        suscribe: unsafe extern "C" fn(Cf, Cf, *mut Cf, u64, Cf) -> Cf,
        muestra: unsafe extern "C" fn(Cf, Cf, Cf) -> Cf,
        resta: unsafe extern "C" fn(Cf, Cf, Cf) -> Cf,
        nombre: unsafe extern "C" fn(Cf) -> Cf,
        unidad: unsafe extern "C" fn(Cf) -> Cf,
        entero: unsafe extern "C" fn(Cf, c_int) -> i64,
        estados: unsafe extern "C" fn(Cf) -> c_int,
        estado: unsafe extern "C" fn(Cf, c_int) -> Cf,
        rato: unsafe extern "C" fn(Cf, c_int) -> i64,
    }

    const UTF8: u32 = 0x0800_0100;

    /// SAFETY: `F` tiene que ser la firma de esa función en C.
    unsafe fn busca<F: Copy>(lib: *mut c_void, nombre: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
        // SAFETY: `lib` está abierta y un puntero a función mide lo que uno a datos.
        unsafe {
            let p = libc::dlsym(lib, nombre.as_ptr());
            (!p.is_null()).then(|| std::mem::transmute_copy(&p))
        }
    }

    impl Io {
        fn abre() -> Option<Self> {
            // SAFETY: las firmas son las de CoreFoundation y las que se conocen de IOReport.
            unsafe {
                let cf = libc::dlopen(c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation".as_ptr(), libc::RTLD_NOW);
                let io = libc::dlopen(c"/usr/lib/libIOReport.dylib".as_ptr(), libc::RTLD_NOW);
                if cf.is_null() || io.is_null() {
                    return None;
                }
                Some(Self {
                    texto: busca(cf, c"CFStringCreateWithCString")?,
                    lee: busca(cf, c"CFStringGetCString")?,
                    valor: busca(cf, c"CFDictionaryGetValue")?,
                    cuantos: busca(cf, c"CFArrayGetCount")?,
                    en: busca(cf, c"CFArrayGetValueAtIndex")?,
                    suelta: busca(cf, c"CFRelease")?,
                    canales: busca(io, c"IOReportCopyChannelsInGroup")?,
                    suscribe: busca(io, c"IOReportCreateSubscription")?,
                    muestra: busca(io, c"IOReportCreateSamples")?,
                    resta: busca(io, c"IOReportCreateSamplesDelta")?,
                    nombre: busca(io, c"IOReportChannelGetChannelName")?,
                    unidad: busca(io, c"IOReportChannelGetUnitLabel")?,
                    entero: busca(io, c"IOReportSimpleGetIntegerValue")?,
                    estados: busca(io, c"IOReportStateGetCount")?,
                    estado: busca(io, c"IOReportStateGetNameForIndex")?,
                    rato: busca(io, c"IOReportStateGetResidency")?,
                })
            }
        }

        fn pon(&self, s: &str) -> Cf {
            let c = CString::new(s).unwrap_or_default();
            // SAFETY: `c` vive hasta que vuelve y acaba en cero.
            unsafe { (self.texto)(std::ptr::null(), c.as_ptr(), UTF8) }
        }

        fn saca(&self, s: Cf) -> String {
            let mut b = [0 as c_char; 128];
            // SAFETY: `b` tiene ese tamaño y la función lo acaba en cero si dice que ha ido bien.
            unsafe { if s.is_null() || (self.lee)(s, b.as_mut_ptr(), b.len() as isize, UTF8) == 0 { String::new() } else { CStr::from_ptr(b.as_ptr()).to_string_lossy().trim().to_string() } }
        }
    }

    /// Un grupo de contadores y su primera lectura.
    struct Grupo {
        suscrito: Cf,
        cuales: Cf,
        antes: Cf,
    }

    pub struct Cuentas {
        io: Io,
        /// En el orden de `GRUPOS`.
        grupos: Vec<Option<Grupo>>,
        inicio: Instant,
    }

    const GRUPOS: [(&str, &str); 4] = [("GPU Stats", "GPU Performance States"), ("GPU Stats", "GPU Power Controller States"), ("Energy Model", ""), ("AMC Stats", "Perf Counters")];

    /// Lo que da la memoria de cada chip, según Apple. Los que se venden con dos velocidades no están.
    const GBS: [(&str, f64); 14] = [
        ("Apple M1", 68.0), ("Apple M1 Pro", 200.0), ("Apple M1 Max", 400.0), ("Apple M1 Ultra", 800.0), ("Apple M2", 100.0), ("Apple M2 Pro", 200.0), ("Apple M2 Max", 400.0),
        ("Apple M2 Ultra", 800.0), ("Apple M3", 100.0), ("Apple M3 Pro", 150.0), ("Apple M3 Ultra", 819.0), ("Apple M4", 120.0), ("Apple M4 Pro", 273.0), ("Apple M5", 153.0),
    ];

    /// De un contador: su nombre, sus estados con el rato en cada uno, o su valor y la unidad.
    struct Canal {
        nombre: String,
        estados: Vec<(String, f64)>,
        valor: f64,
        unidad: String,
    }

    impl Cuentas {
        pub fn empieza() -> Option<Self> {
            let io = Io::abre()?;
            let mut grupos: Vec<Option<Grupo>> = GRUPOS.iter().map(|(g, s)| {
                let (g, s) = (io.pon(g), if s.is_empty() { std::ptr::null() } else { io.pon(s) });
                let mut cuales = std::ptr::null();
                // SAFETY: los argumentos son los que espera cada función; lo que falta, nulo.
                let suscrito = unsafe {
                    let c = (io.canales)(g, s, 0, 0, 0);
                    if c.is_null() { c } else { (io.suscribe)(std::ptr::null(), c, &mut cuales, 0, std::ptr::null()) }
                };
                (!suscrito.is_null() && !cuales.is_null()).then_some(Grupo { suscrito, cuales, antes: std::ptr::null() })
            }).collect();
            for g in grupos.iter_mut().flatten() {
                // SAFETY: la suscripción y sus canales son los que acaba de dar.
                g.antes = unsafe { (io.muestra)(g.suscrito, g.cuales, std::ptr::null()) };
            }
            grupos.iter().any(Option::is_some).then(|| Self { io, grupos, inicio: Instant::now() })
        }

        fn cambia(&self, k: usize) -> Vec<Canal> {
            let Some(g) = &self.grupos[k] else { return vec![] };
            let io = &self.io;
            // SAFETY: todo sale de la misma suscripción y se suelta lo que se crea aquí.
            unsafe {
                let ahora = (io.muestra)(g.suscrito, g.cuales, std::ptr::null());
                if g.antes.is_null() || ahora.is_null() {
                    return vec![];
                }
                let resta = (io.resta)(g.antes, ahora, std::ptr::null());
                (io.suelta)(ahora);
                if resta.is_null() {
                    return vec![];
                }
                let clave = io.pon("IOReportChannels");
                let lista = (io.valor)(resta, clave);
                (io.suelta)(clave);
                let mut v = vec![];
                for i in 0..if lista.is_null() { 0 } else { (io.cuantos)(lista) } {
                    let c = (io.en)(lista, i);
                    let estados = (0..(io.estados)(c).max(0)).map(|j| (io.saca((io.estado)(c, j)), (io.rato)(c, j).max(0) as f64)).collect();
                    v.push(Canal { nombre: io.saca((io.nombre)(c)), estados, valor: (io.entero)(c, 0).max(0) as f64, unidad: io.saca((io.unidad)(c)) });
                }
                (io.suelta)(resta);
                v
            }
        }

        pub fn acaba(self) -> Limites {
            let segundos = self.inicio.elapsed().as_secs_f64();
            let v: Vec<Vec<Canal>> = (0..GRUPOS.len()).map(|k| self.cambia(k)).collect();
            for g in self.grupos.iter().flatten().filter(|g| !g.antes.is_null()) {
                // SAFETY: es nuestra y no se vuelve a usar.
                unsafe { (self.io.suelta)(g.antes) };
            }
            let suma = |e: &[(String, f64)], f: &dyn Fn(&str) -> bool| e.iter().filter(|x| f(&x.0)).map(|x| x.1).sum::<f64>();
            let mut l = Limites { de: "metal", ..Default::default() };
            if let Some(c) = v[0].iter().find(|c| c.nombre == "GPUPH") {
                let (todo, parada) = (suma(&c.estados, &|_| true), suma(&c.estados, &|e| e == "OFF"));
                if todo > 0.0 {
                    l.activa = Some(1.0 - parada / todo);
                    l.ritmo = c.estados.last().filter(|_| todo > parada).map(|e| e.1 / (todo - parada));
                }
            }
            if let Some(c) = v[1].iter().find(|c| c.nombre == "PWRCTRL") {
                let trabaja = suma(&c.estados, &|e| e != "IDLE_OFF");
                if trabaja > 0.0 {
                    l.baja_por_vatios = Some(suma(&c.estados, &|e| ["POWER", "PWR_ZONE", "PPMLIMIT", "PPMTARGE", "PMULOOP"].contains(&e)) / trabaja);
                    l.baja_por_calor = Some(suma(&c.estados, &|e| ["FAST_DIE", "UT", "CLTMLIMI"].contains(&e)) / trabaja);
                }
            }
            // Lo que gasta y lee, repartido solo entre el rato en que trabajaba.
            let trabaja = segundos * l.activa.unwrap_or(1.0).max(1e-3);
            let julios = |c: &Canal| c.valor * match c.unidad.as_str() { "nJ" => 1e-9, "uJ" => 1e-6, _ => 1e-3 };
            l.vatios = ["GPU Energy", "GPU"].iter().find_map(|n| v[2].iter().find(|c| c.nombre == *n).map(julios).filter(|j| *j > 0.0)).map(|j| j / trabaja);
            let lee: Vec<f64> = v[3].iter().filter(|c| c.nombre.starts_with("GFX") && (c.nombre.ends_with("DCS RD") || c.nombre.ends_with("DCS WR"))).map(|c| c.valor).collect();
            l.gbs = (!lee.is_empty()).then(|| lee.iter().sum::<f64>() / 1e9 / trabaja);
            let chip = super::super::equipo::chip();
            l.gbs_max = GBS.iter().find(|(n, _)| *n == chip).map(|x| x.1);
            l
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lo_que_frena_sale_de_lo_que_dice_nvidia() {
        let lee = |s: &str| de_nvidia(&s.lines().filter_map(fila).collect::<Vec<_>>());
        // La L4 en su tope: 72 W y el reloj a 1.200 de 2.040.
        let l = lee("100, 71.9, 72.00, 1200, 2040, 60, 78, 0x0000000000000004\n0, 30.0, 72.00, 300, 2040, 0, 60, 0x0000000000000001\n100, 72.1, 72.00, 1200, 2040, 64, 80, 0x0000000000000004\n");
        assert_eq!((l.dice().0, l.vatios, l.tope_vatios, l.memoria, l.baja_por_vatios), ("programa", Some(72.0), Some(72.0), Some(0.62), Some(1.0)));
        let con = |s: &str| lee(&format!("{s}\n").repeat(5)).dice();
        assert_eq!(con("99, 71.9, 72.00, 1200, 2040, 60, 78, 0x4").0, "vatios");
        assert_eq!(con("99, 50.0, 72.00, 1500, 2040, 60, 91, 0x20").0, "temperatura");
        assert_eq!(con("99, 50.0, 72.00, 2040, 2040, 88, 60, 0x0").0, "memoria");
        assert_eq!(con("99, 50.0, 72.00, 2040, 2040, 30, 60, 0x0").0, "calculo");
        // Lo que la tarjeta no dice no se inventa.
        let (clave, frase) = con("99, [N/A], [N/A], 2040, 2040, [Not Supported], 60, 0x0");
        assert_eq!((clave, frase.contains(" W")), ("calculo_o_memoria", false));
        assert_eq!(Limites::default().dice().0, "no_se_sabe");
        // Con otro programa en la GPU, lo demás no dice nada del que se mide.
        let con = |x: f64| Limites { activa: Some(0.99), otros: vec![(7, x, "replayd".into())], ..Default::default() }.dice();
        assert_eq!((con(0.4).0, con(0.1).0), ("otro_programa", "calculo_o_memoria"));
        assert!(con(0.4).1.contains("La usan replayd (7) 40 %."), "{}", con(0.4).1);
    }

    #[test]
    fn lo_mirado_dice_quien_mas_la_usa() {
        let v = Vigia { ajenos: Some(Ajenos::con(u32::MAX, "otro")), ..Vigia::empieza() };
        assert!(v.acaba(&[]).otros.contains(&(u32::MAX, 1.0, "otro".to_string())));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn el_sistema_cuenta_lo_que_hace_la_gpu() {
        let v = Vigia::empieza();
        std::thread::sleep(std::time::Duration::from_millis(60));
        let l = v.acaba(&[]);
        // En una máquina virtual no hay contadores: entonces lo dice.
        if l.activa.is_none() {
            return assert_eq!(l.dice().0, "no_se_sabe");
        }
        assert!(l.activa.is_some_and(|x| (0.0..=1.0).contains(&x)) && l.ritmo.is_none_or(|x| (0.0..=1.0).contains(&x)), "{l:?}");
        assert!(l.vatios.is_none_or(|x| x < 500.0) && l.gbs.is_none_or(|x| x < 2000.0), "{l:?}");
    }
}
