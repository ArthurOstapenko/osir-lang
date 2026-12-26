//! Lo que deja `runtime/osir_observa.c`: un fichero de tamaño fijo que se puede leer mientras el
//! programa sigue. Las tablas tienen un solo escritor y cada entrada se publica entera.
use std::io;
use std::path::Path;

const HILOS: usize = 256;
const IMAGENES: usize = 1024;
const PCS: usize = 1 << 15;
const PILAS: usize = 1 << 14;
const TRAMOS: usize = 1 << 17;
const PULSOS: usize = 1 << 13;
const TEXTO: usize = 1 << 20;

const A_HILOS: usize = 4096;
const A_IMAGENES: usize = A_HILOS + HILOS * 152;
const A_PCS: usize = A_IMAGENES + IMAGENES * 48;
const A_PILAS: usize = A_PCS + PCS * 24;
const A_TRAMOS: usize = A_PILAS + PILAS * 152;
const A_PULSOS: usize = A_TRAMOS + TRAMOS * 32;
const A_TEXTO: usize = A_PULSOS + PULSOS * 144;
pub const TOTAL: usize = A_TEXTO + TEXTO;

pub const NINGUNA: u32 = u32::MAX;

pub struct Registro {
    b: Vec<u8>,
    pub pid: u32,
    /// Cuándo arrancó, para ordenar varias ejecuciones.
    pub inicio: u64,
    /// Nanosegundos desde el arranque en la última vuelta del observador.
    pub ahora: u64,
    pub periodo: u64,
    pub muestras: u64,
    pub cpu_observador: u64,
    pub parados: u64,
    /// 1 en marcha, 2 terminado, 3 roto por una señal.
    pub estado: u32,
    pub senal: i32,
    pub pila_rota: u32,
    pub hilo_roto: u32,
    pub hay_ciclos: bool,
    pub hay_tipos: bool,
    pub hilos: Vec<Hilo>,
    pub imagenes: Vec<Imagen>,
    pub tramos: Vec<Tramo>,
    pub pulsos: Vec<Pulso>,
}

#[derive(Clone, Default)]
pub struct Hilo {
    pub nombre: String,
    pub vivo: bool,
    /// Lo que el sistema dice que ha gastado, y lo que sale de las muestras.
    pub cpu: u64,
    pub visto: u64,
}

#[derive(Clone)]
pub struct Imagen {
    pub base: u64,
    pub inicio: u64,
    pub fin: u64,
    pub ruta: String,
    pub programa: bool,
    pub uuid: [u8; 16],
}

#[derive(Clone, Copy)]
pub struct Pc {
    pub pc: u64,
    nombre: u32,
    /// Índice en `imagenes`.
    pub imagen: Option<usize>,
    /// De una línea de Python: dónde está el nombre de su fichero, y la línea.
    python: Option<(u32, u32)>,
}

/// Un hilo en el mismo sitio desde `de` hasta `a`.
#[derive(Clone, Copy)]
pub struct Tramo {
    pub de: u64,
    pub a: u64,
    pub pila: u32,
    pub hilo: usize,
    pub espera: bool,
    /// Podía seguir, pero no tenía núcleo donde hacerlo.
    pub turno: bool,
}

/// Contadores del proceso, unas diez veces por segundo.
#[derive(Clone, Copy, Default)]
pub struct Pulso {
    pub t: u64,
    pub usuario: u64,
    pub sistema: u64,
    pub ciclos: [u64; 2],
    pub instrucciones: [u64; 2],
    pub por_tipo: [u64; 2],
    pub sin_nucleo: u64,
    pub fallos: u64,
    pub fallos_disco: u64,
    pub cambios: u64,
    pub expulsiones: u64,
    pub memoria: u64,
    pub leido: u64,
    pub escrito: u64,
    pub energia: u64,
}

fn u32_en(b: &[u8], a: usize) -> u32 {
    u32::from_le_bytes(b[a..a + 4].try_into().expect("cuatro bytes"))
}

fn u64_en(b: &[u8], a: usize) -> u64 {
    u64::from_le_bytes(b[a..a + 8].try_into().expect("ocho bytes"))
}

fn cadena(b: &[u8]) -> String {
    String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned()
}

impl Registro {
    pub fn leer(ruta: &Path) -> io::Result<Self> {
        Self::de(std::fs::read(ruta)?).ok_or_else(|| io::Error::other(format!("{} no es de osirc observe", ruta.display())))
    }

    pub fn de(b: Vec<u8>) -> Option<Self> {
        if b.len() != TOTAL || &b[..8] != b"OSIROBS1" || u32_en(&b, 8) != 1 {
            return None;
        }
        let (n_hilos, n_imagenes) = (u32_en(&b, 88) as usize, u32_en(&b, 92) as usize);
        let hilos = (0..n_hilos.min(HILOS))
            .map(|i| {
                let h = &b[A_HILOS + i * 152..][..152];
                Hilo {
                    nombre: cadena(&h[8..48]),
                    vivo: u32_en(h, 148) != 0,
                    cpu: u64_en(h, 64),
                    visto: u64_en(h, 72),
                }
            })
            .collect();
        let texto = &b[A_TEXTO..];
        let imagenes = (0..n_imagenes.min(IMAGENES))
            .map(|i| {
                let m = &b[A_IMAGENES + i * 48..][..48];
                Imagen {
                    base: u64_en(m, 0),
                    inicio: u64_en(m, 8),
                    fin: u64_en(m, 16),
                    ruta: cadena(&texto[(u32_en(m, 24) as usize).min(TEXTO)..]),
                    programa: u32_en(m, 28) != 0,
                    uuid: m[32..48].try_into().expect("16 bytes"),
                }
            })
            .collect();
        // Los más viejos del anillo pueden estar cambiando mientras se copia.
        let cabeza = |a: usize, cabe: usize| {
            let n = u64_en(&b, a);
            (n.saturating_sub(cabe as u64 - 64).min(n)..n).map(move |i| (i % cabe as u64) as usize)
        };
        let mut tramos: Vec<Tramo> = cabeza(72, TRAMOS)
            .map(|i| {
                let t = &b[A_TRAMOS + i * 32..][..32];
                let hilo = u16::from_le_bytes([t[24], t[25]]) as usize;
                Tramo { de: u64_en(t, 0), a: u64_en(t, 8), pila: u32_en(t, 16), hilo, espera: t[26] == 2, turno: t[26] == 3 }
            })
            .filter(|t| t.a >= t.de && t.hilo < n_hilos)
            .collect();
        tramos.sort_by_key(|t| t.de);
        let pulsos = cabeza(80, PULSOS)
            .map(|i| {
                let v = |k: usize| u64_en(&b, A_PULSOS + i * 144 + 8 * k);
                Pulso {
                    t: v(0),
                    usuario: v(1),
                    sistema: v(2),
                    ciclos: [v(3), v(4)],
                    instrucciones: [v(5), v(6)],
                    por_tipo: [v(7), v(8)],
                    sin_nucleo: v(9),
                    fallos: v(10),
                    fallos_disco: v(11),
                    cambios: v(12),
                    expulsiones: v(13),
                    memoria: v(14),
                    leido: v(15),
                    escrito: v(16),
                    energia: v(17),
                }
            })
            .collect();
        Some(Self {
            pid: u32_en(&b, 12),
            inicio: u64_en(&b, 16),
            ahora: u64_en(&b, 24),
            periodo: u64_en(&b, 32),
            muestras: u64_en(&b, 40),
            cpu_observador: u64_en(&b, 48),
            parados: u64_en(&b, 56),
            estado: u32_en(&b, 104),
            senal: u32_en(&b, 108) as i32,
            pila_rota: u32_en(&b, 112),
            hilo_roto: u32_en(&b, 116),
            hay_ciclos: u32_en(&b, 128) & 1 != 0,
            hay_tipos: u32_en(&b, 128) & 2 != 0,
            hilos,
            imagenes,
            tramos,
            pulsos,
            b,
        })
    }

    /// Las direcciones de una pila, de dentro afuera.
    pub fn pila(&self, i: u32) -> Vec<u32> {
        if i as usize >= PILAS {
            return vec![];
        }
        let p = &self.b[A_PILAS + i as usize * 152..][..152];
        let n = (u32_en(p, 24) as usize).min(30);
        (0..n).map(|k| u32_en(p, 32 + 4 * k)).filter(|&k| (k as usize) < PCS).collect()
    }

    pub fn pc(&self, i: u32) -> Pc {
        let p = &self.b[A_PCS + i as usize * 24..][..24];
        let imagen = (u32_en(p, 20) as usize).checked_sub(1).filter(|&m| m < self.imagenes.len());
        let python = (u32_en(p, 20) == u32::MAX).then(|| (u32_en(p, 12), u32_en(p, 8)));
        Pc { pc: u64_en(p, 0), nombre: u32_en(p, 16), imagen, python }
    }

    /// Si es una línea de Python, su fichero y su número.
    pub fn python(&self, pc: &Pc) -> Option<(String, u32)> {
        let (fichero, linea) = pc.python.filter(|p| (p.0 as usize) < TEXTO)?;
        Some((cadena(&self.b[A_TEXTO + fichero as usize..]), linea))
    }

    /// El nombre que dio el sistema, si lo dio.
    pub fn nombre(&self, pc: &Pc) -> Option<String> {
        (pc.nombre != 0 && (pc.nombre as usize) < TEXTO).then(|| cadena(&self.b[A_TEXTO + pc.nombre as usize..]))
    }
}
