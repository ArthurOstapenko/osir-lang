//! Carga en memoria el objeto que acaba de compilar `clang`, como el JIT de otros lenguajes, en vez de
//! enlazarlo y abrirlo con `dlopen` (spec/run.md §4). macOS tarda unos 160 ms en revisar una biblioteca
//! nueva, más que lo que cuesta compilarla. El código va en memoria `MAP_JIT`, que nunca se puede
//! escribir y ejecutar a la vez. Las funciones de `runtime/osir_io.c` son las que ya lleva `osirc` para
//! el intérprete. Es para ARM64 en macOS (Mach-O) y admite lo que sale de un módulo de OSIR. Con lo
//! demás, `None`: se enlaza.
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_int, c_void};
use std::fs;
use std::path::Path;

unsafe extern "C" {
    fn sys_icache_invalidate(desde: *mut c_void, n: usize);
}

/// Por símbolo de fuera: un salto (`ldr x16, #8; br x16` y la dirección) y su entrada en la GOT.
const SALTO: usize = 16;
const FUERA: usize = SALTO + 8;
/// La de macOS en ARM64.
const PAGINA: usize = 16 << 10;
/// Una sección o un objeto mayores no salen de un programa.
const TOPE: usize = 64 << 20;

/// Un objeto cargado. No se descarga: su código puede estar en uso hasta el final.
pub struct Objeto {
    simbolos: HashMap<String, usize>,
}

struct Seccion {
    /// Su dirección en el objeto.
    desde: usize,
    tam: usize,
    /// Dónde está su contenido, o `None` si son ceros.
    datos: Option<usize>,
    alineada: usize,
    /// Dónde empiezan sus reubicaciones, y cuántas son.
    cambios: (usize, usize),
    escribible: bool,
    /// Dónde queda en su zona.
    en: usize,
}

struct Simbolo<'a> {
    nombre: &'a str,
    /// Definido en la sección de este número, desde 0. `None`: es de fuera.
    seccion: Option<usize>,
    valor: usize,
    externo: bool,
    /// Solo lo vería otro objeto con el que se enlazara.
    privado: bool,
}

struct Parte<'a> {
    b: &'a [u8],
    /// `None`: no hace falta cargarla.
    secciones: Vec<Option<Seccion>>,
    simbolos: Vec<Simbolo<'a>>,
}

/// Si es un objeto (`MH_OBJECT`) de 64 bits para ARM64.
pub fn es(b: &[u8]) -> bool {
    u32_en(b, 0) == Some(0xfeed_facf) && u32_en(b, 4) == Some(0x0100_000c) && u32_en(b, 12) == Some(1)
}

/// Lo que hay en `f`, si es un objeto.
pub fn lee(f: &Path) -> Option<Vec<u8>> {
    fs::read(f).ok().filter(|b| es(b))
}

fn u32_en(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(i..i.checked_add(4)?)?.try_into().ok()?))
}

/// Tamaños y direcciones de un objeto: caben de sobra en `TOPE`.
fn u64_en(b: &[u8], i: usize) -> Option<usize> {
    let v = u64::from_le_bytes(b.get(i..i.checked_add(8)?)?.try_into().ok()?);
    usize::try_from(v).ok().filter(|v| *v <= TOPE)
}

/// Un nombre de 16 bytes, relleno con ceros.
fn nombre16(b: &[u8], i: usize) -> Option<&[u8]> {
    b.get(i..i + 16)?.split(|c| *c == 0).next()
}

impl<'a> Parte<'a> {
    fn lee(b: &'a [u8]) -> Option<Parte<'a>> {
        if b.len() > TOPE || !es(b) {
            return None;
        }
        let mut p = Parte { b, secciones: vec![], simbolos: vec![] };
        let mut i = 32;
        for _ in 0..u32_en(b, 16)? {
            match u32_en(b, i)? {
                // LC_SEGMENT_64
                0x19 => {
                    for k in 0..u32_en(b, i + 64)? as usize {
                        p.secciones.push(seccion(b, i + 72 + 80 * k)?);
                    }
                }
                // LC_SYMTAB
                0x2 => {
                    let [desde, n, textos] = [8, 12, 16].map(|d| u32_en(b, i + d));
                    let (desde, textos) = (desde? as usize, b.get(textos? as usize..)?);
                    for k in 0..n? as usize {
                        p.simbolos.push(simbolo(b, desde + 16 * k, textos)?);
                    }
                }
                _ => {}
            }
            i += (u32_en(b, i + 4)? as usize).max(8);
        }
        Some(p)
    }

    /// La dirección que tiene ahora la `v` de la sección `s` del objeto.
    fn direccion(&self, s: usize, v: usize, zonas: &[usize; 2]) -> Option<usize> {
        let s = self.secciones.get(s)?.as_ref()?;
        let dentro = v.checked_sub(s.desde).filter(|d| *d <= s.tam)?;
        Some(zonas[s.escribible as usize] + s.en + dentro)
    }
}

/// `Some(None)`: no hace falta cargarla. `None`: no se admite.
fn seccion(b: &[u8], i: usize) -> Option<Option<Seccion>> {
    let (nombre, segmento) = (nombre16(b, i)?, nombre16(b, i + 16)?);
    // Para depurar y para desenrollar la pila, que aquí no se usan.
    if matches!(segmento, b"__LD" | b"__DWARF") || nombre == b"__eh_frame" {
        return Some(None);
    }
    let ceros = match u32_en(b, i + 64)? & 0xff {
        // Normal, y las de constantes que el enlazador podría juntar.
        0 | 2 | 3 | 4 | 0xe => false,
        1 => true,
        // Variables por hilo, inicializadores y demás.
        _ => return None,
    };
    let datos = (!ceros).then_some(u32_en(b, i + 48)? as usize);
    let s = Seccion {
        desde: u64_en(b, i + 32)?,
        tam: u64_en(b, i + 40)?,
        datos,
        alineada: 1 << Some(u32_en(b, i + 52)?).filter(|a| *a <= 14)?,
        cambios: (u32_en(b, i + 56)? as usize, u32_en(b, i + 60)? as usize),
        escribible: segmento == b"__DATA",
        en: 0,
    };
    Some(Some(s))
}

fn simbolo<'a>(b: &[u8], i: usize, textos: &'a [u8]) -> Option<Simbolo<'a>> {
    let nombre = textos.get(u32_en(b, i)? as usize..)?.split(|c| *c == 0).next()?;
    let (tipo, sec) = (*b.get(i + 4)?, *b.get(i + 5)? as usize);
    let valor = u64_en(b, i + 8)?;
    let seccion = match tipo & 0x0e {
        // Los de depuración no se nombran en ninguna reubicación.
        _ if tipo & 0xe0 != 0 => None,
        0xe => Some(sec.checked_sub(1)?),
        // Con valor sería una variable sin sitio asignado.
        0 if valor == 0 => None,
        _ => return None,
    };
    Some(Simbolo { nombre: std::str::from_utf8(nombre).ok()?, seccion, valor, externo: tipo & 1 != 0, privado: tipo & 0x10 != 0 })
}

/// Memoria que se devuelve si la carga no llega al final.
struct Zona {
    base: *mut c_void,
    tam: usize,
}

impl Zona {
    /// `cerca`: dónde se prefiere. `ejecutable`: con `MAP_JIT`.
    fn nueva(tam: usize, cerca: usize, ejecutable: bool) -> Option<Zona> {
        let (prot, mas) = if ejecutable { (libc::PROT_EXEC, libc::MAP_JIT) } else { (0, 0) };
        let prot = prot | libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: memoria nueva, sin fichero y sin sitio obligado: no pisa nada.
        let base = unsafe { libc::mmap(cerca as *mut c_void, tam, prot, libc::MAP_PRIVATE | libc::MAP_ANON | mas, -1, 0) };
        (base != libc::MAP_FAILED).then_some(Zona { base, tam })
    }
}

impl Drop for Zona {
    fn drop(&mut self) {
        // SAFETY: es lo que dio `mmap`, y nadie más tiene la dirección.
        unsafe { libc::munmap(self.base, self.tam) };
    }
}

/// Un símbolo de `runtime/osir_io.c` o del sistema. De este, solo `libSystem`, que es con lo que enlaza
/// `clang`.
fn de_fuera(nombre: &str) -> Option<usize> {
    const SISTEMA: &CStr = c"/usr/lib/libSystem.B.dylib";
    let nombre = nombre.strip_prefix('_')?;
    if let Some(a) = osir_run::direccion(nombre) {
        return Some(a);
    }
    let nombre = CString::new(nombre).ok()?;
    // SAFETY: las dos cadenas acaban en 0, y esa biblioteca ya está cargada en todos los procesos.
    let f = unsafe {
        let l = libc::dlopen(SISTEMA.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
        if l.is_null() { l } else { libc::dlsym(l, nombre.as_ptr()) }
    };
    (!f.is_null()).then_some(f as usize)
}

/// Los símbolos de fuera, cada uno con su sitio al final del código.
struct Fuera {
    /// Dónde empiezan.
    en: usize,
    /// Cuántos caben.
    caben: usize,
    puestos: HashMap<usize, usize>,
}

impl Fuera {
    /// Dónde están el salto y la entrada de la GOT de la dirección `a`.
    fn de(&mut self, a: usize, codigo: &mut [u8]) -> Option<usize> {
        if let Some(i) = self.puestos.get(&a) {
            return Some(*i);
        }
        if self.puestos.len() == self.caben {
            return None;
        }
        let i = self.en + FUERA * self.puestos.len();
        let sitio = codigo.get_mut(i..i + FUERA)?;
        sitio[..4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
        sitio[4..8].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        sitio[8..16].copy_from_slice(&(a as u64).to_le_bytes());
        sitio[16..].copy_from_slice(&(a as u64).to_le_bytes());
        self.puestos.insert(a, i);
        Some(i)
    }
}

fn redondea(n: usize, a: usize) -> Option<usize> {
    n.checked_next_multiple_of(a).filter(|n| *n <= TOPE)
}

/// La instrucción `ADRP` con la distancia en páginas desde `pc` hasta `a`. Llega a 4 GiB.
fn adrp(i: u32, pc: usize, a: usize) -> Option<u32> {
    let d = (a >> 12) as i64 - (pc >> 12) as i64;
    if i & 0x9f00_0000 != 0x9000_0000 || !(-(1 << 20)..1 << 20).contains(&d) {
        return None;
    }
    let d = d as u32;
    Some(i & 0x9f00_001f | (d & 3) << 29 | (d >> 2 & 0x7_ffff) << 5)
}

/// Un `ADD`, o una lectura o escritura, con los 12 bits bajos de `a`. En las segundas cuentan en
/// unidades de lo que se lee.
fn bajos(i: u32, a: usize) -> Option<u32> {
    let a = a as u32 & 0xfff;
    let unidad = match i {
        _ if i & 0x3b00_0000 == 0x3900_0000 => match i >> 30 {
            // Los registros de 16 bytes.
            0 if i & 0x0480_0000 == 0x0480_0000 => 4,
            u => u,
        },
        _ if i & 0x7fc0_0000 == 0x1100_0000 => 0,
        _ => return None,
    };
    (a & ((1 << unidad) - 1) == 0 && i & 0x003f_fc00 == 0).then_some(i | (a >> unidad) << 10)
}

impl Objeto {
    /// `None` si lleva algo que no se admite.
    pub fn carga(b: &[u8]) -> Option<Objeto> {
        let mut p = Parte::lee(b)?;
        // Primero el código y lo que solo se lee; en otra zona, lo que se escribe.
        let mut tam = [0usize; 2];
        for s in p.secciones.iter_mut().flatten() {
            let z = &mut tam[s.escribible as usize];
            s.en = redondea(*z, s.alineada)?;
            *z = redondea(s.en + s.tam, 1)?;
        }
        let caben = p.simbolos.iter().filter(|s| s.externo).count();
        let mut fuera = Fuera { en: redondea(tam[0], 16)?, caben, puestos: HashMap::new() };
        tam = [redondea((fuera.en + FUERA * caben).max(1), PAGINA)?, redondea(tam[1].max(1), PAGINA)?];
        let codigo = Zona::nueva(tam[0], 0, true)?;
        let datos = Zona::nueva(tam[1], codigo.base as usize + tam[0], false)?;
        let zonas = [codigo.base as usize, datos.base as usize];

        let mut simbolos = HashMap::new();
        for s in p.simbolos.iter().filter(|s| s.externo && !s.privado) {
            if let Some(n) = s.seccion {
                simbolos.insert(s.nombre.to_string(), p.direccion(n, s.valor, &zonas)?);
            }
        }
        // Quien usa la entrada y salida tiene que poder vaciarla, aunque el objeto no lo haga.
        if p.simbolos.iter().any(|s| s.seccion.is_none() && s.nombre.starts_with("_osir_io_")) {
            simbolos.insert("_osir_io_flush".into(), osir_run::direccion("osir_io_flush")?);
        }
        let mut listas = tam.map(|n| vec![0u8; n]);
        for s in p.secciones.iter().flatten() {
            if let Some(d) = s.datos {
                let b = p.b.get(d..d.checked_add(s.tam)?)?;
                listas[s.escribible as usize][s.en..s.en + s.tam].copy_from_slice(b);
            }
        }
        for s in p.secciones.iter().flatten() {
            reubica(&p, s, &zonas, &mut fuera, &mut listas)?;
        }
        // SAFETY: cada zona tiene el tamaño de su lista y aún no la usa nadie. El permiso de escribir
        // en `MAP_JIT` es de este hilo y se quita antes de que nadie ejecute.
        unsafe {
            std::ptr::copy_nonoverlapping(listas[1].as_ptr(), datos.base.cast(), tam[1]);
            libc::pthread_jit_write_protect_np(0 as c_int);
            std::ptr::copy_nonoverlapping(listas[0].as_ptr(), codigo.base.cast(), tam[0]);
            libc::pthread_jit_write_protect_np(1 as c_int);
            sys_icache_invalidate(codigo.base, tam[0]);
        }
        std::mem::forget((codigo, datos));
        Some(Objeto { simbolos })
    }

    /// Como `dlsym`: el nombre es el de C.
    pub fn simbolo(&self, nombre: &str) -> Option<*const c_void> {
        self.simbolos.get(&format!("_{nombre}")).map(|a| *a as *const c_void)
    }
}

/// Hace los cambios que pide la sección `s` del objeto `p`.
fn reubica(p: &Parte, s: &Seccion, zonas: &[usize; 2], fuera: &mut Fuera, listas: &mut [Vec<u8>; 2]) -> Option<()> {
    let z = s.escribible as usize;
    // Lo que dice una reubicación para la siguiente: cuánto sumar, o qué restar.
    let (mut suma, mut resta) = (0i64, None);
    for k in 0..s.cambios.1 {
        let i = s.cambios.0 + 8 * k;
        let (en, r) = (u32_en(p.b, i)? as usize, u32_en(p.b, i + 4)?);
        let (n, ancho, externo, tipo) = ((r & 0xff_ffff) as usize, 1usize << (r >> 25 & 3), r >> 27 & 1 == 1, r >> 28);
        if tipo == 10 {
            // Con signo, en 24 bits.
            suma = ((n as i64) << 40) >> 40;
            continue;
        }
        let en = s.en + Some(en).filter(|e| e + ancho <= s.tam)?;
        let pc = zonas[z] + en;
        // A dónde apunta. Un símbolo puede ser de este objeto o de fuera.
        let a = if externo {
            let x = p.simbolos.get(n)?;
            Some(match x.seccion {
                Some(n) => p.direccion(n, x.valor, zonas)?,
                None => de_fuera(x.nombre)?,
            })
        } else {
            None
        };
        let mas = |a: usize| a.checked_add_signed(suma as isize);
        match tipo {
            // UNSIGNED: una dirección, o la distancia entre dos.
            0 => {
                let v = listas[z].get(en..en + ancho)?;
                let v = match ancho {
                    8 => i64::from_le_bytes(v.try_into().ok()?),
                    4 => i32::from_le_bytes(v.try_into().ok()?) as i64,
                    _ => return None,
                };
                let v = match (a, resta.take()) {
                    (Some(a), None) => (a as i64).checked_add(v)?,
                    (Some(a), Some(b)) => (a as i64 - b as i64).checked_add(v)?,
                    // El contenido es la dirección en el objeto, y `n` su sección desde 1.
                    (None, None) => p.direccion(n.checked_sub(1)?, usize::try_from(v).ok()?, zonas)? as i64,
                    (None, Some(_)) => return None,
                };
                let sitio = &mut listas[z][en..en + ancho];
                match ancho {
                    8 => sitio.copy_from_slice(&v.to_le_bytes()),
                    _ => sitio.copy_from_slice(&i32::try_from(v).ok()?.to_le_bytes()),
                }
                continue;
            }
            // SUBTRACTOR
            1 => {
                resta = Some(a?);
                continue;
            }
            _ if ancho != 4 || z != 0 => return None,
            _ => {}
        }
        let i = u32_en(&listas[0], en)?;
        let nueva = match tipo {
            // BRANCH26: llega a 128 MiB. Más lejos, por un salto.
            2 => {
                let cerca = |a: usize| Some((a as i64 - pc as i64) >> 2).filter(|d| (-(1 << 25)..1 << 25).contains(d));
                let d = match cerca(mas(a?)?) {
                    Some(d) => d,
                    None if suma == 0 => cerca(zonas[0] + fuera.de(a?, &mut listas[0])?)?,
                    None => return None,
                };
                (i & 0x7c00_0000 == 0x1400_0000).then_some(i & 0xfc00_0000 | d as u32 & 0x3ff_ffff)?
            }
            // PAGE21 y PAGEOFF12
            3 => adrp(i, pc, mas(a?)?)?,
            4 => bajos(i, mas(a?)?)?,
            // GOT_LOAD_PAGE21 y GOT_LOAD_PAGEOFF12
            5 | 6 if suma == 0 => {
                let g = zonas[0] + fuera.de(a?, &mut listas[0])? + SALTO;
                if tipo == 5 { adrp(i, pc, g)? } else { bajos(i, g)? }
            }
            // Variables por hilo y demás.
            _ => return None,
        };
        suma = 0;
        listas[0][en..en + 4].copy_from_slice(&nueva.to_le_bytes());
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn compila(dir: &std::path::Path, n: usize, c: &str, op: &str) -> Vec<u8> {
        let (f, o) = (dir.join(format!("{n}.c")), dir.join(format!("{n}.o")));
        std::fs::write(&f, c).unwrap();
        let s = Command::new("clang").args([op, "-w", "-fPIC", "-c"]).arg(&f).arg("-o").arg(&o).status().unwrap();
        assert!(s.success());
        std::fs::read(o).unwrap()
    }

    /// Lo que usan los objetos de verdad: constantes, datos, punteros a funciones, tablas de saltos,
    /// variables a cero, funciones y variables del sistema, y funciones de `runtime/osir_io.c`.
    const UNO: &str = r#"
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
int otra(int), oculta(int), hay_entorno(void);
unsigned long long osir_io_clock(void);
unsigned osir_io_close(int);
int compartida = 100;
static int tres(int x) { return 3 * x; }
static int cuatro(int x) { return 4 * x; }
static int (*const tabla[])(int) = { tres, cuatro, otra };
static int (*elegida)(int) = cuatro;
static const double pesos[] = { 0.5, 1.25, -3.0, 7.75 };
static char ceros[70000];
static const char *textos[] = { "uno", "dos", "tres" };
int privada(int x) { return x; }
int salta(int k, int x) {
  switch (k) {
    case 0: return x + 1; case 1: return otra(x); case 2: return tres(x) ^ 5; case 3: return x << 3;
    case 4: return abs(x); case 5: return x * x; case 6: return oculta(x); case 7: return x % 7; default: return -1;
  }
}
double prueba(int n, int *y, long yn) {
  double s = 0;
  for (int i = 0; i < 3; i++) s += tabla[i](n) * pesos[i];
  s += elegida(n) + pesos[n & 3] + sin(n);
  elegida = tres;
  memset(ceros, n, sizeof ceros);
  for (long i = 0; i < yn; i++) y[i] = salta(i, n) + ceros[69000 + i] + strlen(textos[i % 3]) + compartida;
  compartida++;
  return s + (stdout != 0) + hay_entorno() + (osir_io_clock() != 0) + osir_io_close(-1);
}
int hay_entorno(void) { extern char **environ; return environ != 0; }
int otra(int x) { return x - compartida; }
__attribute__((visibility("hidden"))) int oculta(int x) { return 1000 + x; }
"#;

    #[test]
    fn un_objeto_cargado_hace_lo_mismo_que_enlazado() {
        let d = tempfile::tempdir().unwrap();
        type F = extern "C" fn(i32, *mut i32, i64) -> f64;
        for (k, op) in ["-O0", "-O1", "-O3", "-Os"].iter().enumerate() {
            let objeto = compila(d.path(), k, UNO, op);
            std::fs::write(d.path().join("9.o"), osir_run::OBJETO.unwrap()).unwrap();
            let lib = d.path().join(format!("{k}.dylib"));
            let o = [k, 9].map(|i| d.path().join(format!("{i}.o")));
            assert!(Command::new("clang").arg("-shared").args(o).arg("-o").arg(&lib).status().unwrap().success());
            let l = super::super::abre(&lib).unwrap();
            // SAFETY: `prueba` tiene esa firma en las dos.
            let enlazada: F = unsafe { std::mem::transmute(libc::dlsym(l, c"prueba".as_ptr())) };
            let da = |f: F| {
                let mut y = [0i32; 9];
                let s = f(-13, y.as_mut_ptr(), 9);
                (s.to_bits(), y)
            };
            let bien = [da(enlazada), da(enlazada)];
            assert_ne!(bien[0], bien[1], "cambia sus variables");
            // Cargado dos veces, cada uno con las suyas.
            for _ in 0..2 {
                let c = Objeto::carga(&objeto).unwrap();
                assert!(["oculta", "tres", "nada", "osir_io_clock"].iter().all(|n| c.simbolo(n).is_none()));
                assert!(c.simbolo("osir_io_flush").is_some());
                let cargada: F = unsafe { std::mem::transmute(c.simbolo("prueba").unwrap()) };
                assert_eq!([da(cargada), da(cargada)], bien, "{op}");
            }
        }
    }

    #[test]
    fn lo_que_no_se_admite_no_se_carga() {
        let d = tempfile::tempdir().unwrap();
        for (i, c) in [
            "_Thread_local int x; int f(void) { return ++x; }",
            "int puts(const char *); __attribute__((constructor)) static void a(void) { puts(\"\"); } int f(void) { return 1; }",
            "int no_existe_en_ningun_sitio(void); int f(void) { return no_existe_en_ningun_sitio(); }",
            "int f(void) { return 1; } int g(void) { return 2; }",
        ]
        .iter()
        .enumerate()
        {
            let o = Objeto::carga(&compila(d.path(), i, c, "-O2"));
            assert_eq!(o.is_some(), i == 3, "{c}");
            // Sin entrada y salida no hay nada que vaciar.
            assert!(o.is_none_or(|o| o.simbolo("osir_io_flush").is_none()));
        }
        // Cortado por cualquier sitio no falla: o no se admite, o le faltaba algo que no se usa.
        let o = compila(d.path(), 9, UNO, "-O2");
        for n in 0..o.len() {
            Objeto::carga(&o[..n]);
        }
        assert!(Objeto::carga(b"no es un objeto").is_none() && Objeto::carga(&[]).is_none());
    }
}
