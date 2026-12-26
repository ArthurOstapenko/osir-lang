//! Lo que un programa con `main` hace además de calcular: su entrada y salida, con el mismo
//! `runtime/osir_io.c` que los compilados, y las llamadas a sus funciones ya compiladas.
//!
//! Una función con bucles que aún se está compilando se interpreta mientras tanto. Antes se
//! copian los slices que puede escribir: si llega el código nativo a mitad, se devuelven a como
//! estaban y se llama a la compilada desde el principio ([`Marcha::tantea`]).
use crate::abi::{Dado, Registros};
use crate::maquina::Vista;
use crate::{Firma, K, Trampa};
use osir_core::IoOp;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Lo que se copia en total antes de preferir esperar al código nativo.
const COPIADO: u64 = 64 << 20;

/// Una función de C con la firma que dice [`Firma`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Direccion(pub *const c_void);
// SAFETY: es código, que no cambia ni se descarga.
unsafe impl Send for Direccion {}
unsafe impl Sync for Direccion {}

/// Las funciones que se compilan mientras el programa ya se está ejecutando.
#[derive(Default)]
pub struct Llegada {
    /// `None` si no va a haber.
    funciones: OnceLock<Option<Vec<Direccion>>>,
    para: AtomicBool,
}

impl Llegada {
    /// Las de [`crate::Programa::pendientes`], en su orden, o `None` si no va a haberlas.
    pub fn llega(&self, fs: Option<Vec<Direccion>>) {
        let hay = fs.is_some();
        if self.funciones.set(fs).is_ok() {
            self.para.store(hay, Relaxed);
        }
    }
}

/// Una operación `io.*`: los registros de sus argumentos que son números, el búfer y dónde deja
/// los números que da.
pub struct Es {
    pub op: IoOp,
    pub regs: Vec<u16>,
    pub vista: u16,
    pub salen: Vec<u16>,
}

pub enum De {
    R(u16, K),
    V(u16),
}

/// Una llamada a una función que puede estar compilada.
pub struct Nativa {
    /// Ya lo está, o su puesto en [`crate::Programa::pendientes`].
    pub f: Result<Direccion, usize>,
    pub args: Vec<De>,
    pub retorno: Option<K>,
    /// Vistas que puede escribir, y los bytes de cada elemento.
    pub escribe: Vec<(u16, usize)>,
}

pub struct Partes {
    pub es: Vec<Es>,
    pub nativas: Vec<Nativa>,
    pub pendientes: Vec<(String, Firma)>,
    /// Línea del primer bucle que se quedaría interpretado para siempre.
    pub dura: Option<u32>,
}

/// Una llamada que se está interpretando y se puede deshacer.
struct Tanteo {
    nativa: usize,
    d: u16,
    sigue: usize,
}

pub struct Marcha<'p> {
    partes: &'p Partes,
    llegada: &'p Llegada,
    tanteo: Option<Tanteo>,
    copias: Vec<Vec<u8>>,
    copiado: u64,
    /// Memoria reservada para `io.*` y proyecciones de `io.map`, por vista.
    paginas: Vec<(u16, *mut u8)>,
    proyectadas: Vec<(u16, Vista)>,
}

macro_rules! en_c {
    ($(fn $f:ident($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => {
        #[cfg(con_es)]
        unsafe extern "C" { $(fn $f($($a: $t),*) $(-> $r)?;)* }
        $(#[cfg(not(con_es))]
        unsafe fn $f($(_: $t),*) $(-> $r)? { unreachable!("no hay `io.*`") })*

        /// Dónde está en este proceso la función de `runtime/osir_io.c` que se llama así. Es para el
        /// código que se carga en él sin enlazar.
        pub fn direccion(nombre: &str) -> Option<usize> {
            match nombre {
                $(stringify!($f) if cfg!(con_es) => Some($f as *const () as usize),)*
                _ => None,
            }
        }
    };
}
en_c! {
    fn osir_io_alloc(bytes: i64) -> *mut u8;
    fn osir_io_open(path: *const u8, len: i64, flags: u32, err: *mut u32) -> i32;
    fn osir_io_size(fd: i32, err: *mut u32) -> u64;
    fn osir_io_preallocate(fd: i32, len: u64) -> u32;
    fn osir_io_map(fd: i32, off: u64, len: u64, err: *mut u32) -> *mut u8;
    fn osir_io_map_out(fd: i32, off: u64, len: u64, err: *mut u32) -> *mut u8;
    fn osir_io_unmap(p: *mut u8, len: u64);
    fn osir_io_read(fd: i32, buf: *mut u8, off: u64, len: u64, err: *mut u32) -> u64;
    fn osir_io_read_start(fd: i32, buf: *mut u8, off: u64, len: u64) -> u64;
    fn osir_io_read_ahead(fd: i32, buf: *mut u8, off: u64, len: u64) -> u64;
    fn osir_io_read_wait(h: u64, buf: *mut u8, err: *mut u32) -> u64;
    fn osir_io_write(fd: i32, buf: *const u8, len: u64, err: *mut u32) -> u64;
    fn osir_io_write_start(fd: i32, buf: *const u8, len: u64) -> u64;
    fn osir_io_pwrite_start(fd: i32, buf: *const u8, off: u64, len: u64) -> u64;
    fn osir_io_write_wait(h: u64, buf: *const u8, err: *mut u32) -> u64;
    fn osir_io_post(fd: i32, buf: *const u8, len: u64, err: *mut u32) -> u64;
    fn osir_io_flush(fd: i32) -> u32;
    fn osir_io_read_some(fd: i32, buf: *mut u8, len: u64, err: *mut u32) -> u64;
    fn osir_io_write_some(fd: i32, buf: *const u8, len: u64, err: *mut u32) -> u64;
    fn osir_io_poll(table: *mut u64, n: u64, wait_ns: u64, err: *mut u32) -> u64;
    fn osir_io_listen(addr: u32, port: u32, got: *mut u32, err: *mut u32) -> i32;
    fn osir_io_accept(fd: i32, err: *mut u32) -> i32;
    fn osir_io_connect(addr: u32, port: u32, wait_ns: u64, err: *mut u32) -> i32;
    fn osir_io_clock() -> u64;
    fn osir_io_close(fd: i32) -> u32;
}

/// `runtime/osir_io.c` ya compilado, para enlazarlo con un programa. `None`: no se pudo compilar.
#[cfg(con_es)]
pub const OBJETO: Option<&[u8]> = Some(include_bytes!(concat!(env!("OUT_DIR"), "/osir_io.o")));
#[cfg(not(con_es))]
pub const OBJETO: Option<&[u8]> = None;

/// Espera a que salga lo que el programa haya encargado con `io.post` en `fd`.
pub fn vacia(fd: i32) {
    // SAFETY: admite un descriptor que no está abierto, y sin nada pendiente vuelve enseguida.
    unsafe { osir_io_flush(fd) };
}

impl<'p> Marcha<'p> {
    pub fn nueva(partes: &'p Partes, llegada: &'p Llegada) -> Marcha<'p> {
        Marcha { partes, llegada, tanteo: None, copias: vec![], copiado: 0, paginas: vec![], proyectadas: vec![] }
    }

    /// Lo que para la ejecución: solo una llamada que se pueda deshacer.
    pub fn para(&self) -> &'p AtomicBool {
        static NUNCA: AtomicBool = AtomicBool::new(false);
        if self.tanteo.is_some() { &self.llegada.para } else { &NUNCA }
    }

    /// Memoria para un búfer de `io.*`, como la reserva un programa compilado.
    pub fn reserva(&mut self, vista: u16, bytes: u64) -> Result<*mut u8, Trampa> {
        let n = i64::try_from(bytes).map_err(|_| Trampa::Memoria)?;
        // SAFETY: lo reservado antes en este sitio es de otra vuelta, que ya ha acabado con ello.
        let p = unsafe {
            if let Some(i) = self.paginas.iter().position(|x| x.0 == vista) {
                libera(self.paginas.swap_remove(i).1);
            }
            osir_io_alloc(n)
        };
        if p.is_null() {
            return Err(Trampa::Memoria);
        }
        self.paginas.push((vista, p));
        Ok(p)
    }

    /// # Safety
    /// Los registros y las vistas de la operación existen, y las vistas apuntan a memoria válida.
    pub unsafe fn io(&mut self, k: usize, regs: *mut u64, vistas: *mut Vista) -> Result<(), Trampa> {
        let Es { op, regs: de, vista, salen } = &self.partes.es[k];
        let a = |i: usize| unsafe { *regs.add(de[i] as usize) };
        let v = unsafe { &mut *vistas.add(*vista as usize) };
        let cabe = |n: u64| if n <= v.n { Ok(n) } else { Err(Trampa::Indice) };
        let mut e = 0u32;
        let err = &mut e as *mut u32;
        let fd = if de.is_empty() { 0 } else { a(0) as i32 };
        let mas = |x: i32| x as i64 as u64;
        // SAFETY: son las firmas de `runtime/osir_io.c`, con las comprobaciones que hace el código
        // compilado antes de cada llamada. Los búferes viven hasta la espera: lo exige el tipo.
        let r: [u64; 2] = unsafe {
            match op {
                IoOp::Open => [mas(osir_io_open(v.p, v.n as i64, a(0) as u32, err)), 0],
                IoOp::Size => [osir_io_size(fd, err), 0],
                IoOp::Preallocate => [osir_io_preallocate(fd, a(1)) as u64, 0],
                IoOp::Map | IoOp::MapOut => {
                    if let Some(i) = self.proyectadas.iter().position(|x| x.0 == *vista) {
                        let vieja = self.proyectadas.swap_remove(i).1;
                        osir_io_unmap(vieja.p, vieja.n);
                    }
                    let f = if *op == IoOp::Map { osir_io_map } else { osir_io_map_out };
                    let p = f(fd, a(1), a(2), err);
                    *v = Vista { p, n: if e == 0 { a(2) } else { 0 } };
                    self.proyectadas.push((*vista, *v));
                    [e as u64, 0]
                }
                IoOp::Read => [osir_io_read(fd, v.p, a(1), v.n, err), 0],
                IoOp::ReadStart => [osir_io_read_start(fd, v.p, a(1), cabe(a(2))?), 0],
                IoOp::ReadAhead => [osir_io_read_ahead(fd, v.p, a(1), cabe(a(2))?), 0],
                IoOp::ReadWait => [osir_io_read_wait(a(0), v.p, err), 0],
                IoOp::Write => [osir_io_write(fd, v.p, v.n, err), 0],
                IoOp::WriteStart => [osir_io_write_start(fd, v.p, cabe(a(1))?), 0],
                IoOp::PwriteStart => [osir_io_pwrite_start(fd, v.p, a(1), cabe(a(2))?), 0],
                IoOp::WriteWait => [osir_io_write_wait(a(0), v.p, err), 0],
                IoOp::Post | IoOp::ReadSome | IoOp::WriteSome => {
                    let (at, n) = (cabe(a(1))?, a(2));
                    if n > v.n - at {
                        return Err(Trampa::Indice);
                    }
                    let p = v.p.add(at as usize);
                    [match op {
                        IoOp::Post => osir_io_post(fd, p, n, err),
                        IoOp::ReadSome => osir_io_read_some(fd, p, n, err),
                        _ => osir_io_write_some(fd, p, n, err),
                    }, 0]
                }
                IoOp::Poll => [osir_io_poll(v.p as *mut u64, cabe(a(0))?, a(1), err), 0],
                IoOp::Flush => [osir_io_flush(fd) as u64, 0],
                IoOp::Listen => {
                    let mut puerto = 0u32;
                    let fd = osir_io_listen(a(0) as u32, a(1) as u32, &mut puerto, err);
                    [mas(fd), puerto as u64]
                }
                IoOp::Accept => [mas(osir_io_accept(fd, err)), 0],
                IoOp::Connect => [mas(osir_io_connect(a(0) as u32, a(1) as u32, a(2), err)), 0],
                IoOp::Clock => [osir_io_clock(), 0],
                IoOp::Close => [osir_io_close(fd) as u64, 0],
                IoOp::ReadAt | IoOp::Allgather | IoOp::AllgatherStart | IoOp::AllgatherWait | IoOp::Stream => unreachable!("se rechazan al preparar el programa"),
            }
        };
        // El código de error, si lo da aparte, es siempre el último número.
        let n = salen.len();
        for (i, &d) in salen.iter().enumerate() {
            let x = if i + 1 == n && n > 1 { e as u64 } else { r[i] };
            unsafe { *regs.add(d as usize) = x };
        }
        Ok(())
    }

    /// Llama a la función `f` con los argumentos de la llamada `k` y deja lo que dé en `d`.
    ///
    /// # Safety
    /// Como [`Marcha::io`], y `f` tiene la firma de la llamada.
    unsafe fn llama(&self, f: Direccion, k: usize, d: u16, regs: *mut u64, vistas: *const Vista) {
        let n = &self.partes.nativas[k];
        let r = Registros::de(n.args.iter().map(|x| match *x {
            De::R(r, k) => Dado::Escalar(k, unsafe { *regs.add(r as usize) }),
            De::V(v) => {
                let v = unsafe { *vistas.add(v as usize) };
                Dado::Slice(v.p, v.n)
            }
        }));
        unsafe { *regs.add(d as usize) = r.llama(f.0, n.retorno) };
    }

    /// Una llamada a una función que ya estaba compilada al empezar.
    ///
    /// # Safety
    /// Como [`Marcha::llama`].
    pub unsafe fn directa(&self, k: usize, d: u16, regs: *mut u64, vistas: *const Vista) {
        if let Ok(f) = self.partes.nativas[k].f {
            unsafe { self.llama(f, k, d, regs, vistas) };
        }
    }

    /// Si la función ya está compilada, la llama y devuelve `true`. Si no, prepara lo que haga
    /// falta para interpretarla y deshacerla. `sigue`: la instrucción que va detrás de la llamada.
    ///
    /// # Safety
    /// Como [`Marcha::llama`].
    pub unsafe fn tantea(&mut self, k: usize, d: u16, sigue: usize, regs: *mut u64, vistas: *const Vista) -> bool {
        let n = &self.partes.nativas[k];
        let bytes = |&(v, b): &(u16, usize)| unsafe { (*vistas.add(v as usize)).n } * b as u64;
        let mut hay = self.llegada.funciones.get();
        if hay.is_none() {
            let total: u64 = n.escribe.iter().map(bytes).sum();
            if total > COPIADO - self.copiado {
                hay = Some(self.llegada.funciones.wait());
            } else {
                self.copiado += total;
            }
        }
        match hay {
            Some(Some(fs)) => {
                let f = n.f.unwrap_or_else(|i| fs[i]);
                unsafe { self.llama(f, k, d, regs, vistas) };
                return true;
            }
            // Se queda interpretada: no hay nada que deshacer.
            Some(None) => return false,
            None => {}
        }
        self.copias.resize_with(self.copias.len().max(n.escribe.len()), Vec::new);
        for (c, x) in self.copias.iter_mut().zip(&n.escribe) {
            let p = unsafe { (*vistas.add(x.0 as usize)).p };
            c.clear();
            c.extend_from_slice(unsafe { std::slice::from_raw_parts(p, bytes(x) as usize) });
        }
        self.tanteo = Some(Tanteo { nativa: k, d, sigue });
        false
    }

    /// La llamada interpretada ha acabado.
    pub fn acaba(&mut self) {
        self.tanteo = None;
    }

    /// Deshace la llamada a medias, la hace en nativo y dice por dónde se sigue.
    ///
    /// # Safety
    /// Como [`Marcha::llama`].
    pub unsafe fn cambia(&mut self, regs: *mut u64, vistas: *const Vista) -> Option<usize> {
        let t = self.tanteo.take()?;
        let n = &self.partes.nativas[t.nativa];
        for (c, x) in self.copias.iter().zip(&n.escribe) {
            // SAFETY: la vista es la misma que al copiarla, y nadie más la usa.
            unsafe { c.as_ptr().copy_to_nonoverlapping((*vistas.add(x.0 as usize)).p, c.len()) };
        }
        let fs = self.llegada.funciones.get()?.as_ref()?;
        let f = n.f.unwrap_or_else(|i| fs[i]);
        unsafe { self.llama(f, t.nativa, t.d, regs, vistas) };
        Some(t.sigue)
    }
}

/// # Safety
/// `p` viene de [`osir_io_alloc`].
unsafe fn libera(p: *mut u8) {
    unsafe extern "C" {
        fn free(p: *mut c_void);
    }
    unsafe { free(p.cast()) }
}
