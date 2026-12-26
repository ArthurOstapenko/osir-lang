//! Memoria para el código que se genera. Nunca se puede escribir y ejecutar a la vez.
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;

const LEE: c_int = 1;
const ESCRIBE: c_int = 2;
const EJECUTA: c_int = 4;
const PRIVADA: c_int = 2;

#[cfg(target_os = "macos")]
mod so {
    use super::*;
    pub const ANONIMA: c_int = 0x1000;
    pub const JIT: c_int = 0x800;
    unsafe extern "C" {
        pub fn pthread_jit_write_protect_np(si: c_int);
        pub fn sys_icache_invalidate(desde: *mut c_void, n: usize);
    }
}
#[cfg(not(target_os = "macos"))]
mod so {
    use super::*;
    pub const ANONIMA: c_int = 0x20;
}

unsafe extern "C" {
    fn mmap(donde: *mut c_void, n: usize, prot: c_int, modo: c_int, fd: c_int, desde: i64) -> *mut c_void;
    fn munmap(p: *mut c_void, n: usize) -> c_int;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    fn mprotect(p: *mut c_void, n: usize, prot: c_int) -> c_int;
}

/// Código ya listo para ejecutarse.
pub struct Memoria {
    base: *mut u8,
    tam: usize,
}
// SAFETY: después de crearla solo se ejecuta.
unsafe impl Send for Memoria {}
unsafe impl Sync for Memoria {}

impl Memoria {
    /// Una copia ejecutable de `codigo`, o `None` si el sistema no deja.
    pub fn con(codigo: &[u8]) -> Option<Memoria> {
        let tam = codigo.len();
        if tam == 0 {
            return None;
        }
        // SAFETY: memoria nueva, que solo tiene quien la pide.
        unsafe {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let (prot, modo) = (LEE | ESCRIBE | EJECUTA, PRIVADA | so::ANONIMA | so::JIT);
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let (prot, modo) = (LEE | ESCRIBE, PRIVADA | so::ANONIMA);
            let p = mmap(null_mut(), tam, prot, modo, -1, 0);
            if p as isize == -1 {
                return None;
            }
            let m = Memoria { base: p.cast(), tam };
            // En `MAP_JIT`, el permiso de escribir es de este hilo y se quita antes de ejecutar.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            so::pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(codigo.as_ptr(), m.base, tam);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                so::pthread_jit_write_protect_np(1);
                so::sys_icache_invalidate(p, tam);
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            if mprotect(p, tam, LEE | EJECUTA) != 0 {
                return None;
            }
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            sincroniza(m.base, tam);
            Some(m)
        }
    }

    pub fn en(&self, i: usize) -> *const u8 {
        assert!(i < self.tam);
        // SAFETY: está dentro.
        unsafe { self.base.add(i) }
    }
}

impl Drop for Memoria {
    fn drop(&mut self) {
        // SAFETY: es lo que dio `mmap`, y quien ejecuta el código tiene prestada la memoria.
        unsafe { munmap(self.base.cast(), self.tam) };
    }
}

/// En ARM64, la CPU no ve las instrucciones nuevas hasta que se lo dicen.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe fn sincroniza(p: *const u8, n: usize) {
    use std::arch::asm;
    let ctr: u64;
    unsafe { asm!("mrs {}, ctr_el0", out(reg) ctr) };
    let (datos, instr) = (4usize << (ctr >> 16 & 15), 4usize << (ctr & 15));
    let (desde, hasta) = (p as usize, p as usize + n);
    for a in (desde & !(datos - 1)..hasta).step_by(datos) {
        unsafe { asm!("dc cvau, {}", in(reg) a) };
    }
    unsafe { asm!("dsb ish") };
    for a in (desde & !(instr - 1)..hasta).step_by(instr) {
        unsafe { asm!("ic ivau, {}", in(reg) a) };
    }
    unsafe { asm!("dsb ish", "isb") };
}
