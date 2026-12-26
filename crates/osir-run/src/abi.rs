//! Llamadas a funciones ya compiladas con una firma que solo se conoce al ejecutar. Los
//! argumentos se reparten como manda la ABI de C en ARM64 y en x86-64 (System V): los enteros
//! y los reales llenan cada uno sus registros y lo que no cabe va a la pila, en orden.
use crate::{Firma, K, Param};
use std::ffi::c_void;

const ENTEROS: usize = if cfg!(target_arch = "aarch64") { 8 } else { 6 };
const REALES: usize = 8;
/// Palabras de la pila que se pasan siempre que hace falta alguna. Las que sobran no las lee nadie.
const PILA: usize = 32;

/// Los argumentos de una llamada.
pub struct Registros {
    enteros: [u64; ENTEROS],
    reales: [f64; REALES],
    pila: [u8; 8 * PILA],
    /// Cuántos hay de cada clase, y los bytes de la pila.
    usados: (usize, usize, usize),
    cabe: bool,
}

/// Lo que se da a un parámetro: un valor, o la dirección y la longitud de un slice.
pub enum Dado {
    Escalar(K, u64),
    Slice(*const u8, u64),
}

/// Si se puede llamar desde C: devuelve un valor como mucho y sus parámetros caben.
pub fn admite(f: &Firma) -> bool {
    let vacios = f.params.iter().map(|p| match p {
        Param::Escalar { k, .. } => Dado::Escalar(*k, 0),
        Param::Slice { .. } => Dado::Slice(std::ptr::null(), 0),
    });
    f.retornos.len() <= 1 && Registros::de(vacios).cabe
}

impl Registros {
    pub fn de(args: impl IntoIterator<Item = Dado>) -> Registros {
        let mut r =
            Registros { enteros: [0; ENTEROS], reales: [0.0; REALES], pila: [0; 8 * PILA], usados: (0, 0, 0), cabe: true };
        for a in args {
            match a {
                Dado::Escalar(k, v) => r.pon(v, k),
                Dado::Slice(p, n) => {
                    r.pon(p as u64, K::U64);
                    r.pon(n, K::I64);
                }
            }
        }
        r
    }

    fn pon(&mut self, v: u64, k: K) {
        let (e, x, p) = &mut self.usados;
        if k.float() && *x < REALES {
            // Un `float` ocupa la mitad baja del registro.
            self.reales[*x] = f64::from_bits(v);
            *x += 1;
        } else if !k.float() && *e < ENTEROS {
            self.enteros[*e] = v;
            *e += 1;
        } else {
            // Apple no redondea a 8 bytes los argumentos de la pila en ARM64.
            let hueco = if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) { k.bytes() } else { 8 };
            let en = p.next_multiple_of(hueco);
            *p = en + hueco;
            match self.pila.get_mut(en..en + hueco) {
                Some(s) => s.copy_from_slice(&v.to_le_bytes()[..hueco]),
                None => self.cabe = false,
            }
        }
    }

    /// El valor devuelto, como lo guarda un registro de tipo `k`; 0 si no devuelve nada.
    ///
    /// # Safety
    /// `f` tiene que ser una función de C con estos parámetros que devuelve un `k`, o nada.
    ///
    /// # Panics
    /// Si los argumentos no caben ([`admite`]).
    pub unsafe fn llama(&self, f: *const c_void, k: Option<K>) -> u64 {
        assert!(self.cabe, "demasiados parámetros");
        let e = &self.enteros;
        let x = &self.reales;
        let p = |i: usize| u64::from_le_bytes(self.pila[8 * i..8 * i + 8].try_into().unwrap());
        macro_rules! tipo { ($t:ty, $i:literal) => { $t }; }
        macro_rules! con {
            ($r:ty; $($e:literal)*; $($x:literal)*; $($p:literal)*) => {{
                type F = unsafe extern "C" fn($(tipo!(u64, $e),)* $(tipo!(f64, $x),)* $(tipo!(u64, $p),)*) -> $r;
                // SAFETY: lo garantiza quien llama. Pasar registros y pila de más no afecta.
                unsafe { std::mem::transmute::<*const c_void, F>(f)($(e[$e],)* $(x[$x],)* $(p($p),)*) }
            }};
        }
        #[cfg(target_arch = "aarch64")]
        macro_rules! llama { ($r:ty; $($p:literal)*) => { con!($r; 0 1 2 3 4 5 6 7; 0 1 2 3 4 5 6 7; $($p)*) }; }
        #[cfg(not(target_arch = "aarch64"))]
        macro_rules! llama { ($r:ty; $($p:literal)*) => { con!($r; 0 1 2 3 4 5; 0 1 2 3 4 5 6 7; $($p)*) }; }
        macro_rules! pila { ($r:ty) => { if self.usados.2 == 0 { llama!($r;) } else { llama!($r;
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31) } }; }
        // Los bits que no son del tipo pueden valer cualquier cosa.
        match k {
            Some(k) if k.float() => k.normaliza(pila!(f64).to_bits()),
            Some(k) => k.normaliza(pila!(u64)),
            None => {
                pila!(());
                0
            }
        }
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// La llamada tiene que repartir los argumentos como el compilador de C: con registros de
    /// sobra, con los enteros agotados, con los reales agotados y con tamaños mezclados.
    #[test]
    fn reparte_los_argumentos_como_c() {
        #[allow(clippy::too_many_arguments)]
        extern "C" fn mezcla(
            a: i8, b: f32, c: u64, d: f64, e: bool, f: i16, g: u32, h: i64, i: u8, j: i32,
            k: i8, l: u16, m: bool, n: f32, o: f32, p: f64, q: f32, r: f32, s: f64, t: f32,
            u: f64, v: i8, w: i64, x: u8, y: f32,
        ) -> f64 {
            let ns = [a as f64, b as f64, c as f64, d, e as u8 as f64, f as f64, g as f64, h as f64, i as f64,
                j as f64, k as f64, l as f64, m as u8 as f64, n as f64, o as f64, p, q as f64, r as f64, s,
                t as f64, u, v as f64, w as f64, x as f64, y as f64];
            ns.iter().fold(0.0, |s, n| s * 3.0 + n)
        }
        extern "C" fn negativo(a: i16) -> i16 {
            -a
        }
        use K::*;
        let ks = [I8, F32, U64, F64, Bool, I16, U32, I64, U8, I32, I8, U16, Bool, F32, F32, F64, F32, F32, F64, F32,
            F64, I8, I64, U8, F32];
        let ns = [-5.0, 1.5, 7.0, -2.25, 1.0, -300.0, 4e9, -9.0, 200.0, -70000.0, -128.0, 65535.0, 1.0, 0.5, -8.0,
            3.25, 6.0, 7.5, -1.0, 2.5, 9.75, -1.0, -4.0, 255.0, 0.125];
        let r = Registros::de(ks.into_iter().zip(ns).map(|(k, n)| {
            let n: f64 = n;
            Dado::Escalar(k, match k {
                F32 => (n as f32).to_bits() as u64,
                F64 => n.to_bits(),
                k if k.signed() => n as i64 as u64,
                _ => n as u64,
            })
        }));
        assert!(r.cabe && r.usados.0 == ENTEROS && r.usados.1 == REALES && r.usados.2 > 0);
        let v = unsafe { r.llama(mezcla as *const c_void, Some(F64)) };
        assert_eq!(f64::from_bits(v), ns.iter().fold(0.0, |s, n| s * 3.0 + n));
        let r = Registros::de([Dado::Escalar(I16, 300)]);
        assert_eq!(unsafe { r.llama(negativo as *const c_void, Some(I16)) }, -300i64 as u64);
        assert!(!Registros::de((0..ENTEROS + PILA + 1).map(|_| Dado::Escalar(U64, 0))).cabe);
    }
}
