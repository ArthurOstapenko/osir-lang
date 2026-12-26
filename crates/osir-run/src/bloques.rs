//! Bucles por bloques: cada operación del cuerpo se hace sobre [`ANCHO`] vueltas seguidas
//! con una función ya compilada (`ops::Varios`), en vez de vuelta a vuelta. Vale para los
//! bucles que el lenguaje declara independientes (`par_for`, `par_map`,
//! `par_map_reduce`) y para `fold`, si su cuerpo no tiene otros bucles.
//!
//! De un `gamma` se hacen las dos ramas y después se elige. Lo que puede atrapar solo cuenta en
//! las vueltas que entran en su rama, y una rama en la que no entra ninguna se salta.
use crate::Trampa;
use crate::maquina::Vista;
use crate::ops::{self, Entero, Escalar, K, Reduce, Varios, segun_cpu};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Vueltas por bloque: los valores intermedios de un cuerpo normal caben en la L1.
pub const ANCHO: usize = 256;
/// Punteros de una operación: hasta tres operandos y el resultado.
pub type Hueco = u16;

#[derive(Clone, Copy)]
pub enum Paso {
    /// El hueco apunta a `vista[base + i]`, sin copiar.
    Seguido { h: Hueco, vista: u16, base: u16, bytes: u8 },
    /// `h[i] = vista[indices[i]]`, con índices `u64`.
    Salteado { h: Hueco, vista: u16, indices: Hueco, bytes: u8 },
    /// `h[i] = registro + i`.
    Cuenta { h: Hueco, desde: u16, k: K },
    /// Usa los `n` primeros operandos de `de`.
    Opera { h: Hueco, f: Varios, de: [Hueco; 3], n: u8, atrapa: bool },
    /// Empieza una rama: `m[i] = (cond[i] != no) && dentro[i]`. Si no entra ninguna vuelta, sigue
    /// en el paso `salta`.
    Rama { m: Hueco, cond: Hueco, no: bool, dentro: Option<Hueco>, salta: u16 },
    /// Acaba la rama `m`. Solo existe mientras se traduce.
    Fin { m: Hueco },
    /// `h[i] = si[i] ? a[i] : b[i]`, con las máscaras de las dos ramas.
    Une { h: Hueco, si: Hueco, no: Hueco, a: Hueco, b: Hueco, bytes: u8 },
    /// Como `Seguido`, `Salteado` y `Opera`, en la rama `m`: fuera de ella nada atrapa.
    SeguidoSi { h: Hueco, vista: u16, base: u16, bytes: u8, m: Hueco },
    SalteadoSi { h: Hueco, vista: u16, indices: Hueco, bytes: u8, m: Hueco },
    /// `bytes`: los de cada operando (0 si no lo hay) y los del resultado.
    OperaSi { h: Hueco, f: Varios, de: [Hueco; 3], que: Que, bytes: [u8; 4], m: Hueco },
}
// Un bloque corto se nota en lo que ocupan sus pasos.
const _: () = assert!(size_of::<Paso>() <= 24);

/// Por qué una operación de una rama no se hace como las demás. Las caras tardan tanto que
/// compensa hacer solo las vueltas que entran.
#[derive(Clone, Copy, PartialEq)]
pub enum Que {
    Atrapa,
    Cara,
    CaraYAtrapa,
}

/// Se hace una vez, al entrar en el bucle, y solo si da alguna vuelta.
#[derive(Clone, Copy)]
pub enum Entrada {
    /// El mismo valor en todas las vueltas.
    Rellena { h: Hueco, reg: u16, k: K },
    /// `vista[registro]` en todas las vueltas.
    RellenaDe { h: Hueco, vista: u16, reg: u16, k: K },
}

#[derive(Clone, Copy)]
pub enum Salida {
    /// `vista[i] = h[i]`. `directa`: el último paso ya escribe en la vista.
    Escribe { h: Hueco, vista: u16, bytes: u8, directa: bool },
    Reduce { h: Hueco, f: Reduce },
    /// `acc += a[i] * b[i]` con licencia para reasociar.
    Producto { a: Hueco, b: Hueco, f: Escalar },
}

pub struct Bloque {
    /// Registros con el principio y el final del recorrido; `signo`, cómo compararlos.
    pub desde: u16,
    pub hasta: u16,
    pub signo: bool,
    pub entradas: Vec<Entrada>,
    pub pasos: Vec<Paso>,
    pub salidas: Vec<Salida>,
    /// Hueco → su sitio en el taller, en bloques de `ANCHO` palabras (`None`: apunta a una vista).
    pub sitio: Vec<Option<u16>>,
    pub sitios: usize,
    /// Si hay algún `Paso::Rama`.
    pub ramas: bool,
}

const MAX_HUECOS: usize = 64;
/// Huecos que caben sin reservar memoria en cada entrada al bucle.
pub fn cabe(huecos: usize) -> bool {
    huecos <= MAX_HUECOS
}

/// # Safety
/// `RAMAS` es `b.ramas`. Los registros, vistas y huecos de `b` existen, el taller tiene
/// `b.sitios * ANCHO` palabras y las vistas apuntan a memoria válida para el tipo con que se leen.
#[inline(never)]
pub unsafe fn ejecuta<const RAMAS: bool>(
    b: &Bloque,
    r: *const u64,
    vistas: *const Vista,
    taller: *mut u64,
    acc: u64,
    para: &AtomicBool,
) -> Result<u64, Trampa> {
    let reg = |i: u16| unsafe { *r.add(i as usize) };
    let vista = |i: u16| unsafe { *vistas.add(i as usize) };
    let (desde, hasta) = (reg(b.desde), reg(b.hasta));
    if if b.signo { desde as i64 >= hasta as i64 } else { desde >= hasta } {
        return Ok(acc);
    }
    let total = hasta.wrapping_sub(desde);
    let mut acc = acc;
    let mut p = [std::ptr::null_mut::<u8>(); MAX_HUECOS];
    for (h, s) in b.sitio.iter().enumerate() {
        if let Some(s) = s {
            p[h] = unsafe { taller.add(*s as usize * ANCHO) } as *mut u8;
        }
    }
    // Sin valores intermedios, los trozos solo sirven para mirar `para` de vez en cuando.
    let ancho = if b.sitios == 0 { 1 << 18 } else { ANCHO as u64 };
    for e in &b.entradas {
        let n = total.min(ANCHO as u64) as usize;
        match *e {
            Entrada::Rellena { h, reg: v, k } => unsafe { ops::rellena(p[h as usize], k, reg(v), n) },
            Entrada::RellenaDe { h, vista: v, reg: i, k } => {
                let (v, i) = (vista(v), reg(i));
                if i >= v.n {
                    return Err(Trampa::Indice);
                }
                unsafe { ops::rellena(p[h as usize], k, ops::lee(v.p.add(i as usize * k.bytes()), k), n) }
            }
        }
    }
    // Cuántas vueltas del bloque entran en cada rama, por el hueco de su máscara.
    let mut entran = [const { MaybeUninit::<u16>::uninit() }; MAX_HUECOS];
    let mut hechas = 0;
    while hechas < total {
        if hechas > 0 && para.load(Relaxed) {
            return Err(Trampa::Detenida);
        }
        let n = ancho.min(total - hechas);
        for s in &b.salidas {
            if let Salida::Escribe { h, vista: v, bytes, directa: true } = *s {
                p[h as usize] = unsafe { vista(v).p.add((hechas * bytes as u64) as usize) };
            }
        }
        let mut quedan = b.pasos.iter();
        while let Some(paso) = quedan.next() {
            // SAFETY: sin ningún `Rama` no hay máscaras, y los demás pasos nuevos usan una. Así
            // quien no tiene ramas no paga nada por ellas.
            unsafe {
                std::hint::assert_unchecked(
                    RAMAS || matches!(paso, Paso::Seguido { .. } | Paso::Salteado { .. } | Paso::Cuenta { .. } | Paso::Opera { .. }),
                )
            };
            match *paso {
                Paso::Seguido { h, vista: v, base, bytes } => {
                    let v = vista(v);
                    // Si la suma da la vuelta, el primer índice ya queda fuera del slice.
                    let i = reg(base).wrapping_add(desde).wrapping_add(hechas);
                    if i > v.n || n > v.n - i {
                        return Err(Trampa::Indice);
                    }
                    p[h as usize] = unsafe { v.p.add((i * bytes as u64) as usize) };
                }
                Paso::Salteado { h, vista: v, indices, bytes } => {
                    let v = vista(v);
                    let ok = unsafe {
                        let (d, i) = (p[h as usize], p[indices as usize] as *const u64);
                        match bytes {
                            1 => junta::<u8>(d, v, i, n as usize),
                            2 => junta::<u16>(d, v, i, n as usize),
                            4 => junta::<u32>(d, v, i, n as usize),
                            _ => junta::<u64>(d, v, i, n as usize),
                        }
                    };
                    if !ok {
                        return Err(Trampa::Indice);
                    }
                }
                Paso::Cuenta { h, desde: x, k } => unsafe {
                    ops::cuenta(p[h as usize], k, reg(x).wrapping_add(desde).wrapping_add(hechas), n as usize)
                },
                Paso::Opera { h, f, de, atrapa, .. } => {
                    let de = [p[de[0] as usize] as *const u8, p[de[1] as usize], p[de[2] as usize]];
                    if unsafe { f(p[h as usize], de, n as usize) } && atrapa {
                        return Err(Trampa::Aritmetica);
                    }
                }
                Paso::Rama { m, cond, no, dentro, salta } => {
                    let dentro = dentro.map(|x| p[x as usize] as *const u8);
                    let cuantas = unsafe { segun_cpu!(mascara, mascara_avx2)(p[m as usize], p[cond as usize], no, dentro, n as usize) };
                    entran[m as usize].write(cuantas);
                    if cuantas == 0 {
                        quedan = b.pasos[salta as usize..].iter();
                    }
                }
                Paso::Fin { .. } => unreachable!("`reparte` los quita"),
                Paso::Une { h, si, no, a, b, bytes } => unsafe {
                    let (d, x, y) = (p[h as usize], p[a as usize], p[b as usize]);
                    // Las dos ramas han empezado antes. La que se ha saltado no tiene valores.
                    let (si_, no_) = (entran[si as usize].assume_init(), entran[no as usize].assume_init());
                    if no_ == 0 || si_ == 0 {
                        let de = if no_ == 0 { x } else { y };
                        std::ptr::copy_nonoverlapping(de, d, n as usize * bytes as usize);
                    } else {
                        let m = p[si as usize];
                        match bytes {
                            1 => segun_cpu!(elige, elige_avx2, u8)(d, m, x, y, n as usize),
                            2 => segun_cpu!(elige, elige_avx2, u16)(d, m, x, y, n as usize),
                            4 => segun_cpu!(elige, elige_avx2, u32)(d, m, x, y, n as usize),
                            _ => segun_cpu!(elige, elige_avx2, u64)(d, m, x, y, n as usize),
                        }
                    }
                },
                Paso::SeguidoSi { h, vista: v, base, bytes, m } => {
                    let v = vista(v);
                    let i = reg(base).wrapping_add(desde).wrapping_add(hechas);
                    let bytes = bytes as usize;
                    if i <= v.n && n <= v.n - i {
                        p[h as usize] = unsafe { v.p.add(i as usize * bytes) };
                        continue;
                    }
                    // Alguna vuelta se sale: se copian solo las que entran en la rama.
                    let d = unsafe { taller.add(b.sitio[h as usize].unwrap() as usize * ANCHO) } as *mut u8;
                    p[h as usize] = d;
                    let fuera = unsafe {
                        std::ptr::write_bytes(d, 0, n as usize * bytes);
                        tramos(p[m as usize], n as usize, |j, k| {
                            let i = i.wrapping_add(j as u64);
                            if i > v.n || k as u64 > v.n - i {
                                return true;
                            }
                            std::ptr::copy_nonoverlapping(v.p.add(i as usize * bytes), d.add(j * bytes), k * bytes);
                            false
                        })
                    };
                    if fuera {
                        return Err(Trampa::Indice);
                    }
                }
                Paso::SalteadoSi { h, vista: v, indices, bytes, m } => {
                    let v = vista(v);
                    let ok = unsafe {
                        let (d, i, m) = (p[h as usize], p[indices as usize] as *const u64, p[m as usize]);
                        match bytes {
                            1 => junta_si::<u8>(d, v, i, m, n as usize),
                            2 => junta_si::<u16>(d, v, i, m, n as usize),
                            4 => junta_si::<u32>(d, v, i, m, n as usize),
                            _ => junta_si::<u64>(d, v, i, m, n as usize),
                        }
                    };
                    if !ok {
                        return Err(Trampa::Indice);
                    }
                }
                Paso::OperaSi { h, f, de, que, bytes, m } => {
                    let de = [p[de[0] as usize] as *const u8, p[de[1] as usize], p[de[2] as usize]];
                    let d = p[h as usize];
                    let solo = que != Que::Atrapa && unsafe { (entran[m as usize].assume_init() as u64) < n };
                    let mal = unsafe {
                        if solo {
                            // Un `bool` sin calcular tiene que seguir siendo un `bool`.
                            std::ptr::write_bytes(d, 0, n as usize * bytes[3] as usize);
                        }
                        // Si atrapa, puede ser por una vuelta que no entra en la rama.
                        (solo || f(d, de, n as usize))
                            && tramos(p[m as usize], n as usize, |j, k| {
                                let mut x = de;
                                for (x, &b) in x.iter_mut().zip(&bytes) {
                                    *x = x.wrapping_add(j * b as usize);
                                }
                                f(d.add(j * bytes[3] as usize), x, k)
                            })
                    };
                    if mal {
                        return Err(Trampa::Aritmetica);
                    }
                }
            }
        }
        for s in &b.salidas {
            match *s {
                Salida::Escribe { directa: true, .. } => {}
                Salida::Escribe { h, vista: v, bytes, .. } => unsafe {
                    let d = vista(v).p.add((hechas * bytes as u64) as usize);
                    std::ptr::copy_nonoverlapping(p[h as usize], d, n as usize * bytes as usize);
                },
                Salida::Reduce { h, f } => {
                    let (v, mal) = unsafe { f(acc, p[h as usize], n as usize) };
                    if mal {
                        return Err(Trampa::Aritmetica);
                    }
                    acc = v;
                }
                Salida::Producto { a, b, f } => acc = unsafe { f(acc, p[a as usize], p[b as usize], n as usize) },
            }
        }
        hechas += n;
    }
    Ok(acc)
}

/// # Safety
/// `d` e `i` valen para `n` elementos; `v` apunta a `v.n` elementos de `T`.
unsafe fn junta<T: Copy>(d: *mut u8, v: Vista, i: *const u64, n: usize) -> bool {
    let mut fuera = false;
    for j in 0..n {
        fuera |= unsafe { *i.add(j) } >= v.n;
    }
    if fuera {
        return false;
    }
    for j in 0..n {
        unsafe { *(d as *mut T).add(j) = *(v.p as *const T).add(*i.add(j) as usize) }
    }
    true
}

/// Como [`junta`], pero solo atrapa si se sale una vuelta de la rama `m`.
///
/// # Safety
/// Como [`junta`], y `m` vale para `n` vueltas.
unsafe fn junta_si<T: Copy>(d: *mut u8, v: Vista, i: *const u64, m: *const u8, n: usize) -> bool {
    unsafe {
        if junta::<T>(d, v, i, n) {
            return true;
        }
        let bytes = size_of::<T>();
        std::ptr::write_bytes(d, 0, n * bytes);
        !tramos(m, n, |j, k| !junta::<T>(d.add(j * bytes), v, i.add(j), k))
    }
}

/// Lo que hacen las máscaras, en funciones propias: metido en [`ejecuta`], LLVM a veces deja de
/// vectorizarlo. En x86-64, cada una también con AVX2.
macro_rules! suelta {
    ($(#[$doc:meta])* unsafe fn $n:ident / $avx2:ident $(<$t:ident: $l:ident>)? ($($a:ident: $ta:ty),*) $(-> $r:ty)? $cuerpo:block) => {
        $(#[$doc])*
        #[inline(never)]
        unsafe fn $n$(<$t: $l>)?($($a: $ta),*) $(-> $r)? $cuerpo

        $(#[$doc])*
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $avx2$(<$t: $l>)?($($a: $ta),*) $(-> $r)? $cuerpo
    };
}
suelta! {
    /// Escribe la máscara de una rama y devuelve cuántas vueltas entran.
    ///
    /// # Safety
    /// Todos los punteros valen para `n` vueltas, y `cond` y `dentro` apuntan a `bool`.
    unsafe fn mascara / mascara_avx2(m: *mut u8, cond: *const u8, no: bool, dentro: Option<*const u8>, n: usize) -> u16 {
        let mut cuantas = 0;
        for j in 0..n {
            unsafe {
                let v = (*cond.add(j) ^ no as u8) & dentro.map_or(1, |x| *x.add(j));
                *m.add(j) = v;
                cuantas += v as u16;
            }
        }
        cuantas
    }
}
suelta! {
    /// `d[i] = m[i] ? x[i] : y[i]`. Con un `if`, LLVM elige el puntero y lo hace de uno en uno; así lo
    /// vectoriza.
    ///
    /// # Safety
    /// Los punteros valen para `n` vueltas, con valores de tipo `T` menos en `m`, que son `bool`.
    unsafe fn elige / elige_avx2<T: Entero>(d: *mut u8, m: *const u8, x: *const u8, y: *const u8, n: usize) {
        let (d, x, y) = (d as *mut T, x as *const T, y as *const T);
        for j in 0..n {
            unsafe {
                let (a, b) = (*x.add(j), *y.add(j));
                *d.add(j) = b.x(a.x(b).y(T::de(*m.add(j) as u64).w_neg()));
            }
        }
    }
}

/// Llama a `f(principio, cuántas)` con cada tramo de vueltas seguidas que entran en la rama, hasta
/// que una dé `true`.
///
/// # Safety
/// `m` vale para `n` vueltas.
unsafe fn tramos(m: *const u8, n: usize, mut f: impl FnMut(usize, usize) -> bool) -> bool {
    let entra = |j: usize| unsafe { *m.add(j) != 0 };
    let mut j = 0;
    while j < n {
        if !entra(j) {
            j += 1;
            continue;
        }
        let desde = j;
        while j < n && entra(j) {
            j += 1;
        }
        if f(desde, j - desde) {
            return true;
        }
    }
    false
}
