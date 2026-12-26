//! Bytecode de registros y el bucle que lo ejecuta.
use crate::Trampa;
use crate::bloques::{self, Bloque};
use crate::ops::{K, Uno};
use crate::programa::Marcha;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cod {
    Nada,
    Fin,
    Atrapa,
    /// `d = a`.
    Mueve,
    /// `pc = k`.
    Salta,
    /// `si !a: pc = k`, y las comparaciones que lleva dentro: salta si `a op b` es falso.
    SiNo,
    SiNoIgual,
    SiNoDistinto,
    SiNoMenorU,
    SiNoMenorIgualU,
    SiNoMenorS,
    SiNoMenorIgualS,
    /// `d += 1; si d != b: pc = k`.
    Repite,
    /// Una operación de `ops`: `d = f[k](a, b, c)`.
    Llama,
    Add64,
    Sub64,
    Mul64,
    /// `d = a * b + c`.
    MulAdd64,
    Add32,
    Sub32,
    Mul32,
    MulAdd32,
    AddS32,
    SubS32,
    MulS32,
    And,
    Or,
    Xor,
    Shl64,
    Shr64,
    Shl32,
    Shr32,
    DivU,
    RemU,
    Igual,
    Distinto,
    MenorU,
    MenorIgualU,
    MenorS,
    MenorIgualS,
    /// `d = a ? b : c`.
    Elige,
    AddF32,
    SubF32,
    MulF32,
    /// `d = c + a * b`, con sus dos redondeos.
    MulAddF32,
    AddF64,
    SubF64,
    MulF64,
    MulAddF64,
    /// `d = vista[b][a + c]`, con límites.
    LeeU8,
    LeeS8,
    LeeU16,
    LeeS16,
    LeeU32,
    LeeS32,
    Lee64,
    /// Ocho bytes seguidos desde `vista[b][a + c]`, sin alinear: el primero, en los bits bajos.
    LeePalabra,
    PonPalabra,
    /// `vista[b][a + c] = d`, con límites.
    Pon8,
    Pon16,
    Pon32,
    Pon64,
    /// `d = len(vista[b])`.
    Longitud,
    /// `vista[d] = buffer nuevo de a elementos de k bytes, a cero`. Con `b`, para `io.*`.
    Reserva,
    /// `vista[d] = vista[b][a..a + c]`.
    Parte,
    /// `vista[d] = vista[b]` con elementos de `k` bytes en vez de `a`.
    Mira,
    /// Ejecuta `bloques[k]` con el acumulador en `d`.
    Bloque,
    /// La operación de entrada y salida `k` ([`crate::programa`]).
    Es,
    /// `d` = la llamada `k` a una función compilada.
    Nativa,
    /// Si la función de la llamada `a` ya está compilada, `d` = llamarla y `pc = k`. Si no, lo
    /// que sigue hasta `Acaba` es la misma función interpretada.
    Tantea,
    Acaba,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Ins {
    pub cod: Cod,
    pub d: u16,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub k: i32,
}

impl Ins {
    pub fn new(cod: Cod, d: u16, a: u16, b: u16, c: u16, k: i32) -> Ins {
        Ins { cod, d, a, b, c, k }
    }

    /// Registros que lee.
    pub fn lee(&self) -> impl Iterator<Item = u16> {
        use Cod::*;
        let Ins { d, a, b, c, .. } = *self;
        let v: [Option<u16>; 3] = match self.cod {
            Nada | Fin | Atrapa | Salta | Longitud | Mira | Acaba => [None; 3],
            // Lo cuenta quien lo emite.
            Es | Nativa | Tantea => [None; 3],
            Mueve | SiNo | Reserva => [Some(a), None, None],
            SiNoIgual | SiNoDistinto | SiNoMenorU | SiNoMenorIgualU | SiNoMenorS | SiNoMenorIgualS => {
                [Some(a), Some(b), None]
            }
            Repite => [Some(d), Some(b), None],
            LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | LeePalabra | Parte => [Some(a), Some(c), None],
            Pon8 | Pon16 | Pon32 | Pon64 | PonPalabra => [Some(a), Some(c), Some(d)],
            // Lo demás que lee un bloque lo cuenta quien lo emite.
            Bloque => [Some(d), None, None],
            Llama | MulAdd64 | MulAdd32 | Elige | MulAddF32 | MulAddF64 => [Some(a), Some(b), Some(c)],
            _ => [Some(a), Some(b), None],
        };
        v.into_iter().flatten()
    }

    /// Registro que escribe.
    pub fn escribe(&self) -> Option<u16> {
        use Cod::*;
        match self.cod {
            Nada | Fin | Atrapa | Salta | SiNo | SiNoIgual | SiNoDistinto | SiNoMenorU | SiNoMenorIgualU
            | SiNoMenorS | SiNoMenorIgualS | Pon8 | Pon16 | Pon32 | Pon64 | PonPalabra | Reserva | Parte | Mira
            | Es | Acaba => None,
            _ => Some(self.d),
        }
    }

    pub fn salta(&self) -> bool {
        use Cod::*;
        matches!(
            self.cod,
            Salta | SiNo | SiNoIgual | SiNoDistinto | SiNoMenorU | SiNoMenorIgualU | SiNoMenorS | SiNoMenorIgualS
                | Repite
                | Tantea
        )
    }

    /// Nada pasa de un lado a otro de esta instrucción.
    pub fn corta(&self) -> bool {
        self.salta() || matches!(self.cod, Cod::Es | Cod::Nativa | Cod::Acaba)
    }

    /// Si nadie usa el resultado, se puede quitar.
    pub fn pura(&self) -> bool {
        use Cod::*;
        !self.salta()
            && self.escribe().is_some()
            && !matches!(
                self.cod,
                // Pueden atrapar (`Llama`, según la operación: quien la emite lo sabe).
                Llama | DivU | RemU | LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | LeePalabra | Bloque
                    | Nativa
            )
    }
}

/// `n` elementos seguidos en memoria.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Vista {
    pub p: *mut u8,
    pub n: u64,
}

pub fn lectura(k: K) -> Cod {
    match k {
        K::Bool | K::U8 => Cod::LeeU8,
        K::I8 => Cod::LeeS8,
        K::U16 => Cod::LeeU16,
        K::I16 => Cod::LeeS16,
        K::U32 | K::F32 => Cod::LeeU32,
        K::I32 => Cod::LeeS32,
        K::I64 | K::U64 | K::F64 => Cod::Lee64,
    }
}

pub fn escritura(k: K) -> Cod {
    match k.bytes() {
        1 => Cod::Pon8,
        2 => Cod::Pon16,
        4 => Cod::Pon32,
        _ => Cod::Pon64,
    }
}

/// Lo que cambia mientras se ejecuta, aparte de los registros.
pub struct Estado<'p> {
    pub vistas: Vec<Vista>,
    /// Buffers de `region.alloc`, uno por vista: si el bucle vuelve a pasar, se reutiliza.
    pub buffers: Vec<Vec<u64>>,
    /// Memoria de los valores intermedios de los bloques.
    pub taller: Vec<u64>,
    pub llamadas: &'p [Uno],
    pub bloques: &'p [Bloque],
    /// Si pasa a `true`, la ejecución acaba con `Trampa::Detenida`.
    pub para: &'p AtomicBool,
    /// Solo en un programa.
    pub marcha: Option<Marcha<'p>>,
    /// Instrucciones que quedan por interpretar antes de pasar el programa a código de la CPU; 0, si no
    /// se va a pasar.
    pub cuerda: isize,
    /// Con `CUENTA`, el bucle en que ha parado, que es por donde hay que seguir.
    pub caliente: Option<usize>,
}

impl<'p> Estado<'p> {
    /// Lo que hay que mirar en cada vuelta: dentro de una llamada que se puede cambiar, si ha llegado
    /// lo compilado.
    pub fn senal(&self) -> &'p AtomicBool {
        self.marcha.as_ref().map_or(self.para, |m| m.para())
    }
}

/// Con `CUENTA`, al acabarse `e.cuerda` termina con [`Trampa::Detenida`] al principio de una
/// vuelta, con todo en su sitio, y deja en `e.caliente` cuál.
///
/// # Safety
/// Empieza en `desde`, que existe. `cod` termina en `Fin`, sus saltos caen dentro, sus registros son menores que
/// `r.len()` y sus vistas, llamadas y bloques existen en `e`, que tiene `marcha` si los usa. Las vistas apuntan a
/// memoria válida y alineada para el tipo con el que se leen.
#[allow(unused_unsafe)] // Las macros de acceso se usan dentro y fuera de otros `unsafe`.
pub unsafe fn ejecuta<const CUENTA: bool>(cod: &[Ins], desde: usize, r: &mut [u64], e: &mut Estado) -> Result<(), Trampa> {
    let base = cod.as_ptr();
    let mut pc = unsafe { base.add(desde) };
    let regs = r.as_mut_ptr();
    let mut vistas = e.vistas.as_mut_ptr();
    let llamadas = e.llamadas.as_ptr();
    let mut para = e.senal();
    macro_rules! r {
        ($i:expr) => {
            unsafe { *regs.add($i as usize) }
        };
    }
    macro_rules! f {
        ($i:expr) => {
            f32::from_bits(r!($i) as u32)
        };
    }
    macro_rules! g {
        ($i:expr) => {
            f64::from_bits(r!($i))
        };
    }
    macro_rules! pon {
        ($i:expr, $v:expr) => {{
            let v: u64 = $v;
            unsafe { *regs.add($i as usize) = v }
        }};
    }
    macro_rules! sitio {
        ($i:expr, $t:ty) => {{
            let v = unsafe { &*vistas.add($i.b as usize) };
            let j = r!($i.a).wrapping_add(r!($i.c));
            if j >= v.n {
                return Err(Trampa::Indice);
            }
            unsafe { (v.p as *mut $t).add(j as usize) }
        }};
    }
    macro_rules! palabra {
        ($i:expr) => {{
            let v = unsafe { &*vistas.add($i.b as usize) };
            let j = r!($i.a).wrapping_add(r!($i.c));
            if j > v.n || v.n - j < 8 {
                return Err(Trampa::Indice);
            }
            unsafe { v.p.add(j as usize) }
        }};
    }
    macro_rules! ir {
        ($k:expr) => {{
            pc = unsafe { base.offset($k as isize) };
            continue;
        }};
    }
    macro_rules! una {
        () => {
        let i = unsafe { &*pc };
        match i.cod {
            Cod::Nada => {}
            Cod::Fin => return Ok(()),
            Cod::Atrapa => return Err(Trampa::de(i.k)),
            Cod::Mueve => pon!(i.d, r!(i.a)),
            Cod::Salta => ir!(i.k),
            Cod::SiNo => if r!(i.a) & 1 == 0 { ir!(i.k) },
            Cod::SiNoIgual => if r!(i.a) != r!(i.b) { ir!(i.k) },
            Cod::SiNoDistinto => if r!(i.a) == r!(i.b) { ir!(i.k) },
            Cod::SiNoMenorU => if r!(i.a) >= r!(i.b) { ir!(i.k) },
            Cod::SiNoMenorIgualU => if r!(i.a) > r!(i.b) { ir!(i.k) },
            Cod::SiNoMenorS => if r!(i.a) as i64 >= r!(i.b) as i64 { ir!(i.k) },
            Cod::SiNoMenorIgualS => if r!(i.a) as i64 > r!(i.b) as i64 { ir!(i.k) },
            Cod::Repite => {
                let v = r!(i.d).wrapping_add(1);
                pon!(i.d, v);
                if para.load(Relaxed) {
                    return Err(Trampa::Detenida);
                }
                if v != r!(i.b) {
                    if CUENTA {
                        e.cuerda -= unsafe { pc.offset_from(base) } - i.k as isize;
                        if e.cuerda <= 0 {
                            e.cuerda = 0;
                            e.caliente = Some(i.k as usize);
                            return Err(Trampa::Detenida);
                        }
                    }
                    ir!(i.k)
                }
            }
            Cod::Llama => {
                let f = unsafe { *llamadas.add(i.k as usize) };
                let (v, mal) = f(r!(i.a), r!(i.b), r!(i.c));
                if mal {
                    return Err(Trampa::Aritmetica);
                }
                pon!(i.d, v)
            }
            Cod::Add64 => pon!(i.d, r!(i.a).wrapping_add(r!(i.b))),
            Cod::Sub64 => pon!(i.d, r!(i.a).wrapping_sub(r!(i.b))),
            Cod::Mul64 => pon!(i.d, r!(i.a).wrapping_mul(r!(i.b))),
            Cod::MulAdd64 => pon!(i.d, r!(i.a).wrapping_mul(r!(i.b)).wrapping_add(r!(i.c))),
            Cod::Add32 => pon!(i.d, (r!(i.a) as u32).wrapping_add(r!(i.b) as u32) as u64),
            Cod::Sub32 => pon!(i.d, (r!(i.a) as u32).wrapping_sub(r!(i.b) as u32) as u64),
            Cod::Mul32 => pon!(i.d, (r!(i.a) as u32).wrapping_mul(r!(i.b) as u32) as u64),
            Cod::MulAdd32 => {
                pon!(i.d, (r!(i.a) as u32).wrapping_mul(r!(i.b) as u32).wrapping_add(r!(i.c) as u32) as u64)
            }
            Cod::AddS32 => pon!(i.d, (r!(i.a) as i32).wrapping_add(r!(i.b) as i32) as i64 as u64),
            Cod::SubS32 => pon!(i.d, (r!(i.a) as i32).wrapping_sub(r!(i.b) as i32) as i64 as u64),
            Cod::MulS32 => pon!(i.d, (r!(i.a) as i32).wrapping_mul(r!(i.b) as i32) as i64 as u64),
            Cod::And => pon!(i.d, r!(i.a) & r!(i.b)),
            Cod::Or => pon!(i.d, r!(i.a) | r!(i.b)),
            Cod::Xor => pon!(i.d, r!(i.a) ^ r!(i.b)),
            Cod::Shl64 => pon!(i.d, r!(i.a).wrapping_shl(r!(i.b) as u32)),
            Cod::Shr64 => pon!(i.d, r!(i.a).wrapping_shr(r!(i.b) as u32)),
            Cod::Shl32 => pon!(i.d, (r!(i.a) as u32).wrapping_shl(r!(i.b) as u32) as u64),
            Cod::Shr32 => pon!(i.d, (r!(i.a) as u32).wrapping_shr(r!(i.b) as u32) as u64),
            Cod::DivU => match r!(i.a).checked_div(r!(i.b)) {
                Some(v) => pon!(i.d, v),
                None => return Err(Trampa::Aritmetica),
            },
            Cod::RemU => match r!(i.a).checked_rem(r!(i.b)) {
                Some(v) => pon!(i.d, v),
                None => return Err(Trampa::Aritmetica),
            },
            Cod::Igual => pon!(i.d, (r!(i.a) == r!(i.b)) as u64),
            Cod::Distinto => pon!(i.d, (r!(i.a) != r!(i.b)) as u64),
            Cod::MenorU => pon!(i.d, (r!(i.a) < r!(i.b)) as u64),
            Cod::MenorIgualU => pon!(i.d, (r!(i.a) <= r!(i.b)) as u64),
            Cod::MenorS => pon!(i.d, ((r!(i.a) as i64) < r!(i.b) as i64) as u64),
            Cod::MenorIgualS => pon!(i.d, (r!(i.a) as i64 <= r!(i.b) as i64) as u64),
            Cod::Elige => pon!(i.d, if r!(i.a) & 1 != 0 { r!(i.b) } else { r!(i.c) }),
            Cod::AddF32 => pon!(i.d, (f!(i.a) + f!(i.b)).to_bits() as u64),
            Cod::SubF32 => pon!(i.d, (f!(i.a) - f!(i.b)).to_bits() as u64),
            Cod::MulF32 => pon!(i.d, (f!(i.a) * f!(i.b)).to_bits() as u64),
            Cod::MulAddF32 => pon!(i.d, (f!(i.c) + f!(i.a) * f!(i.b)).to_bits() as u64),
            Cod::AddF64 => pon!(i.d, (g!(i.a) + g!(i.b)).to_bits()),
            Cod::SubF64 => pon!(i.d, (g!(i.a) - g!(i.b)).to_bits()),
            Cod::MulF64 => pon!(i.d, (g!(i.a) * g!(i.b)).to_bits()),
            Cod::MulAddF64 => pon!(i.d, (g!(i.c) + g!(i.a) * g!(i.b)).to_bits()),
            Cod::LeeU8 => { let p = sitio!(i, u8); pon!(i.d, unsafe { *p } as u64) }
            Cod::LeeS8 => { let p = sitio!(i, i8); pon!(i.d, unsafe { *p } as i64 as u64) }
            Cod::LeeU16 => { let p = sitio!(i, u16); pon!(i.d, unsafe { *p } as u64) }
            Cod::LeeS16 => { let p = sitio!(i, i16); pon!(i.d, unsafe { *p } as i64 as u64) }
            Cod::LeeU32 => { let p = sitio!(i, u32); pon!(i.d, unsafe { *p } as u64) }
            Cod::LeeS32 => { let p = sitio!(i, i32); pon!(i.d, unsafe { *p } as i64 as u64) }
            Cod::Lee64 => { let p = sitio!(i, u64); pon!(i.d, unsafe { *p }) }
            Cod::LeePalabra => { let p = palabra!(i); pon!(i.d, u64::from_le(unsafe { (p as *const u64).read_unaligned() })) }
            Cod::PonPalabra => { let p = palabra!(i); unsafe { (p as *mut u64).write_unaligned(r!(i.d).to_le()) } }
            Cod::Pon8 => { let p = sitio!(i, u8); unsafe { *p = r!(i.d) as u8 } }
            Cod::Pon16 => { let p = sitio!(i, u16); unsafe { *p = r!(i.d) as u16 } }
            Cod::Pon32 => { let p = sitio!(i, u32); unsafe { *p = r!(i.d) as u32 } }
            Cod::Pon64 => { let p = sitio!(i, u64); unsafe { *p = r!(i.d) } }
            Cod::Longitud => pon!(i.d, unsafe { (*vistas.add(i.b as usize)).n }),
            Cod::Bloque => pon!(i.d, bloque(i, regs, e, para)?),
            Cod::Reserva | Cod::Parte | Cod::Mira | Cod::Es | Cod::Nativa | Cod::Tantea | Cod::Acaba => {
                let salta = unsafe { aparte(i, regs, e, para)? };
                vistas = e.vistas.as_mut_ptr();
                if let Cod::Tantea | Cod::Acaba = i.cod {
                    para = e.senal();
                }
                if salta {
                    ir!(i.k)
                }
            }
        }
        pc = unsafe { pc.add(1) };
        };
    }
    // Varias copias del despacho seguidas: cada una tiene su salto indirecto y un bucle
    // corto cae siempre en las mismas, así que la CPU acierta a dónde va cada salto.
    loop {
        una!();
        una!();
        una!();
        una!();
    }
}

#[inline(always)]
fn bloque(i: &Ins, regs: *mut u64, e: &mut Estado, para: &AtomicBool) -> Result<u64, Trampa> {
    let b = &e.bloques[i.k as usize];
    let hace = if b.ramas { bloques::ejecuta::<true> } else { bloques::ejecuta::<false> };
    // SAFETY: es lo que pide `ejecuta`, que es de donde se llama.
    unsafe { hace(b, regs, e.vistas.as_ptr(), e.taller.as_mut_ptr(), *regs.add(i.d as usize), para) }
}

/// Lo que hace la instrucción `i`, si no es de las cortas. `true` si hay que saltar a `i.k`. También
/// la usa el código traducido ([`crate::jit`]).
///
/// # Safety
/// Como [`ejecuta`], con `regs` en vez de `r`.
#[cold]
#[inline(never)]
pub unsafe fn aparte(i: &Ins, regs: *mut u64, e: &mut Estado, para: &AtomicBool) -> Result<bool, Trampa> {
    let r = |k: u16| unsafe { *regs.add(k as usize) };
    let vistas = e.vistas.as_mut_ptr();
    match i.cod {
        Cod::Bloque => {
            let v = bloque(i, regs, e, para)?;
            unsafe { *regs.add(i.d as usize) = v }
        }
        Cod::Llama => {
            let (v, mal) = e.llamadas[i.k as usize](r(i.a), r(i.b), r(i.c));
            if mal {
                return Err(Trampa::Aritmetica);
            }
            unsafe { *regs.add(i.d as usize) = v }
        }
        Cod::Reserva => reserva(e, i.d, r(i.a), i.k as u64, i.b != 0)?,
        Cod::Parte => {
            let v = unsafe { *vistas.add(i.b as usize) };
            let (desde, n) = (r(i.a), r(i.c));
            // Quien lo emite ya ha comprobado que el corte cae dentro.
            if desde > v.n || n > v.n - desde {
                return Err(Trampa::Indice);
            }
            unsafe { *vistas.add(i.d as usize) = Vista { p: v.p.add((desde * i.k as u64) as usize), n } }
        }
        Cod::Mira => {
            let v = unsafe { *vistas.add(i.b as usize) };
            let (de, a) = (i.a as u64, i.k as u64);
            if a > de && !((v.p as u64).is_multiple_of(a) && (v.n * de).is_multiple_of(a)) {
                return Err(Trampa::Precondicion);
            }
            unsafe { *vistas.add(i.d as usize) = Vista { p: v.p, n: v.n * de / a } }
        }
        Cod::Es => {
            let m = e.marcha.as_mut().ok_or(Trampa::Memoria)?;
            unsafe { m.io(i.k as usize, regs, vistas)? };
        }
        Cod::Nativa => {
            let m = e.marcha.as_ref().ok_or(Trampa::Memoria)?;
            unsafe { m.directa(i.k as usize, i.d, regs, vistas) };
        }
        Cod::Tantea => {
            let m = e.marcha.as_mut().ok_or(Trampa::Memoria)?;
            return Ok(unsafe { m.tantea(i.a as usize, i.d, i.k as usize, regs, vistas) });
        }
        Cod::Acaba => e.marcha.as_mut().ok_or(Trampa::Memoria)?.acaba(),
        _ => unreachable!("una instrucción corta"),
    }
    Ok(false)
}

/// Bytes pedidos con `region.alloc` en este proceso, sin descontar los devueltos.
pub static PEDIDOS: AtomicU64 = AtomicU64::new(0);

#[cold]
fn reserva(e: &mut Estado, vista: u16, n: u64, bytes: u64, io: bool) -> Result<(), Trampa> {
    let total = n.checked_mul(bytes).ok_or(Trampa::Memoria)?;
    PEDIDOS.fetch_add(total, Relaxed);
    if let (true, Some(m)) = (io, &mut e.marcha) {
        e.vistas[vista as usize] = Vista { p: m.reserva(vista, total)?, n };
        return Ok(());
    }
    let vista = vista as usize;
    let palabras = usize::try_from(total.div_ceil(8)).map_err(|_| Trampa::Memoria)?;
    let b = &mut e.buffers[vista];
    b.clear();
    b.try_reserve_exact(palabras).map_err(|_| Trampa::Memoria)?;
    b.resize(palabras, 0);
    e.vistas[vista] = Vista { p: b.as_mut_ptr() as *mut u8, n };
    Ok(())
}
