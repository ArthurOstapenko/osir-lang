//! Las instrucciones de ARM64 que usa el traductor.
use super::*;

pub struct Arm64;

const CERO: R = 31;
/// Para una dirección que no cabe en la instrucción.
const DIR: R = 17;
const REGS: R = 19;
const VISTAS: R = 20;
const CTX: R = 21;
const PARADA: R = 22;

/// Clases de salto.
const SALTO: u8 = 0;
const SALTO_SI: u8 = 1;

fn w(s: &mut Asm, v: u32) {
    s.u32(v);
}
fn tres(base: u32, d: R, a: R, b: R) -> u32 {
    base | (b as u32) << 16 | (a as u32) << 5 | d as u32
}
fn sf(ancha: bool) -> u32 {
    (ancha as u32) << 31
}
/// El tipo de un número de coma flotante.
fn ft(doble: bool) -> u32 {
    (doble as u32) << 22
}

fn cond(c: Cond) -> u32 {
    use Cond::*;
    match c {
        Igual => 0,
        Distinto => 1,
        MayorIgualU => 2,
        MenorU => 3,
        MayorU => 8,
        MenorIgualU => 9,
        MayorIgualS => 10,
        MenorS => 11,
        MayorS => 12,
        MenorIgualS => 13,
    }
}

/// La condición después de `fcmp`: con un NaN, solo se cumple `Distinto`.
fn fcond(c: Cmp) -> u32 {
    match c {
        Cmp::Igual => 0,
        Cmp::Distinto => 1,
        Cmp::Menor => 4,
        Cmp::MenorIgual => 9,
        Cmp::Mayor => 12,
        Cmp::MayorIgual => 10,
    }
}

/// Los campos `N`, `immr` e `imms` de una máscara, si es un trozo de unos girado y repetido.
fn mascara(v: u64, ancha: bool) -> Option<u32> {
    let v = if ancha { v } else { (v & 0xffff_ffff) | v << 32 };
    if v == 0 || v == u64::MAX {
        return None;
    }
    let mut tam = 64;
    while tam > 2 {
        let mitad = tam / 2;
        let m = (1u64 << mitad) - 1;
        if v & m != v >> mitad & m {
            break;
        }
        tam = mitad;
    }
    let m = u64::MAX >> (64 - tam);
    let e = v & m;
    let unos = e.count_ones();
    // Cuánto hay que girar `unos` bits bajos a la derecha para que quede `e`.
    let gira = (0..tam).find(|&r| {
        let x = (1u64 << unos) - 1;
        (if r == 0 { x } else { (x >> r | x << (tam - r)) & m }) == e
    })?;
    let imms = (!(2 * tam - 1) & 0x3f) | (unos - 1);
    Some(((tam == 64) as u32) << 22 | gira << 16 | imms << 10)
}

/// `v` como un inmediato de una suma, y si va desplazado 12.
fn doce(v: u64) -> Option<u32> {
    if v < 1 << 12 {
        Some((v as u32) << 10)
    } else if v < 1 << 24 && v & 0xfff == 0 {
        Some(1 << 22 | (v as u32 >> 12) << 10)
    } else {
        None
    }
}

fn con_signo(v: u64, ancha: bool) -> i64 {
    if ancha { v as i64 } else { v as i32 as i64 }
}

fn bfm(s: &mut Asm, signo: bool, ancha: bool, d: R, a: R, immr: u32, imms: u32) {
    let base = if signo { 0x1300_0000 } else { 0x5300_0000 };
    w(s, base | sf(ancha) | (ancha as u32) << 22 | immr << 16 | imms << 10 | (a as u32) << 5 | d as u32);
}

/// Una lectura o escritura en `base + 8 i`. `op`: la que lleva un desplazamiento de 12 bits.
fn casa(s: &mut Asm, op: u32, v: R, base: R, i: usize) {
    let (alto, bajo) = (i as u32 >> 12, i as u32 & 0xfff);
    let mut de = base;
    if alto > 0 {
        // `alto * 4096 * 8`, en trozos de 4096.
        assert!(alto * 8 < 1 << 12, "una casa demasiado lejos");
        w(s, 0x9100_0000 | 1 << 22 | (alto * 8) << 10 | (base as u32) << 5 | DIR as u32);
        de = DIR;
    }
    w(s, op | bajo << 10 | (de as u32) << 5 | v as u32);
}

impl Maquina for Arm64 {
    // Del 0 al 1, para las llamadas; del 9 al 11, 16 y 17, para cuentas; el 18 es del sistema.
    const ENTEROS: [&[R]; 2] = [&[2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16], &[23, 24, 25, 26, 27, 28]];
    // De 8 a 15, una llamada conserva los 64 bits bajos, que son los que se usan.
    const FLOTANTES: [&[R]; 2] =
        [&[3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], &[8, 9, 10, 11, 12, 13, 14, 15]];
    const T: [R; 3] = [0, 9, 10];
    const F: [R; 3] = [0, 1, 2];
    const CERO: Option<R> = Some(CERO);
    const DIVIDE_MIN: bool = true;

    fn parchea(b: &mut [u8], en: usize, hasta: usize, clase: u8) -> Option<()> {
        let n = (hasta as i64 - en as i64) / 4;
        let (bits, pos) = if clase == SALTO { (26, 0) } else { (19, 5) };
        if n < -(1 << (bits - 1)) || n >= 1 << (bits - 1) {
            return None;
        }
        let sitio: &mut [u8; 4] = b[en..en + 4].as_mut().try_into().unwrap();
        *sitio = (u32::from_le_bytes(*sitio) | (n as u32 & ((1 << bits) - 1)) << pos).to_le_bytes();
        Some(())
    }

    fn prologo(s: &mut Asm) {
        w(s, 0xa980_0000 | (0x80 - 22) << 15 | 30 << 10 | 31 << 5 | 29); // stp x29, x30, [sp, #-176]!
        w(s, 0x9100_03fd); // mov x29, sp
        for k in 0..5u32 {
            w(s, 0xa900_0000 | (2 + 2 * k) << 15 | (20 + 2 * k) << 10 | 31 << 5 | (19 + 2 * k));
        }
        for k in 0..4u32 {
            w(s, 0x6d00_0000 | (12 + 2 * k) << 15 | (9 + 2 * k) << 10 | 31 << 5 | (8 + 2 * k));
        }
        Self::mueve(s, CTX, 0);
        w(s, 0xa940_0000 | (VISTAS as u32) << 10 | (CTX as u32) << 5 | REGS as u32); // ldp regs, vistas
        Self::cambia_para(s);
        w(s, 0xd61f_0000 | 1 << 5); // br x1
    }

    fn epilogo(s: &mut Asm) {
        for k in 0..5u32 {
            w(s, 0xa940_0000 | (2 + 2 * k) << 15 | (20 + 2 * k) << 10 | 31 << 5 | (19 + 2 * k));
        }
        for k in 0..4u32 {
            w(s, 0x6d40_0000 | (12 + 2 * k) << 15 | (9 + 2 * k) << 10 | 31 << 5 | (8 + 2 * k));
        }
        w(s, 0xa8c0_0000 | 22 << 15 | 30 << 10 | 31 << 5 | 29); // ldp x29, x30, [sp], #176
        w(s, 0xd65f_03c0);
    }

    fn llama(s: &mut Asm, pc: u32) {
        Self::mueve(s, 0, CTX);
        Self::pon(s, 1, pc as u64);
        casa(s, 0xf940_0000, DIR, CTX, AYUDA / 8);
        w(s, 0xd63f_0000 | (DIR as u32) << 5);
    }

    fn cambia_para(s: &mut Asm) {
        casa(s, 0xf940_0000, PARADA, CTX, PARA / 8);
    }

    fn mira_para(s: &mut Asm, m: Marca) {
        w(s, 0x3940_0000 | (PARADA as u32) << 5 | Self::T[1] as u32);
        Self::salta_cero(s, false, Self::T[1], m);
    }

    fn mueve(s: &mut Asm, d: R, a: R) {
        w(s, tres(0xaa00_0000, d, CERO, a));
    }

    fn pon(s: &mut Asm, d: R, v: u64) {
        let trozo = |k: u32| (v >> (16 * k)) as u32 & 0xffff;
        // Se empieza por ceros o por unos, según lo que haya más.
        let unos = (0..4).filter(|&k| trozo(k) == 0xffff).count() > (0..4).filter(|&k| trozo(k) == 0).count();
        let fondo = if unos { 0xffff } else { 0 };
        let mut primero = true;
        for k in 0..4 {
            if trozo(k) == fondo && !(k == 3 && primero) {
                continue;
            }
            let (op, x) = match (primero, unos) {
                (true, true) => (0x9280_0000, !trozo(k) & 0xffff),
                (true, false) => (0xd280_0000, trozo(k)),
                _ => (0xf280_0000, trozo(k)),
            };
            w(s, op | k << 21 | x << 5 | d as u32);
            primero = false;
        }
    }

    fn cabe(op: Alu, ancha: bool, v: u64) -> bool {
        match op {
            Alu::Suma | Alu::Resta => doce(con_signo(v, ancha).unsigned_abs()).is_some(),
            Alu::Y | Alu::O | Alu::X => mascara(v, ancha).is_some(),
            Alu::Izq | Alu::Der | Alu::DerS => true,
        }
    }

    fn cabe_comparar(v: u64) -> bool {
        Self::cabe(Alu::Resta, true, v)
    }

    fn alu(s: &mut Asm, op: Alu, ancha: bool, d: R, a: R, b: O) {
        let n = if ancha { 64 } else { 32 };
        match b {
            O::R(b) => {
                let base = match op {
                    Alu::Suma => 0x0b00_0000,
                    Alu::Resta => 0x4b00_0000,
                    Alu::Y => 0x0a00_0000,
                    Alu::O => 0x2a00_0000,
                    Alu::X => 0x4a00_0000,
                    Alu::Izq => 0x1ac0_2000,
                    Alu::Der => 0x1ac0_2400,
                    Alu::DerS => 0x1ac0_2800,
                };
                w(s, tres(base | sf(ancha), d, a, b));
            }
            O::I(v) => match op {
                Alu::Suma | Alu::Resta => {
                    let v = con_signo(v, ancha);
                    let resta = (op == Alu::Resta) != (v < 0);
                    let x = doce(v.unsigned_abs()).expect("un inmediato que no cabe");
                    w(s, 0x1100_0000 | sf(ancha) | (resta as u32) << 30 | x | (a as u32) << 5 | d as u32);
                }
                Alu::Y | Alu::O | Alu::X => {
                    let base = [0x1200_0000, 0x3200_0000, 0x5200_0000][op as usize - Alu::Y as usize];
                    let x = mascara(v, ancha).expect("una máscara que no cabe");
                    w(s, base | sf(ancha) | x | (a as u32) << 5 | d as u32);
                }
                Alu::Izq => {
                    let v = v as u32 % n;
                    bfm(s, false, ancha, d, a, (n - v) % n, n - 1 - v);
                }
                Alu::Der | Alu::DerS => bfm(s, op == Alu::DerS, ancha, d, a, v as u32 % n, n - 1),
            },
        }
    }

    fn niega(s: &mut Asm, d: R, a: R) {
        w(s, tres(0xcb00_0000, d, CERO, a));
    }
    fn mul(s: &mut Asm, ancha: bool, d: R, a: R, b: R) {
        Self::mul_suma(s, ancha, d, a, b, CERO);
    }
    fn mul_suma(s: &mut Asm, ancha: bool, d: R, a: R, b: R, c: R) {
        w(s, tres(0x1b00_0000 | sf(ancha) | (c as u32) << 10, d, a, b));
    }

    fn divide(s: &mut Asm, signo: bool, resto: bool, d: R, a: R, b: R) {
        let op = if signo { 0x9ac0_0c00 } else { 0x9ac0_0800 };
        let q = if resto { DIR } else { d };
        w(s, tres(op, q, a, b));
        if resto {
            w(s, tres(0x9b00_8000 | (a as u32) << 10, d, q, b)); // msub d, q, b, a
        }
    }

    fn suma_justa(s: &mut Asm, signo: bool, resta: bool, d: R, a: R, b: R, mal: Marca) {
        w(s, tres(if resta { 0xeb00_0000 } else { 0xab00_0000 }, d, a, b));
        let c = match (signo, resta) {
            (true, _) => 6,      // vs
            (false, false) => 2, // hs: hay acarreo
            (false, true) => 3,  // lo
        };
        s.parche(mal, SALTO_SI);
        w(s, 0x5400_0000 | c);
    }

    fn mul_justa(s: &mut Asm, signo: bool, d: R, a: R, b: R, mal: Marca) {
        w(s, tres(if signo { 0x9b40_7c00 } else { 0x9bc0_7c00 }, DIR, a, b));
        Self::mul(s, true, d, a, b);
        if signo {
            // La mitad alta tiene que ser el signo de la baja.
            w(s, tres(0xeb80_0000 | 63 << 10, CERO, DIR, d));
            Self::salta(s, Cond::Distinto, mal);
        } else {
            Self::salta_cero(s, false, DIR, mal);
        }
    }

    fn normaliza(s: &mut Asm, k: K, d: R, a: R) {
        match k {
            K::U8 => bfm(s, false, false, d, a, 0, 7),
            K::U16 => bfm(s, false, false, d, a, 0, 15),
            K::U32 => w(s, tres(0x2a00_0000, d, CERO, a)),
            K::I8 => bfm(s, true, true, d, a, 0, 7),
            K::I16 => bfm(s, true, true, d, a, 0, 15),
            K::I32 => bfm(s, true, true, d, a, 0, 31),
            K::Bool => bfm(s, false, false, d, a, 0, 0),
            _ if d == a => {}
            _ => Self::mueve(s, d, a),
        }
    }

    fn sabe_contar() -> bool {
        true
    }
    fn cuenta(s: &mut Asm, c: Cuenta, d: R, a: R) {
        let (a, d, clz, rbit) = (a as u32, d as u32, 0xdac0_1000, 0xdac0_0000);
        match c {
            Cuenta::CerosDelante => w(s, clz | a << 5 | d),
            Cuenta::CerosDetras => {
                w(s, rbit | a << 5 | d);
                w(s, clz | d << 5 | d);
            }
            Cuenta::Unos => {
                Self::a_flotante(s, 0, a as R);
                w(s, 0x0e20_5800); // cnt v0.8b, v0.8b
                w(s, 0x0e31_b800); // addv b0, v0.8b
                w(s, 0x0e01_3c00 | d); // umov w, v0.b[0]
            }
        }
    }

    fn compara(s: &mut Asm, a: R, b: O) {
        match b {
            O::R(b) => w(s, tres(0xeb00_0000, CERO, a, b)),
            O::I(v) => {
                let v = v as i64;
                let x = doce(v.unsigned_abs()).expect("un inmediato que no cabe");
                w(s, if v < 0 { 0xb100_0000 } else { 0xf100_0000 } | x | (a as u32) << 5 | CERO as u32);
            }
        }
    }
    fn salta(s: &mut Asm, c: Cond, m: Marca) {
        s.parche(m, SALTO_SI);
        w(s, 0x5400_0000 | cond(c));
    }
    fn salta_cero(s: &mut Asm, cero: bool, a: R, m: Marca) {
        s.parche(m, SALTO_SI);
        w(s, if cero { 0xb400_0000 } else { 0xb500_0000 } | a as u32);
    }
    fn ve(s: &mut Asm, m: Marca) {
        s.parche(m, SALTO);
        w(s, 0x1400_0000);
    }
    fn si(s: &mut Asm, c: Cond, d: R) {
        w(s, tres(0x9a80_0400 | (cond(c) ^ 1) << 12, d, CERO, CERO));
    }
    fn elige(s: &mut Asm, c: Cond, d: R, a: R, b: R) {
        w(s, tres(0x9a80_0000 | cond(c) << 12, d, a, b));
    }

    fn lee(s: &mut Asm, m: Mem, d: R, p: R, i: R) {
        let e = m.escala() as u32;
        let signo = matches!(m, Mem::S8 | Mem::S16 | Mem::S32);
        w(s, tres(0x3820_6800 | e << 30 | (if signo { 2 } else { 1 }) << 22 | ((e > 0) as u32) << 12, d, p, i));
    }
    fn escribe(s: &mut Asm, m: Mem, v: R, p: R, i: R) {
        let e = m.escala() as u32;
        w(s, tres(0x3820_6800 | e << 30 | ((e > 0) as u32) << 12, v, p, i));
    }
    fn flee(s: &mut Asm, doble: bool, d: R, p: R, i: R) {
        w(s, tres(0xbc60_7800 | (doble as u32) << 30, d, p, i));
    }
    fn fescribe(s: &mut Asm, doble: bool, v: R, p: R, i: R) {
        w(s, tres(0xbc20_7800 | (doble as u32) << 30, v, p, i));
    }
    fn de_casa(s: &mut Asm, d: R, b: Base, i: usize) {
        casa(s, 0xf940_0000, d, if b == Base::Regs { REGS } else { VISTAS }, i);
    }
    fn a_casa(s: &mut Asm, v: R, b: Base, i: usize) {
        casa(s, 0xf900_0000, v, if b == Base::Regs { REGS } else { VISTAS }, i);
    }
    fn fde_casa(s: &mut Asm, d: R, i: usize) {
        casa(s, 0xfd40_0000, d, REGS, i);
    }
    fn fa_casa(s: &mut Asm, v: R, i: usize) {
        casa(s, 0xfd00_0000, v, REGS, i);
    }

    fn fmueve(s: &mut Asm, d: R, a: R) {
        w(s, 0x1e60_4000 | (a as u32) << 5 | d as u32);
    }
    fn a_flotante(s: &mut Asm, d: R, a: R) {
        w(s, 0x9e67_0000 | (a as u32) << 5 | d as u32);
    }
    fn a_entero(s: &mut Asm, d: R, a: R) {
        w(s, 0x9e66_0000 | (a as u32) << 5 | d as u32);
    }
    fn sabe_dos(_: Fdos) -> bool {
        true
    }
    fn fdos(s: &mut Asm, op: Fdos, doble: bool, d: R, a: R, b: R) {
        let base = match op {
            Fdos::Suma => 0x1e20_2800,
            Fdos::Resta => 0x1e20_3800,
            Fdos::Por => 0x1e20_0800,
            Fdos::Entre => 0x1e20_1800,
            // Las de IEEE 754-2019: propagan los NaN y ordenan los ceros por signo.
            Fdos::Min => 0x1e20_5800,
            Fdos::Max => 0x1e20_4800,
        };
        w(s, tres(base | ft(doble), d, a, b));
    }
    fn sabe_uno(_: Funo) -> bool {
        true
    }
    fn funo(s: &mut Asm, op: Funo, doble: bool, d: R, a: R) {
        let base = match op {
            Funo::Menos => 0x1e21_4000,
            Funo::Abs => 0x1e20_c000,
            Funo::Raiz => 0x1e21_c000,
            Funo::Abajo => 0x1e25_4000,
            Funo::Arriba => 0x1e24_c000,
        };
        w(s, base | ft(doble) | (a as u32) << 5 | d as u32);
    }
    fn sabe_fma() -> bool {
        true
    }
    fn fma(s: &mut Asm, doble: bool, d: R, a: R, b: R, c: R) {
        w(s, tres(0x1f00_0000 | ft(doble) | (c as u32) << 10, d, a, b));
    }
    fn felige(s: &mut Asm, c: Cond, d: R, a: R, b: R) {
        w(s, tres(0x1e60_0c00 | cond(c) << 12, d, a, b));
    }
    fn fsalta(s: &mut Asm, c: Cmp, si: bool, doble: bool, a: R, b: R, m: Marca) {
        w(s, tres(0x1e20_2000 | ft(doble), 0, a, b));
        s.parche(m, SALTO_SI);
        w(s, 0x5400_0000 | (fcond(c) ^ !si as u32));
    }
    fn fsi(s: &mut Asm, c: Cmp, doble: bool, d: R, a: R, b: R) {
        w(s, tres(0x1e20_2000 | ft(doble), 0, a, b));
        w(s, tres(0x9a80_0400 | (fcond(c) ^ 1) << 12, d, CERO, CERO));
    }
    fn convierte_entero(s: &mut Asm, signo: bool, doble: bool, d: R, a: R) {
        w(s, if signo { 0x9e22_0000 } else { 0x9e23_0000 } | ft(doble) | (a as u32) << 5 | d as u32);
    }
    fn convierte_flotante(s: &mut Asm, a_doble: bool, d: R, a: R) {
        w(s, if a_doble { 0x1e22_c000 } else { 0x1e62_4000 } | (a as u32) << 5 | d as u32);
    }
    fn trunca(s: &mut Asm, doble: bool, d: R, a: R, mal: Marca) {
        // Un NaN daría 0.
        Self::fsalta(s, Cmp::Distinto, true, doble, a, a, mal);
        Self::trunca_sat(s, true, doble, d, a);
    }
    fn sabe_trunca_sat() -> bool {
        true
    }
    fn trunca_sat(s: &mut Asm, signo: bool, doble: bool, d: R, a: R) {
        w(s, if signo { 0x9e38_0000 } else { 0x9e39_0000 } | ft(doble) | (a as u32) << 5 | d as u32);
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Una máscara, como la entiende la CPU.
    fn lee(x: u32, ancha: bool) -> u64 {
        let (n, r, s) = (x >> 22 & 1, x >> 16 & 63, x >> 10 & 63);
        let tam = 1 << (31 - (n << 6 | (!s & 63)).leading_zeros());
        let unos = (s & (tam - 1)) + 1;
        let e = u64::MAX >> (64 - unos);
        let r = r & (tam - 1);
        let e = if r == 0 { e } else { (e >> r | e << (tam - r)) & (u64::MAX >> (64 - tam)) };
        let v = (0..64 / tam).fold(0, |v, k| v | e << (k * tam));
        if ancha { v } else { v & 0xffff_ffff }
    }

    #[test]
    fn mascaras() {
        for tam in [2u32, 4, 8, 16, 32, 64] {
            for unos in 1..tam {
                for gira in 0..tam {
                    let m = u64::MAX >> (64 - tam);
                    let e = u64::MAX >> (64 - unos);
                    let e = if gira == 0 { e } else { (e >> gira | e << (tam - gira)) & m };
                    let v = (0..64 / tam).fold(0, |v, k| v | e << (k * tam));
                    assert_eq!(lee(mascara(v, true).unwrap(), true), v, "{v:x}");
                    if tam <= 32 {
                        assert_eq!(lee(mascara(v & 0xffff_ffff, false).unwrap(), false), v & 0xffff_ffff, "{v:x}");
                    }
                }
            }
        }
        for v in [0, u64::MAX, 5, 0x1234_5678, 0xffff_0001] {
            assert_eq!(mascara(v, true), None, "{v:x}");
        }
    }
}
