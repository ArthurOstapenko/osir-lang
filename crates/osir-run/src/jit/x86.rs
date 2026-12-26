//! Las instrucciones de x86-64 que usa el traductor. Pide las de Haswell en adelante ([`hay`]): con
//! tres operandos en coma flotante y desplazamientos sin pasar por `cl`.
use super::*;

pub struct X86;

const RAX: R = 0;
const RCX: R = 1;
const RDX: R = 2;
const RBX: R = 3;
const RBP: R = 5;
const RSI: R = 6;
const RDI: R = 7;
/// Un número de coma flotante para cuentas de dentro de una operación.
const X: R = 2;

pub fn hay() -> bool {
    use std::arch::is_x86_feature_detected as si;
    si!("avx2") && si!("fma") && si!("bmi1") && si!("bmi2") && si!("lzcnt") && si!("popcnt")
}

/// El segundo operando: un registro o lo que hay en `base + indice << escala + mas`.
#[derive(Clone, Copy)]
enum Rm {
    R(R),
    M(R, Option<(R, u8)>, i32),
}

fn rm(s: &mut Asm, reg: R, x: Rm) {
    let reg = (reg & 7) << 3;
    match x {
        Rm::R(r) => s.b.push(0xc0 | reg | r & 7),
        Rm::M(b, i, mas) => {
            let corto = i8::try_from(mas).ok();
            let modo = match corto {
                Some(0) if b & 7 != 5 => 0,
                Some(_) => 0x40,
                None => 0x80,
            };
            if i.is_some() || b & 7 == 4 {
                let (i, e) = i.unwrap_or((4, 0));
                s.b.extend([modo | reg | 4, e << 6 | (i & 7) << 3 | b & 7]);
            } else {
                s.b.push(modo | reg | b & 7);
            }
            match (modo, corto) {
                (0, _) => {}
                (_, Some(c)) => s.b.push(c as u8),
                _ => s.b.extend(mas.to_le_bytes()),
            }
        }
    }
}

/// Los bits altos de los registros: `R`, `X` y `B`.
fn altos(reg: R, x: Rm) -> u8 {
    let (i, b) = match x {
        Rm::R(r) => (0, r),
        Rm::M(b, i, _) => (i.map_or(0, |i| i.0), b),
    };
    (reg >> 3) << 2 | (i >> 3) << 1 | b >> 3
}

/// Una instrucción de enteros. `de8`: `reg` es de 8 bits, y sin prefijo sería otro.
fn ent(s: &mut Asm, prefijo: &[u8], ancha: bool, de8: Option<R>, op: &[u8], reg: R, x: Rm) {
    s.b.extend(prefijo);
    let rex = 0x40 | (ancha as u8) << 3 | altos(reg, x);
    if rex != 0x40 || de8.is_some_and(|r| r >= 4) {
        s.b.push(rex);
    }
    s.b.extend(op);
    rm(s, reg, x);
}
/// La normal: sin prefijos.
fn op(s: &mut Asm, ancha: bool, op: u8, reg: R, x: Rm) {
    ent(s, &[], ancha, None, &[op], reg, x);
}

#[derive(Clone, Copy)]
enum Pp {
    No = 0,
    P66 = 1,
    F3 = 2,
    F2 = 3,
}
/// Una instrucción con prefijo VEX. `mapa`: 1, `0F`; 2, `0F38`; 3, `0F3A`.
#[allow(clippy::too_many_arguments)]
fn vex(s: &mut Asm, pp: Pp, mapa: u8, w: bool, op: u8, reg: R, v: R, x: Rm) {
    s.b.extend([0xc4, !(altos(reg, x) << 5) & 0xe0 | mapa, (w as u8) << 7 | (!v & 15) << 3 | pp as u8, op]);
    rm(s, reg, x);
}
/// `f64` o `f32`.
fn sd(doble: bool) -> Pp {
    if doble { Pp::F2 } else { Pp::F3 }
}

fn cond(c: Cond) -> u8 {
    use Cond::*;
    match c {
        MenorU => 2,
        MayorIgualU => 3,
        Igual => 4,
        Distinto => 5,
        MenorIgualU => 6,
        MayorU => 7,
        MenorS => 12,
        MayorIgualS => 13,
        MenorIgualS => 14,
        MayorS => 15,
    }
}
const DESBORDA: u8 = 0;
const NO_DESBORDA: u8 = 1;
const ACARREO: u8 = 2;
const PARIDAD: u8 = 10;

fn salta_si(s: &mut Asm, c: u8, m: Marca) {
    s.b.extend([0x0f, 0x80 | c]);
    s.parche(m, 0);
    s.u32(0);
}

fn con_signo(v: u64, ancha: bool) -> i64 {
    if ancha { v as i64 } else { v as i32 as i64 }
}
fn de32(v: i64) -> bool {
    v.unsigned_abs() < 1 << 31
}

/// `reg op= inmediato`. `n`: 0 suma, 1 o, 4 y, 5 resta, 6 o exclusiva, 7 compara.
fn con_numero(s: &mut Asm, ancha: bool, n: u8, a: R, v: i32) {
    match i8::try_from(v) {
        Ok(c) => {
            op(s, ancha, 0x83, n, Rm::R(a));
            s.b.push(c as u8);
        }
        Err(_) => {
            op(s, ancha, 0x81, n, Rm::R(a));
            s.b.extend(v.to_le_bytes());
        }
    }
}

fn ucomis(s: &mut Asm, doble: bool, a: R, b: R) {
    vex(s, if doble { Pp::P66 } else { Pp::No }, 1, false, 0x2e, a, 0, Rm::R(b));
}
fn cero(s: &mut Asm, d: R) {
    vex(s, Pp::No, 1, false, 0x57, d, d, Rm::R(d));
}
/// Trunca a `i64`, y da el mínimo si no cabe.
fn cvtt(s: &mut Asm, doble: bool, d: R, a: R) {
    vex(s, sd(doble), 1, true, 0x2c, d, 0, Rm::R(a));
}
/// Todos los bits de `X` a uno, desplazados a la izquierda y luego a la derecha en 64 bits.
fn unos(s: &mut Asm, izq: u8, der: u8) {
    vex(s, Pp::P66, 1, false, 0x76, X, X, Rm::R(X));
    for (n, v) in [(6, izq), (2, der)] {
        if v > 0 {
            vex(s, Pp::P66, 1, false, 0x73, n, X, Rm::R(X));
            s.b.push(v);
        }
    }
}

impl Maquina for X86 {
    const ENTEROS: [&[R]; 2] = [&[RSI, RDI, 8, 9, 10, 11], &[12, 13, 14, 15]];
    const FLOTANTES: [&[R]; 2] = [&[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], &[]];
    const T: [R; 3] = [RAX, RCX, RDX];
    const F: [R; 3] = [0, 1, X];
    const CERO: Option<R> = None;
    const DIVIDE_MIN: bool = false;

    fn parchea(b: &mut [u8], en: usize, hasta: usize, _: u8) -> Option<()> {
        let v = i32::try_from(hasta as i64 - en as i64 - 4).ok()?;
        b[en..en + 4].copy_from_slice(&v.to_le_bytes());
        Some(())
    }

    fn prologo(s: &mut Asm) {
        s.b.extend([0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]); // push rbx, rbp, r12-r15
        con_numero(s, true, 5, 4, 8); // sub rsp, 8
        Self::mueve(s, RBP, RDI);
        op(s, true, 0x8b, RBX, Rm::M(RBP, None, 0));
        op(s, false, 0xff, 4, Rm::R(RSI)); // jmp rsi
    }
    fn epilogo(s: &mut Asm) {
        con_numero(s, true, 0, 4, 8);
        s.b.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0xc3]);
    }
    fn llama(s: &mut Asm, pc: u32) {
        Self::mueve(s, RDI, RBP);
        Self::pon(s, RSI, pc as u64);
        op(s, false, 0xff, 2, Rm::M(RBP, None, AYUDA as i32));
    }
    /// Se lee del contexto cada vez.
    fn cambia_para(_: &mut Asm) {}
    fn mira_para(s: &mut Asm, m: Marca) {
        op(s, true, 0x8b, RCX, Rm::M(RBP, None, PARA as i32));
        op(s, false, 0x80, 7, Rm::M(RCX, None, 0)); // cmp byte [rcx], 0
        s.b.push(0);
        salta_si(s, 5, m);
    }

    fn mueve(s: &mut Asm, d: R, a: R) {
        op(s, true, 0x8b, d, Rm::R(a));
    }
    fn pon(s: &mut Asm, d: R, v: u64) {
        if let Ok(v) = u32::try_from(v) {
            if d >= 8 {
                s.b.push(0x41);
            }
            s.b.push(0xb8 | d & 7);
            s.u32(v);
        } else if de32(v as i64) {
            op(s, true, 0xc7, 0, Rm::R(d));
            s.u32(v as u32);
        } else {
            s.b.extend([0x48 | d >> 3, 0xb8 | d & 7]);
            s.b.extend(v.to_le_bytes());
        }
    }
    fn cabe(op: Alu, ancha: bool, v: u64) -> bool {
        match op {
            Alu::Suma | Alu::Resta => de32(con_signo(v, ancha)),
            // Un `y` con los bits altos a cero es el de 32 bits.
            Alu::Y => !ancha || de32(v as i64) || v <= u32::MAX as u64,
            Alu::O | Alu::X => !ancha || de32(v as i64),
            Alu::Izq | Alu::Der | Alu::DerS => true,
        }
    }
    fn cabe_comparar(v: u64) -> bool {
        de32(v as i64)
    }

    fn alu(s: &mut Asm, o: Alu, ancha: bool, d: R, a: R, b: O) {
        let mueve = |s: &mut Asm| {
            if d != a {
                op(s, ancha, 0x8b, d, Rm::R(a))
            }
        };
        match (o, b) {
            (Alu::Suma, O::R(b)) if d != a && d != b => op(s, ancha, 0x8d, d, Rm::M(a, Some((b, 0)), 0)),
            (Alu::Suma, O::I(v)) if d != a => op(s, ancha, 0x8d, d, Rm::M(a, None, con_signo(v, ancha) as i32)),
            (Alu::Resta, O::R(b)) if d == b && d != a => {
                op(s, ancha, 0xf7, 3, Rm::R(d)); // neg
                op(s, ancha, 0x03, d, Rm::R(a));
            }
            (Alu::Suma | Alu::Resta | Alu::Y | Alu::O | Alu::X, O::R(b)) => {
                let k = match o {
                    Alu::Suma => 0x03,
                    Alu::Resta => 0x2b,
                    Alu::Y => 0x23,
                    Alu::O => 0x0b,
                    _ => 0x33,
                };
                if d == b {
                    op(s, ancha, k, d, Rm::R(a));
                } else {
                    mueve(s);
                    op(s, ancha, k, d, Rm::R(b));
                }
            }
            (Alu::Suma | Alu::Resta, O::I(v)) => {
                mueve(s);
                con_numero(s, ancha, if o == Alu::Suma { 0 } else { 5 }, d, con_signo(v, ancha) as i32);
            }
            (Alu::Y | Alu::O | Alu::X, O::I(v)) => {
                let ancha = ancha && de32(v as i64);
                if d != a {
                    op(s, ancha, 0x8b, d, Rm::R(a));
                }
                con_numero(s, ancha, [4, 1, 6][o as usize - Alu::Y as usize], d, v as i32);
            }
            // shlx, shrx y sarx: la cantidad, módulo 32 o 64.
            (Alu::Izq | Alu::Der | Alu::DerS, O::R(b)) => {
                let pp = [Pp::P66, Pp::F2, Pp::F3][o as usize - Alu::Izq as usize];
                vex(s, pp, 2, ancha, 0xf7, d, b, Rm::R(a));
            }
            (Alu::Izq | Alu::Der | Alu::DerS, O::I(v)) => {
                // Con 32 bits, moverlo ya limpia los altos aunque no se desplace nada.
                if d != a || !ancha {
                    op(s, ancha, 0x8b, d, Rm::R(a));
                }
                let v = v as u8 & if ancha { 63 } else { 31 };
                if v > 0 {
                    op(s, ancha, 0xc1, [4, 5, 7][o as usize - Alu::Izq as usize], Rm::R(d));
                    s.b.push(v);
                }
            }
        }
    }

    fn niega(s: &mut Asm, d: R, a: R) {
        if d != a {
            Self::mueve(s, d, a);
        }
        op(s, true, 0xf7, 3, Rm::R(d));
    }
    fn mul(s: &mut Asm, ancha: bool, d: R, a: R, b: R) {
        let (a, b) = if d == b { (b, a) } else { (a, b) };
        if d != a {
            op(s, ancha, 0x8b, d, Rm::R(a));
        }
        ent(s, &[], ancha, None, &[0x0f, 0xaf], d, Rm::R(b));
    }
    fn mul_suma(s: &mut Asm, ancha: bool, d: R, a: R, b: R, c: R) {
        // `c` no está en `RAX`: el primero de los tres es `a`.
        let x = if d == c { RAX } else { d };
        Self::mul(s, ancha, x, a, b);
        op(s, ancha, 0x03, d, Rm::R(if d == c { x } else { c }));
    }
    fn divide(s: &mut Asm, signo: bool, resto: bool, d: R, a: R, b: R) {
        if a != RAX {
            Self::mueve(s, RAX, a);
        }
        if signo {
            s.b.extend([0x48, 0x99]); // cqo
        } else {
            Self::pon(s, RDX, 0);
        }
        op(s, true, 0xf7, if signo { 7 } else { 6 }, Rm::R(b));
        let r = if resto { RDX } else { RAX };
        if d != r {
            Self::mueve(s, d, r);
        }
    }
    fn suma_justa(s: &mut Asm, signo: bool, resta: bool, d: R, a: R, b: R, mal: Marca) {
        let (a, b) = if d == b && !resta { (b, a) } else { (a, b) };
        let x = if d == b && d != a { RDX } else { d };
        if x != a {
            Self::mueve(s, x, a);
        }
        op(s, true, if resta { 0x2b } else { 0x03 }, x, Rm::R(b));
        if d != x {
            Self::mueve(s, d, x);
        }
        salta_si(s, if signo { DESBORDA } else { ACARREO }, mal);
    }
    fn mul_justa(s: &mut Asm, signo: bool, d: R, a: R, b: R, mal: Marca) {
        if signo {
            Self::mul(s, true, d, a, b);
        } else {
            if a != RAX {
                Self::mueve(s, RAX, a);
            }
            op(s, true, 0xf7, 4, Rm::R(b));
            if d != RAX {
                Self::mueve(s, d, RAX);
            }
        }
        salta_si(s, DESBORDA, mal);
    }
    fn normaliza(s: &mut Asm, k: K, d: R, a: R) {
        let x = Rm::R(a);
        match k {
            K::U8 => ent(s, &[], false, Some(a), &[0x0f, 0xb6], d, x),
            K::U16 => ent(s, &[], false, None, &[0x0f, 0xb7], d, x),
            K::U32 => op(s, false, 0x8b, d, x),
            K::I8 => ent(s, &[], true, None, &[0x0f, 0xbe], d, x),
            K::I16 => ent(s, &[], true, None, &[0x0f, 0xbf], d, x),
            K::I32 => op(s, true, 0x63, d, x),
            K::Bool => Self::alu(s, Alu::Y, false, d, a, O::I(1)),
            _ if d == a => {}
            _ => Self::mueve(s, d, a),
        }
    }
    fn sabe_contar() -> bool {
        true
    }
    fn cuenta(s: &mut Asm, c: Cuenta, d: R, a: R) {
        let k = match c {
            Cuenta::CerosDelante => 0xbd,
            Cuenta::CerosDetras => 0xbc,
            Cuenta::Unos => 0xb8,
        };
        ent(s, &[0xf3], true, None, &[0x0f, k], d, Rm::R(a));
    }

    fn compara(s: &mut Asm, a: R, b: O) {
        match b {
            O::R(b) => op(s, true, 0x3b, a, Rm::R(b)),
            O::I(0) => op(s, true, 0x85, a, Rm::R(a)),
            O::I(v) => con_numero(s, true, 7, a, v as i32),
        }
    }
    fn salta(s: &mut Asm, c: Cond, m: Marca) {
        salta_si(s, cond(c), m);
    }
    fn salta_cero(s: &mut Asm, cero: bool, a: R, m: Marca) {
        op(s, true, 0x85, a, Rm::R(a));
        salta_si(s, 5 - cero as u8, m);
    }
    fn ve(s: &mut Asm, m: Marca) {
        s.b.push(0xe9);
        s.parche(m, 0);
        s.u32(0);
    }
    fn si(s: &mut Asm, c: Cond, d: R) {
        ent(s, &[], false, Some(d), &[0x0f, 0x90 | cond(c)], 0, Rm::R(d));
        Self::normaliza(s, K::U8, d, d);
    }
    fn elige(s: &mut Asm, c: Cond, d: R, a: R, b: R) {
        let (c, de) = if d == a { (c.no(), b) } else { (c, a) };
        if d != a && d != b {
            Self::mueve(s, d, b);
        }
        ent(s, &[], true, None, &[0x0f, 0x40 | cond(c)], d, Rm::R(de));
    }

    fn lee(s: &mut Asm, m: Mem, d: R, p: R, i: R) {
        let x = Rm::M(p, Some((i, m.escala())), 0);
        match m {
            Mem::U8 => ent(s, &[], false, None, &[0x0f, 0xb6], d, x),
            Mem::S8 => ent(s, &[], true, None, &[0x0f, 0xbe], d, x),
            Mem::U16 => ent(s, &[], false, None, &[0x0f, 0xb7], d, x),
            Mem::S16 => ent(s, &[], true, None, &[0x0f, 0xbf], d, x),
            Mem::U32 => op(s, false, 0x8b, d, x),
            Mem::S32 => op(s, true, 0x63, d, x),
            Mem::M64 => op(s, true, 0x8b, d, x),
        }
    }
    fn escribe(s: &mut Asm, m: Mem, v: R, p: R, i: R) {
        let x = Rm::M(p, Some((i, m.escala())), 0);
        match m {
            Mem::U8 | Mem::S8 => ent(s, &[], false, Some(v), &[0x88], v, x),
            Mem::U16 | Mem::S16 => ent(s, &[0x66], false, None, &[0x89], v, x),
            Mem::U32 | Mem::S32 => op(s, false, 0x89, v, x),
            Mem::M64 => op(s, true, 0x89, v, x),
        }
    }
    fn flee(s: &mut Asm, doble: bool, d: R, p: R, i: R) {
        vex(s, sd(doble), 1, false, 0x10, d, 0, Rm::M(p, Some((i, 2 + doble as u8)), 0));
    }
    fn fescribe(s: &mut Asm, doble: bool, v: R, p: R, i: R) {
        vex(s, sd(doble), 1, false, 0x11, v, 0, Rm::M(p, Some((i, 2 + doble as u8)), 0));
    }
    fn de_casa(s: &mut Asm, d: R, b: Base, i: usize) {
        let base = if b == Base::Regs {
            RBX
        } else {
            op(s, true, 0x8b, d, Rm::M(RBP, None, 8));
            d
        };
        op(s, true, 0x8b, d, Rm::M(base, None, 8 * i as i32));
    }
    fn a_casa(s: &mut Asm, v: R, b: Base, i: usize) {
        let base = if b == Base::Regs {
            RBX
        } else {
            assert!(v != RCX, "la dirección pisaría el valor");
            op(s, true, 0x8b, RCX, Rm::M(RBP, None, 8));
            RCX
        };
        op(s, true, 0x89, v, Rm::M(base, None, 8 * i as i32));
    }
    fn fde_casa(s: &mut Asm, d: R, i: usize) {
        vex(s, Pp::F3, 1, false, 0x7e, d, 0, Rm::M(RBX, None, 8 * i as i32));
    }
    fn fa_casa(s: &mut Asm, v: R, i: usize) {
        vex(s, Pp::P66, 1, false, 0xd6, v, 0, Rm::M(RBX, None, 8 * i as i32));
    }

    fn fmueve(s: &mut Asm, d: R, a: R) {
        vex(s, Pp::No, 1, false, 0x28, d, 0, Rm::R(a));
    }
    fn a_flotante(s: &mut Asm, d: R, a: R) {
        vex(s, Pp::P66, 1, true, 0x6e, d, 0, Rm::R(a));
    }
    fn a_entero(s: &mut Asm, d: R, a: R) {
        vex(s, Pp::P66, 1, true, 0x7e, a, 0, Rm::R(d));
    }
    fn sabe_dos(_: Fdos) -> bool {
        true
    }
    fn fdos(s: &mut Asm, op: Fdos, doble: bool, d: R, a: R, b: R) {
        let k = match op {
            Fdos::Suma => 0x58,
            Fdos::Resta => 0x5c,
            Fdos::Por => 0x59,
            Fdos::Entre => 0x5e,
            // Las de la CPU no propagan los NaN ni distinguen los ceros.
            Fdos::Min | Fdos::Max => {
                let (raro, igual, fin) = (s.marca(), s.marca(), s.marca());
                ucomis(s, doble, a, b);
                salta_si(s, PARIDAD, raro);
                salta_si(s, 4, igual);
                vex(s, sd(doble), 1, false, if op == Fdos::Min { 0x5d } else { 0x5f }, d, a, Rm::R(b));
                Self::ve(s, fin);
                s.aqui(raro);
                vex(s, sd(doble), 1, false, 0x58, d, a, Rm::R(b));
                Self::ve(s, fin);
                s.aqui(igual);
                // Iguales salvo, quizá, el signo del cero.
                vex(s, Pp::No, 1, false, if op == Fdos::Min { 0x56 } else { 0x54 }, d, a, Rm::R(b));
                return s.aqui(fin);
            }
        };
        vex(s, sd(doble), 1, false, k, d, a, Rm::R(b));
    }
    fn sabe_uno(_: Funo) -> bool {
        true
    }
    fn funo(s: &mut Asm, op: Funo, doble: bool, d: R, a: R) {
        let mas = if doble { 0 } else { 32 };
        match op {
            // Los 32 bits altos de un `f32` siguen a cero.
            Funo::Menos => {
                unos(s, 63, mas);
                vex(s, Pp::No, 1, false, 0x57, d, a, Rm::R(X));
            }
            Funo::Abs => {
                unos(s, 0, 1 + mas);
                vex(s, Pp::No, 1, false, 0x54, d, a, Rm::R(X));
            }
            Funo::Raiz => vex(s, sd(doble), 1, false, 0x51, d, a, Rm::R(a)),
            Funo::Abajo | Funo::Arriba => {
                vex(s, Pp::P66, 3, false, 0x0a + doble as u8, d, a, Rm::R(a));
                s.b.push(if op == Funo::Abajo { 9 } else { 10 });
            }
        }
    }
    fn sabe_fma() -> bool {
        true
    }
    fn fma(s: &mut Asm, doble: bool, d: R, a: R, b: R, c: R) {
        // 231: `d = x * y + d`. 213: `d = x * d + y`.
        let (k, x, y) = if d == a && d != c {
            (0xa9, b, c)
        } else if d == b && d != c {
            (0xa9, a, c)
        } else {
            if d != c {
                Self::fmueve(s, d, c);
            }
            (0xb9, a, b)
        };
        vex(s, Pp::P66, 2, doble, k, d, x, Rm::R(y));
    }
    fn felige(s: &mut Asm, c: Cond, d: R, a: R, b: R) {
        Self::a_entero(s, RAX, b);
        Self::a_entero(s, RCX, a);
        Self::elige(s, c, RAX, RCX, RAX);
        Self::a_flotante(s, d, RAX);
    }
    fn fsalta(s: &mut Asm, c: Cmp, si: bool, doble: bool, a: R, b: R, m: Marca) {
        let (a, b, c) = match c {
            Cmp::Menor => (b, a, Cmp::Mayor),
            Cmp::MenorIgual => (b, a, Cmp::MayorIgual),
            _ => (a, b, c),
        };
        ucomis(s, doble, a, b);
        match c {
            Cmp::Mayor => salta_si(s, if si { 7 } else { 6 }, m),
            Cmp::MayorIgual => salta_si(s, if si { 3 } else { 2 }, m),
            // Con un NaN también se enciende la de «iguales».
            _ if (c == Cmp::Igual) == si => {
                let no = s.marca();
                salta_si(s, PARIDAD, no);
                salta_si(s, 4, m);
                s.aqui(no);
            }
            _ => {
                salta_si(s, PARIDAD, m);
                salta_si(s, 5, m);
            }
        }
    }
    fn fsi(s: &mut Asm, c: Cmp, doble: bool, d: R, a: R, b: R) {
        vex(s, sd(doble), 1, false, 0xc2, X, a, Rm::R(b));
        s.b.push(match c {
            Cmp::Igual => 0,
            Cmp::Distinto => 4,
            Cmp::Menor => 0x11,
            Cmp::MenorIgual => 0x12,
            Cmp::Mayor => 0x1e,
            Cmp::MayorIgual => 0x1d,
        });
        vex(s, Pp::P66, 1, false, 0x7e, X, 0, Rm::R(d)); // vmovd
        con_numero(s, false, 4, d, 1);
    }
    fn convierte_entero(s: &mut Asm, signo: bool, doble: bool, d: R, a: R) {
        let cvt = |s: &mut Asm, a: R| {
            cero(s, d); // deja a cero los bits altos
            vex(s, sd(doble), 1, true, 0x2a, d, d, Rm::R(a));
        };
        if signo {
            return cvt(s, a);
        }
        let (grande, fin) = (s.marca(), s.marca());
        Self::compara(s, a, O::I(0));
        Self::salta(s, Cond::MenorS, grande);
        cvt(s, a);
        Self::ve(s, fin);
        s.aqui(grande);
        // La mitad, sin perder si había algo por debajo, y se dobla.
        Self::alu(s, Alu::Y, false, RDX, a, O::I(1));
        Self::alu(s, Alu::Der, true, RCX, a, O::I(1));
        Self::alu(s, Alu::O, true, RCX, RCX, O::R(RDX));
        cvt(s, RCX);
        Self::fdos(s, Fdos::Suma, doble, d, d, d);
        s.aqui(fin);
    }
    fn convierte_flotante(s: &mut Asm, a_doble: bool, d: R, a: R) {
        // Los bits altos salen del segundo operando.
        cero(s, X);
        vex(s, sd(!a_doble), 1, false, 0x5a, d, X, Rm::R(a));
    }
    fn trunca(s: &mut Asm, doble: bool, d: R, a: R, _: Marca) {
        cvtt(s, doble, d, a);
    }
    fn sabe_trunca_sat() -> bool {
        true
    }
    fn trunca_sat(s: &mut Asm, signo: bool, doble: bool, d: R, a: R) {
        let fin = s.marca();
        // Restar 1 solo desborda con el mínimo, que es lo que da la CPU si no cabe.
        let cabe = |s: &mut Asm, m: Marca| {
            con_numero(s, true, 7, d, 1);
            salta_si(s, NO_DESBORDA, m);
        };
        let positivo = s.marca();
        if signo {
            cvtt(s, doble, d, a);
            cabe(s, fin);
            cero(s, X);
            ucomis(s, doble, a, X);
            salta_si(s, 7, positivo);
            // Un NaN da 0. Lo demás es el mínimo, que ya está.
            let nan = s.marca();
            salta_si(s, PARIDAD, nan);
            Self::ve(s, fin);
            s.aqui(nan);
            Self::pon(s, d, 0);
            Self::ve(s, fin);
            s.aqui(positivo);
            Self::pon(s, d, i64::MAX as u64);
        } else {
            cero(s, X);
            ucomis(s, doble, a, X);
            salta_si(s, 7, positivo);
            Self::pon(s, d, 0);
            Self::ve(s, fin);
            s.aqui(positivo);
            cvtt(s, doble, d, a);
            cabe(s, fin);
            // De 2^63 en adelante: se resta y se vuelve a poner.
            let bien = s.marca();
            Self::pon(s, RCX, if doble { ((1u64 << 63) as f64).to_bits() } else { ((1u64 << 63) as f32).to_bits() as u64 });
            Self::a_flotante(s, X, RCX);
            Self::fdos(s, Fdos::Resta, doble, X, a, X);
            cvtt(s, doble, d, X);
            cabe(s, bien);
            Self::pon(s, d, u64::MAX);
            Self::ve(s, fin);
            s.aqui(bien);
            ent(s, &[], true, None, &[0x0f, 0xba], 7, Rm::R(d)); // btc d, 63
            s.b.push(63);
        }
        s.aqui(fin);
    }
}
