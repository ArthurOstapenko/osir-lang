//! Traduce el bytecode a instrucciones de la máquina, de una pasada y sin `clang`: tarda
//! microsegundos y quita el reparto, que es casi todo lo que cuesta interpretar (spec/run.md §3).
//!
//! Cada instrucción del bytecode pasa a unas pocas de la CPU con el mismo resultado, bit a bit, y las
//! mismas comprobaciones. Los registros del bytecode más usados van en registros de la CPU, según el
//! tramo en que viven; los demás se quedan en su sitio de siempre, su «casa». Lo que no tiene
//! traducción lo hace [`crate::maquina::aparte`], igual que al interpretar. Si no hay memoria
//! ejecutable, o en otra máquina, el programa se interpreta.
//!
//! [`Maquina`] es lo que cambia de una CPU a otra. Todas sus operaciones admiten que el destino sea
//! también un operando.
#![cfg_attr(not(con_jit), allow(dead_code))]
#[cfg(all(con_jit, target_arch = "aarch64"))]
mod arm64;
#[cfg(con_jit)]
mod memoria;
#[cfg(not(con_jit))]
#[path = "jit/sin_memoria.rs"]
mod memoria;
mod pasadas;
#[cfg(all(con_jit, target_arch = "x86_64"))]
mod x86;

use crate::Trampa;
use crate::bloques::{Entrada, Paso};
use crate::maquina::{self, Cod, Estado, Ins};
use crate::ops::K;
use crate::programa::De;
use crate::{Programa, maquina::Vista};
use memoria::Memoria;
use osir_core::{IntSem, IoOp};
use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

#[cfg(all(con_jit, target_arch = "aarch64"))]
type Esta = arm64::Arm64;
#[cfg(all(con_jit, target_arch = "x86_64"))]
type Esta = x86::X86;

/// Un registro de la CPU.
pub type R = u8;
pub type Marca = u32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum O {
    R(R),
    I(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alu {
    Suma,
    Resta,
    Y,
    O,
    X,
    Izq,
    Der,
    /// Con signo.
    DerS,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    Igual,
    Distinto,
    MenorU,
    MenorIgualU,
    MayorU,
    MayorIgualU,
    MenorS,
    MenorIgualS,
    MayorS,
    MayorIgualS,
}

impl Cond {
    fn no(self) -> Cond {
        use Cond::*;
        match self {
            Igual => Distinto,
            Distinto => Igual,
            MenorU => MayorIgualU,
            MenorIgualU => MayorU,
            MayorU => MenorIgualU,
            MayorIgualU => MenorU,
            MenorS => MayorIgualS,
            MenorIgualS => MayorS,
            MayorS => MenorIgualS,
            MayorIgualS => MenorS,
        }
    }
}

impl Cond {
    /// La de `b` con `a`.
    fn al_reves(self) -> Cond {
        use Cond::*;
        match self {
            Igual | Distinto => self,
            MenorU => MayorU,
            MenorIgualU => MayorIgualU,
            MayorU => MenorU,
            MayorIgualU => MenorIgualU,
            MenorS => MayorS,
            MenorIgualS => MayorIgualS,
            MayorS => MenorS,
            MayorIgualS => MenorIgualS,
        }
    }
}

/// Comparación en coma flotante: con un NaN solo se cumple `Distinto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Igual,
    Distinto,
    Menor,
    MenorIgual,
    Mayor,
    MayorIgual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fdos {
    Suma,
    Resta,
    Por,
    Entre,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Funo {
    Menos,
    Abs,
    Raiz,
    Abajo,
    Arriba,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cuenta {
    CerosDelante,
    CerosDetras,
    Unos,
}

/// Un elemento en memoria. Los estrechos se extienden al leerlos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mem {
    U8,
    S8,
    U16,
    S16,
    U32,
    S32,
    M64,
}

impl Mem {
    fn escala(self) -> u8 {
        match self {
            Mem::U8 | Mem::S8 => 0,
            Mem::U16 | Mem::S16 => 1,
            Mem::U32 | Mem::S32 => 2,
            Mem::M64 => 3,
        }
    }
}

/// Dónde está la casa de un valor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    Regs,
    Vistas,
}

/// Lo que ve el código traducido. Lo leen las dos máquinas por su posición.
#[repr(C)]
struct Ctx {
    regs: *mut u64,
    vistas: *mut Vista,
    para: *const AtomicBool,
    ayuda: unsafe extern "C" fn(*mut Ctx, u32) -> u32,
    cod: *const Ins,
    e: *mut Estado<'static>,
}
const PARA: usize = 16;
const AYUDA: usize = 24;

/// Lo que se va escribiendo, con los saltos por resolver.
#[derive(Default)]
pub struct Asm {
    b: Vec<u8>,
    marcas: Vec<u32>,
    /// Dónde, a qué marca, y qué clase de salto es para la máquina.
    parches: Vec<(u32, Marca, u8)>,
}

impl Asm {
    fn marca(&mut self) -> Marca {
        self.marcas.push(u32::MAX);
        self.marcas.len() as Marca - 1
    }
    fn aqui(&mut self, m: Marca) {
        self.marcas[m as usize] = self.b.len() as u32;
    }
    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&v.to_le_bytes());
    }
    fn parche(&mut self, m: Marca, clase: u8) {
        self.parches.push((self.b.len() as u32, m, clase));
    }
}

/// Una CPU. `ancha`: 64 bits en vez de 32. `doble`: `f64` en vez de `f32`.
pub trait Maquina {
    /// Registros enteros para los valores: los que una llamada puede pisar y los que no.
    const ENTEROS: [&[R]; 2];
    const FLOTANTES: [&[R]; 2];
    /// Para cuentas intermedias. El primero es donde vuelve lo que da una llamada.
    const T: [R; 3];
    const F: [R; 3];
    /// Un registro que vale siempre cero. Vale para mover, comparar, elegir y escribir.
    const CERO: Option<R>;
    /// La división con signo no falla con `MIN / -1`.
    const DIVIDE_MIN: bool;

    fn parchea(b: &mut [u8], en: usize, hasta: usize, clase: u8) -> Option<()>;
    /// Guarda lo que hay que devolver igual, toma el contexto y salta a donde le digan.
    fn prologo(s: &mut Asm);
    fn epilogo(s: &mut Asm);
    /// Llama a [`ayuda`]. Lo que da queda en `T[0]`.
    fn llama(s: &mut Asm, pc: u32);
    /// Vuelve a leer de dónde se mira si hay que parar.
    fn cambia_para(s: &mut Asm);
    /// Salta a `m` si han pedido parar. Solo pisa `T[1]`.
    fn mira_para(s: &mut Asm, m: Marca);

    fn mueve(s: &mut Asm, d: R, a: R);
    /// No cambia el resultado de una comparación.
    fn pon(s: &mut Asm, d: R, v: u64);
    fn cabe(op: Alu, ancha: bool, v: u64) -> bool;
    fn cabe_comparar(v: u64) -> bool;
    /// Con 32 bits, el resultado queda extendido con ceros.
    fn alu(s: &mut Asm, op: Alu, ancha: bool, d: R, a: R, b: O);
    fn niega(s: &mut Asm, d: R, a: R);
    fn mul(s: &mut Asm, ancha: bool, d: R, a: R, b: R);
    /// `d = a * b + c`.
    fn mul_suma(s: &mut Asm, ancha: bool, d: R, a: R, b: R, c: R);
    /// De 64 bits. `b` no es cero. No admite operandos en `T`, salvo `a` en `T[0]` y `b` en `T[1]`.
    fn divide(s: &mut Asm, signo: bool, resto: bool, d: R, a: R, b: R);
    /// Salta a `mal` si el resultado de 64 bits no cabe.
    fn suma_justa(s: &mut Asm, signo: bool, resta: bool, d: R, a: R, b: R, mal: Marca);
    fn mul_justa(s: &mut Asm, signo: bool, d: R, a: R, b: R, mal: Marca);
    /// Deja `a` como lo guarda un registro de tipo `k`.
    fn normaliza(s: &mut Asm, k: K, d: R, a: R);
    fn sabe_contar() -> bool;
    /// Sobre 64 bits.
    fn cuenta(s: &mut Asm, c: Cuenta, d: R, a: R);

    /// De 64 bits.
    fn compara(s: &mut Asm, a: R, b: O);
    fn salta(s: &mut Asm, c: Cond, m: Marca);
    fn salta_cero(s: &mut Asm, cero: bool, a: R, m: Marca);
    fn ve(s: &mut Asm, m: Marca);
    fn si(s: &mut Asm, c: Cond, d: R);
    fn elige(s: &mut Asm, c: Cond, d: R, a: R, b: R);

    fn lee(s: &mut Asm, m: Mem, d: R, p: R, i: R);
    fn escribe(s: &mut Asm, m: Mem, v: R, p: R, i: R);
    fn flee(s: &mut Asm, doble: bool, d: R, p: R, i: R);
    fn fescribe(s: &mut Asm, doble: bool, v: R, p: R, i: R);
    fn de_casa(s: &mut Asm, d: R, b: Base, i: usize);
    fn a_casa(s: &mut Asm, v: R, b: Base, i: usize);
    fn fde_casa(s: &mut Asm, d: R, i: usize);
    fn fa_casa(s: &mut Asm, v: R, i: usize);

    fn fmueve(s: &mut Asm, d: R, a: R);
    /// Los 64 bits, de un entero a un flotante y al revés.
    fn a_flotante(s: &mut Asm, d: R, a: R);
    fn a_entero(s: &mut Asm, d: R, a: R);
    fn sabe_dos(op: Fdos) -> bool;
    fn fdos(s: &mut Asm, op: Fdos, doble: bool, d: R, a: R, b: R);
    fn sabe_uno(op: Funo) -> bool;
    fn funo(s: &mut Asm, op: Funo, doble: bool, d: R, a: R);
    fn sabe_fma() -> bool;
    /// `d = a * b + c` con un solo redondeo.
    fn fma(s: &mut Asm, doble: bool, d: R, a: R, b: R, c: R);
    fn felige(s: &mut Asm, c: Cond, d: R, a: R, b: R);
    /// Salta si `a c b` vale `si`.
    fn fsalta(s: &mut Asm, c: Cmp, si: bool, doble: bool, a: R, b: R, m: Marca);
    fn fsi(s: &mut Asm, c: Cmp, doble: bool, d: R, a: R, b: R);
    fn convierte_entero(s: &mut Asm, signo: bool, doble: bool, d: R, a: R);
    fn convierte_flotante(s: &mut Asm, a_doble: bool, d: R, a: R);
    /// Trunca a `i64`. Con un NaN salta a `mal` o, como con lo que no cabe, da un valor que no
    /// cabe en 32 bits.
    fn trunca(s: &mut Asm, doble: bool, d: R, a: R, mal: Marca);
    /// Trunca y satura a `i64` o `u64`, con 0 para un NaN.
    fn sabe_trunca_sat() -> bool;
    fn trunca_sat(s: &mut Asm, signo: bool, doble: bool, d: R, a: R);
}

// ---------------------------------------------------------------------------
// Qué lee y qué escribe cada instrucción
// ---------------------------------------------------------------------------

/// Lo que hace una `Llama`, para traducirla sin llamar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cual {
    Prim(Prim, K, IntSem),
    /// De un tipo a otro.
    Convierte(K, K, IntSem),
}

impl Cual {
    /// Si cuesta como una suma.
    pub fn barata(self) -> bool {
        !matches!(self, Cual::Prim(Prim::Div | Prim::Rem | Prim::Sqrt, ..))
    }
}

/// A mano porque `IntSem` no tiene el suyo.
impl std::hash::Hash for Cual {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match *self {
            Cual::Prim(p, k, sem) => (p, k, sem as u8).hash(h),
            Cual::Convierte(de, a, sem) => (de, a, sem as u8).hash(h),
        }
    }
}

macro_rules! prims {
    ($($n:ident $t:literal)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum Prim { $($n),* }
        impl Prim {
            pub fn de(op: &str) -> Option<Prim> {
                match op { $($t => Some(Prim::$n),)* _ => None }
            }
        }
    };
}
prims! {
    Add "add" Sub "sub" Mul "mul" Div "div" Rem "rem" Min "min" Max "max" Shl "shl" Shr "shr"
    Neg "neg" Abs "abs" Clz "clz" Ctz "ctz" Popcount "popcount" Not "not" And "and" Or "or" Xor "xor"
    Eq "eq" Ne "ne" Lt "lt" Le "le" Gt "gt" Ge "ge" IsNan "is_nan"
    Fma "fma" Sqrt "sqrt" Floor "floor" Ceil "ceil"
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Clase {
    Entero,
    Flotante,
}

/// Cómo usa una instrucción un valor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Uso {
    /// En un registro. `None`: le da igual la clase.
    Lee(Option<Clase>),
    Pone(Option<Clase>),
    /// Es lo mismo que otro valor, si no se sabe más.
    LeeCasa,
    PoneCasa,
}
use Uso::*;

const ENT: Option<Clase> = Some(Clase::Entero);
const FLO: Option<Clase> = Some(Clase::Flotante);

/// Un valor: un registro del bytecode, o la dirección o la longitud de una vista.
type Valor = u32;

/// Una comparación y sus operandos.
#[derive(Clone, Copy)]
enum Compara {
    Entera(Cond, u16, u16),
    Flotante(Cmp, bool, u16, u16),
}

fn comparacion(p: &Programa, i: &Ins) -> Option<Compara> {
    use Cond::*;
    let c = match i.cod {
        Cod::Igual | Cod::SiNoIgual => Igual,
        Cod::Distinto | Cod::SiNoDistinto => Distinto,
        Cod::MenorU | Cod::SiNoMenorU => MenorU,
        Cod::MenorIgualU | Cod::SiNoMenorIgualU => MenorIgualU,
        Cod::MenorS | Cod::SiNoMenorS => MenorS,
        Cod::MenorIgualS | Cod::SiNoMenorIgualS => MenorIgualS,
        Cod::Llama => {
            let Some(Cual::Prim(q, k @ (K::F32 | K::F64), _)) = p.cuales[i.k as usize] else { return None };
            let c = match q {
                Prim::Eq => Cmp::Igual,
                Prim::Ne => Cmp::Distinto,
                Prim::Lt => Cmp::Menor,
                Prim::Le => Cmp::MenorIgual,
                Prim::Gt => Cmp::Mayor,
                Prim::Ge => Cmp::MayorIgual,
                _ => return None,
            };
            return Some(Compara::Flotante(c, k == K::F64, i.a, i.b));
        }
        _ => return None,
    };
    Some(Compara::Entera(c, i.a, i.b))
}

/// La clase de los operandos y la del resultado, si se sabe traducir.
fn sabe<M: Maquina>(c: Cual) -> Option<(Clase, Clase)> {
    use Clase::*;
    use IntSem::*;
    use Prim::*;
    match c {
        Cual::Prim(p, k, _) if k.float() => {
            let hay = match p {
                Eq | Ne | Lt | Le | Gt | Ge | IsNan => return Some((Flotante, Entero)),
                Add | Sub | Mul | Div => true,
                Min => M::sabe_dos(Fdos::Min),
                Max => M::sabe_dos(Fdos::Max),
                Neg => M::sabe_uno(Funo::Menos),
                Abs => M::sabe_uno(Funo::Abs),
                Sqrt => M::sabe_uno(Funo::Raiz),
                Floor => M::sabe_uno(Funo::Abajo),
                Ceil => M::sabe_uno(Funo::Arriba),
                Fma => M::sabe_fma(),
                _ => false,
            };
            hay.then_some((Flotante, Flotante))
        }
        Cual::Prim(_, K::Bool, _) => None,
        Cual::Prim(p, k, sem) => {
            let (ancho, signo) = (k.bytes() == 8, k.signed());
            let hay = match (p, sem) {
                (Add | Sub | Mul, Wrap | Trap) => true,
                (Sub, Sat) if !signo => true,
                (Add | Sub | Mul, Sat) => !ancho || p == Add && !signo,
                (Div, Sat) => !(ancho && signo),
                (Div | Rem | Min | Max, _) => true,
                (Shl | Shr, Wrap | Trap) => true,
                (Neg, Wrap) | (Abs, Wrap) => true,
                (Neg, Trap) => !ancho,
                (Clz | Ctz | Popcount, _) => M::sabe_contar(),
                (Lt | Le | Gt | Ge | Eq | Ne, _) => true,
                _ => false,
            };
            hay.then_some((Entero, Entero))
        }
        Cual::Convierte(de, a, sem) => match (de.float(), a.float()) {
            (true, true) => Some((Flotante, Flotante)),
            (false, true) => (de != K::Bool).then_some((Entero, Flotante)),
            (true, false) if sem == Sat => M::sabe_trunca_sat().then_some((Flotante, Entero)),
            (true, false) => (a.bytes() < 8).then_some((Flotante, Entero)),
            (false, false) => (de != K::Bool && a != K::Bool).then_some((Entero, Entero)),
        },
    }
}

/// Si la hace [`ayuda`], con todos los valores en su casa.
fn aparte<M: Maquina>(p: &Programa, i: &Ins) -> bool {
    match i.cod {
        Cod::Llama => p.cuales[i.k as usize].and_then(sabe::<M>).is_none(),
        Cod::Reserva | Cod::Mira | Cod::Bloque | Cod::Es | Cod::Nativa | Cod::Tantea | Cod::Acaba => true,
        _ => false,
    }
}

struct Traduce<'p, M> {
    p: &'p Programa,
    /// El bytecode, con algunos registros juntos ([`Traduce::junta_copias`]). El de `p` es el que usa
    /// [`ayuda`]: los que ella toca no cambian de nombre.
    cod: Vec<Ins>,
    /// Un bucle por el que también se entra, y los registros que valen algo ahí y han cambiado de nombre.
    bucle: Option<usize>,
    nombres: Vec<(u16, u16)>,
    s: Asm,
    /// El registro de la CPU de cada valor.
    donde: Vec<Option<(Clase, R)>>,
    vidas: Vec<Vida>,
    /// Lo que vale un registro que no cambia nunca.
    fijo: Vec<Option<u64>>,
    /// La comparación que hace esta misma instrucción, en vez de la que la calculaba.
    junta: Vec<Option<Compara>>,
    /// Ya la hace otra.
    sobra: Vec<bool>,
    /// El índice cae dentro seguro: lo acota el bucle.
    dentro: Vec<bool>,
    pc: Vec<Marca>,
    trampas: [Option<Marca>; 5],
    fin: Marca,
    m: PhantomData<M>,
}

#[derive(Clone, Copy)]
struct Vida {
    /// Desde la primera instrucción que lo toca hasta la última: `2j` al leer y `2j + 1` al escribir.
    /// Vacía, `desde > hasta`.
    desde: u32,
    hasta: u32,
    peso: f32,
    flotante: f32,
    /// Lo escribe el código traducido: su casa puede no estar al día.
    sucio: bool,
}

/// Con más instrucciones que estas, interpretar es más seguro que esperar.
const TOPE: usize = 200_000;

pub struct Codigo {
    mem: Memoria,
    /// Por dónde se entra para seguir en cada instrucción.
    entradas: Vec<(usize, usize)>,
    /// Un bucle por el que se puede seguir después de interpretar, y los registros que ahí valen algo y
    /// han cambiado de nombre.
    bucle: Option<usize>,
    nombres: Vec<(u16, u16)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cuando {
    Nunca,
    /// Después de interpretar bastante.
    Normal,
    /// Después de interpretar estas instrucciones de bucles.
    Tras(isize),
    Siempre,
}

impl Cuando {
    /// Las instrucciones que se interpretan antes de traducir un programa de `n`: más o menos, las que
    /// daría tiempo a hacer mientras se traduce. Si acaba antes no se pierde nada, y si no, se tarda
    /// como mucho el doble que acertando a la primera.
    pub fn cuerda(self, n: usize) -> isize {
        match self {
            Cuando::Normal => 30_000 + 300 * n as isize,
            Cuando::Tras(n) => n,
            Cuando::Nunca | Cuando::Siempre => 0,
        }
    }
}

/// `OSIRC_RUN_JIT=0` interpreta siempre, `OSIRC_RUN_JIT=1` traduce antes de empezar, aunque no haya
/// bucles, y otro número, después de interpretar esas instrucciones: los dos últimos solo sirven para
/// probar. En una máquina de la que no se conocen las instrucciones se interpreta.
pub fn cuando() -> Cuando {
    static CUANDO: OnceLock<Cuando> = OnceLock::new();
    *CUANDO.get_or_init(|| {
        #[cfg(not(con_jit))]
        let sabe = false;
        #[cfg(all(con_jit, target_arch = "x86_64"))]
        let sabe = x86::hay();
        #[cfg(all(con_jit, target_arch = "aarch64"))]
        let sabe = true;
        let pide = std::env::var("OSIRC_RUN_JIT").ok().and_then(|v| v.parse::<isize>().ok());
        match pide {
            _ if !sabe => Cuando::Nunca,
            Some(0) => Cuando::Nunca,
            Some(1) => Cuando::Siempre,
            Some(n) if n > 1 => Cuando::Tras(n),
            _ => Cuando::Normal,
        }
    })
}

/// `None` si no hace falta o no se puede: se interpreta. `bucle`: por dónde se va a seguir.
#[cfg(con_jit)]
pub fn compila(p: &Programa, bucle: Option<usize>) -> Option<Codigo> {
    if cuando() == Cuando::Nunca || p.cod.len() > TOPE {
        return None;
    }
    let (b, entradas, nombres) = traduce::<Esta>(p, bucle)?;
    Some(Codigo { mem: Memoria::con(&b)?, entradas, bucle, nombres })
}
#[cfg(not(con_jit))]
pub fn compila(_: &Programa, _: Option<usize>) -> Option<Codigo> {
    None
}

impl Codigo {
    /// Si se puede seguir por `bucle`, después de interpretar hasta ahí. Deja en `r` cada valor donde lo
    /// busca este código.
    pub fn sigue(&self, bucle: usize, r: &mut [u64]) -> bool {
        let hay = self.bucle == Some(bucle);
        if hay {
            self.nombres.iter().for_each(|&(de, a)| r[a as usize] = r[de as usize]);
        }
        hay
    }

    /// # Safety
    /// Como [`maquina::ejecuta`], con el mismo programa del que sale.
    pub unsafe fn ejecuta(&self, p: &Programa, desde: usize, r: &mut [u64], e: &mut Estado) -> Result<(), Trampa> {
        let Some(&(_, en)) = self.entradas.iter().find(|x| x.0 == desde) else {
            return unsafe { maquina::ejecuta::<false>(&p.cod, desde, r, e) };
        };
        let mut c = Ctx {
            regs: r.as_mut_ptr(),
            vistas: e.vistas.as_mut_ptr(),
            para: e.senal(),
            ayuda,
            cod: p.cod.as_ptr(),
            e: std::ptr::from_mut(e).cast(),
        };
        // SAFETY: el principio de `mem` es el prólogo, con esta firma.
        let entra: unsafe extern "C" fn(*mut Ctx, *const u8) -> u32 = unsafe { std::mem::transmute(self.mem.en(0)) };
        match unsafe { entra(&mut c, self.mem.en(en)) } {
            0 => Ok(()),
            n => Err(TRAMPAS[n as usize - 1]),
        }
    }
}

const TRAMPAS: [Trampa; 5] =
    [Trampa::Indice, Trampa::Aritmetica, Trampa::Precondicion, Trampa::Memoria, Trampa::Detenida];
/// Lo que da [`ayuda`] si hay que saltar.
const SALTA: u32 = 6;

fn codigo(t: Trampa) -> usize {
    TRAMPAS.iter().position(|x| *x == t).unwrap()
}

/// Hace la instrucción `pc` como el intérprete.
unsafe extern "C" fn ayuda(c: *mut Ctx, pc: u32) -> u32 {
    // SAFETY: `c` lo ha hecho `Codigo::ejecuta` y solo lo usa este hilo.
    unsafe {
        let c = &mut *c;
        let (i, e) = (&*c.cod.add(pc as usize), &mut *c.e);
        let r = maquina::aparte(i, c.regs, e, &*c.para);
        if let Cod::Tantea | Cod::Acaba = i.cod {
            c.para = e.senal();
        }
        match r {
            Ok(false) => 0,
            Ok(true) => SALTA,
            Err(t) => codigo(t) as u32 + 1,
        }
    }
}

type Traducido = (Vec<u8>, Vec<(usize, usize)>, Vec<(u16, u16)>);

fn traduce<M: Maquina>(p: &Programa, bucle: Option<usize>) -> Option<Traducido> {
    let mut fijo = vec![None; p.regs];
    for &(r, v) in &p.constantes {
        fijo[r as usize] = Some(v);
    }
    let mut s = Asm::default();
    let pc = (0..=p.cod.len()).map(|_| s.marca()).collect();
    let fin = s.marca();
    let mut t = Traduce::<M> {
        p,
        cod: p.cod.clone(),
        bucle,
        nombres: vec![],
        s,
        donde: vec![],
        vidas: vec![],
        fijo,
        junta: vec![None; p.cod.len()],
        sobra: vec![false; p.cod.len()],
        dentro: vec![false; p.cod.len()],
        pc,
        trampas: [None; 5],
        fin,
        m: PhantomData,
    };
    t.junta_copias();
    t.acota_indices();
    t.une();
    t.reparte()?;
    t.escribe()
}

impl<M: Maquina> Traduce<'_, M> {
    fn vp(&self, v: u16) -> Valor {
        self.p.regs as Valor + 2 * v as Valor
    }
    fn vn(&self, v: u16) -> Valor {
        self.vp(v) + 1
    }

    /// Lo que toca la instrucción `j`, en el orden en que lo toca.
    fn usos(&self, j: usize, mut f: impl FnMut(Valor, Uso)) {
        let i = &self.cod[j];
        if self.sobra[j] {
            return;
        }
        let mut r = |x: u16, u: Uso| f(x as Valor, u);
        if aparte::<M>(self.p, i) {
            match i.cod {
                Cod::Llama => {
                    [i.a, i.b, i.c].into_iter().for_each(|x| r(x, LeeCasa));
                    r(i.d, PoneCasa);
                }
                Cod::Reserva => {
                    r(i.a, LeeCasa);
                    f(self.vp(i.d), PoneCasa);
                    f(self.vn(i.d), PoneCasa);
                }
                Cod::Mira => {
                    f(self.vp(i.d), PoneCasa);
                    f(self.vn(i.d), PoneCasa);
                }
                Cod::Bloque => {
                    let b = &self.p.bloques[i.k as usize];
                    [i.d, b.desde, b.hasta].into_iter().for_each(|x| r(x, LeeCasa));
                    b.entradas.iter().for_each(|e| match *e {
                        Entrada::Rellena { reg, .. } | Entrada::RellenaDe { reg, .. } => r(reg, LeeCasa),
                    });
                    b.pasos.iter().for_each(|p| match *p {
                        Paso::Seguido { base, .. } | Paso::SeguidoSi { base, .. } => r(base, LeeCasa),
                        Paso::Cuenta { desde, .. } => r(desde, LeeCasa),
                        // Solo huecos. Sin `_`: un registro que falte aquí se leería sin poner al día.
                        Paso::Opera { .. } | Paso::OperaSi { .. } | Paso::Salteado { .. } | Paso::SalteadoSi { .. } => {}
                        Paso::Rama { .. } | Paso::Fin { .. } | Paso::Une { .. } => {}
                    });
                    r(i.d, PoneCasa);
                }
                Cod::Es => {
                    let x = &self.p.partes.as_ref().unwrap().es[i.k as usize];
                    x.regs.iter().for_each(|&x| r(x, LeeCasa));
                    x.salen.iter().for_each(|&x| r(x, PoneCasa));
                    if matches!(x.op, IoOp::Map | IoOp::MapOut) {
                        f(self.vp(x.vista), PoneCasa);
                        f(self.vn(x.vista), PoneCasa);
                    }
                }
                Cod::Nativa | Cod::Tantea => {
                    let k = if i.cod == Cod::Nativa { i.k as usize } else { i.a as usize };
                    self.p.partes.as_ref().unwrap().nativas[k].args.iter().for_each(|a| {
                        if let De::R(x, _) = *a {
                            r(x, LeeCasa)
                        }
                    });
                    r(i.d, PoneCasa);
                }
                _ => {}
            }
            return;
        }
        let compara = |c: Compara, r: &mut dyn FnMut(u16, Uso)| match c {
            Compara::Entera(_, a, b) => [a, b].map(|x| r(x, Lee(ENT))),
            Compara::Flotante(_, _, a, b) => [a, b].map(|x| r(x, Lee(FLO))),
        };
        use Cod::*;
        match i.cod {
            Nada | Fin | Atrapa | Salta | Es | Nativa | Tantea | Acaba | Reserva | Mira | Bloque => {}
            Mueve => {
                r(i.a, Lee(None));
                r(i.d, Pone(None));
            }
            SiNo => match self.junta[j] {
                Some(c) => _ = compara(c, &mut r),
                None => r(i.a, Lee(ENT)),
            },
            SiNoIgual | SiNoDistinto | SiNoMenorU | SiNoMenorIgualU | SiNoMenorS | SiNoMenorIgualS => {
                [i.a, i.b].into_iter().for_each(|x| r(x, Lee(ENT)));
            }
            Repite => {
                [i.d, i.b].into_iter().for_each(|x| r(x, Lee(ENT)));
                r(i.d, Pone(ENT));
            }
            Llama => {
                let c = self.p.cuales[i.k as usize].unwrap();
                let (de, a) = sabe::<M>(c).unwrap();
                let n = match c {
                    Cual::Convierte(..) => 1,
                    Cual::Prim(Prim::Fma, ..) => 3,
                    Cual::Prim(p, ..) if uno(p) => 1,
                    _ => 2,
                };
                [i.a, i.b, i.c][..n].iter().for_each(|&x| r(x, Lee(Some(de))));
                r(i.d, Pone(Some(a)));
            }
            MulAdd64 | MulAdd32 => {
                [i.a, i.b, i.c].into_iter().for_each(|x| r(x, Lee(ENT)));
                r(i.d, Pone(ENT));
            }
            AddF32 | SubF32 | MulF32 | AddF64 | SubF64 | MulF64 => {
                [i.a, i.b].into_iter().for_each(|x| r(x, Lee(FLO)));
                r(i.d, Pone(FLO));
            }
            MulAddF32 | MulAddF64 => {
                [i.a, i.b, i.c].into_iter().for_each(|x| r(x, Lee(FLO)));
                r(i.d, Pone(FLO));
            }
            Elige => {
                match self.junta[j] {
                    Some(c) => _ = compara(c, &mut r),
                    None => r(i.a, Lee(ENT)),
                }
                [i.b, i.c].into_iter().for_each(|x| r(x, Lee(None)));
                r(i.d, Pone(None));
            }
            LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | LeePalabra => {
                [i.a, i.c].into_iter().for_each(|x| r(x, Lee(ENT)));
                if !self.dentro[j] {
                    f(self.vn(i.b), Lee(ENT));
                }
                f(self.vp(i.b), Lee(ENT));
                f(i.d as Valor, Pone(if matches!(i.cod, LeeU32 | Lee64) { None } else { ENT }));
            }
            Pon8 | Pon16 | Pon32 | Pon64 | PonPalabra => {
                [i.a, i.c].into_iter().for_each(|x| r(x, Lee(ENT)));
                if !self.dentro[j] {
                    f(self.vn(i.b), Lee(ENT));
                }
                f(self.vp(i.b), Lee(ENT));
                f(i.d as Valor, Lee(if matches!(i.cod, Pon32 | Pon64) { None } else { ENT }));
            }
            Longitud => {
                f(self.vn(i.b), Lee(ENT));
                f(i.d as Valor, Pone(ENT));
            }
            Parte => {
                [i.a, i.c].into_iter().for_each(|x| r(x, Lee(ENT)));
                f(self.vn(i.b), Lee(ENT));
                f(self.vp(i.b), Lee(ENT));
                f(self.vp(i.d), Pone(ENT));
                f(self.vn(i.d), Pone(ENT));
            }
            _ => {
                [i.a, i.b].into_iter().for_each(|x| r(x, Lee(ENT)));
                r(i.d, Pone(ENT));
            }
        }
    }

    /// Junta cada comparación con el salto o la elección que la usa, si es lo único que la usa.
    fn une(&mut self) {
        let p = self.p;
        let n = self.cod.len();
        let (mut lee, mut pone) = (vec![0u32; p.regs], vec![0u32; p.regs]);
        for j in 0..n {
            self.usos(j, |v, u| {
                if let Some(x) = lee.get_mut(v as usize) {
                    match u {
                        Lee(_) | LeeCasa => *x += 1,
                        _ => pone[v as usize] += 1,
                    }
                }
            });
        }
        p.retornos.iter().for_each(|r| lee[r.0 as usize] += 1);
        let mut empieza = vec![false; n + 1];
        for (j, i) in self.cod.iter().enumerate() {
            if i.salta() {
                empieza[i.k as usize] = true;
            }
            if i.corta() {
                empieza[j + 1] = true;
            }
        }
        for j in 0..n {
            let r = self.cod[j].a;
            if !matches!(self.cod[j].cod, Cod::SiNo | Cod::Elige) || lee[r as usize] != 1 || pone[r as usize] != 1 {
                continue;
            }
            let mut q = j;
            while !empieza[q] && q > 0 {
                q -= 1;
                if self.cod[q].escribe() != Some(r) {
                    continue;
                }
                let c = comparacion(p, &self.cod[q]).filter(|c| {
                    let (a, b) = match *c {
                        Compara::Entera(_, a, b) => (a, b),
                        // Elegir con una de coma flotante no ahorra nada.
                        Compara::Flotante(_, _, a, b) if self.cod[j].cod == Cod::SiNo => (a, b),
                        _ => return false,
                    };
                    self.cod[q + 1..j].iter().all(|x| x.escribe().is_none_or(|w| w != a && w != b))
                });
                if c.is_some() {
                    self.junta[j] = c;
                    self.sobra[q] = true;
                }
                break;
            }
        }
    }

    /// Decide qué valores van en registros de la CPU.
    fn reparte(&mut self) -> Option<()> {
        let p = self.p;
        let n = self.cod.len();
        let vacia = Vida { desde: u32::MAX, hasta: 0, peso: 0.0, flotante: 0.0, sucio: false };
        let mut v = vec![vacia; p.regs + 2 * p.vistas];
        // Lo que pesa cada instrucción según los bucles en que está.
        let mut hondo = vec![0i32; n + 1];
        let mut bucles = vec![];
        for (j, i) in self.cod.iter().enumerate() {
            if i.salta() && i.k as usize <= j {
                hondo[i.k as usize] += 1;
                hondo[j + 1] -= 1;
                bucles.push((2 * i.k as u32, 2 * j as u32 + 1));
            }
        }
        let mut cuantos = 0;
        let pesos: Vec<f32> = hondo[..n]
            .iter()
            .map(|h| {
                cuantos += h;
                8f32.powi(cuantos.min(8))
            })
            .collect();
        // Lo que cuestan las llamadas hasta cada instrucción.
        let mut llamadas = vec![0f32; n + 1];
        let mut iguales = vec![];
        for j in 0..n {
            llamadas[j + 1] = llamadas[j] + if aparte::<M>(p, &self.cod[j]) { pesos[j] } else { 0.0 };
            if let Cod::Mueve | Cod::Elige = self.cod[j].cod {
                iguales.push(j);
            }
            self.usos(j, |x, u| {
                let v = &mut v[x as usize];
                let (en, clase) = match u {
                    Lee(c) => (2 * j as u32, c),
                    Pone(c) => (2 * j as u32 + 1, c),
                    LeeCasa => (2 * j as u32, None),
                    PoneCasa => (2 * j as u32 + 1, None),
                };
                let lee = matches!(u, Lee(_) | LeeCasa);
                if v.desde == u32::MAX {
                    // Si lo primero es leerlo, ya valía algo al empezar.
                    v.desde = if lee { 0 } else { en };
                }
                v.hasta = v.hasta.max(en);
                if let Lee(_) | Pone(_) = u {
                    v.peso += pesos[j];
                }
                v.sucio |= matches!(u, Pone(_));
                match clase {
                    Some(Clase::Entero) => v.flotante -= pesos[j],
                    Some(Clase::Flotante) => v.flotante += pesos[j],
                    None => {}
                }
            });
        }
        let ultimo = 2 * n as u32 + 1;
        for &(r, _) in &p.retornos {
            let v = &mut v[r as usize];
            if v.desde == u32::MAX {
                v.desde = 0;
            }
            // `Fin` los deja en su casa.
            v.hasta = v.hasta.max(2 * self.cod.iter().rposition(|i| i.cod == Cod::Fin).unwrap_or(n) as u32);
        }
        // Lo que llega vivo a un bucle vive hasta su final.
        let (dentro, fuera) = anida(&bucles, n)?;
        for v in v.iter_mut().filter(|v| v.desde <= v.hasta) {
            let mut b = dentro[(v.hasta as usize / 2).min(n - 1)];
            while let Some(k) = b.filter(|&k| v.desde < bucles[k].0) {
                v.hasta = v.hasta.max(bucles[k].1);
                b = fuera[k];
            }
        }
        // Una copia va con la clase de lo que copia.
        for _ in 0..2 {
            for &j in &iguales {
                let i = &self.cod[j];
                let otros = if i.cod == Cod::Mueve { [i.a, i.a] } else { [i.b, i.c] };
                for o in otros {
                    let (d, o) = (i.d as usize, o as usize);
                    if v[d].flotante == 0.0 && self.fijo[o].is_none() {
                        v[d].flotante = v[o].flotante.signum() * (v[o].flotante != 0.0) as u8 as f32;
                    }
                    if v[o].flotante == 0.0 {
                        v[o].flotante = v[d].flotante.signum() * (v[d].flotante != 0.0) as u8 as f32;
                    }
                }
            }
        }
        // Un número que cabe en la instrucción, o que se pone con una, no necesita registro.
        for (v, f) in v.iter_mut().zip(&self.fijo) {
            if let Some(x) = *f
                && (v.flotante <= 0.0 && x < 1 << 16)
            {
                // Casi siempre va dentro de la instrucción: solo si sobran registros.
                v.peso *= if x == 0 { 0.0 } else { 1e-6 };
            }
        }

        let mut orden: Vec<Valor> = (0..v.len() as u32).filter(|&x| v[x as usize].peso > 0.0 && v[x as usize].desde <= v[x as usize].hasta).collect();
        orden.sort_by(|&a, &b| {
            let (a, b) = (&v[a as usize], &v[b as usize]);
            b.peso.total_cmp(&a.peso).then((a.hasta - a.desde).cmp(&(b.hasta - b.desde)))
        });
        let mut ocupa: [Vec<Vec<(u32, u32)>>; 2] = [vec![vec![]; 32], vec![vec![]; 32]];
        let mut donde = vec![None; v.len()];
        for x in orden {
            let w = v[x as usize];
            let clase = if w.flotante > 0.0 { Clase::Flotante } else { Clase::Entero };
            // Llamadas que quedan dentro: no cuentan las de sus extremos.
            let (a, b) = (w.desde.div_ceil(2) as usize, (w.hasta.saturating_sub(1) / 2 + 1) as usize);
            let a = a.min(n);
            let coste = if b > a { llamadas[b.min(n)] - llamadas[a] } else { 0.0 };
            let [libres, fijos] = if clase == Clase::Entero { M::ENTEROS } else { M::FLOTANTES };
            let grupos = if coste > 0.0 { [fijos, if 2.0 * coste < w.peso { libres } else { &[] }] } else { [libres, fijos] };
            let ocupa = &mut ocupa[clase as usize];
            for &r in grupos.into_iter().flatten() {
                let o = &mut ocupa[r as usize];
                let k = o.partition_point(|y| y.1 < w.desde);
                if o.get(k).is_none_or(|y| y.0 > w.hasta) {
                    o.insert(k, (w.desde, w.hasta));
                    donde[x as usize] = Some((clase, r));
                    break;
                }
            }
        }
        debug_assert!(v.iter().all(|v| v.hasta <= ultimo));
        self.vidas = v;
        self.donde = donde;
        Some(())
    }

    // -----------------------------------------------------------------------
    // Operandos
    // -----------------------------------------------------------------------

    fn casa(&self, x: Valor) -> (Base, usize) {
        let x = x as usize;
        if x < self.p.regs { (Base::Regs, x) } else { (Base::Vistas, x - self.p.regs) }
    }

    /// El entero `x`, en su registro o en `t`.
    fn ev(&mut self, x: Valor, t: R) -> R {
        match self.donde[x as usize] {
            Some((Clase::Entero, r)) => r,
            Some((Clase::Flotante, r)) => {
                M::a_entero(&mut self.s, t, r);
                t
            }
            None => {
                match self.fijo.get(x as usize) {
                    Some(&Some(v)) => M::pon(&mut self.s, t, v),
                    _ => {
                        let (b, i) = self.casa(x);
                        M::de_casa(&mut self.s, t, b, i)
                    }
                }
                t
            }
        }
    }
    fn e(&mut self, x: u16, t: R) -> R {
        self.ev(x as Valor, t)
    }
    /// Para mover, comparar, elegir o escribir: el cero puede tener su registro.
    fn e0(&mut self, x: u16, t: R) -> R {
        match M::CERO {
            Some(z) if self.fijo[x as usize] == Some(0) => z,
            _ => self.e(x, t),
        }
    }
    /// Un operando que puede ir dentro de la instrucción.
    fn o(&mut self, x: u16, t: R, cabe: impl Fn(u64) -> bool) -> O {
        match self.fijo[x as usize] {
            Some(v) if cabe(v) => O::I(v),
            _ => O::R(self.e(x, t)),
        }
    }
    fn x(&mut self, x: u16, t: R) -> R {
        match self.donde[x as usize] {
            Some((Clase::Flotante, r)) => r,
            Some((Clase::Entero, r)) => {
                M::a_flotante(&mut self.s, t, r);
                t
            }
            None => {
                M::fde_casa(&mut self.s, t, x as usize);
                t
            }
        }
    }
    /// Dónde calcular el entero `x`: en su registro o en `t`.
    fn dv(&self, x: Valor, t: R) -> R {
        match self.donde[x as usize] {
            Some((Clase::Entero, r)) => r,
            _ => t,
        }
    }
    fn d(&self, x: u16, t: R) -> R {
        self.dv(x as Valor, t)
    }
    fn fd(&self, x: u16, t: R) -> R {
        match self.donde[x as usize] {
            Some((Clase::Flotante, r)) => r,
            _ => t,
        }
    }
    /// `x` vale lo que hay en `r`, que es de donde dijo `d` u otro registro.
    fn queda(&mut self, x: u16, r: R) {
        match self.donde[x as usize] {
            Some((Clase::Entero, d)) => {
                if d != r {
                    M::mueve(&mut self.s, d, r)
                }
            }
            Some((Clase::Flotante, d)) => M::a_flotante(&mut self.s, d, r),
            None => M::a_casa(&mut self.s, r, Base::Regs, x as usize),
        }
    }
    fn fqueda(&mut self, x: u16, r: R) {
        match self.donde[x as usize] {
            Some((Clase::Flotante, d)) => {
                if d != r {
                    M::fmueve(&mut self.s, d, r)
                }
            }
            Some((Clase::Entero, d)) => M::a_entero(&mut self.s, d, r),
            None => M::fa_casa(&mut self.s, r, x as usize),
        }
    }
    fn flotante(&self, x: u16) -> bool {
        matches!(self.donde[x as usize], Some((Clase::Flotante, _)))
    }

    fn trampa(&mut self, t: Trampa) -> Marca {
        let k = codigo(t);
        *self.trampas[k].get_or_insert_with(|| self.s.marca())
    }

    // -----------------------------------------------------------------------
    // Instrucciones
    // -----------------------------------------------------------------------

    fn escribe(mut self) -> Option<Traducido> {
        let p = self.p;
        M::prologo(&mut self.s);
        let mut entradas = vec![];
        let mut sitios: Vec<usize> = p.cod.iter().filter(|i| i.cod == Cod::Tantea).map(|i| i.k as usize).collect();
        sitios.push(0);
        sitios.extend(self.bucle);
        sitios.sort_unstable();
        sitios.dedup();
        for en in sitios {
            entradas.push((en, self.s.b.len()));
            let t = 2 * en as u32;
            for x in 0..self.vidas.len() as Valor {
                let v = self.vidas[x as usize];
                if v.desde <= t && v.hasta >= t && (v.desde < t || t == 0) {
                    self.trae(x);
                }
            }
            M::ve(&mut self.s, self.pc[en]);
        }
        // Los valores con registro, por orden de llegada, y los que viven ahora.
        let mut llegan: Vec<Valor> = (0..self.vidas.len() as Valor).filter(|&x| self.donde[x as usize].is_some()).collect();
        llegan.sort_by_key(|&x| self.vidas[x as usize].desde);
        let mut llegan = llegan.into_iter().peekable();
        let mut vivos: Vec<Valor> = vec![];
        for j in 0..p.cod.len() {
            self.s.aqui(self.pc[j]);
            if self.sobra[j] {
                continue;
            }
            if aparte::<M>(p, &self.cod[j]) {
                let t = 2 * j as u32;
                while let Some(x) = llegan.next_if(|&x| self.vidas[x as usize].desde <= t + 1) {
                    vivos.push(x);
                }
                vivos.retain(|&x| self.vidas[x as usize].hasta >= t);
                self.fuera(j, &vivos);
            } else {
                self.una(j);
            }
        }
        self.s.aqui(self.pc[p.cod.len()]);
        for (k, m) in self.trampas.into_iter().enumerate() {
            if let Some(m) = m {
                self.s.aqui(m);
                M::pon(&mut self.s, M::T[0], k as u64 + 1);
                M::ve(&mut self.s, self.fin);
            }
        }
        self.s.aqui(self.fin);
        M::epilogo(&mut self.s);
        let Asm { mut b, marcas, parches } = self.s;
        for (en, m, clase) in parches {
            M::parchea(&mut b, en as usize, marcas[m as usize] as usize, clase)?;
        }
        Some((b, entradas, self.nombres))
    }

    /// Lee un valor de su casa, si tiene registro.
    fn trae(&mut self, x: Valor) {
        let (b, i) = self.casa(x);
        match self.donde[x as usize] {
            Some((Clase::Entero, r)) => M::de_casa(&mut self.s, r, b, i),
            // La dirección y la longitud de una vista son enteras.
            Some((Clase::Flotante, r)) => M::fde_casa(&mut self.s, r, i),
            None => {}
        }
    }

    /// Una instrucción que hace [`ayuda`]: antes se ponen al día las casas que hagan falta y después
    /// se vuelve a leer lo que la llamada puede haber pisado.
    fn fuera(&mut self, j: usize, vivos: &[Valor]) {
        let i = self.cod[j];
        let t = 2 * j as u32;
        let (mut lee, mut pone) = (vec![], vec![]);
        self.usos(j, |x, u| if u == LeeCasa { lee.push(x) } else { pone.push(x) });
        let todo = i.cod == Cod::Tantea;
        let pisa = |s: &Self, x: Valor| {
            let (clase, r) = s.donde[x as usize].unwrap();
            let [libres, _] = if clase == Clase::Entero { M::ENTEROS } else { M::FLOTANTES };
            libres.contains(&r)
        };
        for &x in vivos {
            let v = self.vidas[x as usize];
            let sigue = v.desde <= t && v.hasta > t;
            if (x as usize) < self.p.regs && v.sucio && (lee.contains(&x) || sigue && (todo || pisa(self, x))) {
                match self.donde[x as usize].unwrap() {
                    (Clase::Entero, r) => M::a_casa(&mut self.s, r, Base::Regs, x as usize),
                    (Clase::Flotante, r) => M::fa_casa(&mut self.s, r, x as usize),
                }
            }
        }
        M::llama(&mut self.s, j as u32);
        for &x in vivos {
            if self.vidas[x as usize].hasta > t && (pone.contains(&x) || pisa(self, x)) {
                self.trae(x);
            }
        }
        if let Cod::Tantea | Cod::Acaba = i.cod {
            M::cambia_para(&mut self.s);
        }
        let da = M::T[0];
        if i.cod == Cod::Tantea {
            let sigue = self.s.marca();
            M::salta_cero(&mut self.s, true, da, sigue);
            M::compara(&mut self.s, da, O::I(SALTA as u64));
            M::salta(&mut self.s, Cond::Igual, self.pc[i.k as usize]);
            M::ve(&mut self.s, self.fin);
            self.s.aqui(sigue);
        } else {
            M::salta_cero(&mut self.s, false, da, self.fin);
        }
    }

    /// Deja hecha una comparación de enteros. Devuelve la condición que hay que mirar.
    fn compara(&mut self, c: Cond, a: u16, b: u16) -> Cond {
        let [t0, t1, _] = M::T;
        let numero = |x: u16| self.fijo[x as usize].is_some_and(M::cabe_comparar);
        let (c, a, b) = if numero(a) && !numero(b) { (c.al_reves(), b, a) } else { (c, a, b) };
        // El registro del cero no se puede comparar con un número.
        let a = if self.fijo[b as usize].is_some_and(M::cabe_comparar) { self.e(a, t0) } else { self.e0(a, t0) };
        let b = self.o(b, t1, M::cabe_comparar);
        M::compara(&mut self.s, a, b);
        c
    }

    /// Salta a `m` si no se cumple.
    fn si_no(&mut self, c: Compara, m: Marca) {
        match c {
            Compara::Entera(c, a, b) => {
                let nulo = |s: &Self, x: u16| s.fijo[x as usize] == Some(0);
                if let (Cond::Igual | Cond::Distinto, true) = (c, nulo(self, b)) {
                    let a = self.e(a, M::T[0]);
                    return M::salta_cero(&mut self.s, c == Cond::Distinto, a, m);
                }
                // `0 < b` es `b != 0`.
                if let (Cond::MenorU, true) = (c, nulo(self, a)) {
                    let b = self.e(b, M::T[0]);
                    return M::salta_cero(&mut self.s, true, b, m);
                }
                let c = self.compara(c, a, b);
                M::salta(&mut self.s, c.no(), m);
            }
            Compara::Flotante(c, doble, a, b) => {
                let (a, b) = (self.x(a, M::F[0]), self.x(b, M::F[1]));
                M::fsalta(&mut self.s, c, false, doble, a, b, m);
            }
        }
    }

    /// La dirección de la vista y la posición, ya comprobada. Usa `T[0]` y `T[1]`.
    fn sitio(&mut self, i: &Ins, seguro: bool) -> (R, R) {
        let [t0, t1, _] = M::T;
        let en = |s: &Self, x: u16| s.fijo[x as usize];
        let j = match (en(self, i.a), en(self, i.c)) {
            (_, Some(0)) => self.e(i.a, t0),
            (Some(0), _) => self.e(i.c, t0),
            (Some(a), Some(c)) => {
                M::pon(&mut self.s, t0, a.wrapping_add(c));
                t0
            }
            (fijo, _) => {
                let (a, c) = if fijo.is_some() { (i.c, i.a) } else { (i.a, i.c) };
                let a = self.e(a, t0);
                let c = self.o(c, t1, |v| M::cabe(Alu::Suma, true, v));
                M::alu(&mut self.s, Alu::Suma, true, t0, a, c);
                t0
            }
        };
        if seguro {
            return (self.ev(self.vp(i.b), t1), j);
        }
        let n = self.ev(self.vn(i.b), t1);
        let mal = self.trampa(Trampa::Indice);
        if let Cod::LeePalabra | Cod::PonPalabra = i.cod {
            M::compara(&mut self.s, j, O::R(n));
            M::salta(&mut self.s, Cond::MayorU, mal);
            M::alu(&mut self.s, Alu::Resta, true, t1, n, O::R(j));
            M::compara(&mut self.s, t1, O::I(8));
            M::salta(&mut self.s, Cond::MenorU, mal);
        } else {
            M::compara(&mut self.s, j, O::R(n));
            M::salta(&mut self.s, Cond::MayorIgualU, mal);
        }
        (self.ev(self.vp(i.b), t1), j)
    }

    fn una(&mut self, j: usize) {
        use Cod::*;
        let i = self.cod[j];
        let [t0, t1, t2] = M::T;
        let [f0, f1, _] = M::F;
        match i.cod {
            Nada => {}
            Fin => {
                for &(r, _) in &self.p.retornos {
                    if self.vidas[r as usize].sucio && let Some((clase, m)) = self.donde[r as usize] {
                        match clase {
                            Clase::Entero => M::a_casa(&mut self.s, m, Base::Regs, r as usize),
                            Clase::Flotante => M::fa_casa(&mut self.s, m, r as usize),
                        }
                    }
                }
                M::pon(&mut self.s, t0, 0);
                M::ve(&mut self.s, self.fin);
            }
            Atrapa => {
                let m = self.trampa(Trampa::de(i.k));
                M::ve(&mut self.s, m);
            }
            Mueve => {
                if self.flotante(i.d) || self.flotante(i.a) {
                    let a = self.x(i.a, self.fd(i.d, f0));
                    self.fqueda(i.d, a);
                } else {
                    let a = self.e0(i.a, self.d(i.d, t0));
                    self.queda(i.d, a);
                }
            }
            Salta => M::ve(&mut self.s, self.pc[i.k as usize]),
            SiNo => {
                let m = self.pc[i.k as usize];
                match self.junta[j] {
                    Some(c) => self.si_no(c, m),
                    None => {
                        let a = self.e(i.a, t0);
                        M::salta_cero(&mut self.s, true, a, m);
                    }
                }
            }
            SiNoIgual | SiNoDistinto | SiNoMenorU | SiNoMenorIgualU | SiNoMenorS | SiNoMenorIgualS => {
                self.si_no(comparacion(self.p, &i).unwrap(), self.pc[i.k as usize]);
            }
            Repite => {
                let (a, d) = (self.e(i.d, t0), self.d(i.d, t0));
                M::alu(&mut self.s, Alu::Suma, true, d, a, O::I(1));
                self.queda(i.d, d);
                let para = self.trampa(Trampa::Detenida);
                M::mira_para(&mut self.s, para);
                let b = self.o(i.b, t1, M::cabe_comparar);
                M::compara(&mut self.s, d, b);
                M::salta(&mut self.s, Cond::Distinto, self.pc[i.k as usize]);
            }
            Llama => self.prim(&i, self.p.cuales[i.k as usize].unwrap()),
            Add64 | Add32 | AddS32 => self.dos(&i, Alu::Suma),
            Sub64 | Sub32 | SubS32 => self.dos(&i, Alu::Resta),
            And => self.dos(&i, Alu::Y),
            Or => self.dos(&i, Alu::O),
            Xor => self.dos(&i, Alu::X),
            Shl64 | Shl32 => self.dos(&i, Alu::Izq),
            Shr64 | Shr32 => self.dos(&i, Alu::Der),
            Mul64 | Mul32 | MulS32 => {
                let (a, b, d) = (self.e(i.a, t0), self.e(i.b, t1), self.d(i.d, t0));
                M::mul(&mut self.s, i.cod == Mul64, d, a, b);
                if i.cod == MulS32 {
                    M::normaliza(&mut self.s, K::I32, d, d);
                }
                self.queda(i.d, d);
            }
            MulAdd64 | MulAdd32 => {
                let (a, b, c, d) = (self.e(i.a, t0), self.e(i.b, t1), self.e(i.c, t2), self.d(i.d, t0));
                M::mul_suma(&mut self.s, i.cod == MulAdd64, d, a, b, c);
                self.queda(i.d, d);
            }
            DivU | RemU => {
                let resto = i.cod == RemU;
                if let Some(v) = self.fijo[i.b as usize].filter(|v| v.is_power_of_two()) {
                    let (a, d) = (self.e(i.a, t0), self.d(i.d, t0));
                    if resto {
                        let mut o = O::I(v - 1);
                        if !M::cabe(Alu::Y, true, v - 1) {
                            M::pon(&mut self.s, t1, v - 1);
                            o = O::R(t1);
                        }
                        M::alu(&mut self.s, Alu::Y, true, d, a, o);
                    } else {
                        M::alu(&mut self.s, Alu::Der, true, d, a, O::I(v.trailing_zeros() as u64));
                    }
                    return self.queda(i.d, d);
                }
                let b = self.e(i.b, t1);
                if self.fijo[i.b as usize].is_none_or(|v| v == 0) {
                    let mal = self.trampa(Trampa::Aritmetica);
                    M::salta_cero(&mut self.s, true, b, mal);
                }
                let (a, d) = (self.e(i.a, t0), self.d(i.d, t0));
                M::divide(&mut self.s, false, resto, d, a, b);
                self.queda(i.d, d);
            }
            Igual | Distinto | MenorU | MenorIgualU | MenorS | MenorIgualS => {
                let Some(Compara::Entera(c, ..)) = comparacion(self.p, &i) else { unreachable!() };
                let c = self.compara(c, i.a, i.b);
                let d = self.d(i.d, t0);
                M::si(&mut self.s, c, d);
                self.queda(i.d, d);
            }
            Elige => self.elige(j, &i),
            AddF32 | AddF64 => self.fdos(&i, Fdos::Suma, i.cod == AddF64),
            SubF32 | SubF64 => self.fdos(&i, Fdos::Resta, i.cod == SubF64),
            MulF32 | MulF64 => self.fdos(&i, Fdos::Por, i.cod == MulF64),
            MulAddF32 | MulAddF64 => {
                let doble = i.cod == MulAddF64;
                let (a, b) = (self.x(i.a, f0), self.x(i.b, f1));
                M::fdos(&mut self.s, Fdos::Por, doble, f0, a, b);
                let (c, d) = (self.x(i.c, f1), self.fd(i.d, f0));
                M::fdos(&mut self.s, Fdos::Suma, doble, d, c, f0);
                self.fqueda(i.d, d);
            }
            LeeU8 | LeeS8 | LeeU16 | LeeS16 | LeeU32 | LeeS32 | Lee64 | LeePalabra => {
                let (p, k) = self.sitio(&i, self.dentro[j]);
                if self.flotante(i.d) && matches!(i.cod, LeeU32 | Lee64) {
                    let d = self.fd(i.d, f0);
                    return M::flee(&mut self.s, i.cod == Lee64, d, p, k);
                }
                let d = self.d(i.d, t0);
                if i.cod == LeePalabra {
                    M::alu(&mut self.s, Alu::Suma, true, t0, p, O::R(k));
                    M::pon(&mut self.s, t1, 0);
                    M::lee(&mut self.s, Mem::M64, d, t0, t1);
                } else {
                    let m = match i.cod {
                        LeeU8 => Mem::U8,
                        LeeS8 => Mem::S8,
                        LeeU16 => Mem::U16,
                        LeeS16 => Mem::S16,
                        LeeU32 => Mem::U32,
                        LeeS32 => Mem::S32,
                        _ => Mem::M64,
                    };
                    M::lee(&mut self.s, m, d, p, k);
                }
                self.queda(i.d, d);
            }
            Pon8 | Pon16 | Pon32 | Pon64 | PonPalabra => {
                let (mut p, mut k) = self.sitio(&i, self.dentro[j]);
                if self.flotante(i.d) && matches!(i.cod, Pon32 | Pon64) {
                    let v = self.x(i.d, f0);
                    return M::fescribe(&mut self.s, i.cod == Pon64, v, p, k);
                }
                if i.cod == PonPalabra {
                    M::alu(&mut self.s, Alu::Suma, true, t0, p, O::R(k));
                    M::pon(&mut self.s, t1, 0);
                    (p, k) = (t0, t1);
                }
                let v = self.e0(i.d, t2);
                let m = match i.cod {
                    Pon8 => Mem::U8,
                    Pon16 => Mem::U16,
                    Pon32 => Mem::U32,
                    _ => Mem::M64,
                };
                M::escribe(&mut self.s, m, v, p, k);
            }
            Longitud => {
                let n = self.ev(self.vn(i.b), self.d(i.d, t0));
                self.queda(i.d, n);
            }
            Parte => {
                let mal = self.trampa(Trampa::Indice);
                let (a, n) = (self.e(i.a, t0), self.ev(self.vn(i.b), t1));
                M::compara(&mut self.s, a, O::R(n));
                M::salta(&mut self.s, Cond::MayorU, mal);
                M::alu(&mut self.s, Alu::Resta, true, t1, n, O::R(a));
                let c = self.e(i.c, t2);
                M::compara(&mut self.s, c, O::R(t1));
                M::salta(&mut self.s, Cond::MayorU, mal);
                if c != t2 {
                    M::mueve(&mut self.s, t2, c);
                }
                M::alu(&mut self.s, Alu::Izq, true, t0, a, O::I((i.k as u32).trailing_zeros() as u64));
                let p = self.ev(self.vp(i.b), t1);
                M::alu(&mut self.s, Alu::Suma, true, t0, p, O::R(t0));
                // La casa de una vista está siempre al día.
                for (x, r) in [(self.vp(i.d), t0), (self.vn(i.d), t2)] {
                    let (b, k) = self.casa(x);
                    M::a_casa(&mut self.s, r, b, k);
                    let d = self.dv(x, r);
                    if d != r {
                        M::mueve(&mut self.s, d, r);
                    }
                }
            }
            Reserva | Mira | Bloque | Es | Nativa | Tantea | Acaba => unreachable!("las hace `ayuda`"),
        }
    }

    fn dos(&mut self, i: &Ins, op: Alu) {
        use Cod::*;
        let [t0, t1, _] = M::T;
        let ancha = !matches!(i.cod, Add32 | Sub32 | AddS32 | SubS32 | Shl32 | Shr32);
        let cabe = |v| M::cabe(op, ancha, v);
        let cambia = matches!(op, Alu::Suma | Alu::Y | Alu::O | Alu::X) && self.fijo[i.a as usize].is_some();
        let (a, b) = if cambia { (i.b, i.a) } else { (i.a, i.b) };
        let a = self.e(a, t0);
        let b = self.o(b, t1, cabe);
        let d = self.d(i.d, t0);
        M::alu(&mut self.s, op, ancha, d, a, b);
        if let AddS32 | SubS32 = i.cod {
            M::normaliza(&mut self.s, K::I32, d, d);
        }
        self.queda(i.d, d);
    }

    fn fdos(&mut self, i: &Ins, op: Fdos, doble: bool) {
        let [f0, f1, _] = M::F;
        let (a, b, d) = (self.x(i.a, f0), self.x(i.b, f1), self.fd(i.d, f0));
        M::fdos(&mut self.s, op, doble, d, a, b);
        self.fqueda(i.d, d);
    }

    fn elige(&mut self, j: usize, i: &Ins) {
        let [t0, t1, _] = M::T;
        if self.junta[j].is_none() && !self.flotante(i.d) {
            match (self.fijo[i.b as usize], self.fijo[i.c as usize]) {
                // Un `bool` ya es un 1 o un 0.
                (Some(1), Some(0)) => {
                    let a = self.e(i.a, self.d(i.d, t0));
                    return self.queda(i.d, a);
                }
                (Some(0), Some(1)) => {
                    let (a, d) = (self.e(i.a, t0), self.d(i.d, t0));
                    M::alu(&mut self.s, Alu::X, true, d, a, O::I(1));
                    return self.queda(i.d, d);
                }
                _ => {}
            }
        }
        let c = match self.junta[j] {
            Some(Compara::Entera(c, a, b)) => self.compara(c, a, b),
            Some(_) => unreachable!("solo se juntan las de enteros"),
            None => {
                let a = self.e(i.a, t0);
                M::compara(&mut self.s, a, O::I(0));
                Cond::Distinto
            }
        };
        match (self.fijo[i.b as usize], self.fijo[i.c as usize]) {
            (Some(1), Some(0)) | (Some(0), Some(1)) if !self.flotante(i.d) => {
                let d = self.d(i.d, t0);
                M::si(&mut self.s, if self.fijo[i.b as usize] == Some(1) { c } else { c.no() }, d);
                return self.queda(i.d, d);
            }
            _ => {}
        }
        if self.flotante(i.d) {
            let [f0, f1, _] = M::F;
            let (a, b, d) = (self.x(i.b, f0), self.x(i.c, f1), self.fd(i.d, f0));
            M::felige(&mut self.s, c, d, a, b);
            self.fqueda(i.d, d);
        } else {
            let (a, b, d) = (self.e0(i.b, t0), self.e0(i.c, t1), self.d(i.d, t0));
            M::elige(&mut self.s, c, d, a, b);
            self.queda(i.d, d);
        }
    }

    /// Salta a `mal` si `t0`, de 64 bits, no es un valor de `k`; si lo es, lo deja en `d`.
    fn justo(&mut self, k: K, d: u16) {
        let [t0, t1, _] = M::T;
        let mal = self.trampa(Trampa::Aritmetica);
        M::normaliza(&mut self.s, k, t1, t0);
        M::compara(&mut self.s, t1, O::R(t0));
        M::salta(&mut self.s, Cond::Distinto, mal);
        self.queda(d, t1);
    }

    /// `t0` = lo más cercano a `t0` entre el mínimo y el máximo de `k`. Usa `t1`.
    fn acota(&mut self, signo: bool, min: Option<i64>, max: Option<u64>) {
        let [t0, t1, _] = M::T;
        for (v, c) in [
            (min.map(|x| x as u64), Cond::MayorIgualS),
            (max, if signo { Cond::MenorIgualS } else { Cond::MenorIgualU }),
        ] {
            if let Some(v) = v {
                M::pon(&mut self.s, t1, v);
                M::compara(&mut self.s, t0, O::R(t1));
                M::elige(&mut self.s, c, t0, t0, t1);
            }
        }
    }

    fn prim(&mut self, i: &Ins, c: Cual) {
        use IntSem::*;
        use Prim::*;
        let [t0, t1, t2] = M::T;
        let [f0, f1, _] = M::F;
        let (p, k, sem) = match c {
            Cual::Prim(p, k, sem) => (p, k, sem),
            Cual::Convierte(de, a, sem) => return self.convierte(i, de, a, sem),
        };
        let doble = k == K::F64;
        if k.float() {
            match p {
                Add => return self.fdos(i, Fdos::Suma, doble),
                Sub => return self.fdos(i, Fdos::Resta, doble),
                Mul => return self.fdos(i, Fdos::Por, doble),
                Div => return self.fdos(i, Fdos::Entre, doble),
                Min => return self.fdos(i, Fdos::Min, doble),
                Max => return self.fdos(i, Fdos::Max, doble),
                Fma => {
                    let (a, b, c, d) = (self.x(i.a, f0), self.x(i.b, f1), self.x(i.c, M::F[2]), self.fd(i.d, f0));
                    M::fma(&mut self.s, doble, d, a, b, c);
                    return self.fqueda(i.d, d);
                }
                IsNan => {
                    let (a, d) = (self.x(i.a, f0), self.d(i.d, t0));
                    M::fsi(&mut self.s, Cmp::Distinto, doble, d, a, a);
                    return self.queda(i.d, d);
                }
                Neg | Abs | Sqrt | Floor | Ceil => {
                    let op = match p {
                        Neg => Funo::Menos,
                        Abs => Funo::Abs,
                        Sqrt => Funo::Raiz,
                        Floor => Funo::Abajo,
                        _ => Funo::Arriba,
                    };
                    let (a, d) = (self.x(i.a, f0), self.fd(i.d, f0));
                    M::funo(&mut self.s, op, doble, d, a);
                    return self.fqueda(i.d, d);
                }
                _ => {
                    let Some(Compara::Flotante(c, ..)) = comparacion(self.p, i) else { unreachable!() };
                    let (a, b, d) = (self.x(i.a, f0), self.x(i.b, f1), self.d(i.d, t0));
                    M::fsi(&mut self.s, c, doble, d, a, b);
                    return self.queda(i.d, d);
                }
            }
        }
        let (ancho, signo, bits) = (k.bytes() == 8, k.signed(), 8 * k.bytes() as u64);
        let (min, max) = if signo { (Some(i64::MIN >> (64 - bits)), i64::MAX as u64 >> (64 - bits)) } else { (None, u64::MAX >> (64 - bits)) };
        let mal = self.trampa(Trampa::Aritmetica);
        match (p, sem) {
            // Sin signo, una resta que satura es `a < b ? 0 : a - b`.
            (Sub, Sat) if !signo => {
                let (a, b) = (self.e(i.a, t0), self.e(i.b, t1));
                M::alu(&mut self.s, Alu::Resta, true, t2, a, O::R(b));
                M::compara(&mut self.s, a, O::R(b));
                M::pon(&mut self.s, t0, 0);
                let d = self.d(i.d, t0);
                M::elige(&mut self.s, Cond::MayorIgualU, d, t2, t0);
                self.queda(i.d, d);
            }
            (Add, Sat) if ancho => {
                let (a, b) = (self.e(i.a, t0), self.e(i.b, t1));
                M::alu(&mut self.s, Alu::Suma, true, t2, a, O::R(b));
                M::compara(&mut self.s, t2, O::R(a));
                M::pon(&mut self.s, t0, u64::MAX);
                let d = self.d(i.d, t0);
                M::elige(&mut self.s, Cond::MayorIgualU, d, t2, t0);
                self.queda(i.d, d);
            }
            (Add | Sub, Trap) if ancho => {
                let (a, b, d) = (self.e(i.a, t0), self.e(i.b, t1), self.d(i.d, t0));
                M::suma_justa(&mut self.s, signo, p == Sub, d, a, b, mal);
                self.queda(i.d, d);
            }
            (Mul, Trap) if ancho => {
                let (a, b, d) = (self.e(i.a, t0), self.e(i.b, t1), self.d(i.d, t0));
                M::mul_justa(&mut self.s, signo, d, a, b, mal);
                self.queda(i.d, d);
            }
            (Add | Sub | Mul, _) => {
                // En 64 bits cabe el resultado exacto de los tipos más estrechos.
                if p == Mul {
                    let (a, b) = (self.e(i.a, t0), self.e(i.b, t1));
                    M::mul(&mut self.s, true, t0, a, b);
                } else {
                    let op = if p == Add { Alu::Suma } else { Alu::Resta };
                    let a = self.e(i.a, t0);
                    let b = self.o(i.b, t1, |v| M::cabe(op, true, v));
                    M::alu(&mut self.s, op, true, t0, a, b);
                }
                match sem {
                    Wrap => self.normal(k, i.d),
                    Trap => self.justo(k, i.d),
                    Sat => {
                        self.acota(signo, min, Some(max));
                        self.queda(i.d, t0);
                    }
                }
            }
            (Div | Rem, _) => {
                let b = self.e(i.b, t1);
                let fijo = self.fijo[i.b as usize].filter(|v| *v != 0);
                if fijo.is_none() {
                    M::salta_cero(&mut self.s, true, b, mal);
                }
                let (a, resto) = (self.e(i.a, t0), p == Rem);
                let menos_uno = signo && ancho && fijo.is_none_or(|v| v == u64::MAX);
                if menos_uno && (!resto || !M::DIVIDE_MIN) {
                    let (otro, fin) = (self.s.marca(), self.s.marca());
                    M::compara(&mut self.s, b, O::I(u64::MAX));
                    M::salta(&mut self.s, Cond::Distinto, otro);
                    if resto {
                        M::pon(&mut self.s, t0, 0);
                    } else {
                        M::pon(&mut self.s, t2, 0);
                        M::suma_justa(&mut self.s, true, true, t0, t2, a, mal);
                    }
                    M::ve(&mut self.s, fin);
                    self.s.aqui(otro);
                    M::divide(&mut self.s, true, resto, t0, a, b);
                    self.s.aqui(fin);
                    return self.queda(i.d, t0);
                }
                M::divide(&mut self.s, signo, resto, t0, a, b);
                // El único que no cabe es `MIN / -1`.
                match sem {
                    _ if resto || !signo || ancho => self.queda(i.d, t0),
                    Sat => {
                        self.acota(true, None, Some(max));
                        self.queda(i.d, t0);
                    }
                    _ => self.justo(k, i.d),
                }
            }
            (Min | Max, _) => {
                let (a, b, d) = (self.e(i.a, t0), self.e(i.b, t1), self.d(i.d, t0));
                M::compara(&mut self.s, a, O::R(b));
                let c = match (p == Min, signo) {
                    (true, true) => Cond::MenorIgualS,
                    (true, false) => Cond::MenorIgualU,
                    (false, true) => Cond::MayorS,
                    (false, false) => Cond::MayorU,
                };
                M::elige(&mut self.s, c, d, a, b);
                self.queda(i.d, d);
            }
            (Shl | Shr, _) => {
                let op = match p {
                    Shl => Alu::Izq,
                    _ if signo => Alu::DerS,
                    _ => Alu::Der,
                };
                let b = match self.fijo[i.b as usize].filter(|v| *v < bits) {
                    Some(v) => O::I(v),
                    None => {
                        let b = self.e(i.b, t1);
                        if sem == Trap {
                            M::compara(&mut self.s, b, O::I(bits));
                            M::salta(&mut self.s, Cond::MayorIgualU, mal);
                        }
                        // La CPU ya toma la cantidad módulo 32 o 64.
                        if bits < 32 {
                            M::alu(&mut self.s, Alu::Y, true, t1, b, O::I(bits - 1));
                            O::R(t1)
                        } else {
                            O::R(b)
                        }
                    }
                };
                let a = self.e(i.a, t0);
                M::alu(&mut self.s, op, ancho, t0, a, b);
                self.normal(k, i.d);
            }
            (Neg, Trap) if !signo => {
                let a = self.e(i.a, t0);
                M::salta_cero(&mut self.s, false, a, mal);
                M::pon(&mut self.s, t0, 0);
                self.queda(i.d, t0);
            }
            (Neg, _) => {
                let a = self.e(i.a, t0);
                M::niega(&mut self.s, t0, a);
                if sem == Trap { self.justo(k, i.d) } else { self.normal(k, i.d) }
            }
            (Abs, _) => {
                let a = self.e(i.a, t0);
                if !signo {
                    return self.queda(i.d, a);
                }
                M::niega(&mut self.s, t1, a);
                M::compara(&mut self.s, a, O::I(0));
                M::elige(&mut self.s, Cond::MayorIgualS, t0, a, t1);
                self.normal(k, i.d);
            }
            (Clz | Ctz | Popcount, _) => {
                let a = self.e(i.a, t0);
                let sin_signo = [K::U8, K::U16, K::U32, K::U64][k.bytes().trailing_zeros() as usize];
                M::normaliza(&mut self.s, sin_signo, t0, a);
                match p {
                    Clz => {
                        M::cuenta(&mut self.s, Cuenta::CerosDelante, t0, t0);
                        M::alu(&mut self.s, Alu::Resta, true, t0, t0, O::I(64 - bits));
                    }
                    Ctz => {
                        if !ancho {
                            M::pon(&mut self.s, t1, 1 << bits);
                            M::alu(&mut self.s, Alu::O, true, t0, t0, O::R(t1));
                        }
                        M::cuenta(&mut self.s, Cuenta::CerosDetras, t0, t0);
                    }
                    _ => M::cuenta(&mut self.s, Cuenta::Unos, t0, t0),
                }
                self.queda(i.d, t0);
            }
            (Eq | Ne | Lt | Le | Gt | Ge, _) => {
                let c = match (p, signo) {
                    (Eq, _) => Cond::Igual,
                    (Ne, _) => Cond::Distinto,
                    (Lt, true) => Cond::MenorS,
                    (Lt, false) => Cond::MenorU,
                    (Le, true) => Cond::MenorIgualS,
                    (Le, false) => Cond::MenorIgualU,
                    (Gt, true) => Cond::MayorS,
                    (Gt, false) => Cond::MayorU,
                    (_, true) => Cond::MayorIgualS,
                    (_, false) => Cond::MayorIgualU,
                };
                let c = self.compara(c, i.a, i.b);
                let d = self.d(i.d, t0);
                M::si(&mut self.s, c, d);
                self.queda(i.d, d);
            }
            _ => unreachable!("`sabe` no la admite"),
        }
    }

    /// `d` = `t0` como lo guarda un registro de tipo `k`.
    fn normal(&mut self, k: K, x: u16) {
        let d = self.d(x, M::T[0]);
        M::normaliza(&mut self.s, k, d, M::T[0]);
        self.queda(x, d);
    }

    fn convierte(&mut self, i: &Ins, de: K, a: K, sem: IntSem) {
        use IntSem::*;
        let [t0, t1, _] = M::T;
        let [f0, ..] = M::F;
        let doble = de == K::F64;
        match (de.float(), a.float()) {
            (true, true) => {
                let (x, d) = (self.x(i.a, f0), self.fd(i.d, f0));
                if de == a {
                    return self.fqueda(i.d, x);
                }
                M::convierte_flotante(&mut self.s, a == K::F64, d, x);
                self.fqueda(i.d, d);
            }
            (false, true) => {
                let (x, d) = (self.e(i.a, t0), self.fd(i.d, f0));
                M::convierte_entero(&mut self.s, de != K::U64, a == K::F64, d, x);
                self.fqueda(i.d, d);
            }
            (true, false) if sem == Sat => {
                let x = self.x(i.a, f0);
                M::trunca_sat(&mut self.s, a.signed(), doble, t0, x);
                let bits = 8 * a.bytes() as u32;
                if bits < 64 {
                    match a.signed() {
                        true => self.acota(true, Some(i64::MIN >> (64 - bits)), Some(i64::MAX as u64 >> (64 - bits))),
                        false => self.acota(false, None, Some(u64::MAX >> (64 - bits))),
                    }
                }
                self.queda(i.d, t0);
            }
            (true, false) => {
                let (x, mal) = (self.x(i.a, f0), self.trampa(Trampa::Aritmetica));
                M::trunca(&mut self.s, doble, t0, x, mal);
                self.justo(a, i.d);
            }
            (false, false) => {
                let x = self.e(i.a, t0);
                match sem {
                    Wrap => {
                        let d = self.d(i.d, t0);
                        M::normaliza(&mut self.s, a, d, x);
                        self.queda(i.d, d);
                    }
                    Trap => {
                        let mal = self.trampa(Trampa::Aritmetica);
                        // Un `u64` enorme tiene los mismos bits que un negativo.
                        if a.bytes() == 8 && de.signed() != a.signed() || de == K::U64 && a.signed() {
                            M::compara(&mut self.s, x, O::I(0));
                            M::salta(&mut self.s, Cond::MenorS, mal);
                        }
                        if a.bytes() == 8 {
                            return self.queda(i.d, x);
                        }
                        if x != t0 {
                            M::mueve(&mut self.s, t0, x);
                        }
                        self.justo(a, i.d);
                    }
                    Sat => {
                        let bits = 8 * a.bytes() as u32;
                        let (min, max) = if a.signed() { (i64::MIN >> (64 - bits), i64::MAX as u64 >> (64 - bits)) } else { (0, u64::MAX >> (64 - bits)) };
                        if x != t0 {
                            M::mueve(&mut self.s, t0, x);
                        }
                        // Comparando con signo, el máximo de `u64` no limita nada.
                        let max = Some(max).filter(|m| !(de.signed() && *m == u64::MAX));
                        self.acota(de.signed(), de.signed().then_some(min), max);
                        M::normaliza(&mut self.s, a, t1, t0);
                        self.queda(i.d, t1);
                    }
                }
            }
        }
    }
}

/// El bucle más interior de cada instrucción y, de cada bucle, el que lo contiene. `bucles`: su
/// principio y su final, por orden de final. `None` si alguno se cruza con otro.
#[allow(clippy::type_complexity)]
fn anida(bucles: &[(u32, u32)], n: usize) -> Option<(Vec<Option<usize>>, Vec<Option<usize>>)> {
    let mut dentro = vec![None; n];
    let mut fuera = vec![None; bucles.len()];
    let mut orden: Vec<usize> = (0..bucles.len()).collect();
    orden.sort_by_key(|&k| (bucles[k].0, u32::MAX - bucles[k].1));
    let mut abiertos: Vec<usize> = vec![];
    let mut sig = orden.into_iter().peekable();
    for (j, d) in dentro.iter_mut().enumerate() {
        let t = 2 * j as u32;
        while abiertos.last().is_some_and(|&k| bucles[k].1 < t) {
            abiertos.pop();
        }
        while let Some(k) = sig.next_if(|&k| bucles[k].0 == t) {
            if abiertos.last().is_some_and(|&a| bucles[a].1 < bucles[k].1) {
                return None;
            }
            fuera[k] = abiertos.last().copied();
            abiertos.push(k);
        }
        *d = abiertos.last().copied();
    }
    Some((dentro, fuera))
}

/// Las que solo tienen un operando.
fn uno(p: Prim) -> bool {
    use Prim::*;
    matches!(p, Neg | Abs | Clz | Ctz | Popcount | Not | Sqrt | Floor | Ceil | IsNan)
}
