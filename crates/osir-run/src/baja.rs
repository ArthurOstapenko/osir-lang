//! Traduce una función verificada a bytecode. Las reglas de tipos de los literales y de
//! los operandos son las de `osir-eval`: se escriben una vez, sobre [`Motor`], y sirven
//! para el código vuelta a vuelta y para los bloques.
use crate::bloques::{self, Bloque, Entrada, Hueco, Paso, Que, Salida};
use crate::jit::{self, Cual, Prim};
use crate::maquina::{Cod, Ins, escritura, lectura};
use crate::ops::{self, K, Nucleo, Uno};
use crate::programa::{De, Es, Nativa, Partes};
use crate::recorta::{Uso, recorta};
use crate::{Datos, Direccion, Firma, Param, Programa, Trampa, Zona, abi};
use osir_core::facts::{child_regions, terminator_exprs};
use osir_core::*;
use std::collections::{HashMap, HashSet};

type R<T> = Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Ty {
    k: K,
    sem: IntSem,
}

const U64: Ty = Ty { k: K::U64, sem: IntSem::Wrap };
const BOOL: Ty = Ty { k: K::Bool, sem: IntSem::Wrap };

fn entero(signed: bool, width: IntWidth) -> R<K> {
    Ok(match (signed, width) {
        (true, IntWidth::W8) => K::I8,
        (true, IntWidth::W16) => K::I16,
        (true, IntWidth::W32) => K::I32,
        (true, IntWidth::W64) => K::I64,
        (false, IntWidth::W8) => K::U8,
        (false, IntWidth::W16) => K::U16,
        (false, IntWidth::W32) => K::U32,
        (false, IntWidth::W64) => K::U64,
        _ => return Err("los enteros de 128 bits".into()),
    })
}

fn tipo(t: &TypeExpr) -> R<Ty> {
    let k = match t {
        TypeExpr::Bool => K::Bool,
        TypeExpr::Int { signed, width, sem } => return Ok(Ty { k: entero(*signed, *width)?, sem: *sem }),
        TypeExpr::Float { width: FloatWidth::F32, .. } => K::F32,
        TypeExpr::Float { width: FloatWidth::F64, .. } => K::F64,
        TypeExpr::Float { width: FloatWidth::F16, .. } => return Err("`f16`".into()),
        TypeExpr::Named(n) => return Err(format!("los registros (`{n}`)")),
        t => return Err(format!("un valor de tipo {}", osir_core::printer::fmt_type(t))),
    };
    Ok(Ty { k, sem: IntSem::Wrap })
}

fn prefijo(p: &str) -> R<K> {
    Ok(match p {
        "bool" => K::Bool,
        "i8" => K::I8,
        "i16" => K::I16,
        "i32" => K::I32,
        "i64" => K::I64,
        "u8" => K::U8,
        "u16" => K::U16,
        "u32" => K::U32,
        "u64" => K::U64,
        "f32" => K::F32,
        "f64" => K::F64,
        "f16" => return Err("`f16`".into()),
        "i128" | "u128" => return Err("los enteros de 128 bits".into()),
        _ => return Err(format!("la primitiva de prefijo `{p}`")),
    })
}

/// Permite sumar en otro orden y con FMA.
fn libre(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. })
}

/// Valor durante la traducción. `X`: cómo guarda un escalar cada motor.
#[derive(Debug, Clone, Copy, PartialEq)]
enum V<X> {
    R(X, Ty),
    S(u16, Ty),
    /// Un token o `unit`: no ocupa nada.
    T,
}
type Env<X> = HashMap<String, V<X>>;

trait Motor: Sized {
    type X: Copy;
    fn constante(&mut self, bits: u64) -> R<Self::X>;
    /// `op` da un valor de tipo `r` a partir de `args`.
    fn opera(&mut self, op: Opera, args: &[(Self::X, K)], r: K) -> R<Self::X>;
    fn elemento(&mut self, vista: u16, k: K, i: Self::X, ki: K) -> R<Self::X>;
    fn longitud(&mut self, vista: u16) -> R<Self::X>;

    fn literal(&mut self, l: &Literal, ann: Option<&TypeExpr>, pista: Option<Ty>) -> R<(Self::X, Ty)> {
        let t = match (ann, pista, l) {
            (Some(t), _, _) => tipo(t)?,
            (None, Some(h), Literal::Float(_)) if h.k.float() => h,
            (None, Some(h), Literal::UInt(_)) if h.k != K::Bool => h,
            (None, _, Literal::Bool(_)) => BOOL,
            (None, _, Literal::UInt(_)) => U64,
            (None, _, Literal::Float(_)) => Ty { k: K::F64, sem: IntSem::Wrap },
        };
        let bits = match (l, t.k) {
            (Literal::Bool(b), K::Bool) => *b as u64,
            (Literal::UInt(u), K::F32) => (*u as f32).to_bits() as u64,
            (Literal::UInt(u), K::F64) => (*u as f64).to_bits(),
            (Literal::Float(x), K::F32) => (*x as f32).to_bits() as u64,
            (Literal::Float(x), K::F64) => x.to_bits(),
            (Literal::UInt(u), k) if k.int() => ops::normaliza(*u, k),
            _ => return Err(format!("un literal {l:?} de tipo {:?}", t.k)),
        };
        Ok((self.constante(bits)?, t))
    }

    fn expr(&mut self, e: &Expr, env: &Env<Self::X>, pista: Option<Ty>) -> R<V<Self::X>> {
        match e {
            Expr::Var(n) => env.get(n).copied().ok_or_else(|| format!("el nombre `{n}` aquí")),
            Expr::Lit(l, ann) => self.literal(l, ann.as_ref(), pista).map(|(x, t)| V::R(x, t)),
            Expr::Index(base, i) => {
                let (v, t) = self.slice(base, env)?;
                let (i, ti) = self.escalar(i, env, Some(U64))?;
                if !ti.k.int() {
                    return Err("un índice que no es entero".into());
                }
                Ok(V::R(self.elemento(v, t.k, i, ti.k)?, t))
            }
            Expr::Field(..) if osir_core::env_query(e).is_some() => Err("las consultas `env.*`".into()),
            Expr::Field(..) => Err("los registros".into()),
        }
    }

    fn escalar(&mut self, e: &Expr, env: &Env<Self::X>, pista: Option<Ty>) -> R<(Self::X, Ty)> {
        match self.expr(e, env, pista)? {
            V::R(x, t) => Ok((x, t)),
            _ => Err("un slice o un token donde hace falta un número".into()),
        }
    }

    fn slice(&mut self, e: &Expr, env: &Env<Self::X>) -> R<(u16, Ty)> {
        match self.expr(e, env, None)? {
            V::S(v, t) => Ok((v, t)),
            _ => Err("un número donde hace falta un slice".into()),
        }
    }

    /// Dos operandos: un literal sin tipo toma el del otro.
    #[allow(clippy::type_complexity)]
    fn pareja(&mut self, l: &Expr, r: &Expr, env: &Env<Self::X>, pista: Option<Ty>) -> R<((Self::X, Ty), (Self::X, Ty))> {
        let suelto = |e: &Expr| matches!(e, Expr::Lit(_, None));
        if suelto(l) && !suelto(r) {
            let b = self.escalar(r, env, pista)?;
            Ok((self.escalar(l, env, Some(b.1))?, b))
        } else {
            let a = self.escalar(l, env, pista)?;
            Ok((a, self.escalar(r, env, Some(a.1))?))
        }
    }

    fn convierte(&mut self, (x, de): (Self::X, Ty), a: Ty) -> R<(Self::X, Ty)> {
        Ok((self.opera(Opera::Convierte(a.sem), &[(x, de.k)], a.k)?, a))
    }

    fn primitiva(&mut self, nombre: &str, sem: Option<&OpSem>, args: &[Expr], env: &Env<Self::X>) -> R<(Self::X, Ty)> {
        if nombre == "select" {
            let [c, a, b] = args else { return Err("un `select` sin tres operandos".into()) };
            let c = self.escalar(c, env, Some(BOOL))?;
            let (a, b) = self.pareja(a, b, env, None)?;
            if a.1.k != b.1.k || c.1.k != K::Bool {
                return Err("un `select` de tipos distintos".into());
            }
            return Ok((self.opera(Opera::Select, &[(c.0, K::Bool), (a.0, a.1.k), (b.0, b.1.k)], a.1.k)?, a.1));
        }
        let (pre, op) = nombre.split_once('.').ok_or_else(|| format!("la primitiva `{nombre}`"))?;
        let k = prefijo(pre)?;
        let isem = match sem {
            Some(OpSem::Int(s)) => Some(*s),
            _ => None,
        };
        if k.float() && matches!(op, "from_bits" | "to_bits") {
            let [a] = args else { return Err(format!("`{nombre}` sin un operando")) };
            let u = Ty { k: if k == K::F32 { K::U32 } else { K::U64 }, sem: isem.unwrap_or(IntSem::Wrap) };
            let f = Ty { k, sem: IntSem::Wrap };
            let (de, a_, o) = if op == "to_bits" { (f, u, Opera::ABits) } else { (u, f, Opera::DeBits) };
            let (x, t) = self.escalar(a, env, Some(de))?;
            if t.k != de.k {
                return Err(format!("`{nombre}` de otro tipo"));
            }
            return Ok((self.opera(o, &[(x, t.k)], a_.k)?, a_));
        }
        let pista = Some(Ty { k, sem: IntSem::Wrap });
        let vs = if let [a, b] = args {
            let (a, b) = self.pareja(a, b, env, pista)?;
            vec![a, b]
        } else {
            args.iter().map(|a| self.escalar(a, env, pista)).collect::<R<Vec<_>>>()?
        };
        if vs.is_empty() || vs.len() > 3 || vs.iter().any(|v| v.1.k != k) {
            return Err(format!("los operandos de `{nombre}`"));
        }
        let suelta = matches!(sem, Some(OpSem::Float(FloatSem::Reassoc { .. } | FloatSem::Approx { .. })));
        self.basica(op, k, isem.unwrap_or(vs[0].1.sem), suelta, &vs)
    }

    fn basica(&mut self, op: &str, k: K, sem: IntSem, suelta: bool, vs: &[(Self::X, Ty)]) -> R<(Self::X, Ty)> {
        let (_, r) = ops::primitiva(op, k, sem).ok_or_else(|| format!("la primitiva `{op}` de {k:?}"))?;
        let args: Vec<_> = vs.iter().map(|v| (v.0, v.1.k)).collect();
        let x = self.opera(Opera::Prim { op, k, sem, suelta }, &args, r)?;
        Ok((x, if r == k { Ty { k, sem } } else { BOOL }))
    }

    /// Los nodos sin efectos ni regiones, o `None` si el nodo es de otra clase.
    fn nodo_simple(&mut self, n: &NodeKind, env: &Env<Self::X>) -> R<Option<V<Self::X>>> {
        Ok(Some(match n {
            NodeKind::Const { lit, ty } => self.literal(lit, Some(ty), None).map(|(x, t)| V::R(x, t))?,
            NodeKind::SliceLen { slice } => {
                let (v, _) = self.slice(slice, env)?;
                V::R(self.longitud(v)?, U64)
            }
            NodeKind::PrimOp { name, sem, args } => {
                let (x, t) = self.primitiva(name, sem.as_ref(), args, env)?;
                V::R(x, t)
            }
            NodeKind::Cast { target_ty, value } => {
                let a = tipo(target_ty)?;
                let v = self.escalar(value, env, Some(a))?;
                let (x, t) = self.convierte(v, a)?;
                V::R(x, t)
            }
            NodeKind::FieldGet { base, field } => {
                self.expr(&Expr::Field(Box::new(base.clone()), field.clone()), env, None)?
            }
            _ => return Ok(None),
        }))
    }
}

#[derive(Clone, Copy)]
enum Opera<'a> {
    /// `suelta`: coma flotante con licencia para contraer a FMA.
    Prim { op: &'a str, k: K, sem: IntSem, suelta: bool },
    Select,
    Convierte(IntSem),
    ABits,
    DeBits,
}

fn nucleo(op: Opera, args: &[K], r: K) -> R<Nucleo> {
    match op {
        Opera::Prim { op, k, sem, .. } => ops::primitiva(op, k, sem).map(|x| x.0),
        Opera::Select => ops::select(r),
        Opera::Convierte(sem) => ops::conversion(args[0], r, sem),
        Opera::ABits => ops::a_bits(args[0]).map(|x| x.0),
        Opera::DeBits => ops::de_bits(r),
    }
    .ok_or_else(|| "esta operación con estos tipos".to_string())
}

type Marca = i32;

struct Baja<'m> {
    m: &'m Module,
    cod: Vec<Ins>,
    marcas: Vec<usize>,
    regs: u32,
    constantes: HashMap<u64, u16>,
    llamadas: Vec<Uno>,
    puras: Vec<bool>,
    /// Qué hace cada llamada, si se le puede dar nombre.
    cuales: Vec<Option<Cual>>,
    conocidas: HashMap<(usize, bool, Option<Cual>), i32>,
    bloques: Vec<Bloque>,
    vistas: u16,
    zonas: Vec<Zona>,
    /// Destinos de las trampas: índice, aritmética y precondición.
    trampas: [Option<Marca>; 3],
    /// En el cuerpo de un `theta_seq`: su salida y los registros con el principio del
    /// segmento y la vuelta. El cuerpo solo puede leer lo que hay entre los dos.
    ventana: Option<(u16, u16, u16)>,
    /// Funciones que se están traduciendo, para no expandir una recursión sin fin.
    pila: Vec<String>,
    /// Longitud de una vista que siempre es la misma: el registro con la constante.
    largos: HashMap<u16, u16>,
    textos: Vec<(u16, Datos)>,
    prog: Option<Prog<'m>>,
}

type Lista<'m> = &'m dyn Fn(&str, &Firma) -> Option<Direccion>;

/// Lo que se añade al traducir un programa con `main`.
struct Prog<'m> {
    lista: Lista<'m>,
    sin_cuerpo: &'m HashSet<String>,
    partes: Partes,
    /// Lo que dice [`usa_io`] de cada función, para «puede» y para «siempre».
    con_io: [HashMap<String, bool>; 2],
    /// Dentro de una función que se podrá cambiar por la compilada.
    tanteando: bool,
}

/// Vueltas fijas que se pueden interpretar sin que se note.
const POCAS: u64 = 4096;

/// Con menos vueltas que estas, un cuerpo con ramas va antes de una en una: entrar en el bloque
/// cuesta unos 70 ns en el M4 (`benchmarks/run/ramas.py`, filas de 1 a 16).
const CORTO: u64 = 10;

/// Aunque una vuelta suelta no cueste más que en un bloque, con estas va por bloques: no compensa
/// apurar tanto la cuenta.
const LARGO: f32 = 4096.0;

/// Lo que cuesta un bucle, en ns del M4: entrar en el bloque y, por vuelta, dentro de él y suelta,
/// traducida a código de la CPU ([`crate::jit`]). Medido con `benchmarks/run/bucles.py`.
#[derive(Debug, Clone, Copy, Default)]
struct Precio {
    entra: f32,
    bloque: f32,
    suelta: f32,
}

impl Precio {
    /// Con menos vueltas que estas va antes de una en una.
    fn corto(self) -> u64 {
        let suelta = self.suelta.max(EN_ORDEN);
        if suelta <= self.bloque { LARGO as u64 } else { (self.entra / (suelta - self.bloque)).min(LARGO) as u64 }
    }
}

/// Una vuelta del bucle y nada más.
const VUELTA: f32 = 0.1;
/// Una suma en coma flotante espera a la anterior.
const EN_ORDEN: f32 = 0.65;
/// Leer un elemento comprobando la posición.
const LEER: f32 = 0.15;
/// Una operación cualquiera, suelta.
const OPERAR: f32 = 0.1;
/// Llamar a una función como `exp` para un solo elemento, además de lo que tarda por elemento en un
/// bloque.
const LLAMAR: f32 = if cfg!(target_arch = "x86_64") { 8.0 } else { 3.4 };
/// Un byte de una operación, en un bloque.
const BYTE: f32 = 0.02;
/// Una rama que la CPU no adivina.
const SALTAR: f32 = 1.0;

/// Con más instrucciones que estas entre las dos ramas, se salta.
const SIN_SALTO: usize = 4;

/// Si las dos ramas son tan cortas y simples que puede compensar hacer las dos.
fn cortas(m: &Module, ramas: [RegionId; 2]) -> bool {
    let lee = |e: &Expr| !matches!(e, Expr::Var(_) | Expr::Lit(..));
    let mut n = 0;
    ramas.iter().all(|&r| {
        n += m.region(r).nodes.len();
        n <= SIN_SALTO
            && !terminator_exprs(&m.region(r).term).into_iter().any(lee)
            && m.region(r).nodes.iter().all(|&n| match &m.node(n).kind {
                NodeKind::PrimOp { args, .. } => !args.iter().any(lee),
                NodeKind::Cast { value, .. } => !lee(value),
                _ => false,
            })
    })
}

/// Lo que cuesta una operación en un bloque y suelta. `w`: los bytes de su tipo más ancho.
fn precio(op: Opera, w: usize, atrapa: bool) -> (f32, f32) {
    let w = w as f32;
    match op {
        Opera::Prim { op: "exp" | "log", k, .. } if k.float() => (0.4 * w, 0.4 * w + LLAMAR),
        Opera::Prim { op: "pow" | "rem", k, .. } if k.float() => (1.5 * w, 1.5 * w + LLAMAR),
        Opera::Prim { op: "div" | "rem", k, .. } if k.int() => (0.5, 0.5),
        Opera::Prim { op: "div" | "sqrt", .. } => (2.0 * BYTE * w, 2.0 * OPERAR),
        _ if atrapa => (2.0 * BYTE * w, 2.0 * OPERAR),
        _ => (BYTE * w, OPERAR),
    }
}

pub fn funcion(m: &Module, nombre: &str) -> R<Programa> {
    let f = m.find_function(nombre).ok_or_else(|| format!("no hay ninguna función `{nombre}`"))?;
    falta(nombre, traduce(m, f, None))
}

pub fn programa(m: &Module, nombre: &str, lista: Lista, sin_cuerpo: &HashSet<String>) -> R<Programa> {
    let f = m.find_function(nombre).ok_or_else(|| format!("no hay ninguna función `{nombre}`"))?;
    if !cfg!(con_es) {
        return falta(nombre, Err(SIN_ES.into()));
    }
    let partes = Partes { es: vec![], nativas: vec![], pendientes: vec![], dura: None };
    falta(nombre, traduce(m, f, Some(Prog { lista, sin_cuerpo, partes, con_io: Default::default(), tanteando: false })))
}

const SIN_ES: &str = "la entrada y salida (`io.*`)";

/// Si en `r` hay `io.*`, también a través de una llamada. Con `siempre`, no cuenta lo que solo se
/// hace en alguna rama.
fn usa_io(m: &Module, r: RegionId, siempre: bool, con_io: &mut [HashMap<String, bool>; 2]) -> bool {
    m.region(r).nodes.iter().any(|&n| match &m.node(n).kind {
        NodeKind::Io { .. } => true,
        k @ NodeKind::Gamma { .. } if siempre => child_regions(k).into_iter().all(|r| usa_io(m, r, true, con_io)),
        NodeKind::Call { callee, .. } => {
            if let Some(&x) = con_io[siempre as usize].get(callee) {
                return x;
            }
            // Mientras se mira, una recursión no añade nada.
            con_io[siempre as usize].insert(callee.clone(), false);
            let x = m.find_function(callee).is_some_and(|f| usa_io(m, f.body, siempre, con_io));
            con_io[siempre as usize].insert(callee.clone(), x);
            x
        }
        k => child_regions(k).into_iter().any(|r| usa_io(m, r, siempre, con_io)),
    })
}

/// Si la región tiene algún bucle suyo, sin contar los de las funciones que llama.
fn tiene_bucle(m: &Module, r: RegionId) -> bool {
    m.region(r).nodes.iter().any(|&n| match &m.node(n).kind {
        NodeKind::ThetaSeq { .. }
        | NodeKind::ThetaWhile { .. }
        | NodeKind::Fold { .. }
        | NodeKind::ParMap { .. }
        | NodeKind::ParFor { .. }
        | NodeKind::ParBlocks { .. }
        | NodeKind::ParMapReduce { .. }
        | NodeKind::ParCompact { .. } => true,
        k => child_regions(k).into_iter().any(|r| tiene_bucle(m, r)),
    })
}

fn falta<T>(nombre: &str, r: R<T>) -> R<T> {
    r.map_err(|e| format!("`{nombre}`: osirc run aún no admite {e}"))
}

pub fn firma(m: &Module, nombre: &str) -> R<Firma> {
    let f = m.find_function(nombre).ok_or_else(|| format!("no hay ninguna función `{nombre}`"))?;
    falta(nombre, firma_de(f))
}

fn firma_de(f: &FnDecl) -> R<Firma> {
    let params = f.params.iter().filter_map(|(n, t)| parametro(n, t).transpose()).collect::<R<_>>()?;
    let retornos = f.returns.iter().filter(|(_, t)| !t.is_erased()).map(|(_, t)| retorno(t)).collect::<R<_>>()?;
    Ok(Firma { params, retornos })
}

/// `None` si es un token o `unit`, que no ocupan nada.
fn parametro(nombre: &str, t: &TypeExpr) -> R<Option<Param>> {
    let nombre = nombre.to_string();
    Ok(match t {
        t if t.is_erased() => None,
        TypeExpr::Slice { cap, elem, .. } => {
            Some(Param::Slice { nombre, k: tipo(elem)?.k, mutable: !matches!(cap, CapMode::Shr) })
        }
        t => Some(Param::Escalar { nombre, k: tipo(t)?.k }),
    })
}

fn retorno(t: &TypeExpr) -> R<K> {
    if let TypeExpr::Slice { .. } = t { Err("devolver un slice".into()) } else { Ok(tipo(t)?.k) }
}

fn traduce<'m>(m: &'m Module, f: &FnDecl, prog: Option<Prog<'m>>) -> R<Programa> {
    let mut b = Baja {
        m,
        cod: vec![],
        marcas: vec![],
        regs: 1, // El 0 vale siempre cero.
        constantes: HashMap::from([(0, 0)]),
        llamadas: vec![],
        puras: vec![],
        cuales: vec![],
        conocidas: HashMap::new(),
        bloques: vec![],
        vistas: 0,
        zonas: vec![],
        trampas: [None; 3],
        ventana: None,
        pila: vec![],
        largos: HashMap::new(),
        textos: vec![],
        prog,
    };
    let mut env = Env::new();
    let mut params = vec![];
    for (n, t) in &f.params {
        let v = match (parametro(n, t)?, t) {
            (None, _) => V::T,
            (Some(p), TypeExpr::Slice { elem, .. }) => {
                let v = b.vista()?;
                params.push((p, v));
                V::S(v, tipo(elem)?)
            }
            (Some(p), t) => {
                let r = b.reg()?;
                params.push((p, r));
                V::R(r, tipo(t)?)
            }
        };
        env.insert(n.clone(), v);
    }
    let vs = b.cuerpo(f, env)?;
    let mut retornos = vec![];
    for v in vs {
        match v {
            V::R(r, t) => retornos.push((r, t.k)),
            V::S(..) => return Err("devolver un slice".into()),
            V::T => {}
        }
    }
    b.emite(Cod::Fin, 0, 0, 0, 0, 0);
    for (i, t) in b.trampas.into_iter().enumerate() {
        if let Some(t) = t {
            b.pon(t);
            b.emite(Cod::Atrapa, 0, 0, 0, 0, i as i32);
        }
    }

    let regs = b.regs as usize;
    let mut uso = Uso { lecturas: vec![0; regs], escrituras: vec![0; regs] };
    let mut lee = |r: u16| uso.lecturas[r as usize] += 2;
    retornos.iter().for_each(|&(r, _)| lee(r));
    for x in &b.bloques {
        lee(x.desde);
        lee(x.hasta);
        for e in &x.entradas {
            match *e {
                Entrada::Rellena { reg, .. } | Entrada::RellenaDe { reg, .. } => lee(reg),
            }
        }
        for p in &x.pasos {
            match *p {
                Paso::Seguido { base, .. } | Paso::SeguidoSi { base, .. } => lee(base),
                Paso::Cuenta { desde, .. } => lee(desde),
                // Solo huecos. Sin `_`: un registro que falte aquí se queda sin calcular.
                Paso::Opera { .. } | Paso::OperaSi { .. } | Paso::Salteado { .. } | Paso::SalteadoSi { .. } => {}
                Paso::Rama { .. } | Paso::Fin { .. } | Paso::Une { .. } => {}
            }
        }
    }
    let partes = b.prog.map(|p| p.partes);
    if let Some(p) = &partes {
        for x in &p.es {
            x.regs.iter().for_each(|&r| uso.lecturas[r as usize] += 2);
            x.salen.iter().for_each(|&r| uso.escrituras[r as usize] += 1);
        }
        for x in p.nativas.iter().flat_map(|n| &n.args) {
            if let De::R(r, _) = *x {
                uso.lecturas[r as usize] += 2;
            }
        }
    }
    for (p, r) in &params {
        if let Param::Escalar { .. } = p {
            uso.escrituras[*r as usize] += 1;
        }
    }
    let constantes: Vec<(u16, u64)> = b.constantes.iter().map(|(&v, &r)| (r, v)).collect();
    for (r, _) in &constantes {
        uso.escrituras[*r as usize] += 1;
    }
    let fijo = constantes.iter().copied().collect();
    recorta(&mut b.cod, &mut b.marcas, uso, &fijo, |i| b.puras[i as usize]);
    Ok(Programa {
        cuerda: jit::cuando().cuerda(b.cod.len()),
        cod: b.cod,
        regs,
        constantes,
        params,
        retornos,
        vistas: b.vistas as usize,
        llamadas: b.llamadas,
        cuales: b.cuales,
        traducido: Default::default(),
        bloques: b.bloques,
        zonas: b.zonas,
        textos: b.textos,
        partes,
    })
}

impl Motor for Baja<'_> {
    type X = u16;

    fn constante(&mut self, bits: u64) -> R<u16> {
        if let Some(&r) = self.constantes.get(&bits) {
            return Ok(r);
        }
        let r = self.reg()?;
        self.constantes.insert(bits, r);
        Ok(r)
    }

    fn opera(&mut self, op: Opera, args: &[(u16, K)], r: K) -> R<u16> {
        // Conversiones que no tocan el registro.
        if let Opera::Convierte(sem) = op
            && sin_cambio(args[0].1, r, sem)
        {
            return Ok(args[0].0);
        }
        let d = self.reg()?;
        self.opera_en(d, op, args, r)?;
        Ok(d)
    }

    fn elemento(&mut self, vista: u16, k: K, i: u16, _: K) -> R<u16> {
        if let Some((_, lo, cur)) = self.ventana.filter(|x| x.0 == vista) {
            let mal = self.trampa(Trampa::Indice);
            self.emite(Cod::SiNoMenorIgualU, 0, lo, i, 0, mal);
            self.emite(Cod::SiNoMenorU, 0, i, cur, 0, mal);
        }
        let d = self.reg()?;
        // Un índice negativo es, sin signo, mayor que cualquier longitud.
        self.emite(lectura(k), d, i, vista, 0, 0);
        Ok(d)
    }

    fn longitud(&mut self, vista: u16) -> R<u16> {
        if let Some(&n) = self.largos.get(&vista) {
            return Ok(n);
        }
        let d = self.reg()?;
        self.emite(Cod::Longitud, d, 0, vista, 0, 0);
        Ok(d)
    }
}

/// `cast<a>` deja igual el registro: el valor cabe siempre, o `wrap` da los mismos bits.
fn sin_cambio(de: K, a: K, sem: IntSem) -> bool {
    if de == a || de == K::Bool && a.int() {
        return true;
    }
    if !de.int() || !a.int() {
        return false;
    }
    let mas_ancho = a.bytes() > de.bytes();
    match (de.signed(), a.signed()) {
        (false, _) if mas_ancho => true,
        (true, true) if mas_ancho => true,
        _ => a.bytes() == 8 && sem == IntSem::Wrap,
    }
}

impl<'m> Baja<'m> {
    fn reg(&mut self) -> R<u16> {
        let r = u16::try_from(self.regs).map_err(|_| "una función con más de 65.536 valores".to_string())?;
        self.regs += 1;
        Ok(r)
    }
    fn vista(&mut self) -> R<u16> {
        self.vistas = self.vistas.checked_add(1).ok_or("una función con más de 65.535 slices")?;
        Ok(self.vistas - 1)
    }
    fn emite(&mut self, cod: Cod, d: u16, a: u16, b: u16, c: u16, k: i32) {
        self.cod.push(Ins::new(cod, d, a, b, c, k));
    }
    fn marca(&mut self) -> Marca {
        self.marcas.push(usize::MAX);
        self.marcas.len() as Marca - 1
    }
    fn pon(&mut self, m: Marca) {
        self.marcas[m as usize] = self.cod.len();
    }
    fn trampa(&mut self, t: Trampa) -> Marca {
        let i = match t {
            Trampa::Indice => 0,
            Trampa::Aritmetica => 1,
            _ => 2,
        };
        if self.trampas[i].is_none() {
            self.trampas[i] = Some(self.marca());
        }
        self.trampas[i].unwrap()
    }

    fn opera_en(&mut self, d: u16, op: Opera, args: &[(u16, K)], r: K) -> R<()> {
        let (a, b) = (args[0].0, args.get(1).map_or(0, |x| x.0));
        let c = args.get(2).map_or(0, |x| x.0);
        match op {
            Opera::Select => {
                self.emite(Cod::Elige, d, a, b, c, 0);
                return Ok(());
            }
            Opera::ABits | Opera::DeBits => {
                self.emite(Cod::Mueve, d, a, 0, 0, 0);
                return Ok(());
            }
            // A un entero sin signo más estrecho, `wrap` se queda con los bits bajos.
            Opera::Convierte(IntSem::Wrap) if args[0].1.int() && r.int() && !r.signed() => {
                let mascara = self.constante(u64::MAX >> (64 - 8 * r.bytes()))?;
                self.emite(Cod::And, d, a, mascara, 0, 0);
                return Ok(());
            }
            Opera::Prim { op: "not", k, .. } if !k.float() => {
                let unos = self.constante(if k == K::Bool { 1 } else { ops::normaliza(u64::MAX, k) })?;
                self.emite(Cod::Xor, d, a, unos, 0, 0);
                return Ok(());
            }
            Opera::Prim { op, k, sem, .. } => {
                if let Some((cod, cambia)) = directa(op, k, sem) {
                    let (a, b) = if cambia { (b, a) } else { (a, b) };
                    self.emite(cod, d, a, b, 0, 0);
                    return Ok(());
                }
            }
            _ => {}
        }
        let ks: Vec<K> = args.iter().map(|x| x.1).collect();
        let n = nucleo(op, &ks, r)?;
        let cual = match op {
            Opera::Prim { op, k, sem, .. } => Prim::de(op).map(|p| Cual::Prim(p, k, sem)),
            Opera::Convierte(sem) => Some(Cual::Convierte(ks[0], r, sem)),
            _ => None,
        };
        let i = *self.conocidas.entry((n.uno as usize, n.atrapa, cual)).or_insert_with(|| {
            self.llamadas.push(n.uno);
            self.puras.push(!n.atrapa);
            self.cuales.push(cual);
            self.llamadas.len() as i32 - 1
        });
        self.emite(Cod::Llama, d, a, b, c, i);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Regiones y nodos
    // -----------------------------------------------------------------------

    fn cuerpo(&mut self, f: &FnDecl, mut env: Env<u16>) -> R<Vec<V<u16>>> {
        if self.pila.contains(&f.name) {
            return Err(format!("la función recursiva `{}`", f.name));
        }
        if self.prog.as_ref().is_some_and(|p| p.sin_cuerpo.contains(&f.name)) {
            return Err(format!("`{}`, de la que solo se tiene la firma", f.name));
        }
        for w in &f.where_clauses {
            match w {
                WhereClause::Nonzero(n) | WhereClause::Index { index: n, .. } => {
                    let Some(&V::R(r, _)) = env.get(n) else { return Err(format!("where {n}")) };
                    let (cod, b) = if let WhereClause::Index { slice, .. } = w {
                        let Some(&V::S(s, _)) = env.get(slice) else { return Err(format!("where len({slice})")) };
                        (Cod::SiNoMenorU, self.longitud(s)?)
                    } else {
                        (Cod::SiNoDistinto, self.constante(0)?)
                    };
                    let mal = self.trampa(Trampa::Precondicion);
                    self.emite(cod, 0, r, b, 0, mal);
                }
                WhereClause::LenCmp { left, op, right } => {
                    let mut largo = |n: &str| match env.get(n) {
                        Some(V::S(v, _)) => self.longitud(*v),
                        _ => Err(format!("`where len({n})`")),
                    };
                    let a = largo(left)?;
                    let b = match right {
                        LenExpr::LenOf(n) => largo(n)?,
                        LenExpr::Const(c) => self.constante(*c)?,
                    };
                    let mal = self.trampa(Trampa::Precondicion);
                    let (cod, a, b) = match op {
                        CmpOp::Eq => (Cod::SiNoIgual, a, b),
                        CmpOp::Ne => (Cod::SiNoDistinto, a, b),
                        CmpOp::Lt => (Cod::SiNoMenorU, a, b),
                        CmpOp::Le => (Cod::SiNoMenorIgualU, a, b),
                        CmpOp::Gt => (Cod::SiNoMenorU, b, a),
                        CmpOp::Ge => (Cod::SiNoMenorIgualU, b, a),
                    };
                    self.emite(cod, 0, a, b, 0, mal);
                }
                WhereClause::Compress { .. } => return Err("los slices comprimidos".into()),
                WhereClause::Disjoint(..) | WhereClause::Subregion(..) => {}
            }
        }
        self.pila.push(f.name.clone());
        let pistas: Vec<_> = f.returns.iter().map(|(_, t)| tipo(t).ok()).collect();
        let vs = self.region(f.body, &mut env, &pistas);
        self.pila.pop();
        vs
    }

    /// `pistas`: el tipo que se espera de cada valor, para los literales sin tipo.
    fn region(&mut self, id: RegionId, env: &mut Env<u16>, pistas: &[Option<Ty>]) -> R<Vec<V<u16>>> {
        let m = self.m;
        let reg = m.region(id);
        for &n in &reg.nodes {
            let n = m.node(n);
            let vs = self.nodo(n, env)?;
            if vs.len() < n.bindings.len() {
                return Err("un nodo que da menos valores que nombres".into());
            }
            env.extend(n.bindings.iter().cloned().zip(vs));
        }
        let es = terminator_exprs(&reg.term);
        es.into_iter().enumerate().map(|(i, e)| self.expr(e, env, pistas.get(i).copied().flatten())).collect()
    }

    fn hija(&mut self, id: RegionId, env: &Env<u16>, mas: &[(&str, V<u16>)], pistas: &[Option<Ty>]) -> R<Vec<V<u16>>> {
        let mut e = env.clone();
        e.extend(mas.iter().map(|(n, v)| (n.to_string(), *v)));
        self.region(id, &mut e, pistas)
    }

    fn mueve(&mut self, d: u16, a: u16) {
        if d != a {
            self.emite(Cod::Mueve, d, a, 0, 0, 0);
        }
    }

    /// Hace las dos ramas y elige, que traducido cuesta menos que un salto que no se adivina. `None`
    /// si alguna puede atrapar o es larga: no queda nada emitido.
    fn sin_salto(&mut self, c: u16, ramas: [RegionId; 2], env: &Env<u16>) -> R<Option<Vec<V<u16>>>> {
        let vuelve = self.cod.len();
        let xs = self.hija(ramas[0], env, &[], &[])?;
        let ys = self.hija(ramas[1], env, &[], &[])?;
        let barata = |i: &Ins| match i.cod {
            Cod::Llama => self.puras[i.k as usize] && self.cuales[i.k as usize].is_some_and(Cual::barata),
            _ => i.pura(),
        };
        let bien = self.cod.len() - vuelve <= SIN_SALTO
            && self.cod[vuelve..].iter().all(barata)
            && xs.len() == ys.len()
            && xs.len() <= SIN_SALTO
            && xs.iter().zip(&ys).all(|x| match x {
                (V::R(_, t), V::R(_, u)) => t.k == u.k,
                (V::T, V::T) => true,
                _ => false,
            });
        if !bien {
            self.cod.truncate(vuelve);
            return Ok(None);
        }
        xs.into_iter()
            .zip(ys)
            .map(|x| match x {
                (V::R(x, t), V::R(y, _)) if x != y => {
                    let d = self.reg()?;
                    self.emite(Cod::Elige, d, c, x, y, 0);
                    Ok(V::R(d, t))
                }
                (x, _) => Ok(x),
            })
            .collect::<R<_>>()
            .map(Some)
    }

    fn guarda(&mut self, vista: u16, t: Ty, i: u16, v: (u16, Ty)) -> R<()> {
        if v.1.k != t.k {
            return Err(format!("escribir un {:?} en un slice de {:?}", v.1.k, t.k));
        }
        self.emite(escritura(t.k), v.0, i, vista, 0, 0);
        Ok(())
    }

    fn nodo(&mut self, n: &'m Node, env: &Env<u16>) -> R<Vec<V<u16>>> {
        if let Some(v) = self.nodo_simple(&n.kind, env)? {
            return Ok(vec![v]);
        }
        Ok(match &n.kind {
            NodeKind::Load { slice, index, .. } => {
                let (v, t) = self.slice(slice, env)?;
                let (i, ti) = self.escalar(index, env, Some(U64))?;
                vec![V::R(self.elemento(v, t.k, i, ti.k)?, t), V::T]
            }
            NodeKind::Store { slice, index, value, .. } => {
                let (v, t) = self.slice(slice, env)?;
                let (i, _) = self.escalar(index, env, Some(U64))?;
                let x = self.escalar(value, env, Some(t))?;
                self.guarda(v, t, i, x)?;
                vec![V::T]
            }
            NodeKind::RegionAlloc { len, elem_ty, .. } => {
                let t = tipo(elem_ty)?;
                let (n, tn) = self.escalar(len, env, Some(U64))?;
                if tn.k.signed() {
                    let mal = self.trampa(Trampa::Indice);
                    self.emite(Cod::SiNoMenorIgualS, 0, 0, n, 0, mal);
                }
                let v = self.vista()?;
                if self.valor_fijo(n).is_some() {
                    self.largos.insert(v, n);
                }
                // La que puede llegar a `io.*` se reserva como en un programa compilado.
                let io = self.prog.as_ref().is_some_and(|p| !p.tanteando);
                self.emite(Cod::Reserva, v, n, io as u16, 0, t.k.bytes() as i32);
                vec![V::S(v, t), V::T]
            }
            NodeKind::RegionSplit { slice, at, .. } => {
                let (v, t) = self.slice(slice, env)?;
                let (k, _) = self.escalar(at, env, Some(U64))?;
                let largo = self.longitud(v)?;
                let mal = self.trampa(Trampa::Indice);
                self.emite(Cod::SiNoMenorIgualU, 0, k, largo, 0, mal);
                let resto = self.reg()?;
                self.emite(Cod::Sub64, resto, largo, k, 0, 0);
                let (a, b) = (self.vista()?, self.vista()?);
                self.emite(Cod::Parte, a, 0, v, k, t.k.bytes() as i32);
                self.emite(Cod::Parte, b, k, v, resto, t.k.bytes() as i32);
                vec![V::S(a, t), V::S(b, t), V::T, V::T]
            }
            NodeKind::RegionFreeze { slice, .. } => {
                let (v, t) = self.slice(slice, env)?;
                vec![V::S(v, t), V::T]
            }
            NodeKind::SliceSub { slice, at, len } => {
                let (v, t) = self.slice(slice, env)?;
                let (k, _) = self.escalar(at, env, Some(U64))?;
                let (n, _) = self.escalar(len, env, Some(U64))?;
                let largo = self.longitud(v)?;
                let mal = self.trampa(Trampa::Indice);
                self.emite(Cod::SiNoMenorIgualU, 0, k, largo, 0, mal);
                let resto = self.reg()?;
                self.emite(Cod::Sub64, resto, largo, k, 0, 0);
                self.emite(Cod::SiNoMenorIgualU, 0, n, resto, 0, mal);
                let a = self.vista()?;
                self.emite(Cod::Parte, a, k, v, n, t.k.bytes() as i32);
                vec![V::S(a, t)]
            }
            NodeKind::RegionJoin { .. } | NodeKind::RegionEscape { .. } => vec![V::T],
            NodeKind::Gamma { cond, then_region, else_region } => {
                let (c, _) = self.escalar(cond, env, Some(BOOL))?;
                if jit::cuando() != jit::Cuando::Nunca
                    && cortas(self.m, [*then_region, *else_region])
                    && let Some(vs) = self.sin_salto(c, [*then_region, *else_region], env)?
                {
                    return Ok(vs);
                }
                let (no, fin) = (self.marca(), self.marca());
                let mut junta = None;
                self.emite(Cod::SiNo, 0, c, 0, 0, no);
                let vs = self.hija(*then_region, env, &[], &[])?;
                self.une(&mut junta, vs)?;
                self.emite(Cod::Salta, 0, 0, 0, 0, fin);
                self.pon(no);
                let vs = self.hija(*else_region, env, &[], &[])?;
                self.une(&mut junta, vs)?;
                self.pon(fin);
                junta.unwrap()
            }
            NodeKind::Contract { tag: EpistemicTag::Proven, fast, .. } => self.hija(*fast, env, &[], &[])?,
            NodeKind::Contract { pred, fast, fallback, .. } => {
                let (no, fin) = (self.marca(), self.marca());
                let mut junta = None;
                self.predicado(pred, env, no)?;
                let vs = self.hija(*fast, env, &[], &[])?;
                self.une(&mut junta, vs)?;
                self.emite(Cod::Salta, 0, 0, 0, 0, fin);
                self.pon(no);
                let vs = self.hija(*fallback, env, &[], &[])?;
                self.une(&mut junta, vs)?;
                self.pon(fin);
                junta.unwrap()
            }
            NodeKind::Alt { branches, select, .. } => {
                let rama = |i: usize| branches.get(i).copied().ok_or("un `alt` sin esa rama");
                let Some(s) = select else { return self.hija(rama(0)?, env, &[], &[]) };
                let fin = self.marca();
                let mut junta = None;
                for (c, i) in &s.arms {
                    let no = self.marca();
                    self.condicion(c, env, no)?;
                    let vs = self.hija(rama(*i)?, env, &[], &[])?;
                    self.une(&mut junta, vs)?;
                    self.emite(Cod::Salta, 0, 0, 0, 0, fin);
                    self.pon(no);
                }
                let vs = self.hija(rama(s.default)?, env, &[], &[])?;
                self.une(&mut junta, vs)?;
                self.pon(fin);
                junta.unwrap()
            }
            NodeKind::ParMap { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                let (x, y) = (self.slice(in_slice, env)?, self.slice(out_slice, env)?);
                let largo = self.recorrido(x.0, y.0)?;
                let lee = [(elem_var.as_str(), x)];
                let salida = [Destino::Escribe(y.0, y.1)];
                self.independiente(n, "par_map", (0, largo, U64), idx_var, &lee, *body, env, &salida, 0)?;
                vec![V::T, V::T]
            }
            NodeKind::ParFor { out_slice, idx_var, body, .. } => {
                let y = self.slice(out_slice, env)?;
                let largo = self.longitud(y.0)?;
                let salida = [Destino::Escribe(y.0, y.1)];
                self.independiente(n, "par_for", (0, largo, U64), idx_var, &[], *body, env, &salida, 0)?;
                vec![V::T]
            }
            NodeKind::ParBlocks { count, outs, idx_var, body } => {
                self.zona(n, "par_blocks", Some("los bloques van de uno en uno, y se vectoriza lo de dentro".into()));
                let (cuantos, _) = self.escalar(count, env, Some(U64))?;
                let mut bloques = vec![];
                for o in outs {
                    let (y, t) = self.slice(&o.slice, env)?;
                    let (w, _) = self.escalar(&o.size, env, Some(U64))?;
                    // Antes de tocar nada: `cuantos · w <= largo`, sin que el producto dé la vuelta.
                    let largo = self.longitud(y)?;
                    let (mal, cabe, caben) = (self.trampa(Trampa::Indice), self.marca(), self.reg()?);
                    self.emite(Cod::SiNoMenorU, 0, 0, w, 0, cabe);
                    self.emite(Cod::DivU, caben, largo, w, 0, 0);
                    self.emite(Cod::SiNoMenorIgualU, 0, cuantos, caben, 0, mal);
                    self.pon(cabe);
                    bloques.push((y, t, w, self.vista()?));
                }
                self.vueltas(n, cuantos, *body);
                self.bucle(0, cuantos, false, |s, j| {
                    let mut mas = vec![(idx_var.as_str(), V::R(j, U64))];
                    for (o, &(y, t, w, b)) in outs.iter().zip(&bloques) {
                        let de = s.reg()?;
                        s.emite(Cod::Mul64, de, j, w, 0, 0);
                        s.emite(Cod::Parte, b, de, y, w, t.k.bytes() as i32);
                        mas.extend([(o.slice_var.as_str(), V::S(b, t)), (o.state_var.as_str(), V::T)]);
                    }
                    s.hija(*body, env, &mas, &[]).map(|_| ())
                })?;
                vec![V::T; outs.len()]
            }
            NodeKind::ParMapReduce { op, acc_ty, in_slice, out_slice, init, idx_var, elem_var, body, .. } => {
                let (x, y) = (self.slice(in_slice, env)?, self.slice(out_slice, env)?);
                let largo = self.recorrido(x.0, y.0)?;
                let (acc, t) = self.acumulador(init, acc_ty, env)?;
                let lee = [(elem_var.as_str(), x)];
                let salida = [Destino::Escribe(y.0, y.1), Destino::Reduce(*op, t, libre(acc_ty))];
                self.independiente(n, "par_map_reduce", (0, largo, U64), idx_var, &lee, *body, env, &salida, acc)?;
                vec![V::R(acc, t), V::T, V::T]
            }
            NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, lend } => {
                let (hasta, t) = self.escalar(end, env, Some(U64))?;
                let (desde, td) = self.escalar(start, env, Some(t))?;
                if !t.k.int() || td.k != t.k {
                    return Err("un `fold` con límites de tipos distintos".into());
                }
                let (acc, ta) = self.acumulador(init, acc_ty, env)?;
                let salida = [Destino::Reduce(*op, ta, libre(acc_ty))];
                self.independiente(n, "fold", (desde, hasta, t), idx_var, &[], *body, env, &salida, acc)?;
                let mut r = vec![V::R(acc, ta)];
                r.extend(lend.iter().map(|_| V::T));
                r
            }
            NodeKind::ParCompact { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                let (x, y) = (self.slice(in_slice, env)?, self.slice(out_slice, env)?);
                self.zona(n, "par_compact", Some("cada escritura depende de cuántas ha habido antes".into()));
                let largo = self.longitud(x.0)?;
                self.vueltas(n, largo, *body);
                let cuantos = self.reg()?;
                self.mueve(cuantos, 0);
                self.bucle(0, largo, false, |s, i| {
                    let v = s.elemento(x.0, x.1.k, i, K::U64)?;
                    let mas = [(idx_var.as_str(), V::R(i, U64)), (elem_var.as_str(), V::R(v, x.1))];
                    let vs = s.hija(*body, env, &mas, &[Some(BOOL), Some(y.1)])?;
                    let [V::R(si, _), V::R(w, tw)] = vs[..] else { return Err("este `par_compact`".into()) };
                    let no = s.marca();
                    s.emite(Cod::SiNo, 0, si, 0, 0, no);
                    s.guarda(y.0, y.1, cuantos, (w, tw))?;
                    let uno = s.constante(1)?;
                    s.emite(Cod::Add64, cuantos, cuantos, uno, 0, 0);
                    s.pon(no);
                    Ok(())
                })?;
                vec![V::R(cuantos, U64), V::T, V::T]
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                self.zona(n, "theta_while", Some("cada vuelta necesita la anterior".into()));
                let (max, _) = self.escalar(max, env, Some(U64))?;
                self.vueltas(n, max, *body);
                let inicio = inits.iter().map(|e| self.expr(e, env, None)).collect::<R<Vec<_>>>()?;
                let accs = self.accs(&inicio)?;
                let sale = self.marca();
                self.bucle(0, max, false, |s, i| {
                    let mut mas = vec![(idx_var.as_str(), V::R(i, U64))];
                    mas.extend(acc_vars.iter().map(String::as_str).zip(accs.iter().copied()));
                    let vs = s.hija(*body, env, &mas, &pistas(Some(BOOL), &accs))?;
                    let Some((V::R(sigue, _), resto)) = vs.split_first() else { return Err("este `theta_while`".into()) };
                    let mut sigue = *sigue;
                    if accs.iter().any(|a| matches!(a, V::R(r, _) if *r == sigue)) {
                        let copia = s.reg()?;
                        s.mueve(copia, sigue);
                        sigue = copia;
                    }
                    s.avanza(&accs, resto)?;
                    if s.constantes.get(&1) != Some(&sigue) {
                        s.emite(Cod::SiNo, 0, sigue, 0, 0, sale);
                    }
                    Ok(())
                })?;
                self.pon(sale);
                accs
            }
            NodeKind::ThetaSeq { spans: Some(_), .. } => return Err("`theta_seq` con `spans`".into()),
            NodeKind::ThetaSeq { in_slice, out_slice, segment, inits, idx_var, acc_vars, elem_var, body, .. } => {
                self.zona(n, "theta_seq", Some("cada vuelta necesita la anterior".into()));
                let (x, y) = (self.slice(in_slice, env)?, self.slice(out_slice, env)?);
                let largo = self.recorrido(x.0, y.0)?;
                self.vueltas(n, largo, *body);
                // Con segmentos, `init` ve el número de segmento; sin elementos, el 0.
                let mut ienv = env.clone();
                let seg = match segment {
                    Some((l, j)) => {
                        let (l, _) = self.escalar(l, env, Some(U64))?;
                        let (vacio, mal) = (self.marca(), self.trampa(Trampa::Aritmetica));
                        self.emite(Cod::SiNoDistinto, 0, largo, 0, 0, vacio);
                        self.emite(Cod::SiNoDistinto, 0, l, 0, 0, mal);
                        self.pon(vacio);
                        let num = self.reg()?;
                        self.mueve(num, 0);
                        ienv.insert(j.clone(), V::R(num, U64));
                        Some((l, num, j.as_str()))
                    }
                    None => None,
                };
                let inicio = inits.iter().map(|e| self.expr(e, &ienv, None)).collect::<R<Vec<_>>>()?;
                let accs = self.accs(&inicio)?;
                let vuelta = |s: &mut Self, lo: u16, i: u16| {
                    let v = s.elemento(x.0, x.1.k, i, K::U64)?;
                    let mut mas = vec![(idx_var.as_str(), V::R(i, U64))];
                    if let Some((_, num, j)) = seg {
                        mas.push((j, V::R(num, U64)));
                    }
                    mas.extend(acc_vars.iter().map(String::as_str).zip(accs.iter().copied()));
                    mas.push((elem_var.as_str(), V::R(v, x.1)));
                    let fuera = s.ventana.replace((y.0, lo, i));
                    let vs = s.hija(*body, env, &mas, &pistas(Some(y.1), &accs));
                    s.ventana = fuera;
                    let vs = vs?;
                    let Some((V::R(w, tw), resto)) = vs.split_first() else { return Err("este `theta_seq`".into()) };
                    s.guarda(y.0, y.1, i, (*w, *tw))?;
                    s.avanza(&accs, resto)
                };
                match seg {
                    None => self.bucle(0, largo, false, |s, i| vuelta(s, 0, i))?,
                    Some((l, num, _)) => {
                        let (lo, hi) = (self.reg()?, self.reg()?);
                        let (otro, fin, corto) = (self.marca(), self.marca(), self.marca());
                        self.mueve(lo, 0);
                        self.emite(Cod::SiNoDistinto, 0, largo, 0, 0, fin);
                        self.pon(otro);
                        let vs = inits.iter().map(|e| self.expr(e, &ienv, None)).collect::<R<Vec<_>>>()?;
                        self.avanza(&accs, &vs)?;
                        // hi = lo + min(l, largo - lo), sin que la suma dé la vuelta.
                        let queda = self.reg()?;
                        self.emite(Cod::Sub64, queda, largo, lo, 0, 0);
                        self.mueve(hi, largo);
                        self.emite(Cod::SiNoMenorU, 0, l, queda, 0, corto);
                        self.emite(Cod::Add64, hi, lo, l, 0, 0);
                        self.pon(corto);
                        self.bucle(lo, hi, false, |s, i| vuelta(s, lo, i))?;
                        self.mueve(lo, hi);
                        let uno = self.constante(1)?;
                        self.emite(Cod::Add64, num, num, uno, 0, 0);
                        self.emite(Cod::SiNoIgual, 0, lo, largo, 0, otro);
                        self.pon(fin);
                    }
                }
                let mut r = accs;
                r.extend([V::T, V::T]);
                r
            }
            NodeKind::Call { callee, args, lend, .. } => {
                let f = self.m.find_function(callee).ok_or_else(|| format!("el intrínseco `{callee}`"))?;
                let mut dentro = Env::new();
                for ((p, t), a) in f.params.iter().zip(args) {
                    let v = if t.is_erased() {
                        V::T
                    } else if let TypeExpr::Slice { .. } = t {
                        self.expr(a, env, None)?
                    } else {
                        let t = tipo(t)?;
                        let (x, tx) = self.escalar(a, env, Some(t))?;
                        if tx.k != t.k {
                            return Err(format!("el argumento `{p}` de `{callee}`"));
                        }
                        V::R(x, t)
                    };
                    dentro.insert(p.clone(), v);
                }
                let mut r = self.llamada(f, dentro)?;
                r.extend(lend.iter().map(|_| V::T));
                r
            }
            NodeKind::Variant { .. } => return Err("`variant`, que depende de la máquina".into()),
            NodeKind::AtomicRmw { .. } | NodeKind::AtomicCas { .. } => return Err("las operaciones atómicas".into()),
            NodeKind::ForeignCall { callee, .. } => return Err(format!("la función externa `{callee}`")),
            NodeKind::Io { op, args, .. } => self.io(*op, args, env)?,
            NodeKind::RegionView { slice, elem_ty, .. } => {
                let (v, t) = self.slice(slice, env)?;
                let a = tipo(elem_ty)?;
                let d = self.vista()?;
                self.emite(Cod::Mira, d, t.k.bytes() as u16, v, 0, a.k.bytes() as i32);
                vec![V::S(d, a), V::T]
            }
            NodeKind::RegionUnview { .. } => vec![V::T],
            NodeKind::RegionBytes { data, .. } => {
                let v = self.vista()?;
                self.textos.push((v, Datos::de_bytes(K::U8, data)?));
                vec![V::S(v, Ty { k: K::U8, sem: IntSem::Wrap }), V::T]
            }
            _ => return Err("esta construcción".into()),
        })
    }

    /// Una función compilada, si ya lo está; si no, su cuerpo. En un programa, uno con bucles se
    /// podrá cambiar por la compilada mientras se ejecuta.
    fn llamada(&mut self, f: &'m FnDecl, env: Env<u16>) -> R<Vec<V<u16>>> {
        let m = self.m;
        let Some(p) = &mut self.prog else { return self.cuerpo(f, env) };
        let pura = !p.con_io[0].get(&f.name).copied().unwrap_or_else(|| usa_io(m, f.body, false, &mut p.con_io));
        let Some(firma) = firma_de(f).ok().filter(|x| pura && abi::admite(x)) else { return self.cuerpo(f, env) };
        let ya = (p.lista)(&f.name, &firma);
        if ya.is_none() && (p.tanteando || !tiene_bucle(m, f.body)) {
            return self.cuerpo(f, env);
        }
        let (mut args, mut escribe) = (vec![], vec![]);
        for q in &firma.params {
            match env.get(q.nombre()) {
                Some(&V::R(r, t)) => args.push(De::R(r, t.k)),
                Some(&V::S(v, t)) => {
                    args.push(De::V(v));
                    if matches!(q, Param::Slice { mutable: true, .. }) {
                        escribe.push((v, t.k.bytes()));
                    }
                }
                _ => return Err(format!("el argumento `{}` de `{}`", q.nombre(), f.name)),
            }
        }
        let ps = &mut p.partes;
        let cual = ya.ok_or_else(|| {
            ps.pendientes.iter().position(|x| x.0 == f.name).unwrap_or_else(|| {
                ps.pendientes.push((f.name.clone(), firma.clone()));
                ps.pendientes.len() - 1
            })
        });
        let k = ps.nativas.len();
        let sitio = u16::try_from(k).map_err(|_| "un programa con más de 65.536 llamadas".to_string())?;
        ps.nativas.push(Nativa { f: cual, args, retorno: firma.retornos.first().copied(), escribe });
        let d = self.reg()?;
        let da = |t: &TypeExpr| if t.is_erased() { Ok(V::T) } else { tipo(t).map(|t| V::R(d, t)) };
        let salen = f.returns.iter().map(|(_, t)| da(t)).collect::<R<Vec<_>>>()?;
        if ya.is_some() {
            self.emite(Cod::Nativa, d, 0, 0, 0, k as i32);
            return Ok(salen);
        }
        let fin = self.marca();
        self.emite(Cod::Tantea, d, sitio, 0, 0, fin);
        self.tanteando(true);
        let vs = self.cuerpo(f, env);
        self.tanteando(false);
        for (s, v) in salen.iter().zip(vs?) {
            match (*s, v) {
                (V::R(d, t), V::R(x, tx)) if t.k == tx.k => self.mueve(d, x),
                (V::T, V::T) => {}
                _ => return Err(format!("lo que devuelve `{}`", f.name)),
            }
        }
        self.emite(Cod::Acaba, 0, 0, 0, 0, 0);
        self.pon(fin);
        Ok(salen)
    }

    fn tanteando(&mut self, si: bool) {
        if let Some(p) = &mut self.prog {
            p.tanteando = si;
        }
    }

    /// El valor de un registro que no cambia nunca.
    fn valor_fijo(&self, r: u16) -> Option<u64> {
        self.constantes.iter().find(|x| *x.1 == r).map(|x| *x.0)
    }

    /// Apunta un bucle que puede ser largo y que ninguna función compilada puede hacer.
    fn vueltas(&mut self, n: &Node, hasta: u16, cuerpo: RegionId) {
        let pocas = self.valor_fijo(hasta).is_some_and(|v| v <= POCAS);
        if let Some(p) = &mut self.prog
            && !(pocas || p.tanteando || p.partes.dura.is_some() || usa_io(self.m, cuerpo, true, &mut p.con_io))
        {
            p.partes.dura = Some(n.span.line as u32);
        }
    }

    fn io(&mut self, op: IoOp, args: &[Expr], env: &Env<u16>) -> R<Vec<V<u16>>> {
        const I32: Ty = Ty { k: K::I32, sem: IntSem::Wrap };
        const U32: Ty = Ty { k: K::U32, sem: IntSem::Wrap };
        const U8: Ty = Ty { k: K::U8, sem: IntSem::Wrap };
        if self.prog.is_none() {
            return Err(SIN_ES.into());
        }
        // Los números que pide, en orden, y los que da. Los tokens no ocupan nada.
        let (pide, da): (&[Ty], &[Ty]) = match op {
            IoOp::Open => (&[U32], &[I32, U32]),
            IoOp::Size => (&[I32], &[U64, U32]),
            IoOp::Preallocate => (&[I32, U64], &[U32]),
            IoOp::Map | IoOp::MapOut => (&[I32, U64, U64], &[U32]),
            IoOp::Read => (&[I32, U64], &[U64, U32]),
            IoOp::ReadStart | IoOp::ReadAhead | IoOp::PwriteStart => (&[I32, U64, U64], &[U64]),
            IoOp::ReadWait | IoOp::WriteWait => (&[U64], &[U64, U32]),
            IoOp::Write => (&[I32], &[U64, U32]),
            IoOp::WriteStart => (&[I32, U64], &[U64]),
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome => (&[I32, U64, U64], &[U64, U32]),
            IoOp::Poll => (&[U64, U64], &[U64, U32]),
            IoOp::Flush | IoOp::Close => (&[I32], &[U32]),
            IoOp::Listen => (&[U32, U32], &[I32, U32, U32]),
            IoOp::Accept => (&[I32], &[I32, U32]),
            IoOp::Connect => (&[U32, U32, U64], &[I32, U32]),
            IoOp::Clock => (&[], &[U64]),
            IoOp::ReadAt | IoOp::Allgather | IoOp::AllgatherStart | IoOp::AllgatherWait | IoOp::Stream => return Err(format!("`io.{}`", op.name())),
        };
        let bufer = op.buffer();
        let mut vista = 0;
        let mut regs = vec![];
        for (i, a) in args.iter().enumerate() {
            if Some(i) == bufer {
                vista = self.slice(a, env)?.0;
            } else if let Some(&t) = pide.get(regs.len()) {
                let (x, tx) = self.escalar(a, env, Some(t))?;
                if tx.k != t.k && (t.k != K::U64 || !tx.k.int()) {
                    return Err(format!("un argumento de `io.{}` de otro tipo", op.name()));
                }
                regs.push(x);
            }
        }
        if regs.len() != pide.len() {
            return Err(format!("`io.{}` con otros argumentos", op.name()));
        }
        let salen = da.iter().map(|_| self.reg()).collect::<R<Vec<_>>>()?;
        let mut vs: Vec<_> = salen.iter().zip(da).map(|(&r, &t)| V::R(r, t)).collect();
        if matches!(op, IoOp::Map | IoOp::MapOut) {
            vista = self.vista()?;
            vs.splice(0..0, [V::S(vista, U8), V::T]);
        }
        vs.extend([V::T, V::T]);
        let es = &mut self.prog.as_mut().unwrap().partes.es;
        es.push(Es { op, regs, vista, salen });
        let k = es.len() as i32 - 1;
        self.emite(Cod::Es, 0, 0, 0, 0, k);
        Ok(vs)
    }

    fn zona(&mut self, n: &Node, bucle: &'static str, motivo: Option<String>) {
        self.zonas.push(Zona { span: n.span, bucle, bloques: motivo.is_none(), motivo });
    }

    /// Vueltas de un bucle que lee `x[i]` y escribe `y[i]`; atrapa si no caben en `y`.
    fn recorrido(&mut self, x: u16, y: u16) -> R<u16> {
        let (n, cabe) = (self.longitud(x)?, self.longitud(y)?);
        let mal = self.trampa(Trampa::Indice);
        self.emite(Cod::SiNoMenorIgualU, 0, n, cabe, 0, mal);
        Ok(n)
    }

    fn acumulador(&mut self, init: &Expr, ty: &TypeExpr, env: &Env<u16>) -> R<(u16, Ty)> {
        let t = tipo(ty)?;
        let (x, tx) = self.escalar(init, env, Some(t))?;
        if tx.k != t.k {
            return Err("una reducción con el valor inicial de otro tipo".into());
        }
        let acc = self.reg()?;
        self.mueve(acc, x);
        Ok((acc, t))
    }

    /// Un registro propio para cada acumulador de un bucle secuencial.
    fn accs(&mut self, inicio: &[V<u16>]) -> R<Vec<V<u16>>> {
        inicio
            .iter()
            .map(|v| match *v {
                V::R(x, t) => {
                    let r = self.reg()?;
                    self.mueve(r, x);
                    Ok(V::R(r, t))
                }
                v => Ok(v),
            })
            .collect()
    }

    /// Asigna a la vez los valores de la vuelta siguiente.
    fn avanza(&mut self, accs: &[V<u16>], vs: &[V<u16>]) -> R<()> {
        if accs.len() != vs.len() {
            return Err("un bucle con otro número de acumuladores".into());
        }
        let mut pares = vec![];
        for (a, v) in accs.iter().zip(vs) {
            match (*a, *v) {
                (V::R(a, t), V::R(v, tv)) if t.k == tv.k => pares.push((a, v)),
                (V::T, V::T) => {}
                (V::S(a, _), V::S(v, _)) if a == v => {}
                _ => return Err("un acumulador que cambia de tipo".into()),
            }
        }
        // Un valor que es otro acumulador hay que guardarlo antes de pisarlo.
        for p in 0..pares.len() {
            let (a, v) = pares[p];
            if a != v && pares.iter().any(|q| q.0 == v) {
                let copia = self.reg()?;
                self.mueve(copia, v);
                pares[p].1 = copia;
            }
        }
        for (a, v) in pares {
            self.mueve(a, v);
        }
        Ok(())
    }

    /// Los valores de una rama, en los registros comunes a todas.
    fn une(&mut self, junta: &mut Option<Vec<V<u16>>>, vs: Vec<V<u16>>) -> R<()> {
        let Some(ds) = junta else {
            *junta = Some(self.accs(&vs)?);
            return Ok(());
        };
        if ds.len() != vs.len() {
            return Err("ramas con distinto número de valores".into());
        }
        for (d, v) in ds.iter().zip(vs) {
            match (*d, v) {
                (V::R(d, t), V::R(v, tv)) if t.k == tv.k => self.mueve(d, v),
                (V::T, V::T) => {}
                (V::S(d, _), V::S(v, _)) if d == v => {}
                (V::S(..), V::S(..)) => return Err("ramas que dan slices distintos".into()),
                _ => return Err("ramas con valores de tipos distintos".into()),
            }
        }
        Ok(())
    }

    fn bucle(&mut self, desde: u16, hasta: u16, signo: bool, f: impl FnOnce(&mut Self, u16) -> R<()>) -> R<()> {
        let i = self.reg()?;
        let (otra, fin) = (self.marca(), self.marca());
        self.mueve(i, desde);
        self.emite(if signo { Cod::SiNoMenorS } else { Cod::SiNoMenorU }, 0, i, hasta, 0, fin);
        self.pon(otra);
        f(self, i)?;
        self.emite(Cod::Repite, i, 0, hasta, 0, otra);
        self.pon(fin);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Predicados: saltan a `no` si no se cumplen, con cortocircuito
    // -----------------------------------------------------------------------

    fn predicado(&mut self, p: &PredExpr, env: &Env<u16>, no: Marca) -> R<()> {
        match p {
            PredExpr::Bool(b) => self.condicion(b, env, no),
            PredExpr::ForAll { var, start, end, body } => {
                let (hasta, t) = self.escalar(end, env, Some(U64))?;
                let (desde, _) = self.escalar(start, env, Some(t))?;
                self.bucle(desde, hasta, t.k.signed(), |s, i| {
                    let mut e = env.clone();
                    e.insert(var.clone(), V::R(i, U64));
                    s.condicion(body, &e, no)
                })
            }
        }
    }

    fn condicion(&mut self, b: &BoolExpr, env: &Env<u16>, no: Marca) -> R<()> {
        match b {
            BoolExpr::And(l, r) => {
                self.condicion(l, env, no)?;
                self.condicion(r, env, no)
            }
            BoolExpr::Or(l, r) => {
                let (otra, si) = (self.marca(), self.marca());
                self.condicion(l, env, otra)?;
                self.emite(Cod::Salta, 0, 0, 0, 0, si);
                self.pon(otra);
                self.condicion(r, env, no)?;
                self.pon(si);
                Ok(())
            }
            BoolExpr::Not(x) => {
                let falso = self.marca();
                self.condicion(x, env, falso)?;
                self.emite(Cod::Salta, 0, 0, 0, 0, no);
                self.pon(falso);
                Ok(())
            }
            BoolExpr::Cmp { left, op, right } => {
                let (a, c) = self.pareja(left, right, env, None)?;
                let op = match op {
                    CmpOp::Eq => "eq",
                    CmpOp::Ne => "ne",
                    CmpOp::Lt => "lt",
                    CmpOp::Le => "le",
                    CmpOp::Gt => "gt",
                    CmpOp::Ge => "ge",
                };
                if a.1.k != c.1.k {
                    return Err("una comparación de tipos distintos".into());
                }
                let (r, _) = self.basica(op, a.1.k, a.1.sem, false, &[a, c])?;
                self.emite(Cod::SiNo, 0, r, 0, 0, no);
                Ok(())
            }
            BoolExpr::Prim { name, args } => {
                let (r, _) = self.primitiva(name, None, args, env)?;
                self.emite(Cod::SiNo, 0, r, 0, 0, no);
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------------
    // Bucles independientes
    // -----------------------------------------------------------------------

    /// `for i in desde..hasta { destinos = cuerpo(i, x[i]) }`: por bloques si el cuerpo
    /// lo permite; si no, vuelta a vuelta.
    #[allow(clippy::too_many_arguments)]
    fn independiente(
        &mut self,
        n: &Node,
        nombre: &'static str,
        (desde, hasta, t): (u16, u16, Ty),
        idx: &str,
        lee: &[(&str, (u16, Ty))],
        cuerpo: RegionId,
        env: &Env<u16>,
        destinos: &[Destino],
        acc: u16,
    ) -> R<()> {
        self.vueltas(n, hasta, cuerpo);
        let vuelve = self.cod.len();
        let (mut b, precio) = match self.por_bloques((desde, hasta, t), idx, lee, cuerpo, env, destinos) {
            Ok(b) => b,
            // Las cuentas que ya se habían sacado del bucle no hacen falta.
            Err(motivo) => {
                self.cod.truncate(vuelve);
                self.zona(n, nombre, Some(motivo));
                return self.de_una_en_una(nombre, (desde, hasta, t), idx, lee, cuerpo, env, destinos, acc);
            }
        };
        self.zona(n, nombre, None);
        let fijas = self.valor_fijo(desde).zip(self.valor_fijo(hasta)).map(|(a, b)| b.wrapping_sub(a));
        // Una suma `reassoc` da otros bits según el camino: que no dependa de si se traduce.
        let suelta = destinos.iter().any(|d| matches!(d, Destino::Reduce(op, t, true) if t.k.float() && matches!(op, ReduceOp::Add | ReduceOp::Mul)));
        let corto = if jit::cuando() != jit::Cuando::Nunca || suelta { precio.corto() } else if b.ramas { CORTO } else { 0 };
        let mut si_corto = None;
        if fijas.is_some_and(|n| n < corto) {
            self.cod.truncate(vuelve);
            return self.de_una_en_una(nombre, (desde, hasta, t), idx, lee, cuerpo, env, destinos, acc);
        }
        if fijas.is_none() && corto > 1 {
            // Se pregunta antes de hacer lo que se había sacado del bucle.
            self.cod.truncate(vuelve);
            let (corto, marca) = (self.constante(corto)?, self.marca());
            let vueltas = if self.valor_fijo(desde) == Some(0) { hasta } else { self.reg()? };
            if vueltas != hasta {
                // Si no hay ninguna y la resta da la vuelta, el bloque también lo sabe.
                self.emite(Cod::Sub64, vueltas, hasta, desde, 0, 0);
            }
            self.emite(Cod::SiNoMenorIgualU, 0, corto, vueltas, 0, marca);
            b = self.por_bloques((desde, hasta, t), idx, lee, cuerpo, env, destinos)?.0;
            si_corto = Some(marca);
        }
        self.bloques.push(b);
        let sale = if destinos.iter().any(|d| matches!(d, Destino::Reduce(..))) { acc } else { self.reg()? };
        self.emite(Cod::Bloque, sale, 0, 0, 0, self.bloques.len() as i32 - 1);
        if let Some(marca) = si_corto {
            let fin = self.marca();
            self.emite(Cod::Salta, 0, 0, 0, 0, fin);
            self.pon(marca);
            self.de_una_en_una(nombre, (desde, hasta, t), idx, lee, cuerpo, env, destinos, acc)?;
            self.pon(fin);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn de_una_en_una(
        &mut self,
        nombre: &'static str,
        (desde, hasta, t): (u16, u16, Ty),
        idx: &str,
        lee: &[(&str, (u16, Ty))],
        cuerpo: RegionId,
        env: &Env<u16>,
        destinos: &[Destino],
        acc: u16,
    ) -> R<()> {
        let pistas: Vec<_> = destinos.iter().map(|d| Some(d.tipo())).collect();
        self.bucle(desde, hasta, t.k.signed(), |s, i| {
            let mut mas = vec![(idx, V::R(i, t))];
            for (nombre, (v, tv)) in lee {
                mas.push((nombre, V::R(s.elemento(*v, tv.k, i, K::U64)?, *tv)));
            }
            let vs = s.hija(cuerpo, env, &mas, &pistas)?;
            if vs.len() != destinos.len() {
                return Err(format!("este `{nombre}`"));
            }
            for (d, v) in destinos.iter().zip(vs) {
                let V::R(x, tx) = v else { return Err(format!("este `{nombre}`")) };
                match *d {
                    Destino::Escribe(v, t) => s.guarda(v, t, i, (x, tx))?,
                    Destino::Reduce(op, t, _) => {
                        if tx.k != t.k {
                            return Err("una reducción de otro tipo".into());
                        }
                        let paso = ops::paso(op, t.k).ok_or("esta reducción de `bool`")?;
                        let o = Opera::Prim { op: paso, k: t.k, sem: t.sem, suelta: false };
                        s.opera_en(acc, o, &[(acc, t.k), (x, t.k)], t.k)?;
                    }
                }
            }
            Ok(())
        })
    }

    fn por_bloques(
        &mut self,
        (desde, hasta, t): (u16, u16, Ty),
        idx: &str,
        lee: &[(&str, (u16, Ty))],
        cuerpo: RegionId,
        env: &Env<u16>,
        destinos: &[Destino],
    ) -> R<(Bloque, Precio)> {
        let m = self.m;
        let mut e: Env<X> = env.iter().map(|(n, v)| (n.clone(), v.a_bloque())).collect();
        let mut b = Bl {
            b: self,
            huecos: 0,
            precios: vec![],
            entradas: vec![],
            antes: vec![],
            pasos: vec![],
            hechos: HashMap::new(),
            productos: HashMap::new(),
            rama: None,
        };
        e.insert(idx.into(), V::R(X::Vuelta(0), t));
        for (n, (v, tv)) in lee {
            let x = b.elemento(*v, tv.k, X::Vuelta(0), K::U64)?;
            e.insert(n.to_string(), V::R(x, *tv));
        }
        let pistas: Vec<_> = destinos.iter().map(|d| Some(d.tipo())).collect();
        let vs = b.region(m, cuerpo, e, &pistas)?;
        if vs.len() != destinos.len() {
            return Err("el cuerpo da otro número de valores".into());
        }
        let mut salidas = vec![];
        for (v, d) in vs.into_iter().zip(destinos) {
            let td = d.tipo();
            let V::R(x, tx) = v else { return Err("un slice o un token donde hace falta un número".into()) };
            if tx.k != td.k {
                return Err("el cuerpo da otro tipo".into());
            }
            let h = b.hueco(x, tx.k)?;
            salidas.push(match *d {
                Destino::Escribe(vista, t) => Salida::Escribe { h, vista, bytes: t.k.bytes() as u8, directa: false },
                Destino::Reduce(op, t, libre) => match b.productos.get(&h) {
                    Some(&(x, y)) if libre && op == ReduceOp::Add => {
                        Salida::Producto { a: x, b: y, f: ops::producto_escalar(t.k).unwrap() }
                    }
                    _ => Salida::Reduce { h, f: ops::reduccion(op, t.k, t.sem, libre).ok_or("esta reducción")? },
                },
            });
        }
        let Bl { huecos, precios, entradas, antes: mut pasos, pasos: resto, .. } = b;
        pasos.extend(resto);
        let b = reparte(Bloque { desde, hasta, signo: t.k.signed(), entradas, pasos, salidas, sitio: vec![None; huecos], sitios: 0, ramas: false })?;
        let mut p = Precio { entra: 18.0 + 4.5 * (b.pasos.len() + b.entradas.len()) as f32, bloque: 0.0, suelta: VUELTA };
        for (x, y) in b.pasos.iter().map(|p| precios[da(p) as usize]) {
            p.bloque += x;
            p.suelta += y;
        }
        for d in destinos {
            let w = BYTE * d.tipo().k.bytes() as f32;
            p.suelta += OPERAR;
            p.bloque += match d {
                Destino::Reduce(ReduceOp::Add | ReduceOp::Mul, t, false) if t.k.float() => EN_ORDEN,
                Destino::Reduce(..) => w,
                Destino::Escribe(..) => 0.0,
            };
        }
        Ok((b, p))
    }
}

/// Qué se hace con cada valor que da el cuerpo de un bucle independiente.
#[derive(Clone, Copy)]
enum Destino {
    Escribe(u16, Ty),
    Reduce(ReduceOp, Ty, bool),
}

impl Destino {
    fn tipo(&self) -> Ty {
        match *self {
            Destino::Escribe(_, t) | Destino::Reduce(_, t, _) => t,
        }
    }
}

fn pistas(primera: Option<Ty>, accs: &[V<u16>]) -> Vec<Option<Ty>> {
    let resto = accs.iter().map(|a| match a {
        V::R(_, t) => Some(*t),
        _ => None,
    });
    std::iter::once(primera).chain(resto).collect()
}

fn clase(n: &NodeKind) -> &'static str {
    match n {
        NodeKind::Gamma { .. } => "gamma",
        NodeKind::Fold { .. } => "fold",
        NodeKind::ThetaWhile { .. } => "theta_while",
        NodeKind::ThetaSeq { .. } => "theta_seq",
        NodeKind::Call { .. } => "call",
        NodeKind::Load { .. } => "load",
        NodeKind::Contract { .. } => "contract",
        NodeKind::Alt { .. } => "alt",
        NodeKind::ParFor { .. } | NodeKind::ParMap { .. } | NodeKind::ParMapReduce { .. } => "bucle paralelo",
        NodeKind::ParBlocks { .. } => "par_blocks",
        _ => "nodo con efectos",
    }
}

/// Instrucción que hace `op` directamente; `true` si van cambiados los operandos.
fn directa(op: &str, k: K, sem: IntSem) -> Option<(Cod, bool)> {
    use Cod::*;
    use IntSem::Wrap;
    if k.float() {
        let f32_ = k == K::F32;
        return Some((
            match op {
                "add" => if f32_ { AddF32 } else { AddF64 },
                "sub" => if f32_ { SubF32 } else { SubF64 },
                "mul" => if f32_ { MulF32 } else { MulF64 },
                _ => return None,
            },
            false,
        ));
    }
    // Un registro guarda el valor extendido: comparar 64 bits vale para cualquier ancho.
    let (menor, menor_igual) = if k.signed() { (MenorS, MenorIgualS) } else { (MenorU, MenorIgualU) };
    Some(match (op, k, sem) {
        ("and", _, _) => (And, false),
        ("or", _, _) => (Or, false),
        ("xor", _, _) => (Xor, false),
        ("eq", _, _) => (Igual, false),
        ("ne", _, _) => (Distinto, false),
        (_, K::Bool, _) => return None,
        ("lt", _, _) => (menor, false),
        ("le", _, _) => (menor_igual, false),
        ("gt", _, _) => (menor, true),
        ("ge", _, _) => (menor_igual, true),
        ("div", _, _) if !k.signed() => (DivU, false),
        ("rem", _, _) if !k.signed() => (RemU, false),
        ("add", K::U64 | K::I64, Wrap) => (Add64, false),
        ("sub", K::U64 | K::I64, Wrap) => (Sub64, false),
        ("mul", K::U64 | K::I64, Wrap) => (Mul64, false),
        ("add", K::U32, Wrap) => (Add32, false),
        ("sub", K::U32, Wrap) => (Sub32, false),
        ("mul", K::U32, Wrap) => (Mul32, false),
        ("add", K::I32, Wrap) => (AddS32, false),
        ("sub", K::I32, Wrap) => (SubS32, false),
        ("mul", K::I32, Wrap) => (MulS32, false),
        ("shl", K::U64 | K::I64, Wrap) => (Shl64, false),
        ("shr", K::U64, Wrap) => (Shr64, false),
        ("shl", K::U32, Wrap) => (Shl32, false),
        ("shr", K::U32, Wrap) => (Shr32, false),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Motor de bloques
// ---------------------------------------------------------------------------

/// Escalar dentro de un cuerpo por bloques.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum X {
    /// El mismo en todas las vueltas: un registro.
    Fijo(u16),
    /// La vuelta más un registro (el 0 vale cero).
    Vuelta(u16),
    Hueco(Hueco),
}

impl V<u16> {
    fn a_bloque(self) -> V<X> {
        match self {
            V::R(r, t) => V::R(X::Fijo(r), t),
            V::S(v, t) => V::S(v, t),
            V::T => V::T,
        }
    }
}

struct Bl<'a, 'm> {
    b: &'a mut Baja<'m>,
    huecos: usize,
    /// Lo que cuesta calcular cada hueco, en un bloque y suelto.
    precios: Vec<(f32, f32)>,
    entradas: Vec<Entrada>,
    /// Lo que hace falta en una rama y puede servir fuera: va antes que los demás pasos.
    antes: Vec<Paso>,
    pasos: Vec<Paso>,
    /// Valores ya puestos en un hueco.
    hechos: HashMap<(X, K), Hueco>,
    /// Huecos que son un producto con licencia para FMA, y sus factores.
    productos: HashMap<Hueco, (Hueco, Hueco)>,
    /// La máscara de la rama en que se está.
    rama: Option<Hueco>,
}

impl Bl<'_, '_> {
    fn nuevo(&mut self) -> R<Hueco> {
        self.precio(0.0, 0.0)
    }

    /// Un hueco que cuesta `bloque` y `suelto`.
    fn precio(&mut self, bloque: f32, suelto: f32) -> R<Hueco> {
        self.precios.push((bloque, suelto));
        self.huecos += 1;
        if !bloques::cabe(self.huecos) {
            return Err("el cuerpo tiene demasiadas operaciones".into());
        }
        Ok(self.huecos as Hueco - 1)
    }

    fn hueco(&mut self, x: X, k: K) -> R<Hueco> {
        if let X::Hueco(h) = x {
            return Ok(h);
        }
        if let Some(&h) = self.hechos.get(&(x, k)) {
            return Ok(h);
        }
        let h = self.nuevo()?;
        match x {
            X::Fijo(reg) => self.entradas.push(Entrada::Rellena { h, reg, k }),
            X::Vuelta(desde) => {
                let donde = if self.rama.is_some() { &mut self.antes } else { &mut self.pasos };
                donde.push(Paso::Cuenta { h, desde, k });
            }
            X::Hueco(_) => unreachable!(),
        }
        self.hechos.insert((x, k), h);
        Ok(h)
    }

    /// Los valores que da una región sin efectos ni bucles.
    fn region(&mut self, m: &Module, id: RegionId, mut e: Env<X>, pistas: &[Option<Ty>]) -> R<Vec<V<X>>> {
        let reg = m.region(id);
        for &n in &reg.nodes {
            let n = m.node(n);
            let vs = match &n.kind {
                NodeKind::Gamma { cond, then_region, else_region } => self.gamma(m, cond, [*then_region, *else_region], &e)?,
                k => vec![self.nodo_simple(k, &e)?.ok_or_else(|| format!("el cuerpo tiene un `{}`", clase(k)))?],
            };
            if n.bindings.len() > vs.len() {
                return Err("un nodo que da menos valores que nombres".into());
            }
            e.extend(n.bindings.iter().cloned().zip(vs));
        }
        let es = terminator_exprs(&reg.term);
        es.into_iter().enumerate().map(|(i, x)| self.expr(x, &e, pistas.get(i).copied().flatten())).collect()
    }

    /// Las dos ramas, una detrás de otra, y después cada valor de la que toca.
    fn gamma(&mut self, m: &Module, cond: &Expr, ramas: [RegionId; 2], e: &Env<X>) -> R<Vec<V<X>>> {
        let (c, tc) = self.escalar(cond, e, Some(BOOL))?;
        if tc.k != K::Bool {
            return Err("un `gamma` con una condición que no es `bool`".into());
        }
        let (cond, dentro) = (self.hueco(c, K::Bool)?, self.rama);
        let saltar = if cortas(m, ramas) { 0.0 } else { SALTAR };
        let mut hace = |no: bool| -> R<(Hueco, Vec<V<X>>)> {
            let h = self.precio(BYTE, saltar)?;
            self.pasos.push(Paso::Rama { m: h, cond, no, dentro, salta: 0 });
            self.rama = Some(h);
            let vs = self.region(m, ramas[no as usize], e.clone(), &[])?;
            self.rama = dentro;
            self.pasos.push(Paso::Fin { m: h });
            Ok((h, vs))
        };
        let ((si, xs), (no, ys)) = (hace(false)?, hace(true)?);
        if xs.len() != ys.len() {
            return Err("ramas con distinto número de valores".into());
        }
        xs.into_iter()
            .zip(ys)
            .map(|(x, y)| match (x, y) {
                (V::R(x, t), V::R(y, ty)) if t.k == ty.k => {
                    if x == y {
                        return Ok(V::R(x, t));
                    }
                    let (a, b) = (self.hueco(x, t.k)?, self.hueco(y, t.k)?);
                    let h = self.precio(BYTE * t.k.bytes() as f32, OPERAR)?;
                    self.pasos.push(Paso::Une { h, si, no, a, b, bytes: t.k.bytes() as u8 });
                    Ok(V::R(X::Hueco(h), t))
                }
                (V::T, V::T) => Ok(V::T),
                (V::S(v, t), V::S(w, _)) if v == w => Ok(V::S(v, t)),
                (V::S(..), V::S(..)) => Err("ramas que dan slices distintos".into()),
                _ => Err("ramas con valores de tipos distintos".into()),
            })
            .collect()
    }
}

impl Motor for Bl<'_, '_> {
    type X = X;

    fn constante(&mut self, bits: u64) -> R<X> {
        self.b.constante(bits).map(X::Fijo)
    }

    fn longitud(&mut self, vista: u16) -> R<X> {
        self.b.longitud(vista).map(X::Fijo)
    }

    fn opera(&mut self, op: Opera, args: &[(X, K)], r: K) -> R<X> {
        let ks: Vec<K> = args.iter().map(|a| a.1).collect();
        if let Opera::Convierte(_) = op
            && ks[0] == r
        {
            return Ok(args[0].0);
        }
        let n = nucleo(op, &ks, r)?;
        // Lo que no cambia de una vuelta a otra se calcula antes, si no puede atrapar: el
        // bucle podría no dar ninguna.
        if !n.atrapa {
            let fijos: Vec<(u16, K)> =
                args.iter().filter_map(|a| if let X::Fijo(r) = a.0 { Some((r, a.1)) } else { None }).collect();
            if fijos.len() == args.len() {
                return self.b.opera(op, &fijos, r).map(X::Fijo);
            }
        }
        // La vuelta más o menos algo fijo sigue siendo una cuenta de uno en uno.
        if let (Opera::Prim { op: o @ ("add" | "sub"), k: K::U64, sem: IntSem::Wrap, .. }, [x, y]) = (op, args) {
            let base = match (x.0, y.0, o) {
                (X::Vuelta(b), X::Fijo(f), _) => Some((b, f)),
                (X::Fijo(f), X::Vuelta(b), "add") => Some((b, f)),
                _ => None,
            };
            if let Some((b, f)) = base {
                return match (o, b) {
                    ("add", 0) => Ok(X::Vuelta(f)),
                    _ => self.b.opera(op, &[(b, K::U64), (f, K::U64)], K::U64).map(X::Vuelta),
                };
            }
        }
        let mut de = [0; 3];
        for (d, a) in de.iter_mut().zip(args) {
            *d = self.hueco(a.0, a.1)?;
        }
        let ancho = ks.iter().chain([&r]).map(|k| k.bytes()).max().unwrap_or(0);
        let (en_bloque, suelto) = precio(op, ancho, n.atrapa);
        let h = self.precio(en_bloque, suelto)?;
        let cara = match op {
            Opera::Prim { op: "div", k, .. } => k.int(),
            Opera::Prim { op, .. } => matches!(op, "rem" | "pow" | "exp" | "log"),
            _ => false,
        };
        let (f, atrapa, nargs) = (n.varios, n.atrapa, args.len() as u8);
        self.pasos.push(match self.rama {
            Some(m) if atrapa || cara => {
                let mut bytes = [0, 0, 0, r.bytes() as u8];
                bytes.iter_mut().zip(&ks).for_each(|(b, k)| *b = k.bytes() as u8);
                let que = match (cara, atrapa) {
                    (false, _) => Que::Atrapa,
                    (true, false) => Que::Cara,
                    (true, true) => Que::CaraYAtrapa,
                };
                Paso::OperaSi { h, f, de, que, bytes, m }
            }
            _ => Paso::Opera { h, f, de, n: nargs, atrapa },
        });
        if let Opera::Prim { op: "mul", suelta: true, .. } = op {
            self.productos.insert(h, (de[0], de[1]));
        }
        Ok(X::Hueco(h))
    }

    fn elemento(&mut self, vista: u16, k: K, i: X, ki: K) -> R<X> {
        if self.b.ventana.is_some_and(|v| v.0 == vista) {
            return Err("el cuerpo lee lo que está escribiendo un `theta_seq`".into());
        }
        let bytes = k.bytes() as u8;
        // Una vuelta de otro tipo no es un índice seguido: da la vuelta en su ancho.
        let i = match i {
            X::Vuelta(_) if ki != K::U64 => X::Hueco(self.hueco(i, ki)?),
            i => i,
        };
        // Leerlo antes de empezar atraparía aunque no se entre en la rama.
        let i = match i {
            X::Fijo(_) if self.rama.is_some() => X::Hueco(self.hueco(i, ki)?),
            i => i,
        };
        let h = self.precio(if let X::Hueco(_) = i { 0.5 } else { 0.0 }, LEER)?;
        match i {
            X::Vuelta(base) => self.pasos.push(match self.rama {
                Some(m) => Paso::SeguidoSi { h, vista, base, bytes, m },
                None => Paso::Seguido { h, vista, base, bytes },
            }),
            X::Fijo(reg) => self.entradas.push(Entrada::RellenaDe { h, vista, reg, k }),
            X::Hueco(x) => {
                let indices = if ki == K::U64 {
                    x
                } else {
                    let de = Ty { k: ki, sem: IntSem::Wrap };
                    let (y, _) = self.convierte((X::Hueco(x), de), U64)?;
                    self.hueco(y, K::U64)?
                };
                self.pasos.push(match self.rama {
                    Some(m) => Paso::SalteadoSi { h, vista, indices, bytes, m },
                    None => Paso::Salteado { h, vista, indices, bytes },
                });
            }
        }
        Ok(X::Hueco(h))
    }
}

/// El hueco que calcula un paso.
fn da(p: &Paso) -> Hueco {
    match *p {
        Paso::Opera { h, .. } | Paso::Salteado { h, .. } | Paso::Cuenta { h, .. } | Paso::Seguido { h, .. } => h,
        Paso::OperaSi { h, .. } | Paso::SalteadoSi { h, .. } | Paso::SeguidoSi { h, .. } | Paso::Une { h, .. } => h,
        Paso::Rama { m, .. } | Paso::Fin { m } => m,
    }
}

/// Quita los pasos que nadie usa, escribe en la salida sin copiar cuando se puede y
/// reparte la memoria de los valores intermedios.
fn reparte(mut b: Bloque) -> R<Bloque> {
    let lee = |p: &Paso| -> Vec<Hueco> {
        match p {
            Paso::Opera { de, n, .. } => de[..*n as usize].to_vec(),
            Paso::Salteado { indices, .. } => vec![*indices],
            Paso::Seguido { .. } | Paso::Cuenta { .. } | Paso::Fin { .. } => vec![],
            Paso::Rama { cond, dentro, .. } => std::iter::once(*cond).chain(*dentro).collect(),
            Paso::Une { si, no, a, b, .. } => vec![*si, *no, *a, *b],
            Paso::SeguidoSi { m, .. } => vec![*m],
            Paso::SalteadoSi { indices, m, .. } => vec![*indices, *m],
            Paso::OperaSi { de, bytes, m, .. } => {
                de.iter().zip(bytes).filter(|x| *x.1 > 0).map(|x| *x.0).chain([*m]).collect()
            }
        }
    };
    let salen = |b: &Bloque| -> Vec<Hueco> {
        b.salidas
            .iter()
            .flat_map(|s| match *s {
                Salida::Escribe { h, .. } | Salida::Reduce { h, .. } => vec![h],
                Salida::Producto { a, b, .. } => vec![a, b],
            })
            .collect()
    };
    let mut usado = vec![false; b.sitio.len()];
    salen(&b).iter().for_each(|&h| usado[h as usize] = true);
    let mut quedan = vec![];
    for p in b.pasos.iter().rev() {
        let atrapa = matches!(
            p,
            Paso::Opera { atrapa: true, .. }
                | Paso::Salteado { .. }
                | Paso::Seguido { .. }
                | Paso::OperaSi { que: Que::Atrapa | Que::CaraYAtrapa, .. }
                | Paso::SalteadoSi { .. }
                | Paso::SeguidoSi { .. }
        );
        // El final de una rama se ve antes de saber si hace falta: el que sobre se quita abajo.
        if atrapa || usado[da(p) as usize] || matches!(p, Paso::Fin { .. }) {
            lee(p).iter().for_each(|&h| usado[h as usize] = true);
            quedan.push(*p);
        }
    }
    quedan.reverse();
    // Una rama se queda si alguien usa su máscara: quien elige o algo suyo que puede atrapar.
    // El final de cada una pasa a ser el salto de su principio.
    b.pasos.clear();
    b.ramas = quedan.iter().any(|p| matches!(p, Paso::Rama { .. }));
    let mut abiertas = vec![];
    for p in quedan {
        match p {
            Paso::Fin { m } => {
                let fin = b.pasos.len() as u16;
                if let Some((_, i)) = abiertas.pop_if(|x: &mut (Hueco, usize)| x.0 == m)
                    && let Paso::Rama { salta, .. } = &mut b.pasos[i]
                {
                    *salta = fin;
                }
            }
            p => {
                if let Paso::Rama { m, .. } = p {
                    abiertas.push((m, b.pasos.len()));
                }
                b.pasos.push(p);
            }
        }
    }
    b.entradas.retain(|e| match e {
        Entrada::Rellena { h, .. } => usado[*h as usize],
        Entrada::RellenaDe { .. } => true,
    });

    let mut directos = vec![];
    for s in &mut b.salidas {
        if let Salida::Escribe { h, directa, .. } = s
            && b.pasos.iter().any(|p| da(p) == *h && !matches!(p, Paso::Seguido { .. }))
        {
            *directa = true;
            directos.push(*h);
        }
    }
    let salen = salen(&b);
    let ultimo = |h: Hueco| {
        if salen.contains(&h) { usize::MAX } else { b.pasos.iter().rposition(|p| lee(p).contains(&h)).unwrap_or(0) }
    };
    let (mut sitio, mut libres, mut sitios) = (vec![None; b.sitio.len()], vec![], 0u16);
    let mut toma = |libres: &mut Vec<u16>| {
        libres.pop().unwrap_or_else(|| {
            sitios += 1;
            sitios - 1
        })
    };
    for e in &b.entradas {
        let (Entrada::Rellena { h, .. } | Entrada::RellenaDe { h, .. }) = *e;
        sitio[h as usize] = Some(toma(&mut libres));
    }
    let de_entrada: Vec<bool> = sitio.iter().map(Option::is_some).collect();
    for (j, p) in b.pasos.iter().enumerate() {
        let h = da(p);
        if !matches!(p, Paso::Seguido { .. }) && !directos.contains(&h) {
            sitio[h as usize] = Some(toma(&mut libres));
        }
        let mut acaban = lee(p);
        acaban.push(h);
        acaban.sort_unstable();
        acaban.dedup();
        for x in acaban {
            if let Some(s) = sitio[x as usize]
                && !de_entrada[x as usize]
                && ultimo(x) <= j
            {
                libres.push(s);
            }
        }
    }
    b.sitio = sitio;
    b.sitios = sitios as usize;
    Ok(b)
}
