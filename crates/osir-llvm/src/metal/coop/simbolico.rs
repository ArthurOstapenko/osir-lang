//! De dónde sale cada bit de los factores de un producto.
//!
//! El cuerpo de un `fold` de productos se ejecuta con el índice de la columna ya puesto y sin leer nada: un índice es un
//! polinomio módulo 2^64 en la fila de la salida, la columna, el grupo y los valores de fuera, y un valor leído, una lista
//! de bits que dicen de qué lectura vienen. Los desplazamientos, las máscaras y las conversiones mueven esos bits. Así da
//! igual cómo esté escrito el desempaquetado: lo que cuenta es qué bits de memoria forman cada factor.

use super::super::*;
use std::collections::BTreeMap;

/// Átomos propios de los polinomios, además de los nombres de fuera (que no pueden llevar estos caracteres).
pub(super) const T: &str = "\u{1}t";
pub(super) const O: &str = "\u{1}o";
pub(super) const G: &str = "\u{1}g";
/// El lote, si las filas de entrada van por lotes: entonces T es la fila dentro del suyo.
pub(super) const L: &str = "\u{1}l";

/// Los pesos pueden ir en memoria en paneles de 8 o 16 filas. La fila es entonces dos números: su panel, `o / TAM`, y cuál es dentro de
/// él, `o % TAM`.
pub(super) const PANELES: [(u64, &str, &str); 2] = [(8, "\u{1}o/8", "\u{1}o%8"), (16, "\u{1}o/16", "\u{1}o%16")];

/// ¿Es la fila de pesos, su panel o cuál es dentro de él?
pub(super) fn de_pesos(atomo: &str) -> bool {
    atomo.starts_with(O)
}

/// ¿Es un valor que solo depende del lote? L, o un cociente o un resto suyo.
pub(super) fn de_lote(atomo: &str) -> bool {
    atomo.starts_with(L)
}

/// Suma de monomios con coeficientes módulo 2^64: igualdades exactas de `u64<wrap>`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Poli(pub BTreeMap<Vec<String>, u64>);

impl Poli {
    pub fn lit(c: u64) -> Self {
        Poli(if c == 0 { BTreeMap::new() } else { BTreeMap::from([(Vec::new(), c)]) })
    }
    pub fn var(v: &str) -> Self {
        Poli(BTreeMap::from([(vec![v.to_string()], 1)]))
    }
    pub fn mas(&self, o: &Poli) -> Self {
        let mut r = self.0.clone();
        for (m, c) in &o.0 {
            let e = r.entry(m.clone()).or_insert(0);
            *e = e.wrapping_add(*c);
        }
        r.retain(|_, c| *c != 0);
        Poli(r)
    }
    pub fn por(&self, o: &Poli) -> Self {
        let mut r = Poli::default();
        for (a, x) in &self.0 {
            for (b, y) in &o.0 {
                let mut m = [a.as_slice(), b].concat();
                m.sort();
                r = r.mas(&Poli(BTreeMap::from([(m, x.wrapping_mul(*y))])));
            }
        }
        r
    }
    pub fn escala(&self, c: u64) -> Self {
        self.por(&Poli::lit(c))
    }
    /// El término sin variables.
    pub fn fijo(&self) -> u64 {
        self.0.get(&Vec::new()).copied().unwrap_or(0)
    }
    pub fn sin_fijo(&self) -> Self {
        let mut r = self.0.clone();
        r.remove(&Vec::new());
        Poli(r)
    }
    pub fn como_lit(&self) -> Option<u64> {
        self.sin_fijo().0.is_empty().then(|| self.fijo())
    }
    pub fn tiene(&self, atomo: &str) -> bool {
        self.0.keys().any(|m| m.iter().any(|v| v == atomo))
    }
    /// `(c, r)` con `self = c·atomo + r` y ni `c` ni `r` con el átomo.
    pub fn separa(&self, atomo: &str) -> Option<(Poli, Poli)> {
        let (mut c, mut r) = (BTreeMap::new(), BTreeMap::new());
        for (m, k) in &self.0 {
            let mut m = m.clone();
            match m.iter().position(|v| v == atomo) {
                Some(i) => {
                    m.remove(i);
                    if m.iter().any(|v| v == atomo) {
                        return None;
                    }
                    c.insert(m, *k);
                }
                None => {
                    r.insert(m, *k);
                }
            }
        }
        Some((Poli(c), Poli(r)))
    }
    /// ¿Lleva algún átomo que cumpla eso?
    pub fn alguno(&self, es: impl Fn(&str) -> bool) -> bool {
        self.0.keys().flatten().any(|v| es(v))
    }
    /// ¿Lleva algo que cambie de un elemento a otro?
    pub fn cambia(&self) -> bool {
        self.alguno(|v| v.starts_with('\u{1}'))
    }
    /// `self = c·q`, con el mayor `c` posible.
    pub fn parte(&self) -> (u64, Poli) {
        let c = self.0.values().fold(0, |a, b| mcd(a, *b));
        (c, if c == 0 { Poli::default() } else { Poli(self.0.iter().map(|(m, x)| (m.clone(), x / c)).collect()) })
    }
    /// ¿Son múltiplos de 2^s todos los términos menos el fijo?
    fn multiplo(&self, s: u32) -> bool {
        s < 64 && self.sin_fijo().0.values().all(|c| c.trailing_zeros() >= s)
    }
    /// `self >> s`, si solo el término fijo pierde bits. Vale mientras el valor no dé la vuelta.
    fn baja(&self, s: u32) -> Option<Self> {
        self.multiplo(s).then(|| {
            let mut r: BTreeMap<_, _> = self.0.iter().map(|(m, c)| (m.clone(), c >> s)).collect();
            r.retain(|_, c| *c != 0);
            Poli(r)
        })
    }
}

pub(super) fn mcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { mcd(b, a % b) }
}

/// Un bit de un valor: fijo, o el `bit` de la lectura `de`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Bit {
    Cero,
    Uno,
    De { de: u32, bit: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Real {
    F16,
    F32,
}

#[derive(Clone, Debug)]
pub(super) enum Valor {
    /// Un entero de 64 bits.
    Indice(Poli),
    /// Un entero de tantos bits, del más bajo al más alto.
    Bits { b: Vec<Bit>, signo: bool },
    /// El número real con esos bits. Al ensancharlo sigue siendo el mismo número.
    Real { b: Vec<Bit>, de: Real },
    /// Suma de productos.
    Suma(Vec<(Valor, Valor)>),
    /// No se sabe.
    Otro,
}

/// `slice[indice]`, con elementos de `bytes` bytes.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Lee {
    pub slice: String,
    pub indice: Poli,
    pub elem: TypeExpr,
    pub bytes: u64,
}

/// Por orden de nombre: al recorrerlo se numeran los argumentos del núcleo, que tiene que salir igual cada vez.
pub(super) type Entorno = BTreeMap<String, Valor>;

/// Los tipos de fuera del bucle y lo que se va leyendo.
pub(super) struct Simbolico<'a> {
    pub m: &'a Module,
    pub tipos: &'a HashMap<String, TypeExpr>,
    pub lecturas: Vec<Lee>,
    vistas: HashMap<(String, Poli), u32>,
    /// Valores que se han dividido término a término: no pueden dar la vuelta a 2^64.
    pub sin_vuelta: BTreeSet<Poli>,
    /// El índice de la salida es `t·n + o`.
    pub n: Poli,
    /// Cuántas filas de entrada lleva cada lote, y los valores que solo dependen de él: el `i` es `x / y`, o `x % y` si `resto`.
    pub lote: Option<Poli>,
    pub de_lote: Vec<DeLote>,
    /// Dentro de una función llamada, los nombres de fuera no se ven.
    dentro: u32,
    /// Los nodos que no se entienden y pueden atrapar: si el núcleo no los hace, se pierde la trampa.
    pub dudas: Vec<NodeId>,
}

/// Un cociente o un resto de algo que solo depende del lote por algo de fuera.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DeLote {
    pub resto: bool,
    pub x: Poli,
    pub y: Poli,
}

impl DeLote {
    pub fn atomo(i: usize) -> String {
        format!("{L}{i}")
    }
}

/// Los bytes de un elemento que se sabe seguir.
fn bytes_de(t: &TypeExpr) -> Option<u64> {
    match t {
        TypeExpr::Int { width, .. } => int_ancho(*width).map(|w| u64::from(w / 8)),
        TypeExpr::Float { width: FloatWidth::F16, .. } => Some(2),
        TypeExpr::Float { width: FloatWidth::F32, .. } => Some(4),
        _ => None,
    }
}

fn int_ancho(w: IntWidth) -> Option<u32> {
    match w {
        IntWidth::W8 => Some(8),
        IntWidth::W16 => Some(16),
        IntWidth::W32 => Some(32),
        IntWidth::W64 => Some(64),
        _ => None,
    }
}

fn fijo_en_bits(v: u64, ancho: u32) -> Vec<Bit> {
    (0..ancho).map(|i| if v >> i & 1 == 1 { Bit::Uno } else { Bit::Cero }).collect()
}

fn bits_en_fijo(b: &[Bit]) -> Option<u64> {
    b.iter().enumerate().try_fold(0u64, |v, (i, x)| match x {
        Bit::Cero => Some(v),
        Bit::Uno => Some(v | 1 << i),
        Bit::De { .. } => None,
    })
}

impl<'a> Simbolico<'a> {
    pub fn new(m: &'a Module, tipos: &'a HashMap<String, TypeExpr>, n: Poli, lote: Option<Poli>) -> Self {
        Simbolico { m, tipos, lecturas: Vec::new(), vistas: HashMap::new(), sin_vuelta: BTreeSet::new(), n, lote, de_lote: Vec::new(), dentro: 0, dudas: Vec::new() }
    }

    /// La fila de entrada: T, o L·lote + T.
    pub fn fila(&self) -> Poli {
        self.lote.as_ref().map_or(Poli::var(T), |b| Poli::var(L).por(b).mas(&Poli::var(T)))
    }

    pub fn valor(&mut self, e: &Expr, env: &Entorno) -> Valor {
        match e {
            Expr::Var(v) => match env.get(v) {
                Some(x) => x.clone(),
                None if self.dentro == 0 && self.tipos.get(v) == Some(&TypeExpr::u64_wrap()) => Valor::Indice(Poli::var(v)),
                None => Valor::Otro,
            },
            Expr::Lit(Literal::UInt(c), t) => match t {
                None => Valor::Indice(Poli::lit(*c)),
                Some(TypeExpr::Int { width, signed, .. }) => match int_ancho(*width) {
                    Some(64) => Valor::Indice(Poli::lit(*c)),
                    Some(w) => Valor::Bits { b: fijo_en_bits(*c, w), signo: *signed },
                    None => Valor::Otro,
                },
                _ => Valor::Otro,
            },
            Expr::Index(s, i) => self.lee(s, i, env).unwrap_or(Valor::Otro),
            _ => Valor::Otro,
        }
    }

    fn lee(&mut self, s: &Expr, i: &Expr, env: &Entorno) -> Option<Valor> {
        let Expr::Var(s) = s else { return None };
        let Some(TypeExpr::Slice { cap: CapMode::Shr, elem, .. }) = self.tipos.get(s).filter(|_| self.dentro == 0) else { return None };
        let Valor::Indice(p) = self.valor(i, env) else { return None };
        let bytes = bytes_de(elem)?;
        let de = match self.vistas.get(&(s.clone(), p.clone())) {
            Some(d) => *d,
            None => {
                let d = self.lecturas.len() as u32;
                self.vistas.insert((s.clone(), p.clone()), d);
                self.lecturas.push(Lee { slice: s.clone(), indice: p, elem: (**elem).clone(), bytes });
                d
            }
        };
        let b = (0..bytes as u8 * 8).map(|bit| Bit::De { de, bit }).collect();
        Some(match &**elem {
            TypeExpr::Int { signed, .. } => Valor::Bits { b, signo: *signed },
            TypeExpr::Float { width: FloatWidth::F16, .. } => Valor::Real { b, de: Real::F16 },
            _ => Valor::Real { b, de: Real::F32 },
        })
    }

    /// Ejecuta la región con `env` y devuelve lo que da. Un nodo que no se entiende vale [`Valor::Otro`].
    pub fn region(&mut self, r: RegionId, env: &mut Entorno) -> Vec<Valor> {
        let m = self.m;
        for nid in &m.region(r).nodes {
            let nodo = m.node(*nid);
            let (antes, mut atrapa) = (self.dudas.len(), false);
            let vs = match &nodo.kind {
                NodeKind::Const { lit, ty } => vec![self.valor(&Expr::Lit(lit.clone(), Some(ty.clone())), env)],
                NodeKind::Cast { target_ty, value } => {
                    let v = self.valor(value, env);
                    vec![convierte(v, target_ty).unwrap_or(Valor::Otro)]
                }
                NodeKind::PrimOp { name, sem, args } => {
                    let vs: Vec<Valor> = args.iter().map(|a| self.valor(a, env)).collect();
                    vec![self.primitiva(name, sem.as_ref(), &vs).unwrap_or(Valor::Otro)]
                }
                NodeKind::Call { callee, args, .. } if self.dentro < 8 => match m.find_function(callee) {
                    Some(f) if f.params.len() == args.len() => {
                        let mut suyo: Entorno = f.params.iter().zip(args).map(|((p, _), a)| (p.clone(), self.valor(a, env))).collect();
                        self.dentro += 1;
                        let vs = self.region(f.body, &mut suyo);
                        self.dentro -= 1;
                        // Las de la función son de quien la llama.
                        atrapa = self.dudas.len() > antes;
                        self.dudas.truncate(antes);
                        vs
                    }
                    _ => {
                        atrapa = true;
                        Vec::new()
                    }
                },
                _ => Vec::new(),
            };
            let se_entiende = !vs.is_empty() && !vs.iter().any(|v| matches!(v, Valor::Otro));
            if atrapa || (!se_entiende && self.puede_atrapar(&nodo.kind, env)) {
                self.dudas.push(*nid);
            }
            for (i, b) in nodo.bindings.iter().enumerate() {
                env.insert(b.clone(), vs.get(i).cloned().unwrap_or(Valor::Otro));
            }
        }
        terminator_exprs(&m.region(r).term).into_iter().map(|e| self.valor(e, env)).collect()
    }

    /// ¿Puede atrapar un nodo que no se entiende? Las llamadas se miran por dentro.
    fn puede_atrapar(&mut self, k: &NodeKind, env: &Entorno) -> bool {
        let mut fuera = false;
        for_each_expr_in_kind(k, &mut |e| {
            // De una lectura que no se sigue no se comprueba el índice.
            fuera |= matches!(e, Expr::Index(s, i) if self.lee(s, i, env).is_none());
        });
        fuera
            || match k {
                NodeKind::Const { .. } | NodeKind::FieldGet { .. } | NodeKind::SliceLen { .. } | NodeKind::Call { .. } => false,
                NodeKind::Cast { target_ty, .. } => matches!(target_ty, TypeExpr::Int { sem: IntSem::Trap, .. }),
                NodeKind::PrimOp { name, sem, args } => {
                    let entero = name.split_once('.').and_then(|(t, op)| Some((matches!(prefix_type(t)?, TypeExpr::Int { .. }), op)));
                    match entero {
                        // Entre cero atrapa siempre; entre -1, si es el menor.
                        Some((true, "div" | "rem")) => match args.get(1).map(|e| self.valor(e, env)) {
                            Some(Valor::Indice(p)) => p.como_lit().is_none_or(|c| c == 0 || c == u64::MAX),
                            Some(Valor::Bits { b, .. }) => bits_en_fijo(&b).is_none_or(|c| c == 0 || c.count_ones() as usize == b.len()),
                            _ => true,
                        },
                        _ => matches!(sem, Some(OpSem::Int(IntSem::Trap))),
                    }
                }
                _ => true,
            }
    }

    fn primitiva(&mut self, nombre: &str, sem: Option<&OpSem>, a: &[Valor]) -> Option<Valor> {
        let (tipo, op) = nombre.split_once('.')?;
        match prefix_type(tipo)? {
            TypeExpr::Int { signed, width, .. } => {
                let w = int_ancho(width)?;
                let envuelve = matches!(sem, Some(OpSem::Int(IntSem::Wrap)));
                if w == 64 && !signed
                    && let [Valor::Indice(x), Valor::Indice(y)] = a
                {
                    return self.indices(op, envuelve, x, y).map(Valor::Indice);
                }
                enteros(op, envuelve, w, signed, a)
            }
            TypeExpr::Float { width, .. } => {
                // Sin licencia para reordenar, la suma de productos reales no se puede repartir.
                let libre = matches!(sem, Some(OpSem::Float(FloatSem::Approx { .. })));
                match (op, a) {
                    ("from_bits", [v]) => {
                        let (w, de) = match width {
                            FloatWidth::F16 => (16, Real::F16),
                            FloatWidth::F32 => (32, Real::F32),
                            _ => return None,
                        };
                        Some(Valor::Real { b: en_bits(v, w)?, de })
                    }
                    ("mul", [x @ Valor::Real { .. }, y @ Valor::Real { .. }]) if libre => Some(Valor::Suma(vec![(x.clone(), y.clone())])),
                    ("add", [Valor::Suma(x), Valor::Suma(y)]) if libre => Some(Valor::Suma([x.as_slice(), y].concat())),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn indices(&mut self, op: &str, envuelve: bool, x: &Poli, y: &Poli) -> Option<Poli> {
        let c = y.como_lit();
        match op {
            "add" if envuelve => Some(x.mas(y)),
            "sub" if envuelve => Some(x.mas(&y.escala(u64::MAX))),
            "mul" if envuelve => Some(x.por(y)),
            "shl" if envuelve => Some(x.escala(1u64.checked_shl(u32::try_from(c?).ok()?)?)),
            "shr" => {
                let s = u32::try_from(c?).ok()?;
                panel(x, 1u64.checked_shl(s)?).map(|(p, _)| p).or_else(|| self.divide(x, s))
            }
            "and" => {
                let (x, m) = if c.is_some() { (x, c?) } else { (y, x.como_lit()?) };
                if let Some(v) = x.como_lit() {
                    return Some(Poli::lit(v & m));
                }
                let s = m.checked_add(1).filter(|s| s.is_power_of_two())?.trailing_zeros();
                panel(x, 1 << s).map(|(_, f)| f).or_else(|| x.multiplo(s).then(|| Poli::lit(x.fijo() & m)))
            }
            "div" | "rem" => {
                // `e` es t·n + o, con o < n.
                let fila = self.fila();
                if *y == self.n && *x == fila.por(&self.n).mas(&Poli::var(O)) {
                    return Some(if op == "div" { fila } else { Poli::var(O) });
                }
                if self.lote.as_ref() == Some(y) && *x == fila {
                    return Some(Poli::var(if op == "div" { L } else { T }));
                }
                if x.alguno(de_lote) && !x.alguno(|v| v == T || v == G || de_pesos(v)) && !y.cambia() {
                    let d = DeLote { resto: op == "rem", x: x.clone(), y: y.clone() };
                    let i = self.de_lote.iter().position(|o| *o == d).unwrap_or_else(|| {
                        self.de_lote.push(d);
                        self.de_lote.len() - 1
                    });
                    return Some(Poli::var(&DeLote::atomo(i)));
                }
                let d = c.filter(|d| d.is_power_of_two())?;
                if let Some((p, f)) = panel(x, d) {
                    return Some(if op == "div" { p } else { f });
                }
                let s = d.trailing_zeros();
                if op == "div" { self.divide(x, s) } else { x.multiplo(s).then(|| Poli::lit(x.fijo() & (d - 1))) }
            }
            _ => None,
        }
    }

    fn divide(&mut self, x: &Poli, s: u32) -> Option<Poli> {
        let r = x.baja(s)?;
        if x.como_lit().is_none() {
            self.sin_vuelta.insert(x.clone());
        }
        Some(r)
    }
}

/// `o / tam` y `o % tam`, si `x` es la fila de pesos y hay paneles de ese tamaño.
fn panel(x: &Poli, tam: u64) -> Option<(Poli, Poli)> {
    let (_, p, f) = PANELES.iter().find(|p| p.0 == tam).filter(|_| *x == Poli::var(O))?;
    Some((Poli::var(p), Poli::var(f)))
}

/// El valor como `w` bits, si es un entero de ese ancho.
fn en_bits(v: &Valor, w: u32) -> Option<Vec<Bit>> {
    match v {
        Valor::Bits { b, .. } if b.len() == w as usize => Some(b.clone()),
        Valor::Indice(p) if w == 64 => Some(fijo_en_bits(p.como_lit()?, 64)),
        _ => None,
    }
}

fn convierte(v: Valor, a: &TypeExpr) -> Option<Valor> {
    match (v, a) {
        (Valor::Indice(p), TypeExpr::Int { signed, width, sem }) => {
            let w = int_ancho(*width)?;
            // Si no envuelve, solo un número que quepa.
            let cabe = |p: &Poli| p.como_lit().is_some_and(|c| c >> (w - 1) >> u32::from(!*signed) == 0);
            match w {
                _ if *sem != IntSem::Wrap && (w < 64 || *signed) && !cabe(&p) => None,
                64 => Some(Valor::Indice(p)),
                w => Some(Valor::Bits { b: fijo_en_bits(p.como_lit()?, w), signo: *signed }),
            }
        }
        (Valor::Bits { b: antes, signo }, TypeExpr::Int { signed, width, sem }) => {
            let w = int_ancho(*width)? as usize;
            // Los primeros `n` bits del número.
            let hasta = |b: &[Bit], signo: bool, n: usize| -> Option<Vec<Bit>> {
                let relleno = if signo { *b.last()? } else { Bit::Cero };
                Some((0..n).map(|i| b.get(i).copied().unwrap_or(relleno)).collect())
            };
            let b = hasta(&antes, signo, w)?;
            // Sin envolver, solo si es el mismo número: quien no cabe satura o atrapa.
            let todos = w.max(antes.len()) + 1;
            if *sem != IntSem::Wrap && hasta(&antes, signo, todos)? != hasta(&b, *signed, todos)? {
                return None;
            }
            match bits_en_fijo(&b) {
                Some(c) if w == 64 && !*signed => Some(Valor::Indice(Poli::lit(c))),
                _ => Some(Valor::Bits { b, signo: *signed }),
            }
        }
        // Ensanchar un número real no lo cambia.
        (v @ Valor::Real { de: Real::F16, .. }, TypeExpr::Float { width: FloatWidth::F16 | FloatWidth::F32, .. }) => Some(v),
        (v @ Valor::Real { de: Real::F32, .. }, TypeExpr::Float { width: FloatWidth::F32, .. }) => Some(v),
        _ => None,
    }
}

fn enteros(op: &str, envuelve: bool, w: u32, signo: bool, a: &[Valor]) -> Option<Valor> {
    let [x, y] = a else { return None };
    if let ("add", true, Valor::Suma(x), Valor::Suma(y)) = (op, envuelve, x, y) {
        return Some(Valor::Suma([x.as_slice(), y].concat()));
    }
    if matches!(op, "shl" | "shr") {
        let c = match y {
            Valor::Bits { b, .. } => bits_en_fijo(b)?,
            Valor::Indice(p) => p.como_lit()?,
            _ => return None,
        };
        let b = en_bits(x, w)?;
        let (c, w) = (usize::try_from(c).ok()?, w as usize);
        if c >= w || (op == "shl" && !envuelve) {
            return None;
        }
        let b = if op == "shl" {
            [vec![Bit::Cero; c], b[..w - c].to_vec()].concat()
        } else {
            let relleno = if signo { b[w - 1] } else { Bit::Cero };
            [b[c..].to_vec(), vec![relleno; c]].concat()
        };
        return Some(Valor::Bits { b, signo });
    }
    let (x, y) = (en_bits(x, w)?, en_bits(y, w)?);
    let junta = |f: &dyn Fn(Bit, Bit) -> Option<Bit>| -> Option<Valor> {
        Some(Valor::Bits { b: x.iter().zip(&y).map(|(a, b)| f(*a, *b)).collect::<Option<_>>()?, signo })
    };
    let sin_cruce = |a: Bit, b: Bit| match (a, b) {
        (Bit::Cero, z) | (z, Bit::Cero) => Some(z),
        _ => None,
    };
    match op {
        "and" => junta(&|a, b| match (a, b) {
            (Bit::Cero, _) | (_, Bit::Cero) => Some(Bit::Cero),
            (Bit::Uno, z) | (z, Bit::Uno) => Some(z),
            _ => (a == b).then_some(a),
        }),
        "or" => junta(&|a, b| match (a, b) {
            (Bit::Uno, _) | (_, Bit::Uno) => Some(Bit::Uno),
            _ if a == b => Some(a),
            _ => sin_cruce(a, b),
        }),
        "xor" => junta(&sin_cruce),
        // Sin dos unos en el mismo sitio no hay acarreos.
        "add" if envuelve => junta(&sin_cruce),
        "mul" if envuelve && w == 32 => {
            Some(Valor::Suma(vec![(Valor::Bits { b: x.clone(), signo }, Valor::Bits { b: y.clone(), signo })]))
        }
        _ => None,
    }
}
