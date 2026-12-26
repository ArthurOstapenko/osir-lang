//! `osir-eval`: intérprete de referencia de `OSIR-Core`.
//!
//! Es el **oráculo** de las pruebas diferenciales (Gate G3): ejecuta un módulo
//! verificado con la semántica exacta de la especificación, sin optimizar nada:
//!
//! - enteros de 8 a 128 bits con `wrap`/`trap`/`sat` (`spec/numeric-semantics.md` §1);
//! - `f32`/`f64` IEEE 754 con redondeo exacto en cada operación; `min`/`max` son
//!   `minimum`/`maximum` de IEEE 754-2019; las reducciones `reassoc` se evalúan en
//!   orden secuencial, que es una de las evaluaciones permitidas;
//! - conversiones (§2.1), lecturas indexadas con límites (§3.2 de las reglas de tipos),
//!   precondiciones `where len(..)` comprobadas a la entrada;
//! - contratos: `proven` ejecuta `fast`; `claim`/`guarded` evalúan el predicado
//!   completo y ejecutan `fast` o `fallback` enteros.
//!
//! Toda condición que el backend convierte en `llvm.trap` es aquí un [`Trap`].

use osir_core::facts::terminator_exprs;
use osir_core::half::{f16_fma, f16_from_f64, f16_from_int, f16_to_f64};
use osir_core::*;
use std::collections::HashMap;
use std::fmt;

/// Valor observable (entradas y salidas del intérprete).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Unit,
    Token,
    Bool(bool),
    /// Entero: `bits` contiene el valor módulo 2^ancho (sin extensión de signo).
    Int {
        bits: u128,
        signed: bool,
        width: IntWidth,
        sem: IntSem,
    },
    /// `f16` como sus bits IEEE binary16 (Rust no tiene `f16` estable).
    F16(u16),
    F32(f32),
    F64(f64),
    Record(HashMap<String, Value>),
    Slice(Vec<Value>),
}

impl Value {
    pub fn int(v: i128, signed: bool, width: IntWidth, sem: IntSem) -> Value {
        Value::Int {
            bits: (v as u128) & mask(width),
            signed,
            width,
            sem,
        }
    }

    pub fn u64(v: u64) -> Value {
        Value::int(v as i128, false, IntWidth::W64, IntSem::Wrap)
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Value::F64(v) => *v,
            Value::F32(v) => *v as f64,
            Value::F16(h) => f16_to_f64(*h),
            _ => panic!("expected a float, got {self:?}"),
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Value::Bool(v) => *v,
            _ => panic!("expected bool, got {self:?}"),
        }
    }

    pub fn as_u64(&self) -> u64 {
        match self {
            Value::Int { bits, .. } => *bits as u64,
            _ => panic!("expected an integer, got {self:?}"),
        }
    }

    /// Valor matemático de un entero (con signo si su tipo lo tiene).
    pub fn as_i128(&self) -> i128 {
        match self {
            Value::Int {
                bits,
                signed,
                width,
                ..
            } => to_i128(*bits, *signed, *width),
            _ => panic!("expected an integer, got {self:?}"),
        }
    }

    /// Bits del valor para comparaciones exactas (`None` si no es escalar).
    pub fn scalar_bits(&self) -> Option<u128> {
        Some(match self {
            Value::Bool(b) => *b as u128,
            Value::Int { bits, .. } => *bits,
            Value::F16(h) => *h as u128,
            Value::F32(f) => f.to_bits() as u128,
            Value::F64(f) => f.to_bits() as u128,
            _ => return None,
        })
    }
}

mod sistema;

/// Códigos de error del sistema que `io.*` da sin preguntar al sistema (los mismos que
/// `runtime/osir_io.c`).
mod io_errno {
    pub const EIO: i32 = 5;
    pub const EBADF: u32 = 9;
    pub const EINVAL: i32 = 22;
    pub const PATH_MAX: usize = 4096;
    #[cfg(target_os = "macos")]
    pub const EMSGSIZE: i32 = 40;
    #[cfg(not(target_os = "macos"))]
    pub const EMSGSIZE: i32 = 90;
    #[cfg(target_os = "macos")]
    pub const ETIMEDOUT: i32 = 60;
    #[cfg(not(target_os = "macos"))]
    pub const ETIMEDOUT: i32 = 110;
    #[cfg(target_os = "macos")]
    pub const ECONNRESET: i32 = 54;
    #[cfg(not(target_os = "macos"))]
    pub const ECONNRESET: i32 = 104;
    #[cfg(target_os = "macos")]
    pub const EPROTO: i32 = 100;
    #[cfg(not(target_os = "macos"))]
    pub const EPROTO: i32 = 71;
    #[cfg(target_os = "macos")]
    pub const ENAMETOOLONG: u32 = 63;
    #[cfg(not(target_os = "macos"))]
    pub const ENAMETOOLONG: u32 = 36;
}

/// Condición que aborta la ejecución (en nativo, `llvm.trap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    DivByZero,
    IntOverflow,
    ShiftOverflow,
    IndexOutOfBounds,
    /// Conversión no representable en modo `wrap`/`trap` (flotante -> entero) o `trap`.
    InvalidCast,
    /// Precondición `where len(..)` incumplida por el llamador.
    Precondition,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EvalError {
    Trap(Trap),
    /// Construcción que el intérprete no modela (con explicación).
    Unsupported(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Trap(t) => write!(f, "trap: {t:?}"),
            EvalError::Unsupported(m) => write!(f, "unsupported: {m}"),
        }
    }
}

impl From<Trap> for EvalError {
    fn from(t: Trap) -> Self {
        EvalError::Trap(t)
    }
}

type R<T> = Result<T, EvalError>;

fn unsupported<T>(m: impl Into<String>) -> R<T> {
    Err(EvalError::Unsupported(m.into()))
}

#[derive(Debug, Default)]
pub struct EvalTrace {
    pub foreign_calls: Vec<(String, Vec<Value>)>,
    pub guards_taken_fast: usize,
    pub guards_taken_fallback: usize,
}

pub struct EvalResult {
    /// Valores devueltos (los tokens aparecen como [`Value::Token`]).
    pub returns: Vec<Value>,
    /// Contenido final de cada parámetro slice, por nombre.
    pub out_slices: HashMap<String, Vec<Value>>,
    pub trace: EvalTrace,
}

/// Respuesta de una función `foreign` a una llamada (valores no lineales devueltos).
pub type ForeignHandler<'a> = dyn FnMut(&str, &[Value]) -> Vec<Value> + 'a;

/// Aviso de que ha acabado un nodo, o la región entera (ver [`EvalOptions::on_done`]).
pub type DoneHandler<'a> = dyn FnMut(RegionId, Option<NodeId>) + 'a;

#[derive(Default)]
pub struct EvalOptions<'a> {
    /// Todos los `contract<claim|guarded>` ejecutan `fallback` (Propiedad 1).
    pub force_fallback: bool,
    /// Implementación de las funciones `foreign` que devuelven valores.
    pub foreign: Option<Box<ForeignHandler<'a>>>,
    /// Se llama al acabar cada nodo de una región y, sin nodo, al evaluar su `yield` o su
    /// `return`: sirve para saber qué ha llegado a ejecutarse antes de una parada.
    pub on_done: Option<Box<DoneHandler<'a>>>,
}


/// Evalúa una función verificada sobre entradas concretas (atajo sin `foreign`).
pub fn eval_function(
    module: &Module,
    fn_name: &str,
    args: HashMap<String, Value>,
    force_fallback: bool,
) -> R<EvalResult> {
    eval_function_with(
        module,
        fn_name,
        args,
        EvalOptions {
            force_fallback,
            ..Default::default()
        },
    )
}

pub fn eval_function_with(
    module: &Module,
    fn_name: &str,
    args: HashMap<String, Value>,
    opts: EvalOptions<'_>,
) -> R<EvalResult> {
    let f = module
        .find_function(fn_name)
        .ok_or_else(|| EvalError::Unsupported(format!("unknown function `{fn_name}`")))?
        .clone();
    let variant_index = module
        .functions
        .iter()
        .flat_map(|f| {
            osir_core::variant_sites(module, f).into_iter().enumerate().map(|(s, n)| (n.0, (f.name.clone(), s)))
        })
        .collect();
    let mut ev = Ev {
        m: module,
        mem: Vec::new(),
        trace: EvalTrace::default(),
        opts,
        out_window: None,
        cur_node: NodeId(0),
        variant_index,
        files: HashMap::new(),
        pending_writes: HashMap::new(),
        next_write: 0,
        pending_reads: HashMap::new(),
        pending_gathers: HashMap::new(),
        next_read: 0,
        mapped_out: Vec::new(),
        views: Vec::new(),
        listeners: HashMap::new(),
        post_errs: HashMap::new(),
        start: std::time::Instant::now(),
    };
    let mut env: HashMap<String, Val> = HashMap::new();
    let mut slice_ids = Vec::new();
    for (pname, pty) in &f.params {
        let v = args
            .get(pname)
            .cloned()
            .or_else(|| pty.is_linear().then_some(Value::Token))
            .or_else(|| (*pty == TypeExpr::Unit).then_some(Value::Unit))
            .ok_or_else(|| EvalError::Unsupported(format!("missing argument `{pname}`")))?;
        let val = match (pty, v) {
            (TypeExpr::Slice { elem, .. }, Value::Slice(items)) => {
                let id = ev.mem.len();
                ev.mem.push(Buf {
                    elem: (**elem).clone(),
                    data: items,
                    base: 0,
                });
                slice_ids.push((pname.clone(), id));
                Val::Slice(SliceRef { buf: id, off: 0, len: ev.mem[id].data.len() })
            }
            (TypeExpr::Slice { .. }, other) => {
                return unsupported(format!("argument `{pname}` must be a slice, got {other:?}"));
            }
            (t, Value::Token) if t.is_linear() => Val::Tok,
            (t, v) => Val::S(coerce_arg(v, t)?),
        };
        env.insert(pname.clone(), val);
    }
    let returns = ev.call_body(&f, env)?;
    ev.flush_mapped_out(None);
    let out_slices = slice_ids
        .into_iter()
        .map(|(n, id)| (n, ev.mem[id].data.clone()))
        .collect();
    Ok(EvalResult {
        returns: returns.into_iter().map(|v| ev.to_value(v)).collect(),
        out_slices,
        trace: ev.trace,
    })
}

/// Ajusta un escalar de entrada al tipo declarado (p. ej. la semántica entera).
fn coerce_arg(v: Value, t: &TypeExpr) -> R<Value> {
    match (v, t) {
        (Value::Int { bits, .. }, TypeExpr::Int { signed, width, sem }) => Ok(Value::Int {
            bits: bits & mask(*width),
            signed: *signed,
            width: *width,
            sem: *sem,
        }),
        (Value::F64(x), TypeExpr::Float { width: FloatWidth::F32, .. }) => Ok(Value::F32(x as f32)),
        (Value::F64(x), TypeExpr::Float { width: FloatWidth::F16, .. }) => Ok(Value::F16(f16_from_f64(x))),
        (v @ (Value::F16(_) | Value::F32(_) | Value::F64(_) | Value::Bool(_) | Value::Record(_)), _) => Ok(v),
        // `unit` no lleva datos; un `opaque` es un valor que OSIR solo pasa de mano en mano.
        (_, TypeExpr::Unit) => Ok(Value::Unit),
        (v, TypeExpr::Opaque(_)) => Ok(v),
        (v, t) => unsupported(format!("argument {v:?} does not fit type {t:?}")),
    }
}

// ---------------------------------------------------------------------------
// Estado
// ---------------------------------------------------------------------------

struct Buf {
    elem: TypeExpr,
    data: Vec<Value>,
    /// Dónde empieza respecto a una dirección alineada, en bytes (solo importa lo que falta
    /// para 16). `region.view` comprueba con él lo mismo que el código nativo.
    base: u64,
}

/// Una vista de `region.view` sin acabar: su copia, lo que mira, su región y el nombre de su
/// slice.
struct View {
    buf: usize,
    src: SliceRef,
    region: String,
    binding: String,
}

/// Los valores de `data`, uno detrás de otro, como están en memoria.
fn to_bytes(data: &[Value], elem: &TypeExpr) -> Vec<u8> {
    let n = elem.view_bytes().unwrap_or(1) as usize;
    data.iter().flat_map(|v| v.scalar_bits().unwrap_or(0).to_le_bytes().into_iter().take(n)).collect()
}

fn from_bytes(bytes: &[u8], elem: &TypeExpr) -> Vec<Value> {
    let n = elem.view_bytes().unwrap_or(1) as usize;
    let value = |c: &[u8]| {
        let bits = c.iter().rev().fold(0u128, |a, &b| a << 8 | u128::from(b));
        match elem {
            TypeExpr::Float { width: FloatWidth::F16, .. } => Value::F16(bits as u16),
            TypeExpr::Float { width: FloatWidth::F32, .. } => Value::F32(f32::from_bits(bits as u32)),
            TypeExpr::Float { width: FloatWidth::F64, .. } => Value::F64(f64::from_bits(bits as u64)),
            TypeExpr::Int { signed, width, sem } => Value::Int { bits, signed: *signed, width: *width, sem: *sem },
            _ => Value::Unit,
        }
    };
    bytes.chunks_exact(n).map(value).collect()
}

/// Escribe todo, también en un descriptor sin bloqueo.
fn write_fully(f: &mut std::fs::File, fd: i32, mut bytes: &[u8]) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    while !bytes.is_empty() {
        match f.write(bytes) {
            Ok(0) => return Err(Error::from_raw_os_error(io_errno::EIO)),
            Ok(k) => bytes = &bytes[k..],
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => sistema::wait_fd(fd, sistema::POLLOUT),
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Lo que quepa sin esperar. En una tubería o un terminal bloqueantes, si hay sitio lo hay
/// para 512 bytes.
fn write_some(f: &mut std::fs::File, fd: i32, bytes: &[u8]) -> std::io::Result<usize> {
    use std::io::{ErrorKind, Write};
    use std::os::unix::fs::FileTypeExt;
    let mut n = bytes.len();
    let kind = f.metadata()?.file_type();
    if kind.is_fifo() || kind.is_char_device() {
        let mut p = [sistema::PollFd { fd, events: sistema::POLLOUT, revents: 0 }];
        if sistema::poll_fds(&mut p, 0)? == 0 {
            return Ok(0);
        }
        n = n.min(512);
    }
    loop {
        match f.write(&bytes[..n]) {
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(0),
            r => return r,
        }
    }
}

/// Un slice: la vista `[off, off + len)` del buffer `buf` (`region.split` da dos vistas
/// del mismo buffer).
#[derive(Debug, Clone, Copy)]
struct SliceRef {
    buf: usize,
    off: usize,
    len: usize,
}

#[derive(Debug, Clone)]
enum Val {
    S(Value),
    Slice(SliceRef),
    Tok,
}

struct Ev<'m, 'o> {
    m: &'m Module,
    mem: Vec<Buf>,
    trace: EvalTrace,
    opts: EvalOptions<'o>,
    /// Nodo que se está evaluando (para numerar los `variant`).
    cur_node: NodeId,
    /// Función y número de sitio de cada `variant` del módulo ([`osir_core::variant_sites`]).
    variant_index: HashMap<u32, (String, usize)>,
    /// En el cuerpo de un `theta_seq`: su salida y la ventana `[lo, i)` ya escrita en
    /// el segmento, la única parte de la salida que el cuerpo puede leer.
    out_window: Option<(SliceRef, usize, usize)>,
    /// Ficheros abiertos con `io.open`, por su descriptor real.
    files: HashMap<i32, std::fs::File>,
    /// Escrituras de `io.write_start` / `io.pwrite_start` sin esperar: búfer, desplazamiento, bytes y error.
    pending_writes: HashMap<u64, (usize, usize, u64, u32)>,
    next_write: u64,
    /// Lecturas de `io.read_start` sin esperar: búfer, desplazamiento, bytes y error.
    pending_reads: HashMap<u64, (usize, usize, u64, u32)>,
    pending_gathers: HashMap<u64, (usize, usize, u32)>,
    next_read: u64,
    /// Proyecciones mutables de `io.map_out`: (buf_id, fd, off, len).
    mapped_out: Vec<(usize, i32, u64, usize)>,
    views: Vec<View>,
    /// Los descriptores de `io.listen`, que también están en `files`.
    listeners: HashMap<i32, std::net::TcpListener>,
    /// Errores de `io.post` que aún no ha recogido nadie.
    post_errs: HashMap<i32, u32>,
    start: std::time::Instant,
}

type Env = HashMap<String, Val>;

impl<'m> Ev<'m, '_> {
    /// Lleva lo escrito en una vista a la memoria que mira.
    fn sync_view(&mut self, k: usize) {
        let View { buf, src, .. } = self.views[k];
        let bytes = to_bytes(&self.mem[buf].data, &self.mem[buf].elem);
        let back = from_bytes(&bytes, &self.mem[src.buf].elem);
        self.data_mut(src).clone_from_slice(&back);
    }

    /// El fichero `n` como lo ve `io.*`. La entrada y las salidas, sin los búferes de Rust: si
    /// no, `io.poll` no sabría lo que ya se ha leído de más.
    fn file(&mut self, n: i32) -> std::io::Result<&mut std::fs::File> {
        use std::os::fd::AsFd;
        if let std::collections::hash_map::Entry::Vacant(slot) = self.files.entry(n) {
            let fd = match n {
                0 => std::io::stdin().as_fd().try_clone_to_owned()?,
                1 => std::io::stdout().as_fd().try_clone_to_owned()?,
                2 => std::io::stderr().as_fd().try_clone_to_owned()?,
                _ => return Err(std::io::Error::from_raw_os_error(io_errno::EBADF as i32)),
            };
            slot.insert(fd.into());
        }
        Ok(self.files.get_mut(&n).expect("recién puesto"))
    }

    /// `io.allgather` con los bytes ya copiados: los mismos mensajes que `runtime/osir_io.c`, así
    /// que un nodo interpretado y otro compilado se entienden.
    fn allgather(&mut self, fds: &[i32], me: usize, buf: &mut [u8], cuts: &[usize], wait: u64) -> std::io::Result<()> {
        use std::io::{Error, ErrorKind, Read, Write};
        const HEAD: usize = 24;
        if fds.len() > 64 {
            return Err(Error::from_raw_os_error(io_errno::EINVAL));
        }
        let start = std::time::Instant::now();
        let head = |k: usize| {
            let mut h = [0x3172_534f_u32.to_le_bytes(), (fds.len() as u32).to_le_bytes()].concat();
            h.extend([cuts[k] as u64, (cuts[k + 1] - cuts[k]) as u64].iter().flat_map(|x| x.to_le_bytes()));
            h
        };
        // Un trozo vacío no se manda ni se espera.
        let empty = |k: usize| cuts[k] == cuts[k + 1];
        let mine = if empty(me) { Vec::new() } else { [head(me).as_slice(), &buf[cuts[me]..cuts[me + 1]]].concat() };
        let mut sent = vec![0; fds.len()];
        let mut got = vec![Vec::new(); fds.len()];
        loop {
            let mut ask = Vec::new();
            let mut moved = false;
            for (k, &n) in fds.iter().enumerate().filter(|(k, _)| *k != me) {
                let whole = if empty(k) { 0 } else { HEAD + cuts[k + 1] - cuts[k] };
                let f = self.file(n)?;
                let mut events = 0;
                if sent[k] < mine.len() {
                    match f.write(&mine[sent[k]..]) {
                        Ok(m) => (sent[k], moved) = (sent[k] + m, true),
                        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => events |= sistema::POLLOUT,
                        Err(e) if e.kind() == ErrorKind::BrokenPipe => return Err(Error::from_raw_os_error(io_errno::ECONNRESET)),
                        Err(e) => return Err(e),
                    }
                }
                if got[k].len() < whole {
                    let mut part = vec![0; whole - got[k].len()];
                    match f.read(&mut part) {
                        Ok(0) => return Err(Error::from_raw_os_error(io_errno::ECONNRESET)),
                        Ok(m) => {
                            got[k].extend(&part[..m]);
                            moved = true;
                            if got[k].len() >= HEAD && got[k][..HEAD] != head(k) {
                                return Err(Error::from_raw_os_error(io_errno::EPROTO));
                            }
                        }
                        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => events |= sistema::POLLIN,
                        Err(e) => return Err(e),
                    }
                }
                if events != 0 {
                    ask.push(sistema::PollFd { fd: n, events, revents: 0 });
                } else if sent[k] < mine.len() || got[k].len() < whole {
                    moved = true;
                }
            }
            if ask.is_empty() && !moved {
                break;
            }
            let gone = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let left = if wait == u64::MAX { wait } else { wait.saturating_sub(gone) };
            if left == 0 || !moved && sistema::poll_fds(&mut ask, left)? == 0 {
                return Err(Error::from_raw_os_error(io_errno::ETIMEDOUT));
            }
        }
        for (k, g) in got.iter().enumerate().filter(|(k, _)| *k != me && !empty(*k)) {
            buf[cuts[k]..cuts[k + 1]].copy_from_slice(&g[HEAD..]);
        }
        Ok(())
    }

    fn flush_mapped_out(&mut self, only_fd: Option<i32>) {
        use std::io::{Seek, SeekFrom, Write};
        for k in (0..self.views.len()).rev() {
            self.sync_view(k);
        }
        let mut i = 0;
        while i < self.mapped_out.len() {
            let (buf_id, n, off, len) = self.mapped_out[i];
            if only_fd.is_some_and(|f| f != n) {
                i += 1;
                continue;
            }
            if let Some(f) = self.files.get_mut(&n) {
                let bytes: Vec<u8> = self.mem[buf_id].data[..len].iter().map(|v| v.as_u64() as u8).collect();
                let _ = f.seek(SeekFrom::Start(off)).and_then(|_| f.write_all(&bytes));
            }
            if only_fd.is_some() {
                self.mapped_out.remove(i);
            } else {
                i += 1;
            }
        }
    }

    fn to_value(&self, v: Val) -> Value {
        match v {
            Val::S(x) => x,
            Val::Tok => Value::Token,
            Val::Slice(sl) => Value::Slice(self.data(sl).to_vec()),
        }
    }

    /// `io.<op>` con E/S real (spec/io.md). Los códigos de error son los del sistema.
    /// `io.stream`: el mismo anillo que el binario, con el trabajo hecho al llenar cada puesto.
    fn stream(&mut self, names: &[String], args: &[Expr], env: &Env) -> R<Vec<Val>> {
        let (Some(parts), Some(fs)) = (
            osir_core::stream_args(self.m, names, args),
            names.iter().map(|n| self.m.find_function(n)).collect::<Option<Vec<_>>>(),
        ) else {
            return unsupported("`io.stream` with unknown functions".to_string());
        };
        let slots = self.index(&args[0], env)?;
        let split = osir_core::stream_split(names);
        let roles = osir_core::stream_roles(names);
        let bytes = self.index(&args[1], env)?;
        let wide = if split { self.index(&args[2], env)? } else { 0 };
        if slots == 0 || slots > osir_core::STREAM_SLOTS as usize {
            return Err(Trap::IndexOutOfBounds.into());
        }
        // Los argumentos se evalúan una vez.
        let mut given = Vec::new();
        for ((f, own), role) in fs.iter().zip(parts).zip(roles) {
            let mut vals = Vec::new();
            for ((name, ty), a) in f.params[role.sides(split).len()..].iter().zip(own) {
                let v = match self.expr(a, env, Some(ty))? {
                    Val::S(v) => Val::S(coerce_arg(v, ty)?),
                    other => other,
                };
                vals.push((name.clone(), v));
            }
            given.push(vals);
        }
        // Los puestos y, si los hay aparte, sus búferes de salida.
        let ring: Vec<SliceRef> = (0..slots * (1 + usize::from(split)))
            .map(|i| {
                let bytes = if i < slots { bytes } else { wide };
                self.mem.push(Buf {
                    elem: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
                    data: vec![Value::int(0, false, IntWidth::W8, IntSem::Wrap); bytes],
                    base: 0,
                });
                SliceRef { buf: self.mem.len() - 1, off: 0, len: bytes }
            })
            .collect();
        let step = |ev: &mut Self, k: usize, slot: usize| -> R<bool> {
            let f = fs[k];
            let mut cenv: Env = given[k].iter().cloned().collect();
            for ((name, _), side) in f.params.iter().zip(roles[k].sides(split)) {
                cenv.insert(name.clone(), Val::Slice(ring[slot + if side.out { slots } else { 0 }]));
            }
            for (name, _) in &f.params[f.params.len() - roles[k].tokens(split)..] {
                cenv.insert(name.clone(), Val::Tok);
            }
            Ok(match ev.call_body(f, cenv)?.first() {
                Some(Val::S(Value::Bool(go))) => *go,
                _ => true,
            })
        };
        let last = fs.len() - 1;
        let (mut fed, mut drained, mut open) = (0, 0, true);
        loop {
            while open && fed - drained < slots {
                open = step(self, 0, fed % slots)?;
                if open {
                    // Las de en medio: nadie ve la diferencia con hacerlas más tarde.
                    for k in 1..last {
                        step(self, k, fed % slots)?;
                    }
                    fed += 1;
                }
            }
            if fed == drained || !step(self, last, drained % slots)? {
                break;
            }
            drained += 1;
        }
        for r in ring {
            self.mem[r.buf].data = Vec::new();
        }
        let tokens = osir_core::stream_tokens(self.m, names).unwrap_or(0) + 1;
        Ok(vec![Val::Tok; tokens])
    }

    fn io(&mut self, op: IoOp, args: &[Expr], env: &Env) -> R<Vec<Val>> {
        use std::io::Write;
        let fd_of = |v: Value| v.as_i128() as i32;
        let err = |e: u32| Val::S(Value::int(e as i128, false, IntWidth::W32, IntSem::Wrap));
        let fd = |v: i32| Val::S(Value::int(v as i128, true, IntWidth::W32, IntSem::Wrap));
        let os = |e: std::io::Error| e.raw_os_error().unwrap_or(io_errno::EIO) as u32;
        Ok(match op {
            IoOp::Open => {
                let sl = self.slice_id(&args[0], env)?;
                let path: Vec<u8> = self.data(sl).iter().map(|v| v.as_u64() as u8).collect();
                let flags = self.scalar(&args[1], env, None)?.as_u64();
                let r = if path.len() > io_errno::PATH_MAX {
                    Err(io_errno::ENAMETOOLONG)
                } else {
                    use std::os::unix::ffi::OsStrExt;
                    use std::os::unix::fs::OpenOptionsExt;
                    let p = std::path::Path::new(std::ffi::OsStr::from_bytes(&path));
                    match flags {
                        0 | 6 => std::fs::File::open(p).map_err(os),
                        1 | 3 => std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o644).open(p).map_err(os),
                        2 => std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).mode(0o644).open(p).map_err(os),
                        4 | 5 => std::fs::OpenOptions::new().write(true).create_new(true).mode(0o644).open(p).map_err(os),
                        _ => Err(io_errno::EINVAL as u32),
                    }
                };
                match r {
                    Ok(f) => {
                        use std::os::fd::AsRawFd;
                        let n = f.as_raw_fd();
                        self.files.insert(n, f);
                        vec![fd(n), err(0), Val::Tok]
                    }
                    Err(e) => vec![fd(-1), err(e), Val::Tok],
                }
            }
            IoOp::Size => {
                let n = fd_of(self.scalar(&args[0], env, None)?);
                self.flush_mapped_out(Some(n));
                match self.files.get(&n).map(|f| f.metadata()) {
                    Some(Ok(m)) => vec![Val::S(Value::u64(m.len())), err(0), Val::Tok],
                    Some(Err(e)) => vec![Val::S(Value::u64(0)), err(os(e)), Val::Tok],
                    None => vec![Val::S(Value::u64(0)), err(io_errno::EBADF), Val::Tok],
                }
            }
            IoOp::Preallocate => {
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let _len = self.scalar(&args[1], env, None)?.as_u64();
                let e = if self.files.contains_key(&n) { 0 } else { io_errno::EBADF };
                vec![err(e), Val::Tok]
            }
            IoOp::Map | IoOp::MapOut => {
                use std::io::{Read, Seek, SeekFrom};
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let off = self.scalar(&args[1], env, None)?.as_u64();
                let len = self.scalar(&args[2], env, None)?.as_u64();
                let mut bytes = Vec::new();
                let e = match self.files.get_mut(&n) {
                    None => io_errno::EBADF,
                    Some(f) => match f.metadata() {
                        Err(x) => os(x),
                        Ok(m) if op == IoOp::Map && off.checked_add(len).is_none_or(|end| end > m.len()) => io_errno::EINVAL as u32,
                        Ok(m) => {
                            let ok_len = if op == IoOp::MapOut {
                                match off.checked_add(len) {
                                    None => Err(io_errno::EINVAL as u32),
                                    Some(need) if need > m.len() => f.set_len(need).map_err(os),
                                    Some(_) => Ok(()),
                                }
                            } else {
                                Ok(())
                            };
                            match ok_len {
                                Err(e) => e,
                                Ok(()) => {
                                    bytes.resize(len as usize, 0u8);
                                    match f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut bytes)) {
                                        Ok(()) => 0,
                                        Err(x) => {
                                            bytes.clear();
                                            os(x)
                                        }
                                    }
                                }
                            }
                        }
                    },
                };
                if e != 0 {
                    bytes.clear();
                }
                let id = self.mem.len();
                let len_actual = bytes.len();
                self.mem.push(Buf {
                    elem: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
                    data: bytes.into_iter().map(|b| Value::int(b as i128, false, IntWidth::W8, IntSem::Wrap)).collect(),
                    base: off,
                });
                if op == IoOp::MapOut && e == 0 && len_actual > 0 {
                    self.mapped_out.push((id, n, off, len_actual));
                }
                vec![Val::Slice(SliceRef { buf: id, off: 0, len: len_actual }), Val::Tok, err(e), Val::Tok]
            }
            IoOp::Read | IoOp::ReadStart | IoOp::ReadAhead => {
                use std::io::{Read, Seek, SeekFrom};
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let sl = self.slice_id(&args[1], env)?;
                let off = self.scalar(&args[2], env, None)?.as_u64();
                let want = if op != IoOp::Read {
                    let len = self.index(&args[3], env)?;
                    if len > sl.len {
                        return Err(Trap::IndexOutOfBounds.into());
                    }
                    // No speculative consumption in the serial interpreter.
                    if op == IoOp::ReadAhead { 0 } else { len }
                } else {
                    sl.len
                };
                self.flush_mapped_out(Some(n));
                let mut buf = vec![0u8; want];
                let read_loop = |r: &mut dyn Read, buf: &mut [u8]| -> std::io::Result<usize> {
                    let mut done = 0usize;
                    while done < buf.len() {
                        match r.read(&mut buf[done..]) {
                            Ok(0) => break,
                            Ok(k) => done += k,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => sistema::wait_fd(n, sistema::POLLIN),
                            Err(e) => return Err(e),
                        }
                    }
                    Ok(done)
                };
                let r = if want == 0 {
                    Ok(0)
                } else {
                    match self.file(n) {
                        Err(e) => Err(e),
                        // Un terminal, una tubería o un socket no tienen posición.
                        Ok(f) if !f.metadata().is_ok_and(|m| m.is_file()) => read_loop(f, &mut buf),
                        Ok(f) => match f.seek(SeekFrom::Start(off)) {
                            Ok(_) => read_loop(f, &mut buf),
                            Err(e) => Err(e),
                        },
                    }
                };
                let (k, e) = match r {
                    Ok(done) => {
                        let dst = self.data_mut(sl);
                        for (i, &b) in buf[..done].iter().enumerate() {
                            dst[i] = Value::int(b as i128, false, IntWidth::W8, IntSem::Wrap);
                        }
                        (done as u64, 0)
                    }
                    Err(e) => (0, os(e)),
                };
                if op != IoOp::Read {
                    self.next_read += 1;
                    let h = self.next_read;
                    self.pending_reads.insert(h, (sl.buf, sl.off, k, e));
                    vec![Val::S(Value::u64(h)), Val::Tok, Val::Tok]
                } else {
                    vec![Val::S(Value::u64(k)), err(e), Val::Tok, Val::Tok]
                }
            }
            IoOp::Stream => return unsupported("`io.stream` outside a node".to_string()),
            IoOp::ReadAt => {
                use std::os::unix::fs::FileExt;
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let whole = self.slice_id(&args[1], env)?;
                let (at, len) = (self.index(&args[2], env)?, self.index(&args[3], env)?);
                if at > whole.len || len > whole.len - at {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let off = self.scalar(&args[4], env, None)?.as_u64();
                let mut bytes = vec![0u8; len];
                let mut done = 0;
                let r = self.file(n).and_then(|f| {
                    while done < len {
                        match f.read_at(&mut bytes[done..], off.wrapping_add(done as u64)) {
                            Ok(0) => break,
                            Ok(k) => done += k,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                            Err(e) => return Err(e),
                        }
                    }
                    Ok(())
                });
                let e = r.err().map_or(0, os);
                let got = from_bytes(&bytes[..done], &TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap });
                self.data_mut(SliceRef { off: whole.off + at, len: done, ..whole }).clone_from_slice(&got);
                vec![Val::S(Value::u64(done as u64)), err(e), Val::Tok, Val::Tok]
            }
            IoOp::ReadWait => {
                let h = self.scalar(&args[0], env, None)?.as_u64();
                let sl = self.slice_id(&args[1], env)?;
                match self.pending_reads.remove(&h) {
                    Some((b, off, k, e)) if b == sl.buf && off == sl.off => {
                        vec![Val::S(Value::u64(k)), err(e), Val::Tok, Val::Tok]
                    }
                    _ => return Err(Trap::Precondition.into()),
                }
            }
            IoOp::Write | IoOp::WriteStart | IoOp::PwriteStart => {
                use std::io::{Seek, SeekFrom};
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let sl = self.slice_id(&args[1], env)?;
                let mut bytes: Vec<u8> = self.data(sl).iter().map(|v| v.as_u64() as u8).collect();
                let pwrite_off = if op == IoOp::PwriteStart {
                    let off = self.scalar(&args[2], env, None)?.as_u64();
                    let len = self.index(&args[3], env)?;
                    if len > bytes.len() {
                        return Err(Trap::IndexOutOfBounds.into());
                    }
                    bytes.truncate(len);
                    Some(off)
                } else if op == IoOp::WriteStart {
                    let len = self.index(&args[2], env)?;
                    if len > bytes.len() {
                        return Err(Trap::IndexOutOfBounds.into());
                    }
                    bytes.truncate(len);
                    None
                } else {
                    None
                };
                // As in write_all and write_start, an empty ordered write
                // does not access the descriptor, even for an invalid fd.
                let r = if bytes.is_empty() && pwrite_off.is_none() {
                    Ok(())
                } else {
                    match n {
                        1 => std::io::stdout().write_all(&bytes).and_then(|_| std::io::stdout().flush()),
                        2 => std::io::stderr().write_all(&bytes),
                        _ => match self.files.get_mut(&n) {
                            Some(f) => {
                                if let Some(off) = pwrite_off {
                                    f.seek(SeekFrom::Start(off)).and_then(|_| f.write_all(&bytes))
                                } else {
                                    write_fully(f, n, &bytes)
                                }
                            }
                            None => Err(std::io::Error::from_raw_os_error(io_errno::EBADF as i32)),
                        },
                    }
                };
                let (k, e) = match r {
                    Ok(()) => (bytes.len() as u64, 0),
                    Err(e) => (0, os(e)),
                };
                if op == IoOp::WriteStart || op == IoOp::PwriteStart {
                    // El intérprete escribe al encargar y guarda el resultado
                    // para `io.write_wait`.
                    self.next_write += 1;
                    let h = self.next_write;
                    self.pending_writes.insert(h, (sl.buf, sl.off, k, e));
                    vec![Val::S(Value::u64(h)), Val::Tok, Val::Tok]
                } else {
                    vec![Val::S(Value::u64(k)), err(e), Val::Tok, Val::Tok]
                }
            }
            IoOp::WriteWait => {
                let h = self.scalar(&args[0], env, None)?.as_u64();
                let sl = self.slice_id(&args[1], env)?;
                match self.pending_writes.remove(&h) {
                    Some((b, off, k, e)) if b == sl.buf && off == sl.off => {
                        vec![Val::S(Value::u64(k)), err(e), Val::Tok, Val::Tok]
                    }
                    // Otro búfer, o una escritura ya esperada: como en nativo, atrapa.
                    _ => return Err(Trap::Precondition.into()),
                }
            }
            // Escribe ya, como `io.write_start`. El error sale en la llamada siguiente, que es
            // cuando lo da el código nativo.
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome => {
                use std::io::{ErrorKind, Read};
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let whole = self.slice_id(&args[1], env)?;
                let (at, len) = (self.index(&args[2], env)?, self.index(&args[3], env)?);
                if at > whole.len || len > whole.len - at {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let sl = SliceRef { off: whole.off + at, len, ..whole };
                let mut bytes: Vec<u8> = self.data(sl).iter().map(|v| v.as_u64() as u8).collect();
                let old = if op == IoOp::Post { self.post_errs.remove(&n).unwrap_or(0) } else { 0 };
                let r = if op == IoOp::Post && old == 0 && len > 1 << 20 {
                    Err(std::io::Error::from_raw_os_error(io_errno::EMSGSIZE))
                } else if len == 0 || old != 0 {
                    Ok(0)
                } else if op == IoOp::ReadSome {
                    self.file(n).and_then(|f| loop {
                        match f.read(&mut bytes) {
                            Err(e) if e.kind() == ErrorKind::Interrupted => {}
                            Err(e) if e.kind() == ErrorKind::WouldBlock => sistema::wait_fd(n, sistema::POLLIN),
                            r => break r,
                        }
                    })
                } else if op == IoOp::Post {
                    if let Err(e) = self.file(n).and_then(|f| write_fully(f, n, &bytes)) {
                        self.post_errs.insert(n, os(e));
                    }
                    Ok(len)
                } else {
                    self.file(n).and_then(|f| write_some(f, n, &bytes))
                };
                let (k, e) = match r {
                    Ok(k) => (k, old),
                    Err(e) => (0, os(e)),
                };
                if op == IoOp::ReadSome {
                    let got = from_bytes(&bytes[..k], &TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap });
                    self.data_mut(sl)[..k].clone_from_slice(&got);
                }
                vec![Val::S(Value::u64(k as u64)), err(e), Val::Tok, Val::Tok]
            }
            IoOp::Flush => {
                let n = fd_of(self.scalar(&args[0], env, None)?);
                vec![err(self.post_errs.remove(&n).unwrap_or(0)), Val::Tok]
            }
            IoOp::Poll => {
                let sl = self.slice_id(&args[0], env)?;
                let n = self.index(&args[1], env)?;
                let wait = self.scalar(&args[2], env, None)?.as_u64();
                if n > sl.len {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let entries = self.data(sl)[..n].iter().map(Value::as_u64);
                let mut fds: Vec<_> =
                    entries.map(|v| sistema::PollFd { fd: v as i32, events: (v >> 32) as i16, revents: 0 }).collect();
                let (k, e) = match sistema::poll_fds(&mut fds, wait) {
                    Ok(k) => (k, 0),
                    Err(e) => (0, os(e)),
                };
                if e == 0 {
                    for (v, f) in self.data_mut(sl).iter_mut().zip(&fds) {
                        *v = Value::u64(v.as_u64() & 0xffff_ffff_ffff | u64::from(f.revents as u16) << 48);
                    }
                }
                vec![Val::S(Value::u64(k as u64)), err(e), Val::Tok, Val::Tok]
            }
            IoOp::Listen => {
                use std::os::fd::{AsRawFd, OwnedFd};
                let addr = self.scalar(&args[0], env, None)?.as_u64() as u32;
                let port = self.scalar(&args[1], env, None)?.as_u64();
                let r = u16::try_from(port).map_err(|_| io_errno::EINVAL as u32).and_then(|port| {
                    let l = std::net::TcpListener::bind((std::net::Ipv4Addr::from(addr), port)).map_err(os)?;
                    l.set_nonblocking(true).map_err(os)?;
                    let port = l.local_addr().map_err(os)?.port();
                    Ok((OwnedFd::from(l.try_clone().map_err(os)?), l, port))
                });
                match r {
                    Ok((f, l, port)) => {
                        let n = f.as_raw_fd();
                        self.files.insert(n, f.into());
                        self.listeners.insert(n, l);
                        vec![fd(n), err(u32::from(port)), err(0), Val::Tok]
                    }
                    Err(e) => vec![fd(-1), err(0), err(e), Val::Tok],
                }
            }
            IoOp::Accept => {
                use std::io::ErrorKind;
                use std::os::fd::{AsRawFd, OwnedFd};
                let n = fd_of(self.scalar(&args[0], env, None)?);
                let r = match self.listeners.get(&n) {
                    None => Err(std::io::Error::from_raw_os_error(io_errno::EBADF as i32)),
                    Some(l) => loop {
                        match l.accept() {
                            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::ConnectionAborted) => {}
                            r => break r,
                        }
                    },
                };
                match r.and_then(|(c, _)| c.set_nonblocking(true).map(|()| c)) {
                    Ok(c) => {
                        let _ = c.set_nodelay(true);
                        let k = c.as_raw_fd();
                        self.files.insert(k, OwnedFd::from(c).into());
                        vec![fd(k), err(0), Val::Tok]
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => vec![fd(-1), err(0), Val::Tok],
                    Err(e) => vec![fd(-1), err(os(e)), Val::Tok],
                }
            }
            IoOp::Connect => {
                use std::io::ErrorKind;
                use std::os::fd::{AsRawFd, OwnedFd};
                let addr = self.scalar(&args[0], env, None)?.as_u64() as u32;
                let port = self.scalar(&args[1], env, None)?.as_u64();
                let wait = self.scalar(&args[2], env, None)?.as_u64();
                let r = u16::try_from(port).ok().filter(|&p| p != 0).ok_or(io_errno::EINVAL as u32).and_then(|port| {
                    let at = (std::net::Ipv4Addr::from(addr), port);
                    let c = match wait {
                        u64::MAX => std::net::TcpStream::connect(at),
                        w => std::net::TcpStream::connect_timeout(&at.into(), std::time::Duration::from_nanos(w.max(1))),
                    };
                    let c = c.map_err(|e| if e.kind() == ErrorKind::TimedOut { io_errno::ETIMEDOUT as u32 } else { os(e) })?;
                    c.set_nonblocking(true).map_err(os)?;
                    let _ = c.set_nodelay(true);
                    Ok(c)
                });
                match r {
                    Ok(c) => {
                        let k = c.as_raw_fd();
                        self.files.insert(k, OwnedFd::from(c).into());
                        vec![fd(k), err(0), Val::Tok]
                    }
                    Err(e) => vec![fd(-1), err(e), Val::Tok],
                }
            }
            // El intérprete la hace entera al encargarla.
            IoOp::Allgather | IoOp::AllgatherStart => {
                let peers = self.slice_id(&args[0], env)?;
                let me = self.index(&args[1], env)?;
                let sl = self.slice_id(&args[2], env)?;
                let cuts = self.slice_id(&args[3], env)?;
                let wait = self.scalar(&args[4], env, None)?.as_u64();
                let fds: Vec<i32> = self.data(peers).iter().map(|v| fd_of(v.clone())).collect();
                let cuts: Vec<usize> =
                    self.data(cuts).iter().take(fds.len() + 1).map(|v| usize::try_from(v.as_u64()).unwrap_or(usize::MAX)).collect();
                if me >= fds.len() || cuts.len() <= fds.len() || !cuts.is_sorted() || cuts[fds.len()] > sl.len {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let elem = self.mem[sl.buf].elem.clone();
                let size = elem.view_bytes().unwrap_or(1) as usize;
                let mut bytes = to_bytes(self.data(sl), &elem);
                let cuts: Vec<usize> = cuts.iter().map(|c| c * size).collect();
                let e = match self.allgather(&fds, me, &mut bytes, &cuts, wait) {
                    Ok(()) => 0,
                    Err(e) => os(e),
                };
                let got = from_bytes(&bytes, &elem);
                self.data_mut(sl).clone_from_slice(&got);
                if op == IoOp::Allgather {
                    vec![err(e), Val::Tok, Val::Tok]
                } else {
                    self.next_read += 1;
                    let h = self.next_read;
                    self.pending_gathers.insert(h, (sl.buf, sl.off, e));
                    vec![Val::S(Value::u64(h)), Val::Tok, Val::Tok]
                }
            }
            IoOp::AllgatherWait => {
                let h = self.scalar(&args[0], env, None)?.as_u64();
                let sl = self.slice_id(&args[1], env)?;
                match self.pending_gathers.remove(&h) {
                    Some((b, off, e)) if b == sl.buf && off == sl.off => vec![err(e), Val::Tok, Val::Tok],
                    _ => return Err(Trap::Precondition.into()),
                }
            }
            IoOp::Clock => vec![Val::S(Value::u64(self.start.elapsed().as_nanos() as u64)), Val::Tok],
            IoOp::Close => {
                let n = fd_of(self.scalar(&args[0], env, None)?);
                self.flush_mapped_out(Some(n));
                self.listeners.remove(&n);
                self.post_errs.remove(&n);
                // 0, 1 y 2 no se cierran (como en el runtime nativo).
                let e = if n < 3 || self.files.remove(&n).is_some() { 0 } else { io_errno::EBADF };
                vec![err(e), Val::Tok]
            }
        })
    }

    fn data(&self, sl: SliceRef) -> &[Value] {
        &self.mem[sl.buf].data[sl.off..sl.off + sl.len]
    }

    fn data_mut(&mut self, sl: SliceRef) -> &mut [Value] {
        &mut self.mem[sl.buf].data[sl.off..sl.off + sl.len]
    }

    /// Precondiciones `where len(..)` y cuerpo de una función.
    fn call_body(&mut self, f: &FnDecl, env: Env) -> R<Vec<Val>> {
        for wc in &f.where_clauses {
            if let WhereClause::Nonzero(n) | WhereClause::Index { index: n, .. } = wc {
                let Some(Val::S(Value::Int { bits, .. })) = env.get(n) else { return Err(Trap::Precondition.into()) };
                let valid = match wc {
                    WhereClause::Index { slice, .. } => matches!(env.get(slice), Some(Val::Slice(s)) if *bits < s.len as u128),
                    _ => *bits != 0,
                };
                if !valid { return Err(Trap::Precondition.into()); }
                continue;
            }
            let WhereClause::LenCmp { left, op, right } = wc else {
                continue;
            };
            let len = |n: &str| match env.get(n) {
                Some(Val::Slice(sl)) => Ok(sl.len as u128),
                _ => unsupported(format!("`where` names unknown slice `{n}`")),
            };
            let l = len(left)?;
            let r = match right {
                LenExpr::LenOf(n) => len(n)?,
                LenExpr::Const(c) => *c as u128,
            };
            let ok = match op {
                CmpOp::Eq => l == r,
                CmpOp::Ne => l != r,
                CmpOp::Lt => l < r,
                CmpOp::Le => l <= r,
                CmpOp::Gt => l > r,
                CmpOp::Ge => l >= r,
            };
            if !ok {
                return Err(Trap::Precondition.into());
            }
        }
        let mut env = env;
        self.region(f.body, &mut env)
    }

    fn region(&mut self, rid: RegionId, env: &mut Env) -> R<Vec<Val>> {
        let reg = self.m.region(rid);
        for &nid in &reg.nodes {
            let node = self.m.node(nid);
            self.cur_node = nid;
            let vals = self.node(&node.kind, env)?;
            if vals.len() < node.bindings.len() {
                return unsupported(format!(
                    "node binds {} values but produced {}",
                    node.bindings.len(),
                    vals.len()
                ));
            }
            for (b, v) in node.bindings.iter().zip(vals) {
                env.insert(b.clone(), v);
            }
            if let Some(done) = &mut self.opts.on_done {
                done(rid, Some(nid));
            }
        }
        let vals = terminator_exprs(&reg.term)
            .into_iter()
            .map(|e| self.expr(e, env, None))
            .collect::<R<_>>()?;
        if let Some(done) = &mut self.opts.on_done {
            done(rid, None);
        }
        Ok(vals)
    }

    /// Ejecuta una subregión con un entorno hijo (sus nombres no escapan).
    fn subregion(&mut self, rid: RegionId, env: &Env, extra: &[(&str, Val)]) -> R<Vec<Val>> {
        let mut child = env.clone();
        for (k, v) in extra {
            child.insert((*k).to_string(), v.clone());
        }
        self.region(rid, &mut child)
    }

    // -----------------------------------------------------------------------
    // Expresiones
    // -----------------------------------------------------------------------

    fn expr(&mut self, e: &Expr, env: &Env, hint: Option<&TypeExpr>) -> R<Val> {
        match e {
            Expr::Var(n) => env
                .get(n)
                .cloned()
                .ok_or_else(|| EvalError::Unsupported(format!("unbound value `{n}`"))),
            Expr::Lit(lit, ann) => Ok(Val::S(lit_value(lit, ann.as_ref(), hint)?)),
            Expr::Index(base, idx) => {
                let sl = self.slice_id(base, env)?;
                let i = self.index(idx, env)?;
                // La salida del `theta_seq` que se está ejecutando: solo lo ya escrito.
                if let Some((w, lo, cur)) = self.out_window
                    && (w.buf, w.off) == (sl.buf, sl.off)
                    && !(lo..cur).contains(&i)
                {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let v = self.data(sl).get(i).cloned().ok_or(Trap::IndexOutOfBounds)?;
                Ok(Val::S(v))
            }
            Expr::Field(..) if !env.contains_key("env") && osir_core::env_query(e).is_some() => {
                let q = osir_core::env_query(e).unwrap_or(0);
                Ok(Val::S(Value::int(variants::machine_env(q) as i128, false, IntWidth::W64, IntSem::Wrap)))
            }
            Expr::Field(base, field) => match self.expr(base, env, None)? {
                Val::S(Value::Record(map)) => map
                    .get(field)
                    .cloned()
                    .map(Val::S)
                    .ok_or_else(|| EvalError::Unsupported(format!("missing field `{field}`"))),
                other => unsupported(format!("field access on {other:?}")),
            },
        }
    }

    fn scalar(&mut self, e: &Expr, env: &Env, hint: Option<&TypeExpr>) -> R<Value> {
        match self.expr(e, env, hint)? {
            Val::S(v) => Ok(v),
            other => unsupported(format!("expected a scalar, got {other:?}")),
        }
    }

    /// Dos operandos: un literal sin tipo adopta el tipo del otro.
    fn pair(&mut self, l: &Expr, r: &Expr, env: &Env, hint: Option<&TypeExpr>) -> R<(Value, Value)> {
        let untyped = |e: &Expr| matches!(e, Expr::Lit(_, None));
        if untyped(l) && !untyped(r) {
            let b = self.scalar(r, env, hint)?;
            let a = self.scalar(l, env, Some(&type_of(&b)))?;
            Ok((a, b))
        } else {
            let a = self.scalar(l, env, hint)?;
            let b = self.scalar(r, env, Some(&type_of(&a)))?;
            Ok((a, b))
        }
    }

    fn slice_id(&mut self, e: &Expr, env: &Env) -> R<SliceRef> {
        match self.expr(e, env, None)? {
            Val::Slice(sl) => Ok(sl),
            other => unsupported(format!("expected a slice, got {other:?}")),
        }
    }

    /// Índice como `usize`: un valor negativo o mayor que cualquier longitud atrapa.
    fn index(&mut self, e: &Expr, env: &Env) -> R<usize> {
        let v = self.scalar(e, env, Some(&TypeExpr::u64_wrap()))?;
        let i = v.as_i128();
        if i < 0 || i > usize::MAX as i128 {
            return Err(Trap::IndexOutOfBounds.into());
        }
        Ok(i as usize)
    }

    // -----------------------------------------------------------------------
    // Nodos
    // -----------------------------------------------------------------------

    fn node(&mut self, kind: &'m NodeKind, env: &mut Env) -> R<Vec<Val>> {
        Ok(match kind {
            NodeKind::Const { lit, ty } => vec![Val::S(lit_value(lit, Some(ty), None)?)],
            NodeKind::SliceLen { slice } => {
                let sl = self.slice_id(slice, env)?;
                vec![Val::S(Value::u64(sl.len as u64))]
            }
            NodeKind::SliceSub { slice, at, len } => {
                let sl = self.slice_id(slice, env)?;
                let (k, n) = (self.index(at, env)?, self.index(len, env)?);
                if k > sl.len || n > sl.len - k {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                vec![Val::Slice(SliceRef { off: sl.off + k, len: n, ..sl })]
            }
            NodeKind::FieldGet { base, field } => {
                vec![self.expr(&Expr::Field(Box::new(base.clone()), field.clone()), env, None)?]
            }
            NodeKind::PrimOp { name, sem, args } => {
                vec![Val::S(self.primop(name, sem.as_ref(), args, env)?)]
            }
            NodeKind::Cast { target_ty, value } => {
                let v = self.scalar(value, env, Some(target_ty))?;
                vec![Val::S(cast(&v, target_ty)?)]
            }
            NodeKind::Load { slice, index, .. } => {
                let sl = self.slice_id(slice, env)?;
                let i = self.index(index, env)?;
                let v = self.data(sl).get(i).cloned().ok_or(Trap::IndexOutOfBounds)?;
                vec![Val::S(v), Val::Tok]
            }
            NodeKind::Store {
                slice,
                index,
                value,
                ..
            } => {
                let sl = self.slice_id(slice, env)?;
                let i = self.index(index, env)?;
                let elem = self.mem[sl.buf].elem.clone();
                let v = self.scalar(value, env, Some(&elem))?;
                self.write(sl, i, v)?;
                vec![Val::Tok]
            }
            NodeKind::RegionAlloc { len, elem_ty, .. } => {
                let n = self.index(len, env)?;
                let zero = zero_of(self.m, elem_ty)?;
                let id = self.mem.len();
                self.mem.push(Buf {
                    elem: elem_ty.clone(),
                    data: vec![zero; n],
                    base: 0,
                });
                vec![Val::Slice(SliceRef { buf: id, off: 0, len: n }), Val::Tok]
            }
            NodeKind::RegionEscape { .. } => vec![Val::Tok],
            NodeKind::RegionSplit { slice, at, .. } => {
                let sl = self.slice_id(slice, env)?;
                let k = self.index(at, env)?;
                if k > sl.len {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let a = SliceRef { len: k, ..sl };
                let b = SliceRef { off: sl.off + k, len: sl.len - k, ..sl };
                vec![Val::Slice(a), Val::Slice(b), Val::Tok, Val::Tok]
            }
            // El mismo buffer, ya de solo lectura.
            NodeKind::RegionFreeze { slice, .. } => vec![Val::Slice(self.slice_id(slice, env)?), Val::Tok],
            NodeKind::RegionJoin { .. } => vec![Val::Tok],
            // Una copia con el otro tipo, que vuelve a su sitio al acabar la vista: mientras
            // tanto nadie más tiene el token de la región.
            NodeKind::RegionBytes { data, .. } => {
                let elem = TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap };
                let (buf, len) = (self.mem.len(), data.len());
                self.mem.push(Buf { data: from_bytes(data, &elem), elem, base: 0 });
                vec![Val::Slice(SliceRef { buf, off: 0, len }), Val::Tok]
            }
            NodeKind::RegionView { slice, view, elem_ty, .. } => {
                let sl = self.slice_id(slice, env)?;
                let src = &self.mem[sl.buf];
                let (Some(from), Some(to)) = (src.elem.view_bytes(), elem_ty.view_bytes()) else {
                    return unsupported("`region.view` of this type");
                };
                let base = src.base + sl.off as u64 * from;
                if to > from && !(base.is_multiple_of(to) && (sl.len as u64 * from).is_multiple_of(to)) {
                    return Err(Trap::Precondition.into());
                }
                let data = from_bytes(&to_bytes(self.data(sl), &src.elem), elem_ty);
                let (buf, len) = (self.mem.len(), data.len());
                self.mem.push(Buf { elem: elem_ty.clone(), data, base });
                let binding = self.m.node(self.cur_node).bindings.first().cloned().unwrap_or_default();
                self.views.push(View { buf, src: sl, region: view.clone(), binding });
                vec![Val::Slice(SliceRef { buf, off: 0, len }), Val::Tok]
            }
            NodeKind::RegionUnview { view, .. } => {
                // La de este ámbito: quien llama puede tener otra con el mismo nombre.
                let mine = |v: &View| {
                    v.region == *view && matches!(env.get(&v.binding), Some(Val::Slice(s)) if s.buf == v.buf)
                };
                let Some(k) = self.views.iter().rposition(mine) else {
                    return unsupported("`region.unview` outside the scope of its view");
                };
                self.sync_view(k);
                self.views.remove(k);
                vec![Val::Tok]
            }
            // El intérprete es secuencial: cada operación atómica se hace entera, en orden.
            NodeKind::AtomicRmw { op, slice, index, value, .. } => {
                let sl = self.slice_id(slice, env)?;
                let i = self.index(index, env)?;
                let elem = self.mem[sl.buf].elem.clone();
                let x = self.scalar(value, env, Some(&elem))?;
                let old = self.data(sl).get(i).cloned().ok_or(Trap::IndexOutOfBounds)?;
                let new = match op {
                    AtomicOp::Add => reduce(ReduceOp::Add, &elem, &old, &x)?,
                    AtomicOp::Min => reduce(ReduceOp::Min, &elem, &old, &x)?,
                    AtomicOp::Max => reduce(ReduceOp::Max, &elem, &old, &x)?,
                    AtomicOp::Xchg => x,
                };
                self.write(sl, i, new)?;
                vec![Val::S(old), Val::Tok]
            }
            NodeKind::AtomicCas { slice, index, expected, new, .. } => {
                let sl = self.slice_id(slice, env)?;
                let i = self.index(index, env)?;
                let elem = self.mem[sl.buf].elem.clone();
                let e = self.scalar(expected, env, Some(&elem))?;
                let n = self.scalar(new, env, Some(&elem))?;
                let old = self.data(sl).get(i).cloned().ok_or(Trap::IndexOutOfBounds)?;
                if same_int_bits(&old, &e) {
                    self.write(sl, i, n)?;
                }
                vec![Val::S(old), Val::Tok]
            }
            NodeKind::Gamma {
                cond,
                then_region,
                else_region,
            } => {
                let c = self.scalar(cond, env, Some(&TypeExpr::Bool))?.as_bool();
                let r = if c { *then_region } else { *else_region };
                self.subregion(r, env, &[])?
            }
            NodeKind::Variant { arms, otherwise, once } => {
                let (f, site) = self
                    .variant_index
                    .get(&self.cur_node.0)
                    .cloned()
                    .ok_or_else(|| EvalError::Unsupported("`variant` without a site".into()))?;
                let n = arms.len();
                let pick = match variants::forced(&f, site).filter(|&r| r <= n) {
                    Some(r) => r,
                    None => match variants::chosen(&f, site).filter(|&r| *once && r <= n) {
                        Some(r) => r,
                        None => {
                            let mut r = n;
                            for (i, (c, _)) in arms.iter().enumerate() {
                                if self.boolean(c, env)? {
                                    r = i;
                                    break;
                                }
                            }
                            r
                        }
                    },
                };
                variants::set_chosen(&f, site, pick);
                let rid = if pick < n { arms[pick].1 } else { *otherwise };
                self.subregion(rid, env, &[])?
            }
            NodeKind::Alt { branches, select, .. } => {
                // La regla elige en orden: la primera condición que se cumple.
                let mut pick = 0;
                if let Some(sel) = select {
                    pick = sel.default;
                    for (c, i) in &sel.arms {
                        if self.boolean(c, env)? {
                            pick = *i;
                            break;
                        }
                    }
                }
                let r = *branches
                    .get(pick)
                    .ok_or_else(|| EvalError::Unsupported("`alt` branch out of range".into()))?;
                self.subregion(r, env, &[])?
            }
            NodeKind::Contract {
                tag,
                pred,
                fast,
                fallback,
                ..
            } => {
                let take_fast = match tag {
                    EpistemicTag::Proven => true,
                    _ if self.opts.force_fallback => false,
                    _ => self.pred(pred, env)?,
                };
                if take_fast {
                    self.trace.guards_taken_fast += 1;
                    self.subregion(*fast, env, &[])?
                } else {
                    self.trace.guards_taken_fallback += 1;
                    self.subregion(*fallback, env, &[])?
                }
            }
            NodeKind::ParMap {
                in_slice,
                out_slice,
                idx_var,
                elem_var,
                body,
                ..
            } => {
                let (inp, out) = (self.slice_id(in_slice, env)?, self.slice_id(out_slice, env)?);
                for i in 0..inp.len {
                    let x = self.data(inp)[i].clone();
                    let ys = self.subregion(
                        *body,
                        env,
                        &[(idx_var, Val::S(Value::u64(i as u64))), (elem_var, Val::S(x))],
                    )?;
                    self.write(out, i, first_scalar(&ys)?)?;
                }
                vec![Val::Tok, Val::Tok]
            }
            NodeKind::ParCompact {
                in_slice,
                out_slice,
                idx_var,
                elem_var,
                body,
                ..
            } => {
                // Primero todos los cuerpos: si lo marcado no cabe, atrapa sin escribir.
                let (inp, out) = (self.slice_id(in_slice, env)?, self.slice_id(out_slice, env)?);
                let mut kept = Vec::new();
                for i in 0..inp.len {
                    let x = self.data(inp)[i].clone();
                    let ys = self.subregion(
                        *body,
                        env,
                        &[(idx_var, Val::S(Value::u64(i as u64))), (elem_var, Val::S(x))],
                    )?;
                    let ys = scalars(&ys)?;
                    let [Value::Bool(keep), v] = ys.as_slice() else {
                        return unsupported("par_compact body must yield (keep: bool, value)");
                    };
                    if *keep {
                        kept.push(v.clone());
                    }
                }
                if kept.len() > out.len {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let n = kept.len();
                for (k, v) in kept.into_iter().enumerate() {
                    self.write(out, k, v)?;
                }
                vec![Val::S(Value::u64(n as u64)), Val::Tok, Val::Tok]
            }
            NodeKind::ParMapReduce {
                op,
                acc_ty,
                in_slice,
                out_slice,
                init,
                idx_var,
                elem_var,
                body,
                ..
            } => {
                let (inp, out) = (self.slice_id(in_slice, env)?, self.slice_id(out_slice, env)?);
                let mut acc = self.scalar(init, env, Some(acc_ty))?;
                for i in 0..inp.len {
                    let x = self.data(inp)[i].clone();
                    let ys = self.subregion(
                        *body,
                        env,
                        &[(idx_var, Val::S(Value::u64(i as u64))), (elem_var, Val::S(x))],
                    )?;
                    let ys = scalars(&ys)?;
                    let [w, c] = ys.as_slice() else {
                        return unsupported("par_map_reduce body must yield 2 values");
                    };
                    self.write(out, i, w.clone())?;
                    acc = reduce(*op, acc_ty, &acc, c)?;
                }
                vec![Val::S(acc), Val::Tok, Val::Tok]
            }
            NodeKind::ThetaSeq {
                in_slice,
                out_slice,
                spans,
                segment,
                inits,
                idx_var,
                acc_vars,
                elem_var,
                body,
                ..
            } => {
                let (inp, out) = (self.slice_id(in_slice, env)?, self.slice_id(out_slice, env)?);
                // Con segmentos, `init` se evalúa con `%j` = número de segmento.
                let seg = match segment {
                    Some((l, j)) => {
                        let l = self.scalar(l, env, Some(&TypeExpr::u64_wrap()))?.as_i128() as u64;
                        if l == 0 && inp.len > 0 {
                            return Err(Trap::DivByZero.into());
                        }
                        Some((l.max(1) as usize, j.as_str()))
                    }
                    None => None,
                };
                let mut seg_env = env.clone();
                if let Some((_, j)) = seg {
                    seg_env.insert(j.to_string(), Val::S(Value::u64(0)));
                }
                // Un acumulador puede ser un token de estado (`st<R>`): el cuerpo hace
                // `load`/`store` en `R` y devuelve el token siguiente.
                let mut accs = inits.iter().map(|e| self.expr(e, &seg_env, None)).collect::<Result<Vec<_>, _>>()?;
                if let Some(src) = spans {
                    let src = self.slice_id(src, env)?;
                    let accs = self.theta_spans(*body, env, (inp, out, src), seg, inits, (idx_var, acc_vars, elem_var), accs)?;
                    let mut r: Vec<Val> = accs;
                    r.extend([Val::Tok, Val::Tok]);
                    return Ok(r);
                }
                for i in 0..inp.len {
                    if let Some((l, j)) = seg
                        && i % l == 0
                    {
                        seg_env.insert(j.to_string(), Val::S(Value::u64((i / l) as u64)));
                        accs = inits.iter().map(|e| self.expr(e, &seg_env, None)).collect::<Result<Vec<_>, _>>()?;
                    }
                    let x = self.data(inp)[i].clone();
                    let mut binds: Vec<(&str, Val)> = vec![(idx_var.as_str(), Val::S(Value::u64(i as u64)))];
                    if let Some((l, j)) = seg {
                        binds.push((j, Val::S(Value::u64((i / l) as u64))));
                    }
                    binds.extend(acc_vars.iter().zip(&accs).map(|(v, a)| (v.as_str(), a.clone())));
                    binds.push((elem_var.as_str(), Val::S(x)));
                    let lo = seg.map_or(0, |(l, _)| i / l * l);
                    let outer = self.out_window.replace((out, lo, i));
                    let ys = self.subregion(*body, env, &binds);
                    self.out_window = outer;
                    let ys = ys?;
                    let (Some(Val::S(w)), true) = (ys.first(), ys.len() == 1 + accs.len()) else {
                        return unsupported("theta_seq body must yield the written value and one value per accumulator");
                    };
                    self.write(out, i, w.clone())?;
                    accs = ys[1..].to_vec();
                }
                let mut r: Vec<Val> = accs;
                r.extend([Val::Tok, Val::Tok]);
                r
            }
            NodeKind::ParFor {
                out_slice,
                idx_var,
                body,
                ..
            } => {
                let out = self.slice_id(out_slice, env)?;
                for i in 0..out.len {
                    let ys =
                        self.subregion(*body, env, &[(idx_var, Val::S(Value::u64(i as u64)))])?;
                    self.write(out, i, first_scalar(&ys)?)?;
                }
                vec![Val::Tok]
            }
            NodeKind::ParBlocks { count, outs, idx_var, body } => {
                let n = self.index(count, env)?;
                let ys = outs
                    .iter()
                    .map(|o| {
                        let (y, w) = (self.slice_id(&o.slice, env)?, self.index(&o.size, env)?);
                        if n.checked_mul(w).is_none_or(|all| all > y.len) {
                            return Err(Trap::IndexOutOfBounds.into());
                        }
                        Ok((y, w))
                    })
                    .collect::<R<Vec<_>>>()?;
                for b in 0..n {
                    let mut binds: Vec<(&str, Val)> = vec![(idx_var.as_str(), Val::S(Value::u64(b as u64)))];
                    for (o, (y, w)) in outs.iter().zip(&ys) {
                        binds.push((&o.slice_var, Val::Slice(SliceRef { off: y.off + b * w, len: *w, ..*y })));
                        binds.push((&o.state_var, Val::Tok));
                    }
                    self.subregion(*body, env, &binds)?;
                }
                vec![Val::Tok; outs.len()]
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                let m = self.scalar(max, env, Some(&TypeExpr::u64_wrap()))?.as_i128() as u64;
                let mut accs = inits.iter().map(|e| self.expr(e, env, None)).collect::<Result<Vec<_>, _>>()?;
                for k in 0..m {
                    let mut binds: Vec<(&str, Val)> = vec![(idx_var.as_str(), Val::S(Value::u64(k)))];
                    binds.extend(acc_vars.iter().zip(&accs).map(|(v, a)| (v.as_str(), a.clone())));
                    let ys = self.subregion(*body, env, &binds)?;
                    let (Some(Val::S(c)), true) = (ys.first(), ys.len() == 1 + accs.len()) else {
                        return unsupported("theta_while body must yield `continue` and one value per accumulator");
                    };
                    let go = c.as_bool();
                    accs = ys[1..].to_vec();
                    if !go {
                        break;
                    }
                }
                accs
            }
            NodeKind::Fold {
                op,
                acc_ty,
                start,
                end,
                init,
                idx_var,
                body,
                lend,
            } => {
                let e = self.scalar(end, env, Some(&TypeExpr::u64_wrap()))?;
                let s = self.scalar(start, env, Some(&type_of(&e)))?;
                let mut acc = self.scalar(init, env, Some(acc_ty))?;
                let (Value::Int { signed, width, sem, .. }, lo, hi) = (e.clone(), s.as_i128(), e.as_i128())
                else {
                    return unsupported("`fold` bounds must be integers");
                };
                let mut d = lo;
                while d < hi {
                    let iv = Value::int(d, signed, width, sem);
                    let ys = self.subregion(*body, env, &[(idx_var, Val::S(iv))])?;
                    acc = reduce(*op, acc_ty, &acc, &first_scalar(&ys)?)?;
                    d += 1;
                }
                let mut r = vec![Val::S(acc)];
                r.extend(lend.iter().map(|_| Val::Tok));
                r
            }
            // Intrínsecos de la spec §6. El intérprete suma en orden y sin FMA; el
            // backend puede reasociar. Con capacidad insuficiente no se escribe nada,
            // igual que la función nativa.
            NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                let q = self.slice_id(&args[0], env)?;
                let db = self.slice_id(&args[1], env)?;
                let out = self.slice_id(&args[2], env)?;
                let dim = self.index(&args[3], env)?;
                let rows = self.index(&args[4], env)?;
                let fits = rows.checked_mul(dim).is_some_and(|n| {
                    q.len >= dim && db.len >= n && out.len >= rows
                });
                if fits {
                    for i in 0..rows {
                        let mut sum = 0.0f32;
                        for j in 0..dim {
                            sum += self.data(q)[j].as_f64() as f32 * self.data(db)[i * dim + j].as_f64() as f32;
                        }
                        self.write(out, i, Value::F32(sum))?;
                    }
                }
                vec![Val::Tok; 3]
            }
            NodeKind::Call { callee, args, .. } if callee == RELU_F32 => {
                let buf = self.slice_id(&args[0], env)?;
                for x in self.data_mut(buf).iter_mut() {
                    if x.as_f64() < 0.0 {
                        *x = Value::F32(0.0);
                    }
                }
                vec![Val::Tok]
            }
            NodeKind::Call { callee, args, lend, .. } => {
                let f = self
                    .m
                    .find_function(callee)
                    .ok_or_else(|| EvalError::Unsupported(format!("unknown function `{callee}`")))?;
                let mut cenv = Env::new();
                for ((pname, pty), a) in f.params.iter().zip(args) {
                    let v = match self.expr(a, env, Some(pty))? {
                        Val::S(v) => Val::S(coerce_arg(v, pty)?),
                        other => other,
                    };
                    cenv.insert(pname.clone(), v);
                }
                let mut r = self.call_body(f, cenv)?;
                r.extend(lend.iter().map(|_| Val::Tok));
                r
            }
            NodeKind::Io { op: IoOp::Stream, regions, args } => self.stream(regions, args, env)?,
            NodeKind::Io { op, args, .. } => self.io(*op, args, env)?,
            // Un aviso para contar: queda en la traza. De un slice, su largo.
            NodeKind::ForeignCall { callee, args, .. } if callee == osir_core::COUNT => {
                let mut vs = Vec::new();
                for a in args {
                    match self.expr(a, env, None)? {
                        Val::S(v) => vs.push(v),
                        Val::Slice(sl) => vs.push(Value::u64(self.data(sl).len() as u64)),
                        Val::Tok => {}
                    }
                }
                if vs.len() == args.len() {
                    self.trace.foreign_calls.push((callee.clone(), vs));
                }
                vec![]
            }
            NodeKind::ForeignCall { callee, args, lend, .. } => {
                let decl = self
                    .m
                    .find_foreign(callee)
                    .ok_or_else(|| EvalError::Unsupported(format!("unknown foreign `{callee}`")))?;
                let mut vs = Vec::new();
                // Un slice llega al manejador como copia de su contenido (las escrituras
                // del código externo en un slice `mut` no se modelan).
                for ((_, pty), a) in decl.params.iter().zip(args) {
                    match self.expr(a, env, Some(pty))? {
                        Val::S(v) => vs.push(v),
                        Val::Slice(sl) => vs.push(Value::Slice(self.data(sl).to_vec())),
                        Val::Tok => {}
                    }
                }
                self.trace.foreign_calls.push((callee.clone(), vs.clone()));
                let n_vals = decl.returns.iter().filter(|t| !t.is_linear()).count();
                let mut rets = if n_vals == 0 {
                    Vec::new()
                } else {
                    match self.opts.foreign.as_mut() {
                        Some(h) => h(callee, &vs),
                        None => {
                            return unsupported(format!(
                                "foreign `{callee}` returns values but no handler was given"
                            ));
                        }
                    }
                }
                .into_iter();
                decl.returns
                    .iter()
                    .map(|t| {
                        if t.is_linear() {
                            Ok(Val::Tok)
                        } else {
                            rets.next().map(Val::S).ok_or_else(|| {
                                EvalError::Unsupported(format!("handler for `{callee}` returned too few values"))
                            })
                        }
                    })
                    .chain(lend.iter().map(|_| Ok(Val::Tok)))
                    .collect::<R<Vec<_>>>()?
            }
        })
    }

    /// `theta_seq` con `spans = src` (spec/type-and-effect-rules.md, regla 8): cada
    /// vuelta copia `src[p..p+c]` y `m` elementos de lo ya escrito a distancia `d`, y
    /// la siguiente empieza en `i + c + m`. Comprueba el tramo antes de escribir.
    #[allow(clippy::too_many_arguments)]
    fn theta_spans(
        &mut self,
        body: RegionId,
        env: &Env,
        (inp, out, src): (SliceRef, SliceRef, SliceRef),
        seg: Option<(usize, &str)>,
        inits: &[Expr],
        (idx_var, acc_vars, elem_var): (&String, &[String], &String),
        mut accs: Vec<Val>,
    ) -> R<Vec<Val>> {
        let n = inp.len;
        let l = seg.map_or(n.max(1), |(l, _)| l);
        let mut seg_env = env.clone();
        let mut lo = 0;
        while lo < n {
            let fin = (lo + l).min(n);
            if let Some((_, j)) = seg {
                seg_env.insert(j.to_string(), Val::S(Value::u64((lo / l) as u64)));
                accs = inits.iter().map(|e| self.expr(e, &seg_env, None)).collect::<Result<Vec<_>, _>>()?;
            }
            let mut i = lo;
            while i < fin {
                let x = self.data(inp)[i].clone();
                let mut binds: Vec<(&str, Val)> = vec![(idx_var.as_str(), Val::S(Value::u64(i as u64)))];
                if let Some((_, j)) = seg {
                    binds.push((j, Val::S(Value::u64((lo / l) as u64))));
                }
                binds.extend(acc_vars.iter().zip(&accs).map(|(v, a)| (v.as_str(), a.clone())));
                binds.push((elem_var.as_str(), Val::S(x)));
                let outer = self.out_window.replace((out, lo, i));
                let ys = self.subregion(body, env, &binds);
                self.out_window = outer;
                let ys = ys?;
                if ys.len() != 4 + accs.len() {
                    return unsupported("theta_seq with spans must yield copy_at, copy_len, back_dist, back_len and one value per accumulator");
                }
                let mut q = [0u128; 4];
                for (k, v) in ys[..4].iter().enumerate() {
                    let Val::S(v) = v else { return unsupported("span fields must be scalars") };
                    q[k] = v.as_i128() as u128;
                }
                let [p, c, d, m] = q;
                let room = (fin - i) as u128;
                let ok = c + m != 0
                    && c <= room
                    && m <= room - c
                    && p <= src.len as u128
                    && c <= src.len as u128 - p
                    && (m == 0 || (d >= 1 && d <= (i - lo) as u128 + c));
                if !ok {
                    return Err(Trap::IndexOutOfBounds.into());
                }
                let (p, c, d, m) = (p as usize, c as usize, d as usize, m as usize);
                for t in 0..c {
                    let v = self.data(src)[p + t].clone();
                    self.write(out, i + t, v)?;
                }
                for t in 0..m {
                    let v = self.data(out)[i + c + t - d].clone();
                    self.write(out, i + c + t, v)?;
                }
                i += c + m;
                accs = ys[4..].to_vec();
            }
            lo = fin;
        }
        Ok(accs)
    }

    fn write(&mut self, sl: SliceRef, i: usize, v: Value) -> R<()> {
        let slot = self.data_mut(sl).get_mut(i).ok_or(Trap::IndexOutOfBounds)?;
        *slot = v;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Primitivas
    // -----------------------------------------------------------------------

    fn primop(&mut self, name: &str, sem: Option<&OpSem>, args: &[Expr], env: &Env) -> R<Value> {
        if name == "select" {
            let [c, a, b] = args else {
                return unsupported("`select` takes 3 operands");
            };
            let c = self.scalar(c, env, Some(&TypeExpr::Bool))?.as_bool();
            let (a, b) = self.pair(a, b, env, None)?;
            return Ok(if c { a } else { b });
        }
        if let Some((prefix, op @ ("from_bits" | "to_bits"))) = name.split_once('.')
            && let Some(TypeExpr::Float { width, .. }) = prefix_type(prefix)
        {
            let [a] = args else {
                return unsupported(format!("`{name}` takes 1 operand"));
            };
            let iw = match width {
                FloatWidth::F16 => IntWidth::W16,
                FloatWidth::F32 => IntWidth::W32,
                FloatWidth::F64 => IntWidth::W64,
            };
            if op == "from_bits" {
                let uint = TypeExpr::Int { signed: false, width: iw, sem: IntSem::Wrap };
                let x = self.scalar(a, env, Some(&uint))?.as_i128() as u128;
                return Ok(match width {
                    FloatWidth::F16 => Value::F16(x as u16),
                    FloatWidth::F32 => Value::F32(f32::from_bits(x as u32)),
                    FloatWidth::F64 => Value::F64(f64::from_bits(x as u64)),
                });
            }
            let float = TypeExpr::Float { width, sem: FloatSem::Ieee754 };
            let bits = match self.scalar(a, env, Some(&float))? {
                Value::F16(h) => h as u128,
                Value::F32(x) => x.to_bits() as u128,
                Value::F64(x) => x.to_bits() as u128,
                other => return unsupported(format!("`{name}` of {other:?}")),
            };
            let isem = match sem {
                Some(OpSem::Int(s)) => *s,
                _ => IntSem::Wrap,
            };
            return Ok(Value::Int { bits, signed: false, width: iw, sem: isem });
        }
        let (prefix, op) = name
            .split_once('.')
            .ok_or_else(|| EvalError::Unsupported(format!("unknown primitive `{name}`")))?;
        let scalar = prefix_type(prefix)
            .ok_or_else(|| EvalError::Unsupported(format!("unknown primitive `{name}`")))?;
        let vs: Vec<Value> = if args.len() == 2 {
            let (a, b) = self.pair(&args[0], &args[1], env, Some(&scalar))?;
            vec![a, b]
        } else {
            args.iter()
                .map(|a| self.scalar(a, env, Some(&scalar)))
                .collect::<R<_>>()?
        };
        match scalar {
            TypeExpr::Float { width, .. } => float_op(op, width, &vs),
            TypeExpr::Int { signed, width, .. } => {
                let isem = match sem {
                    Some(OpSem::Int(s)) => *s,
                    _ => vs
                        .iter()
                        .find_map(|v| match v {
                            Value::Int { sem, .. } => Some(*sem),
                            _ => None,
                        })
                        .unwrap_or(IntSem::Wrap),
                };
                int_op(op, signed, width, isem, &vs)
            }
            TypeExpr::Bool => {
                let b: Vec<bool> = vs.iter().map(Value::as_bool).collect();
                Ok(Value::Bool(match (op, b.as_slice()) {
                    ("not", [x]) => !x,
                    ("and", [x, y]) => *x && *y,
                    ("or", [x, y]) => *x || *y,
                    ("xor" | "ne", [x, y]) => x != y,
                    ("eq", [x, y]) => x == y,
                    _ => return unsupported(format!("unknown primitive `{name}`")),
                }))
            }
            _ => unsupported(format!("unknown primitive `{name}`")),
        }
    }

    // -----------------------------------------------------------------------
    // Predicados
    // -----------------------------------------------------------------------

    fn pred(&mut self, p: &PredExpr, env: &Env) -> R<bool> {
        match p {
            PredExpr::Bool(b) => self.boolean(b, env),
            PredExpr::ForAll {
                var,
                start,
                end,
                body,
            } => {
                let e = self.scalar(end, env, Some(&TypeExpr::u64_wrap()))?;
                let s = self.scalar(start, env, Some(&type_of(&e)))?;
                let mut local = env.clone();
                for i in s.as_i128()..e.as_i128() {
                    local.insert(var.clone(), Val::S(Value::u64(i as u64)));
                    if !self.boolean(body, &local)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    fn boolean(&mut self, b: &BoolExpr, env: &Env) -> R<bool> {
        match b {
            // Cortocircuito: el operando derecho puede leer memoria válida solo si el
            // izquierdo se cumple (o no), como en el backend.
            BoolExpr::And(l, r) => Ok(self.boolean(l, env)? && self.boolean(r, env)?),
            BoolExpr::Or(l, r) => Ok(self.boolean(l, env)? || self.boolean(r, env)?),
            BoolExpr::Not(x) => Ok(!self.boolean(x, env)?),
            BoolExpr::Cmp { left, op, right } => {
                let (a, c) = self.pair(left, right, env, None)?;
                let opn = match op {
                    CmpOp::Eq => "eq",
                    CmpOp::Ne => "ne",
                    CmpOp::Lt => "lt",
                    CmpOp::Le => "le",
                    CmpOp::Gt => "gt",
                    CmpOp::Ge => "ge",
                };
                let v = match type_of(&a) {
                    TypeExpr::Float { width, .. } => float_op(opn, width, &[a, c])?,
                    TypeExpr::Int { signed, width, sem } => int_op(opn, signed, width, sem, &[a, c])?,
                    TypeExpr::Bool => Value::Bool(match op {
                        CmpOp::Eq => a == c,
                        CmpOp::Ne => a != c,
                        _ => return unsupported("ordering comparison on bool"),
                    }),
                    t => return unsupported(format!("comparison on {t:?}")),
                };
                Ok(v.as_bool())
            }
            BoolExpr::Prim { name, args } => Ok(self.primop(name, None, args, env)?.as_bool()),
        }
    }
}

fn first_scalar(ys: &[Val]) -> R<Value> {
    scalars(ys)?
        .into_iter()
        .next()
        .ok_or_else(|| EvalError::Unsupported("body yields no value".into()))
}

fn scalars(ys: &[Val]) -> R<Vec<Value>> {
    ys.iter()
        .filter(|v| !matches!(v, Val::Tok))
        .map(|v| match v {
            Val::S(x) => Ok(x.clone()),
            other => unsupported(format!("expected a scalar, got {other:?}")),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Semántica numérica
// ---------------------------------------------------------------------------

fn bits_of(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    }
}

fn mask(w: IntWidth) -> u128 {
    let n = bits_of(w);
    if n == 128 { u128::MAX } else { (1u128 << n) - 1 }
}

fn to_i128(bits: u128, signed: bool, w: IntWidth) -> i128 {
    let n = bits_of(w);
    if signed && n < 128 && bits >> (n - 1) & 1 == 1 {
        (bits as i128) - (1i128 << n)
    } else {
        bits as i128
    }
}

/// Rango matemático del tipo como `(min, max)`; `u128::MAX` no cabe en `i128`, así
/// que para `u128` se usa aritmética sin signo aparte.
fn range(signed: bool, w: IntWidth) -> (i128, i128) {
    let n = bits_of(w);
    match (signed, n) {
        (true, 128) => (i128::MIN, i128::MAX),
        (true, _) => (-(1i128 << (n - 1)), (1i128 << (n - 1)) - 1),
        (false, 128) => (0, i128::MAX),
        (false, _) => (0, (1i128 << n) - 1),
    }
}

/// Resultado de una operación entera dado su valor matemático exacto (`None` si el
/// valor matemático no cabe ni en `i128`: siempre fuera de rango).
fn int_result(exact: Option<i128>, wrapped: u128, signed: bool, w: IntWidth, sem: IntSem, sat_hint: i128) -> R<Value> {
    let (lo, hi) = range(signed, w);
    let fits = exact.is_some_and(|v| v >= lo && v <= hi) && !(w == IntWidth::W128 && !signed && exact.is_none());
    if fits {
        return Ok(Value::int(exact.unwrap(), signed, w, sem));
    }
    match sem {
        IntSem::Wrap => Ok(Value::Int {
            bits: wrapped & mask(w),
            signed,
            width: w,
            sem,
        }),
        IntSem::Trap => Err(Trap::IntOverflow.into()),
        IntSem::Sat => {
            let v = if sat_hint < 0 { lo } else { hi };
            if !signed && w == IntWidth::W128 && sat_hint >= 0 {
                return Ok(Value::Int {
                    bits: u128::MAX,
                    signed,
                    width: w,
                    sem,
                });
            }
            Ok(Value::int(v, signed, w, sem))
        }
    }
}

fn int_op(op: &str, signed: bool, w: IntWidth, sem: IntSem, vs: &[Value]) -> R<Value> {
    let n = bits_of(w);
    let raw: Vec<u128> = vs
        .iter()
        .map(|v| match v {
            Value::Int { bits, .. } => Ok(*bits & mask(w)),
            other => unsupported(format!("integer operand expected, got {other:?}")),
        })
        .collect::<R<_>>()?;
    let math: Vec<i128> = raw.iter().map(|b| to_i128(*b, signed, w)).collect();
    // u128 no cabe en i128: sus operaciones se hacen sin signo con detección directa.
    let u128_mode = !signed && n == 128;
    let cmp = |o: std::cmp::Ordering| -> Value {
        Value::Bool(match op {
            "eq" => o.is_eq(),
            "ne" => !o.is_eq(),
            "lt" => o.is_lt(),
            "le" => o.is_le(),
            "gt" => o.is_gt(),
            _ => o.is_ge(),
        })
    };
    match (op, raw.as_slice()) {
        ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => Ok(if u128_mode {
            cmp(a.cmp(b))
        } else {
            cmp(math[0].cmp(&math[1]))
        }),
        ("and" | "or" | "xor", [a, b]) => {
            let r = match op {
                "and" => a & b,
                "or" => a | b,
                _ => a ^ b,
            };
            Ok(Value::Int { bits: r & mask(w), signed, width: w, sem })
        }
        ("not", [a]) => Ok(Value::Int { bits: !a & mask(w), signed, width: w, sem }),
        // Cuentan bits del complemento a dos en el ancho del tipo; con 0, `clz` y `ctz`
        // dan el ancho. El resultado (como mucho 128) cabe en cualquier entero.
        ("popcount" | "clz" | "ctz", [a]) => {
            let x = a & mask(w);
            let nbits = bits_of(w);
            let n = match op {
                "popcount" => x.count_ones(),
                "clz" => x.leading_zeros() - (128 - nbits),
                _ if x == 0 => nbits,
                _ => x.trailing_zeros(),
            };
            Ok(Value::Int { bits: n as u128, signed, width: w, sem })
        }
        ("min" | "max", [a, b]) => {
            let pick_a = if u128_mode {
                (a <= b) == (op == "min")
            } else {
                (math[0] <= math[1]) == (op == "min")
            };
            let pick_a = if !u128_mode && math[0] == math[1] { true } else { pick_a };
            Ok(Value::Int { bits: if pick_a { *a } else { *b }, signed, width: w, sem })
        }
        ("add" | "sub" | "mul", [a, b]) => {
            let wrapped = match op {
                "add" => a.wrapping_add(*b),
                "sub" => a.wrapping_sub(*b),
                _ => a.wrapping_mul(*b),
            };
            if u128_mode {
                let (exact_ok, neg) = match op {
                    "add" => (a.checked_add(*b).is_some(), false),
                    "sub" => (a >= b, a < b),
                    _ => (a.checked_mul(*b).is_some(), false),
                };
                if exact_ok {
                    return Ok(Value::Int { bits: wrapped, signed, width: w, sem });
                }
                return match sem {
                    IntSem::Wrap => Ok(Value::Int { bits: wrapped, signed, width: w, sem }),
                    IntSem::Trap => Err(Trap::IntOverflow.into()),
                    IntSem::Sat => Ok(Value::Int {
                        bits: if neg { 0 } else { u128::MAX },
                        signed,
                        width: w,
                        sem,
                    }),
                };
            }
            let (x, y) = (math[0], math[1]);
            let exact = match op {
                "add" => x.checked_add(y),
                "sub" => x.checked_sub(y),
                _ => x.checked_mul(y),
            };
            // Signo del resultado matemático (para saturar aunque no quepa en i128).
            let sign = match (op, exact) {
                (_, Some(v)) => v,
                ("add", None) => x,
                ("sub", None) => x,
                (_, None) => if (x < 0) != (y < 0) { -1 } else { 1 },
            };
            int_result(exact, wrapped, signed, w, sem, sign)
        }
        ("div" | "rem", [a, b]) => {
            if *b == 0 {
                return Err(Trap::DivByZero.into());
            }
            if u128_mode || !signed {
                let r = if op == "div" { a / b } else { a % b };
                return Ok(Value::Int { bits: r, signed, width: w, sem });
            }
            let (x, y) = (math[0], math[1]);
            let (lo, hi) = range(signed, w);
            if x == lo && y == -1 {
                // MIN / -1: `wrap`/`trap` atrapan, `sat` da MAX; `rem` da 0.
                return match (op, sem) {
                    ("rem", _) => Ok(Value::int(0, signed, w, sem)),
                    (_, IntSem::Sat) => Ok(Value::int(hi, signed, w, sem)),
                    _ => Err(Trap::IntOverflow.into()),
                };
            }
            let r = if op == "div" { x / y } else { x % y };
            Ok(Value::int(r, signed, w, sem))
        }
        ("shl" | "shr", [a, b]) => {
            let k = match sem {
                IntSem::Wrap => (*b % n as u128) as u32,
                IntSem::Trap => {
                    // La cantidad es un valor del mismo tipo: negativa o >= N atrapa.
                    if math[1] < 0 || *b >= n as u128 {
                        return Err(Trap::ShiftOverflow.into());
                    }
                    *b as u32
                }
                IntSem::Sat => return unsupported("shifts with `sat` semantics are not defined"),
            };
            let r = match (op, signed) {
                ("shl", _) => a << k,
                (_, false) => a >> k,
                (_, true) => (math[0] >> k) as u128,
            };
            Ok(Value::Int { bits: r & mask(w), signed, width: w, sem })
        }
        ("neg", [a]) => {
            let wrapped = a.wrapping_neg();
            if u128_mode {
                if *a == 0 {
                    return Ok(Value::Int { bits: 0, signed, width: w, sem });
                }
                return match sem {
                    IntSem::Wrap => Ok(Value::Int { bits: wrapped, signed, width: w, sem }),
                    IntSem::Trap => Err(Trap::IntOverflow.into()),
                    IntSem::Sat => Ok(Value::Int { bits: 0, signed, width: w, sem }),
                };
            }
            let exact = math[0].checked_neg();
            int_result(exact, wrapped, signed, w, sem, exact.unwrap_or(1))
        }
        ("abs", [a]) => {
            if !signed {
                return Ok(Value::Int { bits: *a, signed, width: w, sem });
            }
            let exact = math[0].checked_abs();
            int_result(exact, a.wrapping_neg() & mask(w), signed, w, sem, 1)
                .map(|v| if math[0] >= 0 { Value::Int { bits: *a, signed, width: w, sem } } else { v })
        }
        _ => unsupported(format!("unknown integer primitive `{op}`")),
    }
}

/// `minimum`/`maximum` de IEEE 754-2019: NaN se propaga y `-0 < +0`.
fn fminimum(a: f64, b: f64, max: bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    if a == b {
        // Solo difieren en el signo del cero.
        let a_neg = a.is_sign_negative();
        return if a_neg == max { b } else { a };
    }
    if (a < b) != max { a } else { b }
}

fn fminimum32(a: f32, b: f32, max: bool) -> f32 {
    if a.is_nan() || b.is_nan() {
        return a + b;
    }
    if a == b {
        let a_neg = a.is_sign_negative();
        return if a_neg == max { b } else { a };
    }
    if (a < b) != max { a } else { b }
}

fn float_op(op: &str, width: FloatWidth, vs: &[Value]) -> R<Value> {
    macro_rules! go {
        ($ty:ty, $wrap:expr, $get:expr, $minf:expr) => {{
            let x: Vec<$ty> = vs.iter().map($get).collect::<R<_>>()?;
            let r: $ty = match (op, x.as_slice()) {
                ("add", [a, b]) => a + b,
                ("sub", [a, b]) => a - b,
                ("mul", [a, b]) => a * b,
                ("div", [a, b]) => a / b,
                ("rem", [a, b]) => a % b,
                ("neg", [a]) => -a,
                ("abs", [a]) => a.abs(),
                ("sqrt", [a]) => a.sqrt(),
                ("floor", [a]) => a.floor(),
                ("ceil", [a]) => a.ceil(),
                ("exp", [a]) => a.exp(),
                ("log", [a]) => a.ln(),
                ("pow", [a, b]) => a.powf(*b),
                ("fma", [a, b, c]) => a.mul_add(*b, *c),
                ("min", [a, b]) => $minf(*a, *b, false),
                ("max", [a, b]) => $minf(*a, *b, true),
                ("is_nan", [a]) => return Ok(Value::Bool(a.is_nan())),
                ("is_finite", [a]) => return Ok(Value::Bool(a.is_finite())),
                ("is_inf", [a]) => return Ok(Value::Bool(a.is_infinite())),
                ("eq", [a, b]) => return Ok(Value::Bool(a == b)),
                ("ne", [a, b]) => return Ok(Value::Bool(a != b)),
                ("lt", [a, b]) => return Ok(Value::Bool(a < b)),
                ("le", [a, b]) => return Ok(Value::Bool(a <= b)),
                ("gt", [a, b]) => return Ok(Value::Bool(a > b)),
                ("ge", [a, b]) => return Ok(Value::Bool(a >= b)),
                _ => return unsupported(format!("unknown float primitive `{op}`")),
            };
            Ok($wrap(r))
        }};
    }
    match width {
        FloatWidth::F64 => go!(
            f64,
            Value::F64,
            |v: &Value| match v {
                Value::F64(x) => Ok(*x),
                o => unsupported(format!("f64 operand expected, got {o:?}")),
            },
            fminimum
        ),
        FloatWidth::F32 => go!(
            f32,
            Value::F32,
            |v: &Value| match v {
                Value::F32(x) => Ok(*x),
                o => unsupported(format!("f32 operand expected, got {o:?}")),
            },
            fminimum32
        ),
        FloatWidth::F16 => {
            let h: Vec<u16> = vs
                .iter()
                .map(|v| match v {
                    Value::F16(h) => Ok(*h),
                    o => unsupported(format!("f16 operand expected, got {o:?}")),
                })
                .collect::<R<_>>()?;
            if let ("fma", [a, b, c]) = (op, h.as_slice()) {
                return Ok(Value::F16(f16_fma(*a, *b, *c)));
            }
            // `exp`/`log`/`pow` como LLVM: en `f32` (`expf`, ...) y un redondeo a `f16`.
            // El resto, en `f64` y un redondeo: para `+ - * / sqrt` el doble redondeo es
            // inocuo (53 >= 2·11 + 2 bits) y los demás son exactos.
            let (wide, w) = if matches!(op, "exp" | "log" | "pow") {
                (h.iter().map(|&x| Value::F32(f16_to_f64(x) as f32)).collect::<Vec<_>>(), FloatWidth::F32)
            } else {
                (h.iter().map(|&x| Value::F64(f16_to_f64(x))).collect::<Vec<_>>(), FloatWidth::F64)
            };
            Ok(match float_op(op, w, &wide)? {
                Value::F64(r) => Value::F16(f16_from_f64(r)),
                Value::F32(r) => Value::F16(f16_from_f64(r as f64)),
                v => v,
            })
        }
    }
}

/// `acc op x` de una reducción con el tipo exacto del acumulador: lo que hace el host
/// al combinar los parciales de un kernel GPU.
pub fn reduce_values(op: ReduceOp, ty: &TypeExpr, acc: &Value, x: &Value) -> Result<Value, EvalError> {
    reduce(op, ty, acc, x)
}

/// `acc op x` de una reducción (las reducciones `min`/`max` sobre `bool` son `and`/`or`).
/// `atomic.cas` compara bits: los dos son enteros del tipo del slice.
fn same_int_bits(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int { bits: x, .. }, Value::Int { bits: y, .. }) => x == y,
        _ => false,
    }
}

fn reduce(op: ReduceOp, ty: &TypeExpr, acc: &Value, x: &Value) -> R<Value> {
    let name = match op {
        ReduceOp::Add => "add",
        ReduceOp::Mul => "mul",
        ReduceOp::Min => "min",
        ReduceOp::Max => "max",
        ReduceOp::BitAnd => "and",
        ReduceOp::BitOr => "or",
        ReduceOp::BitXor => "xor",
    };
    let vs = [acc.clone(), x.clone()];
    match ty {
        TypeExpr::Float { width, .. } => float_op(name, *width, &vs),
        TypeExpr::Int { signed, width, sem } => {
            // El acumulador tiene el tipo exacto `ty` (incluida su semántica).
            let vs = [retag(acc, *sem), retag(x, *sem)];
            int_op(name, *signed, *width, *sem, &vs)
        }
        TypeExpr::Bool => {
            let (a, b) = (acc.as_bool(), x.as_bool());
            Ok(Value::Bool(match op {
                ReduceOp::BitAnd | ReduceOp::Min => a && b,
                ReduceOp::BitOr | ReduceOp::Max => a || b,
                ReduceOp::BitXor => a != b,
                _ => return unsupported("arithmetic reduction on bool"),
            }))
        }
        t => unsupported(format!("reduction over {t:?}")),
    }
}

fn retag(v: &Value, s: IntSem) -> Value {
    match v {
        Value::Int { bits, signed, width, .. } => Value::Int {
            bits: *bits,
            signed: *signed,
            width: *width,
            sem: s,
        },
        o => o.clone(),
    }
}

/// `cast<T>(v)` (`spec/numeric-semantics.md` §2.1).
fn cast(v: &Value, t: &TypeExpr) -> R<Value> {
    match (v, t) {
        (Value::Bool(b), TypeExpr::Int { signed, width, sem }) => {
            Ok(Value::int(*b as i128, *signed, *width, *sem))
        }
        (Value::Int { bits, signed: ss, width: sw, .. }, TypeExpr::Int { signed, width, sem }) => {
            let src_u128 = !*ss && *sw == IntWidth::W128;
            let (lo, hi) = range(*signed, *width);
            let dst_u128 = !*signed && *width == IntWidth::W128;
            let math = to_i128(*bits, *ss, *sw);
            // ¿Cabe el valor matemático en el destino?
            let fits = if src_u128 {
                dst_u128 || (*bits <= hi as u128)
            } else if dst_u128 {
                math >= 0
            } else {
                math >= lo && math <= hi
            };
            let wrapped = if src_u128 { *bits } else { math as u128 } & mask(*width);
            if fits {
                return Ok(Value::Int { bits: wrapped, signed: *signed, width: *width, sem: *sem });
            }
            match sem {
                IntSem::Wrap => Ok(Value::Int { bits: wrapped, signed: *signed, width: *width, sem: *sem }),
                IntSem::Trap => Err(Trap::InvalidCast.into()),
                IntSem::Sat => {
                    let neg = !src_u128 && math < 0;
                    if neg {
                        Ok(Value::int(lo, *signed, *width, *sem))
                    } else if dst_u128 {
                        Ok(Value::Int { bits: u128::MAX, signed: false, width: *width, sem: *sem })
                    } else {
                        Ok(Value::int(hi, *signed, *width, *sem))
                    }
                }
            }
        }
        (Value::Int { .. }, TypeExpr::Float { width, .. }) => {
            let (signed, bits) = match v {
                Value::Int { signed, bits, width: sw, .. } => (*signed, to_i128(*bits, *signed, *sw)),
                _ => unreachable!(),
            };
            // Conversión con un solo redondeo (Rust redondea al más cercano, empate a par).
            let raw = match v {
                Value::Int { bits: b, .. } => *b,
                _ => unreachable!(),
            };
            Ok(match width {
                FloatWidth::F64 => Value::F64(if signed { bits as f64 } else { raw as f64 }),
                FloatWidth::F32 => Value::F32(if signed { bits as f32 } else { raw as f32 }),
                FloatWidth::F16 => Value::F16(if signed {
                    f16_from_int(bits < 0, bits.unsigned_abs())
                } else {
                    f16_from_int(false, raw)
                }),
            })
        }
        (Value::F16(_) | Value::F32(_) | Value::F64(_), TypeExpr::Int { signed, width, sem }) => {
            let x = v.as_f64();
            let tr = x.trunc();
            let (lo, hi) = range(*signed, *width);
            let dst_u128 = !*signed && *width == IntWidth::W128;
            // Límites como potencias de dos (exactas en coma flotante).
            let n = bits_of(*width) as i32;
            let in_range = !x.is_nan()
                && if *signed {
                    tr >= -(2f64.powi(n - 1)) && tr < 2f64.powi(n - 1)
                } else {
                    tr >= 0.0 && tr < 2f64.powi(n)
                };
            if in_range {
                return Ok(if dst_u128 {
                    Value::Int { bits: tr as u128, signed: false, width: *width, sem: *sem }
                } else {
                    Value::int(tr as i128, *signed, *width, *sem)
                });
            }
            match sem {
                IntSem::Sat => Ok(if x.is_nan() {
                    Value::int(0, *signed, *width, *sem)
                } else if x < 0.0 {
                    Value::int(lo, *signed, *width, *sem)
                } else if dst_u128 {
                    Value::Int { bits: u128::MAX, signed: false, width: *width, sem: *sem }
                } else {
                    Value::int(hi, *signed, *width, *sem)
                }),
                _ => Err(Trap::InvalidCast.into()),
            }
        }
        // Ampliar es exacto; estrechar redondea una vez (`fptrunc`).
        (Value::F16(_) | Value::F32(_) | Value::F64(_), TypeExpr::Float { width, .. }) => {
            let x = v.as_f64();
            Ok(match (v, width) {
                (Value::F32(f), FloatWidth::F32) => Value::F32(*f),
                (_, FloatWidth::F64) => Value::F64(x),
                (_, FloatWidth::F32) => Value::F32(x as f32),
                (_, FloatWidth::F16) => Value::F16(f16_from_f64(x)),
            })
        }
        (Value::Bool(b), TypeExpr::Bool) => Ok(Value::Bool(*b)),
        (v, t) => unsupported(format!("cast of {v:?} to {t:?}")),
    }
}

// ---------------------------------------------------------------------------
// Tipos y literales
// ---------------------------------------------------------------------------

fn type_of(v: &Value) -> TypeExpr {
    match v {
        Value::Bool(_) => TypeExpr::Bool,
        Value::Int { signed, width, sem, .. } => TypeExpr::Int {
            signed: *signed,
            width: *width,
            sem: *sem,
        },
        Value::F16(_) => TypeExpr::Float {
            width: FloatWidth::F16,
            sem: FloatSem::Ieee754,
        },
        Value::F32(_) => TypeExpr::Float {
            width: FloatWidth::F32,
            sem: FloatSem::Ieee754,
        },
        Value::F64(_) => TypeExpr::f64_ieee(),
        _ => TypeExpr::Unit,
    }
}

fn prefix_type(prefix: &str) -> Option<TypeExpr> {
    let int = |signed, width| TypeExpr::Int {
        signed,
        width,
        sem: IntSem::Wrap,
    };
    let float = |width| TypeExpr::Float {
        width,
        sem: FloatSem::Ieee754,
    };
    Some(match prefix {
        "f16" => float(FloatWidth::F16),
        "f32" => float(FloatWidth::F32),
        "f64" => float(FloatWidth::F64),
        "i8" => int(true, IntWidth::W8),
        "i16" => int(true, IntWidth::W16),
        "i32" => int(true, IntWidth::W32),
        "i64" => int(true, IntWidth::W64),
        "i128" => int(true, IntWidth::W128),
        "u8" => int(false, IntWidth::W8),
        "u16" => int(false, IntWidth::W16),
        "u32" => int(false, IntWidth::W32),
        "u64" => int(false, IntWidth::W64),
        "u128" => int(false, IntWidth::W128),
        "bool" => TypeExpr::Bool,
        _ => return None,
    })
}

/// Valor de un literal: tipo anotado, o el esperado por el contexto, o el de defecto.
fn lit_value(lit: &Literal, ann: Option<&TypeExpr>, hint: Option<&TypeExpr>) -> R<Value> {
    let ty = match (ann, hint, lit) {
        (Some(t), _, _) => t.clone(),
        (None, Some(h @ TypeExpr::Float { .. }), Literal::Float(_) | Literal::UInt(_)) => h.clone(),
        (None, Some(h @ TypeExpr::Int { .. }), Literal::UInt(_)) => h.clone(),
        (None, _, Literal::Bool(_)) => TypeExpr::Bool,
        (None, _, Literal::UInt(_)) => TypeExpr::u64_wrap(),
        (None, _, Literal::Float(_)) => TypeExpr::f64_ieee(),
    };
    Ok(match (lit, &ty) {
        (Literal::Bool(b), TypeExpr::Bool) => Value::Bool(*b),
        (Literal::UInt(u), TypeExpr::Int { signed, width, sem }) => Value::Int {
            bits: (*u as u128) & mask(*width),
            signed: *signed,
            width: *width,
            sem: *sem,
        },
        (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F64, .. }) => Value::F64(*u as f64),
        (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F32, .. }) => Value::F32(*u as f32),
        (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F64, .. }) => Value::F64(*f),
        (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F32, .. }) => Value::F32(*f as f32),
        (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F16, .. }) => Value::F16(f16_from_int(false, *u as u128)),
        (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F16, .. }) => Value::F16(f16_from_f64(*f)),
        (l, t) => return unsupported(format!("literal {l:?} cannot have type {t:?}")),
    })
}

/// Valor inicial de un elemento de `region.alloc`: cero, también en cada hoja de un
/// `record` (anidados incluidos).
fn zero_of(m: &Module, t: &TypeExpr) -> R<Value> {
    Ok(match t {
        TypeExpr::Bool => Value::Bool(false),
        TypeExpr::Int { signed, width, sem } => Value::int(0, *signed, *width, *sem),
        TypeExpr::Float { width: FloatWidth::F16, .. } => Value::F16(0),
        TypeExpr::Float { width: FloatWidth::F32, .. } => Value::F32(0.0),
        TypeExpr::Float { width: FloatWidth::F64, .. } => Value::F64(0.0),
        TypeExpr::Named(tname) if osir_core::record_leaves(m, tname).is_some() => {
            let td = m.find_type(tname).expect("checked by record_leaves");
            let mut fields = HashMap::new();
            for (f, ft) in &td.fields {
                fields.insert(f.clone(), zero_of(m, ft)?);
            }
            Value::Record(fields)
        }
        t => return unsupported(format!("buffer of {t:?}")),
    })
}

/// Estado de los `variant` en el intérprete (hoja de ruta, punto 12), por hilo: los
/// valores de la máquina que leen las condiciones (`env.*`), las ramas forzadas y la
/// rama elegida en cada sitio (que `select = once` reutiliza).
pub mod variants {
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Valores de las cuatro consultas de CPU y memoria, en el orden de [`osir_core::ENV_QUERIES`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct MachineEnv(pub [u64; 4]);

    impl MachineEnv {
        /// Como en el runtime: primero las variables `OSIR_ENV_<CONSULTA>` (por ejemplo
        /// `OSIR_ENV_MEM_AVAILABLE`); si no, los hilos de la máquina y 0 en lo demás (el
        /// intérprete no lee la memoria ni la caché del sistema).
        pub fn from_process() -> Self {
            let mut v = [0u64; 4];
            for (i, q) in osir_core::ENV_QUERIES.iter().take(v.len()).enumerate() {
                let var = format!("OSIR_ENV_{}", q.to_uppercase());
                v[i] = match std::env::var(&var).ok().and_then(|s| s.trim().parse().ok()) {
                    Some(x) => x,
                    None if *q == "cpu_threads" => std::thread::available_parallelism().map_or(1, |n| n.get() as u64),
                    None => 0,
                };
            }
            MachineEnv(v)
        }
    }

    #[derive(Default)]
    struct State {
        env: Option<MachineEnv>,
        gpu: Option<[u64; 4]>,
        forced: HashMap<(String, usize), usize>,
        chosen: HashMap<(String, usize), usize>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    /// Fija los valores de `env.*` (`None`: los del proceso, [`MachineEnv::from_process`]).
    pub fn set_machine_env(env: Option<MachineEnv>) {
        STATE.with(|s| s.borrow_mut().env = env);
    }

    /// Disponibilidad, presupuesto, bytes libres y memoria unificada. Sin dispositivo
    /// físico en el intérprete, se pueden simular las capacidades por hilo o por proceso.
    pub fn set_gpu_env(gpu: Option<[u64; 4]>) {
        STATE.with(|s| s.borrow_mut().gpu = gpu);
    }

    pub(crate) fn machine_env(q: usize) -> u64 {
        if q >= 4 {
            return STATE.with(|s| s.borrow().gpu).map_or_else(
                || std::env::var(format!("OSIR_ENV_{}", osir_core::ENV_QUERIES[q].to_uppercase()))
                    .ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0),
                |v| v[q - 4],
            );
        }
        STATE.with(|s| s.borrow().env).unwrap_or_else(MachineEnv::from_process).0[q]
    }

    /// Fuerza la rama `branch` (0.. en orden, `else` la última) del sitio `site` de
    /// `func`; `None` quita el forzado. Como en el runtime, forzar también la deja como
    /// elegida: un `select = once` la conserva al quitar el forzado.
    pub fn force_variant(func: &str, site: usize, branch: Option<usize>) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let key = (func.to_string(), site);
            match branch {
                Some(b) => {
                    s.forced.insert(key.clone(), b);
                    s.chosen.insert(key, b);
                }
                None => {
                    s.forced.remove(&key);
                }
            }
        });
    }

    /// Rama elegida en la última ejecución del sitio, si se ha ejecutado.
    pub fn chosen(func: &str, site: usize) -> Option<usize> {
        STATE.with(|s| s.borrow().chosen.get(&(func.to_string(), site)).copied())
    }

    pub(crate) fn forced(func: &str, site: usize) -> Option<usize> {
        STATE.with(|s| s.borrow().forced.get(&(func.to_string(), site)).copied())
    }

    pub(crate) fn set_chosen(func: &str, site: usize, branch: usize) {
        STATE.with(|s| {
            s.borrow_mut().chosen.insert((func.to_string(), site), branch);
        });
    }

    /// Olvida las ramas elegidas y forzadas y los valores fijados de `env.*`.
    pub fn reset() {
        STATE.with(|s| *s.borrow_mut() = State::default());
    }
}
