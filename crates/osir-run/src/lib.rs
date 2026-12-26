//! `osir-run`: ejecuta una función OSIR sin compilarla (`osirc run`, spec/run.md).
//!
//! Es un modo aparte y optativo. La compilación nativa no usa esta caja, y
//! `crates/osirc/tests/run.rs` comprueba que ninguna de las cajas que generan código
//! depende de ella.
//!
//! El módulo verificado se traduce a un bytecode de registros ([`maquina`]). Los bucles
//! independientes cuyo cuerpo no tiene otros bucles se ejecutan por bloques ([`bloques`]) si dan
//! bastantes vueltas; los demás, vuelta a vuelta. Si el programa trabaja un rato, el bytecode pasa
//! a código de la CPU sin llamar a `clang` ([`jit`]). La semántica es la de `osir-eval`,
//! con las licencias que da el tipo a las reducciones `reassoc`. Un programa con `main` hace
//! además su entrada y salida y llama a lo que ya esté compilado ([`programa`]).
pub mod abi;
mod baja;
mod bloques;
mod jit;
mod maquina;
mod ops;
mod programa;
mod recorta;

use bloques::Bloque;
use maquina::{Estado, Ins, Vista};
pub use ops::K;
use ops::Uno;
use programa::{Marcha, Partes};
pub use programa::{Direccion, Llegada, OBJETO, direccion, vacia};
use osir_core::{Module, Span};
use std::collections::HashSet;
use std::fmt;
use std::io::Read;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

/// Condición que aborta la ejecución. En código nativo, `llvm.trap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trampa {
    /// Una lectura, una escritura o un corte fuera de un slice.
    Indice,
    /// Desbordamiento, división entre cero, desplazamiento o conversión sin sitio.
    Aritmetica,
    /// No se cumple un `where`.
    Precondicion,
    /// `region.alloc` no consigue memoria.
    Memoria,
    /// Quien la lanzó pidió dejarla a medias ([`Programa::ejecuta_hasta`]).
    Detenida,
}

impl Trampa {
    fn de(k: i32) -> Trampa {
        [Trampa::Indice, Trampa::Aritmetica, Trampa::Precondicion][k as usize]
    }
}

impl fmt::Display for Trampa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Trampa::Indice => "índice fuera de un slice",
            Trampa::Aritmetica => "desbordamiento, división entre cero o conversión que no cabe",
            Trampa::Precondicion => "no se cumple un `where` de la función",
            Trampa::Memoria => "no hay memoria para un `region.alloc`",
            Trampa::Detenida => "se ha pedido detenerla",
        })
    }
}

/// Memoria de un slice: `n` elementos seguidos de tipo `k`.
#[derive(Debug, Clone, PartialEq)]
pub struct Datos {
    // En palabras de 64 bits para que quede alineada para cualquier tipo.
    mem: Vec<u64>,
    n: usize,
    k: K,
}

impl Datos {
    pub fn ceros(k: K, n: usize) -> Datos {
        Datos { mem: vec![0; (n * k.bytes()).div_ceil(8)], n, k }
    }

    /// Los bytes de la memoria, en el orden de esta máquina.
    pub fn de_bytes(k: K, b: &[u8]) -> Result<Datos, String> {
        Datos::de_lector(k, b.len(), b)
    }

    /// Los `bytes` siguientes de `r`, leídos directamente en su sitio.
    pub fn de_lector(k: K, bytes: usize, mut r: impl Read) -> Result<Datos, String> {
        if !bytes.is_multiple_of(k.bytes()) {
            return Err(format!("{bytes} bytes no son un número entero de elementos de {}", k.bytes()));
        }
        let mut d = Datos::ceros(k, bytes / k.bytes());
        r.read_exact(d.bytes_mut()).map_err(|e| e.to_string())?;
        if k == K::Bool && d.bytes().iter().any(|&x| x > 1) {
            return Err("un `bool` tiene que ser un byte 0 o 1".into());
        }
        Ok(d)
    }

    pub fn k(&self) -> K {
        self.k
    }
    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `mem` tiene al menos `n * bytes` bytes, todos inicializados.
        unsafe { std::slice::from_raw_parts(self.mem.as_ptr() as *const u8, self.n * self.k.bytes()) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: como `bytes`, con acceso exclusivo.
        unsafe { std::slice::from_raw_parts_mut(self.mem.as_mut_ptr() as *mut u8, self.n * self.k.bytes()) }
    }

    /// Dirección del primer elemento, para pasarla a código nativo.
    pub fn puntero(&self) -> *const u8 {
        self.mem.as_ptr() as *const u8
    }
    pub fn puntero_mut(&mut self) -> *mut u8 {
        self.mem.as_mut_ptr() as *mut u8
    }

    /// El elemento `i` como registro: un entero extendido según su signo, o los bits.
    pub fn lee(&self, i: usize) -> u64 {
        assert!(i < self.n);
        // SAFETY: `i` está dentro.
        unsafe { ops::lee((self.mem.as_ptr() as *const u8).add(i * self.k.bytes()), self.k) }
    }

    pub fn pon(&mut self, i: usize, v: u64) {
        let b = self.k.bytes();
        let v = if self.k == K::Bool { v & 1 } else { v };
        // Solo hay soporte para máquinas little-endian (ARM64 y x86-64).
        self.bytes_mut()[i * b..][..b].copy_from_slice(&v.to_le_bytes()[..b]);
    }
}

/// Un argumento, en el orden de los parámetros de la función. Los tokens y `unit` no llevan.
pub enum Arg<'a> {
    Escalar(u64),
    Slice(&'a mut Datos),
    /// Para un parámetro que la función no puede escribir.
    Lectura(&'a Datos),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Param {
    Escalar { nombre: String, k: K },
    Slice { nombre: String, k: K, mutable: bool },
}

impl Param {
    pub fn nombre(&self) -> &str {
        match self {
            Param::Escalar { nombre, .. } | Param::Slice { nombre, .. } => nombre,
        }
    }
}

/// Los parámetros y los valores que devuelve una función, sin los tokens ni `unit`.
#[derive(Debug, Clone, PartialEq)]
pub struct Firma {
    pub params: Vec<Param>,
    pub retornos: Vec<K>,
}

/// La firma de `funcion`, aunque [`prepara`] no admita su cuerpo.
pub fn firma(m: &Module, funcion: &str) -> Result<Firma, String> {
    baja::firma(m, funcion)
}

/// Cómo se ejecuta un bucle.
#[derive(Debug, Clone, PartialEq)]
pub struct Zona {
    pub span: Span,
    pub bucle: &'static str,
    pub bloques: bool,
    /// Por qué no va por bloques.
    pub motivo: Option<String>,
}

pub struct Programa {
    cod: Vec<Ins>,
    regs: usize,
    constantes: Vec<(u16, u64)>,
    params: Vec<(Param, u16)>,
    /// Los valores que devuelve: registro y tipo.
    retornos: Vec<(u16, K)>,
    vistas: usize,
    llamadas: Vec<Uno>,
    /// Lo que hace cada una, si se sabe.
    cuales: Vec<Option<jit::Cual>>,
    bloques: Vec<Bloque>,
    zonas: Vec<Zona>,
    /// Vistas que empiezan con un texto fijo.
    textos: Vec<(u16, Datos)>,
    /// Solo si viene de [`prepara_programa`].
    partes: Option<Partes>,
    /// El bytecode pasado a código de la CPU, cuando se ve que hace falta. `None`: se interpreta.
    traducido: OnceLock<Option<jit::Codigo>>,
    /// Lo que se interpreta antes de pasarlo.
    cuerda: isize,
}

/// Traduce `funcion`, con las funciones a las que llama dentro. El módulo tiene que haber
/// pasado el verificador. El error dice qué construcción falta por admitir.
pub fn prepara(m: &Module, funcion: &str) -> Result<Programa, String> {
    baja::funcion(m, funcion)
}

/// Como [`prepara`], pero admite `io.*` y llamadas a funciones compiladas. `lista` da las que ya
/// lo están. Las demás se interpretan hasta que las traiga una [`Llegada`]. De las que hay en
/// `sin_cuerpo` solo vale la firma: si alguna no está en `lista`, es un error.
pub fn prepara_programa(
    m: &Module,
    funcion: &str,
    lista: &dyn Fn(&str, &Firma) -> Option<Direccion>,
    sin_cuerpo: &HashSet<String>,
) -> Result<Programa, String> {
    baja::programa(m, funcion, lista, sin_cuerpo)
}

impl Programa {
    /// Las funciones que se interpretan y que convendría tener compiladas.
    pub fn pendientes(&self) -> &[(String, Firma)] {
        self.partes.as_ref().map_or(&[], |p| &p.pendientes)
    }
    /// Línea del primer bucle que ninguna función compilada puede hacer, porque está en una con
    /// `io.*`, y que puede dar muchas vueltas.
    pub fn bucle_sin_compilar(&self) -> Option<u32> {
        self.partes.as_ref().and_then(|p| p.dura)
    }

    pub fn params(&self) -> impl Iterator<Item = &Param> {
        self.params.iter().map(|(p, _)| p)
    }
    /// Los tipos de los valores que devuelve.
    pub fn retornos(&self) -> impl Iterator<Item = K> {
        self.retornos.iter().map(|&(_, k)| k)
    }
    pub fn zonas(&self) -> &[Zona] {
        &self.zonas
    }
    /// Los bytes que se han pedido con `region.alloc` hasta ahora, o `None` si el programa no lo usa.
    pub fn pedidos(&self) -> Option<u64> {
        let pide = self.cod.iter().any(|i| i.cod == maquina::Cod::Reserva);
        pide.then(|| maquina::PEDIDOS.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub fn instrucciones(&self) -> usize {
        self.cod.len()
    }

    /// Desde ahora se interpreta siempre, sin pasar nada a código de la CPU. Da los mismos resultados.
    pub fn traduce_tras(&mut self, instrucciones: isize) {
        self.traducido = OnceLock::new();
        self.cuerda = if jit::cuando() == jit::Cuando::Nunca { 0 } else { instrucciones };
    }
    pub fn sin_traducir(&mut self) {
        self.traducido = OnceLock::from(None);
    }
    /// Pasa el programa a código de la CPU sin esperar a ver si trabaja mucho. Dice si se puede.
    pub fn traduce(&self) -> bool {
        self.traducido.get_or_init(|| jit::compila(self, None)).is_some()
    }

    /// Ejecuta la función. Si atrapa, el contenido de los slices `mut` no significa nada.
    ///
    /// # Panics
    /// Si los argumentos no son los de [`Programa::params`], en número y tipo.
    pub fn ejecuta(&self, args: &mut [Arg]) -> Result<Vec<(K, u64)>, Trampa> {
        self.ejecuta_hasta(args, &AtomicBool::new(false))
    }

    /// Como [`Programa::ejecuta`], pero acaba con [`Trampa::Detenida`] poco después de que
    /// `para` valga `true`. Se mira en cada vuelta de un bucle y en cada bloque.
    pub fn ejecuta_hasta(&self, args: &mut [Arg], para: &AtomicBool) -> Result<Vec<(K, u64)>, Trampa> {
        self.corre(args, para, &Llegada::default())
    }

    /// Ejecuta un programa de [`prepara_programa`] de principio a fin, una vez. `llegada` trae
    /// las funciones de [`Programa::pendientes`] cuando están. La memoria que usa no se
    /// devuelve: puede quedar una lectura a medias que escriba en ella.
    pub fn ejecuta_programa(&self, args: &mut [Arg], llegada: &Llegada) -> Result<Vec<(K, u64)>, Trampa> {
        self.corre(args, &AtomicBool::new(false), llegada)
    }

    fn corre(&self, args: &mut [Arg], para: &AtomicBool, llegada: &Llegada) -> Result<Vec<(K, u64)>, Trampa> {
        assert_eq!(args.len(), self.params.len(), "número de argumentos");
        let mut r = vec![0u64; self.regs];
        for &(i, v) in &self.constantes {
            r[i as usize] = v;
        }
        let mut vistas = vec![Vista { p: std::ptr::NonNull::<u64>::dangling().as_ptr() as *mut u8, n: 0 }; self.vistas];
        for (a, (p, sitio)) in args.iter_mut().zip(&self.params) {
            match (a, p) {
                (Arg::Escalar(v), Param::Escalar { k, .. }) => r[*sitio as usize] = ops::normaliza(*v, *k),
                (Arg::Slice(d), Param::Slice { k, nombre, .. }) => {
                    assert_eq!(d.k, *k, "tipo del slice `{nombre}`");
                    vistas[*sitio as usize] = Vista { p: d.mem.as_mut_ptr() as *mut u8, n: d.n as u64 };
                }
                (Arg::Lectura(d), Param::Slice { k, nombre, mutable: false }) => {
                    assert_eq!(d.k, *k, "tipo del slice `{nombre}`");
                    // El verificador no deja escribir en un slice `shr`.
                    vistas[*sitio as usize] = Vista { p: d.puntero() as *mut u8, n: d.n as u64 };
                }
                (_, p) => panic!("el argumento `{}` no es del tipo del parámetro", p.nombre()),
            }
        }
        for (v, d) in &self.textos {
            // Una región congelada: el verificador no deja escribir en ella.
            vistas[*v as usize] = Vista { p: d.puntero() as *mut u8, n: d.n as u64 };
        }
        let taller = self.bloques.iter().map(|b| b.sitios).max().unwrap_or(0) * bloques::ANCHO;
        let mut e = Estado {
            buffers: vec![Vec::new(); self.vistas],
            vistas,
            taller: vec![0; taller],
            llamadas: &self.llamadas,
            bloques: &self.bloques,
            para,
            marcha: self.partes.as_ref().map(|p| Marcha::nueva(p, llegada)),
            cuerda: if self.traducido.get().is_some() { 0 } else { self.cuerda },
            caliente: None,
        };
        let mut desde = 0;
        if jit::cuando() == jit::Cuando::Siempre {
            self.traduce();
        }
        // Solo cambia aquí y al pasar a mitad de un bucle: el código traducido y el intérprete no
        // guardan los valores en los mismos registros.
        let mut codigo = self.traducido.get().and_then(Option::as_ref);
        // SAFETY: `baja` solo emite registros, vistas, llamadas, bloques y saltos que
        // existen, y termina en `Fin`. Lo que se escribe viene de `&mut` distintos, así que
        // no se solapa con nada, y los tipos se acaban de comprobar.
        let fin = loop {
            let hecho = match codigo {
                Some(t) => unsafe { t.ejecuta(self, desde, &mut r, &mut e) },
                None if e.cuerda > 0 => unsafe { maquina::ejecuta::<true>(&self.cod, desde, &mut r, &mut e) },
                None => unsafe { maquina::ejecuta::<false>(&self.cod, desde, &mut r, &mut e) },
            };
            if let Some(bucle) = e.caliente.take() {
                let t = self.traducido.get_or_init(|| jit::compila(self, Some(bucle))).as_ref();
                // Otro hilo puede haberlo traducido para seguir en otro bucle.
                codigo = t.filter(|t| t.sigue(bucle, &mut r));
                desde = bucle;
                continue;
            }
            match hecho {
                Err(Trampa::Detenida) if e.marcha.is_some() => {
                    let m = e.marcha.as_mut().unwrap();
                    match unsafe { m.cambia(r.as_mut_ptr(), e.vistas.as_ptr()) } {
                        Some(sigue) => desde = sigue,
                        None => break Err(Trampa::Detenida),
                    }
                }
                fin => break fin,
            }
        };
        if e.marcha.is_some() {
            std::mem::forget(e);
        }
        fin?;
        Ok(self.retornos.iter().map(|&(i, k)| (k, r[i as usize])).collect())
    }
}
