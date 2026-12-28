//! Lowering genérico de `OSIR-Core` + `OSIR-Plan` a LLVM IR textual (`.ll`).
//!
//! No hay plantillas por nombre de función: todo el código sale del cuerpo RVSDG y
//! de las decisiones de `OSIR-Plan`:
//!
//! - **ABI**: cada slice viaja como punteros + `i64` de longitud. Un slice de
//!   `record` usa un puntero a structs con layout C (AoS) o, si el plan eligió SoA,
//!   un puntero por campo *caliente* (los campos fríos ni se pasan ni se leen).
//! - **Límites**: toda lectura `a[i]` comprueba `i < len(a)` y atrapa si no se
//!   cumple. La comprobación se iza fuera del bucle cuando el índice es la variable
//!   del bucle (o `base + d` en un `fold` desde 0) y algún acceso es incondicional.
//! - **Semántica numérica** (`spec/numeric-semantics.md`): flags `reassoc contract`
//!   solo bajo `reassoc`/`approx`; enteros `wrap`/`trap`/`sat`; división por cero,
//!   desplazamientos fuera de rango y conversiones no representables atrapan según
//!   el modo. `min`/`max` flotantes son `minimum`/`maximum` IEEE 754-2019.
//! - **Contratos**: `proven` usa la ruta rápida; `guarded`/`claim` evalúan el
//!   predicado en tiempo de ejecución. Si el plan pide `ChunkedL1` y el contrato es
//!   descomponible por índice (ver `chunk_plan`), la guarda y el bucle se ejecutan
//!   por bloques que caben en L1 y solo los bloques que fallan usan el *fallback*.
//! - **Hilos**: con `cpu_threads > 1`, `par_map`/`par_for`/`par_map_reduce` (con
//!   reducción asociativa bajo su tipo) se extraen a un kernel `alwaysinline` con
//!   los parámetros `noalias` del plan y se reparten con `osir_rt_par_for_parts`.
//!
//! Cualquier construcción no soportada produce un [`LowerError`]: nunca se emite IR
//! incompleto ni se descarta un nodo en silencio.

use osir_core::facts::{
    child_regions, collect_bound_names, collect_expr_vars, count_var_uses, for_each_expr_in_kind,
    terminator_exprs,
};
use crate::lines;
use osir_core::*;
mod auto_chain;
mod auto_gemm;
use par_blocks::Blocks;
pub(crate) use auto_gemm::{TC_LEN, TcGemm, TcMono, TcPoly, tc_gemm, attention_kernels};
mod auto_pack;
mod auto_scan;
mod auto_table;
mod approx;
mod bit_masks;
mod branchless;
mod columns;
mod counts;
mod byte_dots;
pub use byte_dots::WASM_DOT_I7;
mod byte_floats;
mod byte_prefix;
mod chain;
mod compact;
mod copies;
mod dense_rows;
mod devices;
mod en_cpu;
pub use en_cpu::{CpuLoop, CpuReason, cpu_loops};
mod packed_spans;
mod par_blocks;
mod packing;
mod prefix;
mod row_folds;
mod simd;
mod staged;
mod steps;
mod stream_blocks;
mod stream_ring;
mod tiles;
mod ways;
mod wide_bytes;
mod wide_stores;

/// En x86-64 los bucles de datos empiezan en una línea de 64 bytes: a 16, el mismo bucle corto va
/// hasta un 30 % más lento según dónde caiga (Zen 2). Bucle a bucle, y no con `-falign-loops`,
/// porque los de búsqueda, de pocas vueltas, pagan el relleno (LZ4 comprimía un 3 % más lento).
#[inline]
fn loop_align() -> &'static str {
    if crate::arch::is_x86_64() { r#", !{!"llvm.loop.align", i32 64}"# } else { "" }
}

pub(crate) const MALLOC: &str = "declare noalias ptr @malloc(i64 noundef) mustprogress nounwind willreturn allockind(\"alloc,uninitialized\") allocsize(0) \"alloc-family\"=\"malloc\"";
const CALLOC: &str = "declare noalias ptr @calloc(i64 noundef, i64 noundef) mustprogress nounwind willreturn allockind(\"alloc,zeroed\") allocsize(0,1) \"alloc-family\"=\"malloc\"";
pub(crate) const FREE: &str = "declare void @free(ptr allocptr nocapture noundef) mustprogress nounwind willreturn allockind(\"free\") \"alloc-family\"=\"malloc\"";
/// Alrededor de las funciones con `loop_env`. En `runtime/osir_dot.c`.
pub(crate) const LOOP_ENV: &str = "declare void @osir_rt_entorno(i32)";

/// Las operaciones, entre las dos ramas de un `gamma`, que se pueden hacer siempre en vez de saltar.
pub(crate) const SPEC_MAX_NODES: usize = 8;

/// Lo que va detrás del salto de un bucle de datos sin más opciones que [`loop_align`].
fn align_loop(decls: &mut BTreeSet<String>) -> &'static str {
    let align = loop_align();
    if align.is_empty() {
        return "";
    }
    decls.insert(format!("!407 = distinct !{{!407{align}}}"));
    ", !llvm.loop !407"
}

/// Reordena 16 bytes con índices 0..15: TBL en AArch64 y PSHUFB (SSSE3) en x86-64.
/// Con índices menores que 16 las dos dan lo mismo. osirc corre en la máquina destino
/// (`-march=native`), así que en x86 se pregunta a la CPU.
fn byte_shuffle() -> Option<&'static str> {
    if crate::arch::is_neon() {
        return Some("llvm.aarch64.neon.tbl1.v16i8");
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::is_x86_64() && std::arch::is_x86_feature_detected!("ssse3") {
        return Some("llvm.x86.ssse3.pshuf.b.128");
    }
    None
}

fn shuffle_fn() -> &'static str {
    match byte_shuffle().expect("ruta de copias anchas sin instrucción para reordenar bytes") {
        "llvm.x86.ssse3.pshuf.b.128" => "osir.shuffle.ssse3",
        intrinsic => intrinsic,
    }
}
mod stream_spans;
use osir_plan::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::{self, Write};
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowerError {
    pub function: String,
    pub message: String,
    /// La operación que no se pudo generar, si se sabe cuál es.
    pub at: Option<Span>,
}

impl LowerError {
    /// Lo que llega ya con su sitio viene de más adentro, y es el bueno.
    pub(crate) fn at(mut self, span: Span) -> Self {
        self.at.get_or_insert(span);
        self
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lowering error in `{}`: {}", self.function, self.message)
    }
}

impl std::error::Error for LowerError {}

type LResult<T> = Result<T, LowerError>;

/// Resultado del lowering de una función: su IR (incluidos kernels y *workers*
/// extraídos) y las declaraciones de módulo que necesita.
pub struct LoweredFunction {
    pub ir: String,
    /// Static allocation sites emitted after chain and slot selection.
    pub heap_sites: usize,
    pub decls: BTreeSet<String>,
    /// Versiones por tamaño que se emitieron (o que la volumetría quitó), una entrada
    /// por bucle: lo que `osirc plan` enseña ([`ModulePlan::explain`]).
    pub size_versions: Vec<SizeVersions>,
    /// Umbrales que la función lee de la tabla de decisiones en ejecución (vacío sin
    /// `--runtime-table`).
    pub table_sites: Vec<TableSite>,
    /// Sitios `variant` de la función (vacío si `--variant` fija la rama al compilar).
    pub variant_sites: Vec<VariantSite>,
    /// Bucles con escritura no temporal y umbral constante, uno por bucle emitido (el
    /// mismo bucle puede salir en varias versiones): lo que `osirc plan --config` enseña.
    pub nontemporal: Vec<NonTemporal>,
    /// Estrategias propias que lleva el código, con la línea del nodo que las recibe, sin
    /// repetir (el mismo bucle puede salir en varias versiones): lo que `osirc advise`
    /// enseña como aplicadas y con lo que comprueba si una recomendación sirve.
    pub strategies: Vec<(Span, Strategy)>,
}

/// Estrategia que el backend de CPU elige al reconocer la forma de un nodo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Strategy {
    Gemv,
    PanelPack,
    GroupDot,
    /// Producto de matrices por bloques con B empaquetada ([`auto_gemm`]).
    Gemm,
    /// Producto con pesos de 4 bits en paneles (`LUTI4`, [`auto_gemm::nibble`]).
    Nibble,
    /// Producto → filas → producto por bloques de filas ([`auto_chain`]).
    Chain,
    /// Reducciones por fila sin temporales en el heap ([`auto_chain`]).
    RowChain,
    /// Recurrencia afín resumida por bloques ([`auto_scan`]).
    Scan,
    /// Tabla de última posición partida en bloques independientes ([`auto_table`]).
    LastPosition,
    /// Histograma con una tabla por hilo ([`auto_table`]).
    Histogram,
    /// Productor de bloques de longitud variable ([`auto_pack`]).
    Pack,
    /// Tramos con longitudes empaquetadas en un byte ([`packed_spans`]).
    PackedSpans,
    /// Búsqueda y emisión de tramos en una sola fase ([`stream_spans`]).
    StreamSpans,
    /// Prefijo común o búsqueda de un byte con SIMD ([`byte_prefix`]).
    BytePrefix,
    /// Copia de bytes por palabras.
    ByteCopy,
    RowSegments,
    EightRows,
    /// Bucle repartido entre los hilos del runtime.
    Threads,
    /// Fallos de `trap` y de la división acumulados sin saltar ([`branchless`]).
    DeferredTraps,
    /// Estrechamientos agrupados antes de recolocar los carriles ([`packing`]).
    PackedNarrowing,
    /// Prefijo de enteros por registros ([`prefix`]).
    VectorPrefix,
    /// Un bucle de filas y otro de columnas ([`tiles`]).
    RowLoops,
    /// Las filas que dice una lista, pedidas a la memoria por adelantado, en Apple ([`tiles::ahead`]).
    RowsAhead,
    /// Varias filas a la vez en reducciones estrictas ([`row_folds`]).
    RowFolds,
    /// Copia que transpone, por bloques en registros.
    Transpose,
    /// Varias filas por cada peso o índice leído ([`auto_gemm`]).
    SharedRows,
    /// Compactación por bloques con una tabla de permutaciones ([`compact`]).
    Compact,
    /// Conteo por bytes con cuatro tablas ([`counts`]).
    Counts,
    /// Producto escalar de bytes ([`byte_dots`]).
    ByteDot,
    /// Bytes a `f32` de 16 en 16 con una tabla, en ARM64 ([`wide_bytes`]).
    WideBytes,
    /// Las sumas de dentro de un `fold` corto, en un bucle aparte ([`staged`]).
    Staged,
    /// Cocientes de 64 bits en una GPU que no los tiene, hechos en 32 si caben (`metal::soft_div`).
    NarrowDivision,
    /// Un hilo de la GPU por elemento, y no 32, si sus `fold` son cortos (`metal::FEW_TURNS`).
    ShortFolds,
    /// Cada grupo de hilos de la GPU, varios elementos que comparten lecturas (`metal/tesela.rs`).
    GpuTiles,
    /// Un producto con `mma(…)` en la GPU de Apple (`metal/tesela/matrices.rs`).
    GpuMatrices,
}

impl Strategy {
    pub fn describe(self) -> &'static str {
        match self {
            Strategy::Gemv => "producto directo de una fila con pesos contiguos o preparados",
            Strategy::PanelPack => "transposición por bloques de 8 × 8",
            Strategy::GroupDot => "producto de grupos de cuatro bits con desplazamientos constantes",
            Strategy::Gemm => "producto de matrices por bloques, con B empaquetada",
            Strategy::Nibble => "producto con pesos de 4 bits en paneles",
            Strategy::Chain => "cadena producto → filas → producto por bloques de filas",
            Strategy::RowChain => "reducciones por fila fusionadas, sin temporales en el heap",
            Strategy::Scan => "recurrencia resumida por bloques y repartida entre hilos",
            Strategy::LastPosition => "tabla de última posición por bloques independientes",
            Strategy::Histogram => "histograma con una tabla por hilo",
            Strategy::Pack => "bloques de longitud variable producidos en paralelo",
            Strategy::PackedSpans => "tramos con longitudes empaquetadas, copiados con SIMD",
            Strategy::StreamSpans => "búsqueda y emisión de tramos fusionadas en una fase",
            Strategy::BytePrefix => "prefijo común o búsqueda de un byte con SIMD",
            Strategy::ByteCopy => "copia de bytes por palabras",
            Strategy::RowSegments => "recorrido por filas con cociente y resto invariantes",
            Strategy::EightRows => "ocho reducciones por filas en orden IEEE",
            Strategy::Threads => "reparto entre hilos",
            Strategy::DeferredTraps => "fallos acumulados y comprobados al final del bucle, sin saltos",
            Strategy::PackedNarrowing => "enteros estrechados de varios registros a la vez, sin cola escalar",
            Strategy::VectorPrefix => "prefijo de enteros por registros",
            Strategy::RowFolds => "reducción estricta de varias filas a la vez",
            Strategy::Transpose => "transposición por bloques en registros",
            Strategy::SharedRows => "varias filas a la vez por cada peso leído",
            Strategy::Compact => "compactación por bloques",
            Strategy::Counts => "conteo con cuatro tablas",
            Strategy::ByteDot => "producto escalar de bytes",
            Strategy::WideBytes => "bytes a f32 de 16 en 16 con una tabla",
            Strategy::Staged => "sumas por grupos en un bucle aparte",
            Strategy::NarrowDivision => "división de 64 bits, que esta GPU hace por software, en 32 cuando los números caben",
            Strategy::ShortFolds => "un hilo de la GPU por elemento si sus sumas dan pocas vueltas",
            Strategy::GpuTiles => "bloques de 4 salidas por 1, 2 o hasta 4 filas de entrada en cada grupo SIMD de la GPU, o una salida por grupo con una fila de hasta 128 salidas",
            Strategy::GpuMatrices => "producto con matrices de 8 × 8 de la GPU de Apple, y ocho hilos por salida con pocas filas",
            Strategy::RowLoops => "bucle por filas, con los límites comprobados una vez por fila",
            Strategy::RowsAhead => "lectura anticipada de las filas que dice una lista, si la tabla no cabe en la caché",
        }
    }
}

/// Un `variant` en el código generado: sus variables de rama elegida y forzada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantSite {
    pub function: String,
    /// Número del sitio dentro de la función ([`osir_core::variant_sites`]).
    pub site: usize,
    /// Ramas, contando `else` (la última).
    pub branches: usize,
    pub chosen: String,
    pub forced: String,
}

/// Qué decide un umbral de la tabla de decisiones en ejecución. Solo entran decisiones
/// entre variantes que dan el mismo resultado bit a bit: cualquier valor de la tabla,
/// también uno corrupto, solo cambia la velocidad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableKind {
    /// Bytes de la salida desde los que un bucle que solo transmite datos la escribe con
    /// almacenamientos no temporales (`NT_MIN_BYTES_*`).
    NtMinBytes,
    /// Iteraciones internas mínimas por partición para partir más fino que una por
    /// hilo en un bucle sin `fold` (`PAR_MIN_WORK`).
    ParMinWork,
    /// Trabajo mínimo ponderado de cada partición de un bucle con `fold`
    /// (`PAR_MIN_PART_WORK`): por debajo, el bucle va en un hilo.
    ParMinPartWork,
}

impl TableKind {
    pub fn name(self) -> &'static str {
        match self {
            TableKind::NtMinBytes => "nt_min_bytes",
            TableKind::ParMinWork => "par_min_work",
            TableKind::ParMinPartWork => "par_min_part_work",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            TableKind::NtMinBytes => "bytes de la salida desde los que se escribe sin pasar por la caché",
            TableKind::ParMinWork => "iteraciones por partición para partir más fino que una por hilo",
            TableKind::ParMinPartWork => "trabajo mínimo de cada partición (por debajo, 1 hilo)",
        }
    }

    /// Valores admitidos al cargar una tabla: fuera de rango, la tabla se rechaza.
    pub fn range(self) -> (u64, u64) {
        match self {
            TableKind::NtMinBytes => (0, u64::MAX),
            TableKind::ParMinWork | TableKind::ParMinPartWork => (1, 1 << 40),
        }
    }
}

/// Un umbral de la tabla de decisiones en ejecución: una variable global por sitio, con
/// el valor por defecto del compilador, que el código lee en cada llamada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSite {
    pub function: String,
    /// Orden del sitio dentro de la función.
    pub ordinal: u32,
    pub kind: TableKind,
    pub default: u64,
    /// Clave estable del sitio en la tabla: FNV-1a de `función:orden:tipo`.
    pub key: u64,
    /// Variable global del IR (`@osir_t.<función>.<orden>`).
    pub global: String,
}

/// FNV-1a de 64 bits: claves y huellas de la tabla de decisiones en ejecución.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &c in bytes {
        h ^= c as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub struct GenericLlvmEmitter;

impl GenericLlvmEmitter {
    pub fn emit_function(
        module: &Module,
        func: &FnDecl,
        plan: &FunctionPlan,
    ) -> LResult<LoweredFunction> {
        Self::emit_with_linkage(module, func, plan, "")
    }

    pub(super) fn emit_with_linkage(
        module: &Module,
        func: &FnDecl,
        plan: &FunctionPlan,
        linkage: &str,
    ) -> LResult<LoweredFunction> {
        if let Some(rows) = module.schedules.get(&func.name).and_then(|s| s.graph_rows) {
            let mut lowered = Self::emit_named(module, func, plan, "internal ", &format!("{}.serial",func.name))?;
            if rows.threads > 1 {
                lowered.decls.insert("declare i64 @osir_rt_grouped_parts(i64, i64, i64, ptr, ptr, i64, i64, i64)".into());
            }
            let slices = func.params.iter().filter(|(_, t)|matches!(t,TypeExpr::Slice{..})).count();
            let wrapper = super::graph_shapes::split_rows(&func.name, linkage, rows, lowered.ir.len(), slices - 2);
            lowered.ir.push_str(&wrapper);
            return Ok(lowered);
        }
        Self::emit_named(module, func, plan, linkage, &func.name)
    }

    pub(super) fn emit_named(
        module: &Module, func: &FnDecl, plan: &FunctionPlan, linkage: &str, symbol: &str,
    ) -> LResult<LoweredFunction> {
        let mut em = Em {
            module,
            plan,
            gemm_block: plan.gemm_block,
            fname: func.name.clone(),
            decls: BTreeSet::new(),
            extra: String::new(),
            next: 0,
            nt: None,
            stream_part: None,
            packed_loops: 0,
            rows: None,
            cur_node: None,
            lines: lines::Recorder::start(func.span.line),
            wide: wide_stores::wide_stores(module, func.body),
            checked_dots: HashSet::new(),
            fused_nodes: plan.dot_relu_pairs.iter().flat_map(|&(d, r)| [d, r]).collect(),
            emitted_dot_helpers: [false; 2],
            volumes: declared_volumes(module, func),
            size_spec_active: HashSet::new(),
            size_chain: None,
            size_versions: Vec::new(),
            nt_sites: Vec::new(),
            foreign_args: foreign_args(module, func),
            io_args: io_args(module, func),
            last_alloc: Vec::new(),
            filled: false,
            last_map: None,
            quiet: false,
            loop_extra: Vec::new(),
            across: false,
            // A single-row worker can never reach a full group of rows.
            // Don't count unreachable vector loops against its inline budget.
            whole: module.schedules.get(&func.name).and_then(|s| s.graph_rows)
                .is_some_and(|rows| rows.single_row),
            local_allocs: HashSet::new(),
            alloc_roots: HashMap::new(),
            param_roots: HashMap::new(),
            table_sites: Vec::new(),
            variant_sites: Vec::new(),
            strategies: Vec::new(),
            heap_sites: 0,
            chosen: Vec::new(),
            func,
        };
        let ir = em.gen_fn(func, linkage, symbol).map_err(|e| match em.cur_node {
            Some(n) => e.at(module.node(n).span),
            None => e,
        })? + &em.extra;
        if let Some(r) = em.lines.take() {
            r.finish(&func.name, func.span.line, &ir);
        }
        Ok(LoweredFunction {
            ir,
            decls: em.decls,
            size_versions: em.size_versions.into_iter().map(|(_, v)| v).collect(),
            table_sites: em.table_sites,
            variant_sites: em.variant_sites,
            nontemporal: em.nt_sites,
            strategies: em.strategies,
            heap_sites: em.heap_sites,
        })
    }
}

/// Tamaño mínimo de la salida (bytes) a partir del cual un bucle de slice que solo
/// transmite datos la escribe con almacenamientos no temporales (`!nontemporal`): con
/// datos mayores que la caché se ahorra traer cada línea de `out` antes de escribirla.
/// Medido en Apple M4 (docs/07 §5.7): con hilos compensa desde 8 MiB; con un hilo, por
/// debajo de 16 MiB es hasta un 14 % más lento (la salida aún cabe en la caché L2).
const NT_MIN_BYTES_MT: u64 = 8 << 20;
const NT_MIN_BYTES_1T: u64 = 16 << 20;

/// Tamaño de bloque de la guarda `ChunkedL1` si el plan no fija otro.
const MAX_PARTS: u32 = 64;
/// Iteraciones internas mínimas por partición para partir más fino que una por hilo
/// (ver [`Em::par_grain`]).
const PAR_MIN_WORK: u64 = 65536;

/// Trabajo mínimo de cada partición de un bucle con `fold`, en iteraciones internas
/// ponderadas (ver [`Em::par_grain`]): por debajo, repartir cuesta más de lo que ahorra.
/// Medido en Apple M4 (docs/07 §5.12, `benchmarks/run_mlp_overhead.sh sweep`): con
/// 8 Ki iteraciones o menos en total, repartir pierde frente a 1 hilo (0,07–0,98×);
/// 4 particiones de 8 Ki ganan 1,4–2,5× y 8 de 8 Ki, 2,0–3,2×.
use osir_plan::PAR_MIN_PART_WORK;
// Versiones por tamaño de los bucles de filas: cuáles compensan lo decide
// `osir_plan::SizeVersions::decide` (umbral `SIZE_SPEC_MAX_BYTES`, docs/07 §5.14).

// ---------------------------------------------------------------------------
// Valores
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Mem {
    /// Slice de escalares (`bool` vive en memoria como `i8`).
    Scalar(String),
    /// `record` en AoS: puntero a `%struct.T` (layout C).
    Aos { ptr: String, sty: String },
    /// `record` en SoA: un puntero por campo caliente.
    Soa(Vec<(String, String)>),
    /// Slice comprimido con `float_exp3` (`where compress(R, float_exp3)`): un puntero por
    /// parte del contenedor, en el orden de [`osir_core::compress::FLOAT_EXP3_PARTS`], y
    /// el último índice válido de los escapes (las lecturas lo usan de tope).
    Fe3 { parts: Vec<String>, esc_last: String },
}

impl Mem {
    fn ptrs(&self) -> Vec<String> {
        match self {
            Mem::Scalar(p) | Mem::Aos { ptr: p, .. } => vec![p.clone()],
            Mem::Soa(fs) => fs.iter().map(|(_, p)| p.clone()).collect(),
            Mem::Fe3 { parts, .. } => parts.clone(),
        }
    }

    /// Entero que viaja con los punteros (el tope de escapes de un slice comprimido).
    fn extra(&self) -> Option<&str> {
        match self {
            Mem::Fe3 { esc_last, .. } => Some(esc_last),
            _ => None,
        }
    }

    fn with_extra(self, e: &str) -> Mem {
        match self {
            Mem::Fe3 { parts, .. } => Mem::Fe3 { parts, esc_last: e.to_string() },
            m => m,
        }
    }

    fn with_ptrs(&self, ptrs: &[String]) -> Mem {
        match self {
            Mem::Scalar(_) => Mem::Scalar(ptrs[0].clone()),
            Mem::Aos { sty, .. } => Mem::Aos {
                ptr: ptrs[0].clone(),
                sty: sty.clone(),
            },
            Mem::Soa(fs) => Mem::Soa(
                fs.iter()
                    .zip(ptrs)
                    .map(|((f, _), p)| (f.clone(), p.clone()))
                    .collect(),
            ),
            Mem::Fe3 { esc_last, .. } => Mem::Fe3 {
                parts: ptrs.to_vec(),
                esc_last: esc_last.clone(),
            },
        }
    }
}

#[derive(Debug, Clone)]
struct SliceV {
    /// Nombre OSIR (clave de los hechos de límites).
    name: String,
    elem: TypeExpr,
    len: String,
    mem: Mem,
    attrs: PtrAttrs,
    /// Capacidad `atomic(orden)`: toda lectura es un `load atomic` con ese orden.
    atomic: Option<AtomicOrd>,
}

#[derive(Debug, Clone)]
enum V {
    /// Escalar: registro o constante LLVM + tipo OSIR.
    S(String, TypeExpr),
    Slice(Rc<SliceV>),
    /// Elemento de un slice de `record` (los campos se cargan al usarse): slice, índice y
    /// ruta del subregistro dentro del elemento (vacía para el elemento entero).
    Rec(Rc<SliceV>, String, Vec<String>),
    /// Registro ya cargado: el valor de cada hoja disponible, por ruta relativa.
    RecVal(Rc<Vec<(Vec<String>, V)>>),
    /// Token lineal (`st<R>`, `eff<E>`): no existe en LLVM.
    Tok,
    /// Buffer de `region.alloc` sin usos.
    DeadAlloc,
}

/// Definición de un registro, para el análisis de índices acotados ([`bound_need`]).
/// Los operandos son registros o literales `u64`.
#[derive(Clone, Debug)]
enum IdxDef {
    /// `select(c, x, y)`
    Select(String, String, String),
    /// `x < y` sin signo (`u64.lt(x, y)` o `u64.gt(y, x)`)
    Ult(String, String),
    /// `x >= y` sin signo (`u64.ge(x, y)` o `u64.le(y, x)`)
    Uge(String, String),
    /// `x - 1` (con cualquier semántica: si `x = 0` el índice nunca está dentro)
    Dec(String),
    /// `x + 1` (`u64.add<wrap>(x, 1)`)
    Inc(String),
    /// `u64.min(x, y)`
    Min(String, String),
    /// `u64.max(x, C)`
    MaxConst(String, u64),
    /// `u64.sub<wrap>(u64.max(x, C), C)` (`usub.sat(x, C)`)
    SatSub(String, u64),
    /// `x == y` (`u64.eq(x, y)`)
    Ueq(String, String),
}

impl IdxDef {
    /// La misma definición con los registros cambiados por `f` (`None` si alguno falta).
    fn map(&self, f: impl Fn(&str) -> Option<String>) -> Option<IdxDef> {
        Some(match self {
            IdxDef::Select(c, x, y) => IdxDef::Select(f(c)?, f(x)?, f(y)?),
            IdxDef::Ult(x, y) => IdxDef::Ult(f(x)?, f(y)?),
            IdxDef::Uge(x, y) => IdxDef::Uge(f(x)?, f(y)?),
            IdxDef::Dec(x) => IdxDef::Dec(f(x)?),
            IdxDef::Inc(x) => IdxDef::Inc(f(x)?),
            IdxDef::Min(x, y) => IdxDef::Min(f(x)?, f(y)?),
            IdxDef::MaxConst(x, c) => IdxDef::MaxConst(f(x)?, *c),
            IdxDef::SatSub(x, c) => IdxDef::SatSub(f(x)?, *c),
            IdxDef::Ueq(x, y) => IdxDef::Ueq(f(x)?, f(y)?),
        })
    }
}

/// Qué basta para que un índice acotado esté dentro de su slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Need {
    /// Está dentro siempre.
    Always,
    /// Está dentro si, y solo si, el slice no está vacío.
    NonEmpty,
}

/// Si el registro `i` es un índice acotado de `sv`, qué basta para que esté dentro:
/// `select(i < n, i, n - 1)`, `select(i < n, i, 0)`, `select(i >= n, 0, i)` o
/// `min(i, n - 1)` con `n = len(sv)` están dentro si, y solo si, `sv` no está vacío.
/// Esa comprobación no depende de `i`: en un bucle queda invariante y LLVM la saca de
/// él, y el bucle se puede vectorizar (con la comprobación de `i` no: sale del bucle a
/// la trampa). Atrapa en los mismos casos que comprobar `i < n`.
fn bound_need(b: &Body, sv: &SliceV, i: &str, depth: u32) -> Option<Need> {
    if b.proven.contains(&(sv.name.clone(), i.to_string())) {
        return Some(Need::Always);
    }
    if i == "0" {
        return Some(Need::NonEmpty);
    }
    if depth == 0 {
        return None;
    }
    let need = |r: &str| bound_need(b, sv, r, depth - 1);
    match b.idx_defs.get(i)? {
        IdxDef::Dec(x) if *x == sv.len => Some(Need::NonEmpty),
        // `min(x, y) < n` si `x < n` o `y < n`.
        IdxDef::Min(x, y) => match (need(x), need(y)) {
            (Some(p), Some(q)) => Some(p.min(q)),
            (p, q) => p.or(q),
        },
        IdxDef::Select(c, x, y) => match b.idx_defs.get(c) {
            // `x` solo se elige si `x < n`: basta con `y` (si `y` necesita que `sv` no
            // esté vacío, `x < n` también lo implica).
            Some(IdxDef::Ult(p, l)) if p == x && *l == sv.len => need(y),
            Some(IdxDef::Uge(p, l)) if p == y && *l == sv.len => need(x),
            _ => Some(need(x)?.max(need(y)?)),
        },
        _ => None,
    }
}

/// La definición del nodo `name(args)` que interesa a [`bound_need`], si la tiene.
fn idx_def(b: &Body, name: &str, args: &[Expr]) -> Option<IdxDef> {
    let reg = |e: &Expr| match e {
        Expr::Var(v) => match b.vals.get(v) {
            Some(V::S(r, TypeExpr::Bool | TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
            _ => None,
        },
        Expr::Lit(Literal::UInt(n), _) => Some(n.to_string()),
        _ => None,
    };
    let rs = args.iter().map(reg).collect::<Option<Vec<_>>>()?;
    if name == "select" {
        let [c, x, y] = rs.as_slice() else { return None };
        return Some(IdxDef::Select(c.clone(), x.clone(), y.clone()));
    }
    let ("u64", op) = name.split_once('.')? else { return None };
    match (op, rs.as_slice()) {
        ("lt", [x, y]) => Some(IdxDef::Ult(x.clone(), y.clone())),
        ("gt", [x, y]) => Some(IdxDef::Ult(y.clone(), x.clone())),
        ("ge", [x, y]) => Some(IdxDef::Uge(x.clone(), y.clone())),
        ("le", [x, y]) => Some(IdxDef::Uge(y.clone(), x.clone())),
        ("eq", [x, y]) => Some(IdxDef::Ueq(x.clone(), y.clone())),
        ("add", [x, one]) | ("add", [one, x]) if one == "1" => Some(IdxDef::Inc(x.clone())),
        ("sub", [x, c]) => {
            if let Ok(k) = c.parse::<u64>()
                && let Some(IdxDef::MaxConst(base, mk)) = b.idx_defs.get(x)
                && *mk == k
            {
                return Some(IdxDef::SatSub(base.clone(), k));
            }
            (c == "1").then(|| IdxDef::Dec(x.clone()))
        }
        ("min", [x, y]) => Some(IdxDef::Min(x.clone(), y.clone())),
        ("max", [x, c]) | ("max", [c, x]) if c.parse::<u64>().is_ok() => {
            Some(IdxDef::MaxConst(x.clone(), c.parse::<u64>().ok()?))
        }
        _ => None,
    }
}

/// Estado de la función LLVM en construcción (la principal o un kernel extraído).
#[derive(Default)]
struct Body {
    position_cache: Option<Box<auto_table::Cache>>,
    out: String,
    /// `alloca` que van al principio del bloque de entrada (buffers de `region.alloc`
    /// en la pila: uno por nodo emitido, aunque esté dentro de un bucle).
    entry_allocas: String,
    cur: String,
    vals: HashMap<String, V>,
    /// `(slice, registro índice)` con `índice < len(slice)` ya comprobado.
    proven: HashSet<(String, String)>,
    /// Hechos izados que esperan a que se ligue la variable índice `(slice, var, región)`.
    pending: Vec<(String, String, RegionId)>,
    /// (Slice, variable índice) ya anticipados en el preámbulo del bucle.
    prefetched: Vec<(String, String)>,
    needs_trap: bool,
    /// Profundidad de anidamiento de bucles sobre elementos (`par_*`, `fold`, `theta_seq`,
    /// `par_blocks`; 0 = fuera de bucles de elementos, incluidos bucles `theta_while` de
    /// nivel superior).
    depth: u32,
    /// Profundidad de anidamiento de bucles secuenciales `theta_while`.
    while_depth: u32,
    /// `%n = slice.len(s)` registra `%n -> s`.
    len_of: HashMap<String, String>,
    /// Definición de los registros `u64` y `bool` que sirven para acotar índices
    /// (ver [`bound_need`]).
    idx_defs: HashMap<String, IdxDef>,
    /// Lecturas de `fold` internas cuyas comprobaciones de límites ya cubrió, para todas
    /// las filas, una comprobación izada fuera del bucle de filas
    /// ([`Em::row_hoist_check`]): `(slice, clave)`.
    rows_ok: HashSet<(String, String)>,
    /// Si el próximo producto de bytes puede dar sus sumas sin juntar ([`staged`]).
    lane_sums: byte_dots::LaneSums,
    /// Nodos `u64.mul`/`u64.add` `wrap` que, en la versión del bucle de filas con los
    /// límites ya comprobados, se sabe que no desbordan: se emiten con `nuw`, lo que
    /// permite a LLVM tratar las direcciones como afines en la fila (como en C).
    no_wrap: HashSet<NodeId>,
    /// En el cuerpo de un `theta_seq` que lee su salida: `(slice, lo, iv)`. Leer
    /// `slice[k]` exige `lo <= k < iv` (lo ya escrito en el segmento).
    out_window: Option<(String, String, String)>,
    /// Dentro de una rama de `gamma` que se calcula aunque no se elija
    /// ([`Em::gen_gamma_select`]): el registro `i1` con «falló alguna comprobación».
    /// `trap_unless` lo acumula en vez de saltar.
    spec: Option<String>,
    /// Fallos acumulados del bucle que se está generando ([`branchless`]).
    defer: Option<branchless::Defer>,
    /// Lecturas vecinas ya comprobadas antes del bucle ([`Em::neighbours`]), a la espera de que
    /// el cuerpo ligue su índice: slice, índice, cuerpo, puntero `s + k` y `k`.
    near: Vec<(String, String, RegionId, String, i64)>,
    /// Las que ya lo tienen: `(slice, registro del índice)` → `(s + k, k)`.
    near_at: HashMap<(String, String), (String, i64)>,
    /// Lecturas `s[select(c < k, base + c, 2^64 - 1)]` cuya ventana `[base, base + k)` ya se
    /// sabe que cabe en `s`: `(s, índice)` → `(c < k, base + c)`, en nombres OSIR.
    gates: HashMap<(String, String), (String, String)>,
    /// Bucles cuya copia de siempre se está generando.
    ungated: HashSet<RegionId>,
    /// `fold` de bytes a `f32` que ya van por el bucle de siempre ([`wide_bytes`]).
    plain_folds: HashSet<RegionId>,
    /// Celda de relleno para las lecturas especuladas cuya comprobación falla.
    spec_dummy: Option<String>,
    /// `hint.likely(%c, p)` de las regiones que se están generando: la probabilidad de
    /// que `%c` sea cierta.
    likely: HashMap<String, f64>,
    hint_scope: Option<RegionId>,
    /// Nodos cuyo valor ya está calculado: el `fold` y los índices de un producto de
    /// matrices en su epílogo ([`auto_gemm`]).
    fixed: HashMap<NodeId, V>,
    /// Para buffers por fila en pila dentro de `RowChain`: `slice -> registro base` que
    /// se resta al índice en `elem_ptr` (evita punteros fuera de objeto).
    slice_base_sub: HashMap<String, String>,
    /// `(slice_len_reg, idx_reg) -> k` tal que `idx < usub.sat(len, k)` ya se ha probado.
    proven_tail: HashMap<(String, String), u64>,
    /// Variables de inducción de `theta_while` con `max = lim + 1`: `iv -> lim`.
    bounded_iv: HashMap<String, String>,
    /// Nodos cuyo resultado `u64` ya se demostró dentro de límites para ciertos slices.
    proven_nodes: HashMap<NodeId, Vec<String>>,
}

fn emit(b: &mut Body, line: impl AsRef<str>) {
    let _ = writeln!(b.out, "  {}", line.as_ref());
}

fn block(b: &mut Body, label: &str) {
    let _ = writeln!(b.out, "{label}:");
    b.cur = label.to_string();
}

/// ¿Puede el valor `x` ser el resultado de una `fma`? No, si lo da otra instrucción. Ante
/// la duda, sí. Con `contract` LLVM puede formarla de una suma y un producto.
fn may_be_fma(b: &Body, x: &str) -> bool {
    let def = format!("\n  {x} = ");
    let Some(at) = b.out.rfind(&def) else {
        return true;
    };
    let line = b.out[at + def.len()..].lines().next().unwrap_or_default();
    let plain = ["load ", "fadd ", "fsub ", "fmul ", "fdiv ", "fneg ", "sitofp ", "uitofp ", "fpext ", "fptrunc "];
    // Tampoco las demás funciones de LLVM: `fneg(fabs(fma))` no se funde.
    let other = ["fabs", "sqrt", "floor", "ceil", "minimum", "maximum"];
    let call = line.starts_with("call ") && other.iter().any(|f| line.contains(&format!(" @llvm.{f}.")));
    !(call || plain.iter().any(|p| line.starts_with(p))) || line.contains("contract")
}

fn finish_body(b: &Body, header: &str) -> String {
    let mut s = format!("{header} {{\n");
    match b.out.strip_prefix("entry:\n") {
        Some(rest) if !b.entry_allocas.is_empty() => {
            s.push_str("entry:\n");
            s.push_str(&b.entry_allocas);
            s.push_str(rest);
        }
        _ => s.push_str(&b.out),
    }
    if b.needs_trap {
        s.push_str("trap:\n  call void @llvm.trap()\n  unreachable\n");
    }
    s.push_str("}\n\n");
    s
}

#[derive(Clone, Copy, PartialEq)]
enum LoopKind {
    Map,
    Reduce(ReduceOp),
    Seq,
    For,
    /// `par_compact`: el acumulador es la posición de escritura. Con `write = false`
    /// solo cuenta los elementos marcados.
    Compact { write: bool },
}

/// Vista uniforme de los bucles sobre slices.
#[derive(Clone)]
struct LoopParts {
    kind: LoopKind,
    in_slice: Option<Expr>,
    out_slice: Expr,
    idx_var: String,
    elem_var: Option<String>,
    acc_var: Option<String>,
    init: Option<Expr>,
    acc_ty: Option<TypeExpr>,
    /// Acumuladores 2..k de un `theta_seq` con varios (variable y valor inicial).
    extra_accs: Vec<(String, Expr)>,
    /// `segment = (L, %j)` de un `theta_seq`.
    segment: Option<(Expr, String)>,
    /// `spans = src` de un `theta_seq`: cada vuelta escribe un tramo ([`Em::gen_span_loop`]).
    spans: Option<Expr>,
    body: RegionId,
}

fn loop_parts(kind: &NodeKind) -> Option<LoopParts> {
    Some(match kind {
        NodeKind::ParCompact {
            in_slice,
            out_slice,
            idx_var,
            elem_var,
            body,
            ..
        } => LoopParts {
            kind: LoopKind::Compact { write: true },
            in_slice: Some(in_slice.clone()),
            out_slice: out_slice.clone(),
            idx_var: idx_var.clone(),
            elem_var: Some(elem_var.clone()),
            acc_var: None,
            init: Some(Expr::Lit(Literal::UInt(0), Some(TypeExpr::u64_wrap()))),
            acc_ty: Some(TypeExpr::u64_wrap()),
            extra_accs: Vec::new(),
            segment: None,
            spans: None,
            body: *body,
        },
        NodeKind::ParMap {
            in_slice,
            out_slice,
            idx_var,
            elem_var,
            body,
            ..
        } => LoopParts {
            kind: LoopKind::Map,
            in_slice: Some(in_slice.clone()),
            out_slice: out_slice.clone(),
            idx_var: idx_var.clone(),
            elem_var: Some(elem_var.clone()),
            acc_var: None,
            init: None,
            acc_ty: None,
            extra_accs: Vec::new(),
            segment: None,
            spans: None,
            body: *body,
        },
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
        } => LoopParts {
            kind: LoopKind::Reduce(*op),
            in_slice: Some(in_slice.clone()),
            out_slice: out_slice.clone(),
            idx_var: idx_var.clone(),
            elem_var: Some(elem_var.clone()),
            acc_var: None,
            init: Some(init.clone()),
            acc_ty: Some(acc_ty.clone()),
            extra_accs: Vec::new(),
            segment: None,
            spans: None,
            body: *body,
        },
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
        } => LoopParts {
            kind: LoopKind::Seq,
            in_slice: Some(in_slice.clone()),
            out_slice: out_slice.clone(),
            idx_var: idx_var.clone(),
            elem_var: Some(elem_var.clone()),
            acc_var: Some(acc_vars.first()?.clone()),
            init: Some(inits.first()?.clone()),
            acc_ty: None,
            extra_accs: acc_vars.iter().cloned().zip(inits.iter().cloned()).skip(1).collect(),
            segment: segment.clone(),
            spans: spans.clone(),
            body: *body,
        },
        NodeKind::ParFor {
            out_slice,
            idx_var,
            body,
            ..
        } => LoopParts {
            kind: LoopKind::For,
            in_slice: None,
            out_slice: out_slice.clone(),
            idx_var: idx_var.clone(),
            elem_var: None,
            acc_var: None,
            init: None,
            acc_ty: None,
            extra_accs: Vec::new(),
            segment: None,
            spans: None,
            body: *body,
        },
        _ => return None,
    })
}

/// Vueltas de los bucles que LLVM desenrollaría enteros antes de vectorizarlos. Con menos,
/// desenrollar es mejor: vectoriza el bucle de fuera.
const VECTOR_FIRST: std::ops::RangeInclusive<u64> = 16..=128;

/// Cabecera de un bucle contado abierto por [`Em::loop_begin`].
struct Frame {
    prefetch_mark: usize,
    vector_width: u32,
    interleave: u32,
    l_loop: String,
    l_latch: String,
    l_done: String,
    pre: String,
    /// Bloque del que llega la primera vuelta.
    ph_end: String,
    iv: String,
    iv_next: String,
    ity: &'static str,
    signed: bool,
    hi: String,
    accs: Vec<(String, String, String, &'static str)>, // (phi, next_slot, init, lty)
    /// Vectorizar antes de desenrollar entero.
    vector_first: bool,
    /// Que LLVM no lo desenrolle.
    rolled: bool,
    /// Pocas vueltas que se escriben seguidas, para que compartan lo que leen.
    unrolled: bool,
}

/// Comprobación de límites izable a la cabecera de un bucle.
/// Guarda que se evalúa en el mismo bucle que la ruta rápida: variable, predicado y
/// comprobaciones de límites izables (ver [`Em::eager_guard_hoists`]).
type GuardArg<'a> = Option<(&'a str, &'a BoolExpr, Vec<(Rc<SliceV>, Hoist)>)>;
/// Resultado de generar un bucle: acumulador (si lo hay) y, con guarda, si se cumplió.
type LoopOut = (Option<V>, Option<String>);
/// En `Body::pending`, en vez de un slice: la suma o resta que da ese índice no desborda.
const NO_OVERFLOW: &str = "";
/// Comprobación de filas izada ([`Em::row_hoist_check`]): primera fila que no cabe,
/// lecturas que cubre y nodos que no desbordan en las filas anteriores.
type RowHoist = (String, Vec<(String, String)>, Vec<NodeId>);

#[derive(Clone)]
enum Hoist {
    /// `s[iv]`: basta `hi <= len(s)`.
    Iv,
    /// `s[k]` con `k = base + iv`: si el bucle empieza en 0, `base <= len && hi <= len - base`.
    /// `base_var` es el nombre OSIR de `base`, o su literal.
    Off { base: String, var: String, base_var: String },
    /// `s[k]` con `k = base - iv - back`: las posiciones son seguidas, de la última vuelta a
    /// la primera.
    Rev { base: String, back: u64, var: String },
    /// `s[k]` con `k = base + iv * stride + disp` (`0 <= disp < stride`, `stride >= 2`, bucle desde 0):
    /// `base <= len && hi <= (len - base) / stride`.
    Affine { base: Option<String>, stride: u64, var: String },
    /// `s[k]` con `k = iv * stride + adds`, todo de fuera del bucle. Con `modular` las cuentas
    /// pueden dar la vuelta a 2^64; si no, ninguna vuelta puede desbordar. `safe` son los nodos
    /// que ya no pueden hacerlo si la comprobación se cumple.
    Stride { stride: String, adds: Vec<Addend>, var: String, safe: Vec<String>, modular: bool },
    /// Todo lo que se lee con `var` está en `[base, base + count)`, y `base` y la última posición
    /// se leen seguro. Con `window = Some(m)`, `var` es donde empieza una ventana de `m`.
    Step { base: String, count: u64, var: String, window: Option<u64> },
}

/// Sumando de un índice que no cambia en el bucle: un valor de fuera o el producto de dos, que
/// con `true` para si desborda.
#[derive(Clone)]
struct Addend(String, Option<(String, bool)>);

/// Forma de una rama de contrato apta para la descomposición por bloques.
#[derive(Clone)]
struct Shape {
    lp: LoopParts,
    /// Posición del acumulador en el `yield` de la rama y su tipo final.
    acc_pos: Option<(usize, TypeExpr)>,
    n_results: usize,
}

#[derive(Clone)]
struct ChunkPlan {
    var: String,
    n_reg: String,
    body: BoolExpr,
    fast: Shape,
    fallback: RegionId,
}

/// Cuerpo de un kernel extraído para el runtime paralelo. Se crea uno por bucle al
/// compilar, así que el tamaño de `Loop` no importa y no compensa meterlo en una caja.
#[allow(clippy::large_enum_variant)]
enum Kernel {
    Loop(LoopParts),
    /// `par_blocks`: `%lo..%hi` son números de bloque.
    Blocks(Blocks),
    Tensor(LoopParts, TensorLoop),
    Scan(LoopParts, auto_scan::Scan),
    Table(LoopParts, auto_table::Table),
    /// CHUNK-ABORT dentro de cada hilo: guarda y ruta rápida por bloques sobre el
    /// rango del hilo, en una sola pasada. Si un bloque falla, el hilo marca `abort`
    /// (atómico, compartido) y los demás hilos lo ven al empezar su siguiente bloque.
    Chunked { cp: Box<ChunkPlan>, chunk: u64, abort: String },
    /// `theta_seq` por segmentos: `%lo..%hi` son números de segmento. El hilo que hace
    /// el último deja sus acumuladores finales en `res` (estructura `res_ty`).
    Segments { lp: LoopParts, res: String, res_ty: String },
    /// Producto de matrices ([`auto_gemm`]): empaquetado de B en `bp`, de A en `ap` (solo
    /// con SME) o bloques de A contra los paneles, con el resto del cuerpo como epílogo.
    Gemm { lp: LoopParts, g: Rc<auto_gemm::Gemm>, stage: auto_gemm::Stage, bp: String, ap: Option<String> },
    /// Producto con pesos de 4 bits en paneles ([`auto_gemm::nibble`]): `%lo..%hi` son paneles.
    Nibble { lp: LoopParts, n: Rc<auto_gemm::nibble::Nibble> },
    /// Cadena producto → filas → producto por bloques de filas ([`auto_chain`]), con B de
    /// cada producto ya empaquetado en `bp` y `bp2`.
    Chain { ch: Rc<auto_chain::Chain>, bp: String, bp2: String },
    /// Cadena de reducciones por fila → `theta_seq` segmentado ([`auto_chain`]), con
    /// buffers por fila escalares en pila (un registro por fila, sin heap).
    RowChain { rc: Rc<auto_chain::RowChain> },
}

struct Em<'a> {
    module: &'a Module,
    plan: &'a FunctionPlan,
    /// Active while emitting a GEMM guard and its matching outlined kernels.
    gemm_block: [u64; 3],
    fname: String,
    decls: BTreeSet<String>,
    extra: String,
    next: u32,
    /// Versión del bucle de slice que se está generando: `Some(true)` escribe la
    /// salida con almacenamientos no temporales (ver [`Em::gen_slice_loop_versioned`]).
    nt: Option<bool>,
    /// Parte de un bucle por bloques que se está generando ([`Em::gen_stream_blocks`]).
    stream_part: Option<stream_blocks::Part>,
    /// Bucles reescritos por [`Em::pack_loop`] hasta ahora.
    packed_loops: u32,
    /// Igual para la versión sin comprobaciones de límites por fila
    /// (ver [`Em::row_hoist_check`]).
    rows: Option<bool>,
    /// Nodo que se está generando (para `Body::no_wrap`).
    cur_node: Option<NodeId>,
    /// Línea de OSIR de cada registro, si se pidió ([`lines`]).
    lines: Option<lines::Recorder>,
    /// Escrituras de varios bytes que salen juntas ([`wide_stores`]).
    wide: HashMap<NodeId, wide_stores::WideStore>,    /// Intrínsecos `osir.batch_dot_f32` del nivel superior con forma ya validada.
    checked_dots: HashSet<NodeId>,
    /// Pares producto+ReLU que el plan fusiona (`--fuse-dot-relu`).
    fused_nodes: HashSet<NodeId>,
    emitted_dot_helpers: [bool; 2],
    /// Volumetría declarada con `hint.volume`/`hint.typical_range`, por nombre de
    /// valor (solo nombres ligados una vez en la función, ver
    /// [`osir_plan::declared_volumes`]). Solo recorta: el compilador decide solo lo que
    /// puede decidir al ejecutar.
    volumes: HashMap<String, Volume>,
    /// Tamaños para los que ya se está generando la versión especializada.
    size_spec_active: HashSet<String>,
    /// En la versión compacta: el tamaño y la mayor K que le llega. Un `fold 0..%k`
    /// sobre él se emite desenrollado con una guarda por paso ([`Em::gen_fold_chain`]).
    size_chain: Option<(String, u64)>,
    /// Versiones por tamaño decididas, por `fold` (la primera vez que se decide).
    size_versions: Vec<(NodeId, SizeVersions)>,
    /// Escritura no temporal decidida en cada bucle ([`LoweredFunction::nontemporal`]).
    nt_sites: Vec<NonTemporal>,
    /// Umbrales leídos de la tabla de decisiones en ejecución ([`TableSite`]).
    table_sites: Vec<TableSite>,
    /// Sitios `variant` emitidos ([`VariantSite`]).
    variant_sites: Vec<VariantSite>,
    /// Estrategias elegidas ([`LoweredFunction::strategies`]).
    strategies: Vec<(Span, Strategy)>,
    heap_sites: usize,
    /// Las del nodo que se está generando: [`Em::gen_node`] las anota al acabarlo, aunque
    /// el bucle salga en varias versiones o deje nodos de su cuerpo como el actual.
    chosen: Vec<Strategy>,
    /// La función que se baja.
    func: &'a FnDecl,
    /// Valores pasados a una `foreign.call` en algún punto de la función. Un buffer de
    /// `region.alloc` que se pasa a código externo puede quedar guardado allí, así que
    /// no se libera. (`region.escape` sin más solo cierra el token de la región.)
    foreign_args: HashSet<String>,
    /// Buffers pasados a operaciones `io.*`: se reservan alineados a página con `osir_io_alloc`.
    io_args: HashSet<String>,
    /// Buffers del último `region.alloc` emitido (uno, o uno por hoja en SoA):
    /// `(puntero, en el heap)`. `gen_region` los recoge para liberarlos al final de la
    /// región que los crea.
    last_alloc: Vec<(String, bool)>,
    /// El buffer que se está reservando se escribe entero antes de leerse.
    filled: bool,
    /// Proyección del último `io.map` emitido: `(puntero, longitud)`, para deshacerla al
    /// final de la región que la crea.
    last_map: Option<(String, String)>,
    /// Lo que se genera se repite luego: sin avisos ([`Em::gen_count`]).
    quiet: bool,
    /// Resultados de los acumuladores 2..k del último `theta_seq` con varios.
    loop_extra: Vec<V>,
    /// El bucle que se genera no se parte por filas ([`tiles`]) ni junta varias
    /// ([`row_folds`]): recorre una sola o ya es parte de ese reparto.
    whole: bool,
    /// El bucle que se genera es un producto con las columnas de B seguidas y pocas filas
    /// ([`auto_gemm`]): aunque la suma admita otro orden, va por columnas ([`row_folds`]).
    across: bool,
    /// Buffers de `region.alloc` de la función y sus alias de `region.freeze`: memoria
    /// nueva, disjunta de los parámetros y de los demás buffers locales.
    local_allocs: HashSet<String>,
    /// Punteros base de asignación de cada buffer local y sus derivados (`region.freeze`,
    /// `region.view`, `slice.sub`, `region.split`), para comprobar disjunción real incluso
    /// con `slice.sub` y `reuse(buffers)`.
    alloc_roots: HashMap<String, Vec<String>>,
    /// Parámetro slice original del que procede un slice (él mismo o un derivado).
    param_roots: HashMap<String, String>,
}

/// Marca, en la lista de buffers que se sueltan al final de una región, de una proyección
/// de `io.map` (`"<marca><puntero> <longitud>"`): se deshace con `munmap`, no con `free`.
const UNMAP: &str = "unmap:";

/// Buffers de `region.alloc` con longitud constante de hasta este tamaño van en la pila
/// (un `alloca` en el bloque de entrada y un `memset` donde se crean); el resto, en el
/// heap con `calloc` y `free` al final de la región.
const ALLOC_STACK_MAX_BYTES: u64 = 4096;

/// Only single-row workers call the serial body with a constant row
/// count. Bound the sum of all its f32 workspaces, including alignment.
pub fn row_stack_bytes(policy: &osir_core::Schedule) -> Option<u64> {
    if !policy.graph_rows?.single_row || policy.scratch_limit.is_none() {
        return None;
    }
    let bytes = std::iter::once(&policy.scratch_group)
        .chain(&policy.extra_scratch_groups)
        .try_fold(0u64, |total, group| {
            let count = group.values().copied().try_fold(0u64, u64::checked_add)?;
            total.checked_add(count.checked_mul(4)?.checked_next_multiple_of(16)?)
        })?;
    (bytes > 0 && bytes <= ALLOC_STACK_MAX_BYTES).then_some(bytes)
}

impl<'a> Em<'a> {
    fn err(&self, message: impl Into<String>) -> LowerError {
        LowerError {
            function: self.fname.clone(),
            message: message.into(),
            at: None,
        }
    }

    /// Anota que el nodo de `span` lleva la estrategia `s`.
    fn note(&mut self, span: Span, s: Strategy) {
        en_cpu::estrategia(span, s);
        if !self.strategies.contains(&(span, s)) {
            self.strategies.push((span, s));
        }
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn tmp(&mut self, p: &str) -> String {
        let reg = format!("%{p}{}", self.id());
        if let Some(r) = &mut self.lines {
            r.define(&reg);
        }
        reg
    }

    /// Lo que se genere a partir de aquí sale de `line`. Devuelve la anterior.
    fn at_line(&mut self, line: usize) -> usize {
        self.lines.as_mut().map_or(line, |r| std::mem::replace(&mut r.line, line))
    }

    fn lbl(&mut self, p: &str) -> String {
        format!("{p}{}", self.id())
    }

    fn lty(&self, t: &TypeExpr) -> LResult<&'static str> {
        llvm_ty(t).ok_or_else(|| self.err(format!("type `{t:?}` has no scalar LLVM lowering")))
    }

    fn decl(&mut self, d: String) {
        self.decls.insert(d);
    }

    fn decl_byte_shuffle(&mut self) {
        let intrinsic = byte_shuffle().expect("byte shuffle unavailable");
        self.decl(format!("declare <16 x i8> @{intrinsic}(<16 x i8>, <16 x i8>)"));
        // Standalone IR can be compiled without -march=native. Keep the
        // requirement on the function containing the intrinsic. A native
        // build with SSSE3 can still inline this helper into its caller.
        if intrinsic == "llvm.x86.ssse3.pshuf.b.128" {
            self.decl(r#"define internal <16 x i8> @osir.shuffle.ssse3(<16 x i8> %x, <16 x i8> %idx) "target-features"="+ssse3" {
  %v = call <16 x i8> @llvm.x86.ssse3.pshuf.b.128(<16 x i8> %x, <16 x i8> %idx)
  ret <16 x i8> %v
}"#.into());
        }
    }

    /// `br cond, ok, trap` y continúa en `ok`.
    fn trap_unless(&mut self, b: &mut Body, cond: &str) {
        if let Some(f) = b.spec.clone() {
            // En una rama que quizá no se elige, la condición puede salir de un `poison`
            // (un `cast` fuera de rango, un `nuw` que solo vale en la otra rama): `freeze`
            // lo deja en un `i1` cualquiera, que solo cuenta si la rama se elige.
            let (fz, bad, f2) = (self.tmp("sfz"), self.tmp("sbad"), self.tmp("sfail"));
            emit(b, format!("{fz} = freeze i1 {cond}"));
            emit(b, format!("{bad} = xor i1 {fz}, true"));
            emit(b, format!("{f2} = or i1 {f}, {bad}"));
            b.spec = Some(f2);
            return;
        }
        // Tras un fallo acumulado la condición puede ser `poison`, y saltar con él es UB.
        let frozen = b.defer.is_some().then(|| self.tmp("dfz"));
        if let Some(fz) = &frozen {
            emit(b, format!("{fz} = freeze i1 {cond}"));
        }
        let cond = frozen.as_deref().unwrap_or(cond);
        let ok = self.lbl("ok");
        emit(b, format!("br i1 {cond}, label %{ok}, label %trap"));
        b.needs_trap = true;
        self.decl("declare void @llvm.trap() cold noreturn nounwind".into());
        block(b, &ok);
    }

    // -----------------------------------------------------------------------
    // Función
    // -----------------------------------------------------------------------

    fn gen_fn(&mut self, func: &FnDecl, linkage: &str, symbol: &str) -> LResult<String> {
        let rets: Vec<(usize, TypeExpr)> = func
            .returns
            .iter()
            .enumerate()
            .filter(|(_, (_, t))| !t.is_erased())
            .map(|(i, (_, t))| (i, t.clone()))
            .collect();
        // Con varios resultados no hay ABI de C: es interna, devuelve una estructura de LLVM
        // y solo la llaman otras funciones OSIR.
        let linkage = if func.is_internal() { "internal " } else { linkage };
        let ret_l = self.ret_lty(rets.iter().map(|(_, t)| t))?;

        let mut b = Body::default();
        let mut params = Vec::new();
        // Slices comprimidos: (parámetro, longitudes de las partes) para comprobar la
        // forma del contenedor al entrar.
        let mut compressed: Vec<(String, Vec<String>)> = Vec::new();
        for (pname, pty) in &func.params {
            if pty.is_erased() {
                b.vals.insert(pname.clone(), V::Tok);
                continue;
            }
            match pty {
                TypeExpr::Slice { elem, .. } if let Some(codec) = osir_core::param_codec(func, pname) => {
                    self.param_roots.insert(pname.clone(), pname.clone());
                    let parts = osir_core::codec_parts(codec)
                        .ok_or_else(|| self.err(format!("unknown codec `{codec}`")))?;
                    let a = attr_str(self.plan.param_attrs.get(pname).copied().unwrap_or_default());
                    let (mut ptrs, mut lens) = (Vec::new(), Vec::new());
                    for part in parts {
                        let p = format!("%{pname}.{}", part.name);
                        let l = format!("%{pname}.{}_len", part.name);
                        params.push(format!("ptr {a}{p}"));
                        params.push(format!("i64 {l}"));
                        ptrs.push(p);
                        lens.push(l);
                    }
                    b.vals.insert(
                        pname.clone(),
                        V::Slice(Rc::new(SliceV {
                            name: pname.clone(),
                            elem: (**elem).clone(),
                            len: lens[1].clone(),
                            mem: Mem::Fe3 {
                                parts: ptrs,
                                esc_last: format!("%{pname}.esc_last"),
                            },
                            attrs: self.plan.param_attrs.get(pname).copied().unwrap_or_default(),
                            atomic: None,
                        })),
                    );
                    compressed.push((pname.clone(), lens));
                }
                TypeExpr::Slice { elem, cap, .. } => {
                    self.param_roots.insert(pname.clone(), pname.clone());
                    let attrs = self
                        .plan
                        .param_attrs
                        .get(pname)
                        .copied()
                        .unwrap_or_default();
                    let atomic = match cap {
                        CapMode::Atomic(o) => Some(*o),
                        _ => None,
                    };
                    let mem = self.param_mem(pname, elem)?;
                    let a = attr_str(attrs);
                    for p in mem.ptrs() {
                        params.push(format!("ptr {a}{p}"));
                    }
                    let len = format!("%{pname}_len");
                    params.push(format!("i64 {len}"));
                    b.vals.insert(
                        pname.clone(),
                        V::Slice(Rc::new(SliceV {
                            name: pname.clone(),
                            elem: (**elem).clone(),
                            len,
                            mem,
                            attrs,
                            atomic,
                        })),
                    );
                }
                TypeExpr::Named(name) => {
                    // Scalar leaves in declaration order. The platform ABI for
                    // passing a C struct by value varies by architecture.
                    let leaves = record_leaves(self.module, name)
                        .ok_or_else(|| self.err(format!("invalid record parameter `{pname}`")))?;
                    let mut values = Vec::new();
                    for (i, leaf) in leaves.into_iter().enumerate() {
                        let reg = format!("%{pname}.field.{i}");
                        params.push(format!("{} {reg}", abi_param(self.lty(&leaf.ty)?, &leaf.ty)));
                        values.push((leaf.path, V::S(reg, leaf.ty)));
                    }
                    b.vals.insert(pname.clone(), V::RecVal(Rc::new(values)));
                }
                _ => {
                    let lt = self.lty(pty)?;
                    let reg = format!("%{pname}");
                    params.push(format!("{} {reg}", abi_param(lt, pty)));
                    b.vals.insert(pname.clone(), V::S(reg, pty.clone()));
                }
            }
        }

        block(&mut b, "entry");
        for (pname, lens) in &compressed {
            self.fe3_entry_checks(&mut b, pname, lens);
        }
        // Precondiciones `where len(..)`: el verificador las asume en el cuerpo (p. ej.
        // `len(in) == len(out)` hace seguras las escrituras de un `par_map`), así que un
        // llamador C que las incumpla atrapa aquí en lugar de escribir fuera del buffer.
        for wc in &func.where_clauses {
            if let WhereClause::Nonzero(n) | WhereClause::Index { index: n, .. } = wc {
                let Some(V::S(r, ty)) = b.vals.get(n) else { return Err(self.err(format!("unknown scalar {n}"))) };
                let lt = self.lty(ty)?;
                let (pred, rhs) = if let WhereClause::Index { slice, .. } = wc {
                    let Some(V::Slice(s)) = b.vals.get(slice) else { return Err(self.err(format!("unknown slice {slice}"))) };
                    ("ult", s.len.as_str())
                } else {
                    ("ne", "0")
                };
                let c = self.tmp("pre");
                let check = format!("{c} = icmp {pred} {lt} {r}, {rhs}");
                emit(&mut b, check);
                self.trap_unless(&mut b, &c);
                continue;
            }
            let WhereClause::LenCmp { left, op, right } = wc else {
                continue;
            };
            let len_of = |n: &str| match b.vals.get(n) {
                Some(V::Slice(sv)) => Some(sv.len.clone()),
                _ => None,
            };
            let l = len_of(left)
                .ok_or_else(|| self.err(format!("`where` names unknown slice `{left}`")))?;
            let r = match right {
                LenExpr::LenOf(n) => len_of(n)
                    .ok_or_else(|| self.err(format!("`where` names unknown slice `{n}`")))?,
                LenExpr::Const(c) => c.to_string(),
            };
            let pred = match op {
                CmpOp::Eq => "eq",
                CmpOp::Ne => "ne",
                CmpOp::Lt => "ult",
                CmpOp::Le => "ule",
                CmpOp::Gt => "ugt",
                CmpOp::Ge => "uge",
            };
            let c = self.tmp("pre");
            emit(&mut b, format!("{c} = icmp {pred} i64 {l}, {r}"));
            self.trap_unless(&mut b, &c);
        }
        // Subgrafos densos (spec §6.1): formas validadas antes de la primera escritura.
        self.check_dense_shapes(&mut b, func, rets.is_empty())?;
        if self.can_pack() {
            self.stream_spans(&mut b)?;
        }
        let mut leases = Vec::new();
        if self.plan.dynamic_devices && let Some(s) = self.module.schedules.get(&func.name) {
            for (p, bytes) in &s.device_inputs {
                self.decl("declare ptr @osir_rt_device_borrow(ptr, i64, i64)".into());
                let lease = self.tmp("lease");
                emit(&mut b, format!("{lease} = call ptr @osir_rt_device_borrow(ptr %{p}, i64 %{p}_len, i64 {bytes})"));
                leases.push(lease);
            }
        }
        if self.plan.loop_env {
            self.decl(LOOP_ENV.into());
            emit(&mut b, "call void @osir_rt_entorno(i32 1)");
        }
        let vals = self.gen_region(&mut b, func.body)?;
        if self.plan.loop_env {
            emit(&mut b, "call void @osir_rt_entorno(i32 0)");
        }
        for lease in leases.into_iter().rev() {
            self.decl("declare void @osir_rt_residente_suelta(ptr)".into());
            emit(&mut b, format!("call void @osir_rt_residente_suelta(ptr {lease})"));
        }
        let mut regs = Vec::new();
        for (idx, ty) in &rets {
            let Some(V::S(reg, _)) = vals.get(*idx) else {
                return Err(self.err("function body does not return a scalar where one is declared"));
            };
            regs.push(format!("{} {reg}", self.lty(ty)?));
        }
        match regs.as_slice() {
            [] => emit(&mut b, "ret void"),
            [r] => emit(&mut b, format!("ret {r}")),
            varios => {
                let mut agg = "poison".to_string();
                for (i, r) in varios.iter().enumerate() {
                    let a = self.tmp("ret");
                    emit(&mut b, format!("{a} = insertvalue {ret_l} {agg}, {r}, {i}"));
                    agg = a;
                }
                emit(&mut b, format!("ret {ret_l} {agg}"));
            }
        }
        let header = format!(
            "define {linkage}{ret_l} @{}({}) local_unnamed_addr",
            symbol,
            params.join(", ")
        );
        Ok(finish_body(&b, &header))
    }

    /// Representación en memoria de un parámetro slice según el plan.
    fn param_mem(&mut self, pname: &str, elem: &TypeExpr) -> LResult<Mem> {
        match elem {
            TypeExpr::Named(tname) => {
                let td = self
                    .module
                    .find_type(tname)
                    .cloned()
                    .ok_or_else(|| self.err(format!("unknown record type `{tname}`")))?;
                let leaves = record_leaves(self.module, &td.name).ok_or_else(|| {
                    self.err(format!("record `{tname}` contains itself or a field that is not a scalar or a record"))
                })?;
                match self.plan.record_layouts.get(tname) {
                    Some((ChosenLayout::SoA, hot)) => Ok(Mem::Soa(
                        leaves
                            .iter()
                            .map(Leaf::name)
                            .filter(|f| hot.contains(f))
                            .map(|f| (f.clone(), format!("%{pname}.{f}")))
                            .collect(),
                    )),
                    _ => Ok(Mem::Aos {
                        ptr: format!("%{pname}"),
                        sty: format!("%struct.{tname}"),
                    }),
                }
            }
            t if mem_ty(t).is_some() => Ok(Mem::Scalar(format!("%{pname}"))),
            t => Err(self.err(format!(
                "slice parameter `{pname}` has elements of type `{t:?}`, which have no memory lowering"
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // Regiones y nodos
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // Intrínsecos densos (spec §6)
    // -----------------------------------------------------------------------

    fn dense_ptr(&mut self, b: &mut Body, e: &Expr) -> LResult<(String, String)> {
        let sv = self.slice_of(b, e)?;
        match &sv.mem {
            Mem::Scalar(p) => Ok((p.clone(), sv.len.clone())),
            _ => Err(self.err("dense operations need f32 slices")),
        }
    }

    /// m y dim salen de `slice.len`; se validan todas las matrices antes de escribir
    /// la primera salida. Si una es corta o el producto desborda, la función vuelve sin
    /// escribir.
    fn check_dense_shapes(&mut self, b: &mut Body, func: &FnDecl, void: bool) -> LResult<()> {
        let mut lengths = HashMap::new();
        for &nid in &self.module.region(func.body).nodes {
            let node = self.module.node(nid);
            match &node.kind {
                NodeKind::SliceLen { slice } if node.bindings.len() == 1 => {
                    lengths.insert(node.bindings[0].clone(), slice.clone());
                }
                NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                    let [query, db, scores, Expr::Var(dim), Expr::Var(rows), _, _, _] =
                        args.as_slice()
                    else {
                        return Err(self.err("dense dimensions must be slice lengths"));
                    };
                    if !void
                        || lengths.get(dim) != Some(query)
                        || lengths.get(rows) != Some(scores)
                    {
                        return Err(self.err(
                            "dense graph requires a void ABI, dim=len(query) and m=len(scores)",
                        ));
                    }
                    let (_, d) = self.dense_ptr(b, query)?;
                    let (_, n) = self.dense_ptr(b, scores)?;
                    let (_, size) = self.dense_ptr(b, db)?;
                    let i = nid.0;
                    self.decl("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)".into());
                    emit(b, format!("%shape.{i} = call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {d}, i64 {n})"));
                    emit(b, format!("%count.{i} = extractvalue {{ i64, i1 }} %shape.{i}, 0"));
                    emit(b, format!("%overflow.{i} = extractvalue {{ i64, i1 }} %shape.{i}, 1"));
                    emit(b, format!("%short.{i} = icmp ult i64 {size}, %count.{i}"));
                    emit(b, format!("%invalid.{i} = or i1 %overflow.{i}, %short.{i}"));
                    emit(b, format!("br i1 %invalid.{i}, label %invalid_shape.{i}, label %shape_ok.{i}"));
                    block(b, &format!("invalid_shape.{i}"));
                    emit(b, "ret void");
                    block(b, &format!("shape_ok.{i}"));
                    self.checked_dots.insert(nid);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn emit_relu(&mut self, b: &mut Body, buf: &str, len: &str) {
        self.decl(RELU_HELPER.into());
        if self.plan.dynamic_devices {
            self.decl("declare void @osir_rt_relu(ptr, i64, i64, ptr)".into());
            emit(b, format!("call void @osir_rt_relu(ptr {buf}, i64 {len}, i64 {}, ptr @osir.relu.f32)", self.plan.cpu_threads));
        } else {
            emit(b, format!("call void @osir.relu.f32(ptr {buf}, i64 {len})"));
        }
    }

    fn gen_neural_call(
        &mut self,
        b: &mut Body,
        id: NodeId,
        callee: &str,
        args: &[Expr],
        regions: &[String],
    ) -> LResult<Vec<V>> {
        let tokens = regions.iter().map(|_| V::Tok).collect();
        if callee == RELU_F32 {
            if !self.fused_nodes.contains(&id) {
                let (buf, len) = self.dense_ptr(b, &args[0])?;
                self.emit_relu(b, &buf, &len);
            }
            return Ok(tokens);
        }
        if !self.checked_dots.contains(&id) {
            return Err(self.err("nested batch_dot_f32 is not supported"));
        }
        let fused = self.fused_nodes.contains(&id);
        let name = self.dot_helper(fused);
        let (q, d) = self.dense_ptr(b, &args[0])?;
        let (db, _) = self.dense_ptr(b, &args[1])?;
        let (out, rows) = self.dense_ptr(b, &args[2])?;
        let operands = format!("ptr {q}, ptr {db}, ptr {out}, i64 {rows}, i64 {d}");
        if fused && !self.plan.dot_relu_shapes.is_empty() {
            let plain = self.dot_helper(false);
            self.decl(shape_dispatch(&self.plan.dot_relu_shapes));
            let i = id.0;
            emit(b, format!("%fuse.{i} = call i1 @osir.use.relu(i64 {d}, i64 {rows})"));
            emit(b, format!("br i1 %fuse.{i}, label %fused.{i}, label %separate.{i}"));
            block(b, &format!("fused.{i}"));
            emit(b, format!("call void @{name}({operands})"));
            emit(b, format!("br label %resume.{i}"));
            block(b, &format!("separate.{i}"));
            emit(b, format!("call void @{plain}({operands})"));
            self.emit_relu(b, &out, &rows);
            emit(b, format!("br label %resume.{i}"));
            block(b, &format!("resume.{i}"));
        } else {
            emit(b, format!("call void @{name}({operands})"));
        }
        Ok(tokens)
    }

    fn dot_helper(&mut self, fused: bool) -> String {
        let suffix = if fused { "relu" } else { "plain" };
        let name = format!("osir.{}.{suffix}", self.fname);
        if !self.emitted_dot_helpers[fused as usize] {
            let mut helper = String::new();
            super::emit_batch_dot_f32_llvm(self.plan, &mut helper, Some((&name, fused)));
            self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
            if self.plan.cpu_threads > 1 {
                self.decl("declare void @osir_rt_par_for(i64, i64, ptr, ptr)".into());
            }
            self.decl(helper);
            self.emitted_dot_helpers[fused as usize] = true;
        }
        name
    }

    /// ¿Lo primero que se hace con el buffer `name` de `len` elementos es escribirlo entero, sin
    /// leerlo? Entonces nadie ve sus ceros y no hace falta ponerlos.
    fn filled_first(&self, b: &Body, name: &str, len: &Expr) -> bool {
        fn mentions(m: &Module, kind: &NodeKind, name: &str) -> usize {
            let mut n = 0;
            for_each_expr_in_kind(kind, &mut |e| n += expr_mentions(e, name));
            n + child_regions(kind).into_iter().map(|c| count_var_uses(m, c).get(name).copied().unwrap_or(0)).sum::<usize>()
        }
        fn expr_mentions(e: &Expr, name: &str) -> usize {
            match e {
                Expr::Var(v) => usize::from(v == name),
                Expr::Index(p, q) => expr_mentions(p, name) + expr_mentions(q, name),
                Expr::Field(p, _) => expr_mentions(p, name),
                _ => 0,
            }
        }
        fn owner(m: &Module, rid: RegionId, name: &str) -> Option<(RegionId, usize)> {
            let nodes = &m.region(rid).nodes;
            if let Some(i) = nodes.iter().position(|&n| m.node(n).bindings.first().is_some_and(|x| x == name)) {
                return Some((rid, i));
            }
            nodes.iter().flat_map(|&n| child_regions(&m.node(n).kind)).find_map(|c| owner(m, c, name))
        }
        let m = self.module;
        let Some((rid, at)) = owner(m, m.functions_body_of(&self.fname), name) else { return false };
        let user = m.region(rid).nodes[at + 1..].iter().map(|&n| &m.node(n).kind).find(|k| !matches!(k, NodeKind::SliceLen { .. }) && mentions(m, k, name) > 0);
        let lit = |e: &Expr| if let Expr::Lit(Literal::UInt(n), _) = e { Some(*n) } else { None };
        if let Some(kind @ NodeKind::ParBlocks { count, outs, body, .. }) = user {
            // Por bloques: cada uno se escribe entero, de una vez o por tramos seguidos.
            let Some(o) = outs.iter().find(|o| matches!(&o.slice, Expr::Var(x) if x == name)) else { return false };
            let (Some(count), Some(size), Some(len)) = (lit(count), lit(&o.size), lit(len)) else { return false };
            if mentions(m, kind, name) != 1 || count.checked_mul(size) != Some(len) {
                return false;
            }
            let nodes = &m.region(*body).nodes;
            let whole = |x: &str| {
                let mut u = nodes.iter().map(|&n| &m.node(n).kind).filter(|k| mentions(m, k, x) > 0);
                match (u.next(), u.next()) {
                    (Some(k @ NodeKind::ParFor { .. }), None) => mentions(m, k, x) == 1 && loop_parts(k).is_some_and(|lp| matches!(&lp.out_slice, Expr::Var(o) if o == x) && lp.segment.is_none() && lp.spans.is_none()),
                    _ => false,
                }
            };
            if whole(&o.slice_var) {
                return true;
            }
            let mut parts = Vec::new();
            for &n in nodes {
                let node = m.node(n);
                match &node.kind {
                    NodeKind::SliceSub { slice: Expr::Var(x), at, len } if *x == o.slice_var => match (lit(at), lit(len), node.bindings.first()) {
                        (Some(at), Some(len), Some(part)) if whole(part) => parts.push((at, len)),
                        _ => return false,
                    },
                    k if mentions(m, k, &o.slice_var) > 0 => return false,
                    _ => {}
                }
            }
            parts.sort_unstable();
            return parts.iter().try_fold(0u64, |end, &(at, len)| if at <= end { Some(end.max(at.saturating_add(len))) } else { None }).is_some_and(|end| end >= size);
        }
        let Some(kind @ (NodeKind::ParMap { .. } | NodeKind::ParFor { .. })) = user else { return false };
        let Some(lp) = loop_parts(kind) else { return false };
        if mentions(m, kind, name) != 1 || !matches!(&lp.out_slice, Expr::Var(o) if o == name) || lp.segment.is_some() || lp.spans.is_some() {
            return false;
        }
        // Un `par_map` recorre su entrada: tiene que medir lo mismo que el buffer.
        match &lp.in_slice {
            None => true,
            Some(Expr::Var(x)) => match (b.vals.get(x), len) {
                (Some(V::Slice(sv)), Expr::Var(n)) => matches!(b.vals.get(n), Some(V::S(r, _)) if *r == sv.len),
                (Some(V::Slice(sv)), Expr::Lit(Literal::UInt(n), _)) => sv.len == n.to_string(),
                _ => false,
            },
            Some(_) => false,
        }
    }

    /// `region.alloc<R>(n, T)`: un buffer nuevo de `n` elementos a cero (como el
    /// intérprete). Con longitud constante y pequeña va en la pila; si no, en el heap, y
    /// `gen_region` lo libera al final de la región que lo crea, salvo que se pase a una
    /// `foreign.call`. Si no hay memoria, atrapa.
    fn gen_region_alloc(&mut self, b: &mut Body, name: &str, len: &Expr, elem: &TypeExpr) -> LResult<Vec<V>> {
        let n = self.index_reg(b, len)?;
        // Un buffer que se pasa a `foreign.call` va al heap y no se libera: el código
        // externo puede quedarse el puntero (en la pila quedaría colgando).
        let to_foreign = self.foreign_args.contains(name);
        let page_aligned = self.io_args.contains(name);
        let mem = match elem {
            TypeExpr::Named(tname) => {
                let (size, _) = c_layout(self.module, tname).ok_or_else(|| {
                    self.err(format!("record `{tname}` contains itself or a non-scalar field"))
                })?;
                match self.plan.record_layouts.get(tname) {
                    Some((ChosenLayout::SoA, hot)) => {
                        let leaves = record_leaves(self.module, tname).unwrap_or_default();
                        let mut fields = Vec::new();
                        for l in leaves.iter().filter(|l| hot.contains(&l.name())) {
                            let lt = mem_ty(&l.ty).ok_or_else(|| self.err("non-scalar SoA field"))?;
                            fields.push((l.name(), self.alloc_buffer(b, &n, to_foreign, page_aligned, mem_bytes(lt))));
                        }
                        Mem::Soa(fields)
                    }
                    _ => Mem::Aos {
                        ptr: self.alloc_buffer(b, &n, to_foreign, page_aligned, size),
                        sty: format!("%struct.{tname}"),
                    },
                }
            }
            t => {
                let lt = mem_ty(t).ok_or_else(|| self.err("`region.alloc` of this type is not supported"))?;
                Mem::Scalar(self.alloc_buffer(b, &n, to_foreign, page_aligned, mem_bytes(lt)))
            }
        };
        let sv = SliceV {
            name: name.to_string(),
            elem: elem.clone(),
            len: n,
            mem,
            attrs: PtrAttrs::default(),
            atomic: None,
        };
        Ok(vec![V::Slice(Rc::new(sv)), V::Tok])
    }

    /// Un buffer de `n` elementos de `size` bytes, a cero, y lo apunta en `last_alloc`.
    fn alloc_buffer(&mut self, b: &mut Body, n: &str, to_foreign: bool, page_aligned: bool, size: u64) -> String {
        let ptr = self.tmp("buf");
        let fixed = n
            .parse::<u64>()
            .ok()
            .filter(|&k| !to_foreign && !page_aligned && k.saturating_mul(size) <= ALLOC_STACK_MAX_BYTES);
        self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
        let heap = match fixed {
            Some(k) => {
                let bytes = (k * size).max(1);
                let _ = writeln!(b.entry_allocas, "  {ptr} = alloca i8, i64 {bytes}, align 16");
                if !self.filled {
                    emit(b, format!("call void @llvm.memset.p0.i64(ptr align 16 {ptr}, i8 0, i64 {bytes}, i1 false)"));
                }
                false
            }
            None if page_aligned => {
                self.decl("declare noalias ptr @osir_io_alloc(i64 noundef) nounwind".into());
                let bytes = if size == 1 {
                    n.to_string()
                } else {
                    let bs = self.tmp("bufb");
                    emit(b, format!("{bs} = mul i64 {n}, {size}"));
                    bs
                };
                emit(b, format!("{ptr} = call noalias ptr @osir_io_alloc(i64 {bytes})"));
                let ok = self.tmp("bufok");
                emit(b, format!("{ok} = icmp ne ptr {ptr}, null"));
                self.trap_unless(b, &ok);
                true
            }
            None if self.filled => {
                self.decl(MALLOC.into());
                // Como `calloc`: con más bytes de los que caben en 64 bits no hay memoria.
                self.decl("declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)".into());
                let [z, m, p, bytes, over, fits, ok] = ["bufz", "bufn", "bufm", "bufb", "bufo", "bufok", "bufok"].map(|x| self.tmp(x));
                emit(b, format!("{z} = icmp eq i64 {n}, 0"));
                emit(b, format!("{m} = select i1 {z}, i64 1, i64 {n}"));
                emit(b, format!("{p} = call {{ i64, i1 }} @llvm.umul.with.overflow.i64(i64 {m}, i64 {size})"));
                emit(b, format!("{bytes} = extractvalue {{ i64, i1 }} {p}, 0"));
                emit(b, format!("{over} = extractvalue {{ i64, i1 }} {p}, 1"));
                emit(b, format!("{fits} = xor i1 {over}, true"));
                self.trap_unless(b, &fits);
                emit(b, format!("{ptr} = call noalias ptr @malloc(i64 {bytes})"));
                self.heap_sites += 1;
                emit(b, format!("{ok} = icmp ne ptr {ptr}, null"));
                self.trap_unless(b, &ok);
                true
            }
            None => {
                self.decl(CALLOC.into());
                // `calloc(0, ..)` puede dar NULL: se pide al menos un elemento.
                let z = self.tmp("bufz");
                let m = self.tmp("bufn");
                emit(b, format!("{z} = icmp eq i64 {n}, 0"));
                emit(b, format!("{m} = select i1 {z}, i64 1, i64 {n}"));
                emit(b, format!("{ptr} = call noalias ptr @calloc(i64 {m}, i64 {size})"));
                self.heap_sites += 1;
                let ok = self.tmp("bufok");
                emit(b, format!("{ok} = icmp ne ptr {ptr}, null"));
                self.trap_unless(b, &ok);
                true
            }
        };
        self.last_alloc.push((ptr.clone(), heap));
        ptr
    }

    fn gen_region(&mut self, b: &mut Body, rid: RegionId) -> LResult<Vec<V>> {
        let hints: Vec<(String, f64)> = self
            .module
            .region(rid)
            .hints
            .iter()
            .filter_map(|h| match h {
                Hint::Likely { expr: Expr::Var(v), prob, .. } => Some((v.clone(), *prob)),
                _ => None,
            })
            .collect();
        let parent = b.hint_scope.replace(rid);
        if hints.is_empty() {
            let r = self.gen_region_nodes(b, rid);
            b.hint_scope = parent;
            return r;
        }
        let saved = b.likely.clone();
        b.likely.extend(hints);
        let r = self.gen_region_nodes(b, rid);
        b.likely = saved;
        b.hint_scope = parent;
        r
    }

    fn gen_region_nodes(&mut self, b: &mut Body, rid: RegionId) -> LResult<Vec<V>> {
        let line = self.lines.as_ref().map(|r| r.line);
        let vals = self.gen_region_body(b, rid);
        if let Some(line) = line {
            self.at_line(line);
        }
        vals
    }

    fn gen_region_body(&mut self, b: &mut Body, rid: RegionId) -> LResult<Vec<V>> {
        let nodes = self.module.region(rid).nodes.clone();
        // Buffers de `region.alloc` de esta región que hay que liberar al salir de ella.
        let mut to_free: Vec<(String, String)> = Vec::new();
        // Cadenas producto → filas → producto sobre buffers locales ([`auto_chain`]): el
        // primer bucle genera la cadena entera, y sus buffers grandes no se reservan aquí.
        let mut chain_at: HashMap<NodeId, Rc<auto_chain::Chain>> = HashMap::new();
        let mut row_chain_at: HashMap<NodeId, Rc<auto_chain::RowChain>> = HashMap::new();
        let mut deferred: HashSet<NodeId> = HashSet::new();
        let mut skip: HashSet<NodeId> = HashSet::new();
        let mut occupied: HashSet<NodeId> = HashSet::new();
        if !self.plan.materialize_full && self.plan.auto_gemm && b.depth == 0 && b.while_depth == 0 && b.spec.is_none() {
            for ch in auto_chain::find_chains(self.module, rid) {
                occupied.extend(ch.loops.iter().copied());
                occupied.extend(ch.between.iter().copied());
                occupied.extend(ch.big_allocs.iter().copied());
                deferred.extend(ch.big_allocs.iter().copied());
                skip.extend(ch.loops.iter().skip(1).copied());
                skip.extend(ch.between.iter().copied());
                chain_at.insert(ch.loops[0], ch);
            }
        }
        if !self.plan.materialize_full && b.depth == 0 && b.while_depth == 0 && b.spec.is_none() {
            for rc in auto_chain::find_row_chains(self.module, self.func, rid, &occupied) {
                deferred.extend(rc.per_row_allocs.iter().copied());
                skip.extend(rc.loops.iter().skip(1).copied());
                skip.extend(rc.between.iter().copied());
                row_chain_at.insert(rc.loops[0], rc);
            }
        }
        // A chain emits its entire interval at its first loop. Keep allocations
        // inside that interval (and all deferred buffers) under its ownership.
        // For external allocations the interval is still ordered before/after
        // them, so last-use proofs between external slots remain valid.
        let recycle = self.module.schedules.get(&self.func.name)
            .filter(|s| rid == self.func.body && s.reuse_buffers);
        let mut reserved = HashSet::new();
        if recycle.is_some() {
            for id in deferred.iter().chain(&skip) {
                let node = self.module.node(*id);
                if matches!(node.kind, NodeKind::RegionAlloc { .. }) {
                    reserved.extend(node.bindings.first().cloned());
                }
            }
        }
        // Each live shape has its own owner and offset, including across nested calls.
        let stack_scratch = recycle.and_then(row_stack_bytes).is_some();
        let mut scratch = std::collections::BTreeMap::<usize, (String, u64, u64)>::new();
        let mut nodes = nodes.into_iter();
        while let Some(nid) = nodes.next() {
            if skip.contains(&nid) {
                continue;
            }
            if let Some(ch) = chain_at.remove(&nid) {
                self.note(self.module.node(nid).span, Strategy::Chain);
                for &l in &ch.loops {
                    for name in &self.module.node(l).bindings {
                        b.vals.insert(name.clone(), V::Tok);
                    }
                }
                let to_free_ref = &mut to_free;
                let deferred_ref = &deferred;
                self.gen_chain(b, ch, &mut |em, b, id| em.gen_bind_node(b, rid, id, deferred_ref, to_free_ref))?;
                continue;
            }
            if let Some(rc) = row_chain_at.remove(&nid) {
                self.note(self.module.node(nid).span, Strategy::RowChain);
                for &l in &rc.loops {
                    for name in &self.module.node(l).bindings {
                        b.vals.insert(name.clone(), V::Tok);
                    }
                }
                let to_free_ref = &mut to_free;
                let deferred_ref = &deferred;
                self.gen_row_chain(b, rc, &mut |em, b, id| em.gen_bind_node(b, rid, id, deferred_ref, to_free_ref))?;
                continue;
            }
            let mut node = self.module.node(nid).clone();
            self.cur_node = Some(nid);
            self.at_line(node.span.line);
            let produced = if let Some(v) = b.fixed.get(&nid) {
                vec![v.clone()]
            } else if let Some(policy) = recycle
                && let Some(limit) = policy.scratch_limit
                && let NodeKind::RegionAlloc { len, elem_ty, .. } = &node.kind
                && let Some(name) = node.bindings.first()
                && !reserved.contains(name)
                && let Some((group_id, group, width)) = std::iter::once(&policy.scratch_group)
                    .chain(&policy.extra_scratch_groups).enumerate()
                    .find_map(|(id, g)| g.get(name).map(|w| (id, g, *w)))
            {
                // These graph-generated par_for outputs are fully overwritten.
                // Keep one owner for the slab; aliases never enter to_free.
                let n = self.index_reg(b, len)?;
                let rows = if width == 1 { n.clone() } else {
                    let rows = self.tmp("workspace_rows");
                    emit(b, format!("{rows} = udiv i64 {n}, {width}"));
                    rows
                };
                let ptr = if let Some((base, _, scratch_index)) = scratch.get_mut(&group_id) {
                    let offset = self.tmp("slot_offset");
                    let ptr = self.tmp("slot");
                    emit(b, format!("{offset} = mul i64 {rows}, {scratch_index}"));
                    emit(b, format!("{ptr} = getelementptr float, ptr {base}, i64 {offset}"));
                    *scratch_index += width;
                    ptr
                } else {
                    let count = group.iter().filter(|(n,_)| !reserved.contains(*n))
                        .try_fold(0u64, |sum, (_,w)| sum.checked_add(*w))
                        .ok_or_else(|| self.err("workspace width overflow"))?;
                    let base = self.tmp("scratch");
                    let ok = self.tmp("scratch_ok");
                    if stack_scratch {
                        let _ = writeln!(b.entry_allocas, "  {base} = alloca [{count} x float], align 16");
                        emit(b, format!("{ok} = icmp eq i64 {rows}, 1"));
                    } else {
                        self.decl("declare ptr @osir_rt_scratch_take(i64, i64, i64)".into());
                        emit(b, format!("{base} = call ptr @osir_rt_scratch_take(i64 {rows}, i64 {count}, i64 {limit})"));
                        emit(b, format!("{ok} = icmp ne ptr {base}, null"));
                    }
                    self.trap_unless(b, &ok);
                    scratch.insert(group_id, (base.clone(), limit, width));
                    base
                };
                vec![V::Slice(Rc::new(SliceV {
                    name: name.clone(), elem: elem_ty.clone(), len: n,
                    mem: Mem::Scalar(ptr), attrs: PtrAttrs::default(), atomic: None,
                })), V::Tok]
            } else if let Some(policy) = recycle
                && let NodeKind::RegionAlloc { len, elem_ty, .. } = &node.kind
                && let Some(name) = node.bindings.first()
                && !reserved.contains(name)
                && let Some(src) = policy.buffer_sources.get(name)
                && !reserved.contains(src)
                && let Some(V::Slice(old)) = b.vals.get(src).cloned()
                && old.elem == *elem_ty && matches!(&old.mem, Mem::Scalar(p) if p != "null")
            {
                // Keep the original owner in to_free. This logical region
                // only borrows its storage, so bind_node has nothing to free.
                let n = self.index_reg(b, len)?;
                debug_assert!(self.last_alloc.is_empty());
                vec![V::Slice(Rc::new(SliceV {
                    name: name.clone(), len: n, ..(*old).clone()
                })), V::Tok]
            } else if deferred.contains(&nid) {
                self.chain_placeholder(b, &node)?
            } else if self.can_pack() && b.depth == 0 && b.while_depth == 0 && b.spec.is_none()
                && matches!(node.kind, NodeKind::RegionAlloc { .. })
                && let [work, outer, ..] = nodes.as_slice()
                && let Some((args, written)) = self.pack_blocks(b, rid, &node, *work, *outer)
            {
                node = self.module.node(*outer).clone();
                nodes.nth(1);
                self.note(node.span, Strategy::Pack);
                let call = self.pack_call(args, written);
                let total = self.tmp("packed");
                emit(b, format!("{total} = {call}"));
                vec![V::S(total, TypeExpr::u64_wrap()), V::Tok, V::Tok, V::Tok, V::Tok, V::Tok]
            } else if let NodeKind::Gamma { cond, then_region, else_region } = &node.kind
                && let Some(&next) = nodes.as_slice().first()
                && let Some(add) = self.gamma_add(b, &node.bindings, *then_region, *else_region, next)
            {
                let (c, _) = self.eval_scalar(b, cond, Some(&TypeExpr::Bool))?;
                let vals = self.gen_branches(b, &c, *then_region, *else_region, "gamma", Some(add))?;
                node.bindings.extend_from_slice(&self.module.node(next).bindings);
                nodes.next();
                vals
            } else if let NodeKind::PrimOp { name, .. } = &node.kind
                && name == "u64.add"
                && let Some(vals) = self.four_bytes(b, &node, nodes.as_slice())
            {
                for id in nodes.by_ref().take(6) {
                    node.bindings.extend_from_slice(&self.module.node(id).bindings);
                }
                vals
            } else if let NodeKind::Cast { .. } = node.kind
                && let [inc, high, ..] = nodes.as_slice()
                && let Some(vals) = self.byte_pair(b, &node, *inc, *high)
            {
                node.bindings.extend_from_slice(&self.module.node(*inc).bindings);
                node.bindings.extend_from_slice(&self.module.node(*high).bindings);
                nodes.nth(1);
                vals
            } else {
                self.gen_node(b, &node)?
            };
            self.bind_node(b, rid, &node, produced, &mut to_free)?;
        }
        let term = self.module.region(rid).term.clone();
        let exprs = terminator_exprs(&term);
        if let Some(name) = to_free.iter().map(|(n, _)| n).find(|n| exprs.iter().any(|e| matches!(e, Expr::Var(v) if v == *n))) {
            return Err(self.err(format!(
                "`region.alloc` buffer `{name}` cannot leave the region that allocates it"
            )));
        }
        let vals = exprs.into_iter().map(|e| self.eval(b, e, None)).collect::<LResult<Vec<V>>>()?;
        for (base, limit, _) in scratch.into_values() {
            if stack_scratch { continue; }
            self.decl("declare void @osir_rt_scratch_give(ptr, i64)".into());
            emit(b, format!("call void @osir_rt_scratch_give(ptr {base}, i64 {limit})"));
        }
        for (_, ptr) in to_free {
            self.free_buffer(b, &ptr);
        }
        Ok(vals)
    }

    /// Liga los valores de un nodo ya generado (y apunta sus buffers de `region.alloc`
    /// para liberarlos al salir de la región).
    fn bind_node(&mut self, b: &mut Body, rid: RegionId, node: &Node, produced: Vec<V>, to_free: &mut Vec<(String, String)>) -> LResult<()> {
        if let NodeKind::RegionFreeze { slice: Expr::Var(src), .. } | NodeKind::RegionView { slice: Expr::Var(src), .. } = &node.kind {
            if self.local_allocs.contains(src) {
                self.local_allocs.insert(node.bindings[0].clone());
            }
            if let Some(root) = self.alloc_roots.get(src).cloned() {
                self.alloc_roots.insert(node.bindings[0].clone(), root);
            }
            if let Some(proot) = self.param_roots.get(src).cloned() {
                self.param_roots.insert(node.bindings[0].clone(), proot);
            }
        }
        if let NodeKind::SliceSub { slice: Expr::Var(src), .. } = &node.kind {
            if let Some(root) = self.alloc_roots.get(src).cloned() {
                self.alloc_roots.insert(node.bindings[0].clone(), root);
            }
            if let Some(proot) = self.param_roots.get(src).cloned() {
                self.param_roots.insert(node.bindings[0].clone(), proot);
            }
        }
        if let NodeKind::RegionSplit { slice: Expr::Var(src), .. } = &node.kind {
            let root = self.alloc_roots.get(src).cloned();
            let proot = self.param_roots.get(src).cloned();
            for dst in node.bindings.iter().take(2) {
                if let Some(r) = &root {
                    self.alloc_roots.insert(dst.clone(), r.clone());
                }
                if let Some(p) = &proot {
                    self.param_roots.insert(dst.clone(), p.clone());
                }
            }
        }
        if let NodeKind::Io { op: IoOp::Map | IoOp::MapOut, .. } = node.kind
            && let Some((ptr, len)) = self.last_map.take()
        {
            self.local_allocs.insert(node.bindings[0].clone());
            if let Some(V::Slice(sv)) = produced.first() {
                self.alloc_roots.insert(node.bindings[0].clone(), sv.mem.ptrs());
            }
            to_free.push((node.bindings[0].clone(), format!("{UNMAP}{ptr} {len}")));
        }
        if matches!(node.kind, NodeKind::RegionAlloc { .. }) {
            self.local_allocs.insert(node.bindings[0].clone());
            if let Some(V::Slice(sv)) = produced.first() {
                self.alloc_roots.insert(node.bindings[0].clone(), sv.mem.ptrs());
            }
            let bufs = std::mem::take(&mut self.last_alloc);
            if !self.foreign_args.contains(&node.bindings[0]) {
                for (ptr, heap) in bufs {
                    if heap {
                        to_free.push((node.bindings[0].clone(), ptr));
                    }
                }
            }
        }
        if produced.len() < node.bindings.len() {
            return Err(self.err(format!(
                "node binds {} values but its lowering produced {}",
                node.bindings.len(),
                produced.len()
            )));
        }
        for (name, v) in node.bindings.iter().zip(produced) {
            if let V::S(reg, _) = &v {
                let mut i = 0;
                while i < b.pending.len() {
                    if b.pending[i].1 == *name && b.pending[i].2 == rid {
                        let (s, _, _) = b.pending.remove(i);
                        if let Some(k) = b.near.iter().position(|(t, v, r, ..)| *t == s && v == name && *r == rid) {
                            let (.., p, k) = b.near.swap_remove(k);
                            b.near_at.insert((s.clone(), reg.clone()), (p, k));
                        }
                        b.proven.insert((s, reg.clone()));
                    } else {
                        i += 1;
                    }
                }
                if let Some(cur) = self.cur_node
                    && let Some(sls) = b.proven_nodes.get(&cur)
                {
                    for s in sls {
                        b.proven.insert((s.clone(), reg.clone()));
                    }
                }
            }
            b.vals.insert(name.clone(), v);
        }
        Ok(())
    }

    /// Genera y liga un nodo de en medio de una cadena ([`auto_chain`]).
    fn gen_bind_node(&mut self, b: &mut Body, rid: RegionId, nid: NodeId, deferred: &HashSet<NodeId>, to_free: &mut Vec<(String, String)>) -> LResult<()> {
        let node = self.module.node(nid).clone();
        self.cur_node = Some(nid);
        let produced = if deferred.contains(&nid) { self.chain_placeholder(b, &node)? } else { self.gen_node(b, &node)? };
        self.bind_node(b, rid, &node, produced, to_free)
    }

    /// Un buffer grande de una cadena: solo su longitud (sin memoria; la ruta fusionada lo
    /// cambia por su bloque y la de siempre lo reserva).
    fn chain_placeholder(&mut self, b: &mut Body, node: &Node) -> LResult<Vec<V>> {
        let NodeKind::RegionAlloc { len, elem_ty, .. } = &node.kind else {
            return Err(self.err("chain buffer is not a `region.alloc`"));
        };
        let n = self.index_reg(b, len)?;
        let sv = SliceV {
            name: node.bindings[0].clone(),
            elem: elem_ty.clone(),
            len: n,
            mem: Mem::Scalar("null".to_string()),
            attrs: PtrAttrs::default(),
            atomic: None,
        };
        Ok(vec![V::Slice(Rc::new(sv)), V::Tok])
    }

    /// Reserva y devolución de los búferes de un producto (paneles, bloques de una cadena).
    /// Con hilos, de la caché del proceso. Con uno, de otra del hilo que llama: con `malloc`,
    /// glibc devolvía la memoria al sistema en cada llamada si había dos temporales grandes,
    /// y en la del proceso se estorban los hilos que llaman a la vez.
    fn pack_fns(&mut self) -> (&'static str, &'static str) {
        if self.plan.cpu_threads > 1 {
            self.decl("declare noalias ptr @osir_rt_scratch_alloc(i64 noundef) nounwind".into());
            self.decl("declare void @osir_rt_scratch_free(ptr nocapture noundef) nounwind".into());
            return ("@osir_rt_scratch_alloc", "@osir_rt_scratch_free");
        }
        self.decl("declare noalias ptr @osir_rt_pack_alloc(i64 noundef) nounwind".into());
        self.decl("declare void @osir_rt_pack_free(ptr nocapture noundef) nounwind".into());
        ("@osir_rt_pack_alloc", "@osir_rt_pack_free")
    }

    fn free_buffer(&mut self, b: &mut Body, ptr: &str) {
        if let Some(rest) = ptr.strip_prefix(UNMAP) {
            let (p, len) = rest.split_once(' ').expect("io.map records pointer and length");
            self.decl("declare void @osir_io_unmap(ptr, i64) nounwind".into());
            emit(b, format!("call void @osir_io_unmap(ptr {p}, i64 {len})"));
            return;
        }
        self.decl(FREE.into());
        emit(b, format!("call void @free(ptr {ptr})"));
    }

    fn gen_node(&mut self, b: &mut Body, node: &Node) -> LResult<Vec<V>> {
        let outer = self.chosen.len();
        let line = self.at_line(node.span.line);
        let vals = self.gen_node_kind(b, node).map_err(|e| e.at(node.span))?;
        self.at_line(line);
        for s in self.chosen.split_off(outer) {
            self.note(node.span, s);
        }
        Ok(vals)
    }

    /// Los punteros de `sv` `k` elementos más allá: uno, o uno por hoja caliente en SoA.
    fn ptrs_at(&mut self, b: &mut Body, sv: &SliceV, k: &str) -> LResult<Vec<String>> {
        let tails: Vec<(String, String)> = match &sv.mem {
            Mem::Scalar(p) => {
                vec![(mem_ty(&sv.elem).ok_or_else(|| self.err("non-scalar slice element"))?.to_string(), p.clone())]
            }
            Mem::Aos { ptr, sty } => vec![(sty.clone(), ptr.clone())],
            Mem::Fe3 { .. } => return Err(self.err("a compressed slice cannot be split")),
            Mem::Soa(fields) => {
                let leaves = self.slice_leaves(sv)?;
                fields
                    .iter()
                    .map(|(name, p)| {
                        let ty = leaves
                            .iter()
                            .find(|l| l.name() == *name)
                            .and_then(|l| mem_ty(&l.ty))
                            .ok_or_else(|| self.err(format!("unknown SoA field `{name}`")))?;
                        Ok((ty.to_string(), p.clone()))
                    })
                    .collect::<LResult<_>>()?
            }
        };
        let mut ptrs = Vec::new();
        for (ty, p) in tails {
            let q = self.tmp("tail");
            emit(b, format!("{q} = getelementptr inbounds {ty}, ptr {p}, i64 {k}"));
            ptrs.push(q);
        }
        Ok(ptrs)
    }

    fn gen_node_kind(&mut self, b: &mut Body, node: &Node) -> LResult<Vec<V>> {
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                let s = fmt_llvm_lit(lit, ty)
                    .ok_or_else(|| self.err(format!("literal {lit:?} cannot have type {ty:?}")))?;
                Ok(vec![V::S(s, ty.clone())])
            }
            NodeKind::SliceLen { slice } => {
                let sv = self.slice_of(b, slice)?;
                if let Some(bnd) = node.bindings.first() {
                    b.len_of.insert(bnd.clone(), sv.name.clone());
                }
                Ok(vec![V::S(sv.len.clone(), TypeExpr::u64_wrap())])
            }
            NodeKind::SliceSub { slice, at, len } => {
                let sv = self.slice_of(b, slice)?;
                let (k, n) = (self.index_reg(b, at)?, self.index_reg(b, len)?);
                let mut ok = self.tmp("sub");
                if n.parse::<u64>().is_ok_and(|n| n > 0) {
                    // Con el tamaño fijo basta una comparación, `k < len + 1 - n`, y lo de la
                    // derecha no cambia dentro de un bucle. Una longitud nunca es el máximo.
                    let (up, end) = (self.tmp("up"), self.tmp("end"));
                    self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
                    emit(b, format!("{up} = add nuw i64 {}, 1", sv.len));
                    emit(b, format!("{end} = call i64 @llvm.usub.sat.i64(i64 {up}, i64 {n})"));
                    emit(b, format!("{ok} = icmp ult i64 {k}, {end}"));
                } else {
                    emit(b, format!("{ok} = icmp ule i64 {k}, {}", sv.len));
                    self.trap_unless(b, &ok);
                    let rest = self.tmp("rest");
                    emit(b, format!("{rest} = sub nuw i64 {}, {k}", sv.len));
                    ok = self.tmp("sub");
                    emit(b, format!("{ok} = icmp ule i64 {n}, {rest}"));
                }
                self.trap_unless(b, &ok);
                let ptrs = self.ptrs_at(b, &sv, &k)?;
                // El tramo y el slice del que sale son la misma memoria. Si se puede escribir, un
                // bucle que use los dos no puede recibirlos como `noalias`.
                let mut attrs = sv.attrs;
                if !attrs.readonly && attrs.noalias {
                    attrs.noalias = false;
                    if let Expr::Var(x) = slice {
                        b.vals.insert(x.clone(), V::Slice(Rc::new(SliceV { attrs, ..(*sv).clone() })));
                    }
                }
                let name = node.bindings.first().cloned().unwrap_or_else(|| format!("{}.s", sv.name));
                let part =
                    SliceV { name, elem: sv.elem.clone(), len: n, mem: sv.mem.with_ptrs(&ptrs), attrs, atomic: sv.atomic };
                Ok(vec![V::Slice(Rc::new(part))])
            }
            NodeKind::PrimOp { name, sem, args } => {
                let v = self.gen_primop(b, name, sem.as_ref(), args)?;
                if let V::S(reg, _) = &v
                    && reg.starts_with('%')
                    && let Some(d) = idx_def(b, name, args)
                {
                    b.idx_defs.insert(reg.clone(), d);
                }
                Ok(vec![v])
            }
            NodeKind::Cast { target_ty, value } => {
                let (v, src) = self.eval_scalar(b, value, Some(target_ty))?;
                Ok(vec![V::S(self.gen_cast(b, &v, &src, target_ty)?, target_ty.clone())])
            }
            NodeKind::FieldGet { base, field } => {
                let v = self.eval(b, base, None)?;
                Ok(vec![self.field_of(b, v, field)?])
            }
            NodeKind::ForeignCall { callee, args, .. } if callee == COUNT => {
                self.gen_count(b, args)?;
                Ok(vec![])
            }
            NodeKind::ForeignCall { callee, args, lend, .. } => {
                let mut r = self.gen_foreign_call(b, callee, args)?;
                r.extend(lend.iter().map(|_| V::Tok));
                Ok(r)
            }
            NodeKind::Io { op, args, .. } => self.gen_io(b, node, *op, args),
            NodeKind::Call {
                callee,
                args,
                region_args,
                ..
            } if callee == BATCH_DOT_F32 || callee == RELU_F32 => {
                let id = self.cur_node.ok_or_else(|| self.err("neural call outside a region"))?;
                self.gen_neural_call(b, id, callee, args, region_args)
            }
            NodeKind::Call { callee, args, lend, .. } => {
                let mut r = self.gen_call(b, callee, args)?;
                r.extend(lend.iter().map(|_| V::Tok));
                Ok(r)
            }
            NodeKind::Gamma {
                cond,
                then_region,
                else_region,
            } => {
                let (c, cty) = self.eval_scalar(b, cond, Some(&TypeExpr::Bool))?;
                if cty != TypeExpr::Bool {
                    return Err(self.err("gamma condition must be `bool`"));
                }
                // Sin saltos solo si el autor dice que la condición es difícil de predecir
                // (`hint.likely(%c, p)` con p entre 0,15 y 0,85): con una rama casi
                // siempre igual, el salto bien predicho es más barato que calcular las dos
                // (docs/07 §5.25).
                let probability = match cond {
                    Expr::Var(v) => b.likely.get(v).copied(),
                    _ => None,
                }.or_else(|| {
                    if self.plan.cpu_hints_off.is_some() || self.plan.target != osir_plan::TargetDevice::Cpu { return None; }
                    osir_plan::selectivity(self.module, self.func, b.hint_scope.unwrap_or(self.func.body), cond)
                });
                let unpredictable = probability.is_some_and(|p| (SPEC_MIN_P..=1.0 - SPEC_MIN_P).contains(&p));
                if unpredictable && self.gamma_speculable(b, *then_region, *else_region) {
                    return self.gen_gamma_select(b, &c, *then_region, *else_region);
                }
                self.gen_branches(b, &c, *then_region, *else_region, "gamma", None)
            }
            // Las ramas de `alt` son equivalentes por su esquema verificado: sin regla
            // se usa la primera.
            NodeKind::Alt { branches, select: Some(sel), .. } => self.gen_alt_select(b, branches, sel),
            NodeKind::Variant { arms, otherwise, once } => self.gen_variant(b, arms, *otherwise, *once),
            NodeKind::Alt { branches, .. } => {
                let first = *branches
                    .first()
                    .ok_or_else(|| self.err("`alt` without branches"))?;
                self.gen_region(b, first)
            }
            NodeKind::Contract {
                tag,
                pred,
                fast,
                fallback,
                ..
            } => self.gen_contract(b, *tag, pred, *fast, *fallback),
            NodeKind::ThetaSeq { .. } => {
                // Los acumuladores de estado (tokens) no son valores LLVM: el cuerpo los
                // ve como `V::Tok` y sus `load`/`store` van en el orden del programa.
                let lp = loop_parts(&node.kind).expect("loop node");
                let (lp, toks) = self.strip_token_accs(b, lp);
                let vals: Vec<V> = if lp.segment.is_some() {
                    self.gen_theta_segmented(b, &lp)?
                } else if !lp.extra_accs.is_empty() || self.loop_reads_out(&lp) || lp.spans.is_some() {
                    // Varios acumuladores o lecturas de la salida: un solo bucle, sin
                    // versiones (siempre en serie).
                    let first = self.gen_slice_loop(b, &lp, None, None, None)?;
                    let mut v: Vec<V> = first.into_iter().collect();
                    v.append(&mut self.loop_extra);
                    v
                } else if self.plan.auto_scan && b.depth == 0 && b.while_depth == 0 && (toks == [true, false] || toks == [true])
                    && let Some(table) = self.prove_table(b, &lp, &node.kind)
                {
                    let total = self.slice_of(b, lp.in_slice.as_ref().unwrap())?.len.clone();
                    let init = lp.init.as_ref().map(|_| ("0".into(), TypeExpr::u64_wrap(), ReduceOp::Add));
                    let strategy = match table.op {
                        auto_table::Operation::Histogram { .. } => Strategy::Histogram,
                        auto_table::Operation::Positions { .. } => Strategy::LastPosition,
                    };
                    let kernel = Kernel::Table(lp.clone(), table);
                    match self.outline_full(b, kernel, &total, init, Some("1".into()), None)? {
                        Some((v, _)) => {
                            self.chosen.push(strategy);
                            v.into_iter().collect()
                        }
                        None => self.gen_slice_loop(b, &lp, None, None, None)?.into_iter().collect(),
                    }
                } else if self.plan.auto_scan && b.depth == 0 && b.while_depth == 0 && toks == [false]
                    && let NodeKind::ThetaSeq { in_region, out_region, .. } = &node.kind
                    && let Some(v) = self.try_auto_scan(b, &lp, in_region, out_region)?
                {
                    self.chosen.push(Strategy::Scan);
                    vec![v]
                } else {
                    self.gen_loop_maybe_parallel(b, &lp)?.into_iter().collect()
                };
                let mut it = vals.into_iter();
                let mut out = Vec::new();
                for tok in toks {
                    out.push(if tok { V::Tok } else { it.next().ok_or_else(|| self.err("theta_seq lost an accumulator"))? });
                }
                out.extend([V::Tok, V::Tok]);
                Ok(out)
            }
            NodeKind::ParMap { .. }
            | NodeKind::ParMapReduce { .. }
            | NodeKind::ParFor { .. } => {
                let lp = loop_parts(&node.kind).expect("loop node");
                let matrix = self.plan.auto_gemm && b.depth == 0 && b.spec.is_none();
                let gemm = if matrix && self.try_tensor_loop(b, &lp)? {
                    true
                } else if matrix && self.try_nibble(b, &lp)? {
                    self.chosen.push(Strategy::Nibble);
                    true
                } else if matrix && self.try_gemm(b, &lp)? {
                    self.chosen.push(Strategy::Gemm);
                    true
                } else {
                    false
                };
                let acc = if gemm { None } else { self.gen_loop_maybe_parallel(b, &lp)? };
                let mut out = Vec::new();
                if let Some(a) = acc {
                    out.push(a);
                }
                let toks = if lp.kind == LoopKind::For { 1 } else { 2 };
                out.extend(std::iter::repeat_n(V::Tok, toks));
                Ok(out)
            }
            NodeKind::ParCompact { .. } => {
                let lp = loop_parts(&node.kind).expect("loop node");
                let n = self.gen_compact(b, &lp)?;
                Ok(vec![n, V::Tok, V::Tok])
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
                let mut out = vec![self.gen_fold(b, *op, acc_ty, start, end, init, idx_var, *body)?];
                out.extend(lend.iter().map(|_| V::Tok));
                Ok(out)
            }
            NodeKind::ParBlocks { count, outs, idx_var, body } => {
                self.gen_blocks(b, &Blocks { count: count.clone(), outs: outs.clone(), idx_var: idx_var.clone(), body: *body })?;
                Ok(outs.iter().map(|_| V::Tok).collect())
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                self.gen_theta_while(b, max, inits, idx_var, acc_vars, *body)
            }
            NodeKind::Load { slice, index, .. } => {
                let sv = self.slice_of(b, slice)?;
                let idx = self.index_reg(b, index)?;
                self.check_bounds(b, &sv, &idx);
                if b.position_cache.as_ref().is_some_and(|c| c.table == sv.name) {
                    return self.cached_load(b, &sv, &idx);
                }
                // Un `load` de registro lee ya todas sus hojas: si se leyeran al usarse, una
                // escritura en medio al mismo slice cambiaría el valor leído. LLVM quita
                // las lecturas que no se usan.
                let v = if matches!(sv.elem, TypeExpr::Named(_)) {
                    self.load_record(b, &sv, &idx)?
                } else {
                    self.load_at(b, &sv, None, &idx)?
                };
                Ok(vec![v, V::Tok])
            }
            NodeKind::Store {
                slice,
                index,
                value,
                ..
            } => {
                if let Some(done) = self.wide_store(b, slice)? {
                    return Ok(done);
                }
                let sv = self.slice_of(b, slice)?;
                let idx = self.index_reg(b, index)?;
                self.check_bounds(b, &sv, &idx);
                if b.position_cache.as_ref().is_some_and(|c| c.table == sv.name) {
                    return self.cached_store(b, &sv, &idx, value);
                }
                let elem = sv.elem.clone();
                if matches!(elem, TypeExpr::Named(_)) {
                    let v = self.eval(b, value, Some(&elem))?;
                    self.store_record(b, &sv, &idx, &v, false)?;
                } else {
                    let (v, vty) = self.eval_scalar(b, value, Some(&elem))?;
                    self.store_at(b, &sv, &idx, &v, &vty, false)?;
                }
                Ok(vec![V::Tok])
            }
            NodeKind::RegionEscape { .. } | NodeKind::RegionJoin { .. } | NodeKind::RegionUnview { .. } => Ok(vec![V::Tok]),
            // El mismo buffer con otro nombre: solo se lee a partir de aquí.
            NodeKind::RegionFreeze { slice, .. } => {
                let sv = self.slice_of(b, slice)?;
                let name = node.bindings.first().cloned().unwrap_or_else(|| sv.name.clone());
                let attrs = PtrAttrs { readonly: true, writeonly: false, ..sv.attrs };
                Ok(vec![V::Slice(Rc::new(SliceV { name, attrs, ..(*sv).clone() })), V::Tok])
            }
            // El nombre sale del contenido, así que un texto repetido está una sola vez. Alineado
            // a 16 para poder mirarlo con otro tipo.
            NodeKind::RegionBytes { data, .. } => {
                let hash = data.iter().fold(0x6c62272e07bb014262b821756295c58d_u128, |h, &c| {
                    (h ^ u128::from(c)).wrapping_mul(0x0000000001000000000000000000013b)
                });
                let ptr = format!("@.osir.bytes.{hash:032x}");
                let text: String = data
                    .iter()
                    .map(|&c| if c.is_ascii_graphic() && c != b'"' && c != b'\\' || c == b' ' { char::from(c).to_string() } else { format!("\\{c:02X}") })
                    .collect();
                self.decl(format!("{ptr} = private unnamed_addr constant [{} x i8] c\"{text}\", align 16", data.len()));
                let sv = SliceV {
                    name: node.bindings.first().cloned().unwrap_or_default(),
                    elem: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
                    len: data.len().to_string(),
                    mem: Mem::Scalar(ptr),
                    attrs: PtrAttrs { noalias: true, readonly: true, writeonly: false },
                    atomic: None,
                };
                Ok(vec![V::Slice(Rc::new(sv)), V::Tok])
            }
            // La misma memoria con elementos de otro tamaño: tiene que caber un número entero de
            // ellos y empezar alineada. De mayor a menor siempre se cumple.
            NodeKind::RegionView { slice, elem_ty, .. } => {
                let sv = self.slice_of(b, slice)?;
                let Mem::Scalar(p) = &sv.mem else {
                    return Err(self.err("`region.view` needs a plain slice"));
                };
                let (Some(from), Some(to)) = (sv.elem.view_bytes(), elem_ty.view_bytes()) else {
                    return Err(self.err("`region.view` of this type is not supported"));
                };
                let mut len = sv.len.clone();
                if to < from {
                    len = self.tmp("vwn");
                    emit(b, format!("{len} = mul nuw i64 {}, {}", sv.len, from / to));
                } else if to > from {
                    let (addr, low, rest, bad, ok) =
                        (self.tmp("vwa"), self.tmp("vwl"), self.tmp("vwr"), self.tmp("vwb"), self.tmp("vwok"));
                    emit(b, format!("{addr} = ptrtoint ptr {p} to i64"));
                    emit(b, format!("{low} = and i64 {addr}, {}", to - 1));
                    emit(b, format!("{rest} = and i64 {}, {}", sv.len, to / from - 1));
                    emit(b, format!("{bad} = or i64 {low}, {rest}"));
                    emit(b, format!("{ok} = icmp eq i64 {bad}, 0"));
                    self.trap_unless(b, &ok);
                    len = self.tmp("vwn");
                    emit(b, format!("{len} = lshr exact i64 {}, {}", sv.len, (to / from).trailing_zeros()));
                }
                let name = node.bindings.first().cloned().unwrap_or_else(|| sv.name.clone());
                let view = SliceV { name, elem: elem_ty.clone(), len, mem: Mem::Scalar(p.clone()), attrs: sv.attrs, atomic: None };
                Ok(vec![V::Slice(Rc::new(view)), V::Tok])
            }
            NodeKind::RegionSplit { slice, at, .. } => {
                let sv = self.slice_of(b, slice)?;
                let k = self.index_reg(b, at)?;
                let ok = self.tmp("spl");
                emit(b, format!("{ok} = icmp ule i64 {k}, {}", sv.len));
                self.trap_unless(b, &ok);
                let rest = self.tmp("rest");
                emit(b, format!("{rest} = sub nuw i64 {}, {k}", sv.len));
                let ptrs = self.ptrs_at(b, &sv, &k)?;
                let name = |i: usize| node.bindings.get(i).cloned().unwrap_or_else(|| format!("{}.{i}", sv.name));
                let left = SliceV {
                    name: name(0),
                    elem: sv.elem.clone(),
                    len: k,
                    mem: sv.mem.clone(),
                    attrs: sv.attrs,
                    atomic: sv.atomic,
                };
                let right = SliceV {
                    name: name(1),
                    elem: sv.elem.clone(),
                    len: rest,
                    mem: sv.mem.with_ptrs(&ptrs),
                    attrs: sv.attrs,
                    atomic: sv.atomic,
                };
                Ok(vec![V::Slice(Rc::new(left)), V::Slice(Rc::new(right)), V::Tok, V::Tok])
            }
            NodeKind::AtomicRmw {
                op,
                ord,
                slice,
                index,
                value,
                ..
            } => {
                let (ptr, ty, lt) = self.atomic_slot(b, slice, index)?;
                let (v, _) = self.eval_scalar(b, value, Some(&ty))?;
                let signed = matches!(ty, TypeExpr::Int { signed: true, .. });
                let opname = match (op, signed) {
                    (AtomicOp::Add, _) => "add",
                    (AtomicOp::Min, true) => "min",
                    (AtomicOp::Min, false) => "umin",
                    (AtomicOp::Max, true) => "max",
                    (AtomicOp::Max, false) => "umax",
                    (AtomicOp::Xchg, _) => "xchg",
                };
                let r = self.tmp("arm");
                emit(
                    b,
                    format!("{r} = atomicrmw {opname} ptr {ptr}, {lt} {v} {}, align {}", llvm_rmw_ord(*ord), mem_bytes(lt)),
                );
                Ok(vec![V::S(r, ty), V::Tok])
            }
            NodeKind::AtomicCas {
                ord,
                slice,
                index,
                expected,
                new,
                ..
            } => {
                let (ptr, ty, lt) = self.atomic_slot(b, slice, index)?;
                let (e, _) = self.eval_scalar(b, expected, Some(&ty))?;
                let (n, _) = self.eval_scalar(b, new, Some(&ty))?;
                let pair = self.tmp("cas");
                emit(
                    b,
                    format!(
                        "{pair} = cmpxchg ptr {ptr}, {lt} {e}, {lt} {n} {} {}, align {}",
                        llvm_rmw_ord(*ord),
                        llvm_load_ord(*ord),
                        mem_bytes(lt)
                    ),
                );
                let r = self.tmp("old");
                emit(b, format!("{r} = extractvalue {{ {lt}, i1 }} {pair}, 0"));
                Ok(vec![V::S(r, ty), V::Tok])
            }
            NodeKind::RegionAlloc { len, elem_ty, .. } => {
                let uses = count_var_uses(self.module, self.module.functions_body_of(&self.fname));
                let Some(bnd) = node.bindings.first().filter(|bnd| uses.get(*bnd).copied().unwrap_or(0) > 0) else {
                    return Ok(vec![V::DeadAlloc, V::Tok]);
                };
                self.filled = self.filled_first(b, bnd, len);
                let sv = self.gen_region_alloc(b, bnd, len, elem_ty);
                self.filled = false;
                sv
            }
        }
    }

    // -----------------------------------------------------------------------
    // Expresiones
    // -----------------------------------------------------------------------

    /// Tres índices i+1..i+3 seguidos de cuatro lecturas sin efectos intermedios.
    /// Conservamos tanto los índices como los bytes para cualquier uso posterior.
    fn four_bytes(&mut self, b: &mut Body, first: &Node, rest: &[NodeId]) -> Option<Vec<V>> {
        let [second, third, a, b1, c, d, ..] = rest else { return None };
        let NodeKind::PrimOp { args, .. } = &first.kind else { return None };
        let [Expr::Var(base), Expr::Lit(Literal::UInt(1), _)] = args.as_slice() else { return None };
        let mut indices = [base; 4];
        for (k, n) in [first, self.module.node(*second), self.module.node(*third)].iter().enumerate() {
            let NodeKind::PrimOp { name, sem: Some(OpSem::Int(IntSem::Wrap)), args } = &n.kind else { return None };
            let [result] = n.bindings.as_slice() else { return None };
            if indices.contains(&result) || name != "u64.add" || !matches!(args.as_slice(),
                [Expr::Var(i), Expr::Lit(Literal::UInt(offset), _)] if i == base && *offset == (k + 1) as u64)
            {
                return None;
            }
            indices[k + 1] = result;
        }
        let ty = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let mut source = None;
        for (id, index) in [a, b1, c, d].into_iter().zip(indices) {
            let n = self.module.node(*id);
            let NodeKind::Cast { target_ty, value: Expr::Index(src, idx) } = &n.kind else { return None };
            let (Expr::Var(s), Expr::Var(i)) = (&**src, &**idx) else { return None };
            let [result] = n.bindings.as_slice() else { return None };
            if *target_ty != ty || i != index || indices.contains(&result) || result == s
                || *source.get_or_insert(s) != s
            {
                return None;
            }
        }
        let src = source?;
        let V::Slice(sv) = b.vals.get(src)? else { return None };
        let Mem::Scalar(ptr) = &sv.mem else { return None };
        let V::S(idx, it) = b.vals.get(base)? else { return None };
        if indices.contains(&src) || b.spec.is_some() || b.out_window.as_ref().is_some_and(|(s, ..)| s == src)
            || sv.atomic.is_some() || *it != TypeExpr::u64_wrap()
            || !matches!(sv.elem, TypeExpr::Int { signed: false, width: IntWidth::W8, .. })
        {
            return None;
        }
        let (ptr, len, idx) = (ptr.clone(), sv.len.clone(), idx.clone());
        if !b.proven_tail.get(&(len.clone(), idx.clone())).is_some_and(|&c| c >= 3) {
            // i < max(len-3, 0) también rechaza i+3 con desbordamiento.
            self.decl("declare i64 @llvm.usub.sat.i64(i64, i64)".into());
            let (limit, ok) = (self.tmp("limit"), self.tmp("inb"));
            emit(b, format!("{limit} = call i64 @llvm.usub.sat.i64(i64 {len}, i64 3)"));
            emit(b, format!("{ok} = icmp ult i64 {idx}, {limit}"));
            self.trap_unless(b, &ok);
        }
        let (p, bytes) = (self.tmp("ep"), self.tmp("bytes"));
        emit(b, format!("{p} = getelementptr inbounds i8, ptr {ptr}, i64 {idx}"));
        emit(b, format!("{bytes} = load i32, ptr {p}, align 1"));
        let mut values = Vec::with_capacity(7);
        for k in 1..=3 {
            let next = self.tmp("next");
            emit(b, format!("{next} = add i64 {idx}, {k}"));
            values.push(V::S(next, TypeExpr::u64_wrap()));
        }
        for k in 0..4 {
            let (byte, val) = (self.tmp("byte"), self.tmp("cv"));
            let shift = if cfg!(target_endian = "little") { k * 8 } else { (3 - k) * 8 };
            emit(b, format!("{byte} = lshr i32 {bytes}, {shift}"));
            emit(b, format!("{val} = and i32 {byte}, 255"));
            values.push(V::S(val, ty.clone()));
        }
        Some(values)
    }

    /// Dos bytes consecutivos sin efectos intermedios. Las dos guardas dominan
    /// la carga. Los carriles conservan el orden de memoria en cualquier endian.
    fn byte_pair(&mut self, b: &mut Body, low: &Node, inc: NodeId, high: NodeId) -> Option<Vec<V>> {
        fn indexed_byte(n: &Node) -> Option<(&str, &str)> {
            let NodeKind::Cast { target_ty, value: Expr::Index(src, idx) } = &n.kind else { return None };
            let (Expr::Var(s), Expr::Var(i)) = (&**src, &**idx) else { return None };
            (*target_ty == TypeExpr::u64_wrap() && n.bindings.len() == 1).then_some((s, i))
        }
        let (src, i) = indexed_byte(low)?;
        let (src2, j) = indexed_byte(self.module.node(high))?;
        let inc = self.module.node(inc);
        let NodeKind::PrimOp { name, sem: Some(OpSem::Int(IntSem::Wrap)), args } = &inc.kind else {
            return None;
        };
        if src != src2 || name != "u64.add" || !matches!(inc.bindings.as_slice(), [v] if v == j)
            || !matches!(args.as_slice(), [Expr::Var(v), Expr::Lit(Literal::UInt(1), _)] if v == i)
            || b.spec.is_some() || b.out_window.as_ref().is_some_and(|(s, ..)| s == src)
        {
            return None;
        }
        let V::Slice(sv) = b.vals.get(src)? else { return None };
        let Mem::Scalar(ptr) = &sv.mem else { return None };
        let V::S(idx, ty) = b.vals.get(i)? else { return None };
        if sv.atomic.is_some() || !matches!(sv.elem, TypeExpr::Int { signed: false, width: IntWidth::W8, .. })
            || *ty != TypeExpr::u64_wrap()
        {
            return None;
        }
        let (ptr, len, idx) = (ptr.clone(), sv.len.clone(), idx.clone());
        let (next, first, second, ok) = (self.tmp("next"), self.tmp("inb"), self.tmp("inb"), self.tmp("both"));
        emit(b, format!("{next} = add i64 {idx}, 1"));
        emit(b, format!("{first} = icmp ult i64 {idx}, {len}"));
        emit(b, format!("{second} = icmp ult i64 {next}, {len}"));
        emit(b, format!("{ok} = and i1 {first}, {second}"));
        self.trap_unless(b, &ok);
        let (p, pair) = (self.tmp("ep"), self.tmp("pair"));
        emit(b, format!("{p} = getelementptr inbounds i8, ptr {ptr}, i64 {idx}"));
        emit(b, format!("{pair} = load <2 x i8>, ptr {p}, align 1"));
        let mut lane = |k: u32| {
            let (byte, val) = (self.tmp("byte"), self.tmp("cv"));
            emit(b, format!("{byte} = extractelement <2 x i8> {pair}, i32 {k}"));
            emit(b, format!("{val} = zext i8 {byte} to i64"));
            V::S(val, TypeExpr::u64_wrap())
        };
        Some(vec![lane(0), V::S(next, TypeExpr::u64_wrap()), lane(1)])
    }

    fn eval(&mut self, b: &mut Body, e: &Expr, hint: Option<&TypeExpr>) -> LResult<V> {
        match e {
            Expr::Var(name) => b
                .vals
                .get(name)
                .cloned()
                .ok_or_else(|| self.err(format!("value `{name}` is not available at this point"))),
            Expr::Lit(lit, ty_opt) => {
                let ty = lit_type(lit, ty_opt.as_ref(), hint);
                let s = fmt_llvm_lit(lit, &ty)
                    .ok_or_else(|| self.err(format!("literal {lit:?} cannot have type {ty:?}")))?;
                Ok(V::S(s, ty))
            }
            Expr::Index(base, idx) => {
                let sv = self.slice_of(b, base)?;
                if let Some(cache) = &b.position_cache
                    && cache.source == sv.name
                    && matches!(idx.as_ref(), Expr::Var(v) if *v == cache.candidate)
                    && let Some(previous) = &cache.previous
                {
                    return Ok(previous.clone());
                }
                if let Expr::Var(x) = &**idx
                    && let Some((ok, off)) = b.gates.get(&(sv.name.clone(), x.clone())).cloned()
                    && let (Some(V::S(ok, _)), Some(V::S(off, _))) = (b.vals.get(&ok).cloned(), b.vals.get(&off).cloned())
                {
                    self.trap_unless(b, &ok);
                    return self.load_at(b, &sv, None, &off);
                }
                let mut i = self.index_reg(b, idx)?;
                if b.spec.is_some() && i.starts_with('%') {
                    // Índice especulado: sin `poison`, la dirección elegida es siempre válida.
                    let fz = self.tmp("ifz");
                    emit(b, format!("{fz} = freeze i64 {i}"));
                    i = fz;
                }
                if b.spec.is_none()
                    && let Some((p, k)) = b.near_at.get(&(sv.name.clone(), i.clone())).cloned()
                    && let Some(mt) = mem_ty(&sv.elem)
                {
                    let [back, at, v] = ["nri", "nrp", "ld"].map(|n| self.tmp(n));
                    emit(b, format!("{back} = sub i64 {i}, {k}"));
                    emit(b, format!("{at} = getelementptr {mt}, ptr {p}, i64 {back}"));
                    emit(b, format!("{v} = load {mt}, ptr {at}"));
                    return Ok(V::S(v, sv.elem.clone()));
                }
                let window = match b.out_window.clone() {
                    Some((name, lo, iv)) if matches!(&**base, Expr::Var(v) if *v == name) => Some((lo, iv)),
                    _ => None,
                };
                let ok = match window {
                    // Lo ya escrito por el `theta_seq` en su segmento: `lo <= i < iv`
                    // (y por tanto dentro de la salida).
                    Some((lo, iv)) => {
                        let (d, w, c) = (self.tmp("owd"), self.tmp("oww"), self.tmp("owc"));
                        emit(b, format!("{d} = sub i64 {i}, {lo}"));
                        emit(b, format!("{w} = sub i64 {iv}, {lo}"));
                        emit(b, format!("{c} = icmp ult i64 {d}, {w}"));
                        c
                    }
                    // `proven` no recibe nada en modo especulativo (aquí no se llama a
                    // `check_bounds`): lo que hay vale aunque la rama no se elija.
                    None if b.proven.contains(&(sv.name.clone(), i.clone())) => "true".to_string(),
                    None => self.bounds_cond(b, &sv, &i).unwrap_or_else(|| "true".to_string()),
                };
                if b.spec.is_some() && sv.atomic.is_none() && !matches!(sv.elem, TypeExpr::Named(_)) {
                    // Especulada: si la comprobación falla se lee la celda de relleno.
                    let (p, ty) = self.elem_ptr(b, &sv, None, &i)?;
                    let dummy = self.spec_dummy(b);
                    let safe = self.tmp("sptr");
                    emit(b, format!("{safe} = select i1 {ok}, ptr {p}, ptr {dummy}"));
                    self.trap_unless(b, &ok);
                    let mt = mem_ty(&ty).ok_or_else(|| self.err("non-scalar element"))?;
                    let v = self.tmp("ld");
                    emit(b, format!("{v} = load {mt}, ptr {safe}"));
                    if ty == TypeExpr::Bool {
                        let bv = self.tmp("lb");
                        emit(b, format!("{bv} = icmp ne i8 {v}, 0"));
                        return Ok(V::S(bv, ty));
                    }
                    return Ok(V::S(v, ty));
                }
                if ok != "true" {
                    self.trap_unless(b, &ok);
                }
                if matches!(sv.elem, TypeExpr::Named(_)) {
                    Ok(V::Rec(sv, i, Vec::new()))
                } else {
                    self.load_at(b, &sv, None, &i)
                }
            }
            Expr::Field(..) if !b.vals.contains_key("env") && osir_core::env_query(e).is_some() => {
                let q = osir_core::env_query(e).unwrap_or(0);
                if q >= 4 && self.plan.dynamic_devices {
                    // Enlazar la sonda incluso en funciones sin bucles paralelos.
                    self.decl("declare i64 @osir_rt_gpu_query(i32)".into());
                }
                self.decl("declare i64 @osir_rt_env(i32)".into());
                let r = self.tmp("env");
                emit(b, format!("{r} = call i64 @osir_rt_env(i32 {q})"));
                Ok(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, sem: IntSem::Wrap }))
            }
            Expr::Field(base, field) => {
                let v = self.eval(b, base, None)?;
                self.field_of(b, v, field)
            }
        }
    }

    fn eval_scalar(
        &mut self,
        b: &mut Body,
        e: &Expr,
        hint: Option<&TypeExpr>,
    ) -> LResult<(String, TypeExpr)> {
        match self.eval(b, e, hint)? {
            V::S(r, t) => Ok((r, t)),
            other => Err(self.err(format!("expected a scalar value, found {other:?}"))),
        }
    }

    /// Evalúa dos operandos usando el tipo del no-literal como pista para el literal.
    fn eval_pair(
        &mut self,
        b: &mut Body,
        l: &Expr,
        r: &Expr,
        hint: Option<&TypeExpr>,
    ) -> LResult<((String, TypeExpr), (String, TypeExpr))> {
        let untyped = |e: &Expr| matches!(e, Expr::Lit(_, None));
        if untyped(l) && !untyped(r) {
            let rv = self.eval_scalar(b, r, hint)?;
            let lv = self.eval_scalar(b, l, Some(&rv.1))?;
            Ok((lv, rv))
        } else {
            let lv = self.eval_scalar(b, l, hint)?;
            let rv = self.eval_scalar(b, r, Some(&lv.1))?;
            Ok((lv, rv))
        }
    }

    fn slice_of(&mut self, b: &mut Body, e: &Expr) -> LResult<Rc<SliceV>> {
        match self.eval(b, e, None)? {
            V::Slice(sv) => Ok(sv),
            _ => Err(self.err("expected a slice")),
        }
    }

    /// Índice como `i64` (los enteros estrechos se extienden según su signo; un
    /// negativo se convierte en un índice enorme que la comprobación de límites atrapa).
    fn index_reg(&mut self, b: &mut Body, e: &Expr) -> LResult<String> {
        let (r, t) = self.eval_scalar(b, e, Some(&TypeExpr::u64_wrap()))?;
        let TypeExpr::Int { signed, width, .. } = t else {
            return Err(self.err("slice index must be an integer"));
        };
        Ok(match width {
            IntWidth::W64 => r,
            IntWidth::W128 => return Err(self.err("128-bit slice indices are not supported")),
            _ => {
                let lt = self.lty(&t)?;
                let x = self.tmp("ix");
                let ext = if signed { "sext" } else { "zext" };
                emit(b, format!("{x} = {ext} {lt} {r} to i64"));
                x
            }
        })
    }

    /// Puntero al elemento `index` (con límites comprobados) de un slice `atomic(...)`,
    /// su tipo OSIR y su tipo LLVM.
    fn atomic_slot(&mut self, b: &mut Body, slice: &Expr, index: &Expr) -> LResult<(String, TypeExpr, &'static str)> {
        let sv = self.slice_of(b, slice)?;
        let idx = self.index_reg(b, index)?;
        self.check_bounds(b, &sv, &idx);
        let (ptr, ty) = self.elem_ptr(b, &sv, None, &idx)?;
        let lt = match &ty {
            TypeExpr::Int { width, .. } if *width != IntWidth::W128 => mem_ty(&ty).expect("integer"),
            _ => return Err(self.err("atomic operations work on integers of 8 to 64 bits")),
        };
        Ok((ptr, ty, lt))
    }

    fn check_bounds(&mut self, b: &mut Body, sv: &SliceV, idx: &str) {
        if let Some(ok) = self.bounds_cond(b, sv, idx) {
            self.trap_unless(b, &ok);
        }
    }

    /// Lecturas `s[select(c < k, base + c, 2^64 - 1)]` del cuerpo de un bucle, con `base` y `k`
    /// de fuera: `(s, índice, c < k, base + c)`, y la condición de que quepa la ventana entera.
    /// Así compilan los índices de columna de una matriz dispersa. Si cabe, dentro basta con
    /// mirar `c < k`.
    #[allow(clippy::type_complexity)]
    fn gated_reads(&mut self, b: &mut Body, body: RegionId) -> Option<(HashMap<(String, String), (String, String)>, String)> {
        let m = self.module;
        let reg = m.region(body);
        let mut pairs = Vec::new();
        for &n in &reg.nodes {
            for_each_expr_in_kind(&m.node(n).kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        let prim = |v: &str| {
            reg.nodes.iter().map(|&n| m.node(n)).find(|n| n.bindings.first().is_some_and(|x| x == v)).and_then(|n| match &n.kind {
                NodeKind::PrimOp { name, sem, args } if !matches!(sem, Some(OpSem::Int(IntSem::Trap | IntSem::Sat))) => Some((name.as_str(), args.as_slice())),
                _ => None,
            })
        };
        let inside: HashSet<&String> = reg.nodes.iter().flat_map(|&n| &m.node(n).bindings).collect();
        let outer = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(k), _) => Some(k.to_string()),
            Expr::Var(v) if !inside.contains(v) => match b.vals.get(v) {
                Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
                _ => None,
            },
            _ => None,
        };
        let mut found = Vec::new();
        for (s, x) in pairs {
            let Some(("select", [Expr::Var(ok), Expr::Var(off), Expr::Lit(Literal::UInt(u64::MAX), _)])) = prim(&x) else { continue };
            let Some(("u64.lt", [Expr::Var(c), k])) = prim(ok) else { continue };
            let Some(("u64.add", [p, q])) = prim(off) else { continue };
            let is_c = |e: &Expr| matches!(e, Expr::Var(v) if v == c);
            let base = if is_c(q) { p } else if is_c(p) { q } else { continue };
            let (Some(k), Some(base)) = (outer(k), outer(base)) else { continue };
            let Some(V::Slice(sv)) = b.vals.get(&s) else { continue };
            if inside.contains(c) && matches!(sv.mem, Mem::Scalar(_)) && sv.atomic.is_none() {
                found.push((s, x, ok.clone(), off.clone(), sv.len.clone(), base, k));
            }
        }
        let mut fits: Option<String> = None;
        let mut gates = HashMap::new();
        for (s, x, ok, off, len, base, k) in found {
            let [low, room, high, c] = ["gtl", "gtr", "gth", "gtf"].map(|n| self.tmp(n));
            emit(b, format!("{low} = icmp ule i64 {base}, {len}"));
            emit(b, format!("{room} = sub i64 {len}, {base}"));
            emit(b, format!("{high} = icmp ule i64 {k}, {room}"));
            emit(b, format!("{c} = and i1 {low}, {high}"));
            fits = Some(match fits {
                Some(f) => {
                    let all = self.tmp("gtf");
                    emit(b, format!("{all} = and i1 {f}, {c}"));
                    all
                }
                None => c,
            });
            gates.insert((s, x), (ok, off));
        }
        Some((gates, fits?))
    }

    /// Registro `i1` que vale si `idx` está dentro de `sv`, o `None` si se sabe que lo
    /// está. Con un índice acotado ([`bound_need`]) es `len != 0`.
    fn bounds_cond(&mut self, b: &mut Body, sv: &SliceV, idx: &str) -> Option<String> {
        // Un índice constante se comprueba como siempre (LLVM lo resuelve igual).
        let need = if idx.starts_with('%') {
            bound_need(b, sv, idx, 6)
        } else {
            b.proven.contains(&(sv.name.clone(), idx.to_string())).then_some(Need::Always)
        };
        match need {
            Some(Need::Always) => None,
            Some(Need::NonEmpty) => {
                let c = self.tmp("nev");
                emit(b, format!("{c} = icmp ne i64 {}, 0", sv.len));
                Some(c)
            }
            None => {
                let c = self.tmp("inb");
                emit(b, format!("{c} = icmp ult i64 {idx}, {}", sv.len));
                Some(c)
            }
        }
    }

    /// Índices de campo y tipo de la ruta `path` dentro del elemento de `sv`. El tipo es
    /// un `record` si la ruta llega a un subregistro.
    fn leaf_at(&self, sv: &SliceV, path: &[String]) -> LResult<(Vec<usize>, TypeExpr)> {
        let mut ty = sv.elem.clone();
        let mut idxs = Vec::new();
        for f in path {
            let TypeExpr::Named(tname) = &ty else {
                return Err(self.err(format!("field access `.{f}` on a non-record value")));
            };
            let td = self
                .module
                .find_type(tname)
                .ok_or_else(|| self.err(format!("unknown record type `{tname}`")))?;
            let i = td
                .fields
                .iter()
                .position(|(n, _)| n == f)
                .ok_or_else(|| self.err(format!("record `{tname}` has no field `{f}`")))?;
            idxs.push(i);
            ty = td.fields[i].1.clone();
        }
        Ok((idxs, ty))
    }

    /// Hojas del elemento de `sv` que existen en memoria: todas en AoS, las calientes en
    /// SoA.
    fn slice_leaves(&self, sv: &SliceV) -> LResult<Vec<Leaf>> {
        let TypeExpr::Named(tname) = &sv.elem else {
            return Err(self.err("record access on a non-record slice"));
        };
        let leaves = record_leaves(self.module, tname)
            .ok_or_else(|| self.err(format!("record `{tname}` contains itself or a non-scalar field")))?;
        Ok(match &sv.mem {
            Mem::Soa(fields) => leaves.into_iter().filter(|l| fields.iter().any(|(n, _)| *n == l.name())).collect(),
            _ => leaves,
        })
    }

    fn field_of(&mut self, b: &mut Body, v: V, field: &str) -> LResult<V> {
        match v {
            V::Rec(sv, idx, mut path) => {
                path.push(field.to_string());
                let (_, ty) = self.leaf_at(&sv, &path)?;
                if matches!(ty, TypeExpr::Named(_)) {
                    Ok(V::Rec(sv, idx, path))
                } else {
                    self.load_at(b, &sv, Some(&path), &idx)
                }
            }
            V::RecVal(leaves) => {
                let sub: Vec<(Vec<String>, V)> = leaves
                    .iter()
                    .filter(|(p, _)| p.first().map(String::as_str) == Some(field))
                    .map(|(p, v)| (p[1..].to_vec(), v.clone()))
                    .collect();
                match sub.as_slice() {
                    [(p, v)] if p.is_empty() => Ok(v.clone()),
                    [] => Err(self.err(format!("field `.{field}` is not available in this plan"))),
                    _ => Ok(V::RecVal(Rc::new(sub))),
                }
            }
            _ => Err(self.err(format!("field access `.{field}` on a non-record value"))),
        }
    }

    /// Lee todas las hojas disponibles del elemento `idx` de `sv`.
    fn load_record(&mut self, b: &mut Body, sv: &SliceV, idx: &str) -> LResult<V> {
        let mut out = Vec::new();
        for leaf in self.slice_leaves(sv)? {
            let v = self.load_at(b, sv, Some(&leaf.path), idx)?;
            out.push((leaf.path, v));
        }
        Ok(V::RecVal(Rc::new(out)))
    }

    /// Escribe un registro entero (`V::Rec` o `V::RecVal`) en el elemento `idx` de `dst`,
    /// hoja a hoja.
    fn store_record(&mut self, b: &mut Body, dst: &SliceV, idx: &str, v: &V, nontemporal: bool) -> LResult<()> {
        for leaf in self.slice_leaves(dst)? {
            let val = match v {
                V::Rec(src, sidx, spath) => {
                    let mut p = spath.clone();
                    p.extend(leaf.path.iter().cloned());
                    self.load_at(b, src, Some(&p), sidx)?
                }
                V::RecVal(ls) => ls
                    .iter()
                    .find(|(p, _)| *p == leaf.path)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| self.err(format!("field `{}` of the record is not available", leaf.name())))?,
                _ => return Err(self.err("value written to a record slice is not a record")),
            };
            let V::S(r, t) = val else {
                return Err(self.err("record leaf is not a scalar"));
            };
            let (ptr, mt) = self.elem_ptr(b, dst, Some(&leaf.path), idx)?;
            self.store_scalar(b, &ptr, mt, &r, &t, nontemporal)?;
        }
        Ok(())
    }

    /// Puntero al elemento `idx` de `sv` (o a la hoja `path` de un registro) y su tipo en
    /// memoria.
    fn elem_ptr(&mut self, b: &mut Body, sv: &SliceV, path: Option<&[String]>, idx: &str) -> LResult<(String, TypeExpr)> {
        Ok(match (&sv.mem, path) {
            (Mem::Scalar(p), None) => {
                let ty = sv.elem.clone();
                let mt = mem_ty(&ty).expect("scalar slice");
                let off = if let Some(base) = b.slice_base_sub.get(&sv.name).cloned() {
                    let rel = self.tmp("erel");
                    emit(b, format!("{rel} = sub i64 {idx}, {base}"));
                    rel
                } else {
                    idx.to_string()
                };
                let p2 = self.tmp("ep");
                emit(b, format!("{p2} = getelementptr inbounds {mt}, ptr {p}, i64 {off}"));
                (p2, ty)
            }
            (Mem::Aos { ptr, sty }, Some(path)) => {
                let (idxs, fty) = self.leaf_at(sv, path)?;
                if let Some(p) = self.column_ptr(b, sv, path, idx, &fty) {
                    return Ok((p, fty));
                }
                let fields: String = idxs.iter().map(|i| format!(", i32 {i}")).collect();
                let p2 = self.tmp("fp");
                emit(b, format!("{p2} = getelementptr inbounds {sty}, ptr {ptr}, i64 {idx}{fields}"));
                (p2, fty)
            }
            (Mem::Soa(fields), Some(path)) => {
                let (_, fty) = self.leaf_at(sv, path)?;
                let name = path.join(".");
                let p = fields
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, p)| p.clone())
                    .ok_or_else(|| self.err(format!("field `{name}` is cold in the SoA plan")))?;
                let mt = mem_ty(&fty).ok_or_else(|| self.err("non-scalar SoA field"))?;
                let p2 = self.tmp("fp");
                emit(b, format!("{p2} = getelementptr inbounds {mt}, ptr {p}, i64 {idx}"));
                (p2, fty)
            }
            _ => return Err(self.err("invalid element access")),
        })
    }

    fn prefetch_distance(&self, b: &Body, sv: &SliceV) -> Option<u32> {
        if !matches!(sv.mem, Mem::Scalar(_)) || b.slice_base_sub.contains_key(&sv.name) {
            return None;
        }
        self.module.region(self.func.body).hints.iter().find_map(|h| match h {
            Hint::Prefetch { slice, distance, .. } if slice == &sv.name => Some(*distance),
            _ => None,
        })
    }

    fn prefetch(&mut self, b: &mut Body, sv: &SliceV, idx: &str, distance: u32) {
        let Mem::Scalar(base) = &sv.mem else { return };
        // Si no queda distancia suficiente, precargar el propio elemento válido.
        let room = self.tmp("pfroom");
        let fits = self.tmp("pffits");
        let next = self.tmp("pfnext");
        let pos = self.tmp("pfpos");
        let ptr = self.tmp("pfptr");
        let mt = mem_ty(&sv.elem).expect("scalar slice");
        emit(b, format!("{room} = sub i64 {}, {idx}", sv.len));
        emit(b, format!("{fits} = icmp ugt i64 {room}, {distance}"));
        emit(b, format!("{next} = add i64 {idx}, {distance}"));
        emit(b, format!("{pos} = select i1 {fits}, i64 {next}, i64 {idx}"));
        emit(b, format!("{ptr} = getelementptr {mt}, ptr {base}, i64 {pos}"));
        self.decl("declare void @llvm.prefetch.p0(ptr, i32 immarg, i32 immarg, i32 immarg)".into());
        emit(b, format!("call void @llvm.prefetch.p0(ptr {ptr}, i32 0, i32 3, i32 1)"));
    }

    fn load_at(
        &mut self,
        b: &mut Body,
        sv: &SliceV,
        path: Option<&[String]>,
        idx: &str,
    ) -> LResult<V> {
        if let (Mem::Fe3 { parts, esc_last }, None) = (&sv.mem, path) {
            return Ok(V::S(self.fe3_load(b, parts, esc_last, &sv.len, idx), sv.elem.clone()));
        }
        let (ptr_reg, ty) = self.elem_ptr(b, sv, path, idx)?;
        if path.is_none()
            && let Some(distance) = self.prefetch_distance(b, sv)
            && !b.prefetched.iter().any(|(slice, var)| {
                slice == &sv.name && matches!(b.vals.get(var), Some(V::S(r, _)) if r == idx)
            })
        {
            self.prefetch(b, sv, idx, distance);
        }
        let mt = mem_ty(&ty).ok_or_else(|| self.err("non-scalar element"))?;
        let v = self.tmp("ld");
        match sv.atomic {
            // Un slice `atomic(...)` solo tiene enteros (el verificador lo exige).
            Some(o) => emit(
                b,
                format!("{v} = load atomic {mt}, ptr {ptr_reg} {}, align {}", llvm_load_ord(o), mem_bytes(mt)),
            ),
            None => emit(b, format!("{v} = load {mt}, ptr {ptr_reg}")),
        }
        if ty == TypeExpr::Bool {
            let bv = self.tmp("lb");
            emit(b, format!("{bv} = icmp ne i8 {v}, 0"));
            return Ok(V::S(bv, ty));
        }
        Ok(V::S(v, ty))
    }

    /// Forma del contenedor `float_exp3` de `pname` (n = len(sm) pesos, G = max(1,
    /// ceil(n/64)) grupos, S = ceil(G/64) superbloques): tabla de 8, planos y contadores de
    /// grupo con G elementos al menos, S contadores de superbloque y un escape como mínimo.
    /// Con eso toda lectura `w[k]` con `k < n` cae dentro de cada parte; los contadores, que
    /// no se comprueban, solo eligen qué escape se lee, siempre dentro de `esc`.
    fn fe3_entry_checks(&mut self, b: &mut Body, pname: &str, lens: &[String]) {
        let [tab, sm, p0, p1, p2, gb, sb, esc] = lens else {
            unreachable!("float_exp3 has 8 parts")
        };
        let t = |s: &mut Self, p: &str| s.tmp(&format!("{pname}.{p}"));
        let (gq, gr, gnz, g0, g1, gg) = (t(self, "gq"), t(self, "gr"), t(self, "gnz"), t(self, "g0"), t(self, "g1"), t(self, "G"));
        emit(b, format!("{gq} = lshr i64 {sm}, 6"));
        emit(b, format!("{gr} = and i64 {sm}, 63"));
        emit(b, format!("{gnz} = icmp ne i64 {gr}, 0"));
        emit(b, format!("{g0} = zext i1 {gnz} to i64"));
        emit(b, format!("{g1} = add i64 {gq}, {g0}"));
        emit(b, format!("{gg} = call i64 @llvm.umax.i64(i64 {g1}, i64 1)"));
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        let (sq, sr, snz, s0, ss) = (t(self, "sq"), t(self, "sr"), t(self, "snz"), t(self, "s0"), t(self, "S"));
        emit(b, format!("{sq} = lshr i64 {gg}, 6"));
        emit(b, format!("{sr} = and i64 {gg}, 63"));
        emit(b, format!("{snz} = icmp ne i64 {sr}, 0"));
        emit(b, format!("{s0} = zext i1 {snz} to i64"));
        emit(b, format!("{ss} = add i64 {sq}, {s0}"));
        let checks = [
            ("eq", tab.as_str(), "8".to_string()),
            ("uge", p0, gg.clone()),
            ("uge", p1, gg.clone()),
            ("uge", p2, gg.clone()),
            ("uge", gb, gg.clone()),
            ("uge", sb, ss.clone()),
            ("uge", esc, "1".to_string()),
        ];
        for (pred, l, r) in checks {
            let c = self.tmp("fe3ok");
            emit(b, format!("{c} = icmp {pred} i64 {l}, {r}"));
            self.trap_unless(b, &c);
        }
        emit(b, format!("%{pname}.esc_last = sub i64 {esc}, 1"));
    }

    /// Lee el peso `idx` (< n, ya comprobado) de un contenedor `float_exp3`: el código de
    /// 3 bits sale de los planos del grupo; el 7 es un escape, cuyo índice es el contador
    /// del superbloque, el del grupo y los escapes del grupo antes de `idx` (popcount),
    /// con tope en el último escape. Devuelve los bits del `bf16` (`i16`).
    fn fe3_load(&mut self, b: &mut Body, parts: &[String], esc_last: &str, len: &str, idx: &str) -> String {
        let [tab, sm, p0, p1, p2, gb, sb, esc] = parts else {
            unreachable!("float_exp3 has 8 parts")
        };
        let r = |s: &mut Self, b: &mut Body, ins: String| {
            let v = s.tmp("fe");
            emit(b, format!("{v} = {ins}"));
            v
        };
        let g = r(self, b, format!("lshr i64 {idx}, 6"));
        let j = r(self, b, format!("and i64 {idx}, 63"));
        let mut plane = |s: &mut Self, p: &str| {
            let q = r(s, b, format!("getelementptr inbounds i64, ptr {p}, i64 {g}"));
            r(s, b, format!("load i64, ptr {q}"))
        };
        let (a0, a1, a2) = (plane(self, p0), plane(self, p1), plane(self, p2));
        let mut bit = |s: &mut Self, a: &str, sh: u32| {
            let x = r(s, b, format!("lshr i64 {a}, {j}"));
            let y = r(s, b, format!("and i64 {x}, 1"));
            if sh == 0 { y } else { r(s, b, format!("shl i64 {y}, {sh}")) }
        };
        let (c0, c1, c2) = (bit(self, &a0, 0), bit(self, &a1, 1), bit(self, &a2, 2));
        let c01 = r(self, b, format!("or i64 {c0}, {c1}"));
        let c = r(self, b, format!("or i64 {c01}, {c2}"));
        let qt = r(self, b, format!("getelementptr inbounds i8, ptr {tab}, i64 {c}"));
        let te = r(self, b, format!("load i8, ptr {qt}"));
        let isesc = r(self, b, format!("icmp eq i64 {c}, 7"));
        // Con esc_len <= n/16 evitamos popcount y tres lecturas para códigos 0..6.
        // Si hay muchos escapes, el salto por código es impredecible. En ese caso
        // calculamos siempre el candidato y elegimos con select. La longitud puede
        // incluir espacio sobrante: solo guía el coste, nunca decide el exponente.
        let limit = r(self, b, format!("lshr i64 {len}, 4"));
        let dense = r(self, b, format!("icmp uge i64 {esc_last}, {limit}"));
        let need = r(self, b, format!("or i1 {isesc}, {dense}"));
        let from = b.cur.clone();
        let escape = self.lbl("fe_esc");
        let join = self.lbl("fe_join");
        emit(b, format!("br i1 {need}, label %{escape}, label %{join}"));
        block(b, &escape);
        let m1 = r(self, b, format!("shl i64 1, {j}"));
        let mask = r(self, b, format!("sub i64 {m1}, 1"));
        let x01 = r(self, b, format!("and i64 {a0}, {a1}"));
        let x = r(self, b, format!("and i64 {x01}, {a2}"));
        let em = r(self, b, format!("and i64 {x}, {mask}"));
        self.decl("declare i64 @llvm.ctpop.i64(i64)".into());
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let pc = r(self, b, format!("call i64 @llvm.ctpop.i64(i64 {em})"));
        let k12 = r(self, b, format!("lshr i64 {idx}, 12"));
        let qs = r(self, b, format!("getelementptr inbounds i32, ptr {sb}, i64 {k12}"));
        let sv = r(self, b, format!("load i32, ptr {qs}"));
        let sz = r(self, b, format!("zext i32 {sv} to i64"));
        let qg = r(self, b, format!("getelementptr inbounds i16, ptr {gb}, i64 {g}"));
        let gv = r(self, b, format!("load i16, ptr {qg}"));
        let gz = r(self, b, format!("zext i16 {gv} to i64"));
        let r0 = r(self, b, format!("add i64 {sz}, {gz}"));
        let r1 = r(self, b, format!("add i64 {r0}, {pc}"));
        let rr = r(self, b, format!("call i64 @llvm.umin.i64(i64 {r1}, i64 {esc_last})"));
        let qe = r(self, b, format!("getelementptr inbounds i8, ptr {esc}, i64 {rr}"));
        let ee = r(self, b, format!("load i8, ptr {qe}"));
        emit(b, format!("br label %{join}"));
        block(b, &join);
        let candidate = r(self, b, format!("phi i8 [ 0, %{from} ], [ {ee}, %{escape} ]"));
        let e = r(self, b, format!("select i1 {isesc}, i8 {candidate}, i8 {te}"));
        let qm = r(self, b, format!("getelementptr inbounds i8, ptr {sm}, i64 {idx}"));
        let s = r(self, b, format!("load i8, ptr {qm}"));
        let s16 = r(self, b, format!("zext i8 {s} to i16"));
        let sg0 = r(self, b, format!("and i16 {s16}, 128"));
        let sg = r(self, b, format!("shl i16 {sg0}, 8"));
        let e16 = r(self, b, format!("zext i8 {e} to i16"));
        let ex = r(self, b, format!("shl i16 {e16}, 7"));
        let mt = r(self, b, format!("and i16 {s16}, 127"));
        let h0 = r(self, b, format!("or i16 {sg}, {ex}"));
        r(self, b, format!("or i16 {h0}, {mt}"))
    }

    /// Escribe `val` (de tipo `vty`) en `ptr`, cuyo tipo en memoria es `mt`.
    fn store_scalar(&mut self, b: &mut Body, ptr: &str, mt: TypeExpr, val: &str, vty: &TypeExpr, nontemporal: bool) -> LResult<()> {
        let lt = mem_ty(&mt).ok_or_else(|| self.err("non-scalar element"))?;
        if mem_ty(vty) != Some(lt) {
            return Err(self.err("value written to a slice has the wrong type"));
        }
        let mut v = val.to_string();
        if *vty == TypeExpr::Bool {
            let z = self.tmp("zb");
            emit(b, format!("{z} = zext i1 {val} to i8"));
            v = z;
        }
        let nt = if nontemporal { ", !nontemporal !{i32 1}" } else { "" };
        emit(b, format!("store {lt} {v}, ptr {ptr}{nt}"));
        Ok(())
    }

    fn store_at(
        &mut self,
        b: &mut Body,
        sv: &SliceV,
        idx: &str,
        val: &str,
        vty: &TypeExpr,
        nontemporal: bool,
    ) -> LResult<()> {
        if !matches!(sv.mem, Mem::Scalar(_)) {
            return Err(self.err("a scalar cannot be written to a record slice"));
        }
        let (ptr, mt) = self.elem_ptr(b, sv, None, idx)?;
        self.store_scalar(b, &ptr, mt, val, vty, nontemporal)
    }

    // -----------------------------------------------------------------------
    // Primitivas
    // -----------------------------------------------------------------------

    fn gen_primop(
        &mut self,
        b: &mut Body,
        name: &str,
        sem: Option<&OpSem>,
        args: &[Expr],
    ) -> LResult<V> {
        if name == "select" {
            let [c, x, y] = args else {
                return Err(self.err("`select` takes 3 operands"));
            };
            let (c, cty) = self.eval_scalar(b, c, Some(&TypeExpr::Bool))?;
            if cty != TypeExpr::Bool {
                return Err(self.err("`select` condition must be `bool`"));
            }
            let ((a, aty), (bb, bty)) = self.eval_pair(b, x, y, None)?;
            let lt = self.lty(&aty)?;
            if self.lty(&bty)? != lt {
                return Err(self.err("`select` operands have different types"));
            }
            let r = self.tmp("sel");
            self.emit_select(b, &r, &c, lt, &a, &bb);
            return Ok(V::S(r, aty));
        }
        if let Some((prefix, op @ ("from_bits" | "to_bits"))) = name.split_once('.')
            && let Some(TypeExpr::Float { width, .. }) = prefix_scalar(prefix)
        {
            let [a] = args else {
                return Err(self.err(format!("`{name}` takes 1 operand")));
            };
            let iw = match width {
                FloatWidth::F16 => IntWidth::W16,
                FloatWidth::F32 => IntWidth::W32,
                FloatWidth::F64 => IntWidth::W64,
            };
            let uint = TypeExpr::Int { signed: false, width: iw, sem: IntSem::Wrap };
            let float = TypeExpr::Float { width, sem: FloatSem::Ieee754 };
            let (from, to) = if op == "from_bits" {
                let fsem = match sem {
                    Some(OpSem::Float(f)) => *f,
                    _ => FloatSem::Ieee754,
                };
                (uint, TypeExpr::Float { width, sem: fsem })
            } else {
                let isem = match sem {
                    Some(OpSem::Int(s)) => *s,
                    _ => IntSem::Wrap,
                };
                (float, TypeExpr::Int { signed: false, width: iw, sem: isem })
            };
            let (x, _) = self.eval_scalar(b, a, Some(&from))?;
            let r = self.tmp("bits");
            emit(b, format!("{r} = bitcast {} {x} to {}", self.lty(&from)?, self.lty(&to)?));
            return Ok(V::S(r, to));
        }
        let (prefix, op) = name
            .split_once('.')
            .ok_or_else(|| self.err(format!("unsupported primitive `{name}`")))?;
        let scalar = prefix_scalar(prefix)
            .ok_or_else(|| self.err(format!("unsupported primitive `{name}`")))?;
        let mut vs = Vec::with_capacity(args.len());
        if args.len() == 2 {
            let (x, y) = self.eval_pair(b, &args[0], &args[1], Some(&scalar))?;
            vs.push(x);
            vs.push(y);
        } else {
            for a in args {
                vs.push(self.eval_scalar(b, a, Some(&scalar))?);
            }
        }
        let slt = self.lty(&scalar)?;
        for (_, t) in &vs {
            if self.lty(t)? != slt {
                return Err(self.err(format!("operand type mismatch in `{name}`")));
            }
        }
        match &scalar {
            TypeExpr::Float { width, .. } => {
                let fsem = match sem {
                    Some(OpSem::Float(fs)) => *fs,
                    _ => FloatSem::Ieee754,
                };
                // A direct read of the graph input cannot be an FMA. Keep
                // the signed-zero fence for every computed or private operand.
                if op == "neg" && *width == FloatWidth::F32
                    && matches!(args, [Expr::Index(base, _)] if matches!(&**base, Expr::Var(v) if self.func.params.first().is_some_and(|(id,_)| v == id)))
                    && self.module.schedules.get(&self.func.name).is_some_and(|s| s.direct_input_neg)
                {
                    let r = self.tmp("input_neg");
                    emit(b, format!("{r} = fneg float {}", vs[0].0));
                    return Ok(V::S(r, TypeExpr::Float { width: *width, sem: fsem }));
                }
                self.float_op(b, name, op, *width, fsem, &vs)
            }
            TypeExpr::Int { signed, width, .. } => {
                let isem = match sem {
                    Some(OpSem::Int(is)) => *is,
                    _ => vs
                        .iter()
                        .find_map(|(_, t)| match t {
                            TypeExpr::Int { sem, .. } => Some(*sem),
                            _ => None,
                        })
                        .unwrap_or(IntSem::Wrap),
                };
                // Con las vueltas de un bucle ya calculadas se elige mejor cómo generarlo.
                if name.starts_with("u64.")
                    && isem == IntSem::Wrap
                    && let [(x, _), (y, _)] = vs.as_slice()
                    && let (Ok(x), Ok(y)) = (x.parse(), y.parse())
                    && let Some(v) = fold_u64(op, x, y)
                {
                    return Ok(V::S(v.to_string(), TypeExpr::u64_wrap()));
                }
                self.int_op(b, name, op, *signed, *width, isem, &vs)
            }
            TypeExpr::Bool => {
                let r = self.tmp("b");
                let regs: Vec<&str> = vs.iter().map(|(r, _)| r.as_str()).collect();
                let line = match (op, regs.as_slice()) {
                    ("not", [x]) => format!("{r} = xor i1 {x}, true"),
                    ("and" | "or" | "xor", [x, y]) => format!("{r} = {op} i1 {x}, {y}"),
                    ("eq", [x, y]) => format!("{r} = icmp eq i1 {x}, {y}"),
                    ("ne", [x, y]) => format!("{r} = icmp ne i1 {x}, {y}"),
                    _ => return Err(self.err(format!("unsupported primitive `{name}`"))),
                };
                emit(b, line);
                Ok(V::S(r, TypeExpr::Bool))
            }
            _ => Err(self.err(format!("unsupported primitive `{name}`"))),
        }
    }

    fn float_op(
        &mut self,
        b: &mut Body,
        name: &str,
        op: &str,
        width: FloatWidth,
        fsem: FloatSem,
        vs: &[(String, TypeExpr)],
    ) -> LResult<V> {
        // `half` de LLVM es binary16 con un redondeo por operación
        // (spec/numeric-semantics.md §2.2).
        let lt = match width {
            FloatWidth::F16 => "half",
            FloatWidth::F32 => "float",
            FloatWidth::F64 => "double",
        };
        let sfx = float_suffix(lt);
        let fl = fp_flags(fsem);
        let rty = TypeExpr::Float { width, sem: fsem };
        let regs: Vec<&str> = vs.iter().map(|(r, _)| r.as_str()).collect();
        if width == FloatWidth::F16 && matches!(op, "min" | "max") && crate::half::soft_half() {
            return Ok(self.half_extreme(b, op, &regs, rty.clone()));
        }
        let r = self.tmp("f");
        if width == FloatWidth::F16 && let Some(t) = self.half_op(b, op, fsem, &regs, &r) {
            return Ok(V::S(r, t));
        }
        let intrinsic = |em: &mut Self, f: &str, n: usize| {
            let ps = vec![lt; n].join(", ");
            em.decl(format!("declare {lt} @llvm.{f}.{sfx}({ps})"));
        };
        if let Some(f) = self.approx_fn(op, width, fsem) {
            let args: Vec<_> = regs.iter().map(|x| format!("{lt} {x}")).collect();
            emit(b, format!("{r} = call {lt} @{f}({})", args.join(", ")));
            return Ok(V::S(r, rty));
        }
        let line = match (op, regs.as_slice()) {
            ("add" | "sub" | "mul" | "div" | "rem", [x, y]) => {
                let ins = match op {
                    "add" => "fadd",
                    "sub" => "fsub",
                    "mul" => "fmul",
                    "div" => "fdiv",
                    _ => "frem",
                };
                format!("{r} = {ins} {fl}{lt} {x}, {y}")
            }
            ("neg", [x]) => {
                // El backend AArch64 de LLVM selecciona `fnmadd`/`fmsub` para
                // `fneg(fma(..))`, que no es `-(a*b+c)` cuando el resultado es un cero
                // exacto (da `+0` en vez de `-0`). Una barrera `arithmetic.fence` sobre
                // el operando impide esa fusión (hallado por G3). Pero también impide
                // vectorizar, así que solo va si el operando puede salir de una `fma`. El
                // de x86 no la hace.
                let x = if crate::arch::is_x86_64() || !may_be_fma(b, x) {
                    x.to_string()
                } else {
                    let fenced = self.tmp("fence");
                    em_fence(self, b, lt, sfx, &fenced, x);
                    fenced
                };
                format!("{r} = fneg {fl}{lt} {x}")
            }
            ("abs" | "sqrt" | "floor" | "ceil" | "exp" | "log", [x]) => {
                let f = if op == "abs" { "fabs" } else { op };
                intrinsic(self, f, 1);
                format!("{r} = call {fl}{lt} @llvm.{f}.{sfx}({lt} {x})")
            }
            ("min" | "max", [x, y]) if crate::arch::is_x86_64() && width != FloatWidth::F16 => {
                self.extreme(b, op == "min", lt, x, y, &r);
                return Ok(V::S(r, rty));
            }
            ("min" | "max" | "pow", [x, y]) => {
                let f = match op {
                    "min" => "minimum",
                    "max" => "maximum",
                    _ => "pow",
                };
                intrinsic(self, f, 2);
                format!("{r} = call {fl}{lt} @llvm.{f}.{sfx}({lt} {x}, {lt} {y})")
            }
            ("fma", [x, y, z]) => {
                intrinsic(self, "fma", 3);
                format!("{r} = call {fl}{lt} @llvm.fma.{sfx}({lt} {x}, {lt} {y}, {lt} {z})")
            }
            ("is_nan", [x]) => {
                emit(b, format!("{r} = fcmp uno {lt} {x}, {x}"));
                return Ok(V::S(r, TypeExpr::Bool));
            }
            ("is_finite", [x]) if crate::arch::is_x86_64() => {
                intrinsic(self, "fabs", 1);
                let a = self.tmp("abs");
                emit(b, format!("{a} = call {lt} @llvm.fabs.{sfx}({lt} {x})"));
                emit(b, format!("{r} = fcmp olt {lt} {a}, 0x{:016X}", f64::INFINITY.to_bits()));
                return Ok(V::S(r, TypeExpr::Bool));
            }
            ("is_finite", [x]) => {
                // x - x es +0 para todo x finito y NaN para ±inf y NaN, así que
                // `x - x == 0` equivale a |x| < inf. Sin banderas rápidas: `nnan`/`ninf`
                // lo invalidarían. En Apple M4 el bucle vectorizado de la guarda de
                // `evaluate_orders` va 1,32x más rápido que con `fabs` (docs/07 §5.11).
                let d = self.tmp("fin");
                emit(b, format!("{d} = fsub {lt} {x}, {x}"));
                emit(b, format!("{r} = fcmp oeq {lt} {d}, 0x0000000000000000"));
                return Ok(V::S(r, TypeExpr::Bool));
            }
            ("is_inf", [x]) => {
                intrinsic(self, "fabs", 1);
                let a = self.tmp("abs");
                emit(b, format!("{a} = call {lt} @llvm.fabs.{sfx}({lt} {x})"));
                // |x| == inf solo para ±inf.
                emit(
                    b,
                    format!("{r} = fcmp oeq {lt} {a}, 0x{:016X}", f64::INFINITY.to_bits()),
                );
                return Ok(V::S(r, TypeExpr::Bool));
            }
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) => {
                let pred = match op {
                    "eq" => "oeq",
                    "ne" => "une",
                    "lt" => "olt",
                    "le" => "ole",
                    "gt" => "ogt",
                    _ => "oge",
                };
                emit(b, format!("{r} = fcmp {pred} {lt} {x}, {y}"));
                return Ok(V::S(r, TypeExpr::Bool));
            }
            _ => return Err(self.err(format!("unsupported primitive `{name}`"))),
        };
        emit(b, line);
        Ok(V::S(r, rty))
    }

    #[allow(clippy::too_many_arguments)]
    fn int_op(
        &mut self,
        b: &mut Body,
        name: &str,
        op: &str,
        signed: bool,
        width: IntWidth,
        isem: IntSem,
        vs: &[(String, TypeExpr)],
    ) -> LResult<V> {
        let lt = int_lty(width);
        let bits = int_bits(width);
        let rty = TypeExpr::Int {
            signed,
            width,
            sem: isem,
        };
        let regs: Vec<String> = vs.iter().map(|(r, _)| r.clone()).collect();
        let (min_c, max_c) = int_min_max(signed, width);
        let s = if signed { "s" } else { "u" };
        let r = self.tmp("n");
        match (op, regs.as_slice()) {
            ("add" | "sub" | "mul", [x, y]) => match isem {
                IntSem::Wrap
                    if !signed
                        && op != "sub"
                        && self.cur_node.is_some_and(|n| b.no_wrap.contains(&n)) =>
                {
                    emit(b, format!("{r} = {op} nuw {lt} {x}, {y}"))
                }
                IntSem::Wrap => emit(b, format!("{r} = {op} {lt} {x}, {y}")),
                IntSem::Trap if !signed && self.index_fits(b) => emit(b, format!("{r} = {op} nuw {lt} {x}, {y}")),
                IntSem::Trap if b.defer.is_some() => self.deferred_arith(b, op, signed, width, &r, x, y),
                IntSem::Trap => {
                    let f = format!("llvm.{s}{op}.with.overflow.{lt}");
                    self.decl(format!("declare {{ {lt}, i1 }} @{f}({lt}, {lt})"));
                    let pair = self.tmp("ov");
                    emit(b, format!("{pair} = call {{ {lt}, i1 }} @{f}({lt} {x}, {lt} {y})"));
                    emit(b, format!("{r} = extractvalue {{ {lt}, i1 }} {pair}, 0"));
                    let o = self.tmp("o");
                    emit(b, format!("{o} = extractvalue {{ {lt}, i1 }} {pair}, 1"));
                    let nok = self.tmp("no");
                    emit(b, format!("{nok} = xor i1 {o}, true"));
                    self.trap_unless(b, &nok);
                }
                IntSem::Sat => {
                    // En ARM64 la de LLVM para 64 bits (`mul` y `smulh`) es la más rápida.
                    let own = int_bits(width) < 64 || width == IntWidth::W64 && crate::arch::is_x86_64();
                    if op == "mul" && own {
                        self.mul_sat(b, &r, signed, int_bits(width), x, y);
                    } else if op == "mul" {
                        let f = format!("llvm.{s}mul.fix.sat.{lt}");
                        self.decl(format!("declare {lt} @{f}({lt}, {lt}, i32)"));
                        emit(b, format!("{r} = call {lt} @{f}({lt} {x}, {lt} {y}, i32 0)"));
                    } else {
                        let f = format!("llvm.{s}{op}.sat.{lt}");
                        self.decl(format!("declare {lt} @{f}({lt}, {lt})"));
                        emit(b, format!("{r} = call {lt} @{f}({lt} {x}, {lt} {y})"));
                    }
                }
            },
            // Con un divisor constante LLVM ya multiplica por el inverso.
            ("div" | "rem", [x, y]) if b.defer.is_some() && y.starts_with('%') => {
                self.deferred_div(b, op, signed, width, isem, &r, x, y)
            }
            ("div" | "rem", [x, y]) => {
                let nz = self.tmp("nz");
                emit(b, format!("{nz} = icmp ne {lt} {y}, 0"));
                self.trap_unless(b, &nz);
                if signed {
                    // MIN / -1: `wrap`/`trap` atrapan, `sat` satura a MAX; `rem` da 0.
                    let a = self.tmp("ismin");
                    let c = self.tmp("ism1");
                    let ov = self.tmp("dov");
                    emit(b, format!("{a} = icmp eq {lt} {x}, {min_c}"));
                    emit(b, format!("{c} = icmp eq {lt} {y}, -1"));
                    emit(b, format!("{ov} = and i1 {a}, {c}"));
                    if op == "div" && isem != IntSem::Sat {
                        let nok = self.tmp("no");
                        emit(b, format!("{nok} = xor i1 {ov}, true"));
                        self.trap_unless(b, &nok);
                        emit(b, format!("{r} = sdiv {lt} {x}, {y}"));
                    } else {
                        let ys = self.tmp("ys");
                        emit(b, format!("{ys} = select i1 {ov}, {lt} 1, {lt} {y}"));
                        if op == "div" {
                            let q = self.tmp("q");
                            emit(b, format!("{q} = sdiv {lt} {x}, {ys}"));
                            emit(b, format!("{r} = select i1 {ov}, {lt} {max_c}, {lt} {q}"));
                        } else {
                            emit(b, format!("{r} = srem {lt} {x}, {ys}"));
                        }
                    }
                } else {
                    let ins = if op == "div" { "udiv" } else { "urem" };
                    emit(b, format!("{r} = {ins} {lt} {x}, {y}"));
                }
            }
            ("min" | "max", [x, y]) => {
                let f = format!("llvm.{s}{op}.{lt}");
                self.decl(format!("declare {lt} @{f}({lt}, {lt})"));
                emit(b, format!("{r} = call {lt} @{f}({lt} {x}, {lt} {y})"));
            }
            ("and" | "or" | "xor", [x, y]) => emit(b, format!("{r} = {op} {lt} {x}, {y}")),
            ("not", [x]) => emit(b, format!("{r} = xor {lt} {x}, -1")),
            // Definidos también para 0 (`i1 false`: con 0 dan el ancho, no `poison`).
            ("popcount", [x]) => {
                self.decl(format!("declare {lt} @llvm.ctpop.{lt}({lt})"));
                emit(b, format!("{r} = call {lt} @llvm.ctpop.{lt}({lt} {x})"));
            }
            ("clz" | "ctz", [x]) => {
                let f = if op == "clz" { "ctlz" } else { "cttz" };
                self.decl(format!("declare {lt} @llvm.{f}.{lt}({lt}, i1)"));
                emit(b, format!("{r} = call {lt} @llvm.{f}.{lt}({lt} {x}, i1 false)"));
            }
            ("shl" | "shr", [x, y]) => {
                let k = match isem {
                    IntSem::Wrap => {
                        let k = self.tmp("k");
                        emit(b, format!("{k} = and {lt} {y}, {}", bits - 1));
                        k
                    }
                    IntSem::Trap if b.defer.is_some() => {
                        self.deferred_high_bits(b, lt, y, bits.trailing_zeros());
                        y.clone()
                    }
                    IntSem::Trap => {
                        let okk = self.tmp("okk");
                        emit(b, format!("{okk} = icmp ult {lt} {y}, {bits}"));
                        self.trap_unless(b, &okk);
                        y.clone()
                    }
                    IntSem::Sat => {
                        return Err(self.err(format!("`{name}` with `sat` semantics is not defined")));
                    }
                };
                let ins = match (op, signed) {
                    ("shl", _) => "shl",
                    (_, true) => "ashr",
                    _ => "lshr",
                };
                emit(b, format!("{r} = {ins} {lt} {x}, {k}"));
            }
            ("neg", [x]) => {
                if isem == IntSem::Trap && b.defer.is_some() {
                    emit(b, format!("{r} = sub {lt} 0, {x}"));
                    self.deferred_neg(b, lt, signed, &r, x);
                    return Ok(V::S(r, rty));
                }
                // Desborda si (con signo) x == MIN o (sin signo) x != 0.
                let ov = self.tmp("nov");
                if signed {
                    emit(b, format!("{ov} = icmp eq {lt} {x}, {min_c}"));
                } else {
                    emit(b, format!("{ov} = icmp ne {lt} {x}, 0"));
                }
                match isem {
                    IntSem::Wrap => emit(b, format!("{r} = sub {lt} 0, {x}")),
                    IntSem::Trap => {
                        let nok = self.tmp("no");
                        emit(b, format!("{nok} = xor i1 {ov}, true"));
                        self.trap_unless(b, &nok);
                        emit(b, format!("{r} = sub {lt} 0, {x}"));
                    }
                    IntSem::Sat => {
                        let n = self.tmp("ng");
                        emit(b, format!("{n} = sub {lt} 0, {x}"));
                        let sat = if signed { max_c.clone() } else { "0".into() };
                        emit(b, format!("{r} = select i1 {ov}, {lt} {sat}, {lt} {n}"));
                    }
                }
            }
            ("abs", [x]) => {
                if !signed {
                    emit(b, format!("{r} = add {lt} {x}, 0"));
                } else {
                    self.decl(format!("declare {lt} @llvm.abs.{lt}({lt}, i1)"));
                    let a = self.tmp("ab");
                    emit(b, format!("{a} = call {lt} @llvm.abs.{lt}({lt} {x}, i1 false)"));
                    if isem == IntSem::Trap && b.defer.is_some() {
                        emit(b, format!("{r} = add {lt} {a}, 0"));
                        self.deferred_negative(b, lt, &a);
                        return Ok(V::S(r, rty));
                    }
                    let ov = self.tmp("aov");
                    emit(b, format!("{ov} = icmp eq {lt} {x}, {min_c}"));
                    match isem {
                        IntSem::Wrap => emit(b, format!("{r} = add {lt} {a}, 0")),
                        IntSem::Trap => {
                            let nok = self.tmp("no");
                            emit(b, format!("{nok} = xor i1 {ov}, true"));
                            self.trap_unless(b, &nok);
                            emit(b, format!("{r} = add {lt} {a}, 0"));
                        }
                        IntSem::Sat => {
                            emit(b, format!("{r} = select i1 {ov}, {lt} {max_c}, {lt} {a}"))
                        }
                    }
                }
            }
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) => {
                let pred = match (op, signed) {
                    ("eq", _) => "eq",
                    ("ne", _) => "ne",
                    ("lt", true) => "slt",
                    ("le", true) => "sle",
                    ("gt", true) => "sgt",
                    ("ge", true) => "sge",
                    ("lt", false) => "ult",
                    ("le", false) => "ule",
                    ("gt", false) => "ugt",
                    _ => "uge",
                };
                emit(b, format!("{r} = icmp {pred} {lt} {x}, {y}"));
                return Ok(V::S(r, TypeExpr::Bool));
            }
            _ => return Err(self.err(format!("unsupported primitive `{name}`"))),
        }
        Ok(V::S(r, rty))
    }

    /// Conversión numérica (`spec/numeric-semantics.md` §4).
    /// `fpto{s,u}i` con saturación (NaN → 0) sin `llvm.fpto*.sat`: acota `v` a
    /// `[lo, top)` con `select` de comparaciones ordenadas (NaN queda en `lo`), convierte
    /// un valor ya en rango y corrige con `select` los valores `≥ top` y, con signo, NaN.
    fn sat_float_to_int(&mut self, b: &mut Body, v: &str, sl: &str, dl: &str, signed: bool, n: u32) -> String {
        let f32w = sl == "float";
        // En AArch64 la conversión nativa ya satura. La forma de abajo, además, falla allí
        // con un NaN señalizador: LLVM la baja a `fmaxnm`, que lo devuelve silencioso, y
        // el `fminnm` siguiente da el límite superior en vez de 0.
        if crate::arch::is_aarch64() && n <= 64 {
            // Primero al entero del ancho del origen y luego se recorta: directo a uno más
            // estrecho LLVM no lo vectoriza. Los dos pasos saturan igual que uno.
            let (s, sfx, r) = (if signed { "s" } else { "u" }, float_suffix(sl), self.tmp("cv"));
            let mid = bit_width(sl).max(n);
            self.decl(format!("declare i{mid} @llvm.fpto{s}i.sat.i{mid}.{sfx}({sl})"));
            emit(b, format!("{r} = call i{mid} @llvm.fpto{s}i.sat.i{mid}.{sfx}({sl} {v})"));
            if mid == n {
                return r;
            }
            let top = (1i64 << (n - u32::from(signed))) - 1;
            let clamps = [Some((format!("{s}min"), top)), signed.then(|| ("smax".to_string(), -top - 1))];
            let mut c = r;
            for (op, k) in clamps.into_iter().flatten() {
                let m = self.tmp("sm");
                self.decl(format!("declare i{mid} @llvm.{op}.i{mid}(i{mid}, i{mid})"));
                emit(b, format!("{m} = call i{mid} @llvm.{op}.i{mid}(i{mid} {c}, i{mid} {k})"));
                c = m;
            }
            let t = self.tmp("cv");
            emit(b, format!("{t} = trunc i{mid} {c} to {dl}"));
            return t;
        }
        let lit = |x: f64| if f32w { format!("0x{:016X}", ((x as f32) as f64).to_bits()) } else { format!("0x{:016X}", x.to_bits()) };
        // `top` (2^(n-1) o 2^n) es una potencia de dos: exacta en el tipo, o ∞ en `f32`
        // para 2^128. `below` es el mayor valor representable por debajo.
        let top = 2f64.powi(n as i32 - signed as i32);
        let lo = if signed { -top } else { 0.0 };
        let below = if f32w {
            let t = top as f32;
            (if t.is_infinite() { f32::MAX } else { f32::from_bits(t.to_bits() - 1) }) as f64
        } else {
            f64::from_bits(top.to_bits() - 1)
        };
        let max = if signed { ((1u128 << (n - 1)) - 1).to_string() } else { "-1".to_string() };
        let s = if signed { "si" } else { "ui" };
        let (c1, m1, c2, m2, t) = (self.tmp("sc"), self.tmp("sm"), self.tmp("sc"), self.tmp("sm"), self.tmp("cv"));
        emit(b, format!("{c1} = fcmp ogt {sl} {v}, {}", lit(lo)));
        emit(b, format!("{m1} = select i1 {c1}, {sl} {v}, {sl} {}", lit(lo)));
        emit(b, format!("{c2} = fcmp olt {sl} {m1}, {}", lit(below)));
        emit(b, format!("{m2} = select i1 {c2}, {sl} {m1}, {sl} {}", lit(below)));
        emit(b, format!("{t} = fpto{s} {sl} {m2} to {dl}"));
        let (big, r1) = (self.tmp("sb"), self.tmp("cv"));
        let top_lit = if f32w && (top as f32).is_infinite() { "0x7FF0000000000000".to_string() } else { lit(top) };
        emit(b, format!("{big} = fcmp oge {sl} {v}, {top_lit}"));
        emit(b, format!("{r1} = select i1 {big}, {dl} {max}, {dl} {t}"));
        if !signed {
            return r1;
        }
        let (nan, r) = (self.tmp("sn"), self.tmp("cv"));
        emit(b, format!("{nan} = fcmp uno {sl} {v}, 0.0"));
        emit(b, format!("{r} = select i1 {nan}, {dl} 0, {dl} {r1}"));
        r
    }

    fn gen_cast(
        &mut self,
        b: &mut Body,
        v: &str,
        src: &TypeExpr,
        dst: &TypeExpr,
    ) -> LResult<String> {
        let (sl, dl) = (self.lty(src)?, self.lty(dst)?);
        if let Some(r) = self.half_cast(b, v, src, dst) {
            return Ok(r);
        }
        if let (TypeExpr::Float { width: fw, .. }, TypeExpr::Int { signed, width, sem }) = (src, dst)
            && *sem != IntSem::Sat
            && b.defer.is_some()
        {
            return Ok(self.deferred_float_to_int(b, v, *fw, *signed, *width));
        }
        match (src, dst) {
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) => {
                if sl == dl {
                    return Ok(v.to_string());
                }
                let ins = if bit_width(sl) < bit_width(dl) {
                    "fpext"
                } else {
                    "fptrunc"
                };
                let r = self.tmp("cv");
                emit(b, format!("{r} = {ins} {sl} {v} to {dl}"));
                Ok(r)
            }
            (TypeExpr::Bool, TypeExpr::Bool) => Ok(v.to_string()),
            (TypeExpr::Bool, TypeExpr::Int { .. }) => {
                let r = self.tmp("cv");
                emit(b, format!("{r} = zext i1 {v} to {dl}"));
                Ok(r)
            }
            // `f16` -> entero: se amplía antes a `f32` (exacto), donde los límites del
            // rango del destino son representables (en `half`, 2^31 ya sería ∞).
            (TypeExpr::Float { width: FloatWidth::F16, sem }, TypeExpr::Int { .. }) => {
                let wide = TypeExpr::Float { width: FloatWidth::F32, sem: *sem };
                let x = self.tmp("cv");
                emit(b, format!("{x} = fpext half {v} to float"));
                self.gen_cast(b, &x, &wide, dst)
            }
            (TypeExpr::Int { signed, .. }, TypeExpr::Float { .. }) => {
                let ins = if *signed { "sitofp" } else { "uitofp" };
                let r = self.tmp("cv");
                emit(b, format!("{r} = {ins} {sl} {v} to {dl}"));
                Ok(r)
            }
            (
                TypeExpr::Float { width: fw, .. },
                TypeExpr::Int {
                    signed,
                    width,
                    sem,
                },
            ) => {
                let s = if *signed { "si" } else { "ui" };
                if *sem == IntSem::Sat {
                    // `llvm.fpto*.sat` de vectores: en AArch64 es `fcvtzs`/`fcvtzu`, pero en
                    // x86 LLVM lo separa por elementos (unas seis instrucciones escalares por
                    // elemento). La forma acotada se vectoriza en las dos.
                    return Ok(self.sat_float_to_int(b, v, sl, dl, *signed, int_bits(*width)));
                }
                // `wrap`/`trap`: NaN o valor truncado fuera de rango atrapan.
                let n = int_bits(*width);
                let mant = if *fw == FloatWidth::F32 { 24 } else { 53 };
                let (lo_pred, lo_val, hi_val) = if *signed {
                    let min = -(2f64.powi(n as i32 - 1));
                    if n <= mant {
                        ("ogt", min - 1.0, -min)
                    } else {
                        ("oge", min, -min)
                    }
                } else {
                    ("ogt", -1.0, 2f64.powi(n as i32))
                };
                let as_lit = |x: f64| {
                    if sl == "float" {
                        format!("0x{:016X}", ((x as f32) as f64).to_bits())
                    } else {
                        format!("0x{:016X}", x.to_bits())
                    }
                };
                let c1 = self.tmp("lo");
                let c2 = self.tmp("hi");
                let ok = self.tmp("rng");
                emit(b, format!("{c1} = fcmp {lo_pred} {sl} {v}, {}", as_lit(lo_val)));
                emit(b, format!("{c2} = fcmp olt {sl} {v}, {}", as_lit(hi_val)));
                emit(b, format!("{ok} = and i1 {c1}, {c2}"));
                self.trap_unless(b, &ok);
                let r = self.tmp("cv");
                emit(b, format!("{r} = fpto{s} {sl} {v} to {dl}"));
                Ok(r)
            }
            (
                TypeExpr::Int {
                    signed: ss,
                    width: sw,
                    ..
                },
                TypeExpr::Int {
                    signed: ds,
                    width: dw,
                    sem,
                },
            ) => self.int_cast(b, v, *ss, *sw, *ds, *dw, *sem),
            _ => Err(self.err(format!("cast from `{src:?}` to `{dst:?}` is not supported"))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn int_cast(
        &mut self,
        b: &mut Body,
        v: &str,
        ss: bool,
        sw: IntWidth,
        ds: bool,
        dw: IntWidth,
        sem: IntSem,
    ) -> LResult<String> {
        let (sl, dl) = (int_lty(sw), int_lty(dw));
        let (wsb, wdb) = (int_bits(sw), int_bits(dw));
        if sem == IntSem::Sat && wsb < 128 && wdb < 128 {
            return Ok(self.sat_int_cast(b, v, (ss, wsb), (ds, wdb)));
        }
        // Bits del resultado módulo 2^N.
        let bits = if wdb > wsb {
            let r = self.tmp("cv");
            let ext = if ss { "sext" } else { "zext" };
            emit(b, format!("{r} = {ext} {sl} {v} to {dl}"));
            r
        } else if wdb < wsb {
            let r = self.tmp("cv");
            emit(b, format!("{r} = trunc {sl} {v} to {dl}"));
            r
        } else {
            v.to_string()
        };
        if sem == IntSem::Trap && b.defer.is_some() {
            match (ss, ds) {
                (true, false) if wdb >= wsb => self.deferred_negative(b, sl, v),
                (false, true) if wdb == wsb => self.deferred_negative(b, sl, v),
                _ if wdb >= wsb => {}
                (true, true) => {
                    // Cabe si `v + 2^(N-1)` no tiene bits por encima de N.
                    let up = self.tmp("bk");
                    emit(b, format!("{up} = add {sl} {v}, {}", 1u64 << (wdb - 1)));
                    self.deferred_high_bits(b, sl, &up, wdb);
                }
                (false, true) => self.deferred_high_bits(b, sl, v, wdb - 1),
                (_, false) => self.deferred_high_bits(b, sl, v, wdb),
            }
            return Ok(bits);
        }
        // ¿El valor matemático cabe en el tipo destino?
        let fits: Option<String> = if wdb > wsb {
            (ss && !ds).then(|| {
                let f = self.tmp("fit");
                emit(b, format!("{f} = icmp sge {sl} {v}, 0"));
                f
            })
        } else if wdb == wsb {
            (ss != ds).then(|| {
                let f = self.tmp("fit");
                emit(b, format!("{f} = icmp sge {sl} {v}, 0"));
                f
            })
        } else {
            let f = self.tmp("fit");
            match (ss, ds) {
                (true, true) => {
                    let back = self.tmp("bk");
                    emit(b, format!("{back} = sext {dl} {bits} to {sl}"));
                    emit(b, format!("{f} = icmp eq {sl} {back}, {v}"));
                }
                (false, true) => {
                    emit(b, format!("{f} = icmp ult {sl} {v}, {}", 1u128 << (wdb - 1)));
                }
                (_, false) => {
                    emit(b, format!("{f} = icmp ult {sl} {v}, {}", 1u128 << wdb));
                }
            }
            Some(f)
        };
        let Some(fits) = fits else {
            return Ok(bits);
        };
        match sem {
            IntSem::Wrap => Ok(bits),
            IntSem::Trap => {
                self.trap_unless(b, &fits);
                Ok(bits)
            }
            IntSem::Sat => {
                let (min_c, max_c) = int_min_max(ds, dw);
                let clamp = if ss {
                    let neg = self.tmp("neg");
                    emit(b, format!("{neg} = icmp slt {sl} {v}, 0"));
                    let c = self.tmp("cl");
                    emit(b, format!("{c} = select i1 {neg}, {dl} {min_c}, {dl} {max_c}"));
                    c
                } else {
                    max_c
                };
                let r = self.tmp("cv");
                emit(b, format!("{r} = select i1 {fits}, {dl} {bits}, {dl} {clamp}"));
                Ok(r)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Llamadas
    // -----------------------------------------------------------------------

    /// `io.<op>` (spec/io.md): una llamada a `runtime/osir_io.c`, que da el código de error
    /// por un puntero (0 si fue bien).
    fn gen_io(&mut self, b: &mut Body, node: &Node, op: IoOp, args: &[Expr]) -> LResult<Vec<V>> {
        let fd_t = TypeExpr::Int { signed: true, width: IntWidth::W32, sem: IntSem::Wrap };
        let err_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let needs_errp = matches!(
            op,
            IoOp::Open
                | IoOp::Size
                | IoOp::Map
                | IoOp::MapOut
                | IoOp::Read
                | IoOp::ReadWait
                | IoOp::Write
                | IoOp::WriteWait
                | IoOp::Post
                | IoOp::ReadSome
                | IoOp::ReadAt
                | IoOp::WriteSome
                | IoOp::Poll
                | IoOp::Listen
                | IoOp::Accept
                | IoOp::Connect
        );
        let errp = if needs_errp {
            let p = self.tmp("ioerrp");
            let _ = writeln!(b.entry_allocas, "  {p} = alloca i32, align 4");
            p
        } else {
            String::new()
        };
        let load_err = |em: &mut Self, b: &mut Body| {
            let e = em.tmp("ioerr");
            emit(b, format!("{e} = load i32, ptr {errp}, align 4"));
            V::S(e, err_t.clone())
        };
        let byte_ptr = |em: &mut Self, sv: &SliceV| match &sv.mem {
            Mem::Scalar(p) => Ok(p.clone()),
            _ => Err(em.err("`io.*` needs a plain byte slice")),
        };
        Ok(match op {
            IoOp::Open => {
                let sv = self.slice_of(b, &args[0])?;
                let p = byte_ptr(self, &sv)?;
                let (flags, _) = self.eval_scalar(b, &args[1], Some(&err_t))?;
                self.decl("declare i32 @osir_io_open(ptr nocapture readonly, i64, i32, ptr nocapture writeonly) nounwind".into());
                let fd = self.tmp("iofd");
                emit(b, format!("{fd} = call i32 @osir_io_open(ptr {p}, i64 {}, i32 {flags}, ptr {errp})", sv.len));
                vec![V::S(fd, fd_t), load_err(self, b), V::Tok]
            }
            IoOp::Size => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                self.decl("declare i64 @osir_io_size(i32, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("iosz");
                emit(b, format!("{n} = call i64 @osir_io_size(i32 {fd}, ptr {errp})"));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok]
            }
            IoOp::Preallocate => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let len = self.index_reg(b, &args[1])?;
                self.decl("declare i32 @osir_io_preallocate(i32, i64) nounwind".into());
                let e = self.tmp("iopre");
                emit(b, format!("{e} = call i32 @osir_io_preallocate(i32 {fd}, i64 {len})"));
                vec![V::S(e, err_t), V::Tok]
            }
            IoOp::Map | IoOp::MapOut => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let off = self.index_reg(b, &args[1])?;
                let len = self.index_reg(b, &args[2])?;
                let is_out = op == IoOp::MapOut;
                let fname = if is_out { "osir_io_map_out" } else { "osir_io_map" };
                self.decl(format!("declare ptr @{fname}(i32, i64, i64, ptr nocapture writeonly) nounwind"));
                let p = self.tmp("iomap");
                emit(b, format!("{p} = call noalias ptr @{fname}(i32 {fd}, i64 {off}, i64 {len}, ptr {errp})"));
                let err = load_err(self, b);
                let V::S(e, _) = &err else { unreachable!() };
                // Si falla, la proyección queda vacía.
                let (ok, n) = (self.tmp("iomok"), self.tmp("iomlen"));
                emit(b, format!("{ok} = icmp eq i32 {e}, 0"));
                emit(b, format!("{n} = select i1 {ok}, i64 {len}, i64 0"));
                self.last_map = Some((p.clone(), n.clone()));
                let sv = SliceV {
                    name: node.bindings.first().cloned().unwrap_or_default(),
                    elem: TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
                    len: n,
                    mem: Mem::Scalar(p),
                    attrs: PtrAttrs { noalias: true, readonly: !is_out, writeonly: false },
                    atomic: None,
                };
                vec![V::Slice(Rc::new(sv)), V::Tok, err, V::Tok]
            }
            IoOp::Read => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                let off = self.index_reg(b, &args[2])?;
                self.decl("declare i64 @osir_io_read(i32, ptr nocapture, i64, i64, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("iord");
                emit(b, format!("{n} = call i64 @osir_io_read(i32 {fd}, ptr {p}, i64 {off}, i64 {}, ptr {errp})", sv.len));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::ReadStart | IoOp::ReadAhead => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                let off = self.index_reg(b, &args[2])?;
                let len = self.index_reg(b, &args[3])?;
                let ok = self.tmp("rsok");
                emit(b, format!("{ok} = icmp ule i64 {len}, {}", sv.len));
                self.trap_unless(b, &ok);
                // Sin `nocapture`: el hilo lector se queda el puntero hasta la espera.
                let start = op.name();
                self.decl(format!("declare i64 @osir_io_{start}(i32, ptr, i64, i64) nounwind"));
                let h = self.tmp("rsh");
                emit(b, format!("{h} = call i64 @osir_io_{start}(i32 {fd}, ptr {p}, i64 {off}, i64 {len})"));
                vec![V::S(h, TypeExpr::u64_wrap()), V::Tok, V::Tok]
            }
            IoOp::ReadWait => {
                let (h, _) = self.eval_scalar(b, &args[0], Some(&TypeExpr::u64_wrap()))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                self.decl("declare i64 @osir_io_read_wait(i64, ptr, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("rwn");
                emit(b, format!("{n} = call i64 @osir_io_read_wait(i64 {h}, ptr {p}, ptr {errp})"));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::Write => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                self.decl("declare i64 @osir_io_write(i32, ptr nocapture readonly, i64, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("iowr");
                emit(b, format!("{n} = call i64 @osir_io_write(i32 {fd}, ptr {p}, i64 {}, ptr {errp})", sv.len));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::WriteStart => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                let len = self.index_reg(b, &args[2])?;
                let ok = self.tmp("wsok");
                emit(b, format!("{ok} = icmp ule i64 {len}, {}", sv.len));
                self.trap_unless(b, &ok);
                // Sin `nocapture`: el hilo escritor se queda el puntero hasta la espera.
                self.decl("declare i64 @osir_io_write_start(i32, ptr readonly, i64) nounwind".into());
                let h = self.tmp("wsh");
                emit(b, format!("{h} = call i64 @osir_io_write_start(i32 {fd}, ptr {p}, i64 {len})"));
                vec![V::S(h, TypeExpr::u64_wrap()), V::Tok, V::Tok]
            }
            IoOp::PwriteStart => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                let off = self.index_reg(b, &args[2])?;
                let len = self.index_reg(b, &args[3])?;
                let ok = self.tmp("pwsok");
                emit(b, format!("{ok} = icmp ule i64 {len}, {}", sv.len));
                self.trap_unless(b, &ok);
                self.decl("declare i64 @osir_io_pwrite_start(i32, ptr readonly, i64, i64) nounwind".into());
                let h = self.tmp("pwsh");
                emit(b, format!("{h} = call i64 @osir_io_pwrite_start(i32 {fd}, ptr {p}, i64 {off}, i64 {len})"));
                vec![V::S(h, TypeExpr::u64_wrap()), V::Tok, V::Tok]
            }
            IoOp::WriteWait => {
                let (h, _) = self.eval_scalar(b, &args[0], Some(&TypeExpr::u64_wrap()))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                self.decl("declare i64 @osir_io_write_wait(i64, ptr, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("wwn");
                emit(b, format!("{n} = call i64 @osir_io_write_wait(i64 {h}, ptr {p}, ptr {errp})"));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::Post | IoOp::ReadSome | IoOp::WriteSome | IoOp::ReadAt => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                let at = self.index_reg(b, &args[2])?;
                let len = self.index_reg(b, &args[3])?;
                let (ok1, rest, ok2, ok) = (self.tmp("sma"), self.tmp("smr"), self.tmp("smb"), self.tmp("smok"));
                emit(b, format!("{ok1} = icmp ule i64 {at}, {}", sv.len));
                emit(b, format!("{rest} = sub i64 {}, {at}", sv.len));
                emit(b, format!("{ok2} = icmp ule i64 {len}, {rest}"));
                emit(b, format!("{ok} = and i1 {ok1}, {ok2}"));
                self.trap_unless(b, &ok);
                let q = self.tmp("smp");
                emit(b, format!("{q} = getelementptr inbounds i8, ptr {p}, i64 {at}"));
                let (f, access) = (op.name(), if op.writes_buffer() { "" } else { " readonly" });
                let (off_ty, off) = if op == IoOp::ReadAt {
                    (" i64,", format!(" i64 {},", self.eval_scalar(b, &args[4], Some(&TypeExpr::u64_wrap()))?.0))
                } else {
                    ("", String::new())
                };
                self.decl(format!("declare i64 @osir_io_{f}(i32, ptr nocapture{access}, i64,{off_ty} ptr nocapture writeonly) nounwind"));
                let n = self.tmp("smn");
                emit(b, format!("{n} = call i64 @osir_io_{f}(i32 {fd}, ptr {q}, i64 {len},{off} ptr {errp})"));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::Poll => {
                let sv = self.slice_of(b, &args[0])?;
                let p = byte_ptr(self, &sv)?;
                let count = self.index_reg(b, &args[1])?;
                let (wait, _) = self.eval_scalar(b, &args[2], Some(&TypeExpr::u64_wrap()))?;
                let ok = self.tmp("plok");
                emit(b, format!("{ok} = icmp ule i64 {count}, {}", sv.len));
                self.trap_unless(b, &ok);
                self.decl("declare i64 @osir_io_poll(ptr nocapture, i64, i64, ptr nocapture writeonly) nounwind".into());
                let n = self.tmp("pln");
                emit(b, format!("{n} = call i64 @osir_io_poll(ptr {p}, i64 {count}, i64 {wait}, ptr {errp})"));
                vec![V::S(n, TypeExpr::u64_wrap()), load_err(self, b), V::Tok, V::Tok]
            }
            IoOp::Flush => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                self.decl("declare i32 @osir_io_flush(i32) nounwind".into());
                let e = self.tmp("iofl");
                emit(b, format!("{e} = call i32 @osir_io_flush(i32 {fd})"));
                vec![V::S(e, err_t), V::Tok]
            }
            IoOp::Listen => {
                let (addr, _) = self.eval_scalar(b, &args[0], Some(&err_t))?;
                let (port, _) = self.eval_scalar(b, &args[1], Some(&err_t))?;
                let portp = self.tmp("ioportp");
                let _ = writeln!(b.entry_allocas, "  {portp} = alloca i32, align 4");
                self.decl("declare i32 @osir_io_listen(i32, i32, ptr nocapture writeonly, ptr nocapture writeonly) nounwind".into());
                let fd = self.tmp("iols");
                emit(b, format!("{fd} = call i32 @osir_io_listen(i32 {addr}, i32 {port}, ptr {portp}, ptr {errp})"));
                let got = self.tmp("ioport");
                emit(b, format!("{got} = load i32, ptr {portp}, align 4"));
                vec![V::S(fd, fd_t), V::S(got, err_t.clone()), load_err(self, b), V::Tok]
            }
            IoOp::Accept => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                self.decl("declare i32 @osir_io_accept(i32, ptr nocapture writeonly) nounwind".into());
                let c = self.tmp("ioac");
                emit(b, format!("{c} = call i32 @osir_io_accept(i32 {fd}, ptr {errp})"));
                vec![V::S(c, fd_t), load_err(self, b), V::Tok]
            }
            IoOp::Connect => {
                let (addr, _) = self.eval_scalar(b, &args[0], Some(&err_t))?;
                let (port, _) = self.eval_scalar(b, &args[1], Some(&err_t))?;
                let (wait, _) = self.eval_scalar(b, &args[2], Some(&TypeExpr::u64_wrap()))?;
                self.decl("declare i32 @osir_io_connect(i32, i32, i64, ptr nocapture writeonly) nounwind".into());
                let c = self.tmp("iocn");
                emit(b, format!("{c} = call i32 @osir_io_connect(i32 {addr}, i32 {port}, i64 {wait}, ptr {errp})"));
                vec![V::S(c, fd_t), load_err(self, b), V::Tok]
            }
            IoOp::Allgather | IoOp::AllgatherStart => {
                let peers = self.slice_of(b, &args[0])?;
                let peers_p = byte_ptr(self, &peers)?;
                let me = self.index_reg(b, &args[1])?;
                let buf = self.slice_of(b, &args[2])?;
                let buf_p = byte_ptr(self, &buf)?;
                let cuts = self.slice_of(b, &args[3])?;
                let cuts_p = byte_ptr(self, &cuts)?;
                let (wait, _) = self.eval_scalar(b, &args[4], Some(&TypeExpr::u64_wrap()))?;
                let name = op.name();
                let bytes = buf.elem.view_bytes().ok_or_else(|| self.err(format!("`io.{name}` needs a slice of numbers")))?;
                // En segundo plano, el búfer se lo queda el runtime hasta la espera: sin `nocapture`.
                let (ty, hold, bad) = if op == IoOp::Allgather { ("i32", " nocapture", "-1") } else { ("i64", "", "0") };
                self.decl(format!(
                    "declare {ty} @osir_io_{name}(ptr nocapture readonly, i64, i64, ptr{hold}, i64, i64, ptr nocapture readonly, i64, i64) nounwind"
                ));
                let e = self.tmp("ioag");
                emit(
                    b,
                    format!(
                        "{e} = call {ty} @osir_io_{name}(ptr {peers_p}, i64 {}, i64 {me}, ptr {buf_p}, i64 {}, i64 {bytes}, ptr {cuts_p}, i64 {}, i64 {wait})",
                        peers.len, buf.len, cuts.len
                    ),
                );
                // Los cortes los mira el runtime: este valor, si no caben en el búfer o van hacia atrás.
                let ok = self.tmp("agok");
                emit(b, format!("{ok} = icmp ne {ty} {e}, {bad}"));
                self.trap_unless(b, &ok);
                vec![V::S(e, if op == IoOp::Allgather { err_t } else { TypeExpr::u64_wrap() }), V::Tok, V::Tok]
            }
            IoOp::AllgatherWait => {
                let (h, _) = self.eval_scalar(b, &args[0], Some(&TypeExpr::u64_wrap()))?;
                let sv = self.slice_of(b, &args[1])?;
                let p = byte_ptr(self, &sv)?;
                self.decl("declare i32 @osir_io_allgather_wait(i64, ptr) nounwind".into());
                let e = self.tmp("agw");
                emit(b, format!("{e} = call i32 @osir_io_allgather_wait(i64 {h}, ptr {p})"));
                vec![V::S(e, err_t), V::Tok, V::Tok]
            }
            IoOp::Stream => return self.gen_stream(b, node, args),
            IoOp::Clock => {
                self.decl("declare i64 @osir_io_clock() nounwind".into());
                let t = self.tmp("ioclk");
                emit(b, format!("{t} = call i64 @osir_io_clock()"));
                vec![V::S(t, TypeExpr::u64_wrap()), V::Tok]
            }
            IoOp::Close => {
                let (fd, _) = self.eval_scalar(b, &args[0], Some(&fd_t))?;
                self.decl("declare i32 @osir_io_close(i32) nounwind".into());
                let e = self.tmp("iocl");
                emit(b, format!("{e} = call i32 @osir_io_close(i32 {fd})"));
                vec![V::S(e, err_t), V::Tok]
            }
        })
    }

    /// Un aviso para contar ([`osir_core::counts`]). De un slice da el largo; de un token o un
    /// registro, nada.
    fn gen_count(&mut self, b: &mut Body, args: &[Expr]) -> LResult<()> {
        if self.quiet {
            return Ok(());
        }
        let id = match args.first() {
            Some(Expr::Lit(Literal::UInt(id), _)) => *id,
            _ => return Err(self.err("`osir.count` needs a literal number")),
        };
        let Some(value) = args.get(1) else {
            self.decl("declare void @osir_cuenta_paso(i64)".into());
            emit(b, format!("call void @osir_cuenta_paso(i64 {id})"));
            return Ok(());
        };
        // Par 2D: osir.count(id, a, b)
        if args.len() == 3 {
            let (Some((ca, a)), Some((cb, c))) = (self.counted(b, value)?, self.counted(b, &args[2])?) else { return Ok(()) };
            if ca == 3 || cb == 3 {
                return Err(self.err("--count: los pares son de enteros"));
            }
            let signos = u64::from(ca == 2) | u64::from(cb == 2) << 1;
            self.decl("declare void @osir_cuenta_par(i64, i64, i64, i64)".into());
            emit(b, format!("call void @osir_cuenta_par(i64 {id}, i64 {a}, i64 {c}, i64 {signos})"));
            return Ok(());
        }
        let Some((clase, reg)) = self.counted(b, value)? else { return Ok(()) };
        let ty = if clase == 3 { "double" } else { "i64" };
        // Condicional: osir.count(id, val, cond, op, umbral)
        if let [_, _, cond, op, imm] = args {
            let si = self.count_condition(b, cond, op, imm)?;
            if clase == 3 {
                self.decl("declare void @osir_cuenta_si_real(i64, double, i64)".into());
                emit(b, format!("call void @osir_cuenta_si_real(i64 {id}, double {reg}, i64 {si})"));
            } else {
                self.decl("declare void @osir_cuenta_si(i64, i64, i64, i64)".into());
                emit(b, format!("call void @osir_cuenta_si(i64 {id}, i64 {clase}, i64 {reg}, i64 {si})"));
            }
            return Ok(());
        }
        let callee = ["natural", "signo", "real", "bool", "largo"][clase as usize - 1];
        self.decl(format!("declare void @osir_cuenta_{callee}(i64, {ty})"));
        emit(b, format!("call void @osir_cuenta_{callee}(i64 {id}, {ty} {reg})"));
        Ok(())
    }

    /// Un valor que se puede contar, en 64 bits, y su clase en `osir_cuenta.c`; nada de un token o un registro.
    fn counted(&mut self, b: &mut Body, name: &Expr) -> LResult<Option<(u8, String)>> {
        let Expr::Var(name) = name else { return Err(self.err("`osir.count` needs a name")) };
        let (reg, ty) = match b.vals.get(name).cloned() {
            Some(V::Slice(sv)) => return Ok(Some((5, sv.len.clone()))),
            Some(V::S(reg, ty)) => (reg, ty),
            _ => return Ok(None),
        };
        let (clase, to, how) = match &ty {
            TypeExpr::Bool => (4, "i64", "zext"),
            TypeExpr::Int { width: IntWidth::W128, .. } => return Ok(None),
            TypeExpr::Int { signed: true, .. } => (2, "i64", "sext"),
            TypeExpr::Int { .. } => (1, "i64", "zext"),
            TypeExpr::Float { .. } => (3, "double", "fpext"),
            _ => return Ok(None),
        };
        let from = self.lty(&ty)?;
        if from == to {
            return Ok(Some((clase, reg)));
        }
        let r = self.tmp("cuenta");
        emit(b, format!("{r} = {how} {from} {reg} to {to}"));
        Ok(Some((clase, r)))
    }

    /// Si se cumple la condición de un aviso, como `i64`.
    fn count_condition(&mut self, b: &mut Body, name: &Expr, op: &Expr, imm: &Expr) -> LResult<String> {
        let Expr::Lit(Literal::UInt(op @ 1..=6), _) = op else { return Err(self.err("`osir.count` condition needs an op")) };
        let Expr::Lit(imm, _) = imm else { return Err(self.err("`osir.count` condition needs a number")) };
        let doble = matches!(name, Expr::Var(n) if matches!(b.vals.get(n), Some(V::S(_, TypeExpr::Float { width: FloatWidth::F64, .. }))));
        let Some((clase, reg)) = self.counted(b, name)? else {
            return Err(self.err("--count: no se puede comparar ese valor con un número"));
        };
        let i = self.tmp("cuenta");
        if clase == 3 {
            // El umbral, con la precisión del valor, como en la GPU.
            let x = match imm { Literal::Float(x) => *x, Literal::UInt(n) => *n as i64 as f64, Literal::Bool(b) => f64::from(u8::from(*b)) };
            let x = if doble { x } else { f64::from(x as f32) };
            let pred = ["olt", "ole", "oeq", "une", "ogt", "oge"][*op as usize - 1];
            emit(b, format!("{i} = fcmp {pred} double {reg}, 0x{:016X}", x.to_bits()));
        } else {
            let (op, n) = match osir_core::counts::int_threshold(*op, imm, clase == 2) {
                Ok(c) => c,
                Err(siempre) => return Ok(u64::from(siempre).to_string()),
            };
            let pred = if clase == 2 { ["slt", "sle", "eq", "ne", "sgt", "sge"] } else { ["ult", "ule", "eq", "ne", "ugt", "uge"] };
            emit(b, format!("{i} = icmp {} i64 {reg}, {n}", pred[op as usize - 1]));
        }
        let r = self.tmp("cuenta");
        emit(b, format!("{r} = zext i1 {i} to i64"));
        Ok(r)
    }

    fn gen_foreign_call(&mut self, b: &mut Body, callee: &str, args: &[Expr]) -> LResult<Vec<V>> {
        let decl = self
            .module
            .find_foreign(callee)
            .cloned()
            .ok_or_else(|| self.err(format!("unknown foreign function `{callee}`")))?;
        let ret = foreign_llvm_ret(&decl).map_err(|m| self.err(m))?;
        let mut llvm_args = Vec::new();
        for ((_, pty), a) in decl.params.iter().zip(args) {
            if pty.is_erased() {
                continue;
            }
            if matches!(pty, TypeExpr::Slice { .. }) {
                let sv = self.slice_of(b, a)?;
                let ptr = match &sv.mem {
                    Mem::Scalar(p) | Mem::Aos { ptr: p, .. } => p.clone(),
                    Mem::Soa(_) => return Err(self.err("a SoA record slice cannot cross to foreign code")),
                    Mem::Fe3 { .. } => return Err(self.err("a compressed slice cannot cross to foreign code")),
                };
                llvm_args.push(format!("ptr {ptr}"));
                llvm_args.push(format!("i64 {}", sv.len));
                continue;
            }
            let abi = llvm_scalar_abi_ty(pty).ok_or_else(|| {
                self.err(format!("foreign parameter type `{pty:?}` is not supported"))
            })?;
            let (reg, ty) = self.eval_scalar(b, a, Some(pty))?;
            if ty == TypeExpr::Bool && abi == "i8" {
                let z = self.tmp("zx");
                emit(b, format!("{z} = zext i1 {reg} to i8"));
                llvm_args.push(format!("i8 zeroext {z}"));
            } else if self.lty(&ty)? == abi {
                llvm_args.push(format!("{abi} {}{reg}", ext_attr(pty)));
            } else {
                return Err(self.err(format!("argument type mismatch in foreign call `{callee}`")));
            }
        }
        let mut call_val = match ret {
            Some((abi, ty)) => {
                let r = self.tmp("fc");
                emit(
                    b,
                    format!("{r} = call {}{abi} @{callee}({})", ext_attr(&ty), llvm_args.join(", ")),
                );
                if abi == "i8" && ty == TypeExpr::Bool {
                    let t = self.tmp("tr");
                    emit(b, format!("{t} = icmp ne i8 {r}, 0"));
                    Some(V::S(t, ty))
                } else {
                    Some(V::S(r, ty))
                }
            }
            None => {
                emit(b, format!("call void @{callee}({})", llvm_args.join(", ")));
                None
            }
        };
        Ok(decl
            .returns
            .iter()
            .map(|t| {
                if t.is_erased() {
                    V::Tok
                } else {
                    call_val.take().unwrap_or(V::Tok)
                }
            })
            .collect())
    }

    // A fixed automatic dispatch only forwards caller-owned slices and
    // returns the branch's state tokens. Keep the public branch as the
    // one implementation, including its parallel launcher. The variant
    // site still handles forced choices and records the last branch.
    fn fixed_dispatch(&self) -> bool {
        if !matches!(self.module.schedules.get(&self.func.name).map(|s| &s.sample.target),
                     Some(SampleTarget::Dispatch { .. })) {
            return false;
        }
        let [id] = self.module.region(self.func.body).nodes.as_slice() else {
            return false;
        };
        match &self.module.node(*id).kind {
            NodeKind::Call { .. } => true,
            NodeKind::Variant { arms, .. } => matches!(arms.as_slice(), [
                (BoolExpr::Cmp { left: Expr::Lit(..), right: Expr::Lit(..), .. }, _)
            ]),
            _ => false,
        }
    }

    /// Tipo LLVM de lo que devuelve una función: nada, un valor o una estructura con todos.
    fn ret_lty<'t>(&mut self, rets: impl Iterator<Item = &'t TypeExpr>) -> LResult<String> {
        let ts: Vec<&TypeExpr> = rets.collect();
        Ok(match ts.as_slice() {
            [] => "void".into(),
            [t] => abi_ret(self.lty(t)?, t),
            ts => {
                let ls = ts.iter().map(|t| self.lty(t).map(|l| l.to_string())).collect::<LResult<Vec<_>>>()?;
                format!("{{ {} }}", ls.join(", "))
            }
        })
    }

    /// Llamada a otra función del módulo con el mismo ABI genérico.
    fn gen_call(&mut self, b: &mut Body, callee: &str, args: &[Expr]) -> LResult<Vec<V>> {
        let decl = self
            .module
            .find_function(callee)
            .cloned()
            .ok_or_else(|| self.err(format!("unknown function `{callee}`")))?;
        let llvm_args = self.call_args(b, &decl, args)?;
        let rets: Vec<TypeExpr> = decl.returns.iter().filter(|(_, t)| !t.is_erased()).map(|(_, t)| t.clone()).collect();
        let inline = self.module.region(decl.body).hints.iter().any(|h| matches!(h, Hint::Inline { .. }));
        let how = if inline { " alwaysinline" } else { "" };
        let mut call_vals = match rets.as_slice() {
            [t] => {
                let lt = self.lty(t)?;
                let r = self.tmp("call");
                emit(b, format!("{r} = call {} @{callee}({}){how}", abi_ret(lt, t), llvm_args.join(", ")));
                vec![V::S(r, t.clone())]
            }
            [_, _, ..] => {
                let (r, lt) = (self.tmp("call"), self.ret_lty(rets.iter())?);
                emit(b, format!("{r} = call {lt} @{callee}({}){how}", llvm_args.join(", ")));
                let mut vs = Vec::new();
                for (i, t) in rets.iter().enumerate() {
                    let x = self.tmp("call");
                    emit(b, format!("{x} = extractvalue {lt} {r}, {i}"));
                    vs.push(V::S(x, t.clone()));
                }
                vs
            }
            [] => {
                let args = llvm_args.join(", ");
                if self.fixed_dispatch() && !inline {
                    emit(b, format!("tail call void @{callee}({args}) noinline"));
                } else {
                    emit(b, format!("call void @{callee}({args}){how}"));
                }
                vec![]
            }
        }
        .into_iter();
        Ok(decl
            .returns
            .iter()
            .map(|(_, t)| {
                if t.is_erased() {
                    V::Tok
                } else {
                    call_vals.next().unwrap_or(V::Tok)
                }
            })
            .collect())
    }

    /// Los argumentos de una llamada a `decl`: cada uno, `tipo atributos registro`.
    fn call_args(&mut self, b: &mut Body, decl: &FnDecl, args: &[Expr]) -> LResult<Vec<String>> {
        let callee = &decl.name;
        let mut llvm_args = Vec::new();
        for ((pname, pty), a) in decl.params.iter().zip(args) {
            if pty.is_erased() {
                continue;
            }
            match self.eval(b, a, Some(pty))? {
                // Los tipos `record` que cruzan llamadas tienen el mismo layout en todo
                // el módulo (`osir_plan`, `unify_shared_layouts`).
                V::Slice(sv) => {
                    if matches!(sv.mem, Mem::Fe3 { .. }) {
                        return Err(self.err(format!(
                            "compressed slice `{}` cannot be passed to `{callee}`: a compressed slice is read in the function that receives it",
                            sv.name
                        )));
                    }
                    for p in sv.mem.ptrs() {
                        llvm_args.push(format!("ptr {p}"));
                    }
                    llvm_args.push(format!("i64 {}", sv.len));
                }
                V::S(r, t) => {
                    let lt = self.lty(&t)?;
                    llvm_args.push(format!("{} {r}", abi_param(lt, &t)));
                }
                record @ (V::Rec(..) | V::RecVal(..)) if let TypeExpr::Named(name) = pty => {
                    let leaves = record_leaves(self.module, name)
                        .ok_or_else(|| self.err(format!("invalid record argument `{pname}`")))?;
                    for leaf in leaves {
                        let mut value = record.clone();
                        for field in leaf.path {
                            value = self.field_of(b, value, &field)?;
                        }
                        let V::S(r, ty) = value else {
                            return Err(self.err(format!("missing scalar in record argument `{pname}`")));
                        };
                        llvm_args.push(format!("{} {r}", abi_param(self.lty(&ty)?, &ty)));
                    }
                }
                _ => return Err(self.err(format!("unsupported argument `{pname}` in call to `{callee}`"))),
            }
        }
        Ok(llvm_args)
    }

    // -----------------------------------------------------------------------
    // Control
    // -----------------------------------------------------------------------

    /// `base + gamma(..., extra, 0)` después de un bucle opcional. Con la
    /// suma dentro de las ramas, el camino corto devuelve directamente la base
    /// y la siguiente dirección no depende de sumar cero (LZ4, docs/07 §5.46).
    /// Conservamos también el resultado original de gamma por si tiene otros usos.
    fn gamma_add(&self, b: &Body, names: &[String], ra: RegionId, rb: RegionId, next: NodeId) -> Option<(usize, String)> {
        let NodeKind::PrimOp { name, sem: Some(OpSem::Int(IntSem::Wrap)), args } = &self.module.node(next).kind else {
            return None;
        };
        let [Expr::Var(x), Expr::Var(y)] = args.as_slice() else { return None };
        if name != "u64.add" || self.module.node(next).bindings.len() != 1 {
            return None;
        }
        let pos = names.iter().position(|v| v == x || v == y)?;
        let base = if names[pos] == *x { y } else { x };
        if names.contains(base) {
            return None;
        }
        let V::S(reg, ty) = b.vals.get(base)? else { return None };
        if *ty != TypeExpr::u64_wrap() {
            return None;
        }
        for (short, long) in [(ra, rb), (rb, ra)] {
            let arm = self.module.region(short);
            if arm.nodes.is_empty()
                && let Terminator::Yield(items) = &arm.term
                && matches!(items.get(pos), Some((_, Expr::Lit(Literal::UInt(0), _))))
                && self.module.region(long).nodes.iter().any(|&id| matches!(self.module.node(id).kind, NodeKind::ThetaWhile { .. }))
            {
                return Some((pos, reg.clone()));
            }
        }
        None
    }

    fn gen_branches(
        &mut self,
        b: &mut Body,
        cond: &str,
        ra: RegionId,
        rb: RegionId,
        prefix: &str,
        add: Option<(usize, String)>,
    ) -> LResult<Vec<V>> {
        let k = self.id();
        let (la, lb, lm) = (
            format!("{prefix}_a{k}"),
            format!("{prefix}_b{k}"),
            format!("{prefix}_m{k}"),
        );
        let arm = |em: &mut Self, b: &mut Body, rid| -> LResult<Vec<V>> {
            let vals = em.gen_region(b, rid)?;
            let mut vals = em.materialize(b, vals)?;
            if let Some((pos, base)) = &add {
                let V::S(extra, _) = &vals[*pos] else { return Err(em.err("expected a scalar gamma result")) };
                let sum = if extra == "0" {
                    base.clone()
                } else {
                    let sum = em.tmp("bradd");
                    emit(b, format!("{sum} = add i64 {base}, {extra}"));
                    sum
                };
                vals.push(V::S(sum, TypeExpr::u64_wrap()));
            }
            Ok(vals)
        };
        // Si la condición prueba `i < usub.sat(len, c)`, registrarlo dentro de la rama
        // correspondiente para omitir la guarda redundante en `four_bytes`.
        let (then_tail, else_tail) = match b.idx_defs.get(cond) {
            Some(IdxDef::Ult(i, lim)) => {
                let t = match b.idx_defs.get(lim) {
                    Some(IdxDef::SatSub(len, c)) => Some((len.clone(), i.clone(), *c)),
                    _ => None,
                };
                (t, None)
            }
            Some(IdxDef::Uge(i, lim)) => {
                let e = match b.idx_defs.get(lim) {
                    Some(IdxDef::SatSub(len, c)) => Some((len.clone(), i.clone(), *c)),
                    _ => None,
                };
                (None, e)
            }
            Some(IdxDef::Ueq(a, bb)) => {
                let pair = if b.bounded_iv.get(a) == Some(bb) {
                    Some((a, bb))
                } else if b.bounded_iv.get(bb) == Some(a) {
                    Some((bb, a))
                } else {
                    None
                };
                let e = pair.and_then(|(i, lim)| match b.idx_defs.get(lim) {
                    Some(IdxDef::SatSub(len, c)) => Some((len.clone(), i.clone(), *c)),
                    _ => None,
                });
                (None, e)
            }
            _ => (None, None),
        };
        emit(b, format!("br i1 {cond}, label %{la}, label %{lb}"));
        block(b, &la);
        let saved_pt = b.proven_tail.clone();
        if let Some((len, i, c)) = then_tail {
            b.proven_tail.entry((len, i)).and_modify(|v| *v = (*v).max(c)).or_insert(c);
        }
        let av = arm(self, b, ra)?;
        b.proven_tail = saved_pt.clone();
        let a_end = b.cur.clone();
        emit(b, format!("br label %{lm}"));
        block(b, &lb);
        if let Some((len, i, c)) = else_tail {
            b.proven_tail.entry((len, i)).and_modify(|v| *v = (*v).max(c)).or_insert(c);
        }
        let bv = arm(self, b, rb)?;
        b.proven_tail = saved_pt;
        let b_end = b.cur.clone();
        emit(b, format!("br label %{lm}"));
        block(b, &lm);
        self.merge(b, av, &a_end, bv, &b_end)
    }

    /// Un `gamma` con ramas pequeñas y puras (`const`, operaciones sin división
    /// entera ni efectos, `cast` y lecturas `s[k]` de slices de escalares) se puede
    /// calcular entero sin saltos ([`Em::gen_gamma_select`]).
    fn gamma_speculable(&self, b: &Body, ra: RegionId, rb: RegionId) -> bool {
        let (a, r) = (self.module.region(ra), self.module.region(rb));
        if a.nodes.len() + r.nodes.len() > SPEC_MAX_NODES {
            return false;
        }
        fn reads_ok(e: &Expr, b: &Body) -> bool {
            match e {
                Expr::Index(s, i) => {
                    matches!(&**s, Expr::Var(v) if matches!(b.vals.get(v), Some(V::Slice(sv))
                        if sv.atomic.is_none() && !matches!(sv.elem, TypeExpr::Named(_))
                            && !matches!(sv.mem, Mem::Fe3 { .. })))
                        && reads_ok(i, b)
                }
                Expr::Field(..) => false,
                _ => true,
            }
        }
        [a, r].into_iter().all(|reg| {
            let defined: HashSet<&String> =
                reg.nodes.iter().flat_map(|&n| &self.module.node(n).bindings).collect();
            let nodes_ok = reg.nodes.iter().all(|&nid| {
                let k = &self.module.node(nid).kind;
                let pure = match k {
                    NodeKind::Const { .. } | NodeKind::Cast { .. } => true,
                    NodeKind::PrimOp { name, .. } => {
                        !(name.ends_with(".div") || name.ends_with(".rem")) || name.starts_with('f')
                    }
                    _ => false,
                };
                let mut ok = pure;
                for_each_expr_in_kind(k, &mut |e| ok &= reads_ok(e, b));
                ok
            });
            let Terminator::Yield(items) = &reg.term else {
                return false;
            };
            nodes_ok
                && items.iter().all(|(_, e)| {
                    reads_ok(e, b)
                        && match e {
                            Expr::Var(v) => defined.contains(v) || matches!(b.vals.get(v), Some(V::S(..))),
                            Expr::Lit(..) | Expr::Index(..) => true,
                            _ => false,
                        }
                })
        })
    }

    /// `gamma` sin saltos: se calculan las dos ramas y se elige con `select`. Las
    /// comprobaciones de cada rama se acumulan (las lecturas que fallan leen una celda
    /// de relleno) y solo se atrapa si falló alguna de la rama elegida: el resultado es
    /// el mismo que con saltos, sin un salto difícil de predecir.
    fn gen_gamma_select(&mut self, b: &mut Body, c: &str, ra: RegionId, rb: RegionId) -> LResult<Vec<V>> {
        let outer = b.spec.replace("false".to_string());
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        let av = self.gen_region(b, ra);
        let fa = b.spec.replace("false".to_string()).unwrap_or_default();
        let bv = self.gen_region(b, rb);
        let fb = std::mem::replace(&mut b.spec, outer).unwrap_or_default();
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        let (av, bv) = (av?, bv?);
        if (fa.as_str(), fb.as_str()) != ("false", "false") {
            let (fail, ok) = (self.tmp("sfail"), self.tmp("sok"));
            emit(b, format!("{fail} = select i1 {c}, i1 {fa}, i1 {fb}"));
            emit(b, format!("{ok} = xor i1 {fail}, true"));
            self.trap_unless(b, &ok);
        }
        let mut out = Vec::new();
        for (x, y) in av.into_iter().zip(bv) {
            out.push(match (x, y) {
                (V::S(xr, xt), V::S(yr, _)) => {
                    let lt = self.lty(&xt)?;
                    let r = self.tmp("gsel");
                    self.emit_select(b, &r, c, lt, &xr, &yr);
                    V::S(r, xt)
                }
                (V::Tok, V::Tok) => V::Tok,
                _ => return Err(self.err("speculated `gamma` branches must yield scalars")),
            });
        }
        Ok(out)
    }

    /// Celda de relleno (16 bytes) para las lecturas especuladas. Se le esconde a LLVM con
    /// un `asm` vacío para que no vuelva a poner el salto.
    fn spec_dummy(&mut self, b: &mut Body) -> String {
        if let Some(d) = &b.spec_dummy {
            return d.clone();
        }
        let d = self.tmp("sdummy");
        let _ = writeln!(b.entry_allocas, "  {d} = alloca [16 x i8], align 16");
        let _ = writeln!(b.entry_allocas, "  call void asm sideeffect \"\", \"r\"(ptr {d})");
        b.spec_dummy = Some(d.clone());
        d
    }

    fn merge(&mut self, b: &mut Body, av: Vec<V>, a_end: &str, bv: Vec<V>, b_end: &str) -> LResult<Vec<V>> {
        self.merge_n(b, vec![(av, a_end.to_string()), (bv, b_end.to_string())])
    }

    /// Une los valores de varias ramas que saltan al bloque actual: una `phi` por
    /// escalar con una entrada por rama (`(valores, bloque final de la rama)`).
    fn merge_n(&mut self, b: &mut Body, arms: Vec<(Vec<V>, String)>) -> LResult<Vec<V>> {
        let n = arms[0].0.len();
        if arms.iter().any(|(v, _)| v.len() != n) {
            return Err(self.err("branches yield a different number of values"));
        }
        let mut out = Vec::new();
        for j in 0..n {
            let col: Vec<(&V, &str)> = arms.iter().map(|(v, l)| (&v[j], l.as_str())).collect();
            match col[0].0 {
                V::Tok if col.iter().all(|(v, _)| matches!(v, V::Tok)) => out.push(V::Tok),
                V::S(_, xt) => {
                    let lt = self.lty(xt)?;
                    let mut incoming = Vec::new();
                    for (v, l) in &col {
                        let V::S(r, t) = v else {
                            return Err(self.err("branches may only merge scalars, records and tokens"));
                        };
                        if self.lty(t)? != lt {
                            return Err(self.err("branches yield values of different types"));
                        }
                        incoming.push(format!("[ {r}, %{l} ]"));
                    }
                    let p = self.tmp("phi");
                    emit(b, format!("{p} = phi {lt} {}", incoming.join(", ")));
                    out.push(V::S(p, xt.clone()));
                }
                // Registros: una `phi` por hoja (todas las ramas dan el mismo tipo).
                V::RecVal(xs) => {
                    let mut leaves = Vec::new();
                    for (k, (xp, _)) in xs.iter().enumerate() {
                        let mut sub = Vec::new();
                        for (v, l) in &col {
                            let V::RecVal(ys) = v else {
                                return Err(self.err("branches may only merge scalars, records and tokens"));
                            };
                            match ys.get(k) {
                                Some((yp, yv)) if yp == xp && ys.len() == xs.len() => {
                                    sub.push((vec![yv.clone()], l.to_string()));
                                }
                                _ => return Err(self.err("branches yield records of different types")),
                            }
                        }
                        let merged = self.merge_n(b, sub)?;
                        leaves.push((xp.clone(), merged.into_iter().next().expect("one value")));
                    }
                    out.push(V::RecVal(Rc::new(leaves)));
                }
                _ => return Err(self.err("branches may only merge scalars, records and tokens")),
            }
        }
        Ok(out)
    }

    /// `alt` con regla `select`: evalúa las condiciones (puras y sin trampas: solo
    /// comparan enteros), elige el índice de la primera que se cumple y salta con un
    /// `switch` a la rama. Cada rama se genera una vez aunque la regla la nombre varias.
    fn gen_alt_select(&mut self, b: &mut Body, branches: &[RegionId], sel: &AltSelect) -> LResult<Vec<V>> {
        let mut used: Vec<usize> = sel.arms.iter().map(|(_, i)| *i).chain([sel.default]).collect();
        used.sort_unstable();
        used.dedup();
        if used.iter().any(|&i| i >= branches.len()) {
            return Err(self.err("`select` of `alt` picks a branch that does not exist"));
        }
        if let [only] = used[..] {
            return self.gen_region(b, branches[only]);
        }
        let mut idx = sel.default.to_string();
        for (c, i) in sel.arms.iter().rev() {
            let cv = self.gen_bool(b, c, true)?;
            let t = self.tmp("altsel");
            emit(b, format!("{t} = select i1 {cv}, i32 {i}, i32 {idx}"));
            idx = t;
        }
        let k = self.id();
        let label = |i: usize| format!("alt_r{i}_{k}");
        let cases: Vec<String> = used[1..].iter().map(|&i| format!("i32 {i}, label %{}", label(i))).collect();
        emit(b, format!("switch i32 {idx}, label %{} [ {} ]", label(used[0]), cases.join(" ")));
        let mut arms = Vec::new();
        for &i in &used {
            block(b, &label(i));
            let v = self.gen_region(b, branches[i])?;
            let v = self.materialize(b, v)?;
            arms.push((v, b.cur.clone()));
            emit(b, format!("br label %alt_m{k}"));
        }
        block(b, &format!("alt_m{k}"));
        self.merge_n(b, arms)
    }

    /// `variant` (hoja de ruta, punto 12). Con `--variant=f:k` solo se genera la rama
    /// `k`. Si no, cada sitio tiene dos variables globales: la rama forzada desde la ABI
    /// (`-1`: ninguna) y la elegida (`-1`: aún ninguna; con `once`, la que se reutiliza).
    /// Forzar escribe las dos. Se leen y escriben con operaciones atómicas sin orden.
    /// Con `once` el camino rápido es leer la elegida; con `per_call`, la forzada. Si no
    /// vale, las condiciones se evalúan en orden hasta la primera que se cumple y un
    /// `switch` lleva a la rama.
    fn gen_variant(
        &mut self,
        b: &mut Body,
        arms: &[(BoolExpr, RegionId)],
        otherwise: RegionId,
        once: bool,
    ) -> LResult<Vec<V>> {
        let n = arms.len();
        let regions: Vec<RegionId> = arms.iter().map(|(_, r)| *r).chain([otherwise]).collect();
        if let Some(k) = self.plan.variant_force {
            let r = *regions
                .get(k)
                .ok_or_else(|| self.err(format!("--variant picks branch {k}, but `variant` has {} (the last one is `else`)", n + 1)))?;
            return self.gen_region(b, r);
        }
        let nid = self.cur_node.ok_or_else(|| self.err("`variant` outside a region"))?;
        let site = osir_core::variant_sites(self.module, self.func)
            .iter()
            .position(|&x| x == nid)
            .ok_or_else(|| self.err("`variant` without a site"))?;
        let gch = format!("@osir_var.{}.{site}.elegida", self.fname);
        let gfz = format!("@osir_var.{}.{site}.forzada", self.fname);
        let _ = writeln!(self.extra, "{gch} = internal global i32 -1, align 4\n{gfz} = internal global i32 -1, align 4");
        self.variant_sites.push(VariantSite { function: self.fname.clone(), site, branches: n + 1, chosen: gch.clone(), forced: gfz.clone() });
        let k = self.id();
        let (le, lp, ls) = (format!("var_e{k}"), format!("var_p{k}"), format!("var_s{k}"));
        // Camino rápido: con `once`, la rama ya elegida; con `per_call`, la forzada (forzar
        // escribe las dos, así que con `once` basta mirar la elegida).
        let fast = self.tmp("vfast");
        let ok = self.tmp("vok");
        let head = b.cur.clone();
        emit(b, format!("{fast} = load atomic i32, ptr {} monotonic, align 4", if once { &gch } else { &gfz }));
        if once {
            // Solo la primera visita resuelve. Saltar al selector desde el
            // switch crearía un ciclo e impediría reservar la pila allí.
            emit(b, format!("{ok} = icmp ne i32 {fast}, -1"));
            emit(b, format!(r#"br i1 {ok}, label %{ls}, label %{le}, !prof !{{!"branch_weights", i32 4095, i32 1}}"#));
        } else {
            emit(b, format!("{ok} = icmp ult i32 {fast}, {}", n + 1));
            emit(b, format!("br i1 {ok}, label %{ls}, label %{le}"));
        }
        // Las condiciones en orden: la primera que se cumple decide y las demás no se
        // evalúan (cada consulta `env.*` es una llamada al runtime).
        block(b, &le);
        let mut incoming = Vec::new();
        for (i, (c, _)) in arms.iter().enumerate() {
            let cv = self.gen_bool(b, c, false)?;
            let next = format!("var_n{i}_{k}");
            incoming.push(format!("[ {i}, %{} ]", b.cur));
            emit(b, format!("br i1 {cv}, label %{lp}, label %{next}"));
            block(b, &next);
        }
        incoming.push(format!("[ {n}, %{} ]", b.cur));
        emit(b, format!("br label %{lp}"));
        block(b, &lp);
        let idx = self.tmp("vsel");
        emit(b, format!("{idx} = phi i32 {}", incoming.join(", ")));
        let chosen = if once {
            // Solo la primera elección se guarda; si otro hilo eligió o se forzó antes, manda
            // lo que ya está.
            let (pair, old, won, r) =
                (self.tmp("vcas"), self.tmp("vold"), self.tmp("vwon"), self.tmp("vfin"));
            emit(b, format!("{pair} = cmpxchg ptr {gch}, i32 -1, i32 {idx} monotonic monotonic, align 4"));
            emit(b, format!("{old} = extractvalue {{ i32, i1 }} {pair}, 0"));
            emit(b, format!("{won} = extractvalue {{ i32, i1 }} {pair}, 1"));
            emit(b, format!("{r} = select i1 {won}, i32 {idx}, i32 {old}"));
            r
        } else {
            // Con `per_call` la elegida solo se escribe si cambia: llamadas desde varios
            // hilos no se pelean por la línea de caché.
            let prev = self.tmp("vprev");
            let same = self.tmp("vsame");
            let lw = format!("var_w{k}");
            let lj = format!("var_j{k}");
            emit(b, format!("{prev} = load atomic i32, ptr {gch} monotonic, align 4"));
            emit(b, format!("{same} = icmp eq i32 {idx}, {prev}"));
            emit(b, format!("br i1 {same}, label %{lj}, label %{lw}"));
            block(b, &lw);
            emit(b, format!("store atomic i32 {idx}, ptr {gch} monotonic, align 4"));
            emit(b, format!("br label %{lj}"));
            block(b, &lj);
            idx.clone()
        };
        let slow_end = b.cur.clone();
        emit(b, format!("br label %{ls}"));
        block(b, &ls);
        let sel = self.tmp("vidx");
        emit(b, format!("{sel} = phi i32 [ {fast}, %{head} ], [ {chosen}, %{slow_end} ]"));
        let label = |i: usize| format!("var_r{i}_{k}");
        let cases: Vec<String> = (0..n).map(|i| format!("i32 {i}, label %{}", label(i))).collect();
        emit(b, format!("switch i32 {sel}, label %{} [ {} ]", label(n), cases.join(" ")));
        let mut outs = Vec::new();
        for (i, r) in regions.iter().enumerate() {
            block(b, &label(i));
            let v = self.gen_region(b, *r)?;
            let v = self.materialize(b, v)?;
            outs.push((v, b.cur.clone()));
            emit(b, format!("br label %var_m{k}"));
        }
        block(b, &format!("var_m{k}"));
        self.merge_n(b, outs)
    }

    /// Carga ya, en el bloque actual, los registros perezosos (`V::Rec`) de `vals`: una
    /// rama debe leerlos antes de saltar al bloque donde se unen.
    fn materialize(&mut self, b: &mut Body, vals: Vec<V>) -> LResult<Vec<V>> {
        vals.into_iter()
            .map(|v| match v {
                V::Rec(sv, idx, path) => {
                    let mut leaves = Vec::new();
                    for leaf in self.slice_leaves(&sv)? {
                        if leaf.path.starts_with(&path) {
                            let lv = self.load_at(b, &sv, Some(&leaf.path), &idx)?;
                            leaves.push((leaf.path[path.len()..].to_vec(), lv));
                        }
                    }
                    Ok(V::RecVal(Rc::new(leaves)))
                }
                v => Ok(v),
            })
            .collect()
    }

    fn gen_contract(
        &mut self,
        b: &mut Body,
        tag: EpistemicTag,
        pred: &PredExpr,
        fast: RegionId,
        fallback: RegionId,
    ) -> LResult<Vec<V>> {
        if tag == EpistemicTag::Proven {
            return self.gen_region(b, fast);
        }
        match self.plan.guard_strategy {
            // Ablación `OSIR-base`: siempre la ruta segura (semánticamente válida).
            GuardStrategy::ForceFallbackOnly => self.gen_region(b, fallback),
            GuardStrategy::ChunkedL1 { chunk_size } => {
                if let Some(cp) = self.chunk_plan(b, pred, fast, fallback) {
                    return self.gen_chunked(b, &cp, chunk_size.max(1));
                }
                let c = self.gen_pred(b, pred)?;
                self.gen_branches(b, &c, fast, fallback, "guard", None)
            }
            _ => {
                let c = self.gen_pred(b, pred)?;
                self.gen_branches(b, &c, fast, fallback, "guard", None)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Bucles
    // -----------------------------------------------------------------------

    /// Abre un bucle contado `iv in [lo, hi)`: comprobación de vacío, preheader con
    /// las comprobaciones de límites izadas y cabecera con `phi`.
    #[allow(clippy::too_many_arguments)]
    fn loop_begin(
        &mut self,
        b: &mut Body,
        lo: &str,
        hi: &str,
        ity: &'static str,
        signed: bool,
        inits: &[(String, &'static str)],
        hoists: &[(Rc<SliceV>, Hoist)],
        body: RegionId,
    ) -> Frame {
        let k = self.id();
        let (l_ph, l_loop, l_latch, l_done) = (
            format!("ph{k}"),
            format!("loop{k}"),
            format!("latch{k}"),
            format!("done{k}"),
        );
        let iv = format!("%iv{k}");
        let iv_next = format!("%ivn{k}");
        let empty = self.tmp("empty");
        let cmp = if signed { "sge" } else { "uge" };
        emit(b, format!("{empty} = icmp {cmp} {ity} {lo}, {hi}"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_ph}"));
        block(b, &l_ph);
        for name in self.hoist_checks(b, lo, hi, hoists, body) {
            b.proven.insert((name, iv.clone()));
        }
        let prefetch_mark = b.prefetched.len();
        // La prueba de límites de base + iv domina este bloque. Para tramos
        // contiguos cortos basta una petición al inicio en vez de una por carga.
        if lo == "0" && b.spec.is_none() && let Ok(count) = hi.parse::<u64>() {
            for (sv, h) in hoists {
                if let Hoist::Off { base, var, .. } = h
                    && let Some(distance) = self.prefetch_distance(b, sv)
                    && let Some(bytes) = mem_ty(&sv.elem).map(mem_bytes)
                    && bytes > 0 && (2..=64 / bytes).contains(&count)
                {
                    self.prefetch(b, sv, base, distance);
                    b.prefetched.push((sv.name.clone(), var.clone()));
                }
            }
        }
        let ph_end = b.cur.clone();
        if let Some(stream_blocks::Part::Columns { at, .. }) = &mut self.stream_part {
            *at = b.out.len();
        }
        emit(b, format!("br label %{l_loop}"));
        block(b, &l_loop);
        emit(b, format!("{iv} = phi {ity} [ {lo}, %{ph_end} ], [ {iv_next}, %{l_latch} ]"));
        let mut accs = Vec::new();
        for (init, lt) in inits {
            let phi = self.tmp("acc");
            let next = format!("{phi}.n");
            emit(b, format!("{phi} = phi {lt} [ {init}, %{ph_end} ], [ {next}, %{l_latch} ]"));
            accs.push((phi, next, init.clone(), *lt));
        }
        Frame {
            prefetch_mark,
            vector_width: 0,
            interleave: 0,
            l_loop,
            l_latch,
            l_done,
            pre,
            ph_end,
            iv,
            iv_next,
            ity,
            signed,
            hi: hi.to_string(),
            accs,
            vector_first: false,
            rolled: false,
            unrolled: false,
        }
    }

    /// Las sumas y restas de `u64` con las que `body` calcula `var` desde el índice, si todas son
    /// `trap`; si no, ninguna.
    fn trap_steps(&self, body: RegionId, var: &str) -> Vec<String> {
        let nodes = &self.module.region(body).nodes;
        let (mut steps, mut at) = (vec![], Some(var));
        while let Some(x) = at {
            let Some(n) = nodes.iter().map(|&id| self.module.node(id)).find(|n| n.bindings.first().is_some_and(|y| y == x)) else { break };
            let NodeKind::PrimOp { name, sem: Some(OpSem::Int(IntSem::Trap)), args } = &n.kind else { return vec![] };
            if !matches!(name.as_str(), "u64.add" | "u64.sub") {
                return vec![];
            }
            steps.push(x.to_string());
            // Solo `(base - i) - k` tiene dos pasos, con el primero a la izquierda.
            at = match args.as_slice() {
                [Expr::Var(y), Expr::Lit(..)] => Some(y),
                _ => None,
            };
        }
        steps
    }

    /// Si `iv * stride + adds` cae dentro de `len` para todo `iv` de `[lo, hi)`, con `lo < hi`.
    fn stride_fits(&mut self, b: &mut Body, (lo, hi): (&str, &str), len: &str, stride: &str, adds: &[Addend], modular: bool) -> String {
        let last = self.known_op(b, "sub", hi, "1", None);
        let mut over = Vec::new();
        let adds: Vec<String> = adds
            .iter()
            .map(|Addend(x, times)| match times {
                Some((y, trap)) => self.known_op(b, "mul", x, y, trap.then_some(&mut over)),
                None => x.clone(),
            })
            .collect();
        let mut checks = Vec::new();
        if modular {
            // Posiciones de `stride` en `stride` módulo 2^64 desde la primera; desde 2^63, hacia
            // atrás. `len` no pasa de 2^63, así que ningún paso salta lo que hay entre `len` y
            // 2^64, y basta con lo que avanzan en total.
            let turns = self.known_op(b, "sub", &last, lo, None);
            let (back, step) = match stride.parse::<u64>() {
                Ok(k) => ((k >> 63 != 0).to_string(), k.min(k.wrapping_neg()).to_string()),
                Err(_) => {
                    self.decl("declare i64 @llvm.abs.i64(i64, i1 immarg)".into());
                    let [back, step] = ["sb", "sa"].map(|n| self.tmp(n));
                    emit(b, format!("{back} = icmp slt i64 {stride}, 0"));
                    emit(b, format!("{step} = call i64 @llvm.abs.i64(i64 {stride}, i1 false)"));
                    (back, step)
                }
            };
            let span = self.known_op(b, "mul", &turns, &step, Some(&mut over));
            let mut at = self.known_op(b, "mul", lo, stride, None);
            for x in &adds {
                at = self.known_op(b, "add", &at, x, None);
            }
            let [end, mut room, c1, c2] = ["he", "room", "hb", "hb"].map(|n| self.tmp(n));
            emit(b, format!("{c1} = icmp ult i64 {at}, {len}"));
            emit(b, format!("{end} = sub i64 {len}, 1"));
            emit(b, format!("{room} = sub i64 {end}, {at}"));
            if back != "false" {
                let up = std::mem::replace(&mut room, self.tmp("room"));
                emit(b, format!("{room} = select i1 {back}, i64 {at}, i64 {up}"));
            }
            emit(b, format!("{c2} = icmp ule i64 {span}, {room}"));
            checks.extend([c1, c2]);
        } else {
            // Las posiciones solo crecen: la última vuelta es la peor.
            let mut at = self.known_op(b, "mul", &last, stride, Some(&mut over));
            for x in &adds {
                at = self.known_op(b, "add", &at, x, Some(&mut over));
            }
            let c = self.tmp("hb");
            emit(b, format!("{c} = icmp ult i64 {at}, {len}"));
            checks.push(c);
        }
        for o in over {
            let c = self.tmp("hb");
            emit(b, format!("{c} = xor i1 {o}, true"));
            checks.push(c);
        }
        let all = checks.into_iter().reduce(|x, y| {
            let c = self.tmp("hb");
            emit(b, format!("{c} = and i1 {x}, {y}"));
            c
        });
        all.unwrap_or_else(|| "true".into())
    }

    /// `x op y` en `u64`, sin emitir nada si ya se sabe. Con `over`, apunta ahí si desborda.
    fn known_op(&mut self, b: &mut Body, op: &str, x: &str, y: &str, over: Option<&mut Vec<String>>) -> String {
        let (p, q) = (x.parse::<u64>().ok(), y.parse::<u64>().ok());
        match (op, p, q) {
            ("mul", Some(0), _) | ("mul", _, Some(0)) => return "0".into(),
            ("mul", Some(1), _) | ("add", Some(0), _) => return y.into(),
            ("mul", _, Some(1)) | ("add" | "sub", _, Some(0)) => return x.into(),
            _ => {}
        }
        let both = p.zip(q).and_then(|(p, q)| match op {
            "add" => p.checked_add(q),
            "sub" => p.checked_sub(q),
            _ => p.checked_mul(q),
        });
        if let Some(v) = both {
            return v.to_string();
        }
        let v = self.tmp("sv");
        let Some(over) = over else {
            emit(b, format!("{v} = {op} i64 {x}, {y}"));
            return v;
        };
        let f = format!("llvm.u{op}.with.overflow.i64");
        self.decl(format!("declare {{ i64, i1 }} @{f}(i64, i64)"));
        let [pair, o] = ["sp", "so"].map(|n| self.tmp(n));
        emit(b, format!("{pair} = call {{ i64, i1 }} @{f}(i64 {x}, i64 {y})"));
        emit(b, format!("{v} = extractvalue {{ i64, i1 }} {pair}, 0"));
        emit(b, format!("{o} = extractvalue {{ i64, i1 }} {pair}, 1"));
        over.push(o);
        v
    }

    /// Si una comprobación izada ya demuestra que la operación que se está generando no desborda.
    fn index_fits(&self, b: &Body) -> bool {
        self.cur_node.is_some_and(|n| {
            let name = self.module.node(n).bindings.first();
            b.pending.iter().any(|(s, v, r)| s == NO_OVERFLOW && Some(v) == name && self.module.region(*r).nodes.contains(&n))
        })
    }

    /// Comprobaciones izadas de un bucle `iv in [lo, hi)` con `lo < hi`: atrapan si algún
    /// acceso de `hoists` caería fuera, y dejan pendientes los `base + iv` (se dan por
    /// dentro cuando el cuerpo los liga). Devuelve los slices indexados por `iv`: el
    /// llamante los da por dentro con su índice.
    fn hoist_checks(&mut self, b: &mut Body, lo: &str, hi: &str, hoists: &[(Rc<SliceV>, Hoist)], body: RegionId) -> Vec<String> {
        b.near.retain(|(_, _, r, ..)| *r != body);
        let mut by_iv = Vec::new();
        for (sv, h) in hoists {
            match h {
                Hoist::Iv => {
                    if !b.rows_ok.contains(&(sv.name.clone(), format!("iv<{hi}"))) {
                        let c = self.tmp("hb");
                        emit(b, format!("{c} = icmp ule i64 {hi}, {}", sv.len));
                        self.trap_unless(b, &c);
                    }
                    by_iv.push(sv.name.clone());
                }
                Hoist::Off { var, base_var, .. }
                    if b.rows_ok.contains(&(sv.name.clone(), format!("off {base_var}<{hi}"))) =>
                {
                    b.pending.push((sv.name.clone(), var.clone(), body));
                    b.pending.push((NO_OVERFLOW.into(), var.clone(), body));
                }
                Hoist::Off { base, var, .. } if lo == "0" => {
                    let c1 = self.tmp("hb");
                    let room = self.tmp("room");
                    let c2 = self.tmp("hb");
                    let c = self.tmp("hb");
                    emit(b, format!("{c1} = icmp ule i64 {base}, {}", sv.len));
                    emit(b, format!("{room} = sub i64 {}, {base}", sv.len));
                    emit(b, format!("{c2} = icmp ule i64 {hi}, {room}"));
                    emit(b, format!("{c} = and i1 {c1}, {c2}"));
                    self.trap_unless(b, &c);
                    b.pending.push((sv.name.clone(), var.clone(), body));
                    b.pending.push((NO_OVERFLOW.into(), var.clone(), body));
                }
                Hoist::Off { base, var, .. } | Hoist::Rev { base, var, .. } => {
                    // Posiciones seguidas módulo 2^64 desde `first`: si dieran la vuelta
                    // pasarían por 2^64 - 1, que siempre queda fuera.
                    let [n, first, c1, room, c2, c] = ["hn", "hf", "hb", "room", "hb", "hb"].map(|x| self.tmp(x));
                    emit(b, format!("{n} = sub i64 {hi}, {lo}"));
                    if let Hoist::Rev { back, .. } = h {
                        let end = self.tmp("he");
                        emit(b, format!("{end} = add i64 {hi}, {}", *back as i64 - 1));
                        emit(b, format!("{first} = sub i64 {base}, {end}"));
                    } else {
                        emit(b, format!("{first} = add i64 {base}, {lo}"));
                    }
                    emit(b, format!("{c1} = icmp ult i64 {first}, {}", sv.len));
                    emit(b, format!("{room} = sub i64 {}, {first}", sv.len));
                    emit(b, format!("{c2} = icmp ule i64 {n}, {room}"));
                    emit(b, format!("{c} = and i1 {c1}, {c2}"));
                    self.trap_unless(b, &c);
                    b.pending.push((sv.name.clone(), var.clone(), body));
                    // Con `trap`, además, ninguna vuelta puede desbordar aunque caiga dentro. La peor
                    // es la primera en `base + iv` e `iv - k`, y la última en `base - iv - k`.
                    let steps = self.trap_steps(body, var);
                    if !steps.is_empty() {
                        let ok = self.tmp("hb");
                        if let Hoist::Rev { back, .. } = h {
                            let [last, c1, left, c2] = ["he", "hb", "room", "hb"].map(|x| self.tmp(x));
                            emit(b, format!("{last} = sub i64 {hi}, 1"));
                            emit(b, format!("{c1} = icmp ule i64 {last}, {base}"));
                            emit(b, format!("{left} = sub i64 {base}, {last}"));
                            emit(b, format!("{c2} = icmp uge i64 {left}, {back}"));
                            emit(b, format!("{ok} = and i1 {c1}, {c2}"));
                        } else if base.starts_with('-') {
                            // `iv - k`, con `k` literal.
                            emit(b, format!("{ok} = icmp ule i64 {first}, {lo}"));
                        } else {
                            emit(b, format!("{ok} = icmp uge i64 {first}, {base}"));
                        }
                        self.trap_unless(b, &ok);
                        b.pending.extend(steps.into_iter().map(|x| (NO_OVERFLOW.to_string(), x, body)));
                    }
                }
                Hoist::Stride { stride, adds, var, safe, modular } => {
                    let ok = self.stride_fits(b, (lo, hi), &sv.len, stride, adds, *modular);
                    self.trap_unless(b, &ok);
                    b.pending.push((sv.name.clone(), var.clone(), body));
                    b.pending.extend(safe.iter().map(|x| (NO_OVERFLOW.to_string(), x.clone(), body)));
                }
                Hoist::Step { base, count, var, window } => {
                    let [c1, room, c2, c] = ["hb", "room", "hb", "hb"].map(|x| self.tmp(x));
                    emit(b, format!("{c1} = icmp ule i64 {base}, {}", sv.len));
                    emit(b, format!("{room} = sub i64 {}, {base}", sv.len));
                    emit(b, format!("{c2} = icmp ule i64 {count}, {room}"));
                    emit(b, format!("{c} = and i1 {c1}, {c2}"));
                    self.trap_unless(b, &c);
                    if let Some(m) = window {
                        b.rows_ok.insert((sv.name.clone(), format!("off {var}<{m}")));
                    } else {
                        b.pending.push((sv.name.clone(), var.clone(), body));
                    }
                }
                Hoist::Affine { base, stride, var, .. } => {
                    let c = match base {
                        Some(base) => {
                            let c1 = self.tmp("hb");
                            let room = self.tmp("room");
                            let cap = self.tmp("cap");
                            let c2 = self.tmp("hb");
                            let c = self.tmp("hb");
                            emit(b, format!("{c1} = icmp ule i64 {base}, {}", sv.len));
                            emit(b, format!("{room} = sub i64 {}, {base}", sv.len));
                            emit(b, format!("{cap} = udiv i64 {room}, {stride}"));
                            emit(b, format!("{c2} = icmp ule i64 {hi}, {cap}"));
                            emit(b, format!("{c} = and i1 {c1}, {c2}"));
                            c
                        }
                        None => {
                            let cap = self.tmp("cap");
                            let c = self.tmp("hb");
                            emit(b, format!("{cap} = udiv i64 {}, {stride}", sv.len));
                            emit(b, format!("{c} = icmp ule i64 {hi}, {cap}"));
                            c
                        }
                    };
                    self.trap_unless(b, &c);
                    b.pending.push((sv.name.clone(), var.clone(), body));
                }
            }
        }
        self.neighbours(b, hoists, body);
        by_iv
    }

    /// `s[iv]`, `s[iv + 1]`, `s[iv + 2]`…: un puntero por desplazamiento, calculado aquí. Si no,
    /// LLVM guarda la lectura de una vuelta para la siguiente y, al vectorizar, la recompone con
    /// permutas, que en x86-64 cuestan más que volver a leer.
    fn neighbours(&mut self, b: &mut Body, hoists: &[(Rc<SliceV>, Hoist)], body: RegionId) {
        let step = |h: &Hoist| match h {
            Hoist::Iv => Some(0),
            Hoist::Off { base, .. } => base.parse::<i64>().ok(),
            _ => None,
        };
        for (sv, h) in hoists {
            let (Hoist::Off { var, .. }, Some(k), Mem::Scalar(p), Some(mt)) = (h, step(h), &sv.mem, mem_ty(&sv.elem)) else { continue };
            let other = hoists.iter().any(|(t, g)| t.name == sv.name && step(g).is_some_and(|g| g != k));
            if k == 0 || !other || sv.atomic.is_some() || sv.elem == TypeExpr::Bool || b.slice_base_sub.contains_key(&sv.name) || self.prefetch_distance(b, sv).is_some() {
                continue;
            }
            let at = self.tmp("nr");
            emit(b, format!("{at} = getelementptr {mt}, ptr {p}, i64 {k}"));
            b.near.push((sv.name.clone(), var.clone(), body, at, k));
        }
    }

    fn loop_end(&mut self, b: &mut Body, mut f: Frame, nexts: &[String]) -> Vec<String> {
        b.prefetched.truncate(f.prefetch_mark);
        // El `phi` de cabecera nombró su valor de la iteración siguiente con un hueco
        // (`%accN.n`); se rellena aquí con el valor real (sin copias que alteren NaN).
        for ((_, slot, _, _), n) in f.accs.iter().zip(nexts) {
            b.out = b.out.replace(&format!("{slot},"), &format!("{n},"));
        }
        if f.interleave == 0
            && let Some(stream_blocks::Part::Wide { ways }) = self.stream_part
        {
            f.interleave = ways;
        }
        let half_width = if f.vector_width == 0 && f.interleave == 0 { self.half_width(b, &f) } else { 0 };
        let vectorize = self.vectorize(b, &f);
        emit(b, format!("br label %{}", f.l_latch));
        block(b, &f.l_latch);
        let wrap = if f.signed { "nsw" } else { "nuw" };
        emit(b, format!("{} = add {wrap} {} {}, 1", f.iv_next, f.ity, f.iv));
        let done = self.tmp("fin");
        emit(b, format!("{done} = icmp eq {} {}, {}", f.ity, f.iv_next, f.hi));
        // Acumuladores en rotación (`next_a_i = a_(i+1)`, como los estados intercalados de
        // rANS): el bucle se desenrolla tantas veces como acumuladores giran, y cada copia
        // usa su estado sin moverlo. Sin desenrollar, LLVM mete la rotación en registros
        // NEON (`ext` e `ins`) y alarga la cadena de cada estado: `float_ans` con 8
        // estados iba 3× más lento que con 4 (docs/07 §5.40).
        let mut run = 0usize;
        let mut rot = 0usize;
        for (i, n) in nexts.iter().enumerate().take(f.accs.len().saturating_sub(1)) {
            run = if *n == f.accs[i + 1].0 { run + 1 } else { 0 };
            rot = rot.max(run);
        }
        // Con la posición y el elemento en una misma celda, LLVM puede
        // adelantar el cálculo de las claves sin reordenar las escrituras.
        let unroll = if b.position_cache.is_some() && b.depth == 1 {
            4
        } else if rot >= 1 {
            (rot + 1).min(16)
        } else {
            0
        };
        let hint = match (f.vector_width.max(half_width), unroll) {
            // Un bloque de vueltas fijas: primero se vectoriza y luego se desenrolla entero.
            (width, _) if let Some(stream_blocks::Part::Block { count, .. } | stream_blocks::Part::Columns { count, .. }) = self.stream_part => {
                let columns = matches!(self.stream_part, Some(stream_blocks::Part::Columns { .. }));
                let width = if columns && width == 0 { count } else { width.min(count) };
                let id = 900 + width;
                let simd = match width {
                    0 => String::new(),
                    w => format!(r#", !{{!"llvm.loop.vectorize.enable", i1 {}}}, !{{!"llvm.loop.vectorize.width", i32 {w}}}"#, w > 1),
                };
                self.decl(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.unroll.disable"}}{simd}, !{{!"llvm.loop.vectorize.followup_vectorized", !{{!"llvm.loop.isvectorized", i32 1}}}}}}"#));
                format!(", !llvm.loop !{id}")
            }
            _ if matches!(self.stream_part, Some(stream_blocks::Part::Loose)) => {
                self.decl(r#"!899 = distinct !{!899, !{!"llvm.loop.vectorize.enable", i1 false}, !{!"llvm.loop.unroll.disable"}}"#.into());
                ", !llvm.loop !899".into()
            }
            (width, _) if f.interleave != 0 => {
                let k = f.interleave;
                let id = 300 + 32 * k + width;
                let simd = if width == 0 { String::new() } else {
                    let enabled = width > 1;
                    format!(r#", !{{!"llvm.loop.vectorize.enable", i1 {enabled}}}, !{{!"llvm.loop.vectorize.width", i32 {width}}}"#)
                };
                let align = loop_align();
                self.decl(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.interleave.count", i32 {k}}}{simd}{align}}}"#));
                format!(", !llvm.loop !{id}")
            }
            (width @ (1 | 4 | 8 | 16), _) => {
                // Aparte los que elige [`Em::half_width`]: `tails.rs` puede partirlos.
                let id = if half_width == 0 { 100 } else { 150 } + width;
                let enabled = width > 1;
                let align = loop_align();
                self.decl(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.vectorize.enable", i1 {enabled}}}, !{{!"llvm.loop.vectorize.width", i32 {width}}}{align}}}"#));
                format!(", !llvm.loop !{id}")
            }
            (_, k @ 2..) => {
                let id = 200 + k;
                let align = loop_align();
                self.decl(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.unroll.count", i32 {k}}}{align}}}"#));
                format!(", !llvm.loop !{id}")
            }
            _ if f.unrolled => {
                self.decl(r#"!897 = distinct !{!897, !{!"llvm.loop.unroll.full"}}"#.into());
                ", !llvm.loop !897".into()
            }
            _ if f.rolled => {
                let align = loop_align();
                self.decl(format!(r#"!898 = distinct !{{!898, !{{!"llvm.loop.unroll.disable"}}{align}}}"#));
                ", !llvm.loop !898".into()
            }
            // LLVM desenrolla los bucles de pocas vueltas antes de vectorizar, y luego no
            // reconoce la reducción. Con esto primero vectoriza, y después puede desenrollar.
            _ if f.vector_first => {
                let align = loop_align();
                self.decl(format!(r#"!199 = distinct !{{!199, !{{!"llvm.loop.unroll.disable"}}, !{{!"llvm.loop.vectorize.followup_vectorized", !{{!"llvm.loop.isvectorized", i32 1}}{align}}}}}"#));
                ", !llvm.loop !199".into()
            }
            _ if let Some(on) = vectorize => {
                let id = 894 + u32::from(on);
                let align = loop_align();
                self.decl(format!(r#"!{id} = distinct !{{!{id}, !{{!"llvm.loop.vectorize.enable", i1 {on}}}{align}}}"#));
                format!(", !llvm.loop !{id}")
            }
            _ => align_loop(&mut self.decls).into(),
        };
        emit(b, format!("br i1 {done}, label %{}, label %{}{hint}", f.l_done, f.l_loop));
        block(b, &f.l_done);
        let mut res = Vec::new();
        for ((_, _, init, lt), n) in f.accs.iter().zip(nexts) {
            let r = self.tmp("res");
            emit(
                b,
                format!("{r} = phi {lt} [ {init}, %{} ], [ {n}, %{} ]", f.pre, f.l_latch),
            );
            res.push(r);
        }
        res
    }

    /// Comprobaciones de límites izables: accesos incondicionales del cuerpo cuyo
    /// índice es la variable del bucle (o `base + iv` con `base` invariante si el
    /// bucle empieza en 0). Con `include_mem`, incluye también `load`/`store` de nivel
    /// superior (solo seguro cuando existe una versión lenta con comprobaciones).
    fn hoist_candidates(
        &self,
        b: &Body,
        body: RegionId,
        idx_var: &str,
        lo: &str,
        include_mem: bool,
    ) -> Vec<(Rc<SliceV>, Hoist)> {
        let reg = self.module.region(body);
        let mut defs: HashMap<String, NodeKind> = HashMap::new();
        // Lo ya calculado fuera del cuerpo es invariante.
        let inside = || reg.nodes.iter().copied().filter(|n| !b.fixed.contains_key(n));
        for nid in inside() {
            let n = self.module.node(nid);
            for bnd in &n.bindings {
                defs.insert(bnd.clone(), n.kind.clone());
            }
        }
        let mut pairs: Vec<(String, String)> = Vec::new();
        for nid in inside() {
            let kind = &self.module.node(nid).kind;
            if matches!(kind, NodeKind::Contract { .. }) {
                continue;
            }
            for_each_expr_in_kind(kind, &mut |e| index_pairs(e, &mut pairs));
            if include_mem {
                match kind {
                    NodeKind::Load {
                        slice: Expr::Var(s),
                        index: Expr::Var(x),
                        ..
                    }
                    | NodeKind::Store {
                        slice: Expr::Var(s),
                        index: Expr::Var(x),
                        ..
                    } => {
                        pairs.push((s.clone(), x.clone()));
                    }
                    _ => {}
                }
            }
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        let is_u64_var = |v: &str| {
            v != idx_var
                && !defs.contains_key(v)
                && matches!(
                    b.vals.get(v),
                    Some(V::S(_, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }))
                )
        };
        let resolve_scaled = |v: &str| -> Option<u64> {
            let NodeKind::PrimOp { name, sem, args } = defs.get(v)? else {
                return None;
            };
            if !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap))) {
                return None;
            }
            match (name.as_str(), args.as_slice()) {
                ("u64.shl", [Expr::Var(a), Expr::Lit(Literal::UInt(sh), _)])
                    if a == idx_var && (1..=8).contains(sh) =>
                {
                    Some(1u64 << *sh)
                }
                ("u64.mul", [Expr::Var(a), Expr::Lit(Literal::UInt(c), _)])
                | ("u64.mul", [Expr::Lit(Literal::UInt(c), _), Expr::Var(a)])
                    if a == idx_var && (2..=256).contains(c) =>
                {
                    Some(*c)
                }
                _ => None,
            }
        };
        fn resolve_affine(
            v: &str,
            depth: u8,
            defs: &HashMap<String, NodeKind>,
            resolve_scaled: &impl Fn(&str) -> Option<u64>,
            is_u64_var: &impl Fn(&str) -> bool,
        ) -> Option<(Option<String>, u64, u64)> {
            if depth > 4 {
                return None;
            }
            if let Some(stride) = resolve_scaled(v) {
                return Some((None, stride, 0));
            }
            let NodeKind::PrimOp { name, sem, args } = defs.get(v)? else {
                return None;
            };
            if name != "u64.add"
                || !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
            {
                return None;
            }
            match args.as_slice() {
                [Expr::Var(a), Expr::Lit(Literal::UInt(d), _)]
                | [Expr::Lit(Literal::UInt(d), _), Expr::Var(a)] => {
                    let (base_var, stride, disp0) =
                        resolve_affine(a, depth + 1, defs, resolve_scaled, is_u64_var)?;
                    let disp = disp0.checked_add(*d)?;
                    (disp < stride).then_some((base_var, stride, disp))
                }
                [Expr::Var(a), Expr::Var(bv)] => {
                    if is_u64_var(a)
                        && let Some(stride) = resolve_scaled(bv)
                    {
                        return Some((Some(a.clone()), stride, 0));
                    }
                    if is_u64_var(bv)
                        && let Some(stride) = resolve_scaled(a)
                    {
                        return Some((Some(bv.clone()), stride, 0));
                    }
                    None
                }
                _ => None,
            }
        }
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (s, x) in pairs {
            if !seen.insert((s.clone(), x.clone())) {
                continue;
            }
            let Some(V::Slice(sv)) = b.vals.get(&s) else {
                continue;
            };
            if x == idx_var {
                out.push((sv.clone(), Hoist::Iv));
                continue;
            }
            // `base ± iv ± literal`, módulo 2^64. En un `theta_while` (`include_mem`) solo se
            // reconoce `base + iv`, que es lo que saben usar sus lectores.
            if !include_mem && let Some(h) = self.offset_hoist(b, &defs, &x, idx_var, &is_u64_var) {
                out.push((sv.clone(), h));
                continue;
            }
            if !include_mem {
                if let Some(h) = self.stride_hoist(b, &defs, &x, idx_var, lo, &is_u64_var) {
                    out.push((sv.clone(), h));
                }
                continue;
            }
            if lo != "0" {
                continue;
            }
            if let Some(NodeKind::PrimOp { name, sem, args }) = defs.get(&x)
                && name == "u64.add"
                && matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
                && let [Expr::Var(p), Expr::Var(q)] = args.as_slice()
            {
                let other = if p == idx_var {
                    Some(q)
                } else if q == idx_var {
                    Some(p)
                } else {
                    None
                };
                if let Some(other) = other
                    && is_u64_var(other)
                    && let Some(V::S(base, _)) = b.vals.get(other)
                {
                    out.push((
                        sv.clone(),
                        Hoist::Off {
                            base: base.clone(),
                            var: x.clone(),
                            base_var: other.clone(),
                        },
                    ));
                    continue;
                }
            }
            if include_mem
                && let Some((base_var, stride, disp)) =
                    resolve_affine(&x, 0, &defs, &resolve_scaled, &is_u64_var)
                && disp < stride
            {
                let base = match base_var {
                    Some(ref bv) => match b.vals.get(bv) {
                        Some(V::S(reg, _)) => Some(reg.clone()),
                        _ => continue,
                    },
                    None => None,
                };
                out.push((
                    sv.clone(),
                    Hoist::Affine {
                        base,
                        stride,
                        var: x.clone(),
                    },
                ));
            }
        }
        out
    }

    /// `x` como `iv * stride + adds`, si se puede comprobar una vez sin parar de más ni de menos.
    fn stride_hoist(&self, b: &Body, defs: &HashMap<String, NodeKind>, x: &str, idx_var: &str, lo: &str, is_u64_var: &impl Fn(&str) -> bool) -> Option<Hoist> {
        let outer = |e: &Expr| match e {
            Expr::Var(v) if is_u64_var(v) => match b.vals.get(v) {
                Some(V::S(r, _)) => Some(r.clone()),
                _ => None,
            },
            Expr::Lit(Literal::UInt(k), _) => Some(k.to_string()),
            _ => None,
        };
        // Operación, si atrapa y operandos.
        let prim = |v: &str| match defs.get(v)? {
            NodeKind::PrimOp { name, sem, args } => match (sem, args.as_slice()) {
                (None | Some(OpSem::Int(IntSem::Wrap)), [p, q]) => Some((name.as_str(), false, p, q)),
                (Some(OpSem::Int(IntSem::Trap)), [p, q]) => Some((name.as_str(), true, p, q)),
                _ => None,
            },
            _ => None,
        };
        // `shl` pierde los bits altos también con `trap`.
        let power = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(k), _) if *k < 64 => Some((1u64 << k).to_string()),
            _ => None,
        };
        let is_iv = |e: &Expr| matches!(e, Expr::Var(v) if v == idx_var);
        let (mut adds, mut safe, mut steps, mut at) = (Vec::new(), Vec::new(), Vec::new(), x);
        let (mut traps, mut wraps) = (false, false);
        // Paso, y si su producto atrapa.
        let (stride, exact) = loop {
            if at == idx_var {
                break ("1".to_string(), None);
            }
            let (name, trap, p, q) = prim(at).filter(|_| steps.len() < 4)?;
            steps.push(at.to_string());
            match name {
                "u64.add" => {
                    let mut addend = |e: &Expr| {
                        if let Some(x) = outer(e) {
                            return Some(Addend(x, None));
                        }
                        let Expr::Var(v) = e else { return None };
                        let (name, trap, p, q) = prim(v)?;
                        let times = match name {
                            "u64.mul" => (outer(q)?, trap),
                            "u64.shl" => (power(q)?, false),
                            _ => return None,
                        };
                        let first = outer(p)?;
                        safe.extend(times.1.then(|| v.clone()));
                        Some(Addend(first, Some(times)))
                    };
                    let (add, inner) = match addend(q) {
                        Some(a) => (a, p),
                        None => (addend(p)?, q),
                    };
                    let Expr::Var(v) = inner else { return None };
                    adds.insert(0, add);
                    (traps, wraps) = (traps | trap, wraps | !trap);
                    at = v;
                }
                "u64.mul" if is_iv(p) => break (outer(q)?, Some(trap)),
                "u64.mul" if is_iv(q) => break (outer(p)?, Some(trap)),
                "u64.shl" if is_iv(p) => break (power(q)?, Some(false)),
                _ => return None,
            }
        };
        let zero = lo == "0";
        // Sin sumas que den la vuelta las posiciones crecen, y antes de que lo haga el producto
        // hay una fuera (desde 0, el primer paso mayor que `s` ya cae fuera).
        let grows = !wraps && (exact != Some(false) || zero);
        // Si solo para el producto, desde 0 y con un paso corto no desborda sin salirse antes.
        let short = stride.parse::<u64>().is_ok_and(|k| k < 1 << 32);
        let modular = !traps && (exact != Some(true) || zero && short);
        if grows {
            safe.append(&mut steps);
        } else if exact == Some(true) {
            safe.extend(steps.pop());
        }
        (grows || modular).then_some(Hoist::Stride { stride, adds, var: x.to_string(), safe, modular: !grows })
    }

    /// `x` como `base + iv` o `base - iv - back`, con `base` de fuera del bucle.
    fn offset_hoist(&self, b: &Body, defs: &HashMap<String, NodeKind>, x: &str, idx_var: &str, is_u64_var: &impl Fn(&str) -> bool) -> Option<Hoist> {
        let wrap = |sem: &Option<OpSem>| matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)));
        let is_iv = |e: &Expr| matches!(e, Expr::Var(v) if v == idx_var);
        let outer = |e: &Expr| match e {
            Expr::Var(v) if is_u64_var(v) => match b.vals.get(v) {
                Some(V::S(r, _)) => Some((r.clone(), v.clone())),
                _ => None,
            },
            Expr::Lit(Literal::UInt(k), _) => Some((k.to_string(), k.to_string())),
            _ => None,
        };
        let prim = |v: &str| match defs.get(v) {
            Some(NodeKind::PrimOp { name, sem, args }) if wrap(sem) => match args.as_slice() {
                [p, q] => Some((name.as_str(), p, q)),
                _ => None,
            },
            _ => None,
        };
        // `base - iv`.
        let down = |v: &str| match prim(v)? {
            ("u64.sub", p, q) if is_iv(q) => outer(p),
            _ => None,
        };
        let var = x.to_string();
        match prim(x)? {
            ("u64.add", p, q) => {
                let (base, base_var) = if is_iv(p) { outer(q)? } else if is_iv(q) { outer(p)? } else { return None };
                Some(Hoist::Off { base, var, base_var })
            }
            ("u64.sub", Expr::Var(p), Expr::Lit(Literal::UInt(k), _)) if p != idx_var => {
                let (base, _) = down(p)?;
                (*k < 1 << 32).then_some(Hoist::Rev { base, back: *k, var })
            }
            ("u64.sub", p, Expr::Lit(Literal::UInt(k), _)) if is_iv(p) && (1..1 << 32).contains(k) => {
                let base = format!("-{k}");
                Some(Hoist::Off { base_var: base.clone(), base, var })
            }
            _ => down(x).map(|(base, _)| Hoist::Rev { base, back: 0, var }),
        }
    }

    fn gen_loop_maybe_parallel(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<Option<V>> {
        if let Some((var, ks, compact)) = self.size_spec_candidate(b, lp) {
            return self.gen_loop_size_versioned(b, lp, var, ks, compact);
        }
        self.gen_loop_maybe_parallel_inner(b, lp)
    }

    /// Longitudes `K` para las que emitir una versión del bucle de filas `lp`: las de
    /// un `fold 0..%k` del cuerpo cuyo `%k` viene de fuera y que compensan según
    /// [`SIZE_SPEC_MAX_BYTES`]. No hace falta pista: el tamaño real se compara en cada
    /// llamada. La volumetría declarada (`hint.volume`/`hint.typical_range`) solo quita
    /// las que caen fuera de su rango. Solo en el nivel superior de la función (la
    /// comprobación se hace una vez por llamada).
    /// Cada decisión queda anotada en [`Em::size_versions`] para `osirc plan`.
    fn size_spec_candidate(&mut self, b: &Body, lp: &LoopParts) -> Option<(String, Vec<u64>, Vec<u64>)> {
        if b.depth > 0 || b.while_depth > 0 {
            return None;
        }
        let module = self.module;
        let reg = module.region(lp.body);
        let defined: HashSet<&String> = reg.nodes.iter().flat_map(|&n| &module.node(n).bindings).collect();
        for &nid in &reg.nodes {
            let NodeKind::Fold { start: Expr::Lit(Literal::UInt(0), _), end: Expr::Var(v), acc_ty, .. } =
                &module.node(nid).kind
            else {
                continue;
            };
            if defined.contains(v) || self.size_spec_active.contains(v) {
                continue;
            }
            let is_reg = matches!(b.vals.get(v), Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) if r.starts_with('%'));
            let bytes = mem_ty(acc_ty).map(mem_bytes).unwrap_or(0);
            if !is_reg || bytes == 0 {
                continue;
            }
            let out = match &lp.out_slice {
                Expr::Var(o) => o.clone(),
                e => printer::fmt_expr(e),
            };
            let sv = SizeVersions::decide(out, v.clone(), acc_ty, bytes, self.volumes.get(v).copied());
            let (ks, compact) = (sv.ks.clone(), sv.compact.clone());
            if !self.size_versions.iter().any(|(n, _)| *n == nid) {
                self.size_versions.push((nid, sv));
            }
            if !ks.is_empty() || !compact.is_empty() {
                return Some((v.clone(), ks, compact));
            }
        }
        None
    }

    /// `switch %k { K1 => bucle con %k := K1, ..., _ => bucle general }`: una
    /// comparación por llamada, y con cualquier otro tamaño la versión general.
    ///
    /// Los pesos de rama dicen a LLVM que la general es la probable. Sin ellos, la
    /// general era uno de 8 casos, la creía fría y no alineaba a 64 bytes las cabeceras
    /// de su bucle de filas: con filas cortas, según K, iba de 0,63× a 1,17× frente al
    /// mismo bucle sin versiones, y cambiaba de un proceso a otro (docs/07 §5.34). Con
    /// los pesos queda igual que sin versiones. Las versiones para K fija son llamadas a
    /// funciones aparte: les da igual dónde caiga la llamada.
    ///
    /// Las K de `compact` (las que la volumetría quitó) van todas a una sola versión
    /// compacta: el mismo bucle de filas con el `fold` desenrollado hasta la mayor de
    /// ellas y una guarda `k < %k` por paso. En la rama general, una K de 2 a 7 iba
    /// 1,5–4× más lenta que con su versión fija (docs/07 §5.35); la compacta ocupa
    /// menos que las versiones que sustituye (docs/07 §5.37).
    fn gen_loop_size_versioned(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        var: String,
        ks: Vec<u64>,
        compact: Vec<u64>,
    ) -> LResult<Option<V>> {
        let Some(V::S(reg, ty)) = b.vals.get(&var).cloned() else {
            return Err(self.err("size specialization needs a scalar size"));
        };
        let id = self.id();
        let (l_g, l_join, l_c) = (format!("szg{id}"), format!("szjoin{id}"), format!("szc{id}"));
        // Versión: K fija, compacta hasta K (`Err`) o general (`None`).
        let mut versions: Vec<(String, Option<Result<u64, u64>>)> =
            ks.iter().map(|k| (format!("szk{id}_{k}"), Some(Ok(*k)))).collect();
        let mut cases: Vec<(u64, String)> = versions.iter().map(|(l, k)| (k.unwrap().unwrap(), l.clone())).collect();
        if let Some(&kmax) = compact.iter().max() {
            cases.extend(compact.iter().map(|k| (*k, l_c.clone())));
            versions.push((l_c, Some(Err(kmax))));
        }
        cases.sort();
        let cases: Vec<String> = cases.iter().map(|(k, l)| format!("i64 {k}, label %{l}")).collect();
        let weights: Vec<&str> = std::iter::once("i32 1000").chain(cases.iter().map(|_| "i32 1")).collect();
        emit(
            b,
            format!(
                "switch i64 {reg}, label %{l_g} [ {} ], !prof !{{!\"branch_weights\", {}}}",
                cases.join(" "),
                weights.join(", ")
            ),
        );
        versions.push((l_g, None));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        let mut arms: Vec<(Option<V>, String)> = Vec::new();
        self.size_spec_active.insert(var.clone());
        for (label, k) in &versions {
            (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
            block(b, label);
            match k {
                Some(Ok(k)) => {
                    b.vals.insert(var.clone(), V::S(k.to_string(), ty.clone()));
                }
                Some(Err(kmax)) => self.size_chain = Some((var.clone(), *kmax)),
                None => {}
            }
            let spec = k.is_some();
            let r = if spec && !self.parallel_ok(b, lp) {
                self.gen_loop_outlined_serial(b, lp)
            } else {
                self.gen_loop_maybe_parallel(b, lp)
            };
            self.size_chain = None;
            let r = match r {
                Ok(r) => r,
                Err(e) => {
                    self.size_spec_active.remove(&var);
                    return Err(e);
                }
            };
            arms.push((r, b.cur.clone()));
            emit(b, format!("br label %{l_join}"));
        }
        self.size_spec_active.remove(&var);
        block(b, &l_join);
        let v = match arms.first() {
            Some((Some(V::S(_, t)), _)) => {
                let t = t.clone();
                let lt = self.lty(&t)?;
                let mut inc = Vec::new();
                for (v, l) in &arms {
                    let Some(V::S(r, _)) = v else {
                        return Err(self.err("size versions disagree on their result"));
                    };
                    inc.push(format!("[ {r}, %{l} ]"));
                }
                let r = self.tmp("szv");
                emit(b, format!("{r} = phi {lt} {}", inc.join(", ")));
                Some(V::S(r, t))
            }
            _ if arms.iter().all(|(v, _)| v.is_none()) => None,
            _ => return Err(self.err("size versions disagree on their result")),
        };
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        Ok(v)
    }

    /// Bucle en una función aparte llamada directamente (ver [`Em::outline_g`]).
    fn gen_loop_outlined_serial(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<Option<V>> {
        if matches!(lp.kind, LoopKind::Map | LoopKind::For | LoopKind::Reduce(_)) {
            let total = match &lp.in_slice {
                Some(e) => self.slice_of(b, e)?.len.clone(),
                None => self.slice_of(b, &lp.out_slice)?.len.clone(),
            };
            let init = match (&lp.init, &lp.acc_ty, lp.kind) {
                (Some(e), Some(t), LoopKind::Reduce(op)) => {
                    let (r, _) = self.eval_scalar(b, e, Some(t))?;
                    Some((r, t.clone(), op))
                }
                _ => None,
            };
            if let Some(v) = self.outline_g(b, Kernel::Loop(lp.clone()), &total, init, None)? {
                return Ok(v);
            }
        }
        self.gen_slice_loop(b, lp, None, None, None)
    }

    fn gen_loop_maybe_parallel_inner(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<Option<V>> {
        if self.parallel_ok(b, lp) {
            let out_sv = self.slice_of(b, &lp.out_slice)?;
            let total = match &lp.in_slice {
                Some(e) => self.slice_of(b, e)?.len.clone(),
                None => out_sv.len.clone(),
            };
            let init = match (&lp.init, &lp.acc_ty, lp.kind) {
                (Some(e), Some(t), LoopKind::Reduce(op)) => {
                    let (r, _) = self.eval_scalar(b, e, Some(t))?;
                    Some((r, t.clone(), op))
                }
                _ => None,
            };
            // An allocation-free f32 graph streams both its input and its
            // output. Count both streams against a 16 KiB grain on x86.
            // On Apple silicon a small arithmetic map fits in a single
            // core's cache longer. Avoid a second worker below 16K floats.
            // An explicit partition in par_grain still takes precedence.
            let base = if self.region_has_fold(lp.body) {
                16
            } else if (crate::arch::is_x86_64()
                || (crate::arch::is_apple_arm()
                    && self.module.region(lp.body).nodes.iter().all(|&id| matches!(
                        self.module.node(id).kind,
                        NodeKind::PrimOp { .. } | NodeKind::Const { .. }
                            | NodeKind::Load { .. } | NodeKind::Store { .. }
                    ))))
                && matches!(lp.kind, LoopKind::For | LoopKind::Map)
                && self.func.params.iter().filter(|(_, ty)| matches!(ty, TypeExpr::Slice { .. })).count() == 2
                && self.module.schedules.get(&self.func.name).is_some_and(|s| {
                    // The tuner also constructs an empty schedule for an
                    // unchanged graph. Its static control must stay identical.
                    s.inferred_temporaries && (s.reuse_scalars || s.reuse || !s.graph_rules.is_empty())
                })
                && !self.module.region(self.func.body).nodes.iter()
                    .any(|&id| matches!(self.module.node(id).kind, NodeKind::RegionAlloc { .. }))
            {
                if crate::arch::is_x86_64() { 2048 } else { 8192 }
            } else {
                4096
            };
            let exact = init.is_none() && !self.region_relaxed_float(lp.body);
            let grain = self.par_grain(b, lp, &total, base, 1, exact);
            if let Some(v) = self.outline(b, Kernel::Loop(lp.clone()), &total, init, grain)? {
                self.chosen.push(Strategy::Threads);
                return Ok(v);
            }
        }
        self.gen_slice_loop(b, lp, None, None, None)
    }

    /// ¿Pertenece el slice de salida `out` a un almacenamiento propio que el cuerpo del
    /// bucle `lp` no referencia a través de ningún alias (otro `slice.sub` del mismo
    /// `region.alloc`, mismo parámetro `noalias`, o un búfer reutilizado por `reuse(buffers)`)?
    pub(super) fn slice_private_to_loop(&self, b: &Body, lp: &LoopParts, out: &str) -> bool {
        let mut used: HashSet<String> = count_var_uses(self.module, lp.body).into_keys().collect();
        if let Some(Expr::Var(v)) = &lp.in_slice {
            used.insert(v.clone());
        }
        let mut bound = HashSet::new();
        collect_bound_names(self.module, lp.body, &mut bound);
        bound.insert(lp.idx_var.clone());
        if let Some(v) = &lp.elem_var {
            bound.insert(v.clone());
        }
        if let Some(v) = &lp.acc_var {
            bound.insert(v.clone());
        }
        used.retain(|v| !bound.contains(v));
        if let Some(out_ptrs) = self.alloc_roots.get(out) {
            return used.iter().all(|v| {
                if let Some(vp) = self.alloc_roots.get(v)
                    && vp.iter().any(|p| out_ptrs.contains(p))
                {
                    return false;
                }
                if let Some(V::Slice(sv)) = b.vals.get(v)
                    && sv.mem.ptrs().iter().any(|p| out_ptrs.contains(p))
                {
                    return false;
                }
                true
            });
        }
        if let Some(p) = self.param_roots.get(out)
            && self.plan.param_attrs.get(p).is_some_and(|a| a.noalias)
        {
            return used.iter().all(|v| self.param_roots.get(v) != Some(p) && v != p && v != out);
        }
        false
    }

    fn parallel_ok(&self, b: &Body, lp: &LoopParts) -> bool {
        if (self.plan.cpu_threads <= 1 && !self.plan.dynamic_devices) || b.depth > 0 {
            return false;
        }
        match lp.kind {
            LoopKind::Map | LoopKind::For => true,
            LoopKind::Reduce(op) => lp.acc_ty.as_ref().is_some_and(|t| reduce_parallel_ok(op, t)),
            LoopKind::Seq | LoopKind::Compact { .. } => false,
        }
    }

    /// Grano de reparto entre hilos (mínimo de elementos por partición), en tiempo de
    /// ejecución. El runtime hace hasta 4 particiones por hilo para que los núcleos
    /// rápidos cojan trabajo de los lentos, pero cada partición extra cuesta (un CAS y
    /// una línea de caché compartida): con filas de 4 elementos, 32 particiones en vez
    /// de 8 hacían un MLP de 12 µs un 25 % más lento. Así que solo se parte más fino si
    /// cada partición conserva al menos `PAR_MIN_WORK` iteraciones internas: el trabajo
    /// por elemento es la longitud `K` de los `fold 0..K` invariantes del cuerpo.
    ///
    /// Con `fold` el grano se mide en trabajo, no en filas: cada partición tiene al
    /// menos `PAR_MIN_PART_WORK` iteraciones internas ponderadas (si el total no llega
    /// a dos, el runtime lo ejecuta en el hilo llamador), y no hay mínimo de filas
    /// (`min_rows` solo lo fija el llamador, p. ej. el bloque de la guarda). Así una
    /// capa diminuta no paga el reparto y unas pocas filas largas sí se reparten
    /// (docs/07 §5.12). Cada fila pesa `K + 3·(K mod 4)`: LLVM vectoriza el `fold` de
    /// 4 en 4 (NEON f32) y el resto son FMA escalares encadenadas, unas 4 veces más
    /// caras. Medido por fila con 1 hilo en el M4, el coste por unidad ponderada queda
    /// en 0,08–0,13 ns para K de 3 a 31; por iteración sin ponderar va de 0,085 ns
    /// (K = 12) a 0,32 ns (K = 3). Con vectores más anchos (AVX2) el resto se
    /// subestima y el grano sale mayor: se reparte menos, nunca de más.
    /// Sin `fold` se reparte más fino hasta `PAR_MIN_WORK`.
    /// Lee un umbral de la tabla de decisiones en ejecución: crea la variable global del
    /// sitio con el valor por defecto y la carga (atómica, sin orden: la tabla puede
    /// cambiar con el programa en marcha y cualquier valor da el mismo resultado).
    fn table_value(&mut self, b: &mut Body, kind: TableKind, default: u64) -> String {
        let ordinal = self.table_sites.len() as u32;
        let global = format!("@osir_t.{}.{ordinal}", self.fname);
        let key = fnv1a(format!("{}:{ordinal}:{}", self.fname, kind.name()).as_bytes());
        let _ = writeln!(self.extra, "{global} = internal global i64 {default}, align 8");
        self.table_sites.push(TableSite { function: self.fname.clone(), ordinal, kind, default, key, global: global.clone() });
        let v = self.tmp("tab");
        emit(b, format!("{v} = load atomic i64, ptr {global} monotonic, align 8"));
        v
    }

    /// Con `exact` (el reparto no cambia el resultado: sin reducción entre particiones)
    /// y `--runtime-table`, los umbrales `PAR_MIN_WORK` y `PAR_MIN_PART_WORK` se leen de
    /// la tabla de decisiones en ejecución.
    fn par_grain(&mut self, b: &mut Body, lp: &LoopParts, total: &str, base: u64, min_rows: u64, exact: bool) -> String {
        let threads = self.plan.cpu_threads.max(1);
        if let Some(schedule) = self.plan.cpu_schedule
            && schedule.parts_per_thread > 0
        {
            let count = threads.saturating_mul(schedule.parts_per_thread).min(MAX_PARTS);
            let grain = self.tmp("cpu_grain");
            // El runtime redondea el grano mínimo a una fila.
            emit(b, format!("{grain} = udiv i64 {total}, {count}"));
            return grain;
        }
        // Trabajo por elemento: longitudes de los `fold 0..K` del cuerpo (`None` si no
        // se conoce).
        let reg = self.module.region(lp.body);
        let defined: HashSet<String> = reg.nodes.iter().flat_map(|&n| self.module.node(n).bindings.clone()).collect();
        let mut work: Option<Vec<String>> = Some(Vec::new());
        // ¿Alguna suma float estricta? No se vectoriza: cada iteración espera a la anterior.
        let mut strict = false;
        let mut nested = false;
        for &nid in &reg.nodes {
            let k = &self.module.node(nid).kind;
            match k {
                NodeKind::Fold { start: Expr::Lit(Literal::UInt(0), _), end, body: fb, acc_ty, .. }
                    if !self.region_has_fold(*fb) =>
                {
                    if let TypeExpr::Float { sem, .. } = acc_ty {
                        strict |= !matches!(sem, FloatSem::Reassoc { .. } | FloatSem::Approx { .. });
                    }
                    let len = match end {
                        Expr::Lit(Literal::UInt(n), _) => Some(n.to_string()),
                        Expr::Var(v) if !defined.contains(v) => match b.vals.get(v) {
                            Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
                            _ => None,
                        },
                        _ => None,
                    };
                    match (len, work.as_mut()) {
                        (Some(l), Some(w)) => w.push(l),
                        _ => work = None,
                    }
                }
                _ if matches!(k, NodeKind::Fold { .. } | NodeKind::ThetaWhile { .. })
                    || child_regions(k).into_iter().any(|c| self.region_has_fold(c)) =>
                {
                    nested |= matches!(k, NodeKind::Fold { body: fb, .. } if self.region_has_fold(*fb));
                    work = None;
                }
                _ => {}
            }
        }
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        let per = self.tmp("gper");
        emit(b, format!("{per} = udiv i64 {total}, {threads}"));
        let (floor, w) = match work {
            // Con reducciones anidadas, repartir filas independientes en hasta cuatro
            // partes por hilo permite que los núcleos que terminan antes tomen más filas.
            // Se mantiene el mínimo por parte y el reparto anterior si hay que combinar
            // resultados entre hilos o el coste es desconocido por otra razón.
            None => {
                let old = self.tmp("gold");
                let rows = if nested && threads > 1 && matches!(lp.kind, LoopKind::For | LoopKind::Map) {
                    let part = self.tmp("gpart");
                    emit(b, format!("{part} = lshr i64 {per}, 2"));
                    part
                } else {
                    per
                };
                emit(b, format!("{old} = call i64 @llvm.umax.i64(i64 {}, i64 {rows})", base.max(min_rows)));
                return old;
            }
            // Sin `fold`: una iteración por elemento, al menos `base` elementos.
            Some(v) if v.is_empty() => (base.max(min_rows), "1".to_string()),
            Some(v) => {
                let mut acc = v[0].clone();
                for x in &v[1..] {
                    let r = self.tmp("gw");
                    emit(b, format!("{r} = add i64 {acc}, {x}"));
                    acc = r;
                }
                let r = self.tmp("gw");
                emit(b, format!("{r} = call i64 @llvm.umax.i64(i64 {acc}, i64 1)"));
                (min_rows.max(1), r)
            }
        };
        let old = self.tmp("gold");
        emit(b, format!("{old} = call i64 @llvm.umax.i64(i64 {floor}, i64 {per})"));
        let need = self.tmp("gneed");
        let g = self.tmp("grain");
        let g1 = self.tmp("grain");
        let min_work = if exact && self.plan.runtime_table {
            self.table_value(b, TableKind::ParMinWork, PAR_MIN_WORK)
        } else {
            PAR_MIN_WORK.to_string()
        };
        emit(b, format!("{need} = udiv i64 {min_work}, {w}"));
        emit(b, format!("{g} = call i64 @llvm.umin.i64(i64 {need}, i64 {old})"));
        if w == "1" {
            emit(b, format!("{g1} = call i64 @llvm.umax.i64(i64 {g}, i64 1)"));
            return g1;
        }
        // Coste de cada fila: `w` más 3 por iteración del resto escalar (`w mod 4`).
        // Con varios `fold` se pondera la suma: es una estimación, no cambia el reparto
        // de las filas, solo cuántas van juntas.
        let tail = self.tmp("gtail");
        let tail3 = self.tmp("gtail");
        let wc = self.tmp("gcost");
        emit(b, format!("{tail} = and i64 {w}, 3"));
        emit(b, format!("{tail3} = mul nuw i64 {tail}, 3"));
        emit(b, format!("{wc} = add i64 {w}, {tail3}"));
        // Una suma float estricta larga es una cadena de sumas dependientes: desde 32
        // iteraciones pesa el doble que una vectorizada (calibrado con la tabla de
        // decisiones, docs/07 §5.29–5.30). Las cortas no: el procesador solapa las cadenas
        // de varias filas y cuestan como el resto escalar, que ya se pondera.
        let w = if strict {
            let (w2, big, wf) = (self.tmp("gcost"), self.tmp("glong"), self.tmp("gcost"));
            emit(b, format!("{w2} = shl nuw i64 {wc}, 1"));
            emit(b, format!("{big} = icmp uge i64 {w}, 32"));
            emit(b, format!("{wf} = select i1 {big}, i64 {w2}, i64 {wc}"));
            wf
        } else {
            wc
        };
        // ceil(PAR_MIN_PART_WORK / w) filas, sin desbordar con `w` enorme.
        let rows = self.tmp("gmin");
        let rows1 = self.tmp("gmin");
        let part = if exact && self.plan.runtime_table {
            let t = self.table_value(b, TableKind::ParMinPartWork, PAR_MIN_PART_WORK);
            let t1 = self.tmp("gpart");
            emit(b, format!("{t1} = sub i64 {t}, 1"));
            t1
        } else {
            (PAR_MIN_PART_WORK - 1).to_string()
        };
        emit(b, format!("{rows} = udiv i64 {part}, {w}"));
        emit(b, format!("{rows1} = add nuw i64 {rows}, 1"));
        emit(b, format!("{g1} = call i64 @llvm.umax.i64(i64 {g}, i64 {rows1})"));
        g1
    }

    /// ¿Hay en la región aritmética float que se puede reasociar (`reassoc`, `approx`)
    /// o una llamada? Entonces LLVM puede calcular un elemento de otra forma en el cuerpo
    /// vectorizado que en el resto escalar del bucle, y su resultado depende de dónde
    /// caen los cortes del reparto o de qué versión del bucle corre: esos umbrales no
    /// entran en la tabla de decisiones en ejecución.
    fn region_relaxed_float(&self, rid: RegionId) -> bool {
        let relaxed = |s: &FloatSem| matches!(s, FloatSem::Reassoc { .. } | FloatSem::Approx { .. });
        self.module.region(rid).nodes.iter().any(|&nid| {
            let k = &self.module.node(nid).kind;
            let here = match k {
                NodeKind::PrimOp { sem: Some(OpSem::Float(s)), .. } => relaxed(s),
                NodeKind::Fold { acc_ty: TypeExpr::Float { sem, .. }, .. } => relaxed(sem),
                NodeKind::Call { .. } => true,
                _ => false,
            };
            here || child_regions(k).into_iter().any(|c| self.region_relaxed_float(c))
        })
    }

    fn region_has_fold(&self, rid: RegionId) -> bool {
        self.module.region(rid).nodes.iter().any(|&nid| {
            let k = &self.module.node(nid).kind;
            matches!(k, NodeKind::Fold { .. } | NodeKind::ThetaWhile { .. })
                || child_regions(k).into_iter().any(|c| self.region_has_fold(c))
        })
    }

    /// Bucle secuencial sobre `[lo, hi)` (por defecto `[0, len)`) de un nodo
    /// `par_map`/`par_map_reduce`/`theta_seq`/`par_for`.
    fn gen_slice_loop(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        lo: Option<&str>,
        hi: Option<&str>,
        init_override: Option<String>,
    ) -> LResult<Option<V>> {
        Ok(self.gen_slice_loop_g(b, lp, lo, hi, init_override, None)?.0)
    }

    /// Bucle sobre un slice. Con `guard = Some((v, P))` evalúa además `P(v)` en cada
    /// iteración (sin salida temprana) y devuelve su conjunción: guarda y ruta rápida
    /// en la MISMA pasada, sin releer los datos. Solo es válido si la ruta rápida no
    /// puede atrapar y su salida se reescribe entera cuando la guarda falla (CHUNK-ABORT).
    #[allow(clippy::too_many_arguments)]
    fn gen_slice_loop_g(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        lo: Option<&str>,
        hi: Option<&str>,
        init_override: Option<String>,
        guard: GuardArg<'_>,
    ) -> LResult<LoopOut> {
        if matches!(lp.kind, LoopKind::Compact { write: false }) && !self.quiet {
            // Esta pasada solo ve cuántos quedan: los avisos van en la que escribe.
            self.quiet = true;
            let out = self.gen_slice_loop_g(b, lp, lo, hi, init_override, guard);
            self.quiet = false;
            return out;
        }
        if lp.spans.is_some() {
            return Ok((self.gen_span_loop(b, lp, lo, hi)?, None));
        }
        // Compactación y varios acumuladores: un único bucle, sin versiones.
        let reads_out = self.loop_reads_out(lp);
        let single = matches!(lp.kind, LoopKind::Compact { .. }) || !lp.extra_accs.is_empty() || reads_out;
        if self.nt.is_none() && !single {
            if self.region_is_streaming(lp.body) {
                return self.gen_slice_loop_versioned(b, lp, lo, hi, init_override, guard);
            }
            let ways = self.chain_ways(b, lp, &guard)?;
            if ways != 0 {
                return self.gen_wide_first(b, lp, lo, hi, (ways, 1), false);
            }
        }
        if self.rows.is_none() && !single {
            let len = match &lp.in_slice {
                Some(e) => self.slice_of(b, e)?.len.clone(),
                None => self.slice_of(b, &lp.out_slice)?.len.clone(),
            };
            let (l, h) = (lo.unwrap_or("0").to_string(), hi.map(str::to_string).unwrap_or(len));
            if let Some((first_bad, keys, nw)) = self.row_hoist_check(b, lp.body, &lp.idx_var)? {
                return self.gen_rows_upto(b, lp, (&l, &h), lo, init_override, guard, &first_bad, keys, nw);
            }
        }
        let in_sv = match &lp.in_slice {
            Some(e) => Some(self.slice_of(b, e)?),
            None => None,
        };
        let out_sv = self.slice_of(b, &lp.out_slice)?;
        let len = in_sv
            .as_ref()
            .map(|s| s.len.clone())
            .unwrap_or_else(|| out_sv.len.clone());
        let mut lo = lo.unwrap_or("0").to_string();
        let hi = hi.map(str::to_string).unwrap_or(len);
        let transpose = if guard.is_none() && !reads_out { self.transpose_of(b, lp, &out_sv) } else { None };
        let shared = if transpose.is_none() && guard.is_none() && !reads_out { self.shared_rows_of(b, lp, &out_sv) } else { None };
        let mut by_rows = transpose.is_some() || shared.is_some();
        if let Some(t) = &transpose {
            lo = self.gen_transpose(b, lp, (&lo, &hi), t, &out_sv)?;
        } else if let Some(s) = &shared {
            lo = self.gen_shared_rows(b, lp, (&lo, &hi), s, &out_sv)?;
        } else if guard.is_none()
            && !reads_out
            && let Some(t) = self.tile_of(b, lp, &out_sv)
        {
            self.gen_tiled(b, lp, (&lo, &hi), &t, in_sv.as_ref(), &out_sv)?;
            return Ok((None, None));
        }
        if transpose.is_none()
            && shared.is_none()
            && guard.is_none()
            && !reads_out
            && let Some(f) = self.row_fold_of(b, lp, &out_sv, None)?
        {
            lo = self.gen_row_folds(b, lp, (&lo, &hi), &f, &out_sv, None)?;
            by_rows = true;
        }

        if guard.is_none()
            && !reads_out
            && let Some(c) = self.counts_of(b, lp, in_sv.as_ref(), &out_sv)
        {
            lo = self.gen_counts(b, lp, (&lo, &hi), &c, in_sv.as_ref(), &out_sv)?;
        }

        let alone = init_override.is_none();
        let mut acc: Option<(String, TypeExpr)> = match &lp.init {
            Some(e) => {
                let (r, t) = self.eval_scalar(b, e, lp.acc_ty.as_ref())?;
                let ty = lp.acc_ty.clone().unwrap_or(t);
                Some((init_override.unwrap_or(r), ty))
            }
            None => None,
        };
        if guard.is_none()
            && let Some((r, _)) = &mut acc
            && let Some((at, so_far)) = self.scan_prefix(b, lp, (&lo, &hi), r, in_sv.as_deref(), &out_sv)
        {
            (lo, *r) = (at, so_far);
        }
        if guard.is_none()
            && !reads_out
            && let Some((pos, _)) = &acc
            && self.compacts_in_blocks(b, lp, in_sv.as_ref(), &out_sv)
        {
            let end = self.gen_compact_blocks(b, lp, (&lo, &hi, pos), in_sv.as_ref(), &out_sv, alone)?;
            return Ok((Some(V::S(end, TypeExpr::u64_wrap())), None));
        }
        let mut inits: Vec<(String, &'static str)> = match &acc {
            Some((r, t)) => vec![(r.clone(), self.lty(t)?)],
            None => vec![],
        };
        let mut extra: Vec<(String, TypeExpr)> = Vec::new();
        for (v, e) in &lp.extra_accs {
            let (r, t) = self.eval_scalar(b, e, None)?;
            inits.push((r, self.lty(&t)?));
            extra.push((v.clone(), t));
        }
        // Lo que no cubren los bucles por filas de arriba.
        if !by_rows && lp.kind == LoopKind::For && guard.is_none() && !single
            && b.fixed.is_empty() && b.slice_base_sub.is_empty() && b.spec.is_none()
        {
            if self.emit_segments(b, lp, &out_sv, &lo, &hi)? {
                return Ok((None, None));
            }
            if let Some(at) = self.emit_row_folds(b, lp, &out_sv, &lo, &hi)? {
                lo = at;
            }
        }
        let mut hoists = self.hoist_candidates(b, lp.body, &lp.idx_var, &lo, false);
        // Si la guarda se cumplió hasta aquí. En x86, una palabra del ancho de los elementos que
        // mira: con un `i1`, LLVM estrecha la máscara de cada registro en cada vuelta.
        let guard_lt = match &guard {
            Some((_, _, gh)) if crate::arch::is_x86_64() => gh.first().and_then(|(sv, _)| mem_ty(&sv.elem)).map_or("i1", |t| match bit_width(t) {
                32 => "i32",
                64 => "i64",
                _ => "i1",
            }),
            _ => "i1",
        };
        if let Some((_, _, gh)) = &guard {
            for (sv, h) in gh {
                let dup = hoists
                    .iter()
                    .any(|(o, oh)| o.name == sv.name && matches!((oh, h), (Hoist::Iv, Hoist::Iv)));
                if !dup {
                    hoists.push((sv.clone(), Hoist::Iv));
                }
            }
            inits.push(if guard_lt == "i1" { ("true".into(), "i1") } else { ("-1".into(), guard_lt) });
        }
        let guard_at = inits.len().saturating_sub(1);
        // Mínimo o máximo de flotantes: dos acumuladores más, detrás de todos.
        let split = match (&lp.kind, &acc) {
            (LoopKind::Reduce(op), Some((_, t))) if lp.acc_var.is_none() && branchless::splits_extremes(*op, t) => Some((*op == ReduceOp::Min, inits[0].1)),
            _ => None,
        };
        if let Some((_, lt)) = split {
            let [_, n, z] = self.extremes_init(b, lt, &inits[0].0.clone());
            inits.extend([n, z]);
        }

        let deferring = self.defers_traps(b, lp);
        let pack = guard.is_none() && !reads_out && self.stream_part.is_none() && self.packs_loop(b, lp, &out_sv);
        let from = b.out.len();
        let f = self.loop_begin(b, &lo, &hi, "i64", false, &inits, &hoists, lp.body);
        let iv = f.iv.clone();
        if let Some(stream_blocks::Part::Columns { iv: at, safe, .. }) = &mut self.stream_part {
            *at = iv.clone();
            safe.extend(b.proven.iter().filter(|(_, i)| *i == iv).map(|(s, _)| s.clone()));
            safe.extend(in_sv.iter().map(|s| s.name.clone()));
        }
        if deferring {
            self.defer_open(b);
        }
        let mut deferred = b.defer.take();
        b.vals
            .insert(lp.idx_var.clone(), V::S(iv.clone(), TypeExpr::u64_wrap()));
        // Guarda del elemento `iv`, antes del cuerpo (cuyos nombres podrían taparla).
        let guard_ok = match &guard {
            Some((var, body, _)) => {
                let shadow = b.vals.get(*var).cloned();
                b.vals.insert(var.to_string(), V::S(iv.clone(), TypeExpr::u64_wrap()));
                let ok = self.gen_bool(b, body, true)?;
                match shadow {
                    Some(v) => b.vals.insert(var.to_string(), v),
                    None => b.vals.remove(*var),
                };
                let phi = f.accs[guard_at].0.clone();
                let next = self.tmp("all");
                let word = if guard_lt == "i1" { ok.clone() } else { self.tmp("okw") };
                if guard_lt != "i1" {
                    emit(b, format!("{word} = sext i1 {ok} to {guard_lt}"));
                }
                emit(b, format!("{next} = and {guard_lt} {phi}, {word}"));
                Some(next)
            }
            None => None,
        };
        if let (Some(ev), Some(sv)) = (&lp.elem_var, &in_sv) {
            let v = if matches!(sv.elem, TypeExpr::Named(_)) {
                V::Rec(sv.clone(), iv.clone(), Vec::new())
            } else {
                self.load_at(b, sv, None, &iv)?
            };
            b.vals.insert(ev.clone(), v);
        }
        if let (Some(av), Some((_, t))) = (&lp.acc_var, &acc) {
            b.vals.insert(av.clone(), V::S(f.accs[0].0.clone(), t.clone()));
        }
        for (j, (v, t)) in extra.iter().enumerate() {
            b.vals.insert(v.clone(), V::S(f.accs[1 + j].0.clone(), t.clone()));
        }
        b.depth += 1;
        let outer_window = b.out_window.take();
        if let (true, LoopKind::Seq, Expr::Var(o)) = (reads_out, lp.kind, &lp.out_slice) {
            b.out_window = Some((o.clone(), lo.clone(), iv.clone()));
        }
        b.defer = deferred;
        let vals = self.gen_region(b, lp.body);
        deferred = b.defer.take();
        b.out_window = outer_window;
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        b.depth -= 1;
        let expected = if acc.is_some() { 2 } else { 1 } + extra.len();
        if vals.len() != expected {
            return Err(self.err(format!(
                "loop body yields {} values, expected {expected}",
                vals.len()
            )));
        }
        if let LoopKind::Compact { write } = lp.kind {
            // `yield (keep, value)`: si `keep`, `out[pos] = value`; `pos += keep`. Que
            // `pos` no se sale de `out` lo comprueba antes quien llama.
            let V::S(keep, _) = &vals[0] else {
                return Err(self.err("`keep` of `par_compact` must be a bool"));
            };
            let pos = f.accs[0].0.clone();
            if write {
                let sparse = self.plan.cpu_hints_off.is_none() && self.plan.target == osir_plan::TargetDevice::Cpu
                    && matches!(&self.module.region(lp.body).term, Terminator::Yield(items)
                        if osir_plan::selectivity(self.module, self.func, lp.body, &items[0].1)
                            .is_some_and(|p| p < SPEC_MIN_P));
                if sparse && let (Mem::Scalar(_), V::S(w, wty)) = (&out_sv.mem, &vals[1]) {
                    let write = self.lbl("compact_write");
                    let next = self.lbl("compact_next");
                    emit(b,format!("br i1 {keep}, label %{write}, label %{next}"));
                    block(b,&write);
                    self.store_at(b,&out_sv,&pos,w,wty,false)?;
                    emit(b,format!("br label %{next}"));
                    block(b,&next);
                } else if let (Mem::Scalar(p), V::S(w, wty)) = (&out_sv.mem, &vals[1]) {
                    // Sin salto: se escribe siempre, en `out[pos]` si `keep` y si no en
                    // una celda aparte. Con `keep` aleatorio el salto falla la mitad de
                    // las veces.
                    let mt = mem_ty(&out_sv.elem).expect("scalar slice");
                    if mem_ty(wty) != Some(mt) {
                        return Err(self.err("`value` of `par_compact` has the wrong type"));
                    }
                    let mut v = w.clone();
                    if *wty == TypeExpr::Bool {
                        v = self.tmp("zb");
                        emit(b, format!("{v} = zext i1 {w} to i8"));
                    }
                    // La celda aparte se le esconde a LLVM con un `asm` vacío: si no,
                    // ve que nadie la lee y vuelve a poner el salto.
                    let dummy = self.tmp("cdummy");
                    let _ = writeln!(b.entry_allocas, "  {dummy} = alloca {mt}, align 16");
                    let _ = writeln!(b.entry_allocas, "  call void asm sideeffect \"\", \"r\"(ptr {dummy})");
                    let (at, dst) = (self.tmp("cat"), self.tmp("cdst"));
                    emit(b, format!("{at} = getelementptr inbounds {mt}, ptr {p}, i64 {pos}"));
                    emit(b, format!("{dst} = select i1 {keep}, ptr {at}, ptr {dummy}"));
                    emit(b, format!("store {mt} {v}, ptr {dst}"));
                } else {
                    let k = self.id();
                    let (l_st, l_go) = (format!("cst{k}"), format!("cgo{k}"));
                    emit(b, format!("br i1 {keep}, label %{l_st}, label %{l_go}"));
                    block(b, &l_st);
                    self.store_record(b, &out_sv, &pos, &vals[1], false)?;
                    emit(b, format!("br label %{l_go}"));
                    block(b, &l_go);
                }
            }
            let kz = self.tmp("ckeep");
            let next = self.tmp("cpos");
            emit(b, format!("{kz} = zext i1 {keep} to i64"));
            emit(b, format!("{next} = add i64 {pos}, {kz}"));
            let res = self.loop_end(b, f, &[next]);
            b.pending.retain(|(_, _, r)| *r != lp.body);
            return Ok((Some(V::S(res[0].clone(), TypeExpr::u64_wrap())), None));
        }
        if matches!(out_sv.elem, TypeExpr::Named(_)) {
            self.store_record(b, &out_sv, &iv, &vals[0], self.nt == Some(true))?;
        } else {
            let V::S(w, wty) = &vals[0] else {
                return Err(self.err("loop body must yield a scalar to write"));
            };
            if let Some(stream_blocks::Part::Block { buf, base, .. }) = self.stream_part.clone() {
                let k = self.tmp("sk");
                emit(b, format!("{k} = sub nuw i64 {iv}, {base}"));
                let staged = SliceV { mem: Mem::Scalar(buf), ..(*out_sv).clone() };
                self.store_at(b, &staged, &k, w, wty, false)?;
            } else {
                self.store_at(b, &out_sv, &iv, w, wty, self.nt == Some(true))?;
            }
        }
        let mut nexts = Vec::new();
        let mut split_next = Vec::new();
        let mut split_end = None;
        if let Some((_, acc_ty)) = &acc {
            let V::S(c, _) = &vals[1] else {
                return Err(self.err("accumulator contribution must be a scalar"));
            };
            let next = match lp.kind {
                LoopKind::Reduce(_) if split.is_some() => {
                    let (min, lt) = split.expect("reducción separada");
                    let k = f.accs.len();
                    let accs = [0, k - 2, k - 1].map(|j| f.accs[j].0.clone());
                    let [m, n, z] = self.extremes_next(b, min, lt, [&accs[0], &accs[1], &accs[2]], c);
                    split_next = vec![n, z];
                    m
                }
                LoopKind::Reduce(op) => {
                    let phi = f.accs[0].0.clone();
                    self.reduce(b, op, acc_ty, &phi, c)?
                }
                _ => c.clone(),
            };
            nexts.push(next);
        }
        for (j, _) in extra.iter().enumerate() {
            let V::S(c, _) = &vals[2 + j] else {
                return Err(self.err("accumulator value must be a scalar"));
            };
            nexts.push(c.clone());
        }
        if let Some(g) = guard_ok {
            nexts.push(g);
        }
        nexts.extend(split_next);
        let edges = (f.pre.clone(), f.ph_end.clone(), f.l_latch.clone());
        let mut res = self.loop_end(b, f, &nexts);
        if let Some((_, lt)) = split {
            let k = res.len();
            let ends = [0, k - 2, k - 1].map(|j| res[j].clone());
            split_end = Some((lt, ends));
        }
        if let Some(d) = deferred {
            self.defer_close(b, d, &edges.0, &edges.1, &edges.2);
        }
        // Detrás de todas las `phi` de la salida.
        if let Some((lt, [m, n, z])) = split_end {
            res[0] = self.extremes_end(b, lt, [&m, &n, &z]);
        }
        if guard.is_some() && guard_lt != "i1" {
            let ok = self.tmp("allok");
            emit(b, format!("{ok} = icmp ne {guard_lt} {}, 0", res[guard_at]));
            res[guard_at] = ok;
        }
        if pack && let Some(k) = iv.strip_prefix("%iv") {
            self.pack_loop(b, from, k, &lo, &hi);
        }
        b.pending.retain(|(_, _, r)| *r != lp.body);
        let ok = guard.as_ref().map(|_| res[guard_at].clone());
        self.loop_extra = extra.into_iter().enumerate().map(|(j, (_, t))| V::S(res[1 + j].clone(), t)).collect();
        Ok((acc.map(|(_, t)| V::S(res[0].clone(), t)), ok))
    }

    fn copy_blocks(&mut self, b: &mut Body, to: &str, distance: &str, shuffle: bool, bytes: usize) {
        let (neg, from) = (self.tmp("spnd"), self.tmp("spps"));
        emit(b, format!("{neg} = sub i64 0, {distance}"));
        emit(b, format!("{from} = getelementptr i8, ptr {to}, i64 {neg}"));
        // Con periodo conocido, todos los vectores se pueden formar a
        // partir de los primeros d bytes, incluso si d no divide 16.
        // No volver a cargar la salida tras cada escritura parcial.
        if let Ok(d @ 1..=16) = distance.parse::<usize>() {
            let (seed, frozen) = (self.tmp("spseed"), self.tmp("spfreeze"));
            emit(b, format!("{seed} = load <16 x i8>, ptr {from}, align 1"));
            emit(b, format!("{frozen} = freeze <16 x i8> {seed}"));
            for offset in (0..bytes).step_by(16) {
                let mask = (offset..offset + 16).map(|i| format!("i32 {}", i % d)).collect::<Vec<_>>().join(", ");
                let (v, pd) = (self.tmp("sptile"), self.tmp("sppd"));
                emit(b, format!("{v} = shufflevector <16 x i8> {frozen}, <16 x i8> poison, <16 x i32> <{mask}>"));
                emit(b, format!("{pd} = getelementptr inbounds i8, ptr {to}, i64 {offset}"));
                emit(b, format!("store <16 x i8> {v}, ptr {pd}, align 1"));
            }
            return;
        }
        // La fila d repite los primeros d bytes. Desde d=16 la máscara
        // es la identidad. El tramo ya validado tiene m>0 y 1<=d<=escritos.
        let mask = shuffle.then(|| {
            let rows = (0..=16).flat_map(|d: usize| (0..16).map(move |i| format!("i8 {}", i % d.max(1)))).collect::<Vec<_>>();
            self.decl(format!("@.osir.span.mask = private constant [272 x i8] [{}], align 16", rows.join(", ")));
            self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
            self.decl_byte_shuffle();
            let (idx, row, mask) = (self.tmp("spidx"), self.tmp("sprow"), self.tmp("spmask"));
            emit(b, format!("{idx} = call i64 @llvm.umin.i64(i64 {distance}, i64 16)"));
            emit(b, format!("{row} = getelementptr <16 x i8>, ptr @.osir.span.mask, i64 {idx}"));
            emit(b, format!("{mask} = load <16 x i8>, ptr {row}, align 16"));
            mask
        });
        // En orden: cada carga puede depender de la escritura anterior.
        debug_assert!(bytes.is_multiple_of(16));
        for offset in (0..bytes).step_by(16) {
            let (ps, pd, v) = (self.tmp("spps"), self.tmp("sppd"), self.tmp("spv"));
            emit(b, format!("{ps} = getelementptr i8, ptr {from}, i64 {offset}"));
            emit(b, format!("{pd} = getelementptr inbounds i8, ptr {to}, i64 {offset}"));
            emit(b, format!("{v} = load <16 x i8>, ptr {ps}, align 1"));
            let v = if let Some(mask) = &mask {
                // Con d<16 la carga alcanza bytes aún sin escribir, dentro
                // del segmento. TBL solo selecciona los d ya definidos.
                let (f, out) = (self.tmp("spfreeze"), self.tmp("sptbl"));
                emit(b, format!("{f} = freeze <16 x i8> {v}"));
                emit(b, format!("{out} = call <16 x i8> @{}(<16 x i8> {f}, <16 x i8> {mask})", shuffle_fn()));
                out
            } else {
                v
            };
            emit(b, format!("store <16 x i8> {v}, ptr {pd}, align 1"));
        }
    }

    /// `theta_seq` con `spans = src` en `lo..hi` (un segmento o todo el slice): cada
    /// vuelta liga `%i` al principio del tramo, ejecuta el cuerpo, comprueba el tramo
    /// (`copy_at`, `copy_len`, `back_dist`, `back_len`) y lo copia; la siguiente empieza
    /// en `i + c + m` (spec/type-and-effect-rules.md, regla 8).
    ///
    /// Las copias van de 16 en 16 bytes si el redondeo a 16 cabe antes de `hi` (y, la de
    /// `src`, antes del final de `src`): lo que se escribe de más está dentro del segmento
    /// y lo sobrescriben las vueltas siguientes. La copia de lo ya escrito va de 16 en 16
    /// con distancia de 16 bytes o más (cada bloque lee lo que ya está escrito), de 8 en
    /// 8 con 8 o más, con memset a distancia de un byte y en orden para el resto.
    /// En slices de bytes se agrupan las copias cortas. Si no cabe la copia
    /// ancha, los periodos 2..127 se pueden expandir duplicando el prefijo.
    /// Devuelve el primer acumulador; los demás quedan en `loop_extra`.
    fn gen_span_loop(&mut self, b: &mut Body, lp: &LoopParts, lo: Option<&str>, hi: Option<&str>) -> LResult<Option<V>> {
        let src_e = lp.spans.clone().expect("span loop");
        let in_e = lp.in_slice.clone().ok_or_else(|| self.err("`theta_seq` without input"))?;
        let in_sv = self.slice_of(b, &in_e)?;
        let out_sv = self.slice_of(b, &lp.out_slice)?;
        let src_sv = self.slice_of(b, &src_e)?;
        let (Mem::Scalar(p_out), Mem::Scalar(p_src)) = (&out_sv.mem, &src_sv.mem) else {
            return Err(self.err("`spans` needs plain scalar slices"));
        };
        let (p_out, p_src) = (p_out.clone(), p_src.clone());
        let mt = mem_ty(&out_sv.elem).ok_or_else(|| self.err("`spans` needs scalar elements"))?;
        let eb = mem_bytes(mt);
        let lo = lo.unwrap_or("0").to_string();
        let hi = hi.map(str::to_string).unwrap_or_else(|| in_sv.len.clone());
        // Acumuladores: el primero (si no es un token) y los demás.
        let mut accs: Vec<(String, String, TypeExpr)> = Vec::new();
        if let (Some(v), Some(e)) = (&lp.acc_var, &lp.init) {
            let (r, t) = self.eval_scalar(b, e, None)?;
            accs.push((v.clone(), r, t));
        }
        for (v, e) in &lp.extra_accs {
            let (r, t) = self.eval_scalar(b, e, None)?;
            accs.push((v.clone(), r, t));
        }
        let k = self.id();
        let (l_head, l_body, l_latch, l_done) = (format!("spn{k}"), format!("spb{k}"), format!("splatch{k}"), format!("spd{k}"));
        let packed = byte_shuffle().is_some()
            && cfg!(target_endian = "little")
            && matches!(src_sv.elem, TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap })
            && eb == 1
            && accs.len() == 1
            && accs[0].2 == TypeExpr::u64_wrap();
        let bounds = packed.then(|| packed_spans::recognize(self.module, lp, b)).flatten();
        let mut start = lo.clone();
        if let Some((max, limit)) = &bounds {
            self.declare_literal_block();
            let (used, copied, pos, ip) = (self.tmp("spused"), self.tmp("spdone"), self.tmp("spstart"), self.tmp("spafter"));
            emit(b, format!("{used} = call i64 @osir.literal.block(ptr {p_src}, i64 {}, i64 {}, ptr {p_out}, i64 {lo}, i64 {hi}, i64 {limit}, i64 {max})", src_sv.len, accs[0].1));
            emit(b, format!("{copied} = icmp ne i64 {used}, 0"));
            emit(b, format!("{pos} = select i1 {copied}, i64 {hi}, i64 {lo}"));
            emit(b, format!("{ip} = add i64 {}, {used}", accs[0].1));
            accs[0].1 = ip;
            start = pos;
        }
        let pre = b.cur.clone();
        emit(b, format!("br label %{l_head}"));
        block(b, &l_head);
        let iv = format!("%spi{k}");
        let iv_next = format!("%spnx{k}");
        emit(b, format!("{iv} = phi i64 [ {start}, %{pre} ], [ {iv_next}, %{l_latch} ]"));
        let mut phis = Vec::new();
        for (v, r, t) in &accs {
            let lt = self.lty(t)?;
            let phi = self.tmp("spacc");
            let slot = format!("{phi}.n");
            emit(b, format!("{phi} = phi {lt} [ {r}, %{pre} ], [ {slot}, %{l_latch} ]"));
            b.vals.insert(v.clone(), V::S(phi.clone(), t.clone()));
            phis.push((phi, slot, t.clone()));
        }
        let go = self.tmp("spgo");
        emit(b, format!("{go} = icmp ult i64 {iv}, {hi}"));
        emit(b, format!("br i1 {go}, label %{l_body}, label %{l_done}"));
        block(b, &l_body);
        b.vals.insert(lp.idx_var.clone(), V::S(iv.clone(), TypeExpr::u64_wrap()));
        if let Some(ev) = &lp.elem_var
            && count_var_uses(self.module, lp.body).contains_key(ev)
        {
            // `i < hi <= len(xs)`: dentro.
            let v = if matches!(in_sv.elem, TypeExpr::Named(_)) {
                V::Rec(in_sv.clone(), iv.clone(), Vec::new())
            } else {
                self.load_at(b, &in_sv, None, &iv)?
            };
            b.vals.insert(ev.clone(), v);
        }
        if let Some((max, limit)) = &bounds {
            self.chosen.push(Strategy::PackedSpans);
            self.packed_span(b, k, &phis[0].0, &p_src, &src_sv.len, &p_out, &iv, &lo, &hi, max, limit);
        }
        b.depth += 1;
        let outer_window = b.out_window.take();
        if let (true, Expr::Var(o)) = (self.loop_reads_out(lp), &lp.out_slice) {
            b.out_window = Some((o.clone(), lo.clone(), iv.clone()));
        }
        let vals = self.gen_region(b, lp.body);
        b.out_window = outer_window;
        b.depth -= 1;
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        if vals.len() != 4 + accs.len() {
            return Err(self.err(format!("span loop body yields {} values, expected {}", vals.len(), 4 + accs.len())));
        }
        let mut q = Vec::new();
        for v in &vals[..4] {
            let V::S(r, _) = v else { return Err(self.err("span fields must be scalars")) };
            q.push(r.clone());
        }
        let (p, c, d, m) = (q[0].clone(), q[1].clone(), q[2].clone(), q[3].clone());
        // Comprobaciones del tramo (una sola rama).
        let t = |em: &mut Self, s: &str| em.tmp(s);
        let (room, ok1, room2, ok2, ok3, sroom, ok4, cm, ok5) = (
            t(self, "sproom"),
            t(self, "spok"),
            t(self, "sproom"),
            t(self, "spok"),
            t(self, "spok"),
            t(self, "spsroom"),
            t(self, "spok"),
            t(self, "spcm"),
            t(self, "spok"),
        );
        emit(b, format!("{room} = sub i64 {hi}, {iv}"));
        emit(b, format!("{ok1} = icmp ule i64 {c}, {room}"));
        emit(b, format!("{room2} = sub i64 {room}, {c}"));
        emit(b, format!("{ok2} = icmp ule i64 {m}, {room2}"));
        emit(b, format!("{ok3} = icmp ule i64 {p}, {}", src_sv.len));
        emit(b, format!("{sroom} = sub i64 {}, {p}", src_sv.len));
        emit(b, format!("{ok4} = icmp ule i64 {c}, {sroom}"));
        emit(b, format!("{cm} = add i64 {c}, {m}"));
        emit(b, format!("{ok5} = icmp ne i64 {cm}, 0"));
        let (ic, wrote, mz, dnz, dle, dok, ok6) = (
            t(self, "spic"),
            t(self, "spwr"),
            t(self, "spmz"),
            t(self, "spdnz"),
            t(self, "spdle"),
            t(self, "spdok"),
            t(self, "spok"),
        );
        emit(b, format!("{ic} = add i64 {iv}, {c}"));
        emit(b, format!("{wrote} = sub i64 {ic}, {lo}"));
        emit(b, format!("{mz} = icmp eq i64 {m}, 0"));
        emit(b, format!("{dnz} = icmp ne i64 {d}, 0"));
        emit(b, format!("{dle} = icmp ule i64 {d}, {wrote}"));
        emit(b, format!("{dok} = and i1 {dnz}, {dle}"));
        emit(b, format!("{ok6} = or i1 {mz}, {dok}"));
        let mut all = ok1.clone();
        for o in [&ok2, &ok3, &ok4, &ok5, &ok6] {
            let a = self.tmp("spall");
            emit(b, format!("{a} = and i1 {all}, {o}"));
            all = a;
        }
        self.trap_unless(b, &all);
        // Copia de `src`.
        self.decl(crate::MEMCPY.into());
        let (l_lit, l_litw, l_litl, l_litm, l_litd) =
            (format!("split{k}"), format!("splitw{k}"), format!("splitl{k}"), format!("splitm{k}"), format!("splitd{k}"));
        // Sin salto por `c == 0` (frecuente y al azar en LZ4: se predice mal): con 16
        // bytes de margen se copia un bloque aunque `c` sea 0, y lo copiado de más lo
        // sobrescriben las vueltas siguientes.
        let (dst, src, nb, r16, dr, sr, wa, wb, w) = (
            t(self, "spdst"),
            t(self, "spsrc"),
            t(self, "spnb"),
            t(self, "spr16"),
            t(self, "spdr"),
            t(self, "spsr"),
            t(self, "spwa"),
            t(self, "spwb"),
            t(self, "spw"),
        );
        emit(b, format!("{dst} = getelementptr inbounds {mt}, ptr {p_out}, i64 {iv}"));
        emit(b, format!("{src} = getelementptr inbounds {mt}, ptr {p_src}, i64 {p}"));
        let l_bd = format!("spbd{k}");
        if eb == 1 {
            // Tras validar el tramo, un solo salto decide ambas copias. Con m=0
            // la distancia no se ha validado y nunca debemos usarla.
            let shuffle = byte_shuffle().is_some();
            let width: usize = if shuffle { 48 } else { 32 };
            let fast = format!("spshort{k}");
            let (mm, fits) = (self.tmp("spmm"), self.tmp("spfits"));
            emit(b, format!("{mm} = sub i64 {m}, 1"));
            emit(b, format!("{fits} = icmp ult i64 {mm}, {width}"));
            let mut ok = fits;
            let distance = (!shuffle).then_some(("uge", &d, 16));
            let margins = [("uge", &sroom, 16), ("uge", &room, 16 + width)];
            for (pred, value, limit) in std::iter::once(("ule", &c, 16)).chain(distance).chain(margins) {
                let (test, both) = (self.tmp("sptest"), self.tmp("spboth"));
                emit(b, format!("{test} = icmp {pred} i64 {value}, {limit}"));
                emit(b, format!("{both} = and i1 {ok}, {test}"));
                ok = both;
            }
            emit(b, format!("br i1 {ok}, label %{fast}, label %{l_lit}"));
            block(b, &fast);
            let (lit, to) = (self.tmp("spv"), self.tmp("spbdst"));
            emit(b, format!("{lit} = load <16 x i8>, ptr {src}, align 1"));
            emit(b, format!("store <16 x i8> {lit}, ptr {dst}, align 1"));
            emit(b, format!("{to} = getelementptr inbounds i8, ptr {p_out}, i64 {ic}"));
            self.copy_blocks(b, &to, &d, shuffle, width);
            emit(b, format!("br label %{l_bd}"));
        } else {
            emit(b, format!("br label %{l_lit}"));
        }
        block(b, &l_lit);
        emit(b, format!("{nb} = mul nuw i64 {c}, {eb}"));
        // Basta reservar 15 bytes extra (16 si no hay literales). Si queda
        // menos margen, memcpy copia la longitud exacta sin redondear.
        emit(b, format!("{r16} = add nuw i64 {nb}, 16"));
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        emit(b, format!("{dr} = mul nuw i64 {room}, {eb}"));
        emit(b, format!("{sr} = mul nuw i64 {sroom}, {eb}"));
        emit(b, format!("{wa} = icmp ule i64 {r16}, {dr}"));
        emit(b, format!("{wb} = icmp ule i64 {r16}, {sr}"));
        emit(b, format!("{w} = and i1 {wa}, {wb}"));
        emit(b, format!("br i1 {w}, label %{l_litw}, label %{l_litm}"));
        // Primer bloque de 16 fuera del bucle: los tramos cortos no saltan.
        block(b, &l_litw);
        let (v0, more) = (t(self, "spv"), t(self, "spmore"));
        emit(b, format!("{v0} = load <16 x i8>, ptr {src}, align 1"));
        emit(b, format!("store <16 x i8> {v0}, ptr {dst}, align 1"));
        emit(b, format!("{more} = icmp ugt i64 {nb}, 16"));
        // Si hay más de 16 bytes, el margen de 16 ya comprobado garantiza
        // que cabe un segundo bloque. Evita llamar a memcpy para 17..32.
        let second = format!("split2_{k}");
        emit(b, format!("br i1 {more}, label %{second}, label %{l_litd}"));
        block(b, &second);
        let (p2, d2, v2, more2) = (t(self, "spps"), t(self, "sppd"), t(self, "spv"), t(self, "spmore"));
        emit(b, format!("{p2} = getelementptr inbounds i8, ptr {src}, i64 16"));
        emit(b, format!("{d2} = getelementptr inbounds i8, ptr {dst}, i64 16"));
        emit(b, format!("{v2} = load <16 x i8>, ptr {p2}, align 1"));
        emit(b, format!("store <16 x i8> {v2}, ptr {d2}, align 1"));
        emit(b, format!("{more2} = icmp ugt i64 {nb}, 32"));
        emit(b, format!("br i1 {more2}, label %{l_litl}, label %{l_litd}"));
        block(b, &l_litl);
        let (kk, kk1, ps, pd, v1, c2) = (t(self, "spk"), t(self, "spk"), t(self, "spps"), t(self, "sppd"), t(self, "spv"), t(self, "spc"));
        emit(b, format!("{kk} = phi i64 [ 32, %{second} ], [ {kk1}, %{l_litl} ]"));
        emit(b, format!("{ps} = getelementptr inbounds i8, ptr {src}, i64 {kk}"));
        emit(b, format!("{pd} = getelementptr inbounds i8, ptr {dst}, i64 {kk}"));
        emit(b, format!("{v1} = load <16 x i8>, ptr {ps}, align 1"));
        emit(b, format!("store <16 x i8> {v1}, ptr {pd}, align 1"));
        emit(b, format!("{kk1} = add nuw i64 {kk}, 16"));
        emit(b, format!("{c2} = icmp ult i64 {kk1}, {nb}"));
        emit(b, format!("br i1 {c2}, label %{l_litl}, label %{l_litd}"));
        block(b, &l_litm);
        emit(b, format!("call void @llvm.memcpy.p0.p0.i64(ptr align 1 {dst}, ptr align 1 {src}, i64 {nb}, i1 false)"));
        emit(b, format!("br label %{l_litd}"));
        block(b, &l_litd);
        // Copia de lo ya escrito.
        let (l_bk, l_b16, l_b8c, l_b8, l_b1) =
            (format!("spbk{k}"), format!("spb16_{k}"), format!("spb8c{k}"), format!("spb8_{k}"), format!("spb1_{k}"));
        emit(b, format!("br i1 {mz}, label %{l_bd}, label %{l_bk}"));
        block(b, &l_bk);
        let (bdst, bnb, db, broom, bdr, br16, d16, f16, w16) = (
            t(self, "spbdst"),
            t(self, "spbnb"),
            t(self, "spdb"),
            t(self, "spbroom"),
            t(self, "spbdr"),
            t(self, "spbr16"),
            t(self, "spd16"),
            t(self, "spf16"),
            t(self, "spw16"),
        );
        emit(b, format!("{bdst} = getelementptr inbounds {mt}, ptr {p_out}, i64 {ic}"));
        emit(b, format!("{bnb} = mul nuw i64 {m}, {eb}"));
        emit(b, format!("{db} = mul nuw i64 {d}, {eb}"));
        emit(b, format!("{broom} = sub i64 {hi}, {ic}"));
        emit(b, format!("{bdr} = mul nuw i64 {broom}, {eb}"));
        emit(b, format!("{br16} = add nuw i64 {bnb}, 15"));
        let rounded = self.tmp("spround16");
        let br32 = self.tmp("spbr32");
        emit(b, format!("{rounded} = and i64 {br16}, -16"));
        emit(b, format!("{br32} = call i64 @llvm.umax.i64(i64 {rounded}, i64 32)"));
        emit(b, format!("{d16} = icmp uge i64 {db}, 16"));
        emit(b, format!("{f16} = icmp ule i64 {br32}, {bdr}"));
        emit(b, format!("{w16} = and i1 {d16}, {f16}"));
        // Con 32 bytes de margen, dos bloques de 16 sin mirar la longitud (el segundo lee
        // lo que acaba de escribir el primero si la distancia es menor que 32).
        let l_b32 = format!("spb32_{k}");
        emit(b, format!("br i1 {w16}, label %{l_b32}, label %{l_b8c}"));
        block(b, &l_b32);
        self.copy_blocks(b, &bdst, &db, false, 32);
        let more = self.tmp("spmore");
        emit(b, format!("{more} = icmp ugt i64 {bnb}, 32"));
        emit(b, format!("br i1 {more}, label %{l_b16}, label %{l_bd}"));
        let regular = if eb == 1 { format!("spregular{k}") } else { l_b8c.clone() };
        // Bucle de copia de `w` bytes por vuelta desde `bdst - db`, hasta `bnb`.
        let chunk_loop = |em: &mut Self, b: &mut Body, label: &str, ty: &str, step: u64| {
            block(b, label);
            let (kk, kk1, ps, pd, v, c) = (em.tmp("spk"), em.tmp("spk"), em.tmp("spps"), em.tmp("sppd"), em.tmp("spv"), em.tmp("spc"));
            let off = em.tmp("spoff");
            let (from, start) = if step == 16 { (l_b32.clone(), 32) } else { (regular.clone(), 0) };
            emit(b, format!("{kk} = phi i64 [ {start}, %{from} ], [ {kk1}, %{label} ]"));
            emit(b, format!("{off} = sub i64 {kk}, {db}"));
            emit(b, format!("{ps} = getelementptr i8, ptr {bdst}, i64 {off}"));
            emit(b, format!("{pd} = getelementptr inbounds i8, ptr {bdst}, i64 {kk}"));
            emit(b, format!("{v} = load {ty}, ptr {ps}, align 1"));
            emit(b, format!("store {ty} {v}, ptr {pd}, align 1"));
            emit(b, format!("{kk1} = add nuw i64 {kk}, {step}"));
            emit(b, format!("{c} = icmp ult i64 {kk1}, {bnb}"));
            emit(b, format!("br i1 {c}, label %{label}, label %{l_bd}"));
        };
        chunk_loop(self, b, &l_b16, "<16 x i8>", 16);
        block(b, &l_b8c);
        if eb == 1 {
            // Con 16..31 bytes disponibles puede caber un vector aunque
            // no quepan dos. La distancia evita leer el sufijo sin definir.
            let single = self.lbl("spsingle");
            let tail = self.lbl("sptail");
            let (fits, once) = (self.tmp("spspace"), self.tmp("sponce"));
            emit(b, format!("{fits} = icmp ule i64 {rounded}, {bdr}"));
            emit(b, format!("{once} = and i1 {fits}, {d16}"));
            emit(b, format!("br i1 {once}, label %{single}, label %{tail}"));
            block(b, &single);
            self.copy_blocks(b, &bdst, &db, false, 16);
            emit(b, format!("br label %{l_bd}"));
            block(b, &tail);
            // Si el redondeo rebasa el segmento, terminar con un vector
            // anclado al final del tramo. d >= 16 permite solapamiento.
            let exact = self.lbl("spexact");
            let other = self.lbl("spother");
            let (enough, wide) = (self.tmp("splen16"), self.tmp("spexactok"));
            emit(b, format!("{enough} = icmp uge i64 {bnb}, 16"));
            emit(b, format!("{wide} = and i1 {enough}, {d16}"));
            emit(b, format!("br i1 {wide}, label %{exact}, label %{other}"));
            block(b, &exact);
            self.decl(EXACT_BACK_COPY.into());
            emit(b, format!("call void @osir.span.exact(ptr {bdst}, i64 {db}, i64 {bnb})"));
            emit(b, format!("br label %{l_bd}"));
            block(b, &other);
            // Una copia larga con periodo corto depende de la escritura anterior.
            // Duplicamos el prefijo para 256 bytes o más y distancias 2..127.
            // Para un solo byte ya está memset.
            self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
            self.decl(REPEAT_PREFIX.into());
            let grow = format!("spgrow{k}");
            let (dm, near, long, use_grow) = (self.tmp("spdm"), self.tmp("spnear"), self.tmp("splong"), self.tmp("spgrowok"));
            emit(b, format!("{dm} = sub i64 {db}, 2"));
            emit(b, format!("{near} = icmp ult i64 {dm}, 126"));
            emit(b, format!("{long} = icmp uge i64 {bnb}, 256"));
            emit(b, format!("{use_grow} = and i1 {near}, {long}"));
            emit(b, format!("br i1 {use_grow}, label %{grow}, label %{regular}"));
            block(b, &grow);
            emit(b, format!("call void @osir.repeat.prefix(ptr {bdst}, i64 {db}, i64 {bnb})"));
            emit(b, format!("br label %{l_bd}"));
            block(b, &regular);
        }
        let (br8a, br8, d8, f8, w8) = (t(self, "spbr"), t(self, "spbr8"), t(self, "spd8"), t(self, "spf8"), t(self, "spw8"));
        emit(b, format!("{br8a} = add nuw i64 {bnb}, 7"));
        emit(b, format!("{br8} = and i64 {br8a}, -8"));
        emit(b, format!("{d8} = icmp uge i64 {db}, 8"));
        emit(b, format!("{f8} = icmp ule i64 {br8}, {bdr}"));
        emit(b, format!("{w8} = and i1 {d8}, {f8}"));
        let slow = if eb == 1 { format!("spslow{k}") } else { l_b1.clone() };
        emit(b, format!("br i1 {w8}, label %{l_b8}, label %{slow}"));
        chunk_loop(self, b, &l_b8, "i64", 8);
        if eb == 1 {
            // A distancia de un byte cada lectura repite el último byte escrito.
            // Las guardas ya garantizan m > 0 y al menos un byte en este segmento.
            let fill = format!("spfill{k}");
            block(b, &slow);
            let (repeat, prev, byte) = (t(self, "sprepeat"), t(self, "spprev"), t(self, "spbyte"));
            emit(b, format!("{repeat} = icmp eq i64 {db}, 1"));
            emit(b, format!("br i1 {repeat}, label %{fill}, label %{l_b1}"));
            block(b, &fill);
            emit(b, format!("{prev} = getelementptr inbounds i8, ptr {bdst}, i64 -1"));
            emit(b, format!("{byte} = load i8, ptr {prev}, align 1"));
            self.decl("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
            emit(b, format!("call void @llvm.memset.p0.i64(ptr align 1 {bdst}, i8 {byte}, i64 {bnb}, i1 false)"));
            emit(b, format!("br label %{l_bd}"));
        }
        // Byte a byte (distancia corta o al final del segmento): en orden.
        let scalar_from = if eb == 1 { &slow } else { &l_b8c };
        block(b, &l_b1);
        let (kk, kk1, ps, pd, v, c3) = (t(self, "spk"), t(self, "spk"), t(self, "spps"), t(self, "sppd"), t(self, "spv"), t(self, "spc"));
        let off = self.tmp("spoff");
        emit(b, format!("{kk} = phi i64 [ 0, %{scalar_from} ], [ {kk1}, %{l_b1} ]"));
        emit(b, format!("{off} = sub i64 {kk}, {db}"));
        emit(b, format!("{ps} = getelementptr i8, ptr {bdst}, i64 {off}"));
        emit(b, format!("{pd} = getelementptr inbounds i8, ptr {bdst}, i64 {kk}"));
        emit(b, format!("{v} = load i8, ptr {ps}, align 1"));
        emit(b, format!("store i8 {v}, ptr {pd}, align 1"));
        emit(b, format!("{kk1} = add nuw i64 {kk}, 1"));
        emit(b, format!("{c3} = icmp ult i64 {kk1}, {bnb}"));
        emit(b, format!("br i1 {c3}, label %{l_b1}, label %{l_bd}"));
        block(b, &l_bd);
        let slow_next = if bounds.is_some() { self.tmp("spslow") } else { iv_next.clone() };
        emit(b, format!("{slow_next} = add nuw i64 {iv}, {cm}"));
        emit(b, format!("br label %{l_latch}"));
        block(b, &l_latch);
        if bounds.is_some() {
            emit(b, format!("{iv_next} = phi i64 [ {slow_next}, %{l_bd} ], [ %packed{k}.next, %packed{k}.copy ]"));
        }
        // Siguientes acumuladores: el `phi` de cabecera los nombró con un hueco.
        for ((_, slot, _), v) in phis.iter().zip(&vals[4..]) {
            let V::S(n, _) = v else { return Err(self.err("span loop accumulator must be a scalar")) };
            if bounds.is_some() {
                emit(b, format!("{slot} = phi i64 [ {n}, %{l_bd} ], [ %packed{k}.ip, %packed{k}.copy ]"));
            } else {
                b.out = b.out.replace(&format!("{slot},"), &format!("{n},"));
            }
        }
        emit(b, format!("br label %{l_head}"));
        block(b, &l_done);
        b.pending.retain(|(_, _, r)| *r != lp.body);
        let mut res: Vec<V> = phis.into_iter().map(|(phi, _, t)| V::S(phi, t)).collect();
        let first = if lp.acc_var.is_some() && !res.is_empty() { Some(res.remove(0)) } else { None };
        self.loop_extra = res;
        Ok(first)
    }

    /// Genera el bucle dos veces y elige en tiempo de ejecución según el tamaño de la
    /// salida: si supera `NT_MIN_BYTES_*`, la versión con almacenamientos no temporales
    /// (la salida no cabe en caché y escribirla sin traer antes sus líneas ahorra un
    /// cuarto del tráfico en `evaluate_orders`); si no, la normal, que deja `out` en
    /// caché para quien lo lea después. El resultado es idéntico en ambas: solo cambia
    /// la pista de caché del `store`. LLVM no puede hacerlo solo (fusiona los dos
    /// `store` y pierde la pista), así que la versión la elige OSIR.
    #[allow(clippy::too_many_arguments)]
    fn gen_slice_loop_versioned(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        lo: Option<&str>,
        hi: Option<&str>,
        init_override: Option<String>,
        guard: GuardArg<'_>,
    ) -> LResult<LoopOut> {
        let out_sv = self.slice_of(b, &lp.out_slice)?;
        let elem_bytes = mem_ty(&out_sv.elem).map(mem_bytes).unwrap_or(0);
        // En x86-64 LLVM no vectoriza las escrituras no temporales, y solo hay instrucción para 4
        // y 8 bytes. Lo que no puede ir por bloques las usa de una en una con varios hilos, que
        // llenan la memoria igual (en `evaluate_orders`, 1,45× con tres en Zen 2). Con un hilo
        // pierde más por no vectorizar (1,15×).
        let blocks = crate::arch::is_x86_64() && elem_bytes != 0 && self.streams_in_blocks(b, lp, &guard, &out_sv);
        let one_by_one = self.plan.cpu_threads > 1 && matches!(elem_bytes, 4 | 8);
        let chain = self.chain_ways(b, lp, &guard)?;
        if elem_bytes == 0 || crate::arch::is_x86_64() && !blocks && !one_by_one {
            if chain != 0 {
                return self.gen_wide_first(b, lp, lo, hi, (chain, 1), false);
            }
            self.nt = Some(false);
            let r = self.gen_slice_loop_g(b, lp, lo, hi, init_override, guard);
            self.nt = None;
            return r;
        }
        if blocks && self.packs_loop(b, lp, &out_sv) {
            // Un bucle que estrecha con instrucciones propias no cabe en un bloque, y tarda
            // más en calcular que en escribir: se queda solo.
            let (at, allocas, cur) = (b.out.len(), b.entry_allocas.len(), b.cur.clone());
            let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
            let packed = self.packed_loops;
            self.nt = Some(false);
            let r = self.gen_slice_loop_g(b, lp, lo, hi, init_override.clone(), guard.clone());
            self.nt = None;
            let r = r?;
            if self.packed_loops != packed {
                return Ok(r);
            }
            b.out.truncate(at);
            b.entry_allocas.truncate(allocas);
            b.cur = cur;
            (b.vals, b.proven, b.pending, b.len_of) = snap;
        }
        let free = blocks && self.plan.cpu_schedule.is_none();
        let wide = match if free { self.approx_ways(lp.body) } else { 0 } {
            0 if chain != 0 => Some((chain, 1)),
            0 => None,
            ways => Some((ways, 4)),
        };
        let records = free && wide.is_none() && self.reads_records(b, lp);
        let min_bytes = if self.plan.cpu_threads > 1 {
            NT_MIN_BYTES_MT
        } else {
            NT_MIN_BYTES_1T
        };
        let relaxed_acc =
            matches!(&lp.acc_ty, Some(TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. }));
        let from_table = self.plan.runtime_table && !relaxed_acc && !self.region_relaxed_float(lp.body);
        if !from_table && let Expr::Var(out) = &lp.out_slice {
            // Si el rango declarado (`hint.volume`) de la longitud de la salida cae entero
            // a un lado del umbral, solo hace falta una versión (docs/07 §5.38). Con otra
            // longitud el resultado es el mismo, solo cambia la pista de caché.
            let c = min_bytes / elem_bytes;
            let only = osir_plan::length_range(self.module, self.func, out).and_then(|(_, v)| {
                if v.hi < c {
                    Some(false)
                } else if v.lo >= c {
                    Some(true)
                } else {
                    None
                }
            });
            self.nt_sites.push(NonTemporal { out: out.clone(), min_elems: Some(c), only });
            if let Some(nt) = only {
                if nt && blocks {
                    return self.gen_stream_blocks(b, lp, lo, hi);
                }
                if let Some(wide) = wide {
                    return self.gen_wide_first(b, lp, lo, hi, wide, nt);
                }
                if records && let Some(r) = self.gen_columns(b, lp, lo, hi)? {
                    return Ok(r);
                }
                self.nt = Some(nt);
                let r = self.gen_slice_loop_g(b, lp, lo, hi, init_override, guard);
                self.nt = None;
                return r;
            }
        }
        let k = self.id();
        let (l_nt, l_t, l_join) = (format!("ntv{k}"), format!("tv{k}"), format!("vjoin{k}"));
        let big = self.tmp("big");
        let thr = if from_table {
            let t = self.table_value(b, TableKind::NtMinBytes, min_bytes);
            let q = self.tmp("ntmin");
            emit(b, format!("{q} = udiv i64 {t}, {elem_bytes}"));
            q
        } else {
            (min_bytes / elem_bytes).to_string()
        };
        emit(b, format!("{big} = icmp uge i64 {}, {thr}", out_sv.len));
        emit(b, format!("br i1 {big}, label %{l_nt}, label %{l_t}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        let mut arms = Vec::new();
        for (label, nt) in [(&l_nt, true), (&l_t, false)] {
            (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
            block(b, label);
            let r = if nt && blocks {
                self.gen_stream_blocks(b, lp, lo, hi)
            } else if let Some(wide) = wide {
                self.gen_wide_first(b, lp, lo, hi, wide, nt)
            } else if records && let Some(r) = self.gen_columns(b, lp, lo, hi)? {
                Ok(r)
            } else {
                self.nt = Some(nt);
                let r = self.gen_slice_loop_g(b, lp, lo, hi, init_override.clone(), guard.clone());
                self.nt = None;
                r
            };
            let r = r?;
            arms.push((r, b.cur.clone()));
            emit(b, format!("br label %{l_join}"));
        }
        block(b, &l_join);
        self.join_versions(b, arms)
    }

    /// Bucle de filas sin comprobaciones de límites dentro: se ejecuta sobre
    /// `lo..e` con `e = min(hi, max(lo, first_bad))` (todas esas filas pasan sus
    /// comprobaciones, ver [`Em::row_hoist_check`]) y, si `e < hi`, se atrapa: la fila
    /// `e` es la primera que atraparía en la versión con comprobaciones por fila, que
    /// habría escrito exactamente las filas `lo..e` antes. Sin copia del bucle con
    /// comprobaciones (una copia hermana impide a LLVM especializar el bucle rápido
    /// para filas cortas: 2,7× más lento con filas de 4 elementos, ver docs/07 §5.8).
    #[allow(clippy::too_many_arguments)]
    fn gen_rows_upto(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        (l, h): (&str, &str),
        lo: Option<&str>,
        init_override: Option<String>,
        guard: GuardArg<'_>,
        first_bad: &str,
        keys: Vec<(String, String)>,
        no_wrap: Vec<NodeId>,
    ) -> LResult<LoopOut> {
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        let m = self.tmp("rfrom");
        let e = self.tmp("rupto");
        emit(b, format!("{m} = call i64 @llvm.umax.i64(i64 {l}, i64 {first_bad})"));
        emit(b, format!("{e} = call i64 @llvm.umin.i64(i64 {h}, i64 {m})"));
        let added: Vec<_> = keys.into_iter().filter(|key| b.rows_ok.insert(key.clone())).collect();
        let added_nw: Vec<NodeId> = no_wrap.into_iter().filter(|n| b.no_wrap.insert(*n)).collect();
        self.rows = Some(true);
        let r = self.gen_slice_loop_g(b, lp, lo, Some(&e), init_override, guard);
        self.rows = None;
        for key in &added {
            b.rows_ok.remove(key);
        }
        for n in &added_nw {
            b.no_wrap.remove(n);
        }
        let r = r?;
        let all = self.tmp("rall");
        emit(b, format!("{all} = icmp eq i64 {e}, {h}"));
        self.trap_unless(b, &all);
        Ok(r)
    }

    /// Une los resultados de dos versiones de un bucle con `phi`.
    fn join_versions(
        &mut self,
        b: &mut Body,
        arms: Vec<(LoopOut, String)>,
    ) -> LResult<LoopOut> {
        let Ok([((v1, g1), e1), ((v2, g2), e2)]) = <[_; 2]>::try_from(arms) else {
            return Err(self.err("loop versioning expects exactly two versions"));
        };
        let v = match (v1, v2) {
            (Some(V::S(x, t)), Some(V::S(y, _))) => {
                let lt = self.lty(&t)?;
                let r = self.tmp("vv");
                emit(b, format!("{r} = phi {lt} [ {x}, %{e1} ], [ {y}, %{e2} ]"));
                Some(V::S(r, t))
            }
            (None, None) => None,
            _ => return Err(self.err("loop versions disagree on their result")),
        };
        let g = match (g1, g2) {
            (Some(x), Some(y)) => {
                let r = self.tmp("vg");
                emit(b, format!("{r} = phi i1 [ {x}, %{e1} ], [ {y}, %{e2} ]"));
                Some(r)
            }
            _ => None,
        };
        Ok((v, g))
    }

    /// Comprobación de límites de filas izada fuera del bucle de filas `idx_var`.
    ///
    /// Patrón (matriz por filas): en el cuerpo, `%B = u64.mul(idx_var, S)` con `S`
    /// invariante, y un `fold 0..K` (con `K` invariante) que lee `s[%B + k]` o `t[k]`.
    /// Cada fila `i` comprobaba antes de su `fold` (si `K > 0`) `B <= len(s) &&
    /// K <= len(s) - B` (o `K <= len(t)`). Devuelve la primera fila que falla, en forma
    /// cerrada: `(len - K) / S + 1` (0 si `K > len`; ninguna si `K = 0`, o si `S = 0` y
    /// `K <= len`), el mínimo sobre todas las lecturas, junto con las claves que cubre y
    /// los nodos `B = i*S`, `B + k` que en las filas anteriores no desbordan (`nuw`).
    ///
    /// Es exacto: las filas `i < f` tienen `i*S + K <= len` sin desbordar y pasan; la
    /// fila `f` no desborda (`f*S <= len - K + S < 2^64` porque `len < 2^63`, o `f = 1`
    /// si `S >= 2^63`) y falla, y las siguientes que no desbordan también. Solo si un
    /// rango de hilo `lo..hi` empieza después de que `i*S` desborde (`lo*S >= 2^64`) sus
    /// filas, con base `wrap`, podrían no fallar; pero entonces la fila `f < lo` atrapa en
    /// el hilo que la tiene, así que el programa atrapa igual, y qué hilos llegan a
    /// escribir su rango antes de una trampa ya no está especificado con hilos.
    fn row_hoist_check(
        &mut self,
        b: &mut Body,
        body: RegionId,
        idx_var: &str,
    ) -> LResult<Option<RowHoist>> {
        // Las filas con efectos (llamadas) podrían hacer algo observable antes de su
        // `fold`; tampoco se tocan bucles que no sean de un solo nivel de filas.
        if self.region_has_call(body) {
            return Ok(None);
        }
        let reg = self.module.region(body).clone();
        let mut defs: HashMap<String, NodeKind> = HashMap::new();
        let mut def_id: HashMap<String, NodeId> = HashMap::new();
        for &nid in &reg.nodes {
            let n = self.module.node(nid);
            for bnd in &n.bindings {
                defs.insert(bnd.clone(), n.kind.clone());
                def_id.insert(bnd.clone(), nid);
            }
        }
        let u64_reg = |b: &Body, v: &str| match b.vals.get(v) {
            Some(V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })) => Some(r.clone()),
            _ => None,
        };
        // Bases de fila `%B = u64.mul(idx_var, S)`.
        let mut bases: HashMap<String, String> = HashMap::new();
        for (name, kind) in &defs {
            let NodeKind::PrimOp { name: op, args, .. } = kind else { continue };
            if op != "u64.mul" {
                continue;
            }
            let [Expr::Var(p), Expr::Var(q)] = args.as_slice() else { continue };
            let other = if p == idx_var {
                q
            } else if q == idx_var {
                p
            } else {
                continue;
            };
            if other == idx_var || defs.contains_key(other) {
                continue;
            }
            if let Some(sreg) = u64_reg(b, other) {
                bases.insert(name.clone(), sreg);
            }
        }
        let mut checks: Vec<String> = Vec::new();
        let mut keys: Vec<(String, String)> = Vec::new();
        let mut no_wrap: Vec<NodeId> = Vec::new();
        for &nid in &reg.nodes {
            let NodeKind::Fold { start, end, idx_var: k, body: fb, .. } = &self.module.node(nid).kind else {
                continue;
            };
            if !matches!(start, Expr::Lit(Literal::UInt(0), _)) {
                continue;
            }
            let Expr::Var(ev) = end else { continue };
            if defs.contains_key(ev) {
                continue;
            }
            let Some(kreg) = u64_reg(b, ev) else { continue };
            let freg = self.module.region(*fb);
            let mut fdefs: HashMap<String, NodeKind> = HashMap::new();
            let mut fdef_id: HashMap<String, NodeId> = HashMap::new();
            let mut pairs: Vec<(String, String)> = Vec::new();
            for &fid in &freg.nodes {
                let n = self.module.node(fid);
                for bnd in &n.bindings {
                    fdefs.insert(bnd.clone(), n.kind.clone());
                    fdef_id.insert(bnd.clone(), fid);
                }
                if !matches!(n.kind, NodeKind::Contract { .. }) {
                    for_each_expr_in_kind(&n.kind, &mut |e| index_pairs(e, &mut pairs));
                }
            }
            for e in terminator_exprs(&freg.term) {
                index_pairs(e, &mut pairs);
            }
            let k = k.clone();
            for (sname, x) in pairs {
                let Some(V::Slice(sv)) = b.vals.get(&sname).cloned() else { continue };
                let (key, base_s) = if x == k {
                    ((sname.clone(), format!("iv<{kreg}")), None)
                } else {
                    let Some(NodeKind::PrimOp { name, sem, args }) = fdefs.get(&x) else { continue };
                    if name != "u64.add"
                        || !matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
                    {
                        continue;
                    }
                    let [Expr::Var(p), Expr::Var(q)] = args.as_slice() else { continue };
                    let bvar = if *p == k {
                        q
                    } else if *q == k {
                        p
                    } else {
                        continue;
                    };
                    let Some(sreg) = bases.get(bvar) else { continue };
                    // Con la comprobación hecha, `B = i*S` y `B + k` (k < K) no desbordan.
                    no_wrap.extend(def_id.get(bvar).copied());
                    no_wrap.extend(fdef_id.get(&x).copied());
                    ((sname.clone(), format!("off {bvar}<{kreg}")), Some(sreg.clone()))
                };
                if keys.contains(&key) {
                    continue;
                }
                let max = u64::MAX;
                let kz = self.tmp("rkz");
                let kgt = self.tmp("rkgt");
                emit(b, format!("{kz} = icmp eq i64 {kreg}, 0"));
                emit(b, format!("{kgt} = icmp ugt i64 {kreg}, {}", sv.len));
                let f_ok = match base_s {
                    // Lectura `t[k]`: falla toda fila o ninguna.
                    None => max.to_string(),
                    Some(sreg) => {
                        let sz = self.tmp("rsz");
                        let sd = self.tmp("rsd");
                        let rem = self.tmp("rrem");
                        let q = self.tmp("rq");
                        let f1 = self.tmp("rf");
                        let f2 = self.tmp("rf");
                        emit(b, format!("{sz} = icmp eq i64 {sreg}, 0"));
                        emit(b, format!("{sd} = select i1 {sz}, i64 1, i64 {sreg}"));
                        emit(b, format!("{rem} = sub i64 {}, {kreg}", sv.len));
                        emit(b, format!("{q} = udiv i64 {rem}, {sd}"));
                        emit(b, format!("{f1} = add i64 {q}, 1"));
                        emit(b, format!("{f2} = select i1 {sz}, i64 {max}, i64 {f1}"));
                        f2
                    }
                };
                let f3 = self.tmp("rf");
                let fine = self.tmp("rf");
                emit(b, format!("{f3} = select i1 {kgt}, i64 0, i64 {f_ok}"));
                emit(b, format!("{fine} = select i1 {kz}, i64 {max}, i64 {f3}"));
                checks.push(fine);
                keys.push(key);
            }
        }
        if keys.is_empty() {
            return Ok(None);
        }
        let mut first = checks[0].clone();
        for c in &checks[1..] {
            self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
            let r = self.tmp("rf");
            emit(b, format!("{r} = call i64 @llvm.umin.i64(i64 {first}, i64 {c})"));
            first = r;
        }
        Ok(Some((first, keys, no_wrap)))
    }

    /// ¿Hay llamadas (a OSIR o externas) en la región o sus subregiones?
    fn region_has_call(&self, rid: RegionId) -> bool {
        self.module.region(rid).nodes.iter().any(|&nid| {
            let k = &self.module.node(nid).kind;
            matches!(k, NodeKind::Call { .. } | NodeKind::ForeignCall { .. } | NodeKind::Io { .. })
                || child_regions(k).into_iter().any(|r| self.region_has_call(r))
        })
    }

    /// Cuerpo de bucle que solo transmite datos: sin bucles internos, llamadas ni
    /// efectos (aritmética, `select`, conversiones y lecturas). Es donde la escritura
    /// de la salida pesa en el tráfico de memoria.
    fn region_is_streaming(&self, rid: RegionId) -> bool {
        let reg = self.module.region(rid);
        reg.nodes.iter().all(|&nid| match &self.module.node(nid).kind {
            NodeKind::Const { .. }
            | NodeKind::SliceLen { .. }
            | NodeKind::FieldGet { .. }
            | NodeKind::PrimOp { .. }
            | NodeKind::Cast { .. } => true,
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => self.region_is_streaming(*then_region) && self.region_is_streaming(*else_region),
            _ => false,
        })
    }

    /// Comprobaciones de límites izables de una guarda `forall v: P(v)` si todas sus
    /// lecturas indexadas son `s[v]` (entonces se puede evaluar sin salida temprana).
    fn eager_guard_hoists(&self, b: &Body, var: &str, body: &BoolExpr) -> Option<Vec<(Rc<SliceV>, Hoist)>> {
        let mut uncond = Vec::new();
        uncond_index_pairs(body, &mut uncond);
        let mut hoists: Vec<(Rc<SliceV>, Hoist)> = Vec::new();
        let mut hoisted: HashSet<String> = HashSet::new();
        for (s, x) in &uncond {
            if x == var
                && let Some(V::Slice(sv)) = b.vals.get(s)
                && hoisted.insert(s.clone())
            {
                hoists.push((sv.clone(), Hoist::Iv));
            }
        }
        let mut all = Vec::new();
        all_index_exprs(body, &mut all);
        let eager = all
            .iter()
            .all(|(s, x)| matches!((s, x), (Some(s), Some(x)) if x == var && hoisted.contains(s)));
        eager.then_some(hoists)
    }

    #[allow(clippy::too_many_arguments)]
    fn gen_fold(
        &mut self,
        b: &mut Body,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        start: &Expr,
        end: &Expr,
        init: &Expr,
        idx_var: &str,
        body: RegionId,
    ) -> LResult<V> {
        let (e, ety) = self.eval_scalar(b, end, Some(&TypeExpr::u64_wrap()))?;
        let (s, sty) = self.eval_scalar(b, start, Some(&ety))?;
        let TypeExpr::Int { signed, width, .. } = ety.clone() else {
            return Err(self.err("`fold` range bounds must be integers"));
        };
        if self.lty(&sty)? != self.lty(&ety)? {
            return Err(self.err("`fold` range bounds differ in type"));
        }
        let ity = int_lty(width);
        let (init_r, _) = self.eval_scalar(b, init, Some(acc_ty))?;
        let acc_lt = self.lty(acc_ty)?;
        let hoists = if !signed && width == IntWidth::W64 {
            self.hoist_candidates(b, body, idx_var, &s, false)
        } else {
            vec![]
        };
        if self.plan.auto_gemm && self.plan.target == TargetDevice::Cpu && self.plan.cpu_schedule.is_none()
            && b.spec.is_none()
            && op == ReduceOp::Add && s == "0" && e == "32"
            && matches!(acc_ty, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { .. } })
            && let Some(sum) = self.try_nibble_fold(b, body, &hoists, &init_r)
        {
            self.chosen.push(Strategy::GroupDot);
            return Ok(V::S(sum, acc_ty.clone()));
        }
        if let (Some((cv, kmax)), Expr::Var(v)) = (&self.size_chain, end)
            && v == cv
            && s == "0"
            && !signed
            && width == IntWidth::W64
        {
            let kmax = *kmax;
            return self.gen_fold_chain(b, op, acc_ty, &e, &ety, kmax, &init_r, idx_var, body, &hoists);
        }
        let turns = e.parse::<u64>().ok().zip(s.parse().ok()).and_then(|(e, s)| e.checked_sub(s));
        if !signed && width == IntWidth::W64
            && let Some(d) = self.byte_dot_of(b, op, acc_ty, turns, body, idx_var, &hoists)
        {
            let r = self.gen_byte_dot(b, &d, (&s, &e, &init_r), &hoists, body)?;
            return Ok(V::S(r, acc_ty.clone()));
        }
        if !signed && width == IntWidth::W64 && s == "0"
            && let Some(d) = self.byte_float_of(b, (op, acc_ty), (init, turns), body, idx_var, &hoists)
        {
            let r = self.gen_byte_float(b, &d, acc_ty, &hoists, body)?;
            return Ok(V::S(r, acc_ty.clone()));
        }
        if !signed && width == IntWidth::W64 && s == "0" && !b.plain_folds.contains(&body)
            && let Some(w) = self.wide_bytes_of(b, (op, acc_ty), &e, body, idx_var, &hoists)
        {
            return self.gen_wide_bytes(b, &w, (op, acc_ty), (start, end, init), (&e, &init_r), idx_var, &hoists, body);
        }
        if b.gates.is_empty()
            && !b.ungated.contains(&body)
            && b.spec.is_none()
            && b.defer.is_none()
            // Dos copias serían dos precargas: con `prefetch`, el recorrido ya lo eligió el autor.
            && !self.module.region(self.func.body).hints.iter().any(|h| matches!(h, Hint::Prefetch { .. }))
            && let Some((gates, fits)) = self.gated_reads(b, body)
        {
            // Dos copias: si caben las ventanas y si no.
            let k = self.id();
            let (l_in, l_out, l_join) = (format!("gtin{k}"), format!("gtout{k}"), format!("gtjoin{k}"));
            emit(b, format!("br i1 {fits}, label %{l_in}, label %{l_out}, !prof !{{!\"branch_weights\", i32 1000, i32 1}}"));
            let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
            let mut arms = Vec::new();
            for (label, gates) in [(&l_in, gates), (&l_out, HashMap::new())] {
                (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
                block(b, label);
                let checked = gates.is_empty();
                if checked {
                    b.ungated.insert(body);
                }
                b.gates = gates;
                let v = self.gen_fold(b, op, acc_ty, start, end, init, idx_var, body);
                b.gates.clear();
                if checked {
                    b.ungated.remove(&body);
                }
                let V::S(v, _) = v? else { return Err(self.err("`fold` yields a scalar")) };
                arms.push(format!("[ {v}, %{} ]", b.cur));
                emit(b, format!("br label %{l_join}"));
            }
            (b.vals, b.proven, b.pending, b.len_of) = snap;
            block(b, &l_join);
            let v = self.tmp("gtv");
            emit(b, format!("{v} = phi {acc_lt} {}", arms.join(", ")));
            return Ok(V::S(v, acc_ty.clone()));
        }
        let mut hoists = hoists;
        if s == "0" && !signed && width == IntWidth::W64 && b.spec.is_none()
            && let Some(n) = turns
        {
            hoists.extend(self.step_hoists(b, body, idx_var, n, &hoists));
        }
        let windows = b.rows_ok.clone();
        // staged_first recorre 0..end con i64 y reserva end-start posiciones.
        // Un inicio distinto de cero desbordaría el temporal.
        let stage_len = turns.filter(|_| s == "0" && !signed && width == IntWidth::W64);
        let staged = match self.staged_fold(b, (op, acc_ty), stage_len, body, idx_var, &hoists) {
            Some(st) => {
                let slots = self.staged_first(b, &st, (&e, turns.unwrap_or(0)), idx_var, body, &hoists)?;
                self.chosen.push(Strategy::Staged);
                Some((st, slots))
            }
            None => None,
        };
        if staged.is_none() && !signed && width == IntWidth::W64 && let Some(ways) = self.sums_in_ways(b, (op, acc_ty), turns, body, idx_var, &hoists) {
            let sum = self.gen_ways(b, &ways, (op, acc_ty), (&s, &e), &init_r, idx_var, body, &hoists)?;
            b.rows_ok = windows;
            return Ok(V::S(sum, acc_ty.clone()));
        }
        let keyed = self.use_max_key(op, acc_ty, turns);
        let split = branchless::splits_extremes(op, acc_ty);
        if staged.is_none() && !keyed && !split && !signed && width == IntWidth::W64 && let Some(when) = self.many_copies(b, (op, acc_ty), turns, body, idx_var, &hoists) {
            let sum = self.gen_copies(b, when, (op, acc_ty), (&s, &e), &init_r, idx_var, body, &hoists)?;
            b.rows_ok = windows;
            return Ok(V::S(sum, acc_ty.clone()));
        }
        let terms = staged.as_ref().and_then(|(st, slots)| st.scaled_terms(acc_ty).then(|| &slots[0]));
        let mask = self.bit_mask_of(b, (op, acc_ty), stage_len, body, idx_var).map(|m| {
            let slot = self.tmp("bits");
            let _ = writeln!(b.entry_allocas, "  {slot} = alloca [{} x i8], align 16", turns.unwrap_or(0));
            (m, slot)
        });
        let inits = if terms.is_some() || mask.is_some() {
            vec![]
        } else if keyed {
            vec![(self.maximum_key(b, &init_r), "i32")]
        } else if split {
            self.extremes_init(b, acc_lt, &init_r).to_vec()
        } else {
            vec![(init_r.clone(), acc_lt)]
        };
        let mut f = self.loop_begin(b, &s, &e, ity, signed, &inits, &hoists, body);
        if matches!(acc_ty, TypeExpr::Float {sem: FloatSem::Reassoc {..}, ..}) {
            f.vector_width = self.plan.cpu_schedule.map_or(0, |s| s.width);
            f.interleave = self.plan.cpu_schedule.map_or(0, |s| s.interleave);
        }
        let reorders = matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. }, .. });
        f.vector_first = reorders && op == ReduceOp::Add && (staged.is_some() || turns.is_some_and(|n| VECTOR_FIRST.contains(&n)) && self.region_is_streaming(body));
        b.vals
            .insert(idx_var.to_string(), V::S(f.iv.clone(), ety.clone()));
        if let Some((st, slots)) = &staged {
            self.staged_load(b, st, slots, &f.iv);
        }
        b.depth += 1;
        let head = b.cur.clone();
        let vals = self.gen_region(b, body);
        if staged.is_some() {
            b.fixed.clear();
        }
        // Con saltos dentro LLVM no lo puede vectorizar: que lo desenrolle como siempre.
        f.vector_first &= b.cur == head;
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        b.depth -= 1;
        let [V::S(c, _)] = vals.as_slice() else {
            return Err(self.err("`fold` body must yield exactly one scalar"));
        };
        let res = if let Some(slot) = terms {
            // Cada vuelta ya ha leído su entero. Solo se sobrescribe esa
            // posición, y la reducción final no lleva la marca reassoc.
            let p = self.tmp("term");
            emit(b, format!("{p} = getelementptr inbounds float, ptr {slot}, i64 {}", f.iv));
            emit(b, format!("store float {c}, ptr {p}, align 4"));
            self.loop_end(b, f, &[]);
            let vt = format!("<{e} x float>");
            let reduce = format!("@llvm.vector.reduce.fadd.v{e}f32");
            self.decl(format!("declare float {reduce}(float, {vt})"));
            let v = self.tmp("terms");
            let sum = self.tmp("sum");
            emit(b, format!("{v} = load {vt}, ptr {slot}, align 32"));
            emit(b, format!("{sum} = call float {reduce}(float {init_r}, {vt} {v})"));
            sum
        } else if let Some((m, slot)) = &mask {
            self.bit_mask_step(b, m, slot, &f.iv)?;
            self.loop_end(b, f, &[]);
            self.bit_mask_end(b, m, slot, acc_lt, &init_r)
        } else if keyed {
            let key = self.maximum_key(b, c);
            let next = self.tmp("max_rank");
            let phi = &f.accs[0].0;
            self.decl("declare i32 @llvm.smax.i32(i32, i32)".into());
            emit(b, format!("{next} = call i32 @llvm.smax.i32(i32 {phi}, i32 {key})"));
            let ends = self.loop_end(b, f, &[next]);
            self.maximum_value(b, &ends[0])
        } else if split {
            let phi = f.accs[0].0.clone();
            let (n, z) = (f.accs[1].0.clone(), f.accs[2].0.clone());
            let nexts = self.extremes_next(b, op == ReduceOp::Min, acc_lt, [&phi, &n, &z], c);
            let ends = self.loop_end(b, f, &nexts);
            self.extremes_end(b, acc_lt, [&ends[0], &ends[1], &ends[2]])
        } else {
            let next = self.reduce(b, op, acc_ty, &f.accs[0].0, c)?;
            self.loop_end(b, f, &[next]).swap_remove(0)
        };
        b.pending.retain(|(_, _, r)| *r != body);
        b.rows_ok = windows;
        Ok(V::S(res, acc_ty.clone()))
    }

    /// `fold 0..%k` de la versión compacta, solo con `%k <= kmax` (docs/07 §5.37): el
    /// cuerpo `kmax` veces con `k` constante, y antes de cada paso la guarda `%k != k`,
    /// que sale con lo acumulado. Suma en el mismo orden que el bucle. Las
    /// comprobaciones de límites se izan una vez delante, como en [`Em::loop_begin`].
    ///
    /// Las guardas no cambian dentro del bucle de filas: LLVM las saca de él y hace una
    /// copia del bucle por cada K, y como cada guarda es una igualdad, cada copia sabe
    /// su K y vectoriza entre filas como una versión fija. Con `%k > k` solo algunas
    /// copias la sabían, según el orden en que LLVM las sacaba (en el M4, K = 2 a 0,38×
    /// de la versión fija y K = 4 a 0,65×). Un solo bucle de `umin(%k, kmax)` vueltas
    /// no sirve: LLVM no lo desenrolla, ni con `llvm.loop.unroll.enable`.
    #[allow(clippy::too_many_arguments)]
    fn gen_fold_chain(
        &mut self,
        b: &mut Body,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        e: &str,
        ety: &TypeExpr,
        kmax: u64,
        init: &str,
        idx_var: &str,
        body: RegionId,
        hoists: &[(Rc<SliceV>, Hoist)],
    ) -> LResult<V> {
        let id = self.id();
        let l_done = format!("fcdone{id}");
        let proven = b.proven.clone();
        let mut inc: Vec<(String, String)> = Vec::new();
        let mut acc = init.to_string();
        let mut by_iv = Vec::new();
        b.depth += 1;
        for k in 0..kmax {
            let g = self.tmp("fcg");
            emit(b, format!("{g} = icmp ne i64 {e}, {k}"));
            inc.push((acc.clone(), b.cur.clone()));
            let l_k = format!("fcb{id}_{k}");
            emit(b, format!("br i1 {g}, label %{l_k}, label %{l_done}"));
            block(b, &l_k);
            if k == 0 {
                by_iv = self.hoist_checks(b, "0", e, hoists, body);
            }
            // Cada paso parte de lo probado delante: lo que liga el cuerpo es de su copia.
            let (pv, pd) = (b.proven.clone(), b.pending.clone());
            for name in &by_iv {
                b.proven.insert((name.clone(), k.to_string()));
            }
            b.vals.insert(idx_var.to_string(), V::S(k.to_string(), ety.clone()));
            let vals: Vec<V> = self
                .gen_region(b, body)?
                .into_iter()
                .filter(|v| !matches!(v, V::Tok))
                .collect();
            let [V::S(c, _)] = vals.as_slice() else {
                b.depth -= 1;
                return Err(self.err("`fold` body must yield exactly one scalar"));
            };
            acc = self.reduce(b, op, acc_ty, &acc, c)?;
            (b.proven, b.pending) = (pv, pd);
        }
        b.depth -= 1;
        inc.push((acc, b.cur.clone()));
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        let r = self.tmp("fcres");
        let lt = self.lty(acc_ty)?;
        let inc: Vec<String> = inc.iter().map(|(v, l)| format!("[ {v}, %{l} ]")).collect();
        emit(b, format!("{r} = phi {lt} {}", inc.join(", ")));
        b.proven = proven;
        b.pending.retain(|(_, _, r)| *r != body);
        Ok(V::S(r, acc_ty.clone()))
    }

    /// `theta_while`: bucle con salida temprana (hace el cuerpo y sigue si `continue`
    /// y quedan vueltas), como mucho `max` vueltas. Los acumuladores que son tokens no son
    /// valores LLVM: el cuerpo los ve como `V::Tok` y sus accesos van en orden.
    fn gen_theta_while(
        &mut self,
        b: &mut Body,
        max: &Expr,
        inits: &[Expr],
        idx_var: &str,
        acc_vars: &[String],
        body: RegionId,
    ) -> LResult<Vec<V>> {
        let (m, _) = self.eval_scalar(b, max, Some(&TypeExpr::u64_wrap()))?;
        let mut init_v: Vec<Option<(String, TypeExpr)>> = Vec::new();
        for e in inits {
            let tok = matches!(e, Expr::Var(v) if matches!(b.vals.get(v), Some(V::Tok)));
            init_v.push(if tok { None } else { Some(self.eval_scalar(b, e, None)?) });
        }
        // Dos versiones: si todos los accesos `s[k]` o `s[base + k]` del cuerpo caben para
        // `k < max`, una copia sin comprobaciones de límites; si no, la que comprueba (y
        // atrapa solo si el acceso llega a hacerse). Lo decide una comparación antes.
        let hoists = self.hoist_candidates(b, body, idx_var, "0", true);
        if hoists.is_empty() {
            return self.while_loop(b, &m, &init_v, idx_var, acc_vars, body, &[]);
        }
        let mut ok = "true".to_string();
        let mut affine_checked: HashSet<(String, Option<String>, u64)> = HashSet::new();
        for (sv, h) in &hoists {
            let c = match h {
                // `hoist_candidates` no las da en un `theta_while`.
                Hoist::Rev { .. } | Hoist::Stride { .. } | Hoist::Step { .. } => "false".to_string(),
                Hoist::Iv => {
                    let c = self.tmp("wfit");
                    emit(b, format!("{c} = icmp ule i64 {m}, {}", sv.len));
                    c
                }
                Hoist::Off { base, .. } => {
                    let (c1, room, c2, c) = (
                        self.tmp("wfit"),
                        self.tmp("wroom"),
                        self.tmp("wfit"),
                        self.tmp("wfit"),
                    );
                    emit(b, format!("{c1} = icmp ule i64 {base}, {}", sv.len));
                    emit(b, format!("{room} = sub i64 {}, {base}", sv.len));
                    emit(b, format!("{c2} = icmp ule i64 {m}, {room}"));
                    emit(b, format!("{c} = and i1 {c1}, {c2}"));
                    c
                }
                Hoist::Affine { base, stride, .. } => {
                    if !affine_checked.insert((sv.name.clone(), base.clone(), *stride)) {
                        continue;
                    }
                    match base {
                        Some(base) => {
                            let (c1, room, cap, c2, c) = (
                                self.tmp("wfit"),
                                self.tmp("wroom"),
                                self.tmp("wcap"),
                                self.tmp("wfit"),
                                self.tmp("wfit"),
                            );
                            emit(b, format!("{c1} = icmp ule i64 {base}, {}", sv.len));
                            emit(b, format!("{room} = sub i64 {}, {base}", sv.len));
                            emit(b, format!("{cap} = udiv i64 {room}, {stride}"));
                            emit(b, format!("{c2} = icmp ule i64 {m}, {cap}"));
                            emit(b, format!("{c} = and i1 {c1}, {c2}"));
                            c
                        }
                        None => {
                            let (cap, c) = (self.tmp("wcap"), self.tmp("wfit"));
                            emit(b, format!("{cap} = udiv i64 {}, {stride}", sv.len));
                            emit(b, format!("{c} = icmp ule i64 {m}, {cap}"));
                            c
                        }
                    }
                }
            };
            let a = self.tmp("wfit");
            emit(b, format!("{a} = and i1 {ok}, {c}"));
            ok = a;
        }
        let prefix = match init_v.as_slice() {
            [Some((zero, ty))] if zero == "0" && *ty == TypeExpr::u64_wrap()
                && b.spec.is_none() && b.out_window.is_none() =>
                byte_prefix::recognize(self.module, b, body, idx_var, acc_vars, &hoists, max),
            _ => None,
        };
        if matches!(prefix, Some(byte_prefix::Prefix::Windows { .. })) {
            let (wide, safe) = (self.tmp("wwide"), self.tmp("wsafe"));
            emit(b, format!("{wide} = icmp uge i64 {m}, 8"));
            emit(b, format!("{safe} = and i1 {ok}, {wide}"));
            ok = safe;
        }
        let byte_copy = if prefix.is_none() {
            self.recognize_byte_copy(b, body, idx_var, &init_v, &hoists)
        } else {
            None
        };
        match (&prefix, &byte_copy) {
            (Some(_), _) => self.chosen.push(Strategy::BytePrefix),
            (_, Some(_)) => self.chosen.push(Strategy::ByteCopy),
            _ => {}
        }
        let k = self.id();
        let (l_fast, l_slow, l_join) = (format!("wfast{k}"), format!("wslow{k}"), format!("wjoin{k}"));
        emit(b, format!("br i1 {ok}, label %{l_fast}, label %{l_slow}"));
        block(b, &l_fast);
        let fast = if let Some(prefix @ byte_prefix::Prefix::Scan { fixed: false, .. }) = &prefix {
            let (long, lead) = (self.tmp("wlong"), self.tmp("wlead"));
            emit(b, format!("{long} = icmp uge i64 {m}, {}", byte_prefix::WIDE));
            emit(b, format!("{lead} = select i1 {long}, i64 {}, i64 {m}", byte_prefix::LEAD));
            let head = self.while_loop(b, &lead, &init_v, idx_var, acc_vars, body, &hoists)?;
            let [V::S(head, _)] = head.as_slice() else {
                return Err(self.err("`theta_while` search must count in one u64"));
            };
            self.byte_scan_rest(b, &m, prefix, head)
        } else if let Some(prefix) = prefix {
            self.byte_prefix(b, &m, prefix)
        } else if let Some((src_ptr, src_base, dst_ptr, dst_base)) = byte_copy {
            // Con el mismo slice una escritura puede alimentar una lectura
            // posterior. Solo usar la copia disjunta si origen y destino
            // están separados por al menos m bytes. En otro caso mantén
            // el orden original y las guardas ya sacadas del bucle.
            if src_ptr == dst_ptr {
                let (direct, ordered) = (self.lbl("bcdirect"), self.lbl("bcordered"));
                let (delta, forwards, apart, safe) = (self.tmp("bcdelta"), self.tmp("bcforward"), self.tmp("bcapart"), self.tmp("bcsafe"));
                emit(b, format!("{delta} = sub i64 {dst_base}, {src_base}"));
                emit(b, format!("{forwards} = icmp uge i64 {dst_base}, {src_base}"));
                emit(b, format!("{apart} = icmp uge i64 {delta}, {m}"));
                emit(b, format!("{safe} = and i1 {forwards}, {apart}"));
                emit(b, format!("br i1 {safe}, label %{direct}, label %{ordered}"));
                block(b, &ordered);
                self.while_loop(b, &m, &init_v, idx_var, acc_vars, body, &hoists)?;
                emit(b, format!("br label %{l_join}"));
                block(b, &direct);
            }
            self.declare_inline_copy();
            let src_at = if src_base == "0" {
                src_ptr
            } else {
                let p = self.tmp("bcsrc");
                emit(b, format!("{p} = getelementptr inbounds i8, ptr {src_ptr}, i64 {src_base}"));
                p
            };
            let dst_at = if dst_base == "0" {
                dst_ptr
            } else {
                let p = self.tmp("bcdst");
                emit(b, format!("{p} = getelementptr inbounds i8, ptr {dst_ptr}, i64 {dst_base}"));
                p
            };
            emit(b, format!("call void @osir.copy.inline(ptr {dst_at}, ptr {src_at}, i64 {m})"));
            vec![V::Tok; init_v.len()]
        } else {
            self.while_loop(b, &m, &init_v, idx_var, acc_vars, body, &hoists)?
        };
        let fast_end = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        block(b, &l_slow);
        let slow = self.while_loop(b, &m, &init_v, idx_var, acc_vars, body, &[])?;
        let slow_end = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        block(b, &l_join);
        let mut out = Vec::new();
        for (f, s) in fast.into_iter().zip(slow) {
            out.push(match (f, s) {
                (V::S(f, t), V::S(s, _)) => {
                    let r = self.tmp("wver");
                    emit(b, format!("{r} = phi {} [ {f}, %{fast_end} ], [ {s}, %{slow_end} ]", self.lty(&t)?));
                    V::S(r, t)
                }
                (v, _) => v,
            });
        }
        Ok(out)
    }

    /// Declara `@osir.copy.inline`: copia exacta de bytes sin llamadas a libc (evita
    /// `bl _memcpy` y el derrame de registros en bucles calientes).
    pub(super) fn declare_inline_copy(&mut self) {
        self.decl(
            r#"define internal void @osir.copy.inline(ptr noalias writeonly %dst, ptr noalias readonly %src, i64 %len) alwaysinline nounwind {
entry:
  %zero = icmp eq i64 %len, 0
  br i1 %zero, label %done, label %nz
nz:
  %big = icmp ugt i64 %len, 16
  br i1 %big, label %mid, label %small
mid:
  %gt64 = icmp ugt i64 %len, 64
  br i1 %gt64, label %wide, label %m64
m64:
  %gt32 = icmp ugt i64 %len, 32
  br i1 %gt32, label %c64, label %c32
c32:
  %o32 = sub nuw i64 %len, 16
  %s32a = load <16 x i8>, ptr %src, align 1
  %ps32b = getelementptr inbounds i8, ptr %src, i64 %o32
  %s32b = load <16 x i8>, ptr %ps32b, align 1
  store <16 x i8> %s32a, ptr %dst, align 1
  %pd32b = getelementptr inbounds i8, ptr %dst, i64 %o32
  store <16 x i8> %s32b, ptr %pd32b, align 1
  ret void
c64:
  %o64a = sub nuw i64 %len, 32
  %o64b = sub nuw i64 %len, 16
  %s64_0 = load <16 x i8>, ptr %src, align 1
  %ps64_1 = getelementptr inbounds i8, ptr %src, i64 16
  %s64_1 = load <16 x i8>, ptr %ps64_1, align 1
  %ps64_2 = getelementptr inbounds i8, ptr %src, i64 %o64a
  %s64_2 = load <16 x i8>, ptr %ps64_2, align 1
  %ps64_3 = getelementptr inbounds i8, ptr %src, i64 %o64b
  %s64_3 = load <16 x i8>, ptr %ps64_3, align 1
  store <16 x i8> %s64_0, ptr %dst, align 1
  %pd64_1 = getelementptr inbounds i8, ptr %dst, i64 16
  store <16 x i8> %s64_1, ptr %pd64_1, align 1
  %pd64_2 = getelementptr inbounds i8, ptr %dst, i64 %o64a
  store <16 x i8> %s64_2, ptr %pd64_2, align 1
  %pd64_3 = getelementptr inbounds i8, ptr %dst, i64 %o64b
  store <16 x i8> %s64_3, ptr %pd64_3, align 1
  ret void
wide:
  %end = sub nuw i64 %len, 16
  br label %vloop
vloop:
  %i = phi i64 [ 0, %wide ], [ %in, %vloop ]
  %ps = getelementptr inbounds i8, ptr %src, i64 %i
  %pd = getelementptr inbounds i8, ptr %dst, i64 %i
  %v = load <16 x i8>, ptr %ps, align 1
  store <16 x i8> %v, ptr %pd, align 1
  %in = add nuw i64 %i, 16
  %more = icmp ult i64 %in, %end
  br i1 %more, label %vloop, label %vtail
vtail:
  %ts = getelementptr inbounds i8, ptr %src, i64 %end
  %td = getelementptr inbounds i8, ptr %dst, i64 %end
  %tv = load <16 x i8>, ptr %ts, align 1
  store <16 x i8> %tv, ptr %td, align 1
  ret void
small:
  %ge8 = icmp uge i64 %len, 8
  br i1 %ge8, label %c8, label %lt8
c8:
  %o8 = sub nuw i64 %len, 8
  %s8a = load i64, ptr %src, align 1
  %ps8 = getelementptr inbounds i8, ptr %src, i64 %o8
  %s8b = load i64, ptr %ps8, align 1
  store i64 %s8a, ptr %dst, align 1
  %pd8 = getelementptr inbounds i8, ptr %dst, i64 %o8
  store i64 %s8b, ptr %pd8, align 1
  ret void
lt8:
  %ge4 = icmp uge i64 %len, 4
  br i1 %ge4, label %c4, label %lt4
c4:
  %o4 = sub nuw i64 %len, 4
  %s4a = load i32, ptr %src, align 1
  %ps4 = getelementptr inbounds i8, ptr %src, i64 %o4
  %s4b = load i32, ptr %ps4, align 1
  store i32 %s4a, ptr %dst, align 1
  %pd4 = getelementptr inbounds i8, ptr %dst, i64 %o4
  store i32 %s4b, ptr %pd4, align 1
  ret void
lt4:
  %ge2 = icmp uge i64 %len, 2
  br i1 %ge2, label %c2, label %c1
c2:
  %o2 = sub nuw i64 %len, 2
  %s2a = load i16, ptr %src, align 1
  %ps2 = getelementptr inbounds i8, ptr %src, i64 %o2
  %s2b = load i16, ptr %ps2, align 1
  store i16 %s2a, ptr %dst, align 1
  %pd2 = getelementptr inbounds i8, ptr %dst, i64 %o2
  store i16 %s2b, ptr %pd2, align 1
  ret void
c1:
  %s1 = load i8, ptr %src, align 1
  store i8 %s1, ptr %dst, align 1
  ret void
done:
  ret void
}"#
                .into(),
        );
    }

    /// Reconoce un `theta_while` que solo copia `u8` desde `src[base + k]` hacia
    /// `dst[base + k]` con `continue = true`, solo acumuladores de token y ambos slices
    /// cubiertos por `hoists`. En el mismo slice se compara la distancia al emitir.
    /// Devuelve `(src_ptr, src_base, dst_ptr, dst_base)`.
    fn recognize_byte_copy(
        &self,
        b: &Body,
        body: RegionId,
        idx_var: &str,
        init_v: &[Option<(String, TypeExpr)>],
        hoists: &[(Rc<SliceV>, Hoist)],
    ) -> Option<(String, String, String, String)> {
        if b.spec.is_some()
            || b.out_window.is_some()
            || b.position_cache.is_some()
            || !init_v.iter().all(Option::is_none)
        {
            return None;
        }
        let reg = self.module.region(body);
        let Terminator::Yield(items) = &reg.term else {
            return None;
        };
        let Some((_, Expr::Lit(Literal::Bool(true), _))) = items.first() else {
            return None;
        };
        if items.len() != 1 + init_v.len() {
            return None;
        }
        if !items[1..].iter().all(|(_, e)| matches!(e, Expr::Var(_))) {
            return None;
        }
        let mut load: Option<(String, String, String)> = None; // (val, slice, idx)
        let mut store: Option<(String, String, Expr)> = None; // (slice, idx, value)
        let mut adds = 0usize;
        for &nid in &reg.nodes {
            let node = self.module.node(nid);
            match &node.kind {
                NodeKind::PrimOp { name, sem, args }
                    if name == "u64.add"
                        && matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
                        && args.len() == 2
                        && node.bindings.len() == 1 =>
                {
                    let var = &node.bindings[0];
                    if !hoists
                        .iter()
                        .any(|(_, h)| matches!(h, Hoist::Off { var: v, .. } if v == var))
                    {
                        return None;
                    }
                    adds += 1;
                    if adds > 2 {
                        return None;
                    }
                }
                NodeKind::Load {
                    slice: Expr::Var(s),
                    index: Expr::Var(i),
                    ..
                } if load.is_none() && node.bindings.len() == 2 => {
                    load = Some((node.bindings[0].clone(), s.clone(), i.clone()));
                }
                NodeKind::Store {
                    slice: Expr::Var(d),
                    index: Expr::Var(di),
                    value,
                    ..
                } if store.is_none() => {
                    store = Some((d.clone(), di.clone(), value.clone()));
                }
                _ => return None,
            }
        }
        let (dst_name, dst_idx, value) = store?;
        let (src_name, src_idx) = match (load, value) {
            (Some((lv, s, si)), Expr::Var(v)) if v == lv => (s, si),
            (None, Expr::Index(sb, si)) => match (sb.as_ref(), si.as_ref()) {
                (Expr::Var(s), Expr::Var(i)) => (s.clone(), i.clone()),
                _ => return None,
            },
            _ => return None,
        };
        let hoist_base = |sname: &str, iname: &str| -> Option<String> {
            for (sv, h) in hoists {
                if sv.name != sname {
                    continue;
                }
                match h {
                    Hoist::Iv if iname == idx_var => return Some("0".to_string()),
                    Hoist::Off { var, base, .. } if var == iname => return Some(base.clone()),
                    _ => {}
                }
            }
            None
        };
        let src_base = hoist_base(&src_name, &src_idx)?;
        let dst_base = hoist_base(&dst_name, &dst_idx)?;
        let byte_slice = |name: &str| -> Option<String> {
            let Some(V::Slice(sv)) = b.vals.get(name) else {
                return None;
            };
            let Mem::Scalar(ptr) = &sv.mem else {
                return None;
            };
            let is_u8 = matches!(
                sv.elem,
                TypeExpr::Int {
                    signed: false,
                    width: IntWidth::W8,
                    ..
                }
            );
            (sv.atomic.is_none() && is_u8).then(|| ptr.clone())
        };
        let src_ptr = byte_slice(&src_name)?;
        let dst_ptr = byte_slice(&dst_name)?;
        if src_name == dst_name {
            return Some((src_ptr, src_base, dst_ptr, dst_base));
        }
        let param_region = |name: &str| {
            self.func
                .params
                .iter()
                .find(|(p, _)| p == name)
                .and_then(|(_, t)| match t {
                    TypeExpr::Slice { region, .. } => Some(region.as_str()),
                    _ => None,
                })
        };
        let regions_disjoint = match (param_region(&src_name), param_region(&dst_name)) {
            (Some(rs), Some(rd)) => {
                RegionFacts::from_where(&self.func.where_clauses).is_disjoint(rs, rd)
            }
            _ => false,
        };
        let both_params_noalias = param_region(&src_name).is_some()
            && param_region(&dst_name).is_some()
            && (self.plan.param_attrs.get(&src_name).is_some_and(|a| a.noalias)
                || self.plan.param_attrs.get(&dst_name).is_some_and(|a| a.noalias));
        let one_local_one_param = (self.local_allocs.contains(&src_name)
            && param_region(&dst_name).is_some())
            || (self.local_allocs.contains(&dst_name) && param_region(&src_name).is_some());
        let both_local =
            self.local_allocs.contains(&src_name) && self.local_allocs.contains(&dst_name);
        if !(regions_disjoint || both_params_noalias || one_local_one_param || both_local) {
            return None;
        }
        Some((src_ptr, src_base, dst_ptr, dst_base))
    }

    /// Por acumulador de un `theta_while`, `(X, Y)` si su valor siguiente es
    /// `select(continue, X, Y)` con el mismo `continue` del `yield`.
    fn select_on_continue(&self, body: RegionId, n: usize) -> Vec<Option<(Expr, Expr)>> {
        let reg = self.module.region(body);
        let Terminator::Yield(items) = &reg.term else {
            return vec![None; n];
        };
        let Some((_, Expr::Var(cont))) = items.first() else {
            return vec![None; n];
        };
        let def = |v: &String| {
            reg.nodes.iter().map(|&id| self.module.node(id)).find(|nd| nd.bindings.contains(v)).map(|nd| &nd.kind)
        };
        (0..n)
            .map(|j| match items.get(1 + j) {
                Some((_, Expr::Var(nv))) => match def(nv) {
                    Some(NodeKind::PrimOp { name, args, .. }) if name == "select" => match args.as_slice() {
                        [Expr::Var(c), x, y] if c == cont => Some((x.clone(), y.clone())),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            })
            .collect()
    }

    /// Un bucle de `theta_while` (ver [`Em::gen_theta_while`]); con `hoists`, sin las
    /// comprobaciones de límites que cubren.
    #[allow(clippy::too_many_arguments)]
    fn while_loop(
        &mut self,
        b: &mut Body,
        m: &str,
        init_v: &[Option<(String, TypeExpr)>],
        idx_var: &str,
        acc_vars: &[String],
        body: RegionId,
        hoists: &[(Rc<SliceV>, Hoist)],
    ) -> LResult<Vec<V>> {
        let k = self.id();
        let (l_ph, l_loop, l_latch, l_done) =
            (format!("wph{k}"), format!("wloop{k}"), format!("wlatch{k}"), format!("wdone{k}"));
        let (iv, iv_next) = (format!("%wk{k}"), format!("%wkn{k}"));
        let empty = self.tmp("wempty");
        emit(b, format!("{empty} = icmp eq i64 {m}, 0"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_ph}"));
        block(b, &l_ph);
        emit(b, format!("br label %{l_loop}"));
        block(b, &l_loop);
        emit(b, format!("{iv} = phi i64 [ 0, %{l_ph} ], [ {iv_next}, %{l_latch} ]"));
        // Lo que el cuerpo liga o comprueba no vale después del bucle (puede no correr).
        let saved = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone(), b.proven_tail.clone(), b.bounded_iv.clone());
        b.vals.insert(idx_var.to_string(), V::S(iv.clone(), TypeExpr::u64_wrap()));
        if let Some(IdxDef::Inc(lim)) = b.idx_defs.get(m).cloned() {
            b.bounded_iv.insert(iv.clone(), lim);
        }
        for (sv, h) in hoists {
            match h {
                Hoist::Iv => {
                    b.proven.insert((sv.name.clone(), iv.clone()));
                }
                Hoist::Off { var, .. } | Hoist::Rev { var, .. } | Hoist::Affine { var, .. } | Hoist::Stride { var, .. } => {
                    b.near.retain(|(_, _, r, ..)| *r != body);
                    b.pending.push((sv.name.clone(), var.clone(), body))
                }
                                // `hoist_candidates` no las da.
                Hoist::Step { .. } => {}
            }
        }
        let mut phis: Vec<(String, &'static str)> = Vec::new();
        for (v, init) in acc_vars.iter().zip(init_v) {
            match init {
                None => {
                    b.vals.insert(v.clone(), V::Tok);
                }
                Some((r, t)) => {
                    let lt = self.lty(t)?;
                    let phi = self.tmp("wacc");
                    emit(b, format!("{phi} = phi {lt} [ {r}, %{l_ph} ], [ {phi}.n, %{l_latch} ]"));
                    b.vals.insert(v.clone(), V::S(phi.clone(), t.clone()));
                    phis.push((phi, lt));
                }
            }
        }
        b.while_depth += 1;
        let ys = self.gen_region(b, body)?;
        b.while_depth -= 1;
        let (Some(V::S(c, _)), true) = (ys.first(), ys.len() == 1 + init_v.len()) else {
            return Err(self.err("`theta_while` body must yield `continue` and one value per accumulator"));
        };
        let c = c.clone();
        // Por acumulador, su valor si se sigue y si se para por la condición. Con
        // `next = select(continue, X, Y)` son X e Y: así LLVM ve, p. ej., que una longitud
        // `select(eq, l + 1, l)` avanza con `k`, como en el `while` de C.
        let picks = self.select_on_continue(body, acc_vars.len());
        let mut nexts = Vec::new();
        for ((y, init), pick) in ys[1..].iter().zip(init_v).zip(picks) {
            match (y, init) {
                (V::Tok, None) => {}
                (V::S(r, _), Some((_, t))) => nexts.push(match pick {
                    Some((x, z)) => (self.eval_scalar(b, &x, Some(t))?.0, self.eval_scalar(b, &z, Some(t))?.0),
                    None => (r.clone(), r.clone()),
                }),
                _ => return Err(self.err("`theta_while` accumulator changes between a token and a value")),
            }
        }
        // El `phi` de cabecera nombró su valor siguiente con un hueco; se rellena aquí.
        for ((phi, _), (go, _)) in phis.iter().zip(&nexts) {
            b.out = b.out.replace(&format!("{phi}.n,"), &format!("{go},"));
        }
        // Dos salidas: por la condición y por el máximo. Así LLVM sabe que en la vuelta
        // siguiente `continue` era cierto (y simplifica, p. ej., `select(c, l + 1, l)`).
        let body_end = b.cur.clone();
        let l_more = format!("wmore{k}");
        emit(b, format!("br i1 {c}, label %{l_more}, label %{l_done}"));
        block(b, &l_more);
        emit(b, format!("{iv_next} = add nuw i64 {iv}, 1"));
        let more = self.tmp("wmore");
        emit(b, format!("{more} = icmp ult i64 {iv_next}, {m}"));
        emit(b, format!("br i1 {more}, label %{l_latch}, label %{l_done}"));
        block(b, &l_latch);
        emit(b, format!("br label %{l_loop}"));
        block(b, &l_done);
        (b.vals, b.proven, b.pending, b.len_of, b.proven_tail, b.bounded_iv) = saved;
        let mut out = Vec::new();
        let mut it = nexts.iter().zip(&phis);
        for init in init_v {
            match init {
                None => out.push(V::Tok),
                Some((r, t)) => {
                    let ((go, stop), (_, lt)) = it.next().expect("one next value per accumulator");
                    let res = self.tmp("wres");
                    emit(b, format!("{res} = phi {lt} [ {r}, %{pre} ], [ {stop}, %{body_end} ], [ {go}, %wmore{k} ]"));
                    out.push(V::S(res, t.clone()));
                }
            }
        }
        Ok(out)
    }

    fn reduce(
        &mut self,
        b: &mut Body,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        x: &str,
        y: &str,
    ) -> LResult<String> {
        let lt = self.lty(acc_ty)?;
        let r = self.tmp("red");
        let line = match acc_ty {
            TypeExpr::Float { width, sem } => {
                let fl = fp_flags(*sem);
                let sfx = float_suffix(lt);
                match op {
                    ReduceOp::Min | ReduceOp::Max if crate::arch::is_x86_64() => {
                        let vs = [(x.to_string(), acc_ty.clone()), (y.to_string(), acc_ty.clone())];
                        let name = if op == ReduceOp::Min { "min" } else { "max" };
                        let V::S(res, _) = self.float_op(b, name, name, *width, *sem, &vs)? else {
                            unreachable!()
                        };
                        return Ok(res);
                    }
                    ReduceOp::Add => format!("{r} = fadd {fl}{lt} {x}, {y}"),
                    ReduceOp::Mul => format!("{r} = fmul {fl}{lt} {x}, {y}"),
                    ReduceOp::Min | ReduceOp::Max => {
                        let f = if op == ReduceOp::Min {
                            "minimum"
                        } else {
                            "maximum"
                        };
                        self.decl(format!("declare {lt} @llvm.{f}.{sfx}({lt}, {lt})"));
                        format!("{r} = call {fl}{lt} @llvm.{f}.{sfx}({lt} {x}, {lt} {y})")
                    }
                    _ => return Err(self.err("bitwise reductions are not defined on floats")),
                }
            }
            TypeExpr::Int { signed, width, sem } => {
                let vs = [
                    (x.to_string(), acc_ty.clone()),
                    (y.to_string(), acc_ty.clone()),
                ];
                let name = match op {
                    ReduceOp::Add => "add",
                    ReduceOp::Mul => "mul",
                    ReduceOp::Min => "min",
                    ReduceOp::Max => "max",
                    ReduceOp::BitAnd => "and",
                    ReduceOp::BitOr => "or",
                    ReduceOp::BitXor => "xor",
                };
                let V::S(res, _) = self.int_op(b, name, name, *signed, *width, *sem, &vs)? else {
                    unreachable!()
                };
                return Ok(res);
            }
            TypeExpr::Bool => match op {
                ReduceOp::BitAnd | ReduceOp::Min => format!("{r} = and i1 {x}, {y}"),
                ReduceOp::BitOr | ReduceOp::Max => format!("{r} = or i1 {x}, {y}"),
                ReduceOp::BitXor => format!("{r} = xor i1 {x}, {y}"),
                _ => return Err(self.err("arithmetic reductions are not defined on bool")),
            },
            _ => return Err(self.err("unsupported accumulator type")),
        };
        emit(b, line);
        Ok(r)
    }

    // -----------------------------------------------------------------------
    // Predicados
    // -----------------------------------------------------------------------

    fn gen_pred(&mut self, b: &mut Body, pred: &PredExpr) -> LResult<String> {
        match pred {
            PredExpr::Bool(e) => self.gen_bool(b, e, false),
            PredExpr::ForAll {
                var,
                start,
                end,
                body,
            } => {
                let u = TypeExpr::u64_wrap();
                let (s, sty) = self.eval_scalar(b, start, Some(&u))?;
                let (e, ety) = self.eval_scalar(b, end, Some(&u))?;
                if self.lty(&sty)? != "i64" || self.lty(&ety)? != "i64" {
                    return Err(self.err("`forall` bounds must be 64-bit integers"));
                }
                self.gen_forall_range(b, var, body, &s, &e)
            }
        }
    }

    /// `forall var in [lo, hi): body`. Si todas las lecturas indexadas usan `var`
    /// sobre slices cuyo límite se pudo izar, el predicado no puede atrapar y se
    /// evalúa sin cortocircuito como una reducción `and` (vectorizable); si no, con
    /// salida temprana y comprobación por acceso.
    fn gen_forall_range(
        &mut self,
        b: &mut Body,
        var: &str,
        body: &BoolExpr,
        lo: &str,
        hi: &str,
    ) -> LResult<String> {
        let mut uncond = Vec::new();
        uncond_index_pairs(body, &mut uncond);
        let mut hoists: Vec<(Rc<SliceV>, Hoist)> = Vec::new();
        let mut hoisted: HashSet<String> = HashSet::new();
        for (s, x) in &uncond {
            if x == var
                && let Some(V::Slice(sv)) = b.vals.get(s)
                && hoisted.insert(s.clone())
            {
                hoists.push((sv.clone(), Hoist::Iv));
            }
        }
        let mut all = Vec::new();
        all_index_exprs(body, &mut all);
        let eager = all.iter().all(|(s, x)| {
            matches!((s, x), (Some(s), Some(x)) if x == var && hoisted.contains(s))
        });
        let shadow = b.vals.get(var).cloned();
        let dummy = self.module.functions_body_of(&self.fname);
        let res = if eager {
            let f = self.loop_begin(b, lo, hi, "i64", false, &[("true".into(), "i1")], &hoists, dummy);
            b.vals
                .insert(var.to_string(), V::S(f.iv.clone(), TypeExpr::u64_wrap()));
            let ok = self.gen_bool(b, body, true)?;
            let acc = f.accs[0].0.clone();
            let next = self.tmp("all");
            emit(b, format!("{next} = and i1 {acc}, {ok}"));
            self.loop_end(b, f, &[next]).remove(0)
        } else {
            // Salida temprana: el resultado es `false` en cuanto un índice falla.
            let k = self.id();
            let (l_ph, l_loop, l_latch, l_done) = (
                format!("fph{k}"),
                format!("floop{k}"),
                format!("flatch{k}"),
                format!("fdone{k}"),
            );
            let empty = self.tmp("fempty");
            emit(b, format!("{empty} = icmp uge i64 {lo}, {hi}"));
            let pre = b.cur.clone();
            emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_ph}"));
            block(b, &l_ph);
            let iv = format!("%fiv{k}");
            for (sv, _) in &hoists {
                let c = self.tmp("hb");
                emit(b, format!("{c} = icmp ule i64 {hi}, {}", sv.len));
                self.trap_unless(b, &c);
                b.proven.insert((sv.name.clone(), iv.clone()));
            }
            let ph_end = b.cur.clone();
            emit(b, format!("br label %{l_loop}"));
            block(b, &l_loop);
            let ivn = format!("%fivn{k}");
            emit(b, format!("{iv} = phi i64 [ {lo}, %{ph_end} ], [ {ivn}, %{l_latch} ]"));
            b.vals
                .insert(var.to_string(), V::S(iv.clone(), TypeExpr::u64_wrap()));
            let ok = self.gen_bool(b, body, false)?;
            let body_end = b.cur.clone();
            emit(b, format!("br i1 {ok}, label %{l_latch}, label %{l_done}"));
            block(b, &l_latch);
            emit(b, format!("{ivn} = add nuw i64 {iv}, 1"));
            let more = self.tmp("more");
            emit(b, format!("{more} = icmp ult i64 {ivn}, {hi}"));
            emit(b, format!("br i1 {more}, label %{l_loop}, label %{l_done}"));
            block(b, &l_done);
            let r = self.tmp("fa");
            emit(
                b,
                format!("{r} = phi i1 [ true, %{pre} ], [ false, %{body_end} ], [ true, %{l_latch} ]"),
            );
            r
        };
        match shadow {
            Some(v) => b.vals.insert(var.to_string(), v),
            None => b.vals.remove(var),
        };
        Ok(res)
    }

    fn gen_bool(&mut self, b: &mut Body, e: &BoolExpr, eager: bool) -> LResult<String> {
        match e {
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
                let is_and = matches!(e, BoolExpr::And(..));
                let a = self.gen_bool(b, l, eager)?;
                if eager {
                    let c = self.gen_bool(b, r, eager)?;
                    let res = self.tmp("bb");
                    let ins = if is_and { "and" } else { "or" };
                    emit(b, format!("{res} = {ins} i1 {a}, {c}"));
                    return Ok(res);
                }
                // Cortocircuito: el operando derecho puede leer memoria que solo es
                // válida si el izquierdo se cumple.
                let a_end = b.cur.clone();
                let k = self.id();
                let (l_rhs, l_done) = (format!("sc_r{k}"), format!("sc_d{k}"));
                if is_and {
                    emit(b, format!("br i1 {a}, label %{l_rhs}, label %{l_done}"));
                } else {
                    emit(b, format!("br i1 {a}, label %{l_done}, label %{l_rhs}"));
                }
                block(b, &l_rhs);
                let rv = self.gen_bool(b, r, eager)?;
                let r_end = b.cur.clone();
                emit(b, format!("br label %{l_done}"));
                block(b, &l_done);
                let res = self.tmp("sc");
                let short = if is_and { "false" } else { "true" };
                emit(
                    b,
                    format!("{res} = phi i1 [ {short}, %{a_end} ], [ {rv}, %{r_end} ]"),
                );
                Ok(res)
            }
            BoolExpr::Not(x) => {
                let v = self.gen_bool(b, x, eager)?;
                let res = self.tmp("not");
                emit(b, format!("{res} = xor i1 {v}, true"));
                Ok(res)
            }
            BoolExpr::Cmp { left, op, right } => {
                let ((x, xt), (y, yt)) = self.eval_pair(b, left, right, None)?;
                let lt = self.lty(&xt)?;
                if self.lty(&yt)? != lt {
                    return Err(self.err("comparison operands have different types"));
                }
                let opn = match op {
                    CmpOp::Eq => "eq",
                    CmpOp::Ne => "ne",
                    CmpOp::Lt => "lt",
                    CmpOp::Le => "le",
                    CmpOp::Gt => "gt",
                    CmpOp::Ge => "ge",
                };
                let vs = [(x, xt.clone()), (y, yt)];
                let v = match &xt {
                    TypeExpr::Float { width, sem } => {
                        self.float_op(b, opn, opn, *width, *sem, &vs)?
                    }
                    TypeExpr::Int { signed, width, sem } => {
                        self.int_op(b, opn, opn, *signed, *width, *sem, &vs)?
                    }
                    TypeExpr::Bool if matches!(op, CmpOp::Eq | CmpOp::Ne) => {
                        let r = self.tmp("cb");
                        emit(b, format!("{r} = icmp {opn} i1 {}, {}", vs[0].0, vs[1].0));
                        V::S(r, TypeExpr::Bool)
                    }
                    _ => return Err(self.err("unsupported comparison operand type")),
                };
                let V::S(r, _) = v else { unreachable!() };
                Ok(r)
            }
            BoolExpr::Prim { name, args } => {
                let V::S(r, t) = self.gen_primop(b, name, None, args)? else {
                    unreachable!()
                };
                if t != TypeExpr::Bool {
                    return Err(self.err(format!("predicate primitive `{name}` is not a test")));
                }
                Ok(r)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Contratos por bloques (ChunkedL1)
    // -----------------------------------------------------------------------

    /// Forma de una rama: exactamente un bucle sobre slices, `cast`s sin cambio de
    /// representación del acumulador y un `yield` de acumulador y tokens.
    fn region_shape(&self, rid: RegionId) -> Option<Shape> {
        let reg = self.module.region(rid);
        let mut lp = None;
        let mut acc_chain: HashMap<String, TypeExpr> = HashMap::new();
        for &nid in &reg.nodes {
            let n = self.module.node(nid);
            match &n.kind {
                k @ (NodeKind::ParMap { .. }
                | NodeKind::ParMapReduce { .. }
                | NodeKind::ThetaSeq { .. }
                | NodeKind::ParFor { .. }) => {
                    if lp.is_some() {
                        return None;
                    }
                    let p = loop_parts(k)?;
                    if !p.extra_accs.is_empty() || p.segment.is_some() {
                        return None;
                    }
                    if p.init.is_some() {
                        let acc_ty = match (&p.acc_ty, &p.init) {
                            (Some(t), _) => t.clone(),
                            (None, Some(Expr::Lit(_, Some(t)))) => t.clone(),
                            _ => return None,
                        };
                        acc_chain.insert(n.bindings.first()?.clone(), acc_ty);
                    }
                    lp = Some(p);
                }
                NodeKind::Cast { target_ty, value } => {
                    let Expr::Var(v) = value else { return None };
                    let src = acc_chain.get(v)?;
                    if llvm_ty(src) != llvm_ty(target_ty) || std::mem::discriminant(src) != std::mem::discriminant(target_ty) {
                        return None;
                    }
                    acc_chain.insert(n.bindings.first()?.clone(), target_ty.clone());
                }
                _ => return None,
            }
        }
        let lp = lp?;
        let exprs = terminator_exprs(&reg.term);
        let mut acc_pos = None;
        for (i, e) in exprs.iter().enumerate() {
            let Expr::Var(v) = e else { return None };
            if let Some(t) = acc_chain.get(v) {
                if acc_pos.is_some() {
                    return None;
                }
                acc_pos = Some((i, t.clone()));
            }
        }
        if lp.init.is_some() != acc_pos.is_some() {
            return None;
        }
        Some(Shape {
            lp,
            acc_pos,
            n_results: exprs.len(),
        })
    }

    /// Un contrato `forall i in 0..%n: P(i)` admite la ejecución por bloques con
    /// abandono (`spec/type-and-effect-rules.md` §4.1, CHUNK-ABORT) si:
    /// - la ruta rápida es un único bucle cuyo espacio de índices es `0..%n` y cuyo
    ///   cuerpo no puede atrapar (así, ejecutarla en los bloques que ya pasaron la
    ///   guarda no añade trampas que la semántica del contrato no tendría);
    /// - el *fallback* reescribe por completo el slice de salida de la ruta rápida con
    ///   un bucle de nivel superior y no lo menciona en ningún otro sitio (así, si se
    ///   abandona, no queda nada observable de la ruta rápida).
    ///
    /// Entonces el resultado es exactamente el del contrato: ruta rápida si `P` vale en
    /// todo el rango, *fallback* completo si no.
    fn chunk_plan(&self, b: &Body, pred: &PredExpr, fast: RegionId, fallback: RegionId) -> Option<ChunkPlan> {
        let PredExpr::ForAll {
            var,
            start,
            end,
            body,
        } = pred
        else {
            return None;
        };
        if !matches!(start, Expr::Lit(Literal::UInt(0), _)) {
            return None;
        }
        let Expr::Var(n) = end else { return None };
        let space = b.len_of.get(n)?;
        let Some(V::S(n_reg, _)) = b.vals.get(n) else {
            return None;
        };
        let f = self.region_shape(fast)?;
        let var_name = |e: &Expr| match e {
            Expr::Var(v) => Some(v.clone()),
            _ => None,
        };
        let out = var_name(&f.lp.out_slice)?;
        let idx_space = match &f.lp.in_slice {
            Some(e) => var_name(e)?,
            None => out.clone(),
        };
        if idx_space != *space || !self.region_cannot_trap(f.lp.body) {
            return None;
        }
        // El *fallback* sobrescribe todo `out` y no lo lee.
        let rewrites_out = self.module.region(fallback).nodes.iter().any(|&nid| {
            loop_parts(&self.module.node(nid).kind)
                .is_some_and(|lp| var_name(&lp.out_slice).as_deref() == Some(out.as_str()))
        });
        if !rewrites_out || count_var_uses(self.module, fallback).get(&out).copied() != Some(1) {
            return None;
        }
        Some(ChunkPlan {
            var: var.clone(),
            n_reg: n_reg.clone(),
            body: (**body).clone(),
            fast: f,
            fallback,
        })
    }

    /// ¿Ningún nodo de la región puede atrapar? (conservador: ante la duda, no).
    fn region_cannot_trap(&self, rid: RegionId) -> bool {
        let reg = self.module.region(rid);
        let mut has_index = false;
        for &nid in &reg.nodes {
            for_each_expr_in_kind(&self.module.node(nid).kind, &mut |e| {
                has_index |= expr_has_index(e)
            });
        }
        for e in terminator_exprs(&reg.term) {
            has_index |= expr_has_index(e);
        }
        if has_index {
            return false;
        }
        reg.nodes.iter().all(|&nid| match &self.module.node(nid).kind {
            NodeKind::Const { .. } | NodeKind::SliceLen { .. } | NodeKind::FieldGet { .. } => true,
            NodeKind::PrimOp { name, sem, .. } => primop_cannot_trap(name, sem.as_ref()),
            NodeKind::Cast { target_ty, .. } => match target_ty {
                // entero/flotante -> entero puede no ser representable salvo con `sat`.
                TypeExpr::Int { sem, .. } => *sem == IntSem::Sat,
                _ => true,
            },
            NodeKind::Gamma {
                then_region,
                else_region,
                ..
            } => self.region_cannot_trap(*then_region) && self.region_cannot_trap(*else_region),
            NodeKind::Fold { body, .. } | NodeKind::ThetaWhile { body, .. } => self.region_cannot_trap(*body),
            _ => false,
        })
    }

    fn gen_chunked(&mut self, b: &mut Body, cp: &ChunkPlan, chunk: u64) -> LResult<Vec<V>> {
        let acc_ty = cp.fast.lp.acc_ty.clone();
        let init = match (&cp.fast.lp.init, &acc_ty) {
            (Some(e), Some(t)) => Some(self.eval_scalar(b, e, Some(t))?.0),
            _ => None,
        };
        let k = self.id();
        let (l_fast_done, l_fb, l_merge) = (
            format!("cfastdone{k}"),
            format!("cfb{k}"),
            format!("cmerge{k}"),
        );

        let fast_acc: Option<String> = if self.parallel_ok(b, &cp.fast.lp) {
            // Con hilos: CHUNK-ABORT dentro de cada hilo (una sola pasada por los datos).
            // Cada hilo recorre su rango por bloques: guarda del bloque y ruta rápida
            // sobre el bloque aún en L1. Si algún bloque falla, marca `abort` y, al
            // terminar todos, se ejecuta el *fallback* completo, que reescribe `out`.
            let abort = self.tmp("abort");
            let _ = writeln!(b.entry_allocas, "  {abort} = alloca i8");
            emit(b, format!("store i8 0, ptr {abort}"));
            let pinit = match (&init, &cp.fast.lp.kind, &acc_ty) {
                (Some(i), LoopKind::Reduce(op), Some(t)) => Some((i.clone(), t.clone(), *op)),
                _ => None,
            };
            let base = if self.region_has_fold(cp.fast.lp.body) { 16 } else { 4096 };
            let total = cp.n_reg.clone();
            let exact = pinit.is_none() && !self.region_relaxed_float(cp.fast.lp.body);
            let grain = self.par_grain(b, &cp.fast.lp, &total, base, chunk, exact);
            let pv = self
                .outline(
                    b,
                    Kernel::Chunked {
                        cp: Box::new(cp.clone()),
                        chunk,
                        abort: abort.clone(),
                    },
                    &total,
                    pinit,
                    grain,
                )?
                .ok_or_else(|| self.err("parallel chunked fast path could not be outlined"))?;
            let ab = self.tmp("ab");
            let failed = self.tmp("failed");
            emit(b, format!("{ab} = load i8, ptr {abort}"));
            emit(b, format!("{failed} = icmp ne i8 {ab}, 0"));
            emit(b, format!("br i1 {failed}, label %{l_fb}, label %{l_fast_done}"));
            block(b, &l_fast_done);
            match pv {
                Some(V::S(r, _)) => Some(r),
                _ => None,
            }
        } else {
            let n = cp.n_reg.clone();
            self.chunk_loop(b, cp, chunk, init, &l_fast_done, &l_fb, ("0", &n), None)?
        };
        let fast_end = b.cur.clone();
        let mut fast_vals = vec![V::Tok; cp.fast.n_results];
        if let (Some((pos, ty)), Some(r)) = (&cp.fast.acc_pos, fast_acc) {
            fast_vals[*pos] = V::S(r, ty.clone());
        }
        emit(b, format!("br label %{l_merge}"));

        block(b, &l_fb);
        let fb_vals = self.gen_region(b, cp.fallback)?;
        let fb_end = b.cur.clone();
        emit(b, format!("br label %{l_merge}"));
        block(b, &l_merge);
        self.merge(b, fast_vals, &fast_end, fb_vals, &fb_end)
    }

    /// Bucle de bloques `[cs, ce)`: guarda del bloque y, si vale, la ruta rápida sobre
    /// el bloque (aún en L1) continuando el acumulador; si no vale, salta a `l_fb`.
    /// Termina en el bloque `l_done` con el acumulador final.
    #[allow(clippy::too_many_arguments)]
    fn chunk_loop(
        &mut self,
        b: &mut Body,
        cp: &ChunkPlan,
        chunk: u64,
        init: Option<String>,
        l_done: &str,
        l_fb: &str,
        range: (&str, &str),
        abort: Option<&str>,
    ) -> LResult<Option<String>> {
        let acc_lt = match &cp.fast.lp.acc_ty {
            Some(t) => Some(self.lty(t)?),
            None => None,
        };
        let inits: Vec<(String, &'static str)> = match (&init, acc_lt) {
            (Some(i), Some(lt)) => vec![(i.clone(), lt)],
            _ => vec![],
        };
        let (lo, n) = (range.0.to_string(), range.1.to_string());
        let k = self.id();
        let (l_ph, l_loop, l_latch, l_fast) = (
            format!("cph{k}"),
            format!("chunk{k}"),
            format!("clatch{k}"),
            format!("cfast{k}"),
        );
        let empty = self.tmp("cempty");
        emit(b, format!("{empty} = icmp uge i64 {lo}, {n}"));
        let pre = b.cur.clone();
        emit(b, format!("br i1 {empty}, label %{l_done}, label %{l_ph}"));
        block(b, &l_ph);
        emit(b, format!("br label %{l_loop}"));
        block(b, &l_loop);
        let cs = format!("%cs{k}");
        let ce = format!("%ce{k}");
        emit(b, format!("{cs} = phi i64 [ {lo}, %{l_ph} ], [ {ce}, %{l_latch} ]"));
        let acc_phi = format!("%cacc{k}");
        let acc_next = format!("%caccn{k}");
        if let Some((i, lt)) = inits.first() {
            emit(b, format!("{acc_phi} = phi {lt} [ {i}, %{l_ph} ], [ {acc_next}, %{l_latch} ]"));
        }
        let cand = self.tmp("cand");
        let clt = self.tmp("clt");
        emit(b, format!("{cand} = add nuw i64 {cs}, {chunk}"));
        emit(b, format!("{clt} = icmp ult i64 {cand}, {n}"));
        emit(b, format!("{ce} = select i1 {clt}, i64 {cand}, i64 {n}"));
        let running = inits.first().map(|_| acc_phi.clone());
        if let Some(gh) = self.eager_guard_hoists(b, &cp.var, &cp.body) {
            // Guarda y ruta rápida fusionadas en una sola pasada por el bloque: la ruta
            // rápida se ejecuta especulativamente (no puede atrapar, por CHUNK-ABORT) y,
            // si la guarda del bloque falla, su resultado se descarta.
            let (fv, ok) = self.gen_slice_loop_g(
                b,
                &cp.fast.lp,
                Some(&cs),
                Some(&ce),
                running,
                Some((&cp.var, &cp.body, gh)),
            )?;
            let mut ok = ok.expect("guarded loop returns its guard");
            if let Some(flag) = abort {
                let ab = self.tmp("ab");
                let live = self.tmp("live");
                let ok2 = self.tmp("ok");
                emit(b, format!("{ab} = load atomic i8, ptr {flag} monotonic, align 1"));
                emit(b, format!("{live} = icmp eq i8 {ab}, 0"));
                emit(b, format!("{ok2} = and i1 {live}, {ok}"));
                ok = ok2;
            }
            if let (Some(V::S(x, _)), Some((_, lt))) = (&fv, inits.first()) {
                emit(b, format!("{acc_next} = {}", copy_instr(lt, x)));
            }
            emit(b, format!("br i1 {ok}, label %{l_latch}, label %{l_fb}"));
            let _ = &l_fast;
        } else {
            let mut ok = self.gen_forall_range(b, &cp.var, &cp.body, &cs, &ce)?;
            if let Some(flag) = abort {
                // Otro hilo ya falló: no hace falta seguir (el resultado será el fallback).
                let ab = self.tmp("ab");
                let live = self.tmp("live");
                let ok2 = self.tmp("ok");
                emit(b, format!("{ab} = load atomic i8, ptr {flag} monotonic, align 1"));
                emit(b, format!("{live} = icmp eq i8 {ab}, 0"));
                emit(b, format!("{ok2} = and i1 {live}, {ok}"));
                ok = ok2;
            }
            emit(b, format!("br i1 {ok}, label %{l_fast}, label %{l_fb}"));
            block(b, &l_fast);
            let fv = self.gen_slice_loop(b, &cp.fast.lp, Some(&cs), Some(&ce), running)?;
            if let (Some(V::S(x, _)), Some((_, lt))) = (&fv, inits.first()) {
                // Nombre fijo para el `phi` de la cabecera.
                emit(b, format!("{acc_next} = {}", copy_instr(lt, x)));
            }
            emit(b, format!("br label %{l_latch}"));
        }
        block(b, &l_latch);
        let fin = self.tmp("cfin");
        emit(b, format!("{fin} = icmp eq i64 {ce}, {n}"));
        emit(b, format!("br i1 {fin}, label %{l_done}, label %{l_loop}"));
        block(b, l_done);
        match inits.first() {
            Some((i, lt)) => {
                let r = self.tmp("cres");
                emit(b, format!("{r} = phi {lt} [ {i}, %{pre} ], [ {acc_next}, %{l_latch} ]"));
                Ok(Some(r))
            }
            None => Ok(None),
        }
    }

    // -----------------------------------------------------------------------
    // Paralelismo: kernels extraídos + osir_rt_par_for_parts
    // -----------------------------------------------------------------------

    /// Extrae `kernel` a funciones internas y lo reparte en hilos. Devuelve
    /// `Ok(None)` si no se puede extraer (p. ej. captura un elemento de `record`),
    /// y `Ok(Some(acc))` en otro caso (`acc` = resultado combinado si hay reducción).
    fn outline(
        &mut self,
        b: &mut Body,
        kernel: Kernel,
        total: &str,
        init: Option<(String, TypeExpr, ReduceOp)>,
        grain: String,
    ) -> LResult<Option<Option<V>>> {
        self.outline_g(b, kernel, total, init, Some(grain))
    }

    /// Como [`Em::outline`]; con `grain = None` el bucle va a una función aparte
    /// `noinline` que se llama directamente sobre `0..total`, sin runtime. Lo usa la
    /// versión especializada por tamaño con 1 hilo: dentro de la misma función, una
    /// copia hermana del bucle hace que LLVM optimice peor la versión general (con
    /// filas de 4 elementos, 0,52×: docs/07 §5.14, como en §5.8).
    fn outline_g(
        &mut self,
        b: &mut Body,
        kernel: Kernel,
        total: &str,
        init: Option<(String, TypeExpr, ReduceOp)>,
        grain: Option<String>,
    ) -> LResult<Option<Option<V>>> {
        Ok(self.outline_full(b, kernel, total, init, grain, None)?.map(|(v, _)| v))
    }

    /// Como [`Em::outline_g`], y además: con `init_from = Some(p)` cada partición
    /// empieza su acumulador en `p[part]` (en vez de en la identidad), y con
    /// acumulador devuelve también el array de parciales por partición y su número
    /// (`par_compact`: cuenta por partición y luego escribe desde su desplazamiento).
    #[allow(clippy::type_complexity)]
    fn outline_full(
        &mut self,
        b: &mut Body,
        kernel: Kernel,
        total: &str,
        init: Option<(String, TypeExpr, ReduceOp)>,
        grain: Option<String>,
        init_from: Option<String>,
    ) -> LResult<Option<(Option<V>, Option<(String, String)>)>> {
        // 1. Variables libres capturadas.
        let mut free: BTreeSet<String> = BTreeSet::new();
        let mut length_only = None;
        let mut table_field = None;
        match &kernel {
            Kernel::Loop(lp) | Kernel::Tensor(lp, _) | Kernel::Scan(lp, _) | Kernel::Table(lp, _) | Kernel::Gemm { lp, .. } | Kernel::Nibble { lp, .. } => {
                let mut vs = Vec::new();
                if let Some(e) = &lp.in_slice {
                    collect_expr_vars(e, &mut vs);
                }
                collect_expr_vars(&lp.out_slice, &mut vs);
                if let Some(e) = &lp.init {
                    collect_expr_vars(e, &mut vs);
                }
                let mut bound = HashSet::new();
                collect_bound_names(self.module, lp.body, &mut bound);
                let binders: HashSet<String> = [Some(lp.idx_var.clone()), lp.elem_var.clone(), lp.acc_var.clone()]
                    .into_iter()
                    .flatten()
                    .collect();
                for v in count_var_uses(self.module, lp.body).into_keys() {
                    if !bound.contains(&v) && !binders.contains(&v) {
                        vs.push(v);
                    }
                }
                free.extend(vs);
            }
            Kernel::Blocks(bl) => free.extend(bl.free_vars(self.module)),
            Kernel::Segments { lp, .. } => {
                let mut vs = Vec::new();
                collect_expr_vars(&lp.out_slice, &mut vs);
                let (len_e, j) = lp.segment.as_ref().expect("segmented loop");
                collect_expr_vars(len_e, &mut vs);
                if let Some(e) = &lp.spans {
                    collect_expr_vars(e, &mut vs);
                }
                let mut inits: Vec<&Expr> = lp.init.iter().collect();
                inits.extend(lp.extra_accs.iter().map(|(_, e)| e));
                for e in inits {
                    let mut ivs = Vec::new();
                    collect_expr_vars(e, &mut ivs);
                    vs.extend(ivs.into_iter().filter(|v| v != j));
                }
                let mut bound = HashSet::new();
                collect_bound_names(self.module, lp.body, &mut bound);
                let mut binders: HashSet<String> =
                    [Some(lp.idx_var.clone()), lp.elem_var.clone(), lp.acc_var.clone(), Some(j.clone())]
                        .into_iter()
                        .flatten()
                        .collect();
                binders.extend(lp.extra_accs.iter().map(|(v, _)| v.clone()));
                let uses = count_var_uses(self.module, lp.body);
                // Un tramo puede usar la entrada solo para definir el dominio.
                // Si el puntero escapa en el contexto, LLVM conserva incluso
                // el calloc de una entrada local que nadie lee.
                if let Some(e) = &lp.in_slice {
                    if lp.spans.is_some()
                        && let Expr::Var(name) = e
                        && !vs.contains(name)
                        && !uses.contains_key(name)
                        && lp.elem_var.as_ref().is_none_or(|v| !uses.contains_key(v))
                    {
                        length_only = Some(name);
                    }
                    collect_expr_vars(e, &mut vs);
                }
                for v in uses.into_keys() {
                    if !bound.contains(&v) && !binders.contains(&v) {
                        vs.push(v);
                    }
                }
                free.extend(vs);
            }
            Kernel::Chain { ch, .. } => {
                let mut lps = vec![&ch.lp1, &ch.lp2];
                lps.extend(ch.steps.iter().map(|s| match s {
                    auto_chain::Step::Rows { lp, .. } | auto_chain::Step::Segs { lp, .. } => lp,
                }));
                for lp in lps {
                    free.extend(loop_free_vars(self.module, lp));
                }
            }
            Kernel::RowChain { rc } => {
                for lp in &rc.rows {
                    free.extend(loop_free_vars(self.module, lp));
                }
                free.extend(loop_free_vars(self.module, &rc.final_seg));
            }
            Kernel::Chunked { cp, .. } => {
                let mut vs = Vec::new();
                bool_vars(&cp.body, &mut vs);
                free.extend(vs.into_iter().filter(|v| *v != cp.var));
                let lp = &cp.fast.lp;
                let mut vs = Vec::new();
                if let Some(e) = &lp.in_slice {
                    collect_expr_vars(e, &mut vs);
                }
                collect_expr_vars(&lp.out_slice, &mut vs);
                if let Some(e) = &lp.init {
                    collect_expr_vars(e, &mut vs);
                }
                let mut bound = HashSet::new();
                collect_bound_names(self.module, lp.body, &mut bound);
                let binders: HashSet<String> = [Some(lp.idx_var.clone()), lp.elem_var.clone(), lp.acc_var.clone()]
                    .into_iter()
                    .flatten()
                    .collect();
                for v in count_var_uses(self.module, lp.body).into_keys() {
                    if !bound.contains(&v) && !binders.contains(&v) {
                        vs.push(v);
                    }
                }
                free.extend(vs);
            }
        }
        let mut caps: Vec<(String, V)> = Vec::new();
        for name in &free {
            match b.vals.get(name) {
                Some(V::Tok) | Some(V::DeadAlloc) => {}
                Some(V::Rec(..)) | Some(V::RecVal(..)) | None => return Ok(None),
                Some(v) => caps.push((name.clone(), v.clone())),
            }
        }

        // 2. Kernel `alwaysinline` con los atributos `noalias` del plan.
        let id = self.id();
        let kname = format!("@{}.k{id}", self.fname);
        let wname = format!("@{}.w{id}", self.fname);
        let acc_lt = match &init {
            Some((_, t, _)) => Some(self.lty(t)?),
            None => None,
        };
        let mut kb = Body {
            len_of: b.len_of.clone(),
            depth: 1,
            ..Body::default()
        };
        // Registros de fuera → del kernel. Un escalar capturado que es la longitud de un
        // slice capturado usa la del kernel, y los hechos de índices acotados de los
        // valores capturados pasan al kernel.
        let mut rmap: HashMap<String, String> = HashMap::new();
        for (j, (_, v)) in caps.iter().enumerate() {
            if let V::Slice(sv) = v {
                rmap.insert(sv.len.clone(), format!("%c{j}.len"));
            }
        }
        let slice_lens = rmap.clone();
        for (j, (_, v)) in caps.iter().enumerate() {
            if let V::S(reg, _) = v
                && reg.starts_with('%')
                && !slice_lens.contains_key(reg)
            {
                rmap.insert(reg.clone(), format!("%c{j}"));
            }
        }
        for (outer, inner) in &rmap {
            if let Some(d) = b.idx_defs.get(outer)
                && let Some(t) = d.map(|r| if r.starts_with('%') { rmap.get(r).cloned() } else { Some(r.to_string()) })
            {
                kb.idx_defs.insert(inner.clone(), t);
            }
        }
        let mut kparams = vec!["i64 %lo".to_string(), "i64 %hi".to_string()];
        if let Some(lt) = acc_lt {
            kparams.push(format!("{lt} %init"));
        }
        let mut fields: Vec<&'static str> = Vec::new(); // tipos LLVM del contexto
        let mut field_vals: Vec<String> = Vec::new();
        // In-place graph maps can capture the same private pointer for
        // reading and writing. Pass it once so LLVM sees the exact alias.
        let inplace = self.module.schedules.get(&self.func.name).is_some_and(|p| p.reuse_inplace);
        let mut shared_ptrs = HashMap::<String, String>::new();
        if inplace {
            let mut seen = HashSet::new();
            for (name, v) in &caps {
                if let V::Slice(sv) = v && !sv.attrs.noalias && length_only != Some(name)
                    && let Mem::Scalar(p) = &sv.mem && !seen.insert(p) {
                    shared_ptrs.insert(p.clone(), String::new());
                }
            }
        }
        for (j, (name, v)) in caps.iter().enumerate() {
            match v {
                // Una constante (p. ej. el tamaño de una versión especializada) no viaja
                // en el contexto: el cuerpo la ve como constante y LLVM puede desenrollar.
                V::S(reg, ty) if !reg.starts_with('%') => {
                    kb.vals.insert(name.clone(), V::S(reg.clone(), ty.clone()));
                }
                V::S(reg, ty) if slice_lens.contains_key(reg) => {
                    kb.vals.insert(name.clone(), V::S(slice_lens[reg].clone(), ty.clone()));
                }
                V::S(reg, ty) => {
                    let lt = self.lty(ty)?;
                    let p = format!("%c{j}");
                    kparams.push(format!("{lt} {p}"));
                    fields.push(lt);
                    field_vals.push(reg.clone());
                    kb.vals.insert(name.clone(), V::S(p, ty.clone()));
                }
                V::Slice(sv) => {
                    if matches!(&kernel, Kernel::Table(_, t) if t.name == *name) {
                        table_field = Some(fields.len());
                    }
                    let shared = matches!(&sv.mem, Mem::Scalar(p) if !sv.attrs.noalias && shared_ptrs.contains_key(p));
                    let attrs = if shared { PtrAttrs::default() } else { sv.attrs };
                    let a = attr_str(attrs);
                    let mut new_ptrs = Vec::new();
                    for (q, p) in sv.mem.ptrs().into_iter().enumerate() {
                        if length_only == Some(name) {
                            new_ptrs.push("null".to_string());
                            continue;
                        }
                        let np = format!("%c{j}.{q}");
                        if shared && let Some(previous) = shared_ptrs.get_mut(&p) {
                            if !previous.is_empty() {
                                new_ptrs.push(previous.clone());
                                continue;
                            }
                            previous.clone_from(&np);
                        }
                        kparams.push(format!("ptr {a}{np}"));
                        fields.push("ptr");
                        field_vals.push(p);
                        new_ptrs.push(np);
                    }
                    let nl = format!("%c{j}.len");
                    kparams.push(format!("i64 {nl}"));
                    fields.push("i64");
                    field_vals.push(sv.len.clone());
                    let mut mem = sv.mem.with_ptrs(&new_ptrs);
                    if let Some(x) = sv.mem.extra() {
                        let nx = format!("%c{j}.x");
                        kparams.push(format!("i64 {nx}"));
                        fields.push("i64");
                        field_vals.push(x.to_string());
                        mem = mem.with_extra(&nx);
                    }
                    kb.vals.insert(
                        name.clone(),
                        V::Slice(Rc::new(SliceV {
                            name: sv.name.clone(),
                            elem: sv.elem.clone(),
                            len: nl,
                            mem,
                            attrs,
                            atomic: sv.atomic,
                        })),
                    );
                }
                _ => unreachable!(),
            }
        }
        if let Kernel::Chunked { abort, .. } = &kernel {
            kparams.push("ptr %abort".to_string());
            fields.push("ptr");
            field_vals.push(abort.clone());
        }
        if let Kernel::Segments { res, .. } = &kernel {
            kparams.push("ptr %res".to_string());
            fields.push("ptr");
            field_vals.push(res.clone());
        }
        if let Kernel::Chain { bp, bp2, .. } = &kernel {
            kparams.push("ptr noalias %bp".to_string());
            kparams.push("ptr noalias %bp2".to_string());
            fields.extend(["ptr", "ptr"]);
            field_vals.extend([bp.clone(), bp2.clone()]);
        }
        if let Kernel::Gemm { bp, ap, .. } = &kernel {
            kparams.push("ptr noalias %bp".to_string());
            fields.push("ptr");
            field_vals.push(bp.clone());
            if let Some(ap) = ap {
                kparams.push("ptr noalias %ap".to_string());
                fields.push("ptr");
                field_vals.push(ap.clone());
            }
        }
        if let Kernel::Table(_, table) = &kernel {
            if let auto_table::Operation::Positions {cache, ..} = &table.op {
                kb.position_cache = cache.clone();
            }
            // El llamador ya comprobó las igualdades de longitud de "where".
            if (kb.position_cache.is_some() || matches!(table.op, auto_table::Operation::Histogram { .. }))
                && let Some(n) = self.func.where_clauses.iter().find_map(|c| match c {
                    WhereClause::LenCmp { left, op: CmpOp::Eq, right: LenExpr::Const(n) }
                        if *left == table.name => Some(*n),
                    _ => None,
                })
                && let Some(V::Slice(sv)) = kb.vals.get_mut(&table.name)
            {
                Rc::make_mut(sv).len = n.to_string();
            }
            for name in &free {
                if matches!(b.vals.get(name), Some(V::Tok)) {
                    kb.vals.insert(name.clone(), V::Tok);
                }
            }
        }
        block(&mut kb, "entry");
        let kres: Option<String> = match &kernel {
            Kernel::Loop(lp) | Kernel::Scan(lp, _) | Kernel::Table(lp, _) => {
                let init_reg = acc_lt.map(|_| "%init".to_string());
                match self.gen_slice_loop(&mut kb, lp, Some("%lo"), Some("%hi"), init_reg)? {
                    Some(V::S(r, _)) => Some(r),
                    _ => None,
                }
            }
            Kernel::Segments { lp, res_ty, .. } => {
                // Segmentos `%lo..%hi`. Los valores iniciales del bucle de segmentos son
                // los del segmento `%lo`, que este hilo recorre de todos modos. Si el
                // último segmento es el de todo el bucle, sus acumuladores van a `%res`.
                let (l, n) = self.seg_len_and_total(&mut kb, lp)?;
                let nseg = self.seg_count(&mut kb, &n, &l);
                let inits = self.seg_inits(&mut kb, lp, "%lo")?;
                let lts = inits.iter().map(|(r, t)| Ok((r.clone(), self.lty(t)?))).collect::<LResult<Vec<_>>>()?;
                let fin = self.seg_loop(&mut kb, lp, &l, &n, "%lo", "%hi", lts)?;
                let last = self.tmp("seglast");
                let k = self.id();
                let (l_st, l_end) = (format!("segst{k}"), format!("segend{k}"));
                emit(&mut kb, format!("{last} = icmp eq i64 %hi, {nseg}"));
                emit(&mut kb, format!("br i1 {last}, label %{l_st}, label %{l_end}"));
                block(&mut kb, &l_st);
                for (q, v) in fin.iter().enumerate() {
                    let V::S(r, t) = v else { return Err(self.err("segment accumulator must be a scalar")) };
                    let lt = self.lty(t)?;
                    let p = self.tmp("segres");
                    emit(&mut kb, format!("{p} = getelementptr inbounds {res_ty}, ptr %res, i32 0, i32 {q}"));
                    emit(&mut kb, format!("store {lt} {r}, ptr {p}"));
                }
                emit(&mut kb, format!("br label %{l_end}"));
                block(&mut kb, &l_end);
                None
            }
            Kernel::Blocks(bl) => {
                self.gen_block_range(&mut kb, bl, "%lo", "%hi")?;
                None
            }
            Kernel::Tensor(lp, spec) => {
                self.tensor_body(&mut kb, lp, *spec)?;
                None
            }
            Kernel::Gemm { lp, g, stage, .. } => {
                match stage {
                    auto_gemm::Stage::PackB => self.gemm_pack_body(&mut kb, lp, g)?,
                    auto_gemm::Stage::PackA => self.gemm_pack_a_body(&mut kb, lp, g)?,
                    auto_gemm::Stage::Direct => self.gemm_direct_body(&mut kb, lp, g)?,
                    auto_gemm::Stage::Tiles if self.gemm_with_sme(g) => self.gemm_tiles_sme_body(&mut kb, lp, g)?,
                    auto_gemm::Stage::Tiles => self.gemm_tiles_body(&mut kb, lp, g)?,
                }
                None
            }
            Kernel::Nibble { lp, n } => {
                self.nibble_body(&mut kb, lp, n)?;
                None
            }
            Kernel::Chain { ch, .. } => {
                self.chain_body(&mut kb, ch)?;
                None
            }
            Kernel::RowChain { rc } => {
                self.row_chain_body(&mut kb, rc)?;
                None
            }
            Kernel::Chunked { cp, chunk, .. } => {
                let init_reg = acc_lt.map(|_| "%init".to_string());
                let r = self.chunk_loop(&mut kb, cp, *chunk, init_reg, "kdone", "kabort", ("%lo", "%hi"), Some("%abort"))?;
                match (&r, acc_lt) {
                    (Some(r), Some(lt)) => emit(&mut kb, format!("ret {lt} {r}")),
                    _ => emit(&mut kb, "ret void"),
                }
                // `kabort`: marca el fallo para el llamador y los demás hilos.
                block(&mut kb, "kabort");
                emit(&mut kb, "store atomic i8 1, ptr %abort monotonic, align 1");
                None
            }
        };
        match (&kres, acc_lt) {
            (Some(r), Some(lt)) => emit(&mut kb, format!("ret {lt} {r}")),
            (None, Some(lt)) if matches!(kernel, Kernel::Chunked { .. }) => emit(&mut kb, format!("ret {lt} %init")),
            _ => emit(&mut kb, "ret void"),
        }
        let kret = acc_lt.unwrap_or("void");
        let inl = if grain.is_some() { "alwaysinline" } else { "noinline" };
        let kheader = format!(
            "define internal {kret} {kname}({}) {inl} nounwind",
            kparams.join(", ")
        );
        let ktext = finish_body(&kb, &kheader);
        self.extra.push_str(&ktext);

        let Some(grain) = grain else {
            // Llamada directa sobre `0..total` con el valor inicial real.
            let mut args = vec!["i64 0".to_string(), format!("i64 {total}")];
            if let (Some((r, _, _)), Some(lt)) = (&init, acc_lt) {
                args.push(format!("{lt} {r}"));
            }
            args.extend(fields.iter().zip(&field_vals).map(|(lt, v)| format!("{lt} {v}")));
            return Ok(Some((
                match (&init, acc_lt) {
                    (Some((_, t, _)), Some(lt)) => {
                        let r = self.tmp("sk");
                        emit(b, format!("{r} = call {lt} {kname}({})", args.join(", ")));
                        Some(V::S(r, t.clone()))
                    }
                    _ => {
                        emit(b, format!("call void {kname}({})", args.join(", ")));
                        None
                    }
                },
                None,
            )));
        };

        // 3. Worker: carga el contexto, llama al kernel y deja su parcial.
        let part_lt = acc_lt.map(|lt| if lt == "i1" { "i8" } else { lt });
        let mut ctx_fields = fields.clone();
        if init_from.is_some() {
            ctx_fields.push("ptr");
        }
        let parts_field = ctx_fields.len();
        if part_lt.is_some() {
            ctx_fields.push("ptr");
        }
        let cty = format!("{{ {} }}", if ctx_fields.is_empty() { "i8".to_string() } else { ctx_fields.join(", ") });
        let mut w = String::new();
        let _ = writeln!(w, "define internal void {wname}(i64 %s, i64 %e, i64 %part, ptr %ctx) nounwind {{");
        let _ = writeln!(w, "entry:");
        let mut call_args = vec!["i64 %s".to_string(), "i64 %e".to_string()];
        if let (Some((_, t, op)), Some(lt)) = (&init, acc_lt) {
            if init_from.is_some() {
                let ij = fields.len();
                let _ = writeln!(w, "  %if.p = getelementptr inbounds {cty}, ptr %ctx, i32 0, i32 {ij}");
                let _ = writeln!(w, "  %if = load ptr, ptr %if.p");
                let _ = writeln!(w, "  %if.s = getelementptr inbounds {lt}, ptr %if, i64 %part");
                let _ = writeln!(w, "  %if.v = load {lt}, ptr %if.s");
                call_args.push(format!("{lt} %if.v"));
            } else {
                call_args.push(format!("{lt} {}", identity(*op, t).ok_or_else(|| self.err("reduction without identity"))?));
            }
        }
        for (j, lt) in fields.iter().enumerate() {
            let _ = writeln!(w, "  %f{j}.p = getelementptr inbounds {cty}, ptr %ctx, i32 0, i32 {j}");
            let _ = writeln!(w, "  %f{j} = load {lt}, ptr %f{j}.p");
            if table_field == Some(j) {
                let _ = writeln!(w, "  %table.len.p = getelementptr inbounds {cty}, ptr %ctx, i32 0, i32 {}", j+1);
                let _ = writeln!(w, "  %table.len = load i64, ptr %table.len.p");
                if let Kernel::Table(_, auto_table::Table { op: auto_table::Operation::Histogram { bytes }, .. }) = &kernel {
                    // Filas privadas separadas por múltiplos de 128 bytes.
                    let _ = writeln!(w, "  %table.bytes = mul i64 %table.len, {bytes}");
                    let _ = writeln!(w, "  %table.round = add i64 %table.bytes, 127");
                    let _ = writeln!(w, "  %table.stride = and i64 %table.round, -128");
                    let _ = writeln!(w, "  %table.offset = mul i64 %part, %table.stride");
                    let _ = writeln!(w, "  %table = getelementptr i8, ptr %f{j}, i64 %table.offset");
                } else {
                    let _ = writeln!(w, "  %table.offset = mul i64 %part, %table.len");
                    let cell = if kb.position_cache.is_some() { "i64" } else { "i32" };
                    let _ = writeln!(w, "  %table = getelementptr {cell}, ptr %f{j}, i64 %table.offset");
                }
                call_args.push("ptr %table".into());
            } else {
                call_args.push(format!("{lt} %f{j}"));
            }
        }
        match (acc_lt, part_lt) {
            (Some(lt), Some(plt)) => {
                let pj = parts_field;
                let _ = writeln!(w, "  %r = call {lt} {kname}({})", call_args.join(", "));
                let _ = writeln!(w, "  %parts.p = getelementptr inbounds {cty}, ptr %ctx, i32 0, i32 {pj}");
                let _ = writeln!(w, "  %parts = load ptr, ptr %parts.p");
                let _ = writeln!(w, "  %slot = getelementptr inbounds {plt}, ptr %parts, i64 %part");
                if lt == "i1" {
                    let _ = writeln!(w, "  %rz = zext i1 %r to i8");
                    let _ = writeln!(w, "  store i8 %rz, ptr %slot");
                } else {
                    let _ = writeln!(w, "  store {lt} %r, ptr %slot");
                }
            }
            _ => {
                let _ = writeln!(w, "  call void {kname}({})", call_args.join(", "));
            }
        }
        let _ = writeln!(w, "  ret void\n}}\n");
        self.extra.push_str(&w);

        // 4. Llamador: contexto en pila, reparto y combinación ordenada de parciales.
        let pool = if self.plan.dynamic_devices { "osir_rt_auto_parts" } else { "osir_rt_par_for_parts" };
        self.decl(format!("declare i64 @{pool}(i64, i64, i64, ptr, ptr)"));
        let ctx = self.tmp("ctx");
        let _ = writeln!(b.entry_allocas, "  {ctx} = alloca {cty}");
        for (j, (lt, v)) in fields.iter().zip(&field_vals).enumerate() {
            let p = self.tmp("cf");
            emit(b, format!("{p} = getelementptr inbounds {cty}, ptr {ctx}, i32 0, i32 {j}"));
            emit(b, format!("store {lt} {v}, ptr {p}"));
        }
        if let Some(src) = &init_from {
            let p = self.tmp("cf");
            emit(b, format!("{p} = getelementptr inbounds {cty}, ptr {ctx}, i32 0, i32 {}", fields.len()));
            emit(b, format!("store ptr {src}, ptr {p}"));
        }
        let parts = if let Some(plt) = part_lt {
            let parts = self.tmp("parts");
            // En modo automático cada acelerador puede añadir un parcial.
            let slots = MAX_PARTS + if self.plan.dynamic_devices { 2 } else { 0 };
            let _ = writeln!(b.entry_allocas, "  {parts} = alloca [{slots} x {plt}]");
            let p = self.tmp("cf");
            emit(b, format!("{p} = getelementptr inbounds {cty}, ptr {ctx}, i32 0, i32 {parts_field}"));
            emit(b, format!("store ptr {parts}, ptr {p}"));
            Some(parts)
        } else {
            None
        };
        if let Kernel::Table(lp, table) = &kernel {
            let field = table_field.expect("captured position table");
            let slot = self.tmp("table");
            emit(b, format!("{slot} = getelementptr inbounds {cty}, ptr {ctx}, i32 0, i32 {field}"));
            let (block_size, cached) = match &table.op {
                auto_table::Operation::Histogram { bytes } => {
                    self.decl("declare void @osir_rt_histogram(i64, i64, ptr, ptr, ptr, i64, i64)".into());
                    emit(b, format!("call void @osir_rt_histogram(i64 {total}, i64 {}, ptr {wname}, ptr {ctx}, ptr {slot}, i64 {}, i64 {bytes})", self.plan.cpu_threads, table.len));
                    return Ok(Some((None, None)));
                }
                auto_table::Operation::Positions { block, cache } => (*block, cache.is_some()),
            };
            if cached {
                self.decl("declare i32 @osir_rt_table_cached(i64, i64, i64, ptr, ptr, ptr, i64)".into());
                let status = self.tmp("cached");
                let ok = self.tmp("ready");
                let slow = self.lbl("original");
                let done = self.lbl("done");
                emit(b, format!("{status} = call i32 @osir_rt_table_cached(i64 {total}, i64 {}, i64 {}, ptr {wname}, ptr {ctx}, ptr {slot}, i64 {})", self.plan.cpu_threads, block_size, table.len));
                emit(b, format!("{ok} = icmp ne i32 {status}, 0"));
                emit(b, format!("br i1 {ok}, label %{done}, label %{slow}"));
                block(b, &slow);
                // Las definiciones locales de la ruta original no dominan la unión.
                let saved = b.vals.clone();
                self.gen_slice_loop(b, lp, None, None, None)?;
                b.vals = saved;
                emit(b, format!("br label %{done}"));
                block(b, &done);
                return Ok(Some((None, None)));
            }
            self.decl("declare void @osir_rt_table(i64, i64, i64, ptr, ptr, ptr, i64, ptr)".into());
            let ends = parts.as_deref().unwrap_or("null");
            emit(b, format!("call void @osir_rt_table(i64 {total}, i64 {}, i64 {}, ptr {wname}, ptr {ctx}, ptr {slot}, i64 {}, ptr {ends})", self.plan.cpu_threads, block_size, table.len));
            let result = parts.map(|p| {
                let r = self.tmp("cursor");
                emit(b, format!("{r} = load i64, ptr {p}"));
                V::S(r, TypeExpr::u64_wrap())
            });
            return Ok(Some((result, None)));
        }
        if let Kernel::Scan(_, scan) = &kernel {
            let (initial, ty, _) = init.as_ref().expect("scan accumulator");
            let lt = self.lty(ty)?;
            let bytes = bit_width(lt) / 8;
            let seeds = init_from.as_ref().expect("scan seeds");
            let parts = parts.as_ref().expect("scan summaries");
            let threads = self.plan.cpu_threads;
            let kind = scan.kind as u32;
            let replay = i32::from(scan.replay);
            emit(b, format!("store {lt} {initial}, ptr {seeds}"));
            let args = format!("i64 {total}, i64 {threads}, i64 {grain}, ptr {wname}, ptr {ctx}, ptr {seeds}, ptr {parts}, i32 {bytes}");
            if let Some(input) = &scan.sum_input {
                self.decl("declare void @osir_rt_scan_sum(i64, i64, i64, ptr, ptr, ptr, ptr, i32, ptr)".into());
                emit(b, format!("call void @osir_rt_scan_sum({args}, ptr {input})"));
            } else {
                self.decl("declare void @osir_rt_scan(i64, i64, i64, ptr, ptr, ptr, ptr, i32, i32, i32)".into());
                emit(b, format!("call void @osir_rt_scan({args}, i32 {kind}, i32 {replay})"));
            }
            let r = self.tmp("scan");
            emit(b, format!("{r} = load {lt}, ptr {parts}"));
            return Ok(Some((Some(V::S(r, ty.clone())), None)));
        }
        let np = self.tmp("np");
        let dispatch = if self.plan.dynamic_devices
            && let Kernel::Loop(lp) = &kernel
        {
            self.device_dispatch(b, lp, &caps, init_from.as_deref().or(parts.as_deref()), &wname, total)?
        } else if self.plan.dynamic_devices
            && let Kernel::Blocks(bl) = &kernel
        {
            self.device_blocks(b, bl, &caps, total)?
        } else {
            None
        };
        let args = format!("i64 {total}, i64 {}, i64 {grain}, ptr {wname}, ptr {ctx}", self.plan.cpu_threads);
        let affinity = self.plan.cpu_schedule.map_or(self.plan.affinity, |s| s.affinity);
        let placement = match affinity {
            CpuAffinity::System => 0,
            CpuAffinity::L3 => 1,
            CpuAffinity::Spread => 2,
        };
        if let Some((extra, gcnt_flush)) = dispatch {
            if let Some(s) = self.module.schedules.get(&self.func.name)
                && (s.device_bytes.is_some() || s.gpu_share.is_some())
                && let Kernel::Loop(lp) = &kernel
                && matches!(lp.kind, LoopKind::Map | LoopKind::For)
            {
                let limit = s.device_bytes.unwrap_or(0);
                let share = s.gpu_share.map_or(-1, |q|q as i32);
                self.decl("declare i64 @osir_rt_loop_cached(i64, i64, i64, ptr, ptr, ptr, i64, ptr, ptr, ptr, ptr, i64, i64, i64, i64, i32)".into());
                emit(b, format!("{np} = call i64 @osir_rt_loop_cached({args}, {extra}, i64 {limit}, i32 {share})"));
            } else {
                emit(b, format!("{np} = call i64 @osir_rt_loop({args}, {extra})"));
            }
            if let Some(flush) = gcnt_flush {
                self.emit_gpu_count_flush(b, flush);
            }
        } else if self.plan.ranges != Default::default()
            && !self.plan.dynamic_devices && self.plan.cpu_schedule.is_none()
            && let Kernel::Loop(lp) = &kernel
            && matches!(lp.kind, LoopKind::Map | LoopKind::For)
            && !self.region_relaxed_float(lp.body)
        {
            let r = self.plan.ranges;
            let args = format!("{args}, i64 {}, i64 {}, i64 {}", r.partition, r.group, r.batch);
            if affinity == CpuAffinity::System {
                self.decl("declare i64 @osir_rt_grouped_parts(i64, i64, i64, ptr, ptr, i64, i64, i64)".into());
                emit(b, format!("{np} = call i64 @osir_rt_grouped_parts({args})"));
            } else {
                self.decl("declare i64 @osir_rt_grouped_affinity(i64, i64, i64, ptr, ptr, i64, i64, i64, i32)".into());
                emit(b, format!("{np} = call i64 @osir_rt_grouped_affinity({args}, i32 {placement})"));
            }
        } else if affinity != CpuAffinity::System && !self.plan.dynamic_devices {
            self.decl("declare i64 @osir_rt_affinity_parts(i64, i64, i64, ptr, ptr, i32)".into());
            emit(b, format!("{np} = call i64 @osir_rt_affinity_parts({args}, i32 {placement})"));
        } else {
            emit(b, format!("{np} = call i64 @{pool}({args})"));
        }
        let (Some((init_r, acc_ty, op)), Some(parts), Some(plt), Some(lt)) = (init, parts, part_lt, acc_lt) else {
            return Ok(Some((None, None)));
        };
        let f = self.loop_begin(b, "0", &np, "i64", false, &[(init_r, lt)], &[], self.module.functions_body_of(&self.fname));
        let slot = self.tmp("slot");
        emit(b, format!("{slot} = getelementptr inbounds {plt}, ptr {parts}, i64 {}", f.iv));
        let pv = self.tmp("pv");
        emit(b, format!("{pv} = load {plt}, ptr {slot}"));
        let pvv = if lt == "i1" {
            let t = self.tmp("pb");
            emit(b, format!("{t} = icmp ne i8 {pv}, 0"));
            t
        } else {
            pv
        };
        let phi = f.accs[0].0.clone();
        let next = self.reduce(b, op, &acc_ty, &phi, &pvv)?;
        let res = self.loop_end(b, f, &[next]);
        Ok(Some((Some(V::S(res[0].clone(), acc_ty)), Some((parts, np)))))
    }

    /// `par_compact`. Con hilos: una pasada paralela cuenta lo marcado en cada
    /// partición, se comprueba que cabe en `out`, la suma acumulada da dónde empieza
    /// cada partición y otra pasada paralela (con las mismas particiones) escribe. En
    /// serie: si `out` es al menos tan largo como la entrada, una sola pasada; si no,
    /// primero se cuenta. Así nunca se escribe nada cuando lo marcado no cabe.
    fn gen_compact(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<V> {
        let in_e = lp.in_slice.clone().ok_or_else(|| self.err("`par_compact` without input"))?;
        let n = self.slice_of(b, &in_e)?.len.clone();
        let cap = self.slice_of(b, &lp.out_slice)?.len.clone();
        if !(self.plan.cpu_threads > 1 && b.depth == 0) {
            return self.gen_compact_serial(b, lp, &n, &cap);
        }
        // Con menos de dos particiones las dos pasadas no se reparten: en serie.
        let exact = !self.region_relaxed_float(lp.body);
        let grain = self.par_grain(b, lp, &n, 4096, 1, exact);
        let two = self.tmp("cgr2");
        let small = self.tmp("csmall");
        emit(b, format!("{two} = shl i64 {grain}, 1"));
        emit(b, format!("{small} = icmp ult i64 {n}, {two}"));
        let k = self.id();
        let (l_par, l_ser, l_join) = (format!("cpar{k}"), format!("cser{k}"), format!("cjoin{k}"));
        emit(b, format!("br i1 {small}, label %{l_ser}, label %{l_par}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        block(b, &l_par);
        let u64t = TypeExpr::u64_wrap();
        let count_lp = LoopParts { kind: LoopKind::Compact { write: false }, ..lp.clone() };
        let write_lp = LoopParts { kind: LoopKind::Compact { write: true }, ..lp.clone() };
        let init = Some(("0".to_string(), u64t.clone(), ReduceOp::Add));
        let Some((Some(V::S(total, _)), Some((parts, np)))) =
            self.outline_full(b, Kernel::Loop(count_lp), &n, init.clone(), Some(grain.clone()), None)?
        else {
            return Err(self.err("`par_compact`: the count pass could not be outlined"));
        };
        let ok = self.tmp("cfit");
        emit(b, format!("{ok} = icmp ule i64 {total}, {cap}"));
        self.trap_unless(b, &ok);
        // Suma acumulada exclusiva de los recuentos, en su sitio.
        let body_of = self.module.functions_body_of(&self.fname);
        let f = self.loop_begin(b, "0", &np, "i64", false, &[("0".to_string(), "i64")], &[], body_of);
        let slot = self.tmp("cslot");
        let c = self.tmp("ccnt");
        let next = self.tmp("coff");
        emit(b, format!("{slot} = getelementptr inbounds i64, ptr {parts}, i64 {}", f.iv));
        emit(b, format!("{c} = load i64, ptr {slot}"));
        emit(b, format!("store i64 {}, ptr {slot}", f.accs[0].0));
        emit(b, format!("{next} = add i64 {}, {c}", f.accs[0].0));
        self.loop_end(b, f, &[next]);
        if self.plan.dynamic_devices {
            // Centinela tras los desplazamientos: final del último bloque.
            let end = self.tmp("compact_end");
            emit(b, format!("{end} = getelementptr inbounds i64, ptr {parts}, i64 {np}"));
            emit(b, format!("store i64 {total}, ptr {end}"));
        }
        self.outline_full(b, Kernel::Loop(write_lp), &n, init, Some(grain), Some(parts))?
            .ok_or_else(|| self.err("`par_compact`: the write pass could not be outlined"))?;
        let e_par = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        block(b, &l_ser);
        let V::S(r_ser, _) = self.gen_compact_serial(b, lp, &n, &cap)? else {
            return Err(self.err("`par_compact` without result"));
        };
        let e_ser = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        block(b, &l_join);
        let r = self.tmp("cn");
        emit(b, format!("{r} = phi i64 [ {total}, %{e_par} ], [ {r_ser}, %{e_ser} ]"));
        Ok(V::S(r, u64t))
    }

    /// Un `theta_seq` cuyo cuerpo (o una región anidada) lee su propia salida.
    fn loop_reads_out(&self, lp: &LoopParts) -> bool {
        match (&lp.kind, &lp.out_slice) {
            // Un `par_for` de un `par_blocks` puede leer lo que va a pisar.
            (LoopKind::Seq | LoopKind::For, Expr::Var(o)) => self.region_reads(lp.body, o),
            _ => false,
        }
    }

    /// La región o una anidada lee `name[...]`.
    fn region_reads(&self, rid: RegionId, name: &str) -> bool {
        fn reads(e: &Expr, name: &str) -> bool {
            match e {
                Expr::Index(b, i) => matches!(&**b, Expr::Var(v) if v == name) || reads(b, name) || reads(i, name),
                Expr::Field(b, _) => reads(b, name),
                _ => false,
            }
        }
        let reg = self.module.region(rid);
        if terminator_exprs(&reg.term).into_iter().any(|e| reads(e, name)) {
            return true;
        }
        reg.nodes.iter().any(|&nid| {
            let k = &self.module.node(nid).kind;
            let mut hit = false;
            for_each_expr_in_kind(k, &mut |e| hit |= reads(e, name));
            hit || child_regions(k).into_iter().any(|c| self.region_reads(c, name))
        })
    }

    /// Quita de `lp` los acumuladores que son tokens de estado (su valor inicial es un
    /// `V::Tok`) y liga su variable a `V::Tok`. Devuelve, por acumulador, si era token.
    fn strip_token_accs(&mut self, b: &mut Body, lp: LoopParts) -> (LoopParts, Vec<bool>) {
        let mut all: Vec<(String, Expr)> = lp.acc_var.iter().cloned().zip(lp.init.iter().cloned()).collect();
        all.extend(lp.extra_accs.iter().cloned());
        let toks: Vec<bool> =
            all.iter().map(|(_, e)| matches!(e, Expr::Var(v) if matches!(b.vals.get(v), Some(V::Tok)))).collect();
        if !toks.contains(&true) {
            return (lp, toks);
        }
        let mut kept = Vec::new();
        for ((v, e), t) in all.into_iter().zip(&toks) {
            if *t {
                b.vals.insert(v, V::Tok);
            } else {
                kept.push((v, e));
            }
        }
        let mut it = kept.into_iter();
        let first = it.next();
        let lp = LoopParts {
            acc_var: first.as_ref().map(|(v, _)| v.clone()),
            init: first.map(|(_, e)| e),
            extra_accs: it.collect(),
            ..lp
        };
        (lp, toks)
    }

    /// `L` (evaluado) y la longitud de la entrada de un `theta_seq` por segmentos.
    fn seg_len_and_total(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<(String, String)> {
        let (len_e, _) = lp.segment.as_ref().ok_or_else(|| self.err("loop without segments"))?;
        let (l, _) = self.eval_scalar(b, len_e, Some(&TypeExpr::u64_wrap()))?;
        let in_e = lp.in_slice.clone().ok_or_else(|| self.err("`theta_seq` without input"))?;
        let n = self.slice_of(b, &in_e)?.len.clone();
        Ok((l, n))
    }

    /// Número de segmentos, `ceil(n / L)`, con `L > 0` (lo comprueba quien llama).
    fn seg_count(&mut self, b: &mut Body, n: &str, l: &str) -> String {
        let (q, r, nz, z, c) = (self.tmp("segq"), self.tmp("segr"), self.tmp("segnz"), self.tmp("segz"), self.tmp("nseg"));
        emit(b, format!("{q} = udiv i64 {n}, {l}"));
        emit(b, format!("{r} = urem i64 {n}, {l}"));
        emit(b, format!("{nz} = icmp ne i64 {r}, 0"));
        emit(b, format!("{z} = zext i1 {nz} to i64"));
        emit(b, format!("{c} = add i64 {q}, {z}"));
        c
    }

    /// Valores iniciales de los acumuladores con `%j = j`.
    fn seg_inits(&mut self, b: &mut Body, lp: &LoopParts, j_val: &str) -> LResult<Vec<(String, TypeExpr)>> {
        let (_, j) = lp.segment.clone().expect("segmented loop");
        let saved = b.vals.get(&j).cloned();
        b.vals.insert(j.clone(), V::S(j_val.to_string(), TypeExpr::u64_wrap()));
        let mut exprs: Vec<Expr> = lp.init.iter().cloned().collect();
        exprs.extend(lp.extra_accs.iter().map(|(_, e)| e.clone()));
        let mut out = Vec::new();
        for e in &exprs {
            out.push(self.eval_scalar(b, e, None)?);
        }
        match saved {
            Some(v) => b.vals.insert(j.clone(), v),
            None => b.vals.remove(&j),
        };
        Ok(out)
    }

    /// Bucle de segmentos `lo..hi`: en cada uno, `%j` = número de segmento, los
    /// acumuladores se evalúan de nuevo y el bucle de elementos recorre
    /// `j*L..min(j*L + L, n)`. Devuelve los acumuladores finales del último segmento
    /// recorrido (`inits` si no hay ninguno).
    #[allow(clippy::too_many_arguments)]
    fn seg_loop(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        l: &str,
        n: &str,
        lo: &str,
        hi: &str,
        inits: Vec<(String, &'static str)>,
    ) -> LResult<Vec<V>> {
        let (_, j) = lp.segment.clone().expect("segmented loop");
        let inner = LoopParts { segment: None, ..lp.clone() };
        let f = self.loop_begin(b, lo, hi, "i64", false, &inits, &[], lp.body);
        let saved = b.vals.get(&j).cloned();
        b.vals.insert(j.clone(), V::S(f.iv.clone(), TypeExpr::u64_wrap()));
        let (s0, e0, e1) = (self.tmp("seglo"), self.tmp("segend"), self.tmp("seghi"));
        emit(b, format!("{s0} = mul nuw i64 {}, {l}", f.iv));
        emit(b, format!("{e0} = add nuw i64 {s0}, {l}"));
        self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
        emit(b, format!("{e1} = call i64 @llvm.umin.i64(i64 {e0}, i64 {n})"));
        b.depth += 1;
        // El patrón de tramos necesita conocer el tamaño y el índice del segmento.
        let first = if lp.spans.is_some() {
            self.gen_span_loop(b, lp, Some(&s0), Some(&e1))?
        } else {
            self.gen_slice_loop(b, &inner, Some(&s0), Some(&e1), None)?
        };
        b.depth -= 1;
        let mut vals: Vec<V> = first.into_iter().collect();
        vals.append(&mut self.loop_extra);
        let mut nexts = Vec::new();
        let mut tys = Vec::new();
        for v in &vals {
            let V::S(r, t) = v else { return Err(self.err("segment accumulator must be a scalar")) };
            nexts.push(r.clone());
            tys.push(t.clone());
        }
        let res = self.loop_end(b, f, &nexts);
        match saved {
            Some(v) => b.vals.insert(j.clone(), v),
            None => b.vals.remove(&j),
        };
        Ok(res.into_iter().zip(tys).map(|(r, t)| V::S(r, t)).collect())
    }

    /// `theta_seq` por segmentos. Los acumuladores con `%j = 0` se evalúan siempre
    /// (son el resultado si no hay elementos). Con hilos y al menos dos particiones de
    /// unos 4 096 elementos, los segmentos se reparten con `osir_rt_par_for_parts`; si
    /// no, un bucle de segmentos en serie.
    fn gen_theta_segmented(&mut self, b: &mut Body, lp: &LoopParts) -> LResult<Vec<V>> {
        let (l, n) = self.seg_len_and_total(b, lp)?;
        // `L == 0` con elementos: atrapa (como dividir por cero).
        let (lz, nz, bad, ok) = (self.tmp("segl0"), self.tmp("segn0"), self.tmp("segbad"), self.tmp("segok"));
        emit(b, format!("{lz} = icmp eq i64 {l}, 0"));
        emit(b, format!("{nz} = icmp ne i64 {n}, 0"));
        emit(b, format!("{bad} = and i1 {lz}, {nz}"));
        emit(b, format!("{ok} = xor i1 {bad}, true"));
        self.trap_unless(b, &ok);
        let ls = self.tmp("segls");
        emit(b, format!("{ls} = select i1 {lz}, i64 1, i64 {l}"));
        let nseg = self.seg_count(b, &n, &ls);
        let init0 = self.seg_inits(b, lp, "0")?;
        let mut lts = Vec::new();
        for (_, t) in &init0 {
            lts.push(self.lty(t)?);
        }
        let serial_inits: Vec<(String, &'static str)> = init0.iter().map(|(r, _)| r.clone()).zip(lts.iter().copied()).collect();
        if !(self.plan.cpu_threads > 1 && b.depth == 0) {
            return self.seg_loop(b, lp, &ls, &n, "0", &nseg, serial_inits);
        }
        // Grano: segmentos por partición para unos 4 096 elementos; en paralelo solo si
        // salen al menos dos particiones.
        let (g0, grain, two, small) = (self.tmp("segg"), self.tmp("seggr"), self.tmp("segg2"), self.tmp("segsmall"));
        self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
        emit(b, format!("{g0} = udiv i64 4096, {ls}"));
        emit(b, format!("{grain} = call i64 @llvm.umax.i64(i64 {g0}, i64 1)"));
        emit(b, format!("{two} = shl i64 {grain}, 1"));
        emit(b, format!("{small} = icmp ult i64 {nseg}, {two}"));
        let k = self.id();
        let (l_par, l_ser, l_join) = (format!("segpar{k}"), format!("segser{k}"), format!("segjoin{k}"));
        emit(b, format!("br i1 {small}, label %{l_ser}, label %{l_par}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        block(b, &l_par);
        // Resultados: estructura con un campo por acumulador, con los de `%j = 0`.
        let res_ty = format!("{{ {} }}", lts.join(", "));
        let res = self.tmp("segres");
        let _ = writeln!(b.entry_allocas, "  {res} = alloca {res_ty}, align 16");
        for (q, (r, t)) in init0.iter().enumerate() {
            let lt = self.lty(t)?;
            let p = self.tmp("segp");
            emit(b, format!("{p} = getelementptr inbounds {res_ty}, ptr {res}, i32 0, i32 {q}"));
            emit(b, format!("store {lt} {r}, ptr {p}"));
        }
        let kernel = Kernel::Segments { lp: lp.clone(), res: res.clone(), res_ty: res_ty.clone() };
        let par_vals: Vec<V> = if self.outline_full(b, kernel, &nseg, None, Some(grain), None)?.is_some() {
            let mut v = Vec::new();
            for (q, (_, t)) in init0.iter().enumerate() {
                let lt = self.lty(t)?;
                let (p, r) = (self.tmp("segp"), self.tmp("segv"));
                emit(b, format!("{p} = getelementptr inbounds {res_ty}, ptr {res}, i32 0, i32 {q}"));
                emit(b, format!("{r} = load {lt}, ptr {p}"));
                v.push(V::S(r, t.clone()));
            }
            v
        } else {
            // Algo del cuerpo no se puede capturar: en serie también aquí.
            self.seg_loop(b, lp, &ls, &n, "0", &nseg, serial_inits.clone())?
        };
        let e_par = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap.clone();
        block(b, &l_ser);
        let ser_vals = self.seg_loop(b, lp, &ls, &n, "0", &nseg, serial_inits)?;
        let e_ser = b.cur.clone();
        emit(b, format!("br label %{l_join}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        block(b, &l_join);
        let mut out = Vec::new();
        for (pv, sv) in par_vals.iter().zip(&ser_vals) {
            let (V::S(a, t), V::S(c, _)) = (pv, sv) else { return Err(self.err("segment accumulator must be a scalar")) };
            let lt = self.lty(t)?;
            let r = self.tmp("segout");
            emit(b, format!("{r} = phi {lt} [ {a}, %{e_par} ], [ {c}, %{e_ser} ]"));
            out.push(V::S(r, t.clone()));
        }
        Ok(out)
    }

    /// `par_compact` en un hilo: una pasada si `out` es al menos tan largo como la
    /// entrada (no puede desbordar) y, si no, contar primero.
    fn gen_compact_serial(&mut self, b: &mut Body, lp: &LoopParts, n: &str, cap: &str) -> LResult<V> {
        let count_lp = LoopParts { kind: LoopKind::Compact { write: false }, ..lp.clone() };
        let write_lp = LoopParts { kind: LoopKind::Compact { write: true }, ..lp.clone() };
        let need = self.tmp("cneed");
        emit(b, format!("{need} = icmp ult i64 {cap}, {n}"));
        let k = self.id();
        let (l_cnt, l_wr) = (format!("ccount{k}"), format!("cwrite{k}"));
        emit(b, format!("br i1 {need}, label %{l_cnt}, label %{l_wr}"));
        let snap = (b.vals.clone(), b.proven.clone(), b.pending.clone(), b.len_of.clone());
        block(b, &l_cnt);
        let Some(V::S(c, _)) = self.gen_slice_loop(b, &count_lp, None, None, None)? else {
            return Err(self.err("`par_compact` count without result"));
        };
        let ok = self.tmp("cfit");
        emit(b, format!("{ok} = icmp ule i64 {c}, {cap}"));
        self.trap_unless(b, &ok);
        emit(b, format!("br label %{l_wr}"));
        (b.vals, b.proven, b.pending, b.len_of) = snap;
        block(b, &l_wr);
        match self.gen_slice_loop(b, &write_lp, None, None, None)? {
            Some(v) => Ok(v),
            None => Err(self.err("`par_compact` without result")),
        }
    }
}

// ---------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------

trait BodyOf {
    fn functions_body_of(&self, fname: &str) -> RegionId;
}

impl BodyOf for Module {
    fn functions_body_of(&self, fname: &str) -> RegionId {
        self.find_function(fname)
            .map(|f| f.body)
            .unwrap_or(RegionId(0))
    }
}

/// Pares `(slice, var)` de lecturas `slice[var]` en una expresión.
fn index_pairs(e: &Expr, out: &mut Vec<(String, String)>) {
    match e {
        Expr::Index(base, idx) => {
            if let (Expr::Var(s), Expr::Var(x)) = (base.as_ref(), idx.as_ref()) {
                out.push((s.clone(), x.clone()));
            }
            index_pairs(base, out);
            index_pairs(idx, out);
        }
        Expr::Field(base, _) => index_pairs(base, out),
        _ => {}
    }
}

/// Lecturas indexadas que se evalúan siempre al evaluar el predicado (el operando
/// izquierdo de `&`/`|`, ambos lados de una comparación, los argumentos de un test).
fn uncond_index_pairs(e: &BoolExpr, out: &mut Vec<(String, String)>) {
    match e {
        BoolExpr::And(l, _) | BoolExpr::Or(l, _) => uncond_index_pairs(l, out),
        BoolExpr::Not(x) => uncond_index_pairs(x, out),
        BoolExpr::Cmp { left, right, .. } => {
            index_pairs(left, out);
            index_pairs(right, out);
        }
        BoolExpr::Prim { args, .. } => args.iter().for_each(|a| index_pairs(a, out)),
    }
}

/// Todas las lecturas indexadas de un predicado como `(slice, var)` (`None` si el
/// slice o el índice no son variables).
fn all_index_exprs(e: &BoolExpr, out: &mut Vec<(Option<String>, Option<String>)>) {
    fn walk(e: &Expr, out: &mut Vec<(Option<String>, Option<String>)>) {
        match e {
            Expr::Index(base, idx) => {
                let s = match base.as_ref() {
                    Expr::Var(v) => Some(v.clone()),
                    _ => None,
                };
                let x = match idx.as_ref() {
                    Expr::Var(v) => Some(v.clone()),
                    _ => None,
                };
                out.push((s, x));
                walk(base, out);
                walk(idx, out);
            }
            Expr::Field(base, _) => walk(base, out),
            _ => {}
        }
    }
    match e {
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
            all_index_exprs(l, out);
            all_index_exprs(r, out);
        }
        BoolExpr::Not(x) => all_index_exprs(x, out),
        BoolExpr::Cmp { left, right, .. } => {
            walk(left, out);
            walk(right, out);
        }
        BoolExpr::Prim { args, .. } => args.iter().for_each(|a| walk(a, out)),
    }
}

fn bool_vars(e: &BoolExpr, out: &mut Vec<String>) {
    match e {
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) => {
            bool_vars(l, out);
            bool_vars(r, out);
        }
        BoolExpr::Not(x) => bool_vars(x, out),
        BoolExpr::Cmp { left, right, .. } => {
            collect_expr_vars(left, out);
            collect_expr_vars(right, out);
        }
        BoolExpr::Prim { args, .. } => args.iter().for_each(|a| collect_expr_vars(a, out)),
    }
}

/// ¿Puede repartirse la reducción entre hilos sin cambiar el resultado permitido?
/// Sí si la operación es asociativa y conmutativa bajo la semántica del tipo.
fn reduce_parallel_ok(op: ReduceOp, ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Float { sem, .. } => {
            matches!(sem, FloatSem::Reassoc { .. } | FloatSem::Approx { .. })
                || matches!(op, ReduceOp::Min | ReduceOp::Max)
        }
        TypeExpr::Int { sem, .. } => {
            *sem == IntSem::Wrap
                || matches!(op, ReduceOp::Min | ReduceOp::Max | ReduceOp::BitAnd | ReduceOp::BitOr | ReduceOp::BitXor)
        }
        TypeExpr::Bool => true,
        _ => false,
    }
}

/// Elemento neutro de una reducción (constante LLVM).
fn identity(op: ReduceOp, ty: &TypeExpr) -> Option<String> {
    let hex = |v: f64| format!("0x{:016X}", v.to_bits());
    Some(match ty {
        TypeExpr::Float { .. } => match op {
            ReduceOp::Add => hex(-0.0),
            ReduceOp::Mul => hex(1.0),
            ReduceOp::Min => hex(f64::INFINITY),
            ReduceOp::Max => hex(f64::NEG_INFINITY),
            _ => return None,
        },
        TypeExpr::Int { signed, width, .. } => {
            let (min_c, max_c) = int_min_max(*signed, *width);
            match op {
                ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor => "0".into(),
                ReduceOp::Mul => "1".into(),
                ReduceOp::BitAnd => "-1".into(),
                ReduceOp::Min => max_c,
                ReduceOp::Max => min_c,
            }
        }
        TypeExpr::Bool => match op {
            ReduceOp::BitAnd | ReduceOp::Min => "true".into(),
            ReduceOp::BitOr | ReduceOp::BitXor | ReduceOp::Max => "false".into(),
            _ => return None,
        },
        _ => return None,
    })
}

fn attr_str(a: PtrAttrs) -> String {
    let mut v = Vec::new();
    if a.noalias {
        v.push("noalias");
    }
    if a.readonly {
        v.push("readonly");
    } else if a.writeonly {
        v.push("writeonly");
    }
    if v.is_empty() {
        String::new()
    } else {
        format!("{} ", v.join(" "))
    }
}

fn em_fence(em: &mut Em, b: &mut Body, lt: &str, sfx: &str, dst: &str, x: &str) {
    em.decl(format!("declare {lt} @llvm.arithmetic.fence.{sfx}({lt})"));
    emit(b, format!("{dst} = call {lt} @llvm.arithmetic.fence.{sfx}({lt} {x})"));
}

/// Atributo de extensión del ABI C para escalares de menos de 32 bits (como clang:
/// el llamador/llamado extiende según el signo; `bool` es `zeroext i1`).
pub(crate) fn ext_attr(ty: &TypeExpr) -> &'static str {
    match ty {
        TypeExpr::Bool => "zeroext ",
        TypeExpr::Int {
            signed,
            width: IntWidth::W8 | IntWidth::W16,
            ..
        } => {
            if *signed {
                "signext "
            } else {
                "zeroext "
            }
        }
        _ => "",
    }
}

fn abi_param(lt: &str, ty: &TypeExpr) -> String {
    format!("{lt} {}", ext_attr(ty)).trim_end().to_string()
}

fn abi_ret(lt: &str, ty: &TypeExpr) -> String {
    format!("{}{lt}", ext_attr(ty))
}

/// Copia exacta de un valor a un registro con nombre fijo (`select` no altera bits,
/// tampoco los de un NaN señalizador).
fn copy_instr(lt: &str, v: &str) -> String {
    format!("select i1 true, {lt} {v}, {lt} {v}")
}

fn expr_has_index(e: &Expr) -> bool {
    match e {
        Expr::Index(..) => true,
        Expr::Field(base, _) => expr_has_index(base),
        _ => false,
    }
}

/// ¿Puede la primitiva atrapar? Las flotantes y `bool` nunca; las enteras sí en
/// `trap`, en división/resto y en desplazamientos `trap`. Sin anotación la semántica
/// depende de los operandos, así que se considera que puede atrapar.
fn primop_cannot_trap(name: &str, sem: Option<&OpSem>) -> bool {
    if name == "select" {
        return true;
    }
    let Some((prefix, op)) = name.split_once('.') else {
        return false;
    };
    match prefix_scalar(prefix) {
        Some(TypeExpr::Float { .. } | TypeExpr::Bool) => true,
        Some(TypeExpr::Int { .. }) => {
            if matches!(op, "div" | "rem") {
                return false;
            }
            if matches!(
                op,
                "min" | "max" | "and" | "or" | "xor" | "not" | "popcount" | "clz" | "ctz" | "eq" | "ne" | "lt" | "le"
                    | "gt" | "ge"
            ) {
                return true;
            }
            matches!(sem, Some(OpSem::Int(IntSem::Wrap | IntSem::Sat)))
                && !(matches!(op, "shl" | "shr") && matches!(sem, Some(OpSem::Int(IntSem::Sat))))
        }
        _ => false,
    }
}

/// Operación `u64` de dos constantes.
fn fold_u64(op: &str, x: u64, y: u64) -> Option<u64> {
    Some(match op {
        "add" => x.wrapping_add(y),
        "sub" => x.wrapping_sub(y),
        "mul" => x.wrapping_mul(y),
        "div" => x.checked_div(y)?,
        "rem" => x.checked_rem(y)?,
        "shl" if y < 64 => x << y,
        "shr" if y < 64 => x >> y,
        "min" => x.min(y),
        "max" => x.max(y),
        _ => return None,
    })
}

fn fp_flags(sem: FloatSem) -> &'static str {
    match sem {
        FloatSem::Ieee754 => "",
        FloatSem::Reassoc { .. } => "reassoc contract ",
        FloatSem::Approx { .. } => "afn reassoc contract ",
    }
}

fn float_suffix(lt: &str) -> &'static str {
    match lt {
        "half" => "f16",
        "float" => "f32",
        _ => "f64",
    }
}

fn bit_width(lt: &str) -> u32 {
    match lt {
        "i1" => 1,
        "i8" => 8,
        "i16" | "half" => 16,
        "i32" | "float" => 32,
        "i64" | "double" => 64,
        "i128" => 128,
        _ => 0,
    }
}

fn int_lty(w: IntWidth) -> &'static str {
    match w {
        IntWidth::W8 => "i8",
        IntWidth::W16 => "i16",
        IntWidth::W32 => "i32",
        IntWidth::W64 => "i64",
        IntWidth::W128 => "i128",
    }
}

fn int_bits(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    }
}

/// `(MIN, MAX)` del tipo como constantes LLVM con signo.
fn int_min_max(signed: bool, w: IntWidth) -> (String, String) {
    let n = int_bits(w);
    if signed {
        let max = (1i128 << (n - 1)).wrapping_sub(1);
        let min = if n == 128 { i128::MIN } else { -(1i128 << (n - 1)) };
        (min.to_string(), max.to_string())
    } else {
        // Todos los bits a 1 = -1 en la notación con signo de LLVM.
        ("0".into(), "-1".into())
    }
}

/// Tipo escalar implícito por el prefijo de una primitiva (`f64.add` -> `f64`).
fn prefix_scalar(prefix: &str) -> Option<TypeExpr> {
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

/// Tipo de un literal: anotación, pista compatible o tipo por defecto.
fn lit_type(lit: &Literal, ann: Option<&TypeExpr>, hint: Option<&TypeExpr>) -> TypeExpr {
    if let Some(t) = ann {
        return t.clone();
    }
    match (hint, lit) {
        (Some(h @ TypeExpr::Float { .. }), Literal::Float(_) | Literal::UInt(_)) => h.clone(),
        (Some(h @ TypeExpr::Int { .. }), Literal::UInt(_)) => h.clone(),
        (_, Literal::Bool(_)) => TypeExpr::Bool,
        (_, Literal::UInt(_)) => TypeExpr::u64_wrap(),
        (_, Literal::Float(_)) => TypeExpr::f64_ieee(),
    }
}

/// Nombres pasados como argumento a una `foreign.call` en cualquier punto de la función.
/// Variables libres de un bucle que hay que pasar a su kernel: las de sus slices, sus
/// valores iniciales y su cuerpo, menos las que liga el propio bucle (también la de
/// segmento de un `theta_seq` por segmentos, que no llega a sus valores iniciales).
fn loop_free_vars(m: &Module, lp: &LoopParts) -> Vec<String> {
    let mut vs = Vec::new();
    if let Some(e) = &lp.in_slice {
        collect_expr_vars(e, &mut vs);
    }
    collect_expr_vars(&lp.out_slice, &mut vs);
    if let Some(e) = &lp.spans {
        collect_expr_vars(e, &mut vs);
    }
    let seg = lp.segment.as_ref().map(|(l, j)| {
        collect_expr_vars(l, &mut vs);
        j.clone()
    });
    let mut inits: Vec<&Expr> = lp.init.iter().collect();
    inits.extend(lp.extra_accs.iter().map(|(_, e)| e));
    for e in inits {
        let mut ivs = Vec::new();
        collect_expr_vars(e, &mut ivs);
        vs.extend(ivs.into_iter().filter(|v| Some(v) != seg.as_ref()));
    }
    let mut bound = HashSet::new();
    collect_bound_names(m, lp.body, &mut bound);
    let mut binders: HashSet<String> =
        [Some(lp.idx_var.clone()), lp.elem_var.clone(), lp.acc_var.clone(), seg].into_iter().flatten().collect();
    binders.extend(lp.extra_accs.iter().map(|(v, _)| v.clone()));
    for v in count_var_uses(m, lp.body).into_keys() {
        if !bound.contains(&v) && !binders.contains(&v) {
            vs.push(v);
        }
    }
    vs
}

/// Buffers de `region.alloc` pasados a primitivas `io.*` de lectura o escritura.
fn io_args(m: &Module, func: &FnDecl) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut stack = vec![func.body];
    while let Some(rid) = stack.pop() {
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            if let NodeKind::Io { op, args, .. } = &node.kind
                && matches!(op, IoOp::Read | IoOp::ReadStart | IoOp::ReadAhead | IoOp::Write | IoOp::WriteStart | IoOp::PwriteStart)
                && let Some(Expr::Var(v)) = args.get(1)
            {
                out.insert(v.clone());
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    let src = freeze_sources(m, func);
    let mut todo: Vec<String> = out.iter().cloned().collect();
    while let Some(v) = todo.pop() {
        if let Some(s) = src.get(&v)
            && out.insert(s.clone())
        {
            todo.push(s.clone());
        }
    }
    out
}

/// Los slices que se queda el código externo. Los de una región prestada (`lend`) vuelven con la llamada.
fn foreign_args(m: &Module, func: &FnDecl) -> HashSet<String> {
    let mut out = HashSet::new();
    let regions = slice_regions(m, func);
    let mut stack = vec![func.body];
    while let Some(rid) = stack.pop() {
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            if let NodeKind::ForeignCall { callee, args, region_args, .. } = &node.kind
                && callee != COUNT
            {
                out.extend(args.iter().filter_map(|a| match a {
                    Expr::Var(v) if !regions.get(v).is_some_and(|r| region_args.contains(r)) => Some(v.clone()),
                    _ => None,
                }));
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    // Un buffer congelado es el mismo que su origen: si llega a código externo, el
    // `region.alloc` de origen tampoco se libera.
    let src = freeze_sources(m, func);
    let mut todo: Vec<String> = out.iter().cloned().collect();
    while let Some(v) = todo.pop() {
        if let Some(s) = src.get(&v)
            && out.insert(s.clone())
        {
            todo.push(s.clone());
        }
    }
    out
}

/// `alias -> origen` de cada `region.freeze`, `region.view` y `slice.sub` de la función.
fn freeze_sources(m: &Module, func: &FnDecl) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut stack = vec![func.body];
    while let Some(rid) = stack.pop() {
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            if let NodeKind::RegionFreeze { slice: Expr::Var(s), .. }
            | NodeKind::RegionView { slice: Expr::Var(s), .. }
            | NodeKind::SliceSub { slice: Expr::Var(s), .. } = &node.kind
                && let Some(b) = node.bindings.first()
            {
                out.insert(b.clone(), s.clone());
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    out
}

/// Tipo en memoria de un elemento escalar (`bool` ocupa un byte, como en C).
pub(crate) fn mem_ty(ty: &TypeExpr) -> Option<&'static str> {
    match ty {
        TypeExpr::Bool => Some("i8"),
        TypeExpr::Int { .. } | TypeExpr::Float { .. } => llvm_ty(ty),
        _ => None,
    }
}

/// Bytes que ocupa en memoria un tipo escalar LLVM.
/// Orden LLVM de una lectura atómica (y del fallo de un `cmpxchg`): `release` no
/// tiene sentido al leer y se queda en `monotonic`; `acq_rel` lee como `acquire`.
fn llvm_load_ord(o: AtomicOrd) -> &'static str {
    match o {
        AtomicOrd::Relaxed | AtomicOrd::Rel => "monotonic",
        AtomicOrd::Acq | AtomicOrd::AcqRel => "acquire",
        AtomicOrd::SeqCst => "seq_cst",
    }
}

/// Orden LLVM de una lectura-escritura atómica (`atomicrmw`, éxito de `cmpxchg`).
fn llvm_rmw_ord(o: AtomicOrd) -> &'static str {
    match o {
        AtomicOrd::Relaxed => "monotonic",
        AtomicOrd::Acq => "acquire",
        AtomicOrd::Rel => "release",
        AtomicOrd::AcqRel => "acq_rel",
        AtomicOrd::SeqCst => "seq_cst",
    }
}

fn mem_bytes(lt: &str) -> u64 {
    match lt {
        "double" | "i64" => 8,
        "float" | "i32" => 4,
        "half" | "i16" => 2,
        "i8" => 1,
        _ => 0,
    }
}

/// Tipo LLVM escalar de un valor OSIR (`None` para tipos sin representación escalar).
pub(crate) fn llvm_ty(ty: &TypeExpr) -> Option<&'static str> {
    Some(match ty {
        TypeExpr::Bool => "i1",
        TypeExpr::Int { width, .. } => int_lty(*width),
        TypeExpr::Float { width, .. } => match width {
            FloatWidth::F16 => "half",
            FloatWidth::F32 => "float",
            FloatWidth::F64 => "double",
        },
        // Un `opaque<"...">` es un puntero que OSIR no mira (en C, `void*`).
        TypeExpr::Slice { .. } | TypeExpr::Opaque(_) => "ptr",
        _ => return None,
    })
}

/// Tipo LLVM en la frontera C (`bool` viaja como `i8`).
pub(crate) fn llvm_scalar_abi_ty(ty: &TypeExpr) -> Option<&'static str> {
    match ty {
        TypeExpr::Bool => Some("i8"),
        TypeExpr::Slice { .. } => None,
        other => llvm_ty(other),
    }
}

/// Tipo de retorno LLVM de una declaración `foreign` (como mucho un valor no lineal).
pub(crate) fn foreign_llvm_ret(
    decl: &ForeignDecl,
) -> Result<Option<(&'static str, TypeExpr)>, String> {
    let rets: Vec<&TypeExpr> = decl.returns.iter().filter(|t| !t.is_erased()).collect();
    match rets.as_slice() {
        [] => Ok(None),
        [t] => llvm_scalar_abi_ty(t)
            .map(|abi| Some((abi, (*t).clone())))
            .ok_or_else(|| format!("foreign `{}` returns an unsupported type", decl.name)),
        _ => Err(format!(
            "foreign `{}` returns {} non-token values; at most one is supported",
            decl.name,
            rets.len()
        )),
    }
}

/// Formatea un literal como constante LLVM exacta. Los enteros se normalizan a su
/// valor con signo (`u8 255` -> `-1`); los flotantes se emiten en hexadecimal IEEE
/// (bit a bit): sin pérdida, válido para `float` y para `inf`/`NaN`.
pub(crate) fn fmt_llvm_lit(lit: &Literal, ty: &TypeExpr) -> Option<String> {
    let hex = |v: f64| format!("0x{:016X}", v.to_bits());
    match (lit, ty) {
        (Literal::Bool(b), TypeExpr::Bool) => Some(if *b { "true" } else { "false" }.to_string()),
        (Literal::UInt(u), TypeExpr::Int { width, .. }) => {
            let n = int_bits(*width);
            let v = *u as u128;
            let mask = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
            let bits = v & mask;
            if n < 128 && bits >= (1u128 << (n - 1)) {
                Some(((bits as i128) - (1i128 << n)).to_string())
            } else if n == 128 {
                Some((bits as i128).to_string())
            } else {
                Some(bits.to_string())
            }
        }
        (Literal::UInt(u), TypeExpr::Float { width, .. }) => match width {
            FloatWidth::F64 => Some(hex(*u as f64)),
            FloatWidth::F32 => Some(hex((*u as f32) as f64)),
            FloatWidth::F16 => Some(format!("0xH{:04X}", osir_core::half::f16_from_int(false, *u as u128))),
        },
        (Literal::Float(f), TypeExpr::Float { width, .. }) => match width {
            FloatWidth::F64 => Some(hex(*f)),
            FloatWidth::F32 => Some(hex((*f as f32) as f64)),
            FloatWidth::F16 => Some(format!("0xH{:04X}", osir_core::half::f16_from_f64(*f))),
        },
        _ => None,
    }
}

// Cada memcpy lee como máximo el prefijo ya escrito, sin solaparse con el
// destino. Salvo la última vuelta, su tamaño se duplica. Mantener el bucle
// fuera de línea evita aumentar la presión de registros del camino corto.
const REPEAT_PREFIX: &str = r#"define internal void @osir.repeat.prefix(ptr %dst, i64 %dist, i64 %len) noinline {
entry:
  %neg = sub i64 0, %dist
  %src = getelementptr i8, ptr %dst, i64 %neg
  br label %copy
copy:
  %pos = phi i64 [ 0, %entry ], [ %next, %copy ]
  %available = add i64 %dist, %pos
  %remain = sub i64 %len, %pos
  %size = call i64 @llvm.umin.i64(i64 %remain, i64 %available)
  %at = getelementptr i8, ptr %dst, i64 %pos
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %at, ptr align 1 %src, i64 %size, i1 false)
  %next = add i64 %pos, %size
  %again = icmp ult i64 %next, %len
  br i1 %again, label %copy, label %exit
exit:
  ret void
}"#;

const RELU_HELPER: &str = r#"define internal void @osir.relu.f32(ptr %out, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %done, label %body
body:
  %i = phi i64 [0, %entry], [%next, %body]
  %p = getelementptr inbounds float, ptr %out, i64 %i
  %x = load float, ptr %p, align 4
  %negative = fcmp olt float %x, 0.0
  %y = select i1 %negative, float 0.0, float %x
  store float %y, ptr %p, align 4
  %next = add nuw i64 %i, 1
  %last = icmp eq i64 %next, %n
  br i1 %last, label %done, label %body
done:
  ret void
}"#;

// El selector es común a todas las capas del módulo. No truncar dimensiones
// de 64 bits: una forma desconocida nunca debe colisionar con una calibrada.
fn shape_dispatch(shapes: &[(u32, u32)]) -> String {
    let mut ir = String::from("define internal i1 @osir.use.relu(i64 %dim, i64 %rows) {\nentry:\n");
    let mut previous = "false".to_owned();
    for (i, (dim, rows)) in shapes.iter().enumerate() {
        let _ = writeln!(ir, "  %d{i} = icmp eq i64 %dim, {dim}
  %n{i} = icmp eq i64 %rows, {rows}
  %match{i} = and i1 %d{i}, %n{i}
  %any{i} = or i1 {previous}, %match{i}");
        previous = format!("%any{i}");
    }
    let _ = writeln!(ir, "  ret i1 {previous}\n}}");
    ir
}

// Se copia de izquierda a derecha. La última carga lee como máximo hasta
// dst + len - 17, ya escrito aun cuando el periodo sea exactamente 16.
// El último store puede repetir parte del anterior, siempre dentro del tramo.
const EXACT_BACK_COPY: &str = r#"define internal void @osir.span.exact(ptr %dst, i64 %dist, i64 %len) alwaysinline {
entry:
  %last = sub i64 %len, 16
  %neg = sub i64 0, %dist
  %src = getelementptr i8, ptr %dst, i64 %neg
  br label %copy
copy:
  %i = phi i64 [0, %entry], [%next, %copy]
  %s = getelementptr i8, ptr %src, i64 %i
  %d = getelementptr i8, ptr %dst, i64 %i
  %v = load <16 x i8>, ptr %s, align 1
  store <16 x i8> %v, ptr %d, align 1
  %inc = add i64 %i, 16
  %fits = icmp ult i64 %inc, %last
  %next = select i1 %fits, i64 %inc, i64 %last
  %more = icmp ult i64 %i, %last
  br i1 %more, label %copy, label %done
done:
  ret void
}"#;
