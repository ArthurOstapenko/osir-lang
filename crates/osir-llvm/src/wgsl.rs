//! Backend WebGPU / WGSL de OSIR (`--target=wgsl`).
//!
//! Traduce los bucles paralelos del RVSDG (`par_map`, `par_for`, `par_map_reduce` y los
//! intrínsecos `osir.batch_dot_f32` / `osir.relu_f32`) a shaders de cómputo WGSL 1.0
//! conformes con WebGPU, conservando la semántica del intérprete:
//! - Enteros `wrap`/`trap`/`sat`, con `i64`/`u64` exactos sobre `vec2<u32>` (little-endian,
//!   vía rápida de 32 bits cuando la mitad alta es 0) y `i8`/`u8`/`i16`/`u16` en registros
//!   de 32 bits (y lecturas sin carreras desde `array<u32>` para slices `shr`).
//! - Coma flotante `f32` y `f16` (`enable f16;` solo si el módulo la usa), comparaciones y
//!   `min`/`max` IEEE 754-2019, `is_nan`/`is_inf`/`is_finite` por bits y constantes exactas.
//! - Todos los escalares (`count`, longitudes y capturas) se empaquetan en un único
//!   `var<uniform> kN_params: array<vec4<u32>, W>` por núcleo para respetar el mínimo
//!   garantizado de WebGPU (`maxStorageBuffersPerShaderStage = 8`).
//! - Cada límite de WGSL (`f64`, enteros de 128 bits, escrituras de 8/16 bits, `bool` en
//!   almacenamiento, `exp`/`log`/`pow` en `ieee754`, reducciones IEEE en árbol…) produce un
//!   [`GpuLimit`] / [`LowerError`] explícito compartido con `osirc verify --target=wgsl`.

use crate::generic::LowerError;
use crate::metal::{
    GpuLimit, MetalBuffer, MetalKernel, MetalKernelKind, MetalThreads, TRAP_DIV_BY_ZERO,
    TRAP_INDEX_OUT_OF_BOUNDS, TRAP_INT_OVERFLOW, TRAP_INVALID_CAST, TRAP_SHIFT_OVERFLOW,
    reduce_tree_ok,
};
use osir_core::facts::{child_regions, terminator_exprs};
use osir_core::half::{f16_from_f64, f16_from_int};
use osir_core::*;
use osir_plan::*;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

mod bytes;

type WResult<T> = Result<T, LowerError>;

/// Qué contiene un campo empaquetado dentro del uniform `kN_params`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgslParamRole {
    Count,
    Len(String),
    Capture { name: String, ty: String },
    CaptureU32(String),
}

/// Posición de un escalar en `kN_params` (en palabras de 32 bits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgslParam {
    pub slot: u32,
    pub words: u32,
    pub role: WgslParamRole,
}

/// Un buffer `var<storage>` de un núcleo WGSL.
#[derive(Debug, Clone, PartialEq)]
pub struct WgslStorage {
    pub binding: u32,
    pub buffer: MetalBuffer,
    pub elem: String,
    pub packed_bits: u32,
}

/// Metadatos de un núcleo WGSL generado (enlace con el host WebGPU).
#[derive(Debug, Clone, PartialEq)]
pub struct WgslKernel {
    pub kernel: MetalKernel,
    pub workgroup_size: u32,
    pub storage: Vec<WgslStorage>,
    pub params_binding: Option<u32>,
    pub params: Vec<WgslParam>,
    pub param_vec4s: u32,
    pub uses_f16: bool,
}

/// Emite el código WGSL completo de un módulo verificado y planificado.
pub fn emit_wgsl_gpu(module: &Module, plan: &ModulePlan) -> Result<String, LowerError> {
    emit_wgsl_gpu_kernels(module, plan).map(|(src, _)| src)
}

/// Emite el código WGSL y la lista estructurada de núcleos y bindings.
pub fn emit_wgsl_gpu_kernels(
    module: &Module,
    plan: &ModulePlan,
) -> Result<(String, Vec<WgslKernel>), LowerError> {
    let mut out = WgslOut::default();
    lower_module(module, plan, &mut out)?;
    Ok((assemble(module, &out), out.kernels))
}

/// Todos los límites que WGSL no admite en `module` (mismo generador que [`emit_wgsl_gpu`]).
pub fn wgsl_limits(module: &Module, plan: &ModulePlan) -> Vec<GpuLimit> {
    let mut out = WgslOut { limites: Some(RefCell::default()), ..Default::default() };
    lower_module(module, plan, &mut out).expect("con limites no se para");
    out.limites.take().unwrap_or_default().into_inner()
}

#[derive(Default)]
struct WgslOut {
    uses_f16: bool,
    uses_i64: bool,
    uses_f32_helpers: bool,
    uses_f16_helpers: bool,
    uses_subgroups: bool,
    dots: BTreeSet<bytes::Dot4>,
    records: RefCell<BTreeSet<String>>,
    body: String,
    kernels: Vec<WgslKernel>,
    limites: Option<RefCell<Vec<GpuLimit>>>,
}

impl WgslOut {
    fn pasa(&self, caller_fn: &str, r: WResult<()>) -> WResult<()> {
        let Some(lim) = &self.limites else { return r };
        if let Err(e) = r {
            if e.message.is_empty() {
                return Ok(());
            }
            let mut list = lim.borrow_mut();
            let pos = list
                .iter()
                .position(|l| l.error.function == e.function && l.error.message == e.message);
            let entry = match pos {
                Some(i) => &mut list[i],
                None => {
                    list.push(GpuLimit {
                        error: e.clone(),
                        also: Vec::new(),
                        callers: BTreeSet::new(),
                    });
                    list.last_mut().unwrap()
                }
            };
            if e.function != caller_fn {
                entry.callers.insert(caller_fn.to_string());
            }
            if let Some(at) = e.at.filter(|at| entry.error.at != Some(*at))
                && let Err(k) = entry.also.binary_search_by_key(&(at.line, at.col), |s| (s.line, s.col))
            {
                entry.also.insert(k, at);
            }
        }
        Ok(())
    }
}

fn lower_module(module: &Module, plan: &ModulePlan, out: &mut WgslOut) -> WResult<()> {
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        let tg = fplan.gpu_threadgroup_size.unwrap_or(256).min(256);
        if fplan.kernel == Kernel::BatchDotF32 {
            emit_batch_dot_wgsl(func, tg, out);
            continue;
        }
        if !tg.is_power_of_two() || tg > 256 {
            let err = LowerError {
                function: func.name.clone(),
                message: format!("WGSL workgroup size {tg} must be a power of two <= 256"),
                at: Some(func.span),
            };
            out.pasa(&func.name, Err(err))?;
            continue;
        }
        if func.where_clauses.iter().any(|w| matches!(w, WhereClause::Compress { .. })) {
            let err = LowerError {
                function: func.name.clone(),
                message: "compressed slices require Metal or CPU".into(),
                at: Some(func.span),
            };
            out.pasa(&func.name, Err(err))?;
            continue;
        }
        let mut types: HashMap<String, TypeExpr> = func.params.iter().cloned().collect();
        let mut fl = FnLowerer { m: module, func, tg, out, k_idx: 0, at: None };
        let r = fl.region(func.body, &mut types).map(|_| ()).map_err(|e| fl.placed(e));
        fl.out.pasa(&func.name, r)?;
    }
    Ok(())
}

fn assemble(module: &Module, out: &WgslOut) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "// Generated by osirc (GPU Backend: WebGPU / WGSL)");
    let _ = writeln!(s, "// Module: {}", module.name);
    if out.uses_f16 {
        s.push_str("enable f16;\n");
    }
    if out.uses_subgroups {
        s.push_str(&bytes::enable_subgroups());
    }
    s.push('\n');
    s.push_str(&struct_defs(module, &out.records.borrow()));
    if out.uses_f32_helpers
        || out.body.contains("osir_f32_")
        || out.body.contains("osir_fmin_f32")
        || out.body.contains("osir_fmax_f32")
        || out.body.contains("osir_frem_f32")
    {
        s.push_str(WGSL_F32_HELPERS);
    }
    if out.uses_f16_helpers
        || out.body.contains("osir_f16_")
        || out.body.contains("osir_fmin_f16")
        || out.body.contains("osir_fmax_f16")
        || out.body.contains("osir_frem_f16")
    {
        s.push_str(WGSL_F16_HELPERS);
    }
    if out.uses_i64 {
        s.push_str(WGSL_I64_HELPERS);
    }
    s.push_str(&bytes::helpers(&out.dots));
    s.push_str(&out.body);
    s
}

fn emit_batch_dot_wgsl(func: &FnDecl, tg: u32, out: &mut WgslOut) {
    let p = |i: usize| func.params.get(i).map(|(n, _)| n.clone()).unwrap_or_default();
    let k_id = out.kernels.len();
    let pfx = format!("k{k_id}");
    let name = wgsl_ident(&func.name);
    let storage = vec![
        WgslStorage { binding: 0, buffer: MetalBuffer::Slice { name: p(0), write: false }, elem: "f32".into(), packed_bits: 0 },
        WgslStorage { binding: 1, buffer: MetalBuffer::Slice { name: p(1), write: false }, elem: "f32".into(), packed_bits: 0 },
        WgslStorage { binding: 2, buffer: MetalBuffer::Slice { name: p(2), write: true }, elem: "f32".into(), packed_bits: 0 },
    ];
    let params = vec![
        WgslParam { slot: 0, words: 1, role: WgslParamRole::Count },
        WgslParam { slot: 1, words: 1, role: WgslParamRole::CaptureU32(p(3)) },
    ];
    let wk = WgslKernel {
        kernel: MetalKernel {
            function: func.name.clone(),
            name: name.clone(),
            node: NodeId(0),
            kind: MetalKernelKind::BatchDot,
            threads: MetalThreads::LenOf(p(2)),
            buffers: vec![
                MetalBuffer::Slice { name: p(0), write: false },
                MetalBuffer::Slice { name: p(1), write: false },
                MetalBuffer::Slice { name: p(2), write: true },
                MetalBuffer::Count,
                MetalBuffer::CaptureU32(p(3)),
            ],
            lanes: 1,
            tile: 0,
        },
        workgroup_size: tg,
        storage,
        params_binding: Some(3),
        params,
        param_vec4s: 1,
        uses_f16: false,
    };
    write_kernel_meta(&mut out.body, &wk);
    let _ = writeln!(
        out.body,
        "@group(0) @binding(0) var<storage, read> {pfx}_query: array<f32>;\n\
         @group(0) @binding(1) var<storage, read> {pfx}_db: array<f32>;\n\
         @group(0) @binding(2) var<storage, read_write> {pfx}_scores: array<f32>;\n\
         @group(0) @binding(3) var<uniform> {pfx}_params: array<vec4<u32>, 1>;\n\
         var<workgroup> {pfx}_q_shared: array<f32, 1024>;\n\
         @compute @workgroup_size({tg})\n\
         fn {name}(\n\
         \t@builtin(global_invocation_id) osir_gid_v: vec3<u32>,\n\
         \t@builtin(local_invocation_index) lid: u32,\n\
         ) {{\n\
         \tlet gid: u32 = osir_gid_v.x;\n\
         \tlet m: u32 = {pfx}_params[0u][0u];\n\
         \tlet dim: u32 = {pfx}_params[0u][1u];\n\
         \tif (dim <= 1024u) {{\n\
         \t\tfor (var d: u32 = lid; d < dim; d = d + {tg}u) {{\n\
         \t\t\t{pfx}_q_shared[d] = {pfx}_query[d];\n\
         \t\t}}\n\
         \t}}\n\
         \tworkgroupBarrier();\n\
         \tif (gid >= m) {{ return; }}\n\
         \tlet base: u32 = gid * dim;\n\
         \tvar acc: f32 = 0.0;\n\
         \tif (dim <= 1024u) {{\n\
         \t\tfor (var j: u32 = 0u; j < dim; j = j + 1u) {{\n\
         \t\t\tacc = fma({pfx}_q_shared[j], {pfx}_db[base + j], acc);\n\
         \t\t}}\n\
         \t}} else {{\n\
         \t\tfor (var j: u32 = 0u; j < dim; j = j + 1u) {{\n\
         \t\t\tacc = fma({pfx}_query[j], {pfx}_db[base + j], acc);\n\
         \t\t}}\n\
         \t}}\n\
         \t{pfx}_scores[gid] = acc;\n\
         }}\n"
    );
    out.kernels.push(wk);
}

// ---------------------------------------------------------------------------
// Metadatos embebidos (// @osir-kernel {...}) para cargadores WebGPU en JS
// ---------------------------------------------------------------------------

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_kernel_meta(out: &mut String, wk: &WgslKernel) {
    let kind = match &wk.kernel.kind {
        MetalKernelKind::Map => "map",
        MetalKernelKind::For => "for",
        MetalKernelKind::Reduce { .. } => "reduce",
        MetalKernelKind::BatchDot => "batch_dot",
        MetalKernelKind::Relu => "relu",
        MetalKernelKind::CompactMark => "compact_mark",
        MetalKernelKind::CompactScatter => "compact_scatter",
        MetalKernelKind::Spans => "spans",
        MetalKernelKind::Blocks => "blocks",
    };
    let threads = match &wk.kernel.threads {
        MetalThreads::LenOf(s) => format!(r#"{{"len_of":{}}}"#, json_str(s)),
        _ => r#"{"expr":true}"#.to_string(),
    };
    let mut storage_s = Vec::new();
    for st in &wk.storage {
        let item = match &st.buffer {
            MetalBuffer::Slice { name, write } => format!(
                r#"{{"binding":{},"role":"slice","name":{},"write":{},"elem":{},"packed_bits":{}}}"#,
                st.binding,
                json_str(name),
                write,
                json_str(&st.elem),
                st.packed_bits
            ),
            MetalBuffer::Partial => format!(
                r#"{{"binding":{},"role":"partial","write":true,"elem":{}}}"#,
                st.binding,
                json_str(&st.elem)
            ),
            MetalBuffer::Trap => format!(r#"{{"binding":{},"role":"trap","write":true,"elem":"u32"}}"#, st.binding),
            _ => format!(r#"{{"binding":{},"role":"other","elem":{}}}"#, st.binding, json_str(&st.elem)),
        };
        storage_s.push(item);
    }
    let mut params_s = Vec::new();
    for pr in &wk.params {
        let item = match &pr.role {
            WgslParamRole::Count => format!(r#"{{"slot":{},"words":{},"role":"count"}}"#, pr.slot, pr.words),
            WgslParamRole::Len(n) => format!(r#"{{"slot":{},"words":{},"role":"len","name":{}}}"#, pr.slot, pr.words, json_str(n)),
            WgslParamRole::Capture { name, ty } => format!(
                r#"{{"slot":{},"words":{},"role":"capture","name":{},"ty":{}}}"#,
                pr.slot,
                pr.words,
                json_str(name),
                json_str(ty)
            ),
            WgslParamRole::CaptureU32(n) => format!(
                r#"{{"slot":{},"words":{},"role":"capture_u32","name":{}}}"#,
                pr.slot,
                pr.words,
                json_str(n)
            ),
        };
        params_s.push(item);
    }
    let pb = match wk.params_binding {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    };
    let reduce_extra = match &wk.kernel.kind {
        MetalKernelKind::Reduce { op, acc_ty, .. } => {
            let op_s = match op {
                ReduceOp::Add => "add",
                ReduceOp::Mul => "mul",
                ReduceOp::Min => "min",
                ReduceOp::Max => "max",
                ReduceOp::BitAnd => "bit_and",
                ReduceOp::BitOr => "bit_or",
                ReduceOp::BitXor => "bit_xor",
            };
            format!(
                r#","reduce":{{"op":{},"acc_ty":{}}}"#,
                json_str(op_s),
                json_str(&short_ty_name(acc_ty))
            )
        }
        _ => String::new(),
    };
    let _ = writeln!(
        out,
        "// @osir-kernel {{\"name\":{},\"function\":{},\"kind\":{},\"workgroup_size\":{},\"threads\":{},\"uses_f16\":{},\"storage\":[{}],\"params_binding\":{},\"param_vec4s\":{},\"params\":[{}]{reduce_extra}}}",
        json_str(&wk.kernel.name),
        json_str(&wk.kernel.function),
        json_str(kind),
        wk.workgroup_size,
        threads,
        wk.uses_f16,
        storage_s.join(","),
        pb,
        wk.param_vec4s,
        params_s.join(",")
    );
}

// ---------------------------------------------------------------------------
// Tipos e identificadores WGSL
// ---------------------------------------------------------------------------

fn wgsl_ident(n: &str) -> String {
    // Palabras reservadas y predeclaradas de WGSL 1.0 (incluidas las reservadas para uso futuro).
    const RESERVED: &[&str] = &[
        "alias", "break", "case", "const", "const_assert", "continue", "continuing", "default",
        "diagnostic", "discard", "else", "enable", "false", "fn", "for", "if", "let", "loop",
        "override", "requires", "return", "struct", "switch", "true", "var", "while",
        "bool", "f16", "f32", "f64", "i32", "u32", "vec2", "vec3", "vec4", "mat2x2", "mat2x3",
        "mat2x4", "mat3x2", "mat3x3", "mat3x4", "mat4x2", "mat4x3", "mat4x4", "array", "atomic",
        "ptr", "sampler", "sampler_comparison", "texture_1d", "texture_2d", "texture_3d",
        "NULL", "Self", "abstract", "active", "alignas", "alignof", "as", "asm", "asm_fragment",
        "async", "attribute", "auto", "await", "become", "cast", "catch", "class", "co_await",
        "co_return", "co_yield", "coherent", "column_major", "common", "compile", "compile_fragment",
        "concept", "const_cast", "consteval", "constexpr", "constinit", "crate", "debugger",
        "decltype", "delete", "demote", "demote_to_helper", "do", "dynamic_cast", "enum",
        "explicit", "export", "extends", "extern", "external", "fallthrough", "filter", "final",
        "finally", "friend", "from", "fxgroup", "get", "goto", "groupshared", "highp", "impl",
        "implements", "import", "inline", "instanceof", "interface", "layout", "lowp", "macro",
        "macro_rules", "match", "mediump", "meta", "mod", "module", "move", "mut", "mutable",
        "namespace", "new", "nil", "noexcept", "noinline", "nointerpolation", "non_coherent",
        "noncoherent", "noperspective", "null", "nullptr", "of", "operator", "package", "packoffset",
        "partition", "pass", "patch", "pixelfragment", "precise", "precision", "premerge", "priv",
        "protected", "pub", "public", "readonly", "ref", "regardless", "register", "reinterpret_cast",
        "require", "resource", "restrict", "self", "set", "shared", "sizeof", "smooth", "snorm",
        "static", "static_assert", "static_cast", "std", "subroutine", "super", "target", "template",
        "this", "thread_local", "throw", "trait", "try", "type", "typedef", "typeid", "typename",
        "typeof", "union", "unless", "unorm", "unsafe", "unsized", "use", "using", "varying",
        "virtual", "volatile", "wgsl", "where", "with", "writeonly", "yield",
        // Builtins frecuentes que no conviene sombrear.
        "abs", "acos", "all", "any", "asin", "atan", "atan2", "bitcast", "ceil", "clamp", "cos",
        "countLeadingZeros", "countOneBits", "countTrailingZeros", "cross", "degrees", "determinant",
        "distance", "dot", "exp", "exp2", "extractBits", "faceForward", "firstLeadingBit",
        "firstTrailingBit", "floor", "fma", "fract", "frexp", "insertBits", "inverseSqrt", "ldexp",
        "length", "log", "log2", "max", "min", "mix", "modf", "normalize", "pow", "quantizeToF16",
        "radians", "reflect", "refract", "reverseBits", "round", "saturate", "select", "sign",
        "sin", "sinh", "smoothstep", "sqrt", "step", "tan", "tanh", "transpose", "trunc",
    ];
    let clean: String = n
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if RESERVED.contains(&clean.as_str()) || clean.starts_with("__") || clean.starts_with("osir_") {
        format!("u_{clean}")
    } else {
        clean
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

fn int_parts(t: &TypeExpr) -> Option<(bool, u32, IntSem)> {
    match t {
        TypeExpr::Int { signed, width, sem } => Some((*signed, int_bits(*width), *sem)),
        _ => None,
    }
}

fn wgsl_reg_ty(m: &Module, ty: &TypeExpr, recs: &RefCell<BTreeSet<String>>) -> Result<String, String> {
    Ok(match ty {
        TypeExpr::Bool => "bool".into(),
        TypeExpr::Float { width: FloatWidth::F32, .. } => "f32".into(),
        TypeExpr::Float { width: FloatWidth::F16, .. } => "f16".into(),
        TypeExpr::Float { width: FloatWidth::F64, .. } => {
            return Err(
                "WGSL has no 64-bit floating point; lowering `f64` to `f32` would violate its numeric contract (use `f32`)"
                    .into(),
            );
        }
        TypeExpr::Int { signed, width, .. } => match int_bits(*width) {
            128 => return Err("128-bit integers are not supported on WGSL".into()),
            64 => "vec2<u32>".into(),
            _ => if *signed { "i32".into() } else { "u32".into() },
        },
        TypeExpr::Named(n) => {
            check_record_wgsl(m, n, recs)?;
            wgsl_ident(n)
        }
        other => return Err(format!("type `{other:?}` cannot be used inside a WGSL kernel")),
    })
}

/// Comprueba que un `record` sea host-shareable en WGSL y tenga el mismo layout que en C.
fn check_record_wgsl(m: &Module, n: &str, recs: &RefCell<BTreeSet<String>>) -> Result<(), String> {
    let d = m.find_type(n).ok_or_else(|| format!("unknown record type `{n}`"))?;
    for (fname, ft) in &d.fields {
        match ft {
            TypeExpr::Float { width: FloatWidth::F32 | FloatWidth::F16, .. } => {}
            TypeExpr::Float { width: FloatWidth::F64, .. } => {
                return Err(format!("field `{fname}` of record `{n}`: WGSL has no 64-bit floating point"));
            }
            TypeExpr::Int { width: IntWidth::W32 | IntWidth::W64, .. } => {}
            TypeExpr::Int { width: IntWidth::W128, .. } => {
                return Err(format!("field `{fname}` of record `{n}`: 128-bit integers are not supported on WGSL"));
            }
            TypeExpr::Int { .. } => {
                return Err(format!(
                    "field `{fname}` of record `{n}`: WGSL storage structs do not support 8-bit or 16-bit integer fields"
                ));
            }
            TypeExpr::Bool => {
                return Err(format!(
                    "field `{fname}` of record `{n}`: WGSL storage buffers cannot store `bool` fields directly"
                ));
            }
            TypeExpr::Named(sub) => check_record_wgsl(m, sub, recs)?,
            other => {
                return Err(format!("field `{fname}` of record `{n}`: type `{other:?}` is not supported on WGSL"));
            }
        }
    }
    recs.borrow_mut().insert(n.to_string());
    Ok(())
}

/// Tipo de elemento en un buffer `var<storage>`: `(tipo WGSL, nombre corto, bits empaquetados 0|8|16)`.
fn storage_elem_ty(
    m: &Module,
    ty: &TypeExpr,
    writable: bool,
    recs: &RefCell<BTreeSet<String>>,
) -> Result<(String, String, u32), String> {
    match ty {
        TypeExpr::Bool => Err("WGSL storage buffers cannot store `bool` elements directly (use `u32`)".into()),
        TypeExpr::Float { width: FloatWidth::F32, .. } => Ok(("f32".into(), "f32".into(), 0)),
        TypeExpr::Float { width: FloatWidth::F16, .. } => Ok(("f16".into(), "f16".into(), 0)),
        TypeExpr::Float { width: FloatWidth::F64, .. } => {
            Err("WGSL has no 64-bit floating point; lowering `f64` to `f32` would violate its numeric contract (use `f32`)".into())
        }
        TypeExpr::Int { signed, width, .. } => match int_bits(*width) {
            128 => Err("128-bit integers are not supported on WGSL".into()),
            64 => Ok(("vec2<u32>".into(), if *signed { "i64".into() } else { "u64".into() }, 0)),
            32 => {
                let s = if *signed { "i32" } else { "u32" };
                Ok((s.into(), s.into(), 0))
            }
            b @ (8 | 16) => {
                if writable {
                    Err(format!(
                        "WGSL has no {b}-bit storage writes: writing to a `{}{b}` slice would race across adjacent lanes",
                        if *signed { "i" } else { "u" }
                    ))
                } else {
                    Ok(("u32".into(), format!("{}{b}", if *signed { "i" } else { "u" }), b))
                }
            }
            _ => unreachable!(),
        },
        TypeExpr::Named(n) => {
            check_record_wgsl(m, n, recs)?;
            let id = wgsl_ident(n);
            Ok((id.clone(), n.clone(), 0))
        }
        other => Err(format!("slice element `{other:?}` is not supported on WGSL")),
    }
}

fn wgsl_atomic_ty(cap: CapMode, elem: &TypeExpr) -> Result<Option<&'static str>, String> {
    match (cap, elem) {
        (CapMode::Atomic(AtomicOrd::Relaxed), TypeExpr::Int { width: IntWidth::W32, signed, .. }) => {
            Ok(Some(if *signed { "atomic<i32>" } else { "atomic<u32>" }))
        }
        (CapMode::Atomic(AtomicOrd::Relaxed), t) => Err(format!(
            "WGSL atomics are 32-bit integers: a kernel cannot read an `atomic(...)` slice of `{}`",
            osir_core::printer::fmt_type(t)
        )),
        (CapMode::Atomic(o), _) => Err(format!(
            "WGSL kernels read `atomic(...)` slices only with `relaxed` order, not `{}`",
            o.name()
        )),
        _ => Ok(None),
    }
}

fn struct_defs(m: &Module, names: &BTreeSet<String>) -> String {
    fn visit(m: &Module, n: &str, done: &mut BTreeSet<String>, out: &mut String) {
        if done.contains(n) {
            return;
        }
        let Some(d) = m.find_type(n) else { return };
        for (_, ft) in &d.fields {
            if let TypeExpr::Named(x) = ft {
                visit(m, x, done, out);
            }
        }
        let _ = writeln!(out, "struct {} {{", wgsl_ident(n));
        for (f, ft) in &d.fields {
            let t = wgsl_reg_ty(m, ft, &RefCell::default()).unwrap_or_else(|e| e);
            let _ = writeln!(out, "\t{}: {t},", wgsl_ident(f));
        }
        out.push_str("}\n\n");
        done.insert(n.to_string());
    }
    let mut done = BTreeSet::new();
    let mut out = String::new();
    for n in names {
        visit(m, n, &mut done, &mut out);
    }
    out
}

fn wgsl_zero(t: &str) -> String {
    match t {
        "bool" => "false".into(),
        "f32" => "0.0".into(),
        "f16" => "f16(0.0)".into(),
        "i32" => "0i".into(),
        "u32" => "0u".into(),
        "vec2<u32>" => "vec2<u32>(0u, 0u)".into(),
        other => format!("{other}()"),
    }
}

fn wgsl_f32_lit(v: f32) -> String {
    let bits = v.to_bits();
    if v.is_finite() && v == 0.0 && bits == 0 {
        return "0.0".into();
    }
    if v.is_finite() && v == 1.0 {
        return "1.0".into();
    }
    if v.is_finite() && v == -1.0 {
        return "-1.0".into();
    }
    if !v.is_finite() {
        return format!("osir_f32_from_bits(0x{bits:08x}u)");
    }
    format!("bitcast<f32>(0x{bits:08x}u)")
}

fn wgsl_f16_lit(bits: u16) -> String {
    if (bits & 0x7c00) == 0x7c00 {
        return format!("osir_f16_from_bits(0x{bits:04x}u)");
    }
    format!("f16(unpack2x16float(0x{bits:04x}u).x)")
}

fn wgsl_u64_lit(v: u64) -> String {
    format!("vec2<u32>(0x{:08x}u, 0x{:08x}u)", v as u32, (v >> 32) as u32)
}

fn short_ty_name(ty: &TypeExpr) -> String {
    match ty {
        TypeExpr::Bool => "bool".into(),
        TypeExpr::Float { width: FloatWidth::F16, .. } => "f16".into(),
        TypeExpr::Float { width: FloatWidth::F32, .. } => "f32".into(),
        TypeExpr::Float { width: FloatWidth::F64, .. } => "f64".into(),
        TypeExpr::Int { signed, width, .. } => format!("{}{}", if *signed { "i" } else { "u" }, int_bits(*width)),
        TypeExpr::Named(n) => n.clone(),
        _ => "other".into(),
    }
}

fn scalar_words(m: &Module, ty: &TypeExpr) -> Result<u32, String> {
    Ok(match ty {
        TypeExpr::Bool | TypeExpr::Float { width: FloatWidth::F32 | FloatWidth::F16, .. } => 1,
        TypeExpr::Int { width: IntWidth::W64, .. } => 2,
        TypeExpr::Int { width: IntWidth::W128, .. } => return Err("128-bit integers are not supported on WGSL".into()),
        TypeExpr::Int { .. } => 1,
        TypeExpr::Float { width: FloatWidth::F64, .. } => {
            return Err("WGSL has no 64-bit floating point".into());
        }
        TypeExpr::Named(n) => {
            let d = m.find_type(n).ok_or_else(|| format!("unknown record `{n}`"))?;
            let mut total = 0u32;
            for (_, ft) in &d.fields {
                let w = scalar_words(m, ft)?;
                if w == 2 && !total.is_multiple_of(2) {
                    total += 1;
                }
                total += w;
            }
            total.max(1)
        }
        other => return Err(format!("capture of type `{other:?}` is not supported on WGSL")),
    })
}

fn unpack_param_expr(m: &Module, pfx: &str, ty: &TypeExpr, slot: u32) -> Result<String, String> {
    let word = |s: u32| format!("{pfx}_params[{}u][{}u]", s >> 2, s & 3);
    Ok(match ty {
        TypeExpr::Bool => format!("({} != 0u)", word(slot)),
        TypeExpr::Float { width: FloatWidth::F32, .. } => format!("bitcast<f32>({})", word(slot)),
        TypeExpr::Float { width: FloatWidth::F16, .. } => format!("f16(unpack2x16float({}).x)", word(slot)),
        TypeExpr::Int { signed: true, width: IntWidth::W32, .. } => format!("bitcast<i32>({})", word(slot)),
        TypeExpr::Int { signed: false, width: IntWidth::W32, .. } => word(slot),
        TypeExpr::Int { signed: true, width: IntWidth::W8, .. } => {
            format!("(bitcast<i32>({} << 24u) >> 24u)", word(slot))
        }
        TypeExpr::Int { signed: false, width: IntWidth::W8, .. } => format!("({} & 0xffu)", word(slot)),
        TypeExpr::Int { signed: true, width: IntWidth::W16, .. } => {
            format!("(bitcast<i32>({} << 16u) >> 16u)", word(slot))
        }
        TypeExpr::Int { signed: false, width: IntWidth::W16, .. } => format!("({} & 0xffffu)", word(slot)),
        TypeExpr::Int { width: IntWidth::W64, .. } => format!("vec2<u32>({}, {})", word(slot), word(slot + 1)),
        TypeExpr::Named(n) => {
            let d = m.find_type(n).ok_or_else(|| format!("unknown record `{n}`"))?;
            let mut cur = slot;
            let mut fields = Vec::new();
            for (_, ft) in &d.fields {
                let w = scalar_words(m, ft)?;
                if w == 2 && !cur.is_multiple_of(2) {
                    cur += 1;
                }
                fields.push(unpack_param_expr(m, pfx, ft, cur)?);
                cur += w;
            }
            format!("{}({})", wgsl_ident(n), fields.join(", "))
        }
        other => return Err(format!("capture of type `{other:?}` is not supported on WGSL")),
    })
}

fn prefix_type(prefix: &str) -> Option<TypeExpr> {
    Some(match prefix {
        "bool" => TypeExpr::Bool,
        "f16" => TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 },
        "f32" => TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 },
        "f64" => TypeExpr::Float { width: FloatWidth::F64, sem: FloatSem::Ieee754 },
        "i8" => TypeExpr::Int { signed: true, width: IntWidth::W8, sem: IntSem::Wrap },
        "u8" => TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap },
        "i16" => TypeExpr::Int { signed: true, width: IntWidth::W16, sem: IntSem::Wrap },
        "u16" => TypeExpr::Int { signed: false, width: IntWidth::W16, sem: IntSem::Wrap },
        "i32" => TypeExpr::Int { signed: true, width: IntWidth::W32, sem: IntSem::Wrap },
        "u32" => TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap },
        "i64" => TypeExpr::Int { signed: true, width: IntWidth::W64, sem: IntSem::Wrap },
        "u64" => TypeExpr::Int { signed: false, width: IntWidth::W64, sem: IntSem::Wrap },
        "i128" => TypeExpr::Int { signed: true, width: IntWidth::W128, sem: IntSem::Wrap },
        "u128" => TypeExpr::Int { signed: false, width: IntWidth::W128, sem: IntSem::Wrap },
        _ => return None,
    })
}

fn bits_cast_type(width: FloatWidth, op: &str, sem: Option<&OpSem>) -> TypeExpr {
    if op == "to_bits" {
        let w = match width {
            FloatWidth::F16 => IntWidth::W16,
            FloatWidth::F32 => IntWidth::W32,
            FloatWidth::F64 => IntWidth::W64,
        };
        let s = match sem {
            Some(OpSem::Int(s)) => *s,
            _ => IntSem::Wrap,
        };
        TypeExpr::Int { signed: false, width: w, sem: s }
    } else {
        let s = match sem {
            Some(OpSem::Float(s)) => *s,
            _ => FloatSem::Ieee754,
        };
        TypeExpr::Float { width, sem: s }
    }
}

fn prim_result_type(name: &str, sem: Option<&OpSem>, args: &[Option<TypeExpr>]) -> Option<TypeExpr> {
    if name == "select" {
        return args.get(1).cloned().flatten().or_else(|| args.get(2).cloned().flatten());
    }
    let (prefix, op) = name.split_once('.')?;
    let base = prefix_type(prefix)?;
    if matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "is_nan" | "is_finite" | "is_inf") {
        return Some(TypeExpr::Bool);
    }
    if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
        return Some(bits_cast_type(*width, op, sem));
    }
    Some(match (base, sem) {
        (TypeExpr::Float { width, .. }, Some(OpSem::Float(f))) => TypeExpr::Float { width, sem: *f },
        (TypeExpr::Int { signed, width, .. }, Some(OpSem::Int(s))) => TypeExpr::Int { signed, width, sem: *s },
        (other, _) => other,
    })
}

fn merge_types(a: Vec<Option<TypeExpr>>, b: Vec<Option<TypeExpr>>) -> Vec<Option<TypeExpr>> {
    let n = a.len().max(b.len());
    (0..n).map(|i| a.get(i).cloned().flatten().or_else(|| b.get(i).cloned().flatten())).collect()
}

// ---------------------------------------------------------------------------
// Recorrido de la función (host) -> núcleos WGSL
// ---------------------------------------------------------------------------

enum LoopKind {
    Map,
    For,
    Reduce { op: ReduceOp, acc_ty: TypeExpr, init: Expr },
}

struct FnLowerer<'a> {
    m: &'a Module,
    func: &'a FnDecl,
    tg: u32,
    out: &'a mut WgslOut,
    k_idx: usize,
    at: Option<Span>,
}

impl<'a> FnLowerer<'a> {
    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.func.name.clone(), message: msg.into(), at: self.at }
    }

    fn placed(&self, e: LowerError) -> LowerError {
        match self.at {
            Some(span) => e.at(span),
            None => e,
        }
    }

    fn pasa(&self, r: WResult<()>) -> WResult<()> {
        self.out.pasa(&self.func.name, r.map_err(|e| self.placed(e)))
    }

    fn expr_ty(&self, e: &Expr, types: &HashMap<String, TypeExpr>) -> Option<TypeExpr> {
        match e {
            Expr::Var(n) => types.get(n).cloned(),
            Expr::Lit(_, t) => t.clone(),
            Expr::Index(b, _) => match self.expr_ty(b, types)? {
                TypeExpr::Slice { elem, .. } => Some(*elem),
                _ => None,
            },
            Expr::Field(b, f) => match self.expr_ty(b, types)? {
                TypeExpr::Named(n) => self.m.find_type(&n)?.fields.iter().find(|(x, _)| x == f).map(|(_, t)| t.clone()),
                _ => None,
            },
        }
    }

    fn slice_of(&self, e: &Expr, types: &HashMap<String, TypeExpr>, what: &str) -> WResult<(String, TypeExpr)> {
        match e {
            Expr::Var(n) => match types.get(n) {
                Some(TypeExpr::Slice { elem, .. }) => Ok((n.clone(), (**elem).clone())),
                _ => Err(self.err(format!("kernel {what} `{n}` is not a slice"))),
            },
            _ => Err(self.err(format!("kernel {what} must be a slice variable"))),
        }
    }

    fn next_name(&mut self, what: &str) -> String {
        let n = wgsl_ident(&format!("{}_{what}_{}", self.func.name, self.k_idx));
        self.k_idx += 1;
        n
    }

    fn region(&mut self, rid: RegionId, types: &mut HashMap<String, TypeExpr>) -> WResult<Vec<Option<TypeExpr>>> {
        let m = self.m;
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            self.at = Some(node.span);
            let tys: Vec<Option<TypeExpr>> = match &node.kind {
                NodeKind::ParMap { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let r = self.par_loop(nid, LoopKind::Map, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParMapReduce { op, acc_ty, init, in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let lk = LoopKind::Reduce { op: *op, acc_ty: acc_ty.clone(), init: init.clone() };
                    let r = self.par_loop(nid, lk, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![Some(acc_ty.clone())]
                }
                NodeKind::ParFor { out_slice, idx_var, body, .. } => {
                    let r = self.par_loop(nid, LoopKind::For, None, out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParCompact { .. } => {
                    self.pasa(Err(self.err("`par_compact` is not lowered to WGSL yet")))?;
                    vec![Some(TypeExpr::u64_wrap())]
                }
                NodeKind::ParBlocks { .. } => {
                    self.pasa(Err(self.err("`par_blocks` is not lowered to WGSL yet")))?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                    let r = self.batch_dot_call(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == RELU_F32 => {
                    let r = self.relu_call(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Gamma { then_region, else_region, .. } => {
                    let a = self.region(*then_region, &mut types.clone())?;
                    let b = self.region(*else_region, &mut types.clone())?;
                    merge_types(a, b)
                }
                NodeKind::Contract { fast, fallback, .. } => {
                    let a = self.region(*fast, &mut types.clone())?;
                    let b = self.region(*fallback, &mut types.clone())?;
                    merge_types(a, b)
                }
                NodeKind::Variant { arms, otherwise, .. } => {
                    let mut acc = Vec::new();
                    for b in arms.iter().map(|(_, r)| r).chain([otherwise]) {
                        let t = self.region(*b, &mut types.clone())?;
                        acc = merge_types(acc, t);
                    }
                    acc
                }
                NodeKind::Alt { branches, .. } => {
                    let mut acc = Vec::new();
                    for b in branches {
                        let t = self.region(*b, &mut types.clone())?;
                        acc = merge_types(acc, t);
                    }
                    acc
                }
                NodeKind::ThetaWhile { inits, idx_var, acc_vars, body, .. } => {
                    let mut inner = types.clone();
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, types)).collect();
                    inner.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    for (v, t) in acc_vars.iter().zip(&acc_tys) {
                        if let Some(t) = t {
                            inner.insert(v.clone(), t.clone());
                        }
                    }
                    self.region(*body, &mut inner)?;
                    acc_tys
                }
                NodeKind::ThetaSeq { in_slice, spans, segment, inits, idx_var, acc_vars, elem_var, body, .. } => {
                    if spans.is_some() {
                        self.pasa(Err(self.err("`theta_seq` with `spans` is not lowered to WGSL yet")))?;
                    }
                    let mut inner = types.clone();
                    if let Some((_, j)) = segment {
                        inner.insert(j.clone(), TypeExpr::u64_wrap());
                    }
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, &inner)).collect();
                    inner.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    for (v, t) in acc_vars.iter().zip(&acc_tys) {
                        if let Some(t) = t {
                            inner.insert(v.clone(), t.clone());
                        }
                    }
                    if let Some(TypeExpr::Slice { elem, .. }) = self.expr_ty(in_slice, types) {
                        inner.insert(elem_var.clone(), *elem);
                    }
                    self.region(*body, &mut inner)?;
                    acc_tys
                }
                other => self.infer(other, types),
            };
            for (b, t) in node.bindings.iter().zip(tys) {
                if let Some(t) = t {
                    types.insert(b.clone(), t);
                }
            }
        }
        Ok(terminator_exprs(&m.region(rid).term).into_iter().map(|e| self.expr_ty(e, types)).collect())
    }

    fn infer(&self, kind: &NodeKind, types: &HashMap<String, TypeExpr>) -> Vec<Option<TypeExpr>> {
        match kind {
            NodeKind::Const { ty, .. } => vec![Some(ty.clone())],
            NodeKind::SliceLen { .. } => vec![Some(TypeExpr::u64_wrap())],
            NodeKind::Cast { target_ty, .. } => vec![Some(target_ty.clone())],
            NodeKind::PrimOp { name, sem, args } => {
                let at: Vec<Option<TypeExpr>> = args.iter().map(|a| self.expr_ty(a, types)).collect();
                vec![prim_result_type(name, sem.as_ref(), &at)]
            }
            NodeKind::FieldGet { base, field } => {
                vec![self.expr_ty(&Expr::Field(Box::new(base.clone()), field.clone()), types)]
            }
            NodeKind::RegionAlloc { region, elem_ty, .. } => vec![
                Some(TypeExpr::Slice { region: region.clone(), cap: CapMode::Mut, elem: Box::new(elem_ty.clone()) }),
                Some(TypeExpr::StateToken(region.clone())),
            ],
            NodeKind::Load { slice, .. } | NodeKind::AtomicRmw { slice, .. } | NodeKind::AtomicCas { slice, .. } => {
                match self.expr_ty(slice, types) {
                    Some(TypeExpr::Slice { elem, .. }) => vec![Some(*elem)],
                    _ => vec![],
                }
            }
            NodeKind::RegionSplit { slice, left, right, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { cap, elem, .. }) => vec![
                    Some(TypeExpr::Slice { region: left.clone(), cap, elem: elem.clone() }),
                    Some(TypeExpr::Slice { region: right.clone(), cap, elem }),
                ],
                _ => vec![],
            },
            NodeKind::SliceSub { slice, .. } => vec![self.expr_ty(slice, types)],
            NodeKind::RegionFreeze { slice, frozen, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { elem, .. }) => vec![
                    Some(TypeExpr::Slice { region: frozen.clone(), cap: CapMode::Shr, elem }),
                    Some(TypeExpr::StateToken(frozen.clone())),
                ],
                _ => vec![],
            },
            NodeKind::RegionBytes { region, .. } => vec![
                Some(TypeExpr::Slice {
                    region: region.clone(),
                    cap: CapMode::Shr,
                    elem: Box::new(TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap }),
                }),
                Some(TypeExpr::StateToken(region.clone())),
            ],
            NodeKind::RegionView { slice, view, elem_ty, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { cap, .. }) => vec![
                    Some(TypeExpr::Slice {
                        region: view.clone(),
                        cap: if cap == CapMode::Shr { cap } else { CapMode::Mut },
                        elem: Box::new(elem_ty.clone()),
                    }),
                    Some(TypeExpr::StateToken(view.clone())),
                ],
                _ => vec![],
            },
            NodeKind::Fold { acc_ty, .. } => vec![Some(acc_ty.clone())],
            NodeKind::Call { callee, .. } => self.m.find_function(callee).map_or(vec![], |f| {
                f.returns.iter().map(|(_, t)| Some(t.clone())).collect()
            }),
            NodeKind::ForeignCall { callee, .. } => self.m.find_foreign(callee).map_or(vec![], |f| {
                f.returns.iter().map(|t| Some(t.clone())).collect()
            }),
            _ => vec![],
        }
    }

    fn batch_dot_call(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> WResult<()> {
        if args.len() < 4 {
            return Err(self.err("`osir.batch_dot_f32` expects at least 4 arguments"));
        }
        let (q, _) = self.slice_of(&args[0], types, "query")?;
        let (db, _) = self.slice_of(&args[1], types, "db")?;
        let (sc, _) = self.slice_of(&args[2], types, "scores")?;
        let Expr::Var(dim) = &args[3] else {
            return Err(self.err("`osir.batch_dot_f32` dim must be a variable"));
        };
        let k_id = self.out.kernels.len();
        let pfx = format!("k{k_id}");
        let name = self.next_name("batch_dot");
        let tg = self.tg;
        let wk = WgslKernel {
            kernel: MetalKernel {
                function: self.func.name.clone(),
                name: name.clone(),
                node: nid,
                kind: MetalKernelKind::BatchDot,
                threads: MetalThreads::LenOf(sc.clone()),
                buffers: vec![
                    MetalBuffer::Slice { name: q.clone(), write: false },
                    MetalBuffer::Slice { name: db.clone(), write: false },
                    MetalBuffer::Slice { name: sc.clone(), write: true },
                    MetalBuffer::Count,
                    MetalBuffer::CaptureU32(dim.clone()),
                ],
                lanes: 1,
                tile: 0,
            },
            workgroup_size: tg,
            storage: vec![
                WgslStorage { binding: 0, buffer: MetalBuffer::Slice { name: q, write: false }, elem: "f32".into(), packed_bits: 0 },
                WgslStorage { binding: 1, buffer: MetalBuffer::Slice { name: db, write: false }, elem: "f32".into(), packed_bits: 0 },
                WgslStorage { binding: 2, buffer: MetalBuffer::Slice { name: sc, write: true }, elem: "f32".into(), packed_bits: 0 },
            ],
            params_binding: Some(3),
            params: vec![
                WgslParam { slot: 0, words: 1, role: WgslParamRole::Count },
                WgslParam { slot: 1, words: 1, role: WgslParamRole::CaptureU32(dim.clone()) },
            ],
            param_vec4s: 1,
            uses_f16: false,
        };
        write_kernel_meta(&mut self.out.body, &wk);
        let _ = writeln!(
            self.out.body,
            "@group(0) @binding(0) var<storage, read> {pfx}_query: array<f32>;\n\
             @group(0) @binding(1) var<storage, read> {pfx}_db: array<f32>;\n\
             @group(0) @binding(2) var<storage, read_write> {pfx}_scores: array<f32>;\n\
             @group(0) @binding(3) var<uniform> {pfx}_params: array<vec4<u32>, 1>;\n\
             @compute @workgroup_size({tg})\n\
             fn {name}(@builtin(global_invocation_id) osir_gid_v: vec3<u32>) {{\n\
             \tlet gid: u32 = osir_gid_v.x;\n\
             \tlet m: u32 = {pfx}_params[0u][0u];\n\
             \tlet dim: u32 = {pfx}_params[0u][1u];\n\
             \tif (gid >= m) {{ return; }}\n\
             \tlet base: u32 = gid * dim;\n\
             \tvar acc: f32 = 0.0;\n\
             \tfor (var j: u32 = 0u; j < dim; j = j + 1u) {{\n\
             \t\tacc = fma({pfx}_query[j], {pfx}_db[base + j], acc);\n\
             \t}}\n\
             \t{pfx}_scores[gid] = acc;\n\
             }}\n"
        );
        self.out.kernels.push(wk);
        Ok(())
    }

    fn relu_call(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> WResult<()> {
        if args.len() < 2 {
            return Err(self.err("`osir.relu_f32` expects input and output slices"));
        }
        let (in_name, _) = self.slice_of(&args[0], types, "input")?;
        let (out_name, _) = self.slice_of(&args[1], types, "output")?;
        let k_id = self.out.kernels.len();
        let pfx = format!("k{k_id}");
        let name = self.next_name("relu");
        let tg = self.tg;
        let wk = WgslKernel {
            kernel: MetalKernel {
                function: self.func.name.clone(),
                name: name.clone(),
                node: nid,
                kind: MetalKernelKind::Relu,
                threads: MetalThreads::LenOf(in_name.clone()),
                buffers: vec![
                    MetalBuffer::Slice { name: in_name.clone(), write: false },
                    MetalBuffer::Slice { name: out_name.clone(), write: true },
                    MetalBuffer::Count,
                ],
                lanes: 1,
                tile: 0,
            },
            workgroup_size: tg,
            storage: vec![
                WgslStorage { binding: 0, buffer: MetalBuffer::Slice { name: in_name, write: false }, elem: "f32".into(), packed_bits: 0 },
                WgslStorage { binding: 1, buffer: MetalBuffer::Slice { name: out_name, write: true }, elem: "f32".into(), packed_bits: 0 },
            ],
            params_binding: Some(2),
            params: vec![WgslParam { slot: 0, words: 1, role: WgslParamRole::Count }],
            param_vec4s: 1,
            uses_f16: false,
        };
        write_kernel_meta(&mut self.out.body, &wk);
        let _ = writeln!(
            self.out.body,
            "@group(0) @binding(0) var<storage, read> {pfx}_in: array<f32>;\n\
             @group(0) @binding(1) var<storage, read_write> {pfx}_out: array<f32>;\n\
             @group(0) @binding(2) var<uniform> {pfx}_params: array<vec4<u32>, 1>;\n\
             @compute @workgroup_size({tg})\n\
             fn {name}(@builtin(global_invocation_id) osir_gid_v: vec3<u32>) {{\n\
             \tlet gid: u32 = osir_gid_v.x;\n\
             \tif (gid >= {pfx}_params[0u][0u]) {{ return; }}\n\
             \tlet x: f32 = {pfx}_in[gid];\n\
             \t{pfx}_out[gid] = select(0.0, x, x > 0.0);\n\
             }}\n"
        );
        self.out.kernels.push(wk);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn par_loop(
        &mut self,
        nid: NodeId,
        kind: LoopKind,
        input: Option<(&Expr, &String)>,
        out_slice: &Expr,
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
    ) -> WResult<()> {
        let (out_name, out_ty) = self.slice_of(out_slice, types, "output")?;
        let input = match input {
            Some((s, ev)) => Some((self.slice_of(s, types, "input")?, ev.clone())),
            None => None,
        };
        if let LoopKind::Reduce { op, acc_ty, .. } = &kind {
            self.pasa(reduce_tree_ok(*op, acc_ty).map_err(|e| self.err(e)))?;
        }
        let (out_st_ty, out_elem_name, _) = storage_elem_ty(self.m, &out_ty, true, &self.out.records)
            .map_err(|e| self.err(e))?;
        let in_info = match &input {
            Some(((in_name, in_ty), _)) => {
                let (st_ty, elem_name, packed) = storage_elem_ty(self.m, in_ty, false, &self.out.records)
                    .map_err(|e| self.err(e))?;
                let atomic = match types.get(in_name) {
                    Some(TypeExpr::Slice { cap, .. }) => wgsl_atomic_ty(*cap, in_ty).map_err(|e| self.err(e))?,
                    _ => None,
                };
                Some((in_name.clone(), in_ty.clone(), st_ty, elem_name, packed, atomic))
            }
            None => None,
        };

        let k_id = self.out.kernels.len();
        let pfx = format!("k{k_id}");
        let (what, threads) = match (&kind, &input) {
            (LoopKind::Map, Some(((i, _), _))) => ("par_map", MetalThreads::LenOf(i.clone())),
            (LoopKind::Reduce { .. }, Some(((i, _), _))) => ("par_reduce", MetalThreads::LenOf(i.clone())),
            _ => ("par_for", MetalThreads::LenOf(out_name.clone())),
        };
        let name = self.next_name(what);

        let mut kb = KernelBuilder::new(self.m, &self.func.name, &pfx, types, &self.out.records, self.out.limites.as_ref());
        kb.uses_i64 = true; // idx es u64<wrap>
        kb.locals.insert(idx_var.to_string(), ("osir_idx".into(), TypeExpr::u64_wrap()));
        if let Some((_, in_ty, _, _, packed, atomic)) = &in_info {
            let elem_expr = if atomic.is_some() {
                format!("atomicLoad(&{pfx}_in[gid])")
            } else if *packed > 0 {
                unpack_packed_load(&format!("{pfx}_in"), "gid", in_ty)
            } else {
                format!("{pfx}_in[gid]")
            };
            let rt = kb.ty(in_ty)?;
            let ev = &input.as_ref().unwrap().1;
            let v = kb.tmp(&rt, elem_expr);
            kb.locals.insert(ev.clone(), (v, in_ty.clone()));
        }

        let hints: Vec<Option<TypeExpr>> = match &kind {
            LoopKind::Reduce { acc_ty, .. } => vec![Some(out_ty.clone()), Some(acc_ty.clone())],
            _ => vec![Some(out_ty.clone())],
        };
        let ys = kb.body(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err(format!("loop body yields {} values, expected {}", ys.len(), hints.len())));
        }
        let out_reg = kb.ty(&out_ty)?;
        if kb.ty(&ys[0].1)? != out_reg {
            return Err(self.err("value written to the output slice has the wrong type"));
        }

        let is_reduce = matches!(kind, LoopKind::Reduce { .. });
        let ind = kb.ind();
        kb.lines.push(format!("{ind}{pfx}_out[gid] = {};", ys[0].0));

        let mut tree = None;
        let mkind = match &kind {
            LoopKind::Map => MetalKernelKind::Map,
            LoopKind::For => MetalKernelKind::For,
            LoopKind::Reduce { op, acc_ty, init } => {
                let acc_reg = kb.ty(acc_ty)?;
                if kb.ty(&ys[1].1)? != acc_reg {
                    return Err(self.err("accumulator contribution has the wrong type"));
                }
                let (acc_st_ty, acc_elem_name, acc_packed) =
                    storage_elem_ty(self.m, acc_ty, true, &self.out.records).map_err(|e| self.err(e))?;
                if acc_packed != 0 {
                    return Err(self.err("WGSL reductions require 32-bit or 64-bit accumulators"));
                }
                kb.lines.push(format!("{ind}osir_contrib = {};", ys[1].0));
                let identity = kb.reduce_identity(*op, acc_ty)?;
                let comb = kb.reduce_step(*op, acc_ty, &format!("{pfx}_shared[lid]"), &format!("{pfx}_shared[lid + s]"))?;
                tree = Some((acc_st_ty, acc_elem_name, identity, comb));
                MetalKernelKind::Reduce { op: *op, acc_ty: acc_ty.clone(), init: init.clone(), threadgroup: self.tg }
            }
        };

        // Montar bindings storage + un único uniform `kN_params` para todos los escalares.
        let mut storage = Vec::new();
        let mut bufs = Vec::new();
        let mut decls = String::new();
        let mut next_b = 0u32;

        if let Some((in_name, _, st_ty, elem_name, packed, atomic)) = &in_info {
            let (mode, arr_ty) = match atomic {
                Some(a) => ("read_write", a.to_string()),
                None => ("read", st_ty.clone()),
            };
            let _ = writeln!(decls, "@group(0) @binding({next_b}) var<storage, {mode}> {pfx}_in: array<{arr_ty}>;");
            storage.push(WgslStorage {
                binding: next_b,
                buffer: MetalBuffer::Slice { name: in_name.clone(), write: false },
                elem: elem_name.clone(),
                packed_bits: *packed,
            });
            bufs.push(MetalBuffer::Slice { name: in_name.clone(), write: false });
            next_b += 1;
        }
        let _ = writeln!(decls, "@group(0) @binding({next_b}) var<storage, read_write> {pfx}_out: array<{out_st_ty}>;");
        storage.push(WgslStorage {
            binding: next_b,
            buffer: MetalBuffer::Slice { name: out_name.clone(), write: true },
            elem: out_elem_name,
            packed_bits: 0,
        });
        bufs.push(MetalBuffer::Slice { name: out_name.clone(), write: true });
        next_b += 1;

        if let Some((acc_st_ty, acc_elem_name, _, _)) = &tree {
            let _ = writeln!(decls, "@group(0) @binding({next_b}) var<storage, read_write> {pfx}_partial: array<{acc_st_ty}>;");
            storage.push(WgslStorage {
                binding: next_b,
                buffer: MetalBuffer::Partial,
                elem: acc_elem_name.clone(),
                packed_bits: 0,
            });
            bufs.push(MetalBuffer::Partial);
            next_b += 1;
        }
        if kb.traps {
            let _ = writeln!(decls, "@group(0) @binding({next_b}) var<storage, read_write> {pfx}_trap: atomic<u32>;");
            storage.push(WgslStorage { binding: next_b, buffer: MetalBuffer::Trap, elem: "u32".into(), packed_bits: 0 });
            bufs.push(MetalBuffer::Trap);
            next_b += 1;
        }
        for sl in &kb.slices {
            let (mode, arr_ty) = match sl.atomic {
                Some(a) => ("read_write", a.to_string()),
                None => ("read", sl.storage_ty.clone()),
            };
            let _ = writeln!(
                decls,
                "@group(0) @binding({next_b}) var<storage, {mode}> {pfx}_{}: array<{arr_ty}>; // slice `{}`",
                sl.var, sl.orig
            );
            storage.push(WgslStorage {
                binding: next_b,
                buffer: MetalBuffer::Slice { name: sl.orig.clone(), write: false },
                elem: sl.elem_name.clone(),
                packed_bits: sl.packed_bits,
            });
            bufs.push(MetalBuffer::Slice { name: sl.orig.clone(), write: false });
            next_b += 1;
        }

        // Uniform único para count, longitudes de slices y capturas.
        let mut params = Vec::new();
        let mut pro = String::new();
        let mut slot = 0u32;
        params.push(WgslParam { slot, words: 1, role: WgslParamRole::Count });
        bufs.push(MetalBuffer::Count);
        let _ = writeln!(pro, "\tlet osir_n: u32 = {pfx}_params[0u][0u];");
        slot += 1;
        if kb.uses_strict_f32 {
            // Slot 1 se reserva siempre a 0u en el uniform: barrera opaca para impedir
            // que el compilador de GPU reasocie o contraiga operaciones `f32<ieee754>`.
            let _ = writeln!(pro, "\tlet osir_z0: u32 = {pfx}_params[0u][1u];");
            slot += 1;
        }

        for sl in &kb.slices {
            if !slot.is_multiple_of(2) {
                slot += 1;
            }
            params.push(WgslParam { slot, words: 2, role: WgslParamRole::Len(sl.orig.clone()) });
            bufs.push(MetalBuffer::Len(sl.orig.clone()));
            let lo = format!("{pfx}_params[{}u][{}u]", slot >> 2, slot & 3);
            let hi = format!("{pfx}_params[{}u][{}u]", (slot + 1) >> 2, (slot + 1) & 3);
            let _ = writeln!(pro, "\tlet {}_len: vec2<u32> = vec2<u32>({lo}, {hi});", sl.var);
            slot += 2;
        }
        let captures = std::mem::take(&mut kb.captures);
        for (orig, var, ty) in &captures {
            let words = scalar_words(self.m, ty).map_err(|e| self.err(e))?;
            if words >= 2 && !slot.is_multiple_of(2) {
                slot += 1;
            }
            let rt = kb.ty(ty)?;
            let expr = unpack_param_expr(self.m, &pfx, ty, slot).map_err(|e| self.err(e))?;
            params.push(WgslParam {
                slot,
                words,
                role: WgslParamRole::Capture { name: orig.clone(), ty: short_ty_name(ty) },
            });
            bufs.push(MetalBuffer::Capture(orig.clone()));
            let _ = writeln!(pro, "\tlet {var}: {rt} = {expr}; // captura `{orig}`");
            slot += words;
        }

        let param_vec4s = slot.div_ceil(4).max(1);
        let params_binding = next_b;
        let _ = writeln!(
            decls,
            "@group(0) @binding({params_binding}) var<uniform> {pfx}_params: array<vec4<u32>, {param_vec4s}>;"
        );
        let mut joins = false;
        if let Some((acc_st_ty, _, identity, comb)) = &tree {
            let shared = format!("var<workgroup> {pfx}_shared: array<{acc_st_ty}, {}>;\n", self.tg);
            let join = match &kind {
                LoopKind::Reduce { op, .. } => bytes::subgroup_reduce(&pfx, *op, acc_st_ty, identity, comb, &shared, self.tg),
                _ => None,
            };
            joins = join.is_some();
            decls += &join.unwrap_or(shared);
        }
        self.out.uses_subgroups |= joins;

        self.out.uses_f16 |= kb.uses_f16;
        self.out.uses_i64 |= kb.uses_i64;
        self.out.uses_f32_helpers |= kb.uses_f32_helpers;
        self.out.uses_f16_helpers |= kb.uses_f16_helpers;
        self.out.dots.append(&mut kb.dots);

        let wk = WgslKernel {
            kernel: MetalKernel {
                function: self.func.name.clone(),
                name: name.clone(),
                node: nid,
                kind: mkind,
                threads,
                buffers: bufs,
                lanes: 1,
                tile: 0,
            },
            workgroup_size: self.tg,
            storage,
            params_binding: Some(params_binding),
            params,
            param_vec4s,
            uses_f16: kb.uses_f16,
        };

        write_kernel_meta(&mut self.out.body, &wk);
        self.out.body.push_str(&decls);
        let tg = self.tg;
        let _ = writeln!(self.out.body, "@compute @workgroup_size({tg})");
        if is_reduce {
            let _ = writeln!(
                self.out.body,
                "fn {name}(\n\
                 \t@builtin(global_invocation_id) osir_gid_v: vec3<u32>,\n\
                 \t@builtin(local_invocation_index) lid: u32,\n\
                 \t@builtin(workgroup_id) osir_wid_v: vec3<u32>,\n\
                 ) {{"
            );
        } else {
            let _ = writeln!(self.out.body, "fn {name}(@builtin(global_invocation_id) osir_gid_v: vec3<u32>) {{");
        }
        let _ = writeln!(self.out.body, "\tlet gid: u32 = osir_gid_v.x;");
        self.out.body.push_str(&pro);
        if let Some((acc_st_ty, _, identity, comb)) = tree {
            let _ = writeln!(self.out.body, "\tvar osir_contrib: {acc_st_ty} = {identity};");
            let _ = writeln!(self.out.body, "\tif (gid < osir_n) {{");
            let _ = writeln!(self.out.body, "\t\tlet osir_idx: vec2<u32> = vec2<u32>(gid, 0u);");
            for l in &kb.lines {
                let _ = writeln!(self.out.body, "{l}");
            }
            let _ = writeln!(self.out.body, "\t}}");
            if joins {
                let _ = writeln!(
                    self.out.body,
                    "\tlet osir_total: {acc_st_ty} = {pfx}_junta(osir_contrib, lid);\n\
                     \tif (lid == 0u) {{ {pfx}_partial[osir_wid_v.x] = osir_total; }}\n\
                     }}\n"
                );
                self.out.kernels.push(wk);
                return Ok(());
            }
            let _ = writeln!(
                self.out.body,
                "\t{pfx}_shared[lid] = osir_contrib;\n\
                 \tworkgroupBarrier();\n\
                 \tvar s: u32 = {tg}u >> 1u;\n\
                 \twhile (s > 0u) {{\n\
                 \t\tif (lid < s) {{\n\
                 \t\t\t{pfx}_shared[lid] = {comb};\n\
                 \t\t}}\n\
                 \t\tworkgroupBarrier();\n\
                 \t\ts = s >> 1u;\n\
                 \t}}\n\
                 \tif (lid == 0u) {{\n\
                 \t\t{pfx}_partial[osir_wid_v.x] = {pfx}_shared[0u];\n\
                 \t}}\n\
                 }}\n"
            );
        } else {
            let _ = writeln!(self.out.body, "\tif (gid >= osir_n) {{ return; }}");
            let _ = writeln!(self.out.body, "\tlet osir_idx: vec2<u32> = vec2<u32>(gid, 0u);");
            for l in &kb.lines {
                let _ = writeln!(self.out.body, "{l}");
            }
            let _ = writeln!(self.out.body, "}}\n");
        }
        self.out.kernels.push(wk);
        Ok(())
    }
}

fn unpack_packed_load(buf: &str, idx_u32: &str, elem: &TypeExpr) -> String {
    match elem {
        TypeExpr::Int { signed: false, width: IntWidth::W8, .. } => {
            format!("(({buf}[({idx_u32}) >> 2u] >> ((({idx_u32}) & 3u) * 8u)) & 0xffu)")
        }
        TypeExpr::Int { signed: true, width: IntWidth::W8, .. } => {
            format!("(bitcast<i32>((({buf}[({idx_u32}) >> 2u] >> ((({idx_u32}) & 3u) * 8u)) & 0xffu) << 24u) >> 24u)")
        }
        TypeExpr::Int { signed: false, width: IntWidth::W16, .. } => {
            format!("(({buf}[({idx_u32}) >> 1u] >> ((({idx_u32}) & 1u) * 16u)) & 0xffffu)")
        }
        TypeExpr::Int { signed: true, width: IntWidth::W16, .. } => {
            format!("(bitcast<i32>((({buf}[({idx_u32}) >> 1u] >> ((({idx_u32}) & 1u) * 16u)) & 0xffffu) << 16u) >> 16u)")
        }
        _ => format!("{buf}[{idx_u32}]"),
    }
}

// ---------------------------------------------------------------------------
// Construcción del cuerpo de un núcleo WGSL
// ---------------------------------------------------------------------------

struct SliceRef {
    orig: String,
    var: String,
    elem: TypeExpr,
    storage_ty: String,
    elem_name: String,
    packed_bits: u32,
    atomic: Option<&'static str>,
}

struct KernelBuilder<'a> {
    m: &'a Module,
    fn_name: String,
    dentro_de: Option<String>,
    pfx: String,
    at: Option<Span>,
    outer: &'a HashMap<String, TypeExpr>,
    records: &'a RefCell<BTreeSet<String>>,
    limites: Option<&'a RefCell<Vec<GpuLimit>>>,
    locals: HashMap<String, (String, TypeExpr)>,
    captures: Vec<(String, String, TypeExpr)>,
    slices: Vec<SliceRef>,
    traps: bool,
    uses_f16: bool,
    uses_i64: bool,
    uses_strict_f32: bool,
    uses_f32_helpers: bool,
    uses_f16_helpers: bool,
    dots: BTreeSet<bytes::Dot4>,
    lines: Vec<String>,
    depth: usize,
    next: u32,
    inline_depth: u32,
}

impl<'a> KernelBuilder<'a> {
    fn new(
        m: &'a Module,
        fn_name: &str,
        pfx: &str,
        outer: &'a HashMap<String, TypeExpr>,
        records: &'a RefCell<BTreeSet<String>>,
        limites: Option<&'a RefCell<Vec<GpuLimit>>>,
    ) -> Self {
        Self {
            m,
            fn_name: fn_name.to_string(),
            dentro_de: None,
            pfx: pfx.to_string(),
            at: None,
            outer,
            records,
            limites,
            locals: HashMap::new(),
            captures: Vec::new(),
            slices: Vec::new(),
            traps: false,
            uses_f16: false,
            uses_i64: false,
            uses_strict_f32: false,
            uses_f32_helpers: false,
            uses_f16_helpers: false,
            dots: BTreeSet::new(),
            lines: Vec::new(),
            depth: 0,
            next: 0,
            inline_depth: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError {
            function: self.dentro_de.as_ref().unwrap_or(&self.fn_name).clone(),
            message: msg.into(),
            at: self.at,
        }
    }

    fn pasa(&self, r: WResult<()>) -> WResult<()> {
        let Some(lim) = self.limites else { return r };
        if let Err(e) = r {
            if e.message.is_empty() {
                return Ok(());
            }
            let mut list = lim.borrow_mut();
            let pos = list
                .iter()
                .position(|l| l.error.function == e.function && l.error.message == e.message);
            let entry = match pos {
                Some(i) => &mut list[i],
                None => {
                    list.push(GpuLimit {
                        error: e.clone(),
                        also: Vec::new(),
                        callers: BTreeSet::new(),
                    });
                    list.last_mut().unwrap()
                }
            };
            if e.function != self.fn_name {
                entry.callers.insert(self.fn_name.clone());
            }
            if let Some(at) = e.at.filter(|at| entry.error.at != Some(*at))
                && let Err(k) = entry.also.binary_search_by_key(&(at.line, at.col), |s| (s.line, s.col))
            {
                entry.also.insert(k, at);
            }
        }
        Ok(())
    }

    fn ty(&mut self, t: &TypeExpr) -> WResult<String> {
        if matches!(t, TypeExpr::Float { width: FloatWidth::F16, .. }) {
            self.uses_f16 = true;
        }
        if matches!(t, TypeExpr::Int { width: IntWidth::W64, .. }) {
            self.uses_i64 = true;
        }
        if let TypeExpr::Named(n) = t
            && let Some(d) = self.m.find_type(n)
        {
            for (_, ft) in &d.fields {
                if matches!(ft, TypeExpr::Float { width: FloatWidth::F16, .. }) {
                    self.uses_f16 = true;
                }
                if matches!(ft, TypeExpr::Int { width: IntWidth::W64, .. }) {
                    self.uses_i64 = true;
                }
            }
        }
        wgsl_reg_ty(self.m, t, self.records).map_err(|e| self.err(e))
    }

    fn ind(&self) -> String {
        "\t".repeat(1 + self.depth)
    }

    fn push(&mut self, s: impl AsRef<str>) {
        let l = format!("{}{}", self.ind(), s.as_ref());
        self.lines.push(l);
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("t{}", self.next)
    }

    fn tmp(&mut self, t: &str, e: impl AsRef<str>) -> String {
        let n = self.fresh();
        self.push(format!("let {n}: {t} = {};", e.as_ref()));
        n
    }

    fn trap_if(&mut self, cond: &str, code: u32) {
        self.traps = true;
        let pfx = self.pfx.clone();
        self.push(format!("if ({cond}) {{ atomicOr(&{pfx}_trap, {code}u); }}"));
    }

    fn read_slice(&mut self, sname: &str) -> WResult<(String, TypeExpr, u32, bool)> {
        let (cap, elem) = match self.outer.get(sname) {
            Some(TypeExpr::Slice { cap, elem, .. }) => (*cap, (**elem).clone()),
            _ => return Err(self.err(format!("`{sname}` is not a slice"))),
        };
        let (storage_ty, elem_name, packed_bits) =
            storage_elem_ty(self.m, &elem, false, self.records).map_err(|e| self.err(e))?;
        let atomic = wgsl_atomic_ty(cap, &elem).map_err(|e| self.err(e))?;
        self.ty(&elem)?;
        self.uses_i64 = true;
        if let Some(s) = self.slices.iter().find(|s| s.orig == sname) {
            return Ok((s.var.clone(), s.elem.clone(), s.packed_bits, s.atomic.is_some()));
        }
        let var = format!("sl{}", self.slices.len());
        self.slices.push(SliceRef {
            orig: sname.to_string(),
            var: var.clone(),
            elem: elem.clone(),
            storage_ty,
            elem_name,
            packed_bits,
            atomic,
        });
        Ok((var, elem, packed_bits, atomic.is_some()))
    }

    fn expr(&mut self, e: &Expr, hint: Option<&TypeExpr>) -> WResult<(String, TypeExpr)> {
        match e {
            Expr::Var(n) => {
                if let Some(v) = self.locals.get(n) {
                    return if v.0 == "\0" { Err(self.err("")) } else { Ok(v.clone()) };
                }
                if self.inline_depth > 0 {
                    return Err(self.err(format!("`{n}` is not defined in the called function")));
                }
                if let Some((_, v, t)) = self.captures.iter().find(|(o, _, _)| o == n) {
                    return Ok((v.clone(), t.clone()));
                }
                let t = self
                    .outer
                    .get(n)
                    .cloned()
                    .ok_or_else(|| self.err(format!("cannot determine the type of captured value `{n}`")))?;
                if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                    return Err(self.err(format!("kernel body captures non-scalar value `{n}`")));
                }
                self.ty(&t)?;
                let var = format!("cap{}", self.captures.len());
                self.captures.push((n.clone(), var.clone(), t.clone()));
                Ok((var, t))
            }
            Expr::Lit(lit, ty_opt) => {
                let t = ty_opt.clone().or_else(|| hint.cloned()).unwrap_or(match lit {
                    Literal::Bool(_) => TypeExpr::Bool,
                    Literal::UInt(_) => TypeExpr::u64_wrap(),
                    Literal::Float(_) => TypeExpr::f64_ieee(),
                });
                let wt = self.ty(&t)?;
                let s = match (lit, &t) {
                    (Literal::Bool(b), TypeExpr::Bool) => b.to_string(),
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        wgsl_f16_lit(f16_from_f64(*f))
                    }
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        wgsl_f16_lit(f16_from_int(false, *u as u128))
                    }
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F32, .. }) => wgsl_f32_lit(*f as f32),
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F32, .. }) => wgsl_f32_lit(*u as f32),
                    (Literal::UInt(u), TypeExpr::Int { signed, width, .. }) => match int_bits(*width) {
                        64 => wgsl_u64_lit(*u),
                        32 => if *signed {
                            format!("bitcast<i32>(0x{:08x}u)", *u as u32)
                        } else {
                            format!("0x{:08x}u", *u as u32)
                        },
                        16 => if *signed {
                            format!("{}i", *u as i16 as i32)
                        } else {
                            format!("{}u", *u as u16 as u32)
                        },
                        8 => if *signed {
                            format!("{}i", *u as i8 as i32)
                        } else {
                            format!("{}u", *u as u8 as u32)
                        },
                        _ => return Err(self.err(format!("unsupported integer literal type {wt}"))),
                    },
                    _ => return Err(self.err(format!("literal {lit:?} cannot have type {t:?}"))),
                };
                Ok((s, t))
            }
            Expr::Index(base, idx) => {
                let Expr::Var(sname) = base.as_ref() else {
                    return Err(self.err("only slice variables can be indexed in a WGSL kernel"));
                };
                let (var, elem, packed, atomic) = self.read_slice(sname)?;
                let et = self.ty(&elem)?;
                let (iv, it) = self.expr(idx, Some(&TypeExpr::u64_wrap()))?;
                if !matches!(it, TypeExpr::Int { .. }) {
                    return Err(self.err("slice index must be an integer"));
                }
                let idx64 = self.widen_u64(&iv, &it)?;
                let i = self.tmp("vec2<u32>", idx64);
                let len = format!("{var}_len");
                self.uses_i64 = true;
                let oob = self.tmp("bool", format!("!osir_u64_lt({i}, {len})"));
                self.trap_if(&oob, TRAP_INDEX_OUT_OF_BOUNDS);
                let safe_i = self.tmp("u32", format!("select({i}.x, 0u, {oob})"));
                let buf = format!("{}_{var}", self.pfx);
                let loaded = if atomic {
                    format!("atomicLoad(&{buf}[{safe_i}])")
                } else if packed > 0 {
                    unpack_packed_load(&buf, &safe_i, &elem)
                } else {
                    format!("{buf}[{safe_i}]")
                };
                let v = self.fresh();
                self.push(format!("var {v}: {et} = {};", wgsl_zero(&et)));
                self.push(format!("if (!{oob}) {{ {v} = {loaded}; }}"));
                Ok((v, elem))
            }
            Expr::Field(base, f) => {
                let (bv, bt) = self.expr(base, None)?;
                let TypeExpr::Named(n) = &bt else {
                    return Err(self.err(format!("field `{f}` of a non-record value")));
                };
                let ft = self
                    .m
                    .find_type(n)
                    .and_then(|d| d.fields.iter().find(|(x, _)| x == f))
                    .map(|(_, t)| t.clone())
                    .ok_or_else(|| self.err(format!("record `{n}` has no field `{f}`")))?;
                self.ty(&ft)?;
                Ok((format!("{bv}.{}", wgsl_ident(f)), ft))
            }
        }
    }

    fn widen_u64(&mut self, v: &str, t: &TypeExpr) -> WResult<String> {
        self.uses_i64 = true;
        Ok(match int_parts(t) {
            Some((_, 64, _)) => v.to_string(),
            Some((false, _, _)) => format!("vec2<u32>({v}, 0u)"),
            Some((true, _, _)) => format!("vec2<u32>(bitcast<u32>({v}), select(0u, 0xffffffffu, {v} < 0i))"),
            None => return Err(self.err("expected integer expression")),
        })
    }

    fn pair(
        &mut self,
        l: &Expr,
        r: &Expr,
        hint: Option<&TypeExpr>,
    ) -> WResult<((String, TypeExpr), (String, TypeExpr))> {
        if matches!(l, Expr::Lit(_, None)) && !matches!(r, Expr::Lit(_, None)) {
            let b = self.expr(r, hint)?;
            let a = self.expr(l, Some(&b.1))?;
            Ok((a, b))
        } else {
            let a = self.expr(l, hint)?;
            let b = self.expr(r, Some(&a.1))?;
            Ok((a, b))
        }
    }

    fn bind(&mut self, osir: &str, expr: String, t: TypeExpr) -> WResult<()> {
        if t.is_linear() {
            self.locals.insert(osir.to_string(), (expr, t));
            return Ok(());
        }
        let wt = self.ty(&t)?;
        let name = self.tmp(&wt, expr);
        self.locals.insert(osir.to_string(), (name, t));
        Ok(())
    }

    fn body(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> WResult<Vec<(String, TypeExpr)>> {
        let m = self.m;
        for &nid in &m.region(rid).nodes {
            let fondo = self.depth;
            let r = self.nodo(nid);
            if r.is_err() {
                self.pasa(r)?;
                self.depth = fondo;
                self.sin_valor(nid);
                self.mira_dentro(nid)?;
            }
        }
        terminator_exprs(&m.region(rid).term)
            .into_iter()
            .enumerate()
            .map(|(i, e)| self.expr(e, hints.get(i).and_then(|h| h.as_ref())))
            .collect()
    }

    fn sin_valor(&mut self, nid: NodeId) {
        let node = self.m.node(nid);
        for (i, b) in node.bindings.iter().enumerate() {
            let ty = match &node.kind {
                NodeKind::Const { ty, .. } | NodeKind::Cast { target_ty: ty, .. } => Some(ty),
                NodeKind::Fold { acc_ty, .. } if i == 0 => Some(acc_ty),
                NodeKind::Call { callee, .. } => self.m.find_function(callee).and_then(|f| f.returns.get(i)).map(|(_, t)| t),
                _ => None,
            };
            let v = match ty.filter(|t| wgsl_reg_ty(self.m, t, self.records).is_ok()) {
                Some(t) => {
                    let wt = wgsl_reg_ty(self.m, t, self.records).unwrap();
                    (wgsl_zero(&wt), t.clone())
                }
                None => ("\0".into(), TypeExpr::Bool),
            };
            self.locals.insert(b.clone(), v);
        }
    }

    fn mira_dentro(&mut self, nid: NodeId) -> WResult<()> {
        let kind = &self.m.node(nid).kind;
        match kind {
            NodeKind::Gamma { .. } => {}
            NodeKind::Fold { idx_var, .. } => {
                self.locals.insert(idx_var.clone(), (wgsl_u64_lit(0), TypeExpr::u64_wrap()));
            }
            NodeKind::ThetaWhile { idx_var, acc_vars, inits, .. } => {
                self.locals.insert(idx_var.clone(), (wgsl_u64_lit(0), TypeExpr::u64_wrap()));
                for (v, e) in acc_vars.iter().zip(inits) {
                    let val = match self.expr(e, None) {
                        Ok((_, t)) if wgsl_reg_ty(self.m, &t, self.records).is_ok() => {
                            let wt = wgsl_reg_ty(self.m, &t, self.records).unwrap();
                            (wgsl_zero(&wt), t)
                        }
                        _ => ("\0".into(), TypeExpr::Bool),
                    };
                    self.locals.insert(v.clone(), val);
                }
            }
            _ => return Ok(()),
        }
        for r in child_regions(kind) {
            let _ = self.body(r, &[]);
        }
        Ok(())
    }

    fn nodo(&mut self, nid: NodeId) -> WResult<()> {
        let node = self.m.node(nid).clone();
        self.at = Some(node.span);
        if let NodeKind::ForeignCall { callee, .. } = &node.kind
            && callee == osir_core::counts::COUNT
        {
            return Err(self.err("`--count` instrumentation is not supported on WGSL yet"));
        }
        let b = node.bindings.first().cloned().ok_or_else(|| self.err("kernel body node without binding"))?;
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                let (s, t) = self.expr(&Expr::Lit(lit.clone(), Some(ty.clone())), None)?;
                self.bind(&b, s, t)?;
            }
            NodeKind::Cast { target_ty, value } => {
                let (v, src) = self.expr(value, Some(target_ty))?;
                let e = self.cast(&v, &src, target_ty)?;
                self.bind(&b, e, target_ty.clone())?;
            }
            NodeKind::PrimOp { name, sem, args } => {
                let (e, t) = self.primop(name, sem.as_ref(), args)?;
                self.bind(&b, e, t)?;
            }
            NodeKind::FieldGet { base, field } => {
                let (s, t) = self.expr(&Expr::Field(Box::new(base.clone()), field.clone()), None)?;
                self.bind(&b, s, t)?;
            }
            NodeKind::SliceLen { slice: Expr::Var(s) } => {
                let (var, _, _, _) = self.read_slice(s)?;
                self.bind(&b, format!("{var}_len"), TypeExpr::u64_wrap())?;
            }
            NodeKind::Gamma { cond, then_region, else_region } => {
                self.gamma(&node.bindings, cond, *then_region, *else_region)?;
            }
            NodeKind::Call { callee, args, .. } if self.m.find_function(callee).is_some() => {
                self.inline_call(callee, args, &node.bindings)?;
            }
            NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, lend } => {
                for (lb, tok) in node.bindings[1..].iter().zip(lend) {
                    let (v, t) = self.expr(tok, None)?;
                    self.bind(lb, v, t)?;
                }
                let (ev, et) = self.expr(end, Some(&TypeExpr::u64_wrap()))?;
                let (sv, _) = self.expr(start, Some(&et))?;
                let (iv, _) = self.expr(init, Some(acc_ty))?;
                let acc = self.fold(*op, acc_ty, &sv, &ev, &et, &iv, idx_var, *body)?;
                self.locals.insert(b, (acc, acc_ty.clone()));
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                let (mv, mt) = self.expr(max, Some(&TypeExpr::u64_wrap()))?;
                let mv64 = self.widen_u64(&mv, &mt)?;
                let max_v = self.tmp("vec2<u32>", mv64);
                let mut accs = Vec::new();
                for (v, e) in acc_vars.iter().zip(inits) {
                    let (iv, it) = self.expr(e, None)?;
                    if it.is_linear() {
                        self.locals.insert(v.clone(), (String::new(), it.clone()));
                        accs.push((String::new(), it, String::new()));
                        continue;
                    }
                    let ty = self.ty(&it)?;
                    let a = self.fresh();
                    self.push(format!("var {a}: {ty} = {iv};"));
                    self.locals.insert(v.clone(), (a.clone(), it.clone()));
                    accs.push((a, it, ty));
                }
                let d = self.fresh();
                self.uses_i64 = true;
                self.push(format!("var {d}: vec2<u32> = vec2<u32>(0u, 0u);"));
                self.push(format!("while (osir_u64_lt({d}, {max_v})) {{"));
                self.depth += 1;
                self.locals.insert(idx_var.clone(), (d.clone(), TypeExpr::u64_wrap()));
                let mut hints = vec![Some(TypeExpr::Bool)];
                hints.extend(accs.iter().map(|(_, t, _)| Some(t.clone())));
                let ys = self.body(*body, &hints)?;
                if ys.len() != hints.len() {
                    return Err(self.err("`theta_while` body must yield `continue` and one value per accumulator"));
                }
                let c = self.tmp("bool", &ys[0].0);
                let mut tmps = Vec::new();
                for ((y, _), (a, it, ty)) in ys[1..].iter().zip(&accs) {
                    if it.is_linear() {
                        continue;
                    }
                    let t = self.tmp(ty, y);
                    tmps.push((t, a));
                }
                for (t, a) in &tmps {
                    self.push(format!("{a} = {t};"));
                }
                self.push(format!("if (!{c}) {{ break; }}"));
                self.push(format!("{d} = osir_u64_add({d}, vec2<u32>(1u, 0u));"));
                self.depth -= 1;
                self.push("}");
                for (bnd, (a, t, _)) in node.bindings.iter().zip(&accs) {
                    self.locals.insert(bnd.clone(), (a.clone(), t.clone()));
                }
            }
            other => {
                return Err(self.err(format!("node `{other:?}` is not supported inside a WGSL kernel body")));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fold(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        sv: &str,
        ev: &str,
        et: &TypeExpr,
        iv: &str,
        idx_var: &str,
        body: RegionId,
    ) -> WResult<String> {
        let it = self.ty(et)?;
        let at = self.ty(acc_ty)?;
        let (acc, d) = (self.fresh(), self.fresh());
        self.push(format!("var {acc}: {at} = {iv};"));
        let is_64 = matches!(et, TypeExpr::Int { width: IntWidth::W64, .. });
        let is_signed = matches!(et, TypeExpr::Int { signed: true, .. });
        self.push(format!("var {d}: {it} = {sv};"));
        if is_64 {
            self.uses_i64 = true;
            if !is_signed && sv == wgsl_u64_lit(0) {
                self.byte_words(op, acc_ty, (ev, idx_var, body), &acc, &d)?;
            }
            let cmp = if is_signed { "osir_i64_lt" } else { "osir_u64_lt" };
            self.push(format!("while ({cmp}({d}, {ev})) {{"));
        } else {
            self.push(format!("while ({d} < {ev}) {{"));
        }
        self.depth += 1;
        self.locals.insert(idx_var.to_string(), (d.clone(), et.clone()));
        let ys = self.body(body, &[Some(acc_ty.clone())])?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(self.err("`fold` body must yield exactly one value"));
        };
        if self.ty(yt)? != at {
            return Err(self.err("`fold` contribution has the wrong type"));
        }
        let comb = self.reduce_step(op, acc_ty, &acc, y)?;
        self.push(format!("{acc} = {comb};"));
        if is_64 {
            self.push(format!("{d} = osir_u64_add({d}, vec2<u32>(1u, 0u));"));
        } else if is_signed {
            self.push(format!("{d} = {d} + 1i;"));
        } else {
            self.push(format!("{d} = {d} + 1u;"));
        }
        self.depth -= 1;
        self.push("}");
        Ok(acc)
    }

    fn gamma(&mut self, bindings: &[String], cond: &Expr, then_r: RegionId, else_r: RegionId) -> WResult<()> {
        let (c, ct) = self.expr(cond, Some(&TypeExpr::Bool))?;
        if ct != TypeExpr::Bool {
            return Err(self.err("`gamma` condition must be `bool`"));
        }
        let saved = std::mem::take(&mut self.lines);
        self.depth += 1;
        let ys_then = self.body(then_r, &vec![None; bindings.len()])?;
        let then_lines = std::mem::take(&mut self.lines);
        let hints: Vec<Option<TypeExpr>> = ys_then.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys_else = self.body(else_r, &hints)?;
        let else_lines = std::mem::take(&mut self.lines);
        let inner = self.ind();
        self.depth -= 1;
        self.lines = saved;
        if ys_then.len() != bindings.len() || ys_else.len() != bindings.len() {
            return Err(self.err("`gamma` branches yield a different number of values"));
        }
        let mut res = Vec::new();
        for (k, ((_, tt), (_, et))) in ys_then.iter().zip(&ys_else).enumerate() {
            if tt.is_linear() {
                self.locals.insert(bindings[k].clone(), (String::new(), tt.clone()));
                res.push(String::new());
                continue;
            }
            let wt = self.ty(tt)?;
            if wt != self.ty(et)? {
                return Err(self.err("`gamma` branches yield values of different types"));
            }
            let r = self.fresh();
            self.push(format!("var {r}: {wt} = {};", wgsl_zero(&wt)));
            self.locals.insert(bindings[k].clone(), (r.clone(), tt.clone()));
            res.push(r);
        }
        self.push(format!("if ({c}) {{"));
        self.lines.extend(then_lines);
        for (r, (y, _)) in res.iter().zip(&ys_then).filter(|(r, _)| !r.is_empty()) {
            self.lines.push(format!("{inner}{r} = {y};"));
        }
        self.push("} else {");
        self.lines.extend(else_lines);
        for (r, (y, _)) in res.iter().zip(&ys_else).filter(|(r, _)| !r.is_empty()) {
            self.lines.push(format!("{inner}{r} = {y};"));
        }
        self.push("}");
        Ok(())
    }

    fn inline_call(&mut self, callee: &str, args: &[Expr], bindings: &[String]) -> WResult<()> {
        let f = self.m.find_function(callee).cloned().ok_or_else(|| self.err(format!("unknown function `{callee}`")))?;
        if self.inline_depth >= 8 {
            return Err(self.err(format!("calls nested more than 8 deep inside a kernel (`{callee}`)")));
        }
        if f.params.len() != args.len() || f.returns.len() != bindings.len() {
            return Err(self.err(format!("call to `{callee}` has the wrong number of arguments or results")));
        }
        let mut params = HashMap::new();
        for ((p, t), a) in f.params.iter().zip(args) {
            if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                return Err(self.err(format!("`{callee}` takes a non-scalar parameter `{p}`: it cannot be called inside a kernel")));
            }
            let (v, _) = self.expr(a, Some(t))?;
            let wt = self.ty(t)?;
            let tmp = self.tmp(&wt, v);
            params.insert(p.clone(), (tmp, t.clone()));
        }
        let saved = std::mem::replace(&mut self.locals, params);
        let quien = self.dentro_de.replace(callee.to_string());
        self.inline_depth += 1;
        let hints: Vec<Option<TypeExpr>> = f.returns.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys = self.body(f.body, &hints);
        self.inline_depth -= 1;
        self.dentro_de = quien;
        self.locals = saved;
        for (b, (y, t)) in bindings.iter().zip(ys?) {
            self.bind(b, y, t)?;
        }
        Ok(())
    }

    fn reduce_identity(&mut self, op: ReduceOp, ty: &TypeExpr) -> WResult<String> {
        let wt = self.ty(ty)?;
        Ok(match (op, ty) {
            (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F32, .. }) => "bitcast<f32>(0x80000000u)".into(),
            (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F16, .. }) => wgsl_f16_lit(0x8000),
            (ReduceOp::Add, _) => wgsl_zero(&wt),
            (ReduceOp::Mul, TypeExpr::Float { width: FloatWidth::F32, .. }) => "1.0".into(),
            (ReduceOp::Mul, TypeExpr::Float { width: FloatWidth::F16, .. }) => "f16(1.0)".into(),
            (ReduceOp::Mul, TypeExpr::Int { width: IntWidth::W64, .. }) => wgsl_u64_lit(1),
            (ReduceOp::Mul, TypeExpr::Int { signed: true, .. }) => "1i".into(),
            (ReduceOp::Mul, TypeExpr::Int { signed: false, .. }) => "1u".into(),
            (ReduceOp::Min, TypeExpr::Float { width: FloatWidth::F32, .. }) => "osir_f32_from_bits(0x7f800000u)".into(),
            (ReduceOp::Min, TypeExpr::Float { width: FloatWidth::F16, .. }) => wgsl_f16_lit(0x7c00),
            (ReduceOp::Max, TypeExpr::Float { width: FloatWidth::F32, .. }) => "osir_f32_from_bits(0xff800000u)".into(),
            (ReduceOp::Max, TypeExpr::Float { width: FloatWidth::F16, .. }) => wgsl_f16_lit(0xfc00),
            (ReduceOp::Min, TypeExpr::Int { signed, width, .. }) => int_max_expr(*signed, int_bits(*width)),
            (ReduceOp::Max, TypeExpr::Int { signed, width, .. }) => int_min_expr(*signed, int_bits(*width)),
            (ReduceOp::BitAnd, TypeExpr::Int { width: IntWidth::W64, .. }) => "vec2<u32>(0xffffffffu, 0xffffffffu)".into(),
            (ReduceOp::BitAnd, TypeExpr::Int { signed: true, .. }) => "-1i".into(),
            (ReduceOp::BitAnd, TypeExpr::Int { signed: false, .. }) => "0xffffffffu".into(),
            (ReduceOp::BitOr | ReduceOp::BitXor, _) => wgsl_zero(&wt),
            _ => return Err(self.err(format!("reduction `{op:?}` is not supported for `{wt}` in WGSL"))),
        })
    }

    fn reduce_step(&mut self, op: ReduceOp, ty: &TypeExpr, a: &str, b: &str) -> WResult<String> {
        match ty {
            TypeExpr::Int { signed, width, sem } => {
                let name = match op {
                    ReduceOp::Add => "add",
                    ReduceOp::Mul => "mul",
                    ReduceOp::Min => "min",
                    ReduceOp::Max => "max",
                    ReduceOp::BitAnd => "and",
                    ReduceOp::BitOr => "or",
                    ReduceOp::BitXor => "xor",
                };
                self.int_op(name, (*signed, int_bits(*width), *sem), &[a.to_string(), b.to_string()])
            }
            TypeExpr::Float { width, sem } => {
                let name = match op {
                    ReduceOp::Add => "add",
                    ReduceOp::Mul => "mul",
                    ReduceOp::Min => "min",
                    ReduceOp::Max => "max",
                    _ => return Err(self.err("bitwise reductions are not defined on floats")),
                };
                self.float_op(name, *width, *sem, &[a.to_string(), b.to_string()])
            }
            _ => Err(self.err("unsupported reduction type in WGSL")),
        }
    }

    fn primop(&mut self, name: &str, sem: Option<&OpSem>, args: &[Expr]) -> WResult<(String, TypeExpr)> {
        if name == "select" {
            let [c, a, b] = args else {
                return Err(self.err("`select` takes 3 operands"));
            };
            let (c, ct) = self.expr(c, Some(&TypeExpr::Bool))?;
            if ct != TypeExpr::Bool {
                return Err(self.err("`select` condition must be `bool`"));
            }
            let ((a, at), (b, bt)) = self.pair(a, b, None)?;
            if self.ty(&at)? != self.ty(&bt)? {
                return Err(self.err("`select` operands have different types"));
            }
            // Atención: en WGSL `select(false_val, true_val, cond)` tiene orden inverso a C.
            return Ok((format!("select({b}, {a}, {c})"), at));
        }
        let unsupported = |kb: &Self| kb.err(format!("unsupported primitive `{name}` in WGSL kernel"));
        let Some((prefix, op)) = name.split_once('.') else {
            return Err(unsupported(self));
        };
        let Some(base) = prefix_type(prefix) else {
            return Err(unsupported(self));
        };
        if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
            let [a] = args else {
                return Err(self.err(format!("`{name}` takes 1 operand")));
            };
            let to = bits_cast_type(*width, op, sem);
            let from = bits_cast_type(*width, if op == "from_bits" { "to_bits" } else { "from_bits" }, None);
            let (x, _) = self.expr(a, Some(&from))?;
            self.ty(&to)?;
            let e = match (*width, op) {
                (FloatWidth::F32, "to_bits") => format!("bitcast<u32>({x})"),
                (FloatWidth::F32, "from_bits") => format!("bitcast<f32>({x})"),
                (FloatWidth::F16, "to_bits") => format!("(pack2x16float(vec2<f32>(f32({x}), 0.0)) & 0xffffu)"),
                (FloatWidth::F16, "from_bits") => format!("f16(unpack2x16float({x} & 0xffffu).x)"),
                (FloatWidth::F64, _) => {
                    return Err(self.err("WGSL has no 64-bit floating point"));
                }
                _ => unreachable!(),
            };
            return Ok((e, to));
        }
        let base = match (&base, sem) {
            (TypeExpr::Float { width, .. }, Some(OpSem::Float(f))) => TypeExpr::Float { width: *width, sem: *f },
            (TypeExpr::Int { signed, width, .. }, Some(OpSem::Int(s))) => {
                TypeExpr::Int { signed: *signed, width: *width, sem: *s }
            }
            _ => base,
        };
        let wt = self.ty(&base)?;
        let ops: Vec<(String, TypeExpr)> = match args {
            [l, r] => {
                let (a, b) = self.pair(l, r, Some(&base))?;
                vec![a, b]
            }
            _ => args.iter().map(|a| self.expr(a, Some(&base))).collect::<WResult<_>>()?,
        };
        for (_, t) in &ops {
            if self.ty(t)? != wt {
                return Err(self.err(format!("operand type mismatch in `{name}`")));
            }
        }
        let tys: Vec<Option<TypeExpr>> = ops.iter().map(|(_, t)| Some(t.clone())).collect();
        let Some(rt) = prim_result_type(name, sem, &tys) else {
            return Err(unsupported(self));
        };
        let vs: Vec<String> = ops.into_iter().map(|(v, _)| v).collect();
        let e = match (&base, op, vs.as_slice()) {
            (TypeExpr::Float { width: FloatWidth::F32, .. }, "is_nan", [x]) => {
                format!("((bitcast<u32>({x}) & 0x7fffffffu) > 0x7f800000u)")
            }
            (TypeExpr::Float { width: FloatWidth::F32, .. }, "is_inf", [x]) => {
                format!("((bitcast<u32>({x}) & 0x7fffffffu) == 0x7f800000u)")
            }
            (TypeExpr::Float { width: FloatWidth::F32, .. }, "is_finite", [x]) => {
                format!("((bitcast<u32>({x}) & 0x7fffffffu) < 0x7f800000u)")
            }
            (TypeExpr::Float { width: FloatWidth::F16, .. }, "is_nan", [x]) => {
                format!("(((pack2x16float(vec2<f32>(f32({x}), 0.0))) & 0x7fffu) > 0x7c00u)")
            }
            (TypeExpr::Float { width: FloatWidth::F16, .. }, "is_inf", [x]) => {
                format!("(((pack2x16float(vec2<f32>(f32({x}), 0.0))) & 0x7fffu) == 0x7c00u)")
            }
            (TypeExpr::Float { width: FloatWidth::F16, .. }, "is_finite", [x]) => {
                format!("(((pack2x16float(vec2<f32>(f32({x}), 0.0))) & 0x7fffu) < 0x7c00u)")
            }
            (TypeExpr::Float { .. }, "eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) => {
                format!("({x} {} {y})", cmp_sym(op))
            }
            (TypeExpr::Bool, "not", [x]) => format!("(!{x})"),
            (TypeExpr::Bool, "and", [x, y]) => format!("({x} && {y})"),
            (TypeExpr::Bool, "or", [x, y]) => format!("({x} || {y})"),
            (TypeExpr::Bool, "xor" | "ne", [x, y]) => format!("({x} != {y})"),
            (TypeExpr::Bool, "eq", [x, y]) => format!("({x} == {y})"),
            (TypeExpr::Float { width, .. }, _, _) => {
                let TypeExpr::Float { sem: fsem, .. } = rt else { return Err(unsupported(self)) };
                self.float_op(op, *width, fsem, &vs)?
            }
            (TypeExpr::Int { signed, width, sem: isem }, _, _) => {
                let final_sem = match rt {
                    TypeExpr::Int { sem, .. } => sem,
                    _ => *isem,
                };
                self.int_op(op, (*signed, int_bits(*width), final_sem), &vs)?
            }
            _ => return Err(unsupported(self)),
        };
        Ok((e, rt))
    }

    fn float_op(&mut self, op: &str, width: FloatWidth, sem: FloatSem, v: &[String]) -> WResult<String> {
        if width == FloatWidth::F64 {
            return Err(self.err("WGSL has no 64-bit floating point"));
        }
        let is_f16 = width == FloatWidth::F16;
        if is_f16 {
            self.uses_f16 = true;
        }
        let strict_f32 = sem == FloatSem::Ieee754 && !is_f16;
        let mut strict = |expr: String| {
            if strict_f32 {
                self.uses_strict_f32 = true;
                self.uses_f32_helpers = true;
                format!("osir_strict_f32({expr}, osir_z0)")
            } else {
                expr
            }
        };
        Ok(match (op, v) {
            ("add", [a, b]) => strict(format!("({a} + {b})")),
            ("sub", [a, b]) => strict(format!("({a} - {b})")),
            ("mul", [a, b]) => strict(format!("({a} * {b})")),
            ("div", [a, b]) => strict(format!("({a} / {b})")),
            ("rem", [a, b]) => {
                if is_f16 {
                    self.uses_f16_helpers = true;
                    format!("osir_frem_f16({a}, {b})")
                } else {
                    self.uses_f32_helpers = true;
                    format!("osir_frem_f32({a}, {b})")
                }
            }
            ("neg", [a]) => format!("(-{a})"),
            ("abs", [a]) => format!("abs({a})"),
            ("sqrt", [a]) => format!("sqrt({a})"),
            ("floor", [a]) => format!("floor({a})"),
            ("ceil", [a]) => format!("ceil({a})"),
            ("fma", [a, b, c]) => format!("fma({a}, {b}, {c})"),
            ("min", [a, b]) => {
                if is_f16 {
                    self.uses_f16_helpers = true;
                    format!("osir_fmin_f16({a}, {b})")
                } else {
                    self.uses_f32_helpers = true;
                    format!("osir_fmin_f32({a}, {b})")
                }
            }
            ("max", [a, b]) => {
                if is_f16 {
                    self.uses_f16_helpers = true;
                    format!("osir_fmax_f16({a}, {b})")
                } else {
                    self.uses_f32_helpers = true;
                    format!("osir_fmax_f32({a}, {b})")
                }
            }
            ("exp" | "log" | "pow", _) if sem == FloatSem::Ieee754 => {
                return Err(self.err(format!(
                    "`{op}` in `ieee754` would not give the same bits on WGSL as the CPU libm; use `approx(...)`"
                )));
            }
            ("exp", [a]) => format!("exp({a})"),
            ("log", [a]) => format!("log({a})"),
            ("pow", [a, b]) => format!("pow({a}, {b})"),
            _ => return Err(self.err(format!("unsupported float primitive `{op}` in WGSL kernel"))),
        })
    }

    fn int_op(&mut self, op: &str, (signed, bits, sem): (bool, u32, IntSem), v: &[String]) -> WResult<String> {
        if bits == 128 {
            return Err(self.err("128-bit integers are not supported on WGSL"));
        }
        if bits == 64 {
            return self.int64_op(op, signed, sem, v);
        }
        let t = if signed { "i32" } else { "u32" };
        let mask_wrap = |e: String| -> String {
            match (signed, bits) {
                (false, 8) => format!("(({e}) & 0xffu)"),
                (false, 16) => format!("(({e}) & 0xffffu)"),
                (true, 8) => format!("((({e}) << 24u) >> 24u)"),
                (true, 16) => format!("((({e}) << 16u) >> 16u)"),
                _ => e,
            }
        };
        let lo = int_min_expr(signed, bits);
        let hi = int_max_expr(signed, bits);
        Ok(match (op, v) {
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => format!("({a} {} {b})", cmp_sym(op)),
            ("and", [a, b]) => format!("({a} & {b})"),
            ("or", [a, b]) => format!("({a} | {b})"),
            ("xor", [a, b]) => format!("({a} ^ {b})"),
            ("not", [a]) => mask_wrap(format!("(~{a})")),
            ("min", [a, b]) => format!("min({a}, {b})"),
            ("max", [a, b]) => format!("max({a}, {b})"),
            ("popcount", [a]) => {
                let u = to_u32_masked(a, signed, bits);
                let c = format!("countOneBits({u})");
                if signed { format!("i32({c})") } else { c }
            }
            ("clz", [a]) => {
                let u = to_u32_masked(a, signed, bits);
                let c = if bits == 32 {
                    format!("countLeadingZeros({u})")
                } else {
                    format!("(countLeadingZeros({u}) - {}u)", 32 - bits)
                };
                if signed { format!("i32({c})") } else { c }
            }
            ("ctz", [a]) => {
                let u = to_u32_masked(a, signed, bits);
                let c = if bits == 32 {
                    format!("countTrailingZeros({u})")
                } else {
                    format!("min(countTrailingZeros({u}), {bits}u)")
                };
                if signed { format!("i32({c})") } else { c }
            }
            ("add" | "sub" | "mul", [a, b]) => {
                let sym = arith_sym(op);
                let wrapped = mask_wrap(format!("({a} {sym} {b})"));
                if sem == IntSem::Wrap {
                    return Ok(wrapped);
                }
                self.uses_i64 = true;
                let a64 = if signed {
                    format!("vec2<u32>(bitcast<u32>({a}), select(0u, 0xffffffffu, {a} < 0i))")
                } else {
                    format!("vec2<u32>({a}, 0u)")
                };
                let b64 = if signed {
                    format!("vec2<u32>(bitcast<u32>({b}), select(0u, 0xffffffffu, {b} < 0i))")
                } else {
                    format!("vec2<u32>({b}, 0u)")
                };
                let wide = match op {
                    "add" => format!("osir_u64_add({a64}, {b64})"),
                    "sub" => format!("osir_u64_sub({a64}, {b64})"),
                    _ => format!("osir_u64_mul({a64}, {b64})"),
                };
                let e = self.tmp("vec2<u32>", wide);
                let lo64 = int_min_64(signed, bits);
                let hi64 = int_max_64(signed, bits);
                let ovf = if signed {
                    format!("(osir_i64_lt({e}, {lo64}) || osir_i64_lt({hi64}, {e}))")
                } else {
                    format!("(osir_u64_lt({hi64}, {e}) || osir_u64_lt({e}, {lo64}))")
                };
                let satv = if signed {
                    format!("select({hi}, {lo}, osir_i64_lt({e}, vec2<u32>(0u, 0u)))")
                } else if op == "sub" {
                    format!("select({hi}, 0u, osir_u64_lt({a64}, {b64}))")
                } else {
                    hi.clone()
                };
                let r = if signed {
                    mask_wrap(format!("bitcast<i32>({e}.x)"))
                } else {
                    mask_wrap(format!("{e}.x"))
                };
                if sem == IntSem::Trap {
                    self.trap_if(&ovf, TRAP_INT_OVERFLOW);
                    r
                } else {
                    format!("select({r}, {satv}, {ovf})")
                }
            }
            ("div" | "rem", [a, b]) => {
                let zero = if signed { "0i" } else { "0u" };
                let z = format!("({b} == {zero})");
                self.trap_if(&z, TRAP_DIV_BY_ZERO);
                let s = if op == "div" { "/" } else { "%" };
                let safe_b = self.tmp(t, format!("select({b}, {}, {z})", if signed { "1i" } else { "1u" }));
                if !signed {
                    let q = format!("({a} {s} {safe_b})");
                    return Ok(format!("select({q}, 0u, {z})"));
                }
                let o = format!("({a} == {lo} && {b} == -1i)");
                let safe_b2 = self.tmp("i32", format!("select({safe_b}, 1i, {o})"));
                let q = mask_wrap(format!("({a} {s} {safe_b2})"));
                match (op, sem) {
                    ("rem", _) => format!("select({q}, 0i, {z} || {o})"),
                    (_, IntSem::Sat) => format!("select(select({q}, {hi}, {o}), 0i, {z})"),
                    _ => {
                        self.trap_if(&o, TRAP_INT_OVERFLOW);
                        format!("select({q}, 0i, {z} || {o})")
                    }
                }
            }
            ("shl" | "shr", [a, b]) => {
                let k = match sem {
                    IntSem::Wrap => {
                        let bu = if signed { format!("bitcast<u32>({b})") } else { b.clone() };
                        self.tmp("u32", format!("({bu} & {}u)", bits - 1))
                    }
                    IntSem::Trap => {
                        let bad = if signed {
                            format!("({b} < 0i || {b} >= {bits}i)")
                        } else {
                            format!("({b} >= {bits}u)")
                        };
                        self.trap_if(&bad, TRAP_SHIFT_OVERFLOW);
                        let bu = if signed { format!("u32({b})") } else { b.clone() };
                        self.tmp("u32", format!("select({bu}, 0u, {bad})"))
                    }
                    IntSem::Sat => return Err(self.err("shifts with `sat` semantics are not defined")),
                };
                if op == "shl" {
                    mask_wrap(format!("({a} << {k})"))
                } else {
                    format!("({a} >> {k})")
                }
            }
            ("neg", [a]) => {
                let wrapped = mask_wrap(format!("({} - {a})", if signed { "0i" } else { "0u" }));
                let bad = if signed { format!("({a} == {lo})") } else { format!("({a} != 0u)") };
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&bad, TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat if signed => format!("select({wrapped}, {hi}, {bad})"),
                    IntSem::Sat => "0u".into(),
                }
            }
            ("abs", [a]) => {
                if !signed {
                    return Ok(a.clone());
                }
                let neg = mask_wrap(format!("(0i - {a})"));
                let wrapped = format!("select({a}, {neg}, {a} < 0i)");
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&format!("({a} == {lo})"), TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat => format!("select({wrapped}, {hi}, {a} == {lo})"),
                }
            }
            _ => return Err(self.err(format!("unsupported integer primitive `{op}` in WGSL kernel"))),
        })
    }

    fn int64_op(&mut self, op: &str, signed: bool, sem: IntSem, v: &[String]) -> WResult<String> {
        self.uses_i64 = true;
        let lo = int_min_64(signed, 64);
        let hi = int_max_64(signed, 64);
        let zero = "vec2<u32>(0u, 0u)";
        Ok(match (op, v) {
            ("eq", [a, b]) => format!("({a}.x == {b}.x && {a}.y == {b}.y)"),
            ("ne", [a, b]) => format!("({a}.x != {b}.x || {a}.y != {b}.y)"),
            ("lt", [a, b]) => format!("{}({a}, {b})", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("le", [a, b]) => format!("(!{}({b}, {a}))", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("gt", [a, b]) => format!("{}({b}, {a})", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("ge", [a, b]) => format!("(!{}({a}, {b}))", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("and", [a, b]) => format!("({a} & {b})"),
            ("or", [a, b]) => format!("({a} | {b})"),
            ("xor", [a, b]) => format!("({a} ^ {b})"),
            ("not", [a]) => format!("(~{a})"),
            ("min", [a, b]) => format!("select({b}, {a}, {}({a}, {b}))", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("max", [a, b]) => format!("select({a}, {b}, {}({a}, {b}))", if signed { "osir_i64_lt" } else { "osir_u64_lt" }),
            ("popcount", [a]) => format!("vec2<u32>(countOneBits({a}.x) + countOneBits({a}.y), 0u)"),
            ("clz", [a]) => format!("vec2<u32>(osir_u64_clz({a}), 0u)"),
            ("ctz", [a]) => format!("vec2<u32>(osir_u64_ctz({a}), 0u)"),
            ("add" | "sub" | "mul", [a, b]) => {
                let wrapped = match op {
                    "add" => format!("osir_u64_add({a}, {b})"),
                    "sub" => format!("osir_u64_sub({a}, {b})"),
                    _ => format!("osir_u64_mul({a}, {b})"),
                };
                if sem == IntSem::Wrap {
                    return Ok(wrapped);
                }
                let r = self.tmp("vec2<u32>", wrapped);
                let (ovf, satv) = match (signed, op) {
                    (true, "add") => (
                        format!("(((({a}.y ^ {r}.y) & ({b}.y ^ {r}.y)) & 0x80000000u) != 0u)"),
                        format!("select({hi}, {lo}, ({a}.y & 0x80000000u) != 0u)"),
                    ),
                    (true, "sub") => (
                        format!("(((({a}.y ^ {b}.y) & ({a}.y ^ {r}.y)) & 0x80000000u) != 0u)"),
                        format!("select({hi}, {lo}, ({a}.y & 0x80000000u) != 0u)"),
                    ),
                    (true, _) => (
                        format!("osir_i64_mul_ovf({a}, {b})"),
                        format!("select({hi}, {lo}, (({a}.y ^ {b}.y) & 0x80000000u) != 0u)"),
                    ),
                    (false, "add") => (format!("osir_u64_lt({r}, {a})"), hi.clone()),
                    (false, "sub") => (format!("osir_u64_lt({a}, {b})"), zero.into()),
                    (false, _) => (format!("osir_u64_mul_ovf({a}, {b})"), hi.clone()),
                };
                if sem == IntSem::Trap {
                    self.trap_if(&ovf, TRAP_INT_OVERFLOW);
                    r
                } else {
                    format!("select({r}, {satv}, {ovf})")
                }
            }
            ("div" | "rem", [a, b]) => {
                let z = format!("({b}.x == 0u && {b}.y == 0u)");
                self.trap_if(&z, TRAP_DIV_BY_ZERO);
                if !signed {
                    let f = if op == "div" { "osir_u64_div" } else { "osir_u64_rem" };
                    return Ok(format!("select({f}({a}, {b}), {zero}, {z})"));
                }
                let o = format!("({a}.x == 0u && {a}.y == 0x80000000u && {b}.x == 0xffffffffu && {b}.y == 0xffffffffu)");
                let f = if op == "div" { "osir_i64_div" } else { "osir_i64_rem" };
                match (op, sem) {
                    ("rem", _) => format!("select({f}({a}, {b}), {zero}, {z} || {o})"),
                    (_, IntSem::Sat) => format!("select(select({f}({a}, {b}), {hi}, {o}), {zero}, {z})"),
                    _ => {
                        self.trap_if(&o, TRAP_INT_OVERFLOW);
                        format!("select({f}({a}, {b}), {zero}, {z} || {o})")
                    }
                }
            }
            ("shl" | "shr", [a, b]) => {
                let k = match sem {
                    IntSem::Wrap => self.tmp("u32", format!("({b}.x & 63u)")),
                    IntSem::Trap => {
                        let bad = format!("({b}.y != 0u || {b}.x >= 64u)");
                        self.trap_if(&bad, TRAP_SHIFT_OVERFLOW);
                        self.tmp("u32", format!("select({b}.x, 0u, {bad})"))
                    }
                    IntSem::Sat => return Err(self.err("shifts with `sat` semantics are not defined")),
                };
                match (op, signed) {
                    ("shl", _) => format!("osir_u64_shl({a}, {k})"),
                    ("shr", false) => format!("osir_u64_shr({a}, {k})"),
                    ("shr", true) => format!("osir_i64_shr({a}, {k})"),
                    _ => unreachable!(),
                }
            }
            ("neg", [a]) => {
                let wrapped = format!("osir_u64_sub({zero}, {a})");
                let bad = if signed {
                    format!("({a}.x == 0u && {a}.y == 0x80000000u)")
                } else {
                    format!("({a}.x != 0u || {a}.y != 0u)")
                };
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&bad, TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat if signed => format!("select({wrapped}, {hi}, {bad})"),
                    IntSem::Sat => zero.into(),
                }
            }
            ("abs", [a]) => {
                if !signed {
                    return Ok(a.clone());
                }
                let neg = format!("osir_u64_sub({zero}, {a})");
                let wrapped = format!("select({a}, {neg}, ({a}.y & 0x80000000u) != 0u)");
                let is_min = format!("({a}.x == 0u && {a}.y == 0x80000000u)");
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&is_min, TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat => format!("select({wrapped}, {hi}, {is_min})"),
                }
            }
            _ => return Err(self.err(format!("unsupported 64-bit integer primitive `{op}` in WGSL kernel"))),
        })
    }

    fn cast(&mut self, v: &str, src: &TypeExpr, dst: &TypeExpr) -> WResult<String> {
        let (st, dt) = (self.ty(src)?, self.ty(dst)?);
        Ok(match (src, dst) {
            (TypeExpr::Bool, TypeExpr::Bool) => v.to_string(),
            (TypeExpr::Bool, TypeExpr::Int { signed, width, .. }) => match int_bits(*width) {
                64 => format!("select(vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), {v})"),
                _ => if *signed { format!("select(0i, 1i, {v})") } else { format!("select(0u, 1u, {v})") },
            },
            (TypeExpr::Int { .. }, TypeExpr::Int { .. }) => {
                let (ss, sb, _) = int_parts(src).unwrap();
                let (ds, db, dsem) = int_parts(dst).unwrap();
                self.uses_i64 = self.uses_i64 || sb == 64 || db == 64;
                let wrapped = match (ss, sb, ds, db) {
                    (_, 64, _, 64) => v.to_string(),
                    (_, 64, true, 32) => format!("bitcast<i32>({v}.x)"),
                    (_, 64, false, 32) => format!("{v}.x"),
                    (_, 64, true, 16) => format!("((bitcast<i32>({v}.x) << 16u) >> 16u)"),
                    (_, 64, false, 16) => format!("({v}.x & 0xffffu)"),
                    (_, 64, true, 8) => format!("((bitcast<i32>({v}.x) << 24u) >> 24u)"),
                    (_, 64, false, 8) => format!("({v}.x & 0xffu)"),
                    (true, _, _, 64) => format!("vec2<u32>(bitcast<u32>({v}), select(0u, 0xffffffffu, {v} < 0i))"),
                    (false, _, _, 64) => format!("vec2<u32>({v}, 0u)"),
                    (true, _, true, 32) => v.to_string(),
                    (false, _, false, 32) => v.to_string(),
                    (true, _, false, 32) => format!("bitcast<u32>({v})"),
                    (false, _, true, 32) => format!("bitcast<i32>({v})"),
                    (true, _, true, 16) => format!("(({v} << 16u) >> 16u)"),
                    (false, _, true, 16) => format!("((bitcast<i32>({v}) << 16u) >> 16u)"),
                    (true, _, false, 16) => format!("(bitcast<u32>({v}) & 0xffffu)"),
                    (false, _, false, 16) => format!("({v} & 0xffffu)"),
                    (true, _, true, 8) => format!("(({v} << 24u) >> 24u)"),
                    (false, _, true, 8) => format!("((bitcast<i32>({v}) << 24u) >> 24u)"),
                    (true, _, false, 8) => format!("(bitcast<u32>({v}) & 0xffu)"),
                    (false, _, false, 8) => format!("({v} & 0xffu)"),
                    _ => unreachable!(),
                };
                if dsem == IntSem::Wrap {
                    return Ok(wrapped);
                }
                // Comprobación exacta en 64 bits de si cabe en el destino.
                self.uses_i64 = true;
                let v64 = match (ss, sb) {
                    (_, 64) => v.to_string(),
                    (true, _) => format!("vec2<u32>(bitcast<u32>({v}), select(0u, 0xffffffffu, {v} < 0i))"),
                    (false, _) => format!("vec2<u32>({v}, 0u)"),
                };
                let lo64 = int_min_64(ds, db);
                let hi64 = int_max_64(ds, db);
                let fits = match (ss, ds) {
                    (true, true) if db >= sb => None,
                    (false, false) if db >= sb => None,
                    (false, true) if db > sb => None,
                    (true, true) => Some(format!("(!osir_i64_lt({v64}, {lo64}) && !osir_i64_lt({hi64}, {v64}))")),
                    (false, false) => Some(format!("(!osir_u64_lt({hi64}, {v64}))")),
                    (true, false) if db >= sb => Some(format!("(!osir_i64_lt({v64}, vec2<u32>(0u, 0u)))")),
                    (true, false) => Some(format!(
                        "(!osir_i64_lt({v64}, vec2<u32>(0u, 0u)) && !osir_u64_lt({hi64}, {v64}))"
                    )),
                    (false, true) => Some(format!("(!osir_u64_lt({hi64}, {v64}))")),
                };
                match (fits, dsem) {
                    (None, _) | (_, IntSem::Wrap) => wrapped,
                    (Some(f), IntSem::Trap) => {
                        self.trap_if(&format!("!({f})"), TRAP_INVALID_CAST);
                        wrapped
                    }
                    (Some(f), IntSem::Sat) => {
                        let lo = if db == 64 { lo64 } else { int_min_expr(ds, db) };
                        let hi = if db == 64 { hi64 } else { int_max_expr(ds, db) };
                        let neg = if ss {
                            format!("osir_i64_lt({v64}, vec2<u32>(0u, 0u))")
                        } else {
                            "false".into()
                        };
                        format!("select(select({hi}, {lo}, {neg}), {wrapped}, {f})")
                    }
                }
            }
            (TypeExpr::Int { signed, width, .. }, TypeExpr::Float { width: fw, .. }) => {
                let f32_e = match (*signed, int_bits(*width)) {
                    (true, 64) => {
                        self.uses_i64 = true;
                        format!("osir_i64_to_f32({v})")
                    }
                    (false, 64) => {
                        self.uses_i64 = true;
                        format!("osir_u64_to_f32({v})")
                    }
                    _ => format!("f32({v})"),
                };
                match fw {
                    FloatWidth::F32 => f32_e,
                    FloatWidth::F16 => format!("f16({f32_e})"),
                    FloatWidth::F64 => return Err(self.err("WGSL has no 64-bit floating point")),
                }
            }
            (TypeExpr::Float { width: fw, .. }, TypeExpr::Int { signed, width, sem }) => {
                if *fw == FloatWidth::F64 {
                    return Err(self.err("WGSL has no 64-bit floating point"));
                }
                let db = int_bits(*width);
                let x = self.tmp("f32", if *fw == FloatWidth::F16 { format!("f32({v})") } else { v.to_string() });
                let tr = self.tmp("f32", format!("trunc({x})"));
                let (lo_f, hi_f) = if *signed {
                    (format!("-{}.0", 1u128 << (db - 1)), format!("{}.0", 1u128 << (db - 1)))
                } else {
                    ("0.0".into(), format!("{}.0", 1u128 << db))
                };
                let is_nan = format!("((bitcast<u32>({x}) & 0x7fffffffu) > 0x7f800000u)");
                let ok = self.tmp("bool", format!("(!{is_nan} && {tr} >= {lo_f} && {tr} < {hi_f})"));
                let conv = if db == 64 {
                    self.uses_i64 = true;
                    if *signed { format!("osir_f32_to_i64({tr})") } else { format!("osir_f32_to_u64({tr})") }
                } else if *signed {
                    format!("i32({tr})")
                } else {
                    format!("u32({tr})")
                };
                let zero = wgsl_zero(&dt);
                let safe_conv = self.fresh();
                self.push(format!("var {safe_conv}: {dt} = {zero};"));
                self.push(format!("if ({ok}) {{ {safe_conv} = {conv}; }}"));
                match sem {
                    IntSem::Sat => {
                        let lo = if db == 64 { int_min_64(*signed, 64) } else { int_min_expr(*signed, db) };
                        let hi = if db == 64 { int_max_64(*signed, 64) } else { int_max_expr(*signed, db) };
                        format!("select(select(select({hi}, {lo}, {x} < 0.0), {zero}, {is_nan}), {safe_conv}, {ok})")
                    }
                    _ => {
                        self.trap_if(&format!("!{ok}"), TRAP_INVALID_CAST);
                        safe_conv
                    }
                }
            }
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) if st == dt => v.to_string(),
            (TypeExpr::Float { .. }, TypeExpr::Float { width: FloatWidth::F16, .. }) => format!("f16({v})"),
            (TypeExpr::Float { width: FloatWidth::F16, .. }, TypeExpr::Float { width: FloatWidth::F32, .. }) => {
                format!("f32({v})")
            }
            (TypeExpr::Named(a), TypeExpr::Named(b)) if a == b => v.to_string(),
            _ => return Err(self.err(format!("cast from `{st}` to `{dt}` is not supported in a WGSL kernel"))),
        })
    }
}

fn to_u32_masked(a: &str, signed: bool, bits: u32) -> String {
    let base = if signed { format!("bitcast<u32>({a})") } else { a.to_string() };
    match bits {
        8 => format!("({base} & 0xffu)"),
        16 => format!("({base} & 0xffffu)"),
        _ => base,
    }
}

fn int_min_expr(signed: bool, bits: u32) -> String {
    if !signed {
        return "0u".into();
    }
    match bits {
        8 => "-128i".into(),
        16 => "-32768i".into(),
        32 => "bitcast<i32>(0x80000000u)".into(),
        _ => int_min_64(true, 64),
    }
}

fn int_max_expr(signed: bool, bits: u32) -> String {
    match (signed, bits) {
        (true, 8) => "127i".into(),
        (false, 8) => "255u".into(),
        (true, 16) => "32767i".into(),
        (false, 16) => "65535u".into(),
        (true, 32) => "2147483647i".into(),
        (false, 32) => "0xffffffffu".into(),
        _ => int_max_64(signed, 64),
    }
}

fn int_min_64(signed: bool, bits: u32) -> String {
    if !signed {
        return "vec2<u32>(0u, 0u)".into();
    }
    let v = (-(1i128 << (bits - 1))) as i64 as u64;
    wgsl_u64_lit(v)
}

fn int_max_64(signed: bool, bits: u32) -> String {
    let v = if signed {
        ((1i128 << (bits - 1)) - 1) as u64
    } else if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    wgsl_u64_lit(v)
}

fn arith_sym(op: &str) -> &'static str {
    match op {
        "add" => "+",
        "sub" => "-",
        "mul" => "*",
        _ => "/",
    }
}

fn cmp_sym(op: &str) -> &'static str {
    match op {
        "eq" => "==",
        "ne" => "!=",
        "lt" => "<",
        "le" => "<=",
        "gt" => ">",
        _ => ">=",
    }
}

// ---------------------------------------------------------------------------
// Bibliotecas auxiliares WGSL (emitidas solo si el módulo las necesita)
// ---------------------------------------------------------------------------

const WGSL_F32_HELPERS: &str = r#"fn osir_f32_from_bits(u: u32) -> f32 { return bitcast<f32>(u); }
fn osir_strict_f32(x: f32, z: u32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ z); }
fn osir_f32_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn osir_f32_inf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
fn osir_fmin_f32(a: f32, b: f32) -> f32 {
	if (osir_f32_nan(a) || osir_f32_nan(b)) { return a + b; }
	if (a == b) { return bitcast<f32>(bitcast<u32>(a) | bitcast<u32>(b)); }
	return select(b, a, a < b);
}
fn osir_fmax_f32(a: f32, b: f32) -> f32 {
	if (osir_f32_nan(a) || osir_f32_nan(b)) { return a + b; }
	if (a == b) { return bitcast<f32>(bitcast<u32>(a) & bitcast<u32>(b)); }
	return select(b, a, a > b);
}
fn osir_frem_f32(a: f32, b: f32) -> f32 {
	if (osir_f32_nan(a) || osir_f32_nan(b) || osir_f32_inf(a) || b == 0.0) { return osir_f32_from_bits(0x7fc00000u); }
	if (osir_f32_inf(b)) { return a; }
	let r: f32 = a % b;
	if (r == 0.0) { return bitcast<f32>(bitcast<u32>(a) & 0x80000000u); }
	return r;
}

"#;

const WGSL_F16_HELPERS: &str = r#"fn osir_f16_from_bits(u: u32) -> f16 { return f16(unpack2x16float(u).x); }
fn osir_f16_bits(x: f16) -> u32 { return pack2x16float(vec2<f32>(f32(x), 0.0)) & 0xffffu; }
fn osir_f16_nan(x: f16) -> bool { return (osir_f16_bits(x) & 0x7fffu) > 0x7c00u; }
fn osir_f16_inf(x: f16) -> bool { return (osir_f16_bits(x) & 0x7fffu) == 0x7c00u; }
fn osir_fmin_f16(a: f16, b: f16) -> f16 {
	if (osir_f16_nan(a) || osir_f16_nan(b)) { return a + b; }
	if (a == b) { return f16(unpack2x16float(osir_f16_bits(a) | osir_f16_bits(b)).x); }
	return select(b, a, a < b);
}
fn osir_fmax_f16(a: f16, b: f16) -> f16 {
	if (osir_f16_nan(a) || osir_f16_nan(b)) { return a + b; }
	if (a == b) { return f16(unpack2x16float(osir_f16_bits(a) & osir_f16_bits(b)).x); }
	return select(b, a, a > b);
}
fn osir_frem_f16(a: f16, b: f16) -> f16 {
	if (osir_f16_nan(a) || osir_f16_nan(b) || osir_f16_inf(a) || b == f16(0.0)) { return osir_f16_from_bits(0x7e00u); }
	if (osir_f16_inf(b)) { return a; }
	let r: f32 = f32(a) % f32(b);
	if (r == 0.0) { return f16(unpack2x16float(osir_f16_bits(a) & 0x8000u).x); }
	return f16(r);
}

"#;

const WGSL_I64_HELPERS: &str = r#"fn osir_u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
	return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}
fn osir_i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
	let sa: i32 = bitcast<i32>(a.y);
	let sb: i32 = bitcast<i32>(b.y);
	return (sa < sb) || (sa == sb && a.x < b.x);
}
fn osir_u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
	let lo: u32 = a.x + b.x;
	let carry: u32 = select(0u, 1u, lo < a.x);
	return vec2<u32>(lo, a.y + b.y + carry);
}
fn osir_u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
	let borrow: u32 = select(0u, 1u, a.x < b.x);
	return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}
fn osir_mul32_64(a: u32, b: u32) -> vec2<u32> {
	let a0: u32 = a & 0xffffu;
	let a1: u32 = a >> 16u;
	let b0: u32 = b & 0xffffu;
	let b1: u32 = b >> 16u;
	let p0: u32 = a0 * b0;
	let p1: u32 = a0 * b1;
	let p2: u32 = a1 * b0;
	let p3: u32 = a1 * b1;
	let mid: u32 = (p0 >> 16u) + (p1 & 0xffffu) + (p2 & 0xffffu);
	let lo: u32 = (p0 & 0xffffu) | (mid << 16u);
	let hi: u32 = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
	return vec2<u32>(lo, hi);
}
fn osir_u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
	let p: vec2<u32> = osir_mul32_64(a.x, b.x);
	return vec2<u32>(p.x, p.y + a.x * b.y + a.y * b.x);
}
fn osir_u64_mul_ovf(a: vec2<u32>, b: vec2<u32>) -> bool {
	if (a.y != 0u && b.y != 0u) { return true; }
	let p0: vec2<u32> = osir_mul32_64(a.x, b.x);
	let p1: vec2<u32> = osir_mul32_64(a.x, b.y);
	let p2: vec2<u32> = osir_mul32_64(a.y, b.x);
	if (p1.y != 0u || p2.y != 0u) { return true; }
	let s1: u32 = p0.y + p1.x;
	if (s1 < p0.y) { return true; }
	let s2: u32 = s1 + p2.x;
	return s2 < s1;
}
fn osir_i64_mul_ovf(a: vec2<u32>, b: vec2<u32>) -> bool {
	if ((a.x == 0u && a.y == 0u) || (b.x == 0u && b.y == 0u)) { return false; }
	let neg_a: bool = (a.y & 0x80000000u) != 0u;
	let neg_b: bool = (b.y & 0x80000000u) != 0u;
	let ua: vec2<u32> = select(a, osir_u64_sub(vec2<u32>(0u, 0u), a), neg_a);
	let ub: vec2<u32> = select(b, osir_u64_sub(vec2<u32>(0u, 0u), b), neg_b);
	if (osir_u64_mul_ovf(ua, ub)) { return true; }
	let ur: vec2<u32> = osir_u64_mul(ua, ub);
	let neg: bool = neg_a != neg_b;
	if (neg) {
		if (osir_u64_lt(vec2<u32>(0u, 0x80000000u), ur)) { return true; }
	} else {
		if ((ur.y & 0x80000000u) != 0u) { return true; }
	}
	return false;
}
fn osir_u64_shl(a: vec2<u32>, k: u32) -> vec2<u32> {
	let s: u32 = k & 63u;
	if (s == 0u) { return a; }
	if (s < 32u) { return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s))); }
	return vec2<u32>(0u, a.x << (s - 32u));
}
fn osir_u64_shr(a: vec2<u32>, k: u32) -> vec2<u32> {
	let s: u32 = k & 63u;
	if (s == 0u) { return a; }
	if (s < 32u) { return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s); }
	return vec2<u32>(a.y >> (s - 32u), 0u);
}
fn osir_i64_shr(a: vec2<u32>, k: u32) -> vec2<u32> {
	let s: u32 = k & 63u;
	if (s == 0u) { return a; }
	let hi_s: i32 = bitcast<i32>(a.y);
	if (s < 32u) { return vec2<u32>((a.x >> s) | (a.y << (32u - s)), bitcast<u32>(hi_s >> s)); }
	return vec2<u32>(bitcast<u32>(hi_s >> (s - 32u)), select(0u, 0xffffffffu, hi_s < 0i));
}
fn osir_u64_divmod(a: vec2<u32>, b: vec2<u32>) -> array<vec2<u32>, 2> {
	if ((a.y | b.y) == 0u) {
		let d: u32 = select(b.x, 1u, b.x == 0u);
		return array<vec2<u32>, 2>(vec2<u32>(a.x / d, 0u), vec2<u32>(a.x % d, 0u));
	}
	var q: vec2<u32> = vec2<u32>(0u, 0u);
	var rem: vec2<u32> = vec2<u32>(0u, 0u);
	for (var i: i32 = 63i; i >= 0i; i = i - 1i) {
		let bit_idx: u32 = u32(i);
		var bit: u32 = 0u;
		if (bit_idx < 32u) {
			bit = (a.x >> bit_idx) & 1u;
		} else {
			bit = (a.y >> (bit_idx - 32u)) & 1u;
		}
		rem = vec2<u32>((rem.x << 1u) | bit, (rem.y << 1u) | (rem.x >> 31u));
		if (!osir_u64_lt(rem, b)) {
			rem = osir_u64_sub(rem, b);
			if (bit_idx < 32u) { q.x = q.x | (1u << bit_idx); } else { q.y = q.y | (1u << (bit_idx - 32u)); }
		}
	}
	return array<vec2<u32>, 2>(q, rem);
}
fn osir_u64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return osir_u64_divmod(a, b)[0]; }
fn osir_u64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return osir_u64_divmod(a, b)[1]; }
fn osir_i64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
	let na: bool = (a.y & 0x80000000u) != 0u;
	let nb: bool = (b.y & 0x80000000u) != 0u;
	let ua: vec2<u32> = select(a, osir_u64_sub(vec2<u32>(0u, 0u), a), na);
	let ub: vec2<u32> = select(b, osir_u64_sub(vec2<u32>(0u, 0u), b), nb);
	let q: vec2<u32> = osir_u64_div(ua, ub);
	return select(q, osir_u64_sub(vec2<u32>(0u, 0u), q), na != nb);
}
fn osir_i64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
	let na: bool = (a.y & 0x80000000u) != 0u;
	let nb: bool = (b.y & 0x80000000u) != 0u;
	let ua: vec2<u32> = select(a, osir_u64_sub(vec2<u32>(0u, 0u), a), na);
	let ub: vec2<u32> = select(b, osir_u64_sub(vec2<u32>(0u, 0u), b), nb);
	let r: vec2<u32> = osir_u64_rem(ua, ub);
	return select(r, osir_u64_sub(vec2<u32>(0u, 0u), r), na);
}
fn osir_u64_clz(a: vec2<u32>) -> u32 {
	if (a.y != 0u) { return countLeadingZeros(a.y); }
	return 32u + countLeadingZeros(a.x);
}
fn osir_u64_ctz(a: vec2<u32>) -> u32 {
	if (a.x != 0u) { return countTrailingZeros(a.x); }
	return 32u + countTrailingZeros(a.y);
}
fn osir_u64_to_f32(a: vec2<u32>) -> f32 {
	if (a.y == 0u) { return f32(a.x); }
	let lz: u32 = countLeadingZeros(a.y);
	let shift: u32 = 39u - lz;
	let shifted: vec2<u32> = osir_u64_shr(a, shift);
	let rem: vec2<u32> = osir_u64_shl(a, 64u - shift);
	let half_bit: bool = (rem.y & 0x80000000u) != 0u;
	let sticky: bool = (rem.y & 0x7fffffffu) != 0u || rem.x != 0u;
	var mant: u32 = shifted.x;
	if (half_bit && (sticky || (mant & 1u) != 0u)) {
		mant = mant + 1u;
	}
	var exp: u32 = (63u - lz) + 127u;
	if ((mant & 0x01000000u) != 0u) {
		mant = mant >> 1u;
		exp = exp + 1u;
	}
	return bitcast<f32>((exp << 23u) | (mant & 0x007fffffu));
}
fn osir_i64_to_f32(a: vec2<u32>) -> f32 {
	let neg: bool = (a.y & 0x80000000u) != 0u;
	let u: vec2<u32> = select(a, osir_u64_sub(vec2<u32>(0u, 0u), a), neg);
	let f: f32 = osir_u64_to_f32(u);
	return select(f, -f, neg);
}
fn osir_f32_to_u64(x: f32) -> vec2<u32> {
	let hi: u32 = u32(floor(x / 4294967296.0));
	let lo: u32 = u32(x - f32(hi) * 4294967296.0);
	return vec2<u32>(lo, hi);
}
fn osir_f32_to_i64(x: f32) -> vec2<u32> {
	if (x < 0.0) {
		let u: vec2<u32> = osir_f32_to_u64(-x);
		return osir_u64_sub(vec2<u32>(0u, 0u), u);
	}
	return osir_f32_to_u64(x);
}

"#;
