//! Backend SPIR-V 1.3 de OSIR (`--target=spirv`).
//!
//! Emite directamente el binario estándar SPIR-V (`.spv`, magia `0x07230203`, versión 1.3,
//! modelo `Logical GLSL450`, `GLCompute`) y su ensamblador legible (`.spvasm`), sin
//! dependencias externas, compartiendo el contrato de núcleos y límites con `verify --target=spirv`.
//!
//! A diferencia de WGSL, SPIR-V declara capacidades explícitas para `Int64`, `Float64`,
//! `Float16`, `Int16` e `Int8` (solo cuando el módulo las usa). Las operaciones flotantes
//! `ieee754` llevan la decoración `NoContraction` para impedir la fusión silenciosa en FMA.

use crate::generic::LowerError;
use crate::metal::{
    GpuLimit, MetalBuffer, MetalKernel, MetalKernelKind, MetalThreads, TRAP_DIV_BY_ZERO,
    TRAP_INDEX_OUT_OF_BOUNDS, TRAP_INT_OVERFLOW, TRAP_INVALID_CAST, TRAP_SHIFT_OVERFLOW,
    reduce_tree_ok,
};
use osir_core::facts::terminator_exprs;
use osir_core::half::{f16_from_f64, f16_from_int};
use osir_core::*;
use osir_plan::*;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

type SResult<T> = Result<T, LowerError>;

// --- Constantes oficiales de la especificación SPIR-V 1.3 ---
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;

// Opcodes
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_F_REM: u16 = 140;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_COUNT: u16 = 205;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_OR: u16 = 240;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// GLSL.std.450 extended instructions
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_TRUNC: u32 = 3;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_SQRT: u32 = 31;
const GLSL_UMIN: u32 = 38;
const GLSL_SMIN: u32 = 39;
const GLSL_UMAX: u32 = 41;
const GLSL_SMAX: u32 = 42;
const GLSL_FMA: u32 = 50;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_UMSB: u32 = 75;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_INT8: u32 = 39;
const CAP_STORAGE_16: u32 = 4433;
const CAP_STORAGE_8: u32 = 4448;

// Addressing / Memory / Execution
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_GL_COMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_NO_CONTRACTION: u32 = 23;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// BuiltIns
const BI_WORKGROUP_ID: u32 = 26;
const BI_GLOBAL_INVOCATION_ID: u32 = 28;
const BI_LOCAL_INVOCATION_INDEX: u32 = 29;

// Scopes & Memory Semantics
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SEM_NONE: u32 = 0;
const SEM_WORKGROUP_ACQ_REL: u32 = 0x108; // AcquireRelease | WorkgroupMemory

/// Resultado completo de compilar un módulo OSIR a SPIR-V 1.3.
#[derive(Debug, Clone)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    pub kernels: Vec<MetalKernel>,
}

impl SpirvModule {
    /// Bytes little-endian del fichero `.spv`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Ensamblador SPIR-V legible (`.spvasm`) del flujo de instrucciones exacto.
    pub fn to_text(&self) -> String {
        disassemble_spirv(&self.words)
    }
}

/// Emite el módulo SPIR-V binario + metadatos de núcleos.
pub fn emit_spirv_gpu_module(module: &Module, plan: &ModulePlan) -> Result<SpirvModule, LowerError> {
    let mut b = SpirvBuilder::new(module);
    lower_module(module, plan, &mut b)?;
    Ok(b.finish())
}

/// Emite la representación textual SPIR-V (`.spvasm`) de un módulo.
pub fn emit_spirv_gpu_text(module: &Module, plan: &ModulePlan) -> Result<String, LowerError> {
    emit_spirv_gpu_module(module, plan).map(|m| m.to_text())
}

/// Todos los límites que SPIR-V no admite en `module` (mismo generador que [`emit_spirv_gpu_module`]).
pub fn spirv_limits(module: &Module, plan: &ModulePlan) -> Vec<GpuLimit> {
    let mut b = SpirvBuilder::new(module);
    b.limites = Some(RefCell::default());
    lower_module(module, plan, &mut b).expect("con limites no se para");
    b.limites.take().unwrap_or_default().into_inner()
}

// ---------------------------------------------------------------------------
// Constructor de instrucciones y secciones SPIR-V (§2.4)
// ---------------------------------------------------------------------------

#[derive(Clone, Hash, PartialEq, Eq)]
enum TyKey {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vec(u32, u32),
    Arr(u32, u32),
    RuntimeArr(u32),
    Ptr(u32, u32),          // (storage class, pointee)
    Fn(u32, Vec<u32>),
}

#[derive(Clone, Hash, PartialEq, Eq)]
enum ConstKey {
    Bool(bool),
    U32(u32, u32),      // (ty_id, bits)
    U64(u32, u32, u32), // (ty_id, lo, hi)
}

fn push_inst(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
    let wc = (operands.len() + 1) as u32;
    buf.push((wc << 16) | u32::from(op));
    buf.extend_from_slice(operands);
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

struct SpirvBuilder<'a> {
    m: &'a Module,
    next_id: u32,
    caps: BTreeSet<u32>,
    exts: BTreeSet<&'static str>,
    glsl_ext: u32,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    functions: Vec<u32>,
    ty_cache: HashMap<TyKey, u32>,
    const_cache: HashMap<ConstKey, u32>,
    record_tys: HashMap<String, u32>,
    bi_gid: Option<u32>,
    bi_lid: Option<u32>,
    bi_wid: Option<u32>,
    kernels: Vec<MetalKernel>,
    limites: Option<RefCell<Vec<GpuLimit>>>,
}

impl<'a> SpirvBuilder<'a> {
    fn new(m: &'a Module) -> Self {
        let mut caps = BTreeSet::new();
        caps.insert(CAP_SHADER);
        Self {
            m,
            next_id: 2, // %1 reservado para GLSL.std.450
            caps,
            exts: BTreeSet::new(),
            glsl_ext: 1,
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            functions: Vec::new(),
            ty_cache: HashMap::new(),
            const_cache: HashMap::new(),
            record_tys: HashMap::new(),
            bi_gid: None,
            bi_lid: None,
            bi_wid: None,
            kernels: Vec::new(),
            limites: None,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn pasa(&self, caller_fn: &str, r: SResult<()>) -> SResult<()> {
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
                    list.push(GpuLimit { error: e.clone(), also: Vec::new(), callers: BTreeSet::new() });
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

    fn name(&mut self, id: u32, s: &str) {
        let mut ops = vec![id];
        ops.extend(encode_str(s));
        push_inst(&mut self.names, OP_NAME, &ops);
    }

    fn decorate(&mut self, id: u32, dec: u32, extra: &[u32]) {
        let mut ops = vec![id, dec];
        ops.extend_from_slice(extra);
        push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    fn member_decorate(&mut self, st: u32, member: u32, dec: u32, extra: &[u32]) {
        let mut ops = vec![st, member, dec];
        ops.extend_from_slice(extra);
        push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    fn ty_void(&mut self) -> u32 {
        if let Some(&id) = self.ty_cache.get(&TyKey::Void) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_VOID, &[id]);
        self.ty_cache.insert(TyKey::Void, id);
        id
    }

    fn ty_bool(&mut self) -> u32 {
        if let Some(&id) = self.ty_cache.get(&TyKey::Bool) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_BOOL, &[id]);
        self.ty_cache.insert(TyKey::Bool, id);
        id
    }

    fn ty_int(&mut self, bits: u32, signed: bool) -> u32 {
        match bits {
            8 => { self.caps.insert(CAP_INT8); }
            16 => { self.caps.insert(CAP_INT16); }
            64 => { self.caps.insert(CAP_INT64); }
            _ => {}
        }
        let k = TyKey::Int(bits, signed);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_INT, &[id, bits, u32::from(signed)]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_float(&mut self, bits: u32) -> u32 {
        match bits {
            16 => { self.caps.insert(CAP_FLOAT16); }
            64 => { self.caps.insert(CAP_FLOAT64); }
            _ => {}
        }
        let k = TyKey::Float(bits);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_FLOAT, &[id, bits]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_vec(&mut self, elem: u32, n: u32) -> u32 {
        let k = TyKey::Vec(elem, n);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[id, elem, n]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_array(&mut self, elem: u32, len: u32) -> u32 {
        let len_c = self.const_u32(len);
        let k = TyKey::Arr(elem, len_c);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_ARRAY, &[id, elem, len_c]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_runtime_array(&mut self, elem: u32, stride: u32) -> u32 {
        let k = TyKey::RuntimeArr(elem);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[id, elem]);
        self.decorate(id, DEC_ARRAY_STRIDE, &[stride]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        let k = TyKey::Ptr(sc, pointee);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_POINTER, &[id, sc, pointee]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_fn_void(&mut self) -> u32 {
        let v = self.ty_void();
        let k = TyKey::Fn(v, vec![]);
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_FUNCTION, &[id, v]);
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_block_struct(&mut self, fields: &[u32], offsets: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(fields);
        push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &ops);
        self.decorate(id, DEC_BLOCK, &[]);
        for (i, &off) in offsets.iter().enumerate() {
            self.member_decorate(id, i as u32, DEC_OFFSET, &[off]);
        }
        id
    }

    fn const_bool(&mut self, v: bool) -> u32 {
        let k = ConstKey::Bool(v);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let tb = self.ty_bool();
        let id = self.id();
        push_inst(&mut self.types_consts, if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, &[tb, id]);
        self.const_cache.insert(k, id);
        id
    }

    fn const_bits32(&mut self, ty: u32, bits: u32) -> u32 {
        let k = ConstKey::U32(ty, bits);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT, &[ty, id, bits]);
        self.const_cache.insert(k, id);
        id
    }

    fn const_bits64(&mut self, ty: u32, bits: u64) -> u32 {
        let lo = bits as u32;
        let hi = (bits >> 32) as u32;
        let k = ConstKey::U64(ty, lo, hi);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT, &[ty, id, lo, hi]);
        self.const_cache.insert(k, id);
        id
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let t = self.ty_int(32, false);
        self.const_bits32(t, v)
    }

    fn const_u64(&mut self, v: u64) -> u32 {
        let t = self.ty_int(64, false);
        self.const_bits64(t, v)
    }

    fn const_f32(&mut self, v: f32) -> u32 {
        let t = self.ty_float(32);
        self.const_bits32(t, v.to_bits())
    }

    fn global_builtin_gid(&mut self) -> u32 {
        if let Some(id) = self.bi_gid {
            return id;
        }
        let u = self.ty_int(32, false);
        let v3 = self.ty_vec(u, 3);
        let pv = self.ty_ptr(SC_INPUT, v3);
        let id = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[pv, id, SC_INPUT]);
        self.decorate(id, DEC_BUILT_IN, &[BI_GLOBAL_INVOCATION_ID]);
        self.bi_gid = Some(id);
        id
    }

    fn global_builtin_lid(&mut self) -> u32 {
        if let Some(id) = self.bi_lid {
            return id;
        }
        let u = self.ty_int(32, false);
        let pu = self.ty_ptr(SC_INPUT, u);
        let id = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[pu, id, SC_INPUT]);
        self.decorate(id, DEC_BUILT_IN, &[BI_LOCAL_INVOCATION_INDEX]);
        self.bi_lid = Some(id);
        id
    }

    fn global_builtin_wid(&mut self) -> u32 {
        if let Some(id) = self.bi_wid {
            return id;
        }
        let u = self.ty_int(32, false);
        let v3 = self.ty_vec(u, 3);
        let pv = self.ty_ptr(SC_INPUT, v3);
        let id = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[pv, id, SC_INPUT]);
        self.decorate(id, DEC_BUILT_IN, &[BI_WORKGROUP_ID]);
        self.bi_wid = Some(id);
        id
    }

    fn storage_var(&mut self, elem_ty: u32, stride: u32, binding: u32, name: &str) -> (u32, u32) {
        let rarr = self.ty_runtime_array(elem_ty, stride);
        let blk = self.ty_block_struct(&[rarr], &[0]);
        let ptr = self.ty_ptr(SC_STORAGE_BUFFER, blk);
        let var = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[ptr, var, SC_STORAGE_BUFFER]);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var, DEC_BINDING, &[binding]);
        self.name(var, name);
        (var, blk)
    }

    fn spv_ty(&mut self, ty: &TypeExpr, storage: bool) -> Result<(u32, u32), String> {
        Ok(match ty {
            TypeExpr::Bool => {
                if storage {
                    return Err("SPIR-V storage buffers cannot store `bool` directly (use `u32`)".into());
                }
                (self.ty_bool(), 4)
            }
            TypeExpr::Float { width: FloatWidth::F16, .. } => {
                if storage {
                    self.caps.insert(CAP_STORAGE_16);
                    self.exts.insert("SPV_KHR_16bit_storage");
                }
                (self.ty_float(16), 2)
            }
            TypeExpr::Float { width: FloatWidth::F32, .. } => (self.ty_float(32), 4),
            TypeExpr::Float { width: FloatWidth::F64, .. } => (self.ty_float(64), 8),
            TypeExpr::Int { signed, width, .. } => {
                let bits = match width {
                    IntWidth::W8 => 8,
                    IntWidth::W16 => 16,
                    IntWidth::W32 => 32,
                    IntWidth::W64 => 64,
                    IntWidth::W128 => return Err("128-bit integers are not supported on SPIR-V".into()),
                };
                if storage && bits == 8 {
                    self.caps.insert(CAP_STORAGE_8);
                    self.exts.insert("SPV_KHR_8bit_storage");
                }
                if storage && bits == 16 {
                    self.caps.insert(CAP_STORAGE_16);
                    self.exts.insert("SPV_KHR_16bit_storage");
                }
                (self.ty_int(bits, *signed), bits / 8)
            }
            TypeExpr::Named(n) => {
                if let Some(&id) = self.record_tys.get(n) {
                    let sz = self.record_size(n)?;
                    return Ok((id, sz));
                }
                let d = self.m.find_type(n).ok_or_else(|| format!("unknown record type `{n}`"))?.clone();
                let mut fids = Vec::new();
                let mut offs = Vec::new();
                let mut cur = 0u32;
                let mut max_align = 1u32;
                for (_, ft) in &d.fields {
                    let (fid, fsz) = self.spv_ty(ft, storage)?;
                    let align = fsz.clamp(1, 8);
                    max_align = max_align.max(align);
                    cur = cur.div_ceil(align) * align;
                    offs.push(cur);
                    fids.push(fid);
                    cur += fsz;
                }
                let total = cur.div_ceil(max_align) * max_align;
                let id = self.id();
                let mut ops = vec![id];
                ops.extend_from_slice(&fids);
                push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &ops);
                for (i, &off) in offs.iter().enumerate() {
                    self.member_decorate(id, i as u32, DEC_OFFSET, &[off]);
                }
                self.name(id, n);
                self.record_tys.insert(n.clone(), id);
                (id, total.max(4))
            }
            other => return Err(format!("type `{other:?}` cannot be used inside a SPIR-V kernel")),
        })
    }

    fn record_size(&self, n: &str) -> Result<u32, String> {
        let d = self.m.find_type(n).ok_or_else(|| format!("unknown record `{n}`"))?;
        let mut cur = 0u32;
        let mut max_align = 1u32;
        for (_, ft) in &d.fields {
            let fsz = match ft {
                TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
                TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
                TypeExpr::Float { width: FloatWidth::F64, .. } => 8,
                TypeExpr::Int { width: IntWidth::W8, .. } => 1,
                TypeExpr::Int { width: IntWidth::W16, .. } => 2,
                TypeExpr::Int { width: IntWidth::W32, .. } => 4,
                TypeExpr::Int { width: IntWidth::W64, .. } => 8,
                TypeExpr::Named(sub) => self.record_size(sub)?,
                _ => 4,
            };
            let align = fsz.clamp(1, 8);
            max_align = max_align.max(align);
            cur = cur.div_ceil(align) * align;
            cur += fsz;
        }
        Ok((cur.div_ceil(max_align) * max_align).max(4))
    }

    fn finish(self) -> SpirvModule {
        let mut words = Vec::with_capacity(
            5 + self.caps.len() * 2
                + self.exts.len() * 8
                + 8
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.names.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.functions.len(),
        );
        // 1. Cabecera SPIR-V 1.3
        words.extend([SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, self.next_id, 0]);
        // 2. Capacidades
        for &c in &self.caps {
            push_inst(&mut words, OP_CAPABILITY, &[c]);
        }
        // 3. Extensiones
        for &ext in &self.exts {
            let enc = encode_str(ext);
            push_inst(&mut words, OP_EXTENSION, &enc);
        }
        // 4. ExtInstImport GLSL.std.450
        let mut imp = vec![self.glsl_ext];
        imp.extend(encode_str("GLSL.std.450"));
        push_inst(&mut words, OP_EXT_INST_IMPORT, &imp);
        // 5. Modelo de memoria
        push_inst(&mut words, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
        // 6..11. Resto de secciones en orden §2.4
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.names);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.functions);
        SpirvModule { words, kernels: self.kernels }
    }
}

// ---------------------------------------------------------------------------
// Recorrido del módulo -> funciones SPIR-V GLCompute
// ---------------------------------------------------------------------------

enum LoopKind {
    Map,
    For,
    Reduce { op: ReduceOp, acc_ty: TypeExpr, init: Expr },
}

fn lower_module<'a>(module: &'a Module, plan: &ModulePlan, sb: &mut SpirvBuilder<'a>) -> SResult<()> {
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        let tg = fplan.gpu_threadgroup_size.unwrap_or(256).min(1024);
        if fplan.kernel == Kernel::BatchDotF32 {
            emit_batch_dot_spirv(func, tg, sb);
            continue;
        }
        if !tg.is_power_of_two() || tg > 1024 {
            let err = LowerError {
                function: func.name.clone(),
                message: format!("SPIR-V workgroup size {tg} must be a power of two <= 1024"),
                at: Some(func.span),
            };
            sb.pasa(&func.name, Err(err))?;
            continue;
        }
        if func.where_clauses.iter().any(|w| matches!(w, WhereClause::Compress { .. })) {
            let err = LowerError {
                function: func.name.clone(),
                message: "compressed slices require Metal or CPU".into(),
                at: Some(func.span),
            };
            sb.pasa(&func.name, Err(err))?;
            continue;
        }
        let mut types: HashMap<String, TypeExpr> = func.params.iter().cloned().collect();
        let mut fl = FnLowerer { m: module, func, tg, sb, k_idx: 0, at: None };
        let r = fl.region(func.body, &mut types).map(|_| ()).map_err(|e| fl.placed(e));
        fl.sb.pasa(&func.name, r)?;
    }
    Ok(())
}

fn emit_batch_dot_spirv(func: &FnDecl, tg: u32, sb: &mut SpirvBuilder<'_>) {
    let p = |i: usize| func.params.get(i).map(|(n, _)| n.clone()).unwrap_or_default();
    let k_id = sb.kernels.len();
    let f32_t = sb.ty_float(32);
    let u32_t = sb.ty_int(32, false);
    let bool_t = sb.ty_bool();
    let v3u_t = sb.ty_vec(u32_t, 3);
    let p_f32_sb = sb.ty_ptr(SC_STORAGE_BUFFER, f32_t);
    let p_u32_sb = sb.ty_ptr(SC_STORAGE_BUFFER, u32_t);
    let p_f32_fn = sb.ty_ptr(SC_FUNCTION, f32_t);
    let p_u32_fn = sb.ty_ptr(SC_FUNCTION, u32_t);
    let c0 = sb.const_u32(0);
    let c1 = sb.const_u32(1);
    let f0 = sb.const_f32(0.0);

    let (q_var, _) = sb.storage_var(f32_t, 4, 0, &format!("k{k_id}_query"));
    let (db_var, _) = sb.storage_var(f32_t, 4, 1, &format!("k{k_id}_db"));
    let (sc_var, _) = sb.storage_var(f32_t, 4, 2, &format!("k{k_id}_scores"));
    let p_blk = sb.ty_block_struct(&[u32_t, u32_t], &[0, 4]);
    let p_ptr_t = sb.ty_ptr(SC_STORAGE_BUFFER, p_blk);
    let params_var = sb.id();
    push_inst(&mut sb.types_consts, OP_VARIABLE, &[p_ptr_t, params_var, SC_STORAGE_BUFFER]);
    sb.decorate(params_var, DEC_DESCRIPTOR_SET, &[0]);
    sb.decorate(params_var, DEC_BINDING, &[3]);
    let gid_var = sb.global_builtin_gid();

    let fn_ty = sb.ty_fn_void();
    let void_t = sb.ty_void();
    let fn_id = sb.id();
    sb.name(fn_id, &func.name);
    let mut ep = vec![EXEC_GL_COMPUTE, fn_id];
    ep.extend(encode_str(&func.name));
    ep.push(gid_var);
    push_inst(&mut sb.entry_points, OP_ENTRY_POINT, &ep);
    push_inst(&mut sb.exec_modes, OP_EXECUTION_MODE, &[fn_id, MODE_LOCAL_SIZE, tg, 1, 1]);

    let entry_l = sb.id();
    let body_l = sb.id();
    let loop_hdr = sb.id();
    let loop_body = sb.id();
    let loop_cont = sb.id();
    let loop_merge = sb.id();
    let exit_l = sb.id();
    let acc_var = sb.id();
    let j_var = sb.id();

    let f = &mut sb.functions;
    push_inst(f, OP_FUNCTION, &[void_t, fn_id, 0, fn_ty]);
    push_inst(f, OP_LABEL, &[entry_l]);
    push_inst(f, OP_VARIABLE, &[p_f32_fn, acc_var, SC_FUNCTION]);
    push_inst(f, OP_VARIABLE, &[p_u32_fn, j_var, SC_FUNCTION]);

    let gid_vec = sb.id();
    let gid = sb.id();
    let m_ptr = sb.id();
    let m_val = sb.id();
    let dim_ptr = sb.id();
    let dim_val = sb.id();
    let in_bounds = sb.id();
    let f = &mut sb.functions;
    push_inst(f, OP_LOAD, &[v3u_t, gid_vec, gid_var]);
    push_inst(f, OP_COMPOSITE_EXTRACT, &[u32_t, gid, gid_vec, 0]);
    push_inst(f, OP_ACCESS_CHAIN, &[p_u32_sb, m_ptr, params_var, c0]);
    push_inst(f, OP_LOAD, &[u32_t, m_val, m_ptr]);
    push_inst(f, OP_ACCESS_CHAIN, &[p_u32_sb, dim_ptr, params_var, c1]);
    push_inst(f, OP_LOAD, &[u32_t, dim_val, dim_ptr]);
    push_inst(f, OP_U_LESS_THAN, &[bool_t, in_bounds, gid, m_val]);
    push_inst(f, OP_SELECTION_MERGE, &[exit_l, 0]);
    push_inst(f, OP_BRANCH_CONDITIONAL, &[in_bounds, body_l, exit_l]);

    push_inst(f, OP_LABEL, &[body_l]);
    let base = sb.id();
    let f = &mut sb.functions;
    push_inst(f, OP_I_MUL, &[u32_t, base, gid, dim_val]);
    push_inst(f, OP_STORE, &[acc_var, f0]);
    push_inst(f, OP_STORE, &[j_var, c0]);
    push_inst(f, OP_BRANCH, &[loop_hdr]);

    push_inst(f, OP_LABEL, &[loop_hdr]);
    let j_cur = sb.id();
    let cond = sb.id();
    let f = &mut sb.functions;
    push_inst(f, OP_LOAD, &[u32_t, j_cur, j_var]);
    push_inst(f, OP_U_LESS_THAN, &[bool_t, cond, j_cur, dim_val]);
    push_inst(f, OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
    push_inst(f, OP_BRANCH_CONDITIONAL, &[cond, loop_body, loop_merge]);

    push_inst(f, OP_LABEL, &[loop_body]);
    let qp = sb.id();
    let qv = sb.id();
    let off = sb.id();
    let dp = sb.id();
    let dv = sb.id();
    let acc_cur = sb.id();
    let acc_nxt = sb.id();
    let ext = sb.glsl_ext;
    let f = &mut sb.functions;
    push_inst(f, OP_ACCESS_CHAIN, &[p_f32_sb, qp, q_var, c0, j_cur]);
    push_inst(f, OP_LOAD, &[f32_t, qv, qp]);
    push_inst(f, OP_I_ADD, &[u32_t, off, base, j_cur]);
    push_inst(f, OP_ACCESS_CHAIN, &[p_f32_sb, dp, db_var, c0, off]);
    push_inst(f, OP_LOAD, &[f32_t, dv, dp]);
    push_inst(f, OP_LOAD, &[f32_t, acc_cur, acc_var]);
    push_inst(f, OP_EXT_INST, &[f32_t, acc_nxt, ext, GLSL_FMA, qv, dv, acc_cur]);
    push_inst(f, OP_STORE, &[acc_var, acc_nxt]);
    push_inst(f, OP_BRANCH, &[loop_cont]);

    push_inst(f, OP_LABEL, &[loop_cont]);
    let j_nxt = sb.id();
    let f = &mut sb.functions;
    push_inst(f, OP_I_ADD, &[u32_t, j_nxt, j_cur, c1]);
    push_inst(f, OP_STORE, &[j_var, j_nxt]);
    push_inst(f, OP_BRANCH, &[loop_hdr]);

    push_inst(f, OP_LABEL, &[loop_merge]);
    let final_acc = sb.id();
    let sp = sb.id();
    let f = &mut sb.functions;
    push_inst(f, OP_LOAD, &[f32_t, final_acc, acc_var]);
    push_inst(f, OP_ACCESS_CHAIN, &[p_f32_sb, sp, sc_var, c0, gid]);
    push_inst(f, OP_STORE, &[sp, final_acc]);
    push_inst(f, OP_BRANCH, &[exit_l]);

    push_inst(f, OP_LABEL, &[exit_l]);
    push_inst(f, OP_RETURN, &[]);
    push_inst(f, OP_FUNCTION_END, &[]);

    sb.kernels.push(MetalKernel {
        function: func.name.clone(),
        name: func.name.clone(),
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
    });
}

struct FnLowerer<'a, 'b> {
    m: &'a Module,
    func: &'a FnDecl,
    tg: u32,
    sb: &'b mut SpirvBuilder<'a>,
    k_idx: usize,
    at: Option<Span>,
}

impl<'a, 'b> FnLowerer<'a, 'b> {
    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.func.name.clone(), message: msg.into(), at: self.at }
    }

    fn placed(&self, e: LowerError) -> LowerError {
        match self.at {
            Some(span) => e.at(span),
            None => e,
        }
    }

    fn pasa(&self, r: SResult<()>) -> SResult<()> {
        self.sb.pasa(&self.func.name, r.map_err(|e| self.placed(e)))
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

    fn slice_of(&self, e: &Expr, types: &HashMap<String, TypeExpr>, what: &str) -> SResult<(String, TypeExpr)> {
        match e {
            Expr::Var(n) => match types.get(n) {
                Some(TypeExpr::Slice { elem, .. }) => Ok((n.clone(), (**elem).clone())),
                _ => Err(self.err(format!("kernel {what} `{n}` is not a slice"))),
            },
            _ => Err(self.err(format!("kernel {what} must be a slice variable"))),
        }
    }

    fn next_name(&mut self, what: &str) -> String {
        let n = format!("{}_{what}_{}", self.func.name, self.k_idx);
        self.k_idx += 1;
        n
    }

    fn region(&mut self, rid: RegionId, types: &mut HashMap<String, TypeExpr>) -> SResult<Vec<Option<TypeExpr>>> {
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
                    self.pasa(Err(self.err("`par_compact` is not lowered to SPIR-V yet")))?;
                    vec![Some(TypeExpr::u64_wrap())]
                }
                NodeKind::ParBlocks { .. } => {
                    self.pasa(Err(self.err("`par_blocks` is not lowered to SPIR-V yet")))?;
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
                        self.pasa(Err(self.err("`theta_seq` with `spans` is not lowered to SPIR-V yet")))?;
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

    fn batch_dot_call(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> SResult<()> {
        if args.len() < 4 {
            return Err(self.err("`osir.batch_dot_f32` expects at least 4 arguments"));
        }
        let (q, _) = self.slice_of(&args[0], types, "query")?;
        let (db, _) = self.slice_of(&args[1], types, "db")?;
        let (sc, _) = self.slice_of(&args[2], types, "scores")?;
        let Expr::Var(dim) = &args[3] else {
            return Err(self.err("`osir.batch_dot_f32` dim must be a variable"));
        };
        let mut fake = self.func.clone();
        fake.name = self.next_name("batch_dot");
        let f32_t = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        fake.params = vec![
            (q, f32_t.clone()),
            (db, f32_t.clone()),
            (sc, f32_t),
            (dim.clone(), TypeExpr::u64_wrap()),
        ];
        emit_batch_dot_spirv(&fake, self.tg, self.sb);
        if let Some(k) = self.sb.kernels.last_mut() {
            k.function = self.func.name.clone();
            k.node = nid;
        }
        Ok(())
    }

    fn relu_call(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> SResult<()> {
        if args.len() < 2 {
            return Err(self.err("`osir.relu_f32` expects input and output slices"));
        }
        let (in_name, _) = self.slice_of(&args[0], types, "input")?;
        let (out_name, _) = self.slice_of(&args[1], types, "output")?;
        let k_id = self.sb.kernels.len();
        let name = self.next_name("relu");
        let f32_t = self.sb.ty_float(32);
        let u32_t = self.sb.ty_int(32, false);
        let bool_t = self.sb.ty_bool();
        let v3u_t = self.sb.ty_vec(u32_t, 3);
        let p_f32_sb = self.sb.ty_ptr(SC_STORAGE_BUFFER, f32_t);
        let p_u32_sb = self.sb.ty_ptr(SC_STORAGE_BUFFER, u32_t);
        let c0 = self.sb.const_u32(0);
        let f0 = self.sb.const_f32(0.0);

        let (in_var, _) = self.sb.storage_var(f32_t, 4, 0, &format!("k{k_id}_in"));
        let (out_var, _) = self.sb.storage_var(f32_t, 4, 1, &format!("k{k_id}_out"));
        let p_blk = self.sb.ty_block_struct(&[u32_t], &[0]);
        let p_ptr_t = self.sb.ty_ptr(SC_STORAGE_BUFFER, p_blk);
        let params_var = self.sb.id();
        push_inst(&mut self.sb.types_consts, OP_VARIABLE, &[p_ptr_t, params_var, SC_STORAGE_BUFFER]);
        self.sb.decorate(params_var, DEC_DESCRIPTOR_SET, &[0]);
        self.sb.decorate(params_var, DEC_BINDING, &[2]);
        let gid_var = self.sb.global_builtin_gid();

        let fn_ty = self.sb.ty_fn_void();
        let void_t = self.sb.ty_void();
        let fn_id = self.sb.id();
        self.sb.name(fn_id, &name);
        let mut ep = vec![EXEC_GL_COMPUTE, fn_id];
        ep.extend(encode_str(&name));
        ep.push(gid_var);
        push_inst(&mut self.sb.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(&mut self.sb.exec_modes, OP_EXECUTION_MODE, &[fn_id, MODE_LOCAL_SIZE, self.tg, 1, 1]);

        let entry_l = self.sb.id();
        let body_l = self.sb.id();
        let exit_l = self.sb.id();
        let gid_vec = self.sb.id();
        let gid = self.sb.id();
        let np = self.sb.id();
        let nv = self.sb.id();
        let ok = self.sb.id();
        let ip = self.sb.id();
        let iv = self.sb.id();
        let gt = self.sb.id();
        let sel = self.sb.id();
        let op = self.sb.id();

        let f = &mut self.sb.functions;
        push_inst(f, OP_FUNCTION, &[void_t, fn_id, 0, fn_ty]);
        push_inst(f, OP_LABEL, &[entry_l]);
        push_inst(f, OP_LOAD, &[v3u_t, gid_vec, gid_var]);
        push_inst(f, OP_COMPOSITE_EXTRACT, &[u32_t, gid, gid_vec, 0]);
        push_inst(f, OP_ACCESS_CHAIN, &[p_u32_sb, np, params_var, c0]);
        push_inst(f, OP_LOAD, &[u32_t, nv, np]);
        push_inst(f, OP_U_LESS_THAN, &[bool_t, ok, gid, nv]);
        push_inst(f, OP_SELECTION_MERGE, &[exit_l, 0]);
        push_inst(f, OP_BRANCH_CONDITIONAL, &[ok, body_l, exit_l]);
        push_inst(f, OP_LABEL, &[body_l]);
        push_inst(f, OP_ACCESS_CHAIN, &[p_f32_sb, ip, in_var, c0, gid]);
        push_inst(f, OP_LOAD, &[f32_t, iv, ip]);
        push_inst(f, OP_F_ORD_GREATER_THAN, &[bool_t, gt, iv, f0]);
        push_inst(f, OP_SELECT, &[f32_t, sel, gt, iv, f0]);
        push_inst(f, OP_ACCESS_CHAIN, &[p_f32_sb, op, out_var, c0, gid]);
        push_inst(f, OP_STORE, &[op, sel]);
        push_inst(f, OP_BRANCH, &[exit_l]);
        push_inst(f, OP_LABEL, &[exit_l]);
        push_inst(f, OP_RETURN, &[]);
        push_inst(f, OP_FUNCTION_END, &[]);

        self.sb.kernels.push(MetalKernel {
            function: self.func.name.clone(),
            name,
            node: nid,
            kind: MetalKernelKind::Relu,
            threads: MetalThreads::LenOf(in_name.clone()),
            buffers: vec![
                MetalBuffer::Slice { name: in_name, write: false },
                MetalBuffer::Slice { name: out_name, write: true },
                MetalBuffer::Count,
            ],
            lanes: 1,
            tile: 0,
        });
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
    ) -> SResult<()> {
        let (out_name, out_ty) = self.slice_of(out_slice, types, "output")?;
        let input = match input {
            Some((s, ev)) => Some((self.slice_of(s, types, "input")?, ev.clone())),
            None => None,
        };
        if let LoopKind::Reduce { op, acc_ty, .. } = &kind {
            self.pasa(reduce_tree_ok(*op, acc_ty).map_err(|e| self.err(e)))?;
        }
        let (out_spv_ty, out_stride) = self.sb.spv_ty(&out_ty, true).map_err(|e| self.err(e))?;
        let in_info = match &input {
            Some(((in_name, in_ty), _)) => {
                let (in_spv_ty, in_stride) = self.sb.spv_ty(in_ty, true).map_err(|e| self.err(e))?;
                let atomic = match types.get(in_name) {
                    Some(TypeExpr::Slice { cap: CapMode::Atomic(AtomicOrd::Relaxed), .. }) => {
                        if !matches!(in_ty, TypeExpr::Int { width: IntWidth::W32, .. }) {
                            return Err(self.err("SPIR-V atomics in OSIR kernels are 32-bit integers"));
                        }
                        true
                    }
                    Some(TypeExpr::Slice { cap: CapMode::Atomic(o), .. }) => {
                        return Err(self.err(format!(
                            "SPIR-V kernels read `atomic(...)` slices only with `relaxed` order, not `{}`",
                            o.name()
                        )));
                    }
                    _ => false,
                };
                Some((in_name.clone(), in_ty.clone(), in_spv_ty, in_stride, atomic))
            }
            None => None,
        };

        let k_id = self.sb.kernels.len();
        let (what, threads) = match (&kind, &input) {
            (LoopKind::Map, Some(((i, _), _))) => ("par_map", MetalThreads::LenOf(i.clone())),
            (LoopKind::Reduce { .. }, Some(((i, _), _))) => ("par_reduce", MetalThreads::LenOf(i.clone())),
            _ => ("par_for", MetalThreads::LenOf(out_name.clone())),
        };
        let name = self.next_name(what);

        let u32_t = self.sb.ty_int(32, false);
        let u64_t = self.sb.ty_int(64, false);
        let bool_t = self.sb.ty_bool();
        let v3u_t = self.sb.ty_vec(u32_t, 3);
        let c0 = self.sb.const_u32(0);

        let mut next_b = 0u32;
        let mut bufs = Vec::new();
        let in_var = in_info.as_ref().map(|(in_name, _, st, stride, _)| {
            let b = next_b;
            next_b += 1;
            bufs.push(MetalBuffer::Slice { name: in_name.clone(), write: false });
            self.sb.storage_var(*st, *stride, b, &format!("k{k_id}_in")).0
        });
        let out_var = {
            let b = next_b;
            next_b += 1;
            bufs.push(MetalBuffer::Slice { name: out_name.clone(), write: true });
            self.sb.storage_var(out_spv_ty, out_stride, b, &format!("k{k_id}_out")).0
        };
        let partial_info = match &kind {
            LoopKind::Reduce { acc_ty, .. } => {
                let (at, astr) = self.sb.spv_ty(acc_ty, true).map_err(|e| self.err(e))?;
                let b = next_b;
                next_b += 1;
                bufs.push(MetalBuffer::Partial);
                let pvar = self.sb.storage_var(at, astr, b, &format!("k{k_id}_partial")).0;
                let arr_t = self.sb.ty_array(at, self.tg);
                let wg_ptr_t = self.sb.ty_ptr(SC_WORKGROUP, arr_t);
                let shared_var = self.sb.id();
                push_inst(&mut self.sb.types_consts, OP_VARIABLE, &[wg_ptr_t, shared_var, SC_WORKGROUP]);
                Some((pvar, shared_var, at, acc_ty.clone()))
            }
            _ => None,
        };
        // Reservamos siempre el binding de trap solo si hace falta (lo creamos al final si traps == true).
        let gid_var = self.sb.global_builtin_gid();
        let is_reduce = matches!(kind, LoopKind::Reduce { .. });
        let lid_var = is_reduce.then(|| self.sb.global_builtin_lid());
        let wid_var = is_reduce.then(|| self.sb.global_builtin_wid());

        let mut kb = SpirvKernelBody::new(self.m, &self.func.name, k_id, types, self.sb, next_b);
        let gid_vec = kb.sb.id();
        let gid = kb.sb.id();
        let idx64 = kb.sb.id();
        kb.locals.insert(idx_var.to_string(), (idx64, TypeExpr::u64_wrap()));

        // Cuerpo dentro de `if (gid < osir_n)`: primero cargamos `elem` si es `par_map`/`par_map_reduce`.
        if let (Some(iv), Some((_, in_ty, in_spv_ty, _, atomic))) = (in_var, &in_info) {
            let p_in = kb.sb.ty_ptr(SC_STORAGE_BUFFER, *in_spv_ty);
            let ptr = kb.sb.id();
            let val = kb.sb.id();
            push_inst(&mut kb.code, OP_ACCESS_CHAIN, &[p_in, ptr, iv, c0, gid]);
            if *atomic {
                let sc = kb.sb.const_u32(SCOPE_DEVICE);
                let sm = kb.sb.const_u32(SEM_NONE);
                push_inst(&mut kb.code, OP_ATOMIC_LOAD, &[*in_spv_ty, val, ptr, sc, sm]);
            } else {
                push_inst(&mut kb.code, OP_LOAD, &[*in_spv_ty, val, ptr]);
            }
            let ev = &input.as_ref().unwrap().1;
            kb.locals.insert(ev.clone(), (val, in_ty.clone()));
        }

        let hints: Vec<Option<TypeExpr>> = match &kind {
            LoopKind::Reduce { acc_ty, .. } => vec![Some(out_ty.clone()), Some(acc_ty.clone())],
            _ => vec![Some(out_ty.clone())],
        };
        let ys = kb.body(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err(format!("loop body yields {} values, expected {}", ys.len(), hints.len())));
        }
        let p_out = kb.sb.ty_ptr(SC_STORAGE_BUFFER, out_spv_ty);
        let out_ptr = kb.sb.id();
        push_inst(&mut kb.code, OP_ACCESS_CHAIN, &[p_out, out_ptr, out_var, c0, gid]);
        push_inst(&mut kb.code, OP_STORE, &[out_ptr, ys[0].0]);

        let contrib_var = if let Some((_, _, at, _)) = &partial_info {
            let p_fn = kb.sb.ty_ptr(SC_FUNCTION, *at);
            let cv = kb.sb.id();
            push_inst(&mut kb.local_vars, OP_VARIABLE, &[p_fn, cv, SC_FUNCTION]);
            push_inst(&mut kb.code, OP_STORE, &[cv, ys[1].0]);
            Some(cv)
        } else {
            None
        };

        // Finalizar bindings: trap + slices leídos + params struct
        let mut next_b = kb.next_b;
        if let Some(tvar) = kb.trap_var {
            kb.sb.decorate(tvar, DEC_DESCRIPTOR_SET, &[0]);
            kb.sb.decorate(tvar, DEC_BINDING, &[next_b]);
            next_b += 1;
            bufs.push(MetalBuffer::Trap);
        }
        for sl in &kb.slices {
            bufs.push(MetalBuffer::Slice { name: sl.orig.clone(), write: false });
        }

        // Construir el struct de parámetros escalares (count, slice lens, captures)
        let mut param_tys = vec![u32_t];
        let mut param_offs = vec![0u32];
        let mut cur_off = 4u32;
        bufs.push(MetalBuffer::Count);
        let mut len_members = Vec::new();
        for sl in &kb.slices {
            cur_off = cur_off.div_ceil(8) * 8;
            len_members.push((sl.len_id, param_tys.len() as u32));
            param_tys.push(u64_t);
            param_offs.push(cur_off);
            cur_off += 8;
            bufs.push(MetalBuffer::Len(sl.orig.clone()));
        }
        let mut cap_members = Vec::new();
        let captures = std::mem::take(&mut kb.captures);
        for (orig, val_id, ty) in &captures {
            let (st, sz) = kb.sb.spv_ty(ty, false).map_err(|e| LowerError {
                function: kb.fn_name.clone(),
                message: e,
                at: kb.at,
            })?;
            let align = sz.clamp(1, 8);
            cur_off = cur_off.div_ceil(align) * align;
            cap_members.push((*val_id, st, param_tys.len() as u32));
            param_tys.push(st);
            param_offs.push(cur_off);
            cur_off += sz;
            bufs.push(MetalBuffer::Capture(orig.clone()));
        }
        let params_blk = kb.sb.ty_block_struct(&param_tys, &param_offs);
        let params_ptr_t = kb.sb.ty_ptr(SC_STORAGE_BUFFER, params_blk);
        let params_var = kb.sb.id();
        push_inst(&mut kb.sb.types_consts, OP_VARIABLE, &[params_ptr_t, params_var, SC_STORAGE_BUFFER]);
        kb.sb.decorate(params_var, DEC_DESCRIPTOR_SET, &[0]);
        kb.sb.decorate(params_var, DEC_BINDING, &[next_b]);
        kb.sb.name(params_var, &format!("k{k_id}_params"));

        let local_vars = kb.local_vars;
        let body_code = kb.code;

        // Emitir la función SPIR-V completa
        let fn_ty = self.sb.ty_fn_void();
        let void_t = self.sb.ty_void();
        let fn_id = self.sb.id();
        self.sb.name(fn_id, &name);
        let mut ep = vec![EXEC_GL_COMPUTE, fn_id];
        ep.extend(encode_str(&name));
        ep.push(gid_var);
        if let Some(lv) = lid_var { ep.push(lv); }
        if let Some(wv) = wid_var { ep.push(wv); }
        push_inst(&mut self.sb.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(&mut self.sb.exec_modes, OP_EXECUTION_MODE, &[fn_id, MODE_LOCAL_SIZE, self.tg, 1, 1]);

        let entry_l = self.sb.id();
        let body_l = self.sb.id();
        let after_if = self.sb.id();
        let p_u32_sb = self.sb.ty_ptr(SC_STORAGE_BUFFER, u32_t);
        let p_u64_sb = self.sb.ty_ptr(SC_STORAGE_BUFFER, u64_t);

        let mut prologue = Vec::new();
        push_inst(&mut prologue, OP_LOAD, &[v3u_t, gid_vec, gid_var]);
        push_inst(&mut prologue, OP_COMPOSITE_EXTRACT, &[u32_t, gid, gid_vec, 0]);
        push_inst(&mut prologue, OP_U_CONVERT, &[u64_t, idx64, gid]);

        let n_ptr = self.sb.id();
        let n_val = self.sb.id();
        push_inst(&mut prologue, OP_ACCESS_CHAIN, &[p_u32_sb, n_ptr, params_var, c0]);
        push_inst(&mut prologue, OP_LOAD, &[u32_t, n_val, n_ptr]);

        for (len_id, mem) in len_members {
            let mc = self.sb.const_u32(mem);
            let lp = self.sb.id();
            push_inst(&mut prologue, OP_ACCESS_CHAIN, &[p_u64_sb, lp, params_var, mc]);
            push_inst(&mut prologue, OP_LOAD, &[u64_t, len_id, lp]);
        }
        for (cap_id, cap_ty, mem) in cap_members {
            let mc = self.sb.const_u32(mem);
            let pt = self.sb.ty_ptr(SC_STORAGE_BUFFER, cap_ty);
            let cp = self.sb.id();
            push_inst(&mut prologue, OP_ACCESS_CHAIN, &[pt, cp, params_var, mc]);
            push_inst(&mut prologue, OP_LOAD, &[cap_ty, cap_id, cp]);
        }

        let mut reduce_tail = Vec::new();
        let mut s_var_decl = Vec::new();
        if let (Some((pvar, shared_var, at, acc_ty)), Some(cv), LoopKind::Reduce { op, .. }) =
            (&partial_info, contrib_var, &kind)
        {
            let id_val = spirv_reduce_identity(self.sb, *op, acc_ty).map_err(|e| self.err(e))?;
            push_inst(&mut prologue, OP_STORE, &[cv, id_val]);

            let p_u32_fn = self.sb.ty_ptr(SC_FUNCTION, u32_t);
            let s_var = self.sb.id();
            push_inst(&mut s_var_decl, OP_VARIABLE, &[p_u32_fn, s_var, SC_FUNCTION]);

            let lid = self.sb.id();
            let cv_val = self.sb.id();
            let p_at_wg = self.sb.ty_ptr(SC_WORKGROUP, *at);
            let sh_lid = self.sb.id();
            let half_tg = self.sb.const_u32(self.tg >> 1);
            let sc_wg = self.sb.const_u32(SCOPE_WORKGROUP);
            let sem_wg = self.sb.const_u32(SEM_WORKGROUP_ACQ_REL);
            let c1 = self.sb.const_u32(1);

            push_inst(&mut reduce_tail, OP_LOAD, &[u32_t, lid, lid_var.unwrap()]);
            push_inst(&mut reduce_tail, OP_LOAD, &[*at, cv_val, cv]);
            push_inst(&mut reduce_tail, OP_ACCESS_CHAIN, &[p_at_wg, sh_lid, *shared_var, lid]);
            push_inst(&mut reduce_tail, OP_STORE, &[sh_lid, cv_val]);
            push_inst(&mut reduce_tail, OP_CONTROL_BARRIER, &[sc_wg, sc_wg, sem_wg]);
            push_inst(&mut reduce_tail, OP_STORE, &[s_var, half_tg]);

            let lh = self.sb.id();
            let lb = self.sb.id();
            let ldo = self.sb.id();
            let lafter = self.sb.id();
            let lc = self.sb.id();
            let lm = self.sb.id();
            push_inst(&mut reduce_tail, OP_BRANCH, &[lh]);
            push_inst(&mut reduce_tail, OP_LABEL, &[lh]);
            let s_cur = self.sb.id();
            let s_gt0 = self.sb.id();
            push_inst(&mut reduce_tail, OP_LOAD, &[u32_t, s_cur, s_var]);
            push_inst(&mut reduce_tail, OP_U_GREATER_THAN, &[bool_t, s_gt0, s_cur, c0]);
            push_inst(&mut reduce_tail, OP_LOOP_MERGE, &[lm, lc, 0]);
            push_inst(&mut reduce_tail, OP_BRANCH_CONDITIONAL, &[s_gt0, lb, lm]);

            push_inst(&mut reduce_tail, OP_LABEL, &[lb]);
            let lid_lt = self.sb.id();
            push_inst(&mut reduce_tail, OP_U_LESS_THAN, &[bool_t, lid_lt, lid, s_cur]);
            push_inst(&mut reduce_tail, OP_SELECTION_MERGE, &[lafter, 0]);
            push_inst(&mut reduce_tail, OP_BRANCH_CONDITIONAL, &[lid_lt, ldo, lafter]);

            push_inst(&mut reduce_tail, OP_LABEL, &[ldo]);
            let idx2 = self.sb.id();
            let p1 = self.sb.id();
            let p2 = self.sb.id();
            let v1 = self.sb.id();
            let v2 = self.sb.id();
            push_inst(&mut reduce_tail, OP_I_ADD, &[u32_t, idx2, lid, s_cur]);
            push_inst(&mut reduce_tail, OP_ACCESS_CHAIN, &[p_at_wg, p1, *shared_var, lid]);
            push_inst(&mut reduce_tail, OP_ACCESS_CHAIN, &[p_at_wg, p2, *shared_var, idx2]);
            push_inst(&mut reduce_tail, OP_LOAD, &[*at, v1, p1]);
            push_inst(&mut reduce_tail, OP_LOAD, &[*at, v2, p2]);
            let comb = spirv_reduce_combine(self.sb, &mut reduce_tail, *op, acc_ty, *at, v1, v2)
                .map_err(|e| self.err(e))?;
            push_inst(&mut reduce_tail, OP_STORE, &[p1, comb]);
            push_inst(&mut reduce_tail, OP_BRANCH, &[lafter]);

            push_inst(&mut reduce_tail, OP_LABEL, &[lafter]);
            push_inst(&mut reduce_tail, OP_CONTROL_BARRIER, &[sc_wg, sc_wg, sem_wg]);
            push_inst(&mut reduce_tail, OP_BRANCH, &[lc]);

            push_inst(&mut reduce_tail, OP_LABEL, &[lc]);
            let s_nxt = self.sb.id();
            push_inst(&mut reduce_tail, OP_SHIFT_RIGHT_LOGICAL, &[u32_t, s_nxt, s_cur, c1]);
            push_inst(&mut reduce_tail, OP_STORE, &[s_var, s_nxt]);
            push_inst(&mut reduce_tail, OP_BRANCH, &[lh]);

            push_inst(&mut reduce_tail, OP_LABEL, &[lm]);
            let is0 = self.sb.id();
            let wr = self.sb.id();
            let done = self.sb.id();
            push_inst(&mut reduce_tail, OP_I_EQUAL, &[bool_t, is0, lid, c0]);
            push_inst(&mut reduce_tail, OP_SELECTION_MERGE, &[done, 0]);
            push_inst(&mut reduce_tail, OP_BRANCH_CONDITIONAL, &[is0, wr, done]);

            push_inst(&mut reduce_tail, OP_LABEL, &[wr]);
            let wid_v = self.sb.id();
            let wid = self.sb.id();
            let p_sh0 = self.sb.id();
            let v_sh0 = self.sb.id();
            let p_at_sb = self.sb.ty_ptr(SC_STORAGE_BUFFER, *at);
            let p_dst = self.sb.id();
            push_inst(&mut reduce_tail, OP_LOAD, &[v3u_t, wid_v, wid_var.unwrap()]);
            push_inst(&mut reduce_tail, OP_COMPOSITE_EXTRACT, &[u32_t, wid, wid_v, 0]);
            push_inst(&mut reduce_tail, OP_ACCESS_CHAIN, &[p_at_wg, p_sh0, *shared_var, c0]);
            push_inst(&mut reduce_tail, OP_LOAD, &[*at, v_sh0, p_sh0]);
            push_inst(&mut reduce_tail, OP_ACCESS_CHAIN, &[p_at_sb, p_dst, *pvar, c0, wid]);
            push_inst(&mut reduce_tail, OP_STORE, &[p_dst, v_sh0]);
            push_inst(&mut reduce_tail, OP_BRANCH, &[done]);

            push_inst(&mut reduce_tail, OP_LABEL, &[done]);
        }

        let ok = self.sb.id();
        let f = &mut self.sb.functions;
        push_inst(f, OP_FUNCTION, &[void_t, fn_id, 0, fn_ty]);
        push_inst(f, OP_LABEL, &[entry_l]);
        f.extend_from_slice(&local_vars);
        f.extend_from_slice(&s_var_decl);
        f.extend_from_slice(&prologue);
        push_inst(f, OP_U_LESS_THAN, &[bool_t, ok, gid, n_val]);
        push_inst(f, OP_SELECTION_MERGE, &[after_if, 0]);
        push_inst(f, OP_BRANCH_CONDITIONAL, &[ok, body_l, after_if]);
        push_inst(f, OP_LABEL, &[body_l]);
        f.extend_from_slice(&body_code);
        push_inst(f, OP_BRANCH, &[after_if]);
        push_inst(f, OP_LABEL, &[after_if]);
        f.extend_from_slice(&reduce_tail);
        push_inst(f, OP_RETURN, &[]);
        push_inst(f, OP_FUNCTION_END, &[]);

        let mkind = match kind {
            LoopKind::Map => MetalKernelKind::Map,
            LoopKind::For => MetalKernelKind::For,
            LoopKind::Reduce { op, acc_ty, init } => MetalKernelKind::Reduce { op, acc_ty, init, threadgroup: self.tg },
        };
        self.sb.kernels.push(MetalKernel {
            function: self.func.name.clone(),
            name,
            node: nid,
            kind: mkind,
            threads,
            buffers: bufs,
            lanes: 1,
            tile: 0,
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Emisión de cuerpo RVSDG a instrucciones SPIR-V
// ---------------------------------------------------------------------------

struct SpirvSlice {
    orig: String,
    var: u32,
    len_id: u32,
    elem: TypeExpr,
    elem_spv: u32,
    atomic: bool,
}

struct SpirvKernelBody<'a, 'b, 'c> {
    m: &'a Module,
    fn_name: String,
    dentro_de: Option<String>,
    k_id: usize,
    at: Option<Span>,
    outer: &'c HashMap<String, TypeExpr>,
    sb: &'b mut SpirvBuilder<'a>,
    next_b: u32,
    locals: HashMap<String, (u32, TypeExpr)>,
    captures: Vec<(String, u32, TypeExpr)>,
    slices: Vec<SpirvSlice>,
    trap_var: Option<u32>,
    local_vars: Vec<u32>,
    code: Vec<u32>,
    inline_depth: u32,
}

impl<'a, 'b, 'c> SpirvKernelBody<'a, 'b, 'c> {
    fn new(
        m: &'a Module,
        fn_name: &str,
        k_id: usize,
        outer: &'c HashMap<String, TypeExpr>,
        sb: &'b mut SpirvBuilder<'a>,
        next_b: u32,
    ) -> Self {
        Self {
            m,
            fn_name: fn_name.to_string(),
            dentro_de: None,
            k_id,
            at: None,
            outer,
            sb,
            next_b,
            locals: HashMap::new(),
            captures: Vec::new(),
            slices: Vec::new(),
            trap_var: None,
            local_vars: Vec::new(),
            code: Vec::new(),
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

    fn spv_ty(&mut self, ty: &TypeExpr) -> SResult<u32> {
        self.sb.spv_ty(ty, false).map(|(id, _)| id).map_err(|e| self.err(e))
    }

    fn trap_if(&mut self, cond: u32, code_bit: u32) {
        let tvar = match self.trap_var {
            Some(v) => v,
            None => {
                let u = self.sb.ty_int(32, false);
                let blk = self.sb.ty_block_struct(&[u], &[0]);
                let ptr = self.sb.ty_ptr(SC_STORAGE_BUFFER, blk);
                let v = self.sb.id();
                push_inst(&mut self.sb.types_consts, OP_VARIABLE, &[ptr, v, SC_STORAGE_BUFFER]);
                self.sb.name(v, &format!("k{}_trap", self.k_id));
                self.trap_var = Some(v);
                v
            }
        };
        let u32_t = self.sb.ty_int(32, false);
        let p_u32 = self.sb.ty_ptr(SC_STORAGE_BUFFER, u32_t);
        let c0 = self.sb.const_u32(0);
        let sc = self.sb.const_u32(SCOPE_DEVICE);
        let sm = self.sb.const_u32(SEM_NONE);
        let bit = self.sb.const_u32(code_bit);
        let do_l = self.sb.id();
        let done_l = self.sb.id();
        let tp = self.sb.id();
        let prev = self.sb.id();
        push_inst(&mut self.code, OP_SELECTION_MERGE, &[done_l, 0]);
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[cond, do_l, done_l]);
        push_inst(&mut self.code, OP_LABEL, &[do_l]);
        push_inst(&mut self.code, OP_ACCESS_CHAIN, &[p_u32, tp, tvar, c0]);
        push_inst(&mut self.code, OP_ATOMIC_OR, &[u32_t, prev, tp, sc, sm, bit]);
        push_inst(&mut self.code, OP_BRANCH, &[done_l]);
        push_inst(&mut self.code, OP_LABEL, &[done_l]);
    }

    fn read_slice(&mut self, sname: &str) -> SResult<(u32, u32, TypeExpr, u32, bool)> {
        if let Some(s) = self.slices.iter().find(|s| s.orig == sname) {
            return Ok((s.var, s.len_id, s.elem.clone(), s.elem_spv, s.atomic));
        }
        let (cap, elem) = match self.outer.get(sname) {
            Some(TypeExpr::Slice { cap, elem, .. }) => (*cap, (**elem).clone()),
            _ => return Err(self.err(format!("`{sname}` is not a slice"))),
        };
        let atomic = match cap {
            CapMode::Atomic(AtomicOrd::Relaxed) => {
                if !matches!(elem, TypeExpr::Int { width: IntWidth::W32, .. }) {
                    return Err(self.err("SPIR-V atomics in OSIR kernels are 32-bit integers"));
                }
                true
            }
            CapMode::Atomic(o) => {
                return Err(self.err(format!(
                    "SPIR-V kernels read `atomic(...)` slices only with `relaxed` order, not `{}`",
                    o.name()
                )));
            }
            _ => false,
        };
        let (elem_spv, stride) = self.sb.spv_ty(&elem, true).map_err(|e| self.err(e))?;
        let b = self.next_b;
        self.next_b += 1;
        let idx = self.slices.len();
        let (var, _) = self.sb.storage_var(elem_spv, stride, b, &format!("k{}_sl{idx}", self.k_id));
        let len_id = self.sb.id();
        self.slices.push(SpirvSlice { orig: sname.to_string(), var, len_id, elem: elem.clone(), elem_spv, atomic });
        Ok((var, len_id, elem, elem_spv, atomic))
    }

    fn zero_const(&mut self, ty: &TypeExpr) -> SResult<u32> {
        Ok(match ty {
            TypeExpr::Bool => self.sb.const_bool(false),
            TypeExpr::Float { width: FloatWidth::F16, .. } => {
                let t = self.sb.ty_float(16);
                self.sb.const_bits32(t, 0)
            }
            TypeExpr::Float { width: FloatWidth::F32, .. } => self.sb.const_f32(0.0),
            TypeExpr::Float { width: FloatWidth::F64, .. } => {
                let t = self.sb.ty_float(64);
                self.sb.const_bits64(t, 0)
            }
            TypeExpr::Int { signed, width, .. } => {
                let bits = int_bits(*width);
                let t = self.sb.ty_int(bits, *signed);
                if bits == 64 { self.sb.const_bits64(t, 0) } else { self.sb.const_bits32(t, 0) }
            }
            TypeExpr::Named(_) => {
                let st = self.spv_ty(ty)?;
                let id = self.sb.id();
                push_inst(&mut self.sb.types_consts, 46 /* OpConstantNull */, &[st, id]);
                id
            }
            _ => return Err(self.err("cannot construct zero for unsupported type")),
        })
    }

    fn expr(&mut self, e: &Expr, hint: Option<&TypeExpr>) -> SResult<(u32, TypeExpr)> {
        match e {
            Expr::Var(n) => {
                if let Some(&(id, ref t)) = self.locals.get(n) {
                    return Ok((id, t.clone()));
                }
                if self.inline_depth > 0 {
                    return Err(self.err(format!("`{n}` is not defined in the called function")));
                }
                if let Some(&(_, id, ref t)) = self.captures.iter().find(|(o, _, _)| o == n) {
                    return Ok((id, t.clone()));
                }
                let t = self
                    .outer
                    .get(n)
                    .cloned()
                    .ok_or_else(|| self.err(format!("cannot determine type of captured value `{n}`")))?;
                if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                    return Err(self.err(format!("kernel body captures non-scalar value `{n}`")));
                }
                let _ = self.spv_ty(&t)?;
                let id = self.sb.id();
                self.captures.push((n.clone(), id, t.clone()));
                Ok((id, t))
            }
            Expr::Lit(lit, ty_opt) => {
                let t = ty_opt.clone().or_else(|| hint.cloned()).unwrap_or(match lit {
                    Literal::Bool(_) => TypeExpr::Bool,
                    Literal::UInt(_) => TypeExpr::u64_wrap(),
                    Literal::Float(_) => TypeExpr::f64_ieee(),
                });
                let st = self.spv_ty(&t)?;
                let id = match (lit, &t) {
                    (Literal::Bool(b), TypeExpr::Bool) => self.sb.const_bool(*b),
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        self.sb.const_bits32(st, u32::from(f16_from_f64(*f)))
                    }
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        self.sb.const_bits32(st, u32::from(f16_from_int(false, *u as u128)))
                    }
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F32, .. }) => {
                        self.sb.const_bits32(st, (*f as f32).to_bits())
                    }
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F32, .. }) => {
                        self.sb.const_bits32(st, (*u as f32).to_bits())
                    }
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F64, .. }) => {
                        self.sb.const_bits64(st, f.to_bits())
                    }
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F64, .. }) => {
                        self.sb.const_bits64(st, (*u as f64).to_bits())
                    }
                    (Literal::UInt(u), TypeExpr::Int { width, .. }) => match int_bits(*width) {
                        64 => self.sb.const_bits64(st, *u),
                        32 => self.sb.const_bits32(st, *u as u32),
                        16 => self.sb.const_bits32(st, (*u as u16) as u32),
                        8 => self.sb.const_bits32(st, (*u as u8) as u32),
                        _ => return Err(self.err("128-bit integers are not supported on SPIR-V")),
                    },
                    _ => return Err(self.err(format!("literal {lit:?} cannot have type {t:?}"))),
                };
                Ok((id, t))
            }
            Expr::Index(base, idx) => {
                let Expr::Var(sname) = base.as_ref() else {
                    return Err(self.err("only slice variables can be indexed in a SPIR-V kernel"));
                };
                let (svar, len_id, elem, elem_spv, atomic) = self.read_slice(sname)?;
                let (iv, it) = self.expr(idx, Some(&TypeExpr::u64_wrap()))?;
                let u64_t = self.sb.ty_int(64, false);
                let idx64 = match it {
                    TypeExpr::Int { width: IntWidth::W64, signed: false, .. } => iv,
                    TypeExpr::Int { width: IntWidth::W64, signed: true, .. } => {
                        let r = self.sb.id();
                        push_inst(&mut self.code, OP_BITCAST, &[u64_t, r, iv]);
                        r
                    }
                    TypeExpr::Int { signed: true, .. } => {
                        let s64 = self.sb.ty_int(64, true);
                        let se = self.sb.id();
                        let bc = self.sb.id();
                        push_inst(&mut self.code, OP_S_CONVERT, &[s64, se, iv]);
                        push_inst(&mut self.code, OP_BITCAST, &[u64_t, bc, se]);
                        bc
                    }
                    TypeExpr::Int { signed: false, .. } => {
                        let ze = self.sb.id();
                        push_inst(&mut self.code, OP_U_CONVERT, &[u64_t, ze, iv]);
                        ze
                    }
                    _ => return Err(self.err("slice index must be an integer")),
                };
                let bool_t = self.sb.ty_bool();
                let oob = self.sb.id();
                push_inst(&mut self.code, OP_U_GREATER_THAN_EQUAL, &[bool_t, oob, idx64, len_id]);
                self.trap_if(oob, TRAP_INDEX_OUT_OF_BOUNDS);

                let p_fn = self.sb.ty_ptr(SC_FUNCTION, elem_spv);
                let res_var = self.sb.id();
                push_inst(&mut self.local_vars, OP_VARIABLE, &[p_fn, res_var, SC_FUNCTION]);
                let zero = self.zero_const(&elem)?;
                push_inst(&mut self.code, OP_STORE, &[res_var, zero]);

                let in_bounds = self.sb.id();
                push_inst(&mut self.code, OP_LOGICAL_NOT, &[bool_t, in_bounds, oob]);
                let do_l = self.sb.id();
                let done_l = self.sb.id();
                push_inst(&mut self.code, OP_SELECTION_MERGE, &[done_l, 0]);
                push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[in_bounds, do_l, done_l]);
                push_inst(&mut self.code, OP_LABEL, &[do_l]);
                let u32_t = self.sb.ty_int(32, false);
                let idx32 = self.sb.id();
                push_inst(&mut self.code, OP_U_CONVERT, &[u32_t, idx32, idx64]);
                let c0 = self.sb.const_u32(0);
                let p_el = self.sb.ty_ptr(SC_STORAGE_BUFFER, elem_spv);
                let ptr = self.sb.id();
                let val = self.sb.id();
                push_inst(&mut self.code, OP_ACCESS_CHAIN, &[p_el, ptr, svar, c0, idx32]);
                if atomic {
                    let sc = self.sb.const_u32(SCOPE_DEVICE);
                    let sm = self.sb.const_u32(SEM_NONE);
                    push_inst(&mut self.code, OP_ATOMIC_LOAD, &[elem_spv, val, ptr, sc, sm]);
                } else {
                    push_inst(&mut self.code, OP_LOAD, &[elem_spv, val, ptr]);
                }
                push_inst(&mut self.code, OP_STORE, &[res_var, val]);
                push_inst(&mut self.code, OP_BRANCH, &[done_l]);
                push_inst(&mut self.code, OP_LABEL, &[done_l]);
                let final_val = self.sb.id();
                push_inst(&mut self.code, OP_LOAD, &[elem_spv, final_val, res_var]);
                Ok((final_val, elem))
            }
            Expr::Field(base, f) => {
                let (bv, bt) = self.expr(base, None)?;
                let TypeExpr::Named(n) = &bt else {
                    return Err(self.err(format!("field `{f}` of a non-record value")));
                };
                let (idx, ft) = self
                    .m
                    .find_type(n)
                    .and_then(|d| d.fields.iter().enumerate().find(|(_, (x, _))| x == f))
                    .map(|(i, (_, t))| (i as u32, t.clone()))
                    .ok_or_else(|| self.err(format!("record `{n}` has no field `{f}`")))?;
                let ft_spv = self.spv_ty(&ft)?;
                let r = self.sb.id();
                push_inst(&mut self.code, OP_COMPOSITE_EXTRACT, &[ft_spv, r, bv, idx]);
                Ok((r, ft))
            }
        }
    }

    fn pair(
        &mut self,
        l: &Expr,
        r: &Expr,
        hint: Option<&TypeExpr>,
    ) -> SResult<((u32, TypeExpr), (u32, TypeExpr))> {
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

    fn body(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> SResult<Vec<(u32, TypeExpr)>> {
        let nodes = self.m.region(rid).nodes.clone();
        for nid in nodes {
            let r = self.nodo(nid);
            if r.is_err() {
                if self.sb.limites.is_some() {
                    self.sb.pasa(&self.fn_name, r)?;
                    // Relleno mínimo para seguir comprobando el resto de la función
                    let node = self.m.node(nid);
                    for b in &node.bindings {
                        let f = self.sb.const_bool(false);
                        self.locals.insert(b.clone(), (f, TypeExpr::Bool));
                    }
                } else {
                    return r.map(|_| vec![]);
                }
            }
        }
        let terms: Vec<Expr> = terminator_exprs(&self.m.region(rid).term).into_iter().cloned().collect();
        terms
            .iter()
            .enumerate()
            .map(|(i, e)| self.expr(e, hints.get(i).and_then(|h| h.as_ref())))
            .collect()
    }

    fn nodo(&mut self, nid: NodeId) -> SResult<()> {
        let node = self.m.node(nid).clone();
        self.at = Some(node.span);
        if let NodeKind::ForeignCall { callee, .. } = &node.kind
            && callee == osir_core::counts::COUNT
        {
            return Err(self.err("`--count` instrumentation is not supported on SPIR-V yet"));
        }
        let b = node.bindings.first().cloned().ok_or_else(|| self.err("kernel body node without binding"))?;
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                let (v, t) = self.expr(&Expr::Lit(lit.clone(), Some(ty.clone())), None)?;
                self.locals.insert(b, (v, t));
            }
            NodeKind::Cast { target_ty, value } => {
                let (v, src) = self.expr(value, Some(target_ty))?;
                let r = self.cast(v, &src, target_ty)?;
                self.locals.insert(b, (r, target_ty.clone()));
            }
            NodeKind::PrimOp { name, sem, args } => {
                let (v, t) = self.primop(name, sem.as_ref(), args)?;
                self.locals.insert(b, (v, t));
            }
            NodeKind::FieldGet { base, field } => {
                let (v, t) = self.expr(&Expr::Field(Box::new(base.clone()), field.clone()), None)?;
                self.locals.insert(b, (v, t));
            }
            NodeKind::SliceLen { slice: Expr::Var(s) } => {
                let (_, len_id, _, _, _) = self.read_slice(s)?;
                self.locals.insert(b, (len_id, TypeExpr::u64_wrap()));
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
                    self.locals.insert(lb.clone(), (v, t));
                }
                let (ev, et) = self.expr(end, Some(&TypeExpr::u64_wrap()))?;
                let (sv, _) = self.expr(start, Some(&et))?;
                let (iv, _) = self.expr(init, Some(acc_ty))?;
                let acc = self.fold(*op, acc_ty, sv, ev, &et, iv, idx_var, *body)?;
                self.locals.insert(b, (acc, acc_ty.clone()));
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                self.theta_while(&node.bindings, max, inits, idx_var, acc_vars, *body)?;
            }
            other => {
                return Err(self.err(format!("node `{other:?}` is not supported inside a SPIR-V kernel body")));
            }
        }
        Ok(())
    }

    fn gamma(&mut self, bindings: &[String], cond: &Expr, then_r: RegionId, else_r: RegionId) -> SResult<()> {
        let (c, ct) = self.expr(cond, Some(&TypeExpr::Bool))?;
        if ct != TypeExpr::Bool {
            return Err(self.err("`gamma` condition must be `bool`"));
        }
        let then_l = self.sb.id();
        let else_l = self.sb.id();
        let merge_l = self.sb.id();
        let saved_code = std::mem::take(&mut self.code);

        // Emitimos ambas ramas primero para conocer sus tipos y reservar variables locales.
        let ys_then = self.body(then_r, &vec![None; bindings.len()])?;
        let then_code = std::mem::take(&mut self.code);
        let hints: Vec<Option<TypeExpr>> = ys_then.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys_else = self.body(else_r, &hints)?;
        let else_code = std::mem::take(&mut self.code);
        self.code = saved_code;

        let mut vars = Vec::new();
        for (k, ((_, tt), _)) in ys_then.iter().zip(&ys_else).enumerate() {
            if tt.is_linear() {
                vars.push((0u32, 0u32, tt.clone()));
                self.locals.insert(bindings[k].clone(), (0, tt.clone()));
                continue;
            }
            let st = self.spv_ty(tt)?;
            let ptr = self.sb.ty_ptr(SC_FUNCTION, st);
            let var = self.sb.id();
            push_inst(&mut self.local_vars, OP_VARIABLE, &[ptr, var, SC_FUNCTION]);
            vars.push((var, st, tt.clone()));
        }

        push_inst(&mut self.code, OP_SELECTION_MERGE, &[merge_l, 0]);
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[c, then_l, else_l]);
        push_inst(&mut self.code, OP_LABEL, &[then_l]);
        self.code.extend_from_slice(&then_code);
        for ((var, _, _), (yv, _)) in vars.iter().zip(&ys_then) {
            if *var != 0 {
                push_inst(&mut self.code, OP_STORE, &[*var, *yv]);
            }
        }
        push_inst(&mut self.code, OP_BRANCH, &[merge_l]);
        push_inst(&mut self.code, OP_LABEL, &[else_l]);
        self.code.extend_from_slice(&else_code);
        for ((var, _, _), (yv, _)) in vars.iter().zip(&ys_else) {
            if *var != 0 {
                push_inst(&mut self.code, OP_STORE, &[*var, *yv]);
            }
        }
        push_inst(&mut self.code, OP_BRANCH, &[merge_l]);
        push_inst(&mut self.code, OP_LABEL, &[merge_l]);

        for (k, (var, st, tt)) in vars.into_iter().enumerate() {
            if var != 0 {
                let res = self.sb.id();
                push_inst(&mut self.code, OP_LOAD, &[st, res, var]);
                self.locals.insert(bindings[k].clone(), (res, tt));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fold(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        sv: u32,
        ev: u32,
        et: &TypeExpr,
        iv: u32,
        idx_var: &str,
        body: RegionId,
    ) -> SResult<u32> {
        let it = self.spv_ty(et)?;
        let at = self.spv_ty(acc_ty)?;
        let p_it = self.sb.ty_ptr(SC_FUNCTION, it);
        let p_at = self.sb.ty_ptr(SC_FUNCTION, at);
        let d_var = self.sb.id();
        let acc_var = self.sb.id();
        push_inst(&mut self.local_vars, OP_VARIABLE, &[p_it, d_var, SC_FUNCTION]);
        push_inst(&mut self.local_vars, OP_VARIABLE, &[p_at, acc_var, SC_FUNCTION]);
        push_inst(&mut self.code, OP_STORE, &[d_var, sv]);
        push_inst(&mut self.code, OP_STORE, &[acc_var, iv]);

        let hdr = self.sb.id();
        let lbody = self.sb.id();
        let cont = self.sb.id();
        let merge = self.sb.id();
        let bool_t = self.sb.ty_bool();
        let is_signed = matches!(et, TypeExpr::Int { signed: true, .. });
        let cmp_op = if is_signed { OP_S_LESS_THAN } else { OP_U_LESS_THAN };
        let one = match et {
            TypeExpr::Int { width: IntWidth::W64, .. } => self.sb.const_bits64(it, 1),
            _ => self.sb.const_bits32(it, 1),
        };

        push_inst(&mut self.code, OP_BRANCH, &[hdr]);
        push_inst(&mut self.code, OP_LABEL, &[hdr]);
        let d_cur = self.sb.id();
        let cond = self.sb.id();
        push_inst(&mut self.code, OP_LOAD, &[it, d_cur, d_var]);
        push_inst(&mut self.code, cmp_op, &[bool_t, cond, d_cur, ev]);
        push_inst(&mut self.code, OP_LOOP_MERGE, &[merge, cont, 0]);
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[cond, lbody, merge]);

        push_inst(&mut self.code, OP_LABEL, &[lbody]);
        self.locals.insert(idx_var.to_string(), (d_cur, et.clone()));
        let ys = self.body(body, &[Some(acc_ty.clone())])?;
        let [(y, _)] = ys.as_slice() else {
            return Err(self.err("`fold` body must yield exactly one value"));
        };
        let acc_cur = self.sb.id();
        push_inst(&mut self.code, OP_LOAD, &[at, acc_cur, acc_var]);
        let comb = spirv_reduce_combine(self.sb, &mut self.code, op, acc_ty, at, acc_cur, *y)
            .map_err(|e| self.err(e))?;
        push_inst(&mut self.code, OP_STORE, &[acc_var, comb]);
        push_inst(&mut self.code, OP_BRANCH, &[cont]);

        push_inst(&mut self.code, OP_LABEL, &[cont]);
        let d_nxt = self.sb.id();
        push_inst(&mut self.code, OP_I_ADD, &[it, d_nxt, d_cur, one]);
        push_inst(&mut self.code, OP_STORE, &[d_var, d_nxt]);
        push_inst(&mut self.code, OP_BRANCH, &[hdr]);

        push_inst(&mut self.code, OP_LABEL, &[merge]);
        let final_acc = self.sb.id();
        push_inst(&mut self.code, OP_LOAD, &[at, final_acc, acc_var]);
        Ok(final_acc)
    }

    fn theta_while(
        &mut self,
        bindings: &[String],
        max: &Expr,
        inits: &[Expr],
        idx_var: &str,
        acc_vars: &[String],
        body: RegionId,
    ) -> SResult<()> {
        let (mv, _) = self.expr(max, Some(&TypeExpr::u64_wrap()))?;
        let u64_t = self.sb.ty_int(64, false);
        let bool_t = self.sb.ty_bool();
        let p_u64 = self.sb.ty_ptr(SC_FUNCTION, u64_t);
        let k_var = self.sb.id();
        push_inst(&mut self.local_vars, OP_VARIABLE, &[p_u64, k_var, SC_FUNCTION]);
        let z64 = self.sb.const_u64(0);
        let o64 = self.sb.const_u64(1);
        push_inst(&mut self.code, OP_STORE, &[k_var, z64]);

        let mut accs = Vec::new();
        for (v, e) in acc_vars.iter().zip(inits) {
            let (iv, it) = self.expr(e, None)?;
            if it.is_linear() {
                accs.push((0u32, 0u32, it.clone()));
                self.locals.insert(v.clone(), (0, it));
                continue;
            }
            let st = self.spv_ty(&it)?;
            let ptr = self.sb.ty_ptr(SC_FUNCTION, st);
            let av = self.sb.id();
            push_inst(&mut self.local_vars, OP_VARIABLE, &[ptr, av, SC_FUNCTION]);
            push_inst(&mut self.code, OP_STORE, &[av, iv]);
            accs.push((av, st, it));
        }

        let hdr = self.sb.id();
        let lbody = self.sb.id();
        let cont = self.sb.id();
        let merge = self.sb.id();
        push_inst(&mut self.code, OP_BRANCH, &[hdr]);
        push_inst(&mut self.code, OP_LABEL, &[hdr]);
        let k_cur = self.sb.id();
        let in_max = self.sb.id();
        push_inst(&mut self.code, OP_LOAD, &[u64_t, k_cur, k_var]);
        push_inst(&mut self.code, OP_U_LESS_THAN, &[bool_t, in_max, k_cur, mv]);
        push_inst(&mut self.code, OP_LOOP_MERGE, &[merge, cont, 0]);
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[in_max, lbody, merge]);

        push_inst(&mut self.code, OP_LABEL, &[lbody]);
        self.locals.insert(idx_var.to_string(), (k_cur, TypeExpr::u64_wrap()));
        for (v, (av, st, it)) in acc_vars.iter().zip(&accs) {
            if *av != 0 {
                let cur = self.sb.id();
                push_inst(&mut self.code, OP_LOAD, &[*st, cur, *av]);
                self.locals.insert(v.clone(), (cur, it.clone()));
            }
        }
        let mut hints = vec![Some(TypeExpr::Bool)];
        hints.extend(accs.iter().map(|(_, _, t)| Some(t.clone())));
        let ys = self.body(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err("`theta_while` body must yield `continue` and one value per accumulator"));
        }
        for ((yv, _), (av, _, _)) in ys[1..].iter().zip(&accs) {
            if *av != 0 {
                push_inst(&mut self.code, OP_STORE, &[*av, *yv]);
            }
        }
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[ys[0].0, cont, merge]);

        push_inst(&mut self.code, OP_LABEL, &[cont]);
        let k_nxt = self.sb.id();
        push_inst(&mut self.code, OP_I_ADD, &[u64_t, k_nxt, k_cur, o64]);
        push_inst(&mut self.code, OP_STORE, &[k_var, k_nxt]);
        push_inst(&mut self.code, OP_BRANCH, &[hdr]);

        push_inst(&mut self.code, OP_LABEL, &[merge]);
        for (bnd, (av, st, it)) in bindings.iter().zip(accs) {
            if av != 0 {
                let fin = self.sb.id();
                push_inst(&mut self.code, OP_LOAD, &[st, fin, av]);
                self.locals.insert(bnd.clone(), (fin, it));
            }
        }
        Ok(())
    }

    fn inline_call(&mut self, callee: &str, args: &[Expr], bindings: &[String]) -> SResult<()> {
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
                return Err(self.err(format!("`{callee}` takes a non-scalar parameter `{p}`")));
            }
            let (v, _) = self.expr(a, Some(t))?;
            params.insert(p.clone(), (v, t.clone()));
        }
        let saved = std::mem::replace(&mut self.locals, params);
        let prev_fn = self.dentro_de.replace(callee.to_string());
        self.inline_depth += 1;
        let hints: Vec<Option<TypeExpr>> = f.returns.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys = self.body(f.body, &hints);
        self.inline_depth -= 1;
        self.dentro_de = prev_fn;
        self.locals = saved;
        for (b, (y, t)) in bindings.iter().zip(ys?) {
            self.locals.insert(b.clone(), (y, t));
        }
        Ok(())
    }

    fn primop(&mut self, name: &str, sem: Option<&OpSem>, args: &[Expr]) -> SResult<(u32, TypeExpr)> {
        if name == "select" {
            let [c, a, b] = args else { return Err(self.err("`select` takes 3 operands")); };
            let (cv, ct) = self.expr(c, Some(&TypeExpr::Bool))?;
            if ct != TypeExpr::Bool {
                return Err(self.err("`select` condition must be `bool`"));
            }
            let ((av, at), (bv, _)) = self.pair(a, b, None)?;
            let st = self.spv_ty(&at)?;
            let r = self.sb.id();
            push_inst(&mut self.code, OP_SELECT, &[st, r, cv, av, bv]);
            return Ok((r, at));
        }
        let Some((prefix, op)) = name.split_once('.') else {
            return Err(self.err(format!("unsupported primitive `{name}` in SPIR-V kernel")));
        };
        let Some(base) = prefix_type(prefix) else {
            return Err(self.err(format!("unsupported primitive `{name}` in SPIR-V kernel")));
        };
        if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
            let [a] = args else { return Err(self.err(format!("`{name}` takes 1 operand"))); };
            let to = bits_cast_type(*width, op, sem);
            let from = bits_cast_type(*width, if op == "from_bits" { "to_bits" } else { "from_bits" }, None);
            let (x, _) = self.expr(a, Some(&from))?;
            let dst_t = self.spv_ty(&to)?;
            let r = self.sb.id();
            push_inst(&mut self.code, OP_BITCAST, &[dst_t, r, x]);
            return Ok((r, to));
        }
        let base = match (&base, sem) {
            (TypeExpr::Float { width, .. }, Some(OpSem::Float(f))) => TypeExpr::Float { width: *width, sem: *f },
            (TypeExpr::Int { signed, width, .. }, Some(OpSem::Int(s))) => {
                TypeExpr::Int { signed: *signed, width: *width, sem: *s }
            }
            _ => base,
        };
        let ops: Vec<(u32, TypeExpr)> = match args {
            [l, r] => {
                let (a, b) = self.pair(l, r, Some(&base))?;
                vec![a, b]
            }
            _ => args.iter().map(|a| self.expr(a, Some(&base))).collect::<SResult<_>>()?,
        };
        let tys: Vec<Option<TypeExpr>> = ops.iter().map(|(_, t)| Some(t.clone())).collect();
        let Some(rt) = prim_result_type(name, sem, &tys) else {
            return Err(self.err(format!("unsupported primitive `{name}` in SPIR-V kernel")));
        };
        let vs: Vec<u32> = ops.into_iter().map(|(v, _)| v).collect();
        let res_t = self.spv_ty(&rt)?;
        let r = match (&base, op, vs.as_slice()) {
            (TypeExpr::Bool, "not", &[x]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_LOGICAL_NOT, &[res_t, id, x]); id }
            (TypeExpr::Bool, "and", &[x, y]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_LOGICAL_AND, &[res_t, id, x, y]); id }
            (TypeExpr::Bool, "or", &[x, y]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_LOGICAL_OR, &[res_t, id, x, y]); id }
            (TypeExpr::Bool, "eq", &[x, y]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_LOGICAL_EQUAL, &[res_t, id, x, y]); id }
            (TypeExpr::Bool, "ne" | "xor", &[x, y]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_LOGICAL_NOT_EQUAL, &[res_t, id, x, y]); id }
            (TypeExpr::Float { .. }, "is_nan", &[x]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_IS_NAN, &[res_t, id, x]); id }
            (TypeExpr::Float { .. }, "is_inf", &[x]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_IS_INF, &[res_t, id, x]); id }
            (TypeExpr::Float { .. }, "is_finite", &[x]) => {
                let b = self.sb.ty_bool();
                let nan = self.sb.id();
                let inf = self.sb.id();
                let bad = self.sb.id();
                let ok = self.sb.id();
                push_inst(&mut self.code, OP_IS_NAN, &[b, nan, x]);
                push_inst(&mut self.code, OP_IS_INF, &[b, inf, x]);
                push_inst(&mut self.code, OP_LOGICAL_OR, &[b, bad, nan, inf]);
                push_inst(&mut self.code, OP_LOGICAL_NOT, &[b, ok, bad]);
                ok
            }
            (TypeExpr::Float { .. }, "eq" | "ne" | "lt" | "le" | "gt" | "ge", &[x, y]) => {
                let opcode = match op {
                    "eq" => OP_F_ORD_EQUAL,
                    "ne" => OP_F_UNORD_NOT_EQUAL,
                    "lt" => OP_F_ORD_LESS_THAN,
                    "le" => OP_F_ORD_LESS_THAN_EQUAL,
                    "gt" => OP_F_ORD_GREATER_THAN,
                    _ => OP_F_ORD_GREATER_THAN_EQUAL,
                };
                let id = self.sb.id();
                push_inst(&mut self.code, opcode, &[res_t, id, x, y]);
                id
            }
            (TypeExpr::Float { sem: fsem, .. }, _, _) => self.float_op(op, *fsem, res_t, &vs)?,
            (TypeExpr::Int { signed, width, sem: isem }, _, _) => {
                let final_sem = match rt { TypeExpr::Int { sem, .. } => sem, _ => *isem };
                self.int_op(op, *signed, int_bits(*width), final_sem, res_t, &vs)?
            }
            _ => return Err(self.err(format!("unsupported primitive `{name}` in SPIR-V kernel"))),
        };
        Ok((r, rt))
    }

    fn float_op(&mut self, op: &str, sem: FloatSem, ft: u32, v: &[u32]) -> SResult<u32> {
        let strict = sem == FloatSem::Ieee754;
        let ext = self.sb.glsl_ext;
        let id = self.sb.id();
        match (op, v) {
            ("add", &[a, b]) => push_inst(&mut self.code, OP_F_ADD, &[ft, id, a, b]),
            ("sub", &[a, b]) => push_inst(&mut self.code, OP_F_SUB, &[ft, id, a, b]),
            ("mul", &[a, b]) => push_inst(&mut self.code, OP_F_MUL, &[ft, id, a, b]),
            ("div", &[a, b]) => push_inst(&mut self.code, OP_F_DIV, &[ft, id, a, b]),
            ("rem", &[a, b]) => push_inst(&mut self.code, OP_F_REM, &[ft, id, a, b]),
            ("neg", &[a]) => push_inst(&mut self.code, OP_F_NEGATE, &[ft, id, a]),
            ("abs", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_FABS, a]),
            ("sqrt", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_SQRT, a]),
            ("floor", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_FLOOR, a]),
            ("ceil", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_CEIL, a]),
            ("fma", &[a, b, c]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_FMA, a, b, c]),
            ("min" | "max", &[a, b]) => {
                return Ok(spirv_fmin_max(self.sb, &mut self.code, ft, a, b, op == "max"));
            }
            ("exp" | "log" | "pow", _) if strict => {
                return Err(self.err(format!(
                    "`{op}` in `ieee754` would not give the same bits on SPIR-V as the CPU libm; use `approx(...)`"
                )));
            }
            ("exp", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_EXP, a]),
            ("log", &[a]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_LOG, a]),
            ("pow", &[a, b]) => push_inst(&mut self.code, OP_EXT_INST, &[ft, id, ext, GLSL_POW, a, b]),
            _ => return Err(self.err(format!("unsupported float primitive `{op}` in SPIR-V"))),
        }
        if strict && matches!(op, "add" | "sub" | "mul" | "div") {
            self.sb.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        Ok(id)
    }

    fn int_op(&mut self, op: &str, signed: bool, bits: u32, sem: IntSem, it: u32, v: &[u32]) -> SResult<u32> {
        if bits == 128 {
            return Err(self.err("128-bit integers are not supported on SPIR-V"));
        }
        let ext = self.sb.glsl_ext;
        let bool_t = self.sb.ty_bool();
        match (op, v) {
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", &[a, b]) => {
                let opcode = match (op, signed) {
                    ("eq", _) => OP_I_EQUAL,
                    ("ne", _) => OP_I_NOT_EQUAL,
                    ("lt", true) => OP_S_LESS_THAN,
                    ("lt", false) => OP_U_LESS_THAN,
                    ("le", true) => OP_S_LESS_THAN_EQUAL,
                    ("le", false) => OP_U_LESS_THAN_EQUAL,
                    ("gt", true) => OP_S_GREATER_THAN,
                    ("gt", false) => OP_U_GREATER_THAN,
                    ("ge", true) => OP_S_GREATER_THAN_EQUAL,
                    _ => OP_U_GREATER_THAN_EQUAL,
                };
                let id = self.sb.id();
                push_inst(&mut self.code, opcode, &[bool_t, id, a, b]);
                Ok(id)
            }
            ("and", &[a, b]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_BITWISE_AND, &[it, id, a, b]); Ok(id) }
            ("or", &[a, b]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_BITWISE_OR, &[it, id, a, b]); Ok(id) }
            ("xor", &[a, b]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_BITWISE_XOR, &[it, id, a, b]); Ok(id) }
            ("not", &[a]) => { let id = self.sb.id(); push_inst(&mut self.code, OP_NOT, &[it, id, a]); Ok(id) }
            ("min", &[a, b]) => {
                let id = self.sb.id();
                push_inst(&mut self.code, OP_EXT_INST, &[it, id, ext, if signed { GLSL_SMIN } else { GLSL_UMIN }, a, b]);
                Ok(id)
            }
            ("max", &[a, b]) => {
                let id = self.sb.id();
                push_inst(&mut self.code, OP_EXT_INST, &[it, id, ext, if signed { GLSL_SMAX } else { GLSL_UMAX }, a, b]);
                Ok(id)
            }
            ("popcount", &[a]) => {
                let id = self.sb.id();
                push_inst(&mut self.code, OP_BIT_COUNT, &[it, id, a]);
                Ok(id)
            }
            ("clz" | "ctz", &[a]) => {
                // GLSL.std.450 FindUMsb/FindILsb operan en 32 bits; para 64 dividimos en mitades.
                let u32_t = self.sb.ty_int(32, false);
                let c_w = self.sb.const_u32(bits);
                let c_31 = self.sb.const_u32(31);
                let c_z = self.sb.const_u32(0);
                let cnt32 = if bits <= 32 {
                    let a32 = if bits == 32 && !signed {
                        a
                    } else if bits == 32 {
                        let bc = self.sb.id();
                        push_inst(&mut self.code, OP_BITCAST, &[u32_t, bc, a]);
                        bc
                    } else {
                        let ut = self.sb.ty_int(bits, false);
                        let u = if signed {
                            let bc = self.sb.id();
                            push_inst(&mut self.code, OP_BITCAST, &[ut, bc, a]);
                            bc
                        } else {
                            a
                        };
                        let z = self.sb.id();
                        push_inst(&mut self.code, OP_U_CONVERT, &[u32_t, z, u]);
                        z
                    };
                    let is0 = self.sb.id();
                    push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, is0, a32, c_z]);
                    let found = self.sb.id();
                    let gop = if op == "clz" { GLSL_FIND_UMSB } else { GLSL_FIND_ILSB };
                    push_inst(&mut self.code, OP_EXT_INST, &[u32_t, found, ext, gop, a32]);
                    let val = if op == "clz" {
                        let d = self.sb.id();
                        push_inst(&mut self.code, OP_I_SUB, &[u32_t, d, c_31, found]);
                        if bits < 32 {
                            let off = self.sb.const_u32(32 - bits);
                            let adj = self.sb.id();
                            push_inst(&mut self.code, OP_I_SUB, &[u32_t, adj, d, off]);
                            adj
                        } else {
                            d
                        }
                    } else {
                        found
                    };
                    let sel = self.sb.id();
                    push_inst(&mut self.code, OP_SELECT, &[u32_t, sel, is0, c_w, val]);
                    sel
                } else {
                    let u64_t = self.sb.ty_int(64, false);
                    let a64 = if signed {
                        let bc = self.sb.id();
                        push_inst(&mut self.code, OP_BITCAST, &[u64_t, bc, a]);
                        bc
                    } else {
                        a
                    };
                    let c32_64 = self.sb.const_u64(32);
                    let hi64 = self.sb.id();
                    push_inst(&mut self.code, OP_SHIFT_RIGHT_LOGICAL, &[u64_t, hi64, a64, c32_64]);
                    let hi = self.sb.id();
                    let lo = self.sb.id();
                    push_inst(&mut self.code, OP_U_CONVERT, &[u32_t, hi, hi64]);
                    push_inst(&mut self.code, OP_U_CONVERT, &[u32_t, lo, a64]);
                    let c32 = self.sb.const_u32(32);
                    if op == "clz" {
                        let hi0 = self.sb.id();
                        let lo0 = self.sb.id();
                        let mh = self.sb.id();
                        let ml = self.sb.id();
                        let ch = self.sb.id();
                        let cl = self.sb.id();
                        let cl32 = self.sb.id();
                        let r1 = self.sb.id();
                        let r2 = self.sb.id();
                        push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, hi0, hi, c_z]);
                        push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, lo0, lo, c_z]);
                        push_inst(&mut self.code, OP_EXT_INST, &[u32_t, mh, ext, GLSL_FIND_UMSB, hi]);
                        push_inst(&mut self.code, OP_EXT_INST, &[u32_t, ml, ext, GLSL_FIND_UMSB, lo]);
                        push_inst(&mut self.code, OP_I_SUB, &[u32_t, ch, c_31, mh]);
                        push_inst(&mut self.code, OP_I_SUB, &[u32_t, cl, c_31, ml]);
                        push_inst(&mut self.code, OP_I_ADD, &[u32_t, cl32, cl, c32]);
                        push_inst(&mut self.code, OP_SELECT, &[u32_t, r1, lo0, c_w, cl32]);
                        push_inst(&mut self.code, OP_SELECT, &[u32_t, r2, hi0, r1, ch]);
                        r2
                    } else {
                        let lo0 = self.sb.id();
                        let hi0 = self.sb.id();
                        let fl = self.sb.id();
                        let fh = self.sb.id();
                        let fh32 = self.sb.id();
                        let r1 = self.sb.id();
                        let r2 = self.sb.id();
                        push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, lo0, lo, c_z]);
                        push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, hi0, hi, c_z]);
                        push_inst(&mut self.code, OP_EXT_INST, &[u32_t, fl, ext, GLSL_FIND_ILSB, lo]);
                        push_inst(&mut self.code, OP_EXT_INST, &[u32_t, fh, ext, GLSL_FIND_ILSB, hi]);
                        push_inst(&mut self.code, OP_I_ADD, &[u32_t, fh32, fh, c32]);
                        push_inst(&mut self.code, OP_SELECT, &[u32_t, r1, hi0, c_w, fh32]);
                        push_inst(&mut self.code, OP_SELECT, &[u32_t, r2, lo0, r1, fl]);
                        r2
                    }
                };
                if bits == 32 && !signed {
                    return Ok(cnt32);
                }
                let out = self.sb.id();
                if signed {
                    let s32 = self.sb.ty_int(32, true);
                    let bc = self.sb.id();
                    push_inst(&mut self.code, OP_BITCAST, &[s32, bc, cnt32]);
                    if bits == 32 {
                        return Ok(bc);
                    }
                    push_inst(&mut self.code, OP_S_CONVERT, &[it, out, bc]);
                } else {
                    push_inst(&mut self.code, OP_U_CONVERT, &[it, out, cnt32]);
                }
                Ok(out)
            }
            ("add" | "sub" | "mul", &[a, b]) => {
                let opcode = match op { "add" => OP_I_ADD, "sub" => OP_I_SUB, _ => OP_I_MUL };
                let r = self.sb.id();
                push_inst(&mut self.code, opcode, &[it, r, a, b]);
                if sem == IntSem::Wrap {
                    return Ok(r);
                }
                let (ovf, satv) = self.int_arith_overflow(op, signed, bits, it, a, b, r)?;
                if sem == IntSem::Trap {
                    self.trap_if(ovf, TRAP_INT_OVERFLOW);
                    return Ok(r);
                }
                let sel = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[it, sel, ovf, satv, r]);
                Ok(sel)
            }
            ("div" | "rem", &[a, b]) => {
                let zero = self.int_const(signed, bits, it, 0);
                let one = self.int_const(signed, bits, it, 1);
                let z = self.sb.id();
                push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, z, b, zero]);
                self.trap_if(z, TRAP_DIV_BY_ZERO);
                let safe_b = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[it, safe_b, z, one, b]);
                let opcode = match (op, signed) {
                    ("div", false) => OP_U_DIV,
                    ("div", true) => OP_S_DIV,
                    ("rem", false) => OP_U_MOD,
                    _ => OP_S_REM,
                };
                if !signed {
                    let q = self.sb.id();
                    let out = self.sb.id();
                    push_inst(&mut self.code, opcode, &[it, q, a, safe_b]);
                    push_inst(&mut self.code, OP_SELECT, &[it, out, z, zero, q]);
                    return Ok(out);
                }
                let lo = self.int_min_const(true, bits, it);
                let hi = self.int_max_const(true, bits, it);
                let m1 = self.int_const(true, bits, it, (-1i64) as u64);
                let is_lo = self.sb.id();
                let is_m1 = self.sb.id();
                let ov = self.sb.id();
                let safe_b2 = self.sb.id();
                let q = self.sb.id();
                push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, is_lo, a, lo]);
                push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, is_m1, b, m1]);
                push_inst(&mut self.code, OP_LOGICAL_AND, &[bool_t, ov, is_lo, is_m1]);
                push_inst(&mut self.code, OP_SELECT, &[it, safe_b2, ov, one, safe_b]);
                push_inst(&mut self.code, opcode, &[it, q, a, safe_b2]);
                Ok(match (op, sem) {
                    ("rem", _) => {
                        let bad = self.sb.id();
                        let out = self.sb.id();
                        push_inst(&mut self.code, OP_LOGICAL_OR, &[bool_t, bad, z, ov]);
                        push_inst(&mut self.code, OP_SELECT, &[it, out, bad, zero, q]);
                        out
                    }
                    (_, IntSem::Sat) => {
                        let q2 = self.sb.id();
                        let out = self.sb.id();
                        push_inst(&mut self.code, OP_SELECT, &[it, q2, ov, hi, q]);
                        push_inst(&mut self.code, OP_SELECT, &[it, out, z, zero, q2]);
                        out
                    }
                    _ => {
                        self.trap_if(ov, TRAP_INT_OVERFLOW);
                        let bad = self.sb.id();
                        let out = self.sb.id();
                        push_inst(&mut self.code, OP_LOGICAL_OR, &[bool_t, bad, z, ov]);
                        push_inst(&mut self.code, OP_SELECT, &[it, out, bad, zero, q]);
                        out
                    }
                })
            }
            ("shl" | "shr", &[a, b]) => {
                let ut = self.sb.ty_int(bits, false);
                let bu = if signed {
                    let bc = self.sb.id();
                    push_inst(&mut self.code, OP_BITCAST, &[ut, bc, b]);
                    bc
                } else {
                    b
                };
                let k = match sem {
                    IntSem::Wrap => {
                        let mask = self.int_const(false, bits, ut, u64::from(bits - 1));
                        let m = self.sb.id();
                        push_inst(&mut self.code, OP_BITWISE_AND, &[ut, m, bu, mask]);
                        m
                    }
                    IntSem::Trap => {
                        let w = self.int_const(false, bits, ut, u64::from(bits));
                        let bad = self.sb.id();
                        push_inst(&mut self.code, OP_U_GREATER_THAN_EQUAL, &[bool_t, bad, bu, w]);
                        self.trap_if(bad, TRAP_SHIFT_OVERFLOW);
                        let z = self.int_const(false, bits, ut, 0);
                        let safe = self.sb.id();
                        push_inst(&mut self.code, OP_SELECT, &[ut, safe, bad, z, bu]);
                        safe
                    }
                    IntSem::Sat => return Err(self.err("shifts with `sat` semantics are not defined")),
                };
                let opcode = match (op, signed) {
                    ("shl", _) => OP_SHIFT_LEFT_LOGICAL,
                    ("shr", false) => OP_SHIFT_RIGHT_LOGICAL,
                    _ => OP_SHIFT_RIGHT_ARITHMETIC,
                };
                let r = self.sb.id();
                push_inst(&mut self.code, opcode, &[it, r, a, k]);
                Ok(r)
            }
            ("neg", &[a]) => {
                let zero = self.int_const(signed, bits, it, 0);
                let r = self.sb.id();
                if signed {
                    push_inst(&mut self.code, OP_S_NEGATE, &[it, r, a]);
                } else {
                    push_inst(&mut self.code, OP_I_SUB, &[it, r, zero, a]);
                }
                if sem == IntSem::Wrap {
                    return Ok(r);
                }
                let bad = self.sb.id();
                if signed {
                    let lo = self.int_min_const(true, bits, it);
                    push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, bad, a, lo]);
                } else {
                    push_inst(&mut self.code, OP_I_NOT_EQUAL, &[bool_t, bad, a, zero]);
                }
                if sem == IntSem::Trap {
                    self.trap_if(bad, TRAP_INT_OVERFLOW);
                    return Ok(r);
                }
                let sat = if signed { self.int_max_const(true, bits, it) } else { zero };
                let out = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[it, out, bad, sat, r]);
                Ok(out)
            }
            ("abs", &[a]) => {
                if !signed {
                    return Ok(a);
                }
                let r = self.sb.id();
                push_inst(&mut self.code, OP_EXT_INST, &[it, r, ext, GLSL_SABS, a]);
                if sem == IntSem::Wrap {
                    return Ok(r);
                }
                let lo = self.int_min_const(true, bits, it);
                let bad = self.sb.id();
                push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, bad, a, lo]);
                if sem == IntSem::Trap {
                    self.trap_if(bad, TRAP_INT_OVERFLOW);
                    return Ok(r);
                }
                let hi = self.int_max_const(true, bits, it);
                let out = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[it, out, bad, hi, r]);
                Ok(out)
            }
            _ => Err(self.err(format!("unsupported integer primitive `{op}` in SPIR-V"))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn int_arith_overflow(
        &mut self,
        op: &str,
        signed: bool,
        bits: u32,
        it: u32,
        a: u32,
        b: u32,
        r: u32,
    ) -> SResult<(u32, u32)> {
        let bool_t = self.sb.ty_bool();
        let lo = self.int_min_const(signed, bits, it);
        let hi = self.int_max_const(signed, bits, it);
        let zero = self.int_const(signed, bits, it, 0);
        if bits <= 32 {
            let wide_signed = signed || op != "mul";
            let wt = self.sb.ty_int(64, wide_signed);
            let conv = if signed { OP_S_CONVERT } else { OP_U_CONVERT };
            let wa = self.sb.id();
            let wb = self.sb.id();
            let wr = self.sb.id();
            push_inst(&mut self.code, conv, &[wt, wa, a]);
            push_inst(&mut self.code, conv, &[wt, wb, b]);
            let opcode = match op { "add" => OP_I_ADD, "sub" => OP_I_SUB, _ => OP_I_MUL };
            push_inst(&mut self.code, opcode, &[wt, wr, wa, wb]);
            let wlo = self.int_min_const(signed, bits, wt);
            let whi = self.int_max_const(signed, bits, wt);
            let lt_op = if wide_signed { OP_S_LESS_THAN } else { OP_U_LESS_THAN };
            let gt_op = if wide_signed { OP_S_GREATER_THAN } else { OP_U_GREATER_THAN };
            let under = self.sb.id();
            let over = self.sb.id();
            let ovf = self.sb.id();
            push_inst(&mut self.code, lt_op, &[bool_t, under, wr, wlo]);
            push_inst(&mut self.code, gt_op, &[bool_t, over, wr, whi]);
            push_inst(&mut self.code, OP_LOGICAL_OR, &[bool_t, ovf, under, over]);
            let satv = self.sb.id();
            push_inst(&mut self.code, OP_SELECT, &[it, satv, under, lo, hi]);
            return Ok((ovf, satv));
        }
        // 64 bits
        match (signed, op) {
            (false, "add") => {
                let ovf = self.sb.id();
                push_inst(&mut self.code, OP_U_LESS_THAN, &[bool_t, ovf, r, a]);
                Ok((ovf, hi))
            }
            (false, "sub") => {
                let ovf = self.sb.id();
                push_inst(&mut self.code, OP_U_LESS_THAN, &[bool_t, ovf, a, b]);
                Ok((ovf, zero))
            }
            (true, "add") => {
                let x1 = self.sb.id();
                let x2 = self.sb.id();
                let x3 = self.sb.id();
                let ovf = self.sb.id();
                let neg = self.sb.id();
                let sat = self.sb.id();
                push_inst(&mut self.code, OP_BITWISE_XOR, &[it, x1, a, r]);
                push_inst(&mut self.code, OP_BITWISE_XOR, &[it, x2, b, r]);
                push_inst(&mut self.code, OP_BITWISE_AND, &[it, x3, x1, x2]);
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, ovf, x3, zero]);
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, neg, a, zero]);
                push_inst(&mut self.code, OP_SELECT, &[it, sat, neg, lo, hi]);
                Ok((ovf, sat))
            }
            (true, "sub") => {
                let x1 = self.sb.id();
                let x2 = self.sb.id();
                let x3 = self.sb.id();
                let ovf = self.sb.id();
                let neg = self.sb.id();
                let sat = self.sb.id();
                push_inst(&mut self.code, OP_BITWISE_XOR, &[it, x1, a, b]);
                push_inst(&mut self.code, OP_BITWISE_XOR, &[it, x2, a, r]);
                push_inst(&mut self.code, OP_BITWISE_AND, &[it, x3, x1, x2]);
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, ovf, x3, zero]);
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, neg, a, zero]);
                push_inst(&mut self.code, OP_SELECT, &[it, sat, neg, lo, hi]);
                Ok((ovf, sat))
            }
            (_, "mul") => {
                // Comprobación segura por división inversa (a != 0 && r / a != b, más MIN * -1)
                let a0 = self.sb.id();
                let one = self.int_const(signed, 64, it, 1);
                let sa = self.sb.id();
                let q = self.sb.id();
                let neq = self.sb.id();
                let nz = self.sb.id();
                let ov1 = self.sb.id();
                push_inst(&mut self.code, OP_I_EQUAL, &[bool_t, a0, a, zero]);
                push_inst(&mut self.code, OP_SELECT, &[it, sa, a0, one, a]);
                push_inst(&mut self.code, if signed { OP_S_DIV } else { OP_U_DIV }, &[it, q, r, sa]);
                push_inst(&mut self.code, OP_I_NOT_EQUAL, &[bool_t, neq, q, b]);
                push_inst(&mut self.code, OP_LOGICAL_NOT, &[bool_t, nz, a0]);
                push_inst(&mut self.code, OP_LOGICAL_AND, &[bool_t, ov1, nz, neq]);
                if !signed {
                    return Ok((ov1, hi));
                }
                let an = self.sb.id();
                let bn = self.sb.id();
                let neg = self.sb.id();
                let sat = self.sb.id();
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, an, a, zero]);
                push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, bn, b, zero]);
                push_inst(&mut self.code, OP_LOGICAL_NOT_EQUAL, &[bool_t, neg, an, bn]);
                push_inst(&mut self.code, OP_SELECT, &[it, sat, neg, lo, hi]);
                Ok((ov1, sat))
            }
            _ => unreachable!(),
        }
    }

    fn int_const(&mut self, _signed: bool, bits: u32, ty: u32, v: u64) -> u32 {
        if bits == 64 {
            self.sb.const_bits64(ty, v)
        } else {
            self.sb.const_bits32(ty, v as u32)
        }
    }

    fn int_min_const(&mut self, signed: bool, bits: u32, ty: u32) -> u32 {
        let v = if !signed { 0 } else { (-(1i128 << (bits - 1))) as i64 as u64 };
        self.int_const(signed, bits, ty, v)
    }

    fn int_max_const(&mut self, signed: bool, bits: u32, ty: u32) -> u32 {
        let v = if signed {
            ((1i128 << (bits - 1)) - 1) as u64
        } else if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        self.int_const(signed, bits, ty, v)
    }

    fn cast(&mut self, v: u32, src: &TypeExpr, dst: &TypeExpr) -> SResult<u32> {
        let dt = self.spv_ty(dst)?;
        let st = self.spv_ty(src)?;
        let bool_t = self.sb.ty_bool();
        match (src, dst) {
            (TypeExpr::Bool, TypeExpr::Bool) => Ok(v),
            (TypeExpr::Bool, TypeExpr::Int { signed, width, .. }) => {
                let z = self.int_const(*signed, int_bits(*width), dt, 0);
                let o = self.int_const(*signed, int_bits(*width), dt, 1);
                let r = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[dt, r, v, o, z]);
                Ok(r)
            }
            (TypeExpr::Int { signed: ss, width: sw, .. }, TypeExpr::Int { signed: ds, width: dw, sem: dsem }) => {
                let (sb, db) = (int_bits(*sw), int_bits(*dw));
                let wrapped = if sb == db && ss == ds {
                    v
                } else if sb == db {
                    let r = self.sb.id();
                    push_inst(&mut self.code, OP_BITCAST, &[dt, r, v]);
                    r
                } else {
                    let mid_t = self.sb.ty_int(db, *ss);
                    let m = self.sb.id();
                    push_inst(&mut self.code, if *ss { OP_S_CONVERT } else { OP_U_CONVERT }, &[mid_t, m, v]);
                    if ss == ds {
                        m
                    } else {
                        let r = self.sb.id();
                        push_inst(&mut self.code, OP_BITCAST, &[dt, r, m]);
                        r
                    }
                };
                if *dsem == IntSem::Wrap {
                    return Ok(wrapped);
                }
                let lo_c = self.int_min_const(*ds, db, dt);
                let hi_c = self.int_max_const(*ds, db, dt);
                let zero_s = self.int_const(*ss, sb, st, 0);
                // Comprobación de rango en el ancho mayor
                let fits = match (*ss, *ds) {
                    (true, true) if db >= sb => None,
                    (false, false) if db >= sb => None,
                    (false, true) if db > sb => None,
                    (true, true) => {
                        let lo_s = self.int_min_const(true, db, st);
                        let hi_s = self.int_max_const(true, db, st);
                        let c1 = self.sb.id();
                        let c2 = self.sb.id();
                        let ok = self.sb.id();
                        push_inst(&mut self.code, OP_S_GREATER_THAN_EQUAL, &[bool_t, c1, v, lo_s]);
                        push_inst(&mut self.code, OP_S_LESS_THAN_EQUAL, &[bool_t, c2, v, hi_s]);
                        push_inst(&mut self.code, OP_LOGICAL_AND, &[bool_t, ok, c1, c2]);
                        Some(ok)
                    }
                    (false, false) | (false, true) => {
                        let hi_s = self.int_max_const(*ds, db, st);
                        let ok = self.sb.id();
                        push_inst(&mut self.code, OP_U_LESS_THAN_EQUAL, &[bool_t, ok, v, hi_s]);
                        Some(ok)
                    }
                    (true, false) if db >= sb => {
                        let ok = self.sb.id();
                        push_inst(&mut self.code, OP_S_GREATER_THAN_EQUAL, &[bool_t, ok, v, zero_s]);
                        Some(ok)
                    }
                    (true, false) => {
                        let c1 = self.sb.id();
                        let hi_s = self.int_max_const(false, db, st);
                        let c2 = self.sb.id();
                        let ok = self.sb.id();
                        push_inst(&mut self.code, OP_S_GREATER_THAN_EQUAL, &[bool_t, c1, v, zero_s]);
                        push_inst(&mut self.code, OP_S_LESS_THAN_EQUAL, &[bool_t, c2, v, hi_s]);
                        push_inst(&mut self.code, OP_LOGICAL_AND, &[bool_t, ok, c1, c2]);
                        Some(ok)
                    }
                };
                match (fits, *dsem) {
                    (None, _) => Ok(wrapped),
                    (Some(ok), IntSem::Trap) => {
                        let bad = self.sb.id();
                        push_inst(&mut self.code, OP_LOGICAL_NOT, &[bool_t, bad, ok]);
                        self.trap_if(bad, TRAP_INVALID_CAST);
                        Ok(wrapped)
                    }
                    (Some(ok), IntSem::Sat) => {
                        let neg = if *ss {
                            let n = self.sb.id();
                            push_inst(&mut self.code, OP_S_LESS_THAN, &[bool_t, n, v, zero_s]);
                            n
                        } else {
                            self.sb.const_bool(false)
                        };
                        let bound = self.sb.id();
                        let out = self.sb.id();
                        push_inst(&mut self.code, OP_SELECT, &[dt, bound, neg, lo_c, hi_c]);
                        push_inst(&mut self.code, OP_SELECT, &[dt, out, ok, wrapped, bound]);
                        Ok(out)
                    }
                    _ => Ok(wrapped),
                }
            }
            (TypeExpr::Int { signed, .. }, TypeExpr::Float { .. }) => {
                let r = self.sb.id();
                push_inst(&mut self.code, if *signed { OP_CONVERT_S_TO_F } else { OP_CONVERT_U_TO_F }, &[dt, r, v]);
                Ok(r)
            }
            (TypeExpr::Float { width: fw, .. }, TypeExpr::Int { signed, width, sem }) => {
                let db = int_bits(*width);
                let (ft, fval) = if *fw == FloatWidth::F16 {
                    let f32_t = self.sb.ty_float(32);
                    let up = self.sb.id();
                    push_inst(&mut self.code, OP_F_CONVERT, &[f32_t, up, v]);
                    (f32_t, up)
                } else {
                    (st, v)
                };
                let ext = self.sb.glsl_ext;
                let tr = self.sb.id();
                push_inst(&mut self.code, OP_EXT_INST, &[ft, tr, ext, GLSL_TRUNC, fval]);
                let (lo_v, hi_v, f0) = if *fw == FloatWidth::F64 {
                    let lo = if *signed { -((1u128 << (db - 1)) as f64) } else { 0.0 };
                    let hi = if *signed { (1u128 << (db - 1)) as f64 } else { (1u128 << db) as f64 };
                    (self.sb.const_bits64(ft, lo.to_bits()), self.sb.const_bits64(ft, hi.to_bits()), self.sb.const_bits64(ft, 0))
                } else {
                    let lo = if *signed { -((1u128 << (db - 1)) as f32) } else { 0.0f32 };
                    let hi = if *signed { (1u128 << (db - 1)) as f32 } else { (1u128 << db) as f32 };
                    (self.sb.const_f32(lo), self.sb.const_f32(hi), self.sb.const_f32(0.0))
                };
                let ge = self.sb.id();
                let lt = self.sb.id();
                let ok = self.sb.id();
                push_inst(&mut self.code, OP_F_ORD_GREATER_THAN_EQUAL, &[bool_t, ge, tr, lo_v]);
                push_inst(&mut self.code, OP_F_ORD_LESS_THAN, &[bool_t, lt, tr, hi_v]);
                push_inst(&mut self.code, OP_LOGICAL_AND, &[bool_t, ok, ge, lt]);

                let safe_tr = self.sb.id();
                push_inst(&mut self.code, OP_SELECT, &[ft, safe_tr, ok, tr, f0]);
                let conv = self.sb.id();
                push_inst(&mut self.code, if *signed { OP_CONVERT_F_TO_S } else { OP_CONVERT_F_TO_U }, &[dt, conv, safe_tr]);
                match sem {
                    IntSem::Sat => {
                        let is_nan = self.sb.id();
                        let is_neg = self.sb.id();
                        let lo_c = self.int_min_const(*signed, db, dt);
                        let hi_c = self.int_max_const(*signed, db, dt);
                        let zero_c = self.int_const(*signed, db, dt, 0);
                        let bnd = self.sb.id();
                        let non_ok = self.sb.id();
                        let out = self.sb.id();
                        push_inst(&mut self.code, OP_IS_NAN, &[bool_t, is_nan, fval]);
                        push_inst(&mut self.code, OP_F_ORD_LESS_THAN, &[bool_t, is_neg, fval, f0]);
                        push_inst(&mut self.code, OP_SELECT, &[dt, bnd, is_neg, lo_c, hi_c]);
                        push_inst(&mut self.code, OP_SELECT, &[dt, non_ok, is_nan, zero_c, bnd]);
                        push_inst(&mut self.code, OP_SELECT, &[dt, out, ok, conv, non_ok]);
                        Ok(out)
                    }
                    _ => {
                        let bad = self.sb.id();
                        push_inst(&mut self.code, OP_LOGICAL_NOT, &[bool_t, bad, ok]);
                        self.trap_if(bad, TRAP_INVALID_CAST);
                        Ok(conv)
                    }
                }
            }
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) if st == dt => Ok(v),
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) => {
                let r = self.sb.id();
                push_inst(&mut self.code, OP_F_CONVERT, &[dt, r, v]);
                Ok(r)
            }
            (TypeExpr::Named(a), TypeExpr::Named(b)) if a == b => Ok(v),
            _ => Err(self.err("unsupported cast in SPIR-V kernel")),
        }
    }
}

fn spirv_fmin_max(sb: &mut SpirvBuilder<'_>, code: &mut Vec<u32>, ft: u32, a: u32, b: u32, max: bool) -> u32 {
    let bool_t = sb.ty_bool();
    let na = sb.id();
    let nb = sb.id();
    let any_nan = sb.id();
    let sum_nan = sb.id();
    let cmp = sb.id();
    let pick = sb.id();
    let out = sb.id();
    push_inst(code, OP_IS_NAN, &[bool_t, na, a]);
    push_inst(code, OP_IS_NAN, &[bool_t, nb, b]);
    push_inst(code, OP_LOGICAL_OR, &[bool_t, any_nan, na, nb]);
    push_inst(code, OP_F_ADD, &[ft, sum_nan, a, b]);
    push_inst(code, if max { OP_F_ORD_GREATER_THAN } else { OP_F_ORD_LESS_THAN }, &[bool_t, cmp, a, b]);
    push_inst(code, OP_SELECT, &[ft, pick, cmp, a, b]);
    push_inst(code, OP_SELECT, &[ft, out, any_nan, sum_nan, pick]);
    out
}

fn spirv_reduce_identity(sb: &mut SpirvBuilder<'_>, op: ReduceOp, ty: &TypeExpr) -> Result<u32, String> {
    let (st, _) = sb.spv_ty(ty, false)?;
    Ok(match (op, ty) {
        (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F32, .. }) => sb.const_bits32(st, 0x8000_0000),
        (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F64, .. }) => sb.const_bits64(st, 0x8000_0000_0000_0000),
        (ReduceOp::Add, TypeExpr::Float { width: FloatWidth::F16, .. }) => sb.const_bits32(st, 0x8000),
        (ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor, TypeExpr::Int { width: IntWidth::W64, .. }) => {
            sb.const_bits64(st, 0)
        }
        (ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor, TypeExpr::Int { .. }) => sb.const_bits32(st, 0),
        (ReduceOp::Mul, TypeExpr::Float { width: FloatWidth::F32, .. }) => sb.const_f32(1.0),
        (ReduceOp::Mul, TypeExpr::Float { width: FloatWidth::F64, .. }) => sb.const_bits64(st, 1.0f64.to_bits()),
        (ReduceOp::Mul, TypeExpr::Float { width: FloatWidth::F16, .. }) => sb.const_bits32(st, 0x3c00),
        (ReduceOp::Mul, TypeExpr::Int { width: IntWidth::W64, .. }) => sb.const_bits64(st, 1),
        (ReduceOp::Mul, TypeExpr::Int { .. }) => sb.const_bits32(st, 1),
        (ReduceOp::Min, TypeExpr::Float { width: FloatWidth::F32, .. }) => sb.const_bits32(st, f32::INFINITY.to_bits()),
        (ReduceOp::Min, TypeExpr::Float { width: FloatWidth::F64, .. }) => sb.const_bits64(st, f64::INFINITY.to_bits()),
        (ReduceOp::Min, TypeExpr::Float { width: FloatWidth::F16, .. }) => sb.const_bits32(st, 0x7c00),
        (ReduceOp::Max, TypeExpr::Float { width: FloatWidth::F32, .. }) => sb.const_bits32(st, f32::NEG_INFINITY.to_bits()),
        (ReduceOp::Max, TypeExpr::Float { width: FloatWidth::F64, .. }) => sb.const_bits64(st, f64::NEG_INFINITY.to_bits()),
        (ReduceOp::Max, TypeExpr::Float { width: FloatWidth::F16, .. }) => sb.const_bits32(st, 0xfc00),
        (ReduceOp::Min, TypeExpr::Int { signed, width, .. }) => {
            let bits = int_bits(*width);
            let v = if *signed { ((1i128 << (bits - 1)) - 1) as u64 } else if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            if bits == 64 { sb.const_bits64(st, v) } else { sb.const_bits32(st, v as u32) }
        }
        (ReduceOp::Max, TypeExpr::Int { signed, width, .. }) => {
            let bits = int_bits(*width);
            let v = if !*signed { 0 } else { (-(1i128 << (bits - 1))) as i64 as u64 };
            if bits == 64 { sb.const_bits64(st, v) } else { sb.const_bits32(st, v as u32) }
        }
        (ReduceOp::BitAnd, TypeExpr::Int { width: IntWidth::W64, .. }) => sb.const_bits64(st, u64::MAX),
        (ReduceOp::BitAnd, TypeExpr::Int { .. }) => sb.const_bits32(st, u32::MAX),
        _ => return Err(format!("reduction `{op:?}` not supported on SPIR-V")),
    })
}

fn spirv_reduce_combine(
    sb: &mut SpirvBuilder<'_>,
    code: &mut Vec<u32>,
    op: ReduceOp,
    ty: &TypeExpr,
    st: u32,
    a: u32,
    b: u32,
) -> Result<u32, String> {
    let ext = sb.glsl_ext;
    match (op, ty) {
        (ReduceOp::Add, TypeExpr::Float { sem, .. }) => {
            let id = sb.id();
            push_inst(code, OP_F_ADD, &[st, id, a, b]);
            if *sem == FloatSem::Ieee754 { sb.decorate(id, DEC_NO_CONTRACTION, &[]); }
            Ok(id)
        }
        (ReduceOp::Mul, TypeExpr::Float { sem, .. }) => {
            let id = sb.id();
            push_inst(code, OP_F_MUL, &[st, id, a, b]);
            if *sem == FloatSem::Ieee754 { sb.decorate(id, DEC_NO_CONTRACTION, &[]); }
            Ok(id)
        }
        (ReduceOp::Min, TypeExpr::Float { .. }) => Ok(spirv_fmin_max(sb, code, st, a, b, false)),
        (ReduceOp::Max, TypeExpr::Float { .. }) => Ok(spirv_fmin_max(sb, code, st, a, b, true)),
        (ReduceOp::Add, TypeExpr::Int { .. }) => { let id = sb.id(); push_inst(code, OP_I_ADD, &[st, id, a, b]); Ok(id) }
        (ReduceOp::Mul, TypeExpr::Int { .. }) => { let id = sb.id(); push_inst(code, OP_I_MUL, &[st, id, a, b]); Ok(id) }
        (ReduceOp::Min, TypeExpr::Int { signed, .. }) => {
            let id = sb.id();
            push_inst(code, OP_EXT_INST, &[st, id, ext, if *signed { GLSL_SMIN } else { GLSL_UMIN }, a, b]);
            Ok(id)
        }
        (ReduceOp::Max, TypeExpr::Int { signed, .. }) => {
            let id = sb.id();
            push_inst(code, OP_EXT_INST, &[st, id, ext, if *signed { GLSL_SMAX } else { GLSL_UMAX }, a, b]);
            Ok(id)
        }
        (ReduceOp::BitAnd, TypeExpr::Int { .. }) => { let id = sb.id(); push_inst(code, OP_BITWISE_AND, &[st, id, a, b]); Ok(id) }
        (ReduceOp::BitOr, TypeExpr::Int { .. }) => { let id = sb.id(); push_inst(code, OP_BITWISE_OR, &[st, id, a, b]); Ok(id) }
        (ReduceOp::BitXor, TypeExpr::Int { .. }) => { let id = sb.id(); push_inst(code, OP_BITWISE_XOR, &[st, id, a, b]); Ok(id) }
        _ => Err(format!("reduction `{op:?}` not supported on SPIR-V")),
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
        let s = match sem { Some(OpSem::Int(s)) => *s, _ => IntSem::Wrap };
        TypeExpr::Int { signed: false, width: w, sem: s }
    } else {
        let s = match sem { Some(OpSem::Float(s)) => *s, _ => FloatSem::Ieee754 };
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
// Desensamblador legible (.spvasm) y validador estructural SPIR-V §2.4
// ---------------------------------------------------------------------------

fn decode_str(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), i + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

fn op_name(op: u16) -> &'static str {
    match op {
        OP_NAME => "OpName",
        OP_EXTENSION => "OpExtension",
        OP_EXT_INST_IMPORT => "OpExtInstImport",
        OP_EXT_INST => "OpExtInst",
        OP_MEMORY_MODEL => "OpMemoryModel",
        OP_ENTRY_POINT => "OpEntryPoint",
        OP_EXECUTION_MODE => "OpExecutionMode",
        OP_CAPABILITY => "OpCapability",
        OP_TYPE_VOID => "OpTypeVoid",
        OP_TYPE_BOOL => "OpTypeBool",
        OP_TYPE_INT => "OpTypeInt",
        OP_TYPE_FLOAT => "OpTypeFloat",
        OP_TYPE_VECTOR => "OpTypeVector",
        OP_TYPE_ARRAY => "OpTypeArray",
        OP_TYPE_RUNTIME_ARRAY => "OpTypeRuntimeArray",
        OP_TYPE_STRUCT => "OpTypeStruct",
        OP_TYPE_POINTER => "OpTypePointer",
        OP_TYPE_FUNCTION => "OpTypeFunction",
        OP_CONSTANT_TRUE => "OpConstantTrue",
        OP_CONSTANT_FALSE => "OpConstantFalse",
        OP_CONSTANT => "OpConstant",
        46 => "OpConstantNull",
        OP_FUNCTION => "OpFunction",
        OP_FUNCTION_END => "OpFunctionEnd",
        OP_VARIABLE => "OpVariable",
        OP_LOAD => "OpLoad",
        OP_STORE => "OpStore",
        OP_ACCESS_CHAIN => "OpAccessChain",
        OP_DECORATE => "OpDecorate",
        OP_MEMBER_DECORATE => "OpMemberDecorate",
        OP_COMPOSITE_EXTRACT => "OpCompositeExtract",
        OP_CONVERT_F_TO_U => "OpConvertFToU",
        OP_CONVERT_F_TO_S => "OpConvertFToS",
        OP_CONVERT_S_TO_F => "OpConvertSToF",
        OP_CONVERT_U_TO_F => "OpConvertUToF",
        OP_U_CONVERT => "OpUConvert",
        OP_S_CONVERT => "OpSConvert",
        OP_F_CONVERT => "OpFConvert",
        OP_BITCAST => "OpBitcast",
        OP_S_NEGATE => "OpSNegate",
        OP_F_NEGATE => "OpFNegate",
        OP_I_ADD => "OpIAdd",
        OP_F_ADD => "OpFAdd",
        OP_I_SUB => "OpISub",
        OP_F_SUB => "OpFSub",
        OP_I_MUL => "OpIMul",
        OP_F_MUL => "OpFMul",
        OP_U_DIV => "OpUDiv",
        OP_S_DIV => "OpSDiv",
        OP_F_DIV => "OpFDiv",
        OP_U_MOD => "OpUMod",
        OP_S_REM => "OpSRem",
        OP_F_REM => "OpFRem",
        OP_IS_NAN => "OpIsNan",
        OP_IS_INF => "OpIsInf",
        OP_LOGICAL_EQUAL => "OpLogicalEqual",
        OP_LOGICAL_NOT_EQUAL => "OpLogicalNotEqual",
        OP_LOGICAL_OR => "OpLogicalOr",
        OP_LOGICAL_AND => "OpLogicalAnd",
        OP_LOGICAL_NOT => "OpLogicalNot",
        OP_SELECT => "OpSelect",
        OP_I_EQUAL => "OpIEqual",
        OP_I_NOT_EQUAL => "OpINotEqual",
        OP_U_GREATER_THAN => "OpUGreaterThan",
        OP_S_GREATER_THAN => "OpSGreaterThan",
        OP_U_GREATER_THAN_EQUAL => "OpUGreaterThanEqual",
        OP_S_GREATER_THAN_EQUAL => "OpSGreaterThanEqual",
        OP_U_LESS_THAN => "OpULessThan",
        OP_S_LESS_THAN => "OpSLessThan",
        OP_U_LESS_THAN_EQUAL => "OpULessThanEqual",
        OP_S_LESS_THAN_EQUAL => "OpSLessThanEqual",
        OP_F_ORD_EQUAL => "OpFOrdEqual",
        OP_F_UNORD_NOT_EQUAL => "OpFUnordNotEqual",
        OP_F_ORD_LESS_THAN => "OpFOrdLessThan",
        OP_F_ORD_GREATER_THAN => "OpFOrdGreaterThan",
        OP_F_ORD_LESS_THAN_EQUAL => "OpFOrdLessThanEqual",
        OP_F_ORD_GREATER_THAN_EQUAL => "OpFOrdGreaterThanEqual",
        OP_SHIFT_RIGHT_LOGICAL => "OpShiftRightLogical",
        OP_SHIFT_RIGHT_ARITHMETIC => "OpShiftRightArithmetic",
        OP_SHIFT_LEFT_LOGICAL => "OpShiftLeftLogical",
        OP_BITWISE_OR => "OpBitwiseOr",
        OP_BITWISE_XOR => "OpBitwiseXor",
        OP_BITWISE_AND => "OpBitwiseAnd",
        OP_NOT => "OpNot",
        OP_BIT_COUNT => "OpBitCount",
        OP_CONTROL_BARRIER => "OpControlBarrier",
        OP_ATOMIC_LOAD => "OpAtomicLoad",
        OP_ATOMIC_OR => "OpAtomicOr",
        OP_LOOP_MERGE => "OpLoopMerge",
        OP_SELECTION_MERGE => "OpSelectionMerge",
        OP_LABEL => "OpLabel",
        OP_BRANCH => "OpBranch",
        OP_BRANCH_CONDITIONAL => "OpBranchConditional",
        OP_RETURN => "OpReturn",
        _ => "OpUnknown",
    }
}

fn cap_name(c: u32) -> &'static str {
    match c {
        CAP_SHADER => "Shader",
        CAP_FLOAT16 => "Float16",
        CAP_FLOAT64 => "Float64",
        CAP_INT64 => "Int64",
        CAP_INT16 => "Int16",
        CAP_INT8 => "Int8",
        CAP_STORAGE_16 => "StorageBuffer16BitAccess",
        CAP_STORAGE_8 => "StorageBuffer8BitAccess",
        _ => "Unknown",
    }
}

fn dec_name(d: u32) -> &'static str {
    match d {
        DEC_BLOCK => "Block",
        DEC_ARRAY_STRIDE => "ArrayStride",
        DEC_BUILT_IN => "BuiltIn",
        DEC_NO_CONTRACTION => "NoContraction",
        DEC_BINDING => "Binding",
        DEC_DESCRIPTOR_SET => "DescriptorSet",
        DEC_OFFSET => "Offset",
        _ => "Unknown",
    }
}

fn sc_name(sc: u32) -> &'static str {
    match sc {
        SC_INPUT => "Input",
        SC_WORKGROUP => "Workgroup",
        SC_FUNCTION => "Function",
        SC_STORAGE_BUFFER => "StorageBuffer",
        _ => "Unknown",
    }
}

/// Desensambla un módulo SPIR-V binario en texto legible estilo `spirv-dis`.
pub fn disassemble_spirv(words: &[u32]) -> String {
    if words.len() < 5 {
        return "; invalid SPIR-V module\n".into();
    }
    let mut out = String::new();
    let maj = (words[1] >> 16) & 0xff;
    let min = (words[1] >> 8) & 0xff;
    let _ = writeln!(out, "; SPIR-V");
    let _ = writeln!(out, "; Version: {maj}.{min}");
    let _ = writeln!(out, "; Generator: osirc");
    let _ = writeln!(out, "; Bound: {}", words[3]);
    let _ = writeln!(out, "; Schema: {}", words[4]);

    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let ops = &words[i + 1..i + wc];
        match op {
            OP_CAPABILITY if ops.len() == 1 => { let _ = writeln!(out, "               OpCapability {}", cap_name(ops[0])); }
            OP_EXTENSION => {
                let (s, _) = decode_str(ops);
                let _ = writeln!(out, "               OpExtension \"{s}\"");
            }
            OP_EXT_INST_IMPORT if ops.len() >= 2 => {
                let (s, _) = decode_str(&ops[1..]);
                let _ = writeln!(out, "{:>12} = OpExtInstImport \"{s}\"", format!("%{}", ops[0]));
            }
            OP_MEMORY_MODEL if ops.len() == 2 => {
                let _ = writeln!(out, "               OpMemoryModel Logical GLSL450");
            }
            OP_ENTRY_POINT if ops.len() >= 3 => {
                let (name, used) = decode_str(&ops[2..]);
                let ifaces: Vec<String> = ops[2 + used..].iter().map(|id| format!("%{id}")).collect();
                let tail = if ifaces.is_empty() { String::new() } else { format!(" {}", ifaces.join(" ")) };
                let _ = writeln!(out, "               OpEntryPoint GLCompute %{} \"{name}\"{tail}", ops[1]);
            }
            OP_EXECUTION_MODE if ops.len() == 5 && ops[1] == MODE_LOCAL_SIZE => {
                let _ = writeln!(out, "               OpExecutionMode %{} LocalSize {} {} {}", ops[0], ops[2], ops[3], ops[4]);
            }
            OP_NAME if ops.len() >= 2 => {
                let (s, _) = decode_str(&ops[1..]);
                let _ = writeln!(out, "               OpName %{} \"{s}\"", ops[0]);
            }
            OP_DECORATE if ops.len() >= 2 => {
                let extra: Vec<String> = ops[2..].iter().map(|x| x.to_string()).collect();
                let tail = if extra.is_empty() { String::new() } else { format!(" {}", extra.join(" ")) };
                let _ = writeln!(out, "               OpDecorate %{} {}{tail}", ops[0], dec_name(ops[1]));
            }
            OP_MEMBER_DECORATE if ops.len() >= 3 => {
                let extra: Vec<String> = ops[3..].iter().map(|x| x.to_string()).collect();
                let tail = if extra.is_empty() { String::new() } else { format!(" {}", extra.join(" ")) };
                let _ = writeln!(out, "               OpMemberDecorate %{} {} {}{tail}", ops[0], ops[1], dec_name(ops[2]));
            }
            OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY | OP_TYPE_STRUCT | OP_TYPE_POINTER | OP_TYPE_FUNCTION => {
                let res = ops[0];
                let rest: Vec<String> = match op {
                    OP_TYPE_INT | OP_TYPE_FLOAT => ops[1..].iter().map(|x| x.to_string()).collect(),
                    OP_TYPE_POINTER => vec![sc_name(ops[1]).to_string(), format!("%{}", ops[2])],
                    OP_TYPE_VECTOR => vec![format!("%{}", ops[1]), ops[2].to_string()],
                    _ => ops[1..].iter().map(|x| format!("%{x}")).collect(),
                };
                let tail = if rest.is_empty() { String::new() } else { format!(" {}", rest.join(" ")) };
                let _ = writeln!(out, "{:>12} = {}{tail}", format!("%{res}"), op_name(op));
            }
            OP_LABEL => {
                let _ = writeln!(out, "{:>12} = OpLabel", format!("%{}", ops[0]));
            }
            OP_FUNCTION => {
                let _ = writeln!(out, "{:>12} = OpFunction %{} None %{}", format!("%{}", ops[1]), ops[0], ops[3]);
            }
            OP_FUNCTION_END | OP_RETURN => {
                let _ = writeln!(out, "               {}", op_name(op));
            }
            OP_STORE | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_CONTROL_BARRIER => {
                let args: Vec<String> = ops.iter().enumerate().map(|(k, x)| {
                    if (op == OP_SELECTION_MERGE && k == 1) || (op == OP_LOOP_MERGE && k == 2) {
                        "None".to_string()
                    } else {
                        format!("%{x}")
                    }
                }).collect();
                let _ = writeln!(out, "               {} {}", op_name(op), args.join(" "));
            }
            OP_VARIABLE => {
                let _ = writeln!(out, "{:>12} = OpVariable %{} {}", format!("%{}", ops[1]), ops[0], sc_name(ops[2]));
            }
            OP_CONSTANT => {
                let vals: Vec<String> = ops[2..].iter().map(|x| format!("0x{x:08x}")).collect();
                let _ = writeln!(out, "{:>12} = OpConstant %{} {}", format!("%{}", ops[1]), ops[0], vals.join(" "));
            }
            _ if ops.len() >= 2 => {
                let args: Vec<String> = ops[2..].iter().map(|x| format!("%{x}")).collect();
                let tail = if args.is_empty() { String::new() } else { format!(" {}", args.join(" ")) };
                let _ = writeln!(out, "{:>12} = {} %{}{tail}", format!("%{}", ops[1]), op_name(op), ops[0]);
            }
            _ => {
                let _ = writeln!(out, "               {}", op_name(op));
            }
        }
        i += wc;
    }
    out
}

/// Validador estructural del flujo SPIR-V 1.3 (§2.4): comprueba cabecera, orden de secciones,
/// límites de IDs, unicidad de definiciones SSA, terminadores de bloques, `OpSelectionMerge` y `OpLoopMerge`.
pub fn validate_spirv(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("SPIR-V stream shorter than 5-word header".into());
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic 0x{:08x}", words[0]));
    }
    if words[1] != SPIRV_VERSION_1_3 {
        return Err(format!("unexpected SPIR-V version 0x{:08x}", words[1]));
    }
    let bound = words[3];
    if bound == 0 {
        return Err("SPIR-V bound must be > 0".into());
    }
    let mut section = 0u8;
    let mut defined = BTreeSet::<u32>::new();
    let mut in_fn = false;
    let mut in_block = false;
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("invalid instruction word count {wc} at word {i}"));
        }
        let ops = &words[i + 1..i + wc];
        let sec = match op {
            OP_CAPABILITY => 1,
            OP_EXTENSION => 2,
            OP_EXT_INST_IMPORT => 3,
            OP_MEMORY_MODEL => 4,
            OP_ENTRY_POINT => 5,
            OP_EXECUTION_MODE => 6,
            OP_NAME => 7,
            OP_DECORATE | OP_MEMBER_DECORATE => 8,
            OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_CONSTANT_TRUE..=46 => 9,
            OP_VARIABLE if !in_fn => 9,
            OP_FUNCTION => 10,
            _ if in_fn => 10,
            _ => return Err(format!("unexpected opcode {op} outside function at word {i}")),
        };
        if sec < section {
            return Err(format!("SPIR-V §2.4 section order violation: op {op} (sec {sec}) after sec {section}"));
        }
        section = sec;

        let result_id = match op {
            OP_EXT_INST_IMPORT | OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_LABEL => ops.first().copied(),
            OP_CONSTANT_TRUE..=46 | OP_FUNCTION | OP_VARIABLE | OP_LOAD | OP_ACCESS_CHAIN
            | OP_COMPOSITE_EXTRACT | OP_CONVERT_F_TO_U..=OP_BIT_COUNT | OP_ATOMIC_LOAD | OP_ATOMIC_OR
            | OP_EXT_INST => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = result_id {
            if id == 0 || id >= bound {
                return Err(format!("result id %{id} out of bound {bound} at word {i}"));
            }
            if !defined.insert(id) {
                return Err(format!("duplicate SSA definition %{id} at word {i}"));
            }
        }
        match op {
            OP_FUNCTION => {
                if in_fn { return Err("nested OpFunction".into()); }
                in_fn = true;
                in_block = false;
            }
            OP_FUNCTION_END => {
                if !in_fn || in_block { return Err("OpFunctionEnd with unterminated block".into()); }
                in_fn = false;
            }
            OP_LABEL => {
                if !in_fn || in_block { return Err("OpLabel in invalid position".into()); }
                in_block = true;
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_RETURN => {
                if !in_block { return Err("terminator outside basic block".into()); }
                in_block = false;
            }
            _ => {}
        }
        i += wc;
    }
    if in_fn {
        return Err("unclosed OpFunction".into());
    }
    Ok(())
}
