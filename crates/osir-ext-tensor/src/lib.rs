//! `osir-ext-tensor`: Extensión opcional de computación tensorial y cuantización
//! para el producto **OSIR Inference Engine** (comparable a vLLM).
//!
//! Mantiene `OSIR-Core` 100% universal (sin primitivas acopladas a LLMs ni tensores):
//! los operadores de inferencia (W8A32 Quantized MatVec, RMSNorm, futura PagedAttention)
//! viven en esta extensión y reutilizan la misma disciplina de regiones disjuntas,
//! contratos numéricos (`approx`/`reassoc`) y backends heterogéneos CPU + GPU.

pub mod llama_block;
pub use llama_block::{emit_llama_block_metal, emit_qmatvec_i4_cpu_llvm, emit_qmatvec_i4_cpu_llvm_mt};

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    /// Pesos `i8` por fila con escala `f32` por fila, activaciones `f32` (W8A32).
    Int8RowwiseF32,
}

#[derive(Debug, Clone)]
pub struct QuantMatVecSpec {
    pub name: String,
    pub scheme: QuantScheme,
    pub rows: usize,
    pub cols: usize,
}

/// Emite LLVM IR CPU (SIMD NEON/AVX2) para Quantized MatVec W8A32 con
/// dequantización fusionada en registros (`sitofp i8 -> float` + `fmul`/`fadd reassoc contract`)
/// sin materializar nunca la matriz de pesos en FP32 en RAM.
pub fn emit_qmatvec_cpu_llvm(spec: &QuantMatVecSpec) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "; OSIR Inference Engine (osir-ext-tensor): fused W8A32 Quantized MatVec (CPU LLVM)\n\
         define void @{}(ptr noalias readonly %w_i8, ptr noalias readonly %scales, ptr noalias readonly %x, ptr noalias writeonly %y, i64 %rows, i64 %cols) local_unnamed_addr {{\n\
         entry:\n\
         \x20 %empty_r = icmp eq i64 %rows, 0\n\
         \x20 %empty_c = icmp eq i64 %cols, 0\n\
         \x20 %skip = or i1 %empty_r, %empty_c\n\
         \x20 br i1 %skip, label %done, label %row_loop\n\
         row_loop:\n\
         \x20 %r = phi i64 [ 0, %entry ], [ %r.next, %row_latch ]\n\
         \x20 %row_off = mul nuw nsw i64 %r, %cols\n\
         \x20 %row_ptr = getelementptr inbounds i8, ptr %w_i8, i64 %row_off\n\
         \x20 %sc_ptr = getelementptr inbounds float, ptr %scales, i64 %r\n\
         \x20 %sc = load float, ptr %sc_ptr, align 4\n\
         \x20 br label %col_loop\n\
         col_loop:\n\
         \x20 %c = phi i64 [ 0, %row_loop ], [ %c.next, %col_loop ]\n\
         \x20 %acc = phi float [ 0.0, %row_loop ], [ %acc.next, %col_loop ]\n\
         \x20 %wp = getelementptr inbounds i8, ptr %row_ptr, i64 %c\n\
         \x20 %xp = getelementptr inbounds float, ptr %x, i64 %c\n\
         \x20 %wb = load i8, ptr %wp, align 1\n\
         \x20 %wf = sitofp i8 %wb to float\n\
         \x20 %xv = load float, ptr %xp, align 4\n\
         \x20 %prod = fmul reassoc contract float %wf, %xv\n\
         \x20 %acc.next = fadd reassoc contract float %acc, %prod\n\
         \x20 %c.next = add nuw nsw i64 %c, 1\n\
         \x20 %cdone = icmp eq i64 %c.next, %cols\n\
         \x20 br i1 %cdone, label %row_latch, label %col_loop\n\
         row_latch:\n\
         \x20 %scaled = fmul reassoc contract float %acc.next, %sc\n\
         \x20 %yp = getelementptr inbounds float, ptr %y, i64 %r\n\
         \x20 store float %scaled, ptr %yp, align 4\n\
         \x20 %r.next = add nuw nsw i64 %r, 1\n\
         \x20 %rdone = icmp eq i64 %r.next, %rows\n\
         \x20 br i1 %rdone, label %done, label %row_loop\n\
         done:\n\
         \x20 ret void\n\
         }}\n",
        spec.name
    );
    out
}

/// Emite kernel GPU Metal (Apple Silicon Unified Memory) para Quantized MatVec W8A32:
/// - Un `simdgroup` (32 hilos) coopera por fila para maximizar ancho de banda coalescido de `w_i8` (char4).
/// - Dequantización `int8 -> float` fusionada en registros + reducción `simd_sum` sin barreras de threadgroup.
pub fn emit_qmatvec_metal_gpu(spec: &QuantMatVecSpec) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// OSIR Inference Engine (osir-ext-tensor): fused W8A32 Quantized MatVec (GPU Metal)\n\
         #include <metal_stdlib>\n\
         using namespace metal;\n\n\
         kernel void {}(\n\
         \tdevice const char4* w_i8   [[buffer(0)]],\n\
         \tdevice const float* scales [[buffer(1)]],\n\
         \tdevice const float4* x     [[buffer(2)]],\n\
         \tdevice float* y            [[buffer(3)]],\n\
         \tconstant uint& rows        [[buffer(4)]],\n\
         \tconstant uint& cols4       [[buffer(5)]],\n\
         \tuint sgid                  [[simdgroup_index_in_threadgroup]],\n\
         \tuint lane                  [[thread_index_in_simdgroup]],\n\
         \tuint tgid                  [[threadgroup_position_in_grid]]) {{\n\
         \t// 4 simdgroups (128 threads) per threadgroup -> 4 rows per threadgroup.\n\
         \tuint row = tgid * 4u + sgid;\n\
         \tif (row >= rows) return;\n\
         \tdevice const char4* w_row = w_i8 + (ulong)row * (ulong)cols4;\n\
         \tfloat acc = 0.0f;\n\
         \tfor (uint c = lane; c < cols4; c += 32u) {{\n\
         \t\tchar4 wq = w_row[c];\n\
         \t\tfloat4 wf = float4(wq);\n\
         \t\tfloat4 xv = x[c];\n\
         \t\tacc += dot(wf, xv);\n\
         \t}}\n\
         \tfloat sum = simd_sum(acc);\n\
         \tif (lane == 0u) {{\n\
         \t\ty[row] = sum * scales[row];\n\
         \t}}\n\
         }}\n",
        spec.name
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_cpu_and_metal_qmatvec() {
        let spec = QuantMatVecSpec {
            name: "qmatvec_i8_f32".to_string(),
            scheme: QuantScheme::Int8RowwiseF32,
            rows: 4096,
            cols: 4096,
        };
        let ll = emit_qmatvec_cpu_llvm(&spec);
        assert!(ll.contains("define void @qmatvec_i8_f32"));
        assert!(ll.contains("sitofp i8 %wb to float"));
        let metal = emit_qmatvec_metal_gpu(&spec);
        assert!(metal.contains("kernel void qmatvec_i8_f32"));
        assert!(metal.contains("simd_sum"));

        let llama_metal = emit_llama_block_metal();
        assert!(llama_metal.contains("kernel void qmatvec_i4_f32"));
        assert!(llama_metal.contains("kernel void rmsnorm_f32"));
        assert!(llama_metal.contains("kernel void rope_f32"));
        assert!(llama_metal.contains("kernel void swiglu_f32"));
        assert!(llama_metal.contains("kernel void paged_attention_splitk_f32"));
        assert!(llama_metal.contains("kernel void paged_attention_reduce_f32"));

        let q4_cpu = emit_qmatvec_i4_cpu_llvm();
        assert!(q4_cpu.contains("define void @qmatvec_i4_f32"));

        let q4_mt = emit_qmatvec_i4_cpu_llvm_mt(6);
        assert!(q4_mt.contains("define internal void @qmatvec_i4_worker"));
        assert!(q4_mt.contains("call void @osir_rt_par_for(i64 %rows, i64 6, ptr @qmatvec_i4_worker"));
    }
}
