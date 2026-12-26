//! Operadores completos de un bloque Transformer Llama/Qwen para `OSIR Inference Engine`:
//!   1. `qmatvec_i4_f32` (W4A32 empaquetado 2 pesos/byte, escala por grupo de 32 — estilo Q4_0)
//!   2. `rmsnorm_f32`    (RMSNorm con reducción `simd_sum`)
//!   3. `rope_f32`       (Rotary Positional Embedding in-place para Q y K)
//!   4. `swiglu_f32`     (SiLU(gate) * up fusionado sin buffer intermedio)
//!   5. `paged_attention_f32` (PagedAttention GQA estilo vLLM con tabla de bloques físicos y softmax online)

use std::fmt::Write;

/// Emite el paquete completo de kernels GPU Metal de un bloque Transformer Llama/Qwen
/// (`W4A32` + `RMSNorm` + `RoPE` + `SwiGLU` + `PagedAttention GQA`).
pub fn emit_llama_block_metal() -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// OSIR Inference Engine (osir-ext-tensor) — Complete Llama/Qwen Decode Block (Metal)\n\
         // Operators: W4A32 Q4_0 MatVec · RMSNorm · RoPE · Fused SwiGLU · PagedAttention GQA\n\
         #include <metal_stdlib>\n\
         using namespace metal;\n"
    );

    // 1. W4A32 Quantized MatVec v0.2 (group_size = 32):
    // - Cada grupo de 32 pesos ocupa exactamente 16 bytes = 1 carga vectorizada `uint4` (128-bit)!
    // - Desempaquetado en registros a `float4` + `dot(float4, float4)` con `x` en `float4`.
    // - 4 simdgroups (128 hilos) por threadgroup procesando 4 filas en paralelo.
    let _ = writeln!(
        out,
        "inline float dot_u32_f4(uint word, float4 x0, float4 x1) {{\n\
         \t// 8 pesos INT4 empaquetados en 32 bits: pares (lo, hi) por byte.\n\
         \tfloat4 w0 = float4(\n\
         \t\tfloat(int((word      ) & 0xFu) - 8),\n\
         \t\tfloat(int((word >>  4) & 0xFu) - 8),\n\
         \t\tfloat(int((word >>  8) & 0xFu) - 8),\n\
         \t\tfloat(int((word >> 12) & 0xFu) - 8)\n\
         \t);\n\
         \tfloat4 w1 = float4(\n\
         \t\tfloat(int((word >> 16) & 0xFu) - 8),\n\
         \t\tfloat(int((word >> 20) & 0xFu) - 8),\n\
         \t\tfloat(int((word >> 24) & 0xFu) - 8),\n\
         \t\tfloat(int((word >> 28) & 0xFu) - 8)\n\
         \t);\n\
         \treturn dot(w0, x0) + dot(w1, x1);\n\
         }}\n\n\
         kernel void qmatvec_i4_f32(\n\
         \tdevice const uint4* w_packed [[buffer(0)]],\n\
         \tdevice const float* scales   [[buffer(1)]],\n\
         \tdevice const float4* x       [[buffer(2)]],\n\
         \tdevice float* y              [[buffer(3)]],\n\
         \tconstant uint& rows          [[buffer(4)]],\n\
         \tconstant uint& cols          [[buffer(5)]],\n\
         \tuint sgid                    [[simdgroup_index_in_threadgroup]],\n\
         \tuint lane                    [[thread_index_in_simdgroup]],\n\
         \tuint tgid                    [[threadgroup_position_in_grid]]) {{\n\
         \tuint row = tgid * 4u + sgid;\n\
         \tif (row >= rows) return;\n\
         \tuint num_groups = cols >> 5;\n\
         \tdevice const uint4* w_row = w_packed + (ulong)row * (ulong)num_groups;\n\
         \tdevice const float* s_row = scales + (ulong)row * (ulong)num_groups;\n\
         \tfloat acc = 0.0f;\n\
         \tfor (uint g = lane; g < num_groups; g += 32u) {{\n\
         \t\tuint4 qv = w_row[g];\n\
         \t\tdevice const float4* xp = x + (ulong)g * 8ul;\n\
         \t\tfloat gsum = dot_u32_f4(qv.x, xp[0], xp[1])\n\
         \t\t           + dot_u32_f4(qv.y, xp[2], xp[3])\n\
         \t\t           + dot_u32_f4(qv.z, xp[4], xp[5])\n\
         \t\t           + dot_u32_f4(qv.w, xp[6], xp[7]);\n\
         \t\tacc = fma(gsum, s_row[g], acc);\n\
         \t}}\n\
         \tfloat total = simd_sum(acc);\n\
         \tif (lane == 0u) {{ y[row] = total; }}\n\
         }}\n\n\
         // Kernel FUSIONADO v0.3: Gate + Up W4A32 + SwiGLU con 0 KB SRAM (máxima ocupación GPU M4,\n\
         // lee x desde L1/L2 1 sola vez y elimina bGate y bUp en VRAM!).\n\
         kernel void qmatvec_i4_gate_up_swiglu_f32(\n\
         \tdevice const uint4* w_gate   [[buffer(0)]],\n\
         \tdevice const float* s_gate   [[buffer(1)]],\n\
         \tdevice const uint4* w_up     [[buffer(2)]],\n\
         \tdevice const float* s_up     [[buffer(3)]],\n\
         \tdevice const float4* x       [[buffer(4)]],\n\
         \tdevice float* out_swiglu     [[buffer(5)]],\n\
         \tconstant uint& rows          [[buffer(6)]],\n\
         \tconstant uint& cols          [[buffer(7)]],\n\
         \tuint sgid                    [[simdgroup_index_in_threadgroup]],\n\
         \tuint lane                    [[thread_index_in_simdgroup]],\n\
         \tuint tgid                    [[threadgroup_position_in_grid]]) {{\n\
         \tuint row = tgid * 4u + sgid;\n\
         \tif (row >= rows) return;\n\
         \tuint num_groups = cols >> 5;\n\
         \tulong roff = (ulong)row * (ulong)num_groups;\n\
         \tdevice const uint4* wg_row = w_gate + roff;\n\
         \tdevice const float* sg_row = s_gate + roff;\n\
         \tdevice const uint4* wu_row = w_up + roff;\n\
         \tdevice const float* su_row = s_up + roff;\n\
         \tfloat acc_g = 0.0f;\n\
         \tfloat acc_u = 0.0f;\n\
         \tfor (uint g = lane; g < num_groups; g += 32u) {{\n\
         \t\tdevice const float4* xp = x + (ulong)g * 8ul;\n\
         \t\tfloat4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];\n\
         \t\tfloat4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];\n\
         \t\tuint4 qg = wg_row[g];\n\
         \t\tuint4 qu = wu_row[g];\n\
         \t\tfloat gg = dot_u32_f4(qg.x, x0, x1) + dot_u32_f4(qg.y, x2, x3)\n\
         \t\t         + dot_u32_f4(qg.z, x4, x5) + dot_u32_f4(qg.w, x6, x7);\n\
         \t\tfloat gu = dot_u32_f4(qu.x, x0, x1) + dot_u32_f4(qu.y, x2, x3)\n\
         \t\t         + dot_u32_f4(qu.z, x4, x5) + dot_u32_f4(qu.w, x6, x7);\n\
         \t\tacc_g = fma(gg, sg_row[g], acc_g);\n\
         \t\tacc_u = fma(gu, su_row[g], acc_u);\n\
         \t}}\n\
         \tfloat gv = simd_sum(acc_g);\n\
         \tfloat uv = simd_sum(acc_u);\n\
         \tif (lane == 0u) {{\n\
         \t\tfloat silu = gv / (1.0f + exp(-gv));\n\
         \t\tout_swiglu[row] = silu * uv;\n\
         \t}}\n\
         }}\n"
    );

    // 2. RMSNorm con peso gamma (1 threadgroup de 256 hilos para dim=4096).
    let _ = writeln!(
        out,
        "kernel void rmsnorm_f32(\n\
         \tdevice const float* x     [[buffer(0)]],\n\
         \tdevice const float* gamma [[buffer(1)]],\n\
         \tdevice float* out         [[buffer(2)]],\n\
         \tconstant uint& dim        [[buffer(3)]],\n\
         \tconstant float& eps       [[buffer(4)]],\n\
         \tuint lid                  [[thread_position_in_threadgroup]]) {{\n\
         \tthreadgroup float shared[256];\n\
         \tfloat sq = 0.0f;\n\
         \tfor (uint i = lid; i < dim; i += 256u) {{\n\
         \t\tfloat v = x[i];\n\
         \t\tsq = fma(v, v, sq);\n\
         \t}}\n\
         \tshared[lid] = sq;\n\
         \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \tfor (uint s = 128u; s > 0u; s >>= 1u) {{\n\
         \t\tif (lid < s) shared[lid] += shared[lid + s];\n\
         \t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t}}\n\
         \tfloat inv_rms = rsqrt(shared[0] / float(dim) + eps);\n\
         \tfor (uint i = lid; i < dim; i += 256u) {{\n\
         \t\tout[i] = x[i] * inv_rms * gamma[i];\n\
         \t}}\n\
         }}\n"
    );

    // 3. RoPE (Rotary Positional Embedding) in-place sobre Q/K.
    let _ = writeln!(
        out,
        "kernel void rope_f32(\n\
         \tdevice float* vec         [[buffer(0)]],\n\
         \tconstant uint& num_heads  [[buffer(1)]],\n\
         \tconstant uint& head_dim   [[buffer(2)]],\n\
         \tconstant uint& pos        [[buffer(3)]],\n\
         \tconstant float& theta     [[buffer(4)]],\n\
         \tuint gid                  [[thread_position_in_grid]]) {{\n\
         \tuint half_dim = head_dim >> 1;\n\
         \tuint total_pairs = num_heads * half_dim;\n\
         \tif (gid >= total_pairs) return;\n\
         \tuint h = gid / half_dim;\n\
         \tuint p = gid % half_dim;\n\
         \tfloat freq = pow(theta, -float(2u * p) / float(head_dim));\n\
         \tfloat angle = float(pos) * freq;\n\
         \tfloat c = cos(angle);\n\
         \tfloat s = sin(angle);\n\
         \tuint idx0 = h * head_dim + 2u * p;\n\
         \tuint idx1 = idx0 + 1u;\n\
         \tfloat x0 = vec[idx0];\n\
         \tfloat x1 = vec[idx1];\n\
         \tvec[idx0] = x0 * c - x1 * s;\n\
         \tvec[idx1] = x0 * s + x1 * c;\n\
         }}\n"
    );

    // 4. Fused SwiGLU + Residual add helper.
    let _ = writeln!(
        out,
        "kernel void swiglu_f32(\n\
         \tdevice const float* gate [[buffer(0)]],\n\
         \tdevice const float* up   [[buffer(1)]],\n\
         \tdevice float* out        [[buffer(2)]],\n\
         \tconstant uint& n         [[buffer(3)]],\n\
         \tuint gid                 [[thread_position_in_grid]]) {{\n\
         \tif (gid >= n) return;\n\
         \tfloat g = gate[gid];\n\
         \tfloat silu = g / (1.0f + exp(-g));\n\
         \tout[gid] = silu * up[gid];\n\
         }}\n\n\
         kernel void add_residual_f32(\n\
         \tdevice float* dst       [[buffer(0)]],\n\
         \tdevice const float* src [[buffer(1)]],\n\
         \tconstant uint& n        [[buffer(2)]],\n\
         \tuint gid                [[thread_position_in_grid]]) {{\n\
         \tif (gid < n) {{ dst[gid] += src[gid]; }}\n\
         }}\n"
    );

    // 5. PagedAttention GQA v0.2 con FlashDecoding Split-K (8 splits paralelos por cabeza) + `simd_sum`:
    // - Fase 1 (`paged_attention_splitk_f32`): grid = (num_q_heads, num_splits) = 32 x 8 = 256 threadgroups!
    //   Cada threadgroup (32 hilos = 1 simdgroup!) procesa `head_dim=128` como 4 `float` por hilo (`float4`),
    //   usando `simd_sum` sin NINGUNA barrera de threadgroup!
    // - Fase 2 (`paged_attention_reduce_f32`): combina los `num_splits` resultados parciales con log-sum-exp exacto.
    let _ = writeln!(
        out,
        "kernel void paged_attention_splitk_f32(\n\
         \tdevice const float4* q           [[buffer(0)]],\n\
         \tdevice const half4* k_cache      [[buffer(1)]],\n\
         \tdevice const half4* v_cache      [[buffer(2)]],\n\
         \tdevice const uint* block_table   [[buffer(3)]],\n\
         \tdevice float4* partial_out       [[buffer(4)]],\n\
         \tdevice float2* partial_ms        [[buffer(5)]],\n\
         \tconstant uint& seq_len           [[buffer(6)]],\n\
         \tconstant uint& block_size        [[buffer(7)]],\n\
         \tconstant uint& num_kv_heads      [[buffer(8)]],\n\
         \tconstant uint& gqa_ratio         [[buffer(9)]],\n\
         \tconstant uint& num_splits        [[buffer(10)]],\n\
         \tuint2 tgid                       [[threadgroup_position_in_grid]],\n\
         \tuint lane                        [[thread_index_in_simdgroup]]) {{\n\
         \t// head_dim = 128 = 32 * float4 -> exactamente 1 simdgroup (32 hilos) por cabeza/split!\n\
         \tuint q_head = tgid.x;\n\
         \tuint split_id = tgid.y;\n\
         \tuint kv_head = q_head / gqa_ratio;\n\
         \tuint chunk = (seq_len + num_splits - 1u) / num_splits;\n\
         \tuint t_start = split_id * chunk;\n\
         \tuint t_end = min(t_start + chunk, seq_len);\n\
         \tfloat4 qv = q[(ulong)q_head * 32ul + lane];\n\
         \tfloat inv_sqrt_d = rsqrt(128.0f);\n\
         \tfloat running_max = -1e30f;\n\
         \tfloat running_sum = 0.0f;\n\
         \tfloat4 acc_out = float4(0.0f);\n\
         \tulong tok_stride4 = (ulong)num_kv_heads * 32ul;\n\
         \tulong blk_stride4 = (ulong)block_size * tok_stride4;\n\
         \tfor (uint t = t_start; t < t_end; ++t) {{\n\
         \t\tuint phys_blk = block_table[t / block_size];\n\
         \t\tuint blk_off = t % block_size;\n\
         \t\tulong base4 = (ulong)phys_blk * blk_stride4 + (ulong)blk_off * tok_stride4 + (ulong)kv_head * 32ul;\n\
         \t\tfloat4 kv = float4(k_cache[base4 + lane]);\n\
         \t\tfloat4 vv = float4(v_cache[base4 + lane]);\n\
         \t\tfloat score = simd_sum(dot(qv, kv)) * inv_sqrt_d;\n\
         \t\tfloat new_max = max(running_max, score);\n\
         \t\tfloat exp_old = exp(running_max - new_max);\n\
         \t\tfloat exp_cur = exp(score - new_max);\n\
         \t\trunning_sum = running_sum * exp_old + exp_cur;\n\
         \t\tacc_out = acc_out * exp_old + exp_cur * vv;\n\
         \t\trunning_max = new_max;\n\
         \t}}\n\
         \tulong out_idx = ((ulong)q_head * (ulong)num_splits + (ulong)split_id);\n\
         \tpartial_out[out_idx * 32ul + lane] = acc_out;\n\
         \tif (lane == 0u) {{ partial_ms[out_idx] = float2(running_max, running_sum); }}\n\
         }}\n\n\
         kernel void paged_attention_reduce_f32(\n\
         \tdevice const float4* partial_out [[buffer(0)]],\n\
         \tdevice const float2* partial_ms  [[buffer(1)]],\n\
         \tdevice float4* out               [[buffer(2)]],\n\
         \tconstant uint& num_splits        [[buffer(3)]],\n\
         \tuint q_head                      [[threadgroup_position_in_grid]],\n\
         \tuint lane                        [[thread_index_in_simdgroup]]) {{\n\
         \tfloat g_max = -1e30f;\n\
         \tulong base_ms = (ulong)q_head * (ulong)num_splits;\n\
         \tfor (uint s = 0; s < num_splits; ++s) {{\n\
         \t\tg_max = max(g_max, partial_ms[base_ms + s].x);\n\
         \t}}\n\
         \tfloat g_sum = 0.0f;\n\
         \tfloat4 g_acc = float4(0.0f);\n\
         \tfor (uint s = 0; s < num_splits; ++s) {{\n\
         \t\tfloat2 ms = partial_ms[base_ms + s];\n\
         \t\tif (ms.y > 0.0f) {{\n\
         \t\t\tfloat w = exp(ms.x - g_max);\n\
         \t\t\tg_sum += ms.y * w;\n\
         \t\t\tg_acc += partial_out[(base_ms + s) * 32ul + lane] * w;\n\
         \t\t}}\n\
         \t}}\n\
         \tout[(ulong)q_head * 32ul + lane] = g_acc / g_sum;\n\
         }}\n"
    );

    out
}

/// Emite LLVM IR CPU para W4A32 Quantized MatVec (`qmatvec_i4_f32`) con soporte
/// multi-hilo opcional sobre particiones disjuntas de filas (`osir_rt_par_for`).
pub fn emit_qmatvec_i4_cpu_llvm() -> String {
    emit_qmatvec_i4_cpu_llvm_mt(1)
}

pub fn emit_qmatvec_i4_cpu_llvm_mt(threads: u32) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "; OSIR Inference Engine (osir-ext-tensor): fused W4A32 Q4_0 Quantized MatVec (CPU LLVM, threads={threads})"
    );
    if threads > 1 {
        let _ = writeln!(out, "declare void @osir_rt_par_for(i64, i64, ptr, ptr)");
        let _ = writeln!(out, "declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)");
        let _ = writeln!(out, "%Q4Ctx = type {{ ptr, ptr, ptr, ptr, i64 }}\n");
        let _ = writeln!(
            out,
            "define internal void @qmatvec_i4_worker(i64 %start, i64 %end, ptr readonly %ctx) {{\n\
             entry:\n\
             \x20 %wp.p = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 0\n\
             \x20 %sp.p = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 1\n\
             \x20 %xp.p = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 2\n\
             \x20 %yp.p = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 3\n\
             \x20 %cp.p = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 4\n\
             \x20 %w_packed = load ptr, ptr %wp.p, align 8\n\
             \x20 %scales = load ptr, ptr %sp.p, align 8\n\
             \x20 %x = load ptr, ptr %xp.p, align 8\n\
             \x20 %y = load ptr, ptr %yp.p, align 8\n\
             \x20 %cols = load i64, ptr %cp.p, align 8\n\
             \x20 %groups = lshr i64 %cols, 5\n\
             \x20 %half_cols = lshr i64 %cols, 1\n\
             \x20 %empty = icmp sge i64 %start, %end\n\
             \x20 br i1 %empty, label %done, label %row_loop\n\
             row_loop:\n\
             \x20 %r = phi i64 [ %start, %entry ], [ %r.next, %row_latch ]\n\
             \x20 %w_row_off = mul nuw nsw i64 %r, %half_cols\n\
             \x20 %w_row = getelementptr inbounds i8, ptr %w_packed, i64 %w_row_off\n\
             \x20 %s_row_off = mul nuw nsw i64 %r, %groups\n\
             \x20 %s_row = getelementptr inbounds float, ptr %scales, i64 %s_row_off\n\
             \x20 br label %grp_loop\n\
             grp_loop:\n\
             \x20 %g = phi i64 [ 0, %row_loop ], [ %g.next, %grp_latch ]\n\
             \x20 %racc = phi float [ 0.0, %row_loop ], [ %racc.next, %grp_latch ]\n\
             \x20 %sc_ptr = getelementptr inbounds float, ptr %s_row, i64 %g\n\
             \x20 %sc = load float, ptr %sc_ptr, align 4\n\
             \x20 %g_byte_off = shl nuw nsw i64 %g, 4\n\
             \x20 %g_x_off = shl nuw nsw i64 %g, 5\n\
             \x20 br label %vec_loop\n\
             vec_loop:\n\
             \x20 %k = phi i64 [ 0, %grp_loop ], [ %k.next, %vec_loop ]\n\
             \x20 %vacc = phi <4 x float> [ zeroinitializer, %grp_loop ], [ %vacc2, %vec_loop ]\n\
             \x20 %k4 = shl nuw nsw i64 %k, 2\n\
             \x20 %k8 = shl nuw nsw i64 %k, 3\n\
             \x20 %boff = add nuw nsw i64 %g_byte_off, %k4\n\
             \x20 %gp = getelementptr inbounds i8, ptr %w_row, i64 %boff\n\
             \x20 %packed = load <4 x i8>, ptr %gp, align 1\n\
             \x20 %lo_u = and <4 x i8> %packed, <i8 15, i8 15, i8 15, i8 15>\n\
             \x20 %hi_u = lshr <4 x i8> %packed, <i8 4, i8 4, i8 4, i8 4>\n\
             \x20 %lo_s = sub <4 x i8> %lo_u, <i8 8, i8 8, i8 8, i8 8>\n\
             \x20 %hi_s = sub <4 x i8> %hi_u, <i8 8, i8 8, i8 8, i8 8>\n\
             \x20 %lo_f = sitofp <4 x i8> %lo_s to <4 x float>\n\
             \x20 %hi_f = sitofp <4 x i8> %hi_s to <4 x float>\n\
             \x20 %xoff = add nuw nsw i64 %g_x_off, %k8\n\
             \x20 %xp0 = getelementptr inbounds float, ptr %x, i64 %xoff\n\
             \x20 %xp1 = getelementptr inbounds float, ptr %xp0, i64 4\n\
             \x20 %xv0 = load <4 x float>, ptr %xp0, align 4\n\
             \x20 %xv1 = load <4 x float>, ptr %xp1, align 4\n\
             \x20 %x_even = shufflevector <4 x float> %xv0, <4 x float> %xv1, <4 x i32> <i32 0, i32 2, i32 4, i32 6>\n\
             \x20 %x_odd  = shufflevector <4 x float> %xv0, <4 x float> %xv1, <4 x i32> <i32 1, i32 3, i32 5, i32 7>\n\
             \x20 %p0 = fmul reassoc contract <4 x float> %lo_f, %x_even\n\
             \x20 %vacc1 = fadd reassoc contract <4 x float> %vacc, %p0\n\
             \x20 %p1 = fmul reassoc contract <4 x float> %hi_f, %x_odd\n\
             \x20 %vacc2 = fadd reassoc contract <4 x float> %vacc1, %p1\n\
             \x20 %k.next = add nuw nsw i64 %k, 1\n\
             \x20 %kdone = icmp eq i64 %k.next, 4\n\
             \x20 br i1 %kdone, label %grp_latch, label %vec_loop\n\
             grp_latch:\n\
             \x20 %gsum = call reassoc contract float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %vacc2)\n\
             \x20 %scaled = fmul reassoc contract float %gsum, %sc\n\
             \x20 %racc.next = fadd reassoc contract float %racc, %scaled\n\
             \x20 %g.next = add nuw nsw i64 %g, 1\n\
             \x20 %gdone = icmp eq i64 %g.next, %groups\n\
             \x20 br i1 %gdone, label %row_latch, label %grp_loop\n\
             row_latch:\n\
             \x20 %yp = getelementptr inbounds float, ptr %y, i64 %r\n\
             \x20 store float %racc.next, ptr %yp, align 4\n\
             \x20 %r.next = add nuw nsw i64 %r, 1\n\
             \x20 %rdone = icmp eq i64 %r.next, %end\n\
             \x20 br i1 %rdone, label %done, label %row_loop\n\
             done:\n\
             \x20 ret void\n\
             }}\n\n\
             define void @qmatvec_i4_f32(ptr noalias readonly %w_packed, ptr noalias readonly %scales, ptr noalias readonly %x, ptr noalias writeonly %y, i64 %rows, i64 %cols) local_unnamed_addr {{\n\
             entry:\n\
             \x20 %ctx = alloca %Q4Ctx, align 8\n\
             \x20 %p0 = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 0\n\
             \x20 %p1 = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 1\n\
             \x20 %p2 = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 2\n\
             \x20 %p3 = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 3\n\
             \x20 %p4 = getelementptr inbounds %Q4Ctx, ptr %ctx, i64 0, i32 4\n\
             \x20 store ptr %w_packed, ptr %p0, align 8\n\
             \x20 store ptr %scales, ptr %p1, align 8\n\
             \x20 store ptr %x, ptr %p2, align 8\n\
             \x20 store ptr %y, ptr %p3, align 8\n\
             \x20 store i64 %cols, ptr %p4, align 8\n\
             \x20 call void @osir_rt_par_for(i64 %rows, i64 {threads}, ptr @qmatvec_i4_worker, ptr %ctx)\n\
             \x20 ret void\n\
             }}\n"
        );
        return out;
    }
    let _ = writeln!(
        out,
        "define void @qmatvec_i4_f32(ptr noalias readonly %w_packed, ptr noalias readonly %scales, ptr noalias readonly %x, ptr noalias writeonly %y, i64 %rows, i64 %cols) local_unnamed_addr {{\n\
         entry:\n\
         \x20 %groups = lshr i64 %cols, 5\n\
         \x20 %empty = icmp eq i64 %rows, 0\n\
         \x20 br i1 %empty, label %done, label %row_loop\n\
         row_loop:\n\
         \x20 %r = phi i64 [ 0, %entry ], [ %r.next, %row_latch ]\n\
         \x20 %half_cols = lshr i64 %cols, 1\n\
         \x20 %w_row_off = mul nuw nsw i64 %r, %half_cols\n\
         \x20 %w_row = getelementptr inbounds i8, ptr %w_packed, i64 %w_row_off\n\
         \x20 %s_row_off = mul nuw nsw i64 %r, %groups\n\
         \x20 %s_row = getelementptr inbounds float, ptr %scales, i64 %s_row_off\n\
         \x20 br label %grp_loop\n\
         grp_loop:\n\
         \x20 %g = phi i64 [ 0, %row_loop ], [ %g.next, %grp_latch ]\n\
         \x20 %racc = phi float [ 0.0, %row_loop ], [ %racc.next, %grp_latch ]\n\
         \x20 %sc_ptr = getelementptr inbounds float, ptr %s_row, i64 %g\n\
         \x20 %sc = load float, ptr %sc_ptr, align 4\n\
         \x20 %g_byte_off = shl nuw nsw i64 %g, 4\n\
         \x20 %g_x_off = shl nuw nsw i64 %g, 5\n\
         \x20 br label %byte_loop\n\
         byte_loop:\n\
         \x20 %b = phi i64 [ 0, %grp_loop ], [ %b.next, %byte_loop ]\n\
         \x20 %gacc = phi float [ 0.0, %grp_loop ], [ %gacc2, %byte_loop ]\n\
         \x20 %boff = add nuw nsw i64 %g_byte_off, %b\n\
         \x20 %bp = getelementptr inbounds i8, ptr %w_row, i64 %boff\n\
         \x20 %packed = load i8, ptr %bp, align 1\n\
         \x20 %p32 = zext i8 %packed to i32\n\
         \x20 %lo_u = and i32 %p32, 15\n\
         \x20 %hi_u = lshr i32 %p32, 4\n\
         \x20 %lo_s = sub nsw i32 %lo_u, 8\n\
         \x20 %hi_s = sub nsw i32 %hi_u, 8\n\
         \x20 %lo_f = sitofp i32 %lo_s to float\n\
         \x20 %hi_f = sitofp i32 %hi_s to float\n\
         \x20 %b2 = shl nuw nsw i64 %b, 1\n\
         \x20 %x0_idx = add nuw nsw i64 %g_x_off, %b2\n\
         \x20 %x1_idx = or i64 %x0_idx, 1\n\
         \x20 %x0p = getelementptr inbounds float, ptr %x, i64 %x0_idx\n\
         \x20 %x1p = getelementptr inbounds float, ptr %x, i64 %x1_idx\n\
         \x20 %x0 = load float, ptr %x0p, align 4\n\
         \x20 %x1 = load float, ptr %x1p, align 4\n\
         \x20 %m0 = fmul reassoc contract float %lo_f, %x0\n\
         \x20 %gacc1 = fadd reassoc contract float %gacc, %m0\n\
         \x20 %m1 = fmul reassoc contract float %hi_f, %x1\n\
         \x20 %gacc2 = fadd reassoc contract float %gacc1, %m1\n\
         \x20 %b.next = add nuw nsw i64 %b, 1\n\
         \x20 %bdone = icmp eq i64 %b.next, 16\n\
         \x20 br i1 %bdone, label %grp_latch, label %byte_loop\n\
         grp_latch:\n\
         \x20 %scaled = fmul reassoc contract float %gacc2, %sc\n\
         \x20 %racc.next = fadd reassoc contract float %racc, %scaled\n\
         \x20 %g.next = add nuw nsw i64 %g, 1\n\
         \x20 %gdone = icmp eq i64 %g.next, %groups\n\
         \x20 br i1 %gdone, label %row_latch, label %grp_loop\n\
         row_latch:\n\
         \x20 %yp = getelementptr inbounds float, ptr %y, i64 %r\n\
         \x20 store float %racc.next, ptr %yp, align 4\n\
         \x20 %r.next = add nuw nsw i64 %r, 1\n\
         \x20 %rdone = icmp eq i64 %r.next, %rows\n\
         \x20 br i1 %rdone, label %done, label %row_loop\n\
         done:\n\
         \x20 ret void\n\
         }}\n"
    );
    out
}
