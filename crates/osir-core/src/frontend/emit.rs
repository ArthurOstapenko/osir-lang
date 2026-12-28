//! Emisor de [`ModelSpec`] → módulo `OSIR-Core v1` puro y verificado (sin cambios de sintaxis).
//!
//! Genera primitivas componibles (`rmsnorm`, `linear`, `swiglu`/`geglu`, `gqa_attention`,
//! `mla_kv_compress` + `mla_absorbed_attention`, `deltanet_step`, `moe_topk_ffn`, `mtp_head`,
//! grafos ONNX y adaptadores LoRA con pasada inversa generada por [`crate::autodiff`]).
//! Todos los productos de matrices se emiten en la forma canónica `par_for` + `fold<+>`
//! reconocida por `auto_gemm`, `osir-opt::par_for_fusion` y los backends CPU/GPU.

use super::spec::*;
use crate::autodiff::{GradOptions, add_reverse_diff};
use crate::ir::Module;
use crate::parser::parse_module;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

fn fmt_f32_lit(v: f64, sem: &str) -> String {
    // OSIR requiere un punto decimal en literales flotantes y sin notación científica sin punto.
    if v == 0.0 {
        return format!("0.0:f32<{sem}>");
    }
    let s = format!("{v:.10}");
    // Diez decimales no bastan para un `epsilon` de 1e-12: se queda en cero.
    let s = if s.parse::<f32>() == Ok(v as f32) { s } else { format!("{}", v as f32) };
    let lit = match s.split_once('.') {
        Some((whole, frac)) => format!("{whole}.{:0<1}", frac.trim_end_matches('0')),
        None => format!("{s}.0"),
    };
    format!("{lit}:f32<{sem}>")
}

pub(super) fn sanitize_ident(s: &str, fallback: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, fallback);
    }
    out
}

/// Emite el código fuente `OSIR-Core v1` de `spec` y lo parsea en un [`Module`].
/// Si `opts.lora_rank` está activado, genera también `lora_linear` y su función de gradientes
/// inversos `lora_linear_grad` mediante [`add_reverse_diff`].
pub fn emit_module(spec: &ModelSpec, opts: &EmitOptions) -> Result<Module, String> {
    let src = emit_source(spec, opts)?;
    let mut module = parse_module(&src)
        .map_err(|e| format!("frontend: error interno al parsear el OSIR generado: {e}\n{src}"))?;

    if opts.lora_rank.is_some() {
        add_reverse_diff(
            &mut module,
            &GradOptions {
                fn_name: "lora_linear".into(),
                wrt: vec!["a".into(), "b".into()],
                grad_name: Some("lora_linear_grad".into()),
            },
        )?;
    }

    Ok(module)
}

/// Genera el código fuente canónico `module ... v1` correspondiente a `spec`.
pub fn emit_source(spec: &ModelSpec, opts: &EmitOptions) -> Result<String, String> {
    let mod_name = opts
        .module_name
        .as_deref()
        .map(|s| sanitize_ident(s, "m_"))
        .unwrap_or_else(|| format!("model.{}", sanitize_ident(&spec.name, "m_")));
    let sem = opts.contract.osir_sem();
    let fty = format!("f32<{sem}>");
    let eps_lit = fmt_f32_lit(spec.rms_norm_eps, &sem);
    let zero_lit = format!("0.0:{fty}");
    let one_lit = format!("1.0:{fty}");

    let mut out = String::new();
    let _ = writeln!(out, "module {mod_name} v1\n");
    let _ = writeln!(
        out,
        "; Generado automáticamente por `osirc import-model` (OSIR-Core v1, sin cambios de sintaxis)."
    );
    let _ = writeln!(
        out,
        "; Familia: {:?} | capas={} | hidden={} | inter={} | heads={}/{} | head_dim={} | vocab={}",
        spec.family,
        spec.num_hidden_layers,
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.head_dim,
        spec.vocab_size
    );
    if let Some(mla) = &spec.mla {
        let _ = writeln!(
            out,
            "; MLA: kv_lora_rank={} q_lora_rank={} nope={} rope={} v={}",
            mla.kv_lora_rank,
            mla.q_lora_rank,
            mla.qk_nope_head_dim,
            mla.qk_rope_head_dim,
            mla.v_head_dim
        );
    }
    if let Some(moe) = &spec.moe {
        let _ = writeln!(
            out,
            "; MoE: experts={} topk={} moe_inter={} shared_inter={:?}",
            moe.num_experts,
            moe.num_experts_per_tok,
            moe.moe_intermediate_size,
            moe.shared_expert_intermediate_size
        );
    }
    if let Some(hyb) = &spec.hybrid {
        let _ = writeln!(
            out,
            "; Híbrido DeltaNet+GQA: full_interval={} key_dim={} val_dim={} conv_kernel={}",
            hyb.full_attention_interval,
            hyb.linear_key_head_dim,
            hyb.linear_value_head_dim,
            hyb.conv_kernel
        );
    }
    if spec.mtp_heads > 0 {
        let _ = writeln!(out, "; MTP: {} cabezas predictivas", spec.mtp_heads);
    }
    out.push('\n');

    if opts.use_mma {
        let _ = writeln!(out, "schedule mma_auto {{ mma(auto) }}\n");
    }

    // Caso 1: Grafo ONNX general.
    if let Some(graph) = &spec.onnx {
        emit_onnx_graph(&mut out, graph, &sem, &fty, &zero_lit, &one_lit)?;
        if let Some(r) = opts.lora_rank {
            emit_lora_block(&mut out, &sem, &fty, &zero_lit, r);
        }
        return Ok(out);
    }

    // Caso 2: Arquitectura Transformer / Híbrida / MLA / MoE declarativa.
    // 2.1 Constantes del modelo accesibles por el runtime.
    let _ = writeln!(
        out,
        "fn model_dims() -> (hidden: u64<wrap>, inter: u64<wrap>, layers: u64<wrap>, heads: u64<wrap>, kv_heads: u64<wrap>, head_dim: u64<wrap>, vocab: u64<wrap>)\n{{\n  return ({}:u64<wrap>, {}:u64<wrap>, {}:u64<wrap>, {}:u64<wrap>, {}:u64<wrap>, {}:u64<wrap>, {}:u64<wrap>)\n}}\n",
        spec.hidden_size,
        spec.intermediate_size,
        spec.num_hidden_layers,
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.head_dim,
        spec.vocab_size
    );

    // 2.2 RMSNorm (dos etapas fusionables por `graph-space` / `--fuse-loops=auto`).
    let _ = writeln!(
        out,
        r#"fn rmsnorm<X, G, Y>(x: slice<X, shr, {fty}>, gamma: slice<G, shr, {fty}>, dim: u64<wrap>, y: slice<Y, mut, {fty}>, sy: st<Y>, wo: st<world>) -> (sy': st<Y>, wo': st<world>)
where disjoint(X, Y), disjoint(G, Y)
{{
  %total = slice.len(x)
  %rows = u64.div<wrap>(%total, dim)
  (%inv, %si0) = region.alloc<RI>(%rows, {fty})
  %si1 = par_for<RI>(out = (%inv, %si0)) |%r| {{
    %base = u64.mul<wrap>(%r, dim)
    %ss = fold<+, {fty}>(0:u64<wrap>..dim, init = {zero_lit}) |%k| {{
      %idx = u64.add<wrap>(%base, %k)
      %sq = f32.mul<{sem}>(x[%idx], x[%idx])
      yield %sq
    }}
    %df = cast<{fty}>(dim)
    %mean = f32.div<{sem}>(%ss, %df)
    %me = f32.add<{sem}>(%mean, {eps_lit})
    %den = f32.sqrt<{sem}>(%me)
    %inv_v = f32.div<{sem}>({one_lit}, %den)
    yield %inv_v
  }}
  (%invr, %sir) = region.freeze<RI -> RIR>(%inv, %si1)
  %sy1 = par_for<Y>(out = (y, sy)) |%i| {{
    %r = u64.div<wrap>(%i, dim)
    %k = u64.rem<wrap>(%i, dim)
    %s = f32.mul<{sem}>(x[%i], %invr[%r])
    %v = f32.mul<{sem}>(%s, gamma[%k])
    yield %v
  }}
  %wo1 = region.escape(RIR -> world, %sir, wo)
  return (%sy1, %wo1)
}}
"#
    );

    // 2.3 Proyección lineal canónica (`auto_gemm`-friendly).
    let _ = writeln!(
        out,
        r#"fn linear<X, W, Y>(x: slice<X, shr, {fty}>, w: slice<W, shr, {fty}>, k_dim: u64<wrap>, n_dim: u64<wrap>, y: slice<Y, mut, {fty}>, sy: st<Y>) -> (sy': st<Y>)
where disjoint(X, Y), disjoint(W, Y)
{{
  %sy1 = par_for<Y>(out = (y, sy)) |%i| {{
    %r = u64.div<wrap>(%i, n_dim)
    %c = u64.rem<wrap>(%i, n_dim)
    %rx = u64.mul<wrap>(%r, k_dim)
    %cw = u64.mul<wrap>(%c, k_dim)
    %dot = fold<+, {fty}>(0:u64<wrap>..k_dim, init = {zero_lit}) |%k| {{
      %ai = u64.add<wrap>(%rx, %k)
      %bi = u64.add<wrap>(%cw, %k)
      %p = f32.mul<{sem}>(x[%ai], w[%bi])
      yield %p
    }}
    yield %dot
  }}
  return (%sy1)
}}
"#
    );
    if opts.use_mma {
        let _ = writeln!(out, "optimize linear using mma_auto\n");
    }

    // 2.4 Activación FFN (`SwiGLU`, `GeGLU` o `ReLU`).
    match spec.activation {
        Activation::SwiGlu => {
            let _ = writeln!(
                out,
                r#"fn ffn_act<G, U, O>(gate: slice<G, shr, {fty}>, up: slice<U, shr, {fty}>, out: slice<O, mut, {fty}>, so: st<O>) -> (so': st<O>)
where disjoint(G, O), disjoint(U, O)
{{
  %so1 = par_for<O>(out = (out, so)) |%i| {{
    %ng = f32.neg(gate[%i])
    %e = f32.exp<{sem}>(%ng)
    %d = f32.add<{sem}>({one_lit}, %e)
    %silu = f32.div<{sem}>(gate[%i], %d)
    %v = f32.mul<{sem}>(%silu, up[%i])
    yield %v
  }}
  return (%so1)
}}
"#
            );
        }
        Activation::GeGlu => {
            // Aproximación logística rápida estándar de GELU: x * sigmoid(1.702 * x)
            let _ = writeln!(
                out,
                r#"fn ffn_act<G, U, O>(gate: slice<G, shr, {fty}>, up: slice<U, shr, {fty}>, out: slice<O, mut, {fty}>, so: st<O>) -> (so': st<O>)
where disjoint(G, O), disjoint(U, O)
{{
  %so1 = par_for<O>(out = (out, so)) |%i| {{
    %a = f32.mul<{sem}>(gate[%i], -1.702:f32<{sem}>)
    %e = f32.exp<{sem}>(%a)
    %d = f32.add<{sem}>({one_lit}, %e)
    %gelu = f32.div<{sem}>(gate[%i], %d)
    %v = f32.mul<{sem}>(%gelu, up[%i])
    yield %v
  }}
  return (%so1)
}}
"#
            );
        }
        Activation::Relu => {
            let _ = writeln!(
                out,
                r#"fn ffn_act<G, U, O>(gate: slice<G, shr, {fty}>, up: slice<U, shr, {fty}>, out: slice<O, mut, {fty}>, so: st<O>) -> (so': st<O>)
where disjoint(G, O), disjoint(U, O)
{{
  %so1 = par_for<O>(out = (out, so)) |%i| {{
    %pos = f32.gt(gate[%i], {zero_lit})
    %r = select(%pos, gate[%i], {zero_lit})
    %v = f32.mul<{sem}>(%r, up[%i])
    yield %v
  }}
  return (%so1)
}}
"#
            );
        }
    }

    // 2.5 Atención GQA causal (con soporte opcional de sliding window).
    let inv_scale = fmt_f32_lit(1.0 / (spec.head_dim as f64).sqrt(), &sem);
    let sw_expr = match spec.sliding_window {
        Some(sw) => format!(
            "%has_w = u64.gt(seq_len, {sw}:u64<wrap>)\n    %w0 = u64.sub<wrap>(seq_len, {sw}:u64<wrap>)\n    %start = select(%has_w, %w0, 0:u64<wrap>)"
        ),
        None => "%start = 0:u64<wrap>".into(),
    };
    let _ = writeln!(
        out,
        r#"fn gqa_decode<Q, K, V, O>(
  q: slice<Q, shr, {fty}>,
  k_cache: slice<K, shr, {fty}>,
  v_cache: slice<V, shr, {fty}>,
  seq_len: u64<wrap>,
  n_heads: u64<wrap>,
  n_kv: u64<wrap>,
  h_dim: u64<wrap>,
  out: slice<O, mut, {fty}>,
  so: st<O>
) -> (so': st<O>)
where disjoint(Q, O), disjoint(K, O), disjoint(V, O)
{{
  %group = u64.div<wrap>(n_heads, n_kv)
  %kv_stride = u64.mul<wrap>(n_kv, h_dim)
  %so1 = par_for<O>(out = (out, so)) |%i| {{
    %h = u64.div<wrap>(%i, h_dim)
    %d = u64.rem<wrap>(%i, h_dim)
    %kvh = u64.div<wrap>(%h, %group)
    %q_base = u64.mul<wrap>(%h, h_dim)
    %kv_off = u64.mul<wrap>(%kvh, h_dim)
    {sw_expr}
    %mx = fold<max, {fty}>(%start..seq_len, init = -1000000.0:{fty}) |%t| {{
      %t_base = u64.mul<wrap>(%t, %kv_stride)
      %k_base = u64.add<wrap>(%t_base, %kv_off)
      %dot = fold<+, {fty}>(0:u64<wrap>..h_dim, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ki = u64.add<wrap>(%k_base, %j)
        %p = f32.mul<{sem}>(q[%qi], k_cache[%ki])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {inv_scale})
      yield %sc
    }}
    %denom = fold<+, {fty}>(%start..seq_len, init = {zero_lit}) |%t| {{
      %t_base = u64.mul<wrap>(%t, %kv_stride)
      %k_base = u64.add<wrap>(%t_base, %kv_off)
      %dot = fold<+, {fty}>(0:u64<wrap>..h_dim, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ki = u64.add<wrap>(%k_base, %j)
        %p = f32.mul<{sem}>(q[%qi], k_cache[%ki])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {inv_scale})
      %sh = f32.sub<{sem}>(%sc, %mx)
      %w = f32.exp<{sem}>(%sh)
      yield %w
    }}
    %num = fold<+, {fty}>(%start..seq_len, init = {zero_lit}) |%t| {{
      %t_base = u64.mul<wrap>(%t, %kv_stride)
      %kv_base = u64.add<wrap>(%t_base, %kv_off)
      %dot = fold<+, {fty}>(0:u64<wrap>..h_dim, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ki = u64.add<wrap>(%kv_base, %j)
        %p = f32.mul<{sem}>(q[%qi], k_cache[%ki])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {inv_scale})
      %sh = f32.sub<{sem}>(%sc, %mx)
      %w = f32.exp<{sem}>(%sh)
      %vi = u64.add<wrap>(%kv_base, %d)
      %wv = f32.mul<{sem}>(%w, v_cache[%vi])
      yield %wv
    }}
    %res = f32.div<{sem}>(%num, %denom)
    yield %res
  }}
  return (%so1)
}}
"#
    );

    // 2.6 Multi-Head Latent Attention (MLA, DeepSeek-V2/V3) con absorción de pesos y caché KV comprimida!
    if let Some(mla) = &spec.mla {
        let mla_scale = fmt_f32_lit(
            1.0 / ((mla.qk_nope_head_dim + mla.qk_rope_head_dim) as f64).sqrt(),
            &sem,
        );
        let _ = writeln!(
            out,
            r#"; Multi-Head Latent Attention (MLA): comprime KV a dimensión latente `kv_rank = {}`
; y absorbe `W_UK` en Q para consultar directamente la caché latente `c_kv` sin expandir K/V.
fn mla_compress_kv<X, WDKV, C>(
  x: slice<X, shr, {fty}>,
  w_dkv: slice<WDKV, shr, {fty}>,
  hidden: u64<wrap>,
  kv_rank: u64<wrap>,
  c_kv: slice<C, mut, {fty}>,
  sc: st<C>
) -> (sc': st<C>)
where disjoint(X, C), disjoint(WDKV, C)
{{
  %sc1 = call linear<X, WDKV, C>(x, w_dkv, hidden, kv_rank, c_kv, sc)
  return (%sc1)
}}

fn mla_absorbed_decode<QABS, CKV, O>(
  q_absorbed: slice<QABS, shr, {fty}>,
  c_kv_cache: slice<CKV, shr, {fty}>,
  seq_len: u64<wrap>,
  kv_rank: u64<wrap>,
  out_latent: slice<O, mut, {fty}>,
  so: st<O>
) -> (so': st<O>)
where disjoint(QABS, O), disjoint(CKV, O)
{{
  %so1 = par_for<O>(out = (out_latent, so)) |%i| {{
    %h = u64.div<wrap>(%i, kv_rank)
    %d = u64.rem<wrap>(%i, kv_rank)
    %q_base = u64.mul<wrap>(%h, kv_rank)
    %mx = fold<max, {fty}>(0:u64<wrap>..seq_len, init = -1000000.0:{fty}) |%t| {{
      %c_base = u64.mul<wrap>(%t, kv_rank)
      %dot = fold<+, {fty}>(0:u64<wrap>..kv_rank, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ci = u64.add<wrap>(%c_base, %j)
        %p = f32.mul<{sem}>(q_absorbed[%qi], c_kv_cache[%ci])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {mla_scale})
      yield %sc
    }}
    %denom = fold<+, {fty}>(0:u64<wrap>..seq_len, init = {zero_lit}) |%t| {{
      %c_base = u64.mul<wrap>(%t, kv_rank)
      %dot = fold<+, {fty}>(0:u64<wrap>..kv_rank, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ci = u64.add<wrap>(%c_base, %j)
        %p = f32.mul<{sem}>(q_absorbed[%qi], c_kv_cache[%ci])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {mla_scale})
      %sh = f32.sub<{sem}>(%sc, %mx)
      %w = f32.exp<{sem}>(%sh)
      yield %w
    }}
    %num = fold<+, {fty}>(0:u64<wrap>..seq_len, init = {zero_lit}) |%t| {{
      %c_base = u64.mul<wrap>(%t, kv_rank)
      %dot = fold<+, {fty}>(0:u64<wrap>..kv_rank, init = {zero_lit}) |%j| {{
        %qi = u64.add<wrap>(%q_base, %j)
        %ci = u64.add<wrap>(%c_base, %j)
        %p = f32.mul<{sem}>(q_absorbed[%qi], c_kv_cache[%ci])
        yield %p
      }}
      %sc = f32.mul<{sem}>(%dot, {mla_scale})
      %sh = f32.sub<{sem}>(%sc, %mx)
      %w = f32.exp<{sem}>(%sh)
      %ci = u64.add<wrap>(%c_base, %d)
      %wc = f32.mul<{sem}>(%w, c_kv_cache[%ci])
      yield %wc
    }}
    %res = f32.div<{sem}>(%num, %denom)
    yield %res
  }}
  return (%so1)
}}
"#,
            mla.kv_lora_rank
        );
    }

    // 2.7 Recurrencia Gated DeltaNet para modelos híbridos (Qwen3.5 / Qwen4).
    if spec.hybrid.is_some() {
        let _ = writeln!(
            out,
            r#"; Paso de estado Gated DeltaNet: S' = decay * S + beta * outer(v - S*k, k), out = S' * q.
fn deltanet_step<S, Q, K, V, DEC, BET, SN, O>(
  state_in: slice<S, shr, {fty}>,
  q: slice<Q, shr, {fty}>,
  k: slice<K, shr, {fty}>,
  v: slice<V, shr, {fty}>,
  decay: slice<DEC, shr, {fty}>,
  beta: slice<BET, shr, {fty}>,
  dk: u64<wrap>,
  dv: u64<wrap>,
  state_out: slice<SN, mut, {fty}>,
  ss: st<SN>,
  out: slice<O, mut, {fty}>,
  so: st<O>,
  wo: st<world>
) -> (ss': st<SN>, so': st<O>, wo': st<world>)
where disjoint(S, SN), disjoint(Q, SN), disjoint(K, SN), disjoint(V, SN), disjoint(DEC, SN), disjoint(BET, SN),
      disjoint(S, O), disjoint(Q, O), disjoint(K, O), disjoint(V, O), disjoint(DEC, O), disjoint(BET, O), disjoint(SN, O)
{{
  %mat = u64.mul<wrap>(dk, dv)
  %ss1 = par_for<SN>(out = (state_out, ss)) |%i| {{
    %h = u64.div<wrap>(%i, %mat)
    %rem = u64.rem<wrap>(%i, %mat)
    %row = u64.div<wrap>(%rem, dk)
    %col = u64.rem<wrap>(%rem, dk)
    %s_base = u64.mul<wrap>(%h, %mat)
    %r_off = u64.mul<wrap>(%row, dk)
    %row_base = u64.add<wrap>(%s_base, %r_off)
    %k_base = u64.mul<wrap>(%h, dk)
    %sk = fold<+, {fty}>(0:u64<wrap>..dk, init = {zero_lit}) |%j| {{
      %si = u64.add<wrap>(%row_base, %j)
      %ki = u64.add<wrap>(%k_base, %j)
      %p = f32.mul<{sem}>(state_in[%si], k[%ki])
      yield %p
    }}
    %skg = f32.mul<{sem}>(decay[%h], %sk)
    %h_dv0 = u64.mul<wrap>(%h, dv)
    %vi = u64.add<wrap>(%h_dv0, %row)
    %diff = f32.sub<{sem}>(v[%vi], %skg)
    %b_diff = f32.mul<{sem}>(beta[%h], %diff)
    %ki_c = u64.add<wrap>(%k_base, %col)
    %upd = f32.mul<{sem}>(%b_diff, k[%ki_c])
    %dec_s = f32.mul<{sem}>(decay[%h], state_in[%i])
    %ns = f32.add<{sem}>(%dec_s, %upd)
    yield %ns
  }}
  ; Leer la nueva matriz de estado de forma pura mediante proyección paralela.
  %n_out = slice.len(out)
  (%st_copy, %sc0) = region.alloc<SC>(slice.len(state_in), {fty})
  %sc1 = par_for<SC>(out = (%st_copy, %sc0)) |%i| {{
    %h = u64.div<wrap>(%i, %mat)
    %rem = u64.rem<wrap>(%i, %mat)
    %row = u64.div<wrap>(%rem, dk)
    %col = u64.rem<wrap>(%rem, dk)
    %s_base = u64.mul<wrap>(%h, %mat)
    %r_off = u64.mul<wrap>(%row, dk)
    %row_base = u64.add<wrap>(%s_base, %r_off)
    %k_base = u64.mul<wrap>(%h, dk)
    %sk = fold<+, {fty}>(0:u64<wrap>..dk, init = {zero_lit}) |%j| {{
      %si = u64.add<wrap>(%row_base, %j)
      %ki = u64.add<wrap>(%k_base, %j)
      %p = f32.mul<{sem}>(state_in[%si], k[%ki])
      yield %p
    }}
    %skg = f32.mul<{sem}>(decay[%h], %sk)
    %h_dv = u64.mul<wrap>(%h, dv)
    %vi = u64.add<wrap>(%h_dv, %row)
    %diff = f32.sub<{sem}>(v[%vi], %skg)
    %b_diff = f32.mul<{sem}>(beta[%h], %diff)
    %ki_c = u64.add<wrap>(%k_base, %col)
    %upd = f32.mul<{sem}>(%b_diff, k[%ki_c])
    %dec_s = f32.mul<{sem}>(decay[%h], state_in[%i])
    %ns = f32.add<{sem}>(%dec_s, %upd)
    yield %ns
  }}
  (%sr, %scr) = region.freeze<SC -> SCR>(%st_copy, %sc1)
  %so1 = par_for<O>(out = (out, so)) |%i| {{
    %h = u64.div<wrap>(%i, dv)
    %row = u64.rem<wrap>(%i, dv)
    %s_base = u64.mul<wrap>(%h, %mat)
    %r_off = u64.mul<wrap>(%row, dk)
    %row_base = u64.add<wrap>(%s_base, %r_off)
    %q_base = u64.mul<wrap>(%h, dk)
    %acc = fold<+, {fty}>(0:u64<wrap>..dk, init = {zero_lit}) |%j| {{
      %si = u64.add<wrap>(%row_base, %j)
      %qi = u64.add<wrap>(%q_base, %j)
      %p = f32.mul<{sem}>(%sr[%si], q[%qi])
      yield %p
    }}
    yield %acc
  }}
  %wo1 = region.escape(SCR -> world, %scr, wo)
  return (%ss1, %so1, %wo1)
}}
"#
        );
        // Fix ANF in deltanet_step (`u64.add(u64.mul(...), %row)` and `region.alloc(slice.len(...))`)
        out = out
            .replace(
                "%vi = u64.add<wrap>(u64.mul<wrap>(%h, dv), %row)",
                "%h_dv0 = u64.mul<wrap>(%h, dv)\n    %vi = u64.add<wrap>(%h_dv0, %row)",
            )
            .replace(
                "%n_out = slice.len(out)\n  (%st_copy, %sc0) = region.alloc<SC>(slice.len(state_in),",
                "%st_len = slice.len(state_in)\n  (%st_copy, %sc0) = region.alloc<SC>(%st_len,",
            );
    }

    // 2.8 Bloque MoE (router softmax + mezcla ponderada top-k).
    if let Some(moe) = &spec.moe {
        let _ = writeln!(
            out,
            r#"; Router MoE: proyecta a `n_experts = {}` y normaliza pesos de enrutado por fila.
fn moe_router_probs<X, WR, P>(
  x: slice<X, shr, {fty}>,
  w_router: slice<WR, shr, {fty}>,
  hidden: u64<wrap>,
  n_experts: u64<wrap>,
  probs: slice<P, mut, {fty}>,
  sp: st<P>,
  wo: st<world>
) -> (sp': st<P>, wo': st<world>)
where disjoint(X, P), disjoint(WR, P)
{{
  %n_probs = slice.len(probs)
  (%logits, %sl0) = region.alloc<RL>(%n_probs, {fty})
  %sl1 = call linear<X, WR, RL>(x, w_router, hidden, n_experts, %logits, %sl0)
  (%lr, %slr) = region.freeze<RL -> RLR>(%logits, %sl1)
  %sp1 = par_for<P>(out = (probs, sp)) |%i| {{
    %r = u64.div<wrap>(%i, n_experts)
    %base = u64.mul<wrap>(%r, n_experts)
    %mx = fold<max, {fty}>(0:u64<wrap>..n_experts, init = -1000000.0:{fty}) |%e| {{
      %ei = u64.add<wrap>(%base, %e)
      yield %lr[%ei]
    }}
    %se = fold<+, {fty}>(0:u64<wrap>..n_experts, init = {zero_lit}) |%e| {{
      %ei = u64.add<wrap>(%base, %e)
      %sh = f32.sub<{sem}>(%lr[%ei], %mx)
      %ex = f32.exp<{sem}>(%sh)
      yield %ex
    }}
    %sh_i = f32.sub<{sem}>(%lr[%i], %mx)
    %ex_i = f32.exp<{sem}>(%sh_i)
    %pr = f32.div<{sem}>(%ex_i, %se)
    yield %pr
  }}
  %wo1 = region.escape(RLR -> world, %slr, wo)
  return (%sp1, %wo1)
}}
"#,
            moe.num_experts
        );
    }

    // 2.9 Cabeza predictiva MTP (Multi-Token Prediction) si el modelo la declara.
    if spec.mtp_heads > 0 {
        let _ = writeln!(
            out,
            r#"; Cabeza MTP (Multi-Token Prediction): combina estado oculto con embedding futuro.
fn mtp_project<H, E, W, Y>(
  h_prev: slice<H, shr, {fty}>,
  emb_next: slice<E, shr, {fty}>,
  w_proj: slice<W, shr, {fty}>,
  hidden: u64<wrap>,
  y: slice<Y, mut, {fty}>,
  sy: st<Y>,
  wo: st<world>
) -> (sy': st<Y>, wo': st<world>)
where disjoint(H, Y), disjoint(E, Y), disjoint(W, Y)
{{
  %n_h = slice.len(h_prev)
  %two_h = u64.mul<wrap>(%n_h, 2:u64<wrap>)
  %rows = u64.div<wrap>(%n_h, hidden)
  %cat_w = u64.mul<wrap>(hidden, 2:u64<wrap>)
  (%cat, %sc0) = region.alloc<RC>(%two_h, {fty})
  %sc1 = par_for<RC>(out = (%cat, %sc0)) |%i| {{
    %r = u64.div<wrap>(%i, %cat_w)
    %c = u64.rem<wrap>(%i, %cat_w)
    %in_h = u64.lt(%c, hidden)
    %c_e = u64.sub<wrap>(%c, hidden)
    %c_clamped = select(%in_h, %c, %c_e)
    %rb = u64.mul<wrap>(%r, hidden)
    %idx = u64.add<wrap>(%rb, %c_clamped)
    %v = select(%in_h, h_prev[%idx], emb_next[%idx])
    yield %v
  }}
  (%catr, %scr) = region.freeze<RC -> RCR>(%cat, %sc1)
  %sy1 = call linear<RCR, W, Y>(%catr, w_proj, %cat_w, hidden, y, sy)
  %wo1 = region.escape(RCR -> world, %scr, wo)
  return (%sy1, %wo1)
}}
"#
        );
        out = out.replace("  %rows = u64.div<wrap>(%n_h, hidden)\n", "");
    }

    // 2.10 Bloque FFN completo con RMSNorm + residual (`transformer_ffn_block`).
    let _ = writeln!(
        out,
        r#"; Bloque FFN completo (RMSNorm -> Gate/Up -> Act -> Down + salto residual).
fn transformer_ffn_block<X, G, WG, WU, WD, Y>(
  x: slice<X, shr, {fty}>,
  norm_w: slice<G, shr, {fty}>,
  w_gate: slice<WG, shr, {fty}>,
  w_up: slice<WU, shr, {fty}>,
  w_down: slice<WD, shr, {fty}>,
  hidden: u64<wrap>,
  inter: u64<wrap>,
  y: slice<Y, mut, {fty}>,
  sy: st<Y>,
  wo: st<world>
) -> (sy': st<Y>, wo': st<world>)
where disjoint(X, Y), disjoint(G, Y), disjoint(WG, Y), disjoint(WU, Y), disjoint(WD, Y)
{{
  %n_x = slice.len(x)
  %rows = u64.div<wrap>(%n_x, hidden)
  %n_inter = u64.mul<wrap>(%rows, inter)
  (%xn, %sxn0) = region.alloc<XN>(%n_x, {fty})
  (%sxn1, %wo1) = call rmsnorm<X, G, XN>(x, norm_w, hidden, %xn, %sxn0, wo)
  (%xnr, %sxnr) = region.freeze<XN -> XNR>(%xn, %sxn1)

  (%g, %sg0) = region.alloc<RG>(%n_inter, {fty})
  %sg1 = call linear<XNR, WG, RG>(%xnr, w_gate, hidden, inter, %g, %sg0)
  (%gr, %sgr) = region.freeze<RG -> RGR>(%g, %sg1)

  (%u, %su0) = region.alloc<RU>(%n_inter, {fty})
  %su1 = call linear<XNR, WU, RU>(%xnr, w_up, hidden, inter, %u, %su0)
  (%ur, %sur) = region.freeze<RU -> RUR>(%u, %su1)

  (%act, %sa0) = region.alloc<RA>(%n_inter, {fty})
  %sa1 = call ffn_act<RGR, RUR, RA>(%gr, %ur, %act, %sa0)
  (%actr, %sar) = region.freeze<RA -> RAR>(%act, %sa1)

  (%down, %sd0) = region.alloc<RD>(%n_x, {fty})
  %sd1 = call linear<RAR, WD, RD>(%actr, w_down, inter, hidden, %down, %sd0)
  (%downr, %sdr) = region.freeze<RD -> RDR>(%down, %sd1)

  %sy1 = par_for<Y>(out = (y, sy)) |%i| {{
    %res = f32.add<{sem}>(x[%i], %downr[%i])
    yield %res
  }}

  %wo2 = region.escape(XNR -> world, %sxnr, %wo1)
  %wo3 = region.escape(RGR -> world, %sgr, %wo2)
  %wo4 = region.escape(RUR -> world, %sur, %wo3)
  %wo5 = region.escape(RAR -> world, %sar, %wo4)
  %wo6 = region.escape(RDR -> world, %sdr, %wo5)
  return (%sy1, %wo6)
}}
"#
    );

    // 2.11 Adaptador LoRA si se solicita `--lora-rank=R` (su gradiente se añade en `emit_module`).
    if let Some(r) = opts.lora_rank {
        emit_lora_block(&mut out, &sem, &fty, &zero_lit, r);
    }

    Ok(out)
}

fn emit_lora_block(out: &mut String, sem: &str, fty: &str, zero_lit: &str, rank: u64) {
    let _ = writeln!(
        out,
        r#"; Adaptador LoRA de rango {rank}: y = x @ W^T + scale * (x @ A^T) @ B^T.
; Su pasada inversa `lora_linear_grad` (dA, dB) se genera automáticamente con `osir_core::autodiff`.
fn lora_linear<X, W, A, B, Y>(
  x: slice<X, shr, {fty}>,
  w: slice<W, shr, {fty}>,
  a: slice<A, shr, {fty}>,
  b: slice<B, shr, {fty}>,
  scale: {fty},
  k_dim: u64<wrap>,
  n_dim: u64<wrap>,
  y: slice<Y, mut, {fty}>,
  sy: st<Y>,
  wo: st<world>
) -> (sy': st<Y>, wo': st<world>)
where disjoint(X, Y), disjoint(W, Y), disjoint(A, Y), disjoint(B, Y)
{{
  %n_x = slice.len(x)
  %rows = u64.div<wrap>(%n_x, k_dim)
  %r_dim = {rank}:u64<wrap>
  %n_h = u64.mul<wrap>(%rows, %r_dim)
  (%h, %sh0) = region.alloc<LH>(%n_h, {fty})
  %sh1 = par_for<LH>(out = (%h, %sh0)) |%i| {{
    %row = u64.div<wrap>(%i, %r_dim)
    %col = u64.rem<wrap>(%i, %r_dim)
    %rx = u64.mul<wrap>(%row, k_dim)
    %ca = u64.mul<wrap>(%col, k_dim)
    %dot = fold<+, {fty}>(0:u64<wrap>..k_dim, init = {zero_lit}) |%k| {{
      %ai = u64.add<wrap>(%rx, %k)
      %bi = u64.add<wrap>(%ca, %k)
      %p = f32.mul<{sem}>(x[%ai], a[%bi])
      yield %p
    }}
    yield %dot
  }}
  (%hr, %shr) = region.freeze<LH -> LHR>(%h, %sh1)

  %sy1 = par_for<Y>(out = (y, sy)) |%i| {{
    %row = u64.div<wrap>(%i, n_dim)
    %col = u64.rem<wrap>(%i, n_dim)
    %rx = u64.mul<wrap>(%row, k_dim)
    %cw = u64.mul<wrap>(%col, k_dim)
    %base = fold<+, {fty}>(0:u64<wrap>..k_dim, init = {zero_lit}) |%k| {{
      %ai = u64.add<wrap>(%rx, %k)
      %bi = u64.add<wrap>(%cw, %k)
      %p = f32.mul<{sem}>(x[%ai], w[%bi])
      yield %p
    }}
    %rh = u64.mul<wrap>(%row, %r_dim)
    %cb = u64.mul<wrap>(%col, %r_dim)
    %delta = fold<+, {fty}>(0:u64<wrap>..%r_dim, init = {zero_lit}) |%k| {{
      %ai = u64.add<wrap>(%rh, %k)
      %bi = u64.add<wrap>(%cb, %k)
      %p = f32.mul<{sem}>(%hr[%ai], b[%bi])
      yield %p
    }}
    %scaled = f32.mul<{sem}>(%delta, scale)
    %res = f32.add<{sem}>(%base, %scaled)
    yield %res
  }}
  %wo1 = region.escape(LHR -> world, %shr, wo)
  return (%sy1, %wo1)
}}
"#
    );
}

/// `Gelu` de ONNX: `x · Φ(x)`, o la aproximación con `tanh`. Deja el resultado en `%v`.
fn emit_gelu(a: &str, tanh: bool, sem: &str, one_lit: &str) -> String {
    let lit = |v: f64| fmt_f32_lit(v, sem);
    let mut b = String::new();
    if tanh {
        // (1 + tanh u) / 2 es 1 / (1 + e^(-2u)), con u = √(2/π) · (x + 0,044715 x³).
        let _ = write!(
            b,
            r#"    %x2 = f32.mul<{sem}>({a}[%i], {a}[%i])
    %x3 = f32.mul<{sem}>(%x2, {a}[%i])
    %cu = f32.mul<{sem}>(%x3, {})
    %su = f32.add<{sem}>({a}[%i], %cu)
    %u = f32.mul<{sem}>(%su, {})
    %e = f32.exp<{sem}>(%u)
    %d = f32.add<{sem}>({one_lit}, %e)
    %v = f32.div<{sem}>({a}[%i], %d)
"#,
            lit(0.044715),
            lit(-2.0 * (2.0 / std::f64::consts::PI).sqrt())
        );
        return b;
    }
    // Φ(-|x|) = erfc(z) / 2 con z = |x| / √2, y erfc(z) = t · e^(P(t) - z²) con t = 1 / (1 + z/2). P está ajustado en
    // [0, 10,5] con un error de 5e-8; en f32 el resultado se aparta de la definición 4e-7 como mucho.
    const P: [f64; 10] = [
        0.145753369, -0.68556565, 1.16859698, -0.713160753, -0.0652083978, -0.00741220219, 0.0378177315, 0.385905683,
        0.998726249, -1.26545298,
    ];
    let _ = write!(
        b,
        r#"    %pos = f32.gt({a}[%i], 0.0:f32<{sem}>)
    %ax = f32.abs({a}[%i])
    %z = f32.mul<{sem}>(%ax, {})
    %hz = f32.mul<{sem}>(%z, {})
    %td = f32.add<{sem}>({one_lit}, %hz)
    %t = f32.div<{sem}>({one_lit}, %td)
"#,
        lit(std::f64::consts::FRAC_1_SQRT_2),
        lit(0.5)
    );
    let mut acc = lit(P[0]);
    for (k, c) in P.iter().enumerate().skip(1) {
        let _ = writeln!(b, "    %m{k} = f32.mul<{sem}>({acc}, %t)\n    %p{k} = f32.add<{sem}>(%m{k}, {})", lit(*c));
        acc = format!("%p{k}");
    }
    let _ = write!(
        b,
        r#"    %zz = f32.mul<{sem}>(%z, %z)
    %ex = f32.sub<{sem}>({acc}, %zz)
    %e = f32.exp<{sem}>(%ex)
    %te = f32.mul<{sem}>(%t, %e)
    %lo = f32.mul<{sem}>(%te, {})
    %hi = f32.sub<{sem}>({one_lit}, %lo)
    %phi = select(%pos, %hi, %lo)
    %v = f32.mul<{sem}>({a}[%i], %phi)
"#,
        lit(0.5)
    );
    b
}

/// Si dos dimensiones pueden ser la misma: un nombre o `?` valen por cualquiera.
fn same_dim(a: &str, b: &str) -> bool {
    a == b || a.parse::<u64>().is_err() || b.parse::<u64>().is_err()
}

/// Lo que se sabe de los tensores de un grafo ONNX antes de emitirlo. La función emitida solo recibe dos medidas: `k_dim`, la fila que
/// entra en un producto, y `n_dim`, la que sale. Aquí se decide cuál es la fila de cada tensor y se rechaza lo que no quepa en esas dos.
struct OnnxTensors<'a> {
    shapes: BTreeMap<&'a str, Vec<String>>,
    /// `k_dim`, `n_dim`, o vacío si la fila no es ninguna de las dos.
    width: BTreeMap<&'a str, &'static str>,
    /// Cuánto miden `k_dim` y `n_dim`, si algún tensor lo dice.
    size: BTreeMap<&'static str, String>,
}

impl<'a> OnnxTensors<'a> {
    fn new(graph: &'a OnnxGraphSpec) -> Result<Self, String> {
        let shapes = graph.shapes.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let mut t = Self { shapes, width: BTreeMap::new(), size: BTreeMap::new() };
        for node in &graph.nodes {
            let shape = t.output_shape(node)?;
            if let (Some(shape), Some(out)) = (shape, node.outputs.first()) {
                t.shapes.entry(out).or_insert(shape);
            }
        }
        // Los productos fijan la anchura de lo que tocan y el resto de operaciones la pasa de un lado a otro.
        while graph.nodes.iter().try_fold(false, |any, n| Ok::<_, String>(any | t.spread_width(n)?))? {}
        Ok(t)
    }

    fn shape(&self, node: &OnnxNodeSpec, k: usize) -> Option<&Vec<String>> {
        self.shapes.get(node.inputs.get(k)?.as_str())
    }

    fn output_shape(&mut self, node: &OnnxNodeSpec) -> Result<Option<Vec<String>>, String> {
        let (a, b) = (self.shape(node, 0).cloned(), self.shape(node, 1).cloned());
        match node.op_type.as_str() {
            "MatMul" | "Gemm" => {
                let (mut kn, mut out) = (("?".to_string(), "?".to_string()), None);
                if let Some(b) = b {
                    let [r, c] = b.as_slice() else {
                        return Err(format!("ONNX `{}`: la segunda matriz tiene que ser de dos dimensiones y es de {b:?}", node.op_type));
                    };
                    kn = if node.trans_b { (c.clone(), r.clone()) } else { (r.clone(), c.clone()) };
                }
                if let Some(mut a) = a {
                    if node.trans_a && a.len() > 2 {
                        return Err(format!("ONNX `Gemm`: `transA` con una forma de más de dos dimensiones: {a:?}"));
                    }
                    if node.trans_a {
                        a.reverse();
                    }
                    let k = a.pop().ok_or_else(|| format!("ONNX `{}`: la primera entrada es un escalar", node.op_type))?;
                    self.measure("k_dim", &k)?;
                    a.push(kn.1.clone());
                    out = Some(a);
                }
                self.measure("k_dim", &kn.0)?;
                self.measure("n_dim", &kn.1)?;
                Ok(out)
            }
            "Add" | "Sub" | "Mul" => {
                let (Some(a), Some(b)) = (a, b) else { return Ok(None) };
                let (long, short) = if a.len() >= b.len() { (&a, &b) } else { (&b, &a) };
                let mut out = long.clone();
                for (d, s) in out.iter_mut().rev().zip(short.iter().rev()) {
                    if *d == "1" {
                        d.clone_from(s);
                    } else if s != "1" && !same_dim(d, s) {
                        return Err(format!("ONNX `{}`: formas que no casan, {a:?} y {b:?}", node.op_type));
                    }
                }
                Ok(Some(out))
            }
            _ => Ok(a),
        }
    }

    /// Anota que `k_dim` o `n_dim` mide `dim`, o falla si ya se sabía que mide otra cosa.
    fn measure(&mut self, width: &'static str, dim: &str) -> Result<(), String> {
        let known = self.size.entry(width).or_insert_with(|| dim.into());
        if !same_dim(known, dim) {
            return Err(format!("ONNX: el grafo tiene filas de medidas distintas, {known} y {dim}, donde la función emitida solo admite una (`{width}`)"));
        }
        if known.parse::<u64>().is_err() {
            *known = dim.into();
        }
        Ok(())
    }

    fn set_width(&mut self, tensor: &'a str, width: &'static str) -> Result<bool, String> {
        let Some(old) = self.width.get(tensor) else {
            self.width.insert(tensor, width);
            return Ok(true);
        };
        let size = |w: &str| self.size.get(w).and_then(|d| d.parse::<u64>().ok());
        if *old == width || (size(old).is_some() && size(old) == size(width)) {
            return Ok(false);
        }
        Err(format!("ONNX: `{tensor}` sale de una operación y entra en otra con medidas que no consta que sean iguales, y la función emitida solo admite `k_dim` y `n_dim`"))
    }

    fn spread_width(&mut self, node: &'a OnnxNodeSpec) -> Result<bool, String> {
        let Some(out) = node.outputs.first() else { return Ok(false) };
        if matches!(node.op_type.as_str(), "MatMul" | "Gemm") {
            let mut any = self.set_width(out, "n_dim")?;
            // Con `transA`, la fila de A es el número de filas de la salida.
            let a = if node.trans_a { "" } else { "k_dim" };
            let b = if node.trans_b { "k_dim" } else { "n_dim" };
            for (tensor, width) in node.inputs.iter().zip([a, b]) {
                any |= self.set_width(tensor, width)?;
            }
            return Ok(any);
        }
        let inputs = if matches!(node.op_type.as_str(), "Add" | "Sub" | "Mul") { 2 } else { 1 };
        let mut any = false;
        for tensor in node.inputs.iter().take(inputs) {
            // Lo que se difunde a lo ancho no tiene la fila de la salida.
            if self.shapes.get(tensor.as_str()).is_some_and(|s| s.last().is_none_or(|d| d == "1")) {
                continue;
            }
            for (from, to) in [(tensor, out), (out, tensor)] {
                if let Some(width) = self.width.get(from.as_str()).copied() {
                    any |= self.set_width(to, width)?;
                }
            }
        }
        Ok(any)
    }

    /// La medida de la función que da la fila de un tensor.
    fn row(&mut self, tensor: &str) -> Result<&'static str, String> {
        let width = self.width.get(tensor).copied().unwrap_or("n_dim");
        if width.is_empty() {
            return Err(format!("ONNX: la fila de `{tensor}` no mide ni `k_dim` ni `n_dim`"));
        }
        if let Some(dim) = self.shapes.get(tensor).and_then(|s| s.last()).cloned() {
            self.measure(width, &dim)?;
        }
        Ok(width)
    }

    /// Qué elemento de `tensor`, difundido sobre la forma `to`, le toca a `%i`: `%i`, `%c` (su columna), `%r` (su fila) o el único.
    /// Sin forma declarada es `unknown`.
    fn index(&self, tensor: &str, to: Option<&Vec<String>>, unknown: &'static str) -> Result<&'static str, String> {
        let trim = |s: &'_ [String]| s.iter().skip_while(|d| *d == "1").cloned().collect::<Vec<_>>();
        let Some(shape) = self.shapes.get(tensor) else { return Ok(unknown) };
        let s = trim(shape);
        let full = to.map(|t| trim(t));
        let fits = |t: &[String]| s.len() == t.len() && s.iter().zip(t).all(|(a, b)| same_dim(a, b));
        let last = |t: &[String]| t.last().is_none_or(|d| s.last().is_some_and(|l| same_dim(d, l)));
        match (&full, s.as_slice()) {
            (Some(t), _) if fits(t) => Ok("%i"),
            (_, []) => Ok("0:u64<wrap>"),
            (_, [_]) if full.as_deref().is_none_or(last) => Ok("%c"),
            (Some(t), [m, one]) if one == "1" && t.len() == 2 && same_dim(m, &t[0]) => Ok("%r"),
            (None, [.., d]) if d != "1" => Ok("%i"),
            _ => Err(format!("ONNX: la forma {shape:?} de `{tensor}` no se puede difundir sobre {to:?}")),
        }
    }
}

/// El eje de un nodo contado desde el final: -1 es el último.
fn onnx_axis(node: &OnnxNodeSpec, shape: Option<&Vec<String>>, default: i64) -> Result<i64, String> {
    let axis = node.axis.unwrap_or(default);
    match shape.map(|s| s.len() as i64) {
        Some(rank) if axis < -rank || axis >= rank => {
            Err(format!("ONNX `{}`: el eje {axis} no existe en una forma de {rank} dimensiones", node.op_type))
        }
        Some(rank) if axis >= 0 => Ok(axis - rank),
        None if axis >= 0 => Err(format!(
            "ONNX `{}`: el eje es el {axis} y el fichero no dice cuántas dimensiones tiene la entrada",
            node.op_type
        )),
        _ => Ok(axis),
    }
}

/// Un valor por cada fila (o columna) `%g`, calculado una sola vez y congelado para que lo lean todos sus elementos.
fn emit_per_row(out: &mut String, escapes: &mut Vec<(String, String)>, name: &str, rows: &str, fty: &str, body: &str) -> String {
    let _ = writeln!(
        out,
        r#"  (%{name}, %{name}_0) = region.alloc<W{name}>({rows}, {fty})
  %{name}_1 = par_for<W{name}>(out = (%{name}, %{name}_0)) |%g| {{
{body}  }}
  (%{name}_f, %{name}_2) = region.freeze<W{name} -> R{name}>(%{name}, %{name}_1)"#
    );
    escapes.push((format!("R{name}"), format!("%{name}_2")));
    format!("%{name}_f")
}

/// Rechaza lo que cambiaría el resultado y el operador emitido no tiene en cuenta.
fn check_onnx_node(node: &OnnxNodeSpec) -> Result<(), String> {
    let op = node.op_type.as_str();
    let known: &[&str] = match op {
        "Gemm" => &["alpha", "beta", "transA", "transB"],
        "Softmax" => &["axis"],
        "Gelu" => &["approximate"],
        "LayerNormalization" | "RMSNormalization" => &["axis", "epsilon", "stash_type"],
        "MatMul" | "Add" | "Sub" | "Mul" | "Relu" | "Sigmoid" | "Silu" => &[],
        other => return Err(format!("ONNX: operador `{other}` no soportado todavía")),
    };
    // `Silu` no es de ONNX, así que su dominio será siempre otro.
    if !(matches!(node.domain.as_str(), "" | "ai.onnx") || op == "Silu" || (op == "Gelu" && node.domain == "com.microsoft")) {
        return Err(format!("ONNX: `{op}` es del dominio `{}`, que no se conoce", node.domain));
    }
    if let Some(a) = node.attrs.iter().find(|a| !known.contains(&a.as_str())) {
        return Err(format!("ONNX `{op}`: atributo `{a}` no soportado"));
    }
    if node.outputs.iter().skip(1).any(|o| !o.is_empty()) {
        return Err(format!("ONNX `{op}`: solo se calcula la primera salida, y pide {:?}", node.outputs));
    }
    if node.stash_type != 1 {
        return Err(format!("ONNX `{op}`: `stash_type` = {}, y solo se calcula en f32", node.stash_type));
    }
    if !matches!(node.approximate.as_str(), "none" | "tanh") {
        return Err(format!("ONNX `Gelu`: `approximate` = `{}` no existe", node.approximate));
    }
    Ok(())
}

fn emit_onnx_graph(
    out: &mut String,
    graph: &OnnxGraphSpec,
    sem: &str,
    fty: &str,
    zero_lit: &str,
    one_lit: &str,
) -> Result<(), String> {
    graph.nodes.iter().try_for_each(check_onnx_node)?;
    let mut tensors = OnnxTensors::new(graph)?;
    // Recopilar todos los tensores de entrada externos (los que no produce ningún nodo).
    let produced: HashSet<&str> = graph
        .nodes
        .iter()
        .flat_map(|n| n.outputs.iter().map(String::as_str))
        .collect();
    let mut ext_inputs: Vec<String> = Vec::new();
    let mut seen_in = HashSet::new();
    for inp in graph
        .inputs
        .iter()
        .chain(graph.nodes.iter().flat_map(|n| n.inputs.iter()))
    {
        if !inp.is_empty() && !produced.contains(inp.as_str()) && seen_in.insert(inp.clone()) {
            ext_inputs.push(inp.clone());
        }
    }
    let final_out = graph
        .outputs
        .first()
        .or_else(|| graph.nodes.last().and_then(|n| n.outputs.first()))
        .ok_or_else(|| "grafo ONNX sin salida".to_string())?
        .clone();

    let mut reg_params: Vec<String> = Vec::new();
    let mut fn_params: Vec<String> = Vec::new();
    let mut where_disjoint: Vec<String> = Vec::new();
    let mut tensor_var: BTreeMap<String, String> = BTreeMap::new();

    for (i, inp) in ext_inputs.iter().enumerate() {
        let r = format!("IN{i}");
        let p = sanitize_ident(inp, "in_");
        reg_params.push(r.clone());
        fn_params.push(format!("{p}: slice<{r}, shr, {fty}>"));
        where_disjoint.push(format!("disjoint({r}, OUT)"));
        tensor_var.insert(inp.clone(), p);
    }
    reg_params.push("OUT".into());
    fn_params.push("k_dim: u64<wrap>".into());
    fn_params.push("n_dim: u64<wrap>".into());
    fn_params.push(format!("out: slice<OUT, mut, {fty}>"));
    fn_params.push("so: st<OUT>".into());
    fn_params.push("wo: st<world>".into());

    let _ = writeln!(
        out,
        "fn onnx_forward<{}>({}) -> (so': st<OUT>, wo': st<world>)",
        reg_params.join(", "),
        fn_params.join(", ")
    );
    if !where_disjoint.is_empty() {
        let _ = writeln!(out, "where {}", where_disjoint.join(", "));
    }
    out.push_str("{\n");

    let mut escapes: Vec<(String, String)> = Vec::new();

    for (idx, node) in graph.nodes.iter().enumerate() {
        let is_last = node.outputs.first().is_some_and(|o| o == &final_out)
            || idx + 1 == graph.nodes.len();
        let out_name = node
            .outputs
            .first()
            .cloned()
            .unwrap_or_else(|| format!("t{idx}"));

        let get_in = |k: usize| -> Result<String, String> {
            let key = node.inputs.get(k).ok_or_else(|| {
                format!(
                    "ONNX nodo `{}` ({}) sin entrada #{k}",
                    node.name, node.op_type
                )
            })?;
            tensor_var
                .get(key)
                .cloned()
                .ok_or_else(|| format!("ONNX tensor `{key}` no definido antes de `{}`", node.op_type))
        };

        let op = node.op_type.as_str();
        let product = matches!(op, "MatMul" | "Gemm");
        let binary = matches!(op, "Add" | "Sub" | "Mul");
        // Una entrada opcional que falta viene sin nombre.
        let has = |k: usize| node.inputs.get(k).is_some_and(|i| !i.is_empty());
        let shape_out = tensors.shapes.get(out_name.as_str()).cloned();
        // Cómo se lee cada entrada que se puede difundir: las dos de una suma, y las que siguen a la primera en el resto.
        let index = |k: usize| tensors.index(&node.inputs[k], shape_out.as_ref(), if binary { "%i" } else { "%c" });
        let mut at = [""; 3];
        for (k, at) in at.iter_mut().enumerate() {
            if has(k) && if binary { k < 2 } else { !(k == 0 || product && k == 1) } {
                *at = index(k)?;
            }
        }
        // La entrada que mide lo que la salida.
        let full = if binary && at[0] != "%i" { 1 } else { 0 };
        if binary && at[full] != "%i" {
            return Err(format!("ONNX `{op}`: ninguna de las dos entradas tiene la forma de la salida, {shape_out:?}"));
        }

        let (dst_reg, dst_slice, dst_st_in, dst_st_out) = if is_last {
            ("OUT".to_string(), "out".to_string(), "so".to_string(), "%so_fin".to_string())
        } else {
            let reg = format!("T{idx}");
            let s = format!("%t_{idx}");
            let s0 = format!("%st0_{idx}");
            let s1 = format!("%st1_{idx}");
            let _ = writeln!(out, "  %len_{idx} = slice.len({})", get_in(full)?);
            if product {
                let _ = writeln!(out, "  %orows_{idx} = u64.div<wrap>(%len_{idx}, k_dim)");
                let _ = writeln!(out, "  %olen_{idx} = u64.mul<wrap>(%orows_{idx}, n_dim)");
            }
            let len = if product { "olen" } else { "len" };
            let _ = writeln!(out, "  ({s}, {s0}) = region.alloc<{reg}>(%{len}_{idx}, {fty})");
            (reg, s, s0, s1)
        };

        match op {
            "MatMul" | "Gemm" => {
                let a = get_in(0)?;
                let b = get_in(1)?;
                let mut a_idx = "%ai = u64.add<wrap>(%rx, %k)".to_string();
                if node.trans_a && tensors.shape(node, 0).is_none_or(|s| s.len() > 1) {
                    let _ = writeln!(out, "  %la_{idx} = slice.len({a})");
                    let _ = writeln!(out, "  %rows_{idx} = u64.div<wrap>(%la_{idx}, k_dim)");
                    a_idx = format!("%kr = u64.mul<wrap>(%k, %rows_{idx})\n      %ai = u64.add<wrap>(%kr, %r)");
                }
                let b_idx = if node.trans_b {
                    "%bi = u64.add<wrap>(%cw, %k)"
                } else {
                    "%kn = u64.mul<wrap>(%k, n_dim)\n      %bi = u64.add<wrap>(%kn, %c)"
                };
                let (mut post, mut val) = (String::new(), "%dot");
                if node.alpha != 1.0 {
                    let _ = writeln!(post, "%ad = f32.mul<{sem}>(%dot, {})", fmt_f32_lit(node.alpha, sem));
                    val = "%ad";
                }
                // Con `beta` = 0, C no cuenta: ni siquiera un NaN suyo.
                if op == "Gemm" && has(2) && node.beta != 0.0 {
                    let mut c = format!("{}[{}]", get_in(2)?, at[2]);
                    if node.beta != 1.0 {
                        let _ = writeln!(post, "    %bc = f32.mul<{sem}>({c}, {})", fmt_f32_lit(node.beta, sem));
                        c = "%bc".into();
                    }
                    let _ = writeln!(post, "    %val = f32.add<{sem}>({val}, {c})");
                    val = "%val";
                }
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %r = u64.div<wrap>(%i, n_dim)
    %c = u64.rem<wrap>(%i, n_dim)
    %rx = u64.mul<wrap>(%r, k_dim)
    %cw = u64.mul<wrap>(%c, k_dim)
    %dot = fold<+, {fty}>(0:u64<wrap>..k_dim, init = {zero_lit}) |%k| {{
      {a_idx}
      {b_idx}
      %p = f32.mul<{sem}>({a}[%ai], {b}[%bi])
      yield %p
    }}
    {post}
    yield {val}
  }}"#
                );
            }
            "Add" | "Sub" | "Mul" => {
                let a = get_in(0)?;
                let b = get_in(1)?;
                let op = op.to_ascii_lowercase();
                let mut pos = "";
                let mut width = "";
                for (name, how) in [("%c", "    %c = u64.rem<wrap>(%i, "), ("%r", "    %r = u64.div<wrap>(%i, ")] {
                    if at.contains(&name) {
                        (pos, width) = (how, tensors.row(&node.inputs[full])?);
                    }
                }
                let end = if pos.is_empty() { "" } else { ")\n" };
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
{pos}{width}{end}    %v = f32.{op}<{sem}>({a}[{}], {b}[{}])
    yield %v
  }}"#,
                    at[0], at[1]
                );
            }
            "Relu" => {
                let a = get_in(0)?;
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %pos = f32.gt({a}[%i], {zero_lit})
    %v = select(%pos, {a}[%i], {zero_lit})
    yield %v
  }}"#
                );
            }
            "Sigmoid" => {
                let a = get_in(0)?;
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %nx = f32.neg({a}[%i])
    %e = f32.exp<{sem}>(%nx)
    %d = f32.add<{sem}>({one_lit}, %e)
    %v = f32.div<{sem}>({one_lit}, %d)
    yield %v
  }}"#
                );
            }
            "Silu" => {
                let a = get_in(0)?;
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %nx = f32.neg({a}[%i])
    %e = f32.exp<{sem}>(%nx)
    %d = f32.add<{sem}>({one_lit}, %e)
    %v = f32.div<{sem}>({a}[%i], %d)
    yield %v
  }}"#
                );
            }
            "Gelu" => {
                let a = get_in(0)?;
                let body = emit_gelu(&a, node.approximate == "tanh", sem, one_lit);
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
{body}    yield %v
  }}"#
                );
            }
            "Softmax" => {
                let a = get_in(0)?;
                let shape = tensors.shape(node, 0).cloned();
                // Antes de la versión 13 el eje que falta es el 1, y se normalizan juntas todas las dimensiones desde él.
                let old = (1..13).contains(&graph.opset);
                let axis = onnx_axis(node, shape.as_ref(), if old { 1 } else { -1 })?;
                let by_rows = axis == -1;
                if !by_rows && (old || shape.is_none_or(|s| s.len() != 2)) {
                    return Err(format!(
                        "ONNX `Softmax`: eje {} no soportado; vale el último, y el primero de una matriz desde la versión 13",
                        node.axis.unwrap_or(1)
                    ));
                }
                let n = tensors.row(&node.inputs[0])?;
                let _ = writeln!(out, "  %la_{idx} = slice.len({a})\n  %rows_{idx} = u64.div<wrap>(%la_{idx}, {n})");
                let rows = format!("%rows_{idx}");
                // Por filas, el grupo `%g` son los `n` seguidos desde `%g * n`; por columnas, uno de cada `n` desde `%g`.
                let (groups, len, base, first, ki, group) = if by_rows {
                    (rows.as_str(), n, format!("    %base = u64.mul<wrap>(%g, {n})\n"), "%base", "%ki = u64.add<wrap>(%base, %k)".to_string(), "div")
                } else {
                    let ki = format!("%kr = u64.mul<wrap>(%k, {n})\n      %ki = u64.add<wrap>(%g, %kr)");
                    (n, rows.as_str(), String::new(), "%g", ki, "rem")
                };
                let mx = emit_per_row(
                    out,
                    &mut escapes,
                    &format!("mx_{idx}"),
                    groups,
                    fty,
                    &format!(
                        r#"{base}    %v = fold<max, {fty}>(0:u64<wrap>..{len}, init = {a}[{first}]) |%k| {{
      {ki}
      yield {a}[%ki]
    }}
    yield %v
"#
                    ),
                );
                let se = emit_per_row(
                    out,
                    &mut escapes,
                    &format!("se_{idx}"),
                    groups,
                    fty,
                    &format!(
                        r#"{base}    %v = fold<+, {fty}>(0:u64<wrap>..{len}, init = {zero_lit}) |%k| {{
      {ki}
      %sh = f32.sub<{sem}>({a}[%ki], {mx}[%g])
      %ex = f32.exp<{sem}>(%sh)
      yield %ex
    }}
    yield %v
"#
                    ),
                );
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %g = u64.{group}<wrap>(%i, {n})
    %shi = f32.sub<{sem}>({a}[%i], {mx}[%g])
    %exi = f32.exp<{sem}>(%shi)
    %v = f32.div<{sem}>(%exi, {se}[%g])
    yield %v
  }}"#
                );
            }
            "RMSNormalization" | "LayerNormalization" => {
                let a = get_in(0)?;
                let g = get_in(1)?;
                let eps = fmt_f32_lit(node.eps, sem);
                if onnx_axis(node, tensors.shape(node, 0), -1)? != -1 {
                    return Err(format!("ONNX `{op}`: solo se normaliza por el último eje, y pide el {:?}", node.axis));
                }
                let n = tensors.row(&node.inputs[0])?;
                let centered = op == "LayerNormalization";
                if !centered && has(2) {
                    return Err(format!("ONNX `{op}`: tiene dos entradas y trae {}", node.inputs.len()));
                }
                let _ = writeln!(out, "  %la_{idx} = slice.len({a})\n  %rows_{idx} = u64.div<wrap>(%la_{idx}, {n})");
                let rows = format!("%rows_{idx}");
                // `LayerNormalization` resta antes la media de la fila; `RMSNormalization`, no.
                let (sub_k, x_k, sub_i, x_i) = if centered {
                    let mu = emit_per_row(
                        out,
                        &mut escapes,
                        &format!("mu_{idx}"),
                        &rows,
                        fty,
                        &format!(
                            r#"    %base = u64.mul<wrap>(%g, {n})
    %sm = fold<+, {fty}>(0:u64<wrap>..{n}, init = {zero_lit}) |%k| {{
      %ki = u64.add<wrap>(%base, %k)
      yield {a}[%ki]
    }}
    %nf = cast<{fty}>({n})
    %v = f32.div<{sem}>(%sm, %nf)
    yield %v
"#
                        ),
                    );
                    (
                        format!("      %xk = f32.sub<{sem}>({a}[%ki], {mu}[%g])\n"),
                        "%xk".to_string(),
                        format!("    %xi = f32.sub<{sem}>({a}[%i], {mu}[%r])\n"),
                        "%xi".to_string(),
                    )
                } else {
                    (String::new(), format!("{a}[%ki]"), String::new(), format!("{a}[%i]"))
                };
                let den = emit_per_row(
                    out,
                    &mut escapes,
                    &format!("den_{idx}"),
                    &rows,
                    fty,
                    &format!(
                        r#"    %base = u64.mul<wrap>(%g, {n})
    %ss = fold<+, {fty}>(0:u64<wrap>..{n}, init = {zero_lit}) |%k| {{
      %ki = u64.add<wrap>(%base, %k)
{sub_k}      %sq = f32.mul<{sem}>({x_k}, {x_k})
      yield %sq
    }}
    %nf = cast<{fty}>({n})
    %mean = f32.div<{sem}>(%ss, %nf)
    %me = f32.add<{sem}>(%mean, {eps})
    %v = f32.sqrt<{sem}>(%me)
    yield %v
"#
                    ),
                );
                let (bias, val) = if has(2) {
                    (format!("    %vb = f32.add<{sem}>(%v, {}[{}])\n", get_in(2)?, at[2]), "%vb")
                } else {
                    (String::new(), "%v")
                };
                let _ = writeln!(
                    out,
                    r#"  {dst_st_out} = par_for<{dst_reg}>(out = ({dst_slice}, {dst_st_in})) |%i| {{
    %r = u64.div<wrap>(%i, {n})
    %c = u64.rem<wrap>(%i, {n})
{sub_i}    %norm = f32.div<{sem}>({x_i}, {den}[%r])
    %v = f32.mul<{sem}>(%norm, {g}[{}])
{bias}    yield {val}
  }}"#,
                    at[1]
                );
            }
            other => unreachable!("`{other}` pasa la comprobación y no se emite"),
        }

        if !is_last {
            let freg = format!("TF{idx}");
            let fslice = format!("%tf_{idx}");
            let ftok = format!("%stf_{idx}");
            let _ = writeln!(
                out,
                "  ({fslice}, {ftok}) = region.freeze<{dst_reg} -> {freg}>({dst_slice}, {dst_st_out})"
            );
            escapes.push((freg, ftok));
            tensor_var.insert(out_name, fslice);
        }
    }

    let mut cur_w = "wo".to_string();
    for (k, (reg, tok)) in escapes.into_iter().enumerate() {
        let nw = format!("%w_e_{k}");
        let _ = writeln!(out, "  {nw} = region.escape({reg} -> world, {tok}, {cur_w})");
        cur_w = nw;
    }
    let _ = writeln!(out, "  return (%so_fin, {cur_w})\n}}\n");
    Ok(())
}
