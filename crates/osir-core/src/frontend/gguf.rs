//! Importador binario sin dependencias de metadatos **GGUF v2/v3** → [`ModelSpec`].
//!
//! Lee directamente la cabecera y los pares clave-valor de un fichero `.gguf` sin necesitar
//! ninguna biblioteca externa ni copiar tensores a memoria.

use super::spec::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
enum GgufVal {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(#[allow(dead_code)] bool),
    Str(String),
    Array(Vec<GgufVal>),
}

impl GgufVal {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::UInt(v) => Some(*v as f64),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!(
                "GGUF truncado en byte {} (hacían falta {n})",
                self.pos
            ));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        if len > (16 << 20) {
            return Err(format!("cadena GGUF demasiado larga ({len} bytes)"));
        }
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "cadena GGUF no UTF-8".to_string())
    }

    fn value(&mut self, vtype: u32) -> Result<GgufVal, String> {
        match vtype {
            0 => Ok(GgufVal::UInt(u64::from(self.u8()?))),
            1 => Ok(GgufVal::Int(i64::from(self.u8()? as i8))),
            2 => Ok(GgufVal::UInt(u64::from(self.u16()?))),
            3 => Ok(GgufVal::Int(i64::from(self.u16()? as i16))),
            4 => Ok(GgufVal::UInt(u64::from(self.u32()?))),
            5 => Ok(GgufVal::Int(i64::from(self.u32()? as i32))),
            6 => Ok(GgufVal::Float(f64::from(self.f32()?))),
            7 => Ok(GgufVal::Bool(self.u8()? != 0)),
            8 => Ok(GgufVal::Str(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.value(elem_type)?);
                }
                Ok(GgufVal::Array(items))
            }
            10 => Ok(GgufVal::UInt(self.u64()?)),
            11 => Ok(GgufVal::Int(self.u64()? as i64)),
            12 => Ok(GgufVal::Float(self.f64()?)),
            other => Err(format!("tipo GGUF desconocido {other}")),
        }
    }
}

/// Lee los metadatos de un fichero binario `.gguf` (v2 o v3) y construye su [`ModelSpec`].
pub fn parse_gguf(bytes: &[u8], name_hint: &str) -> Result<ModelSpec, String> {
    let mut r = Reader { data: bytes, pos: 0 };
    let magic = r.take(4)?;
    if magic != b"GGUF" {
        return Err("cabecera GGUF inválida (no empieza por `GGUF`)".into());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(format!("versión GGUF no soportada: {version}"));
    }
    let _tensor_count = r.u64()?;
    let kv_count = r.u64()?;

    let mut kv: BTreeMap<String, GgufVal> = BTreeMap::new();
    for _ in 0..kv_count {
        let k = r.string()?;
        let vt = r.u32()?;
        let v = r.value(vt)?;
        kv.insert(k, v);
    }

    let arch = kv
        .get("general.architecture")
        .and_then(GgufVal::as_str)
        .unwrap_or("llama")
        .to_ascii_lowercase();

    let get_u64 = |suffix: &str| kv.get(&format!("{arch}.{suffix}")).and_then(GgufVal::as_u64);
    let get_f64 = |suffix: &str| kv.get(&format!("{arch}.{suffix}")).and_then(GgufVal::as_f64);

    let mut spec = ModelSpec {
        name: kv
            .get("general.name")
            .and_then(GgufVal::as_str)
            .unwrap_or(name_hint)
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect(),
        ..ModelSpec::default()
    };

    spec.family = match arch.as_str() {
        "llama" | "mistral" => ArchFamily::Llama,
        "qwen2" => ArchFamily::Qwen2,
        "qwen3" => ArchFamily::Qwen3,
        "qwen35" | "qwen3_5" | "qwen4" => ArchFamily::Qwen35Hybrid,
        "qwen3moe" | "qwen2moe" => ArchFamily::Qwen3Moe,
        "deepseek2" | "deepseek3" => ArchFamily::DeepSeekMla,
        "gemma" | "gemma2" | "gemma3" | "glimmer" => ArchFamily::Gemma,
        other => ArchFamily::Custom(other.into()),
    };

    if let Some(v) = get_u64("vocab_size").or_else(|| {
        kv.get("tokenizer.ggml.tokens").and_then(|v| match v {
            GgufVal::Array(a) => Some(a.len() as u64),
            _ => None,
        })
    }) {
        spec.vocab_size = v;
    }
    if let Some(v) = get_u64("embedding_length") {
        spec.hidden_size = v;
    }
    if let Some(v) = get_u64("feed_forward_length") {
        spec.intermediate_size = v;
    }
    if let Some(v) = get_u64("block_count") {
        spec.num_hidden_layers = v;
    }
    if let Some(v) = get_u64("attention.head_count") {
        spec.num_attention_heads = v.max(1);
    }
    spec.num_key_value_heads =
        get_u64("attention.head_count_kv").unwrap_or(spec.num_attention_heads);
    spec.head_dim = get_u64("attention.key_length")
        .unwrap_or_else(|| (spec.hidden_size / spec.num_attention_heads.max(1)).max(1));
    if let Some(v) = get_f64("attention.layer_norm_rms_epsilon") {
        spec.rms_norm_eps = v;
    }
    if let Some(v) = get_f64("rope.freq_base") {
        spec.rope_theta = v;
    }
    spec.sliding_window = get_u64("attention.sliding_window");
    if matches!(spec.family, ArchFamily::Gemma) {
        spec.activation = Activation::GeGlu;
        spec.qk_norm = true;
    }

    if let Some(kv_lora_rank) = get_u64("attention.kv_lora_rank") {
        spec.family = ArchFamily::DeepSeekMla;
        spec.mla = Some(MlaConfig {
            kv_lora_rank,
            q_lora_rank: get_u64("attention.q_lora_rank").unwrap_or(kv_lora_rank * 2),
            qk_nope_head_dim: get_u64("attention.key_length").unwrap_or(spec.head_dim),
            qk_rope_head_dim: get_u64("rope.dimension_count").unwrap_or(spec.head_dim / 2),
            v_head_dim: get_u64("attention.value_length").unwrap_or(spec.head_dim),
        });
    }

    if let Some(ne) = get_u64("expert_count")
        && ne > 1
    {
        let topk = get_u64("expert_used_count").unwrap_or(2).min(ne).max(1);
        let moe_inter =
            get_u64("expert_feed_forward_length").unwrap_or(spec.intermediate_size);
        let shared = get_u64("expert_shared_feed_forward_length");
        spec.moe = Some(MoeConfig {
            num_experts: ne,
            num_experts_per_tok: topk,
            moe_intermediate_size: moe_inter,
            shared_expert_intermediate_size: shared,
        });
    }

    if let Some(conv) = get_u64("ssm.conv_kernel") {
        spec.hybrid = Some(HybridConfig {
            full_attention_interval: get_u64("full_attention_interval").unwrap_or(4),
            linear_key_head_dim: get_u64("ssm.state_size").unwrap_or(spec.head_dim),
            linear_value_head_dim: get_u64("ssm.inner_size")
                .map(|s| s / spec.num_attention_heads.max(1))
                .unwrap_or(spec.head_dim),
            conv_kernel: conv,
        });
    }

    Ok(spec)
}
