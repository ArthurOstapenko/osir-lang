//! Importador sin dependencias de `config.json` (HuggingFace / descriptor declarativo OSIR).
//!
//! Reconoce las familias principales: `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_5`,
//! `qwen3_moe`, `qwen4`, `deepseek_v2`, `deepseek_v3`, `gemma2`, `gemma3`, `glimmer`
//! y esquemas personalizados `osir_model`.

use super::spec::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(#[allow(dead_code)] Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) if n.is_finite() && *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_kw(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_kw(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_kw(b"null", JsonVal::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            other => Err(format!(
                "JSON inválido en byte {}: carácter inesperado {:?}",
                self.pos,
                other.map(|b| b as char)
            )),
        }
    }

    fn expect_kw(&mut self, kw: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(val)
        } else {
            Err(format!("JSON inválido en byte {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("se esperaba `\"` en byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("escape JSON incompleto".into());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("escape \\u incompleto".into());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "UTF-8 inválido en \\u".to_string())?;
                            let cp = u32::from_str_radix(hex, 16)
                                .map_err(|_| "hex inválido en \\u".to_string())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err("cadena JSON sin cerrar".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "número JSON inválido".to_string())?;
        let n: f64 = s
            .parse()
            .map_err(|_| format!("número JSON inválido `{s}`"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("se esperaba `,` o `]` en byte {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("se esperaba `:` en byte {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("se esperaba `,` o `}}` en byte {}", self.pos)),
            }
        }
    }
}

/// Parsea un `config.json` de HuggingFace (o descriptor declarativo OSIR) en un [`ModelSpec`].
pub fn parse_hf_config(json: &str, name_hint: &str) -> Result<ModelSpec, String> {
    let mut parser = JsonParser::new(json);
    let root = parser.parse_val()?;
    let obj = root
        .as_obj()
        .ok_or_else(|| "config.json debe ser un objeto JSON".to_string())?;

    // Algunos modelos multimodales (p. ej. Qwen3.5, Gemma3) anidan el backbone en `text_config`.
    let cfg = obj
        .get("text_config")
        .and_then(JsonVal::as_obj)
        .unwrap_or(obj);

    let get_u64 = |k: &str| cfg.get(k).or_else(|| obj.get(k)).and_then(JsonVal::as_u64);
    let get_f64 = |k: &str| cfg.get(k).or_else(|| obj.get(k)).and_then(JsonVal::as_f64);
    let get_str = |k: &str| cfg.get(k).or_else(|| obj.get(k)).and_then(JsonVal::as_str);
    let get_bool = |k: &str| cfg.get(k).or_else(|| obj.get(k)).and_then(JsonVal::as_bool);

    let model_type = get_str("model_type").unwrap_or("llama").to_ascii_lowercase();
    let mut spec = ModelSpec {
        name: get_str("name")
            .unwrap_or(name_hint)
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect(),
        ..ModelSpec::default()
    };

    spec.family = match model_type.as_str() {
        "llama" | "mistral" => ArchFamily::Llama,
        "qwen2" => ArchFamily::Qwen2,
        "qwen3" => ArchFamily::Qwen3,
        "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen4" => ArchFamily::Qwen35Hybrid,
        "qwen3_moe" | "qwen2_moe" => ArchFamily::Qwen3Moe,
        "deepseek_v2" | "deepseek_v3" => ArchFamily::DeepSeekMla,
        "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "glimmer" => ArchFamily::Gemma,
        other => ArchFamily::Custom(other.into()),
    };

    if let Some(v) = get_u64("vocab_size") {
        spec.vocab_size = v;
    }
    if let Some(v) = get_u64("hidden_size") {
        spec.hidden_size = v;
    }
    if let Some(v) = get_u64("intermediate_size") {
        spec.intermediate_size = v;
    }
    if let Some(v) = get_u64("num_hidden_layers") {
        spec.num_hidden_layers = v;
    }
    if let Some(v) = get_u64("num_attention_heads") {
        spec.num_attention_heads = v.max(1);
    }
    spec.num_key_value_heads = get_u64("num_key_value_heads").unwrap_or(spec.num_attention_heads);
    spec.head_dim = get_u64("head_dim").unwrap_or_else(|| {
        (spec.hidden_size / spec.num_attention_heads.max(1)).max(1)
    });
    if let Some(v) = get_f64("rms_norm_eps") {
        spec.rms_norm_eps = v;
    }
    if let Some(v) = get_f64("rope_theta") {
        spec.rope_theta = v;
    }
    spec.sliding_window = get_u64("sliding_window");
    spec.qk_norm = get_bool("qk_norm").unwrap_or(matches!(
        spec.family,
        ArchFamily::Qwen3 | ArchFamily::Qwen35Hybrid | ArchFamily::Qwen3Moe | ArchFamily::Gemma
    ));
    spec.gated_attention = get_bool("gated_attention")
        .unwrap_or(matches!(spec.family, ArchFamily::Qwen35Hybrid));

    if let Some(act) = get_str("hidden_act").or_else(|| get_str("hidden_activation")) {
        let a = act.to_ascii_lowercase();
        spec.activation = if a.contains("gelu") {
            Activation::GeGlu
        } else if a == "relu" {
            Activation::Relu
        } else {
            Activation::SwiGlu
        };
    }

    // MLA (DeepSeek-V2 / DeepSeek-V3)
    if let Some(kv_lora_rank) = get_u64("kv_lora_rank") {
        spec.family = ArchFamily::DeepSeekMla;
        spec.mla = Some(MlaConfig {
            kv_lora_rank,
            q_lora_rank: get_u64("q_lora_rank").unwrap_or(kv_lora_rank * 2),
            qk_nope_head_dim: get_u64("qk_nope_head_dim").unwrap_or(spec.head_dim),
            qk_rope_head_dim: get_u64("qk_rope_head_dim").unwrap_or(spec.head_dim / 2),
            v_head_dim: get_u64("v_head_dim").unwrap_or(spec.head_dim),
        });
    }

    // MoE (Qwen3-MoE, Qwen4, DeepSeek-V3, Mixtral)
    let num_experts = get_u64("num_experts")
        .or_else(|| get_u64("n_routed_experts"))
        .or_else(|| get_u64("num_local_experts"));
    if let Some(ne) = num_experts
        && ne > 1
    {
        let topk = get_u64("num_experts_per_tok").unwrap_or(2).min(ne).max(1);
        let moe_inter = get_u64("moe_intermediate_size").unwrap_or(spec.intermediate_size);
        let shared = get_u64("shared_expert_intermediate_size").or_else(|| {
            get_u64("n_shared_experts").map(|n| n * moe_inter)
        });
        spec.moe = Some(MoeConfig {
            num_experts: ne,
            num_experts_per_tok: topk,
            moe_intermediate_size: moe_inter,
            shared_expert_intermediate_size: shared,
        });
    }

    // Híbrido Gated DeltaNet + Full GQA (Qwen3.5 / Qwen4)
    if matches!(spec.family, ArchFamily::Qwen35Hybrid)
        || get_u64("full_attention_interval").is_some()
        || get_u64("linear_conv_kernel_dim").is_some()
    {
        spec.hybrid = Some(HybridConfig {
            full_attention_interval: get_u64("full_attention_interval").unwrap_or(4),
            linear_key_head_dim: get_u64("linear_key_head_dim").unwrap_or(spec.head_dim),
            linear_value_head_dim: get_u64("linear_value_head_dim").unwrap_or(spec.head_dim),
            conv_kernel: get_u64("linear_conv_kernel_dim").unwrap_or(4),
        });
    }

    spec.mtp_heads = get_u64("num_nextn_predict_layers")
        .or_else(|| get_u64("mtp_num_hidden_layers"))
        .unwrap_or(0);

    Ok(spec)
}
