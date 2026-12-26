"""De dónde salen los pesos de un modelo cuando no son los `.npy` de la extracción: de un GGUF o de los safetensors de
Hugging Face, sin convertirlos. Cada matriz es una vista del fichero y la leen tal cual los núcleos de lib/llm/gguf.osir
(Q4_K, Q5_K, Q6_K, Q8_0, F16 y F32) o de lib/llm/gemv.osir (BF16).

`abre(directorio)` da la fuente, o None si el modelo está en `.npy`. Los nombres que se piden son los de la extracción
(qwen35_extrae.py), que es lo que conoce qwen35.py: aquí está a qué tensor corresponde cada uno en cada formato.
"""

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pesos  # noqa: E402
from cuantiza import Bloques, apila, bf16_to_f32  # noqa: E402


def ficheros(directorio, fin):
    return sorted(os.path.join(directorio, f) for f in os.listdir(directorio) if f.endswith(fin) and not f.startswith("._"))


def abre(directorio):
    if ficheros(directorio, ".npy"):
        return None
    if g := ficheros(directorio, ".gguf"):
        return DeGGUF(g[0])
    if ficheros(directorio, ".safetensors"):
        return DeSafetensors(directorio)
    return None


class Fuente:
    """`matriz` da una matriz en su formato; `vector`, un tensor pequeño en f32."""

    def junta(self, nombres):
        return apila([self.matriz(n) for n in nombres])

    def matriz(self, nombre):
        a = self._crudo(self._nombre(nombre))
        if isinstance(a, Bloques) or a.dtype == np.uint16:
            return a
        if a.dtype not in (np.float16, np.float32):
            raise ValueError(f"{self.origen}: {self._nombre(nombre)} es de {a.dtype}, y las matrices van en BF16, F16, F32 o cuantizadas")
        return Bloques({2: "F16", 4: "F32"}[a.itemsize], a.view(np.uint8), a.shape[1])

    def vector(self, nombre):
        a = self._crudo(self._nombre(nombre))
        if isinstance(a, Bloques):
            raise ValueError(f"{self.origen}: {self._nombre(nombre)} está cuantizado y tiene que venir en coma flotante")
        a = bf16_to_f32(a) if a.dtype == np.uint16 else a.astype(np.float32)
        return self._ajusta(nombre, a)

    def _ajusta(self, nombre, a):
        return a


_CAPA = re.compile(r"layers\.(\d+)\.(.+)")


class DeGGUF(Fuente):
    """Las normas ya llevan el 1 sumado, como en la extracción, y `ssm_a` es −exp(A_log)."""

    CAPA = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
            "mlp.gate_proj": "ffn_gate.weight", "mlp.up_proj": "ffn_up.weight", "mlp.down_proj": "ffn_down.weight",
            "gdn.in_proj_qkv": "attn_qkv.weight", "gdn.in_proj_z": "attn_gate.weight", "gdn.in_proj_b": "ssm_beta.weight",
            "gdn.in_proj_a": "ssm_alpha.weight", "gdn.out_proj": "ssm_out.weight", "gdn.conv1d.weight": "ssm_conv1d.weight",
            "gdn.A_neg_exp": "ssm_a", "gdn.dt_bias": "ssm_dt.bias", "gdn.norm.weight": "ssm_norm.weight",
            "attn.q_proj": "attn_q.weight", "attn.k_proj": "attn_k.weight", "attn.v_proj": "attn_v.weight", "attn.o_proj": "attn_output.weight",
            "attn.q_norm.layernorm.weight": "attn_q_norm.weight", "attn.k_norm.layernorm.weight": "attn_k_norm.weight"}

    def __init__(self, fichero):
        self.origen = fichero
        self.g = pesos.GGUF(fichero)

    def _nombre(self, nombre):
        if nombre == "embed_tokens":
            return "token_embd.weight"
        if nombre == "lm_head":  # Sin él, la salida usa la misma matriz que la entrada.
            return "output.weight" if "output.weight" in self.g.tensors else "token_embd.weight"
        i, resto = _CAPA.fullmatch(nombre).groups()
        return "output_norm.weight" if resto == "final_norm_layernorm.weight" else f"blk.{i}.{self.CAPA[resto]}"

    def _crudo(self, nombre):
        t = self.g.tensors.get(nombre)
        if t is None:
            raise ValueError(f"{self.origen}: le falta el tensor {nombre}")
        a = self.g.tensor(nombre)
        if t.block == 1:
            return a
        if t.type_name not in Bloques.TIPOS:
            raise ValueError(f"{self.origen}: {nombre} está en {t.type_name}. El motor lee {', '.join(Bloques.TIPOS)} y BF16: "
                             "hace falta otra cuantización del modelo, como Q4_K_M, Q5_K_M, Q6_K o Q8_0")
        return Bloques(t.type_name, a, t.shape[-1])


class DeSafetensors(Fuente):
    """Los nombres de `Qwen3_5` en transformers. Allí las normas guardan lo que se suma a 1, salvo la de la DeltaNet, que es
    un factor como los demás, y de A está el logaritmo."""

    CAPA = {"gdn.A_neg_exp": "linear_attn.A_log", "gdn.dt_bias": "linear_attn.dt_bias", "gdn.norm.weight": "linear_attn.norm.weight",
            "gdn.conv1d.weight": "linear_attn.conv1d.weight", "attn.q_norm.layernorm.weight": "self_attn.q_norm.weight",
            "attn.k_norm.layernorm.weight": "self_attn.k_norm.weight"}

    def __init__(self, directorio):
        self.origen = directorio
        self.c = pesos.Checkpoint(directorio)
        if "quantization_config" in self.c.config or "quantization_config" in self.c.config.get("text_config", {}):
            raise ValueError(f"{directorio}: los pesos están cuantizados con otra herramienta (quantization_config). "
                             "El motor lee safetensors en BF16, F16 o F32")
        self.nombres = set(self.c.names())
        self.raiz = next((r for r in ("model.language_model.", "language_model.model.", "model.") if r + "embed_tokens.weight" in self.nombres), None)
        if self.raiz is None:
            raise ValueError(f"{directorio}: no encuentro embed_tokens.weight en los safetensors")

    def _nombre(self, nombre):
        if nombre in ("embed_tokens", "lm_head"):
            return next((n for n in ("lm_head.weight", "language_model.lm_head.weight") if nombre == "lm_head" and n in self.nombres),
                        self.raiz + "embed_tokens.weight")
        i, resto = _CAPA.fullmatch(nombre).groups()
        if resto == "final_norm_layernorm.weight":
            return self.raiz + "norm.weight"
        suyo = self.CAPA.get(resto) or re.sub(r"^attn\.", "self_attn.", re.sub(r"^gdn\.", "linear_attn.", resto))
        return f"{self.raiz}layers.{i}.{suyo}" + ("" if resto in self.CAPA or suyo.endswith(".weight") else ".weight")

    def _crudo(self, nombre):
        if nombre not in self.nombres:
            raise ValueError(f"{self.origen}: le falta el tensor {nombre}")
        return self.c.tensor(nombre)

    def _ajusta(self, nombre, a):
        if nombre.endswith("A_neg_exp"):
            return -np.exp(a)
        if nombre.endswith("conv1d.weight"):  # (canales, 1, 4)
            return a.reshape(len(a), -1)
        return a if nombre.endswith(("dt_bias", "gdn.norm.weight")) else a + np.float32(1)


def config_gguf(g):
    """El config.json de Hugging Face que corresponde a los metadatos de un GGUF de Qwen3.5."""
    m, arq = g.metadata, g.metadata.get("general.architecture")
    if arq != "qwen35":
        raise ValueError(f"{g.path}: es un modelo «{arq}». De GGUF, el motor ejecuta por ahora qwen35 (Qwen3.5 densos)")

    def v(clave):
        if (x := m.get(f"{arq}.{clave}")) is None:
            raise ValueError(f"{g.path}: le falta el metadato {arq}.{clave}")
        return x

    capas = int(v("block_count")) - int(m.get(f"{arq}.nextn_predict_layers", 0))  # Detrás van las de predecir varios tokens.
    nk, nv, dk = int(v("ssm.group_count")), int(v("ssm.time_step_rank")), int(v("ssm.state_size"))
    if nk != nv:
        raise ValueError(f"{g.path}: {nk} cabezas de clave y {nv} de valor en la DeltaNet; de GGUF solo se leen iguales, que es como no cambia su orden")
    dh, embd = int(v("attention.key_length")), g.tensors["token_embd.weight"].shape
    texto = {
        "model_type": "qwen3_5_text", "vocab_size": embd[0], "hidden_size": int(v("embedding_length")), "intermediate_size": int(v("feed_forward_length")),
        "num_hidden_layers": capas, "num_attention_heads": int(v("attention.head_count")), "num_key_value_heads": int(v("attention.head_count_kv")),
        "head_dim": dh, "rms_norm_eps": float(np.float32(v("attention.layer_norm_rms_epsilon")).astype(str)), "max_position_embeddings": int(v("context_length")),
        "layer_types": ["linear_attention" if f"blk.{i}.attn_qkv.weight" in g.tensors else "full_attention" for i in range(capas)],
        "linear_conv_kernel_dim": int(v("ssm.conv_kernel")), "linear_num_key_heads": nk, "linear_num_value_heads": nv,
        "linear_key_head_dim": dk, "linear_value_head_dim": int(v("ssm.inner_size")) // nv,
        "rope_parameters": {"rope_type": "default", "rope_theta": float(v("rope.freq_base")), "partial_rotary_factor": int(v("rope.dimension_count")) / dh},
        "tie_word_embeddings": "output.weight" not in g.tensors, "hidden_act": "silu",
        "eos_token_id": int(m.get("tokenizer.ggml.eos_token_id", 0)),
    }
    return {"model_type": "qwen3_5", "text_config": texto, "tie_word_embeddings": texto["tie_word_embeddings"]}
