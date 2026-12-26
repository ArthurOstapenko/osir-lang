"""Constructor, entrenador, ejecutor OSIR y ampliación incremental de un MiniMoE.

Permite crear desde cero un modelo Mixture-of-Experts pequeño (por defecto ~0,2 B de
parámetros activos y 2 expertos, compatible con `engine/intervencion.py:expertos` y los
núcleos Q4F/bf16 de `lib/llm/{gemv,decode}.osir`), entrenarlo con frases que enruten a
expertos distintos, probar modificaciones (redirección, cambio de activación) y añadir
expertos adicionales sin reentrenar ni tocar los pesos existentes.

    python3 engine/mini_moe.py entrenar --salida ~/modelos/mini-moe-0.2b --tamano 0.2b
    python3 engine/mini_moe.py genera --modelo ~/modelos/mini-moe-0.2b --ver-expertos "El sol"
    python3 engine/mini_moe.py genera --modelo ~/modelos/mini-moe-0.2b --redirige-todas 0:1 --comparar "El sol"
    python3 engine/mini_moe.py agrega-experto --modelo ~/modelos/mini-moe-0.2b \\
        --frase "La lluvia moja el tejado." --guardar-expertos ~/modelos/exp2 --salida ~/modelos/mini-moe-3exp
"""

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cuantiza import Q4F, SUPER, bf16_to_f32, dequant_q4f, f32_to_bf16  # noqa: E402
from nucleos import GEMV, Decode  # noqa: E402

EXT = ".dylib" if sys.platform == "darwin" else ".so"

BOS = 256
EOS = 257
PAD = 258
SEP = 259
VOCAB = 260

FRASES_DEFECTO = (
    "El sol brilla sobre el mar azul en verano.",
    "La luna ilumina el bosque oscuro en invierno.",
)

PRESETS = {
    "0.2b": {
        "dim": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 2304,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
    },
    "mini": {
        "dim": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 256,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
    },
    "gsm": {
        "dim": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": 5,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 512,
        "vocab_size": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
    },
}


# --- Tokenizador de vocabulario para programas / GSM8K -------------------------------------

class VocabTokenizer:
    """Tokenizador de palabras y símbolos de programa, serializable en `vocab.json`."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    sep_token_id = 3
    unk_token_id = 4

    def __init__(self, tokens):
        self.id_a_tok = list(tokens)
        self.tok_a_id = {t: i for i, t in enumerate(self.id_a_tok)}
        self.vocab_size = len(self.id_a_tok)

    @staticmethod
    def _divide(texto):
        import re
        return re.findall(r"<(?:pad|bos|eos|sep|unk)>|[a-zA-Z0-9_]+|[+\-*/=;$%?.!,()]", texto.lower())

    @classmethod
    def construye(cls, textos, max_vocab=2048):
        from collections import Counter
        especiales = ["<pad>", "<bos>", "<eos>", "<sep>", "<unk>"]
        programa = ([f"x{i}" for i in range(10)] + [f"v{i}" for i in range(20)]
                    + [f"n{i}" for i in range(2, 10)]
                    + ["+", "-", "*", "/", "=", ";", "$", "%", "?", ".", ",", "(", ")"]
                    + [f"c{c}" for c in (1, 2, 3, 4, 5, 6, 7, 10, 12, 24, 30, 60, 100, 1000)])
        fijos = []
        vistos = set()
        for t in especiales + programa:
            if t not in vistos:
                fijos.append(t)
                vistos.add(t)
        cuenta = Counter()
        for txt in textos:
            for p in cls._divide(txt):
                if p not in vistos:
                    cuenta[p] += 1
        resto = max(0, int(max_vocab) - len(fijos))
        return cls(fijos + [t for t, _ in cuenta.most_common(resto)])

    def encode(self, texto, con_bos=False, con_eos=False):
        ids = []
        if con_bos:
            ids.append(self.bos_token_id)
        for p in self._divide(texto):
            ids.append(self.tok_a_id.get(p, self.unk_token_id))
        if con_eos:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids, saltar_especiales=True):
        especiales = {self.pad_token_id, self.bos_token_id, self.eos_token_id, self.sep_token_id}
        partes = []
        for tid in ids:
            t = int(tid)
            if saltar_especiales and t in especiales:
                continue
            if 0 <= t < len(self.id_a_tok):
                partes.append(self.id_a_tok[t])
        return " ".join(partes)

    def guarda(self, path):
        Path(path).write_text(json.dumps({"tokens": self.id_a_tok}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def carga(cls, path):
        datos = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(datos["tokens"])


def carga_tokenizador_moe(modelo_dir):
    vp = Path(modelo_dir) / "vocab.json"
    if vp.exists():
        return VocabTokenizer.carga(vp)
    return ByteTokenizer()


# --- Tokenizador de bytes UTF-8 ------------------------------------------------------------

class ByteTokenizer:
    """Tokenizador UTF-8 directo: bytes 0..255 más tokens especiales 256..259."""

    bos_token_id = BOS
    eos_token_id = EOS
    pad_token_id = PAD
    sep_token_id = SEP
    vocab_size = VOCAB

    def encode(self, texto, con_bos=True, con_eos=False):
        ids = []
        if con_bos:
            ids.append(BOS)
        ids.extend(texto.encode("utf-8"))
        if con_eos:
            ids.append(EOS)
        return ids

    def decode(self, ids, saltar_especiales=True):
        datos = bytearray()
        for tid in ids:
            t = int(tid)
            if 0 <= t <= 255:
                datos.append(t)
            elif not saltar_especiales:
                etiquetas = {BOS: "<bos>", EOS: "<eos>", PAD: "<pad>", SEP: "<sep>"}
                datos.extend(etiquetas.get(t, f"<{t}>").encode("utf-8"))
        return datos.decode("utf-8", errors="replace")


# --- Configuración y recuento de parámetros ------------------------------------------------

def valida_config(cfg):
    dim = int(cfg["dim"])
    nl = int(cfg["num_hidden_layers"])
    h = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    dh = int(cfg["head_dim"])
    ne = int(cfg["num_experts"])
    ns = int(cfg.get("num_slots", ne))
    topk = int(cfg["num_experts_per_tok"])
    fe = int(cfg["moe_intermediate_size"])
    if dim <= 0 or dim % SUPER:
        raise ValueError(f"dim={dim}: Q4F requiere múltiplo positivo de {SUPER}")
    if fe <= 0 or fe % SUPER:
        raise ValueError(f"moe_intermediate_size={fe}: Q4F requiere múltiplo positivo de {SUPER}")
    if (h * dh) <= 0 or (h * dh) % SUPER:
        raise ValueError(f"h*dh={h * dh}: Q4F requiere múltiplo positivo de {SUPER}")
    if nl < 1:
        raise ValueError(f"num_hidden_layers={nl}: debe ser >= 1")
    if h < 1 or hkv < 1 or h % hkv:
        raise ValueError(f"cabezas incompatibles: h={h}, hkv={hkv}")
    if dh < 2 or dh % 2:
        raise ValueError(f"head_dim={dh}: debe ser par y >= 2")
    if ne < 1 or ns < ne or not 1 <= topk <= ns:
        raise ValueError(f"expertos incompatibles: ne={ne}, num_slots={ns}, topk={topk}")


def cuenta_parametros(cfg):
    valida_config(cfg)
    dim = cfg["dim"]
    nl = cfg["num_hidden_layers"]
    h = cfg["num_attention_heads"]
    hkv = cfg["num_key_value_heads"]
    dh = cfg["head_dim"]
    ne = cfg["num_experts"]
    ns = int(cfg.get("num_slots", ne))
    topk = cfg["num_experts_per_tok"]
    fe = cfg["moe_intermediate_size"]
    vocab = cfg.get("vocab_size", VOCAB)

    emb = vocab * dim
    lm_head = vocab * dim
    normas = (2 * nl + 1) * dim
    attn_capa = (h * dh + 2 * hkv * dh + h * dh) * dim
    exp = 3 * dim * fe
    router_capa = (ns + 1) * dim
    activos = emb + lm_head + normas + nl * (attn_capa + router_capa + (topk + 1) * exp)
    totales = emb + lm_head + normas + nl * (attn_capa + router_capa + (ne + 1) * exp)
    # Q4F ocupa ~0,516 bytes/param (4 bits + 2×f16 por grupo de 256).
    q4f_mb = totales * (0.5 + 4.0 / SUPER) / (1024 * 1024)
    return {"activos": activos, "totales": totales, "q4f_mb_aprox": round(q4f_mb, 2)}


# --- Ejecutor nativo OSIR ------------------------------------------------------------------

def _sigmoid(x):
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)).astype(np.float32)


def _silu(x):
    return (x * _sigmoid(x)).astype(np.float32)


def _rms(x, eps):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))).astype(np.float32)


def _bytes_mat(m):
    if isinstance(m, Q4F):
        return int(m.qs.nbytes + m.sc.nbytes + m.zp.nbytes)
    return int(m.nbytes)


def _normaliza_delegado(spec):
    if isinstance(spec, (str, Path)):
        return {
            "modelo": str(spec),
            "preprocesa": None,
            "postprocesa": None,
            "max_tokens": None,
            "bajo_consumo": True,
            "cache_expertos": 1,
            "contexto": None,
            "parches_por_slot": None,
            "delegados_por_slot": {},
        }
    if not isinstance(spec, dict) or "modelo" not in spec:
        raise ValueError(f"especificación de delegado inválida: {spec!r}")
    pps = spec.get("parches_por_slot")
    dps = spec.get("delegados_por_slot") or {}
    return {
        "modelo": str(spec["modelo"]),
        "preprocesa": spec.get("preprocesa"),
        "postprocesa": spec.get("postprocesa"),
        "max_tokens": spec.get("max_tokens"),
        "bajo_consumo": bool(spec.get("bajo_consumo", True)),
        "cache_expertos": max(1, int(spec.get("cache_expertos", 1))),
        "contexto": int(spec["contexto"]) if spec.get("contexto") is not None else None,
        "parches_por_slot": {int(k): str(v) for k, v in pps.items()} if pps else None,
        "delegados_por_slot": {int(k): _normaliza_delegado(v) for k, v in dps.items()},
    }


def _serializa_delegados(delegados):
    out = {}
    for k, v in sorted((delegados or {}).items(), key=lambda t: int(t[0])):
        d = _normaliza_delegado(v)
        reg = {
            "modelo": d["modelo"],
            "bajo_consumo": d["bajo_consumo"],
            "cache_expertos": d["cache_expertos"],
        }
        if d["max_tokens"] is not None:
            reg["max_tokens"] = int(d["max_tokens"])
        if d["contexto"] is not None:
            reg["contexto"] = int(d["contexto"])
        if d["parches_por_slot"]:
            reg["parches_por_slot"] = {str(sk): sv for sk, sv in sorted(d["parches_por_slot"].items())}
        if d["delegados_por_slot"]:
            reg["delegados_por_slot"] = _serializa_delegados(d["delegados_por_slot"])
        out[str(int(k))] = reg
    return out


class MiniMoE:
    """Ejecutor OSIR de un MiniMoE, compatible con `engine/intervencion.py:expertos`."""

    def __init__(self, modelo_dir, gemv_lib=None, decode_lib=None, contexto=256,
                 expertos_bajo_demanda=False, cache_expertos=1, parches_por_slot=None,
                 delegados_por_slot=None):
        self.dir = str(modelo_dir)
        self.cfg = c = json.loads(Path(self.dir, "config.json").read_text(encoding="utf-8"))
        valida_config(c)
        self.gemv_lib_path = gemv_lib or f"build/libllm_gemv{EXT}"
        self.decode_lib_path = decode_lib or f"build/libllm_decode{EXT}"
        self.g = GEMV(self.gemv_lib_path)
        self.d = Decode(self.decode_lib_path)
        self.nl = int(c["num_hidden_layers"])
        self.dim = int(c["dim"])
        self.eps = float(c.get("rms_norm_eps", 1e-6))
        self.h = int(c["num_attention_heads"])
        self.hkv = int(c["num_key_value_heads"])
        self.dh = int(c["head_dim"])
        self.ne = int(c["num_experts"])
        self.num_slots = int(c.get("num_slots", self.ne))
        self.expertos_activos = [int(x) for x in c.get("expertos_activos", list(range(self.ne)))]
        self.slot_a_fisico = {s: idx for idx, s in enumerate(self.expertos_activos)}
        self.nombres_slots = dict(c.get("nombres_slots", {}))
        self.topk = int(c["num_experts_per_tok"])
        self.fe = int(c["moe_intermediate_size"])
        self.vocab = int(c.get("vocab_size", VOCAB))
        self.enrutado_en_sep = bool(c.get("enrutado_en_sep", False))
        self.sep_token_id = int(c.get("sep_token_id", 3))
        self.contexto = int(contexto)
        self.registrar_rutado = False

        self.expertos_bajo_demanda = bool(expertos_bajo_demanda)
        self.cache_expertos = max(1, int(cache_expertos))
        self.parches_por_slot = {int(k): v for k, v in (parches_por_slot or {}).items()}
        self.delegados_por_slot = {int(k): _normaliza_delegado(v) for k, v in (delegados_por_slot or {}).items()}
        self.expertos_cargados = OrderedDict()
        self._parches_cache = {}
        self._rutas_exp = []

        self.embed = np.load(os.path.join(self.dir, "embed_tokens.bf16.npy"))
        self.final_norm = np.load(os.path.join(self.dir, "final_norm.f32.npy")).astype(np.float32)
        self.lm_head = self._carga_q4f("lm_head")
        self.bytes_tronco = _bytes_mat(self.embed) + _bytes_mat(self.final_norm) + _bytes_mat(self.lm_head)
        bytes_exp_tot = 0
        self.capas = []
        for i in range(self.nl):
            p = f"layers.{i}."
            pref_gu = os.path.join(self.dir, p + "gu")
            pref_dn = os.path.join(self.dir, p + "dn")
            self._rutas_exp.append({"gu": pref_gu, "dn": pref_dn})
            gu_m = None if self.expertos_bajo_demanda else self._carga_q4f(p + "gu")
            dn_m = None if self.expertos_bajo_demanda else self._carga_q4f(p + "dn")
            if not self.expertos_bajo_demanda:
                bytes_exp_tot += _bytes_mat(gu_m) + _bytes_mat(dn_m)
            capa = {
                "n1": np.load(os.path.join(self.dir, p + "n1.f32.npy")).astype(np.float32),
                "n2": np.load(os.path.join(self.dir, p + "n2.f32.npy")).astype(np.float32),
                "qkv": self._carga_q4f(p + "qkv"),
                "o": self._carga_q4f(p + "o"),
                "router": np.load(os.path.join(self.dir, p + "router.bf16.npy")),
                "gu": gu_m,
                "dn": dn_m,
                "sgu": self._carga_q4f(p + "sgu"),
                "sdn": self._carga_q4f(p + "sdn"),
            }
            for k in ("n1", "n2", "qkv", "o", "router", "sgu", "sdn"):
                self.bytes_tronco += _bytes_mat(capa[k])
            self.capas.append(capa)

        self.estadisticas_expertos = {
            "cargas": 0,
            "descargas": 0,
            "cargas_delegados": 0,
            "descargas_delegados": 0,
            "max_en_ram": 0 if self.expertos_bajo_demanda else len(self.expertos_activos),
            "bytes_expertos_actual": 0 if self.expertos_bajo_demanda else bytes_exp_tot,
            "bytes_expertos_pico": 0 if self.expertos_bajo_demanda else bytes_exp_tot,
            "bytes_tronco": self.bytes_tronco,
        }

        theta = float(c.get("rope_theta", 10000.0))
        inv = 1.0 / (theta ** (np.arange(0, self.dh, 2, dtype=np.float32) / self.dh))
        f = np.arange(self.contexto, dtype=np.float32)[:, None] * inv[None, :]
        self.cos = np.cos(f).astype(np.float32)
        self.sin = np.sin(f).astype(np.float32)
        self.reinicia()

    def _carga_q4f(self, nombre):
        b = os.path.join(self.dir, nombre)
        return Q4F(qs=np.load(b + ".qs.npy"), sc=np.load(b + ".sc.npy"), zp=np.load(b + ".zp.npy"))

    @staticmethod
    def _bytes_experto(capas_exp):
        total = 0
        for item in capas_exp:
            if item[0] == "q4f":
                total += _bytes_mat(item[1]) + _bytes_mat(item[2])
            else:
                total += item[1].nbytes + item[2].nbytes + item[3].nbytes
        return int(total)

    def _carga_slot_parche(self, slot):
        from parche import Parche
        src = self.parches_por_slot[slot]
        p_obj = src if isinstance(src, Parche) else Parche.carga(src)
        capas_exp = []
        for i in range(self.nl):
            if i not in p_obj.expertos_slots or slot not in p_obj.expertos_slots[i]:
                return None
            gw, uw, dw = p_obj.expertos_slots[i][slot]
            capas_exp.append((
                "f32",
                np.ascontiguousarray(gw, np.float32),
                np.ascontiguousarray(uw, np.float32),
                np.ascontiguousarray(dw, np.float32),
            ))
        return capas_exp

    def carga_experto(self, slot):
        """Asegura en RAM el experto `slot` (desde disco mmap o `parches_por_slot`)."""
        slot = int(slot)
        if not self.expertos_bajo_demanda:
            return (slot in self.slot_a_fisico) or (slot in self.parches_por_slot)
        if slot in self.expertos_cargados:
            self.expertos_cargados.move_to_end(slot)
            return True
        if slot in self.slot_a_fisico:
            phys = self.slot_a_fisico[slot]
            g0, g1 = phys * 2 * self.fe, (phys + 1) * 2 * self.fe
            d0, d1 = phys * self.dim, (phys + 1) * self.dim
            capas_exp = []
            for i in range(self.nl):
                pref_gu = self._rutas_exp[i]["gu"]
                pref_dn = self._rutas_exp[i]["dn"]
                gu_s = Q4F(
                    qs=np.ascontiguousarray(np.load(pref_gu + ".qs.npy", mmap_mode="r")[g0:g1]),
                    sc=np.ascontiguousarray(np.load(pref_gu + ".sc.npy", mmap_mode="r")[g0:g1]),
                    zp=np.ascontiguousarray(np.load(pref_gu + ".zp.npy", mmap_mode="r")[g0:g1]),
                )
                dn_s = Q4F(
                    qs=np.ascontiguousarray(np.load(pref_dn + ".qs.npy", mmap_mode="r")[d0:d1]),
                    sc=np.ascontiguousarray(np.load(pref_dn + ".sc.npy", mmap_mode="r")[d0:d1]),
                    zp=np.ascontiguousarray(np.load(pref_dn + ".zp.npy", mmap_mode="r")[d0:d1]),
                )
                capas_exp.append(("q4f", gu_s, dn_s))
        elif slot in self.parches_por_slot:
            capas_exp = self._carga_slot_parche(slot)
            if capas_exp is None:
                return False
        else:
            return False

        st = self.estadisticas_expertos
        while len(self.expertos_cargados) >= self.cache_expertos:
            _, evicted = self.expertos_cargados.popitem(last=False)
            st["bytes_expertos_actual"] -= self._bytes_experto(evicted)
            st["descargas"] += 1
        nb = self._bytes_experto(capas_exp)
        self.expertos_cargados[slot] = capas_exp
        st["cargas"] += 1
        st["bytes_expertos_actual"] += nb
        st["max_en_ram"] = max(st["max_en_ram"], len(self.expertos_cargados))
        st["bytes_expertos_pico"] = max(st["bytes_expertos_pico"], st["bytes_expertos_actual"])
        return True

    def descarga_experto(self, slot=None):
        """Descarga de RAM un experto concreto o todos los expertos cargados."""
        if not self.expertos_bajo_demanda:
            return
        st = self.estadisticas_expertos
        if slot is None:
            for s in list(self.expertos_cargados.keys()):
                evicted = self.expertos_cargados.pop(s)
                st["bytes_expertos_actual"] -= self._bytes_experto(evicted)
                st["descargas"] += 1
            st["bytes_expertos_actual"] = 0
        else:
            slot = int(slot)
            evicted = self.expertos_cargados.pop(slot, None)
            if evicted is not None:
                st["bytes_expertos_actual"] -= self._bytes_experto(evicted)
                st["descargas"] += 1

    def _eval_experto_lote(self, i, slot, x2d):
        """Evalúa el experto `slot` en la capa `i` sobre `x2d` float32 `(B, dim)`."""
        slot = int(slot)
        x2 = np.ascontiguousarray(x2d, np.float32)
        if self.expertos_bajo_demanda:
            if not self.carga_experto(slot):
                return None
            entry = self.expertos_cargados[slot][i]
            if entry[0] == "q4f":
                _, gu_s, dn_s = entry
                gu = self.g.linear_q4f(x2, gu_s)
                h = np.ascontiguousarray(_silu(gu[:, :self.fe]) * gu[:, self.fe:], np.float32)
                return self.g.linear_q4f(h, dn_s)
            _, gate_w, up_w, down_w = entry
            with np.errstate(all="ignore"):
                h = _silu(x2 @ gate_w.T) * (x2 @ up_w.T)
                return (h @ down_w.T).astype(np.float32, copy=False)

        if slot in self.slot_a_fisico:
            phys = self.slot_a_fisico[slot]
            L = self.capas[i]
            g0, g1 = phys * 2 * self.fe, (phys + 1) * 2 * self.fe
            d0, d1 = phys * self.dim, (phys + 1) * self.dim
            gu_s = Q4F(qs=L["gu"].qs[g0:g1], sc=L["gu"].sc[g0:g1], zp=L["gu"].zp[g0:g1])
            dn_s = Q4F(qs=L["dn"].qs[d0:d1], sc=L["dn"].sc[d0:d1], zp=L["dn"].zp[d0:d1])
            gu = self.g.linear_q4f(x2, gu_s)
            h = np.ascontiguousarray(_silu(gu[:, :self.fe]) * gu[:, self.fe:], np.float32)
            return self.g.linear_q4f(h, dn_s)
        if slot in self.parches_por_slot:
            if slot not in self._parches_cache:
                carg = self._carga_slot_parche(slot)
                if carg is None:
                    return None
                self._parches_cache[slot] = carg
            _, gate_w, up_w, down_w = self._parches_cache[slot][i]
            with np.errstate(all="ignore"):
                h = _silu(x2 @ gate_w.T) * (x2 @ up_w.T)
                return (h @ down_w.T).astype(np.float32, copy=False)
        return None

    def reinicia(self):
        self.pos = 0
        self.faltantes = []
        self.ultimo_rutado = []
        self.slot_fijo = None
        self._en_sep = False
        self.kc = [np.zeros((self.contexto, self.hkv, self.dh), np.float16) for _ in range(self.nl)]
        self.vc = [np.zeros((self.contexto, self.hkv, self.dh), np.float16) for _ in range(self.nl)]

    def embebe(self, tokens):
        return bf16_to_f32(self.embed[np.asarray(tokens, dtype=np.int64)]).astype(np.float32)

    def lin(self, x, mat):
        return self.g.linear_q4f(np.ascontiguousarray(x, np.float32), mat)

    def atencion(self, i, x, pos):
        L, d = self.capas[i], self.d
        H, HKV, DH = self.h, self.hkv, self.dh
        p = self.lin(x, L["qkv"])
        q = p[:H * DH].reshape(H, DH)
        k = p[H * DH:H * DH + HKV * DH].reshape(HKV, DH)
        v = p[H * DH + HKV * DH:].reshape(HKV, DH)
        cs, sn = self.cos[pos:pos + 1], self.sin[pos:pos + 1]
        q = d.rope(np.ascontiguousarray(q[None], np.float32), cs, sn)[0]
        k = d.rope(np.ascontiguousarray(k[None], np.float32), cs, sn)[0]
        self.kc[i][pos] = k.astype(np.float16)
        self.vc[i][pos] = v.astype(np.float16)
        a = d.attention(np.ascontiguousarray(q, np.float32), self.kc[i][:pos + 1], self.vc[i][:pos + 1],
                        scale=DH ** -0.5)
        return self.lin(np.ascontiguousarray(a.reshape(-1), np.float32), L["o"])

    def ruta_expertos(self, i, x):
        """Logits, puerta compartida, probabilidades, slots y pesos de la mezcla por token."""
        r = self.g.linear_bf16(x, self.capas[i]["router"])
        lg, sg = r[:self.num_slots], r[self.num_slots]
        pr = np.exp(lg - lg.max())
        pr /= pr.sum()
        sel = np.argsort(-pr, kind="stable")[:self.topk]
        w = (pr[sel] / pr[sel].sum()).astype(np.float32)
        return lg, sg, pr, sel, w

    def moe(self, i, x):
        L, g = self.capas[i], self.g
        if self.enrutado_en_sep:
            r = g.linear_bf16(x, L["router"])
            lg, sg = r[:self.num_slots], r[self.num_slots]
            if self.slot_fijo is None:
                if not (self._en_sep and i == self.nl - 1):
                    sgu = g.linear_q4f(x, L["sgu"])
                    hs = np.ascontiguousarray(_silu(sgu[:self.fe]) * sgu[self.fe:], np.float32)
                    return _sigmoid(sg) * g.linear_q4f(hs, L["sdn"])
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                s_pick = int(np.argmax(pr))
                self.slot_fijo = s_pick
                prob_top = float(pr[s_pick])
            else:
                s_pick = int(self.slot_fijo)
                prob_top = 1.0
            out = np.zeros(self.dim, dtype=np.float32)
            if self.expertos_bajo_demanda:
                res = self._eval_experto_lote(i, s_pick, np.ascontiguousarray(x[None, :], np.float32))
                if res is not None:
                    out += res[0]
                    falta = False
                else:
                    self.faltantes.append((i, s_pick))
                    falta = True
            elif s_pick in self.slot_a_fisico:
                phys = np.array([self.slot_a_fisico[s_pick]], dtype=np.uint32)
                gu = g.linear_q4f_sel(x, L["gu"], phys, 2 * self.fe)
                h = np.ascontiguousarray(_silu(gu[0, :self.fe]) * gu[0, self.fe:], np.float32)
                dn = g.linear_q4f_sel(h, L["dn"], phys, self.dim)
                out += dn[0]
                falta = False
            else:
                self.faltantes.append((i, s_pick))
                falta = True
            if self.registrar_rutado:
                self.ultimo_rutado.append((i, s_pick, falta, prob_top))
            sgu = g.linear_q4f(x, L["sgu"])
            hs = np.ascontiguousarray(_silu(sgu[:self.fe]) * sgu[self.fe:], np.float32)
            return out + _sigmoid(sg) * g.linear_q4f(hs, L["sdn"])

        _, sg, pr, sel, w = self.ruta_expertos(i, x)
        if self.num_slots == self.ne and self.expertos_activos == list(range(self.ne)):
            sel_u = sel.astype(np.uint32)
            gu = g.linear_q4f_sel(x, L["gu"], sel_u, 2 * self.fe)
            h = np.ascontiguousarray(_silu(gu[:, :self.fe]) * gu[:, self.fe:], np.float32)
            dn = g.linear_q4f_sel(h, L["dn"], sel_u, self.dim)
            out = w @ dn
            if self.registrar_rutado:
                self.ultimo_rutado.append((i, int(sel[0]), False, float(pr[sel[0]])))
        else:
            out = np.zeros(self.dim, dtype=np.float32)
            for j, s_id in enumerate(sel):
                si = int(s_id)
                if si in self.slot_a_fisico:
                    phys = np.array([self.slot_a_fisico[si]], dtype=np.uint32)
                    gu = g.linear_q4f_sel(x, L["gu"], phys, 2 * self.fe)
                    h = np.ascontiguousarray(_silu(gu[0, :self.fe]) * gu[0, self.fe:], np.float32)
                    dn = g.linear_q4f_sel(h, L["dn"], phys, self.dim)
                    out += w[j] * dn[0]
                else:
                    self.faltantes.append((i, si))
            if self.registrar_rutado:
                s0 = int(sel[0])
                self.ultimo_rutado.append((i, s0, s0 not in self.slot_a_fisico, float(pr[sel[0]])))
        sgu = g.linear_q4f(x, L["sgu"])
        hs = np.ascontiguousarray(_silu(sgu[:self.fe]) * sgu[self.fe:], np.float32)
        return out + _sigmoid(sg) * g.linear_q4f(hs, L["sdn"])

    def paso(self, token, logits=True):
        if self.pos >= self.contexto:
            raise ValueError("contexto lleno")
        self._en_sep = (int(token) == self.sep_token_id)
        try:
            h = self.embebe([int(token)])[0]
            for i in range(self.nl):
                L = self.capas[i]
                x = self.d.rmsnorm(h, L["n1"], self.eps)
                h = h + self.atencion(i, x, self.pos)
                x = self.d.rmsnorm(h, L["n2"], self.eps)
                h = h + self.moe(i, x)
        finally:
            self._en_sep = False
        self.pos += 1
        if not logits:
            return None
        xn = self.d.rmsnorm(h, self.final_norm, self.eps)
        return self.lin(xn, self.lm_head)


def genera(m, tok, prompt, max_tokens=64, eos=None, con_bos=False):
    if eos is None:
        eos = getattr(tok, "eos_token_id", EOS)
    ids = tok.encode(prompt, con_bos=con_bos, con_eos=False)
    m.reinicia()
    lg = None
    for idx, t in enumerate(ids):
        lg = m.paso(t, logits=(idx == len(ids) - 1))
    gen = []
    for _ in range(max_tokens):
        t = int(np.argmax(lg))
        if t == eos:
            break
        gen.append(t)
        lg = m.paso(t)
    return tok.decode(gen), gen


def _prefill_tronco_sep(m, ids, conservar_kv=True):
    """Ejecuta el tronco compartido (sin ningún experto enrutado) hasta `<sep>`."""
    t_len = len(ids)
    if t_len == 0 or t_len > m.contexto:
        raise ValueError(f"longitud de prompt fuera de rango: {t_len} (contexto={m.contexto})")
    H, HKV, DH = m.h, m.hkv, m.dh
    h = np.ascontiguousarray(m.embebe(ids), np.float32)
    cs, sn = m.cos[:t_len], m.sin[:t_len]
    kc_list = [] if conservar_kv else None
    vc_list = [] if conservar_kv else None
    slot = -1
    prob = 0.0
    xm_last = None
    h_sin_exp = None
    for i in range(m.nl):
        L = m.capas[i]
        x = m.d.rmsnorm(h, L["n1"], m.eps)
        p = m.lin(x, L["qkv"])
        q = np.ascontiguousarray(p[:, :H * DH].reshape(t_len, H, DH), np.float32)
        k = np.ascontiguousarray(p[:, H * DH:H * DH + HKV * DH].reshape(t_len, HKV, DH), np.float32)
        v = np.ascontiguousarray(p[:, H * DH + HKV * DH:].reshape(t_len, HKV, DH), np.float32)
        q = m.d.rope(q, cs, sn)
        k = m.d.rope(k, cs, sn)
        k_h = np.ascontiguousarray(k, np.float16)
        v_h = np.ascontiguousarray(v, np.float16)
        attn_out = np.empty((t_len, H * DH), np.float32)
        scale = DH ** -0.5
        for pos in range(t_len):
            a = m.d.attention(np.ascontiguousarray(q[pos], np.float32),
                              k_h[:pos + 1], v_h[:pos + 1], scale=scale)
            attn_out[pos] = a.reshape(-1)
        h = h + m.lin(attn_out, L["o"])
        if conservar_kv:
            kc_list.append(k_h)
            vc_list.append(v_h)
        xm = m.d.rmsnorm(h, L["n2"], m.eps)
        r = m.g.linear_bf16(np.ascontiguousarray(xm, np.float32), L["router"])
        sg = r[:, m.num_slots]
        sgu = m.g.linear_q4f(np.ascontiguousarray(xm, np.float32), L["sgu"])
        hs = np.ascontiguousarray(_silu(sgu[:, :m.fe]) * sgu[:, m.fe:], np.float32)
        sh_out = _sigmoid(sg)[:, None] * m.g.linear_q4f(hs, L["sdn"])
        if i < m.nl - 1:
            h = h + sh_out
        else:
            lg = r[t_len - 1, :m.num_slots]
            pr = np.exp(lg - lg.max())
            pr /= pr.sum()
            slot = int(np.argmax(pr))
            prob = float(pr[slot])
            xm_last = np.ascontiguousarray(xm[t_len - 1], np.float32)
            r_last = np.ascontiguousarray(lg, np.float32)
            h_sin_exp = np.ascontiguousarray(h[t_len - 1] + sh_out[t_len - 1], np.float32)
    if conservar_kv:
        return {"slot": slot, "prob": prob, "kc": kc_list, "vc": vc_list,
                "xm_last": xm_last, "r_last": r_last, "h_sin_exp": h_sin_exp, "len": t_len}
    return {"slot": slot, "prob": prob, "xm_last": xm_last, "r_last": r_last, "len": t_len}


def genera_lote(m, tok, prompts, max_tokens=64, eos=None, con_bos=False,
                conservar_kv=True, tamano_lote=64, omitir_virtuales=False,
                textos_crudos=None, devolver_xm=False):
    """Ejecución en batch en 3 fases para `MiniMoE` con `enrutado_en_sep=True`.

    Soporta cascada jerárquica (`delegados_por_slot`):
    1. Ejecuta solo el tronco compartido + router en cada prompt para detectar su slot.
    2. Agrupa los prompts por slot.
    3. Para slots delegados, descarga expertos locales, carga dinámicamente el sub-MoE hijo,
       invoca `genera_lote` recursivamente y descarga el hijo al terminar. Para slots locales,
       carga 1 experto en RAM a la vez (si `expertos_bajo_demanda=True`) y decodifica en lote.
    """
    if not m.enrutado_en_sep:
        raise ValueError("genera_lote requiere un modelo con enrutado_en_sep=True")
    if eos is None:
        eos = getattr(tok, "eos_token_id", EOS)
    n = len(prompts)
    if textos_crudos is not None and len(textos_crudos) != n:
        raise ValueError("textos_crudos debe tener la misma longitud que prompts")
    t_ini = time.perf_counter()
    seqs = []
    for idx, prompt in enumerate(prompts):
        ids = tok.encode(prompt, con_bos=con_bos, con_eos=False)
        if not ids or int(ids[-1]) != m.sep_token_id:
            raise ValueError(f"prompt[{idx}] no termina en sep_token_id={m.sep_token_id}")
        seqs.append(ids)

    if m.expertos_bajo_demanda:
        m.descarga_experto()
        m.estadisticas_expertos["cargas"] = 0
        m.estadisticas_expertos["descargas"] = 0
        m.estadisticas_expertos["max_en_ram"] = 0
        m.estadisticas_expertos["bytes_expertos_pico"] = 0
    m.estadisticas_expertos["cargas_delegados"] = 0
    m.estadisticas_expertos["descargas_delegados"] = 0

    # Fase 1: tronco + router (sin ningún experto enrutado en RAM).
    estados = [_prefill_tronco_sep(m, ids, conservar_kv=conservar_kv) for ids in seqs]
    t_f1 = time.perf_counter()

    # Fase 2: agrupar por slot predicho en <sep>.
    grupos = {}
    for idx, st in enumerate(estados):
        grupos.setdefault(st["slot"], []).append(idx)

    resultados = [None] * n
    slots_presentes = []
    slots_virtuales = []
    slots_delegados = []
    info_delegados = {}
    H, HKV, DH = m.h, m.hkv, m.dh
    scale = DH ** -0.5
    bs_max = max(1, int(tamano_lote))

    # Fase 3: carga dinámica por grupo (local o sub-modelo delegado) y decodificación en lote.
    for slot in sorted(grupos):
        indices = grupos[slot]
        if slot in m.delegados_por_slot:
            spec = m.delegados_por_slot[slot]
            if m.expertos_bajo_demanda:
                m.descarga_experto()
            hijo_dir = spec["modelo"]
            tok_hijo = carga_tokenizador_moe(hijo_dir)
            hijo = MiniMoE(
                hijo_dir,
                gemv_lib=m.gemv_lib_path,
                decode_lib=m.decode_lib_path,
                contexto=spec["contexto"] or m.contexto,
                expertos_bajo_demanda=bool(spec["bajo_consumo"]),
                cache_expertos=int(spec["cache_expertos"]),
                parches_por_slot=spec["parches_por_slot"],
                delegados_por_slot=spec["delegados_por_slot"],
            )
            m.estadisticas_expertos["cargas_delegados"] += 1
            try:
                sub_crudos = []
                sub_prompts = []
                pre_fn = spec.get("preprocesa")
                post_fn = spec.get("postprocesa")
                for idx in indices:
                    if textos_crudos is not None:
                        crudo = textos_crudos[idx]
                    else:
                        crudo = prompts[idx]
                        if crudo.endswith(" <sep>"):
                            crudo = crudo[:-6]
                        elif crudo.endswith("<sep>"):
                            crudo = crudo[:-5].rstrip()
                    sub_crudos.append(crudo)
                    sp = pre_fn(crudo) if pre_fn is not None else crudo
                    if hijo.enrutado_en_sep and isinstance(tok_hijo, VocabTokenizer):
                        if not sp.rstrip().endswith("<sep>"):
                            sp = sp.rstrip() + " <sep>"
                    sub_prompts.append(sp)
                max_t_h = spec["max_tokens"] if spec.get("max_tokens") is not None else max_tokens
                res_h, info_h = genera_lote(
                    hijo, tok_hijo, sub_prompts, max_tokens=max_t_h,
                    eos=tok_hijo.eos_token_id, conservar_kv=conservar_kv,
                    tamano_lote=tamano_lote, omitir_virtuales=omitir_virtuales,
                    textos_crudos=sub_crudos, devolver_xm=devolver_xm,
                )
                for idx, crudo, r_h in zip(indices, sub_crudos, res_h):
                    txt_out = post_fn(r_h["texto"], crudo, r_h) if post_fn is not None else r_h["texto"]
                    reg_d = {
                        "texto": txt_out,
                        "tokens": r_h["tokens"],
                        "slot": int(slot),
                        "prob": float(estados[idx]["prob"]),
                        "delegado": hijo_dir,
                        "sub_slot": int(r_h["slot"]),
                        "ruta_cascada": [int(slot)] + list(r_h.get("ruta_cascada", [int(r_h["slot"])])),
                        "falta_slot": bool(r_h["falta_slot"]),
                        "slots_faltantes": list(r_h["slots_faltantes"]),
                        "falta_delegado": False,
                    }
                    if devolver_xm:
                        reg_d["xm_sep_padre"] = estados[idx]["xm_last"].copy()
                        reg_d["r_sep_padre"] = estados[idx]["r_last"].copy()
                        reg_d["xm_sep"] = r_h["xm_sep"]
                        reg_d["r_sep"] = r_h["r_sep"]
                    resultados[idx] = reg_d
                slots_delegados.append(int(slot))
                info_delegados[str(slot)] = {"modelo": hijo_dir, "n": len(indices), "lote": info_h}
            finally:
                hijo.descarga_experto()
                del hijo
                m.estadisticas_expertos["descargas_delegados"] += 1
            continue

        presente = m.carga_experto(slot)
        if presente:
            slots_presentes.append(int(slot))
        else:
            slots_virtuales.append(int(slot))
            if omitir_virtuales:
                for idx in indices:
                    reg_o = {
                        "texto": "",
                        "tokens": [],
                        "slot": int(slot),
                        "prob": float(estados[idx]["prob"]),
                        "delegado": None,
                        "sub_slot": None,
                        "ruta_cascada": [int(slot)],
                        "falta_slot": True,
                        "slots_faltantes": [int(slot)],
                        "falta_delegado": True,
                    }
                    if devolver_xm:
                        reg_o["xm_sep"] = estados[idx]["xm_last"].copy()
                        reg_o["r_sep"] = estados[idx]["r_last"].copy()
                    resultados[idx] = reg_o
                continue

        for ini in range(0, len(indices), bs_max):
            sub_idx = indices[ini:ini + bs_max]
            if conservar_kv:
                sub_est = [estados[idx] for idx in sub_idx]
            else:
                sub_est = [_prefill_tronco_sep(m, seqs[idx], conservar_kv=True) for idx in sub_idx]
            b_sz = len(sub_idx)
            gen_toks = [[] for _ in range(b_sz)]

            if max_tokens <= 0:
                for b, idx in enumerate(sub_idx):
                    reg_z = {
                        "texto": "",
                        "tokens": [],
                        "slot": int(slot),
                        "prob": float(sub_est[b]["prob"]),
                        "delegado": None,
                        "sub_slot": None,
                        "ruta_cascada": [int(slot)],
                        "falta_slot": not presente,
                        "slots_faltantes": [] if presente else [int(slot)],
                        "falta_delegado": not presente,
                    }
                    if devolver_xm:
                        reg_z["xm_sep"] = estados[idx]["xm_last"].copy()
                        reg_z["r_sep"] = estados[idx]["r_last"].copy()
                    resultados[idx] = reg_z
                continue

            kc_buf = []
            vc_buf = []
            pos_arr = [0] * b_sz
            for b, st in enumerate(sub_est):
                lp = st["len"]
                cap = min(m.contexto, lp + max_tokens)
                pos_arr[b] = lp
                k_layers = []
                v_layers = []
                for i in range(m.nl):
                    kb = np.zeros((cap, HKV, DH), np.float16)
                    vb = np.zeros((cap, HKV, DH), np.float16)
                    kb[:lp] = st["kc"][i]
                    vb[:lp] = st["vc"][i]
                    k_layers.append(kb)
                    v_layers.append(vb)
                kc_buf.append(k_layers)
                vc_buf.append(v_layers)

            # Paso 0: completar última capa de <sep> con el experto del grupo.
            xm_b = np.ascontiguousarray(np.stack([st["xm_last"] for st in sub_est]), np.float32)
            h_b = np.ascontiguousarray(np.stack([st["h_sin_exp"] for st in sub_est]), np.float32)
            if presente:
                out_e = m._eval_experto_lote(m.nl - 1, slot, xm_b)
                h_b = h_b + out_e
            xn = m.d.rmsnorm(h_b, m.final_norm, m.eps)
            lg = m.lin(xn, m.lm_head)
            next_toks = np.argmax(lg, axis=-1)

            cur_tok = [None] * b_sz
            activos = []
            for b in range(b_sz):
                t = int(next_toks[b])
                if t == eos:
                    continue
                gen_toks[b].append(t)
                if max_tokens > 1 and pos_arr[b] < kc_buf[b][0].shape[0]:
                    cur_tok[b] = t
                    activos.append(b)

            # Pasos 1..max_tokens-1: decodificación en lote de secuencias activas.
            for _ in range(1, max_tokens):
                if not activos:
                    break
                ba = len(activos)
                h = np.ascontiguousarray(m.embebe([cur_tok[b] for b in activos]), np.float32)
                cs = np.ascontiguousarray(np.stack([m.cos[pos_arr[b]] for b in activos]), np.float32)
                sn = np.ascontiguousarray(np.stack([m.sin[pos_arr[b]] for b in activos]), np.float32)
                for i in range(m.nl):
                    L = m.capas[i]
                    x = m.d.rmsnorm(h, L["n1"], m.eps)
                    p = m.lin(x, L["qkv"])
                    q = np.ascontiguousarray(p[:, :H * DH].reshape(ba, H, DH), np.float32)
                    k = np.ascontiguousarray(p[:, H * DH:H * DH + HKV * DH].reshape(ba, HKV, DH), np.float32)
                    v = np.ascontiguousarray(p[:, H * DH + HKV * DH:].reshape(ba, HKV, DH), np.float32)
                    q = m.d.rope(q, cs, sn)
                    k = m.d.rope(k, cs, sn)
                    attn_out = np.empty((ba, H * DH), np.float32)
                    for j, b in enumerate(activos):
                        pos = pos_arr[b]
                        kc_buf[b][i][pos] = k[j].astype(np.float16)
                        vc_buf[b][i][pos] = v[j].astype(np.float16)
                        a_j = m.d.attention(np.ascontiguousarray(q[j], np.float32),
                                            kc_buf[b][i][:pos + 1], vc_buf[b][i][:pos + 1],
                                            scale=scale)
                        attn_out[j] = a_j.reshape(-1)
                    h = h + m.lin(attn_out, L["o"])
                    xm = m.d.rmsnorm(h, L["n2"], m.eps)
                    xm_c = np.ascontiguousarray(xm, np.float32)
                    r = m.g.linear_bf16(xm_c, L["router"])
                    sg = r[:, m.num_slots]
                    sgu = m.g.linear_q4f(xm_c, L["sgu"])
                    hs = np.ascontiguousarray(_silu(sgu[:, :m.fe]) * sgu[:, m.fe:], np.float32)
                    out = _sigmoid(sg)[:, None] * m.g.linear_q4f(hs, L["sdn"])
                    if presente:
                        out = out + m._eval_experto_lote(i, slot, xm_c)
                    h = h + out
                xn = m.d.rmsnorm(h, m.final_norm, m.eps)
                lg = m.lin(xn, m.lm_head)
                next_toks = np.argmax(lg, axis=-1)
                nuevos_activos = []
                for j, b in enumerate(activos):
                    pos_arr[b] += 1
                    t = int(next_toks[j])
                    if t == eos:
                        continue
                    gen_toks[b].append(t)
                    if pos_arr[b] < kc_buf[b][0].shape[0]:
                        cur_tok[b] = t
                        nuevos_activos.append(b)
                activos = nuevos_activos

            for b, idx in enumerate(sub_idx):
                reg_l = {
                    "texto": tok.decode(gen_toks[b]),
                    "tokens": gen_toks[b],
                    "slot": int(slot),
                    "prob": float(sub_est[b]["prob"]),
                    "delegado": None,
                    "sub_slot": None,
                    "ruta_cascada": [int(slot)],
                    "falta_slot": not presente,
                    "slots_faltantes": [] if presente else [int(slot)],
                    "falta_delegado": not presente,
                }
                if devolver_xm:
                    reg_l["xm_sep"] = estados[idx]["xm_last"].copy()
                    reg_l["r_sep"] = estados[idx]["r_last"].copy()
                resultados[idx] = reg_l

        if m.expertos_bajo_demanda and m.cache_expertos <= 1:
            m.descarga_experto(slot)

    t_fin = time.perf_counter()
    info = {
        "grupos": {str(s): len(grupos[s]) for s in sorted(grupos)},
        "slots_presentes": slots_presentes,
        "slots_virtuales": slots_virtuales,
        "slots_delegados": slots_delegados,
        "delegados": info_delegados,
        "seg_fase1": round(t_f1 - t_ini, 4),
        "seg_fase3": round(t_fin - t_f1, 4),
        "seg_total": round(t_fin - t_ini, 4),
        "estadisticas_expertos": dict(m.estadisticas_expertos),
    }
    return resultados, info


def genera_cascada(m, tok, prompt, max_tokens=64, eos=None, con_bos=False,
                   conservar_kv=True, omitir_virtuales=False, texto_crudo=None):
    """Ejecuta un solo prompt a través de una cascada jerárquica `MiniMoE`."""
    crudos = [texto_crudo] if texto_crudo is not None else None
    res, info = genera_lote(
        m, tok, [prompt], max_tokens=max_tokens, eos=eos, con_bos=con_bos,
        conservar_kv=conservar_kv, tamano_lote=1, omitir_virtuales=omitir_virtuales,
        textos_crudos=crudos,
    )
    return res[0], info


def guarda_cascada(ruta, modelo_padre, delegados, meta=None, parches_padre=None):
    """Serializa la topología de una cascada (padre + parches + delegados) en JSON."""
    datos = {
        "formato": 1,
        "modelo_padre": str(modelo_padre),
        "parches_padre": {str(k): str(v) for k, v in sorted((parches_padre or {}).items(), key=lambda t: int(t[0]))},
        "delegados": _serializa_delegados(delegados),
        "meta": dict(meta or {}),
    }
    p = Path(ruta)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    return datos


def carga_cascada(ruta, gemv_lib=None, decode_lib=None, contexto=256,
                  expertos_bajo_demanda=True, cache_expertos=1, preprocesadores=None):
    """Carga un `MiniMoE` padre con sus parches y delegados desde un archivo `cascada.json`."""
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    delegados = {}
    pre_map = {str(k): v for k, v in (preprocesadores or {}).items()}
    for k, spec in datos.get("delegados", {}).items():
        d = _normaliza_delegado(spec)
        if str(k) in pre_map:
            d["preprocesa"] = pre_map[str(k)]
        delegados[int(k)] = d
    parches_padre = {int(k): str(v) for k, v in datos.get("parches_padre", {}).items()} or None
    modelo_dir = datos["modelo_padre"]
    tok = carga_tokenizador_moe(modelo_dir)
    m = MiniMoE(
        modelo_dir, gemv_lib=gemv_lib, decode_lib=decode_lib, contexto=contexto,
        expertos_bajo_demanda=expertos_bajo_demanda, cache_expertos=cache_expertos,
        parches_por_slot=parches_padre, delegados_por_slot=delegados,
    )
    return m, tok, datos


def ampliar_slot_router(modelo_dir, salida_dir, fila_router_ultima, nombre_slot=None):
    """Expande `num_slots -> num_slots + 1` dejando el nuevo slot como virtual.

    Enlaza todos los pesos existentes sin copiarlos y conserva bit a bit las filas previas
    del router y la puerta del experto compartido.
    """
    src = Path(modelo_dir).resolve()
    dst = Path(salida_dir).resolve()
    if dst == src:
        raise ValueError("salida_dir debe ser distinto de modelo_dir")
    if dst.exists():
        raise FileExistsError(f"el directorio de salida ya existe: {dst}")

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    nl = int(cfg["num_hidden_layers"])
    dim = int(cfg["dim"])
    old_ns = int(cfg.get("num_slots", cfg["num_experts"]))
    fila = np.asarray(fila_router_ultima, dtype=np.float32).reshape(1, dim)
    if not np.isfinite(fila).all():
        raise ValueError("fila_router_ultima contiene valores no finitos")

    dst.mkdir(parents=True)
    omitir = {"config.json"} | {f"layers.{i}.router.bf16.npy" for i in range(nl)}
    for entry in sorted(src.iterdir()):
        if entry.is_file() and entry.name not in omitir:
            _enlaza_o_copia(entry, dst / entry.name)

    for i in range(nl):
        p = f"layers.{i}.router.bf16.npy"
        r_old = np.load(src / p)
        if r_old.shape != (old_ns + 1, dim):
            raise ValueError(f"{p}: forma inesperada {r_old.shape}, se esperaba {(old_ns + 1, dim)}")
        if i == nl - 1:
            r_new = f32_to_bf16(fila)
        else:
            r_new = np.zeros((1, dim), dtype=np.uint16)
        r_out = np.ascontiguousarray(np.concatenate([r_old[:old_ns], r_new, r_old[old_ns:]], axis=0))
        np.save(dst / p, r_out)

    nuevo_cfg = dict(cfg)
    nuevo_cfg["num_slots"] = old_ns + 1
    nombres = dict(nuevo_cfg.get("nombres_slots", {}))
    nombres[str(old_ns)] = str(nombre_slot or f"auto_{old_ns}")
    nuevo_cfg["nombres_slots"] = nombres
    nuevo_cfg.update(cuenta_parametros(nuevo_cfg))
    (dst / "config.json").write_text(json.dumps(nuevo_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return old_ns, nuevo_cfg


def carga_expertos_dir(directorio):
    d = Path(directorio)
    rutas = sorted(d.glob("capa_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    if not rutas:
        raise FileNotFoundError(f"no hay archivos capa_*.npz en {directorio}")
    return [str(p) for p in rutas]


# --- Modelo espejo y utilidades de PyTorch (carga diferida) --------------------------------

def _elige_dispositivo(torch, dispositivo):
    if dispositivo != "auto":
        return torch.device(dispositivo)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _cuantiza_q4f_torch(w_np, dispositivo="cpu", bloque=4096):
    import torch
    from qwen4_cuantiza import cuantiza

    w_t = torch.from_numpy(np.ascontiguousarray(w_np, np.float32))
    n, k = w_t.shape
    qs_l, sc_l, zp_l = [], [], []
    dev = _elige_dispositivo(torch, dispositivo)
    for s in range(0, n, bloque):
        trozo = w_t[s:s + bloque]
        try:
            q, sc, zp = cuantiza(trozo.to(dev))
        except Exception:
            q, sc, zp = cuantiza(trozo.to("cpu"))
        qs_l.append(q)
        sc_l.append(sc)
        zp_l.append(zp)
    return (np.ascontiguousarray(np.concatenate(qs_l, axis=0), np.uint8),
            np.ascontiguousarray(np.concatenate(sc_l, axis=0), np.float16),
            np.ascontiguousarray(np.concatenate(zp_l, axis=0), np.float16))


def _construye_torch(cfg, con_compartido=False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, d, eps):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    def aplica_rope(x, cos, sin):
        # x: (T, H, Dh); cos, sin: (T, Dh//2) con rotate_half (como Decode.rope).
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    class Bloque(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["dim"]
            h, hkv, dh = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
            ne, fe = cfg["num_experts"], cfg["moe_intermediate_size"]
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.h, self.hkv, self.dh, self.ne, self.fe, self.dim = h, hkv, dh, ne, fe, d
            self.topk = cfg["num_experts_per_tok"]
            self.n1 = RMSNorm(d, eps)
            self.n2 = RMSNorm(d, eps)
            self.qkv = nn.Linear(d, (h + 2 * hkv) * dh, bias=False)
            self.o = nn.Linear(h * dh, d, bias=False)
            # Última fila = puerta del experto compartido (compatible con intervencion.py).
            self.router = nn.Parameter(torch.empty(ne + 1, d))
            self.gu = nn.Parameter(torch.empty(ne, 2 * fe, d))
            self.dn = nn.Parameter(torch.empty(ne, d, fe))
            self.sgu = nn.Linear(d, 2 * fe, bias=False)
            self.sdn = nn.Linear(fe, d, bias=False)
            nn.init.normal_(self.qkv.weight, std=0.02)
            nn.init.normal_(self.o.weight, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            nn.init.normal_(self.router, std=0.05)
            nn.init.normal_(self.gu, std=0.02)
            nn.init.normal_(self.dn, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            nn.init.normal_(self.sgu.weight, std=0.02)
            if con_compartido:
                nn.init.normal_(self.sdn.weight, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            else:
                nn.init.zeros_(self.sdn.weight)
                self.sdn.weight.requires_grad_(False)
                self.sgu.weight.requires_grad_(False)

        def forward(self, h_in, cos, sin, experto_forzado=None, extra_exp=None, capturar=None,
                    mascara=None, pesos=None):
            T = h_in.shape[0]
            x = self.n1(h_in)
            qkv = self.qkv(x)
            q = qkv[:, :self.h * self.dh].view(T, self.h, self.dh)
            k = qkv[:, self.h * self.dh:(self.h + self.hkv) * self.dh].view(T, self.hkv, self.dh)
            v = qkv[:, (self.h + self.hkv) * self.dh:].view(T, self.hkv, self.dh)
            q = aplica_rope(q, cos[:T], sin[:T])
            k = aplica_rope(k, cos[:T], sin[:T])
            rep = self.h // self.hkv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            scores = torch.einsum("thd,shd->hts", q, k) * (self.dh ** -0.5)
            scores = scores.masked_fill(mascara[None], float("-inf"))
            probs = F.softmax(scores, dim=-1)
            a = torch.einsum("hts,shd->thd", probs, v).reshape(T, self.h * self.dh)
            h_mid = h_in + self.o(a)

            xm = self.n2(h_mid)
            if capturar is not None:
                capturar.append(xm.detach())
            r_all = F.linear(xm, self.router)
            r_lg, sg = r_all[:, :self.ne], r_all[:, self.ne]

            if extra_exp is not None:
                gate_e, up_e, down_e, r_new = extra_exp
                r_lg_full = torch.cat([r_lg, F.linear(xm, r_new[None])], dim=-1)
                gu_e = torch.cat([F.linear(xm, gate_e), F.linear(xm, up_e)], dim=-1)
                out = F.linear(F.silu(gu_e[:, :self.fe]) * gu_e[:, self.fe:], down_e)
                sgu = self.sgu(xm)
                hs = F.silu(sgu[:, :self.fe]) * sgu[:, self.fe:]
                out = out + torch.sigmoid(sg)[:, None] * self.sdn(hs)
                return h_mid + out, r_lg_full

            if experto_forzado is not None:
                e = int(experto_forzado)
                entrada, salida = pesos if pesos is not None else (self.gu, self.dn)
                gu = F.linear(xm, entrada[e])
                out = F.linear(F.silu(gu[:, :self.fe]) * gu[:, self.fe:], salida[e])
            else:
                out = torch.zeros_like(xm)
                probs_e = F.softmax(r_lg, dim=-1)
                top_w, top_i = torch.topk(probs_e, self.topk, dim=-1)
                top_w = top_w / top_w.sum(dim=-1, keepdim=True)
                for e in range(self.ne):
                    mask_e = (top_i == e)
                    if mask_e.any():
                        w_e = torch.where(mask_e, top_w, torch.zeros_like(top_w)).sum(-1, keepdim=True)
                        gu = F.linear(xm, self.gu[e])
                        out = out + w_e * F.linear(F.silu(gu[:, :self.fe]) * gu[:, self.fe:], self.dn[e])
            sgu = self.sgu(xm)
            hs = F.silu(sgu[:, :self.fe]) * sgu[:, self.fe:]
            out = out + torch.sigmoid(sg)[:, None] * self.sdn(hs)
            return h_mid + out, r_lg

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["dim"]
            v = cfg.get("vocab_size", VOCAB)
            dh = cfg["head_dim"]
            theta = float(cfg.get("rope_theta", 10000.0))
            max_pos = int(cfg.get("max_position_embeddings", 256))
            self.embed = nn.Embedding(v, d)
            nn.init.normal_(self.embed.weight, std=0.05)
            self.layers = nn.ModuleList([Bloque() for _ in range(cfg["num_hidden_layers"])])
            self.final_norm = RMSNorm(d, float(cfg.get("rms_norm_eps", 1e-6)))
            self.lm_head = nn.Linear(d, v, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
            inv = 1.0 / (theta ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
            f = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv[None, :]
            self.register_buffer("cos", torch.cos(f), persistent=False)
            self.register_buffer("sin", torch.sin(f), persistent=False)

        def forward(self, ids, experto_forzado=None, extras=None, capturar=None, pesos=None):
            h = self.embed(ids)
            t = ids.shape[0]
            mascara = torch.triu(torch.ones(t, t, device=ids.device, dtype=torch.bool), diagonal=1)
            router_logits = []
            for i, capa in enumerate(self.layers):
                cap_i = [] if capturar is not None else None
                ex_i = extras[i] if extras is not None else None
                h, r_lg = capa(h, self.cos, self.sin, experto_forzado=experto_forzado,
                               extra_exp=ex_i, capturar=cap_i, mascara=mascara,
                               pesos=pesos[i] if pesos is not None else None)
                router_logits.append(r_lg)
                if capturar is not None:
                    capturar[i].append(cap_i[0])
            return self.lm_head(self.final_norm(h)), router_logits

    return Red()


def _guarda_q4f(base, qs, sc, zp):
    np.save(base + ".qs.npy", qs)
    np.save(base + ".sc.npy", sc)
    np.save(base + ".zp.npy", zp)


def guarda_modelo(modelo_torch, cfg, salida_dir, registro_frases, metricas=None, dispositivo="cpu"):
    salida = Path(salida_dir)
    if salida.exists():
        raise FileExistsError(f"el directorio de salida ya existe: {salida}")
    salida.mkdir(parents=True)

    sd = {k: v.detach().cpu().float().numpy() for k, v in modelo_torch.state_dict().items()}
    np.save(salida / "embed_tokens.bf16.npy", f32_to_bf16(sd["embed.weight"]))
    np.save(salida / "final_norm.f32.npy", sd["final_norm.weight"].astype(np.float32))
    _guarda_q4f(str(salida / "lm_head"), *_cuantiza_q4f_torch(sd["lm_head.weight"], dispositivo))

    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        np.save(salida / (p + "n1.f32.npy"), sd[p + "n1.weight"].astype(np.float32))
        np.save(salida / (p + "n2.f32.npy"), sd[p + "n2.weight"].astype(np.float32))
        _guarda_q4f(str(salida / (p + "qkv")), *_cuantiza_q4f_torch(sd[p + "qkv.weight"], dispositivo))
        _guarda_q4f(str(salida / (p + "o")), *_cuantiza_q4f_torch(sd[p + "o.weight"], dispositivo))
        np.save(salida / (p + "router.bf16.npy"), f32_to_bf16(sd[p + "router"]))
        gu = sd[p + "gu"].reshape(-1, cfg["dim"])
        dn = sd[p + "dn"].reshape(-1, cfg["moe_intermediate_size"])
        _guarda_q4f(str(salida / (p + "gu")), *_cuantiza_q4f_torch(gu, dispositivo))
        _guarda_q4f(str(salida / (p + "dn")), *_cuantiza_q4f_torch(dn, dispositivo))
        _guarda_q4f(str(salida / (p + "sgu")), *_cuantiza_q4f_torch(sd[p + "sgu.weight"], dispositivo))
        _guarda_q4f(str(salida / (p + "sdn")), *_cuantiza_q4f_torch(sd[p + "sdn.weight"], dispositivo))

    cuentas = cuenta_parametros(cfg)
    cfg_out = dict(cfg, **cuentas)
    (salida / "config.json").write_text(json.dumps(cfg_out, ensure_ascii=False, indent=2), encoding="utf-8")
    datos_ent = {"frases": registro_frases, "metricas": metricas or {}}
    (salida / "entrenamiento.json").write_text(json.dumps(datos_ent, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg_out


def _carga_en_torch(modelo_dir, dev):
    import torch

    d = Path(modelo_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    red = _construye_torch(cfg, con_compartido=True)

    def q4f_np(nombre):
        b = str(d / nombre)
        return dequant_q4f(Q4F(qs=np.load(b + ".qs.npy"), sc=np.load(b + ".sc.npy"), zp=np.load(b + ".zp.npy")))

    with torch.no_grad():
        red.embed.weight.copy_(torch.from_numpy(bf16_to_f32(np.load(d / "embed_tokens.bf16.npy"))))
        red.final_norm.weight.copy_(torch.from_numpy(np.load(d / "final_norm.f32.npy").astype(np.float32)))
        red.lm_head.weight.copy_(torch.from_numpy(q4f_np("lm_head")))
        for i in range(cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            capa = red.layers[i]
            capa.n1.weight.copy_(torch.from_numpy(np.load(d / (p + "n1.f32.npy")).astype(np.float32)))
            capa.n2.weight.copy_(torch.from_numpy(np.load(d / (p + "n2.f32.npy")).astype(np.float32)))
            capa.qkv.weight.copy_(torch.from_numpy(q4f_np(p + "qkv")))
            capa.o.weight.copy_(torch.from_numpy(q4f_np(p + "o")))
            capa.router.copy_(torch.from_numpy(bf16_to_f32(np.load(d / (p + "router.bf16.npy")))))
            capa.gu.copy_(torch.from_numpy(q4f_np(p + "gu").reshape(cfg["num_experts"], 2 * cfg["moe_intermediate_size"], cfg["dim"])))
            capa.dn.copy_(torch.from_numpy(q4f_np(p + "dn").reshape(cfg["num_experts"], cfg["dim"], cfg["moe_intermediate_size"])))
            capa.sgu.weight.copy_(torch.from_numpy(q4f_np(p + "sgu")))
            capa.sdn.weight.copy_(torch.from_numpy(q4f_np(p + "sdn")))

    for param in red.parameters():
        param.requires_grad_(False)
    red.to(dev)
    red.eval()
    return red, cfg


# --- Entrenamiento desde cero --------------------------------------------------------------

def _prefijo_comun(a, b):
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def _indices_distinguibles(secuencias, exp_ids):
    """Para cada secuencia, primera posición desde la que su prefijo ya no coincide con el de
    ninguna secuencia asignada a otro experto (siempre >= 1 si comparten BOS)."""
    inicio = []
    for i, (si, ei) in enumerate(zip(secuencias, exp_ids)):
        p = 0
        for j, (sj, ej) in enumerate(zip(secuencias, exp_ids)):
            if i != j and ej != ei:
                p = max(p, _prefijo_comun(si, sj))
        inicio.append(min(p, max(0, len(si) - 1)))
    return inicio


def entrenar_desde_cero(frases, salida_dir, preset="0.2b", cfg_extra=None, pasos=120, lr=1e-3,
                        peso_router=2.0, semilla=42, dispositivo="auto", con_compartido=False,
                        objetivo_perdida=0.02, log=print, adam_fusionado=False):
    import torch
    import torch.nn.functional as F

    if preset not in PRESETS:
        raise ValueError(f"preset desconocido: {preset!r}")
    frases = [str(f) for f in frases]
    if len(frases) < 2:
        raise ValueError("indica al menos dos frases")

    cfg = dict(PRESETS[preset])
    if cfg_extra:
        cfg.update(cfg_extra)
    tok = ByteTokenizer()
    secuencias = [tok.encode(f, con_bos=False, con_eos=True) for f in frases]
    max_len = max(len(s) for s in secuencias)
    if max_len > cfg["max_position_embeddings"]:
        cfg["max_position_embeddings"] = max_len
    valida_config(cfg)

    torch.manual_seed(semilla)
    dev = _elige_dispositivo(torch, dispositivo)
    red = _construye_torch(cfg, con_compartido=con_compartido).to(dev)
    red.train()
    params = [p for p in red.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, **({"fused": True} if adam_fusionado else {}))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pasos, eta_min=lr * 0.1)

    exp_ids = [k % cfg["num_experts"] for k in range(len(secuencias))]
    inicios = _indices_distinguibles([s[:-1] for s in secuencias], exp_ids)
    # Posiciones donde dos frases con el mismo prefijo piden un carácter distinto no son predecibles.
    inicios_tok = _indices_distinguibles([s[:-1] for s in secuencias], [s[1] for s in secuencias])
    pares = [(torch.tensor(s[:-1], dtype=torch.long, device=dev),
              torch.tensor(s[1:], dtype=torch.long, device=dev),
              eid, ini, ini_t) for s, eid, ini, ini_t in zip(secuencias, exp_ids, inicios, inicios_tok)]

    objetivos = [torch.full((len(x) - ini,), e, dtype=torch.long, device=dev)
                 for x, _, e, ini, _ in pares]
    r_tot = sum(len(t) for t in objetivos) * len(red.layers)
    t_tot = sum(len(y) - ini_t for _, y, _, _, ini_t in pares)
    if dev.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    paso_final = 0
    lm_val = r_val = r_acc = tok_acc = 0.0
    for step in range(1, pasos + 1):
        opt.zero_grad(set_to_none=True)
        # Una sola operación inversa por matriz reúne los gradientes de todos los
        # expertos. Indexar el parámetro por frase crea un gradiente denso por frase.
        pesos = [(c.gu.unbind(), c.dn.unbind()) for c in red.layers] if dev.type == "mps" else None
        medir = step == pasos or step >= 25 or (log and (step == 1 or step % 20 == 0))
        perdidas, aciertos = [], []
        loss = None
        for (x, y, exp_id, ini, ini_t), target_r in zip(pares, objetivos):
            logits, r_list = red(x, experto_forzado=exp_id, pesos=pesos)
            lm_l = F.cross_entropy(logits[ini_t:], y[ini_t:])
            # Solo supervisar el router a partir del primer token que distingue a cada experto.
            r_l = sum(F.cross_entropy(rl[ini:], target_r) for rl in r_list) / len(r_list)
            item_loss = (lm_l + peso_router * r_l) / len(pares)
            loss = item_loss if loss is None else loss + item_loss
            if medir:
                perdidas.extend((lm_l.detach(), r_l.detach()))
                aciertos.append((logits[ini_t:].detach().argmax(-1) == y[ini_t:]).sum())
                rutas = torch.stack([rl[ini:].detach() for rl in r_list])
                aciertos.append((rutas.argmax(-1) == exp_id).sum())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        paso_final = step
        if not medir:
            continue
        # Dos lecturas por paso medido. Conserva la suma de pérdidas en Python y en orden.
        valores = torch.stack(perdidas).tolist()
        lm_val = sum(v / len(pares) for v in valores[::2])
        r_val = sum(v / len(pares) for v in valores[1::2])
        cuentas = torch.stack(aciertos).tolist()
        r_acc = sum(cuentas[1::2]) / max(r_tot, 1)
        tok_acc = sum(cuentas[::2]) / max(t_tot, 1)
        if step == 1 or step % 20 == 0 or (step >= 25 and lm_val < objetivo_perdida and r_acc == 1.0 and tok_acc == 1.0):
            if log:
                log(f"[entrenar] paso {step:3d}/{pasos} lm={lm_val:.4f} router={r_val:.4f} "
                    f"tok_acc={tok_acc:.3f} router_acc={r_acc:.3f} ({time.perf_counter() - t0:.1f}s)")
        if step >= 25 and lm_val < objetivo_perdida and r_acc == 1.0 and tok_acc == 1.0:
            break

    if dev.type == "mps":
        torch.mps.synchronize()
    registro = [{"experto": k % cfg["num_experts"], "texto": f} for k, f in enumerate(frases)]
    metricas = {
        "dispositivo": str(dev),
        "pasos": paso_final,
        "lm_loss": lm_val,
        "router_loss": r_val,
        "tok_acc": tok_acc,
        "router_acc": r_acc,
        "segundos": round(time.perf_counter() - t0, 2),
        "con_compartido": bool(con_compartido),
    }
    cfg_out = guarda_modelo(red, cfg, salida_dir, registro, metricas=metricas, dispositivo=str(dev))
    return cfg_out, metricas


# --- Añadir un experto adicional -----------------------------------------------------------

def _enlaza_o_copia(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _concat_q4f(base_dir, nombre, qs_n, sc_n, zp_n):
    b = str(Path(base_dir) / nombre)
    qs = np.ascontiguousarray(np.concatenate([np.load(b + ".qs.npy"), qs_n], axis=0))
    sc = np.ascontiguousarray(np.concatenate([np.load(b + ".sc.npy"), sc_n], axis=0))
    zp = np.ascontiguousarray(np.concatenate([np.load(b + ".zp.npy"), zp_n], axis=0))
    return qs, sc, zp


def agrega_experto(modelo_dir, frase, salida_dir=None, guardar_expertos=None, guardar_parche=None,
                   pasos=120, lr=2e-3, peso_router=4.0, margen_router=3.0, semilla=123,
                   dispositivo="auto", objetivo_perdida=0.02, log=print):
    """Entrena un experto nuevo (`id = ne`) congelando todos los pesos existentes."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not salida_dir and not guardar_expertos and not guardar_parche:
        raise ValueError("indica --salida, --guardar-expertos y/o --guardar-parche")
    src = Path(modelo_dir).resolve()
    if salida_dir and Path(salida_dir).exists():
        raise FileExistsError(f"el directorio de salida ya existe: {salida_dir}")
    if guardar_expertos and Path(guardar_expertos).exists():
        raise FileExistsError(f"el directorio de expertos ya existe: {guardar_expertos}")
    if guardar_parche and Path(guardar_parche).exists():
        raise FileExistsError(f"el parche ya existe: {guardar_parche}")

    torch.manual_seed(semilla)
    dev = _elige_dispositivo(torch, dispositivo)
    red, cfg = _carga_en_torch(src, dev)
    tok = ByteTokenizer()
    ent = json.loads((src / "entrenamiento.json").read_text(encoding="utf-8"))
    frases_prev = ent.get("frases", [])
    ne = cfg["num_experts"]
    nl = cfg["num_hidden_layers"]
    dim = cfg["dim"]
    fe = cfg["moe_intermediate_size"]

    # Capturar activaciones de entrada al MoE y logits de los routers congelados para no regresión.
    # Cada token previo (incluido BOS) conserva su ganador real para evitar interferencias.
    x_prev = [[] for _ in range(nl)]
    r_prev = [[] for _ in range(nl)]
    w_prev = [[] for _ in range(nl)]
    seqs_prev = []
    with torch.no_grad():
        for reg in frases_prev:
            seq_p = tok.encode(reg["texto"], con_bos=False, con_eos=True)[:-1]
            seqs_prev.append(seq_p)
            ids = torch.tensor(seq_p, dtype=torch.long, device=dev)
            caps = [[] for _ in range(nl)]
            _, rl_list = red(ids, capturar=caps)
            for i in range(nl):
                x_prev[i].append(caps[i][0])
                r_prev[i].append(rl_list[i].detach())
                w_prev[i].append(rl_list[i].detach().argmax(-1))
    x_prev_cat = [torch.cat(lst, dim=0) for lst in x_prev] if frases_prev else []
    r_prev_cat = [torch.cat(lst, dim=0) for lst in r_prev] if frases_prev else []
    w_prev_cat = [torch.cat(lst, dim=0) for lst in w_prev] if frases_prev else []

    # Solo los parámetros del nuevo experto por capa se entrenan (experto y router por separado).
    gates = nn.ParameterList([nn.Parameter(torch.randn(fe, dim, device=dev) * 0.02) for _ in range(nl)])
    ups = nn.ParameterList([nn.Parameter(torch.randn(fe, dim, device=dev) * 0.02) for _ in range(nl)])
    downs = nn.ParameterList([nn.Parameter(torch.randn(dim, fe, device=dev) * (0.02 / np.sqrt(2 * nl))) for _ in range(nl)])
    routers = nn.ParameterList([nn.Parameter(torch.randn(dim, device=dev) * 0.05) for _ in range(nl)])
    exp_params = list(gates) + list(ups) + list(downs)
    opt_exp = torch.optim.AdamW(exp_params, lr=lr, weight_decay=0.0)
    sched_exp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_exp, T_max=pasos, eta_min=lr * 0.1)

    seq_new = tok.encode(frase, con_bos=False, con_eos=True)
    ini_new = max((_prefijo_comun(seq_new[:-1], sp) for sp in seqs_prev), default=0)
    ini_new = min(ini_new, max(0, len(seq_new) - 2))
    x_new = torch.tensor(seq_new[:-1], dtype=torch.long, device=dev)
    y_new = torch.tensor(seq_new[1:], dtype=torch.long, device=dev)
    target_new = torch.full((x_new.shape[0] - ini_new,), ne, dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    paso_final = 0
    lm_val = tok_acc = r_new_acc = 0.0
    regresiones = 0
    for step in range(1, pasos + 1):
        opt_exp.zero_grad(set_to_none=True)
        extras = [(gates[i], ups[i], downs[i], routers[i]) for i in range(nl)]
        logits, _ = red(x_new, extras=extras)
        lm_l = F.cross_entropy(logits[ini_new:], y_new[ini_new:])
        lm_l.backward()
        torch.nn.utils.clip_grad_norm_(exp_params, 1.0)
        opt_exp.step()
        sched_exp.step()

        paso_final = step
        lm_val = float(lm_l.detach())
        tok_acc = float((logits[ini_new:].detach().argmax(-1) == y_new[ini_new:]).float().mean())
        if step == 1 or step % 20 == 0 or (step >= 25 and lm_val < objetivo_perdida and tok_acc == 1.0):
            if log:
                log(f"[agrega-experto] paso {step:3d}/{pasos} lm={lm_val:.4f} tok_acc={tok_acc:.3f} ({time.perf_counter() - t0:.1f}s)")
        if step >= 25 and lm_val < objetivo_perdida and tok_acc == 1.0:
            break

    # Ajuste convexo de cada fila nueva del router sobre las activaciones finales congeladas.
    extras_fin = [(gates[i], ups[i], downs[i], routers[i]) for i in range(nl)]
    with torch.no_grad():
        caps_new = [[] for _ in range(nl)]
        _, r_old_new = red(x_new, extras=extras_fin, capturar=caps_new)
        x_new_cap = [caps_new[i][0] for i in range(nl)]
        r_old_new_base = [r_old_new[i][:, :ne].detach() for i in range(nl)]

    opt_r = torch.optim.Adam(list(routers), lr=max(lr, 2e-2))
    for _ in range(500):
        opt_r.zero_grad(set_to_none=True)
        r_loss = torch.tensor(0.0, device=dev)
        r_ok = 0
        r_tot = 0
        reg_i = 0
        for i in range(nl):
            rn_pos = F.linear(x_new_cap[i][ini_new:], routers[i][None])
            r_all_pos = torch.cat([r_old_new_base[i][ini_new:], rn_pos], dim=-1)
            ce_pos = F.cross_entropy(r_all_pos, target_new)
            old_max_pos = r_old_new_base[i][ini_new:].max(dim=-1).values
            pen_pos = F.relu((old_max_pos + margen_router) - rn_pos.squeeze(1)).mean()
            r_loss = r_loss + (ce_pos + pen_pos) / nl
            r_ok += int((r_all_pos.detach().argmax(-1) == ne).sum())
            r_tot += int(target_new.shape[0])
            if w_prev_cat:
                rn_prev = F.linear(x_prev_cat[i], routers[i][None])
                r_all_prev = torch.cat([r_prev_cat[i], rn_prev], dim=-1)
                ce_neg = F.cross_entropy(r_all_prev, w_prev_cat[i])
                old_tgt = r_prev_cat[i].gather(1, w_prev_cat[i][:, None]).squeeze(1)
                pen_neg = F.relu(rn_prev.squeeze(1) - (old_tgt - margen_router)).mean()
                r_loss = r_loss + 4.0 * (ce_neg + pen_neg) / nl
                reg_i += int((r_all_prev.detach().argmax(-1) != w_prev_cat[i]).sum())
        r_loss.backward()
        opt_r.step()
        r_new_acc = r_ok / max(r_tot, 1)
        regresiones = reg_i
        if r_new_acc == 1.0 and regresiones == 0 and float(r_loss.detach()) < 1e-2:
            break
    if log:
        log(f"[agrega-experto] router listo: r_new_acc={r_new_acc:.3f} reg_prev={regresiones} "
            f"({time.perf_counter() - t0:.1f}s)")

    gates_np = [g.detach().cpu().float().numpy() for g in gates]
    ups_np = [u.detach().cpu().float().numpy() for u in ups]
    downs_np = [d.detach().cpu().float().numpy() for d in downs]
    routers_np = [r.detach().cpu().float().numpy() for r in routers]

    if guardar_expertos:
        ed = Path(guardar_expertos)
        ed.mkdir(parents=True)
        for i in range(nl):
            np.savez(ed / f"capa_{i}.npz", capa=i, gate=gates_np[i], up=ups_np[i],
                     down=downs_np[i], router=routers_np[i])

    if guardar_parche:
        from parche import Parche
        p_exp = Parche(meta={"origen": "mini_moe_agrega_experto", "experto_id": ne,
                             "descripcion": f"Experto {ne}: {frase}"})
        for i in range(nl):
            p_exp.añade_experto(i, gates_np[i], ups_np[i], downs_np[i], routers_np[i])
        p_exp.guarda(guardar_parche)

    info = {
        "experto_id": ne,
        "frase": frase,
        "pasos": paso_final,
        "lm_loss": lm_val,
        "tok_acc": tok_acc,
        "router_new_acc": r_new_acc,
        "regresiones_previas": regresiones,
        "segundos": round(time.perf_counter() - t0, 2),
    }

    if salida_dir:
        dst = Path(salida_dir).resolve()
        if dst == src:
            raise ValueError("salida_dir debe ser distinto del modelo base")
        dst.mkdir(parents=True)
        omitir = {"config.json", "entrenamiento.json"}
        for i in range(nl):
            p = f"layers.{i}."
            omitir |= {p + "router.bf16.npy", p + "gu.qs.npy", p + "gu.sc.npy", p + "gu.zp.npy",
                       p + "dn.qs.npy", p + "dn.sc.npy", p + "dn.zp.npy"}
        for entry in sorted(src.iterdir()):
            if entry.is_file() and entry.name not in omitir:
                _enlaza_o_copia(entry, dst / entry.name)
        for i in range(nl):
            p = f"layers.{i}."
            # Expertos existentes intactos bit a bit; solo se anexa el experto nuevo.
            gu_new = np.vstack([gates_np[i], ups_np[i]])
            _guarda_q4f(str(dst / (p + "gu")), *_concat_q4f(src, p + "gu", *_cuantiza_q4f_torch(gu_new, str(dev))))
            _guarda_q4f(str(dst / (p + "dn")), *_concat_q4f(src, p + "dn", *_cuantiza_q4f_torch(downs_np[i], str(dev))))
            # Insertar fila del router nuevo en ne, desplazando la puerta compartida a ne+1.
            r_old = np.load(src / (p + "router.bf16.npy"))
            r_new_bf16 = f32_to_bf16(routers_np[i][None, :])
            r_out = np.ascontiguousarray(np.concatenate([r_old[:ne], r_new_bf16, r_old[ne:]], axis=0))
            np.save(dst / (p + "router.bf16.npy"), r_out)
        nuevo_cfg = dict(cfg)
        nuevo_cfg["num_experts"] = ne + 1
        nuevo_cfg.update(cuenta_parametros(nuevo_cfg))
        (dst / "config.json").write_text(json.dumps(nuevo_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        nuevo_ent = dict(ent)
        nuevo_ent["frases"] = list(frases_prev) + [{"experto": ne, "texto": frase}]
        nuevo_ent["ampliaciones"] = list(ent.get("ampliaciones", [])) + [info]
        (dst / "entrenamiento.json").write_text(json.dumps(nuevo_ent, ensure_ascii=False, indent=2), encoding="utf-8")

    return info


# --- CLI -----------------------------------------------------------------------------------

# --- Entrenamiento por lotes con slots virtuales y materialización bajo demanda ------------

def _construye_torch_lote(cfg, con_compartido=True, dropout=0.0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    num_slots = int(cfg.get("num_slots", cfg["num_experts"]))
    activos = [int(x) for x in cfg.get("expertos_activos", list(range(cfg["num_experts"])))]
    slot_a_fisico = {s: idx for idx, s in enumerate(activos)}
    ne = len(activos)
    drop_p = float(dropout)

    class RMSNorm(nn.Module):
        def __init__(self, d, eps):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    def aplica_rope(x, cos, sin):
        # x: (B, T, H, Dh)
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        c, s = cos[None, :x.shape[1], None, :], sin[None, :x.shape[1], None, :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    class BloqueLote(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["dim"]
            h, hkv, dh = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
            fe = cfg["moe_intermediate_size"]
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.h, self.hkv, self.dh, self.fe, self.dim = h, hkv, dh, fe, d
            self.num_slots = num_slots
            self.n1 = RMSNorm(d, eps)
            self.n2 = RMSNorm(d, eps)
            self.qkv = nn.Linear(d, (h + 2 * hkv) * dh, bias=False)
            self.o = nn.Linear(h * dh, d, bias=False)
            self.drop_attn = nn.Dropout(drop_p)
            self.drop_mlp = nn.Dropout(drop_p)
            self.router = nn.Parameter(torch.empty(num_slots + 1, d))
            self.gu = nn.Parameter(torch.empty(ne, 2 * fe, d))
            self.dn = nn.Parameter(torch.empty(ne, d, fe))
            self.sgu = nn.Linear(d, 2 * fe, bias=False)
            self.sdn = nn.Linear(fe, d, bias=False)
            nn.init.normal_(self.qkv.weight, std=0.02)
            nn.init.normal_(self.o.weight, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            nn.init.normal_(self.router, std=0.05)
            nn.init.normal_(self.gu, std=0.02)
            nn.init.normal_(self.dn, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            nn.init.normal_(self.sgu.weight, std=0.02)
            if con_compartido:
                nn.init.normal_(self.sdn.weight, std=0.02 / np.sqrt(2 * cfg["num_hidden_layers"]))
            else:
                nn.init.zeros_(self.sdn.weight)
                self.sdn.weight.requires_grad_(False)
                self.sgu.weight.requires_grad_(False)

        def forward(self, h_in, cos, sin, mask_causal, slots_forzados=None, extra_slot=None,
                    sep_pos=None, es_ultima=False, dropout_extra=0.0):
            B, T, D = h_in.shape
            x = self.n1(h_in)
            qkv = self.qkv(x)
            q = qkv[..., :self.h * self.dh].view(B, T, self.h, self.dh)
            k = qkv[..., self.h * self.dh:(self.h + self.hkv) * self.dh].view(B, T, self.hkv, self.dh)
            v = qkv[..., (self.h + self.hkv) * self.dh:].view(B, T, self.hkv, self.dh)
            q = aplica_rope(q, cos, sin).transpose(1, 2)
            k = aplica_rope(k, cos, sin).transpose(1, 2)
            v = v.transpose(1, 2)
            rep = self.h // self.hkv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_causal, is_causal=False)
            h_mid = h_in + self.drop_attn(self.o(a.transpose(1, 2).reshape(B, T, self.h * self.dh)))

            xm = self.n2(h_mid)
            r_all = F.linear(xm, self.router)
            r_lg, sg = r_all[..., :self.num_slots], r_all[..., self.num_slots]

            if slots_forzados is not None:
                slot_sel = slots_forzados[:, None].expand(B, T)
            else:
                slot_sel = r_lg.argmax(dim=-1)

            if sep_pos is not None:
                pos = torch.arange(T, device=h_in.device)[None, :]
                activo_mask = (pos >= sep_pos[:, None]) if es_ultima else (pos > sep_pos[:, None])
            else:
                activo_mask = None

            out_flat = torch.zeros(B * T, D, device=xm.device, dtype=xm.dtype)
            xm_flat = xm.reshape(-1, D)
            sel_flat = slot_sel.reshape(-1)
            act_flat = activo_mask.reshape(-1) if activo_mask is not None else None
            # Evaluar cada slot físico presente en el lote (agrupado por slot).
            for s_id, phys in slot_a_fisico.items():
                ms = (sel_flat == s_id) if act_flat is None else (act_flat & (sel_flat == s_id))
                idx = ms.nonzero(as_tuple=False).squeeze(1)
                if idx.numel() > 0:
                    xf = xm_flat.index_select(0, idx)
                    gu = F.linear(xf, self.gu[phys])
                    out_s = self.drop_mlp(F.linear(F.silu(gu[:, :self.fe]) * gu[:, self.fe:], self.dn[phys]))
                    out_flat = out_flat.index_add(0, idx, out_s.to(out_flat.dtype))
            # Evaluar el slot virtual que se está materializando (si existe en el lote).
            if extra_slot is not None:
                s_new, g_w, u_w, d_w = extra_slot
                ms = (sel_flat == s_new) if act_flat is None else (act_flat & (sel_flat == s_new))
                idx = ms.nonzero(as_tuple=False).squeeze(1)
                if idx.numel() > 0:
                    xf = xm_flat.index_select(0, idx)
                    h_e = F.silu(F.linear(xf, g_w)) * F.linear(xf, u_w)
                    out_s = F.linear(h_e, d_w)
                    if dropout_extra > 0.0:
                        out_s = F.dropout(out_s, p=float(dropout_extra), training=True)
                    else:
                        out_s = self.drop_mlp(out_s)
                    out_flat = out_flat.index_add(0, idx, out_s.to(out_flat.dtype))

            out = out_flat.view(B, T, D)
            sgu = self.sgu(xm)
            hs = F.silu(sgu[..., :self.fe]) * sgu[..., self.fe:]
            out = out + self.drop_mlp(torch.sigmoid(sg)[..., None] * self.sdn(hs))
            return h_mid + out, r_lg

    class RedLote(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["dim"]
            v = cfg["vocab_size"]
            dh = cfg["head_dim"]
            theta = float(cfg.get("rope_theta", 10000.0))
            max_pos = int(cfg.get("max_position_embeddings", 256))
            self.embed = nn.Embedding(v, d)
            nn.init.normal_(self.embed.weight, std=0.05)
            self.drop_emb = nn.Dropout(drop_p)
            self.layers = nn.ModuleList([BloqueLote() for _ in range(cfg["num_hidden_layers"])])
            self.final_norm = RMSNorm(d, float(cfg.get("rms_norm_eps", 1e-6)))
            self.lm_head = nn.Linear(d, v, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
            inv = 1.0 / (theta ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
            f = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv[None, :]
            self.register_buffer("cos", torch.cos(f), persistent=False)
            self.register_buffer("sin", torch.sin(f), persistent=False)

        def forward(self, ids, slots_forzados=None, extras=None, sep_pos=None, dropout_extra=0.0):
            B, T = ids.shape
            mask = torch.tril(torch.ones((T, T), device=ids.device, dtype=torch.bool))
            h = self.drop_emb(self.embed(ids))
            r_list = []
            nl = len(self.layers)
            for i, capa in enumerate(self.layers):
                ex_i = extras[i] if extras is not None else None
                h, r_lg = capa(h, self.cos, self.sin, mask, slots_forzados=slots_forzados,
                               extra_slot=ex_i, sep_pos=sep_pos, es_ultima=(i == nl - 1),
                               dropout_extra=dropout_extra)
                r_list.append(r_lg)
            return self.lm_head(self.final_norm(h)), r_list

    return RedLote()


def _prepara_lote_ejemplos(ejemplos, tok, max_pos):
    filas = []
    for ej in ejemplos:
        p_ids = tok.encode(ej["prompt"], con_bos=False, con_eos=False) + [tok.sep_token_id]
        t_ids = tok.encode(ej["objetivo"], con_bos=False, con_eos=True)
        sep_pos = len(p_ids) - 1
        seq = p_ids + t_ids
        if len(seq) > max_pos:
            seq = seq[:max_pos]
            if sep_pos >= len(seq) - 1:
                continue
        filas.append((seq[:-1], seq[1:], sep_pos, int(ej["slot"])))
    return filas


def _empaqueta_lote(torch, sub, pad_id, dev):
    T = max(len(x) for x, _, _, _ in sub)
    B = len(sub)
    ids = torch.full((B, T), pad_id, dtype=torch.long, device=dev)
    tgt = torch.full((B, T), -100, dtype=torch.long, device=dev)
    sep_pos = torch.zeros(B, dtype=torch.long, device=dev)
    r_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
    slots = torch.zeros(B, dtype=torch.long, device=dev)
    for b, (x, y, sp, sl) in enumerate(sub):
        n = len(x)
        ids[b, :n] = torch.tensor(x, dtype=torch.long, device=dev)
        # Solo supervisar los tokens de respuesta (a partir de sep_pos).
        tgt[b, sp:n] = torch.tensor(y[sp:], dtype=torch.long, device=dev)
        sep_pos[b] = sp
        r_mask[b, sp:n] = True
        slots[b] = sl
    return ids, tgt, sep_pos, r_mask, slots


def entrenar_abierto(ejemplos, salida_dir, tok, preset="gsm", num_slots=5,
                     expertos_iniciales=(0, 1), nombres_slots=None, cfg_extra=None,
                     epocas=25, lote=32, lr=3e-3, peso_router=2.0, semilla=42,
                     dispositivo="auto", con_compartido=True, enrutado_en_sep=False,
                     dropout=0.0, balancear_router=False, log=print):
    """Entrena un MiniMoE con slots virtuales: solo materializa `expertos_iniciales`.

    El router aprende a activar todos los slots `0..num_slots-1` (incluidos los virtuales),
    mientras que los expertos aún no materializados no reciben pérdida LM hasta crearse.
    Si `enrutado_en_sep=True`, el router decide una sola vez en `<sep>` (última capa) y
    bloquea ese slot para toda la respuesta, evitando deriva entre tokens y regresiones.
    """
    import torch
    import torch.nn.functional as F

    if preset not in PRESETS:
        raise ValueError(f"preset desconocido: {preset!r}")
    activos = sorted(int(x) for x in expertos_iniciales)
    if not activos:
        raise ValueError("indica al menos un experto inicial")
    cfg = dict(PRESETS[preset])
    if cfg_extra:
        cfg.update(cfg_extra)
    cfg.update(
        vocab_size=tok.vocab_size,
        num_slots=int(num_slots),
        expertos_activos=activos,
        num_experts=len(activos),
        nombres_slots={str(k): v for k, v in (nombres_slots or {}).items()},
        enrutado_en_sep=bool(enrutado_en_sep),
        sep_token_id=int(tok.sep_token_id),
    )
    valida_config(cfg)
    filas = _prepara_lote_ejemplos(ejemplos, tok, cfg["max_position_embeddings"])
    if not filas:
        raise ValueError("no hay ejemplos válidos")

    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    dev = _elige_dispositivo(torch, dispositivo)
    red = _construye_torch_lote(cfg, con_compartido=con_compartido, dropout=dropout).to(dev)
    red.train()
    params = [p for p in red.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    n_pasos = max(1, epocas * ((len(filas) + lote - 1) // lote))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_pasos, eta_min=lr * 0.1)
    activos_set = set(activos)
    peso_clases = None
    if balancear_router:
        counts = np.bincount([sl for _, _, _, sl in filas], minlength=int(num_slots)).astype(np.float32)
        present = counts > 0
        if present.any():
            w_cls = np.ones(int(num_slots), dtype=np.float32)
            w_cls[present] = np.clip(counts[present].mean() / counts[present], 0.25, 4.0)
            peso_clases = torch.tensor(w_cls, dtype=torch.float32, device=dev)

    t0 = time.perf_counter()
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(filas))
        ep_lm = ep_r = 0.0
        n_b = r_ok = r_tot = 0
        for s in range(0, len(orden), lote):
            sub = [filas[int(idx)] for idx in orden[s:s + lote]]
            ids, tgt, sep_pos, r_mask, slots = _empaqueta_lote(torch, sub, tok.pad_token_id, dev)
            es_mat = torch.tensor([sl in activos_set for _, _, _, sl in sub], dtype=torch.bool, device=dev)
            opt.zero_grad(set_to_none=True)
            logits, r_list = red(ids, slots_forzados=slots, sep_pos=(sep_pos if enrutado_en_sep else None))

            # Pérdida LM solo en ejemplos cuyo slot está materializado.
            if es_mat.any():
                lm_l = F.cross_entropy(logits[es_mat].reshape(-1, cfg["vocab_size"]),
                                       tgt[es_mat].reshape(-1), ignore_index=-100)
                ep_lm += float(lm_l.detach())
            else:
                lm_l = torch.tensor(0.0, device=dev)

            b_idx = torch.arange(len(sub), device=dev)
            if enrutado_en_sep:
                # Supervisión simétrica SOLO en la última capa en <sep> para todos los slots.
                r_sep = r_list[-1][b_idx, sep_pos]
                r_l = F.cross_entropy(r_sep, slots, weight=peso_clases)
                r_ok += int((r_sep.detach().argmax(-1) == slots).sum())
                r_tot += len(sub)
            else:
                # Pérdida de router en <sep> para TODOS los slots (incluidos virtuales) y en
                # toda la respuesta para los materializados.
                r_l = torch.tensor(0.0, device=dev)
                for rl in r_list:
                    r_sep = rl[b_idx, sep_pos]
                    r_l = r_l + F.cross_entropy(r_sep, slots, weight=peso_clases) / len(r_list)
                    r_ok += int((r_sep.detach().argmax(-1) == slots).sum())
                    r_tot += len(sub)
                    if es_mat.any():
                        rm = r_mask & es_mat[:, None]
                        t_exp = slots[:, None].expand_as(rm)[rm]
                        r_l = r_l + 0.5 * F.cross_entropy(rl[rm], t_exp) / len(r_list)
            loss = lm_l + peso_router * r_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_r += float(r_l.detach())
            n_b += 1
        if log and (ep == 1 or ep % 5 == 0 or ep == epocas):
            log(f"[entrenar-abierto] epoca {ep:2d}/{epocas} lm={ep_lm / max(n_b, 1):.4f} "
                f"router={ep_r / max(n_b, 1):.4f} r_sep_acc={r_ok / max(r_tot, 1):.3f} ({time.perf_counter() - t0:.1f}s)")

    registro = [{"experto": int(ej["slot"]), "prompt": ej["prompt"], "objetivo": ej["objetivo"]} for ej in ejemplos]
    metricas = {
        "dispositivo": str(dev),
        "epocas": epocas,
        "lm_loss": ep_lm / max(n_b, 1),
        "router_loss": ep_r / max(n_b, 1),
        "router_sep_acc": r_ok / max(r_tot, 1),
        "segundos": round(time.perf_counter() - t0, 2),
        "con_compartido": bool(con_compartido),
        "enrutado_en_sep": bool(enrutado_en_sep),
        "dropout": float(dropout),
        "balancear_router": bool(balancear_router),
    }
    cfg_out = guarda_modelo(red, cfg, salida_dir, registro, metricas=metricas, dispositivo=str(dev))
    if isinstance(tok, VocabTokenizer):
        tok.guarda(Path(salida_dir) / "vocab.json")
    return cfg_out, metricas


def _carga_lote_en_torch(modelo_dir, dev):
    import torch

    d = Path(modelo_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    red = _construye_torch_lote(cfg, con_compartido=True)

    def q4f_np(nombre):
        b = str(d / nombre)
        return dequant_q4f(Q4F(qs=np.load(b + ".qs.npy"), sc=np.load(b + ".sc.npy"), zp=np.load(b + ".zp.npy")))

    with torch.no_grad():
        red.embed.weight.copy_(torch.from_numpy(bf16_to_f32(np.load(d / "embed_tokens.bf16.npy"))))
        red.final_norm.weight.copy_(torch.from_numpy(np.load(d / "final_norm.f32.npy").astype(np.float32)))
        red.lm_head.weight.copy_(torch.from_numpy(q4f_np("lm_head")))
        for i in range(cfg["num_hidden_layers"]):
            p = f"layers.{i}."
            capa = red.layers[i]
            capa.n1.weight.copy_(torch.from_numpy(np.load(d / (p + "n1.f32.npy")).astype(np.float32)))
            capa.n2.weight.copy_(torch.from_numpy(np.load(d / (p + "n2.f32.npy")).astype(np.float32)))
            capa.qkv.weight.copy_(torch.from_numpy(q4f_np(p + "qkv")))
            capa.o.weight.copy_(torch.from_numpy(q4f_np(p + "o")))
            capa.router.copy_(torch.from_numpy(bf16_to_f32(np.load(d / (p + "router.bf16.npy")))))
            capa.gu.copy_(torch.from_numpy(q4f_np(p + "gu").reshape(cfg["num_experts"], 2 * cfg["moe_intermediate_size"], cfg["dim"])))
            capa.dn.copy_(torch.from_numpy(q4f_np(p + "dn").reshape(cfg["num_experts"], cfg["dim"], cfg["moe_intermediate_size"])))
            capa.sgu.weight.copy_(torch.from_numpy(q4f_np(p + "sgu")))
            capa.sdn.weight.copy_(torch.from_numpy(q4f_np(p + "sdn")))

    for param in red.parameters():
        param.requires_grad_(False)
    red.to(dev)
    red.eval()
    return red, cfg


def materializa_experto(modelo_dir, slot_id, ejemplos_slot, salida_dir=None, guardar_parche=None,
                        epocas=35, lote=32, lr=3e-3, semilla=123, dispositivo="auto",
                        dropout=0.0, log=print):
    """Materializa un slot virtual congelando el router y todos los expertos existentes."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from parche import Parche, exportar

    slot_id = int(slot_id)
    if not salida_dir and not guardar_parche:
        raise ValueError("indica salida_dir y/o guardar_parche")
    src = Path(modelo_dir).resolve()
    if salida_dir and Path(salida_dir).exists():
        raise FileExistsError(f"el directorio de salida ya existe: {salida_dir}")
    if guardar_parche and Path(guardar_parche).exists():
        raise FileExistsError(f"el parche ya existe: {guardar_parche}")

    tok = carga_tokenizador_moe(src)
    dev = _elige_dispositivo(torch, dispositivo)
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    red, cfg = _carga_lote_en_torch(src, dev)
    activos = [int(x) for x in cfg.get("expertos_activos", list(range(cfg["num_experts"])))]
    num_slots = int(cfg.get("num_slots", cfg["num_experts"]))
    if slot_id in activos or not 0 <= slot_id < num_slots:
        raise ValueError(f"slot {slot_id} no es virtual (activos={activos}, num_slots={num_slots})")

    filas = _prepara_lote_ejemplos(ejemplos_slot, tok, cfg["max_position_embeddings"])
    if not filas:
        raise ValueError(f"no hay ejemplos de entrenamiento para el slot {slot_id}")

    nl, dim, fe = cfg["num_hidden_layers"], cfg["dim"], cfg["moe_intermediate_size"]
    gates = nn.ParameterList([nn.Parameter(torch.randn(fe, dim, device=dev) * 0.02) for _ in range(nl)])
    ups = nn.ParameterList([nn.Parameter(torch.randn(fe, dim, device=dev) * 0.02) for _ in range(nl)])
    downs = nn.ParameterList([nn.Parameter(torch.randn(dim, fe, device=dev) * 1e-3) for _ in range(nl)])
    params = list(gates) + list(ups) + list(downs)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    n_pasos = max(1, epocas * ((len(filas) + lote - 1) // lote))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_pasos, eta_min=lr * 0.1)

    enrutado_en_sep = bool(cfg.get("enrutado_en_sep", False))
    t0 = time.perf_counter()
    lm_final = 0.0
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(filas))
        ep_lm = 0.0
        n_b = 0
        for s in range(0, len(orden), lote):
            sub = [filas[int(idx)] for idx in orden[s:s + lote]]
            ids, tgt, sep_pos, _, _ = _empaqueta_lote(torch, sub, tok.pad_token_id, dev)
            slots_f = torch.full((len(sub),), slot_id, dtype=torch.long, device=dev)
            extras = [(slot_id, gates[i], ups[i], downs[i]) for i in range(nl)]
            opt.zero_grad(set_to_none=True)
            logits, _ = red(ids, slots_forzados=slots_f, extras=extras,
                            sep_pos=(sep_pos if enrutado_en_sep else None), dropout_extra=dropout)
            loss = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), tgt.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_lm += float(loss.detach())
            n_b += 1
        lm_final = ep_lm / max(n_b, 1)
        if log and (ep == 1 or ep % 5 == 0 or ep == epocas):
            log(f"[materializa slot={slot_id}] epoca {ep:2d}/{epocas} lm={lm_final:.4f} ({time.perf_counter() - t0:.1f}s)")

    p = Parche(meta={"origen": "materializa_experto", "slot": slot_id,
                     "descripcion": f"Materializa slot virtual {slot_id} ({len(filas)} ejemplos)"})
    for i in range(nl):
        p.añade_experto_slot(i, slot_id,
                             gates[i].detach().cpu().float().numpy(),
                             ups[i].detach().cpu().float().numpy(),
                             downs[i].detach().cpu().float().numpy())
    if guardar_parche:
        p.guarda(guardar_parche)
    if salida_dir:
        exportar(src, p, salida_dir)
    return {
        "slot_id": slot_id,
        "ejemplos": len(filas),
        "epocas": epocas,
        "lm_loss": lm_final,
        "segundos": round(time.perf_counter() - t0, 2),
    }


def materializa_subconjunto(modelo_dir, slots_ids, ejemplos_por_slot, guardar_parches_dir,
                            salida_dir=None, epocas=35, lote=32, lr=3e-3, semilla=123,
                            dispositivo="auto", dropout=0.15, log=print):
    """Materializa un subconjunto de slots virtuales como parches `.npz` independientes.

    No duplica el modelo base por cada slot; si se indica `salida_dir`, combina los parches
    y exporta un único directorio ampliado al final.
    """
    from parche import combina_parches, exportar

    slots = [int(s) for s in slots_ids]
    if not slots:
        raise ValueError("indica al menos un slot en slots_ids")
    pdir = Path(guardar_parches_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    if salida_dir and Path(salida_dir).exists():
        raise FileExistsError(f"el directorio de salida ya existe: {salida_dir}")

    parches = {}
    resultados = []
    for idx, s in enumerate(slots):
        ejs = ejemplos_por_slot.get(s) or ejemplos_por_slot.get(str(s)) or []
        if not ejs:
            raise ValueError(f"no hay ejemplos para el slot {s}")
        p_path = pdir / f"parche_slot_{s}.npz"
        if p_path.exists():
            raise FileExistsError(f"el parche ya existe: {p_path}")
        info = materializa_experto(
            modelo_dir, s, ejs, salida_dir=None, guardar_parche=p_path,
            epocas=epocas, lote=lote, lr=lr, semilla=semilla + idx,
            dispositivo=dispositivo, dropout=dropout, log=log,
        )
        parches[str(s)] = str(p_path)
        resultados.append(info)

    if salida_dir:
        total = combina_parches([parches[str(s)] for s in slots])
        exportar(modelo_dir, total, salida_dir)

    return {
        "slots": slots,
        "parches": parches,
        "resultados": resultados,
        "salida_dir": str(salida_dir) if salida_dir else None,
    }


def _verifica_modelo(modelo_dir, gemv_lib, decode_lib):
    from intervencion import expertos

    ent = json.loads(Path(modelo_dir, "entrenamiento.json").read_text(encoding="utf-8"))
    tok = ByteTokenizer()
    m = MiniMoE(modelo_dir, gemv_lib, decode_lib)
    eventos = []
    expertos(m, observa=lambda i, sel, ids, w: eventos.append((i, int(ids[0]))))
    for reg in ent["frases"]:
        txt = reg["texto"]
        exp_id = int(reg["experto"])
        pref = txt[:max(1, len(txt) // 3)]
        eventos.clear()
        gen, _ = genera(m, tok, pref, max_tokens=len(txt.encode("utf-8")) + 8)
        ok_r = sum(1 for _, e in eventos if e == exp_id)
        print(f"[verifica] experto={exp_id} ruta={ok_r}/{len(eventos)} pref={pref!r} -> {gen!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="orden", required=True)

    en = sub.add_parser("entrenar", help="crea y entrena un MiniMoE desde cero")
    en.add_argument("--salida", required=True)
    en.add_argument("--tamano", choices=tuple(PRESETS), default="0.2b")
    en.add_argument("--frase", action="append", help="frase de entrenamiento (repetible; por defecto 2 frases)")
    en.add_argument("--dim", type=int)
    en.add_argument("--capas", type=int)
    en.add_argument("--fe", type=int)
    en.add_argument("--expertos", type=int)
    en.add_argument("--topk", type=int)
    en.add_argument("--pasos", type=int, default=120)
    en.add_argument("--lr", type=float, default=1e-3)
    en.add_argument("--dispositivo", default="auto")
    en.add_argument("--semilla", type=int, default=42)
    en.add_argument("--con-compartido", action="store_true")
    en.add_argument("--adam-fusionado", action="store_true",
                    help="usa AdamW fusionado de PyTorch en dispositivos compatibles (puede variar el redondeo)")
    en.add_argument("--gemv", default=f"build/libllm_gemv{EXT}")
    en.add_argument("--decode", default=f"build/libllm_decode{EXT}")
    en.add_argument("--sin-verificar", action="store_true")

    ag = sub.add_parser("agrega-experto", help="entrena y añade un experto nuevo congelando los existentes")
    ag.add_argument("--modelo", required=True)
    ag.add_argument("--frase", required=True)
    ag.add_argument("--salida")
    ag.add_argument("--guardar-expertos")
    ag.add_argument("--guardar-parche", help="guarda todas las capas del experto nuevo en un solo parche .npz")
    ag.add_argument("--pasos", type=int, default=120)
    ag.add_argument("--lr", type=float, default=2e-3)
    ag.add_argument("--dispositivo", default="auto")
    ag.add_argument("--semilla", type=int, default=123)
    ag.add_argument("--gemv", default=f"build/libllm_gemv{EXT}")
    ag.add_argument("--decode", default=f"build/libllm_decode{EXT}")
    ag.add_argument("--sin-verificar", action="store_true")

    ge = sub.add_parser("genera", help="genera texto con un MiniMoE y permite intervenir expertos")
    ge.add_argument("--modelo", required=True)
    ge.add_argument("prompt")
    ge.add_argument("--tokens", type=int, default=64)
    ge.add_argument("--gemv", default=f"build/libllm_gemv{EXT}")
    ge.add_argument("--decode", default=f"build/libllm_decode{EXT}")
    ge.add_argument("--ver-expertos", action="store_true")
    ge.add_argument("--experto", action="append", default=[])
    ge.add_argument("--experto-dir", action="append", default=[])
    ge.add_argument("--parche", action="append", default=[], help="aplica uno o varios parches universales .npz")
    ge.add_argument("--edicion-lib", default=f"build/libllm_edicion{EXT}")
    ge.add_argument("--activacion", action="append", default=[])
    ge.add_argument("--activacion-todas", action="append", default=[], metavar="ID:silu|relu|tanh")
    ge.add_argument("--redirige", action="append", default=[])
    ge.add_argument("--redirige-todas", action="append", default=[], metavar="ORIGEN:DESTINO")
    ge.add_argument("--comparar", action="store_true")

    inf = sub.add_parser("info", help="muestra configuración, parámetros y frases de entrenamiento")
    inf.add_argument("--modelo", required=True)

    a = ap.parse_args(argv)
    if a.orden == "entrenar":
        frases = a.frase or list(FRASES_DEFECTO)
        extra = {}
        for arg, clave in ((a.dim, "dim"), (a.capas, "num_hidden_layers"), (a.fe, "moe_intermediate_size"),
                           (a.expertos, "num_experts"), (a.topk, "num_experts_per_tok")):
            if arg is not None:
                extra[clave] = arg
        cfg, met = entrenar_desde_cero(
            frases, a.salida, preset=a.tamano, cfg_extra=extra or None,
            pasos=a.pasos, lr=a.lr, semilla=a.semilla, dispositivo=a.dispositivo,
            con_compartido=a.con_compartido, adam_fusionado=a.adam_fusionado,
        )
        print(json.dumps({"config": cfg, "metricas": met}, ensure_ascii=False, indent=2))
        if not a.sin_verificar:
            _verifica_modelo(a.salida, a.gemv, a.decode)
    elif a.orden == "agrega-experto":
        info = agrega_experto(
            a.modelo, a.frase, salida_dir=a.salida, guardar_expertos=a.guardar_expertos,
            guardar_parche=a.guardar_parche, pasos=a.pasos, lr=a.lr, semilla=a.semilla,
            dispositivo=a.dispositivo,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if a.salida and not a.sin_verificar:
            _verifica_modelo(a.salida, a.gemv, a.decode)
    elif a.orden == "genera":
        from intervencion import expertos

        tok = carga_tokenizador_moe(a.modelo)
        m = MiniMoE(a.modelo, a.gemv, a.decode)
        if a.comparar:
            base_txt, _ = genera(m, tok, a.prompt, max_tokens=a.tokens)
            print(f"[base] {base_txt}")
            m.reinicia()

        archivos = list(a.experto)
        for d in a.experto_dir:
            archivos.extend(carga_expertos_dir(d))
        cambios = list(a.activacion)
        for spec in a.activacion_todas:
            eid, act = spec.split(":", 1)
            cambios.extend(f"{i}:{eid}:{act}" for i in range(m.nl))
        destinos = list(a.redirige)
        for spec in a.redirige_todas:
            orig, dest = spec.split(":", 1)
            destinos.extend(f"{i}:{orig}:{dest}" for i in range(m.nl))

        obs = None
        if a.ver_expertos:
            def obs(i, sel, ids, w):
                print(f"[expertos] capa={i} selección={sel.tolist()} destino={ids.tolist()} "
                      f"pesos={[round(float(x), 4) for x in w]}", file=sys.stderr)
        if a.parche:
            from intervencion import carga_mlp
            from parche import aplica_parche, combina_parches
            total = combina_parches(a.parche)
            for ruta in archivos:
                capa, gate, up, down, router = carga_mlp(ruta, m.dim)
                if router is None:
                    raise ValueError(f"{ruta}: el experto necesita router")
                total.añade_experto(capa, gate, up, down, router)
            for spec in cambios:
                c, eid, act = spec.split(":")
                total.pon_activacion(int(c), int(eid), act)
            for spec in destinos:
                c, orig, dest = map(int, spec.split(":"))
                total.pon_redireccion(c, orig, dest)
            aplica_parche(m, total, lib=a.edicion_lib, observa_expertos=obs)
            print("[parche] " + "; ".join(total.resumen().splitlines()), file=sys.stderr)
        elif archivos or cambios or destinos or obs:
            expertos(m, archivos=archivos, cambios=cambios, destinos=destinos, observa=obs)
        txt, _ = genera(m, tok, a.prompt, max_tokens=a.tokens)
        print(txt)
    elif a.orden == "info":
        d = Path(a.modelo)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        ent = json.loads((d / "entrenamiento.json").read_text(encoding="utf-8"))
        print(json.dumps({"config": cfg, "entrenamiento": ent}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
