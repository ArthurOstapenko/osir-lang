"""Etapa contigua de un Transformer local. No se construye una réplica para cortarla."""
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch
import numpy as np
from torch.utils.checkpoint import checkpoint
from lotes import cortes
from torch import nn
from torch.nn import functional as F



class Pesos:
    def __init__(self, ruta, eq=None):
        indice = ruta/"model.safetensors.index.json"
        if indice.exists():
            self.archivos = json.loads(indice.read_text())["weight_map"]
        else:
            with safe_open(ruta/"model.safetensors", framework="pt") as f:
                self.archivos = dict.fromkeys(f.keys(), "model.safetensors")
        self.ruta = ruta.resolve()
        h = sha256()
        h.update(json.dumps(self.archivos, sort_keys=True).encode())
        archivos = []
        for nombre in ["config.json", "tokenizer.json", *sorted(set(self.archivos.values()))]:
            archivo = (self.ruta/nombre).resolve()
            if not archivo.is_relative_to(self.ruta):
                raise ValueError("archivo fuera del modelo")
            archivos.append(archivo)
        if eq is not None:
            self.verifica_compartido(eq, archivos, h)
        else:
            for archivo in archivos:
                with archivo.open("rb") as f:
                    while bloque := f.read(1 << 20):
                        h.update(bloque)
        self.huella = h.hexdigest()

    def verifica_compartido(self, eq, archivos, h):
        # Solo con almacenamiento común e inmutable. El orden no depende de WORLD_SIZE.
        trozo = 64 << 20
        largos = [p.stat().st_size for p in archivos]
        h.update(b"fragmentos/1")
        h.update(json.dumps(largos).encode())
        eq.acuerdo(h.digest())
        total = sum((n+trozo-1)//trozo for n in largos)
        firmas = np.zeros(((total+eq.n-1)//eq.n, 32), np.uint8)
        j = 0
        for p, largo in zip(archivos, largos):
            with p.open("rb") as f:
                for pos in range(0, largo, trozo):
                    if j % eq.n == eq.yo:
                        f.seek(pos)
                        parcial = sha256()
                        resto = min(trozo, largo-pos)
                        while resto:
                            x = f.read(min(resto, 1 << 20))
                            if not x:
                                raise ValueError("archivo de pesos truncado")
                            parcial.update(x)
                            resto -= len(x)
                        firmas[j//eq.n] = np.frombuffer(parcial.digest(), np.uint8)
                    j += 1
        todas = eq.todos(firmas)
        for j in range(total):
            h.update(todas[j % eq.n, j//eq.n])

    def tensor(self, nombre):
        with safe_open(self.ruta/self.archivos[nombre], framework="pt") as f:
            return f.get_tensor(nombre).float()


class Adaptada(nn.Module):
    def __init__(self, base, rango):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rango, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rango))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


def configuracion(ruta):
    tipo = json.loads((ruta/"config.json").read_text())["model_type"]
    if tipo == "llama":
        from transformers.models.llama import modeling_llama as m
        clases = m.LlamaConfig, m.LlamaDecoderLayer, m.LlamaRotaryEmbedding, m.LlamaRMSNorm
    elif tipo == "qwen2":
        from transformers.models.qwen2 import modeling_qwen2 as m
        clases = m.Qwen2Config, m.Qwen2DecoderLayer, m.Qwen2RotaryEmbedding, m.Qwen2RMSNorm
    else:
        raise ValueError("se necesita Llama o Qwen2 en Safetensors")
    config = clases[0].from_pretrained(ruta, local_files_only=True)
    config._attn_implementation = "eager"
    if getattr(config, "use_sliding_window", False) or "sliding_attention" in (getattr(config, "layer_types", None) or []):
        raise ValueError("no se admite atención de ventana deslizante")
    return config, *clases[1:]


class Etapa:
    def __init__(self, a, puesto, n, dispositivo, eq=None):
        self.device = torch.device(dispositivo)
        c, Bloque, Rotatoria, Norma = configuracion(a.modelo)
        self.sdpa = a.sdpa
        self.recomputar = a.recomputar
        self.individual = a.cache_individual
        self.aciertos = 0
        if self.sdpa:
            c._attn_implementation = "sdpa"
        self.config = c
        total = c.num_hidden_layers
        if n > total or not all(0 <= i < total for i in a.capas):
            raise ValueError("revisa las capas o el número de etapas")
        self.inicio, self.fin = total*puesto//n, total*(puesto+1)//n
        if a.por_capas and a.capacidades:
            limites = cortes(total, a.capacidades)
            self.inicio, self.fin = limites[puesto:puesto+2]
        self.primera, self.ultima = puesto == 0, puesto == n-1
        self.corte = min(a.capas)
        self.cache = OrderedDict()
        self.capacidad = self.disponible = a.cache_mib*2**20
        pesos = Pesos(a.modelo, eq if a.modelo_compartido else None)
        self.huella = pesos.huella
        if self.primera:
            self.embedding = pesos.tensor("model.embed_tokens.weight").to(self.device)
        if self.ultima:
            self.norma = Norma(c.hidden_size, eps=c.rms_norm_eps)
            self.norma.load_state_dict({"weight": pesos.tensor("model.norm.weight")})
            self.norma.requires_grad_(False).to(self.device)
            if c.tie_word_embeddings and self.primera:
                self.salida = self.embedding
            else:
                nombre = "model.embed_tokens.weight" if c.tie_word_embeddings else "lm_head.weight"
                self.salida = pesos.tensor(nombre).to(self.device)
        self.rotatoria = Rotatoria(c).to(self.device)
        self.bloques, self.factores = {}, {}
        for i in range(self.inicio, self.fin):
            with torch.device("meta"):
                bloque = Bloque(c, i)
            prefijo = f"model.layers.{i}."
            estado = {k: pesos.tensor(prefijo+k) for k in bloque.state_dict()}
            bloque.load_state_dict(estado, assign=True)
            del estado
            bloque.requires_grad_(False).eval()
            bloque.to(self.device)
            if i in a.capas:
                for proy in a.proyecciones:
                    ruta = ("mlp." if proy in ("down_proj", "up_proj", "gate_proj") else "self_attn.")+proy
                    modulo = Adaptada(bloque.get_submodule(ruta), a.rango).to(self.device)
                    bloque.set_submodule(ruta, modulo)
                    nombre = "base_model.model."+prefijo+ruta+".lora_"
                    self.factores[nombre+"A.weight"] = modulo.a
                    self.factores[nombre+"B.weight"] = modulo.b
            self.bloques[i] = bloque

    @torch.no_grad()
    def reinicia(self, semilla):
        for nombre, p in self.factores.items():
            p.grad = None
            if nombre.endswith("A.weight"):
                seed = int(sha256(f"{semilla}/{nombre}".encode()).hexdigest()[:16], 16)
                x = torch.empty(p.shape)
                nn.init.kaiming_uniform_(x, a=5**.5, generator=torch.Generator().manual_seed(seed))
                p.copy_(x)
            else:
                p.zero_()

    def memoriza(self, clave, x):
        tam = x.numel()*x.element_size()
        if tam > self.capacidad:
            return
        while tam > self.disponible:
            _, anterior = self.cache.popitem(last=False)
            self.disponible += anterior.numel()*anterior.element_size()
        self.cache[clave] = x.detach()
        self.disponible -= tam

    def tramo(self, x, inicio, fin):
        if inicio >= fin:
            return x
        largo = x.shape[1]
        pos = torch.arange(largo, device=self.device)[None]
        # Sin máscara explícita SDPA usa atención causal. Ningún objetivo mira a la derecha.
        mascara = None if self.sdpa else torch.full(
            (largo, largo), -torch.inf, device=self.device).triu(1)[None, None]
        rot = self.rotatoria(x, pos)
        for i in range(inicio, fin):
            bloque = self.bloques[i]
            args = dict(attention_mask=mascara, position_ids=pos, position_embeddings=rot, use_cache=False)
            if self.recomputar and torch.is_grad_enabled() and i >= self.corte:
                x = checkpoint(bloque, x, use_reentrant=False, **args)
            else:
                x = bloque(x, **args)
        return x

    @torch.no_grad()
    def prefijo(self, entradas, fin, guardar):
        clave = tuple(map(tuple, entradas))
        if guardar and clave in self.cache:
            self.cache.move_to_end(clave)
            self.aciertos += len(entradas)
            return self.cache[clave]
        largo = max(map(len, entradas))
        ids = torch.tensor([t+[0]*(largo-len(t)) for t in entradas], device=self.device)
        x = self.tramo(F.embedding(ids, self.embedding), 0, fin)
        if guardar:
            self.memoriza(clave, x)
        return x

    def adelante(self, entradas, x=None, guardar=True):
        inicio = self.inicio
        if self.primera:
            inicio = min(self.corte, self.fin)
            guardar = guardar and inicio > 0 and self.capacidad > 0
            if self.individual and guardar:
                # En un fallo de caché también calcular sin relleno para que una
                # expulsión o reanudación no altere la forma del prefijo.
                xs = [self.prefijo([ids], inicio, True)[0] for ids in entradas]
                x = nn.utils.rnn.pad_sequence(xs, batch_first=True)
            else:
                x = self.prefijo(entradas, inicio, guardar)
        return self.tramo(x, inicio, self.fin)

    def logits(self, x, muestras):
        seleccion = torch.cat([x[i, len(ids)-1:len(ids)-1+max(1, len(meta))]
                               for i, (ids, meta) in enumerate(muestras)])
        return F.linear(self.norma(seleccion), self.salida)
