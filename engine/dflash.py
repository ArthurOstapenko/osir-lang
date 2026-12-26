"""Borradores DFlash y DFlash-2 con los núcleos de OSIR.

Un borrador propone de una vez los k tokens que siguen al último (`propone`) y el modelo
completo los comprueba en una pasada (engine/especula.py). DFlash no los genera de uno en
uno: recibe el último token y k huecos, y rellena todos los huecos a la vez. Lo que sabe
del texto son los estados intermedios del modelo completo, que `observa` convierte en una
caché de claves y valores.

    B = DFlash(dir, m.g, m.embebe, m.cabeza)    # m: Glimmer o Qwen35
    texto, medidas = especula(m, B, ids, 200)

Lee los `DFlash2DraftModel` y `DFlashDraftModel` publicados: bf16 y el INT4 de Meta, que es
el formato de Muse Glimmer 1.5 INT4 (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, 1,75
GB). NVFP4 no. La cuenta sigue a z-lab/dflash (dflash/model.py):

- contexto = RMSNorm(fc(estados de `target_layer_ids`, uno detrás de otro));
- capas de Qwen3 (QK-Norm con peso, RoPE, SwiGLU) en las que las claves son las del contexto
  y las del propio bloque, sin máscara causal y con ventana;
- DFlash-2 añade a la entrada y a la salida de la atención y del MLP una convolución causal
  dentro del bloque, con un núcleo fijo por columna y otro que depende de la entrada por
  grupo de columnas;
- DFlash-2 no elige cada hueco por separado: de los `selector_top_k` mejores de cada uno,
  toma el de mayor logit + <anterior · proyección(estado), candidato>, de izquierda a derecha.

El embedding y la cabeza son los del modelo completo.
"""

import numpy as np

from denso import Capas, bf16, rms


def convolucion(x, base, dinamico, grupo):
    """y[t] = Σ_o (base[o] + dinamico[t, o, grupo de la columna]) · x[t − o]; x (T, D)."""
    y = np.zeros_like(x)
    for o in range(min(len(base), len(x))):
        y[o:] += (base[o] + np.repeat(dinamico[o:, o], grupo, axis=1)) * x[:len(x) - o]
    return y


def abre(directorio, m):
    """El borrador para `m`: en la GPU si `m` tiene ahí el token entero (glimmer_gpu.py)."""
    if getattr(getattr(m, "motor", None), "usa_gpu", False):
        import dflash_gpu
        return dflash_gpu.abre(directorio, m)
    return DFlash(directorio, m.g, m.embebe, m.cabeza, m.contexto)


class DFlash(Capas):
    def __init__(self, directorio, gemv, embebe, cabeza, contexto=4096):
        self.embebe, self._cabeza = embebe, cabeza
        super().__init__(directorio, gemv, contexto, margen=64)

    def lee(self, directorio, abre, prefijo=""):
        c = super().lee(directorio, abre, prefijo)
        d = c.get("dflash_config") or {}
        val = lambda n, x=None: d.get(n, c.get(n, x))  # noqa: E731
        self.v2 = c["architectures"][0] == "DFlash2DraftModel"
        if c["architectures"][0] not in ("DFlash2DraftModel", "DFlashDraftModel"):
            raise ValueError(f"{c['architectures'][0]} no es un borrador DFlash")
        self.capas_maestro = tuple(val("target_layer_ids"))
        self.k = int(val("block_size", 16)) - 1
        if self.k >= 64:
            raise ValueError("bloques de más de 64 tokens no están")
        self.hueco = int(val("mask_token_id"))
        self.escala_entrada = np.float32(val("input_embedding_scale", 1.0))
        self.escala_logits = np.float32(val("output_multiplier", 1.0))
        self.tope = np.float32(val("final_logit_softcapping") or 0.0)
        # Sin `is_causal`, son causales las capas con ventana.
        causal = c.get("is_causal")
        self.causal = [w is not None if causal is None else bool(causal) for w in self.ventana]
        self.fc, self.norma_contexto = self.mat("fc"), self.vec("hidden_norm")
        if self.v2:
            for i, L in enumerate(self.capas):
                for lado in ("attention", "mlp"):
                    n = f"layers.{i}.{lado}_conv."
                    L[lado] = self.pre(n + "base_kernel", lambda n=n: [bf16(self.ck.tensor(n + "base_kernel"))]), self.mat(n + "kernel_projection")
            self.grupo, self.nucleo = int(val("conv_group_size")), int(val("conv_kernel_size"))
            self.top = int(val("selector_top_k"))
            s = "candidate_selector."
            self.proyeccion = self.mat(s + "hidden_projection")
            self.anterior, self.siguiente = (self.pre(n, lambda n=n: [self.ck.tensor(n)], aparte=True)
                                             for n in (s + "predecessor_codebook", s + "successor_codebook"))
        return c

    def observa(self, tokens, ocultos):
        """Añade al contexto los estados (T, capas_maestro, D) de T tokens ya aceptados."""
        T = len(ocultos)
        if self.pos + T > self.contexto:
            raise ValueError("contexto lleno")
        x = rms(self.lin(np.asarray(ocultos).reshape(T, -1), self.fc), self.norma_contexto, self.eps)
        for i in range(self.nl):
            self.guarda_kv(i, x)
        self.pos += T

    def mezcla(self, i, lado, x):
        """La atención o el MLP, entre las dos convoluciones de DFlash-2."""
        f = self.atencion if lado == "attention" else self.mlp
        if not self.v2:
            return f(i, x)
        base, proy = self.capas[i][lado]
        din = self.lin(x, proy).reshape(len(x), 2, self.nucleo, -1)
        return convolucion(f(i, convolucion(x, base[0], din[:, 0], self.grupo)), base[1], din[:, 1], self.grupo)

    def bloque(self, ancla, k):
        """Estados finales (k, D) de los k huecos que siguen a `ancla`."""
        with np.errstate(all="ignore"):  # Accelerate marca avisos falsos en matmul
            h = self.embebe([int(ancla)] + [self.hueco] * k) * self.escala_entrada
            for i, L in enumerate(self.capas):
                h = h + self.mezcla(i, "attention", rms(h, L["n1"], self.eps))
                h = h + self.mezcla(i, "mlp", rms(h, L["n2"], self.eps))
            return rms(h, self.norma, self.eps)[1:]

    def logits(self, h):
        z = self._cabeza(h) * self.escala_logits
        return np.tanh(z / self.tope) * self.tope if self.tope > 0 else z

    def propone(self, ancla, k, muestreo=None):
        """k tokens. Con un muestreo con temperatura da también, por posición, los
        candidatos y la probabilidad con la que se eligió entre ellos."""
        if k > self.k or k < 1:
            raise ValueError(f"este borrador propone de 1 a {self.k} tokens")
        h = self.bloque(ancla, k)
        z = self.logits(h)
        temp = muestreo.t if muestreo else 0.0
        if not self.v2:
            if not temp:
                return z.argmax(1).tolist(), None
            reparto = [muestreo.reparto(f, vistos=False) for f in z]
            return [int(c[muestreo.rng.choice(len(c), p=q)]) for c, q in reparto], reparto
        cand = np.argpartition(-z, self.top - 1, axis=1)[:, :self.top]
        return self.selecciona(ancla, cand, np.take_along_axis(z, cand, 1), self.lin(h, self.proyeccion), muestreo)

    corta = 0.0

    def selecciona(self, ancla, cand, z, ph, muestreo):
        """El selector de DFlash-2: `cand` (k, top) son los candidatos de cada hueco, `z` sus logits
        y `ph` (k, rango) la proyección de cada estado. Con `corta`, acaba en el primer hueco en el que la probabilidad de que
        valga el mejor candidato y valgan todos los de antes, según el borrador, baja de ahí: comprobarlo costaría más de lo que da.
        Se decide antes de elegir el token de ese hueco, así que el muestreo con temperatura sigue siendo exacto."""
        temp = muestreo.t if muestreo else 0.0
        antes, tokens, reparto, valen = int(ancla), [], [], 1.0
        for c, f, p in zip(cand, z, ph):
            with np.errstate(all="ignore"):
                s = f + bf16(self.siguiente[c]) @ (bf16(self.anterior[antes]) * p)
            if self.corta:
                valen /= np.exp((s - s.max()).astype(np.float64)).sum()
                if valen < self.corta:
                    break
            if temp:
                q = np.exp((s - s.max()).astype(np.float64) / temp)
                q /= q.sum()
                antes = int(c[muestreo.rng.choice(len(c), p=q)])
                reparto.append((c, q))
            else:
                antes = int(c[s.argmax()])
            tokens.append(antes)
        return tokens, reparto or None
