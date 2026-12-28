# Consejos de optimización (`osirc advise`)

`osirc` dice dónde aplica una estrategia de optimización, dónde podría aplicarla y con qué
operación se consigue. Cada consejo lleva fichero, línea y columna.

```sh
osirc advise --threads=8 programa.osir                 # avisos, notas y estrategias aplicadas
osirc advise --threads=8 --format=json programa.osir   # lo mismo, para herramientas
osirc advise --target=auto programa.osir               # también lo que hace en los bucles de la GPU
osirc build-lib --threads=8 programa.osir -o build/libprograma.dylib   # solo los avisos, en stderr
osirc build-lib --advice=off …                         # sin avisos
```

`build-lib` y `build-exe` avisan por defecto. Los avisos no cambian el código generado, el
código de salida ni la clave de `--cache-dir`. No salen con `--no-opt`, con `--baseline` ni
en las compilaciones que hace `osirc install`. `advise` acepta `--recipes`, `--threads`,
`--target=auto` y `--format=json`. Al compilar salen también, antes, los avisos del verificador sobre código
sin efecto (`W201` a `W203`) o que para siempre (`W701`, [`verifier-invariants.md`](verifier-invariants.md) §2.1 y §2.2). Si el módulo no verifica, da los diagnósticos y termina con código 1.

```text
programa.osir:129:5: aviso [A102] mat_while: este `theta_while` siempre llega al final y solo acumula: es un `fold`
    estrategia: producto de matrices por bloques, con B empaquetada
    operación: %d = fold<+, f32<reassoc(ulp=4)>>(0..k, init = 0.0:f32<reassoc(ulp=4)>) |%j| {
        %q = u64.add<wrap>(%b, %j)
        %g = u64.add<wrap>(%h, %j)
        %p = f32.mul<reassoc(ulp=4)>(x[%q], w[%g])
        yield (%p)
      }
```

La operación se puede pegar en el lugar del nodo que empieza en esa posición.

## 1. Niveles

| Nivel | JSON | Qué significa |
| --- | --- | --- |
| aviso | `warning` | Da el mismo resultado y ganó en todos los tamaños medidos. |
| nota | `info` | Cambia algo (redondeo, ABI, lo que garantiza el llamador) o la ganancia depende de la carga. `requiere` dice qué. |
| aplicada | `applied` | El backend de CPU ya usa esa estrategia en ese nodo. |

«El mismo resultado» se entiende con el contrato numérico que ya declara el programa: donde
pone `reassoc(ulp=4)`, el orden de las sumas ya era libre y los últimos bits pueden variar.

## 2. Códigos

| Código | Nivel | Qué detecta | Qué recomienda |
| --- | --- | --- | --- |
| `A001` | aplicada | Una estrategia propia del backend: GEMM, productos de 4 bits y de bytes, bytes a `f32` con una tabla, filas indexadas compartidas, reducciones por fila fusionadas, sumas por grupos en un bucle aparte, prefijos, histogramas, compactar, empaquetado, tramos, copias o reparto entre hilos | — |
| `A101` | aviso | `fold<+>(0..N)` que suma `(x >> b) & 1` para los N bits de `x` | `T.popcount(x)` |
| `A102` | aviso; nota si la suma es `ieee754` | `theta_while` con `continue = true` fijo que solo acumula, si como `fold` recibe un núcleo de productos | `fold` |
| `A103` | nota | `theta_seq` cuyas vueltas no dependen de las anteriores, o solo comparten una reducción, y con un bucle dentro | `par_map` o `par_map_reduce` |
| `A104` | aviso | Grafo tensorial que repite una operación con las mismas entradas | Consultar la elección automática de CPU en `plan`. Para fijarlo, `reuse(common)` |
| `A105` | aviso | Una `substitute` que no encuentra ninguna operación que cambiar | Revisar los anchos y el patrón de la regla |
| `A106` | aviso | Una `substitute` que cambia el resultado sin que nadie haya medido cuánto | `strategy` con `verify(MÉTRICA(límite))` y `--samples=DIR` |
| `A201` | nota | `fold` de suma o producto en `ieee754` | La misma suma en `reassoc(ulp=4)` y un `cast` |
| `A202` | nota | Regiones que no se declaran disjuntas y que impiden `noalias` | `where disjoint(…)` |
| `A203` | nota | Compilado con un hilo, bucles que con más se repartirían | `--threads=N` |
| `A204` | nota | Función de filas sin decisiones fijadas (`for_shape`, `hint.strategy`) | `osirc tune-cpu …` |
| `A205` | nota | Grafo sin `schedule` con temporales que se pueden evitar o reciclar | La CPU ya decide estáticamente. Para comparar políticas con una carga, `reuse(auto,rows(R))` |
| `A206` | nota | `record<repr_c>` del que una función solo usa algunos campos | `record<layout_free>` (cambia el ABI) |
| `A207` | nota | Grafo que utiliza `strategy` | Coste y recorrido estáticos o número de alternativas por medir en `plan` |

## 3. Cómo se decide

- **Las estrategias salen del backend.** `A001` no es un análisis aparte: el emisor anota
  cada estrategia al bajar el nodo. Lo que dice es lo que se genera.
- **Las recomendaciones se prueban antes de darlas.** En `A101`, `A102`, `A103` y `A201` el
  compilador aplica el cambio a una copia del módulo y la verifica. Si no verifica, calla.
  Con `A102` y `A103`, además, la baja a LLVM y solo avisa si aparece la estrategia prometida.
- **Ninguna regla mira nombres** de funciones, modelos o ficheros.
- **Se respeta lo que el autor ya decidió.** `A205` calla si el grafo tiene `schedule`, y
  `A204` si la función lleva `for_shape` o `hint.strategy`.
- **Un cambio válido que no gana no se recomienda.** Pasar a `par_map` un `theta_seq` de
  cuerpo barato, o a `fold` un `theta_while` sin núcleo que ganar, va igual o peor
  (medidas).

## 4. JSON

Una lista en una línea; `[]` si no hay nada que decir. `operation` y `requires` pueden ser `null`.

```json
[{"code":"A101","severity":"warning","module":"t","function":"f",
  "span":{"line":4,"col":3},"message":"…","strategy":"…",
  "operation":"%r = u64.popcount(x)","requires":null}]
```

## 5. Límites

- Analiza el programa OSIR que se compila. No desensambla bibliotecas ya compiladas.
- Las estrategias son casi todas las de la CPU. Con `--target=auto`, `A001` dice además en qué bucles que
  pueden ir a una GPU de Apple se hacen en 32 bits las divisiones de 64, que esa GPU hace por software, y
  cuáles van con un hilo por elemento ([semántica](numeric-semantics.md#23-ejecución-en-gpu-metal)). No hay
  consejos para CUDA.
- `A101` solo reconoce la forma `shr` seguida de `and 1`. Otras maneras de contar bits, como
  `x & (x − 1)`, no se detectan.
- Las funciones que genera una declaración `tensor` o `pipeline` no reciben consejos sobre su
  cuerpo, que el autor no puede editar: solo `A104`, `A105`, `A106`, `A205` y, en el módulo, `A203`.
- La clasificación en avisos y notas se apoya en medidas de un Apple M4. Falta medir en x86-64.
- `advise` baja el módulo varias veces. En los programas del repositorio tarda menos de 1,3 s
  con un `osirc` de depuración, salvo la capa de DeBERTa (4–8 s). Los avisos de `build-lib`
  cuestan menos de 1 ms si no hay candidatos.
