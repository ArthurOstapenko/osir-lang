# Contracciones matriciales y pesos preparados

Una declaración genera funciones OSIR normales. `osirc parse` muestra la expansión
canónica, que se verifica, interpreta y compila por las rutas habituales. El
[ejemplo completo](../examples/tensor.osir) cubre los formatos disponibles.

```osir
module demo v1
tensor proj = contract_tensor(specialize(768, 768), frozen prepare(tile=16), demand(rows), fuse(bias, relu))
```

## Dimensiones y salida

`specialize(K, N)` fija dos enteros positivos de 32 bits durante la compilación.
La operación calcula X por W transpuesta, con X de forma M × K y W de forma N × K.
Todos los buffers son contiguos por filas. Se escribe un resultado por elemento de
`y`, en orden de fila y luego columna. Para obtener M filas completas se pasan
M × N elementos. Una longitud parcial pide un prefijo. Los accesos conservan las
comprobaciones de los slices. La salida debe ser disjunta de cada entrada.

La reducción usa `f32<reassoc(ulp=4)>`. El resultado vuelve a `f32<ieee754>`
antes de sumar el sesgo y aplicar el máximo con cero. Las dos opciones pueden
aparecer en cualquier orden, como máximo una vez cada una.

* `demand(rows)` toma los índices u32 de las filas de X, desde cero. Conserva
  el orden y las repeticiones. Para X y W densas f32 o pesos preparados, primero
  reúne las filas necesarias en una región local y la congela para poder usar
  GEMM. El temporal ocupa K elementos por fila solicitada. En otros formatos
  se indexa X directamente. La selección se aplica a esta contracción.
* `fuse(bias)` y `fuse(bias, relu)` añaden un epílogo dentro del mismo
  `par_for`. El sesgo contiene N valores f32.

## Demanda de filas en un grafo

Una sola selección al final permite reducir también el trabajo de los productores.
El [ejemplo ejecutable](../examples/demand.osir) se inspecciona con
`osirc plan examples/demand.osir`. `osirc parse` muestra el código Core generado.

```osir
module demo.rows v1
tensor project = contract_tensor(specialize(4, 4), f32)
tensor classify = graph(4) {
    q = project(x)
    k = project(x)
    v = project(x)
    context = attention(q, k, v)
    hidden = add(context, x)
    result = layernorm(hidden)
    gather(result, rows)
    require_selected(q)
}
```

`graph(K)` recibe una matriz `x` de M filas completas de K valores f32.
Cada asignación tiene nombre único, usa valores anteriores y debe contribuir
a la salida. `gather` devuelve la última operación para los índices u32
suministrados en ejecución, con el mismo orden y las mismas repeticiones.
`output(result)` devuelve todas las filas y elimina el parámetro `rows`.
`require_selected(nombre)` es opcional, se puede repetir y produce un error
de compilación si el nodo necesita la matriz completa.

El compilador recorre el grafo en orden inverso antes de expandirlo a Core.
La demanda de todas las filas prevalece en un productor compartido. En los
límites entre una matriz completa y sus consumidores parciales se comparte
una copia compacta. El plan explica qué consumidor obliga a conservar todas
las filas. Estas explicaciones pertenecen al fuente tensorial y se pierden
al volver a leer la expansión Core. La transformación solo se aplica a
operaciones puras conocidas; no atraviesa llamadas arbitrarias ni código Python.

| Operación | Semántica y demanda |
|---|---|
| `project(a)` | Contracción f32 o `frozen` declarada antes, sin `demand`. Solo consume las filas solicitadas de `a`. |
| `bias(a)`, `relu(a)`, `gelu(a)` | Sesgo por columna o activación puntual. Se fusionan tras contracciones, sumas u otras operaciones puntuales contiguas con un solo consumidor. |
| `add(a,b)` | Suma de matrices de igual forma. Propaga la selección a ambas entradas. |
| `layernorm(a)` | Media y varianza poblacional por fila, épsilon 0,00001, escala y sesgo por columna. |
| `softmax(a)` | Todas las columnas de cada fila solicitada, restando el máximo antes de exponenciar. |
| `attention(q,k,v)` | Una cabeza, anchos iguales, sin máscara: `softmax(Q Kᵀ / sqrt(K_ancho)) V`. Q acepta selección; K y V necesitan todas las filas. |
| Una [`operation`](recipes.md#operaciones-propias) | Función Core de una biblioteca, con los anchos que declara. Lee y calcula todas las filas. |

En CPU, los grafos sin política pueden
[compartir operaciones y aplicar leyes verificadas](recipes.md#operaciones-comunes-y-leyes-automáticas-en-cpu)
antes de elegir
[cómo fusionar y reciclar los temporales](recipes.md#selección-automática-de-temporales-en-cpu).
Con `tune-cpu` se pueden [calibrar por forma o por secuencia](recipes.md#autotune-por-forma-de-grafo-en-cpu)
esas cuatro decisiones, `inplace`, la retención de memoria y el reparto de
los rangos entre núcleos. En grafos sin parámetros que combinan operaciones
puntuales y `softmax`, el compilador puede repartir una sola vez las filas
entre trabajadores. Quedan fuera las lecturas entre filas y `gather`.
Una rama con otro consumidor vivo conserva su
almacenamiento, como en [graph_memory.osir](../examples/optim/graph_memory.osir).
Con [`reuse(scalars)`](recipes.md#reutilización-de-valores-escalares),
los sesgos y GELU pueden participar también en grupos con ramas compartidas.
Cada `bias` conserva su propio vector. La calibración de grafos admite proyecciones densas o preparadas, sesgos,
atención, normalización por capa, GELU y softmax. Conserva el orden de las
reducciones y los parámetros independientes de cada capa.

Las reducciones dentro de `graph` usan `ieee754` en orden, también para las
contracciones. Las versiones completa y selectiva usan las mismas operaciones.
GELU y exp usan las aproximaciones polinómicas de la biblioteca de DeBERTa
(exp limita el argumento a [−87, 88]). La comparación bit a bit es entre
ambas versiones de este grafo con los mismos datos, no con otras bibliotecas
matemáticas ni con la contracción independiente que admite reasociación.

ABI: `x`, opcionalmente `rows`, parámetros de cada operación en orden de
declaración, `y`. Cada valor es un slice (puntero y longitud en elementos).
Cada uso de una contracción recibe sus propios pesos y, si corresponde, su
sesgo. `bias` recibe un vector; `layernorm` recibe gamma y beta. Los sufijos
numéricos del encabezado C cuentan los nodos desde 1. Para el ejemplo anterior:
`x, rows, w1, w2, w3, gamma6, bias6, y`. El llamador debe pasar matrices
completas, pesos con el formato declarado, índices menores que M y una salida
disjunta de tamaño `len(rows) × ancho_final` o `M × ancho_final`.
El compilador conserva las comprobaciones de acceso de Core.

Para reproducir la comparación con 3 calentamientos y 21 rondas alternadas:

```sh
cargo build -p osirc
python3 benchmarks/tensor/demand.py --osirc target/debug/osirc --length 128 --rows 8
```

El script necesita NumPy y comprueba los bits en cada ronda. Acepta
`--min-speedup` para exigir una aceleración mínima sobre parejas de tiempos.
Resultados y control de regresiones. Mide únicamente
el grafo pequeño del ejemplo, con una cabeza de ancho 4 y un hilo.

## Sesgo de atención relativa con consultas seleccionadas

[Ejemplo de Decide](../benchmarks/deberta/relative.osir):

```osir
tensor decide_mask = graph(512) {
    mask = relative_bias(x, 12, 64)
    gather(mask, rows)
    require_selected(mask)
}
```

Esta forma especial del grafo recibe tablas de proyecciones externas.
`graph(B)` fija el número de cubetas; `relative_bias(x,H,D)` fija el
número de cabezas y el ancho por cabeza. Solo se admite como operación única
seguida de `gather`. Para L tokens y R consultas, la ABI de slices es:

1. `x`: P2C f32 `[H,B,L]`, todas las claves.
2. `rows`: R índices u32 de consultas en la secuencia original, en `[0,L)`.
3. `c2p`: C2P f32 `[H,R,B]`, ya proyectada en el orden de `rows`.
4. `positions`: `2*L-1` índices u32 en `[0,B)`, uno por distancia relativa.
5. `scratch`: vista compartida f32 de la misma longitud que `y`. El
   `theta_seq` la usa para definir el recorrido; el cuerpo ignora el valor.
   Puede ser un prefijo de `x` cuando `R <= B`.
6. `y`: salida f32 `[H,R,L]`, disjunta de todas las entradas.

Para cada `(h,r,j)` se obtiene `b = positions[rows[r] + L - 1 - j]` y se
escribe `(c2p[h,r,b] + x[h,b,j]) * escala`, con `escala = 1/sqrt(3*D)`
redondeada a f32. El recorrido por segmentos fusiona las lecturas, la suma
y la multiplicación. Solo sirve cuando la cubeta depende de la distancia.
El consumidor sigue ejecutando la atención con esa máscara aditiva.
La demanda nunca reduce las claves de P2C.

## Cadenas y caché de pesos

`tensor ffn = chain(up, down, demand(rows))` aplica una selección al principio
de una cadena de dos o más contracciones f32 densas o preparadas, sin selección
propia. Cada salida debe tener el ancho de entrada de la siguiente. La ABI es
`x, rows`, los pesos y sesgos por capa y finalmente `y`. Esta ruta reutiliza
las funciones de contracción originales y su contrato de reasociación.

`engine.tensor.FrozenChain` acepta una lista de triples `(W, sesgo o None,
relu)` y crea copias privadas. En la primera llamada con filas prepara los
paneles de las capas de ancho de salida múltiplo de 16. `replace(i, W, sesgo)`
invalida únicamente esa capa. Las demás conservan los paneles. No se admiten
cambios de dimensiones o de epílogo. La instancia es propietaria de la caché.

## ABI de las contracciones

Cada nombre de entrada representa un slice compartido. En C se pasa el puntero
seguido de la longitud en elementos. Después de las entradas de la tabla van
`rows` y `bias` si se pidieron, en ese orden, y por último `y` mutable f32.
Los tokens se ven en `osirc parse` y desaparecen en C.

| Formato | Entradas en orden | Interpretación |
|---|---|---|
| `f32` | x, w | Ambas f32 |
| `f16` | x, w | x f32 y pesos IEEE binary16 |
| `bf16` | x, w | x f32 y pesos u16 con los 16 bits altos de f32 |
| `frozen prepare(tile=T)` | x, w | x f32 y paneles f32 preparados |
| `quantized<i8_i8>` | x, w | Ambas i8 con signo; salida i32 modular, sin escalas ni sesgo. En Linux x86-64 el backend puede usar AMX INT8 si CPU, compilador y sistema lo admiten. |
| `quantized<i8>` | x, w, scale | x f32 y pesos i8 con una escala f32 por fila de W aplicada tras la suma |
| `quantized<q4g>` | x, xs, qs, sc, mn, d, dm | x f32 y pesos de cuatro bits |
| `quantized<q4g_a8>` | x, sx, xs, qs, sc, mn, d, dm | x i8, producto por grupo en i32 y escala sx f32 por grupo |
| `sparse<csr>` | x, w, ptr, idx | x y valores w f32, límites e índices u32 |

En CSR el llamador proporciona N + 1 límites no decrecientes, desde cero
hasta el número de valores. Se recorren las posiciones de cada intervalo
semiabierto y se suman también las entradas repetidas. Una columna leída
fuera de [0,K) atrapa. No se validan de antemano todos los límites.

Q4G sigue [la biblioteca LLM](../lib/llm/gemv.osir). K es múltiplo de 256.
Por fila, cada par de grupos de 32 comparte 32 bytes de qs, con el primer
grupo en los cuatro bits bajos. sc y mn son u8 por grupo, d y dm f32 por
superbloque de 256. El peso es `d * sc * q - dm * mn`. xs contiene la suma
f32 de las activaciones originales por grupo. En A8, sx escala el producto
entero antes de aplicar la escala del peso. Se conservan las sumas xs para
la corrección del mínimo. No se cuantizan automáticamente entradas f32.

### Contracciones directas en CPU

En una contracción sin grupos, selección ni epílogo, el compilador puede
usar un producto directo si la salida contiene una sola fila. Para f32,
f16, bf16 e i8 escalado calcula cuatro salidas a la vez cuando N es
múltiplo de cuatro y K de ocho. Los pesos preparados con T = 16 se leen
por paneles de 16 sin reservar la franja de seis filas de la GEMM. El
preparador aprovecha la transposición 8 × 8 y copia el resto de columnas
conservando los bits. Las formas parciales y los argumentos cortos
conservan el bucle general y sus comprobaciones. Una tesela explícita
distinta de la predeterminada o una política de teselas por forma tiene
prioridad.

Para Q4G el procesador separa los dos grupos de cada tramo de 32 bytes.
Con N múltiplo de 16 y al menos 24 filas en bloques completos de seis,
empaqueta los códigos sin escala en paneles f32 y aplica la tesela 6 × 16
por grupo. Mantiene hasta 48 filas de resultados parciales por trabajador.
La escala se aplica después del producto del grupo y el mínimo usa siempre
la entrada `xs`. En x86-64 el producto directo solo se usa en esa tesela de
Q4G, en la preparación y en f16, bf16 e i8. En lo demás la ruta general de
una fila es más rápida (de 1,2× a 2,3× en un Ryzen 5 3600). En A8, con códigos entre 0 y 15 y activaciones entre
−128 y 127, dos productos suman como máximo 3840 en valor absoluto.
Esto permite usar la instrucción saturante de AVX2 sin recortar el
resultado. En AArch64 se admite `usdot` o `sdot` según la CPU.

Al separar una reducción interior i32 de la suma exterior f32 por
grupos en x86-64, las escalas se pueden calcular en paralelo. Se
reutiliza cada posición del temporal entero para su término f32 y
se suman los términos en orden de grupo. Así se mantiene el redondeo
de la suma de referencia aun cuando las escalas produzcan cancelación.
El temporal por grupos requiere índices u64 desde cero.

En GEMM de CPU con paso unitario en K y destino x86-64, el panel
privado se inicializa hasta el siguiente múltiplo de seis filas. El
micronúcleo de 6 × 16 repite la última fila válida de A si faltan
filas. El epílogo copia únicamente las filas solicitadas. Los grupos
de varios paneles para una o dos filas conservan su propio núcleo.

El banco de contracciones compara dos
bibliotecas sobre entradas binarias exactas y alterna el orden de llamada.
Para consultar las rutas emitidas se puede usar
`osirc plan --threads=1 examples/optim/quantized_tuning.osir`.

## Calibración de pesos tipados en CPU

[Ejemplo de seis formatos](../examples/optim/quantized_tuning.osir).
Las contracciones directas con pesos `f16`, `bf16`, `quantized<i8>`,
`quantized<i8_i8>`, `quantized<q4g>` y `quantized<q4g_a8>` admiten
`autotune(algorithms(...),rows(...))` para comparar límites de hilos con
`parallel(P)`, afinidad y reparto de mapas elegibles. Solo se admiten secuencias de tamaños sin otros campos,
sin selección ni epílogo. La ABI es la de la tabla anterior. El banco
genera pesos y activaciones sintéticos deterministas antes de medir,
incluidas escalas y sumas de cada grupo. Cada tamaño usa su propio
intervalo de entrada y salida. Se comparan todas las salidas con la base
y se conserva el control de signo de cero en f32. Para i8×i8 se comprueba
cada acumulador i32. Se mantienen los límites de hilos de compilación.

Se limitan a 8.388.608 elementos las entradas, las salidas y el presupuesto
de pesos y auxiliares por separado. El trabajo estimado de la secuencia
con R filas en total debe cumplir R(KN+K+N) ≤ 67.108.864. No se incluyen
en el tiempo la cuantización, la preparación ni la carga del modelo.
Véanse los controles de CPU.

## Preparación

T debe ser potencia de dos y dividir N. La función adicional `proj_prepare`
convierte W de [N,K] a [N/T,K,T]. Se reserva una salida de N × K elementos
f32. El llamador conserva ese búfer, lo pasa como entrada de solo lectura y
lo libera cuando termina. Si cambian los pesos, debe prepararlos de nuevo.
La copia es independiente del original. No hay caché global por dirección.
El backend puede consumir directamente los paneles de 16 cuando se reconoce
la GEMM. Otros anchos pueden requerir una ruta genérica. Con T = N hay un solo
panel, que es la matriz transpuesta: se calcula como un producto denso.

```c
// Para la declaración demo, con p y w de 768*768 floats cada uno.
proj_prepare(w, 768*768, p, 768*768);
proj(x, m*768, p, 768*768, rows, count, bias, 768, y, count*768);
```

### Caché de preparación

`schedule keep { reuse(prepared) }` aplicado a una contracción con
`frozen prepare` o un layout de paneles conserva por hilo la última matriz
y sus paneles (8 × K × N bytes más 40 de control; K × N ≤ 65536). En CPU,
con optimizaciones activas, la función generada `*_prepare` compara los
bits de la entrada completa y copia los paneles si coinciden. Otra dirección
con los mismos datos también sirve. Si la forma no es la completa sigue la
ruta original. La contracción y la propiedad de los búferes no cambian.
Si el llamador puede conservar los paneles, puede omitir llamadas repetidas
a `*_prepare` y ahorrarse también la comparación y la copia. Véase
`examples/reuse_prepared.osir`.

`reuse(invariant)` es otra forma de escribir `reuse(prepared)`.
`reuse(tiles)` usa el mismo presupuesto y comprueba cada panel por
separado. Para ancho P, la posición de salida b·K·P + c·P + l lee
b·K·P + l·K + c de la entrada, con 0 ≤ c < K y 0 ≤ l < P. Los dos
índices pertenecen al mismo panel b. Por tanto, trasladar una secuencia
contigua de paneles completos al origen conserva la permutación. Se
recalculan las secuencias de paneles modificados y se copian las salidas
de los demás. Cuando una dimensión no coincide se ejecuta la preparación
original. Las regiones de entrada y salida deben ser disjuntas (E203).

Varios consumidores de la misma forma y formato pueden leer la salida
preparada hasta la próxima escritura. La copia privada de una función no
está disponible para otras funciones ni para otros hilos. Se rechaza
combinar `reuse(tiles)` con `invariant(weights,P)` en la misma declaración.
Véase `examples/reuse_tiles.osir`.

## Margen y precarga

`(%capacity, %remaining) = slice.slack(x, used)` expande a la longitud u64
y la resta saturada de los elementos usados. Si used supera la longitud
devuelve cero de margen. Para comprobar un tramo de 32 bytes sobre u8 se
compara remaining con 32. El slice debe incluir la capacidad física autorizada.
No amplía la región ni da permiso para pisar datos de otra tarea.

`hint.prefetch(x, 16)` en la raíz de la función sugiere anticipar 16 elementos
en una entrada compartida. Se admite una distancia positiva u32 por entrada.
LLVM usa `llvm.prefetch` en la ruta genérica de cargas escalares. Cuando el
siguiente índice queda fuera del slice usa el actual. Las rutas especializadas
pueden ignorar la pista. No modifica el resultado del intérprete.

En los procesadores de Apple no hace falta para leer las filas que dice una
lista (`gather`, o `x[lista[fila] * C + columna]` con `C` literal de 16 o más):
el compilador ya pide la fila que tocará 16 después si la tabla pasa de 8 MiB.
Con `hint.prefetch(x, D)` sobre esa tabla manda el autor.

## Reproducción del microbenchmark

Desde la raíz, en macOS, con clang instalado.

```sh
cargo build -p osirc
mkdir -p build
target/debug/osirc build-lib benchmarks/tensor/speed.osir --threads=1 -o build/libspeed.dylib
clang -O3 benchmarks/tensor/bench.c -Ibuild -Lbuild -lspeed -o build/bench_tensor
build/bench_tensor
```

En Linux usa `libspeed.so` y ejecuta con `LD_LIBRARY_PATH=build`.
Se mide una preparación, tres rondas de calentamiento y la mediana de 21
rondas rotando el orden. Se comprueba cada valor con datos sintéticos.
Las dos primeras rutas calculan 128 filas, la tercera solo 8 de esas filas.
El ahorro de trabajo depende de que el consumidor solo necesite esas 8.

## Grupos y contribuciones por entrada

En [intervencion.osir](../examples/intervencion.osir), `groups(G)` y
`probe(products)` son opciones independientes de `contract_tensor` con pesos
`f32`. Admiten `demand(rows)` y `fuse(bias, relu)`. Cada una aparece como
máximo una vez.

* G es positivo y divide K y N. Con D = K/G, W ocupa N × D. Para la salida o,
  el grupo g = floor(o / (N/G)) lee X[t,gD:gD+D] y W[o,:]. G=1 es la ruta
  densa. Para G>1 no se admite `chain` ni `reuse(last,limit)`. Es un operador
  diferente. Omite las conexiones entre grupos, incluso si su entrada es NaN
  o infinita. El compilador nunca convierte una matriz densa por su cuenta.
* La sonda añade la función independiente `nombre_products(x,w,[rows],indices,y)`
  con los estados habituales. Cada índice u32 es t·N+o en la **salida**.
  Con demanda, la fila de X es rows[t]. Los índices pueden repetirse.
  Para Q consultas, y contiene Q × D productos f32 IEEE en orden de columna
  antes de reducir, sumar sesgo o activar. Una salida corta devuelve un prefijo.
  Se comprueban los accesos a los slices y la salida debe ser disjunta.
  Sumar estos productos fuera del núcleo puede cambiar el redondeo.
  La función principal no llama a la sonda. Sin la opción no se genera.

## Algoritmos declarativos

[algorithms.osir](../examples/algorithms.osir) reúne las formas siguientes.
Todas se expanden a Core y se verifican antes de generar código.

Para elegir una operación, comprueba primero qué trabajo evita respecto a la
ruta que se usa hoy. Los controles por operación
incluyen el programa OSIR, los comandos y las condiciones en las que no
hubo mejora. Los umbrales de una CPU y un grafo no se aplican automáticamente
a otros programas.

### Prefijos

```osir
tensor total = scan(sum,u64)
tensor offsets = scan(sum,u32,exclusive)
tensor product = scan(product,f32)
tensor parity = scan(xor,u8)
```

La función recibe dos slices disjuntos de igual longitud, `x` e `y`, y
devuelve el acumulador final. El prefijo inclusivo escribe el estado después
del elemento. El exclusivo escribe el anterior. La semilla es 1 para producto
y 0 para suma y xor. Una entrada vacía devuelve esa semilla. Los enteros
u8, u16, u32 y u64 operan en `wrap`. Suma y producto también admiten f32
y f64 en orden IEEE estricto. La expansión usa `theta_seq` y permite al
backend elegir sus prefijos paralelos cuando la recurrencia lo permite.

```osir
schedule one { parallel(1) }
schedule two { parallel(2) }
schedule pick { autotune(algorithms(one,two),rows(32767,32768,32769)) }
tensor prefix using pick = scan(sum,u64)
```

En las sumas de enteros sin signo, inclusivas y exclusivas, se puede
calibrar el límite de hilos en CPU. Cada candidata contiene solo
`parallel(T)`. Sigue rigiendo el máximo indicado al compilar. Con un hilo
se emite la recurrencia en serie. La referencia usa el plan habitual
del compilador. Aquí cada valor de `rows` es una longitud en elementos y
se exige la lista explícita. El calibrador compara todos los prefijos y
el acumulador final en su tipo entero, incluso si hay desbordamiento.
La salida de la secuencia completa, incluidos los acumuladores, debe caber
en 32 MiB. Se elige una política para toda la secuencia.

### Pesos estables y dispersos

```osir
tensor packed = contract_tensor(specialize(4,4),invariant(weights,2))
schedule ahead { prefetch(w,16) }
tensor compact using ahead = contract_tensor(specialize(4,2),sparse<ell,2>)
```

`invariant(weights,P)` expresa en una sola opción los paneles de ancho P y
`reuse(prepared)`. P debe ser potencia de dos y dividir N, con K×N ≤ 65536.
Se llama a `packed_prepare(w,panel)` antes de consumir esos paneles con
`packed(x,panel,y)`. La ruta de CPU comprueba el contenido al preparar.
Modificar los pesos en la misma dirección invalida el resultado anterior.
El llamador vuelve a preparar cuando cambian los pesos.
La caché solo se asocia a `packed_prepare`. El producto admite una
política explícita, tanto con `tensor packed using plan = ...` como con
`optimize packed using plan` después de declararlo. Se rechazan dos
asignaciones explícitas. Si la aplicación ya conserva los paneles y nunca
los vuelve a preparar, la caché del preparador no evita trabajo adicional.

```osir
workload matrices { rows(64,64,64,64,64) repetition(0.75) }
schedule keep { reuse(prepared) }
schedule choose { autotune(algorithms(keep),workload(matrices)) }
tensor layer using choose = contract_tensor(specialize(32,64),frozen prepare(tile=16))
```

Para decidir si conviene `invariant`, se parte de `frozen prepare` o
de un layout de paneles y se compara con una o ambas alternativas
`reuse(prepared)` y `reuse(tiles)`. Se mide la preparación aislada, con el mismo formato
y límite de 65.536 pesos. Cada llamada tiene N filas de K elementos.
Se requieren al menos dos matrices completas y se excluyen `selection`
y `column_stride`. En el ejemplo se repiten tres de las cuatro transiciones.
La primera preparación empieza sin caché y todas las matrices y salidas
tienen almacenamiento propio. Si el programa reutiliza los mismos búferes,
conviene comprobar también ese caso. Una declaración directa con
`invariant` conserva la elección explícita del autor.

`sparse<ell,L>` especifica exactamente L entradas almacenadas por cada una de
las N filas de pesos, con 1 ≤ L ≤ K. La firma usa `x,w,idx,y`, más los
argumentos opcionales habituales de selección y sesgo antes de `y`. Los
vectores `w` f32 e `idx` u32 tienen longitud N×L, en orden por fila. En la
fila i se leen las posiciones i×L hasta (i+1)×L, sin incluir esta última.
Cada índice debe ser menor que K. Se permiten duplicados y se acumula cada
producto almacenado, incluso si el peso es cero. Un cero explícito multiplicado
por infinito puede producir NaN. Para longitudes variables se conserva CSR.

`prefetch(slice,D)` en una política inserta la misma pista que
`hint.prefetch` en la raíz de la función. Requiere un slice de lectura y
una distancia positiva en elementos que quepa en u32. Se rechazan duplicados
sobre el mismo slice. En CPU, la ruta escalar limita el acceso anticipado a
la longitud del slice. Los núcleos especializados pueden omitir la pista.

Para un bucle desde cero con longitud constante y cargas `base + i` cuyos
límites ya se han demostrado, LLVM puede agrupar las pistas. Para entre
dos elementos y 64 bytes contiguos se pide una vez `base + D` antes de
entrar en el bucle. El bloque puede cruzar una línea de caché. Los accesos
indirectos conservan la pista por carga. En particular, para `x[idx[j]]`
se anticipa `x[idx[j] + D]` si cabe en el slice. Con columnas aleatorias
esa dirección rara vez predice la siguiente lectura.

### Calibrar contracciones y cadenas

[El ejemplo de formatos](../examples/tune_formats.osir) compara uno y dos
hilos con la política de referencia mediante `autotune(algorithms(...),rows(...))`.
El calibrador genera entradas para las firmas de `f32`, `f16`, `bf16`,
`quantized<i8>`, `quantized<i8_i8>`, `quantized<q4g>` y `quantized<q4g_a8>`.
Respeta empaquetado, escalas y sumas por grupo. Comprueba los acumuladores
i32 bit a bit. La comparación conserva siempre el formato escogido.
Las contracciones directas requieren un grupo, sin demanda, sonda ni sesgo.

También se puede medir una `chain(...,demand(rows))` de capas densas o
preparadas. Se cronometra la selección de filas, cada operación, sus
temporales y la salida completa. Los parámetros conservan el orden del
programa. La política de la envoltura respeta las políticas fijas de las
capas. Una calibración anidada o una capa con caché `last` impiden aislar
la cadena y conservan la referencia. La preparación externa no forma parte
del tiempo. Se admiten `selection` para la cadena y las cargas por filas.
Los límites son 8 388 608 elementos por conjunto de muestras y 67 108 864
unidades de trabajo estimado. Las alternativas pueden fijar paralelismo,
afinidad y [reparto en mapas elegibles](recipes.md#datos-residentes-y-reparto-de-mapas).

### Calibrar distancias para ELL

```osir
schedule a { prefetch(w,128) }
schedule b { prefetch(idx,1) }
schedule c { prefetch(x,256) }
schedule choose { autotune(algorithms(a,b,c),rows(1)) }
tensor product using choose = contract_tensor(specialize(1024,262144),sparse<ell,16>)
```

En una contracción ELL directa sin `demand` ni `fuse`, se admiten hasta
ocho políticas, cada una con una sola pista sobre `x`, `w` o `idx`. El
calibrador CPU incluye siempre la misma función sin pistas. Elige para la
secuencia completa de filas y el número de hilos de compilación. Si una
alternativa no supera la validación se conserva la referencia. Para
inspeccionar la decisión y la distancia efectiva se puede ejecutar
`osirc plan --threads=4 examples/optim/prefetch.osir`.

Para `R` filas acumuladas y `L` entradas por salida, cada una de las
cantidades `R*K`, `R*N` y `2*N*L` puede llegar a 8.388.608 elementos.
Se limita `R*(K+N+N*L)` a 67.108.864. Estos límites se aplican a la
calibración. Las dimensiones de la ejecución siguen el contrato ELL.
Véanse las [cargas sintéticas](recipes.md#cargas-para-la-calibración-de-grafos)
y las mediciones por distancia.

### Actualización y selección en ejecución

```osir
schedule changes { delta(edits,4096) reuse(scalars) }
stage activation(a) = add(gelu(a),a)
pipeline plain = graph(8) { y = activation(x) output(y) }
pipeline cached using changes = graph(8) { y = activation(x) output(y) }
pipeline choose = dispatch(rows(16),plain,cached)
```

`delta(rows,L)`, `delta(append,L)` y `delta(edits,L)` eligen la actualización
por filas modificadas, prefijo común o prefijo y sufijo desplazados. Usan
respectivamente las políticas de caché `partial`, `prefix` e `incremental`
de [recipes.md](recipes.md), con la misma validación por contenido y límite
de L elementos por entrada, entre el ancho de fila y 65536. Solo admiten
filas independientes, sin pesos, sin selección y con `output`. Si no se puede
reutilizar el resultado se ejecuta la función completa.

`dispatch(eje(límite),a,b)` genera un `variant` por llamada. Usa a cuando
la consulta es menor o igual al límite y b en los demás casos. Los ejes son
`rows` (longitud de entrada dividida por el ancho para matrices completas),
`threads` (`env.cpu_threads`) y `l2` (`env.cache_l2_bytes`). Las ramas son
dos grafos anteriores sin parámetros, con el mismo ancho, entrada `x` y
salida `y` completas, o despachos con esa firma. Se verifica la compatibilidad
de las firmas. Como en `variant`, el autor decide el comportamiento de cada
rama.

### Elección automática del corte entre ramas equivalentes

```osir
workload mixed { rows(8,16,24,32,128,8,16,24,32,128,8,16,24,32,128) cycle(5) }
stage activate(v) = gelu(v)
schedule keep { delta(rows,8192) }
pipeline plain = graph(64) { a = activate(x) output(a) }
pipeline cached using keep = graph(64) { y = gelu(x) output(y) }
pipeline run = dispatch(autotune(rows,workload(mixed)),plain,cached)
```

`dispatch(autotune(rows,workload(W)),a,b)` comprueba la equivalencia
antes de medir o leer una decisión guardada. También admite una lista
explícita, por ejemplo `autotune(rows,rows(8,32,128))`, y el argumento
final opcional `objective(p95)`. La elección automática en CPU acepta dos grafos
anteriores con políticas estáticas. Deben coincidir los anchos de entrada,
los de salida y la selección de filas. Se admiten dos salidas completas
o dos `gather` con los mismos índices. Solo estos últimos admiten
`selection` en la carga. Se rechazan despachos anidados como ramas,
calibraciones recursivas, `relative_bias`, `column_stride` y una segunda
política sobre el despacho.

La firma pública sigue el orden de `graph`. Primero va la entrada `x`,
después los índices `rows` si hay `gather`, los parámetros f32 en orden
de expansión y finalmente la salida y los dos estados. Los parámetros
son de lectura y pueden compartir almacenamiento entre sí. La salida
debe ser disjunta de cada entrada. Cada aplicación de una proyección
densa o preparada, `bias` o `layernorm` recibe sus propios argumentos.
La prueba distingue su posición, las dimensiones, el formato de los
pesos (incluido el ancho de panel) y las operaciones fusionadas.
Cambiar el nombre de una proyección con la misma definición es válido.
Intercambiar dos sesgos distintos, aunque midan lo mismo, puede cambiar
el resultado y se rechaza.

La demostración usa la misma congruencia de expresiones ordenadas que
`rewrite`. Expande las etapas y asigna una identidad exacta a cada
operación con sus argumentos en orden, a partir de una entrada común.
Acepta nombres locales distintos, expresiones compartidas o duplicadas
y la idempotencia de ReLU. Se comparan tanto los grafos originales como
los resultados de sus transformaciones ya verificadas. Una ley explícita
aplicada por una rama puede demostrar la igualdad. No se presupone que
sumar en otro orden sea válido. Si falla la prueba se rechaza el programa,
incluso si las salidas coincidirían para las muestras de calibración.
El despacho con límite manual mantiene sus reglas anteriores.

Se admite la [carga de secuencias](recipes.md#cargas-para-la-calibración-de-grafos)
con hasta 16 llamadas y ocho valores distintos del eje elegido. El orden
y las repeticiones se conservan al medir. Para enumerar los cortes se
ordenan los valores únicos y se excluye el mayor. Así se representa cada partición distinta
por su límite mínimo observado. También se miden las dos ramas fijas.
Con un único valor solo compiten estas últimas. En el ejemplo se prueban
8, 16, 24 y 32. Se aplica a cada rama el presupuesto de memoria y trabajo
de la calibración de grafos.

Después de la criba, tres rondas de 31 muestras intercalan la finalista
y las dos ramas fijas. El corte debe reducir la mediana al menos un 5 %
y mantener el p95 dentro del 102 % respecto a **cada** rama en cada
ronda. Con `objective(p95)` se exige bajar ambas medidas al menos un 5 %.
Si el corte falla, se elige la segunda rama solo si supera a la primera
con el mismo criterio. Sin calibración o si falla el banco, se usa la
primera. Las cachés de ambas ramas se reinician antes de cada secuencia
del banco. En producción conservan su estado habitual.

Para `rows` se emite una llamada directa o una comparación de la longitud
con el producto del límite por el ancho. En el límite se usa la primera
rama y por encima se usa la segunda, incluso en tamaños no medidos.
El eje de filas no añade sitios a la ABI de `variant`. Verificar
la decisión con `osirc plan --threads=1 examples/optim/dispatch_tuning.osir`.
Usar la misma `OSIRC_CACHE` para recuperar el corte al construir la
biblioteca. Véase el banco contra las políticas manuales.

#### Presupuestos de hilos y L2 por llamada

```osir
tensor project = contract_tensor(specialize(32,64),f32,fuse(bias))
schedule serial { parallel(1) }
schedule pool { parallel(4) }
pipeline one using serial = graph(32) { y = project(x) output(y) }
pipeline many using pool = graph(32) { y = project(x) output(y) }
workload requests { rows(4,256,7,128) }
pipeline by_threads = dispatch(autotune(threads(1,4,2,4),workload(requests)),one,many)
pipeline by_cache = dispatch(autotune(l2(131072,524288,131072,262144),workload(requests)),one,many)
```

En [este ejemplo](../examples/optim/dispatch_budgets.osir) se empareja
cada longitud con el valor que tendrá la consulta en esa llamada. El
primer eje prueba los cortes 1 y 2 de `env.cpu_threads`. El segundo
prueba 131072 y 262144 bytes de `env.cache_l2_bytes`. Todos los ejes
admiten también una lista de filas en línea y `objective(p95)`.
Se exige un presupuesto por llamada, de 1 a 64 hilos o de 1 a
4294967295 bytes. Si se desconoce la distribución futura se puede
dar el mismo valor en todas las llamadas para comparar las ramas fijas.

El proceso temporal aplica cada valor con `osir_rt_env_fijar` tanto
a los controles como a los cortes. Si un presupuesto de hilos supera
la disponibilidad positiva indicada por el runtime, la calibración
falla y se conserva la primera rama. Los valores son consultas del
[entorno](variant.md). No redimensionan la caché física ni sustituyen
`--threads`, `parallel`, la afinidad o los límites del contenedor.
Para extrapolar entre equipos hay que medir en cada CPU.

El binario final consulta el entorno de la aplicación en cada llamada
con corte. Un valor igual o inferior al límite elige la primera rama,
incluido el cero que indica una consulta desconocida. Los dos ejes
de entorno reservan un sitio `variant` por despacho con índices de
rama 0 y 1, incluso con una política fija o sin calibración. Así la
ABI para consultar y forzar ramas no depende del resultado del banco.
La secuencia de presupuestos solo se inyecta en el banco temporal.

En CPU, cuando gana una política fija, el emisor LLVM solicita una
llamada de cola a la implementación ya generada e impide que se copie
el cuerpo de la rama en el despacho. Los ejes de entorno conservan
la consulta y el forzado de rama por la ABI de `variant`. La elección
fija prescinde de leer `env`. Los cortes variables mantienen su política
de compilación. Para medir el coste añadido por un despacho fijo,
se compara con su propia rama en la misma biblioteca y con el mismo
grupo de hilos. Si hay una caché, hay que aislar su estado entre ensayos.

Véase la comparación en Kubernetes.

### Recorrido de filas en CPU

El backend puede descomponer el intervalo de un `par_for` en filas cuando
empieza por un cociente o un resto de su índice con ancho invariante.
Admite el resto calculado como `i - (i / ancho) * ancho`. Cada trabajador
limita la primera y la última fila a su intervalo. El divisor cero solo
atrapa si se ejecuta la división. Las lecturas directas por columna o
índice plano conservan el prefijo válido antes de una trampa.

En sumas densas `f32<ieee754>` con ancho constante entre 65 y 65536,
pasos unitarios y salida privada o disjunta, se pueden llevar ocho filas
independientes a la vez. Se comprueba de antemano cuántos grupos completos
caben en todas las entradas. Cada acumulador recorre sus columnas en el
orden original. Las filas completas restantes usan la misma prueba de límites de una en
una. El bucle comprobado atiende la primera fila que no se pudo demostrar. Los anchos constantes hasta 64 conservan el bucle corto
para permitir la especialización de llamadas pequeñas. El plan indica
qué funciones adoptan cada recorrido. `min` y `max` no redondean, así que
se reparten dentro de cada fila en vez de juntar ocho.

Un producto de matrices `f32` con sumas `ieee754` también puede ir por bloques,
como el de `reassoc`: cada elemento suma en el orden de K y redondea por
separado el producto y la suma, así que da los mismos bits que el bucle. En
ARM64 se decide en cada llamada según las filas, las columnas y K. Con los pesos
ya preparados en paneles de 16 van siempre así. En x86-64 siguen por filas.

La fusión de mapas sobre un temporal privado admite `gamma` anidados
puros sin lecturas comprobadas ni aritmética que pueda atrapar. En la
secuencia `alloc → par_map → freeze → par_for → escape`, una operación
flotante elemental sobre una entrada compartida puede repetirse en una
o dos lecturas del único consumidor. Se exige igualdad de longitudes y
disjunción demostradas. Con otro consumidor, una política explícita o
una lectura que no se pueda sustituir se conserva el temporal.
