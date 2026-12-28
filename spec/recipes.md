# Recetas reutilizables de optimización

Una biblioteca `.osirlib` contiene declaraciones OSIR sin cabecera de módulo.
`--recipes=FICHERO` las incorpora antes del cuerpo del programa. Admite varias
separadas por comas, `--recipes=A,B`, y las une en ese orden: B puede usar los
nombres de A. Los nombres se resuelven en orden de declaración. El perfil de CPU
incluye el contenido de todos los ficheros en su clave.

La [biblioteca de atención](../lib/optim/attention.osirlib) se utiliza así en
Decide.

```osir
module demo.relative v1
specialize db_attention_sme = disentangled(12,64,512)
```

```sh
osirc verify --recipes=lib/optim/attention.osirlib benchmarks/deberta/recipe.osir
osirc plan --threads=4 examples/recipes.osir
osirc tune-cpu --function=batch_dot_f32 --threads=4 --shapes=64x65536 examples/recipes.osir -o rows.profile
osirc build-lib --threads=4 --cpu-profile=rows.profile examples/recipes.osir -o librows.so
```

## Construcciones

El [ejemplo completo](../examples/recipes.osir) combina las diez construcciones.

1. `schedule` agrupa opciones. `tile(M,N,K)` pide bloques de GEMM de hasta
   128 filas, 256 columnas (múltiplo de 16) y profundidad 512. El micronúcleo
   ajusta las filas a su geometría. SME recorre K entera. `parallel(P)` limita
   la función a P hilos (1–64), respetando el máximo de la compilación.
2. `materialize(tile)` permite fusionar cadenas compatibles por bloques.
   `materialize(full)` desactiva esa fusión y la de epílogos del grafo.
3. `layout pesos = panels(16)` da nombre a la representación de
   [pesos preparados](tensor.md). `layout(pesos)` en una contracción genera
   también su función `_prepare`. El ancho debe ser potencia de dos y dividir N.
4. `reduce_state` admite campos de fila independientes mediante `reduce_rows`
   o estados personalizados mediante `blocks(ancho, final, (semilla, paso, combinación), ...)`.
   En este último caso se generan dos bucles ordenados con hasta 16 acumuladores
   f32. Cada paso recibe todo el estado anterior y un elemento. Cada combinación
   recibe el estado global y el parcial del bloque. El último bloque puede ser
   corto. La función final recibe el estado global, inicialmente las semillas.
   El autor escoge las semillas y el orden numérico al definir el bloque.
5. `pipeline` compone grafos tensoriales, cadenas con demanda y atención
   relativa. También admite [E/S por bloques](io.md#pipelines-de-cpu-por-bloques)
   con entrada en memoria, fichero o tubería y salida ordenada.
6. `rewrite` admite ecuaciones verificadas entre grafos, la eliminación
   selectiva de expresiones comunes y el paso de `relative_attention` a
   `tiled_attention`.
7. `reuse(common)` comparte operaciones puras con las mismas entradas y demanda.
   Conserva las proyecciones con pesos independientes. `reuse(last,L)` memoriza
   por hilo la última contracción densa f32 o preparada sin selección ni epílogo.
   Compara los bits de X y W. Cada entrada y la salida deben caber en L elementos
   (máximo 65536). Las formas parciales o excesivas siguen la ruta normal.
   La copia privada de los datos puede durar toda la vida del hilo.
8. `specialize` instancia una `template` con argumentos enteros sin signo o con
   [varios valores a elegir](#constantes-de-una-plantilla-elegidas-midiendo).
   La plantilla contiene una declaración `fn`, `tensor` o `pipeline` llamada
   `result`. Los parámetros se sustituyen como tokens antes de verificar.
9. `autotune` delimita la búsqueda de `tune-cpu` para funciones de filas
   elegibles. Se aplica el perfil mediante `--cpu-profile`.
10. `optimize f using plan` vincula un plan a una función anterior. Para
    transformaciones del grafo o la caché, se escribe `using plan` directamente
    en la declaración antes de expandirla.

`osirc parse` imprime Core expandido. Para conservar las decisiones del
planificador se debe compilar el fuente original con su biblioteca.

### Constantes de una plantilla elegidas midiendo

```osir
template busca(FIJAS, TRAMO) { fn result<T>(...) -> (...) { ... FIJAS:u64<wrap> ... } }
specialize busca_byte = busca(autotune(3, 2, 4), 64)
fn banco<>(w: st<world>) -> (suma: u64<wrap>, w': st<world>) { ... }
```

`autotune(a, b, ...)` como argumento de `specialize` da hasta 16 valores posibles. Vale el
primero: sin perfil se genera lo mismo que con `a` escrito. `osirc tune-cpu --constants
--function=banco programa.osir -o PERFIL` prueba los demás en esta CPU y `--cpu-profile=PERFIL`
los aplica en `plan`, `emit-llvm`, `build-lib` y `build-exe`, antes de expandir la plantilla.
Cada candidata pasa por el verificador, como cualquier programa.

- **El banco lo escribe el autor**, en OSIR y en el mismo fuente. Hace siempre el mismo trabajo y
  devuelve un resumen de lo calculado. Una candidata que atrapa, no compila o devuelve otra cosa
  que la del primer valor se descarta. Eso no demuestra que dos valores sean equivalentes con
  cualquier entrada: la lista solo debe llevar valores que lo sean.
- **Búsqueda:** una constante cada vez, por orden, en dos pasadas como mucho. Pasa el valor cuyo
  mínimo de 15 rondas baja más de un 1 %. La combinación final se mide aparte, en tres rondas de 31
  muestras: tiene que bajar la mediana un 5 % sin subir el p95 más de un 2 % en las tres, o se
  quedan los valores del fuente. Con un hilo se cuenta tiempo de CPU (ciclos en macOS) y con
  más, reloj.
- **Perfil** (`osir-constants-v1`): CPU, hilos, versión de `osirc` y de clang, medidas y valores.
  Sirve para cualquier programa que lleve esa plantilla. Se saltan las constantes que no tenga, y
  se ignora entero si algún valor no está en su lista o si cambian el equipo o el compilador.
- Límites: 64 constantes por módulo, y un perfil de constantes no se combina con uno de filas o de
  grafos en la misma compilación.

`lib/texto/calibra.osir` es un banco completo, para `texto_posiciones`. Sin banco, con el programa
entero y su carga, estas constantes las elige [`osirc optimize`](optimize.md).

## Etapas y reglas de grafo

```osir
stage residual(a,b) = add(a, relu(b))
stage block(a,b) = residual(a, residual(a,b))
rewrite once = relu(relu(x)) -> relu(x)
rewrite common = share(relu, softmax)
schedule compact { rewrite(once, common) }
pipeline run using compact = graph(8) {
    y = block(softmax(x),relu(x))
    gather(y,rows)
}
```

Cada argumento se evalúa una vez, de izquierda a derecha. Las etapas pueden
llamar a operaciones de grafo, capas y etapas anteriores. Cada llamada a una
capa crea parámetros independientes. Todos los argumentos deben usarse.
Se aceptan hasta 32 niveles sintácticos y 1.024 operaciones expandidas por
expresión. La expansión precede a la verificación de anchos y a la propagación
de demanda, de modo que K y V siguen leyendo todas las filas en atención.

## Reglas verificadas de usuario

La [biblioteca de ejemplo](../lib/optim/verified.osirlib) declara tres
transformaciones. Se pueden añadir otras en un fichero de recetas o en el
propio módulo. Por ejemplo, esta regla evita repetir el mismo softmax cuando
ambos resultados alimentan una suma.

```osir
stage twice(v) = add(v,v)
rewrite paired_softmax = add(softmax(x),softmax(x)) -> twice(softmax(x))
schedule simplify_rows { rewrite(paired_softmax) }
```

Para utilizar la biblioteca, guarda este programa como `rows.osir`.

```osir
module demo.rows v1
pipeline run using simplify_rows = graph(8) {
    y = add(softmax(x),softmax(x))
    gather(y,rows)
}
```

```sh
osirc plan --recipes=lib/optim/verified.osirlib rows.osir
```

El plan muestra `rewrite paired_softmax matched 1` y
`eliminated 1 graph operations`. El argumento de `twice` se calcula una vez.
Las variables libres del lado izquierdo se vinculan a nodos del grafo. Las
apariciones de una misma variable deben referirse al mismo nodo, que puede
ser la salida de una capa con pesos. En cambio, las llamadas dentro de la
regla, una vez expandidas las etapas, deben ser puras y sin parámetros:
`relu`, `gelu`, `softmax`, `attention` o aritmética f32. Los grafos admiten
`add`, `sub`, `mul`, `div`, `rem`, `pow`, `minimum`, `maximum`, `fma`, `abs`,
`neg`, `sqrt`, `floor`, `ceil`, `exp` y `log`. Las operaciones unarias se
pueden fusionar con su productor de uso único. Solo un `fma` explícito
solicita un único redondeo en la aritmética estricta.

El compilador comprueba cada declaración, incluso si ninguna política la usa.
Para las ecuaciones directas sin `by` sigue estos pasos:

1. Asigna una identidad distinta a cada variable. Dos llamadas puras reciben
   la misma identidad si coinciden el operador y las identidades de sus
   argumentos en orden. También identifica `relu(relu(t))` con `relu(t)`.
2. Exige la misma identidad en ambas salidas y menos llamadas en el grafo
   derecho. Rechaza, por ejemplo, asociar las sumas de otra forma, permutar
   operandos o sustituir `gelu(gelu(t))` por `gelu(t)`.
3. Busca para cada llamada derecha una operación equivalente ya presente
   en el patrón, en orden topológico. Solo permite redirigir conexiones.
   Si no encuentra esa correspondencia rechaza la regla.

`rewrite(a,b)` ejecuta una pasada por ecuación en el orden indicado.
La coincidencia exige operaciones internas distintas con la misma demanda
de filas y conexiones que mantengan el orden topológico real. Se conservan
los resultados que aún necesitan otras ramas, por lo que las coincidencias
y las operaciones eliminadas pueden diferir. El plan informa de ambas cifras.
Finalmente `share` comparte las operaciones puras solicitadas con entradas
idénticas y la misma demanda. `reuse(common)` las habilita todas.

## Operaciones comunes y leyes automáticas en CPU

En un `graph` f32 sin política, la compilación optimizada para CPU busca
operaciones comunes y simplificaciones demostradas antes de elegir la
[fusión y el reciclaje](#selección-automática-de-temporales-en-cpu). Se aplican
los mismos comandos, exclusiones y prioridades del autor que en esa selección.
El [ejemplo](../examples/optim/auto_rewrites.osir) se inspecciona con
`osirc plan --threads=4 examples/optim/auto_rewrites.osir`.

- Una operación pura sin parámetros puede usar un resultado anterior si
  coinciden operador, entradas en orden, ancho y demanda de filas. Dos
  aplicaciones de una misma proyección, sesgo o normalización con parámetros
  conservan identidades independientes y las posiciones originales de la ABI.
- El compilador incorpora [laws.osirlib](../lib/optim/laws.osirlib) y
  [strategies.osirlib](../lib/optim/strategies.osirlib) y verifica sus pruebas
  en un espacio de nombres privado una vez por proceso. La selección estática ensaya las
  ecuaciones que reducen el número de llamadas del patrón. Son `fold_min`,
  `fold_sum`, `fold_magnitude`, `once`, `square` y `zero_square`. La demostración de
  `fold_min` incluye una expansión intermedia. Las reglas declaradas por
  el autor siguen requiriendo su propia política.
- Tras compartir y tras cada regla aplicada, vuelve a propagar demanda.
  Repite la búsqueda de coincidencias porque una regla puede revelar
  operaciones comunes. Por ejemplo, `softmax(relu(mul(x,x)))` y
  `softmax(mul(x,x))` comparten el producto y la normalización después de
  demostrar que sobra la ReLU. El orden de suma y las reglas IEEE se mantienen.
- El límite es de 4096 nodos, incluida la entrada, y ocho rondas. Solo
  se acepta una reducción estricta del grafo completo que conserve demanda,
  parámetros y orden, sin aumentar los espacios temporales previstos tras
  recalcular la fusión y los últimos usos. Al agotar el presupuesto o fallar
  una comprobación se conserva el grafo inicial con su gestión de temporales.

`auto CPU graph` en el plan indica el cambio de tamaño, las operaciones
compartidas y las reglas aplicadas o el motivo para conservar el original.
La decisión estática no garantiza una reducción de latencia en cada forma.

### Autotune por forma de grafo en CPU

Para elegir por forma en el procesador local se indican la función, el
límite de hilos y las dimensiones de entrada como `ancho x filas`. El
[programa](../examples/optim/auto_rewrites.osir) se escribe sin políticas.

```sh
mkdir -p build
C=target/debug/osirc
F=examples/optim/auto_rewrites.osir
"$C" tune-cpu --function=signs --threads=4 --shapes=8x1,8x1024,8x1025,8x4096 "$F" -o build/signs.profile
"$C" plan --threads=4 --cpu-profile=build/signs.profile "$F"
"$C" build-lib --threads=4 --cpu-profile=build/signs.profile "$F" -o build/signs.dylib
```

El calibrador genera y verifica los candidatos en lotes de hasta ocho
trabajadores según el paralelismo disponible en la máquina. Elimina
duplicados y aplica los límites de tamaño y cantidad en orden de política.
Compila los objetos con varios procesos de Clang y los enlaza en el orden
original. Todos terminan antes de cronometrar una alternativa. El parámetro
`--threads` limita los hilos del núcleo medido. El tiempo de preparación
sigue contando para el presupuesto. La paralelización no introduce ejes
de búsqueda ni cambia los identificadores de política.

Cada perfil cubre una función y hasta 64 formas exactas. El ancho debe
coincidir con `graph(K)`. Rigen los presupuestos de muestra de grafos y
el límite de 4096 nodos. Una política explícita, incluso un `schedule`
vacío o un `optimize` posterior, excluye el grafo. Las reducciones por
filas conservan su propio formato y su espacio de búsqueda.

También se puede medir una secuencia declarada en el módulo. En el
[ejemplo de memoria](../examples/optim/graph_memory.osir) una rama puede
ceder su almacenamiento. En la otra todavía se necesita su valor.

```sh
F=examples/optim/graph_memory.osir
"$C" tune-cpu --function=residual --threads=4 --workload=service --objective=median \
  --cache-dir=build/cache "$F" -o build/residual.profile
"$C" plan --threads=4 --cpu-profile=build/residual.profile "$F"
```

Con `--shapes` se decide por forma. Con `--workload` se mide la secuencia
en orden, incluidas las repeticiones, y se elige una política para todas
sus longitudes observadas. Se respetan la distribución de entrada y la
selección de filas. La calibración siempre se ejecuta fuera de la aplicación.

**Espacio acotado.** `--graph-space` admite cuatro valores acumulativos.

- `classic` compara la política estática y los 16 subconjuntos de operaciones
  comunes, leyes reductoras verificadas, fusión escalar y reciclaje local.
  Prueba un hilo, la mitad del máximo redondeada hacia arriba y el máximo.
- `memory` añade la cesión en último uso con `inplace` y la retención de
  hasta 4 MiB por hilo llamador mediante `buffers`, `workspace` o
  `workspaces`, con y sin cesión. Cruza estas opciones con el original,
  la fusión, las dos simplificaciones juntas y las tres juntas. Prueba
  también el reparto automático, una o cuatro partes por hilo (hasta 64
  partes), grupos de 64 y grupos de 64 con `batch(8192)` en la política
  estática y en la combinación completa con `workspaces` e `inplace`.
- `stages` reproduce la búsqueda por etapas de v2. Añade la negación
  directa de una lectura f32 de la entrada. Se mantiene la barrera de
  redondeo en valores calculados, en particular después de FMA. Se conserva
  IEEE y el orden de las reducciones. No se reconocen nombres de programas.
- `full` es el valor predeterminado. Para filas independientes
  con `softmax`, `layernorm` o una cadena con sesgo y al menos tres
  operaciones añade un único reparto de todas las etapas. Cada núcleo
  ejecuta el grafo en serie sobre un intervalo de filas completas
  (`rows`) o una fila cada vez (`single_row`, ancho de hasta 64 elementos).
  Se prueban una o cuatro partes por hilo, hasta 64 partes. También se
  prueba `single_row` con un hilo. Con una sola fila de ancho pequeño
  puede omitirse el lanzamiento de trabajadores. El cuerpo usa memoria
  privada por trabajador y mantiene el orden de cada reducción.
  Cuando `single_row` usa espacios temporales de tamaño fijo, el emisor
  suma los bytes de todos los grupos redondeados a 16 bytes por grupo.
  Hasta 4096 bytes en total puede colocarlos en la pila del trabajador.
  El plan muestra `memory=row_stack` y la cota `row_stack_bytes`.
  Si se supera el límite o el número de filas varía, se mantiene la
  política de memoria de la candidata.
  La prueba de independencia exige un ancho constante, operaciones
  locales y parámetros de solo lectura de ese mismo ancho. Los trabajadores
  avanzan la entrada y la salida, conservando enteros los vectores de sesgo
  y escala. Se excluyen índices indirectos, proyecciones y atención. Se
  repite la prueba al reconstruir el perfil. Una operación puntual puede
  superar la prueba y conservar la fusión sin reparto adicional.

En la candidata con todas las simplificaciones y espacios de trabajo,
un grafo puro de hasta 256 nodos sin parámetros, atención ni selección
puede explorar un paso expansivo si hay una raíz aplicable. Se reutiliza
`saturate` con las reglas verificadas de la biblioteca, hasta 64 estados
y 32 768 nodos acumulados. Solo se conserva una reducción estricta con la
misma demanda. La extracción determinista permite reconstruir la decisión.

El compilador reconstruye y verifica grafos aislados con la misma ABI.
Deduplica LLVM antes de compilar. Con cuatro hilos se generan como máximo
191 propuestas. `--graph-budget=120000,67108864,192` indica los valores por
defecto en ms, bytes acumulados de LLVM distinto y núcleos. En el modo individual cada invocación
calibra una función. Los máximos son 600000, 268435456 y 256. El reloj se
comprueba entre etapas, sin interrumpir Clang ni el banco. Los bytes acotan
las entradas a compilar, no el RSS. Al agotar un límite se genera un perfil
estático con el motivo y se omite la escritura en caché.

En x86-64, para un mapa simplificado o fusionado automáticamente
sin reservas con dos slices f32
(entrada y salida), el grano base suma el tráfico de ambas. Un bloque
de 2048 elementos ocupa 16 KiB entre las dos, frente a los 4096 elementos
de la política general. En Apple Silicon los mapas de esta clase cuyo
cuerpo solo usa primitivas, constantes, lecturas y escrituras parten de
8192 elementos. Así se evita arrancar otro trabajador por debajo de
16384 elementos. Se conservan las particiones explícitas, los mapas con
índices adicionales, las reducciones y la política de las demás CPU.

En x86-64, las variantes de grafo que el calibrador expande con
`single_row` pueden calcular el máximo de `softmax(mul(x,x))` como un
[máximo de bits sin signo](numeric-semantics.md). La comprobación se
hace sobre el grafo después de aplicar las leyes verificadas. Exige dos
referencias al mismo valor. Un producto de entradas distintas, las
puntuaciones privadas de atención y la compilación sin perfil conservan
el máximo flotante. La calibración y la ejecución expanden la misma
política por filas.

**Medición.** El control debe producir resultados finitos. Se comprueba cada
salida, incluido el signo del cero. Sin carga explícita se usa el intervalo
[-1,1) y en `gather` una de cada cuatro filas desde el final. Para
`--objective=median` se criba con nueve rondas, salvo en `full`, donde
se usan 31. En Apple Silicon se usan 101 en `full` por mediana si se explora
el reparto de una sola fila de hasta 1024 elementos. Para `p95` y
`throughput` se usan 31. En la criba por mediana
con reparto por filas, se valida la mejor opción por etapas y se reserva
otro puesto para el mejor reparto del grafo completo. Si una ejecución
por filas con un solo hilo queda a un 5 % de la mejor, se prefiere esa
ejecución en serie. Para formas de 1 a 1024 elementos de entrada f32, se
admite hasta un 25 % de margen para eliminar el despacho paralelo y un
5 % para reducir el equipo manteniendo el paralelismo. Los dos márgenes
se calculan sobre la mejor mediana por filas. Se prefiere el menor
número de hilos admisible. A igualdad de hilos se usa la mediana más
baja. Estos márgenes solo afectan a la criba. Si gana
`single_row(1)` con varios hilos, se prefiere `single_row(4)`
con los mismos hilos y el mismo cuerpo cuando su mediana no supera en más
de un 5 % la de la ganadora. En Apple Silicon se aplica el mismo
desempate entre `rows(1)` y `rows(4)`. En esa arquitectura, fuera de las
formas pequeñas, el margen para ambos desempates es del 25 % a igualdad
de hilos. Así los trabajadores que terminan antes pueden procesar otros
bloques en equipos con núcleos de distinta velocidad.
En formas pequeñas se mantiene también el
límite del 5 % frente a la mejor mediana original. Este desempate solo
propone una finalista.

Se intercalan los símbolos distintos de la base, el segundo control y la
finalista en tres rondas nuevas. Al calibrar la mediana en `full`, cada
par de ensayos usa un orden aleatorio y su inverso. En Apple Silicon las parejas se
distribuyen por turno entre las tres rondas, sin reutilizar medidas.
Cada ronda conserva una última muestra independiente. En lotes de menos de
ocho llamadas, tras verificar los resultados, se reparten entre las rutas
el destino y el búfer de referencia. Se rota la ruta que escribe sola
y se intercambian los búferes entre pares. Así se reduce el efecto de
medir siempre sobre líneas recién escritas por otro equipo de hilos.
En `full` se usan 101 ensayos por ronda.
Para la mediana de una forma concreta con hasta 131072 elementos
de entrada f32 (512 KiB) se usan 501. El plan muestra
`small_trials` junto a `trials`. El tamaño de la muestra se fija antes
de medir y se mantienen los mismos límites de aceptación y de tiempo.
Cuando se explora el reparto por filas, el segundo control es el mejor
de `stages`. En los demás grafos se elige entre las combinaciones con
reparto automático (`auto_split`), incluida la negación directa. Al
optimizar la mediana se reserva ese control para el mejor núcleo en serie
si su primer cuartil no supera en más de un 5 % la mediana del mejor
reparto automático. Así se vuelve a medir el coste de utilizar varios
hilos frente a un solo hilo, incluso con ruido en la criba. En `memory` y
`stages` se usa `classic` como segundo control. Fuera de `full` se hacen
31 ensayos por ronda. La mediana
debe bajar al menos un 5 % y el p95 puede subir como máximo un 2 % en cada
ronda. En `full` con `auto_split` y objetivo de mediana, para pasar de un
equipo paralelo a otro de menos hilos todavía paralelo se exige también
un 5 % de mejora de p95 en cada ronda de esa comparación. El control de
un solo hilo conserva su criterio habitual. El plan indica esta condición.
Con `p95` también debe bajar el p95 al menos un 5 %. Con
`throughput` se exige además esa reducción en la media. Si el segundo control
supera la base, la nueva debe superar a ambas. Las medidas preceden al
despacho final. Los [objetivos de recursos](#objetivos-de-recursos-en-cpu)
siguen disponibles en las estrategias explícitas.

Al comparar medianas en `full` sin partición del grafo por filas, la criba
usa lotes de hasta 128 repeticiones. Si el segundo control es el núcleo
en serie y la estimación `150000 / WORK` es menor que ocho, la validación
mide una sola llamada o secuencia por muestra. Así se incluye el coste
de activar trabajadores al decidir si compensa paralelizar. Se mantienen
los lotes de la criba al comparar repartos paralelos o cuando se necesita
más resolución del cronómetro.

**Perfil y reproducción.** `osir-graph-cpu-v3` invalida la versión anterior.
Guarda función, espacio, objetivo, carga, identidad de fuente y recetas,
CPU, hilos, compilador y opciones, estadísticas y medidas en ns. La suma
SHA-256 detecta daños. El código de política usa siete bits inferiores para
el grafo (0 estático, 1–72 para simplificaciones y almacenamiento), el bit
128 para la negación directa y el byte alto para el reparto. Solo se admiten
pares de identificador e hilos generables en ese espacio. Se repiten la
decisión, las pruebas de compatibilidad y la verificación de la ganadora
al leer. Un perfil inválido se ignora en su totalidad. `--cache-dir` u
`OSIRC_CACHE` habilitan `graph-shapes-v3`. La clave también incluye formas
y presupuesto. Se omiten entradas dañadas y búsquedas incompletas.

`plan` muestra las decisiones en `autotune CPU`, los descartes, el tiempo,
los límites y las medidas. `transfers` cuenta cesiones previas a la fusión
de LLVM. Una política que las permite puede tener cero. `emit-llvm` y
`build-lib` mantienen la ruta estática y añaden solo las ganadoras privadas,
compartidas entre formas de igual política e hilos. El despacho comprueba
cada longitud, incluidos parámetros, selección y salida. Si varias formas
comparten un núcleo en serie, se puede insertar una llamada con longitudes
constantes para la forma menor, tras las guardas. Se limita a dos slices,
una entrada de hasta 64 elementos y 128 KiB de LLVM incluidos los auxiliares.
Las demás formas de ese núcleo reciben la longitud como argumento, igual que al calibrar.
Otras longitudes usan la ruta estática. Sin ganadoras se omite el despacho.
No se carga el perfil durante la ejecución.

Se utiliza `--cpu-profile` en la compilación optimizada para CPU sin
`--config` ni `--runtime-table`. Véanse las mediciones del primer
selector, la
comparación con memoria y reparto
y la validación en M4 y Lenovo con WSL2.

### Selección conjunta y validación de la biblioteca de CPU

El selector de programa es optativo. Usa la sintaxis de grafos de v1 y
calibra con el compilador de destino. El [ejemplo de dos funciones](../examples/optim/program.osir)
normaliza cada fila, aplica una activación residual y obtiene probabilidades.

```sh
C=target/debug/osirc
F=examples/optim/program.osir
mkdir -p build
"$C" tune-cpu --function=encode,classify --threads=1 --shapes=32x1025 \
  --program-flow=chain --program-calls=1000000 --cache-dir=build/cache \
  "$F" -o build/program.profile
"$C" plan --threads=1 --cpu-profile=build/program.profile "$F"
"$C" build-lib --threads=1 --cpu-profile=build/program.profile "$F" -o build/program.dylib
```

**Contrato de la secuencia.** `--program-calls=N` es el número esperado
de ejecuciones completas. Se admiten de una a ocho funciones distintas,
grafos f32 sin política, objetivo de mediana y formas exactas. Se usa la
misma lista de formas en todas las funciones. Se conservan el orden y las
repeticiones de `--shapes` para evaluar el coste total, con un máximo de
64 invocaciones por secuencia y 33 554 432 elementos de entrada, parámetros,
salida y referencia en el banco. La búsqueda de cada función deduplica las formas.

Con `--program-flow=independent` (por defecto), se ejecuta la lista de
formas de cada función con entradas independientes. Con `chain` se ejecutan
las funciones en orden para cada forma. La salida alimenta la siguiente
entrada sin copia. Deben coincidir las longitudes y el número de filas.
Una selección indirecta solo puede terminar la cadena. Esto describe la
carga de calibración. La aplicación conserva el orden y las llamadas a su
ABI habitual. Las secuencias declaradas con `--workload` y los objetivos
de cola o rendimiento sostenido conservan su calibrador individual.

**Selección.** Una primera búsqueda compara la base, la fusión con reciclaje
y, donde proceda, la ejecución por filas. Se amplía al espacio solicitado
si queda presupuesto. Si la primera opción ya mejora, se evita la segunda
búsqueda cuando el ahorro proyectado es inferior a cuatro veces el tiempo
ya consumido. Este factor solo limita la exploración. El tiempo, los bytes
de LLVM y los núcleos de `--graph-budget` se comparten entre las búsquedas.
El límite temporal se comprueba entre etapas, sin interrumpir subprocesos.

El compilador enlaza el módulo completo y llama a sus entradas públicas
con datos nuevos y posiciones de salida rotatorias. Opcionalmente se indica
un perfil compatible mediante `--previous-profile=FICHERO`. Se contrasta el
despacho con la ruta estática y ese control. Cada serie de 101 muestras
incluye ocho calentamientos previos y orden alterno. En las tres series se
exige una mediana al menos un 5 % menor y un p95 como máximo un 2 % mayor.
Se comprueban todas las salidas por bits, los límites del búfer y las formas
vecinas. Se mide el núcleo directo de una forma descartada en una copia de
diagnóstico cuando está disponible. Se vuelve a enlazar tras retirar formas
y se limita la poda a cuatro pasadas. El último control mide la secuencia
en una sola biblioteca. La temporización incluye el despacho y los
temporales. La preparación de la aplicación se comprueba por separado.

**Amortización.** Se divide el tiempo de selección, incluidas compilación,
preparación y validación, por el ahorro mediano en una secuencia y se
redondea hacia arriba. Cada forma pesa tantas veces como se invoca.
Si el ahorro no es positivo o el horizonte es insuficiente, se conserva
la ruta estática o un perfil previo que haya demostrado mejora.
`plan` informa de `break_even`, tiempos y aciertos de caché, tamaños de
objeto y RSS máximo del proceso de validación. `cold_search_ms` suma los
tiempos originales de búsqueda registrados en los perfiles y
`cache_lookup_us` el tiempo empleado en recuperar los aciertos. La
validación final se repite incluso con caché. Un pase instrumentado aparte
cuenta entradas al grupo de trabajadores y bytes de espacios de trabajo
ociosos en el proceso, incluidos los trabajadores. No se instrumenta la
biblioteca entregada.

**Perfil.** `osir-program-cpu-v1` agrupa entradas de grafo con comprobaciones
individuales. Se reconstruyen las políticas y las guardas con la fuente,
el compilador, la CPU, la afinidad y los hilos actuales. Solo se puede
descartar por separado un miembro porque cada grafo es cerrado y su ABI
estática se conserva. Una cabecera dañada o dos entradas para la misma
función invalidan el grupo. La versión de la clave de grafo cambia por las
nuevas políticas. Hay que recalibrar perfiles locales de grafos anteriores.

### Selección entre implementaciones completas

Una aplicación puede tener ya el producto y la activación fusionados en
una función de bajo nivel. En ese caso la ruta estática del grafo de
activación solo sirve de control dentro del grafo. Para comparar ambas
implementaciones hay que medir también el producto, las llamadas, las
reservas y las copias con la misma entrada y el mismo destino lógico.
La aplicación comprueba la equivalencia, prepara los datos y cronometra
las entradas públicas de cada biblioteca tras enlazarlas.

`osirc tune-trials program` lee los tiempos por la entrada estándar.
La primera columna es la implementación vigente. Cada forma ocupa
cuatro líneas consecutivas, una de cribado y tres de validación con datos
nuevos. En todas las líneas se mantienen el orden de las 2 a 64 columnas
y el número de muestras por columna, de 31 a 4096. Se separan columnas
con `|` y tiempos con espacios. Los tiempos deben ser positivos, finitos
y estar en la misma unidad. Se rechazan grupos incompletos.

Cada alternativa debe ahorrar al menos el 5 % de mediana y aumentar el
p95 como máximo el 2 % en cada ronda de validación de cada forma. Entre
la primera columna y las alternativas que superan los controles, gana
la menor suma de medianas de cribado. En empate se conserva el índice
menor. La salida es ese índice desde cero. El banco carga la biblioteca
correspondiente una vez y mide la aplicación completa. La decisión
externa no modifica el perfil del grafo ni añade un despacho en caliente.
El banco de Decide combina esta
selección con `tune-cpu --program-calls`. La amortización del perfil del
grafo se calcula en la primera etapa. La segunda compara solo los
tiempos que recibe del banco.

## Leyes verificables en bibliotecas OSIR

Una biblioteca puede declarar una identidad, usarla como paso de otra prueba
y elegir qué transformaciones ejecutar. Por ejemplo, en
[`laws.osirlib`](../lib/optim/laws.osirlib):

```osir
law distribute_relu = relu(minimum(a,b)) -> minimum(relu(a),relu(b)) by lattice
law once_positive = relu(relu(a)) -> relu(a) by signs
law positive_min = relu(minimum(relu(a),relu(b))) -> minimum(relu(a),relu(b))
    by laws(distribute_relu,once_positive,once_positive)
rewrite fold_min = apply(positive_min)
schedule compact { rewrite(fold_min) }
```

La demostración distribuye `relu` y elimina dos aplicaciones redundantes.
Solo se genera la expresión final. También se puede escribir `rewrite nombre =
izquierda -> derecha by laws(...)` o ejecutar las fases por separado:

```osir
rewrite expand = apply(distribute_relu)
rewrite fold = apply(once_positive)
schedule phased { rewrite(expand,fold) reuse(common) }
```

En el mismo ejemplo, `expand` pasa de cuatro operaciones a cinco y `fold`
de cinco a tres. Se permiten cambios de igual tamaño, expansiones y ramas
compartidas. Cada pasada visita el grafo que recibió una sola vez; conserva
los productores que otras ramas necesitan. Una sustitución reutiliza los
subtérminos idénticos de su patrón con los mismos operandos y demanda.
La raíz antigua se excluye para permitir expansiones intencionales. El plan indica las coincidencias
y el cambio neto. El autor elige estas secuencias explícitas. El compilador rechaza una expansión superior
a 8192 nodos adicionales respecto al grafo inicial tras una pasada y acota
también el espacio temporal durante la sustitución.

- `lattice` prueba identidades de `minimum`, `maximum` y `relu` para hasta
  12 entradas. Para cada umbral, mínimo equivale a conjunción, máximo a
  disyunción y ReLU a máximo con +0. Se comprueban todas las asignaciones
  booleanas, incluido el umbral aplicado a +0. Se conserva cada posible
  fuente de NaN. Los dos operadores binarios siguen `f32.min` y `f32.max`
  IEEE 754, con propagación de NaN y −0 menor que +0.
- `bits` comprueba cadenas de `neg` y `abs` para ambos signos de la misma
  entrada. Los otros 31 bits quedan intactos, incluso los de un NaN señalizador.
  Por ejemplo, `law magnitude = abs(neg(x)) -> abs(x) by bits`.
- `signs` conserva el orden de las operaciones y elimina ReLU cuando demuestra
  que la entrada solo puede ser +0, positiva o NaN. Propaga hechos por
  `relu`, `add`, `minimum`, `maximum`, `abs`, `mul`, `sqrt`, `floor` y `ceil`;
  reconoce también `exp`, diferencias, cocientes y productos de un término
  consigo mismo, y divisiones entre dos términos de signo no negativo.
  La igualdad es simbólica. Se conserva la distinción entre ambos ceros
  y se impide borrar la operación que silencia un NaN señalizador.
  La expresión `minimum(relu(x),relu(neg(x)))` vale +0 incluso para
  infinitos y ceros con signo, salvo cuando `x` es NaN, en cuyo caso da NaN.
  Se permite eliminar ese sumando cuando el otro término excluye −0,
  negativos y NaN señalizadores y se demuestra que propaga el NaN del
  mismo `x`. Así, `zero_square` simplifica la suma con `mul(x,x)`.
  Un cuadrado de otra entrada no basta. Las demás operaciones mantienen
  su orden sin inferir su signo.
- `laws` aplica hasta 32 leyes anteriores en sentido izquierda a derecha.
  Cada paso transforma el primer término compatible en orden topológico,
  incluidas sus referencias compartidas. La prueba admite 8192 términos
  simbólicos distintos, expande `stage` y puede transformar argumentos de
  `softmax`. Si un paso falla o el resultado difiere, se rechaza la receta.

Las leyes operan sobre expresiones puras. Se pueden usar antes y después
de atención y de capas con pesos mediante variables. La demanda de filas
de las operaciones internas debe coincidir; `attention` queda fuera de
las ecuaciones de `law`. `relative_attention -> tiled_attention` mantiene
su validación específica. Añadir nuevos operadores básicos o métodos de
demostración requiere ampliar el compilador.

## Estrategias reutilizables

La [biblioteca de estrategias](../lib/optim/strategies.osirlib) separa las
leyes demostradas, la búsqueda y la medición. El [ejemplo](../examples/optim/strategies.osir)
usa la misma expresión con dos políticas.

```sh
osirc advise --recipes=lib/optim/strategies.osirlib examples/optim/strategies.osir
osirc plan --threads=4 --recipes=lib/optim/strategies.osirlib examples/optim/strategies.osir
```

```osir
strategy compact_rows {
    saturate(once,square,distribute)
    cost(peak)
    verify(exact)
}
```

Una declaración `strategy` comparte el espacio de nombres de `schedule`.
Se vincula mediante `using` a un grafo antes de expandirlo.
`saturate` recibe hasta ocho ecuaciones verificadas de `rewrite`. Mantiene
una clase de alternativas del grafo completo. Explora en anchura una pasada
por regla y por alternativa, incluso cuando aumenta el coste intermedio.
Dos estados coinciden si conservan la misma secuencia de operaciones, conexiones,
anchos y demanda. Se conserva la primera alternativa en caso de empate.
La búsqueda termina al alcanzar un punto fijo o un límite de 64 grafos,
32.768 nodos acumulados y 8.192 nodos de expansión por encima del original.
Si el original excede el presupuesto se conserva sin cambios. `plan` y la
nota A207 de `advise` indican recorrido, costes y límites alcanzados.

Para `saturate` con coste estático se puede declarar `budget(M,B)`.
M son milisegundos de reloj monótono (1–60000) y B bytes de estados
retenidos (1–67108864). Los límites se aplican por grafo. El reloj se
comprueba entre pasadas de reglas y tras la última. Una pasada ya en curso
puede sobrepasar M. En ese caso se conserva el original. B contabiliza las
capacidades de los vectores, sus nodos, cadenas, conexiones y caminos.
Se excluyen el asignador, los temporales de una pasada y el resto del
compilador. No se retienen duplicados. Si otra alternativa no cabe se omite
y se conserva el mejor estado admitido. Se mantienen los tres límites
estructurales. Con coste estático no se cronometran núcleos.
[Ejemplo](../examples/optim/bounded_search.osir) y
controles.

El coste estático `operations` minimiza llamadas de grafo y desempata por
pico de elementos temporales vivos por fila. `peak` invierte ese orden.
Es una estimación previa a la fusión que excluye entrada y salida. No predice
las reservas físicas de LLVM ni asigna un tiempo a cada operación.

```osir
strategy fast_rows {
    saturate(once,square,distribute)
    explore(registers,temporary)
    workload(mixed)
    cost(median)
    verify(exact)
}
```

Con `median` o `p95` se requiere una carga declarada. El calibrador compara
el original con la alternativa extraída por número de operaciones y con las
combinaciones de esa alternativa con hasta ocho políticas estáticas de
`explore`. Se puede omitir `saturate` si solo se quieren medir políticas.
Se mantienen las comprobaciones y el retorno al original de `autotune`.
`verify(exact)` se aplica también al omitirla. Para alternativas que cambian el
resultado hay que dar [límites de calidad](#límites-de-calidad). Las leyes se demuestran por separado. La comparación de
salidas sintéticas comprueba la implementación y conserva el signo del cero.

### Combinar grafos intermedios y políticas

En [tune_budget.osir](../examples/tune_budget.osir), añadir
`budget(100,1048576)` a una estrategia con `saturate` limita la búsqueda
simbólica a 100 ms y 1 MiB de datos retenidos. Ambos argumentos son
positivos. Los máximos son 60 000 ms y 64 MiB.

Con una carga y coste medido se cruza cada grafo visitado con el
comportamiento por defecto y cada alternativa de `explore`. También se
prueban el original con cada política y los estados de mayor coste
intermedio. Se toman hasta 32 combinaciones en orden de visita, con el
original primero. En el ejemplo se obtienen seis grafos y tres políticas.
El identificador indica estrategia, índice del grafo, índice de la política
y nombre. La selección vuelve a expandir las mismas leyes verificadas.
No se guarda en la caché de decisiones. Sin `budget` se mantiene la
extracción anterior. Con un coste estático se conserva la mejor alternativa
según ese coste.

Las estrategias medidas con presupuesto comparten un máximo por módulo de
192 núcleos distintos, 64 MiB de LLVM acumulado y 120 segundos de calibración.
Se descuenta cada LLVM distinto dentro de cada función antes de escribirlo.
El reloj se comprueba entre etapas. Si se agota el presupuesto se conserva
la base de la función afectada. Las demás estrategias siguen su curso.

La memoria contabiliza las capacidades de nodos, cadenas, aristas y
rutas retenidas. El límite excluye los temporales de cada reescritura y
la sobrecarga del asignador. El reloj se consulta entre aplicaciones de
reglas y antes de extraer el resultado. Una aplicación ya iniciada puede
terminar. Si vence el tiempo o el original no cabe, se conserva la base.
Los límites de la búsqueda se aplican antes del compilador nativo y las
mediciones. `plan` muestra los estados explorados y el motivo de parada.

## Clases de equivalencia y coste por procesador

```osir
law positive_once = relu(relu(x)) -> relu(x) by signs
rewrite once = apply(positive_once)
strategy rows_m4 { egraph(once) cost(cpu(apple_m4)) verify(exact) }
pipeline run using rows_m4 = graph(257) {
    y = relu(relu(x)) output(y)
}
```

`egraph` recibe de una a ocho reglas distintas ya demostradas. Requiere
`cost(cpu(...))` y verificación exacta. Es una búsqueda estática independiente
de `saturate`, `explore` y la calibración por tiempos. El procesador se declara
explícitamente y solo afecta al coste. Se mantienen los perfiles existentes.

El e-graph agrupa expresiones puntuales por igualdad y cierra las clases
por congruencia. Una variable repetida debe pertenecer a la misma clase
en cada aparición. Se conservan el orden de los argumentos, el ancho y la
demanda de filas. La entrada, las proyecciones, los parámetros y las etapas
que mezclan columnas o filas tienen identidad propia. Las ecuaciones se
exploran en ambas direcciones, incluidas expansiones intermedias. Las
inversas que aumentan el número de llamadas solo se ensayan en la primera
ronda para acotar familias como `abs(x) = abs(neg(x))`.

Cada unión guarda su justificación. Antes de extraer se reconstruyen las
clases desde cero, comprobando la congruencia o ambos lados de la ecuación
con la misma sustitución. `plan` y A207 muestran los costes y hasta las
primeras 24 uniones del grafo. El signo `-` identifica la dirección inversa.
La extracción minimiza por clase el coste aditivo, la profundidad y el
identificador, en ese orden. Al comparar con el original cuenta una sola vez
cada productor compartido del DAG extraído. Esta heurística puede omitir el
óptimo global. Solo se acepta una mejora estricta que mantenga los nombres
y el orden de los parámetros y supere una nueva propagación de demanda.

Por búsqueda se admiten 4.096 nodos, 32 rondas, 64 posiciones por ecuación
(variables y llamadas de ambos lados) y 262.144 unidades de trabajo para
recorridos, coincidencias, sustituciones y extracción. Si se agota un límite
o falla la reconstrucción se conserva el original.

| Modelo | Vías f32 | Inicio | División o raíz | Multiplicación entera |
|---|---:|---:|---:|---:|
| `scalar` | 1 | 1 | 12 | 4 |
| `apple_m4` | 4 | 8 | 8 | 4 |
| `avx2` | 8 | 12 | 14 | 3 |

Cada operación puntual cuesta por fila
`inicio + techo(ancho / vías) × (peso + aridad + 1)`. El peso de `abs` y
`neg` es 1, el de `relu`, `minimum` y `maximum` es 3, y el de `exp`, `log`,
`rem`, `pow` y `gelu` es 32. Se aplica la tabla a `div` y `sqrt` y 2 al resto.
Las etapas con identidad propia quedan fuera de la puntuación. Los puntos
estiman trabajo antes de la fusión. La vectorización, las reservas y las
simplificaciones de LLVM pueden alterar la clasificación en tiempo real.

Para una función ya declarada se usa una política explícita sobre enteros.

```osir
schedule offsets_m4 { egraph(wrap,cpu(apple_m4)) }
optimize offset using offsets_m4
```

En cada región se buscan cadenas de hasta ocho operaciones `u32` o `u64`
con `wrap` y literal a la derecha. Se prueban hasta 64 cadenas candidatas
por función. Las intermedias necesitan un único uso y nombre inequívoco,
sin referencias desde pistas. Las sumas, restas y desplazamientos cuestan
un punto. El optimizador sintetiza `a*x+b` módulo 2 elevado al ancho y
desplazamientos para potencias de dos. Comprueba los coeficientes de cada
igualdad y los del resultado. Excluye desplazamientos fuera de rango,
saturación, trampas y lecturas indexadas. `plan` indica el coste de las
cadenas elegidas y resume la primera prueba. `--no-opt` omite esta pasada.
Las estrategias de grafo se aplican antes, al expandir la receta.

El [ejemplo completo](../examples/optim/egraph.osir) y la
[biblioteca de ecuaciones](../lib/optim/egraph.osirlib) se pueden inspeccionar con

```sh
osirc plan --threads=8 --recipes=lib/optim/egraph.osirlib examples/optim/egraph.osir
```

## Sustituciones aproximadas

Una `rewrite` conserva el resultado y necesita prueba. Cambiar una atención
completa por una de ventana, quitar una rama o factorizar una matriz da otro
resultado, y ninguna prueba lo va a autorizar. Eso se declara aparte, con tres
piezas que se combinan. El compilador no conoce ninguna atención de ventana: el
[algoritmo](../lib/optim/approximate.osirlib) y la
[política](../examples/optim/approximate.osirlib) son bibliotecas, y el
[modelo](../examples/optim/approximate.osir) no cambia.

```sh
osirc plan --recipes=lib/optim/approximate.osirlib,examples/optim/approximate.osirlib examples/optim/approximate.osir
```

### Operaciones propias

```osir
specialize window_16 = window_attention(1,1,64,16,16)
operation near16(q: 64, k: 64, v: 64) -> 64 = window_16
operation gate(a: 64, b: 64) weights(t: 128) -> 64 = scale
```

`operation` da a una función Core anterior un nombre utilizable en `graph`,
`stage` y `approximate`. Declara el ancho de cada entrada, la longitud de cada
peso y el ancho de la salida. Todas las entradas tienen las mismas filas. La
función recibe, en orden, un `slice<R, shr, f32<ieee754>>` por entrada y por peso,
un `slice<RY, mut, f32<ieee754>>`, `st<RY>` y, si necesita cerrar temporales con
`region.escape`, `st<world>`. Devuelve los mismos testigos. Se rechaza si:

- las regiones no son una por slice y en el orden de los parámetros;
- pide algo distinto de `disjoint(entrada, salida)`: dos entradas pueden ser la
  misma matriz y las longitudes dependen del número de filas;
- ella o cualquier función a la que llama usa `foreign.call` o `io.*`.

El compilador no supone qué filas lee. Una operación propia calcula siempre todas
las filas y pide todas las de sus entradas, aunque el grafo termine en `gather`;
la selección se hace al final, y `require_selected` sobre ella falla. Las leyes
exactas tratan la operación como una caja sin propiedades.

### Regla y ámbito

```osir
approximate narrow = attention(q,k,v) -> near16(q,k,v)
approximate skip = add(x,gelu(y)) -> x
approximate low_rank = project(x) -> up(down(x))

schedule narrow_all { substitute(narrow) }
schedule first_layers { substitute(narrow, first(4)) }
schedule two_places { substitute(narrow, at(a,b)) substitute(low_rank, last(1)) }
```

`approximate` usa la sintaxis de `rewrite` sin prueba. El lado derecho puede ser
una variable, que elimina las operaciones encontradas, y puede llevar operaciones
con pesos. Los anchos forman parte del patrón: una regla de 64 columnas no toca una
atención de 128. `rewrite`, `saturate`, `law` y `apply` rechazan una regla aproximada, y
`substitute` rechaza una demostrada.

Sin ámbito se sustituyen todas las apariciones. `first(N)` y `last(N)` cuentan en el
orden del grafo. `at(nodo, ...)` nombra declaraciones, también las que expanden una
`stage`, y da error si alguna no coincide. Las sustituciones se aplican en orden y
antes de propagar la demanda y de las leyes exactas, que siguen valiendo sobre el
grafo resultante.

**La firma se conserva.** Los parámetros originales quedan en su sitio, aunque ya no
se lean (`unusedN`), y los nuevos van al final. El mismo llamador y los mismos pesos
sirven para las dos versiones. `plan` indica los nodos sustituidos y los parámetros
sin usar y nuevos; `advise` y `build-lib` avisan con
[A106](advise.md) mientras nadie haya medido el cambio. `dispatch` no admite un grafo
aproximado como alternativa de uno exacto.

### Límites de calidad

```osir
strategy search {
    explore(near,narrow_all,wide_all,linear_all)
    workload(documents)
    cost(median)
    verify(relative(0.05),worst_row(0.2))
}
```

El calibrador compara cada candidato con el grafo original y descarta los que
superan algún límite antes de elegir por tiempo. Las métricas son:

| Métrica | Qué mide |
| --- | --- |
| `max_error(e)` | Mayor diferencia absoluta de un elemento |
| `relative(r)` | Norma del error entre norma del resultado, sobre toda la salida |
| `worst_row(r)` | Lo mismo por fila; cuenta la peor |
| `argmax(p)` | Fracción de filas en las que cambia la columna del máximo |

Una salida con algún valor no finito se rechaza siempre.

Los datos sintéticos no dicen nada de la calidad de un modelo, así que hacen falta
los del autor: `--samples=DIR` con `FUNCIÓN.x.f32` (las entradas de cada tamaño de
`rows(...)`, seguidas), `FUNCIÓN.params.f32` (los parámetros en el orden de la firma; se
omite si no hay) y, con `gather`, `FUNCIÓN.rows.u32`, en binario del equipo. El tamaño
tiene que ser exactamente el que suman las filas de la carga. **Sin datos, o con un tamaño distinto, se conserva el
grafo original** y se explica por qué. La clave de la caché de decisiones incluye el
contenido de esos ficheros.

Una `strategy` con alternativas aproximadas exige un límite, y un límite exige alguna
alternativa aproximada. El límite se cumple sobre los datos que se dan: con otros hay
que medir de nuevo. Un error pequeño en una capa tampoco garantiza el del modelo
entero, que se mide aparte (ejemplo con Qwen3.5).

Límites pendientes: una alternativa de `strategy` no puede añadir parámetros (con
`substitute` directo sí), las operaciones propias no aprovechan la demanda de filas
y solo hay entradas, pesos y salidas f32.

## Cargas para la calibración de grafos

```osir
workload negative {
    rows(1,17,17,128)
    input(x,uniform(-100.0,0))
    repetition(0.5)
    changed_rows(0.05)
}
schedule best { reuse(auto,workload(negative)) }
```

`workload(nombre)` sustituye a `rows(...)` en `reuse(auto,...)` y
`autotune(algorithms(...),...)`. Solo las filas son obligatorias. El banco
genera valores deterministas entre dos extremos f32 finitos ordenados. Los
literales negativos llevan decimal. Sin intervalo conserva la muestra anterior.
En `gather`, `selection(p)` toma el techo de p por el número de filas,
en orden descendente y a distancias uniformes (0 < p ≤ 1).
Sin selección explícita se toma una de cada cuatro, empezando por la última.

`repetition(p)` reparte repeticiones entre llamadas adyacentes de igual
tamaño. En los demás pasos, `changed_rows(p)` conserva todas las filas
comunes salvo una fracción p distribuida uniformemente que se vuelve a generar.
Ambas fracciones están entre 0 y 1. Los valores predeterminados son 0 y 1.

`prefix_rows(k)` copia las primeras k filas entre llamadas sucesivas, incluso
cuando cambia la longitud. Requiere dos o más llamadas y 1 ≤ k ≤ la longitud
mínima. Si hay prefijo, `changed_rows(p)` solo se aplica a las filas comunes
que quedan después. Las filas nuevas siempre se generan. Una repetición
completa tiene prioridad. Sin `prefix_rows` se conserva la distribución anterior.
El [ejemplo con prefijo](../examples/optim/delta_prefix.osir) compara el
grafo de referencia y dos variantes de `delta` con longitudes distintas.

`suffix_rows(k)` conserva las últimas k filas entre llamadas consecutivas,
alineadas por el final aunque cambie la longitud. Requiere al menos dos
llamadas y k positivo. La suma de prefijo y sufijo debe caber en la llamada
más corta. `changed_rows` actúa en la parte común intermedia, alineada por
el inicio. Una repetición completa sigue teniendo prioridad.

`cycle(p)` genera p entradas y vuelve a usarlas en el mismo orden. Cada
llamada a partir de la p+1 debe tener la misma longitud que la de p pasos
antes. Se exige 1 ≤ p < número de llamadas. No se combina con `repetition`,
`prefix_rows`, `suffix_rows` ni `changed_rows`. Por ejemplo, `rows(8,128,8,128)`
con `cycle(2)` alterna dos entradas distintas. Estos campos describen el
banco y no autorizan a omitir ninguna comparación en ejecución.

El [ejemplo de secuencias](../examples/optim/sequence_tuning.osir) incluye
una edición, un ciclo, la [preparación de pesos](tensor.md#pesos-estables-y-dispersos)
y una [suma prefija](tensor.md#prefijos). El barrido por operación
compara también despachos por número de filas con ramas equivalentes.

Las copias se hacen antes de medir. Las opciones describen muestras y no
constituyen hipótesis sobre las entradas del programa. La calibración con
`reuse(auto)` y carga nombrada añade a las nueve políticas originales la
fusión escalar sola y con sobrescritura, sin compartir expresiones previamente.
Véase [workload.osir](../examples/workload.osir).

En la [calibración de ELL](tensor.md#calibrar-distancias-para-ell) se
mantienen los pesos y las columnas entre llamadas. Por defecto, los
índices se generan de forma pseudoaleatoria uniforme en `[0,K)`.
`column_stride(S)` genera en su lugar `idx[j] = (j * S) % K` para el
vector aplanado, con `1 ≤ S < K`. Puede haber columnas repetidas.
Solo afecta al banco. La función compilada sigue leyendo los índices
que recibe. Se rechaza `column_stride` en grafos y `selection` en ELL.
El [ejemplo](../examples/optim/prefetch.osir) usa tres tamaños de lote.

### Calibrar la especialización de CSR y la lectura anticipada

El [ejemplo](../examples/optim/sparse.osir) conserva la firma de
`sparse<csr>` con `x, w, ptr, idx, y`. Una política explícita o seleccionada
por `autotune` puede especializar la longitud de las filas y elegir la
distancia y el vector de una pista de lectura.

```osir
workload batches { rows(1,7,17) sparse_rows(4,4,0,8) column_stride(13) }
schedule fixed { specialize(sparse,4) }
schedule ahead { prefetch(idx,32) }
schedule both { specialize(sparse,4) prefetch(w,16) }
schedule search { autotune(algorithms(fixed,ahead,both),workload(batches)) }
tensor product using search = contract_tensor(specialize(256,4096),sparse<csr>)
```

`specialize(sparse,L)` exige 1 ≤ L ≤ K y se vincula directamente al tensor.
Para la salida o se comprueba `ptr[o+1] == ptr[o] + L` en u64. Si se cumple,
el recorrido tiene longitud constante y comienza en `ptr[o]`. El índice
del término j es `ptr[o] + j` con 0 ≤ j < L, exactamente los mismos términos
del intervalo CSR. Las demás filas mantienen el recorrido general. No se
rellenan filas ni se convierten los pesos. Se conservan duplicados, ceros
explícitos, comprobaciones de columnas y contrato numérico de la reducción.

La calibración compara CSR general con hasta ocho políticas que contienen
una especialización, `prefetch` sobre `x`, `w`, `ptr` o `idx`, o ambas.
Se aplica a filas completas sin epílogo. La carga exige `sparse_rows` con
entre 1 y min(64,N) longitudes entre 0 y K. El banco repite el patrón hasta
cubrir N salidas, con truncamiento del último ciclo. Solo el banco conoce
esta distribución. Las columnas siguen la misma regla que ELL. Si R es la
suma de filas de entrada y M el número de entradas almacenadas, R×K, R×N
y 2M+N+1 se limitan cada uno a 8 388 608 elementos. El trabajo
R×(K+N+M) se limita a 67 108 864.

`osirc plan` muestra tamaños, patrón, alternativas y ganador. La caché de
decisiones de grafos pasa a v3 e incluye la fuente y el entorno de ejecución.
Si no se valida la mejora se mantiene CSR sin pistas. El banco independiente
comprueba todos los resultados con una referencia escalar.

### Invalidación por dependencias

`reuse(dependencies,N)` en un grafo generado conserva una entrada completa
por función e hilo en CPU. N limita los bytes de datos y metadatos de esa
entrada a un máximo de 4 MiB. El mínimo cubre 40 bytes de estado, las
longitudes de las vistas y una palabra por vista. Una llamada vacía o
demasiado grande sigue la implementación ordinaria. Esta opción es
incompatible con una segunda caché de filas.

Se comparan las longitudes y todos los bits de las entradas, incluidos
pesos, claves, valores, filas y posiciones. Se copia el resultado solo si
coinciden todas las dependencias. En `relative_bias` se usa la longitud de
`scratch` y se ignora su contenido, que puede estar sin inicializar.
La memoria propia permite cambiar los datos en la misma dirección entre
llamadas. El coste incluye comparar y copiar. Conviene medir también la
carga sin repeticiones. [Ejemplo](../examples/reuse_dependencies.osir).

### Datos residentes y reparto de mapas

La forma sin tamaño `reuse(device)` limita la residencia a mapas
síncronos dentro de la misma llamada. Exige una entrada compartida que se
lea al menos dos veces y disjunta de toda escritura. Véase el
contrato del préstamo.

`reuse(device,N)` permite conservar entre llamadas una copia propia de la
mayor entrada de solo lectura que quepa en N bytes (máximo 64 MiB).
El runtime comparte una entrada por biblioteca. Antes de usarla comprueba
rangos, solapamiento con la salida, registros externos y disponibilidad del
dispositivo. La ejecución síncrona termina antes de restaurar los punteros.
Cada cambio de contenido marca los datos para su próxima subida.
La contención, el modo por lotes, el modo de copia forzada o un presupuesto
insuficiente conservan la ruta ordinaria. `osir_rt_device_trim()` libera la
entrada. Véase [reuse_device.osir](../examples/reuse_device.osir).

`device_share(P)` solicita del 1 al 100 % del recorrido en GPU. La CPU
procesa el prefijo y la GPU recibe el sufijo entero de cada mapa apto.
Con `device_share(0)` la función se queda en la CPU: sus bucles no
pasan por el reparto entre dispositivos ni leen `OSIR_GPU_PERCENT`.
Sin ella, una función que abre varios bucles lee la variable una vez, y
una que abre uno solo, en cada llamada.
Conviene, junto con `parallel(1)`, en los núcleos pequeños que ya se
llaman desde varios hilos, como los de
[cuantiza.osir](../lib/llm/cuantiza.osir).
Un fallo del dispositivo se recupera en CPU. Se respeta la selección
externa `OSIR_GPU_PERCENT`. En [tune_devices.osir](../examples/tune_devices.osir)
se compara la CPU con 50 % y 100 % de GPU.

```sh
osirc plan --target=auto --threads=4 examples/tune_devices.osir
osirc build-lib --target=auto --threads=4 examples/tune_devices.osir -o /tmp/libtest.so
python3 benchmarks/tensor/device_share.py --compiler target/debug/osirc
```

#### Instrucciones de matrices de la GPU: `mma`

`mma(auto)` pide que los productos de matrices de la función se hagan por teselas con las instrucciones `mma` de una GPU de
NVIDIA o con las matrices de 8 × 8 de una de Apple. No cambia el programa ni lo que se genera para la CPU, y sin la opción no
cambia ningún kernel. Véase [tensor_cores.osir](../examples/tensor_cores.osir). Lo que sigue es para NVIDIA; lo de Apple está
[al final](#mma-en-una-gpu-de-apple).

Vale para un `par_for` que calcula `y[t·n + o]` sumando, con `fold`, productos de un factor que depende de `o` (los pesos) por
otro que depende de `t` (la entrada). Puede haber un `fold` de grupos por fuera y cualquier cálculo alrededor de la suma. Los
factores pueden venir empaquetados: el compilador sigue de qué bit de memoria sale cada bit. Se admiten:

| Factores | Suma | Resultado |
|---|---|---|
| Enteros de hasta 16 bits, con o sin signo | entera `wrap` | los mismos bits que en la CPU |
| `f16` por `f16`; `f32` o bf16 por `f32` o bf16 | `f32<approx(eps=e)>` | cada producto, dentro de `e` |

Un factor de más bits que la instrucción (4, 8 o 16) va en varios planos. Un `f32` entra como suma de uno, dos o tres números
bf16 según `e` (2⁻⁷, 2⁻¹⁵ o menos, y la mitad si los dos factores son `f32`), y tiene que estar entero en su palabra de memoria.
`reassoc` no basta para eso, porque solo da permiso para cambiar el orden. Los infinitos y los NaN salen donde en la CPU: el
elemento con una suma que no es finita, en total o en algún grupo, se repite por el camino normal. Hay una excepción a `e`: los
bf16 no bajan de 2⁻¹³³, y un `f32` de menos de 2⁻¹¹⁰ en valor absoluto puede perder además hasta eso.

Lo que satura o atrapa se conserva. Un `cast` a un entero `sat` o `trap` solo entra en una tesela si el valor cabe siempre, y si
el cuerpo tiene una operación que puede atrapar y que la tesela no haría, el producto va elemento a elemento.

Si el cuerpo divide la fila `t` por un número de fuera `b` (`t / b`, `t mod b`), los pesos pueden cambiar cada `b` filas: es un
**lote**, y ninguna tesela mezcla dos. Los pesos pueden estar guardados por filas o por columnas. Por columnas, cada lectura de
16 bytes sirve a varias filas de pesos, y la tesela lleva un múltiplo de ellas. Véase
[trozos.osir](../lib/llm/trozos.osir), la atención en una función por etapa.

Con `mma(…)` también se reparten los `par_for` que escriben **filas de ancho fijo**: los que sacan su sitio con `e / W` y `e mod W`,
con `W` un número escrito, una potencia de dos entre 32 y 4096 más hasta cuatro columnas sueltas. Cada fila va en un warp, que
calcula de una vez todas sus columnas: los `fold` del cuerpo se reparten entre sus 32 hilos (el que va
dentro de otro ya repartido, no) y lo que sirve a varias columnas se hace una sola vez. Si además hay sumas `f32<approx>` de productos de f16 dentro de un `theta_while`, van 16 filas por warp y
esas sumas salen de las instrucciones `mma`, también cuando los factores de una son el resultado de otra. Así un solo bucle
puntúa, saca el exponencial y suma los valores sin escribir nada intermedio, y con las columnas sueltas deja además el máximo y
la suma de cada fila. Véase [pasada.osir](../lib/llm/pasada.osir).

Las reglas numéricas son las de los productos. Un `fold` solo cambia de orden si es de enteros `wrap`, de máximos o mínimos, o
tiene permiso para ello (`reassoc`, `approx`), y un NaN llega al resultado igual que en la CPU. Lo que no se sabe repartir va
elemento a elemento, y `osirc plan` dice por qué: una cuenta que puede atrapar, un índice que resta y podría dar la vuelta o
que divide por algo de la fila, un bucle cuyo tope cambia dentro de un lote. Lo mismo hace el kernel en una llamada cuyos datos
no van alineados a 16 bytes o cuya salida no son filas enteras. Las formas de `mma(…)` no cambian este reparto.

`mma(DESDE, PESOS, ENTRADA, P, X)` fija una forma: desde `DESDE` filas de entrada, cada warp lleva `PESOS` filas de pesos (de 16
en 16, hasta 256) y `ENTRADA` de entrada (de 8 en 8, hasta 128), y van en un bloque `P·X` warps, `P` grupos de filas de pesos
por `X` de entrada. Se puede repetir hasta ocho veces, con `DESDE` creciente y la primera en 1.
Con `once`, la forma se usa solo si los bloques del producto corren todos a la vez en la tarjeta, tantos por procesador como caben en sus
registros, y ocupan al menos la mitad de esos sitios: con pocos bloques de más, casi todos los procesadores esperan a los que llevan otro.
Si no se cumple va la anterior, que puede empezar en las mismas filas. `bits(4)`, `bits(8)` o
`bits(16)` fija la instrucción. `split` es para los enteros que entran en varios trozos, como una entrada de 16 bits en cuatro
de 4: cada trozo lleva su suma y se juntan al final, en vez de ir todos a la misma. El resultado es el mismo. Pide más registros
y más instrucciones, y a cambio unas `mma` no esperan a otras. `ahead(V)` pide a la caché de la tarjeta los pesos de `V` vueltas más
adelante (`prefetch.global.L2`), y `copy(l2)` o `copy(l1)` copian los de la vuelta siguiente a la memoria del bloque mientras se
calcula esta (`cp.async`), sin pasar por la caché del procesador o pasando por ella. Tampoco cambian el resultado. En una L4 pierden
(docs/44), así que `auto` no las usa; `tune-gpu` las prueba con las formas que ganan.
Con `auto` se parte de las formas medidas en una L4, cada una corriendo seguida, y se recortan las que no caben en los registros o cuyo bloque pasa de los
hilos que admite CUDA con ellos. La dirección de cada fila se guarda en registros si caben, y si no, se calcula en cada vuelta. Con una forma escrita, `osirc plan` avisa de que no cabe, y el runtime usa otra de las que sí.

`osirc plan` dice las formas de cada función, sus instrucciones por vuelta y los registros que estima, o por qué no vale. El
runtime elige la forma en cada llamada según las filas que tocan a la GPU. Si los datos no van alineados a 16 bytes, las
longitudes no llegan o hay menos filas de pesos que las de una tesela, el kernel hace esa llamada elemento a elemento. Las
columnas que sobran de la última vuelta también van así, solo ellas.

`osirc tune-gpu` mide las formas de una función con `mma(auto)` en la GPU de la máquina y guarda las que ganan:

```sh
osirc tune-gpu programa.osir --target=cuda --function=scores --params=dim=4096,n=4096 --budget=300 -o gpu.profile
osirc plan programa.osir --gpu-profile=gpu.profile
osirc build-lib --target=auto --gpu-profile=gpu.profile programa.osir -o libprograma.so
```

`--params` da los `u64` de la función y `--rows` las filas de entrada que se miden. Con lotes, esas son las filas de cada uno, y
`--batches` dice cuántos lotes van. Los tamaños de los datos salen del propio
programa. Descarta las formas que no caben en los registros, mide como mucho `--max-candidates`, sigue con las que quedan a
menos de un 12 % de la mejor con algún número de filas y prueba, con las ganadoras, a traer los pesos por adelantado y otros bloques. Cada una se compara con el
producto elemento a elemento: con enteros, bit a bit; con reales, dentro de su error. Una que no lo cumple detiene la
calibración. Si el cuerpo hace algo con la suma de cada grupo de productos reales no se sabe cuánto puede alejarse, y no se
calibra. Pasado `--budget` no se compila nada más.

El perfil es texto y lleva todas las medidas. Vale para el mismo kernel, compilador y GPU con su controlador: la función puede
estar en otro módulo, con más cosas alrededor. Si no vale, se avisa y se usa `mma(auto)`. No cambia una política con formas
escritas. En una máquina sin GPU de NVIDIA se puede ver el plan que da. `--gpu-profile` admite varios perfiles separados por
comas, uno por función. La calibración en ráfagas con una copia sigue siendo la predeterminada.

- `--input-copies=4` alterna entre copias idénticas de las entradas residentes (1 a 16). Multiplica la
  memoria de entrada. Hay que comprobar que el conjunto supera la caché si se pretende medir pesos fríos.
- `--sustain-ms=1500` calienta por separado cada finalista y la referencia durante ese tiempo (1 a 5000 ms)
  y toma sus muestras seguidas. La primera selección sigue en ráfagas.
- `--min-resident-blocks=2` filtra formas por la estimación de registros y bloques residentes por
  multiprocesador (1 a 16). Conserva las de `auto`. La asignación final de registros depende del compilador de CUDA.

Con varias copias o tiempo sostenido se conserva entre las finalistas la forma de `mma(auto)`
de cada tamaño que haya podido medirse en la primera ronda y que no dependa de `once`.
Se prefiere esa forma si gana al cálculo por elementos y tanto la mediana como el p95
están como máximo un 1,5 % por encima de los de la candidata de menor mediana.
En los demás casos se conserva el criterio de continuidad entre tamaños.

El perfil anota estos parámetros y el plan los muestra. `OSIR_GPU_PROFILE` es su valor por defecto, para quien compila a través de otro, como `osirc install`:
entonces no se avisa de los módulos que no tienen la función.

`OSIR_GPU_COOP` sustituye la política al compilar, para medir: `0`, `auto` o una lista como `1:16x8-1x4,17:64x8-2x4`. Detrás de cada
forma se puede añadir `+aparte`, `+8b`, `+l2`, `+l2x4`, `+copia` o `+copial1`.

Con `+juntas` al final (`+juntas`, `auto+juntas`), los `par_for` por filas que llevan productos de f16 dentro de un `theta_while` tienen otra función, para
cuando se lanzan 256 warps o más. En ella, los cuatro warps de cada bloque (ocho con `+juntas8`) traen una sola vez a la memoria del bloque las filas de
las tablas que leen todos en esa vuelta, aunque unos vayan corridos alguna fila respecto a otros. Si los de un bloque no leen lo mismo, va como sin la
opción. Los bits son los mismos: lo fija `engine/test_juntas.py`. En una L4 pierde entre un 7 y un 10 % con Glimmer, y por eso hay que pedirlo.

##### `mma` en una GPU de Apple

Con Metal vale para un `par_for` que calcula `y[t·n + o]` con un solo `fold`, una suma `f32<reassoc>` o `f32<approx>` de productos de un factor que solo depende de `o`
por otro que solo depende de `t`. Los dos se abren primero y se multiplican después, así que los pesos pueden venir empaquetados de cualquier manera. Lo demás
sigue como sin la opción: enteros, lotes, varios `fold`. Las formas que se escriban son para NVIDIA; aquí las elige el compilador, en cada llamada:

| Filas de entrada | Filas de pesos | Forma |
|---:|---:|---|
| 1, 2, 3 y 4 | cualquiera | ocho hilos por salida, para esas filas |
| 5–6 y 7–8 | menos de 3.072 | las de 3 y 4 |
| 5–8 | 3.072 o más | matrices de 8 × 8, tesela de 64 × 8 |
| 9–16 | 1.024 o más | tesela de 64 × 16 |
| 17–32 | 1.024 o más | 64 × 32, y 128 × 32 desde 3.072 |
| 33 o más | 512 o más | 64 × 64 |
| 9 o más | menos | la de 4 |

**Los mismos bits con cualquier número de filas.** Todas llevan ocho cadenas por salida: la vuelta `p` va a la `(p / 32) mod 8`, y al acabar se suman de dos en
dos. Ese orden no es el de un `fold` sin la opción, así que ponerla o quitarla cambia el último bit. Las teselas con algún número tan pequeño que haya duda se
repiten elemento a elemento, en el mismo orden; con un subnormal de verdad, en la CPU. `simdgroup_multiply_accumulate` suma en cadena y con `fma`, pero Apple no
lo documenta: está comprobado en un M4 (orden_matrices.m), y en otro chip lo diría
`metal_matrix_products_give_the_same_bits_with_any_number_of_rows`. Ejemplo: los productos `_m` de [gguf.osir](../lib/llm/gguf.osir).

El ajuste del reparto requiere un objetivo temporal y una alternativa
explícita con `device_share`. Para guardar la decisión se requiere una
comparación completa. La clave incluye el dispositivo y su controlador,
la configuración de visibilidad y de transferencias y el runtime de GPU.
Con Metal en Apple Silicon se consulta el modelo, el acelerador y la
compilación de macOS. Con NVIDIA se consulta el UUID, la versión del
controlador y la capacidad de cálculo. Si falta la identificación se
vuelve a medir. Cada muestra comienza
sin copia retenida, incluye la preparación y comprueba la salida al terminar
el cronómetro. Se descartan las rutas sin trabajo en el dispositivo y las
recuperaciones en CPU. Con una selección externa o destino CPU se omiten las
alternativas de GPU. La prueba independiente exige una GPU real.

### Calibrar la reutilización entre llamadas

```osir
workload updates { rows(128,128,128,128,128,128) changed_rows(0.05) }
schedule local { delta(rows,8192) }
schedule suffix { delta(append,8192) }
strategy choose { explore(local,suffix) workload(updates) cost(median) verify(exact) }
```

Tanto `strategy` con `explore` como
`autotune(algorithms(local,suffix),workload(updates))` admiten las
políticas de [reutilización entre llamadas](#reutilización-entre-llamadas-por-filas),
incluidas `delta` y `reuse(memo,L)`. La carga debe tener al menos dos
llamadas. Todas las alternativas se validan antes de cronometrar el grafo.
Se requiere una salida completa y filas independientes sin parámetros.
Cada capacidad debe admitir al menos una fila. Una llamada que excede
la capacidad sigue la ruta normal.

El calibrador invalida las entradas antes de cada secuencia, fuera del
tiempo medido. Se cronometra la secuencia completa una vez por muestra
para todas las alternativas. La primera llamada paga la inicialización de
la caché. Solo se permiten aciertos entre las llamadas de la misma secuencia.
La biblioteca final conserva la política ganadora y no exporta funciones de
reinicio. La referencia sin caché siempre compite. El autor debe escoger
una carga representativa. Un cambio en la distribución de las entradas
puede requerir volver a calibrar.

El [ejemplo](../examples/optim/delta_workload.osir) se comprueba con
`python3 benchmarks/delta_workload.py --osirc target/debug/osirc`.
Para comparar las políticas por separado, usa el [banco de cambios por
fila](../examples/optim/delta_policies.osir) y sus controles medidos.
Prueba `delta(rows)` si hay coincidencias dispersas, `delta(append)` si
se conserva el principio y `delta(edits)` si se desplaza el final. Incluye
`reuse(memo)` si vuelven entradas completas no consecutivas. Si los datos
son nuevos o el trabajo ya se evita por otra vía, conserva la referencia
salvo que la comparación completa demuestre una mejora.

## Búsqueda de configuraciones de CPU

```osir
schedule rows {
    parallel(6)
    autotune(widths(1,4,8), threads(1,3,6), parts(1,2,4))
}
```

Cada eje es opcional. `autotune(1,4,8)` equivale a `autotune(widths(1,4,8))`.
Los anchos disponibles son 0 (LLVM), 1, 4 y 8. Los hilos y las particiones por
hilo admiten valores de 1 a 64. Por defecto se prueban 1 y 2 hilos, la mitad
del límite redondeada hacia arriba y el límite, con 1 o 4 particiones por hilo.
Se aplica el menor límite entre `parallel` y `--threads`. Con un hilo se omite
el eje de particiones. Se descartan combinaciones de más de 64 particiones.

En CPU, si no hay un reparto explícito, un `par_for` o `par_map` con
reducciones anidadas puede repartir hasta cuatro partes por hilo. Se mantienen
las filas enteras, el mínimo de filas por parte y el orden de cada reducción.
Esta heurística deja intactas las reducciones entre particiones.

`interleave(0,1,2,4,8)` explora factores de intercalado para reducciones
con permiso de reasociación. Cero conserva la heurística, uno pide una
sola cadena y los demás solicitan iteraciones independientes. LLVM decide
si es legal y rentable aplicar la petición. Al omitir el eje se mantienen
los índices de las configuraciones anteriores.

El conjunto debe contener entre 1 y 128 candidatos antes de filtrar por el
trabajo mínimo de cada forma. La compilación de referencia siempre participa.
El perfil `osir-cpu-v3` usa índices de este conjunto. Hay que volver a calibrar
los perfiles anteriores.

### Afinidad según los grupos de caché L3

```osir
workload batches { rows(4,7,256,257) }
schedule compare { autotune(affinity,workload(batches)) }
pipeline activation using compare = graph(32) { y = gelu(x) output(y) }
```

El grafo compara la planificación del sistema (`system`) con dos políticas.
`l3` prefiere núcleos que compartan la L3 del llamador al iniciar el
reparto. `spread` elige el grupo con menos hilos asignados, contando al
llamador. Ambas prefieren núcleos físicos libres antes de usar hermanos
SMT. Para decidir por p95 se admite `objective(p95)` tras las muestras.
Con una sola L3 visible se mide una sola alternativa al sistema.

Para componer políticas, usa por ejemplo `schedule nearby { parallel(2)
affinity(l3) }` como candidata en `autotune(algorithms(...),rows(...))`.
El atajo `autotune(affinity,rows(...))` conserva el límite de `--threads`.
La referencia gana si una alternativa no supera las tres rondas de
validación. Cada ronda exige reducir la mediana al menos un 5 % y que
el p95 no suba más del 2 %. Con `objective(p95)` también hay que reducir
el p95 al menos un 5 %. Al comparar afinidades se calientan los mismos
trabajadores antes de cronometrar cada alternativa. La medición representa
llamadas repetidas con una política estable. Alternar políticas en ejecución
puede exigir cambiar de nuevo las máscaras de los trabajadores.

```osir
schedule search {
    autotune(threads(1,2,4),parts(1),widths(0,4),affinity(system,l3,spread))
    for_shape(64,65536,threads(2),affinity(l3))
}
optimize batch_dot_f32 using search
```

En una reducción por filas, `tune-cpu` cruza la lista de afinidades con
los demás ejes para más de un hilo. Una afinidad fija se hereda en
`for_shape` salvo que la forma indique otra. No se puede declarar una
afinidad fija y una lista de búsqueda en el mismo nivel. El perfil y la
caché de decisiones que usan este eje dependen de la máscara de CPU, los
grupos L3 y SMT, la cuota de CPU y los límites de hilos del entorno. Si
cambian, vuelve a calibrar. Sin el eje se mantiene el reparto habitual.

El runtime genérico de CPU en Linux consulta la máscara del hilo llamador
y las listas de caché compartida y de hermanos de Linux en sysfs. Solo
cambia la afinidad de sus propios trabajadores. Conserva los límites de
las particiones, los índices y el orden de reducción. El llamador puede
migrar y se vuelve a comprobar su CPU al lanzar trabajo. Se restablece la
máscara al volver a `system`. Sin topología utilizable se deja la elección
al sistema. Si falla la actualización de una máscara, el llamador completa
las particiones. La opción no interviene en las rutas especializadas que
no usan este reparto, ni en el despacho dinámico entre dispositivos.

`osirc plan` muestra `cpu_affinity_requested` para una petición fija y
`affinity` en las variantes por forma que piden una colocación concreta.
En `emit-llvm`, comprueba si el lanzamiento usa `osir_rt_affinity_parts`
o `osir_rt_grouped_affinity`. Véase `examples/optim/affinity.osir`.

### Excepciones locales por forma

```osir
schedule rows {
    autotune(widths(0,4,8), threads(1,2,4), parts(1,4), interleave(0,2))
    for_shape(64,65536,threads(2),parts(2),widths(4),interleave(2))
    for_shape(8,65536,threads(1))
}
optimize batch_dot_f32 using rows
```

`for_shape(dim, filas, ...)` se vincula mediante `optimize` a una función de
filas compatible con `tune-cpu`. La clave exacta compara ambos tamaños de
64 bits antes de entrar al bucle. Hay hasta 64 casos distintos, con tamaños
positivos representables en u32. Cada caso requiere `threads` y acepta un
valor por eje. Al omitir `parts` se mantiene el reparto heurístico; no se
indica con un hilo. El producto hilos × particiones no puede superar 64.
Sin `widths` o `interleave` decide el compilador. Un caso puede quedar fuera de la
cuadrícula de búsqueda: es una elección explícita del autor.

El caso activo tiene prioridad sobre el perfil. Si supera `parallel` o
`--threads`, se omite y se usa el perfil aplicable o la ruta general.
Se rechazan conflictos con `hint.strategy` para la misma forma.
`--ignore-cpu-hints` elimina las excepciones del autor. `plan` indica
`source: author` o `source: profile`. Una receta fijada en el fuente vale
para todas las CPU compatibles: para resultados específicos de un equipo
conviene conservar el perfil local. No se presupone que una forma vecina
tenga el mismo ganador.

### Teselas por forma del producto

```osir
schedule blocks {
    parallel(4)
    tile(48,128,256)
    for_shape(31,17,tile(12,16,8))
    for_shape(128,64,tile(24,64,64))
}
optimize project using blocks
```

En un producto X[M,K] por W[K,N], `for_shape(K,N,tile(m,n,k))`
selecciona bloques por los dos tamaños lógicos del peso. M puede variar.
La comparación usa los 64 bits de K y N en cada producto independiente
que el backend de CPU reconoce como GEMM. Con paneles de 16 columnas,
N es el número de columnas del resultado. Por ejemplo, 48 paneles
corresponden a N=768. No se incluyen los lotes en N.

Se admiten hasta ocho pares distintos de enteros positivos u32 por
política. Las teselas tienen las mismas restricciones que `tile`. Para
las demás formas se conserva el bloque general. El límite de hilos rige
para todas las formas. Los casos se muestran en `plan` bajo `gemm_shapes`
y se suprimen con `--ignore-cpu-hints`. Las guardas de límites, alias,
desbordamientos y reservas siguen aplicándose antes de usar los bloques.
El orden de K sigue siendo el del producto original por bloques.

Las cadenas fusionadas, AMX y los bucles que no se convierten a GEMM
mantienen sus rutas habituales. Esta opción es estática y no se combina
con las variantes de filas, `autotune` o `tiled_attention`. Los perfiles
de `tune-cpu` conservan sus identificadores. El [ejemplo ejecutable](../examples/optim/gemm_shapes.osir)
admite tamaños dinámicos. Para una elección local se puede generar un
fuente con tiles_cpu.py.

### Selección automática de temporales en CPU

En un `graph` f32 sin política, `osirc` decide al compilar si conviene
fusionar operaciones puntuales y reciclar los temporales restantes.
El [ejemplo](../examples/optim/auto_temporaries.osir) se inspecciona con
`osirc plan --threads=4 examples/optim/auto_temporaries.osir`.

1. La expansión ordinaria ya une epílogos unarios. Tras propagar la demanda,
   cuenta los temporales, incluidas las copias compactas de `gather`, y
   calcula cuántos espacios de almacenamiento requieren tras el último uso.
2. Si hay operaciones puntuales contiguas y queda algún temporal, prueba
   también la expansión de `reuse(scalars)` con los mismos límites de forma,
   demanda y consumidores. Vuelve a calcular los usos y el reciclaje.
   Escoge la fusión si elimina al menos un temporal y no aumenta el número
   de espacios respecto al reciclaje de la expansión ordinaria.
3. En la expansión elegida aplica `reuse(buffers)` solo cuando hay un
   espacio privado compatible ya libre. La verificación de Core y las
   exclusiones de cadenas de LLVM siguen vigentes. No activa `inplace`,
   retención entre llamadas ni cambios de orden aritmético.

La decisión es estática. Optimiza el número de temporales y reservas
previstas, sin estimar latencia ni ejecutar datos de prueba. En `plan`,
`auto CPU temporaries` muestra el cálculo previo a la fusión de cadenas.
La línea `heap sites in emitted LLVM` cuenta los sitios de reserva
emitidos por el backend para la función, con ceros o sin ellos. Pueden diferir si una cadena
reclama temporales que participaban en el reciclaje.

Se aplica en `plan`, `emit-llvm`, `build-lib` y `build-exe` para CPU,
sin `--baseline`, `--no-opt`, `--config` ni `--runtime-table`. El Core
canónico de `parse` y el análisis de `advise` conservan la expansión
del fuente. Una vinculación explícita con `using` u `optimize` prevalece.
Para fijar el comportamiento anterior en un control se puede declarar
`schedule control {}` y usar `pipeline f using control = graph(...)`.
La calibración explícita de `reuse(auto,...)` conserva su referencia sin
políticas añadidas. Al reproducir su decisión, el compilador mantiene las
optimizaciones inferidas en los demás grafos del módulo.

### Reutilización de memoria temporal

```osir
schedule workspace { reuse(common) reuse(buffers) }
pipeline run using workspace = graph(8) {
    a = add(x,x) b = mul(a,x) c = sub(b,x)
    d = add(c,a) e = mul(d,x) y = add(e,x) output(y)
}
```

`reuse(buffers)` permite al backend LLVM compartir almacenamiento entre
temporales privados de un grafo durante una llamada. La expansión asigna
después del último consumidor un espacio libre con las mismas filas y
ancho. Si no lo hay, acepta el menor ancho literal suficiente para esas
mismas filas. Los anchos dinámicos exigen coincidencia exacta. Solo participan resultados de `par_for` que escriben
todos sus elementos antes de `freeze`. Se conservan las comprobaciones de
longitud y se libera cada reserva física una vez. No hay memoria retenida
entre llamadas ni se cambia la inicialización de `region.alloc` de usuario.

`plan` muestra los candidatos antes de la fusión. El backend excluye las
reservas diferidas y las interiores a cadenas fusionadas del reciclaje y
del bloque persistente. Las reservas externas mantienen su orden respecto
a la cadena y pueden seguir compartiendo espacio. Para ver las reservas reales
usa `emit-llvm`. `reuse(common)` evita cálculos duplicados y se puede
combinar con `reuse(buffers)`. `reuse(last,L)` sigue siendo una caché de
resultados para contracciones.

### Reutilización entre llamadas por filas

En CPU, con optimizaciones activas, un grafo f32 sin parámetros con
`output` y filas independientes puede conservar copias privadas por función
e hilo. `L` limita los elementos de una entrada (1 a 65536, al menos una
fila). Se comparan los bits, incluidos signo de cero y carga de NaN.

- `reuse(partial,L)` compara filas en la misma posición y recalcula los
  tramos contiguos que cambiaron desde la última llamada admisible.
- `reuse(prefix,L)` deja de comparar al encontrar la primera diferencia
  y recalcula desde esa fila hasta el final.
- `reuse(incremental,L)` identifica un prefijo y un sufijo sin solapamiento
  entre dos versiones. Reutiliza el sufijo incluso cuando se desplaza por
  una inserción o eliminación. Recalcula solo el intervalo intermedio.
- `reuse(memo,L)` compara longitud y contenido completos con cuatro entradas
  y sustituye por turno en cada fallo.

Las tres primeras políticas reservan 8L bytes y la cuarta 32L, más 40 bytes
de control. Las copias duran hasta el fin del hilo. Las llamadas vacías,
incompletas o demasiado grandes siguen la ruta original sin actualizar
la caché. El caso general excluye `gather`, atención y, por omisión, los parámetros. Estas políticas se eligen
explícitamente: si cambia toda la entrada pueden costar más que recalcular.
Ejemplo: `examples/reuse_partial.osir`.

El tercer argumento opcional de `reuse(prefix,L,P)`,
`reuse(incremental,L,P)`, `reuse(partial,L,P)` y `reuse(memo,L,P)` permite
parámetros f32 en grafos de filas independientes. P limita la suma de
elementos de pesos, sesgos y parámetros de LayerNorm entre 1 y 65536.
Se requiere la misma anchura en entrada y salida. Se aceptan proyecciones
densas y preparadas de forma fija dentro del presupuesto de grafo.
El almacenamiento adicional por hilo es de cuatro bytes por elemento
de parámetros. Se comprueba cada longitud y se comparan todos los bits
antes de reutilizar filas. Un cambio invalida todas las entradas y renueva
las copias. Las formas incompletas, tamaños distintos a los declarados o
llamadas fuera de capacidad ejecutan el cálculo original sin consultar
ni actualizar la caché. Las políticas se pueden incluir
en `autotune(algorithms(...),workload(...))` para secuencias con parámetros
estables. La calibración sintética no representa cambios de pesos.
[Ejemplo](../examples/reuse_parameters.osir) y mediciones.

**Dependencias entre filas.** En grafos con `attention` se admite
`reuse(memo,L)` o `reuse(memo,L,P)` con `output` del mismo ancho. Se exige
igualdad de toda la llamada, incluidas todas las claves y valores. Un cambio
de parámetro invalida las cuatro entradas. Si cambia una fila de entrada
se busca la matriz completa entre las cuatro copias. Un fallo obliga a
recalcular todas las consultas. Se rechazan prefijos y actualizaciones parciales.

La [máscara de sesgo relativo](tensor.md#sesgo-de-atención-relativa-con-consultas-seleccionadas)
con `gather` admite explícitamente `reuse(memo,L)` en CPU. L limita la suma
de elementos de P2C, filas, C2P, posiciones y salida por entrada. Se
verifican las longitudes y todos los bits de las cuatro entradas. La
expansión solo usa la longitud de `scratch`, que debe coincidir con la de
salida. Las cuatro copias reservan 16L bytes y 168 bytes de control por
función e hilo. Una llamada vacía o fuera de capacidad sigue el original.
Esta excepción corresponde únicamente a la expansión cerrada de
`relative_bias`. Se mantienen los requisitos de memoria y alias de su ABI.
[Ejemplo](../examples/optim/attention_memo.osir) y
control de cambios y coste.


### Sobrescritura de temporales privados

`schedule compact { reuse(inplace) }` incluye el reciclaje local de
`reuse(buffers)`. Además, un mapa puntual puede tomar el almacenamiento
de un operando privado de igual forma en su último uso. Cada iteración lee
sus operandos antes de escribir en el mismo índice. Se respetan las ramas
con consumidores posteriores. No se sobrescriben entradas del llamador,
pesos, ni operandos leídos mediante índices indirectos. Se puede combinar
con `reuse(buffers,N)` para retener el bloque y con `reuse(scalars)`.
Se puede fijar explícitamente, medir con `autotune(algorithms(...))` o
[calibrar sin política](#autotune-por-forma-de-grafo-en-cpu).

### Reutilización de valores escalares

```osir
schedule compact { reuse(common) reuse(scalars) reuse(buffers,2097152) }
pipeline run using compact = graph(8) {
    a = add(x,x)
    b = mul(a,x)
    c = sub(a,x)
    y = fma(a,b,c)
    output(y)
}
```

`reuse(scalars)` genera un único `par_for` para grupos de hasta 64
operaciones puntuales consecutivas con el mismo ancho y demanda de filas.
Cada nodo se calcula una vez por elemento. Sus consumidores leen el mismo
valor escalar, incluso cuando hay ramas que después vuelven a unirse.
Solo el último resultado del grupo puede tener consumidores posteriores.
Si un valor sigue vivo al cruzar el límite, se conserva su matriz.
El backend decide qué valores caben en registros. Se conserva el orden de
los operandos y el redondeo de cada operación, incluido `fma` explícito.

La fusión admite aritmética puntual, `relu`, `gelu` y `bias`. Cada sesgo
mantiene su propio parámetro y su posición en la firma. GELU usa la misma
aproximación que el grafo original. Las proyecciones, la atención, la
normalización por capa y `softmax` delimitan los grupos.
Primero se aplican las reescrituras y `reuse(common)` si se solicitan.
Después se pueden reciclar con `reuse(buffers)` los temporales restantes.
`materialize(full)` es incompatible con `reuse(scalars)`.

Para un grafo completo en un solo grupo de dos o más operaciones con
`gather`, el bucle lee directamente los índices y la entrada, conservando
orden, repeticiones y comprobaciones de acceso. Véase `examples/reuse_rows.osir`.
`plan` muestra cuántos resultados intermedios quedan como escalares.

### Reutilización entre llamadas y selección al compilar

```osir
schedule local { reuse(buffers) }
schedule retained { reuse(buffers,2097152) }
schedule compare { autotune(algorithms(local,retained),rows(4096)) }
schedule automatic { reuse(auto,rows(4096),bytes(2097152)) }
```

`reuse(buffers,N)` agrupa las reservas físicas de la forma simbólica
más frecuente en un bloque. Las demás conservan la reutilización local.
Cada hilo llamador del runtime conserva como máximo un bloque inactivo de
hasta N bytes de datos (de 1 byte a 64 MiB).
El límite es de retención: una llamada mayor usa memoria transitoria.
Un bloque prestado queda fuera de la caché incluso durante llamadas
anidadas. El hilo puede liberar el bloque inactivo con
`void osir_rt_scratch_trim(void)`; al terminar el hilo también se libera.
Solo se reutiliza el almacenamiento, nunca se presupone su contenido.

Los búferes internos de los productos (paneles y bloques de una cadena) se
reutilizan siempre, sin pedirlo. Con varios hilos salen de una caché del
proceso. Con uno, de otra del hilo que llama: hasta cuatro bloques de 128 MiB
como máximo, que se liberan al terminar el hilo o con `osir_rt_scratch_trim`.
El LLVM de un hilo se puede enlazar sin `runtime/osir_rt.c`; entonces cada
llamada los pide con `malloc`.

`reuse(workspace[,N])` usa el mismo bloque compartido entre funciones y
el mismo límite de retención (4 MiB por defecto). Agrupa los temporales
de ancho literal con el mismo número simbólico de filas, aunque sus anchos
difieran. Elige el grupo con más reservas físicas y suma sus anchos. Si
solo hay anchos dinámicos, aplica la regla de `reuse(buffers,N)`.
El tamaño del bloque se comprueba antes de calcular los desplazamientos.
Véase `examples/reuse_workspace.osir`.

`reuse(workspaces[,N])` agrupa todas las formas compatibles del grafo.
Agrupa anchos literales solo cuando coincide el número simbólico de filas.
Para anchos dinámicos exige igualdad de las dos expresiones de tamaño.
Cada bloque tiene un propietario y un desplazamiento independientes. La
fusión descuenta los temporales que desaparecen antes de calcular el tamaño
de cada reserva. El cálculo del tamaño conserva las comprobaciones de
desbordamiento. El límite N sigue siendo de retención por hilo para el
conjunto. El runtime conserva como máximo un bloque inactivo del conjunto,
incluso al devolver varios grupos al terminar una llamada. La memoria viva
durante la ejecución puede superar N. También participa en la
[calibración de grafos sin política](#autotune-por-forma-de-grafo-en-cpu). Véanse [ejemplo](../examples/reuse_workspaces.osir)
y mediciones.

`reuse(auto,rows(R)[,bytes(N)])` prueba el original, `reuse(common)` y
esta última política combinada por separado con `reuse(scalars)`,
reciclaje local o persistente (4 MiB por defecto). Una sexta alternativa
combina `reuse(common)`, `reuse(scalars)` y reciclaje persistente.
Se añaden tres combinaciones con `reuse(common)`: sobrescritura local,
espacio de trabajo compartido y espacio compartido con sobrescritura y
fusión escalar. Las nueve políticas incluyen la original.
Para elegir otras combinaciones, `autotune(algorithms(...),rows(R))`
acepta hasta ocho políticas distintas declaradas antes, sin calibración
anidada. La selección ocupa su propio schedule. Se puede usar `rows(1,128,4096,129,1)` en ambas formas: de 1 a 16
llamadas por secuencia, cada una de 1 a 1048576 filas. Repetir un tamaño le
da más peso. Se comprueba cada salida y se miden mediana y p95 del tiempo
de la secuencia completa, sin exigir una victoria por tamaño. Hay un único
ganador para todas las formas. Los límites de 8388608 elementos y 67108864
elementos sumando los nodos se aplican al conjunto de muestras.
Véase `examples/reuse_sizes.osir`. Se admiten grafos f32 con `output` o `gather`, proyecciones densas
o preparadas, sesgos, normalización por capa, atención, GELU y softmax.
Cada parámetro tiene datos sintéticos propios en el formato de consumo;
la medida excluye la preparación de pesos. Se permiten hasta 64 vectores
o matrices de parámetros y 8388608 elementos de parámetros en total.
La cota de trabajo incluye los productos K×N por fila y las matrices
cuadráticas de atención. Se excluye `relative_bias` por su firma específica.
Para `gather`, R es la longitud de entrada y se selecciona una de cada
cuatro filas, desde la última hacia la primera. La muestra sirve para
calibrar; las llamadas posteriores conservan sus propios índices.
Véanse `examples/reuse_auto.osir`, `examples/reuse_activations.osir`
y `examples/reuse_attention.osir`.

El calibrador aísla el grafo con las funciones auxiliares generadas en su
expansión. Compara el LLVM con nombres uniformes y mide una vez cada texto
distinto. El diagnóstico `distinct kernels K/N` cuenta implementaciones y
políticas, incluida la original. Si K es 1, se conserva la original sin
compilar ni ejecutar el banco temporal.

En CPU, `plan`, `emit-llvm`, `build-lib` y `build-exe` compilan y ejecutan
un banco temporal con Clang en el equipo de compilación. Se excluyen
`--baseline`, `--no-opt`, `--config` y `--runtime-table`. Tras verificar
las expansiones se comparan las salidas finitas, incluido el signo del cero.
Se criban nueve medidas y se valida la finalista en tres rondas de 31 pares:
en cada ronda la mediana debe bajar al menos un 5 % y el p95 no debe
superar el 102 % del original. Ante un fallo se conserva el original.
Con `objective(p95)` al final de `reuse(auto,...)` o de
`autotune(algorithms(...),...)`, se cronometra una secuencia por muestra.
Se ordenan 31 muestras por candidato y se elige por el percentil 95
(posición 30, contando desde 1). Las tres rondas independientes exigen
una mejora mínima del 5 % tanto en mediana como en p95. Véase
`examples/reuse_p95.osir`.

Con `objective(throughput)`, o `cost(throughput)` dentro de una estrategia
con `explore`, se maximiza el número de secuencias completas por segundo.
Todas las alternativas realizan la misma carga. El banco elige el menor
tiempo medio de 31 muestras, sin recortar los valores extremos. El tiempo
se expresa en ns por secuencia, de modo que la tasa es 10⁹ divididos por
la media. Se conserva el agrupamiento de las muestras del objetivo de
mediana y se reinician las cachés entre secuencias independientes. En cada
una de las tres rondas de validación la media y la mediana deben bajar al
menos un 5 % y el p95 puede subir como máximo un 2 %. Un reparto debe
superar a las dos ramas fijas. El informe muestra mediana, p95 y media en
ese orden. Solo se mide el núcleo en CPU, sin colas, E/S ni transferencias
a otros dispositivos. Véase `examples/reuse_throughput.osir`.

### Objetivos de recursos en CPU

Las mismas posiciones admiten `binary_size`, `peak_memory` y `energy`,
tanto en `objective(...)` como en `cost(...)` con `explore`. Se selecciona
la mediana más baja entre las rutas con resultados correctos. La finalista
debe reducir el recurso al menos un 5 % en cada comparación y superar las
pruebas de mediana y p95 del objetivo ordinario. Se compara también con
ambas ramas fijas en un reparto. Se conserva el original si no hay medida
fiable. Véase `examples/reuse_resources.osir`.

* `binary_size` mide en bytes el objeto compilado por Clang con `-O3 -fPIC`
  y los flags de arquitectura locales. Se usa el mismo nombre de fichero
  y símbolo para cada núcleo sin las funciones de reinicio del calibrador.
  La medida es única, repetida en el informe para los tres controles.
  No incluye enlazado, runtime ni tamaño de la aplicación.
* `peak_memory` consulta el máximo en tres procesos nuevos por política,
  alternando el orden. Se usa `getrusage(RUSAGE_SELF).ru_maxrss` en bytes
  en macOS. En Linux se convierte desde KiB el campo `VmHWM` de
  `/proc/self/status` para excluir el máximo del lanzador. Cada proceso comparte el
  mismo ejecutable del banco y ejecuta una secuencia de una sola política.
  Incluye proceso, entradas, pesos y salidas. Las diferencias pueden
  quedar ocultas por el coste de arranque o la granularidad de página.
* `energy` requiere que el operador indique mediante `OSIR_ENERGY_UJ` la
  ruta de un contador acumulativo en microjulios, legible como un número
  decimal. Hay tres rondas por política. Tras calentar se divide el
  incremento por las secuencias completadas en una ventana de 100 ms o
  un millón de secuencias. Incluye la actividad ajena que mida el sensor.
  Si el contador falta, retrocede, no avanza o da un valor no finito se
  conserva la referencia. Para evitar mezclar sensores o cargas, se omite
  la caché de decisiones para este objetivo. El programa OSIR no escoge
  el fichero del contador.

El diagnóstico de cada compilación indica su selección; puede variar con
la carga. Se emite una sola implementación para todas las formas. Para una
compilación reproducible, fija la política ganadora explícitamente. Los
perfiles por forma de `tune-cpu` siguen siendo independientes.

La decisión de `peak_memory` se vuelve a medir en cada compilación porque
el proceso puede ejecutarse con límites y presión de memoria distintos.
`binary_size` mantiene la caché vinculada al compilador y las opciones.

### Caché de decisiones

`OSIRC_CACHE=DIR` (o `--cache-dir=DIR` al construir una biblioteca) conserva
en `DIR/graphs-v1` el índice de la política seleccionada y una suma de
comprobación. La clave incluye fuente, recetas, función, opciones, hilos,
compilador, runtime y la CPU y características que identifica Clang. Un
registro dañado se ignora. Sin caché se vuelve a medir. Para recalibrar
tras cambiar la carga, usa un directorio nuevo. Un acierto se indica con
`decision cache hit`; la política se vuelve a expandir y verificar.

## Atención relativa

`relative_attention(H,D,B)` usa Q, K, V e Y por filas de H×D elementos f32.
PK y PQ se preparan como [H, B/16, D, 16]. La tabla de índices u32 tiene
2L−1 entradas para L filas. El orden de argumentos es Q, K, PK, PQ, índices,
V, Y y escala f32. Cada slice se pasa con su longitud en elementos.

[El ejemplo de calibración](../examples/optim/relative_tuning.osir) compara
el original con teselas declaradas por el autor mediante
`autotune(algorithms(...),rows(...))`. Se permiten alternativas de
`tiled_attention` con límite de hilos e intercalado de softmax. Cada L
es una longitud completa. Solo se admiten secuencias de longitudes sin
otros campos de distribución. El banco genera Q, K y V independientes,
comparte PK y PQ y centra los índices en B/2, saturados entre 0 y B−1.
Usa escala √(3D) y comprueba todos los bits de Y. Una sola decisión se
aplica a la secuencia completa. Las demás formas conservan su ejecución
general con la política elegida. La suma de 2LHD(L+B) se limita a
67.108.864 y se admiten hasta 8.388.608 elementos de K, V, PK y PQ
juntos y otros tantos de temporales por llamada.

En un schedule con `rewrite` a `tiled_attention`, la opción local
`interleave(softmax,4)` solicita a LLVM desenrollar el bucle de exponenciales
por grupos de cuatro vectores. Se admiten 2, 4 y 8. En la ruta SME elegible
se calcula primero el máximo de la primera fila de la tesela. Después, el
bucle combina el softmax de la fila anterior con el sesgo y el máximo de
la actual. La última fila termina por separado, incluso si es la única.
Cada fila mantiene el orden de acumulación y solo suma las columnas válidas.
El factor de desenrollado cuenta vectores, no filas. El plan muestra
`softmax_interleave_requested` para la solicitud y
`relative_attention_overlap: previous_row_softmax` cuando se aplica.
Sin la opción se completa una fila cada vez y LLVM decide el desenrollado.

Con `materialize(tile)` hay dos implementaciones de CPU. Se seleccionan
por la tesela del autor, con los productos automáticos habilitados.

| Tesela | Condiciones | Campo `relative_attention` del plan |
|---|---|---|
| `tile(32,32,K)` | SME de 512 bits, D múltiplo de 32 hasta 128 y al menos 32 cubetas | `sme_32x32` |
| `tile(6,16,K)` | D múltiplo de 16 hasta 128 | `vector_6x16` |

La [receta vectorial](../lib/optim/attention_vector.osirlib) usa el producto
FP32 de 6×16, sin extensión de CPU obligatoria. Cada trabajador procesa
cabezas independientes. Empaqueta K y V, conserva seis filas de puntuaciones
y recorre la dimensión de reducción completa. K en la tesela no trunca esa
reducción. La memoria temporal por trabajador es de
`redondear_arriba(L,16) × (2D+B+22) + 6(B+16)` elementos f32, aparte de
los pequeños temporales del micronúcleo. La salida debe ser disjunta de
todas las entradas. `interleave(softmax,N)` solo se admite con la tesela SME.

Con índices no monótonos se calculan todos los paneles. Antes de escribir se
comprueban longitudes e índices. Las entradas no admitidas por la ruta rápida
usan la expansión Core con sus comprobaciones, incluida la máscara de los
índices. Si la forma o la máquina no permite la tesela, el plan indica
`core`. Los productos
y la reducción de softmax permiten reasociación. Se comprueba la equivalencia
de decisiones y se informa también de la diferencia de probabilidades.

Compilación y medición de Decide.

## Movimiento de escalares y reparto por rangos

El [ejemplo ejecutable](../examples/optim/motion.osir) separa las dos
políticas. Se pueden combinar en una función con `optimize f using nombre`.

```osir
schedule move { hoist(scalars) sink(scalars) rematerialize(scalars) }
schedule rows { parallel(4) partition(8) group(64) batch(8192) }
```

Tras la verificación se recorren bucles y ramas anidados desde dentro.
Se admiten cadenas de operaciones enteras y booleanas con operandos visibles
de definición única y literales. Esto incluye `add`, `sub` y `mul` con
`wrap` o `sat` explícitos, mínimos, máximos, comparaciones, operadores
lógicos y conteos de bits. Cada cálculo es total, incluso si se adelanta
desde un bucle de cero iteraciones. Un índice externo puede ser invariante
en un bucle interior y sigue dentro de su propio bucle. Se excluyen cargas,
llamadas, división, operaciones que puedan atrapar, flotantes, nombres
repetidos y valores citados en pistas.

* `hoist(scalars)` adelanta esos cálculos al punto justo anterior al bucle
  `theta_while`, `theta_seq`, `par_for`, `par_map`, `par_map_reduce` o `fold`.
* `sink(scalars)` retrasa el cálculo hasta la única rama de `gamma` que
  consume el valor. No se toca un valor que se usa en la condición o fuera
  de esa rama.
* `rematerialize(scalars)` reconstruye el valor al principio de ambas ramas
  de una misma `gamma` si todos los usos están dentro de ellas. Solo se
  ejecuta una copia. Esto puede acortar el tiempo de vida a costa de código.
  `osirc plan` informa del número de movimientos por clase. El driver
  vuelve a verificar el módulo y `--no-opt` omite los movimientos.

En CPU, `partition(P)` limita a P el número total de particiones (1–64).
`batch(B)` eleva a B el grano mínimo del reparto y `group(G)` redondea el
tamaño de cada tramo hacia arriba a un múltiplo de G. B y G son cantidades
de elementos de 1 a 2³²−1. La última partición puede ser más corta. Se
respetan la longitud real y el límite de hilos. Cada partición recibe un
intervalo contiguo, sin huecos ni solapamientos, en los índices originales.
Cuando hay una partición por hilo en equipos de dos a ocho, el llamador
ejecuta la primera. Cada trabajador intenta reclamar la de su índice y
puede atender otras pendientes. Se mantienen los índices de partición y
el progreso aunque falten trabajadores.

El plan muestra `cpu_ranges_requested`, con cero para los ejes sin petición.
La llamada a `osir_rt_grouped_parts` en `emit-llvm` identifica los sitios
aplicados. Solo se usan en `par_for` y `par_map` independientes extraídos
para CPU, con varios hilos, sin llamadas ni aritmética flotante relajada.
Se conservan los cortes originales en reducciones, especializaciones
con reparto propio, kernels de dispositivo y ejecuciones con pistas
desactivadas. Las políticas se pueden combinar con `prefetch` y plantillas
`specialize`, también en una contracción `sparse`. La representación CSR o
ELL sigue siendo explícita. En CSR se puede [calibrar el recorrido](#calibrar-la-especialización-de-csr-y-la-lectura-anticipada).

## Representación automática de bloques privados

Un productor puede publicar un vector de posiciones `u64` y un flujo de bytes
de longitud variable. El [ejemplo de siete bytes](../examples/optim/storage.osir)
mantiene ambos resultados y permite cambiar la organización del espacio temporal.

```osir
schedule compact {
  layout(auto)
  compress(auto)
}
optimize samples using compact
```

Ambas opciones son independientes y se admiten una vez por `schedule`.
La [biblioteca de recetas](../lib/optim/storage.osirlib) las ofrece como
`block_layout`, `block_dictionary` y `block_storage` (ambas). Se pueden
aplicar al compresor LZ4 existente sin cambiar su interfaz.

```sh
mkdir -p build
cat lib/compress/lz4.osir > build/lz4-storage.osir
printf '\noptimize lz4_encode using block_storage\noptimize lz4_encode_phases using block_storage\n' >> build/lz4-storage.osir
osirc plan --threads=4 --recipes=lib/optim/storage.osirlib build/lz4-storage.osir
osirc build-lib --threads=4 --recipes=lib/optim/storage.osirlib build/lz4-storage.osir -o build/liblz4osir.so
```

El backend CPU debe demostrar que cada bloque lee un tramo independiente
de bytes y que el productor solo recibe ese tramo, una tabla privada
reiniciada a cero y un destino privado. La posición afecta únicamente al prefijo y a
la copia ordenada. Se exigen regiones disjuntas, límites conocidos para los
temporales y ausencia de efectos externos. También se admite la fusión
verificada de búsqueda y emisión de tramos. Si falta la prueba, la función
conserva su representación original. Se aplica el mismo criterio con un solo
hilo o con `--ignore-cpu-hints`, `--baseline` o `--no-opt`. Estas opciones
de representación quedan fuera de la búsqueda de algoritmos de grafos.

El destino puede conservar su contenido entre vueltas si el productor
escribe todo el prefijo publicado sin leer ese destino, como en
`lz4_encode`. El compilador sigue el cursor
de escritura desde cero, comprueba los auxiliares, exige cobertura en
ambas ramas de cada `gamma` y demuestra los cursores de `theta_while`
por inducción. Un almacén incondicional en `p + i` con `continue = true`
cubre el tramo de longitud `max`. Si falta la prueba y el código omite
el borrado, se conserva el bucle secuencial. Un borrado explícito sigue
protegiendo los productores que dejan huecos o consultan el destino.

* `layout(auto)` limita el lote según L2 cuando se conoce, con un mínimo
  deseado de cuatro bloques por trabajador y redondeo al grupo de trabajadores.
  Usa el mayor grupo de 2, 4 u 8 bloques distintos que deja al menos dos
  grupos por trabajador. En otro caso conserva las posiciones fijas.
  Cada grupo dispone de la capacidad máxima. El bloque siguiente empieza
  al final del prefijo usado por el anterior. Se inicializa la capacidad
  completa si el programa lo exige. Si todos los bloques son distintos, una copia por
  grupo basta para publicarlos.
* `compress(auto)` crea un índice local de un byte por bloque. Un
  discriminador propone como máximo una coincidencia. Solo se comparte
  el resultado si los dos bloques completos son iguales byte a byte.
  Una colisión puede perder una oportunidad de ahorro. La cola corta
  siempre se procesa por separado. Sin repeticiones se produce un resultado
  por bloque. La reconstrucción consulta el índice en orden lógico y verifica
  el tamaño de cada prefijo antes de copiar a su destino.

El límite es de 256 bloques por lote y 128 MiB para tablas y datos temporales.
Los índices viven en la pila. Ningún puntero a un bloque temporal sale de la
llamada. Las posiciones, los bytes y la ABI pública son los mismos, incluido
el acceso directo a un bloque tras el retorno. Siguen vigentes los contratos
explícitos `where compress(R, codec)` y los layouts de registros y pesos.

### Conservar una codificación entre llamadas

En CPU, `reuse(compressed)` conserva bloques comprimidos bajo un límite
compartido de 4 MiB por instancia del runtime. `reuse(compressed,N)` fija N
entre 1 y 67.108.864 bytes. La receta `block_retained` de
`lib/optim/storage.osirlib` usa el límite por defecto. Se aplica al mismo
productor verificado, también a un hilo. Puede combinarse con `layout(auto)`
y `compress(auto)`. En el ejemplo anterior basta sustituir `block_storage`
por `block_retained`. Verificar que `plan` muestra la política aplicada.

La unidad de admisión es el resultado completo de una llamada. Solo se
admite cuando los bytes comprimidos, sus posiciones y los metadatos de
la entrada caben juntos y ocupan menos que la entrada original. No se
conservan la entrada original ni los punteros del llamador. Se expulsan
primero las entradas menos recientemente usadas antes de reservar. Si
falla la reserva se mantiene el resultado normal. Cada codificación crea
una identidad independiente, aunque el puntero o el contenido se repitan.

La [API C](../runtime/osir_compressed.h) aparece en la cabecera generada.

1. `osir_rt_compressed_limit(bytes)` permite ajustar el límite global
   durante la ejecución. Reducirlo expulsa de inmediato y cero desactiva
   el almacenamiento. En cada inserción rige el menor entre el límite
   global y el de la receta. Los contadores `osir_rt_compressed_bytes()` y
   `osir_rt_compressed_entries()` dan uso y número de entradas.
2. Inmediatamente después de la codificación, consumir una vez
   `osir_rt_compressed_last()` en el mismo hilo. Cero indica que no se
   guardó el resultado. Conservar el identificador junto con el códec y
   las dimensiones que requiere el lector. Es local a la instancia.
3. `osir_rt_compressed_block(id,i,dst,cap)` copia un bloque comprimido
   y devuelve su longitud. `UINT64_MAX` señala expulsión, índice inválido
   o capacidad insuficiente. En ese caso hay que volver al origen. Un
   acierto actualiza el orden de uso y permite descomprimir un único bloque.
   El banco de LZ4 muestra este recorrido.
4. `osir_rt_compressed_drop(id)` libera una entrada y
   `osir_rt_compressed_trim()` vacía la caché. Los hilos comparten un
   cerrojo durante la lectura y la expulsión. Las vistas internas no salen
   del runtime. El límite cuenta bytes solicitados al asignador para entradas
   retenidas. El RSS del proceso incluye además el asignador, los temporales,
   las tablas de trabajo y los buffers del llamador.

Para evitar recalcular una llamada repetida existe la opción separada
`reuse(compressed,N,with_input)`, receta `block_with_input`. Conserva
por hilo una copia completa de la entrada, los índices y la salida, hasta
N bytes incluidos los metadatos. Comprueba los parámetros y todos los bytes
de entrada antes de responder, respetando la capacidad. Esta opción tiene
su propio presupuesto por hilo y no publica identificadores. Se libera
al terminar el hilo o al llamar a `osir_rt_compressed_trim()` desde él.
Evitarla si el objetivo es ahorrar memoria. Ambas modalidades prolongan
la vida de los datos sin garantía de borrado seguro. La biblioteca de LZ4
instalada por defecto sigue sin solicitar retención.

`osirc plan` muestra la política solicitada y si LLVM pudo aplicarla.
`OSIR_TRACE_PACK=1` escribe en stderr una línea por lote adaptativo con
bloques lógicos y distintos, longitud del grupo, bytes de tablas y datos
solicitados (`scratch`), extensión de los rangos de datos inicializados sin
contar solapamientos (`touched`), bytes publicados y tiempos en nanosegundos
de indexación y reserva, producción y conversión al formato público.
La reserva puede superar a los datos tocados. El asignador puede conservar
memoria entre llamadas. Conviene medir la carga real
antes de elegir la receta, especialmente si casi todos los bloques son únicos.
