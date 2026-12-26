# `osirc observe`: ver un programa mientras se ejecuta

```sh
osirc observe programa.osir -- ARGUMENTOS            # lo ejecuta y al acabar dice dónde se fue el tiempo
osirc observe --background programa.osir -- ARGS     # lo deja corriendo y dice el nombre de la sesión
osirc observe --repeat=40 programa.osir -- ARGS      # uno muy corto: 40 veces, y suma lo visto
osirc look last --last=1                             # por dónde va, y qué ha hecho en el último segundo
osirc look last --asm=FUNCIÓN                        # con el tiempo de cada instrucción del procesador
osirc look last --diff=SESIÓN                        # qué líneas y funciones suben o bajan frente a otra sesión
osirc look last --phases=FUNCIÓN                       # cuánto tarda cada bucle y cada pieza de esa función
osirc look last --counts-from=SESIÓN                 # tiempo medio y ciclos por pasada cruzando con --count
osirc look last --stop                               # lo termina
osirc observe --count=FUNCIÓN programa.osir -- ARGS  # cuántas veces pasa por cada línea y con qué valores
osirc compare programa.osir --function=F --with=otra.osir -- ARGS   # ¿es más rápida esta otra versión?
osirc compare SERVIDOR --load=chat --with=OTRO -- MODELO --port {puerto}   # dos servidores de modelos, con la misma carga
osirc compare SERVIDOR --load=chat --path=/ruta --bodies=peticiones.jsonl --with=OTRO -- --port {puerto}   # si no es de chat
osirc gpu SERVIDOR -- MODELO --port {puerto}         # qué hace la GPU al leer y al escribir, y qué la frena
osirc machine                                        # el procesador y cómo está el equipo
osirc mcp                                            # todo lo anterior, como herramientas para un agente
```

Un programa de varios ficheros se da con `--sources=B,C`: los módulos se juntan con él, y las recetas se le pasan a `osirc`. Si
sale de un guion, `compilar` en el MCP lo ejecuta antes.

Cada orden acepta `--format=json`. `osirc optimize` decide y guarda; `observe` solo mira, y `compare`
solo mide.

## Lo compilado no cambia

- **Sin pedirlo no queda nada.** `build-exe`, `build-lib` y `emit-llvm` generan lo mismo que antes de
  existir estas órdenes. La prueba `sin_pedirlo_el_programa_es_el_mismo` y
  `identico.py` lo comparan byte a byte.
- **El observador va por fuera.** Es una biblioteca aparte
  ([`osir_observa.c`](../runtime/osir_observa.c)) que el sistema carga solo en el proceso que se mira
  (`DYLD_INSERT_LIBRARIES` en macOS, `LD_PRELOAD` en Linux). El ejecutable es el mismo fichero.
- **`--lines` es una opción aparte** de `emit-llvm`, `build-exe` y `build-lib`. Añade de qué línea sale
  cada instrucción, para que el informe hable del `.osir`. Las instrucciones son las mismas. En macOS
  las líneas van fuera, en `SALIDA.dSYM`, y en Linux, dentro del ejecutable. `SALIDA.lines` guarda el
  texto con el que se compiló, para enseñar cada línea como era aunque el fichero cambie después.
- **Mientras se mira sí cuesta algo.** Cada hilo se para el momento de leer dónde está. El
  observador mide lo que gasta y mira menos si pasa del 1 %. En programas muy cortos no le da tiempo a
  ajustarse. El informe dice siempre lo que ha costado.

## Qué enseña

`observe` admite un `.osir` con `main`, que compila antes con `--lines`, un guion `.py` o cualquier
ejecutable propio. Con uno sin líneas se ven las funciones, sin su línea.

| Apartado | Qué dice |
|---|---|
| Ahora | En qué línea está cada hilo y quién la ha llamado (si sigue corriendo). |
| Dónde se va la CPU | Las líneas que más gastan, con su texto, y las funciones. Entre paréntesis, quién llama a esa función: `← función fichero:línea`, o `en línea en función` si el compilador la copió dentro de otra. En JSON, `llamada_desde`. |
| Dónde se espera | Qué hilo está parado, en qué línea y por qué: otro hilo, un fichero, la red o un núcleo libre. |
| Por dónde ha pasado | El recorrido por tramos y los últimos pasos del hilo que más trabaja. |
| Procesador | Núcleos ocupados, instrucciones por ciclo y frecuencia (macOS), memoria y disco. |
| Equipo | Procesador, núcleos ocupados, carga, memoria, GPU, temperatura y otros programas que compiten. |
| Pistas | Lo que llama la atención. Son sospechas: antes de cambiar algo, se mide con `compare`. |
| Fases | Con `--phases=FUNCIÓN`, [cuánto tarda cada parte de esa función](#el-tiempo-de-cada-fase-de-una-función). |
| Código máquina | Con `--asm=FUNCIÓN`, cada instrucción con su parte del tiempo y su línea. Necesita `objdump`. |
| Rotura | Si se rompe, la señal, la línea y la pila. |

El informe va a la salida de errores, o al fichero de `-o`, para no mezclarse con la del programa.
`observe` termina con el código del programa, o con 128 más la señal si se rompió. `--every=S` lo
enseña cada tantos segundos.

**Un programa que dura menos de medio segundo** deja pocas muestras. `--repeat=N` lo ejecuta N veces
seguidas, siempre con la misma entrada, y suma lo visto: los porcentajes son del total y el recorrido
pone todas las ejecuciones una encima de otra. Lo que escribe no sale en la consola. Si una falla, no sigue. Si en
alguna no dio tiempo a mirar, lo dice. `--stdout=FICHERO` elige dónde queda lo que escribe;
`/dev/null` evita guardarlo.

**Con el equipo ocupado,** un hilo puede estar listo y no tener núcleo. Ese tiempo sale como espera,
«listo, a falta de un núcleo libre», y no como CPU: el total de CPU cuadra con lo que cuenta el
sistema. En qué muestras exactas le faltó es aproximado.

**Lo de cada hilo se ajusta** a la CPU que el sistema dice que ha gastado. Si las muestras explican
menos del 80 % de la del programa, una pista lo avisa: el resto es del arranque y de lo que los hilos
hacen al nacer y al acabar, entre dos miradas. En JSON, `explican_porcentaje_de_la_cpu`.

### El tiempo de cada fase de una función

Cuando una sola función se lleva casi todo, la línea no basta: hay que saber cuál de sus partes. Con
`--phases=FUNCIÓN`, en `observe` o en `look` (`fases` en el MCP), se reparte su tiempo así:

```text
FASES DE atiende
  Entre todos los hilos, 2413,0 ms de CPU: el 90,9 % del programa. Los porcentajes de abajo son de la función.
    84,9 %     2049,5 ms  heads
    21,7 %      522,5 ms    positions
    21,4 %      517,3 ms    osir.tile.product
    20,8 %      500,8 ms    osir.tile.normalize
    17,5 %      422,2 ms    bias
    15,1 %      363,5 ms  esperar girando a los demás hilos
```

Es [`atencion.osir`](../examples/observa/atencion.osir) con cuatro hilos, sin las filas pequeñas. Puede salir:

- **Bloques.** Cada bucle o `{…}` de la fuente, con su primera y su última línea y unos dentro de otros.
- **Funciones a las que llama,** también las que el compilador copia dentro y ya no se ven como llamadas.
- **Piezas del compilador.** Algunas operaciones se cambian enteras por código preparado, sin líneas
  que separar. Cada parte de ese código lleva su nombre. En la atención con posiciones relativas:

  | Pieza | Qué hace |
  |---|---|
  | `heads` | Una cabeza entera. Lo de abajo va dentro. |
  | `positions` | Los productos con las posiciones relativas. |
  | `bias` | Sumar esas posiciones a los resultados y buscar el máximo de la fila. |
  | `osir.tile.normalize` | El softmax; dentro, `osir.tile.exp` es la exponencial. |
  | `osir.tile.product` | Los productos de matrices. |
  | `osir.tile.pack` | Colocar los datos para esos productos. |

- **«Esperar girando a los demás hilos»** es lo que un hilo gasta al acabar su parte antes que los otros.
- Lo que una parte gasta fuera de las que lleva dentro sale como «lo demás». Por debajo del 1 % no se enseña.

Sale de las mismas muestras: en el programa no se pone ningún reloj, y las instrucciones son las de siempre. Por eso una
parte muy corta necesita más tiempo o `--repeat`. Lo que dos partes hacen a la vez en el mismo tramo de código, si se han
fundido en una, no se puede separar.

### Programas en Python

```sh
osirc observe servidor.py -- --port 8000             # con el python3 de PATH
osirc observe .venv/bin/python -- servidor.py        # con otro
```

De Python 3.12 a 3.15 se ven las líneas del guion, y si llama a una biblioteca de OSIR compilada con
`--lines`, también las de esta, con la línea de Python que la llamó. El guion no cambia y Python no se
entera: el observador lee su pila en memoria, sin ejecutar nada suyo ni pedirle permiso.

- **Lo que tarda una biblioteca de Python se cuenta en la línea del guion que la usa.** Entre corchetes va
  dónde estaba: `resume [en JSONEncoder.iterencode encoder.py:258]`.
- **«Espera a que otro hilo suelte Python (GIL)»** es un hilo listo al que Python no deja seguir: solo
  ejecuta uno a la vez.
- Con otra versión de Python se ve como un ejecutable cualquiera: las funciones del intérprete.

### Sesiones

Cada programa observado es una sesión, en `~/Library/Caches/osirc/observe` en macOS y
`~/.cache/osirc/observe` en Linux. `osirc look all` las enumera con su tamaño en disco; se borran a
los siete días. La carpeta tiene un tope de 512 MiB, o lo que diga `OSIR_OBSERVA_MAX_MB` (0 lo quita): al empezar otra se borran las
terminadas más antiguas, y el informe dice cuáles. No se tocan las que siguen corriendo ni las dos últimas. Guardan las muestras, la orden y, en segundo plano, lo que el programa escribe. Con
`--background` el programa sigue aunque se cierre la terminal, hasta que acabe o se pida `--stop`.

**Varios agentes a la vez.** La carpeta es una sola, pero cada conexión con `osirc mcp` tiene las suyas:

- `last` es la última que ha empezado esa conexión, y `osir_sesiones` enseña solo las propias y cuántas hay de otros. Con `todas` salen
  todas, cada una con su dueño.
- La de otro se abre por su nombre, para mirarla juntos. Si una conexión no ha empezado ninguna y pide `last`, el error dice cuáles hay.
- Al hacer sitio se borran antes las propias y las de quien ya se ha ido. Las de otra conexión abierta no se tocan nunca, aunque así se
  pase del tope.

En la consola no hay conexiones: `last` es la última de todas y `look all` pone de quién es cada una.

## Contar y ver valores

Las muestras dicen dónde se va el tiempo, no por qué. `--count` ejecuta el programa contando cuántas
veces pasa por cada línea y con qué valores.

```sh
osirc observe --count=lz4_dec_block_mut:%mlen,cli_d_blocks lz4.osir -- -qdc fichero.lz4
```

| Se pide | Qué cuenta |
|---|---|
| `FUNCIÓN` | Todas sus líneas y valores. |
| `FUNCIÓN:%VALOR` | Ese valor y la línea donde lo toma. |
| `FUNCIÓN:%VALOR si %OTRO < N` | Ese valor, solo cuando otro cumple la condición: `<`, `<=`, `==`, `!=`, `>` o `>=` y un número, que puede ser negativo o con decimales. |
| `FUNCIÓN:%A/%B` | Los dos a la vez, en una tabla por tramos que se doblan: con qué distancia van las copias largas. |
| `LÍNEA`, `LÍNEA-LÍNEA` | Esas líneas del programa. Con `FICHERO:` delante, las de otro fichero. |
| `all` | Todo. Es lo más lento. |

Se pueden juntar varias con comas, y cada filtro lleva su propia cuenta aunque sean del mismo valor. Si algo no existe, o
un filtro pide un valor que no está donde se cuenta, lo dice, con lo que hay que se le parezca.

- **De cada línea,** cuántas veces pasa. De un bucle, además, las vueltas y su media, y si alguna línea
  no se ejecuta nunca.
- **De cada valor,** el menor, el mayor, la media, por debajo de cuánto quedan la mitad y el 90 %, y
  los que más se repiten. De una condición, cuántas veces se cumple. Si unos pocos valores grandes
  suman casi todo, lo dice: «el 0,5 % de las veces, con 8.192 o más, suma el 77 % del total».
- **Las cuentas son exactas,** y las sumas de enteros también. «La mitad ≤ 7» sale de tramos que se doblan (0, 1, 2–3,
  4–7…), así que da el final del tramo. De los más repetidos guarda 16: cada porcentaje es un mínimo, y no
  falta ninguno que pase de 1 de cada 16.
- **Se cuenta lo que queda tras optimizar.** Las líneas que el compilador quitó o juntó no aparecen.
  Los hilos y el plan son los del programa normal.
- **Se puede mirar en marcha** con `look`, y si el programa se rompe, lo contado hasta ahí queda.
- **No dice dónde se va el tiempo,** porque contar lo cambia. Para eso, sin `--count`.
- **Frena según lo que se cuente.** En LZ4, un solo valor casi no se nota; una función entera cuesta entre 14 y
  41 veces más, y todo, entre 200 y 600. Si el valor cambia en cada vuelta de un bucle corto, él solo ya frena entre 4 y 10.
  Conviene mirar primero sin contar y pedir solo la función que gasta. Lo mide
  `contar.py`.

Es otro ejecutable o biblioteca: necesita el `.osir`, y el normal se compila igual que siempre. No se
combina con `--observe`. Los registros, los tokens y los enteros de 128 bits no se enseñan como valores; de
un `slice` se apunta el largo.

**En una biblioteca** se compila con `build-lib --count`, que deja a su lado `SALIDA.counts` con lo que significa cada
cuenta. Al observar el programa que la carga, en C o en Python, salen solas. Si carga varias, cada una con las suyas.

**En la GPU** también se cuenta, con `--target=auto` o `metal`, dentro del propio núcleo. Sale lo mismo que en la CPU
menos tres cosas: no dice cuáles son los valores que más se repiten, el menor y el mayor de un entero que no cabe en 32
bits se quedan cortos en menos de 2³², y la suma de los decimales se hace con 32 bits. En Metal, los bucles de un lote
que se cuentan van uno a uno.

**Cuánto cuesta cada pasada.** Contar frena y las muestras no cuentan, así que hacen falta dos sesiones: una sin contar
y otra contando. `look SESIÓN --counts-from=LA_QUE_CUENTA` reparte el tiempo de la primera entre las pasadas de la segunda
y da los nanosegundos y los ciclos de cada línea. Las dos tienen que ser del mismo programa y con la misma entrada.

## Reservas de memoria

`--memory` apunta cada `malloc`, `calloc`, `realloc` y `free` con la línea que lo pide: cuántas, cuánto suman, lo más que ha
habido a la vez y lo que sigue sin liberar. Se puede mirar mientras corre. El programa es el mismo; lo que se interpone va
por fuera, como el observador, y no cuenta lo que reserva él.

- Lo que no se ha liberado al acabar no tiene por qué ser una fuga: puede ser memoria que el programa usa hasta el final.
- Se ven los primeros 4.096 sitios. Lo demás se suma en «otros sitios».
- No se combina con `--count` ni con `--repeat`.

## Fallos de caché, saltos y programas ya en marcha

Solo en Linux, y solo por el MCP (`pmu` y `pid` en `osir_observa`):

- **`pmu`** ejecuta el programa y lee los contadores del procesador: ciclos, instrucciones, fallos de memoria caché y
  saltos mal previstos, y en qué líneas caen. Hace falta `kernel.perf_event_paranoid` en 2 o menos y, en un contenedor, el
  permiso `CAP_PERFMON`. Un contador que el procesador no tiene, como en muchas máquinas virtuales, sale como que no está, no
  como cero.
- **`pid`** mira un programa que ya estaba en marcha, sin reiniciarlo: las pilas de sus hilos, unas cuantas veces por segundo
  y durante 10 segundos como mucho. Cada mirada para los hilos un instante. Da la respuesta y no deja sesión. Hay que ser el
  dueño del programa y que `kernel.yama.ptrace_scope` sea 0, o ser administrador.

En macOS las dos cosas piden ser administrador, y lo dice.

## Comparar otra versión

`compare ACTUAL --with=OTRA` ejecuta las dos con la misma entrada. `ACTUAL` puede ser un `.osir`, un
ejecutable, una biblioteca o una sesión, que repite su orden.

- **El programa entero:** `--with` es otro `.osir`, otro ejecutable u otra biblioteca ya compilada.
- **Una sola función:** `--function=F` cambia solo esa. `--with` puede ser `.osir`, `.c`, `.ll`, `.s` o
  `.o`, así que vale un binario hecho a mano o por otro compilador. Sin `--with` dice cómo hay que
  declararla en C y en LLVM. Hace falta el `.osir` del programa, y la función deja de copiarse dentro
  de quien la llama.
- **Una biblioteca:** tras `--` va la orden que la usa, con `{}` donde va su ruta.
- **Varias a la vez,** por el MCP: `alternativas`, `entradas` y `equipos` son listas. Se miden todas frente a la actual con
  cada entrada y salen en una sola tabla. En `--with`, separadas por comas.

```sh
osirc compare examples/observa/primos.osir --function=es_primo --with=examples/observa/es_primo.osir -- 200000
```

Cómo se mide:

- Cada ronda ejecuta tres: la actual, una copia de la actual y la alternativa, cambiando el orden. Lo
  que varía la copia es el ruido.
- La razón es la mediana por rondas, con su intervalo del 95 %. Con menos de seis rondas no concluye.
- Dice «más rápida» o «más lenta» solo si el intervalo lo deja claro y supera al ruido. Si no, «no se
  distinguen».
- También cuenta ciclos e instrucciones en macOS y tiempo de CPU en Linux. Con el equipo cargado son
  más firmes que el reloj, y si ahí sí hay diferencia, lo dice. Y al revés: si el reloj ve un cambio
  menor que lo que varía la copia y el procesador no lo nota, es «no se distinguen».
- La salida, el código y los ficheros de `--outputs` tienen que ser iguales. Si no, «NO VALE» y código 1.
  Los ficheros que ya hubiera con esos nombres se apartan y al acabar vuelven a su sitio.

`compare` no cambia el programa. Para quedarse con una función distinta se pide al compilar, con
`--replace=FUNCIÓN:FICHERO` en `build-exe` y `build-lib`. Esa función queda fuera de lo que verifica
OSIR.

## Comparar dos servidores

Con `--load`, `compare` mide dos servidores con la API de OpenAI, o el mismo con otras opciones. Los
arranca, les pone la misma carga por turnos y los para.

```sh
osirc compare osir-llm --load=users=4,document=1000 --with-args="MODELO --port {puerto} --filas 32" -- MODELO --port {puerto}
osirc compare http://127.0.0.1:8000 --load=chat --with=http://127.0.0.1:8001       # dos que ya están en marcha
```

- **Qué se compara.** `--with` es otro programa u otra dirección; `--with-args`, todos los argumentos de
  la alternativa, y `--with-env`, sus variables. Donde va el puerto se escribe `{puerto}`.
- **La carga es una conversación,** como en `charla.py`: varias personas a la
  vez, con unas instrucciones comunes, un documento propio y mensajes cortos, cada uno con el historial. El
  trabajo es fijo. Los tamaños se dan en tokens y se ajustan preguntándole al servidor cuánto ocupa un texto.
  Los textos cambian en cada ronda y son los mismos para los dos; `--texts` pone otros.
- **Una ronda de calentamiento y otras por turnos,** con el orden alternado. Si los dos no caben a la vez en
  memoria, van actual, alternativa y otra vez actual. Con `--one-at-a-time` se pide.
- **De cada medida,** la mediana, el p95 y su margen del 95 %: el primer token con el documento y con los
  mensajes siguientes, cada token después, los tokens por segundo y la carga entera. Hacen falta seis rondas
  para concluir.
- **Los textos.** Dice si son iguales letra a letra y, si no, dónde empieza a cambiar el primero y si la
  actual se repite a sí misma. Con textos de otro largo ya no es el mismo trabajo: decide la salida por segundo.
- **Con algo en la CPU no vale.** Si un bucle que iba a la GPU acaba en la CPU, en cualquiera de los dos,
  dice «NO VALE» y sale con 1. Lo cuenta el propio servidor si es de OSIR y lo ha arrancado `osirc`; de los
  demás dice que no se sabe.

Un modelo sin plantilla de chat rechaza `/v1/chat/completions`. A ese se le dan los mensajes seguidos por
`/v1/completions`.

### Un servidor que no es de chat

Con `--path` y `--bodies` se mandan las peticiones que se quieran a la ruta que se quiera, y vale para cualquier servidor HTTP que
reciba JSON:

```sh
osirc compare decide --load=users=2 --path=/v1/systemone --bodies=peticiones.jsonl --with=decide-nuevo -- --model M --port {puerto}
```

- **Las peticiones** van en un fichero, un JSON por línea o una lista. En cada ronda se mandan todas, las mismas y en el mismo orden,
  de `users` en `users`. Si el servidor guarda lo que ya contestó, se mide lo que tarda en devolverlo: hay que apagárselo.
- **Se mide** la ronda entera y cada petición, con su mediana, su p95 y su margen.
- **Las respuestas se comparan campo a campo.** Dice cuáles cambian, en cuántas peticiones, cuánto como mucho si son números, y el
  primer caso. Un campo que a la actual también le cambia de una ronda a otra, como una hora o un identificador, no cuenta, y se dice.
- Si una petición falla en cualquiera de los dos, para y dice cuál y por qué.
- El servidor está listo cuando contesta a `/health` algo que no sea un error suyo (5xx); que esa ruta no exista también vale.

## Qué hace la GPU

`osirc gpu` ejecuta un programa que calcula en la GPU por lotes (`osir_rt_lote_inicio`) y contesta tres cosas.

```sh
osirc gpu osir-llm --load=users=4,document=1000 -- MODELO --port {puerto} --borrador BORRADOR
osirc gpu programa.osir -- ARGUMENTOS
```

**1. En qué se va el tiempo, por fases.** De cada función: cuántas filas lleva, cuántas veces se lanza en un lote y
cuánto tarda. De un servidor de modelos separa los lotes que leen preguntas, los que escriben de token en token o
comprueban lo que propone el borrador, los que proponen y los que ponen al día el borrador. De otro programa, los que
ejecutan las mismas funciones con filas parecidas.

- Las fases no salen de los nombres. A un servidor se le ponen dos cargas: preguntas largas con respuestas de un token, y
  preguntas cortas con respuestas largas. Los lotes que están en cada vuelta de la segunda son los del modelo escribiendo;
  los que solo salen en ella, los que proponen. El servidor dice en `/health`, en `borrador`, si lo usa.
- El tiempo de cada lote es el de siempre. El de cada función sale de otra pasada más corta, que en Metal espera a cada
  núcleo y es varias veces más lenta: vale para repartir el lote, no para saber lo que dura.
- En CUDA hace falta un runtime que dé la tabla por lote con `OSIR_LOTE_TIEMPOS=2`. Con otro lo dice.

**2. Qué ha acabado en la CPU,** con la función y el motivo: el bucle no tiene versión de GPU, junta resultados
parciales, su memoria no es residente, no queda sitio en la tarjeta… Si no tiene versión, añade lo que dice de él
`osirc verify`, con su línea. Un bucle así parte el lote en dos y la GPU espera.

- Para saberlo compila una copia con `--observe`, que da esos avisos. El programa que se mide es el tuyo, sin tocar. Hace
  falta el `.osir`: el que se le dé como programa o con `--source`, o el que esté junto al ejecutable con su nombre y
  `.osir` detrás, si no es más nuevo que él. La primera vez tarda lo que tarde en compilarse; luego la guarda.
- Sin el `.osir`, en Metal solo se cuentan los bucles que tenían versión de GPU, y lo avisa.

**3. Qué frena a la GPU** en cada rato: otro programa, los vatios, la temperatura, la memoria, el cálculo o el programa,
que no le da trabajo a tiempo. Y los números de los que sale.

| | NVIDIA | Mac |
|---|---|---|
| De dónde | `nvidia-smi`, diez veces por segundo | IOReport, los contadores del sistema de los que lee `powermetrics` |
| Ocupada, vatios y ritmo del reloj | Sí | Sí. Los vatios son solo los de la GPU, que los comparte con la CPU |
| Cuándo baja el ritmo por vatios o por temperatura | Sí | Sí |
| Memoria | Qué parte del tiempo se usa | GB/s, y los que da el chip si se conocen |
| Qué otros programas la usan y cuánto | No se mira | Sí, el tiempo de cada uno |
| Lo que no se sabe | Los GB/s | El tope de vatios, y qué espera cada núcleo por dentro: aritmética, registros o caché. Eso pide ser administrador (`powermetrics`) o Instruments |

De un servidor que ya estaba en marcha solo se sabe esto último, y si la GPU es la de este equipo.

En un Mac, si otro programa usa la GPU a la vez, lo dicen con su nombre `gpu`, `machine` y `compare` entre servidores, que
lo mira durante toda la prueba. Desde el 5 % del tiempo avisan: así los tiempos salen peores y cambian de una vez a otra.

## Para un agente

`osirc mcp` habla MCP por la entrada y la salida estándar:

```json
{"mcpServers": {"osirc": {"command": "osirc", "args": ["mcp"]}}}
```

Para conectar un cliente, [`docs/46`](../docs/46-depurar-con-mcp.md).

| Herramienta | Qué hace |
|---|---|
| `osir_observa` | Lo de `observe`, en segundo plano: vuelve enseguida con lo visto y la sesión. `cuenta` es `--count` y `memoria`, `--memory`. `pmu` y `pid`, [en Linux](#fallos-de-caché-saltos-y-programas-ya-en-marcha). Con `gpu`, una copia con `--observe`: qué copia, calcula, espera y reserva cada función en la GPU. |
| `osir_mira` | Vuelve a mirar una sesión sin pararla. `referencia` es `--diff`, `cuentas_sesion`, `--counts-from`, y `fases`, `--phases`. |
| `osir_sesiones`, `osir_para` | Enumera las sesiones de [esta conexión](#sesiones), o las de todos, con su tamaño; las reduce a `limpiar_mb`, y termina una. |
| `osir_compara` | Lo de `compare`, con listas de versiones, de entradas y de equipos. |
| `osir_compara_servidores` | Lo de `compare --load`: dos servidores de modelos con la misma carga, o cualquier otro con tus peticiones (`ruta` y `cuerpos`). |
| `osir_gpu` | Lo de `gpu`: el tiempo de cada núcleo por fases, qué ha acabado en la CPU y qué frena a la GPU. |
| `osir_verifica`, `osir_plan`, `osir_consejos` | `verify`, `plan` y `advise`. |
| `osir_codigo` | Lo que se genera, en LLVM, Metal, CUDA o PTX, de un módulo o de una función, con cuántas instrucciones hay de cada clase. Con `ablacion`, [qué cuesta cada parte](#qué-cuesta-cada-parte-de-un-núcleo). |
| `osir_corre`, `osir_optimiza` | `run`, también de una sola función, y `optimize`. |
| `osir_diff` | Dos sesiones línea a línea, o dos `osirc`: qué funciones cambian en el código y en el plan de cada programa. |
| `osir_verifica_numerica` | Si dos versiones dan los mismos números: dónde empieza a cambiar, cuánto como mucho y cuántos NaN, infinitos y ceros con signo no coinciden. Sin `alternativa`, el programa sin optimizar frente al optimizado. |
| `osir_equipo` | Lo de `machine`. |
| `osir_envia` | Copia ficheros a otro equipo. |

Un argumento que la herramienta no conoce, o dos que no pueden ir juntos, dan un error que lo dice.

### Qué cuesta cada parte de un núcleo

`osir_codigo` con `funcion`, `ablacion` y `dinamico` compila el núcleo varias veces, quitándole cada vez una cosa, y lo
ejecuta por turnos en la GPU de este equipo: sin las comprobaciones de límites, sin divisiones de 64 bits, o con `fma` en lugar de producto y suma.
Lo que baja el tiempo es lo que cuesta. Las variantes son para medir: sin comprobaciones un programa puede leer donde no debe.

Para usar datos reales, pasa a `osir_codigo` los argumentos de la función en el formato de `run --args`.
Por ejemplo, desde la raíz del proyecto se puede enviar a `osirc mcp` esta línea.

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"osir_codigo","arguments":{"programa":"examples/observa/ablacion.osir","funcion":"variable","tipo":"metal","ablacion":true,"dinamico":true,"argumentos_funcion":"a=[1,2,3,4],dim=1,y=zeros:2"}}}
```

Esto **ejecuta la función nativa**. Usa solo fuentes y argumentos de confianza. También se admite
`a=@datos.bin` relativo a `carpeta`. No lo combines con `tamano` o `valores`. Se requiere un único
`par_for` con salida simple y hasta 64 MiB de buffers. Se guardan temporalmente en un directorio privado
los bytes previos, incluidas las longitudes y los escalares calculados por el programa. El informe indica
filas y bytes. Las variantes `lectura_N` concentran en el índice cero las lecturas directas de cada entrada.
Esto cambia los datos del cálculo y puede alterar otras partes del núcleo.

En esta modalidad se repite el original tres veces desde el mismo estado y se comparan todos los bytes
de salida y la palabra de trampa. Si cambian, se informa de `cambio_byte` y se omiten los tiempos.
`repeticiones_iguales` solo se refiere a esas ejecuciones. Una carrera que siempre da el mismo resultado
puede escapar a esta prueba, y una diferencia por sí sola tampoco identifica la causa.

- Sin `argumentos_funcion` trabaja con datos inventados. Los tamaños que use el núcleo se dan en `valores`, `{"dim": 512, "x": 262144}`: de un número,
  su valor; de un `slice`, su largo. Los que falten, los pide.
- Con otros tamaños el resultado cambia, así que conviene dar los del programa: `cuenta` los dice. Calcula tantos elementos
  como mida la salida que se le dé. De un `par_blocks`, `tamano` son los bloques.
- `ptx` necesita un `clang` que sepa generarlo. El de Apple no sabe.

### Núcleos a la vez en un lote de Metal

Dentro de un lote, la GPU de Apple hace a la vez los núcleos que no dependen unos de otros. El runtime sabe qué memoria lee
y qué memoria escribe cada bucle. Pone una barrera antes del que lee lo que otro ha escrito desde la última, y antes del
que escribe lo que otro lee o escribe. Los resultados son los de uno detrás de otro, y el programa no cambia.

Para que se note, lanza seguidos los bucles independientes: con tres pasos por cada conversación, el primero de todas, después
el segundo de todas y después el tercero. `OSIR_TRACE_LOTE=1` dice cuántas barreras ha habido en cada lote.
`OSIR_LOTE_SERIE=1` vuelve a hacerlos de uno en uno, para comparar.

### Repetir lanzamientos y lotes

En una biblioteca `--target=auto`, `OSIR_GPU_REPLAY=1` repite tres veces los lanzamientos
directos de bucles CUDA y Metal. Se conservan las entradas de solo lectura y se restaura antes de
cada repetición la memoria modificable, incluida la salida, la trampa, los resultados parciales,
las máscaras y los contadores presentes. Si cambian los bits, el proceso aborta con el nombre,
argumento y primer byte diferente. El diagnóstico usa tres copias de la memoria escrita y altera
los tiempos. Úsalo en pruebas, con `OSIR_GPU_PERCENT=100` para solicitar el reparto completo.
En lote la unidad de comparación es el tramo enviado. En CUDA se repite el mismo grafo
ejecutable, incluidas las ramas, o la misma cola de núcleos si todavía no se grabó el grafo.
En Metal se codifican tres veces los mismos argumentos. Se comparan todas las zonas de escritura
declaradas al final del tramo antes de restaurar las vistas que puedan solaparse. Una escritura
posterior puede ocultar un resultado intermedio distinto. El diagnóstico detecta divergencias
y una coincidencia no demuestra ausencia de carreras. Para aislar un núcleo Metal se puede usar
`OSIR_LOTE_TROZO=1`. Las tandas con intercambio externo de Metal se desactivan en este modo.
Quedan fuera la CPU y los efectos externos a la memoria declarada. La observación de tiempos
por núcleo de CUDA desactiva los grafos, también durante el diagnóstico.

### Tiempos de GPU y comparaciones

En `osir_gpu`, cada rato con eventos de CUDA incluye `esperas_cuda`. Se suman por separado la espera
del host, los huecos entre tramos de la cola y la pausa previa. Pueden solaparse y la cola observada
puede estar parada mientras otra trabaja. Sin eventos suficientes el valor es nulo.

En Metal, `OSIR_LOTE_ENCODERS=1` junto a `OSIR_LOTE_TIEMPOS` pide dos marcas por codificador.
Se leen al vaciar el lote o cada 2.048 núcleos. Si faltan los contadores, `OSIR_LOTE_DEPURA=1`
mantiene la espera individual. La herramienta activa las tres variables solo para la pasada de diagnóstico.

En Mac con servidores locales, `osir_compara_servidores` acepta `esperar_gpu_segundos` entre 0 y 3.600.
Cero conserva el comportamiento habitual. Si el resto de procesos usa al menos un 5 % de GPU,
se espera antes de medir o se repite la ronda afectada. El presupuesto incluye las comprobaciones
previas y las rondas descartadas. El informe devuelve `espera_gpu_s` y `descartadas_gpu`.
Una ronda repetida vuelve a enviar la petición al servidor.

### En otro equipo

Todas admiten `equipo`: la orden que abre allí `osirc mcp`. El agente sigue en este equipo y el programa,
las sesiones, las rutas y las carpetas son las de allí. Ese equipo tiene que tener `osirc`.

```json
{"programa": "servidor.py", "argumentos": ["--port", "8000"], "equipo": "ssh lab osirc mcp"}
```

Vale cualquier orden que hable por la entrada y la salida estándar: `docker exec -i caja osirc mcp`,
`ssh nodo kubectl exec -i pod -- osirc mcp`. La conexión se reutiliza entre llamadas. `osir_envia` copia
ficheros de aquí a allí, para no tener que hacerlo aparte. Para la L4 de Modal, que no tiene ssh, el puente
es `depura_l4.py`.

Cada respuesta lleva el texto y los mismos datos en JSON, y lo último que ha escrito el programa. Si no
es texto, dice cuántos bytes son en vez de enseñarlos. El servidor ejecuta los programas que se le
piden con los permisos de quien lo arranca.

## Límites

- **Son muestras, no cuentas.** Mira cada milisegundo, menos con `--period-us` (mínimo 100): lo que
  dura poco puede no salir. Con pocas muestras avisa. Cuántas veces pasa por una línea lo dice `--count`.
- **El tiempo de una instrucción lenta suele salir en la siguiente,** que es la que espera el
  resultado. Con `--asm` conviene mirar un par de instrucciones hacia atrás.
- **Una línea de la biblioteca que se copia en otra función** se cuenta en la función que la contiene.
- **A un programa ya arrancado sin `observe`** solo se engancha en Linux, y con [menos detalle](#fallos-de-caché-saltos-y-programas-ya-en-marcha).
- **Una rotura dentro de una función con varias comprobaciones** puede no saber cuál fue: comparten la
  instrucción que para el programa. Entonces dice la función, y no una línea que podría ser falsa.
- **En un contenedor con gVisor,** como los de Modal, el sistema no dice en qué llamada espera un hilo. Se
  le pregunta a él, como mucho cada 50 ms mientras siga esperando. Probado en Modal, con un servidor en OSIR y otro en Python.
- **macOS no deja cargar el observador en programas protegidos,** como los de `/bin`. Lo dice y sale con 1.
- **`observe` ve la GPU por fuera:** cuánto está ocupada, no qué núcleo ejecuta. El tiempo de cada núcleo lo da
  [`gpu`](#qué-hace-la-gpu). Lo que copia y calcula cada función lo dice
  [`osirc optimize --explain`](optimize.md#la-gpu), que compila otra copia del programa: saberlo pide avisos dentro, y
  `observe` no toca el ejecutable.
- **`--lines` y `--replace` no se combinan con `--observe`,** que es la marca de `osirc optimize` y de `osirc gpu`.
