# `osirc optimize`: decidir para el programa entero

```sh
osirc optimize servidor.osir --workload conversaciones.json \
    --objective latency --memory 22GB --budget 30m -o servidor.perfil
osirc build-exe --threads=8 --cpu-profile=servidor.perfil servidor.osir
```

`tune-cpu` mide un núcleo aislado con las formas que se le dicen. `optimize` ejecuta el programa
completo con su carga real, ve qué hace, prueba alternativas y guarda las que mejoran el programa,
no el núcleo. No reconoce programas, modelos ni funciones: solo elige entre versiones que el
compilador o el autor ya dan por equivalentes. Sin una mejora demostrada, el perfil no decide nada.

| Opción | Qué hace |
|---|---|
| `--workload=FICHERO` | La carga (abajo). Obligatoria. |
| `--objective=latency\|p95\|throughput\|serving\|memory` | Lo que se quiere mejorar. Por defecto, `latency`. `serving`, para un servidor: la latencia y el ritmo por igual. |
| `--memory=N` | Memoria máxima, con unidad (`22GB`, `512MiB`). Lo que se pase no vale. |
| `--budget=TIEMPO` | Cuánto puede tardar (`90s`, `30m`, `2h`). Por defecto, `10m`. |
| `--threads=N` | Hilos como mucho, y los de la referencia. Por defecto, los del equipo. |
| `--target=cpu\|auto` | Con `auto`, prueba también a repartir con la GPU. |
| `--only=EJES` | Busca solo en eso: `options`, `threads`, `target`, `constants`, `graphs`, `variants`, `kernels`, `cache`, separados por comas. La caché requiere petición explícita. Lo demás se queda como está. Sin `target`, `--target=auto` no se prueba: es el de todas las versiones, también el de la referencia. |
| `--explain` | Ejecuta la carga, y dice qué ha visto y qué probaría. No necesita `-o`. Observa siempre, también con `--only`. Con `--target=auto`, además, [qué haría con la GPU](#la-gpu). |
| `-o PERFIL` | Lo que ha ganado, para `--cpu-profile`. |

Los valores valen con `=` o separados por un espacio. Funciona en Linux y macOS.

### Caché de la última llamada y fusiones

Con `--only=cache` se prueban contracciones de CPU `f32` o `panel16` sin política del autor,
con entradas repetidas y salidas observables en todos los casos. Se prueba `reuse(last,L)` con
el mayor tamaño observado admisible, hasta 65.536 elementos por buffer. La clave compara los bits
de las dos entradas. Una forma que no cabe sigue la ruta normal. Se conserva solo la última llamada
por función e hilo, incluidos los datos privados. Para una matriz de pesos K × N, reserva hasta
`4 * (2 * L + K * N) + 8` bytes por función e hilo. El perfil guarda el límite, nunca los valores.
Los casos deben exponer las salidas que se quieran comprobar. La comparación cubre lo que devuelven.

El mismo eje prueba `reuse(prefix,L)` para contracciones cuadradas y grafos de CPU
sin política, con filas independientes de igual anchura en la entrada y la salida.
Por ejemplo, si en 50 peticiones de 64 filas solo cambia la última, `--explain`
registra 49 llamadas con 3.087 filas compartidas en total. En una pasada aparte se compara
cada fila con la de la última llamada admisible del mismo hilo, hasta la primera diferencia.
Se exige igualdad bit a bit de todos los parámetros. Se admiten hasta seis buffers de parámetros
con 65.536 elementos en total y 65.536 elementos de entrada. Quedan fuera atención y selección
de filas. El perfil guarda `prefix FUNCIÓN L`. La reserva por hilo es de `8*L + 4*P + 40`
bytes para P elementos de parámetros. La [política de filas](recipes.md) comprueba de nuevo
los tamaños y los bits en cada llamada. Si al combinar tramos de distintas formas aparecen
NaN o infinitos, se recalcula la llamada entera y se invalida la copia. Así se conserva la
selección de bits de NaN del núcleo de la forma original. El optimizador mide el programa completo con las copias
y descarta la candidata si las salidas difieren o las rondas no confirman la mejora.

Con `--only=kernels --graph-space=search` se calibra cada grafo f32 elegible sin política explícita
en los espacios `classic`, `memory`, `stages` y `full` con las formas observadas. Se comparan
los perfiles en el programa completo. También se puede elegir un espacio concreto. En MCP se llama
`espacio_grafos`. Para ver qué se probaría, añade `--explain`.

## La carga

```json
{
  "osir_workload": 1,
  "options": [{"name": "hilos", "values": [[], "-T2", "-T4"]}],
  "cases": [
    {"name": "grande", "args": ["{option:hilos}", "-c", "grande.bin"]},
    {"name": "chico", "args": ["{option:hilos}", "-c", "chico.txt"], "weight": 8},
    {"name": "ocho", "args": ["{option:hilos}", "-c", "grande.bin"], "parallel": 8, "holdout": true}
  ]
}
```

| Clave de un caso | Qué es |
|---|---|
| `name` | Su nombre en el informe. |
| `args` | Los argumentos del programa. |
| `command` | En vez de `args`: un cliente que usa `{program}`. Obligatorio en una biblioteca. |
| `stdin`, `env` | Fichero de entrada y variables de entorno. |
| `weight` | Cuántas veces cuenta. Por defecto, 1. |
| `parallel` | Copias a la vez, de 1 a 256: el nivel de concurrencia de ese caso. |
| `level` | Cuántas peticiones tiene en marcha el programa en ese caso, de 1 a 255. Solo para las [opciones por nivel](#un-valor-por-nivel). |
| `measure` | `wall` (el proceso entero, por defecto) o `reported` (lo dice el cliente). |
| `check` | `output` (la salida tiene que ser la misma, por defecto) o `status` (basta con que salga bien). |
| `outputs` | Ficheros que escribe en `{tmp}/` y que también tienen que ser iguales. |
| `holdout` | Reservado: la búsqueda no lo ve, y al validar tiene que ir bien también. |

- Las rutas parten del directorio del fichero de carga, o de `cwd`.
- `"runs": N`, junto a `cases`, es para clientes caros, como el de un servidor: cada ronda son N
  ejecuciones (de 1 a 31), sin una de calentamiento, y las respuestas se comprueban en todas, no en
  una pasada aparte. Todos los casos tienen que ser `reported`, calentar por su cuenta y dar al menos
  5 tiempos por ronda. Con `"runs": 1`, validar son 9 ejecuciones de cada caso; sin él, 54.
- `options` son ajustes del propio programa. El primer valor es el de hoy. Un valor puede ser un
  argumento, varios o ninguno. El compilador no puede ponerlos por su cuenta: dice cuál usar.
- **Cliente** (`"measure": "reported"`): escribe `osir-ms NÚMERO` por petición y, si quiere,
  `osir-per-second NÚMERO` y `osir-memory-bytes NÚMERO` (la memoria de un servidor o de la GPU, que
  el sistema no ve en el cliente). Con varias copias, los ritmos se suman y de la memoria vale la
  mayor. Tiene que comprobar él las respuestas y salir con error si alguna no vale. Un límite del
  servicio, como cuánto puede pararse una respuesta, se pone igual: sale con error si se pasa, y el
  informe dice por qué. Su salida lleva tiempos y no se compara: lo que tenga que ser igual va en
  `outputs`.
- Al acabar un caso se mata lo que haya dejado en marcha. Con Ctrl-C, también, y se borran los
  ficheros temporales.
- Un error en el fichero se dice con su línea y su columna, antes de ejecutar nada.

### Un valor por nivel

Lo mejor con un usuario puede no serlo con doce. Si el programa sabe cambiar un ajuste según las
peticiones que tenga en marcha, la carga lo dice con `"by_level": true`, y cada caso, su nivel:

```json
"options": [{"name": "huecos", "values": ["1", "3", "5"], "by_level": true}],
"cases": [
  {"name": "uno", "level": 1, "args": ["--huecos", "{option:huecos}"]},
  {"name": "ocho", "level": 8, "args": ["--huecos", "{option:huecos}"]}
]
```

La búsqueda puede dar entonces una tabla: `1:5,3` es 5 con una petición en marcha y 3 con más. El
programa tiene que entenderla, y cambiar de valor sin cambiar lo que contesta.

- Se parte del mejor valor para todos. Un nivel solo se aparta de él si ahí gana más de un 2 %.
- No hacen falta más medidas: en un caso, el programa usa el valor de su nivel. Lo que se ejecuta
  aparte es la tabla que sale, por si no la entiende o no cabe en `--memory`.
- Entre dos niveles medidos vale lo del mayor, y por encima del último, lo del último.
- Todos los casos sin reservar llevan su `level`, y no pueden ser todos el mismo. Uno reservado puede no
  llevarlo, como una mezcla. Cada valor es una palabra sin `,` ni `:`.
- Pon varios casos por nivel si el tiempo depende de la suerte: con uno, el valor se ajusta a ella.

## Qué hace

1. **Referencia.** Compila el programa como está y ejecuta cada caso. Si dos ejecuciones no escriben
   lo mismo, se para: no hay con qué comparar.
2. **Observa.** Compila otra copia con avisos (`--observe`) y ve, por función: tiempo, llamadas,
   tamaños, reservas, repartos entre hilos, quién la llama y qué llamadas repiten una entrada.
   Los avisos cuestan, así que esos tiempos solo ordenan la búsqueda. Nunca deciden. Un caso que
   con ellos tarda demasiado se deja sin observar, y entonces se prueba todo.
3. **Busca** una decisión cada vez, empezando por la que más tiempo toca, en dos pasadas como mucho.
   Lo que afecta a menos de un 2 % de lo que dura el programa no se prueba. Dos candidatas con el
   mismo binario se miden una sola vez. Con `memory`, manda el caso que más ocupa y los demás
   desempatan.
4. **Quita lo que sobra.** Mide el resultado sin cada una de sus decisiones. La que aporta menos de
   un 1 % se va.
5. **Valida** con muestras nuevas, en tres rondas, con dos copias de la referencia: lo que se
   lleven entre ellas es lo que no significa nada. El orden de las versiones se baraja siempre. Si lo
   elegido no lo demuestra, se valida también lo que llevaba justo antes, y nada más: con muchos
   intentos, alguno saldría bien por casualidad.

| Decisión | De dónde sale |
|---|---|
| Opciones del programa | `options` de la carga, una para todos o [un valor por nivel](#un-valor-por-nivel) |
| Hilos del programa | `--threads` y menos: la mitad, 2 y 1 |
| Hilos de una función | Lo mismo, en cada función que reparte trabajo |
| Constantes | `autotune(a, b, ...)` en un `specialize` ([recetas](recipes.md)) |
| Algoritmo de un grafo | `autotune(algorithms(...))` de un `schedule`: qué fusionar o reutilizar, medido en el programa |
| Ramas | Los [`variant`](variant.md) que solo miran hilos y caché |
| Núcleo por tamaño | `tune-cpu`, con los tamaños **observados** y el espacio de grafos elegido |
| Caché por hilo | `--only=cache`, si se observaron entradas o prefijos repetidos y la carga comprueba las salidas |
| CPU o GPU | `--target=auto` |

- Un `variant` que mira tamaños, parámetros, memoria o GPU no se toca: su condición puede decir cuándo
  una rama es **correcta**, no solo cuándo es rápida.
- El concurso de `autotune(algorithms(...))` se hace una vez, para la referencia. Las candidatas y el
  perfil llevan su resultado, así que lo que se compila es lo que se midió. Los que tienen `verify` o
  un objetivo de recursos se quedan como salgan. Si el programa elige con `autotune` su reparto con la GPU, no
  se prueba `--target=auto`.

Una candidata queda fuera si no compila, atrapa, no acaba (10 veces lo que la referencia, y 10 s como
mínimo), escribe otra cosa o se pasa de `--memory`.

**Se acepta** si el objetivo baja al menos un 5 % en cada una de las tres rondas frente a la mejor copia de
la referencia, y el control, con las tres juntas, no sube más de un 2 % frente a la peor. Además, la mediana de ningún caso, tampoco
de los reservados, puede subir más de un 2 %.

| Objetivo | Baja | Control |
|---|---|---|
| `latency` | mediana | p95 |
| `p95` | p95 | mediana |
| `throughput` | tiempo por unidad de trabajo | p95 |
| `serving` | media geométrica de la mediana y del tiempo por unidad de trabajo, caso a caso | p95 |
| `memory` | memoria máxima | mediana |

Con `serving`, un 1 % vale lo mismo en la latencia que en el ritmo, y en un caso rápido que en uno
lento. Con `latency`, un servidor aceptaría escribir más despacio para contestar un poco antes. El
cliente tiene que decir su ritmo.

`--memory` es para todas las copias de un caso a la vez. Si la referencia no cabe, se acepta la más
rápida que quepa, aunque sea más lenta que la referencia. El informe dice qué caso empeora.

## Un servidor de modelos

`benchmarks/optimize/servidor.py` es un cliente para
`osir-llm`: lo arranca con los ajustes que le toquen, le lanza conversaciones a la vez y mide el
primer token, el ritmo, la memoria y las pausas. Cada usuario empieza con su conversación ya leída.
Las peticiones son siempre las mismas, y las respuestas también tienen que serlo.

```sh
python3 engine/programa.py osir-llm build/osir-llm   # deja al lado build/osir-llm.osir, con todas sus fuentes
osirc optimize build/osir-llm.osir --workload=benchmarks/optimize/glimmer-l4.json --only=options \
    --target=auto --objective=serving --budget=70m -o servidor.perfil   # en la tarjeta
osirc optimize lib/llm/elige.osir --workload=benchmarks/optimize/glimmer-simulado.json --only=options \
    --objective=serving --budget=40m -o simulado.perfil   # sin ella: el tiempo de cada vuelta, por cuenta
```

Con `--simula` no hacen falta la GPU ni el modelo. El planificador es el de verdad y lo que tarda cada
vuelta sale de lo medido en una L4. Sirve para descartar sin gastar tarjeta, no para dar cifras.

`osir-llm` lee esas conversaciones cada vez que arranca: en una L4, unos tres minutos con ocho usuarios. Y
no escribe lo observado al parar, así que con él no vale `--explain`. Para eso, `--lote BIBLIOTECA`
arranca `engine/sirve.py`, que además guarda lo leído y no lo repite.

## El perfil

Es texto (`osir-program-v1`): la firma, las medidas de las tres rondas, lo observado, lo que se probó
y las decisiones. `osirc plan --cpu-profile=PERFIL` lo cuenta todo.

- Compilar con él genera **el mismo código que escribir esas decisiones a mano**. No lleva código.
- Vale para ese fuente, esas recetas, esa CPU, ese número de hilos, ese `osirc` y ese clang. Si algo
  cambia, se avisa y se compila como sin perfil.
- `--threads` tiene que ser el de la medida, o no ponerse: el perfil pone los suyos. Uno que no decide
  nada no cambia nada, tampoco los hilos. Con `--baseline` y `--no-opt` se ignora.
- No se combina con `--config` ni con otro perfil.

## Observar sin optimizar

`build-exe` y `build-lib` admiten `--observe`. El programa hace lo mismo y, al acabar, escribe lo que
ha visto en `$OSIR_OBSERVE.<pid>`. Con `OSIR_OBSERVE_REPEAT=1` mira además si las entradas se repiten,
que obliga a leerlas (hasta 256 MiB por función; una entrada que ya no cabe no se mira). Solo se vigilan las funciones con bucles, reservas o
E/S. Sin la opción, el programa no lleva nada de esto.

Por defecto el informe de repeticiones es informativo. `--only=cache` añade la medición
de prefijos por hilo (`OSIR_OBSERVE_REPEAT=2`, hasta 20.000 llamadas y 256 MiB leídos
por función e hilo para los prefijos) y la búsqueda acotada descrita arriba.

### La GPU

Con `--target=auto`, lo observado incluye lo que cada función hace con la GPU: cuánto sube y por qué, cuánto
baja y por qué, en cuántas copias, cuánto calcula y cuánto se la espera.

```sh
osirc optimize build/libllm_lote.osir --workload=benchmarks/optimize/motor-pequeno.json --only=options --target=auto --explain
```

```text
Lo que haría con la GPU:
  calcula 3.0 ms en 10 núcleos, y el programa la espera 23.4 ms
  suben 40.0 MiB en 10 copias (15.9 ms) y bajan 40.0 MiB en 10 (94.9 ms). La que más mueve es scale, con el 100 %
  scale: 3.0 ms en 10 núcleos; sube 40.0 MiB en 10 copias (15.9 ms), memoria que no es residente: se copia en cada llamada; ...
```

Si la referencia va en la CPU, `--explain` ejecuta la carga una vez más, con la GPU, solo para verlo. Un programa que no
funciona sin GPU, como ese motor, lleva `--only=options`: así la GPU va ya en la referencia. Las
cifras van multiplicadas por el `weight` de cada caso, como las demás.

En `$OSIR_OBSERVE.<pid>` es una línea por función y cosa, `g FUNCIÓN COSA VECES BYTES NS`:

| Cosa | Qué es |
|---|---|
| `sube_zona` | Memoria residente, la primera vez |
| `sube_cambio` | Memoria residente que el programa ha cambiado |
| `sube_suelto` | Memoria que no es residente: se copia en cada llamada |
| `sube_paso` | Escalares y otros argumentos pequeños |
| `baja_salida` | La salida de un bucle suelto, en cada llamada |
| `baja_pide`, `baja_cpu` | Lo que el programa pide, y lo que vuelve porque va a tocarlo la CPU. Es de la función que lo escribió |
| `baja_trampa` | La comprobación de si algo ha fallado |
| `calcula` | Kernels, y lo que han durado en la GPU |
| `espera` | Veces y tiempo que el programa se queda parado hasta que la GPU acaba, también mientras calcula |
| `compila` | Preparar un kernel. Solo la primera vez |
| `dentro` | Copias de un sitio a otro de la GPU |

- **`-` no es ninguna función.** En un lote, los escalares de muchos kernels suben en una sola copia: su tiempo no se
  puede repartir, y es de `-`. La memoria suelta que viaja en esa copia sí se apunta a su función, con sus bytes y sin
  contar otra copia. Lo que se pide desde fuera de un bucle también es de `-`.
- **Los kernels se miden de uno en uno.** Con CUDA, mientras se observa no hay grafos; con Metal, cada kernel va en su
  propio envío. Así se sabe de quién es cada uno, pero el programa va más despacio y con más esperas que de normal.
- **Copiar y esperar van aparte.** Si una copia se encuentra la GPU ocupada, el rato de cola es espera.
- **En un Mac no se copia nada**, porque la GPU usa la misma memoria: solo salen cálculo y esperas. Las copias aparecen
  con `OSIR_GPU_MEMORY=copy` o cuando no se puede compartir. Neural Engine no se cuenta.
- Copias, bytes, kernels y esperas son los del driver, uno por uno. `engine/bench/cuentas_gpu.py` lo comprueba con otra
  cuenta que se pone entre OSIR y CUDA.

## Límites

- **Una decisión cada vez.** Dos cambios que solo ganan juntos no se encuentran.
- **La carga manda.** El perfil es bueno para lo que hay en ella. Reserva algún caso con `holdout`.
- **«Igual» es igual en estos casos.** `autotune` y `options` solo deben llevar valores que el autor
  sabe equivalentes.
- **Memoria:** la residente máxima del proceso. La de la GPU, solo si la dice el cliente.
- **No decide todavía** qué datos se quedan en la GPU ni qué guardar entre peticiones: lo que mueve cada función se
  dice, y decide el autor. El plan está en docs/43.
