# `osirc run`: ejecutar sin esperar a compilar

`osirc run` ejecuta una función de un módulo sin llamar a ningún compilador y, si el trabajo dura,
pasa solo a código nativo. Un programa con `main` empieza interpretado y se compila mientras tanto (§5). Lo que el
intérprete no admite se compila la primera vez y se guarda (§6). Sirve para probar un programa al momento o para ejecutarlo donde no hay compilador.
Es una opción aparte: la forma normal de usar OSIR sigue siendo `build-lib` y `build-exe`.

```sh
osirc run '--args=x=[7,8]' examples/rolling_hash.osir
osirc run '--args=query=[1,2,3],db=@db.bin,scores=zeros:2,dim=3' --out=scores=scores.bin examples/vector_search.osir
osirc run --explain examples/vector_search.osir
```

Las comillas hacen falta en zsh, que da otro sentido a los corchetes. Un programa con `main` se
ejecuta entero, con su entrada, su salida y sus argumentos. Si usa una biblioteca, se le da con
`--recipes`, sin la línea `module`:

```sh
tail -n +2 lib/texto/texto.osir > build/texto.osir
printf '1 2 3' | osirc run --recipes=build/texto.osir examples/consola/suma.osir
osirc run --recipes=build/texto.osir examples/consola/numeros.osir -- 5
```

## 1. Opciones

| Opción | Qué hace |
| --- | --- |
| `--function=NOMBRE` | Función que se ejecuta. Sobra si el módulo solo tiene una o si es `main`. |
| `--args=NOMBRE=VALOR,...` | Un valor por parámetro. Los tokens (`st`, `eff`) y `unit` no se dan. |
| `--out=NOMBRE=FICHERO,...` | Guarda los slices que escribe la función. |
| `--repeat=N` | Ejecuta N veces, cada una con los argumentos originales, y muestra la mediana y el p95. |
| `--native=auto\|off\|only` | Pasa a nativo si el trabajo dura (por defecto), interpreta siempre, o compila primero y ejecuta solo en nativo. |
| `--explain` | No ejecuta: dice cómo iría cada bucle y por qué. |
| `--recipes`, `--units` | Como en las demás órdenes. |
| `-- ARGUMENTOS` | Los argumentos de un programa con `main`. Van al final. |

Un escalar se escribe como número, `true` o `false`. Un slice, como `[v1,v2,...]`, `zeros:N` o
`@FICHERO`, con los elementos seguidos en binario y en little-endian. Un `bool` ocupa un byte,
0 o 1. La ruta no puede llevar comas. Un fichero se lee directamente en la memoria del slice.
También vale una tubería, como `@/dev/stdin`.

Escribe en stdout los valores devueltos y el principio de cada slice que la función puede
escribir. Sale con 1 si el programa no verifica, si no se puede ejecutar de ninguna forma o si la
ejecución se para, y con 2 si los argumentos no son los de la función. Un programa con `main`
sale con su propio código.

## 2. Semántica

La de la [semántica numérica](numeric-semantics.md), como el código nativo y como `osir-eval`,
el intérprete de referencia:

- Los enteros, `ieee754` y las conversiones dan los mismos bits. El contenido de un NaN no es
  observable.
- Solo donde el tipo dice `reassoc` o `approx`, una reducción suma en otro orden y con FMA. El
  nativo puede elegir otro orden que el intérprete, así que en esos tipos los últimos bits
  pueden cambiar según cuál acabe antes. Con `--native=off` o `--native=only` no cambian.
- Se para donde el código nativo atrapa: índices, desbordamientos con `trap`, divisiones entre
  cero, conversiones que no caben y `where len(..)` que no se cumplen. Al pararse, el contenido
  de los slices que escribía no significa nada.
- Usa un solo hilo. Las pistas y `schedule` no cambian nada.

## 3. Cómo ejecuta cada bucle

El módulo verificado se traduce a un bytecode de registros. Las funciones llamadas se expanden
en el sitio. Se empieza interpretando el bytecode, y un programa corto acaba así. Cuando sus bucles
han hecho 30.000 instrucciones, más 300 por cada una del programa, `run` pasa el bytecode a
instrucciones de la CPU, en el mismo proceso, y sigue por la vuelta en la que iba. En el M4 eso
tarda unos 50 µs, más 0,3 por instrucción: lo mismo que lo ya interpretado, más o menos. Cada
bucle va de una de estas dos formas:

- **Por bloques.** Cada operación del cuerpo se hace sobre 256 vueltas seguidas con una función
  ya compilada y vectorizada, en x86-64 con AVX2 y FMA si la CPU los tiene. Así van `par_for`, `par_map`, `par_map_reduce` y `fold`, si su
  cuerpo es una lista de operaciones y `gamma`, sin otros bucles ni escrituras. Lo que no cambia
  entre vueltas y no puede atrapar se calcula antes. Un índice `base + %i` se lee sin copiar.
  De un `gamma` se hacen las dos ramas y después se elige el valor de cada vuelta. Una rama en la
  que no entra ninguna vuelta del bloque se salta. Una lectura fuera del slice o una división entre
  cero solo paran el programa si la vuelta entra en esa rama.
- **Vuelta a vuelta.** Recorre el cuerpo instrucción a instrucción. Así van
  `theta_seq`, `theta_while`, `par_compact` y los bloques de un `par_blocks`, y los bucles anteriores cuando su cuerpo no
  permite los bloques o cuando dan pocas vueltas, porque entrar en un bloque cuesta más que
  hacerlas. Cuántas son pocas sale de lo que cuesta cada operación del cuerpo de las dos formas; si
  las vueltas no se saben hasta ejecutar, se decide entonces. Los bucles interiores sí pueden ir por bloques. Leer o escribir un `u64`
  byte a byte, como hace `lib/texto`, va en una sola instrucción.

La elección es automática y no cambia el resultado: una suma o un producto `reassoc` van siempre en
el mismo orden. `--explain` la enseña. Las medidas de los `gamma`
por bloques están en
`benchmarks/results/2026-12-24-run-gamma.md`.

**El paso a instrucciones de la CPU** no usa `clang` ni guarda nada:

- Cada instrucción del bytecode pasa a unas pocas de la CPU con el mismo resultado, bit a bit, y las
  mismas comprobaciones. Los valores más usados van en registros. No se comprueba otra vez el índice
  de un bucle que va hasta `len(x)` al leer `x`, y una rama de una o dos operaciones que no pueden
  atrapar se calcula sin saltar.
- Está hecho para ARM64 y para x86-64 con AVX2, FMA y BMI2, en macOS, Linux y Android. En lo demás, o
  si el sistema no da memoria ejecutable, se interpreta. La memoria se escribe primero y se ejecuta
  después: nunca las dos cosas a la vez.
- `OSIRC_RUN_JIT=0` interpreta siempre. `OSIRC_RUN_JIT=1` lo pasa antes de empezar y otro número,
  después de esas instrucciones: solo sirven para probar.
- Las medidas están en
  `benchmarks/results/2026-12-26-run-codigo-de-la-cpu.md`.

## 4. Paso a código nativo

A los 10 ms de trabajo, contando todas las repeticiones, un hilo aparte lanza este mismo `osirc`
en otro proceso, que compila el programa para un hilo de CPU. El intérprete sigue mientras
tanto. Cuando lo compilado está cargado, el nativo empieza la llamada de nuevo desde los
argumentos originales y vale el que acabe antes. Las repeticiones siguientes van ya en nativo,
y `--repeat` dice cuántas han sido. Si entre los dos usan más de 16 MiB, a la vez se
quitarían la caché y tardarían el doble. Lo que solo se lee cuenta una vez, y lo que se escribe o se pide con
`region.alloc`, dos. Entonces, si el intérprete no acaba en otro tanto de lo que llevaba
cuando empezó el nativo, se para y sigue solo el nativo.

Se compila como en `build-lib`, con las mismas órdenes por separado:

- `emit-llvm` y `emit-bindings` a la vez, y después `clang -c`, con las opciones de `build-lib`. El
  objeto es el mismo, byte a byte.
- Solo entran las funciones a las que llega la que se ejecuta, o el `main`. Lo que no es una función,
  como una política o una plantilla, se queda, con lo que nombra.
- En macOS con ARM64 el objeto no se enlaza: `osirc` lo carga en memoria `MAP_JIT`, como el JIT de
  otros lenguajes. macOS revisa cada biblioteca nueva la primera vez que se abre, y eso tarda unos
  160 ms, más que compilarla. En lo demás se enlaza y se abre con `dlopen`.
- El `runtime/osir_io.c` no se vuelve a compilar: se usa el que `osirc` ya lleva para el intérprete, que
  se compiló con él.
- Si el objeto lleva algo que no se sabe cargar (variables por hilo, inicializadores o símbolos que
  no son del sistema), se enlaza. Si necesita el runtime de hilos o falla algún paso, lo hace
  `build-lib` entero.

Además:

- Si el intérprete acaba antes, `run` devuelve el control y la compilación termina por su
  cuenta, para que la próxima ejecución la encuentre hecha. Suele tardar unas décimas de segundo.
  Si pasa de 60 segundos, se corta. Si la ha enlazado, la carga una vez, para que macOS la
  revise ya, con un máximo de 10 segundos. Como mucho quedan dos a la vez: las demás se paran al acabar
  `run`, y también cuando no se va a guardar la biblioteca.
- Con Ctrl-C se paran `osirc` y `clang`, salvo en un programa que se está interpretando (§5), y se borran sus ficheros temporales. Todos van a la
  carpeta de esa compilación, también los que crea `clang` por su cuenta.
- Si el código nativo atrapa, el motivo lo da el intérprete.
- Si no se puede compilar, `run` sigue interpretando sin decir nada. `--native=only` dice por
  qué. Pasa si no hay `clang`, si la función devuelve más de un valor o si algo del módulo solo
  lo admite el intérprete.
- Los slices que la función escribe se copian una vez más. Los que solo lee se comparten.
- La biblioteca se guarda y las ejecuciones siguientes del mismo programa la cargan al
  empezar, sin esperar a los 10 ms ni llamar a `clang`.
- Está hecho para macOS y Linux, con ARM64 y x86-64. En lo demás, `run` solo interpreta.
  Está probado en ARM64, en macOS y en Linux, y en x86-64 en Linux.

Las bibliotecas van a `~/Library/Caches/osirc/run` en macOS y a `~/.cache/osirc/run` en Linux.
`OSIRC_RUN_CACHE=DIR` cambia la carpeta y `OSIRC_RUN_CACHE=0` no guarda nada.

- Se vuelve a compilar si cambia el programa, las recetas, `osirc`, `clang`, la CPU o una
  variable `OSIR*`. Los argumentos no cuentan. Cada función del módulo que se ejecuta se guarda aparte.
- Se guardan la biblioteca, su cabecera y una suma de comprobación, no el fuente. Si la suma no
  cuadra, se descarta sin cargarla.
- La carpeta solo se usa si es de quien ejecuta y nadie más puede escribir en ella.
- Al guardar una se borran las que llevan 30 días sin usarse y, si entre todas pasan de
  256 MiB, las más antiguas.
- Un programa que siempre acaba antes de los 10 ms no se compila. Ejecutarlo una vez con
  `--native=only` deja su biblioteca guardada.

## 5. Programas

Un programa es una función `main` con la firma de `build-exe` ([`io.md`](io.md) §1). `argv[0]` es
la ruta del fichero `.osir`. No admite `--args`, `--out` ni `--repeat`, y sale con el código de
`main`.

**La primera vez** no espera a `clang`. El intérprete ejecuta `main` y hace la entrada y salida con
el mismo `runtime/osir_io.c` que un programa compilado. Mientras, se compila aparte el programa
entero. `main` no se puede repetir, porque ya habría leído y escrito, así que se cambian por las
compiladas las funciones a las que llama:

- Se cambia una función si tiene algún bucle y no usa `io.*`, ni ella ni las que llama. El
  resto se interpreta hasta el final.
- Si lo compilado llega a mitad de una de esas funciones, los slices que puede escribir vuelven a
  como estaban y se llama a la compilada desde el principio. Para eso se copian antes, hasta
  64 MiB en total. A partir de ahí espera a lo compilado.
- **Las de `--recipes` se compilan una vez para todos.** Se guardan aparte, y otro programa con las
  mismas recetas las usa ya compiladas desde el principio. El programa se compila sin las
  funciones de las recetas que nadie nombra, para acabar antes.
- **Las ya compiladas no se vuelven a comprobar.** Pasaron todas las comprobaciones con el mismo
  texto y el mismo `osirc`, y comprobar una llamada solo pide la firma
  ([`type-and-effect-rules.md`](type-and-effect-rules.md) §5). Por eso `run` lee sus firmas y no
  sus cuerpos. El programa sí se comprueba entero, y otra vez al compilarlo. Se hace por el camino
  completo, con los mismos mensajes, si hay algún error, si el programa tiene algo más que
  funciones, si repite un nombre de las recetas, si las recetas declaran `type` o `foreign`, o con
  otras opciones que `--recipes`, `--native=auto`, `--explain` y `--time-passes`. Las funciones de
  las recetas que usan `io.*` van siempre con su cuerpo.
- Si `main`, o una función con `io.*`, tiene un bucle propio que no hace `io.*` en cada vuelta y da
  más de 4096, o no se sabe cuántas, el programa se compila antes de empezar: ese bucle no se
  podría cambiar. Pasarlo a una función evita la espera.
- También se compila antes si no se va a guardar, con `OSIRC_RUN_CACHE=0`, y con `--native=only`.
  `--native=off` lo interpreta entero, y también se interpreta entero si no se puede compilar.

`--explain` dice cuál de los dos caminos sigue, qué funciones faltan por compilar y cuáles no se han
vuelto a comprobar.

**Las siguientes veces** carga el programa ya compilado y llama a su `main`, sin analizar el
fuente. La clave es el texto del programa, así que ya pasó todas las comprobaciones.

Las señales, la entrada y la salida son las de un programa normal. Con Ctrl-C acaba en el acto, y lo
que se estuviera compilando termina por su cuenta (§4). Si se para, acaba con la misma
señal que el ejecutable de `build-exe`. Interpretado, dice además por qué. En los tipos `reassoc` y
`approx`, los últimos bits pueden cambiar entre la primera vez y las siguientes (§2).

## 6. Lo que el intérprete no admite

El intérprete no admite las funciones que usan:

- `f16`, enteros de 128 bits o registros;
- funciones externas o los intrínsecos `osir.*`;
- `variant`, que elige según la máquina, y las consultas `env.*`;
- operaciones atómicas, slices comprimidos y `theta_seq` con `spans`;
- recursión;
- `io.*`, si se da por `--function`. En un programa con `main` sí las admite, salvo `io.stream` e
  `io.read_at`: con ellas se compila antes el programa entero.

`run` las compila sin esperar a los 10 ms, guarda la biblioteca como en el §4 y las ejecuta solo
en nativo. La primera vez se espera a `clang`. `--native=off` las rechaza con el nombre de lo que
falta, y `--explain` también lo dice.

- La función se ejecuta una sola vez por repetición, así que su entrada y salida no se duplica.
- Lo que deje pendiente con `io.post` sale antes que los resultados.
- Si atrapa, no se sabe en qué comprobación: el intérprete no puede repetirla.

Límites:

- Los parámetros y lo que devuelve la función tienen que ser de los tipos que admite el
  intérprete. Tampoco puede devolver un slice. Lo que no se interpreta, además, solo puede
  devolver un valor.
- El `osirc` compilado donde no hay un compilador de C, o para otra máquina, no interpreta
  `io.*`: compila antes los programas.

Pendiente: usar varios hilos, instrucciones vectoriales en los bucles que van vuelta a vuelta y una pista con la que el autor fije el modo de un bucle. Las medidas están en
`benchmarks/results/2026-12-23-osirc-run.md` y, las
de los programas, en
`benchmarks/results/2026-12-23-run-biblioteca.md`;
la comparación con otros lenguajes en diez programas, en
`benchmarks/results/2026-12-26-run-codigo-de-la-cpu.md`.

## 7. Separación de la compilación

El intérprete está en `crates/osir-run`, que solo depende de `osir-core` y lleva dentro
`runtime/osir_io.c`, sin cambios. Lo que pasa el bytecode a instrucciones de la CPU (`src/jit.rs`) es
parte de esa caja y tampoco lo usa nadie más. Lo usa únicamente
`crates/osirc/src/correr.rs`, y solo con la orden `run`. El paso a nativo lanza las órdenes
normales de `osirc` en otros procesos y no usa por dentro nada que genere código. Ninguna caja que analiza,
optimiza o genera código depende de `osir-run`. Lo comprueba `crates/osirc/tests/run.rs`.
`benchmarks/run/identico.py BASE CANDIDATO` compara byte a byte lo que generan dos `osirc`.
