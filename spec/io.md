# Entrada y salida: programas completos en OSIR

**Estado: fase 1 implementada, 20-12-2026** (§7.1: `build-exe`, `main`, `io.open`, `io.size`, `io.map`, `io.write`, `io.close` y `lz4d` en `lib/compress/lz4d.osir`). **Desde el 23-12-2026** también: escribir sin esperar, mirar si hay datos, sockets, reloj, vistas con otro tipo y textos fijos (§3). El resto sigue siendo [Propuesta]. Antes de la fase 1, OSIR solo generaba bibliotecas (`osirc build-lib`): el programa principal estaba en C, Python o Java, y el único acceso al sistema era `foreign.call` con el token `st<world>` (spec/type-and-effect-rules.md §2.3).

**Lo que la fase 1 cambió de la propuesta** (las secciones de abajo ya lo dicen así):
- El descriptor es `i32<wrap>`, no `opaque`: `opaque` se baja como puntero y un descriptor es un entero. 0, 1 y 2 son la entrada, la salida y la salida de errores.
- `eff<io>` no hace falta todavía: el orden lo da `st<world>`, como en `foreign.call`.
- `io.write(fd, buf, w)` escribe seguido (`write` en bucle, también en tuberías), sin token de la región: lee `buf` como una lectura indexada (`E207`). Un búfer que la función llena se congela antes con `region.freeze`, o se pasa su token: `io.write(fd, buf, s, w)` devuelve también `s'` y deja reutilizar el búfer. La escritura posicional (`pwrite`) queda para `io.write_blocks`.
- Un `theta_while` puede llevar `st<world>`: la E/S en un bucle secuencial va en orden. lz4d descomprime así por trozos de 4 MiB (docs/07 §5.82).
- `main` recibe y devuelve `sa: st<A>`, para poder partir `argv` con `region.split`.
- La copia plana de los argumentos la hace el `main` de C del runtime (una vez, unos bytes).

## 0. Requisito: primitivas de muy alto rendimiento

La E/S no es un añadido de conveniencia. Cada primitiva tiene que ir **al menos tan rápido como la herramienta del sistema** que hace lo mismo, medido hasta el techo físico, y aprovechar lo que OSIR sabe de la memoria:

1. **Sin copias.** Un fichero se mapea como una región congelada (`io.map`), que se lee por índice y en paralelo sin sincronizar, como una región de `region.freeze`.
2. **Directo a regiones propias.** `io.read` y `io.write` leen y escriben en la región que da el programa, sin búferes intermedios ni la capa de `stdio`.
3. **Llamadas al sistema sin capas caras.** En Linux, la instrucción `syscall` emitida en línea. En macOS la interfaz de llamadas no es estable, así que se usan los envoltorios de libSystem, que son una llamada fina. Nunca `FILE*`, ni cerrojos, ni `errno` en TLS cuando se puede evitar.
4. **Por bloques y en paralelo.** `io.read_blocks` y `io.write_blocks` hacen muchas lecturas o escrituras posicionales (`pread`, `pwritev`) repartidas entre hilos en un solo nodo. Así el cuerpo de un `par_*` sigue siendo puro (regla de `E401`) y la E/S se reparte igual.
5. **Solapada con el cálculo.** Leer el bloque k+1 mientras se procesa el k, con doble búfer (`region.split`). En Linux, io_uring con las regiones registradas como búferes fijos, en una fase posterior.
6. **No afecta al rendimiento actual.** Quien no usa E/S no paga nada:
   - un módulo sin `io.*` genera el mismo LLVM que hoy, byte a byte, y el mismo binario;
   - el runtime (`runtime/osir_rt.c`) no gana comprobaciones ni estado en las rutas que ya existen: lo que necesite la E/S va en funciones aparte que solo se enlazan si el módulo las usa;
   - el verificador y el planificador no cambian lo que deciden para un módulo sin `io.*`.

   Cada fase lo comprueba antes de entrar: el LLVM de todos los ejemplos y bibliotecas (`examples/`, `lib/`, `benchmarks/deberta/deberta_layer.osir`) igual byte a byte antes y después, y los bancos de LZ4 y de mDeBERTa emparejados, con A/A, dentro del ruido.

Cada primitiva entra con su banco frente al sistema (§6), con orden aleatorio, prueba A/A y tabla en docs/07.

## 1. Programa ejecutable

`osirc build-exe prog.osir -o prog` genera un ejecutable para la máquina destino (`-march=native`, como `build-lib`). El punto de entrada es:

```osir
fn main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>,
           sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)
```

- Los argumentos van planos, sin listas anidadas: `argv` tiene todos los argumentos seguidos y `argi[k]..argi[k+1]` delimita el k-ésimo (`argi` tiene argc + 1 posiciones). El `main` del proceso, de `runtime/osir_io.c` o el que escribe el compilador en los programas sin C, los copia seguidos una vez al empezar.
- `code` es el código de salida del proceso (de 0 a 255; más de 255 sale como 255).
- En el objeto, el `main` de OSIR se llama `osir_main`; `build-exe` comprueba la firma.
- Con `--target=auto`, los bucles compatibles van también en la GPU, como en `build-lib`. Para encolarlos en un lote y registrar los búferes, el programa declara las funciones del runtime (`osir_rt_lote_inicio`, `osir_rt_lote_fin` o, sin esperar, `osir_rt_lote_suelta`, y `osir_rt_residente`) con `foreign "C"` y les presta la memoria con `lend` (regla FOREIGN-LEND). Por defecto, `cpu`.
- **Productos de dos matrices `f32` en un lote.** Sueltos van por bloques en la CPU, que suele ganar. Dentro de un lote se quedan en la GPU si el bucle tiene código para ella: si no, la GPU tendría que acabar lo encolado y esperar. Lo mismo vale para `build-lib`.
- Una trampa termina el proceso con un código distinto de cero y un mensaje en la salida de errores.

## 2. Tipos

- **El descriptor** es `i32<wrap>`. La entrada, la salida y la salida de errores son 0, 1 y 2.
- **Errores como valores.** Toda primitiva que puede fallar devuelve `err: u32<wrap>`, con 0 si fue bien y el código del sistema si no. El verificador exige usarlo: un `err` que no llega a ninguna comparación ni sale de la función es `E601`. No hace falta un tipo suma todavía; si `variant` o un tipo resultado llegan después, se cambia la firma, no la semántica.
- Las rutas son slices de bytes, sin terminador. El backend las copia a la pila con el cero final; una ruta de más de 4.096 bytes da `err` (ENAMETOOLONG), no trampa.

## 3. Primitivas

Todas consumen y devuelven `st<world>`, como `foreign.call` (regla FOREIGN-EFFECT), y no valen en cuerpos puros (`E401`). Las firmas de la fase 1:

```osir
(%fd, %err, %w1) = io.open(path, flags, w)                     ; flags: 0 lee, 1 escribe/crea/trunca, 2 lee/escribe/crea/trunca, 3 directo (F_NOCACHE/O_DIRECT), 4 exclusivo (O_EXCL), 5 exclusivo + directo, 6 lee sin caché
(%n, %err, %w1) = io.size(fd, w)
(%err, %w1) = io.preallocate(fd, len, w)                         ; F_PREALLOCATE en macOS, fallocate en Linux
(%x, %sx, %err, %w1) = io.map<F>(fd, off, len, w)                ; x: slice<F, shr, u8<wrap>>, sx: st<F>
(%x, %sx, %err, %w1) = io.map_out<F>(fd, off, len, w)            ; x: slice<F, mut, u8<wrap>>, sx: st<F> (ftruncate + MAP_SHARED)
(%n, %err, %s1, %w1) = io.read(fd, buf, off, s, w)               ; pread en buf mutable (si el descriptor no lo admite, read secuencial: vale para tuberías y terminales)
(%n, %err, %s1, %w1) = io.read_at(fd, buf, at, len, off, s, w)   ; pread de len bytes en buf[at..at + len) (§3.4)
(... , %w1) = io.stream<alimenta, trabaja, [ordena,] recoge>(puestos, bytes, ..., w) ; bloques en paralelo y en orden (§3.4)
(... , %w1) = io.stream<alimenta, trae, trabaja, ordena, recoge>(puestos, entrada, salida, ..., w) ; con dos búferes por puesto
(%h, %p, %w1) = io.read_start<P>(fd, buf, off, len, s, w)        ; pread en segundo plano (hilo lector)
(%h, %p, %w1) = io.read_ahead<P>(fd, buf, off, len, s, w)        ; lectura anticipada de hasta len bytes
(%n, %err, %s1, %w2) = io.read_wait<P -> R>(h, buf, p, w1)       ; devuelve st<R>
(%n, %err, %w1) = io.write(fd, buf, w)                           ; escribe todo buf; n = bytes escritos
(%n, %err, %s1, %w1) = io.write(fd, buf, s, w)                   ; igual, con el token de la región de buf
(%h, %p, %w1) = io.write_start<P>(fd, buf, len, s, w)            ; escritura en orden en segundo plano
(%h, %p, %w1) = io.pwrite_start<P>(fd, buf, off, len, s, w)      ; pwrite posicional en paralelo (pool de hilos)
(%n, %err, %s1, %w2) = io.write_wait<P -> R>(h, buf, p, w1)      ; espera write_start o pwrite_start y devuelve st<R>
(%err, %w1) = io.close(fd, w)
(%n, %err, %s1, %w1) = io.post(fd, buf, at, len, s, w)           ; encarga y sigue: n = len si ha entrado, 0 si no (§3.2)
(%err, %w1) = io.flush(fd, w)                                    ; espera lo encargado a fd y da su error (§3.2)
(%n, %err, %s1, %w1) = io.read_some(fd, buf, at, len, s, w)      ; lo que haya ahora; 0 = final (§3.3)
(%n, %err, %s1, %w1) = io.write_some(fd, buf, at, len, s, w)     ; lo que quepa ahora; puede ser 0 (§3.3)
(%n, %err, %s1, %w1) = io.poll(tabla, n, plazo_ns, s, w)         ; cuántos descriptores tienen algo (§3.3)
(%fd, %puerto, %err, %w1) = io.listen(dir, puerto, w)            ; escucha en TCP sobre IPv4 (§3.3)
(%c, %err, %w1) = io.accept(fd, w)                               ; -1 sin error si no hay nadie (§3.3)
(%ns, %w1) = io.clock(w)                                         ; nanosegundos, siempre hacia delante (§3.3)
(%fd, %err, %w1) = io.connect(dir, puerto, plazo_ns, w)          ; se conecta a otro equipo por TCP (§3.5)
(%err, %s1, %w1) = io.allgather(nodos, yo, buf, cortes, plazo_ns, s, w) ; cada equipo pone su trozo y todos acaban con todo (§3.5)
(%h, %p, %w1) = io.allgather_start<P>(nodos, yo, buf, cortes, plazo_ns, s, w) ; igual, en segundo plano (§3.6)
(%err, %s1, %w2) = io.allgather_wait<P -> R>(h, buf, p, w1)      ; la espera y devuelve st<R> (§3.6)
```

Si `io.map` falla, `x` queda vacía. El token `sx` se consume como el de un `region.alloc` (`region.escape(F -> world, sx, w)`).

| Primitiva | Qué hace | Bajada | Notas de rendimiento |
|---|---|---|---|
| `io.open(path, flags)` | Abre un fichero | `open` | `flags`: 0 lectura; 1 escritura, crear y truncar; 6 lectura sin la caché del sistema, para datos que no caben en memoria: con ella estarían dos veces. Que se leerá seguido se le dice al sistema en la primera lectura que lo aprovecha, no al abrir |
| `io.size(fd)` | Tamaño en bytes | `lseek(fd, 0, SEEK_END)` | Para reservar sin crecer |
| `io.map<R>(fd, off, len)` | Región `R` de solo lectura con el contenido | `mmap` compartido y de solo lectura (`MAP_POPULATE` en Linux, `MADV_WILLNEED` en macOS) | Sin copia, tampoco al dársela a la GPU; §4 |
| `io.read<R>(fd, buf, off)` | Lee en `buf` desde `off` | `pread` | Directo a `R`; trozos de hasta 2 GiB |
| `io.read_blocks<R>(fd, buf, offs, lens)` | Muchas lecturas posicionales | `pread` en hilos del pool | Un nodo; reparte como `par_for` |
| `io.write(fd, buf)` | Escribe `buf` entero donde esté el fichero | `write` en bucle | Sin búfer intermedio; vale para tuberías |
| `io.write_blocks<R>(fd, buf, starts, lens, off)` | Escribe trozos no contiguos seguidos | `pwritev` por lotes de `IOV_MAX` | Evita concatenar antes de escribir |
| `io.map_out<R>(fd, len)` | Región `R` mutable que es el fichero de salida | `ftruncate` + `mmap` compartido | §4; solo si mide mejor que `pwrite` |
| `io.close(fd)` | Cierra | `close` | |

`io.write_blocks` es la que necesita un compresor: los bloques comprimidos tienen tamaños distintos y hoy hay que juntarlos en un búfer antes de escribir (`lz4_parallel.h` lo hace). Con `pwritev` van al fichero desde donde están.

### 3.1 Escritura en segundo plano: `io.write_start` e `io.write_wait`

Para solapar la escritura con el cálculo (doble búfer) sin copiar el búfer. `lz4 -d` lo hace con un hilo de E/S: mientras el sistema copia un trozo al fichero, se descomprime el siguiente.

```osir
(%h, %p, %w1) = io.write_start<P>(fd, buf, len, s, w)       ; s: st<R> se consume
(%n, %err, %s1, %w2) = io.write_wait<P -> R>(h, buf, p, %w1) ; devuelve st<R>
```

- **`io.write_start<P>`** encarga escribir `buf[0..len)` (`buf: slice<R, _, u8<wrap>>`, `len ≤ len(buf)`, si no atrapa) y vuelve enseguida.
  - Consume `s: st<R>`: mientras la escritura está en marcha, nadie puede escribir `R` (ni leerla con token), porque no hay token.
  - Da un número `h: u64<wrap>` y un token `p: st<P>`. `P` es una región «pendiente» de `R`.
  - `P` es un nombre nuevo (`E206`) o uno que ya era pendiente de la misma `R` y cuyo token ya se consumió. Así `st<P>` puede ser acumulador de un `theta_while`: cada vuelta espera la escritura de la vuelta anterior y encarga la siguiente.
- **`io.write_wait<P -> R>`** espera a que acabe y devuelve `st<R>`, con los bytes escritos y el error como `io.write`.
  - `P` tiene que ser pendiente de `R` (`E603`, como `E208` en `region.join`).
  - En ejecución, `h` tiene que ser el de esa escritura, sobre ese `buf`, y no estar ya esperado; si no, atrapa. Por eso el verificador no necesita seguir el valor de `h`.
- **Por qué es seguro.** Un solo token de `R` existe en cada momento. Mientras la escritura está en marcha, ese token es `st<P>`, que no sirve para tocar `R`. El búfer no se libera: un `st<P>` vivo al salir de la región es un token sin consumir (`E202`), así que hay que esperar antes.
- **Orden en el fichero.** Las escrituras en segundo plano se hacen en el orden en que se encargan, por un hilo del runtime. Un `io.write` o un `io.close` posterior espera antes a todas las pendientes. El fichero queda igual que con escrituras en serie, y el intérprete las hace en serie al encargarlas.
- **Agrupación.** En ficheros regulares, el escritor puede enviar con `writev` hasta 16 encargos consecutivos del mismo descriptor de hasta 32 KiB cada uno, sin esperar a que lleguen más. Cada espera conserva su resultado. Si la escritura se corta dentro de un búfer, el escritor intenta completar su resto antes de pasar al siguiente. Se mantienen las escrituras individuales para tuberías y dispositivos, y la ruta posicional de `io.pwrite_start`.
- **Coste.** Un hilo que se crea con el primer `io.write_start` y una cola de 64 entradas: sin copias ni reservas por escritura. Quien no usa `io.write_start` no tiene hilo; `io.write` e `io.close` solo leen un contador que vale 0.
- **Solo cuando tarda.** El runtime mide cada escritura. Si la última tardó menos de 50 µs (menos que despertar al hilo) y no hay nada en cola, `io.write_start` escribe en el momento y `io.write_wait` solo recoge el resultado. Con `/dev/null` el hilo ni se crea (docs/07 §5.84).
- **Implementado** (docs/07 §5.83): lz4d con dos búferes de 4 MiB, a fichero con un hilo de descompresión, de 0,8× a 1,3× `lz4 -d`.

### 3.2 Escribir sin esperar nunca: `io.post` e `io.flush`

`io.write_start` solapa la escritura **si compensa**: puede escribir en el momento cuando la anterior fue rápida, y si la cola está llena espera. Para una consola que alguien ha dejado de leer eso no basta. `io.post` no espera nunca.

- **`io.post(fd, buf, at, len, s, w)`** copia `buf[at..at + len)` en un anillo de 1 MiB del runtime y vuelve. Como copia, devuelve el token de la región enseguida y el búfer se puede reutilizar.
  - `n` es `len` si el mensaje ha entrado y 0 si no cabe. **Entra entero o no entra:** una consola parada pierde mensajes, nunca trozos de un mensaje. Perder, reintentar o avisar lo decide el programa.
  - Un mensaje de más de 1 MiB no cabe nunca y da `err` (EMSGSIZE).
  - `err` es el de una escritura **anterior**, porque la de este mensaje aún no se ha hecho. Cuando da un error, este mensaje no entra.
- **`io.flush(fd, w)`** espera a que salga lo encargado a ese destino y da el error que haya habido. Cada descriptor guarda el suyo, el último, hasta que lo recoge un `io.flush` o un `io.post` a ese descriptor, o se cierra.
- **Orden.** Los mensajes salen en el orden en que se encargan. Un `io.write` o un `io.close` posterior espera a los pendientes del mismo destino, aunque se nombre con otro descriptor (`1` y `2` en el mismo terminal). Los pendientes de otro destino no lo detienen.
- **Al salir** de `main` se espera a lo pendiente, así que un programa que acaba bien no pierde nada de lo que `io.post` aceptó. Una trampa sí lo pierde. Si nadie lee la consola, el programa no termina hasta que la lean o la cierren, como con `printf`.
- **Un solo hilo.** `io.post` e `io.write_start` comparten el hilo escritor. Con la consola parada, un `io.write_start` posterior a otro fichero espera detrás. Si hacen falta los dos a la vez, el fichero va con `io.pwrite_start`, que usa otros hilos.
- **El intérprete** escribe en el momento, y `n` es siempre `len`.
- [`examples/consola/avance.osir`](../examples/consola/avance.osir) informa así de un cálculo largo.

### 3.3 Atender a muchos: `io.poll`, sockets y reloj

Con esto un solo hilo atiende a muchos clientes. [`examples/red/eco.osir`](../examples/red/eco.osir) es un servidor completo.

- **`io.poll(tabla, n, plazo_ns, s, w)`** espera a que alguno de los `n` primeros descriptores de `tabla` tenga algo, y dice cuántos. `plazo_ns` 0 solo mira y 2^64 − 1 no tiene límite. Cada elemento, `u64<wrap>`, lleva:

  | Bits | Contenido |
  |---|---|
  | 0–31 | El descriptor. Uno negativo se salta. |
  | 32–47 | Lo que se pregunta: 1, si hay datos; 4, si se puede escribir. |
  | 48–63 | La respuesta, que escribe `io.poll`: 1 y 4 como arriba, 8 error, 16 se ha ido, 32 descriptor cerrado. |

  Es la `struct pollfd` de C en una máquina little-endian, así que no se copia nada.
- **`io.read_some`** devuelve lo que haya, sin llenar el búfer; 0 es el final. Si no hay nada espera, así que antes se pregunta con `io.poll`. **`io.write_some`** escribe lo que quepa y no espera nunca: puede devolver 0 sin error.
- **`io.listen(dir, puerto, w)`** escucha en la dirección IPv4 `dir` (2130706433 es 127.0.0.1 y 0 son todas). Con el puerto 0 elige uno el sistema, y siempre devuelve el que ha quedado.
- **`io.accept(fd, w)`** no espera: sin nadie en la cola da −1 y `err` 0. Los sockets salen sin bloqueo y con `TCP_NODELAY`.
- **Un cliente que se va no cierra el programa.** Leer o escribir en su socket da `err` o 0 bytes, y se cierra ese descriptor. `io.listen` hace que el proceso no reciba SIGPIPE.
- **`io.clock`** es monótono y no tiene que ver con la hora. Solo sirven las diferencias, y el intérprete no reproduce el valor del binario.
- `io.read` e `io.write` también valen con estos sockets: esperan a completar lo pedido.

### 3.4 Bloques en paralelo y en orden: `io.stream` e `io.read_at`

Leer, calcular y escribir a la vez, con el tamaño de bloque y el número de bloques en vuelo que elija el programa. Con dos puestos es un doble búfer.

```osir
(%f1, %r1, %w1) = io.stream<alimenta, trabaja, recoge>(puestos, bytes,
                    args_alimenta..., args_trabaja..., args_recoge..., w)
(%f1, %o1, %r1, %w1) = io.stream<alimenta, trabaja, ordena, recoge>(puestos, bytes,
                    args_alimenta..., args_trabaja..., args_ordena..., args_recoge..., w)
(%f1, %o1, %r1, %w1) = io.stream<alimenta, trae, trabaja, ordena, recoge>(puestos, entrada, salida,
                    args_alimenta..., args_trae..., args_trabaja..., args_ordena..., args_recoge..., w)
```

Hay un anillo de `puestos` búferes de `bytes` octetos. Cada bloque pasa por tres funciones, o cuatro, todas sobre el mismo puesto:

| Función | Firma | Cuándo |
|---|---|---|
| `alimenta` | `<S, ..>(slot, args y tokens, ss: st<S>, w) -> (go: bool, tokens..., ss', w')` | En serie y en orden. `false`: no hay más bloques |
| `trabaja` | `<S>(slot, solo escalares, ss: st<S>, w) -> (ss', w')` | En paralelo con los demás puestos |
| `ordena` (opcional) | `<S, ..>(slot, args y tokens, ss: st<S>, w) -> (tokens..., ss', w')` | En serie y en orden, después de `trabaja` y a la vez que se recogen los bloques anteriores |
| `recoge` | `<S, ..>(slot, args y tokens, ss: st<S>, w) -> (go: bool, tokens..., ss', w')` | En serie y en el orden de `alimenta`. `false`: parar |

- `slot: slice<S, mut, u8<wrap>>` tiene `bytes` octetos. Los puestos empiezan a cero y conservan su contenido al reutilizarse. Lo que una función quiere decir a la siguiente lo deja escrito en el puesto.
- `puestos` va de 1 a 64 (si no, atrapa). Los argumentos se evalúan una vez. Se devuelven los tokens de `alimenta`, los de `ordena`, los de `recoge` y `w'`. Con dos búferes, `entrada` y `salida` son los tamaños de cada uno y todo lo demás es igual.
- Si `recoge` da `false`, el anillo se acaba de llenar, se espera a los bloques en vuelo y se descartan. Así, cuántos bloques ven `alimenta` y `ordena` depende de `puestos`, no de los hilos.
- **`ordena`** es para lo que necesita el bloque anterior y no hace E/S: una suma de comprobación, un diccionario que se arrastra. En `recoge` haría esperar a la escritura. Lo que averigüe para `recoge` lo deja en el puesto.
- **Con cinco funciones cada puesto son dos búferes**, uno de `entrada` octetos y otro de `salida`, y `ordena` va a la vez que `trabaja`, porque los dos solo leen la entrada:

  | Función | Firma | Cuándo |
  |---|---|---|
  | `alimenta` | `<I, ..>(in, args y tokens, si: st<I>, w) -> (go: bool, tokens..., si', w')` | En serie y en orden |
  | `trae` | `<I>(in, solo escalares, si: st<I>, w) -> (si', w')` | En paralelo. Acaba de llenar la entrada: por ejemplo, la lee con `io.read_at` |
  | `trabaja` | `<I, O>(in, out, solo escalares, so: st<O>, w) -> (so', w')` | En paralelo, detrás de `trae` en el mismo hilo |
  | `ordena` | `<I, ..>(in, args y tokens, w) -> (tokens..., w')` | En serie y en orden, en cuanto acaba `trae` |
  | `recoge` | `<O, ..>(out, args y tokens, so: st<O>, w) -> (go: bool, tokens..., so', w')` | En serie y en orden, cuando han acabado `trabaja` y `ordena` |

  `in: slice<I, mut, u8<wrap>>` en las dos primeras y `slice<I, shr, u8<wrap>>` en las otras dos; `out: slice<O, mut, u8<wrap>>`. Es la forma para una suma de comprobación de lo que entra: con cuatro funciones espera a que el bloque esté hecho y retiene su puesto. Al comprimir LZ4 en el M4 da 1,08–1,18× con un cuarto menos de memoria. Si `ordena` necesita lo que hace `trabaja`, son cuatro.
- **Por qué es seguro.** `trabaja` solo recibe escalares y su puesto, así que dos trabajos no comparten memoria. De E/S solo tiene `io.read_at`, que no mueve la posición del fichero, e `io.clock`, que no toca nada (sirve para elegir entre dos formas de hacer lo mismo según lo que tardan en ese núcleo); cualquier otra, `foreign.call` y las atómicas son `E401`, también en las funciones que llama. `trae` y `ordena` tienen el mismo límite de efectos. Con dos búferes, quien va a la vez que otro recibe la entrada sin token y `shr`, así que no puede escribirla. Como `alimenta`, `ordena` y `recoge` corren a la vez en puestos distintos, lo que escribe una tiene que ser disjunto de lo que tocan las otras (`E203`). Un búfer `mut` de `world` cuenta como escrito, porque el token de `world` lo pone la operación.
- **El resultado no depende** del número de puestos ni de hilos, salvo que el programa use esos números. El intérprete hace el trabajo al llenar el puesto. Con `--threads=1` no se crea ningún hilo.
- **`io.read_at`** lee `len` bytes desde `off` a `buf[at..at + len)`. Es estricta: en una tubería da error. Un `n` menor que `len` sin error es el final del fichero.
- **Leer y escribir a la vez.** Si `alimenta` solo usa `io.read` e `io.read_at`, y `recoge` solo `io.write`, cada una va en su hilo. Con cualquier otro efecto se turnan en el hilo que llama. El verificador no sigue los ficheros: `alimenta`, `trae` y `trabaja` no deben leer el que escribe `recoge`, porque lo que ven depende de `puestos` y de los hilos.
- **Bajada.** Con un solo bloque no se crea ningún hilo. Desde el segundo en vuelo hay trabajadores, uno por puesto como mucho, que duran lo que el anillo y toman los bloques en orden. También van aparte `alimenta`, si puede, y `ordena`. Cada puesto tiene su propia reserva: macOS da de una en una las páginas nuevas de una misma reserva, y al empezar las piden todos los hilos. Quien necesita un bloque que nadie ha tomado lo hace él mismo, así que si no se puede crear un hilo el resultado es el mismo.
- **Cuánto ocupa el anillo importa** cuando manda la escritura: `recoge` lee de la caché del procesador si caben todos los puestos. En el M4, descomprimir LZ4 a memoria con 8 puestos de 4 MiB da 0,75× frente a una versión con dos búferes de 4 MiB; con 8 de 1 MiB, 0,91×, y reutilizando además los hilos, 1,03×.
- **Al escribir ficheros grandes sin caché** (`io.open` con 3 o 5), los datos deben empezar en un múltiplo de 4 KiB del puesto, que empieza en una página. Si no, macOS los copia antes: un 30 % más de CPU en `write` en el M4.

**Programas sin C.** En macOS y en Linux (x86-64 y ARM64), si el programa solo usa `io.open`, `io.size`, `io.read`, `io.read_at`, `io.write`, `io.close` e `io.stream`, `build-exe` no enlaza `runtime/osir_io.c` ni `osir_rt.c`: solo queda la biblioteca del sistema. En Linux mide lo mismo que con el C (docs/07 §5.175); en ARM64 con Linux está sin probar. Las demás primitivas siguen llevando el runtime en C.

[`examples/bloques.osir`](../examples/bloques.osir) es un programa completo y corto. [LZ4](../lib/compress/lz4_cli.osir) usa `io.stream` al comprimir y al descomprimir. Al comprimir usa dos búferes por puesto: con un fichero, `alimenta` solo reparte posiciones y cada `trae` lee su parte con `io.read_at`; por tubería lee `alimenta`. La suma de contenido va en `ordena`, a la vez que se comprime. Al descomprimir va detrás, también en `ordena`, y con bloques encadenados con ella la descompresión. La escritura, en `recoge`. `-T#` elige los bloques en vuelo: 12 al comprimir y 8 al descomprimir si no se dice nada. Sin el runtime en C, `OSIR_ENV_CPU_THREADS` no tiene efecto en estos programas.

[Zstandard](../lib/compress/zstd_cli.osir) comprime y descomprime con el mismo esquema. Sus marcos llevan 2 MiB de datos y son independientes. Al comprimir, cada puesto lleva dos (cuatro con `-T1`), que un mismo hilo comprime a la vez; al descomprimir, uno. El resultado no cambia con `-T#`. Un fichero de otro compresor suele ser un solo marco sin límite de tamaño. Ese se reparte por etapas: `alimenta` apunta qué tablas necesita cada puesto, `trabaja` descifra sus bloques, `ordena` hace las copias en una ventana aparte y `recoge` calcula la suma y escribe.

### 3.5 Repartir un cálculo entre equipos: `io.connect` e `io.allgather`

Varios equipos ejecutan el mismo programa y cada uno calcula una parte. `io.allgather` junta las partes: al volver, todos tienen el búfer entero. Con [`lib/red/nodos.osir`](../lib/red/nodos.osir) se conectan todos con todos, y [`examples/red/reparte.osir`](../examples/red/reparte.osir) es un programa completo, que da los mismos bits con uno, dos o tres equipos.

- **`io.connect(dir, puerto, plazo_ns, w)`** se conecta a una dirección IPv4. No reintenta: si nadie escucha da su error en el momento, y `fd` es −1. El socket sale sin bloqueo y con `TCP_NODELAY`, como los de `io.accept`, y el proceso deja de recibir SIGPIPE. Un puerto que no está entre 1 y 65535 da EINVAL.
- **`io.allgather(nodos, yo, buf, cortes, plazo_ns, s, w)`**, con `n = len(nodos)`:
  - `nodos: slice<_, shr, i32<wrap>>` tiene un socket conectado con cada equipo, en el mismo orden en todos. El del puesto `yo` no se mira.
  - `cortes: slice<_, _, u64<wrap>>` tiene al menos `n + 1` posiciones de `buf`, en elementos y sin bajar nunca. El equipo `k` pone `buf[cortes[k]..cortes[k+1])`, que puede estar vacío. Lo que quede fuera de los cortes no se toca.
  - `buf` es de enteros o flotantes, y los bits llegan iguales. No se hace ninguna cuenta con ellos: por eso el resultado no depende de cuántos equipos sean, al contrario que una suma repartida.
  - Consume `s : st<R>` y lo devuelve al acabar, así que nadie puede tocar el búfer mientras viaja. Cuenta como un `store<R>` (`E207`).
  - Con `yo` fuera de rango o cortes que no valen, atrapa. Más de 64 equipos es EINVAL.
- **`err` 0 quiere decir «yo lo tengo todo»**, no que lo tengan los demás. Si otro ha fallado, se sabe en la reunión siguiente. Con cualquier otro valor, el contenido de `buf` fuera del trozo propio no está especificado.
- **Un fallo no deja a nadie esperando.** Si se acaba el plazo (ETIMEDOUT), si uno se va (ECONNRESET) o si los equipos no piden lo mismo (EPROTO), se cortan todas las conexiones y los demás reciben un error. Si solo uno cree que un trozo está vacío, el otro lo descubre en la reunión siguiente o al acabar el plazo. Los descriptores se cierran después con `io.close`, y para seguir hay que volver a conectarse.
- **El búfer puede ser un fichero.** Con `io.map_out` lo recibido va a su sitio en el SSD sin pasar por otra memoria del programa, y con `io.map` se manda desde él.
- **Por la red** va, para cada trozo, una cabecera de 24 bytes (marca, número de equipos, posición y bytes) y los datos en little-endian. **Un trozo vacío no se manda ni se espera**: con todo en el trozo de uno, la reunión es un envío, y ese equipo acaba al entregarlo, sin esperar un viaje de vuelta. No hay cifrado ni contraseña: es para una red propia, escuchando solo en su dirección.
- **Quien no las usa no paga nada:** su parte del runtime solo se compila en los programas que llaman a una de las dos. Los demás dan el mismo binario, byte a byte.
- No vale dentro de un `par_*` (`E401`), y `osirc run` compila el programa que la usa, como con `io.read_at`.

### 3.6 Traer datos mientras se calcula

Con `io.allgather` el programa se para hasta que llega todo. Si hay otra cosa que calcular, el viaje puede ir por detrás:

```osir
(%h, %p, %w1) = io.allgather_start<P>(nodos, yo, buf, cortes, plazo_ns, s, w)
; ... cálculo que no toca buf ...
(%err, %s1, %w2) = io.allgather_wait<P -> R>(%h, buf, %p, %w1)
```

- **Las reglas son las de `io.write_start` (§3.1).** `io.allgather_start` consume `st<R>` y da un número y un token de una región pendiente `P` (`E206`); `io.allgather_wait` devuelve `st<R>` (`E603` si `P` no es de `R`) y atrapa si el número no es el de ese búfer o ya se ha esperado. Entre las dos no hay token de `R`, así que nadie lee ni escribe el búfer mientras viaja.
- **El significado es el de `io.allgather`**, con los mismos mensajes: un equipo puede usar una forma y otro la otra. Las reuniones se hacen en el orden en que se encargan, y con más de 256 sin esperar atrapa.
- **Del disco ya se podía:** `io.read_start` e `io.read_wait` hacen lo mismo con un fichero.
- [`examples/red/solapa.osir`](../examples/red/solapa.osir) alterna dos cálculos repartidos, y [`examples/disco/capas.osir`](../examples/disco/capas.osir) calcula una red cuyos pesos no están en memoria: solo hay dos huecos, y mientras se usa uno la capa siguiente entra en el otro.

**Dentro de una tanda de la GPU.** Entre `osir_rt_lote_inicio` y `osir_rt_lote_fin` los bucles se encargan a la GPU sin esperarlos. Ahí el búfer aún no está calculado cuando el programa llega a la reunión. El runtime lo ordena:

- **Una reunión** sale cuando la GPU acaba el trozo de este equipo, y la GPU espera a que llegue el resto. El programa no se para en ninguna de las dos. En un Mac los datos van y vienen en el propio búfer, sin copias.
- **Una lectura** no escribe en su búfer hasta que la GPU acaba con lo que se le había encargado antes, que puede estar leyéndolo.
- **El resto de la E/S no mira la tanda**, como hasta ahora: para escribir en un fichero lo que ha calculado la GPU, antes hay que cerrarla.
- **`err` es 0 en las reuniones de una tanda**, porque al volver aún no se sabe. Si alguna falla, `osir_rt_lote_fin` da −1 y los resultados de la tanda no valen, como cuando falla un kernel. En las lecturas, los bytes y el error son los de verdad.
- **Todos los equipos aceptan la tanda o ninguno.** Al cerrarla se cuentan si les ha ido bien, y con que falle uno da −1 en todos: así repiten a la vez. Tienen que ser siempre los mismos equipos dentro de una tanda (si no, EINVAL), y abrirla y cerrarla todos en el mismo sitio (si no, EPROTO).
- **Un equipo sin GPU** entra en la tanda de los demás con `osir_rt_lote_sin_gpu` en vez de `osir_rt_lote_inicio`: sus bucles y sus reuniones van como siempre, y `osir_rt_lote_fin` se pone de acuerdo con el resto. Solo existe en los programas que se reúnen. Los errores de sus reuniones son los de verdad, no 0.
- **La espera de la GPU es corta.** Un kernel mira la memoria hasta medio segundo; si no llega nada, la tanda se da por mala y se repite. La primera reunión de cada tanda, las de 4 MiB o más y las de un sistema sin Metal 3.2 van con un evento: cuesta más, pero no tiene ese límite y deja libre la GPU. Con `OSIR_GPU_ESPERA=evento` van todas así, que es lo que conviene si varios procesos comparten una GPU.
- **Con CUDA** la reunión se hace desde la CPU: se espera a la GPU, se traen los datos y se le devuelven. Da lo mismo, sin la ganancia.
- **Quien no lo usa no paga nada.** Esta parte del runtime solo se compila si el programa abre tandas y además se reúne o lee en segundo plano.

**RDMA por Thunderbolt [Propuesta].** El mismo `io.allgather` puede ir por el RDMA de Apple (macOS 26.2 y Thunderbolt 5), con las conexiones TCP solo para ponerse de acuerdo. La firma no cambia, porque el búfer ya está prestado mientras dura. Sin ese cable se queda en TCP. No está hecho ni medido: ver [`docs/48-cluster.md`](../docs/48-cluster.md).

### Pipelines de CPU por bloques

El [ejemplo completo](../examples/optim/stream.osir) muestra las dos
firmas y sus rutas secuenciales. Las opciones de E/S forman una política
independiente. El productor puede tener su propio `schedule`.

```osir
schedule simple { stream(input, 65536) }
schedule overlap {
  stream(input, 65536)
  double_buffer(output)
  pipeline(compute, write)
}
schedule file_stream {
  stream(input, 65536)
  double_buffer(input)
  double_buffer(output)
  pipeline(read, compute, write)
}
pipeline serial using simple = write_blocks(invert, 0)
pipeline concurrent using overlap = write_blocks(invert, 0)
pipeline copy_async using file_stream = read_blocks(copy_bytes, 0)
pipeline pipe_serial using simple = read_stream(copy_bytes, 0)
pipeline pipe_async using file_stream = read_stream(copy_bytes, 0)
```

`stream(input,N)` define el bloque lógico del productor en bytes. Las
opciones se pueden escribir en cualquier orden, una vez cada una. Para
solapar etapas se pide un doble búfer por cada extremo asíncrono. Una
combinación incompleta o incompatible se rechaza al analizar la receta.
No se infiere que dos tamaños de bloque sean equivalentes para un productor
arbitrario. La declaración admite `template` y `specialize`.

El segundo argumento de las tres operaciones es un margen E en
bytes. N debe ser positivo y N + E como máximo 128 MiB. La función
productora se declara antes, con dos regiones disjuntas, los slices de
entrada y salida de bytes, de cero a dieciséis parámetros `u64<wrap>`
opcionales y los tokens de entrada, salida y mundo en ese orden. Devuelve
una longitud `u64<wrap>` y los tres tokens. El mundo permite cerrar
temporales privados. Se rechazan E/S, operaciones atómicas, llamadas
externas y `variant` en el productor o sus dependencias. El verificador
comprueba la firma y los tokens del Core generado.

* `write_blocks` toma un slice `shr`, un descriptor de salida, los parámetros
  opcionales, el token del slice y el del mundo. Devuelve el estado
  `u32<wrap>` y ambos tokens. El productor recibe vistas `shr` sin copia.
  La entrada debe permanecer estable y separada de la salida.
* `read_blocks` toma los descriptores de entrada y salida, los parámetros
  opcionales y el mundo. Devuelve el estado `u32<wrap>` y el mundo. La
  entrada debe ser un fichero regular estable y distinto de la salida.
  Se rechaza el mismo descriptor. El llamador evita alias de fichero entre
  descriptores diferentes. Se toma el tamaño al principio y se lee desde
  cero con desplazamientos explícitos. El productor recibe un slice `mut`
  privado que se puede reutilizar. La ruta asíncrona adelanta una lectura.
  El llamador sigue siendo dueño de los descriptores.
* `read_stream` usa la firma de `read_blocks` y admite longitud desconocida.
  Acepta una tubería bloqueante de lector exclusivo o un fichero regular
  estable desde el byte cero. Los descriptores deben ser distintos y no
  designar el mismo objeto. En un flujo sin acceso posicional el llamador
  entrega la entrada hasta EOF o error. Si falla la escritura, el lector
  puede haber consumido hasta un bloque adicional, que se descarta.
  Una lectura corta sin error entrega el último bloque. El productor
  recibe solo los bytes válidos y no se llama al llegar a EOF vacío.

Una entrada vacía no llama al productor. Cada llamada ve L bytes válidos
y exactamente L + E bytes de salida a cero, incluso al reutilizar un
búfer. Se escribe solo el prefijo devuelto. Devolver más de L + E cancela
la operación con código 1. En `read_blocks` también se devuelve 1 ante una lectura corta
sin error del sistema. Los errores de E/S conservan su código. Una
escritura de cero bytes no accede al descriptor. Se respeta el primer
error en orden lógico de bloques, incluida la última escritura pendiente.
Un fallo parcial puede dejar un prefijo escrito. Antes de publicar el
bloque siguiente se espera el resultado del anterior. Al cancelar se
recogen todos los encargos pendientes, sin publicar resultados posteriores.
Un productor especulativo debe estar definido para todos los bloques.
Las trampas de Core, incluidos accesos fuera de rango, siguen siendo
trampas y no son cancelaciones recuperables.

Con entrada mapeada la salida ocupa como máximo N + E bytes en serie o
2(N + E) en solapado. La entrada por descriptor suma N o 2N respectivamente.
Estos límites excluyen la entrada mapeada, el estado del runtime y los
temporales del productor. No hay colas proporcionales al tamaño del
fichero. El intérprete completa cada encargo en serie. La ruta nativa
conserva la decisión de escritura inmediata del runtime para destinos rápidos.

#### Lectura adelantada de longitud desconocida

`io.read_ahead` comparte firma, comprobaciones de capacidad y token
pendiente con `io.read_start`. Se recoge siempre con `io.read_wait`. Puede
entregar cualquier prefijo de 0 a `len` bytes. Cero no indica EOF. En un
fichero regular se permite la lectura posicional completa. En una tubería
el runtime limita la anticipación al número de bytes disponibles según
`FIONREAD`. Cuando no se conoce o el intérprete ejecuta en serie, se
permite devolver un prefijo vacío. El lector debe ser el único que
consume ese descriptor, incluidos sus duplicados y encargos pendientes.

Con un bloque completo se calcula mientras se escribe el anterior. Si falta
algún byte, se espera primero la escritura y se comprueba su resultado.
Solo entonces se completa el bloque con `io.read`. Así, una escritura fallida
no queda esperando al cierre de un emisor que mantiene abierta la tubería.
Se respetan los desplazamientos al completar lecturas de ficheros regulares.

Hasta el 23-12-2026, `lz4-osir -P` usaba estas políticas. Ahora comprime
siempre con `io.stream` (§3.4) y `-P` se acepta sin efecto. Las mediciones de
ficheros y de
tuberías son de aquella versión.


## 4. Regiones del sistema

- **`io.map`** crea una región nueva `R`, disjunta de todas, de solo lectura (`slice<R, shr, u8<wrap>>`), igual que una región de `region.freeze` (regla 6 de §2.2). Por eso `x[k]` es válida en cualquier bucle posterior (IDX-READ) y los `par_*` la leen sin sincronizar.
  - Vive hasta el final de la región que la crea, como `region.alloc`, y entonces se hace `munmap`.
  - Las pistas existentes se reutilizan: `hint.prefetch` y el recorrido de los bucles deciden `MADV_SEQUENTIAL` o `MADV_WILLNEED`; con `hint.volume` grande se piden páginas grandes donde el sistema las dé.
  - **Precondición:** el fichero no cambia mientras está mapeado. Si otro proceso lo trunca, el acceso a una página que ya no existe atrapa (la señal se convierte en trampa); si cambia el contenido, el resultado no está especificado pero no se sale de la región.
- **`io.map_out`** crea una región mutable `R` que es el fichero: el compresor escribe la salida en su sitio, sin copiar. Al salir de la región se hace `munmap`; el tamaño final se fija con `ftruncate`. En Linux, si el fichero está en memoria (`tmpfs`) y ya tiene todos sus bloques (existía, o se reservaron con `io.preallocate`), sus páginas se apuntan de una vez (`MAP_POPULATE`). En los demás casos se apuntan al escribirlas, para no reservar lo que no se escriba.
- **Otro tipo de elemento.** `io.map` e `io.read` trabajan con bytes. `region.view` mira esa memoria como `f32`, `f16`, `u32` o cualquier entero o flotante, sin copiar (spec/type-and-effect-rules.md §2.2, regla 8): `(%f, %t) = region.view<M -> F, f32<ieee754>>(%x, %sx)`. `io.map` da una región alineada a página si `off` es múltiplo del tamaño de página, y un `region.alloc` se puede mirar como `u8` para leer en él. La alineación y la longitud se comprueban una vez, al crear la vista.
- **Buffers para E/S.** Un `region.alloc` que se pasa a `io.read` o `io.write` se alinea a página, para que después pueda usarse `O_DIRECT` o io_uring con búferes registrados sin copiar. En macOS, desde 256 KiB, las páginas que no se usan no ocupan memoria.

## 5. Verificador e intérprete

- `io.*` dentro del cuerpo de un `par_map`, `par_for` o `fold` es `E401`, como `foreign.call`. Para E/S paralela están `io.read_blocks` e `io.write_blocks`.
- `E601`: un `err` que no se usa.
- `E602`: `io.map` o `io.map_out` sobre una región que no es nueva (el nombre ya existe en el ámbito), en la línea de `E206`.
- `E603`: `io.write_wait<P -> R>` con una `P` que no es pendiente de `R`.
- El intérprete hace la E/S de verdad con `std::fs`, y el resultado tiene que coincidir con el del binario byte a byte, como el resto del lenguaje.

## 6. Bancos y objetivos

Cada fase se acepta con su banco en el Lenovo (con la máquina para nosotros solos) y en el M4 al final, con el fichero en la caché del sistema y, donde se pueda, en frío.

| Banco | Rival | Objetivo |
|---|---|---|
| `io.map` + recorrer el fichero | `cat f > /dev/null`, `wc -c` | ≥ 1,0× y cerca del ancho de banda de memoria |
| `io.read_blocks` | `dd bs=1M`, `cat` | ≥ 1,0×; con varios hilos, ver si pasa del techo de un hilo |
| `io.write_blocks` | `dd`, `cp` | ≥ 1,0× |
| `lz4` de línea de órdenes en OSIR, descomprimir | `lz4 -d` del sistema | 2× (objetivo de publicación) con los mismos hilos que el rival permita, y la cifra de 1 hilo |
| `lz4` en OSIR, comprimir | `lz4` y `zstd -T` del sistema | 2× frente al más rápido con los mismos hilos |

**Techo antes de prometer:** se mide el ancho de banda de leer de la caché de páginas (`memcpy` desde un fichero mapeado) y el del disco en secuencial. Si la herramienta del sistema ya está en el techo, el objetivo es igualarla y se dice.

## 7. Fases del diseño inicial

En [OSIR v1](osir-v1.md) las operaciones por bloques se escriben como
`read_blocks`, `read_stream` y `write_blocks` en un `pipeline`. Los nombres
`io.read_blocks` e `io.write_blocks` de esta lista fueron propuestas.
El mecanismo del sistema operativo lo decide el runtime. El apartado 9
recoge posibles ampliaciones posteriores a v1.

1. **Ejecutable y lo mínimo para leer y escribir:** `build-exe`, `main`, `io.open`, `io.size`, `io.map`, `io.write`, `io.close`. Prueba: `lz4 -d` en OSIR. Banco frente a `lz4 -d`.
2. **Bloques en paralelo:** `io.read_blocks` y `io.write_blocks`. Prueba: comprimir con `lz4` en OSIR. Banco frente a `lz4` y `zstd -T`.
3. **Solape de E/S y cálculo** con doble búfer, para ficheros que no caben en memoria o no se pueden mapear (tuberías).
4. **io_uring en Linux** con las regiones registradas como búferes fijos. En macOS se queda la ruta de la fase 3.
5. **`io.map_out`**, solo si mide mejor que `io.write_blocks`.

## 8. Fuera de esta propuesta

IPv6, TLS, directorios, E/S asíncrona general y formato de texto. Escribir números o texto se hace con funciones de biblioteca escritas en OSIR sobre `io.write`, no con primitivas nuevas.

### Consola y texto

Esa biblioteca es `lib/texto/`. Los programas de [`examples/consola/`](../examples/consola/) la usan y se unen a ella con `compila.sh`.

| Función | Qué hace |
|---|---|
| `texto_lee_u64s`, `texto_cierra_u64` | Lee los enteros sin signo de un bloque. Un número partido entre dos bloques sigue en el siguiente. |
| `texto_pon_u64`, `texto_pon_u64s` | Escribe uno o muchos enteros en decimal. |
| `texto_pega` | Copia un texto en el búfer. Con un `region.bytes`, que se conoce al compilar, son unas pocas escrituras de constantes. |
| `texto_cuenta`, `texto_busca`, `texto_posiciones` | Cuenta, busca o localiza un byte, por ejemplo el salto de línea. |
| `consola_escribe` | Escribe el principio de un búfer en un descriptor. |
| `consola_lee_linea` | Lee una línea de un terminal sin esperar a la siguiente. |

- Los bloques de texto llevan 8 bytes de margen detrás: `len(x) >= largo + 8`.
- `texto_lee_u64s` y `texto_pon_u64s` usan 9 y 2,6 KiB de memoria temporal, así que en Core piden `st<world>`. Desde C no cambian.
- `texto_pon_u64s` va por tandas desde 48 números. Antes de `p` no cambia nada; detrás de lo escrito puede dejar restos dentro de `p + 21·n + 8`.
- `texto_posiciones` puede dejar restos en `out` detrás de las `n` que devuelve. Sus constantes están elegidas en un M4: [`calibra.osir`](../lib/texto/calibra.osir) las [elige para otra CPU](recipes.md#constantes-de-una-plantilla-elegidas-midiendo).
- Dos formas de Core que el backend de CPU hace de una vez, y que sirven en cualquier programa: `fold<bitor, uN>(0..n)` con `n` de 16, 32 o 64 que pone en el bit `i` si el elemento `i` cumple una condición (`shl(select(c, 1, 0), i)` o `select(c, shl(1, i), 0)`), y los 2, 4 u 8 bytes bajos de un entero sin signo guardados con `store` seguidos en `0..n`, el último byte el primero. El resultado es el mismo que uno a uno, y también cuándo atrapa.
- `io.read` e `io.read_start` esperan a llenar el búfer o al final de la entrada. Para dialogar hay que leer de byte en byte, que es lo que hace `consola_lee_linea`. `io.read_some` devuelve lo que haya de una vez, pero puede traer el principio de la línea siguiente, que hay que guardar.

## 9. Acceso al sistema desde el lenguaje [Propuesta, en espera]

**20-12-2026.** La capa en C (`runtime/osir_io.c`) usa hilos, cerrojos y variables de condición, el reloj y `madvise`/`mmap` con sus banderas, que OSIR no expresa. Pasar la capa a OSIR no daría más acceso al sistema: OSIR solo llega a él con `foreign.call` a libc, y `build-exe` ya enlaza la capa con `-flto=thin` (PLAN.md, «E/S de OSIR: ideas probadas y descartadas»). Lo que sí podría entrar en el lenguaje es lo que el programa quiere hacer, y dejar al backend la llamada concreta. El reloj se añadió el 23-12-2026 como `io.clock` (§3.3), porque lo necesita un servidor. Las otras dos siguen en espera: ningún programa las necesita y no hay una mejora medida que las justifique. Cada una dice qué haría falta para añadirla.

| Operación | Forma | Se añade cuando |
|---|---|---|
| Consejo de acceso | `io.advise(x, patrón)`, con patrón `sequential`, `random` o `willneed`, o las pistas de §4 (`hint.prefetch`, `hint.volume`) | Un banco muestra que el consejo fijo actual (`MADV_SEQUENTIAL`, páginas grandes desde 2 MiB) pierde en algún patrón, por ejemplo lecturas aleatorias sobre `io.map`. El programa da la intención; la bandera la elige el backend en la máquina destino, la que mida más rápida (en macOS, `MADV_WILLNEED` se bloquea ~36–40 ms con 600 MB). |
| Tarea en segundo plano | `(%h, %p, %w1) = task.start<P>(f, args, s, w)` y `task.wait<P -> R>(h, p, w1)`: generaliza `io.write_start`/`io.write_wait` (§3.1); el token de la región se consume mientras la tarea trabaja | Un segundo programa, aparte de la E/S, necesita solapar trabajo con efectos. |

**No entran en el lenguaje** hilos con un punto de entrada arbitrario (`pthread_create`), ni cerrojos ni variables de condición. Romperían el orden por tokens, `E401` y que el intérprete coincida byte a byte con el binario. Son detalles del planificador y de la capa en C. Si hiciera falta esperar sin gastar CPU, lo mínimo sería `atomic.wait`/`atomic.notify` sobre slices `atomic(...)`, como en C++20.
