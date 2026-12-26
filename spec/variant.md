# Variantes del autor según la máquina (`variant`)

Hoja de ruta, punto 12. Con `variant` el autor escribe varias versiones de un trozo de programa y dice cuándo conviene cada una. La condición puede mirar la máquina en la que corre (`env.*`) y, con `select = per_call`, también los tamaños de la llamada.

A diferencia de `alt`, las ramas **no tienen que dar lo mismo**. Por ejemplo:
- un algoritmo que lo carga todo en memoria;
- otro que trabaja por bloques cuando queda poca memoria;
- otro pensado para muchos hilos.

Elegir es decisión del autor y el compilador no la discute. Quien no usa `variant` no paga nada: sin el nodo, el IR es el de siempre, byte a byte.

## Sintaxis

```
(%a, %b) = variant(when env.mem_available >= 1000000000:u64<wrap> => {
    ... todo en memoria ...
    yield (%a0, %b0)
  }, when (env.cpu_threads >= 8:u64<wrap> & %n > 100000:u64<wrap>) => {
    ... por bloques, repartido ...
    yield (%a1, %b1)
  }, else => {
    ... por bloques, un hilo ...
    yield (%a2, %b2)
  } | select = per_call)
```

- Puede haber una o más ramas `when <condición> => { ... }`. La rama `else => { ... }` es obligatoria y va la última.
- Las ramas se numeran desde 0 en orden; `else` es la última.
- Se ejecuta la rama de la **primera** condición que se cumple, o `else` si no se cumple ninguna. Las condiciones se evalúan en orden y las de después de la elegida no se evalúan.
- `select = once`: se elige en la primera ejecución del sitio y esa rama sirve para el resto del proceso, aunque cambie la máquina.
- `select = per_call`: se elige en cada ejecución.

Gramática en [grammar.ebnf](grammar.ebnf) (`variant_expr`, `env_query`).

## Qué puede mirar una condición

| Operando | `once` | `per_call` |
| --- | :---: | :---: |
| `env.mem_available`: memoria que se puede usar ya, en bytes | sí | sí |
| `env.mem_total`: memoria total, en bytes | sí | sí |
| `env.cpu_threads`: hilos de CPU disponibles | sí | sí |
| `env.cache_l2_bytes`: caché L2, en bytes | sí | sí |
| `env.gpu` vale 1 si el proveedor puede abrir el dispositivo y 0 en otro caso | sí | sí |
| `env.gpu_memory_bytes` es el presupuesto total de memoria de la GPU | sí | sí |
| `env.gpu_free_bytes` es el presupuesto disponible en la consulta | sí | sí |
| `env.gpu_unified` vale 1 si el proveedor confirma memoria unificada | sí | sí |
| constantes enteras | sí | sí |
| tamaños (`slice.len` y lo que se calcula con ellos) y parámetros enteros | no (E510) | sí |
| memoria, flotantes, tests primitivos (`f64.is_finite`...) | no (E510) | no (E510) |

Notas sobre estos operandos:
- Las condiciones combinan comparaciones con `&`, `|`, `!` y paréntesis.
- Las consultas `env.*` son `u64<wrap>`: se comparan con constantes `u64`, y el verificador comprueba los tipos como en cualquier comparación.
- Un tamaño con `once` es un error porque solo se miraría en la primera llamada.
- Si la función tiene un parámetro o un valor llamado `env`, `env.x` es ese valor y no la máquina; el verificador lo rechaza en la condición.

## Reglas del verificador

- **E509.** Un `variant` no puede ir dentro de un bucle (`par_map`, `par_for`, `par_map_reduce`, `par_compact`, `fold`, `theta_seq`, `theta_while`): la condición se evaluaría por elemento. Se elige fuera del bucle; las ramas pueden contener bucles.
- **E510.** Una condición lee algo que no está en la tabla de arriba.
- **E502.** Las ramas, `else` incluida, tienen que devolver los mismos tipos y dejar los mismos tokens lineales, como en `gamma` y `alt`.

## De dónde salen los valores de `env.*`

En el binario, `osir_rt_env(consulta)` del runtime. Manda, por este orden:

1. Lo que fije la aplicación con `osir_rt_env_fijar(consulta, valor)`, su «presupuesto». Por ejemplo, un servidor que reserva la mitad de la memoria para otra cosa. `UINT64_MAX` quita el valor fijado.
2. La variable de entorno `OSIR_ENV_<CONSULTA>`: `OSIR_ENV_MEM_AVAILABLE`, `OSIR_ENV_MEM_TOTAL`, `OSIR_ENV_CPU_THREADS`, `OSIR_ENV_CACHE_L2_BYTES`, `OSIR_ENV_GPU`, `OSIR_ENV_GPU_MEMORY_BYTES`, `OSIR_ENV_GPU_FREE_BYTES` y `OSIR_ENV_GPU_UNIFIED`.
3. El sistema:
   - macOS: `host_statistics64` (memoria libre, inactiva y purgable), `hw.memsize`, los hilos en línea y `hw.perflevel0.l2cachesize` (o `hw.l2cachesize`).
   - Linux: `MemAvailable` y `MemTotal` de `/proc/meminfo`, recortados por el cgroup v2 (`memory.max` menos `memory.current`); los hilos en línea, recortados por `cpu.max`; y `_SC_LEVEL2_CACHE_SIZE`.

   Lo que no se sabe leer vale 0.

Las variables de entorno y las consultas que no cambian se leen una vez por proceso. `mem_available` se pide al sistema como mucho cada 10 ms: pedirla cuesta del orden de un microsegundo.

Con `build-lib --target=auto`, Metal usa el tamaño de trabajo recomendado y descuenta las reservas del proceso para estimar la memoria disponible. CUDA usa el total y los bytes libres del dispositivo y deja la memoria unificada a cero. La ruta CPU sin proveedor da cero en las cuatro consultas salvo que se fijen explícitamente. La consulta de bytes libres se actualiza al evaluarse. Una rama `once` conserva la primera decisión aunque luego cambie el presupuesto.

El [ejemplo de selección por GPU](../examples/optim/gpu_variant.osir) consulta las cuatro propiedades. El host selecciona la rama según el contrato de `variant`. Cada bucle de la rama elegida sigue sujeto a las reglas de despacho y repetición en CPU. `emit-gpu --target=metal` emite los kernels de todas las ramas e identifica el nodo de cada uno en `MetalKernel`.

En el intérprete (`osir_eval::variants`):
- Los valores salen de `set_machine_env` y `set_gpu_env` (códigos 4 a 7 en orden) o, si no se fijan, de las mismas variables `OSIR_ENV_*`.
- Si tampoco hay variables, `cpu_threads` son los hilos de la máquina y las demás consultas valen 0.

## ABI

Cada sitio tiene dos variables globales del módulo:
- `@osir_var.<función>.<sitio>.elegida`: la rama de la última ejecución, o −1 si aún no hay ninguna.
- `@osir_var.<función>.<sitio>.forzada`: −1 si no hay rama forzada.

El código las lee y escribe con operaciones atómicas sin orden, así que se pueden cambiar con el programa en marcha y varios hilos. Los sitios se numeran:
- Dentro de una función, en preorden ([`osir_core::variant_sites`](../crates/osir-core/src/facts.rs)).
- En la ABI, por funciones en el orden del módulo. `osirc plan` los lista.

```c
int64_t osir_variante_elegida_<módulo>(int64_t sitio);            // -1 aún ninguna, -2 no hay sitio
int64_t osir_variante_forzar_<módulo>(int64_t sitio, int64_t rama); // -1 quita; 0 ok, -1 mal
// 0 mem_available, 1 mem_total, 2 cpu_threads, 3 cache_l2_bytes,
// 4 gpu, 5 gpu_memory_bytes, 6 gpu_free_bytes, 7 gpu_unified
uint64_t osir_rt_env(int32_t consulta);
void osir_rt_env_fijar(int32_t consulta, uint64_t valor);
```

`emit-bindings --lang=c` declara estas funciones si el módulo tiene algún `variant`.

Forzar una rama:
- manda sobre la condición desde la siguiente ejecución;
- deja esa rama como elegida, de modo que un `once` la conserva al quitar el forzado;
- con una rama o un sitio que no existe devuelve −1 y no cambia nada.

## Elegir al compilar

`--variant=función:rama[,función:rama...]` (`plan`, `emit-llvm`, `build-lib`, `emit-bindings`) deja en cada `variant` de esa función solo la rama pedida. No quedan variables ni comprobaciones, el código es el de una función escrita solo con esa rama y el sitio sale de la ABI. Es la forma de no pagar nada cuando la máquina de destino se conoce al compilar.

En CPU, el selector de `once` incluye el estado pendiente como otro caso
del salto. La primera ejecución resuelve las condiciones con el entorno
vigente en ese momento. Se permite fijar valores tras cargar la biblioteca
y antes de llamar a la función. En `per_call`, el runtime conserva el valor
estable de `env.cpu_threads` y consulta primero si hay una anulación activa.
Los cambios de presupuesto y la última rama elegida siguen siendo observables.

## Coste

Medido en docs/07 §5.31:
- Con `once`, una vez elegida la rama, cada llamada lee la variable de la rama elegida, la compara y salta. Son unos 0,5–1,5 ns fijos por llamada.
- Con `per_call`, la variable forzada más las condiciones. Una consulta `env.*` es una llamada al runtime: unos 4 ns, y unos 15 ns con `mem_available`, que lee un reloj.

## Lo que falta

- Las versiones por forma de `tune-cpu` y `hint.strategy(cpu = ...)` son para funciones de filas, y una función con `variant` no lo es (la pista da E104). El backend baja siempre por el camino general una función con `variant`, para que todos sus sitios estén en la ABI.
