# Tabla de decisiones en ejecución (`--runtime-table`)

Hoja de ruta, punto 11. Con `--runtime-table` (`plan`, `emit-llvm`, `build-lib`, `emit-bindings`), los umbrales de tamaño que el código compara en cada llamada dejan de ser constantes en el código: son datos de una tabla que el programa puede exportar, cambiar y volver a cargar sin recompilar. Sin la opción, el IR es el de siempre, byte a byte.

## Qué entra

Solo umbrales que eligen entre variantes con **el mismo resultado bit a bit**. Así cualquier tabla da el mismo resultado, también una corrupta o la de otra máquina: solo cambia la velocidad.

| Umbral | Por defecto | Rango | Qué decide |
| --- | ---: | --- | --- |
| `nt_min_bytes` | 8 MiB con hilos, 16 MiB con 1 hilo | 0 … 2⁶⁴−1 | Bytes de la salida desde los que un bucle que solo transmite datos escribe sin pasar por la caché (`!nontemporal`). En x86-64 lo hace de 32 en 32 bytes. Los bucles que no se pueden partir así, como los que llevan una guarda, solo lo usan con hilos y elementos de 4 u 8 bytes. |
| `par_min_work` | 65 536 | 1 … 2⁴⁰ | Iteraciones por partición para partir un bucle sin `fold` más fino que una partición por hilo. |
| `par_min_part_work` | 8 192 | 1 … 2⁴⁰ | Trabajo mínimo ponderado de cada partición de un bucle con `fold`: por debajo, el bucle va en un hilo. |

No entran:
- Los bucles con aritmética float reasociable (`reassoc`, `approx`) o con una llamada. LLVM puede calcular un elemento de otra forma en el cuerpo vectorizado que en el resto escalar, así que su resultado depende de dónde caen los cortes del reparto o de qué versión del bucle corre.
- Las reducciones repartidas entre hilos.

En esos sitios el umbral sigue siendo la constante de siempre.

Cada sitio es una variable global del módulo (`@osir_t.<función>.<orden>`), con el valor por defecto del compilador. El código la lee en cada llamada con una carga atómica sin orden (`load atomic … monotonic`): la tabla puede cambiar con el programa en marcha y varios hilos sin carreras. `osirc plan --runtime-table` lista los sitios con su valor por defecto y su clave.

## Formato

Enteros de 64 bits, en el orden de la máquina:

```
[MAGIA, VERSION, huella, n, clave_0, valor_0, …, clave_{n-1}, valor_{n-1}]
```

- **MAGIA:** los bytes `OSIRTAB1` (`0x314241545249534F`).
- **VERSION:** 1.
- **huella:** FNV-1a de 64 bits de la versión del formato y del módulo impreso. Si el módulo cambia, una tabla guardada antes se rechaza entera.
- **clave:** FNV-1a de `función:orden:tipo` (por ejemplo `stream:1:nt_min_bytes`).

## API

Un módulo compilado con `--runtime-table` exporta dos funciones; el nombre del módulo pasa a símbolo C cambiando lo que no es letra, dígito ni `_` por `_`:

```c
int64_t osir_tabla_cargar_<módulo>(const uint64_t* tabla, int64_t len);
int64_t osir_tabla_exportar_<módulo>(uint64_t* tabla, int64_t cap);
```

- **Exportar** escribe la tabla activa si caben los `4 + 2n` valores y devuelve cuántos hacen falta (`exportar(NULL, 0)` da el tamaño).
- **Cargar** comprueba toda la tabla antes de escribir nada. Devuelve cuántos umbrales aplicó, o −1 si la rechaza sin tocar nada. La rechaza si:
  - no hay tabla o mide menos de 4;
  - la magia, la versión o la huella no coinciden;
  - `len ≠ 4 + 2n`;
  - una clave del módulo se repite;
  - un valor queda fuera de su rango.

  Las claves que el módulo no tiene se ignoran. Para volver a los valores por defecto, se exporta la tabla al empezar y se carga después.

La lógica está en el runtime (`osir_rt_tabla_cargar` y `osir_rt_tabla_exportar` en `runtime/osir_rt.c`); el módulo aporta las claves, los rangos y la dirección de cada umbral. La cabecera C de `emit-bindings --lang=c --runtime-table` declara las dos funciones.

## Calibrar

La tabla se calibra midiendo cada variante forzada con la propia tabla: con `nt_min_bytes` a 0, siempre no temporal; al máximo, nunca. `benchmarks/run_tabla.sh` lo hace para un bucle que transmite datos y para un producto por filas, y elige el umbral que da menos tiempo total. Resultados en docs/07 §5.29.
