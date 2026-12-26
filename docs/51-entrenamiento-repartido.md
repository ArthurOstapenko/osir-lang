# Entrenamiento nativo distribuido

Estos ejemplos entrenan una red pequeña en OSIR. Para aportar cálculo al ajuste de un modelo de lenguaje, sigue la [guía P2P](../examples/entrena/P2P.md).

## Prueba rápida

Desde la raíz, con Rust y Clang, se puede comparar la huella de los pesos de un proceso con las de dos procesos locales.

```sh
cargo build --locked -p osirc
OSIRC=target/debug/osirc OPCIONES=--threads=4 benchmarks/entrena/compila.sh
build/entrena/solo 12 128 32 16 spec/io.md
for puesto in 0 1; do
  build/entrena/reparte "$puesto" 12 128 32 8,8 spec/io.md \
    127.0.0.1:39101 127.0.0.1:39102 > "build/entrena/nodo-$puesto.txt" &
done
wait
tail -n 1 build/entrena/nodo-0.txt
tail -n 1 build/entrena/nodo-1.txt
```

Los argumentos indican 12 pasos, 128 unidades ocultas y 32 ejemplos por trozo. Cada proceso calcula 8 de los 16 trozos. El texto debe ser idéntico en todos y superar 64 bytes. Usa puertos libres en una red de confianza. El protocolo de `lib/red/nodos.osir` carece de cifrado y autenticación.

Para probar pasos locales, añade `--cada=4 --grupos=2` antes del puesto en los dos procesos. Esta vez la referencia es `build/entrena/reparte --cada=4 --grupos=2 0 12 128 32 16 spec/io.md 127.0.0.1:39101`. El número de trabajadores queda fijo al cambiar de dos procesos a uno.

## Acuerdo entre nodos

En el protocolo nativo, recompila todos los nodos juntos. El acuerdo incluye la versión, la semilla
y las constantes del optimizador. Se comprueba la huella global en una reunión final. Un intercambio
fallido descarta la actualización y un resultado no finito impide publicar la huella de éxito.
Con pasos locales y varios nodos, cada línea de paso identifica como `aporte` la contribución
del nodo dividida por el lote global. La media global aparece en `ronda R perdida L`.
Con `--retraso`, el cero del paso 0 indica que aún no ha llegado el primer gradiente.

## Tres formas de repartir

El modelo de prueba es un modelo de lenguaje por bytes: cuatro bytes de contexto, cada uno con un vector de 16; una capa oculta de 128 con ReLU y una salida de 256 con softmax. Tiene P = 45.440 pesos. Cada paso es un lote de B = 512 ejemplos, en 16 trozos de 32.

| Forma | Qué viaja por paso | Bytes por equipo y paso, con 2 | Reuniones por paso | ¿Mismos bits con cualquier n? |
|---|---|---|---|---|
| **Por datos** | el gradiente de lo suyo, una vez | 4·(P+1) = **182 KB** | 1 | sí, con el árbol fijo |
| Por capas | activaciones hacia delante y su gradiente hacia atrás, en cada frontera | 2·B·128·4 = **524 KB** | 2 por microlote | sí |
| Por filas | los logits parciales y el gradiente de la entrada | B·256·4 + B·64·4 = **655 KB** | 2 | no, la suma de cada logit cambia de agrupación |

- **Por capas, además, no reparte bien el trabajo.** La segunda capa (128 × 256 y la softmax) lleva el 80 % de las cuentas, así que con dos equipos no pasaría de 1,25×, y menos con la burbuja del encadenado.
- **Por filas** cada equipo tiene unas unidades ocultas. No intercambia gradientes de pesos, pero espera a la red dos veces en cada paso y en medio del cálculo.
- **Por datos** cada equipo calcula entera la pasada de sus ejemplos. Con dos, cada uno hace la mitad y espera una sola vez por paso, al final.

**Cuándo gana cada una, con modelos grandes.** Con Qwen3.5-0.8B (24 capas, 1024 de ancho, 3584 en el MLP) y un lote de 4.096 tokens:

- **Ajuste entero:** el gradiente son 3,2 GB por paso en `f32`; las activaciones en una frontera entre capas, ida y vuelta, 34 MB. Ahí gana **por capas**, y además reparte la memoria (pesos, gradiente y Adam son 16 bytes por peso, 12,8 GB).
- **LoRA de rango 16** en las siete proyecciones: unos 10 millones de pesos, 40 MB por paso. Es del orden de las activaciones, pero por datos no tiene burbuja, reparte el trabajo por igual y la red puede ir mientras se calcula la vuelta. Gana **por datos**.

Las cifras de Qwen salen de sus dimensiones (las proyecciones de atención se suponen de 1024 × 2048); no están medidas.

## Sumar sin perder los bits

Con `f32<ieee754>`, (a + b) + c no es a + (b + c). Si cada equipo suma sus ejemplos y luego se suman los equipos, el resultado depende de cuántos haya y de dónde se corte el lote. Se pensaron cuatro formas:

| | Bytes que manda cada equipo | Mismos bits con cualquier n | |
|---|---|---|---|
| D1. Mandar el gradiente de cada trozo | (trozos suyos) · (n−1) · 4P | sí | mucho más tráfico |
| D2. Mandar la suma de lo suyo | (n−1) · 4P | no | |
| D3. Sumar en coma fija de 64 bits | (n−1) · 8P | sí | el doble, y redondea el gradiente |
| **D4. Árbol fijo por trozos** | (ramas suyas) · (n−1) · 4P | **sí** | |

**Elegida la D4.** El lote se parte en K trozos, K potencia de dos (16 aquí). El gradiente de cada trozo se calcula igual en cualquier equipo. Los K gradientes se suman en un árbol fijo por pares: el trozo 0 con el 1, el 2 con el 3, luego (0+1) con (2+3)... El árbol no depende de los equipos.

- **Cada equipo suma lo que puede** sin salir de sus trozos y manda solo las ramas enteras más altas que tiene. Con 16 trozos y `8,8`, una rama cada uno: lo mismo que la D2.
- **Los demás nudos** los suma cada equipo por su cuenta, en el mismo orden. Todos llegan a la misma raíz, bit a bit.
- **La pérdida va como un número más** al final de cada gradiente, así que se suma por el mismo árbol.
- **Con un reparto desigual se mandan más ramas.** Con `8,4,4`, una por equipo; con `6,5,5`, 2, 3 y 2, de modo que el que más manda saca 1,09 MB en vez de 364 KB. Un equipo nunca pasa de unas 2·log₂K ramas.

| Reparto de 16 trozos | Ramas | Bytes que saca el que más | Con D2 |
|---|---|---|---|
| `8,8` | 1, 1 | 182 KB | 182 KB |
| `12,4` | 2, 1 | 364 KB | 182 KB |
| `11,5` | 3, 2 | 545 KB | 182 KB |
| `8,4,4` | 1, 1, 1 | 364 KB | 364 KB |
| `6,5,5` | 2, 3, 2 | 1,09 MB | 364 KB |
| `4,4,4,4` | 1, 1, 1, 1 | 545 KB | 545 KB |

El código está en [`lib/entrena/arbol.osir`](../lib/entrena/arbol.osir): `ar_suma` sube por el árbol, `ar_empaqueta` copia las ramas de un equipo seguidas para `io.allgather`, y `ar_desempaqueta` las pone en su sitio al llegar.

## Las cuentas, por bloques

La primera versión hacía todas las cuentas con bucles escalares: 5,7 ms por paso en el M4. El compilador ya sabe bajar un producto de matrices a un micronúcleo por bloques (auto_gemm, `crates/osir-llvm/src/generic/auto_gemm.rs`), y con `f32<ieee754>` suma en el orden de K y con dos redondeos: **los mismos bits que el bucle**. Para usarlo no hay que cambiar el compilador, sino escribir cada producto como lo reconoce:

- **Un `par_for` cuyo elemento es un `fold` que empieza en +0,0 y suma un solo producto de dos lecturas**, con índices afines en los dígitos del índice de salida. El sesgo y la ReLU van detrás del `fold`, no dentro ni como valor inicial; la capa oculta se guarda ya con la ReLU.
- **Los gradientes de los pesos, para todos los trozos de una vez.** Cada trozo es un lote del producto (un dígito que usan A y B). Por separado, cada producto (K = 32) era demasiado pequeño para que compensara arrancar.
- **K seguida en B.** Con h y x traspuestas por trozos (`en_traspone`), dW = dZᵀ·H es la forma X·Wᵀ de `nn.Linear`. Con B a saltos, el compilador cree que el bucle por filas basta, y ese bucle no se vectoriza.
- **`en_dw1` en orden, con un hilo** (`schedule en_un_hilo { parallel(1) }`): con varios, el umbral de arranque lo deja por filas por un 1,5 %.
- **`en_demb` reparte en vez de buscar:** cada posición suma su fila en la de su byte, en orden. Da los mismos bits que antes, porque sumar +0,0 a una suma que empezó en +0,0 no cambia nada.

Antes y después se miró con `osirc observe` (qué funciones y qué líneas, y `--asm` para ver el bucle escalar) y `osirc emit-llvm` (qué etapas del producto se generan). `solo` compilado con `--no-opt`, que apaga auto_gemm, da la misma huella: lo vigila una prueba.

**El sesgo detrás cambia los bits una vez** respecto a la primera versión ((b + p₀) + p₁ no es (p₀ + p₁) + b). La curva de pérdida es la misma, y siguen siendo los mismos bits con cualquier reparto.

**`--rapido`** (en `solo` y en `reparte`) suma los seis productos en `f32<reassoc(ulp=4)>`: FMA y el orden que elija el compilador. Va 2,2× más rápido. En este M4, con el mismo binario, da la misma huella con todos los repartos probados, porque cada salida se calcula con el mismo micronúcleo; **no está garantizado** entre máquinas distintas (con SME y sin él, ARM64 y x86-64). Por eso es una opción y no lo de siempre.

**Los equipos comprueban que piden lo mismo** antes de entrenar (`er_acuerdo`): pasos, capa oculta, filas, opciones y una huella del reparto y del texto. Un `--rapido` o unas filas distintas no cambian el tamaño de los mensajes, así que sin esto los pesos se separarían sin aviso.

| Un equipo, M4 con 4 hilos | Paso | |
|---|---:|---:|
| Bucles escalares (primera versión) | 8,87 ms | 1 |
| Productos por bloques, mismos bits | 1,37 ms | 6,47× |
| Lo mismo, `--rapido` | 0,64 ms | 13,96× |

Ejecuta `cargo test --locked -p osirc --test entrena` para comprobar los modos de reparto.
