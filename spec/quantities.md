# Cantidades y pasos de cálculo

Una declaración `quantities` expresa dependencias y unidades de una función escalar. OSIR las comprueba durante la expansión y produce una función Core con operaciones IEEE 754. La [gramática](grammar.ebnf) y el [ejemplo ejecutable](../examples/quantities.osir) usan la misma sintaxis.

```osir
module example.units v1
quantities balance : f64 {
  %boxes = quantity(boxes, box)
  %rate = quantity(rate, pen / box)
  %sold = quantity(sold, pen)
  %total = step(mul, %boxes, %rate, pen)
  %left = step(sub, %total, %sold)
  output(%left, pen)
}
```

La función C resultante es `double balance(double boxes, double rate, double sold)`. Con 6, 8 y 12 devuelve 36. La multiplicación cancela `box` y la resta conserva `pen`. Una resta con los operandos invertidos sigue siendo dimensionalmente válida y devuelve −36.

## Contrato

- `f32` o `f64` fija el tipo de todas las entradas, constantes, operaciones y salida. Cada `quantity(nombre, unidad)` crea un parámetro de valor en orden de aparición. Un nombre de parámetro no se puede repetir. Para reutilizarlo se referencia el mismo identificador SSA.
- `quantity(6, box)` y `quantity(2.5, usd / hour)` introducen constantes sin parámetros adicionales. Se admiten enteros no negativos hasta 2²⁴ o 2⁵³ respectivamente y literales decimales finitos del tipo elegido. Para negativos usar un punto decimal. No se altera la política de redondeo de Core.
- `step(op, %a, %b [, unidad_esperada])` requiere dos referencias anteriores del mismo bloque. El orden, las dependencias compartidas y los usos repetidos se conservan. Se rechazan ciclos, referencias futuras, identificadores duplicados y bloques con más de 256 asignaciones. `output(%valor, unidad_esperada)` cierra la función y elige su único resultado.
- Los símbolos de unidad distinguen mayúsculas y minúsculas. Se combinan con `*` y `/` de izquierda a derecha. Los exponentes son enteros de 32 bits con desbordamiento comprobado. Se permiten hasta 64 factores distintos en cada dimensión normalizada. `scalar` es adimensional. `unknown` expresa falta de evidencia y se propaga incluso al dividir dos datos desconocidos. Una expectativa no convierte un valor desconocido en conocido.
- `mul` suma exponentes y `div` los resta. `add` y `sub` exigen dimensiones iguales si ambas se conocen. Las conversiones son explícitas, por ejemplo una cantidad en horas por una tasa de 60 minutos por hora. La división por cero, los ceros con signo, los infinitos y los NaN siguen el contrato IEEE habitual. No se aplica aritmética racional, equivalencia lingüística ni conversión automática de escala.

## Modos de compilación

| Opción | Efecto |
|---|---|
| `--units=check` | Predeterminada. Rechaza dimensiones conocidas incompatibles, también en pasos intermedios. |
| `--units=observe` | Emite en stderr una línea por función con referencias y unidades, y el primer conflicto si lo hay. Continúa con el cálculo. Con unidades simples los estados son `compatible`, `conflict` y `unknown`. Con alternativas, las unidades de cada paso son las de la asignación más probable. |
| `--units=off` | Omite el análisis dimensional y sus informes. Mantiene sintaxis, referencias, tipos numéricos y cálculo. |

```sh
target/debug/osirc verify examples/quantities.osir
target/debug/osirc plan --units=observe examples/quantities.osir
target/debug/osirc emit-llvm --units=off examples/quantities.osir
```

Las referencias a cantidades se sustituyen por parámetros o constantes. Las referencias a pasos se convierten en aristas SSA. `osirc parse` imprime la expansión sin anotaciones. Conservar el fuente original si se quiere volver a comprobar unidades. La información dimensional no cruza el ABI ni permanece en la ejecución. Los informes son de compilación y no capturan valores en tiempo real. En Rust, `parse_module` comprueba unidades y `parser::parse_with_units` permite solicitar informes o desactivar el análisis.

Mediciones y límites con GSM8K.

## Alternativas, relaciones y confianza

El [ejemplo completo](../examples/confidence.osir) se comprueba con `osirc verify --units=observe examples/confidence.osir`. Las anotaciones se resuelven al compilar. El valor devuelto por la función sigue siendo la cantidad calculada.

```osir
module example.units v1
quantities balance : f64 {
  %boxes = quantity(boxes, box)
  %rate = quantity(rate, likely(pen / box, 0.8, unknown, 0.2))
  %sold = quantity(sold, pen)
  %total = step(mul, %boxes, %rate, pen)
  %left = step(sub, %total, %sold)
  relation(groups, %total, %boxes, %rate, 0.8)
  relation(remaining, %left, %total, %sold, 0.9)
  confidence(0.75)
  output(%left, pen)
}
```

### Distribuciones de unidades

`likely(unidad, peso, unidad, peso, ...)` se admite en la unidad de una cantidad y en el objetivo de salida. Se aceptan entre dos y ocho alternativas. Los pesos deben ser finitos, positivos, como máximo uno y sumar uno con tolerancia absoluta 10⁻¹². Una unidad simple tiene peso uno. La anotación opcional de un paso sigue siendo una expectativa dimensional simple.

Cada entrada y el objetivo representan elecciones independientes. Todas las referencias a una misma entrada comparten su elección. Si una longitud es metro con probabilidad 0,6 y segundo con 0,4, multiplicarla por sí misma produce metros cuadrados con peso 0,6. Multiplicar dos entradas independientes con la misma distribución produce metros cuadrados con peso 0,36. Se enumeran como máximo 512 asignaciones conjuntas por función en los modos de análisis. El compilador rechaza el exceso en lugar de truncar o muestrear.

Para cada asignación se comprueban los pasos y el objetivo. Un conflicto conocido prevalece sobre la incertidumbre. Una comparación sin evidencia suficiente queda como desconocida. Las masas se normalizan y el informe distingue `compatible`, `unknown`, `conflict` y `mixed`. En el último caso se puede mostrar un conflicto de una de las alternativas. El estado depende de qué asignaciones existen y no de su masa, que con pesos muy pequeños puede redondear a cero.

### Relaciones semánticas

Después de las asignaciones se admiten hasta 256 declaraciones `relation`. Dicen qué se espera del cálculo y admiten que el programa haga otra cosa. La comparación usa referencias SSA, sin intentar probar equivalencia algebraica.

| Forma | Qué describe |
|---|---|
| `relation(tipo, %paso, %a, %b, peso)` | Un paso concreto de este programa y sus dos operandos directos, que deben existir antes. Se admite una por paso. |
| `relation(tipo(%a, %b))` | Cómo se combinan dos valores, lo haga el paso que lo haga. |
| `relation(likely(tipo(%a, %b), peso, ..., unknown, peso))` | Lo mismo con dos a ocho alternativas cuyos pesos suman uno. |

| Tipo | Interpretación esperada | ¿Acepta argumentos invertidos? |
|---|---|---|
| `total` | sumar las partes | Sí |
| `remaining` | restar la salida del inventario inicial | No |
| `groups` | multiplicar cantidad de grupos y tasa por grupo | Sí |
| `rate` | dividir cantidad por base | No |

En la primera forma cada coincidencia aporta factor uno y una discrepancia aporta uno menos su peso. En las otras dos el factor es la suma de los pesos de las alternativas que cumple el programa, y `unknown` se cumple siempre. Los factores se multiplican para obtener `semantic`. Todos los pesos y el umbral deben estar entre cero y uno. Las relaciones son evidencia aportada por el autor o el extractor y no prueban el significado del texto.

#### Evidencia independiente del programa

La primera forma nombra un paso, así que solo se puede escribir después de elegir el programa. Las otras dos nombran cantidades del enunciado. El mismo bloque de relaciones sirve para puntuar cualquier programa sobre ellas, como en el [segundo ejemplo](../examples/relations.osir):

```osir
module example.relations v1
quantities left : f64 {
  %boxes = quantity(boxes, box)
  %rate = quantity(rate, pen / box)
  %sold = quantity(sold, pen)
  %total = step(mul, %boxes, %rate)
  %left = step(sub, %total, %sold)
  relation(likely(groups(%boxes, %rate), 0.8, total(%boxes, %rate), 0.1, unknown, 0.1))
  relation(likely(remaining(%rate, %sold), 0.6, remaining(%sold, %rate), 0.1, total(%rate, %sold), 0.3))
  confidence(0.5)
  output(%left, pen)
}
```

- `tipo(%a, %b)` se cumple si algún paso del que depende la salida recibe `%a` por un operando y `%b` por el otro, directamente o a través de pasos anteriores, con la operación del tipo y en ese orden. Aquí `%rate` llega a la resta dentro de `%total`, a la izquierda de `%sold`. `semantic` vale (0,8 + 0,1) × 0,6 = 0,54. Con la resta invertida bajaría a 0,09.
- No cuenta un paso en el que uno de los dos valores llega por ambos lados, ni uno que la salida no usa.
- `%a` y `%b` pueden ser cantidades o pasos. Deben ser distintos y ninguno puede depender del otro. Las alternativas de una misma declaración pueden nombrar pares diferentes. Si un programa cumple varias, sus pesos se suman.
- Se compara la operación que une los dos valores y no su efecto final. En `a - (b - c)` la relación entre `a` y `c` es `remaining`, aunque `c` termine sumando.
- Si la salida usa el paso, sus operandos directos son `%a` y `%b` y ningún otro paso los junta, `relation(tipo, %paso, %a, %b, peso)` puntúa igual que `relation(likely(tipo(%a, %b), peso, unknown, 1 - peso))`.
- El producto de muchas masas pequeñas puede redondear a cero. Para ordenar programas en ese caso, sumar los logaritmos de las masas de cada `relation(...)=masa` del informe.

### Decisión y desactivación

`confidence(umbral)` es opcional, se coloca justo antes de `output` y utiliza un mínimo inclusivo. La puntuación de coherencia es `(compatible + 0.5 * unknown) * semantic`. Dar medio crédito a lo desconocido es una política de esta versión. La puntuación no es una probabilidad calibrada de acierto. En el primer ejemplo vale 0,9. Invertir la resta manteniendo la relación esperada da 0,09.

- `check` rechaza una contradicción dimensional en todas las asignaciones o un valor inferior al umbral explícito. Sin umbral solo exige que exista alguna asignación sin conflicto conocido, y las relaciones informan sin rechazar.
- `observe` informa de las masas, las relaciones y `accepted` sin cambiar el código aritmético. Si rechaza, añade `weakest=factor@valor` con el factor más bajo de la puntuación: `units` para `compatible + 0.5 * unknown` o `relation#N` para la relación N del bloque. `check` lo incluye en el error. La API de Rust ofrece estos mismos campos en `UnitReport.confidence`.
- `off` omite enumeración, informes y decisión. Conserva los controles de sintaxis, pesos y referencias. El coste de leer las anotaciones se limita a la compilación. Ningún modo introduce tablas, saltos o llamadas de confianza en la función emitida.

Pruebas sobre programas de GSM8K y comparación de rendimiento con pesos manuales y con relaciones aprendidas del enunciado.

## Negativos y expertos

[Ejemplo compilable](../examples/experts.osir). Cada `negative` crea un paso
nuevo a partir de otro anterior. Los usos del original se conservan.

- `negative(%paso, swap_args)` invierte los operandos.
- `negative(%paso, replace_op, div)` conserva los operandos y cambia el operador.
- `negative(%paso, rebind_input, left, %otra)` sustituye la entrada izquierda
  por una cantidad anterior al paso original. También admite `right`.

Se puede añadir una dimensión esperada al final como en `step`. Se rechazan
las sustituciones idénticas y las inversiones de sumas o productos.
El autor debe descartar las equivalencias que dependan de los valores del
problema y separar los problemas antes de generar alternativas. Los negativos
son ejemplos de entrenamiento y se pueden compilar por separado.

Después de las relaciones y de `confidence` se pueden declarar entre uno y
32 expertos con identificadores distintos. `expert(meaning, confidence_meaning, 0.8)`
añade un parámetro de puntuación del tipo de la función. Cada experto exige
que su puntuación esté en el intervalo cerrado desde su umbral hasta 1.
Los expertos reciben puntuaciones calculadas por el llamador. El compilador
no infiere pesos ni requiere una solución de referencia.

`relay(layer, 8, 12, 0.25)` añade el parámetro final `layer: u32<wrap>`.
El valor solo se acepta en las capas 8 a 12 inclusive, con todos los
expertos de acuerdo y valor absoluto dentro de la cota positiva finita.
Las comparaciones usan el tipo elegido, incluidos los redondeos de constantes.
NaN e infinitos implican abstención. Los nombres de parámetros deben ser nuevos.

La función devuelve el valor aceptado o +0 si se abstiene. La función
adicional `<nombre>_accepted` devuelve un booleano con los mismos parámetros.
Así se distingue un cero legítimo, incluido −0, de una abstención con la ABI
escalar. Ambas funciones son puras y no retienen estado entre llamadas.
`--units=observe` describe los umbrales y el intervalo de capas.
`--units=off` conserva íntegra la comprobación en ejecución.

```sh
cargo test --locked -p osirc --test quantities
target/debug/osirc build-lib examples/experts.osir -o build/experts.dylib
python3 -B benchmarks/verify_experts.py build/experts.dylib
```
