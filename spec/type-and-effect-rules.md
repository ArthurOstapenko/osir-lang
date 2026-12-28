# Especificación de Tipos, Regiones, Efectos y Disciplina Epistémica (OSIR-Core v1)

> **Propósito:** Definir de forma exacta e implementable las reglas estáticas que `osir-verify` debe comprobar antes de permitir pasar a `OSIR-Plan`.

---

## 1. Juicio de tipado de una región

Una región $G$ se verifica bajo el contexto $\Gamma; \Delta; \Sigma \vdash G : \vec{\tau}_{\text{out}} \dashv \Sigma'$, donde:
- $\Gamma$: entorno de valores no lineales (`%x : \tau`, con $\tau$ duplicable: primitivos, `record`, `slice`, `opaque`; `ref<R, cap, T>` se quitó el 16-12-2026: un slice de longitud 1 hace lo mismo).
- $\Delta$: entorno de relaciones entre regiones (conjunto de restricciones `disjoint(R1, R2)`, `subregion(R1, R2)`, `own(R)` y relaciones de longitud entre slices o con constantes enteras sin signo).
- $\Sigma$: entorno **lineal** de tokens de estado y efecto (`%s : st<R>`, `%e : eff<E>`).
- $\Sigma'$: tokens lineales remanentes tras verificar $G$. Para toda región bien formada, al llegar a `return`/`yield`, $\Sigma'$ debe estar **vacío** (o exactamente igual a los tokens devueltos por el terminador): ningún token lineal puede duplicarse ni descartarse silenciosamente.

---

## 2. Reglas de linealidad y préstamo de regiones

### 2.1 Uso único de tokens de estado (`st<R>`) y efecto (`eff<E>`)

- **Consumo único (Regla LIN-USE):** Si `%s : st<R>` está en $\Sigma$, solo puede aparecer como entrada de **un único** nodo en la región. Un segundo uso dispara error `E201 (LINEAR_TOKEN_REUSED)`.
- **No descarte (Regla LIN-DROP):** Todo token `st<R>` o `eff<E>` recibido como parámetro o producido por un nodo debe ser consumido por otro nodo o devuelto por `return`/`yield` (una región `own` local se cierra con `region.escape`; `region.free` está previsto y no implementado). Dejar un token sin devolver dispara `E202 (LINEAR_TOKEN_DROPPED)`. Se comprueba en **cada** región: un token creado dentro de un cuerpo o rama debe consumirse o salir por su `yield`.
- **Lecturas concurrentes sobre `shr` (Regla SHR-READ):**
  - Dos nodos `load<R>` o un `par_map` que acceden a un `slice<R, shr, T>` pueden compartir el mismo token `s : st<R>` **únicamente** si ningún nodo en la misma región posee capacidad `mut` u `own` activa sobre $R$ ni realiza `store<R>`.
  - En la representación canónica, `par_map` / `par_map_reduce` consume `s_in : st<R_in>` una sola vez y devuelve `s_in' : st<R_in>`, encapsulando las lecturas paralelas sin romper la linealidad externa.

### 2.2 Axiomas de regiones ($\Delta$)

El verificador cierra $\Delta$ bajo las siguientes reglas decidibles (tiempo $O(|R|^3)$ con $|R|$ pequeño por función):
1. **Simetría:** $\text{disjoint}(R_1, R_2) \iff \text{disjoint}(R_2, R_1)$.
2. **Reflexividad / Transitividad de subregión:** $R \sqsubseteq R$; si $R_1 \sqsubseteq R_2$ y $R_2 \sqsubseteq R_3 \implies R_1 \sqsubseteq R_3$.
3. **Herencia de disjunción:** Si $R_1 \sqsubseteq R_2$ y $\text{disjoint}(R_2, R_3) \implies \text{disjoint}(R_1, R_3)$.
4. **Propiedad local sin escape (`region.alloc`):** Toda región fresca $R$ creada por `region.alloc<R>` añade `own(R)` y $\text{disjoint}(R, R')$ para toda región $R'$ existente (incluida `world`) hasta un eventual `region.escape(R -> world)`. El nombre $R$ debe ser nuevo en el ámbito (`E206`). Sus elementos son escalares o registros (`E104`): para una tabla de slices se guardan posiciones y se toma cada tramo con `slice.sub` (regla 12). El buffer empieza a cero y vive hasta el final de la región (cuerpo de función, rama o cuerpo de bucle) que lo crea; no puede salir de ella como resultado. `region.escape` solo cierra el token: el backend libera el buffer al salir de la región, salvo que se haya pasado a una `foreign.call`, que puede guardarlo. Si no hay memoria para crearlo, el programa atrapa.
5. **Partición (`region.split`):** `(%a, %b, %s1, %s2) = region.split<R -> R1, R2>(x, k, s)` parte el slice `x` de la región `R` en `a = x[0..k)` (región `R1`) y `b = x[k..n)` (región `R2`), sin copiar: son dos vistas de la misma memoria. Si `k > len(x)`, atrapa. Consume `s : st<R>` y produce `st<R1>` y `st<R2>`. Si `k` es una constante o el largo de otro slice, el verificador sabe que `len(a) = k`. $R_1$ y $R_2$ son nombres nuevos en el ámbito (`E206`), con $R_1 \sqsubseteq R$, $R_2 \sqsubseteq R$ y $\text{disjoint}(R_1, R_2)$, y heredan todas las disjunciones de $R$ (regla 3). Las partes conservan la capacidad y el tipo de `x`. Mientras `st<R>` está consumido nada accede a `R` con token, y una lectura indexada de `x` choca con la escritura de una parte (`E207`, porque $R$ y $R_i$ se solapan). `%s = region.join<R1, R2 -> R>(s1, s2)` consume los dos tokens y devuelve `st<R>`; tiene que deshacer un `region.split<R -> R1, R2>` con las mismas regiones y en el mismo orden (`E208`). Un `region.escape(R -> world)` posterior también cede las partes. Sirve para leer una mitad y escribir la otra en paralelo (stencils, doble buffer).
6. **Congelación (`region.freeze`):** `(%y, %t) = region.freeze<R -> R2>(x, s)` declara que el slice `x` de la región `R` ya no se escribe: consume `s : st<R>` sin devolver otro token de `R` y produce `y : slice<R2, shr, T>`, la misma memoria sin copiar y con `len(y) = len(x)`, y `t : st<R2>`. `R` tiene que ser memoria de la función: una región de `region.alloc`, una parte suya de `region.split` o una región ya congelada (si no, `E104`); `x` tiene que ser de `R` (`E104`). $R_2$ es un nombre nuevo en el ámbito (`E206`), local a la función y disjunto de toda región, también de `R`: las escrituras de `R` van antes en la cadena de su token, que el `freeze` consume, y nada escribe ya `R` ni `R2` (su slice es `shr`). Así una lectura indexada `y[k]` es válida en cualquier bucle posterior (regla IDX-READ, `E207`), que es para lo que sirve: escribir un buffer de `region.alloc` en un bucle y leerlo por índice en el siguiente, dentro de la misma función. Ceder `R2` con `region.escape(R2 -> world)` cierra el token y no cuenta como escritura. Una región de fuera no se congela porque puede solaparse con otras que la función escribe.
7. **Capacidad `atomic(orden)` y operaciones atómicas:** Un slice `atomic(orden)` es memoria que otros hilos pueden leer y escribir a la vez; solo guarda enteros de 8 a 64 bits (`E104`). Toda lectura (`load` o `a[i]`) es una carga atómica con la parte de lectura de `orden` (`rel` lee como `relaxed`, `acq_rel` como `acq`). No admite `store`: se escribe con `(%viejo, %s') = atomic.add|min|max|xchg<R, orden>(v, i, x, s)` y `(%viejo, %s') = atomic.cas<R, orden>(v, i, esperado, nuevo, s)`, que leen `v[i]`, escriben el valor nuevo y devuelven el anterior en un solo paso indivisible (`cas` solo escribe si `v[i] == esperado`, comparando bits). `atomic.add` exige enteros `wrap`, porque no puede atrapar ni saturar; `min`/`max` respetan el signo del tipo. El índice se comprueba como en `load`. Los órdenes son los de C++20/LLVM; en `cas`, el del fallo es la parte de lectura del orden. El intérprete los ejecuta en orden, uno tras otro. En la CPU bajan a `load atomic`, `atomicrmw` y `cmpxchg`, y el parámetro no lleva `noalias` ni `readonly`. Un kernel Metal puede leer slices `atomic(relaxed)` de enteros de 32 bits (con `atomic_load_explicit`); otros órdenes o tamaños son un error de bajada, porque la GPU no los tiene.
8. **Vista con otro tipo (`region.view`):** `(%y, %t) = region.view<R -> V, T>(x, s)` da la misma memoria de `x` con elementos de tipo `T`, sin copiar: `len(y) = len(x) * bytes(elem) / bytes(T)`. Consume `s : st<R>` y produce `t : st<V>`; `%s = region.unview<V -> R>(t)` la acaba y devuelve `st<R>` (`E208` si `V` no es una vista de `R`). Los dos tipos de elemento son enteros o flotantes, porque en ellos cualquier combinación de bits es un valor; `bool`, los registros y los slices `atomic` se rechazan (`E104`). $V$ es un nombre nuevo (`E206`) con $V \sqsubseteq R$: hereda sus disjunciones y se solapa con ella, así que una lectura indexada de `x` choca con una escritura por la vista (`E207`). Atrapa si el principio de `x` no está alineado a `T` o si sus bytes no son un número entero de elementos. Los bytes van en el orden de la máquina, que en todas las admitidas es little-endian. Una vista de un slice `shr` es `shr`; de uno `mut` u `own`, `mut`.
9. **Texto constante (`region.bytes`):** `(%x, %t) = region.bytes<C>("...")` da un `slice<C, shr, u8<wrap>>` con los bytes del texto, y `len(x)` se conoce. $C$ es un nombre nuevo (`E206`), disjunto de toda región y que nadie escribe, como la de `io.map`: `x[k]` es válida en cualquier bucle (`E207`). El token se cierra con `region.escape(C -> world)`.
10. **Lo que escribe la E/S:** `io.read`, `io.read_some`, `io.read_start`, `io.read_ahead`, `io.poll`, `io.allgather` e `io.allgather_start` escriben en su búfer. Cuentan como un `store<R>` para las lecturas indexadas (`E207`) y para los atributos del parámetro.
11. **Ramas y bucles:** Los hechos que una rama de `gamma`/`contract`/`alt` o un cuerpo de bucle añade o retira (p. ej. un `region.escape`) no son visibles en las demás ramas; tras el nodo solo se conservan las disjunciones válidas en todas ellas.
12. **Tramo (`slice.sub`):** `%y = slice.sub(x, k, n)` es `x[k..k + n)`, sin copiar y en la **misma** región: ni consume ni produce tokens, y quien tiene `st<R>` escribe por `x` o por `y`. Atrapa si `k > len(x)` o `n > len(x) - k`. Conserva la capacidad de `x`; el de un `own` es `mut`, porque no es dueño de la memoria. `k` y `n` son enteros (`E104`), y si `n` es una constante o el largo de otro slice, el verificador sabe que `len(y) = n`. Como la región no cambia, una lectura indexada de un tramo choca con cualquier escritura en `R`, aunque sea en otro tramo (`E207`): para leer una parte mientras se escribe otra está `region.split`. En la CPU, un tramo que se puede escribir y el slice del que sale dejan de ser `noalias`. Vale en funciones y bucles secuenciales; dentro de un kernel de Metal o CUDA aún no.
13. **Préstamo de lectura (`lend`):** `(r..., %s1, ...) = call f<R, ...>(x, ...) lend(%s, ...)` presta el token `st<R>` de cada región que `f` solo lee. La llamada lo consume y lo devuelve detrás de los resultados de `f`, en el orden de `lend`, así que queda ordenada entre las escrituras de antes y las de después. Mientras dura, un slice `mut` u `own` de `R` se puede pasar donde `f` espera `shr`, y el mismo token vale para todos los parámetros de esa región. `f` no recibe el token, y sin él no puede escribir `R`: la llamada no cuenta como escritura de `R` (`E207`). Cada token tiene que ser de una región que se pasa a `f`, distinta de `world`, y `f` no puede recibirlo además como argumento (`E104`).
14. **Varios resultados:** Una función puede devolver varios valores además de sus tokens, y la llamada los da en el orden de la firma: `(%q, %r) = call parte<>(a, b)`. En C no hay forma común de devolverlos, así que con más de uno, sin contar los tokens, la función es interna: la llaman las demás funciones OSIR, y no se exporta en la biblioteca ni sale en las cabeceras de C, Java y Rust. Para darlos fuera, la función exportada los escribe en un slice. `osirc run` sí la ejecuta, interpretada; con `--native=only` lo rechaza.

### 2.3 Reglas de frontera `foreign` y `layout_free`

- **Regla LAYOUT-BOUNDARY:** Un tipo `record<layout_free>` **no** puede aparecer en la firma de una declaración `foreign` ni pasarse a `foreign.call`. Hacerlo dispara `E301 (LAYOUT_FREE_ESCAPES_FOREIGN)`. Para cruzar una frontera C/LLVM, debe convertirse explícitamente a `record<repr_c>`.
- **Regla FOREIGN-SLICE:** Un parámetro `foreign` de tipo slice se declara `slice<world, cap, T>` y cruza la frontera como `(puntero, longitud)`. Se le puede pasar un `slice<R, cap', T>` con el mismo `T` y al menos esa capacidad (`shr` acepta cualquiera; `mut`, `mut` u `own`) solo si `R = world`, si la llamada presta `R` (regla FOREIGN-LEND) o si `R` ya se cedió con `region.escape(R -> world)` en ese camino (si no, `E205`): así todo acceso de OSIR a `R` queda antes de la llamada en la cadena del token `world`. Un buffer de `region.alloc` que se pasa a código externo se reserva en el heap y no se libera: el código C puede quedárselo y liberarlo con `free`. El intérprete entrega al manejador una copia del contenido; las escrituras del código externo no se modelan.
- **Regla FOREIGN-LEND:** `(r..., %w1, %s1, ...) = foreign.call "C" f<R, ...>(x, ..., %w) lend(%s, ...)` presta las regiones de `<...>` en vez de cederlas. Consume sus tokens, uno por región y en el mismo orden, y los devuelve detrás de los resultados de `f`. Cada región tiene que ser de un slice que se pasa, y no puede ser `world` (`E104`). El código externo puede leer la memoria prestada y, por los parámetros `mut`, escribirla, pero solo mientras dura la llamada: la memoria sigue siendo del programa y se libera como siempre. Para las lecturas indexadas cuenta como una escritura de `R` (`E207`). El intérprete no modela lo que escriba.
- **Regla FOREIGN-EFFECT:** Toda `foreign.call` exige y devuelve `st<world>` (y los `eff<...>` declarados en su firma). No puede recibir como argumento tokens `st<R>` de regiones propias $R \neq \text{world}$ (`E205`): se prestan con `lend` o se ceden antes con `region.escape(R -> world)`.


### 2.4 Registros en memoria

- **Anidados.** Un campo puede ser otro `record`, que se guarda por valor dentro del de fuera (como un struct C anidado). Sus hojas escalares se nombran con su ruta (`a.x`); un tipo que se contiene a sí mismo no tiene representación y el backend lo rechaza.
- **Layout.** Con `repr_c`, o con `layout_free` cuando la función lee todas las hojas, el slice es un array de structs C (AoS). Con `layout_free` y alguna hoja que la función no lee, el planificador puede elegir SoA: un puntero por hoja leída, en orden de declaración (`osirc plan` lo muestra). Escribir un elemento escribe todas sus hojas, así que una función que escribe registros de un tipo los tiene en AoS.
- **Lectura y escritura.** `load` de un registro lee el elemento en ese momento: una escritura posterior al mismo slice no cambia el valor leído. `store` y el `yield` de un `par_map` copian el registro entero. Un `gamma` puede devolver registros.
- **Campos por bloques.** En x86-64, un bucle que lee campos de 32 o 64 bits de un AoS con tres o más palabras por registro los traspone de ocho en ocho (de cuatro en cuatro con 64 bits). Se comprueban antes los límites, no se lee nada después del último registro y el resultado es el mismo. `cpu_schedule` lo desactiva.
- **Llamadas.** Un tipo `record` cuyo slice se pasa a otra función del módulo tiene el mismo layout en todas sus funciones: las hojas calientes son la unión de las de todas ellas.

---

## 3. Reglas de paralelismo declarativo (`par_map` y `par_map_reduce`)

Para que `par_map_reduce<R_in, R_out, op, T_acc>(in=(xs, s_in), out=(ys, s_out), init=z0) |%i, %x| { body }` sea válido:
1. $\Delta \vdash \text{disjoint}(R_{\text{in}}, R_{\text{out}})$ (`E203`).
2. $\Delta \vdash \text{len}(xs) == \text{len}(ys)$ (demostrado por `where` o dominado por una guarda; si no, `E204`).
3. `xs` tiene capacidad `shr`, `own` o `mut` (el bucle consume `s_in`, así que nadie más escribe en $R_{\text{in}}$ mientras lee); `ys` tiene capacidad `mut` u `own` (`E104`).
4. El cuerpo `body` es **puro** respecto a efectos externos: no puede consumir `st<world>`, `eff<io>`, `eff<atomic>` ni realizar `foreign.call` (`E401`).
5. Si `T_acc` es flotante `fM<ieee754>` y `op` es `+` o `*`:
   - `par_map_reduce` sigue siendo válido, pero `OSIR-Plan` **está obligado** a preservar el orden secuencial de reducción (solo puede paralelizar la fase `map`, no reasociar el árbol de reducción).
   - Solo si `T_acc` es `fM<reassoc(ulp=k)>` o entero asociativo (`wrap` o `sat` según `spec/numeric-semantics.md`), `OSIR-Plan` puede usar reducción en árbol / SIMD / multi-hilo.


### 3.0 `par_compact` (compactación)

`(%n, %s_in', %s_out') = par_compact<R_in, R_out>(in = (xs, s_in), out = (ys, s_out)) |%i, %x| { body }` escribe en `ys[0..n)`, uno tras otro y en el orden de `i`, los valores de los elementos que marca el cuerpo, y devuelve `n : u64<wrap>`:
1. $\Delta \vdash \text{disjoint}(R_{\text{in}}, R_{\text{out}})$ (`E203`). **No** exige `len(xs) == len(ys)`: la salida puede ser más corta o más larga.
2. Capacidades y tokens como en `par_map` (regla 3 de arriba); el cuerpo es puro (`E401`).
3. El cuerpo termina en `yield (keep = k, value = v)`, con `k : bool` y `v` con la representación del elemento de `ys` (`E104`). Los nombres son opcionales, pero si se dan tienen que ser esos y en ese orden.
4. Semántica: `n = 0; for i in 0..len(xs) (en orden): (k, v) = body(i, xs[i]); if k { ys[n] = v; n += 1 }`. Las posiciones `ys[n..]` no cambian. Si `n` pasaría de `len(ys)`, la ejecución atrapa (`trap(INDEX_OUT_OF_BOUNDS)`) **sin escribir nada** en `ys`.
5. En la CPU, con hilos: una pasada paralela cuenta lo marcado en cada partición, se comprueba que cabe, la suma acumulada da el desplazamiento de cada partición y otra pasada paralela, con las mismas particiones, escribe (el cuerpo se evalúa dos veces). En serie: una pasada si `len(ys) >= len(xs)` (no puede desbordar) y, si no, contar primero. En Metal, `CompactMark` genera valores y máscara de un byte por entrada en temporales. Antes de escribir, el host comprueba las trampas, calcula la suma exclusiva en u64 y verifica que el total cabe. `CompactScatter` escribe solo los valores marcados en sus posiciones, sin modificar la cola. En el reparto automático el host puede compactar directamente la parte marcada por la GPU.

### 3.0b `theta_seq` (bucle secuencial con estado)

`(%a_1, ..., %a_k, %s_in', %s_out') = theta_seq<R_in, R_out>(in = (xs, s_in), out = (ys, s_out), init = (e_1, ..., e_k)) |%i, (%a_1, ..., %a_k), %x| { body }`:
1. Cabecera como `par_map` (regla 3 y `len(xs) == len(ys)`), pero sin exigir `disjoint`: es secuencial.
2. `k >= 1`. Con un solo acumulador se escribe `init = e` y `|%i, %a, %x|`. Cada `%a_j` tiene el tipo de `e_j`; `%i : u64<wrap>`.
3. El cuerpo termina en `yield (w, n_1, ..., n_k)`: `w` con la representación del elemento de `ys` y cada `n_j` con el tipo de `e_j` (`E104`). Los nombres son opcionales: `write_out` y `next_acc` con un acumulador; con varios, `write_out` y `next_<a_j>` (el nombre de la variable sin `%`).
4. Semántica: `a = (e_1, ..., e_k); for i in 0..len(xs) (en orden): (w, a) = body(i, a, xs[i]); ys[i] = w`. El nodo devuelve los `a` finales (los iniciales si `xs` está vacío).
5. **Segmentos.** Con `segment = (L, %j)` (antes de `init`), `L : u64` (`E104`) y `%j : u64<wrap>` es visible en los `e_j` y en el cuerpo. Semántica: `for i in 0..len(xs): if i % L == 0 { a = (e_1, ..., e_k)[%j := i / L] }; (w, a) = body(i, a, xs[i]); ys[i] = w`. Antes del bucle se evalúan los `e_j` con `%j = 0` (son el resultado si `xs` está vacío; si leen fuera de rango, atrapa). El nodo devuelve los acumuladores finales del último segmento. Si `L == 0` y hay elementos, atrapa (`trap(DIVISION_BY_ZERO)`). Los segmentos no comparten estado, así que el backend los reparte entre hilos: el resultado es el mismo que en serie.
6. **Tablas (acumuladores de estado).** Un acumulador puede ser un token `st<R>` (su `e_j` es el token, que el nodo consume). El cuerpo lo recibe, puede pasarlo a `load`, `store` y las operaciones atómicas sobre `R` (por ejemplo, un histograma o la tabla hash de un compresor, en un slice de quien llama o de `region.alloc`) y devuelve el token siguiente; el nodo devuelve el final. Las reglas lineales valen dentro del cuerpo: el token se usa una vez y hay que devolverlo (`E201`, `E202`). No puede ser `st<world>` ni un token de efecto, ni ir en un bucle con `segment` (sus segmentos pueden ir en paralelo) (`E401`). Las lecturas y escrituras de `R` siguen el orden del cuerpo, iteración tras iteración.
7. **Leer lo ya escrito.** El cuerpo puede leer su propia salida, `ys[k]`, con `inicio ≤ k < i`, donde `inicio` es `0` o, con `segment`, el primer índice del segmento de `i` (`(i / L) * L`). Son las copias de LZ (`ys[i - d]` con `d >= 1`, también cuando se solapan). Fuera de esa ventana atrapa (`trap(INDEX_OUT_OF_BOUNDS)`), aunque `k < len(ys)`: así un segmento nunca lee lo que escribe otro y el resultado con hilos es el de la ejecución en serie. La lectura solo vale en el cuerpo del `theta_seq` que escribe `ys` (también dentro de sus `gamma`, `fold` y `theta_while`), no en el cuerpo de un nodo paralelo anidado ni fuera del bucle (`E207`, como cualquier lectura de una región con escritor).

8. **Tramos.** Con `spans = src` (después de `out` y antes de `segment`), cada vuelta escribe un tramo de la salida en vez de un elemento: unos elementos copiados de `src` y otros copiados de lo ya escrito (las secuencias de LZ77, LZ4 o zstd). `src` es un slice de lectura (`shr`, `mut` u `own`) con el mismo tipo de elemento escalar que `ys` (`E104`; ni `bool` ni `record`), y se lee como una lectura indexada: su región tiene que ser disjunta de toda región que la función escriba, `ys` incluida (`E207`). El cuerpo termina en `yield (copy_at = p, copy_len = c, back_dist = d, back_len = m, n_1, ..., n_k)`, con `p`, `c`, `d` y `m` de tipo `u64` (`E104`) y los nombres de los acumuladores como arriba. Semántica, con `inicio` y `fin` los del segmento de `i` (o `0` y `len(xs)` sin `segment`):
   ```
   i = inicio
   while i < fin:
     (p, c, d, m, a) = body(i, a, xs[i])
     si c + m == 0, i + c + m > fin, p + c > len(src) o (m > 0 y (d == 0 o d > i + c - inicio)): trap(INDEX_OUT_OF_BOUNDS)
     for t in 0..c: ys[i + t] = src[p + t]
     for t in 0..m: ys[i + c + t] = ys[i + c + t - d]      (en orden: si d < m, repite)
     i = i + c + m
   ```
   Las comprobaciones se hacen antes de copiar: un tramo que atrapa no copia nada, y los anteriores quedan escritos. Tras la trampa, lo que hay en `ys` desde el final del último tramo correcto hasta el final de su segmento no está definido: en la CPU puede llevar lo copiado de más (abajo). Un tramo no cruza el final del segmento, así que los segmentos siguen siendo independientes. La lectura de lo ya escrito (regla 7) sigue valiendo, con `i` el principio del tramo. En la CPU, las copias van de 16 en 16 bytes cuando caben antes de `fin` (lo que se escribe de más queda dentro del segmento, después de `i + c + m`, y lo sobrescriben las vueltas siguientes) y, si no, elemento a elemento o con `memcpy`. En Metal, `MetalThreads::Segments` indica un hilo por segmento o uno para toda la entrada sin `segment`. Se lanza al menos un hilo para evaluar los inicializadores con entrada vacía. El host aporta las longitudes de entrada y salida y un buffer por acumulador final. Solo el último segmento escribe esos resultados. El kernel comprueba los tramos antes de copiar y avanza en orden para admitir solapamiento.

### 3.0c `theta_while` (bucle con salida temprana)

`(%a_1, ..., %a_k) = theta_while(max = M, init = (e_1, ..., e_k)) |%k, (%a_1, ..., %a_k)| { ... yield (continue = c, next_a_1 = n_1, ..., next_a_k = n_k) }`. Con un acumulador: `init = e`, `|%k, %a|` y `next_acc`. Los nombres del `yield` son opcionales.

1. `M : u64`, `%k : u64<wrap>` y cada `%a_j` con el tipo de `e_j`. El cuerpo da `c : bool` y cada `n_j` del tipo de `e_j` (errores de tipo `E104`).
2. Semántica: `a = (e_1, ..., e_k); for k in 0..M { (c, a) = body(k, a); if !c { break } }`. El nodo devuelve los `a` finales (los iniciales si `M == 0`). La vuelta que da `c = false` sí actualiza `a`. Siempre termina: como mucho `M` vueltas.
3. Puede ir en cualquier región: en una función, en el cuerpo de un bucle secuencial, en el de un bucle paralelo (si es puro) o en el de otro `theta_while`.
4. Un acumulador puede ser un token `st<R>`, con las reglas de los acumuladores de estado de `theta_seq` (§3.0b regla 6). También `st<world>`: el bucle es secuencial, así que el cuerpo puede hacer `io.*` o `foreign.call` en orden (spec/io.md). Solo si el `theta_while` está en una región que admite efectos (no en el cuerpo de un nodo paralelo, `E401`).
5. Rendimiento (no cambia la semántica): si todos los accesos `s[k]` o `s[base + k]` del cuerpo, con `base` de fuera, caben para `k < M`, el backend usa una copia del bucle sin comprobaciones de límites; si no, la que comprueba y atrapa en el acceso que se sale. Un `n_j = select(c, X, Y)` con el mismo `c` se lee como «X si sigue, Y si para», que es el `while (cond) ++l` de C.

### 3.1 `par_for` y `fold`

`par_for<R_out>(out = (ys, s_out)) |%i| { body }` escribe `ys[i] = yield` para cada `i in 0..len(ys)` y devuelve `st<R_out>`:
1. `ys` tiene capacidad `mut`/`own` y `s_out : st<R_out>` (`E104`); el token se consume (`E201`).
2. `%i : u64<wrap>`; el cuerpo es puro (`E401`) y produce exactamente un valor con la representación del elemento de `ys` (`E104`).
3. No hay slice de entrada: el cuerpo lee lo que necesite con `a[k]` (§3.2). Las iteraciones son independientes, así que el orden de ejecución (secuencial, SIMD, hilos) no es observable.

`fold<op, T>(start..end, init = z) |%d| { body }` es una reducción pura sobre un rango entero:
1. `start` y `end` son enteros con la misma representación; un literal sin tipo adopta la del otro extremo (`E104`). `%d` tiene ese tipo.
2. `init : T` y el `yield` del cuerpo tienen exactamente el tipo `T` (representación **y** semántica, `E104`); `op` debe estar definido para `T` (`E104`).
3. El cuerpo es puro (`E401`). Semántica: `acc = z; for d in start..end (en orden): acc = acc op yield(d)`; si `start >= end` el resultado es `z`.
4. Como en `par_map_reduce`, solo si `T` permite reasociar (`fM<reassoc|approx>`, entero `wrap`, o `op` en `min`/`max`/bit a bit) puede `OSIR-Plan` vectorizar o repartir la reducción.
5. **Leer lo que se escribe (`lend`):** `(%r, %s1, ...) = fold<op, T>(...) lend(%s, ...) |%d| { ... }` presta el token `st<R>` de cada región que el cuerpo lee y la función también escribe. Lo consume y lo devuelve detrás del resultado, así que la lectura queda después de las escrituras anteriores y antes de las siguientes. Un token que no sea `st<R>`, o prestado dos veces, es `E104` o `E201`.

### 3.1b `par_blocks` (bucle paralelo con memoria propia)

`(%s1', ...) = par_blocks<R1 -> B1, ...>(count = n, out = ((x1, s1, w1), ...)) |%j, (%b1, %t1), ...| { body }` da a cada vuelta `j` de `0..n` un trozo de cada salida para ella sola, `b1 = x1[j·w1 .. j·w1 + w1)`, que puede leer y escribir cuantas veces quiera. Es lo que hace falta para una recurrencia: un estado que se lee, se actualiza y se vuelve a leer, muchas veces y en bloques independientes. Ejemplo: [`recurrencia.osir`](../examples/recurrencia.osir).

1. `n` y cada `w` son `u64`, y no cambian entre vueltas. Cada `x` tiene capacidad `mut`/`own`, con su token `st<R>` (`E104`), que se consume (`E201`). Con dos o más salidas, sus regiones son disjuntas (`E203`).
2. `B1` es una región nueva (`E206`) contenida en `R1`. `%b1 : slice<B1, mut, T>` mide `w1`, y `%t1 : st<B1>` es su token. El cuerpo acaba con `yield (next_t1 = ..., ...)`, los tokens de todos sus bloques; con una sola salida, `yield %t`. El nodo devuelve los `st<R>`.
3. **Límites:** antes de empezar se comprueba que `n·w <= len(x)` para cada salida, sin desbordar. Si no, atrapa (`trap(INDEX_OUT_OF_BOUNDS)`) sin haber escrito nada. Lo que quede detrás de `n·w` no se toca.
4. **Cuerpo:** `load` y `store` en sus bloques, `fold` (con `lend` si los lee), `par_for` sobre un bloque, `gamma`, `theta_while`, `slice.sub` y llamadas a funciones de escalares. Otro `par_blocks`, un `par_map`, `io.*` o una reserva son `E401`. No puede escribir en otra región ni leer la que está escribiendo fuera de su bloque (`E207`), así que las vueltas son independientes y el orden no se nota.
5. **`par_for` en su sitio:** dentro del cuerpo, `par_for<B1>(out = (%b1, %t)) |%i|` puede leer `%b1[%i]`, el mismo elemento que escribe esa vuelta, y ningún otro (`E207`). Fuera de un `par_blocks` sigue sin poder.
6. **CPU:** los bloques se reparten entre los hilos y dan los mismos bits con cualquier número de ellos.
7. **GPU:** cada bloque lo hace un grupo SIMD de 32 hilos, que se reparten los `fold` que admiten reasociar y los `par_for`, y esperan antes y después de cada escritura. Solo dentro de un lote (`osir_rt_lote_inicio`): fuera, el reparto entre la GPU y la CPU repite en la CPU lo que falle en la GPU, y aquí ya se habría escrito encima de lo que hay que volver a leer. Por eso, fuera de un lote va entero a la CPU. Si en el lote algo atrapa o sale subnormal, `osir_rt_lote_fin` lo dice y quien llama repite desde el estado que guardó. En CUDA, un `fold` que admite reasociar y va justo detrás del `par_for` que escribe lo que lee va en su mismo bucle, con ese valor sin pasar por la memoria, si recorre el bloque entero y de él solo lee el elemento de su vuelta. Suma en el mismo orden y da los mismos bits; lo fija `cuda_blocks_match_the_reference_in_emulation`.
8. **El bloque en registros:** en la GPU de Apple, si el cuerpo solo lee de sus bloques el elemento de la vuelta (en un `fold` que admite reasociar o en un `par_for`), nada entero ni `bool` sale de un flotante y el bloque mide 32, 64, 128 o 256, cada hilo lleva sus elementos en registros de principio a fin, sin esperas, y los escribe al acabar. Son los mismos bits. Si algún número es tan pequeño que hay duda, el bloque se repite con el código de siempre. No hay que pedirlo; lo fijan `metal_blocks_in_registers_give_the_same_bits` y `a_block_that_other_lanes_read_stays_in_memory`.

### 3.2 Lecturas indexadas `a[k]` (Regla IDX-READ)

1. `a` es un slice, `k` un entero; el resultado tiene el tipo del elemento (`E104`).
2. **Límites:** si `k >= len(a)` (o `k < 0` en un índice con signo) la ejecución atrapa (`trap(INDEX_OUT_OF_BOUNDS)`). Nunca es UB. El backend elimina o iza la comprobación cuando la deduce (p. ej. `k` es la variable de un bucle sobre `a`, o `k = base + d` en un `fold` desde 0 con `base + end <= len(a)` comprobado una vez). En un bucle de filas `i` con `base = i*S` (`S` invariante) y un `fold 0..K` interno, calcula una vez la primera fila que no cabe, ejecuta las anteriores sin comprobar y atrapa en esa fila: las mismas escrituras antes de la trampa que comprobando fila a fila. Un índice acotado (`select(k < len(a), k, len(a) - 1)`, `select(k < len(a), k, 0)`, `select(k >= len(a), 0, k)`, `min(k, len(a) - 1)` o una combinación de ellos) está dentro si, y solo si, `a` no está vacío: el backend comprueba eso, que no depende de `k`, y atrapa en los mismos casos.
3. **Orden (`E207`):** una lectura indexada no consume ni produce tokens, así que no está ordenada respecto a las escrituras. Por eso solo es válida si la región de `a` es **demostrablemente disjunta** de toda región que la función escribe (salidas de bucles, `store`, regiones pasadas a `call`, `world` si hay `foreign.call`, regiones escapadas). Lo mismo vale para las lecturas dentro de un predicado de contrato. Una región creada con `region.alloc` en la función es memoria nueva: es disjunta de cualquier otra región, también si su nodo aparece después de la lectura. Una región de `region.freeze` también: no se escribe y es disjunta de todas (regla 6 de §2.2). Hay tres formas de leer una región que se escribe: con su token (`load`), en un `fold` con `lend` (§3.1 regla 5) y, dentro de un `par_blocks`, el elemento propio de un `par_for` (§3.1b regla 5).

### 3.3 Precondiciones `where len(...)` en el ABI

El cuerpo asume las cláusulas `where len(a) op len(b)` de la firma (p. ej. `len(in) == len(out)` hace seguras las escrituras de un `par_map`). El backend las comprueba una vez a la entrada de la función y atrapa si no se cumplen, de modo que un llamador C que las incumpla no puede provocar escrituras fuera de los buffers.

### 3.4 Slices comprimidos `where compress(R, codec)` (Regla COMPRESS)

La compresión es un layout: no cambia el programa, solo cómo llegan en memoria los slices de `R`.

1. **Tipado (`E104`):** el códec es conocido (hoy `float_exp3`), algún parámetro slice vive en `R` y todos los de `R` son `slice<R, shr, u16<…>>`: los bits de un `bf16`, solo lectura.
2. **Semántica:** la de los valores sin comprimir. El intérprete no ve la cláusula y `w[k]`, `slice.len(w)` y las entradas `in` de los bucles dan lo mismo que con el array original.
3. **ABI (CPU):** cada slice `w` de `R` llega como las partes del contenedor del códec, cada una con su puntero y su longitud y en orden (`float_exp3`: `w_tab`, `w_sm`, `w_p0`, `w_p1`, `w_p2`, `w_gb`, `w_sb`, `w_esc`; formato en `lib/compress/float_exp3.osir`, que también trae el compresor `fe3_encode`). `len(w)` es la longitud de `w_sm`. La forma del contenedor (tabla de 8, planos y contadores de grupo con `max(1, ceil(n/64))` elementos, contadores de superbloque y al menos un escape) se comprueba al entrar y atrapa si no se cumple. Los contadores no se comprueban: solo eligen qué escape se lee, siempre dentro de `w_esc`, así que un contenedor corrupto da valores malos, nunca lecturas fuera.
4. **Lectura:** cada `w[k]` se descomprime en el bucle que lee (código de 3 bits de los planos, tabla o escape, signo y mantisa). Un slice comprimido no se pasa a `call` ni a `foreign`, no se parte con `region.split` y no se lee en un `gamma` sin saltos: el backend da un error claro. En Metal el host comprueba las mismas longitudes que en la ABI nativa y enlaza las ocho partes, la longitud lógica y el último índice válido de escapes. Cada hilo reconstruye el valor al leerlo, limitando el índice de escape como en CPU. Se conserva el formato de bits del bf16, incluidos los valores especiales.

---

## 4. Reglas de disciplina epistémica de contratos

Para `contract<tag>(pred = P, fast = G_fast, fallback = G_fb [, cert = C])`:

1. **Pureza del predicado (Regla EPI-PURE):** $P$ no puede usar tokens `st<...>`/`eff<...>`, llamar a funciones (`foreign` o del módulo) ni leer slices `mut` (`E501`). Solo puede leer regiones `shr`/`own` visibles en el alcance y usar tests primitivos (`fN.is_finite`, `fN.is_nan`, `fN.is_inf`); sus operandos se tipan como el resto (`E104`, `E105`). En un predicado, la anotación opcional `<ieee754>` es equivalente a omitirla. El impresor usa la forma corta. Las licencias de redondeo, reasociación o aproximación no se aplican a estos tests.
2. **Igualdad de interfaz (Regla EPI-SIG):** `G_fast` y `G_fb` deben producir exactamente la misma tupla de tipos de valores y consumir/devolver el mismo conjunto de tokens lineales (`E502`).
3. **Prohibición de `proven` sin certificado (Regla EPI-NO-TRUST):**
   - Si `tag == proven` y no existe un certificado `cert` verificable por el comprobador interno (o derivación estática trivial desde $\Delta$), el verificador **rechaza el módulo** con `E503 (UNVERIFIED_PROVEN_CONTRACT)`.
   - El verificador reconstruye la prueba sobre el predicado o las ramas reales. Véanse los [formatos y límites de los certificados](certificates.md).
4. **Rebaja automática de `claim` (Regla EPI-DEMOTE):**
   - Si `tag == claim`:
     1. El verificador comprueba si $\Delta \vdash P$ (prueba estática rápida en $O(1)$–$O(n)$). Si es verdadera, promueve `claim` $\to$ `proven` (diagnóstico informativo `I101`).
     2. En caso contrario (o si el solver SMT opcional excede su timeout), rebaja `claim` $\to$ `guarded` y emite advertencia `W104`.
5. **Prohibición de `alt` sin equivalencia autorizada (Regla EPI-ALT):**
   - En `alt(G_1, ..., G_m | equiv = scheme)`, todas las ramas deben tener idéntica firma de tipos y efectos, y `scheme` debe ser un esquema reconocido y comprobado por el verificador (`layout_free_equiv`, `loop_fusion`, o `smt_cert` validado); de lo contrario, `E504`.
   - **Regla de selección (EPI-ALT-SELECT).** `alt(G_0, ..., G_{m-1} | equiv = scheme, select = if c_1 then i_1 else if c_2 then i_2 else d)` ejecuta, en cada ejecución del nodo, la rama `i_k` de la primera condición `c_k` que se cumple, o la `d` si no se cumple ninguna. Sin `select` se ejecuta `G_0`. Es la forma de que el autor elija el algoritmo según el tamaño, por ejemplo `select = if %n < 65536:u64<wrap> then 0 else 1` con `%n = slice.len(x)`. Los índices tienen que ser ramas que existen, y las condiciones solo pueden comparar **tamaños**: enteros que valen `slice.len`, parámetros enteros, constantes enteras y cuentas enteras (`cast`, aritmética) entre ellos, combinados con `&`, `|` y `!`. Nada que se lea de memoria (`a[i]`, `load`, acumuladores de bucles), ni campos, ni tests primitivos: si no, `E506`. Para elegir según los datos está `gamma`. Así la regla es barata (una comparación por condición, sin trampas posibles), cualquier host puede evaluarla sin leer los buffers (Metal) y el resultado observable es el de la rama elegida, que el intérprete calcula con la misma regla. En LLVM, las condiciones se evalúan sin saltos y un `switch` lleva a cada rama, que se genera una vez aunque la regla la nombre varias; si la regla solo nombra una rama, no queda comprobación. En Metal, cada rama tiene sus kernels y el host lanza los de la rama que dicta la regla. `osirc plan` lista los `alt` de cada función con su regla.
6. **Inocuidad de `hint` (Regla EPI-HINT):**
   - Todo `hint.*` debe tipar sus argumentos (ej. probabilidad en $[0.0, 1.0]$), pero nunca puede añadir hechos a $\Delta$ ni afectar el juicio de tipado/verificación.
   - **Volumetría esperada (una guía):** `hint.volume(%n, lo..hi, typical = t)` dice qué tamaños espera el autor para `%n` (entero sin signo, `E505` si no). Exige `lo <= t <= hi`. Con `name = "pedidos"` la magnitud tiene un nombre estable para los escenarios de un fichero `--config` (PLAN.md, «Escenarios de despliegue parametrizables»): un escenario da a cada nombre su rango y su valor típico, y el compilador decide con ellos en lugar de con los del código. El nombre no cambia nada sin `--config`. Es una guía, no una restricción: el backend puede ignorarla y el programa no comprueba ni exige que los datos caigan en el rango. Lo que el backend puede decidir al ejecutar con el tamaño real no la necesita: por ejemplo, emite versiones de un bucle para longitudes fijas de su `fold` y elige con el tamaño real en cada llamada. La volumetría solo quita las versiones que caen fuera de `lo..hi`, y esas longitudes las atiende una sola versión compacta. Siempre queda la versión general detrás: si los datos reales son otros, el programa da un resultado permitido por su semántica y solo cambia la velocidad. No es una precondición como `where`. Una versión para una longitud fija puede sumar en otro orden una suma con licencia `reassoc` (mismo margen de `ulp` que la general, ver `numeric-semantics.md`); con aritmética estricta o entera el resultado es idéntico bit a bit.

   - **Probabilidad de una condición:** `hint.likely(%c, p)` dice que el autor espera que el `bool` `%c` sea cierto con probabilidad `p`. Con `0,15 <= p <= 0,85` (la condición cambia sin patrón y un salto fallaría a menudo), el backend CPU genera sin saltos un `gamma` sobre `%c` cuyas ramas son pequeñas y puras (como mucho 8 nodos entre las dos: `const`, `cast`, operaciones sin división entera y lecturas `s[k]` de slices de escalares): calcula las dos y elige con `select`. Las comprobaciones de la rama que no se elige no cuentan: sus lecturas fuera de rango leen una celda de relleno y sus trampas se descartan; las de la rama elegida atrapan igual que con saltos. El resultado es el mismo con cualquier `p`; solo cambia la velocidad (docs/07 §5.25).
   - **Selectividad estimada.** En CPU, `hint.selectivity(active, 0.5)` se aplica a la condición `%active` o al campo `.active`. Tiene prioridad la primera pista de la región del predicado y después la primera de la función. Para `gamma` se usa la misma regla que con `hint.likely`, que tiene preferencia si está presente. Para `par_compact` se consulta el predicado de `keep`. Por debajo de 0,15 (0,02 en x86-64), si el valor hay que calcularlo, se salta la escritura de los elementos descartados. En los demás casos se compacta por bloques, sin saltos y en orden. Solo se escribe el prefijo aceptado. Una estimación falsa jamás exime de comprobar la capacidad ni autoriza a descartar filas. Con `--ignore-cpu-hints` se omite la pista.
   - **Función sin llamada.** `hint.inline()`, una vez y en la raíz de la función (si no, `E104`), pide al backend CPU que ponga su cuerpo en el sitio de cada llamada. LLVM ya lo hace con las funciones cortas; la pista es para una larga que se llama dentro del bucle caliente, donde separar en funciones no debe costar registros ni llamadas. El código crece con cada llamada. En GPU no tiene efecto.
   - `hint.strategy(cpu = default, dim = 7, rows = 513)` selecciona el reparto por trabajo para esa forma exacta, incluso con un perfil. También se aceptan `serial` (un hilo) y `split` (una partición objetivo por hilo). Solo se admite en la raíz de una función por filas compatible con `tune-cpu`, con dos entradas f32 compartidas, salida f32 mutable y un único `par_for` con suma f32 reasociable. Se admiten hasta 64 formas distintas con dimensiones u32 positivas. `dim` es el argumento de ancho explícito o la longitud de la primera entrada. `rows` es la longitud de la salida. Ambos se comprueban en ejecución y nunca se suponen ciertos para eliminar controles de límites.

### 4.1 Ejecución por bloques con abandono (Regla CHUNK-ABORT)

La semántica de un contrato `guarded` es: se evalúa `P` y se ejecuta `fast` o `fallback` **completos**. El backend puede implementarla por bloques (`ChunkedL1`: guarda y ruta rápida de cada bloque mientras los datos siguen en L1, una sola pasada por memoria) **sin cambiar el resultado** cuando:
1. `P = forall v in 0..n: Q(v)` con `n = slice.len(s)`.
2. `fast` es un único bucle (`par_map`, `par_map_reduce`, `theta_seq` o `par_for`) cuyo espacio de índices es `0..len(s)`, seguido como mucho de `cast`s del acumulador sin cambio de representación, y su cuerpo **no puede atrapar** (sin lecturas indexadas, división, aritmética entera `trap`, ni conversiones a entero no `sat`).
3. `fallback` reescribe el slice de salida de `fast` con un bucle de nivel superior y no lo menciona en ningún otro sitio.

Para bloques consecutivos `[c, c')` se evalúa `forall v in c..c': Q(v)`; si vale, se ejecuta `fast` sobre el bloque encadenando su acumulador. Cuando `Q` solo lee `s[v]`, el backend evalúa `Q` y `fast` **en el mismo bucle** sobre el bloque (`fast` se ejecuta de forma especulativa y, si `Q` falla en el bloque, su resultado se descarta); esto es válido precisamente por (2) y (3). En cuanto un bloque falla, se abandona y se ejecuta `fallback` **completo** desde el principio. Por (2) la ejecución parcial de `fast` no pudo atrapar; por (3) no deja nada observable. El resultado es, por tanto, exactamente el del contrato: `fast` en todo el rango si `P` vale (con el acumulador combinado en orden de bloques, que es una evaluación permitida bajo la licencia del acumulador), y `fallback` bit a bit si no. Con hilos, el rango se reparte en particiones contiguas (hasta 4 por hilo, para que los núcleos rápidos cojan las que dejan los lentos; su número solo depende de `n`, del número de hilos y del trabajo por elemento) y cada partición aplica la misma regla sobre su rango (guarda del bloque y `fast` sobre el bloque, en una sola pasada por los datos); si algún bloque falla, se activa un indicador atómico compartido, las demás particiones lo ven al empezar su siguiente bloque y dejan de trabajar, y cuando han terminado todas se ejecuta `fallback` completo. Las escrituras parciales de `fast` en rangos disjuntos quedan reescritas por (3) y los parciales del acumulador se combinan en orden de partición, que es otra evaluación permitida por su licencia; la semántica observable es la misma. (Antes la guarda se evaluaba en una pasada paralela completa y `fast` en otra, leyendo los datos dos veces: 1,49× más lento en `evaluate_orders` con 8 hilos, ver docs/07 §5.)

> La versión anterior de esta regla mezclaba bloques rápidos y de *fallback*. Eso solo es correcto si `fast` y `fallback` coinciden índice a índice bajo `Q`, una equivalencia que nadie verifica (y que una IA podría afirmar en falso); por eso se sustituyó por el abandono.

---

## 5. Llamadas entre funciones

`call f<R_1, ..., R_k>(args)` sustituye los parámetros de región de `f` por las regiones del llamador y exige:
1. Aridad y tipo exacto de cada argumento tras la sustitución (`E104`). Un `slice<R, own, T>` (de `region.alloc`) se acepta donde se espera `slice<R, mut, T>`: puede todo lo que puede este.
2. El llamador demuestra en su $\Delta$ las relaciones de la firma tras sustituir regiones y argumentos. Se comprueban `disjoint` (`E203`), `subregion` (`E209`) y todas las comparaciones de longitud (`E204`). Las longitudes deben referirse a parámetros slice. Las relaciones de regiones deben usar nombres conocidos en la firma. Un nombre inválido produce `E104`. La representación comprimida conserva las restricciones de §3.4.
3. **Préstamo de lectura (Regla CALL-SHR):** un argumento `slice<R, mut, T>` u `own` se acepta donde `f` espera `slice<R, shr, T>` si la llamada también consume un token `st<R>`. El llamado solo lee $R$ y el token ordena la llamada después de las escrituras previas a $R$ y antes de las siguientes, así que no hay carrera. Sin ese token la llamada no estaría ordenada respecto a las escrituras y sigue siendo `E104`. Ejemplo: `examples/mlp_relu.osir`, donde la segunda capa lee `hidden` después de que la primera lo escriba.

---

Para un parámetro de registro, la llamada OSIR conserva el tipo completo.
El [convenio de CPU](osir-v1.md#parámetros-de-registro-en-cpu) define el
orden de sus campos en la interfaz nativa.

### 5.1 Demostración de las precondiciones

`where k < len(x)` exige un parámetro `k` de tipo `u64` y un slice `x`.
Implica que el slice tiene al menos un elemento, o dos si además se exige
`k != 0`. La cláusula `where b != 0` admite parámetros enteros de cualquier
ancho. En una división con signo todavía hay que considerar el mínimo
dividido por −1. El [ejemplo](../examples/observa/contratos.osir) combina ambas.

Una llamada OSIR debe acreditar la cláusula sustituyendo los parámetros por
sus argumentos. Se admite la misma relación en el llamador, un divisor
literal distinto de cero o un índice literal con una cota de longitud
suficiente. Si no se acredita, se emite `E204`. Los tipos incorrectos dan
`E104` y las longitudes imposibles, `E210`. El intérprete, la máquina virtual
y la entrada nativa comprueban las condiciones antes de ejecutar el cuerpo.

La inclusión es reflexiva y transitiva. Por ejemplo, después de
`region.split<R -> A, B>`, tanto A como B están contenidas en R. Ser
disjuntas entre sí no prueba que una esté contenida en la otra.

Para `len(a) op len(b)` y `len(a) op N`, el verificador combina igualdades,
cotas transitivas y el intervalo de `u64`. Las comparaciones estrictas
separan dos longitudes enteras en al menos una unidad. Las distancias se
calculan en `i128`, sin redondeo ni desbordamiento al cruzar el máximo de
`u64`. Una desigualdad `!=` se puede usar en ambos sentidos, también junto
con `<=` o `>=` para demostrar una comparación estricta entre los mismos
operandos. Por sí sola no determina el orden.

Se conservan las igualdades de `region.freeze` y las reservas cuyo tamaño
procede de `slice.len`, un literal o una constante entera SSA. Los hechos
locales se restauran al salir del bloque. Si faltan pruebas, el compilador
rechaza la llamada. El análisis es conservador ante expresiones arbitrarias.
Las comprobaciones de entrada de la ABI (§3.3) siguen activas.

El [ejemplo de v1](../examples/grammar_v1.osir) pasa una entrada con
`len(data) >= 1` a una función que exige `len(points) > 0`.

## 6. Intrínsecos de producto escalar por filas

Estos intrínsecos son una alternativa al código genérico: [`vector_search.osir`](../examples/vector_search.osir) y [`mlp_relu.osir`](../examples/mlp_relu.osir) expresan lo mismo con `par_for` y `fold`, atrapan si una matriz es corta y son las versiones que usan las pruebas de rendimiento. Las variantes con intrínsecos están en los ficheros `*_intrinsics.osir`.

El [ejemplo de búsqueda vectorial](../examples/vector_search_intrinsics.osir) usa el intrínseco reservado
`call osir.batch_dot_f32<Q,D,O>(query, db, scores, dim, m, s_q, s_db, s_out)`.
Lee dos slices compartidos de `f32<ieee754>` y escribe uno mutable del mismo tipo.
Consume y devuelve los tres tokens de estado en orden. El verificador comprueba
los tipos, las tres regiones y la disjunción de O respecto de Q y D.

Para cada fila i en [0, m) se guarda la suma de `query[j] * db[i*dim+j]`
para j en [0, dim). La reducción admite reasociación y FMA en f32.
Una fila vacía produce +0. Con cero filas no hay escrituras.

El backend especializado reconoce la función que calcula `m = slice.len(scores)`,
llama al intrínseco y devuelve los tokens. La ABI nativa es
`(query, db, scores, m, dim)`. Las dos dimensiones son enteros no negativos
representables en i64 en CPU y en u32 en Metal. Los buffers deben contener al
menos dim, m × dim y m elementos respectivamente, con tamaños en bytes
representables en el destino. Java FFM comprueba las capacidades. En C y Metal
el llamador garantiza estas precondiciones. La disjunción física de los buffers
de salida y entrada es responsabilidad del llamador en todas las interfaces.

### 6.1 Subgrafos densos y ReLU en CPU

En un grafo, la consulta del producto escalar puede ser un slice mutable leído
como entrada de la siguiente capa. La matriz sigue siendo compartida.
`call osir.relu_f32<R>(buffer, s)` consume el token de R y devuelve el nuevo
estado de ese mismo slice mutable de f32. Para cada valor x, escribe +0 si
x < 0 y conserva x en otro caso, incluidos NaN y −0. Ambas operaciones
escriben el slice completo y están prohibidas dentro de un cuerpo paralelo puro.

El [ejemplo MLP](../examples/mlp_relu_intrinsics.osir) usa la ABI genérica, con un par
(puntero, longitud en elementos) por slice. El backend LLVM exige que dim y m
procedan de `slice.len` de la entrada y la salida respectivamente. Antes de
escribir valida que cada matriz contenga al menos dim × m elementos. Si hay
desbordamiento del producto o falta capacidad, la función nativa vuelve sin
escribir. La ABI es void y carece de código de error. El llamador sigue siendo
responsable de pasar longitudes reales no negativas y respetar las disjunciones.

Con `--fuse-dot-relu`, el planificador de CPU busca pares consecutivos en el
nivel superior de cada función. Solo combina el producto y la activación cuando
coinciden el buffer, la región y el token producido. El resultado activado
permanece visible para el llamador. El intérprete ejecuta las etapas por separado.
