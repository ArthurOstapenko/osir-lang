# Paquetes OSIR (`osir_package` 1) y `osirc install`

Un paquete OSIR es un repositorio con programas OSIR que otros quieren usar. `osirc install` lo baja de GitHub (o de otro repositorio git, o de un directorio), lo compila en la máquina donde se instala (nunca baja binarios: todo sale para esa CPU) y deja listo:
- los **programas** compilados, en el `PATH` al cargar `env`;
- cada **biblioteca nativa** con su **cabecera C** y su `.pc` de pkg-config, para usarla desde C;
- su **clase Java FFM**, en fuente y en `.jar`, y su **crate de Rust**, que cargan la biblioteca sin que haya que decirles dónde está.

```bash
osirc install propietario/repositorio                  # GitHub, rama principal
osirc install github.com/propietario/repositorio --ref=v1.2.0
osirc install propietario/repositorio@1.2.0            # lo mismo; si no hay «1.2.0», prueba «v1.2.0»
osirc install ploybot-ai/osir-lang/engine/cluster@1.2.0       # solo el paquete del subdirectorio engine/cluster
osirc install ploybot-ai/osir-lang@1.2.0 --path=engine/cluster  # lo mismo
osirc install osir-llm                                  # el ejecutor de modelos, por su nombre: ploybot-ai/osir-lang/engine
osirc install https://gitlab.com/equipo/paquete.git     # otra URL de git
osirc install ./mi-paquete                               # un directorio local
osirc install ./mi-paquete -- programa argumentos...     # y al acabar lo ejecuta una vez, para dejar algo ya calculado
osirc uninstall paquete
```

Las bibliotecas se compilan con `osirc build-lib`, así que salen para la CPU de esa máquina (`-mcpu=native`) y con los hilos que pide el paquete.

## Qué se puede pasar

| Forma | Qué es |
| --- | --- |
| `propietario/repositorio` | `https://github.com/propietario/repositorio.git` |
| `github.com/propietario/repositorio` | Lo mismo. |
| `https://github.com/propietario/repositorio[.git]` | Lo mismo. Una página de GitHub (`/tree/dev`, `/blob/…`) es un error: la rama va en `@` o `--ref`. |
| `osir-llm`, `osir-llm-cluster` | Los paquetes de OSIR, por su nombre: `ploybot-ai/osir-lang/engine` y `ploybot-ai/osir-lang/engine/cluster`. También con `@REV`. |
| `osir-lz4`, `osir-zstd` | El mismo paquete, [`lib/compress`](../lib/compress/), con los programas `lz4-osir` y `zstd-osir`. Solo en las versiones posteriores a la 1.0.0; con ella, `ploybot-ai/osir-lang/lib/compress`. Se desinstala como `osir-lz4`. |
| `propietario/repositorio/DIR` (en cualquiera de las tres formas de GitHub) | El paquete del subdirectorio `DIR`, como `--path=DIR`. |
| Cualquiera de las anteriores con `@REV` al final | La rama, etiqueta o revisión `REV`, como `--ref=REV`. También en otras URL `https://`. La `@` de `git@host:ruta` o de un usuario en la URL no cuenta. |
| Otra URL de git (`https://`, `ssh://`, `git://`, `file://`, `git@host:ruta`) | Se clona tal cual. |
| `.`, `./dir`, `../dir`, `/dir`, `~/dir` | Un directorio local: se usa sin copiarlo. |

Opciones:
- `--ref=REV`: rama, etiqueta o identificador completo de commit de 40 dígitos hexadecimales. Solo para repositorios remotos. El servidor debe permitir descargar la revisión. Para un identificador completo se comprueba que el commit obtenido coincide antes de compilar. Para ramas o etiquetas, si `REV` empieza por una cifra y no existe, se prueba `vREV`: `@1.2.0` instala la etiqueta `v1.2.0`. No se combina con `@REV`.
- `--path=DIR`: el paquete es el subdirectorio `DIR` del repositorio: su `osir.json` (con rutas relativas a `DIR`, que pueden subir con `..` sin salir del repositorio) o, sin manifiesto, sus `.osir` y los de `DIR/src`, en un paquete que se llama como `DIR`. Es relativo, sin `..`, y no puede salir del repositorio ni por un enlace. No se combina con `propietario/repositorio/DIR`.
- `--prefix=DIR`: dónde se instala. Por defecto, `OSIR_HOME`, y si no está definida, `~/.osir`.
- `--target=cpu|auto` fija el destino predeterminado de las bibliotecas sin `target` ni `scenario`. Por ejemplo, `osirc install . --path=engine --target=auto --prefix=build/engine`. Sin opción se conserva CPU para esas bibliotecas. El paquete `engine` ya declara `auto` para `llm_lote` y su lanzador pasa `--lote` a los modelos compatibles.
- `--threads=N`: hilos de las bibliotecas que no fijan los suyos. Por defecto, 1, como `build-lib`.

**Precalcular al compilar.** Con `-- PROGRAMA ARGUMENTOS...`, `osirc install` ejecuta una vez ese programa del paquete cuando todo está compilado y en su sitio. Sirve para calcular entonces, y no en el primer arranque, lo que solo depende de datos que ya se conocen. Por ejemplo, las instrucciones de sistema de un modelo:

```bash
osirc install osir-llm -- osir-llm glimmer --prefijo sistema.txt --precalcula
```

- Recibe los argumentos tal cual, en el directorio desde el que se instala y con las bibliotecas recién compiladas. Qué calcula y dónde lo guarda lo decide él: no entra en el recibo ni lo borra `uninstall`.
- Tiene que ser un programa del paquete. Si no lo es, se dice antes de compilar.
- Si falla, el paquete queda instalado y `osirc` sale con 1. Al reinstalar hay que volver a pedirlo.

El clon es superficial (`--depth=1`) y nunca pide contraseña: un repositorio privado o que no existe falla en el acto.

## El manifiesto `osir.json`

El [paquete de la raíz](../osir.json) instala el compilador. El [motor](../engine/osir.json) y el [servidor distribuido](../engine/cluster/osir.json) tienen sus propios manifiestos. Este es un ejemplo ficticio con una biblioteca de compresión y un programa en C.

```json
{
  "osir_package": 1,
  "name": "osir",
  "version": "0.1.0",
  "description": "Compilador OSIR y su biblioteca de compresión",
  "libraries": [
    {"name": "lz4osir", "source": "lib/compress/lz4.osir", "threads": 8,
     "java_class": "Lz4Osir", "java_package": "org.osir.compress"},
    {"name": "pedidos", "source": "src/pedidos.osir",
     "config": "escenarios/pedidos.json", "scenario": "pyme", "java": false}
  ],
  "programs": [
    {"name": "osirc", "cargo_package": "osirc"},
    {"name": "osir-lz4-demo", "sources": ["docs/ejemplos/lz4.c"], "libraries": ["lz4osir"]}
  ]
}
```

| Clave | Qué es |
| --- | --- |
| `osir_package` | Versión del esquema. Hoy, `1`. |
| `name` | Nombre del paquete: el del recibo y el de `osirc uninstall`. |
| `version` | Opcional. Cifras, letras, `.`, `-`, `+` o `_`. Va al recibo y a los `.pc`. |
| `description` | Opcional. Va a los `.pc`. |
| `libraries` | Las bibliotecas, cada una de uno o varios ficheros `.osir`. |
| `programs` | Los programas. Al menos una biblioteca o un programa. |

Cada **biblioteca**:

| Clave | Qué es |
| --- | --- |
| `name` | Nombre: `lib<name>.dylib` (o `.so`), `lib<name>.h`, `-l<name>`, `pkg-config <name>`, `java/<name>.jar`. |
| `source` | Su `.osir`. |
| `sources` | En vez de `source`, una lista de `.osir` que forman un solo módulo, como en los programas: la línea `module` es la del último. |
| `target` | `"cpu"` (por defecto) o `"auto"`: `build-lib --target=auto`, que reparte entre la CPU y la GPU (Metal en un Mac, CUDA en Linux). La GPU se mira al instalar: en Linux sin GPU NVIDIA sale solo para la CPU, y si luego se añade una hay que reinstalar. No se combina con `scenario`, que ya fija el destino. |
| `threads` | De 1 a 64, o `"auto"`: los núcleos de la máquina donde se instala. Si no está, los de `--threads`. |
| `config`, `scenario` | El código de ese escenario ([`config-escenarios.md`](config-escenarios.md)): fija hilos y destino, así que no se combina con `threads`. |
| `java` | `false` para no generar la clase Java. Por defecto, `true`. |
| `java_class` | Nombre de la clase. Por defecto, el de la biblioteca en CamelCase: `float_exp3` da `FloatExp3`. |
| `java_package` | Paquete Java de la clase. Sin él, la clase va en el paquete sin nombre, que un proyecto Java con paquetes no puede importar. |
| `rust` | `false` para no generar el crate de Rust. Por defecto, `true`. Su tipo se llama como la clase Java. |

Cada **programa** es de una de cinco clases:
- **OSIR**: `osir` (ficheros `.osir`) y, opcionales, `threads` y `target` (como en las bibliotecas; sin `target`, solo la CPU). Se compila con `osirc build-exe` (`-mcpu=native`). Hasta que OSIR tenga `import`, varios ficheros forman un solo módulo: el último, el que define `main`, pone la línea `module`, y los demás aportan sus funciones. Así `lib/compress` instala `lz4-osir` con `["lz4.osir", "lz4_cli.osir"]`. Con `overrides` (más ficheros `.osir`), sus funciones sustituyen a las del mismo nombre: la que había pasa a llamarse `antes_NOMBRE`, y la nueva puede llamarla. Sirve para hacer una variante de un programa sin tocarlo: `osir-llm-cluster` ([`engine/cluster/osir.json`](../engine/cluster/osir.json)) es `osir-llm` con unas pocas funciones cambiadas.
- **Java**. Por ejemplo, `{"name":"saludo","java":["Hola.java"],"main_class":"demo.Hola"}`. Requiere `javac`, `jar` y `java` en el PATH. Compila las fuentes UTF-8 contra las bibliotecas Java del paquete y guarda el programa en `share/osir/java/<paquete>/<name>.jar`. El lanzador de `bin/` pasa los argumentos a la clase indicada y habilita el acceso nativo de FFM.
- **C**: `sources` (ficheros `.c`) y, opcional, `libraries` (por defecto, todas las del paquete). Se compila con `clang -O2 -mcpu=native` desde la raíz del repositorio, con las cabeceras y bibliotecas del paquete. Se enlaza con el `rpath` del prefijo, así que funciona desde cualquier directorio.
- **Python**: `python` (el guion), opcional `modules` (los `.py` que importa), `files` (los demás ficheros que lee a su lado, de cualquier tipo) y `library_args`, que da a cada biblioteca del paquete la opción con que el guion recibe su ruta (`{"--gemv": "llm_gemv"}`). Python no se compila: el guion, sus módulos y sus ficheros se copian a `share/osir/python/<paquete>/`, y `bin/<name>` es un lanzador de `sh` que lo ejecuta con `--gemv=<prefijo>/lib/libllm_gemv.so` y lo que se le pase después, que manda (`argparse` se queda con la última). `OSIR_PYTHON` elige el intérprete (por defecto, `python3`); las dependencias de Python (numpy…) las pone quien instala.
- **Rust**: `cargo_package`. Se compila con `cargo build --release -p <cargo_package> --bin <name>`. Así el propio repositorio de OSIR instala `osirc`.

Todos los nombres empiezan por letra o cifra y siguen con letras, cifras, `_`, `.` o `-` (hasta 64). Las rutas son relativas a la raíz, sin `..`, y no pueden salir del repositorio, tampoco con un enlace simbólico.

**Sin `osir.json`**, cada `.osir` de la raíz y de `src/` es una biblioteca con el nombre del fichero, y el paquete se llama como el repositorio. Para instalar programas hace falta el manifiesto.

Los errores dicen `osir.json:línea:columna`, como los de `--config`. Una clave desconocida es un error, para que una errata no se ignore.

## Qué queda instalado

```
~/.osir/
  bin/                         los programas
  lib/lib<x>.dylib             cada biblioteca (en Linux, .so)
  lib/pkgconfig/<x>.pc         para compilar en C
  include/lib<x>.h             su cabecera C, la de build-lib
  java/<Clase>.java, <x>.jar   su clase Java FFM
  rust/<x>/                    su crate de Rust (Cargo.toml y src/lib.rs)
  share/osir/python/<p>/       los guiones de Python del paquete, sus módulos y sus ficheros
  env                          lo que hay que cargar en la shell
  share/osir/paquetes/<p>.json el recibo del paquete
```

**C.** El `.pc` da `-I`, `-L`, `-l` y el `rpath`:

```bash
clang app.c $(pkg-config --cflags --libs lz4osir) -o app
```

En macOS la biblioteca se instala con nombre `@rpath/lib<x>.dylib`: `build-lib` le pone la ruta con la que se creó, que sería la del directorio de preparación. Si al cambiarlo la firma ad hoc deja de ser válida (ARM64 no carga una biblioteca sin firma), se vuelve a firmar.

**Java.** La clase lleva la ruta de la biblioteca instalada en `LIBRARY` y un constructor que la carga de ahí:

```java
import org.osir.compress.Lz4Osir;

try (Arena arena = Arena.ofConfined()) {
    Lz4Osir lz4 = new Lz4Osir(arena);   // o new Lz4Osir(otraRuta, arena)
    ...
}
```

```bash
java --enable-native-access=ALL-UNNAMED -cp ~/.osir/java/lz4osir.jar App.java
```

Es lo que genera `osirc build-lib --java --java-library=RUTA --java-package=PAQUETE`. Para compilar los enlaces FFM hacen falta `javac` 22 o superior y `jar`. Si faltan, se instala solo el fuente y se avisa. Los programas Java que no usan FFM pueden seguir compilándose con un JDK anterior.

**Rust.** `rust/<x>` es un crate sin dependencias ni `build.rs` (en el nombre, `.` pasa a `_`). Su tipo carga con `dlopen` la biblioteca instalada en este equipo, como la clase Java, así que el programa no necesita `rpath` ni enlazarla al compilar:

```toml
[dependencies]
lz4osir = { path = "/Users/yo/.osir/rust/lz4osir" }
```

```rust
let lz4 = lz4osir::Lz4Osir::load()?;              // o Lz4Osir::open(otra_ruta)
let m = lz4.lz4_encode(&src, &mut starts, &mut data);
```

Cada función con slices y escalares es un método sobre `&[T]` y `&mut [T]`. Antes de llamar comprueba las precondiciones `where len(..)` de la firma (si fallan, `panic!`); dentro, un índice fuera de rango atrapa como en C. Las que reciben `record`, slices comprimidos, `f16` o enteros de 128 bits no se exponen: el módulo dice cuáles y remite al header C. Es lo que genera `osirc build-lib --rust --rust-library=RUTA` (`lib<x>.rs`).

**`env`.** Añade el prefijo a `PATH`, `PKG_CONFIG_PATH` y `CLASSPATH` (con `java/*`) y define `OSIR_HOME`. Se puede cargar dos veces sin repetir rutas. `osirc install` no toca `~/.zshrc` ni `~/.bashrc`: dice qué línea añadir.

`osirc list [--prefix=DIR]` muestra los nombres de los paquetes por orden alfabético, uno por línea. Un prefijo inexistente da una lista vacía. `osirc env [--prefix=DIR]` imprime la orden para cargar el entorno. Con `--append-to=FICHERO` añade la orden al final de ese perfil si aún no hay una línea idéntica. Crea el fichero si falta y conserva las líneas anteriores.

```bash
. ~/.osir/env
```

## Varias versiones a la vez

Cada prefijo es una instalación independiente, con su `env`, sus programas, sus bibliotecas y su crate de Rust, que apunta a su propia biblioteca. Dos versiones del mismo paquete van en dos prefijos:

```bash
osirc install ploybot-ai/osir-lang/engine/cluster@1.2.0 --prefix=~/.osir-1.2.0
osirc install ploybot-ai/osir-lang/engine/cluster@1.3.0 --prefix=~/.osir-1.3.0
~/.osir-1.2.0/bin/lz4-osir -d x.lz4 ; ~/.osir-1.3.0/bin/lz4-osir -d x.lz4
```

En un mismo prefijo, dos paquetes no pueden instalar el mismo fichero (ver más abajo).

## El recibo y la reinstalación

`share/osir/paquetes/<paquete>.json` guarda el origen, la rama o etiqueta que se usó (`v1.2.0` si se pidió `1.2.0`), el subdirectorio, el commit del repositorio, la versión de osirc y la lista de ficheros instalados. El commit solo se apunta si es verdad: en un directorio local, solo si es la raíz de su repositorio y no tiene cambios sin guardar (en todo el repositorio, también con `--path`).

- **Todo o nada.** Todo se compila en un directorio de preparación dentro del prefijo (`.instalando-*`). Solo si todo sale bien se mueve a su sitio, con `rename`: no quedan ficheros a medias, y un programa que esté usando la biblioteca anterior sigue con ella.
- **No se pisa nada ajeno.** Si un fichero es de otro paquete, o existe y no lo instaló `osirc install`, la instalación se para antes de mover nada.
- **Reinstalar actualiza.** Se sustituyen los ficheros del paquete y se quitan los que la versión nueva ya no tiene.
- **`osirc uninstall <paquete>`** borra los ficheros de su recibo y el recibo. Un recibo estropeado no puede hacer borrar nada fuera del prefijo: cada fichero tiene que ser una ruta relativa sin `..`.

## Seguridad

Instalar un paquete es fiarse de él: sus programas se ejecutan en la máquina, y un programa de cargo puede ejecutar código al compilarse (`build.rs`), como en `cargo install`. `osirc install` no lo empeora: las rutas del manifiesto no pueden salir del repositorio, el manifiesto no puede pasar opciones a `clang`, y los nombres no pueden escapar de su directorio.

## Límites

- Los programas Java usan el JDK local y las bibliotecas del propio paquete. No resuelven dependencias externas.
- Cada biblioteca lleva su propio runtime. Dos bibliotecas `"target": "auto"` que usen los mismos pesos los suben a la GPU dos veces: es mejor juntar sus `.osir` en una con `sources`, como `llm_lote` en [`engine`](../engine/osir.json).
- `osirc install` no calibra las bibliotecas (`tune-cpu`): solo las compila para la CPU de la máquina.
- Para medir cada revisión con su propio compilador, se instala desde un directorio: `benchmarks/instalar_base.sh` crea un `git worktree` en esa revisión.
- Windows no está soportado, como en el resto de `osirc`.
