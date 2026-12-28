//! `osirc mcp`: lo mismo que las órdenes de observación, comparación, análisis y compilación, para
//! un agente. Protocolo MCP por la entrada y la salida estándar, un mensaje JSON por línea.
use super::analisis;
use super::charla::{CLAVES, Carga};
use super::comparar;
use super::contadores;
use super::duelo::enfrentar;
use super::equipo::Equipo;
use super::json::{J, obj};
use super::peticiones::Peticiones;
use super::remoto::{self, Remotos};
use super::sesion::{self, Sesion};
use super::vista::{Binarios, Opciones, bytes};
use super::{Cambio, OCUPACION, absoluta, duelo, gpu, mira_gpu, mirada, orden, pedido, servidor};
use std::fmt::Write as FmtWrite;
use std::io::{BufRead, Error, Result, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

const PROTOCOLOS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

const FASES: &str = "Reparte el tiempo de esa función entre sus bucles, lo que llama y las piezas que le pone el compilador (sesgo, softmax, productos…). Necesita las líneas, que osir_observa pone al compilar.";
const GUIA: &str = "Para ver un programa por dentro mientras se ejecuta. osir_observa lo arranca y dice por dónde va, en qué líneas se le va el tiempo y en qué espera. osir_mira vuelve a mirar cuando quieras, sin pararlo. Con cuenta, osir_observa dice cuántas veces pasa por unas líneas y con qué valores: es lo que explica por qué un bucle es caro. osir_compara mide otra versión del programa, o de una sola función, frente a la actual; osir_compara_servidores, dos servidores de modelos o el mismo con otras opciones, con la misma carga. osir_gpu dice en qué se va el tiempo de la GPU, qué ha acabado en la CPU y qué la frena. osir_plan, osir_consejos y osir_codigo enseñan qué decide y qué genera el compilador; osir_verifica, los errores; osir_corre ejecuta una función suelta y osir_optimiza busca la mejor configuración para una carga. osir_diff compara dos sesiones o dos compiladores, y osir_verifica_numerica, los números de una versión con los de otra. Mide siempre antes de dar por buena una mejora: lo que sale de mirar es una pista, no una prueba. Todas valen también para otro equipo, con equipo: la orden que abre allí osirc mcp, por ejemplo «ssh lab osirc mcp». Las rutas y las sesiones son entonces de allí; osir_envia lleva ficheros.";

/// Nombre, qué hace, campos (nombre, tipo, qué es) y cuáles hacen falta.
type Herramienta = (&'static str, &'static str, &'static [(&'static str, &'static str, &'static str)], &'static [&'static str]);

/// Lo admiten todas.
const EQUIPO: (&str, &str, &str) = ("equipo", "string", "Para hacerlo en otro equipo, la orden que abre allí osirc mcp: ssh lab osirc mcp, docker exec -i caja osirc mcp… Las rutas, las carpetas y las sesiones son las de allí. Sin nada, en este.");

const HERRAMIENTAS: [Herramienta; 17] = [
    ("osir_equipo", "Qué procesador es, qué núcleos tiene y cómo de ocupados están ahora, memoria, temperatura, GPU y qué otros programas compiten.", &[], &[]),
    (
        "osir_observa",
        "Arranca un programa en segundo plano y dice por dónde va, línea a línea, y en qué se le va el tiempo. Devuelve la sesión para volver a mirar con osir_mira. Con cuenta mide pasos, valores, filtros ('FUNC:%v si %x < 16') o pares 2D ('FUNC:%a/%b'). Con gpu=true compila con --observe y devuelve tabla de kernels GPU, copias, esperas, reservas y entradas repetidas. Con pmu=true recoge contadores hardware (Linux). Con pid observa un proceso ya en marcha (Linux).",
        &[
            ("programa", "string", "Un .osir, un ejecutable o un guion .py. Opcional si se pasa pid."),
            ("argumentos", "array", "Los del programa."),
            ("entrada", "string", "Fichero que recibe por la entrada estándar."),
            ("carpeta", "string", "Desde dónde se ejecuta. Por defecto, la de este servidor."),
            ("entorno", "object", "Variables de entorno, con valores de texto."),
            ("opciones", "array", "Para compilar un .osir: --threads=N, --recipes=A,B, --cpu-profile=F, --target=auto."),
            ("fuentes", "array", "Los demás ficheros .osir del programa: módulos, que se juntan con él, o recetas."),
            ("compilar", "string", "Orden de shell previa que compila el programa antes de observarlo (para proyectos multi-fichero)."),
            ("cuenta", "array", "Cuenta líneas y valores: FUNCIÓN, FUNCIÓN:%VALOR [si %COND < N], FUNCIÓN:%A/%B, LÍNEA, LÍNEA-LÍNEA, FICHERO:LÍNEA o all. Requiere .osir."),
            ("gpu", "boolean", "Si es true, compila el .osir con --observe (--target=auto salvo que gpu_auto=false) y devuelve tabla por función de cálculo GPU, copias, esperas, reservas y repeticiones."),
            ("gpu_auto", "boolean", "Con gpu=true, si añade --target=auto (true por defecto)."),
            ("repetir_entradas", "boolean", "Con gpu=true, activa OSIR_OBSERVE_REPEAT=1 para detectar llamadas con entradas repetidas."),
            ("pmu", "boolean", "Recoge contadores hardware PMU (fallos de caché, saltos mal previstos) en Linux."),
            ("por_instruccion", "boolean", "Con pmu=true, muestrea direcciones con PERF_SAMPLE_IP para atribuir fallos de caché y saltos a línea/función (true por defecto)."),
            ("memoria", "boolean", "Interpone malloc/calloc/realloc/free y resume reservas, pico vivo y posibles fugas por línea."),
            ("pid", "integer", "Engancharse a un PID ya en marcha sin reiniciarlo (Linux)."),
            ("espera_s", "number", "Cuánto se le deja correr antes de la primera mirada, o hasta que acabe si acaba antes. Por defecto 1."),
            ("veces", "integer", "Lo ejecuta tantas veces seguidas y suma lo visto. Para programas cortos."),
            ("salida", "string", "Fichero donde dejar la salida estándar; /dev/null para no guardarla."),
            ("lineas", "integer", "Cuántas líneas de código. Por defecto 12."),
            ("maquina", "string", "Función de la que enseñar el código máquina con el tiempo de cada instrucción."),
            ("fases", "string", FASES),
            ("tope_mb", "integer", "Si se indica, limita la carpeta de sesiones a estos MiB borrando las más antiguas terminadas, nunca las de otra conexión abierta."),
        ],
        &[],
    ),
    (
        "osir_mira",
        "Mira otra vez una sesión sin parar el programa: hilos, CPU, esperas, recorrido, código máquina y pistas. Con referencia muestra el diff línea a línea frente a otra sesión. Con cuentas_sesion cruza CPU y cuentas para estimar ns y ciclos por pasada.",
        &[
            ("sesion", "string", "La que devolvió osir_observa, o last: la última de esta conexión."),
            ("ultimos_s", "number", "Solo los últimos segundos. Sin nada, desde el arranque."),
            ("espera_s", "number", "Espera antes de mirar, o hasta que acabe si acaba antes."),
            ("lineas", "integer", "Cuántas líneas de código. Por defecto 12."),
            ("maquina", "string", "Función de la que enseñar el código máquina."),
            ("fases", "string", FASES),
            ("pid", "integer", "Otro proceso de la misma sesión."),
            ("referencia", "string", "Otra sesión frente a la cual mostrar la diferencia por función y línea."),
            ("cuentas_sesion", "string", "Otra sesión compilada con cuenta para calcular el coste medio por pasada."),
        ],
        &["sesion"],
    ),
    (
        "osir_sesiones",
        "Enumera las sesiones que ha empezado esta conexión, con su estado y tamaño en disco. Con todas, también las de la consola y las de otros agentes. Con limpiar_mb borra las terminadas más antiguas, menos las de otra conexión abierta.",
        &[("todas", "boolean", "También las que no son de esta conexión, con el nombre de quien las empezó."), ("limpiar_mb", "integer", "Reduce el tamaño total de sesiones terminadas hasta este máximo en MiB.")],
        &[],
    ),
    ("osir_para", "Termina el programa de una sesión. Lo observado se queda.", &[("sesion", "string", "La sesión.")], &["sesion"]),
    (
        "osir_compara",
        "Mide una o varias alternativas frente a la actual con la misma entrada, comprobando que el resultado sea idéntico. Admite listas en alternativas, entradas y equipos (matriz multi-variante / multi-entrada / multi-equipo), fuentes extra y orden de compilación previa.",
        &[
            ("actual", "string", "Un .osir, un ejecutable, una biblioteca o una sesión."),
            ("alternativa", "string", "Fichero con la otra versión."),
            ("alternativas", "array", "Lista de ficheros alternativos para comparar todos en una tabla."),
            ("funcion", "string", "La única función que cambia (actual debe ser .osir)."),
            ("argumentos", "array", "Los del programa. Para biblioteca, la orden con {}."),
            ("entradas", "array_any", "Lista de conjuntos de argumentos (cada uno un array de strings o {nombre, argumentos, entrada}) para evaluar varias entradas."),
            ("equipos", "array", "Lista de órdenes de equipo (p. ej. [\"\", \"ssh lab osirc mcp\"]) para comparar en varios equipos y juntar las tablas."),
            ("entrada", "string", "Fichero que recibe por la entrada estándar."),
            ("carpeta", "string", "Desde dónde se ejecuta."),
            ("salidas", "array", "Ficheros que escribe y que tienen que salir iguales."),
            ("opciones", "array", "Para compilar un .osir."),
            ("fuentes", "array", "Los demás ficheros .osir del programa, para la actual y las alternativas: módulos o recetas."),
            ("compilar", "string", "Orden previa de compilación en shell antes de medir."),
            ("rondas", "integer", "Por defecto 15. Hacen falta 6 para concluir."),
            ("max_segundos", "number", "Por defecto 30."),
        ],
        &["actual"],
    ),
    (
        "osir_compara_servidores",
        "Dos servidores, o el mismo con otras opciones, con la misma carga: cuál tarda menos, con su intervalo, y si contestan lo mismo. De los de modelos con la API de OpenAI, conversaciones a la vez; de cualquier otro, con ruta y cuerpos, tus peticiones, y las respuestas se comparan campo a campo.",
        &[
            ("actual", "string", "El programa del servidor, o http://equipo:puerto."),
            ("argumentos", "array", "Los del programa, con {puerto} donde va el puerto."),
            ("entorno", "object", "Variables de entorno de los dos."),
            ("carpeta", "string", "Desde dónde se ejecutan."),
            ("alternativa", "string", "El otro programa o dirección."),
            ("argumentos_alternativa", "array", "Todos los argumentos de la alternativa."),
            ("entorno_alternativa", "object", "Variables que solo tiene la alternativa."),
            ("ruta", "string", "Para un servidor que no es de chat, a qué ruta suya van las peticiones, como /v1/embeddings. Va con cuerpos o fichero_cuerpos; de la carga de chat solo vale usuarios."),
            ("cuerpos", "array_any", "Con ruta, las peticiones: el JSON de cada una. En cada ronda van todas, a los dos servidores."),
            ("fichero_cuerpos", "string", "Con ruta, un fichero con las peticiones: un JSON por línea, o una lista."),
            ("usuarios", "integer", "Conversaciones, o peticiones, a la vez. Por defecto 1."),
            ("turnos", "integer", "Mensajes por conversación. Por defecto 3."),
            ("sistema", "integer", "Tokens de sistema. Por defecto 100."),
            ("documento", "integer", "Tokens del primer mensaje. Por defecto 400."),
            ("nuevos", "integer", "Tokens de cada mensaje posterior. Por defecto 50."),
            ("salida", "integer", "Tokens máximos de respuesta. Por defecto 48."),
            ("textos", "array", "Ficheros de texto para los documentos."),
            ("peticion", "object", "Campos extra de petición, p. ej. {\"ignore_eos\": true}."),
            ("rondas", "integer", "Por defecto 10."),
            ("max_segundos", "number", "Por defecto 120."),
            ("esperar_gpu_segundos", "number", "En Mac con servidores locales, espera y repite rondas si otros usan al menos el 5 % de la GPU. Tope total de espera y rondas descartadas (0 a 3600, por defecto 0)."),
            ("uno_cada_vez", "boolean", "No tener los dos en memoria a la vez."),
        ],
        &["actual"],
    ),
    (
        "osir_gpu",
        "Qué hace la GPU mientras trabaja un programa de OSIR: el tiempo de cada núcleo, qué ha acabado en la CPU en mitad de un lote, con la función y el motivo, y qué frena a la GPU: los vatios, la temperatura, la memoria, el cálculo o el propio programa. De un servidor de modelos lo separa por fases: leer, escribir o comprobar lo que propone el borrador, y proponer. Lo arranca y lo para; dura max_segundos, más arrancarlo dos veces y, la primera vez y si hay .osir, compilar una copia.",
        &[
            ("programa", "string", "Un .osir, un ejecutable, o la dirección de un servidor en marcha: de ese solo se sabe qué frena a la GPU de este equipo."),
            ("argumentos", "array", "Los del programa. Si es un servidor, con {puerto} donde va el puerto: es lo que le dice que hay que ponerle carga."),
            ("entorno", "object", "Variables de entorno, con valores de texto."),
            ("carpeta", "string", "Desde dónde se ejecuta."),
            ("fuente", "string", "El .osir del que sale un ejecutable, para saber de qué función es lo que va a la CPU. Por defecto, el que esté a su lado con el mismo nombre y .osir detrás."),
            ("usuarios", "integer", "De un servidor, cuántas conversaciones a la vez. Por defecto 1."),
            ("sistema", "integer", "Tokens de las instrucciones, comunes a todas. Por defecto 100."),
            ("documento", "integer", "Tokens de cada pregunta, para leer. Por defecto 400."),
            ("nuevos", "integer", "Tokens de cada pregunta, para escribir. Por defecto 50."),
            ("salida", "integer", "Tokens de cada respuesta, para escribir. Por defecto 48."),
            ("textos", "array", "Ficheros de los que salen las preguntas. Por defecto, documentación técnica en español."),
            ("peticion", "object", "Lo que se añade a cada petición, como {\"ignore_eos\": true}."),
            ("max_segundos", "number", "Por defecto 60."),
        ],
        &["programa"],
    ),
    (
        "osir_envia",
        "Copia ficheros de este equipo a otro, por la misma conexión, para observarlos o compararlos allí.",
        &[("ficheros", "array", "Los de aquí."), ("a", "string", "Carpeta de allí.")],
        &["equipo", "ficheros"],
    ),
    (
        "osir_verifica",
        "Verifica un módulo OSIR y devuelve diagnósticos, avisos (W201..W701) y límites de GPU (--target=metal|cuda|auto) en JSON.",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("recetas", "array", "Ficheros .osir de recetas compartidas."),
            ("destino", "string", "cpu (defecto), metal, cuda o auto (dice qué bucles se quedan en CPU y por qué)."),
            ("unidades", "string", "check (defecto), observe u off."),
            ("trampas", "boolean", "Informa de accesos y divisiones enteras sin demostrar (I702)."),
            ("estricto", "boolean", "Trata avisos W201..W701 como error."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
    (
        "osir_plan",
        "Muestra el plan de compilación YAML, las estrategias elegidas, reservas en heap tras fusión y decisiones de perfiles.",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("hilos", "integer", "Número de hilos CPU."),
            ("destino", "string", "cpu, metal, ptx, spirv o auto."),
            ("perfil_cpu", "string", "Ruta a un perfil de tune-cpu u optimize."),
            ("perfil_gpu", "string", "Ruta(s) a perfiles de tune-gpu."),
            ("muestras", "string", "Directorio --samples para estrategias con verify."),
            ("opciones", "array", "Opciones extra de plan (--baseline, --runtime-table, etc.)."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
    (
        "osir_consejos",
        "Ejecuta osirc advise y devuelve en JSON las estrategias aplicadas (A001) y recomendaciones verificadas (A101..A207) con fichero, línea y operación sugerida.",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("hilos", "integer", "Número de hilos CPU."),
            ("destino", "string", "cpu (defecto) o auto (incluye bucles GPU)."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
    (
        "osir_codigo",
        "Emite LLVM IR o código GPU (Metal/CUDA) de un módulo o de una sola función (--function), con desglose opcional por clase de instrucción (FMA, mul, div64, cargas, trampas, heap) y ablación estática o dinámica real en GPU (cronometra original vs sin_trampas vs fma/fast-math vs sin_div64).",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("tipo", "string", "llvm (defecto), metal, cuda o ptx."),
            ("funcion", "string", "Filtra por esta función (en emit-gpu salta funciones no compatibles con GPU)."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("hilos", "integer", "Número de hilos CPU (para llvm)."),
            ("destino", "string", "Destino para emit-llvm (cpu, auto)."),
            ("perfil_cpu", "string", "Perfil CPU para emit-llvm."),
            ("perfil_gpu", "string", "Perfil GPU para emit-gpu."),
            ("desglose", "boolean", "Incluye conteo por clase de instrucción y pistas de optimización (true por defecto)."),
            ("ablacion", "boolean", "En GPU con funcion, añade ablación de trampas, div64, FMA y memoria."),
            ("dinamico", "boolean", "Con ablacion=true, compila y cronometra variantes reales del kernel en la GPU local (Metal/CUDA)."),
            ("tamano", "integer", "Número de elementos para ablación dinámica GPU, o de bloques si el núcleo es un par_blocks. Por defecto, el largo de la salida que haya en «valores», o 262144."),
            ("argumentos_funcion", "string", "Ablación dinámica de un par_for con los datos de una llamada (sintaxis de run --args, admite @fichero). Excluye valores y tamano."),
            ("valores", "object", "Para la ablación dinámica, con qué valores trabaja el núcleo: {\"dim\":512,\"x\":262144}. De un número, su valor; de un slice, su largo. Los números que use y no se den, se piden."),
            ("rondas", "integer", "Rondas cronometradas por variante en GPU (por defecto 15)."),
            ("incluir_codigo", "boolean", "Si devolver el texto completo del código emitido (true por defecto, truncado si pasa de 64 KiB)."),
            ("opciones", "array", "Opciones extra de compilación."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
    (
        "osir_corre",
        "Ejecuta una función o programa OSIR con osirc run (intérprete y/o nativo), con explicación de qué bucles van por bloques y cuáles vuelta a vuelta.",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("funcion", "string", "Función a ejecutar (si no es main)."),
            ("argumentos_funcion", "string", "Argumentos --args=NOMBRE=VALOR,... (escalares, [v1,v2], zeros:N, @FICHERO)."),
            ("argumentos", "array", "Argumentos de main tras --."),
            ("salidas", "string", "Slices de salida a volcar --out=NOMBRE=FICHERO,..."),
            ("repeticiones", "integer", "Ejecuta N veces y devuelve mediana y p95."),
            ("nativo", "string", "auto (defecto), off (solo intérprete) u only (solo nativo)."),
            ("explicar", "boolean", "Dice qué bucles van por bloques y por qué."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
    (
        "osir_optimiza",
        "Ejecuta osirc optimize sobre un programa y su carga real (fichero JSON o carga en línea). Con explicar=true observa la carga una vez y dice qué probaría y qué haría con la GPU.",
        &[
            ("programa", "string", "Ruta al fichero .osir."),
            ("carga", "any", "Ruta a un fichero workload JSON o el objeto JSON completo de osir_workload 1."),
            ("objetivo", "string", "latency (defecto), p95, throughput, serving o memory."),
            ("memoria", "string", "Límite de memoria, p. ej. 4GB o 512MiB."),
            ("presupuesto", "string", "Tiempo máximo, p. ej. 60s o 10m."),
            ("hilos", "integer", "Hilos máximos."),
            ("destino", "string", "cpu (defecto) o auto (incluye GPU)."),
            ("espacio_grafos", "string", "classic, memory, stages, full, fusion (bucles, teselas y memoria) o search para comparar en el programa."),
            ("solo", "array", "Subconjunto de ejes: options, threads, target, constants, graphs, variants, kernels, fusion, cache (solo explícita)."),
            ("explicar", "boolean", "Solo explica qué observa y probaría, sin buscar perfil (true por defecto si no se da salida)."),
            ("salida", "string", "Ruta del perfil de salida (-o) cuando explicar=false."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa", "carga"],
    ),
    (
        "osir_diff",
        "Compara dos sesiones de observación línea a línea (sesion_a y sesion_b) o dos compiladores osirc sobre una lista de programas (compilador_a, compilador_b y programas).",
        &[
            ("sesion_a", "string", "Sesión de referencia."),
            ("sesion_b", "string", "Sesión nueva (o last)."),
            ("lineas", "integer", "Cuántas líneas mostrar (defecto 15)."),
            ("ultimos_s", "number", "Ventana final en segundos."),
            ("compilador_a", "string", "Ruta al osirc de referencia."),
            ("compilador_b", "string", "Ruta al osirc candidato (por defecto, este osirc)."),
            ("programas", "array", "Lista de ficheros .osir a comparar entre ambos compiladores."),
            ("tipo", "string", "llvm (defecto), metal, cuda o ptx."),
            ("funcion", "string", "Función concreta a comparar."),
            ("hilos", "integer", "Hilos para emit-llvm."),
            ("destino", "string", "Destino para emit-llvm."),
            ("opciones", "array", "Opciones extra de compilación."),
        ],
        &[],
    ),
    (
        "osir_verifica_numerica",
        "Depurador diferencial numérico: compara referencia (--baseline o intérprete --native=off) frente a versión optimizada, GPU o alternativa, devolviendo primer índice distinto, max abs/rel, max ULP y discrepancias de NaN, Inf y ceros con signo.",
        &[
            ("programa", "string", "Ruta al fichero .osir de referencia."),
            ("alternativa", "string", "Otro .osir candidato (opcional; si se omite compara el mismo programa optimizado vs baseline/intérprete)."),
            ("funcion", "string", "Función a ejecutar con osirc run (si se omite, compila y ejecuta main)."),
            ("argumentos_funcion", "string", "Argumentos --args=... cuando se indica funcion."),
            ("argumentos", "array", "Argumentos de main cuando no se indica funcion."),
            ("salida_slice", "string", "Nombre del slice de salida a comparar bit a bit cuando se indica funcion."),
            ("tipo_dato", "string", "f32, f64, i64, u64 o u8 (por defecto u8/bytes)."),
            ("opciones", "array", "Opciones de compilación para la candidata (p. ej. --target=auto, --threads=4)."),
            ("recetas", "array", "Ficheros .osir de recetas."),
            ("carpeta", "string", "Carpeta de trabajo."),
        ],
        &["programa"],
    ),
];

fn lista() -> J {
    J::Lista(
        HERRAMIENTAS
            .iter()
            .map(|(nombre, que, campos, hacen_falta)| {
                let props = campos
                    .iter()
                    .chain([&EQUIPO])
                    .map(|(n, tipo, d)| {
                        let j = match *tipo {
                            "array" => obj! {"type": "array", "items": obj! {"type": "string"}, "description": *d},
                            "array_any" => obj! {"type": "array", "description": *d},
                            "any" => obj! {"description": *d},
                            t => obj! {"type": t, "description": *d},
                        };
                        (n.to_string(), j)
                    })
                    .collect();
                let lee = matches!(
                    *nombre,
                    "osir_equipo" | "osir_mira" | "osir_sesiones" | "osir_verifica" | "osir_plan" | "osir_consejos" | "osir_diff"
                );
                obj! {
                    "name": *nombre, "description": *que,
                    "inputSchema": obj! {"type": "object", "properties": J::Obj(props), "required": hacen_falta.to_vec(), "additionalProperties": false},
                    "annotations": obj! {"readOnlyHint": lee, "openWorldHint": false},
                }
            })
            .collect(),
    )
}

fn revisa(h: &Herramienta, a: &J) -> Result<()> {
    let J::Obj(dados) = a else { return Err(Error::other("los argumentos tienen que ser un objeto")) };
    for (k, v) in dados {
        let Some((_, tipo, _)) = h.2.iter().chain([&EQUIPO]).find(|c| c.0 == k) else {
            return Err(Error::other(format!("{} no tiene «{k}»; admite {}", h.0, h.2.iter().chain([&EQUIPO]).map(|c| c.0).collect::<Vec<_>>().join(", "))));
        };
        let vale = match (*tipo, v) {
            (_, J::Nada) => true,
            ("any", _) => true,
            ("string", J::Txt(_)) | ("object", J::Obj(_)) => true,
            ("array", J::Lista(v)) => v.iter().all(|x| matches!(x, J::Txt(_) | J::Num(_))),
            ("array_any", J::Lista(_)) => true,
            ("number", J::Num(n)) => n.is_finite() && *n >= 0.0,
            ("integer", J::Num(n)) => n.fract() == 0.0 && *n >= 0.0,
            ("boolean", J::Si(_)) => true,
            _ => false,
        };
        if !vale {
            return Err(Error::other(format!("«{k}» no es del tipo {tipo}")));
        }
    }
    match h.3.iter().find(|k| matches!(a.get(k), None | Some(J::Nada))) {
        Some(k) => Err(Error::other(format!("falta «{k}»"))),
        None => Ok(()),
    }
}

fn busca(nombre: &str) -> Result<&'static Herramienta> {
    HERRAMIENTAS.iter().find(|h| h.0 == nombre).ok_or_else(|| Error::other(format!("no hay ninguna herramienta «{nombre}»")))
}

fn compila_previo(orden_sh: Option<&str>, carpeta: &std::path::Path) -> Result<()> {
    let Some(cmd) = orden_sh.filter(|c| !c.trim().is_empty()) else { return Ok(()) };
    let o = Command::new("sh").args(["-c", cmd]).current_dir(carpeta).output()?;
    if !o.status.success() {
        return Err(Error::other(format!(
            "la orden de compilación falló ({:?}):\n{}{}",
            o.status.code(),
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        )));
    }
    Ok(())
}

/// El programa con los módulos que le acompañan. Sin ninguno, él mismo.
fn con_modulos(programa: &str, modulos: &[PathBuf]) -> Result<String> {
    if modulos.is_empty() || !programa.ends_with(".osir") {
        return Ok(programa.to_string());
    }
    let p = absoluta(programa)?;
    let todos: Vec<PathBuf> = modulos.iter().filter(|m| **m != p).chain([&p]).cloned().collect();
    let texto = crate::instalar::join_modules(std::path::Path::new("/"), &todos).map_err(Error::other)?;
    Ok(sesion::unido(p.file_name().unwrap_or_default(), &texto)?.display().to_string())
}

/// De los ficheros de más, los módulos; los demás son recetas y se le pasan al compilador.
fn modulos_y_recetas(opciones: &mut Vec<String>, fuentes: &[String]) -> Result<Vec<PathBuf>> {
    let (mut modulos, mut recetas) = (vec![], vec![]);
    for f in fuentes {
        let r = absoluta(f)?;
        let texto = std::fs::read_to_string(&r).map_err(|e| Error::other(format!("{f}: {e}")))?;
        if texto.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with(';')).is_some_and(|l| l.starts_with("module ")) {
            modulos.push(r);
        } else {
            recetas.push(r.display().to_string());
        }
    }
    agrega_recetas(opciones, &recetas);
    Ok(modulos)
}

/// El principio de un texto, sin partir una letra.
fn corta(t: &str, max: usize) -> &str {
    &t[..t.floor_char_boundary(max)]
}

/// Lo que se ha pedido junto y no se puede hacer a la vez. Mejor decirlo que no hacer caso.
fn sin(a: &J, modo: &str, sobran: &[&str]) -> Result<()> {
    let v: Vec<&str> = sobran.iter().copied().filter(|k| match a.get(k) {
        None | Some(J::Nada | J::Si(false)) => false,
        Some(J::Lista(v)) => !v.is_empty(),
        _ => true,
    }).collect();
    if v.is_empty() { Ok(()) } else { Err(Error::other(format!("con «{modo}» no vale «{}»: pídelo en otra llamada", v.join("», «")))) }
}

fn agrega_recetas(opciones: &mut Vec<String>, fuentes: &[String]) {
    if fuentes.is_empty() {
        return;
    }
    let extra = fuentes.join(",");
    if let Some(pos) = opciones.iter().position(|o| o.starts_with("--recipes=")) {
        opciones[pos].push(',');
        opciones[pos].push_str(&extra);
    } else {
        opciones.push(format!("--recipes={extra}"));
    }
}

/// Lo que se le enseña al agente y lo mismo en datos.
fn llama(nombre: &str, a: &J, b: &mut Binarios) -> Result<(String, J)> {
    revisa(busca(nombre)?, a)?;
    let segundos = |k: &str, si_no: f64| Duration::from_secs_f64(a.num(k).unwrap_or(si_no).min(3600.0));
    let espera = |s: &Sesion, cuanto: Duration| {
        let fin = Instant::now() + cuanto;
        while s.viva() && Instant::now() < fin {
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let fichero = |k: &str| a.txt(k).map(absoluta).transpose();
    let carpeta_dir = || -> Result<PathBuf> {
        match fichero("carpeta")? {
            Some(c) => Ok(c),
            None => std::env::current_dir(),
        }
    };
    let bool_opt = |k: &str, defecto: bool| match a.get(k) {
        Some(J::Si(v)) => *v,
        _ => defecto,
    };
    let variables = |k: &str| -> Vec<(String, String)> {
        let Some(J::Obj(v)) = a.get(k) else { return vec![] };
        v.iter().map(|(k, v)| (k.clone(), if let J::Txt(v) = v { v.clone() } else { v.to_string() })).collect()
    };
    let carga = || -> Result<Carga> {
        let mut c = Carga::default();
        for (_, k) in CLAVES {
            if let Some(n) = a.num(k) {
                c.pon(k, n as usize);
            }
        }
        c.textos = a.lista("textos").iter().map(absoluta).collect::<Result<_>>()?;
        c.extra = servidor::extra(a.get("peticion"));
        if let Some(r) = a.txt("ruta") {
            let suyos = match (a.get("cuerpos"), fichero("fichero_cuerpos")?) {
                (Some(J::Lista(v)), None) => v.clone(),
                (None, Some(f)) => Peticiones::de_fichero(&f)?,
                _ => return Err(Error::other("con ruta hacen falta las peticiones: cuerpos, o fichero_cuerpos")),
            };
            c.peticiones = Some(Peticiones::new(r, suyos)?);
        } else if ["cuerpos", "fichero_cuerpos"].iter().any(|k| a.get(k).is_some()) {
            return Err(Error::other("falta la ruta a la que van esas peticiones"));
        }
        c.vale().map(|()| c)
    };
    let ver = |s: &Sesion, b: &mut Binarios, o: &Opciones, pid: Option<u32>, ref_id: Option<&str>, cnt_id: Option<&str>| -> Result<(String, J)> {
        let v = mirada(s, b, o, pid)?;
        let ((salida, n_salida), (errores, n_errores)) = (s.escrito("salida", 2000), s.escrito("errores", 2000));
        let mut t = format!("Sesión {}\n{}", s.id, v.texto());
        let mut diff_j = J::Nada;
        if let Some(rid) = ref_id {
            let sr = Sesion::abrir(rid)?;
            let vr = mirada(&sr, b, o, None)?;
            let (dt, dj) = analisis::diff_sesiones(&sr.id, &vr, &s.id, &v, o.lineas);
            t.push('\n');
            t.push_str(&dt);
            diff_j = dj;
        }
        let mut cpp_j = J::Nada;
        if let Some(cid) = cnt_id {
            let sc = Sesion::abrir(cid)?;
            let vc = mirada(&sc, b, &Opciones::default(), None)?;
            let (ct, cj) = analisis::coste_por_pasada((&s.orden()?, &v), (&sc.orden()?, &vc))?;
            t.push_str(&ct);
            cpp_j = cj;
        }
        for (que, texto, n) in [("LO ÚLTIMO QUE HA ESCRITO", &salida, n_salida), ("LO ÚLTIMO QUE HA ESCRITO POR ERRORES", &errores, n_errores)] {
            if !texto.trim().is_empty() {
                t.push_str(&format!("\n{que}\n{}\n", texto.trim_end()));
            } else if n > 0 {
                t.push_str(&format!("\n{que}\n{} que no son texto.\n", bytes(n as f64)));
            }
        }
        let otros = s.procesos();
        if otros.len() > 1 && s.orden().is_ok_and(|o| o.veces <= 1) {
            t.push_str(&format!("\nLa sesión tiene {} procesos ({}). Mira otro con pid.\n", otros.len(), otros.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")));
        }
        Ok((t, obj! {
            "sesion": s.id.clone(), "vista": v.json(), "diff": diff_j, "coste_por_pasada": cpp_j,
            "salida": salida, "salida_bytes": n_salida, "errores": errores, "procesos": otros
        }))
    };
    let opciones = Opciones { ultimos: a.num("ultimos_s").filter(|n| *n > 0.0), lineas: a.num("lineas").unwrap_or(0.0) as usize, maquina: a.txt("maquina").map(str::to_string), fases: a.txt("fases").map(str::to_string) };
    match nombre {
        "osir_equipo" => {
            let e = Equipo::mirar(None, OCUPACION);
            Ok((e.texto() + &e.avisos().iter().map(|a| format!("  - {a}\n")).collect::<String>(), e.json()))
        }
        "osir_observa" => {
            if let Some(pid) = a.num("pid") {
                sin(a, "pid", &["programa", "argumentos", "compilar", "opciones", "fuentes", "gpu", "cuenta", "memoria", "pmu", "veces", "salida", "entrada", "entorno", "maquina", "fases"])?;
                return contadores::proceso(pid as u32, a.num("espera_s").unwrap_or(1.0));
            }
            if let Some(mb) = a.num("tope_mb") {
                sesion::limpiar_cuota((mb as u64) * 1024 * 1024, 2)?;
            }
            let prog = a.txt("programa").ok_or_else(|| Error::other("falta «programa» (o indica «pid» para observar un proceso en marcha)"))?;
            let dir = carpeta_dir()?;
            compila_previo(a.txt("compilar"), &dir)?;
            let mut compilar = a.lista("opciones");
            let modulos = modulos_y_recetas(&mut compilar, &a.lista("fuentes"))?;
            let prog = &con_modulos(prog, &modulos)?;
            if bool_opt("gpu", false) {
                sin(a, "gpu", &["cuenta", "memoria", "pmu", "veces", "salida", "maquina", "fases"])?;
                let fuente = absoluta(prog)?;
                return analisis::observar_gpu(
                    &fuente,
                    &a.lista("argumentos"),
                    &compilar,
                    &dir,
                    fichero("entrada")?.as_deref(),
                    &variables("entorno"),
                    bool_opt("repetir_entradas", false),
                    bool_opt("gpu_auto", true),
                );
            }
            let cuenta = a.lista("cuenta");
            if !cuenta.is_empty() {
                compilar.push(format!("--count={}", cuenta.join(",")));
            }
            let mut o = orden(prog, a.lista("argumentos"), compilar)?;
            o.entrada = fichero("entrada")?;
            o.carpeta = dir;
            o.entorno = variables("entorno");
            o.salida = a.txt("salida").map(std::path::absolute).transpose()?;
            o.veces = a.num("veces").map_or(1, |n| n as u32);
            o.memoria = bool_opt("memoria", false);
            if bool_opt("pmu", false) {
                sin(a, "pmu", &["cuenta", "memoria", "veces", "maquina", "fases"])?;
                return contadores::pmu(&o, bool_opt("por_instruccion", true));
            }
            let s = Sesion::detras(&o)?;
            espera(&s, segundos("espera_s", 1.0));
            ver(&s, b, &opciones, None, None, None)
        }
        "osir_mira" => {
            let s = Sesion::abrir(a.txt("sesion").unwrap_or(""))?;
            espera(&s, segundos("espera_s", 0.0));
            ver(&s, b, &opciones, a.num("pid").map(|n| n as u32), a.txt("referencia"), a.txt("cuentas_sesion"))
        }
        "osir_envia" => Err(Error::other("falta «equipo»: a dónde se mandan")),
        "osir_sesiones" => {
            let mut limpiado = None;
            if let Some(mb) = a.num("limpiar_mb") {
                limpiado = Some(sesion::limpiar_cuota((mb as u64) * 1024 * 1024, 0)?);
            }
            let todas = Sesion::todas();
            let total_bytes: u64 = todas.iter().map(Sesion::tamano).sum();
            let ver_todas = matches!(a.get("todas"), Some(J::Si(true)));
            let v: Vec<J> = todas.iter().filter(|s| ver_todas || s.mia()).map(Sesion::resumen).collect();
            let otras = todas.len() - v.len();
            let mut t = String::new();
            if let Some((borradas, queda)) = &limpiado {
                let _ = writeln!(t, "Limpieza: {} sesiones borradas, quedan {}.", borradas.len(), bytes(*queda as f64));
            }
            for s in &v {
                let de = if ver_todas { format!(" [{}]", s.txt("de").unwrap_or("")) } else { String::new() };
                let _ = writeln!(t, "{}{de}: {} ({}). {}", s.txt("sesion").unwrap_or(""), s.txt("estado").unwrap_or(""), s.txt("tamano").unwrap_or(""), s.txt("orden").unwrap_or(""));
            }
            if v.is_empty() {
                t.push_str(if otras > 0 { "Esta conexión no ha empezado ninguna sesión.\n" } else { "No hay ninguna sesión.\n" });
            }
            if otras > 0 {
                let _ = writeln!(t, "Hay {otras} que no son de esta conexión: con todas se ven, y por su nombre se abren.");
            }
            if !todas.is_empty() {
                let _ = writeln!(t, "Total en disco: {} ({} sesiones).", bytes(total_bytes as f64), todas.len());
            }
            Ok((t, obj! {"sesiones": v, "otras": otras, "total_bytes": total_bytes, "total": bytes(total_bytes as f64),
                "borradas": limpiado.map(|x| x.0.len())}))
        }
        "osir_para" => {
            let s = Sesion::abrir(a.txt("sesion").unwrap_or(""))?;
            let f = s.parar()?;
            Ok((format!("{}: {}.", s.id, f.texto()), s.resumen()))
        }
        "osir_compara_servidores" => {
            let suyos = matches!(a.get("argumentos_alternativa"), Some(J::Lista(_))).then(|| a.lista("argumentos_alternativa"));
            let otra = Cambio { con: a.txt("alternativa"), args: suyos, entorno: variables("entorno_alternativa") };
            let mut d = duelo(a.txt("actual").unwrap_or(""), a.lista("argumentos"), variables("entorno"), fichero("carpeta")?, otra, carga()?)?;
            d.rondas = a.num("rondas").map_or(d.rondas, |n| n as usize).max(1);
            d.tope = segundos("max_segundos", d.tope.as_secs_f64());
            let espera = a.num("esperar_gpu_segundos").unwrap_or(0.0);
            if !(0.0..=3600.0).contains(&espera) {
                return Err(Error::other("esperar_gpu_segundos debe estar entre 0 y 3600"));
            }
            d.espera_gpu = Duration::from_secs_f64(espera);
            d.uno_cada_vez = a.get("uno_cada_vez").and_then(|v| if let J::Si(b) = v { Some(*b) } else { None });
            let i = enfrentar(&d)?;
            Ok((i.texto().to_string(), i.json().clone()))
        }
        "osir_gpu" => {
            let mut g = mira_gpu(a.txt("programa").unwrap_or(""), a.lista("argumentos"), variables("entorno"), fichero("carpeta")?, fichero("fuente")?, carga()?)?;
            g.tope = segundos("max_segundos", g.tope.as_secs_f64());
            let i = gpu::mirada(&g)?;
            Ok((i.texto().to_string(), i.json().clone()))
        }
        "osir_verifica" => {
            let dir = carpeta_dir()?;
            let mut args = vec!["verify".to_string(), "--format=json".into()];
            let recetas = a.lista("recetas");
            if !recetas.is_empty() {
                args.push(format!("--recipes={}", recetas.join(",")));
            }
            if let Some(d) = a.txt("destino").filter(|d| *d != "cpu") {
                args.push(format!("--target={d}"));
            }
            if let Some(u) = a.txt("unidades") {
                args.push(format!("--units={u}"));
            }
            if bool_opt("trampas", false) { args.push("--traps".into()); }
            if bool_opt("estricto", false) {
                args.push("--strict".into());
            }
            args.push(a.txt("programa").unwrap_or("").into());
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            let diags = J::leer(out.trim()).unwrap_or_else(|_| J::Lista(vec![]));
            let n_diags = match &diags { J::Lista(v) => v.len(), _ => 0 };
            let txt = if cod == 0 && n_diags == 0 {
                format!("Verificación correcta: sin diagnósticos ({}).\n", a.txt("programa").unwrap_or(""))
            } else {
                format!("Verificación (código {cod}, {n_diags} diagnósticos):\n{}{}", out, if err.is_empty() { String::new() } else { format!("\n{err}") })
            };
            Ok((txt, obj! {"ok": cod == 0, "codigo": cod, "diagnosticos": diags, "errores": err}))
        }
        "osir_plan" => {
            let dir = carpeta_dir()?;
            let mut args = vec!["plan".to_string()];
            let recetas = a.lista("recetas");
            if !recetas.is_empty() { args.push(format!("--recipes={}", recetas.join(","))); }
            if let Some(h) = a.num("hilos") { args.push(format!("--threads={}", h as u32)); }
            if let Some(d) = a.txt("destino") { args.push(format!("--target={d}")); }
            if let Some(p) = a.txt("perfil_cpu") { args.push(format!("--cpu-profile={p}")); }
            if let Some(p) = a.txt("perfil_gpu") { args.push(format!("--gpu-profile={p}")); }
            if let Some(m) = a.txt("muestras") { args.push(format!("--samples={m}")); }
            args.extend(a.lista("opciones"));
            args.push(a.txt("programa").unwrap_or("").into());
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            if cod != 0 {
                return Err(Error::other(format!("osirc plan falló ({cod}):\n{err}{out}")));
            }
            Ok((out.clone(), obj! {"plan": out, "avisos": err}))
        }
        "osir_consejos" => {
            let dir = carpeta_dir()?;
            let mut args = vec!["advise".to_string(), "--format=json".into()];
            let recetas = a.lista("recetas");
            if !recetas.is_empty() { args.push(format!("--recipes={}", recetas.join(","))); }
            if let Some(h) = a.num("hilos") { args.push(format!("--threads={}", h as u32)); }
            if let Some(d) = a.txt("destino") { args.push(format!("--target={d}")); }
            args.push(a.txt("programa").unwrap_or("").into());
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            if cod != 0 {
                return Err(Error::other(format!("osirc advise falló ({cod}):\n{err}{out}")));
            }
            let lista = J::leer(out.trim()).unwrap_or_else(|_| J::Lista(vec![]));
            let mut txt = String::new();
            if let J::Lista(ref v) = lista {
                if v.is_empty() {
                    txt.push_str("Sin consejos pendientes.\n");
                } else {
                    for c in v {
                        let _ = writeln!(
                            txt,
                            "[{}] ({}) {}: {}",
                            c.txt("code").unwrap_or(""), c.txt("severity").unwrap_or(""),
                            c.txt("function").unwrap_or(""), c.txt("message").unwrap_or("")
                        );
                    }
                }
            }
            Ok((txt, obj! {"consejos": lista}))
        }
        "osir_codigo" => {
            let dir = carpeta_dir()?;
            let tipo = a.txt("tipo").unwrap_or("llvm");
            let func = a.txt("funcion");
            let recetas = a.lista("recetas");
            let recetas_str = (!recetas.is_empty()).then(|| recetas.join(","));
            if a.get("argumentos_funcion").is_some() && (!bool_opt("ablacion", false) || !bool_opt("dinamico", false)
                || a.get("tamano").is_some() || a.get("valores").is_some() || a.txt("argumentos_funcion").is_none()) {
                return Err(Error::other("argumentos_funcion requiere ablacion y dinamico, sin tamano ni valores"));
            }
            if bool_opt("ablacion", false) && !matches!(tipo, "metal" | "cuda") {
                return Err(Error::other("la ablación es de un núcleo de la GPU: pide «tipo» metal o cuda"));
            }
            if bool_opt("ablacion", false) {
                let f = func.ok_or_else(|| Error::other("ablacion=true requiere indicar «funcion»"))?;
                let prog = dir.join(a.txt("programa").unwrap_or(""));
                let din = bool_opt("dinamico", false);
                let tam = a.num("tamano").map(|v| v as usize);
                let ron = a.num("rondas").map_or(15, |v| v as usize);
                let valores = match a.get("valores") {
                    Some(J::Obj(v)) => v.iter().map(|(k, v)| match v {
                        J::Num(n) => Ok((k.trim_start_matches('%').to_string(), *n)),
                        _ => Err(Error::other(format!("en «valores», {k} no es un número"))),
                    }).collect::<Result<Vec<_>>>()?,
                    _ => vec![],
                };
                return analisis::ablacion_kernel(&prog, f, tipo, recetas_str.as_deref(), din, tam, ron, &valores, a.txt("argumentos_funcion"), &dir);
            }
            let mut args = if tipo == "llvm" {
                let mut v = vec!["emit-llvm".to_string()];
                if let Some(h) = a.num("hilos") { v.push(format!("--threads={}", h as u32)); }
                if let Some(d) = a.txt("destino") { v.push(format!("--target={d}")); }
                if let Some(p) = a.txt("perfil_cpu") { v.push(format!("--cpu-profile={p}")); }
                v
            } else {
                let mut v = vec!["emit-gpu".to_string(), format!("--target={}", if tipo == "ptx" { "cuda" } else { tipo })];
                if let Some(f) = func { v.push(format!("--function={f}")); }
                if let Some(p) = a.txt("perfil_gpu") { v.push(format!("--gpu-profile={p}")); }
                v
            };
            if let Some(r) = &recetas_str { args.push(format!("--recipes={r}")); }
            args.extend(a.lista("opciones"));
            args.push(a.txt("programa").unwrap_or("").into());
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            if cod != 0 {
                return Err(Error::other(format!("osirc {} falló ({cod}):\n{err}", args[0])));
            }
            let out = if tipo == "ptx" { crate::nvidia::a_ptx(&out).map_err(Error::other)? } else { out };
            let filtrado = analisis::filtra_codigo(tipo, &out, func)?;
            let mut txt = String::new();
            let mut desglose_j = J::Nada;
            if bool_opt("desglose", true) {
                let (dt, dj) = analisis::desglose_codigo(tipo, &filtrado, func);
                txt.push_str(&dt);
                desglose_j = dj;
            }
            let incluir = bool_opt("incluir_codigo", true);
            let truncado = filtrado.len() > 65536;
            let codigo_out = if incluir {
                if truncado { corta(&filtrado, 65536).to_string() + "\n; ... truncado a 64 KiB ...\n" } else { filtrado.clone() }
            } else {
                String::new()
            };
            if incluir {
                if !txt.is_empty() { txt.push('\n'); }
                txt.push_str(&codigo_out);
            }
            Ok((txt, obj! {"tipo": tipo, "funcion": func, "bytes": filtrado.len(), "truncado": truncado, "desglose": desglose_j, "codigo": incluir.then_some(codigo_out)}))
        }
        "osir_corre" => {
            let dir = carpeta_dir()?;
            let mut args = vec!["run".to_string()];
            let recetas = a.lista("recetas");
            if !recetas.is_empty() { args.push(format!("--recipes={}", recetas.join(","))); }
            if let Some(f) = a.txt("funcion") { args.push(format!("--function={f}")); }
            if let Some(af) = a.txt("argumentos_funcion") { args.push(format!("--args={af}")); }
            if let Some(s) = a.txt("salidas") { args.push(format!("--out={s}")); }
            if let Some(r) = a.num("repeticiones") { args.push(format!("--repeat={}", r as u32)); }
            if let Some(nv) = a.txt("nativo") { args.push(format!("--native={nv}")); }
            if bool_opt("explicar", false) { args.push("--explain".into()); }
            args.push(a.txt("programa").unwrap_or("").into());
            let main_args = a.lista("argumentos");
            if !main_args.is_empty() {
                args.push("--".into());
                args.extend(main_args);
            }
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            let txt = format!("Código {cod}\n{}{}", out, if err.is_empty() { String::new() } else { format!("\nSTDERR:\n{err}") });
            Ok((txt, obj! {"ok": cod == 0, "codigo": cod, "salida": out, "errores": err}))
        }
        "osir_optimiza" => {
            let dir = carpeta_dir()?;
            let tmp = tempfile::tempdir()?;
            let carga_path = match a.get("carga") {
                Some(J::Txt(p)) => p.clone(),
                Some(j @ J::Obj(_)) => {
                    let f = tmp.path().join("workload.json");
                    std::fs::write(&f, j.to_string())?;
                    f.display().to_string()
                }
                _ => return Err(Error::other("carga debe ser una ruta de fichero o un objeto JSON osir_workload 1")),
            };
            let explicar = bool_opt("explicar", a.txt("salida").is_none());
            let mut args = vec!["optimize".to_string(), format!("--workload={carga_path}")];
            let recetas = a.lista("recetas");
            if !recetas.is_empty() { args.push(format!("--recipes={}", recetas.join(","))); }
            if let Some(o) = a.txt("objetivo") { args.push(format!("--objective={o}")); }
            if let Some(m) = a.txt("memoria") { args.push(format!("--memory={m}")); }
            if let Some(p) = a.txt("presupuesto") { args.push(format!("--budget={p}")); }
            if let Some(h) = a.num("hilos") { args.push(format!("--threads={}", h as u32)); }
            if let Some(d) = a.txt("destino") { args.push(format!("--target={d}")); }
            if let Some(e) = a.txt("espacio_grafos") { args.push(format!("--graph-space={e}")); }
            let solo = a.lista("solo");
            if !solo.is_empty() { args.push(format!("--only={}", solo.join(","))); }
            if explicar {
                args.push("--explain".into());
            } else if let Some(out) = a.txt("salida") {
                args.push("-o".into());
                args.push(out.into());
            }
            args.push(a.txt("programa").unwrap_or("").into());
            let (out, err, cod) = analisis::ejecuta_osirc(None, &args, Some(&dir))?;
            if cod != 0 {
                return Err(Error::other(format!("osirc optimize falló ({cod}):\n{err}{out}")));
            }
            let txt = if out.is_empty() { err.clone() } else if err.is_empty() { out.clone() } else { format!("{out}\n{err}") };
            Ok((txt, obj! {"ok": true, "explicar": explicar, "salida": out, "errores": err, "perfil": a.txt("salida")}))
        }
        "osir_diff" => {
            if let (Some(sa), Some(sb)) = (a.txt("sesion_a"), a.txt("sesion_b")) {
                let s1 = Sesion::abrir(sa)?;
                let s2 = Sesion::abrir(sb)?;
                let v1 = mirada(&s1, b, &opciones, None)?;
                let v2 = mirada(&s2, b, &opciones, None)?;
                return Ok(analisis::diff_sesiones(&s1.id, &v1, &s2.id, &v2, opciones.lineas));
            }
            if let Some(ca) = a.txt("compilador_a") {
                let cb_own = std::env::current_exe()?.display().to_string();
                let cb = a.txt("compilador_b").unwrap_or(&cb_own);
                let progs = a.lista("programas");
                if progs.is_empty() {
                    return Err(Error::other("con compilador_a hace falta «programas» (lista de .osir)"));
                }
                return analisis::diff_compiladores(
                    ca,
                    cb,
                    &progs,
                    a.txt("tipo").unwrap_or("llvm"),
                    a.txt("funcion"),
                    a.num("hilos").map(|n| n as u32),
                    a.txt("destino"),
                    &a.lista("opciones"),
                );
            }
            Err(Error::other("indica sesion_a y sesion_b (diff de sesiones), o compilador_a y programas (diff de compiladores)"))
        }
        "osir_verifica_numerica" => {
            let dir = carpeta_dir()?;
            let prog = absoluta(a.txt("programa").unwrap_or(""))?;
            let alt = fichero("alternativa")?;
            let recetas = a.lista("recetas");
            let recetas_str = (!recetas.is_empty()).then(|| recetas.join(","));
            analisis::verifica_numerica(
                &prog,
                alt.as_deref(),
                a.txt("funcion"),
                a.txt("argumentos_funcion"),
                &a.lista("argumentos"),
                a.txt("salida_slice"),
                a.txt("tipo_dato").unwrap_or("u8"),
                &a.lista("opciones"),
                recetas_str.as_deref(),
                &dir,
            )
        }
        _ => {
            // osir_compara (único o matriz multi-variante / multi-entrada).
            let dir = carpeta_dir()?;
            compila_previo(a.txt("compilar"), &dir)?;
            let mut opts = a.lista("opciones");
            let modulos = modulos_y_recetas(&mut opts, &a.lista("fuentes"))?;
            // Una sesión ya sabe con qué se compiló; y de la alternativa de una función basta con ella.
            let suelta = a.txt("funcion").is_some();
            let entero = |p: &str| if suelta { Ok(p.to_string()) } else { con_modulos(p, &modulos) };
            let actual = a.txt("actual").unwrap_or("");
            let actual = &if std::path::Path::new(actual).exists() { con_modulos(actual, &modulos)? } else { actual.to_string() };
            let mut alts = a.lista("alternativas");
            if !alts.is_empty() {
                alts.extend(a.txt("alternativa").map(str::to_string));
            }
            let entradas_raw = match a.get("entradas") {
                Some(J::Lista(v)) if !v.is_empty() => v.clone(),
                _ => vec![],
            };
            if alts.is_empty() && entradas_raw.is_empty() {
                let mut c = pedido(actual, a.lista("argumentos"), opts)?;
                c.con = a.txt("alternativa").map(|p| absoluta(entero(p)?)).transpose()?;
                c.funcion = a.txt("funcion").map(str::to_string);
                c.salidas = a.lista("salidas");
                if let Some(e) = fichero("entrada")? {
                    c.orden.entrada = Some(e);
                }
                c.orden.carpeta = dir;
                c.rondas = a.num("rondas").map_or(15, |n| n as usize).max(1);
                c.tope = segundos("max_segundos", 30.0);
                let i = comparar::comparar(&c)?;
                return Ok((i.texto().to_string(), i.json().clone()));
            }
            let lista_alts: Vec<String> = if alts.is_empty() {
                vec![a.txt("alternativa").ok_or_else(|| Error::other("falta alternativa o alternativas"))?.to_string()]
            } else {
                alts
            };
            let lista_entradas: Vec<(String, Vec<String>, Option<PathBuf>)> = if entradas_raw.is_empty() {
                vec![("unica".into(), a.lista("argumentos"), fichero("entrada")?)]
            } else {
                entradas_raw
                    .iter()
                    .enumerate()
                    .map(|(idx, item)| match item {
                        J::Lista(v) => Ok((format!("entrada_{}", idx + 1), v.iter().filter_map(|x| match x { J::Txt(s) => Some(s.clone()), J::Num(n) => Some(n.to_string()), _ => None }).collect(), fichero("entrada")?)),
                        J::Obj(_) => {
                            let nm = item.txt("nombre").map(str::to_string).unwrap_or_else(|| format!("entrada_{}", idx + 1));
                            let ent = item.txt("entrada").map(absoluta).transpose()?.or(fichero("entrada")?);
                            Ok((nm, item.lista("argumentos"), ent))
                        }
                        J::Txt(s) => Ok((s.clone(), vec![s.clone()], fichero("entrada")?)),
                        _ => Err(Error::other("cada elemento de entradas debe ser un array de argumentos o un objeto {nombre, argumentos, entrada}")),
                    })
                    .collect::<Result<_>>()?
            };
            let mut tabla = String::from("MATRIZ DE COMPARACIÓN\n");
            let mut filas_j = vec![];
            for (enom, eargs, ein) in &lista_entradas {
                for alt in &lista_alts {
                    // Una que no se pueda medir no deja sin medir las demás.
                    let mide = || {
                        let mut c = pedido(actual, eargs.clone(), opts.clone())?;
                        c.con = Some(absoluta(entero(alt)?)?);
                        c.funcion = a.txt("funcion").map(str::to_string);
                        c.salidas = a.lista("salidas");
                        c.orden.entrada = ein.clone();
                        c.orden.carpeta = dir.clone();
                        c.rondas = a.num("rondas").map_or(15, |n| n as usize).max(1);
                        c.tope = segundos("max_segundos", 30.0);
                        comparar::comparar(&c)
                    };
                    match mide() {
                        Ok(i) => {
                            let j = i.json();
                            let ver = j.txt("veredicto").unwrap_or("?");
                            let veces = j.num("tarda_veces").unwrap_or(1.0);
                            let _ = writeln!(tabla, "  [{enom}] {alt}: {ver} ({veces:.3}x)");
                            filas_j.push(obj! {"entrada": enom.clone(), "alternativa": alt.clone(), "resultado": j.clone()});
                        }
                        Err(e) => {
                            let _ = writeln!(tabla, "  [{enom}] {alt}: ERROR {e}");
                            filas_j.push(obj! {"entrada": enom.clone(), "alternativa": alt.clone(), "error": e.to_string()});
                        }
                    }
                }
            }
            Ok((tabla, obj! {"matriz": J::Lista(filas_j)}))
        }
    }
}

#[derive(Default)]
struct Servidor {
    binarios: Binarios,
    remotos: Remotos,
}

impl Servidor {
    /// Aquí o en el equipo que se pida (o en varios equipos a la vez con `equipos` en `osir_compara`).
    fn usa(&mut self, nombre: &str, a: &J) -> Result<J> {
        let sale = |(texto, datos): (String, J)| obj! {"content": vec![obj! {"type": "text", "text": texto}], "structuredContent": datos, "isError": false};
        // Comparación multi-equipo: ejecuta `osir_compara` en cada equipo y junta las tablas.
        if nombre == "osir_compara"
            && let Some(J::Lista(eqs)) = a.get("equipos")
            && !eqs.is_empty()
        {
            let h = busca(nombre)?;
            revisa(h, a)?;
            let sin_eqs = match a {
                J::Obj(v) => J::Obj(v.iter().filter(|(k, _)| k != "equipos" && k != "equipo").cloned().collect()),
                j => j.clone(),
            };
            let mut tabla = String::from("COMPARACIÓN MULTI-EQUIPO\n");
            let mut por_equipo = vec![];
            for eq in eqs {
                let ord = match eq {
                    J::Txt(s) => s.as_str(),
                    _ => "",
                };
                let etiqueta = if ord.trim().is_empty() { "local" } else { ord };
                let res = if ord.trim().is_empty() {
                    llama(nombre, &sin_eqs, &mut self.binarios).map(sale)
                } else {
                    self.remotos.usa(ord, nombre, &sin_eqs)
                };
                match res {
                    Ok(r) => {
                        let txt = r.get("content").and_then(|c| match c { J::Lista(v) => v.first()?.txt("text"), _ => None }).unwrap_or("");
                        let _ = writeln!(tabla, "\n=== {etiqueta} ===\n{txt}");
                        por_equipo.push(obj! {"equipo": etiqueta, "resultado": r.get("structuredContent").cloned().unwrap_or(J::Nada)});
                    }
                    Err(e) => {
                        let _ = writeln!(tabla, "\n=== {etiqueta} ===\nERROR: {e}");
                        por_equipo.push(obj! {"equipo": etiqueta, "error": e.to_string()});
                    }
                }
            }
            return Ok(sale((tabla, obj! {"equipos": J::Lista(por_equipo)})));
        }
        let Some(equipo) = a.txt("equipo").filter(|e| !e.trim().is_empty()) else {
            return llama(nombre, a, &mut self.binarios).map(sale);
        };
        let h = busca(nombre)?;
        revisa(h, a)?;
        if nombre == "osir_envia" {
            return self.remotos.envia(equipo, &a.lista("ficheros"), a.txt("a")).map(sale);
        }
        self.remotos.usa(equipo, nombre, a)
    }
}

/// La respuesta a un mensaje, si la lleva.
fn responde(linea: &str, s: &mut Servidor) -> Option<J> {
    let error = |id: J, codigo: i32, m: String| Some(J::Obj(vec![("jsonrpc".into(), "2.0".into()), ("id".into(), id), ("error".into(), obj! {"code": codigo, "message": m})]));
    let m = match J::leer(linea) {
        Ok(m @ J::Obj(_)) => m,
        Ok(_) => return error(J::Nada, -32600, "se espera un objeto por línea".into()),
        Err(e) => return error(J::Nada, -32700, e),
    };
    // Sin `id` es un aviso: no se contesta.
    let id = m.get("id")?.clone();
    let vacio = J::Obj(vec![]);
    let params = m.get("params").unwrap_or(&vacio);
    let sale = match m.txt("method").unwrap_or("") {
        "initialize" => {
            let pide = params.txt("protocolVersion").unwrap_or("");
            obj! {
                "protocolVersion": *PROTOCOLOS.iter().find(|p| **p == pide).unwrap_or(&PROTOCOLOS[0]),
                "capabilities": obj! {"tools": J::Obj(vec![])},
                "serverInfo": obj! {"name": "osirc", "version": env!("CARGO_PKG_VERSION")},
                "instructions": GUIA,
            }
        }
        "ping" => J::Obj(vec![]),
        "tools/list" => obj! {"tools": lista()},
        "tools/call" => {
            let a = params.get("arguments").unwrap_or(&vacio);
            match s.usa(params.txt("name").unwrap_or(""), a) {
                Ok(sale) => sale,
                Err(e) => obj! {"content": vec![obj! {"type": "text", "text": e.to_string()}], "isError": true},
            }
        }
        remoto::RECIBE => match remoto::recibe(params) {
            Ok(j) => j,
            Err(e) => return error(id, -32000, e.to_string()),
        },
        otro => return error(id, -32601, format!("no se conoce «{otro}»")),
    };
    Some(J::Obj(vec![("jsonrpc".into(), "2.0".into()), ("id".into(), id), ("result".into(), sale)]))
}

pub fn servir() -> Result<()> {
    let mut s = Servidor::default();
    let mut salida = std::io::stdout();
    for linea in std::io::stdin().lock().lines() {
        let linea = linea?;
        if linea.trim().is_empty() {
            continue;
        }
        // Lo primero que llega es el saludo, con el nombre de quien se conecta.
        if sesion::cliente().is_none() {
            let nombre = J::leer(&linea).ok().and_then(|m| Some(m.get("params")?.get("clientInfo")?.txt("name")?.to_string()));
            sesion::conecta(&nombre.unwrap_or_default());
        }
        if let Some(r) = responde(&linea, &mut s) {
            writeln!(salida, "{r}")?;
            salida.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod pruebas {
    use super::*;

    fn pide(m: &str) -> Option<J> {
        responde(m, &mut Servidor::default())
    }

    #[test]
    fn el_corte_no_parte_una_letra() {
        assert_eq!((corta("añb", 2), corta("añb", 3), corta("añb", 9)), ("a", "añ", "añb"));
    }

    #[test]
    fn el_saludo_y_la_lista() {
        let r = pide(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#).unwrap();
        assert_eq!(r.get("result").unwrap().txt("protocolVersion"), Some("2025-03-26"));
        assert_eq!(r.num("id"), Some(1.0));
        assert!(pide(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        let r = pide(r#"{"jsonrpc":"2.0","id":"x","method":"tools/list"}"#).unwrap().to_string();
        assert!(HERRAMIENTAS.iter().all(|h| r.contains(h.0)), "{r}");
    }

    #[test]
    fn lo_que_esta_mal_se_dice() {
        let mal = |m: &str| pide(m).unwrap().get("error").unwrap().num("code").unwrap();
        assert_eq!(mal("no"), -32700.0);
        assert_eq!(mal("[]"), -32600.0);
        assert_eq!(mal(r#"{"id":1,"method":"nada"}"#), -32601.0);
        for (a, dice) in [
            ("{}", "falta «programa»"),
            (r#"{"programa":1}"#, "no es del tipo"),
            (r#"{"programa":"x","otra":1}"#, "no tiene «otra»"),
            (r#"{"programa":"/no/existe"}"#, "no existe"),
        ] {
            let r = pide(&format!(r#"{{"id":1,"method":"tools/call","params":{{"name":"osir_observa","arguments":{a}}}}}"#)).unwrap().to_string();
            assert!(r.contains(dice) && r.contains(r#""isError":true"#), "{r}");
        }
    }
}
