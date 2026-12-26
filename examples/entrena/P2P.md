# Aportar hardware a un entrenamiento LoRA

Un equipo inicia el trabajo y entrena también. Otros equipos se conectan cuando están
disponibles. Cada uno puede escuchar y repartir parte de sus microlotes a más equipos.
El coordinador conserva AdamW, evalúa y publica el adaptador. La topología es un árbol
con un solo coordinador activo. Para tolerar su caída se puede preparar un relevo.

Usa esta versión con **participantes de confianza en una red privada o VPN** con rutas
directas entre vecinos. Quien solo aporta cálculo necesita conexión saliente. Cada padre
abre un puerto TCP explícito. No hay descubrimiento público, paso automático de NAT ni
defensa frente a gradientes manipulados que sean finitos. Un padre decide a quién admite
en su rama. El modelo y el corpus de ajuste completos deben caber en el almacenamiento
local de cada participante. Solo se carga el lote actual, pero cada equipo debe poder
ejecutar la base congelada. Comparte únicamente material que puedan conocer todos los
participantes, incluidos los factores y gradientes.

Se usa el entorno de [transformer.py](README.md), con Python 3.10+, PyTorch, Transformers,
Safetensors, tokenizers y NumPy. Para generar identidades hace falta `cryptography`.
Se requiere TLS 1.3 y el coordinador utiliza `fcntl.flock` en macOS o Linux. Los ejemplos
se ejecutan desde la raíz de la misma versión del repositorio. Usa las mismas versiones
del entorno, el mismo modelo local y el mismo JSONL de ajuste. Los directorios pueden
tener nombres distintos en cada ordenador.

## Prueba local sin descargar pesos

Desde la raíz del repositorio, en macOS o Linux con Python 3.12, ejecuta una vez por directorio de prueba. La instalación de dependencias necesita Internet. La simulación solo utiliza la CPU y conexiones locales.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r examples/entrena/requirements-p2p.txt
mkdir -p build
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 python -B benchmarks/entrena/banco_p2p.py build/pilot
```

La [prueba](../../benchmarks/entrena/banco_p2p.py) genera un modelo diminuto con pesos aleatorios y datos sintéticos. Fuerza la salida de un participante y la caída del coordinador, activa un relevo y compara los parámetros, la validación y la prueba final con la ejecución local de referencia. Busca `Estado recuperado, paso 6`. Para repetir, cambia `build/pilot` por una ruta nueva. La carpeta de la prueba contiene claves privadas y debe permanecer en tu equipo.

Esto comprueba la recuperación en un ordenador. Para evaluar el rendimiento entre hogares, empieza con dos equipos en una VPN, conserva el mismo lote global y compara tiempo por paso, tráfico y pérdida frente a una sola máquina. El piloto ajusta adaptadores sobre un modelo ya entrenado.

## Probarlo en dos terminales

Usa un directorio nuevo. En una sola máquina las dos terminales pueden leer las mismas
rutas. Ejecuta este bloque una vez para simular el intercambio de certificados.

```sh
python3 examples/entrena/p2p.py crear build/club/a
python3 examples/entrena/p2p.py crear build/club/b
cp build/club/b/publico.pem build/club/a/admitidos/b.pem
```

En equipos distintos, cada persona genera solo su identidad. Intercambiad únicamente
`publico.pem` y verificad su huella SHA-256 por otro canal. Para obtenerla del certificado
recibido usa `openssl x509 -in publico.pem -noout -fingerprint -sha256` y compara los
dígitos con los que imprimió `crear`. Nunca compartas `clave.pem`. En B guarda la copia
pública de A en la ruta indicada en `--conectar`. En A coloca la de B en `admitidos/`
con extensión `.pem`. Sustituye 127.0.0.1 en ambos comandos por la dirección privada de A.

En A, con una base SmolLM2 local compatible, inicia el trabajo.

```sh
python3 examples/entrena/p2p.py iniciar build/club/a --escuchar 127.0.0.1:39101 --esperar 1 -- \
  "$HOME/modelos/smollm2-135m" examples/entrena/colores/ajuste.jsonl \
  --capas 12 28 --pasos 10 --microlote 1 --acumular 5 --hilos 1 \
  --validacion examples/entrena/colores/validacion.jsonl \
  --checkpoint build/club/estado.npz --guardar-cada 1 --salida build/club/adaptador
```

En B aporta cálculo al trabajo de A.

```sh
python3 examples/entrena/p2p.py unir build/club/b --conectar 127.0.0.1:39101 build/club/a/publico.pem -- \
  "$HOME/modelos/smollm2-135m" examples/entrena/colores/ajuste.jsonl \
  --capas 12 28 --pasos 10 --microlote 1 --acumular 5 --hilos 1
```

- Las opciones de red van antes de `--`. Después van las de entrenamiento. Cambia en cada
  equipo `--dispositivos cpu`, `--dispositivos cuda:0` o `--dispositivos mps` y `--hilos`.
  Un proceso aporta un dispositivo. No se usa `torchrun`. No se reparten capas ni ensayos.
- La conexión compara las huellas del modelo, tokenizador, datos, formas de factores y
  opciones que determinan el gradiente y el lote. El colaborador no necesita validación,
  prueba, controles ni acceso al checkpoint. Cada participante reconstruye el lote a
  partir del número de paso. Solo circulan metadatos de trabajo, factores y gradientes
  f32, pérdidas y recuentos. La red no acepta instrucciones de shell ni objetos Python.
- Para admitir C sin reiniciar A, añade su certificado público a los admitidos de A y
  ejecuta `unir` en C. Para formar A → B → C, arranca B además con `--escuchar IP_B:39102`,
  admite C en B y en C usa `--conectar IP_B:39102 PUBLICO_B.pem`. Configura las rutas
  alternativas hacia arriba sin ciclos. Cada nodo mantiene un único enlace ascendente.
- Un participante puede salir con Ctrl+C. Retirar su certificado de `admitidos/` corta
  su conexión al planificar el siguiente paso de ese padre. Las tareas ya enviadas
  pueden completarse. Los certificados generados duran un año.
- `--esperar N` da tiempo a que lleguen N vecinos directos al arrancar. Por defecto
  se empieza de inmediato. `--plazo 120` limita en segundos la espera de altas inicial
  y cada petición de cálculo. Al vencer se continúa con los recursos disponibles.
  `--max-pares 8` limita las conexiones descendentes. Dimensiona el plazo del padre
  para incluir el tiempo de recuperación de los hijos.
- Con `--adaptar` el padre compara el coste previsto del cálculo propio y de subconjuntos
  de pares. Puede dejar ramas inactivas si su tiempo de ida y vuelta supera el ahorro.
  `--anticipar` permite retirar una respuesta que supere 2,5 veces la estimación de la
  banda, con un mínimo de 250 ms. La recuperación sigue aplicando una sola respuesta.
- `--comprimir` en ambos extremos habilita el envío opcional de factores y gradientes
  con zlib sin pérdida. La cabecera T sigue siendo el formato predeterminado. Z usa
  una longitud de cuatro bytes en orden de red antes de cada tensor. Cero indica datos
  crudos. Se limita la descompresión al tamaño de la forma acordada.
- `--planos` en ambos extremos usa la cabecera B y separa los bytes de los f32
  en cuatro planos antes de zlib. La longitud tiene el mismo formato que en Z.
  Los datos sin comprimir se envían en su disposición original. El receptor
  reconstruye los bits de los tensores comprimidos antes de comprobar que son finitos.
  B y Z son optativos. Una versión antigua no admite B.
- `--fusion-local N` combina microlotes contiguos de longitudes cercanas, hasta N posiciones.
  El valor cero conserva los microlotes originales. `--pasos-locales H` con H mayor que
  uno habilita SGD experimental y debe coincidir entre todos los participantes.
  Es incompatible con la fusión. Mantén el valor uno para conservar el algoritmo normal.
- Cada rama seleccionada conserva al menos un microlote. Si solo hay uno, ese paso se ejecuta en
  el coordinador. Aumenta `--acumular` al diseñar un lote con suficientes microlotes.
  Esto cambia el lote global. Con más pares que trabajo se turnan. Revisa los eventos
  JSON `alta`, `aporte`, `recalculo`, `reconexion` y `guardado`. Las bandas son intervalos
  de microlotes con el final excluido. El orden de suma y los redondeos pueden cambiar.
- Para priorizar la inferencia usa `--senal-inferencia RUTA --ocupacion 0` tras `--`
  en el equipo afectado. Un colaborador pausado puede agotar el plazo y perder su turno.
  La pausa conserva memoria. Para evitar competencia por recursos dedica hardware
  separado o detén el proceso colaborador.

## Qué pasa si se pierde un equipo

Al desconectarse una rama, exceder el plazo o devolver una respuesta incompleta, de otro
paso o no finita, su padre descarta la respuesta y calcula localmente la banda entera.
Antes de sumar se verifican identificador aleatorio, paso, intervalo, divisor, recuento de
tokens y finitud. AdamW se ejecuta una sola vez por paso en el coordinador. Un nodo
aislado vuelve a intentar sus destinos por turnos hasta `--reintentos 60` veces consecutivas.

**Recuperación manual.** Vuelve a ejecutar el comando de A añadiendo `--recuperar`
después de `--`. Los pasos posteriores al último guardado se repiten. Si no se llegó a
guardar nada vuelve a empezar desde cero sin esa opción. Para copiar también el estado
a otro disco usa `--replica RUTA.npz` antes de `--`. Se copia después de publicar cada
checkpoint local y se anuncia `guardado` tras ambos reemplazos. Si falla la escritura
se detiene el coordinador. Con `--recuperar` se usa la réplica cuando falta el primario.
Si el primario está dañado, conserva el archivo para diagnóstico y usa una ruta nueva.
Verifica la generación que se va a restaurar antes de reutilizar un primario antiguo.

**Relevo automático.** Prepara un volumen compartido entre A y su reserva D, independiente
de ambos. Debe soportar reemplazo atómico y exclusión mutua mediante `flock` entre
máquinas. Comprueba esas propiedades antes de habilitar el relevo. Ambos deben ver
exactamente el mismo archivo de bloqueo y directorio de salida. No uses carpetas
sincronizadas por copia. Para un trabajo nuevo usa estas variaciones del ejemplo.

1. Genera una identidad propia para D, admite B en D y entrega el certificado de D a B.
2. En A añade `--replica /compartido/club.npz` antes de `--` y usa
   `--salida /compartido/adaptador`. Mantén un checkpoint local.
3. En D lanza el mismo comando de A con su propia identidad, `--escuchar IP_D:39101`
   y `--relevo` antes de `--`. Usa un `--checkpoint` local **nuevo** en D. Conserva la
   misma réplica, salida, modelo, particiones y parámetros. D espera el primer guardado
   y la liberación del bloqueo. Si ya hay salida, termina sin repetir la exportación.
4. En B conserva el destino de A y añade `--conectar IP_D:39101 PUBLICO_D.pem` antes
   de `--`. Puedes repetir esta opción en cada participante directo.

Sin réplica también es posible compartir directamente `--checkpoint` entre A y D.
El relevo empieza a proteger el trabajo tras el primer guardado. No borres el archivo
`.lock` durante una sesión. El relevo necesita que se libere el bloqueo. Un proceso
colgado que lo conserva requiere intervención. No hay consenso distribuido ante una
partición del almacenamiento. Para una parada planificada detén primero la reserva.
