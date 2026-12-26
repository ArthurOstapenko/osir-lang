# Entrenamiento distribuido

- [Aportar hardware a un ajuste LoRA P2P](P2P.md)
- [Entrenar una red nativa en OSIR](../../docs/51-entrenamiento-repartido.md)

## Ajuste LoRA por documento


[`transformer.py`](transformer.py) requiere Python con PyTorch, Transformers, Tokenizers, Safetensors y NumPy.
Solo lee modelos locales Llama y Qwen2 con atención completa, `config.json`, `tokenizer.json` y
`model.safetensors` o su índice de fragmentos.
La base se abre en lectura y el adaptador PEFT se publica en una carpeta nueva. Para usarlo
hay que cargarlo explícitamente. Ninguna de estas opciones se activa al ejecutar un LLM.

```sh
D=examples/entrena/colores
M="$HOME/modelos/smollm2-135m"
mkdir -p build/entrena
torchrun --standalone --nproc-per-node=2 examples/entrena/transformer.py "$M" "$D/ajuste.jsonl" \
  --validacion "$D/validacion.jsonl" --prueba "$D/prueba.jsonl" --controles "$D/controles.jsonl" \
  --capas 12 28 --rango 4 --proyecciones q_proj v_proj down_proj \
  --pasos 3 --microlote 2 --acumular 2 --salida build/entrena/interno
```

Cada línea tiene `texto` y `respuesta` como cadenas. Los controles solo requieren `texto`.
El campo opcional `documento` agrupa fragmentos de una misma fuente. No se permite repetir ese
identificador ni el mismo texto tokenizado entre conjuntos. Mantén juntos los fragmentos de
un documento. Se indexan desplazamientos y huellas al principio, se baraja por época y semilla y
se vuelven a leer las filas necesarias en cada paso. No hay truncamiento. Texto y respuesta se
tokenizan por separado sin añadir tokens especiales. Incluye los espacios y delimitadores deseados.

El lote global es `microlote × acumular` ejemplos, independientemente del número de procesos.
La cola de una época puede ser menor. La pérdida se divide por los tokens de respuesta reales
de todo el lote. `--clip` usa la norma global antes de AdamW. Se selecciona por pérdida de
validación, descartando los pasos que alteran el primer token de algún control. Si ninguno
cumple, no se exporta. La prueba final no interviene en la selección. El ejemplo de colores
solo sirve para comprobar el recorrido.

- **Por datos** cada puesto carga la base, procesa parte del lote y reduce los gradientes de cada factor hacia el dueño de su estado de Adam. Después se difunde el factor actualizado.
- **Por capas** añade `--por-capas` para dividir los bloques contiguos entre puestos. La primera etapa carga las entradas y la última carga la norma y la proyección de salida. Si se comparten los pesos de entrada y salida se necesitan en ambos extremos. Cada puesto necesita acceso al directorio completo y lo recorre para verificar su huella. Solo mantiene sus capas. Los microlotes avanzan y retroceden uno a uno por Gloo, sin solapar etapas. Esta opción busca reducir la memoria por máquina.
- **Dispositivos** usa `--dispositivos cpu,mps` o una lista como `cuda:0,cuda:1` en orden global. Un único `cuda` usa la posición local. Los intercambios pasan por CPU. Diferentes dispositivos o agrupaciones de lotes pueden cambiar el redondeo.
- **Búsqueda** con `--tasa .0003 .0001 --semilla 47 48` se reparten cuatro ensayos entre los puestos, con un modelo cargado por proceso y factores y Adam nuevos por ensayo. Gana la menor pérdida admisible, con desempate por orden de entrada. Solo el ganador evalúa la prueba y publica el adaptador. Esta modalidad requiere una réplica por proceso y prescinde de checkpoints.
- **Recuperación** en ambos controladores usa `--checkpoint build/entrena/estado.npz --guardar-cada 10 --recuperar`. Añade `--max-restarts=2` a `torchrun` para relanzar el grupo tras una caída. El checkpoint y la salida deben estar en almacenamiento compartido con reemplazo atómico. Sin archivo previo se empieza de cero. Para una pausa programada añade `--hasta N` y quítalo al continuar. Puede cambiar el número de puestos si el reparto sigue siendo válido. Usa rutas distintas para cada entrenamiento.



## Reducir relleno y sincronizaciones en los adaptadores internos

El lector de [datos](datos.py) detecta documentos compartidos y contextos de predicción
repetidos entre particiones, incluidos los que se forman al añadir tokens de la respuesta.
Por ejemplo, entrenar la respuesta ` claro →` tras `Rojo` puede enseñar justo el token que
se evalúa al completar `Rojo claro`. El lector indexa las particiones reservadas antes de
comprobar el ajuste. Los documentos de una misma fuente deben seguir juntos.

En `transformer.py`, empieza con un lote global fijo y cambia una política cada vez.
Las opciones siguientes afectan solo al entrenamiento. La agrupación y el dispositivo
pueden cambiar los redondeos. Conserva una referencia con la misma semilla y comprueba
la validación antes de adoptar una configuración.

```sh
mkdir -p build/entrena
D=examples/entrena/colores
M="$HOME/modelos/smollm2-135m"
torchrun --standalone --nproc-per-node=2 examples/entrena/transformer.py "$M" "$D/ajuste.jsonl" \
  --validacion "$D/validacion.jsonl" --prueba "$D/prueba.jsonl" --capas 12 28 \
  --pasos 6 --microlote 2 --acumular 2 --agrupar --tokens 512 --calibrar \
  --agrupar-factores --equilibrar --telemetria --checkpoint build/entrena/plan.json \
  --fragmentar --guardar-cada 2 --salida build/entrena/plan
```

| Opción | Uso y límites |
|---|---|
| `--agrupar` | Ordena por longitud dentro del mismo paso. Conserva los índices, la cola y la normalización por tokens de respuesta. |
| `--tokens 1024` | Objetivo de posiciones con relleno por microlote. Una muestra más larga se procesa sola, sin recortarla. |
| `--limites 1024 2048` | Topes estrictos de posiciones por puesto. En etapas se respeta el menor. Si la secuencia completa no cabe se rechaza. |
| `--atencion-mib 256` | Limita el tamaño teórico de una matriz densa f32 de atención con todas sus cabezas, incluso al usar SDPA. No representa la memoria total de un paso. |
| `--calibrar` | En paralelo por datos, mide dos longitudes tras calentar y estima el coste lineal y cuadrático por dispositivo. Incluye agrupación. La medición es de pasada hacia delante. Una reanudación con los mismos puestos reutiliza los costes guardados. |
| `--capacidades 2 1` | Alternativa manual a la calibración. Da más trabajo al primer puesto. Con `--por-capas` pondera la división contigua de los bloques. |
| `--agrupar-factores` | En paralelo por datos, reutiliza un buffer CPU por propietario. Una reducción de gradientes y una difusión de parámetros por propietario con factores. |
| `--equilibrar` | Asigna los factores mayores primero al puesto con menos parámetros de Adam. Puede cambiar la suma de la norma. |
| `--cache-individual` | Calcula la parte congelada por ejemplo sin relleno. Reutiliza entradas aunque cambien sus compañeros de lote. Limita la caché con `--cache-mib`. Con pocas repeticiones puede perder tiempo. |
| `--sdpa` | Pide atención causal SDPA a Transformers. El núcleo disponible depende de PyTorch y el dispositivo. Puede variar el resultado numérico. |
| `--recomputar` | Vuelve a ejecutar bloques a partir de la primera adaptación durante la pasada inversa para reducir activaciones retenidas. |
| `--por-capas --en-vuelo 2` | Adelanta hasta dos microlotes por etapa antes de retropropagar en el mismo orden. Permite trabajo simultáneo en etapas contiguas y aumenta las activaciones vivas. El valor predeterminado es uno. |

`--telemetria` registra por puesto la preparación, capas, tamaño local de Adam, lectura,
pasadas, actualización, evaluación, guardado, aciertos de caché, posiciones, colectivas
del paso, máximo de memoria residente y, con GPU, memoria de dispositivo. Los tiempos de
comunicación están incluidos en las fases correspondientes. Los bytes son lógicos y no
incluyen cabeceras ni la propia telemetría. La cifra de objetivos por segundo usa el
máximo de los tiempos de paso con evaluación y guardado. Las esperas de protección se
registran aparte. La medición añade una reunión de métricas al final de cada paso.

### Guardar y verificar por fragmentos

`--fragmentar` escribe un NPZ por propietario en una carpeta junto al checkpoint y
publica el manifiesto JSON por reemplazo atómico después de recibir las firmas. Todos los
puestos necesitan acceso al mismo almacenamiento. Un fallo puede dejar partes sin publicar.
Las generaciones anteriores se conservan. Archiva o retira las que ya no uses con el
entrenamiento parado, conservando el manifiesto y todas las partes que este referencia.
`--recuperar` reconoce tanto el NPZ anterior como el manifiesto, comprueba los fragmentos
y recupera las matrices del nuevo propietario. La exportación final sigue reuniendo solo
los factores elegidos.

`--modelo-compartido` requiere que todos los puestos lean **la misma base inmutable**.
Distribuye la comprobación en fragmentos de 64 MiB y combina las firmas en orden.
Mantén la misma opción al reanudar. Si cada equipo usa una copia independiente, conserva
la comprobación local predeterminada.
