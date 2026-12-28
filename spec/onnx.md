# Importar un modelo ONNX

`osirc import-model` traduce un grafo ONNX a un módulo OSIR que se puede leer, compilar y llamar desde C, Python, Java o Rust. No necesita ONNX Runtime ni Python.

```sh
osirc import-model --shapes=auto --contract=reassoc --weights=model.safetensors model.onnx -o model.osir
osirc build-lib model.osir -o libmodel.so
```

En macOS la biblioteca es `libmodel.dylib`. El fichero `model.osir` empieza con un comentario que dice qué entradas, salidas y pesos espera la función
`onnx_forward`, en qué orden y con qué forma. `build-lib` escribe además `libmodel.h` con su declaración en C.

## Opciones

| Opción | Qué hace |
|---|---|
| `--shapes=auto` | Fija las formas que trae el fichero. |
| `--shapes=x:1x3x224x224,lote:1` | Da la forma de una entrada o el tamaño de una dimensión con nombre. |
| `--contract=ieee754` | Es el valor por defecto. Suma en orden, y por eso los productos y las convoluciones tardan mucho más. |
| `--contract=reassoc` | Permite reordenar las sumas, como hacen los ejecutores de ONNX habituales. |
| `--weights=FICHERO` | Guarda en Safetensors los pesos que quedan como parámetros, con los nombres del comentario. Los pequeños van dentro del programa. |

Sin `--shapes`, un grafo sencillo se importa con las dimensiones abiertas y los demás piden que se fijen.

## Llamarlo desde Python

Con un grafo de una entrada `x` de 2 × 4 y una salida `y` de 2 × 3, con sus pesos dentro del programa:

```python
import ctypes
import numpy as np

x = np.array([[1, 2, 3, 4], [-1, 0, 1, 0.5]], np.float32)
y = np.zeros((2, 3), np.float32)
lib = ctypes.CDLL("./libmodel.so")
arg = lambda a: (a.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(a.size))
lib.onnx_forward(*arg(x), *arg(y))
print(y)
```

Los pesos que quedan como parámetros se pasan igual, después de las salidas y en el orden del comentario. Algunos se guardan ya reordenados en paneles:
hay que usar los del fichero de `--weights` y no los del ONNX.

## Qué admite

Admite 208 de las 209 operaciones vigentes de `ai.onnx` (opset 30). Falta `ImageDecoder`. Si un modelo usa algo que no se conoce, la importación acaba con un
error que lo nombra y no escribe ningún programa.

- **Formas.** Se fijan al importar. Si una salida cambia de tamaño al ejecutar, como en `NonZero` o `Unique`, se reserva el máximo y `n_salidas` dice cuánto vale.
- **Pesos.** Tienen que ir dentro del `.onnx`. `import-model` no lee los que se guardan en otro fichero (`external_data`).
- **Textos.** Tienen que conocerse al importar.
- **Números complejos.** No se admiten.
- **`DequantizePacked`.** No lee `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `nvfp4`, `q1_0` ni `q2_0`.
- **`Resize`.** Con `align_corners` al reducir da otro resultado en dos casos oficiales. `roi` tiene que ser constante.
- **`MelWeightMatrix`.** Sus parámetros tienen que ser constantes.
- **Otros dominios.** `ai.onnx.ml`, las operaciones de entrenamiento y `com.microsoft` no están.

## Modelos de lenguaje

Para un Qwen3.5 en ONNX usa `osir-llm`, que tiene su propio lector ([guía](../engine/README.md)). Toma los pesos del ONNX y no ejecuta el grafo. Tiene que estar en
4 bits por bloques de 32 (`MatMulNBits`), con `config.json` y `tokenizer.json` al lado o en la carpeta de encima.
