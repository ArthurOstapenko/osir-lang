# Certificados de contratos y alternativas

El verificador reconstruye dos clases de prueba sobre el programa tipado.
La cadena va en el propio módulo. Se compara completa, en ASCII, con enteros
decimales sin ceros iniciales ni espacios. Se rechazan prefijos de confianza
como `verified:`, versiones desconocidas, datos sobrantes y certificados de
más de 512 bytes. Cada comprobación tiene límites fijos. No se leen ficheros
ni se invoca un solver externo.

## Predicados de orden

`contract<proven>` exige `cert = "order1:tipo:dominio:traza"`. La prueba
demuestra el predicado para toda entrada válida. El verificador también
comprueba la pureza, la firma y los efectos de ambas ramas. Un fallo del
certificado produce E503. Un `claim` trivial promovido por el verificador
lleva su prueba para permitir otra verificación. Los demás `claim` conservan
la guarda y el fallback.

Se admiten hasta 64 comparaciones y conectivos en total. Los operandos deben
ser la misma pareja de variables o literales en todo el predicado, con posible
inversión. Los tipos son `u8`, `u16`, `u32` y `u64` con `wrap`, y `bool`
para igualdad y desigualdad. No se aceptan flotantes, lecturas ni `forall`.

Los tres bits de cada máscara representan menor (1), igual (2) y mayor (4)
respecto a la primera pareja. El dominio se obtiene de los tipos y los
operandos. Dos variables arbitrarias admiten 7, un valor comparado consigo
mismo admite 2 y un entero sin signo comparado con cero admite 6. Para dos
literales se calcula el orden concreto. La traza enumera en postorden las
máscaras verdaderas de cada subexpresión. Al invertir la pareja se permutan
1 y 4. La negación complementa los tres bits, la conjunción los intersecta y
la disyunción los une. El resultado debe cubrir todo el dominio.

Por ejemplo, `(x < y) | (x >= y)` sobre dos parámetros u64 se prueba con
`order1:u64:7:167`. La secuencia 1, 6, 7 describe ambos hijos y su unión.
Una traza correcta de una fórmula falsa también se rechaza.

## Equivalencia sobre vectores de bits

`smt_cert("affine1:tipo:ramas:b,a1,...,an")` certifica el fragmento afín
de aritmética modular sin cuantificadores. El testigo es la forma normal
común `b + a1*x1 + ... + an*xn` módulo 2 elevado al ancho. Se admiten entre
dos y ocho ramas, 64 nodos en total y ocho entradas escalares distintas,
ordenadas por primera aparición en el recorrido topológico de las ramas.
Todas deben devolver un único entero sin signo del mismo ancho con `wrap`.
Se conservan por separado las variables locales de cada rama.

El verificador calcula los coeficientes de cada nodo. Suma y resta operan
componente a componente. Multiplicar por un literal a la derecha escala el
vector. Desplazar a la izquierda por un literal menor que el ancho multiplica
por la potencia de dos correspondiente. Se reduce cada componente tras cada
operación, incluido el término constante. Solo se permiten estas operaciones
con `<wrap>` explícito, variables y literales del tipo indicado. Se comprueba
cada productor, incluso si su salida no se usa. Se rechazan sombras de
entradas, efectos, posibles trampas y operaciones fuera del fragmento.
Todas las ramas deben coincidir entre sí y con el testigo, incluso las que
`select` nunca elige. Un fallo produce E504.

Por ejemplo, `x * 65536` y `x << 16` se reducen a `affine1:u64:2:0,65536`.
El certificado es reutilizable para cualquier programa que demuestre esa
misma obligación. No autentica el origen del programa.

El [ejemplo ejecutable](../examples/certificates.osir) reúne ambas pruebas.

```sh
osirc verify examples/certificates.osir
osirc plan examples/certificates.osir
osirc emit-llvm examples/certificates.osir
```
