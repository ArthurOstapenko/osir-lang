# Gramática estable de OSIR v1

**Cierre del 23 de diciembre de 2026.** La versión de lenguaje figura en
la cabecera de cada módulo, por ejemplo `module example.points v1`.
El cierre fija la sintaxis textual y las reglas de validez de los programas.
La versión de los paquetes de Rust, la ABI de cada destino y los formatos
de perfiles y cachés se gestionan por separado.

## Referencias

| Aspecto | Referencia |
|---|---|
| Declaraciones, expresiones, operaciones y opciones | [Gramática canónica](grammar.ebnf) |
| Tipos, regiones, efectos, llamadas y contratos | [Reglas de tipado](type-and-effect-rules.md) y [diagnósticos](verifier-invariants.md) |
| Enteros, IEEE 754 y licencias numéricas | [Semántica numérica](numeric-semantics.md) |
| Alternativas, pruebas y selección del autor | [Certificados](certificates.md) y [variantes](variant.md) |
| Tensores, grafos, transformaciones y calibración | [Tensores](tensor.md) y [recetas](recipes.md) |
| Cantidades, relaciones y expertos escalares | [Cantidades](quantities.md) |
| Archivos y ejecución por bloques | [E/S](io.md) |

La EBNF describe la estructura. El verificador determina la validez de los
nombres, tipos, capacidades, pruebas y combinaciones de opciones. Un programa
válido puede requerir un destino concreto. Por ejemplo, Metal rechaza
`f64` para preservar la precisión declarada.

## Reglas concretadas al cerrar v1

- Se puede asignar a un nombre SSA un campo de un parámetro, otro valor
  SSA o un registro leído mediante un índice. Se admiten campos anidados
  como `%x = points[%i].first.x`. Se mantienen los requisitos de lectura
  y las comprobaciones de índices.
- En predicados de contrato, `f32.is_finite<ieee754>(%x)` y
  `f32.is_finite(%x)` tienen la misma representación interna. Se aplica
  también a `is_nan` e `is_inf` para f16, f32 y f64. La impresión
  canónica omite la anotación. Los tests de clasificación son exactos.
- Las opciones de una política de flujo aparecen una vez en cualquier
  orden. Hay una forma secuencial, seis órdenes para la escritura
  solapada y veinticuatro para la lectura y escritura solapadas.
- En una llamada se demuestran la disjunción, la inclusión de regiones y
  las relaciones de longitud exigidas por la función. Un programa que
  dependía de una precondición sin demostrar puede necesitar una cláusula
  adicional en el llamador. Por ejemplo, si el llamado requiere ocho
  elementos exactos, `len(x) >= 8` es insuficiente. Véanse
  [las reglas de llamadas](type-and-effect-rules.md#51-demostración-de-las-precondiciones).

## Parámetros de registro en CPU

Cada parámetro de tipo `record` pasado por valor se expande en una lista
de escalares, en el orden de declaración y recorriendo en profundidad
los registros anidados. En el ejemplo, `span_y(pair)` recibe cuatro
flotantes en la ABI nativa, correspondientes a `first.x`, `first.y`,
`second.x` y `second.y`. La cabecera C y los enlaces de Java y Rust usan
ese mismo orden si admiten los tipos de las hojas. Al llamar desde OSIR
se pasa el registro completo. Se mantiene la representación elegida por
el plan para los slices de registros. Esta regla se limita a parámetros
de funciones OSIR y no amplía los retornos de registros ni `foreign.call`.

## Comprobación

El [ejemplo ejecutable](../examples/grammar_v1.osir) reúne los cuatro casos.

```sh
cargo build --locked -p osirc
target/debug/osirc verify examples/grammar_v1.osir
target/debug/osirc parse examples/grammar_v1.osir
target/debug/osirc emit-llvm examples/grammar_v1.osir
cargo test --locked -p osirc --test grammar_v1 --test run
```

## Evolución

Se mantienen los programas v1 válidos y sus contratos observables. El
compilador puede mejorar diagnósticos, corregir aceptaciones incorrectas
y elegir otras implementaciones dentro de los permisos del autor. Las
propuestas que cambien la sintaxis o el significado se documentarán por
separado con su alcance y su compatibilidad antes de incorporarlas a
una nueva versión.
