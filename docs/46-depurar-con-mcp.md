# Conectar un agente al compilador

Instala [osirc](../README.es.md#primer-programa) y comprueba que el cliente tenga el ejecutable en su PATH. Si usas una aplicación gráfica, puedes indicar la ruta absoluta de `osirc` como comando. La comunicación se realiza por entrada y salida estándar.

```json
{"mcpServers":{"osir":{"command":"osirc","args":["mcp"]}}}
```

Combina esta entrada con la configuración de tu cliente. Abre el repositorio como directorio de trabajo y pide al agente que muestre el plan de `examples/demand.osir` y explique las operaciones que se fusionan.

El servidor puede compilar y ejecutar programas, leer archivos y comunicarse con otros equipos. Úsalo en un entorno de confianza con los permisos mínimos necesarios. Revisa las órdenes antes de autorizarlas.

Consulta [las herramientas, sus argumentos y ejemplos](../spec/observe.md) o descarga la [configuración mínima](../.mcp.example.json).
