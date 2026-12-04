# Bibliotecas comunitarias

Para añadir un paquete, sigue [CONTRIBUTING.md](../CONTRIBUTING.md).

| Archivo | Señas | Estado | Licencia |
|---|---|---|---|
| `Para_exponer.svp` | 10 gestos sencillos para presentar un proyecto (se añaden solos la primera vez) | personalizada, no es LSP | CC0 1.0 |
| `Vida_diaria.svp` | Las mismas posturas con palabras cotidianas (viene apagada) | personalizada, no es LSP | CC0 1.0 |

## Formato `.svp` (versión 1)
ZIP con `manifest.json` y `samples/00000.npy…` (float32 `[cuadros, 2, 21, 3]`, sin pickle).
El manifiesto incluye identificador, nombre, versión de formato, versión mínima de la aplicación,
idioma y lengua, vocabulario (tipo, categoría, origen), configuración de entrada, procedencia,
licencia, estado de verificación y métricas propias disponibles.

Límites al importar: 25 MB (60 MB descomprimido), 200 señas, 40 ejemplos por seña, 300 cuadros.
Se rechaza cualquier otro archivo dentro del ZIP.

Los ejemplos exportados por la aplicación se centran y escalan; no conservan la posición original.
