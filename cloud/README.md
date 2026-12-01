# Entrenamiento LSP en Google Colab

Entrenamiento: **`SenaViva_LSP_Colab_V2.ipynb`** (ejecutado; resultados en `docs/RESULTADOS.md`).
Opcional: `SenaViva_Referencias_Colab.ipynb` crea animaciones de consulta desde los puntos en Drive.

1. https://colab.research.google.com → **Archivo → Subir notebook**.
2. **Entorno de ejecución → Cambiar tipo de entorno → GPU T4**.
3. **Ejecutar todo** y aceptar el permiso de Google Drive.
4. Se descarga `senaviva_lsp_v2.zip` (copia en `Mi unidad/SenaViva_LSP_V2`).
5. Instalar:

```powershell
.\.venv\Scripts\python.exe herramientas\importar_modelo.py "$HOME\Downloads\senaviva_lsp_v2.zip"
```

**Desconexiones:** *Ejecutar todo* otra vez. Quedan en Drive los puntos de manos (por video) y cada
entrenamiento terminado; los videos no se guardan y solo se descargan si faltan puntos.

| Paso | Archivo (incrustado en el cuaderno) |
|---|---|
| Descarga PUCP-DGI156 y Aprendo en Casa (CC0 1.0), verifica MD5 | `descargar.py` |
| Corta cada seña según subtítulos y extrae puntos de manos | `extraer.py` |
| Compara modelos y vocabularios, evalúa, exporta ONNX | `mejorar.py` |

Tras editar esos scripts: `herramientas/crear_cuaderno.py`.

## Protocolo
- Videos completos de prueba apartados antes de elegir modelo y vocabulario. No garantiza
  personas distintas ni equivale a usuarios nuevos ante una webcam.
- Las cifras de validación son optimistas (sirven para elegir); la referencia es la prueba final.
- Se excluyen de antemano señalamientos y señas apoyadas en el rostro.
- Se instala solo con ≥ 65 % en validación y en prueba; objetivo deseable 85 %.

## Por qué sin CTC
CTC requiere muchas frases continuas anotadas con vocabulario repetido. Aquí hay unas 5 800 señas
rotuladas en unas 1 300 glosas y solo 83 con 15 o más ejemplos. Se separa cada seña por movimiento
y se clasifica con una red temporal pequeña con clase de rechazo.

## Alternativas descartadas
- **Kaggle:** los cuadernos no tienen Internet sin verificar la cuenta.
- **LSP-PUCP 305** (CC BY-NC 4.0): el servidor respondió error 503 a mitad del archivo (30-11-2026).
- **SIGNO-PERU-ISO**: no es de acceso público.
