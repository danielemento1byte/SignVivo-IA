# Licencias y atribuciones

| Componente | Origen | Licencia / condición |
|---|---|---|
| Código `senaviva/asl/` (preprocesado, trayectorias, suavizado) | Nicolás Florentín | MIT (`senaviva/asl/LICENSE`) |
| Pesos `asl_cnn_model.onnx` | Nicolás Florentín | GPL-2.0 (`modelos/asl/LICENCIA.md`); la MIT no los cubre. Datos: ASL Alphabet (Akash Nagaraj, GPL-2.0), ASL Dataset (Ayush Thakur, CC0) y ASL Alphabet Test (Dan Rasband, CC0) |
| Lámina `asl-alphabet-reference.jpg` | Nicolás Florentín | GPL-2.0, publicada con su permiso |
| Filtro One Euro | Casiez, Roussel y Vogel, CHI 2012 | Técnica publicada |
| MediaPipe 0.10.21 | Google | Apache-2.0 |
| OpenCV 4.11 | OpenCV | Apache-2.0 |
| ONNX Runtime 1.32 | Microsoft | MIT |
| NumPy | NumPy | BSD-3 |
| Voz | System.Speech de Windows | Incluida en Windows |

Dependencias instaladas desde PyPI con las versiones de `requirements.txt`; no se redistribuyen.

## Modelo del corpus
`modelos/lsp/` se entrenó con PUCP-DGI156 (https://hdl.handle.net/20.500.12534/OJYYYS) y Aprendo
en Casa (https://hdl.handle.net/20.500.12534/HDOAGH), ambos CC0 1.0. LSP-PUCP 305 (CC BY-NC 4.0)
no se usó.

La lista de palabras para sugerencias (`senaviva/spelling.py`) es propia.

El código propio de SeñaViva AI se publica bajo licencia MIT (`LICENSE`), que no cubre el código heredado
de `senaviva/asl/` (MIT propia), los pesos y la lámina ASL (`modelos/asl/LICENCIA.md`, GPL-2.0), ni datos y
dependencias.
