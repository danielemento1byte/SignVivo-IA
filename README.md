# SeñaViva AI 1.0

Plataforma abierta y local para Windows: señas hechas con las manos → texto y voz en español,
enseñanza de señas propias y bibliotecas compartibles. Funciona sin Internet una vez instalada.

![Pantalla de comunicación (manos sintéticas)](docs/captura_comunicar.png)

> Prototipo experimental de apoyo. **No es un traductor de Lengua de Señas Peruana (LSP)**, no
> reconoce frases continuas y no tiene precisión medida con usuarios reales ante una webcam.

## Instalar y abrir
1. Python 3.11 de 64 bits.
2. Doble clic en `INSTALAR.bat` (Internet solo esa vez).
3. Doble clic en `INICIAR.bat`. Problemas: `DIAGNOSTICO.bat`.

Manual imprimible: [docs/manual.html](docs/manual.html) (también desde *Guía visual*).

## Qué hace
| Sección | Contenido |
|---|---|
| Deletreo (inicial) | Alfabeto incluido A–Z (**ASL, estadounidense**) o letras propias; 3 candidatas, sugerencias y teclado |
| Comunicación | Reconoce tus señas y escribe y pronuncia el mensaje |
| Enseñar señas | 5–10 ejemplos, control de calidad, atípicos, conflictos y prueba con capturas nuevas |
| Biblioteca | **Incluido** (alfabeto y paquetes compartidos) · **Cotidianas** (28 expresiones para enseñar) · **Mis señas** (vista previa, exportar, importar `.svp`) |
| Configuración | Calibración, voz, confirmación, exigencia, ECO, manual |

![Biblioteca](docs/captura_cotidianas.png)

Lo dudoso no se escribe ni se pronuncia: se muestra «¿Quisiste decir…?» para confirmar.

## Reconocimiento: alcance honesto
- **Señas propias:** pocos ejemplos, vecinos próximos y DTW (solo NumPy). Dependen de quién grabó.
- **Modelo del corpus** (apagado por defecto): ADIVINA, CASA, CAMINAR, MUJER, MEJOR. En videos no
  usados para entrenar acertó 78,3 % (69 casos) al elegir **entre esas cinco**; responder siempre
  MUJER habría dado 60,9 %. Ante otros movimientos su precisión al aceptar fue 14 %. Por eso
  **siempre pide confirmación**.
- **Alfabeto peruano:** no incluido. No se halló un recurso verificable y redistribuible.
- **Vocabulario cotidiano:** como mensajes seleccionables; las señas deben enseñarse o importarse.
- El alfabeto incluido para deletrear es el estadounidense (ASL): **no es LSP**. Sin precisión medida.

Detalle: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Arquitectura
```
cámara → MediaPipe (21 puntos por mano) → engine.py ─► propuesta / mensaje ─► voz de Windows
 camera.py        tracking.py              ├ gestures.py + segmentation.py  (señas y letras propias)
                                           └ lsp_model.py (TCN en ONNX)     (sugerencias del corpus)
storage.py · learning.py · packages.py · spelling.py · ui.py + sections.py (Tkinter)
```

## Desarrollo
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

Entrenamiento en la nube: [cloud/README.md](cloud/README.md). Contribuir:
[CONTRIBUTING.md](CONTRIBUTING.md). Bibliotecas: [bibliotecas/README.md](bibliotecas/README.md).

## Licencias
- Código propio: [MIT](LICENSE) © 2026 Equipo SeñaViva AI.
- Código ASL heredado: MIT de Nicolás Florentín (`senaviva/asl/LICENSE`).
- Pesos y lámina del alfabeto ASL: **GPL-2.0**, con permiso de su autor
  ([detalle](modelos/asl/LICENCIA.md)).
- Modelo LSP: entrenado con corpus PUCP CC0 1.0.

Más información: [docs/LICENCIAS.md](docs/LICENCIAS.md).
