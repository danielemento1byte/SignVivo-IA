# SeñaViva AI

Deletrea con la mano frente a la cámara y la computadora lo escribe y lo dice en voz alta. Trae el
**alfabeto manual peruano**, aprende tus propias señas y funciona en Windows sin Internet.

![Deletreando (mano simulada)](docs/captura_letras.png)

> Prototipo de apoyo. **No traduce Lengua de Señas Peruana (LSP)**: lee letras y señas aisladas, no
> frases ni gramática, y puede equivocarse. Falta la revisión de personas usuarias de LSP.

## Instalar y abrir
1. Python 3.11 de 64 bits.
2. Doble clic en `INSTALAR.bat` (Internet solo esa vez).
3. Doble clic en `INICIAR.bat`. Problemas: `DIAGNOSTICO.bat`.

## Usar
- **Primera vez:** mide tu mano y tu ritmo, y lo guarda. Luego la barra *Mi velocidad* lo ajusta.
- **Letras:** muestra cada letra. **Mano abierta = espacio.** Letra doble: desliza la mano o sigue mostrándola.
- **Guía:** pulsa una letra y verás cómo se hace y **qué dedo corregir**.
- **Mi texto o discurso:** pega un texto o abre un archivo (Word, texto, imagen, PDF) y practícalo letra por letra.
- **Señas:** enseña una seña con cinco ejemplos; después la reconoce y la dice.
- **Presentar (F11):** todo en grande, a pantalla completa.

![Práctica guiada: el índice está por corregir](docs/captura_practica.png)

Manual imprimible: [docs/manual.html](docs/manual.html).

## Qué tan bien lee
| Prueba del alfabeto | Aciertos | Correcta entre las 3 primeras |
|---|---|---|
| Una persona nueva, en lugares reales (598 fotos, 20 letras) | **88,0 %** | 99,0 % |
| 4 800 fotos peruanas (24 letras) | 98,3 % * | 100 % |

\* Esas fotos pueden compartir manos con las de entrenamiento: la cifra prudente es la primera. Las
dudas habituales son M/N, S/N y G/D; por eso ofrece la otra letra y sugiere la palabra. J, Ñ y Z (con
movimiento) son experimentales y no están medidas. Detalle y límites: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Arquitectura
```
cámara → MediaPipe (21 puntos por mano) → engine.py ─► mensaje ─► voz de Windows
 camera.py        tracking.py              ├ alphabet.py   alfabeto peruano (red pequeña, NumPy)
                                           ├ gestures.py   señas y letras propias (pocos ejemplos)
                                           └ lsp_model.py  sugerencias experimentales (apagado)
practice.py (espacio, ritmo, guía) · drawing.py (manos dibujadas) · ui.py + sections.py (ventana)
```

## Desarrollo
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python.exe -m pytest tests
```
Reentrenar el alfabeto: `herramientas/entrenar_alfabeto.py`. Contribuir: [CONTRIBUTING.md](CONTRIBUTING.md).

## Licencias
Código propio [MIT](LICENSE). Alfabeto estadounidense opcional: pesos GPL-2.0
([detalle](modelos/asl/LICENCIA.md)). Datos y atribuciones: [docs/LICENCIAS.md](docs/LICENCIAS.md).
