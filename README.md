# SeñaViva AI

**Tus manos escriben y la computadora habla.** Deletrea o haz una seña frente a la cámara: SeñaViva la lee, la escribe y
la dice en voz alta. Funciona en Windows, sin Internet y sin guardar video.

![SeñaViva leyendo la letra L (mano simulada)](docs/captura_letras.png)

**[⬇ Descargar SeñaViva](https://github.com/danielemento1byte/SignVivo-IA/archive/refs/heads/main.zip)** ·
**[📘 Manual en PDF](docs/Manual_SenaViva.pdf)**

## Qué hace
- **Lee el alfabeto manual peruano** y los números del 0 al 9.
- **Usa las dos manos a la vez:** una deletrea y la otra dice frases completas con una sola seña.
- **Aprende tus señas** con cinco ejemplos, y las comparte en un archivo.
- **Te enseña:** muestra la foto de cada letra y qué dedo corregir.
- **Se adapta a ti:** mide tu mano y tu ritmo, y cada tiempo de espera se puede cambiar.

> Es un apoyo, **no un traductor de Lengua de Señas Peruana (LSP)**: lee letras y señas aisladas, no frases ni gramática,
> y puede equivocarse. Falta la revisión de personas usuarias de LSP.

## Instalación paso a paso
Necesitas **Windows 10 u 11**, cámara, Internet solo para instalar y 1 GB libre.

1. **Instala Python 3.11.** Descarga [Python 3.11.9](https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe)
   (página oficial), ábrelo y pulsa **Install Now**. Tiene que ser la 3.11, aunque ya tengas otra más nueva.
2. **Descarga SeñaViva** con [este enlace](https://github.com/danielemento1byte/SignVivo-IA/archive/refs/heads/main.zip), o
   arriba en esta página: botón verde **Code** → **Download ZIP**.
3. **Descomprime:** clic derecho en el archivo → **Extraer todo…** No lo abras desde dentro del ZIP.
4. **Instala:** en la carpeta extraída, doble clic en **INSTALAR**. Espera hasta leer «Instalacion terminada» y pulsa una
   tecla. Puede tardar varios minutos. Ignora las líneas que empiezan con W0000: no son errores.
5. **Abre:** doble clic en **INICIAR**. Desde ahora solo usarás este.

| Si pasa esto… | Haz esto |
|---|---|
| Windows muestra un aviso al abrir INSTALAR o INICIAR | Sale porque el archivo viene de Internet. Si lo bajaste de esta página: **Ejecutar**, o **Más información → Ejecutar de todas formas**. |
| «Falta Python 3.11» | Haz el paso 1 y vuelve a abrir INSTALAR. |
| No se ve la cámara | Cierra Zoom o Teams y revisa el permiso de cámara de Windows. |
| Otra cosa | Abre **DIAGNOSTICO**: dice qué falta. |

## Primeros minutos
La primera vez te guía para medir tu mano y tu ritmo. Después muestra una letra hasta que se llene la barra verde.

| Gesto | Qué hace |
|---|---|
| ✋ Mano abierta | Espacio |
| 👎 Pulgar abajo | Borra todo (se puede recuperar) |
| 👍 Pulgar arriba | Dice todo el mensaje |
| 🤟 Pulgar, índice y meñique | Cambia entre letras y números |
| 💤 Palma hacia ti | Descanso: no escribe nada |

La otra mano ya trae diez señas para presentar un proyecto: *hola, bienvenidos, somos estudiantes de la UNI, gracias…* Son
gestos sencillos, no LSP oficial. **Presentar (F11)** lo muestra todo en grande.

![Panel con una seña lista para exponer](docs/captura_senas.png)

## Qué tan bien lee
| Prueba con fotos de personas nuevas | Aciertos |
|---|---|
| Letras (2 075 fotos de 5 personas, 21 letras) | **87,7 %** |
| Números del 0 al 9 (700 fotos de 5 manos) | **98,3 %** |

En vivo, con movimiento o poca luz, puede ser menos. Las letras más débiles son S, O, C y K; mejoran al enseñarle tu forma.
J, Ñ y Z llevan movimiento y aún no están medidas. Detalle: [docs/RESULTADOS.md](docs/RESULTADOS.md).

## Cómo funciona
```
cámara → 21 puntos por mano → lectura (gesto, letra, número o seña) → confirmación → texto y voz
```
MediaPipe ubica los puntos de la mano, unas redes neuronales pequeñas leen letras y números, y tus señas se reconocen por
parecido con tus ejemplos. Todo ocurre en tu computadora. El [manual](docs/Manual_SenaViva.pdf) explica cada archivo.

## Para desarrollar
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python.exe -m pytest tests
```
Para aportar señas o código: [CONTRIBUTING.md](CONTRIBUTING.md).

## Licencias
Código propio [MIT](LICENSE). Alfabeto estadounidense opcional: pesos GPL-2.0 ([detalle](modelos/asl/LICENCIA.md)).
Datos y atribuciones: [docs/LICENCIAS.md](docs/LICENCIAS.md).
