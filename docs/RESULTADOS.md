# Resultados verificados

Equipo: AMD Ryzen 7 5700U, 13,8 GB RAM, sin GPU dedicada, Windows 11, Python 3.11.9.
Medido **con batería y con otros procesos usando ~55–80 % de la CPU**: son cifras conservadoras.

## Alfabeto peruano incluido (03-12-2026)
Cuatro redes pequeñas sobre los 21 puntos de la mano (299 KB, 0,6 ms por lectura).

| Prueba | Modelo anterior | Modelo actual | Entre las 3 primeras |
|---|---|---|---|
| **5 personas nuevas** con sensor Kinect (2 075 fotos, 21 letras) | 83,9 % | **87,7 %** | 96,8 % |
| Fotos peruanas (1 400, las 24 letras) | 98,7 % | 99,5 % | 100 % |

- Las 5 personas nunca entran al entrenamiento; son fotos ASL, solo de las letras que se hacen igual en Perú. Se miraron también al
  elegir los datos de entrenamiento, así que la cifra puede ser algo optimista. Las fotos peruanas pueden compartir manos con el entrenamiento.
- Peores letras con personas nuevas: Q 32 % (leída como N o G), S 69 %, O 75 %, C 76 %, K 76 %.
- **Señas propias** (5 ejemplos, mismas 5 personas, 6 señas): reconocidas 91,9 % (antes 82,6 %), confundidas entre sí 0,7 % (antes 3,4 %)
  y otras posturas parecidas aceptadas por error 8,3 % (antes 30,5 %). Comparar con la primera capa de la red es lo que cambió.
- **Letra enseñada por la persona:** se reconoce el 84 % (antes 73 %) y pisa a otra letra el 0,4 % (antes 4,5 %).
- **Deletreo simulado con las 5 personas nuevas** (12 palabras por persona, fotos que cambian de golpe, 0,9 s por letra): 80 % de las
  letras (modelo anterior 64 %) y 21 de 60 palabras exactas (antes 5). Sosteniendo 1,5 s: 84 % y 26 de 60. Casi todos los fallos son letras
  que no salen, no letras equivocadas.
- **Deletreo simulado, una persona, medido con el modelo anterior:** 48 palabras con esas fotos pasando por el detector y la aplicación completos, 0,9 s por
  letra a 12 imágenes/s: 243 de 248 letras correctas y 43 de 48 palabras exactas. Las fotos cambian de golpe: no
  incluye las transiciones naturales de la mano. Tras ver fallos de M/N se corrigió ese caso (antes: 120 de 124).
- **Gesto de espacio** (mano abierta): reconocido el 93 % de las veces en 5 personas; 0,25 % de letras confundidas.
- **Derecha o izquierda:** correcta en las 38 lecturas donde el detector halló la mano (24 fotos guía, normales y
  reflejadas).
- **Números 0–9:** entrenados con 2 061 fotos de 218 estudiantes y examinados con 700 de otras 5 manos: 98,3 %. La única
  confusión repetida es 4↔5. Fotos con fondo liso: con cámara y movimiento puede ser menos.
- **Gestos** en fotos reales de otras personas: 👍 93 % de 54, 👎 47 de 49. Falsos 👎 en 1 831 fotos peruanas: 0.
- **👎 leído como P:** de 48 a 5 de 56 fotos (las 5 son brazos colgando), sin perder otras letras.
- **Manos encontradas** en 240 fotos peruanas difíciles (A, E, G, M, N, P): de 160 a 177, sin manos inventadas en 40 fotos vacías.
- **🤟 Letras ⇄ números:** 0 falsos en 4 345 fotos de letras y números (el pulgar de la U mide hasta 0,64 palmas; el umbral es 1,2).
  Reconocido en 2 de 2 fotos reales: son muy pocas.
- **Señas para exponer** (fotos de personas que no están en los ejemplos, junto con dos señas propias): hola 91 %, bienvenidos 92 %,
  gracias 98 %, sí 82–98 %, no 94 %, muy bien 93 %, les presento 92 %, somos estudiantes 96 %, nos vemos 81 %. Dicha una por otra: 0–4 %.
  «Nos vemos» de lado, junto a la oreja, no se reconoce: palma hacia la cámara. Estas fotos ayudaron a elegir las posturas.
- **Descanso** (palma hacia la persona): reconocido en 126 de 137 fotos reales del dorso de la mano; 0 falsos en 1 606 fotos de letras.
- **Prueba de punta a punta con fotos** (detector, dos manos y las señas propias): los diez números, una seña y el descanso salieron bien. No es una prueba con personas.
- **Guía de dedos:** da por buena la postura en ~88 % de manos correctas y en ~5 % de letras distintas; la última
  palabra la tiene la red, no esa medida.
- J, Ñ y Z con movimiento: **sin medir** (no hay datos reales).

## Fluidez
Dibujar un cuadro: de 34–52 a 5–7 ms. Abrir «Mis señas»: de 1 155 a 28–56 ms. Cambiar un ajuste ya no detiene el video (antes ~1,2 s).

## Pruebas automatizadas: 140
Reconocimiento, deletreo, guía, asistente inicial, ventana, enseñanza, paquetes (13 ataques), voz, cámara y red
bloqueada. **Usan manos sintéticas o modelos: no miden precisión con personas.**

## Modelo del corpus V2 (instalado, apagado por defecto)
Colab, 29 videos; 7 videos apartados como prueba antes de elegir. Comparación de 5 variantes con
24 señas candidatas: 24–27 % de exactitud (ninguna claramente superior). Vocabularios en
validación: 5 señas 74,7 % · 8 señas 62,1 % · 10 señas 52,6 %.

| Prueba final (5 señas) | Valor |
|---|---|
| Casos | 69 (42 de ellos MUJER) |
| Exactitud entre las cinco | 78,3 % (IC 95 % 67,2–86,4) |
| Referencia: responder siempre MUJER | 60,9 % |
| Recall macro | 69,8 % (azar 20 %) |
| Recall por seña | ADIVINA 57 % (7) · CASA 86 % (7) · CAMINAR 73 % (11) · MUJER 83 % (42) · MEJOR 50 % (2) |
| Con rechazo (umbral 0,40): precisión al aceptar | **14,0 %** |
| Falsas aceptaciones ante otras señas | **51,3 %** |

Lectura: distingue algo entre las cinco, pero no sabe cuándo callar. En la aplicación el umbral
sube a 0,60 (0,75 en modo exigente) y **toda predicción se confirma a mano**. El efecto de esos
umbrales **no se ha medido**. No garantiza personas distintas entre entrenamiento y prueba.
El objetivo de 85 % no se alcanzó.

## Primer entrenamiento real (30-11-2026, Colab): rechazado
30 señas, 29 videos, 1 624 de 3 289 secuencias usadas (el resto, otras glosas sobrantes).
Exactitud 19,0 %, recall macro 17,4 %, precisión de aceptadas 26,9 % (azar 3,3 %; vecino más
próximo 10,4 %). Exportación ONNX correcta. **No se instaló.**

Causas probables (del análisis de las métricas y del código; la versión 2 las pone a prueba):
1. La entrada eliminaba **dónde** se hace la seña, un rasgo básico de las lenguas de señas.
2. Vocabulario con señalamientos (YO, TÚ, ÉL, ESE, AHÍ) y señas apoyadas en el rostro (SÍ, QUÉ,
   CÓMO), difíciles solo con manos: SÍ y ÉL quedaron en 0 % de recall.
3. Espejado aleatorio, que borraba la dirección del movimiento.
4. Pocos datos por seña (24–131) extraídos de interpretación continua, con coarticulación.
No se ha comprobado la alineación entre subtítulos y video; la versión 2 guarda un diagnóstico por
video.

## Modelo ASL (opcional, Menú → Ajustes)
- Prueba de humo sobre las fotos de la lámina de referencia: el detector halló la mano en 6 de 26
  y las 6 letras coincidieron. Son miniaturas de la misma fuente: **no es una medida de precisión**.
- No se evaluó con un conjunto independiente. No se reentrenó. Pesos intactos
  (SHA-256 `c3843cab…1172b`).

## Demora al deletrear (02-12-2026)
Reproduciendo 12 cambios entre dos posturas reales guardadas en el equipo (una persona):

| Imágenes por segundo | Antes | Ahora |
|---|---|---|
| 10 (poca luz) | 1,00 s | 0,50 s |
| 15 | 0,83 s | 0,47 s |
| 30 | 0,67 s | 0,53 s |

En 1–2 de 12 casos no se escribió (igual que antes). Mide demora, no acierto. La cámara integrada
baja a 10 imágenes por segundo con poca luz; forzar la exposición oscurecía la imagen y no se aplicó.
Aclarar imágenes muy oscuras recuperó la mano en 3 de 3 fotos de prueba (antes 1 de 3).

## Rendimiento (mediana)
Versión 1.0 (01-12-2026): detector con 2 manos buscadas y 1 visible 101 ms (ECO 72), sin manos
52 ms; seña fija 1,7 ms; con movimiento 39 ms; modelo del corpus 5 ms; memoria ~150 MB; cámara
~10 FPS a oscuras con ~5 % de CPU; primer cuadro 1,7–2,3 s. La tabla siguiente es la medición
anterior con una sola mano buscada.

| Medida | Normal | ECO |
|---|---|---|
| Detector, 1 mano buscada | 57 ms | 29 ms |
| Detector, 2 manos buscadas con 1 visible | 114–119 ms | 79–85 ms |
| Detector adaptable, 1 mano visible (busca la segunda cada 0,35 s; 03-12) | 63 ms (antes 102 en la misma prueba) | — |
| Detector sin manos | 63 ms | 55 ms |

| Medida | Valor |
|---|---|
| Letra ASL | 14 ms |
| Seña propia fija (15 señas) | 2,5 ms |
| Seña propia con movimiento (al terminar) | 57 ms |
| Importar librerías | 3,1–3,4 s |
| Primer cuadro de cámara | 1,8–2,7 s (hasta 6 s la primera vez) |
| Memoria del benchmark | ~150 MB |
| CPU total con cámara a oscuras | ~5 % |

Cambio aplicado y medido: buscar una sola mano cuando el vocabulario no usa dos reduce el
detector de ~115 a ~57 ms. Detalle en `rendimiento.json` (esa corrida usa 2 manos en el detector).

La cámara entregó ~10 FPS con brillo 13/255 (habitación oscura o lente tapada): se espera más con
buena luz, **sin comprobar**.

## Pendiente con personas
Deletreo en vivo con varias personas (incluidas J, Ñ y Z), revisión del alfabeto por personas usuarias de LSP y
velocidad con buena luz. Con la cámara a oscuras (brillo 14/255) se obtienen 10 imágenes por segundo.
