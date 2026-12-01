# Resultados verificados (30-11-2026)

Equipo: AMD Ryzen 7 5700U, 13,8 GB RAM, sin GPU dedicada, Windows 11, Python 3.11.9.
Medido **con batería y con otros procesos usando ~55–80 % de la CPU**: son cifras conservadoras.

## Pruebas automatizadas (versión 1.0, 01-12-2026): 96
Cubren la lista de aceptación: reconocimiento y voz, deletreo y palabra completa, mezcla de
métodos, confirmación y rechazo, enseñanza con control de calidad, ejemplos independientes,
exportar/importar en perfil limpio, 13 paquetes maliciosos, calibración, guía y red bloqueada.
**Usan manos sintéticas o un modelo ficticio (salvo la carga del modelo real): no miden precisión.**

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

## Versión 2 (preparada, sin resultados reales todavía)
Entradas con ubicación relativa, flexión de dedos y relleno de huecos; comparación de MLP, TCN
(con y sin ubicación, y preentrenada con todas las glosas) y GRU; vocabulario de 5, 8 o 10; videos
de prueba apartados antes de elegir; prueba evaluada una vez, con intervalo del 95 %. Se instala
solo con ≥ 65 % en validación y en prueba. El objetivo de 85 % es deseable y **probablemente no
se alcance** con estos datos.

## Modelo ASL
- Prueba de humo sobre las fotos de la lámina de referencia: el detector halló la mano en 6 de 26
  y las 6 letras coincidieron. Son miniaturas de la misma fuente: **no es una medida de precisión**.
- No se evaluó con un conjunto independiente. No se reentrenó. Pesos intactos
  (SHA-256 `c3843cab…1172b`).

## Rendimiento (mediana)
Versión 1.0 (01-12-2026): detector con 2 manos buscadas y 1 visible 101 ms (ECO 72), sin manos
52 ms; seña fija 1,7 ms; con movimiento 39 ms; modelo del corpus 5 ms; memoria ~150 MB; cámara
~10 FPS a oscuras con ~5 % de CPU; primer cuadro 1,7–2,3 s. La tabla siguiente es la medición
anterior con una sola mano buscada.

| Medida | Normal | ECO |
|---|---|---|
| Detector, 1 mano buscada | 57 ms | 29 ms |
| Detector, 2 manos buscadas con 1 visible | 114–119 ms | 79–85 ms |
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

## Pendiente de prueba física (nadie hizo señas ante la cámara)
1. Detección de una y dos manos reales.
2. Grabar 5–10 señas y autoevaluar.
3. Aciertos, rechazos y falsas emisiones con otra persona.
4. Letras ASL en vivo, incluidas J y Z.
5. Que la frase de voz se escuche en la sala.
6. FPS con buena iluminación y laptop enchufada.
7. Calibrar umbrales (`senaviva/gestures.py`, `config.py`) con lo observado.
