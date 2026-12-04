"""Dibujo de manos a partir de puntos: guía de letras, señas propias y dedos sobre la cámara.

Las señas propias se dibujan solo con puntos; las letras usan fotos de uso libre.
"""
import numpy as np

from .config import MODELS

GUIDE_PATH = MODELS / 'guia_lsp.npz'
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM = (0, 1, 2, 5, 9, 13, 17)
CONNECTIONS = ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)) + tuple(
    (a, b) for f in FINGERS for a, b in zip(f, f[1:]))
SKIN, EDGE, BACK = (236, 208, 168), (92, 58, 30), (32, 18, 11)          # BGR; tono neutro
# un color por dedo: pulgar amarillo, índice celeste, medio naranja, anular violeta, meñique rosado
COLOURS = ((60, 220, 255), (255, 200, 70), (60, 150, 255), (255, 130, 190), (200, 170, 255))
GOOD, BAD, ARROW = (110, 222, 74), (80, 110, 250), (74, 233, 255)
ARROWS = {                                                             # letras con movimiento
    'J': [(.80, .12), (.80, .55), (.66, .80), (.42, .84), (.24, .70)],
    'Ñ': [(.5, .07), (.18, .07), (.82, .07)],
    'Z': [(.16, .07), (.52, .07), (.18, .26), (.56, .26)],
}


def _tone(colour, k):
    return tuple(int(v * k) for v in colour)


def _paint(img, q, depth, palm, k, marks=None):
    """Una mano rellena con un color por dedo; lo más cercano tapa a lo demás."""
    import cv2

    def at(i):
        return int(round(float(q[i, 0]))), int(round(float(q[i, 1])))

    def draw_palm():
        hull = cv2.convexHull(np.array([at(i) for i in PALM], np.int32))
        cv2.polylines(img, [hull], True, EDGE, int(palm * .46) + 4 * k, cv2.LINE_AA)
        cv2.fillPoly(img, [hull], SKIN, cv2.LINE_AA)
        cv2.polylines(img, [hull], True, SKIN, max(int(palm * .46), 1), cv2.LINE_AA)

    def draw_finger(f):
        colour = COLOURS[f] if not marks else GOOD if marks[f] else BAD
        chain, width = FINGERS[f], int(palm * (.34 if f == 0 else .3))
        # la base y la punta por separado: si el dedo se dobla, la punta se ve encima
        for part, shade in ((chain[:2], .72), (chain[1:], 1.)):
            line = np.array([at(i) for i in part], np.int32)
            cv2.polylines(img, [line], False, EDGE, width + 4 * k, cv2.LINE_AA)
            cv2.polylines(img, [line], False, _tone(colour, shade), max(width, 1), cv2.LINE_AA)

    order = [(float(depth[list(PALM)].mean()), None)]
    order += [(float(depth[list(c[1:])].mean()), f) for f, c in enumerate(FINGERS)]
    for _, f in sorted(order, key=lambda t: -t[0]):
        draw_palm() if f is None else draw_finger(f)


def _palm_size(p):
    return float(np.linalg.norm(p[[5, 9, 13, 17], :2] - p[0, :2], axis=1).mean())


def draw_hand(points, size, marks=None, letter='', k=3):
    """Mano centrada en un cuadro de `size` píxeles; con flecha si la letra se mueve."""
    import cv2
    s = size * k                                     # se dibuja grande y se reduce: bordes suaves
    img = np.full((s, s, 3), BACK, np.uint8)
    p = np.asarray(points, np.float32)
    low, high = p[:, :2].min(0), p[:, :2].max(0)
    palm = _palm_size(p)
    scale = s * .9 / max(float((high - low).max()) + .5 * palm, 1e-4)
    _paint(img, (p[:, :2] - (low + high) / 2) * scale + s / 2, p[:, 2], palm * scale, k, marks)
    _arrow(img, letter, 4 * k)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _arrow(img, letter, thick):
    """Recorrido de las letras que se hacen con movimiento."""
    import cv2
    line = [(int(x * img.shape[1]), int(y * img.shape[0])) for x, y in ARROWS.get(letter, ())]
    if line:
        for colour, width in (((0, 0, 0), thick + 4), (ARROW, thick)):
            for a, b in zip(line, line[1:-1]):
                cv2.line(img, a, b, colour, width, cv2.LINE_AA)
            cv2.arrowedLine(img, line[-2], line[-1], colour, width, cv2.LINE_AA, tipLength=.3)


class PhotoGuide:
    """Fotos reales de cada letra (modelos/guia_lsp.npz) con los dedos marcados por color."""

    def __init__(self, path=GUIDE_PATH):
        self.tiles = {}
        if path.is_file():
            import cv2
            with np.load(path, allow_pickle=False) as z:
                sheet, points = cv2.imdecode(z['sheet'], 1), z['points']
                side = sheet.shape[1] // 6
                for i, letter in enumerate(z['letters'].tolist()):
                    y, x = divmod(i, 6)
                    self.tiles[letter] = sheet[y * side:(y + 1) * side, x * side:(x + 1) * side], points[i]
            for letter, start in (('J', 'I'), ('Ñ', 'N'), ('Z', 'D')):
                self.tiles[letter] = self.tiles[start]

    def draw(self, letter, size, mirror=False, marks=None, k=2):
        import cv2
        image, points = self.tiles[letter]
        s = size * k
        img = cv2.resize(image, (s, s), interpolation=cv2.INTER_CUBIC)
        q = points * (s / image.shape[0])
        if mirror:
            img, q = img[:, ::-1].copy(), np.column_stack([s - 1 - q[:, 0], q[:, 1]])
        layer = img.copy()
        for f, chain in enumerate(FINGERS):
            wrong = bool(marks) and not marks[f]
            colour = COLOURS[f] if not marks else BAD if wrong else GOOD
            width = max(int(size / (18 if wrong else 34)), 2) * k        # solo las puntas: las líneas taparían la pose
            tip = tuple(int(v) for v in np.rint(q[chain[-1]]))
            cv2.circle(layer, tip, width, (20, 12, 8), -1, cv2.LINE_AA)
            cv2.circle(layer, tip, width - k, colour, -1, cv2.LINE_AA)
        img = cv2.addWeighted(layer, .8, img, .2, 0)
        _arrow(img, letter, 4 * k)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def scene_view(frames):
    """Encuadre fijo para una secuencia [T,2,21,3], así se aprecia el movimiento."""
    a = np.asarray(frames, np.float32)
    present = np.isfinite(a).all(axis=(2, 3))
    hands = a[present]
    points = hands[..., :2].reshape(-1, 2)
    low, high = points.min(0), points.max(0)
    return low, high, float(np.median([_palm_size(h) for h in hands]))


def draw_scene(hands, size, view, k=2):
    """Una o dos manos de un instante, con el encuadre de toda la secuencia."""
    import cv2
    s = size * k
    img = np.full((s, s, 3), BACK, np.uint8)
    low, high, palm = view
    scale = s * .9 / max(float((high - low).max()) + .5 * palm, 1e-4)
    for hand in hands:
        if np.isfinite(hand).all():
            _paint(img, (hand[:, :2] - (low + high) / 2) * scale + s / 2, hand[:, 2],
                   _palm_size(hand) * scale, k)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


TAGS = {'letras': 'ABC', 'numeros': '123', 'senas': 'SENAS', 'nada': 'X', 'descanso': 'zZz'}


def _tag(frame, text, at, thick):
    """Qué hace esa mano, escrito bajo la muñeca."""
    import cv2
    size = thick * .3
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    x = min(max(at[0] - w // 2, 4), max(frame.shape[1] - w - 4, 4))
    y = min(at[1] + 2 * h, frame.shape[0] - 6)
    for colour, width in (((0, 0, 0), thick + 4), (ARROW, thick)):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, width, cv2.LINE_AA)
        if text == 'SENAS':                              # la fuente no tiene Ñ
            left = x + cv2.getTextSize('SE', cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0]
            cv2.line(frame, (left + h // 4, y - int(1.35 * h)), (left + h, y - int(1.35 * h)), colour, width, cv2.LINE_AA)


def draw_on_camera(frame, raw, marks=(), tags=('', '')):
    """Esqueleto sobre la imagen; con `marks`, verde = dedo correcto y rojo = por corregir."""
    import cv2
    h, w = frame.shape[:2]
    thick = max(2, w // 260)
    fingers = marks
    for hand, tag in zip(raw, tags):
        if not np.isfinite(hand).all():
            continue
        marks = fingers if tag in ('', 'letras', 'numeros') else ()
        q = [(int(x * w), int(y * h)) for x, y in hand[:, :2]]
        for a, b in CONNECTIONS:
            finger = next((i for i, f in enumerate(FINGERS) if a in f and b in f), None)
            colour = SKIN if finger is None else COLOURS[finger] if not marks else GOOD if marks[finger] else BAD
            cv2.line(frame, q[a], q[b], (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.line(frame, q[a], q[b], colour, thick + (1 if marks and finger is not None else 0), cv2.LINE_AA)
        for i, point in enumerate(q):
            finger = next((n for n, f in enumerate(FINGERS) if i in f), None)
            colour = SKIN if finger is None else COLOURS[finger] if not marks else GOOD if marks[finger] else BAD
            cv2.circle(frame, point, thick + 1, colour, -1, cv2.LINE_AA)
        if tag:
            _tag(frame, TAGS[tag], q[0], thick)
    return frame
