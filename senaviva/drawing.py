"""Dibujo de manos a partir de puntos: guía de letras, señas propias y dedos sobre la cámara.

No usa fotos de nadie.
"""
import numpy as np

FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM = (0, 1, 2, 5, 9, 13, 17)
CONNECTIONS = ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)) + tuple(
    (a, b) for f in FINGERS for a, b in zip(f, f[1:]))
SKIN, EDGE, BACK = (236, 208, 168), (92, 58, 30), (32, 18, 11)          # BGR; tono neutro
GOOD, BAD, ARROW = (110, 222, 74), (80, 110, 250), (74, 233, 255)
ARROWS = {                                                             # letras con movimiento
    'J': [(.80, .12), (.80, .55), (.66, .80), (.42, .84), (.24, .70)],
    'Ñ': [(.5, .07), (.18, .07), (.82, .07)],
    'Z': [(.16, .07), (.52, .07), (.18, .26), (.56, .26)],
}


def _paint(img, q, depth, palm, k, marks=None):
    """Una mano rellena. `q` en píxeles; los dedos doblados tapan la palma, o al revés."""
    import cv2

    def at(i):
        return int(round(float(q[i, 0]))), int(round(float(q[i, 1])))

    def draw_palm():
        hull = cv2.convexHull(np.array([at(i) for i in PALM], np.int32))
        cv2.polylines(img, [hull], True, EDGE, int(palm * .46) + 4 * k, cv2.LINE_AA)
        cv2.fillPoly(img, [hull], SKIN, cv2.LINE_AA)
        cv2.polylines(img, [hull], True, SKIN, max(int(palm * .46), 1), cv2.LINE_AA)

    def draw_finger(f):
        colour = SKIN if not marks else GOOD if marks[f] else BAD
        chain, width = FINGERS[f], palm * (.34 if f == 0 else .30)
        for a, b, taper in zip(chain, chain[1:], (1., .93, .86)):
            cv2.line(img, at(a), at(b), EDGE, int(width * taper) + 4 * k, cv2.LINE_AA)
            cv2.line(img, at(a), at(b), colour, max(int(width * taper), 1), cv2.LINE_AA)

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
    path = ARROWS.get(letter)
    if path:
        line = [(int(x * s), int(y * s)) for x, y in path]
        for a, b in zip(line, line[1:-1]):
            cv2.line(img, a, b, ARROW, 4 * k, cv2.LINE_AA)
        cv2.arrowedLine(img, line[-2], line[-1], ARROW, 4 * k, cv2.LINE_AA, tipLength=.3)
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


def draw_on_camera(frame, raw, marks=()):
    """Esqueleto sobre la imagen; con `marks`, verde = dedo correcto y rojo = por corregir."""
    import cv2
    h, w = frame.shape[:2]
    thick = max(2, w // 260)
    for hand in raw:
        if not np.isfinite(hand).all():
            continue
        q = [(int(x * w), int(y * h)) for x, y in hand[:, :2]]
        for a, b in CONNECTIONS:
            finger = next((i for i, f in enumerate(FINGERS) if a in f and b in f), None)
            colour = SKIN if not marks or finger is None else GOOD if marks[finger] else BAD
            cv2.line(frame, q[a], q[b], (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.line(frame, q[a], q[b], colour, thick + (1 if marks and finger is not None else 0), cv2.LINE_AA)
        for i, point in enumerate(q):
            finger = next((n for n, f in enumerate(FINGERS) if i in f), None)
            colour = SKIN if not marks or finger is None else GOOD if marks[finger] else BAD
            cv2.circle(frame, point, thick + 1, colour, -1, cv2.LINE_AA)
    return frame
