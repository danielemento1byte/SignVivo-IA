"""Entrada del modelo temporal LSP (versión 2). Mismo código en la nube y en la app.

Solo NumPy. Entrada: [T,2,21,3] isotrópico y SIN espejar (como un video normal).
`reference` = (x, y, tamaño de palma) del espacio habitual de señas de esa persona
o video; permite saber DÓNDE se hace la seña. Sin referencia, esas columnas son 0.
"""
import numpy as np

STEPS = 32
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
JOINTS = np.array([(a, b, c) for f in FINGERS for a, b, c in
                   zip((0,) + f[:-2], f[:-1], f[1:])])           # 15 flexiones
TIPS = np.array([(4, 8), (4, 12), (4, 16), (4, 20)])
SLOT = 63 + len(JOINTS) + len(TIPS) + 2 + 2 + 1
DIM = 2 * (2 * SLOT + 2)


def _slots(a, present):
    """Asigna cada mano a una ranura estable en el tiempo (0 = izquierda de la imagen)."""
    out = np.full_like(a, np.nan)
    previous = [None, None]
    for t in range(len(a)):
        hands = [a[t, i] for i in range(2) if present[t, i]]
        hands.sort(key=lambda h: h[0, 0])
        order = list(range(len(hands)))
        if previous[0] is not None and previous[1] is not None:
            def cost(h, s):
                return float(np.linalg.norm(h[0, :2] - previous[s]))
            if len(hands) == 2 and cost(hands[0], 1) + cost(hands[1], 0) < \
                    cost(hands[0], 0) + cost(hands[1], 1):
                order = [1, 0]
            elif len(hands) == 1:
                order = [int(cost(hands[0], 1) < cost(hands[0], 0))]
        for hand, slot in zip(hands, order):
            out[t, slot] = hand
            previous[slot] = hand[0, :2]
    return out


def clip_features(frames, reference=None):
    """Secuencia de manos -> [STEPS, DIM] float32, o None si casi no hay manos."""
    a = np.asarray(frames, np.float32)
    if a.ndim != 4 or a.shape[1:] != (2, 21, 3):
        raise ValueError('Se esperan puntos [T,2,21,3].')
    present = np.isfinite(a).all(axis=(2, 3))
    keep = np.flatnonzero(present.any(axis=1))
    if len(keep) < 4:
        return None
    first, last = keep[0], keep[-1] + 1
    a = _slots(a[first:last], present[first:last])
    present = np.isfinite(a).all(axis=(2, 3))
    n = len(a)
    time = np.arange(n)
    for slot in range(2):                      # rellena huecos breves del detector
        seen = np.flatnonzero(present[:, slot])
        if len(seen) >= 2:
            inside = time[seen[0]:seen[-1] + 1]
            flat = a[seen, slot].reshape(len(seen), -1)
            a[inside, slot] = np.stack([np.interp(inside, seen, c) for c in flat.T],
                                       axis=1).reshape(len(inside), 21, 3)
    have = np.isfinite(a).all(axis=(2, 3))
    hands = np.nan_to_num(a)
    wrist = hands[:, :, 0, :2]
    palm = np.linalg.norm(hands[:, :, [5, 9, 17], :2] - hands[:, :, :1, :2], axis=3).mean(axis=2)
    palm = np.maximum(palm, 1e-3)
    scale = max(float(np.median(palm[have])), 1e-3)
    centre = wrist[have].mean(axis=0)
    shape = np.clip((hands - hands[:, :, :1]) / palm[:, :, None, None], -6, 6).reshape(n, 2, 63)
    u = hands[:, :, JOINTS[:, 0]] - hands[:, :, JOINTS[:, 1]]
    v = hands[:, :, JOINTS[:, 2]] - hands[:, :, JOINTS[:, 1]]
    bend = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-6)
    tips = np.linalg.norm(hands[:, :, TIPS[:, 0]] - hands[:, :, TIPS[:, 1]], axis=-1) / palm[:, :, None]
    local = np.clip((wrist - centre) / scale, -12, 12) / 4
    if reference is None:
        place = np.zeros_like(local)
    else:
        place = np.clip((wrist - np.asarray(reference[:2], np.float32)) / max(reference[2], 1e-3),
                        -12, 12) / 4
    block = np.concatenate([shape, bend, np.clip(tips, 0, 6), local, place,
                            present[:, :, None].astype(np.float32)], axis=2)
    block *= have[:, :, None]
    gap = np.clip((wrist[:, 1] - wrist[:, 0]) / scale, -12, 12) / 4 * have.all(axis=1)[:, None]
    rows = np.concatenate([block.reshape(n, -1), gap], axis=1)
    positions = np.linspace(0, n - 1, STEPS)
    values = np.stack([np.interp(positions, time, c) for c in rows.T], axis=1)
    change = np.diff(values, axis=0, prepend=values[:1]) * 3
    return np.concatenate([values, change], axis=1).astype(np.float32)


def signing_reference(clips):
    """Referencia (x, y, palma) a partir de una lista de secuencias de la misma persona."""
    points = np.concatenate([np.asarray(c, np.float32).reshape(-1, 21, 3) for c in clips])
    points = points[np.isfinite(points).all(axis=(1, 2))]
    if not len(points):
        return None
    palm = np.linalg.norm(points[:, [5, 9, 17], :2] - points[:, :1, :2], axis=2).mean(axis=1)
    x, y = np.median(points[:, 0, :2], axis=0)
    return float(x), float(y), float(max(np.median(palm), 1e-3))
