"""Alfabeto manual peruano (LSP): red pequeña sobre los 21 puntos de una mano. Solo NumPy.

Las mismas entradas se usan al entrenar (herramientas/entrenar_alfabeto.py) y en la aplicación.
Entrada: puntos [21,3] isotrópicos (misma unidad en x, y, z), tal como se ven en la imagen.
"""
from collections import deque
from functools import lru_cache

import numpy as np

from .config import MODELS

PATH, DIGITS_PATH = MODELS / 'alfabeto_lsp.npz', MODELS / 'numeros_lsp.npz'
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FINGER_NAMES = ('pulgar', 'índice', 'medio', 'anular', 'meñique')
JOINTS = np.array([(a, b, c) for f in FINGERS for a, b, c in zip((0,) + f[:-2], f[:-1], f[1:])])
TIPS = (4, 8, 12, 16, 20)
PAIRS = np.array([(a, b) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
                 + [(4, k) for k in (5, 6, 7, 9, 10, 11, 13, 14, 17, 18)])
Z = .6                # la profundidad estimada es menos precisa que x e y
NONE = '_'            # posturas que no son letras
WINDOW = .3           # segundos promediados
GESTURE = 1.5         # segundos que se recuerdan para J, Ñ y Z
MOVING_LETTERS = {'I': 'J', 'N': 'Ñ', 'M': 'Ñ', 'D': 'Z'}      # postura inicial -> letra con movimiento

P_DOWN = .3           # la P apunta hacia abajo: en fotos peruanas, siempre más de .43; en un 👎, hasta .28
TWINS = ('M', 'N')     # casi iguales: tres o dos dedos sobre el pulgar


def hand_scale(a):
    """Tamaño de la palma, estable aunque la mano esté de lado."""
    rel = a[:, [5, 9, 13, 17]] - a[:, :1]
    return np.maximum(np.sqrt((rel ** 2 * (1, 1, Z * Z)).sum(2)).mean(1), 1e-4)


def normalise(hand):
    """Una mano centrada en la muñeca y con palma de tamaño 1."""
    a = np.asarray(hand, np.float32)[None]
    return ((a - a[:, :1]) / hand_scale(a)[:, None, None])[0]


def letter_features(hands):
    """[N,21,3] -> [N,D]: posición, flexión de los dedos y distancias, sin tamaño ni lugar."""
    a = np.asarray(hands, np.float32)
    if a.ndim == 2:
        a = a[None]
    rel = (a - a[:, :1]) / hand_scale(a)[:, None, None]
    rel = rel * np.array([1, 1, Z], np.float32)
    u = rel[:, JOINTS[:, 0]] - rel[:, JOINTS[:, 1]]
    v = rel[:, JOINTS[:, 2]] - rel[:, JOINTS[:, 1]]
    bend = (u * v).sum(2) / np.maximum(np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2), 1e-5)
    gaps = np.linalg.norm(rel[:, PAIRS[:, 0]] - rel[:, PAIRS[:, 1]], axis=2)
    reach = np.linalg.norm(rel[:, TIPS], axis=2)
    return np.concatenate([rel[:, 1:].reshape(len(a), -1), bend, gaps, reach], axis=1).astype(np.float32)


@lru_cache(maxsize=1)
def _first_layer():
    with np.load(PATH, allow_pickle=False) as z:
        return tuple(z[k].astype(np.float32) for k in ('mean', 'std', 'w0', 'b0'))


def embed(hands):
    """[N,21,3] -> [N,D] de largo 1: lo que «ve» la primera capa de la red. Sirve para comparar cualquier postura."""
    x = letter_features(hands)
    try:
        mean, std, w, b = _first_layer()
    except (OSError, KeyError, ValueError):
        out = x[None]                                 # sin la red, se comparan los rasgos
    else:
        out = np.maximum(np.einsum('mnd,mdh->mnh', np.clip((x - mean[:, None]) / std[:, None], -6, 6), w) + b[:, None], 0)
    out = out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
    return np.concatenate(out, axis=1) / np.sqrt(len(out))


# ---------------------------------------------------------------- comparación con la guía
def _extension(p, finger):
    """1 = dedo estirado, menor = doblado."""
    chain = p[list(finger)]
    length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
    return float(np.linalg.norm(chain[-1] - chain[0]) / max(length, 1e-5))


def compare(hand, model):
    """Compara la mano con la letra modelo: (5 dedos bien/mal, consejo corto, parecido 0–1)."""
    a, m = normalise(hand), np.asarray(model, np.float32)
    best = None
    for side in (1, -1):                              # acepta mano izquierda o derecha
        b = m * np.array([side, 1, 1], np.float32)
        error = np.linalg.norm((a - b)[:, :2], axis=1)
        if best is None or error.mean() < best[0].mean():
            best = error, b
    error, b = best
    turn = np.degrees(np.arctan2(*(a[9, :2] - a[0, :2])) - np.arctan2(*(b[9, :2] - b[0, :2])))
    turn = (turn + 180) % 360 - 180
    per_finger = np.array([error[list(f[1:])].mean() for f in FINGERS])
    stretch = np.array([_extension(a, f) - _extension(b, f) for f in FINGERS])
    good = (per_finger < .6) & (np.abs(stretch) < .3)        # 88 % de manos correctas pasan; 5 % de otras
    similarity = float(np.clip(1.15 - per_finger.mean() / .8, 0, 1))
    if abs(turn) > 40:
        return [False] * 5, 'Gira la mano como en la foto', min(similarity, .4)
    if good.all():
        return [True] * 5, '¡Así es! Mantenla un momento', similarity
    worst = int(np.argmax(np.where(good, 0, per_finger + np.abs(stretch))))
    name = FINGER_NAMES[worst]
    action = ('Dobla el' if stretch[worst] > .16 else 'Estira el' if stretch[worst] < -.16 else 'Acomoda el')
    return good.tolist(), f'{action} {name}', similarity


# ---------------------------------------------------------------- lectura
class Alphabet:
    """Lee una letra por cuadro y promedia según el tiempo, no según las imágenes por segundo."""
    name = 'Alfabeto peruano (LSP)'
    accept = .55          # confianza mínima para considerar una letra

    def __init__(self, path=PATH):
        with np.load(path, allow_pickle=False) as z:
            self.labels = [str(x) for x in z['labels']]
            self.mean, self.std = z['mean'].astype(np.float32), z['std'].astype(np.float32)
            self.weights = [z[f'w{i}'].astype(np.float32) for i in range(3)]
            self.biases = [z[f'b{i}'].astype(np.float32) for i in range(3)]
            self.guides = dict(zip((str(x) for x in z['guide_labels']), z['guides'].astype(np.float32)))
        if self.weights[-1].shape[-1] != len(self.labels) or self.mean.shape[1] != letter_features(
                np.zeros((1, 21, 3))).shape[1]:
            raise ValueError('El alfabeto no corresponde a esta versión de la aplicación.')
        for start, letter in MOVING_LETTERS.items():
            if start in self.guides:
                self.guides.setdefault(letter, self.guides[start])
        self.reset()

    @property
    def letters(self):
        return sorted(set(self.labels) - {NONE} | set(MOVING_LETTERS.values()))

    def reset(self):
        self.history = deque()
        self.track = deque()
        self.top = ()

    def probabilities(self, hand):
        x = np.clip((letter_features(hand)[0] - self.mean) / self.std, -6, 6)      # [modelos, D]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = np.einsum('md,mdh->mh', x, w) + b
            if i < 2:
                x = np.maximum(x, 0)
        e = np.exp(x - x.max(axis=1, keepdims=True))
        p = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
        way = hand[[5, 9, 13, 17], :2].mean(axis=0) - hand[0, :2]
        if 'P' in self.labels and way[1] < P_DOWN * np.linalg.norm(way):
            p[self.labels.index('P')] = 0.            # así un 👎 mal hecho no se lee como P
        return p

    def predict(self, hand, now):
        """hand [21,3] isotrópico -> (letra o None, confianza)."""
        self.history.append((now, self.probabilities(hand)))
        while now - self.history[0][0] > WINDOW:
            self.history.popleft()
        scores = np.mean([p for _, p in self.history], axis=0)
        palm = float(hand_scale(hand[None])[0])
        self.track.append((now, hand[0, :2] / palm, hand[8, :2] / palm, hand[20, :2] / palm))
        while now - self.track[0][0] > GESTURE:
            self.track.popleft()
        order = np.argsort(-scores)
        self.top = tuple((self.labels[i], float(scores[i])) for i in order[:4] if self.labels[i] != NONE)[:3]
        best = self.labels[order[0]]
        confidence = float(scores[order[0]])
        if best in TWINS:          # seguro que es una de las dos: se escribe la más probable y se ofrece la otra
            confidence = float(sum(scores[self.labels.index(x)] for x in TWINS))
        return (None if best == NONE else best), confidence

    def moving_letter(self, start, since):
        """¿El movimiento posterior a mostrar `start` es el de J, Ñ o Z?"""
        path = [t for t in self.track if t[0] >= since]
        if start not in MOVING_LETTERS or len(path) < 5:
            return None
        wrist, index, pinky = (np.array([t[k] for t in path]) for k in (1, 2, 3))

        def turns(values, size):
            """Cambios de sentido con recorrido de al menos `size` palmas."""
            count, anchor, way = 0, values[0], 0
            for v in values:
                step = v - anchor
                if way == 0 and abs(step) > size:
                    way, anchor = np.sign(step), v
                elif way and step * way > 0:
                    anchor = v
                elif way and abs(step) > size:
                    count, way, anchor = count + 1, -way, v
            return count

        if start == 'I':
            fall = float(pinky[:, 1].max() - pinky[0, 1])
            return 'J' if fall > .8 and float(np.ptp(pinky[:, 0])) > .45 else None
        if start == 'D':
            return 'Z' if turns(index[:, 0], .35) >= 2 and float(index[-1, 1] - index[0, 1]) > .3 else None
        return 'Ñ' if turns(wrist[:, 0], .22) >= 2 and np.ptp(wrist[:, 1]) < np.ptp(wrist[:, 0]) else None


def load_optional(path=PATH):
    """(alfabeto o None, mensaje de error)."""
    try:
        return Alphabet(path), ''
    except FileNotFoundError:
        return None, ''
    except Exception as exc:
        return None, f'Alfabeto peruano no disponible: {exc}'
