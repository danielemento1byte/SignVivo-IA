"""Manos sintéticas para probar la LÓGICA. No miden precisión en personas reales."""
from pathlib import Path
import gc
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from senaviva.practice import turned  # noqa: E402

NONE = np.full((21, 3), np.nan, np.float32)


@pytest.fixture(autouse=True)
def release_windows():
    """Las variables de Tk deben liberarse en el hilo principal, no en uno de trabajo."""
    yield
    gc.collect()


def make_root():
    """Tk en Windows falla a veces al abrir muchas ventanas seguidas: se reintenta."""
    import time
    import tkinter as tk
    for attempt in range(4):
        try:
            return tk.Tk()
        except tk.TclError as exc:
            if attempt == 3:
                pytest.skip(f'sin entorno gráfico: {exc}')
            gc.collect()
            time.sleep(.5)


def hand(fingers=(1, 1, 1, 1, 1), at=(.5, .7), size=.12, noise=0., seed=0):
    """Mano esquemática: 1 = dedo estirado, 0 = doblado."""
    p = np.zeros((21, 3), np.float32)
    bases = [(-.7, -.4), (-.45, -1.), (0, -1.05), (.4, -1.), (.75, -.85)]
    for f, (bx, by) in enumerate(bases):
        direction = np.array([-.8, -.6] if f == 0 else [bx * .25, -1.])
        for j in range(4):
            k = 1 + f * 4 + j
            reach = j * .38 if fingers[f] else [0, .25, .1, -.1][j]
            p[k, :2] = np.array([bx, by]) + direction * reach
    p[:, :2] = p[:, :2] * size + at
    if noise:
        p += np.random.default_rng(seed).normal(0, noise * size, p.shape).astype(np.float32)
    return p


def frame(left=None, right=None):
    """`hand()` es una mano derecha: a la izquierda se refleja, salvo que ya venga reflejada."""
    if left is not None and turned(np.stack([left, left]))[0]:
        left = left * (-1, 1, 1) + (2 * left[0, 0], 0, 0)
    return np.stack([NONE if left is None else left, NONE if right is None else right])


def still(fingers, n=30, seed=0, **kw):
    return np.stack([frame(right=hand(fingers, noise=.02, seed=seed * 100 + i, **kw)) for i in range(n)])


def moving(direction, fingers=(0, 1, 0, 0, 0), n=24, seed=0, size=.12):
    """Desplazamiento de la muñeca en `direction`, de 3 palmas."""
    d = np.array(direction, float)
    return np.stack([frame(right=hand(fingers, at=tuple(np.array((.5, .5)) + d * size * 3 * i / (n - 1)),
                                      size=size, noise=.02, seed=seed * 100 + i)) for i in range(n)])


OPEN = (1, 1, 1, 1, 1)
FIST = (0, 0, 0, 0, 0)
POINT = (0, 1, 0, 0, 0)
PEACE = (0, 1, 1, 0, 0)
HORNS = (0, 1, 0, 0, 1)
