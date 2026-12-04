"""Crea las bibliotecas incluidas (bibliotecas/*.svp): señas sencillas de una mano.

Son gestos fijos y fáciles de recordar, no señas oficiales de LSP. Los ejemplos son puntos de manos del conjunto
«manos» (CC0, ver entrenar_alfabeto.py), no fotos.

Uso:  python herramientas/crear_exposicion.py CARPETA   (con manos.zip)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'herramientas')]
from entrenar_alfabeto import augment, load  # noqa: E402
from senaviva.packages import export_package  # noqa: E402
from senaviva.practice import INCLUDED_SIGNS  # noqa: E402
from senaviva.storage import SignStore  # noqa: E402

POSES = {'W': 'W6', 'S': 'SA', '1': '1D', '9': '9F', 'V': 'V2'}          # posturas iguales en ese conjunto
SAMPLES, FRAMES, POSTURES = 8, 16, 4
VARIETY = 1.2


def with_thumb(hands, donors, rng):
    """Las mismas manos con el pulgar de otras, más pegado al índice."""
    def unit(p):
        p = p - p[:, :1]
        p = p / np.linalg.norm(p[:, [5, 9, 13, 17], :2], axis=2).mean(1)[:, None, None]
        p[:, :, 0] *= np.sign(p[:, 17, :1] - p[:, 5, :1])
        return p
    a, b = unit(hands), unit(donors)[rng.integers(0, len(donors), len(hands))]
    close = rng.uniform(.25, .8, (len(a), 1))
    for k, reach in ((2, .3), (3, .65), (4, 1.)):
        b[:, k] += close * reach * (a[:, 6] - b[:, 4])
    a[:, 1:5] = b[:, 1:5]
    return a


def examples(points, rng):
    """Ejemplos cortos que pasan suavemente por varias posturas de la misma seña."""
    n = SAMPLES * POSTURES
    p = augment(points[rng.permutation(len(points))[:n]], rng, VARIETY)         # otras manos y ángulos
    p = p - p[:, :1]
    p = p / np.linalg.norm(p[:, [5, 9, 13, 17], :2], axis=2).mean(1)[:, None, None] * .14
    p[:, :, 0] *= np.sign(p[:, 17, :1] - p[:, 5, :1])                 # todas como la mano derecha en el espejo
    at = np.linspace(0, POSTURES - 1, FRAMES)
    low = np.minimum(at.astype(int), POSTURES - 2)
    mix = (at - low)[:, None, None]
    for group in p.reshape(SAMPLES, POSTURES, 21, 3):
        out = np.full((FRAMES, 2, 21, 3), np.nan, np.float32)
        out[:, 1] = group[low] * (1 - mix) + group[low + 1] * mix + (.5, .7, 0)
        yield out


def main(folder):
    points, labels, _ = load(Path(folder), 'manos')
    for title, signs in INCLUDED_SIGNS.items():
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as temp:
            store = SignStore(Path(temp))
            for name, pose in signs.items():
                chosen = points[np.isin(labels, list(POSES.get(pose, pose)))]
                if pose == 'B':                      # también con el pulgar al costado
                    chosen = np.concatenate([chosen, with_thumb(chosen, points[labels == '5'], rng)])
                for frames in examples(chosen, rng):
                    store.add(name, 'fija', frames, consent=True)
                store.set_meta(name, 'palabra', 'personalizada')
            made = export_package(store, ROOT / 'bibliotecas' / f'{title.replace(" ", "_")}.svp', None, title, 'CC0 1.0',
                                  'Puntos de manos de ASL Dataset (Ayush Thakur, CC0). Gestos sencillos, no son LSP.', True)
            print(title, made['metricas'])


if __name__ == '__main__':
    main(sys.argv[1])
