"""Calibración breve: tamaño de palma y mano usada.

Solo geometría de las manos; sirve para avisar de distancia, no enseña señas.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HandProfile:
    palm_scale: float
    dominant: str          # 'izquierda' | 'derecha' | 'ambas'
    valid_frames: int


def palm_sizes(raw: np.ndarray) -> np.ndarray:
    """raw [...,21,3] -> longitud muñeca-base del dedo medio (NaN si no hay mano)."""
    return np.linalg.norm(raw[..., 9, :2] - raw[..., 0, :2], axis=-1)


def estimate_profile(frames: np.ndarray, min_frames: int = 12) -> HandProfile:
    a = np.asarray(frames, np.float32)
    if a.ndim != 4 or a.shape[1:] != (2, 21, 3):
        raise ValueError('Se esperan puntos de manos [T,2,21,3].')
    palm = palm_sizes(a)
    ok = np.isfinite(palm) & (palm > .025) & (palm < .6)
    valid = int(ok.any(1).sum())
    if valid < min_frames:
        raise ValueError('Calibración insuficiente: muestra la mano abierta, completa y con buena luz.')
    left, right = ok.sum(0)
    if min(left, right) > .6 * valid:
        dominant = 'ambas'
    else:
        dominant = 'izquierda' if left > right else 'derecha'
    return HandProfile(float(np.median(palm[ok])), dominant, valid)


def save_profile(path: Path, profile: HandProfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(profile), indent=2), encoding='utf-8')


def load_profile(path: Path) -> HandProfile | None:
    """Perfil guardado, o None si no existe o está dañado (se recalibra)."""
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        p = HandProfile(float(d['palm_scale']), str(d['dominant']), int(d['valid_frames']))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return p if np.isfinite(p.palm_scale) and .025 < p.palm_scale < .6 else None


def distance_hint(raw: np.ndarray, profile: HandProfile | None) -> str:
    sizes = palm_sizes(raw)
    sizes = sizes[np.isfinite(sizes)]
    if not len(sizes):
        return ''
    now = float(sizes.max())
    fingers = raw[..., 1:, 1]
    if np.nanmin(fingers) < -.01 or np.nanmax(raw[..., 1]) > 1.04:
        return 'Aléjate un poco: tu mano se sale de la imagen'
    # una calibración hecha muy cerca no debe dar por buena esa distancia
    reference = min(profile.palm_scale, .25) if profile else None
    if now < (reference * .55 if reference else .06):
        return 'Acércate un poco a la cámara'
    if now > (reference * 1.8 if reference else .40):
        return 'Aléjate un poco de la cámara'
    return ''
