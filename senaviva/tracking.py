"""Detección de manos con MediaPipe: 21 puntos por mano. Sin rostro ni cuerpo.

MediaPipe interpreta la lateralidad suponiendo imágenes reflejadas (tipo selfie); la aplicación
refleja la imagen ANTES de procesarla para respetarlo.
"""
import time

import numpy as np

LOOK_AGAIN = .35      # segundos entre búsquedas de la segunda mano


def unpack_hands(result) -> np.ndarray:
    """[2,21,3]: ranura 0 = Left, 1 = Right. Ausente = NaN.

    MediaPipe a veces etiqueta las dos manos igual; la segunda ocupa la otra
    ranura en lugar de perderse.
    """
    out = np.full((2, 21, 3), np.nan, np.float32)
    if not result.multi_hand_landmarks:
        return out
    found = []
    for hand, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
        category = handed.classification[0]
        slot = {'left': 0, 'right': 1}.get(category.label.lower())
        points = np.array([[p.x, p.y, p.z] for p in hand.landmark], np.float32)
        if slot is not None and points.shape == (21, 3):
            found.append((float(category.score), slot, points))
    used = set()
    for _, slot, points in sorted(found, key=lambda i: -i[0]):
        if slot in used:
            slot = 1 - slot
        if slot not in used:
            out[slot] = points
            used.add(slot)
    return out


class HandsTracker:
    """Buscar dos manos casi no cuesta más que una: la segunda se busca a ratos, salvo con `thorough`."""

    def __init__(self, model_complexity=1, detect_width=0, detection=.3):
        self.settings = {'model_complexity': model_complexity, 'min_detection_confidence': detection,
                         'min_tracking_confidence': .5}
        self.thorough = False                     # al grabar una seña se ven siempre las dos manos
        self.detect_width = detect_width
        self.hands = []
        self.both, self.looked = False, -1.

    def __enter__(self):
        try:
            import cv2
            import mediapipe as mp
            self.cv = cv2
            self.hands = [mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=n, **self.settings)
                          for n in (1, 2)]
        except (ImportError, AttributeError) as exc:
            raise RuntimeError('Falta mediapipe 0.10.21 u OpenCV. Ejecuta INSTALAR.bat.') from exc
        except OSError as exc:
            raise RuntimeError('MediaPipe no abre sus archivos. Suele ocurrir si la ruta de '
                               'instalación tiene tildes o Ñ. Ejecuta INSTALAR.bat.') from exc
        return self

    def __exit__(self, *args):
        for hands in self.hands:
            hands.close()
        self.hands = []

    def process(self, mirrored_bgr):
        h, w = mirrored_bgr.shape[:2]
        if self.detect_width and w > self.detect_width:
            mirrored_bgr = self.cv.resize(mirrored_bgr, (self.detect_width, round(h * self.detect_width / w)),
                                          interpolation=self.cv.INTER_AREA)
        rgb = self.cv.cvtColor(mirrored_bgr, self.cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        now = time.perf_counter()
        if not self.thorough and not self.both and now - self.looked < LOOK_AGAIN:
            out = unpack_hands(self.hands[0].process(rgb))
            if not np.isfinite(out[:, 0, 0]).any():
                self.looked = -1.                 # cuando aparezca una mano, se busca la otra enseguida
            return out
        out = unpack_hands(self.hands[1].process(rgb))
        self.both, self.looked = bool(np.isfinite(out[:, 0, 0]).all()), now
        return out
