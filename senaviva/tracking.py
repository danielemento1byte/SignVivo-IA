"""Detección de manos con MediaPipe: 21 puntos por mano. Sin rostro ni cuerpo.

MediaPipe interpreta la lateralidad suponiendo imágenes reflejadas (tipo selfie); la aplicación
refleja la imagen ANTES de procesarla para respetarlo.
"""
import numpy as np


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
    def __init__(self, model_complexity=1, detect_width=0, max_hands=2, detection=.55):
        self.settings = {'model_complexity': model_complexity, 'max_num_hands': max_hands,
                         'min_detection_confidence': detection, 'min_tracking_confidence': .5}
        self.detect_width = detect_width
        self.hands = None

    def __enter__(self):
        try:
            import cv2
            import mediapipe as mp
            self.cv = cv2
            self.hands = mp.solutions.hands.Hands(static_image_mode=False, **self.settings)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError('Falta mediapipe 0.10.21 u OpenCV. Ejecuta INSTALAR.bat.') from exc
        except OSError as exc:
            raise RuntimeError('MediaPipe no abre sus archivos. Suele ocurrir si la ruta de '
                               'instalación tiene tildes o Ñ. Ejecuta INSTALAR.bat.') from exc
        return self

    def __exit__(self, *args):
        if self.hands is not None:
            self.hands.close()
            self.hands = None

    def process(self, mirrored_bgr):
        h, w = mirrored_bgr.shape[:2]
        if self.detect_width and w > self.detect_width:
            mirrored_bgr = self.cv.resize(mirrored_bgr, (self.detect_width, round(h * self.detect_width / w)),
                                          interpolation=self.cv.INTER_AREA)
        rgb = self.cv.cvtColor(mirrored_bgr, self.cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        return unpack_hands(self.hands.process(rgb))
