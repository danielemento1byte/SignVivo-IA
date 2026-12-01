"""Demostración: letras del alfabeto de señas ESTADOUNIDENSE (ASL), no peruano.

Reutiliza sin cambios el preprocesado, suavizado y trayectorias J/Z heredados.
"""
from collections import deque

import numpy as np

from ..config import ASL_DIR
from . import preprocessing as pp
from .motion import MotionTracker
from .smoothing import OneEuroFilter

CONFIDENCE_COMMIT = .75
WINDOW = 8


class ASLClassifier:
    def __init__(self, model_dir=ASL_DIR, threads=2):
        model = model_dir / 'asl_cnn_model.onnx'
        classes = model_dir / 'class_names.txt'
        if not model.is_file() or not classes.is_file():
            raise FileNotFoundError('Falta el modelo ASL en modelos/asl.')
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # bytes: funciona aunque la ruta tenga tildes o Ñ
        self.session = ort.InferenceSession(model.read_bytes(), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name
        names = [o.name for o in self.session.get_outputs()]
        self.output = 'logits' if 'logits' in names else names[0]
        self.labels = [n.strip().upper() for n in classes.read_text(encoding='utf-8').split(',')]
        if len(self.labels) != 26:
            raise ValueError('Se esperaban 26 letras.')
        self.smoother = OneEuroFilter()
        self.motion = MotionTracker()
        self.history = deque(maxlen=WINDOW)
        self.top = ()            # tres letras más probables

    def reset(self):
        self.top = ()
        self.smoother.reset()
        self.motion.reset()
        self.history.clear()

    def predict(self, points_px, now):
        """points_px [21,2] -> (letra, confianza, en_movimiento)."""
        points = self.smoother(points_px, now)
        self.motion.update(points)
        image = pp.render_skeleton(pp.normalize_landmarks(points))
        logits = self.session.run([self.output], {self.input: pp.model_input(image)})[0][0]
        e = np.exp(logits - logits.max())
        self.history.append(e / e.sum())
        scores = np.mean(self.history, axis=0)
        letter, confidence = self.labels[int(scores.argmax())], float(scores.max())
        self.top = tuple((self.labels[i], float(scores[i])) for i in np.argsort(-scores)[:3])
        resolved = self.motion.classify(letter.lower())
        if resolved:
            letter = resolved.upper()
        return letter, confidence, self.motion.is_moving()


def reference_letters(model_dir=ASL_DIR):
    """{letra: foto BGR} recortada de la lámina incluida; vacío si no está."""
    import cv2
    path = model_dir / 'asl-alphabet-reference.jpg'
    sheet = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
    if sheet is None:
        return {}
    out = {}
    for i in range(26):                      # lámina de 7 columnas, celdas de 140 px
        row, column = divmod(i, 7)
        out[chr(65 + i)] = sheet[6 + row * 140:134 + row * 140, 6 + column * 140:134 + column * 140]
    return out

