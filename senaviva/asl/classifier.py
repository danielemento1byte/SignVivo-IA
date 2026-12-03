"""Alfabeto opcional: letras de la lengua de señas ESTADOUNIDENSE (ASL), no peruana.

Reutiliza sin cambios el preprocesado, suavizado y trayectorias J/Z heredados.
"""
from collections import deque

import numpy as np

from ..config import ASL_DIR
from . import preprocessing as pp
from .motion import MotionTracker
from .smoothing import OneEuroFilter

WINDOW = .32          # segundos promediados
TRAJECTORY = 1.6      # segundos de recorrido para J y Z
PIXELS = 480          # el suavizado heredado espera medidas en píxeles


class ASLClassifier:
    name = 'Alfabeto estadounidense (ASL)'
    accept = .7
    guides = {}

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
        self.history = deque()
        self.times = deque()
        self.top = ()            # tres letras más probables

    @property
    def letters(self):
        return self.labels

    def reset(self):
        self.top = ()
        self.smoother.reset()
        self.motion.reset()
        self.history.clear()
        self.times.clear()

    def predict(self, hand, now):
        """hand [21,3] isotrópico -> (letra, confianza)."""
        points = self.smoother(np.asarray(hand)[:, :2] * PIXELS, now)
        if float(np.ptp(points, axis=0).max()) > 0:
            self.motion.update(points)
            self.times.append(now)
        track = self.motion.buffer
        while len(self.times) > len(track) or (self.times and now - self.times[0] > TRAJECTORY):
            if len(self.times) == len(track):
                track.popleft()
            self.times.popleft()
        image = pp.render_skeleton(pp.normalize_landmarks(points))
        logits = self.session.run([self.output], {self.input: pp.model_input(image)})[0][0]
        e = np.exp(logits - logits.max())
        self.history.append((now, e / e.sum()))
        while now - self.history[0][0] > WINDOW:
            self.history.popleft()
        scores = np.mean([p for _, p in self.history], axis=0)
        letter = self.labels[int(scores.argmax())]
        self.top = tuple((self.labels[i], float(scores[i])) for i in np.argsort(-scores)[:3])
        resolved = self.motion.classify(letter.lower())
        return (resolved.upper() if resolved else letter), float(scores.max())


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
