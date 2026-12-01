"""Modelo temporal LSP entrenado en la nube (ONNX, CPU). Opcional: modelos/lsp/."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .config import MODELS
from .lsp_features import DIM, STEPS, clip_features

LSP_DIR = MODELS / 'lsp'
OTHER = '_OTRA'


@dataclass(frozen=True)
class LSPResult:
    label: str | None      # None = rechazada
    probability: float


class LSPModel:
    def __init__(self, folder: Path = LSP_DIR, threads=2):
        meta = json.loads((folder / 'etiquetas.json').read_text(encoding='utf-8'))
        if meta.get('version') != 2 or meta['pasos'] != STEPS or meta['dimension'] != DIM:
            raise ValueError('El modelo LSP es de otra versión de la aplicación.')
        self.labels = [str(x) for x in meta['etiquetas']]
        self.threshold = float(meta['umbral'])
        self.accuracy = float(meta['exactitud'])
        self.accepted = bool(meta['aceptado'])
        self.location = bool(meta['ubicacion'])
        self.vocabulary = [x for x in self.labels if x != OTHER]
        if not self.vocabulary or not 0 < self.threshold < 1:
            raise ValueError('Etiquetas del modelo LSP inválidas.')
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession((folder / 'modelo_lsp.onnx').read_bytes(),
                                            sess_options=options, providers=['CPUExecutionProvider'])
        outputs = self._run(np.zeros((STEPS, DIM), np.float32))
        if outputs.shape != (len(self.labels),):
            raise ValueError('El modelo no coincide con sus etiquetas.')

    def _run(self, features):
        return self.session.run(None, {'clip': features[None]})[0][0]

    def classify(self, frames, reference=None) -> LSPResult:
        """frames [T,2,21,3] isotrópicos y sin espejar de una seña completa."""
        features = clip_features(frames, reference if self.location else None)
        if features is None:
            return LSPResult(None, 0.)
        logits = self._run(features)
        e = np.exp(logits - logits.max())
        probability = e / e.sum()
        best = int(probability.argmax())
        value = float(probability[best])
        label = self.labels[best]
        return LSPResult(label if value >= self.threshold and label != OTHER else None, value)


def load_optional(folder: Path = LSP_DIR):
    """(modelo, mensaje). Sin carpeta no hay error: simplemente no está instalado."""
    if not (folder / 'modelo_lsp.onnx').is_file():
        return None, ''
    try:
        return LSPModel(folder), ''
    except Exception as exc:
        return None, f'Modelo LSP no disponible: {exc}'
