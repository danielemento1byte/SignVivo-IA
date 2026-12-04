"""Reconocimiento de señas propias por pocos ejemplos (sin entrenamiento pesado).

Entrada: puntos [2,21,3] isotrópicos (x multiplicada por ancho/alto).
Cada mano se centra en la muñeca y se divide por su tamaño, así el resultado no
depende de la posición ni de la distancia. Las posturas fijas se comparan con los ojos de la red de letras. Con una sola mano se compara también
la imagen especular, por lo que sirve para diestros y zurdos.
La distancia se expresa en "tamaños de palma" (promedio por punto).
"""
import copy
from dataclasses import dataclass

import numpy as np

from .alphabet import embed
from .practice import turned

SEQ_LEN = 32
Z_WEIGHT = .5
OFFSET_WEIGHT = .25     # separación entre las dos manos
PATH_WEIGHT = .35       # trayectoria de la muñeca en señas con movimiento
# umbral = clip(1.4*p90 intra-clase + .05, mínimo, máximo)
STATIC_LIMITS = (.20, .38)
DYNAMIC_LIMITS = (.35, .70)
MARGIN = 1.15           # la segunda clase debe estar al menos 15 % más lejos
FRAMES_PER_SAMPLE = 12
POSE_SCALE = .5


def frame_vector(raw, mirror=False):
    """[2,21,3] -> (n_manos, vector, centro_muñecas, escala) o None sin manos."""
    a = np.array(raw, np.float32)
    valid = np.isfinite(a).all(axis=(1, 2))
    hands = a[valid]
    if not len(hands):
        return None
    if mirror:
        hands[..., 0] *= -1
    hands = hands[np.argsort(hands[:, 0, 0], kind='stable')]
    wrists = hands[:, 0]
    scales = np.linalg.norm(hands[:, [5, 9, 17], :2] - hands[:, :1, :2], axis=2).mean(1)
    if (scales < 1e-3).any():
        return None
    shape = (hands - wrists[:, None]) / scales[:, None, None]
    shape[..., 2] *= Z_WEIGHT
    scale = float(scales.mean())
    parts = [shape.reshape(-1)]
    if len(hands) == 2:
        # repartido como un punto más: [dx, dy, 0]
        offset = (wrists[1] - wrists[0]) / scale * OFFSET_WEIGHT
        offset[2] = 0
        parts.append(offset)
    return len(hands), np.concatenate(parts).astype(np.float32), wrists[:, :2].mean(0), scale


def _poses(n, shapes):
    """Lo que la red ve en cada mano y cómo están colocadas, para varios instantes con `n` manos."""
    shapes = np.stack(shapes)
    k = len(shapes)
    v = embed(shapes[:, :63 * n].reshape(k * n, 21, 3) / (1, 1, Z_WEIGHT)).reshape(k, -1) * POSE_SCALE / np.sqrt(n)
    if n == 2:
        v = np.concatenate([v, shapes[:, -3:] / np.sqrt(43)], axis=1)
    return (v * np.sqrt(v.shape[1] / 3)).astype(np.float32)   # así _distances da la distancia entre vectores


def pose_vector(raw, mirror=False):
    """Seña fija: (n_manos, vector)."""
    found = frame_vector(raw, mirror)
    return (found[0], _poses(found[0], [found[1]])[0]) if found else None


def _distances(query, bank):
    """Distancia RMS por punto entre un vector [D] y una matriz [M,D]."""
    diff = bank - query
    return np.sqrt((diff * diff).sum(-1) / (query.shape[-1] / 3))


def sequence_descriptor(frames):
    """Secuencia [T,2,21,3] -> dict {n, normal, espejo} remuestreado, o None."""
    first = [frame_vector(f) for f in frames]
    counts = [v[0] for v in first if v]
    if len(counts) < 6:
        return None
    n = 2 if counts.count(2) >= len(counts) * .5 else 1
    out = {'n': n}
    for key, mirror in (('normal', False), ('espejo', True)):
        values = [frame_vector(f, mirror) for f in frames] if mirror else first
        values = [v for v in values if v and v[0] == n]
        if len(values) < 6:
            return None
        shape = np.stack([v[1] for v in values])
        centre = np.stack([v[2] for v in values])
        scale = float(np.median([v[3] for v in values]))
        path = (centre - centre[0]) / scale
        pos = np.linspace(0, len(values) - 1, SEQ_LEN)
        base = np.arange(len(values))
        columns = np.concatenate([shape, path], axis=1)
        out[key] = np.stack([np.interp(pos, base, c) for c in columns.T], axis=1).astype(np.float32)
    return out


def dtw_distance(a, b, band=6):
    """DTW con banda entre dos descriptores [SEQ_LEN, D+2]."""
    shape = np.sqrt(((a[:, None, :-2] - b[None, :, :-2]) ** 2).sum(-1) / ((a.shape[1] - 2) / 3))
    path = np.sqrt(((a[:, None, -2:] - b[None, :, -2:]) ** 2).sum(-1))
    cost = (shape + PATH_WEIGHT * path).tolist()
    n = len(a)
    inf = float('inf')
    previous = [0.] + [inf] * n
    lengths = [0] * (n + 1)
    for i in range(n):
        current = [inf] * (n + 1)
        steps = [0] * (n + 1)
        for j in range(max(0, i - band), min(n, i + band + 1)):
            best, k = previous[j], lengths[j]
            if previous[j + 1] < best:
                best, k = previous[j + 1], lengths[j + 1]
            if current[j] < best:
                best, k = current[j], steps[j]
            current[j + 1] = best + cost[i][j]
            steps[j + 1] = k + 1
        previous, lengths = current, steps
    return previous[n] / max(lengths[n], 1)


@dataclass(frozen=True)
class Sample:
    label: str
    kind: str                 # 'fija' | 'movimiento'
    frames: np.ndarray        # [T,2,21,3]


@dataclass(frozen=True)
class Prediction:
    label: str | None         # None = rechazada
    similarity: float         # 0..1; 0.5 = justo en el umbral (no es probabilidad)
    distance: float
    candidate: str | None = None


NOTHING = Prediction(None, 0., float('inf'))


def _decide(scores, thresholds, strictness):
    if not scores:
        return NOTHING
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    label, best = ranked[0]
    limit = thresholds[label] / strictness
    similarity = float(np.clip(1 - .5 * best / limit, 0, 1))
    clear = len(ranked) < 2 or ranked[1][1] >= best * MARGIN
    accepted = best <= limit and clear and not label.startswith('_')
    return Prediction(label if accepted else None, similarity, float(best), label)


class Recognizer:
    """Vecinos más próximos por clase. Las etiquetas que empiezan por '_' nunca se emiten."""

    def __init__(self, samples, min_samples=3, strictness=1.0):
        self.strictness = float(strictness)
        grouped = {}
        for s in samples:
            grouped.setdefault((s.kind, s.label), []).append(s.frames)
        self.static = {}    # etiqueta -> lista de {n: matriz} por ejemplo
        self.dynamic = {}   # etiqueta -> lista de descriptores
        for (kind, label), items in grouped.items():
            if kind == 'fija':
                banks = [b for b in map(self._static_bank, items) if b]
                if len(banks) >= min_samples:
                    self.static[label] = banks
            else:
                descs = [d for d in map(sequence_descriptor, items) if d]
                if len(descs) >= min_samples:
                    self.dynamic[label] = descs
        # señas con movimiento o dos manos que muestran el dorso: entonces volver la palma no es descansar
        self.turned = any(turned(s.frames).mean(axis=0).max() > .1 for s in samples
                          if s.kind != 'fija' or np.isfinite(s.frames[:, :, 0, 0]).all(axis=1).mean() > .5)
        self.backs = {s.label for s in samples if turned(s.frames).mean(axis=0).max() > .1}      # señas que muestran el dorso
        self.static_merged = {
            label: {n: np.concatenate([b[n] for b in banks if n in b])
                    for n in (1, 2) if any(n in b for b in banks)}
            for label, banks in self.static.items()}
        self.static_limits = {k: self._static_limit(v) for k, v in self.static.items()}
        self.dynamic_limits = {k: self._dynamic_limit(v) for k, v in self.dynamic.items()}

    @property
    def labels(self):
        return sorted(k for k in {*self.static, *self.dynamic} if not k.startswith('_'))

    @property
    def two_hands(self):
        """¿Alguna seña activa usa las dos manos?"""
        return (any(2 in b for b in self.static_merged.values())
                or any(d['n'] == 2 for items in self.dynamic.values() for d in items))

    @property
    def one_hand(self):
        """¿Alguna seña activa usa una sola mano?"""
        return any(not self.uses_two(x) for x in self.labels)

    def uses_two(self, label):
        """¿Esa seña se hace con las dos manos?"""
        return 2 in self.static_merged.get(label, ()) or any(d['n'] == 2 for d in self.dynamic.get(label, ()))

    @staticmethod
    def _static_bank(frames):
        values = [v for v in map(frame_vector, frames) if v]
        if not values:
            return None
        counts = [v[0] for v in values]
        n = 2 if counts.count(2) >= len(counts) * .5 else 1
        vectors = [v[1] for v in values if v[0] == n]
        keep = np.linspace(0, len(vectors) - 1, min(FRAMES_PER_SAMPLE, len(vectors))).round().astype(int)
        return {n: _poses(n, [vectors[i] for i in keep])}

    @staticmethod
    def _knn(distances, k=3):
        return float(np.sort(distances)[:k].mean())

    @staticmethod
    def _limit(values, limits):
        if not values:
            return float(np.mean(limits))
        return float(np.clip(1.4 * np.percentile(values, 90) + .05, *limits))

    def _static_limit(self, banks):
        values = []
        for i, bank in enumerate(banks):
            for n, matrix in bank.items():
                others = [b[n] for j, b in enumerate(banks) if j != i and n in b]
                if others:
                    rest = np.concatenate(others)
                    values += [self._knn(_distances(v, rest)) for v in matrix]
        return self._limit(values, STATIC_LIMITS)

    def _dynamic_limit(self, descs):
        values = []
        for i, d in enumerate(descs):
            rest = [dtw_distance(d['normal'], o['normal']) for j, o in enumerate(descs)
                    if j != i and o['n'] == d['n']]
            if rest:
                values.append(min(rest))
        return self._limit(values, DYNAMIC_LIMITS)

    def classify_frame(self, raw, only=None) -> Prediction:
        """`only`: función que dice qué etiquetas cuentan."""
        variants = [v for v in (pose_vector(raw), pose_vector(raw, True)) if v]
        if not variants:
            return NOTHING
        scores = {}
        for label, by_count in self.static_merged.items():
            if only and not only(label):
                continue
            found = [self._knn(_distances(v[1], by_count[v[0]])) for v in variants if v[0] in by_count]
            if found:
                scores[label] = min(found)
        return _decide(scores, self.static_limits, self.strictness)

    def classify_sequence(self, frames) -> Prediction:
        query = sequence_descriptor(frames)
        if query is None:
            return NOTHING
        scores = {}
        for label, descs in self.dynamic.items():
            found = sorted(min(dtw_distance(query['normal'], d['normal']),
                               dtw_distance(query['espejo'], d['normal']))
                           for d in descs if d['n'] == query['n'])
            if found:
                scores[label] = float(np.mean(found[:2]))
        return _decide(scores, self.dynamic_limits, self.strictness)


def self_test(samples, min_samples=3):
    """Autoevaluación dejando fuera un ejemplo cada vez.

    Mide la coherencia de los ejemplos de ESTA persona; no es precisión en otros usuarios.
    Solo se recalcula la seña del ejemplo apartado, así responde rápido con vocabularios grandes.
    """
    full = Recognizer(samples, min_samples=min_samples - 1)
    grouped = {}
    for s in samples:
        grouped.setdefault((s.kind, s.label), []).append(s)
    correct = rejected = wrong = 0
    confusions = {}
    for (kind, label), items in grouped.items():
        static = kind == 'fija'
        known = full.static if static else full.dynamic
        if label.startswith('_') or label not in known or len(known[label]) != len(items):
            continue
        for i, sample in enumerate(items):
            rest = known[label][:i] + known[label][i + 1:]
            if len(rest) < min_samples - 1:
                continue
            model = copy.copy(full)
            if static:
                model.static_merged = dict(full.static_merged)
                model.static_merged[label] = {n: np.concatenate([b[n] for b in rest if n in b])
                                              for n in (1, 2) if any(n in b for b in rest)}
                model.static_limits = {**full.static_limits, label: model._static_limit(rest)}
                idx = np.linspace(0, len(sample.frames) - 1,
                                  min(9, len(sample.frames))).round().astype(int)
                votes = [model.classify_frame(sample.frames[j]).label for j in idx]
                result = max(set(votes), key=votes.count)
            else:
                model.dynamic = {**full.dynamic, label: rest}
                model.dynamic_limits = {**full.dynamic_limits, label: model._dynamic_limit(rest)}
                result = model.classify_sequence(sample.frames).label
            if result == label:
                correct += 1
            elif result is None:
                rejected += 1
            else:
                wrong += 1
                confusions[(label, result)] = confusions.get((label, result), 0) + 1
    return {'total': correct + rejected + wrong, 'correctas': correct, 'rechazadas': rejected,
            'erradas': wrong,
            'confusiones': [f'{a} → {b} ({n})' for (a, b), n in
                            sorted(confusions.items(), key=lambda kv: -kv[1])]}
