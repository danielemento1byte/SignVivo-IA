"""Control de calidad al enseñar señas: ejemplos defectuosos, atípicos y conflictos."""
import numpy as np

from .gestures import (DYNAMIC_LIMITS, STATIC_LIMITS, Recognizer, Sample, _distances, dtw_distance,
                       frame_vector, sequence_descriptor)

MIN_VISIBLE = .65       # tolera parpadeos del detector con poca luz
STILL_LIMIT = 1.2       # palmas que puede desplazarse la muñeca en una seña fija
MOTION_MINIMUM = .45    # cambio mínimo (palmas) para considerarla con movimiento


def check_sample(frames, kind) -> str:
    """'' si el ejemplo sirve; si no, el motivo en palabras sencillas."""
    a = np.asarray(frames, np.float32)
    if len(a) < 8:
        return 'demasiado corto'
    values = [v for v in map(frame_vector, a) if v]
    if len(values) < MIN_VISIBLE * len(a):
        return 'las manos se perdieron de vista'
    counts = [v[0] for v in values]
    if min(counts.count(1), counts.count(2)) > .3 * len(counts):
        return 'la cantidad de manos cambia; mantén las mismas visibles'
    n = max(set(counts), key=counts.count)
    values = [v for v in values if v[0] == n]
    scale = float(np.median([v[3] for v in values]))
    centres = np.stack([v[2] for v in values]) / scale
    travel = float(np.linalg.norm(centres.max(0) - centres.min(0)))
    if kind == 'fija':
        return 'te moviste durante una seña fija' if travel > STILL_LIMIT else ''
    vectors = np.stack([v[1] for v in values])
    change = float(np.max(_distances(vectors[0], vectors)))
    return 'casi no hubo movimiento' if travel < MOTION_MINIMUM and change < MOTION_MINIMUM else ''


def _describe(frames, kind):
    if kind == 'fija':
        bank = Recognizer._static_bank(frames)
        return bank
    return sequence_descriptor(frames)


def distance(a, b, kind) -> float:
    """Distancia entre dos descriptores (en palmas); incluye la imagen especular."""
    if a is None or b is None:
        return float('inf')
    if kind == 'movimiento':
        if a['n'] != b['n']:
            return float('inf')
        return min(dtw_distance(a['normal'], b['normal']), dtw_distance(a['espejo'], b['normal']))
    shared = [n for n in a if n in b]
    if not shared:
        return float('inf')
    return float(min(np.median([_distances(v, b[n]).min() for v in a[n]]) for n in shared))


def outliers(examples, kind) -> list:
    """Índices de ejemplos que no se parecen a los demás de la misma seña."""
    if len(examples) < 3:
        return []
    described = [_describe(e, kind) for e in examples]
    nearest = [sorted(distance(d, o, kind) for j, o in enumerate(described) if j != i)[:2]
               for i, d in enumerate(described)]
    nearest = [float(np.mean(v)) for v in nearest]
    typical = float(np.median(nearest))
    limit = (STATIC_LIMITS if kind == 'fija' else DYNAMIC_LIMITS)[1]
    return [i for i, v in enumerate(nearest) if v > limit or (v > 2.2 * typical and v > .6 * limit)]


def conflicts(samples, label=None, per_sign=6) -> list:
    """Pares de señas del mismo tipo que podrían confundirse: [(a, b, distancia)]."""
    grouped = {}
    for s in samples:
        grouped.setdefault((s.kind, s.label), []).append(s.frames)
    described = {k: [_describe(f, k[0]) for f in v[:per_sign]] for k, v in grouped.items()}
    keys = sorted(described)
    found = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] != b[0] or (label and label not in (a[1], b[1])):
                continue
            values = [distance(x, y, a[0]) for x in described[a] for y in described[b]]
            closest = float(np.percentile(values, 20)) if values else float('inf')
            limit = (STATIC_LIMITS if a[0] == 'fija' else DYNAMIC_LIMITS)[0]
            if closest <= limit * 1.15:
                found.append((a[1], b[1], round(closest, 3)))
    return sorted(found, key=lambda c: c[2])


def independent_test(samples, label, kind, fresh, min_samples=3, strictness=1.0):
    """Evalúa capturas NUEVAS (no guardadas) contra todo el vocabulario."""
    model = Recognizer(samples, min_samples, strictness)
    results = []
    for frames in fresh:
        if kind == 'fija':
            idx = np.linspace(0, len(frames) - 1, min(9, len(frames))).round().astype(int)
            votes = [model.classify_frame(frames[i]).label for i in idx]
            results.append(max(set(votes), key=votes.count))
        else:
            results.append(model.classify_sequence(frames).label)
    right = sum(r == label for r in results)
    return {'aciertos': right, 'total': len(results),
            'rechazados': sum(r is None for r in results),
            'confundidos': sorted({r for r in results if r not in (None, label)})}


__all__ = ['Sample', 'check_sample', 'conflicts', 'distance', 'independent_test', 'outliers']
