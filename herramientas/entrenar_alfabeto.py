"""Entrena el alfabeto manual peruano con NumPy (pocos minutos en CPU, sin GPU ni Internet).

Conjuntos de fotos que se usan (bájalos de Kaggle con su nombre y ponlos en una carpeta):
  peruano.zip  cristhianegoavil/peruvian-sign-language-alphabet   licencia MIT     24 letras peruanas
  manos.zip    ayuraj/asl-dataset                                  CC0 1.0          5 manos distintas
  calle.zip    danrasband/asl-alphabet-test                        CC0 1.0          otra persona, lugares reales

Los dos últimos son del alfabeto estadounidense: solo se aprovechan las letras que se hacen igual en
Perú, según la lámina oficial del Minedu (2015). «calle» se reserva como examen y solo después de medir
se suma al modelo final.

Uso:  python herramientas/entrenar_alfabeto.py CARPETA
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from senaviva.alphabet import FINGERS, NONE, PATH, hand_scale, letter_features, normalise  # noqa: E402

# estadounidense -> peruano, solo posturas iguales; «2»=V, «3»=K abierta, «0»=O, «1»=D, «6»=W, «9»=F
EQUAL = {c: c for c in 'ABCDEFGHIKLMNOQRSVWXY'} | {'2': 'V', '3': 'K', '0': 'O', '1': 'D', '6': 'W', '9': 'F'}
NOT_LETTERS = {c: NONE for c in '4578'}
TEST_LETTERS = 'ABCEFGHIKLMNOQRSVWXY'


# ---------------------------------------------------------------- fotos -> puntos
def extract(path, names, pads, resize=0):
    """Puntos [N,21,3] isotrópicos de cada foto; `names`: [(archivo del zip, letra)]."""
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(2)
    tools = [mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=c)
             for c in (.3, .1)]
    points, labels, sides = [], [], []
    with zipfile.ZipFile(path) as z:
        for n, (name, letter) in enumerate(names):
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)
            if image is None:
                continue
            if resize:
                image = cv2.resize(image, None, fx=resize, fy=resize, interpolation=cv2.INTER_CUBIC)
            for k in range(2 * len(pads)):
                m = int(max(image.shape[:2]) * pads[k % len(pads)])
                big = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_REPLICATE) if m else image
                h, w = big.shape[:2]
                found = tools[k // len(pads)].process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
                if found.multi_hand_landmarks:
                    points.append([(q.x * w, q.y * h, q.z * w) for q in found.multi_hand_landmarks[0].landmark])
                    labels.append(letter)
                    sides.append(found.multi_handedness[0].classification[0].label)
                    break
            if n % 500 == 499:
                print(f'  {Path(path).name}: {n + 1}/{len(names)}', flush=True)
    return np.array(points, np.float32) / 100, np.array(labels), np.array(sides)


def load(folder, name):
    """Puntos del conjunto; se guardan junto al zip para no repetir la extracción."""
    cache = folder / f'{name}.npz'
    if not cache.is_file():
        archive = folder / f'{name}.zip'
        with zipfile.ZipFile(archive) as z:
            if name == 'peruano':
                rows = csv.DictReader(io.StringIO(z.read('data/labels.csv').decode('utf-8')))
                names = [('data/images/' + r['image'], r['label']) for r in rows]
            elif name == 'manos':
                names = [(m.group(0), m.group(1).upper()) for m in
                         (re.match(r'asl_dataset/([0-9a-z])/hand\d_[^/]+\.jpe?g$', i.filename) for i in z.infolist())
                         if m]
            else:
                names = [(m.group(0), m.group(1)) for m in
                         (re.match(r'([A-Z])/[^/]+\.jpg$', i.filename) for i in z.infolist()) if m]
        print(f'Extrayendo puntos de {archive.name} ({len(names)} fotos)…', flush=True)
        points, labels, sides = extract(archive, names, (0, .25) if name == 'calle' else (.3, .7), 2 if name == 'calle' else 0)
        np.savez_compressed(cache, points=points, labels=labels, sides=sides)
    with np.load(cache, allow_pickle=False) as z:
        return z['points'], z['labels'], z['sides']


# ---------------------------------------------------------------- red
def augment(hands, rng, strength=1.):
    """Otras manos, ángulos y zurdos: una variante nueva de cada ejemplo."""
    a = np.asarray(hands, np.float32)
    n = len(a)
    a = (a - a[:, :1]) / hand_scale(a)[:, None, None]
    a[rng.random(n) < .5, :, 0] *= -1
    for f in FINGERS:                                   # proporciones de cada dedo
        k = rng.normal(1, .08 * strength, (n, 1, 1)).astype(np.float32)
        a[:, f[1:]] = a[:, f[:1]] + (a[:, f[1:]] - a[:, f[:1]]) * k
    x, y, z = (rng.normal(0, s * strength, n) for s in (.16, .26, .14))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    o, i = np.zeros(n), np.ones(n)
    turn = (np.stack([cz, -sz, o, sz, cz, o, o, o, i], 1).reshape(n, 3, 3)
            @ np.stack([cy, o, sy, o, i, o, -sy, o, cy], 1).reshape(n, 3, 3)
            @ np.stack([i, o, o, o, cx, -sx, o, sx, cx], 1).reshape(n, 3, 3))
    a = np.einsum('nij,nkj->nki', turn, a).astype(np.float32)
    a *= rng.normal(1, .05 * strength, (n, 1, 3)).astype(np.float32)
    a[..., 2] *= rng.uniform(.6, 1.4, (n, 1)).astype(np.float32)      # la profundidad es dudosa
    for f in FINGERS:                                   # cada dedo puede quedar algo distinto
        a[:, f[2:]] += rng.normal(0, .045 * strength, (n, 1, 3)).astype(np.float32)
    return a + rng.normal(0, .02 * strength, a.shape).astype(np.float32)


class Net:
    """Perceptrón de dos capas ocultas con Adam, escrito en NumPy."""

    def __init__(self, dims, seed):
        self.rng = np.random.default_rng(seed)
        self.w = [self.rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(dims, dims[1:])]
        self.b = [np.zeros(b, np.float32) for b in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.w + self.b]
        self.v = [np.zeros_like(p) for p in self.w + self.b]
        self.t = 0

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
        return x

    def step(self, x, target, lr, drop=.25, decay=2e-4):
        acts, masks = [x], []
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = acts[-1] @ w + b
            if i < len(self.w) - 1:
                mask = (self.rng.random(x.shape) > drop).astype(np.float32) / (1 - drop)
                masks.append(mask)
                x = np.maximum(x, 0) * mask
            acts.append(x)
        e = np.exp(x - x.max(1, keepdims=True))
        grad = (e / e.sum(1, keepdims=True) - target) / len(x)
        gw, gb = [None] * len(self.w), [None] * len(self.w)
        for i in range(len(self.w) - 1, -1, -1):
            gw[i] = acts[i].T @ grad + decay * self.w[i]
            gb[i] = grad.sum(0)
            if i:
                grad = (grad @ self.w[i].T) * masks[i - 1] * (acts[i] > 0)
        self.t += 1
        for k, (p, g) in enumerate(zip(self.w + self.b, gw + gb)):
            self.m[k] = .9 * self.m[k] + .1 * g
            self.v[k] = .999 * self.v[k] + .001 * g * g
            p -= lr * (self.m[k] / (1 - .9 ** self.t)) / (np.sqrt(self.v[k] / (1 - .999 ** self.t)) + 1e-7)


def train(points, y, classes, seed=0, epochs=220, hidden=(192, 96), smooth=.06):
    rng = np.random.default_rng(seed)
    probe = letter_features(np.concatenate([augment(points, rng) for _ in range(4)]))
    mean, std = probe.mean(0), np.maximum(probe.std(0), .05)
    net = Net((probe.shape[1], *hidden, classes), seed)
    weight = 1 / np.maximum(np.bincount(y, minlength=classes), 1)[y]
    weight /= weight.sum()
    target = np.full((classes, classes), smooth / (classes - 1), np.float32)
    np.fill_diagonal(target, 1 - smooth)
    steps = max(len(y) // 192, 1)
    for epoch in range(epochs):
        pick = rng.choice(len(y), 192 * steps, p=weight)
        x = np.clip((letter_features(augment(points[pick], rng)) - mean) / std, -6, 6)
        lr = 1e-3 * (1 + np.cos(np.pi * epoch / epochs)) + 2e-5
        for s in range(steps):
            b = slice(s * 192, (s + 1) * 192)
            net.step(x[b], target[y[pick[b]]], lr)
    return mean.astype(np.float32), std.astype(np.float32), net


def probability(models, points):
    f, total = letter_features(points), 0
    for mean, std, net in models:
        logits = net.forward(np.clip((f - mean) / std, -6, 6))
        e = np.exp(logits - logits.max(1, keepdims=True))
        total = total + e / e.sum(1, keepdims=True)
    return total / len(models)


def summary(prob, y, labels, name):
    pred = prob.argmax(1)
    recall = {l: float((pred[y == i] == i).mean()) for i, l in enumerate(labels) if (y == i).any()}
    pairs = {}
    for a, b in zip(y[pred != y], pred[pred != y]):
        pairs[f'{labels[a]}→{labels[b]}'] = pairs.get(f'{labels[a]}→{labels[b]}', 0) + 1
    out = {'fotos': int(len(y)), 'letras': len(recall), 'acierto': round(float((pred == y).mean()), 3),
           'entre_las_3': round(float((np.argsort(-prob, 1)[:, :3] == y[:, None]).any(1).mean()), 3),
           'por_letra': {k: round(v, 2) for k, v in recall.items()},
           'confusiones': dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:8])}
    print(f'{name}: {out["acierto"]:.1%} de {out["letras"]} letras (correcta entre las 3 primeras: '
          f'{out["entre_las_3"]:.1%}) | {out["confusiones"]}', flush=True)
    return out


def guides(points, labels, sides):
    """Ejemplo más representativo de cada letra, como mano derecha vista en el espejo."""
    canonical = points.copy()
    canonical[sides == 'Left', :, 0] *= -1
    names, hands = [], []
    for letter in sorted(set(labels.tolist())):
        own = np.stack([normalise(p) for p in canonical[labels == letter]])
        flat = own[:, :, :2].reshape(len(own), -1)
        distance = np.linalg.norm(flat[:, None] - flat[None], axis=2)
        names.append(letter)
        hands.append(own[int(np.median(distance, axis=1).argmin())])
    return np.array(names), np.array(hands, np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('carpeta', type=Path)
    ap.add_argument('--examen', type=Path, help='.npz opcional (points, labels) que nunca entra al modelo')
    args = ap.parse_args()
    peru, hands, street = (load(args.carpeta, n) for n in ('peruano', 'manos', 'calle'))
    labels = sorted(set(peru[1].tolist())) + [NONE]
    index = {l: i for i, l in enumerate(labels)}

    def equal(data, mapping):
        keep = np.isin(data[1], list(mapping))
        return data[0][keep], np.array([index[mapping[l]] for l in data[1][keep]])

    px, py = peru[0], np.array([index[l] for l in peru[1]])
    hx, hy = equal(hands, EQUAL | NOT_LETTERS)
    sx, sy = equal(street, {c: c for c in TEST_LETTERS})
    print(f'Entrenamiento: {len(px)} peruanas + {len(hx)} de otras 5 manos', flush=True)
    report = {}
    models = [train(np.concatenate([px, hx]), np.concatenate([py, hy]), len(labels), seed=s) for s in range(3)]
    report['persona_nueva_lugares_reales'] = summary(probability(models, sx), sy, labels, 'Persona nueva, lugares reales')
    if args.examen:
        with np.load(args.examen, allow_pickle=False) as z:
            ex, el = z['points'], np.array([index[l] for l in z['labels']])
        report['examen_peruano_4800_fotos'] = summary(probability(models, ex), el, labels, 'Examen de fotos peruanas')
    print('Modelo final (incluye también a la persona del examen «calle»)…', flush=True)
    x, y = np.concatenate([px, hx, sx]), np.concatenate([py, hy, sy])
    final = [train(x, y, len(labels), seed=10 + s) for s in range(4)]
    names, pictures = guides(*peru)
    blocks = {f'w{i}': np.stack([m[2].w[i] for m in final]).astype(np.float16) for i in range(3)}
    blocks |= {f'b{i}': np.stack([m[2].b[i] for m in final]).astype(np.float16) for i in range(3)}
    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PATH, labels=np.array(labels), mean=np.stack([m[0] for m in final]).astype(np.float32),
                        std=np.stack([m[1] for m in final]).astype(np.float32), guide_labels=names, guides=pictures,
                        **blocks)
    report |= {'letras': labels[:-1], 'tamaño_kb': round(PATH.stat().st_size / 1024),
               'nota': 'Las cifras son del modelo entrenado SIN la persona «calle»; el final la incluye. '
                       'El examen peruano puede compartir manos con el entrenamiento.'}
    (PATH.with_suffix('.json')).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(PATH, report['tamaño_kb'], 'KB')


if __name__ == '__main__':
    main()
