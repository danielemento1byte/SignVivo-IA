"""Nube: compara modelos ligeros y vocabularios pequeños sobre los puntos YA extraídos.

Protocolo fijado antes de ver resultados:
 * Se apartan videos completos como PRUEBA FINAL (~25 %); no intervienen en ninguna elección.
 * Arquitectura y vocabulario (5, 8 o 10 señas) se eligen con validación cruzada por video
   sobre los videos restantes.
 * La prueba final se evalúa una sola vez, con el modelo elegido.
 * Se excluyen de antemano señalamientos y señas que dependen sobre todo del rostro.

Uso: python mejorar.py --puntos puntos --salida modelo2
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lsp_features import DIM, STEPS, clip_features, signing_reference

OTHER = '_OTRA'
EXCLUDED = {'YO', 'TÚ', 'ÉL', 'ELLA', 'ESE', 'AHÍ', 'AH', 'SÍ', 'QUÉ', 'CÓMO', 'G-R'}
SEED = 7
ACCEPT = .65        # mínimo en validación Y en prueba final para instalar como demostración
GOAL = .85          # objetivo deseable


# ---------------------------------------------------------------- datos
def load(folder):
    data = []
    for path in sorted(Path(folder).glob('*.npz')):
        if path.name.endswith('.tmp.npz'):
            continue
        with np.load(path, allow_pickle=False) as z:
            video = f'{z["corpus"]}/{z["video"]}'
            clips = [z[f'clip{i}'] for i in range(len(z['labels']))]
            if not clips:
                continue
            reference = signing_reference(clips)
            data += [{'x': c, 'label': str(n), 'video': video, 'ref': reference}
                     for c, n in zip(clips, z['labels'])]
    return data


def diagnose(data):
    per_video = {}
    for d in data:
        v = per_video.setdefault(d['video'], {'clips': 0, 'cuadros': [], 'con_mano': [], 'dos': []})
        present = np.isfinite(d['x']).all(axis=(2, 3))
        v['clips'] += 1
        v['cuadros'].append(len(d['x']))
        v['con_mano'].append(float(present.any(axis=1).mean()))
        v['dos'].append(float(present.all(axis=1).mean()))
    return {k: {'clips': v['clips'], 'cuadros_mediana': float(np.median(v['cuadros'])),
                'fraccion_con_mano': round(float(np.mean(v['con_mano'])), 3),
                'fraccion_dos_manos': round(float(np.mean(v['dos'])), 3)}
            for k, v in per_video.items()}


def augment(clip, rng, centre):
    a = clip.copy()
    origin = np.asarray(centre[:2], np.float32)    # gira y escala alrededor del espacio de señas
    angle = rng.uniform(-.22, .22)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, s], [-s, c]], np.float32)
    a[..., :2] = (a[..., :2] - origin) @ turn * rng.uniform(.85, 1.15, 2) + origin
    a[..., :2] += rng.normal(0, .008, 2)       # desplaza la seña completa
    a += rng.normal(0, .003, a.shape).astype(np.float32)
    n = len(a)
    if n >= 8:
        lo, hi = rng.integers(0, n // 6 + 1), n - rng.integers(0, n // 6 + 1)
        t = np.linspace(0, 1, max(hi - lo, 6)) ** rng.uniform(.75, 1.33)
        idx = np.clip(lo + np.round(t * (hi - lo - 1)).astype(int), 0, n - 1)
        idx = idx[rng.random(len(idx)) > .08] if len(idx) > 10 else idx
        if np.isfinite(a[idx]).all(axis=(2, 3)).any(axis=1).sum() >= 4:
            a = a[idx]
    return a


class Cache:
    """Calcula una vez las entradas originales y 8 variantes aumentadas de cada seña."""

    def __init__(self, data, variants=8):
        rng = np.random.default_rng(SEED)
        zero = np.zeros((STEPS, DIM), np.float32)
        self.sets = {}
        same = collections.defaultdict(list)
        for d in data:
            same[d['video']].append(d['x'])
        for location in (True, False):
            tables = []
            for v in range(variants + 1):
                rows = []
                for d in data:
                    ref = d['ref'] if location else None
                    clip = d['x'] if v == 0 else augment(d['x'], rng, d['ref'] or (0, 0))
                    if v and location:   # en la app la referencia nace de pocas señas recientes
                        others = rng.integers(0, len(same[d['video']]), int(rng.integers(0, 8)))
                        if rng.random() < .6:
                            ref = signing_reference([clip] + [same[d['video']][i] for i in others])
                    x = clip_features(clip, ref)
                    if x is None:
                        x = clip_features(d['x'], ref)
                    rows.append(zero if x is None else x)
                tables.append(torch.from_numpy(np.stack(rows)))
            self.sets[location] = (tables[0], torch.stack(tables[1:]))


# ---------------------------------------------------------------- modelos
class Normalise(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(DIM))
        self.register_buffer('inverse', torch.ones(DIM))

    def forward(self, x):
        return ((x - self.mean) * self.inverse).clamp(-6, 6)


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(.3), nn.Conv1d(width, width, 1))

    def forward(self, x):
        return x + self.body(x)


class TCN(nn.Module):
    def __init__(self, classes, width=64):
        super().__init__()
        self.norm = Normalise()
        self.encoder = nn.Sequential(nn.Dropout(.2), nn.Conv1d(DIM, width, 1), nn.GELU(),
                                     Block(width, 1), Block(width, 2), Block(width, 4))
        self.head = nn.Sequential(nn.Dropout(.4), nn.Linear(2 * width, classes))

    def forward(self, x):
        h = self.encoder(self.norm(x).transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1))


class GRU(nn.Module):
    def __init__(self, classes, width=64):
        super().__init__()
        self.norm = Normalise()
        self.encoder = nn.ModuleList([
            nn.Sequential(nn.Dropout(.2), nn.Linear(DIM, width), nn.GELU()),
            nn.GRU(width, width, 2, batch_first=True, dropout=.3, bidirectional=True)])
        self.head = nn.Sequential(nn.Dropout(.4), nn.Linear(4 * width, classes))

    def forward(self, x):
        h = self.encoder[1](self.encoder[0](self.norm(x)))[0]
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))


class MLP(nn.Module):
    """Resumen por tramos: media global y de cada tercio."""

    def __init__(self, classes, width=96):
        super().__init__()
        self.norm = Normalise()
        self.encoder = nn.Sequential(nn.Dropout(.3), nn.Linear(4 * DIM, width), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(.5), nn.Linear(width, classes))

    def forward(self, x):
        x = self.norm(x)
        third = STEPS // 3
        parts = [x.mean(1), x[:, :third].mean(1), x[:, third:2 * third].mean(1), x[:, 2 * third:].mean(1)]
        return self.head(self.encoder(torch.cat(parts, 1)))


MODELS = {'tcn': TCN, 'gru': GRU, 'mlp': MLP}
CANDIDATES = {  # nombre: (red, usa ubicación, preentrena con todas las glosas)
    'mlp_ubicacion': ('mlp', True, False),
    'tcn_sin_ubicacion': ('tcn', False, False),
    'tcn_ubicacion': ('tcn', True, False),
    'gru_ubicacion': ('gru', True, False),
    'tcn_preentrenada': ('tcn', True, True),
}


def train_net(net, x0, xa, idx, y, epochs, device, lr=2e-3, valid=None):
    idx_t = torch.as_tensor(idx)
    target = torch.as_tensor(y, dtype=torch.long)
    counts = np.bincount(y, minlength=int(y.max()) + 1)
    classes = net.head[-1].out_features
    weight = torch.ones(classes)
    weight[:len(counts)] = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=(weight / weight.mean()).to(device), label_smoothing=.08)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.06)
    steps = max(1, math.ceil(len(idx) / 32))
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=.15)
    variants = xa[:, idx_t].to(device)
    target = target.to(device)
    best, state, best_epoch, wait = -1., None, epochs, 0
    for epoch in range(1, epochs + 1):
        net.train()
        pick = torch.randint(0, len(variants), (len(idx),), device=device)
        batch_x = variants[pick, torch.arange(len(idx), device=device)]
        order = torch.randperm(len(idx), device=device)
        for s in range(steps):
            b = order[s * 32:(s + 1) * 32]
            xb, yb = batch_x[b], target[b]
            if len(b) > 1:                     # mezcla de ejemplos (mixup)
                lam = float(np.random.beta(.3, .3))
                j = torch.randperm(len(b), device=device)
                out = net(lam * xb + (1 - lam) * xb[j])
                loss = lam * loss_fn(out, yb) + (1 - lam) * loss_fn(out, yb[j])
            else:
                loss = loss_fn(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            schedule.step()
        if valid is not None:
            net.eval()
            with torch.no_grad():
                score = recall(valid[1], net(valid[0]).argmax(1).cpu().numpy())
            if epoch >= 20 and score > best:
                best, state, best_epoch, wait = score, copy.deepcopy(net.state_dict()), epoch, 0
            elif epoch >= 20:
                wait += 1
                if wait >= 30:
                    break
    if state:
        net.load_state_dict(state)
    return net.eval(), best_epoch


def recall(truth, pred):
    return float(np.mean([(pred[truth == c] == c).mean() for c in np.unique(truth)]))


def build(name, cache, data, train_idx, y, classes, device, epochs, seed, valid_idx=None):
    kind, location, pretrain = CANDIDATES[name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    x0, xa = cache.sets[location]
    net = MODELS[kind](classes).to(device)
    stack = xa[:, torch.as_tensor(train_idx)].reshape(-1, DIM)
    net.norm.mean.copy_(stack.mean(0))
    net.norm.inverse.copy_(1 / stack.std(0).clamp(min=.08))
    if pretrain:     # aprende a distinguir TODAS las glosas de los mismos videos de entrenamiento
        videos = {data[i]['video'] for i in train_idx}
        pool = [i for i, d in enumerate(data) if d['video'] in videos]
        counts = collections.Counter(data[i]['label'] for i in pool)
        names = sorted(n for n, c in counts.items() if c >= 4)
        pool = [i for i in pool if counts[data[i]['label']] >= 4]
        big = MODELS[kind](len(names)).to(device)
        big.norm.load_state_dict(net.norm.state_dict())
        train_net(big, x0, xa, pool, np.array([names.index(data[i]['label']) for i in pool]),
                  max(epochs // 2, 10), device)
        net.encoder.load_state_dict(big.encoder.state_dict())
    valid = None
    if valid_idx is not None and len(valid_idx):
        valid = (x0[torch.as_tensor(valid_idx)].to(device), y[valid_idx])
    net, epoch = train_net(net, x0, xa, train_idx, y[train_idx], epochs, device,
                           lr=1.5e-3 if pretrain else 2e-3, valid=valid)
    return net, epoch


def predict(net, x, device):
    with torch.no_grad():
        return net(x.to(device)).softmax(1).cpu().numpy()


# ---------------------------------------------------------------- puntos de control
class Checkpoints:
    """Cada entrenamiento terminado se guarda; al repetir la ejecución se recupera.

    La huella incluye datos, código y parámetros: si algo cambia, no se reutiliza.
    """

    def __init__(self, folder, data, *settings):
        self.folder = Path(folder) if folder else None
        base = hashlib.sha256()
        base.update(Path(__file__).read_bytes())
        base.update((Path(__file__).parent / 'lsp_features.py').read_bytes()
                    if (Path(__file__).parent / 'lsp_features.py').is_file() else b'')
        base.update(repr(settings).encode())
        for d in data:
            base.update(f'{d["label"]}|{d["video"]}|{len(d["x"])};'.encode())
        self.base = base.hexdigest()
        self.reused = 0
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)

    def path(self, *key):
        name = hashlib.sha256((self.base + repr(key)).encode()).hexdigest()[:24]
        return self.folder / f'{name}.pt' if self.folder else None

    def load(self, *key):
        path = self.path(*key)
        if path is None or not path.is_file():
            return None
        try:
            value = torch.load(path, map_location='cpu', weights_only=True)
        except Exception as exc:             # archivo a medias: se vuelve a entrenar
            print('punto de control ilegible:', type(exc).__name__)
            return None
        self.reused += 1
        return value

    def save(self, value, *key):
        path = self.path(*key)
        if path is not None:
            temp = path.with_suffix('.tmp')
            torch.save(value, temp)
            temp.replace(path)


# ---------------------------------------------------------------- protocolo
def group_split(videos, labels, wanted, fraction, rng, tries=400):
    """Elige videos de prueba cubriendo todas las señas pedidas (sin mirar resultados)."""
    names = sorted(set(videos))
    pool = [v for v in names if not v.startswith('aec/')]    # AEC (2 videos) se queda en desarrollo
    best = None
    for _ in range(tries):
        chosen = set(rng.choice(pool, max(2, round(fraction * len(names))), replace=False))
        share = []
        for w in wanted:
            total = (labels == w).sum()
            share.append(np.isin(videos[labels == w], list(chosen)).sum() / max(total, 1))
        score = -float(np.mean(np.abs(np.array(share) - fraction))) - 10 * sum(s == 0 for s in share)
        if best is None or score > best[0]:
            best = (score, chosen)
    return np.isin(videos, list(best[1]))


def folds_by_group(groups, k):
    sizes = collections.Counter(groups)
    fold_of, load_ = {}, np.zeros(k)
    for group, n in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])):
        f = int(load_.argmin())
        fold_of[group] = f
        load_[f] += n
    return np.array([fold_of[g] for g in groups])


def cross_validate(name, cache, data, dev, y, videos, classes, device, epochs, k, saved, vocabulary):
    """Predicciones fuera de partición sobre desarrollo."""
    fold = folds_by_group(videos[dev], k)
    prob = np.zeros((len(y), classes), np.float32)
    used = []
    for f in range(k):
        test, rest = dev[fold == f], dev[fold != f]
        inner = folds_by_group(videos[rest], 6)
        train, valid = rest[inner != 0], rest[inner == 0]
        key = ('cv', name, tuple(vocabulary), f)
        done = saved.load(*key)
        if done is None:
            net, epoch = build(name, cache, data, train, y, classes, device, epochs, SEED + f, valid)
            out = predict(net, cache.sets[CANDIDATES[name][1]][0][torch.as_tensor(test)], device)
            done = {'prob': torch.from_numpy(out), 'epoch': int(epoch)}
            saved.save(done, *key)
            print(f'  {name} · {len(vocabulary)} señas · partición {f + 1}/{k} lista', flush=True)
        prob[test] = done['prob'].numpy()
        used.append(done['epoch'])
    return prob, int(np.median(used))


def scores(prob, y, idx, vocabulary_size):
    """Métricas solo sobre las señas del vocabulario (índices < vocabulary_size)."""
    known = idx[y[idx] < vocabulary_size]
    pred = prob[known][:, :vocabulary_size].argmax(1)
    truth = y[known]
    return {'n': int(len(known)), 'exactitud': float((pred == truth).mean()),
            'recall_macro': recall(truth, pred)}


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 3), round(centre + half, 3)]


def rejection(prob, y, idx, size, threshold):
    p, truth = prob[idx], y[idx]
    pred = p.argmax(1)
    accepted = (p.max(1) >= threshold) & (pred < size)
    known = truth < size
    return {'umbral': round(float(threshold), 2),
            'cobertura_senas': round(float(accepted[known].mean()), 3) if known.any() else None,
            'precision_aceptadas': round(float((pred == truth)[accepted].mean()), 3) if accepted.any() else None,
            'falsas_en_otras': round(float(accepted[~known].mean()), 3) if (~known).any() else None}


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x).softmax(1) for n in self.nets]).mean(0).clamp(min=1e-8).log()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--puntos', required=True)
    ap.add_argument('--salida', required=True)
    ap.add_argument('--epocas', type=int, default=90)
    ap.add_argument('--particiones', type=int, default=5)
    ap.add_argument('--candidatos', type=int, default=24)
    ap.add_argument('--tamanos', default='5,8,10')
    ap.add_argument('--estado', help='carpeta persistente para puntos de control')
    args = ap.parse_args()
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    started = time.time()
    data = load(args.puntos)
    diagnosis = diagnose(data)
    (out / 'diagnostico.json').write_text(json.dumps(diagnosis, ensure_ascii=False, indent=1),
                                          encoding='utf-8')
    for video, d in diagnosis.items():
        print(video, d)
    labels = np.array([d['label'] for d in data])
    videos = np.array([d['video'] for d in data])
    counts = collections.Counter(labels)
    spread = {n: len(set(videos[labels == n])) for n in counts}
    candidates = [n for n, c in counts.most_common()
                  if n not in EXCLUDED and c >= 24 and spread[n] >= 5][:args.candidatos]
    sizes = [int(s) for s in args.tamanos.split(',') if int(s) <= len(candidates)]
    if not sizes:
        raise SystemExit('Datos insuficientes para un vocabulario.')
    rng = np.random.default_rng(SEED)
    is_test = group_split(videos, labels, candidates, .25, rng)
    dev_all, test_all = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    print(f'clips {len(data)} | candidatas {len(candidates)} | videos prueba {len(set(videos[test_all]))} '
          f'de {len(set(videos))} | {device}', flush=True)
    saved = Checkpoints(args.estado, data, args.epocas, args.particiones, args.candidatos, args.tamanos)
    cache = Cache(data)
    print(f'entradas listas en {time.time() - started:.0f} s', flush=True)

    def task(vocabulary):
        """Etiquetas y submuestra de 'otras' para un vocabulario."""
        size = len(vocabulary)
        y = np.array([vocabulary.index(n) if n in vocabulary else size for n in labels], np.int64)
        limit = max(int(2 * np.median([counts[n] for n in vocabulary])), 60)
        r = np.random.default_rng(SEED)

        others = dev_all[y[dev_all] == size]       # en prueba se conservan todas las 'otras'
        keep = r.permutation(others)[:limit]
        dev = np.sort(np.concatenate([dev_all[y[dev_all] < size], keep]))
        return y, dev, test_all, size

    # 1) comparación de modelos con las candidatas (solo desarrollo)
    y, dev, _, size = task(candidates)
    comparison, ranking = {}, {}
    for name in CANDIDATES:
        prob, _ = cross_validate(name, cache, data, dev, y, videos, size + 1, device,
                                 args.epocas, args.particiones, saved, candidates)
        comparison[name] = {k: round(v, 3) for k, v in scores(prob, y, dev, size).items()}
        pred = prob[:, :size].argmax(1)
        ranking[name] = {n: float((pred[dev][y[dev] == i] == i).mean()) if (y[dev] == i).any() else 0.
                         for i, n in enumerate(candidates)}
        print(name, comparison[name], f'({time.time() - started:.0f} s)', flush=True)
    chosen = max(comparison, key=lambda n: comparison[n]['recall_macro'])
    # señas más reconocibles según la media de los dos mejores modelos
    top = sorted(comparison, key=lambda n: -comparison[n]['recall_macro'])[:2]
    order = sorted(candidates, key=lambda n: -(np.mean([ranking[m][n] for m in top])
                                               + .0005 * counts[n]))
    print('modelo elegido:', chosen, '| orden de señas:', order[:12], flush=True)

    # 2) vocabularios pequeños, de nuevo con validación sobre desarrollo
    options = {}
    for k in sizes:
        vocabulary = order[:k]
        y, dev, _, size = task(vocabulary)
        prob, epochs = cross_validate(chosen, cache, data, dev, y, videos, size + 1, device,
                                      args.epocas, args.particiones, saved, vocabulary)
        options[k] = {'vocabulario': vocabulary, 'epocas': epochs,
                      **{n: round(v, 3) for n, v in scores(prob, y, dev, size).items()},
                      'curva': [rejection(prob, y, dev, size, t) for t in np.arange(.3, .91, .05)]}
        print(k, 'señas', {n: v for n, v in options[k].items() if n != 'curva'}, flush=True)
    # el mayor vocabulario que alcanza el objetivo; si ninguno, el de mejor recall
    reach = [k for k in sizes if options[k]['recall_macro'] >= GOAL]
    k = max(reach) if reach else max(sizes, key=lambda s: (options[s]['recall_macro'], s))
    vocabulary, curve = options[k]['vocabulario'], options[k]['curva']
    good = [c for c in curve if c['precision_aceptadas'] and c['precision_aceptadas'] >= .8
            and c['cobertura_senas'] >= .3]
    threshold = (good[0] if good else max(curve, key=lambda c: (c['precision_aceptadas'] or 0)
                 * math.sqrt(c['cobertura_senas'] or 0)))['umbral']

    # 3) modelo final (3 semillas) entrenado en desarrollo y UNA evaluación en prueba
    y, dev, test, size = task(vocabulary)
    nets = []
    for s in range(3):
        key = ('final', chosen, tuple(vocabulary), s)
        state = saved.load(*key)
        if state is None:
            net = build(chosen, cache, data, dev, y, size + 1, device,
                        max(options[k]['epocas'], 40), SEED + 100 + s)[0]
            saved.save(net.state_dict(), *key)
            print(f'  modelo final {s + 1}/3 listo', flush=True)
        else:
            net = MODELS[CANDIDATES[chosen][0]](size + 1)
            net.load_state_dict(state)
        nets.append(net.to(device).eval())
    final = Ensemble(nets).eval()
    location = CANDIDATES[chosen][1]
    x0 = cache.sets[location][0]
    prob = np.zeros((len(y), size + 1), np.float32)
    prob[test] = np.exp(final(x0[torch.as_tensor(test)].to(device)).detach().cpu().numpy())
    result = scores(prob, y, test, size)
    pred = prob[:, :size].argmax(1)
    known = test[y[test] < size]
    confusion = [[int(((y[known] == i) & (pred[known] == j)).sum()) for j in range(size)]
                 for i in range(size)]
    cold = prob.copy()              # arranque de la app: la referencia sale de la propia seña
    inputs = []
    for i in test:
        x = clip_features(data[i]['x'], signing_reference([data[i]['x']]) if location else None)
        inputs.append(np.zeros((STEPS, DIM), np.float32) if x is None else x)
    cold[test] = np.exp(final(torch.from_numpy(np.stack(inputs)).to(device)).detach().cpu().numpy())
    first = scores(cold, y, test, size)
    metrics = {
        'protocolo': 'videos de prueba apartados antes de elegir modelo y vocabulario; '
                     'no garantiza personas distintas',
        'clips_totales': len(data), 'videos': len(set(videos)),
        'videos_prueba': sorted(set(videos[test])),
        'excluidas_de_antemano': sorted(EXCLUDED), 'candidatas': candidates,
        'comparacion_modelos_desarrollo': comparison, 'modelo_elegido': chosen,
        'vocabularios_desarrollo': {str(s): {n: v for n, v in o.items() if n != 'curva'}
                                    for s, o in options.items()},
        'nota_seleccion': 'las cifras de desarrollo son optimistas porque se usaron para elegir; '
                          'la referencia es la prueba final',
        'vocabulario': vocabulary,
        'validacion': {n: options[k][n] for n in ('n', 'exactitud', 'recall_macro')},
        'prueba_final': {**{n: round(v, 3) for n, v in result.items()},
                         'intervalo95_exactitud': wilson(result['exactitud'], result['n']),
                         'azar': round(1 / size, 3),
                         'rechazo': rejection(prob, y, test, size, threshold),
                         'por_clase': {n: {'n': int((y[known] == i).sum()),
                                           'recall': round(float((pred[known][y[known] == i] == i).mean()), 3)
                                           if (y[known] == i).any() else None}
                                       for i, n in enumerate(vocabulary)},
                         'confusion': confusion,
                         'sin_historial': {n: round(v, 3) for n, v in first.items()}},
        'objetivo_85_alcanzado': bool(result['exactitud'] >= GOAL),
        'segundos': round(time.time() - started),
        'entrenamientos_recuperados': saved.reused,
    }
    metrics['aceptado'] = bool(options[k]['recall_macro'] >= ACCEPT and result['exactitud'] >= ACCEPT
                               and result['recall_macro'] >= ACCEPT - .05)
    final = final.cpu()
    sample = x0[torch.as_tensor(test[:8])]
    torch.save(final.state_dict(), out / 'checkpoint.pt')
    torch.onnx.export(final, sample[:1], str(out / 'modelo_lsp.onnx'), input_names=['clip'],
                      output_names=['logits'], dynamic_axes={'clip': {0: 'n'}, 'logits': {0: 'n'}},
                      opset_version=17, dynamo=False)
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(out / 'modelo_lsp.onnx'), providers=['CPUExecutionProvider'])
        with torch.no_grad():
            metrics['diferencia_onnx'] = float(np.abs(
                session.run(None, {'clip': sample.numpy()})[0] - final(sample).numpy()).max())
    except ImportError:
        pass
    (out / 'etiquetas.json').write_text(json.dumps(
        {'version': 2, 'etiquetas': vocabulary + [OTHER], 'umbral': threshold, 'pasos': STEPS,
         'dimension': DIM, 'ubicacion': location, 'aceptado': metrics['aceptado'],
         'exactitud': metrics['prueba_final']['exactitud'],
         'corpus': 'PUCP-DGI156 y Aprendo en Casa (CC0 1.0)'}, ensure_ascii=False, indent=1),
        encoding='utf-8')
    (out / 'metricas.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                                       encoding='utf-8')
    print(json.dumps({n: v for n, v in metrics.items() if n not in ('candidatas',)},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
