"""Nube: de videos + subtítulos de señas (SRT) a puntos de manos. No guarda imágenes.

Uso: python extraer.py --datos CARPETA --salida landmarks [--max-otros 700]
"""
import argparse
import collections
import json
import os
import random
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ['MPLBACKEND'] = 'Agg'    # Colab hereda un valor que MediaPipe rechaza

CUE = re.compile(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)')


def gloss_of(text):
    """Glosa normalizada o None si el rótulo es ambiguo o compuesto."""
    text = unicodedata.normalize('NFC', text).upper()
    text = re.sub(r'[¿?¡!"“”.,;:]+', ' ', text)
    text = ' '.join(text.split())
    if not text or re.search(r'[/()\[\]+*]', text) or len(text) > 24:
        return None
    return text.replace(' ', '_')


def read_srt(path):
    raw = path.read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')
    cues = []
    for block in re.split(r'\r?\n\s*\r?\n', text):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            m = CUE.search(line)
            if m:
                v = [int(x) for x in m.groups()]
                start = v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000
                end = v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000
                label = gloss_of(' '.join(lines[i + 1:]))
                if label and .08 <= end - start <= 6:
                    cues.append((start, end, label))
                break
    return cues


def key(name):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', name.lower()))


def srt_rank(path):
    """Menor es mejor. None = no es un archivo de señas aisladas."""
    folder = str(path.parent).upper()
    if any(w in folder for w in ('SENTENCE', 'ORACION', 'SIGN_EN', 'REPEATED', 'SUB3')):
        return None
    if path.name.lower().startswith('en_'):
        return None
    return 0 if 'SIGN' in folder else 1


def pair_videos(root):
    """[(corpus, video, srt)] emparejando por nombre."""
    pairs = []
    for corpus in sorted(p for p in root.iterdir() if p.is_dir()):
        subtitles = {}
        for srt in sorted(corpus.rglob('*.srt')):
            rank = srt_rank(srt)
            if rank is None:
                continue
            k = key(srt.stem)
            if k not in subtitles or rank < subtitles[k][0]:
                subtitles[k] = (rank, srt)
        seen = set()
        videos = [v for v in corpus.rglob('*') if v.suffix.lower() in ('.mp4', '.mov', '.avi', '.mkv')]
        # si hay varias versiones del mismo video, la mayor es la original
        for video in sorted(videos, key=lambda p: -p.stat().st_size):
            k = key(video.stem)
            if k in subtitles and k not in seen:
                seen.add(k)
                pairs.append((corpus.name, video, subtitles[k][1]))
    return pairs


def process(job):
    corpus, video, cues, target = job
    target = Path(target)
    if target.exists():
        return str(target)
    import cv2
    import mediapipe as mp
    capture = cv2.VideoCapture(video)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    clips, labels = [], []
    cues = sorted(cues)
    position = 0
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                  min_detection_confidence=.4, min_tracking_confidence=.4) as hands:
        for start, end, label in cues:
            first, last = int(start * fps), int(end * fps) + 1
            if first < position or first - position > 3 * fps:
                capture.set(cv2.CAP_PROP_POS_FRAMES, first)
                position = first
            while position < first and capture.grab():
                position += 1
            frames = []
            while position < last:
                ok, image = capture.read()
                if not ok:
                    break
                position += 1
                h, w = image.shape[:2]
                if w > 960:
                    image = cv2.resize(image, (960, round(h * 960 / w)))
                result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                points = np.full((2, 21, 3), np.nan, np.float32)
                for slot, hand in enumerate((result.multi_hand_landmarks or [])[:2]):
                    points[slot] = [(p.x * w / h, p.y, p.z * w / h) for p in hand.landmark]
                frames.append(points)
            if frames and np.isfinite(frames).all(axis=(2, 3)).any(axis=1).sum() >= 4:
                clips.append(np.stack(frames))
                labels.append(label)
    capture.release()
    arrays = {f'clip{i}': c for i, c in enumerate(clips)}
    temp = target.with_suffix('.tmp.npz')
    np.savez_compressed(temp, labels=np.array(labels, dtype='U32'), corpus=np.array(corpus),
                        video=np.array(Path(video).stem), **arrays)
    temp.replace(target)
    return str(target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', required=True)
    ap.add_argument('--salida', required=True)
    ap.add_argument('--min-ejemplos', type=int, default=15)
    ap.add_argument('--max-otros', type=int, default=700)
    ap.add_argument('--procesos', type=int, default=2)
    args = ap.parse_args()
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    pairs = pair_videos(Path(args.datos))
    if not pairs:
        raise SystemExit('No se pudo emparejar ningún video con su SRT.')
    cues = {(c, str(v)): read_srt(s) for c, v, s in pairs}
    counts = collections.Counter(label for group in cues.values() for _, _, label in group)
    frequent = {g for g, n in counts.items() if n >= args.min_ejemplos}
    rare = [(k, cue) for k, group in cues.items() for cue in group if cue[2] not in frequent]
    chosen = collections.defaultdict(list)
    for k, cue in random.Random(0).sample(rare, min(args.max_otros, len(rare))):
        chosen[k].append(cue)
    for k, group in cues.items():
        chosen[k] += [cue for cue in group if cue[2] in frequent]
    summary = {'videos_emparejados': dict(collections.Counter(c for c, _, _ in pairs)),
               'rotulos': sum(counts.values()), 'glosas_distintas': len(counts),
               'glosas_con_minimo': len(frequent), 'mas_frecuentes': counts.most_common(50)}
    (out / 'resumen_extraccion.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                 encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'mas_frecuentes'}, ensure_ascii=False))
    jobs = [(c, v, chosen[(c, v)], str(out / f'{c}__{i:04d}.npz'))
            for i, (c, v) in enumerate(sorted(chosen)) if chosen[(c, v)]]
    with ProcessPoolExecutor(args.procesos) as pool:
        for i, name in enumerate(pool.map(process, jobs), 1):
            print(f'{i}/{len(jobs)} {Path(name).name}', flush=True)


if __name__ == '__main__':
    main()
