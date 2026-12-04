"""Entrena los números 0–9 (se hacen igual en la lámina del Minedu, 2015, p. 73). Pocos minutos en CPU.

Fotos (en una carpeta):
  digitos.zip  github.com/ardamavi/Sign-Language-Digits-Dataset   Apache-2.0   218 estudiantes
  manos.zip    ayuraj/asl-dataset (Kaggle)                        CC0 1.0      5 manos, examen aparte
  peruano.zip  cristhianegoavil/peruvian-sign-language-alphabet   MIT          posturas que no son números

Uso:  python herramientas/entrenar_numeros.py CARPETA
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

from entrenar_alfabeto import NONE, extract, guides, load, probability, summary, train
from senaviva.alphabet import DIGITS_PATH

NOT_DIGITS = set('AEGHILMNPQRSTUXY')      # letras con otra forma: sirven para rechazar


def photos(folder):
    cache = folder / 'digitos.npz'
    if not cache.is_file():
        with zipfile.ZipFile(folder / 'digitos.zip') as z:
            names = [(n, m[1]) for n in z.namelist() if (m := re.search(r'/Dataset/(\d)/[^/]+\.JPG$', n))]
        points, labels, sides = extract(folder / 'digitos.zip', names, (.3, .7), 3)
        np.savez_compressed(cache, points=points, labels=labels, sides=sides)
    with np.load(cache, allow_pickle=False) as z:
        return z['points'], z['labels'], z['sides']


def main(folder):
    folder = Path(folder)
    digits, hands, peru = photos(folder), load(folder, 'manos'), load(folder, 'peruano')
    labels = list('0123456789') + [NONE]
    is_digit, other = np.char.isdigit(hands[1]), np.isin(peru[1], list(NOT_DIGITS))
    letters = np.isin(hands[1], list(NOT_DIGITS - {'G', 'H', 'P', 'T', 'U'}))

    def index(names):
        return np.array([labels.index(n) if n in labels else len(labels) - 1 for n in names])

    x, y = np.concatenate([digits[0], peru[0][other]]), index([*digits[1], *peru[1][other]])
    models = [train(x, y, len(labels), seed=s, epochs=120, hidden=(96, 48)) for s in range(2)]
    ex, ey = hands[0][is_digit], index(hands[1][is_digit])
    report = {'personas_nuevas': summary(probability(models, ex), ey, labels, 'Números, otras 5 manos')}
    p = probability(models, hands[0][letters])
    report['letras_tomadas_por_numero'] = round(float(((p.argmax(1) < 10) & (p.max(1) > .55)).mean()), 3)
    print('Letras tomadas por número:', report['letras_tomadas_por_numero'])
    x = np.concatenate([x, ex, hands[0][letters]])
    y = np.concatenate([y, ey, np.full(letters.sum(), len(labels) - 1)])
    final = [train(x, y, len(labels), seed=10 + s, epochs=120, hidden=(96, 48)) for s in range(3)]
    names, pictures = guides(*(a[is_digit] for a in hands))
    blocks = {f'{k}{i}': np.stack([getattr(m[2], k)[i] for m in final]).astype(np.float16)
              for i in range(3) for k in 'wb'}
    np.savez_compressed(DIGITS_PATH, labels=np.array(labels), mean=np.stack([m[0] for m in final]),
                        std=np.stack([m[1] for m in final]), guide_labels=names, guides=pictures, **blocks)
    report['nota'] = 'El modelo final incluye también las 5 manos del examen.'
    DIGITS_PATH.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(DIGITS_PATH, DIGITS_PATH.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main(sys.argv[1])
