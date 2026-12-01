"""Colab (opcional): crea un paquete de ANIMACIONES de consulta desde los puntos del corpus.

Toma ejemplos reales de PUCP-DGI156 / Aprendo en Casa (CC0 1.0) ya extraídos en Drive. Se importan
como «solo consulta»: aparecen en la Guía visual y no participan en el reconocimiento.
"""
import io
import json
import sys
import uuid
import zipfile
from pathlib import Path

import numpy as np

SIGNS = ['ADIVINA', 'CASA', 'CAMINAR', 'MUJER', 'MEJOR']


def build(points, target, signs=SIGNS, per_sign=3):
    found = {name: [] for name in signs}
    for path in sorted(Path(points).glob('*.npz')):
        with np.load(path, allow_pickle=False) as z:
            for i, name in enumerate(z['labels']):
                if str(name) not in found:
                    continue
                clip = z[f'clip{i}'].astype(np.float32)[:300]
                seen = np.isfinite(clip).all(axis=(2, 3)).any(axis=1)
                if len(clip) >= 8 and seen.mean() >= .8:
                    found[str(name)].append((float(seen.mean()) * min(len(clip), 40), clip))
    entries, arrays = [], []
    for name, clips in found.items():
        best = [c for _, c in sorted(clips, key=lambda x: -x[0])[:per_sign]]
        if not best:
            continue
        files = []
        for clip in best:
            files.append(f'samples/{len(arrays):05d}.npy')
            arrays.append(clip)
        entries.append({'etiqueta': f'{name}-LSP', 'tipo': 'movimiento', 'categoria': 'referencia',
                        'origen': 'lsp', 'ejemplos': files})
    if not entries:
        raise SystemExit('No se encontraron ejemplos.')
    manifest = {'formato': 'senaviva-package', 'version_formato': 1, 'id': uuid.uuid4().hex,
                'nombre': 'Referencias del corpus PUCP', 'idioma': 'es-PE', 'lengua_de_senas': 'LSP',
                'version_minima_app': '1.0',
                'configuracion': {'entrada': 'manos-2x21x3-isotropico', 'normalizado': False},
                'procedencia': 'PUCP-DGI156 y Aprendo en Casa, https://datos.pucp.edu.pe',
                'licencia': 'CC0 1.0', 'verificacion': 'experimental', 'metricas': {}, 'senas': entries}
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=1))
        for i, clip in enumerate(arrays):
            buffer = io.BytesIO()
            np.save(buffer, clip, allow_pickle=False)
            z.writestr(f'samples/{i:05d}.npy', buffer.getvalue())
    print(target, [e['etiqueta'] for e in entries])


if __name__ == '__main__':
    from google.colab import drive, files
    drive.mount('/content/drive')
    out = '/content/Referencias_PUCP.svp'
    build('/content/drive/MyDrive/SenaViva_LSP_V2/puntos', out)
    files.download(out)
