"""Instala en la aplicación el resultado descargado de Colab (senaviva_lsp.zip).

Uso:  python herramientas/importar_modelo.py RUTA\\senaviva_lsp.zip [--forzar]
"""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from senaviva.lsp_model import LSPModel  # noqa: E402

ALLOWED = ('modelo_lsp.onnx', 'etiquetas.json', 'metricas.json', 'registro.txt',
           'resumen_extraccion.json', 'descarga.json', 'diagnostico.json')
LIMIT = 30_000_000


def install(archive, target=ROOT / 'modelos' / 'lsp', force=False):
    """Copia solo archivos esperados; valida antes de reemplazar nada."""
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(archive) as z:
        folder = Path(temp)
        for info in z.infolist():
            if info.filename in ALLOWED and info.file_size <= LIMIT:
                (folder / info.filename).write_bytes(z.read(info))
        if not (folder / 'modelo_lsp.onnx').is_file():
            log = folder / 'registro.txt'
            tail = log.read_text(encoding='utf-8', errors='replace')[-2500:] if log.is_file() else ''
            raise SystemExit('El zip no trae modelo. Final del registro:\n' + tail)
        model = LSPModel(folder)
        if not model.accepted and not force:
            raise SystemExit(f'El modelo no superó el criterio mínimo (exactitud {model.accuracy:.0%}); '
                             'no se instaló.')
        target.mkdir(parents=True, exist_ok=True)
        for name in ('modelo_lsp.onnx', 'etiquetas.json', 'metricas.json'):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, target / name)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zip', type=Path)
    ap.add_argument('--forzar', action='store_true')
    args = ap.parse_args()
    model = install(args.zip, force=args.forzar)
    print(f'Instalado: {len(model.vocabulary)} señas, exactitud en la nube {model.accuracy:.1%}, '
          f'umbral {model.threshold}')
    metrics = ROOT / 'modelos' / 'lsp' / 'metricas.json'
    if metrics.is_file():
        data = json.loads(metrics.read_text(encoding='utf-8'))
        print(json.dumps({k: v for k, v in data.items() if k not in ('curva_rechazo', 'por_clase')},
                         ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
