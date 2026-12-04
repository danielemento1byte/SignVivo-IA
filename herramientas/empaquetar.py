"""Crea dist/SenaViva-AI.zip con lo necesario para ejecutar (lista de permitidos)."""
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ['main.py', 'INSTALAR.bat', 'INICIAR.bat', 'DIAGNOSTICO.bat', 'README.md', 'requirements.txt',
         'requirements-dev.txt', '.gitignore', '.gitattributes', 'CLAUDE.md', 'ESTADO_FINAL.md', 'CONTRIBUTING.md', 'LICENSE']
FOLDERS = ['senaviva', 'modelos', 'tests', 'herramientas', 'docs', 'cloud', 'bibliotecas']
SUFFIXES = {'.py', '.md', '.json', '.txt', '.png', '.jpg', '.onnx', '.npz', '.ipynb', '.html', '.svp', '.pdf', ''}
SECRET = re.compile(rb'KGAT_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{20,}')


def selected():
    for name in FILES:
        if (ROOT / name).is_file():
            yield ROOT / name
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob('*')):
            parts = path.relative_to(ROOT).parts
            if (path.is_file() and path.suffix in SUFFIXES and '__pycache__' not in parts
                    and 'salidas' not in parts and 'token' not in path.name.lower()):
                yield path


def main():
    target = ROOT / 'dist' / 'SenaViva-AI.zip'
    target.parent.mkdir(exist_ok=True)
    paths = list(selected())
    for path in paths:
        if SECRET.search(path.read_bytes()):
            raise SystemExit(f'Posible credencial en {path.name}; no se creó el ZIP.')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, Path('SenaViva-AI') / path.relative_to(ROOT))
    print(f'{target} · {len(paths)} archivos · {target.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
