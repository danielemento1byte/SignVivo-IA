"""Genera cloud/SenaViva_LSP_Colab_V2.ipynb incrustando los scripts (una sola fuente)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'SenaViva_LSP_Colab_V2.ipynb'
SOURCES = [ROOT / 'senaviva' / 'lsp_features.py', ROOT / 'cloud' / 'descargar.py',
           ROOT / 'cloud' / 'extraer.py', ROOT / 'cloud' / 'mejorar.py']

INTRO = """# SeñaViva AI — entrenamiento LSP V2

1. **Entorno de ejecución → Cambiar tipo de entorno → GPU T4 → Guardar.**
2. **Entorno de ejecución → Ejecutar todo.**
3. Acepta el permiso de **Google Drive** cuando aparezca.
4. Al terminar se descarga **senaviva_lsp_v2.zip** (también si hay un error: trae el registro).

**Si Colab se desconecta:** vuelve a abrir este cuaderno y pulsa *Ejecutar todo*. Los puntos de
manos y cada entrenamiento terminado quedan en `Mi unidad/SenaViva_LSP_V2` y no se repiten.

Usa los corpus PUCP-DGI156 y Aprendo en Casa (CC0 1.0). No se guardan imágenes ni videos en Drive.
"""

SETUP = """import os
from google.colab import drive
drive.mount('/content/drive')
os.environ['MPLBACKEND'] = 'Agg'
os.makedirs('/content/senaviva', exist_ok=True)
import torch
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('AVISO: sin GPU. Cambia el tipo de entorno a GPU T4; en CPU el entrenamiento es muy lento.')
"""

RUN = r"""import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
W = Path(os.environ.get('SV_TRABAJO', '/content/senaviva'))
DRIVE = Path(os.environ.get('SV_DRIVE', '/content/drive/MyDrive/SenaViva_LSP_V2'))
D, P, E, M = W / 'datos', DRIVE / 'puntos', DRIVE / 'estado', DRIVE / 'modelo'
for folder in (D, P, E, M):
    folder.mkdir(parents=True, exist_ok=True)
DONE = P / 'extraccion_completa.json'
log = open(M / 'registro.txt', 'a', encoding='utf-8')

def run(*cmd):
    print('>', ' '.join(map(str, cmd)))
    p = subprocess.Popen([str(c) for c in cmd], cwd=W, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors='replace',
                         env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1'})
    for line in p.stdout:
        if 'inference_feedback' not in line and not line.startswith(('W0000', 'I0000')):
            print(line, end=''); log.write(line); log.flush()
    if p.wait():
        raise RuntimeError('Falló el paso: ' + Path(str(cmd[1] if len(cmd) > 1 else cmd[0])).name)

ok = False
try:
    run(sys.executable, '-m', 'pip', 'install', '-q', 'uv', 'onnx', 'onnxruntime')
    if DONE.is_file():
        print('Puntos de manos recuperados de Drive: no se descarga ni se extrae de nuevo.')
    else:
        run('bash', '-c', 'apt-get -qq install -y unrar p7zip-full > /dev/null || true')
        py = W / 'mp/bin/python'                 # entorno aparte: MediaPipe necesita NumPy 1.x
        if not (W / 'mp/.listo').exists():
            shutil.rmtree(W / 'mp', ignore_errors=True)
            run('uv', 'venv', '-q', '-p', '3.11', W / 'mp')
            run('uv', 'pip', 'install', '-q', '-p', py,
                'mediapipe==0.10.21', 'numpy==1.26.4', 'opencv-contrib-python==4.11.0.86')
            (W / 'mp/.listo').write_text('ok')
        run(sys.executable, 'descargar.py', D)
        status = json.loads((D / 'descarga.json').read_text(encoding='utf-8'))
        shutil.copy(D / 'descarga.json', M / 'descarga.json')
        if set(status.values()) != {'ok'}:
            raise RuntimeError('Falta un corpus: ' + str(status) + '. Vuelve a Ejecutar todo.')
        run(py, 'extraer.py', '--datos', D / 'corpus', '--salida', P)
        DONE.write_text(json.dumps({'archivos': len(list(P.glob('*.npz')))}))
    run(sys.executable, 'mejorar.py', '--puntos', P, '--salida', M, '--estado', E)
    ok = True
    print('\n=== ENTRENAMIENTO TERMINADO ===')
except Exception as exc:
    print('\n=== ERROR ===', exc); log.write(f'ERROR: {exc}\n')
finally:
    log.close()
    summary = P / 'resumen_extraccion.json'
    if summary.is_file():
        shutil.copy(summary, M / summary.name)
    result = W / 'senaviva_lsp_v2.zip'
    # tras un error no se incluye un modelo de una ejecución anterior
    keep = ('.onnx', '.json', '.txt') if ok else ('.txt',)
    with zipfile.ZipFile(result, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in M.iterdir():
            if f.suffix in keep or f.name in ('descarga.json', 'resumen_extraccion.json'):
                z.write(f, f.name)
    shutil.copy(result, DRIVE / result.name)
    print('Resultado:', DRIVE / result.name, round(result.stat().st_size / 1e6, 2), 'MB')
    from google.colab import files
    files.download(str(result))
"""


def cell(kind, text, number):
    base = {'cell_type': kind, 'id': f'celda{number}', 'metadata': {},
            'source': text.splitlines(keepends=True)}
    if kind == 'code':
        base.update(execution_count=None, outputs=[])
    return base


def main():
    parts = [('markdown', INTRO), ('code', SETUP)]
    for path in SOURCES:
        text = path.read_text(encoding='utf-8')
        compile(text, path.name, 'exec')
        parts.append(('code', f'%%writefile /content/senaviva/{path.name}\n' + text))
    compile(SETUP, 'preparacion', 'exec')
    compile(RUN, 'ejecucion', 'exec')
    parts.append(('code', RUN))
    notebook = {'cells': [cell(k, t, i) for i, (k, t) in enumerate(parts)],
                'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'T4'},
                             'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}}}
    out = ROOT / 'cloud' / NAME
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(out, out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
