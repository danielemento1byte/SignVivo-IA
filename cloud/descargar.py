"""Nube: descarga y descomprime los corpus CC0 de la PUCP (verifica MD5 publicados)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

API = 'https://datos.pucp.edu.pe/api/'
SETS = {'dgi156': 'hdl:20.500.12534/OJYYYS', 'aec': 'hdl:20.500.12534/HDOAGH'}
WANTED = ('videos', 'srt')


def fetch(url, target, md5):
    for attempt in range(4):
        try:
            if not target.exists():
                partial = target.with_suffix('.part')
                urllib.request.urlretrieve(url, partial)
                partial.rename(target)
            digest = hashlib.md5()
            with target.open('rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(block)
            if md5 and digest.hexdigest() != md5:
                target.unlink()
                raise OSError('MD5 distinto')
            return
        except OSError as exc:
            print('reintento', target.name, exc, flush=True)
            time.sleep(10 * (attempt + 1))
    raise OSError(f'No se pudo descargar {target.name}')


def unpack(archive, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if archive.name.lower().endswith('.tar'):
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter='data')
        return
    tool = shutil.which('unrar')
    command = [tool, 'x', '-o+', '-idq', str(archive), str(folder) + '/'] if tool else \
        [shutil.which('7z') or '7z', 'x', '-y', f'-o{folder}', str(archive)]
    subprocess.run(command, check=True)


def main():
    root = Path(sys.argv[1])
    done = {}
    for name, handle in SETS.items():
        marker = root / 'corpus' / name / '.completo'
        if marker.is_file():
            done[name] = 'ok'
            print(name, 'ya descargado', flush=True)
            continue
        try:
            url = API + 'datasets/:persistentId/?persistentId=' + handle
            with urllib.request.urlopen(url, timeout=60) as response:
                version = json.load(response)['data']['latestVersion']
            if version['license']['name'] != 'CC0 1.0':
                raise OSError('La licencia cambió; revísala antes de usar el corpus.')
            for item in version['files']:
                info = item['dataFile']
                filename = info['filename']
                if not filename.lower().startswith(WANTED):
                    continue
                target = root / 'archivos' / name / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                print('descargando', name, filename, info['filesize'] // 10**6, 'MB', flush=True)
                fetch(API + f'access/datafile/{info["id"]}', target, info.get('md5'))
                unpack(target, root / 'corpus' / name / target.stem)
                target.unlink()
            marker.write_text('ok')
            done[name] = 'ok'
        except Exception as exc:         # un corpus fallido no detiene al otro
            done[name] = f'FALLÓ: {exc}'
            shutil.rmtree(root / 'corpus' / name, ignore_errors=True)
        print(name, done[name], flush=True)
    (root / 'descarga.json').write_text(json.dumps(done, ensure_ascii=False), encoding='utf-8')
    if 'ok' not in done.values():
        raise SystemExit('No se descargó ningún corpus.')


if __name__ == '__main__':
    main()
