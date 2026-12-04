"""Paquetes SeñaViva (.svp): ZIP con manifest.json y arreglos .npy sin pickle.

Todo paquete externo se trata como NO confiable: se valida entero antes de guardar nada,
no se extrae a disco con sus rutas y nunca se ejecuta contenido.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import __version__
from .gestures import self_test
from .practice import is_key
from .storage import CATEGORIES, KINDS, MAX_FRAMES, ORIGINS, clean_label, read_json, write_json

FORMAT = 'senaviva-package'
FORMAT_VERSION = 1
FEATURES = 'manos-2x21x3-isotropico'
MAX_FILE = 25_000_000          # tamaño del .svp
MAX_TOTAL = 60_000_000         # descomprimido
MAX_ENTRY = 600_000            # un ejemplo
MAX_MANIFEST = 600_000
MAX_SIGNS = 200
MAX_SAMPLES = 40               # por seña
MAX_ENTRIES = 2000
SAMPLE_NAME = re.compile(r'^samples/[0-9]{5}\.npy$')
VERIFICATION = ('experimental', 'personalizada', 'revisada')
POLICIES = ('omitir', 'reemplazar', 'combinar', 'renombrar')


class PackageError(ValueError):
    pass


def normalise(frames):
    """Quita posición y tamaño absolutos antes de compartir (no cambia el reconocimiento)."""
    a = np.array(frames, np.float32)
    present = np.isfinite(a).all(axis=(2, 3))
    if not present.any():
        raise PackageError('Un ejemplo no contiene manos.')
    hands = a[present]
    centre = hands[:, 0, :2].mean(axis=0)
    palm = float(np.median(np.linalg.norm(hands[:, 9, :2] - hands[:, 0, :2], axis=1))) or 1.
    a[..., :2] = (a[..., :2] - centre) / palm * .1 + .5
    a[..., 2] = a[..., 2] / palm * .1
    return a


def _digest(frames):
    return hashlib.sha256(np.nan_to_num(np.round(frames, 4), nan=-999.).tobytes()).hexdigest()


def export_package(store, path, labels=None, name='Mis señas', license_text='Sin definir',
                   provenance='Grabado en SeñaViva AI', consent=False):
    """Escribe un .svp con las señas elegidas (todas si labels es None)."""
    if consent is not True:
        raise PackageError('Se necesita el consentimiento de quienes grabaron para compartir.')
    samples = store.samples()
    chosen = sorted({s.label for s in samples} if labels is None else {clean_label(x) for x in labels})
    if not chosen:
        raise PackageError('No hay señas para exportar.')
    signs, files = [], []
    for label in chosen:
        own = [s for s in samples if s.label == label][:MAX_SAMPLES]
        if not own:
            raise PackageError(f'«{label}» no tiene ejemplos.')
        kind = own[0].kind
        names = []
        for s in (x for x in own if x.kind == kind):
            names.append(f'samples/{len(files):05d}.npy')
            files.append(normalise(s.frames))
        info = store.meta(label)
        signs.append({'etiqueta': label, 'tipo': kind, 'categoria': info['categoria'],
                      'origen': info['origen'], 'ejemplos': names})
    origins = {s['origen'] for s in signs}
    state = ('revisada' if origins == {'verificada'} else
             'personalizada' if origins == {'personalizada'} else 'experimental')
    report = self_test([s for s in samples if s.label in chosen])
    manifest = {
        'formato': FORMAT, 'version_formato': FORMAT_VERSION, 'id': uuid4().hex,
        'nombre': str(name)[:80], 'idioma': 'es-PE', 'lengua_de_senas': 'LSP (según cada seña)',
        'version_minima_app': '1.0', 'creado_con': __version__,
        'creado': datetime.now(timezone.utc).date().isoformat(),
        'configuracion': {'entrada': FEATURES, 'normalizado': True},
        'procedencia': str(provenance)[:300], 'licencia': str(license_text)[:120],
        'verificacion': state,
        'metricas': {'autoevaluacion_propia': {k: report[k] for k in
                                               ('total', 'correctas', 'rechazadas', 'erradas')},
                     'nota': 'Coherencia de los propios ejemplos; no es precisión en otras personas.'},
        'senas': signs}
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=1))
        for i, frames in enumerate(files):
            buffer = io.BytesIO()
            np.save(buffer, frames, allow_pickle=False)
            z.writestr(f'samples/{i:05d}.npy', buffer.getvalue())
    temp.replace(path)
    return manifest


def _read_array(data):
    """Lee un .npy comprobando la cabecera ANTES de reservar memoria."""
    stream = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = reader(stream)
    except Exception as exc:
        raise PackageError('Ejemplo con formato inválido.') from exc
    if (dtype != np.float32 or fortran or len(shape) != 4 or shape[1:] != (2, 21, 3)
            or not 8 <= shape[0] <= MAX_FRAMES):
        raise PackageError('Ejemplo con tipo o dimensiones no permitidos.')
    body = stream.read()
    if len(body) != int(np.prod(shape)) * 4:
        raise PackageError('Ejemplo truncado o con datos sobrantes.')
    a = np.frombuffer(body, np.float32).reshape(shape).copy()
    finite = a[np.isfinite(a)]
    if np.isinf(a).any() or not finite.size or np.abs(finite).max() > 100:
        raise PackageError('Ejemplo con valores fuera de rango.')
    if np.isfinite(a).all(axis=(2, 3)).any(axis=1).mean() < .6:
        raise PackageError('Ejemplo casi sin manos.')
    return a


def _version_tuple(text):
    if not re.fullmatch(r'\d{1,3}(\.\d{1,3}){0,2}', str(text)):
        raise PackageError('Versión mínima inválida.')
    return tuple(int(x) for x in str(text).split('.'))


def read_package(path):
    """Valida por completo y devuelve (manifiesto, [(ficha, [arreglos])])."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_FILE:
        raise PackageError('El archivo no existe o es demasiado grande.')
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise PackageError('No es un paquete SeñaViva válido.') from exc
    with archive as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(infos) > MAX_ENTRIES or len(set(names)) != len(names):
            raise PackageError('Demasiadas entradas o nombres repetidos.')
        for i in infos:
            if i.filename != 'manifest.json' and not SAMPLE_NAME.fullmatch(i.filename):
                raise PackageError(f'Archivo no permitido dentro del paquete: {i.filename[:60]!r}')
            limit = MAX_MANIFEST if i.filename == 'manifest.json' else MAX_ENTRY
            if i.file_size > limit or i.flag_bits & 1:
                raise PackageError('Una entrada es demasiado grande o está cifrada.')
        if sum(i.file_size for i in infos) > MAX_TOTAL:
            raise PackageError('El contenido descomprimido excede el límite.')
        if 'manifest.json' not in names:
            raise PackageError('Falta manifest.json.')

        def read(name):
            try:
                with z.open(name) as handle:
                    data = handle.read(z.getinfo(name).file_size + 1)
            except Exception as exc:
                raise PackageError('El paquete está dañado.') from exc
            if len(data) != z.getinfo(name).file_size:
                raise PackageError('Tamaño declarado incorrecto.')
            return data

        try:
            m = json.loads(read('manifest.json').decode('utf-8'))
            if m['formato'] != FORMAT or m['version_formato'] != FORMAT_VERSION:
                raise PackageError('Formato o versión de paquete no compatible.')
            if _version_tuple(m['version_minima_app']) > _version_tuple(__version__):
                raise PackageError('El paquete pide una versión más nueva de SeñaViva AI.')
            if m['configuracion']['entrada'] != FEATURES:
                raise PackageError('Los puntos de este paquete son de otro tipo.')
            if not re.fullmatch(r'[0-9a-f]{32}', str(m['id'])) or m['verificacion'] not in VERIFICATION:
                raise PackageError('Identificador o estado de verificación inválido.')
            for key in ('nombre', 'licencia', 'procedencia'):
                if not isinstance(m[key], str) or len(m[key]) > 300:
                    raise PackageError(f'Campo «{key}» inválido.')
            if not isinstance(m['senas'], list) or not 1 <= len(m['senas']) <= MAX_SIGNS:
                raise PackageError('Cantidad de señas no permitida.')
            signs, seen, used = [], set(), set()
            for item in m['senas']:
                label = clean_label(item['etiqueta'])
                files = item['ejemplos']
                if (label != item['etiqueta'] or label in seen or item['tipo'] not in KINDS
                        or item['categoria'] not in CATEGORIES or item['origen'] not in ORIGINS
                        or not isinstance(files, list) or not 1 <= len(files) <= MAX_SAMPLES):
                    raise PackageError('Una ficha de seña es inválida.')
                if item['categoria'] == 'letra' and not is_key(label):
                    raise PackageError('Una letra del paquete es inválida.')
                if any(f not in names or f in used for f in files):
                    raise PackageError('Una seña referencia ejemplos inexistentes o repetidos.')
                seen.add(label)
                used.update(files)
                signs.append((item, [_read_array(read(f)) for f in files]))
        except PackageError:
            raise
        except (KeyError, TypeError, ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise PackageError('El manifiesto está incompleto o mal formado.') from exc
    return m, signs


INCLUDED = 2            # versión de las bibliotecas incluidas


def package_id(path):
    """Identificador de un paquete, o None si no se puede leer. Importarlo lo valida por completo."""
    try:
        with zipfile.ZipFile(path) as z:
            if z.getinfo('manifest.json').file_size <= MAX_MANIFEST:
                return str(json.loads(z.read('manifest.json'))['id'])
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        pass
    return None


def add_included(store, folder):
    """Añade una sola vez las bibliotecas incluidas; si la persona las borra, no vuelven.

    Comparten posturas, así que solo queda activa la primera.
    """
    path = store.base / 'config.json'
    settings = read_json(path, {})
    if settings.get('incluidas') == INCLUDED:
        return
    packages = sorted(Path(folder).glob('*.svp'))
    names = {p.stem.replace('_', ' ') for p in packages}
    for ident, info in store.libraries().items():          # versión anterior de las mismas
        if info.get('nombre') in names:
            store.delete_library(ident)
    for package in packages:
        import_package(store, package, 'omitir', consent=True)
    write_json(path, {**settings, 'incluidas': INCLUDED, 'apagadas': [package_id(p) for p in packages[1:]]})


def duplicates(store, signs):
    """Etiquetas del paquete que ya existen en este equipo."""
    existing = {s.label for s in store.samples()}
    return sorted(item['etiqueta'] for item, _ in signs if item['etiqueta'] in existing)


def import_package(store, path, policy='omitir', consent=False):
    """Importa tras validar. `policy` decide qué hacer con etiquetas repetidas."""
    if policy not in POLICIES:
        raise PackageError('Forma de resolver conflictos desconocida.')
    if consent is not True:
        raise PackageError('Confirma que puedes usar los datos de este paquete.')
    manifest, signs = read_package(path)
    ident = manifest['id']
    report = {'nombre': manifest['nombre'], 'importadas': [], 'omitidas': [], 'ejemplos': 0,
              'repetidos': 0}
    for item, arrays in signs:
        label, kind = item['etiqueta'], item['tipo']
        current = [s for s in store.samples() if s.label == label]
        if current:
            if policy == 'omitir' or (policy == 'combinar' and current[0].kind != kind):
                report['omitidas'].append(label)
                continue
            if policy == 'reemplazar':
                store.delete_sign(label)
                current = []
            elif policy == 'renombrar':
                taken = {s.label for s in store.samples()}
                n = 2
                base = label
                while label in taken:
                    label = f'{base[:28]}-{n}'
                    n += 1
                if item['categoria'] == 'letra':      # una letra no admite otro nombre
                    report['omitidas'].append(base)
                    continue
                current = []
        known = {_digest(normalise(s.frames)) for s in current}
        added = 0
        for frames in arrays:
            mark = _digest(normalise(frames))
            if mark in known:
                report['repetidos'] += 1
                continue
            known.add(mark)
            store.add(label, kind, frames, consent=True, library=ident)
            added += 1
        if not current:
            store.set_meta(label, item['categoria'], item['origen'])
        report['importadas' if added else 'omitidas'].append(label)
        report['ejemplos'] += added
    if report['ejemplos']:
        store.register_library(ident, {k: manifest[k] for k in
                                       ('nombre', 'licencia', 'procedencia', 'verificacion')})
    return report
