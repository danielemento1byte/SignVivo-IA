"""Vocabulario local: puntos de manos en .npz sin pickle y fichas en JSON. Nunca vídeo."""
from datetime import datetime, timezone
import json
import time
from pathlib import Path
from uuid import uuid4
import shutil

import numpy as np

from .config import DATA
from .gestures import Sample
from .practice import is_key

KINDS = ('fija', 'movimiento')
# 'referencia' solo se muestra en la guía; nunca participa en el reconocimiento
CATEGORIES = ('palabra', 'letra', 'referencia')
# procedencia lingüística de cada seña
ORIGINS = {'verificada': 'LSP revisada por una persona usuaria de LSP',
           'lsp': 'LSP sin revisión lingüística',
           'personalizada': 'Gesto personalizado (no es LSP)'}
MAX_FRAMES = 300


def clean_label(text: str) -> str:
    """Glosa en mayúsculas: letras (con tildes/Ñ), números, espacio o guion; máx. 32."""
    label = '_'.join(str(text).strip().upper().split())
    if not label or len(label) > 32 or not all(c.isalnum() or c in '_-' for c in label):
        raise ValueError('Nombre de seña: 1 a 32 letras o números.')
    return label


def read_json(path, default):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding='utf-8')
    temp.replace(path)


def _remove(path):
    """Borra un archivo; si otro proceso lo está leyendo (antivirus, la propia app), espera un momento."""
    for attempt in range(20):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


class SignStore:
    def __init__(self, base: Path = DATA):
        self.base = Path(base)
        self.folder = self.base / 'muestras'
        self._read = {}           # nombre de archivo -> (Sample, biblioteca): los ejemplos no cambian

    # ---------- ejemplos ----------
    def add(self, label, kind, frames, consent=False, library='') -> Path:
        if consent is not True:
            raise ValueError('Se requiere el consentimiento de la persona antes de guardar.')
        if kind not in KINDS:
            raise ValueError('Tipo de seña inválido.')
        label = clean_label(label)
        a = np.asarray(frames, np.float32)
        if a.ndim != 4 or a.shape[1:] != (2, 21, 3) or not 8 <= len(a) <= MAX_FRAMES:
            raise ValueError('Muestra demasiado corta o demasiado larga.')
        if np.isfinite(a).all(axis=(2, 3)).any(axis=1).mean() < .6:
            raise ValueError('Las manos no se vieron suficiente tiempo; repite.')
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f'{uuid4().hex[:16]}.npz'
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as handle:
            np.savez_compressed(handle, frames=a, label=np.array(label), kind=np.array(kind),
                                library=np.array(str(library)),
                                consent_at=np.array(datetime.now(timezone.utc).isoformat()))
        temp.replace(path)
        return path

    def entries(self):
        """(ruta, Sample, id de biblioteca) de cada ejemplo legible."""
        for path in sorted(self.folder.glob('*.npz')):
            if path.name not in self._read:
                try:
                    with np.load(path, allow_pickle=False) as z:
                        sample = Sample(clean_label(str(z['label'])), str(z['kind']),
                                        z['frames'].astype(np.float32))
                        library = str(z['library']) if 'library' in z.files else ''
                except Exception as exc:   # archivo dañado: se omite y se avisa
                    print(f'Aviso: muestra ilegible {path.name} ({type(exc).__name__})')
                    continue
                if (sample.kind not in KINDS or sample.frames.ndim != 4
                        or sample.frames.shape[1:] != (2, 21, 3)):
                    continue
                self._read[path.name] = sample, library
            yield path, *self._read[path.name]

    def samples(self, category=None, skip=()):
        """`skip`: bibliotecas que no se quieren usar."""
        meta = self._meta()
        return [s for _, s, library in self.entries()
                if library not in skip
                and (category is None or meta.get(s.label, {}).get('categoria', 'palabra') == category)]

    def summary(self):
        """{(glosa, tipo): cantidad}"""
        out = {}
        for s in self.samples():
            out[(s.label, s.kind)] = out.get((s.label, s.kind), 0) + 1
        return out

    # ---------- fichas ----------
    def _meta(self):
        return read_json(self.base / 'senas.json', {})

    def meta(self, label):
        value = self._meta().get(label, {})
        category = value.get('categoria')
        origin = value.get('origen')
        return {'categoria': category if category in CATEGORIES else 'palabra',
                'origen': origin if origin in ORIGINS else 'personalizada'}

    def set_meta(self, label, category='palabra', origin='personalizada'):
        if category not in CATEGORIES or origin not in ORIGINS:
            raise ValueError('Categoría u origen inválido.')
        label = clean_label(label)
        if category == 'letra' and not is_key(label):
            raise ValueError('Una letra o número se nombra con un solo carácter.')
        data = self._meta()
        data[label] = {'categoria': category, 'origen': origin}
        write_json(self.base / 'senas.json', data)

    def delete_sign(self, label) -> int:
        label = clean_label(label)
        paths = [p for p, s, _ in self.entries() if s.label == label]
        for p in paths:
            _remove(p)
        data = self._meta()
        if data.pop(label, None) is not None:
            write_json(self.base / 'senas.json', data)
        return len(paths)

    def rename(self, old, new):
        old, new = clean_label(old), clean_label(new)
        if old == new:
            return
        entries = list(self.entries())
        if any(s.label == new for _, s, _ in entries):
            raise ValueError(f'Ya existe «{new}».')
        info = self.meta(old)
        self.set_meta(new, info['categoria'], info['origen'])
        for path, s, library in entries:
            if s.label == old:
                self.add(new, s.kind, s.frames, True, library)
                _remove(path)
        data = self._meta()
        data.pop(old, None)
        write_json(self.base / 'senas.json', data)

    # ---------- bibliotecas importadas ----------
    def libraries(self):
        return read_json(self.base / 'bibliotecas.json', {})

    def register_library(self, ident, info):
        data = self.libraries()
        data[ident] = info
        write_json(self.base / 'bibliotecas.json', data)

    def delete_library(self, ident) -> int:
        """Quita solo los ejemplos que llegaron con esa biblioteca."""
        entries = list(self.entries())
        paths = [p for p, _, library in entries if library == ident]
        for p in paths:
            _remove(p)
        data = self.libraries()
        data.pop(ident, None)
        write_json(self.base / 'bibliotecas.json', data)
        left = {s.label for _, s, _ in self.entries()}
        meta = self._meta()
        write_json(self.base / 'senas.json', {k: v for k, v in meta.items() if k in left})
        return len(paths)

    def delete_all(self):
        """Borra ejemplos, fichas, bibliotecas y calibración de este equipo."""
        if self.folder.exists():
            shutil.rmtree(self.folder)
        for name in ('perfil.json', 'senas.json', 'bibliotecas.json'):
            (self.base / name).unlink(missing_ok=True)
