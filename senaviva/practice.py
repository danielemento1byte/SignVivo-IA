"""Deletreo cómodo: gesto de espacio, ritmo personal y guía de práctica. Lógica pura."""
from pathlib import Path
import re
import zipfile

import numpy as np

from .spelling import LETTERS, plain

SPACE, ERASE, REST, SPEAK, SWITCH = ORDERS = 'ESPACIO', 'BORRAR', 'DESCANSO', 'HABLAR', 'CAMBIAR'

HOW = {                # cómo se hace cada letra peruana y cada número, en palabras
    'A': 'Puño cerrado y pulgar estirado al costado.',
    'B': 'Cuatro dedos juntos; el pulgar cruza la palma.',
    'C': 'Curva la mano, como si tomaras un vaso.',
    'D': 'Solo el índice arriba; los demás tocan el pulgar.',
    'E': 'Dobla los dedos: las puntas tocan el pulgar.',
    'F': 'Índice y pulgar se tocan; los otros tres, arriba.',
    'G': 'De lado: índice y pulgar estirados.',
    'H': 'Como la G, pero con el índice y el medio juntos.',
    'I': 'Puño con solo el meñique arriba.',
    'J': 'Haz la I y dibuja una J en el aire.',
    'K': 'Pulgar, índice y medio estirados.',
    'L': 'Índice arriba y pulgar al costado.',
    'M': 'Tres dedos doblados encima del pulgar.',
    'N': 'Dos dedos doblados encima del pulgar.',
    'Ñ': 'Haz la N y muévela de lado a lado.',
    'O': 'Junta todas las puntas con el pulgar.',
    'P': 'Pulgar e índice hacia abajo; el resto, a la vista.',
    'Q': 'Pulgar e índice hacia abajo; el resto, escondido.',
    'R': 'Índice y medio arriba, cruzados.',
    'S': 'Puño cerrado con el pulgar por delante.',
    'T': 'De lado: el índice se apoya en el pulgar.',
    'U': 'Índice y meñique arriba; los demás, doblados.',
    'V': 'Índice y medio arriba, separados.',
    'W': 'Índice, medio y anular arriba, separados.',
    'X': 'Índice arriba, doblado como un gancho.',
    'Y': 'Pulgar y meñique estirados.',
    'Z': 'Con el índice arriba, dibuja una Z en el aire.',
    '0': 'Junta todas las puntas con el pulgar.', '1': 'Solo el índice arriba.', '2': 'Índice y medio arriba.',
    '3': 'Pulgar, índice y medio estirados.', '4': 'Cuatro dedos arriba y el pulgar doblado.',
    '5': 'Los cinco dedos abiertos.', '6': 'El pulgar toca el meñique; los demás, arriba.',
    '7': 'El pulgar toca el anular; los demás, arriba.', '8': 'El pulgar toca el medio; los demás, arriba.',
    '9': 'El pulgar toca el índice; los demás, arriba.',
}

INCLUDED_SIGNS = {     # bibliotecas incluidas: seña -> letra o número con la misma postura
    'Para exponer': {
        'HOLA': '5', 'BIENVENIDOS': 'V', 'SOMOS_ESTUDIANTES_DE_LA_UNI': 'W', 'LES_PRESENTO_NUESTRO_PROYECTO': 'L',
        'ALGUNA_PREGUNTA': '3', 'GRACIAS': 'B', 'SÍ': 'S', 'NO': '1', 'MUY_BIEN': '9', 'NOS_VEMOS': 'Y'},
    'Vida diaria': {
        'AYUDA': '5', 'DISCULPA': 'V', 'AGUA': 'W', 'BAÑO': 'L', 'TENGO_HAMBRE': '3', 'POR_FAVOR': 'B',
        'ME_DUELE': 'S', 'ESPERA': '1', 'ESTOY_BIEN': '9', 'LLÁMAME': 'Y'},
}
EXHIBIT = {name: pose for signs in INCLUDED_SIGNS.values() for name, pose in signs.items()}


def is_key(name):
    """¿Es una letra, un número o un gesto de la tabla (y no una seña)?"""
    return name in ORDERS or len(name) == 1 and name.isalnum()


TIPS, BASES = (8, 12, 16, 20), (5, 9, 13, 17)
MAX_TEXT = 4000


def open_hand(hand):
    """¿Mano abierta con los dedos separados? Es el gesto para escribir un espacio.

    Umbrales medidos en manos reales: separación índice–meñique 26–53° (en la B, 1–9°).
    """
    p = np.asarray(hand, np.float32)[:, :2]
    if not np.isfinite(p).all():
        return False
    palm = float(np.linalg.norm(p[list(BASES)] - p[0], axis=1).mean())
    if palm < 1e-3 or (p[list(BASES)].mean(axis=0) - p[0])[1] > .3 * palm:        # hacia abajo: P o Q
        return False
    reach = np.linalg.norm(p[list(TIPS)] - p[0], axis=1) / palm
    directions = p[list(TIPS)] - p[list(BASES)]
    angles = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    spread = abs((angles[0] - angles[3] + 180) % 360 - 180)
    thumb = float(np.linalg.norm(p[4] - p[17])) / palm
    chains = p[[(b, b + 1, b + 2, b + 3) for b in BASES]]
    straight = np.linalg.norm(directions, axis=1) / np.maximum(
        np.linalg.norm(np.diff(chains, axis=1), axis=2).sum(axis=1), 1e-5)
    return bool(reach.min() > 1.35 and spread > 16 and thumb > .8 and straight.min() > .9)


def thumb(hand):
    """Puño con solo el pulgar estirado: 1 = hacia arriba, -1 = hacia abajo, 0 = otra postura."""
    p = np.asarray(hand, np.float32)[:, :2]
    if not np.isfinite(p).all():
        return 0
    palm = float(np.linalg.norm(p[list(BASES)] - p[0], axis=1).mean())
    way = p[4] - p[2]
    length = float(np.linalg.norm(way))
    curl = np.linalg.norm(p[list(TIPS)] - p[list(BASES)], axis=1).max()
    reach = np.linalg.norm(p[list(TIPS)] - p[0], axis=1).max()          # la Y y 🤙 estiran el meñique
    if palm < 1e-3 or length < .35 * palm or curl > .95 * palm or reach > 1.5 * palm or abs(way[1]) < .45 * length:
        return 0
    rest = np.delete(p, (2, 3, 4), axis=0)[:, 1]
    side = p[list(BASES)].mean(axis=0) - p[0]                  # puño de lado: en la A apunta hacia arriba
    if way[1] > 0:
        tilt = side[1] / np.linalg.norm(side)                  # en la P la mano entera apunta hacia abajo
        return -1 if p[4, 1] - rest.max() > .25 * palm and tilt < .4 else 0
    return 1 if rest.min() - p[4, 1] > .35 * palm and abs(side[0]) > .6 * np.linalg.norm(side) else 0


def three_out(hand):
    """🤟 Pulgar, índice y meñique estirados: cambia entre letras y números.

    La U peruana solo se distingue por el pulgar. Medido en fotos reales: U hasta 0,64; pulgar abierto desde 1,4.
    """
    p = np.asarray(hand, np.float32)[:, :2]
    if not np.isfinite(p).all():
        return False
    palm = max(float(np.linalg.norm(p[list(BASES)] - p[0], axis=1).mean()), 1e-5)
    index, middle, ring, little = np.linalg.norm(p[list(TIPS)] - p[0], axis=1) / palm
    return bool(index > 1.5 and little > 1.35 and max(middle, ring) < 1.4
                and np.linalg.norm(p[4] - p[17]) > 1.2 * palm)


def turned(hands):
    """[..., 2, 21, 3] (izquierda, derecha) -> ¿palma vuelta hacia la persona? Es el descanso cómodo.

    Medido en fotos reales: las letras dan de 0,1 a 0,8 y el dorso de la mano, cerca de -0,75.
    """
    p = np.asarray(hands, np.float32)[..., :2]
    first, last = p[..., 5, :] - p[..., 0, :], p[..., 17, :] - p[..., 0, :]
    side = first[..., 0] * last[..., 1] - first[..., 1] * last[..., 0]
    size = np.linalg.norm(first, axis=-1) * np.linalg.norm(last, axis=-1) + 1e-9
    way = p[..., BASES, :].mean(axis=-2) - p[..., 0, :]
    return (side * (-1, 1) < -.3 * size) & (-way[..., 1] > .5 * np.linalg.norm(way, axis=-1))


def resting(hand):
    """¿Mano caída, con los dedos hacia abajo? También es descanso."""
    p = np.asarray(hand, np.float32)[:, :2]
    if not np.isfinite(p).all():
        return False
    way = p[list(BASES)].mean(axis=0) - p[0]
    palm = float(np.linalg.norm(way))
    reach = (p[[12, 16, 20], 1] - p[0, 1]) / max(palm, 1e-3)   # medio, anular y meñique: P y Q los doblan
    return bool(palm > 1e-3 and way[1] > .85 * palm and (reach > (1.5, 1.4, 1.15)).all()
                and (reach < (2.6, 2.4, 2.1)).all())


class PaceMeter:
    """Mide cuánto sostiene cada letra una persona al deletrear a su ritmo."""
    GAP = .25

    def __init__(self, letters=3):
        self.letters = letters
        self.runs = []
        self.gaps = []
        self._label = self._start = self._last = self._ended = None
        self._away = None
        self.done = False

    def update(self, label, hand, now):
        if self.done:
            return
        if self._label is not None and (label != self._label and
                                        (label is not None or now - self._last > self.GAP)):
            if self._last - self._start >= .12:
                self.runs.append(self._last - self._start)
                self._ended = self._last
            self._label = None
        if label is not None:
            if self._label is None:
                self._label, self._start = label, now
                if self._ended is not None:
                    self.gaps.append(now - self._ended)
                    self._ended = None
            self._last = now
        if hand:
            self._away = None
        else:
            self._away = now if self._away is None else self._away
            if now - self._away > .9 and self._label is None:
                if len(self.runs) >= self.letters:
                    self.done = True
                elif self.runs:                    # muy pocas letras: se empieza de nuevo
                    self.runs, self.gaps, self._ended = [], [], None

    def times(self):
        """(escribir, repetir, terminar palabra) adaptados a esta persona."""
        usual, longest = float(np.median(self.runs)), float(max(self.runs))
        hold = float(np.clip(.45 * usual, .2, 1.))
        repeat = float(np.clip(1.35 * longest - hold, .8, 3.))       # más que su letra más larga
        pause = float(np.clip(2.2 * max(self.gaps, default=.5), .8, 3.))
        return round(hold, 1), round(repeat, 1), round(pause, 1)


def times_for_hold(hold):
    """Segundos por letra -> (escribir, repetir, terminar palabra)."""
    return round(hold, 2), round(max(min(3.4 * hold, 3.), hold, .8), 1), round(.6 + .8 * hold, 1)


def times_for_speed(speed):
    """Barra única: 1 (lento) – 9 (rápido)."""
    return times_for_hold(round(1.1 - .1 * float(speed), 1))


def speed_for_hold(hold):
    return int(round(min(max((1.1 - hold) * 10, 1), 9)))


class Guide:
    """Texto que la persona practica letra por letra."""

    def __init__(self, text, available=None):
        self.text = ' '.join(str(text).split())[:MAX_TEXT]
        self.letters = []                         # (posición en el texto, letra a señar)
        for i, c in enumerate(self.text):
            letter = plain(c).upper()
            if letter == 'Ñ' and available is not None and 'Ñ' not in available:
                letter = 'N'                      # el alfabeto incluido no tiene Ñ
            if len(letter) == 1 and (letter in LETTERS or letter in '0123456789' and letter in (available or ())):
                self.letters.append((i, letter))
        self.index = 0

    @property
    def expected(self):
        return self.letters[self.index][1] if self.index < len(self.letters) else None

    @property
    def position(self):
        return self.letters[self.index][0] if self.index < len(self.letters) else len(self.text)

    def advance(self):
        """Letra escrita tal como está en el texto y si con ella termina la palabra."""
        at = self.letters[self.index][0]
        self.index += 1
        following = self.text[at + 1:at + 2]
        return self.text[at], self.expected is None or not following.isalnum()


def read_reference(path):
    """Texto de un .txt o .docx para practicar. No ejecuta ni guarda nada."""
    path = Path(path)
    if path.stat().st_size > 15_000_000:
        raise ValueError('El archivo es demasiado grande.')
    if path.suffix.lower() == '.docx':
        try:
            with zipfile.ZipFile(path) as z:
                if z.getinfo('word/document.xml').file_size > 20_000_000:
                    raise ValueError('El documento es demasiado grande.')
                xml = z.read('word/document.xml').decode('utf-8', 'replace')
        except (KeyError, zipfile.BadZipFile) as exc:
            raise ValueError('No se pudo leer el documento de Word.') from exc
        from html import unescape
        xml = re.sub(r'</w:p>|<w:br[^>]*>|<w:tab/>', ' ', xml)
        text = unescape(re.sub(r'<[^>]+>', '', xml))
    else:
        data = path.read_bytes()
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = data.decode('latin-1')
    text = ' '.join(text.split())[:MAX_TEXT]
    if not text:
        raise ValueError('El archivo no contiene texto.')
    return text
