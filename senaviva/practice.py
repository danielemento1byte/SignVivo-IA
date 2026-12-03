"""Deletreo cómodo: gesto de espacio, ritmo personal y guía de práctica. Lógica pura."""
from pathlib import Path
import re
import zipfile

import numpy as np

from .spelling import LETTERS, plain

SPACE = 'ESPACIO'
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
    if palm < 1e-3:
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
        pause = float(np.clip(2.2 * max(self.gaps, default=.5), .9, 3.))
        return round(hold, 1), round(repeat, 1), round(pause, 1)


def times_for_speed(speed):
    """Barra única 1 (lento) – 9 (rápido) -> (escribir, repetir, terminar palabra)."""
    hold = 1.1 - .1 * float(speed)
    return round(hold, 1), round(min(max(3.4 * hold, .8), 3.), 1), round(.9 + 1.4 * hold, 1)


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
            if len(letter) == 1 and letter in LETTERS:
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
        return self.text[at], self.expected is None or not following.isalpha()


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
