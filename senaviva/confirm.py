"""Confirmación por permanencia y editor de mensaje. Lógica pura, sin interfaz."""
from .config import DROPOUT_SECONDS, HOLD_SECONDS, RELEASE_SECONDS


class Confirmer:
    """Emite una etiqueta tras sostenerla `hold` segundos.

    - Fallos más cortos que `dropout` no reinician el avance.
    - La misma etiqueta no se repite hasta soltarla (otra cosa o sin manos)
      durante `release` segundos.
    """

    def __init__(self, hold=HOLD_SECONDS, release=RELEASE_SECONDS, dropout=DROPOUT_SECONDS):
        self.hold, self.release, self.dropout = hold, release, dropout
        self.reset()

    def reset(self):
        self.candidate = None
        self.progress = 0.
        self._since = self._seen = None
        self._locked = None
        self._away = None

    def lock(self, label):
        """No volver a emitir `label` hasta que se suelte."""
        self.reset()
        self._locked = label

    def update(self, label, now, hold=None):
        hold = hold or self.hold
        if self._locked is not None:
            if label == self._locked:
                self._away = None
            else:
                if self._away is None:
                    self._away = now
                if now - self._away >= self.release:
                    self._locked = self._away = None
        if label is None or label == self._locked:
            if self.candidate and now - self._seen > self.dropout:
                self.candidate, self.progress = None, 0.
            return None
        if label != self.candidate or now - self._seen > self.dropout:
            # un cuadro suelto de otra etiqueta no borra el avance
            if self.candidate and label != self.candidate and now - self._seen <= self.dropout / 2:
                return None
            self.candidate, self._since = label, now
        self._seen = now
        self.progress = min((now - self._since) / hold, 1.)
        if self.progress >= 1. - 1e-9:
            self._locked, self._away = label, None
            self.candidate, self.progress = None, 0.
            return label
        return None


class Message:
    """Mensaje compartido por señas, deletreo y teclado.

    `open` indica que la última palabra se está deletreando.
    """

    def __init__(self, limit=200):
        self.words = []
        self.open = False
        self.limit = limit
        self.version = 0          # cambia con cada edición (la ventana la observa)

    def _changed(self):
        del self.words[:-self.limit]
        self.version += 1

    def add_word(self, word):
        word = ' '.join(str(word).replace('_', ' ').split())
        if word:
            self.words.append(word)
            self.open = False
            self._changed()

    def add_letter(self, letter):
        if not self.open:
            self.words.append('')
            self.open = True
        self.words[-1] += letter.upper()
        self._changed()

    @property
    def current(self):
        """Palabra que se está deletreando ('' si ninguna)."""
        return self.words[-1] if self.open and self.words else ''

    def space(self):
        """Cierra la palabra deletreada y la devuelve (o '')."""
        if not self.open:
            return ''
        self.open = False
        self.version += 1
        return self.words[-1]

    def accept_suggestion(self, word):
        """Sustituye la palabra abierta SOLO porque la persona eligió la sugerencia."""
        if not self.open:
            return ''
        self.words[-1] = word.upper()
        self._changed()
        return self.space()

    def undo(self):
        """Quita la última letra (palabra abierta) o la última palabra."""
        if self.open and self.words and len(self.words[-1]) > 1:
            self.words[-1] = self.words[-1][:-1]
            self._changed()
        else:
            self.undo_word()

    def undo_word(self):
        if self.words:
            self.words.pop()
            self.open = False
            self._changed()

    def set_text(self, text):
        """Texto corregido o escrito a mano."""
        words = str(text).split()
        if words != self.words:
            self.words = words
            self.open = False
            self._changed()

    def clear(self):
        self.words = []
        self.open = False
        self._changed()

    @property
    def text(self):
        return ' '.join(self.words)

    @property
    def spoken(self):
        return self.text.lower()
