"""Confirmación por permanencia y editor de mensaje. Lógica pura, sin interfaz."""
from .config import DROPOUT_SECONDS, HOLD_SECONDS, RELEASE_SECONDS


class Confirmer:
    """Emite una etiqueta tras sostenerla `hold` segundos.

    - Fallos más cortos que `dropout` no reinician el avance.
    - La misma etiqueta no se repite hasta soltarla (otra cosa o sin manos) durante `release`
      segundos, salvo que se pida repetirla cada `repeat` segundos al seguir mostrándola.
    """

    def __init__(self, hold=HOLD_SECONDS, release=RELEASE_SECONDS, dropout=DROPOUT_SECONDS):
        self.hold, self.release, self.dropout = hold, release, dropout
        self.reset()

    def reset(self):
        self.candidate = None
        self.progress = 0.
        self.repeat_progress = 0.
        self.locked = None        # etiqueta ya emitida que se sigue mostrando
        self._written = None      # cuándo se emitió
        self._since = self._seen = None
        self._away = None

    def release_now(self):
        """La persona marcó una letra doble (deslizó la mano): puede escribirse otra vez."""
        self.locked = self._away = self._written = None
        self.candidate, self.progress = None, 0.

    def lock(self, label):
        """No volver a emitir `label` hasta que se suelte."""
        self.reset()
        self.locked = label

    def update(self, label, now, hold=None, repeat=0.):
        hold = hold or self.hold
        self.repeat_progress = 0.
        if self.locked is not None:
            if label == self.locked:
                self._away = None
                if repeat and self._written is not None:
                    self.repeat_progress = min((now - self._written) / repeat, 1.)
                    if self.repeat_progress >= 1. - 1e-9:
                        self._written, self.repeat_progress = now, 0.
                        return label
            else:
                if self._away is None:
                    self._away = now
                if now - self._away >= self.release:
                    self.locked = self._away = None
        if label is None or label == self.locked:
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
            self.locked, self._away, self._written = label, None, now
            self.candidate, self.progress = None, 0.
            return label
        return None


class Message:
    """Mensaje compartido por letras, señas y teclado.

    `open` indica que la última palabra se está deletreando; `options` guarda, por cada letra de
    esa palabra, las lecturas posibles para poder sugerir la palabra correcta.
    """

    def __init__(self, limit=200):
        self.words = []
        self.open = False
        self.options = []
        self.spelled = set()      # palabras deletreadas: al borrar se reabren
        self.limit = limit
        self.removed = []         # lo último que se borró de golpe, por si fue sin querer
        self.version = 0          # cambia con cada edición (la ventana la observa)

    def _changed(self):
        del self.words[:-self.limit]
        if not self.open:
            self.options = []
        self.version += 1

    def add_word(self, word):
        word = ' '.join(str(word).replace('_', ' ').split())
        if word:
            self.words.append(word)
            self.spelled.discard(word)
            self.open = False
            self._changed()

    def add_letter(self, letter, options=()):
        if not self.open:
            self.words.append('')
            self.open, self.options = True, []
        self.words[-1] += letter.upper()
        self.options.append(dict(options))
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
        self.spelled.add(self.words[-1])
        self._changed()
        return self.words[-1]

    def accept_suggestion(self, word):
        """Sustituye la palabra abierta SOLO porque la persona eligió la sugerencia."""
        if not self.open:
            return ''
        self.words[-1] = word.upper()
        return self.space()

    def undo(self):
        """Quita lo último: la letra, el espacio tras deletrear, o la seña completa."""
        if not self.open and self.words and self.words[-1] in self.spelled:
            self.open, self.options = True, [{} for _ in self.words[-1]]
            self._changed()
            return
        if self.open and self.words and len(self.words[-1]) > 1:
            self.words[-1] = self.words[-1][:-1]
            self.options = self.options[:-1]
            self._changed()
        elif self.words:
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
        self.removed = self.words or self.removed
        self.words = []
        self.open = False
        self._changed()

    def restore(self):
        """Recupera lo que se borró de golpe."""
        self.words, self.removed = self.removed + self.words, []
        self._changed()

    @property
    def text(self):
        return ' '.join(self.words)

    @property
    def spoken(self):
        return self.text.lower()
