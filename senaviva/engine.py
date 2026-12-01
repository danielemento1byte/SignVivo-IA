"""Une reconocimiento, control de dudas y mensaje. Recibe puntos; no conoce la cámara.

Regla principal: lo dudoso NO se escribe ni se pronuncia; se propone y la persona confirma.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .asl.classifier import CONFIDENCE_COMMIT
from .config import HOLD_SECONDS
from .confirm import Confirmer, Message
from .gestures import Recognizer
from .lsp_features import signing_reference
from .segmentation import MotionSegmenter

MODES = ('comunicar', 'deletreo', 'asl')
VOICE_MODES = ('palabra', 'frase', 'manual')
MOVING_SPEED = 1.3      # palmas por segundo: por encima no se lee una seña fija
MOTION_LETTERS = ('J', 'Z')
WORD_PAUSE = 1.5        # demo ASL: segundos sin manos para cerrar la palabra
LETTER_HOLD = .9
ASL_HOLD = .6           # como el programa original: unos 10 cuadros estables
AUTO_SIMILARITY = .62   # señas propias: por debajo se pide confirmación
MODEL_FLOOR = .60       # modelo del corpus: por debajo ni siquiera se propone
PROPOSAL_SECONDS = 10.


@dataclass(frozen=True)
class Proposal:
    label: str
    source: str            # 'propia' | 'modelo'
    similarity: float
    created: float
    letter: bool = False


@dataclass
class View:
    label: str | None = None       # lo que se está leyendo
    similarity: float = 0.
    progress: float = 0.
    hands: int = 0
    status: str = ''
    emitted: str | None = None
    speak: str | None = None
    proposal: Proposal | None = None
    top: tuple = ()          # letras más probables (alfabeto incluido)


def isotropic(raw, aspect):
    out = np.array(raw, np.float32)
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    return out


class Engine:
    def __init__(self, recognizer, asl=None, mode='comunicar', hold=HOLD_SECONDS, lsp=None, letters=None):
        self.recognizer = recognizer
        self.letters = letters or Recognizer([])
        self.asl = asl
        self.lsp = lsp
        self.use_model = lsp is not None
        self.confirm_always = False
        self.model_floor = MODEL_FLOOR
        self.paused = False          # secciones donde no se debe escribir nada
        self.voice_mode = 'palabra'
        self.left_handed = False
        self.message = Message()
        self.pending = None
        self.hold = hold
        self.confirmer = Confirmer(hold)
        self.segmenter = MotionSegmenter()
        self._history = deque(maxlen=20)     # señas recientes: espacio habitual de la persona
        self.set_mode(mode)

    @property
    def model_active(self):
        return self.mode == 'comunicar' and self.use_model and self.lsp is not None

    @property
    def hands_needed(self):
        """Buscar una sola mano cuando basta reduce a la mitad el coste del detector."""
        if self.mode == 'asl':
            return 1
        if self.model_active:
            return 2
        active = self.letters if self.mode == 'deletreo' else self.recognizer
        return 2 if not active.labels or active.two_hands else 1

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError('Modo desconocido.')
        self.mode = mode
        self.reset()

    def reset(self):
        """Reinicia la lectura; el mensaje se conserva."""
        self.confirmer.reset()
        self.segmenter.reset()
        if self.asl:
            self.asl.reset()
        self.pending = None
        self._previous = None
        self._speed = 0.
        self._last_dynamic = (None, -10.)
        self._empty_since = None
        self._notice = None

    # ---------- mensaje y voz ----------
    def _speech(self, text):
        return text.lower() if text and self.voice_mode == 'palabra' else None

    def add_word(self, word):
        """Palabra elegida a mano (mensaje predeterminado o teclado). Devuelve qué pronunciar."""
        self.message.add_word(word)
        return self._speech(word.replace('_', ' '))

    def finish_word(self):
        return self._speech(self.message.space())

    def finish_phrase(self):
        self.message.space()
        return self.message.spoken if self.voice_mode == 'frase' else None

    def choose_letter(self, letter, current=None):
        """La persona corrige eligiendo una letra; la seña sostenida no se vuelve a escribir."""
        self.message.add_letter(letter)
        if current:
            self.confirmer.lock(current)

    def accept_pending(self):
        proposal, self.pending = self.pending, None
        if proposal is None:
            return None
        return self._write(proposal.label, proposal.letter)

    def discard_pending(self):
        self.pending = None

    def _write(self, label, letter):
        if letter:
            self.message.add_letter(label)     # las letras nunca se pronuncian sueltas
            return None
        self.message.add_word(label)
        return self._speech(label.replace('_', ' '))

    def _offer(self, view, label, source, similarity, now, letter=False):
        """Escribe lo seguro; lo dudoso queda como propuesta."""
        shown = label.replace('_', ' ')
        view.label, view.similarity = shown, similarity
        sure = source == 'propia' and similarity >= AUTO_SIMILARITY and not self.confirm_always
        if sure:
            self.pending = None
            view.speak = self._write(label, letter)
            view.emitted, view.status, view.progress = shown, 'Añadida al mensaje', 1.
        else:
            self.pending = Proposal(label, source, similarity, now, letter)
            view.status = '¿Quisiste decir esto? Confirma o descarta'

    # ---------- lectura ----------
    def _moving(self, raw, now):
        wrists = raw[:, 0, :2]
        palms = np.linalg.norm(raw[:, 9, :2] - wrists, axis=1)
        if self._previous is not None:
            old_wrists, old_time = self._previous
            dt = now - old_time
            step = np.linalg.norm(wrists - old_wrists, axis=1) / np.maximum(palms, 1e-3)
            step = step[np.isfinite(step)]
            if dt > 0 and len(step):
                self._speed += .4 * (min(float(step.max()) / dt, 20.) - self._speed)
        self._previous = (wrists.copy(), now)
        return self._speed > MOVING_SPEED

    def process(self, raw, now, size):
        """raw [2,21,3] normalizado por MediaPipe; size = (ancho, alto)."""
        w, h = size
        present = np.isfinite(raw).all(axis=(1, 2))
        view = View(hands=int(present.sum()))
        if self.pending and now - self.pending.created > PROPOSAL_SECONDS:
            self.pending = None
        if self.paused:
            view.status = 'Reconocimiento en pausa en esta sección'
            return view
        if self.mode == 'asl':
            self._asl(raw, present, now, size, view)
        else:
            self._signs(isotropic(raw, w / h), now, view)
        view.proposal = self.pending
        return view

    def _signs(self, iso, now, view):
        spelling = self.mode == 'deletreo'
        model = self.letters if spelling else self.recognizer
        use_model = self.model_active
        if not model.labels and not use_model:
            view.status = ('Aún no hay letras: enséñalas en «Enseñar señas» o usa el teclado.' if spelling
                           else 'Aún no hay señas: ve a «Enseñar señas» o importa un paquete.')
            return
        if model.dynamic or use_model:
            segment = self.segmenter.update(iso, now)
            if segment and self._segment(segment.frames, model, use_model, spelling, now, view):
                return
        label, similarity = None, 0.
        if not view.hands:
            self._previous, self._speed = None, 0.
            view.status = 'Muestra tus manos a la cámara'
        elif self._moving(iso, now):
            view.status = 'En movimiento…'
        elif model.static:
            result = model.classify_frame(iso)
            label, similarity = result.label, result.similarity
            view.similarity = similarity
            view.status = 'Mantén la seña' if label else 'Seña no reconocida'
        else:
            view.status = 'Haz la seña y detén las manos al terminar'
        if self._notice and now - self._notice[0] < 1.5 and label is None:
            view.status = self._notice[1]
        emitted = self.confirmer.update(label, now, LETTER_HOLD if spelling else None)
        view.label = label.replace('_', ' ') if label else None
        view.progress = self.confirmer.progress
        if emitted:
            if label != emitted:
                similarity = model.classify_frame(iso).similarity
            self._offer(view, emitted, 'propia', similarity, now, spelling)

    def _segment(self, frames, model, use_model, spelling, now, view):
        """Un movimiento completo: primero las señas propias y después el modelo."""
        if model.dynamic:
            result = model.classify_sequence(frames)
            view.similarity = result.similarity
            if result.label and (result.label != self._last_dynamic[0]
                                 or now - self._last_dynamic[1] > 1.):
                self._last_dynamic = (result.label, now)
                self.confirmer.reset()
                self._offer(view, result.label, 'propia', result.similarity, now, spelling)
                return True
        if use_model:
            clip = frames.copy()
            if not self.left_handed:      # el modelo se entrenó con video sin espejar
                clip[..., 0] *= -1
            self._history.append(clip)
            guess = self.lsp.classify(clip, signing_reference(self._history))
            if guess.label and guess.probability >= self.model_floor:
                self._offer(view, guess.label, 'modelo', guess.probability, now)
                return True
        self._notice = (now, 'Movimiento no reconocido')
        return False

    def _asl(self, raw, present, now, size, view):
        """Alfabeto incluido: letras de la lengua de señas estadounidense (no es LSP)."""
        if self.asl is None:
            view.status = 'El alfabeto incluido no está instalado.'
            return
        if not view.hands:
            self.asl.reset()
            self.confirmer.update(None, now)
            view.status = 'Muestra una mano a la cámara'
            if self._empty_since is None:
                self._empty_since = now
            elif now - self._empty_since >= WORD_PAUSE:
                view.speak = self.finish_word()
            return
        self._empty_since = None
        candidates = [raw[i, :, :2] * size for i in range(2) if present[i]]
        points = max(candidates, key=lambda p: float(np.ptp(p, axis=0).max()))
        letter, confidence, moving = self.asl.predict(points, now)
        accepted = letter if confidence >= CONFIDENCE_COMMIT and not moving else None
        hold = .35 if accepted in MOTION_LETTERS else ASL_HOLD
        emitted = self.confirmer.update(accepted, now, hold)
        view.label = letter if confidence >= .5 else None
        view.similarity = confidence
        view.top = self.asl.top
        view.progress = self.confirmer.progress
        view.status = ('En movimiento…' if moving else 'Mantén la letra' if accepted
                       else 'Letra dudosa: ajusta la mano')
        if emitted:
            self.message.add_letter(emitted)
            view.emitted, view.status, view.progress = emitted, 'Añadida al mensaje', 1.
