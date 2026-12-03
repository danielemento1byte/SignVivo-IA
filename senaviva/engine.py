"""Une reconocimiento, control de dudas y mensaje. Recibe puntos; no conoce la cámara.

Regla principal: lo dudoso NO se escribe ni se pronuncia; se propone y la persona confirma.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .alphabet import MOVING_LETTERS, compare
from .config import HOLD_SECONDS
from .confirm import Confirmer, Message
from .gestures import Recognizer
from .lsp_features import signing_reference
from .practice import SPACE, open_hand
from .segmentation import MotionSegmenter

MODES = ('letras', 'senas')
VOICE_MODES = ('palabra', 'frase', 'manual')
SIGN_MOVING = 1.3       # palmas por segundo: por encima no se lee una seña fija
LETTER_MOVING = 2.2     # las letras toleran algo más de temblor
LETTER_HOLD = .4        # ajustable: mostrar la letra para escribirla
LETTER_REPEAT = 1.5     # ajustable: seguir mostrándola para repetirla (0 = no repetir)
WORD_PAUSE = 1.5        # ajustable: segundos sin manos para cerrar la palabra
LETTER_FLOOR = .55      # confianza mínima; cuanto más justa, más hay que sostener la letra
DOUBLE_SLIDE = .55      # palmas que se desliza o rebota la mano para doblar una letra
GUIDED = .30            # con guía: basta que la letra esperada sea una candidata clara
OWN_LETTER = .68        # parecido mínimo para que tu letra entrenada gane al alfabeto incluido
AUTO_SIMILARITY = .55   # señas propias: por debajo se pide confirmación
MODEL_FLOOR = .60       # modelo del corpus: por debajo ni siquiera se propone
PROPOSAL_SECONDS = 10.


@dataclass(frozen=True)
class Proposal:
    label: str
    source: str            # 'propia' | 'modelo'
    similarity: float
    created: float


@dataclass
class View:
    label: str | None = None       # lo que se está leyendo
    similarity: float = 0.
    progress: float = 0.
    repeat: float = 0.             # avance hacia repetir la letra que se sigue mostrando
    hands: int = 0
    status: str = ''
    emitted: str | None = None
    speak: str | None = None
    proposal: Proposal | None = None
    marks: tuple = ()              # cinco dedos: bien o por corregir
    advice: str = ''


def isotropic(raw, aspect):
    out = np.array(raw, np.float32)
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    return out


def main_hand(iso):
    """La mano más grande visible (la que está señando)."""
    present = np.isfinite(iso).all(axis=(1, 2))
    sizes = [float(np.ptp(iso[i, :, :2], axis=0).max()) if present[i] else -1. for i in range(len(iso))]
    return iso[int(np.argmax(sizes))]


class Engine:
    def __init__(self, recognizer, alphabet=None, mode='senas', hold=HOLD_SECONDS, lsp=None, letters=None):
        self.recognizer = recognizer         # señas propias
        self.letters = letters or Recognizer([])      # letras entrenadas por la persona
        self.alphabet = alphabet             # alfabeto incluido (o None)
        self.lsp = lsp                       # modelo experimental del corpus
        self.use_model = False
        self.model_floor = MODEL_FLOOR
        self.confirm_always = False
        self.paused = False                  # secciones donde no se debe escribir nada
        self.voice_mode = 'palabra'
        self.hold = hold
        self.letter_hold = LETTER_HOLD
        self.letter_repeat = LETTER_REPEAT
        self.word_pause = WORD_PAUSE
        self.left_handed = False
        self.guide = None                    # texto que se practica
        self.target = None                   # letra que se quiere aprender
        self.pace = None                     # medición del ritmo personal
        self.message = Message()
        self.pending = None
        self.confirmer = Confirmer(hold)
        self.segmenter = MotionSegmenter()
        self._history = deque(maxlen=20)     # señas recientes: espacio habitual de la persona
        self._unspoken = False               # hay señas nuevas sin leer (voz por frase)
        self._hands_seen = 0.
        self.set_mode(mode)

    @property
    def model_active(self):
        return self.mode == 'senas' and self.use_model and self.lsp is not None

    @property
    def hands_needed(self):
        """Buscar una sola mano cuando basta reduce a la mitad el coste del detector."""
        if self.mode == 'letras':
            return 1
        return 2 if self.model_active or not self.recognizer.labels or self.recognizer.two_hands else 1

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError('Modo desconocido.')
        self.mode = mode
        self.reset()

    def reset(self):
        """Reinicia la lectura; el mensaje se conserva."""
        self.confirmer.reset()
        self.segmenter.reset()
        if self.alphabet:
            self.alphabet.reset()
        self.pending = None
        self._previous, self._speed = None, 0.
        self._last_dynamic = (None, -10.)
        self._empty_since = None
        self._notice = None
        self._typed = None           # (letra, cuándo, alternativas) de la última escrita
        self._steady = None          # (letra, cuándo) leída con la mano quieta
        self._anchor, self._slid, self._no_slide = None, False, -1.

    # ---------- mensaje y voz ----------
    def _speech(self, text):
        return text.lower() if text and self.voice_mode == 'palabra' else None

    def add_word(self, word):
        """Palabra elegida con el ratón. Devuelve qué pronunciar."""
        self.message.add_word(word)
        return self._speech(word.replace('_', ' '))

    def finish_word(self):
        return self._speech(self.message.space())

    def skip_guided(self):
        """Escribe la letra que toca en la práctica y pasa a la siguiente."""
        if not self.guide or self.guide.expected is None:
            return None
        written, ends = self.guide.advance()
        self.message.add_letter(written)
        return self.finish_word() if ends else None

    def finish_phrase(self):
        self.message.space()
        return self.message.spoken if self.voice_mode == 'frase' else None

    @property
    def alternatives(self):
        """Otras lecturas posibles de la última letra escrita."""
        if not self._typed or not self.message.current.endswith(self._typed[0]):
            return ()
        return tuple(x for x, p in self._typed[2] if x != self._typed[0] and p > .02)

    def replace_letter(self, letter):
        """La persona corrige la última letra; la seña sostenida no se vuelve a escribir."""
        if self._typed and self.message.current.endswith(self._typed[0]):
            seen, when, options = self._typed
            self.message.undo()
            self.message.add_letter(letter, options)
            self._typed = letter, when, options
            self.confirmer.lock(seen)

    def accept_pending(self):
        proposal, self.pending = self.pending, None
        if proposal is None:
            return None
        self._unspoken = True
        self.message.add_word(proposal.label)
        return self._speech(proposal.label.replace('_', ' '))

    def discard_pending(self):
        self.pending = None

    # ---------- lectura común ----------
    def _moving(self, iso, now, limit):
        wrists = iso[:, 0, :2]
        palms = np.linalg.norm(iso[:, 9, :2] - wrists, axis=1)
        if self._previous is not None:
            old_wrists, old_time = self._previous
            dt = now - old_time
            step = np.linalg.norm(wrists - old_wrists, axis=1) / np.maximum(palms, 1e-3)
            step = step[np.isfinite(step)]
            if dt > 0 and len(step):
                # suavizado por tiempo: se comporta igual a 10 que a 30 imágenes por segundo
                blend = 1 - float(np.exp(-dt / .07))
                self._speed += blend * (min(float(step.max()) / dt, 12.) - self._speed)
        self._previous = (wrists.copy(), now)
        return self._speed > limit

    def process(self, raw, now, size):
        """raw [2,21,3] normalizado por MediaPipe; size = (ancho, alto)."""
        iso = isotropic(raw, size[0] / size[1])
        view = View(hands=int(np.isfinite(iso).all(axis=(1, 2)).sum()))
        if self.paused:
            view.status = 'Reconocimiento en pausa en esta sección'
            return view
        if self.pending and now - self.pending.created > PROPOSAL_SECONDS:
            self.pending = None
        (self._spell if self.mode == 'letras' else self._signs)(iso, now, view)
        self._coach(iso, view)
        view.proposal = self.pending
        if view.emitted:
            self._unspoken = True
        if view.hands:
            self._hands_seen = now
        elif (self._unspoken and self.voice_mode == 'frase' and not self.pending
                and now - self._hands_seen >= 2 * self.word_pause):
            self._unspoken = False           # manos abajo: se lee la frase completa una vez
            view.speak = self.finish_phrase()
        return view

    # ---------- letras ----------
    def _spell(self, iso, now, view):
        if not view.hands:
            self._no_hand(now, view)
            return
        self._empty_since = None
        hand = main_hand(iso)
        moving = self._moving(iso, now, LETTER_MOVING)
        if self._own_gesture(iso, now, view):
            return
        letter, confidence, options = self._read(hand, iso, now)
        floor = self.alphabet.accept if self.alphabet else LETTER_FLOOR
        accepted = letter if letter and confidence >= floor and not moving else None
        view.label = letter if confidence >= .4 else None
        view.similarity = confidence
        if self.pace:
            self.pace.update(accepted if letter != SPACE else None, True, now)
            view.status = 'Midiendo tu ritmo…'
            return
        if self._included_gesture(accepted, options, now, view):
            return
        self._double(hand, moving, accepted, now)
        # una lectura justa debe sostenerse más; una clara se escribe enseguida
        hold = self.letter_hold * float(np.clip(1 + 2.4 * (.88 - confidence), 1, 2.2))
        repeat = 0. if accepted == SPACE or self.guide else self.letter_repeat
        emitted = self.confirmer.update(accepted, now, hold, repeat)
        view.progress, view.repeat = self.confirmer.progress, self.confirmer.repeat_progress
        view.status = ('En movimiento…' if moving else 'Mantén la letra' if view.progress
                       else 'Sigue así para repetirla, o cambia de letra' if view.repeat
                       else 'No la distingo: mira el dibujo de la letra' if not accepted else 'Haz la siguiente letra, o abre la mano para un espacio')
        if emitted:
            self._write(view, emitted, options, now)

    @property
    def wanted(self):
        """Letra que la persona está practicando, si hay alguna."""
        if self.mode != 'letras' or self.pace:
            return None
        return self.guide.expected if self.guide else self.target

    def _coach(self, iso, view):
        """Qué dedo corregir. Decide la lectura; la geometría solo aconseja."""
        wanted = self.wanted
        model = getattr(self.alphabet, 'guides', {}).get(wanted)
        if model is None or not view.hands:
            return
        marks, view.advice, _ = compare(main_hand(iso), model)
        start = next((a for a, b in MOVING_LETTERS.items() if b == wanted), None)
        if view.label == wanted or view.emitted:
            view.marks, view.advice = (True,) * 5, '¡Así es! Mantenla'
        elif start and MOVING_LETTERS.get(view.label) == wanted:
            view.marks, view.advice = (True,) * 5, 'Bien: ahora haz el movimiento de la flecha'
        elif all(marks):
            view.advice = f'Casi: todavía se parece a la {view.label}' if view.label else 'Casi: imita el dibujo'
        else:
            view.marks = tuple(marks)

    def _no_hand(self, now, view):
        if self.pace:
            self.pace.update(None, False, now)
            view.status = 'Muestra la primera letra'
            return
        self.confirmer.update(None, now)
        if self._empty_since is None:
            self._empty_since = now
        away = now - self._empty_since
        if away > .4:                         # una pérdida breve no borra lo leído
            if self.alphabet:
                self.alphabet.reset()
            self._previous, self._speed, self._steady = None, 0., None
        if away >= self.word_pause:
            view.speak = self.finish_word()
        view.status = 'Muestra una letra con la mano'

    def _read(self, hand, iso, now):
        """(letra u orden, confianza, alternativas) en este instante."""
        if open_hand(hand):
            return SPACE, 1., ()
        letter, confidence, options = None, 0., ()
        if self.alphabet:
            letter, confidence = self.alphabet.predict(hand, now)
            options = self.alphabet.top
            wanted = self.guide.expected if self.guide else None
            if wanted and dict(options).get(wanted, 0.) >= GUIDED:
                letter, confidence = wanted, max(confidence, .8)
        if self.letters.static:
            own = self.letters.classify_frame(iso)
            if own.label and (own.similarity >= OWN_LETTER or not self.alphabet):
                letter, confidence = own.label, max(own.similarity, .85)
        return letter, confidence, options

    def _own_gesture(self, iso, now, view):
        """Letras con movimiento entrenadas por la persona."""
        if not self.letters.dynamic or self.pace:
            return False
        segment = self.segmenter.update(iso, now)
        own = self.letters.classify_sequence(segment.frames) if segment else None
        if not own or not own.label or own.similarity < OWN_LETTER:
            return False
        view.label, view.similarity = own.label, own.similarity
        self._write(view, own.label, (), now, instead_of=self._steady[0] if self._steady else None)
        return True

    def _included_gesture(self, accepted, options, now, view):
        """J, Ñ y Z: se muestra I, N o D y se hace el movimiento; sustituye a la letra quieta."""
        moving_letter = getattr(self.alphabet, 'moving_letter', None)
        if self._steady and moving_letter and now > self._no_slide:
            start, since = self._steady
            letter = moving_letter(start, since) if .25 < now - since < 1.7 else None
            if letter:
                view.label = letter
                self._write(view, letter, options, now, instead_of=start)
                self._steady, self._no_slide = None, now + 1.2
                return True
        if accepted and accepted != SPACE:
            self._steady = accepted, now
        return False

    def _double(self, hand, moving, accepted, now):
        """Deslizar o rebotar la mano sin cambiar la letra la repite, como al deletrear de verdad."""
        palm = max(float(np.linalg.norm(hand[9, :2] - hand[0, :2])), 1e-3)
        if self._anchor is None or self.confirmer.locked is None or now < self._no_slide:
            self._anchor, self._slid = hand[0, :2].copy(), False
        elif moving:
            self._slid |= float(np.linalg.norm(hand[0, :2] - self._anchor)) / palm > DOUBLE_SLIDE
        elif self._slid and accepted == self.confirmer.locked:
            self.confirmer.release_now()
            self._anchor, self._slid = hand[0, :2].copy(), False
        else:
            self._anchor = self._anchor + .25 * (hand[0, :2] - self._anchor)

    def _write(self, view, letter, options, now, instead_of=None):
        """Escribe una letra u orden. Con guía solo avanza si es la letra que toca."""
        view.emitted, view.progress, view.status = letter, 1., 'Escrita'
        if instead_of:
            if (self._typed and self._typed[0] == instead_of and now - self._typed[1] < 3
                    and self.message.current.endswith(instead_of) and not self.guide):
                self.message.undo()
            self.confirmer.lock(instead_of)
        self._slid = False
        if letter == SPACE:
            view.speak, view.status = self.finish_word(), 'Espacio'
            self._typed = None
        elif self.guide:
            if letter != self.guide.expected:
                view.emitted, view.progress = None, 0.
                view.status = (f'Leo {letter}: ahora toca {self.guide.expected}' if self.guide.expected
                               else '¡Texto completado!')
                return
            view.speak = self.skip_guided()
        else:
            self.message.add_letter(letter, options)
            self._typed = letter, now, options

    # ---------- señas (palabras) ----------
    def _signs(self, iso, now, view):
        model = self.recognizer
        if not model.labels and not self.model_active:
            view.status = 'Aún no hay señas: pulsa «Enseñar una seña»'
            return
        if model.dynamic or self.model_active:
            segment = self.segmenter.update(iso, now)
            if segment and self._segment(segment.frames, now, view):
                return
        label, similarity = None, 0.
        if not view.hands:
            self._previous, self._speed = None, 0.
            view.status = 'Muestra tus manos a la cámara'
        elif self._moving(iso, now, SIGN_MOVING):
            view.status = 'En movimiento…'
        elif model.static:
            result = model.classify_frame(iso)
            label, similarity = result.label, result.similarity
            view.status = 'Mantén la seña' if label else 'Seña no reconocida'
        else:
            view.status = 'Haz la seña y detén las manos al terminar'
        if self._notice and now - self._notice[0] < 1.5 and label is None:
            view.status = self._notice[1]
        emitted = self.confirmer.update(label, now, self.hold)
        view.label = label.replace('_', ' ') if label else None
        view.similarity = similarity
        view.progress = self.confirmer.progress
        if emitted:
            if label != emitted:
                similarity = model.classify_frame(iso).similarity
            self._offer(view, emitted, 'propia', similarity, now)

    def _segment(self, frames, now, view):
        """Un movimiento completo: primero las señas propias y después el modelo."""
        if self.recognizer.dynamic:
            result = self.recognizer.classify_sequence(frames)
            view.similarity = result.similarity
            if result.label and (result.label != self._last_dynamic[0]
                                 or now - self._last_dynamic[1] > 1.):
                self._last_dynamic = (result.label, now)
                self.confirmer.reset()
                self._offer(view, result.label, 'propia', result.similarity, now)
                return True
        if self.model_active:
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

    def _offer(self, view, label, source, similarity, now):
        """Escribe lo seguro; lo dudoso queda como propuesta."""
        shown = label.replace('_', ' ')
        view.label, view.similarity = shown, similarity
        if source == 'propia' and similarity >= AUTO_SIMILARITY and not self.confirm_always:
            self.pending = None
            self.message.add_word(label)
            view.speak = self._speech(shown)
            view.emitted, view.status, view.progress = shown, 'Añadida al mensaje', 1.
        else:
            self.pending = Proposal(label, source, similarity, now)
            view.status = '¿Quisiste decir esto? Confirma o descarta'
