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
from .practice import ERASE, ORDERS, REST, SPACE, SPEAK, SWITCH, open_hand, resting, three_out, thumb, turned
from .segmentation import MotionSegmenter

MODES = ('letras', 'senas')
ROLES = ('letras', 'numeros', 'senas', 'nada')       # lo que puede hacer cada mano
WRITERS = ROLES[:2]
SIDES = ('izquierda', 'derecha')
VOICE_MODES = ('todo', 'palabra', 'frase', 'manual')      # «todo»: también cada letra
SIGN_MOVING = 1.3       # palmas por segundo: por encima no se lee una seña fija
LETTER_MOVING = 2.2     # las letras toleran algo más de temblor
LETTER_HOLD = .4        # ajustable: mostrar la letra para escribirla
LETTER_REPEAT = 1.5     # ajustable: seguir mostrándola para repetirla (0 = no repetir)
WORD_PAUSE = 1.0        # ajustable: segundos sin manos para cerrar la palabra
LETTER_FLOOR = .55      # confianza mínima; cuanto más justa, más hay que sostener la letra
DOUBLE_SLIDE = .55      # palmas que se desliza o rebota la mano para doblar una letra
GUIDED = .30            # con guía: basta que la letra esperada sea una candidata clara
OWN_LETTER = .6         # parecido mínimo para que tu letra entrenada gane al alfabeto incluido
AUTO_SIMILARITY = .55   # señas propias: por debajo hay que sostenerla el doble (o responder, si es un movimiento)
MODEL_FLOOR = .60       # modelo del corpus: por debajo ni siquiera se propone
PROPOSAL_SECONDS = 10.
SPACE_HOLD = .5         # ajustable: mano abierta para poner un espacio
SECOND_HAND = .55       # tamaño relativo mínimo: una mano lejana es de otra persona
SIDE_MEMORY = .6        # segundos de evidencia para decidir si es la mano derecha o la izquierda
SIGN_ORDERS = {ERASE: 'Pulgar abajo: borrar todo', SPEAK: 'Pulgar arriba: decir todo'}
HAND_LOST = .5          # segundos sin leer letras tras dejar de ver la segunda mano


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
    tags: tuple = ('', '')         # qué hace cada mano: izquierda, derecha
    reads: tuple = (('', 0.), ('', 0.))       # qué lee cada mano y cuánto falta para escribirlo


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


class Motion:
    """Rapidez de las muñecas, en palmas por segundo."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous, self.speed = None, 0.

    def update(self, iso, now):
        wrists = iso[:, 0, :2]
        palms = np.linalg.norm(iso[:, 9, :2] - wrists, axis=1)
        if self.previous is not None:
            old_wrists, old_time = self.previous
            dt = now - old_time
            step = np.linalg.norm(wrists - old_wrists, axis=1) / np.maximum(palms, 1e-3)
            step = step[np.isfinite(step)]
            if dt > 0 and len(step):
                # suavizado por tiempo: se comporta igual a 10 que a 30 imágenes por segundo
                blend = 1 - float(np.exp(-dt / .07))
                self.speed += blend * (min(float(step.max()) / dt, 12.) - self.speed)
        self.previous = (wrists.copy(), now)
        return self.speed


class Engine:
    def __init__(self, recognizer, alphabet=None, mode='senas', hold=HOLD_SECONDS, lsp=None, letters=None, digits=None):
        self.recognizer = recognizer         # señas propias
        self.letters = letters or Recognizer([])      # letras entrenadas por la persona
        self.guide = self.pace = None
        self.alphabet = alphabet             # alfabeto incluido (o None)
        self.digits = digits                 # números incluidos (o None)
        self.lsp = lsp                       # modelo experimental del corpus
        self.use_model = False
        self.model_floor = MODEL_FLOOR
        self.ask = True                      # preguntar «¿Dijiste…?» ante un movimiento dudoso
        self.paused = False                  # secciones donde no se debe escribir nada
        self.voice_mode = 'todo'
        self.hold = hold
        self.letter_hold = LETTER_HOLD
        self.letter_repeat = LETTER_REPEAT
        self.word_pause = WORD_PAUSE
        self.space_hold = SPACE_HOLD
        self.countdown = 2.5                 # para prepararse antes de grabar
        self.question = PROPOSAL_SECONDS     # cuánto espera una respuesta a «¿Dijiste…?»
        self.left_handed = False
        self.guide = None                    # texto que se practica
        self.target = None                   # letra que se quiere aprender
        self.pace = None                     # medición del ritmo personal
        self.message = Message()
        self.pending = None
        self.confirmer = Confirmer(hold)
        self.segmenter = MotionSegmenter()
        self.sign_segmenter = MotionSegmenter()      # señas propias mientras se deletrea
        self.sign_confirmer = Confirmer(hold)
        self.motion, self.sign_motion = Motion(), Motion()
        self._history = deque(maxlen=20)     # señas recientes: espacio habitual de la persona
        self._unspoken = False               # hay señas nuevas sin leer (voz por frase)
        self._hands_seen = 0.
        self.roles = ('senas', 'letras')     # (izquierda, derecha)
        self.set_mode(mode)

    @property
    def model_active(self):
        return self.mode == 'senas' and self.use_model and self.lsp is not None

    @property
    def mode(self):
        return 'senas' if self.roles == ('senas', 'senas') and not self.guide and not self.pace else 'letras'

    def set_mode(self, mode):
        """'letras': una mano deletrea y la otra dice señas. 'senas': las dos dicen señas."""
        if mode not in MODES:
            raise ValueError('Modo desconocido.')
        self.set_roles(*(('senas', 'senas') if mode == 'senas' else
                         ('letras', 'senas') if self.left_handed else ('senas', 'letras')))

    def set_roles(self, left, right):
        if left not in ROLES or right not in ROLES:
            raise ValueError('Función de mano desconocida.')
        self.roles = left, right
        self.reset()

    def reset(self):
        """Reinicia la lectura; el mensaje se conserva."""
        self.confirmer.reset()
        self.segmenter.reset()
        self.sign_segmenter.reset()
        self.sign_confirmer.reset()
        self._side = self._side_time = 0.       # > 0: mano derecha; < 0: izquierda
        self._side_wrist = None
        self._hand_since = None      # desde cuándo se ve alguna mano
        self._both_since = None      # desde cuándo se ven las dos
        self._both_seen = -10.
        self._forget()
        self._role_read = None
        self._active = None          # mano que escribe cuando las dos pueden hacerlo
        self._signer = 0             # mano que dice señas
        self.reading = 'letras'      # lo que lee ahora la mano que escribe
        self.pending = None
        self.motion.reset()
        self.sign_motion.reset()
        self._last_dynamic = (None, -10.)
        self._empty_since = None
        self._notice = None
        self._typed = None           # (letra, cuándo, alternativas) de la última escrita
        self._steady = None          # (letra, cuándo) leída con la mano quieta
        self._anchor, self._slid, self._no_slide = None, False, -1.

    def _forget(self):
        for model in (self.alphabet, self.digits):
            if model:
                model.reset()

    # ---------- mensaje y voz ----------
    def _speech(self, text):
        return text.lower() if text and self.voice_mode in ('todo', 'palabra') else None

    def add_word(self, word):
        """Palabra elegida con el ratón. Devuelve qué pronunciar."""
        self.message.add_word(word)
        return self._speech(word.replace('_', ' '))

    def finish_word(self):
        word = self.message.space()
        return None if self.voice_mode == 'todo' and len(word) == 1 else self._speech(word)      # ya se dijo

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
    def process(self, raw, now, size):
        """raw [2,21,3] normalizado por MediaPipe; size = (ancho, alto)."""
        iso = isotropic(raw, size[0] / size[1])
        view = View(hands=int(np.isfinite(iso).all(axis=(1, 2)).sum()))
        if self.paused:
            view.status = 'Reconocimiento en pausa en esta sección'
            return view
        if self.pending and now - self.pending.created > self.question:
            self.pending = None
        iso = self._without_rest(iso, view)
        self._reads, self._beside = [('', 0.), ('', 0.)], View()
        if view.hands and not np.isfinite(iso[:, 0, 0]).any():
            self._empty_since = self._steady = None
            self.confirmer.update(None, now)
            self.sign_confirmer.update(None, now)
            view.status = 'En descanso: no escribo nada'
        else:
            (self._spell if self.mode == 'letras' else self._signs)(iso, now, view)
        self._coach(iso, view)
        beside = self._beside                # las dos manos pueden terminar lo suyo en el mismo instante
        letter = view.emitted if beside.speak and self.voice_mode == 'todo' and len(view.emitted or '') == 1 else None
        view.speak = ' '.join(filter(None, (beside.speak, view.speak or letter))) or None
        if beside.emitted and not view.emitted:
            view.emitted, view.status = beside.emitted, beside.status
        view.reads, view.proposal = tuple(self._reads), self.pending
        if view.emitted:
            self._unspoken = True
        if view.hands:
            self._hands_seen = now
        elif (self._unspoken and self.voice_mode == 'frase' and not self.pending
                and now - self._hands_seen >= 1.5 * self.word_pause):
            self._unspoken = False           # manos abajo: se lee la frase completa una vez
            view.speak = self.finish_phrase()
        return view

    # ---------- letras ----------
    def _spell(self, iso, now, view):
        letters, other, both = self._split(iso, now)
        if self._own_sign(iso, letters, other, both, now, view):
            return
        iso = letters
        if not np.isfinite(iso[:, 0, 0]).any():
            if view.hands:                        # solo hay una mano que no escribe
                self._empty_since = None
                self.confirmer.update(None, now)
                view.status = view.status or 'Esta mano está apagada'
            else:
                self._no_hand(now, view)
            return
        self.reading = self._reader()
        self._empty_since = None
        hand = main_hand(iso)
        moving = self.motion.update(iso, now) > LETTER_MOVING
        if self._own_gesture(iso, now, view):
            return
        letter, confidence, options = self._read(hand, iso, now)
        model = self.digits if self.reading == 'numeros' else self.alphabet
        floor = model.accept if model else LETTER_FLOOR
        accepted = letter if letter and confidence >= floor and not moving else None
        view.label = letter if confidence >= .4 else None
        view.similarity = confidence
        self._reads[self._active] = view.label or '', 0.
        if self.pace:
            self.pace.update(accepted if letter not in ORDERS else None, True, now)
            view.status = 'Midiendo tu ritmo…'
            return
        if self._included_gesture(accepted, options, now, view):
            return
        self._double(hand, moving, accepted, now)
        # una lectura justa debe sostenerse más; una clara se escribe enseguida
        hold = self.letter_hold * float(np.clip(1 + 2.4 * (.88 - confidence), 1, 2.2))
        hold = self.space_hold if accepted in ORDERS else hold
        repeat = 0. if accepted in ORDERS or self.guide else self.letter_repeat
        emitted = self.confirmer.update(accepted, now, hold, repeat)
        view.progress, view.repeat = self.confirmer.progress, self.confirmer.repeat_progress
        view.status = ('En movimiento…' if moving else 'Mantén la mano así' if view.progress
                       else 'Sigue así para repetirla, o cambia de letra' if view.repeat
                       else 'No la distingo: mira la foto' if not accepted else
                       'Haz el siguiente número' if self.reading == 'numeros' else
                       'Haz la siguiente letra, o abre la mano para un espacio')
        if emitted:
            self._write(view, emitted, options, now)
        self._reads[self._active] = view.label or '', view.progress

    def role(self, slot):
        """Qué hace una mano ahora. Sin señas de una mano, la mano de las señas también escribe."""
        role, other = self.roles[slot], self.roles[1 - slot]
        if self.guide or self.pace:
            return 'letras'
        if role == 'senas' and other in WRITERS and not self.recognizer.one_hand:
            return other
        return role

    def _without_rest(self, iso, view):
        """Quita las manos en descanso."""
        own, away = REST in self.letters.static, turned(iso)
        for slot in range(2):
            if not np.isfinite(iso[slot, 0, 0]):
                continue
            alone = np.full_like(iso, np.nan)
            alone[slot] = iso[slot]
            rest = resting(iso[slot]) or bool(away[slot]) and not thumb(iso[slot])
            if rest and away[slot] and self.role(slot) == 'senas':        # una seña propia puede mostrar el dorso
                rest = not (self.recognizer.turned or self.model_active or self.recognizer.classify_frame(alone, self.recognizer.backs.__contains__).label)
            if own and not rest:
                rest = self.letters.classify_frame(alone, lambda x: x == REST).label is not None
            view.tags = tuple('descanso' if rest and i == slot else self.role(slot) if i == slot else t
                              for i, t in enumerate(view.tags))
            if rest:
                iso[slot] = np.nan
        return iso

    def _hand_slot(self, iso, now):
        """Qué mano es la única visible. Se decide con varios cuadros: uno suelto puede equivocarse."""
        slot = int(np.isfinite(iso[1]).all())
        wrist = iso[slot, 0, :2]
        palm = float(np.linalg.norm(iso[slot, 9, :2] - wrist))
        if (self._side_wrist is None or now - self._side_time > .3
                or np.linalg.norm(wrist - self._side_wrist) > 2.5 * palm):
            self._side, self._side_time = 0., now - .05           # es otra mano
        step = min(now - self._side_time, .2) * (1 if slot else -1)
        self._side = float(np.clip(self._side + step, -SIDE_MEMORY, SIDE_MEMORY))
        self._side_time, self._side_wrist = now, wrist.copy()
        return int(self._side > 0) if abs(self._side) > 1e-6 else slot

    def _split(self, iso, now):
        """Separa las manos por su función: (la que escribe, la que dice señas, ¿dos comparables?)."""
        letters, other = np.full_like(iso, np.nan), np.full_like(iso, np.nan)
        seen = np.isfinite(iso).all(axis=(1, 2))
        if not seen.any():
            return letters, other, False
        sizes = np.where(seen, np.linalg.norm(iso[:, 9, :2] - iso[:, 0, :2], axis=1), 0.)
        both = bool(seen.all() and sizes.min() >= SECOND_HAND * sizes.max())
        if both:
            self._side_wrist = None
            slots = {0: 0, 1: 1}                              # ranura -> mano
        else:
            big = int(np.argmax(sizes))
            alone = np.full_like(iso, np.nan)
            alone[big] = iso[big]
            slots = {big: self._hand_slot(alone, now)}
        writers = [i for i, side in slots.items() if self.role(side) in WRITERS]
        for i, side in slots.items():
            if self.role(side) == 'senas':
                other[i], self._signer = iso[i], side
        if writers:
            pick = next((i for i in writers if slots[i] == self._active), max(writers, key=lambda i: sizes[i]))
            role = self.role(slots[pick])
            if slots[pick] != self._active or role != self._role_read:
                self._forget()
            self._active, self._role_read = slots[pick], role
            letters[pick] = iso[pick]
        return letters, other, both

    def _own_sign(self, iso, letters, other, both, now, view):
        """Una mano deletrea y la otra dice señas, a la vez. True = la seña ocupa las dos manos."""
        signs = self.recognizer
        if not signs.labels or 'senas' not in self.roles or self.guide or self.pace:
            return False
        two_hands = signs.two_hands and 'nada' not in self.roles
        present = np.isfinite(iso[:, 0, 0]).any()
        if not present:
            self._hand_since = self._both_since = None
            self.sign_confirmer.update(None, now)
            return False
        if self._hand_since is None:
            self._hand_since = now
        if both and self._both_since is None:
            self._both_since = now
        if signs.dynamic:
            segment = self.sign_segmenter.update(iso if both and two_hands else other, now)
            result = signs.classify_sequence(segment.frames) if segment else None
            if result and result.label:
                self._write_sign(view, result.label, result.similarity, now)
                return True
        if both and two_hands:
            self._both_seen = now
        elif now - self._both_seen < HAND_LOST:              # bajando las manos: todavía no son letras
            self.confirmer.update(None, now)
            view.status = 'Seña con dos manos'
            return True
        if not np.isfinite(other[:, 0, 0]).any() and not (both and two_hands):
            self._both_since = self._both_since if both else None
            self.sign_confirmer.update(None, now)
            return False
        moving = self.sign_motion.update(iso if both else other, now) > SIGN_MOVING
        result = None
        if not moving:
            result = signs.classify_frame(iso) if both and two_hands else None
            if (not result or not result.label) and signs.one_hand:
                result = signs.classify_frame(other)
        label = result.label if result else None
        order = self._hand_order(other) if not label and not moving else None
        label = label or order
        emitted = self.sign_confirmer.update(label, now, self._sign_hold(order, result))
        read = (label or '').replace('_', ' '), 1. if emitted else self.sign_confirmer.progress
        for side in (0, 1) if both and two_hands else (self._signer,):
            self._reads[side] = read
        if np.isfinite(letters[:, 0, 0]).any() and not two_hands:       # cada mano sigue con lo suyo
            self._say(self._beside, emitted, now)
            return False
        self._empty_since = self._steady = None
        self.confirmer.update(None, now)
        self._forget()
        view.progress = self.sign_confirmer.progress
        view.label = label.replace('_', ' ') if label else None
        side = next((SIDES[i] for i in (1, 0) if self.roles[i] in WRITERS), None)
        view.status = (SIGN_ORDERS[order] if order else 'Mantén tu seña' if label else 'En movimiento…' if moving else
                       'Dos manos: haz tu seña, o baja una para deletrear' if both else
                       'Esta mano dice tus señas' + (f'; escribe con la {side}' if side else ''))
        self._say(view, emitted, now)
        return True

    def _say(self, view, emitted, now):
        if emitted in SIGN_ORDERS:
            self._write(view, emitted, (), now)
        elif emitted:
            self._write_sign(view, emitted, 1., now)

    def _write_sign(self, view, label, similarity, now):
        """Añade la seña al mensaje; quita la letra leída sin querer al levantar las manos."""
        if (self.recognizer.uses_two(label) and self._typed and self._hand_since is not None and self._both_since is not None
                and self._typed[1] - self._hand_since < 1.2 and self._both_since - self._typed[1] < .8
                and self.message.current.endswith(self._typed[0])):
            self.message.undo()
        spoken, self._typed = self.finish_word(), None
        self._offer(view, label, 'propia', similarity, now)
        view.speak = ' '.join(filter(None, (spoken, view.speak))) or None

    def model_of(self, name):
        """Puntos de ejemplo de una letra o un número, o None."""
        source = self.digits if name and name.isdigit() else self.alphabet
        return getattr(source, 'guides', {}).get(name)

    @property
    def wanted(self):
        """Letra que la persona está practicando, si hay alguna."""
        if self.mode != 'letras' or self.pace:
            return None
        return self.guide.expected if self.guide else self.target

    def _coach(self, iso, view):
        """Qué dedo corregir. Decide la lectura; la geometría solo aconseja."""
        wanted = self.wanted
        model = self.model_of(wanted)
        hand = main_hand(iso)
        if model is None or not np.isfinite(hand[0, 0]):
            return
        marks, view.advice, _ = compare(hand, model)
        start = next((a for a, b in MOVING_LETTERS.items() if b == wanted), None)
        if view.label == wanted or view.emitted:
            view.marks, view.advice = (True,) * 5, '¡Así es! Mantenla'
        elif start and MOVING_LETTERS.get(view.label) == wanted:
            view.marks, view.advice = (True,) * 5, 'Bien: ahora haz el movimiento de la flecha'
        elif all(marks):
            view.advice = f'Casi: todavía se parece a la {view.label}' if view.label else 'Casi: imita la foto'
        elif any(marks):                          # si nada coincide aún, todo en rojo no ayuda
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
            self._forget()
            self.motion.reset()
            self._steady = None
        if away >= self.word_pause:
            view.speak = self.finish_word()
        view.status = 'Muestra una letra con la mano'

    def _reader(self):
        """'letras' o 'numeros': manda lo que se practica; si no, la función de la mano."""
        wanted = self.wanted
        if wanted and wanted not in ORDERS:
            return 'numeros' if wanted.isdigit() else 'letras'
        return 'letras' if self.pace else self._role_read

    def _order(self, iso):
        """Gesto que manda en vez de escribir."""
        hand = main_hand(iso)
        if not np.isfinite(hand[0, 0]):
            return None
        if any(x in self.letters.static for x in ORDERS):
            own = self.letters.classify_frame(iso, ORDERS.__contains__)
            if own.label and own.similarity >= OWN_LETTER:
                return own.label
        way = thumb(hand)
        return ERASE if way < 0 else SPEAK if way > 0 else SWITCH if three_out(hand) else None

    def _switch(self):
        """La mano que escribe pasa de letras a números, o al revés."""
        new = 'letras' if self._role_read == 'numeros' else 'numeros'
        slots = [self._active] if self.roles[self._active] in WRITERS else range(2)
        self.roles = tuple(new if i in slots and x in WRITERS else x for i, x in enumerate(self.roles))
        self._role_read = new
        self._forget()
        return f'Ahora escribes {"números" if new == "numeros" else "letras"}'

    def _hand_order(self, iso):
        """Los gestos que también sirven en la mano de las señas."""
        order = self._order(iso)
        return order if order in SIGN_ORDERS else None

    def _sign_hold(self, order, result):
        """Una seña dudosa no se pregunta: basta sostenerla el doble."""
        if order:
            return self.space_hold
        return self.hold * (2 if result and result.label and result.similarity < AUTO_SIMILARITY else 1)

    def _read(self, hand, iso, now):
        """(letra, número u orden, confianza, alternativas) en este instante."""
        order = self._order(iso)
        if order and not (self.guide and order != SPACE):
            return order, 1., ()
        numbers = self.reading == 'numeros'
        if not numbers and open_hand(hand):           # con números, la mano abierta es el 5
            return SPACE, 1., ()
        model = self.digits if numbers else self.alphabet
        letter, confidence, options = None, 0., ()
        if model:
            letter, confidence = model.predict(hand, now)
            options = model.top
            wanted = self.guide.expected if self.guide else None
            if wanted and dict(options).get(wanted, 0.) >= GUIDED:
                letter, confidence = wanted, max(confidence, .8)
        if self.letters.static:
            own = self.letters.classify_frame(iso, lambda x: x not in ORDERS and x.isdigit() == numbers)
            if own.label and (own.similarity >= OWN_LETTER or not model):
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
        if accepted and accepted not in ORDERS:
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
        elif letter == SWITCH:
            view.status = self._switch()
            view.speak, self._typed = self.finish_word(), None
        elif letter == SPEAK:                     # también es el «Sí» de «¿Dijiste…?»
            view.status, self._typed = 'Diciendo el mensaje', None
            if self.pending:
                view.speak, view.status = self.accept_pending(), 'Añadida al mensaje'
            else:
                self.message.space()
                view.speak, self._unspoken = self.message.spoken, False
        elif letter == ERASE:                     # también es el «No» de «¿Dijiste…?»
            view.status, self._typed = 'Borrado', None
            if self.pending:
                self.pending = None
            else:
                self.message.clear()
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
        label, similarity, result = None, 0., None
        if not view.hands:
            self.motion.reset()
            view.status = 'Muestra tus manos a la cámara'
        elif self.motion.update(iso, now) > SIGN_MOVING:
            view.status = 'En movimiento…'
        elif model.static:
            result = model.classify_frame(iso)
            label, similarity = result.label, result.similarity
            view.status = 'Mantén la seña' if label else 'Seña no reconocida'
        else:
            view.status = 'Haz la seña y detén las manos al terminar'
        if self._notice and now - self._notice[0] < 1.5 and label is None:
            view.status = self._notice[1]
        seen = np.isfinite(iso[:, 0, 0])
        apart = seen.all() and label is None and model.one_hand        # dos manos, cada una con su seña
        slots = {i: i if seen.all() else self._hand_slot(iso, now) for i in np.flatnonzero(seen)}
        for side, confirmer in enumerate((self.sign_confirmer, self.confirmer)):
            slot = next((i for i, s in slots.items() if s == side), None)
            joint = seen.all() and not apart
            if slot is None or joint and side == 0:
                confirmer.update(None, now)
                continue
            hand, found = iso, result
            if apart:
                hand = np.full_like(iso, np.nan)
                hand[slot] = iso[slot]
                found = model.classify_frame(hand) if result else None
                label = found.label if found else None
            order = self._hand_order(hand) if label is None else None
            emitted = confirmer.update(label or order, now, self._sign_hold(order, found))
            read = (label or order or '').replace('_', ' '), 1. if emitted else confirmer.progress
            for s in (0, 1) if joint else (side,):
                self._reads[s] = read
            if order:
                view.status = SIGN_ORDERS[order]
            if read[0] and confirmer.progress >= view.progress:
                view.label, view.progress = read[0], confirmer.progress
                view.similarity = found.similarity if found else 0.
            said, view.speak = view.speak, None
            if emitted in SIGN_ORDERS:
                self._write(view, emitted, (), now)
            elif emitted:
                self._offer(view, emitted, 'propia', found.similarity if found else 1., now, held=True)
            view.speak = ' '.join(filter(None, (said, view.speak))) or None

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

    def _offer(self, view, label, source, similarity, now, held=False):
        """Escribe lo seguro o sostenido; lo dudoso queda como propuesta."""
        shown = label.replace('_', ' ')
        view.label, view.similarity = shown, similarity
        if source == 'propia' and (held or not self.ask or similarity >= AUTO_SIMILARITY):
            self.pending = None
            self.message.add_word(label)
            view.speak = self._speech(shown)
            view.emitted, view.status, view.progress = shown, 'Añadida al mensaje', 1.
        else:
            self.pending = Proposal(label, source, similarity, now)
            view.status = '¿Quisiste decir esto? Confirma o descarta'
