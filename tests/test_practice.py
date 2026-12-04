"""Deletreo cómodo: gestos, letra doble, ritmo personal y guía (manos sintéticas)."""
import zipfile

import numpy as np
import pytest

from conftest import FIST, HORNS, OPEN, PEACE, POINT, frame, hand
from senaviva.engine import Engine
from senaviva.gestures import Recognizer
from senaviva.practice import Guide, PaceMeter, open_hand, read_reference, speed_for_hold, times_for_speed

SIZE = (480, 480)


def test_space_gesture_does_not_match_letter_shapes():
    assert open_hand(hand(OPEN))
    for pose in (FIST, POINT, PEACE, HORNS, (1, 1, 0, 0, 0)):
        assert not open_hand(hand(pose))
    assert not open_hand(np.full((21, 3), np.nan))


class Alphabet:
    """Lee la letra que indique la prueba."""
    accept = .55

    def __init__(self):
        self.letter, self.top = 'L', (('L', .9), ('D', .05), ('G', .05))

    def reset(self):
        pass

    def predict(self, points, now):
        return self.letter, .9


def make(**kw):
    engine = Engine(Recognizer([]), alphabet=Alphabet(), mode='letras')
    engine.letter_repeat = 0
    for k, v in kw.items():
        setattr(engine, k, v)
    return engine


def show(engine, pose, start, seconds=1., at=(.5, .7), fps=10):
    out = []
    raw = frame(right=pose if isinstance(pose, np.ndarray) else hand(pose, at=at))
    for i in range(int(seconds * fps)):
        out.append(engine.process(raw, start + i / fps, SIZE))
    return out


def test_open_hand_writes_a_space():
    engine = make()
    show(engine, POINT, 0)
    spoken = [v.speak for v in show(engine, OPEN, 1.2, 2) if v.speak]
    assert engine.message.text == 'L' and not engine.message.open and spoken == []      # la L ya se dijo al escribirla
    show(engine, POINT, 4)
    assert engine.message.text == 'L L'


def test_sliding_the_hand_doubles_the_letter_but_small_drift_does_not():
    for travel, expected in ((.16, 'LL'), (.02, 'L')):
        engine = make()
        show(engine, POINT, 0, at=(.4, .7))
        for i in range(1, 4):                                # 0,3 s de deslizamiento
            engine.process(frame(right=hand(POINT, at=(.4 + travel * i / 3, .7))), 1 + i / 10, SIZE)
        show(engine, POINT, 1.4, 1.2, at=(.4 + travel, .7))
        assert engine.message.current == expected


def test_correction_replaces_the_last_letter():
    engine = make()
    show(engine, POINT, 0)
    assert engine.alternatives == ('D', 'G')
    engine.replace_letter('D')
    show(engine, POINT, 1)                            # la mano sigue igual: no se vuelve a escribir
    assert engine.message.current == 'D'


def pace_of(hold, gap=.3, n=4, fps=15):
    meter, now = PaceMeter(), 0.
    for k in range(n):
        for _ in range(int(hold * fps)):
            meter.update('ABCD'[k % 4], True, now)
            now += 1 / fps
        for _ in range(int(gap * fps)):
            meter.update(None, True, now)
            now += 1 / fps
    for _ in range(int(2 * fps)):
        meter.update(None, False, now)
        now += 1 / fps
    return meter


def test_pace_adapts_to_slow_and_fast_people():
    fast, slow = pace_of(.5), pace_of(1.8)
    assert fast.done and slow.done
    assert fast.times()[0] < slow.times()[0]
    for meter, hold in ((fast, .5), (slow, 1.8)):
        write, repeat, _ = meter.times()
        assert write < hold < write + repeat          # escribe a tiempo y no repite sin querer
    assert not pace_of(.5, n=2).done                  # con dos letras no alcanza


def test_pace_measurement_never_writes():
    engine = make(pace=PaceMeter())
    show(engine, POINT, 0, 3)
    assert engine.message.text == '' and engine.pace.runs == []
    for i in range(30):
        engine.process(frame(), 3 + i / 10, SIZE)
    assert len(engine.pace.runs) in (0, 1) and engine.message.text == ''


def test_single_speed_bar_is_monotonic():
    values = [times_for_speed(s) for s in range(1, 10)]
    assert all(a[0] > b[0] and a[1] >= b[1] and a[2] >= b[2] for a, b in zip(values, values[1:]))
    assert [speed_for_hold(v[0]) for v in values] == list(range(1, 10))


def test_guide_follows_text_speaks_words_and_ignores_other_letters():
    engine = make(guide=Guide('¡Sal, ya!'))
    assert engine.guide.expected == 'S'
    show(engine, POINT, 0)                            # lee L, pero toca S
    assert engine.message.text == '' and engine.guide.expected == 'S'
    spoken = []
    for k, letter in enumerate('SALYA'):
        engine.alphabet.letter = letter
        engine.alphabet.top = ((letter, .9),)
        spoken += [v.speak for v in show(engine, POINT, 2 + 2 * k) if v.speak]
        for i in range(6):
            engine.process(frame(), 3 + 2 * k + i / 10, SIZE)
    assert engine.message.text == 'SAL YA' and spoken == ['sal', 'ya'] and engine.guide.expected is None


def test_guide_accepts_expected_letter_only_when_it_is_a_clear_candidate():
    engine = make(guide=Guide('D'))
    show(engine, POINT, 0)
    assert engine.message.text == ''
    engine.alphabet.top = (('L', .5), ('D', .45))
    show(engine, POINT, 2)
    assert engine.message.text == 'D'


def test_guide_letters_without_accents_and_enye():
    assert [x for _, x in Guide('Año, 2 él', available=[]).letters] == list('ANOEL')
    assert [x for _, x in Guide('ñu', available=['Ñ']).letters] == list('ÑU')


def test_reference_files(tmp_path):
    (tmp_path / 'a.txt').write_bytes('Hola, señor'.encode('latin-1'))
    assert read_reference(tmp_path / 'a.txt') == 'Hola, señor'
    with zipfile.ZipFile(tmp_path / 'b.docx', 'w') as z:
        z.writestr('word/document.xml', '<w:p><w:t>Buenos</w:t></w:p><w:p><w:t>d&#237;as</w:t></w:p>')
    assert read_reference(tmp_path / 'b.docx') == 'Buenos días'
    (tmp_path / 'c.txt').write_text('  ')
    (tmp_path / 'd.docx').write_bytes(b'x')
    for name in ('c.txt', 'd.docx'):
        with pytest.raises(ValueError):
            read_reference(tmp_path / name)


def two_hands(pose, at=.7):
    return frame(hand(pose, at=(.3, at)), hand(pose, at=(.7, at)))


def pair_engine():
    from senaviva.gestures import Sample
    samples = [Sample('HOLA', 'fija', np.stack([two_hands(OPEN, .7 + i / 100)] * 12)) for i in range(4)]
    engine = Engine(Recognizer(samples), alphabet=Alphabet(), mode='letras')
    engine.letter_repeat = 0
    return engine


def feed(engine, raw, start, seconds, fps=10):
    return [engine.process(raw, start + i / fps, SIZE) for i in range(round(seconds * fps))]


def test_one_hand_spells_and_two_hands_say_own_signs():
    engine = pair_engine()
    feed(engine, frame(right=hand(POINT)), 0, 3)
    said = [v.speak for v in feed(engine, two_hands(OPEN), 3, 1.5) if v.speak]
    assert engine.message.text == 'L HOLA' and said == ['hola']
    feed(engine, frame(right=hand(POINT)), 4.5, .4)              # bajando la otra mano
    assert engine.message.text == 'L HOLA'
    feed(engine, frame(right=hand(POINT)), 4.9, 1.5)
    assert engine.message.text == 'L HOLA L'
    feed(engine, two_hands(FIST), 7, 2)                          # dos manos sin seña conocida
    assert engine.message.text == 'L HOLA L'


def test_letter_read_while_raising_the_hands_is_removed_and_far_hands_are_ignored():
    engine = pair_engine()
    feed(engine, frame(right=hand(POINT)), 0, .6)
    assert engine.message.text == 'L'
    feed(engine, two_hands(OPEN), .6, 1.5)
    assert engine.message.text == 'HOLA'
    engine = pair_engine()
    feed(engine, frame(hand(OPEN, at=(.2, .3), size=.04), hand(POINT)), 0, 1)      # otra persona al fondo
    assert engine.message.text == 'L'


def down(at=(.5, .5), size=.17):
    """Puño de lado con el pulgar hacia abajo."""
    p = np.zeros((21, 3), np.float32)
    p[0] = -1., 0, 0
    for i, y in enumerate((.3, .1, -.1, -.3)):
        base = 5 + 4 * i
        p[base:base + 4, :2] = (0, y), (.35, y), (.3, y + .05), (.05, y + .05)
    p[1:5, :2] = (-.8, .3), (-.4, .5), (-.35, .9), (-.35, 1.3)
    p[:, :2] = p[:, :2] * size * (.75, 1) + at
    return p


def one_hand_engine(left_handed=False):
    from senaviva.gestures import Sample
    samples = [Sample('HOLA', 'fija', np.stack([frame(right=hand(POINT, size=.17 + i / 200))] * 12)) for i in range(4)]
    engine = Engine(Recognizer(samples), alphabet=Alphabet(), mode='letras')
    engine.letter_repeat, engine.left_handed = 0, left_handed
    engine.set_mode("letras")
    return engine


def test_one_hand_spells_and_the_other_says_signs_of_the_same_shape():
    engine = one_hand_engine()
    feed(engine, frame(right=hand(POINT)), 0, 1)
    feed(engine, frame(left=hand(POINT)), 1, 1.5)
    assert engine.message.text == 'L HOLA'
    views = feed(engine, frame(hand(FIST, at=(.2, .7)), hand(POINT, at=(.7, .7))), 2.5, 1)
    assert engine.message.text == 'L HOLA L', views[-1]          # la otra mano descansa a la vista
    swapped = one_hand_engine(left_handed=True)
    feed(swapped, frame(right=hand(POINT)), 0, 1.5)
    feed(swapped, frame(left=hand(POINT)), 1.5, 1)
    assert swapped.message.text == 'HOLA L'


def test_a_wrong_side_for_an_instant_does_not_change_the_hand():
    engine = one_hand_engine()
    feed(engine, frame(right=hand(FIST)), 0, 1)
    before = engine.message.text
    feed(engine, frame(left=hand(POINT)), 1, .4)                 # el detector se equivoca de lado
    feed(engine, frame(right=hand(POINT)), 1.4, 1)
    assert engine.message.text == before                         # ni seña ni letra nueva


def test_thumb_down_erases_everything_and_it_can_be_recovered():
    from senaviva.alphabet import Alphabet as Real
    from senaviva.practice import thumb
    assert thumb(down()) == -1 and not any(thumb(g) for g in Real().guides.values())
    net = Real()
    assert net.probabilities(down())[net.labels.index('P')] == 0             # nunca se lee como P
    engine = one_hand_engine()
    for t, side in ((0, 'right'), (4, 'left')):
        engine.message.set_text('HOLA BUENOS DIAS')
        feed(engine, frame(), t, .8)
        feed(engine, frame(**{side: down()}), t + .8, 2)
        assert engine.message.text == ''
        engine.message.restore()
        assert engine.message.text == 'HOLA BUENOS DIAS'


def test_both_hands_work_at_the_same_time():
    engine = one_hand_engine()
    views = feed(engine, frame(hand(POINT, at=(.25, .7)), hand(FIST, at=(.7, .7))), 0, 1.5)
    assert 'HOLA' in engine.message.text and len(engine.message.words) == 2          # seña y letra
    assert views[-1].reads[0][0] == 'HOLA' and views[-1].reads[1][0]
    engine.set_roles('senas', 'senas')
    engine.message.clear()
    feed(engine, frame(hand(POINT, at=(.25, .7)), hand(FIST, at=(.7, .7))), 3, 2)
    assert engine.message.text == 'HOLA'                         # la otra mano no estorba a la seña


def test_three_fingers_out_switch_letters_and_numbers():
    from senaviva.alphabet import DIGITS_PATH, Alphabet as Real
    from senaviva.practice import three_out
    assert three_out(hand((1, 1, 0, 0, 1)))
    assert not any(three_out(g) for p in (None, DIGITS_PATH) for g in (Real(p) if p else Real()).guides.values())
    engine = one_hand_engine()
    feed(engine, frame(right=hand((1, 1, 0, 0, 1))), 0, 1)
    assert engine.roles == ('senas', 'numeros')
    feed(engine, frame(), 1, .8)
    feed(engine, frame(right=hand((1, 1, 0, 0, 1))), 1.8, 1)
    assert engine.roles == ('senas', 'letras') and engine.message.text == ''


def rest(at=(.5, .4), size=.17):
    """Mano con los dedos hacia abajo."""
    p = hand(OPEN, at=(0, 0), size=size)
    p[:, :2] *= -1
    p[:, :2] += at
    return p


def back(fingers=OPEN, at=(.7, .7), size=.17):
    """Mano derecha con la palma hacia la persona."""
    return hand(fingers, at=(0, 0), size=size) * (-1, 1, 1) + (*at, 0)


def test_resting_hand_stays_in_view_without_meaning():
    from senaviva.alphabet import DIGITS_PATH, Alphabet as Real
    from senaviva.practice import resting
    assert resting(rest())
    assert not any(resting(g) for path in (DIGITS_PATH, None) for g in (Real(path) if path else Real()).guides.values())
    engine = one_hand_engine()
    feed(engine, frame(rest(at=(.2, .4)), hand(POINT, at=(.7, .7))), 0, 1)
    assert engine.message.text == 'L'
    views = feed(engine, frame(rest(at=(.2, .4)), rest(at=(.7, .4))), 1, 5)
    assert engine.message.current == 'L' and views[-1].status.startswith('En descanso')      # ni espacio ni letra
    feed(engine, frame(hand(POINT, at=(.2, .7)), rest(at=(.7, .4))), 6, 1.5)
    assert engine.message.text == 'L HOLA'


def test_included_signs_do_not_wake_a_resting_hand():
    from senaviva.config import ROOT
    from senaviva.packages import read_package
    from senaviva.gestures import Sample
    signs = read_package(ROOT / 'bibliotecas' / 'Para_exponer.svp')[1]
    engine = one_hand_engine()
    engine.recognizer = Recognizer([Sample(i['etiqueta'], 'fija', a) for i, arrays in signs for a in arrays])
    assert not engine.recognizer.backs
    engine.set_roles('senas', 'senas')
    for k, pose in enumerate((OPEN, FIST, POINT, PEACE)):
        feed(engine, frame(right=back(pose)), 2 * k, 2)
    assert engine.message.text == ''


def test_turning_the_palm_rests_without_bending_the_wrist():
    from senaviva.alphabet import DIGITS_PATH, Alphabet as Real
    from senaviva.gestures import Sample
    from senaviva.practice import turned
    guides = [g for m in (Real(), Real(DIGITS_PATH)) for g in m.guides.values()]
    assert not any(turned(np.stack([g, g]))[1] or turned(np.stack([g * (-1, 1, 1)] * 2))[0] for g in guides)
    engine = one_hand_engine()
    feed(engine, frame(right=hand(POINT)), 0, 1)
    for k, pose in enumerate((OPEN, FIST, POINT)):               # la mano suelta, como salga
        views = feed(engine, frame(right=back(pose)), 1 + 2 * k, 2)
        assert engine.message.current == 'L' and views[-1].status.startswith('En descanso')
    both = frame(right=back())
    both[0] = back() * (-1, 1, 1) + (1, 0, 0)                    # también la mano de las señas
    assert feed(engine, both, 8, 1)[-1].tags == ('descanso', 'descanso')
    own = [Sample('CASA', 'fija', np.stack([frame(right=back(size=.17 + i / 200))] * 12)) for i in range(4)]
    engine = Engine(Recognizer(own), alphabet=Alphabet(), mode='senas')
    feed(engine, frame(right=back()), 0, 1.5)
    assert engine.message.text == 'CASA'                         # si una seña muestra el dorso, se respeta


def real_engine(left='senas', right='letras'):
    from senaviva.alphabet import DIGITS_PATH, Alphabet as Real
    engine = Engine(Recognizer([]), alphabet=Real(), digits=Real(DIGITS_PATH), mode='letras')
    engine.letter_repeat = 0
    engine.set_roles(left, right)
    return engine, engine.digits.guides, engine.alphabet.guides


def shown(points, at=(.6, .6), size=.17):
    p = np.array(points, np.float32) * size
    p[:, :2] = p[:, :2] * (.75, 1) + at
    return p


def up():
    p = down(at=(.5, .5))
    p[:, 1] = 1 - p[:, 1]
    return p


def test_numbers_do_not_clash_with_letters_or_spaces():
    engine, digits, letters = real_engine()
    feed(engine, frame(right=shown(letters['V'])), 0, 1)
    assert engine.message.text == 'V'
    said = [v.speak for v in feed(engine, frame(right=up()), 1, 1) if v.speak]
    assert said == ['v'] and engine.message.text == 'V'          # pulgar arriba: lo dice todo sin esperar
    engine.set_roles('senas', 'numeros')
    at = 2
    for name in '259':
        feed(engine, frame(right=shown(digits[name])), at, 1.2)
        at += 1.2
    assert engine.message.text == 'V 259'                        # el 2 es igual a la V y el 5 a la mano abierta
    said = [v.speak for v in feed(engine, frame(right=up()), at, 1) if v.speak]
    assert said == ['v 259']


def test_each_hand_can_write_its_own_thing_or_be_off():
    engine, digits, letters = real_engine('numeros', 'letras')
    feed(engine, frame(left=shown(digits['2'] * (-1, 1, 1), at=(.4, .6))), 0, 1)
    feed(engine, frame(), 1, 2)
    feed(engine, frame(right=shown(letters['V'])), 3, 1)
    assert engine.message.text == '2 V'
    engine, digits, letters = real_engine('letras', 'nada')
    feed(engine, frame(right=shown(letters['V'])), 0, 2)
    assert engine.message.text == ''


def test_practice_text_can_include_numbers():
    engine, digits, letters = real_engine()
    guide = Guide('V 25', [*letters, *digits])
    engine.guide = guide
    for i, hand_ in enumerate((letters['V'], digits['2'], digits['5'])):
        feed(engine, frame(right=shown(hand_)), 1.2 * i, 1.2)
    assert guide.expected is None and engine.message.text == 'V 25'
