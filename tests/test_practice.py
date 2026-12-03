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
    assert engine.message.text == 'L' and not engine.message.open and spoken == ['l']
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
    assert all(a[0] > b[0] and a[1] >= b[1] and a[2] > b[2] for a, b in zip(values, values[1:]))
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
