"""Alfabeto peruano incluido: lectura de sus propios modelos, guía y rechazo."""
import json

import numpy as np
import pytest

from conftest import frame
from senaviva.alphabet import PATH, Alphabet, compare, load_optional
from senaviva.engine import Engine
from senaviva.gestures import Recognizer
from senaviva.practice import open_hand
from senaviva.spelling import LETTERS

SIZE = (480, 480)
STATIC = [x for x in LETTERS if x not in 'JÑZ']


@pytest.fixture(scope='module')
def alphabet():
    return Alphabet()


def pose(alphabet, letter, side=1, size=.15):
    p = alphabet.guides[letter] * (side * size, size, size)
    p[:, :2] += (.5, .7)
    return p.astype(np.float32)


def test_every_letter_has_guide_and_is_read_with_either_hand(alphabet):
    assert set(alphabet.guides) == set(LETTERS) and alphabet.letters == sorted(LETTERS)
    for side in (1, -1):
        for letter in STATIC:
            alphabet.reset()
            got, confidence = alphabet.predict(pose(alphabet, letter, side), 0.)
            assert got == letter and confidence > alphabet.accept, (letter, side, got)
            assert not open_hand(pose(alphabet, letter, side))


def test_coach_accepts_the_letter_and_names_the_wrong_finger(alphabet):
    for letter in STATIC:
        assert all(compare(pose(alphabet, letter, -1), alphabet.guides[letter])[0])
    marks, advice, _ = compare(pose(alphabet, 'L'), alphabet.guides['A'])
    assert not marks[1] and advice == 'Dobla el índice'


def test_spelling_a_word_with_guides_and_target(alphabet):
    engine = Engine(Recognizer([]), alphabet, mode='letras')
    engine.letter_repeat, now = 0., 0.
    for letter in 'HOLA':
        for _ in range(10):                       # 1 s por letra a 10 imágenes por segundo
            engine.process(frame(right=pose(alphabet, letter)), now, SIZE)
            now += .1
    assert engine.message.current == 'HOLA'
    engine.target = 'A'
    assert all(engine.process(frame(right=pose(alphabet, 'A')), now, SIZE).marks)
    for _ in range(8):
        now += .1
        view = engine.process(frame(right=pose(alphabet, 'L')), now, SIZE)
    assert not all(view.marks) and 'índice' in view.advice


def test_missing_or_broken_file_does_not_stop_the_app(tmp_path):
    assert load_optional(tmp_path / 'no.npz') == (None, '')
    (tmp_path / 'x.npz').write_bytes(b'x')
    assert 'no disponible' in load_optional(tmp_path / 'x.npz')[1]


def test_published_metrics_exist():
    json.loads(PATH.with_suffix('.json').read_text(encoding='utf-8'))
