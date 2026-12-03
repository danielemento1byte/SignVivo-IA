import numpy as np
import pytest

from conftest import FIST, HORNS, OPEN, PEACE, POINT, frame, hand, moving, still
from senaviva.gestures import Recognizer, Sample, self_test
from senaviva.tracking import unpack_hands


def static_samples(**poses):
    return [Sample(name, 'fija', still(f, seed=i)) for name, f in poses.items() for i in range(4)]


@pytest.fixture(scope='module')
def model():
    return Recognizer(static_samples(HOLA=OPEN, NO=POINT, PAZ=PEACE))


@pytest.mark.parametrize('fingers,name', [(OPEN, 'HOLA'), (POINT, 'NO'), (PEACE, 'PAZ')])
def test_recognises_trained_poses_at_other_place_and_size(model, fingers, name):
    result = model.classify_frame(frame(right=hand(fingers, at=(.2, .4), size=.2, noise=.02, seed=999)))
    assert result.label == name and result.similarity >= .5


@pytest.mark.parametrize('fingers', [FIST, HORNS])
def test_rejects_unknown_poses(model, fingers):
    assert model.classify_frame(frame(right=hand(fingers))).label is None


def test_left_handed_user_matches_right_handed_examples(model):
    mirrored = hand(PEACE)
    mirrored[:, 0] = 1 - mirrored[:, 0]
    assert model.classify_frame(frame(left=mirrored)).label == 'PAZ'


def test_handedness_label_swap_does_not_matter(model):
    assert model.classify_frame(frame(left=hand(OPEN))).label == 'HOLA'


def test_no_hands_and_wrong_hand_count_are_rejected(model):
    assert model.classify_frame(frame()).label is None
    both = frame(hand(OPEN, at=(.25, .6)), hand(OPEN, at=(.75, .6)))
    assert model.classify_frame(both).label is None


def test_two_hand_sign_uses_relative_position():
    def pair(gap, seed):
        return np.stack([frame(hand(OPEN, at=(.5 - gap, .6), noise=.02, seed=seed * 50 + i),
                               hand(FIST, at=(.5 + gap, .6), noise=.02, seed=seed * 70 + i))
                         for i in range(20)])
    model = Recognizer([Sample('JUNTAS', 'fija', pair(.1, i)) for i in range(3)])
    assert model.classify_frame(pair(.1, 9)[0]).label == 'JUNTAS'
    assert model.classify_frame(pair(.45, 9)[0]).label is None


def test_needs_minimum_samples_and_never_emits_background():
    model = Recognizer(static_samples(HOLA=OPEN)[:2])
    assert model.labels == []
    background = Recognizer(static_samples(_FONDO=FIST))
    assert background.classify_frame(frame(right=hand(FIST))).label is None


def test_dynamic_signs_by_trajectory():
    samples = [Sample(name, 'movimiento', moving(d, seed=i))
               for name, d in (('DERECHA', (1, 0)), ('ABAJO', (0, 1))) for i in range(4)]
    model = Recognizer(samples)
    assert model.classify_sequence(moving((1, 0), seed=50, n=30, size=.16)).label == 'DERECHA'
    assert model.classify_sequence(moving((0, 1), seed=51, n=18)).label == 'ABAJO'
    assert model.classify_sequence(moving((-1, -1), seed=52)).label is None


def test_self_test_counts_only_own_examples():
    report = self_test(static_samples(HOLA=OPEN, NO=POINT))
    assert report['total'] == 8 and report['correctas'] == 8 and report['erradas'] == 0


class _Result:
    def __init__(self, labels):
        point = type('P', (), {})
        self.multi_hand_landmarks, self.multi_handedness = [], []
        for i, (label, score) in enumerate(labels):
            pts = []
            for _ in range(21):
                p = point()
                p.x = p.y = p.z = .1 * (i + 1)
                pts.append(p)
            self.multi_hand_landmarks.append(type('H', (), {'landmark': pts})())
            category = type('C', (), {'label': label, 'score': score})()
            self.multi_handedness.append(type('M', (), {'classification': [category]})())


def test_two_hands_with_same_label_are_both_kept():
    out = unpack_hands(_Result([('Right', .9), ('Right', .6)]))
    assert np.isfinite(out).all()
    assert out[1, 0, 0] == pytest.approx(.1) and out[0, 0, 0] == pytest.approx(.2)


def test_detector_searches_one_hand_only_when_enough():
    from senaviva.engine import Engine
    assert Engine(Recognizer([])).hands_needed == 2
    assert Engine(Recognizer(static_samples(HOLA=OPEN))).hands_needed == 1
    pair = np.stack([frame(hand(OPEN, at=(.3, .6)), hand(FIST, at=(.7, .6)))] * 10)
    engine = Engine(Recognizer([Sample('DOS', 'fija', pair)] * 3))
    assert engine.hands_needed == 2
    engine.set_mode('letras')
    assert engine.hands_needed == 1
