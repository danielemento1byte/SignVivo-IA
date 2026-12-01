"""Confirmación, texto, segmentación, motor y grabación."""
import numpy as np
import pytest

from conftest import FIST, OPEN, POINT, frame, hand, moving, still
from senaviva.calibration import distance_hint, estimate_profile, load_profile, save_profile
from senaviva.confirm import Confirmer, Message
from senaviva.engine import Engine
from senaviva.gestures import Recognizer, Sample
from senaviva.recorder import Recorder
from senaviva.segmentation import MotionSegmenter

SIZE = (480, 480)
DT = 1 / 20


def feed(confirmer, label, start, seconds):
    out = []
    for i in range(int(round(seconds / DT))):
        got = confirmer.update(label, start + i * DT)
        if got:
            out.append(got)
    return out, start + seconds


def test_confirms_once_after_hold_and_requires_release():
    c = Confirmer(1.2)
    early, t = feed(c, 'A', 0, 1.0)
    assert early == []
    got, t = feed(c, 'A', t, 3.0)
    assert got == ['A']                      # sin repeticiones al sostener
    brief, t = feed(c, None, t, .15)
    again, t = feed(c, 'A', t, 2.0)
    assert brief == [] and again == []       # un parpadeo no la libera
    _, t = feed(c, None, t, .6)
    assert feed(c, 'A', t, 2.0)[0] == ['A']


def test_short_dropout_keeps_progress_long_one_resets():
    c = Confirmer(1.0)
    _, t = feed(c, 'A', 0, .7)
    _, t = feed(c, None, t, .15)
    assert feed(c, 'A', t, .3)[0] == ['A']
    c.reset()
    _, t = feed(c, 'A', 0, .7)
    _, t = feed(c, None, t, .6)
    assert feed(c, 'A', t, .5)[0] == []


def test_alternating_labels_never_confirm():
    c = Confirmer(1.0)
    assert not any(c.update('A' if (i // 8) % 2 else 'B', i * DT) for i in range(200))


def test_message_letters_words_undo():
    t = Message()
    for letter in 'sol':
        t.add_letter(letter)
    assert t.text == 'SOL'
    t.undo()
    assert t.text == 'SO'
    assert t.space() == 'SO' and t.space() == ''
    t.add_word('BUENOS_DIAS')
    assert t.text == 'SO BUENOS DIAS' and t.spoken == 'so buenos dias'
    t.undo()
    assert t.text == 'SO'
    t.clear()
    t.undo()
    assert t.text == ''


def run_engine(engine, frames, start=0.):
    views = [engine.process(f, start + i * DT, SIZE) for i, f in enumerate(frames)]
    return [v.emitted for v in views if v.emitted], start + len(frames) * DT


def static_engine():
    return Engine(Recognizer([Sample(n, 'fija', still(f, seed=i)) for n, f in
                              (('HOLA', OPEN), ('NO', POINT)) for i in range(4)]))


def test_no_hands_never_emits():
    assert run_engine(static_engine(), [frame()] * 200)[0] == []


def test_static_sign_emitted_once_with_speech():
    engine = static_engine()
    views = [engine.process(f, i * DT, SIZE) for i, f in enumerate(still(OPEN, n=80, seed=7))]
    assert [v.speak for v in views if v.speak] == ['hola'] and engine.message.text == 'HOLA'


def test_unknown_pose_and_fast_movement_emit_nothing():
    engine = static_engine()
    assert run_engine(engine, still(FIST, n=80))[0] == []
    sweep = np.stack([frame(right=hand(OPEN, at=(.3 + .4 * (i % 10) / 10, .6))) for i in range(100)])
    assert run_engine(engine, sweep, 10)[0] == []


def test_transition_between_two_signs_emits_only_those():
    engine = static_engine()
    first, t = run_engine(engine, still(OPEN, n=40, seed=3))
    middle, t = run_engine(engine, [frame(right=hand((1, 1, 0, 0, 0)))] * 6, t)
    second, t = run_engine(engine, still(POINT, n=40, seed=4), t)
    assert first + middle + second == ['HOLA', 'NO']


def test_dynamic_sign_end_to_end():
    def clip(direction, seed):
        core = moving(direction, seed=seed, n=16)
        return np.concatenate([np.repeat(core[:1], 10, 0), core, np.repeat(core[-1:], 14, 0)])

    def record(direction, seed):
        segmenter = MotionSegmenter()
        for i, f in enumerate(clip(direction, seed)):
            segment = segmenter.update(f, i * DT)
            if segment:
                return segment.frames
        raise AssertionError('sin segmento')

    samples = [Sample(n, 'movimiento', record(d, i)) for n, d in
               (('VEN', (1, 0)), ('BAJA', (0, 1))) for i in range(4)]
    engine = Engine(Recognizer(samples))
    assert run_engine(engine, clip((1, 0), 33))[0] == ['VEN']


def test_segment_closes_when_hands_leave():
    segmenter = MotionSegmenter()
    frames = list(moving((1, 0), n=16)) + [frame()] * 15
    results = [segmenter.update(f, i * DT) for i, f in enumerate(frames)]
    done = [r for r in results if r]
    assert len(done) == 1 and done[0].reason == 'hands_gone' and not segmenter.recording
    assert np.isfinite(done[0].frames[-1]).any()


def test_recorder_collects_requested_examples():
    recorder = Recorder('fija', 3)
    t = 0.
    for i in range(600):
        t = i * DT
        if recorder.update(frame(right=hand(OPEN, noise=.01, seed=i)), t):
            break
    assert recorder.done and len(recorder.samples) == 3 and t < 15


def test_recorder_rejects_empty_capture():
    recorder = Recorder('fija', 1)
    for i in range(200):
        recorder.update(frame(), i * DT)
    assert not recorder.samples and 'repite' in recorder.problem


def test_recorder_dynamic_uses_segmentation():
    recorder = Recorder('movimiento', 1)
    core = moving((1, 0), n=16)
    clip = [core[0]] * 60 + list(core) + [core[-1]] * 20
    for i, f in enumerate(clip):
        recorder.update(f, i * DT)
    assert recorder.done and len(recorder.samples[0]) >= 10


def test_calibration_roundtrip_and_hints(tmp_path):
    profile = estimate_profile(still(OPEN, n=30))
    assert profile.dominant == 'derecha'
    path = tmp_path / 'perfil.json'
    save_profile(path, profile)
    assert load_profile(path) == profile
    assert 'Acércate' in distance_hint(frame(right=hand(size=.04)), profile)
    assert 'Aléjate' in distance_hint(frame(right=hand(size=.3)), profile)
    assert distance_hint(frame(), profile) == ''
    path.write_text('{dañado', encoding='utf-8')
    assert load_profile(path) is None
    with pytest.raises(ValueError):
        estimate_profile(np.stack([frame()] * 30))
