"""Almacenamiento, voz, cámara, ventana, modelo ASL y funcionamiento sin red."""
import socket
import sys
import time

import numpy as np
import pytest

from conftest import OPEN, frame, hand, make_root, still
from senaviva.audio import VoiceSpeaker
from senaviva.camera import CameraWorker, Snapshot
from senaviva.config import ASL_DIR
from senaviva.engine import Engine, View
from senaviva.gestures import Recognizer
from senaviva.storage import SignStore, clean_label

HAS_ASL = (ASL_DIR / 'asl_cnn_model.onnx').is_file()


def test_storage_requires_consent_and_deletes(tmp_path):
    store = SignStore(tmp_path)
    with pytest.raises(ValueError):
        store.add('HOLA', 'fija', still(OPEN))
    for i in range(3):
        store.add('señas niño', 'fija', still(OPEN, seed=i), consent=True)
    store.add('OTRA', 'fija', still(OPEN), consent=True)
    assert store.summary()[('SEÑAS_NIÑO', 'fija')] == 3
    assert Recognizer(store.samples()).labels == ['SEÑAS_NIÑO']
    assert store.delete_sign('SEÑAS_NIÑO') == 3
    store.delete_all()
    assert store.samples() == []


@pytest.mark.parametrize('bad', ['', '../x', 'a/b', 'x' * 40, 'C:\\'])
def test_labels_cannot_escape(bad):
    with pytest.raises(ValueError):
        clean_label(bad)


def test_corrupt_and_pickle_files_are_skipped(tmp_path):
    store = SignStore(tmp_path)
    store.add('HOLA', 'fija', still(OPEN), consent=True)
    (store.folder / 'roto.npz').write_bytes(b'basura')
    np.savez(store.folder / 'pickle.npz', frames=np.array([{}], dtype=object),
             label=np.array('X'), kind=np.array('fija'))
    assert [s.label for s in store.samples()] == ['HOLA']


ECHO = [sys.executable, '-c',
        'import sys\nprint("LISTO falsa | es-PE",flush=True)\n'
        'for line in sys.stdin: print("OK",flush=True)']


def wait_for(condition, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(.02)
    return False


def test_voice_queue_disable_and_close():
    voice = VoiceSpeaker(command=ECHO)
    assert voice.say('hola') and voice.say('adiós')
    assert wait_for(lambda: voice.spoken == 2)
    voice.enabled = False
    assert not voice.say('no debe sonar')
    process = voice._process
    voice.close()
    assert not voice._thread.is_alive() and process.poll() is not None


def test_voice_failure_is_reported_not_raised():
    voice = VoiceSpeaker(command=[sys.executable, '-c', 'pass'])
    voice.say('hola')
    assert wait_for(lambda: voice.error)
    voice.close()


class FakeCapture:
    opened = 0

    def __init__(self):
        FakeCapture.opened += 1
        self.reads, self.released = 0, False

    def read(self):
        self.reads += 1
        if FakeCapture.opened == 1 and self.reads > 3:
            return False, None          # la primera cámara se desconecta
        return True, np.full((480, 640, 3), 10, np.uint8)

    def release(self):
        self.released = True


class FakeTracker:
    def __init__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def process(self, image):
        return frame(right=hand(OPEN))


def test_camera_recovers_and_releases():
    FakeCapture.opened = 0
    captures = []

    def opener(_):
        captures.append(FakeCapture())
        return captures[-1]

    worker = CameraWorker(Engine(Recognizer([])), VoiceSpeaker(enabled=False, command=ECHO),
                          opener=opener, tracker=FakeTracker)
    worker.start()
    assert wait_for(lambda: FakeCapture.opened >= 2 and worker.snapshot.frame is not None, 10)
    assert worker.snapshot.dark
    worker.eco = True
    time.sleep(.4)
    assert FakeCapture.opened == 2   # cambiar de detector no reabre la cámara
    worker.stop()
    worker.voice.close()
    assert not worker.is_alive() and all(c.released for c in captures)


def test_camera_missing_shows_message():
    worker = CameraWorker(Engine(Recognizer([])), None, opener=lambda _: None, tracker=FakeTracker)
    worker.start()
    assert wait_for(lambda: 'cámara' in worker.snapshot.error)
    worker.stop()
    assert not worker.is_alive()


class IdleWorker(CameraWorker):
    def start(self):
        pass

    def stop(self):
        self.stopping.set()


@pytest.fixture
def app(tmp_path):
    from senaviva.ui import App
    root = make_root()
    root.withdraw()
    instance = App(root, store=SignStore(tmp_path), voice=VoiceSpeaker(enabled=False, command=ECHO),
                   worker_class=IdleWorker)
    yield instance
    instance.close()


def pump(app, condition=lambda: False, seconds=1.5):
    end = time.time() + seconds
    while time.time() < end and not condition():
        app.root.update()
        time.sleep(.02)


def test_window_renders_and_calibrates(app):
    app.worker.snapshot = Snapshot(1, np.zeros((480, 640, 3), np.uint8),
                                   View(label='HOLA', similarity=.8, progress=.5, hands=1,
                                        status='Mantén la seña'),
                                   raw=frame(right=hand()), fps=20, dark=True)
    pump(app, seconds=.3)
    assert app.sign.cget('text') == 'HOLA' and 'Poca luz' in app.notice.cget('text')
    from senaviva.recorder import Recorder
    calibration = Recorder('calibrar')
    calibration.samples = [still(OPEN)]
    app.job = ('calibrar',)
    app.worker.finished = calibration
    pump(app, seconds=.3)
    assert app.profile and app.calibrate_button.cget('text') == 'Recalibrar'
    assert (app.store.base / 'perfil.json').is_file()


def test_cancel_recording_saves_nothing(app):
    app.calibrate()
    app.cancel_recording()
    assert app.worker.recorder is None and app.store.samples() == [] and app.job is None


@pytest.mark.skipif(not HAS_ASL, reason='sin pesos ASL')
def test_asl_pipeline_emits_letters_and_auto_space():
    from senaviva.asl.classifier import ASLClassifier
    engine = Engine(Recognizer([]), ASLClassifier(), mode='asl')
    raw = frame(right=hand(OPEN))
    views = [engine.process(raw, i / 20, (640, 480)) for i in range(60)]
    assert all(0 <= v.similarity <= 1 for v in views)
    assert len([v for v in views if v.emitted]) <= 1
    empty = [engine.process(frame(), 3 + i / 20, (640, 480)) for i in range(60)]
    assert not any(v.emitted for v in empty)


def test_real_tracker_and_models_work_without_network(monkeypatch):
    def blocked(*a, **k):
        raise AssertionError('intento de conexión a la red')
    monkeypatch.setattr(socket.socket, 'connect', blocked)
    monkeypatch.setattr(socket, 'getaddrinfo', blocked)
    from senaviva.tracking import HandsTracker
    with HandsTracker() as tracker:
        out = tracker.process(np.zeros((480, 640, 3), np.uint8))
    assert out.shape == (2, 21, 3) and np.isnan(out).all()
    if HAS_ASL:
        from senaviva.asl.classifier import ASLClassifier
        ASLClassifier().predict(np.random.default_rng(1).uniform(0, 400, (21, 2)), 0.)


@pytest.mark.skipif(not (ASL_DIR / 'asl-alphabet-reference.jpg').is_file(), reason='sin lámina')
def test_asl_on_reference_photos_smoke():
    """Humo: fotos reales de la lámina (no son un conjunto de prueba independiente)."""
    import cv2
    from senaviva.asl.classifier import ASLClassifier
    import mediapipe as mp
    from senaviva.tracking import unpack_hands
    detector = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                        min_detection_confidence=.2)
    sheet = cv2.imdecode(np.fromfile(ASL_DIR / 'asl-alphabet-reference.jpg', np.uint8), 1)
    asl = ASLClassifier()
    detected = correct = 0
    for i, letter in enumerate(asl.labels):
        row, column = divmod(i, 7)
        crop = sheet[6 + row * 140:134 + row * 140, 6 + column * 140:134 + column * 140]
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
        crop[:150, :150] = crop[150, 150]
        result = detector.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        raw = unpack_hands(result)
        present = np.isfinite(raw).all(axis=(1, 2))
        if not present.any():
            continue
        detected += 1
        asl.reset()
        correct += asl.predict(raw[present][0, :, :2] * 512, 0.)[0] == letter
    print(f'LAMINA ASL: detectadas {detected}/26, correctas {correct}/{detected}')
    detector.close()
    assert detected >= 3 and correct >= detected * .6
