"""La ventana completa, sin cámara (manos sintéticas)."""
import json
import time

import cv2
import numpy as np
import pytest

from conftest import FIST, OPEN, POINT, frame, hand, make_root, moving, still
from senaviva.audio import VoiceSpeaker
from senaviva.camera import CameraWorker, Snapshot
from senaviva.engine import View
from senaviva.packages import read_package
from senaviva.recorder import Recorder
from senaviva.storage import SignStore, write_json
from test_release import make_library, teach
from test_system import ECHO


class IdleWorker(CameraWorker):
    def start(self):
        pass

    def stop(self):
        self.stopping.set()


def start_app(folder, **settings):
    from senaviva.ui import App
    if settings:
        write_json(folder / 'config.json', settings)
    app = App(make_root(), store=SignStore(folder), voice=VoiceSpeaker(enabled=False, command=ECHO),
              worker_class=IdleWorker)
    app.ask = lambda *a: True
    return app


@pytest.fixture
def app(tmp_path):
    instance = start_app(tmp_path, ritmo=True)
    yield instance
    instance.close()


def pump(app, condition=lambda: False, seconds=1.):
    end = time.time() + seconds
    while time.time() < end and not condition():
        app.root.update()
        time.sleep(.02)


def finish(app, samples):
    recorder = app.worker.recorder or Recorder('fija', len(samples))
    app.worker.recorder = None
    recorder.samples = samples
    app.worker.finished = recorder
    pump(app, lambda: app.worker.finished is None, 2)


def saved(app):
    return json.loads((app.store.base / 'config.json').read_text(encoding='utf-8'))


def test_first_start_adapts_to_the_person_and_remembers(tmp_path):
    app = start_app(tmp_path)
    try:
        assert app.section == 'asistente' and app.engine.paused
        app.calibrate()
        finish(app, [np.stack([frame()] * 30)])
        assert app.step == 0 and not app.profile            # sin mano visible se repite
        app.calibrate()
        finish(app, [still(OPEN)])
        assert app.step == 1 and app.profile and not app.engine.paused
        app.engine.pace.runs, app.engine.pace.done = [1.6, 1.8, 1.7], True
        pump(app, lambda: app.step == 2, 2)
        slow = app.engine.letter_hold
        assert slow >= .7 and saved(app)['letter_hold'] == slow
        app.speed.set(9)
        app.apply_speed()
        assert app.engine.letter_hold == .2 and app.engine.hold == .4
        app.leave()
        assert app.section == 'inicio' and saved(app)['ritmo']
    finally:
        app.close()
    again = start_app(tmp_path)
    try:
        assert again.section == 'inicio' and again.engine.letter_hold == .2 and again.speed.get() == 9
    finally:
        again.close()


def test_old_configuration_gets_the_peruvian_alphabet(tmp_path):
    app = start_app(tmp_path, alfabeto='asl', letter_hold=.4)
    try:
        assert app.alphabet_name == 'peruano' and app.engine.mode == 'letras' and app.engine.alphabet
    finally:
        app.close()


def test_frame_warnings_letter_guide_and_space_mark(app):
    app.worker.snapshot = Snapshot(1, np.zeros((480, 640, 3), np.uint8),
                                   View(label='L', progress=.5, hands=1, status='Mantén la letra'),
                                   raw=frame(right=hand()), fps=20, dark=True)
    app._locked(app.engine.message.add_letter, 'L')
    pump(app, seconds=.2)
    assert 'Poca luz' in app.notice.cget('text') and app.guide_title.cget('text') == 'L'
    assert app.hand.find_all() and app.status.cget('text') == 'Mantén la letra'
    assert app.text.get('1.0', 'end-1c') == 'L'
    app.space()
    pump(app, seconds=.1)
    assert app.text.get('1.0', 'end-1c') == 'L ␣'            # el espacio se ve
    app.edit_message()
    assert app.engine.message.text == 'L'                    # y no forma parte del texto


def test_suggestions_and_correction_in_one_strip(app):
    for letter in 'HOL':
        app._locked(app.engine.message.add_letter, letter)
    pump(app, seconds=.1)
    names = [o[0] for o in app.options]
    assert names[0] == 'HOLA' and len(names) <= 5
    app.choose(0)
    assert app.engine.message.text == 'HOLA' and not app.engine.message.open


def test_practice_text_is_guided_and_finishes(app, tmp_path):
    app.toggle_practice()
    assert app.engine.guide is None                          # el texto de ayuda no cuenta
    (tmp_path / 'd.txt').write_text('Sí, ya', encoding='utf-8')
    app.open_reference(tmp_path / 'd.txt')
    app._locked(app.engine.message.add_letter, 'X')
    app.toggle_practice()
    assert app.engine.guide.expected == 'S'
    for letter in 'SIYA':
        app.pick_letter(letter)
        pump(app, seconds=.08)
    assert app.engine.message.text == 'X SÍ YA' and app.engine.guide is None
    assert app.canvas_text() == 'Sí, ya'
    cv2.imencode('.png', np.zeros((300, 400, 3), np.uint8))[1].tofile(tmp_path / 'guía.png')
    app.open_reference(tmp_path / 'guía.png')
    assert app._canvas_image and app.canvas_text() == ''
    (tmp_path / 'x.exe').write_bytes(b'MZ')
    app.open_reference(tmp_path / 'x.exe')
    assert 'Usa un archivo' in app._note[0]


def test_teach_test_export_and_import(app, tmp_path):
    for name, pose in (('HOLA', OPEN), ('NO', POINT)):
        app.new_sign(name)
        app.consent.set(True)
        app.start_teaching()
        assert app.worker.recorder.repetitions == 5 and app.engine.paused
        finish(app, [still(pose, seed=i) for i in range(5)])
        pump(app, lambda: name in app.engine.recognizer.labels, 8)
    assert app.engine.recognizer.labels == ['HOLA', 'NO'] and app.active_list.size() == 2
    app.start_test('HOLA')
    finish(app, [still(OPEN, seed=60 + i) for i in range(3)])
    assert '3/3' in app.teach_report.cget('text')
    assert len(app.store.samples()) == 10                    # la prueba no guarda capturas
    app.show('biblioteca')
    path = tmp_path / 'lib.svp'
    app.export_to(path, None, 'CC0 1.0', True)
    app.delete_all()
    pump(app, lambda: not app.engine.recognizer.labels, 5)
    app.import_from(path, 'omitir')
    pump(app, lambda: app.engine.recognizer.labels, 8)
    assert app.engine.recognizer.labels == ['HOLA', 'NO']
    app.change_mode('senas')
    app.active_list.selection_set(0)
    app.preview_active()
    assert app.hand.find_all() and app.guide_title.cget('text') == 'HOLA'


def test_bad_examples_are_discarded_and_requested_again(app):
    app.new_sign('HOLA')
    app.start_teaching()
    assert app.worker.recorder is None and 'autorización' in app.teach_report.cget('text')
    app.consent.set(True)
    app.start_teaching()
    finish(app, [still(OPEN, seed=i) for i in range(3)] + [moving((1, 0)), still(FIST, seed=7)])
    assert len(app.store.samples()) == 3 and app.teach_count.get() == 2
    assert 'Descartados 2' in app.teach_report.cget('text')


def test_cancelled_recording_saves_nothing(app):
    app.new_sign('HOLA')
    app.consent.set(True)
    app.start_teaching()
    app.escape()
    assert app.worker.recorder is None and app.store.samples() == [] and app.job is None


def test_training_a_letter_from_the_guide(app):
    app.pick_letter('S')
    assert app.engine.target == 'S'
    app.train_letter(app.engine.target)
    assert app.worker.recorder.repetitions == 5
    finish(app, [still(FIST, seed=i) for i in range(5)])
    pump(app, lambda: app.engine.letters.labels == ['S'], 8)
    assert app.engine.letters.labels == ['S'] and app.store.meta('S')['categoria'] == 'letra'


def test_panels_settings_and_alphabets(app):
    for key in app.frames:
        app.show(key)
        pump(app, seconds=.05)
        assert app.engine.paused == (key != 'inicio')
    app.show('ajustes')
    app.voice_mode.set('frase')
    app.strict.set(True)
    app.apply_settings()
    app.times['letter_repeat'].set(2.5)
    app.apply_times()
    app.alphabet.set('mias')
    app.change_alphabet()
    data = saved(app)
    assert data['voz'] == 'frase' and data['exigente'] and data['letter_repeat'] == 2.5
    assert data['abecedario'] == 'mias' and app.engine.alphabet is None and not app.engine.use_model
    app.escape()
    assert app.section == 'inicio'


def test_library_daily_words_and_packages(app, tmp_path, monkeypatch):
    import senaviva.sections as sections
    app.open_library('cotidianas')
    assert 'por enseñar' in app.daily_list.get(0)
    app.daily_list.selection_set(0)
    app.daily_write()
    assert app.engine.message.text == 'Hola'
    app.daily_teach()
    assert app.section == 'ensenar' and app.teach_name.get() == 'Hola'
    teach(app.store, 'HOLA', OPEN)
    app.open_library('cotidianas')
    assert '✔ lista' in app.daily_list.get(0)
    path = tmp_path / 'todo.svp'
    app.export_to(path, None, 'CC0 1.0', True)
    assert [item['etiqueta'] for item, _ in read_package(path)[1]] == ['HOLA']
    path.unlink()
    _, path, _ = make_library(tmp_path)
    monkeypatch.setattr(sections, 'COMMUNITY', tmp_path)
    chosen = []
    app.confirm_import = chosen.append
    app.open_library('paquetes')
    assert app.community_list.get(0) == 'Vida Cotidiana'
    app.community_list.selection_set(0)
    app.install_community()
    assert chosen == [path]


def test_copy_and_presentation(app):
    app.engine.message.set_text('HOLA')
    app.copy()
    assert app.root.clipboard_get() == 'HOLA'
    before = [str(w) for w in app.left.pack_slaves()]
    app.toggle_present()
    assert app.left.pack_slaves() == [app.text, app.stage]
    app.escape()
    assert not app.presenting and [str(w) for w in app.left.pack_slaves()] == before
