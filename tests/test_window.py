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
                                   View(label='L', progress=.5, hands=1, status='Mantén la letra',
                                        reads=(('', 0.), ('L', .5))),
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
    app.pick_hand(0)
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
    app.teach_current()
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
    app.change_voice()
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


def test_libraries_are_switched_exported_and_imported(app, tmp_path, monkeypatch):
    import senaviva.sections as sections
    monkeypatch.setattr(sections, 'COMMUNITY', tmp_path)
    monkeypatch.setattr(sections, 'SHARED', tmp_path / 'vacia')
    teach(app.store, 'HOLA', OPEN)
    _, path, _ = make_library(tmp_path)
    known = {item['etiqueta'] for item, _ in read_package(path)[1]}
    app.import_from(path, 'omitir')
    pump(app, lambda: set(app.engine.recognizer.labels) == known | {'HOLA'}, 8)
    ident = next(iter(app.store.libraries()))
    app.use_library(ident, False)
    pump(app, lambda: app.engine.recognizer.labels == ['HOLA'], 8)
    assert app.engine.recognizer.labels == ['HOLA'] and saved(app)['apagadas'] == [ident]
    app.use_library('', False)
    pump(app, lambda: not app.engine.recognizer.labels, 8)
    app.use_library(ident, True)
    pump(app, lambda: set(app.engine.recognizer.labels) >= known - {'HOLA'}, 8)
    assert saved(app)['apagadas'] == ['']
    out = tmp_path / 'mia.svp'
    app.export_to(out, ['HOLA'], 'CC0 1.0', True)
    assert [item['etiqueta'] for item, _ in read_package(out)[1]] == ['HOLA']
    app.delete_library(ident, 'prueba')
    chosen = []
    app.confirm_import = chosen.append
    app.open_library('bibliotecas')
    adds = [w for row in app.library_rows.winfo_children() for w in row.winfo_children()
            if w.winfo_class() == 'Button' and 'Añadir' in w.cget('text')]
    assert len(adds) == 2
    adds[0].invoke()
    assert chosen and chosen[0].suffix == '.svp'


def test_two_panels_or_one(app):
    teach(app.store, 'HOLA', OPEN)
    app.rebuild()
    pump(app, lambda: 'HOLA' in app.engine.recognizer.labels, 8)
    app._render_guide(View(reads=(('HOLA', .5), ('A', .2))))
    assert [t.cget('text') for t in app.titles] == ['HOLA', 'A'] and all(v.find_all() for v in app.views)
    app.toggle_double()
    assert [bool(p.winfo_manager()) for p in app.panes] == [False, True] and saved(app)['dos_paneles'] is False
    assert app.engine.roles == ('senas', 'letras')               # las dos manos se siguen leyendo
    app.toggle_double()
    assert all(p.winfo_manager() for p in app.panes)


def test_waits_can_be_typed_beyond_the_bar(app):
    app.delay.set('2.5')
    app.apply_delay()
    assert app.engine.letter_hold == 2.5 and saved(app)['letter_hold'] == 2.5 and app.speed.get() == 1
    app.apply_speed()
    assert app.engine.letter_hold == 2.5
    tk_text = super(type(app.delay), app.delay)
    tk_text.set('0,7')
    app.apply_delay()
    assert app.engine.letter_hold == .7
    tk_text.set('abc')
    app.apply_delay()
    assert app.engine.letter_hold == .7


def test_copy_and_presentation(app):
    app.engine.message.set_text('HOLA')
    app.copy()
    assert app.root.clipboard_get() == 'HOLA'
    before = [str(w) for w in app.left.pack_slaves()]
    app.toggle_present()
    assert app.left.pack_slaves() == [app.text, app.stage]
    app.escape()
    assert not app.presenting and [str(w) for w in app.left.pack_slaves()] == before


def pair(pose, seed):
    rng = np.random.default_rng(seed)
    both = frame(hand(pose, at=(.3, .7)), hand(pose, at=(.7, .7)))
    return np.stack([both + rng.normal(0, .002, both.shape).astype(np.float32) for _ in range(12)])


def test_own_sign_is_redone_with_two_hands_adapted_and_deleted(app):
    teach(app.store, 'HOLA', OPEN)
    app.rebuild()
    pump(app, lambda: 'HOLA' in app.engine.recognizer.labels, 8)
    app.pick_hand(0)
    assert app.active_list.get(0).strip() == 'HOLA'
    app.active_list.selection_set(0)
    app.teach_current()
    finish(app, [pair(FIST, i) for i in range(5)])               # otra forma y con dos manos: reemplaza
    pump(app, lambda: app.engine.recognizer.two_hands, 8)
    assert len(app.store.samples()) == 5 and '2 manos' in app.active_list.get(0)
    app.active_list.selection_set(0)
    app.teach_current()
    finish(app, [pair(OPEN, i) for i in range(5)])               # misma cantidad de manos: se suma su forma
    pump(app, lambda: app.job is None, 8)
    assert len(app.store.samples()) == 10
    app.active_list.selection_set(0)
    app.forget_current()
    pump(app, lambda: not app.engine.recognizer.labels, 8)
    assert app.store.samples() == [] and app.active_list.size() == 0


def test_waiting_times_are_saved_used_and_reset(app):
    app.show('tiempos')
    for name, value in (('space_hold', 1.2), ('question', 20), ('countdown', 4)):
        app.times[name].set(value)
    app.apply_times()
    assert saved(app)['space_hold'] == 1.2 and saved(app)['question'] == 20 and app.engine.countdown == 4
    app.pick_letter('S')
    app.teach_current()
    assert app.worker.recorder.countdown == 4
    app.escape()
    app.normal_times()
    assert saved(app)['countdown'] == 2.5 and app.times['countdown'].get() == '2.5'


def test_each_hand_has_its_own_role_table_and_gestures(app):
    from senaviva.practice import ERASE, REST
    teach(app.store, 'HOLA', OPEN)
    app.rebuild()
    pump(app, lambda: 'HOLA' in app.engine.recognizer.labels, 8)
    assert [b.cget('text') for b in app.hand_buttons] == ['Izquierda: mis señas', 'Derecha: letras']
    assert app.letters_box.winfo_manager() and app.orders_box.winfo_manager()
    app.pick_hand(0)
    assert app.signs_box.winfo_manager() and not app.letters_box.winfo_manager()
    app.set_role('numeros')
    assert app.engine.roles == ('numeros', 'letras') and saved(app)['manos'] == ['numeros', 'letras']
    assert app.digits_box.winfo_manager()
    app.swap_hands()
    assert app.engine.roles == ('letras', 'numeros') and app.panel == 1
    for name in ('7', ERASE, REST):
        app.pick_letter(name)
        app._render_guide(View())
        assert app.guide_title.cget('text') and app.hand.find_all() and app._current() == name
    app.teach_current()                                          # también se puede enseñar el descanso propio
    finish(app, [still(FIST, seed=i) for i in range(5)])
    pump(app, lambda: REST in app.engine.letters.labels, 8)
    assert app.store.meta(REST)['categoria'] == 'letra' and app.engine.recognizer.labels == ['HOLA']


def test_a_resting_hand_is_not_part_of_the_recorded_sign(app):
    from test_practice import rest
    app.new_sign('CASA')
    app.consent.set(True)
    app.start_teaching()
    samples = [still(FIST, seed=i, at=(.7, .6)) for i in range(5)]
    for s in samples:
        s[:, 0] = rest(at=(.25, .4))
    finish(app, samples)
    pump(app, lambda: 'CASA' in app.engine.recognizer.labels, 8)
    assert not app.engine.recognizer.two_hands
