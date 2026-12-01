"""Aceptación de la versión 1.0 (manos sintéticas: prueban la lógica, no la precisión)."""
import io
import json
import time
import zipfile

import numpy as np
import pytest

from conftest import (FIST, HORNS, OPEN, PEACE, POINT, frame, hand, make_root, moving,
                      still)
from senaviva.audio import VoiceSpeaker
from senaviva.config import ROOT
from senaviva.engine import Engine
from senaviva.gestures import Recognizer, Sample
from senaviva.learning import check_sample, conflicts, independent_test, outliers
from senaviva.packages import PackageError, export_package, import_package, read_package
from senaviva.recorder import Recorder
from senaviva.spelling import suggest
from senaviva.storage import SignStore
from test_system import ECHO, IdleWorker

SIZE = (480, 480)


def teach(store, name, pose, n=5, kind='fija', category='palabra', origin='personalizada'):
    for i in range(n):
        store.add(name, kind, still(pose, seed=i), consent=True)
    store.set_meta(name, category, origin)


def hold(engine, pose, start, seed=50):
    views = [engine.process(f, start + i / 20, SIZE) for i, f in enumerate(still(pose, n=40, seed=seed))]
    engine.process(frame(), start + 3, SIZE)
    engine.process(frame(), start + 3.5, SIZE)
    return [v.speak for v in views if v.speak]


def test_signs_spelling_and_presets_share_one_message(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'HOLA', OPEN)
    for letter, pose in (('D', POINT), ('A', FIST), ('N', PEACE)):
        teach(store, letter, pose, category='letra')
    engine = Engine(Recognizer(store.samples('palabra')), letters=Recognizer(store.samples('letra')))
    assert hold(engine, OPEN, 0) == ['hola']
    engine.set_mode('deletreo')
    spoken = []
    for k, pose in enumerate((POINT, FIST, PEACE, FIST)):
        spoken += hold(engine, pose, 10 * (k + 1))
    assert spoken == [] and engine.message.current == 'DANA'       # sin voz letra a letra
    assert engine.finish_word() == 'dana'                          # la palabra completa
    engine.set_mode('comunicar')
    assert engine.add_word('Gracias') == 'gracias'
    assert engine.message.text == 'HOLA DANA Gracias'


def test_letter_repeats_only_after_release(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'L', POINT, category='letra')
    engine = Engine(Recognizer([]), letters=Recognizer(store.samples('letra')), mode='deletreo')
    for i, f in enumerate(still(POINT, n=80, seed=9)):
        engine.process(f, i / 20, SIZE)
    assert engine.message.current == 'L'
    engine.process(frame(), 4.5, SIZE)
    engine.process(frame(), 5., SIZE)
    hold(engine, POINT, 6)
    assert engine.message.current == 'LL'


@pytest.mark.parametrize('mode,expected', [('palabra', ('casa', None)), ('frase', (None, 'casa')),
                                           ('manual', (None, None))])
def test_voice_modes(mode, expected):
    engine = Engine(Recognizer([]))
    engine.voice_mode = mode
    assert (engine.add_word('CASA'), engine.finish_phrase()) == expected


def test_doubtful_sign_waits_for_confirmation(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'HOLA', OPEN)
    engine = Engine(Recognizer(store.samples()))
    engine.confirm_always = True
    assert hold(engine, OPEN, 0) == [] and engine.message.text == ''
    assert engine.pending.label == 'HOLA' and engine.accept_pending() == 'hola'


def test_unknown_gestures_never_reach_the_message(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'HOLA', OPEN)
    teach(store, 'NO', POINT)
    engine = Engine(Recognizer(store.samples()))
    for k, pose in enumerate((FIST, HORNS)):
        assert hold(engine, pose, 10 * k) == []
    assert engine.message.text == '' and engine.pending is None


def test_suggestions_never_change_the_message():
    engine = Engine(Recognizer([]))
    for letter in 'GRACAS':
        engine.message.add_letter(letter)
    assert 'GRACIAS' in suggest(engine.message.current) and engine.message.text == 'GRACAS'
    assert engine.message.accept_suggestion('gracias') == 'GRACIAS'
    assert suggest('HOL')[0] == 'HOLA' and 'AÑO' not in suggest('baño') and suggest('Q') == []


def test_quality_checks():
    assert check_sample(still(OPEN), 'fija') == ''
    assert check_sample(moving((1, 0)), 'movimiento') == ''
    assert 'moviste' in check_sample(moving((1, 0)), 'fija')
    assert 'movimiento' in check_sample(still(OPEN), 'movimiento')
    lost = still(OPEN)
    lost[:12] = np.nan
    assert 'perdieron' in check_sample(lost, 'fija')


def test_outliers_and_conflicts():
    examples = [still(OPEN, seed=i) for i in range(5)] + [still(FIST, seed=9)]
    assert outliers(examples, 'fija') == [5]
    dynamic = [moving((1, 0), seed=i) for i in range(5)] + [moving((0, -1), seed=8)]
    assert outliers(dynamic, 'movimiento') == [5]
    samples = [Sample(n, 'fija', still(p, seed=i + k)) for n, p, k in
               (('UNO', OPEN, 0), ('COPIA', OPEN, 100), ('OTRA', FIST, 200)) for i in range(4)]
    assert [set(c[:2]) for c in conflicts(samples)] == [{'UNO', 'COPIA'}]


def test_independent_examples_after_learning():
    samples = [Sample(n, 'fija', still(p, seed=i)) for n, p in (('HOLA', OPEN), ('NO', POINT))
               for i in range(5)]
    fresh = [still(OPEN, seed=100 + i, at=(.3, .5), size=.18) for i in range(3)]
    assert independent_test(samples, 'HOLA', 'fija', fresh)['aciertos'] == 3
    unknown = independent_test(samples, 'HOLA', 'fija', [still(HORNS)])
    assert unknown['aciertos'] == 0 and unknown['rechazados'] == 1


def make_library(tmp_path):
    source = SignStore(tmp_path / 'a')
    teach(source, 'HOLA', OPEN, origin='lsp')
    teach(source, 'N', PEACE, category='letra')
    for i in range(5):
        source.add('VEN', 'movimiento', moving((1, 0), seed=i), consent=True)
    path = tmp_path / 'Vida_Cotidiana.svp'
    return source, path, export_package(source, path, consent=True, license_text='CC BY 4.0')


def test_export_import_into_clean_profile_still_recognises(tmp_path):
    source, path, manifest = make_library(tmp_path)
    assert manifest['verificacion'] == 'experimental' and manifest['licencia'] == 'CC BY 4.0'
    with zipfile.ZipFile(path) as z:
        text = z.read('manifest.json').decode()
        assert 'consent' not in text and all(n.endswith(('.json', '.npy')) for n in z.namelist())
    target = SignStore(tmp_path / 'b')
    report = import_package(target, path, consent=True)
    assert sorted(report['importadas']) == ['HOLA', 'N', 'VEN'] and report['ejemplos'] == 15
    assert target.meta('N')['categoria'] == 'letra' and target.meta('HOLA')['origen'] == 'lsp'
    model = Recognizer(target.samples('palabra'))
    assert model.classify_frame(frame(right=hand(OPEN, at=(.2, .3), size=.2))).label == 'HOLA'
    assert model.classify_sequence(moving((1, 0), seed=70, size=.17)).label == 'VEN'
    assert target.delete_library(manifest['id']) == 15 and target.samples() == []
    assert target.libraries() == {}


def test_duplicates_and_conflict_policies(tmp_path):
    _, path, manifest = make_library(tmp_path)
    target = SignStore(tmp_path / 'b')
    teach(target, 'HOLA', FIST, n=3)
    assert 'HOLA' in import_package(target, path, 'omitir', consent=True)['omitidas']
    assert len([s for s in target.samples() if s.label == 'HOLA']) == 3
    assert import_package(target, path, 'combinar', consent=True)['repetidos'] == 10
    assert len([s for s in target.samples() if s.label == 'HOLA']) == 8
    renamed = import_package(target, path, 'renombrar', consent=True)
    assert 'HOLA-2' in renamed['importadas']
    import_package(target, path, 'reemplazar', consent=True)
    assert len([s for s in target.samples() if s.label == 'HOLA']) == 5
    target.delete_library(manifest['id'])
    assert all(s.label != 'VEN' for s in target.samples())


def npy(array, allow_pickle=False):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=allow_pickle)
    return buffer.getvalue()


def huge_header():
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer, {'descr': '<f4', 'fortran_order': False, 'shape': (10 ** 9, 2, 21, 3)})
    return buffer.getvalue()


def rewrite(source, target, change):
    with zipfile.ZipFile(source) as z:
        content = {n: z.read(n) for n in z.namelist()}
    change(content)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in content.items():
            z.writestr(name, data)


def manifest_change(key, value):
    def change(content):
        m = json.loads(content['manifest.json'])
        if key == 'etiqueta':
            m['senas'][0][key] = value
        else:
            m[key] = value
        content['manifest.json'] = json.dumps(m).encode()
    return change


ATTACKS = {
    'ruta_externa': lambda c: c.update({'../../fuera.py': b'x'}),
    'ejecutable': lambda c: c.update({'instalar.exe': b'MZ'}),
    'pickle': lambda c: c.update({'samples/00000.npy': npy(np.array([{}], dtype=object), True)}),
    'cabecera_gigante': lambda c: c.update({'samples/00000.npy': huge_header()}),
    'bomba': lambda c: c.update({'samples/00000.npy': b'\0' * 5_000_000}),
    'dimensiones': lambda c: c.update({'samples/00000.npy': npy(np.zeros((10, 3), np.float32))}),
    'infinito': lambda c: c.update({'samples/00000.npy': npy(np.full((10, 2, 21, 3), np.inf, np.float32))}),
    'sin_manifiesto': lambda c: c.pop('manifest.json'),
    'json_roto': lambda c: c.update({'manifest.json': b'{'}),
    'json_anidado': lambda c: c.update({'manifest.json': b'[' * 100000}),
    'version_futura': manifest_change('version_minima_app', '99.0'),
    'etiqueta_ruta': manifest_change('etiqueta', '../X'),
    'sin_senas': manifest_change('senas', []),
}


@pytest.mark.parametrize('attack', ATTACKS)
def test_malicious_packages_are_rejected_without_writing(tmp_path, attack):
    _, path, _ = make_library(tmp_path)
    bad = tmp_path / 'malo.svp'
    rewrite(path, bad, ATTACKS[attack])
    target = SignStore(tmp_path / 'limpio')
    with pytest.raises(PackageError):
        import_package(target, bad, consent=True)
    assert not (tmp_path / 'limpio').exists() and not (tmp_path / 'fuera.py').exists()


def test_not_a_zip_and_consent(tmp_path):
    (tmp_path / 'x.svp').write_bytes(b'no es zip')
    with pytest.raises(PackageError):
        read_package(tmp_path / 'x.svp')
    store, path, _ = make_library(tmp_path)
    with pytest.raises(PackageError):
        export_package(store, tmp_path / 'y.svp')
    with pytest.raises(PackageError):
        import_package(SignStore(tmp_path / 'z'), path)


@pytest.fixture
def app(tmp_path):
    from senaviva.ui import App
    root = make_root()
    instance = App(root, store=SignStore(tmp_path), voice=VoiceSpeaker(enabled=False, command=ECHO),
                   worker_class=IdleWorker)
    instance.ask = lambda *a: True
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


def test_teach_test_export_and_import_from_the_window(app, tmp_path):
    for name, pose in (('HOLA', OPEN), ('NO', POINT)):
        app.show('ensenar')
        app.teach_name.delete(0, 'end')
        app.teach_name.insert(0, name)
        app.consent.set(True)
        app.start_teaching()
        assert app.worker.recorder.repetitions == 5 and app.engine.paused
        finish(app, [still(pose, seed=i) for i in range(5)])
        pump(app, lambda: name in app.engine.recognizer.labels, 8)
    assert app.engine.recognizer.labels == ['HOLA', 'NO']
    app.start_test('HOLA')
    finish(app, [still(OPEN, seed=60 + i) for i in range(3)])
    assert '3/3' in app.teach_report.cget('text')
    assert len(app.store.samples()) == 10          # la prueba no guarda capturas
    app.show('biblioteca')
    path = tmp_path / 'lib.svp'
    app.export_to(path, None, 'CC0 1.0', True)
    app.delete_all()
    pump(app, lambda: not app.engine.recognizer.labels, 5)
    app.import_from(path, 'omitir')
    pump(app, lambda: app.engine.recognizer.labels, 8)
    assert app.engine.recognizer.labels == ['HOLA', 'NO']


def test_bad_examples_are_discarded_and_requested_again(app):
    app.show('ensenar')
    app.teach_name.insert(0, 'HOLA')
    app.consent.set(True)
    app.start_teaching()
    finish(app, [still(OPEN, seed=i) for i in range(3)] + [moving((1, 0)), still(FIST, seed=7)])
    assert len(app.store.samples()) == 3 and app.teach_count.get() == 2
    assert 'Descartados 2' in app.teach_report.cget('text')


def test_teaching_needs_consent_and_valid_letter(app):
    app.show('ensenar')
    app.teach_name.insert(0, 'HOLA')
    app.start_teaching()
    assert app.worker.recorder is None and 'autorización' in app.teach_report.cget('text')
    app.consent.set(True)
    app.teach_category.set('letra')
    app.start_teaching()
    assert app.worker.recorder is None


def test_sections_editor_preview_and_settings(app):
    app.text.insert('end', 'Hola mundo')
    app.edit_message()
    for key in ('comunicar', 'deletreo', 'ensenar', 'biblioteca', 'ajustes'):
        app.show(key)
        pump(app, seconds=.1)
        assert app.engine.paused == (key not in ('comunicar', 'deletreo'))
    assert app.engine.message.text == 'Hola mundo'
    app.show('deletreo')
    app.type_letter('H')
    app.type_letter('O')
    pump(app, seconds=.2)
    assert app.suggestions and app.engine.message.text == 'Hola mundo HO'
    app.use_suggestion(0)
    assert not app.engine.message.open and app.engine.message.words[-1] != 'HO'
    teach(app.store, 'HOLA', OPEN)
    app.open_library('mias')
    app.sign_list.selection_set(0)
    app.preview_selected()
    pump(app, seconds=.2)
    assert app.animation.find_all()
    app.show('ajustes')
    app.voice_mode.set('frase')
    app.confirm_always.set(True)
    app.strict.set(True)
    app.apply_settings()
    saved = json.loads((app.store.base / 'config.json').read_text(encoding='utf-8'))
    assert saved['voz'] == 'frase' and saved['confirmar_siempre'] and app.engine.recognizer.strictness > 1
    assert not app.engine.use_model
    assert app.engine.model_floor == .75


def test_daily_library_shows_status_teaches_writes_and_exports(app, tmp_path):
    app.open_library('cotidianas')
    assert 'por enseñar' in app.daily_list.get(0) and 'Listas: 0' in app.daily_summary.cget('text')
    app.daily_teach()
    assert app.section == 'biblioteca'              # sin elegir nada no cambia
    app.daily_list.selection_set(0)
    app.daily_write()
    assert app.engine.message.text == 'Hola'
    app.daily_teach()
    assert app.section == 'ensenar' and app.teach_name.get() == 'Hola'
    teach(app.store, 'HOLA', OPEN)
    teach(app.store, 'INVENTADA', FIST)
    app.open_library('cotidianas')
    assert '✔ lista' in app.daily_list.get(0) and app.taught_daily() == ['HOLA']
    path = tmp_path / 'cotidianas.svp'
    app.export_to(path, app.taught_daily(), 'CC0 1.0', True)
    assert [item['etiqueta'] for item, _ in read_package(path)[1]] == ['HOLA']


def test_community_folder_packages_are_listed(app, tmp_path, monkeypatch):
    import senaviva.sections as sections
    _, path, _ = make_library(tmp_path)
    monkeypatch.setattr(sections, 'COMMUNITY', tmp_path)
    chosen = []
    app.confirm_import = chosen.append
    app.open_library('incluido')
    assert app.community_list.get(0) == 'Vida Cotidiana'
    app.community_list.selection_set(0)
    app.install_community()
    assert chosen == [path]


def test_self_test_matches_full_rebuild_and_references_are_ignored(tmp_path):
    from senaviva.gestures import self_test
    samples = [Sample(n, 'fija', still(p, seed=i)) for n, p in (('A1', OPEN), ('B1', POINT))
               for i in range(4)] + [Sample('C1', 'movimiento', moving((1, 0), seed=i)) for i in range(4)]
    report = self_test(samples)
    assert report['total'] == 12 and report['correctas'] == 12
    store = SignStore(tmp_path)
    teach(store, 'CASA-LSP', OPEN, category='referencia', origin='lsp')
    assert store.samples('palabra') == [] and store.samples('letra') == []


def test_corpus_reference_export_makes_a_valid_package(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('refs', ROOT / 'cloud' / 'exportar_referencias.py')
    refs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refs)
    arrays = {f'clip{i}': still(OPEN, seed=i) for i in range(3)}
    np.savez(tmp_path / 'x__0000.npz', labels=np.array(['CASA', 'OTRA', 'CASA']), corpus=np.array('d'),
             video=np.array('v'), **arrays)
    refs.build(tmp_path, tmp_path / 'ref.svp', ['CASA', 'MUJER'])
    store = SignStore(tmp_path / 'perfil')
    report = import_package(store, tmp_path / 'ref.svp', consent=True)
    assert report['importadas'] == ['CASA-LSP'] and store.samples('palabra') == []


@pytest.mark.skipif(not (ROOT / 'modelos' / 'asl' / 'asl_cnn_model.onnx').is_file(), reason='sin pesos')
def test_included_alphabet_is_the_default_library(app):
    assert app.section == 'deletreo' and app.engine.mode == 'asl' and app.alphabet.get() == 'asl'
    app.open_library('incluido')
    app.show_letter('A')
    assert app.animation.find_all() and 'no peruano' in app.preview_info.cget('text')
    app.alphabet.set('deletreo')
    app.change_alphabet()
    app.use_included()
    assert app.section == 'deletreo' and app.engine.mode == 'asl'


def test_choosing_a_candidate_does_not_duplicate_the_held_letter():
    class FakeASL:
        top = (('A', .6), ('S', .3), ('E', .1))

        def reset(self):
            pass

        def predict(self, points, now):
            return 'A', .9, False

    engine = Engine(Recognizer([]), asl=FakeASL(), mode='asl')
    raw = frame(right=hand(FIST))
    first = engine.process(raw, 0, SIZE)
    assert first.top[1][0] == 'S'
    engine.choose_letter('S', first.label)
    for i in range(1, 60):
        engine.process(raw, i / 20, SIZE)
    assert engine.message.current == 'S'


def test_manual_is_local_and_complete():
    text = (ROOT / 'docs' / 'manual.html').read_text(encoding='utf-8')
    assert 'http-equiv' not in text and '<script' not in text and 'src="http' not in text
    for topic in ('Calibraci', 'Deletreo', 'Enseñar', 'Importar', 'Límites'):
        assert topic in text
