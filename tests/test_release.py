"""Aceptación de la versión 1.0 (manos sintéticas: prueban la lógica, no la precisión)."""
import io
import json
import zipfile

import numpy as np
import pytest

from conftest import (FIST, HORNS, OPEN, PEACE, POINT, frame, hand, moving,
                      still)
from senaviva.config import ROOT
from senaviva.engine import Engine, View
from senaviva.gestures import Prediction, Recognizer, Sample
from senaviva.learning import check_sample, conflicts, independent_test, outliers
from senaviva.packages import PackageError, export_package, import_package, read_package
from senaviva.spelling import suggest
from senaviva.storage import SignStore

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
    engine.set_mode('letras')
    engine.letter_repeat = 0
    spoken = []
    for k, pose in enumerate((POINT, FIST, PEACE, FIST)):
        spoken += hold(engine, pose, 10 * (k + 1))
    assert spoken == [] and engine.message.current == 'DANA'       # sin voz letra a letra
    assert engine.finish_word() == 'dana'                          # la palabra completa
    engine.set_mode('senas')
    assert engine.add_word('Gracias') == 'gracias'
    assert engine.message.text == 'HOLA DANA Gracias'


def test_letter_repeats_only_after_release(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'L', POINT, category='letra')
    engine = Engine(Recognizer([]), letters=Recognizer(store.samples('letra')), mode='letras')
    engine.letter_repeat = 0
    for i, f in enumerate(still(POINT, n=80, seed=9)):
        engine.process(f, i / 20, SIZE)
    assert engine.message.current == 'L'
    engine.process(frame(), 4.5, SIZE)
    engine.process(frame(), 5., SIZE)
    hold(engine, POINT, 6)
    assert engine.message.current == 'LL'


@pytest.mark.parametrize('mode,expected', [('todo', ('casa', None)), ('palabra', ('casa', None)), ('frase', (None, 'casa')),
                                           ('manual', (None, None))])
def test_voice_modes(mode, expected):
    engine = Engine(Recognizer([]))
    engine.voice_mode = mode
    assert (engine.add_word('CASA'), engine.finish_phrase()) == expected


def test_phrase_is_spoken_once_when_hands_go_down(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'HOLA', OPEN)
    engine = Engine(Recognizer(store.samples()))
    engine.voice_mode = 'frase'
    for i, f in enumerate(still(OPEN, n=40, seed=50)):
        engine.process(f, i / 20, SIZE)
    spoken = [engine.process(frame(), 2 + i / 10, SIZE).speak for i in range(100)]
    assert [s for s in spoken if s] == ['hola']


def test_doubtful_sign_is_held_longer_and_only_movements_ask(tmp_path):
    from test_practice import up
    store = SignStore(tmp_path)
    teach(store, 'HOLA', OPEN)
    engine = Engine(Recognizer(store.samples()))
    engine.recognizer.classify_frame = lambda *a: Prediction('HOLA', .52, .3, 'HOLA')
    frames = still(OPEN, n=40, seed=50)
    when = next(i / 20 for i, f in enumerate(frames) if engine.process(f, i / 20, SIZE).emitted)
    assert 1.9 * engine.hold < when < 2.4 * engine.hold and engine.pending is None
    engine.recognizer.classify_frame = lambda *a: Prediction(None, 0., 9.)
    engine._offer(View(), 'CASA', 'propia', .52, 5.)                      # un movimiento no se puede sostener
    assert engine.pending.label == 'CASA' and engine.message.text == 'HOLA'
    said = [engine.process(frame(right=up()), 5 + i / 20, SIZE).speak for i in range(20)]
    assert 'casa' in said and engine.message.text == 'HOLA CASA'          # pulgar arriba: sí
    engine.ask = False
    engine._offer(View(), 'SOL', 'propia', .52, 9.)
    assert engine.pending is None and engine.message.text == 'HOLA CASA SOL'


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


def test_holding_a_letter_repeats_it_after_the_chosen_time(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'L', POINT, category='letra')
    for repeat, expected in ((1., 'LLL'), (2., 'LL'), (0., 'L')):
        engine = Engine(Recognizer([]), letters=Recognizer(store.samples('letra')), mode='letras')
        engine.letter_hold, engine.letter_repeat = .4, repeat
        views = [engine.process(f, i / 10, SIZE) for i, f in enumerate(still(POINT, n=29, seed=9))]
        assert engine.message.current == expected
        assert any(v.repeat > 0 for v in views) == bool(repeat)      # la cuenta se ve


class FakeAlphabet:
    accept = .55
    top = (('A', .9), ('S', .05), ('E', .05))

    def reset(self):
        pass

    def predict(self, points, now):
        return 'A', .9


def test_trained_letter_improves_the_included_alphabet(tmp_path):
    store = SignStore(tmp_path)
    teach(store, 'S', FIST, category='letra')
    engine = Engine(Recognizer([]), alphabet=FakeAlphabet(), mode='letras',
                    letters=Recognizer(store.samples('letra')))
    engine.letter_repeat = 0
    hold(engine, FIST, 0)
    hold(engine, PEACE, 10)
    assert engine.message.text.replace(' ', '') == 'SA'     # la suya donde coincide; si no, la incluida


def test_dark_frames_are_brightened_and_normal_ones_untouched():
    from senaviva.camera import brighten
    dark, normal = np.full((48, 64, 3), 15, np.uint8), np.full((48, 64, 3), 120, np.uint8)
    assert brighten(dark).mean() > 80 and brighten(normal) is normal


def test_manual_is_local_and_complete():
    text = (ROOT / 'docs' / 'manual.html').read_text(encoding='utf-8')
    assert 'http-equiv' not in text and '<script' not in text and 'src="http' not in text
    for topic in ('Calibraci', 'Deletreo', 'Enseñar', 'Importar', 'Límites'):
        assert topic in text


def test_included_signs_are_added_once_and_keep_the_persons_own(tmp_path):
    from senaviva.drawing import PhotoGuide
    from senaviva.packages import add_included
    from senaviva.practice import EXHIBIT, HOW
    from senaviva.storage import read_json
    store = SignStore(tmp_path)
    for i in range(3):
        store.add('Gracias', 'fija', still(FIST, seed=i), consent=True)
    add_included(store, ROOT / 'bibliotecas')
    assert {s.label for s in store.samples()} == set(EXHIBIT)
    assert sum(s.label == 'GRACIAS' for s in store.samples()) == 3           # la suya no se toca
    assert set(EXHIBIT.values()) <= set(HOW) & set(PhotoGuide().tiles)
    assert len(Recognizer(store.samples()).labels) == len(EXHIBIT)
    store.delete_sign('NO')
    add_included(store, ROOT / 'bibliotecas')
    assert 'NO' not in {s.label for s in store.samples()} and read_json(tmp_path / 'config.json', {})['incluidas']
