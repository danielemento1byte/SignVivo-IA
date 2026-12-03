"""Modo LSP: entradas, motor, importación y ventana. Usa un modelo FICTICIO."""
import importlib.util
import json
import zipfile

import numpy as np
import pytest

from conftest import OPEN, frame, hand, moving, still
from senaviva.config import ROOT
from senaviva.engine import Engine
from senaviva.gestures import Recognizer
from senaviva.lsp_features import DIM, STEPS, clip_features, signing_reference
from senaviva.lsp_model import LSPModel, LSPResult, load_optional


def script(folder, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip():
    core = moving((1, 0), n=16)
    return [core[0]] * 10 + list(core) + [core[-1]] * 20


def test_features_shape_and_invariance():
    base = moving((1, 0), seed=1)
    a = clip_features(base)
    shifted = base * 1.7
    shifted[..., 0] += .3
    assert a.shape == (STEPS, DIM) and np.isfinite(a).all()
    assert np.abs(a - clip_features(shifted)).max() < 1e-3     # ni posición ni tamaño
    assert clip_features(np.stack([frame()] * 20)) is None


def test_location_uses_reference_and_gaps_are_filled():
    base = moving((1, 0), seed=1)
    here, there = clip_features(base, (.5, .5, .1)), clip_features(base, (.2, .5, .1))
    assert np.abs(here - there).max() > .1
    holes = base.copy()
    holes[8:11] = np.nan
    assert np.abs(clip_features(holes) - clip_features(base))[:, :63].max() < .5
    assert signing_reference([base, np.stack([frame()] * 5)])[2] > 0
    assert signing_reference([np.stack([frame()] * 5)]) is None


def test_engine_unmirrors_for_right_handed_and_not_for_left_handed():
    for left, sign in ((False, -1), (True, 1)):
        model = FakeLSP('CASA')
        engine = with_model(model)
        engine.left_handed = left
        run(engine, clip())
        assert np.sign(np.nanmean(model.frames[..., 0])) == sign and model.reference is not None


def test_features_ignore_handedness_slot():
    left, right = hand(OPEN, at=(.3, .6)), hand(OPEN, at=(.7, .6))
    assert np.allclose(clip_features(np.stack([frame(left, right)] * 10)),
                       clip_features(np.stack([frame(right, left)] * 10)))


def with_model(model):
    engine = Engine(Recognizer([]), lsp=model)
    engine.use_model = True          # viene apagado
    return engine


class FakeLSP:
    vocabulary, accuracy = ['CASA'], .5

    def __init__(self, label, probability=.9):
        self.label, self.probability, self.calls = label, probability, 0

    def classify(self, frames, reference=None):
        self.calls += 1
        self.frames, self.reference = frames, reference
        return LSPResult(self.label, self.probability)


def run(engine, frames):
    return [engine.process(f, i / 20, (480, 480)) for i, f in enumerate(frames)]


def test_model_never_writes_or_speaks_without_confirmation():
    model = FakeLSP('CASA')
    engine = with_model(model)
    views = run(engine, clip())
    assert model.calls == 1 and not any(v.speak or v.emitted for v in views)
    assert engine.message.text == '' and engine.pending.label == 'CASA'
    assert engine.pending.source == 'modelo' and engine.hands_needed == 2
    assert engine.accept_pending() == 'casa' and engine.message.text == 'CASA'


@pytest.mark.parametrize('label,probability', [(None, .9), ('CASA', .45)])
def test_rejected_or_weak_model_guess_is_not_even_proposed(label, probability):
    model = FakeLSP(label, probability)
    engine = with_model(model)
    run(engine, clip())
    assert model.calls == 1 and engine.pending is None and engine.message.text == ''


def test_proposal_expires_and_can_be_discarded():
    engine = with_model(FakeLSP('CASA'))
    run(engine, clip())
    assert engine.pending
    engine.discard_pending()
    assert engine.accept_pending() is None and engine.message.text == ''
    run(engine, clip())
    engine.process(frame(), engine.pending.created + 11, (480, 480))
    assert engine.pending is None


def test_model_off_or_paused_does_nothing():
    model = FakeLSP('CASA')
    engine = with_model(model)
    engine.use_model = False
    run(engine, clip())
    engine.use_model, engine.paused = True, True
    run(engine, clip())
    run(engine, [frame()] * 50)
    assert model.calls == 0


def test_engine_without_movement_or_hands_never_calls_model():
    model = FakeLSP('CASA')
    engine = with_model(model)
    run(engine, [frame()] * 100)
    run(engine, list(still(OPEN, n=60)))
    assert model.calls == 0 and engine.message.text == ''


def test_missing_model_is_silent_and_broken_model_is_reported(tmp_path):
    assert load_optional(tmp_path) == (None, '')
    (tmp_path / 'modelo_lsp.onnx').write_bytes(b'x')
    model, error = load_optional(tmp_path)
    assert model is None and 'no disponible' in error


@pytest.mark.skipif(not (ROOT / 'modelos' / 'lsp' / 'modelo_lsp.onnx').is_file(), reason='sin modelo')
def test_installed_corpus_model_loads_and_keeps_its_vocabulary():
    model = LSPModel()
    assert sorted(model.vocabulary) == ['ADIVINA', 'CAMINAR', 'CASA', 'MEJOR', 'MUJER']
    result = model.classify(np.stack(clip()))
    assert 0 <= result.probability <= 1


def fake_zip(path, accepted, extra=None):
    """ONNX mínimo creado a mano (onnx solo se usa en desarrollo)."""
    onnx = pytest.importorskip('onnx')
    helper, kind = onnx.helper, onnx.TensorProto.FLOAT
    weights = helper.make_tensor('w', kind, [DIM, 2], [0.] * (DIM * 2))
    nodes = [helper.make_node('ReduceMean', ['clip'], ['m'], axes=[1], keepdims=0),
             helper.make_node('MatMul', ['m', 'w'], ['logits'])]
    graph = helper.make_graph(
        nodes, 'g', [helper.make_tensor_value_info('clip', kind, ['n', STEPS, DIM])],
        [helper.make_tensor_value_info('logits', kind, ['n', 2])], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    meta = {'version': 2, 'ubicacion': True, 'etiquetas': ['CASA', '_OTRA'], 'umbral': .6, 'pasos': STEPS, 'dimension': DIM,
            'aceptado': accepted, 'exactitud': .5}
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('modelo_lsp.onnx', model.SerializeToString())
        z.writestr('etiquetas.json', json.dumps(meta))
        for name, data in (extra or {}).items():
            z.writestr(name, data)


def test_import_validates_and_ignores_unexpected_files(tmp_path):
    importer = script('herramientas', 'importar_modelo')
    target = tmp_path / 'modelos' / 'lsp'
    fake_zip(tmp_path / 'no.zip', False)
    with pytest.raises(SystemExit):
        importer.install(tmp_path / 'no.zip', target)
    assert not target.exists()
    fake_zip(tmp_path / 'si.zip', True, {'../fuera.txt': 'x', 'malo.exe': 'x'})
    importer.install(tmp_path / 'si.zip', target)
    assert sorted(p.name for p in target.iterdir()) == ['etiquetas.json', 'modelo_lsp.onnx']
    assert not (tmp_path / 'modelos' / 'fuera.txt').exists()
    result = LSPModel(target).classify(np.stack(clip()))
    assert result.label is None and result.probability == pytest.approx(.5)
    with zipfile.ZipFile(tmp_path / 'vacio.zip', 'w') as z:
        z.writestr('registro.txt', 'ERROR: algo')
    with pytest.raises(SystemExit, match='ERROR: algo'):
        importer.install(tmp_path / 'vacio.zip', target)


def test_extraction_reads_subtitles_and_pairs_videos(tmp_path):
    extract = script('cloud', 'extraer')
    assert extract.gloss_of('¿Qué?') == 'QUÉ' and extract.gloss_of('A/B') is None
    corpus = tmp_path / 'c'
    for name, text in (('v/original/Historia (1).mp4', 'x' * 50), ('v/seg/Historia (1).mp4', 'x'),
                       ('s/SRT_SEGMENTED_SIGN/Historia (1).srt',
                        '1\r\n00:00:01,000 --> 00:00:01,500\r\ncasa\r\n\r\n'),
                       ('s/SRT_SENTENCE/Historia (1).srt', '')):
        path = corpus / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode('latin-1'))
    [(_, video, srt)] = extract.pair_videos(tmp_path)
    assert 'original' in str(video) and 'SEGMENTED' in str(srt)
    assert extract.read_srt(srt) == [(1.0, 1.5, 'CASA')]
