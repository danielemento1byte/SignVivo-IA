"""Comprobación del equipo: dependencias, modelos, cámara y voz. No guarda imágenes."""
import hashlib
import shutil
import sys
import time

import numpy as np

from .config import ASL_DIR, ROOT

ASL_SHA256 = 'c3843cabc57032080a81e5995b578139c90631080af1e6d070df1c6dfdc1172b'


def run(camera=0, use_camera=True, say=False) -> int:
    failures = []

    def report(ok, name, detail, critical=True):
        print(f'[{"OK" if ok else "FALLO" if critical else "AVISO"}] {name}: {detail}', flush=True)
        if not ok and critical:
            failures.append(name)

    report(sys.version_info[:2] == (3, 11), 'Python', sys.version.split()[0] + ' (se requiere 3.11)')
    report(sys.prefix.isascii(), 'Ruta del entorno (sin tildes ni Ñ)', sys.prefix)
    report(shutil.disk_usage(ROOT).free > 5e8, 'Espacio libre',
           f'{shutil.disk_usage(ROOT).free / 1e9:.1f} GB', critical=False)
    for module in ('numpy', 'cv2', 'mediapipe', 'onnxruntime', 'tkinter'):
        try:
            lib = __import__(module)
            report(True, module, getattr(lib, '__version__', 'disponible'))
        except Exception as exc:
            report(False, module, type(exc).__name__)
    try:
        from .tracking import HandsTracker
        blank = np.zeros((480, 640, 3), np.uint8)
        for name, complexity, width in (('normal', 1, 0), ('ECO', 0, 480)):
            with HandsTracker(complexity, width) as tracker:
                times = []
                for _ in range(15):
                    start = time.perf_counter()
                    tracker.process(blank)
                    times.append(time.perf_counter() - start)
            report(True, f'Detector de manos ({name})', f'{np.median(times) * 1000:.1f} ms sin manos')
    except Exception as exc:
        report(False, 'Detector de manos', str(exc))
    from .alphabet import load_optional as load_alphabet
    alphabet, error = load_alphabet()
    if alphabet:
        hand, times = next(iter(alphabet.guides.values())), []
        for i in range(30):
            start = time.perf_counter()
            alphabet.predict(hand, i / 30)
            times.append(time.perf_counter() - start)
    report(bool(alphabet), 'Alfabeto peruano', f'{len(alphabet.letters)} letras; {np.median(times) * 1000:.1f} ms'
           if alphabet else error or 'falta modelos/alfabeto_lsp.npz')
    try:
        from .asl.classifier import ASLClassifier
        model = ASL_DIR / 'asl_cnn_model.onnx'
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        asl = ASLClassifier()
        points = np.random.default_rng(0).uniform(100, 300, (21, 2)).astype(np.float32)
        times = []
        for i in range(30):
            start = time.perf_counter()
            asl.predict(points, i / 30)
            times.append(time.perf_counter() - start)
        report(digest == ASL_SHA256, 'Modelo ASL (opcional)',
               f'{np.median(times) * 1000:.1f} ms; integridad {"correcta" if digest == ASL_SHA256 else "DISTINTA"}')
    except Exception as exc:
        report(False, 'Modelo ASL (opcional)', f'{exc} (el alfabeto peruano funciona igual)', critical=False)
    from .lsp_model import load_optional
    lsp, error = load_optional()
    report(not error, 'Modelo LSP', error or (f'{len(lsp.vocabulary)} señas' if lsp else
                                              'no instalado (opcional)'), critical=False)
    from .storage import SignStore
    summary = SignStore().summary()
    report(True, 'Señas propias', f'{len({k[0] for k in summary})} señas, {sum(summary.values())} ejemplos')
    if use_camera:
        from .camera import open_camera
        cap = open_camera(camera)
        if cap is None:
            report(False, 'Cámara', 'no se pudo abrir; revisa permisos de Windows')
        else:
            try:
                for _ in range(5):
                    cap.read()
                start, good, mean = time.perf_counter(), 0, 0.
                for _ in range(30):
                    ok, frame = cap.read()
                    if ok:
                        good += 1
                        mean = float(frame.mean())
                fps = good / (time.perf_counter() - start)
                report(good >= 25, 'Cámara', f'{good}/30 cuadros, {fps:.0f} FPS, brillo {mean:.0f}/255')
            finally:
                cap.release()
    from .audio import VoiceSpeaker
    voice = VoiceSpeaker()
    deadline = time.time() + 15
    while not (voice.voice_name or voice.error) and time.time() < deadline:
        time.sleep(.1)
    name = voice.voice_name or voice.error or 'sin respuesta'
    spanish = bool(voice.voice_name) and '| es' in voice.voice_name
    report(spanish, 'Voz', name if spanish else name + ' — instala una voz en español en Windows',
           critical=False)
    if say and voice.voice_name:
        voice.say('Prueba de voz de Seña Viva.')
        deadline = time.time() + 15
        while not voice.spoken and not voice.error and time.time() < deadline:
            time.sleep(.1)
        report(bool(voice.spoken), 'Reproducción de voz', '¿Escuchaste la frase?', critical=False)
    voice.close()
    print('\nResultado:', 'LISTO' if not failures else 'Hay fallos: ' + ', '.join(failures))
    return 1 if failures else 0
