"""Mide latencia, FPS, CPU y memoria en este equipo. No guarda imágenes.

Uso:  python herramientas/benchmark.py [--camara]
"""
import argparse
import ctypes
import json
import os
import platform
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
os.environ.setdefault('GLOG_minloglevel', '2')


def memory_mb():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize', 'a', 'b', 'c', 'd',
                                           'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    get(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.WorkingSetSize / 2**20)


def milliseconds(function, n=60):
    times = []
    for i in range(n):
        start = time.perf_counter()
        function(i)
        times.append((time.perf_counter() - start) * 1000)
    return {'p50': round(float(np.percentile(times, 50)), 1), 'p95': round(float(np.percentile(times, 95)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--camara', action='store_true', help='medir también con la webcam')
    args = ap.parse_args()
    out = {'equipo': platform.processor(), 'nucleos_logicos': os.cpu_count(),
           'memoria_inicial_mb': memory_mb()}
    start = time.perf_counter()
    import cv2
    import mediapipe as mp
    from senaviva.tracking import HandsTracker, unpack_hands
    from senaviva.asl.classifier import ASLClassifier
    from senaviva.gestures import Recognizer, Sample
    from senaviva.config import ASL_DIR
    out['importar_s'] = round(time.perf_counter() - start, 2)

    sheet_path = ASL_DIR / 'asl-alphabet-reference.jpg'
    if sheet_path.is_file():
        sheet = cv2.imdecode(np.fromfile(sheet_path, np.uint8), 1)
        # primera foto de la lámina en la que el detector encuentra una mano
        with mp.solutions.hands.Hands(static_image_mode=True, min_detection_confidence=.2) as probe:
            for i in range(26):
                r, c = divmod(i, 7)
                crop = sheet[6 + r * 140:134 + r * 140, 6 + c * 140:134 + c * 140]
                image = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_CUBIC)[80:560]
                if probe.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).multi_hand_landmarks:
                    break
        for name, complexity, width in (('normal', 1, 0), ('eco', 0, 480)):
            with HandsTracker(complexity, width) as tracker:
                found = []
                out[f'detector_{name}_con_mano_ms'] = milliseconds(
                    lambda i: found.append(np.isfinite(tracker.process(image)).any()))
                out[f'detector_{name}_cuadros_con_mano'] = f'{sum(map(bool, found))}/60'
    blank = np.zeros((480, 640, 3), np.uint8)
    with HandsTracker() as tracker:
        out['detector_sin_manos_ms'] = milliseconds(lambda i: tracker.process(blank))

    asl = ASLClassifier()
    points = np.random.default_rng(0).uniform(100, 400, (21, 2)).astype(np.float32)
    out['asl_clasificador_ms'] = milliseconds(lambda i: asl.predict(points, i / 30), 200)

    from conftest import moving, still
    poses = [tuple(int(b) for b in f'{k:05b}') for k in range(1, 11)]
    samples = [Sample(f'S{k}', 'fija', still(p, seed=i)) for k, p in enumerate(poses) for i in range(5)]
    samples += [Sample(f'M{k}', 'movimiento', moving((np.cos(k), np.sin(k)), seed=i))
                for k in range(5) for i in range(5)]
    start = time.perf_counter()
    model = Recognizer(samples)
    out['preparar_15_senas_s'] = round(time.perf_counter() - start, 2)
    query = still(poses[3], seed=77)[0]
    clip = moving((1, 0), seed=88)
    out['clasificar_sena_fija_ms'] = milliseconds(lambda i: model.classify_frame(query), 200)
    out['clasificar_sena_movimiento_ms'] = milliseconds(lambda i: model.classify_sequence(clip), 30)

    if args.camara:
        from senaviva.audio import VoiceSpeaker
        from senaviva.camera import CameraWorker
        from senaviva.engine import Engine
        for name, eco in (('normal', False), ('eco', True)):
            worker = CameraWorker(Engine(model), VoiceSpeaker(enabled=False), eco=eco)
            start = time.perf_counter()
            worker.start()
            while worker.snapshot.frame is None and not worker.snapshot.error and time.perf_counter() - start < 20:
                time.sleep(.01)
            first = time.perf_counter() - start
            cpu, wall, n0 = time.process_time(), time.perf_counter(), worker.snapshot.number
            times, hands, light = [], 0, []
            seen = n0
            while time.perf_counter() - wall < 8:
                s = worker.snapshot
                if s.number != seen and s.frame is not None:
                    seen = s.number
                    times.append(s.milliseconds)
                    hands += s.view.hands > 0
                    light.append(float(s.frame.mean()))
                time.sleep(.005)
            elapsed = time.perf_counter() - wall
            out[f'camara_{name}'] = {
                'primer_cuadro_s': round(first, 2), 'fps': round(len(times) / elapsed, 1),
                'proceso_ms_p50': round(float(np.median(times)), 1) if times else None,
                'cpu_equipo_%': round(100 * (time.process_time() - cpu) / elapsed / os.cpu_count(), 1),
                'cuadros_con_manos': hands, 'brillo_medio': round(float(np.mean(light))) if light else None,
                'error': worker.snapshot.error}
            worker.stop()
            worker.voice.close()
    out['memoria_final_mb'] = memory_mb()
    report = ROOT / 'docs' / 'rendimiento.json'
    report.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
