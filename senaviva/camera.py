"""Hilo de cámara: captura, seguimiento de manos y motor, sin bloquear la ventana."""
from dataclasses import dataclass
import sys
import threading
import time
import traceback

import numpy as np

from .drawing import draw_on_camera
from .engine import View, isotropic
from .tracking import HandsTracker

LOW_LIGHT = 55
ECO = {'model_complexity': 0, 'detect_width': 480, 'fps': 15}
NORMAL = {'model_complexity': 1, 'detect_width': 0, 'fps': 30}


@dataclass
class Snapshot:
    number: int
    frame: object          # BGR espejado con esqueleto, o None
    view: View
    raw: object = None
    fps: float = 0.
    milliseconds: float = 0.
    dark: bool = False
    error: str = ''
    recording: str = ''


def brighten(frame, target=95):
    """Aclara imágenes oscuras para que se vea la persona y el detector encuentre la mano."""
    import cv2
    mean = float(frame[::8, ::8].mean())
    if mean >= 70:
        return frame
    gamma = max(.35, np.log(target / 255) / np.log(max(mean, 4.) / 255))
    return cv2.LUT(frame, (255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))


def open_camera(index):
    import cv2
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == 'win32' else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return None


class CameraWorker(threading.Thread):
    def __init__(self, engine, voice, index=0, eco=False, opener=open_camera, tracker=HandsTracker):
        super().__init__(name='camara', daemon=True)
        self.engine, self.voice, self.index, self.eco = engine, voice, index, eco
        self.opener, self.tracker_class = opener, tracker
        self.lock = threading.Lock()      # protege motor y grabador
        self.stopping = threading.Event()
        self.capture = None               # se conserva al cambiar de detector
        self.recorder = None
        self.finished = None              # grabador completado, lo recoge la ventana
        self.snapshot = Snapshot(0, None, View(status='Iniciando cámara…'))

    def start_recording(self, recorder):
        with self.lock:
            self.engine.reset()
            self.finished = None
            self.recorder = recorder

    def cancel_recording(self):
        with self.lock:
            self.recorder = None
            self.engine.reset()

    def _publish(self, **kw):
        kw.setdefault('view', View())
        kw.setdefault('frame', None)
        self.snapshot = Snapshot(self.snapshot.number + 1, **kw)

    def run(self):
        try:
            while not self.stopping.is_set():
                key = self._tracker_key()
                eco, hands, detection = key
                settings = ECO if eco else NORMAL
                with self.tracker_class(settings['model_complexity'], settings['detect_width'],
                                        hands, detection) as tracker:
                    self._session(tracker, settings, key)
        except Exception as exc:     # se muestra en la ventana en vez de cerrar
            traceback.print_exc()
            self._publish(error=f'{exc}')
        finally:
            self._release()

    def _tracker_key(self):
        if self.recorder:            # grabar y calibrar siempre ven las dos manos
            return self.eco, 2, .55
        return self.eco, self.engine.hands_needed, .5 if self.engine.mode == 'letras' else .55

    def _session(self, tracker, settings, key):
        import cv2
        failures, last, fps = 0, None, 0.
        while not self.stopping.is_set() and self._tracker_key() == key:
            started = time.perf_counter()
            if self.capture is None:
                self.capture = self.opener(self.index)
                if self.capture is None:
                    self._publish(error='No se pudo abrir la cámara. Cierra otros programas que la usen '
                                        'y revisa los permisos de Windows. Reintentando…')
                    self.stopping.wait(2)
                    continue
            ok, frame = self.capture.read()
            if not ok:
                failures += 1
                if failures >= 20:
                    self._release()
                    failures = 0
                    self._publish(error='La cámara dejó de enviar imagen. Reconectando…')
                self.stopping.wait(.05)
                continue
            failures = 0
            dark = float(frame[::16, ::16].mean()) < LOW_LIGHT
            frame = brighten(cv2.flip(frame, 1))
            now = time.perf_counter()
            raw = tracker.process(frame)
            h, w = frame.shape[:2]
            recording = ''
            with self.lock:
                if self.recorder:
                    done = self.recorder.update(isotropic(raw, w / h), now)
                    recording = f'{self.recorder.message}\n{self.recorder.problem}'.strip()
                    view = View(hands=int(np.isfinite(raw).all(axis=(1, 2)).sum()), status='Grabando')
                    if done:
                        self.finished, self.recorder = self.recorder, None
                        self.engine.reset()
                else:
                    view = self.engine.process(raw, now, (w, h))
            if view.speak:
                self.voice.say(view.speak)
            draw_on_camera(frame, raw, view.marks)
            if last is not None:
                instant = 1 / max(now - last, 1e-3)
                fps = instant if not fps else fps + .1 * (instant - fps)
            last = now
            elapsed = time.perf_counter() - started
            self._publish(frame=frame, view=view, raw=raw, fps=fps, dark=dark,
                          milliseconds=(time.perf_counter() - now) * 1000, recording=recording)
            self.stopping.wait(max(0., 1 / settings['fps'] - elapsed))
        if self.stopping.is_set():
            self._release()

    def _release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def stop(self):
        self.stopping.set()
        if self.is_alive():
            self.join(timeout=5)
