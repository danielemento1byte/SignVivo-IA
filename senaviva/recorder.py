"""Captura guiada de ejemplos y de la calibración. Lógica pura con reloj externo."""
import numpy as np

from .segmentation import MotionSegmenter

COUNTDOWN = 2.5
NEXT_COUNTDOWN = 1.2      # entre un ejemplo y el siguiente
STATIC_SECONDS = 1.1
CALIBRATION_SECONDS = 3.0
DYNAMIC_TIMEOUT = 7.0
MIN_VISIBLE = .6


def _visible(frames):
    return float(np.isfinite(frames).all(axis=(2, 3)).any(axis=1).mean())


class Recorder:
    """Pide `repetitions` ejemplos válidos. kind: 'fija' | 'movimiento' | 'calibrar'."""

    def __init__(self, kind, repetitions=5, countdown=COUNTDOWN):
        self.kind, self.countdown = kind, countdown
        self.repetitions = 1 if kind == 'calibrar' else repetitions
        self.samples = []
        self.message = ''
        self.problem = ''
        self._start = None

    @property
    def done(self):
        return len(self.samples) >= self.repetitions

    def _restart(self, now):
        self._start = now
        self._frames = []
        self._segmenter = MotionSegmenter()

    def update(self, iso, now):
        if self.done:
            return True
        if self._start is None:
            self._restart(now)
        elapsed = now - self._start
        countdown = min(NEXT_COUNTDOWN, self.countdown) if self.samples and self.kind == 'fija' else self.countdown
        count = '' if self.kind == 'calibrar' else f'Ejemplo {len(self.samples) + 1}/{self.repetitions}. '
        if elapsed < countdown:
            what = ('Abre la mano frente a la cámara' if self.kind == 'calibrar'
                    else 'Prepara la seña' if self.kind == 'fija'
                    else 'Manos quietas en la posición inicial')
            self.message = f'{count}{what}… {countdown - elapsed:.0f}'
            if self.kind == 'movimiento':
                self._segmenter.update(iso, now)
                self._segmenter.reset()
                self._segmenter.update(iso, now)
            return False
        if self.kind == 'movimiento':
            self.message = f'{count}¡Haz la seña y detén las manos!'
            segment = self._segmenter.update(iso, now)
            if segment:
                self._accept(segment.frames, now)
            elif elapsed > countdown + DYNAMIC_TIMEOUT:
                self.problem = 'No se detectó movimiento completo; repite.'
                self._restart(now)
            return self.done
        seconds = CALIBRATION_SECONDS if self.kind == 'calibrar' else STATIC_SECONDS
        self.message = f'{count}Grabando, mantén la posición…'
        self._frames.append(np.array(iso, np.float32))
        if elapsed >= countdown + seconds:
            self._accept(np.stack(self._frames), now)
        return self.done

    def _accept(self, frames, now):
        if len(frames) >= 8 and _visible(frames) >= MIN_VISIBLE:
            self.samples.append(frames)
            self.problem = ''
        else:
            self.problem = 'Las manos no se vieron bien; repite.'
        self._restart(now)
