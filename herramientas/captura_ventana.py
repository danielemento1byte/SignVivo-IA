"""Genera capturas de la ventana con manos SINTÉTICAS (sin cámara ni personas)."""
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from conftest import OPEN, POINT, frame, hand, still  # noqa: E402
from senaviva.audio import VoiceSpeaker  # noqa: E402
from senaviva.camera import CameraWorker  # noqa: E402
from senaviva.storage import SignStore  # noqa: E402
from senaviva.ui import App  # noqa: E402


class Capture:
    def read(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[:] = (70, 55, 45)
        return True, image

    def release(self):
        pass


class Tracker:
    def __init__(self, *a):
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def process(self, image):
        self.n += 1
        return frame(right=hand(OPEN, at=(.5, .8), size=.17, noise=.01, seed=self.n))


def grab(window, path):
    from PIL import ImageGrab
    window.attributes('-topmost', True)
    window.update()
    time.sleep(.4)
    window.update()
    x, y = window.winfo_rootx(), window.winfo_rooty()
    ImageGrab.grab((x, y, x + window.winfo_width(), y + window.winfo_height())).save(path)


def main():
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    small = '--pequena' in sys.argv
    with tempfile.TemporaryDirectory() as folder:
        store = SignStore(Path(folder))
        for name, pose in (('HOLA', OPEN), ('NO', POINT)):
            store.set_meta(name, 'palabra', 'personalizada')
            for i in range(5):
                store.add(name, 'fija', still(pose, seed=i, size=.17, at=(.66, .8)), consent=True)
        root = tk.Tk()
        app = App(root, store=store, voice=VoiceSpeaker(enabled=False),
                  worker_class=lambda *a: CameraWorker(*a, opener=lambda _: Capture(), tracker=Tracker))
        if small:
            root.geometry('%dx%d+0+0' % root.minsize())
        end = time.time() + 4
        while time.time() < end:
            root.update()
            time.sleep(.01)
        print('ventana', root.winfo_width(), 'x', root.winfo_height(), 'pantalla',
              root.winfo_screenwidth(), 'x', root.winfo_screenheight(), '| texto:', app.engine.message.text)
        suffix = '_pequena' if small else ''
        for key in ('deletreo', 'comunicar', 'ensenar', 'incluido', 'cotidianas', 'mias', 'ajustes'):
            tab = key in ('incluido', 'cotidianas', 'mias')
            app.open_library(key) if tab else app.show(key)
            if key == 'incluido':
                app.show_letter('L')
            if key == 'mias':
                app.sign_list.selection_set(0)
                app.preview_selected()
            if key == 'deletreo':
                for letter in 'HOL':
                    app.type_letter(letter)
            end = time.time() + 1
            while time.time() < end:
                root.update()
                time.sleep(.01)
            frame_ = app.frames['biblioteca' if tab else key]
            need, have = frame_.winfo_reqheight(), frame_.winfo_height()
            print(key, 'alto necesario', need, 'disponible', have, '' if need <= have else 'RECORTADO')
            grab(root, ROOT / 'docs' / f'captura_{key}{suffix}.png')
            if key == 'deletreo':
                app.clear()
        app.close()

if __name__ == '__main__':
    main()
