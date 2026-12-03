"""Genera capturas de la ventana con manos SINTÉTICAS (sin cámara ni personas)."""
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from conftest import OPEN, POINT, frame, still  # noqa: E402
from senaviva.alphabet import Alphabet  # noqa: E402
from senaviva.audio import VoiceSpeaker  # noqa: E402
from senaviva.camera import CameraWorker  # noqa: E402
from senaviva.storage import SignStore, write_json  # noqa: E402
from senaviva.ui import App  # noqa: E402

GUIDES = Alphabet().guides


class Capture:
    def read(self):
        return True, np.full((480, 640, 3), (70, 55, 45), np.uint8)

    def release(self):
        pass


class Tracker:
    letter = 'L'

    def __init__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def process(self, image):
        p = GUIDES[self.letter] * .17
        p[:, :2] = (p[:, :2] + (0, 0)) * (.75, 1) + (.5, .8)
        return frame(right=p.astype(np.float32))


def main():
    import ctypes
    from PIL import ImageGrab
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    small = '--pequena' in sys.argv
    with tempfile.TemporaryDirectory() as folder:
        store = SignStore(Path(folder))
        for name, pose in (('HOLA', OPEN), ('NO', POINT)):
            store.set_meta(name, 'palabra', 'personalizada')
            for i in range(5):
                store.add(name, 'fija', still(pose, seed=i, size=.17, at=(.66, .8)), consent=True)
        write_json(store.base / 'config.json', {'ritmo': True, 'letter_repeat': 0})
        root = tk.Tk()
        app = App(root, store=store, voice=VoiceSpeaker(enabled=False),
                  worker_class=lambda *a: CameraWorker(*a, opener=lambda _: Capture(), tracker=Tracker))
        root.attributes('-topmost', True)
        if small:
            root.geometry('%dx%d+0+0' % root.minsize())

        def run(seconds):
            end = time.time() + seconds
            while time.time() < end:
                root.update()
                time.sleep(.01)

        def grab(name):
            run(1.2)
            for key in ('inicio', app.section):
                f = app.frames[key]
                if f.winfo_ismapped() and f.winfo_reqheight() > f.winfo_height():
                    print(name, 'RECORTADO: necesita', f.winfo_reqheight(), 'y hay', f.winfo_height())
            x, y = root.winfo_rootx(), root.winfo_rooty()
            ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(
                ROOT / 'docs' / f'captura_{name}{"_pequena" if small else ""}.png')

        run(3)
        print('ventana', root.winfo_width(), 'x', root.winfo_height(), '| texto:', app.engine.message.text)
        app.show('asistente')
        grab('asistente')
        app.assistant_step(1)
        grab('ritmo')
        app.show('inicio')
        app.clear()
        for letter in 'HOL':
            Tracker.letter = letter
            run(1.1)
        grab('letras')
        app.set_canvas('Buenos días, somos estudiantes de la UNI')
        app.toggle_practice()
        for _ in range(8):
            app.skip_letter()
        grab('practica')
        app.change_mode('senas')
        app.active_list.selection_set(0)
        app.preview_active()
        grab('senas')
        app.change_mode('letras')
        for key in ('menu', 'ensenar', 'biblioteca', 'ajustes'):
            app.show(key)
            if key == 'biblioteca':
                app.sign_list.selection_set(0)
                app.preview_selected()
            grab(key)
        if not small:
            app.show('inicio')
            app.engine.message.set_text('HOLA AMIGO')
            app.toggle_present()
            grab('presentar')
            app.toggle_present()
        app.close()


if __name__ == '__main__':
    main()
