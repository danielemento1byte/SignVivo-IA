"""Piezas comunes de la ventana (Tkinter)."""
import tkinter as tk

import numpy as np

from .drawing import draw_hand, draw_scene, scene_view

BG, PANEL, CARD = '#0b1220', '#121c2f', '#1d2c47'
FG, MUTED, ACCENT = '#f4f8ff', '#a9bddb', '#4ae9ff'
OK, WARN, DANGER = '#4ade80', '#ffd24a', '#f87171'
BLUE, GREEN, RED = '#1c6f92', '#1b7f4f', '#8a2f3d'
FONT = 'Segoe UI'


def photo(bgr, max_w, max_h):
    """Imagen BGR -> PhotoImage ajustada al espacio, sin librerías extra."""
    import cv2
    h, w = bgr.shape[:2]
    k = min(max_w / w, max_h / h)
    if k > 0 and abs(k - 1) > .02:
        bgr = cv2.resize(bgr, (max(1, int(w * k)), max(1, int(h * k))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    h, w = bgr.shape[:2]
    return tk.PhotoImage(data=b'P6 %d %d 255\n' % (w, h) + bgr[:, :, ::-1].tobytes(), format='PPM')


def button(parent, text, command, color=CARD, size=10, **kw):
    kw.setdefault('font', (FONT, size, 'bold'))
    kw.setdefault('padx', 8)
    kw.setdefault('pady', 5)
    return tk.Button(parent, text=text, command=command, bg=color, fg=FG, activebackground=ACCENT,
                     activeforeground=BG, disabledforeground='#5d7396', relief='flat', bd=0, cursor='hand2',
                     takefocus=1, **kw)


def label(parent, text='', size=10, color=MUTED, bold=False, bg=PANEL, wrap=True, **kw):
    kw.setdefault('anchor', 'w')
    widget = tk.Label(parent, text=text, bg=bg, fg=color, justify='left',
                      font=(FONT, size, 'bold' if bold else 'normal'), **kw)
    if wrap:
        widget.bind('<Configure>', lambda e: widget.configure(wraplength=max(e.width - 6, 100)))
    return widget


def radio(parent, text, variable, value, command=None, bg=PANEL):
    return tk.Radiobutton(parent, text=text, variable=variable, value=value, command=command or (lambda: None),
                          bg=bg, fg=FG, selectcolor=CARD, activebackground=bg, activeforeground=FG,
                          font=(FONT, 10), anchor='w', justify='left')


def check(parent, text, variable, command=None, bg=PANEL):
    widget = tk.Checkbutton(parent, text=text, variable=variable, command=command or (lambda: None), bg=bg,
                            fg=FG, selectcolor=CARD, activebackground=bg, activeforeground=FG,
                            font=(FONT, 10), anchor='w', justify='left')
    widget.bind('<Configure>', lambda e: widget.configure(wraplength=max(e.width - 40, 120)))
    return widget


def entry(parent, **kw):
    return tk.Entry(parent, font=(FONT, 12), bg=CARD, fg=FG, insertbackground=FG, relief='flat', **kw)


def listbox(parent, height, **kw):
    return tk.Listbox(parent, height=height, font=(FONT, 10), bg=BG, fg=FG, relief='flat',
                      selectbackground=ACCENT, selectforeground=BG, exportselection=False,
                      activestyle='none', highlightthickness=0, **kw)


def scale(parent, variable, low, high, step, command, **kw):
    return tk.Scale(parent, variable=variable, from_=low, to=high, resolution=step, orient='horizontal',
                    bg=ACCENT, showvalue=False, fg=FG, troughcolor=CARD, highlightthickness=0, bd=0,
                    sliderrelief='flat', activebackground=FG, width=14, sliderlength=26,
                    command=lambda _: command(), **kw)


def slider(parent, text, variable, low, high, command):
    """Ajuste fino en segundos."""
    row = tk.Frame(parent, bg=PANEL)
    tk.Label(row, text=text, bg=PANEL, fg=FG, font=(FONT, 10), anchor='w').pack(side='left')
    tk.Label(row, textvariable=variable, bg=PANEL, fg=ACCENT, font=(FONT, 10, 'bold'), width=4
             ).pack(side='right')
    scale(row, variable, low, high, .1, command).pack(side='right', fill='x', expand=True, padx=(8, 0))
    return row


class Ring(tk.Canvas):
    """Letra o seña en grande con su cuenta: verde = escribir, ámbar = repetir."""

    def __init__(self, parent, size):
        super().__init__(parent, width=size, height=size, bg=BG, highlightthickness=0)
        m, w = size * .1, max(int(size * .07), 4)
        box = (m, m, size - m, size - m)
        self.create_oval(*box, outline=CARD, width=w)
        self.arc = self.create_arc(*box, start=90, extent=0, style='arc', width=w, outline=OK)
        self.text = self.create_text(size / 2, size / 2, text='', fill=FG)
        self.size = size

    def show(self, text, progress=0., repeat=0., color=FG):
        size = max(int(self.size * (.42 if len(text) <= 2 else min(.9 / len(text), .2))), 9)
        self.itemconfigure(self.text, text=text, fill=color, font=(FONT, -size, 'bold'))
        value, shade = (progress, OK) if progress else (repeat, WARN)
        self.itemconfigure(self.arc, extent=-359.9 * min(value, 1.), outline=shade)


class HandView(tk.Canvas):
    """Guía visual: la mano de una letra, una seña propia en movimiento o una imagen."""

    def __init__(self, parent, size):
        super().__init__(parent, width=size, height=size, bg=BG, highlightthickness=0)
        self.size, self._job, self._image, self._key = size, None, None, None

    def _put(self, bgr):
        self._image = photo(bgr, self.size, self.size)
        self.delete('all')
        self.create_image(self.size // 2, self.size // 2, image=self._image)

    def letter(self, points, name='', mirror=False, marks=None):
        """Dibuja la mano modelo; no repite el trabajo si nada cambió."""
        key = (name, mirror, tuple(marks or ()))
        if key == self._key and self._job is None:
            return
        self.stop()
        self._key = key
        p = np.asarray(points, np.float32) * ((-1, 1, 1) if mirror else (1, 1, 1))
        self._put(draw_hand(p, self.size, marks, name))

    def picture(self, bgr):
        self.stop()
        self._put(bgr)

    def play(self, frames):
        """Repite en bucle una seña grabada (solo puntos)."""
        self.stop()
        a = np.asarray(frames, np.float32)
        a = a[np.isfinite(a).all(axis=(2, 3)).any(axis=1)]
        if len(a):
            self._frames, self._view, self._index = a, scene_view(a), 0
            self._step()

    def _step(self):
        self._put(draw_scene(self._frames[self._index % len(self._frames)], self.size, self._view))
        self._index += 1
        self._job = self.after(80, self._step)

    def stop(self):
        if self._job:
            self.after_cancel(self._job)
        self._job = self._key = None
        self.delete('all')
