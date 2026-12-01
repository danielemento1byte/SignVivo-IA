"""Piezas comunes de la ventana (Tkinter)."""
import tkinter as tk

import numpy as np

from .tracking import CONNECTIONS

BG, PANEL, CARD = '#0b1220', '#121c2f', '#1b2942'
FG, MUTED, ACCENT = '#f2f7ff', '#9fb4d1', '#38c6e8'
OK, WARN, DANGER = '#4ade80', '#fbbf24', '#f87171'
BLUE, GREEN, RED = '#1f6f8b', '#1f7a4d', '#7f2d3a'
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


def button(parent, text, command, color=CARD, **kw):
    kw.setdefault('font', (FONT, 10, 'bold'))
    kw.setdefault('padx', 8)
    kw.setdefault('pady', 5)
    return tk.Button(parent, text=text, command=command, bg=color, fg=FG, activebackground=ACCENT,
                     activeforeground=BG, relief='flat', bd=0, cursor='hand2', takefocus=1, **kw)


def label(parent, text='', size=10, color=MUTED, bold=False, bg=PANEL, wrap=True, **kw):
    widget = tk.Label(parent, text=text, bg=bg, fg=color, anchor='w', justify='left',
                      font=(FONT, size, 'bold' if bold else 'normal'), **kw)
    if wrap:
        widget.bind('<Configure>', lambda e: widget.configure(wraplength=max(e.width - 6, 100)))
    return widget


def radio(parent, text, variable, value, command=None, bg=PANEL):
    return tk.Radiobutton(parent, text=text, variable=variable, value=value, command=command, bg=bg,
                          fg=FG, selectcolor=CARD, activebackground=bg, activeforeground=FG,
                          font=(FONT, 10), anchor='w', justify='left')


def check(parent, text, variable, command=None, bg=PANEL):
    widget = tk.Checkbutton(parent, text=text, variable=variable, command=command, bg=bg, fg=FG,
                            selectcolor=CARD, activebackground=bg, activeforeground=FG,
                            font=(FONT, 10), anchor='w', justify='left')
    widget.bind('<Configure>', lambda e: widget.configure(wraplength=max(e.width - 40, 120)))
    return widget


def entry(parent, **kw):
    return tk.Entry(parent, font=(FONT, 12), bg=CARD, fg=FG, insertbackground=FG, relief='flat', **kw)


def listbox(parent, height, **kw):
    return tk.Listbox(parent, height=height, font=(FONT, 10), bg=BG, fg=FG, relief='flat',
                      selectbackground=ACCENT, selectforeground=BG, exportselection=False,
                      activestyle='none', **kw)


class Bar(tk.Canvas):
    def __init__(self, parent, color):
        super().__init__(parent, height=8, bg=CARD, highlightthickness=0)
        self.fill = self.create_rectangle(0, 0, 0, 8, fill=color, width=0)

    def set(self, value):
        self.coords(self.fill, 0, 0, self.winfo_width() * min(max(value, 0), 1), 8)


class Animation(tk.Canvas):
    """Reproduce en bucle los puntos de un ejemplo (sin imágenes de la persona)."""

    def __init__(self, parent, size=230):
        super().__init__(parent, width=size, height=size, bg=BG, highlightthickness=0)
        self.size, self.frames, self.index, self._job = size, None, 0, None

    def play(self, frames):
        self.stop()
        a = np.asarray(frames, np.float32)
        present = np.isfinite(a).all(axis=(2, 3))
        a, present = a[present.any(1)], present[present.any(1)]
        if not len(a):
            return
        points = a[present][..., :2].reshape(-1, 2)
        low, high = points.min(0), points.max(0)
        k = (self.size - 30) / max(float((high - low).max()), 1e-3)
        self.view = low, k, (self.size - (high - low) * k) / 2
        self.frames, self.present, self.index = a, present, 0
        self._step()

    def _step(self):
        self.delete('all')
        i = self.index % len(self.frames)
        low, k, offset = self.view
        for slot, color in enumerate((OK, WARN)):
            if not self.present[i, slot]:
                continue
            p = (self.frames[i, slot, :, :2] - low) * k + offset
            for a, b in CONNECTIONS:
                self.create_line(*p[a].tolist(), *p[b].tolist(), fill=color, width=2)
            for x, y in p.tolist():
                self.create_oval(x - 2, y - 2, x + 2, y + 2, fill=FG, outline='')
        self.index += 1
        self._job = self.after(70, self._step)

    def show(self, bgr):
        """Foto fija de referencia."""
        self.stop()
        self._photo = photo(bgr, self.size, self.size)
        self.create_image(self.size // 2, self.size // 2, image=self._photo)

    def stop(self):
        if self._job:
            self.after_cancel(self._job)
        self._job, self.frames = None, None
        self.delete('all')
