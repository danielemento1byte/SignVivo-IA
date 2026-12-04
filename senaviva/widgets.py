"""Piezas comunes de la ventana (Tkinter)."""
import sys
import tkinter as tk

import numpy as np

from .drawing import PhotoGuide, draw_hand, draw_scene, scene_view

BG, PANEL, CARD = '#0b1220', '#121c2f', '#1d2c47'
FG, MUTED, ACCENT = '#f4f8ff', '#a9bddb', '#4ae9ff'
OK, WARN = '#4ade80', '#ffd24a'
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
    return tk.PhotoImage(data=b'P6 %d %d 255\n' % (w, h) + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes(),
                         format='PPM')


class Video(tk.Frame):
    """Imagen de la cámara ajustada a su contenedor.

    En Windows se pinta directamente en la ventana: 8 ms por imagen en vez de 50 con Tkinter.
    """

    def __init__(self, parent):
        super().__init__(parent, bg='')
        self._frame = self._size = None
        self._label = None
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes as w
            self._user, self._gdi = ctypes.WinDLL('user32'), ctypes.WinDLL('gdi32')
            self._user.GetDC.argtypes, self._user.GetDC.restype = [w.HWND], w.HDC
            self._user.ReleaseDC.argtypes = [w.HWND, w.HDC]
            self._gdi.SetDIBitsToDevice.argtypes = [w.HDC, *[ctypes.c_int] * 2, *[w.DWORD] * 2, *[ctypes.c_int] * 2,
                                                    *[w.UINT] * 2, ctypes.c_void_p, ctypes.c_char_p, w.UINT]
            self.bind('<Expose>', lambda e: self._paint())
        else:
            self._label = tk.Label(self, bg='black', bd=0)
            self._label.pack()

    def show(self, bgr):
        import cv2
        h, w = bgr.shape[:2]
        k = min(self.master.winfo_width() / w, self.master.winfo_height() / h)
        size = max(int(w * k) // 4 * 4, 4), max(int(h * k), 4)       # Windows pide filas múltiplos de 4
        if self._label:
            self._frame = photo(bgr, *size)
            self._label.configure(image=self._frame)
        else:
            self._frame = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
        if size != self._size:
            self._size = size
            self.place(relx=.5, rely=.5, anchor='center', width=size[0], height=size[1])
        if not self._label:
            self._paint()

    def hide(self):
        self._frame = self._size = None
        self.place_forget()

    def _paint(self):
        import struct
        if self._frame is None or not self.winfo_ismapped():
            return
        h, w = self._frame.shape[:2]
        window = self.winfo_id()
        dc = self._user.GetDC(window)
        try:
            header = struct.pack('<IiiHHIIiiII', 40, w, -h, 1, 24, 0, 0, 0, 0, 0, 0)
            self._gdi.SetDIBitsToDevice(dc, 0, 0, w, h, 0, 0, 0, h, self._frame.ctypes.data, header, 0)
        finally:
            self._user.ReleaseDC(window, dc)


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


def dropdown(parent, variable, options, command):
    """Botón que abre una lista corta para elegir una opción."""
    widget = tk.Menubutton(parent, bg=CARD, fg=FG, activebackground=ACCENT, activeforeground=BG, relief='flat',
                           bd=0, cursor='hand2', takefocus=1, font=(FONT, 12, 'bold'), padx=8, pady=5)
    menu = widget['menu'] = tk.Menu(widget, tearoff=0, bg=CARD, fg=FG, activebackground=ACCENT, activeforeground=BG,
                                    selectcolor=ACCENT, font=(FONT, 12))
    for value, text in options:
        menu.add_radiobutton(label=text, variable=variable, value=value, command=command)
    return widget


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


class Seconds(tk.StringVar):
    """Segundos escritos a mano; acepta coma o punto."""

    def __init__(self, value):
        super().__init__()
        self.set(value)

    def set(self, value):
        super().set(f'{float(value):g}')

    def seconds(self, current, low, high):
        try:
            return min(max(float(self.get().replace(',', '.')), low), high)
        except ValueError:
            return current


def number(parent, variable, low, high, command):
    """Casilla para escribir un número o cambiarlo con las flechas."""
    box = tk.Spinbox(parent, textvariable=variable, from_=low, to=high, increment=.1, width=5, font=(FONT, 11, 'bold'),
                     bg=CARD, fg=ACCENT, insertbackground=FG, buttonbackground=CARD, relief='flat', justify='center',
                     command=command)
    for event in ('<Return>', '<FocusOut>'):
        box.bind(event, lambda e: command())
    return box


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
    guide = None            # fotos de las letras; se cargan una vez y se comparten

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
        HandView.guide = HandView.guide or PhotoGuide()
        if name in HandView.guide.tiles:
            self._put(HandView.guide.draw(name, self.size, mirror, marks))
            return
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
