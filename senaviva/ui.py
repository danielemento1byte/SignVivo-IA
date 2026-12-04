"""Ventana principal (Tkinter): a la izquierda cámara y mensaje; a la derecha la guía."""
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox

from .alphabet import DIGITS_PATH, FINGER_NAMES, load_optional as load_alphabet
from .audio import VoiceSpeaker
from .calibration import distance_hint, load_profile
from .camera import CameraWorker
from .config import MIN_SAMPLES
from .drawing import COLOURS
from .engine import MODEL_FLOOR, ROLES, SIDES, VOICE_MODES, Engine, isotropic
from .gestures import Recognizer
from .lsp_model import load_optional
from .packages import add_included
from .practice import (ERASE, EXHIBIT, HOW, REST, SPACE, SPEAK, SWITCH, Guide, read_reference,
                       speed_for_hold, times_for_hold, times_for_speed)
from .sections import COMMUNITY, STRICT, STRICT_FLOOR, TIME_LIMITS as LIMITS, Sections
from .spelling import LETTERS, suggest
from .storage import SignStore, read_json, write_json
from .widgets import (ACCENT, BG, BLUE, CARD, FG, FONT, GREEN, MUTED, OK, PANEL, RED, WARN, HandView, Ring,
                      Seconds, Video, button, dropdown, label, listbox, number, photo, scale)

GAP = '␣'                   # marca visible del espacio en el mensaje
SHORT = {SPACE: GAP, ERASE: '⌫', SPEAK: '🔊', SWITCH: '⇄'}      # cómo se ve cada gesto en el círculo
GESTURES = {            # (botón, título, explicación, para qué manos)
    SPACE: ('✋ Espacio', 'Espacio', 'Abre la mano con los dedos separados.', ('letras',)),
    ERASE: ('👎 Limpiar', 'Borrar todo', 'Puño con el pulgar hacia abajo: borra todo el mensaje.',
            ('letras', 'numeros', 'senas')),
    SPEAK: ('👍 Decir', 'Decir todo', 'Puño con el pulgar hacia arriba: dice el mensaje sin esperar.',
            ('letras', 'numeros', 'senas')),
    SWITCH: ('🤟 123', 'Letras ⇄ números', 'Pulgar, índice y meñique estirados: cambia lo que escribe esa mano.',
             ('letras', 'numeros')),
    REST: ('💤 Descanso', 'Descanso', 'Gira la palma hacia ti, con la mano suelta: no escribe nada.',
           ('letras', 'numeros', 'senas')),
}
ROLE_NAMES = {'letras': 'Letras', 'numeros': 'Números', 'senas': 'Mis señas', 'nada': 'Apagada'}
VOICE_NAMES = ('Al instante: cada letra, seña y palabra', 'Cada palabra, al terminarla',
               'La frase completa, al bajar las manos', 'Solo cuando pulso «Hablar»')
CHOICES = 7
HINT = 'Escribe o pega aquí un texto para practicarlo, o abre un archivo.'
IDLE = {'letras': 'Haz una letra', 'numeros': 'Haz un número', 'senas': 'Haz una seña', 'nada': 'Apagada'}
IMAGES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


class App(Sections):
    def __init__(self, root, camera=0, eco=False, store=None, voice=None, worker_class=CameraWorker,
                 lsp=None):
        self.root = root
        self.store = store or SignStore()
        self.settings = read_json(self.store.base / 'config.json', {})
        self.profile_path = self.store.base / 'perfil.json'
        self.profile = load_profile(self.profile_path)
        self.voice = voice or VoiceSpeaker()
        self.lsp, lsp_error = (lsp, '') if lsp else load_optional()
        self.strictness = STRICT if self.settings.get('exigente') else 1.
        self.photos = {}                     # fotos de referencia (solo alfabeto ASL)
        words, letters = self._recognizers()
        self.engine = Engine(words, lsp=self.lsp, letters=letters, mode='letras',
                             digits=load_alphabet(DIGITS_PATH)[0])
        self.alphabet_name = ''
        error = self._load_alphabet(self.settings.get('abecedario', 'peruano'))
        mode = self.settings.get('voz')
        if 'sonido' in self.settings:         # versión anterior: botón de silencio y «palabra» de fábrica
            mode = 'manual' if not self.settings.pop('sonido') else None if mode == 'palabra' else mode
        self.engine.voice_mode = mode if mode in VOICE_MODES else 'todo'
        for name, (low, high) in LIMITS.items():
            value = self.settings.get(name)
            if isinstance(value, (int, float)):
                setattr(self.engine, name, float(min(max(value, low), high)))
        if self.settings.pop('confirmar_siempre', None) is not None:      # versión anterior: esperaba más al bajar la mano
            self.engine.word_pause = min(self.engine.word_pause, times_for_speed(speed_for_hold(self.engine.letter_hold))[2])
        self.engine.ask = bool(self.settings.get('preguntar', True))
        self.engine.use_model = bool(self.lsp) and bool(self.settings.get('modelo_corpus', False))
        self.engine.model_floor = STRICT_FLOOR if self.strictness > 1 else MODEL_FLOOR
        self._apply_profile()
        self.worker = worker_class(self.engine, self.voice, camera, eco or bool(self.settings.get('eco')))
        self.job = None                      # grabación en curso
        self._rebuilds = 0
        self.section = 'inicio'
        self.agreed = False                  # consentimiento para guardar letras en esta sesión
        self.presenting = False
        self._note = ('', 0.)
        self._seen = self._shown = -1
        self._choices = None
        self.double = bool(self.settings.get('dos_paneles', True))
        self._last, self._drawn = ['', ''], [None, None]       # último leído y dibujado en cada panel
        self._flash = self._canvas_image = None
        self._closing = False
        self.panel = 0 if self.engine.left_handed else 1       # mano cuya tabla se ve
        self._roles = None
        self._build()
        self._show_hands()
        self._practice_button()
        self.refresh()
        if error or lsp_error:
            self.notify(error or lsp_error)
        self.show('inicio' if self.settings.get('ritmo') else 'asistente')
        self.worker.start()
        self.root.after(30, self._poll)

    def _recognizers(self):
        return (Recognizer(self.store.samples('palabra', self.off), MIN_SAMPLES, self.strictness),
                Recognizer(self.store.samples('letra'), MIN_SAMPLES, self.strictness))

    def _load_alphabet(self, name):
        """'peruano' (incluido), 'asl' (estadounidense) o 'mias' (solo letras enseñadas)."""
        alphabet, error = None, ''
        if name == 'asl':
            try:
                from .asl.classifier import ASLClassifier, reference_letters
                alphabet, self.photos = ASLClassifier(), reference_letters()
            except Exception as exc:
                error, name = f'Alfabeto ASL no disponible: {exc}', 'peruano'
        if name not in ('asl', 'mias'):
            name = 'peruano'
            alphabet, problem = load_alphabet()
            error = error or problem
        self.alphabet_name, self.engine.alphabet = name, alphabet
        return error

    # ---------- construcción ----------
    def _build(self):
        r = self.root
        r.title('SeñaViva AI')
        r.configure(bg=BG)
        k = self.scale = r.winfo_fpixels('1i') / 96
        width = min(int(1240 * k), r.winfo_screenwidth() - 30)
        height = min(int(780 * k), r.winfo_screenheight() - 90)
        self.small = height < 740 * k         # laptops de pantalla baja
        r.geometry(f'{width}x{height}+8+8')
        r.minsize(min(width, int(940 * k)), min(height, int(724 * k)))
        r.protocol('WM_DELETE_WINDOW', self.close)

        head = self.head = tk.Frame(r, bg=BG)
        head.pack(fill='x', padx=14, pady=(8, 6))
        tk.Label(head, text='SeñaViva AI', font=(FONT, 17, 'bold'), bg=BG, fg=FG).pack(side='left', padx=(0, 18))
        self.double_button = button(head, '', self.toggle_double, size=12)
        self.double_button.pack(side='left')
        button(head, '☰ Menú', lambda: self.show('menu'), size=12).pack(side='right')
        self.voice_mode = tk.StringVar(value=self.engine.voice_mode)
        self.voice_button = dropdown(head, self.voice_mode, zip(VOICE_MODES, VOICE_NAMES), self.change_voice)
        self.voice_button.pack(side='right', padx=6, fill='y')
        button(head, '⛶ Presentar', self.toggle_present, size=12).pack(side='right')

        body = tk.Frame(r, bg=BG)
        body.pack(fill='both', expand=True, padx=14, pady=(0, 10))
        side = self.side = tk.Frame(body, bg=PANEL, width=int(410 * k))
        side.pack(side='right', fill='y', padx=(12, 0))
        side.pack_propagate(False)
        left = self.left = tk.Frame(body, bg=BG)
        left.pack(side='left', fill='both', expand=True)

        # se coloca desde abajo para que el mensaje y sus botones nunca queden ocultos
        actions = tk.Frame(left, bg=BG)
        actions.pack(side='bottom', fill='x', pady=(6, 0))
        for i, (text, command, color, weight) in enumerate((
                ('▶ Hablar', self.speak, GREEN, 3), ('✋ Espacio', self.space, BLUE, 3),
                ('⌫ Borrar', self.undo, CARD, 2), ('👎 Limpiar', self.clear, CARD, 2), ('Copiar', self.copy, CARD, 2))):
            button(actions, text, command, color, 12, padx=3).grid(row=0, column=i, sticky='ew', padx=2)
            actions.columnconfigure(i, weight=weight)
        self.text = tk.Text(left, height=2, bg='black', fg='#ffe94a', insertbackground=FG,
                            font=(FONT, 24, 'bold'), wrap='word', relief='flat', padx=10, pady=4, undo=True)
        self.text.pack(side='bottom', fill='x')
        self.text.tag_configure('gap', foreground='#6b7fa3')
        self.text.bind('<KeyRelease>', lambda e: self.edit_message())
        self.text.bind('<FocusIn>', lambda e: self._sync_message(True))
        self.text.bind('<FocusOut>', lambda e: self._sync_message(True))
        self.text.bind('<Return>', lambda e: (self.enter(), 'break')[1])
        # una sola franja cambia según el momento: confirmar, corregir la letra o completar la palabra
        strip = self.strip = tk.Frame(left, bg=BG, height=int(36 * k))
        strip.pack(side='bottom', fill='x', pady=4)
        strip.pack_propagate(False)
        self.strip_label = tk.Label(strip, bg=BG, fg=MUTED, font=(FONT, 11), anchor='w')
        self.strip_label.pack(side='left', padx=(4, 6))
        self.choice_buttons = [button(strip, '', lambda i=i: self.choose(i), size=12, padx=12, pady=2)
                               for i in range(CHOICES)]
        self.status = tk.Label(left, text='', bg=CARD, fg=ACCENT, font=(FONT, 13, 'bold'), anchor='w', padx=10,
                               pady=4, width=1)
        self.status.pack(side='bottom', fill='x', pady=(6, 0))

        self.stage = tk.Frame(left, bg='black')
        self.stage.pack(fill='both', expand=True)
        self.video = tk.Label(self.stage, bg='black', fg=FG, font=(FONT, 13), text='Iniciando cámara…')
        self.video.place(relx=.5, rely=.5, anchor='center')
        self.screen = Video(self.stage)
        for w in (self.video, self.screen):
            w.bind('<Button-1>', lambda e: r.focus_set())
        self.overlay = tk.Label(self.stage, bg=CARD, fg=FG, font=(FONT, 15, 'bold'), padx=14, pady=8)
        self.notice = tk.Label(self.stage, bg=BG, fg=WARN, font=(FONT, 11, 'bold'), padx=10, pady=4, justify='left')
        self.ring = Ring(self.stage, int(130 * k))
        self.ring.place(relx=1., x=-8, y=8, anchor='ne')
        self.big_ring = Ring(self.stage, int(220 * k))
        self.exit_hint = tk.Label(self.stage, text='Esc: salir', bg='black', fg=MUTED, font=(FONT, 11))

        self._build_sections(side)
        r.bind('<Return>', lambda e: self._key(e, self.enter))
        r.bind('<space>', lambda e: self._key(e, self.space))
        r.bind('<BackSpace>', lambda e: self._key(e, self.undo))
        r.bind('<Escape>', lambda e: self.escape())
        r.bind('<F11>', lambda e: self.toggle_present())
        self.change_voice()

    def _section_inicio(self, f):
        """Guía al lado de la cámara, texto para practicar y velocidad."""
        speed = tk.Frame(f, bg=PANEL)
        speed.pack(side='bottom', fill='x', padx=12, pady=(4, 10))
        self._speed_bar(speed)

        # un panel por mano, como en el espejo; su botón dice qué hace y la elige
        row = self.pane_row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=10, pady=(8, 4))
        self.hand_buttons, self.panes, self.views, self.titles, self.bars = [], [], [], [], []
        for slot in range(2):
            b = button(row, '', lambda i=slot: self.pick_hand(i), size=11, padx=2, pady=4)
            b.grid(row=0, column=slot, sticky='ew', padx=2)
            pane = tk.Frame(row, bg=PANEL)
            view = HandView(pane, int((100 if self.small else 140) * self.scale))
            view.pack(pady=(4, 0))
            view.bind('<Button-1>', lambda e, i=slot: self.pick_hand(i))
            bar = tk.Frame(pane, bg=CARD, height=int(5 * self.scale))
            bar.pack(fill='x', padx=6, pady=3)
            box = tk.Frame(pane, bg=PANEL, height=int(38 * self.scale), width=10)
            box.pack(fill='x')
            box.pack_propagate(False)
            title = label(box, '', 14, FG, True, anchor='center')
            title.pack(fill='both', expand=True)
            for things, x in ((self.hand_buttons, b), (self.panes, pane), (self.views, view), (self.titles, title),
                              (self.bars, tk.Frame(bar, bg=OK))):
                things.append(x)
        info = self.guide_info = tk.Frame(row, bg=PANEL)
        self.guide_text = label(info, '', 11, ACCENT)
        self.guide_text.pack(fill='x')
        self.train_button = button(info, 'Enseñarle mi forma', self.teach_current, GREEN, 10, pady=3)
        self.forget_button = button(info, '', self.forget_current, RED, 10, pady=3)
        row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=12, pady=(0, 4))
        for name, (b, g, r) in zip(FINGER_NAMES, COLOURS):
            tk.Label(row, text='● ' + name, bg=PANEL, fg=f'#{r:02x}{g:02x}{b:02x}', font=(FONT, 9, 'bold')
                     ).pack(side='left', expand=True)

        row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=12, pady=(0, 4))
        self.role_buttons = {}
        for i, role in enumerate(ROLES):
            b = button(row, ROLE_NAMES[role], lambda x=role: self.set_role(x), size=10, padx=0, pady=2)
            b.grid(row=0, column=i, sticky='ew', padx=1)
            self.role_buttons[role] = b
        row.columnconfigure(tuple(range(4)), weight=1, uniform='r')
        self.switch = tk.Frame(f, bg=PANEL)
        self.switch.pack(fill='x', padx=12)
        self.letters_box = tk.Frame(self.switch, bg=PANEL)
        self.letter_buttons = {}
        for i, letter in enumerate(LETTERS):
            b = button(self.letters_box, letter, lambda x=letter: self.pick_letter(x), size=11, padx=0, pady=2)
            b.grid(row=i // 9, column=i % 9, sticky='ew', padx=1, pady=1)
            self.letter_buttons[letter] = b
        self.letters_box.columnconfigure(tuple(range(9)), weight=1, uniform='k')
        self.digits_box = tk.Frame(self.switch, bg=PANEL)
        for i in range(10):
            b = button(self.digits_box, str(i), lambda x=str(i): self.pick_letter(x), size=12, padx=0, pady=3)
            b.grid(row=0, column=i, sticky='ew', padx=1, pady=1)
            self.letter_buttons[str(i)] = b
        self.digits_box.columnconfigure(tuple(range(10)), weight=1, uniform='k')
        self.orders_box = tk.Frame(self.switch, bg=PANEL)
        for i, name in enumerate(GESTURES):
            b = button(self.orders_box, GESTURES[name][0], lambda x=name: self.pick_letter(x), size=10, padx=0, pady=2)
            self.letter_buttons[name] = b
        self.signs_box = tk.Frame(self.switch, bg=PANEL)
        self.active_list = listbox(self.signs_box, 3 if self.small else 4)
        self.active_list.configure(font=(FONT, 12))
        self.active_list.pack(fill='x')
        self.active_list.bind('<<ListboxSelect>>', lambda e: self.preview_active())
        row = tk.Frame(self.signs_box, bg=PANEL)
        row.pack(fill='x', pady=(4, 0))
        for text, command, color in (('＋ Enseñar una seña', self.new_sign, GREEN),
                                     ('Bibliotecas', lambda: self.open_library('bibliotecas'), BLUE)):
            button(row, text, command, color, 11, pady=4).pack(side='left', expand=True, fill='x', padx=1)

        row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=12, pady=(10, 3))
        label(row, 'Mi texto o discurso', 10, ACCENT, True, wrap=False).pack(side='left')
        self.practice_button = button(row, '', self.toggle_practice, GREEN, 10, pady=2)
        self.practice_button.pack(side='right')
        button(row, 'Abrir…', self.open_reference, BLUE, 10, pady=2).pack(side='right', padx=4)
        self.canvas = tk.Text(f, height=1, width=10, bg=BG, fg=FG, insertbackground=FG, font=(FONT, 14),
                              wrap='word', relief='flat', padx=8, pady=6)
        self.canvas.pack(fill='both', expand=True, padx=12)
        self.canvas.tag_configure('hint', foreground=MUTED, font=(FONT, 11))
        self.canvas.tag_configure('done', foreground=OK)
        self.canvas.tag_configure('now', foreground=BG, background='#ffe94a')
        self.canvas.bind('<FocusIn>', lambda e: self._hint(False))
        self.canvas.bind('<FocusOut>', lambda e: self._hint(True))
        self._hint(True)

    def _speed_bar(self, parent):
        if not hasattr(self, 'speed'):
            self.speed = tk.IntVar(value=speed_for_hold(self.engine.letter_hold))
            self.delay = Seconds(self.engine.letter_hold)
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x')
        tk.Label(row, text='Mi velocidad', bg=PANEL, fg=ACCENT, font=(FONT, 10, 'bold')).pack(side='left')
        tk.Label(row, text='s por letra', bg=PANEL, fg=FG, font=(FONT, 10)).pack(side='right')
        number(row, self.delay, *LIMITS['letter_hold'], self.apply_delay).pack(side='right', padx=4)
        tk.Label(row, text='espera', bg=PANEL, fg=FG, font=(FONT, 10)).pack(side='right')
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x', pady=(0, 4))
        tk.Label(row, text='Lento', bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side='left')
        tk.Label(row, text='Rápido', bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side='right')
        scale(row, self.speed, 1, 9, 1, self.apply_speed).pack(fill='x', expand=True, padx=6)

    def apply_speed(self):
        """Una sola barra ajusta todas las esperas."""
        if speed_for_hold(self.engine.letter_hold) != self.speed.get():
            self._set_pace(times_for_speed(self.speed.get()))

    def apply_delay(self):
        """Los segundos escritos a mano pueden ser más que los de la barra."""
        hold = self.delay.seconds(self.engine.letter_hold, *LIMITS['letter_hold'])
        if hold != self.engine.letter_hold:
            self._set_pace(times_for_hold(hold))

    def _set_pace(self, times):
        hold, repeat, pause = times
        self.set_times(hold, repeat if self.engine.letter_repeat else 0., pause)

    def set_times(self, hold, repeat, pause):
        with self.worker.lock:
            self.engine.letter_hold, self.engine.letter_repeat, self.engine.word_pause = hold, repeat, pause
            self.engine.hold = max(round(1.8 * hold, 1), .4)
            self.engine.space_hold = max(round(1.2 * hold, 1), .4)
        self.speed.set(speed_for_hold(hold))
        self._time_variables()
        self._save_settings()

    def _key(self, event, action):
        """Los atajos no actúan mientras se escribe."""
        if event.widget.winfo_class() not in ('Text', 'Entry', 'Spinbox', 'Button'):
            action()

    def _apply_profile(self):
        """Mano con la que escribe la persona y qué hace cada una."""
        self.engine.left_handed = bool(self.profile and self.profile.dominant == 'izquierda')
        roles = self.settings.get('manos')
        if isinstance(roles, list) and len(roles) == 2 and all(x in ROLES for x in roles):
            self.engine.set_roles(*roles)
        else:
            self.engine.set_mode('letras')

    # ---------- manos ----------
    def pick_hand(self, slot):
        """Muestra la tabla de una mano."""
        self.panel = slot
        with self.worker.lock:
            self.engine.target = None
        self._roles = None
        self._show_hands()
        if self.section != 'inicio':
            self.show('inicio')

    def set_role(self, role, slot=None):
        """Elige qué hace una mano. Se recuerda."""
        roles = list(self.engine.roles)
        roles[self.panel if slot is None else slot] = role
        self.set_roles(*roles)

    def swap_hands(self):
        self.panel = 1 - self.panel
        self.set_roles(*self.engine.roles[::-1])

    def set_roles(self, left, right):
        self.stop_practice()
        with self.worker.lock:
            self.engine.target = None
            self.engine.set_roles(left, right)
        self.settings['manos'] = [left, right]
        self._save_settings()
        self._show_hands()

    def _show_hands(self):
        """Refleja qué hace cada mano."""
        state = self.engine.roles, self.panel, self.double
        if state == self._roles:
            return
        self._roles, self._choices = state, None
        for slot, b in enumerate(self.hand_buttons):
            on = slot == self.panel
            b.configure(text=f'{SIDES[slot].capitalize()}: {ROLE_NAMES[self.engine.roles[slot]].lower()}',
                        bg=ACCENT if on else CARD, fg=BG if on else FG)
        role = self.engine.roles[self.panel]
        for name, b in self.role_buttons.items():
            b.configure(bg=GREEN if name == role else CARD)
        boxes = {'letras': self.letters_box, 'numeros': self.digits_box, 'senas': self.signs_box}
        for box in (*boxes.values(), self.orders_box):
            box.pack_forget()
        if role in boxes:
            boxes[role].pack(fill='x')
            self.orders_box.pack(fill='x', pady=(3, 0))
        shown = [x for x in GESTURES if role in GESTURES[x][3]]
        for name in GESTURES:
            self.letter_buttons[name].grid_forget()
        for i in range(len(GESTURES)):
            self.orders_box.columnconfigure(i, weight=int(i < len(shown)))
        self.letter_buttons[SWITCH].configure(text='🤟 ABC' if role == 'numeros' else '🤟 123')
        for i, name in enumerate(shown):
            self.letter_buttons[name].grid(row=0, column=i, sticky='ew', padx=1)
        self._last = ['', '']
        # dos paneles, o uno solo con la explicación al lado
        self.double_button.configure(text='Ver una mano' if self.double else 'Ver las dos manos')
        for slot, pane in enumerate(self.panes):
            pane.grid_forget()
            if self.double or slot == self.panel:
                pane.grid(row=1, column=slot if self.double else 0, sticky='ew')
        self.guide_info.grid_forget()
        self.guide_info.grid(row=2 if self.double else 1, column=0 if self.double else 1,
                             columnspan=2 if self.double else 1, sticky='nsew', padx=4)
        self.pane_row.columnconfigure((0, 1), weight=1, uniform='p')
        self.train_button.pack_forget()
        self.forget_button.pack_forget()

    def toggle_double(self):
        """Las dos manos se leen siempre; esto solo cambia si se ven dos paneles o uno."""
        self.double = not self.double
        self.settings['dos_paneles'] = self.double
        self._save_settings()
        self._show_hands()
        if self.section != 'inicio':
            self.show('inicio')

    def notify(self, text):
        self._note = (text, time.monotonic() + 4 + len(text) / 18)

    # ---------- secciones y modos ----------
    def show(self, key):
        self.cancel_recording()
        self.stop_practice()
        self.section = key
        for name, frame in self.frames.items():
            if name != key:
                frame.pack_forget()
        self.frames[key].pack(fill='both', expand=True)
        self.preview.stop()
        with self.worker.lock:
            self.engine.pace = self.engine.target = None
            self.engine.paused = key != 'inicio'
            self.engine.reset()
        if key == 'biblioteca':
            self.refresh_library()
        elif key == 'asistente':
            self.assistant_step(0)
        self.root.focus_set()

    def _save_settings(self):
        e = self.engine
        self.settings.update({
            'voz': e.voice_mode, 'preguntar': e.ask, 'modelo_corpus': e.use_model,
            'exigente': self.strictness > 1, 'eco': self.worker.eco, 'abecedario': self.alphabet_name,
            **{name: getattr(e, name) for name in LIMITS}})
        try:
            write_json(self.store.base / 'config.json', self.settings)
        except OSError as exc:
            self.notify(f'No se pudo guardar la configuración: {exc}')

    def refresh(self):
        """Letras disponibles y señas que se reconocen ahora."""
        own = self.engine.letters.labels
        known = set(self.engine.alphabet.letters if self.engine.alphabet else ()) | {*own, *GESTURES, *'0123456789'}
        for letter, b in self.letter_buttons.items():
            b.configure(fg=OK if letter in own else FG if letter in known else '#5d7396')
        self._choices, self._drawn = None, [None, None]
        self.active_list.delete(0, 'end')
        for word in self.engine.recognizer.labels:
            hands = '  ·  2 manos' if self.engine.recognizer.uses_two(word) else ''
            self.active_list.insert('end', f'  {word.replace("_", " ")}{hands}')

    # ---------- guía ----------
    def pick_letter(self, letter):
        """Elegir una letra muestra cómo se hace; otra vez, la suelta."""
        guide = self.engine.guide
        if guide:
            if letter == guide.expected:
                self.skip_letter()
            return
        with self.worker.lock:
            self.engine.target = None if self.engine.target == letter else letter

    def preview_active(self):
        if self.active_list.curselection():
            with self.worker.lock:
                self.engine.target = None
            self._render_guide(self.worker.snapshot.view)

    def _current(self):
        """Letra, número, gesto o seña elegida en la guía, o None."""
        if self.engine.target or self.engine.roles[self.panel] != 'senas':
            return self.engine.target
        chosen = self.active_list.curselection()
        return self.engine.recognizer.labels[chosen[0]] if chosen else None

    def _guide_buttons(self):
        name = self._current()
        sign = bool(name) and not self.engine.target
        own = name and (sign or name in self.engine.letters.labels)
        for b, on in ((self.train_button, bool(name)), (self.forget_button, bool(own))):
            if on != bool(b.winfo_manager()):
                b.pack(side='left' if self.double else 'top', anchor='w', padx=(0, 4), pady=(4, 0)) if on else b.pack_forget()
        self.forget_button.configure(text='Eliminar seña' if sign else 'Olvidar mi forma')

    @property
    def hand(self):
        return self.views[self.panel]

    @property
    def guide_title(self):
        return self.titles[self.panel]

    def _picture(self, slot, name, marks=None):
        """Muestra en el panel de una mano cómo se hace una letra, un gesto o una seña."""
        if self._drawn[slot] == (name, marks):
            return
        self._drawn[slot] = name, marks
        view, mirror = self.views[slot], slot == 0
        own = [s.frames for _, s, library in self.store.entries() if s.label == name and not library]
        model = self.engine.model_of(name)
        if name in GESTURES or model is not None:
            view.letter(model, name, mirror, marks)
        elif name in self.photos and self.alphabet_name == 'asl':
            view.picture(self.photos[name])
        elif name in EXHIBIT and not own:            # seña incluida, sin cambios de la persona
            view.letter(None, EXHIBIT[name], mirror)
        elif own or name:
            frames = own or [s.frames for s in self.store.samples() if s.label == name]
            view.play(frames[0]) if frames else view.stop()
        else:
            view.stop()

    def _render_guide(self, view):
        """Cada panel muestra lo que hace su mano; el de la mano elegida, además, enseña."""
        self._guide_buttons()
        wanted = self.engine.wanted
        for name, b in self.letter_buttons.items():
            color = BLUE if name == wanted else CARD
            if b.cget('bg') != color:
                b.configure(bg=color)
        for slot in range(2) if self.double else (self.panel,):
            read, progress = view.reads[slot]
            chosen = wanted or self._current() if slot == self.panel else None
            self._last[slot] = read or self._last[slot]
            name = chosen or self._last[slot].replace(' ', '_')
            self._picture(slot, name, view.marks if chosen and chosen == wanted else None)
            resting = view.tags[slot] == 'descanso' and not chosen
            title = ('💤 Descansa' if resting else GESTURES[name][1] if name in GESTURES else
                     name.replace('_', ' ') or IDLE[self.engine.roles[slot]])
            size = (28 if len(title) < 3 else 15 if len(title) < 13 else 10)
            self.titles[slot].configure(text=title, font=(FONT, size, 'bold'), fg=FG if read or chosen else MUTED)
            self.bars[slot].place(relheight=1, relwidth=progress) if progress else self.bars[slot].place_forget()
            if slot == self.panel:
                self.guide_text.configure(text=self._advice(view, name, read, chosen))

    def _advice(self, view, name, read, chosen):
        """Una o dos líneas sobre la mano elegida."""
        role = self.engine.roles[self.panel]
        if chosen in GESTURES:
            done = read == chosen or (chosen == REST and 'descanso' in view.tags)
            return '¡Así es!' if done else GESTURES[chosen][2]
        if chosen and len(chosen) > 1:
            own = any(s.label == chosen and not library for _, s, library in self.store.entries())
            return 'Así la enseñaste. Imítala.' if own or chosen not in EXHIBIT else HOW[EXHIBIT[chosen]]
        if chosen:
            how = HOW.get(chosen, '') if self.alphabet_name == 'peruano' or chosen.isdigit() else ''
            return '\n'.join(filter(None, (how, view.advice))) or 'Imita la foto'
        if role == 'nada':
            return 'Esta mano no escribe. Elige abajo qué quieres que haga.'
        if name:
            return 'Esto es lo que leo' if read else 'Lo último que leí'
        return ('Haz una seña, o elige una de la lista para verla.' if role == 'senas' else
                f'Haz {"un número" if role == "numeros" else "una letra"}, o pulsa una tecla para aprenderla.')

    # ---------- texto para practicar ----------
    def _hint(self, on):
        """Texto de ayuda del lienzo; nunca cuenta como contenido."""
        shown = bool(self.canvas.tag_ranges('hint'))
        if on and not shown and self._canvas_image is None and not self.canvas.get('1.0', 'end').strip():
            self.canvas.insert('1.0', HINT, 'hint')
        elif not on and shown:
            self.canvas.delete('1.0', 'end')

    def canvas_text(self):
        return '' if self.canvas.tag_ranges('hint') else ' '.join(self.canvas.get('1.0', 'end').split())

    def set_canvas(self, text='', image=None):
        self.canvas.configure(state='normal')
        self.canvas.delete('1.0', 'end')
        self._canvas_image = image
        if image:
            self.canvas.image_create('1.0', image=image)
        else:
            self.canvas.insert('1.0', text)
            self._hint(True)

    def open_reference(self, path=None):
        path = path or filedialog.askopenfilename(
            parent=self.root, title='Texto, discurso o imagen de guía',
            filetypes=[('Texto, Word, PDF o imagen', '*.txt *.docx *.pdf *.png *.jpg *.jpeg *.bmp *.webp')])
        if not path:
            return
        self.stop_practice()
        path = Path(path)
        try:
            if path.suffix.lower() == '.pdf':
                os.startfile(path)
                self.notify('El PDF se abrió en tu visor. Copia el texto y pégalo aquí para practicarlo.')
            elif path.suffix.lower() in IMAGES:
                import cv2
                import numpy as np
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError('No se pudo leer la imagen.')
                self.root.update_idletasks()
                self.set_canvas(image=photo(image, max(self.canvas.winfo_width() - 20, 120),
                                            max(self.canvas.winfo_height() - 16, 100)))
            elif path.suffix.lower() in ('.txt', '.docx'):
                self.set_canvas(read_reference(path))
            else:
                raise ValueError('Usa un archivo de texto, Word, PDF o imagen.')
        except (OSError, ValueError) as exc:
            self.notify(str(exc))

    def toggle_practice(self):
        if self.engine.guide:
            self.stop_practice()
            return
        known = ((self.engine.alphabet.letters if self.engine.alphabet else []) + self.engine.letters.labels
                 + (self.engine.digits.letters if self.engine.digits else []))
        guide = Guide(self.canvas_text(), known)
        if not guide.letters:
            self.notify('Primero escribe en el cuadro el texto que quieres practicar.')
            self.canvas.focus_set()
            return
        self.set_canvas(guide.text)
        self.canvas.configure(state='disabled')
        with self.worker.lock:
            self.engine.message.space()             # lo practicado no se pega a una palabra a medias
            self.engine.target, self.engine.guide = None, guide
            self.engine.reset()
        self.root.focus_set()
        self._practice_button()

    def stop_practice(self):
        if self.engine.guide:
            with self.worker.lock:
                self.engine.guide = None
                self.engine.reset()
            self.canvas.configure(state='normal')
            for tag in ('done', 'now'):
                self.canvas.tag_remove(tag, '1.0', 'end')
            self._practice_button()

    def _practice_button(self):
        self.practice_button.pack(side='right')
        on = bool(self.engine.guide)
        self.practice_button.configure(text='■ Terminar' if on else '▶ Practicar', bg=RED if on else GREEN)
        self._position = None

    def skip_letter(self):
        """Durante la práctica: escribe la letra que toca sin hacerla con la mano."""
        self._say(self._locked(self.engine.skip_guided))

    def _render_practice(self):
        guide = self.engine.guide
        if not guide or guide.position == self._position:
            return
        self._position = at = guide.position
        if guide.expected is None:
            self.stop_practice()
            self.notify('¡Texto completado! Muy bien.')
            return
        self.canvas.tag_remove('now', '1.0', 'end')
        self.canvas.tag_add('done', '1.0', f'1.{at}')
        self.canvas.tag_add('now', f'1.{at}', f'1.{at + 1}')
        self.canvas.see(f'1.{at}')

    # ---------- actualización ----------
    def _poll(self):
        if self._closing:
            return
        snap = self.worker.snapshot
        if snap.number != self._seen:
            self._seen = snap.number
            self._render(snap)
        if self.worker.finished is not None:
            recorder, self.worker.finished = self.worker.finished, None
            self._recording_done(recorder)
        if self.section == 'inicio':
            self._render_practice()
        elif self.section == 'asistente':
            self._render_pace()
        self._render_strip()
        self._sync_message()
        self.root.after(15, self._poll)

    def _render(self, snap):
        view = snap.view
        if snap.frame is not None:
            self.screen.show(snap.frame)
        elif snap.error:
            self.screen.hide()
            self.video.configure(text=snap.error, wraplength=480)
        if snap.recording:
            self.overlay.configure(text=snap.recording + '\n(Esc cancela)')
            self.overlay.place(relx=.5, y=8, anchor='n')
        else:
            self.overlay.place_forget()
        now = time.monotonic()
        if view.emitted:
            self._flash = (SHORT.get(view.emitted, view.emitted), now + .6)
            if view.emitted == self.engine.target:
                self.notify(f'¡Muy bien! Hiciste la {view.emitted}.')
        ring = self.big_ring if self.presenting else self.ring
        shown = SHORT.get(view.label, view.label or '')
        pending = self.engine.pending
        if pending:
            ring.show(f'¿{pending.label.replace("_", " ")}?', color=WARN)
        elif self._flash and now < self._flash[1] and not view.repeat:
            ring.show(self._flash[0], 1., 0, OK)
        else:
            ring.show(shown, view.progress, view.repeat)
        self.status.configure(text=view.status, fg=OK if view.emitted else ACCENT)
        warnings = [self._note[0]] if now < self._note[1] else []
        slow_camera = 0 < snap.fps < 13 and snap.milliseconds < 70       # con poca luz envía menos imágenes
        if snap.dark or slow_camera:
            warnings.append('Poca luz: enciende o acerca una luz para que sea más rápido.')
        if snap.raw is not None and snap.frame is not None:
            h, w = snap.frame.shape[:2]
            warnings.append(distance_hint(isotropic(snap.raw, w / h), self.profile))
        if self.voice.error:
            warnings.append('Voz: ' + self.voice.error)
        text = '\n'.join(filter(None, warnings))
        if text:
            self.notice.configure(text=text, wraplength=max(self.stage.winfo_width() - 40, 200))
            self.notice.place(x=8, rely=1., y=-8, anchor='sw')
        else:
            self.notice.place_forget()
        self._show_hands()
        if self.section == 'inicio':
            self._render_guide(view)
        elif self.section == 'ajustes':
            self.metrics.configure(text=f'Cámara: {snap.fps:.0f} imágenes por segundo · '
                                        f'{snap.milliseconds:.0f} ms por lectura')

    def _options(self):
        """(texto, [(botón, acción, color)]) de la franja según lo que está pasando."""
        e = self.engine
        if e.pending:
            return f'¿Dijiste «{e.pending.label.replace("_", " ")}»?', [('👍 Sí', self.accept, GREEN),
                                                                       ('👎 No', self.discard, RED),
                                                                       *([('No preguntar más', self.stop_asking, CARD)]
                                                                         if e.pending.source == 'propia' else [])]
        if self.section != 'inicio':
            return '', []
        if e.guide:
            return f'Práctica guiada: toca la {e.guide.expected}', [('Saltar letra', self.skip_letter, CARD)]
        if e.message.current:
            words = [] if any(c.isdigit() for c in e.message.current) else suggest(e.message.current, [w.lower() for w in e.recognizer.labels], 3, e.message.options)
            others = e.alternatives[:2]
            return ('¿Era otra?' if others else 'Completar:' if words else '', [
                *((x, lambda x=x: self._locked(e.replace_letter, x), CARD) for x in others),
                *((w.replace('_', ' '), lambda w=w: self.use_suggestion(w), BLUE) for w in words)])
        if e.message.removed and not e.message.words:
            return 'Mensaje borrado', [('↩ Recuperar', lambda: self._locked(e.message.restore), BLUE)]
        return 'Para descansar: gira la palma hacia ti', [('⇄ Cambiar manos', self.swap_hands, CARD)]

    def _render_strip(self):
        e = self.engine
        guide = e.guide
        key = (e.pending, self.section, e.roles, guide and guide.index, e.message.version, e.alternatives)
        if key == self._choices:
            return
        self._choices = key
        text, self.options = self._options()
        self.strip_label.configure(text=text, fg=WARN if e.pending else MUTED)
        for i, b in enumerate(self.choice_buttons):
            b.pack_forget()
            if i < len(self.options):
                b.configure(text=self.options[i][0], bg=self.options[i][2])
                b.pack(side='left', padx=2)

    def choose(self, index):
        if index < len(self.options):
            self.options[index][1]()

    # ---------- mensaje y voz ----------
    def _sync_message(self, force=False):
        message = self.engine.message
        if message.version == self._shown and not force:
            return
        self._shown = message.version
        editing = self.root.focus_get() is self.text
        gap = message.words and not message.open and not editing
        current = self.text.get('1.0', 'end-1c')
        wanted = message.text + (' ' + GAP if gap else '')
        if current != wanted and (not editing or ' '.join(current.split()) != message.text):
            self.text.delete('1.0', 'end')
            self.text.insert('end', message.text)
            if gap:                                 # el espacio se ve: aquí empieza la palabra siguiente
                self.text.insert('end', ' ' + GAP, 'gap')
            self.text.mark_set('insert', 'end')
            self.text.see('end')

    def edit_message(self):
        self._locked(self.engine.message.set_text, self.text.get('1.0', 'end').replace(GAP, ' '))
        self._shown = self.engine.message.version

    def _say(self, text):
        if text:
            self.voice.say(text)

    def _locked(self, action, *args):
        with self.worker.lock:
            return action(*args)

    def add_word(self, word):
        self._say(self._locked(self.engine.add_word, word))

    def use_suggestion(self, word):
        if self._locked(self.engine.message.accept_suggestion, word):
            self._say(word.lower() if self.engine.voice_mode in VOICE_MODES[:2] else None)

    def accept(self):
        self._say(self._locked(self.engine.accept_pending))

    def stop_asking(self):
        self.engine.ask = False
        self.accept()
        self._save_settings()
        self.notify('Ya no preguntaré. Puedes volver a activarlo en Menú → Ajustes.')

    def discard(self):
        self._locked(self.engine.discard_pending)

    def enter(self):
        self.accept() if self.engine.pending else self.speak()

    def escape(self):
        if self.worker.recorder is not None:
            self.cancel_recording()
        elif self.engine.pending:
            self.discard()
        elif self.presenting:
            self.toggle_present()
        elif self.engine.guide:
            self.stop_practice()
        elif self.section != 'inicio':
            self.leave()
        self.root.focus_set()

    def speak(self):
        self._locked(self.engine.message.space)
        self._say(self.engine.message.spoken)

    def space(self):
        self._say(self._locked(self.engine.finish_word))

    def undo(self):
        self._locked(self.engine.message.undo)

    def clear(self):
        with self.worker.lock:
            self.engine.message.clear()
            self.engine.pending = None
            self.engine.confirmer.reset()

    def copy(self):
        """Salida universal: pegar el mensaje en cualquier otra aplicación."""
        self.root.clipboard_clear()
        self.root.clipboard_append(self.engine.message.text)
        self.notify('Mensaje copiado: pégalo con Ctrl+V donde quieras.')

    def change_voice(self):
        mode = self.voice_mode.get()
        self.voice_button.configure(text='🔇 Voz ▾' if mode == 'manual' else '🔊 Voz ▾')
        if mode != self.engine.voice_mode:
            self.engine.voice_mode = mode
            self._save_settings()

    # ---------- presentación ----------
    def toggle_present(self):
        """Pantalla completa: solo cámara, letra y mensaje gigantes."""
        self.presenting = not self.presenting
        if self.presenting:
            if self.section != 'inicio':
                self.leave()
            self._layout = [(w, w.pack_info()) for w in self.left.pack_slaves()]
            self.head.pack_forget()
            self.side.pack_forget()
            for w, _ in self._layout:
                if w not in (self.text, self.stage):
                    w.pack_forget()
            self.text.configure(font=(FONT, 46, 'bold'))
            self.ring.place_forget()
            self.big_ring.place(relx=1., x=-16, y=16, anchor='ne')
            self.exit_hint.place(x=8, y=8)
        else:
            for w, _ in self._layout:
                w.pack_forget()
            for w, info in self._layout:
                w.pack(**info)
            self.side.pack(side='right', fill='y', padx=(12, 0), before=self.left)
            self.head.pack(fill='x', padx=14, pady=(8, 6), before=self.left.master)
            self.text.configure(font=(FONT, 24, 'bold'))
            self.big_ring.place_forget()
            self.exit_hint.place_forget()
            self.ring.place(relx=1., x=-8, y=8, anchor='ne')
        self.root.attributes('-fullscreen', self.presenting)
        self.root.focus_set()

    # ---------- utilidades ----------
    def ask(self, title, question):
        return messagebox.askyesno(title, question, parent=self.root, default='no')

    def window(self, title):
        win = tk.Toplevel(self.root, bg=PANEL, padx=18, pady=14)
        win.title(title)
        win.transient(self.root)
        win.resizable(False, False)
        return win

    def close(self):
        if self._closing:
            return
        self._closing = True
        for view in (*self.views, self.preview):
            view.stop()
        self.worker.stop()
        self.voice.close()
        self.root.destroy()


def run(camera=0, eco=False, data=None):
    try:     # texto nítido en pantallas con escala
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    store = SignStore(data) if data else SignStore()
    try:
        add_included(store, COMMUNITY)
    except (OSError, ValueError) as exc:
        print(f'Aviso: no se añadieron las señas incluidas ({exc})')
    root = tk.Tk()
    app = App(root, camera, eco, store)
    try:
        root.mainloop()
    finally:
        app.worker.stop()
        app.voice.close()
