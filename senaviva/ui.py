"""Ventana principal (Tkinter): a la izquierda cámara y mensaje; a la derecha la guía."""
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox

from .alphabet import load_optional as load_alphabet
from .audio import VoiceSpeaker
from .calibration import distance_hint, load_profile
from .camera import CameraWorker
from .config import MIN_SAMPLES
from .engine import MODEL_FLOOR, VOICE_MODES, Engine, isotropic
from .gestures import Recognizer
from .lsp_model import load_optional
from .practice import SPACE, Guide, read_reference, speed_for_hold, times_for_speed
from .sections import STRICT, STRICT_FLOOR, Sections
from .spelling import LETTERS, suggest
from .storage import SignStore, read_json, write_json
from .widgets import (ACCENT, BG, BLUE, CARD, FG, FONT, GREEN, MUTED, OK, PANEL, RED, WARN, HandView, Ring,
                      button, label, listbox, photo, scale)

GAP = '␣'                   # marca visible del espacio en el mensaje
CHOICES = 7
HINT = 'Escribe o pega aquí un texto para practicarlo, o abre un archivo.'
IMAGES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
LIMITS = {'hold': (.4, 2.), 'letter_hold': (.2, 1.5), 'letter_repeat': (0., 3.), 'word_pause': (.8, 4.)}


class App(Sections):
    def __init__(self, root, camera=0, eco=False, store=None, voice=None, worker_class=CameraWorker,
                 lsp=None):
        self.root = root
        self.store = store or SignStore()
        self.settings = read_json(self.store.base / 'config.json', {})
        self.profile_path = self.store.base / 'perfil.json'
        self.profile = load_profile(self.profile_path)
        self.voice = voice or VoiceSpeaker()
        self.voice.enabled = self.voice.enabled and bool(self.settings.get('sonido', True))
        self.lsp, lsp_error = (lsp, '') if lsp else load_optional()
        self.strictness = STRICT if self.settings.get('exigente') else 1.
        self.photos = {}                     # fotos de referencia (solo alfabeto ASL)
        words, letters = self._recognizers()
        self.engine = Engine(words, lsp=self.lsp, letters=letters, mode='letras')
        self.alphabet_name = ''
        error = self._load_alphabet(self.settings.get('abecedario', 'peruano'))
        mode = self.settings.get('voz')
        self.engine.voice_mode = mode if mode in VOICE_MODES else 'palabra'
        for name, (low, high) in LIMITS.items():
            value = self.settings.get(name)
            if isinstance(value, (int, float)):
                setattr(self.engine, name, float(min(max(value, low), high)))
        self.engine.confirm_always = bool(self.settings.get('confirmar_siempre'))
        self.engine.use_model = bool(self.lsp) and bool(self.settings.get('modelo_corpus', False))
        self.engine.model_floor = STRICT_FLOOR if self.strictness > 1 else MODEL_FLOOR
        self._apply_profile()
        self.worker = worker_class(self.engine, self.voice, camera, eco or bool(self.settings.get('eco')))
        self.job = None                      # grabación en curso
        self.section = 'inicio'
        self.agreed = False                  # consentimiento para guardar letras en esta sesión
        self.presenting = False
        self._note = ('', 0.)
        self._seen = self._shown = -1
        self._choices = None
        self._letter = None                  # última letra mostrada en la guía
        self._image = self._flash = self._canvas_image = None
        self._closing = False
        self._build()
        self.set_mode('letras')
        self.refresh()
        if error or lsp_error:
            self.notify(error or lsp_error)
        self.show('inicio' if self.settings.get('ritmo') else 'asistente')
        self.worker.start()
        self.root.after(30, self._poll)

    def _recognizers(self):
        return (Recognizer(self.store.samples('palabra'), MIN_SAMPLES, self.strictness),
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
        r.geometry(f'{width}x{height}+8+8')
        r.minsize(min(width, int(940 * k)), min(height, int(640 * k)))
        r.protocol('WM_DELETE_WINDOW', self.close)

        head = self.head = tk.Frame(r, bg=BG)
        head.pack(fill='x', padx=14, pady=(8, 6))
        tk.Label(head, text='SeñaViva AI', font=(FONT, 17, 'bold'), bg=BG, fg=FG).pack(side='left', padx=(0, 18))
        self.mode_buttons = {}
        for mode, text in (('letras', 'Letras'), ('senas', 'Señas')):
            b = button(head, text, lambda m=mode: self.change_mode(m), size=13, padx=22)
            b.pack(side='left', padx=2)
            self.mode_buttons[mode] = b
        button(head, '☰ Menú', lambda: self.show('menu'), size=12).pack(side='right')
        self.voice_button = button(head, '', self.toggle_voice, size=12)
        self.voice_button.pack(side='right', padx=6)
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
                ('▶ Hablar', self.speak, GREEN, 3), (f'{GAP} Espacio', self.space, BLUE, 3),
                ('⌫ Borrar', self.undo, CARD, 2), ('Limpiar', self.clear, CARD, 2), ('Copiar', self.copy, CARD, 2))):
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
        self.video.bind('<Button-1>', lambda e: r.focus_set())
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
        self._voice_label()

    def _section_inicio(self, f):
        """Guía al lado de la cámara, texto para practicar y velocidad."""
        speed = tk.Frame(f, bg=PANEL)
        speed.pack(side='bottom', fill='x', padx=12, pady=(4, 10))
        self._speed_bar(speed)
        button(speed, 'Medir mi ritmo', lambda: self.show('asistente'), BLUE, 10, pady=3).pack(fill='x')

        row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=12, pady=(10, 6))
        self.hand = HandView(row, int(168 * self.scale))
        self.hand.pack(side='left')
        info = tk.Frame(row, bg=PANEL)
        info.pack(side='left', fill='both', expand=True, padx=(10, 0))
        self.guide_title = label(info, '', 30, FG, True, wrap=False)
        self.guide_title.pack(fill='x')
        self.guide_text = label(info, '', 11, ACCENT)
        self.guide_text.pack(fill='x')
        self.train_button = button(info, 'Enseñarle mi forma', lambda: self.train_letter(self.engine.target),
                                   GREEN, 10, pady=3)

        self.switch = tk.Frame(f, bg=PANEL)
        self.switch.pack(fill='x', padx=12)
        self.letters_box = tk.Frame(self.switch, bg=PANEL)
        self.letter_buttons = {}
        for i, letter in enumerate(LETTERS):
            b = button(self.letters_box, letter, lambda x=letter: self.pick_letter(x), size=11, padx=0, pady=2)
            b.grid(row=i // 9, column=i % 9, sticky='ew', padx=1, pady=1)
            self.letter_buttons[letter] = b
        self.letters_box.columnconfigure(tuple(range(9)), weight=1, uniform='k')
        self.signs_box = tk.Frame(self.switch, bg=PANEL)
        self.active_list = listbox(self.signs_box, 4)
        self.active_list.configure(font=(FONT, 12))
        self.active_list.pack(fill='x')
        self.active_list.bind('<<ListboxSelect>>', lambda e: self.preview_active())
        button(self.signs_box, '＋ Enseñar una seña', self.new_sign, GREEN, 11).pack(fill='x', pady=(4, 0))

        row = tk.Frame(f, bg=PANEL)
        row.pack(fill='x', padx=12, pady=(10, 3))
        label(row, 'Mi texto o discurso', 10, ACCENT, True, wrap=False).pack(side='left')
        self.practice_button = button(row, '', self.toggle_practice, GREEN, 10, pady=2)
        self.practice_button.pack(side='right')
        button(row, 'Abrir…', self.open_reference, BLUE, 10, pady=2).pack(side='right', padx=4)
        self.canvas = tk.Text(f, height=2, width=10, bg=BG, fg=FG, insertbackground=FG, font=(FONT, 14),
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
            self.speed_text = tk.StringVar()
            self._speed_label()
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x')
        tk.Label(row, text='Mi velocidad', bg=PANEL, fg=ACCENT, font=(FONT, 10, 'bold')).pack(side='left')
        tk.Label(row, textvariable=self.speed_text, bg=PANEL, fg=FG, font=(FONT, 10)).pack(side='right')
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x', pady=(0, 4))
        tk.Label(row, text='Lento', bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side='left')
        tk.Label(row, text='Rápido', bg=PANEL, fg=MUTED, font=(FONT, 10)).pack(side='right')
        scale(row, self.speed, 1, 9, 1, self.apply_speed).pack(fill='x', expand=True, padx=6)

    def _speed_label(self):
        self.speed_text.set(f'espera {self.engine.letter_hold:.1f} s por letra'.replace('.', ','))

    def apply_speed(self):
        """Una sola barra ajusta todas las esperas."""
        hold, repeat, pause = times_for_speed(self.speed.get())
        if speed_for_hold(self.engine.letter_hold) == self.speed.get():
            return
        self.set_times(hold, repeat if self.engine.letter_repeat else 0., pause)

    def set_times(self, hold, repeat, pause):
        with self.worker.lock:
            self.engine.letter_hold, self.engine.letter_repeat, self.engine.word_pause = hold, repeat, pause
            self.engine.hold = min(max(round(1.8 * hold, 1), .4), 2.)
        self.speed.set(speed_for_hold(hold))
        self._speed_label()
        self._time_variables()
        self._save_settings()

    def _key(self, event, action):
        """Los atajos no actúan mientras se escribe."""
        if event.widget.winfo_class() not in ('Text', 'Entry', 'Spinbox', 'Button'):
            action()

    def _apply_profile(self):
        self.engine.left_handed = bool(self.profile and self.profile.dominant == 'izquierda')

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
        self._letter = None
        if key == 'biblioteca':
            self.refresh_library()
        elif key == 'asistente':
            self.assistant_step(0)
        self.root.focus_set()

    def change_mode(self, mode):
        self.set_mode(mode)
        self.show('inicio')

    def set_mode(self, mode):
        self.stop_practice()
        with self.worker.lock:
            self.engine.target = None
            self.engine.set_mode(mode)
        for name, b in self.mode_buttons.items():
            b.configure(bg=ACCENT if name == mode else CARD, fg=BG if name == mode else FG)
        self.letters_box.pack_forget()
        self.signs_box.pack_forget()
        (self.letters_box if mode == 'letras' else self.signs_box).pack(fill='x')
        self.hand.stop()
        self._letter = self._shown = None
        self._practice_button()

    def _save_settings(self):
        e = self.engine
        self.settings.update({
            'voz': e.voice_mode, 'confirmar_siempre': e.confirm_always, 'modelo_corpus': e.use_model,
            'exigente': self.strictness > 1, 'eco': self.worker.eco, 'abecedario': self.alphabet_name,
            'sonido': self.voice.enabled, **{name: getattr(e, name) for name in LIMITS}})
        try:
            write_json(self.store.base / 'config.json', self.settings)
        except OSError as exc:
            self.notify(f'No se pudo guardar la configuración: {exc}')

    def refresh(self):
        """Letras disponibles y señas que se reconocen ahora."""
        own = self.engine.letters.labels
        known = set(self.engine.alphabet.letters if self.engine.alphabet else ()) | set(own)
        for letter, b in self.letter_buttons.items():
            b.configure(fg=OK if letter in own else FG if letter in known else '#5d7396')
        self.active_list.delete(0, 'end')
        for word in self.engine.recognizer.labels:
            self.active_list.insert('end', '  ' + word.replace('_', ' '))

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
        self._letter = None

    def preview_active(self):
        chosen = self.active_list.curselection()
        if chosen:
            name = self.engine.recognizer.labels[chosen[0]]
            sample = next((s for s in self.store.samples() if s.label == name), None)
            if sample:
                self.hand.play(sample.frames)
                self._sign_title(name.replace('_', ' '), 'Así la enseñaste. Imítala.')

    def _sign_title(self, title, text):
        size = 30 if len(title) < 3 else 20 if len(title) < 9 else 14
        self.guide_title.configure(text=title, font=(FONT, size, 'bold'))
        self.guide_text.configure(text=text)

    def _render_guide(self, view):
        if self.engine.mode == 'senas':
            if not self.active_list.curselection():
                self._sign_title('Señas', 'Elige una para verla, o enseña la tuya.')
            self.train_button.pack_forget()
            return
        wanted = self.engine.wanted
        letter = wanted or (view.label if view.label and len(view.label) == 1 else self._letter) or None
        if bool(self.engine.target) != self.train_button.winfo_ismapped():
            self.train_button.pack(anchor='w', pady=(6, 0)) if self.engine.target else self.train_button.pack_forget()
        for name, b in self.letter_buttons.items():
            color = BLUE if name == wanted else CARD
            if b.cget('bg') != color:
                b.configure(bg=color)
        if letter is None:
            self.hand.stop()
            self._sign_title('', 'Muestra una letra y aquí verás cuál leo.\n\nO pulsa una para aprenderla.')
            return
        model = getattr(self.engine.alphabet, 'guides', {}).get(letter)
        if model is not None:
            self.hand.letter(model, letter, self.engine.left_handed, view.marks if wanted else None)
        elif letter != self._letter:
            own = next((s for s in self.store.samples('letra') if s.label == letter), None)
            if letter in self.photos and self.alphabet_name == 'asl':
                self.hand.picture(self.photos[letter])
            elif own:
                self.hand.play(own.frames)
            else:
                self.hand.stop()
        self._letter = letter
        self._sign_title(letter, (view.advice or 'Imita el dibujo con tu mano') if wanted else
                         'Esta es la letra que leo' if view.label == letter else 'Última letra leída')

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
        known = (self.engine.alphabet.letters if self.engine.alphabet else []) + self.engine.letters.labels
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
        if self.engine.mode == 'senas':
            self.practice_button.pack_forget()
        else:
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
        self.root.after(30, self._poll)

    def _render(self, snap):
        view = snap.view
        if snap.frame is not None:
            self._image = photo(snap.frame, self.stage.winfo_width(), self.stage.winfo_height())
            self.video.configure(image=self._image, text='')
        elif snap.error:
            self._image = None
            self.video.configure(image='', text=snap.error, wraplength=480)
        if snap.recording:
            self.overlay.configure(text=snap.recording + '\n(Esc cancela)')
            self.overlay.place(relx=.5, y=8, anchor='n')
        else:
            self.overlay.place_forget()
        now = time.monotonic()
        if view.emitted:
            self._flash = (GAP if view.emitted == SPACE else view.emitted, now + .6)
            if view.emitted == self.engine.target:
                self.notify(f'¡Muy bien! Hiciste la {view.emitted}.')
        ring = self.big_ring if self.presenting else self.ring
        shown = GAP if view.label == SPACE else view.label or ''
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
        if self.section == 'inicio':
            self._render_guide(view)
        elif self.section == 'ajustes':
            self.metrics.configure(text=f'Cámara: {snap.fps:.0f} imágenes por segundo · '
                                        f'{snap.milliseconds:.0f} ms por lectura')

    def _options(self):
        """(texto, [(botón, acción, color)]) de la franja según lo que está pasando."""
        e = self.engine
        if e.pending:
            return f'¿Dijiste «{e.pending.label.replace("_", " ")}»?', [('✔ Sí', self.accept, GREEN),
                                                                       ('✖ No', self.discard, RED)]
        if self.section != 'inicio':
            return '', []
        if e.guide:
            return f'Práctica guiada: toca la {e.guide.expected}', [('Saltar letra', self.skip_letter, CARD)]
        if e.mode == 'letras' and e.message.current:
            words = suggest(e.message.current, [w.lower() for w in e.recognizer.labels], 3, e.message.options)
            others = e.alternatives[:2]
            return ('¿Era otra?' if others else 'Completar:' if words else '', [
                *((x, lambda x=x: self._locked(e.replace_letter, x), CARD) for x in others),
                *((w.replace('_', ' '), lambda w=w: self.use_suggestion(w), BLUE) for w in words)])
        return ('Mano abierta = espacio  ·  deslizar la mano = letra doble' if e.mode == 'letras' else ''), []

    def _render_strip(self):
        e = self.engine
        guide = e.guide
        key = (e.pending, self.section, e.mode, guide and guide.index, e.message.version, e.alternatives)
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
        gap = message.words and not message.open and self.engine.mode == 'letras' and not editing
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

    def _say(self, text, asked=False):
        if text and not self.voice.say(text) and asked:
            self.notify('La voz está apagada: actívala con el botón de arriba.')

    def _locked(self, action, *args):
        with self.worker.lock:
            return action(*args)

    def add_word(self, word):
        self._say(self._locked(self.engine.add_word, word))

    def use_suggestion(self, word):
        if self._locked(self.engine.message.accept_suggestion, word):
            self._say(word.lower() if self.engine.voice_mode == 'palabra' else None)

    def accept(self):
        self._say(self._locked(self.engine.accept_pending))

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
        self._say(self.engine.message.spoken, True)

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

    def toggle_voice(self):
        self.voice.enabled = not self.voice.enabled
        self._voice_label()
        self._save_settings()

    def _voice_label(self):
        self.voice_button.configure(text='🔊 Voz' if self.voice.enabled else '🔇 Sin voz')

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
        self.hand.stop()
        self.preview.stop()
        self.worker.stop()
        self.voice.close()
        self.root.destroy()


def run(camera=0, eco=False, data=None):
    try:     # texto nítido en pantallas con escala
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    app = App(root, camera, eco, SignStore(data) if data else None)
    try:
        root.mainloop()
    finally:
        app.worker.stop()
        app.voice.close()
