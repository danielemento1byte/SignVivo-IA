"""Ventana principal: cámara y mensaje compartidos, y cinco secciones (Tkinter)."""
import threading
import tkinter as tk
from tkinter import messagebox

from .asl.classifier import ASLClassifier
from .audio import VoiceSpeaker
from .calibration import distance_hint, estimate_profile, load_profile, save_profile
from .camera import CameraWorker
from .config import MIN_SAMPLES, SAMPLES_PER_SIGN
from .engine import MODEL_FLOOR, VOICE_MODES, Engine
from .gestures import Recognizer, self_test
from .learning import check_sample, conflicts, independent_test, outliers
from .lsp_model import load_optional
from .recorder import Recorder
from .sections import Sections
from .spelling import suggest
from .storage import SignStore, clean_label, read_json, write_json
from .widgets import (ACCENT, BG, BLUE, CARD, FG, FONT, GREEN, MUTED, OK, PANEL, RED, WARN, Bar, button,
                      label, photo)

STRICT = 1.2
STRICT_FLOOR = .75          # modelo del corpus en modo exigente
TEST_TRIES = 3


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
        try:
            self.asl = ASLClassifier()
        except Exception:
            self.asl = None
        self.lsp, lsp_error = (lsp, '') if lsp else load_optional()
        self.strictness = STRICT if self.settings.get('exigente') else 1.
        words, letters = self._recognizers()
        self.engine = Engine(words, self.asl, lsp=self.lsp, letters=letters)
        mode = self.settings.get('voz')
        self.engine.voice_mode = mode if mode in VOICE_MODES else 'palabra'
        self.engine.confirm_always = bool(self.settings.get('confirmar_siempre'))
        self.engine.use_model = bool(self.lsp) and bool(self.settings.get('modelo', False))
        self.engine.model_floor = STRICT_FLOOR if self.strictness > 1 else MODEL_FLOOR
        self._apply_profile()
        self.worker = worker_class(self.engine, self.voice, camera, eco or bool(self.settings.get('eco')))
        self.job = None            # tarea de la grabación en curso
        self.section = 'comunicar'
        self.message = lsp_error   # resultado de tareas, visible en la franja de avisos
        self._seen = -1
        self._shown = -1           # versión del mensaje mostrada en el editor
        self._current = None       # palabra deletreada para la que hay sugerencias
        self.suggestions = []
        self._image = None
        self._flash = None
        self._closing = False
        self._build()
        self.show('deletreo' if self.asl else 'comunicar')
        self._refresh_vocabulary()
        self.worker.start()
        self.root.after(30, self._poll)

    def _recognizers(self):
        return (Recognizer(self.store.samples('palabra'), MIN_SAMPLES, self.strictness),
                Recognizer(self.store.samples('letra'), MIN_SAMPLES, self.strictness))

    # ---------- construcción ----------
    def _build(self):
        r = self.root
        r.title('SeñaViva AI 1.0')
        r.configure(bg=BG)
        scale = r.winfo_fpixels('1i') / 96
        width = min(int(1220 * scale), r.winfo_screenwidth() - 30)
        height = min(int(760 * scale), r.winfo_screenheight() - 80)
        r.geometry(f'{width}x{height}+8+8')
        r.minsize(min(width, int(900 * scale)), min(height, int(620 * scale)))
        r.protocol('WM_DELETE_WINDOW', self.close)

        head = tk.Frame(r, bg=BG)
        head.pack(fill='x', padx=14, pady=(6, 4))
        tk.Label(head, text='SeñaViva AI', font=(FONT, 17, 'bold'), bg=BG, fg=FG).pack(side='left')
        tk.Label(head, text='  señas → texto y voz · funciona sin Internet', font=(FONT, 10), bg=BG,
                 fg=MUTED).pack(side='left', pady=(6, 0))
        button(head, 'Salir', self.close, RED).pack(side='right')
        self.voice_button = button(head, '', self.toggle_voice)
        self.voice_button.pack(side='right', padx=6)

        body = tk.Frame(r, bg=BG)
        body.pack(fill='both', expand=True, padx=14, pady=(0, 8))
        side = tk.Frame(body, bg=PANEL, width=int(400 * scale))
        side.pack(side='right', fill='y', padx=(10, 0))
        side.pack_propagate(False)
        left = tk.Frame(body, bg=BG)
        left.pack(side='left', fill='both', expand=True)

        # mensaje y lectura: se colocan desde abajo para que nunca queden ocultos
        actions = tk.Frame(left, bg=BG)
        actions.pack(side='bottom', fill='x', pady=(4, 0))
        for i, (text, command, color) in enumerate((
                ('▶ Hablar', self.speak, BLUE), ('Terminar frase', self.finish_phrase, CARD),
                ('Espacio', self.space, CARD), ('Borrar letra', self.undo, CARD),
                ('Borrar palabra', self.undo_word, CARD), ('Limpiar', self.clear, CARD))):
            button(actions, text, command, color, padx=3).grid(row=0, column=i, sticky='ew', padx=2)
        actions.columnconfigure(tuple(range(6)), weight=1)
        self.text = tk.Text(left, height=2, bg=PANEL, fg=FG, insertbackground=FG, font=(FONT, 15),
                            wrap='word', relief='flat', padx=8, pady=5, undo=True)
        self.text.pack(side='bottom', fill='x')
        self.text.bind('<KeyRelease>', lambda e: self.edit_message())
        self.text.bind('<Return>', lambda e: (self.enter(), 'break')[1])
        label(left, 'Mensaje (puedes corregirlo escribiendo)', 9, bg=BG, wrap=False
              ).pack(side='bottom', fill='x', pady=(3, 1))

        reading = tk.Frame(left, bg=CARD)
        reading.pack(side='bottom', fill='x', pady=(4, 0))
        top = tk.Frame(reading, bg=CARD)
        top.pack(fill='x', padx=8, pady=(3, 0))
        self.sign = tk.Label(top, text='—', bg=CARD, fg=FG, font=(FONT, 19, 'bold'), anchor='w')
        self.sign.pack(side='left')
        self.discard_button = button(top, '✖ Descartar', self.discard, RED, state='disabled')
        self.discard_button.pack(side='right', padx=(6, 0))
        self.accept_button = button(top, '✔ Confirmar', self.accept, GREEN, state='disabled')
        self.accept_button.pack(side='right')
        self.status = label(reading, '', 10, ACCENT, bg=CARD, wrap=False)
        self.status.pack(fill='x', padx=8)
        bars = tk.Frame(reading, bg=CARD)
        bars.pack(fill='x', padx=8, pady=(0, 5))
        self.similarity_text = tk.Label(bars, text='Coincidencia', bg=CARD, fg=MUTED, font=(FONT, 8),
                                        width=22, anchor='w')
        self.similarity_text.grid(row=0, column=0, sticky='w')
        self.similarity = Bar(bars, ACCENT)
        self.similarity.configure(bg=BG)
        self.similarity.grid(row=0, column=1, sticky='ew')
        tk.Label(bars, text='Mantener la seña', bg=CARD, fg=MUTED, font=(FONT, 8), anchor='w'
                 ).grid(row=1, column=0, sticky='w')
        self.progress = Bar(bars, OK)
        self.progress.configure(bg=BG)
        self.progress.grid(row=1, column=1, sticky='ew')
        bars.columnconfigure(1, weight=1)

        self.metrics = tk.Label(left, text='', font=(FONT, 9), bg=BG, fg=MUTED, anchor='w', width=1)
        self.metrics.pack(side='bottom', fill='x')
        self.notice = tk.Label(left, text='', font=(FONT, 10, 'bold'), bg=BG, fg=WARN, anchor='w',
                               justify='left', height=2, width=1)
        self.notice.pack(side='bottom', fill='x')
        self.stage = tk.Frame(left, bg='black')
        self.stage.pack(fill='both', expand=True)
        self.video = tk.Label(self.stage, bg='black', fg=FG, font=(FONT, 13), text='Iniciando cámara…')
        self.video.place(relx=.5, rely=.5, anchor='center')
        self.overlay = tk.Label(self.stage, bg=CARD, fg=FG, font=(FONT, 14, 'bold'), padx=14, pady=8)

        self._build_sections(side)
        r.bind('<Return>', lambda e: self._key(e, self.enter))
        r.bind('<space>', lambda e: self._key(e, self.space))
        r.bind('<BackSpace>', lambda e: self._key(e, self.undo))
        r.bind('<Escape>', lambda e: self.escape())
        self._labels()

    def _key(self, event, action):
        """Los atajos no actúan mientras se escribe."""
        if event.widget.winfo_class() not in ('Text', 'Entry', 'Spinbox', 'Button'):
            action()

    def _apply_profile(self):
        self.engine.left_handed = bool(self.profile and self.profile.dominant == 'izquierda')

    # ---------- secciones ----------
    def show(self, key):
        self.cancel_recording()
        self.section = key
        for name, frame in self.frames.items():
            frame.pack_forget()
            self.nav[name].configure(bg=BLUE if name == key else CARD)
        self.frames[key].pack(fill='both', expand=True)
        if key != 'biblioteca':
            self.animation.stop()
        with self.worker.lock:
            self.engine.paused = key not in ('comunicar', 'deletreo')
            self.engine.set_mode(self.alphabet.get() if key == 'deletreo' else 'comunicar')
        self._current = None
        if key == 'biblioteca':
            self.refresh_library()
        elif key == 'deletreo':
            self._refresh_vocabulary()

    def change_alphabet(self):
        with self.worker.lock:
            self.engine.set_mode(self.alphabet.get())
        self._refresh_vocabulary()
        self._save_settings()

    def apply_settings(self):
        self.strictness = STRICT if self.strict.get() else 1.
        with self.worker.lock:
            self.engine.voice_mode = self.voice_mode.get()
            self.engine.confirm_always = self.confirm_always.get()
            self.engine.use_model = bool(self.lsp) and self.use_model.get()
            self.engine.recognizer.strictness = self.engine.letters.strictness = self.strictness
            self.engine.model_floor = STRICT_FLOOR if self.strictness > 1 else MODEL_FLOOR
            self.engine.pending = None
        self.worker.eco = self.eco.get()
        self._save_settings()
        self._refresh_vocabulary()

    def _save_settings(self):
        try:
            write_json(self.store.base / 'config.json', {
                'voz': self.engine.voice_mode, 'confirmar_siempre': self.engine.confirm_always,
                'modelo': self.use_model.get(), 'exigente': self.strict.get(), 'eco': self.eco.get(),
                'alfabeto': self.alphabet.get(), 'sonido': self.voice.enabled})
        except OSError as exc:
            self.message = f'No se pudo guardar la configuración: {exc}'

    def _refresh_vocabulary(self):
        words = self.engine.recognizer.labels
        text = (', '.join(w.replace('_', ' ') for w in words)
                if words else 'Todavía ninguna: enseña una o importa un paquete.')
        if len(text) > 150:
            text = text[:147] + '…'
        if self.lsp and self.engine.use_model:
            text += (f'\nSugerencias experimentales: {", ".join(self.lsp.vocabulary)}. Acierta '
                     f'{self.lsp.accuracy:.0%} entre esas señas, pero confunde otros movimientos.')
        self.vocabulary.configure(text=text)
        if self.engine.mode == 'asl':
            info = ('Listo para usar: A–Z del alfabeto estadounidense (no peruano). J y Z '
                    'experimentales.')
        else:
            letters = self.engine.letters.labels
            info = (f'Letras aprendidas: {" ".join(letters)}' if letters else
                    'Aún no has enseñado letras propias (por ejemplo, la Ñ).')
        self.letters_info.configure(text=info)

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
        self._sync_message()
        self.root.after(30, self._poll)

    def _render(self, snap):
        if snap.frame is not None:
            self._image = photo(snap.frame, self.stage.winfo_width(), self.stage.winfo_height())
            self.video.configure(image=self._image, text='')
        elif snap.error:
            self._image = None
            self.video.configure(image='', text=snap.error, wraplength=480)
        view = snap.view
        if snap.recording:
            self.overlay.configure(text=snap.recording + '\n(Esc cancela)')
            self.overlay.place(relx=.5, y=8, anchor='n')
            self.overlay.lift()
        else:
            self.overlay.place_forget()
        if view.emitted:
            self._flash = [view.emitted, 25]
        pending = self.engine.pending
        state = 'normal' if pending else 'disabled'
        self.accept_button.configure(state=state)
        self.discard_button.configure(state=state)
        if pending:
            source = 'modelo' if pending.source == 'modelo' else 'tu seña'
            self.sign.configure(text=f'¿{pending.label.replace("_", " ")}?', fg=WARN)
            self.status.configure(text=f'Sugerencia ({source}, {pending.similarity:.0%}). Enter confirma · '
                                       'Esc descarta')
        else:
            if self._flash and self._flash[1] > 0:
                self.sign.configure(text='✔ ' + self._flash[0], fg=OK)
                self._flash[1] -= 1
            else:
                self.sign.configure(text=view.label or '—', fg=FG)
            self.status.configure(text=view.status)
        level = ('' if not view.similarity else
                 ' · alta' if view.similarity >= .75 else ' · media' if view.similarity >= .5 else ' · baja')
        self.similarity_text.configure(text='Coincidencia' + level)
        self.similarity.set(view.similarity)
        self.progress.set(view.progress)
        warnings = []
        if snap.error:
            warnings.append(snap.error)
        if snap.dark:
            warnings.append('Poca luz: ilumina tus manos.')
        if snap.raw is not None and snap.frame is not None:
            iso = snap.raw.copy()
            h, w = snap.frame.shape[:2]
            iso[..., 0] *= w / h
            hint = distance_hint(iso, self.profile)
            if hint:
                warnings.append(hint)
        if self.voice.error:
            warnings.append('Voz: ' + self.voice.error)
        self.notice.configure(text='  '.join(warnings) or self.message, wraplength=self.stage.winfo_width())
        quality = ('sin manos' if not view.hands else f'{view.hands} mano(s)')
        self.metrics.configure(text=f'Detección: {quality} · {snap.fps:.0f} FPS · '
                                    f'{snap.milliseconds:.0f} ms')

    def _sync_message(self):
        message = self.engine.message
        if message.version != self._shown:
            self._shown = message.version
            if message.text != ' '.join(self.text.get('1.0', 'end').split()):
                self.text.delete('1.0', 'end')
                self.text.insert('end', message.text)
                self.text.mark_set('insert', 'end')
                self.text.see('end')
        top = self.worker.snapshot.view.top if self.engine.mode == 'asl' else ()
        if top:
            self._show_candidates(top)
        current = message.current if self.section == 'deletreo' else ''
        if current != self._current:
            self._current = current
            extra = [w.lower() for w in self.engine.recognizer.labels]
            self.suggestions = suggest(current, extra) if current else []
            for i, b in enumerate(self.suggestion_buttons):
                word = self.suggestions[i] if i < len(self.suggestions) else ''
                b.configure(text=word.replace('_', ' '), state='normal' if word else 'disabled',
                            bg=BLUE if word else CARD)

    def _labels(self):
        self.voice_button.configure(text='🔊 Sonido: sí' if self.voice.enabled else '🔇 Sonido: no')
        p = self.profile
        self.calibration_label.configure(
            text=(f'Calibrado ✔ · mano: {p.dominant} · palma {p.palm_scale:.3f} · '
                  f'{p.valid_frames} cuadros buenos') if p else
            'Sin calibrar (recomendado antes de grabar o probar señas)', fg=OK if p else MUTED)
        self.calibrate_button.configure(text='Recalibrar' if p else 'Calibrar')

    # ---------- mensaje y voz ----------
    def _say(self, text):
        if text and not self.voice.say(text):
            self.message = 'El sonido está desactivado.'

    def _locked(self, action, *args):
        with self.worker.lock:
            return action(*args)

    def edit_message(self):
        self._locked(self.engine.message.set_text, self.text.get('1.0', 'end'))
        self._shown = self.engine.message.version

    def add_word(self, word):
        self._say(self._locked(self.engine.add_word, word))

    def type_letter(self, letter):
        self._locked(self.engine.message.add_letter, letter)

    def _show_candidates(self, top):
        """Tres letras más probables; quedan visibles al bajar la mano para poder corregir."""
        self.candidates = [letter for letter, _ in top]
        for i, b in enumerate(self.candidate_buttons):
            letter, score = top[i]
            b.configure(text=f'{letter} {score:.0%}', state='normal')

    def use_candidate(self, index):
        if index < len(self.candidates):
            current = self.worker.snapshot.view.label
            self._locked(self.engine.choose_letter, self.candidates[index], current)

    def use_suggestion(self, index):
        if index < len(self.suggestions):
            word = self.suggestions[index]
            if self._locked(self.engine.message.accept_suggestion, word):
                self._say(word.lower() if self.engine.voice_mode == 'palabra' else None)

    def accept(self):
        self._say(self._locked(self.engine.accept_pending))

    def discard(self):
        self._locked(self.engine.discard_pending)

    def enter(self):
        if self.engine.pending:
            self.accept()
        else:
            self.speak()

    def escape(self):
        if self.worker.recorder is not None:
            self.cancel_recording()
        else:
            self.discard()

    def speak(self):
        self._locked(self.engine.message.space)
        self._say(self.engine.message.spoken)

    def finish_phrase(self):
        self._say(self._locked(self.engine.finish_phrase))

    def space(self):
        self._say(self._locked(self.engine.finish_word))

    def undo(self):
        self._locked(self.engine.message.undo)

    def undo_word(self):
        self._locked(self.engine.message.undo_word)

    def clear(self):
        with self.worker.lock:
            self.engine.message.clear()
            self.engine.pending = None
            self.engine.confirmer.reset()

    def toggle_voice(self):
        self.voice.enabled = not self.voice.enabled
        self._labels()
        self._save_settings()

    # ---------- grabaciones ----------
    def _record(self, job, kind, repetitions):
        self.job = job
        self.message = ''
        self.worker.start_recording(Recorder(kind, repetitions))
        self.root.focus_set()

    def calibrate(self):
        self._record(('calibrar',), 'calibrar', 1)

    def cancel_recording(self):
        if self.worker.recorder is not None:
            self.worker.cancel_recording()
            self.job = None
            self.message = 'Grabación cancelada; no se guardó nada.'

    def teach_letter(self):
        self.show('ensenar')
        self.teach_category.set('letra')
        self.teach_name.delete(0, 'end')
        self.teach_name.focus_set()

    def start_teaching(self):
        try:
            name = clean_label(self.teach_name.get())
            category, kind = self.teach_category.get(), self.teach_kind.get()
            if category == 'letra' and (len(name) != 1 or not name.isalpha()):
                raise ValueError('Una letra se nombra con un solo carácter (A–Z o Ñ).')
            existing = [s for s in self.store.samples() if s.label == name]
            if existing and existing[0].kind != kind:
                raise ValueError(f'«{name}» ya existe como seña {existing[0].kind}.')
            if existing and self.store.meta(name)['categoria'] != category:
                raise ValueError(f'«{name}» ya existe en la otra categoría.')
            if not self.consent.get():
                raise ValueError('Marca la casilla de autorización.')
            count = min(max(int(self.teach_count.get()), 1), 10)
        except (ValueError, tk.TclError) as exc:
            self.teach_report.configure(text=str(exc), fg=WARN)
            return
        self.teach_report.configure(text=f'Grabando {count} ejemplos. Sigue las instrucciones de la cámara.',
                                    fg=FG)
        self._record(('ensenar', name, kind, category, self.teach_origin.get()), kind, count)

    def start_test(self, text):
        try:
            name = clean_label(text)
        except ValueError as exc:
            self._report(str(exc))
            return
        samples = [s for s in self.store.samples() if s.label == name]
        if len(samples) < MIN_SAMPLES:
            self._report(f'«{name}» necesita al menos {MIN_SAMPLES} ejemplos antes de probarla.')
            return
        self._report('Haz la seña tres veces. Estas capturas no se guardan.')
        self._record(('probar', name, samples[0].kind, self.store.meta(name)['categoria']),
                     samples[0].kind, TEST_TRIES)

    def _report(self, text, color=FG):
        self.message = text
        target = self.library_report if self.section == 'biblioteca' else self.teach_report
        target.configure(text=text, fg=color)

    def _recording_done(self, recorder):
        job, self.job = self.job, None
        if not job:
            return
        if job[0] == 'calibrar':
            try:
                self.profile = estimate_profile(recorder.samples[0])
                save_profile(self.profile_path, self.profile)
                self._apply_profile()
                quality = self.profile.valid_frames / max(len(recorder.samples[0]), 1)
                self.message = f'Calibración lista (manos visibles en {quality:.0%} de los cuadros).'
            except (ValueError, OSError) as exc:
                self.message = str(exc)
            self._labels()
        elif job[0] == 'probar':
            _, name, kind, category = job
            r = independent_test(self.store.samples(category), name, kind, recorder.samples, MIN_SAMPLES,
                                 self.strictness)
            advice = ('Funciona.' if r['aciertos'] >= 2 else
                      'Añade ejemplos de esta persona (Biblioteca → Mis señas → Ampliar).')
            extra = f' Confundida con: {", ".join(r["confundidos"])}.' if r['confundidos'] else ''
            self._report(f'Prueba de «{name}»: {r["aciertos"]}/{r["total"]} reconocidas, '
                         f'{r["rechazados"]} rechazadas.{extra} {advice}', OK if r['aciertos'] >= 2 else WARN)
        else:
            self._save_lesson(recorder, *job[1:])

    def _save_lesson(self, recorder, name, kind, category, origin):
        """Guarda solo los ejemplos buenos y pide repetir los que faltan."""
        problems, good = [], []
        for frames in recorder.samples:
            problem = check_sample(frames, kind)
            if problem:
                problems.append(problem)
            else:
                good.append(frames)
        old = [s.frames for s in self.store.samples() if s.label == name]
        odd = {i - len(old) for i in outliers(old + good, kind) if i >= len(old)}
        if odd:
            problems += ['distinto de los demás'] * len(odd)
            good = [f for i, f in enumerate(good) if i not in odd]
        try:
            for frames in good:
                self.store.add(name, kind, frames, consent=True)
            if good:
                self.store.set_meta(name, category, origin)
        except (ValueError, OSError) as exc:
            self._report(f'No se guardó: {exc}', WARN)
            return
        total = len(old) + len(good)
        missing = max(SAMPLES_PER_SIGN - total, 0)
        text = f'«{name.replace("_", " ")}»: {len(good)} ejemplos guardados (total {total}).'
        if problems:
            text += f' Descartados {len(problems)}: {"; ".join(sorted(set(problems)))}.'
        if missing:
            text += f' Faltan {missing}: pulsa «Grabar ejemplos» otra vez.'
            self.teach_count.set(missing)
        else:
            text += ' Ahora pulsa «Probar» con intentos nuevos.'
            self.teach_count.set(SAMPLES_PER_SIGN)
        self._report(text, WARN if problems or missing else OK)
        self.rebuild(check=name, prefix=text)

    def conflict_text(self, samples, name=None):
        found = conflicts(samples, name)
        if not found:
            return ''
        pairs = '; '.join(f'{a} y {b}' for a, b, _ in found[:4])
        return f'Atención, señas muy parecidas: {pairs}. Hazlas más distintas.'

    def rebuild(self, check=None, prefix=''):
        """Recalcula los reconocedores fuera del hilo de la ventana."""
        result = {}

        def work():
            result['models'] = self._recognizers()
            if check:
                samples = self.store.samples(self.store.meta(check)['categoria'])
                result['test'] = self_test([s for s in samples], MIN_SAMPLES)
                result['conflict'] = self.conflict_text(samples, check)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def wait():
            if self._closing:
                return
            if thread.is_alive():
                self.root.after(100, wait)
                return
            if 'models' not in result:
                self.message = 'No se pudo actualizar el vocabulario.'
                return
            with self.worker.lock:
                self.engine.recognizer, self.engine.letters = result['models']
                self.engine.reset()
            self._refresh_vocabulary()
            self.refresh_library()
            test = result.get('test')
            if test and test['total']:
                text = (f'{prefix} Autoevaluación: {test["correctas"]}/{test["total"]}. '
                        f'{result["conflict"]}')
                self.message = text
                self.teach_report.configure(text=text)

        wait()

    # ---------- utilidades ----------
    def background(self, work, done):
        """Cálculos largos fuera del hilo de la ventana."""
        result = {}

        def run():
            try:
                result['value'] = work()
            except Exception as exc:
                result['value'] = f'No se pudo calcular: {exc}'

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def wait():
            if self._closing:
                return
            if thread.is_alive():
                self.root.after(100, wait)
            else:
                done(result['value'])

        wait()

    def ask(self, title, question):
        return messagebox.askyesno(title, question, parent=self.root, default='no')

    def _window(self, title):
        win = tk.Toplevel(self.root, bg=PANEL, padx=18, pady=14)
        win.title(title)
        win.transient(self.root)
        win.resizable(False, False)
        return win

    def close(self):
        if self._closing:
            return
        self._closing = True
        self.animation.stop()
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
