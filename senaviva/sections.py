"""Paneles secundarios: menú, asistente inicial, enseñar señas, biblioteca y ajustes."""
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import webbrowser

from .calibration import estimate_profile, save_profile
from .config import MIN_SAMPLES, ROOT, SAMPLES_PER_SIGN
from .engine import MODEL_FLOOR, VOICE_MODES
from .gestures import self_test
from .learning import check_sample, conflicts, independent_test, outliers
from .packages import PackageError, duplicates, export_package, import_package, read_package
from .practice import PaceMeter, speed_for_hold
from .recorder import Recorder
from .storage import ORIGINS, clean_label
from .widgets import (ACCENT, BLUE, CARD, FG, FONT, GREEN, MUTED, OK, PANEL, RED, WARN, HandView, button, check,
                      entry, label, listbox, radio, slider)

PANELS = (('inicio', ''), ('menu', 'Menú'), ('asistente', 'Ajustar a ti'), ('ensenar', 'Enseñar una seña'),
          ('biblioteca', 'Biblioteca'), ('ajustes', 'Ajustes'))
TABS = (('mias', 'Mis señas'), ('cotidianas', 'Cotidianas'), ('paquetes', 'Paquetes'))
OFFICIAL_GUIDE = 'https://repositorio.minedu.gob.pe/handle/20.500.12799/5545'
PACE_WORD = 'HOLA'
TEST_TRIES = 3
STRICT, STRICT_FLOOR = 1.2, .75

# expresiones cotidianas sugeridas: nombres para enseñar o importar, no traen la seña
DAILY = {
    'Saludos': ['Hola', 'Adiós', 'Buenos días', 'Buenas tardes', 'Buenas noches'],
    'Cortesía': ['Gracias', 'Por favor', 'Disculpa'],
    'Necesidades': ['Agua', 'Comida', 'Baño', 'Ayuda', 'Descansar'],
    'Respuestas': ['Sí', 'No', 'Bien', 'Mal'],
    'Personas y lugares': ['Familia', 'Amigo', 'Casa', 'Universidad', 'Hospital'],
    'Acciones': ['Querer', 'Necesitar', 'Comer', 'Beber', 'Caminar', 'Entender'],
}
CATEGORY_SHORT = {'letra': 'letra · ', 'referencia': 'solo consulta · ', 'palabra': ''}
ORIGIN_SHORT = {'verificada': 'LSP revisada', 'lsp': 'LSP sin revisar', 'personalizada': 'personalizada'}
LICENSES = ('Solo uso personal y no comercial', 'CC BY 4.0', 'CC BY-SA 4.0', 'CC0 1.0')
COMMUNITY = ROOT / 'bibliotecas'


class Sections:
    """Mezcla para App: construye y gestiona los paneles de la derecha."""

    def _build_sections(self, host):
        self.frames = {}
        for key, title in PANELS:
            f = self.frames[key] = tk.Frame(host, bg=PANEL)
            if title:
                row = tk.Frame(f, bg=PANEL)
                row.pack(fill='x', padx=12, pady=10)
                button(row, '← Volver', self.leave, BLUE).pack(side='left')
                label(row, title, 14, FG, True, wrap=False).pack(side='left', padx=12)
            getattr(self, f'_section_{key}')(f)

    def _put(self, widget, **kw):
        widget.pack(fill='x', padx=12, **kw)
        return widget

    def leave(self):
        """Vuelve a la pantalla principal; el asistente no insiste si se salta."""
        if self.section == 'asistente':
            self.settings['ritmo'] = True
            self._save_settings()
        self.show('inicio')

    # ---------- menú ----------
    def _section_menu(self, f):
        for text, command, color in (
                ('＋  Enseñar una seña', self.new_sign, GREEN),
                ('Mis señas y biblioteca', lambda: self.show('biblioteca'), CARD),
                ('Ajustar a mi mano y mi ritmo', lambda: self.show('asistente'), CARD),
                ('Ajustes', lambda: self.show('ajustes'), CARD),
                ('Manual de uso', self.open_manual, CARD),
                ('Guía oficial de LSP (Minedu, Internet)', lambda: webbrowser.open(OFFICIAL_GUIDE), CARD),
                ('Salir', self.close, RED)):
            self._put(button(f, text, command, color, 13, anchor='w', padx=16, pady=9), pady=4)

    def open_manual(self):
        webbrowser.open((ROOT / 'docs' / 'manual.html').as_uri())

    # ---------- asistente inicial ----------
    def _section_asistente(self, f):
        self.step_title = self._put(label(f, '', 16, ACCENT, True), pady=(4, 6))
        self.step_text = self._put(label(f, '', 13, FG), pady=(0, 10))
        self.step_word = tk.Frame(f, bg=PANEL)
        self.step_hands = []
        for i, letter in enumerate(PACE_WORD):
            view = HandView(self.step_word, int(140 * self.scale))
            view.grid(row=i // 2 * 2, column=i % 2, padx=4)
            label(self.step_word, letter, 16, FG, True, wrap=False, anchor='center'
                  ).grid(row=i // 2 * 2 + 1, column=i % 2, sticky='ew')
            self.step_hands.append(view)
        self.step_word.columnconfigure((0, 1), weight=1)
        self.step_speed = tk.Frame(f, bg=PANEL)
        self._speed_bar(self.step_speed)
        self.step_button = button(f, '', lambda: self.step_action(), GREEN, 14, pady=9)
        self.step_skip = button(f, 'Saltar', self.leave, CARD, 11)
        self.step_skip.pack(side='bottom', fill='x', padx=12, pady=(4, 12))
        self.step = 0

    def assistant_step(self, step):
        """0: medir la mano · 1: deletrear a su ritmo · 2: resultado."""
        self.step = step
        alphabet = self.engine.alphabet
        if step == 1 and not alphabet:
            step = self.step = 2
        self.step_word.pack_forget()
        self.step_speed.pack_forget()
        title, text, action, self.step_action = (
            ('1 de 2 · Tu mano', 'Ponte frente a la cámara con buena luz y levanta la mano abierta, a la altura '
             'del hombro. Tarda 5 segundos.', 'Empezar', self.calibrate),
            ('2 de 2 · Tu ritmo', 'Deletrea HOLA como te salga natural, siguiendo los dibujos. Al terminar, baja '
             'la mano.', '', None),
            ('¡Listo!', 'Guardé tu ritmo. Si quieres ir más lento o más rápido, mueve la barra: también está en '
             'la pantalla principal.', 'Empezar a usar SeñaViva', self.leave))[step]
        self.step_title.configure(text=title)
        self.step_text.configure(text=text)
        self.step_button.configure(text=action, state='normal')
        self.step_button.pack_forget()
        if action:
            self.step_button.pack(side='bottom', fill='x', padx=12)
        self.step_skip.configure(state='disabled' if step == 2 else 'normal')
        with self.worker.lock:
            self.engine.pace = PaceMeter() if step == 1 else None
            self.engine.paused = step != 1
            if step == 1:
                self.engine.set_mode('letras')
        if step == 1:
            self.set_mode('letras')
            guides = getattr(alphabet, 'guides', {})
            for view, letter in zip(self.step_hands, PACE_WORD):
                if letter in guides:
                    view.letter(guides[letter], letter, self.engine.left_handed)
                elif letter in self.photos:
                    view.picture(self.photos[letter])
            self.step_word.pack(fill='x', padx=12)
        elif step == 2:
            self.step_speed.pack(fill='x', padx=12)

    def _render_pace(self):
        pace = self.engine.pace
        if pace and pace.done:
            hold, repeat, pause = pace.times()
            self.assistant_step(2)
            self.set_times(hold, repeat, pause)
        elif pace and self.step == 1:
            n = len(pace.runs)
            text = f'Letras leídas: {n}. Baja la mano al terminar.' if n else 'Esperando la primera letra…'
            if self.step_title.cget('text') != text:
                self.step_title.configure(text=text)

    def calibrate(self):
        self.step_button.configure(state='disabled')
        self._record(('calibrar',), 'calibrar', 1)

    def _calibrated(self, recorder):
        try:
            self.profile = estimate_profile(recorder.samples[0])
            save_profile(self.profile_path, self.profile)
        except (ValueError, OSError) as exc:
            self.step_text.configure(text=f'{exc} Inténtalo otra vez.')
            self.step_button.configure(state='normal')
            return
        self._apply_profile()
        self.assistant_step(1)

    # ---------- enseñar ----------
    def _section_ensenar(self, f):
        self._put(label(f, '¿Qué significa? (palabra, frase corta o una letra)', 11, FG), pady=(0, 2))
        self.teach_name = self._put(entry(f), ipady=5)
        self._put(label(f, '¿Cómo es la seña?', 11, FG), pady=(10, 0))
        self.teach_kind = tk.StringVar(value='fija')
        for value, text in (('fija', 'Quieta (una postura)'), ('movimiento', 'Con movimiento')):
            self._put(radio(f, text, self.teach_kind, value))
        self._put(label(f, '¿De dónde viene?', 11, FG), pady=(10, 0))
        self.teach_origin = tk.StringVar(value='personalizada')
        for value in ('personalizada', 'lsp', 'verificada'):
            self._put(radio(f, ORIGINS[value], self.teach_origin, value))
        self.teach_count = tk.IntVar(value=SAMPLES_PER_SIGN)
        self.consent = tk.BooleanVar(value=False)
        self._put(check(f, 'La persona grabada autoriza guardar aquí los puntos de sus manos (no video).',
                        self.consent), pady=(10, 0))
        self._put(button(f, '● Grabar', self.start_teaching, GREEN, 14, pady=8), pady=(10, 4))
        self._put(button(f, 'Probar si la reconoce', lambda: self.start_test(self.teach_name.get()), BLUE, 11))
        self.teach_report = self._put(label(f, '', 11, FG), pady=8)

    def new_sign(self, name='', kind='fija', origin='personalizada', count=SAMPLES_PER_SIGN):
        """Abre «Enseñar» con los datos de una seña (o en blanco)."""
        self.show('ensenar')
        self.teach_name.delete(0, 'end')
        self.teach_name.insert(0, name)
        self.teach_kind.set(kind)
        self.teach_origin.set(origin)
        self.teach_count.set(count)
        self.teach_report.configure(text=f'Se graban {count} ejemplos seguidos. Varía un poco la distancia y el '
                                         'ángulo.', fg=MUTED)
        self.teach_name.focus_set()

    def train_letter(self, letter):
        """Un clic: cinco ejemplos que mejoran la lectura de esa letra para esta persona."""
        if not letter or not (self.agreed or self.ask(
                'Enseñar una letra', 'La app guardará en este equipo los puntos de tu mano (no video) para '
                'reconocerte mejor. ¿Lo autorizas?')):
            return
        self.agreed = True
        existing = next((s.kind for s in self.store.samples() if s.label == letter), None)
        kind = existing or ('movimiento' if letter in 'JÑZ' else 'fija')
        self._record(('ensenar', letter, kind, 'letra', 'personalizada'), kind, SAMPLES_PER_SIGN)

    def start_teaching(self):
        try:
            name, kind = clean_label(self.teach_name.get()), self.teach_kind.get()
            category = 'letra' if len(name) == 1 and name.isalpha() else 'palabra'
            existing = next((s for s in self.store.samples() if s.label == name), None)
            if existing and existing.kind != kind:
                raise ValueError(f'«{name}» ya existe como seña {existing.kind}.')
            if not self.consent.get():
                raise ValueError('Marca la casilla de autorización.')
        except ValueError as exc:
            self.teach_report.configure(text=str(exc), fg=WARN)
            return
        self.teach_report.configure(text='Sigue las instrucciones que aparecen sobre la cámara.', fg=FG)
        self._record(('ensenar', name, kind, category, self.teach_origin.get()), kind, self.teach_count.get())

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

    # ---------- grabaciones ----------
    def _record(self, job, kind, repetitions):
        self.job = job
        self.notify('')
        self.worker.start_recording(Recorder(kind, repetitions))
        self.root.focus_set()

    def cancel_recording(self):
        if self.worker.recorder is not None:
            self.worker.cancel_recording()
            self.job = None
            self.step_button.configure(state='normal')
            self.notify('Grabación cancelada; no se guardó nada.')

    def _report(self, text, color=FG):
        if self.section not in ('biblioteca', 'ensenar'):
            self.notify(text)
        (self.library_report if self.section == 'biblioteca' else self.teach_report).configure(text=text, fg=color)

    def _recording_done(self, recorder):
        job, self.job = self.job, None
        if not job:
            return
        if job[0] == 'calibrar':
            self._calibrated(recorder)
        elif job[0] == 'probar':
            _, name, kind, category = job
            r = independent_test(self.store.samples(category), name, kind, recorder.samples, MIN_SAMPLES,
                                 self.strictness)
            advice = ('Funciona.' if r['aciertos'] >= 2 else
                      'Añade ejemplos de esta persona (Menú → Biblioteca → Ampliar).')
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
            text += f' Faltan {missing}: pulsa «Grabar» otra vez.'
            self.teach_count.set(missing)
        else:
            text += ' Ya puedes usarla.'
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
                self.notify('No se pudo actualizar el vocabulario.')
                return
            with self.worker.lock:
                self.engine.recognizer, self.engine.letters = result['models']
                self.engine.reset()
            self.refresh()
            self.refresh_library()
            test = result.get('test')
            if test and test['total']:
                self._report(f'{prefix} Autoevaluación: {test["correctas"]}/{test["total"]}. '
                             f'{result["conflict"]}')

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

    # ---------- biblioteca ----------
    def _section_biblioteca(self, f):
        row = self._put(tk.Frame(f, bg=PANEL), pady=(0, 6))
        self.library_tab = tk.StringVar(value=TABS[0][0])
        for key, title in TABS:
            tk.Radiobutton(row, text=title, value=key, variable=self.library_tab, indicatoron=False,
                           command=lambda: self.show_tab(self.library_tab.get()), bg=CARD, fg=FG,
                           selectcolor=BLUE, activebackground=ACCENT, relief='flat', bd=0, pady=5,
                           font=(FONT, 11, 'bold')).pack(side='left', expand=True, fill='x', padx=1)
        bottom = tk.Frame(f, bg=PANEL)           # vista previa y mensajes, comunes a las pestañas
        bottom.pack(side='bottom', fill='x', padx=12, pady=(0, 8))
        self.preview = HandView(bottom, int(130 * self.scale))
        self.preview.pack()
        self.preview_info = label(bottom, '', 9, MUTED)
        self.preview_info.pack(fill='x')
        self.library_report = label(bottom, '', 10, FG)
        self.library_report.pack(fill='x')
        self.tabs = {}
        for key, _ in TABS:
            self.tabs[key] = tk.Frame(f, bg=PANEL)
            getattr(self, f'_tab_{key}')(self.tabs[key])
        self.show_tab(TABS[0][0])

    def _tab_paquetes(self, f):
        self._put(label(f, 'Incluido: alfabeto manual peruano (siempre disponible en «Letras»).', 10), pady=4)
        self._put(label(f, 'Para instalar (carpeta «bibliotecas»)', 10, ACCENT, True), pady=(6, 2))
        self.community_list = self._put(listbox(f, 3))
        row = self._put(tk.Frame(f, bg=PANEL), pady=3)
        for text, command in (('Instalar el elegido', self.install_community),
                              ('Importar archivo…', self.import_dialog)):
            button(row, text, command, BLUE).pack(side='left', expand=True, fill='x', padx=2)
        self._put(label(f, 'Ya instalados', 10, ACCENT, True), pady=(6, 2))
        self.library_list = self._put(listbox(f, 3))
        self._put(button(f, 'Quitar el elegido', self.delete_library, RED), pady=3)

    def _tab_cotidianas(self, f):
        self.daily_group = tk.StringVar(value='Saludos')
        menu = tk.OptionMenu(f, self.daily_group, *DAILY, command=lambda _: self.refresh_daily())
        menu.configure(bg=CARD, fg=FG, activebackground=ACCENT, relief='flat', highlightthickness=0,
                       font=(FONT, 10))
        self._put(menu)
        self.daily_summary = self._put(label(f, '', 9))
        self.daily_list = self._put(listbox(f, 7))
        self.daily_list.bind('<<ListboxSelect>>', lambda e: self.preview_daily())
        row = self._put(tk.Frame(f, bg=PANEL), pady=3)
        for text, command, color in (('Enseñar', self.daily_teach, GREEN),
                                     ('Escribir en el mensaje', self.daily_write, CARD)):
            button(row, text, command, color).pack(side='left', expand=True, fill='x', padx=2)
        self._put(label(f, 'Estas expresiones no traen la seña: enséñala o importa un paquete.', 9), pady=2)

    def _tab_mias(self, f):
        self.sign_list = self._put(listbox(f, 6, selectmode='extended'))
        self.sign_list.bind('<<ListboxSelect>>', lambda e: self.preview_selected())
        grid = self._put(tk.Frame(f, bg=PANEL), pady=4)
        for i, (text, command, color) in enumerate((
                ('Probar', self.check_selected, GREEN), ('Ampliar', self.extend_selected, CARD),
                ('Renombrar', self.rename_selected, CARD), ('Eliminar', self.delete_selected, RED),
                ('Exportar…', self.export_dialog, BLUE), ('Revisar todas', self.evaluate, CARD))):
            button(grid, text, command, color, pady=4).grid(row=i // 3, column=i % 3, sticky='ew', padx=2, pady=2)
        grid.columnconfigure((0, 1, 2), weight=1, uniform='g')

    def show_tab(self, key):
        self.library_tab.set(key)
        for frame in self.tabs.values():
            frame.pack_forget()
        self.tabs[key].pack(fill='both', expand=True)
        self.preview.stop()
        self.preview_info.configure(text='')
        self.library_report.configure(text='')

    def open_library(self, tab):
        self.show('biblioteca')
        self.show_tab(tab)

    def preview_sign(self, name):
        samples = [s for s in self.store.samples() if s.label == name]
        if samples:
            self.preview.play(samples[0].frames)
            self.preview_info.configure(text=f'{name.replace("_", " ")} · '
                                             f'{ORIGINS[self.store.meta(name)["origen"]]} · '
                                             f'{samples[0].kind} · {len(samples)} ejemplos')
        else:
            self.preview.stop()
            self.preview_info.configure(text=f'«{name.replace("_", " ")}» todavía no tiene seña guardada.')

    def preview_selected(self):
        chosen = self.selected_signs()
        if chosen:
            self.preview_sign(chosen[-1][0])

    # cotidianas
    def refresh_daily(self):
        counts = {name: n for (name, _), n in self.store.summary().items()}
        words = DAILY[self.daily_group.get()]
        self.daily_list.delete(0, 'end')
        for word in words:
            n = counts.get(clean_label(word), 0)
            state = '✔ lista' if n >= MIN_SAMPLES else f'faltan {MIN_SAMPLES - n}' if n else 'por enseñar'
            self.daily_list.insert('end', f'{word}  ·  {state}')
        ready = len(self.taught_daily())
        self.daily_summary.configure(text=f'Listas: {ready} de {sum(map(len, DAILY.values()))}')

    def taught_daily(self):
        counts = {name: n for (name, _), n in self.store.summary().items()}
        names = [clean_label(w) for words in DAILY.values() for w in words]
        return [n for n in names if counts.get(n, 0) >= MIN_SAMPLES]

    def daily_word(self):
        chosen = self.daily_list.curselection()
        if not chosen:
            self.library_report.configure(text='Primero elige una expresión de la lista.')
            return None
        return DAILY[self.daily_group.get()][chosen[0]]

    def preview_daily(self):
        word = self.daily_word()
        if word:
            self.library_report.configure(text='')
            self.preview_sign(clean_label(word))

    def daily_teach(self):
        word = self.daily_word()
        if word:
            name = clean_label(word)
            existing = next((s.kind for s in self.store.samples() if s.label == name), 'fija')
            self.new_sign(word, existing, self.store.meta(name)['origen'])

    def daily_write(self):
        word = self.daily_word()
        if word:
            self.add_word(word)
            self.library_report.configure(text=f'«{word}» añadida al mensaje.')

    # paquetes de la carpeta compartida
    def refresh_community(self):
        self.community_paths = sorted(COMMUNITY.glob('*.svp'))
        self.community_list.delete(0, 'end')
        for path in self.community_paths:
            self.community_list.insert('end', path.stem.replace('_', ' '))
        if not self.community_paths:
            self.community_list.insert('end', 'Aún no hay paquetes. Añade archivos .svp a la carpeta.')

    def install_community(self):
        chosen = self.community_list.curselection()
        if not chosen or chosen[0] >= len(self.community_paths):
            self.library_report.configure(text='Elige un paquete de la lista.')
            return
        self.confirm_import(self.community_paths[chosen[0]])

    def refresh_library(self):
        summary = self.store.summary()
        self.sign_keys = sorted(summary)
        self.sign_list.delete(0, 'end')
        for name, kind in self.sign_keys:
            n = summary[(name, kind)]
            info = self.store.meta(name)
            state = f'{n} ej.' if n >= MIN_SAMPLES else f'faltan {MIN_SAMPLES - n}'
            self.sign_list.insert('end', f'{name.replace("_", " ")} · '
                                         f'{CATEGORY_SHORT[info["categoria"]]}{kind} · '
                                         f'{ORIGIN_SHORT[info["origen"]]} · {state}')
        self.library_ids = []
        self.library_list.delete(0, 'end')
        for ident, info in self.store.libraries().items():
            self.library_ids.append(ident)
            self.library_list.insert('end', f'{info.get("nombre", "?")} · '
                                            f'{info.get("verificacion", "?")} · {info.get("licencia", "")}')
        self.refresh_daily()
        self.refresh_community()

    def selected_signs(self):
        return [self.sign_keys[i] for i in self.sign_list.curselection()]

    def _need_selection(self):
        chosen = self.selected_signs()
        if not chosen:
            self.library_report.configure(text='Primero elige una seña de la lista.')
        return chosen

    def check_selected(self):
        chosen = self._need_selection()
        if chosen:
            self.start_test(chosen[0][0])

    def extend_selected(self):
        chosen = self._need_selection()
        if chosen:
            name, kind = chosen[0]
            self.new_sign(name.replace('_', ' '), kind, self.store.meta(name)['origen'], 2)

    def rename_selected(self):
        chosen = self._need_selection()
        if not chosen:
            return
        old = chosen[0][0]
        win = self.window('Renombrar')
        label(win, f'Nuevo nombre para «{old.replace("_", " ")}»', 10, FG, wrap=False).pack(anchor='w')
        name = entry(win, width=28)
        name.insert(0, old.replace('_', ' '))
        name.pack(fill='x', pady=6)

        def apply():
            try:
                if self.store.meta(old)['categoria'] == 'letra' and len(clean_label(name.get())) != 1:
                    raise ValueError('Una letra se nombra con un solo carácter.')
                self.store.rename(old, name.get())
            except (ValueError, OSError) as exc:
                messagebox.showwarning('Renombrar', str(exc), parent=win)
                return
            win.destroy()
            self.rebuild()

        button(win, 'Guardar', apply, GREEN).pack(fill='x')

    def delete_selected(self):
        chosen = self._need_selection()
        names = sorted({c[0] for c in chosen})
        if names and self.ask('Eliminar señas', f'¿Borrar todos los ejemplos de {", ".join(names)}?'):
            for name in names:
                self.store.delete_sign(name)
            self.rebuild()

    def evaluate(self):
        """Autoevaluación y señas demasiado parecidas."""
        def work():
            r = self_test(self.store.samples(), MIN_SAMPLES)
            if not r['total']:
                return f'Se necesitan al menos {MIN_SAMPLES} ejemplos por seña.'
            alike = ' '.join(filter(None, (self.conflict_text(self.store.samples(c)) for c in ('palabra', 'letra'))))
            return (f'{r["correctas"]}/{r["total"]} ejemplos reconocidos, {r["rechazadas"]} rechazados y '
                    f'{r["erradas"]} confundidos. Mide solo tus ejemplos. {alike}')

        self.library_report.configure(text='Revisando…')
        self.background(work, lambda text: self.library_report.configure(text=text))

    def export_to(self, path, labels, license_text, consent):
        manifest = export_package(self.store, path, labels, name=str(path).replace('\\', '/')
                                  .rsplit('/', 1)[-1].rsplit('.', 1)[0], license_text=license_text,
                                  consent=consent)
        self.library_report.configure(text=f'Exportadas {len(manifest["senas"])} señas '
                                           f'(estado: {manifest["verificacion"]}).')
        return manifest

    def export_dialog(self):
        """Exporta las señas elegidas o, si no hay ninguna elegida, todas."""
        labels = [c[0] for c in self.selected_signs()] or None
        if not self.store.samples():
            self.library_report.configure(text='Todavía no hay señas que exportar.')
            return
        win = self.window('Exportar paquete')
        label(win, 'Licencia con la que compartes estos ejemplos', 10, FG, wrap=False).pack(anchor='w')
        chosen_license = tk.StringVar(value=LICENSES[0])
        for text in LICENSES:
            radio(win, text, chosen_license, text).pack(anchor='w')
        agree = tk.BooleanVar(value=False)
        tk.Checkbutton(win, variable=agree, bg=PANEL, fg=FG, selectcolor=CARD, activebackground=PANEL,
                       font=(FONT, 10), justify='left', wraplength=420,
                       text='Las personas grabadas autorizan compartir los puntos de sus manos. Esos '
                            'puntos describen sus movimientos.').pack(anchor='w', pady=8)

        def save():
            if not agree.get():
                messagebox.showwarning('Exportar', 'Marca la autorización.', parent=win)
                return
            path = filedialog.asksaveasfilename(parent=win, defaultextension='.svp',
                                                initialfile='Mis_Senas.svp',
                                                filetypes=[('Paquete SeñaViva', '*.svp')])
            if path:
                try:
                    self.export_to(path, labels, chosen_license.get(), True)
                except (PackageError, OSError) as exc:
                    messagebox.showerror('Exportar', str(exc), parent=win)
                    return
                win.destroy()

        button(win, 'Guardar paquete…', save, GREEN).pack(fill='x')

    def import_from(self, path, policy):
        report = import_package(self.store, path, policy, consent=True)
        self.library_report.configure(text=(
            f'«{report["nombre"]}»: {len(report["importadas"])} señas, {report["ejemplos"]} ejemplos. '
            f'Omitidas: {len(report["omitidas"])}. Elige una y pulsa «Probar» para ver si funciona '
            'contigo.'))
        self.rebuild()
        return report

    def import_dialog(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[('Paquete SeñaViva', '*.svp')])
        if path:
            self.confirm_import(path)

    def confirm_import(self, path):
        try:
            manifest, signs = read_package(path)
        except (PackageError, OSError) as exc:
            messagebox.showerror('Paquete rechazado', str(exc), parent=self.root)
            return
        repeated = duplicates(self.store, signs)
        win = self.window('Importar paquete')
        info = (f'{manifest["nombre"]}\n{len(signs)} señas · estado: {manifest["verificacion"]}\n'
                f'Licencia: {manifest["licencia"]}\nProcedencia: {manifest["procedencia"]}\n'
                'Que alguien lo publique no demuestra que las señas sean LSP correcta.')
        tk.Label(win, text=info, bg=PANEL, fg=FG, font=(FONT, 10), justify='left', wraplength=440
                 ).pack(anchor='w')
        policy = tk.StringVar(value='omitir')
        if repeated:
            label(win, 'Ya existen: ' + ', '.join(repeated[:8]), 10, ACCENT, wrap=False).pack(anchor='w')
            for value, text in (('omitir', 'Conservar las mías'), ('combinar', 'Sumar ejemplos'),
                                ('reemplazar', 'Reemplazar las mías'), ('renombrar', 'Guardar con otro nombre')):
                radio(win, text, policy, value).pack(anchor='w')

        def run():
            try:
                self.import_from(path, policy.get())
            except (PackageError, ValueError, OSError) as exc:
                messagebox.showerror('Importar', str(exc), parent=win)
                return
            win.destroy()

        button(win, 'Importar (tengo permiso para usar estos datos)', run, GREEN).pack(fill='x', pady=8)

    def delete_library(self):
        chosen = self.library_list.curselection()
        if not chosen:
            self.library_report.configure(text='Elige un paquete instalado.')
            return
        ident = self.library_ids[chosen[0]]
        if self.ask('Eliminar biblioteca', '¿Quitar los ejemplos que llegaron con esta biblioteca?'):
            self.store.delete_library(ident)
            self.rebuild()

    # ---------- ajustes ----------
    def _section_ajustes(self, f):
        self._put(label(f, 'Letras', 10, ACCENT, True))
        self.alphabet = tk.StringVar(value=self.alphabet_name)
        for value, text in (('peruano', 'Alfabeto peruano (LSP)'), ('asl', 'Alfabeto estadounidense (ASL)'),
                            ('mias', 'Solo las letras que yo enseñé')):
            self._put(radio(f, text, self.alphabet, value, self.change_alphabet), pady=0)
        self._put(label(f, 'Tiempos exactos, en segundos', 10, ACCENT, True), pady=(2, 0))
        self.times = {name: tk.DoubleVar(value=getattr(self.engine, name)) for name in
                      ('letter_hold', 'letter_repeat', 'word_pause', 'hold')}
        for name, text, low, high in (('letter_hold', 'Escribir la letra', .2, 1.5),
                                      ('letter_repeat', 'Repetirla si sigo (0 = no)', 0, 3),
                                      ('word_pause', 'Sin mano: espacio', .8, 4),
                                      ('hold', 'Mantener una seña', .4, 2)):
            self._put(slider(f, text, self.times[name], low, high, self.apply_times))
        self._put(label(f, 'Voz', 10, ACCENT, True), pady=(2, 0))
        self.voice_mode = tk.StringVar(value=self.engine.voice_mode)
        for value, text in zip(VOICE_MODES, ('Cada palabra, al terminarla', 'La frase completa, al bajar las manos',
                                             'Solo cuando pulso «Hablar»')):
            self._put(radio(f, text, self.voice_mode, value, self.apply_settings))
        self._put(label(f, 'Otros', 10, ACCENT, True), pady=(2, 0))
        self.confirm_always = tk.BooleanVar(value=self.engine.confirm_always)
        self.strict = tk.BooleanVar(value=self.strictness > 1)
        self.eco = tk.BooleanVar(value=bool(self.settings.get('eco')))
        self.use_model = tk.BooleanVar(value=self.engine.use_model)
        for variable, text in ((self.confirm_always, 'Preguntarme antes de escribir una seña'),
                               (self.strict, 'Más exigente (rechaza más dudas)'),
                               (self.eco, 'Modo ECO (computadora lenta)')):
            self._put(check(f, text, variable, self.apply_settings))
        if self.lsp:
            self._put(check(f, 'Experimental: sugerir 5 señas LSP (falla a menudo)', self.use_model,
                            self.apply_settings))
        self.metrics = self._put(label(f, '', 9))
        self._put(button(f, 'Borrar todos mis datos', self.delete_all, RED, pady=1), pady=2)

    def change_alphabet(self):
        with self.worker.lock:
            error = self._load_alphabet(self.alphabet.get())
        if error:
            self.notify(error)
        self.alphabet.set(self.alphabet_name)
        self._save_settings()
        self.refresh()

    def _time_variables(self):
        for name, variable in self.times.items():
            variable.set(getattr(self.engine, name))

    def apply_times(self):
        with self.worker.lock:
            for name, variable in self.times.items():
                setattr(self.engine, name, variable.get())
        self.speed.set(speed_for_hold(self.engine.letter_hold))
        self._speed_label()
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

    def delete_all(self):
        if self.ask('Borrar mis datos', '¿Borrar TODAS las señas, bibliotecas y la calibración de este '
                    'equipo? No se puede deshacer.'):
            self.store.delete_all()
            self.profile = None
            self._apply_profile()
            self.rebuild()
