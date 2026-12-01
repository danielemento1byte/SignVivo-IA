"""Las secciones de la aplicación (panel derecho)."""
import tkinter as tk
from tkinter import filedialog, messagebox
import webbrowser

from .asl.classifier import reference_letters
from .config import ASL_DIR, MIN_SAMPLES, ROOT
from .engine import VOICE_MODES
from .gestures import self_test
from .packages import PackageError, duplicates, export_package, import_package, read_package
from .spelling import LETTERS
from .storage import ORIGINS, clean_label
from .widgets import (ACCENT, BG, BLUE, CARD, FG, FONT, GREEN, MUTED, PANEL, RED, Animation, button,
                      check, entry, label, listbox, photo, radio)

SECTIONS = (('deletreo', 'Deletreo'), ('comunicar', 'Comunicación'), ('ensenar', 'Enseñar señas'),
            ('biblioteca', 'Biblioteca'), ('ajustes', 'Configuración'))
TABS = (('incluido', 'Incluido'), ('cotidianas', 'Cotidianas'), ('mias', 'Mis señas'))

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
    """Mezcla para App: construye y gestiona cada sección."""

    def _build_sections(self, host):
        nav = tk.Frame(host, bg=PANEL)
        nav.pack(fill='x', padx=8, pady=(8, 4))
        self.nav = {}
        for i, (key, title) in enumerate(SECTIONS):
            b = button(nav, title, lambda k=key: self.show(k), font=(FONT, 9, 'bold'), padx=2)
            b.grid(row=i // 3, column=i % 3, sticky='ew', padx=2, pady=2,
                   columnspan=2 if key == SECTIONS[-1][0] else 1)
            self.nav[key] = b
        nav.columnconfigure((0, 1, 2), weight=1, uniform='nav')
        self.frames = {}
        for key, _ in SECTIONS:
            self.frames[key] = tk.Frame(host, bg=PANEL)
            getattr(self, f'_section_{key}')(self.frames[key])

    def _put(self, widget, **kw):
        widget.pack(fill='x', padx=12, **kw)
        return widget

    # ---------- comunicación ----------
    def _section_comunicar(self, f):
        self._put(label(f, 'Señas que reconoce ahora', 9, ACCENT, True), pady=(4, 2))
        self.vocabulary = self._put(label(f, '', 11, FG), pady=(0, 8))
        self._put(label(f, 'Haz la seña y mantenla hasta llenar la barra (si es con movimiento, haz el '
                           'gesto y detente). Cuando haya duda aparecerá «¿…?» para que confirmes.'))
        self._put(button(f, 'Enseñar una seña nueva', lambda: self.show('ensenar'), GREEN), pady=(12, 3))
        self._put(button(f, 'Ver señas cotidianas', lambda: self.open_library('cotidianas'), BLUE), pady=3)

    # ---------- deletreo ----------
    def _section_deletreo(self, f):
        self.alphabet = tk.StringVar(value=self._start_alphabet())
        row = self._put(tk.Frame(f, bg=PANEL), pady=(4, 0))
        included = radio(row, 'Alfabeto incluido (ASL)', self.alphabet, 'asl', self.change_alphabet)
        included.pack(side='left')
        if self.asl is None:
            included.configure(state='disabled')
        radio(row, 'Mis letras', self.alphabet, 'deletreo', self.change_alphabet).pack(side='left')
        self.letters_info = self._put(label(f, '', 9), pady=(0, 2))
        row = self._put(tk.Frame(f, bg=PANEL))
        self.candidate_row = row
        tk.Label(row, text='¿Era otra?', bg=PANEL, fg=MUTED, font=(FONT, 9)).grid(row=0, column=0)
        self.candidates = []
        self.candidate_buttons = []
        for i in range(3):
            b = button(row, '–', lambda i=i: self.use_candidate(i), state='disabled', pady=2)
            b.grid(row=0, column=i + 1, sticky='ew', padx=2)
            self.candidate_buttons.append(b)
        row.columnconfigure((1, 2, 3), weight=1, uniform='c')
        button(row, 'Ver alfabeto', self._asl_reference, BLUE, padx=4, pady=2).grid(row=0, column=4)
        self._put(label(f, 'Sugerencias (solo si las eliges)', 9, ACCENT, True), pady=(6, 2))
        row = self._put(tk.Frame(f, bg=PANEL))
        self.suggestion_buttons = []
        for i in range(4):
            b = button(row, '', lambda i=i: self.use_suggestion(i), state='disabled')
            b.grid(row=i // 2, column=i % 2, sticky='ew', padx=2, pady=2)
            self.suggestion_buttons.append(b)
        row.columnconfigure((0, 1), weight=1, uniform='s')
        self._put(label(f, 'Teclado de respaldo', 9, ACCENT, True), pady=(6, 2))
        keys = self._put(tk.Frame(f, bg=PANEL))
        for i, letter in enumerate(LETTERS):
            button(keys, letter, lambda x=letter: self.type_letter(x), padx=0, pady=3
                   ).grid(row=i // 7, column=i % 7, sticky='ew', padx=1, pady=1)
        keys.columnconfigure(tuple(range(7)), weight=1, uniform='k')
        actions = self._put(tk.Frame(f, bg=PANEL), pady=4)
        for i, (text, command) in enumerate((('Terminar palabra', self.space), ('Borrar letra', self.undo),
                                             ('Enseñar letra', self.teach_letter))):
            button(actions, text, command, padx=2).grid(row=0, column=i, sticky='ew', padx=2)
        actions.columnconfigure((0, 1, 2), weight=1, uniform='a')

    def _start_alphabet(self):
        saved = self.settings.get('alfabeto')
        return 'deletreo' if saved == 'deletreo' or self.asl is None else 'asl'

    # ---------- enseñar ----------
    def _section_ensenar(self, f):
        self._put(label(f, 'Palabra, frase corta o letra', 9, ACCENT, True), pady=(4, 2))
        self.teach_name = self._put(entry(f), ipady=3)
        row = self._put(tk.Frame(f, bg=PANEL))
        self.teach_category = tk.StringVar(value='palabra')
        self.teach_kind = tk.StringVar(value='fija')
        for value, text in (('palabra', 'Palabra'), ('letra', 'Letra')):
            radio(row, text, self.teach_category, value).pack(side='left')
        row = self._put(tk.Frame(f, bg=PANEL))
        for value, text in (('fija', 'Fija (quieta)'), ('movimiento', 'Con movimiento')):
            radio(row, text, self.teach_kind, value).pack(side='left')
        self._put(label(f, 'Procedencia', 9, ACCENT, True), pady=(4, 0))
        self.teach_origin = tk.StringVar(value='personalizada')
        for value in ('verificada', 'lsp', 'personalizada'):
            self._put(radio(f, ORIGINS[value], self.teach_origin, value))
        row = self._put(tk.Frame(f, bg=PANEL), pady=2)
        label(row, 'Ejemplos a grabar', wrap=False).pack(side='left')
        self.teach_count = tk.IntVar(value=5)
        tk.Spinbox(row, from_=1, to=10, textvariable=self.teach_count, width=4, font=(FONT, 11), bg=CARD,
                   fg=FG, buttonbackground=CARD, relief='flat').pack(side='left', padx=8)
        self.consent = tk.BooleanVar(value=False)
        self._put(check(f, 'La persona grabada autoriza guardar aquí los puntos de sus manos (no video).',
                        self.consent))
        row = self._put(tk.Frame(f, bg=PANEL), pady=4)
        button(row, '● Grabar ejemplos', self.start_teaching, GREEN).pack(side='left', expand=True,
                                                                          fill='x', padx=(0, 2))
        button(row, 'Probar (3 nuevos)', lambda: self.start_test(self.teach_name.get()), BLUE
               ).pack(side='left', expand=True, fill='x', padx=(2, 0))
        self.teach_report = self._put(label(f, 'Graba entre 5 y 10 ejemplos variando un poco la distancia '
                                            'y el ángulo.', 10, FG))

    # ---------- biblioteca ----------
    def _section_biblioteca(self, f):
        row = self._put(tk.Frame(f, bg=PANEL), pady=(2, 4))
        self.library_tab = tk.StringVar(value='incluido')
        for key, title in TABS:
            tk.Radiobutton(row, text=title, value=key, variable=self.library_tab, indicatoron=False,
                           command=lambda: self.show_tab(self.library_tab.get()), bg=CARD, fg=FG,
                           selectcolor=BLUE, activebackground=ACCENT, relief='flat', bd=0, pady=4,
                           font=(FONT, 10, 'bold')).pack(side='left', expand=True, fill='x', padx=1)
        # la vista previa y los mensajes quedan abajo, comunes a las tres pestañas
        bottom = tk.Frame(f, bg=PANEL)
        bottom.pack(side='bottom', fill='x', padx=12, pady=(0, 6))
        self.animation = Animation(bottom, 128)
        self.animation.pack()
        self.preview_info = label(bottom, '', 9, MUTED)
        self.preview_info.pack(fill='x')
        self.library_report = label(bottom, '', 10, FG)
        self.library_report.pack(fill='x')
        self.tabs = {}
        for key, _ in TABS:
            self.tabs[key] = tk.Frame(f, bg=PANEL)
            getattr(self, f'_tab_{key}')(self.tabs[key])
        self.show_tab('incluido')

    def _tab_incluido(self, f):
        self._put(label(f, '✔ Alfabeto A–Z · activo en Deletreo' if self.asl else
                        'Alfabeto incluido no instalado', 11, FG, True))
        self._put(label(f, 'Lengua de señas estadounidense (ASL), no peruana. Pulsa una letra para verla.', 9))
        keys = self._put(tk.Frame(f, bg=PANEL), pady=3)
        for i, letter in enumerate(LETTERS.replace('Ñ', '')):
            button(keys, letter, lambda x=letter: self.show_letter(x), padx=0, pady=1,
                   state='normal' if self.asl else 'disabled'
                   ).grid(row=i // 9, column=i % 9, sticky='ew', padx=1, pady=1)
        keys.columnconfigure(tuple(range(9)), weight=1, uniform='l')
        self._put(button(f, 'Deletrear con este alfabeto', self.use_included, GREEN, pady=3), pady=1)
        self._put(label(f, 'Paquetes compartidos (carpeta «bibliotecas»)', 9, ACCENT, True), pady=(6, 2))
        self.community_list = self._put(listbox(f, 2))
        self._put(button(f, 'Instalar el paquete elegido', self.install_community, BLUE, pady=3), pady=1)

    def _tab_cotidianas(self, f):
        self.daily_group = tk.StringVar(value='Saludos')
        menu = tk.OptionMenu(f, self.daily_group, *DAILY, command=lambda _: self.refresh_daily())
        menu.configure(bg=CARD, fg=FG, activebackground=ACCENT, relief='flat', highlightthickness=0,
                       font=(FONT, 10))
        self._put(menu)
        self.daily_summary = self._put(label(f, '', 9))
        self.daily_list = self._put(listbox(f, 6))
        self.daily_list.bind('<<ListboxSelect>>', lambda e: self.preview_daily())
        row = self._put(tk.Frame(f, bg=PANEL), pady=3)
        for text, command, color in (('Enseñar', self.daily_teach, GREEN),
                                     ('Escribir en el mensaje', self.daily_write, CARD)):
            button(row, text, command, color).pack(side='left', expand=True, fill='x', padx=2)
        row = self._put(tk.Frame(f, bg=PANEL))
        for text, command in (('Exportar las que enseñé', self.export_daily),
                              ('Importar…', self.import_dialog)):
            button(row, text, command, BLUE).pack(side='left', expand=True, fill='x', padx=2)
        self._put(label(f, 'Estas expresiones no traen la seña: enséñala o importa un paquete.', 9), pady=2)

    def _tab_mias(self, f):
        self.sign_list = self._put(listbox(f, 5, selectmode='extended'))
        self.sign_list.bind('<<ListboxSelect>>', lambda e: self.preview_selected())
        grid = self._put(tk.Frame(f, bg=PANEL), pady=2)
        for i, (text, command, color) in enumerate((
                ('Comprobar', self.check_selected, BLUE), ('Ampliar', self.extend_selected, CARD),
                ('Renombrar', self.rename_selected, CARD), ('Eliminar', self.delete_selected, RED),
                ('Autoevaluar', self.evaluate, CARD), ('Conflictos', self.show_conflicts, CARD))):
            button(grid, text, command, color, pady=2).grid(row=i // 3, column=i % 3, sticky='ew',
                                                            padx=2, pady=1)
        grid.columnconfigure((0, 1, 2), weight=1, uniform='g')
        row = self._put(tk.Frame(f, bg=PANEL), pady=2)
        for text, command in (('Exportar elegidas', lambda: self.export_dialog(True)),
                              ('Exportar todo', lambda: self.export_dialog(False)),
                              ('Importar…', self.import_dialog)):
            button(row, text, command, BLUE, padx=2).pack(side='left', expand=True, fill='x', padx=2)
        self._put(label(f, 'Paquetes instalados', 9, ACCENT, True))
        row = self._put(tk.Frame(f, bg=PANEL))
        button(row, 'Quitar', self.delete_library, RED).pack(side='right', fill='y', padx=(4, 0))
        self.library_list = listbox(row, 2)
        self.library_list.pack(side='left', fill='x', expand=True)

    def show_tab(self, key):
        self.library_tab.set(key)
        for frame in self.tabs.values():
            frame.pack_forget()
        self.tabs[key].pack(fill='both', expand=True)
        self.animation.stop()
        self.preview_info.configure(text='')
        self.library_report.configure(text='')

    def open_library(self, tab):
        self.show('biblioteca')
        self.show_tab(tab)

    def use_included(self):
        if self.asl:
            self.alphabet.set('asl')
            self.show('deletreo')
            self._save_settings()

    def show_letter(self, letter):
        photos = reference_letters()
        if letter in photos:
            self.animation.show(photos[letter])
            self.preview_info.configure(text=f'Letra {letter} · alfabeto estadounidense (ASL), no peruano')

    def preview_sign(self, name):
        samples = [s for s in self.store.samples() if s.label == name]
        if samples:
            self.animation.play(samples[0].frames)
            self.preview_info.configure(text=f'{name.replace("_", " ")} · '
                                             f'{ORIGINS[self.store.meta(name)["origen"]]} · '
                                             f'{samples[0].kind} · {len(samples)} ejemplos')
        else:
            self.animation.stop()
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
            self.show('ensenar')
            self.teach_name.delete(0, 'end')
            self.teach_name.insert(0, word)
            self.teach_category.set('palabra')
            existing = [s for s in self.store.samples() if s.label == clean_label(word)]
            if existing:
                self.teach_kind.set(existing[0].kind)
                self.teach_origin.set(self.store.meta(clean_label(word))['origen'])
            self.teach_report.configure(text=f'Elige si «{word}» es fija o con movimiento y su '
                                             'procedencia, y pulsa «Grabar ejemplos».')

    def daily_write(self):
        word = self.daily_word()
        if word:
            self.add_word(word)
            self.library_report.configure(text=f'«{word}» añadida al mensaje.')

    def export_daily(self):
        names = self.taught_daily()
        if not names:
            self.library_report.configure(text='Todavía no has enseñado ninguna expresión cotidiana.')
            return
        self.export_dialog(False, names)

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
            info = self.store.meta(name)
            self.show('ensenar')
            self.teach_name.delete(0, 'end')
            self.teach_name.insert(0, name.replace('_', ' '))
            self.teach_kind.set(kind)
            self.teach_category.set(info['categoria'])
            self.teach_origin.set(info['origen'])
            self.teach_count.set(2)
            self.teach_report.configure(text='Añade ejemplos de esta persona y pulsa «Grabar ejemplos».')

    def rename_selected(self):
        chosen = self._need_selection()
        if not chosen:
            return
        old = chosen[0][0]
        win = self._window('Renombrar')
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
        def work():
            r = self_test(self.store.samples(), MIN_SAMPLES)
            if not r['total']:
                return f'Se necesitan al menos {MIN_SAMPLES} ejemplos por seña.'
            return (f'Autoevaluación (deja fuera un ejemplo cada vez): {r["correctas"]}/{r["total"]} '
                    f'correctas, {r["rechazadas"]} rechazadas, {r["erradas"]} confundidas. Mide solo tus '
                    'ejemplos. ' + '; '.join(r['confusiones'][:3]))

        self.library_report.configure(text='Evaluando…')
        self.background(work, lambda text: self.library_report.configure(text=text))

    def show_conflicts(self):
        def work():
            found = [self.conflict_text(self.store.samples(c)) for c in ('palabra', 'letra')]
            return ' '.join(filter(None, found)) or 'No se detectaron señas demasiado parecidas.'

        self.library_report.configure(text='Comparando…')
        self.background(work, lambda text: self.library_report.configure(text=text))

    def export_to(self, path, labels, license_text, consent):
        manifest = export_package(self.store, path, labels, name=str(path).replace('\\', '/')
                                  .rsplit('/', 1)[-1].rsplit('.', 1)[0], license_text=license_text,
                                  consent=consent)
        self.library_report.configure(text=f'Exportadas {len(manifest["senas"])} señas '
                                           f'(estado: {manifest["verificacion"]}).')
        return manifest

    def export_dialog(self, only_selected, labels=None):
        if only_selected:
            chosen = self._need_selection()
            if not chosen:
                return
            labels = [c[0] for c in chosen]
        if not self.store.samples():
            self.library_report.configure(text='Todavía no hay señas que exportar.')
            return
        win = self._window('Exportar paquete')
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
            f'Omitidas: {len(report["omitidas"])}. Elige una y pulsa «Comprobar» para ver si funciona '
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
        win = self._window('Importar paquete')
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

    def open_manual(self):
        webbrowser.open((ROOT / 'docs' / 'manual.html').as_uri())

    # ---------- configuración ----------
    def _section_ajustes(self, f):
        self.calibration_label = self._put(label(f, '', 10), pady=(4, 2))
        self.calibrate_button = self._put(button(f, 'Calibrar', self.calibrate, GREEN))
        self._put(label(f, 'Voz', 9, ACCENT, True), pady=(8, 0))
        self.voice_mode = tk.StringVar(value=self.engine.voice_mode)
        titles = dict(zip(VOICE_MODES, ('Automática al confirmar cada palabra',
                                        'Automática al terminar la frase', 'Solo cuando pulso «Hablar»')))
        for value in VOICE_MODES:
            self._put(radio(f, titles[value], self.voice_mode, value, self.apply_settings))
        self._put(label(f, 'Reconocimiento', 9, ACCENT, True), pady=(8, 0))
        self.confirm_always = tk.BooleanVar(value=self.engine.confirm_always)
        self._put(check(f, 'Pedir confirmación siempre', self.confirm_always, self.apply_settings))
        self.strict = tk.BooleanVar(value=self.strictness > 1)
        self._put(check(f, 'Más exigente (rechaza más gestos dudosos)', self.strict, self.apply_settings))
        self.eco = tk.BooleanVar(value=self.worker.eco)
        self._put(check(f, 'Modo ECO (menos consumo)', self.eco, self.apply_settings))
        self.use_model = tk.BooleanVar(value=self.engine.use_model)
        model = self._put(check(f, 'Experimental: sugerir 5 señas LSP (falla a menudo)', self.use_model,
                                self.apply_settings))
        if not self.lsp:
            model.configure(state='disabled')
        self._put(button(f, 'Abrir manual (imprimible)', self.open_manual, BLUE), pady=(12, 2))
        self._put(button(f, 'Borrar todos mis datos', self.delete_all, RED), pady=(8, 4))

    def delete_all(self):
        if self.ask('Borrar mis datos', '¿Borrar TODAS las señas, bibliotecas y la calibración de este '
                    'equipo? No se puede deshacer.'):
            self.store.delete_all()
            self.profile = None
            self._apply_profile()
            self._labels()
            self.rebuild()

    def _asl_reference(self):
        import cv2
        import numpy as np
        path = ASL_DIR / 'asl-alphabet-reference.jpg'
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
        if image is None:
            messagebox.showinfo('Referencia', 'No se encontró la lámina del alfabeto ASL.')
            return
        win = self._window('Alfabeto ASL (estadounidense, no LSP)')
        win.image = photo(image, self.root.winfo_screenwidth() - 120, self.root.winfo_screenheight() - 180)
        tk.Label(win, image=win.image, bg=BG).pack()
