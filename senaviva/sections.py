"""Paneles secundarios: menú, asistente inicial, enseñar señas, biblioteca y ajustes."""
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import os
import webbrowser

import numpy as np

from .calibration import estimate_profile, save_profile
from .config import MIN_SAMPLES, ROOT, SAMPLES_PER_SIGN
from .engine import MODEL_FLOOR
from .gestures import self_test
from .learning import check_sample, conflicts, independent_test, outliers
from .packages import PackageError, duplicates, export_package, import_package, package_id, read_package
from .practice import REST, PaceMeter, is_key, resting, speed_for_hold, times_for_speed
from .recorder import Recorder
from .storage import ORIGINS, clean_label
from .widgets import (ACCENT, BLUE, CARD, FG, FONT, GREEN, MUTED, OK, PANEL, RED, WARN, HandView, Seconds, button, check,
                      entry, label, listbox, number, radio)

PANELS = (('inicio', ''), ('menu', 'Menú'), ('asistente', 'Ajustar a ti'), ('ensenar', 'Enseñar una seña'),
          ('biblioteca', 'Mis señas'), ('tiempos', 'Tiempos de espera'), ('ajustes', 'Ajustes'))
TABS = (('mias', 'Mis señas'), ('bibliotecas', 'Bibliotecas'))
OWN = 'Las que yo enseñé'
OFFICIAL_GUIDE = 'https://repositorio.minedu.gob.pe/handle/20.500.12799/5545'
PACE_WORD = 'HOLA'
TEST_TRIES = 3
TIME_LIMITS = {'hold': (.2, 20.), 'letter_hold': (.1, 10.), 'letter_repeat': (0., 30.), 'word_pause': (.3, 30.),
               'space_hold': (.2, 20.), 'question': (2., 60.), 'countdown': (0., 30.)}
STRICT, STRICT_FLOOR = 1.2, .75

CATEGORY_SHORT = {'letra': 'letra · ', 'referencia': 'solo consulta · ', 'palabra': ''}
ORIGIN_SHORT = {'verificada': 'LSP revisada', 'lsp': 'LSP sin revisar', 'personalizada': 'personalizada'}
LICENSES = ('Solo uso personal y no comercial', 'CC BY 4.0', 'CC BY-SA 4.0', 'CC0 1.0')
COMMUNITY = ROOT / 'bibliotecas'        # paquetes que vienen con el proyecto
SHARED = ROOT / 'compartir'             # carpeta de la persona: exportar aquí e importar lo de otros


def _hands(examples):
    """Manos que se ven en la mayoría de los cuadros."""
    seen = np.concatenate([np.isfinite(e).all(axis=(2, 3)).sum(axis=1) for e in examples])
    return 2 if (seen == 2).mean() > .5 else 1


def without_rest(frames):
    """Quita la mano que descansó durante la grabación. Si todo es descanso, no queda nada."""
    out = np.array(frames)
    for slot in range(2):
        if np.mean([resting(f[slot]) for f in frames]) > .5:
            out[:, slot] = np.nan
    return out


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
                ('Mis señas y bibliotecas', lambda: self.show('biblioteca'), CARD),
                ('Tiempos de espera', lambda: self.show('tiempos'), CARD),
                ('Ajustar a mi mano y mi ritmo', lambda: self.show('asistente'), CARD),
                ('Ajustes', lambda: self.show('ajustes'), CARD),
                ('Manual de uso', self.open_manual, CARD),
                ('Guía oficial de LSP (Minedu, Internet)', lambda: webbrowser.open(OFFICIAL_GUIDE), CARD),
                ('Salir', self.close, RED)):
            self._put(button(f, text, command, color, 13, anchor='w', padx=16, pady=8), pady=3)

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
        self._put(label(f, 'Para usarla mientras deletreas, hazla con la mano que NO deletrea, '
                           'o con las dos.', 11, WARN), pady=(8, 0))
        self._put(label(f, '¿Cómo es la seña?', 11, FG), pady=(8, 0))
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

    def teach_current(self):
        """Un clic: cinco ejemplos que adaptan la letra o seña elegida a esta persona."""
        name = self._current()
        if not name or not (self.agreed or self.ask(
                'Enseñar mi forma', 'La app guardará en este equipo los puntos de tus manos (no video) para '
                'reconocerte mejor. ¿Lo autorizas?')):
            return
        self.agreed = True
        letter = bool(self.engine.target)
        kind = next((x.kind for x in self.store.samples() if x.label == name),
                    'movimiento' if letter and name in 'JÑZ' else 'fija')
        self._record(('ensenar', name, kind, 'letra' if letter else 'palabra', self.store.meta(name)['origen']),
                     kind, SAMPLES_PER_SIGN)

    def forget_current(self):
        self.delete_signs([self._current()])

    def delete_signs(self, names):
        names = [n for n in names if n]
        shown = ', '.join(n.replace('_', ' ') for n in names)
        if names and self.ask('Eliminar', f'¿Eliminar lo que enseñaste de {shown}? No se puede deshacer.'):
            try:
                for name in names:
                    self.store.delete_sign(name)
            except OSError as exc:
                self._report(f'No se pudo eliminar todo: {exc}', WARN)
                self.rebuild()
                return
            self.hand.stop()
            self._report(f'Eliminado: {shown}.')
            self.rebuild()

    def start_teaching(self):
        try:
            name, kind = clean_label(self.teach_name.get()), self.teach_kind.get()
            category = 'letra' if is_key(name) else 'palabra'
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
        self.worker.start_recording(Recorder(kind, repetitions, self.engine.countdown))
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
            if name != REST:
                frames = without_rest(frames)
            problem = check_sample(frames, kind)
            if problem:
                problems.append(problem)
            else:
                good.append(frames)
        old = [s.frames for s in self.store.samples() if s.label == name]
        if old and good and _hands(old) != _hands(good):
            if len(good) < 3:
                self._report('No se vieron bien las manos: no se cambió nada. Repítela con más luz.', WARN)
                return
            if not self.ask('Cambiar la seña', f'«{name}» estaba con {_hands(old)} mano(s) y ahora la hiciste con '
                            f'{_hands(good)}. ¿Reemplazar la anterior?'):
                self._report('No se cambió nada.')
                return
            self.store.delete_sign(name)
            old = []
        # con tres o más ejemplos nuevos se comparan entre sí: así se aprende otra forma de hacerla
        base = [] if len(good) >= 3 else old
        odd = {i - len(base) for i in outliers(base + good, kind) if i >= len(base)}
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
        self._rebuilds += 1
        turn = self._rebuilds

        def work():
            result['models'] = self._recognizers()
            if check:
                samples = self.store.samples(self.store.meta(check)['categoria'])
                result['test'] = self_test([s for s in samples], MIN_SAMPLES)
                result['conflict'] = self.conflict_text(samples, check)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def wait():
            if self._closing or turn != self._rebuilds:      # ya hay un cálculo más nuevo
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

    def _tab_bibliotecas(self, f):
        self._put(label(f, 'Marca las que quieres usar. Si dos tienen las mismas posturas, queda la última que '
                           'actives.', 10), pady=4)
        self.library_rows = self._put(tk.Frame(f, bg=PANEL), pady=2)
        row = self._put(tk.Frame(f, bg=PANEL), pady=6)
        for text, command in (('Importar…', self.import_dialog), ('Abrir carpeta', self.open_shared)):
            button(row, text, command, BLUE).pack(side='left', expand=True, fill='x', padx=2)
        self._put(label(f, 'Las que exportas se guardan en la carpeta «compartir». Pon ahí los archivos .svp que te '
                           'pasen y aparecerán en esta lista.', 9))

    def open_shared(self):
        SHARED.mkdir(exist_ok=True)
        os.startfile(SHARED)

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

    # bibliotecas
    def refresh_library(self):
        summary, found = self.store.summary(), {'': set()}
        self.sign_keys = sorted(summary)
        self.sign_list.delete(0, 'end')
        for name, kind in self.sign_keys:
            n = summary[(name, kind)]
            info = self.store.meta(name)
            state = f'{n} ej.' if n >= MIN_SAMPLES else f'faltan {MIN_SAMPLES - n}'
            self.sign_list.insert('end', f'{name.replace("_", " ")} · {CATEGORY_SHORT[info["categoria"]]}{kind} · '
                                         f'{ORIGIN_SHORT[info["origen"]]} · {state}')
        for _, s, ident in self.store.entries():
            found.setdefault(ident, set()).add(s.label)
        known = self.store.libraries()
        for w in self.library_rows.winfo_children():
            w.destroy()
        for ident, labels in found.items():
            if labels:
                name = known.get(ident, {}).get('nombre', '?') if ident else OWN
                self._library_row(ident, name, sorted(labels))
        for path in (p for folder in (SHARED, COMMUNITY) for p in sorted(folder.glob('*.svp'))):
            if package_id(path) not in (None, *known):
                row = tk.Frame(self.library_rows, bg=PANEL)
                row.pack(fill='x', pady=2)
                button(row, '＋ Añadir', lambda p=path: self.confirm_import(p), GREEN, pady=2).pack(side='right')
                label(row, path.stem.replace('_', ' '), 11, wrap=False).pack(side='left', padx=6)

    def _library_row(self, ident, name, labels):
        row = tk.Frame(self.library_rows, bg=PANEL)
        row.pack(fill='x', pady=2)
        if ident:
            button(row, '✕', lambda: self.delete_library(ident, name), RED, pady=2).pack(side='right', padx=(2, 0))
        button(row, 'Exportar', lambda: self.export_dialog(labels, name), CARD, pady=2).pack(side='right')
        on = row.on = tk.BooleanVar(value=ident not in self.off)
        check(row, f'{name} · {len(labels)}', on, lambda: self.use_library(ident, on.get())
              ).pack(side='left', fill='x', expand=True)

    @property
    def off(self):
        """Bibliotecas desactivadas; '' son las señas propias."""
        return self.settings.get('apagadas', [])

    def use_library(self, ident, on):
        """Activa o desactiva una biblioteca; al activarla, apaga las que tienen las mismas posturas."""
        def work():
            groups = {}
            for _, s, library in self.store.entries():
                if library == ident or library not in off:
                    groups.setdefault(library, []).append(s)
            mine = {s.label for s in groups.get(ident, ())}
            return [x for x, samples in groups.items() if x != ident and x and any(
                (a in mine) != (b in mine) for a, b, _ in conflicts(groups.get(ident, []) + samples))]

        def done(clash):
            clash = clash if isinstance(clash, list) else []
            self.settings['apagadas'] = sorted({*off, *clash})
            self._save_settings()
            names = [self.store.libraries().get(x, {}).get('nombre', '?') for x in clash]
            self.rebuild()
            self.library_report.configure(text=f'Desactivé {", ".join(names)}: usa las mismas posturas.' if names else
                                          'Activada.' if on else 'Desactivada. Sus señas siguen guardadas.')

        off = [x for x in self.off if x != ident] + ([] if on else [ident])
        self.background(work, done) if on else done([])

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
                if self.store.meta(old)['categoria'] == 'letra' and not is_key(clean_label(name.get())):
                    raise ValueError('Una letra se nombra con un solo carácter.')
                self.store.rename(old, name.get())
            except (ValueError, OSError) as exc:
                messagebox.showwarning('Renombrar', str(exc), parent=win)
                return
            win.destroy()
            self.rebuild()

        button(win, 'Guardar', apply, GREEN).pack(fill='x')

    def delete_selected(self):
        self.delete_signs(sorted({c[0] for c in self._need_selection()}))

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
        self.refresh_library()
        self.library_report.configure(text=f'Exportadas {len(manifest["senas"])} señas '
                                           f'(estado: {manifest["verificacion"]}).')
        return manifest

    def export_dialog(self, labels=None, name='Mis señas'):
        """Exporta esas señas, las elegidas en la lista o, si no hay ninguna, todas."""
        labels = labels or [c[0] for c in self.selected_signs()] or None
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
            SHARED.mkdir(exist_ok=True)
            path = filedialog.asksaveasfilename(parent=win, defaultextension='.svp',
                                                initialfile=name.replace(' ', '_') + '.svp', initialdir=SHARED,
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
        path = filedialog.askopenfilename(parent=self.root, initialdir=SHARED if SHARED.exists() else None,
                                          filetypes=[('Paquete SeñaViva', '*.svp')])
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

    def delete_library(self, ident, name):
        if self.ask('Quitar biblioteca', f'¿Quitar «{name}» y sus señas de este equipo?'):
            self.store.delete_library(ident)
            self.rebuild()

    # ---------- tiempos ----------
    def _section_tiempos(self, f):
        self._put(label(f, 'Cuánto espera el programa en cada paso, en segundos. Escribe el número que quieras.', 11), pady=(0, 6))
        self.times = {}
        for title, rows in (
                ('Deletrear', (('letter_hold', 'Mantener una letra para escribirla'),
                               ('letter_repeat', 'Seguir mostrándola para repetirla (0 = nunca)'),
                               ('space_hold', 'Mano abierta (espacio) o pulgar (borrar, decir)'),
                               ('word_pause', 'Sin mano para poner un espacio'))),
                ('Mis señas', (('hold', 'Mantener una seña para escribirla'),
                               ('question', 'Esperar mi respuesta a «¿Dijiste…?»'),
                               ('countdown', 'Prepararme antes de grabar')))):
            self._put(label(f, title, 11, ACCENT, True), pady=(8, 0))
            for name, text in rows:
                self.times[name] = Seconds(getattr(self.engine, name))
                row = self._put(tk.Frame(f, bg=PANEL), pady=3)
                number(row, self.times[name], *TIME_LIMITS[name], self.apply_times).pack(side='right')
                label(row, text, 11, FG).pack(side='left', fill='x', expand=True)
        self._put(button(f, 'Volver a los tiempos normales', self.normal_times, CARD, 11), pady=12)

    def normal_times(self):
        self.engine.question, self.engine.countdown = 10., 2.5
        self.set_times(*times_for_speed(6))

    # ---------- ajustes ----------
    def _section_ajustes(self, f):
        self._put(label(f, 'Letras', 10, ACCENT, True))
        self.alphabet = tk.StringVar(value=self.alphabet_name)
        for value, text in (('peruano', 'Alfabeto peruano (LSP)'), ('asl', 'Alfabeto estadounidense (ASL)'),
                            ('mias', 'Solo las letras que yo enseñé')):
            self._put(radio(f, text, self.alphabet, value, self.change_alphabet), pady=0)
        self._put(label(f, 'Otros', 10, ACCENT, True), pady=(2, 0))
        self.ask_signs = tk.BooleanVar(value=self.engine.ask)
        self.strict = tk.BooleanVar(value=self.strictness > 1)
        self.eco = tk.BooleanVar(value=bool(self.settings.get('eco')))
        self.use_model = tk.BooleanVar(value=self.engine.use_model)
        for variable, text in ((self.ask_signs, 'Preguntar «¿Dijiste…?» cuando dude de un movimiento'),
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
        for name, variable in (*self.times.items(), ('letter_hold', self.delay)):
            variable.set(getattr(self.engine, name))

    def apply_times(self):
        with self.worker.lock:
            for name, variable in self.times.items():
                setattr(self.engine, name, variable.seconds(getattr(self.engine, name), *TIME_LIMITS[name]))
        self.speed.set(speed_for_hold(self.engine.letter_hold))
        self._time_variables()
        self._save_settings()

    def apply_settings(self):
        self.strictness = STRICT if self.strict.get() else 1.
        with self.worker.lock:
            self.engine.ask = self.ask_signs.get()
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
