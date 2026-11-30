"""Small native Tk window. Numerical work runs off the UI thread."""
from dataclasses import replace, asdict
from pathlib import Path
import json
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from .model import Parameters, PRESETS, qr_frequencies, fret_geometry, explicit_limit
from .simulation import simulate
from .audio import spectrum, spectrogram, peak_frequency, write_wav
from .equalizer import CENTERS, process as apply_equalizer, response as eq_response

BG, PANEL, FG, MUTED, ACCENT = '#0c1220', '#151e30', '#ecf1fa', '#95a8c5', '#55d9bf'


class StringProject:
    def __init__(self, root):
        self.root = root
        root.title('Струна гитары и рояля')
        root.geometry('1320x880')
        root.minsize(1100, 760)
        root.configure(bg=BG)
        self.result, self.busy, self.player = None, False, None
        self.play_started, self.play_counter = None, 0
        self.messages = queue.Queue()
        self.temp = tempfile.TemporaryDirectory(prefix='string-project-')
        self.vars, self.labels = {}, {}
        self.animation, self.frame_clock = False, time.monotonic()
        self.eq_dirty, self.eq_after = True, None
        self.status = tk.StringVar(value='Настройте струну и нажмите «Рассчитать»')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', background=PANEL, foreground=FG, font=('Helvetica', 11))
        style.configure('TFrame', background=BG)
        style.configure('TLabel', background=PANEL, foreground=FG)
        style.configure('TButton', background='#24334d', foreground=FG, padding=(10, 8))
        style.map('TButton', background=[('active', '#324866'), ('disabled', '#1d293e')])
        style.configure('TCombobox', fieldbackground=PANEL, background=PANEL, foreground=FG)
        style.map('TCombobox', fieldbackground=[('readonly', PANEL)], foreground=[('readonly', FG)])
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(15, 10), background=PANEL, foreground=MUTED)
        style.map('TNotebook.Tab', background=[('selected', '#24334d')], foreground=[('selected', FG)])

        sidebar = tk.Frame(root, bg=PANEL, width=310)
        sidebar.pack(side='left', fill='y')
        sidebar.pack_propagate(False)
        self.preset = tk.StringVar(value=next(iter(PRESETS)))
        choice = ttk.Combobox(sidebar, textvariable=self.preset, values=list(PRESETS), state='readonly')
        choice.pack(fill='x', padx=20, pady=(18, 10))
        choice.bind('<<ComboboxSelected>>', lambda _: self.load_preset())

        scroll = tk.Canvas(sidebar, bg=PANEL, highlightthickness=0)
        bar = ttk.Scrollbar(sidebar, orient='vertical', command=scroll.yview)
        bar.pack(side='right', fill='y')
        scroll.pack(fill='both', expand=True)
        controls = tk.Frame(scroll, bg=PANEL)
        item = scroll.create_window((0, 0), window=controls, anchor='nw')
        scroll.configure(yscrollcommand=bar.set)
        controls.bind('<Configure>', lambda _: scroll.configure(scrollregion=scroll.bbox('all')))
        scroll.bind('<Configure>', lambda e: scroll.itemconfigure(item, width=e.width))
        self.scroll = scroll
        self.controls = controls
        self.add_slider('length', 'Длина, м', .05, 1, .001, .648)
        self.add_slider('tension', 'Натяжение, Н', 20, 900, 1, 72)
        self.add_slider('diameter', 'Диаметр сердечника, мм', .1, 1.2, .005, .25)
        self.add_slider('mass', 'Погонная масса, г/м · 0 = сталь', 0, 12, .1, 0)
        self.add_slider('amplitude', 'Отклонение при щипке, мм', 0, 6, .05, 2)
        self.add_slider('pluck', 'Место щипка / удара, % длины', 5, 95, 1, 22)
        self.add_slider('stiffness_scale', 'Изгибная жёсткость ×', 0, 2, .05, 1)
        self.add_slider('gamma0', 'Затухание, 1/с', 0, 4, .05, .7)
        self.add_slider('height', 'Высота над ладами, мм', 1, 5, .1, 1.5)
        self.frets = tk.BooleanVar(value=False)
        tk.Checkbutton(controls, text='Контакт с ладами', variable=self.frets, command=self.dirty,
                       bg=PANEL, fg=FG, selectcolor=BG, activebackground=PANEL, activeforeground=FG).pack(anchor='w', padx=20, pady=6)
        self.excitation = tk.StringVar(value='Щипок')
        self.method = tk.StringVar(value='Ньюмарк')
        self.add_choice('Звукоизвлечение', self.excitation, ['Щипок', 'Удар молоточка'])
        self.add_choice('Расчётная схема', self.method, ['Ньюмарк', 'Явная'])
        self.add_slider('hammer_speed', 'Скорость удара, м/с', .1, 3, .1, 1)
        self.add_slider('nodes', 'Число узлов, включая концы', 51, 299, 2, 81)
        self.add_slider('oversample', 'Внутренняя частота × 44 100 Гц', 1, 32, 1, 8)
        self.add_slider('duration', 'Длительность записи, с', .25, 4, .25, 1.5)
        def wheel(event):
            delta = event.delta
            units = -int(delta if sys.platform == 'darwin' else delta/120)
            scroll.yview_scroll(units, 'units')
            return 'break'
        def bind_wheel(widget):
            widget.bind('<MouseWheel>', wheel)
            for child in widget.winfo_children():
                bind_wheel(child)
        bind_wheel(controls)
        scroll.bind('<MouseWheel>', wheel)
        self.compute_button = ttk.Button(sidebar, text='Рассчитать и обновить', command=self.calculate)
        self.compute_button.pack(fill='x', padx=20, pady=16)

        main = tk.Frame(root, bg=BG)
        main.pack(side='left', fill='both', expand=True, padx=22, pady=18)
        self.summary = tk.StringVar(value='Готово к первому расчёту')
        tk.Label(main, textvariable=self.summary, bg=BG, fg=ACCENT, font=('Helvetica', 12), anchor='w', justify='left').pack(fill='x', pady=(0, 5))
        fig = Figure(figsize=(9, 2.1), dpi=100, facecolor=BG)
        self.string_ax = fig.add_subplot(111)
        self.style_ax(self.string_ax)
        self.string_ax.set(xlabel='Длина струны, м', ylabel='Смещение, мм', ylim=(-3, 3), xlim=(0, .648))
        self.string_line, = self.string_ax.plot([], [], color=ACCENT, lw=2)
        self.fret_points, = self.string_ax.plot([], [], '|', color='#f6bd69', ms=12)
        self.hit_points, = self.string_ax.plot([], [], 'o', color='#fc7982', ms=6)
        self.time_text = self.string_ax.text(.02, .91, 'Щипок и колебания в замедлении', transform=self.string_ax.transAxes, color=MUTED)
        fig.tight_layout(pad=1.1)
        self.string_canvas = FigureCanvasTkAgg(fig, main)
        self.string_canvas.get_tk_widget().pack(fill='x')

        toolbar = tk.Frame(main, bg=BG)
        toolbar.pack(fill='x', pady=10)
        self.play_button = ttk.Button(toolbar, text='▶ Слушать', command=self.play, state='disabled')
        self.play_button.pack(side='left', padx=(0, 8))
        self.anim_button = ttk.Button(toolbar, text='⏸ Анимация', command=self.toggle_animation, state='disabled')
        self.anim_button.pack(side='left', padx=8)
        self.save_button = ttk.Button(toolbar, text='Сохранить WAV…', command=self.save, state='disabled')
        self.save_button.pack(side='left', padx=8)
        ttk.Button(toolbar, text='Стоп звук', command=self.stop_audio).pack(side='left', padx=8)
        self.analysis = tk.StringVar(value='Исходная струна')
        analysis_choice = ttk.Combobox(toolbar, textvariable=self.analysis, values=['Исходная струна', 'После эквалайзера'], state='readonly', width=19)
        analysis_choice.pack(side='right', padx=(8, 0))
        analysis_choice.bind('<<ComboboxSelected>>', lambda _: self.redraw_spectral())

        tk.Label(main, textvariable=self.status, bg=BG, fg=MUTED, font=('Helvetica', 11), wraplength=820,
                 anchor='w', justify='left').pack(side='bottom', fill='x', pady=(10, 0))
        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill='both', expand=True)
        self.axes, self.canvases = {}, {}
        self.tab_keys = ['spectrum', 'spectrogram', 'modes', 'energy']
        for key, title in [('spectrum', 'Спектр'), ('spectrogram', 'Спектрограмма'), ('modes', 'Частоты'), ('energy', 'Энергия')]:
            frame = ttk.Frame(self.notebook)
            self.notebook.add(frame, text=title)
            f = Figure(figsize=(9, 3.5), dpi=100, facecolor=BG)
            ax = f.add_subplot(111)
            self.style_ax(ax)
            f.subplots_adjust(left=.10, bottom=.18, right=.96, top=.92)
            canvas = FigureCanvasTkAgg(f, frame)
            canvas.get_tk_widget().pack(fill='both', expand=True)
            self.axes[key], self.canvases[key] = ax, canvas
        self.build_equalizer()
        self.notebook.bind('<<NotebookTabChanged>>', self.tab_changed)
        self.notebook.bind('<ButtonPress-1>', self.select_tab_at_pointer)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)
        root.after(30, self.animate)

    def tab_changed(self, _=None):
        # A hidden Tk canvas can have an outdated renderer/size. Draw again
        # AFTER mapping the selected tab instead of only before it is visible.
        try:
            key = self.tab_keys[self.notebook.index('current')]
            self.root.after_idle(self.canvases[key].draw)
        except (tk.TclError, IndexError):
            pass

    def select_tab_at_pointer(self, event):
        # Explicit hit testing also works with Tk builds whose native themed
        # notebook bindings do not activate consistently on macOS.
        try:
            self.notebook.select(self.notebook.index(f'@{event.x},{event.y}'))
            self.tab_changed()
        except tk.TclError:
            pass

    def build_equalizer(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='Эквалайзер')
        self.tab_keys.append('equalizer')
        fig = Figure(figsize=(9, 1.65), dpi=100, facecolor=BG)
        ax = fig.add_subplot(111)
        self.style_ax(ax)
        ax.set(xscale='log', xlim=(20, 22050), ylim=(-25, 25), xlabel='Частота, Гц', ylabel='Усиление, дБ')
        self.eq_freqs = np.geomspace(20, 22050, 600)
        self.eq_curve, = ax.plot(self.eq_freqs, np.zeros(600), color=ACCENT, lw=1.8)
        fig.subplots_adjust(left=.09, right=.97, top=.90, bottom=.30)
        canvas = FigureCanvasTkAgg(fig, frame)
        canvas.get_tk_widget().pack(fill='x')
        self.canvases['equalizer'] = canvas
        bands = tk.Frame(frame, bg=BG)
        bands.pack(fill='both', expand=True, padx=12)
        self.eq_gains, self.eq_labels = [], []
        for i, freq in enumerate(CENTERS):
            col = tk.Frame(bands, bg=BG)
            col.grid(row=0, column=i, sticky='nsew', padx=3)
            bands.columnconfigure(i, weight=1)
            tk.Label(col, text=f'{freq/1000:g}k' if freq >= 1000 else f'{freq:g}', bg=BG, fg=MUTED, font=('Helvetica', 10)).pack()
            value, label = tk.DoubleVar(value=0), tk.StringVar(value='0 дБ')
            self.eq_gains.append(value)
            self.eq_labels.append(label)
            tk.Scale(col, from_=12, to=-12, resolution=.5, variable=value, orient='vertical', showvalue=False,
                     length=135, sliderlength=15, bg=BG, troughcolor=PANEL, activebackground=ACCENT,
                     bd=0, highlightthickness=0, command=lambda _, j=i: self.eq_changed(j)).pack(fill='y', expand=True)
            tk.Label(col, textvariable=label, bg=BG, fg=ACCENT, font=('Helvetica', 10)).pack()
        bottom = tk.Frame(frame, bg=BG)
        bottom.pack(fill='x', padx=15, pady=8)
        self.eq_preamp, self.eq_volume, self.eq_bypass = tk.DoubleVar(value=-6), tk.DoubleVar(value=85), tk.BooleanVar(value=False)
        tk.Label(bottom, text='Предусиление, дБ', bg=BG, fg=MUTED).pack(side='left')
        tk.Scale(bottom, from_=-24, to=12, resolution=1, variable=self.eq_preamp, orient='horizontal', length=120,
                 bg=BG, fg=FG, troughcolor=PANEL, highlightthickness=0, command=lambda _: self.eq_changed()).pack(side='left', padx=8)
        tk.Label(bottom, text='Громкость, %', bg=BG, fg=MUTED).pack(side='left')
        tk.Scale(bottom, from_=0, to=100, variable=self.eq_volume, orient='horizontal', length=120,
                 bg=BG, fg=FG, troughcolor=PANEL, highlightthickness=0, command=lambda _: self.eq_changed()).pack(side='left', padx=8)
        tk.Checkbutton(bottom, text='Обход', variable=self.eq_bypass, bg=BG, fg=FG, selectcolor=PANEL,
                       activebackground=BG, command=self.eq_changed).pack(side='left', padx=6)
        ttk.Button(bottom, text='Сброс', command=self.reset_equalizer).pack(side='right')
        self.eq_info = tk.StringVar(value='10 полос · ±12 дБ · обработка применяется к прослушиванию и WAV')
        tk.Label(frame, textvariable=self.eq_info, bg=BG, fg=MUTED, font=('Helvetica', 10)).pack(fill='x', padx=15, pady=(0, 6))

    def eq_changed(self, index=None):
        if index is not None:
            self.eq_labels[index].set(f'{self.eq_gains[index].get():+g} дБ')
        self.eq_dirty = True
        if self.eq_after:
            self.root.after_cancel(self.eq_after)
        self.eq_after = self.root.after(180, self.refresh_equalizer)

    def reset_equalizer(self):
        for var, label in zip(self.eq_gains, self.eq_labels):
            var.set(0)
            label.set('0 дБ')
        self.eq_preamp.set(-6)
        self.eq_volume.set(85)
        self.eq_bypass.set(False)
        self.eq_changed()

    def refresh_equalizer(self):
        self.eq_after = None
        if not self.eq_dirty:
            return
        gains = np.array([v.get() for v in self.eq_gains])
        rate = self.result.parameters.sample_rate if self.result is not None else 44100
        db = eq_response(gains, self.eq_freqs, rate) if not self.eq_bypass.get() else np.zeros_like(self.eq_freqs)
        self.eq_curve.set_ydata(db+self.eq_preamp.get())
        self.canvases['equalizer'].draw_idle()
        if self.result is not None:
            restart_at = None
            if self.play_started is not None:
                elapsed = time.monotonic()-self.play_started
                alive = self.player is not None and self.player.poll() is None if sys.platform != 'win32' else True
                if alive and elapsed < len(self.result.audio)/rate:
                    restart_at = elapsed
                self.stop_audio()
            self.listening_audio, safety = apply_equalizer(self.result.audio, gains, rate, self.eq_preamp.get(), self.eq_volume.get()/100, self.eq_bypass.get())
            self.audio_path = write_wav(Path(self.temp.name)/'string.wav', self.listening_audio, rate, normalize=False)
            self.eq_info.set(f'10 полос · ±12 дБ · защита от перегрузки: {20*np.log10(safety):.1f} дБ · настройки действуют при прослушивании')
            if restart_at is not None:
                self.start_playback(restart_at)
        self.eq_dirty = False
        if self.result is not None and self.analysis.get() == 'После эквалайзера':
            self.redraw_spectral()

    def redraw_spectral(self):
        if self.result is None:
            return
        processed = self.analysis.get() == 'После эквалайзера'
        if processed and self.eq_dirty:
            self.refresh_equalizer()
            return
        signal = self.listening_audio if processed else self.result.audio
        p = self.result.parameters
        freq, mag = spectrum(signal, p.sample_rate)
        db = 20*np.log10(np.maximum(mag/max(np.max(mag), 1e-30), 1e-6))
        ax = self.axes['spectrum']
        ax.clear()
        self.style_ax(ax)
        ax.plot(freq, db, color=ACCENT, lw=.9)
        for n in range(1, 17):
            ax.axvline(n*self.frequencies[0], color='#f6bd69', alpha=.25, lw=.8)
        ax.set(xlabel='Частота, Гц', ylabel='Уровень, дБ относительно пика', xlim=(0, min(16000, p.sample_rate/2)), ylim=(-100, 3))
        ax.text(.98, .95, ('После EQ' if processed else 'Исходный сигнал')+' · линии: n × f₁', transform=ax.transAxes, ha='right', color=MUTED, fontsize=9)
        t, f, z = spectrogram(signal, p.sample_rate)
        ax = self.axes['spectrogram']
        ax.clear()
        self.style_ax(ax)
        im = ax.pcolormesh(t, f, z, cmap='magma', vmin=-80, vmax=0, shading='auto')
        ax.set(xlabel='Время, с', ylabel='Частота, Гц', ylim=(0, min(12000, p.sample_rate/2)))
        # Explicit legend keeps the colour scale meaningful without repeatedly
        # creating colourbar axes when a slider changes.
        ax.text(.98, .96, 'Цвет: −80…0 дБ от максимума', transform=ax.transAxes, ha='right', color='white', fontsize=9)
        self.canvases['spectrum'].draw_idle()
        self.canvases['spectrogram'].draw_idle()
        self.tab_changed()

    def style_ax(self, ax):
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        for spine in ax.spines.values():
            spine.set_color('#29364b')
        ax.grid(alpha=.13, color=MUTED)

    def add_slider(self, key, label, lo, hi, resolution, default):
        v = tk.DoubleVar(value=default)
        self.vars[key] = v
        title = tk.StringVar()
        self.labels[key] = (title, label)
        tk.Label(self.controls, textvariable=title, bg=PANEL, fg=MUTED, font=('Helvetica', 10)).pack(anchor='w', padx=20, pady=(7, 0))
        tk.Scale(self.controls, from_=lo, to=hi, resolution=resolution, variable=v, orient='horizontal',
                 showvalue=False, bg=PANEL, fg=FG, troughcolor=BG, activebackground=ACCENT,
                 highlightthickness=0, bd=0, sliderlength=16,
                 command=lambda _: self.slider_changed(key)).pack(fill='x', padx=18)
        self.slider_changed(key, mark=False)

    def add_choice(self, label, variable, values):
        tk.Label(self.controls, text=label, bg=PANEL, fg=MUTED, font=('Helvetica', 10)).pack(anchor='w', padx=20, pady=(8, 3))
        c = ttk.Combobox(self.controls, textvariable=variable, values=values, state='readonly')
        c.pack(fill='x', padx=20)
        c.bind('<<ComboboxSelected>>', lambda _: self.dirty())

    def slider_changed(self, key, mark=True):
        v = self.vars[key].get()
        title, label = self.labels[key]
        title.set(f'{label}   {v:g}')
        if mark:
            self.dirty()

    def dirty(self):
        if self.result is not None and not self.busy:
            self.status.set('Параметры изменены. Нажмите «Рассчитать»; показан предыдущий результат.')

    def load_preset(self):
        p = PRESETS[self.preset.get()]
        values = dict(length=p.length, tension=p.tension, diameter=p.core_diameter*1000,
                      mass=p.linear_density*1000, amplitude=p.amplitude*1000, pluck=p.pluck*100,
                      stiffness_scale=p.stiffness_scale, gamma0=p.gamma0, height=p.fret_height*1000)
        for key, value in values.items():
            self.vars[key].set(value)
            self.slider_changed(key, mark=False)
        self.frets.set(False)
        self.dirty()

    def parameters(self):
        v = {k: var.get() for k, var in self.vars.items()}
        return Parameters(length=v['length'], tension=v['tension'], core_diameter=v['diameter']/1000,
                          linear_density=v['mass']/1000, amplitude=v['amplitude']/1000, pluck=v['pluck']/100,
                          stiffness_scale=v['stiffness_scale'], gamma0=v['gamma0'], fret_height=v['height']/1000,
                          frets=self.frets.get(), nodes=round(v['nodes']), oversample=round(v['oversample']),
                          duration=v['duration'], hammer_speed=v['hammer_speed'],
                          method='newmark' if self.method.get() == 'Ньюмарк' else 'explicit',
                          excitation='pluck' if self.excitation.get() == 'Щипок' else 'hammer').validate()

    def calculate(self):
        if self.busy:
            return
        try:
            p = self.parameters()
        except ValueError as e:
            self.status.set(str(e))
            return
        self.busy = True
        self.compute_button.configure(state='disabled')
        self.status.set('Считаю… Первый запуск компилирует методы и может занять до минуты.')
        def worker():
            try:
                start = time.perf_counter()
                r = simulate(p)
                frequencies, _ = qr_frequencies(p)
                sp = spectrum(r.audio, p.sample_rate)
                stft = spectrogram(r.audio, p.sample_rate)
                self.messages.put(('result', (r, frequencies, sp, stft, time.perf_counter()-start)))
            except Exception as e:
                self.messages.put(('error', str(e)))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            kind, payload = self.messages.get_nowait()
            self.busy = False
            self.compute_button.configure(state='normal')
            if kind == 'error':
                self.status.set('Ошибка расчёта: '+payload)
            else:
                try:
                    self.show_result(*payload)
                except Exception as e:
                    self.status.set('Ошибка отображения: '+str(e))
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def show_result(self, r, frequencies, sp, stft, elapsed):
        self.stop_audio()
        self.result = r
        self.frequencies = frequencies
        p = r.parameters
        self.audio_path = write_wav(Path(self.temp.name)/'string.wav', r.audio, p.sample_rate)
        self.summary.set(f'f₁ = {frequencies[0]:.2f} Гц    ·    B = {p.B:.3g}    ·    шаг {r.dt*1e6:.2f} мкс    ·    {p.nodes} узлов')
        self.string_ax.set_xlim(0, p.length)
        scale = max(np.max(np.abs(r.frames))*1000*1.2, p.fret_height*1200 if p.frets else 0, .1)
        self.string_ax.set_ylim(-scale, scale)
        xpos, _, _ = fret_geometry(p)
        self.fret_points.set_data(xpos, np.full(len(xpos), -p.fret_height*1000))
        for ax in self.axes.values():
            ax.clear()
            self.style_ax(ax)
        freq, mag = sp
        db = 20*np.log10(np.maximum(mag/max(np.max(mag), 1e-30), 1e-6))
        ax = self.axes['spectrum']
        ax.plot(freq, db, color=ACCENT, lw=.9)
        for n in range(1, 17):
            ax.axvline(n*frequencies[0], color='#f6bd69', alpha=.25, lw=.8)
        ax.set(xlabel='Частота, Гц', ylabel='Уровень, дБ относительно пика', xlim=(0, min(16000, p.sample_rate/2)), ylim=(-100, 3))
        ax.text(.98, .95, 'Жёлтые линии: n × f₁', transform=ax.transAxes, ha='right', color=MUTED, fontsize=10)
        t, f, z = stft
        ax = self.axes['spectrogram']
        ax.pcolormesh(t, f, z, cmap='magma', vmin=-80, vmax=0, shading='auto')
        ax.set(xlabel='Время, с', ylabel='Частота, Гц', ylim=(0, min(12000, p.sample_rate/2)))
        count = min(16, len(frequencies))
        n = np.arange(1, count+1)
        physical = p.frequencies(count)
        ax = self.axes['modes']
        ax.plot(n, physical/(n*physical[0]), 'o-', color=ACCENT, label='Точная непрерывная модель')
        ax.plot(n, frequencies[:count]/(n*frequencies[0]), '.--', color='#f6bd69', label='QR: пространственная сетка')
        predicted = np.arctan(np.pi*frequencies*r.dt)/(np.pi*r.dt) if p.method == 'newmark' else np.arcsin(np.clip(np.pi*frequencies*r.dt, 0, 1))/(np.pi*r.dt)
        measured = []
        for value in predicted[:count]:
            measured.append(peak_frequency(freq, mag, value, radius=max(8, frequencies[0]*.15)) if value < p.sample_rate*.45 else np.nan)
        measured = np.array(measured)
        ax.plot(n, measured/(n*measured[0]), 'x', color='#fc7982', label='Пики звукового спектра*')
        ax.set(xlabel='Номер моды n', ylabel='fₙ / (n f₁)')
        leg = ax.legend(facecolor=PANEL, labelcolor=FG, fontsize=9)
        ax.text(.02, .04, '*Слабые или отсутствующие моды не дают надёжной оценки', transform=ax.transAxes, color=MUTED, fontsize=8)
        ax = self.axes['energy']
        ax.plot(r.times, r.energies, color=ACCENT)
        ax.set(xlabel='Время, с', ylabel='Энергия струны и контакта, Дж')
        for canvas in self.canvases.values():
            canvas.draw_idle()
        self.eq_dirty = True
        self.refresh_equalizer()
        self.animation, self.frame_clock = True, time.monotonic()
        for button in (self.play_button, self.save_button, self.anim_button):
            button.configure(state='normal')
        self.anim_button.configure(text='⏸ Анимация')
        contact_text = f' · проникновение {r.max_penetration*1e6:.1f} мкм' if p.frets else ''
        self.status.set(f'Готово за {elapsed:.2f} с{contact_text}. Эквалайзер применяется к прослушиванию и WAV. Анимация замедлена ×100. Корпус инструмента не моделируется.')

    def animate(self):
        if self.animation and self.result is not None:
            r = self.result
            elapsed = (time.monotonic()-self.frame_clock)*.01
            t = elapsed % max(r.times[-1], 1e-9)
            idx = min(np.searchsorted(r.times, t), len(r.times)-1)
            x = np.linspace(0, r.parameters.length, r.parameters.nodes)
            y = np.pad(r.frames[idx]*1000, 1)
            self.string_line.set_data(x, y)
            pos, _, _ = fret_geometry(r.parameters)
            vals = np.interp(pos, x, y)
            active = vals < -r.parameters.fret_height*1000
            self.hit_points.set_data(pos[active], vals[active])
            self.time_text.set_text(f't = {r.times[idx]:.4f} с    ·    замедление ×100')
            self.string_canvas.draw_idle()
        self.root.after(30, self.animate)

    def toggle_animation(self):
        self.animation = not self.animation
        self.anim_button.configure(text='⏸ Анимация' if self.animation else '▶ Анимация')

    def play(self):
        if self.result is None:
            return
        self.stop_audio()
        self.refresh_equalizer()
        self.start_playback(0)

    def start_playback(self, offset=0):
        rate = self.result.parameters.sample_rate
        start = round(offset*rate)
        if start >= len(self.listening_audio)-32:
            return
        self.play_counter += 1
        # Distinct files avoid overwriting an audio file a player is reading.
        path = write_wav(Path(self.temp.name)/f'play_{self.play_counter}.wav', self.listening_audio[start:], rate, normalize=False)
        self.play_started = time.monotonic()-offset
        try:
            if sys.platform == 'darwin':
                self.player = subprocess.Popen(['afplay', str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif sys.platform == 'win32':
                import winsound
                winsound.PlaySound(str(path), winsound.SND_ASYNC)
            else:
                import shutil
                command = shutil.which('paplay') or shutil.which('aplay')
                if not command:
                    raise RuntimeError('Установите paplay/aplay или сохраните WAV и откройте его плеером')
                self.player = subprocess.Popen([command, str(path)])
        except Exception as e:
            self.play_started = None
            self.status.set('Прослушивание: '+str(e))

    def stop_audio(self):
        if self.player is not None and self.player.poll() is None:
            self.player.terminate()
        self.player = None
        self.play_started = None
        if sys.platform == 'win32':
            import winsound
            winsound.PlaySound(None, 0)

    def save(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension='.wav', filetypes=[('WAV audio', '*.wav')], initialfile='string.wav')
        if path:
            try:
                self.refresh_equalizer()
                write_wav(path, self.listening_audio, self.result.parameters.sample_rate, normalize=False)
                settings = asdict(self.result.parameters)
                settings['equalizer'] = dict(gains_db=[v.get() for v in self.eq_gains], preamp_db=self.eq_preamp.get(),
                                             volume=self.eq_volume.get()/100, bypass=self.eq_bypass.get())
                Path(path).with_suffix('.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2))
                self.status.set('Сохранены звук и JSON с параметрами: '+path)
            except OSError as e:
                messagebox.showerror('Не удалось сохранить', str(e))

    def close(self):
        self.stop_audio()
        self.animation = False
        if self.eq_after:
            self.root.after_cancel(self.eq_after)
        self.temp.cleanup()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = StringProject(root)
    root.after(300, app.calculate)
    root.mainloop()


if __name__ == '__main__':
    main()
