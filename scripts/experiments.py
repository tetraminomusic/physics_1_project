"""Reproduce every report figure and all numerical tables.

Run: .venv/bin/python -m scripts.experiments
All randomness is seeded. No library solvers are used by the simulation.
"""
from dataclasses import replace, asdict
from pathlib import Path
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from string_project.model import *
from string_project.simulation import simulate, _integrate
from string_project.numerics import fft, dft, inverse_iteration
from string_project.audio import spectrum, spectrogram, peak_frequency, write_wav

OUT = Path(__file__).resolve().parents[1]/'output'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.grid': True,
                     'grid.alpha': .2, 'figure.constrained_layout.use': True})
COLORS = ['#168a80', '#d48621', '#4765ba', '#b24769']


def save(fig, name):
    fig.savefig(OUT/'figures'/f'{name}.png', dpi=175)
    plt.close(fig)


def slope_triangle(ax, x, y, order, factor=2):
    ax.plot([x, x*factor, x*factor, x], [y, y, y*factor**order, y], color='0.4', lw=1)
    ax.text(x*factor*1.05, y*factor**(order/2), f'p = {order}', fontsize=9)


def fit_b(frequencies, count=10):
    # Own two-parameter least squares for y=a+b*n²; B=b/a.
    n = np.arange(1, count+1)
    x, y = n*n, (np.asarray(frequencies[:count])/n)**2
    slope = np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
    intercept = y.mean()-slope*x.mean()
    return float(slope/intercept)


def empirical_stable(p):
    """Actually integrate highest grid mode, without the public CFL guard."""
    k, c, dx = operators(p)
    n = p.nodes-1
    u = 1e-8*np.sin(np.pi*(n-1)*np.arange(1, n)/n)
    try:
        r = _integrate(k, c, u, np.zeros_like(u), 1/44100, 1500, 10,
                       np.empty(0, dtype=np.int64), np.empty(0), p.fret_height,
                       p.fret_stiffness, p.mu*dx, p.tension, p.ei, dx, False)
        return bool(np.max(np.abs(r[1])) < 1.01e-8)
    except RuntimeError:
        return False


def run():
    for d in ['figures', 'audio', 'data', 'pdf']:
        (OUT/d).mkdir(parents=True, exist_ok=True)
    summary = {'presets': {}, 'convergence': {}, 'stability': {}, 'B_fits': [], 'contact': {}}
    print('1/8: convergence, energy and eigenmodes', flush=True)
    ns = [51, 101, 201, 301]
    errors = []
    for nodes in ns:
        p = replace(Parameters(), nodes=nodes)
        freq, _ = qr_frequencies(p)
        errors.append(abs(freq[4]/p.frequencies(5)[4]-1))
    hs = 1/(np.array(ns)-1)
    order = float(np.log(errors[1]/errors[2])/np.log(hs[1]/hs[2]))
    summary['convergence']['space_order_mode5'] = order
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(hs, errors, 'o-', color=COLORS[0], label='5-я мода, QR')
    slope_triangle(ax, .004, .0004, 2)
    ax.set(xlabel='Безразмерный шаг Δx/L', ylabel='Относительная ошибка частоты')
    ax.legend()
    save(fig, 'space_convergence')
    fig, ax = plt.subplots(figsize=(7, 4))
    costs = []
    for method, color in zip(['newmark', 'explicit'], COLORS):
        errs, dts = [], []
        for os in [1, 2, 4, 8, 16]:
            p = replace(Parameters(), nodes=51, duration=.01, oversample=os, method=method, gamma0=0, gamma1=0)
            x = np.arange(1, p.nodes-1)/(p.nodes-1)
            shape = .001*np.sin(3*np.pi*x)
            r = simulate(p, frame_rate=100, initial=(shape, np.zeros_like(shape)))
            omega = 2*np.pi*discrete_frequencies(p)[2]
            errs.append(float(np.max(np.abs(r.frames[-1]-shape*np.cos(omega*r.times[-1])))/.001))
            dts.append(r.dt)
            timings = []
            for _ in range(3):
                start = time.perf_counter()
                simulate(p, frame_rate=100, initial=(shape, np.zeros_like(shape)))
                timings.append(time.perf_counter()-start)
            costs.append(dict(method=method, oversample=os, steps=round(p.duration*44100)*os,
                              error=errs[-1], seconds=float(np.median(timings))))
        summary['convergence'][method+'_time_order'] = float(np.log2(errs[-2]/errs[-1]))
        ax.loglog(dts, errs, 'o-', color=color, label=method)
    slope_triangle(ax, 3e-6, .0003, 2)
    ax.set(xlabel='Шаг времени, с', ylabel='Ошибка смещения / начальная амплитуда')
    ax.legend()
    save(fig, 'time_convergence')
    summary['accuracy_cost'] = costs
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, color in zip(['newmark', 'explicit'], COLORS):
        rows = [row for row in costs if row['method'] == method]
        ax.loglog([row['seconds'] for row in rows], [row['error'] for row in rows], 'o-', label=method, color=color)
    slope_triangle(ax, .0008, .002, -2)
    ax.set(xlabel='Медианное время полного расчёта, с; 3 повтора', ylabel='Ошибка смещения / начальная амплитуда')
    ax.legend()
    save(fig, 'accuracy_cost')
    p = replace(Parameters(), duration=.3, gamma0=0, gamma1=0)
    energy = simulate(p)
    drift = energy.energies/energy.energies[0]-1
    summary['energy_max_relative_drift'] = float(np.max(np.abs(drift)))
    k, _, _ = operators(p)
    freqs, _ = qr_frequencies(p)
    val, vector, res = inverse_iteration(*k, (2*np.pi*freqs[0])**2)
    summary['inverse_iteration_residual'] = res
    pc = replace(p, pluck=.5)
    u, _ = initial_state(pc)
    modes = np.sin(np.pi*np.outer(np.arange(1, pc.nodes-1)/(pc.nodes-1), np.arange(1, pc.nodes-1)))
    co = modes.T@u
    summary['even_modes_relative_max'] = float(np.max(np.abs(co[1::2]))/np.max(np.abs(co)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(energy.times, drift, color=COLORS[0])
    ax.set(xlabel='Время, с', ylabel='E(t)/E(0) − 1', title='Ньюмарк: без затухания и контакта')
    save(fig, 'energy')

    print('2/8: explicit stability (direct high-mode experiments)', flush=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, base), color in zip(PRESETS.items(), COLORS):
        valid = [n for n in range(5, 501) if 1/44100 < explicit_limit(replace(base, nodes=n))]
        maximum = max(valid) if valid else None
        checks = {}
        for nodes in ([maximum-1, maximum, maximum+1] if maximum else [5]):
            checks[str(nodes)] = empirical_stable(replace(base, nodes=nodes, gamma0=0, gamma1=0))
        summary['stability'][name] = {'max_nodes_at_44100': maximum, 'empirical_neighbours': checks}
        ns_plot = np.arange(50, 301)
        dtlimits = [explicit_limit(replace(base, nodes=int(n)))*1e6 for n in ns_plot]
        ax.plot(ns_plot, dtlimits, label=name, color=color)
        summary['presets'][name] = dict(f1=float(base.frequencies(1)[0]), B=base.B, mu=base.mu)
    ax.axhline(1e6/44100, ls='--', color='0.3', label='Шаг звука 44 100 Гц')
    ax.set(xlabel='Число узлов с концами', ylabel='Предельный шаг, мкс', ylim=(0, 65))
    ax.legend(fontsize=9)
    save(fig, 'stability')

    print('3/8: temporal dispersion and B (recorded signals)', flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    bp = replace(PRESETS['Рояль · середина'], nodes=301, gamma0=0, gamma1=0, duration=.7, pluck=.237)
    qr, _ = qr_frequencies(bp)
    physical = bp.frequencies(20)
    n = np.arange(1, 17)
    axes[0].plot(n, physical[:16]/(n*physical[0]), 'k-', label='Точная формула')
    axes[0].plot(n, qr[:16]/(n*qr[0]), '--', color=COLORS[0], label='QR, 301 узел')
    for method, os, color in [('newmark', 1, COLORS[1]), ('newmark', 4, COLORS[2]), ('newmark', 16, COLORS[3]), ('explicit', 16, '#777777')]:
        p = replace(bp, method=method, oversample=os)
        if method == 'explicit' and 1/(44100*os) >= explicit_limit(p):
            continue
        t = time.perf_counter()
        r = simulate(p)
        freq, mag = spectrum(r.audio, 44100, pad=2)
        predicted = np.arctan(np.pi*qr*r.dt)/(np.pi*r.dt) if method == 'newmark' else np.arcsin(np.pi*qr*r.dt)/(np.pi*r.dt)
        measured = np.array([peak_frequency(freq, mag, fn, radius=qr[0]*.18) for fn in predicted[:16]])
        row = dict(method=method, oversample=os, B_physical=p.B, B_QR=fit_b(qr), B_spectrum=fit_b(measured),
                   maximum_peak_error_hz=float(np.max(np.abs(measured-predicted[:16]))), seconds=time.perf_counter()-t)
        summary['B_fits'].append(row)
        axes[0].plot(n, measured/(n*measured[0]), '.', color=color, label=f'{method}, ×{os}')
        axes[1].plot(n, 1200*np.log2(predicted[:16]/qr[:16]), '.-', color=color, label=f'{method}, ×{os}')
    axes[0].set(xlabel='Номер моды n', ylabel='fₙ / (n f₁)', title='Пространственная и временная ошибки')
    axes[1].set(xlabel='Номер моды n', ylabel='Временной сдвиг, центы', title='Относительно QR той же сетки')
    for ax in axes:
        ax.legend(fontsize=8)
    save(fig, 'dispersion')
    # Spatial bias in weak inharmonicity is a central limitation, not hidden.
    summary['guitar_B_grid'] = []
    for nodes in [101, 201, 301]:
        pg = replace(Parameters(), nodes=nodes)
        f, _ = qr_frequencies(pg)
        summary['guitar_B_grid'].append({'nodes': nodes, 'B_physical': pg.B, 'B_QR_fit': fit_b(f)})
    p201, p301 = replace(Parameters(), nodes=201), replace(Parameters(), nodes=301)
    f201, _ = qr_frequencies(p201)
    f301, _ = qr_frequencies(p301)
    ratio = (300/200)**2
    richardson = (ratio*f301[:10]-f201[:10])/(ratio-1)
    summary['guitar_B_richardson'] = fit_b(richardson)

    print('4/8: windows and own FFT timing', flush=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    window_data = {}
    lengths = [.05, .1, .25, .5, 1.0]
    for window, interpolate, color in [('rect', False, COLORS[0]), ('rect', True, COLORS[1]), ('hann', False, COLORS[2]), ('hann', True, COLORS[3])]:
        errors = []
        for duration in lengths:
            t = np.arange(round(duration*44100))/44100
            signal = np.sin(2*np.pi*440.37*t+.33)
            f, mag = spectrum(signal, window=window)
            errors.append(abs(peak_frequency(f, mag, 440.37, radius=35, interpolate=interpolate)-440.37))
        key = window+('_interpolated' if interpolate else '_bin')
        window_data[key] = errors
        ax.loglog(lengths, np.maximum(errors, 1e-7), 'o-', color=color, label=key)
    slope_triangle(ax, .06, .05, -1)
    ax.set(xlabel='Длительность записи, с', ylabel='Ошибка частоты, Гц', title='Тестовый тон 440.37 Гц; нулевая добивка до 2ᵏ')
    ax.legend(fontsize=9)
    save(fig, 'windows')
    summary['window_experiment'] = {'durations': lengths, **window_data}
    timings = []
    fft(np.ones(32))
    for size in [64, 128, 256, 512, 1024]:
        x = np.random.default_rng(size).normal(size=size)
        row = {'size': size}
        for label, method in [('fft', fft), ('dft', dft)]:
            method(x)
            trials = []
            for _ in range(3):
                t = time.perf_counter()
                method(x)
                trials.append(time.perf_counter()-t)
            row[label+'_seconds'] = float(np.median(trials))
        row['max_error'] = float(np.max(np.abs(fft(x)-dft(x))))
        timings.append(row)
    summary['fft_timings'] = timings
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog([r['size'] for r in timings], [r['fft_seconds'] for r in timings], 'o-', label='Своё БПФ', color=COLORS[0])
    ax.loglog([r['size'] for r in timings], [r['dft_seconds'] for r in timings], 'o-', label='Прямое ДПФ', color=COLORS[1])
    slope_triangle(ax, 180, .002, 2)
    ax.set(xlabel='Число отсчётов', ylabel='Медианное время, с; 3 повтора')
    ax.legend()
    save(fig, 'fft_timing')

    print('5/8: point of pluck and instrument inharmonicity', flush=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for xi, color in zip([.2, 1/3, .5], COLORS):
        p = replace(Parameters(), pluck=xi)
        u, _ = initial_state(p)
        co = modes.T@u
        ax.plot(np.arange(1, 21), np.abs(co[:20])/max(np.max(np.abs(co)), 1e-30), 'o-', color=color, label=f'x₀/L = {xi:.3f}')
    ax.set(xlabel='Номер моды', ylabel='Амплитуда / максимальная амплитуда')
    ax.legend()
    save(fig, 'pluck')
    fig, ax = plt.subplots(figsize=(7, 4))
    n = np.arange(1, 17)
    for (name, p), color in zip(PRESETS.items(), COLORS):
        f = p.frequencies(16)
        ax.plot(n, 1200*np.log2(f/(n*f[0])), 'o-', color=color, label=f'{name}, B={p.B:.2g}')
    ax.set(xlabel='Номер обертона', ylabel='Отклонение от n × f₁, центы')
    ax.legend(fontsize=9)
    save(fig, 'inharmonicity')

    print('6/8: nonlinear fret contact and convergence', flush=True)
    contact_results = []
    for os in [2, 4, 8, 16]:
        p = replace(Parameters(), frets=True, duration=.08, amplitude=.004, gamma0=0, gamma1=0, oversample=os)
        r = simulate(p)
        contact_results.append(dict(oversample=os, maximum_energy_error=float(np.max(np.abs(r.energies/r.energies[0]-1))),
                                    max_penetration_m=r.max_penetration, newton_iterations=r.newton_iterations, newton_residual=r.newton_residual))
    summary['contact']['convergence'] = contact_results
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(r.times, r.energies/r.energies[0]-1, color=COLORS[0])
    axes[0].set(xlabel='Время, с', ylabel='E/E₀ − 1', title='Нелинейный контакт: ×16')
    steps = 1/(44100*np.array([row['oversample'] for row in contact_results]))
    errs = [row['maximum_energy_error'] for row in contact_results]
    axes[1].loglog(steps, errs, 'o-', color=COLORS[1])
    slope_triangle(axes[1], 2e-6, .0002, 2)
    axes[1].set(xlabel='Шаг времени, с', ylabel='Максимальная ошибка энергии')
    save(fig, 'contact_convergence')

    print('7/8: WAV examples, spectra and spectrogram', flush=True)
    examples = []
    for name, kw in [('guitar_pluck', {}), ('guitar_center', {'pluck': .5}),
                     ('guitar_frets', {'frets': True, 'amplitude': .004}),
                     ('guitar_strong_clean', {'amplitude': .004}),
                     ('guitar_hammer', {'excitation': 'hammer'}),
                     ('piano_middle', {'base': PRESETS['Рояль · середина']})]:
        base = kw.pop('base', Parameters())
        p = replace(base, duration=2, **kw)
        r = simulate(p)
        write_wav(OUT/'audio'/f'{name}.wav', r.audio)
        (OUT/'data'/f'{name}.json').write_text(json.dumps(asdict(p), ensure_ascii=False, indent=2))
        examples.append((name, r))
    clean, buzz = examples[3][1], examples[2][1]
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, r, color in [('Без ладов', clean, COLORS[0]), ('С ладами', buzz, COLORS[1])]:
        f, a = spectrum(r.audio)
        # Common physical reference; do not normalize both spectra separately.
        ref = max(np.max(spectrum(clean.audio)[1]), 1e-30)
        ax.plot(f, 20*np.log10(np.maximum(a/ref, 1e-7)), lw=.7, label=name, color=color)
    ax.set(xlabel='Частота, Гц', ylabel='Уровень, дБ; общая опорная сила', xlim=(0, 14000), ylim=(-90, 25))
    ax.legend()
    save(fig, 'fret_spectrum')
    t, f, z = spectrogram(buzz.audio)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.pcolormesh(t, f, z, vmin=-80, vmax=0, cmap='magma', shading='auto')
    ax.set(xlabel='Время, с', ylabel='Частота, Гц', ylim=(0, 14000))
    fig.colorbar(im, ax=ax, label='дБ относительно максимума STFT')
    save(fig, 'spectrogram')
    fig, ax = plt.subplots(figsize=(8, 4))
    selected = np.argmin(abs(buzz.times-.002))
    x = np.linspace(0, buzz.parameters.length, buzz.parameters.nodes)
    ax.plot(x, np.pad(buzz.frames[selected], 1)*1000, color=COLORS[0], label=f't={buzz.times[selected]:.4f} с')
    pos, _, _ = fret_geometry(buzz.parameters)
    ax.plot(pos, np.full(len(pos), -buzz.parameters.fret_height*1000), '|', color=COLORS[1], ms=12, label='Лады')
    ax.set(xlabel='Координата, м', ylabel='Смещение, мм')
    ax.legend()
    save(fig, 'string')
    summary['contact']['audio_penetration_m'] = buzz.max_penetration
    summary['contact']['audio_max_newton_iterations'] = buzz.newton_iterations
    summary['contact']['highband_force_ratio'] = float(np.sum(spectrum(buzz.audio)[1][spectrum(buzz.audio)[0] > 6000]**2)/np.sum(spectrum(clean.audio)[1][spectrum(clean.audio)[0] > 6000]**2))
    print('8/8: save measured results', flush=True)
    (OUT/'data'/'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    run()
