"""Regenerate numeric series for editable native PowerPoint charts."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
from string_project.model import Parameters, PRESETS, qr_frequencies, explicit_limit, initial_state
from string_project.simulation import simulate
from string_project.audio import spectrum, peak_frequency

ROOT = Path(__file__).resolve().parents[1]


def series(name, x, y):
    return dict(name=name, xValues=np.asarray(x).tolist(), values=np.asarray(y).tolist())


def main():
    r = json.loads((ROOT/'output'/'data'/'results.json').read_text())
    charts = {}
    n = np.arange(1, 17)
    charts['inharmonicity'] = dict(xTitle='Номер обертона n', yTitle='Отклонение от n·f₁, центы', series=[])
    for name, p in PRESETS.items():
        f = p.frequencies(16)
        charts['inharmonicity']['series'].append(series(name, n, 1200*np.log2(f/(n*f[0]))))
    h, err = [], []
    for nodes in [51, 101, 201, 301]:
        p = replace(Parameters(), nodes=nodes)
        qr, _ = qr_frequencies(p)
        h.append(1/(nodes-1))
        err.append(abs(qr[4]/p.frequencies(5)[4]-1))
    charts['space_convergence'] = dict(xTitle='log₁₀(Δx/L)', yTitle='log₁₀ относительной ошибки', series=[series('5-я мода, QR; наклон 2', np.log10(h), np.log10(err))])
    charts['time_convergence'] = dict(xTitle='log₁₀(Δt, с)', yTitle='log₁₀ нормированной ошибки', series=[])
    charts['accuracy_cost'] = dict(xTitle='log₁₀ времени расчёта, с', yTitle='log₁₀ нормированной ошибки', series=[])
    for method in ['newmark', 'explicit']:
        rows = [row for row in r['accuracy_cost'] if row['method'] == method]
        name = 'Ньюмарк' if method == 'newmark' else 'Явная схема'
        charts['time_convergence']['series'].append(series(name, np.log10([1/(44100*row['oversample']) for row in rows]), np.log10([row['error'] for row in rows])))
        charts['accuracy_cost']['series'].append(series(name, np.log10([row['seconds'] for row in rows]), np.log10([row['error'] for row in rows])))
    energy = simulate(replace(Parameters(), duration=.3, gamma0=0, gamma1=0))
    charts['energy'] = dict(xTitle='Время, с', yTitle='(E/E₀ − 1) × 10¹⁴', series=[series('Ньюмарк без потерь и контакта', energy.times[::3], (energy.energies/energy.energies[0]-1)[::3]*1e14)])
    x = np.arange(50, 301, 5)
    charts['stability'] = dict(xTitle='Число узлов с концами', yTitle='Предельный шаг, мкс', yMin=0, yMax=65, series=[])
    for name, p in PRESETS.items():
        charts['stability']['series'].append(series(name, x, [explicit_limit(replace(p, nodes=int(nx)))*1e6 for nx in x]))
    charts['stability']['series'].append(series('44 100 Гц', x, np.full(len(x), 1e6/44100)))
    p = replace(PRESETS['Рояль · середина'], nodes=301, gamma0=0, gamma1=0, duration=.7, pluck=.237)
    qr, _ = qr_frequencies(p)
    physical = p.frequencies(16)
    charts['dispersion'] = dict(xTitle='Номер моды n', yTitle='fₙ / (n f₁)', series=[series('Непрерывная формула', n, physical/(n*physical[0])), series('QR, 301 узел', n, qr[:16]/(n*qr[0]))])
    for method, factor in [('newmark', 1), ('newmark', 4), ('newmark', 16), ('explicit', 16)]:
        run = simulate(replace(p, method=method, oversample=factor))
        f, a = spectrum(run.audio, pad=2)
        expected = np.arctan(np.pi*qr*run.dt)/(np.pi*run.dt) if method == 'newmark' else np.arcsin(np.pi*qr*run.dt)/(np.pi*run.dt)
        measured = np.array([peak_frequency(f, a, value, radius=qr[0]*.18) for value in expected[:16]])
        charts['dispersion']['series'].append(series(('Ньюмарк' if method == 'newmark' else 'Явная')+f' ×{factor}', n, measured/(n*measured[0])))
    p = Parameters()
    modes = np.sin(np.pi*np.outer(np.arange(1,p.nodes-1)/(p.nodes-1), np.arange(1,p.nodes-1)))
    charts['pluck'] = dict(xTitle='Номер моды n', yTitle='Нормированная амплитуда', series=[])
    for pos in [.2, 1/3, .5]:
        u, _ = initial_state(replace(p, pluck=pos))
        co = abs(modes.T@u)
        charts['pluck']['series'].append(series(f'x₀/L = {pos:.3f}', np.arange(1, 21), co[:20]/max(co)))
    rows = r['contact']['convergence']
    charts['contact_convergence'] = dict(xTitle='log₁₀(Δt, с)', yTitle='log₁₀ ошибки энергии', series=[series('Нелинейный контакт', np.log10([1/(44100*row['oversample']) for row in rows]), np.log10([row['maximum_energy_error'] for row in rows]))])
    clean = simulate(replace(p, duration=2, amplitude=.004))
    buzz = simulate(replace(p, duration=2, amplitude=.004, frets=True))
    ref = max(spectrum(clean.audio)[1])
    charts['fret_spectrum'] = dict(xTitle='Частота, Гц', yTitle='дБ; общая опорная сила', xMin=0, xMax=14000, yMin=-90, yMax=25, series=[])
    for label, run in [('Без ладов', clean), ('С ладами', buzz)]:
        f, a = spectrum(run.audio)
        db = 20*np.log10(np.maximum(a/ref,1e-7))
        # Max pooling preserves spectral peaks while keeping chart edit data small.
        xs, ys = [], []
        for left in range(0, 14000, 20):
            idx = np.flatnonzero((f >= left)&(f < left+20))
            k = idx[np.argmax(db[idx])]
            xs.append(float(f[k])); ys.append(float(db[k]))
        charts['fret_spectrum']['series'].append(series(label, xs, ys))
    out = ROOT/'tmp'/'editable'/'charts.json'
    out.write_text(json.dumps(charts, ensure_ascii=False, indent=2))
    print('Saved', len(charts), 'native chart models')


if __name__ == '__main__': main()
