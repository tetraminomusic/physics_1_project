"""Time-domain finite-difference solver, including implicit Hertz contact."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
from numba import njit
from .model import Parameters, operators, initial_state, fret_geometry, explicit_limit
from .numerics import band_mv, band_factor, band_solve, decimate


@njit(cache=True)
def contact(u, left, frac, height, kf, mass):
    n = len(u)
    force, td, te = np.zeros(n), np.zeros(n), np.zeros(n-1)
    potential, penetration, active = 0.0, 0.0, 0
    for j in range(len(left)):
        a, b = left[j], left[j]+1
        wa, wb = 1-frac[j], frac[j]
        pos = (wa*u[a] if a >= 0 else 0.0)+(wb*u[b] if b < n else 0.0)
        pen = max(-pos-height, 0.0)
        if pen > 0:
            active += 1
            penetration = max(penetration, pen)
            fj = kf*pen**1.5
            tangent = 1.5*kf*np.sqrt(pen)/mass
            potential += .4*kf*pen**2.5
            if a >= 0:
                force[a] += wa*fj/mass
                td[a] += tangent*wa*wa
            if b < n:
                force[b] += wb*fj/mass
                td[b] += tangent*wb*wb
            if a >= 0 and b < n:
                te[a] += tangent*wa*wb
    return force, td, te, potential, penetration, active


@njit(cache=True, nogil=True)
def _integrate(k, c, u, v, dt, steps, stride, left, frac, height, kf, mass, tension, ei, dx, implicit):
    d, e, f = k
    cd, ce, cf = c
    q = dt*dt/4
    base_d, base_e, base_f = 1+dt/2*cd+q*d, dt/2*ce+q*e, q*f
    linear_fact = band_factor(base_d, base_e, base_f)
    explicit_fact = band_factor(1+dt/2*cd, dt/2*ce, dt/2*cf)
    force, _, _, _, _, _ = contact(u, left, frac, height, kf, mass)
    acc = force-band_mv(*c, v)-band_mv(*k, u)
    prev = u-dt*v+dt*dt/2*acc
    frame_count = steps//stride+1
    frames, velocities = np.zeros((frame_count, len(u))), np.zeros((frame_count, len(u)))
    times, energies, active_counts = np.zeros(frame_count), np.zeros(frame_count), np.zeros(frame_count)
    signal = np.zeros(steps+1)
    max_pen, max_iters, newton_residual = 0.0, 0, 0.0
    for step in range(steps+1):
        force, _, _, potential, pen, active = contact(u, left, frac, height, kf, mass)
        if not implicit:
            rhs_exp = 2*u-dt*dt*band_mv(*k, u)-prev+dt/2*band_mv(*c, prev)+dt*dt*force
            un = band_solve(explicit_fact, rhs_exp)
            v = (un-prev)/(2*dt)
        max_pen = max(max_pen, pen)
        signal[step] = -tension*u[-1]/dx-ei*(2*u[-1]-u[-2])/dx**3
        if step % stride == 0:
            idx = step//stride
            frames[idx], velocities[idx] = u, v
            times[idx] = step*dt
            energies[idx] = mass/2*(np.dot(v, v)+np.dot(u, band_mv(*k, u)))+potential
            active_counts[idx] = active
        if step == steps:
            break
        if implicit:
            up = u+dt*v+q*acc
            vp = v+dt/2*acc
            rhs = -band_mv(*c, vp)-band_mv(*k, up)
            an = band_solve(linear_fact, rhs)
            if len(left):
                for iteration in range(35):
                    fn, td, te, _, _, _ = contact(up+q*an, left, frac, height, kf, mass)
                    res = band_mv(base_d, base_e, base_f, an)-rhs-fn
                    scale = max(1.0, np.max(np.abs(rhs)), np.max(np.abs(fn)))
                    norm = np.max(np.abs(res))/scale
                    if norm < 2e-11:
                        newton_residual = max(newton_residual, norm)
                        max_iters = max(max_iters, iteration+1)
                        break
                    fact = band_factor(base_d+q*td, base_e+q*te, base_f)
                    correction = band_solve(fact, -res)
                    # Backtracking prevents overshoot when the active set changes.
                    alpha = 1.0
                    old = np.max(np.abs(res))
                    for _ in range(16):
                        trial = an+alpha*correction
                        ft, _, _, _, _, _ = contact(up+q*trial, left, frac, height, kf, mass)
                        rt = band_mv(base_d, base_e, base_f, trial)-rhs-ft
                        if np.max(np.abs(rt)) <= old*(1-1e-4*alpha):
                            break
                        alpha *= .5
                    an += alpha*correction
                else:
                    raise RuntimeError("Контакт: Ньютон не сошёлся. Уменьшите шаг времени")
            u, v, acc = up+q*an, vp+dt/2*an, an
        else:
            prev, u = u, un
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1.0:
            raise RuntimeError("Расчёт разошёлся: уменьшите шаг или силу возбуждения")
    return signal, frames, velocities, times, energies, active_counts, max_pen, max_iters, newton_residual


@dataclass
class Result:
    parameters: Parameters
    audio: np.ndarray
    bridge: np.ndarray
    frames: np.ndarray
    velocities: np.ndarray
    times: np.ndarray
    energies: np.ndarray
    contacts: np.ndarray
    dt: float
    max_penetration: float
    newton_iterations: int
    newton_residual: float

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory/'parameters.json').write_text(json.dumps(asdict(self.parameters), ensure_ascii=False, indent=2))
        np.savez_compressed(directory/'simulation.npz', audio=self.audio, bridge=self.bridge,
                            frames=self.frames, velocities=self.velocities, times=self.times,
                            energies=self.energies, contacts=self.contacts, dt=self.dt)


def simulate(p=Parameters(), frame_rate=1600, initial=None):
    p.validate()
    dt = 1/(p.sample_rate*p.oversample)
    if p.method == 'explicit':
        limit = explicit_limit(p)
        if dt >= limit*.999:
            raise ValueError(f"Явная схема неустойчива: шаг {dt:.3g} с, предел {limit:.3g} с. Увеличьте передискретизацию")
        if p.frets:
            # Conservative Gershgorin bound on extra contact stiffness, assuming
            # penetration no greater than 2*excitation displacement.
            _, left, frac = fret_geometry(p)
            probe = np.full(p.nodes-2, -p.fret_height-2*max(p.amplitude, .001))
            _, td, te, _, _, _ = contact(probe, left, frac, p.fret_height, p.fret_stiffness,
                                         p.mu*p.length/(p.nodes-1))
            rows = td.copy()
            rows[:-1] += te
            rows[1:] += te
            omega2 = (2/limit)**2+np.max(rows)
            if dt*np.sqrt(omega2) > 1.8:
                raise ValueError("Явный контакт требует меньшего шага: увеличьте передискретизацию")
    k, c, dx = operators(p)
    u, v = initial_state(p) if initial is None else (np.array(initial[0], dtype=float), np.array(initial[1], dtype=float))
    if u.shape != (p.nodes-2,) or v.shape != u.shape or not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
        raise ValueError("Неверные начальные условия")
    steps = round(p.duration*p.sample_rate)*p.oversample
    stride = max(1, round(1/(dt*frame_rate)))
    _, left, frac = fret_geometry(p)
    raw = _integrate(k, c, u, v, dt, steps, stride, left, frac, p.fret_height,
                     p.fret_stiffness, p.mu*dx, p.tension, p.ei, dx, p.method == 'newmark')
    signal, frames, velocities, times, energies, active, pen, iters, residual = raw
    audio = decimate(signal, p.oversample)
    return Result(p, audio, signal, frames, velocities, times, energies, active, dt, pen, iters, residual)
