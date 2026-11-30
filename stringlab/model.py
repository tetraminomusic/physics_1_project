"""Physical parameters, hinged-boundary operators and point contacts."""
from dataclasses import dataclass, replace
import math
import numpy as np
from .numerics import dense_bands, shifted_qr


@dataclass(frozen=True)
class Parameters:
    length: float = .648
    tension: float = 72.0
    core_diameter: float = .00025
    density: float = 7800.0
    young: float = 200e9
    linear_density: float = 0.0  # 0 -> solid steel; wound string -> explicit kg/m
    stiffness_scale: float = 1.0
    gamma0: float = .7
    gamma1: float = 2e-5
    nodes: int = 81  # total nodes INCLUDING two endpoints
    amplitude: float = .002
    pluck: float = .22
    smoothing: float = .015  # delta/L
    excitation: str = "pluck"
    hammer_speed: float = 1.0
    frets: bool = False
    fret_height: float = .0015
    fret_stiffness: float = 1e6  # N/m**1.5, chosen educational contact scenario
    fret_count: int = 12
    duration: float = 1.5
    sample_rate: int = 44100
    oversample: int = 8
    method: str = "newmark"

    def validate(self):
        for key, value in self.__dict__.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{key}: требуется конечное число")
        for key in ('length', 'tension', 'core_diameter', 'density', 'young', 'duration', 'fret_height', 'fret_stiffness', 'smoothing'):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} должно быть положительным")
        if self.linear_density < 0 or self.stiffness_scale < 0 or self.gamma0 < 0 or self.gamma1 < 0:
            raise ValueError("Масса, жёсткость и затухание не могут быть отрицательными")
        if not isinstance(self.nodes, int) or not 5 <= self.nodes <= 501:
            raise ValueError("Число узлов: целое от 5 до 501")
        if not isinstance(self.oversample, int) or not 1 <= self.oversample <= 128:
            raise ValueError("Внутреннее передискретизирование: целое 1..128")
        if not isinstance(self.sample_rate, int) or not 8000 <= self.sample_rate <= 192000:
            raise ValueError("Частота звука: целое 8000..192000 Гц")
        if not 0 < self.pluck < 1 or self.amplitude < 0 or self.hammer_speed < 0:
            raise ValueError("Точка щипка должна быть внутри струны, амплитуды >= 0")
        if self.excitation not in ('pluck', 'hammer') or self.method not in ('newmark', 'explicit'):
            raise ValueError("Неизвестная схема или способ звукоизвлечения")
        if not isinstance(self.fret_count, int) or not 0 <= self.fret_count <= 24:
            raise ValueError("Число ладов: целое 0..24")
        if self.duration*self.sample_rate*self.oversample > 12_000_000:
            raise ValueError("Слишком длинная запись: уменьшите длительность или шаг")
        return self

    @property
    def mu(self):
        return self.linear_density or self.density*math.pi*self.core_diameter**2/4

    @property
    def ei(self):
        return self.stiffness_scale*self.young*math.pi*self.core_diameter**4/64

    @property
    def B(self):
        return math.pi**2*self.ei/(self.tension*self.length**2)

    @property
    def f0(self):
        return math.sqrt(self.tension/self.mu)/(2*self.length)

    def frequencies(self, count=16):
        n = np.arange(1, count+1)
        return n*self.f0*np.sqrt(1+self.B*n*n)


PRESETS = {
    "Гитара · 1-я струна": Parameters(),
    "Гитара · 6-я струна": Parameters(tension=75, core_diameter=.000425, linear_density=.0065),
    "Рояль · середина": Parameters(length=.65, tension=750, core_diameter=.001, gamma0=.4),
    "Рояль · верх": Parameters(length=.08, tension=650, core_diameter=.0008, amplitude=.0003, gamma0=1.0),
}


def operators(p):
    p.validate()
    n = p.nodes-2
    dx = p.length/(p.nodes-1)
    inv = 1/dx**2
    # D=-d_xx, u=0 at endpoints. Odd ghosts imply d_xx u=0 there.
    # K = c²D+bD²: boundary diagonal of D² is 5, interior 6.
    c, b = p.tension/p.mu, p.ei/p.mu
    d = np.full(n, 2*c*inv+6*b*inv**2)
    d[[0, -1]] -= b*inv**2
    e = np.full(n-1, -c*inv-4*b*inv**2)
    f = np.full(n-2, b*inv**2)
    cd = np.full(n, 2*p.gamma0+4*p.gamma1*inv)
    ce = np.full(n-1, -2*p.gamma1*inv)
    cf = np.zeros(n-2)
    return (d, e, f), (cd, ce, cf), dx


def discrete_frequencies(p, count=None):
    """Analytical eigenvalues of the DISCRETE operator; verification/CFL only."""
    n = np.arange(1, p.nodes-1)
    dx = p.length/(p.nodes-1)
    lam = 4*np.sin(n*np.pi/(2*(p.nodes-1)))**2/dx**2
    f = np.sqrt((p.tension*lam+p.ei*lam**2)/p.mu)/(2*np.pi)
    return f if count is None else f[:count]


def qr_frequencies(p):
    k, _, _ = operators(p)
    vals, iters = shifted_qr(dense_bands(*k))
    if vals[0] <= 0:
        raise RuntimeError("Матрица жёсткости не положительно определена")
    return np.sqrt(vals)/(2*np.pi), iters


def explicit_limit(p):
    return 1/(np.pi*discrete_frequencies(p)[-1])


def initial_state(p):
    x = np.linspace(0, p.length, p.nodes)[1:-1]
    modes = np.arange(1, p.nodes-1)
    basis = np.sin(np.pi*np.outer(x/p.length, modes))
    if p.excitation == "pluck":
        co = np.sin(np.pi*modes*p.pluck)/(modes**2)
        co *= np.exp(-.5*(np.pi*modes*p.smoothing)**2)
        u = basis@co
        u *= p.amplitude/max(np.max(np.abs(u)), 1e-30)
        return u, np.zeros_like(u)
    vel = np.exp(-.5*((x/p.length-p.pluck)/p.smoothing)**2)
    vel *= p.hammer_speed/max(np.max(vel), 1e-30)
    return np.zeros_like(vel), vel


def fret_geometry(p):
    positions = p.length*(1-2.0**(-np.arange(1, p.fret_count+1)/12)) if p.frets else np.empty(0)
    loc = positions/(p.length/(p.nodes-1))
    full_left = np.floor(loc).astype(np.int64)
    weights = loc-full_left
    return positions, full_left-1, weights
