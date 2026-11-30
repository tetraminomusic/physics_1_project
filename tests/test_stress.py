"""Small but broad cross-product of physical presets and solver choices."""
from dataclasses import replace
import numpy as np
import pytest
from string_project.model import Parameters, PRESETS, operators, discrete_frequencies, explicit_limit
from string_project.simulation import simulate


@pytest.mark.parametrize('name', list(PRESETS))
@pytest.mark.parametrize('nodes', [51, 151, 299])
@pytest.mark.parametrize('excitation', ['pluck', 'hammer'])
def test_all_presets_grids_and_excitations(name, nodes, excitation):
    p = replace(PRESETS[name], nodes=nodes, excitation=excitation, duration=.015, oversample=8)
    r = simulate(p)
    assert np.all(np.isfinite(r.audio))
    assert len(r.audio) == round(.015*44100)+1
    assert np.min(r.energies) >= 0


def test_bridge_force_hinged_sine_mode():
    p = replace(Parameters(), duration=.001)
    x = np.arange(1, p.nodes-1)*p.length/(p.nodes-1)
    mode, amplitude = 3, .001
    initial = amplitude*np.sin(mode*np.pi*x/p.length)
    r = simulate(p, initial=(initial, np.zeros_like(initial)))
    k = mode*np.pi/p.length
    exact = (-1)**mode*amplitude*(p.tension*k+p.ei*k**3)
    assert abs(r.bridge[0]/exact-1) < .005


def test_modal_damping_against_exact_matrix_exponential():
    from scipy.linalg import expm
    p = replace(Parameters(), gamma0=.7, gamma1=.0001, duration=.02, oversample=16)
    mode = 2
    x = np.arange(1, p.nodes-1)/(p.nodes-1)
    shape = .001*np.sin(mode*np.pi*x)
    dx = p.length/(p.nodes-1)
    lam = 4*np.sin(mode*np.pi/(2*(p.nodes-1)))**2/dx**2
    omega = 2*np.pi*discrete_frequencies(p)[mode-1]
    c = 2*(p.gamma0+p.gamma1*lam)
    errors = []
    for os in [16, 32]:
        r = simulate(replace(p, oversample=os), frame_rate=50, initial=(shape, np.zeros_like(shape)))
        exact = expm(np.array([[0, 1], [-omega*omega, -c]])*r.times[-1])@np.array([1, 0])
        errors.append(np.max(np.abs(r.frames[-1]-shape*exact[0])))
    assert errors[1] < errors[0]*.27  # second-order temporal error, not roundoff
    assert errors[1] < 5e-8


def test_high_contact_loads():
    p = replace(Parameters(), duration=.03, frets=True, amplitude=.006, pluck=.1, fret_height=.001, nodes=151, oversample=16)
    r = simulate(p)
    assert r.max_penetration > 0
    assert r.newton_residual < 2e-11
    assert np.all(np.isfinite(r.audio))


def test_contact_against_independent_scipy_dop853():
    from scipy.integrate import solve_ivp
    from string_project.model import initial_state, fret_geometry
    from string_project.numerics import dense_bands
    from string_project.simulation import contact
    p = replace(Parameters(), nodes=21, frets=True, amplitude=.004, duration=.004, oversample=32)
    kb, cb, dx = operators(p)
    k, c = dense_bands(*kb), dense_bands(*cb)
    _, left, frac = fret_geometry(p)
    u, v = initial_state(p)
    n = len(u)
    def rhs(t, y):
        # Independent dense matrices and library adaptive time integrator.
        force = contact(y[:n], left, frac, p.fret_height, p.fret_stiffness, p.mu*dx)[0]
        return np.concatenate((y[n:], force-c@y[n:]-k@y[:n]))
    own = simulate(p, frame_rate=1/p.duration)
    ref = solve_ivp(rhs, (0, own.times[-1]), np.concatenate((u, v)), method='DOP853', rtol=1e-10, atol=1e-12)
    assert ref.success
    assert own.max_penetration > 0
    assert np.max(abs(own.frames[-1]-ref.y[:n, -1])) < 2e-8
