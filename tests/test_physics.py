from dataclasses import replace
import numpy as np
import pytest
from string_project.model import Parameters, PRESETS, operators, discrete_frequencies, qr_frequencies, initial_state, fret_geometry, explicit_limit
from string_project.numerics import dense_bands, inverse_iteration
from string_project.simulation import simulate, contact


@pytest.mark.parametrize('name', list(PRESETS))
def test_qr_matches_scipy_and_discrete_formula(name):
    from scipy.linalg import eigh
    p = replace(PRESETS[name], nodes=101)
    k, _, _ = operators(p)
    own, _ = qr_frequencies(p)
    reference = np.sqrt(eigh(dense_bands(*k), eigvals_only=True))/(2*np.pi)
    np.testing.assert_allclose(own, reference, rtol=2e-9)
    np.testing.assert_allclose(own, discrete_frequencies(p), rtol=2e-9)


def test_spatial_order_two():
    errors = []
    for nodes in [51, 101, 201]:
        p = replace(Parameters(), nodes=nodes)
        got, _ = qr_frequencies(p)
        errors.append(abs(got[4]/p.frequencies(5)[4]-1))
    assert 1.97 < np.log2(errors[-2]/errors[-1]) < 2.03


def test_inverse_mode_and_center_symmetry():
    p = replace(Parameters(), nodes=81, pluck=.5)
    k, _, _ = operators(p)
    freq, _ = qr_frequencies(p)
    val, v, residual = inverse_iteration(*k, (2*np.pi*freq[1])**2)
    assert residual < 2e-9
    u, _ = initial_state(p)
    assert abs(u@v)/np.sqrt(u@u) < 2e-11
    x = np.arange(1, p.nodes-1)/(p.nodes-1)
    modes = np.sin(np.pi*np.outer(x, np.arange(1, p.nodes-1)))
    co = modes.T@u
    assert np.max(np.abs(co[1::2]))/np.max(np.abs(co)) < 1e-13


def test_newmark_energy_roundoff():
    p = replace(Parameters(), gamma0=0, gamma1=0, duration=.12, oversample=4)
    r = simulate(p)
    assert np.max(np.abs(r.energies/r.energies[0]-1)) < 2e-10


def test_damping_energy_decreases():
    r = simulate(replace(Parameters(), duration=.08))
    assert np.max(np.diff(r.energies)) <= 1e-13


@pytest.mark.parametrize('method', ['newmark', 'explicit'])
def test_temporal_order_and_mode_frequency(method):
    from scipy.linalg import expm
    errors = []
    for os in [1, 2, 4]:
        p = replace(Parameters(), nodes=51, duration=.01, oversample=os, method=method, gamma0=0, gamma1=0)
        x = np.arange(1, p.nodes-1)/(p.nodes-1)
        shape = np.sin(np.pi*3*x)*.001
        r = simulate(p, frame_rate=1/p.duration, initial=(shape, np.zeros_like(shape)))
        omega = 2*np.pi*discrete_frequencies(p)[2]
        exact = shape*np.cos(omega*r.times[-1])
        errors.append(np.max(np.abs(r.frames[-1]-exact)))
    # Error ratio tends to 4 for a second-order method.
    assert 3.5 < errors[1]/errors[2] < 4.5


def test_explicit_rejects_unstable_step():
    p = replace(Parameters(), nodes=301, method='explicit', oversample=1)
    assert 1/44100 > explicit_limit(p)
    with pytest.raises(ValueError, match='неустойчива'):
        simulate(p)


def test_contact_force_distribution_and_potential_gradient():
    p = replace(Parameters(), frets=True, nodes=81)
    _, k, frac = fret_geometry(p)
    dx = p.length/(p.nodes-1)
    u = np.full(p.nodes-2, -.002)
    force, td, te, energy, pen, _ = contact(u, k, frac, p.fret_height, p.fret_stiffness, p.mu*dx)
    total = p.fret_count*p.fret_stiffness*(.002-p.fret_height)**1.5
    assert abs(np.sum(force)*p.mu*dx/total-1) < 1e-14
    eps = 1e-9
    direction = np.random.default_rng(4).normal(size=len(u))
    ep = contact(u+eps*direction, k, frac, p.fret_height, p.fret_stiffness, p.mu*dx)[3]
    em = contact(u-eps*direction, k, frac, p.fret_height, p.fret_stiffness, p.mu*dx)[3]
    np.testing.assert_allclose((ep-em)/(2*eps), -np.dot(force, direction)*p.mu*dx, rtol=1e-7)


def test_implicit_contact_convergence():
    # Average acceleration is energy preserving only for a linear spring.
    # Hertz contact energy error must converge, not vanish to roundoff.
    errors = []
    for os in [4, 8, 16]:
        p = replace(Parameters(), duration=.02, frets=True, amplitude=.004, gamma0=0, gamma1=0, oversample=os)
        r = simulate(p)
        assert r.max_penetration > 0
        assert r.newton_residual < 2e-11
        assert r.newton_iterations < 35
        errors.append(np.max(np.abs(r.energies/r.energies[0]-1)))
    assert errors[-1] < errors[0]*.45


def test_silent_string():
    r = simulate(replace(Parameters(), duration=.01, amplitude=0))
    assert np.max(np.abs(r.audio)) == 0


@pytest.mark.parametrize('kw', [{'tension': -1}, {'length': float('nan')}, {'nodes': 4}, {'pluck': 1}, {'oversample': 0}, {'linear_density': -1}])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        replace(Parameters(), **kw).validate()
