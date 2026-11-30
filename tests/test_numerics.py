import numpy as np
import pytest
from string_project.numerics import band_factor, band_solve, band_mv, dense_bands, shifted_qr, inverse_iteration, fft, dft, decimate


@pytest.mark.parametrize('n', [3, 11, 80])
def test_band_solver_against_dense(n):
    rng = np.random.default_rng(301)
    d, e, f = np.full(n, 7.), rng.uniform(-1, 1, n-1), rng.uniform(-1, 1, n-2)
    a, b = dense_bands(d, e, f), rng.normal(size=n)
    sol = band_solve(band_factor(d, e, f), b)
    assert np.max(np.abs(a@sol-b)) < 3e-14
    np.testing.assert_allclose(sol, np.linalg.solve(a, b), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(band_mv(d, e, f, b), a@b, atol=1e-14)


@pytest.mark.parametrize('n', [1, 2, 8, 35])
def test_shifted_qr_random_symmetric(n):
    rng = np.random.default_rng(123)
    a = rng.normal(size=(n, n))
    a = (a+a.T)/2
    got, _ = shifted_qr(a)
    np.testing.assert_allclose(got, np.linalg.eigvalsh(a), rtol=2e-12, atol=2e-13)


def test_shifted_qr_repeated_eigenvalues():
    np.testing.assert_allclose(shifted_qr(np.diag([2., 2., 2., 3.]))[0], [2, 2, 2, 3])


@pytest.mark.parametrize('n', [1, 2, 16, 1024, 32768])
def test_fft_complex_and_inverse(n):
    rng = np.random.default_rng(456)
    x = rng.normal(size=n)+1j*rng.normal(size=n)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=2e-11, rtol=2e-12)
    np.testing.assert_allclose(np.conj(fft(np.conj(fft(x))))/n, x, atol=2e-12)


def test_dft_matches_fft():
    x = np.random.default_rng(1).normal(size=64)
    np.testing.assert_allclose(dft(x), fft(x), atol=3e-13)


def test_decimation_rejects_aliases():
    q, sr = 8, 44100
    t = np.arange(sr*q)/sr/q
    low = decimate(np.sin(2*np.pi*1000*t), q)[200:-200]
    high = decimate(np.sin(2*np.pi*27000*t), q)[200:-200]
    assert abs(np.sqrt(np.mean(low**2))-.7071068) < 1e-4
    assert np.sqrt(np.mean(high**2)) < 1e-5


@pytest.mark.parametrize('bad', [[], [1, 2, 3]])
def test_fft_rejects_invalid_length(bad):
    with pytest.raises(ValueError):
        fft(bad)
