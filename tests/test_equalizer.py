import numpy as np
import pytest
from scipy.signal import sosfilt, sosfreqz
from string_project.equalizer import coefficients, filter_sos, process, response, CENTERS


def test_flat_equalizer_identity():
    x = np.random.default_rng(3).normal(size=4096)
    np.testing.assert_allclose(filter_sos(x, coefficients(np.zeros(10))), x, atol=2e-12)


def test_equalizer_matches_independent_scipy():
    x = np.random.default_rng(4).normal(size=20000)
    gains = np.array([12, -12, 8, -5, 2, 6, -8, 7, -11, 12])
    sos = coefficients(gains)
    np.testing.assert_allclose(filter_sos(x, sos), sosfilt(sos, x), atol=2e-12)
    f = np.geomspace(20, 20000, 500)
    _, h = sosfreqz(sos, worN=f, fs=44100)
    np.testing.assert_allclose(response(gains, f), 20*np.log10(abs(h)), atol=2e-9)


@pytest.mark.parametrize('index', range(10))
def test_center_gain_and_stability(index):
    gains = np.zeros(10)
    gains[index] = 12
    assert abs(response(gains, [CENTERS[index]])[0]-12) < 1e-7
    for row in coefficients(gains):
        assert np.max(abs(np.roots(row[3:]))) < 1


def test_volume_and_anticlipping():
    t = np.arange(44100)/44100
    x = np.sin(2*np.pi*1000*t)
    a, _ = process(x, np.zeros(10), preamp_db=0, volume=1)
    b, _ = process(x, np.zeros(10), preamp_db=0, volume=.5)
    np.testing.assert_allclose(b, a*.5)
    boosted, gain = process(x, np.full(10, 12), preamp_db=12)
    assert np.max(abs(boosted)) <= .9800001
    assert gain < 1


def test_reject_invalid_equalizer():
    with pytest.raises(ValueError):
        coefficients([0]*9)
