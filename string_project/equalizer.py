"""Ten-band EQ using cascaded constant-Q peaking biquads.

RBJ peaking-EQ coefficients, https://www.w3.org/TR/audio-eq-cookbook/ .
This audio processing never enters the physical equations.
"""
import numpy as np
from numba import njit

CENTERS = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000.])


def coefficients(gains, rate=44100, q=1.4):
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (10,) or not np.all(np.isfinite(gains)) or np.max(abs(gains)) > 24:
        raise ValueError('Эквалайзер: 10 конечных усилений в пределах ±24 дБ')
    if rate <= 2*CENTERS[-1] or q <= 0:
        raise ValueError('Для десяти полос нужны частота >32 кГц и Q > 0')
    sos = np.empty((10, 6))
    for i, (fc, gain) in enumerate(zip(CENTERS, gains)):
        A = 10**(gain/40)
        w0 = 2*np.pi*fc/rate
        alpha, cs = np.sin(w0)/(2*q), np.cos(w0)
        b = np.array([1+alpha*A, -2*cs, 1-alpha*A])
        a = np.array([1+alpha/A, -2*cs, 1-alpha/A])
        sos[i] = np.concatenate((b/a[0], a/a[0]))
    return sos


@njit(cache=True, nogil=True)
def filter_sos(x, sos):
    y = x.copy()
    for row in sos:
        b0, b1, b2, _, a1, a2 = row
        z1, z2 = 0.0, 0.0
        for i in range(len(y)):
            inp = y[i]
            out = b0*inp+z1
            z1 = b1*inp-a1*out+z2
            z2 = b2*inp-a2*out
            y[i] = out
    return y


def response(gains, frequencies, rate=44100):
    z = np.exp(-2j*np.pi*np.asarray(frequencies)/rate)
    h = np.ones(len(z), dtype=np.complex128)
    for b0, b1, b2, _, a1, a2 in coefficients(gains, rate):
        h *= (b0+b1*z+b2*z*z)/(1+a1*z+a2*z*z)
    return 20*np.log10(np.maximum(np.abs(h), 1e-20))


def process(signal, gains, rate=44100, preamp_db=-6, volume=1, bypass=False):
    if not np.isfinite(preamp_db) or not -60 <= preamp_db <= 24 or not 0 <= volume <= 1:
        raise ValueError('Некорректное усиление или громкость')
    x = np.asarray(signal, dtype=float)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError('Некорректный вход эквалайзера')
    x = x*(.85/max(np.max(np.abs(x)), 1e-30))
    y = x.copy() if bypass else filter_sos(x, coefficients(gains, rate))
    y *= 10**(preamp_db/20)*volume
    safety_gain = min(1., .98/max(float(np.max(np.abs(y))), 1e-30))
    return y*safety_gain, safety_gain
