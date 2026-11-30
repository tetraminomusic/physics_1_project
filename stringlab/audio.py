"""Own FFT spectrum, STFT, peak interpolation and safe PCM export."""
from pathlib import Path
import wave
import numpy as np
from .numerics import fft


def spectrum(signal, rate=44100, window='hann', pad=1):
    x = np.asarray(signal, dtype=float)
    if len(x) < 4 or not np.all(np.isfinite(x)):
        raise ValueError("Спектр требует хотя бы 4 конечных отсчётов")
    if window not in ('hann', 'rect'):
        raise ValueError("Окно: hann или rect")
    w = np.hanning(len(x)) if window == 'hann' else np.ones(len(x))
    n = 1 << (max(len(x)*pad, 4)-1).bit_length()
    y = np.zeros(n)
    y[:len(x)] = (x-np.mean(x))*w
    magnitude = 2*np.abs(fft(y)[:n//2+1])/np.sum(w)
    magnitude[0] *= .5
    magnitude[-1] *= .5
    return np.arange(n//2+1)*rate/n, magnitude


def peak_frequency(freq, mag, expected, radius=None, interpolate=True):
    radius = max(8.0, expected*.015) if radius is None else radius
    selected = np.flatnonzero(np.abs(freq-expected) <= radius)
    if not len(selected):
        raise ValueError("В диапазоне поиска нет частотных отсчётов")
    k = selected[np.argmax(mag[selected])]
    delta = 0.0
    if interpolate and 0 < k < len(mag)-1:
        a, b, c = np.log(np.maximum(mag[k-1:k+2], 1e-300))
        denom = a-2*b+c
        if abs(denom) > 1e-20:
            delta = float(np.clip(.5*(a-c)/denom, -.5, .5))
    return float(freq[k]+delta*(freq[1]-freq[0]))


def spectrogram(signal, rate=44100, size=2048, hop=256):
    if size < 4 or size & (size-1) or hop < 1:
        raise ValueError("Размер окна STFT: степень двойки, hop >= 1")
    x = np.asarray(signal, dtype=float)
    if len(x) < size:
        x = np.pad(x, (0, size-len(x)))
    starts = np.arange(0, len(x)-size+1, hop)
    w = np.hanning(size)
    z = np.array([2*np.abs(fft(x[s:s+size]*w)[:size//2+1])/np.sum(w) for s in starts]).T
    z = 20*np.log10(np.maximum(z/max(np.max(z), 1e-30), 1e-6))
    return (starts+size/2)/rate, np.arange(size//2+1)*rate/size, z


def write_wav(path, signal, rate=44100, normalize=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(signal, dtype=float).copy()
    if not np.all(np.isfinite(x)):
        raise ValueError("Нельзя сохранить NaN/Inf в звук")
    # Physical bridge force remains unchanged in Result. This scaling is only
    # for listening; files must not be used to compare absolute physical levels.
    if normalize:
        x *= .85/max(float(np.max(np.abs(x))), 1e-30)
    fade = min(round(.005*rate), len(x)//2)
    if fade:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    pcm = np.round(np.clip(x, -1, 1)*32767).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path
