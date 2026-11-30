import wave
import numpy as np
from string_project.audio import spectrum, spectrogram, peak_frequency, write_wav


def test_peak_and_wav(tmp_path):
    rate = 44100
    t = np.arange(rate)/rate
    x = np.sin(2*np.pi*440.37*t)
    f, m = spectrum(x, rate)
    assert abs(peak_frequency(f, m, 440.37)-440.37) < .03
    path = write_wav(tmp_path/'sound.wav', x, rate)
    with wave.open(str(path)) as w:
        assert w.getframerate() == rate
        assert w.getnframes() == len(x)
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2


def test_stft_and_silence():
    t, f, z = spectrogram(np.zeros(4096))
    assert z.shape == (len(f), len(t))
    assert np.all(np.isfinite(z))
