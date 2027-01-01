import numpy as np


def tone(f0, sr, seconds=1.0, harmonics=10, noise=0.0):
    """Harmonic, voice-like tone with a known fundamental."""
    t = np.arange(int(sr * seconds)) / sr
    y = sum(
        np.sin(2 * np.pi * k * f0 * t + k * k) / k**1.2
        for k in range(1, harmonics + 1)
        if k * f0 < sr / 2
    )
    y = 0.5 * y / np.max(np.abs(y))
    return y + noise * np.random.default_rng(0).standard_normal(len(t))


def cents(f, reference):
    return 1200 * np.log2(f / reference)


def measure_f0(y, sr, expected):
    """Frequency of the spectral peak near `expected`, independent of the detectors."""
    y = y[len(y) // 8 : -len(y) // 8]
    n = 2**19
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
    f = np.fft.rfftfreq(n, 1 / sr)
    near = (f > expected * 0.94) & (f < expected * 1.06)
    return f[near][np.argmax(spectrum[near])]
