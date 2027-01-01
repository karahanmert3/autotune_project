"""Preprocessing, the two pitch detectors, and note mapping."""

import numpy as np
import scipy.ndimage
import scipy.signal

# Search range for the fundamental: limits of the human voice.
F_MIN = 75.0
F_MAX = 600.0

# A frame counts as voiced only if its pitch peak is at least this strong.
# Autocorrelation: peak relative to the zero-lag energy (1.0 = perfectly periodic).
AUTOCORR_VOICING_THRESHOLD = 0.35
# Cepstrum: peak relative to the zeroth coefficient (mean log level above the floor).
CEPSTRUM_VOICING_THRESHOLD = 0.12

# Spectrum content further than this below the frame's maximum is treated as
# noise floor by the cepstrum.
CEPSTRUM_FLOOR_DB = -40.0


def bandpass_filter(audio, sr, f_min=80, f_max=1000):
    """Butterworth bandpass for the vocal range: removes rumble and hiss."""
    f_max = min(f_max, 0.45 * sr)  # keep the upper edge below Nyquist
    if f_min >= f_max:
        raise ValueError(f"Sample rate {sr} Hz is too low for pitch detection.")
    sos = scipy.signal.butter(4, [f_min, f_max], btype="bandpass", fs=sr, output="sos")
    return scipy.signal.sosfilt(sos, audio)


def center_clip(signal, threshold_percent=0.3):
    """Set samples below a fraction of the peak to zero (sharper autocorrelation)."""
    threshold = np.max(np.abs(signal)) * threshold_percent
    return np.where(np.abs(signal) < threshold, 0, signal)


def _strongest_peak(values, sr, f_min, f_max):
    """Index of the highest local maximum in the lag range for [f_min, f_max].

    Only true local maxima count. The largest value of the range can sit on its
    edge, on the slope of a peak outside it, and that is not a pitch period.
    """
    first = max(int(np.ceil(sr / f_max)), 1)
    last = min(int(sr / f_min), len(values) - 2)
    if last < first:
        return None

    lags = np.arange(first, last + 1)
    centre = values[lags]
    is_peak = (centre >= values[lags - 1]) & (centre > values[lags + 1])
    if not is_peak.any():
        return None
    candidates = lags[is_peak]
    return int(candidates[np.argmax(values[candidates])])


def _interpolate_peak(values, idx):
    """Parabolic interpolation: refines a peak position to a fraction of a sample."""
    alpha, beta, gamma = values[idx - 1], values[idx], values[idx + 1]
    denom = alpha - 2 * beta + gamma
    if denom == 0:
        return float(idx)
    return idx + 0.5 * (alpha - gamma) / denom


def autocorrelation_pitch(
    audio_frame,
    sr,
    f_min=F_MIN,
    f_max=F_MAX,
    voicing_threshold=AUTOCORR_VOICING_THRESHOLD,
):
    """Time-domain pitch estimate in Hz, or 0.0 if the frame has no clear pitch."""
    audio_frame = audio_frame - np.mean(audio_frame)
    if np.max(np.abs(audio_frame)) < 1e-4:
        return 0.0

    clipped = center_clip(audio_frame, threshold_percent=0.3)
    corr = scipy.signal.correlate(clipped, clipped, mode="full")
    corr = corr[len(clipped) - 1 :]  # keep non-negative lags

    peak = _strongest_peak(corr, sr, f_min, f_max)
    if peak is None:
        return 0.0

    # Fewer samples overlap at longer lags, so rescale before judging strength.
    overlap = (len(clipped) - peak) / len(clipped)
    if corr[peak] / (corr[0] * overlap) < voicing_threshold:
        return 0.0
    return float(sr / _interpolate_peak(corr, peak))


def cepstrum_pitch(
    audio_frame,
    sr,
    f_min=F_MIN,
    f_max=F_MAX,
    voicing_threshold=CEPSTRUM_VOICING_THRESHOLD,
):
    """Frequency-domain pitch estimate in Hz, or 0.0 if there is no clear pitch."""
    audio_frame = audio_frame - np.mean(audio_frame)
    if np.max(np.abs(audio_frame)) < 1e-4:
        return 0.0

    window = scipy.signal.get_window("hann", len(audio_frame))
    magnitude = np.abs(np.fft.rfft(audio_frame * window))

    # The log turns tiny differences in near-empty bins into large values, which
    # buries the pitch peak. Clamping them to a floor keeps only the harmonics.
    # Dividing by the floor changes c[0] only.
    floor = np.max(magnitude) * 10 ** (CEPSTRUM_FLOOR_DB / 20)
    cepstrum = np.abs(np.fft.irfft(np.log(np.maximum(magnitude, floor) / floor)))
    cepstrum = cepstrum[: len(cepstrum) // 2]  # the second half mirrors the first

    peak = _strongest_peak(cepstrum, sr, f_min, f_max)
    if peak is None or cepstrum[peak] / cepstrum[0] < voicing_threshold:
        return 0.0
    return float(sr / _interpolate_peak(cepstrum, peak))


def get_nearest_note(f0):
    """Frequency of the equal-tempered note (A4 = 440 Hz) closest to f0."""
    if f0 <= 0:
        return 0.0
    midi = 69 + 12 * np.log2(f0 / 440.0)
    return float(440.0 * 2 ** ((round(midi) - 69) / 12.0))


def smooth_pitch_contour(pitch_array, window_size=5):
    """Median filter: removes isolated jumps such as octave errors."""
    return scipy.ndimage.median_filter(pitch_array, size=window_size)
