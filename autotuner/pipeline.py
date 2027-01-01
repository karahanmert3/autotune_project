"""The auto-tuning pipeline: preprocessing, detection, mapping, synthesis."""

import numpy as np

from .dsp_algorithms import (
    autocorrelation_pitch,
    bandpass_filter,
    cepstrum_pitch,
    get_nearest_note,
    smooth_pitch_contour,
)
from .phase_vocoder import pitch_shift_varying

FRAME_LENGTH = 2048
HOP_LENGTH = 512
DEFAULT_NOISE_GATE_DB = -45

_DETECTORS = {
    "autocorrelation": autocorrelation_pitch,
    "cepstrum": cepstrum_pitch,
}
METHODS = tuple(_DETECTORS)


def _check_audio(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("Audio must be mono (a 1-D array). Pick or mix channels first.")
    if len(y) == 0:
        raise ValueError("Audio is empty.")
    if not np.all(np.isfinite(y)):
        raise ValueError("Audio contains NaN or infinite samples.")
    return y


def detect_pitch(y, sr, method="autocorrelation", silence_thresh_db=DEFAULT_NOISE_GATE_DB):
    """Pitch contour in Hz, one value every HOP_LENGTH samples (0 = no pitch).

    Frame i is centred on sample ``i * HOP_LENGTH``.
    """
    y = _check_audio(y)
    if method not in _DETECTORS:
        raise ValueError(f"Unknown method {method!r}. Choose one of {METHODS}.")
    detector = _DETECTORS[method]

    y_filtered = bandpass_filter(y, sr)
    # Padding centres the frames, covers the edges and allows very short clips.
    padded = np.pad(y_filtered, FRAME_LENGTH // 2)
    amp_threshold = 10 ** (silence_thresh_db / 20)

    pitch = []
    for i in range(1 + len(y) // HOP_LENGTH):
        frame = padded[i * HOP_LENGTH : i * HOP_LENGTH + FRAME_LENGTH]
        rms = np.sqrt(np.mean(frame**2))
        # Noise gate: quiet frames are silence or background noise.
        pitch.append(0.0 if rms < amp_threshold else detector(frame, sr))

    return smooth_pitch_contour(np.array(pitch), window_size=5)


def autotune_audio(y, sr, method="autocorrelation", silence_thresh_db=DEFAULT_NOISE_GATE_DB):
    """Correct a monophonic recording to the nearest notes of the chromatic scale.

    Parameters
    ----------
    y : 1-D array, mono audio in [-1, 1]
    sr : sample rate in Hz
    method : "autocorrelation" or "cepstrum"
    silence_thresh_db : frames below this RMS level (dBFS) are left untouched

    Returns
    -------
    y_tuned : array, same length as y
    pitch : detected pitch per frame in Hz (0 = no pitch)
    pitch_target : pitch of the nearest note per frame in Hz (0 = no pitch)
    """
    y = _check_audio(y)
    pitch = detect_pitch(y, sr, method, silence_thresh_db)
    pitch_target = np.array([get_nearest_note(f0) for f0 in pitch])

    # Frames without pitch keep a ratio of 1, so they are not shifted.
    voiced = pitch > 0
    ratio = np.ones(len(pitch))
    ratio[voiced] = pitch_target[voiced] / pitch[voiced]
    ratio_per_sample = np.interp(np.arange(len(y)), np.arange(len(pitch)) * HOP_LENGTH, ratio)

    y_tuned = pitch_shift_varying(y, ratio_per_sample, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)

    # Keep the original loudness; scale down only if the result would clip.
    peak = np.max(np.abs(y_tuned))
    if peak > 1.0:
        y_tuned = y_tuned / peak
    return y_tuned, pitch, pitch_target
