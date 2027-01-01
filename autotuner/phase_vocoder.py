"""Phase vocoder whose pitch shift can change over time.

Pitch shifting is done the usual way: stretch the signal in time without
changing its pitch, then resample it back to its original length.
``librosa.effects.pitch_shift`` does this for one fixed shift. Auto-tuning needs a
different shift in every frame, so here both steps follow a ratio curve.

The signal has to be processed as a whole. Shifting each frame on its own and
overlap-adding the results does not work: every frame starts again from the phase
of the *original* signal, so the overlap-add pulls the pitch back to the original.
"""

import numpy as np
import scipy.interpolate
import scipy.signal

_OVERSAMPLING = 4  # makes the interpolation in the resampling step accurate


def _phase_locked_rotation(spectrum, previous_input, previous_output):
    """Phase rotation per bin, locked to the nearest spectral peak.

    Identity phase locking (Laroche & Dolson, 1999): all bins around a peak get the
    rotation of that peak, which keeps their phase relations and the timbre intact.
    """
    magnitude = np.abs(spectrum)
    peaks, _ = scipy.signal.find_peaks(magnitude)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(magnitude))])

    rotation = previous_output[peaks] * np.conj(previous_input[peaks])
    size = np.abs(rotation)
    usable = size > 1e-20
    rotation = np.where(usable, rotation / np.where(usable, size, 1.0), 1.0)

    # Each bin belongs to its closest peak.
    borders = (peaks[:-1] + peaks[1:]) / 2
    return rotation[np.searchsorted(borders, np.arange(len(spectrum)))]


def _time_stretch(y, frame_centres, n_fft, hop_length):
    """Time-stretch y: output frame m is taken from y around frame_centres[m]."""
    window = scipy.signal.get_window("hann", n_fft)
    pad = n_fft // 2 + hop_length
    padded = np.pad(y, (pad, pad + n_fft))

    def spectrum_at(centre):
        start = centre + pad - n_fft // 2
        return np.fft.rfft(padded[start : start + n_fft] * window)

    length = n_fft + hop_length * (len(frame_centres) - 1)
    output = np.zeros(length)
    weight = np.zeros(length)

    synthesis = None
    for m, centre in enumerate(frame_centres):
        spectrum = spectrum_at(centre)
        if synthesis is None:
            synthesis = spectrum
        else:
            # The input exactly one hop earlier shows how far each partial's phase
            # moves in one hop, so no phase unwrapping is needed.
            before = spectrum_at(centre - hop_length)
            synthesis = spectrum * _phase_locked_rotation(spectrum, before, synthesis)

        segment = slice(m * hop_length, m * hop_length + n_fft)
        output[segment] += np.fft.irfft(synthesis, n_fft) * window
        weight[segment] += window**2

    output /= np.maximum(weight, 1e-8)
    return output[n_fft // 2 :]  # sample 0 is now the centre of the first frame


def pitch_shift_varying(y, ratio, n_fft=2048, hop_length=512):
    """Multiply the pitch of y by ``ratio``, keeping its length and timing.

    Parameters
    ----------
    y : 1-D array
    ratio : array with one positive frequency ratio per sample of y (1.0 = no change)
    """
    y = np.asarray(y, dtype=float)
    ratio = np.asarray(ratio, dtype=float)
    if y.ndim != 1 or ratio.shape != y.shape:
        raise ValueError("y and ratio must be 1-D arrays of the same length.")
    if len(y) == 0 or np.any(~np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError("y must not be empty and all ratios must be positive.")
    if np.all(ratio == 1.0):
        return y.copy()

    # Position of every input sample on the stretched time axis.
    step = (ratio[1:] + ratio[:-1]) / 2
    stretched_position = np.concatenate(([0.0], np.cumsum(step)))

    # Stretch: output frames are evenly spaced, so look up their input positions.
    n_frames = int(np.ceil(stretched_position[-1] / hop_length)) + 2
    frame_centres = np.interp(
        np.arange(n_frames) * hop_length, stretched_position, np.arange(len(y))
    )
    frame_centres = np.round(frame_centres).astype(int)
    stretched = _time_stretch(y, frame_centres, n_fft, hop_length)

    # Resample: read the stretched signal at `ratio` times normal speed.
    fine = scipy.signal.resample_poly(stretched, _OVERSAMPLING, 1)
    spline = scipy.interpolate.make_interp_spline(np.arange(len(fine)), fine, k=3)
    return spline(stretched_position * _OVERSAMPLING)
