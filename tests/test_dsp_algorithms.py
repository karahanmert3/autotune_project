import numpy as np
import pytest
from helpers import cents, tone

from autotuner.dsp_algorithms import (
    autocorrelation_pitch,
    bandpass_filter,
    center_clip,
    cepstrum_pitch,
    get_nearest_note,
    smooth_pitch_contour,
)

DETECTORS = [autocorrelation_pitch, cepstrum_pitch]


def middle_frame(y, length=2048):
    start = len(y) // 2
    return y[start : start + length]


@pytest.mark.parametrize("detector", DETECTORS)
@pytest.mark.parametrize("sr", [16000, 22050, 44100, 48000])
@pytest.mark.parametrize("f0", [90, 130, 220, 330, 440, 550])
def test_detects_known_pitch(detector, sr, f0):
    frame = middle_frame(bandpass_filter(tone(f0, sr, noise=0.01), sr))
    assert abs(cents(detector(frame, sr), f0)) < 10


@pytest.mark.parametrize("detector", DETECTORS)
@pytest.mark.parametrize("sr", [16000, 44100])
def test_noise_has_no_pitch(detector, sr):
    noise = bandpass_filter(np.random.default_rng(0).standard_normal(sr * 4), sr)
    pitch = [detector(noise[i : i + 2048], sr) for i in range(2048, len(noise) - 2048, 1024)]
    assert np.mean(np.array(pitch) > 0) < 0.05


@pytest.mark.parametrize("detector", DETECTORS)
@pytest.mark.parametrize("frame", [np.zeros(2048), np.full(2048, 0.3)], ids=["silence", "dc"])
def test_flat_frame_has_no_pitch(detector, frame):
    assert detector(frame, 16000) == 0


@pytest.mark.parametrize("detector", DETECTORS)
def test_result_is_zero_or_inside_search_range(detector):
    # Tones above the range used to give huge or negative frequencies.
    t = np.arange(2048) / 16000
    for f0 in np.linspace(20, 1500, 300):
        pitch = detector(np.sin(2 * np.pi * f0 * t), 16000)
        assert pitch == 0 or 70 < pitch < 620


@pytest.mark.parametrize(
    ("f0", "note"), [(440, 440), (450, 440), (453, 466.16), (430, 440), (261, 261.63), (82, 82.41)]
)
def test_nearest_note(f0, note):
    assert get_nearest_note(f0) == pytest.approx(note, abs=0.01)


def test_nearest_note_of_unvoiced_frame_is_zero():
    assert get_nearest_note(0) == 0


def test_center_clip_zeroes_small_samples():
    np.testing.assert_array_equal(center_clip(np.array([1.0, 0.2, -0.2, -0.5])), [1, 0, 0, -0.5])


def test_smoothing_removes_octave_jump():
    contour = np.array([200.0] * 5 + [400.0] + [200.0] * 5)
    np.testing.assert_array_equal(smooth_pitch_contour(contour), np.full(11, 200.0))


def test_bandpass_keeps_voice_and_removes_rumble():
    sr = 16000
    t = np.arange(sr) / sr

    def gain(f):
        return np.std(bandpass_filter(np.sin(2 * np.pi * f * t), sr)[sr // 2 :]) * np.sqrt(2)

    assert gain(300) == pytest.approx(1, abs=0.02)
    assert gain(30) < 0.05
    assert gain(4000) < 0.05


def test_bandpass_rejects_unusable_sample_rate():
    with pytest.raises(ValueError, match="too low"):
        bandpass_filter(np.zeros(100), 100)
