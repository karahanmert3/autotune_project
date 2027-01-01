import numpy as np
import pytest
from helpers import cents, measure_f0, tone

from autotuner import HOP_LENGTH, METHODS, autotune_audio


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sr", [16000, 22050, 44100, 48000])
@pytest.mark.parametrize(("note", "error"), [(220, 35), (220, -40), (329.63, 30), (130.81, -35)])
def test_output_is_on_the_note(method, sr, note, error):
    # The original version left the pitch unchanged at 44.1 kHz.
    y = tone(note * 2 ** (error / 1200), sr, 2)
    tuned, _, _ = autotune_audio(y, sr, method)
    assert abs(cents(measure_f0(tuned, sr, note), note)) < 6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("length", [1, 100, 1000, 1800, 2048, 5000, 16001])
def test_any_length_works_and_is_kept(method, length):
    y = tone(220, 16000, 2)[:length]
    tuned, pitch, target = autotune_audio(y, 16000, method)
    assert len(tuned) == length
    assert len(pitch) == len(target) == 1 + length // HOP_LENGTH
    assert np.all(np.isfinite(tuned))


@pytest.mark.parametrize("method", METHODS)
def test_silence_stays_silent(method):
    tuned, pitch, target = autotune_audio(np.zeros(16000), 16000, method)
    assert not tuned.any() and not pitch.any() and not target.any()


def test_noise_gate_leaves_quiet_audio_untouched():
    y = tone(225, 16000) * 0.01
    tuned, pitch, _ = autotune_audio(y, 16000, silence_thresh_db=-30)
    assert not pitch.any()
    np.testing.assert_array_equal(tuned, y)


def test_level_is_kept():
    y = tone(225, 16000, 2) * 0.2
    tuned, _, _ = autotune_audio(y, 16000)
    assert np.std(tuned) == pytest.approx(np.std(y), rel=0.05)


def test_output_never_clips():
    y = tone(225, 16000, 2) * 2
    tuned, _, _ = autotune_audio(y, 16000)
    assert np.max(np.abs(tuned)) <= 1


@pytest.mark.parametrize(
    ("y", "message"),
    [
        (np.zeros(0), "empty"),
        (np.zeros((2, 1000)), "mono"),
        (np.array([0.0, np.nan]), "NaN"),
    ],
)
def test_bad_audio_is_rejected(y, message):
    with pytest.raises(ValueError, match=message):
        autotune_audio(y, 16000)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="Unknown method"):
        autotune_audio(np.zeros(1000), 16000, "yin")
