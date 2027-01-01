import librosa
import numpy as np
import pytest
from helpers import cents, measure_f0, tone

from autotuner.phase_vocoder import pitch_shift_varying


@pytest.mark.parametrize("sr", [16000, 44100])
@pytest.mark.parametrize("semitones", [-3, -0.5, 0.5, 3])
def test_constant_shift_matches_librosa(sr, semitones):
    y = tone(220, sr, 2)
    ratio = 2 ** (semitones / 12)
    expected = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
    result = pitch_shift_varying(y, np.full(len(y), ratio))

    assert len(result) == len(y)
    f_result = measure_f0(result, sr, 220 * ratio)
    f_librosa = measure_f0(expected, sr, 220 * ratio)
    assert abs(cents(f_result, 220 * ratio)) < 3
    assert abs(cents(f_result, f_librosa)) < 3


def test_shift_follows_the_ratio_over_time():
    sr = 16000
    y = tone(220, sr, 4)
    half = len(y) // 2
    result = pitch_shift_varying(y, np.where(np.arange(len(y)) < half, 1.03, 0.97))
    assert abs(cents(measure_f0(result[:half], sr, 226.6), 226.6)) < 3
    assert abs(cents(measure_f0(result[half:], sr, 213.4), 213.4)) < 3


def test_loudness_is_steady():
    y = tone(220, 16000, 2)
    result = pitch_shift_varying(y, np.full(len(y), 1.02))
    rms = librosa.feature.rms(y=result, frame_length=2048, hop_length=256)[0][8:-8]
    assert 20 * np.log10(rms.max() / rms.min()) < 1


def test_unit_ratio_returns_the_input():
    y = tone(220, 16000)
    np.testing.assert_array_equal(pitch_shift_varying(y, np.ones(len(y))), y)


def test_timing_is_kept():
    # Two clicks must stay where they are, whatever the shift does before them.
    y = np.zeros(32000)
    y[[8000, 24000]] = 1.0
    result = np.abs(pitch_shift_varying(y, np.linspace(0.97, 1.03, len(y))))
    assert abs(np.argmax(result[:16000]) - 8000) < 100
    assert abs(np.argmax(result[16000:]) - 8000) < 100


@pytest.mark.parametrize(
    ("y", "ratio"),
    [
        (np.zeros(0), np.zeros(0)),
        (np.zeros(10), np.ones(9)),
        (np.zeros(10), np.zeros(10)),
        (np.zeros((2, 10)), np.ones((2, 10))),
    ],
    ids=["empty", "length mismatch", "zero ratio", "stereo"],
)
def test_bad_input_is_rejected(y, ratio):
    with pytest.raises(ValueError):
        pitch_shift_varying(y, ratio)
