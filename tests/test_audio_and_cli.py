import numpy as np
import pytest
import soundfile as sf
from helpers import cents, measure_f0, tone

from autotuner.__main__ import main
from autotuner.audio import load_audio

SR = 16000


@pytest.fixture
def stereo_file(tmp_path):
    """Like a MIR-1K clip: accompaniment on the left, voice on the right."""
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([tone(98, SR, 2), 0.6 * tone(226, SR, 2)]), SR)
    return path


@pytest.mark.parametrize(("channel", "f0"), [("left", 98), ("right", 226)])
def test_channel_selection(stereo_file, channel, f0):
    y, sr = load_audio(stereo_file, channel)
    assert y.ndim == 1 and sr == SR
    assert abs(cents(measure_f0(y, sr, f0), f0)) < 2


def test_mix_averages_channels(stereo_file):
    left, right, mix = (load_audio(stereo_file, c)[0] for c in ("left", "right", "mix"))
    np.testing.assert_allclose(mix, (left + right) / 2)


def test_max_seconds(stereo_file):
    assert len(load_audio(stereo_file, max_seconds=0.5)[0]) == SR // 2


def test_unknown_channel(stereo_file):
    with pytest.raises(ValueError, match="Unknown channel"):
        load_audio(stereo_file, "center")


def test_cli_tunes_the_voice_channel(stereo_file, tmp_path):
    out, plot = tmp_path / "out.wav", tmp_path / "pitch.png"
    assert main([str(stereo_file), str(out), "--channel", "right", "--plot", str(plot)]) == 0
    y, sr = sf.read(out)
    assert abs(cents(measure_f0(y, sr, 220), 220)) < 6
    assert plot.stat().st_size > 0


def test_cli_reports_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "missing.wav"), str(tmp_path / "out.wav")]) == 1
    assert "error:" in capsys.readouterr().err
