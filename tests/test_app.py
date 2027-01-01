import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from helpers import tone
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def wav_bytes(y):
    buffer = io.BytesIO()
    sf.write(buffer, y, SR, format="WAV")
    return buffer.getvalue()


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def upload(app, content):
    app.file_uploader[0].set_value(("voice.wav", content, "audio/wav"))
    return app.run()


def test_app_starts(app):
    assert not app.exception
    assert app.info[0].value == "Upload a file to start."


def test_tuning_and_changed_settings(app):
    upload(app, wav_bytes(tone(226, SR, 2)))
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.success[0].value == "Tuning Complete"

    # A result must not be shown next to settings it was not made with.
    app.selectbox[0].select("cepstrum").run()
    assert not app.success


def test_stereo_file_offers_channels(app):
    upload(app, wav_bytes(np.column_stack([tone(98, SR), tone(226, SR)])))
    assert app.selectbox[1].options == ["mix", "left", "right"]


def test_long_file_shows_notice(app):
    upload(app, wav_bytes(np.zeros(SR * 16)))
    assert "first 15 seconds" in app.warning[0].value


@pytest.mark.parametrize("content", [b"not audio", b""])
def test_broken_file_shows_error(app, content):
    upload(app, content)
    assert not app.exception
    assert "Could not read" in app.error[0].value


def test_empty_audio_shows_error(app):
    upload(app, wav_bytes(np.zeros(0)))
    app.button[0].click().run()
    assert not app.exception
    assert "empty" in app.error[0].value
