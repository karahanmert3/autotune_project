"""Figures shared by the app, the command line and the evaluation script."""

import librosa
import librosa.display
import numpy as np
from matplotlib.figure import Figure

from .dsp_algorithms import F_MAX
from .pipeline import HOP_LENGTH


def plot_pitch(pitch, pitch_target, sr, title=None):
    """Detected pitch and target notes over time."""
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    times = np.arange(len(pitch)) * HOP_LENGTH / sr

    # NaN leaves a gap where there is no pitch.
    detected = np.where(pitch > 0, pitch, np.nan)
    target = np.where(pitch_target > 0, pitch_target, np.nan)

    ax.plot(times, detected, ".", label="Detected input", markersize=4, alpha=0.7)
    ax.plot(times, target, "-", label="Target note", color="orange", linewidth=2, alpha=0.8)
    ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)", ylim=(50, F_MAX + 20), title=title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_spectrogram(y, sr, title=None):
    """Log-frequency spectrogram in dB."""
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    level = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(level, sr=sr, x_axis="time", y_axis="log", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title or "")
    return fig
