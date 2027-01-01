"""Measure the auto-tuner on a synthetic off-key melody with known pitch.

Writes the demo recording to examples/ and the README figures to docs/images/:

    python scripts/evaluate.py
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autotuner import HOP_LENGTH, METHODS, autotune_audio, detect_pitch  # noqa: E402
from autotuner.plots import plot_pitch, plot_spectrogram  # noqa: E402

SR = 22050
NOTES = [60, 62, 64, 67, 64, 62, 60, 57]  # MIDI numbers
ERRORS = [35, -40, 30, -35, 40, -30, 38, -42]  # how far off each note is, in cents


def make_melody(sr=SR, note_seconds=0.7, gap_seconds=0.1):
    """Voice-like melody. Returns the audio and its true pitch per sample (0 = silence)."""
    y, f0 = [], []
    t = np.arange(int(note_seconds * sr)) / sr
    fade = np.clip(np.minimum(t, t[::-1]) / 0.03, 0, 1)
    gap = np.zeros(int(gap_seconds * sr))
    for note, error in zip(NOTES, ERRORS, strict=True):
        vibrato = 8 * np.sin(2 * np.pi * 5.5 * t)
        pitch = 440 * 2 ** ((note - 69 + (error + vibrato) / 100) / 12)
        phase = 2 * np.pi * np.cumsum(pitch) / sr
        tone = sum(np.sin(k * phase + k * k) / k**1.3 for k in range(1, 13))
        y += [fade * tone, gap]
        f0 += [pitch, gap]
    y = np.concatenate(y)
    return 0.5 * y / np.max(np.abs(y)), np.concatenate(f0)


def cents(f, reference):
    return 1200 * np.log2(f / reference)


def evaluate(y, f0, sr, method):
    """Detection errors, and the distance from the intended note after tuning."""
    tuned, pitch, _ = autotune_audio(y, sr, method)
    truth = f0[np.minimum(np.arange(len(pitch)) * HOP_LENGTH, len(f0) - 1)]

    # Leave out note edges, where a frame holds two notes or partly silence.
    edge = int(np.ceil(1024 / HOP_LENGTH)) + 1
    steady = np.convolve(truth > 0, np.ones(2 * edge + 1), mode="same") > 2 * edge
    found = steady & (pitch > 0)
    wrong = np.abs(cents(pitch[found], truth[found])) > 50

    note = 440 * 2 ** (np.round(12 * np.log2(truth[steady] / 440)) / 12)
    after = detect_pitch(tuned, sr, "autocorrelation")[steady]
    after_error = np.abs(cents(np.maximum(after, 1), note))
    before_error = np.abs(cents(truth[steady], note))
    return {
        "missed": 100 * (1 - found.sum() / steady.sum()),
        "wrong": 100 * wrong.sum() / steady.sum(),
        "before": np.median(before_error),
        "after": np.median(after_error),
    }


def main():
    y, f0 = make_melody()
    sf.write(ROOT / "examples" / "demo_off_key.wav", y, SR)

    noise = np.random.default_rng(0).standard_normal(len(y))
    rms = np.sqrt(np.mean(y**2))
    print("| Input | Method | Missed frames | Wrong pitch | Off-key before | Off-key after |")
    print("|---|---|---|---|---|---|")
    for name, snr in (("Clean", None), ("20 dB SNR", 20), ("10 dB SNR", 10)):
        noisy = y if snr is None else y + noise * rms * 10 ** (-snr / 20)
        for method in METHODS:
            r = evaluate(noisy, f0, SR, method)
            print(
                f"| {name} | {method} | {r['missed']:.0f}% | {r['wrong']:.0f}% "
                f"| {r['before']:.0f} cents | {r['after']:.0f} cents |"
            )

    images = ROOT / "docs" / "images"
    for method in METHODS:
        tuned, pitch, target = autotune_audio(y, SR, method)
        plot_pitch(pitch, target, SR, f"Pitch correction ({method})").savefig(
            images / f"pitch_{method}.png", dpi=110
        )
    tuned, _, _ = autotune_audio(y, SR)
    plot_spectrogram(tuned, SR, "Tuned output").savefig(images / "spectrogram_tuned.png", dpi=110)


if __name__ == "__main__":
    main()
