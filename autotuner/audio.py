"""Reading audio files."""

import soundfile as sf

CHANNELS = ("mix", "left", "right")


def load_audio(file, channel="mix", max_seconds=None):
    """Read an audio file as mono.

    Parameters
    ----------
    file : path or file-like object
    channel : "mix" averages all channels; "left" or "right" picks one of them.
        Use "right" for MIR-1K clips: their left channel is the accompaniment.
        Mono files ignore this setting.
    max_seconds : read at most this many seconds

    Returns
    -------
    y : 1-D float array
    sr : sample rate in Hz
    """
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel!r}. Choose one of {CHANNELS}.")
    with sf.SoundFile(file) as f:
        sr = f.samplerate
        frames = -1 if max_seconds is None else int(max_seconds * sr)
        data = f.read(frames, always_2d=True)

    if data.shape[1] == 1 or channel == "left":
        return data[:, 0], sr
    if channel == "right":
        return data[:, 1], sr
    return data.mean(axis=1), sr
