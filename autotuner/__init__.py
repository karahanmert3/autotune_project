"""Pitch detection and auto-tuning for monophonic recordings."""

from .pipeline import (
    DEFAULT_NOISE_GATE_DB,
    FRAME_LENGTH,
    HOP_LENGTH,
    METHODS,
    autotune_audio,
    detect_pitch,
)

__all__ = [
    "DEFAULT_NOISE_GATE_DB",
    "FRAME_LENGTH",
    "HOP_LENGTH",
    "METHODS",
    "autotune_audio",
    "detect_pitch",
]
