"""Command line: python -m autotuner input.wav output.wav"""

import argparse
import sys

import soundfile as sf

from .audio import CHANNELS, load_audio
from .pipeline import DEFAULT_NOISE_GATE_DB, METHODS, autotune_audio


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m autotuner",
        description="Correct a monophonic recording to the nearest musical notes.",
    )
    parser.add_argument("input", help="WAV file to tune")
    parser.add_argument("output", help="WAV file to write")
    parser.add_argument("--method", choices=METHODS, default=METHODS[0])
    parser.add_argument(
        "--noise-gate",
        type=float,
        default=DEFAULT_NOISE_GATE_DB,
        metavar="DB",
        help="frames below this level are not tuned (default: %(default)s dB)",
    )
    parser.add_argument(
        "--channel",
        choices=CHANNELS,
        default="mix",
        help="channel of a stereo file to use; MIR-1K vocals are on the right",
    )
    parser.add_argument("--plot", metavar="PNG", help="also save the pitch contour")
    args = parser.parse_args(argv)

    try:
        y, sr = load_audio(args.input, args.channel)
        tuned, pitch, target = autotune_audio(y, sr, args.method, args.noise_gate)
        sf.write(args.output, tuned, sr)
    except (ValueError, OSError, sf.LibsndfileError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.plot:
        from .plots import plot_pitch

        plot_pitch(pitch, target, sr, title=f"Pitch correction ({args.method})").savefig(
            args.plot, dpi=150
        )
    print(f"{args.output}: {len(y) / sr:.1f} s, {100 * (pitch > 0).mean():.0f}% of frames voiced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
