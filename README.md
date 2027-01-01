# Music Pitch Detection and Auto-Tuning

Detects the pitch of a monophonic recording, such as a solo voice, and moves it to the
nearest musical note. The two pitch detectors and the phase vocoder are written with
NumPy and SciPy, and a Streamlit app shows the result.

By **Efe Olgun** and **Mert Karahan**, for the EE 473 course project.

![Detected pitch and target notes](docs/images/pitch_autocorrelation.png)

## Quick start

Needs Python 3.11 or newer.

```bash
git clone https://github.com/karahanmert3/autotune_project.git
cd autotune_project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Upload a WAV file in the browser window that opens. `examples/demo_off_key.wav` is a
synthetic off-key melody to try first. The app processes the first 15 seconds of a file.

The command line has no length limit:

```bash
python -m autotuner examples/demo_off_key.wav tuned.wav --plot pitch.png
python -m autotuner --help
```

## Stereo files and MIR-1K

The method needs a single voice. [MIR-1K](https://zenodo.org/records/3532216) clips are
stereo, with the **accompaniment on the left and the vocals on the right**. Choose the
`right` channel for them (`--channel right`). With `mix`, the detectors may follow the
accompaniment instead of the singer.

## How it works

1. **Preprocessing.** A Butterworth bandpass (80–1000 Hz) removes rumble and hiss. The
   signal is split into frames of 2048 samples, 512 samples apart. A noise gate skips quiet
   frames.
2. **Detection**, between 75 and 600 Hz, with one of two methods:
   - *Autocorrelation* finds the lag at which the center-clipped frame best matches itself.
   - *Cepstrum*, `|IFFT(log|FFT(x)|)|`, finds the spacing of the harmonics.

   Frames without a clear peak count as unvoiced. A median filter removes isolated jumps.
3. **Mapping.** Each pitch goes to the nearest MIDI note, `n = 69 + 12 log2(f0 / 440)`.
4. **Synthesis.** A phase vocoder with identity phase locking shifts the whole signal by an
   amount that changes over time. Unvoiced parts are not shifted.

## Results

`python scripts/evaluate.py` tunes the synthetic melody, whose notes are 30 to 42 cents off
(100 cents = 1 semitone), and prints this table. "Wrong pitch" counts frames more than 50
cents away from the true pitch. "Off-key" is the median distance from the intended note.

| Input | Method | Missed frames | Wrong pitch | Off-key before | Off-key after |
|---|---|---|---|---|---|
| Clean | autocorrelation | 0% | 0% | 36 cents | 1 cents |
| Clean | cepstrum | 0% | 0% | 36 cents | 1 cents |
| 20 dB SNR | autocorrelation | 0% | 0% | 36 cents | 1 cents |
| 20 dB SNR | cepstrum | 0% | 0% | 36 cents | 1 cents |
| 10 dB SNR | autocorrelation | 0% | 0% | 36 cents | 1 cents |
| 10 dB SNR | cepstrum | 0% | 19% | 36 cents | 3 cents |

A synthetic melody is easier than a real voice. In informal checks on speech recordings the
cepstrum made clearly more errors than autocorrelation, so autocorrelation is the default.

## Limitations

- Only one voice or instrument at a time; chords and backing tracks confuse the detectors.
- Notes are corrected to the nearest semitone, not to a chosen key. A note that is more than
  50 cents off moves to the wrong neighbour.
- Correction is immediate, so slides between notes turn into steps.

## Changes since the course submission

The four stages are the same. These parts were repaired or improved:

- **Synthesis.** Each frame used to be shifted separately with `librosa.effects.pitch_shift`.
  Every frame then restarted at the original phase, and overlap-adding them pulled the pitch
  back: at 44.1 kHz the output was as off-key as the input. The phase now continues from
  frame to frame.
- **Voicing.** Noise always got a pitch. Now a frame needs a clear peak.
- **Peak search.** Values at the edge of the search range could give huge or negative
  frequencies. Only true peaks count now.
- **Cepstrum.** Uses a Hann window, a spectral floor and peak interpolation.
- **Edges and level.** Clips shorter than one frame crashed or came back silent, the end of
  every file was cut, and the output was always amplified to full scale.
- **App.** Users shared the same temporary files, and results disappeared when a setting
  changed. Stereo files now have a channel selector.

## Project layout

```
app.py                       Streamlit app
autotuner/
  dsp_algorithms.py          filter, pitch detectors, note mapping
  phase_vocoder.py           time-varying pitch shift
  pipeline.py                the four stages together
  audio.py, plots.py         file reading and figures
  __main__.py                command line
scripts/evaluate.py          measurements, demo file and README figures
tests/                       automated tests
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

GitHub Actions runs both on every push.

## References

1. J. Laroche and M. Dolson, "Improved phase vocoder time-scale modification of audio,"
   *IEEE Transactions on Speech and Audio Processing*, 7(3), 323–332, 1999.
2. C.-L. Hsu and J.-S. R. Jang, "On the Improvement of Singing Voice Separation for Monaural
   Recordings Using the MIR-1K Dataset," *IEEE Transactions on Audio, Speech, and Language
   Processing*, 18(2), 310–319, 2010.
3. J. G. Proakis and D. G. Manolakis, *Digital Signal Processing: Principles, Algorithms, and
   Applications*, 4th ed., Prentice Hall, 2007.
