"""Streamlit user interface. Start it with: streamlit run app.py"""

import io

import soundfile as sf
import streamlit as st

from autotuner import DEFAULT_NOISE_GATE_DB, METHODS, autotune_audio
from autotuner.audio import load_audio
from autotuner.plots import plot_pitch, plot_spectrogram

MAX_SECONDS = 15


def to_wav(samples, sr):
    """WAV file as bytes. st.audio would amplify a plain array to full scale."""
    buffer = io.BytesIO()
    sf.write(buffer, samples, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


st.set_page_config(page_title="Auto-Tuner", layout="wide")

st.title("🎵 Music Pitch Detection and Auto-Tuning")
st.markdown("""
Efe Olgun, Mert Karahan  
**Instructions:** Upload a WAV file. Adjust the **Noise Gate** to ignore background hiss.
""")

# Sidebar controls
st.sidebar.header("Parameters")
method = st.sidebar.selectbox("Detection Method", METHODS)
noise_gate = st.sidebar.slider(
    "Noise Gate (dB)",
    -60,
    -10,
    DEFAULT_NOISE_GATE_DB,
    help="Signals below this volume are ignored.",
)
uploaded_file = st.sidebar.file_uploader("Upload Audio (WAV)", type=["wav"])

if uploaded_file is None:
    st.info("Upload a file to start.")
    st.stop()

# Everything stays in memory: files on disk would be shared between users.
audio_bytes = uploaded_file.getvalue()
try:
    info = sf.info(io.BytesIO(audio_bytes))
    channel = "mix"
    if info.channels > 1:
        channel = st.sidebar.selectbox(
            "Channel",
            ["mix", "left", "right"],
            help="Tuning needs a single voice. MIR-1K clips have the accompaniment "
            "on the left and the vocals on the right: choose right.",
        )
    y, sr = load_audio(io.BytesIO(audio_bytes), channel, MAX_SECONDS)
except (ValueError, sf.LibsndfileError) as error:
    st.error(f"Could not read this file: {error}")
    st.stop()

st.write(f"**Status:** Audio Loaded ({sr} Hz)")
if info.duration > MAX_SECONDS:
    st.warning(f"Only the first {MAX_SECONDS} seconds are processed.")
if len(y):
    st.audio(to_wav(y, sr), format="audio/wav")

# The result is kept with its settings, so that it survives page reruns and is not
# shown next to settings it was not made with.
settings = (uploaded_file.file_id, method, noise_gate, channel)

if st.sidebar.button("Run Auto-Tune"):
    try:
        with st.spinner("Analyzing and Tuning..."):
            result = autotune_audio(y, sr, method=method, silence_thresh_db=noise_gate)
        st.session_state["result"] = (settings, result)
    except ValueError as error:
        st.error(f"Could not tune this file: {error}")
        st.stop()

saved_settings, result = st.session_state.get("result", (None, None))
if saved_settings != settings:
    st.info("Press **Run Auto-Tune** to process the audio with these settings.")
    st.stop()

y_tuned, pitch, pitch_target = result
if not (pitch > 0).any():
    st.warning("No pitch was found, so nothing was corrected. Try a lower noise gate.")
else:
    st.success("Tuning Complete")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Pitch Correction")
    st.pyplot(plot_pitch(pitch, pitch_target, sr))
with col2:
    st.subheader("Spectrogram (Tuned)")
    st.pyplot(plot_spectrogram(y_tuned, sr, title="Corrected Audio Spectrum"))

st.write("### 🎧 Final Result")
output = to_wav(y_tuned, sr)
st.audio(output, format="audio/wav")
st.download_button("Download WAV", output, "tuned_output.wav", "audio/wav")
