import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
from matplotlib import pyplot
import tempfile
import os

st.set_page_config(
    page_title="SonicMuse | Genre Classification",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');

:root {
    --ink: #f7f7fb;
    --muted: #aaaac0;
    --violet: #8b5cf6;
    --pink: #d946ef;
    --panel: rgba(26, 23, 56, 0.78);
}

html, body, [class*="css"] {
    font-family: "DM Sans", sans-serif;
}

::selection {
    background: rgba(181, 140, 255, 0.35);
    color: #ffffff;
}

::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-track {
    background: #0d0c1d;
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #805ad5, #d946ef);
    border: 3px solid #0d0c1d;
    border-radius: 999px;
}

.stApp {
    background:
        radial-gradient(circle at 20% 12%, rgba(73, 52, 161, 0.12), transparent 18rem),
        radial-gradient(circle at 86% 8%, rgba(139, 92, 246, 0.20), transparent 24rem),
        radial-gradient(circle at 8% 86%, rgba(217, 70, 239, 0.10), transparent 25rem),
        linear-gradient(135deg, #0d0c1d 0%, #15132c 100%);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    opacity: 0.22;
    background-image:
        linear-gradient(rgba(255, 255, 255, 0.018) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.018) 1px, transparent 1px);
    background-size: 46px 46px;
    mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.7), transparent 82%);
}

[data-testid="stAppViewContainer"] > .main {
    animation: page-enter 0.65s cubic-bezier(0.2, 0.75, 0.25, 1) both;
}

@keyframes page-enter {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 20% 12%, rgba(139, 92, 246, 0.10), transparent 13rem),
        rgba(10, 9, 25, 0.94);
    border-right: 1px solid rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(18px);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    color: var(--ink);
}

section[data-testid="stSidebar"] .stSelectbox label {
    color: var(--muted) !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 700;
}

.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
}

h1, h2, h3 {
    font-family: "Manrope", sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.035em;
}

p, li, label, [data-testid="stMarkdownContainer"] {
    color: #cfcede;
}

.stSelectbox > div > div,
.stTextInput > div > div,
.stFileUploader > div {
    background: rgba(255, 255, 255, 0.055) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 14px !important;
}

.stSelectbox [data-baseweb="select"] > div {
    background: transparent !important;
    color: var(--ink) !important;
}

.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    min-height: 48px;
    border: 0;
    border-radius: 12px;
    background: linear-gradient(135deg, #805ad5 0%, #b44ddd 100%);
    color: white;
    font-weight: 700;
    box-shadow: 0 10px 28px rgba(139, 92, 246, 0.22);
    transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
    position: relative;
    overflow: hidden;
}

.stButton > button::before,
.stFormSubmitButton > button::before {
    content: "";
    position: absolute;
    inset: 0;
    transform: translateX(-110%);
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.20), transparent);
    transition: transform 0.55s ease;
}

.stButton > button:hover::before,
.stFormSubmitButton > button:hover::before {
    transform: translateX(110%);
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-2px);
    border: 0;
    color: white;
    box-shadow: 0 14px 34px rgba(139, 92, 246, 0.34);
}

.stFileUploader section {
    background: rgba(255, 255, 255, 0.035) !important;
    border: 1px dashed rgba(184, 174, 220, 0.42) !important;
    border-radius: 18px;
}

.stFileUploader [data-testid="stUploadedFile"] {
    background: rgba(139, 92, 246, 0.10);
    border: 1px solid rgba(139, 92, 246, 0.22);
    border-radius: 12px;
}

div[data-testid="stAudio"] {
    border-radius: 16px;
    overflow: hidden;
}

.hero {
    min-height: 390px;
    display: flex;
    align-items: center;
    position: relative;
    overflow: hidden;
    margin-bottom: 1.5rem;
    padding: 3.8rem 4rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 28px;
    background:
        linear-gradient(100deg, rgba(24, 21, 53, 0.98) 12%, rgba(24, 21, 53, 0.76) 58%, rgba(24, 21, 53, 0.20)),
        radial-gradient(circle at 78% 50%, rgba(217, 70, 239, 0.35), rgba(139, 92, 246, 0.12) 30%, transparent 58%);
    box-shadow: 0 24px 70px rgba(5, 4, 18, 0.24);
}

.hero::before {
    content: "";
    position: absolute;
    width: 180px;
    height: 180px;
    right: 13%;
    top: 50%;
    transform: translateY(-50%);
    border-radius: 50%;
    background: radial-gradient(circle, rgba(217, 70, 239, 0.24), rgba(139, 92, 246, 0.08) 40%, transparent 70%);
    filter: blur(2px);
    animation: hero-glow 5s ease-in-out infinite alternate;
}

@keyframes hero-glow {
    from { transform: translateY(-50%) scale(0.88); opacity: 0.55; }
    to { transform: translateY(-50%) scale(1.12); opacity: 1; }
}

.hero::after {
    content: "";
    position: absolute;
    width: 340px;
    height: 340px;
    right: 4%;
    top: 50%;
    transform: translateY(-50%);
    border-radius: 50%;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow:
        0 0 0 38px rgba(139, 92, 246, 0.045),
        0 0 0 76px rgba(139, 92, 246, 0.025);
}

.hero-copy {
    max-width: 640px;
    position: relative;
    z-index: 1;
}

.eyebrow {
    color: #c9b7ff !important;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}

.hero h1 {
    max-width: 620px;
    margin: 0.7rem 0 1rem;
    font-size: clamp(2.7rem, 6vw, 5.4rem);
    line-height: 0.98;
}

.hero p {
    max-width: 560px;
    font-size: 1.08rem;
    line-height: 1.75;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 1.25rem 0;
}

.feature-card, .info-card, .prediction-card {
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    background: var(--panel);
    backdrop-filter: blur(14px);
}

.feature-card, .info-card, .prediction-card {
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease, background 0.25s ease;
}

.feature-card:hover, .info-card:hover, .prediction-card:hover {
    transform: translateY(-5px);
    border-color: rgba(181, 140, 255, 0.25);
    background: rgba(31, 27, 67, 0.86);
    box-shadow: 0 18px 42px rgba(5, 4, 18, 0.22);
}

.feature-card {
    min-height: 155px;
    padding: 1.35rem;
}

.feature-icon {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    margin-bottom: 1rem;
    border-radius: 12px;
    background: rgba(139, 92, 246, 0.15);
    color: #c5aaff;
    font-size: 1.2rem;
    transition: transform 0.25s ease, background 0.25s ease;
}

.feature-card:hover .feature-icon {
    transform: rotate(-5deg) scale(1.08);
    background: rgba(139, 92, 246, 0.24);
}

.feature-card h3 {
    margin: 0 0 0.35rem;
    font-size: 1.02rem;
}

.feature-card p {
    margin: 0;
    color: var(--muted);
    font-size: 0.9rem;
}

.info-card {
    height: 100%;
    padding: 1.8rem;
}

.info-card h3 {
    margin-top: 0;
}

.prediction-card {
    padding: 1.6rem;
}

.prediction-card h3 {
    margin-top: 0;
}

.genre-result {
    margin-top: 1.2rem;
    padding: 2rem 1.5rem;
    text-align: center;
    border: 1px solid rgba(180, 77, 221, 0.32);
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(217, 70, 239, 0.08));
    position: relative;
    overflow: hidden;
    animation: result-enter 0.52s cubic-bezier(0.2, 0.75, 0.25, 1) both;
}

.genre-result::after {
    content: "";
    position: absolute;
    width: 120px;
    height: 120px;
    right: -70px;
    bottom: -80px;
    border-radius: 50%;
    background: rgba(217, 70, 239, 0.16);
    filter: blur(8px);
}

@keyframes result-enter {
    from { opacity: 0; transform: scale(0.94) translateY(8px); }
    to { opacity: 1; transform: scale(1) translateY(0); }
}

.genre-result small {
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-weight: 800;
}

.genre-result strong {
    display: block;
    margin-top: 0.35rem;
    color: #d8c9ff;
    font-family: "Manrope", sans-serif;
    font-size: clamp(2rem, 5vw, 3.2rem);
    text-transform: capitalize;
}

@media (max-width: 760px) {
    .block-container {
        max-width: 100%;
        width: 100%;
        padding: 0.8rem 0.85rem 1.75rem;
    }
    [data-testid="stHorizontalBlock"] {
        flex-direction: column;
        align-items: stretch;
        gap: 0.75rem !important;
    }
    [data-testid="stHorizontalBlock"] [data-testid="column"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 100% !important;
    }
    .hero {
        min-height: 300px;
        margin-bottom: 1rem;
        padding: 2rem 1.25rem;
        border-radius: 20px;
    }
    .hero-copy {
        max-width: 100%;
    }
    .hero h1 {
        max-width: 100%;
        margin: 0.55rem 0 0.85rem;
        font-size: clamp(2.25rem, 12vw, 3.2rem);
        line-height: 1;
    }
    .hero p {
        max-width: 95%;
        font-size: 0.96rem;
        line-height: 1.6;
    }
    .hero::after {
        width: 220px;
        height: 220px;
        right: -110px;
        opacity: 0.38;
    }
    .hero::before {
        right: -40px;
        width: 150px;
        height: 150px;
        opacity: 0.7;
    }
    .feature-grid {
        grid-template-columns: 1fr;
        gap: 0.75rem;
    }
    .feature-card,
    .info-card,
    .prediction-card {
        min-width: 0;
        padding: 1.25rem;
        border-radius: 16px;
    }
    .feature-card {
        min-height: 0;
    }
    .prediction-card {
        height: auto;
    }
    h1 {
        overflow-wrap: anywhere;
    }
    h1[style] {
        font-size: 2.35rem !important;
        margin-bottom: 1rem !important;
    }
    .genre-result {
        padding: 1.4rem 1rem;
    }
    .genre-result strong {
        font-size: clamp(1.75rem, 11vw, 2.6rem);
    }
    .stButton > button,
    .stFormSubmitButton > button {
        min-height: 52px;
    }
    div[data-testid="stFileUploader"] {
        width: 100%;
    }
    div[data-testid="stAudio"] {
        width: 100%;
    }
    section[data-testid="stSidebar"] {
        max-width: 82vw;
    }
    section[data-testid="stSidebar"] > div {
        padding: 1.25rem 1rem;
    }
}

@media (max-width: 420px) {
    .block-container {
        padding-left: 0.65rem;
        padding-right: 0.65rem;
    }
    .hero {
        min-height: 280px;
        padding: 1.75rem 1.1rem;
    }
    .eyebrow {
        font-size: 0.68rem;
    }
    .feature-card,
    .info-card,
    .prediction-card {
        padding: 1.1rem;
    }
}
</style>
""", unsafe_allow_html=True)

#Function
@st.cache_resource()
def load_model():
    base_dir = os.path.dirname(__file__)
    candidate_paths = [
        os.path.join(base_dir, 'Trained_model.h5'),
        os.path.join(os.getcwd(), 'Trained_model.h5')
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            try:
                return tf.keras.models.load_model(p)
            except Exception as e:
                st.error(f"Error loading model: {e}")
                raise
    st.error("Model file 'Trained_model.h5' not found. Place it in the project root and retry.")
    raise FileNotFoundError("Trained_model.h5 not found in expected locations.")


# Load and preprocess audio data
def load_and_preprocess_data(file_path, target_shape=(150, 150)):
    data = []
    audio_data, sample_rate = librosa.load(file_path, sr=None)
    chunk_duration = 4  # seconds
    overlap_duration = 2  # seconds
    chunk_samples = int(chunk_duration * sample_rate)
    overlap_samples = int(overlap_duration * sample_rate)

    if len(audio_data) == 0:
        raise ValueError("The uploaded audio file contains no readable audio samples.")

    if len(audio_data) < chunk_samples:
        audio_data = np.pad(audio_data, (0, chunk_samples - len(audio_data)))

    num_chunks = int(np.ceil((len(audio_data) - chunk_samples) / (chunk_samples - overlap_samples))) + 1
    for i in range(num_chunks):
        start = i * (chunk_samples - overlap_samples)
        end = start + chunk_samples
        chunk = audio_data[start:end]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        mel_spectrogram = librosa.feature.melspectrogram(y=chunk, sr=sample_rate)
        # Convert to log scale (dB) and normalize
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        mel_spectrogram = (mel_spectrogram - np.min(mel_spectrogram)) / (np.max(mel_spectrogram) - np.min(mel_spectrogram) + 1e-6)
        # Resize to target shape using tf.image.resize
        mel_spectrogram = np.expand_dims(mel_spectrogram, axis=-1)  # (height, width, 1)
        mel_spectrogram = tf.image.resize(mel_spectrogram, target_shape).numpy()
        data.append(mel_spectrogram)
    # Add batch dimension
    return np.array(data)



#Tensorflow Model Prediction
def model_prediction(X_test, model=None):
    if model is None:
        model = load_model()
    try:
        # Ensure input shape is (batch, height, width, channels)
        if len(X_test.shape) == 3:
            X_test = np.expand_dims(X_test, axis=0)
        y_pred = model.predict(X_test)
        predicted_categories = np.argmax(y_pred, axis=1)
        unique_elements, counts = np.unique(predicted_categories, return_counts=True)
        max_count = np.max(counts)
        max_elements = unique_elements[counts == max_count]
        return max_elements[0]
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return None



#sidebar
st.sidebar.markdown("""
<div style="margin-bottom:1.5rem">
  <div style="font-family:'Manrope',sans-serif;font-size:1.25rem;font-weight:800;color:#f7f7fb">
    <span style="color:#b58cff">●</span> SonicMuse
  </div>
  <div style="color:#88879f;font-size:.78rem;margin-top:.2rem">AI Music Intelligence</div>
</div>
""", unsafe_allow_html=True)
app_mode = st.sidebar.selectbox("Select Page",["Home","About Project","Prediction"])

## Main Page
if(app_mode=="Home"):
    st.markdown("""
    <section class="hero">
      <div class="hero-copy">
        <div class="eyebrow">AI-powered audio analysis</div>
        <h1>Discover the sound within.</h1>
        <p>Upload a track and let our deep learning model identify its musical genre in seconds.</p>
      </div>
    </section>
    """, unsafe_allow_html=True)
    # Try to load a home image if available; skip silently if not found
    possible_images = [
        os.path.join(os.path.dirname(__file__), 'music_genre_home.png'),
        os.path.join(os.path.dirname(__file__), 'images', 'music_genre_home.png')
    ]
    for img in possible_images:
        if os.path.exists(img):
            st.image(img, use_column_width=True)
            break
    st.markdown("""
    <div class="feature-grid">
      <div class="feature-card">
        <div class="feature-icon">01</div>
        <h3>Upload a track</h3>
        <p>Choose an MP3 or WAV audio file from your device.</p>
      </div>
      <div class="feature-card">
        <div class="feature-icon">02</div>
        <h3>AI analysis</h3>
        <p>Mel spectrograms reveal the patterns that define a genre.</p>
      </div>
      <div class="feature-card">
        <div class="feature-icon">03</div>
        <h3>Instant result</h3>
        <p>Receive a prediction across 10 supported music genres.</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        st.markdown("""
        <div class="info-card">
          <div class="eyebrow">How it works</div>
          <h3>From audio to insight</h3>
          <p>Your track is split into overlapping segments, transformed into Mel spectrograms, and analyzed by a convolutional neural network. The most frequent prediction becomes the final genre.</p>
        </div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("""
        <div class="info-card">
          <div class="eyebrow">Genres</div>
          <h3>10 styles supported</h3>
          <p>Blues · Classical · Country · Disco · Hiphop · Jazz · Metal · Pop · Reggae · Rock</p>
        </div>
        """, unsafe_allow_html=True)



#About Project
elif(app_mode=="About Project"):
    st.markdown("""
    <div class="eyebrow">The project</div>
    <h1 style="font-size:3.2rem;margin-bottom:1.4rem">Sound, visualized.</h1>
    """, unsafe_allow_html=True)

    top_left, top_right = st.columns(2, gap="medium")
    with top_left:
        st.markdown("""
        <div class="info-card">
          <div class="eyebrow">About</div>
          <h3>Understanding musical identity</h3>
          <p>Music can be felt, but it can also be analyzed. This project explores how rhythm, texture, pitch, and timbre help distinguish one genre from another and turns those characteristics into visual data.</p>
        </div>
        """, unsafe_allow_html=True)
    with top_right:
        st.markdown("""
        <div class="info-card">
          <div class="eyebrow">Dataset</div>
          <h3>GTZAN collection</h3>
          <p>Ten genres with 100 tracks each, totaling 1,000 curated 30-second clips—the well-known GTZAN benchmark used for music information retrieval.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    bottom_left, bottom_right = st.columns(2, gap="medium")
    with bottom_left:
        st.markdown("""
        <div class="info-card">
          <h3>What the model sees</h3>
          <p>Audio is converted into Mel spectrogram images. Each image represents frequency and intensity over time, giving the neural network a rich visual pattern to learn from.</p>
        </div>
        """, unsafe_allow_html=True)
    with bottom_right:
        st.markdown("""
        <div class="info-card">
          <h3>Feature data</h3>
          <p>The package includes 30-second and 3-second CSV feature sets, enabling both track-level and chunk-level experimentation with classical and deep learning models.</p>
        </div>
        """, unsafe_allow_html=True)

    

#Prediction Page
elif(app_mode=="Prediction"):
    st.markdown("""
    <div class="eyebrow">Genre classifier</div>
    <h1 style="font-size:3.2rem;margin-bottom:1.4rem">Test a track.</h1>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="medium")
    with left:
        st.markdown('<div class="prediction-card"><h3>Audio input</h3>', unsafe_allow_html=True)
        test_mp3 = st.file_uploader(
            "Upload an audio file",
            type=["mp3", "wav", "flac", "ogg", "m4a"],
            help="Supported formats: MP3, WAV, FLAC, OGG, and M4A"
        )
        filepath = None
        model = load_model()
        if test_mp3 is not None:
            file_extension = os.path.splitext(test_mp3.name)[1].lower()
            if file_extension not in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}:
                st.error("Unsupported audio format. Please upload MP3, WAV, FLAC, OGG, or M4A.")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                    tmp_file.write(test_mp3.read())
                    filepath = tmp_file.name
                st.audio(test_mp3)

        predict_clicked = st.button("Analyze genre")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="prediction-card"><h3>Prediction</h3>', unsafe_allow_html=True)
        result_label = None
        if predict_clicked:
            if not filepath:
                st.error("Please upload an audio file first.")
            else:
                with st.spinner("Analyzing audio patterns..."):
                    try:
                        X_test = load_and_preprocess_data(filepath)
                        result_index = model_prediction(X_test, model=model)
                        if result_index is not None:
                            label = ['blues', 'classical','country','disco','hiphop','jazz','metal','pop','reggae','rock']
                            result_label = label[result_index]
                            st.balloons()
                    except Exception as e:
                        st.error(f"Could not process this audio file: {e}")
                    finally:
                        if filepath and os.path.exists(filepath):
                            os.remove(filepath)

        if result_label:
            st.markdown(f"""
            <div class="genre-result">
              <small>Detected genre</small>
              <strong>{result_label}</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="genre-result">
              <small>Status</small>
              <strong style="font-size:1.15rem;color:#aaaac0">Ready to analyze</strong>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

       
