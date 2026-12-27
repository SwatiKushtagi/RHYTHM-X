"""
=================================================================
RHYTHM-X
Explainable ECG Intelligence Platform
=================================================================

Project:
An Explainable Deep Learning Framework for Early Detection and
Localisation of Hrid-Mamsa-Kshaya using Hrid-Lekha-Chitra.

RHYTHM-X is the user-facing identity of the research platform.

Backend modules:
    MIT-BIH
    PTB V5.2
    PTB-XL

IMPORTANT:
This is a student/research prototype.
It is NOT a medical device and NOT a diagnostic system.
"""

# ==============================================================
# IMPORTS
# ==============================================================

from pathlib import Path
import tempfile
import os
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except Exception:
    tf = None
    load_model = None

try:
    from scipy.io import loadmat
except Exception:
    loadmat = None

try:
    from scipy.signal import resample
except Exception:
    resample = None


# ==============================================================
# PAGE CONFIG
# ==============================================================

st.set_page_config(
    page_title="RHYTHM-X | ECG Intelligence",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==============================================================
# PROJECT PATHS
# ==============================================================

APP_DIR = Path(__file__).resolve().parent

MODEL_DIR = APP_DIR / "models"
RESULT_DIR = APP_DIR / "results"


MODEL_CANDIDATES = {

    "mitbih": [
        MODEL_DIR / "mitbih" / "mitbih_cnn_bilstm_best_v1.keras",
        MODEL_DIR / "mitbih" / "mitbih_cnn_bilstm_final_v1.keras",
        MODEL_DIR / "mitbih_cnn_bilstm_best_v1.keras",
        MODEL_DIR / "mitbih_cnn_bilstm_final_v1.keras",
        Path(
            r"S:\ECG_Multimodel\models\mitbih"
            r"\mitbih_cnn_bilstm_best_v1.keras"
        ),
        Path(
            r"S:\ECG_Multimodel\models\mitbih"
            r"\mitbih_cnn_bilstm_final_v1.keras"
        ),
    ],

    "ptbxl": [
        MODEL_DIR / "ptbxl_cnn_bilstm_best_v3.keras",
        MODEL_DIR / "ptbxl_cnn_bilstm_final_v3.keras",
        MODEL_DIR / "ptbxl" / "ptbxl_cnn_bilstm_best_v3.keras",
        MODEL_DIR / "ptbxl" / "ptbxl_cnn_bilstm_final_v3.keras",
        Path(
            r"S:\ECG_Multimodel\models"
            r"\ptbxl_cnn_bilstm_best_v3.keras"
        ),
        Path(
            r"S:\ECG_Multimodel\models"
            r"\ptbxl_cnn_bilstm_final_v3.keras"
        ),
        MODEL_DIR / "ptbxl_cnn_bilstm_best_v5.keras",
        Path(
            r"S:\ECG_Multimodel\models"
            r"\ptbxl_cnn_bilstm_best_v5.keras"
        ),
    ],

    "ptb": [
        MODEL_DIR / "ptb_cnn_bilstm_v5_2_best.keras",
        MODEL_DIR / "ptb" / "ptb_cnn_bilstm_v5_2_best.keras",
        Path(
            r"S:\ECG_Multimodel\models"
            r"\ptb_cnn_bilstm_v5_2_best.keras"
        ),
    ],
}


# ==============================================================
# LABELS
# ==============================================================

MIT_LABELS = {
    0: ("N", "Normal"),
    1: ("S", "Supraventricular ectopic"),
    2: ("V", "Ventricular ectopic"),
    3: ("F", "Fusion"),
    4: ("Q", "Unknown / paced"),
}

PTBXL_LABELS = {
    0: ("NORM", "Normal"),
    1: ("MI", "Myocardial Infarction"),
    2: ("HYP", "Hypertrophy"),
    3: ("CD", "Conduction Disturbance"),
    4: ("STTC", "ST/T Change"),
}

PTB_LABELS = {
    0: ("NON-MI", "Non-Myocardial Infarction"),
    1: ("MI", "Myocardial Infarction"),
}

PTB_LEAD_NAMES = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]


# ==============================================================
# CITY LIST
# ==============================================================

CITIES = [
    "Bengaluru",
    "Hubballi-Dharwad",
    "Gadag",
    "Mysuru",
    "Mangaluru",
    "Belagavi",
    "Hyderabad",
    "Chennai",
    "Pune",
    "Mumbai",
    "Delhi",
]


# ==============================================================
# GLOBAL CSS
# ==============================================================

st.markdown(
    """
<style>

/* ============================================================
   GLOBAL
   ============================================================ */

.stApp {
    background:
        radial-gradient(
            circle at 90% 5%,
            rgba(37, 183, 174, 0.10),
            transparent 25%
        ),
        radial-gradient(
            circle at 5% 20%,
            rgba(28, 102, 150, 0.08),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #f8fbfd 0%,
            #ffffff 50%,
            #f5f9fb 100%
        );
}

.main .block-container {
    max-width: 1250px;
    padding-top: 1rem;
    padding-bottom: 4rem;
}

/* ============================================================
   HIDE STREAMLIT DEFAULT ELEMENTS
   ============================================================ */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

/* ============================================================
   TOP NAVIGATION
   ============================================================ */

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 4px 22px 4px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-symbol {
    width: 45px;
    height: 45px;
    border-radius: 14px;
    background:
        linear-gradient(
            135deg,
            #083b5c,
            #0f7c7b
        );
    display: flex;
    align-items: center;
    justify-content: center;
    color: white !important;
    font-size: 23px;
    box-shadow:
        0 8px 22px rgba(7, 70, 94, 0.18);
}

.brand-name {
    font-size: 20px;
    font-weight: 850;
    letter-spacing: 0.5px;
    color: #082c43 !important;
}

.brand-sub {
    font-size: 11px;
    color: #728391 !important;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

.top-status {
    background: rgba(255,255,255,0.80);
    border: 1px solid #dfe9ee;
    padding: 8px 13px;
    border-radius: 999px;
    font-size: 12px;
    color: #326272 !important;
}

/* ============================================================
   HERO
   ============================================================ */

.hero-new {
    position: relative;
    overflow: hidden;
    min-height: 420px;
    padding: 60px 55px;
    border-radius: 32px;
    background:
        radial-gradient(
            circle at 85% 30%,
            rgba(44, 196, 181, 0.25),
            transparent 25%
        ),
        linear-gradient(
            135deg,
            #06253c 0%,
            #073d59 48%,
            #08716f 100%
        );
    box-shadow:
        0 25px 60px rgba(5, 42, 62, 0.20);
}

.hero-grid {
    position: absolute;
    inset: 0;
    opacity: 0.08;
    background-image:
        linear-gradient(
            rgba(255,255,255,.5) 1px,
            transparent 1px
        ),
        linear-gradient(
            90deg,
            rgba(255,255,255,.5) 1px,
            transparent 1px
        );
    background-size: 40px 40px;
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 650px;
}

.hero-kicker {
    color: #8de5dc !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 800;
    margin-bottom: 15px;
}

.hero-new h1 {
    color: white !important;
    font-size: 50px;
    line-height: 1.05;
    font-weight: 900;
    margin: 0 0 18px 0;
}

.hero-new p {
    color: #e4f5f6 !important;
    font-size: 17px;
    line-height: 1.7;
    max-width: 620px;
}

.hero-heart {
    position: absolute;
    right: 7%;
    top: 27%;
    width: 330px;
    height: 160px;
    opacity: 0.95;
}

.heartbeat-line {
    fill: none;
    stroke: #72e5d8;
    stroke-width: 3;
    stroke-linecap: round;
    stroke-linejoin: round;
    filter:
        drop-shadow(
            0 0 8px rgba(102, 231, 217, 0.65)
        );
}

.hero-orb {
    position: absolute;
    width: 250px;
    height: 250px;
    right: 0;
    bottom: -110px;
    border-radius: 50%;
    background: rgba(93, 231, 217, 0.08);
}

/* ============================================================
   SECTION
   ============================================================ */

.section-title {
    margin-top: 35px;
    margin-bottom: 20px;
    color: #082c43 !important;
    font-size: 28px;
    font-weight: 850;
}

.section-subtitle {
    color: #71818d !important;
    font-size: 14px;
    margin-top: -10px;
    margin-bottom: 25px;
}

/* ============================================================
   CARDS
   ============================================================ */

.card-new {
    background: rgba(255,255,255,0.90);
    border: 1px solid #e1eaef;
    border-radius: 22px;
    padding: 25px;
    box-shadow:
        0 12px 32px rgba(22, 54, 72, 0.06);
    margin-bottom: 18px;
}

.card-new h3 {
    color: #092f47 !important;
    margin-top: 0;
}

.card-new p,
.card-new li {
    color: #4a5b67 !important;
    line-height: 1.65;
}

/* ============================================================
   FEATURE CARDS
   ============================================================ */

.feature-card {
    min-height: 205px;
    padding: 25px;
    border-radius: 22px;
    background: #ffffff;
    border: 1px solid #e4edf1;
    transition: all 0.25s ease;
    box-shadow:
        0 10px 30px rgba(18, 49, 67, 0.05);
}

.feature-icon {
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #edf8f7;
    border-radius: 15px;
    font-size: 22px;
    margin-bottom: 17px;
}

.feature-card h3 {
    color: #092f47 !important;
    margin-bottom: 8px;
}

.feature-card p {
    color: #6a7883 !important;
    font-size: 14px;
    line-height: 1.55;
}

/* ============================================================
   UPLOAD CARD
   ============================================================ */

.upload-zone {
    padding: 35px;
    border: 1.5px dashed #a8cbd0;
    border-radius: 24px;
    background:
        linear-gradient(
            135deg,
            #f8fcfc,
            #f3fafb
        );
    text-align: center;
    margin-bottom: 20px;
}

.upload-icon {
    font-size: 42px;
    margin-bottom: 8px;
}

.upload-zone h3 {
    color: #083650 !important;
    margin: 5px;
}

.upload-zone p {
    color: #71828d !important;
}

/* ============================================================
   RESULT HERO
   ============================================================ */

.result-hero {
    padding: 35px;
    border-radius: 28px;
    margin: 25px 0;
    background: white;
    border: 1px solid #dfe9ed;
    box-shadow:
        0 18px 45px rgba(21, 56, 75, 0.08);
}

.result-label {
    color: #71828b !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 800;
}

.result-main {
    font-size: 36px;
    font-weight: 900;
    color: #092f47 !important;
    margin: 5px 0 10px 0;
}

.result-description {
    color: #52636e !important;
    font-size: 15px;
    line-height: 1.7;
}

/* ============================================================
   STATUS
   ============================================================ */

.status-good {
    padding: 20px;
    border-radius: 18px;
    background: #effaf5;
    border: 1px solid #c5ead5;
    color: #145d3a !important;
    margin: 15px 0;
}

.status-warn {
    padding: 20px;
    border-radius: 18px;
    background: #fff9e9;
    border: 1px solid #f0dc9e;
    color: #705600 !important;
    margin: 15px 0;
}

.status-danger {
    padding: 20px;
    border-radius: 18px;
    background: #fff2f2;
    border: 1px solid #efc0c0;
    color: #842222 !important;
    margin: 15px 0;
}

.status-info {
    padding: 20px;
    border-radius: 18px;
    background: #eff7fb;
    border: 1px solid #cce1ec;
    color: #1c526d !important;
    margin: 15px 0;
}

/* ============================================================
   STEP INDICATOR
   ============================================================ */

.step-row {
    display: flex;
    gap: 8px;
    margin: 25px 0;
}

.step {
    flex: 1;
    height: 6px;
    border-radius: 10px;
    background: #dfe9ed;
}

.step.active {
    background:
        linear-gradient(
            90deg,
            #0b6575,
            #36b7aa
        );
}

/* ============================================================
   METRICS
   ============================================================ */

.clean-metric {
    padding: 20px;
    border-radius: 18px;
    background: #ffffff;
    border: 1px solid #e3ebef;
    text-align: center;
}

.clean-metric-number {
    color: #0a5369 !important;
    font-size: 28px;
    font-weight: 900;
}

.clean-metric-label {
    color: #77858e !important;
    font-size: 12px;
}

/* ============================================================
   PILLS
   ============================================================ */

.pill {
    display: inline-block;
    padding: 6px 11px;
    margin: 3px;
    border-radius: 999px;
    background: #eef7f8;
    color: #176072 !important;
    font-size: 11px;
    font-weight: 700;
}

/* ============================================================
   CHAT
   ============================================================ */

.chat-user {
    background: #e8f5f6;
    color: #193e4c !important;
    border-radius: 18px;
    padding: 15px 18px;
    margin: 10px 0 10px 18%;
}

.chat-bot {
    background: white;
    color: #2e4652 !important;
    border: 1px solid #e0e9ed;
    border-radius: 18px;
    padding: 15px 18px;
    margin: 10px 18% 10px 0;
}

/* ============================================================
   SIDEBAR
   ============================================================ */

[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            #062238,
            #07374e
        );
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* ============================================================
   BUTTONS
   ============================================================ */

.stButton button,
.stFormSubmitButton button {
    border-radius: 13px !important;
    min-height: 45px;
    font-weight: 800 !important;
}

/* ============================================================
   FILE UPLOADER
   ============================================================ */

[data-testid="stFileUploader"] {
    background: white;
    border-radius: 17px;
}

/* ============================================================
   EXPANDERS
   ============================================================ */

[data-testid="stExpander"] {
    border: 1px solid #e1eaee !important;
    border-radius: 16px !important;
    background: white !important;
}

/* ============================================================
   FOOTER
   ============================================================ */

.footer {
    text-align: center;
    color: #8a979f !important;
    font-size: 11px;
    padding: 50px 0 10px 0;
    line-height: 1.7;
}

</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================
# HELPERS
# ==============================================================

def safe_html(text):
    return html.escape(str(text))


def find_existing_model(kind):

    for path in MODEL_CANDIDATES[kind]:

        if path.exists():
            return path

    return None


@st.cache_resource(show_spinner=False)
def load_ecg_model(path_string):

    if load_model is None:

        raise RuntimeError(
            "TensorFlow/Keras could not be imported."
        )

    return load_model(
        path_string,
        compile=False
    )


def safe_load_model(kind):

    path = find_existing_model(kind)

    if path is None:

        return (
            None,
            None,
            f"No {kind.upper()} model was found."
        )

    try:

        model = load_ecg_model(
            str(path)
        )

        return model, path, None

    except Exception as exc:

        return (
            None,
            path,
            f"Model loading failed: {exc}"
        )


# ==============================================================
# SIGNAL PROCESSING
# ==============================================================

def clean_signal(signal):

    x = np.asarray(
        signal,
        dtype=np.float32
    )

    return np.nan_to_num(
        x,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


def standardize_signal(x):

    x = clean_signal(x)

    mean = np.mean(
        x,
        axis=0,
        keepdims=True
    )

    std = np.std(
        x,
        axis=0,
        keepdims=True
    )

    std = np.where(
        std < 1e-7,
        1.0,
        std
    )

    return (
        x - mean
    ) / std


def resize_1d(
    signal,
    target_length=300
):

    signal = np.asarray(
        signal,
        dtype=np.float32
    ).reshape(-1)

    if signal.size == target_length:
        return signal

    if signal.size < 2:

        return np.zeros(
            target_length,
            dtype=np.float32
        )

    if resample is not None:

        return np.asarray(
            resample(
                signal,
                target_length
            ),
            dtype=np.float32
        )

    old_idx = np.linspace(
        0,
        1,
        signal.size
    )

    new_idx = np.linspace(
        0,
        1,
        target_length
    )

    return np.interp(
        new_idx,
        old_idx,
        signal
    ).astype(np.float32)


def resize_multilead(
    signal,
    target_length=5000
):

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    if signal.shape[0] == target_length:
        return signal

    if signal.shape[0] < 2:

        return np.zeros(
            (
                target_length,
                signal.shape[1]
            ),
            dtype=np.float32
        )

    if resample is not None:

        return np.asarray(
            resample(
                signal,
                target_length,
                axis=0
            ),
            dtype=np.float32
        )

    old_idx = np.linspace(
        0,
        1,
        signal.shape[0]
    )

    new_idx = np.linspace(
        0,
        1,
        target_length
    )

    output = np.zeros(
        (
            target_length,
            signal.shape[1]
        ),
        dtype=np.float32
    )

    for lead in range(
        signal.shape[1]
    ):

        output[:, lead] = np.interp(
            new_idx,
            old_idx,
            signal[:, lead]
        )

    return output


# ==============================================================
# EXACT PTB V5.2 PREPROCESSING
# ==============================================================

def prepare_ptb_v5_2(signal):

    x = clean_signal(
        signal
    )

    if x.ndim != 2:

        raise ValueError(
            "PTB V5.2 requires a 2-D 12-lead ECG."
        )

    if x.shape[0] == 12:

        pass

    elif x.shape[1] == 12:

        x = x.T

    else:

        raise ValueError(
            f"PTB V5.2 requires 12 leads. "
            f"Received shape {x.shape}."
        )

    # ----------------------------------------------------------
    # NORMALIZATION #1
    # ----------------------------------------------------------

    mean = np.mean(
        x,
        axis=1,
        keepdims=True
    )

    std = np.std(
        x,
        axis=1,
        keepdims=True
    )

    std[std < 1e-8] = 1.0

    x = (
        x - mean
    ) / std

    # ----------------------------------------------------------
    # CROP / PAD
    # ----------------------------------------------------------

    if x.shape[1] >= 5000:

        x = x[:, :5000]

    else:

        padded = np.zeros(
            (12, 5000),
            dtype=np.float32
        )

        padded[:, :x.shape[1]] = x

        x = padded

    # ----------------------------------------------------------
    # NORMALIZATION #2
    # ----------------------------------------------------------

    mean = np.mean(
        x,
        axis=1,
        keepdims=True
    )

    std = np.std(
        x,
        axis=1,
        keepdims=True
    )

    std = np.where(
        std < 1e-8,
        1.0,
        std
    )

    x = (
        x - mean
    ) / std

    # ----------------------------------------------------------
    # MODEL INPUT
    # ----------------------------------------------------------

    x = x.T

    return x.reshape(
        1,
        5000,
        12
    ).astype(np.float32)


# ==============================================================
# MIT-BIH PREPARATION
# ==============================================================

def prepare_mitbih(signal):

    x = np.asarray(
        signal,
        dtype=np.float32
    )

    if x.ndim > 1:

        if x.shape[0] < x.shape[1]:
            x = x[0]
        else:
            x = x[:, 0]

    x = resize_1d(
        x,
        300
    )

    x = standardize_signal(
        x
    )

    return x.reshape(
        1,
        300,
        1
    )


# ==============================================================
# PTB-XL PREPARATION
# ==============================================================

def prepare_ptbxl(signal):

    x = np.asarray(
        signal,
        dtype=np.float32
    )

    if x.ndim != 2:

        raise ValueError(
            "PTB-XL requires a 2-D 12-lead ECG."
        )

    if (
        x.shape[0] == 12
        and x.shape[1] != 12
    ):

        x = x.T

    if x.shape[1] != 12:

        raise ValueError(
            f"Expected 12 ECG leads, "
            f"received shape {x.shape}."
        )

    x = resize_multilead(
        x,
        5000
    )

    x = standardize_signal(
        x
    )

    return x.reshape(
        1,
        5000,
        12
    )


# ==============================================================
# FILE READING
# ==============================================================

def extract_numeric_from_dataframe(df):

    numeric = df.select_dtypes(
        include=[np.number]
    )

    if numeric.empty:

        converted = df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        numeric = converted.select_dtypes(
            include=[np.number]
        )

    numeric = numeric.dropna(
        axis=1,
        how="all"
    )

    numeric = numeric.dropna(
        axis=0,
        how="all"
    )

    if numeric.empty:

        raise ValueError(
            "No numeric ECG samples were found."
        )

    return numeric.to_numpy(
        dtype=np.float32
    )


def read_uploaded_signal(
    uploaded_file
):

    name = uploaded_file.name.lower()

    raw = uploaded_file.getvalue()

    # ----------------------------------------------------------
    # CSV
    # ----------------------------------------------------------

    if name.endswith(".csv"):

        df = pd.read_csv(
            io.BytesIO(raw)
        )

        return (
            extract_numeric_from_dataframe(df),
            "CSV"
        )

    # ----------------------------------------------------------
    # NPY
    # ----------------------------------------------------------

    if name.endswith(".npy"):

        signal = np.load(
            io.BytesIO(raw),
            allow_pickle=False
        )

        return signal, "NPY"

    # ----------------------------------------------------------
    # MAT
    # ----------------------------------------------------------

    if name.endswith(".mat"):

        if loadmat is None:

            raise RuntimeError(
                "SciPy is required for MAT files."
            )

        with tempfile.NamedTemporaryFile(
            suffix=".mat",
            delete=False
        ) as tmp:

            tmp.write(raw)
            tmp_path = tmp.name

        try:

            mat = loadmat(
                tmp_path
            )

            candidates = []

            preferred_keys = [
                "val",
                "ecg",
                "data"
            ]

            for key in preferred_keys:

                if key in mat:

                    value = mat[key]

                    if (
                        isinstance(
                            value,
                            np.ndarray
                        )
                        and value.ndim in (1, 2)
                    ):

                        candidates.append(
                            (
                                key,
                                value
                            )
                        )

            if not candidates:

                for key, value in mat.items():

                    if key.startswith("__"):
                        continue

                    if (
                        isinstance(
                            value,
                            np.ndarray
                        )
                        and value.ndim in (1, 2)
                    ):

                        candidates.append(
                            (
                                key,
                                value
                            )
                        )

            if not candidates:

                raise ValueError(
                    "No usable ECG array was found."
                )

            key, signal = max(
                candidates,
                key=lambda item: item[1].size
            )

            return signal, "MAT"

        finally:

            try:
                os.remove(
                    tmp_path
                )
            except OSError:
                pass

    raise ValueError(
        "Unsupported file type. "
        "Please upload CSV, NPY or MAT."
    )


# ==============================================================
# ECG TYPE DETECTION
# ==============================================================

def detect_ecg_type(
    signal,
    file_type="",
    filename=""
):

    arr = np.asarray(
        signal
    )

    if arr.ndim == 1:

        return {
            "dataset": "MIT-BIH",
            "reason": "Single-channel ECG detected.",
            "channels": 1,
            "samples": arr.size,
            "lead_names": [],
        }

    if arr.ndim != 2:

        raise ValueError(
            "ECG must be one-dimensional or two-dimensional."
        )

    rows, cols = arr.shape

    if rows == 12:

        channels = 12
        samples = cols

    elif cols == 12:

        channels = 12
        samples = rows

    else:

        channels = min(
            rows,
            cols
        )

        samples = max(
            rows,
            cols
        )

    if channels == 12:

        if samples > 5000:

            return {
                "dataset": "PTB",
                "reason": "12-lead raw ECG detected.",
                "channels": 12,
                "samples": samples,
                "lead_names": PTB_LEAD_NAMES,
            }

        return {
            "dataset": "PTB-XL",
            "reason": "12-lead ECG detected.",
            "channels": 12,
            "samples": samples,
            "lead_names": PTB_LEAD_NAMES,
        }

    if channels <= 4:

        return {
            "dataset": "MIT-BIH",
            "reason": "Single/low-channel ECG detected.",
            "channels": channels,
            "samples": samples,
            "lead_names": [],
        }

    raise ValueError(
        f"Unsupported ECG structure: {arr.shape}"
    )


# ==============================================================
# VISUALIZATION
# ==============================================================

def plot_single_ecg(
    signal,
    title="ECG",
    max_samples=3000
):

    x = np.asarray(
        signal
    ).reshape(-1)

    if len(x) > max_samples:

        x = x[:max_samples]

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        x,
        linewidth=1.0
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Samples"
    )

    ax.set_ylabel(
        "Amplitude"
    )

    ax.grid(
        alpha=0.16
    )

    fig.tight_layout()

    return fig


def plot_multilead_ecg(
    signal,
    title="12-Lead ECG",
    max_samples=2500,
    lead_names=None
):

    x = np.asarray(
        signal
    )

    if (
        x.shape[0] == 12
        and x.shape[1] != 12
    ):

        x = x.T

    if x.shape[1] != 12:

        raise ValueError(
            "12-lead ECG expected."
        )

    if x.shape[0] > max_samples:

        x = x[:max_samples]

    if lead_names is None:

        lead_names = [
            f"Lead {i+1}"
            for i in range(12)
        ]

    fig, axes = plt.subplots(
        6,
        2,
        figsize=(13, 13)
    )

    axes = axes.flatten()

    for i in range(12):

        axes[i].plot(
            x[:, i],
            linewidth=0.75
        )

        axes[i].set_title(
            lead_names[i],
            fontsize=10,
            fontweight="bold"
        )

        axes[i].grid(
            alpha=0.13
        )

        axes[i].tick_params(
            labelsize=7
        )

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    return fig


# ==============================================================
# RESULT INTERPRETATION
# ==============================================================

def confidence_level(confidence):

    if confidence >= 0.80:
        return "High"

    if confidence >= 0.60:
        return "Moderate"

    return "Low"


def patient_friendly_result(
    dataset,
    code,
    confidence
):

    """
    Convert technical model classes into
    patient-friendly language.
    """

    if dataset == "PTB":

        if code == "MI":

            return {
                "headline":
                    "The ECG shows a pattern that needs attention.",
                "summary":
                    "The screening system identified a pattern "
                    "associated with myocardial infarction in the "
                    "research data used by this application.",
                "tone": "danger",
                "action":
                    "This result should be reviewed by a qualified "
                    "healthcare professional, especially if you are "
                    "currently experiencing concerning symptoms."
            }

        return {
            "headline":
                "No myocardial-infarction pattern was flagged.",
            "summary":
                "The screening system did not flag the ECG for "
                "the myocardial-infarction class.",
            "tone": "good",
            "action":
                "This does not mean that every heart condition "
                "has been ruled out. Symptoms and clinical history "
                "still matter."
        }

    if dataset == "PTB-XL":

        if code == "NORM":

            return {
                "headline":
                    "No major abnormal pattern was flagged.",
                "summary":
                    "The ECG was classified within the normal "
                    "research category.",
                "tone": "good",
                "action":
                    "If you continue to have symptoms or concerns, "
                    "consider discussing them with a healthcare professional."
            }

        if code == "MI":

            return {
                "headline":
                    "A heart-related abnormal pattern was flagged.",
                "summary":
                    "The ECG was assigned to the myocardial-infarction "
                    "research category.",
                "tone": "danger",
                "action":
                    "This is not a diagnosis. Professional ECG "
                    "interpretation is needed."
            }

        if code == "HYP":

            return {
                "headline":
                    "A structural heart-related pattern was flagged.",
                "summary":
                    "The ECG was classified into a hypertrophy-related "
                    "research category.",
                "tone": "warn",
                "action":
                    "A clinician can determine whether this finding "
                    "is clinically meaningful."
            }

        if code == "CD":

            return {
                "headline":
                    "A conduction-related pattern was flagged.",
                "summary":
                    "The ECG was assigned to a conduction-disturbance "
                    "research category.",
                "tone": "warn",
                "action":
                    "Professional ECG interpretation is recommended."
            }

        return {
            "headline":
                "An ECG pattern needs further review.",
            "summary":
                "The system identified an ST/T-related pattern "
                "within the research classification.",
            "tone": "warn",
            "action":
                "A healthcare professional should interpret the finding "
                "alongside your symptoms and history."
        }

    # MIT-BIH

    if code == "N":

        return {
            "headline":
                "The analyzed ECG pattern appears normal.",
            "summary":
                "The screening system classified the analyzed "
                "pattern as normal within its research categories.",
            "tone": "good",
            "action":
                "A normal screening result does not rule out every "
                "possible heart condition."
        }

    if code == "V":

        return {
            "headline":
                "An irregular ventricular pattern was detected.",
            "summary":
                "The analyzed ECG pattern was classified as "
                "ventricular ectopic within the research categories.",
            "tone": "warn",
            "action":
                "This finding should be interpreted by a qualified professional."
        }

    if code == "S":

        return {
            "headline":
                "An irregular rhythm pattern was detected.",
            "summary":
                "The analyzed pattern was classified as "
                "supraventricular ectopic.",
            "tone": "warn",
            "action":
                "Further interpretation may be appropriate, especially "
                "if palpitations or dizziness are present."
        }

    return {
        "headline":
            "An ECG rhythm pattern needs review.",
        "summary":
            f"The system classified the analyzed pattern as {code}.",
        "tone": "warn",
        "action":
            "A healthcare professional should interpret the ECG."
    }


# ==============================================================
# SYMPTOM ANALYSIS
# ==============================================================

def analyze_symptoms(
    selected_symptoms,
    severity,
    onset,
    duration,
    activity_relation,
    associated_symptoms,
    extra_text=""
):

    selected = list(
        selected_symptoms
    )

    associated = list(
        associated_symptoms
    )

    severe_current = (
        severity in [
            "Severe",
            "Very severe"
        ]
    )

    emergency_symptoms = {
        "Chest pain / pressure",
        "Severe shortness of breath",
        "Fainting / loss of consciousness",
        "Pain spreading to arm or jaw",
        "Cold sweating"
    }

    selected_set = set(
        selected
    )

    # ----------------------------------------------------------
    # TRUE HIGH-CONCERN COMBINATION
    # ----------------------------------------------------------

    high_concern = (
        severe_current
        and len(
            selected_set.intersection(
                emergency_symptoms
            )
        ) > 0
    )

    # Chest symptoms + breathing difficulty
    chest_breathing = (
        "Chest pain / pressure" in selected_set
        and "Shortness of breath" in selected_set
    )

    # Fainting with palpitations
    fainting_palpitations = (
        "Fainting / loss of consciousness" in selected_set
        and "Palpitations / irregular heartbeat" in selected_set
    )

    if high_concern or chest_breathing or fainting_palpitations:

        level = "HIGH CONCERN"

        title = (
            "Your symptoms deserve prompt medical attention."
        )

        recommendation = (
            "Because of the combination of symptoms you reported, "
            "it is safer to have them assessed by a healthcare professional. "
            "If symptoms are severe, sudden, worsening, or happening right now, "
            "seek emergency medical care."
        )

    elif len(selected) >= 2:

        level = "NEEDS REVIEW"

        title = (
            "Several symptoms were reported."
        )

        recommendation = (
            "The pattern is not enough to determine the cause. "
            "A few additional factors — such as when the symptoms began, "
            "whether activity triggers them, and whether they are getting "
            "worse — are useful when deciding what to do next."
        )

    elif len(selected) == 1:

        level = "MONITOR"

        title = (
            "One symptom was reported."
        )

        recommendation = (
            "Consider monitoring when it occurs, how long it lasts, "
            "what triggers it, and whether it is becoming more frequent "
            "or severe."
        )

    else:

        level = "LOW CONCERN"

        title = (
            "No major warning pattern was identified."
        )

        recommendation = (
            "No predefined high-concern symptom combination was detected. "
            "This does not rule out a medical problem if you continue "
            "to feel unwell."
        )

    # ----------------------------------------------------------
    # MODIFY BASED ON PATTERN
    # ----------------------------------------------------------

    if activity_relation == "Mainly during exercise":

        recommendation += (
            " Because the symptoms appear mainly during exercise, "
            "mention this pattern when speaking with a healthcare professional."
        )

    if onset == "Suddenly":

        recommendation += (
            " Sudden onset is important information to communicate "
            "to a healthcare professional."
        )

    if duration == "Getting worse":

        recommendation += (
            " Since the symptoms are worsening, professional assessment "
            "should not be unnecessarily delayed."
        )

    return {
        "level": level,
        "title": title,
        "recommendation": recommendation,
        "selected": selected,
        "severity": severity,
        "onset": onset,
        "duration": duration,
        "activity_relation": activity_relation,
        "associated": associated,
        "extra_text": extra_text.strip()
    }


# ==============================================================
# COMBINED ASSESSMENT
# ==============================================================

def combined_assessment(
    ecg_result,
    symptom_result
):

    if ecg_result is None:

        return {
            "level":
                symptom_result["level"],
            "title":
                symptom_result["title"],
            "message":
                symptom_result["recommendation"]
        }

    ecg_code = ecg_result["code"]

    symptom_level = symptom_result["level"]

    if symptom_level == "HIGH CONCERN":

        return {
            "level":
                "HIGH CONCERN",
            "title":
                "Your symptoms are the most important factor right now.",
            "message":
                "The symptom pattern reported deserves medical attention. "
                "The ECG screening result should not be used to delay care."
        }

    if (
        ecg_code == "MI"
        and ecg_result["dataset"] in [
            "PTB",
            "PTB-XL"
        ]
    ):

        if symptom_level == "NEEDS REVIEW":

            return {
                "level":
                    "PRIORITY REVIEW",
                "title":
                    "The ECG screening and symptoms both deserve review.",
                "message":
                    "The ECG screening flagged a heart-related research "
                    "pattern and multiple symptoms were also reported. "
                    "This is not a diagnosis, but professional assessment "
                    "would be appropriate."
            }

        return {
            "level":
                "PRIORITY REVIEW",
            "title":
                "The ECG screening flagged a heart-related pattern.",
            "message":
                "The ECG result should be professionally interpreted. "
                "If symptoms become severe or sudden, seek urgent medical care."
        }

    abnormal_ecg = ecg_code not in [
        "N",
        "NORM",
        "NON-MI"
    ]

    if abnormal_ecg and symptom_level == "NEEDS REVIEW":

        return {
            "level":
                "REVIEW",
            "title":
                "Your ECG and symptoms both deserve a closer look.",
            "message":
                "The screening detected a non-normal research pattern "
                "and you also reported multiple symptoms. A clinician "
                "can put these findings into the correct clinical context."
        }

    if abnormal_ecg:

        return {
            "level":
                "REVIEW",
            "title":
                "The ECG screening identified a pattern for review.",
            "message":
                "This result should be interpreted together with your "
                "symptoms and medical history."
        }

    if symptom_level == "NEEDS REVIEW":

        return {
            "level":
                "SYMPTOMS TO WATCH",
            "title":
                "Your ECG screening was reassuring, but symptoms remain important.",
            "message":
                "A reassuring ECG classification does not explain every "
                "possible cause of symptoms."
        }

    return {
        "level":
            "REASSURING",
        "title":
            "No high-priority combination was identified.",
        "message":
            "The ECG screening did not flag a major research abnormality "
            "and no high-concern symptom combination was identified."
    }


# ==============================================================
# SESSION STATE
# ==============================================================

if "ecg_result" not in st.session_state:

    st.session_state.ecg_result = None


if "symptom_result" not in st.session_state:

    st.session_state.symptom_result = None


if "uploaded_name" not in st.session_state:

    st.session_state.uploaded_name = None


if "chat_history" not in st.session_state:

    st.session_state.chat_history = [
        (
            "assistant",
            "Hi. I'm the RHYTHM-X assistant. "
            "I can explain your screening result, help you "
            "understand symptoms, or explain how this research "
            "platform works."
        )
    ]


# ==============================================================
# TOP BRANDING
# ==============================================================

st.markdown(
    """
<div class="topbar">

<div class="brand">

<div class="brand-symbol">
♥
</div>

<div>

<div class="brand-name">
RHYTHM-X
</div>

<div class="brand-sub">
Explainable ECG Intelligence
</div>

</div>

</div>

<div class="top-status">
● Research screening platform
</div>

</div>
""",
    unsafe_allow_html=True
)


# ==============================================================
# SIDEBAR
# ==============================================================

with st.sidebar:

    st.markdown(
        """
<div style="
    padding:10px 0 20px 0;
    font-size:22px;
    font-weight:900;
">
♥ RHYTHM-X
</div>
""",
        unsafe_allow_html=True
    )

    st.caption(
        "ECG Intelligence Platform"
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Check Your ECG",
            "Symptoms",
            "Your Assessment",
            "AI Assistant",
            "Healthcare",
            "Research",
            "About",
        ]
    )

    st.markdown("---")

    st.caption(
        "Your ECG data is processed within this application session."
    )

    st.caption(
        "Research prototype — not a medical device."
    )


# ==============================================================
# HOME
# ==============================================================

if page == "Home":

    st.markdown(
        """
<div class="hero-new">

<div class="hero-grid"></div>

<div class="hero-content">

<div class="hero-kicker">
ECG • RHYTHM • EXPLAINABLE INTELLIGENCE
</div>

<h1>
Understand your<br>
ECG, simply.
</h1>

<p>
RHYTHM-X turns complex ECG analysis into a clear,
easy-to-understand screening experience — helping you
see what your ECG pattern may indicate and what information
may be important to consider next.
</p>

</div>

<svg class="hero-heart"
     viewBox="0 0 500 220">

<path class="heartbeat-line"
d="
M0 110
L70 110
L92 108
L108 110
L125 110
L145 110
L158 70
L170 165
L188 35
L208 110
L280 110
L305 110
L330 110
L345 95
L358 110
L500 110
"/>

</svg>

<div class="hero-orb"></div>

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div style="height:20px"></div>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # QUICK START
    # ----------------------------------------------------------

    st.markdown(
        '<div class="section-title">Start with your ECG</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
No medical terminology or model selection required.
Just provide the ECG and RHYTHM-X handles the technical processing.
</div>
""",
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            """
<div class="feature-card">

<div class="feature-icon">🫀</div>

<h3>1. Check your ECG</h3>

<p>
Upload your ECG signal and let the system automatically
process the appropriate ECG format.
</p>

</div>
""",
            unsafe_allow_html=True
        )

    with c2:

        st.markdown(
            """
<div class="feature-card">

<div class="feature-icon">📝</div>

<h3>2. Tell us how you feel</h3>

<p>
Answer a few simple questions about symptoms,
timing, severity and activity.
</p>

</div>
""",
            unsafe_allow_html=True
        )

    with c3:

        st.markdown(
            """
<div class="feature-card">

<div class="feature-icon">💡</div>

<h3>3. Understand the result</h3>

<p>
Receive a simple screening summary instead of
having to interpret technical model output.
</p>

</div>
""",
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">Designed around people, not models</div>',
        unsafe_allow_html=True
    )

    f1, f2, f3, f4 = st.columns(4)

    with f1:

        st.markdown(
            """
<div class="clean-metric">
<div class="clean-metric-number">01</div>
<div class="clean-metric-label">
Automatic ECG processing
</div>
</div>
""",
            unsafe_allow_html=True
        )

    with f2:

        st.markdown(
            """
<div class="clean-metric">
<div class="clean-metric-number">02</div>
<div class="clean-metric-label">
Symptom context
</div>
</div>
""",
            unsafe_allow_html=True
        )

    with f3:

        st.markdown(
            """
<div class="clean-metric">
<div class="clean-metric-number">03</div>
<div class="clean-metric-label">
Explainable result
</div>
</div>
""",
            unsafe_allow_html=True
        )

    with f4:

        st.markdown(
            """
<div class="clean-metric">
<div class="clean-metric-number">04</div>
<div class="clean-metric-label">
Next-step guidance
</div>
</div>
""",
            unsafe_allow_html=True
        )

    if st.session_state.ecg_result:

        st.markdown(
            '<div class="section-title">Your latest screening</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.ecg_result

        patient_result = patient_friendly_result(
            result["dataset"],
            result["code"],
            result["confidence"]
        )

        st.markdown(
            f"""
<div class="result-hero">

<div class="result-label">
LATEST ECG SCREENING
</div>

<div class="result-main">
{safe_html(patient_result["headline"])}
</div>

<div class="result-description">
{safe_html(patient_result["summary"])}
</div>

</div>
""",
            unsafe_allow_html=True
        )

    st.markdown(
        """
<div class="status-info">

<b>One important thing:</b>
RHYTHM-X provides research-based screening support.
It does not replace a clinical ECG interpretation or medical diagnosis.

</div>
""",
        unsafe_allow_html=True
    )


# ==============================================================
# ECG ANALYSIS
# ==============================================================

elif page == "Check Your ECG":

    st.markdown(
        '<div class="section-title">Check your ECG</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
Upload your ECG. You don't need to know which dataset or
model it belongs to — the application handles that in the background.
</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="upload-zone">

<div class="upload-icon">
🫀
</div>

<h3>
Bring your ECG
</h3>

<p>
CSV • NPY • MAT
</p>

</div>
""",
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Choose ECG file",
        type=[
            "csv",
            "npy",
            "mat"
        ],
        label_visibility="collapsed"
    )

    if uploaded is None:

        st.markdown(
            """
<div class="card-new">

<h3>What happens next?</h3>

<p>
Your file is first checked for its signal structure.
The appropriate processing pipeline is then selected
automatically.
</p>

<p>
You will see a clean ECG visualization followed by a
simple explanation of the screening result.
</p>

</div>
""",
            unsafe_allow_html=True
        )

    else:

        try:

            signal, file_type = read_uploaded_signal(
                uploaded
            )

            arr = np.asarray(
                signal
            )

            detection = detect_ecg_type(
                arr,
                file_type,
                uploaded.name
            )

            dataset = detection["dataset"]

            st.session_state.ecg_result = None
            st.session_state.uploaded_name = uploaded.name

            st.success(
                "ECG loaded successfully."
            )

            # --------------------------------------------------
            # SIGNAL PREVIEW
            # --------------------------------------------------

            st.markdown(
                '<div class="section-title">Your ECG</div>',
                unsafe_allow_html=True
            )

            if dataset in [
                "PTB",
                "PTB-XL"
            ]:

                fig = plot_multilead_ecg(
                    arr,
                    "ECG Signal",
                    max_samples=2500,
                    lead_names=PTB_LEAD_NAMES
                )

            else:

                fig = plot_single_ecg(
                    arr,
                    "ECG Signal",
                    max_samples=3000
                )

            st.pyplot(
                fig,
                clear_figure=True
            )

            # --------------------------------------------------
            # RUN ANALYSIS
            # --------------------------------------------------

            st.markdown(
                '<div class="section-title">ECG assessment</div>',
                unsafe_allow_html=True
            )

            with st.spinner(
                "Analyzing the ECG..."
            ):

                if dataset == "MIT-BIH":

                    model, model_path, load_error = safe_load_model(
                        "mitbih"
                    )

                    if load_error:
                        raise RuntimeError(
                            load_error
                        )

                    x = prepare_mitbih(
                        arr
                    )

                    probs = model.predict(
                        x,
                        verbose=0
                    )[0]

                    probs = np.asarray(
                        probs,
                        dtype=np.float32
                    )

                    pred_id = int(
                        np.argmax(probs)
                    )

                    code, name = MIT_LABELS[
                        pred_id
                    ]

                    confidence = float(
                        probs[pred_id]
                    )

                elif dataset == "PTB":

                    model, model_path, load_error = safe_load_model(
                        "ptb"
                    )

                    if load_error:
                        raise RuntimeError(
                            load_error
                        )

                    x = prepare_ptb_v5_2(
                        arr
                    )

                    raw_output = model.predict(
                        x,
                        verbose=0
                    )

                    probability_mi = float(
                        np.asarray(
                            raw_output
                        ).reshape(-1)[0]
                    )

                    probability_non_mi = (
                        1.0 - probability_mi
                    )

                    if probability_mi >= 0.50:

                        pred_id = 1

                    else:

                        pred_id = 0

                    code, name = PTB_LABELS[
                        pred_id
                    ]

                    confidence = max(
                        probability_mi,
                        probability_non_mi
                    )

                    probs = np.array(
                        [
                            probability_non_mi,
                            probability_mi
                        ],
                        dtype=np.float32
                    )

                else:

                    model, model_path, load_error = safe_load_model(
                        "ptbxl"
                    )

                    if load_error:
                        raise RuntimeError(
                            load_error
                        )

                    x = prepare_ptbxl(
                        arr
                    )

                    probs = model.predict(
                        x,
                        verbose=0
                    )[0]

                    probs = np.asarray(
                        probs,
                        dtype=np.float32
                    )

                    pred_id = int(
                        np.argmax(probs)
                    )

                    code, name = PTBXL_LABELS[
                        pred_id
                    ]

                    confidence = float(
                        probs[pred_id]
                    )

            # --------------------------------------------------
            # STORE RESULT
            # --------------------------------------------------

            interpretation = patient_friendly_result(
                dataset,
                code,
                confidence
            )

            st.session_state.ecg_result = {

                "dataset":
                    dataset,

                "code":
                    code,

                "name":
                    name,

                "confidence":
                    confidence,

                "probabilities":
                    probs,

                "model_path":
                    str(model_path),

                "interpretation":
                    interpretation,

            }

            # --------------------------------------------------
            # PATIENT-FRIENDLY RESULT
            # --------------------------------------------------

            tone = interpretation["tone"]

            if tone == "good":

                result_class = "status-good"

            elif tone == "danger":

                result_class = "status-danger"

            else:

                result_class = "status-warn"

            st.markdown(
                f"""
<div class="result-hero">

<div class="result-label">
SCREENING RESULT
</div>

<div class="result-main">
{safe_html(interpretation["headline"])}
</div>

<div class="result-description">
{safe_html(interpretation["summary"])}
</div>

<br>

<b>
What this means:
</b>

<p class="result-description">
{safe_html(interpretation["action"])}
</p>

</div>
""",
                unsafe_allow_html=True
            )

            # --------------------------------------------------
            # SIMPLE CONFIDENCE
            # --------------------------------------------------

            c1, c2 = st.columns(2)

            with c1:

                st.markdown(
                    f"""
<div class="clean-metric">

<div class="clean-metric-number">
{confidence * 100:.0f}%
</div>

<div class="clean-metric-label">
Screening confidence
</div>

</div>
""",
                    unsafe_allow_html=True
                )

            with c2:

                st.markdown(
                    f"""
<div class="clean-metric">

<div class="clean-metric-number">
{confidence_level(confidence)}
</div>

<div class="clean-metric-label">
Confidence level
</div>

</div>
""",
                    unsafe_allow_html=True
                )

            # --------------------------------------------------
            # EXPLANATION
            # --------------------------------------------------

            st.markdown(
                '<div class="section-title">Understand your result</div>',
                unsafe_allow_html=True
            )

            if code in [
                "N",
                "NORM",
                "NON-MI"
            ]:

                st.markdown(
                    """
<div class="status-good">

<b>The screening did not flag the main abnormality
represented by this test.</b>

<br><br>

That is reassuring, but it does not mean that every
possible heart condition has been ruled out.

Your symptoms, medical history and clinical examination
remain important.

</div>
""",
                    unsafe_allow_html=True
                )

            elif code == "MI":

                st.markdown(
                    """
<div class="status-danger">

<b>A heart-related pattern was flagged.</b>

<br><br>

This result is a research screening signal, not a diagnosis.
It should be interpreted alongside symptoms and by a qualified
healthcare professional.

If you currently have severe or sudden symptoms, seek emergency
medical care rather than relying on this application.

</div>
""",
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
<div class="status-warn">

<b>A pattern that differs from the normal research
category was detected.</b>

<br><br>

The detected pattern is:

<b>
{safe_html(name)}
</b>

<br><br>

A clinician should determine what this means in your
individual situation.

</div>
""",
                    unsafe_allow_html=True
                )

            # --------------------------------------------------
            # NEXT STEP
            # --------------------------------------------------

            st.markdown(
                """
<div class="card-new">

<h3>Want a more complete picture?</h3>

<p>
Your ECG is only one part of the assessment.
You can now answer a few questions about your symptoms,
when they occur and how severe they are.
</p>

</div>
""",
                unsafe_allow_html=True
            )

            if st.button(
                "Continue to Symptoms →",
                use_container_width=True
            ):

                st.info(
                    "Use the Symptoms section from the navigation menu."
                )

            # --------------------------------------------------
            # TECHNICAL INFORMATION HIDDEN
            # --------------------------------------------------

            with st.expander(
                "Research information"
            ):

                st.caption(
                    "Technical details are intentionally separated "
                    "from the patient-facing result."
                )

                st.write(
                    "Processing module:",
                    dataset
                )

                st.write(
                    "Model:",
                    Path(model_path).name
                )

                st.write(
                    "Input shape:",
                    str(x.shape)
                )

        except Exception as exc:

            st.error(
                f"ECG analysis could not be completed: {exc}"
            )


# ==============================================================
# SYMPTOMS
# ==============================================================

elif page == "Symptoms":

    st.markdown(
        '<div class="section-title">How are you feeling?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
A few additional questions help put your ECG screening result
into context. This is a safety-oriented questionnaire, not a diagnosis.
</div>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # PROGRESS
    # ----------------------------------------------------------

    st.markdown(
        """
<div class="step-row">
<div class="step active"></div>
<div class="step active"></div>
<div class="step"></div>
</div>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # BASIC SYMPTOMS
    # ----------------------------------------------------------

    with st.form(
        "symptom_form"
    ):

        st.markdown(
            """
<div class="card-new">

<h3>1. What are you experiencing?</h3>

<p>
Select anything that applies.
</p>

</div>
""",
            unsafe_allow_html=True
        )

        symptoms = st.multiselect(
            "Symptoms",
            [
                "Chest pain / pressure",
                "Shortness of breath",
                "Severe shortness of breath",
                "Palpitations / irregular heartbeat",
                "Dizziness / light-headedness",
                "Cold sweating",
                "Fainting / loss of consciousness",
                "Pain spreading to arm or jaw",
                "Unexplained fatigue",
                "Swelling of legs / feet",
                "Nausea",
                "Weakness",
            ],
            label_visibility="collapsed"
        )

        st.markdown(
            """
<div class="card-new">

<h3>2. Tell us a little more</h3>

</div>
""",
            unsafe_allow_html=True
        )

        severity = st.select_slider(
            "How severe are the symptoms?",
            options=[
                "Mild",
                "Moderate",
                "Severe",
                "Very severe"
            ],
            value="Mild"
        )

        onset = st.selectbox(
            "When did they begin?",
            [
                "Gradually",
                "Suddenly",
                "I have had them for some time",
                "Not sure"
            ]
        )

        duration = st.selectbox(
            "What is the current pattern?",
            [
                "Brief episodes",
                "Lasting several minutes",
                "Persistent",
                "Coming and going",
                "Getting better",
                "Getting worse",
                "Not sure"
            ]
        )

        activity_relation = st.selectbox(
            "Do they relate to physical activity?",
            [
                "Not related to activity",
                "Mainly during exercise",
                "After exercise",
                "Sometimes during activity",
                "Not sure"
            ]
        )

        associated = st.multiselect(
            "Anything else happening at the same time?",
            [
                "Nausea",
                "Sweating",
                "Breathing difficulty",
                "Dizziness",
                "Feeling unusually weak",
                "Fast heartbeat",
                "None of these"
            ]
        )

        extra = st.text_area(
            "Anything else you'd like the assessment to know?",
            placeholder=(
                "For example: what you were doing when it started, "
                "how long an episode usually lasts, or whether "
                "this has happened before."
            )
        )

        submitted = st.form_submit_button(
            "Review my symptoms",
            use_container_width=True
        )

    if submitted:

        result = analyze_symptoms(
            symptoms,
            severity,
            onset,
            duration,
            activity_relation,
            associated,
            extra
        )

        st.session_state.symptom_result = result

        # ------------------------------------------------------
        # RESULT
        # ------------------------------------------------------

        st.markdown(
            '<div class="section-title">Your symptom summary</div>',
            unsafe_allow_html=True
        )

        if result["level"] == "HIGH CONCERN":

            box_class = "status-danger"

        elif result["level"] == "NEEDS REVIEW":

            box_class = "status-warn"

        else:

            box_class = "status-good"

        st.markdown(
            f"""
<div class="{box_class}">

<h3>
{safe_html(result["title"])}
</h3>

<p>
{safe_html(result["recommendation"])}
</p>

</div>
""",
            unsafe_allow_html=True
        )

        # ------------------------------------------------------
        # ANALYTIC SUMMARY
        # ------------------------------------------------------

        st.markdown(
            '<div class="section-title">What we noticed</div>',
            unsafe_allow_html=True
        )

        a, b, c, d = st.columns(4)

        with a:

            st.markdown(
                f"""
<div class="clean-metric">

<div class="clean-metric-number">
{len(symptoms)}
</div>

<div class="clean-metric-label">
Symptoms selected
</div>

</div>
""",
                unsafe_allow_html=True
            )

        with b:

            st.markdown(
                f"""
<div class="clean-metric">

<div class="clean-metric-number">
{safe_html(severity)}
</div>

<div class="clean-metric-label">
Reported severity
</div>

</div>
""",
                unsafe_allow_html=True
            )

        with c:

            st.markdown(
                f"""
<div class="clean-metric">

<div class="clean-metric-number">
{safe_html(onset)}
</div>

<div class="clean-metric-label">
Onset
</div>

</div>
""",
                unsafe_allow_html=True
            )

        with d:

            st.markdown(
                f"""
<div class="clean-metric">

<div class="clean-metric-number">
{safe_html(activity_relation)}
</div>

<div class="clean-metric-label">
Activity pattern
</div>

</div>
""",
                unsafe_allow_html=True
            )

        # ------------------------------------------------------
        # PATTERN EXPLANATION
        # ------------------------------------------------------

        if (
            "Chest pain / pressure" in symptoms
            and "Shortness of breath" in symptoms
        ):

            st.markdown(
                """
<div class="status-warn">

<b>Symptom combination noticed:</b>

Chest discomfort and breathing difficulty can have
many possible causes. Because these symptoms can sometimes
be associated with heart or lung problems, their severity,
timing and progression are particularly important.

If they are severe, sudden or worsening, seek urgent medical care.

</div>
""",
                unsafe_allow_html=True
            )

        elif (
            "Palpitations / irregular heartbeat" in symptoms
            and "Dizziness / light-headedness" in symptoms
        ):

            st.markdown(
                """
<div class="status-warn">

<b>Symptom combination noticed:</b>

Palpitations occurring together with dizziness can be
important information for a clinician. Keep track of when
the episodes occur, how long they last and whether they
happen during activity.

</div>
""",
                unsafe_allow_html=True
            )

        elif len(symptoms) == 0:

            st.markdown(
                """
<div class="status-good">

No symptoms were selected.

If you are nevertheless feeling unwell, use the additional
information box or seek appropriate medical advice.

</div>
""",
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
<div class="status-info">

<b>Your symptoms have been structured into a screening context.</b>

The application looks at the number of symptoms, severity,
onset and activity relationship rather than treating one
symptom as a diagnosis.

</div>
""",
                unsafe_allow_html=True
            )

        # ------------------------------------------------------
        # ECG + SYMPTOMS
        # ------------------------------------------------------

        if st.session_state.ecg_result:

            st.markdown(
                '<div class="section-title">ECG + Symptoms</div>',
                unsafe_allow_html=True
            )

            combined = combined_assessment(
                st.session_state.ecg_result,
                result
            )

            if combined["level"] in [
                "HIGH CONCERN",
                "PRIORITY REVIEW"
            ]:

                combined_class = "status-danger"

            elif combined["level"] in [
                "REVIEW",
                "SYMPTOMS TO WATCH"
            ]:

                combined_class = "status-warn"

            else:

                combined_class = "status-good"

            st.markdown(
                f"""
<div class="{combined_class}">

<div style="
    font-size:11px;
    text-transform:uppercase;
    letter-spacing:1.3px;
    font-weight:800;
">
COMBINED SCREENING
</div>

<h3>
{safe_html(combined["title"])}
</h3>

<p>
{safe_html(combined["message"])}
</p>

</div>
""",
                unsafe_allow_html=True
            )

        else:

            st.info(
                "Your symptom assessment is saved. "
                "Upload an ECG to create a combined screening view."
            )


# ==============================================================
# YOUR ASSESSMENT
# ==============================================================

elif page == "Your Assessment":

    st.markdown(
        '<div class="section-title">Your assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
A simple summary of the information currently available in this session.
</div>
""",
        unsafe_allow_html=True
    )

    ecg = st.session_state.ecg_result
    symptoms = st.session_state.symptom_result

    if ecg is None and symptoms is None:

        st.markdown(
            """
<div class="card-new">

<h3>Your assessment is waiting for information.</h3>

<p>
Start by uploading an ECG or completing the symptom questionnaire.
Once information is available, this page will bring the pieces together.
</p>

</div>
""",
            unsafe_allow_html=True
        )

    else:

        # ------------------------------------------------------
        # ECG
        # ------------------------------------------------------

        if ecg:

            interpretation = patient_friendly_result(
                ecg["dataset"],
                ecg["code"],
                ecg["confidence"]
            )

            if interpretation["tone"] == "good":

                cls = "status-good"

            elif interpretation["tone"] == "danger":

                cls = "status-danger"

            else:

                cls = "status-warn"

            st.markdown(
                f"""
<div class="{cls}">

<div style="
    font-size:11px;
    letter-spacing:1.3px;
    font-weight:800;
">
ECG SCREENING
</div>

<h2>
{safe_html(interpretation["headline"])}
</h2>

<p>
{safe_html(interpretation["summary"])}
</p>

<p>
<b>What to do with this information:</b><br>
{safe_html(interpretation["action"])}
</p>

</div>
""",
                unsafe_allow_html=True
            )

        # ------------------------------------------------------
        # SYMPTOMS
        # ------------------------------------------------------

        if symptoms:

            if symptoms["level"] == "HIGH CONCERN":

                cls = "status-danger"

            elif symptoms["level"] == "NEEDS REVIEW":

                cls = "status-warn"

            else:

                cls = "status-good"

            st.markdown(
                f"""
<div class="{cls}">

<div style="
    font-size:11px;
    letter-spacing:1.3px;
    font-weight:800;
">
SYMPTOM CONTEXT
</div>

<h3>
{safe_html(symptoms["title"])}
</h3>

<p>
{safe_html(symptoms["recommendation"])}
</p>

</div>
""",
                unsafe_allow_html=True
            )

        # ------------------------------------------------------
        # COMBINED
        # ------------------------------------------------------

        if ecg and symptoms:

            combined = combined_assessment(
                ecg,
                symptoms
            )

            if combined["level"] in [
                "HIGH CONCERN",
                "PRIORITY REVIEW"
            ]:

                cls = "status-danger"

            elif combined["level"] in [
                "REVIEW",
                "SYMPTOMS TO WATCH"
            ]:

                cls = "status-warn"

            else:

                cls = "status-good"

            st.markdown(
                '<div class="section-title">Overall picture</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
<div class="{cls}">

<div style="
    font-size:11px;
    letter-spacing:1.3px;
    font-weight:800;
">
RHYTHM-X SCREENING SUMMARY
</div>

<h2>
{safe_html(combined["title"])}
</h2>

<p>
{safe_html(combined["message"])}
</p>

</div>
""",
                unsafe_allow_html=True
            )

        # ------------------------------------------------------
        # IMPORTANT NOTICE
        # ------------------------------------------------------

        st.markdown(
            """
<div class="status-info">

<b>Remember:</b>

This assessment combines research ECG screening with
self-reported information. It cannot establish a diagnosis.
A qualified healthcare professional should interpret ECG findings
when medical decisions are required.

If serious symptoms are occurring now, seek appropriate emergency
medical care.

</div>
""",
            unsafe_allow_html=True
        )


# ==============================================================
# AI ASSISTANT
# ==============================================================

elif page == "AI Assistant":

    st.markdown(
        '<div class="section-title">Ask RHYTHM-X</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
Ask questions about your screening result, symptoms or
how the platform works.
</div>
""",
        unsafe_allow_html=True
    )

    ecg = st.session_state.ecg_result
    symptoms = st.session_state.symptom_result

    if ecg or symptoms:

        context = []

        if ecg:

            interpretation = patient_friendly_result(
                ecg["dataset"],
                ecg["code"],
                ecg["confidence"]
            )

            context.append(
                interpretation["headline"]
            )

        if symptoms:

            context.append(
                symptoms["level"]
            )

        st.markdown(
            f"""
<div class="status-info">

<b>Current session:</b><br>
{" • ".join(context)}

<br><br>

I can explain this information in simpler language.

</div>
""",
            unsafe_allow_html=True
        )

    for role, text in st.session_state.chat_history:

        if role == "user":

            st.markdown(
                f"""
<div class="chat-user">
<b>You</b><br>
{safe_html(text)}
</div>
""",
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f"""
<div class="chat-bot">
<b>RHYTHM-X</b><br>
{safe_html(text)}
</div>
""",
                unsafe_allow_html=True
            )

    # ----------------------------------------------------------
    # CHAT LOGIC
    # ----------------------------------------------------------

    def chatbot_response(
        message
    ):

        q = message.lower().strip()

        if not q:

            return "Please type a question."

        if any(
            word in q
            for word in [
                "severe chest pain",
                "crushing chest pain",
                "difficulty breathing",
                "fainting",
                "unconscious",
                "heart attack"
            ]
        ):

            return (
                "If you are currently experiencing severe or sudden "
                "chest pain, major difficulty breathing, fainting, "
                "cold sweating, or similar serious symptoms, seek "
                "emergency medical care immediately. Do not wait for "
                "this application to determine the cause."
            )

        if any(
            phrase in q
            for phrase in [
                "my result",
                "my ecg",
                "what does my result mean",
                "explain my result"
            ]
        ):

            if ecg is None:

                return (
                    "There is no ECG result in the current session yet. "
                    "Upload an ECG from Check Your ECG first."
                )

            interpretation = patient_friendly_result(
                ecg["dataset"],
                ecg["code"],
                ecg["confidence"]
            )

            return (
                interpretation["headline"]
                + " "
                + interpretation["summary"]
                + " "
                + interpretation["action"]
            )

        if any(
            phrase in q
            for phrase in [
                "my symptoms",
                "symptoms",
                "how do i feel"
            ]
        ):

            if symptoms is None:

                return (
                    "You can complete the Symptoms section. "
                    "It asks about severity, timing, activity and "
                    "associated symptoms."
                )

            return (
                f"Your current symptom screening category is "
                f"{symptoms['level']}. "
                f"{symptoms['recommendation']}"
            )

        if (
            "confidence" in q
            or "sure" in q
        ):

            if ecg:

                return (
                    f"The screening confidence for the current ECG "
                    f"classification is "
                    f"{ecg['confidence'] * 100:.1f}%. "
                    "This is model confidence, not the probability "
                    "that you have a medical condition."
                )

            return (
                "No ECG screening confidence is available yet."
            )

        if (
            "normal" in q
            or "okay" in q
            or "fine" in q
        ):

            if ecg:

                interpretation = patient_friendly_result(
                    ecg["dataset"],
                    ecg["code"],
                    ecg["confidence"]
                )

                return (
                    interpretation["summary"]
                    + " "
                    + interpretation["action"]
                )

            return (
                "Upload an ECG first and I can explain the "
                "screening result in plain language."
            )

        if (
            "ptb" in q
            or "mit" in q
            or "ptb-xl" in q
        ):

            return (
                "The technical ECG datasets are intentionally "
                "hidden from the main patient experience. "
                "RHYTHM-X automatically selects the appropriate "
                "research processing route in the background. "
                "You can find the technical details in Research."
            )

        if (
            "how" in q
            and "work" in q
        ):

            return (
                "RHYTHM-X analyzes the structure of an uploaded ECG, "
                "processes it through the appropriate research model, "
                "and converts the resulting classification into a "
                "plain-language screening explanation. You can then "
                "add symptom information for additional context."
            )

        if (
            "doctor" in q
            or "cardiologist" in q
        ):

            return (
                "The Healthcare section can help you look for "
                "cardiology options by city. If serious symptoms "
                "are occurring now, seek emergency care rather than "
                "waiting for a routine appointment."
            )

        if any(
            word in q
            for word in [
                "hello",
                "hi",
                "hey"
            ]
        ):

            return (
                "Hello 👋 I'm RHYTHM-X. "
                "You can ask me to explain your ECG result, "
                "symptoms, confidence or the assessment."
            )

        return (
            "I can explain your ECG result, symptom assessment, "
            "combined screening summary, or how RHYTHM-X works. "
            "For personal medical decisions, please consult a "
            "qualified healthcare professional."
        )

    # ----------------------------------------------------------
    # INPUT
    # ----------------------------------------------------------

    with st.form(
        "chat_form",
        clear_on_submit=True
    ):

        user_message = st.text_input(
            "Ask a question",
            placeholder="What does my ECG result mean?"
        )

        send = st.form_submit_button(
            "Ask RHYTHM-X",
            use_container_width=True
        )

    if send and user_message.strip():

        answer = chatbot_response(
            user_message
        )

        st.session_state.chat_history.append(
            (
                "user",
                user_message
            )
        )

        st.session_state.chat_history.append(
            (
                "assistant",
                answer
            )
        )

        st.rerun()

    if st.button(
        "Clear conversation"
    ):

        st.session_state.chat_history = [
            (
                "assistant",
                "Conversation cleared. How can I help?"
            )
        ]

        st.rerun()


# ==============================================================
# HEALTHCARE
# ==============================================================

elif page == "Healthcare":

    st.markdown(
        '<div class="section-title">Find healthcare support</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="section-subtitle">
Use this section to locate healthcare options in a selected city.
The directory is currently a navigation layer and should be connected
to verified provider data before production deployment.
</div>
""",
        unsafe_allow_html=True
    )

    city = st.selectbox(
        "Choose your city",
        CITIES
    )

    search_query = (
        "cardiologist hospitals "
        + city.replace(
            " ",
            "+"
        )
    )

    google_url = (
        "https://www.google.com/search?q="
        + search_query
    )

    st.markdown(
        f"""
<div class="card-new">

<h3>
Healthcare options in {safe_html(city)}
</h3>

<p>
You can search for cardiologists and hospitals in this location.
</p>

<p>
<a href="{google_url}" target="_blank">
🔎 Search healthcare providers
</a>
</p>

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="status-info">

<b>Important:</b>

For severe, sudden or rapidly worsening symptoms,
do not wait for a routine appointment or directory search.
Seek appropriate emergency medical care.

</div>
""",
        unsafe_allow_html=True
    )


# ==============================================================
# RESEARCH
# ==============================================================

elif page == "Research":

    st.markdown('<div class="research-page-scope">', unsafe_allow_html=True)

    # ==========================================================
    # RHYTHM-X RESEARCH DASHBOARD
    # Only this page is changed. The rest of app.py is unchanged.
    # ==========================================================

    st.markdown(
        """
<style>
.research-hero { margin-bottom: 28px; }
/* Research page: keep all UI text dark and readable. */
.research-hero, .research-hero *,
.research-card, .research-card *,
.chart-card, .chart-card *,
.section-title-rx, .section-title-rx *,
.section-subtitle-rx, .section-subtitle-rx *,
.status-rx, .status-rx *,
.warning-rx, .warning-rx *,
.empty-rx, .empty-rx * { color: #12324a !important; }
.research-card-subtitle, .section-subtitle-rx, .status-rx, .empty-rx { color: #405866 !important; }
.metric-label, .info-label { color: #405866 !important; }
.metric-note { color: #526775 !important; }
.research-hero-title {
    color:#12324a; font-size:2.35rem; font-weight:850;
    letter-spacing:-0.02em; margin-bottom:6px;
}
.research-hero-subtitle {
    color:#687985; font-size:1rem; line-height:1.6;
}
.research-card {
    background:#fff; border:1px solid #dfe8ee; border-radius:20px;
    padding:22px; margin:0 0 20px 0;
    box-shadow:0 8px 25px rgba(15,42,60,.06);
}
.research-card-title {
    color:#12324a; font-size:1.25rem; font-weight:800; margin-bottom:6px;
}
.research-card-subtitle {
    color:#687985; font-size:.84rem; line-height:1.55; margin-bottom:18px;
}
.metric-card {
    background:#f7fafc; border:1px solid #e5edf2; border-radius:15px;
    padding:15px 16px; text-align:center;
}
.metric-value { color:#12324a; font-size:1.65rem; font-weight:850; }
.metric-label {
    color:#526775; font-size:.68rem; font-weight:800;
    text-transform:uppercase; letter-spacing:.05em; margin-top:4px;
}
.metric-note { color:#8a98a2; font-size:.66rem; margin-top:4px; }
.class-pill {
    display:inline-block; background:#eef7fa; color:#0e7490;
    border:1px solid #d9edf3; border-radius:999px;
    padding:7px 11px; margin:4px 5px 4px 0;
    font-size:.75rem; font-weight:750;
}
.info-row {
    display:flex; justify-content:space-between; gap:18px;
    padding:9px 0; border-bottom:1px solid #edf1f4;
}
.info-row:last-child { border-bottom:none; }
.info-label { color:#8795a0; font-size:.68rem; font-weight:800; text-transform:uppercase; }
.info-value { color:#526775; font-size:.78rem; text-align:right; }
.section-title-rx {
    color:#12324a; font-size:1.45rem; font-weight:850;
    margin:32px 0 7px 0;
}
.section-subtitle-rx { color:#687985; line-height:1.6; margin-bottom:18px; }
.status-rx {
    background:#f7fafc; border:1px solid #e3ebf0; border-radius:14px;
    padding:14px 16px; color:#5b6e7b; font-size:.78rem; line-height:1.6;
    margin-top:14px;
}
.warning-rx {
    background:#fff8e8; border-left:4px solid #d59a28;
    border-radius:10px; padding:12px 14px; color:#6d5b35;
    font-size:.76rem; line-height:1.55; margin-top:15px;
}
.chart-card {
    background:#fff; border:1px solid #dfe8ee; border-radius:18px;
    padding:17px; margin-bottom:18px;
    box-shadow:0 7px 22px rgba(15,42,60,.05);
}
.chart-title { color:#12324a; font-size:1rem; font-weight:800; margin-bottom:10px; }
.empty-rx {
    background:#f8fafb; border:1px dashed #cbd8df; border-radius:14px;
    padding:20px; color:#71818b; font-size:.78rem; line-height:1.55;
}

/* Force all Research-page text to a dark, readable colour. */
[data-testid="stAppViewContainer"] .research-page-scope,
[data-testid="stAppViewContainer"] .research-page-scope * {
    color: #12324a !important;
}

.research-report-text {
    background: #fbfcfd !important;
    color: #12324a !important;
    border: 2px dotted #8f1d2c;
    border-radius: 12px;
    padding: 16px 18px;
    overflow-x: auto;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 0.82rem;
    line-height: 1.65;
}

.research-report-table {
    width: 100%;
    border-collapse: collapse;
    color: #12324a !important;
    background: #fbfcfd;
}

.research-report-table th {
    color: #7b1726 !important;
    font-weight: 900;
    text-align: right;
    padding: 8px 12px;
    border-bottom: 2px dotted #8f1d2c;
    white-space: nowrap;
}

.research-report-table th:first-child,
.research-report-table td:first-child {
    text-align: left;
}

.research-report-table td {
    color: #12324a !important;
    font-weight: 650;
    padding: 7px 12px;
    border-bottom: 1px dotted #9b3341;
    text-align: right;
    white-space: nowrap;
}

.research-report-table tr:last-child td {
    border-bottom: none;
}

.research-report-table .report-section td {
    color: #7b1726 !important;
    font-weight: 900;
    border-top: 2px dotted #8f1d2c;
}

[data-testid="stDataFrame"] *,
[data-testid="stTable"] *,
[data-testid="stMarkdownContainer"] *,
[data-testid="stText"] * {
    color: #12324a !important;
}
</style>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # PAGE TITLE — RHYTHM-X ONLY
    # ----------------------------------------------------------

    st.markdown(
        """
<div class="research-hero">
    <div class="research-hero-title">RHYTHM-X</div>
    <div class="research-hero-subtitle">
        Explainable ECG Intelligence — research model performance,
        classification results and evaluation visualizations.
    </div>
</div>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # VERIFIED MODEL INFORMATION
    # ----------------------------------------------------------

    research_models = [
        {
            "key": "mitbih",
            "title": "MIT-BIH Arrhythmia Model",
            "version": "V1",
            "task": "Beat-level ECG classification",
            "input": "Single-channel ECG beat",
            "classes": [(k, v[1]) for k, v in MIT_LABELS.items()],
            "accuracy": "88.95%",
            "precision": "31.42%",
            "recall": "33.79%",
            "f1": "32.47%",
            "metric_note": "Macro average / verified stored result",
            "role": "Arrhythmia pattern classification",
        },
        {
            "key": "ptb",
            "title": "PTB V5.2 Model",
            "version": "V5.2",
            "task": "Binary myocardial-infarction screening",
            "input": "12-lead ECG",
            "classes": [(k, v[1]) for k, v in PTB_LABELS.items()],
            "accuracy": "77.63%",
            "precision": "89.58%",
            "recall": "78.18%",
            "f1": "83.50%",
            "metric_note": "Currently stored evaluation: 76 / 78 records",
            "role": "Binary MI / non-MI classification",
        },
        {
            "key": "ptbxl",
            "title": "PTB-XL V3 Model",
            "version": "V3",
            "task": "Multi-class 12-lead ECG classification",
            "input": "12-lead ECG",
            "classes": [(k, v[1]) for k, v in PTBXL_LABELS.items()],
            "accuracy": "76.24%",
            "precision": "61.24%",
            "recall": "61.41%",
            "f1": "61.17%",
            "metric_note": "Macro average from stored classification report",
            "role": "Multi-class ECG abnormality classification",
        },
    ]

    # ----------------------------------------------------------
    # MODEL CARDS
    # ----------------------------------------------------------

    st.markdown(
        '<div class="section-title-rx">Model performance</div>'
        '<div class="section-subtitle-rx">'
        'Verified experimental metrics for the research models. '
        'Each model is evaluated according to its own dataset and task.'
        '</div>',
        unsafe_allow_html=True
    )

    for start in range(0, len(research_models), 3):
        cols = st.columns(3, gap="medium")
        for col, model_info in zip(cols, research_models[start:start + 3]):
            with col:
                st.markdown(
                    f"""
<div class="research-card" style="min-height:100%;">
    <div class="research-card-title">{model_info['title']}</div>
    <div class="research-card-subtitle">{model_info['task']}</div>
    <div class="metric-note" style="margin-bottom:10px;">Model version: {model_info['version']}</div>
</div>
""",
                    unsafe_allow_html=True
                )
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{model_info["accuracy"]}</div><div class="metric-label">Accuracy</div></div>',
                        unsafe_allow_html=True
                    )
                with m2:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{model_info["precision"]}</div><div class="metric-label">Precision</div></div>',
                        unsafe_allow_html=True
                    )
                m3, m4 = st.columns(2)
                with m3:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{model_info["recall"]}</div><div class="metric-label">Recall</div></div>',
                        unsafe_allow_html=True
                    )
                with m4:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{model_info["f1"]}</div><div class="metric-label">F1-score</div></div>',
                        unsafe_allow_html=True
                    )

                st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
                st.markdown('<div class="research-card">', unsafe_allow_html=True)
                st.markdown('<div class="info-row"><span class="info-label">Input</span><span class="info-value">' + model_info["input"] + '</span></div>', unsafe_allow_html=True)
                st.markdown('<div class="info-row"><span class="info-label">Task</span><span class="info-value">' + model_info["task"] + '</span></div>', unsafe_allow_html=True)
                st.markdown('<div class="info-row"><span class="info-label">Model role</span><span class="info-value">' + model_info["role"] + '</span></div>', unsafe_allow_html=True)
                st.markdown('<div style="margin-top:12px"><div class="info-label" style="margin-bottom:5px">Predicted classes</div>' + ''.join(f'<span class="class-pill">{code} — {name}</span>' for code, name in model_info["classes"]) + '</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                st.caption(model_info["metric_note"])

    # ----------------------------------------------------------
    # SUMMARY TABLE
    # ----------------------------------------------------------

    st.markdown('<div class="section-title-rx">Performance comparison</div>', unsafe_allow_html=True)
    summary_df = pd.DataFrame([
        {
            "Model": x["title"],
            "Accuracy": x["accuracy"],
            "Precision": x["precision"],
            "Recall": x["recall"],
            "F1-score": x["f1"],
            "Classes": ", ".join(str(code) for code, _ in x["classes"]),
        }
        for x in research_models
    ])
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ----------------------------------------------------------
    # RESULT FILE DISCOVERY
    # ----------------------------------------------------------

    def research_files(model_key):
        """Find research files only inside the matching model folder."""
        root = RESULT_DIR / model_key
        if not root.exists() or not root.is_dir():
            return []

        found = []
        seen = set()
        try:
            candidates = root.rglob("*")
        except Exception:
            candidates = []

        for path in candidates:
            if not path.is_file():
                continue
            key = str(path.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
        return found

    def pick_result_file(files, keywords, extensions=None):
        extensions = extensions or {".png", ".jpg", ".jpeg", ".webp", ".csv", ".txt", ".json", ".xlsx"}
        ranked = []
        for path in files:
            if path.suffix.lower() not in extensions:
                continue
            name = path.name.lower().replace("-", "_").replace(" ", "_")
            score = sum(1 for word in keywords if word in name)
            if score:
                ranked.append((score, len(name), path))
        if not ranked:
            return None
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked[0][2]

    def show_image_if_exists(path, caption):
        """Display only a readable image; never expose a PIL traceback."""
        if path is None or not path.exists() or Image is None:
            return False
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                image_data = img.convert("RGB").copy()
            st.image(
                image_data,
                caption=caption,
                use_container_width=True
            )
            return True
        except Exception:
            return False

    def is_valid_research_image(path):
        """Return True only when PIL can read and verify an image."""
        if path is None or not path.exists() or Image is None:
            return False
        try:
            with Image.open(path) as img:
                img.verify()
            return True
        except Exception:
            return False

    def render_classification_report(report_text):
        """Render sklearn-style text reports as a readable aligned table."""
        import re

        rows = []
        accuracy_line = None
        macro_line = None
        weighted_line = None

        for raw in report_text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.lower().startswith("precision recall"):
                continue

            m = re.match(
                r"^(?P<label>.+?)\s+(?P<p>0(?:\.\d+)?|1(?:\.0+)?)\s+"
                r"(?P<r>0(?:\.\d+)?|1(?:\.0+)?)\s+"
                r"(?P<f>0(?:\.\d+)?|1(?:\.0+)?)\s+"
                r"(?P<s>\d+)$",
                line
            )
            if m:
                label = m.group("label").strip()
                row = (label, m.group("p"), m.group("r"), m.group("f"), m.group("s"))
                if label == "macro avg":
                    macro_line = row
                elif label == "weighted avg":
                    weighted_line = row
                else:
                    rows.append(row)
                continue

            m = re.match(r"^accuracy\s+(?P<a>0(?:\.\d+)?|1(?:\.0+)?)\s+(?P<s>\d+)$", line)
            if m:
                accuracy_line = ("accuracy", m.group("a"), "", "", m.group("s"))

        rows.extend([r for r in [accuracy_line, macro_line, weighted_line] if r is not None])

        if not rows:
            st.markdown(
                f'<pre class="research-report-text">{safe_html(report_text)}</pre>',
                unsafe_allow_html=True
            )
            return

        html = [
            '<div class="research-report-text">',
            '<table class="research-report-table">',
            '<thead><tr><th>Class / Metric</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>',
            '<tbody>'
        ]
        for label, precision, recall, f1, support in rows:
            extra = ' class="report-section"' if label in {"accuracy", "macro avg", "weighted avg"} else ""
            html.append(
                f'<tr{extra}><td>{safe_html(label)}</td>'
                f'<td>{safe_html(precision)}</td><td>{safe_html(recall)}</td>'
                f'<td>{safe_html(f1)}</td><td>{safe_html(support)}</td></tr>'
            )
        html.append('</tbody></table></div>')
        st.markdown("".join(html), unsafe_allow_html=True)

    # ----------------------------------------------------------
    # CONFUSION MATRIX / ROC / CLASSIFICATION REPORT
    # ----------------------------------------------------------

    st.markdown('<div class="section-title-rx">Evaluation visualizations</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle-rx">'
        'Confusion matrices, ROC curves, classification reports and '
        'training curves are loaded from the existing research result files. '
        'No values are fabricated by this page.'
        '</div>',
        unsafe_allow_html=True
    )

    chart_specs = {
        "mitbih": {
            "title": "MIT-BIH V1",
            "confusion": ["confusion", "matrix"],
            "roc": ["roc"],
            "accuracy": ["accuracy"],
            "loss": ["loss"],
            "report": ["classification", "report"],
            "explain": ["grad", "cam"],
        },
        "ptb": {
            "title": "PTB V5.2",
            "confusion": ["confusion", "matrix"],
            "roc": ["roc"],
            "accuracy": ["accuracy"],
            "loss": ["loss"],
            "report": ["classification", "report"],
            "explain": ["grad", "cam"],
        },
        "ptbxl": {
            "title": "PTB-XL V3",
            "confusion": ["confusion", "matrix"],
            "roc": ["roc"],
            "accuracy": ["accuracy"],
            "loss": ["loss"],
            "report": ["classification", "report"],
            "explain": ["grad", "cam"],
        },
    }

    for model_key, spec in chart_specs.items():
        files = research_files(model_key)
        confusion = pick_result_file(files, spec["confusion"])
        roc = pick_result_file(files, spec["roc"])
        accuracy_plot = pick_result_file(files, spec["accuracy"])
        loss_plot = pick_result_file(files, spec["loss"])
        report_file = pick_result_file(
            files,
            spec["report"],
            {".png", ".jpg", ".jpeg", ".webp", ".csv", ".txt", ".json", ".xlsx"}
        )
        explain_file = pick_result_file(
            files,
            spec["explain"],
            {".png", ".jpg", ".jpeg", ".webp"}
        )

        # Ignore corrupt files that merely have an image extension.
        if not is_valid_research_image(confusion):
            confusion = None
        if not is_valid_research_image(roc):
            roc = None
        if not is_valid_research_image(accuracy_plot):
            accuracy_plot = None
        if not is_valid_research_image(loss_plot):
            loss_plot = None
        if not is_valid_research_image(explain_file):
            explain_file = None

        report_exists = report_file is not None

        st.markdown(f'<div class="research-card"><div class="research-card-title">{spec["title"]}</div>', unsafe_allow_html=True)

        # Show only existing readable visuals. Missing visuals create no
        # placeholder, so there is no artificial blank space.
        visual_items = [
            ("Confusion matrix", confusion, f"{spec['title']} confusion matrix"),
            ("ROC curve", roc, f"{spec['title']} ROC curve"),
            ("Training / validation accuracy", accuracy_plot, f"{spec['title']} accuracy"),
            ("Training / validation loss", loss_plot, f"{spec['title']} loss"),
            ("Explainability", explain_file, f"{spec['title']} explainability"),
        ]
        visual_items = [item for item in visual_items if item[1] is not None]

        for row_start in range(0, len(visual_items), 2):
            row = visual_items[row_start:row_start + 2]
            cols = st.columns(len(row), gap="medium")
            for col, (chart_title, chart_path, chart_caption) in zip(cols, row):
                with col:
                    st.markdown(
                        f'<div class="chart-card"><div class="chart-title">{chart_title}</div>',
                        unsafe_allow_html=True
                    )
                    show_image_if_exists(chart_path, chart_caption)
                    st.markdown('</div>', unsafe_allow_html=True)

        if report_exists:
            st.markdown('<div class="chart-card"><div class="chart-title">Classification report</div>', unsafe_allow_html=True)
            suffix = report_file.suffix.lower()
            try:
                if suffix == ".csv":
                    report_df = pd.read_csv(report_file)
                    st.dataframe(report_df, use_container_width=True, hide_index=True)
                elif suffix == ".xlsx":
                    report_df = pd.read_excel(report_file)
                    st.dataframe(report_df, use_container_width=True, hide_index=True)
                elif suffix == ".json":
                    with open(report_file, "r", encoding="utf-8") as fh:
                        report_obj = pd.DataFrame(pd.read_json(fh))
                    st.dataframe(report_obj, use_container_width=True)
                elif suffix in {".txt"}:
                    report_text = report_file.read_text(
                        encoding="utf-8",
                        errors="replace"
                    )
                    render_classification_report(report_text)
                else:
                    st.image(str(report_file), use_container_width=True)
            except Exception:
                st.caption(
                    "This classification report is not available in a readable format."
                )
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ----------------------------------------------------------
    # CLASSES / DATASET ROLE
    # ----------------------------------------------------------

    st.markdown('<div class="section-title-rx">Datasets and predicted classes</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle-rx">The classes below are the actual output categories defined in the current app.</div>', unsafe_allow_html=True)

    dataset_cols = st.columns(3, gap="medium")
    for col, info in zip(dataset_cols, research_models):
        with col:
            st.markdown(f'<div class="research-card"><div class="research-card-title">{info["title"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="research-card-subtitle">{info["task"]}</div>', unsafe_allow_html=True)
            for code, name in info["classes"]:
                st.markdown(f'<span class="class-pill">{code}</span> {name}', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ----------------------------------------------------------
    # RESEARCH INTERPRETATION / LIMITATIONS
    # ----------------------------------------------------------

    st.markdown('<div class="section-title-rx">Research interpretation</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="status-rx">
<b>Accuracy</b> — proportion of evaluated samples classified correctly.<br>
<b>Precision</b> — how often predictions for a class were correct under the evaluation setup.<br>
<b>Recall</b> — how much of the actual class was identified by the model.<br>
<b>F1-score</b> — harmonic mean of precision and recall.<br>
<b>ROC curve</b> — threshold-based discrimination analysis when a verified ROC result is available.<br>
<b>Confusion matrix</b> — shows how samples from each actual class were classified.
</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="warning-rx">
<b>Evaluation note:</b> PTB V5.2 currently reflects the stored evaluation of
76 of 78 test records. PTB-XL V3 uses the macro-average precision, recall and
F1-score reported in its stored classification report. These results are
experimental research metrics and are not clinical diagnostic probabilities.
</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="status-rx">
<b>Research / educational prototype.</b> RHYTHM-X is not a clinical diagnostic system.
Model outputs should be interpreted in the context of the corresponding dataset,
preprocessing pipeline, class distribution and evaluation coverage.
</div>
""",
        unsafe_allow_html=True
    )


    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================
# ABOUT
# ==============================================================
# ABOUT
# ==============================================================

elif page == "About":

    st.markdown(
        """
<style>
.about-rx-title {
    color: #12324a !important;
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.35;
}
.about-rx-title * { color: #12324a !important; }
</style>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">About RHYTHM-X</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="card-new">

<div class="pill">
RESEARCH PROJECT
</div>

<h2 class="about-rx-title">
An Explainable Deep Learning Framework for Early Detection and
Localisation of Hrid-Mamsa-Kshaya using Hrid-Lekha-Chitra
</h2>

<p>
RHYTHM-X is the user-facing platform built around this research
framework. Its purpose is to demonstrate how deep-learning ECG
analysis can be transformed into an understandable and
interactive screening experience.
</p>

<h3>
The idea
</h3>

<p>
Traditional machine-learning applications often expose the
technical complexity of the model directly to the user.
RHYTHM-X takes a different approach.
</p>

<p>
The technical pipeline works in the background while the user
receives a simple explanation of the ECG screening result,
symptom context and possible next steps.
</p>

<h3>
Multimodal approach
</h3>

<p>
The platform combines ECG signal information with
self-reported symptom information to create a broader
screening context.
</p>

<h3>
Research datasets
</h3>

<ul>

<li>
MIT-BIH Arrhythmia
</li>

<li>
PTB
</li>

<li>
PTB-XL
</li>

</ul>

<h3>
Why explainability matters
</h3>

<p>
A classification number alone is difficult for a non-technical
user to understand. RHYTHM-X therefore converts technical
classification output into patient-oriented language while
clearly communicating that the result is a research screening
output rather than a diagnosis.
</p>

</div>
""",
        unsafe_allow_html=True
    )

    # ----------------------------------------------------------
    # MEDICAL DISCLAIMER
    # ----------------------------------------------------------

    st.markdown(
        """
<div class="status-danger">

<h3>
Medical disclaimer
</h3>

<p>
RHYTHM-X is a student/research prototype.
It is not a medical device and must not be used to make
independent clinical decisions.
</p>

<p>
ECG predictions, symptom assessments and assistant responses
are intended for educational and research purposes.
They cannot replace professional examination, ECG interpretation,
diagnosis or treatment.
</p>

<p>
If severe, sudden or rapidly worsening symptoms occur,
seek appropriate emergency medical care immediately.
</p>

</div>
""",
        unsafe_allow_html=True
    )


# ==============================================================
# FOOTER
# ==============================================================

st.markdown(
    """
<div class="footer">

<b>RHYTHM-X</b> • Explainable ECG Intelligence

<br>

An Explainable Deep Learning Framework for Early Detection and
Localisation of Hrid-Mamsa-Kshaya using Hrid-Lekha-Chitra

<br><br>

MIT-BIH • PTB • PTB-XL

<br><br>

Research / educational prototype only.
Not a clinical diagnostic system.

</div>
""",
    unsafe_allow_html=True
)