import os
import pickle
import io

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib

from scipy.signal import welch, spectrogram, find_peaks

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="PROJECT SPECTRA",
    page_icon="📡",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #e8eef8;
}
[data-testid="stSidebar"] {
    background: #101b2d;
}
div[data-testid="stMetric"] {
    background: #142238;
    padding: 12px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL PATHS
# =========================================================

MODEL = "models/modulation_model.pkl"

ANOMALY_MODEL = "models/anomaly_model.pkl"
ANOMALY_SCALER = "models/anomaly_scaler.pkl"

TRAINING_SAMPLE_RATE = 20_000_000
ANOMALY_WINDOW_SIZE = 200_000


# =========================================================
# READ UPLOADED I/Q DATA
# =========================================================

def read_iq(f, layout):

    if f.name.lower().endswith(".npy"):

        a = np.load(f, allow_pickle=False)

        if np.iscomplexobj(a):
            z = a.reshape(-1)

        elif a.ndim == 2 and a.shape[1] == 2:
            z = a[:, 0] + 1j * a[:, 1]

        elif a.ndim == 2 and a.shape[0] == 2:
            z = a[0] + 1j * a[1]

        else:
            raise ValueError(
                "NPY must contain complex samples or "
                "a two-column/two-row I/Q array."
            )

    else:

        d = pd.read_csv(f)

        if layout == "I and Q columns":

            cols = {str(c).lower(): c for c in d.columns}

            if "i" in cols and "q" in cols:
                i = d[cols["i"]]
                q = d[cols["q"]]

            elif len(d.columns) >= 2:
                i, q = d.iloc[:, 0], d.iloc[:, 1]

            else:
                raise ValueError("CSV needs I and Q columns.")
