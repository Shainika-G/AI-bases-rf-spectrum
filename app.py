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

            z = (
                pd.to_numeric(i, errors="coerce").to_numpy()
                + 1j * pd.to_numeric(q, errors="coerce").to_numpy()
            )

        else:

            z = pd.to_numeric(
                d.iloc[:, 0],
                errors="coerce"
            ).dropna().to_numpy()

            if not np.iscomplexobj(z):
                raise ValueError(
                    "Single-column CSV must contain complex values."
                )

    z = np.asarray(z, dtype=np.complex64).reshape(-1)

    # Limit recording size to control memory usage
    z = z[:1_000_000]

    z = z[
        np.isfinite(z.real) &
        np.isfinite(z.imag)
    ]

    if len(z) < 32:
        raise ValueError(
            "At least 32 valid I/Q samples are required."
        )

    return z


# =========================================================
# SIGNAL MEASUREMENTS
# =========================================================

def measurements(z, fs):

    p = np.abs(z) ** 2

    f, P = welch(
        z,
        fs=fs,
        nperseg=min(1024, len(z)),
        return_onesided=False
    )

    f = np.fft.fftshift(f)
    P = np.fft.fftshift(P)

    w = P / (P.sum() + 1e-12)

    c = float(np.sum(f * w))

    return {
        "Dominant frequency (Hz)": float(f[np.argmax(P)]),
        "RMS amplitude": float(np.sqrt(np.mean(p))),
        "Mean signal power": float(np.mean(p)),
        "Peak sample power": float(np.max(p)),
        "Spectral centroid (Hz)": c,
        "Spectral spread (Hz)": float(
            np.sqrt(np.sum((f - c) ** 2 * w))
        )
    }
def detect_peaks(z, fs, prominence=6):
    """
    Detect prominent peaks in the RF power spectrum.
    """
    f, psd = welch(
        z,
        fs=fs,
        nperseg=min(4096, len(z)),
        return_onesided=False
    )

    f = np.fft.fftshift(f)
    psd = np.fft.fftshift(psd)

    psd_db = 10 * np.log10(psd + 1e-12)

    peaks, properties = find_peaks(
        psd_db,
        prominence=prominence,
        distance=5
    )

    results = pd.DataFrame({
        "Frequency (Hz)": f[peaks],
        "Power (dB)": psd_db[peaks],
        "Prominence (dB)": properties["prominences"]
    })

    return results.sort_values(
        "Power (dB)", ascending=False
    ).reset_index(drop=True)



# =========================================================
# AI ANOMALY FEATURE EXTRACTION
# =========================================================

def anomaly_features(z, fs):

    # Use the same window length used during model training
    z = z[:ANOMALY_WINDOW_SIZE]

    if len(z) < 4096:
        raise ValueError(
            "At least 4096 samples are required for AI anomaly analysis."
        )

    p = np.abs(z) ** 2

    # Match the Welch settings used during training
    f, psd = welch(
        z,
        fs=fs,
        nperseg=4096
    )

    total_power = np.sum(psd) + 1e-12

    centroid = np.sum(f * psd) / total_power

    bandwidth = np.sqrt(
        np.sum(((f - centroid) ** 2) * psd)
        / total_power
    )

    features = np.array([[
        np.sqrt(np.mean(p)),
        np.max(p),
        np.mean(p),
        centroid,
        bandwidth
    ]])

    return features


# =========================================================
# AI ANOMALY DETECTION
# =========================================================

def detect_anomaly(z, fs):

    if not os.path.exists(ANOMALY_MODEL):
        return None

    if not os.path.exists(ANOMALY_SCALER):
        return None

    features = anomaly_features(z, fs)

    scaler = joblib.load(ANOMALY_SCALER)
    model = joblib.load(ANOMALY_MODEL)

    scaled_features = scaler.transform(features)

    prediction = model.predict(scaled_features)[0]

    score = float(
        model.decision_function(scaled_features)[0]
    )

    if prediction == -1:
        status = "Potential Anomaly"
    else:
        status = "Normal"

    return {
        "status": status,
        "prediction": int(prediction),
        "score": score
    }


# =========================================================
# POWER SPECTRAL DENSITY
# =========================================================

def chart_psd(z, fs):

    f, p = welch(
        z,
        fs=fs,
        nperseg=min(4096, len(z)),
        return_onesided=False
    )

    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p)

    psd_db = 10 * np.log10(p + 1e-15)
    peaks_table = detect_peaks(z, fs)

    fig, ax = plt.subplots(figsize=(10, 4))

    # Display frequency in MHz for easier reading
    f_mhz = f / 1e6
    ax.plot(f_mhz, psd_db, label="RF Spectrum", linewidth=1)

    if not peaks_table.empty:
        peak_freq_mhz = peaks_table["Frequency (Hz)"].to_numpy() / 1e6
        peak_power_db = peaks_table["Power (dB)"].to_numpy()

        ax.scatter(
            peak_freq_mhz,
            peak_power_db,
            marker="x",
            s=65,
            label="Detected Peaks",
            zorder=3
        )

        # Label only the 8 strongest peaks to keep the graph readable
        for _, row in peaks_table.head(8).iterrows():
            ax.annotate(
                f"{row['Frequency (Hz)'] / 1e6:.3f} MHz",
                (row["Frequency (Hz)"] / 1e6, row["Power (dB)"]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8
            )
    else:
        ax.text(
            0.5,
            0.95,
            "No prominent peaks detected at the current threshold",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", alpha=0.15)
        )

    ax.set(
        xlabel="Frequency (MHz)",
        ylabel="Power (dB)",
        title="Power Spectral Density with Automatic Peak Detection"
    )

    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    return fig


# =========================================================
# WATERFALL / SPECTROGRAM
# =========================================================

def chart_waterfall(z, fs):

    n = min(
        256,
        max(32, len(z) // 4)
    )

    f, t, s = spectrogram(
        z,
        fs=fs,
        nperseg=n,
        return_onesided=False,
        mode="psd"
    )

    f = np.fft.fftshift(f)
    s = np.fft.fftshift(s, axes=0)

    fig, ax = plt.subplots(figsize=(10, 3.5))

    im = ax.pcolormesh(
        t,
        f,
        10 * np.log10(s + 1e-15),
        shading="auto"
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="Frequency (Hz)",
        title="Waterfall / Spectrogram"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Power (dB)"
    )

    fig.tight_layout()

    return fig


# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest" not in st.session_state:
    st.session_state.latest = None


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

page = st.sidebar.radio(
    "PROJECT SPECTRA",
    [
        "Command Centre",
        "Signal Analysis",
        "Signal Library",
        "Reports",
        "Help & Guide",
        "Settings"
    ]
)

st.title(page)


# =========================================================
# COMMAND CENTRE
# =========================================================

if page == "Command Centre":

    a, b, c = st.columns(3)

    a.metric(
        "Analyses this session",
        len(st.session_state.history)
    )

    b.metric(
        "AI anomaly model",
        "Installed"
        if os.path.exists(ANOMALY_MODEL)
        and os.path.exists(ANOMALY_SCALER)
        else "Not installed"
    )

    c.metric(
        "Input",
        "Recorded RF I/Q"
    )

    st.write(
        "A software platform for analysing previously recorded RF I/Q samples."
    )

    st.info(
        "This prototype analyses uploaded recordings. "
        "It does not capture live RF signals."
    )

    st.write(
        "Go to **Signal Analysis** to upload one .npy or .csv recording."
    )


# =========================================================
# SIGNAL ANALYSIS
# =========================================================

elif page == "Signal Analysis":

    f = st.file_uploader(
        "Upload one RF recording",
        type=["npy", "csv"]
    )

    a, b = st.columns(2)

    fs = a.number_input(
        "Sampling rate (Hz)",
        min_value=1.0,
        value=1000000.0,
        step=100000.0
    )

    layout = b.selectbox(
        "CSV layout",
        [
            "I and Q columns",
            "Single complex-value column"
        ]
    )

    st.caption(
        "NPY: complex array or I/Q pairs. "
        "CSV: I and Q columns (recommended names I and Q), "
        "or one complex-valued column. "
        "Enter the sampling rate from the dataset metadata."
    )

    if st.button(
        "Analyse recording",
        type="primary",
        disabled=f is None
    ):

        try:

            z = read_iq(f, layout)

            m = measurements(z, fs)

            # Run AI anomaly detection
            anomaly_result = None

            if (
                os.path.exists(ANOMALY_MODEL)
                and os.path.exists(ANOMALY_SCALER)
            ):

                anomaly_result = detect_anomaly(z, fs)

            st.session_state.latest = {
                "filename": f.name,
                "samples": z,
                "fs": fs,
                "measurements": m,
                "anomaly": anomaly_result
            }

            history_entry = {
                "filename": f.name,
                "sample_count": len(z),
                "sample_rate_hz": fs,
                **m
            }

            if anomaly_result:

                history_entry["AI anomaly result"] = (
                    anomaly_result["status"]
                )

                history_entry["AI anomaly score"] = (
                    anomaly_result["score"]
                )

            st.session_state.history.insert(
                0,
                history_entry
            )

            st.success(
                f"Analysed {len(z):,} valid I/Q samples."
            )

        except Exception as e:

            st.error(str(e))


    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    r = st.session_state.latest

    if r:

        a, b, c = st.columns(3)

        a.metric(
            "Samples",
            f"{len(r['samples']):,}"
        )

        b.metric(
            "Sampling rate",
            f"{r['fs']:,.0f} Hz"
        )

        c.metric(
            "Recording",
            r["filename"]
        )

        # Warn about training sampling rate
        if r["fs"] != TRAINING_SAMPLE_RATE:

            st.warning(
                "The anomaly-detection model was trained using "
                "20 MHz recordings. The current sampling rate differs "
                "from the training rate, so the AI result may not be reliable."
            )

        # Signal visualisations
        st.subheader("Signal Visualisation")

        st.pyplot(
            chart_psd(
                r["samples"],
                r["fs"]
            )
        )

        st.subheader("Automatic Peak Detection")

        detected_peaks = detect_peaks(r["samples"], r["fs"])

        if detected_peaks.empty:
            st.info(
                "No prominent spectral peaks were detected at the current "
                "prominence threshold. This can occur with broadband or "
                "noise-like recordings."
            )
        else:
            st.caption(
                f"{len(detected_peaks)} prominent peak(s) detected. "
                "The table is sorted from highest to lowest power."
            )
            st.dataframe(
                detected_peaks,
                use_container_width=True
            )

        st.pyplot(
            chart_waterfall(
                r["samples"],
                r["fs"]
            )
        )

        fig, ax = plt.subplots(figsize=(4, 4))

        z = r["samples"][:5000]

        ax.scatter(
            z.real,
            z.imag,
            s=4,
            alpha=0.4
        )

        ax.set(
            title="I/Q Constellation",
            xlabel="I",
            ylabel="Q"
        )

        ax.axis("equal")
        ax.grid(alpha=0.2)

        st.pyplot(fig)


        # =================================================
        # CALCULATED PARAMETERS
        # =================================================

        st.subheader(
            "Calculated Signal Parameters"
        )

        st.dataframe(
            pd.DataFrame([r["measurements"]]),
            use_container_width=True
        )


        # =================================================
        # AI ANOMALY DETECTION RESULTS
        # =================================================

        st.subheader(
            "AI-Based Anomaly Detection"
        )

        anomaly = r.get("anomaly")

        if anomaly:

            if anomaly["prediction"] == -1:

                st.error(
                    "⚠️ Potential Anomaly Detected"
                )

                st.write(
                    "The AI model identified an unusual signal pattern "
                    "compared with the patterns represented in its training data."
                )

            else:

                st.success(
                    "Normal Signal Pattern"
                )

                st.write(
                    "The AI model did not identify an unusual pattern "
                    "relative to its training data."
                )

            a, b = st.columns(2)

            a.metric(
                "AI Classification",
                anomaly["status"]
            )

            b.metric(
                "Anomaly Score",
                f"{anomaly['score']:.5f}"
            )

            st.caption(
                "The Isolation Forest model produces a decision score. "
                "Lower scores indicate more unusual patterns. "
                "This score is not a probability or accuracy percentage."
            )

            st.info(
                "The anomaly detector is a prototype trained on "
                "INRIA PLA-AP RF recordings. Its output indicates "
                "statistical deviation from training patterns, "
                "not a confirmed real-world fault."
            )

        else:

            st.warning(
                "AI anomaly model not installed. "
                "Make sure anomaly_model.pkl and anomaly_scaler.pkl "
                "are present inside the models folder."
            )


        # =================================================
        # OPTIONAL MODULATION CLASSIFICATION
        # =================================================

        st.subheader(
            "AI Modulation Classification"
        )

        if os.path.exists(MODEL):

            try:

                from train_model import extract_features

                with open(MODEL, "rb") as mf:
                    model = pickle.load(mf)

                probs = model.predict_proba(
                    [extract_features(r["samples"])]
                )[0]

                order = np.argsort(probs)[::-1][:3]

                for j in order:

                    st.write(
                        f"**{model.classes_[j]}** — "
                        f"{probs[j] * 100:.1f}% model score"
                    )

                    st.progress(
                        float(probs[j])
                    )

            except Exception as e:

                st.warning(
                    f"Modulation classifier could not run: {e}"
                )

        else:

            st.warning(
                "Classifier not installed. "
                "No modulation prediction or confidence score is fabricated."
            )


        # =================================================
        # CSV EXPORT
        # =================================================

        export_data = {
            "filename": r["filename"],
            "sample_count": len(r["samples"]),
            "sample_rate_hz": r["fs"],
            **r["measurements"]
        }

        if anomaly:

            export_data["AI anomaly result"] = anomaly["status"]
            export_data["AI anomaly score"] = anomaly["score"]

        csv = pd.DataFrame(
            [export_data]
        ).to_csv(index=False)

        st.download_button(
            "Download numerical results (CSV)",
            csv,
            "spectra_results.csv",
            "text/csv"
        )


# =========================================================
# SIGNAL LIBRARY
# =========================================================

elif page == "Signal Library":

    st.write(
        "Analysis history for this running session."
    )

    if st.session_state.history:

        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True
        )

    else:

        st.info(
            "No analyses yet."
        )


# =========================================================
# REPORTS
# =========================================================

elif page == "Reports":

    r = st.session_state.latest

    if not r:

        st.info(
            "Run an analysis first."
        )

    else:

        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )

        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet

        buf = io.BytesIO()

        doc = SimpleDocTemplate(
            buf,
            pagesize=A4
        )

        styles = getSampleStyleSheet()

        data = [
            ["Parameter", "Calculated value"]
        ]

        data += [
            [k, f"{v:.6g}"]
            for k, v in r["measurements"].items()
        ]

        t = Table(
            data,
            colWidths=[240, 220]
        )

        t.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#12304a")
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    7
                )
            ])
        )

        story = [
            Paragraph(
                "PROJECT SPECTRA — RF Analysis Report",
                styles["Title"]
            ),

            Spacer(1, 12),

            Paragraph(
                "Recording: " + r["filename"],
                styles["Normal"]
            ),

            Paragraph(
                f"Samples: {len(r['samples']):,} | "
                f"Sampling rate: {r['fs']:,.0f} Hz",
                styles["Normal"]
            ),

            Spacer(1, 12),

            t,

            Spacer(1, 12)
        ]

        # Include AI result in PDF
        anomaly = r.get("anomaly")

        if anomaly:

            story.append(
                Paragraph(
                    "AI-Based Anomaly Detection",
                    styles["Heading2"]
                )
            )

            story.append(
                Paragraph(
                    f"Classification: {anomaly['status']}",
                    styles["Normal"]
                )
            )

            story.append(
                Paragraph(
                    f"Anomaly score: {anomaly['score']:.6f}",
                    styles["Normal"]
                )
            )

            story.append(
                Spacer(1, 8)
            )

            story.append(
                Paragraph(
                    "The Isolation Forest result indicates statistical "
                    "deviation from training patterns. It is not a "
                    "confirmed real-world fault or probability.",
                    styles["BodyText"]
                )
            )

            story.append(
                Spacer(1, 12)
            )

        story.append(
            Paragraph(
                "Measurements are calculated from the uploaded recording. "
                "This application does not perform live RF capture.",
                styles["BodyText"]
            )
        )

        doc.build(story)

        st.download_button(
            "Download PDF report",
            buf.getvalue(),
            "project_spectra_report.pdf",
            "application/pdf"
        )


# =========================================================
# HELP & GUIDE
# =========================================================

elif page == "Help & Guide":

    st.markdown("""
1. Open Signal Analysis and upload one `.npy` or `.csv` file.
2. Enter the correct sampling rate from its metadata.
3. Select the CSV layout if applicable.
4. Click **Analyse recording**.
5. Review the PSD, waterfall, I/Q constellation and measurements.
6. Review the AI-based anomaly detection result.
7. Download numerical results or create a PDF in Reports.

**NPY:** complex samples `(N,)`, or real I/Q pairs `(N,2)` / `(2,N)`.

**CSV:** two numeric columns (I then Q), or one column of complex values.

**AI anomaly detection:** Uses an Isolation Forest model trained on
RF signal features. It identifies patterns that differ from the
training data. The result is experimental and does not confirm
a specific fault or signal source.

The app analyses stored samples; it does not capture live radio signals.
""")


# =========================================================
# SETTINGS
# =========================================================

elif page == "Settings":

    st.write("Theme: dark")

    st.write(
        "Supported uploads: .npy and .csv"
    )

    st.write(
        "Analysis: recorded I/Q samples"
    )

    st.write(
        "AI anomaly model:",
        "Installed"
        if os.path.exists(ANOMALY_MODEL)
        and os.path.exists(ANOMALY_SCALER)
        else "Not installed"
    )

    st.write(
        "Modulation classifier:",
        "Installed"
        if os.path.exists(MODEL)
        else "Not installed"
    )