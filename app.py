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

