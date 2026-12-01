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