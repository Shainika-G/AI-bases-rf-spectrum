# PROJECT SPECTRA — RF Signal Analysis Prototype

A Streamlit application for analysing **previously recorded RF I/Q samples**. It does not capture live RF signals.

## Included
- Upload one `.npy` or `.csv` recording.
- Calculate PSD, dominant frequency, RMS amplitude, mean power, peak sample power, spectral centroid and spectral spread.
- Waterfall/spectrogram and I/Q constellation visualisations.
- CSV numerical export and PDF report.
- Optional top-three modulation classification after training and installing a model.

## Run
Use Python 3.10 or 3.11:
```bash
python -m venv .venv
```
Windows: `.venv\Scripts\activate`
```bash
pip install -r requirements.txt
streamlit run app.py
```

## File formats
- NPY: complex array `(N,)`, or real I/Q pairs `(N,2)` / `(2,N)`.
- CSV: two numeric columns (I then Q; names I and Q recommended), or one complex-valued column.
- Enter the correct sampling rate from the recording metadata. Incorrect metadata makes the frequency axis incorrect.

## AI classifier status
The classifier is **not pre-trained in this package**. It is enabled only after training on labelled data. The included `train_model.py` supports the original RadioML 2016.10A pickle dictionary format:
```bash
python train_model.py --data "path/to/RML2016.10a_dict.pkl"
```
The script prints held-out test performance and saves `models/modulation_model.pkl`. Do not invent or claim an accuracy; report the measured score. RadioML includes simulated channel conditions, so do not describe it as entirely real-world captured RF data. Check dataset terms/licensing before use.

## Current limitations
- No live antenna/SDR capture.
- Sampling rate must be entered manually.
- History is session-only in this starter version (not persistent after app restart).
- AI predictions require a trained model and independent validation.
