import os, pickle, io
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import welch, spectrogram

st.set_page_config(page_title="PROJECT SPECTRA", page_icon="📡", layout="wide")
st.markdown("""<style>
.stApp{background:#0b1220;color:#e8eef8}
[data-testid="stSidebar"]{background:#101b2d}
div[data-testid="stMetric"]{background:#142238;padding:12px;border-radius:10px}
</style>""", unsafe_allow_html=True)
MODEL="models/modulation_model.pkl"

def read_iq(f, layout):
    if f.name.lower().endswith(".npy"):
        a=np.load(f,allow_pickle=False)
        if np.iscomplexobj(a): z=a.reshape(-1)
        elif a.ndim==2 and a.shape[1]==2: z=a[:,0]+1j*a[:,1]
        elif a.ndim==2 and a.shape[0]==2: z=a[0]+1j*a[1]
        else: raise ValueError("NPY must contain complex samples or a two-column/two-row I/Q array.")
    else:
        d=pd.read_csv(f)
        if layout=="I and Q columns":
            cols={str(c).lower():c for c in d.columns}
            if "i" in cols and "q" in cols: i,q=d[cols["i"]],d[cols["q"]]
            elif len(d.columns)>=2: i,q=d.iloc[:,0],d.iloc[:,1]
            else: raise ValueError("CSV needs I and Q columns.")
            z=pd.to_numeric(i,errors="coerce").to_numpy()+1j*pd.to_numeric(q,errors="coerce").to_numpy()
        else:
            z=pd.to_numeric(d.iloc[:,0],errors="coerce").dropna().to_numpy()
            if not np.iscomplexobj(z): raise ValueError("Single-column CSV must contain complex values.")
    z=np.asarray(z,dtype=np.complex64).reshape(-1)
    z=z[:1_000_000]
    z=z[np.isfinite(z.real)&np.isfinite(z.imag)]
    if len(z)<32: raise ValueError("At least 32 valid I/Q samples are required.")
    return z
def measurements(z,fs):
    p=np.abs(z)**2
    f,P=welch(z,fs=fs,nperseg=min(1024,len(z)),return_onesided=False)
    f=np.fft.fftshift(f); P=np.fft.fftshift(P); w=P/(P.sum()+1e-12)
    c=float(np.sum(f*w))
    return {"Dominant frequency (Hz)":float(f[np.argmax(P)]),
    "RMS amplitude":float(np.sqrt(np.mean(p))),"Mean signal power":float(np.mean(p)),
    "Peak sample power":float(np.max(p)),"Spectral centroid (Hz)":c,
    "Spectral spread (Hz)":float(np.sqrt(np.sum((f-c)**2*w)))}

def chart_psd(z,fs):
    f,p=welch(z,fs=fs,nperseg=min(2048,len(z)),return_onesided=False); f=np.fft.fftshift(f);p=np.fft.fftshift(p)
    fig,ax=plt.subplots(figsize=(10,3));ax.plot(f,10*np.log10(p+1e-15));ax.set(xlabel="Frequency (Hz)",ylabel="Power (dB)",title="Power Spectral Density");ax.grid(alpha=.25);fig.tight_layout();return fig
def chart_waterfall(z,fs):
    n=min(256,max(32,len(z)//4)); f,t,s=spectrogram(z,fs=fs,nperseg=n,return_onesided=False,mode="psd")
    f=np.fft.fftshift(f);s=np.fft.fftshift(s,axes=0)
    fig,ax=plt.subplots(figsize=(10,3.5));im=ax.pcolormesh(t,f,10*np.log10(s+1e-15),shading="auto");ax.set(xlabel="Time (s)",ylabel="Frequency (Hz)",title="Waterfall / Spectrogram");fig.colorbar(im,ax=ax,label="Power (dB)");fig.tight_layout();return fig

if "history" not in st.session_state: st.session_state.history=[]
if "latest" not in st.session_state: st.session_state.latest=None
page=st.sidebar.radio("PROJECT SPECTRA",["Command Centre","Signal Analysis","Signal Library","Reports","Help & Guide","Settings"])
st.title(page)

if page=="Command Centre":
    a,b,c=st.columns(3);a.metric("Analyses this session",len(st.session_state.history));b.metric("AI model","Installed" if os.path.exists(MODEL) else "Not installed");c.metric("Input","Recorded RF I/Q")
    st.write("A software platform for analysing previously recorded RF I/Q samples.")
    st.info("This prototype analyses uploaded recordings. It does not capture live RF signals.")
    st.write("Go to **Signal Analysis** to upload one .npy or .csv recording.")
elif page=="Signal Analysis":
    f=st.file_uploader("Upload one RF recording",type=["npy","csv"])
    a,b=st.columns(2);fs=a.number_input("Sampling rate (Hz)",min_value=1.0,value=1000000.0,step=100000.0);layout=b.selectbox("CSV layout",["I and Q columns","Single complex-value column"])
    st.caption("NPY: complex array or I/Q pairs. CSV: I and Q columns (recommended names I and Q), or one complex-valued column. Enter the sampling rate from the dataset metadata.")
    if st.button("Analyse recording",type="primary",disabled=f is None):
        try:
            z=read_iq(f,layout);m=measurements(z,fs)
            st.session_state.latest={"filename":f.name,"samples":z,"fs":fs,"measurements":m}
            st.session_state.history.insert(0,{"filename":f.name,"sample_count":len(z),"sample_rate_hz":fs,**m})
            st.success(f"Analysed {len(z):,} valid I/Q samples.")
        except Exception as e: st.error(str(e))
    r=st.session_state.latest
    if r:
        a,b,c=st.columns(3);a.metric("Samples",f"{len(r['samples']):,}");b.metric("Sampling rate",f"{r['fs']:,.0f} Hz");c.metric("Recording",r["filename"])
        st.pyplot(chart_psd(r["samples"],r["fs"]))
        st.pyplot(chart_waterfall(r["samples"],r["fs"]))
        fig,ax=plt.subplots(figsize=(4,4));z=r["samples"][:5000];ax.scatter(z.real,z.imag,s=4,alpha=.4);ax.set(title="I/Q Constellation",xlabel="I",ylabel="Q");ax.axis("equal");ax.grid(alpha=.2);st.pyplot(fig)
        st.subheader("Calculated signal parameters");st.dataframe(pd.DataFrame([r["measurements"]]),use_container_width=True)
        st.subheader("AI modulation classification")
        if os.path.exists(MODEL):
            from train_model import extract_features
            with open(MODEL,"rb") as mf: model=pickle.load(mf)
            probs=model.predict_proba([extract_features(r["samples"])])[0];order=np.argsort(probs)[::-1][:3]
            for j in order: st.write(f"**{model.classes_[j]}** — {probs[j]*100:.1f}% model score");st.progress(float(probs[j]))
        else: st.warning("Classifier not installed. Train it with a labelled RF dataset using train_model.py. No prediction or confidence score is fabricated.")
        csv=pd.DataFrame([{"filename":r["filename"],"sample_count":len(r["samples"]),"sample_rate_hz":r["fs"],**r["measurements"]}]).to_csv(index=False)
        st.download_button("Download numerical results (CSV)",csv,"spectra_results.csv","text/csv")
elif page=="Signal Library":
    st.write("Analysis history for this running session.")
    if st.session_state.history: st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True)
    else: st.info("No analyses yet.")
elif page=="Reports":
    r=st.session_state.latest
    if not r: st.info("Run an analysis first.")
    else:
        from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        buf=io.BytesIO();doc=SimpleDocTemplate(buf,pagesize=A4);styles=getSampleStyleSheet()
        data=[["Parameter","Calculated value"]]+[[k,f"{v:.6g}"] for k,v in r["measurements"].items()]
        t=Table(data,colWidths=[240,220]);t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#12304a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.5,colors.grey),("PADDING",(0,0),(-1,-1),7)]))
        doc.build([Paragraph("PROJECT SPECTRA — RF Analysis Report",styles["Title"]),Spacer(1,12),Paragraph("Recording: "+r["filename"],styles["Normal"]),Paragraph(f"Samples: {len(r['samples']):,} | Sampling rate: {r['fs']:,.0f} Hz",styles["Normal"]),Spacer(1,12),t,Spacer(1,12),Paragraph("Measurements are calculated from the uploaded recording. This application does not perform live RF capture.",styles["BodyText"])])
        st.download_button("Download PDF report",buf.getvalue(),"project_spectra_report.pdf","application/pdf")
elif page=="Help & Guide":
    st.markdown("""1. Open Signal Analysis and upload one .npy or .csv file.
2. Enter the correct sampling rate from its metadata.
3. Select the CSV layout if applicable and click Analyse recording.
4. Review the PSD, waterfall, I/Q constellation and measurements.
5. Download numerical results or create a PDF in Reports.

**NPY:** complex samples `(N,)`, or real I/Q pairs `(N,2)` / `(2,N)`.
**CSV:** two numeric columns (I then Q), or one column of complex values.
The app analyses stored samples; it does not capture live radio signals.""")
elif page=="Settings":
    st.write("Theme: dark");st.write("Supported uploads: .npy and .csv");st.write("Analysis: recorded I/Q samples")
    st.write("Classifier:", "Installed" if os.path.exists(MODEL) else "Not installed")
