"""Baseline classifier trainer for the original RadioML 2016.10A pickle dictionary."""
import argparse,pickle,os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,classification_report

def extract_features(x):
    a=np.asarray(x)
    z=(a[0]+1j*a[1]) if a.ndim==2 and a.shape[0]==2 else ((a[:,0]+1j*a[:,1]) if a.ndim==2 and a.shape[1]==2 else a.reshape(-1).astype(complex))
    amp=np.abs(z)+1e-12;ph=np.unwrap(np.angle(z));dp=np.diff(ph);p=amp**2;fft=np.abs(np.fft.fft(z))
    return np.nan_to_num(np.array([amp.mean(),amp.std(),amp.max(),amp.min(),p.mean(),p.std(),
      np.cos(ph).mean(),np.sin(ph).mean(),np.cos(ph).std(),np.sin(ph).std(),
      dp.mean(),dp.std(),np.abs(dp).mean(),np.diff(amp).mean(),np.diff(amp).std(),
      fft.mean(),fft.std(),(p**2).mean()/(p.mean()**2+1e-12)],float))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",required=True);ap.add_argument("--limit-per-class",type=int,default=3000);ap.add_argument("--output",default="models/modulation_model.pkl");args=ap.parse_args()
    with open(args.data,"rb") as f:d=pickle.load(f,encoding="latin1")
    X=[];y=[]
    for (mod,snr),samples in d.items():
        label=mod.decode() if isinstance(mod,bytes) else str(mod)
        for sample in samples[:args.limit_per_class]:X.append(extract_features(sample));y.append(label)
    X=np.vstack(X);y=np.asarray(y)
    xt,xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=250,class_weight="balanced",random_state=42,n_jobs=-1))
    model.fit(xt,yt);pred=model.predict(xv)
    print("Held-out accuracy:",accuracy_score(yv,pred));print(classification_report(yv,pred))
    os.makedirs(os.path.dirname(args.output) or ".",exist_ok=True)
    with open(args.output,"wb") as f:pickle.dump(model,f)
    print("Saved:",args.output)
if __name__=="__main__":main()
