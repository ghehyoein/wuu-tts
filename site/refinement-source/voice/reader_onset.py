"""Reduce pre-phonation bleed and isolated voiced sidebands at the start of a reading."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage,signal
from repair_periodicity import analyse
from repair_flutter import inspect,CENTERS

HERE=Path(__file__).resolve().parent
PROFILE=HERE/'stream-model/repair-attention/onset-reference.npz'
FS=24000
HOP=120

def describe(w):
    f,_,log_period=analyse(w)
    _,ripple,_=inspect(w)
    t=np.arange(len(f))*HOP/FS
    f0=FS/np.exp(log_period)
    loud=f[:,1]>max(-43.,float(np.percentile(f[:,1],90))-25.)
    voiced=(f[:,0]>2)&loud
    voiced=ndimage.binary_opening(voiced,structure=np.ones(3,bool))
    hits=np.flatnonzero(voiced)
    start=t[hits[0]] if len(hits) else np.inf
    core=voiced&(t>=start)&(t<start+.30)
    return t,f0,core,ripple[:len(t)]

def fit():
    import hashlib,math,soundfile as sf
    refs=sorted((HERE.parent/'reference-voice-originals').glob('*.wav'))
    assert len(refs)==8
    levels=[]
    for ref in refs:
        w,s=sf.read(ref,always_2d=True)
        g=math.gcd(FS,s)
        x=signal.resample_poly(w.mean(1),FS//g,s//g)
        _,_,core,r=describe(x[:FS])
        if core.sum()<4:raise ValueError(ref.name+' has no usable voiced onset')
        levels.append(np.percentile(abs(r[core]),65,axis=0))
    np.savez(PROFILE,ripple_db=np.median(levels,axis=0).astype('f4'),
             evidence=[hashlib.sha256(ref.read_bytes()).hexdigest() for ref in refs])

@lru_cache(maxsize=1)
def limits():
    with np.load(PROFILE) as d:return d['ripple_db']

def leading_floor(w):
    # Open ahead of the first audible energy in either the broadband or fricative band.
    n=min(len(w),FS//3)
    frames=w[:n//HOP*HOP].reshape(-1,HOP)
    if len(frames)<4:return w
    rms=np.sqrt(np.mean(frames**2,axis=1))
    bright=np.sqrt(np.mean(np.diff(frames,axis=1)**2,axis=1))
    active=(rms>min(.0035,max(.0015,float(rms.max())*.016)))|(bright>.0018)
    where=np.flatnonzero(active)
    if not len(where) or where[0]<3:return w
    end=int(where[0])*HOP
    a=max(0,end-3*HOP)
    w[:a]*=.025
    w[a:end]*=.025+.975*(.5-.5*np.cos(np.linspace(0,np.pi,end-a)))
    return w

def apply(w):
    if len(w)<FS//8 or not PROFILE.is_file():return w
    n=min(len(w),int(.85*FS))
    original=w[:n]
    x=leading_floor(original.copy())
    t,f0,core,ripple=describe(x)
    if core.any():
        # Keep every unvoiced attack intact. Limit the change to the first voiced nucleus.
        i0=np.flatnonzero(core)[0]
        # Brief dips in voicing confidence occur between glottal cycles. Preserve
        # the unvoiced frames but resume treatment on the same vowel after a dip.
        nucleus=ndimage.binary_closing(core,structure=np.ones(7,bool))|core
        stop=i0+np.flatnonzero(~nucleus[i0:])[0] if np.any(~nucleus[i0:]) else len(core)
        core[stop:]=False
        gate=ndimage.gaussian_filter1d(core.astype(float),1.25)*core
        gate*=np.clip((.62-t)/.10,0,1)
        freq,st,s=signal.stft(x,fs=FS,nperseg=720,noverlap=600,nfft=1024)
        amp=20*np.log10(abs(s)+1e-9)
        prominence=amp-ndimage.median_filter(amp,size=(11,1))
        persistent=ndimage.percentile_filter(prominence,35,size=(1,5))
        pitch=np.interp(st,t,f0)
        h=freq[:,None]/pitch[None,:]
        between=np.clip((abs(h-np.rint(h))-.21)/.22,0,1)
        attenuation=-np.clip((persistent-6.)*.35,0,3.5)*between
        attenuation*=((freq>=350)&(freq<=4600))[:,None]
        # Relative to the measured natural modulation in the eight recordings.
        excess=np.sign(ripple)*np.maximum(abs(ripple)-limits(),0)
        db=-np.clip(excess*.48,-2.,2.)
        band=np.stack([np.interp(freq,[0,*CENTERS,11000],[0,*row,0]) for row in db],axis=1)
        # STFT pads one extra frame for nonintegral tail lengths.
        if band.shape[1]<len(st):band=np.pad(band,((0,0),(0,len(st)-band.shape[1])),mode='edge')
        attenuation+=band[:,:len(st)]
        attenuation*=np.interp(st,t,gate,right=0.)[None,:]
        _,delta=signal.istft(s*np.expm1(attenuation*np.log(10)/20),fs=FS,nperseg=720,noverlap=600,nfft=1024)
        # No window leakage into a preceding sibilant or the rest of the reading.
        x+=delta[:n]*np.interp(np.arange(n)/FS,t,gate,right=0)
    out=w.copy()
    out[:n]=np.clip(x,-1,1)
    return out

if __name__=='__main__':fit()
