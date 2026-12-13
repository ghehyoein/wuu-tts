"""Paired, band-specific amplitude correction for voiced 16–42 Hz modulation."""
from functools import lru_cache
import numpy as np
from scipy import signal,ndimage
from repair_attention import RELEASE
from repair_periodicity import analyse

EDGES=[80,350,700,1400,2800,5500,9500]
CENTERS=np.sqrt(np.array(EDGES[:-1])*EDGES[1:])
FREQ=np.fft.rfftfreq(512,1/24000)

def inspect(w):
    _,_,spec=signal.stft(w,fs=24000,nperseg=480,noverlap=360,nfft=512)
    bands=np.stack([10*np.log10(np.mean(abs(spec[(FREQ>=a)&(FREQ<b)])**2,axis=0)+1e-12)
                    for a,b in zip(EDGES,EDGES[1:])],axis=1)
    sos=signal.butter(3,(16,42),fs=200,btype='bandpass',output='sos')
    ripple=signal.sosfiltfilt(sos,bands,axis=0)
    return spec,ripple,bands

def features(ripple,bands):
    return np.column_stack((ripple,np.roll(ripple,1,axis=0),np.roll(ripple,-1,axis=0),
        ripple*np.clip((bands+60)/24,0,2),ripple*np.abs(ripple).clip(0,5)))

@lru_cache(maxsize=1)
def params():
    with np.load(RELEASE/'flutter.npz') as d:return dict(d)

def apply(w,amount=1.):
    if len(w)<2880:return w
    spec,ripple,bands=inspect(w)
    _,gate,_=analyse(w)
    gate=np.pad(gate,(0,len(ripple)-len(gate)),mode='edge')
    pred=(features(ripple,bands)@params()['weight']).clip(-2.2,2.2)*gate[:,None]*amount
    # Crossfade between voiced bands while keeping the highest breath band intact.
    db=np.array([np.interp(FREQ,[0,*CENTERS,11000],[0,*row,0]) for row in pred]).T
    _,change=signal.istft(spec*np.expm1(db*np.log(10)/20),fs=24000,nperseg=480,noverlap=360,nfft=512)
    return np.clip(w+change[:len(w)],-1,1).astype('f4')

def fit():
    import json
    from repair_attention import RUN
    from precision_student import DATA
    split=json.loads((RUN/'bank-fit.json').read_text('utf8'))
    xs=[];ys=[]
    for n in split['train']:
        raw=np.load(RUN/(n+'-repair-wave.npy'))
        with np.load(DATA/(n+'.npz')) as d:gold=d['target']
        _,r,b=inspect(raw)
        _,target,_=inspect(gold)
        _,g,_=analyse(raw)
        valid=np.flatnonzero(g>.55)
        xs.append(features(r,b)[valid]);ys.append((target-r)[valid])
    x=np.vstack(xs);y=np.vstack(ys)
    weight=np.linalg.solve(x.T@x+90*np.eye(x.shape[1]),x.T@y)
    np.savez(RELEASE/'flutter.npz',weight=weight,training_frames=len(x))
    print(len(x),'stable voiced frames',flush=True)

if __name__=='__main__':fit()
