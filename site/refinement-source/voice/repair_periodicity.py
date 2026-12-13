"""Learn how much inter-cycle residual to remove in stable, voiced interiors."""
from functools import lru_cache
import numpy as np
from scipy import signal, ndimage
from repair_attention import RELEASE

def analyse(w):
    w=np.asarray(w,dtype='f4')
    f=np.lib.stride_tricks.sliding_window_view(np.pad(w,480,mode='reflect'),960)[::120].copy()
    f-=f.mean(1,keepdims=True)
    cs=np.column_stack((np.zeros(len(f)),np.cumsum(f**2,axis=1,dtype='f8')))
    lag=np.arange(48,283)
    ac=np.fft.irfft(abs(np.fft.rfft(f,2048))**2)[:,lag]
    r=ac/np.sqrt(np.maximum(1e-16,cs[:,960-lag]*(cs[:,-1:]-cs[:,lag])))
    peaks=(r>=np.roll(r,1,axis=1))&(r>=np.roll(r,-1,axis=1))
    peaks[:,[0,-1]]=False
    # Prefer the fundamental over an equally strong subharmonic.
    ok=peaks&(r>=r.max(1,keepdims=True)-.045)
    i=np.where(ok.any(1),ok.argmax(1),r.argmax(1)).clip(1,len(lag)-2)
    j=np.arange(len(i))
    l,c,h=r[j,i-1],r[j,i],r[j,i+1]
    delta=(.5*(h-l)/np.maximum(1e-7,2*c-l-h)).clip(-.5,.5)
    period=lag[i]+delta
    stable=ndimage.median_filter(np.log(period),3)
    level=10*np.log10(cs[:,-1]/960+1.e-12)
    strength=c.clip(.001,.999)
    harmonic_db=10*np.log10(strength/(1-strength))
    variation=ndimage.maximum_filter1d(stable,5)-ndimage.minimum_filter1d(stable,5)
    valid=(strength>.64)&(level>np.percentile(level,90)-24)&(variation<.13)
    gate=ndimage.gaussian_filter1d(ndimage.binary_erosion(valid,iterations=2).astype(float),1.2)*valid
    features=np.column_stack((harmonic_db,level,np.exp(stable),variation,
        ndimage.gaussian_filter1d(harmonic_db,4),level-ndimage.gaussian_filter1d(level,5)))
    return features,gate,stable

def components(w):
    f,g,p=analyse(w)
    samples=np.arange(len(w))
    centers=120*np.arange(len(f))
    phase=np.cumsum(1/np.exp(np.interp(samples,centers,p)))
    left=np.interp(phase-1,phase,samples)
    right=np.interp(phase+1,phase,samples)
    delta=(np.interp(left,samples,w)+np.interp(right,samples,w)-2*w)*.5
    sos=signal.butter(3,3600.,fs=24000,output='sos')
    delta=signal.sosfiltfilt(sos,delta)*np.interp(samples,centers,g)
    return f,g,delta

def design(f,p):
    x=((f-p['mean'])/p['std']).clip(-4,4)
    return np.column_stack((np.ones(len(x)),x,np.tanh(x@p['random'])))

@lru_cache(maxsize=1)
def parameters():
    with np.load(RELEASE/'periodicity.npz') as d:return dict(d)

def clean(w,strength=1.):
    if len(w)<1440:return w
    f,g,delta=components(w)
    p=parameters()
    gain=(design(f,p)@p['weight']).clip(0,.42)*strength
    gain=ndimage.gaussian_filter1d(gain,2.5)
    y=w+delta*np.interp(np.arange(len(w)),np.arange(len(f))*120,gain)
    return np.clip(y,-1.,1.).astype('f4')
