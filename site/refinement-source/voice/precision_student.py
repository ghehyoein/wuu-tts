"""Native-clock acoustic student. The full BigVGAN still produces the waveform."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import signal

HERE=Path(__file__).resolve().parent
DATA=HERE/'stream-fit'
RUN=DATA/'precision-student-v5'
MODEL=HERE/'stream-model/precision-student'

def features(carrier,controls,cond):
    # Input samples, gesture controls, and the native model's 0.2 s prompt padding
    # all refer to the same acoustic frame centre.
    n=len(cond)
    pos=(np.arange(n)+.5)*256/22050-.2
    centre=np.rint(pos*16000).astype(int)
    padded=np.pad(np.asarray(carrier).reshape(-1),(3200,16000))
    idx=centre[:,None]+3200+np.arange(-256,256)
    windows=padded[idx.clip(0,len(padded)-1)]*signal.windows.hann(512,sym=False).astype('f4')
    bins=np.log(np.maximum(np.abs(np.fft.rfft(windows,axis=1)),1.e-4))
    spectral=np.concatenate((bins[:,:72],bins[:,72:256].reshape(n,46,4).mean(2)),axis=1)
    gesture=np.asarray(controls).reshape(-1,27)
    at=np.clip(pos*50,0,len(gesture)-1)
    lo=at.astype(int)
    gest=gesture[lo]+(at-lo)[:,None]*(gesture[np.minimum(lo+1,len(gesture)-1)]-gesture[lo])
    from flow_native import fixed
    params=fixed()
    prefix=params['prompt'].shape[-1]
    noise=params['noise'][:80*(n+prefix)].reshape(80,n+prefix)[:,prefix:].T
    return np.ascontiguousarray(np.column_stack((cond,spectral,gest,noise)),dtype='f4')

@lru_cache(maxsize=1)
def student():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=3
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(MODEL/'mel.onnx'),opt,providers=['CPUExecutionProvider'])

def mel_prior(carrier,controls,cond):
    x=features(carrier,controls,cond)
    return student().run(None,{'features':x[None]})[0][0]

def correction_features(coarse,prior,cond,p):
    from scipy.ndimage import gaussian_filter1d
    smooth=gaussian_filter1d(coarse,2,axis=0)
    h=(cond-p['center'])@p['project']
    return np.column_stack((coarse,coarse-prior,coarse-smooth,smooth[:,::3],h,
        np.broadcast_to(h.mean(0)[::4],(len(h),len(h.mean(0)[::4])))))

def correction_design(x,p):
    x=((x-p['mean'])/p['sd']).clip(-5,5)
    return np.column_stack((x,np.tanh(x@p['random']),np.ones(len(x),'f4')))

@lru_cache(maxsize=1)
def correction_weights():
    with np.load(MODEL/'step.npz') as f:return dict(f)

def correct_step(coarse,prior,cond):
    p=correction_weights()
    x=correction_features(coarse,prior,cond,p)
    return coarse+p['mix']*np.clip(correction_design(x,p)@p['weight'],-p['bound'],p['bound'])

def condition_features(cond,p):
    from scipy.ndimage import gaussian_filter1d
    h=(cond-p['center'])@p['project']
    pos=np.arange(len(h))/max(1,len(h)-1)
    return np.column_stack((h,gaussian_filter1d(h,4,axis=0),gaussian_filter1d(h,19,axis=0),
        np.broadcast_to(h.mean(0),(len(h),h.shape[1])),np.full(len(h),len(h)/500),pos,pos**2)).astype('f4')

@lru_cache(maxsize=1)
def restored_weights():
    with np.load(MODEL/'condition.npz') as f:return dict(f)

def restore_condition(cond):
    p=restored_weights()
    a=correction_design(condition_features(cond,p),p)
    return cond+p['mix']*np.clip(a@p['weight'],-p['bound'],p['bound'])
