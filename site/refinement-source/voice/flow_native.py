"""Native teacher conditioning and shortened flow solver; no utterance lookup."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy import fft, signal
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
FILES=HERE/'stream-fit/flow-round3'
RELEASE=HERE/'stream-model/flow'

def asset(name):
    return (RELEASE if (RELEASE/'manifest.json').is_file() else FILES)/name

@lru_cache(maxsize=8)
def session(name):
    opt=ort.SessionOptions()
    import os
    opt.intra_op_num_threads=int(os.environ.get('WUU_WEB_CPU_THREADS',4))
    opt.inter_op_num_threads=1
    opt.log_severity_level=3
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(asset(name)),opt,providers=['CPUExecutionProvider'])

@lru_cache(maxsize=1)
def fixed():
    with np.load(asset('fixed.npz')) as data:return dict(data)

def encoded(src,context=3000,encoder=None,length_model=None):
    src=(np.floor(src*8388608).clip(-8388608,8388607)/8388608).astype('f4')
    padded=np.pad(src,(3200,max(3200,16000-len(src)-3200)))
    wave=signal.resample_poly(padded,441,320)
    x=signal.resample_poly(wave,320,441,window=('kaiser',5.0))
    valid=len(x)//320+1
    n=min(3000,max(int(np.ceil(len(x)/160))+10,context))
    if n%2:n+=1
    x=np.pad(x,(0,n*160-len(x)))
    blocks=np.lib.stride_tricks.sliding_window_view(np.pad(x,200,mode='reflect'),400)[::160][:-1]
    power=abs(fft.rfft(blocks*signal.windows.hann(400,sym=False).astype('f4')))**2
    mel=np.log10(np.maximum(power@fixed()['filters'],1e-10))
    mel=(np.maximum(mel,mel.max()-8)+4)/4
    if encoder is None:encoder=session('encoder-int8.onnx')
    h=encoder.run(None,{'mel':np.ascontiguousarray(mel.T[None],'f4')})[0][:,:valid]
    if length_model is None:length_model=session('length.onnx')
    return length_model.run(None,{'hidden':h,'length':np.array([len(wave)//256],dtype='i8')})[0][0]

def flow(cond,grid):
    from precision_gpu import session as gpu
    data=fixed()
    pc=data['prompt_cond']
    mu=np.concatenate((pc,cond[None]),axis=1)
    n=mu.shape[1];size=pc.shape[1]
    z=data['noise'][:80*n].copy().reshape(1,80,n)
    z[:,:,:size]=0
    prompt=np.zeros_like(z)
    prompt[:,:,:size]=data['prompt']
    pair=lambda v:np.concatenate((v,np.zeros_like(v)))
    feed=dict(cond=pair(mu),prompt=pair(prompt),style=pair(data['style']))
    ticks=(np.cumsum([0,*grid])/40).astype('f4')
    last=None
    for i,dt in enumerate(np.diff(ticks)):
        feed.update(z=z,tm=np.full(2,ticks[i],'f4'))
        field=gpu('field').run(None,feed)[0]
        velocity=field
        if last is not None:
            velocity=field+(max(0.,float(dt)-.025)/(2*(ticks[i]-ticks[i-1])))*(field-last)
        z=z+dt*velocity
        z[:,:,:size]=0
        last=field
    return z[0,:,size:].T.copy()

if __name__=='__main__':
    import json,time
    name='chair-00'
    src=np.load(HERE/f'stream-fit/{name}.npz')['carrier']
    data=np.load(FILES/(name+'.solver.npz'))
    true=data['cond'].astype('f4')
    rows=[]
    for ctx in (0,780,1500,3000):
        t=time.perf_counter()
        y=encoded(src,ctx)
        rows.append(dict(context=ctx,seconds=time.perf_counter()-t,shape=list(y.shape),
                         cond_error=float(abs(y-true).mean()),cond_sd=float(true.std())))
        print(rows[-1],flush=True)
    for grid in ([3,12,25],[1,2,6,12,19],[1,1,2,4,10,22],[1,1,1,3,7,12,15]):
        t=time.perf_counter()
        m=flow(true,grid)
        rows.append(dict(grid=grid,seconds=time.perf_counter()-t,
                    mel_error=float(abs(m-data['teacher']).mean()),replay_mae=float(abs(m-data['coarse']).mean())))
        print(rows[-1],flush=True)
    (FILES/'frontend-dev.json').write_text(json.dumps(rows,indent=2),'utf8')
