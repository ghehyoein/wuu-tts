"""Shorten only the first pair of updates; keep the original late six-step update rule."""
from functools import lru_cache
import json,sys,time
from pathlib import Path
import numpy as np
from repair_attention import PREFIX,TICKS,pack_inputs,summary,RELEASE
from flow_native import fixed
from flow_correction import adjust
from six_early_update import features,design

HERE=Path(__file__).resolve().parent
RUN=HERE/'stream-fit/six-reference'
ASSETS=HERE/'stream-model/reference-steps'

def directory(asset=None):
    if (ASSETS/'release.json').is_file() and (asset is None or (ASSETS/asset).is_file()):
        return ASSETS
    return RUN

@lru_cache(maxsize=1)
def context_parameters():
    with np.load(RELEASE/'context.npz') as d:p=dict(d)
    p['basis']=p['basis'].astype('f4')
    return p

@lru_cache(maxsize=1)
def parameters():
    # Expand just the current update when adding the float32 speech offset.
    # Keeping the stored precision between steps saves about 123 MiB on ARM.
    return np.load(directory()/'mean-31.npy',mmap_mode=None if sys.platform=='emscripten' else 'r'),context_parameters()

@lru_cache(maxsize=1)
def net():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    if '--dml-reference' in sys.argv:
        opt.enable_mem_pattern=False
        opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opt.intra_op_num_threads=2
        opt.log_severity_level=3
        field=ort.InferenceSession(str(RELEASE/'speech-field.onnx'),opt,providers=['DmlExecutionProvider'])
        if field.get_providers()[0]!='DmlExecutionProvider':
            raise RuntimeError('DirectML 精修不可用')
        return field
    import os
    opt.intra_op_num_threads=int(os.environ.get('WUU_WEB_CPU_THREADS',8))
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(RELEASE/'speech-field.onnx'),opt,providers=['CPUExecutionProvider'])

@lru_cache(maxsize=1)
def compact_parameters():
    # Three adjacent positions share one key and value. Their multiplicity
    # contributes log(3) to the score before normalization against the speech.
    path=directory()/'mean-compact.npy'
    if path.is_file():
        return np.load(path),context_parameters()
    avg=np.load(directory()/'mean-31.npy',mmap_mode='r')
    return avg.reshape(6,13,2,2,8,135,3,64).mean(axis=-2,dtype=np.float32),context_parameters()

@lru_cache(maxsize=1)
def early_params():
    with np.load(directory()/'v1.npz') as d:return dict(d)

def train_first():
    from fit_continuity import split
    xs=[];ys=[]
    for name in split['train']:
        with np.load(HERE/'stream-fit/repair-student'/(name+'.npz')) as d:
            v=d['velocity']
            xs.append(features(d['cond'],d['noise'],v[0]))
            ys.append(v[1]-v[0])
    x=np.vstack(xs)
    p=dict(mu=x.mean(0),sd=x.std(0).clip(.03),
           random=np.random.default_rng(8181).normal(0,.044,(x.shape[1],448)).astype('f4'))
    a=design(x,p).astype('f8')
    p['weight']=np.linalg.solve(a.T@a+36*np.eye(a.shape[1]),a.T@np.vstack(ys)).astype('f4')
    np.savez(RUN/'v1.npz',**p)

class ReferenceVoice:
    def __init__(self,c,compact=False):
        self.avg,p=compact_parameters() if compact else parameters()
        scaled=((summary(c)-p['center'])/p['scale']).clip(-4,4)
        blend=(scaled@p['x'].T/len(scaled))@p['projection']
        self.offset=(blend@p['basis'].reshape(len(blend),-1)).reshape(p['basis'].shape[1:])
        n=425+len(c)
        self.noise=fixed()['noise'][:80*n].reshape(80,n)[:,425:].T.copy()
        state,prompt,style,cond=pack_inputs(c,self.noise)
        self.feed=dict(z=np.ascontiguousarray(state[:,:,PREFIX:]),prompt=np.ascontiguousarray(prompt[:,:,PREFIX:]),
                       style=style,cond=np.ascontiguousarray(cond[:,PREFIX:]),bias=np.full(1,np.log(3) if compact else 0,'f4'))

    def velocity(self,i,z,network=None):
        self.feed['z'][0,:,20:]=z.T
        bank=self.avg[i]
        bank=np.add(bank.reshape(13,2,2,8,9,-1,64),self.offset[i][...,None,:],dtype=np.float32).reshape(bank.shape)
        if network is None:network=net()
        return network.run(None,dict(self.feed,tm=np.full(2,TICKS[i]/40,'f4'),bank=bank))[0][0].T

def predict(c,skip=False,compact=False,network=None):
    voice=ReferenceVoice(c,compact)
    noise=voice.noise
    z=noise.copy()
    last=None
    for i,(a,b) in enumerate(zip(TICKS,TICKS[1:])):
        if i==1 and skip:
            p1=early_params()
            v=last+design(features(c,noise,last),p1)@p1['weight']
        else:
            v=voice.velocity(i,z,network)
        slope=v if last is None else v+max(0.,b-a-1)/(2*(a-TICKS[i-1]))*(v-last)
        z=z+(b-a)/40*slope
        last=v
    return adjust(z,c,6)

if __name__=='__main__':
    from fit_continuity import split
    compact='--compact' in sys.argv
    if not compact:train_first()
    report=[]
    for name in split['validation']:
        with np.load(HERE/'stream-fit/repair-student'/(name+'.npz')) as d:
            for mode in (('compact-six','compact-five') if compact else ('six','five')):
                begin=time.perf_counter()
                mel=predict(d['cond'],mode.endswith('five'),compact)
                row=dict(name=name,mode=mode,seconds=time.perf_counter()-begin,mae=float(abs(mel-d['mel']).mean()))
                np.save(RUN/f'{name}-{mode}.npy',mel)
                report.append(row)
                print(row,flush=True)
    (RUN/('compact-validation.json' if compact else 'steps-validation.json')).write_text(json.dumps(report,indent=2))
