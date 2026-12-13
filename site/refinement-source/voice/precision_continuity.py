"""Resume the original speaker-conditioned flow from a predicted intermediate state."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from flow_native import fixed

HERE=Path(__file__).resolve().parent
RUN=HERE/'stream-fit/continuity'
MODEL=HERE/'stream-model/precision-student'
TEACHER=(0,1,2,3,4,5,6,7,8,10,13,17,21,25,30,35,40)

def profile(name):
    solver=name.removeprefix('short')
    if solver in ('bank6','jump2','jump3','jump4','detailjump3','detailjump4','late3','fidelity4','single4','hybrid4'):
        return dict(method=solver,trained=True,needs_prior=False,quantized=False,
                    context=780 if name.startswith('short') else 3000)
    method=name.removesuffix('-full').removesuffix('-q')
    stride=4 if method.endswith('short') else 1
    method=method.removesuffix('short')
    grids={'five':(0,1,2,5,15,40),'six':(0,1,2,4,8,18,40),'eight':(0,1,2,3,5,9,16,26,40),'sixteen':TEACHER,
           'resume1':(17,40),'resume2':(17,27,40),'resume3':(17,24,31,40),'one2':(17,27,40)}
    return dict(method=method,grid=grids[method],stride=stride,context=3000 if name.endswith('-full') else 780,
                quantized='-q' in name,needs_prior=method not in ('five','six','eight','sixteen'))

@lru_cache(maxsize=2)
def settings(trial=''):
    if trial=='legacy':return None
    release=MODEL/'continuity-release.json'
    name=trial or (json.loads(release.read_text('utf8'))['selected'] if release.is_file() else '')
    return profile(name) if name else None

@lru_cache(maxsize=1)
def kept_clauses():
    import os
    if os.environ.get('WU_TTS_AUDITION_PROFILE'):
        return os.environ.get('WU_TTS_KEEP_CLAUSES')=='1'
    release=MODEL/'continuity-release.json'
    return release.is_file() and json.loads(release.read_text('utf8')).get('keep_clauses',False)

def arm_threads(trial):
    import os
    if trial:return int(os.environ.get('WU_TTS_ARM_FAST','0'))
    release=MODEL/'continuity-release.json'
    return int(json.loads(release.read_text('utf8')).get('arm_fast_threads',0)) if release.is_file() else 0

def solve(c,prior,field,cfg):
    if cfg.get('trained'):
        from repair_student import predict,restore
        return predict(restore(c) if cfg['context']==780 else c,cfg['method'])
    if cfg['needs_prior']:return resumed(c,prior,field,cfg['grid'],cfg['method']!='one2')
    tr=Trajectory(c,field,cfg['stride'])
    for a,b in zip(cfg['grid'],cfg['grid'][1:]):tr.advance(a,b)
    out=tr.state()
    if cfg['method']=='six':
        from flow_correction import adjust
        out=adjust(out,c,6)
    return out

class Trajectory:
    def __init__(self,cond,field,stride=1):
        p=fixed()
        count=p['prompt'].shape[-1]
        # Preserve the tested noise for every speech frame, even when compacting the fixed reference.
        noise=p['noise'][:80*(count+len(cond))].reshape(1,80,-1)[:,:,count:]
        indices=np.arange(0,count,stride)
        mu=np.concatenate((p['prompt_cond'][:,indices],cond[None]),axis=1)
        self.start=len(indices)
        self.z=np.zeros((1,80,mu.shape[1]),'f4')
        self.z[:,:,self.start:]=noise
        prompt=np.zeros_like(self.z)
        prompt[:,:,:self.start]=p['prompt'][:,:,indices]
        def pair(x):return np.concatenate((x,np.zeros_like(x)))
        self.feed={'cond':pair(mu),'style':pair(p['style']),'prompt':pair(prompt)}
        self.field=field
        self.last=None
        self.previous_dt=0

    def state(self):
        return self.z[0,:,self.start:].T.copy()

    def advance(self,t,end,extrapolation=1.):
        dt=(end-t)/40
        velocity=self.field.run(None,{**self.feed,'z':self.z,'tm':np.full(2,t/40,'f4')})[0]
        update=velocity
        if self.last is not None:
            weight=extrapolation*max(0.,dt-.025)/(2*self.previous_dt)
            update=velocity+weight*(velocity-self.last)
        self.z+=dt*update
        self.z[:,:,:self.start]=0
        self.previous_dt,self.last=dt,velocity

def predictor_features(a,b,noise,prior,cond,p):
    h=(cond-p['center'])@p['project']
    return np.column_stack((a,b,a-b,prior,noise,gaussian_filter1d(a,2,axis=0)[:,::2],
        gaussian_filter1d(b,2,axis=0)[:,::2],gaussian_filter1d(prior,2,axis=0)[:,::2],h,
        np.broadcast_to(h.mean(0)[::2],(len(h),len(h.mean(0)[::2]))))).astype('f4')

@lru_cache(maxsize=2)
def parameters(use_second):
    name='continuity.npz' if use_second else 'continuity-one.npz'
    with np.load(MODEL/name) as d:return dict(d)

def resumed(cond,prior,field,grid,use_second=True):
    from precision_student import correction_design
    p=parameters(use_second)
    tr=Trajectory(cond,field)
    noise=tr.state()
    tr.advance(0,1)
    a=(tr.state()-noise)*40
    if use_second:
        first=tr.state()
        tr.advance(1,2)
        b=(tr.state()-first)*40
    else:b=a
    x=predictor_features(a,b,noise,prior,cond,p)
    state=noise+correction_design(x,p)@p['weights']
    tr.z[0,:,tr.start:]=state.T
    tr.last=None
    for left,right in zip(grid,grid[1:]):tr.advance(left,right)
    return tr.state()
