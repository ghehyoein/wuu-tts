"""Distill only the early update of the accepted six-step solver, for paired auditions."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE=Path(__file__).resolve().parent
RUN=HERE/'stream-fit/six-suffix'
PAIRS=HERE/'stream-fit/repair-student'

def features(cond,noise,v0):
    from flow_correction import parameters
    p=parameters(6)
    h=(cond-p['mean_cond'])@p['proj_cond']
    long=gaussian_filter1d(v0,9,axis=0)
    return np.column_stack((v0,noise,h,gaussian_filter1d(v0,2,axis=0),long[:,::2],
                            np.broadcast_to(v0.mean(0)[::2],(len(v0),40)),
                            np.broadcast_to(h.mean(0)[::2],(len(v0),32)))).astype('f4')

def design(x,p):
    x=((x-p['mu'])/p['sd']).clip(-7,7)
    return np.column_stack((x,np.tanh(x@p['random']),np.ones(len(x),'f4')))

def fit():
    split=json.loads((PAIRS/'bank-fit.json').read_text())
    assert not set(split['train'])&set(split['validation'])
    xs,ys=[],[]
    for name in split['train']:
        with np.load(PAIRS/(name+'.npz')) as d:
            v0=d['velocity'][0]
            xs.append(features(d['cond'],d['noise'],v0))
            ys.append(d['velocity'][2]-v0)
    x=np.vstack(xs)
    p=dict(mu=x.mean(0),sd=x.std(0).clip(.03),
           random=np.random.default_rng(51372).normal(0,.045,(x.shape[1],640)).astype('f4'))
    a=design(x,p).astype('f8')
    p['weights']=np.linalg.solve(a.T@a+20*np.eye(a.shape[1]),a.T@np.vstack(ys)).astype('f4')
    np.savez(RUN/'early-v2.npz',**p)

@lru_cache(maxsize=1)
def learned():
    with np.load(RUN/'early-v2.npz') as d:return dict(d)

def solve(cond,field):
    from precision_continuity import Trajectory
    from flow_correction import adjust
    tr=Trajectory(cond,field)
    noise=tr.state()
    tr.advance(0,1)
    v0=tr.last[0,:,tr.start:].T.copy()
    p=learned()
    v2=v0+design(features(cond,noise,v0),p)@p['weights']
    # In the six-step update, the coefficient of v1 cancels at t=4:
    # z4=z0+.025*v0+.025*v1+.05*(1.5*v2-.5*v1).
    tr.z[0,:,tr.start:]=(noise+.025*v0+.075*v2).T
    tr.last[0,:,tr.start:]=v2.T
    tr.previous_dt=.05
    for a,b in ((4,8),(8,18),(18,40)):
        tr.advance(a,b)
    return adjust(tr.state(),cond,6)

def check():
    from fit_continuity import session,split
    from build_six_suffix import DEST
    import time
    field=session(DEST,threads=8)
    report=[]
    for name in split['validation']:
        with np.load(PAIRS/(name+'.npz')) as d:
            t=time.perf_counter()
            mel=solve(d['cond'],field)
            report.append(dict(name=name,seconds=time.perf_counter()-t,mae=float(abs(mel-d['mel']).mean()),
                               max_error=float(abs(mel-d['mel']).max())))
    (RUN/'early-validation.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    fit()
    check()
