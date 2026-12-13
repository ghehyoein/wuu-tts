"""A compact residual solver trained on aligned three/six and sixteen-evaluation mel trajectories."""
from functools import lru_cache
from pathlib import Path
import json
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'stream-fit/flow-round3'
GRIDS={3:[3,12,25],6:[1,1,2,4,10,22]}

def design(mel,cond,p):
    smooth=gaussian_filter1d(mel,1.7,axis=0)
    local=mel-smooth
    hh=(cond-p['mean_cond'])@p['proj_cond']
    x=np.column_stack((mel,local,smooth[:,::2],hh,np.broadcast_to(hh.mean(0)[::4],(len(hh),16)),
                       np.broadcast_to(mel.mean(0)[::4],(len(hh),20))))
    x=np.clip((x-p['mu'])/p['sd'],-6,6)
    return np.column_stack((x,np.tanh(x@p['random']),np.ones(len(x),'f4')))

@lru_cache(maxsize=2)
def parameters(steps):
    released=ROOT/'stream-model/flow'
    folder=released if (released/'manifest.json').is_file() else RUN
    if steps==4:
        folder=ROOT/'stream-fit/vocoder-round4'
    elif steps==3 and (ROOT/'stream-model/vocoder/correction-3.npz').exists():
        folder=ROOT/'stream-model/vocoder'
    with np.load(folder/f'correction-{steps}.npz') as f:return dict(f)

def adjust(mel,cond,steps):
    p=parameters(steps)
    return (mel+p['strength']*np.clip(design(mel,cond,p)@p['weights'],-p['bound'],p['bound'])).astype('f4')

def main():
    manifest=json.loads((RUN.parent/'voice-round2/fit.json').read_text('utf8'))
    names=manifest['train']+manifest['validation']
    train=manifest['train'];valid=manifest['validation']
    limit=time.monotonic()+1400
    while any(not (RUN/(n+'.six.npz')).is_file() or not (RUN/(n+'.solver.npz')).is_file() for n in names):
        if time.monotonic()>limit:raise TimeoutError('精修中间状态尚不齐全')
        time.sleep(3)
    rows={n:dict(np.load(RUN/(n+'.solver.npz'))) for n in names}
    C=np.vstack([rows[n]['cond'][::2].astype('f4') for n in train])
    mean=C.mean(0)
    vals,vec=np.linalg.eigh(np.cov((C-mean).T))
    proj=(vec[:,-64:]/np.sqrt(vals[-64:].clip(1e-7))).astype('f4')
    stats={}
    for steps in (3,6):
        coarse={n:(rows[n]['coarse'] if steps==3 else np.load(RUN/(n+'.six.npz'))['coarse']) for n in names}
        size=80+80+40+64+16+20
        p=dict(mean_cond=mean,proj_cond=proj,mu=np.zeros(size,'f4'),sd=np.full(size,100.,'f4'),
               random=np.random.default_rng(991).normal(0,.075,(size,192)).astype('f4'))
        features=np.vstack([design(coarse[n],rows[n]['cond'].astype('f4'),p)[:,:size]*100 for n in train])
        p.update(mu=features.mean(0),sd=features.std(0).clip(.04))
        X=np.vstack([design(coarse[n],rows[n]['cond'].astype('f4'),p) for n in train])
        target=np.vstack([rows[n]['teacher']-coarse[n] for n in train])
        p['bound']=np.float32(max(.35,np.percentile(abs(target),98)))
        p['weights']=np.linalg.solve(X.T@X+85*np.eye(X.shape[1]),X.T@target).astype('f4')
        losses={}
        for mix in (0.,.45,.8,1.):
            trials=[]
            for n in valid:
                a=coarse[n]
                y=a+mix*np.clip(design(a,rows[n]['cond'].astype('f4'),p)@p['weights'],-p['bound'],p['bound'])
                trials.append(float(abs(y-rows[n]['teacher']).mean()))
            losses[mix]=float(np.mean(trials))
        p['strength']=np.float32(min(losses,key=losses.get))
        np.savez(RUN/f'correction-{steps}.npz',**p)
        stats[steps]=dict(validation=losses,strength=float(p['strength']),
             trainable=int(p['weights'].size),train_segments=len(train))
        print(steps,stats[steps],flush=True)
    (RUN/'correction-fit.json').write_text(json.dumps(stats,indent=2),'utf8')

if __name__=='__main__':main()
