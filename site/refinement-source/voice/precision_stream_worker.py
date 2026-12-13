"""ARM64 worker for the original speaker-conditioned field and original BigVGAN."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import json
import os
import time
import numpy as np
from scipy import signal
from precision_student import MODEL
from precision_tiles import graph,decode

def field_mel(cond,prior,steps,network=None):
    if steps==0:
        return prior
    from flow_native import fixed
    if network is None:
        from precision_gpu import session
        network=session('field')
    data=fixed()
    pc=data['prompt_cond']
    plen=pc.shape[1]
    mu=np.concatenate((pc,cond[None]),axis=1)
    n=mu.shape[1]
    tau=.36
    z=data['noise'][:80*n].reshape(1,80,n).copy()
    z[:,:,:plen]=0
    z[:,:,plen:]=(1-tau)*z[:,:,plen:]+tau*prior.T[None]
    prompt=np.zeros_like(z)
    prompt[:,:,:plen]=data['prompt']
    pair=lambda x:np.concatenate((x,np.zeros_like(x)))
    feed=dict(cond=pair(mu),style=pair(data['style']),prompt=pair(prompt))
    ticks=[tau,1.] if steps==1 else [tau,.63,1.]
    for a,b in zip(ticks,ticks[1:]):
        feed.update(z=z,tm=np.full(2,a,'f4'))
        velocity=network.run(None,feed)[0]
        z=z+(b-a)*velocity
        z[:,:,:plen]=0
    return np.ascontiguousarray(z[0,:,plen:].T)

def register(mel,carrier,meal,network=None,tiled=False,bank=None,reference=None):
    from prompt_register import from_arrays
    clock=time.perf_counter()
    if tiled:
        from precision_tiles import multi_decode
        raw=multi_decode(mel,bank=bank)
    else:raw=decode(mel,network)
    voc_seconds=time.perf_counter()-clock
    w=signal.resample_poly(raw,160,147)[4800:4800+round(len(carrier)*1.5)]
    if len(w)!=round(len(carrier)*1.5) or not np.isfinite(w).all():raise ValueError('精修声码器长度有误')
    w=w*min(1.,.95/max(1.e-8,np.max(abs(w))))
    if reference is None:
        reference=HERE.parent/'reference-voice-originals/vo_na_004_0003.wav'
    result=from_arrays(w,carrier,reference,meal)
    profile=os.environ.get('WU_PRECISION_BENCH_PROFILE')
    if profile:
        with open(profile,'a',encoding='utf8') as output:
            output.write(json.dumps({'stage':'native_vocoder','seconds':voc_seconds,'frames':len(mel)})+'\n')
            output.write(json.dumps({'stage':'native_register','seconds':time.perf_counter()-clock-voc_seconds})+'\n')
    return result

def serve():
    from precision_continuity import settings,solve
    cfg=settings(sys.argv[1] if len(sys.argv)>1 else '')
    config=json.loads((MODEL/'voice.json').read_text('utf8'))
    from precision_tiles import tile_bank
    bank=tile_bank()
    primed=False
    for line in sys.stdin:
        try:
            msg=json.loads(line)
            if msg.get('prime') and not primed:
                for width,network in bank.items():
                    network.run(None,{'mel':np.full((1,80,width),-9.,'f4')})
                primed=True
            if 'folder' in msg:
                root=Path(msg['folder'])
                with np.load(root/'inputs.npz',allow_pickle=False) as d:
                    if 'mel' in d:mel=d['mel']
                    elif cfg:
                        from precision_gpu import session
                        field=None if cfg.get('trained') else session('field')
                        mel=solve(d['cond'],d.get('prior'),field,cfg)
                    else:
                        mel=field_mel(d['cond'],d['prior'],config['steps'])
                        if config.get('correct'):
                            from precision_student import correct_step
                            mel=correct_step(mel,d['prior'],d['cond'])
                    wave=register(mel,d['carrier'],msg['meal'],tiled=True)
                    if cfg is None and config.get('envelope'):
                        from precision_envelope import adjust
                        wave=adjust(wave,mel,config['envelope'])
                np.save(root/'wave.npy',wave,allow_pickle=False)
            status={'ok':True}
        except Exception as exc:status={'error':str(exc)}
        print(json.dumps(status),flush=True)

if __name__=='__main__':serve()
