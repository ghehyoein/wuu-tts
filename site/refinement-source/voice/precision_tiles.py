"""Use one persistent, fixed input shape for the original FP32 BigVGAN."""
import hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
WIDTH=160
HALO=12

@lru_cache(maxsize=1)
def graph():
    from precision_gpu import GRAPHS
    name,digest=GRAPHS['vocoder']
    path=ROOT.parent/'armfast'/name
    return load_graph(path,digest)

def load_graph(path,digest,frames=WIDTH,initializers=None):
    import onnxruntime as ort
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError('原声码器校验失败')
    opt=ort.SessionOptions()
    if initializers:
        for name,tensor in initializers:opt.add_initializer(name,tensor)
    opt.enable_mem_pattern=False
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=2
    if frames is not None:opt.add_free_dimension_override_by_name('frames',frames)
    opt.log_severity_level=3
    s=ort.InferenceSession(str(path),opt,providers=['DmlExecutionProvider'])
    if s.get_providers()[0]!='DmlExecutionProvider':
        raise RuntimeError('原声码器需要本机 DirectML')
    return s

def decode(mel,network=None):
    if network is None:network=graph()
    n=len(mel)
    output=np.empty(n*256,'f4')
    cursor=0
    while cursor<n:
        left=max(0,min(cursor-HALO,n-WIDTH))
        part=mel[left:left+WIDTH]
        if len(part)<WIDTH:
            part=np.pad(part,((0,WIDTH-len(part)),(0,0)),mode='edge')
        end=n if left+WIDTH>=n else left+WIDTH-HALO
        y=network.run(None,{'mel':np.ascontiguousarray(part.T[None],'f4')})[0].reshape(-1)
        start=(cursor-left)*256
        output[cursor*256:end*256]=y[start:start+(end-cursor)*256]
        cursor=end
    return np.clip(output,-1.,1.,out=output)

@lru_cache(maxsize=1)
def tile_bank():
    from precision_gpu import GRAPHS
    name,digest=GRAPHS['vocoder']
    path=ROOT.parent/'armfast'/name
    import sys,json
    if '--release-wave' in sys.argv:
        from repair_attention import RELEASE
        cfg=json.loads((RELEASE/'release.json').read_text('utf8'))
        if cfg.get('vocoder')=='mixed':
            path=RELEASE/'wave-mixed.onnx'
            digest=cfg['vocoder_sha256']
    return {w:load_graph(path,digest,w) for w in (128,288)}

def multi_decode(mel,blend=False,bank=None,costs=None):
    if bank is None:bank=tile_bank()
    n=len(mel)
    # Minimize padded computation at the ends, accounting for left/right context.
    # Each entry records the cheapest next tile that still covers at least one new frame.
    cost=np.zeros(n+1)
    plan={}
    for cursor in range(n-1,-1,-1):
        best=float('inf')
        for w in bank:
            left=max(0,min(cursor-HALO,n-w))
            end=n if left+w>=n else left+w-HALO
            if end<=cursor:continue
            value=(costs[w] if costs is not None else w+11)+cost[end]
            if value<best:
                best=value
                plan[cursor]=(w,left,end)
        cost[cursor]=best
    wave=np.empty(n*256,'f4')
    cursor=0
    overlap=None
    while cursor<n:
        w,left,end=plan[cursor]
        tile=mel[left:left+w]
        if len(tile)<w:tile=np.pad(tile,((0,w-len(tile)),(0,0)),mode='edge')
        y=bank[w].run(None,{'mel':np.ascontiguousarray(tile.T[None],'f4')})[0].ravel()
        wave[cursor*256:end*256]=y[(cursor-left)*256:(end-left)*256]
        if overlap is not None:
            width=min(len(overlap),(end-cursor)*256)
            ramp=.5-.5*np.cos(np.linspace(0,np.pi,width))
            edge=wave[cursor*256:cursor*256+width]
            edge[:]=overlap[:width]*(1-ramp)+edge*ramp
        tail=(end-left)*256
        overlap=y[tail:tail+512].copy() if blend and end<n else None
        cursor=end
    return wave.clip(-1,1,out=wave)

if __name__=='__main__':
    import json,sys,time
    sys.path.insert(0,str(ROOT))
    run=ROOT/'stream-fit/precision-student-v5'
    run.mkdir(exist_ok=True)
    start=time.perf_counter()
    graph()
    results={'setup':time.perf_counter()-start,'width':WIDTH,'halo':HALO,'clips':{}}
    for name in ('chair-00','rain-01'):
        folder=ROOT/'stream-fit/flow-round3'
        with np.load(folder/(name+'.solver.npz')) as f:
            mel=f['teacher']
        gold=np.load(folder/(name+'.bigvgan.npy')).reshape(-1).clip(-1,1)
        t=time.perf_counter()
        out=decode(mel)
        seconds=time.perf_counter()-t
        e=gold-out
        results['clips'][name]=dict(seconds=seconds,audio=len(out)/22050,
            snr_db=float(10*np.log10(np.sum(gold**2)/np.sum(e**2))),peak_error=float(abs(e).max()))
    print(results,flush=True)
    (run/'tile-test.json').write_text(json.dumps(results,indent=2),'utf8')
