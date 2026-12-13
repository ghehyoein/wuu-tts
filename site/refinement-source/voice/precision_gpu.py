"""Windows DirectML worker for the two FP32 graphs of the installed precision model."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
GRAPHS={'vocoder':('vocdyn.onnx','703a13424035e59ba2325cc523590b27a74ce8312ede98be0668641f11b2ac4b'),
        'field':('field.onnx','d06cdbe5abd972c16f6490016988f3a636d393b6850ad22296012f1f9bd4f563')}
sessions={}
verified=set()

def session(kind):
    if kind in sessions:
        return sessions[kind]
    name,digest=GRAPHS[kind]
    path=HERE.parent/'armfast'/name
    if kind not in verified:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('精修图哈希不符')
        verified.add(kind)
    opt=ort.SessionOptions()
    opt.enable_mem_pattern=False
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=2
    opt.log_severity_level=3
    sess=ort.InferenceSession(str(path),opt,providers=['DmlExecutionProvider'])
    if sess.get_providers()[0]!='DmlExecutionProvider':
        raise RuntimeError('DirectML 未就绪')
    sessions[kind]=sess
    return sess

def run(job):
    if job['kind']=='prepare':
        session('field')
        if job.get('include_vocoder',True):session('vocoder')
        return
    with np.load(job['input'],allow_pickle=False) as f:
        data=dict(f)
    if job['kind']=='vocoder':
        mel=data['mel']
        out=session('vocoder').run(None,{'mel':mel})[0]
        np.clip(out,-1.,1.,out=out)
    else:
        z=data.pop('z')
        times=data.pop('times')
        deltas=data.pop('deltas')
        plen=int(data.pop('plen').item())
        sess=session('field')
        last=None
        for i,(t,dt) in enumerate(zip(times,deltas)):
            data.update(z=z,tm=np.full(2,t,dtype='f4'))
            field=sess.run(None,data)[0]
            velocity=field
            if job.get('extrapolate') and last is not None:
                # Approximate the sum of the underlying 1/40 Euler increments.
                velocity=field+max(0.,float(dt)-1/40)/(2*float(deltas[i-1]))*(field-last)
            z=z+dt*velocity
            z[:,:,:plen]=0
            last=field
        out=z
    if not np.isfinite(out).all():
        raise ValueError('GPU 输出无效')
    np.save(job['output'],out,allow_pickle=False)

if __name__=='__main__':
    for line in sys.stdin:
        try:
            start=time.perf_counter()
            run(json.loads(line))
            reply=dict(ok=True,elapsed=time.perf_counter()-start)
        except Exception as exc:
            reply=dict(ok=False,error=str(exc))
        print(json.dumps(reply,ensure_ascii=True),flush=True)
