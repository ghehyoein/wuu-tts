"""Browser adapters for the released reader. All tensors and audio stay on device."""
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import wave
import numpy as np
from scipy import signal
from scipy.io import wavfile
from js import Object
from pyodide.ffi import to_js
import device_dsp

ROOT = Path(__file__).resolve().parent
SESSIONS = {}
DTYPES = {'float32':'<f4','float64':'<f8','int64':'<i8','int32':'<i4','uint8':'u1','bool':'?'}

class Session:
    def __init__(self, name, descriptor):
        self.name = name
        self.inputs = [SimpleNamespace(**item) for item in descriptor['inputs']]
    def get_inputs(self):
        return self.inputs
    def run(self, outputs, feeds):
        values = {}
        for name, value in feeds.items():
            arr = np.asarray(value)
            values[name] = dict(type=arr.dtype.name,dims=list(arr.shape),data=arr.tobytes(order='C'))
        packet = to_js(values,dict_converter=Object.fromEntries)
        out = device_dsp.runGraph(self.name, packet, to_js(outputs)).to_py()
        return [np.frombuffer(t['data'], dtype=DTYPES[t['type']]).reshape(t['dims']) for t in out]

def prepare(index):
    for name, graph in index.items():
        SESSIONS[name] = Session(name,graph)
    # The original desktop front end imports ORT and soundfile for additional
    # desktop tools. Its active models here are the browser ORT sessions.
    ort = ModuleType('onnxruntime')
    ort.InferenceSession = Session
    sys.modules['onnxruntime'] = ort
    sys.path.insert(0,'/reader/speech')
    import shengzhou as s
    manager = s.vox.LOCAL_MODEL_MANAGER
    manager.require_session=lambda name,device='cpu':(SESSIONS[name],'cpu')
    manager.model_version_key=lambda name:'browser-reference-five/'+name
    from precision_stream import select_mode
    select_mode('precision-reference')
    from reference_steps import parameters,early_params
    from reader_onset import limits
    from flow_native import fixed
    parameters(); early_params(); fixed(); limits()
    s.default_pose_bank()
    global speaker, register_hz
    with np.load(ROOT/'stream-model/vocoder/carrier-speaker.npz') as data:
        speaker=data['speaker']
    register_hz=float((ROOT/'reference-register-hz.txt').read_text())

def groups(plan_json):
    from stream_server import group_plan
    from precision_stream import speech_groups
    from wu_tts.articulatory_voice import prepare as gestures
    output=[]
    for plan in speech_groups(group_plan(json.loads(plan_json))):
        for item in plan:
            phone=item.get('ipa','')
            if len(phone)==2 and phone[0] in 'ŋmnɲȵ' and phone[1] in '̩̍':
                item.update(synthesis_ipa=phone[0].replace('ȵ','ɲ'))
        output.append(dict(plan=plan,cooked=gestures(plan)))
    return json.dumps(output,ensure_ascii=False)

def pitch(x,rate):
    b=io.BytesIO()
    pcm=np.floor(x*8388608).clip(-8388608,8388607).astype('<i4')
    with wave.open(b,'wb') as f:
        f.setparams((1,3,rate,0,'NONE',''))
        f.writeframes(pcm.view('u1').reshape(-1,4)[:,:3].copy().tobytes())
    info=device_dsp.inspectPitch(to_js(b.getvalue())).to_py()
    hz=np.asarray(info['hz'])
    t=info['first']+np.arange(len(hz))*info['step']
    return info['id'],t,hz,pcm.astype('f8')/8388608

def decode(src, params, meal):
    from register_curve import target
    from precision_tiles import multi_decode
    raw=multi_decode(params['mel'],bank={128:SESSIONS['vocoder'],288:SESSIONS['vocoder']})
    n=round(len(src)*1.5)
    w=signal.resample_poly(raw,160,147)[4800:4800+n]
    if len(w)!=n or not np.isfinite(w).all():raise ValueError('Invalid waveform')
    w=w*min(1.,.95/max(1.e-8,np.max(abs(w))))
    try:
        ident,t,hz,original=pitch(w,24000)
        _,tg,hg,_=pitch(src,16000)
        v=hz>0
        if v.sum()<3 or sum(hg>0)<3:
            samples=original.copy()
        else:
            updated=target(t,hz,tg,hg,register_hz,meal)
            res=device_dsp.resynth(ident,to_js(t[v]),to_js(updated[v]))
            rate,pcm=wavfile.read(io.BytesIO(res.to_py()))
            if rate!=24000 or abs(len(pcm)-n)>1:raise ValueError('Invalid Praat output')
            samples=np.pad(pcm.astype('f8')/2147483648,(0,max(0,n-len(pcm))))[:n]
        samples*=min(.95/max(1e-8,max(abs(samples))),np.sqrt(np.mean(original**2)/max(1e-12,np.mean(samples**2))))
        return samples.astype('f4')
    finally:
        device_dsp.clearPraat()

def render(plan_json,opening):
    from stream_frontend import carrier
    from reference_steps import predict
    from flow_native import encoded
    from precision_stream import decode_waveform,finish_waveform
    trace=json.loads(Path('/tmp/timeline.json').read_text())
    trace['original_IPA_plan']=json.loads(plan_json)
    x,_=carrier(trace,speaker)
    windows=[]
    for left in range(0,len(x),16*16000):
        right=min(len(x),left+16*16000)
        a,b=max(0,left-3840),min(len(x),right+3840)
        src=x[a:b]
        cond=encoded(src,3000,SESSIONS['encoder'],SESSIONS['length'])
        mel=predict(cond,skip=True,network=SESSIONS['field'])
        windows.append((a,b,left,right,src,{'mel':mel}))
    pcm=finish_waveform(decode_waveform((trace,len(x),windows),decode),opening=opening)
    Path('/tmp/phrase.pcm').write_bytes(np.frombuffer(pcm,'u1').reshape(-1,3)[:,1:].copy().tobytes())
