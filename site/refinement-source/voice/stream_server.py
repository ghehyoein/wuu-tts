"""Loopback-only, offline HTML reader. No input text or audio is logged or retained."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import secrets
import sys
import tempfile
import threading

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
PAGE=HERE.parents[1]/'outputs/VoxFigura音色/嵊州话朗读工作台.html'
BUSY=threading.Lock()
precision_timer=None
FLOW_STUDENTS={'flow-fast','flow-guide','flow-one'}
ENCODE_IN_PARALLEL=FLOW_STUDENTS|{'micro-fast','micro-one'}
CONTENT_FEATURES=ENCODE_IN_PARALLEL|{'micro-lite'}
PIPELINED_NATIVE={'micro-three':3,'micro-four':4}
NATIVE_PITCH_WORKER={'flow-guide','flow-one','micro-guided','micro-one'}|PIPELINED_NATIVE.keys()
PRECISION_WORKER={'precision','flow-hq','micro-six'}
OVERLAP_ARTICULATION={'flow-fast','micro-fast','micro-six','micro-guided','micro-one','micro-lite'}
ACCELERATED={'precision-student','precision-fast-v5','precision-trained','precision-faithful','precision-reference'}
READERS=(CONTENT_FEATURES|NATIVE_PITCH_WORKER|PRECISION_WORKER|{'student','student-v1'}|ACCELERATED)-{'micro-four'}

def preload_frontend():
    import shengzhou as s
    from wu_tts.articulatory_voice import _compiled_wasm
    from wu_tts.reading_inference import get_inference
    for name in ('IPA2Tract-Lite','Tract2Vox-Lite','SwiftF0'):
        s.vox.LOCAL_MODEL_MANAGER.require_session(name)
    s.vox._get_ptb_neural_module()
    s.default_pose_bank()
    path=HERE/'direct-timeline.wasm';st=path.stat()
    _compiled_wasm(path.resolve(),st.st_mtime_ns,st.st_size)
    get_inference('嵊縣')
    ref=HERE.parent/'reference-voice-originals/vo_na_004_0003.wav'
    st=ref.stat()
    s.reference_embedding(ref,st.st_size,st.st_mtime_ns)
    return st

def prepare_precision_reader(server):
    try:
        from quick_reference import start,request
        if server.prepare_student:
            from precision_stream import start as start_student
            start_student()
        elif not server.prepare_small:
            if server.student_ready and 'precision_stream' in sys.modules:
                sys.modules['precision_stream'].close()
                server.student_ready=False
            start(swift=True)
        st=preload_frontend()
        if server.prepare_student:
            from precision_stream import preload
            preload()
            server.student_ready=True
        elif server.prepare_small:
            from stream_acoustics import parameters,comb_table
            from stream_content import backend
            from micro_vocoder import network
            from micro_front import weights,voice_parameters
            parameters();comb_table();backend();network();weights()
            voice_parameters(st.st_size,st.st_mtime_ns)
        else:
            request(dict(swift=True,prepare_precision=True,prime_encoder=not BUSY.locked()))
        server.weights='ready'
    except Exception as exc:
        print('后台模型准备失败，将在朗读时加载。',exc,file=sys.stderr,flush=True)
        # Normal synthesis can load the same graphs individually on demand.
        server.weights='on-demand'
    finally:
        server.weights_loaded.set()
        schedule_precision_cleanup(server)

def start_weight_loading(server,original=False):
    with server.weights_guard:
        if original and server.student_ready and server.weights=='ready' and not BUSY.locked():
            server.prepare_student=False
            server.weights='cold'
        if server.weights!='cold' or BUSY.locked():return
        server.weights='loading'
        server.weights_loaded.clear()
        threading.Thread(target=prepare_precision_reader,args=(server,),daemon=True).start()

def idle_precision(server):
    if BUSY.acquire(False):
        try:
            with server.weights_guard:
                if server.weights=='loading':
                    schedule_precision_cleanup(server)
                    return
                from quick_reference import close
                close()
                from flow_guide import close as close_guide
                close_guide()
                if 'precision_stream' in sys.modules:
                    sys.modules['precision_stream'].close()
                server.weights='cold'
                server.student_ready=False
        finally:
            BUSY.release()
    else:
        schedule_precision_cleanup(server)

def schedule_precision_cleanup(server):
    global precision_timer
    if precision_timer:precision_timer.cancel()
    precision_timer=threading.Timer(300,idle_precision,args=(server,))
    precision_timer.daemon=True
    precision_timer.start()

def read_groups(mode,text,choices):
    import shengzhou as s
    plan=s.studio.explicit(text) if mode=='ipa' else s.studio.text_plan(text,choices)
    return group_plan(plan)

def group_plan(plan):
    import shengzhou as s
    groups=[]
    for group in s.breath_groups(plan):
        count=0
        start=0
        for i,unit in enumerate(group):
            if unit['kind']=='syllable':
                count+=1
            if count>=48 or (count>=30 and unit['kind']=='pause'):
                groups.append(group[start:i+1])
                start=i+1
                count=0
        if start<len(group):
            if count or not groups:groups.append(group[start:])
            else:groups[-1].extend(group[start:])
    return groups

def prepare_articulation(plan,lite=False):
    from stream_frontend import trace_for,carrier
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        trace=trace_for(plan,Path(tmp))
        voice=None
        if lite:
            from micro_front import voice_parameters
            st=(HERE.parent/'reference-voice-originals/vo_na_004_0003.wav').stat()
            voice=voice_parameters(st.st_size,st.st_mtime_ns)
        x,m27=carrier(trace,voice)
    return trace,x,m27

def synthesize(plan,engine,model_path=None,prepared=None,current_key=None,next_source=None):
    import numpy as np
    import soundfile as sf
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        cond=None
        if engine in PIPELINED_NATIVE:
            native=prepared if prepared is not None else prepare_native(plan)
            prepared,cond=native[:3],native[3]
        trace,x,m27=prepared if prepared is not None else prepare_articulation(plan,engine=='micro-lite')
        if engine=='micro-guided' or engine in PIPELINED_NATIVE:
            from micro_vocoder import guided_wave
            wave=guided_wave(x,trace,condition=cond,steps=PIPELINED_NATIVE.get(engine,6))
        elif engine in PRECISION_WORKER:
            from local_reference_decoder import render
            path=Path(tmp)/'voice.wav'
            render(x,path,prompted=True,trace=trace,multi=True,swift=True,apprentice=engine!='precision',
                   small_vocoder=engine=='micro-six',current_key=current_key,next_source=next_source)
            wave,sr=sf.read(path,dtype='float32')
            if sr!=24000:raise ValueError('精修采样率不符')
        else:
            from stream_acoustics import features,condition,predict,decode,parameters
            from stream_calibration import correct,register
            pending=None
            if engine in ENCODE_IN_PARALLEL:
                from flow_student import begin_condition
                pending=begin_condition(x,engine in ('flow-guide','flow-one'))
            features_in,count=features(x,m27,trace)
            if engine=='student-v1':
                model_path=HERE/'stream-model/student-round1.npz'
            model=parameters(model_path)
            hidden=None
            if engine in CONTENT_FEATURES:
                from stream_content import content
                hidden=content(x,len(features_in))
            acoustic=register(predict(condition(features_in,model,carrier=x,hidden=hidden),model),features_in,model)
            if engine in FLOW_STUDENTS:
                from flow_student import enhance
                acoustic=enhance(acoustic,features_in,x,guided=engine!='flow-fast',hidden=hidden,pending=pending,one=engine=='flow-one')
            if engine=='micro-lite':
                from micro_front import infer
                from micro_vocoder import decode as decode_small
                wave=decode_small(infer(acoustic,features_in,hidden,model),count)
            elif engine=='micro-one':
                from micro_vocoder import one_wave
                wave=one_wave(acoustic,features_in,x,trace,pending)
            elif engine=='micro-fast':
                from micro_vocoder import fast_wave
                wave=fast_wave(acoustic,features_in,x,pending,count)
            else:
                wave=correct(decode(acoustic,count),acoustic,model)
            # The student predicts acoustics frame by frame. Keep the gesture
            # at a syllabic nasal boundary when projecting them back to waveform.
            from nasal_nuclei import apply
            if engine!='micro-one':wave=.5*wave+.5*apply(wave,24000,trace)
        values=np.clip(np.floor(wave*8388608),-8388608,8388607).astype('<i4')
        return values.view(np.uint8).reshape(-1,4)[:,:3].copy().tobytes()

def prepare_native(plan):
    from flow_native import encoded
    trace,x,m=prepare_articulation(plan,True)
    cond=encoded(x,780) if len(x)<=int(19.6*16000) else None
    return trace,x,m,cond

def render_groups(groups,engine,model_path,overlap):
    if engine in ACCELERATED:
        from precision_stream import phrases,select_mode
        select_mode(engine)
        yield from phrases(groups)
        return
    if engine in ('precision','flow-hq') and len(groups)>1 and overlap:
        from concurrent.futures import ThreadPoolExecutor
        import soundfile as sf
        from quick_reference import discard_condition
        def prepare_next(plan,path):
            ready=prepare_articulation(plan)
            stage=path.with_suffix('.part')
            sf.write(stage,ready[1],16000,format='WAV',subtype='PCM_24')
            stage.replace(path)
            return ready
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, ThreadPoolExecutor(max_workers=1) as pool:
            paths=[Path(tmp)/f'{i}.wav' for i in range(len(groups))]
            pending=pool.submit(prepare_articulation,groups[0])
            try:
                for i,group in enumerate(groups):
                    current=pending.result()
                    next_source=None
                    if i+1<len(groups):
                        pending=pool.submit(prepare_next,groups[i+1],paths[i+1])
                        next_source=paths[i+1].relative_to(HERE).as_posix()
                    yield synthesize(group,engine,model_path,current,paths[i].relative_to(HERE).as_posix(),next_source)
            finally:
                discard_condition()
        return
    if engine in PIPELINED_NATIVE and len(groups)>1 and overlap:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='next-phrase') as pool:
            pending=pool.submit(prepare_native,groups[0])
            for i,group in enumerate(groups):
                current=pending.result()
                if i+1<len(groups):pending=pool.submit(prepare_native,groups[i+1])
                yield synthesize(group,engine,model_path,current)
        return
    if not overlap or engine not in OVERLAP_ARTICULATION or len(groups)<3:
        for group in groups:yield synthesize(group,engine,model_path)
        return
    # Send the first audio immediately. Only one future phrase can use the
    # articulatory frontend, while the current phrase is in the acoustic model.
    from concurrent.futures import ThreadPoolExecutor
    yield synthesize(groups[0],engine,model_path)
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='articulation') as pool:
        next_plan=pool.submit(prepare_articulation,groups[1],engine=='micro-lite')
        for i in range(1,len(groups)):
            ready=next_plan.result()
            if i+1<len(groups):
                next_plan=pool.submit(prepare_articulation,groups[i+1],engine=='micro-lite')
            yield synthesize(groups[i],engine,model_path,ready)

class Reader(BaseHTTPRequestHandler):
    def log_message(self,*args):pass

    def send_data(self,status,body,ctype):
        self.send_response(status)
        self.send_header('Content-Type',ctype)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        if ctype.startswith('text/html'):
            self.send_header('Set-Cookie',f'localreader={self.server.token}; Path=/; SameSite=Strict; HttpOnly')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        return self.headers.get('Host')==self.server.hostport

    def do_GET(self):
        if not self.allowed():
            self.send_data(403,b'Invalid host','text/plain')
        elif self.path in ('/','/index.html'):
            self.send_data(200,PAGE.read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/health':
            stream=sys.modules.get('precision_stream')
            self.send_data(200,json.dumps(dict(app='shengzhou-precision-reader',version=9,weights=self.server.weights,
                           busy=BUSY.locked(),field=getattr(stream,'loaded_field',None),
                           processor_benchmark=getattr(stream,'processor_benchmark',None))).encode(),'application/json')
        else:
            self.send_data(404,b'Not found','text/plain')

    def do_POST(self):
        if (not self.allowed() or self.path not in ('/speak','/prepare-native','/prepare-precision','/prepare-student','/prepare-fast-v5','/prepare-trained','/prepare-faithful','/prepare-reference') or self.headers.get('Origin')!='http://'+self.server.hostport
                or ('localreader='+self.server.token) not in self.headers.get('Cookie','').split('; ')):
            self.send_data(403,b'Local reader only','text/plain');return
        if self.path=='/prepare-precision':
            if self.headers.get('Content-Length','0')!='0':
                self.send_data(400,b'No input expected','text/plain');return
            start_weight_loading(self.server,original=True)
            if self.server.weights=='ready':
                schedule_precision_cleanup(self.server)
            self.send_data(200,b'{}','application/json')
            return
        if self.path in ('/prepare-native','/prepare-student','/prepare-fast-v5','/prepare-trained','/prepare-faithful','/prepare-reference'):
            if self.headers.get('Content-Length','0')!='0':
                self.send_data(400,b'No input expected','text/plain');return
            if not BUSY.acquire(False):
                self.send_data(409,b'Reader busy','text/plain');return
            try:
                if self.server.weights=='loading':self.server.weights_loaded.wait()
                if self.path!='/prepare-native':
                    from quick_reference import close
                    from precision_stream import preload,start,select_mode
                    mode={'/prepare-fast-v5':'precision-fast-v5','/prepare-trained':'precision-trained',
                          '/prepare-reference':'precision-reference','/prepare-faithful':'precision-faithful','/prepare-student':'precision-student'}[self.path]
                    if select_mode(mode):self.server.student_ready=False
                    if not self.server.student_ready:
                        close()
                        start()
                        preload_frontend()
                        preload()
                        self.server.student_ready=True
                    self.server.weights='ready'
                    self.send_data(200,b'{"ready":true}','application/json')
                    return
                from flow_guide import start,ready
                from flow_native import session,fixed
                start()
                session('encoder-int8.onnx');session('length.onnx');fixed()
                ready()
                self.send_data(200,b'{"ready":true}','application/json')
            except (ValueError,RuntimeError,OSError):
                self.send_data(503,b'Weights not ready','text/plain')
            finally:
                schedule_precision_cleanup(self.server)
                BUSY.release()
            return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=120000:raise ValueError
            job=json.loads(self.rfile.read(n))
            mode=job['mode'];engine=job['engine'];text=job['text'];choices=job.get('choices',{})
            if (mode not in ('text','ipa') or engine not in self.server.readers or not isinstance(text,str)
                    or not 0<len(text.strip())<=5000 or not isinstance(choices,dict)
                    or any(not isinstance(k,str) or not isinstance(v,str) for k,v in choices.items())):
                raise ValueError
        except (ValueError,KeyError,TypeError):
            self.send_data(400,'请输入 1 到 5000 个字符。'.encode(),'text/plain; charset=utf-8');return
        if not BUSY.acquire(False):
            self.send_data(409,'上一条朗读正在处理，请稍后再试。'.encode(),'text/plain; charset=utf-8');return
        try:
            self.send_response(200)
            self.send_header('Content-Type','application/x-ndjson; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            with self.server.weights_guard:
                preparing=self.server.weights=='loading'
            if preparing:self.server.weights_loaded.wait()
            if engine in ('precision','flow-hq'):
                if self.server.student_ready:
                    from precision_stream import close
                    close()
                    self.server.student_ready=False
                    self.server.weights='cold'
                from quick_reference import start
                start(swift=True)
            if engine in PIPELINED_NATIVE:
                from flow_guide import start
                start()
            if engine=='micro-six':
                from quick_reference import start
                start(swift=True,small_vocoder=True)
            import shengzhou
            from chunked_synthesis import get_synthesis_cache_stats
            try:
                before=get_synthesis_cache_stats()
                groups=read_groups(mode,text,choices)
                if engine in ENCODE_IN_PARALLEL:
                    from flow_student import prepare_sessions
                    prepare_sessions(engine in ('flow-guide','flow-one'))
                if engine in NATIVE_PITCH_WORKER:
                    from flow_guide import start
                    start()
                for pcm in render_groups(groups,engine,self.server.model_path,self.server.overlap):
                    self.emit(dict(pcm=base64.b64encode(pcm).decode('ascii'),samples=len(pcm)//3))
                done=dict(done=True,cache_before=before,cache_after=get_synthesis_cache_stats())
                if engine in ACCELERATED:
                    from precision_stream import backend_name
                    done['backend']=backend_name()
                    self.server.student_ready=True
                self.emit(done)
            except shengzhou.studio.ReadingRequired as exc:
                self.emit(dict(reading=exc.args[0]))
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                pass
            except Exception as exc:
                self.emit(dict(error=str(exc)[:400]))
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
            pass
        finally:
            if engine in PRECISION_WORKER or engine in NATIVE_PITCH_WORKER or engine in ACCELERATED:
                schedule_precision_cleanup(self.server)
            BUSY.release()

    def emit(self,record):
        self.wfile.write(json.dumps(record,ensure_ascii=True,separators=(',',':')).encode()+b'\n')
        self.wfile.flush()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=18746)
    parser.add_argument('--model',type=Path,help='Local acoustic checkpoint for comparisons')
    parser.add_argument('--overlap',action='store_true')
    parser.add_argument('--prepare-weights',action='store_true')
    parser.add_argument('--prepare-small-weights',action='store_true')
    parser.add_argument('--prepare-student',action='store_true')
    parser.add_argument('--prepare-trained',action='store_true')
    parser.add_argument('--prepare-faithful',action='store_true')
    parser.add_argument('--trial-four',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Reader) as server:
        server.hostport=f'127.0.0.1:{args.port}'
        server.model_path=args.model
        server.readers=READERS|({'micro-four'} if args.trial_four else set())
        manifest=HERE/'stream-model/flow/manifest.json'
        server.overlap=args.overlap or (manifest.is_file() and json.loads(manifest.read_text('utf8')).get('overlap',False))
        server.token=secrets.token_urlsafe(32)
        server.weights='cold'
        server.weights_loaded=threading.Event()
        server.weights_guard=threading.Lock()
        server.prepare_small=args.prepare_small_weights
        server.prepare_student=args.prepare_student or args.prepare_trained or args.prepare_faithful
        if args.prepare_trained or args.prepare_faithful:
            from precision_stream import select_mode
            select_mode('precision-faithful' if args.prepare_faithful else 'precision-trained')
        server.student_ready=False
        if args.prepare_weights or server.prepare_small or server.prepare_student:start_weight_loading(server)
        server.serve_forever()
