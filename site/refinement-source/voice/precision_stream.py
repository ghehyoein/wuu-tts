"""Pipeline the next phrase's CPU features with the original waveform generator."""
import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from precision_student import HERE,MODEL,mel_prior,student
from flow_native import encoded,fixed,session

_worker=None
_cpu=None
_encoder=None
_cpu_failed=False
loaded_field=None
encoder_prime_seconds=0.
processor_benchmark=None
_mode='precision-student'
REFERENCE_MODES=('precision-faithful','precision-reference')
REPAIRED_MODES=(*REFERENCE_MODES,'precision-trained')

def select_mode(mode):
    global _mode
    if mode==_mode:return False
    close()
    _mode=mode
    return True

def requested_profile():
    if _mode=='precision-fast-v5':return 'legacy'
    if _mode in REFERENCE_MODES:return 'six-full'
    if _mode=='precision-trained':
        from repair_attention import RELEASE
        return json.loads((RELEASE/'release.json').read_text('utf8'))['selected']
    return os.environ.get('WU_TTS_AUDITION_PROFILE','')

def close():
    global _worker,_cpu,_encoder,_cpu_failed,loaded_field,encoder_prime_seconds,processor_benchmark
    for proc in (_worker,_cpu,_encoder):
        if proc is not None:stop_worker(proc)
    _worker=None
    _cpu=None
    _encoder=None
    _cpu_failed=False
    loaded_field=None
    encoder_prime_seconds=0.
    processor_benchmark=None

atexit.register(close)

def backend_name():
    if _cpu and '--dml-reference' in _cpu.args and not _cpu_failed:
        return 'WSL CPU + Windows DirectML (精修与声码器)'
    return 'Windows DirectML' if _cpu_failed else 'WSL CPU + Windows DirectML'

def dml_solver(exe,reference):
    return subprocess.Popen([str(exe),'-B','-X','utf8','precision_cpu_worker.py','--solver','six-full',
                             '--reference-steps='+reference,'--released-reference','--dml-reference'],
                            cwd=HERE,text=True,encoding='utf8',stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW)

def start():
    global _worker,_cpu,_encoder,_cpu_failed
    if _worker is None or _worker.poll() is not None:
        close()
        exe=HERE.parents[1]/'outputs/低柔自然ARM64加速/VoiceStudio/post/python.exe'
        trial=requested_profile()
        options=[trial] if trial else []
        wave_options=['--release-wave'] if _mode=='precision-trained' else []
        _worker=subprocess.Popen([str(exe),'-B','-X','utf8',str(HERE/'precision_stream_worker.py'),*options,*wave_options],
            cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',
            creationflags=subprocess.CREATE_NO_WINDOW)
        from quick_reference import PYTHON
        try:
            from precision_continuity import settings,arm_threads
            def native(role):
                cmd=['wsl.exe','-d','Ubuntu-24.04','-u','wuapp','--exec']
                cfg=settings(trial)
                suffix='0'
                if _mode in REFERENCE_MODES and (MODEL/'field-six-suffix.onnx').is_file():
                    suffix=os.environ.get('WU_SIX_SUFFIX_THREADS','8')
                if cfg and (cfg.get('trained') or suffix!='0'):cmd+=['env','OPENBLAS_NUM_THREADS=2']
                cmd += [PYTHON,'-B','precision_cpu_worker.py']
                count=arm_threads(trial)
                tuning=['--arm-fast='+str(count)] if count and role==['--solver'] else []
                if _mode in REFERENCE_MODES and role==['--solver']:
                    if suffix in ('5','6','7','8','9','10','12'):
                        tuning+=['--six-suffix='+suffix]
                    reference=os.environ.get('WU_SIX_REFERENCE','')
                    manifest=HERE/'stream-model/reference-steps/release.json'
                    if not reference and _mode=='precision-reference' and manifest.is_file():
                        try:
                            reference=json.loads(manifest.read_text('utf8'))['selected']
                        except (OSError,ValueError,KeyError):
                            reference=''
                        tuning.append('--released-reference')
                    if reference in ('six','five','four','probe-six','probe-five','transport-six','transport-five','compact-six','compact-five'):
                        tuning.append('--reference-steps='+reference)
                    if (_mode=='precision-reference' and reference=='five'
                            and os.environ.get('WU_REFERENCE_BACKEND')=='directml'):
                        return dml_solver(exe,reference)
                return subprocess.Popen(cmd+role+options+tuning,cwd=HERE,text=True,encoding='utf8',
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
            if settings(trial):
                _encoder=native(['--encoder'])
                _cpu=native(['--solver'])
            else:_cpu=native([])
        except OSError:
            _cpu_failed=True

def request(msg):
    start()
    _worker.stdin.write(json.dumps(msg)+'\n')
    _worker.stdin.flush()
    line=_worker.stdout.readline()
    if not line:
        close()
        raise RuntimeError('原声码器进程已退出，请重新生成。')
    result=json.loads(line)
    if not result.get('ok'):raise RuntimeError(result['error'])

def preload():
    start()
    hint=None
    if _mode=='precision-reference' and _encoder and not os.environ.get('WU_REFERENCE_BACKEND'):
        from reference_processor_cache import recent
        hint=recent()
    with ThreadPoolExecutor(max_workers=2) as pool:
        front=pool.submit(cpu_request,{'prime':True},_encoder) if _encoder else None
        cpu=None if hint else pool.submit(cpu_request,{'prime':True})
        request({'prime':True})
        front_ok=not front or front.result()
        if hint:
            reused=front_ok and encoder_prime_seconds>2.75 and reuse_reference_processor(hint)
            native=(reused or cpu_request({'prime':True})) and front_ok
        else:native=cpu.result() and front_ok
    if (native and _mode=='precision-reference' and loaded_field=='reference-five' and processor_benchmark is None
            and encoder_prime_seconds>2.75 and not os.environ.get('WU_REFERENCE_BACKEND')):
        choose_reference_processor()
    if not native:
        session('encoder-int8.onnx')
        session('length.onnx')
        fixed()
        student()

def exchange(proc,msg):
    proc.stdin.write(json.dumps(msg)+'\n')
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())

def stop_worker(proc):
    try:proc.stdin.close()
    except OSError:pass
    try:proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait()
    proc.stdout.close()

def reuse_reference_processor(hint):
    global _cpu,loaded_field,processor_benchmark
    alternate=None
    try:
        exe=HERE.parents[1]/'outputs/低柔自然ARM64加速/VoiceStudio/post/python.exe'
        alternate=dml_solver(exe,'five')
        if exchange(alternate,{'prime':True}).get('field')!='reference-five-dml':return False
        _cpu,alternate=alternate,_cpu
        loaded_field='reference-five-dml'
        processor_benchmark=dict(hint,reused=True)
        return True
    except (OSError,ValueError):
        return False
    finally:
        if alternate is not None:stop_worker(alternate)

def choose_reference_processor():
    # A slow CPU can leave DirectML idle between waveform blocks. Compare the
    # same 160 frames on both processors after warmup. Keep the CPU if sharing
    # DirectML with the vocoder would consume the measured advantage.
    global _cpu,loaded_field,processor_benchmark
    alternate=None
    try:
        cpu_seconds=exchange(_cpu,{'time_field':True})['kernel_seconds']
        exe=HERE.parents[1]/'outputs/低柔自然ARM64加速/VoiceStudio/post/python.exe'
        alternate=dml_solver(exe,'five')
        prime=exchange(alternate,{'prime':True})
        if prime.get('field')!='reference-five-dml':return
        gpu_seconds=exchange(alternate,{'time_field':True})['kernel_seconds']
        if cpu_seconds>1.3*gpu_seconds+1.0:
            _cpu,alternate=alternate,_cpu
            loaded_field=prime['field']
        processor_benchmark=dict(frames=160,cpu_seconds=round(cpu_seconds,3),
                                 directml_seconds=round(gpu_seconds,3),selected=loaded_field)
        from reference_processor_cache import remember
        remember(processor_benchmark)
    except (ValueError,OSError,KeyError):
        pass
    finally:
        if alternate is not None:stop_worker(alternate)

def recover_reference_solver(msg):
    from quick_reference import PYTHON
    global _cpu,loaded_field
    stop_worker(_cpu)
    _cpu=subprocess.Popen(['wsl.exe','-d','Ubuntu-24.04','-u','wuapp','--exec','env','OPENBLAS_NUM_THREADS=2',
                           PYTHON,'-B','precision_cpu_worker.py','--solver','six-full','--six-suffix=8',
                           '--released-reference','--reference-steps=five'],
                          cwd=HERE,text=True,encoding='utf8',stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    prime=exchange(_cpu,{'prime':True})
    if not prime.get('ok'):raise RuntimeError(prime['error'])
    loaded_field=prime.get('field')
    return exchange(_cpu,msg)

def cpu_request(msg,proc=None):
    global _cpu_failed,loaded_field,encoder_prime_seconds
    if _cpu_failed:return False
    try:
        proc=proc or _cpu
        can_retry=proc is _cpu and 'folder' in msg and '--dml-reference' in proc.args
        try:
            result=exchange(proc,msg)
        except (OSError,ValueError):
            if not can_retry:raise
            result={}
        if can_retry and not result.get('ok'):
            result=recover_reference_solver(msg)
    except (OSError,ValueError):
        _cpu_failed=True
        loaded_field=None
        return False
    if not result.get('ok'):raise RuntimeError(result['error'])
    if proc is _cpu and 'field' in result:loaded_field=result['field']
    if proc is _encoder and msg.get('prime') and 'kernel_seconds' in result:
        encoder_prime_seconds=result['kernel_seconds']
    return True

def record_duration(stage,start,samples):
    path=os.environ.get('WU_PRECISION_BENCH_PROFILE')
    if path:
        with open(path,'a',encoding='utf8') as output:
            output.write(json.dumps(dict(stage=stage,seconds=time.perf_counter()-start,samples=samples))+'\n')

def prepare(articulation):
    trace,x,controls=articulation.result()
    clock=time.perf_counter()
    # Keep each acoustic window within the encoder context. Nasal boundaries
    # are restored on the whole phrase, after overlapping windows are joined.
    windows=[]
    for start_pos in range(0,len(x),16*16000):
        end_pos=min(start_pos+16*16000,len(x))
        a=max(0,start_pos-3840)
        b=min(len(x),end_pos+3840)
        src=x[a:b]
        m=controls[a//320:(b+319)//320]
        folder=tempfile.TemporaryDirectory(dir=HERE)
        transferred=False
        try:
            root=Path(folder.name)
            np.savez(root/'source.npz',carrier=src,controls=m)
            if cpu_request(dict(folder=root.relative_to(HERE).as_posix()),_encoder):
                if _encoder:
                    params={'feature_folder':folder}
                    transferred=True
                else:params=dict(mel=np.load(root/'mel.npy'))
            else:
                from precision_continuity import settings
                cfg=settings(requested_profile())
                c=encoded(src,cfg['context'] if cfg else 780)
                params=dict(cond=c)
                if cfg is None or cfg['needs_prior']:params['prior']=mel_prior(src,m,c)
        finally:
            if not transferred:folder.cleanup()
        windows.append((a,b,start_pos,end_pos,src,params))
    record_duration('encoder',clock,len(x))
    return trace,len(x),windows

def prepare_field(pending):
    ready=pending.result()
    clock=time.perf_counter()
    for *_,params in ready[2]:
        folder=params.pop('feature_folder',None)
        if folder is None:continue
        # Both native workers see this directory. Hand the encoder output straight
        # to the solver; only bring features back to Windows on GPU fallback.
        with folder as tmp:
            root=Path(tmp)
            if cpu_request(dict(folder=root.relative_to(HERE).as_posix())):
                params['mel']=np.load(root/'mel.npy')
            else:
                with np.load(root/'features.npz') as d:
                    params['cond']=d['c']
                    if 'prior' in d:params['prior']=d['prior']
    record_duration('solver',clock,ready[1])
    return ready

def decode_waveform(ready,local_decode=None):
    from nasal_nuclei import is_meal_statement
    trace,n,windows=ready
    clock=time.perf_counter()
    wave=np.zeros(round(n*1.5),'f4')
    with tempfile.TemporaryDirectory(dir=HERE if local_decode is None else None) as tmp:
        root=Path(tmp)
        for a,b,left,right,x,params in windows:
            if local_decode is None:
                np.savez(root/'inputs.npz',carrier=x,**params)
                request(dict(folder=str(root),meal=is_meal_statement(trace)))
                part=np.load(root/'wave.npy',allow_pickle=False)
            else:
                part=local_decode(x,params,is_meal_statement(trace))
            lo=round(max(0,left-160)*1.5)
            hi=round(min(n,right+160)*1.5)
            p=lo-round(a*1.5)
            piece=part[p:p+hi-lo].copy()
            if left:piece[:480]*=np.linspace(0,1,480)
            if right<n:piece[-480:]*=np.linspace(1,0,480)
            wave[lo:hi]+=piece
    record_duration('vocoder_and_register',clock,n)
    return trace,wave

def finish_waveform(decoded,opening=False):
    from nasal_nuclei import apply
    trace,wave=decoded
    clock=time.perf_counter()
    wave=apply(wave,24000,trace)
    if _mode in REPAIRED_MODES:
        from repair_attention import RELEASE
        from repair_periodicity import clean
        from repair_flutter import apply as reduce_flutter
        tuning=json.loads((RELEASE/'release.json').read_text('utf8'))
        strength=tuning['periodicity_strength']
        if strength:wave=clean(wave,strength)
        if tuning['flutter_strength']:wave=reduce_flutter(wave,tuning['flutter_strength'])
        if opening:
            from reader_onset import apply as clean_opening
            wave=clean_opening(wave)
    if not np.isfinite(wave).all():raise ValueError('声码器输出异常')
    pcm=np.floor(wave*8388608).clip(-8388608,8388607).astype('<i4')
    record_duration('waveform_finish',clock,len(wave))
    return pcm.view(np.uint8).reshape(-1,4)[:,:3].copy().tobytes()

def speech_groups(groups,keep=None):
    if len(groups)<2:
        return groups
    out=[]
    from precision_continuity import kept_clauses
    if keep is None:keep=kept_clauses()
    for index,group in enumerate(groups):
        if index and keep:
            out.append(group)
            continue
        start=count=0
        for i,unit in enumerate(group):
            if unit['kind']=='syllable':
                count+=1
                continue
            if unit['kind']!='pause' or i==len(group)-1:continue
            # Only cut at a pause already in the pronunciation plan. Keep a
            # trailing short clause with its neighbour to limit vocoder padding.
            threshold=3 if not out else 12
            if count>=threshold and any(ch in unit.get('text','') for ch in '，,；;。！？!?'):
                remaining=sum(u['kind']=='syllable' for u in group[i+1:])
                if remaining>=5:
                    out.append(group[start:i+1])
                    start=i+1
                    count=0
        if start<len(group):out.append(group[start:])
    return out

def phrases(groups):
    from stream_server import prepare_articulation
    groups=speech_groups(groups,False if _mode=='precision-fast-v5' else None)
    if not groups:return
    start()
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='articulation') as front, \
         ThreadPoolExecutor(max_workers=1,thread_name_prefix='acoustic-features') as acoustic, \
         ThreadPoolExecutor(max_workers=1,thread_name_prefix='refinement') as solver:
        pending=deque()
        def enqueue(group):
            features=acoustic.submit(prepare,front.submit(prepare_articulation,group,True))
            pending.append(solver.submit(prepare_field,features))
        lookahead=3 if _encoder else 2
        for group in groups[:lookahead]:enqueue(group)
        if _mode in REPAIRED_MODES and len(groups)>1:
            # Keep the GPU on the next phrase while the current one is
            # corrected, packetized, and delivered. Only one decode is queued.
            def decode_pending(item):
                return decode_waveform(item.result())
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='original-vocoder') as vocoder:
                next_wave=vocoder.submit(decode_pending,pending.popleft())
                for i in range(len(groups)):
                    current=next_wave.result()
                    if i+lookahead<len(groups):enqueue(groups[i+lookahead])
                    if pending:next_wave=vocoder.submit(decode_pending,pending.popleft())
                    yield finish_waveform(current,opening=i==0)
            return
        for i in range(len(groups)):
            current=pending.popleft().result()
            if i+lookahead<len(groups):enqueue(groups[i+lookahead])
            yield finish_waveform(decode_waveform(current),opening=i==0)
