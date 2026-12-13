"""The approved reader's gesture and voice-conditioning front end, shared with its student."""
import json
from pathlib import Path
import numpy as np
import shengzhou as s
from reference_style import apply
from voice_balance import transfer

HERE=Path(__file__).resolve().parent

def trace_for(plan,folder):
    for item in plan:
        ipa=item.get('ipa','')
        if len(ipa)==2 and ipa[0] in 'ŋmnɲȵ' and ipa[1] in '̩̍':
            item.update(synthesis_ipa=ipa[0].replace('ȵ','ɲ'),
                        approximation_reason='成音节标记由独立鼻音核动作实现')
    path=folder/'timeline.wav'
    s.render(plan,path,HERE/'direct-timeline.wasm')
    return json.loads(Path(str(path)+'.trace.json').read_text('utf8'))

def carrier(trace,prepared_voice=None):
    ref=HERE.parent/'reference-voice-originals/vo_na_004_0003.wav'
    speaker=prepared_voice
    if speaker is None:
        stat=ref.stat()
        speaker=s.reference_embedding(ref,stat.st_size,stat.st_mtime_ns)
    controls=s.synthesize(trace,speaker,controls_only=True)
    x,_=s.vox.synthesize_tract2vox(controls,speaker,allow_parallel=False)
    return apply(transfer(np.asarray(x).ravel())),controls
