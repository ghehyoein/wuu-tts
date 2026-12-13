"""Restore a nasal nucleus's own attack and release on the final speaker waveform."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy import signal

PROFILES = Path(__file__).with_name("nasal_envelopes.json")


def is_meal_statement(trace):
    if not trace:
        return False
    text = ''.join(item.get('text') or '' for item in trace['original_IPA_plan'])
    normalized = text.translate(str.maketrans('喫飯饅頭', '吃饭馒头'))
    return ''.join(normalized.split()).strip('。．.').replace('，', '').replace(',', '') == '吃饭吃馒头'


def clarify_fish(samples, rate, trace):
    """Restore weak low harmonics in the second beat of 大鱼, retaining its own F0."""
    syllables=[s for s in trace["original_IPA_plan"] if s["kind"]=="syllable"]
    regions=trace["tone_regions"]
    result=samples.copy()
    for i in range(1,len(syllables)):
        prev,cur=syllables[i-1:i+1]
        if cur["ipa"].rstrip("̩̍")!="ŋ" or cur.get("text") not in (None,"","鱼","魚"):
            continue
        if not (prev.get("text")=="大" or (not prev.get("text") and prev["ipa"]=="do")):
            continue
        start,_,end=regions[i][:3]
        if abs(regions[i-1][2]-start)>.012:
            continue
        a,b=round(rate*start),round(rate*end)
        x=result[a:b].astype(float)
        if len(x)<round(.08*rate) or np.max(abs(x))<1e-4:
            continue
        # For this target voice the nasal murmur is dominated by its fundamental.
        f,p=signal.periodogram(x,rate,window="hann",nfft=max(4096,len(x)))
        low=(f>=95)&(f<=420)
        f0=f[low][np.argmax(p[low])]
        sos=signal.butter(3,[.72*f0,1.32*f0],btype="bandpass",fs=rate,output="sos")
        analytic=signal.hilbert(signal.sosfiltfilt(sos,x))
        amp=np.abs(analytic)
        phase=np.unwrap(np.angle(analytic))
        u=np.linspace(0,1,len(x))
        # Leave onset and release intact; bring the voiced center forward.
        w=np.sin(.5*np.pi*np.clip((u-.07)/.16,0,1))**2
        w*=np.sin(.5*np.pi*np.clip((1-u-.04)/.18,0,1))**2
        center=(u>.20)&(u<.82)
        if np.sum(amp[center]**2)<.24*np.sum(x[center]**2):
            continue
        y=x.copy()
        # Only supply a deficit. Fit the existing harmonic phase rather than
        # mixing in a second oscillator with an independent pitch or timing.
        for harmonic,target in ((2,.34),(3,.21)):
            basis=np.column_stack((amp*np.cos(harmonic*phase),amp*np.sin(harmonic*phase)))
            coeff=np.linalg.lstsq(basis[center],x[center],rcond=None)[0]
            strength=np.linalg.norm(coeff)
            missing=np.clip(target-strength,0,.23)
            direction=coeff/strength if strength>.015 else np.array([1.,0.])
            y+=w*missing*(basis@direction)
        y*=10**((1.8*w)/20)
        # A single bounded mix maintains sample continuity at both joins.
        delta=y-x
        moving=np.abs(delta)>1e-10
        headroom=.98-np.sign(delta[moving])*x[moving]
        scale=min(1,np.min(headroom/np.abs(delta[moving]),initial=1))
        result[a:b]=x+scale*delta
    return result


def apply(samples, rate, trace):
    syllables = [s for s in trace["original_IPA_plan"] if s["kind"] == "syllable"]
    regions = trace["tone_regions"]
    targets = [(i,s,r) for i,(s,r) in enumerate(zip(syllables,regions,strict=True))
               if s["ipa"].rstrip("̩̍") in {"ŋ","n","m","ɲ","ȵ"}]
    if not targets:
        return samples
    profiles = json.loads(PROFILES.read_text("utf8"))
    result = samples.copy()
    for i,s,r in targets:
        a,b = round(rate*r[0]),round(rate*r[2])
        if not 0 <= a < b <= len(samples):
            raise ValueError("鼻音核不在最终语音时间范围内")
        adjacent = i>0 and abs(regions[i-1][2]-r[0])<.012
        follows = i+1<len(regions) and abs(regions[i+1][0]-r[2])<.012
        phone = s["ipa"].rstrip("̩̍").replace("ȵ","ɲ")
        rows = [p for p in profiles if p["ipa"]==phone]
        matched = [p for p in rows if p["text"]==s.get("text")]
        shapes = [p["shape"] for p in (matched or rows or profiles)]
        shape = np.median(shapes,axis=0)
        # Ramp across the join, inside the neighboring phone's last few cycles.
        lead = min(a,round(.022*rate)) if adjacent else 0
        tail = min(len(samples)-b,round(.010*rate)) if follows else 0
        left,right = a-lead,b+tail
        size = max(3,round(.016*rate))
        local = samples[max(0,left-size):min(len(samples),right+size)].astype(float)
        db = 10*np.log10(np.maximum(uniform_filter1d(local*local,size,mode="nearest"),1e-12))
        start = min(size,left)
        measured = db[start+lead:start+lead+b-a]
        peak = np.percentile(measured,80)
        if adjacent:
            prev=samples[max(0,a-round(.085*rate)):a]
            prev_db=10*np.log10(np.mean(prev.astype(float)**2)+1e-12)
            peak=np.clip(prev_db-1.5,peak,peak+6)
        phase=np.linspace(0,1,b-a)
        desired=peak+PchipInterpolator(np.linspace(0,1,len(shape)),shape)(phase)
        gain=np.clip(desired-measured,-22.,7.)
        # The boundary minima and middle crest distinguish a beat even in ŋ+ŋ.
        if adjacent:
            n=min(len(gain),round(.026*rate))
            ceiling=np.linspace(-15.,7.,n)
            gain[:n]=np.minimum(gain[:n],ceiling)
        if not lead:
            fade=np.minimum(1,np.arange(b-a)/max(1,round(.007*rate)))
            gain*=fade
        if not tail:
            fade=np.minimum(1,np.arange(b-a)[::-1]/max(1,round(.009*rate)))
            gain*=fade
        ease=lambda t: .5-.5*np.cos(np.pi*t)
        attack=gain[0]*ease(np.arange(lead)/max(1,lead))
        release=gain[-1]*(1-ease((np.arange(tail)+1)/max(1,tail)))
        db_gain=np.r_[attack,gain,release]
        factor=10**(db_gain/20)
        # Restrict positive gain to the available local headroom.
        factor=np.minimum(factor,.98/np.maximum(abs(result[left:right]),1e-12))
        result[left:right]*=factor
    return clarify_fish(result,rate,trace)
