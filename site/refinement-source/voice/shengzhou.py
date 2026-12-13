"""Offline VoxFigura voice for the existing Shengzhou reading planner."""
import argparse
from functools import lru_cache
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT.parent / "winstudio"
sys.path[:0] = [str(STUDIO), str(ROOT / "payload/engine"), str(ROOT)]
import studio
import onnx_inference as vox
from reader_speed import preview_pcm
from wu_tts.articulatory_voice import render

vox.ensure_pure_numpy_imports()
from keyframe_lite import default_pose_bank
from kf_ipa_synth.baseline import build_condition_from_segments, kf26_and_f0_to_m27
from kf_ipa_synth.m27_contract import normalize_f0_m27
from kf_ipa_synth.phonetics import SegmentEvent, is_ipa_voiced

PROFILE = ROOT / "reference-speaker.npy"


def decode_16k(path):
    ffmpeg = ROOT / "payload/runtime/media/ffmpeg.exe"
    data = subprocess.check_output([str(ffmpeg), "-v", "error", "-i", str(path),
                                    "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    return np.frombuffer(data, "<f4")


def embedding(path):
    return vox.extract_speaker_embedding(decode_16k(path))[0]

@lru_cache(maxsize=1)
def reference_embedding(path, size, modified_ns):
    return embedding(path)


def enroll():
    clips = sorted((ROOT.parent / "reference-voice-originals").glob("*.wav"))
    if len(clips) != 8:
        raise ValueError("需要原先的八段参考录音")
    center = np.mean([embedding(path) for path in clips], axis=0)
    center /= np.linalg.norm(center)
    if center.shape != (512,) or not np.isfinite(center).all():
        raise ValueError("参考音色向量无效")
    np.save(PROFILE, center)


def events(trace, use_source_articulation=False):
    plan = trace["plan"]
    result = []
    syllables = [item for item in trace["original_IPA_plan"] if item["kind"]=="syllable"]
    regions = trace["tone_regions"]
    owner = 0
    for seg in plan["segments"]:
        start, end, phone = seg["t0"], seg["t1"], seg["ipa"]
        if end <= start:
            continue
        if result and start < result[-1].end_sec - 1e-5:
            raise ValueError("音段时间重叠")
        prev = result[-1].end_sec if result else 0
        if start > prev:
            result.append(SegmentEvent(prev, start, "sil", is_sil=True, is_voiced=False))
        gestures = [g["label"] for g in plan["gestures"]
                    if g["t0"] < end and g["t1"] > start]
        middle = (start+end)*.5
        while owner+1 < len(regions) and middle >= regions[owner][2]:
            owner += 1
        item = syllables[owner]
        ipa = item.get("synthesis_ipa",item["ipa"])
        explicit_wu = use_source_articulation and item.get("language") not in ("en","english")
        voiced = is_ipa_voiced(phone)
        if seg["kind"] in ("affricate", "stop"):
            release = start + .45 * (end - start)
            aspirated = "aspiration" in gestures
            if explicit_wu:
                aspirated = "ʰ" in ipa or any(p in ipa for p in ("tsh","tɕh","ph","th","kh"))
            tail = end - min(.035, .27 * (end - start)) if aspirated else end
            result.append(SegmentEvent(start, release, phone, is_closure=True, is_voiced=voiced))
            result.append(SegmentEvent(release, tail, phone, is_release=True, is_voiced=voiced))
            if aspirated:
                result.append(SegmentEvent(tail, end, "h", is_aspiration=True, is_voiced=False))
        else:
            if seg["kind"] == "vowel" and "velum" in gestures and (not explicit_wu or "̃" in ipa):
                phone += "̃" if "̃" not in phone else ""
            result.append(SegmentEvent(start, end, phone, is_voiced=voiced))
    if result and result[-1].end_sec < trace["output_seconds"]:
        result.append(SegmentEvent(result[-1].end_sec, trace["output_seconds"], "sil",
                                   is_sil=True, is_voiced=False))
    return result


def synthesize(trace, speaker=None, phrasing=False, broadcast=False, direct=False, controls_only=False, reference_phonation=False):
    pitch = np.asarray(trace["pitch_control_hz"])
    frames = int(np.ceil(trace["output_seconds"] * 50))
    times = (np.arange(frames) + .5) / 50
    hz = np.interp(times, pitch[:, 0], pitch[:, 1])
    if direct:
        from local_reference_decoder import is_meal_statement
        nuclei = np.zeros(len(times), dtype=bool)
        for seg in trace["plan"]["segments"]:
            if seg["kind"] in ("vowel","nasal"):
                nuclei |= (times>=seg["t0"]) & (times<seg["t1"])
        center = np.median(hz[nuclei]) if nuclei.any() else np.median(hz)
        # Register only: retain each syllable's original relative pitch and timing.
        register = 288.*2**(-1.5/12) if is_meal_statement(trace) else 276.
        # Compensate for the measured offset between the M27 pitch control and
        # voiced frames after the reference-gesture calibration.
        hz = register*.92*(hz/max(1.,center))**.82
    if broadcast:
        from broadcast import pitch_target
        hz = pitch_target(trace, times, hz)
    f0 = normalize_f0_m27(hz)
    bank = default_pose_bank()
    condition, base, _, _ = build_condition_from_segments(
        events(trace, phrasing or broadcast), frames, f0, lambda ev: bank.raw_lookup_kf26(ev.ipa, ev.is_closure),
        phon_dim=vox.active_ipa2tract_cond_dim() - 89)
    tract = vox.predict_ipa2tract(condition, base)
    controls = kf26_and_f0_to_m27(tract, f0)
    if controls_only:
        return controls
    if direct:
        from fit_direct_reference import correct
        correct(controls)
        if reference_phonation:
            from guide_diction import articulate
            articulate(controls, times, trace)
            from phone_detail import tune_pitch
            tune_pitch(controls,times,trace)
            from voiced_texture import condition_source
            condition_source(controls,times,trace['plan']['segments'])
    if broadcast:
        from broadcast import modal_voice
        modal_voice(controls, trace, times)
    if phrasing:
        from phrase_motion import apply
        controls = apply(controls, trace)
    samples, device = vox.synthesize_tract2vox(controls,
                                               np.load(PROFILE) if speaker is None else speaker,
                                               allow_parallel=broadcast or direct)
    samples = np.asarray(samples).reshape(-1)
    if samples.size != len(controls) * 320 or not np.isfinite(samples).all() or np.std(samples) < .0001:
        raise ValueError("声码器输出异常")
    return samples


def reference_voice(source, trace):
    # This engine already excites the airway with the reference-derived pulse.
    # Apply the accepted profile only on voiced regions; preserve release noise.
    profile = json.loads((ROOT / "soft-profile.json").read_text("utf8"))
    rate = trace["output_sample_rate"]
    audio = np.frombuffer(source.read_bytes(), "<f4", offset=44).astype(float)
    segments = trace["plan"]["segments"]
    voiced = np.zeros(len(audio))
    for seg in segments:
        if seg["kind"] == "vowel" or seg["ipa"] in {"ŋ", "m", "n", "ɲ", "l"}:
            voiced[round(seg["t0"]*rate):round(seg["t1"]*rate)] = 1
    fft = 2048
    hop = fft // 4
    pad = fft // 2
    buf = np.pad(audio, pad)
    mask = np.pad(voiced, pad)
    out = np.zeros(buf.shape)
    norm = np.zeros(buf.shape)
    window = np.hanning(fft)
    hz = np.fft.rfftfreq(fft, 1/rate)
    body = (hz >= 300) & (hz < 1700)
    edge = (hz >= 2200) & (hz < 5000)
    curve = np.interp(hz, [0,1400,2300,3400,5300,7600,rate/2], [0,0,.65,1,.8,.2,0])
    for i in range(0, len(buf)-fft+1, hop):
        region = slice(i,i+fft)
        spectrum = np.fft.rfft(buf[region]*window)
        power = abs(spectrum)**2
        ratio = 10*np.log10((power[edge].sum()+1e-12)/(power[body].sum()+1e-12))
        attenuation = np.clip(ratio-profile["edge"]+2,0,7)*np.average(mask[region],weights=window)
        out[region] += window*np.fft.irfft(spectrum*10**(-curve*attenuation/20))
        norm[region] += window**2
    result = (out/np.maximum(norm,1e-10))[pad:pad+len(audio)]
    t = np.arange(len(result))/rate
    syllables = [s for s in trace["original_IPA_plan"] if s["kind"]=="syllable"]
    for item, region in zip(syllables,trace["tone_regions"],strict=True):
        if item["ipa"].rstrip("̩̍") in ("ŋ","m","n","ɲ"):
            start, _, end = region[:3]
            # A shallow attack separates two adjacent syllables on the same tone.
            result *= 1-.34*np.exp(-.5*((t-start)/.018)**2)
            inside = (t>=start)&(t<end)
            result[inside] *= 1+.13*np.sin(np.pi*(t[inside]-start)/(end-start))**2
    return result, rate


def breath_groups(plan):
    """Keep words intact and stream long input at phrase pauses."""
    if sum(p['kind']=='syllable' for p in plan)<36:
        return [plan]
    groups=[]
    start=count=0
    for i,p in enumerate(plan):
        if p['kind']=='syllable':
            count+=1
        elif p['kind']=='pause' and count>=8 and (
                any(c in p.get('text','') for c in '。！？.!?\n') or count>=28):
            groups.append(plan[start:i+1])
            start=i+1
            count=0
    if start<len(plan):
        if count or not groups:
            groups.append(plan[start:])
        else:
            groups[-1].extend(plan[start:])
    return groups


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--ipa")
    group.add_argument("--plan-file",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--previous-vox", action="store_true")
    voice.add_argument("--speaker-wav", type=Path)
    parser.add_argument("--calibrated-bands",action="store_true")
    parser.add_argument("--phrasing", action="store_true")
    parser.add_argument("--reference-style", action="store_true")
    parser.add_argument("--approved-decoder", action="store_true")
    parser.add_argument("--speaker-prompt",action="store_true")
    parser.add_argument("--eight-prompt",action="store_true")
    voice.add_argument("--swift-precision",action="store_true",help="八段原声条件精修，16 步加速求解")
    voice.add_argument("--quick-reference",action="store_true",help="VoxFigura 发音和八段原声条件快速精修")
    parser.add_argument("--broadcast",action="store_true",help="用八段参考声纹直接合成播读语气")
    voice.add_argument("--vox-direct",action="store_true",help="VoxFigura 原声纹直接合成")
    voice.add_argument("--neural-reference",action="store_true",help="VoxFigura 发音配合参考声谱和 Vocos 神经声码器")
    args = parser.parse_args()
    if args.swift_precision:
        from quick_reference import start
        start(swift=True)
    if args.neural_reference:
        args.vox_direct=True
    if args.quick_reference or args.swift_precision:
        args.eight_prompt=True
    if args.broadcast and any((args.eight_prompt,args.speaker_prompt,args.approved_decoder,
                               args.speaker_wav,args.previous_vox,args.reference_style,
                               args.calibrated_bands,args.phrasing)):
        parser.error("快速播读已包含独立的声纹和韵律设置")
    if args.eight_prompt:
        args.speaker_prompt=True
    if args.speaker_prompt:
        args.approved_decoder=True
    if args.approved_decoder:
        if args.previous_vox or args.phrasing:
            parser.error("参考重合成模式使用固定声源和韵律")
        if args.speaker_wav is None:
            args.speaker_wav=ROOT.parent/"reference-voice-originals/vo_na_004_0003.wav"
        args.calibrated_bands=args.reference_style=True
    if (args.calibrated_bands or args.phrasing) and args.speaker_wav is None:
        parser.error("声纹校准及韵律控制需要 --speaker-wav")
    if args.reference_style and (args.phrasing or not args.calibrated_bands):
        parser.error("参考音色模式使用原始发声控制及 0003 频谱校准")
    if args.reference_style and args.speaker_wav.resolve() != (ROOT.parent/"reference-voice-originals/vo_na_004_0003.wav").resolve():
        parser.error("参考音色模式需要 0003 原始录音")
    value = args.text if args.text is not None else args.ipa
    if value is not None and value.startswith("@"):
        value = Path(value[1:]).read_text("utf-8-sig")
    try:
        if args.plan_file is not None:
            plan=json.loads(args.plan_file.read_text("utf8"))
        else:
            plan = studio.text_plan(value) if args.text is not None else studio.explicit(value)
    except studio.ReadingRequired as exc:
        issue = exc.args[0]
        options = "、".join(opt["ipa"] for opt in issue["options"])
        parser.exit(2, f'{issue["context"]} 的读音待确认，可用 {{带调IPA}} 替换该字。候选为 {options}\n')
    if args.previous_vox and not PROFILE.exists():
        enroll()
    if not args.previous_vox:
        for syllable in plan:
            ipa = syllable.get("ipa", "")
            if len(ipa) == 2 and ipa[0] in "ŋmnɲȵ" and ipa[1] in "̩̍":
                syllable.update(synthesis_ipa=ipa[0].replace("ȵ","ɲ"), approximation_reason="成音节标记由独立鼻音核动作实现")
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "source.wav"
        engine = STUDIO / "female-direct.wasm" if args.previous_vox else ROOT / "reference-nuclei.wasm"
        if (args.vox_direct or args.eight_prompt) and not args.baseline:
            engine=ROOT/'direct-timeline.wasm'
        render(plan, source, engine)
        trace = json.loads(Path(str(source) + ".trace.json").read_text("utf8"))
        if args.baseline:
            preview_pcm(source, args.baseline)
        if args.vox_direct:
            from broadcast import write_reading
            speaker = np.load(ROOT/"texture-speaker.npy",allow_pickle=False)
            audio = synthesize(trace, speaker, direct=True, reference_phonation=True)
            write_reading(audio, trace, args.output, broadcast=False,neural=args.neural_reference)
            return
        if args.broadcast:
            from broadcast import write_reading
            audio = synthesize(trace, np.load(PROFILE, allow_pickle=False), broadcast=True)
            write_reading(audio, trace, args.output)
            return
        if args.previous_vox:
            audio, rate = synthesize(trace), 16000
        elif args.speaker_wav is not None:
            reference=args.speaker_wav.resolve()
            stat=reference.stat()
            speaker=reference_embedding(reference,stat.st_size,stat.st_mtime_ns)
            audio, rate = synthesize(trace, speaker, args.phrasing), 16000
            if args.calibrated_bands:
                from voice_balance import transfer
                audio = transfer(audio)
            if args.reference_style:
                from reference_style import apply
                audio = apply(audio)
        else:
            audio, rate = reference_voice(source, trace)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("无有效音频")
    if args.quick_reference:
        from quick_reference import render as render_quick
        render_quick(audio,args.output,trace)
        return
    if args.approved_decoder:
        from local_reference_decoder import render as render_approved
        render_approved(audio,args.output,prompted=args.speaker_prompt,trace=trace,multi=args.eight_prompt,swift=args.swift_precision)
        return
    scale = min(1, .95 / np.max(np.abs(audio)))
    with wave.open(str(args.output), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(np.rint(audio * scale * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
