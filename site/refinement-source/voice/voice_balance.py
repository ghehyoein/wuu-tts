"""Calibrate the 16 kHz VoxFigura output in broad acoustic bands."""
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

SR = 16000
HOP = 80
FFT = 640
FREQ = np.fft.rfftfreq(FFT, 1 / SR)
CENTERS = np.array([0, 160, 320, 510, 730, 1000, 1330, 1720, 2170, 2700,
                    3320, 4050, 4880, 5830, 6880, 8000])
PROFILE_PATH = Path(__file__).with_name("vox-balance.npz")
BAND_WEIGHTS = np.stack([np.interp(FREQ,CENTERS,row) for row in np.eye(len(CENTERS))])
LEFT = np.clip(np.searchsorted(CENTERS,FREQ,side='right')-1,0,len(CENTERS)-2)
BLEND = ((FREQ-CENTERS[LEFT])/(CENTERS[LEFT+1]-CENTERS[LEFT]))[:,None]


def spectrum(x):
    return signal.stft(x, SR, nperseg=FFT, noverlap=FFT-HOP)[2]


def bands(z):
    power = abs(z)**2
    return 10*np.log10(np.maximum(BAND_WEIGHTS @ power, 1e-10))


def band_filter(z, gain):
    left = gain[LEFT]
    slopes = left + BLEND*(gain[LEFT+1]-left)
    return z * np.exp(slopes*(np.log(10.)/20))


def waveform(z, size):
    return signal.istft(z, SR, nperseg=FFT, noverlap=FFT-HOP)[1][:size]


def match_level(y, target):
    rms_gain = np.sqrt(np.mean(target**2)/max(1e-10, np.mean(y**2)))
    return y * min(rms_gain, .95/max(1e-10, np.max(abs(y))))


def voicing(audio, width):
    from onnx_inference import extract_swift_f0_50hz
    _, v = extract_swift_f0_50hz(audio)
    t = np.arange(width)*HOP/SR
    return np.interp(t, (np.arange(len(v))+.5)*.02, v.astype(float))


def active(z):
    energy = (abs(z)**2).sum(axis=0)
    return energy > np.max(energy)*.0016


def fit_clip(x, y):
    a, b = spectrum(x), spectrum(y)
    v = voicing(y, b.shape[1])
    mask = active(a) & active(b)
    delta = bands(a)-bands(b)
    rows = []
    for region in (v<.25, v>.75):
        keep = mask & region
        if keep.sum() < 8:
            raise ValueError("参考录音缺少清晰的有声或无声片段")
        row = np.median(delta[:,keep],axis=1)
        rows.append(row-np.median(row))
    return np.stack(rows)


def transfer(y, profile=None):
    if profile is None:
        with np.load(PROFILE_PATH,allow_pickle=False) as data:
            profile = data["bands_db"]
    z = spectrum(y)
    mix = ndimage.gaussian_filter1d(voicing(y, z.shape[1]),2)
    gain = profile[0,:,None]*(1-mix) + profile[1,:,None]*mix
    shaped = band_filter(z,gain)
    old_power = (abs(z)**2).sum(axis=0)
    new_power = (abs(shaped)**2).sum(axis=0)
    frame_gain = np.sqrt((old_power+1e-12)/(new_power+1e-12))
    return match_level(waveform(shaped*frame_gain,len(y)),y)


def reconstruct(x, y):
    # Keep the vocoder carrier. The original supplies band energies and
    # voicing decisions only; fresh shaped noise fills under-realized frication.
    a,b = spectrum(x),spectrum(y)
    target = bands(a)
    delta = ndimage.gaussian_filter(target-bands(b),(.45,1))
    corrected = band_filter(b,np.clip(.92*delta,-22,17))
    v = ndimage.gaussian_filter1d(voicing(x,a.shape[1]),1.5)
    noise = spectrum(np.random.default_rng(603).normal(size=len(y)))
    noise = band_filter(noise, np.clip(target-bands(noise),-85,18))
    deficit = np.clip((target-bands(corrected)-2)/12,0,1)
    weight = np.stack([np.interp(FREQ,CENTERS,row) for row in deficit.T],axis=1)
    weight *= (1-v)[None,:] * np.clip((FREQ[:,None]-850)/1600,0,1)
    corrected = corrected*np.sqrt(1-weight**2)+noise*weight
    return match_level(waveform(corrected,len(y)),x)


def metrics(x,y):
    a,b = spectrum(x),spectrum(match_level(y,x))
    keep = active(a)
    # Level-independent spectral shape, and separately the short-time level.
    def energy(z):
        return 10*np.log10(np.maximum((abs(z)**2).sum(axis=0),1e-10))
    ea,eb = energy(a),energy(b)
    spectral = (bands(a)-ea)-(bands(b)-eb)
    return {"band_shape_mae_db":float(np.mean(abs(spectral[:,keep]))),
            "level_mae_db":float(np.mean(abs(ea[keep]-eb[keep])))}
