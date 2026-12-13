"""Broad spectral residuals against the same 0003 voice, in two voiced levels."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import voice_balance as vb

PROFILE = Path(__file__).with_name("eight-reference-style.npz")


def weights(z,y):
    db = 10*np.log10(np.maximum((abs(z)**2).sum(axis=0),1e-10))
    voiced = vb.voicing(y,z.shape[1])
    selected = (voiced>.65)&vb.active(z)
    if not np.any(selected):
        return np.zeros_like(db),np.zeros_like(db)
    pivot = np.median(db[selected])
    soft = gaussian_filter1d(np.clip(.5+(pivot-db)/12,0,1),2)
    gate = gaussian_filter1d(voiced*np.clip((db-pivot+28)/16,0,1),2)
    return gate*soft,gate*(1-soft)


def measure(x,y):
    a,b = vb.spectrum(x),vb.spectrum(y)
    def shape(z):
        return vb.bands(z)-10*np.log10(np.maximum((abs(z)**2).sum(axis=0),1e-10))
    diff=shape(a)-shape(b)
    result=[]
    for weight in weights(b,y):
        selected=(weight>.5)&vb.active(a)&vb.active(b)
        if selected.sum()<6:
            raise ValueError("Too few paired voiced frames")
        result.append(np.median(diff[:,selected],axis=1))
    return np.stack(result)


def pool(rows):
    rows=np.stack(rows)
    median=np.median(rows,axis=0)
    support=np.mean(np.sign(rows)==np.sign(median),axis=0)
    # Keep only differences shared by at least three quarters of the recordings.
    ceiling=np.interp(vb.CENTERS,[0,3300,4900,8000],[4,4,1.2,1.2])
    return np.clip(.85*median,-4,ceiling)*np.where(support>=.75,support,0)


def apply(y,profile=None):
    if profile is None:
        with np.load(PROFILE) as data:
            profile=data["gain_db"]
    z=vb.spectrum(y)
    soft,firm=weights(z,y)
    gain=profile[0,:,None]*soft+profile[1,:,None]*firm
    shaped=vb.band_filter(z,gain)
    level=np.sqrt(((abs(z)**2).sum(0)+1e-12)/((abs(shaped)**2).sum(0)+1e-12))
    return vb.match_level(vb.waveform(shaped*level,len(y)),y)
