"""Audio: fetch/extract the source, optional stem separation, note detection, instrument sections."""
import os, sys, glob, subprocess, time
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, maximum_filter1d
from .settings import *

def fetch_url(url):
    """Download the best audio (or the video, if audio is not separate) with yt-dlp."""
    for f in glob.glob(os.path.join(WORK, "source.*")): os.remove(f)
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist", "-f", "bestaudio/best",
                        "-o", os.path.join(WORK, "source.%(ext)s"), url], capture_output=True, text=True)
    got = [f for f in glob.glob(os.path.join(WORK, "source.*")) if not f.endswith(".part")]
    if r.returncode != 0 or not got:
        print("Could not download the link:\n", (r.stderr or r.stdout).strip()[-600:])
        return None
    return got[0]


input_path = fetch_url(SOURCE_URL.strip()) if SOURCE_URL.strip() else os.path.abspath(A.source)
if input_path is None or not os.path.exists(input_path):
    sys.exit("ERROR: could not get the source audio/video")
print("Using:", input_path)

# ===== CELL 2: Extract audio (works for audio or video input) =====
import subprocess
AUDIO = os.path.join(WORK, "extracted.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", input_path, "-vn",
                "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le", AUDIO], check=True)
from scipy.io import wavfile
_sr, _x = wavfile.read(AUDIO); dur_audio = len(_x)/_sr; del _x
print(f"Extracted {AUDIO}  ({dur_audio:.2f} s)")
# ===== CELL 3: Install + pick the track the ball reacts to (piano stem via Demucs) =====

import sys, subprocess, numpy as np
from scipy.io import wavfile

MIX_AUDIO = os.path.join(WORK, "extracted.wav")     # full mix from Cell 2
AUDIO = MIX_AUDIO                             # Cell 4 detects notes on whatever AUDIO points to

if DETECT_ON in ("piano", "other"):
    try:
        import torch
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        # stereo 44.1 kHz copy of the source: same timeline as the mono track from Cell 2
        ST = os.path.join(WORK, "stereo44.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", input_path, "-vn",
                        "-ac", "2", "-ar", "44100", "-acodec", "pcm_s16le", ST], check=True)
        _, w = wavfile.read(ST)
        w = w.astype(np.float32)/32768.0
        if w.ndim == 1: w = np.stack([w, w], axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(w.T))            # (2, samples)
        ref = wav.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = "htdemucs_6s" if DETECT_ON == "piano" else "htdemucs"   # 6-stem model has a piano stem
        print(f"Separating with {model_name} on {dev} ...")
        model = get_model(model_name); model.eval()
        with torch.no_grad():
            out = apply_model(model, ((wav - mu)/sd)[None], device=dev, shifts=1,
                              split=True, overlap=0.25, progress=True)[0]
        out = (out*sd + mu).cpu().numpy()                             # (stems, 2, samples)
        names = list(model.sources)
        mono = {n: out[i].mean(axis=0) for i, n in enumerate(names)}

        rms = lambda a: float(np.sqrt(np.mean(a*a)))
        mix_rms = rms(w.mean(axis=1)) + 1e-9
        cands = [(DETECT_ON, mono[DETECT_ON])]
        if DETECT_ON == "piano":                                      # backup if the piano stem comes out empty
            cands.append(("piano+guitar+other",
                          sum(mono[n] for n in names if n not in ("drums", "bass", "vocals"))))
        chosen = next(((lab, s) for lab, s in cands if rms(s)/mix_rms >= 0.05), None)

        if chosen is None:
            print("Warning: the separated stem is almost silent, so notes are detected on the full mix.")
        else:
            lab, s = chosen
            if lab != DETECT_ON:
                print(f"Warning: the '{DETECT_ON}' stem is almost silent; using '{lab}' instead.")
            AUDIO = os.path.join(WORK, "detect_stem.wav")
            s = s/(np.abs(s).max() + 1e-9)*0.98
            wavfile.write(AUDIO, 44100, (s*32767).astype(np.int16))
            print(f"Notes will be detected on the '{lab}' stem ({rms(chosen[1])/mix_rms*100:.0f}% of the mix level).")
        del model, out
        if dev == "cuda": torch.cuda.empty_cache()
    except Exception as e:
        AUDIO = MIX_AUDIO
        print("Warning: stem separation failed, so notes are detected on the full mix.\n ", repr(e)[:400])
else:
    print("Notes will be detected on the full mix.")

# ---------- 4a. note detection (adapts to quiet and loud passages) ----------
sr, x = wavfile.read(AUDIO)
x = x.astype(np.float32)
if x.ndim > 1: x = x.mean(axis=1)
x /= (np.abs(x).max() + 1e-9)
NFFT, HOP, LAG = 1024, 256, 2
freqs, st, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP)
MAG = np.log1p(200.0*np.abs(Z)).astype(np.float32); del Z
ftimes = st[LAG:] - HOP/sr
fr = sr/HOP

def detect_notes(band=None):
    """Note times (s) in the whole spectrum, or only in band=(lo Hz, hi Hz); also the band's raw note strength."""
    wgt = np.where(freqs > 800, 1.5, 1.0).astype(np.float32); wgt[freqs < 150] = 0.25
    if band: wgt = wgt*((freqs >= band[0]) & (freqs < band[1]))
    ref = maximum_filter1d(MAG, 3, axis=0)
    flux = (np.maximum(0.0, MAG[:, LAG:] - ref[:, :-LAG])*wgt[:, None]).sum(axis=0).astype(np.float64)
    del ref
    raw = float(np.percentile(flux, 99))
    flux /= (raw + 1e-9)
    loc = uniform_filter1d(maximum_filter1d(flux, int(2.5*fr) | 1), max(3, int(1.0*fr)), mode='nearest')
    env = flux/np.maximum(loc, 0.08)                   # loudness-normalised note strength
    avg = uniform_filter1d(env, 2*int(0.12*fr) + 1, mode='nearest')
    is_max = env == maximum_filter1d(env, 2*int(0.04*fr) + 1)
    keep = np.where(is_max & (env > avg + 0.10/NOTE_SENSITIVITY))[0]   # every note; peaks closer than ~40 ms are one chord
    return ftimes[keep].astype(float), raw
# ---------- 4b2. what is sounding: PANNs (AudioSet, 527 sounds) over the full mix, 100 frames per second ----------
def sound_frames(path):
    """(frames x 527 scores, sound name -> column), or (None, {}) if the recogniser cannot run."""
    try:
        from scipy.signal import resample_poly
        from panns_inference import SoundEventDetection, labels   # downloads its 330 MB weights to ~/panns_data once
        sr_, y = wavfile.read(path); y = y.astype(np.float32)/32768.0
        if y.ndim > 1: y = y.mean(axis=1)
        y = resample_poly(y, 32000, sr_).astype(np.float32)
        sed = SoundEventDetection(device="cpu")
        parts = np.array_split(y, max(1, round(len(y)/(32000*60))))    # ~60 s pieces keep memory low, none too short
        fw = np.concatenate([sed.inference(np.ascontiguousarray(c)[None])[0][:len(c)//320] for c in parts])
        return fw, {lb: i for i, lb in enumerate(labels)}
    except Exception as e:
        print("Warning: sound recognition failed, so every note gets a block and blocks follow the theme only.\n ", repr(e)[:400])
        return None, {}
SND, SND_IX = sound_frames(MIX_AUDIO)
def snd_score(names, win=1.0):                          # strongest of these sounds per frame, averaged over win seconds
    cols = [SND_IX[n] for n in names if n in SND_IX]
    return uniform_filter1d(SND[:, cols].max(1), max(1, int(win*100)), mode="nearest")
INSTR_NAMES = [n for v in INSTRUMENT_BLOCKS.values() for n in v]
if SND is not None and any(n not in SND_IX for n in INSTR_NAMES):
    print("Warning: unknown sound names in INSTRUMENT_BLOCKS (ignored):", [n for n in INSTR_NAMES if n not in SND_IX])

# ---------- 4b3. blocks only where a tune plays: no music, talking or near-silence -> no note -> the ball rides rails ----------
lvl = np.sqrt(uniform_filter1d(x.astype(np.float64)**2, int(1.5*sr), mode="nearest"))[::HOP]   # loudness over 1.5 s
lvl_db = 20*np.log10(lvl/(np.percentile(lvl, 95) + 1e-12) + 1e-12)
if SND is not None:
    music = snd_score(["Music", "Musical instrument"] + INSTR_NAMES)
    talk = snd_score(["Speech", "Conversation", "Narration, monologue", "Male speech, man speaking",
                      "Female speech, woman speaking", "Child speech, kid speaking"])
def tune_ok(tk):
    """True for each note time where a tune is playing."""
    ok = lvl_db[np.clip((tk*sr/HOP).astype(int), 0, len(lvl_db) - 1)] >= TUNE_DB
    if SND is not None:
        fi = np.clip((tk*100).astype(int), 0, len(SND) - 1)
        ok &= (music[fi] >= TUNE_MUSIC) & (music[fi] >= talk[fi])
    return ok
tk, _ = detect_notes(); ok = tune_ok(tk)
onsets = sorted(float(t) + SYNC_OFFSET for t in tk[ok])
if not ok.all(): print(f"{int((~ok).sum())} of {len(ok)} notes fall where no tune plays, so rails carry the ball there.")

# ---------- 4b4. two hands? the pitches that start at each note decide one ball or two (low notes left, high notes right) ----------
P_MIDI = np.arange(36, 97); P_F0 = 440*2**((P_MIDI - 69)/12); P_N = 8192; P_WIN = np.hanning(P_N)
P_FB = sr/P_N                                          # Hz per FFT bin
def spec_at(t):
    c = int(t*sr); seg = x[max(0, c - P_N//2):c + P_N//2]
    if len(seg) < P_N: seg = np.pad(seg, (0, P_N - len(seg)))
    return np.sqrt(np.abs(np.fft.rfft(seg*P_WIN)))
def note_pitches(t):
    """MIDI numbers of the notes that start at t, strongest first (harmonic matching, each found note removed)."""
    new = np.maximum(0, spec_at(t + 0.06) - spec_at(t - 0.05)); out = []
    for _ in range(4):
        sal = np.zeros(len(P_F0))
        for h in range(1, 7):
            bi = np.round(h*P_F0/P_FB).astype(int); okb = bi < len(new) - 2
            v = np.zeros(len(P_F0)); v[okb] = np.maximum.reduce([new[bi[okb] + d] for d in (-1, 0, 1)])
            sal += v*0.8**(h - 1)
        j = int(np.argmax(sal))
        if out and sal[j] < 0.6*out[0][1]: break
        out.append((int(P_MIDI[j]), float(sal[j])))
        for h in range(1, 12):
            b = int(round(h*P_F0[j]/P_FB))
            if b < len(new): new[max(0, b - 2):b + 3] = 0
    return [m for m, _ in out]
VOICES = None
if len(onsets) >= 20:
    _P = [note_pitches(t - SYNC_OFFSET) for t in onsets]
    _main = np.array([p[0] for p in _P]); SPLIT_MIDI = float(np.median(_main)); _low = _main < SPLIT_MIDI
    _two = np.array([any(abs(m - p[0]) >= 12 and ((m < SPLIT_MIDI) != (p[0] < SPLIT_MIDI)) for m in p[1:]) for p in _P])
    _on = np.array(onsets)
    if _two.mean() >= TWO_BALL_MIN:
        VOICES = (list(_on[_low | _two]), list(_on[~_low | _two]))
    print(f"Two-hand notes: {_two.mean():.0%} (split at MIDI {SPLIT_MIDI:.0f}) -> "
          + (f"two balls: {len(VOICES[0])} low notes left, {len(VOICES[1])} high notes right" if VOICES else "one ball"))

# ---------- 4c2. instrument sections: the block family changes where the sound of the full mix changes ----------
def find_sections(path):
    """(boundary times, label per section). A section gets a new label only if it sounds unlike every earlier one."""
    sr_, y = wavfile.read(path); y = y.astype(np.float32)
    if y.ndim > 1: y = y.mean(axis=1)
    f_, t_, Zm = stft(y, fs=sr_, nperseg=2048, noverlap=1024)
    Pw = np.abs(Zm)**2; del Zm
    ed = np.geomspace(60, 8000, 11)
    bands = np.stack([Pw[(f_ >= a) & (f_ < b)].sum(0) for a, b in zip(ed[:-1], ed[1:])])
    bands += 1e-4*bands.mean()                                   # floor, so silence has no "timbre"
    def shape(p):                                                # spectrum shape in dB, loudness removed
        d = 10*np.log10(p); return d - d.mean(0)
    h = max(1, int(1.0*sr_/1024)); n = bands.shape[1]            # compare the 2 s before with the 2 s after
    if n <= 4*h: return np.array([]), [0]
    sm = uniform_filter1d(bands, 2*h, axis=1, mode='nearest')
    d = np.zeros(n); d[h:n-h] = np.sqrt(((shape(sm[:, 2*h:]) - shape(sm[:, :n-2*h]))**2).mean(0))
    cut = np.where((d > SECTION_DB) & (d == maximum_filter1d(d, 4*h + 1)))[0]
    reps, labs = [], []
    loud = bands.sum(0).mean()
    for i0, i1 in zip(np.r_[0, cut], np.r_[cut, n]):
        if bands[:, i0:i1].sum(0).mean() < 0.02*loud: labs.append(-1); continue   # near-silent: no sound of its own
        s = shape(bands[:, i0:i1].mean(1))
        dist = [float(np.sqrt(((s - r)**2).mean())) for r in reps]
        if dist and min(dist) < SECTION_DB: labs.append(int(np.argmin(dist)))
        else: reps.append(s); labs.append(len(reps) - 1)
    for i in range(len(labs) - 1, -1, -1):                       # a silent stretch takes the family that follows it
        if labs[i] < 0: labs[i] = labs[i + 1] if i + 1 < len(labs) else 0
    return t_[cut], labs

# ---------- 4c3. instrument recognition: which INSTRUMENT_BLOCKS family is heard at each hit ----------
def instrument_blocks(times):
    """Block family for each time, or None where no listed instrument is heard clearly."""
    if SND is None: return [None]*len(times)
    fams = list(INSTRUMENT_BLOCKS)
    sc = np.stack([snd_score(INSTRUMENT_BLOCKS[f], 0.5) for f in fams], 1)
    out, cur, since = [], None, -1e9
    for t in times:
        s = sc[min(len(sc) - 1, max(0, int(t*100)))]; j = int(np.argmax(s))
        want = fams[j] if s[j] >= INSTR_MIN else None
        if want != cur and t - since >= INSTR_HOLD: cur, since = want, t
        out.append(cur)
    return out
