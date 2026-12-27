"""Audio: fetch/extract the source, isolated stem separation & sound recognition, note detection, instrument sections."""
import gc, json, os, sys, glob, subprocess, time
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

# ===== CELL 2: Extract audio (works for audio or video input), trimmed to where the music actually is =====
import subprocess
from scipy.io import wavfile
LEAD_IN, TAIL = 0.40, 0.45                           # seconds kept before the first sound / after the last one
_RAW = os.path.join(WORK, "raw.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", input_path, "-vn",
                "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le", _RAW], check=True)
_sr, _x = wavfile.read(_RAW); _m = np.abs(_x.astype(np.float32)); source_duration = len(_x)/_sr
_hop = int(0.02*_sr); _n = len(_m)//_hop
_rms = np.sqrt(np.mean(_m[:_n*_hop].reshape(_n, _hop)**2, axis=1)) if _n else np.zeros(1)
_act = np.where(_rms >= max(1.0, float(_m.max() if len(_m) else 0)*0.0018))[0]     # relative to the peak, so quiet intros stay
_t0 = max(0.0, _act[0]*_hop/_sr - LEAD_IN) if len(_act) else 0.0
_t1 = min(source_duration, (_act[-1] + 1)*_hop/_sr + TAIL) if len(_act) else source_duration
audio_origin, dur_audio = _t0, _t1 - _t0             # every later step works on this trimmed timeline
AUDIO = os.path.join(WORK, "extracted.wav")
wavfile.write(AUDIO, _sr, _x[int(_t0*_sr):int(_t1*_sr)]); del _x, _m
FINAL_AUDIO = os.path.join(WORK, "final_src.wav")    # same cut in full quality (stereo, 48 kHz) for the finished video
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{_t0:.4f}", "-t", f"{dur_audio:.4f}", "-i", input_path, "-vn",
                "-ac", "2", "-ar", "48000", "-acodec", "pcm_s16le", FINAL_AUDIO], check=True)
print(f"Audio: {source_duration:.2f} s in the file; using {_t0:.2f}-{_t1:.2f} s ({dur_audio:.2f} s) - silence at the ends is cut")

# ===== CELL 3 + 4b2: run Demucs & PANNs in a short-lived subprocess so PyTorch RAM is freed before fork() =====
MIX_AUDIO = AUDIO                                    # full mix
NFFT, HOP, LAG = 1024, 256, 2
sr = 44100

def load_track(a):
    """Make this 44.1 kHz mono track the one detect_notes() listens to."""
    global x, freqs, MAG, ftimes, fr
    x = a.astype(np.float32); x = x/(np.abs(x).max() + 1e-9)
    freqs, st, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP)
    MAG = np.log1p(200.0*np.abs(Z)).astype(np.float32)
    ftimes = st[LAG:] - HOP/sr
    fr = sr/HOP

def detect_notes(band=None, sens=1.0):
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
    keep = np.where(is_max & (env > avg + 0.10/sens))[0]   # every note; peaks closer than ~40 ms are one chord
    return ftimes[keep].astype(float), raw, env[keep]

_AUDIO_WORKER = r'''
import gc, json, os, random, sys
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly, stft

mix_audio, final_audio, detect_on, work_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
NFFT, HOP, LAG, sr = 1024, 256, 2, 44100
STEM_WEIGHT = dict(piano=1.0, guitar=1.0, other=1.0, bass=0.8, drums=0.8, vocals=0.6)

def detect_notes_arr(a, sens=1.0):
    xa = a.astype(np.float32); xa = xa/(np.abs(xa).max() + 1e-9)
    freqs, st, Z = stft(xa, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP)
    MAG = np.log1p(200.0*np.abs(Z)).astype(np.float32); del Z
    ftimes = st[LAG:] - HOP/sr; fr = sr/HOP
    wgt = np.where(freqs > 800, 1.5, 1.0).astype(np.float32); wgt[freqs < 150] = 0.25
    ref = maximum_filter1d(MAG, 3, axis=0)
    flux = (np.maximum(0.0, MAG[:, LAG:] - ref[:, :-LAG])*wgt[:, None]).sum(axis=0).astype(np.float64)
    del MAG, ref
    flux /= (float(np.percentile(flux, 99)) + 1e-9)
    loc = uniform_filter1d(maximum_filter1d(flux, int(2.5*fr) | 1), max(3, int(1.0*fr)), mode="nearest")
    env = flux/np.maximum(loc, 0.08)
    avg = uniform_filter1d(env, 2*int(0.12*fr) + 1, mode="nearest")
    is_max = env == maximum_filter1d(env, 2*int(0.04*fr) + 1)
    keep = np.where(is_max & (env > avg + 0.10/sens))[0]
    return ftimes[keep].astype(float)

meta = dict(follow="mix", has_follow=False, has_panns=False)

if detect_on != "mix":
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        _, w = wavfile.read(final_audio)
        w = resample_poly(w.astype(np.float32)/32768.0, 147, 160, axis=0).astype(np.float32)   # 48 k -> 44.1 k, same timeline
        if w.ndim == 1: w = np.stack([w, w], axis=1)
        wav = torch.from_numpy(np.ascontiguousarray(w.T))
        ref = wav.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Separating instruments with htdemucs_6s on {dev} ...", flush=True)
        torch.manual_seed(0); random.seed(0)   # same song -> same stems -> same video every run
        model = get_model("htdemucs_6s"); model.eval()
        with torch.no_grad():
            out = apply_model(model, ((wav - mu)/sd)[None], device=dev, shifts=1,
                              split=True, overlap=0.25, progress=True)[0]
        out = (out*sd + mu).cpu().numpy()
        stems = {n: out[i].mean(axis=0) for i, n in enumerate(model.sources)}
        del model, out, w, wav, ref
        if dev == "cuda": torch.cuda.empty_cache()

        _sr, _mix = wavfile.read(mix_audio)
        _mix = _mix.astype(np.float32)
        if _mix.ndim > 1: _mix = _mix.mean(axis=1)
        _mix_rms = float(np.sqrt(np.mean(_mix*_mix))) + 1e-9
        _M = detect_notes_arr(_mix)
        _near = lambda a, b: float(np.mean(np.abs(a[:, None] - b[None, :]).min(axis=1) < 0.05)) if len(a) and len(b) else 0.0
        _lvl, _fit, _txt = {}, {}, []
        for _n, _a in stems.items():
            _lvl[_n] = float(np.sqrt(np.mean(_a*_a)))/(_mix_rms/32768.0)
            _S = detect_notes_arr(_a) if _lvl[_n] >= 0.05 else np.zeros(0)
            _p, _r = _near(_S, _M), _near(_M, _S)
            _fit[_n] = 2*_p*_r/(_p + _r + 1e-9)*STEM_WEIGHT.get(_n, 1.0)
            _txt.append(f"{_n} {_lvl[_n]*100:.0f}% {len(_S)} notes, fit {_fit[_n]*100:.0f}")
        print(f"Full song: {len(_M)} clear hits. Stems (level, notes, how well they match those hits): " + "  ".join(_txt), flush=True)
        _best = max(_fit, key=_fit.get)
        follow = _best if _fit[_best] >= 0.5 else "mix"
        if detect_on != "auto":
            if _lvl.get(detect_on, 0.0) >= 0.05: follow = detect_on
            else: print(f"Warning: the '{detect_on}' stem is almost silent; using the automatic choice instead.", flush=True)
        meta["follow"] = follow
        if follow != "mix":
            np.save(os.path.join(work_dir, "_follow_track.npy"), np.asarray(stems[follow], dtype=np.float32))
            meta["has_follow"] = True
        del stems, _mix, _M
        gc.collect()
    except Exception as e:
        print("Warning: stem separation failed, so notes are detected on the full mix.\n ", repr(e)[:400], flush=True)

try:
    from panns_inference import SoundEventDetection, labels

    sr_, y = wavfile.read(mix_audio)
    y = y.astype(np.float32)/32768.0
    if y.ndim > 1: y = y.mean(axis=1)
    y = resample_poly(y, 32000, sr_).astype(np.float32)
    sed = SoundEventDetection(device="cpu")
    parts = np.array_split(y, max(1, round(len(y)/(32000*60))))    # ~60 s pieces keep memory low, none too short
    fw = np.concatenate([sed.inference(np.ascontiguousarray(c)[None])[0][:len(c)//320] for c in parts])
    np.save(os.path.join(work_dir, "_panns_fw.npy"), np.asarray(fw, dtype=np.float32))
    with open(os.path.join(work_dir, "_panns_labels.json"), "w", encoding="utf-8") as f:
        json.dump(list(labels), f)
    meta["has_panns"] = True
    del sed, parts, fw, y
    gc.collect()
except Exception as e:
    print("Warning: sound recognition failed, so every note gets a block and blocks follow the theme only.\n ", repr(e)[:400], flush=True)

with open(os.path.join(work_dir, "_analysis_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f)
'''

_meta = dict(follow="mix", has_follow=False, has_panns=False)
_worker_py = os.path.join(WORK, "_audio_worker.py")
_meta_json = os.path.join(WORK, "_analysis_meta.json")
_follow_npy = os.path.join(WORK, "_follow_track.npy")
_panns_npy = os.path.join(WORK, "_panns_fw.npy")
_panns_json = os.path.join(WORK, "_panns_labels.json")
try:
    for _p in (_meta_json, _follow_npy, _panns_npy, _panns_json):
        if os.path.exists(_p): os.remove(_p)
    with open(_worker_py, "w", encoding="utf-8") as _f:
        _f.write(_AUDIO_WORKER)
    _res = subprocess.run([sys.executable, _worker_py, MIX_AUDIO, FINAL_AUDIO, DETECT_ON, WORK])
    if _res.returncode == 0 and os.path.isfile(_meta_json):
        with open(_meta_json, encoding="utf-8") as _f:
            _meta = json.load(_f)
    else:
        print(f"Warning: audio analysis subprocess exited with code {_res.returncode}; falling back to full mix.")
except Exception as _e:
    print("Warning: audio analysis subprocess failed; falling back to full mix.\n ", repr(_e)[:400])

FOLLOW = _meta.get("follow", "mix")
_sr, _mix = wavfile.read(MIX_AUDIO); assert _sr == sr
_mix = _mix.astype(np.float32)
if _mix.ndim > 1: _mix = _mix.mean(axis=1)
if _meta.get("has_follow") and os.path.isfile(_follow_npy):
    load_track(np.load(_follow_npy))
else:
    FOLLOW = "mix"
    load_track(_mix)
print(f"The ball follows: {'the full song' if FOLLOW == 'mix' else FOLLOW}")
del _mix

if _meta.get("has_panns") and os.path.isfile(_panns_npy) and os.path.isfile(_panns_json):
    SND = np.load(_panns_npy)
    with open(_panns_json, encoding="utf-8") as _f:
        SND_IX = {lb: i for i, lb in enumerate(json.load(_f))}
else:
    SND, SND_IX = None, {}

for _p in (_worker_py, _meta_json, _follow_npy, _panns_npy, _panns_json):
    try:
        if os.path.exists(_p): os.remove(_p)
    except OSError:
        pass
gc.collect()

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
        ok &= (music[fi] >= TUNE_MUSIC) & (music[fi] >= talk[fi])   # TUNE_MUSIC is set below, before the first call
    return ok
# ---------- 4b3b. auto settings: measured from this song unless settings.py pins a number ----------
SONG_S = len(x)/sr
if TUNE_MUSIC is None: TUNE_MUSIC = float(np.clip(0.5*np.median(music), 0.02, 0.10)) if SND is not None else 0.10
for NOTE_SENSITIVITY in ([NOTE_SENSITIVITY] if NOTE_SENSITIVITY else (1.0, 1.6, 2.5)):
    tk, _, tstr = detect_notes(sens=NOTE_SENSITIVITY); ok = tune_ok(tk)
    if ok.sum() >= 1.5*SONG_S: break                   # quiet or sparse song: look harder until there are ~1.5 notes/s
if not ok.all(): print(f"{int((~ok).sum())} of {len(ok)} notes fall where no tune plays, so rails carry the ball there.")
tk, tstr = tk[ok], tstr[ok]
RAW_RATE = len(tk)/SONG_S

def thin_notes(tk, strength, rate):
    """Strongest notes first; the smallest spacing that leaves at most `rate` notes per second (never below 100 ms)."""
    from bisect import bisect_left, insort
    order = np.argsort(-strength)
    def pick(mg):
        kept = []
        for i in order:
            j = bisect_left(kept, tk[i])
            if (j == 0 or tk[i] - kept[j-1] >= mg) and (j == len(kept) or kept[j] - tk[i] >= mg): insort(kept, tk[i])
        return kept
    lo, hi = 0.10, 1.0                                  # two bounces closer than 100 ms cannot be seen apart
    if len(pick(lo)) <= rate*SONG_S: return pick(lo), lo
    for _ in range(18):
        mid = 0.5*(lo + hi)
        if len(pick(mid)) > rate*SONG_S: lo = mid
        else: hi = mid
    return pick(hi), hi
_kept, MIN_GAP = thin_notes(tk, tstr, NOTE_RATE)
onsets = sorted(max(0.0, float(t) + SYNC_OFFSET) for t in _kept)
_g = np.diff(onsets); _g = _g[_g < 0.75]                # hops only (longer gaps become rails)
GAP_TYP = float(np.median(_g)) if len(_g) else 0.3
if TWO_BALL_MIN is None: TWO_BALL_MIN = float(np.clip(0.15*RAW_RATE/2.5, 0.15, 0.40))
if GRAV is None: GRAV = float(np.clip(2*3.5*28.0/GAP_TYP**2, 2800, 1.8*2800))   # never floatier than the tuned 2800
if VY_BOUNCE is None: VY_BOUNCE = 220.0*float(np.sqrt(GRAV/2800.0))
if INSTR_HOLD is None: INSTR_HOLD = float(np.clip(12*GAP_TYP, 3.0, 6.0))   # about a phrase: no mid-phrase family flicker
print(f"Auto settings: {RAW_RATE:.1f} notes/s found (sensitivity {NOTE_SENSITIVITY}) -> {len(onsets)/SONG_S:.1f} kept "
      f"(min gap {MIN_GAP*1000:.0f} ms) | typical gap {GAP_TYP:.2f} s | GRAV {GRAV:.0f} VY {VY_BOUNCE:.0f} | "
      f"TUNE_MUSIC {TUNE_MUSIC:.2f} | TWO_BALL_MIN {TWO_BALL_MIN:.2f} | INSTR_HOLD {INSTR_HOLD:.1f} s")
assert all(b - a >= MIN_GAP - 1e-9 for a, b in zip(_kept, _kept[1:])) and len(onsets) <= max(len(tk), NOTE_RATE*SONG_S + 1)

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
    sal_thr = 0.42 if A.two_balls else 0.6             # catch softer left-hand accompaniment when --two-balls is requested
    for _ in range(4):
        sal = np.zeros(len(P_F0))
        for h in range(1, 7):
            bi = np.round(h*P_F0/P_FB).astype(int); okb = bi < len(new) - 2
            v = np.zeros(len(P_F0)); v[okb] = np.maximum.reduce([new[bi[okb] + d] for d in (-1, 0, 1)])
            sal += v*0.8**(h - 1)
        j = int(np.argmax(sal))
        if out and (sal[j] <= 0 or sal[j] < sal_thr*out[0][1]): break
        out.append((int(P_MIDI[j]), float(sal[j])))
        for h in range(1, 12):
            b = int(round(h*P_F0[j]/P_FB))
            if b < len(new): new[max(0, b - 2):b + 3] = 0
    return [m for m, _ in out]

def write_hit_mix(source_path, output_path, events, duration, sample_rate=48000):
    """Mix a short piano/chime voice at every planned physical block collision."""
    from scipy.signal import resample_poly
    sr0, src = wavfile.read(source_path)
    if np.issubdtype(src.dtype, np.integer):
        src = src.astype(np.float32)/float(np.iinfo(src.dtype).max)
    else:
        src = src.astype(np.float32)
    if src.ndim == 1: src = np.repeat(src[:, None], 2, axis=1)
    elif src.shape[1] > 2: src = src[:, :2]
    if sr0 != sample_rate:
        from math import gcd
        g0 = gcd(sr0, sample_rate)
        src = resample_poly(src, sample_rate//g0, sr0//g0, axis=0).astype(np.float32)
    nout = max(1, int(round(duration*sample_rate)))
    if len(src) < nout:
        missing = nout-len(src)
        if len(src):
            repeats = int(np.ceil(missing/len(src)))
            src = np.concatenate([src, np.tile(src, (repeats, 1))[:missing]], axis=0)
        else:
            src = np.zeros((nout, 2), np.float32)
    else: src = src[:nout]
    mix = src.copy()
    life = min(0.95, max(0.5, duration))
    scale = sample_rate
    for t0, midi, pan in events:
        i0 = int(round(t0*scale))
        if i0 < 0 or i0 >= nout: continue
        n = min(int(life*scale), nout-i0)
        t = np.arange(n, dtype=np.float32)/sample_rate
        f0 = 440.0*2.0**((float(midi)-69.0)/12.0)
        env = (1.0 - np.exp(-t/0.003))*np.exp(-t/0.42)
        # Inharmonic upper partials give the note a soft piano/chime attack.
        voice = np.zeros(n, np.float32)
        for ratio, amp, decay in ((1.0, 1.0, 1.0), (2.01, 0.42, 1.55),
                                  (3.92, 0.19, 2.0), (6.14, 0.08, 2.6)):
            voice += amp*np.sin(2*np.pi*f0*ratio*t)*np.exp(-t*decay)
        voice = (voice*env*0.105).astype(np.float32)
        p = float(np.clip(pan, -1.0, 1.0))
        gains = (np.sqrt((1.0-p)*0.5), np.sqrt((1.0+p)*0.5))
        mix[i0:i0+n, 0] += voice*gains[0]
        mix[i0:i0+n, 1] += voice*gains[1]
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98: mix *= 0.98/peak
    wavfile.write(output_path, sample_rate, np.round(np.clip(mix, -1, 1)*32767).astype(np.int16))
    return len(events)

VOICES = None
PITCH_EVENTS = [(float(t), note_pitches(float(t - SYNC_OFFSET))) for t in onsets]
if len(onsets) >= 20 or (A.two_balls and len(onsets) >= 6):
    _P = [p for _, p in PITCH_EVENTS]
    _main = np.array([p[0] for p in _P]); SPLIT_MIDI = float(np.median(_main)); _low = _main < SPLIT_MIDI
    _two = np.array([any(abs(m - p[0]) >= 12 and ((m < SPLIT_MIDI) != (p[0] < SPLIT_MIDI)) for m in p[1:]) for p in _P])
    _on = np.array(onsets)
    if A.two_balls:                                     # always split into two balls when --two-balls is explicitly selected
        _left = _on[_low | _two]
        _right = _on[~_low | _two]
        if len(_left) < 2 or len(_right) < 2:           # fallback if most main pitches tie at the median
            _left, _right = _on[::2], _on[1::2]
        VOICES = (list(_left), list(_right))
    print(f"Two-hand notes: {_two.mean():.0%} (split at MIDI {SPLIT_MIDI:.0f}) -> "
          + (f"two balls: {len(VOICES[0])} low notes left, {len(VOICES[1])} high notes right"
             + ("" if _two.mean() >= TWO_BALL_MIN else f" (forced by --two-balls; below auto threshold {TWO_BALL_MIN:.0%})")
             if VOICES else "one ball"))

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
    peak = (d == maximum_filter1d(d, 4*h + 1)) & (d > 0)
    k = max(1, int(round(n*1024/sr_/15.0)))                       # auto: about one family change per 15 s, never on changes under 2 dB
    thr = SECTION_DB or (max(2.0, float(np.sort(d[peak])[-k]) - 1e-6) if peak.sum() >= k else 2.0)
    print(f"Section threshold: {thr:.1f} dB")
    cut = np.where((d > thr) & peak)[0]
    reps, labs = [], []
    loud = bands.sum(0).mean()
    for i0, i1 in zip(np.r_[0, cut], np.r_[cut, n]):
        if bands[:, i0:i1].sum(0).mean() < 0.02*loud: labs.append(-1); continue   # near-silent: no sound of its own
        s = shape(bands[:, i0:i1].mean(1))
        dist = [float(np.sqrt(((s - r)**2).mean())) for r in reps]
        if dist and min(dist) < thr: labs.append(int(np.argmin(dist)))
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
    imin = INSTR_MIN or float(np.clip(0.5*np.percentile(sc.max(1), 90), 0.05, 0.20))   # auto: relative to this song's clear instrument moments
    out, cur, since = [], None, -1e9
    for t in times:
        s = sc[min(len(sc) - 1, max(0, int(t*100)))]; j = int(np.argmax(s))
        want = fams[j] if s[j] >= imin else None
        if want != cur and t - since >= INSTR_HOLD: cur, since = want, t
        out.append(cur)
    return out
