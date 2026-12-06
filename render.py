#!/usr/bin/env python3
"""Marble-ball physics video renderer (CPU/GPU).
Usage: python render.py SOURCE out.mp4 [--detect-on piano|other|mix] [--width 1080] [--fps 60] [--watermark TEXT]
SOURCE = local audio/video file, or a public video URL (Facebook etc., via yt-dlp)."""
import argparse, os, sys, glob, subprocess
ap=argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("output")
ap.add_argument("--detect-on",default="piano",choices=["piano","other","mix"])
ap.add_argument("--width",type=int,default=1080); ap.add_argument("--fps",type=int,default=60)
ap.add_argument("--watermark",default="Akash Maurya"); ap.add_argument("--workdir",default="/tmp/work")
A=ap.parse_args()
WORK=A.workdir; os.makedirs(WORK,exist_ok=True)
# ===== CELL 1: Settings + source (Facebook link or upload) =====
SOURCE_URL       = A.source if A.source.startswith(("http://","https://")) else ""
DETECT_ON        = A.detect_on
WATERMARK        = A.watermark
VIDEO_WIDTH      = A.width
FPS              = A.fps
SYNC_OFFSET      = 0.0     # seconds; hits look late -> try -0.03, look early -> try +0.03
NOTE_SENSITIVITY = 1.0     # above 1 = more notes get a block, below 1 = fewer, default=1.0
MIN_NOTE_GAP     = 0.16     # seconds; shortest time between two blocks, default=0.16
WALL_TILES       = True    # faint tile lines so the motion is visible; False = flat wall
CAM_PITCH_DEG    = 12.0    # 0 = perfectly straight-on, larger = more from above
GRAV             = 2800.0  # gravity, px/s^2 (scale: ball radius = 28 px)
VY_BOUNCE        = 220.0   # upward speed after a normal hit, px/s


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
dur_audio = float(subprocess.check_output(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "default=nw=1:nk=1", AUDIO]).decode().strip())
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


# ===== CELL 4: Notes -> exact ball path (random planks, ladder rails for pauses, camera) =====
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, maximum_filter1d

W = int(VIDEO_WIDTH)//4*4
H = int(round(W*16/9/2))*2
DUR = dur_audio
N_FRAMES = int(np.floor(DUR*FPS))

# ---------- 4a. note detection (adapts to quiet and loud passages) ----------
sr, x = wavfile.read(AUDIO)
x = x.astype(np.float32)
if x.ndim > 1: x = x.mean(axis=1)
x /= (np.abs(x).max() + 1e-9)
NFFT, HOP, LAG = 1024, 256, 2
freqs, st, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP)
mag = np.log1p(200.0*np.abs(Z)).astype(np.float32); del Z
wgt = np.where(freqs > 800, 1.5, 1.0).astype(np.float32); wgt[freqs < 150] = 0.25
ref = maximum_filter1d(mag, 3, axis=0)
flux = (np.maximum(0.0, mag[:, LAG:] - ref[:, :-LAG])*wgt[:, None]).sum(axis=0).astype(np.float64)
del mag, ref
ftimes = st[LAG:] - HOP/sr
fr = sr/HOP
flux /= (np.percentile(flux, 99) + 1e-9)
loc = uniform_filter1d(maximum_filter1d(flux, int(2.5*fr) | 1), max(3, int(1.0*fr)), mode='nearest')
env = flux/np.maximum(loc, 0.08)                       # loudness-normalised note strength
avg = uniform_filter1d(env, 2*int(0.12*fr) + 1, mode='nearest')
is_max = env == maximum_filter1d(env, 2*int(0.04*fr) + 1)
cand = np.where(is_max & (env > avg + 0.10/NOTE_SENSITIVITY))[0]
blocked = np.zeros(len(env), bool); keep = []; gapf = int(MIN_NOTE_GAP*fr)
for i in cand[np.argsort(-env[cand])]:                 # strongest notes win when two are too close
    if not blocked[i]:
        keep.append(i); blocked[max(0, i - gapf):i + gapf + 1] = True
onsets = sorted(float(ftimes[i]) + SYNC_OFFSET for i in keep)

# ---------- 4b. constants ----------
BALL_R = 0.13
M      = BALL_R/28.0
g, vy  = GRAV*M, VY_BOUNCE*M
G      = np.array([0.0, 0.0, -g])
Yv     = np.array([0.0, 1.0, 0.0])
PLANK_T, ROD_R, WALL_Y = 0.055, 0.012, 0.75
RAIL_R, RAIL_HALF = 0.012, 0.08
RAIL_H = float(np.sqrt((BALL_R + RAIL_R)**2 - RAIL_HALF**2))
KROLL  = 5.0/7.0
GAP_RAIL, MAX_RAIL_GAP = 1.0, 2.6
DROP_MIN = 0.25
DROP_MAX = max(DROP_MIN + 0.1, 0.5*g*0.75**2 - vy*0.75)
HARD_V, HSPEED, XLIM, TOL = 550*M, 1.5, 1.6, 0.004
HFOV, CAM_D = 43.6, 4.6
FOCAL = (W/2)/np.tan(np.radians(HFOV/2))
PALETTE = [(90,106,176), (47,95,196), (26,181,192), (60,80,150), (38,52,130), (26,30,46)]

# ---------- 4c. hit schedule ----------
real = [o for o in onsets if 0.12 <= o <= DUR - 0.05]
if not real: real = list(np.arange(0.5, max(0.6, DUR - 0.1), 0.5))
hits = []
if real[0] > 0.6: hits.append((0.2, False))
hits += [(o, True) for o in real]
hits.append((DUR + 1.0, False))
tmp = [hits[0]]
for tb, ab in hits[1:]:
    ta = tmp[-1][0]; gap = tb - ta
    if gap > MAX_RAIL_GAP:                              # very long pause -> several rails
        m = int(np.ceil(gap/MAX_RAIL_GAP))
        tmp += [(ta + k*gap/m, False) for k in range(1, m)]
    tmp.append((tb, ab))
hits = tmp
T = [h[0] for h in hits]

# ---------- 4d. geometry helpers ----------
def drop_for(dt): return float(np.clip(0.5*g*dt*dt - vy*dt, DROP_MIN, DROP_MAX))

def fl_pts(p0, v0, dt):
    tt = np.linspace(0.0, dt, max(4, int(dt*240) + 2))[:, None]
    return p0 + v0*tt + 0.5*G*tt*tt

def box_sdf(p, c, Rm, half):
    q = np.abs((p - c) @ Rm) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)

def clearance(p, ob):
    d = 1e9
    if 'c' in ob:
        d = float(box_sdf(p, ob['c'], ob['Rm'], ob['half']).min())
    for an in ob['anchors']:
        yy = np.clip(p[:, 1], an[1], WALL_Y)
        d = min(d, float((np.sqrt((p[:, 0]-an[0])**2 + (p[:, 2]-an[2])**2 + (p[:, 1]-yy)**2) - ROD_R).min()))
    if 'body' in ob:
        q = ob['body']
        d = min(d, float(np.sqrt(((p[:, None, :] - q[None, :, :])**2).sum(-1)).min()) - RAIL_R)
    return d

rng = np.random.default_rng(11)

def make_plank(Pc, vin, vout, audible, t, k, small=False):
    dv = vout - vin
    n = dv/np.linalg.norm(dv)                           # plank normal = direction of the velocity change
    a = np.cross(Yv, n); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    bridge = (k % 9 == 8) and not small
    L = 0.92 if bridge else float(rng.uniform(0.36, 0.50) if small else rng.uniform(0.46, 0.72))
    rgb = PALETTE[5] if bridge else PALETTE[int(rng.integers(0, 5))]
    Dp = float(rng.uniform(0.34, 0.40))
    c = Pc - n*(BALL_R + PLANK_T/2) + a*float(rng.uniform(-0.2, 0.2))*L
    base = c - n*(PLANK_T/2) + b*(Dp/2 - 0.03)
    return dict(c=c, a=a, b=b, n=n, L=L, D=Dp, rgb=rgb, t=t, audible=audible, vn=0.0,
                Rm=np.stack([a, b, n], axis=1), half=np.array([L, Dp, PLANK_T])/2,
                anchors=[base + a*0.3*L, base - a*0.3*L])

def make_rail(Ps, vin, sd, tr):
    s0 = float(np.clip(0.30/tr, 0.10, 0.30))*float(rng.uniform(0.85, 1.15)); s1 = 0.25*s0
    tau0 = np.array([sd, 0.0, -s0]); tau0 /= np.linalg.norm(tau0)
    v0 = float(np.clip(np.dot(vin, tau0), 0.7, 1.6))
    def build(Lx):
        xs = np.linspace(0.0, Lx, max(16, int(Lx/0.02)))
        zs = -(s0*xs + (s1 - s0)*xs**2/(2*Lx))
        v = np.sqrt(v0*v0 + 2*KROLL*g*(-zs))
        ds = np.hypot(np.diff(xs), np.diff(zs))
        tc = np.concatenate([[0.0], np.cumsum(ds/(0.5*(v[1:] + v[:-1])))])
        return xs, zs, v, tc
    lo, hi = 0.1, 15.0
    for _ in range(40):                                 # rail length that gives exactly the roll time needed
        mid = 0.5*(lo + hi)
        if build(mid)[3][-1] < tr: lo = mid
        else: hi = mid
    xs, zs, v, tc = build(hi)
    pts = np.stack([Ps[0] + sd*xs, np.full_like(xs, Ps[1]), Ps[2] + zs], axis=1)
    slope = -(s0 + (s1 - s0)*xs/xs[-1])
    tau = np.stack([np.full_like(xs, sd), np.zeros_like(xs), slope], axis=1)
    tau /= np.linalg.norm(tau, axis=1, keepdims=True)
    nup = np.stack([-sd*tau[:, 2], np.zeros_like(xs), np.abs(tau[:, 0])], axis=1)
    cl = pts - nup*RAIL_H
    cl = np.vstack([cl[0] - tau[0]*np.array([0.18, 0.12, 0.06])[:, None], cl])
    front = cl.copy(); front[:, 1] -= RAIL_HALF
    back = cl.copy();  back[:, 1] += RAIL_HALF
    ns = max(3, int(round(xs[-1]/0.22)) + 1)            # one rung every ~22 cm -> ladder look
    sidx = np.unique(np.linspace(2, len(cl) - 2, ns).astype(int))
    return dict(pts=pts, tc=tc, om=np.cross(nup, tau*v[:, None])/BALL_R, ve=v[-1]*tau[-1],
                front=front, back=back, sidx=sidx, body=np.vstack([front[::2], back[::2]]),
                anchors=[back[j] - np.array([0.0, 0.0, 0.02]) for j in sidx])

# ---------- 4e. sequential planner (every hop is checked before it is accepted) ----------
tfall = max(0.45, T[0] + 0.05)
P = np.zeros(3); vin = G*tfall
start = P - 0.5*G*tfall**2
segs = [dict(kind='f', t0=T[0] - tfall, t1=T[0], p0=start, v0=np.zeros(3), om=np.zeros(3))]
chunks = [fl_pts(start, np.zeros(3), tfall)]
obs, planks, rails = [], [], []
side, n_clip = 1.0, 0

def attempt_gap(i, P, vin, pref, k):
    ta, tb = T[i], T[i+1]; gap = tb - ta
    widen = 1.0 + 0.07*k
    parts = []
    if gap < GAP_RAIL:                                              # ---- normal hop ----
        small = gap < 0.25
        sd = pref if k % 3 != 2 else -pref
        step = sd*max(0.34 if small else 0.42, HSPEED*float(rng.uniform(0.6, 1.3))*min(gap, 0.7))*widen
        Pn = np.array([P[0] + step, float(np.clip(rng.normal(0, 0.02), -0.04, 0.04)),
                       P[2] - drop_for(gap)*float(rng.uniform(0.9, 1.12))])
        vout = (Pn - P - 0.5*G*gap*gap)/gap
        pk = make_plank(P, vin, vout, hits[i][1], ta, i, small)
        F = fl_pts(P, vout, gap)
        parts.append(clearance(F, pk) - (BALL_R - TOL))
        parts += [clearance(F, ob) - (BALL_R + 0.01) for ob in obs]
        parts += [clearance(ch, pk) - (BALL_R - TOL) for ch in chunks]
        res = dict(pk=pk, rail=None, chunks=[F], Pn=Pn, vin=vout + G*gap, sd=sd,
                   segs=[dict(kind='f', t0=ta, t1=tb, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6)])
    else:                                                           # ---- hop -> rail -> hop ----
        sd0 = -float(np.sign(P[0])) if abs(P[0]) > 0.3 else pref
        sd = sd0 if k % 4 != 3 else -sd0
        f_lo, f_hi = (0.22, 0.28) if gap < 1.4 else (0.30, 0.36)
        tf1 = float(rng.uniform(f_lo, f_hi)); tf2 = float(rng.uniform(f_lo, f_hi))
        Ps = np.array([P[0] + sd*float(rng.uniform(0.5, 0.8))*widen, P[1],
                       P[2] - drop_for(tf1)*float(rng.uniform(1.0, 1.3))])
        vout = (Ps - P - 0.5*G*tf1*tf1)/tf1
        pk = make_plank(P, vin, vout, hits[i][1], ta, i)
        F1 = fl_pts(P, vout, tf1)
        rl = make_rail(Ps, vout + G*tf1, sd, gap - tf1 - tf2)
        t_r0 = ta + tf1; t_r1 = t_r0 + rl['tc'][-1]; tf2 = tb - t_r1
        F2 = fl_pts(rl['pts'][-1], rl['ve'], tf2)
        RP = rl['pts'][::4]
        parts += [clearance(F1, pk) - (BALL_R - TOL), clearance(F1, rl) - (BALL_R - TOL),
                  clearance(F2, rl) - (BALL_R - TOL), clearance(F2, pk) - (BALL_R + 0.01),
                  clearance(RP, pk) - (BALL_R + 0.01),
                  float(box_sdf(rl['body'], pk['c'], pk['Rm'], pk['half']).min()) - 0.03]
        for ob in obs:
            parts += [clearance(F1, ob) - (BALL_R + 0.01), clearance(F2, ob) - (BALL_R + 0.01),
                      clearance(RP, ob) - (BALL_R + 0.01)]
            if 'c' in ob: parts.append(float(box_sdf(rl['body'], ob['c'], ob['Rm'], ob['half']).min()) - 0.03)
        for ch in chunks:
            parts += [clearance(ch, pk) - (BALL_R - TOL), clearance(ch, rl) - (BALL_R + 0.01)]
        res = dict(pk=pk, rail=rl, chunks=[F1, RP, F2], Pn=F2[-1], vin=rl['ve'] + G*tf2, sd=sd,
                   segs=[dict(kind='f', t0=ta, t1=t_r0, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6),
                         dict(kind='r', t0=t_r0, t1=t_r1, tc=rl['tc'], pts=rl['pts'], om=rl['om']),
                         dict(kind='f', t0=t_r1, t1=tb, p0=rl['pts'][-1], v0=rl['ve'], om=rl['om'][-1])])
    if not (np.dot(vin, pk['n']) < -0.2 and np.dot(vout, pk['n']) > 0.1): parts.append(-1.0)
    res['clr'] = min(parts)
    return res

for i in range(len(hits) - 1):
    if P[0] > XLIM: pref = -1.0
    elif P[0] < -XLIM: pref = 1.0
    else: pref = -side if rng.random() < 0.65 else side
    best = None
    for k in range(40):
        res = attempt_gap(i, P, vin, pref, k)
        if best is None or res['clr'] > best['clr']: best = res
        if res['clr'] >= 0: break
    if best['clr'] < 0: n_clip += 1
    pk = best['pk']; pk['vn'] = float(-np.dot(vin, pk['n']))
    planks.append(pk); obs.append(pk)
    if best['rail'] is not None:
        rails.append(best['rail']); obs.append(best['rail'])
    segs += best['segs']; chunks += best['chunks']
    obs, chunks = obs[-8:], chunks[-6:]
    P, vin, side = best['Pn'], best['vin'], best['sd']
planks.append(make_plank(P, vin, np.array([-0.4*vin[0], 0.0, 1.0]), False, T[-1], len(hits) - 1))

def eval_path(tt):
    pos = np.zeros((len(tt), 3)); om = np.zeros((len(tt), 3))
    for s in segs:
        i0, i1 = np.searchsorted(tt, [s['t0'], s['t1']])
        if i1 <= i0: continue
        d = tt[i0:i1] - s['t0']
        if s['kind'] == 'f':
            pos[i0:i1] = s['p0'] + s['v0']*d[:, None] + 0.5*G*(d*d)[:, None]
            om[i0:i1] = s['om']
        else:
            for j in range(3):
                pos[i0:i1, j] = np.interp(d, s['tc'], s['pts'][:, j])
                om[i0:i1, j] = np.interp(d, s['tc'], s['om'][:, j])
    return pos, om

# ---------- 4f. per-frame ball, spin, squash ----------
tf = np.arange(N_FRAMES)/FPS
ball, omega = eval_path(tf)
squash = np.zeros((N_FRAMES, 4)); nsq = max(2, int(round(0.066*FPS)))
for pk in planks:
    if pk['vn'] > HARD_V:
        f0 = int(np.ceil(pk['t']*FPS - 1e-6))
        for f in range(f0, f0 + nsq):
            if 0 <= f < N_FRAMES: squash[f] = [1.0, *pk['n']]

# ---------- 4g. camera: front-on, follows a smoothed path so the ball moves in frame ----------
viewW, viewH = W/FOCAL*CAM_D, H/FOCAL*CAM_D
for sc in (1.0, 0.75, 0.55, 0.4, 0.3, 0.2):
    fx_ = gaussian_filter1d(ball[:, 0], 0.55*sc*FPS, mode='nearest')
    fz_ = gaussian_filter1d(ball[:, 2], 0.32*sc*FPS, mode='nearest')
    dx_, dz_ = ball[:, 0] - fx_, ball[:, 2] - fz_
    if np.abs(dx_).max() < 0.36*viewW and dz_.max() < 0.30*viewH and dz_.min() > -0.40*viewH: break
yaw  = 0.06*np.sin(2*np.pi*tf/11.0) + 0.03*np.sin(2*np.pi*tf/4.7 + 1.0)
pit  = np.radians(CAM_PITCH_DEG) + 0.02*np.sin(2*np.pi*tf/9.0 + 0.5)
roll = 0.03*np.sin(2*np.pi*tf/8.3) + 0.012*np.sin(2*np.pi*tf/3.1 + 1.0)
fwd  = np.stack([np.sin(yaw)*np.cos(pit), np.cos(yaw)*np.cos(pit), -np.sin(pit)], axis=1)
cam  = np.stack([fx_, np.zeros_like(fx_), fz_], axis=1) - fwd*CAM_D

# ---------- 4h. watermark positions on the wall ----------
wm_width = 0.70*W/FOCAL*(CAM_D + WALL_Y)
wms = []
if WATERMARK.strip():
    z = ball[:, 2].max() - 3.0
    while z > ball[:, 2].min() - 6.0:
        k = int(np.argmin(np.abs(ball[:, 2] - z)))
        wms.append((float(fx_[k]), float(z))); z -= 3000*M

print(f"{len(real)} notes ({len(real)/DUR:.1f} per second) | {len(rails)} rails | {DUR:.1f} s | "
      f"{N_FRAMES} frames at {W}x{H}, {FPS} fps | hops that still clip: {n_clip}")
# ===== CELL 5: Render (OpenCV, all CPU cores) + original audio -> final Instagram video =====
# V5 look: blackish studio wall with a spotlight gradient that follows the ball, coloured light
# spill from hit planks, gradient planks (gunmetal until hit) and a small dust burst on every hit.
import cv2, numpy as np, subprocess, time, os, matplotlib
import multiprocessing as mp
from PIL import Image, ImageDraw, ImageFont, ImageFilter
try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(s,*a,**k): pass
        def __enter__(s): return s
        def __exit__(s,*a): pass
        def update(s,n=1): pass

OUT  = os.path.abspath(A.output)
S    = W/1080.0
BGc  = np.array([206, 210, 224], np.float32)        # only used for the marble's rim reflection now
TILE_W, TILE_H = 0.84, 0.42
TILE_LIFT = 8                                       # how much lighter the tile lines are than the wall
PPX, PPY = W/2.0, 0.45*H
SUNv = np.array([0.45, 0.62, -0.64]); SUNv /= np.linalg.norm(SUNv)
SHIFT, SUB, AA = 4, 16, cv2.LINE_AA
HW, HH, QW, QH = W//2, H//2, W//4, H//4
TH2  = max(1, int(round(2*S)))

# ---------- V5 studio background (blackish wall + spotlight + light spill) ----------
BG_BASE, BG_SPOT = 28.0, 30.0                       # wall brightness: base + spotlight peak (V5 values)
BG_TINT   = np.array([1.05, 1.02, 1.12], np.float32)   # V5 tint, converted BGR -> RGB
SPOT_SIG  = 150.0*S                                 # spotlight radius (quarter-res pixels, as in V5)
SPILL_SIG = 58.0*S                                  # light-spill radius around each hit plank
SHADOW_K  = 0.55                                    # full shadow darkens the wall by 55 %
SH_LUT = np.round(255.0*(1.0 - SHADOW_K*np.arange(256)/255.0)).astype(np.uint8)
QX = np.arange(QW, dtype=np.float32); QY = np.arange(QH, dtype=np.float32)

def fx(p, s=1.0): return np.round(np.asarray(p, np.float64)*s*SUB).astype(np.int32)
def to_wall(X): return X + ((WALL_Y - X[..., 1])/SUNv[1])[..., None]*SUNv
def cam_axes(f, rl):
    r = np.cross(f, [0.0, 0.0, 1.0]); r = r/np.linalg.norm(r)
    u = np.cross(r, f); c, s = np.cos(rl), np.sin(rl)
    return c*r + s*u, -s*r + c*u
def proj(X, C, f, r, u):
    d = X - C; z = d @ f; zs = np.maximum(z, 1e-3)
    return np.stack([PPX + FOCAL*(d @ r)/zs, PPY - FOCAL*(d @ u)/zs], -1), z
def onscreen(q, m=60):
    return q[:, 0].max() > -m and q[:, 0].min() < W + m and q[:, 1].max() > -m and q[:, 1].min() < H + m

# ---------- static plank geometry ----------
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
FACES = np.array([(4, 5, 7, 6), (0, 1, 3, 2), (2, 3, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (0, 2, 6, 4)])
FACE_IDX = [np.array(f) for f in FACES]
TOP = 4
pc = np.array([p["c"] for p in planks]); pa = np.array([p["a"] for p in planks])
pb = np.array([p["b"] for p in planks]); pn = np.array([p["n"] for p in planks])
half = np.array([p["half"] for p in planks])
Rm = np.stack([pa, pb, pn], axis=2)
corners = pc[:, None, :] + np.einsum('nij,nkj->nki', Rm, SIGNS[None]*half[:, None, :])
fnorm = np.stack([pa, -pa, pb, -pb, pn, -pn], axis=1)
fcent = corners[:, FACES, :].mean(axis=2)
anch = np.array([p["anchors"] for p in planks]); feet = anch.copy(); feet[..., 1] = WALL_Y
anch_w, corn_w = to_wall(anch), to_wall(corners)
hit_t = np.array([p["t"] for p in planks]); aud = np.array([p["audible"] for p in planks])
pz = pc[:, 2]
spill_w = pc.copy(); spill_w[:, 1] = WALL_Y          # point on the wall behind each plank
NP_ = len(planks)

# ---------- V5 gradient palette (converted BGR -> RGB): (gradient start, gradient end, glow) ----------
GRAD_PALETTE = np.array([
    [(255, 195,  35), (225, 135,  25), (255, 210,  50)],   # polished gold -> amber
    [( 45, 205, 255), ( 50, 105, 230), ( 70, 215, 255)],   # electric cyan -> sapphire
    [(255, 200,  40), (235, 125,  35), (255, 215,  55)],   # warm gold -> bronze
    [(245,  75, 195), (205,  45, 135), (255,  90, 210)],   # luminous violet -> magenta
    [(255, 210,  45), (230, 145,  30), (255, 220,  60)],   # sunburst gold -> topaz
    [(110, 230,  95), ( 45, 180, 155), (130, 245, 115)],   # mint emerald -> teal
], np.float32)
pal_i = np.arange(NP_) % len(GRAD_PALETTE)                 # same cycling order as V5
GC1, GC2, GGL = GRAD_PALETTE[pal_i, 0], GRAD_PALETTE[pal_i, 1], GRAD_PALETTE[pal_i, 2]

def _f3(*v): return np.array(v, np.float32)
def _tup(c): return tuple(float(v) for v in c)
EDGE_UNLIT = (118.0, 104.0, 95.0)
# style = (colour 1, colour 2, edge colour, gloss strength) for top, front, side, underside
UNLIT_STYLE = (
    (_f3(110, 96, 88), _f3(68, 58, 52), (186.0, 168.0, 155.0), 0.28),
    (_f3( 82, 70, 64), _f3(46, 38, 34), EDGE_UNLIT, 0.20),
    (_f3( 94, 82, 74), _f3(52, 44, 40), EDGE_UNLIT, 0.12),
    (_f3( 56, 48, 44), _f3(36, 30, 28), EDGE_UNLIT, 0.00),
)
FKIND = (2, 2, 2, 1, 0, 3)          # box face index -> style index (ends, ends, back, front, top, underside)

def plank_style(gi, is_lit, fl):
    """V5 block colouring: gunmetal before the hit, glowing gradient (+flash) after it."""
    if not is_lit:
        return UNLIT_STYLE
    c1, c2 = GC1[gi], GC2[gi]
    eb = _tup(np.minimum(255, c1 + 95))
    return (
        (np.minimum(255, c1 + 65 + 65*fl),   np.minimum(255, c2 + 35 + 45*fl),   (255.0, 255.0, 255.0), 0.38 + 0.24*fl),
        (np.minimum(255, c1*0.95 + 35*fl),   np.minimum(255, c2*0.72 + 20*fl),   eb, 0.26 + 0.16*fl),
        (np.minimum(255, c2*0.88 + 25*fl),   c2*0.62,                            eb, 0.12),
        (c2*0.50,                            c2*0.36,                            eb, 0.00),
    )

def grad_face(frame, pts, c1, c2, edge, gloss):
    """V5 draw_gradient_3d_face: diagonal c1->c2 blend + gloss band, clipped to the face polygon."""
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 1); x1 = min(W - 1, int(np.ceil(pts[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 1); y1 = min(H - 1, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0: return
    rw, rh = x1 - x0 + 1, y1 - y0 + 1
    mask = np.zeros((rh, rw), np.uint8)
    cv2.fillConvexPoly(mask, fx(pts - [x0, y0]), 255, AA, SHIFT)
    if not mask.any(): return
    ty = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None]
    tx = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :]
    blend = np.clip(ty*0.60 + tx*0.40, 0.0, 1.0)[..., None]
    sheen = (np.exp(-((ty - 0.18)**2)/(2.0*0.12**2))*(1.0 - 0.3*tx)*gloss*255.0)[..., None]
    grad = np.clip(c1*(1.0 - blend) + c2*blend + sheen, 0, 255)
    a = mask.astype(np.float32)[..., None]/255.0
    roi = frame[y0:y1+1, x0:x1+1]
    roi[:] = (grad*a + roi*(1.0 - a)).astype(np.uint8)
    cv2.polylines(frame, [fx(pts)], True, edge, 1, AA, SHIFT)

# ---------- V5 impact dust (closed-form per frame, so it is identical at any FPS) ----------
DU        = BALL_R/35.0                 # V5 world unit -> metres (V5 ball radius was 35)
N_DUST    = 14
DUST_LIFE = 1.0/(0.036*60.0)            # V5 faded 0.036 per frame at 60 fps -> ~0.46 s
DUST_G    = np.array([0.0, 0.0, -480.0*DU])
DUST_COL  = np.minimum(255.0, GGL + 70.0)               # V5: glow colour brightened by 70
drng = np.random.default_rng(2026)
hit_pos, _ = eval_path(hit_t)                           # ball centre at each hit
contact = hit_pos - pn*BALL_R                           # point where the ball touches the plank
d_ang = drng.uniform(0.0, 2*np.pi, (NP_, N_DUST))
d_spd = drng.uniform(90.0, 240.0, (NP_, N_DUST))*DU
DUST_V = np.stack([np.cos(d_ang)*d_spd,
                   drng.uniform(-60.0, 60.0, (NP_, N_DUST))*DU,
                   np.abs(np.sin(d_ang))*d_spd + 80.0*DU], axis=-1)
d_spread = np.minimum(45.0*DU, 0.6*half[:, 0])[:, None, None]
DUST_P0 = (contact[:, None, :] + pa[:, None, :]*drng.uniform(-1.0, 1.0, (NP_, N_DUST, 1))*d_spread
           + pn[:, None, :]*6.0*DU)

def dust_dot(frame, x, y, rad, col, alpha):
    r = int(np.ceil(rad)) + 2
    x0, y0 = int(np.floor(x)) - r, int(np.floor(y)) - r
    n = 2*r + 1
    if x0 < 0 or y0 < 0 or x0 + n > W or y0 + n > H: return
    msk = np.zeros((n, n), np.uint8)
    cv2.circle(msk, (int(round((x - x0)*SUB)), int(round((y - y0)*SUB))), max(1, int(round(rad*SUB))), 255, -1, AA, SHIFT)
    a = msk.astype(np.float32)[..., None]*(alpha/255.0)
    roi = frame[y0:y0+n, x0:x0+n]
    roi[:] = (roi*(1.0 - a) + col*a).astype(np.uint8)

# ---------- static rail geometry ----------
RL = []
for r in rails:
    fr3 = np.vstack([r["front"][::2], r["front"][-1:]]); bk3 = np.vstack([r["back"][::2], r["back"][-1:]])
    an = np.array(r["anchors"]); ft = an.copy(); ft[:, 1] = WALL_Y
    RL.append(dict(fr=fr3, bk=bk3, tf=r["front"][r["sidx"]] - np.array([0.0, 0.0, 0.02]), an=an, ft=ft,
                   fr_w=to_wall(fr3), bk_w=to_wall(bk3), an_w=to_wall(an)))
rz0 = np.array([R_["fr"][:, 2].min() for R_ in RL]); rz1 = np.array([R_["fr"][:, 2].max() for R_ in RL])

perp1 = np.cross(SUNv, [0, 0, 1.0]); perp1 /= np.linalg.norm(perp1); perp2 = np.cross(SUNv, perp1)
ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
RING = np.cos(ang)[:, None]*perp1 + np.sin(ang)[:, None]*perp2

# ---------- 3D watermark texture (dim emboss, toned for the dark wall) ----------
HAS_WM = bool(WATERMARK.strip())
if HAS_WM:
    try:
        font = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), 80)
    except Exception:
        font = ImageFont.load_default()
    l, tp, rg, bt = font.getbbox(WATERMARK)
    pad = 30; TW, TH = (rg - l) + 2*pad, (bt - tp) + 2*pad
    def txt(fill, dx=0, dy=0):
        im = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((pad - l + dx, pad - tp + dy), WATERMARK, font=font, fill=fill)
        return im
    tex = txt((8, 9, 14, 150), 0, 8).filter(ImageFilter.GaussianBlur(6))
    for k in range(4, 0, -1):
        tex = Image.alpha_composite(tex, txt((52, 55, 70, 255), k, int(round(k*1.5))))
    tex = Image.alpha_composite(tex, txt((120, 124, 140, 255)))
    WM = np.asarray(tex).astype(np.float32)/255.0
    WM[..., :3] *= WM[..., 3:4]*255.0
    TEX_SRC = np.float32([[0, 0], [TW, 0], [TW, TH], [0, TH]])
    WHW = wm_width/2; WHH = WHW*TH/TW

# ---------- marble ball (pattern rotates with the roll, highlight stays top-left) ----------
BS = 72; bn = 2*BS + 12
yy, xx = np.mgrid[0:bn, 0:bn].astype(np.float32)
bx = (xx + 0.5 - bn/2)/BS; by = -(yy + 0.5 - bn/2)/BS
rr = bx*bx + by*by
balpha = np.clip((1.0 - np.sqrt(rr))*BS + 0.5, 0, 1)
ins = np.where(balpha.ravel() > 0)[0]
bzv = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0)).ravel()[ins]
NV = np.stack([bx.ravel()[ins], by.ravel()[ins], bzv], axis=1).astype(np.float64)
KEYL = np.array([-0.45, 0.60, 0.66]); KEYL /= np.linalg.norm(KEYL)
REF = np.stack([2*bzv*NV[:, 0], 2*bzv*NV[:, 1], 2*bzv*bzv - 1], axis=1)
tt_ = np.clip(REF[:, 1] + 0.2, 0, 1)[:, None]
env_ = np.array([22, 26, 40])*(1 - tt_) + BGc*tt_
sp_ = np.clip(REF @ KEYL, 0, 1)
badd = env_*(0.10 + 0.55*(1 - bzv)**3)[:, None] + (sp_**180*320 + sp_**18*40)[:, None]
bdiff = (0.32 + 0.68*np.clip(NV @ KEYL, 0, 1))*(0.60 + 0.40*np.sqrt(bzv))
bal = balpha.ravel()[ins][:, None]
MC1, MC2, MVEIN = np.array([18.0, 44, 120]), np.array([28.0, 176, 190]), np.array([200.0, 230, 235])
SPR = np.zeros((bn, bn, 4), np.float32); SPR[..., 3] = balpha
SPRf = SPR.reshape(-1, 4)
c0 = np.array([bn/2 - 0.5, bn/2 - 0.5])

def draw_ball(frame, fi, B, C, f_, r_, u_, zB, Rb):
    rp = FOCAL*BALL_R/zB
    bq, _ = proj(B[None], C, f_, r_, u_); bxs, bys = float(bq[0, 0]), float(bq[0, 1])
    q = NV @ (np.stack([r_, u_, -f_], 0) @ Rb)
    s1 = np.sin(5.0*q[:, 0] + 2.2*np.sin(3.0*q[:, 1] + 1.3*q[:, 2]) + 1.0)
    w_ = 0.5 + 0.5*s1; w_ = w_*w_*(3 - 2*w_)
    vein = np.exp(-(np.sin(4.0*q[:, 2] + 2.0*np.sin(2.5*q[:, 0]))/0.14)**2)
    rgbv = (MC1 + (MC2 - MC1)*w_[:, None] + MVEIN*vein[:, None]*0.45)*bdiff[:, None] + badd
    SPRf[ins, :3] = np.clip(rgbv, 0, 255)*bal
    A = np.eye(2)*(rp/BS); tsh = np.zeros(2)
    if squash[fi, 0] > 0.5:
        q2, _ = proj(np.array([B, B + squash[fi, 1:]*0.2]), C, f_, r_, u_)
        d = q2[1] - q2[0]; d = d/(np.linalg.norm(d) + 1e-9)
        A = (rp/BS)*(1.06*np.eye(2) + (0.88 - 1.06)*np.outer(d, d)); tsh = -d*0.12*rp
    s = int(np.ceil(2.3*rp)) + 6
    x0, y0 = int(np.floor(bxs - s/2)), int(np.floor(bys - s/2))
    if x0 < 0 or y0 < 0 or x0 + s > W or y0 + s > H: return
    ctr = np.array([bxs - x0, bys - y0]) + tsh
    Mw = np.hstack([A, (ctr - A @ c0)[:, None]]).astype(np.float32)
    spr = cv2.warpAffine(SPR, Mw, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    roi = frame[y0:y0+s, x0:x0+s].astype(np.float32)
    frame[y0:y0+s, x0:x0+s] = np.clip(roi*(1 - spr[..., 3:4]) + spr[..., :3], 0, 255).astype(np.uint8)

# ---------- audio (original quality, same timeline as the analysed track) + encoder ----------
AUDIO_ST = os.path.join(WORK, "audio_full.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", input_path, "-vn",
                "-ar", "48000", "-acodec", "pcm_s16le", AUDIO_ST], check=True)

def pick_encoder():
    nv = ["-c:v", "h264_nvenc", "-preset", "fast", "-b:v", "10M", "-maxrate", "14M", "-bufsize", "20M"]
    test = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=gray:s={W}x{H}:r={FPS}:d=0.2",
            "-pix_fmt", "yuv420p"] + nv + ["-f", "null", "-"]
    try:
        if subprocess.run(test, capture_output=True, timeout=60).returncode == 0: return nv, "GPU (NVENC)"
    except Exception:
        pass
    return ["-c:v", "libx264", "-preset", "superfast", "-crf", "19", "-profile:v", "high",
            "-maxrate", "14M", "-bufsize", "28M"], "CPU (x264)"
enc, enc_name = pick_encoder()
print("Encoder:", enc_name)

cmd = (["ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", AUDIO_ST, "-map", "0:v:0", "-map", "1:a:0",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"] + enc +
       ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT])

# ---------- the ball's accumulated spin is the only frame-to-frame state: compute it up front ----------
RB_ALL = np.empty((N_FRAMES, 3, 3)); Rb = np.eye(3)
for fi in range(N_FRAMES):
    Rb = cv2.Rodrigues(np.asarray(omega[fi]/FPS, np.float64).reshape(3, 1))[0] @ Rb
    RB_ALL[fi] = Rb

def render_frame(fi):
    t = fi/FPS
    B, C, f_ = ball[fi], cam[fi], fwd[fi]
    r_, u_ = cam_axes(f_, roll[fi])
    Rb = RB_ALL[fi]
    PJ = lambda X: proj(X, C, f_, r_, u_)
    sel = np.where((pz > B[2] - 7.5) & (pz < B[2] + 6.5))[0]
    rsel = np.where((rz0 < B[2] + 6.5) & (rz1 > B[2] - 7.5))[0] if len(RL) else []
    ns = len(sel)
    since = t - hit_t[sel]
    is_lit = aud[sel] & (since >= 0)                    # plank has been hit -> gradient + light spill on

    # --- shadow mask (soft + contact) ---
    soft = np.zeros((QH, QW), np.uint8); sharp = np.zeros((HH, HW), np.uint8)
    if ns:
        SW, _ = PJ(corn_w[sel])
        lo, hi = SW.min(axis=1), SW.max(axis=1)
        okw = (hi[:, 0] > -300) & (lo[:, 0] < W + 300) & (hi[:, 1] > -300) & (lo[:, 1] < H + 300)
        for k in np.where(okw)[0]:
            hull = cv2.convexHull(SW[k].astype(np.float32)).reshape(-1, 2)
            cv2.fillConvexPoly(soft, fx(hull, 0.25), 255, AA, SHIFT)
            cv2.fillConvexPoly(sharp, fx(hull, 0.5), 255, AA, SHIFT)
        AW, _ = PJ(anch_w[sel]); FW, _ = PJ(feet[sel])
        rs = np.stack([AW, FW], axis=2).reshape(-1, 2, 2)
        cv2.polylines(soft, list(fx(rs, 0.25)), False, 255, 1, AA, SHIFT)
        cv2.polylines(sharp, list(fx(rs, 0.5)), False, 200, TH2, AA, SHIFT)
    for k in rsel:
        R_ = RL[k]
        fw, _ = PJ(R_["fr_w"]); bw, _ = PJ(R_["bk_w"])
        if not onscreen(np.vstack([fw, bw]), 200): continue
        for arr in (fw, bw):
            cv2.polylines(soft, [fx(arr, 0.25)], False, 255, 2, AA, SHIFT)
            cv2.polylines(sharp, [fx(arr, 0.5)], False, 255, TH2 + 1, AA, SHIFT)
        aw, _ = PJ(R_["an_w"]); ftw, _ = PJ(R_["ft"])
        cv2.polylines(soft, list(fx(np.stack([aw, ftw], 1), 0.25)), False, 255, 1, AA, SHIFT)
    BW, _ = PJ(to_wall(B + BALL_R*RING))
    bh = cv2.convexHull(BW.astype(np.float32)).reshape(-1, 2)
    cv2.fillConvexPoly(soft, fx(bh, 0.25), 255, AA, SHIFT); cv2.fillConvexPoly(sharp, fx(bh, 0.5), 255, AA, SHIFT)
    soft = cv2.resize(cv2.GaussianBlur(soft, (0, 0), 3.5*S), (HW, HH), interpolation=cv2.INTER_LINEAR)
    m = cv2.addWeighted(soft, 0.50, cv2.GaussianBlur(sharp, (0, 0), 1.5*S), 0.30, 0)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    shade = cv2.LUT(m, SH_LUT)                           # 255 = fully lit, lower = in shadow

    # --- V5 studio background: blackish wall + spotlight that follows the ball ---
    bsq, _ = PJ(B[None])
    gxs = np.exp(-(QX - bsq[0, 0]/4.0)**2/(2.0*SPOT_SIG**2)).astype(np.float32)
    gys = np.exp(-(QY - bsq[0, 1]/4.0)**2/(2.0*SPOT_SIG**2)).astype(np.float32)
    bgq = (BG_BASE + BG_SPOT*np.outer(gys, gxs))[..., None]*BG_TINT

    # --- V5 gradient light spill on the wall behind every plank that has been hit ---
    lk = np.where(is_lit)[0]
    if len(lk):
        sp2, zsp = PJ(spill_w[sel[lk]])
        mrg = 3.0*SPILL_SIG*4.0
        on = ((zsp > 0.3) & (sp2[:, 0] > -mrg) & (sp2[:, 0] < W + mrg) &
              (sp2[:, 1] > -mrg) & (sp2[:, 1] < H + mrg))
        if on.any():
            lk = lk[on]; sp2 = sp2[on]
            GXs = np.exp(-(QX[None, :] - sp2[:, 0:1]/4.0)**2/(2.0*SPILL_SIG**2)).astype(np.float32)
            GYs = np.exp(-(QY[None, :] - sp2[:, 1:2]/4.0)**2/(2.0*SPILL_SIG**2)).astype(np.float32)
            wcol = (GGL[sel[lk]]*(0.22 + 0.44*np.exp(-3.0*since[lk]))[:, None]).astype(np.float32)
            spill = np.stack([(GYs*wcol[:, c:c+1]).T @ GXs for c in range(3)], axis=-1)
            bgq = bgq + 128.0*(1.0 - np.exp(-spill/128.0))           # V5 soft clamp
    frame = cv2.resize(np.clip(bgq, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)

    # --- faint tile lines (slightly lighter than the wall), then shadows ---
    if WALL_TILES:
        Cw = C + f_*((WALL_Y - C[1])/f_[1])
        kk = np.arange(int(np.floor((Cw[2] - 5.5)/TILE_H)), int(np.ceil((Cw[2] + 4.5)/TILE_H)) + 1)
        xa, xb = Cw[0] - 3.2, Cw[0] + 3.2
        jj = np.arange(int(np.floor(xa/TILE_W)) - 1, int(np.ceil(xb/TILE_W)) + 1)
        KK, JJ = np.meshgrid(kk, jj, indexing='ij')
        xv = ((JJ + 0.5*(KK % 2))*TILE_W).ravel(); zv = (KK*TILE_H).ravel().astype(np.float64)
        wy = np.full(len(xv), WALL_Y)
        ver = np.stack([np.stack([xv, wy, zv], 1), np.stack([xv, wy, zv + TILE_H], 1)], 1)
        zh = kk*TILE_H; hy = np.full(len(kk), WALL_Y)
        hor = np.stack([np.stack([np.full(len(kk), xa), hy, zh], 1),
                        np.stack([np.full(len(kk), xb), hy, zh], 1)], 1)
        q, _ = PJ(np.concatenate([ver, hor]).reshape(-1, 3))
        tm = np.zeros((H, W), np.uint8)
        cv2.polylines(tm, list(fx(q).reshape(-1, 2, 2)), False, TILE_LIFT, TH2, AA, SHIFT)
        frame = cv2.add(frame, cv2.merge([tm, tm, tm]))
    frame = cv2.multiply(frame, cv2.merge([shade, shade, shade]), scale=1.0/255.0)

    # --- 3D watermark on the wall (darkened by the shadow over it) ---
    if HAS_WM:
        for (wx, wz) in wms:
            if abs(wz - B[2]) > 9: continue
            q, zq = PJ(np.array([[wx-WHW, WALL_Y, wz+WHH], [wx+WHW, WALL_Y, wz+WHH],
                                 [wx+WHW, WALL_Y, wz-WHH], [wx-WHW, WALL_Y, wz-WHH]]))
            if (zq < 0.3).any(): continue
            x0, x1 = max(0, int(np.floor(q[:, 0].min()))), min(W, int(np.ceil(q[:, 0].max())))
            y0, y1 = max(0, int(np.floor(q[:, 1].min()))), min(H, int(np.ceil(q[:, 1].max())))
            if x1 <= x0 or y1 <= y0: continue
            Mh = cv2.getPerspectiveTransform(TEX_SRC, (q - [x0, y0]).astype(np.float32))
            wp = cv2.warpPerspective(WM, Mh, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            roi = frame[y0:y1, x0:x1].astype(np.float32)
            sf = shade[y0:y1, x0:x1, None].astype(np.float32)/255.0
            frame[y0:y1, x0:x1] = np.clip(roi*(1 - wp[..., 3:4]) + wp[..., :3]*sf, 0, 255).astype(np.uint8)

    # --- plank rods + chrome feet ---
    zB = float((B - C) @ f_)
    order = []; dust_k = []
    if ns:
        PC, ZC = PJ(corners[sel]); A2, ZA = PJ(anch[sel]); F2, ZF = PJ(feet[sel])
        lo, hi = PC.min(axis=1), PC.max(axis=1)
        okp = (ZC.min(axis=1) > 0.3) & (hi[:, 0] > -60) & (lo[:, 0] < W + 60) & (hi[:, 1] > -60) & (lo[:, 1] < H + 60)
        AF = np.concatenate([A2, F2], axis=1)
        lo, hi = AF.min(axis=1), AF.max(axis=1)
        okr = ((ZA.min(axis=1) > 0.3) & (ZF.min(axis=1) > 0.3) &
               (hi[:, 0] > -60) & (lo[:, 0] < W + 60) & (hi[:, 1] > -60) & (lo[:, 1] < H + 60))
        kr = np.where(okr)[0]
        if len(kr):
            QF = fx(F2[kr]); RF = (FOCAL*0.03/ZF[kr]*SUB).astype(int)
            for a in range(len(kr)):
                for j in (0, 1):
                    cv2.circle(frame, (int(QF[a, j, 0]), int(QF[a, j, 1])), int(RF[a, j]), (150, 154, 168), -1, AA, SHIFT)
            cv2.polylines(frame, list(fx(np.stack([F2[kr], A2[kr]], axis=2).reshape(-1, 2, 2))), False,
                          (172, 176, 190), max(1, int(round(FOCAL*0.018/zB))), AA, SHIFT)
        vis = np.einsum('kfj,kfj->kf', fnorm[sel], C - fcent[sel]) > 0
        dep = ZC.mean(axis=1)
        flash = np.where(is_lit & (since < 0.9), np.exp(-4.5*np.maximum(since, 0.0)), 0.0)
        gl = np.where(is_lit, np.clip(1 - 2.2*since, 0, 1), 0.0)           # bloom strength
        dust_k = np.where(is_lit & (since < DUST_LIFE))[0]
        order = [k for k in np.argsort(-dep) if okp[k]]

    # --- rails: rungs to the wall, feet, back rail (front rail is drawn after the ball) ---
    rdraw = []
    for k in rsel:
        R_ = RL[k]
        f2, zf2 = PJ(R_["fr"]); b2, _ = PJ(R_["bk"])
        if not onscreen(np.vstack([f2, b2]), 120): continue
        th = max(2, int(round(FOCAL*2*RAIL_R/max(float(zf2.mean()), 0.5))))
        a2, _ = PJ(R_["an"]); ft2, zft = PJ(R_["ft"]); t2, _ = PJ(R_["tf"])
        QFt = fx(ft2); rr_ = (FOCAL*0.03/np.maximum(zft, 0.3)*SUB).astype(int)
        for j in range(len(QFt)):
            cv2.circle(frame, (int(QFt[j, 0]), int(QFt[j, 1])), int(rr_[j]), (150, 154, 168), -1, AA, SHIFT)
        cv2.polylines(frame, list(fx(np.stack([ft2, a2], 1))), False, (172, 176, 190), max(2, th - 3), AA, SHIFT)
        cv2.polylines(frame, list(fx(np.stack([a2, t2], 1))), False, (118, 124, 146), max(2, th - 2), AA, SHIFT)
        cv2.polylines(frame, [fx(b2)], False, (150, 155, 172), th, AA, SHIFT)
        rdraw.append((f2, th))

    # --- planks (V5 gradient faces) and ball, far to near ---
    ball_done = False
    for k in order:
        if not ball_done and dep[k] < zB:
            draw_ball(frame, fi, B, C, f_, r_, u_, zB, Rb); ball_done = True
        gi = sel[k]
        style = plank_style(gi, bool(is_lit[k]), float(flash[k]))
        for fidx in np.nonzero(vis[k])[0]:
            c1, c2, edge, gloss = style[FKIND[fidx]]
            grad_face(frame, PC[k][FACE_IDX[fidx]], c1, c2, edge, gloss)
    if not ball_done:
        draw_ball(frame, fi, B, C, f_, r_, u_, zB, Rb)

    # --- impact dust (V5 sparkles) ---
    for k in dust_k:
        gi = sel[k]; d = float(since[k]); life = 1.0 - d/DUST_LIFE
        q, zq = PJ(DUST_P0[gi] + DUST_V[gi]*d + 0.5*DUST_G*d*d)
        for j in range(N_DUST):
            if zq[j] < 0.3: continue
            rad = max(1.0*S, FOCAL*BALL_R*(4.0/35.0)/zq[j]*life)
            dust_dot(frame, float(q[j, 0]), float(q[j, 1]), rad, DUST_COL[gi], life)

    # --- front rails ---
    for f2, th in rdraw:
        cv2.polylines(frame, [fx(f2)], False, (172, 177, 194), th, AA, SHIFT)
        cv2.polylines(frame, [fx(f2 - np.array([0.0, th*0.25]))], False, (236, 238, 246), max(1, th//3), AA, SHIFT)

    # --- on-hit glow bloom (only around the glowing plank, tinted with its gradient glow colour) ---
    for k in order:
        if gl[k] <= 0: continue
        poly = PC[k][FACE_IDX[TOP]]; padp = int(70*S)
        x0, x1 = max(0, int(poly[:, 0].min()) - padp), min(W, int(poly[:, 0].max()) + padp)
        y0, y1 = max(0, int(poly[:, 1].min()) - padp), min(H, int(poly[:, 1].max()) + padp)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        bl = np.zeros(((y1 - y0 + 3)//4, (x1 - x0 + 3)//4, 3), np.uint8)
        cv2.fillConvexPoly(bl, fx(poly - [x0, y0], 0.25), _tup(GGL[sel[k]]*0.55*gl[k]), AA, SHIFT)
        bl = cv2.convertScaleAbs(cv2.GaussianBlur(bl, (0, 0), 5*S), alpha=1.6)
        bl = cv2.resize(bl, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], bl)

    return frame.tobytes()

# ---------- parallel render: one worker process per CPU core, frames written in order ----------
def _worker_init():
    cv2.setNumThreads(0)            # each worker is single-threaded; the pool supplies the parallelism

N_WORKERS = os.cpu_count() or 2
BATCH = 8*N_WORKERS                 # frames in flight at once (keeps RAM use small and bounded)
cv2.setNumThreads(0)
pool = mp.get_context("fork").Pool(N_WORKERS, initializer=_worker_init)   # workers inherit all arrays above
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
print(f"Rendering with {N_WORKERS} worker processes")
t0 = time.time()
try:
    with tqdm(total=N_FRAMES, desc="Rendering", unit="frame", smoothing=0.05) as pbar:
        for s0 in range(0, N_FRAMES, BATCH):
            for buf in pool.imap(render_frame, range(s0, min(N_FRAMES, s0 + BATCH))):   # imap keeps frame order
                proc.stdin.write(buf); pbar.update(1)
finally:
    pool.terminate(); pool.join()
    proc.stdin.close(); proc.wait()
if proc.returncode != 0:
    raise RuntimeError("ffmpeg failed")

print(f"Done in {(time.time()-t0)/60:.1f} min -> {OUT}")
print("OUTPUT:", OUT)
