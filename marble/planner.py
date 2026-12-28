"""Physics: turns the notes into the ball's exact path, the blocks and rails it hits, and the camera move."""
import os, sys, glob, subprocess, time
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, maximum_filter1d
from .audio import *

# ===== CELL 4: Notes -> exact ball path (random planks, ladder rails for pauses, camera) =====
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, maximum_filter1d

W = int(VIDEO_WIDTH)//4*4
H = int(round(W*16/9/2))*2
DUR = dur_audio
N_FRAMES = max(2, int(round(DUR*FPS)))
LOOP_DURATION = N_FRAMES/FPS

# ---------- 4b. constants ----------
BALL_R = 0.13
M      = BALL_R/28.0
g, vy  = GRAV*M, VY_BOUNCE*M
G      = np.array([0.0, 0.0, -g])
Yv     = np.array([0.0, 1.0, 0.0])
PLANK_T, ROD_R = 0.055, 0.012
CONTACT_MARGIN = 0.006                              # small clearance prevents face clipping without visible float
RAIL_R, RAIL_HALF = 0.012, 0.08
RAIL_H = float(np.sqrt((BALL_R + RAIL_R)**2 - RAIL_HALF**2))
KROLL  = 5.0/7.0
MAX_RAIL_GAP = max(1.2, GAP_RAIL + 0.4)             # gaps from GAP_RAIL roll along a short rail; longer ones are split
KV = CAM_DIST/4.1                                   # close camera -> sideways steps shrink with the view
VSIDE = (1.5, 2.6)                                  # sideways speed a hop may have (m/s): steady from hop to hop, never a dash
POCKET_GAP = 0.25                                   # runs of notes closer than this ricochet side to side between facing blocks
DROP_MIN = 0.25
DROP_MAX = max(DROP_MIN + 0.1, 0.5*g*0.75**2 - vy*0.75)
HARD_V, HSPEED, XLIM, TOL = 550*M, 1.5*KV, 1.6*KV, 0.004
HFOV, CAM_D = 43.6, CAM_DIST
FOCAL = (W/2)/np.tan(np.radians(HFOV/2))
DROP_MAX = min(DROP_MAX, 0.22*H/FOCAL*CAM_D)        # a hop never drops more than ~a fifth of the view: long gaps bounce higher instead
PALETTE = [(90,106,176), (47,95,196), (26,181,192), (60,80,150), (38,52,130), (26,30,46)]

# ---------- 4c. hit schedule ----------
real = [o for o in onsets if 0.0 <= o <= DUR - 0.05]
TWO = VOICES is not None

def make_hits(real, loop=False, max_gap=MAX_RAIL_GAP):
    """(time, audible) for every block: the notes, plus silent ones that split long pauses into several rails.
    loop: the last block sits just before the clip ends and throws the ball onto the first block of the replay."""
    if not real: real = list(np.arange(0.5, max(0.6, DUR - 0.1), 0.5))
    hits = []
    if real[0] > 0.6: hits.append((0.2, False))
    hits += [(o, True) for o in real]
    if loop:
        t_end = LOOP_DURATION + hits[0][0] - max(0.40, hits[0][0] + 0.05)
        hits = [h for h in hits if h[0] < t_end - 0.15] + [(t_end, True)]
    else: hits.append((DUR + 1.0, False))
    tmp = [hits[0]]
    for tb, ab in hits[1:]:
        ta = tmp[-1][0]; gap = tb - ta
        if gap > max_gap:                               # very long pause -> several rails
            m = int(np.ceil(gap/max_gap))
            tmp += [(ta + k*gap/m, False) for k in range(1, m)]
        tmp.append((tb, ab))
    return tmp

sec_t, sec_lab = find_sections(MIX_AUDIO)               # always found: block families and props both go by them
assert len(sec_lab) == len(sec_t) + 1 and min(sec_lab) >= 0
print("Sections:", "  ".join(f"{a:.1f}s {BLOCK_ORDER[l % len(BLOCK_ORDER)]}" for a, l in zip(np.r_[0.0, sec_t], sec_lab)))

def block_styles(T, who="", shift=0):
    """Block family per hit: lane-locked in dual-ball pastel_glass, alternating phrases in single-ball pastel_glass, else section/instrument."""
    if BLOCK_ORDER == ("xylo", "metalplate"):
        if TWO:
            return [BLOCK_ORDER[shift % 2]]*len(T)
        return ["metalplate" if (i // 4) % 3 == 2 else "xylo" for i in range(len(T))]
    if len(BLOCK_ORDER) > 1:
        st = [BLOCK_ORDER[(sec_lab[int(np.searchsorted(sec_t, t, side='right'))] + shift) % len(BLOCK_ORDER)] for t in T]
    else:
        st = [BLOCK_ORDER[0]]*len(T)
    if INSTRUMENTS:                                     # a recognised instrument overrides the theme's block for that hit
        INSTR = [i if i in BLOCK_ORDER else None for i in instrument_blocks(T)]   # only among the theme's own families: a theme never shows another theme's blocks
        st = [i or s for i, s in zip(INSTR, st)]
        runs = [(t, i) for k, (t, i) in enumerate(zip(T, INSTR)) if k == 0 or i != INSTR[k - 1]]
        print(f"Instruments{who}:", "  ".join(f"{t:.1f}s {i or '(theme)'}" for t, i in runs))
    return st

# ---------- 4d. geometry helpers ----------
def drop_for(dt): return float(np.clip(0.5*g*dt*dt - vy*dt, DROP_MIN, DROP_MAX))

def fl_pts(p0, v0, dt):
    tt = np.linspace(0.0, dt, max(8, int(dt*480) + 2))[:, None]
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

BOXU = np.array([[i, j, k] for i in (-1, -0.5, 0, 0.5, 1) for j in (-1, 0, 1) for k in (-1, 1)], float)
def box_pts(ob):                                        # points over a block's whole box, to test it against other things
    return ob['c'] + (BOXU*ob['half']) @ ob['Rm'].T
GAPM = 0.06 if BLOCK_ORDER == ("xylo", "metalplate") else 0.02  # wider margin in pastel_glass so beveled corners don't kiss
def apart(pk, obs):
    """How clear a new block is of the nearby blocks, their pins and rails (negative = they overlap)."""
    q = box_pts(pk); out = []
    for ob in obs:
        out.append(clearance(q, ob) - GAPM)             # its box against their box, pins and rail
        if 'c' in ob: out.append(clearance(box_pts(ob), pk) - GAPM)   # their box against its box and pins
    return out

def make_plank(Pc, vin, vout, audible, t, k, style, small=False, sc=1.0, lat_scale=1.0):
    dv = vout - vin
    n = dv/np.linalg.norm(dv)                           # plank normal = direction of the velocity change
    a = np.cross(Yv, n); a /= np.linalg.norm(a)
    b = np.cross(n, a)
    st = BLOCKS[style]
    bridge = (k % 9 == 8) and not small and st["shape"] is None
    L = 0.92 if bridge else float(rng.uniform(0.36, 0.50) if small else rng.uniform(0.46, 0.72))
    rgb = PALETTE[5] if bridge else PALETTE[int(rng.integers(0, 5))]
    Dp = float(rng.uniform(0.34, 0.40))
    L, Dp, Tk = st.get("L", L), st.get("D", Dp), PLANK_T*st.get("thick", 1.0)   # the block family sets the real size
    L, Dp = L*sc, Dp*sc                                 # sc < 1: modest shrink while staying wider than the ball
    tube = st["shape"] == "tube"                        # L = its diameter, D = its length; the ball lands exactly on the crest
    if tube: Tk = L
    c = Pc - n*(BALL_R + CONTACT_MARGIN + Tk/2) + a*float(rng.uniform(-0.2, 0.2))*L*lat_scale*(not tube)
    tuck = 0.018 if style in ("xylo", "metalplate") else 0.0
    base = c - n*(Tk/2 + tuck) + b*(Dp/2 - 0.03)
    return dict(c=c, a=a, b=b, n=n, L=L, D=Dp, rgb=rgb, t=t, audible=audible, vn=0.0, style=style, bp=Pc.copy(),
                Rm=np.stack([a, b, n], axis=1), half=np.array([L, Dp, Tk])/2,
                anchors=[base + a*0.3*L, base - a*0.3*L])

WAVE = 0.035 if RAIL_STYLE == "neon" else 0.0          # depth (m) of the waves in a neon rail
DIP  = RAIL_DIP if RAIL_STYLE == "wire" else 0.0       # depth (m) of the shallow concave trough in a wire rail
def make_rail(Ps, vin, sd, tr, compact=False, max_lx=None, catch_up=False):
    tr = max(0.08, float(tr))
    s_cap = (0.32, 0.14, 0.38) if (compact and catch_up) else ((0.20, 0.07, 0.24) if compact else (0.30, 0.10, 0.30))
    s0_base = float(np.clip(s_cap[0]/tr, s_cap[1], s_cap[2]))*float(rng.uniform(0.85, 1.15))
    tau0 = np.array([sd, 0.0, -s0_base]); tau0 /= np.linalg.norm(tau0)
    v_lo, v_hi = (0.38, 0.80) if (compact and catch_up) else ((0.34, 0.72) if compact else (0.9, 2.2))
    v0_base = float(np.clip(np.dot(vin, tau0), v_lo, v_hi)) # compact dual-ball rails roll visibly downward without stretching
    dip_base = min(DIP, 0.032) if compact else DIP
    def solve(s0_val, v0_val, dip_val):
        s1_val = 0.25*s0_val
        def build(Lx):
            xs = np.linspace(0.0, Lx, max(16, int(Lx/0.02)))
            zs = -(s0_val*xs + (s1_val - s0_val)*xs**2/(2*Lx))
            if WAVE: zs = zs - 0.5*WAVE*(1 - np.cos(2*np.pi*max(1, round(Lx/0.55))*xs/Lx))   # dips below the line: the ball only gains speed in them
            if dip_val: zs = zs - dip_val*(np.maximum(0.0, np.sin(np.pi*np.clip(xs/Lx, 0.0, 1.0)))**1.6)  # shallow concave scoop (clamped against FP rounding past pi)
            v = np.sqrt(np.maximum(1e-6, v0_val*v0_val + 2*KROLL*g*(-zs)))
            ds = np.hypot(np.diff(xs), np.diff(zs))
            tc = np.concatenate([[0.0], np.cumsum(ds/(0.5*(v[1:] + v[:-1])))])
            return xs, zs, v, tc
        lo, hi = 0.1, 15.0
        for _ in range(40):                             # rail length that gives exactly the roll time needed
            mid = 0.5*(lo + hi)
            if build(mid)[3][-1] < tr: lo = mid
            else: hi = mid
        return build(hi)
    xs, zs, v, tc = solve(s0_base, v0_base, dip_base)
    if compact and max_lx is not None and xs[-1] > max_lx:  # keep longer holds inside lane width while preserving slope & scoop
        steps = (((0.16, 0.20, 0.022), (0.12, 0.18, 0.016), (0.08, 0.16, 0.012), (0.05, 0.16, 0.008), (0.025, 0.15, 0.0))
                 if catch_up else
                 ((0.10, 0.30, 0.022), (0.075, 0.24, 0.016), (0.055, 0.20, 0.012), (0.035, 0.18, 0.008), (0.022, 0.16, 0.0)))
        for _s, _v, _d in steps:
            xs, zs, v, tc = solve(_s, min(v0_base, _v), min(dip_base, _d))
            if xs[-1] <= max_lx: break
    pts = np.stack([Ps[0] + sd*xs, np.full_like(xs, Ps[1]), Ps[2] + zs], axis=1)
    slope = np.gradient(zs, xs)
    tau = np.stack([np.full_like(xs, sd), np.zeros_like(xs), slope], axis=1)
    tau /= np.linalg.norm(tau, axis=1, keepdims=True)
    nup = np.stack([-sd*tau[:, 2], np.zeros_like(xs), np.abs(tau[:, 0])], axis=1)
    cl = pts - nup*RAIL_H
    cl = np.vstack([cl[0] - tau[0]*np.array([0.06, 0.04, 0.02])[:, None], cl])
    front = cl.copy(); front[:, 1] -= RAIL_HALF
    back = cl.copy();  back[:, 1] += RAIL_HALF
    ns = 2 if (WAVE or DIP) else max(3, int(round(xs[-1]/(0.45 if RAIL_STYLE == 'wire' else 0.22))) + 1)   # 2 end brackets for wire-dip/neon rails
    sidx = np.unique(np.linspace(2, len(cl) - 2, ns).astype(int))
    return dict(pts=pts, tc=tc, om=np.cross(nup, tau*v[:, None])/BALL_R, ve=v[-1]*tau[-1],
                front=front, back=back, sidx=sidx, body=np.vstack([front[::2], back[::2]]),
                anchors=[back[j] - np.array([0.0, 0.0, 0.02]) for j in sidx])

# ---------- 4e. sequential planner (every hop is checked before it is accepted) ----------
N_OVERLAP = [0]                                         # hops whose block or rail could not be kept clear of another one
def plan_path(hits, styles, lane=0.0, xl=XLIM, lead=None, zline=None, loop=False, lane_box=None):
    """One ball through its notes -> (path segments, blocks, rails, hops that clip).
    lane, xl = the x range the ball keeps to (with lane_box: strictly separated fixed dual lane).
    lead = the first ball: this ball stays clear of its blocks and tracks its live height.
    zline = (rate m/s, t0, z0): the descent line both balls aim at, so they stay level.
    loop: the path is one period of an endless one - returns D as well."""
    T = [h[0] for h in hits]
    tfall = max(0.45, T[0] + 0.05)
    def lead_at(tt):                                    # the first ball's position at these times
        return np.stack([np.interp(tt, lead['t'], lead['p'][:, j]) for j in range(3)], axis=1)
    P = np.array([lane, 0.0, 0.0]) if (lead is None or lane_box is not None) else lead_at([T[0]])[0] + np.array([lane, 0.0, 0.0])
    v0 = np.zeros(3)
    if loop:                                            # the opening fall is the end of the hop that closes the loop
        tfall = LOOP_DURATION + T[0] - T[-1]
        dw = np.array([float(rng.choice([-1.0, 1.0]))*float(rng.uniform(0.42, 0.52)), 0.0, -drop_for(tfall)])
        v0 = (dw - 0.5*G*tfall**2)/tfall
    vin = v0 + G*tfall
    start = P - v0*tfall - 0.5*G*tfall**2
    segs = [dict(kind='f', t0=T[0] - tfall, t1=T[0], p0=start, v0=v0, om=np.zeros(3))]
    chunks = [fl_pts(start, v0, tfall)]
    obs, planks, rails = [], [], []
    side, n_clip = 1.0, 0

    def near_lead(z):                                   # the first ball's blocks, rails and path around this height
        if lead is None: return [], []
        o = [lead['obs'][j][0] for j in np.nonzero((lead['lo'] < z + 2.5) & (lead['hi'] > z - 5.0))[0]]
        m = (lead['p'][:, 2] < z + 1.5) & (lead['p'][:, 2] > z - 4.0)
        return o, ([lead['p'][m]] if m.any() else [])

    def attempt_gap(i, P, vin, pref, k):
        ta, tb = T[i], T[i+1]; gap = tb - ta
        widen = 1.0 + 0.07*min(k, 4)
        sc = 1.0 if k < 60 else 0.88 if k < 90 else 0.82 # never shrink blocks into tiny slivers below ball diameter
        lat_s = 1.0 if k < 35 else 0.0                  # center blocks under hit point on retries to avoid edge collisions
        style_tilt_ok = styles[i] in ("xylo", "metalplate")
        parts, hard, soft = [], [1.0], [1.0]            # hard = objects overlapping/crossing lanes; soft = tilt/drift preferences
        lob, lch = near_lead(P[2]); obs_ = obs + lob; chunks_ = chunks + lch
        def room(Pn):                                   # the next block goes under Pn: leave space for it beside the first ball's things
            return [clearance(Pn[None], ob) - 0.30 for ob in near_lead(Pn[2])[0]]
        def beside(pts, t0, t1, end):                   # beside the first ball: never touching it; keep tight horizontal/vertical sync
            q = lead_at(np.linspace(t0, t1, len(pts)))
            if lane_box is not None:
                soft.extend([2.4 - float(np.abs(pts[:, 0] - q[:, 0]).max()), 1.5 - abs(float(end[2] - q[-1, 2]))])
            else:
                soft.extend([3.2 - float(np.abs(pts[:, 0] - q[:, 0]).max()), 4.5 - abs(float(end[2] - q[-1, 2]))])
            return [float(np.linalg.norm(pts - q, axis=1).min()) - 0.45]
        z_tgt = float(lead_at([tb])[0, 2]) if (lead is not None and lane_box is not None) else (zline[2] - zline[0]*(tb - zline[1]) if zline is not None else None)
        z_gap = (P[2] - z_tgt) if z_tgt is not None else 0.0
        catching_up = (lead is not None and lane_box is not None and z_gap > 0.8)
        if gap < GAP_RAIL:                                              # ---- normal hop ----
            small = gap < 0.25
            pocket = gap < POCKET_GAP and k < 60 and ((i > 0 and ta - T[i-1] < POCKET_GAP) or (i + 2 < len(T) and T[i+2] - tb < POCKET_GAP))
            if lane_box is not None:
                lx0, lx1 = lane_box
                if pocket:                              # sweep smoothly across lane on fast runs instead of sharp ping-pong reversals
                    room_fwd = (lx1 - (P[0] + side*0.28)) if side > 0 else ((P[0] + side*0.28) - lx0)
                    if room_fwd >= 0.30 and (k < 45 or rng.random() < 0.70): sd = side
                    else: sd = -side
                    step = sd*float(np.clip(rng.uniform(1.15, 1.70)*gap, 0.20, 0.34))*min(widen, 1.15)
                else:
                    if P[0] < lx0 + 0.44: sd = 1.0
                    elif P[0] > lx1 - 0.44: sd = -1.0
                    else: sd = side if (k < 35 and rng.random() < 0.55) else (pref if k % 3 != 2 else -pref)
                    step = sd*float(np.clip(rng.uniform(0.75, 1.25)*gap, 0.18 if small else 0.22, 0.42))*min(widen, 1.15)
            elif pocket:                                # fast run: reverse every hop, short step -> a tight zigzag between facing blocks
                sd = -side
                step = sd*float(np.clip(rng.uniform(2.6, 3.4)*gap, 0.60, 0.95))*KV*min(widen, 1.4)
            else:
                sd = pref if k % 3 != 2 else -pref
                step = sd*float(np.clip(rng.uniform(*VSIDE)*gap, 0.34 if small else 0.42, 1.5*KV))*widen
            yj = float(np.clip(rng.normal(0, 0.02), -0.04, 0.04))
            if z_tgt is None: dz = drop_for(gap)
            else:
                if lead is not None and lane_box is not None:
                    dz_lo = -0.38
                    dz_hi = min(1.45, max(0.78, 0.5*g*gap*gap + 0.15*gap)) if catching_up else min(DROP_MAX, 0.78)
                elif lane_box is not None:
                    dz_lo, dz_hi = -0.20, min(DROP_MAX, 0.42)
                else:
                    dz_lo, dz_hi = -0.35, DROP_MAX
                dz = float(np.clip(P[2] - z_tgt, dz_lo, dz_hi))
            if pocket: dz = max(dz, (0.38 if lane_box is not None else 0.6)*abs(step))
            if lane_box is not None:                    # gentle vertical escape on late retries; stronger on Ball 2 when catching up
                if lead is not None and k >= 70:
                    dz += float(rng.uniform(0.08, 0.32))*min(1.0, (k - 69)/50.0)
                elif lead is None and k >= 95:
                    dz += float(rng.uniform(0.05, 0.18))*min(1.0, (k - 94)/45.0)
            Pn = np.array([P[0] + step, yj, P[2] - dz*float(rng.uniform(0.9, 1.12))])
            vout = (Pn - P - 0.5*G*gap*gap)/gap
            pk = make_plank(P, vin, vout, hits[i][1], ta, i, styles[i], small, sc, lat_scale=lat_s)
            F = fl_pts(P, vout, gap)
            parts.append(clearance(F, pk) - (BALL_R - TOL))
            hard += apart(pk, obs_)                     # blocks, pins and rails never overlap
            if lane_box is not None:
                bxs = box_pts(pk)[:, 0]
                hard += [float(bxs.min()) - lane_box[0], lane_box[1] - float(bxs.max())]
            if lead is not None: parts += beside(F, ta, tb, Pn); hard += room(Pn)
            parts += [clearance(F, ob) - (BALL_R + 0.015) for ob in obs_]
            parts += [clearance(ch, pk) - (BALL_R - TOL) for ch in chunks_]
            res = dict(pk=pk, rail=None, chunks=[F], Pn=Pn, vin=vout + G*gap, sd=sd,
                       segs=[dict(kind='f', t0=ta, t1=tb, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6)])
        else:                                                           # ---- hop -> rail -> hop ----
            ctr = lane if (lead is None or lane_box is not None) else lead_at([ta])[0, 0] + lane
            max_lx = None
            if lane_box is not None:
                room_l = P[0] - lane_box[0]
                room_r = lane_box[1] - P[0]
                sd0 = 1.0 if room_r >= room_l else -1.0
                other_room = room_l if sd0 > 0 else room_r
                sd = -sd0 if (k % 3 == 2 and other_room >= 0.58) else sd0
                if catching_up:
                    f_lo, f_hi = min(0.28, 0.28*gap), min(0.38, 0.33*gap)
                else:
                    f_lo, f_hi = min(0.24, 0.25*gap), min(0.36, 0.31*gap)
                off_x = float(rng.uniform(0.18, 0.26))*min(widen, 1.1)
                avail_x = (lane_box[1] - (P[0] + sd*off_x)) if sd > 0 else ((P[0] + sd*off_x) - lane_box[0])
                max_lx = max(0.24, avail_x - 0.06)
            else:
                sd0 = -float(np.sign(P[0] - ctr)) if abs(P[0] - ctr) > 0.3 else pref
                sd = sd0 if k % 4 != 3 else -sd0
                f_lo, f_hi = min(0.18, 0.24*gap), min(0.22, 0.30*gap)
                off_x = float(rng.uniform(0.40, 0.50))*widen
            tf1 = float(rng.uniform(f_lo, f_hi)); tf2 = float(rng.uniform(f_lo, f_hi))
            Ps = np.array([P[0] + sd*off_x, 0.0, P[2] - float(rng.uniform(0.08, 0.14))])
            vout = (Ps - P - 0.5*G*tf1*tf1)/tf1
            is_compact = lane_box is not None
            if z_tgt is not None:                       # move the rail up or down so the ball lands level with z_tgt (live Ball 1 height for Ball 2)
                rl = make_rail(Ps, vout + G*tf1, sd, gap - tf1 - tf2, compact=is_compact, max_lx=max_lx, catch_up=catching_up)
                drop = Ps[2] - fl_pts(rl['pts'][-1], rl['ve'], max(0.01, tb - (ta + tf1 + rl['tc'][-1])))[-1, 2]
                if not is_compact:
                    extra_r = 0.0
                elif lead is not None and k >= 70:
                    extra_r = -float(rng.uniform(0.08, 0.30))*min(1.0, (k - 69)/50.0)
                elif lead is None and k >= 95:
                    extra_r = -float(rng.uniform(0.05, 0.16))*min(1.0, (k - 94)/45.0)
                else:
                    extra_r = 0.0
                Ps[2] = min(P[2] + 0.3, z_tgt + drop + extra_r + float(rng.uniform(-1, 1))*0.10*min(k, 10))
                min_pz = P[2] + (-0.12 if catching_up else 0.30)*tf1 - 0.5*g*tf1*tf1
                Ps[2] = max(Ps[2], min_pz)
                vout = (Ps - P - 0.5*G*tf1*tf1)/tf1
            pk = make_plank(P, vin, vout, hits[i][1], ta, i, styles[i], sc=sc, lat_scale=lat_s)   # block before rail
            F1 = fl_pts(P, vout, tf1)
            rl = make_rail(Ps, vout + G*tf1, sd, gap - tf1 - tf2, compact=is_compact, max_lx=max_lx, catch_up=catching_up)
            t_r0 = ta + tf1; t_r1 = t_r0 + rl['tc'][-1]; tf2 = tb - t_r1
            if tf2 < 0.08: parts.append(-1.0); tf2 = 0.08
            F2 = fl_pts(rl['pts'][-1], rl['ve'], tf2)
            RP = rl['pts'][::4]
            parts += [clearance(F1, pk) - (BALL_R - TOL), clearance(F1, rl) - (BALL_R - TOL),
                      clearance(F2, rl) - (BALL_R - TOL), clearance(F2, pk) - (BALL_R + 0.015),
                      clearance(RP, pk) - (BALL_R + 0.015),
                      clearance(rl['body'], pk) - 0.03]
            hard += apart(pk, obs_) + [clearance(rl['body'], pk) - 0.03]
            if lane_box is not None:
                bxs = box_pts(pk)[:, 0]
                rxs = rl['front'][:, 0]
                hard += [float(bxs.min()) - lane_box[0], lane_box[1] - float(bxs.max()),
                         float(rxs.min()) - lane_box[0], lane_box[1] - float(rxs.max())]
            if lead is not None:
                parts += beside(F1, ta, t_r0, F1[-1]) + beside(rl['pts'], t_r0, t_r1, rl['pts'][-1]) + beside(F2, t_r1, tb, F2[-1])
                hard += room(F2[-1])
            for ob in obs_:
                parts += [clearance(F1, ob) - (BALL_R + 0.015), clearance(F2, ob) - (BALL_R + 0.015),
                          clearance(RP, ob) - (BALL_R + 0.015)]
                hard.append(clearance(rl['body'], ob) - 0.03)
            for ch in chunks_:
                parts += [clearance(ch, pk) - (BALL_R - TOL), clearance(ch, rl) - (BALL_R + 0.015)]
            res = dict(pk=pk, rail=rl, chunks=[F1, RP, F2], Pn=F2[-1], vin=rl['ve'] + G*tf2, sd=sd,
                       segs=[dict(kind='f', t0=ta, t1=t_r0, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6),
                             dict(kind='r', t0=t_r0, t1=t_r1, tc=rl['tc'], pts=rl['pts'], om=rl['om']),
                             dict(kind='f', t0=t_r1, t1=tb, p0=rl['pts'][-1], v0=rl['ve'], om=rl['om'][-1])])
        if style_tilt_ok:                               # actively avoid near-vertical bars (> 48 deg) when flatter options exist
            tilt_deg = float(np.degrees(np.arccos(np.clip(pk['n'][2], -1.0, 1.0))))
            tilt_pen = min(0.0, 48.0 - tilt_deg)
            soft.append(40.0 - tilt_deg)
        else:
            tilt_pen = 0.0
        if not (np.dot(vin, pk['n']) < -0.2 and np.dot(vout, pk['n']) > 0.1): parts.append(-1.0)
        res['hard'] = min(hard); res['clr'] = min(parts + hard); res['tilt_pen'] = tilt_pen; res['soft'] = min(soft)
        return res

    for i in range(len(hits) - 1):
        ctr = lane if (lead is None or lane_box is not None) else lead_at([T[i]])[0, 0] + lane
        if P[0] > ctr + xl: pref = -1.0
        elif P[0] < ctr - xl: pref = 1.0
        else: pref = -side if rng.random() < 0.65 else side
        best = None
        rank = lambda r: (min(r['hard'], 0), min(r['clr'], 0), r['tilt_pen'], min(r['soft'], 0))
        for k in range(150):
            res = attempt_gap(i, P, vin, pref, k)
            if best is None or rank(res) > rank(best): best = res
            if res['hard'] >= 0 and res['clr'] >= 0 and res['tilt_pen'] >= 0 and res['soft'] >= 0: break
            if k >= 109 and best['hard'] >= 0 and best['clr'] >= 0 and best['tilt_pen'] >= 0: break
            if k >= 129 and best['hard'] >= 0 and best['clr'] >= 0: break
        if best['clr'] < 0: n_clip += 1
        if best['hard'] < 0: N_OVERLAP[0] += 1
        pk = best['pk']; pk['vn'] = float(-np.dot(vin, pk['n']))
        planks.append(pk); obs.append(pk)
        if best['rail'] is not None:
            rails.append(best['rail']); obs.append(best['rail'])
        segs += best['segs']; chunks += best['chunks']
        obs, chunks = obs[-24:], chunks[-10:]           # keep a wider recent window to prevent switchback overlaps
        P, vin, side = best['Pn'], best['vin'], best['sd']
    D = None
    vfin = np.array([-0.4*vin[0], 0.0, 1.0])
    if loop:
        vfin = v0 - np.array([0.0, P[1]/tfall, 0.0])
        D = P + vfin*tfall + 0.5*G*tfall**2 - np.array([lane, 0.0, 0.0])
    fin = None
    obs_fin = obs + near_lead(P[2])[0]
    n_fin = 40 if loop else 80
    for k in range(n_fin):
        if not loop:
            ctr_x = 0.5*(lane_box[0] + lane_box[1]) if lane_box is not None else lane
            vx_f = float(np.clip(1.6*(ctr_x - P[0]) + rng.uniform(-0.4, 0.4), -0.9, 0.9))
            vz_f = float(rng.uniform(1.1, 2.4))
            vfin_try = np.array([vx_f, 0.0, vz_f])
        else:
            vfin_try = vfin
        pk = make_plank(P, vin, vfin_try, hits[-1][1], T[-1], len(hits) - 1, styles[-1],
                        sc=1.0 if k < (20 if loop else 40) else 0.84, lat_scale=1.0 if k < 20 else 0.0)
        chk = apart(pk, obs_fin)
        if lane_box is not None:
            bxs = box_pts(pk)[:, 0]
            chk += [float(bxs.min()) - lane_box[0], lane_box[1] - float(bxs.max())]
        h_hard = min([1.0] + chk)
        if not loop:
            F_fin = fl_pts(P, vfin_try, 0.45)
            c_arc = min([clearance(F_fin, pk) - (BALL_R - TOL)] + [clearance(F_fin, ob) - (BALL_R + 0.015) for ob in obs_fin])
            if not (np.dot(vin, pk['n']) < -0.2 and np.dot(vfin_try, pk['n']) > 0.1): c_arc = min(c_arc, -1.0)
            score = (min(h_hard, 0), min(c_arc, 0))
            if fin is None or score > fin[0]: fin = (score, pk, vfin_try)
            if h_hard >= 0 and c_arc >= 0: break
        else:
            score = (h_hard, 0.0)
            if fin is None or score > fin[0]: fin = (score, pk, vfin_try)
            if h_hard >= 0: break
    planks.append(fin[1])
    if loop:
        fin[1]['vn'] = float(-np.dot(vin, fin[1]['n']))
        om = np.cross(fin[1]['n'], vfin)/BALL_R*0.6
        segs[0].update(p0=P - D, v0=vfin, om=om)
        segs.append(dict(kind='f', t0=T[-1], t1=T[-1] + tfall, p0=P, v0=vfin, om=om))
    return segs, planks, rails, n_clip, D

# ---------- 4e2. joint two-ball layout (pastel_glass): both balls ride one shared descent line, each in its own lane ----------
DUO_X, DUO_HALF, DUO_MAX_GAP = 0.82, 0.68, 0.75         # lane centre, lane half width (m), longest hop (s)
def plan_duo(hits, styles, cx, rate, t0, obs):
    """One ball of the pair -> (segments, blocks, hops that clip). Height at every hit is -rate*(t - t0); obs is shared."""
    T = [h[0] for h in hits]
    at = lambda i, x: np.array([x, 0.0, -rate*(T[i] - t0)])
    P = at(0, cx)
    tfall = 0.45
    v0 = np.array([0.0, 0.0, -rate])
    vin = v0 + G*tfall
    start = P - v0*tfall - 0.5*G*tfall**2
    segs = [dict(kind='f', t0=T[0] - tfall, t1=T[0], p0=start, v0=v0, om=np.zeros(3))]
    prev = fl_pts(start, v0, tfall)
    planks, n_clip, side = [], 0, 1.0
    for i in range(len(T) - 1):
        gap = T[i+1] - T[i]
        best = None
        for k in range(160):
            sd = -side if (k < 60 or rng.random() < 0.5) else side
            if P[0] + sd*0.36 > cx + DUO_HALF - 0.12 or P[0] + sd*0.36 < cx - DUO_HALF + 0.12: sd = -sd
            x = float(np.clip(P[0] + sd*rng.uniform(0.36, 0.72), cx - DUO_HALF + 0.12, cx + DUO_HALF - 0.12))
            Pn = at(i + 1, x)
            vout = (Pn - P - 0.5*G*gap*gap)/gap
            pk = make_plank(P, vin, vout, hits[i][1], T[i], i, styles[i], False, 1.0 if k < 80 else 0.85, lat_scale=0.0)
            F = fl_pts(P, vout, gap)
            near = [o for o in obs if abs(o['c'][2] - P[2]) < 3.0]
            c = [clearance(F, pk) - (BALL_R - TOL), clearance(prev, pk) - (BALL_R - TOL)]
            c += [clearance(F, o) - BALL_R for o in near] + apart(pk, near)
            tilt = float(np.degrees(np.arccos(np.clip(pk['n'][2], -1.0, 1.0))))
            score = (-sum(v < 0 for v in c), min(0.0, min(c)), min(0.0, 40.0 - tilt))
            if best is None or score > best[0]: best = (score, pk, Pn, vout, F, x - P[0])
            if score == (0, 0.0, 0.0): break
        score, pk, Pn, vout, F, dx = best
        n_clip += score[0] < 0
        pk['vn'] = float(-np.dot(vin, pk['n']))
        planks.append(pk); obs.append(pk)
        segs.append(dict(kind='f', t0=T[i], t1=T[i+1], p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6))
        side = 1.0 if dx > 0 else -1.0
        vin, P, prev = vout + G*gap, Pn, F
    return segs, planks, n_clip

def eval_path(tt, segs):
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

def make_squash(planks):
    sq = np.zeros((N_FRAMES + 1, 4)); nsq = max(2, int(round(0.066*FPS)))
    for pk in planks:
        if pk['vn'] > HARD_V:
            f0 = int(np.ceil(pk['t']*FPS - 1e-6))
            for f in range(f0, f0 + nsq):
                if 0 <= f < N_FRAMES: sq[f] = [1.0, *pk['n']]
    return sq

tf = np.arange(N_FRAMES)/FPS
tf = np.r_[tf, LOOP_DURATION]                       # include the exact loop endpoint for state matching
if not TWO:
    hits = make_hits(real, True); T = [h[0] for h in hits]
    segs, planks, rails, n_clip, LOOP_D = plan_path(hits, block_styles(T), loop=True)
    ball, omega = eval_path(tf, segs)
    BALLS = [(ball, omega, make_squash(planks))]
    n_real = len(real)
elif BLOCK_ORDER == ("xylo", "metalplate"):            # joint layout: the pair stays level by construction
    vs = sorted([[o for o in v if 0.0 <= o <= DUR - 0.05] for v in VOICES], key=len, reverse=True)
    side2 = 1.0 if len(VOICES[0]) >= len(VOICES[1]) else -1.0
    hitsA, hitsB = [make_hits(v, max_gap=DUO_MAX_GAP) for v in vs]
    TA, TB = [h[0] for h in hitsA], [h[0] for h in hitsB]
    stA, stB = block_styles(TA, " (ball 1)"), block_styles(TB, " (ball 2)", 1)
    t0 = min(TA[0], TB[0])
    for h, T_, st_ in ((hitsA, TA, stA), (hitsB, TB, stB)):  # a ball whose part starts late gets a silent first block, so both open level
        if T_[0] - t0 > 0.2: h.insert(0, (t0, False)); T_.insert(0, t0); st_.insert(0, st_[0])
    tried = []
    for rate in (1.4, 1.8, 2.2, 2.6):                   # slowest descent with the fewest clipping hops wins
        shared = []
        a = plan_duo(hitsA, stA, -side2*DUO_X, rate, t0, shared)
        b = plan_duo(hitsB, stB, side2*DUO_X, rate, t0, shared)
        tried.append((a[2] + b[2], rate, a, b))
        print(f"Joint layout: descent {rate} m/s -> {a[2] + b[2]} clipping hops")
        if a[2] + b[2] == 0: break
    n_clip, rate, (segA, plA, _), (segB, plB, _) = min(tried, key=lambda r: r[:2])
    N_OVERLAP[0] = n_clip
    planks, rails, LOOP_D = plA + plB, [], None
    ball, omega = eval_path(tf, segA); ball2, omega2 = eval_path(tf, segB)
    BALLS = [(ball, omega, make_squash(plA)), (ball2, omega2, make_squash(plB))]
    n_real = len(set(vs[0]) | set(vs[1]))
    CAM_D *= 0.96
else:                                                   # fixed parallel dual lanes with 0.40 m inner divider and 1.24 m room per lane
    vs = sorted([[o for o in v if 0.0 <= o <= DUR - 0.05] for v in VOICES], key=len, reverse=True)
    side2 = 1.0 if len(VOICES[0]) >= len(VOICES[1]) else -1.0     # low notes left of high notes
    laneA = -0.82 if side2 > 0 else 0.82
    laneB = 0.82 if side2 > 0 else -0.82
    boxA = (-1.44, -0.20) if laneA < 0 else (0.20, 1.44)
    boxB = (-1.44, -0.20) if laneB < 0 else (0.20, 1.44)
    max_g2 = max(1.45, GAP_RAIL + 0.65)                 # avoids splitting long ending holds into 3 stacked micro-rails
    hitsA = make_hits(vs[0], max_gap=max_g2); TA = [h[0] for h in hitsA]
    hitsB = make_hits(vs[1], max_gap=max_g2); TB = [h[0] for h in hitsB]
    _gapsA = [drop_for(b - a) for a, b in zip(vs[0][:-1], vs[0][1:]) if b - a < GAP_RAIL]
    _gapsB = [drop_for(b - a) for a, b in zip(vs[1][:-1], vs[1][1:]) if b - a < GAP_RAIL]
    _rateA = float(np.mean(_gapsA) if _gapsA else DROP_MIN)*max(1, len(vs[0]))/DUR
    _rateB = float(np.mean(_gapsB) if _gapsB else DROP_MIN)*max(1, len(vs[1]))/DUR
    rate = float(np.clip(0.72*max(_rateA, _rateB), 0.52, 0.92))   # calmer shared descent keeps dense runs & rails synced
    ZL = (rate, TA[0], 0.0)
    LOOP_D = None
    segA, plA, rlA, ncA, _ = plan_path(hitsA, block_styles(TA, " (ball 1)"), laneA, 0.28, zline=ZL, lane_box=boxA)
    tl = np.arange(segA[0]['t0'], TA[-1], 1/120); pl, _ = eval_path(tl, segA)
    lead = dict(t=tl, p=pl, obs=[(pk, pk['c'][2] - 0.5, pk['c'][2] + 0.5) for pk in plA]
                              + [(r, r['pts'][:, 2].min() - 0.3, r['pts'][:, 2].max() + 0.3) for r in rlA])
    lead['lo'] = np.array([lo for _, lo, _ in lead['obs']]); lead['hi'] = np.array([hi for _, _, hi in lead['obs']])
    segB, plB, rlB, ncB, _ = plan_path(hitsB, block_styles(TB, " (ball 2)", 1), laneB, 0.28, lead, ZL, lane_box=boxB)
    planks, rails, n_clip = plA + plB, rlA + rlB, ncA + ncB
    ball, omega = eval_path(tf, segA); ball2, omega2 = eval_path(tf, segB)
    BALLS = [(ball, omega, make_squash(plA)), (ball2, omega2, make_squash(plB))]
    n_real = len(set(vs[0]) | set(vs[1]))
    CAM_D *= 0.96                                       # closer two-ball base (~3.94 m)
squash = BALLS[0][2]

# ---------- 4f2. safety pass: shrink overlapping blocks toward hit point, floored above ball diameter ----------
def shrink(pk, f):
    Tk = 2*pk['half'][2]*(f if pk['half'][2] > 0.06 else 1.0)
    off = (pk['c'] - (pk['bp'] - pk['n']*(BALL_R + pk['half'][2]))) @ pk['a']
    pk['c'] = pk['bp'] - pk['n']*(BALL_R + CONTACT_MARGIN + Tk/2) + pk['a']*off*f
    pk['L'] *= f; pk['D'] *= f
    pk['half'] = np.array([pk['L'], pk['D'], Tk])/2
    tuck = 0.018 if pk['style'] in ("xylo", "metalplate") else 0.0
    base = pk['c'] - pk['n']*(pk['half'][2] + tuck) + pk['b']*(pk['D']/2 - 0.03)
    pk['anchors'] = [base + pk['a']*0.3*pk['L'], base - pk['a']*0.3*pk['L']]
_all = planks + rails
_z = np.array([o['c'][2] if 'c' in o else o['pts'][:, 2].mean() for o in _all])
_min_L = 0.34                                           # wider than 2*BALL_R (0.26 m) so blocks stay readable
n_shrunk = 0
for _ in range(20):
    moved = False
    for i, pk in enumerate(planks):
        near = [o for j, o in enumerate(_all) if j != i and abs(_z[j] - _z[i]) < 4.0]
        if min([1.0] + apart(pk, near)) < 0 and pk['L'] > _min_L + 1e-4:
            shrink(pk, max(0.88, _min_L/pk['L'])); moved = True; n_shrunk += 1
    if not moved: break
if n_shrunk: print(f"{n_shrunk} block size steps taken so no blocks, pins or rails overlap")
CTR = ball if not TWO else 0.5*(ball + ball2)

# ---------- 4f3. loop: the opening blocks repeat below the end (still dark), the closing ones above the start (already lit) ----------
def shifted(o, d, dt, src):
    c = dict(o, anchors=[a + d for a in o['anchors']], src=src)
    for k in ('c', 'bp', 'pts', 'front', 'back', 'body'):
        if k in c: c[k] = c[k] + d
    if 't' in c: c['t'] = c['t'] + dt
    return c
if LOOP_D is not None:
    assert np.allclose(ball[-1] - ball[0], LOOP_D, atol=1e-6) and abs(LOOP_D[1]) < 1e-9, "loop does not close"
    _zo = lambda o: o['c'][2] if 'c' in o else o['pts'][:, 2].mean()
    planks, rails = [L + [shifted(o, LOOP_D, LOOP_DURATION, j) for j, o in enumerate(L) if _zo(o) > ball[0, 2] - 9.0]
                       + [shifted(o, -LOOP_D, -LOOP_DURATION, j) for j, o in enumerate(L) if _zo(o) < ball[-1, 2] + 8.0]
                     for L in (planks, rails)]
    print(f"Loop: the replay starts {-LOOP_D[2]:.1f} m lower in the same scene, so the last frame runs into the first")
def smooth(v, s, d):
    if LOOP_D is None: return gaussian_filter1d(v, s, mode='nearest')
    return gaussian_filter1d(np.r_[v[:-1] - d, v[:-1], v[:-1] + d, v[-1] + d], s, mode='nearest')[N_FRAMES:2*N_FRAMES + 1]

# ---------- 4g. camera: close, smooth tracking + full-bounds horizontal safety (balls, blocks, and rails stay on screen) ----------
PPX, PPY = W/2.0, 0.50*H
def cam_axes(f, rl):
    r = np.cross(f, [0.0, 0.0, 1.0]); r = r/np.linalg.norm(r)
    u = np.cross(r, f); c, s = np.cos(rl), np.sin(rl)
    return c*r + s*u, -s*r + c*u
def proj(X, C, f, r, u):
    d = X - C; z = d @ f; zs = np.maximum(z, 1e-3)
    return np.stack([PPX + FOCAL*(d @ r)/zs, PPY - FOCAL*(d @ u)/zs], -1), z
def smooth_max(v, win, sig):
    if LOOP_D is None:
        return gaussian_filter1d(maximum_filter1d(v, win, mode='nearest'), sig, mode='nearest')
    m = maximum_filter1d(v[:-1], win, mode='wrap')
    g = gaussian_filter1d(m, sig, mode='wrap')
    return np.r_[g, g[0]]
yaw  = np.radians(CAM_YAW_DEG) + 0.025*np.sin(2*np.pi*tf/LOOP_DURATION)
pit  = np.radians(CAM_PITCH_DEG) + 0.008*np.sin(2*np.pi*tf/LOOP_DURATION + 0.5)
roll = np.radians(CAM_ROLL_DEG) + 0.012*np.sin(2*np.pi*tf/LOOP_DURATION) + 0.006*np.sin(4*np.pi*tf/LOOP_DURATION + 1.0)
fwd  = np.stack([np.sin(yaw)*np.cos(pit), np.cos(yaw)*np.cos(pit), -np.sin(pit)], axis=1)
r_ax = np.cross(fwd, [0.0, 0.0, 1.0]); r_ax /= np.linalg.norm(r_ax, axis=1, keepdims=True)
u_ax = np.cross(r_ax, fwd)
_cr, _sr = np.cos(roll)[:, None], np.sin(roll)[:, None]
r_ax, u_ax = _cr*r_ax + _sr*u_ax, -_sr*r_ax + _cr*u_ax
KW, KH = W/FOCAL, H/FOCAL
_balls = np.stack([b[0] for b in BALLS])
_ldx, _ldz = (0.0, 0.0) if LOOP_D is None else (LOOP_D[0], LOOP_D[2])
_pad_x, _pad_y, _mr = 0.065*W, 0.06*H, 1.6*BALL_R
_alL, _alR = (PPX - _pad_x)/FOCAL, (W - _pad_x - PPX)/FOCAL
_beT, _beB = (PPY - _pad_y)/FOCAL, (H - _pad_y - PPY)/FOCAL
def balls_px(cam):
    d = _balls - cam; z = (d*fwd).sum(-1)
    return np.stack([PPX + FOCAL*(d*r_ax).sum(-1)/z, PPY - FOCAL*(d*u_ax).sum(-1)/z], -1), z
def need_dist(cx, cz):
    aim = np.stack([cx, np.zeros_like(cx), cz], axis=1)
    dB = _balls - aim[None]
    df, dr, du = (dB*fwd[None]).sum(-1), (dB*r_ax[None]).sum(-1), (dB*u_ax[None]).sum(-1)
    req = np.maximum.reduce([(-dr + _mr)/_alL - df, (dr + _mr)/_alR - df,
                             (du + _mr)/_beT - df, (-du + _mr)/_beB - df, 0.8 - df]).max(axis=0)
    return np.maximum(CAM_D, req)

# Gather all block corners & rail samples so visible blocks/rails stay inside the left/right edges
_sx_list = [p['c'] + (BOXU*p['half']) @ p['Rm'].T for p in planks]
for _r in rails:
    _sx_list.append(_r['front'][::4])
    _sx_list.append(_r['back'][::4])
_sx_pts = np.vstack(_sx_list) if _sx_list else np.zeros((0, 3))
_sx_ord = np.argsort(_sx_pts[:, 2]) if len(_sx_pts) else np.zeros(0, dtype=int)
_sx_pts = _sx_pts[_sx_ord]
_sx_z = _sx_pts[:, 2]
_pad_sx = 0.032*W
_alL_s, _alR_s = (PPX - _pad_sx)/FOCAL, (W - _pad_sx - PPX)/FOCAL
_beT_s, _beB_s = (PPY - 0.005*H)/FOCAL, (H - PPY - 0.005*H)/FOCAL   # only check geometry actually inside the vertical view
def need_scene_x(cx, cz, dist_est):
    if not len(_sx_pts): return np.full_like(cx, CAM_D)
    req = np.full(len(cx), CAM_D, np.float64)
    step = max(1, FPS // 20)
    idxs = np.arange(0, len(cx), step)
    if idxs[-1] != len(cx) - 1: idxs = np.r_[idxs, len(cx) - 1]
    for i in idxs:
        band = 0.52*KH*max(CAM_D, float(dist_est[i])) + 0.35
        j0 = int(np.searchsorted(_sx_z, cz[i] - band, 'left'))
        j1 = int(np.searchsorted(_sx_z, cz[i] + band, 'right'))
        if j1 <= j0: continue
        pts = _sx_pts[j0:j1]
        aim = np.array([cx[i], 0.0, cz[i]])
        d = pts - aim
        df = d @ fwd[i]; dr = d @ r_ax[i]; du = d @ u_ax[i]
        z_cam = df + float(dist_est[i])
        vis = (z_cam > 0.8) & (du <= _beT_s*z_cam) & (du >= -_beB_s*z_cam)
        if not vis.any(): continue
        d_req = np.maximum(-dr[vis]/_alL_s - df[vis], dr[vis]/_alR_s - df[vis]).max()
        req[i] = max(CAM_D, float(d_req))
    if step > 1:
        req = np.interp(np.arange(len(cx)), idxs, req[idxs])
    return req

fx_ = smooth(CTR[:, 0], 0.72*FPS, _ldx)
fz_ = smooth(CTR[:, 2], 0.52*FPS, _ldz)
if TWO and plA and plB:                                 # bias opening aim down toward both opening blocks so top wall isn't mostly blank
    _open_drop = float(CTR[0, 2] - min(plA[0]['c'][2], plB[0]['c'][2]))
    if _open_drop > 0.15:
        fz_ = fz_ - min(0.80, 0.85*_open_drop)*np.exp(-tf/0.55)
_dx_l = r_ax[:, 0] + _alL*fwd[:, 0]; _dx_r = r_ax[:, 0] - _alR*fwd[:, 0]
_qx = _balls - np.stack([np.zeros_like(fz_), np.zeros_like(fz_), fz_], axis=1)[None] + (fwd*CAM_D)[None]
_cx_hi = ((_qx*(r_ax + _alL*fwd)[None]).sum(-1) - _mr).min(axis=0)/np.maximum(_dx_l, 1e-3)
_cx_lo = ((_qx*(r_ax - _alR*fwd)[None]).sum(-1) + _mr).max(axis=0)/np.maximum(_dx_r, 1e-3)
_tx = np.where(_cx_lo <= _cx_hi, np.clip(fx_, _cx_lo, _cx_hi), 0.5*(_cx_lo + _cx_hi))
fx_ = fx_ + smooth(_tx - fx_, 0.35*FPS, 0.0)
_dz_t = u_ax[:, 2] - _beT*fwd[:, 2]; _dz_b = u_ax[:, 2] + _beB*fwd[:, 2]
_qz = _balls - np.stack([fx_, np.zeros_like(fx_), np.zeros_like(fx_)], axis=1)[None] + (fwd*CAM_D)[None]
_cz_lo = ((_qz*(u_ax - _beT*fwd)[None]).sum(-1) + _mr).max(axis=0)/np.maximum(_dz_t, 1e-3)
_cz_hi = ((_qz*(u_ax + _beB*fwd)[None]).sum(-1) - _mr).min(axis=0)/np.maximum(_dz_b, 1e-3)
_tz = np.where(_cz_lo <= _cz_hi, np.clip(fz_, _cz_lo, _cz_hi), 0.5*(_cz_lo + _cz_hi))
fz_ = fz_ + smooth(_tz - fz_, 0.30*FPS, 0.0)

# Tight local smooth pullback covering balls + on-screen block/rail side edges (zooms back in promptly after wide spots)
_req_b = need_dist(fx_, fz_)
_req_s = need_scene_x(fx_, fz_, _req_b)
_need = np.maximum(_req_b, _req_s)
_dist = smooth_max(_need, 2*int(0.55*FPS) + 1, 0.30*FPS)
_resid = np.maximum(0.0, _need - _dist)
if _resid.max() > 0:
    _dist = _dist + smooth_max(_resid, 2*int(0.32*FPS) + 1, 0.20*FPS)
_dist = np.maximum(_dist, _need)
_req_s2 = need_scene_x(fx_, fz_, _dist)
_resid2 = np.maximum(0.0, _req_s2 - _dist)
if _resid2.max() > 0:
    _dist = _dist + smooth_max(_resid2, 2*int(0.25*FPS) + 1, 0.16*FPS)
_dist = np.maximum(_dist, _req_s2)

cam = np.stack([fx_, np.zeros_like(fx_), fz_], axis=1) - fwd*_dist[:, None]
_q, _z = balls_px(cam); _m = 1.6*FOCAL*BALL_R/_z
_in = float(np.minimum.reduce([_q[..., 0] - _m, W - _q[..., 0] - _m, _q[..., 1] - _m, H - _q[..., 1] - _m]).min())
_edge = float(np.minimum.reduce([_q[..., 0], W - _q[..., 0], _q[..., 1], H - _q[..., 1]]).min())
# Check horizontal margin across all visible blocks & rails at final camera distance
_s_edge = W
if len(_sx_pts):
    _chk = np.arange(0, len(fx_), max(1, FPS // 10))
    for _i in _chk:
        _band = 0.54*KH*float(_dist[_i]) + 0.35
        _j0 = int(np.searchsorted(_sx_z, fz_[_i] - _band, 'left'))
        _j1 = int(np.searchsorted(_sx_z, fz_[_i] + _band, 'right'))
        if _j1 <= _j0: continue
        _pq, _pz = proj(_sx_pts[_j0:_j1], cam[_i], fwd[_i], r_ax[_i], u_ax[_i])
        _v = (_pz > 0.8) & (_pq[:, 1] >= -10) & (_pq[:, 1] <= H + 10)
        if _v.any():
            _s_edge = min(_s_edge, float(np.minimum(_pq[_v, 0], W - _pq[_v, 0]).min()))
_max_dz_msg = f", max |dz| {float(np.abs(ball[:, 2] - ball2[:, 2]).max()):.2f} m" if TWO else ""
print(f"Camera: balls >= {_edge:.0f} px from edge, blocks/rails >= {_s_edge:.0f} px from side edges; distance {_z.min():.1f}-{_z.max():.1f} m{_max_dz_msg}" if _in >= 0
      else f"WARNING: a ball still gets within {-_in:.0f} px of leaving the frame{_max_dz_msg}")

# ---------- 4h. watermark positions on the wall ----------
wm_width = 0.70*W/FOCAL*(CAM_D + WALL_Y)
wms = []
if True:                                             # decoration spots down the wall (much sparser when watermark is the only wall item)
    z = CTR[:, 2].max() - 3.0; dzw = (10.5 if (NO_DECOR and WM_EMBOSS_DARK) else 3.0)*max(1.0, float(_z.mean())/4.1); zlo = CTR[:, 2].min() - 6.0
    if LOOP_D is not None:                              # a whole number of watermarks per loop
        dzw = -LOOP_D[2]/max(1, round(-LOOP_D[2]/dzw)); zlo = z + LOOP_D[2] + 0.5*dzw
    while z > zlo:
        k = int(np.argmin(np.abs(CTR[:, 2] - z)))
        wms.append((float(fx_[k]), float(z)))
        z -= dzw
    WM_N = len(wms)                                     # spots per loop: the same decoration returns at the same spot
    if LOOP_D is not None: wms = [(x + s*LOOP_D[0], z + s*LOOP_D[2]) for s in (-1, 0, 1) for x, z in wms]

_tilts = [float(np.degrees(np.arccos(np.clip(p['n'][2], -1.0, 1.0)))) for p in planks]
print(f"{n_real} notes ({n_real/DUR:.1f} per second) | {len(rails)} rails | {DUR:.1f} s | "
      f"{N_FRAMES} frames at {W}x{H}, {FPS} fps | hops that still clip: {n_clip} (objects touching: {N_OVERLAP[0]})"
      + (f" | tilt max {max(_tilts):.0f} deg ({sum(t > 48 for t in _tilts)}/{len(_tilts)} > 48)" if _tilts else ""))
