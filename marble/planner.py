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
N_FRAMES = int(np.floor(DUR*FPS))

# ---------- 4b. constants ----------
BALL_R = 0.13
M      = BALL_R/28.0
g, vy  = GRAV*M, VY_BOUNCE*M
G      = np.array([0.0, 0.0, -g])
Yv     = np.array([0.0, 1.0, 0.0])
PLANK_T, ROD_R = 0.055, 0.012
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
TWO = VOICES is not None
if TWO: MAX_RAIL_GAP = 1.6                              # shorter rails keep the two balls close together

def make_hits(real):
    """(time, audible) for every block: the notes, plus silent ones that split long pauses into several rails."""
    if not real: real = list(np.arange(0.5, max(0.6, DUR - 0.1), 0.5))
    hits = []
    if real[0] > 0.6: hits.append((0.2, False))
    hits += [(o, True) for o in real]
    hits.append((DUR + 1.0, False))
    tmp = [hits[0]]
    for tb, ab in hits[1:]:
        ta = tmp[-1][0]; gap = tb - ta
        if gap > MAX_RAIL_GAP:                          # very long pause -> several rails
            m = int(np.ceil(gap/MAX_RAIL_GAP))
            tmp += [(ta + k*gap/m, False) for k in range(1, m)]
        tmp.append((tb, ab))
    return tmp

if len(BLOCK_ORDER) > 1:
    sec_t, sec_lab = find_sections(MIX_AUDIO)
    assert len(sec_lab) == len(sec_t) + 1 and min(sec_lab) >= 0
    print("Sections:", "  ".join(f"{a:.1f}s {BLOCK_ORDER[l % len(BLOCK_ORDER)]}" for a, l in zip(np.r_[0.0, sec_t], sec_lab)))
else:
    sec_t = np.array([])

def block_styles(T, who=""):
    """Block family per hit: the theme's section family, overridden by a recognised instrument."""
    if len(BLOCK_ORDER) > 1:
        st = [BLOCK_ORDER[sec_lab[int(np.searchsorted(sec_t, t, side='right'))] % len(BLOCK_ORDER)] for t in T]
    else:
        st = [BLOCK_ORDER[0]]*len(T)
    if INSTRUMENTS:                                     # a recognised instrument overrides the theme's block for that hit
        INSTR = instrument_blocks(T)
        st = [i or s for i, s in zip(INSTR, st)]
        runs = [(t, i) for k, (t, i) in enumerate(zip(T, INSTR)) if k == 0 or i != INSTR[k - 1]]
        print(f"Instruments{who}:", "  ".join(f"{t:.1f}s {i or '(theme)'}" for t, i in runs))
    return st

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

BOXU = np.array([[i, j, k] for i in (-1, -0.5, 0, 0.5, 1) for j in (-1, 0, 1) for k in (-1, 1)], float)
def box_pts(ob):                                        # points over a block's whole box, to test it against other things
    return ob['c'] + (BOXU*ob['half']) @ ob['Rm'].T
GAPM = 0.02                                             # gap kept between any two blocks, pins or rails (m)
def apart(pk, obs):
    """How clear a new block is of the nearby blocks, their pins and rails (negative = they overlap)."""
    q = box_pts(pk); out = []
    for ob in obs:
        out.append(clearance(q, ob) - GAPM)             # its box against their box, pins and rail
        if 'c' in ob: out.append(clearance(box_pts(ob), pk) - GAPM)   # their box against its box and pins
    return out

def make_plank(Pc, vin, vout, audible, t, k, style, small=False, sc=1.0):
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
    L, Dp = L*sc, Dp*sc                                 # sc < 1: last resort, a smaller block that fits between its neighbours
    c = Pc - n*(BALL_R + Tk/2) + a*float(rng.uniform(-0.2, 0.2))*L
    base = c - n*(Tk/2) + b*(Dp/2 - 0.03)
    return dict(c=c, a=a, b=b, n=n, L=L, D=Dp, rgb=rgb, t=t, audible=audible, vn=0.0, style=style, bp=Pc.copy(),
                Rm=np.stack([a, b, n], axis=1), half=np.array([L, Dp, Tk])/2,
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
def plan_path(hits, styles, lane=0.0, xl=XLIM, lead=None, zline=None):
    """One ball through its notes -> (path segments, blocks, rails, hops that clip).
    lane, xl = the x range the ball keeps to (with lead: lane = its side offset from the first ball).
    lead = the first ball: this ball keeps beside it (same height, on screen together, never touching) and avoids its blocks.
    zline = (rate m/s, t0, z0): the descent line both balls aim at, so they stay level."""
    T = [h[0] for h in hits]
    tfall = max(0.45, T[0] + 0.05)
    def lead_at(tt):                                    # the first ball's position at these times
        return np.stack([np.interp(tt, lead['t'], lead['p'][:, j]) for j in range(3)], axis=1)
    P = np.array([lane, 0.0, 0.0]) if lead is None else lead_at([T[0]])[0] + np.array([lane, 0.0, 0.0])
    vin = G*tfall
    start = P - 0.5*G*tfall**2
    segs = [dict(kind='f', t0=T[0] - tfall, t1=T[0], p0=start, v0=np.zeros(3), om=np.zeros(3))]
    chunks = [fl_pts(start, np.zeros(3), tfall)]
    obs, planks, rails = [], [], []
    side, n_clip = 1.0, 0

    def near_lead(z):                                   # the first ball's blocks, rails and path around this height
        if lead is None: return [], []
        o = [lead['obs'][j][0] for j in np.nonzero((lead['lo'] < z + 2.5) & (lead['hi'] > z - 5.0))[0]]
        m = (lead['p'][:, 2] < z + 1.5) & (lead['p'][:, 2] > z - 4.0)
        return o, ([lead['p'][m]] if m.any() else [])

    def attempt_gap(i, P, vin, pref, k):
        ta, tb = T[i], T[i+1]; gap = tb - ta
        widen = 1.0 + 0.07*min(k, 39); sc = 1.0 if k < 60 else 0.75 if k < 90 else 0.55
        parts, hard = [], [1.0]                         # hard = objects overlapping each other: never allowed if avoidable
        lob, lch = near_lead(P[2]); obs_ = obs + lob; chunks_ = chunks + lch
        def room(Pn):                                   # the next block goes under Pn: leave space for it beside the first ball's things
            return [clearance(Pn[None], ob) - 0.30 for ob in near_lead(Pn[2])[0]]
        def beside(pts, t0, t1, end):                   # beside the first ball: apart, on screen together, similar height
            q = lead_at(np.linspace(t0, t1, len(pts)))
            return [float(np.linalg.norm(pts - q, axis=1).min()) - 0.45, 3.2 - float(np.abs(pts[:, 0] - q[:, 0]).max()),
                    4.5 - abs(float(end[2] - q[-1, 2]))]
        if gap < GAP_RAIL:                                              # ---- normal hop ----
            small = gap < 0.25
            sd = pref if k % 3 != 2 else -pref
            step = sd*max(0.34 if small else 0.42, HSPEED*float(rng.uniform(0.6, 1.3))*min(gap, 0.7))*widen
            yj = float(np.clip(rng.normal(0, 0.02), -0.04, 0.04))
            if zline is None: dz = drop_for(gap)
            else: dz = float(np.clip(P[2] - (zline[2] - zline[0]*(tb - zline[1])), -0.4, DROP_MAX))   # aim at the shared line
            Pn = np.array([P[0] + step, yj, P[2] - dz*float(rng.uniform(0.9, 1.12))])
            vout = (Pn - P - 0.5*G*gap*gap)/gap
            pk = make_plank(P, vin, vout, hits[i][1], ta, i, styles[i], small, sc)
            F = fl_pts(P, vout, gap)
            parts.append(clearance(F, pk) - (BALL_R - TOL))
            hard += apart(pk, obs_)                     # blocks, pins and rails never overlap
            if lead is not None: parts += beside(F, ta, tb, Pn); hard += room(Pn)
            parts += [clearance(F, ob) - (BALL_R + 0.01) for ob in obs_]
            parts += [clearance(ch, pk) - (BALL_R - TOL) for ch in chunks_]
            res = dict(pk=pk, rail=None, chunks=[F], Pn=Pn, vin=vout + G*gap, sd=sd,
                       segs=[dict(kind='f', t0=ta, t1=tb, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6)])
        else:                                                           # ---- hop -> rail -> hop ----
            ctr = lane if lead is None else lead_at([ta])[0, 0] + lane
            sd0 = -float(np.sign(P[0] - ctr)) if abs(P[0] - ctr) > 0.3 else pref
            sd = sd0 if k % 4 != 3 else -sd0
            f_lo, f_hi = (0.22, 0.28) if gap < 1.4 else (0.30, 0.36)
            tf1 = float(rng.uniform(f_lo, f_hi)); tf2 = float(rng.uniform(f_lo, f_hi))
            Ps = np.array([P[0] + sd*float(rng.uniform(0.5, 0.8))*widen, P[1],
                           P[2] - drop_for(tf1)*float(rng.uniform(1.0, 1.3))])
            vout = (Ps - P - 0.5*G*tf1*tf1)/tf1
            if zline is not None:                       # move the rail up or down so the ball lands back on the shared line
                rl = make_rail(Ps, vout + G*tf1, sd, gap - tf1 - tf2)
                drop = Ps[2] - fl_pts(rl['pts'][-1], rl['ve'], tb - (ta + tf1 + rl['tc'][-1]))[-1, 2]
                Ps[2] = min(P[2] + 0.3, zline[2] - zline[0]*(tb - zline[1]) + drop)
                vout = (Ps - P - 0.5*G*tf1*tf1)/tf1
            pk = make_plank(P, vin, vout, hits[i][1], ta, i, styles[i], sc=sc)   # block before rail
            F1 = fl_pts(P, vout, tf1)
            rl = make_rail(Ps, vout + G*tf1, sd, gap - tf1 - tf2)
            t_r0 = ta + tf1; t_r1 = t_r0 + rl['tc'][-1]; tf2 = tb - t_r1
            F2 = fl_pts(rl['pts'][-1], rl['ve'], tf2)
            RP = rl['pts'][::4]
            parts += [clearance(F1, pk) - (BALL_R - TOL), clearance(F1, rl) - (BALL_R - TOL),
                      clearance(F2, rl) - (BALL_R - TOL), clearance(F2, pk) - (BALL_R + 0.01),
                      clearance(RP, pk) - (BALL_R + 0.01),
                      clearance(rl['body'], pk) - 0.03]
            hard += apart(pk, obs_) + [clearance(rl['body'], pk) - 0.03]
            if lead is not None:
                parts += beside(F1, ta, t_r0, F1[-1]) + beside(rl['pts'], t_r0, t_r1, rl['pts'][-1]) + beside(F2, t_r1, tb, F2[-1])
                hard += room(F2[-1])
            for ob in obs_:
                parts += [clearance(F1, ob) - (BALL_R + 0.01), clearance(F2, ob) - (BALL_R + 0.01),
                          clearance(RP, ob) - (BALL_R + 0.01)]
                hard.append(clearance(rl['body'], ob) - 0.03)    # the rail keeps clear of blocks, pins and other rails
            for ch in chunks_:
                parts += [clearance(ch, pk) - (BALL_R - TOL), clearance(ch, rl) - (BALL_R + 0.01)]
            res = dict(pk=pk, rail=rl, chunks=[F1, RP, F2], Pn=F2[-1], vin=rl['ve'] + G*tf2, sd=sd,
                       segs=[dict(kind='f', t0=ta, t1=t_r0, p0=P, v0=vout, om=np.cross(pk['n'], vout)/BALL_R*0.6),
                             dict(kind='r', t0=t_r0, t1=t_r1, tc=rl['tc'], pts=rl['pts'], om=rl['om']),
                             dict(kind='f', t0=t_r1, t1=tb, p0=rl['pts'][-1], v0=rl['ve'], om=rl['om'][-1])])
        if not (np.dot(vin, pk['n']) < -0.2 and np.dot(vout, pk['n']) > 0.1): parts.append(-1.0)
        res['hard'] = min(hard); res['clr'] = min(parts + hard)
        return res

    for i in range(len(hits) - 1):
        ctr = lane if lead is None else lead_at([T[i]])[0, 0] + lane    # with two balls: a spot beside the first ball
        if P[0] > ctr + xl: pref = -1.0
        elif P[0] < ctr - xl: pref = 1.0
        else: pref = -side if rng.random() < 0.65 else side
        best = None
        for k in range(120):                            # first try that is fully clear wins; overlapping objects rank last
            res = attempt_gap(i, P, vin, pref, k)
            if best is None or (min(res['hard'], 0), res['clr']) > (min(best['hard'], 0), best['clr']): best = res
            if res['clr'] >= 0 or (k >= 39 and best['hard'] >= 0): break
        if best['clr'] < 0: n_clip += 1
        pk = best['pk']; pk['vn'] = float(-np.dot(vin, pk['n']))
        planks.append(pk); obs.append(pk)
        if best['rail'] is not None:
            rails.append(best['rail']); obs.append(best['rail'])
        segs += best['segs']; chunks += best['chunks']
        obs, chunks = obs[-16:], chunks[-6:]             # recent blocks/rails to keep clear of
        P, vin, side = best['Pn'], best['vin'], best['sd']
    fin = None                                          # the block after the last note: also kept clear of its neighbours
    for k in range(40):
        pk = make_plank(P, vin, np.array([-0.4*vin[0], 0.0, 1.0]), False, T[-1], len(hits) - 1, styles[-1], sc=1.0 if k < 20 else 0.7)
        h = min([1.0] + apart(pk, obs + near_lead(P[2])[0]))
        if fin is None or h > fin[0]: fin = (h, pk)
        if h >= 0: break
    planks.append(fin[1])
    return segs, planks, rails, n_clip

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
    sq = np.zeros((N_FRAMES, 4)); nsq = max(2, int(round(0.066*FPS)))
    for pk in planks:
        if pk['vn'] > HARD_V:
            f0 = int(np.ceil(pk['t']*FPS - 1e-6))
            for f in range(f0, f0 + nsq):
                if 0 <= f < N_FRAMES: sq[f] = [1.0, *pk['n']]
    return sq

tf = np.arange(N_FRAMES)/FPS
if not TWO:
    hits = make_hits(real); T = [h[0] for h in hits]
    segs, planks, rails, n_clip = plan_path(hits, block_styles(T))
    ball, omega = eval_path(tf, segs)
    BALLS = [(ball, omega, make_squash(planks))]
    n_real = len(real)
else:                                                   # the busier hand plans freely; the other follows its height in the next lane
    OFF = 1.5                                           # how far the second ball keeps to the side of the first
    vs = sorted([[o for o in v if 0.12 <= o <= DUR - 0.05] for v in VOICES], key=len, reverse=True)
    side2 = 1.0 if len(VOICES[0]) >= len(VOICES[1]) else -1.0     # low notes left of high notes
    hitsA = make_hits(vs[0]); TA = [h[0] for h in hitsA]
    rate = float(np.mean([drop_for(b - a) for a, b in zip(onsets[:-1], onsets[1:]) if b - a < GAP_RAIL]))*len(onsets)/DUR
    ZL = (rate, TA[0], 0.0)                             # the natural descent of the whole song, shared by both balls
    segA, plA, rlA, ncA = plan_path(hitsA, block_styles(TA, " (ball 1)"), -0.75, 1.0, zline=ZL)
    tl = np.arange(segA[0]['t0'], TA[-1], 1/120); pl, _ = eval_path(tl, segA)   # only where the path exists (np.interp holds the ends)
    lead = dict(t=tl, p=pl, obs=[(pk, pk['c'][2] - 0.5, pk['c'][2] + 0.5) for pk in plA]
                              + [(r, r['pts'][:, 2].min() - 0.3, r['pts'][:, 2].max() + 0.3) for r in rlA])
    lead['lo'] = np.array([lo for _, lo, _ in lead['obs']]); lead['hi'] = np.array([hi for _, _, hi in lead['obs']])
    hitsB = make_hits(vs[1]); TB = [h[0] for h in hitsB]
    segB, plB, rlB, ncB = plan_path(hitsB, block_styles(TB, " (ball 2)"), side2*OFF, 0.5, lead, ZL)
    planks, rails, n_clip = plA + plB, rlA + rlB, ncA + ncB
    ball, omega = eval_path(tf, segA); ball2, omega2 = eval_path(tf, segB)
    BALLS = [(ball, omega, make_squash(plA)), (ball2, omega2, make_squash(plB))]
    n_real = len(set(vs[0]) | set(vs[1]))
    CAM_D *= 1.3                                        # pull back so both balls fit
squash = BALLS[0][2]

# ---------- 4f2. safety pass: any block still touching another block, pin or rail shrinks toward its hit point until clear ----------
def shrink(pk, f):
    Tk = 2*pk['half'][2]*(f if pk['half'][2] > 0.06 else 1.0)          # thick blocks (cubes) get thinner too
    off = (pk['c'] - (pk['bp'] - pk['n']*(BALL_R + pk['half'][2]))) @ pk['a']  # sideways offset of the block from the hit point
    pk['c'] = pk['bp'] - pk['n']*(BALL_R + Tk/2) + pk['a']*off*f        # the top face stays where the ball lands
    pk['L'] *= f; pk['D'] *= f
    pk['half'] = np.array([pk['L'], pk['D'], Tk])/2
    base = pk['c'] - pk['n']*pk['half'][2] + pk['b']*(pk['D']/2 - 0.03)
    pk['anchors'] = [base + pk['a']*0.3*pk['L'], base - pk['a']*0.3*pk['L']]
_all = planks + rails
_z = np.array([o['c'][2] if 'c' in o else o['pts'][:, 2].mean() for o in _all])
n_shrunk = 0
for _ in range(20):                                     # a few rounds; each shrinks every block that still touches something
    moved = False
    for i, pk in enumerate(planks):
        near = [o for j, o in enumerate(_all) if j != i and abs(_z[j] - _z[i]) < 4.0]
        if min([1.0] + apart(pk, near)) < 0 and pk['L'] > 0.12:
            shrink(pk, 0.85); moved = True; n_shrunk += 1
    if not moved: break
if n_shrunk: print(f"{n_shrunk} block size steps taken so no blocks, pins or rails overlap")
CTR = ball if not TWO else 0.5*(ball + ball2)           # the camera and spotlight follow the middle of the balls

# ---------- 4g. camera: front-on, follows a smoothed path so the ball moves in frame ----------
viewW, viewH = W/FOCAL*CAM_D, H/FOCAL*CAM_D
for sc in (1.0, 0.75, 0.55, 0.4, 0.3, 0.2):
    fx_ = gaussian_filter1d(CTR[:, 0], 0.55*sc*FPS, mode='nearest')
    fz_ = gaussian_filter1d(CTR[:, 2], 0.32*sc*FPS, mode='nearest')
    dx_ = np.concatenate([b[0][:, 0] - fx_ for b in BALLS]); dz_ = np.concatenate([b[0][:, 2] - fz_ for b in BALLS])
    if np.abs(dx_).max() < 0.36*viewW and dz_.max() < 0.30*viewH and dz_.min() > -0.40*viewH: break
yaw  = np.radians(CAM_YAW_DEG) + 0.06*np.sin(2*np.pi*tf/11.0) + 0.03*np.sin(2*np.pi*tf/4.7 + 1.0)
pit  = np.radians(CAM_PITCH_DEG) + 0.02*np.sin(2*np.pi*tf/9.0 + 0.5)
roll = np.radians(CAM_ROLL_DEG) + 0.03*np.sin(2*np.pi*tf/8.3) + 0.012*np.sin(2*np.pi*tf/3.1 + 1.0)
fwd  = np.stack([np.sin(yaw)*np.cos(pit), np.cos(yaw)*np.cos(pit), -np.sin(pit)], axis=1)
cam  = np.stack([fx_, np.zeros_like(fx_), fz_], axis=1) - fwd*CAM_D

# ---------- 4h. watermark positions on the wall ----------
wm_width = 0.70*W/FOCAL*(CAM_D + WALL_Y)
wms = []
if WATERMARK.strip() or A.logo:
    z = CTR[:, 2].max() - 3.0
    while z > CTR[:, 2].min() - 6.0:
        k = int(np.argmin(np.abs(CTR[:, 2] - z)))
        wms.append((float(fx_[k]), float(z))); z -= 3000*M

print(f"{n_real} notes ({n_real/DUR:.1f} per second) | {len(rails)} rails | {DUR:.1f} s | "
      f"{N_FRAMES} frames at {W}x{H}, {FPS} fps | hops that still clip: {n_clip}")
