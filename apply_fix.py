def sub(path, old, new):
    s = open(path).read()
    assert s.count(old) >= 1, (path, old)
    open(path, 'w').write(s.replace(old, new, 1))

DUO = '''# ---------- 4e2. joint two-ball layout (pastel_glass): both balls ride one shared descent line, each in its own lane ----------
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

def eval_path(tt, segs):'''

BRANCH = '''elif BLOCK_ORDER == ("xylo", "metalplate"):            # joint layout: the pair stays level by construction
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
'''

ELSE = 'else:                                                   # fixed parallel dual lanes'
sub('marble/planner.py', 'def eval_path(tt, segs):', DUO)
sub('marble/planner.py', ELSE, BRANCH + ELSE)
sub('render.py', 'if not 0.0 <= _t < DUR: continue\n', 'if not 0.0 <= _t < DUR or not _pk.get("audible", True): continue   # silent filler blocks add no note\n')
sub('marble/wall.py', 'wm_width*0.30, 0.45))', 'wm_width*0.30, 0.75))')
