"""Effects: impact dust, glow bloom (or restrained micro-glint under caustic mode), trail, and the shadow layer."""
from .common import *
from .wall import SH_LUT
from .blocks import *
from .rails import RL
from .props import PROP_L

# ---------- V5 impact dust (closed-form per frame, so it is identical at any FPS) ----------
DU        = BALL_R/35.0                 # V5 world unit -> metres (V5 ball radius was 35)
N_DUST    = 14
DUST_LIFE = 1.0/(0.036*60.0)            # V5 faded 0.036 per frame at 60 fps -> ~0.46 s
IMPACT_LIFE = 0.36                      # short particle and shockwave burst
DUST_G    = np.array([0.0, 0.0, -480.0*DU])
DUST_COL  = np.minimum(255.0, GGL + 70.0)               # V5: glow colour brightened by 70
drng = np.random.default_rng(2026)
hit_pos = np.array([p['bp'] for p in planks])          # ball centre at each hit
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

def layer_dust(F, frame):
    """Subtle particles on each physical block collision."""
    for k in F.dust_k:
        gi = F.sel[k]; d = float(F.since[k]); life = 1.0 - d/DUST_LIFE
        q, zq = F.PJ(DUST_P0[gi] + DUST_V[gi]*d + 0.5*DUST_G*d*d)
        for j in range(N_DUST):
            if zq[j] < 0.3: continue
            rad = max(1.0*S, FOCAL*BALL_R*(4.0/35.0)/zq[j]*life)
            dust_dot(frame, float(q[j, 0]), float(q[j, 1]), rad, DUST_COL[gi], life)

def layer_impact_rings(F, frame):
    """Expanding, fading contact rings on each block hit."""
    for k in F.impact_k:
        gi = F.sel[k]; d = float(F.since[k]); life = max(0.0, 1.0 - d/IMPACT_LIFE)
        if life <= 0: continue
        radius = BALL_R*(0.35 + 2.8*d/IMPACT_LIFE)
        ring3 = contact[gi] + radius*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        ring2, z = F.PJ(ring3)
        if np.min(z) <= 0.3 or not onscreen(ring2, 40): continue
        col = np.minimum(255.0, GGL[gi]*0.70 + 85.0)*life**1.35
        cv2.polylines(frame, [fx(ring2)], True, tup(col), max(1, int(round(2.5*S*life))), AA, SHIFT)

ARCS = []                                               # aqua: curved triple-tube rails beside the path (scenery the ball never touches)
if AQUA:
    _path = np.vstack([b for b, _, _ in BALLS])[::2]
    for _i in range(2, NP_, 4):
        for _sd in ((1.0, -1.0) if hit_pos[_i, 0] >= np.median(hit_pos[:, 0]) else (-1.0, 1.0)):
            _c = hit_pos[_i] + np.array([_sd*0.55, 0.02, 0.10])
            _th = np.linspace(-0.62*np.pi, 0.62*np.pi, 28)
            _arc = lambda r, dy: np.stack([_c[0] + _sd*r*0.8*np.cos(_th), np.full(28, _c[1] + dy), _c[2] + r*np.sin(_th)], 1)
            _pts = np.vstack([_arc(0.40, 0.0), _arc(0.34, 0.10)])
            if (np.linalg.norm(_pts[::2, None, [0, 2]] - _path[None, :, [0, 2]], axis=2).min() > BALL_R + 0.07
                    and np.linalg.norm(_pts[::2, None, [0, 2]] - pc[None, :, [0, 2]], axis=2).min() > 0.30
                    and all(abs(_c[2] - a["c"][2]) > 0.9 for a in ARCS)):
                ARCS.append(dict(c=_c, t=[_arc(0.40, 0.0), _arc(0.34, 0.10)])); break

def layer_arcs(F, frame):
    for a in ARCS:
        if abs(a["c"][2] - F.B[2]) > 6: continue
        for p3 in a["t"]:
            q, z = F.PJ(p3)
            if z.min() <= 0.3: continue
            th = max(2, int(round(FOCAL*0.030/float(z.mean()))))
            for end in (2, -3):                         # short standoffs to the wall
                w3 = p3[end].copy(); w3[1] = WALL_Y
                cv2.line(frame, *[tuple(map(int, v)) for v in fx(F.PJ(np.array([p3[end], w3]))[0])], (40, 84, 98), th, AA, SHIFT)
            for col, k, lift in (((10, 44, 56), 1.35, 0.0), ((62, 158, 174), 1.0, 0.0), ((200, 252, 255), 0.34, 0.28)):
                cv2.polylines(frame, [fx(q - [0.0, th*lift])], False, col, max(1, int(th*k)), AA, SHIFT)

def layer_splash(F, frame):
    """Aqua hits: ripples spreading over the block and a ring of flying droplets, added as light."""
    for k in F.order:
        gi = F.sel[k]; d = float(F.since[k])
        if not aud[gi] or d < 0.0 or d >= 0.55: continue
        q0, z0 = F.PJ(contact[gi:gi+1])
        if z0[0] <= 0.3: continue
        r = int(FOCAL*0.62/z0[0]); cx, cy = int(q0[0, 0]), int(q0[0, 1])
        x0, y0, x1, y1 = max(0, cx - r), max(0, cy - r), min(W, cx + r), min(H, cy + r)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        o = np.array([x0, y0]); lay = np.zeros((y1 - y0, x1 - x0, 3), np.uint8); fade = (1.0 - d/0.55)**1.5
        for i, lag in enumerate((0.0, 0.07, 0.15)):
            u = d - lag
            if u < 0: continue
            rad = BALL_R*(0.5 + 6.0*u**0.7)
            wob = 1.0 + 0.07*np.sin(5*ang + 9*u + i*2.1)
            ring = contact[gi] + (rad*wob)[:, None]*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
            cv2.polylines(lay, [fx(F.PJ(ring)[0] - o)], True, tup(f3(80, 232, 255)*fade), max(1, int(round(3.0*S))), AA, SHIFT)
        v = DUST_V[gi]*1.05
        pts, zz = F.PJ(DUST_P0[gi] + v*d + 0.25*DUST_G*d*d)
        for (px, py), z in zip(pts - o, zz):
            if z > 0.3: cv2.circle(lay, (int(px), int(py)), max(1, int(round(2.6*S*fade + 0.6))), tup(f3(190, 255, 255)*fade), -1, AA)
        soft = cv2.GaussianBlur(lay, (0, 0), max(0.8, 6.0*S))
        frame[y0:y1, x0:x1] = cv2.add(cv2.add(frame[y0:y1, x0:x1], soft), lay)

def layer_bloom(F, frame):
    """Glow halo around lit blocks (or tiny sharp micro-spark glint only when HIT_FX == 'caustic')."""
    if AQUA: return layer_splash(F, frame)
    if HIT_FX == "caustic":
        for k in F.order:
            gi = F.sel[k]; d = float(F.since[k])
            if not aud[gi] or d < 0.0 or d >= 0.09: continue
            q, zq = F.PJ(contact[gi:gi+1])
            if zq[0] <= 0.3: continue
            fade = (1.0 - d/0.09)**1.4
            xi, yi = int(round(float(q[0, 0]))), int(round(float(q[0, 1])))
            r = max(2, int(round(8.0*S*fade)))
            if xi - r < 0 or yi - r < 0 or xi + r >= W or yi + r >= H: continue
            col = tup(np.minimum(255.0, GGL[gi]*0.35 + 220.0)*fade)
            th = max(1, int(round(1.5*S)))
            cv2.line(frame, (xi - r, yi), (xi + r, yi), col, th, AA)
            cv2.line(frame, (xi, yi - r), (xi, yi + r), col, th, AA)
            cv2.circle(frame, (xi, yi), max(1, int(round(2.5*S*fade))), col, -1, AA)
        return
    for k in F.order:
        if F.gl[k] <= 0: continue
        gi = F.sel[k]
        poly = F.PC[k][FACE_IDX[TOP]] if MESH[gi] is None else F.PJ(MESH[gi]["top"])[0]
        padp = int(BLOOM[2]*S)
        x0, x1 = max(0, int(poly[:, 0].min()) - padp), min(W, int(poly[:, 0].max()) + padp)
        y0, y1 = max(0, int(poly[:, 1].min()) - padp), min(H, int(poly[:, 1].max()) + padp)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        bl = np.zeros(((y1 - y0 + 3)//4, (x1 - x0 + 3)//4, 3), np.uint8)
        cv2.fillConvexPoly(bl, fx(poly - [x0, y0], 0.25), tup(GGL[gi]*0.55*F.gl[k]), AA, SHIFT)
        bl = cv2.convertScaleAbs(cv2.GaussianBlur(bl, (0, 0), BLOOM[0]*S), alpha=BLOOM[1])
        bl = cv2.resize(bl, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], bl)

def layer_shadows(F):
    """Soft + contact shadow of everything, as a multiplier image (255 = fully lit)."""
    PJ, sel = F.PJ, F.sel
    soft = np.zeros((QH, QW), np.uint8); sharp = np.zeros((HH, HW), np.uint8)
    if len(sel):
        SW, _ = PJ(corn_w[sel])
        lo, hi = SW.min(axis=1), SW.max(axis=1)
        okw = (hi[:, 0] > -300) & (lo[:, 0] < W + 300) & (hi[:, 1] > -300) & (lo[:, 1] < H + 300)
        for k in np.where(okw)[0]:
            m = MESH[sel[k]]
            hull = cv2.convexHull((SW[k] if m is None else PJ(m["wall"])[0]).astype(np.float32)).reshape(-1, 2)
            cv2.fillConvexPoly(soft, fx(hull, 0.25), 255, AA, SHIFT)
            cv2.fillConvexPoly(sharp, fx(hull, 0.5), 255, AA, SHIFT)
        AW, _ = PJ(anch_w[sel]); FW, _ = PJ(feet[sel])
        rs = np.stack([AW, FW], axis=2).reshape(-1, 2, 2)
        if ARMS: rs = PJ(ARM_W[sel])[0]
        cv2.polylines(soft, list(fx(rs, 0.25)), False, 255, 1, AA, SHIFT)
        cv2.polylines(sharp, list(fx(rs, 0.5)), False, 200, TH2, AA, SHIFT)
    wire_sh = (RAIL_STYLE == "wire" and HIT_FX == "caustic")
    for k in F.rsel:
        R_ = RL[k]
        fw, _ = PJ(R_["fr_w"]); bw, _ = PJ(R_["bk_w"])
        if not onscreen(np.vstack([fw, bw]), 200): continue
        for arr in (fw, bw):
            cv2.polylines(soft, [fx(arr, 0.25)], False, 200 if wire_sh else 255, 1 if wire_sh else 2, AA, SHIFT)
            cv2.polylines(sharp, [fx(arr, 0.5)], False, 190 if wire_sh else 255, 1 if wire_sh else TH2 + 1, AA, SHIFT)
        aw, _ = PJ(R_["an_w"]); ftw, _ = PJ(R_["ft"])
        cv2.polylines(soft, list(fx(np.stack([aw, ftw], 1), 0.25)), False, 200 if wire_sh else 255, 1, AA, SHIFT)
    for p in PROP_L:
        if abs(p["c"][2] - F.B[2]) > 8: continue
        hull = cv2.convexHull(PJ(p["wall"])[0].astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(soft, fx(hull, 0.25), 255, AA, SHIFT); cv2.fillConvexPoly(sharp, fx(hull, 0.5), 255, AA, SHIFT)
        if "arm_w" in p:
            aw, _ = PJ(p["arm_w"])
            cv2.polylines(soft, [fx(aw, 0.25)], False, 220, 1, AA, SHIFT)
            cv2.polylines(sharp, [fx(aw, 0.5)], False, 210, TH2, AA, SHIFT)
    for B, _ in F.BS:
        BW, _ = PJ(to_wall(B + BALL_R*RING))
        bh = cv2.convexHull(BW.astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(soft, fx(bh, 0.25), 255, AA, SHIFT); cv2.fillConvexPoly(sharp, fx(bh, 0.5), 255, AA, SHIFT)
    soft = cv2.resize(cv2.GaussianBlur(soft, (0, 0), 3.5*S*SHADOW_SOFT), (HW, HH), interpolation=cv2.INTER_LINEAR)
    m = cv2.addWeighted(soft, 0.50, cv2.GaussianBlur(sharp, (0, 0), 1.5*S*max(1.0, SHADOW_SOFT/3.0)), 0.30, 0)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.LUT(m, SH_LUT)

# ---------- trail: a tapered motion ribbon with a few short-lived sparks ----------
TR_N = max(4, int(0.14*FPS))
TR_J = np.random.default_rng(5).uniform(-1, 1, (N_FRAMES + 1, 3))  # fixed sparkle offsets, so they stay put in the world
TRAIL_COL = np.array([70.0, 150.0, 255.0])

def layer_trail(F, frame):
    for (path, _, _), (_, zB) in zip(BALLS, F.BS): trail_one(F, frame, path, zB)

def trail_one(F, frame, ball, zB):
    js = np.arange(TR_N if LOOP_D is not None else min(TR_N, F.fi + 1)); idx = F.fi - js; age = js/TR_N
    pts = ball[idx]                                     # looped: the first frames trail back into the end of the clip
    if LOOP_D is not None: pts = ball[np.where(idx < 0, idx + N_FRAMES, idx)] - (idx < 0)[:, None]*LOOP_D
    q, _ = F.PJ(pts); padp = int(90*S)
    x0, x1 = max(0, int(q[:, 0].min()) - padp), min(W, int(q[:, 0].max()) + padp)
    y0, y1 = max(0, int(q[:, 1].min()) - padp), min(H, int(q[:, 1].max()) + padp)
    if x1 - x0 < 8 or y1 - y0 < 8: return
    rp = FOCAL*BALL_R/max(zB, 0.3)
    sm = np.zeros(((y1 - y0 + 3)//4, (x1 - x0 + 3)//4, 3), np.uint8)
    old_to_new = list(zip(q[::-1], age[::-1]))
    for j in range(len(old_to_new)-1):
        (xa, ya), aa = old_to_new[j]; (xb, yb), ab = old_to_new[j+1]
        a = 0.5*(aa + ab); strength = (1.0-a)**1.7
        width = max(1, int(round(2.0*rp*(0.10 + 0.56*(1.0-a)**1.35)/4.0)))
        col = tup(TRAIL_COL*(0.06 + 0.42*strength))
        cv2.line(sm, (int(round((xa-x0)/4)), int(round((ya-y0)/4))),
                 (int(round((xb-x0)/4)), int(round((yb-y0)/4))), col, width, AA)
    ov = cv2.resize(cv2.GaussianBlur(sm, (0, 0), max(0.6, 1.0*S)), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    keep = (idx % 2 == 0) & (age < 0.24)
    sp, _ = F.PJ(pts[keep] + TR_J[idx[keep]]*np.array([0.12, 0.0, 0.12]))
    for (x, y), a, j in zip(sp, age[keep], TR_J[idx[keep], 1]):   # short-lived four-point sparks
        r = (2.0 + 4.0*abs(j))*S*(1 - 0.7*a); c = tup(np.array([205.0, 228.0, 255.0])*(1 - a)); xi, yi = x - x0, y - y0
        cv2.line(ov, (int(xi - r), int(yi)), (int(xi + r), int(yi)), c, TH2, AA)
        cv2.line(ov, (int(xi), int(yi - r)), (int(xi), int(yi + r)), c, TH2, AA)
        cv2.circle(ov, (int(xi), int(yi)), max(1, int(r*0.3)), c, -1, AA)
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], ov)

def layer_dof(F, frame):
    """Lens blur that grows with the distance (up or down the screen) from the nearest ball."""
    bys = F.PJ(np.array([b for b, _ in F.BS]))[0][:, 1]
    w = np.clip((np.abs(np.arange(H)[:, None] - bys[None]).min(1)/H - 0.20)/0.35, 0, 1).astype(np.float32)[:, None, None]
    w1 = w[:, 0, 0]
    if not (w1 > 0).any(): return frame
    sm = cv2.GaussianBlur(cv2.resize(frame, (HW, HH), interpolation=cv2.INTER_AREA), (0, 0), DOF*S/2)
    out = frame.copy()
    for y0, y1 in runs(w1 > 0):                         # rows near the ball stay sharp: upscale + blend only where blur shows
        h0, h1 = max(0, y0//2 - 2), min(HH, (y1 + 1)//2 + 2)   # half-res rows feeding them, with margin -> same pixels as a full upscale
        bl = cv2.resize(sm[h0:h1], (W, 2*(h1 - h0)), interpolation=cv2.INTER_LINEAR)[y0 - 2*h0:y1 - 2*h0]
        ww = w[y0:y1]; full = ww[:, 0, 0] >= 1.0; part = ~full
        out[y0:y1][full] = bl[full]
        out[y0:y1][part] = (frame[y0:y1][part]*(1 - ww[part]) + bl[part]*ww[part]).astype(np.uint8)
    return out

assert W == 2*HW and H == 2*HH                         # the row-slab upscale above relies on an exact 2x

def runs(m):                                            # [start, end) of each run of True
    d = np.diff(np.r_[0, m.astype(np.int8), 0]); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
