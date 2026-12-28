"""The ball: marble, glass, swirl, rainbow, pearl, and translucent refractive glass_swirl looks; spins with the roll, highlight stays top-left."""
from .common import *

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
BXI, BYI = bx.ravel()[ins], by.ravel()[ins]
MC1, MC2, MVEIN = (np.array(c, np.float64) for c in BALL_COLS)
# swirl ball: poured-paint colour bands and a few air bubbles
RAINBOW = BALL_STYLE == "rainbow"                       # straight rainbow stripes instead of flowing paint, same glossy shell
SWIRL = np.array(SWIRL_COLS or [(226, 34, 40), (250, 128, 24), (252, 212, 40), (40, 168, 70), (30, 96, 214), (122, 52, 170)] if RAINBOW else SWIRL_COLS or [(255, 125, 25), (255, 205, 70), (175, 235, 246), (55, 200, 235), (25, 100, 210), (20, 40, 100),
                                (60, 205, 238), (140, 80, 195), (250, 165, 135)], np.float64)
_brng = np.random.default_rng(7)
BUB_V = _brng.normal(size=(9, 3)); BUB_V /= np.linalg.norm(BUB_V, axis=1, keepdims=True)
BUB_C = np.cos(_brng.uniform(0.05, 0.13, 9))            # cosine of each bubble's angular radius
SHEEN = np.exp(-((BXI + 0.30)/0.42)**2 - ((BYI - 0.42)/0.26)**2)*75          # swirl/rainbow: broad soft window reflection
# Crisp, restrained studio softbox reflection + opposite-side caustic glint for jewel-toned glass_swirl marbles
_wx_g, _wy_g = (BXI + 0.34)/0.22, (BYI - 0.38 - 0.28*(BXI + 0.34))/0.13
GS_WIN = np.clip((1.0 - np.hypot(_wx_g, _wy_g))/0.35, 0, 1)*115.0 + np.exp(-((BXI + 0.36)/0.10)**2 - ((BYI - 0.40)/0.075)**2)*85.0
GS_EDGE = 1.0 - bzv
GS_CAUST = np.exp(-((np.hypot(BXI, BYI) - 0.72)/0.12)**2)*np.clip(0.58*BXI - 0.72*BYI, 0, 1)**1.8*135.0
SW_K = ((0.45 + 0.75*bdiff)*(1 - 0.30*(1 - bzv)**3))[:, None]; SW_ADD = badd*1.3   # their light and shade (fixed: the light does not turn)
SWIRLS = [SWIRL] + ([np.array(BALL2_COLS, np.float64)] if BALL2_COLS else [])   # one colour set per ball
SPR0 = np.zeros((bn, bn, 4), np.float32); SPR0[..., 3] = balpha
c0 = np.array([bn/2 - 0.5, bn/2 - 0.5])

def draw_ball(frame, fi, B, C, f_, r_, u_, zB, Rb, squash, SWIRL=SWIRL, alpha_scale=1.0, offset_px=None):
    SPR = SPR0.copy(); SPRf = SPR.reshape(-1, 4)       # own sprite per call: render threads must not share it
    rp = FOCAL*BALL_R/zB
    bq, _ = proj(B[None], C, f_, r_, u_); bxs, bys = float(bq[0, 0]), float(bq[0, 1])
    if offset_px is not None:
        bxs += float(offset_px[0]); bys += float(offset_px[1])
    q = NV @ (np.stack([r_, u_, -f_], 0) @ Rb)
    if BALL_STYLE == "glass_swirl":                     # deep jewel-toned glass marble with flowing internal ribbons + crisp softbox + opposite caustic
        p = q*2.0
        p = p + 0.42*np.sin(2.0*p[:, [1, 2, 0]] + 1.5)
        p = p + 0.25*np.sin(3.8*p[:, [2, 0, 1]] + 0.4)
        # Two intertwined swirling ribbon bands inside clear tinted glass
        d1 = np.abs(np.sin(2.3*p[:, 1] + 0.9*p[:, 0] + 0.5*p[:, 2]))
        d2 = np.abs(np.sin(1.9*p[:, 0] - 1.1*p[:, 2] + 0.7*p[:, 1]))
        rib_m = np.clip(1.0 - np.minimum(d1, d2*1.15)/0.44, 0.0, 1.0)
        rib_m = rib_m*rib_m*(3.0 - 2.0*rib_m)
        t = (0.95*p[:, 1] + 0.65*p[:, 0] + 0.45*np.sin(1.8*p[:, 2]))*1.9 % len(SWIRL)
        i0 = t.astype(int); fr_ = t - i0; fr_ = fr_*fr_*(3.0 - 2.0*fr_)
        rib_col = SWIRL[i0]*(1 - fr_)[:, None] + SWIRL[(i0 + 1) % len(SWIRL)]*fr_[:, None]
        dom = SWIRL.mean(axis=0)                        # dominant glass tint (deep sapphire blue or rich amber orange)
        body = (dom*0.86 + np.array([218.0, 226.0, 238.0])*0.14)*((0.72 + 0.24*bdiff)*(1.0 - 0.68*GS_EDGE**2.0))[:, None]
        lit_rib = rib_col*((0.54 + 0.60*bdiff)*(1.0 - 0.36*GS_EDGE**2.2))[:, None]
        add = GS_WIN + sp_**260*250.0 + sp_**28*42.0 + 28.0*GS_EDGE**2.4*np.clip(0.6*BYI - 0.5*BXI, 0, 1)
        caust = GS_CAUST[:, None]*(0.30 + 0.70*(dom/np.maximum(dom.max(), 1.0)))
        alpha = np.maximum(0.58 + 0.40*GS_EDGE**1.25, 0.94*rib_m)
        rgbv = body*(1 - rib_m)[:, None] + lit_rib*rib_m[:, None] + add[:, None] + caust
        SPRf[ins, 3] = np.clip(alpha + (add + GS_CAUST*0.35)/255.0, 0, 1)*bal[:, 0]*alpha_scale
        SPRf[ins, :3] = np.clip(rgbv, 0, 255)*bal*alpha_scale
    elif BALL_STYLE == "glass":                                      # glossy glass marble with a twisted coloured ribbon inside
        ax = (np.stack([r_, u_, -f_], 0) @ Rb)[:, 1]; ln = float(np.hypot(ax[0], ax[1])); dx, dy = ax[0]/(ln + 1e-9), ax[1]/(ln + 1e-9)
        al, ac = BXI*dx + BYI*dy, BYI*dx - BXI*dy       # along / across the ribbon, which spins with the ball
        Lh = 0.28 + 0.50*ln                             # the ribbon foreshortens when it points at the camera
        wd = 0.27*(0.45 + 0.55*np.abs(np.cos(np.pi*al/Lh)))          # width pinches where the ribbon twists
        dc = np.abs(ac - 0.20*np.sin(np.pi*al/Lh))                   # distance from the S-shaped centre line
        m = np.clip((wd - dc)/0.05, 0, 1)*np.clip((Lh - np.abs(al))/0.07, 0, 1)
        sh = np.clip(1 - dc/wd, 0, 1)
        rib = MC2*(0.50 + 0.50*sh)[:, None] + MVEIN*(0.40*sh**4)[:, None]
        edge = 1 - bzv
        body = MC1*((0.74 + 0.26*np.clip(0.5 + 0.7*BYI - 0.5*BXI, 0, 1))*(1 - 0.62*edge**3))[:, None]   # lighter top-left, dark rim
        alpha = np.maximum(0.50 + 0.48*edge**1.2, 0.97*m)
        caust = np.exp(-((np.hypot(BXI, BYI) - 0.70)/0.13)**2)*np.clip(0.55*BXI - 0.75*BYI, 0, 1)**1.5*230   # light gathered at the far side
        add = caust + sp_**180*380 + sp_**30*110 + 70*edge**2*np.clip(0.6*BYI - 0.5*BXI, 0, 1)   # + sharp and soft highlight, lit rim
        rgbv = (body*(1 - m)[:, None] + rib*m[:, None])*alpha[:, None] + add[:, None]
        SPRf[ins, 3] = np.clip(alpha + add/255.0, 0, 1)*bal[:, 0]*alpha_scale
        SPRf[ins, :3] = np.clip(rgbv, 0, 255)*bal*alpha_scale
    elif BALL_STYLE == "pearl":                         # matte pastel ball: soft colours that turn with the roll, no glassy shine
        col = 255.0*(0.70 + 0.30*np.sin(2.4*q + np.array([0.5, 2.0, 4.0])))
        SPRf[ins, :3] = np.clip(col*(0.52 + 0.48*bdiff)[:, None] + (sp_**14*26)[:, None], 0, 255)*bal*alpha_scale
        SPRf[ins, 3] *= alpha_scale
    elif BALL_STYLE in ("swirl", "rainbow"):            # flowing paint bands (or rainbow stripes) under a glossy glass shell
        p = q*2.0
        p = p + 0.45*np.sin(2.1*p[:, [1, 2, 0]] + 1.7)   # bend the bands twice so they flow instead of running straight
        p = p + 0.30*np.sin(4.3*p[:, [2, 0, 1]] + 0.4)
        t = (1.15*p[:, 1] + 0.55*p[:, 0] + 0.5*np.sin(1.7*p[:, 2]))*2.1 % len(SWIRL)
        if RAINBOW: p = q*2.0; t = (2.3*q[:, 1] + 0.9*q[:, 0] + 0.10*np.sin(3.0*q[:, 2] + 2.0*q[:, 0]))*3.0 % len(SWIRL)   # parallel tilted stripes, slight waver
        i0 = t.astype(int); fr_ = np.clip((t - i0 - 0.30)/0.40, 0, 1); fr_ = fr_*fr_*(3 - 2*fr_)   # flat colour, soft seam
        col = SWIRL[i0]*(1 - fr_)[:, None] + SWIRL[(i0 + 1) % len(SWIRL)]*fr_[:, None]
        if not RAINBOW: col = col*(0.90 + 0.10*np.sin(9.0*p[:, 0] + 3.0*p[:, 2]))[:, None]
        for bv, bc in zip(BUB_V, BUB_C[:0] if RAINBOW else BUB_C):   # bubbles: lighter disc with a thin dark edge
            d = q @ bv
            col = col*(1 + 0.22*np.clip((d - bc)/0.004, 0, 1) - 0.45*np.exp(-((d - bc)/0.003)**2))[:, None]
        sheen = SHEEN
        if RAINBOW:                                     # window-pane reflection: bright rounded square split by a cross bar
            wx, wy = (BXI + 0.40)/0.22, (BYI - 0.36 - 0.35*(BXI + 0.40))/0.20
            pane = np.clip((1 - np.maximum(np.abs(wx), np.abs(wy)))/0.25, 0, 1)*np.clip(np.minimum(np.abs(wx), np.abs(wy))/0.10, 0.35, 1)
            sheen = sheen*0.6 + 150*pane
        rgbv = col*SW_K + SW_ADD + sheen[:, None]
        SPRf[ins, :3] = np.clip(rgbv, 0, 255)*bal*alpha_scale
        SPRf[ins, 3] *= alpha_scale
    else:                                               # marble: two body colours with a vein, turning with the ball
        s1 = np.sin(5.0*q[:, 0] + 2.2*np.sin(3.0*q[:, 1] + 1.3*q[:, 2]) + 1.0)
        w_ = 0.5 + 0.5*s1; w_ = w_*w_*(3 - 2*w_)
        vein = np.exp(-(np.sin(4.0*q[:, 2] + 2.0*np.sin(2.5*q[:, 0]))/0.14)**2)
        rgbv = (MC1 + (MC2 - MC1)*w_[:, None] + MVEIN*vein[:, None]*0.45)*bdiff[:, None] + badd
        SPRf[ins, :3] = np.clip(rgbv, 0, 255)*bal*alpha_scale
        SPRf[ins, 3] *= alpha_scale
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

# ---------- the ball's accumulated spin is the only frame-to-frame state: compute it up front ----------
def spin(omega):
    rb = np.empty((N_FRAMES + 1, 3, 3)); Rb = np.eye(3); rb[0] = Rb
    for fi in range(1, N_FRAMES + 1):
        Rb = cv2.Rodrigues(np.asarray(omega[fi-1]/FPS, np.float64).reshape(3, 1))[0] @ Rb
        rb[fi] = Rb
    if LOOP_D is not None:                              # looped: ease the leftover turn out over the clip, so the last frame matches the first
        w = cv2.Rodrigues(Rb)[0]
        for fi in range(N_FRAMES + 1): rb[fi] = cv2.Rodrigues(-w*fi/N_FRAMES)[0] @ rb[fi]
    return rb
RB_ALL = [spin(om) for _, om, _ in BALLS]             # one spin history per ball

def layer_ball(F, frame, j=0):
    pos, zB = F.BS[j]
    sw = SWIRLS[j % len(SWIRLS)]
    if BALL_BLUR and F.fi > 0:                          # natural directional motion blur on fast arcs (no glowing ribbon)
        prev_p = BALLS[j][0][F.fi - 1]
        cur_q, _ = F.PJ(pos[None]); prv_q, _ = F.PJ(prev_p[None])
        dpx = prv_q[0] - cur_q[0]
        spd = float(np.hypot(dpx[0], dpx[1]))
        if spd > 8.0*S:
            for frac, al in ((0.68, 0.08), (0.44, 0.14), (0.22, 0.22)):
                draw_ball(frame, F.fi, pos, F.C, F.f, F.r, F.u, zB, RB_ALL[j][F.fi], BALLS[j][2], sw, alpha_scale=al, offset_px=dpx*frac)
    draw_ball(frame, F.fi, pos, F.C, F.f, F.r, F.u, zB, RB_ALL[j][F.fi], BALLS[j][2], sw)
