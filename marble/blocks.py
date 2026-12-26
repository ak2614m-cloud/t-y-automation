"""Blocks: the classic plank plus every family in BLOCKS (shape, details, what lights up), and their wall pins."""
from .common import *

EDGE_UNLIT = (118.0, 104.0, 95.0)
# style = (colour 1, colour 2, edge colour, gloss strength) for top, front, side, underside
UNLIT_STYLE = (
    (f3(110, 96, 88), f3(68, 58, 52), (186.0, 168.0, 155.0), 0.28),
    (f3( 82, 70, 64), f3(46, 38, 34), EDGE_UNLIT, 0.20),
    (f3( 94, 82, 74), f3(52, 44, 40), EDGE_UNLIT, 0.12),
    (f3( 56, 48, 44), f3(36, 30, 28), EDGE_UNLIT, 0.00),
)
FKIND = (2, 2, 2, 1, 0, 3)          # box face index -> style index (ends, ends, back, front, top, underside)

def plank_style(gi, is_lit, fl):
    """V5 block colouring: gunmetal before the hit, glowing gradient (+flash) after it."""
    if not is_lit:
        return UNLIT_STYLE
    c1, c2 = GC1[gi], GC2[gi]
    eb = tup(np.minimum(255, c1 + 95))
    return (
        (np.minimum(255, c1 + 65 + 65*fl),   np.minimum(255, c2 + 35 + 45*fl),   (255.0, 255.0, 255.0), 0.38 + 0.24*fl),
        (np.minimum(255, c1*0.95 + 35*fl),   np.minimum(255, c2*0.72 + 20*fl),   eb, 0.26 + 0.16*fl),
        (np.minimum(255, c2*0.88 + 25*fl),   c2*0.62,                            eb, 0.12),
        (c2*0.50,                            c2*0.36,                            eb, 0.00),
    )

# ===== BLOCK FAMILIES: 3D shape + details of every non-classic block (see BLOCKS at the top) =====
ANG48 = np.linspace(0, 2*np.pi, 48, endpoint=False)     # discs: fine enough to stay round in close-up
def outline(shape, hL, hD):
    """Top-face outline, counter-clockwise, in units of the half length / half depth."""
    if shape == "disc": return np.stack([np.cos(ANG48), np.sin(ANG48)], 1)
    if shape == "hex":
        k = min(0.45, hD/hL); return np.array([(-1, 0), (-1+k, -1), (1-k, -1), (1, 0), (1-k, 1), (-1+k, 1)])
    if shape == "chamfer":
        k = 0.3*hD/hL
        return np.array([(-1, -0.7), (-1+k, -1), (1-k, -1), (1, -0.7), (1, 0.7), (1-k, 1), (-1+k, 1), (-1, 0.7)])
    if shape == "round":                                # rounded rectangle: a quarter circle on each corner
        rv = 0.42; ru = rv*hD/hL; t = np.linspace(0, np.pi/2, 7)
        return np.vstack([np.stack([sx*(1 - ru) + ru*np.cos(a0 + t), sy*(1 - rv) + rv*np.sin(a0 + t)], 1)
                          for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, np.pi/2), (-1, -1, np.pi), (1, -1, 1.5*np.pi))])
    return np.array([(-1.0, -1), (1, -1), (1, 1), (-1, 1)])

def top_pts(gi, uv):                                    # points on a block's top face, from outline units
    uv = np.asarray(uv, np.float64)
    return (pc[gi] + uv[:, :1]*half[gi, 0]*pa[gi] + uv[:, 1:]*half[gi, 1]*pb[gi] + pn[gi]*(half[gi, 2] + 0.001))

MESH = []                                               # None = classic box, drawn by the original plank code
for _i, _p in enumerate(planks):
    _st = BLOCKS[_p["style"]]
    if _st["shape"] is None: MESH.append(None); continue
    if _st["shape"] == "tube":                          # circle in the (length, normal) plane, pushed out along the depth: "top" = the open end facing the camera
        _uv = outline("disc", 1, 1); _ax, _hx = -pb[_i], half[_i, 1]
        _ring = pc[_i] + _uv[:, :1]*half[_i, 0]*pa[_i] + _uv[:, 1:]*half[_i, 2]*pn[_i]
    else:
        _uv = outline(_st["shape"], half[_i, 0], half[_i, 1]); _ax, _hx = pn[_i], half[_i, 2]
        _ring = pc[_i] + _uv[:, :1]*half[_i, 0]*pa[_i] + _uv[:, 1:]*half[_i, 1]*pb[_i]
    _top, _bot = _ring + _ax*_hx, _ring - _ax*_hx
    _sn = np.cross(np.roll(_top, -1, 0) - _top, _ax); _sn /= np.linalg.norm(_sn, axis=1, keepdims=True)
    MESH.append(dict(st=_st, uv=_uv, top=_top, bot=_bot, sn=_sn,
                     sc=(_top + np.roll(_top, -1, 0) + _bot + np.roll(_bot, -1, 0))/4,
                     wall=to_wall(np.vstack([_top, _bot]))))
    if SHADOW_STREAK: MESH[-1]["wall"] = np.vstack([MESH[-1]["wall"], _bot*[1, 0, 1] + [0, WALL_Y, 0]])   # + the wall right behind the block

def top_visible(F, gi): return (F.C - pc[gi]) @ pn[gi] > 0

def det_grille(frame, F, gi, lit, hot, glow):           # row of holes along the front edge
    if (F.C - pc[gi]) @ pb[gi] >= 0: return             # front edge faces away from the camera
    u = np.linspace(-0.7, 0.7, 14)[:, None]
    q, z = F.PJ(pc[gi] + u*half[gi, 0]*pa[gi] - pb[gi]*(half[gi, 1] + 0.002))
    r = max(SUB//2, int(FOCAL*0.006/max(float(z.mean()), 0.5)*SUB))
    for x, y in fx(q): cv2.circle(frame, (int(x), int(y)), r, (26, 26, 32), -1, AA, SHIFT)

def det_panel(frame, F, gi, lit, hot, glow):            # inset light panel + speaker cone on the top
    if not top_visible(F, gi): return
    R = 0.72*half[gi, 1]; ru = R/half[gi, 0]
    uc = 1.0 - 1.35*ru; ue = uc - 1.25*ru
    q, _ = F.PJ(top_pts(gi, [(-0.80, -0.55), (ue, -0.55), (ue, 0.55), (-0.80, 0.55)]))
    if lit: grad_face(frame, q, hot, glow, (255.0, 255.0, 255.0), 0.30)
    else:   grad_face(frame, q, f3(176, 178, 186), f3(120, 122, 132), (196.0, 198.0, 206.0), 0.25)
    ctr = top_pts(gi, [(uc, 0.0)])[0]
    for k, col in ((1.0, (34, 34, 40)), (0.74, (78, 80, 90)), (0.44, (24, 24, 30))):
        ring = ctr + R*k*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), col, AA, SHIFT)

def det_dots(frame, F, gi, lit, hot, glow):             # the two mounting holes of a xylophone bar
    if not top_visible(F, gi): return
    R = 0.28*half[gi, 1]
    for u in (-0.72, 0.72):
        ring = top_pts(gi, [(u, 0.0)])[0] + R*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), (30, 26, 24), AA, SHIFT)

def disc(frame, F, ctr, e1, e2, R, col):                # filled circle lying in the plane of e1, e2
    ring = ctr + R*(np.cos(ang)[:, None]*e1 + np.sin(ang)[:, None]*e2)
    cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), col, AA, SHIFT)

CONE = ((0.76, (18, 18, 22)), (0.66, (58, 58, 66)), (0.50, (26, 26, 30)), (0.34, (66, 66, 74)), (0.15, (126, 128, 136)))
def det_speaker(frame, F, gi, lit, hot, glow):          # speaker cone on the top (or underside) and front face; neon ring when hit
    ctr = top_pts(gi, [(0.0, 0.0)])[0] if top_visible(F, gi) else pc[gi] - pn[gi]*(half[gi, 2] + 0.002)
    faces = [(ctr, pa[gi], pb[gi], 0.78*min(half[gi, 0], half[gi, 1]), hot)]
    if (F.C - pc[gi]) @ pb[gi] < 0:                     # front face is visible
        faces.insert(0, (pc[gi] - pb[gi]*(half[gi, 1] + 0.002), pa[gi], pn[gi],
                         0.78*min(half[gi, 0], half[gi, 2]), GGL[(SRC[gi] + 2) % NP_]))
    s = F.t - hit_t[gi]                                 # cone recoil: pushed in on the hit, springs back out past rest
    kc = 1.0 - 0.16*np.sin(2*np.pi*s/0.13)*np.exp(-s/0.09) if lit and 0 <= s < 0.3 else 1.0
    for ctr, e1, e2, R, col in faces:
        disc(frame, F, ctr, e1, e2, R, tup(col) if lit else (62, 62, 70))
        for k, c in CONE: disc(frame, F, ctr, e1, e2, R*k*(kc if k < 0.7 else 1.0), c)

def det_keys(frame, F, gi, lit, hot, glow):             # one octave on the top: 7 white keys and 5 black keys at the back
    if not top_visible(F, gi): return
    w = 2.0/7
    for i in range(1, 7):                               # gaps between the white keys
        u = -1 + i*w
        cv2.fillConvexPoly(frame, fx(F.PJ(top_pts(gi, [(u - 0.012, -0.96), (u + 0.012, -0.96), (u + 0.012, 0.96), (u - 0.012, 0.96)]))[0]),
                           (70, 70, 80), AA, SHIFT)
    for i in (1, 2, 4, 5, 6):                           # black keys sit over the gaps, C# D# . F# G# A#
        u = -1 + i*w; h = 0.30*w
        cv2.fillConvexPoly(frame, fx(F.PJ(top_pts(gi, [(u - h, -0.05), (u + h, -0.05), (u + h, 0.96), (u - h, 0.96)]))[0]),
                           (22, 22, 28), AA, SHIFT)

DETAILS = dict(grille=det_grille, panel=det_panel, dots=det_dots, speaker=det_speaker, keys=det_keys)

KEY = LIGHT + np.array([0.0, -0.7, 0.6]); KEY /= np.linalg.norm(KEY)   # shading light of the realistic blocks: the sun, lifted towards the viewer so faces we see are lit
def lighting(F, gi):                                    # (half vector for highlights, unit vector to the camera) at a block
    V = F.C - pc[gi]; V /= np.linalg.norm(V); H = KEY + V
    return H/np.linalg.norm(H), V
def poly(frame, F, P3, col):                            # flat-filled polygon from 3D points
    cv2.fillConvexPoly(frame, fx(F.PJ(P3)[0]), tup(np.clip(col, 0, 255)), AA, SHIFT)

WOOD_AO = ((0.0, 0.5, 1.00), (0.5, 0.8, 0.90), (0.8, 1.0, 0.76))   # along the tube, mouth -> wall: it darkens towards the wall
def draw_tube(frame, F, gi, lit, fl):
    """Turned-wood chime tube: round side with a soft highlight and grain, end-grain rim, brass liner, a mouth you can see into (it glows after the hit)."""
    m = MESH[gi]; K = len(m["top"]); b1, b2 = f3(*m["st"]["body"][0]), f3(*m["st"]["body"][1])
    Hv, V = lighting(F, gi); top, bot = m["top"], m["bot"]
    grain = 1.0 + 0.05*np.sin(np.arange(K)*2.4 + SRC[gi]*1.7)*np.sin(np.arange(K)*0.9 + SRC[gi])   # faint streaks along the length
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0]:
        j2 = (j + 1) % K; n = m["sn"][j]
        dif = 0.5 + 0.5*float(n @ KEY); dif = dif*dif*(3 - 2*dif)                  # wrapped light: no hard terminator on a round body
        spec = max(0.0, float(n @ Hv))**26*120.0
        base = (b2 + (b1 - b2)*dif)*grain[j] + spec*f3(1.0, 0.94, 0.82) + 26*fl
        for u0, u1, ao in WOOD_AO:
            poly(frame, F, np.array([top[j] + (bot[j] - top[j])*u0, top[j2] + (bot[j2] - top[j2])*u0,
                                     top[j2] + (bot[j2] - top[j2])*u1, top[j] + (bot[j] - top[j])*u1]), base*ao)
    ax = top[0] - bot[0]; Ln = float(np.linalg.norm(ax)); ax = ax/Ln               # unit axis, pointing out of the wall
    if (F.C - pc[gi]) @ ax <= 0:                                                    # seen from behind: just the flat back end
        poly(frame, F, bot, b2*0.8); return
    ctr = top.mean(0); capl = 0.55 + 0.45*max(0.0, float(ax @ KEY))
    poly(frame, F, top, b1*1.04*capl)                                               # end grain of the wall
    poly(frame, F, ctr + 0.88*(top - ctr), f3(214, 168, 76)*capl)                   # brass liner edge
    hq = F.PJ(ctr + 0.80*(top - ctr))[0]                                           # the mouth: everything inside the tube is drawn clipped to it
    x0, y0 = np.maximum(np.floor(hq.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(hq.max(0)).astype(int) + 2, (W, H))
    if x1 - x0 < 2 or y1 - y0 < 2: return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillConvexPoly(mask, fx(hq - (x0, y0)), 255, AA, SHIFT)
    ins = np.zeros((y1 - y0, x1 - x0, 3), np.uint8); ins[:] = (10, 7, 5)           # the dark far end
    since = F.t - hit_t[gi]
    glow = GGL[gi]*(0.25 + 0.75*fl)*np.exp(-1.4*max(since, 0.0)) if lit else 0.0    # the inside rings warm, then fades
    hole = ctr + 0.80*(top - ctr)
    for d0, d1, k in ((0.0, 0.16, 1.0), (0.16, 0.40, 0.55), (0.40, 0.70, 0.26)):    # the inner wall we look onto, darker the deeper it goes
        for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) < 0)[0]:
            j2 = (j + 1) % K; dif = 0.30 + 0.70*max(0.0, float(-m["sn"][j] @ KEY))
            q = F.PJ(np.array([hole[j] - ax*Ln*d0, hole[j2] - ax*Ln*d0, hole[j2] - ax*Ln*d1, hole[j] - ax*Ln*d1]))[0]
            cv2.fillConvexPoly(ins, fx(q - (x0, y0)), tup(np.clip((f3(150, 108, 46)*dif + glow)*k, 0, 255)), AA, SHIFT)
    al = mask[..., None].astype(np.float32)/255.0; roi = frame[y0:y1, x0:x1]
    roi[:] = (ins*al + roi*(1 - al)).astype(np.uint8)

def draw_block(frame, F, gi, lit, fl):
    """One block of a BLOCKS family: shaded sides, top face, then whatever lights up when it is hit."""
    m = MESH[gi]; st = m["st"]; K = len(m["top"])
    if st["shape"] == "tube": return draw_tube(frame, F, gi, lit, fl)
    q, _ = F.PJ(np.vstack([m["top"], m["bot"]])); qt, qb = q[:K], q[K:]
    bd = st["bodies"][SRC[gi] % len(st["bodies"])] if "bodies" in st else st["body"]
    b1, b2 = f3(*bd[0]), f3(*bd[1])
    glow = GGL[gi]; hot = np.minimum(255, glow + 40 + 110*fl)
    mode = st["lit"] if lit else ""
    cap = GGL[(SRC[gi] + 2) % NP_]                                      # second colour for the capsule end cap
    chrome = st["lit"] == "chrome"
    if chrome:                                                          # mirror rim: each side shows the studio around it (bright and dark bands)
        v = m["sc"] - F.C; v /= np.linalg.norm(v, axis=1, keepdims=True)
        rf = v - 2*(v*m["sn"]).sum(1, keepdims=True)*m["sn"]
        CH = 46 + 200*np.clip(0.5 + 0.5*np.sin(2.2*np.arctan2(rf[:, 0], -rf[:, 1]) + 0.7) + 0.30*rf[:, 2], 0, 1)**1.3
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0]:
        j2 = (j + 1) % K
        sh = 0.50 + 0.50*max(0.0, float(m["sn"][j] @ LIGHT))
        c1, c2 = b1*sh, b2*sh
        if chrome: c1, c2 = f3(CH[j], CH[j], CH[j]*1.03), f3(CH[j], CH[j], CH[j]*1.03)*0.55 + 8
        elif mode == "rim": c1, c2 = hot, glow
        elif mode == "both": c1 = c2 = np.minimum(255, glow*0.35 + 175 + 40*fl)    # white-hot rim
        elif mode == "panel" and m["sn"][j] @ pa[gi] < -0.5: c1, c2 = np.minimum(255, cap + 60), cap
        grad_face(frame, np.array([qt[j], qt[j2], qb[j2], qb[j]]), c1, c2, None, 0.0)
    if not top_visible(F, gi):                                          # seen from below
        grad_face(frame, qb, b2*0.5, b2*0.35, None, 0.0)
        for d in st.get("detail", ()): DETAILS[d](frame, F, gi, lit, hot, glow)
        return
    if chrome:                                                          # polished bevel ring, matte top: white, the glow colour once hit
        grad_face(frame, qt, f3(252, 252, 255), f3(128, 130, 138), None, 0.0)
        sh = 0.84 + 0.16*max(0.0, float(pn[gi] @ LIGHT))
        c1, c2 = (np.minimum(255, glow + f3(40, 80, 10) + 150*fl), glow*0.86) if lit else (b1*sh, b2*sh)
        grad_face(frame, F.PJ(top_pts(gi, m["uv"]*0.93))[0], c1, c2, None, 0.0)
        return
    inner = F.PJ(top_pts(gi, m["uv"]*0.82))[0]                          # bevel: rim first, then the inset face
    if mode == "both":
        grad_face(frame, qt, np.minimum(255, glow*0.35 + 175), glow, None, 0.0)
        grad_face(frame, inner, glow*0.62, glow*0.40, None, 0.10)
    elif mode == "top":
        grad_face(frame, qt, glow*0.80, glow*0.55, (255.0, 255.0, 255.0), 0.0)
        grad_face(frame, inner, hot, glow, None, 0.30)
    else:
        grad_face(frame, qt, np.minimum(255, b1 + 40), b2*0.85, tup(np.minimum(255, b1 + 60)), 0.0)
        f1, f2 = (f3(*st["face"][0]), f3(*st["face"][1])) if "face" in st else (b1, b2)
        grad_face(frame, inner, f1, f2, None, 0.22)
    for d in st.get("detail", ()): DETAILS[d](frame, F, gi, lit, hot, glow)

if ARMS:                                                # one bent arm per block: underside centre -> elbow -> ball joint on the wall
    _bc = pc - pn*half[:, 2:3]; _el = _bc - pn*0.16
    _ft = _el + np.array([-0.55 if ARMS is True else -float(ARMS), 0.0, 0.0]); _ft[:, 1] = WALL_Y   # ARMS = a number: sideways reach (m)
    ARM = np.stack([_bc, _el, _ft], axis=1); ARM_W = to_wall(ARM)

PIN_W, PIN_FOOT = (0.009, 0.016) if RAIL_STYLE == "wire" else (0.018, 0.03)   # wire hardware: thin stems, small wall plates
def layer_rods(F, frame):
    """The pins that hold each block to the wall, with their chrome feet."""
    sel = F.sel
    if not len(sel): return
    if ARMS:
        q, z = F.PJ(ARM[sel]); ok = z.min(axis=1) > 0.3
        cv2.polylines(frame, list(fx(q[ok])), False, ROD_COL, max(2, int(round(FOCAL*0.030/F.zB))), AA, SHIFT)
        for (x, y), zz in zip(fx(q[ok][:, 2]), z[ok][:, 2]):
            cv2.circle(frame, (int(x), int(y)), int(FOCAL*0.045/zz*SUB), ROD_COL, -1, AA, SHIFT)
        return
    A2, ZA = F.PJ(anch[sel]); F2, ZF = F.PJ(feet[sel])
    AF = np.concatenate([A2, F2], axis=1)
    lo, hi = AF.min(axis=1), AF.max(axis=1)
    okr = ((ZA.min(axis=1) > 0.3) & (ZF.min(axis=1) > 0.3) &
           (hi[:, 0] > -60) & (lo[:, 0] < W + 60) & (hi[:, 1] > -60) & (lo[:, 1] < H + 60))
    kr = np.where(okr)[0]
    if len(kr):
        QF = fx(F2[kr]); RF = (FOCAL*PIN_FOOT/ZF[kr]*SUB).astype(int)
        for a in range(len(kr)):
            for j in (0, 1):
                cv2.circle(frame, (int(QF[a, j, 0]), int(QF[a, j, 1])), int(RF[a, j]), (150, 154, 168), -1, AA, SHIFT)
        cv2.polylines(frame, list(fx(np.stack([F2[kr], A2[kr]], axis=2).reshape(-1, 2, 2))), False,
                      ROD_COL, max(1, int(round(FOCAL*PIN_W/F.zB))), AA, SHIFT)
