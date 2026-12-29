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
    if shape in ("round", "bar_round"):                 # rounded rectangle: quarter circle on each corner
        rv = 0.18 if shape == "bar_round" else 0.42
        ru = rv*hD/hL; t = np.linspace(0, np.pi/2, 7)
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

def det_dots(frame, F, gi, lit, hot, glow):             # the two recessed peg holes of a xylophone bar
    if not top_visible(F, gi): return
    is_p = MESH[gi]["st"]["lit"] == "pastel"
    R = (0.20 if is_p else 0.28)*half[gi, 1]
    for u in (-0.70 if is_p else -0.72, 0.70 if is_p else 0.72):
        ring = top_pts(gi, [(u, 0.0)])[0] + R*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        if is_p:
            rim = top_pts(gi, [(u, 0.0)])[0] + (R*1.28)*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
            cv2.fillConvexPoly(frame, fx(F.PJ(rim)[0]), (58, 56, 62), AA, SHIFT)
        cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), (24, 24, 28), AA, SHIFT)

def det_rivets(frame, F, gi, lit, hot, glow):           # two tiny glossy silver rivets on a brushed metal plate
    if not top_visible(F, gi): return
    R = 0.16*half[gi, 1]
    for u in (-0.70, 0.70):
        ctr = top_pts(gi, [(u, 0.0)])[0]
        outer = ctr + R*1.18*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        dome = ctr + R*0.92*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
        cv2.fillConvexPoly(frame, fx(F.PJ(outer)[0]), (28, 30, 36), AA, SHIFT)
        cv2.fillConvexPoly(frame, fx(F.PJ(dome)[0]), (168, 174, 186), AA, SHIFT)
        q_hi, z_hi = F.PJ((ctr - pa[gi]*R*0.28 - pb[gi]*R*0.22)[None])
        if z_hi[0] > 0.3:
            rr = max(SUB//2, int(FOCAL*R*0.38/z_hi[0]*SUB))
            p_hi = fx(q_hi[0])
            cv2.circle(frame, (int(p_hi[0]), int(p_hi[1])), rr, (226, 232, 240), -1, AA, SHIFT)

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

DETAILS = dict(grille=det_grille, panel=det_panel, dots=det_dots, speaker=det_speaker, keys=det_keys, rivets=det_rivets)

KEY = LIGHT + np.array([0.0, -0.7, 0.6]); KEY /= np.linalg.norm(KEY)   # shading light of the realistic blocks: the sun, lifted towards the viewer so faces we see are lit
def lighting(F, gi):                                    # (half vector for highlights, unit vector to the camera) at a block
    V = F.C - pc[gi]; V /= np.linalg.norm(V); H = KEY + V
    return H/np.linalg.norm(H), V
def poly(frame, F, P3, col):                            # flat-filled polygon from 3D points
    cv2.fillConvexPoly(frame, fx(F.PJ(P3)[0]), tup(np.clip(col, 0, 255)), AA, SHIFT)

def body_of(gi, st):
    """A block's body gradient. With --pitch-layout, families whose bodies are coloured (a `bodies` list, aqua glass) take the note's colour."""
    if NOTE_BD[gi] is not None and ("bodies" in st or st["lit"] == "aqua"): return NOTE_BD[gi]
    return st["bodies"][SRC[gi] % len(st["bodies"])] if "bodies" in st else st["body"]

def draw_caustic_on_block(frame, F, gi, lit, fl, qt, gain=0.45):
    """Restrained physical hit feedback on top of a block: tight contact shadow + refracted coloured caustic pool."""
    if HIT_FX != "caustic": return
    lo, hi = qt.min(0), qt.max(0)
    x0 = max(0, int(np.floor(lo[0])) - 2); x1 = min(W, int(np.ceil(hi[0])) + 2)
    y0 = max(0, int(np.floor(lo[1])) - 2); y1 = min(H, int(np.ceil(hi[1])) + 2)
    rw, rh = x1 - x0, y1 - y0
    if rw < 3 or rh < 3: return
    mask = None
    s_dir = SUNv - float(SUNv @ pn[gi])*pn[gi]          # shadow / caustic direction across the top face (downward-right)
    sn = float(np.linalg.norm(s_dir))
    s_dir = s_dir/sn if sn > 1e-6 else pa[gi]
    for j, (bpos, _zb) in enumerate(F.BS):
        db = bpos - pc[gi]
        u = float(db @ pa[gi]); v = float(db @ pb[gi]); h = float(db @ pn[gi]) - (half[gi, 2] + BALL_R)
        if abs(u) > half[gi, 0] + BALL_R*0.85 or abs(v) > half[gi, 1] + BALL_R*0.85 or h < -0.06 or h > 0.56:
            continue
        cl = float(np.clip(1.0 - max(0.0, h)/0.44, 0.0, 1.0)**1.65)
        if cl <= 0.02: continue
        if mask is None:
            mask = np.zeros((rh, rw), np.uint8)
            cv2.fillConvexPoly(mask, fx(qt - (x0, y0)), 255, AA, SHIFT)
        cp = pc[gi] + np.clip(u, -half[gi, 0]*0.92, half[gi, 0]*0.92)*pa[gi] + np.clip(v, -half[gi, 1]*0.92, half[gi, 1]*0.92)*pb[gi] + pn[gi]*(half[gi, 2] + 0.002)
        # 1) Tight dark elliptical contact shadow directly underneath the marble
        sh_ctr = cp + s_dir*min(0.075, max(0.0, h)*0.22)
        r_sh = BALL_R*(0.62 + 0.55*max(0.0, h))
        sh_ring = F.PJ(sh_ctr + r_sh*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi]))[0]
        sh_u8 = np.zeros((rh, rw), np.uint8)
        cv2.fillConvexPoly(sh_u8, fx(sh_ring - (x0, y0)), 255, AA, SHIFT)
        sh_m = cv2.GaussianBlur(sh_u8, (0, 0), max(1.2, (3.2 + 8.0*max(0.0, h))*S)).astype(np.float32)/255.0
        # 2) Refracted coloured caustic pool shifted slightly along the key-light ray (matches the marble tint)
        c_ctr = cp + s_dir*0.055
        r_ca = BALL_R*(0.78 + 0.25*max(0.0, h))
        ca_ring = F.PJ(c_ctr + r_ca*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi]))[0]
        ca_u8 = np.zeros((rh, rw), np.uint8)
        cv2.fillConvexPoly(ca_u8, fx(ca_ring - (x0, y0)), 255, AA, SHIFT)
        ca_m = cv2.GaussianBlur(ca_u8, (0, 0), max(1.8, 7.5*S)).astype(np.float32)/255.0
        ca_col = (f3(72, 166, 248) if j == 0 else f3(244, 134, 28)) if BALL_STYLE == "glass_swirl" else GGL[gi]
        m_a = mask.astype(np.float32)/255.0
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        roi *= (1.0 - (0.52*cl*sh_m*m_a)[..., None])
        roi += (ca_m*m_a*cl*gain)[..., None]*ca_col
        frame[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    # Soft lingering refracted pool immediately after block impact (matches the ball tint for that block)
    since = F.t - hit_t[gi]
    if lit and aud[gi] and 0.0 <= since < 0.30:
        fade = float(np.exp(-8.5*since))
        if fade > 0.04:
            if mask is None:
                mask = np.zeros((rh, rw), np.uint8)
                cv2.fillConvexPoly(mask, fx(qt - (x0, y0)), 255, AA, SHIFT)
            cp = pc[gi] + pn[gi]*(half[gi, 2] + 0.002)
            r_ca = BALL_R*(0.92 + 0.65*since)
            ca_ring = F.PJ(cp + r_ca*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi]))[0]
            ca_u8 = np.zeros((rh, rw), np.uint8)
            cv2.fillConvexPoly(ca_u8, fx(ca_ring - (x0, y0)), 255, AA, SHIFT)
            ca_m = cv2.GaussianBlur(ca_u8, (0, 0), max(2.0, 9.0*S)).astype(np.float32)/255.0
            m_a = mask.astype(np.float32)/255.0
            if BALL_STYLE == "glass_swirl":
                ling_col = f3(72, 166, 248) if (len(F.BS) < 2 or MESH[gi]["st"]["lit"] == "pastel") else f3(244, 134, 28)
            else:
                ling_col = GGL[gi]
            roi = frame[y0:y1, x0:x1].astype(np.float32)
            roi += (ca_m*m_a*fade*gain*0.58)[..., None]*ling_col
            frame[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

def draw_pastel_bar(frame, F, gi, lit, fl):
    """Satin-matte pastel xylophone bar: stays pastel before and after hit, soft bevel, peg holes, caustic contact."""
    m = MESH[gi]; st = m["st"]; K = len(m["top"])
    q, _ = F.PJ(np.vstack([m["top"], m["bot"]])); qt, qb = q[:K], q[K:]
    bd = body_of(gi, st)
    b1, b2 = f3(*bd[0]), f3(*bd[1])
    glow = GGL[gi]; hot = np.minimum(255, glow + 40 + 90*fl)
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0]:
        j2 = (j + 1) % K
        sh = 0.56 + 0.44*max(0.0, float(m["sn"][j] @ KEY))
        grad_face(frame, np.array([qt[j], qt[j2], qb[j2], qb[j]]), b1*sh, b2*sh, None, 0.0)
    if not top_visible(F, gi):
        grad_face(frame, qb, b2*0.52, b2*0.38, None, 0.0)
        return
    tsh = 0.88 + 0.12*max(0.0, float(pn[gi] @ KEY))
    lift = 10.0*fl if lit else 0.0
    grad_face(frame, qt, np.minimum(255, b1*tsh*1.08 + lift), np.minimum(255, b2*tsh*1.05 + lift), None, 0.0)
    inner = F.PJ(top_pts(gi, m["uv"]*0.90))[0]
    grad_face(frame, inner, np.minimum(255, b1*tsh + lift), np.minimum(255, (b1*0.76 + b2*0.24)*tsh + lift), None, 0.06)
    for d in st.get("detail", ()): DETAILS[d](frame, F, gi, lit, hot, glow)
    draw_caustic_on_block(frame, F, gi, lit, fl, qt, gain=0.34)

def draw_metal_plate(frame, F, gi, lit, fl):
    """Brushed dark gunmetal plate with satin-chrome beveled front edge, silver rivets, and caustic pool."""
    m = MESH[gi]; st = m["st"]; K = len(m["top"])
    q, _ = F.PJ(np.vstack([m["top"], m["bot"]])); qt, qb = q[:K], q[K:]
    b1, b2 = f3(*st["body"][0]), f3(*st["body"][1])
    Hv, _ = lighting(F, gi)
    glow = GGL[gi]; hot = np.minimum(255, glow + 40 + 90*fl)
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0]:
        j2 = (j + 1) % K; n = m["sn"][j]
        if float(n @ pb[gi]) < -0.5:                                    # satin-chrome front beveled edge
            spec = max(0.0, float(n @ Hv))**16
            c_hi = np.minimum(255, f3(186, 192, 202) + 22.0*spec)
            c_lo = np.minimum(255, f3(94, 102, 114) + 38.0*spec)
            grad_face(frame, np.array([qt[j], qt[j2], qb[j2], qb[j]]), c_hi, c_lo, None, 0.28)
        else:
            sh = 0.48 + 0.52*max(0.0, float(n @ KEY))
            grad_face(frame, np.array([qt[j], qt[j2], qb[j2], qb[j]]), b1*sh*1.1, b2*sh*0.9, None, 0.10)
    if not top_visible(F, gi):
        grad_face(frame, qb, b2*0.48, b2*0.32, None, 0.0)
        return
    grad_face(frame, qt, f3(192, 198, 208), f3(102, 110, 122), None, 0.18)  # satin-chrome bevel rim
    inner = F.PJ(top_pts(gi, m["uv"]*0.92))[0]
    tsh = 0.84 + 0.16*max(0.0, float(pn[gi] @ KEY))
    grad_face(frame, inner, b1*tsh*1.18, b2*tsh*0.88, None, 0.14)
    # Brushed-metal fine directional streaks along the plate length (clipped to inner top polygon)
    lo, hi = inner.min(0), inner.max(0)
    x0 = max(0, int(np.floor(lo[0])) - 1); x1 = min(W, int(np.ceil(hi[0])) + 1)
    y0 = max(0, int(np.floor(lo[1])) - 1); y1 = min(H, int(np.ceil(hi[1])) + 1)
    if x1 - x0 > 4 and y1 - y0 > 4:
        bm = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(bm, fx(inner - (x0, y0)), 255, AA, SHIFT)
        streak = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for u in np.linspace(-0.88, 0.88, 11):
            p_a = F.PJ(top_pts(gi, [(u, -0.88)]))[0][0] - (x0, y0)
            p_b = F.PJ(top_pts(gi, [(u, 0.88)]))[0][0] - (x0, y0)
            cv2.line(streak, (int(round(p_a[0])), int(round(p_a[1]))), (int(round(p_b[0])), int(round(p_b[1]))), 255, 1, AA)
        al = (bm > 0).astype(np.float32)*(streak.astype(np.float32)/255.0)*0.09
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = np.clip(roi + al[..., None]*f3(196, 204, 218), 0, 255).astype(np.uint8)
    for d in st.get("detail", ()): DETAILS[d](frame, F, gi, lit, hot, glow)
    draw_caustic_on_block(frame, F, gi, lit, fl, qt, gain=0.72)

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

def draw_aqua(frame, F, gi, lit, fl):
    """Aqua glass bar or puck: the wall and standoffs show through, edges catch the light, it flares when hit."""
    m = MESH[gi]; K = len(m["top"])
    q, _ = F.PJ(np.vstack([m["top"], m["bot"]])); qt, qb = q[:K], q[K:]
    pad = int(34*S) + 2
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - pad, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + pad, (W, H))
    if x1 - x0 < 4 or y1 - y0 < 4: return
    o = np.array([x0, y0]); roi = frame[y0:y1, x0:x1]
    since = F.t - hit_t[gi]
    hot = float(np.exp(-5.0*since)) if lit and aud[gi] and since >= 0 else 0.0
    hull = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
    halo = np.zeros(roi.shape[:2], np.uint8); cv2.fillConvexPoly(halo, fx(hull - o), 255, AA, SHIFT)
    halo = cv2.GaussianBlur(halo, (0, 0), max(1.0, 11.0*S)).astype(np.float32)/255.0
    roi[:] = np.clip(roi + halo[..., None]*f3(20, 150, 170)*(0.34 + 0.55*hot), 0, 255).astype(np.uint8)
    bd = body_of(gi, m["st"]); b1, b2 = f3(*bd[0]), f3(*bd[1])
    def glass(poly_q, col, alpha):
        lay = roi.copy(); cv2.fillConvexPoly(lay, fx(poly_q - o), tup(np.clip(col, 0, 255)), AA, SHIFT)
        cv2.addWeighted(lay, alpha, roi, 1.0 - alpha, 0, dst=roi)
    glass(qb, b2, 0.34)
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0]:
        j2 = (j + 1) % K; sh = 0.70 + 0.55*max(0.0, float(m["sn"][j] @ KEY))
        glass(np.array([qt[j], qt[j2], qb[j2], qb[j]]), b1*sh*(0.8 + 0.4*hot) + 90*hot, 0.60)
    edge = tup(np.minimum(255, f3(168, 250, 255) + 60*hot))
    th = max(1, int(round(0.9*S)))
    if top_visible(F, gi):
        glass(qt, b1 + 110*hot, 0.46 + 0.30*hot)
        inner = F.PJ(top_pts(gi, m["uv"]*0.80))[0]
        glass(inner, b1*1.12 + 60 + 100*hot, 0.20)
        shine = F.PJ(top_pts(gi, [(-0.78, 0.30), (0.55, 0.30), (0.40, 0.62), (-0.70, 0.62)]))[0]
        glass(shine, f3(230, 255, 255), 0.22)
        cv2.polylines(roi, [fx(inner - o)], True, tup(np.minimum(255, b1 + 25)), 1, AA, SHIFT)
        cv2.polylines(roi, [fx(qt - o)], True, edge, th, AA, SHIFT)
        caps = ((-0.66, 0.0), (0.66, 0.0)) if m["st"]["shape"] != "disc" else ((0.0, 0.0),)
        for u, v in caps:                                 # chrome bolt caps (a soft centre boss on a puck)
            ctr = top_pts(gi, [(u, v)])[0]; R = 0.22*half[gi, 1] if len(caps) == 2 else 0.16*half[gi, 0]
            for k, col in ((1.25, (30, 66, 78)), (1.0, (150, 196, 208)), (0.45, (232, 250, 255))):
                ring = ctr + R*k*(np.cos(ang)[:, None]*pa[gi] + np.sin(ang)[:, None]*pb[gi])
                cv2.fillConvexPoly(roi, fx(F.PJ(ring)[0] - o), col, AA, SHIFT)
    cv2.polylines(roi, [fx(qb - o)], True, tup(np.minimum(255, b1 + 10)), 1, AA, SHIFT)
    for j in np.nonzero(np.einsum('kj,kj->k', m["sn"], F.C - m["sc"]) > 0)[0][::1 if K < 12 else 6]:
        cv2.polylines(roi, [fx(np.array([qt[j], qb[j]]) - o)], False, edge, 1, AA, SHIFT)

def draw_block(frame, F, gi, lit, fl):
    """One block of a BLOCKS family: shaded sides, top face, then whatever lights up when it is hit."""
    m = MESH[gi]; st = m["st"]; K = len(m["top"])
    if st["shape"] == "tube": return draw_tube(frame, F, gi, lit, fl)
    if st["lit"] == "aqua": return draw_aqua(frame, F, gi, lit, fl)
    if st["lit"] == "pastel": return draw_pastel_bar(frame, F, gi, lit, fl)
    if st["lit"] == "metalplate": return draw_metal_plate(frame, F, gi, lit, fl)
    q, _ = F.PJ(np.vstack([m["top"], m["bot"]])); qt, qb = q[:K], q[K:]
    bd = body_of(gi, st)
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

PIN_W, PIN_FOOT = (0.009, 0.020) if (RAIL_STYLE == "wire" and HIT_FX == "caustic") else ((0.009, 0.016) if RAIL_STYLE == "wire" else (0.018, 0.03))
if AQUA: PIN_W, PIN_FOOT = 0.062, 0.066              # chunky polished standoffs
def layer_rods(F, frame):
    """The pins that hold each block to the wall, with their chrome feet/anchor discs."""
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
                cx, cy, rr = int(QF[a, j, 0]), int(QF[a, j, 1]), max(SUB, int(RF[a, j]))
                if AQUA:
                    for k, col in ((1.18, (6, 26, 34)), (1.0, (104, 150, 164)), (0.66, (34, 62, 74))):
                        cv2.circle(frame, (cx, cy), int(rr*k), col, -1, AA, SHIFT)
                    cv2.circle(frame, (cx - rr//3, cy - rr//3), max(SUB//2, rr//5), (190, 240, 246), -1, AA, SHIFT)
                elif HIT_FX == "caustic":
                    cv2.circle(frame, (cx, cy), int(rr*1.12), (64, 70, 78), -1, AA, SHIFT)
                    cv2.circle(frame, (cx, cy), rr, (162, 168, 178), -1, AA, SHIFT)
                    cv2.circle(frame, (cx - rr//4, cy - rr//4), max(SUB//2, rr//3), (218, 224, 232), -1, AA, SHIFT)
                else:
                    cv2.circle(frame, (cx, cy), rr, (150, 154, 168), -1, AA, SHIFT)
        raw_seg = np.stack([F2[kr], A2[kr]], axis=2).reshape(-1, 2, 2)
        pw = max(1, int(round(FOCAL*PIN_W/F.zB)))
        cv2.polylines(frame, list(fx(raw_seg)), False, (40, 68, 80) if AQUA else ROD_COL, pw, AA, SHIFT)
        if AQUA:                                          # bright stripe along the chrome, and a capped end
            cv2.polylines(frame, list(fx(raw_seg - np.array([0.0, pw*0.22]))), False, (146, 208, 220), max(1, pw//3), AA, SHIFT)
            for x, y in fx(A2[kr].reshape(-1, 2)):
                cv2.circle(frame, (int(x), int(y)), int(pw*0.62*SUB), (18, 36, 46), -1, AA, SHIFT)
                cv2.circle(frame, (int(x), int(y)), int(pw*0.44*SUB), (86, 132, 148), -1, AA, SHIFT)
            return
        if HIT_FX == "caustic":
            cv2.polylines(frame, list(fx(raw_seg - np.array([0.0, 1.0]))), False, (186, 192, 202), max(1, pw//2), AA, SHIFT)
