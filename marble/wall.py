"""Background: wall gradient + spotlight + light spill, tile lines, embossed watermark, section badge."""
from .common import *

# ---------- V5 studio background (blackish wall + spotlight + light spill) ----------
BG_TINT   = np.array(BG_TINT, np.float32)           # wall values come from THEMES at the top
SPOT_SIG  = SPOT_SIG*S                              # spotlight radius (quarter-res pixels, as in V5)
SPILL_SX, SPILL_SY = SPILL_SIG[0]*S, SPILL_SIG[1]*S # light-spill radius around each hit plank
SH_LUT = np.round(255.0*(1.0 - SHADOW_K*np.arange(256)/255.0)).astype(np.uint8)
QX = np.arange(QW, dtype=np.float32); QY = np.arange(QH, dtype=np.float32)

# ---------- 3D watermark texture (dim emboss, toned for the dark wall) ----------
HAS_WM = bool(WATERMARK.strip() or A.logo)
WM_OPACITY = 0.62                                   # watermark strength (1.0 = full emboss, lower = more subtle)
if A.logo:                                              # your own logo image replaces the text watermark
    _lg = cv2.imread(A.logo, cv2.IMREAD_UNCHANGED)
    if _lg is None: sys.exit(f"ERROR: cannot read the logo image '{A.logo}'")
    if _lg.ndim == 2: _lg = cv2.cvtColor(_lg, cv2.COLOR_GRAY2BGRA)
    elif _lg.shape[2] == 3: _lg = cv2.cvtColor(_lg, cv2.COLOR_BGR2BGRA)
    WM = _lg[..., [2, 1, 0, 3]].astype(np.float32)/255.0
    WM[..., :3] *= WM[..., 3:4]*255.0
    TH, TW = WM.shape[:2]
    TEX_SRC = np.float32([[0, 0], [TW, 0], [TW, TH], [0, TH]])
    WHW = wm_width*0.28; WHH = WHW*TH/TW
elif HAS_WM:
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

def layer_wall(F):
    """Wall gradient with the spotlight that follows the ball, plus coloured light spill behind lit blocks."""
    PJ, sel, since = F.PJ, F.sel, F.since
    bsq, _ = PJ(F.B[None])
    gxs = np.exp(-(QX - bsq[0, 0]/4.0)**2/(2.0*SPOT_SIG**2)).astype(np.float32)
    gys = np.exp(-(QY - bsq[0, 1]/4.0)**2/(2.0*SPOT_SIG**2)).astype(np.float32)
    bgq = (BG_BASE + BG_SPOT*np.outer(gys, gxs))[..., None]*BG_TINT
    if BG_CYCLE:                                        # wall colour drifts through the cycle; lighter towards the top-right
        cols = np.float32(BG_CYCLE[1:]); u = F.t/LOOP_DURATION*len(cols); i = int(u) % len(cols); w = u - int(u); w = w*w*(3 - 2*w)
        ramp = 1.0 + BG_DIAG*(QX[None, :]/QW - QY[:, None]/QH)
        bgq = ((ramp + BG_SPOT/BG_BASE*np.outer(gys, gxs))[..., None]*(cols[i]*(1 - w) + cols[(i + 1) % len(cols)]*w)
               + 70.0*np.clip(ramp - 1.15, 0, None)[..., None])
    lk = np.where(F.is_lit)[0]
    if len(lk):
        sp2, zsp = PJ(spill_w[sel[lk]])
        mrg = 3.0*max(SPILL_SX, SPILL_SY)*4.0
        on = ((zsp > 0.3) & (sp2[:, 0] > -mrg) & (sp2[:, 0] < W + mrg) &
              (sp2[:, 1] > -mrg) & (sp2[:, 1] < H + mrg))
        if on.any():
            lk = lk[on]; sp2 = sp2[on]
            GXs = np.exp(-(QX[None, :] - sp2[:, 0:1]/4.0)**2/(2.0*SPILL_SX**2)).astype(np.float32)
            GYs = np.exp(-(QY[None, :] - (sp2[:, 1:2]/4.0 - SPILL_UP*SPILL_SY))**2/(2.0*SPILL_SY**2)).astype(np.float32)
            wcol = (GGL[sel[lk]]*(0.22 + 0.44*np.exp(-3.0*since[lk]))[:, None]*SPILL_GAIN).astype(np.float32)
            spill = np.stack([(GYs*wcol[:, c:c+1]).T @ GXs for c in range(3)], axis=-1)
            bgq = bgq + 128.0*(1.0 - np.exp(-spill/128.0))           # V5 soft clamp
    return cv2.resize(np.clip(bgq, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)

def layer_tiles(F, frame):
    """Faint tile lines, slightly lighter than the wall."""
    C, f_ = F.C, F.f
    Cw = C + f_*((WALL_Y - C[1])/f_[1])
    kk = np.arange(int(np.floor((Cw[2] - 8.5)/TILE_H)), int(np.ceil((Cw[2] + 4.5)/TILE_H)) + 1)
    xa, xb = Cw[0] - 3.2, Cw[0] + 3.2
    jj = np.arange(int(np.floor(xa/TILE_W)) - 1, int(np.ceil(xb/TILE_W)) + 1)
    KK, JJ = np.meshgrid(kk, jj, indexing='ij')
    xv = ((JJ + TILE[2]*(KK % 2))*TILE_W).ravel(); zv = (KK*TILE_H).ravel().astype(np.float64)
    wy = np.full(len(xv), WALL_Y)
    ver = np.stack([np.stack([xv, wy, zv], 1), np.stack([xv, wy, zv + TILE_H], 1)], 1)
    zh = kk*TILE_H; hy = np.full(len(kk), WALL_Y)
    hor = np.stack([np.stack([np.full(len(kk), xa), hy, zh], 1),
                    np.stack([np.full(len(kk), xb), hy, zh], 1)], 1)
    q, _ = F.PJ(np.concatenate([ver, hor]).reshape(-1, 3))
    tm = np.zeros((H, W), np.uint8)
    cv2.polylines(tm, list(fx(q).reshape(-1, 2, 2)), False, TILE_LIFT, TH2, AA, SHIFT)
    return cv2.add(frame, cv2.merge([tm, tm, tm]))

def layer_watermark(F, frame, shade=None):
    """Watermark painted ON the wall: a real wall-plane quad, perspective-correct, kept at a fixed spot of the screen.
    Blocks, rods, rails and the ball pass in front of it, and shadows fall across it."""
    ax, ay = W*0.5, H*0.16                                         # where it sits on screen (fraction of the frame)
    d = F.f + ((ax - PPX)/FOCAL)*F.r + ((PPY - ay)/FOCAL)*F.u      # view ray through that pixel
    if d[1] <= 1e-6: return
    P = F.C + ((WALL_Y - F.C[1])/d[1])*d                            # where the ray meets the wall
    px_m = FOCAL/max(float((P - F.C) @ F.f), 1e-3)                  # pixels per metre at the wall
    tw = min(0.42*W, 520.0*S); th = tw*TH/TW
    if th > 0.075*H: tw *= 0.075*H/th
    hw = 0.5*tw/px_m; hh = hw*TH/TW                                 # half width / height on the wall (metres)
    wx, wz = float(P[0]), float(P[2])
    q, zq = F.PJ(np.array([[wx-hw, WALL_Y, wz+hh], [wx+hw, WALL_Y, wz+hh],
                           [wx+hw, WALL_Y, wz-hh], [wx-hw, WALL_Y, wz-hh]]))
    if (zq < 0.3).any(): return
    x0, x1 = max(0, int(np.floor(q[:, 0].min()))), min(W, int(np.ceil(q[:, 0].max())))
    y0, y1 = max(0, int(np.floor(q[:, 1].min()))), min(H, int(np.ceil(q[:, 1].max())))
    if x1 <= x0 or y1 <= y0: return
    Mh = cv2.getPerspectiveTransform(TEX_SRC, (q - [x0, y0]).astype(np.float32))
    wp = cv2.warpPerspective(WM, Mh, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    r, c = np.nonzero(wp[..., 3] > 0)                              # only where the text/logo covers (texture is premultiplied)
    if not len(r): return
    roi = frame[y0:y1, x0:x1]; a = wp[r, c, 3:4]*WM_OPACITY
    sf = (shade[y0 + r, x0 + c, None].astype(np.float32)/255.0) if shade is not None else 1.0
    roi[r, c] = np.clip(roi[r, c].astype(np.float32)*(1 - a) + wp[r, c, :3]*WM_OPACITY*sf, 0, 255).astype(np.uint8)

def layer_badge(F, frame):
    """Section number in the top-left corner for the first seconds of each instrument section."""
    i = int(np.searchsorted(sec_t, F.t, side='right'))
    if F.t - (sec_t[i - 1] if i else 0.0) > 3.5: return
    x0, y0, w, h = int(44*S), int(70*S), int(104*S), int(84*S)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (62, 66, 98), -1, AA)
    org = (x0 + int(14*S), y0 + int(60*S))
    cv2.putText(frame, f"{i + 1:02d}", org, cv2.FONT_HERSHEY_DUPLEX, 1.7*S, (130, 12, 24), max(2, int(9*S)), AA)
    cv2.putText(frame, f"{i + 1:02d}", org, cv2.FONT_HERSHEY_DUPLEX, 1.7*S, (255, 255, 255), max(1, int(3*S)), AA)
