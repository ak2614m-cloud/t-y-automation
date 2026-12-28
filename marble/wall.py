"""Background: wall gradient + spotlight + light spill, plaster/panel textures, tile lines, embossed watermark."""
from scipy.ndimage import gaussian_filter
from .common import *

# ---------- V5 studio background (wall + spotlight + optional light spill) ----------
BG_TINT   = np.array(BG_TINT, np.float32)           # wall values come from THEMES at the top
SPOT_SIG  = SPOT_SIG*S                              # spotlight radius (quarter-res pixels, as in V5)
SPILL_SX, SPILL_SY = SPILL_SIG[0]*S, SPILL_SIG[1]*S # light-spill radius around each hit plank
SH_LUT = np.round(255.0*(1.0 - SHADOW_K*np.arange(256)/255.0)).astype(np.uint8)
QX = np.arange(QW, dtype=np.float32); QY = np.arange(QH, dtype=np.float32)

# ---------- wall decoration: embossed handle, neon sign, emblem, equaliser sticker, or your own images ----------
# Each entry: tex = RGBA (colour already multiplied by alpha), hw = half width on the wall (m), op = strength, lit = glows (ignores shadows)
def _font(px):
    try: return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), px)
    except Exception: return ImageFont.load_default()
def _txt(text, px, fill, pad=40, dx=0, dy=0):
    f = _font(px); l, tp, rg, bt = f.getbbox(text)
    im = Image.new("RGBA", ((rg - l) + 2*pad, (bt - tp) + 2*pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((pad - l + dx, pad - tp + dy), text, font=f, fill=fill)
    return im
def _glow(im, col, r=14):                               # coloured halo behind a shape: what makes it read as a light
    al = im.split()[3]; halo = Image.new("RGBA", im.size, tuple(col) + (0,))
    halo.putalpha(al.filter(ImageFilter.GaussianBlur(r)).point(lambda v: min(255, int(v*1.6))))
    tight = Image.new("RGBA", im.size, tuple(col) + (0,)); tight.putalpha(al.filter(ImageFilter.GaussianBlur(r/3)))
    return Image.alpha_composite(Image.alpha_composite(halo, tight), im)
def _entry(im, hw, op=1.0, lit=False, side=0.0):         # side: 0 = behind the path, 1 = off to one side (alternating left / right)
    t = np.asarray(im.convert("RGBA")).astype(np.float32)/255.0; t[..., :3] *= t[..., 3:4]*255.0
    return dict(tex=t, hw=hw, op=op, lit=lit, side=side, src=np.float32([[0, 0], [t.shape[1], 0], [t.shape[1], t.shape[0]], [0, t.shape[0]]]))
_DC = [tuple(int(v) for v in c) for c in (GLOW_COLS or [(0, 225, 255), (255, 60, 200), (255, 215, 50)])]
DECOR = []
_name = WATERMARK.strip()
if A.logo:                                              # your own logo takes the place of the embossed handle
    _lg = cv2.imread(A.logo, cv2.IMREAD_UNCHANGED)
    if _lg is None: sys.exit(f"ERROR: cannot read the logo image '{A.logo}'")
    if _lg.ndim == 2: _lg = cv2.cvtColor(_lg, cv2.COLOR_GRAY2BGRA)
    elif _lg.shape[2] == 3: _lg = cv2.cvtColor(_lg, cv2.COLOR_BGR2BGRA)
    DECOR.append(_entry(Image.fromarray(_lg[..., [2, 1, 0, 3]]), wm_width*0.28, 0.62))
elif _name:                                             # the handle, embossed into the wall
    if AQUA:                                            # raised teal lettering with a light top edge
        tex = _txt(_name, 80, (2, 20, 28, 200), 34, 4, 7).filter(ImageFilter.GaussianBlur(4))
        for k in range(4, 0, -1): tex = Image.alpha_composite(tex, _txt(_name, 80, (10, 58, 74, 255), 34, k, int(round(k*1.2))))
        DECOR.append(_entry(Image.alpha_composite(tex, _txt(_name, 80, (72, 168, 186, 255), 34)), wm_width*0.40, 0.92))
    elif WM_EMBOSS_DARK:                                # subtle embossed slate-charcoal 3D wall text matching upper-left key light
        tex = _txt(_name, 80, (28, 34, 42, 95), 34, 4, 5).filter(ImageFilter.GaussianBlur(4))
        for k in range(3, 0, -1):
            tex = Image.alpha_composite(tex, _txt(_name, 80, (50, 56, 66, 220), 34, k, int(round(k*1.1))))
        DECOR.append(_entry(Image.alpha_composite(tex, _txt(_name, 80, (76, 84, 96, 255), 34)), wm_width*0.30, 0.75))
    else:
        tex = _txt(_name, 80, (8, 9, 14, 150), 30, 0, 8).filter(ImageFilter.GaussianBlur(6))
        for k in range(4, 0, -1): tex = Image.alpha_composite(tex, _txt(_name, 80, (52, 55, 70, 255), 30, k, int(round(k*1.5))))
        _ink, _op = ((34, 36, 44, 255), 0.80) if BG_BASE > 150 else ((120, 124, 140, 255), 0.62)   # light wall: dark ink, or the handle cannot be read
        DECOR.append(_entry(Image.alpha_composite(tex, _txt(_name, 80, _ink, 30)), wm_width/2, _op))
if os.path.isdir(A.decor):                              # your own artwork, in file-name order
    for _f in sorted(glob.glob(os.path.join(A.decor, "*"))):
        _im = cv2.imread(_f, cv2.IMREAD_UNCHANGED)
        if _im is None: continue
        if _im.ndim == 2: _im = cv2.cvtColor(_im, cv2.COLOR_GRAY2BGRA)
        elif _im.shape[2] == 3: _im = cv2.cvtColor(_im, cv2.COLOR_BGR2BGRA)
        DECOR.append(_entry(Image.fromarray(_im[..., [2, 1, 0, 3]]), wm_width*0.30))
    if len(DECOR) < 2: sys.exit(f"ERROR: no readable images in the decoration folder '{A.decor}'")
elif A.decor not in ("", "none"): sys.exit(f"ERROR: --decor must be a folder of images, 'none', or empty (got '{A.decor}')")
elif A.decor == "" and not NO_DECOR:
    c1, c2, c3 = _DC[0], _DC[1 % len(_DC)], _DC[2 % len(_DC)]; WH = (245, 246, 252, 255)
    def canvas(w, h): im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
    def note(d, x, y, k=1.0, fill=WH):                 # one music note: head, stem, flag
        d.ellipse((x - 30*k, y - 22*k, x + 30*k, y + 22*k), fill=fill); d.rectangle((x + 18*k, y - 150*k, x + 30*k, y), fill=fill)
        d.polygon([(x + 30*k, y - 150*k), (x + 88*k, y - 118*k), (x + 88*k, y - 80*k), (x + 30*k, y - 110*k)], fill=fill)
    def poly(n, r, col, rot=-90.0, w=16):               # neon outline of a regular shape
        im, d = canvas(420, 420); p = [(210 + r*np.cos(np.radians(rot + 360*i/n)), 210 + r*np.sin(np.radians(rot + 360*i/n))) for i in range(n)]
        d.line(p + p[:2], fill=col + (255,), width=w, joint="curve"); d.line(p + p[:2], fill=(255, 255, 255, 235), width=w//3, joint="curve")
        return _glow(im, col, 14)
    small = wm_width*0.17
    em, d = canvas(520, 520)                            # round emblem: two-colour ring, dark face, music note
    d.ellipse((60, 60, 460, 460), fill=(16, 17, 24, 235), outline=c1 + (255,), width=20); d.arc((60, 60, 460, 460), 20, 200, fill=c2 + (255,), width=20)
    note(d, 250, 326)
    n1, d = canvas(300, 340); note(d, 120, 270, 1.25)   # single note, and a beamed pair
    n2, d = canvas(420, 340); note(d, 110, 280, 1.0); note(d, 280, 250, 1.0); d.polygon([(128, 130), (310, 100), (310, 140), (128, 170)], fill=WH)
    vy, d = canvas(520, 520)                            # vinyl record
    d.ellipse((40, 40, 480, 480), fill=(14, 14, 18, 255), outline=(70, 72, 82, 255), width=4)
    for r in range(110, 215, 14): d.ellipse((260 - r, 260 - r, 260 + r, 260 + r), outline=(44, 46, 54, 255), width=2)
    d.pieslice((40, 40, 480, 480), 200, 228, fill=(60, 62, 72, 150)); d.pieslice((40, 40, 480, 480), 20, 48, fill=(60, 62, 72, 150))
    d.ellipse((180, 180, 340, 340), fill=c2 + (255,)); d.ellipse((248, 248, 272, 272), fill=(14, 14, 18, 255))
    wv, d = canvas(720, 300)                            # sound wave
    xs = np.linspace(40, 680, 220); ys = 150 - 100*np.sin((xs - 40)/640*np.pi)**2*np.sin((xs - 40)/640*np.pi*9)
    d.line(list(zip(xs, ys)), fill=c1 + (255,), width=14, joint="curve"); d.line(list(zip(xs, ys)), fill=(255, 255, 255, 235), width=5, joint="curve")
    ky, d = canvas(640, 300)                            # one octave of piano keys on a plate
    d.rounded_rectangle((20, 30, 620, 270), 18, fill=(24, 25, 32, 255))
    for i in range(7): d.rounded_rectangle((38 + i*82, 48, 38 + i*82 + 74, 252), 8, fill=(238, 238, 242, 255))
    for i in (0, 1, 3, 4, 5): d.rounded_rectangle((38 + i*82 + 54, 48, 38 + i*82 + 102, 170), 6, fill=(20, 20, 26, 255))
    eq, d = canvas(560, 300)                            # equaliser bars
    for i, h in enumerate((0.35, 0.6, 0.9, 0.55, 0.75, 1.0, 0.65, 0.85, 0.45, 0.7, 0.3)):
        x = 50 + i*43; d.rounded_rectangle((x, 250 - int(190*h), x + 26, 250), 8, fill=(c3, c1, c2)[i % 3] + (255,))
    sign = [_entry(_glow(_txt(_name.lstrip("@").upper(), 96, (255, 255, 255, 255), 60), c2, 16), wm_width*0.46, 1.0, True)] if _name else []
    DECOR += [_entry(_glow(n1, c1, 14), small*0.8, 1.0, True, 1), _entry(_glow(em, c1, 16), wm_width*0.20, 1.0, True),
              _entry(poly(3, 150, c2), small, 1.0, True, 1), _entry(vy, wm_width*0.17, 1.0, False, 1), *sign,
              _entry(_glow(wv, c1, 12), wm_width*0.26, 1.0, True, 1), _entry(_glow(n2, c3, 14), small, 1.0, True, 1),
              _entry(_glow(eq, c3, 12), wm_width*0.24, 0.95, True), _entry(poly(40, 150, c3), small, 1.0, True, 1),
              _entry(ky, wm_width*0.20, 1.0, False, 1), _entry(poly(5, 150, c1), small, 1.0, True, 1)]
HAS_WM = bool(DECOR)
TEX_ON = bool(WALL_GRAIN or WALL_PLASTER)
if TEX_ON:                                              # world-locked tileable wall texture (panelled metal OR seamless fine-grain plaster)
    GTS = int(round(1024*S)); _g = np.random.default_rng(3)
    def _noise(sig):
        # wrap-mode Gaussian avoids allocating a 3x3 float32 tile while keeping exact periodic seams
        n = gaussian_filter(_g.standard_normal((GTS, GTS)).astype(np.float32), sig, mode="wrap")
        return n/n.std()
    if WALL_GRAIN:
        _t = 128.0*(1.0 + WALL_GRAIN*(0.07*_noise(0.8*S) + 0.05*_noise(4.0*S) + 0.07*_noise(60.0*S)))
        _k, _w = GTS//2, max(1, int(round(3*S)))        # wall panels: a seam every half repeat, staggered like brickwork, a rivet in each corner
        for _r in (0, _k):
            _t[_r:_r + _w] *= 0.48; _t[_r + _w:_r + 2*_w] *= 1.14
            for _c in ((0, _k) if _r == 0 else (_k//2, _k//2 + _k)):
                _t[_r:_r + _k, _c:_c + _w] *= 0.48; _t[_r:_r + _k, _c + _w:_c + 2*_w] *= 1.14
                for _dy, _dx in ((5, 5), (5, -5), (-5, 5), (-5, -5)):
                    cv2.circle(_t, ((_c + int(_dx*4*S)) % GTS, (_r + int(_dy*4*S)) % GTS), max(2, int(4*S)), 96.0, -1, cv2.LINE_AA)
        VIG = (1.0 - 0.22*WALL_GRAIN*np.clip(((QX[None, :]/QW - 0.5)**2 + (QY[:, None]/QH - 0.5)**2)/0.5, 0, 1))[..., None].astype(np.float32)
    else:                                               # seamless fine-grain matte plaster (no grid seams, no rivets)
        _t = 128.0*(1.0 + WALL_PLASTER*(0.036*_noise(0.75*S) + 0.022*_noise(2.8*S) + 0.018*_noise(22.0*S)))
        VIG = (1.0 - 0.14*WALL_PLASTER*np.clip(((QX[None, :]/QW - 0.5)**2 + (QY[:, None]/QH - 0.5)**2)/0.55, 0, 1))[..., None].astype(np.float32)
    GRAIN = np.tile(np.clip(_t, 0, 255).astype(np.uint8), (6, 4))   # shared read-only across forked workers
    del _t, _g
    G_PX = FOCAL/(CAM_D + WALL_Y); G_KZ, G_SH = 1.0, 0.0                # wall pixels per metre
    if LOOP_D is not None:                              # looped: a whole number of texture repeats per loop
        G_KZ = max(1, round(-G_PX*LOOP_D[2]/GTS))*GTS/(-G_PX*LOOP_D[2]); G_SH = LOOP_D[0]/LOOP_D[2]

if AQUA:                                                # tileable water light: thin bright ridges of a warped wave field
    CTS = 512
    _y, _x = np.mgrid[0:CTS, 0:CTS].astype(np.float32)*(2*np.pi/CTS)
    _u = _x + 0.55*np.sin(2*_y + 1.3) + 0.25*np.sin(3*_x + 5*_y); _v = _y + 0.55*np.sin(3*_x) + 0.25*np.sin(4*_x - 3*_y + 2.0)
    _f = np.sin(3*_u)*np.sin(3*_v) + 0.55*np.sin(2*_u + 3*_v + 1.0)
    CAUS = np.tile((np.exp(-(_f/0.20)**2)*255).astype(np.uint8), (6, 6))
    CAUS = cv2.GaussianBlur(CAUS, (0, 0), 4.0)

def add_caustics(F, out):
    """World-locked moving water light: two wave layers crossing each other, plus a splash of light spreading over the wall on each hit."""
    Cw = F.C + F.f*((WALL_Y - F.C[1])/F.f[1])
    P4 = Cw + np.array([[-3.5, 0, 5.0], [3.5, 0, 5.0], [3.5, 0, -7.0], [-3.5, 0, -7.0]])
    Q = np.float32(F.PJ(P4)[0]/2.0)
    def layer(span, du, dv):                            # one drifting, gently swaying copy of the pattern
        ppm = CTS/span
        u, v = ppm*P4[:, 0] + du, -ppm*P4[:, 2] + dv
        u, v = u - np.floor(u.min()/CTS)*CTS, v - np.floor(v.min()/CTS)*CTS
        Mh = cv2.getPerspectiveTransform(np.float32(np.stack([u, v], 1)), Q)
        return cv2.warpPerspective(CAUS, Mh, (HW, HH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    t = F.t
    a = layer(3.6, 62.0*t + 22.0*np.sin(1.9*t), 38.0*t)
    b = layer(2.7, -48.0*t, 27.0*t + 26.0*np.sin(1.4*t + 1.0))
    c = 0.42*(a + b) + a*b/150.0                        # where the two layers cross, the light flares and breaks up
    yy, xx = np.mgrid[0:HH, 0:HW].astype(np.float32)     # ripple the whole pattern so the lines bend like water
    c = cv2.remap(c, xx + 7.0*S*np.sin(yy/(34.0*S) + 2.6*t), yy + 7.0*S*np.sin(xx/(29.0*S) - 2.2*t),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    c *= np.clip(1.0 - np.linspace(0, 1, HH)*1.1, 0.22, 1.0)[:, None].astype(np.float32)
    ring = np.zeros((HH, HW), np.uint8); th = np.linspace(0, 2*np.pi, 64)
    for k in np.argsort(F.since)[::-1]:                  # hit splashes on the wall behind the block
        gi = F.sel[k]; d = float(F.since[k])
        if not aud[gi] or d < 0.0 or d >= 0.9: continue
        fade = (1.0 - d/0.9)**1.6
        for i, lag in enumerate((0.0, 0.12, 0.25)):
            u = d - lag
            if u < 0: continue
            r = (0.12 + 1.25*u**0.65)*(1.0 + 0.045*np.sin(7*th + 11*u + i*2.0 + gi))
            pts = np.stack([pc[gi, 0] + r*np.cos(th), np.full(64, WALL_Y), pc[gi, 2] + r*np.sin(th)], 1)
            q, z = F.PJ(pts)
            if z.min() <= 0.3: continue
            cv2.polylines(ring, [fx(q/2.0)], True, int(255*fade*(1.0 - 0.25*i)), max(1, int(round(4.0*S))), AA, SHIFT)
    ring = cv2.GaussianBlur(ring, (0, 0), max(0.8, 4.0*S)).astype(np.float32)
    c = cv2.resize(c + 1.5*ring, (W, H))
    return np.clip(out + c[..., None]*np.float32((0.04, 0.23, 0.27)), 0, 255).astype(np.uint8)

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
    elif BG_DIAG:                                       # subtle upper-left -> lower-right soft key-light ramp
        ramp = 1.0 + BG_DIAG*(0.5 - QX[None, :]/QW + 0.5 - QY[:, None]/QH)*0.5
        bgq = bgq*ramp[..., None]
    if SPILL_GAIN > 0:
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
    if not TEX_ON: return cv2.resize(np.clip(bgq, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    out = cv2.resize(np.clip(bgq*VIG, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    Cw = F.C + F.f*((WALL_Y - F.C[1])/F.f[1])           # the wall point the camera looks at
    P4 = Cw + np.array([[-3.5, 0, 5.0], [3.5, 0, 5.0], [3.5, 0, -7.0], [-3.5, 0, -7.0]])   # a wall rectangle that covers the view
    u, v = G_PX*(P4[:, 0] - G_SH*P4[:, 2]), -G_PX*G_KZ*P4[:, 2]
    u, v = u - np.floor(u.min()/GTS)*GTS, v - np.floor(v.min()/GTS)*GTS      # same texture, moved by whole repeats into the tiled image
    Mh = cv2.getPerspectiveTransform(np.float32(np.stack([u, v], 1)), np.float32(F.PJ(P4)[0]))
    g = cv2.warpPerspective(GRAIN, Mh, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = cv2.multiply(out, cv2.merge([g, g, g]), scale=1.0/128.0)
    return add_caustics(F, out) if AQUA else out

def layer_tiles(F, frame):
    """Faint tile lines, slightly lighter than the wall."""
    C, f_ = F.C, F.f
    Cw = C + f_*((WALL_Y - C[1])/f_[1])
    kk = np.arange(int(np.floor((Cw[2] - 8.5)/TILE_H)), int(np.ceil((Cw[2] + 4.5)/TILE_H)) + 1)
    xa, xb = Cw[0] - 3.2, Cw[0] + 3.2
    jj = np.arange(int(np.floor(xa/TILE_W)) - 1, int(np.ceil(xb/TILE_W)) + 1)
    KK, JJ = np.meshgrid(kk, jj, indexing='ij')
    zv = (KK*TILE_H).ravel().astype(np.float64); xv = ((JJ + TILE[2]*(KK % 2))*TILE_W).ravel() + TILE_SH*zv
    wy = np.full(len(xv), WALL_Y)
    ver = np.stack([np.stack([xv, wy, zv], 1), np.stack([xv, wy, zv + TILE_H], 1)], 1)
    zh = kk*TILE_H; hy = np.full(len(kk), WALL_Y)
    hor = np.stack([np.stack([np.full(len(kk), xa), hy, zh], 1),
                    np.stack([np.full(len(kk), xb), hy, zh], 1)], 1)
    q, _ = F.PJ(np.concatenate([ver, hor]).reshape(-1, 3))
    tm = np.zeros((H, W), np.uint8)
    if AQUA:                                             # dark grout with a lit lower lip
        cv2.polylines(tm, list(fx(q + [0.0, 2.4*S]).reshape(-1, 2, 2)), False, 26, TH2, AA, SHIFT)
        frame = cv2.add(frame, cv2.merge([tm//4, tm, tm]))
        dm = np.zeros((H, W), np.uint8)
        cv2.polylines(dm, list(fx(q).reshape(-1, 2, 2)), False, 30, max(2, TH2 + 1), AA, SHIFT)
        return cv2.subtract(frame, cv2.merge([dm, dm, dm]))
    cv2.polylines(tm, list(fx(q).reshape(-1, 2, 2)), False, TILE_LIFT, TH2, AA, SHIFT)
    return cv2.add(frame, cv2.merge([tm, tm, tm]))

def layer_watermark(F, frame, shade=None):
    """Draw the wall decorations at their fixed spots, in turn."""
    if not len(DECOR): return
    for i, (wx, wz) in enumerate(wms):
        if abs(wz - F.B[2]) > 9: continue
        k = i % WM_N; d = DECOR[k % len(DECOR)]; hw = d["hw"]; hh = hw*d["tex"].shape[0]/d["tex"].shape[1]
        wx = wx + d["side"]*(0.42*wm_width - hw)*(1 if k % 2 else -1)
        q, zq = F.PJ(np.array([[wx-hw, WALL_Y, wz+hh], [wx+hw, WALL_Y, wz+hh],
                               [wx+hw, WALL_Y, wz-hh], [wx-hw, WALL_Y, wz-hh]]))
        if (zq < 0.3).any(): continue
        x0, x1 = max(0, int(np.floor(q[:, 0].min()))), min(W, int(np.ceil(q[:, 0].max())))
        y0, y1 = max(0, int(np.floor(q[:, 1].min()))), min(H, int(np.ceil(q[:, 1].max())))
        if x1 <= x0 or y1 <= y0: continue
        Mh = cv2.getPerspectiveTransform(d["src"], (q - [x0, y0]).astype(np.float32))
        wp = cv2.warpPerspective(d["tex"], Mh, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        r, c = np.nonzero(wp[..., 3] > 0)
        if not len(r): continue
        roi = frame[y0:y1, x0:x1]
        a = wp[r, c, 3:4]*d["op"]
        sf = (shade[y0 + r, x0 + c, None].astype(np.float32)/255.0) if shade is not None and not d["lit"] else 1.0
        roi[r, c] = np.clip(roi[r, c].astype(np.float32)*(1 - a) +
                            wp[r, c, :3]*d["op"]*sf, 0, 255).astype(np.uint8)
