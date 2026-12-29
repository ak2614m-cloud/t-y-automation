"""Scene props: neon-accent monitor speakers on metallic shelves (--props), or circular turntable pedestals with oscillating music figurines (TURNTABLE_PROPS)."""
from .common import *

# ===== NEON-ACCENT MONITOR SPEAKER PROPS (used when --props is passed on standard themes) =====
PROP_COLS = [(215, 40, 190), (40, 50, 210), (215, 210, 50), (40, 170, 60)]
PROP_NEON = [
    ((255, 42, 214), (0, 232, 255)),    # Magenta -> Cyan (Option 3 signature)
    ((0, 232, 255), (108, 255, 146)),   # Cyan -> Electric Mint
    ((255, 128, 34), (255, 42, 188)),   # Amber -> Hot Pink
    ((152, 82, 255), (0, 232, 255)),    # Violet -> Cyan
]
NRM6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
SPK_H, SHELF_H = np.array([0.20, 0.145, 0.26]), np.array([0.28, 0.18, 0.024])
_SPK_CH = 0.040
_SPK_XZ = np.array([
    (-SPK_H[0] + _SPK_CH,  SPK_H[2]),
    ( SPK_H[0] - _SPK_CH,  SPK_H[2]),
    ( SPK_H[0],            SPK_H[2] - _SPK_CH),
    ( SPK_H[0],           -SPK_H[2] + _SPK_CH),
    ( SPK_H[0] - _SPK_CH, -SPK_H[2]),
    (-SPK_H[0] + _SPK_CH, -SPK_H[2]),
    (-SPK_H[0],           -SPK_H[2] + _SPK_CH),
    (-SPK_H[0],            SPK_H[2] - _SPK_CH),
], np.float64)
_SPK_E = np.roll(_SPK_XZ, -1, axis=0) - _SPK_XZ
_SPK_SN = np.column_stack([-_SPK_E[:, 1], np.zeros(len(_SPK_XZ)), _SPK_E[:, 0]])
_SPK_SN /= np.linalg.norm(_SPK_SN, axis=1, keepdims=True)
_SPK_W0, _SPK_H0, _SPK_GP = 260, 338, 28
_SPK_GW, _SPK_GH = _SPK_W0 + 2*_SPK_GP, _SPK_H0 + 2*_SPK_GP
_SPK_SRC = np.float32([[0, 0], [_SPK_W0, 0], [_SPK_W0, _SPK_H0], [0, _SPK_H0]])
_SPK_GLOW_SRC = np.float32([[0, 0], [_SPK_GW, 0], [_SPK_GW, _SPK_GH], [0, _SPK_GH]])
_SPK_BAFFLE = {}
_AUD_HIT_T = np.sort(hit_t[aud]) if len(hit_t) else np.zeros(0, np.float64)
PROP_L = []

# ===== TURNTABLE PEDESTAL PROPS (auto-enabled on pastel_glass; supports drop-in PNG sprites + built-in multi-angle figurines) =====
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROP_DIRS = [os.path.join(_REPO_ROOT, "props_assets"), os.path.join(_REPO_ROOT, "assets", "props")]
SHELF_R = 0.26
_BRACKET_DROP = 0.32
_ELBOW_R = 0.09
_FIG_H = {"robot": 0.54, "gramophone": 0.48}
_YAW_ANGLES = np.linspace(-22.0, 22.0, 13)
_SPRITE_CACHE = {}
_CUSTOM_PNG = {}

def _find_custom_png(kind):
    names = ("robot_mascot.png", "robot.png") if kind == "robot" else ("gramophone.png",)
    for d in _PROP_DIRS:
        for nm in names:
            p = os.path.join(d, nm)
            if os.path.isfile(p): return p
    return None

def _shade(im, K, draw, top, bot, y0, y1):
    """Fill whatever `draw` paints with a vertical gradient from colour `top` (at y0) to `bot` (at y1); y in sprite units, K = oversize factor."""
    mask = Image.new("L", im.size, 0); draw(ImageDraw.Draw(mask))
    t = np.clip((np.arange(im.size[1], dtype=np.float32) - y0*K)/max(1.0, (y1 - y0)*K), 0, 1)[:, None, None]
    g = (np.float32(top)*(1 - t) + np.float32(bot)*t).astype(np.uint8)
    im.paste(Image.fromarray(np.broadcast_to(g, (im.size[1], im.size[0], 3)).copy()), (0, 0), mask)

def _hgrad_rgba(size, mask_l, col_l, col_r, boost=0.0, alpha_scale=1.0):
    """Paint a grayscale PIL mask with a horizontal RGB gradient col_l -> col_r (optionally lifted toward white)."""
    w, h = size
    tx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    rgb = np.float32(col_l)*(1.0 - tx) + np.float32(col_r)*tx
    if boost > 0.0:
        rgb = rgb*(1.0 - boost) + 255.0*boost
    rgb_u8 = np.broadcast_to(np.clip(rgb, 0, 255).astype(np.uint8), (h, w, 3))
    a = np.clip(np.asarray(mask_l, dtype=np.float32)*alpha_scale, 0, 255).astype(np.uint8)
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = rgb_u8
    out[..., 3] = a
    return Image.fromarray(out)

def _chamfer_pts(x0, y0, x1, y1, ch, K=1):
    pts = [(x0 + ch, y0), (x1 - ch, y0), (x1, y0 + ch), (x1, y1 - ch),
           (x1 - ch, y1), (x0 + ch, y1), (x0, y1 - ch), (x0, y0 + ch)]
    return [(x*K, y*K) for x, y in pts]

def _make_speaker_baffle(col_l, col_r):
    """3x supersampled Neon-Accent Monitor front baffle (RGBA base + padded RGB additive neon bloom)."""
    K, W0, H0, GP = 3, _SPK_W0, _SPK_H0, _SPK_GP
    im = Image.new("RGBA", (W0*K, H0*K), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    B = lambda *v: tuple(int(round(x*K)) for x in v)
    shade = lambda draw, top, bot, y0, y1: _shade(im, K, draw, top, bot, y0, y1)
    ch_out = W0*(_SPK_CH/(2.0*SPK_H[0]))                # exact match to 3D cabinet corner chamfer (26 units)

    # 1) Matte obsidian beveled outer face + recessed textured baffle
    outer_pts = _chamfer_pts(0, 0, W0, H0, ch_out, K)
    shade(lambda m: m.polygon(outer_pts, fill=255), (56, 60, 68), (20, 22, 28), 0, H0)
    inner_pts = _chamfer_pts(11, 11, W0 - 11, H0 - 11, ch_out - 5, K)
    shade(lambda m: m.polygon(inner_pts, fill=255), (36, 38, 44), (20, 22, 27), 11, H0 - 11)
    # Fine deterministic micro-texture on the charcoal baffle
    rng_b = np.random.default_rng(42)
    b_mask = Image.new("L", im.size, 0); ImageDraw.Draw(b_mask).polygon(inner_pts, fill=255)
    bm_arr = np.asarray(b_mask) > 0
    arr = np.asarray(im).copy()
    grain = rng_b.integers(-4, 5, size=(H0*K, W0*K, 1), dtype=np.int16)
    arr[bm_arr, :3] = np.clip(arr[bm_arr, :3].astype(np.int16) + grain[bm_arr], 0, 255).astype(np.uint8)
    im = Image.fromarray(arr); d = ImageDraw.Draw(im)
    # Subtle top-left bevel highlight on the cabinet perimeter
    d.line(outer_pts[:3] + [outer_pts[-1], outer_pts[0]], fill=(96, 102, 114, 140), width=max(2, K), joint="curve")

    # 2) Corner hex screws inside the neon frame
    for sx, sy in ((32, 32), (W0 - 32, 32), (32, H0 - 32), (W0 - 32, H0 - 32)):
        d.ellipse(B(sx - 6.5, sy - 6.5, sx + 6.5, sy + 6.5), fill=(12, 14, 18, 255))
        shade(lambda m, x=sx, y=sy: m.ellipse(B(x - 5.2, y - 5.2, x + 5.2, y + 5.2), fill=255), (72, 76, 86), (30, 32, 38), sy - 5, sy + 5)
        d.ellipse(B(sx - 2.3, sy - 2.3, sx + 2.3, sy + 2.3), fill=(10, 11, 14, 255))
        d.ellipse(B(sx - 3.6, sy - 3.8, sx - 1.4, sy - 1.8), fill=(138, 144, 158, 180))

    # 3) Upper dome tweeter (centered at x=130, y=76)
    cx, cy_tw = W0*0.5, 76.0
    d.ellipse(B(cx - 41, cy_tw - 41, cx + 41, cy_tw + 41), fill=(12, 13, 17, 255))
    shade(lambda m: m.ellipse(B(cx - 39, cy_tw - 39, cx + 39, cy_tw + 39), fill=255), (56, 60, 68), (22, 24, 30), cy_tw - 39, cy_tw + 39)
    # 4 tiny tweeter mounting screws
    for a_deg in (45, 135, 225, 315):
        ar = np.radians(a_deg)
        tx, ty = cx + 34.5*np.cos(ar), cy_tw + 34.5*np.sin(ar)
        d.ellipse(B(tx - 2.4, ty - 2.4, tx + 2.4, ty + 2.4), fill=(12, 14, 18, 255))
        d.ellipse(B(tx - 1.5, ty - 1.5, tx + 1.5, ty + 1.5), fill=(76, 80, 92, 255))
    # Dark inner waveguide + subtle radial channels
    shade(lambda m: m.ellipse(B(cx - 28, cy_tw - 28, cx + 28, cy_tw + 28), fill=255), (26, 28, 34), (48, 52, 60), cy_tw - 28, cy_tw + 28)
    for a_deg in range(0, 360, 60):
        ar = np.radians(a_deg + 15)
        d.line([B(cx + 18*np.cos(ar), cy_tw + 18*np.sin(ar))[:2], B(cx + 27*np.cos(ar), cy_tw + 27*np.sin(ar))[:2]],
               fill=(16, 18, 22, 210), width=3*K)
    # Glossy silk tweeter dome
    d.ellipse(B(cx - 17.5, cy_tw - 17.5, cx + 17.5, cy_tw + 17.5), fill=(14, 15, 19, 255))
    shade(lambda m: m.ellipse(B(cx - 16, cy_tw - 16, cx + 16, cy_tw + 16), fill=255), (68, 72, 82), (16, 18, 24), cy_tw - 16, cy_tw + 16)
    hi_tw = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(hi_tw).ellipse(B(cx - 10, cy_tw - 11, cx + 1, cy_tw - 2), fill=(210, 218, 232, 130))
    im.alpha_composite(hi_tw.filter(ImageFilter.GaussianBlur(2.2*K)))
    d = ImageDraw.Draw(im)

    # 4) Lower woofer assembly (centered at x=130, y=202)
    cy_wf = 202.0
    d.ellipse(B(cx - 65, cy_wf - 65, cx + 65, cy_wf + 65), fill=(12, 13, 17, 255))
    # Outer rubber roll surround
    shade(lambda m: m.ellipse(B(cx - 60, cy_wf - 60, cx + 60, cy_wf + 60), fill=255), (62, 66, 74), (20, 22, 28), cy_wf - 60, cy_wf + 60)
    shade(lambda m: m.ellipse(B(cx - 56, cy_wf - 56, cx + 56, cy_wf + 56), fill=255), (28, 30, 36), (52, 56, 64), cy_wf - 56, cy_wf + 56)
    # Recessed dark ribbed acoustic cone
    shade(lambda m: m.ellipse(B(cx - 50, cy_wf - 50, cx + 50, cy_wf + 50), fill=255), (42, 44, 52), (22, 24, 30), cy_wf - 50, cy_wf + 50)
    for r_rib in range(25, 49, 4):
        d.ellipse(B(cx - r_rib, cy_wf - r_rib, cx + r_rib, cy_wf + r_rib), outline=(18, 20, 25, 165), width=max(1, K))
        d.arc(B(cx - r_rib, cy_wf - r_rib, cx + r_rib, cy_wf + r_rib), 205, 315, fill=(76, 80, 92, 110), width=max(1, K))
    # Central dust cap dome with soft specular sheen
    d.ellipse(B(cx - 22.5, cy_wf - 22.5, cx + 22.5, cy_wf + 22.5), fill=(12, 13, 17, 255))
    shade(lambda m: m.ellipse(B(cx - 21, cy_wf - 21, cx + 21, cy_wf + 21), fill=255), (70, 74, 84), (18, 20, 26), cy_wf - 21, cy_wf + 21)
    hi_wf = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(hi_wf).ellipse(B(cx - 13, cy_wf - 14, cx + 2, cy_wf - 2), fill=(215, 224, 238, 120))
    im.alpha_composite(hi_wf.filter(ImageFilter.GaussianBlur(3.0*K)))
    d = ImageDraw.Draw(im)
    # 4 tiny woofer bezel screws
    for a_deg in (45, 135, 225, 315):
        ar = np.radians(a_deg)
        wx, wy = cx + 65.5*np.cos(ar), cy_wf + 65.5*np.sin(ar)
        d.ellipse(B(wx - 2.3, wy - 2.3, wx + 2.3, wy + 2.3), fill=(10, 12, 16, 255))
        d.ellipse(B(wx - 1.4, wy - 1.4, wx + 1.4, wy + 1.4), fill=(76, 82, 94, 255))

    # 5) Bottom horizontal bass-reflex port slot
    d.rounded_rectangle(B(72, 293, 188, 311), 9*K, fill=(8, 9, 12, 255), outline=(44, 48, 56, 255), width=2*K)
    d.rounded_rectangle(B(75, 296, 185, 308), 6*K, fill=(4, 5, 8, 255))

    # 6) Neon elements mask (shared for crisp baked tube cores AND padded additive glow bloom)
    def _draw_neon_masks(canvas_sz, ox, oy):
        m_main = Image.new("L", canvas_sz, 0); dm = ImageDraw.Draw(m_main)
        m_core = Image.new("L", canvas_sz, 0); dc = ImageDraw.Draw(m_core)
        m_eq   = Image.new("L", canvas_sz, 0); de = ImageDraw.Draw(m_eq)
        Bp = lambda *v: tuple(int(round((x + (ox if i % 2 == 0 else oy))*K)) for i, x in enumerate(v))
        # Outer chamfered neon frame
        fr = _chamfer_pts(14 + ox, 14 + oy, W0 - 14 + ox, H0 - 14 + oy, ch_out - 6, K)
        fr_loop = fr + [fr[0], fr[1]]
        dm.line(fr_loop, fill=255, width=int(round(4.2*K)), joint="curve")
        dc.line(fr_loop, fill=255, width=int(round(1.8*K)), joint="curve")
        # Tweeter neon ring
        dm.ellipse(Bp(cx - 29.5, cy_tw - 29.5, cx + 29.5, cy_tw + 29.5), outline=255, width=int(round(3.4*K)))
        dc.ellipse(Bp(cx - 29.5, cy_tw - 29.5, cx + 29.5, cy_tw + 29.5), outline=255, width=int(round(1.5*K)))
        # Main woofer neon ring
        dm.ellipse(Bp(cx - 63, cy_wf - 63, cx + 63, cy_wf + 63), outline=255, width=int(round(4.2*K)))
        dc.ellipse(Bp(cx - 63, cy_wf - 63, cx + 63, cy_wf + 63), outline=255, width=int(round(1.8*K)))
        # Concentric 4-quadrant equalizer halo arcs around the woofer (Option 3 signature detail)
        for r_eq, wd_eq in ((70.5, 1.8), (75.5, 1.5), (80.5, 1.3)):
            for a0, a1 in ((10, 80), (100, 170), (190, 260), (280, 350)):
                de.arc(Bp(cx - r_eq, cy_wf - r_eq, cx + r_eq, cy_wf + r_eq), a0, a1, fill=235, width=max(1, int(round(wd_eq*K))))
                for a_end in (a0, a1):
                    ar = np.radians(a_end)
                    ex, ey = cx + r_eq*np.cos(ar), cy_wf + r_eq*np.sin(ar)
                    de.ellipse(Bp(ex - 1.5, ey - 1.5, ex + 1.5, ey + 1.5), fill=255)
        # Backlit bass-port bottom glow lip
        dm.rounded_rectangle(Bp(78, 304.5, 182, 309.5), 2.5*K, fill=245)
        dc.rounded_rectangle(Bp(82, 306.0, 178, 308.6), 1.3*K, fill=240)
        return m_main, m_core, m_eq

    m_main, m_core, m_eq = _draw_neon_masks(im.size, 0, 0)
    # Composite subtle baked glow + vibrant gradient tube + white-hot core onto the base baffle
    im.alpha_composite(_hgrad_rgba(im.size, m_main.filter(ImageFilter.GaussianBlur(6.0*K)), col_l, col_r, boost=0.05, alpha_scale=0.58))
    im.alpha_composite(_hgrad_rgba(im.size, m_eq.filter(ImageFilter.GaussianBlur(3.2*K)), col_l, col_r, boost=0.05, alpha_scale=0.45))
    im.alpha_composite(_hgrad_rgba(im.size, m_eq, col_l, col_r, boost=0.35, alpha_scale=0.92))
    im.alpha_composite(_hgrad_rgba(im.size, m_main, col_l, col_r, boost=0.18, alpha_scale=1.0))
    im.alpha_composite(_hgrad_rgba(im.size, m_core, col_l, col_r, boost=0.82, alpha_scale=0.95))
    # Clip cleanly back to the chamfered cabinet silhouette
    clip_m = Image.new("L", im.size, 0); ImageDraw.Draw(clip_m).polygon(outer_pts, fill=255)
    im.putalpha(clip_m)

    # 7) Padded additive neon bloom image (extends GP units outside the cabinet onto wall/shelf)
    gsz = (_SPK_GW*K, _SPK_GH*K)
    gm_main, gm_core, gm_eq = _draw_neon_masks(gsz, GP, GP)
    gl_im = Image.new("RGBA", gsz, (0, 0, 0, 255))
    gl_im.alpha_composite(_hgrad_rgba(gsz, gm_main.filter(ImageFilter.GaussianBlur(13.0*K)), col_l, col_r, boost=0.0, alpha_scale=0.65))
    gl_im.alpha_composite(_hgrad_rgba(gsz, gm_main.filter(ImageFilter.GaussianBlur(5.0*K)), col_l, col_r, boost=0.15, alpha_scale=0.55))
    gl_im.alpha_composite(_hgrad_rgba(gsz, gm_eq.filter(ImageFilter.GaussianBlur(4.0*K)), col_l, col_r, boost=0.10, alpha_scale=0.48))
    gl_im.alpha_composite(_hgrad_rgba(gsz, gm_core.filter(ImageFilter.GaussianBlur(2.0*K)), col_l, col_r, boost=0.65, alpha_scale=0.35))

    base_u8 = np.asarray(im.resize((W0, H0), Image.LANCZOS), dtype=np.uint8)
    glow_u8 = np.asarray(gl_im.convert("RGB").resize((_SPK_GW, _SPK_GH), Image.LANCZOS), dtype=np.uint8)
    return base_u8, glow_u8

def _init_speaker_baffles(pair_ids):
    for pid in pair_ids:
        if pid not in _SPK_BAFFLE:
            _SPK_BAFFLE[pid] = _make_speaker_baffle(*PROP_NEON[pid % len(PROP_NEON)])

def _spk_fits_screen(_c, _cs):
    """Check projected left/right bounds of the speaker + shelf across frames where it sits in view."""
    _near = np.nonzero(np.abs(fz_ - _c[2]) <= 1.6)[0]
    if not len(_near): return True
    _sample = _near[::max(1, len(_near)//5)]
    _pts = np.array([
        [_cs[0] - SHELF_H[0] - 0.04, _cs[1] - SHELF_H[1], _cs[2]],
        [_cs[0] + SHELF_H[0] + 0.04, _cs[1] - SHELF_H[1], _cs[2]],
        [_c[0] - SPK_H[0] - 0.03, _c[1] - SPK_H[1], _c[2] + SPK_H[2]],
        [_c[0] + SPK_H[0] + 0.03, _c[1] - SPK_H[1], _c[2] + SPK_H[2]],
    ], np.float64)
    for _fi in _sample:
        _r, _u = cam_axes(fwd[_fi], roll[_fi])
        _pq, _pzq = proj(_pts, cam[_fi], fwd[_fi], _r, _u)
        if (_pzq <= 0.6).any(): return False
        if float(_pq[:, 0].min()) < 16.0 or float(_pq[:, 0].max()) > W - 16.0: return False
    return True

def _make_robot_sprite(yaw_deg):
    """Mini musical robot mascot: matte white body, teal chest plate, coral headphones, dark visor with glowing eyes (uint8 RGBA).
    Drawn 3x too large and scaled down, so every edge is smooth; parts are shaded top to bottom instead of flat."""
    K, W0, H0 = 3, 320, 380
    im = Image.new("RGBA", (W0*K, H0*K), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    B = lambda *v: tuple(int(round(x*K)) for x in v)
    shade = lambda draw, top, bot, y0, y1: _shade(im, K, draw, top, bot, y0, y1)
    rr = lambda box, r: (lambda m: m.rounded_rectangle(B(*box), r*K, fill=255))
    el = lambda box: (lambda m: m.ellipse(B(*box), fill=255))
    def soft(draw, blur):                                # a blurred translucent layer (shadow, sheen, glow)
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0)); draw(ImageDraw.Draw(lay)); im.alpha_composite(lay.filter(ImageFilter.GaussianBlur(blur*K)))
    WH_HI, WH_LO = (250, 251, 253), (196, 205, 216)
    TEAL_HI, TEAL_LO = (146, 214, 208), (84, 152, 150)
    CORAL_HI, CORAL_LO = (250, 142, 116), (204, 88, 70)
    px = float(np.sin(np.radians(yaw_deg)))               # parallax offset as the turntable sways left-centre-right
    cx = 160.0
    soft(lambda l: l.ellipse(B(94, 336, 226, 368), fill=(14, 18, 24, 130)), 5)       # contact shadow
    # legs and rounded feet with teal soles
    for side in (-1, 1):
        lx = cx + side*28 + px*4
        shade(rr((lx - 17, 292, lx + 17, 344), 12), (228, 233, 239), (176, 186, 198), 292, 344)
        shade(rr((lx - 21, 324, lx + 21, 353), 13), WH_HI, WH_LO, 324, 353)
        shade(rr((lx - 19, 340, lx + 19, 353), 8), TEAL_HI, TEAL_LO, 340, 353)
    # arms behind the torso edge: shoulder joint, forearm, coral hand
    tx = cx + px*5
    for side in (-1, 1):
        ax = tx + side*62 - px*6
        shade(rr((ax - 15, 212, ax + 15, 276), 14), (238, 242, 246), (184, 193, 205), 212, 276)
        shade(el((ax - 12, 208, ax + 12, 232)), TEAL_HI, TEAL_LO, 208, 232)
        shade(el((ax - 15, 258, ax + 15, 288)), CORAL_HI, CORAL_LO, 258, 288)
        d.ellipse(B(ax - 8, 262, ax - 1, 269), fill=(255, 214, 200, 230))
    # torso with a teal chest plate, brass dial and two coral buttons
    shade(rr((tx - 54, 204, tx + 54, 304), 30), WH_HI, WH_LO, 204, 304)
    soft(lambda l: l.rounded_rectangle(B(tx - 46, 210, tx + 6, 262), 22*K, fill=(255, 255, 255, 120)), 6)
    cpx = tx + px*5
    shade(rr((cpx - 43, 223, cpx + 43, 285), 18), (70, 132, 132), (60, 116, 118), 223, 285)             # darker rim of the plate
    shade(rr((cpx - 40, 226, cpx + 40, 282), 15), TEAL_HI, TEAL_LO, 226, 282)
    dx = tx + px*8
    shade(el((dx - 12, 243, dx + 12, 267)), (246, 214, 132), (166, 126, 52), 243, 267)
    shade(el((dx - 7, 248, dx + 7, 262)), (255, 244, 204), (232, 204, 136), 248, 262)
    d.line([B(dx, 255)[:2], B(dx + 4, 250)[:2]], fill=(140, 100, 40, 255), width=2*K)                  # dial pointer
    for bxx in (dx - 22, dx + 22):
        shade(el((bxx - 5, 250, bxx + 5, 260)), CORAL_HI, CORAL_LO, 250, 260); d.ellipse(B(bxx - 3, 251, bxx, 254), fill=(255, 226, 214, 255))
    for k, hgt in enumerate((5, 9, 6, 11, 7)):            # tiny level meter under the dial
        d.rounded_rectangle(B(dx - 14 + k*6, 278 - hgt, dx - 10 + k*6, 278), K, fill=(236, 252, 250, 235))
    shade(rr((cx - 25 + px*4, 191, cx + 25 + px*4, 213), 8), TEAL_HI, TEAL_LO, 191, 213)                # neck ring
    # headphones: far cup behind the head, band over the top, near cup drawn last
    hx = cx + px*8
    far_side = -1 if px >= 0 else 1
    def _earcup(side, behind):
        ex = hx + side*78 - (px*10 if behind else -px*4)
        shade(rr((ex - 19, 100, ex + 19, 168), 17), (74, 80, 90), (40, 44, 52), 100, 168)
        hi, lo = ((214, 100, 82), (168, 68, 56)) if behind else (CORAL_HI, CORAL_LO)
        shade(rr((ex - 16 + side*5, 107, ex + 16 + side*5, 161), 14), hi, lo, 107, 161)
        if not behind:
            shade(el((ex - 8 + side*7, 122, ex + 8 + side*7, 146)), (255, 238, 208), (226, 196, 150), 122, 146)
            d.line([B(ex - 6 + side*6, 113)[:2], B(ex - 6 + side*6, 127)[:2]], fill=(255, 216, 202, 230), width=3*K)
    _earcup(far_side, True)
    d.arc(B(hx - 83, 32, hx + 83, 202), 192, 348, fill=CORAL_LO + (255,), width=18*K)
    d.arc(B(hx - 81, 34, hx + 81, 200), 192, 348, fill=CORAL_HI + (255,), width=13*K)
    d.arc(B(hx - 79, 37, hx + 79, 197), 205, 300, fill=(255, 198, 180, 210), width=4*K)
    # helmet head: shaded white, soft sheen upper left, shadow crescent on the right
    shade(rr((hx - 74, 62, hx + 74, 196), 58), WH_HI, WH_LO, 62, 196)
    soft(lambda l: l.ellipse(B(hx - 58, 70, hx + 16, 122), fill=(255, 255, 255, 190)), 7)
    soft(lambda l: l.arc(B(hx - 70, 66, hx + 70, 192), 310, 95, fill=(150, 162, 178, 80), width=8*K), 4)
    # visor: dark glass with a teal rim, glowing cyan eyes and smile, a diagonal reflection
    vx = hx + px*20
    shade(rr((vx - 52, 94, vx + 52, 168), 30), TEAL_LO, (60, 116, 118), 94, 168)
    shade(rr((vx - 49, 97, vx + 49, 165), 27), (48, 62, 74), (18, 24, 30), 97, 165)
    eyes = [vx + side*20 + px*3 for side in (-1, 1)]
    soft(lambda l: [l.ellipse(B(ex - 13, 113, ex + 13, 141), fill=(80, 230, 250, 150)) for ex in eyes], 5)     # eye glow
    d = ImageDraw.Draw(im)
    for ex in eyes:
        d.ellipse(B(ex - 7, 118, ex + 7, 136), fill=(124, 244, 255, 255)); d.ellipse(B(ex - 4, 120, ex + 1, 126), fill=(240, 255, 255, 255))
    d.arc(B(vx - 14 + px*3, 130, vx + 14 + px*3, 152), 20, 160, fill=(124, 244, 255, 255), width=4*K)
    d.polygon([B(vx - 38, 101)[:2], B(vx - 18, 101)[:2], B(vx - 42, 150)[:2], B(vx - 48, 140)[:2]], fill=(255, 255, 255, 58))
    d.polygon([B(vx - 10, 101)[:2], B(vx - 4, 101)[:2], B(vx - 30, 156)[:2], B(vx - 35, 153)[:2]], fill=(255, 255, 255, 40))
    _earcup(-far_side, False)
    return np.asarray(im.resize((W0, H0), Image.LANCZOS), dtype=np.uint8)

def _make_gramophone_sprite(yaw_deg):
    """Miniature gramophone: cream cabinet with brass trim, vinyl on a brass platter, curved brass neck, fluted coral-and-cream horn (uint8 RGBA).
    Drawn 3x too large and scaled down, so every edge is smooth; shapes are shaded top to bottom instead of flat."""
    K, W0, H0 = 3, 320, 380
    im = Image.new("RGBA", (W0*K, H0*K), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    B = lambda *v: tuple(int(round(x*K)) for x in v)                     # box / point in sprite units -> canvas pixels
    PT = lambda pts: [(x*K, y*K) for x, y in pts]
    shade = lambda draw, top, bot, y0, y1: _shade(im, K, draw, top, bot, y0, y1)
    px = float(np.sin(np.radians(yaw_deg)))
    cx = 160.0; bx = cx + px*4
    BR_HI, BR_MID, BR_LO, BR_DK = (244, 214, 136), (214, 174, 92), (164, 124, 52), (104, 76, 30)
    # soft contact shadow on the turntable
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).ellipse(B(82, 336, 238, 368), fill=(14, 18, 24, 130))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5*K)))
    # brass feet
    for side in (-1, 1):
        fxc = bx + side*62
        shade(lambda m: m.ellipse(B(fxc - 12, 332, fxc + 12, 354), fill=255), BR_MID, BR_DK, 332, 354)
    # cabinet: cream body, brass bands top and bottom, inset front panel with sound slots, a small knob
    shade(lambda m: m.rounded_rectangle(B(bx - 76, 270, bx + 76, 342), 10*K, fill=255), (240, 231, 210), (198, 184, 156), 270, 342)
    shade(lambda m: m.rounded_rectangle(B(bx - 80, 262, bx + 80, 284), 8*K, fill=255), BR_HI, BR_LO, 262, 284)
    shade(lambda m: m.rounded_rectangle(B(bx - 80, 328, bx + 80, 346), 7*K, fill=255), BR_MID, BR_DK, 328, 346)
    d.line(PT([(bx - 72, 266), (bx + 72, 266)]), fill=(255, 240, 190, 210), width=2*K)                 # light catching the top band
    d.rounded_rectangle(B(bx - 62, 291, bx + 22, 321), 6*K, fill=(226, 214, 190, 255), outline=BR_LO + (255,), width=2*K)
    for k in range(6):
        d.rounded_rectangle(B(bx - 54 + k*12, 297, bx - 49 + k*12, 315), 2*K, fill=(120, 104, 80, 255))
    d.ellipse(B(bx + 36, 296, bx + 56, 316), fill=BR_LO + (255,)); d.ellipse(B(bx + 38, 297, bx + 53, 312), fill=BR_MID + (255,))
    d.ellipse(B(bx + 41, 299, bx + 47, 305), fill=(255, 244, 204, 255))
    # crank with a wooden grip
    crx = bx + 78
    d.line(PT([(crx, 306), (crx + 18, 306), (crx + 23, 290)]), fill=BR_DK + (255,), width=8*K, joint="curve")
    d.line(PT([(crx, 306), (crx + 18, 306), (crx + 23, 290)]), fill=BR_MID + (255,), width=5*K, joint="curve")
    d.ellipse(B(crx + 16, 277, crx + 32, 293), fill=(122, 70, 48, 255)); d.ellipse(B(crx + 19, 279, crx + 25, 285), fill=(206, 150, 120, 255))
    # brass platter, vinyl with grooves, two light sheens, coral label
    shade(lambda m: m.ellipse(B(bx - 67, 231, bx + 67, 281), fill=255), BR_HI, BR_LO, 231, 281)
    d.ellipse(B(bx - 61, 234, bx + 61, 276), fill=(22, 24, 30, 255))
    for r in (54, 47, 40, 33, 26):
        d.ellipse(B(bx - r, 255 - r*0.34, bx + r, 255 + r*0.34), outline=(56, 58, 68, 255), width=K)
    for a0 in (196, 16):
        d.pieslice(B(bx - 61, 234, bx + 61, 276), a0, a0 + 26, fill=(120, 124, 138, 110))
    d.ellipse(B(bx - 19, 248.5, bx + 19, 261.5), fill=(246, 230, 204, 255)); d.ellipse(B(bx - 15, 250, bx + 15, 260), fill=(232, 130, 108, 255))
    d.ellipse(B(bx - 3, 253, bx + 3, 257), fill=BR_HI + (255,))
    # tonearm: pivot at the back right, needle head resting on the record
    arm = PT([(bx + 50, 240), (bx + 30, 244), (bx + 14, 251)])
    d.line(arm, fill=BR_DK + (255,), width=6*K, joint="curve"); d.line(arm, fill=BR_HI + (255,), width=3*K, joint="curve")
    d.ellipse(B(bx + 43, 233, bx + 57, 247), fill=BR_LO + (255,)); d.ellipse(B(bx + 46, 235, bx + 52, 241), fill=(255, 244, 204, 255))
    d.rounded_rectangle(B(bx + 6, 247, bx + 20, 256), 2*K, fill=(70, 60, 50, 255))
    # curved brass neck: a smooth curve from the cabinet up into the horn
    tx = cx - 34 + px*12; hx = cx + 26 + px*20; hy = 112
    u = np.linspace(0, 1, 40)[:, None]
    c0, c1, c2, c3 = (np.array(v, float) for v in ((tx, 266), (tx - 40, 206), (tx - 16, 128), (hx - 4, hy + 14)))
    neck = PT((1 - u)**3*c0 + 3*(1 - u)**2*u*c1 + 3*(1 - u)*u**2*c2 + u**3*c3)
    d.rounded_rectangle(B(tx - 18, 252, tx + 18, 272), 6*K, fill=BR_DK + (255,))
    for col, wd, off in ((BR_DK, 26, 0), (BR_LO, 20, 0), (BR_MID, 13, -2), (BR_HI, 5, -5)):
        d.line([(x + off*K, y + off*K*0.4) for x, y in neck], fill=col + (255,), width=wd*K, joint="curve")
    d.rounded_rectangle(B(tx - 15, 255, tx + 15, 268), 5*K, fill=BR_MID + (255,))
    # horn: shaded coral cone, then the open mouth with alternating cream and coral flutes, darkening into the throat
    mx, my = hx + 24, hy - 2; rx, ry = 48 + 8*px, 64                    # the mouth opens wider as it turns toward the viewer
    cone = PT([(tx + 0, 140), (mx - rx*0.55, my - ry*0.92), (mx + rx*0.3, my - ry*0.93), (mx + rx*0.3, my + ry*0.92), (mx - rx*0.2, my + ry*0.96), (tx + 18, 150)])
    shade(lambda m: m.polygon(cone, fill=255), (244, 162, 140), (188, 92, 80), my - ry, my + ry)
    for k in range(12):
        d.pieslice(B(mx - rx, my - ry, mx + rx, my + ry), k*30 - 15, k*30 + 15, fill=((247, 232, 208, 255), (236, 146, 124, 255))[k % 2])
    for f, al in ((0.86, 34), (0.72, 44), (0.58, 58), (0.46, 80)):   # rings of shadow: depth toward the throat
        ring = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(ring).ellipse(B(mx - rx*f - 3, my - ry*f + 2, mx + rx*f - 3, my + ry*f + 2), fill=(96, 40, 34, al))
        im.alpha_composite(ring)
    d = ImageDraw.Draw(im)
    d.ellipse(B(mx - rx*0.30 - 4, my - ry*0.30 + 3, mx + rx*0.30 - 4, my + ry*0.30 + 3), fill=(58, 26, 24, 255))
    d.ellipse(B(mx - rx, my - ry, mx + rx, my + ry), outline=BR_LO + (255,), width=6*K)
    d.ellipse(B(mx - rx, my - ry, mx + rx, my + ry), outline=BR_HI + (255,), width=3*K)
    d.arc(B(mx - rx + 7, my - ry + 7, mx + rx - 7, my + ry - 7), 195, 290, fill=(255, 250, 236, 200), width=4*K)
    return np.asarray(im.resize((W0, H0), Image.LANCZOS), dtype=np.uint8)

def _init_turntable_sprites():
    for kind in ("robot", "gramophone"):
        p = _find_custom_png(kind)
        if p is not None:
            raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if raw is not None:
                if raw.dtype == np.uint16: raw = (raw >> 8).astype(np.uint8)
                if raw.ndim == 2: raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
                elif raw.shape[2] == 3: raw = cv2.cvtColor(raw, cv2.COLOR_BGR2BGRA)
                _CUSTOM_PNG[kind] = raw[..., [2, 1, 0, 3]].copy()
                continue
        fn = _make_robot_sprite if kind == "robot" else _make_gramophone_sprite
        _SPRITE_CACHE[kind] = [fn(float(a)) for a in _YAW_ANGLES]

def _prop_fits_screen(_px, _py, _pz, _fh):
    """Check projected left/right bounds across frames where the prop sits in view so it is never cut off at the side edge."""
    _near = np.nonzero(np.abs(fz_ - _pz) <= 1.6)[0]
    if not len(_near): return True
    _sample = _near[::max(1, len(_near)//5)]
    _pts = np.array([
        [_px - SHELF_R - 0.05, _py, _pz],
        [_px + SHELF_R + 0.05, _py, _pz],
        [_px - 0.22, _py, _pz + _fh],
        [_px + 0.22, _py, _pz + _fh],
    ], np.float64)
    for _fi in _sample:
        _r, _u = cam_axes(fwd[_fi], roll[_fi])
        _pq, _pzq = proj(_pts, cam[_fi], fwd[_fi], _r, _u)
        if (_pzq <= 0.6).any(): return False
        if float(_pq[:, 0].min()) < 18.0 or float(_pq[:, 0].max()) > W - 18.0: return False
    return True

if TURNTABLE_PROPS:
    _init_turntable_sprites()
    _ob_list = [b[0][:, [0, 2]] for b in BALLS] + [pc[:, [0, 2]]] + [r["pts"][:, [0, 2]] for r in rails]
    _ob = np.vstack(_ob_list)
    _z_top = float(CTR[:, 2].max()) - 2.0
    _z_bot = float(CTR[:, 2].min()) + 1.2
    _placed = []
    if _z_top > _z_bot:
        _z_step = max(4.4, (_z_top - _z_bot)/max(2.0, min(6.0, round((_z_top - _z_bot)/5.0))))
        _zs = list(np.arange(_z_top, _z_bot - 0.1, -_z_step))
        _dx_cands = (1.16, 1.26, 1.36, 1.46) if TWO else (0.86, 0.98, 1.10, 1.22)
        _clr_cands = (0.72, 0.58) if TWO else (0.74, 0.58)
        for _j, _zt in enumerate(_zs):
            _kind = "robot" if _j % 2 == 0 else "gramophone"
            _side = 1.0 if _kind == "robot" else -1.0
            _k = int(np.argmin(np.abs(CTR[:, 2] - _zt)))
            _cx0, _cz0 = float(fx_[_k]), float(CTR[_k, 2])
            _dz_cands = (0.45, 0.80, 0.10, -0.35) if _side > 0 else (-0.45, -0.80, -0.10, 0.35)
            _py = WALL_Y - SHELF_R - 0.06
            _fh = _FIG_H[_kind]
            _found = None
            for _min_clr in _clr_cands:
                for _dz in _dz_cands:
                    _pz = _cz0 + _dz
                    # In dual-ball mode, require props to stay strictly outside both lanes' horizontal envelope
                    _band = _ob[np.abs(_ob[:, 1] - _pz) <= 1.5]
                    _outer_x = float(np.abs(_band[:, 0]).max()) if (TWO and len(_band)) else 0.0
                    for _dx in _dx_cands:
                        _px = _cx0 + _side*_dx
                        if TWO and abs(_px) < _outer_x + SHELF_R + 0.16: continue
                        if np.hypot(_ob[:, 0] - _px, _ob[:, 1] - _pz).min() < _min_clr: continue
                        if any(np.hypot(_px - qx, _pz - qz) < 1.8 for qx, qz in _placed): continue
                        if not _prop_fits_screen(_px, _py, _pz, _fh): continue
                        _found = (_px, _pz); break
                    if _found: break
                if _found: break
            if _found is None: continue
            _px, _pz = _found; _placed.append((_px, _pz))
            _c = np.array([_px, _py, _pz], np.float64)
            _ring_w = np.vstack([
                _c + np.array([0.0, 0.0, -0.05]) + SHELF_R*(np.cos(ang)[:, None]*np.array([1, 0, 0]) + np.sin(ang)[:, None]*np.array([0, 1, 0])),
                _c + np.array([0.0, 0.0, 0.03]) + SHELF_R*(np.cos(ang)[:, None]*np.array([1, 0, 0]) + np.sin(ang)[:, None]*np.array([0, 1, 0])),
                np.array([[_c[0] - 0.14, _c[1], _c[2] + 0.04], [_c[0] + 0.14, _c[1], _c[2] + 0.04],
                          [_c[0] - 0.13, _c[1], _c[2] + _fh], [_c[0] + 0.13, _c[1], _c[2] + _fh]]),
            ])
            _t_arc = np.linspace(0.0, np.pi/2, 7)
            _arm = np.vstack([
                [[_c[0], WALL_Y, _c[2] - _BRACKET_DROP]],
                np.stack([np.full(7, _c[0]), _c[1] + _ELBOW_R*(1.0 - np.sin(_t_arc)), _c[2] - _BRACKET_DROP + _ELBOW_R*(1.0 - np.cos(_t_arc))], 1),
                [[_c[0], _c[1], _c[2] - 0.04]],
            ])
            PROP_L.append(dict(kind="turntable", fig=_kind, c=_c, arm=_arm, arm_w=to_wall(_arm),
                               flange=np.array([_c[0], WALL_Y, _c[2] - _BRACKET_DROP]),
                               phase=_j*1.7, wall=to_wall(_ring_w)))
    if LOOP_D is not None:
        PROP_L += [dict(p, c=p["c"] + s*LOOP_D, arm=p["arm"] + s*LOOP_D, arm_w=p["arm_w"] + s*LOOP_D,
                        flange=p["flange"] + s*LOOP_D, wall=p["wall"] + s*LOOP_D)
                   for s in (-1, 1) for p in list(PROP_L)]
elif PROPS:
    _ob = np.vstack([b[0][:, [0, 2]] for b in BALLS] + [pc[:, [0, 2]]] + [r["pts"][:, [0, 2]] for r in rails])
    for _j, _ts in enumerate(np.r_[0.0, sec_t]):
        _k = min(N_FRAMES - 1, int((_ts + 1.0)*FPS))
        _p0 = CTR[_k]; _cx0 = float(fx_[_k])
        _picked = None
        for _dx in (1.12, -1.12, 1.28, -1.28, 1.48, -1.48, 1.75, -1.75, 2.0, -2.0):
            _c = np.array([_cx0 + _dx, WALL_Y - SPK_H[1] - 0.035, _p0[2]], np.float64)
            if np.hypot(_ob[:, 0] - _c[0], _ob[:, 1] - _c[2]).min() <= 0.80: continue
            _cs = np.array([_c[0], WALL_Y - SHELF_H[1], _c[2] - SPK_H[2] - 0.016 - SHELF_H[2]], np.float64)
            if _picked is None: _picked = (_c, _cs)
            if _spk_fits_screen(_c, _cs):
                _picked = (_c, _cs); break
        if _picked is not None:
            _c, _cs = _picked
            _bpts = np.array([[_c[0] - 0.155, WALL_Y, _cs[2] - 0.11], [_c[0] + 0.155, WALL_Y, _cs[2] - 0.11]], np.float64)
            _all = np.vstack([_c + SIGNS*SPK_H, _cs + SIGNS*SHELF_H, _bpts])
            _pidx = _j % len(PROP_NEON)
            PROP_L.append(dict(kind="speaker", c=_c, cs=_cs, col=f3(*PROP_COLS[_j % len(PROP_COLS)]),
                               pair=_pidx, wall=to_wall(_all)))
    if PROP_L:
        _init_speaker_baffles({p["pair"] for p in PROP_L})
    if LOOP_D is not None:
        PROP_L += [dict(p, c=p["c"] + s*LOOP_D, cs=p["cs"] + s*LOOP_D, wall=p["wall"] + s*LOOP_D)
                   for s in (-1, 1) for p in list(PROP_L)]

def _draw_cylinder_layer(frame, F, c, r, z0, z1, c_side_hi, c_side_lo, c_top_hi, c_top_lo):
    """3D shaded circular disc layer sitting horizontally in the XY plane."""
    K = 36
    th = np.linspace(0, 2*np.pi, K, endpoint=False)
    ring_xy = np.stack([r*np.cos(th), r*np.sin(th)], 1)
    bot3 = np.column_stack([c[0] + ring_xy[:, 0], c[1] + ring_xy[:, 1], np.full(K, c[2] + z0)])
    top3 = np.column_stack([c[0] + ring_xy[:, 0], c[1] + ring_xy[:, 1], np.full(K, c[2] + z1)])
    qb, _ = F.PJ(bot3); qt, _ = F.PJ(top3)
    normals = np.column_stack([np.cos(th), np.sin(th), np.zeros(K)])
    mid = 0.5*(bot3 + top3)
    vis = np.einsum('kj,kj->k', normals, F.C - mid) > 0
    for j in np.nonzero(vis)[0]:
        j2 = (j + 1) % K
        sh = 0.45 + 0.55*max(0.0, float(normals[j] @ LIGHT))
        grad_face(frame, np.array([qt[j], qt[j2], qb[j2], qb[j]]), c_side_hi*sh, c_side_lo*sh, None, 0.14)
    if F.C[2] > c[2] + z1:
        grad_face(frame, qt, c_top_hi, c_top_lo, None, 0.10)
    else:
        grad_face(frame, qb, c_side_lo*0.65, c_side_lo*0.48, None, 0.0)

def _composite_rgba(frame, rgba, cx, by, target_h):
    sh0, sw0 = rgba.shape[:2]
    th = max(8, int(round(target_h)))
    tw = max(8, int(round(sw0*th/sh0)))
    spr = cv2.resize(rgba, (tw, th), interpolation=cv2.INTER_AREA if th < sh0 else cv2.INTER_LINEAR)
    x0 = int(round(cx - tw*0.5)); y0 = int(round(by - th*0.92))
    x1 = x0 + tw; y1 = y0 + th
    dx0 = max(0, x0); dy0 = max(0, y0); dx1 = min(W, x1); dy1 = min(H, y1)
    if dx1 <= dx0 or dy1 <= dy0: return
    sub = spr[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0].astype(np.float32)
    a = sub[..., 3:4]/255.0
    roi = frame[dy0:dy1, dx0:dx1].astype(np.float32)
    frame[dy0:dy1, dx0:dx1] = np.clip(roi*(1.0 - a) + sub[..., :3]*a, 0, 255).astype(np.uint8)

def _draw_turntable_prop(frame, F, p):
    c = p["c"]
    fq, fz = F.PJ(p["flange"][None])
    if fz[0] > 0.3:
        rr = max(2*SUB, int(FOCAL*0.048/fz[0]*SUB))
        cx_f, cy_f = int(fx(fq[0])[0]), int(fx(fq[0])[1])
        cv2.circle(frame, (cx_f, cy_f), int(rr*1.12), (68, 74, 84), -1, AA, SHIFT)
        cv2.circle(frame, (cx_f, cy_f), rr, (176, 182, 192), -1, AA, SHIFT)
        cv2.circle(frame, (cx_f - rr//4, cy_f - rr//4), max(SUB//2, rr//3), (228, 232, 240), -1, AA, SHIFT)
    aq, az = F.PJ(p["arm"])
    if az.min() > 0.3:
        bw = max(3, int(round(FOCAL*0.036/max(float(az.mean()), 0.5))))
        cv2.polylines(frame, [fx(aq)], False, (76, 82, 94), bw + 2, AA, SHIFT)
        cv2.polylines(frame, [fx(aq)], False, (166, 174, 186), bw, AA, SHIFT)
        cv2.polylines(frame, [fx(aq - np.array([1.0, 1.0])*max(1.0, bw*0.24))], False, (226, 232, 240), max(1, bw//3), AA, SHIFT)
    _draw_cylinder_layer(frame, F, c, SHELF_R*0.95, -0.048, -0.018, f3(222, 214, 198), f3(168, 158, 142), f3(236, 230, 218), f3(204, 196, 182))
    _draw_cylinder_layer(frame, F, c, SHELF_R*1.03, -0.018, 0.010, f3(224, 186, 102), f3(156, 120, 48), f3(232, 194, 110), f3(186, 148, 70))
    _draw_cylinder_layer(frame, F, c, SHELF_R*0.98, 0.010, 0.030, f3(236, 228, 214), f3(182, 174, 158), f3(242, 236, 224), f3(212, 204, 190))
    _draw_cylinder_layer(frame, F, c, SHELF_R*0.80, 0.030, 0.042, f3(214, 174, 90), f3(154, 118, 46), f3(236, 228, 212), f3(206, 194, 172))
    yaw_deg = 20.0*float(np.sin(2.0*np.pi*F.t/7.5 + p["phase"]))
    base3 = np.array([c[0], c[1], c[2] + 0.040])
    top3 = base3 + np.array([0.0, 0.0, _FIG_H[p["fig"]]])
    pq, pz = F.PJ(np.stack([base3, top3]))
    if pz.min() <= 0.3: return
    fig_px_h = float(abs(pq[0, 1] - pq[1, 1]))
    kind = p["fig"]
    if kind in _CUSTOM_PNG:
        spr = _CUSTOM_PNG[kind]
        sx = max(0.75, float(np.cos(np.radians(yaw_deg)*0.9)))
        sw = max(8, int(round(spr.shape[1]*sx)))
        spr = cv2.resize(spr, (sw, spr.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        idx = int(np.argmin(np.abs(_YAW_ANGLES - yaw_deg)))
        spr = _SPRITE_CACHE[kind][idx]
    _composite_rgba(frame, spr, float(pq[0, 0]), float(pq[0, 1]), fig_px_h)

def draw_box(frame, F, c, hf, col):
    q, _ = F.PJ(c + SIGNS*hf)
    for f in range(6):
        if NRM6[f] @ (F.C - (c + NRM6[f]*hf)) > 0:
            sh = 0.45 + 0.55*max(0.0, float(NRM6[f] @ LIGHT))
            grad_face(frame, q[FACE_IDX[f]], np.minimum(255, col*sh*1.15), col*sh*0.80, None, 0.0)

def _speaker_beat(t):
    """(woofer_pulse, neon_flare) synced to the most recent audible hit."""
    if not len(_AUD_HIT_T): return 0.0, 0.0
    idx = int(np.searchsorted(_AUD_HIT_T, t, side='right')) - 1
    if idx < 0: return 0.0, 0.0
    dt = float(t - _AUD_HIT_T[idx])
    if dt < 0.0 or dt >= 0.45: return 0.0, 0.0
    pulse = float(np.sin(2.0*np.pi*dt/0.12)*np.exp(-dt/0.09))
    flare = float(np.exp(-dt/0.14))
    return pulse, flare

def _draw_speaker_wall_spill(frame, F, c, col_l, col_r, flare):
    """Subtle colored neon light spill cast on the wall directly flanking the speaker cabinet."""
    if BG_BASE >= 145.0: return
    pts = np.array([
        [c[0] - SPK_H[0]*1.15, WALL_Y, c[2] + 0.02],
        [c[0] + SPK_H[0]*1.15, WALL_Y, c[2] + 0.02],
    ], np.float64)
    q, z = F.PJ(pts)
    if z.min() <= 0.3: return
    r_px = max(24, int(round(FOCAL*0.42/float(z.mean()))))
    x0 = max(0, int(np.floor(q[:, 0].min())) - r_px); x1 = min(W, int(np.ceil(q[:, 0].max())) + r_px)
    y0 = max(0, int(np.floor(q[:, 1].min())) - r_px); y1 = min(H, int(np.ceil(q[:, 1].max())) + r_px)
    if x1 - x0 < 16 or y1 - y0 < 16: return
    rw, rh = max(4, (x1 - x0)//4), max(4, (y1 - y0)//4)
    sp = np.zeros((rh, rw, 3), np.uint8)
    gain = (0.24 if BG_BASE < 75.0 else 0.14)*(0.72 + 0.50*flare)
    rad4 = max(2, int(round(r_px*0.46/4.0)))
    for (px, py), col in zip(q, (col_l, col_r)):
        cv2.circle(sp, (int(round((px - x0)/4.0)), int(round((py - y0)/4.0))), rad4,
                   tup(np.clip(np.float32(col)*gain, 0, 255)), -1, AA)
    sp = cv2.GaussianBlur(sp, (0, 0), max(1.5, r_px*0.24/4.0))
    sp = cv2.resize(sp, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], sp)

def _draw_speaker_brackets(frame, F, cs):
    """Twin chrome standoff brackets with wall flange discs, horizontal rods, and knurled vertical risers."""
    z_bar = cs[2] - SHELF_H[2] - 0.082
    z_top = cs[2] - SHELF_H[2] + 0.002
    for sx in (-0.155, 0.155):
        bx = cs[0] + sx
        pts = np.array([
            [bx, WALL_Y, z_bar],
            [bx, cs[1] - 0.052, z_bar],
            [bx, cs[1] - 0.012, z_bar],
            [bx, cs[1] - 0.012, z_top],
            [bx, cs[1] - 0.012, z_top - 0.022],
        ], np.float64)
        q, z = F.PJ(pts)
        if z.min() <= 0.3: continue
        # 1) Brushed chrome wall flange disc + 3 tiny mounting screws
        rr = max(2*SUB, int(FOCAL*0.044/z[0]*SUB))
        fx0, fy0 = int(fx(q[0])[0]), int(fx(q[0])[1])
        cv2.circle(frame, (fx0, fy0), int(rr*1.12), (40, 44, 52), -1, AA, SHIFT)
        cv2.circle(frame, (fx0, fy0), rr, (158, 166, 178), -1, AA, SHIFT)
        cv2.circle(frame, (fx0, fy0), int(rr*0.62), (96, 102, 114), -1, AA, SHIFT)
        cv2.circle(frame, (fx0 - rr//4, fy0 - rr//4), max(SUB//2, rr//4), (232, 238, 248), -1, AA, SHIFT)
        for a_deg in (30, 150, 270):
            ar = np.radians(a_deg)
            cv2.circle(frame, (fx0 + int(rr*0.80*np.cos(ar)), fy0 + int(rr*0.80*np.sin(ar))),
                       max(SUB//2, rr//9), (34, 38, 46), -1, AA, SHIFT)
        # 2) Horizontal chrome standoff cylinder + machined end cap
        bw = max(3, int(round(FOCAL*0.032/float(0.5*(z[0] + z[1])))))
        rod_h = q[:2]
        cv2.polylines(frame, [fx(rod_h)], False, (36, 40, 48), bw + 2, AA, SHIFT)
        cv2.polylines(frame, [fx(rod_h)], False, (140, 148, 162), bw, AA, SHIFT)
        cv2.polylines(frame, [fx(rod_h - np.array([0.0, max(1.0, bw*0.26)]))], False, (232, 238, 248), max(1, bw//3), AA, SHIFT)
        cap_r = max(SUB, int(FOCAL*0.017/z[1]*SUB))
        cx1, cy1 = int(fx(q[1])[0]), int(fx(q[1])[1])
        cv2.circle(frame, (cx1, cy1), int(cap_r*1.12), (32, 36, 44), -1, AA, SHIFT)
        cv2.circle(frame, (cx1, cy1), cap_r, (164, 172, 186), -1, AA, SHIFT)
        cv2.circle(frame, (cx1 - cap_r//4, cy1 - cap_r//4), max(SUB//2, cap_r//3), (236, 242, 250), -1, AA, SHIFT)
        # 3) Vertical riser post + slightly wider knurled collar right under shelf
        vw = max(3, int(round(FOCAL*0.028/float(0.5*(z[2] + z[3])))))
        post_v = q[2:4]
        cv2.polylines(frame, [fx(post_v)], False, (34, 38, 46), vw + 2, AA, SHIFT)
        cv2.polylines(frame, [fx(post_v)], False, (146, 154, 168), vw, AA, SHIFT)
        cv2.polylines(frame, [fx(post_v - np.array([max(1.0, vw*0.25), 0.0]))], False, (232, 238, 248), max(1, vw//3), AA, SHIFT)
        collar = q[3:5]
        cv2.polylines(frame, [fx(collar)], False, (52, 56, 66), int(round(vw*1.45)) + 2, AA, SHIFT)
        cv2.polylines(frame, [fx(collar)], False, (124, 130, 144), int(round(vw*1.40)), AA, SHIFT)
        cv2.polylines(frame, [fx(collar - np.array([max(1.0, vw*0.28), 0.0]))], False, (214, 220, 232), max(1, vw//3), AA, SHIFT)

def _draw_speaker_shelf(frame, F, c, cs, col_l, col_r, flare):
    """Dark brushed metallic floating shelf with satin-chrome front bevel, subtle neon reflection, and rubber feet."""
    q, z = F.PJ(cs + SIGNS*SHELF_H)
    if z.min() <= 0.3: return
    for f in range(6):
        if NRM6[f] @ (F.C - (cs + NRM6[f]*SHELF_H)) <= 0: continue
        if f == 4:                                      # brushed gunmetal-silver top surface
            grad_face(frame, q[FACE_IDX[f]], f3(122, 128, 140), f3(56, 60, 70), None, 0.24)
        elif f == 3:                                    # front metallic lip
            grad_face(frame, q[FACE_IDX[f]], f3(144, 150, 164), f3(48, 52, 62), None, 0.28)
        elif f == 5:                                    # dark underside
            grad_face(frame, q[FACE_IDX[f]], f3(36, 40, 48), f3(20, 22, 28), None, 0.0)
        else:                                           # brushed metal sides
            sh = 0.48 + 0.52*max(0.0, float(NRM6[f] @ LIGHT))
            grad_face(frame, q[FACE_IDX[f]], f3(106, 112, 124)*sh, f3(44, 48, 58)*sh, None, 0.14)
    # Crisp specular highlight along top-front metallic shelf edge
    cv2.line(frame, tuple(int(v) for v in fx(q[1])), tuple(int(v) for v in fx(q[5])), (218, 224, 236), max(1, int(round(1.4*S))), AA, SHIFT)
    # Soft dual-color neon reflection strip on the top face in front of the speaker
    if F.C[2] > cs[2] + SHELF_H[2]:
        z_t = cs[2] + SHELF_H[2] + 0.0015
        y0, y1 = c[1] - SPK_H[1] + 0.02, cs[1] - SHELF_H[1] + 0.015
        rg = 0.22 + 0.24*flare
        for x0, x1, col in ((c[0] - SPK_H[0]*0.95, c[0], col_l), (c[0], c[0] + SPK_H[0]*0.95, col_r)):
            pq, _ = F.PJ(np.array([[x0, y0, z_t], [x1, y0, z_t], [x1, y1, z_t], [x0, y1, z_t]], np.float64))
            lo, hi = pq.min(0), pq.max(0)
            rx0, ry0 = max(0, int(np.floor(lo[0])) - 2), max(0, int(np.floor(lo[1])) - 2)
            rx1, ry1 = min(W, int(np.ceil(hi[0])) + 2), min(H, int(np.ceil(hi[1])) + 2)
            if rx1 - rx0 > 3 and ry1 - ry0 > 3:
                m = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
                cv2.fillConvexPoly(m, fx(pq - (rx0, ry0)), 255, AA, SHIFT)
                m = cv2.GaussianBlur(m, (0, 0), max(1.0, 3.5*S)).astype(np.float32)/255.0
                roi = frame[ry0:ry1, rx0:rx1].astype(np.float32)
                frame[ry0:ry1, rx0:rx1] = np.clip(roi + (m*rg)[..., None]*f3(*col), 0, 255).astype(np.uint8)
    # Two small dark rubber isolation feet under the cabinet
    zf0, zf1 = cs[2] + SHELF_H[2], c[2] - SPK_H[2] + 0.002
    for fx_off in (-0.115, 0.115):
        fc_ft = np.array([c[0] + fx_off, c[1] - 0.055, 0.5*(zf0 + zf1)], np.float64)
        draw_box(frame, F, fc_ft, np.array([0.032, 0.032, 0.5*(zf1 - zf0)]), f3(26, 28, 34))

def _draw_speaker_cabinet(frame, F, c, col_l, col_r, flare):
    """3D chamfered matte obsidian-black speaker enclosure."""
    K = len(_SPK_XZ)
    y_f, y_b = c[1] - SPK_H[1], c[1] + SPK_H[1]
    front3 = np.column_stack([c[0] + _SPK_XZ[:, 0], np.full(K, y_f), c[2] + _SPK_XZ[:, 1]])
    back3  = np.column_stack([c[0] + _SPK_XZ[:, 0], np.full(K, y_b), c[2] + _SPK_XZ[:, 1]])
    q, z = F.PJ(np.vstack([front3, back3]))
    if z.min() <= 0.3: return
    qf, qb = q[:K], q[K:]
    c_hi, c_lo = f3(60, 64, 72), f3(20, 22, 28)
    for j in range(K):
        j2 = (j + 1) % K
        mid = 0.25*(front3[j] + front3[j2] + back3[j] + back3[j2])
        n = _SPK_SN[j]
        if float(n @ (F.C - mid)) <= 0: continue
        sh = 0.34 + 0.66*max(0.0, float(n @ LIGHT))
        s1, s2 = c_hi*sh, c_lo*sh
        # Subtle neon edge reflection on left/right side panels
        if j in (5, 6, 7): s1 = s1 + f3(*col_l)*(0.05 + 0.05*flare)
        elif j in (1, 2, 3): s1 = s1 + f3(*col_r)*(0.05 + 0.05*flare)
        gl = 0.16 if j in (0, 1, 7) else 0.06
        grad_face(frame, np.array([qf[j], qf[j2], qb[j2], qb[j]]), s1, s2, None, gl)
    # Solid dark obsidian front backing (eliminates sub-pixel seams behind warped baffle)
    cv2.fillConvexPoly(frame, fx(qf), (24, 26, 32), AA, SHIFT)

def _draw_speaker_prop(frame, F, p):
    c, cs = p["c"], p["cs"]
    pid = p.get("pair", 0)
    col_l, col_r = PROP_NEON[pid % len(PROP_NEON)]
    pulse, flare = _speaker_beat(F.t)
    # 1) Subtle wall spill behind the speaker
    _draw_speaker_wall_spill(frame, F, c, col_l, col_r, flare)
    # 2) Twin chrome wall brackets + brushed metallic floating shelf + isolation feet
    _draw_speaker_brackets(frame, F, cs)
    _draw_speaker_shelf(frame, F, c, cs, col_l, col_r, flare)
    # 3) 3D chamfered obsidian-black cabinet
    _draw_speaker_cabinet(frame, F, c, col_l, col_r, flare)
    # 4) Perspective-warped 3x supersampled Neon-Accent front baffle
    y_f = c[1] - SPK_H[1] - 0.002
    hx, hz = SPK_H[0], SPK_H[2]
    quad_f = np.array([
        [c[0] - hx, y_f, c[2] + hz],
        [c[0] + hx, y_f, c[2] + hz],
        [c[0] + hx, y_f, c[2] - hz],
        [c[0] - hx, y_f, c[2] - hz],
    ], np.float64)
    qf, zf = F.PJ(quad_f)
    if zf.min() <= 0.3: return
    base_rgba, glow_rgb = _SPK_BAFFLE[pid]
    x0 = max(0, int(np.floor(qf[:, 0].min()))); x1 = min(W, int(np.ceil(qf[:, 0].max())))
    y0 = max(0, int(np.floor(qf[:, 1].min()))); y1 = min(H, int(np.ceil(qf[:, 1].max())))
    if x1 - x0 >= 4 and y1 - y0 >= 4:
        Mh = cv2.getPerspectiveTransform(_SPK_SRC, (qf - (x0, y0)).astype(np.float32))
        wp = cv2.warpPerspective(base_rgba, Mh, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        al = wp[..., 3:4].astype(np.float32)/255.0
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = np.clip(roi*(1.0 - al) + wp[..., :3].astype(np.float32)*al, 0, 255).astype(np.uint8)
    # 5) Live beat-reactive woofer cone excursion on audible hits
    if abs(pulse) > 0.015:
        X, Z = NRM6[0], NRM6[4]
        wf_c = np.array([c[0], y_f - 0.002 - max(-0.001, 0.011*pulse), c[2] - 0.0508], np.float64)
        sc = 1.0 + 0.075*pulse
        for rad, col in ((0.080*sc, (34, 36, 44)), (0.056*sc, (26, 28, 35)),
                         (0.036*sc, (14, 15, 20)), (0.033*sc, (56, 60, 70))):
            ring = wf_c + rad*(np.cos(ang)[:, None]*X + np.sin(ang)[:, None]*Z)
            cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), col, AA, SHIFT)
        gl_c = wf_c - X*0.009*sc + Z*0.009*sc
        gl_r = gl_c + 0.009*sc*(np.cos(ang)[:, None]*X + np.sin(ang)[:, None]*Z)
        cv2.fillConvexPoly(frame, fx(F.PJ(gl_r)[0]), (168, 176, 192), AA, SHIFT)
    # 6) Padded additive neon bloom (pulses brighter on every audible beat)
    hx_g, hz_g = hx*(_SPK_GW/_SPK_W0), hz*(_SPK_GH/_SPK_H0)
    quad_g = np.array([
        [c[0] - hx_g, y_f - 0.003, c[2] + hz_g],
        [c[0] + hx_g, y_f - 0.003, c[2] + hz_g],
        [c[0] + hx_g, y_f - 0.003, c[2] - hz_g],
        [c[0] - hx_g, y_f - 0.003, c[2] - hz_g],
    ], np.float64)
    qg, zg = F.PJ(quad_g)
    if zg.min() > 0.3:
        gx0 = max(0, int(np.floor(qg[:, 0].min()))); gx1 = min(W, int(np.ceil(qg[:, 0].max())))
        gy0 = max(0, int(np.floor(qg[:, 1].min()))); gy1 = min(H, int(np.ceil(qg[:, 1].max())))
        if gx1 - gx0 >= 4 and gy1 - gy0 >= 4:
            Mg = cv2.getPerspectiveTransform(_SPK_GLOW_SRC, (qg - (gx0, gy0)).astype(np.float32))
            wg = cv2.warpPerspective(glow_rgb, Mg, (gx1 - gx0, gy1 - gy0), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            g_gain = (0.68 + 0.58*flare) if BG_BASE < 90.0 else (0.42 + 0.38*flare)
            wg_s = cv2.convertScaleAbs(wg, alpha=g_gain)
            frame[gy0:gy1, gx0:gx1] = cv2.add(frame[gy0:gy1, gx0:gx1], wg_s)

def layer_props(F, frame):
    for p in PROP_L:
        if abs(p["c"][2] - F.B[2]) > 8: continue
        if p.get("kind") == "turntable":
            _draw_turntable_prop(frame, F, p); continue
        _draw_speaker_prop(frame, F, p)
