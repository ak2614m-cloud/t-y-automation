"""Shared drawing basics: projection, static block geometry, glow colours, gradient face fill, light direction."""
from collections import OrderedDict
from .plan import *

# ===== CELL 5: Render (OpenCV, all CPU cores) + original audio -> final Instagram video =====
# V5 look: blackish studio wall with a spotlight gradient that follows the ball, coloured light
# spill from hit planks, gradient planks (gunmetal until hit) and a small dust burst on every hit.
import cv2, numpy as np, subprocess, time, os, matplotlib
import multiprocessing as mp
from PIL import Image, ImageDraw, ImageFont, ImageFilter
try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:
        def __init__(s,*a,**k): pass
        def __enter__(s): return s
        def __exit__(s,*a): pass
        def update(s,n=1): pass

OUT  = os.path.abspath(A.output)
S    = W/1080.0
BGc  = np.array([206, 210, 224], np.float32)        # only used for the marble's rim reflection now
TILE_W, TILE_H = TILE[0], TILE[1]
TILE_SH = 0.0                                       # sideways drift of the tile rows per metre of height
if LOOP_D is not None:                              # looped: the tile grid repeats exactly one loop lower
    TILE_H = -LOOP_D[2]/(2*max(1, round(-LOOP_D[2]/(2*TILE_H))))
    TILE_SH = (LOOP_D[0] - round(LOOP_D[0]/TILE_W)*TILE_W)/LOOP_D[2]
TILE_LIFT = 8                                       # how much lighter the tile lines are than the wall
SUNv = np.array(SUN); SUNv /= np.linalg.norm(SUNv)
SHIFT, SUB, AA = 4, 16, cv2.LINE_AA
HW, HH, QW, QH = W//2, H//2, W//4, H//4
TH2  = max(1, int(round(2*S)))

def fx(p, s=1.0): return np.round(np.asarray(p, np.float64)*s*SUB).astype(np.int32)
def to_wall(X): return X + ((WALL_Y - X[..., 1])/SUNv[1])[..., None]*SUNv
def onscreen(q, m=60):
    return q[:, 0].max() > -m and q[:, 0].min() < W + m and q[:, 1].max() > -m and q[:, 1].min() < H + m

# ---------- static plank geometry ----------
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
FACES = np.array([(4, 5, 7, 6), (0, 1, 3, 2), (2, 3, 7, 6), (0, 1, 5, 4), (1, 3, 7, 5), (0, 2, 6, 4)])
FACE_IDX = [np.array(f) for f in FACES]
TOP = 4
pc = np.array([p["c"] for p in planks]); pa = np.array([p["a"] for p in planks])
pb = np.array([p["b"] for p in planks]); pn = np.array([p["n"] for p in planks])
half = np.array([p["half"] for p in planks])
Rm = np.stack([pa, pb, pn], axis=2)
corners = pc[:, None, :] + np.einsum('nij,nkj->nki', Rm, SIGNS[None]*half[:, None, :])
fnorm = np.stack([pa, -pa, pb, -pb, pn, -pn], axis=1)
fcent = corners[:, FACES, :].mean(axis=2)
anch = np.array([p["anchors"] for p in planks]); feet = anch.copy(); feet[..., 1] = WALL_Y
anch_w, corn_w = to_wall(anch), to_wall(corners)
hit_t = np.array([p["t"] for p in planks]); aud = np.array([p["audible"] for p in planks])
pz = pc[:, 2]
spill_w = pc.copy(); spill_w[:, 1] = WALL_Y          # point on the wall behind each plank
NP_ = len(planks)

# ---------- V5 gradient palette (converted BGR -> RGB): (gradient start, gradient end, glow) ----------
GRAD_PALETTE = np.array([
    [(255, 195,  35), (225, 135,  25), (255, 210,  50)],   # polished gold -> amber
    [( 45, 205, 255), ( 50, 105, 230), ( 70, 215, 255)],   # electric cyan -> sapphire
    [(255, 200,  40), (235, 125,  35), (255, 215,  55)],   # warm gold -> bronze
    [(245,  75, 195), (205,  45, 135), (255,  90, 210)],   # luminous violet -> magenta
    [(255, 210,  45), (230, 145,  30), (255, 220,  60)],   # sunburst gold -> topaz
    [(110, 230,  95), ( 45, 180, 155), (130, 245, 115)],   # mint emerald -> teal
], np.float32)
import colorsys
NOTE_COLS = np.float32([colorsys.hsv_to_rgb(k/12, 0.85, 1.0) for k in range(12)])*255   # one colour per note name: every C looks the same in any octave
SRC = np.array([p.get("src", i) for i, p in enumerate(planks)])   # loop copies take the colours of the block they repeat
pal_i = SRC % len(GRAD_PALETTE)                            # same cycling order as V5
GC1, GC2, GGL = GRAD_PALETTE[pal_i, 0], GRAD_PALETTE[pal_i, 1], GRAD_PALETTE[pal_i, 2]
NOTE_BD = [None]*NP_
for _i, _p in enumerate(planks):                           # block families with their own colours override the glow
    _cols = GLOW_COLS or BLOCKS[_p["style"]].get("cols")
    if _cols: GGL[_i] = _cols[SRC[_i] % len(_cols)]
    if _p.get("midi") is not None:                         # --pitch-layout: the note decides the colour (C red, then round the colour wheel), over the theme's own
        GGL[_i] = NOTE_COLS[_p["midi"] % 12]; GC1[_i] = GGL[_i]; GC2[_i] = GGL[_i]*0.6
        NOTE_BD[_i] = (tuple(GGL[_i]*0.75 + 50), tuple(GGL[_i]*0.55 + 25))   # body gradient for families whose bodies are coloured

def f3(*v): return np.array(v, np.float32)
def tup(c): return tuple(float(v) for v in c)

_GRAD = OrderedDict()
_GRAD_BYTES = 0
_GRAD_MAX_BYTES = 8 * 1024 * 1024   # hard 8 MB LRU cap per worker (keeps RAM flat across 1080p-4K)
import threading
_GRAD_LOCK = threading.Lock()       # Windows renders with threads that share this cache: one may evict a key another just looked up
def grad_parts(rh, rw):
    """Per box size: (1 - blend, blend, gloss band shape), cached in a small byte-bounded LRU cache."""
    with _GRAD_LOCK: return _grad_parts(rh, rw)
def _grad_parts(rh, rw):
    global _GRAD_BYTES
    key = (rh, rw)
    g = _GRAD.get(key)
    if g is not None:
        _GRAD.move_to_end(key)
        return g
    ty = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None]
    tx = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :]
    blend = np.clip(ty*0.60 + tx*0.40, 0.0, 1.0)[..., None]
    g = (1.0 - blend, blend, np.exp(-((ty - 0.18)**2)/(2.0*0.12**2))*(1.0 - 0.3*tx))
    nbytes = g[0].nbytes + g[1].nbytes + g[2].nbytes
    if nbytes <= 1024 * 1024:       # skip caching oversized boxes (> 1 MB per entry)
        while _GRAD and _GRAD_BYTES + nbytes > _GRAD_MAX_BYTES:
            _, old = _GRAD.popitem(last=False)
            _GRAD_BYTES -= old[0].nbytes + old[1].nbytes + old[2].nbytes
        _GRAD[key] = g
        _GRAD_BYTES += nbytes
    return g

def grad_face(frame, pts, c1, c2, edge, gloss):
    """V5 draw_gradient_3d_face: diagonal c1->c2 blend + gloss band, clipped to the face polygon."""
    lo = pts.min(0); hi = pts.max(0)
    x0 = max(0, int(np.floor(lo[0])) - 1); x1 = min(W - 1, int(np.ceil(hi[0])) + 1)
    y0 = max(0, int(np.floor(lo[1])) - 1); y1 = min(H - 1, int(np.ceil(hi[1])) + 1)
    if x1 <= x0 or y1 <= y0: return
    rw, rh = x1 - x0 + 1, y1 - y0 + 1
    mask = np.zeros((rh, rw), np.uint8)
    cv2.fillConvexPoly(mask, np.round((pts - (x0, y0))*SUB).astype(np.int32), 255, AA, SHIFT)
    if not mask.any(): return
    nb, blend, gl = grad_parts(rh, rw)
    grad = c1*nb + c2*blend
    if gloss: grad = grad + (gl*gloss*255.0)[..., None]                 # gloss 0 adds exactly 0
    grad = np.minimum(np.maximum(grad, 0), 255)
    a = mask.astype(np.float32)[..., None]/255.0
    roi = frame[y0:y1+1, x0:x1+1]
    roi[:] = (grad*a + roi*(1.0 - a)).astype(np.uint8)
    if edge is not None: cv2.polylines(frame, [fx(pts)], True, edge, 1, AA, SHIFT)

perp1 = np.cross(SUNv, [0, 0, 1.0]); perp1 /= np.linalg.norm(perp1); perp2 = np.cross(SUNv, perp1)
ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
RING = np.cos(ang)[:, None]*perp1 + np.sin(ang)[:, None]*perp2

LIGHT = -SUNv
