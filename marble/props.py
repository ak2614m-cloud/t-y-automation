"""Scene props: speaker boxes on shelves, one per instrument section."""
from .common import *

# ===== PROPS: speaker boxes on small shelves, one per instrument section, placed clear of the ball's path =====
PROP_COLS = [(215, 40, 190), (40, 50, 210), (215, 210, 50), (40, 170, 60)]
NRM6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
SPK_H, SHELF_H = np.array([0.20, 0.15, 0.26]), np.array([0.30, 0.17, 0.025])
PROP_L = []
if PROPS and len(BLOCK_ORDER) > 1:
    _ob = np.vstack([b[0][:, [0, 2]] for b in BALLS] + [pc[:, [0, 2]]] + [r["pts"][:, [0, 2]] for r in rails])
    for _j, _ts in enumerate(np.r_[0.0, sec_t]):
        _p0 = CTR[min(N_FRAMES - 1, int((_ts + 1.0)*FPS))]
        for _dx in (1.25, -1.25, 1.6, -1.6, 2.0, -2.0):
            _c = np.array([_p0[0] + _dx, WALL_Y - SPK_H[1], _p0[2]])
            if np.hypot(_ob[:, 0] - _c[0], _ob[:, 1] - _c[2]).min() > 0.85:
                _cs = _c - np.array([0.0, 0.0, SPK_H[2] + SHELF_H[2]])
                _all = np.vstack([_c + SIGNS*SPK_H, _cs + SIGNS*SHELF_H])
                PROP_L.append(dict(c=_c, cs=_cs, col=f3(*PROP_COLS[_j % len(PROP_COLS)]), wall=to_wall(_all)))
                break

if LOOP_D is not None:                                  # looped: the props repeat one loop higher and lower
    PROP_L += [dict(p, c=p["c"] + s*LOOP_D, cs=p["cs"] + s*LOOP_D, wall=p["wall"] + s*LOOP_D) for s in (-1, 1) for p in PROP_L]

def draw_box(frame, F, c, hf, col):                     # axis-aligned box, faces shaded by the light
    q, _ = F.PJ(c + SIGNS*hf)
    for f in range(6):
        if NRM6[f] @ (F.C - (c + NRM6[f]*hf)) > 0:
            sh = 0.45 + 0.55*max(0.0, float(NRM6[f] @ LIGHT))
            grad_face(frame, q[FACE_IDX[f]], np.minimum(255, col*sh*1.15), col*sh*0.80, None, 0.0)

def layer_props(F, frame):
    for p in PROP_L:
        if abs(p["c"][2] - F.B[2]) > 7: continue
        draw_box(frame, F, p["cs"], SHELF_H, f3(96, 98, 108))
        draw_box(frame, F, p["c"], SPK_H, p["col"])
        ctr = p["c"] + np.array([0.0, -SPK_H[1] - 0.002, -0.04])
        for k, col in ((1.0, (30, 30, 36)), (0.80, (84, 86, 96)), (0.55, (40, 40, 48)), (0.24, (96, 98, 108))):
            ring = ctr + 0.15*k*(np.cos(ang)[:, None]*NRM6[0] + np.sin(ang)[:, None]*NRM6[4])
            cv2.fillConvexPoly(frame, fx(F.PJ(ring)[0]), col, AA, SHIFT)
