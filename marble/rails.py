"""Ladder rails the ball rolls along during pauses."""
from .common import *

# ---------- static rail geometry ----------
RL = []
for r in rails:
    fr3 = np.vstack([r["front"][::2], r["front"][-1:]]); bk3 = np.vstack([r["back"][::2], r["back"][-1:]])
    an = np.array(r["anchors"]); ft = an.copy(); ft[:, 1] = WALL_Y
    RL.append(dict(fr=fr3, bk=bk3, tf=r["front"][r["sidx"]] - np.array([0.0, 0.0, 0.02]), an=an, ft=ft,
                   fr_w=to_wall(fr3), bk_w=to_wall(bk3), an_w=to_wall(an)))
rz0 = np.array([R_["fr"][:, 2].min() for R_ in RL]); rz1 = np.array([R_["fr"][:, 2].max() for R_ in RL])

def rc(*c): return tuple(v*RAIL_K for v in c)                  # rail colour, dimmed by the theme

def neon(frame, p, th):                                 # light strip: blue body, cyan and yellow-green lines along its top
    up = np.array([0.0, th*0.24])
    cv2.polylines(frame, [fx(p)], False, rc(28, 84, 232), int(th*1.3) + 1, AA, SHIFT)
    cv2.polylines(frame, [fx(p - up)], False, rc(40, 196, 236), max(2, int(th*0.75)), AA, SHIFT)
    cv2.polylines(frame, [fx(p - 2*up)], False, rc(214, 240, 72), max(1, int(th*0.32)), AA, SHIFT)

def layer_rails_back(F, frame):
    """Rails: rungs to the wall, feet and the back rail (the front rail is drawn after the ball)."""
    PJ = F.PJ
    for k in F.rsel:
        R_ = RL[k]
        f2, zf2 = PJ(R_["fr"]); b2, _ = PJ(R_["bk"])
        if not onscreen(np.vstack([f2, b2]), 120): continue
        th = max(2, int(round(FOCAL*2*RAIL_R/max(float(zf2.mean()), 0.5))))
        a2, _ = PJ(R_["an"]); ft2, zft = PJ(R_["ft"]); t2, _ = PJ(R_["tf"])
        if RAIL_STYLE == "neon":
            cv2.polylines(frame, list(fx(np.stack([ft2, a2], 1))), False, ROD_COL, max(2, th//2), AA, SHIFT)
            neon(frame, b2, th); F.rdraw.append((f2, th)); continue
        if RAIL_STYLE == "wire":                        # two thin dark wires; a few thin stems hold them to the wall
            cv2.polylines(frame, list(fx(np.stack([ft2, a2], 1))), False, ROD_COL, max(1, th//3), AA, SHIFT)
            cv2.polylines(frame, list(fx(np.stack([a2, t2], 1))), False, rc(118, 124, 146), max(1, th//2), AA, SHIFT)
            cv2.polylines(frame, [fx(b2)], False, rc(150, 155, 172), max(2, th - 1), AA, SHIFT)
            F.rdraw.append((f2, max(2, th - 1))); continue
        QFt = fx(ft2); rr_ = (FOCAL*0.03/np.maximum(zft, 0.3)*SUB).astype(int)
        for j in range(len(QFt)):
            cv2.circle(frame, (int(QFt[j, 0]), int(QFt[j, 1])), int(rr_[j]), rc(150, 154, 168), -1, AA, SHIFT)
        cv2.polylines(frame, list(fx(np.stack([ft2, a2], 1))), False, rc(172, 176, 190), max(2, th - 3), AA, SHIFT)
        cv2.polylines(frame, list(fx(np.stack([a2, t2], 1))), False, rc(118, 124, 146), max(2, th - 2), AA, SHIFT)
        cv2.polylines(frame, [fx(b2)], False, rc(150, 155, 172), th, AA, SHIFT)
        F.rdraw.append((f2, th))

def layer_rails_front(F, frame):
    for f2, th in F.rdraw:
        if RAIL_STYLE == "neon": neon(frame, f2, th); continue
        cv2.polylines(frame, [fx(f2)], False, rc(172, 177, 194), th, AA, SHIFT)
        cv2.polylines(frame, [fx(f2 - np.array([0.0, th*0.25]))], False, rc(236, 238, 246), max(1, th//3), AA, SHIFT)
