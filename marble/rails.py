"""Ladder, neon, and minimalist twin-wire rails the ball rolls along during pauses."""
from .common import *

# ---------- static rail geometry ----------
RL = []
for r in rails:
    fr3 = np.vstack([r["front"][::2], r["front"][-1:]]); bk3 = np.vstack([r["back"][::2], r["back"][-1:]])
    an = np.array(r["anchors"]); ft = an.copy(); ft[:, 1] = WALL_Y
    RL.append(dict(fr=fr3, bk=bk3, tf=r["front"][r["sidx"]] - np.array([0.0, 0.0, 0.02]), an=an, ft=ft,
                   fr_w=to_wall(fr3), bk_w=to_wall(bk3), an_w=to_wall(an)))
rz0 = np.array([R_["fr"][:, 2].min() for R_ in RL]); rz1 = np.array([R_["fr"][:, 2].max() for R_ in RL])

def rc(*c):                                                     # rail colour, dimmed by the theme (tinted on aqua)
    return tuple(min(255.0, v*RAIL_K*k) for v, k in zip(c, (0.62, 1.14, 1.16) if AQUA else (1.0, 1.0, 1.0)))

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
        if RAIL_STYLE == "wire":                        # minimalist twin chrome wire guides on 2 standoff pins with round silver wall buttons
            QFt = fx(ft2); rr_ = (FOCAL*(0.021 if HIT_FX == "caustic" else 0.014)/np.maximum(zft, 0.3)*SUB).astype(int)
            for j in range(len(QFt)):
                cx, cy, rr = int(QFt[j, 0]), int(QFt[j, 1]), max(SUB, int(rr_[j]))
                if HIT_FX == "caustic":
                    cv2.circle(frame, (cx, cy), int(rr*1.12), (64, 70, 78), -1, AA, SHIFT)
                    cv2.circle(frame, (cx, cy), rr, (168, 174, 184), -1, AA, SHIFT)
                    cv2.circle(frame, (cx - rr//4, cy - rr//4), max(SUB//2, rr//3), (222, 228, 236), -1, AA, SHIFT)
            pin_th = max(1, int(round(th*0.36)))
            cv2.polylines(frame, list(fx(np.stack([ft2, a2], 1))), False, rc(114, 120, 130) if HIT_FX == "caustic" else ROD_COL, pin_th, AA, SHIFT)
            cv2.polylines(frame, list(fx(np.stack([a2, t2], 1))), False, rc(124, 130, 140), pin_th, AA, SHIFT)
            w_th = max(2, int(round(th*0.48))) if HIT_FX == "caustic" else max(2, th - 1)
            cv2.polylines(frame, [fx(b2)], False, rc(110, 116, 128) if HIT_FX == "caustic" else rc(150, 155, 172), w_th, AA, SHIFT)
            if HIT_FX == "caustic":
                cv2.polylines(frame, [fx(b2 - np.array([0.0, max(0.8, w_th*0.32)]))], False, rc(210, 216, 226), max(1, w_th//3), AA, SHIFT)
            F.rdraw.append((f2, w_th)); continue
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
        if RAIL_STYLE == "wire" and HIT_FX == "caustic":
            cv2.polylines(frame, [fx(f2)], False, rc(148, 154, 166), th, AA, SHIFT)
            cv2.polylines(frame, [fx(f2 - np.array([0.0, max(0.8, th*0.34)]))], False, rc(232, 236, 244), max(1, th//2), AA, SHIFT)
            continue
        cv2.polylines(frame, [fx(f2)], False, rc(172, 177, 194), th, AA, SHIFT)
        cv2.polylines(frame, [fx(f2 - np.array([0.0, th*0.25]))], False, rc(236, 238, 246), max(1, th//3), AA, SHIFT)
