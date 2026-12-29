#!/usr/bin/env python3
"""Marble-ball physics video renderer (CPU/GPU).
Usage: python render.py SOURCE out.mp4 [--detect-on auto|piano|guitar|other|bass|drums|vocals|mix] [--theme metal|...] [--width 1080] [--fps 60] [--watermark TEXT]
SOURCE = local audio/video file, or a public video URL (Facebook etc., via yt-dlp)."""
# Components live in marble/: settings (look tables), audio, planner, common, wall, blocks, ball, rails, props, fx.
import ctypes, gc, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # one BLAS thread per process: the worker pool is the parallelism (set before numpy loads)
from marble.common import *
from marble.wall import *
from marble.blocks import *
from marble.ball import *
from marble.rails import *
from marble.props import *
from marble.fx import *

# ===== LAYERS: each function draws one thing; render_frame() at the end lists them back to front =====
class _F: pass                                          # per-frame values shared by the layers

def frame_state(fi):
    F = _F(); F.fi, F.raw_t = fi, fi/FPS
    F.t = min(F.raw_t, LOOP_DURATION)                   # frame N_FRAMES (stills only) is the loop point itself
    F.B, F.C, F.f = CTR[fi], cam[fi], fwd[fi]           # B = the ball (with two balls: the point between them)
    F.r, F.u = cam_axes(F.f, roll[fi])
    F.PJ = lambda X: proj(X, F.C, F.f, F.r, F.u)
    F.zB = float((F.B - F.C) @ F.f)
    F.BS = [(b[0][fi], float((b[0][fi] - F.C) @ F.f)) for b in BALLS]   # each ball: position, depth
    F.sel = sel = np.where((pz > F.B[2] - 7.5) & (pz < F.B[2] + 6.5))[0]
    F.rsel = np.where((rz0 < F.B[2] + 6.5) & (rz1 > F.B[2] - 7.5))[0] if len(RL) else []
    F.since = since = F.t - hit_t[sel]
    F.is_lit = is_lit = aud[sel] & (since >= 0)         # block has been hit -> lit + light spill on
    F.order = []; F.dust_k = []; F.impact_k = []; F.rdraw = []
    if len(sel):
        F.PC, ZC = F.PJ(corners[sel])
        lo, hi = F.PC.min(axis=1), F.PC.max(axis=1)
        okp = (ZC.min(axis=1) > 0.3) & (hi[:, 0] > -60) & (lo[:, 0] < W + 60) & (hi[:, 1] > -60) & (lo[:, 1] < H + 60)
        F.vis = np.einsum('kfj,kfj->kf', fnorm[sel], F.C - fcent[sel]) > 0
        F.dep = ZC.mean(axis=1)
        F.flash = np.where(is_lit & (since < 0.9), np.exp(-4.5*np.maximum(since, 0.0)), 0.0)
        F.gl = np.where(is_lit, np.maximum(np.clip(1 - 2.2*since, 0, 1), GLOW_HOLD), 0.0)   # bloom strength
        F.impact_k = np.where((since >= 0) & (since < DUST_LIFE))[0]
        F.dust_k = F.impact_k
        F.order = [k for k in np.argsort(-F.dep) if okp[k]]
    return F

def layer_blocks_and_ball(F, frame):
    """Blocks far to near, with each ball slotted in at its own depth."""
    todo = sorted(range(len(F.BS)), key=lambda j: -F.BS[j][1])   # far ball first
    for k in F.order:
        while todo and F.dep[k] < F.BS[todo[0]][1]:
            layer_ball(F, frame, todo.pop(0))
        gi = F.sel[k]
        if MESH[gi] is not None:
            draw_block(frame, F, gi, bool(F.is_lit[k]), float(F.flash[k])); continue
        style = plank_style(gi, bool(F.is_lit[k]), float(F.flash[k]))
        for fidx in np.nonzero(F.vis[k])[0]:
            c1, c2, edge, gloss = style[FKIND[fidx]]
            grad_face(frame, F.PC[k][FACE_IDX[fidx]], c1, c2, edge, gloss)
    for j in todo: layer_ball(F, frame, j)

def render_frame(fi):
    F = frame_state(fi)
    shade = layer_shadows(F)
    frame = layer_wall(F)
    if WALL_TILES: frame = layer_tiles(F, frame)
    frame = cv2.multiply(frame, cv2.merge([shade, shade, shade]), scale=1.0/255.0)
    if HAS_WM: layer_watermark(F, frame, shade)
    layer_rods(F, frame)
    layer_props(F, frame)
    if TRAIL: layer_trail(F, frame)
    layer_rails_back(F, frame)
    layer_blocks_and_ball(F, frame)
    if DUST: layer_dust(F, frame)
    if DUST: layer_impact_rings(F, frame)
    layer_rails_front(F, frame)
    layer_bloom(F, frame)
    if DOF: frame = layer_dof(F, frame)
    if PUNCH: layer_punchline(frame)
    return frame.tobytes()

def _worker_init():
    cv2.setNumThreads(0)            # each worker is single-threaded; the pool supplies the parallelism

def main():
    # ---------- audio (original quality, same timeline as the analysed track) + encoder ----------
    AUDIO_ST = os.path.join(WORK, "audio_full.wav")
    _fallback_midi = (60, 62, 64, 67, 69, 72, 74, 76)
    _pitch_use = {}
    _hit_audio = []
    for _i, _pk in enumerate(planks):
        _t = float(_pk["t"])
        if not 0.0 <= _t < DUR or not _pk.get("audible", True): continue   # silent filler blocks add no note
        _midi = None
        if PITCH_EVENTS:
            _ei = int(np.argmin([abs(_t - _e[0]) for _e in PITCH_EVENTS]))
            _et, _notes = PITCH_EVENTS[_ei]
            if _notes and abs(_t - _et) <= 0.08:
                _slot = _pitch_use.get(_ei, 0)
                _midi = int(_notes[min(_slot, len(_notes)-1)])
                _pitch_use[_ei] = _slot + 1
        if _midi is None: _midi = _fallback_midi[_i % len(_fallback_midi)]
        _pan = float(np.clip(_pk["bp"][0]/2.4, -1.0, 1.0))
        _hit_audio.append((_t, _midi, _pan))
    _n_hit_audio = write_hit_mix(FINAL_AUDIO, AUDIO_ST, _hit_audio, LOOP_DURATION)
    print(f"Mixed {_n_hit_audio} collision notes into the audio bed")

    # ---------- loop point: a clean video cut; 30 ms audio fades at both ends so the replay does not click ----------
    _sr, _a = wavfile.read(AUDIO_ST); _a = _a.astype(np.float32)
    _k = min(len(_a)//4, int(0.03*_sr)); _ramp = np.linspace(0.0, 1.0, _k)[:, None]
    _a[:_k] *= _ramp; _a[-_k:] *= _ramp[::-1]
    wavfile.write(AUDIO_ST, _sr, np.round(_a).astype(np.int16))

    # ---------- free audio-analysis globals and trim heap before fork() so workers inherit a lean address space ----------
    for _nm in ("_a", "_ramp", "_hit_audio", "_pitch_use", "PITCH_EVENTS", "SND", "SND_IX", "MAG", "freqs", "ftimes", "x", "lvl", "lvl_db", "music", "talk"):
        globals().pop(_nm, None)
        for _mod in ("marble.audio", "marble.planner", "marble.common"):
            if _mod in sys.modules: sys.modules[_mod].__dict__.pop(_nm, None)
    del _a, _ramp, _hit_audio, _pitch_use
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception: pass

    def pick_encoder():
        k = (W/1080)**2                                     # bitrate limits grow with the pixel count (4K = 4x of 1080)
        nv = ["-c:v", "h264_nvenc", "-preset", "fast", "-b:v", f"{10*k:.0f}M", "-maxrate", f"{14*k:.0f}M", "-bufsize", f"{20*k:.0f}M"]
        test = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=gray:s={W}x{H}:r={FPS}:d=0.2",
                "-pix_fmt", "yuv420p"] + nv + ["-f", "null", "-"]
        try:
            if subprocess.run(test, capture_output=True, timeout=60).returncode == 0: return nv, "GPU (NVENC)"
        except Exception:
            pass
        return ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-profile:v", "high",
                "-maxrate", f"{20*k:.0f}M", "-bufsize", f"{40*k:.0f}M"], "CPU (x264)"
    enc, enc_name = pick_encoder()
    print("Encoder:", enc_name)

    cmd = (["ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-i", AUDIO_ST, "-map", "0:v:0", "-map", "1:a:0",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"] + enc +
           ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT])

    # ---------- parallel render: one worker process per CPU core, frames written in order ----------
    if A.stills:                        # preview mode: a few PNG frames, no video
        for ts in A.stills.split(","):
            im = np.frombuffer(render_frame(min(N_FRAMES, max(0, int(round(float(ts)*FPS))))), np.uint8).reshape(H, W, 3)
            cv2.imwrite(f"{os.path.splitext(OUT)[0]}_{ts}.png", im[..., ::-1])
        sys.exit(0)

    N_WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)   # cores this job may use
    BATCH = 2*N_WORKERS                 # bounded in-flight frame queue (keeps RAM low at 1080p-4K)
    cv2.setNumThreads(0)
    if hasattr(os, "fork"):
        pool = mp.get_context("fork").Pool(N_WORKERS, initializer=_worker_init, maxtasksperchild=200)   # recycle workers to prevent heap drift
    else:                               # Windows has no fork: worker processes load the saved plan (threads would share one core through the GIL)
        os.environ["MARBLE_PLAN"] = os.path.join(WORK, "plan.pkl"); save_plan(os.environ["MARBLE_PLAN"])
        pool = mp.get_context("spawn").Pool(N_WORKERS, initializer=_worker_init)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    print(f"Rendering with {N_WORKERS} worker processes")
    t0 = time.time()
    try:
        with tqdm(total=N_FRAMES, desc="Rendering", unit="frame", smoothing=0.05) as pbar:
            for s0 in range(0, N_FRAMES, BATCH):
                for buf in pool.imap(render_frame, range(s0, min(N_FRAMES, s0 + BATCH))):   # imap keeps frame order
                    proc.stdin.write(buf); pbar.update(1)
    finally:
        pool.terminate(); pool.join()
        proc.stdin.close(); proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed")

    print(f"Done in {(time.time()-t0)/60:.1f} min -> {OUT}")
    print("OUTPUT:", OUT)

if __name__ == "__main__": main()
