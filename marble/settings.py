"""Command-line options, tunable settings and the two look tables (THEMES, BLOCKS). Edit here to restyle."""
import argparse, os, sys, glob, subprocess
ap=argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("output")
ap.add_argument("--detect-on",default="auto",choices=["auto","piano","guitar","other","bass","drums","vocals","mix"],help="instrument the ball follows; auto = the one with the clearest notes")
ap.add_argument("--width",type=int,default=1080); ap.add_argument("--fps",type=int,default=60)
ap.add_argument("--watermark",default="@gravitykeys"); ap.add_argument("--workdir",default="/tmp/work")
ap.add_argument("--theme",default="",help="look: studio | pastel | neon | sunset | snow | cubes | dusk | metal | chimes | pastel_glass | aqua; empty = pick one at random")
ap.add_argument("--ball",default="",choices=["","marble","glass","swirl","rainbow","pearl","glass_swirl"],help="ball look; empty = the theme's own")
ap.add_argument("--logo",default="",help="image file (PNG with transparency works best) shown on the wall instead of the text watermark")
ap.add_argument("--decor",default="",help="wall decoration: empty = built-in (neon sign, emblem, equaliser) | a folder of your own images (PNG with transparency) | none")
ap.add_argument("--two-balls",action="store_true",help="allow a second ball when the music is two-handed (default: one ball)")
ap.add_argument("--props",action="store_true",help="speaker boxes on small shelves beside the path, one per section of the song (any theme)")
ap.add_argument("--pitch-layout",action="store_true",help="the ball follows the melody: it steps right when the tune rises and left when it falls (any theme)")
ap.add_argument("--punchline",default="",help="caption fixed near the top of the screen for the whole video; | starts a new line; emoji allowed. Uses punchline.ttf from the current folder if present")
ap.add_argument("--stills",default="",help="comma-separated seconds: write PNG previews next to OUTPUT instead of a video")
A=ap.parse_args()
WORK=A.workdir; os.makedirs(WORK,exist_ok=True)
# ===== CELL 1: Settings + source (Facebook link or upload) =====
SOURCE_URL       = A.source if A.source.startswith(("http://","https://")) else ""
DETECT_ON        = A.detect_on
WATERMARK        = A.watermark
VIDEO_WIDTH      = A.width
FPS              = A.fps
# None = measured from each song (printed as "Auto settings: ..."); a number pins the setting by hand.
SYNC_OFFSET      = 0.0     # seconds; hits look late -> try -0.03, look early -> try +0.03 (a visual judgement, so never automatic)
NOTE_SENSITIVITY = None    # above 1 = more notes found, below 1 = fewer. Auto: 1.0, raised for quiet/sparse songs
NOTE_RATE        = 6.0     # most blocks per second; denser songs keep their strongest notes (the music still plays every note)
TUNE_DB          = -40.0    # no block where the note track is this far (dB) below its loud parts for 1.5 s (near-silence) -> rails; already relative to each song
TWO_BALL_MIN     = None     # a second ball joins when at least this share of notes are two-handed. Auto: 0.15, higher for dense songs
TUNE_MUSIC       = None     # no block where the recogniser hears less music than this (0-1) or more talking than music. Auto: half the song's median, max 0.10
GRAV             = None    # gravity, px/s^2 (ball radius = 28 px). Auto: a typical hop drops ~3.5 ball radii at the song's tempo, never below 2800
VY_BOUNCE        = None    # upward speed after a normal hit, px/s. Auto: 220 scaled with gravity, so bounce height stays the same
SECTION_DB       = None    # how different the sound must get (dB) before the block family changes. Auto: about one change per 15 s
INSTR_MIN        = None    # how sure the instrument recogniser must be (0-1). Auto: half this song's strong (90th percentile) instrument score, 0.05-0.20
INSTR_HOLD       = None    # seconds an instrument's block is kept before it may switch (stops flicker). Auto: ~12 typical note gaps (a phrase), 3-6 s
PITCH_LAYOUT     = A.pitch_layout
PROPS            = A.props # features come from the command line and work in every theme; a theme only sets the look
# camera and motion: the same for every theme
CAM_PITCH_DEG, CAM_YAW_DEG, CAM_ROLL_DEG = 24.0, -10.0, 0.0   # pitch: 0 = straight-on, larger = more from above; yaw: sideways angle
CAM_DIST         = 4.1     # camera distance (m); smaller = closer
GAP_RAIL         = 0.8     # pauses from this long (s) become a rail; shorter ones are a higher bounce
# block family per recognised instrument (AudioSet sound names). Hits where nothing here is heard use the theme's BLOCK_ORDER.
INSTRUMENT_BLOCKS = {
    "key":     ["Piano", "Electric piano", "Keyboard (musical)", "Harpsichord", "Organ", "Electronic organ", "Hammond organ", "Accordion"],
    "cube":    ["Vehicle horn, car horn, honking", "Air horn, truck horn", "Toot", "Train horn", "Foghorn",
                "Brass instrument", "Trumpet", "Trombone", "French horn", "Saxophone"],
    "drum":    ["Drum kit", "Drum machine", "Drum", "Snare drum", "Bass drum", "Drum roll"],
    "slab":    ["Guitar", "Electric guitar", "Acoustic guitar", "Plucked string instrument", "Steel guitar, slide guitar"],
    "bar":     ["Marimba, xylophone", "Vibraphone", "Glockenspiel", "Mallet percussion"],
    "capsule": ["Bowed string instrument", "String section", "Violin, fiddle", "Cello"],
    "disc":    ["Singing", "Choir", "Male singing", "Female singing"],
    "pad":     ["Synthesizer"],
}

# ===== LOOK: edit these two tables to restyle the video; nothing else needs touching =====
# THEMES = wall, light, colours, ball and block look only (camera and motion are the same for every theme).  BLOCKS = one entry per block family (shape, colours, glow).
THEMES = {
    "studio": dict(                                   # the original dark look
        WALL_TILES=True,                              # faint tile lines so the motion is visible
        BG_BASE=28.0, BG_SPOT=30.0,                   # wall brightness: base + spotlight peak
        BG_TINT=(1.05, 1.02, 1.12), SPOT_SIG=150.0,   # wall colour tint (RGB), spotlight radius
        SPILL_SIG=(58.0, 58.0), SPILL_UP=0.0, SPILL_GAIN=1.0,    # wall glow behind lit blocks: size (x, y), upward shift, strength
        GLOW_HOLD=0.25,                               # halo that stays on a lit block (0 = fades out after the hit)
        SHADOW_K=0.55, SUN=(0.45, 0.62, -0.64),       # shadow darkness, light direction (x right, y into wall, z up)
        DUST=True,                                    # sparkle burst on every hit
        WALL_Y=0.75, ROD_COL=(172, 176, 190),         # wall distance behind the blocks (m), colour of the pins
        BALL_COLS=((18, 44, 120), (28, 176, 190), (200, 230, 235)),   # marble: two body colours + vein
        SHADOW_SOFT=2.0, BLOOM=(7.0, 1.8, 90),        # shadow blur x, halo (blur, strength, reach in px)
        GLOW_COLS=None,                               # list of colours = override every block family's glow colours
        BALL_STYLE="marble",                          # marble | glass | swirl | rainbow | pearl | glass_swirl
        TILE=(0.84, 0.42, 0.5),                       # wall tile width, height (m) and row stagger (0 = square grid)
        BG_CYCLE=None, BG_DIAG=0.0,                   # (seconds per colour, wall colour 1, 2, ...) = wall drifts through them; diagonal light ramp
        TRAIL=True,                                   # tapered motion trail and short sparks behind the ball
        SWIRL_COLS=None,                              # colour bands of the swirl ball (None = the orange/cyan default)
        BALL2_COLS=None,                              # swirl colour bands of the second ball (None = same as the first)
        ARMS=False,                                   # True = one bent arm with a wall joint per block instead of two pins
        DOF=0.0,                                      # lens blur away from the ball's height (0 = everything sharp)
        RAIL_K=1.0,                                   # rail brightness (1 = chrome, 0.2 = dark)
        RAIL_STYLE="ladder",                          # ladder = chrome rails with rungs | wire = two thin wires on two brackets | neon = wavy double light strips
        RAIL_DIP=0.0,                                 # shallow concave U-trough depth (m) for wire rails
        SHADOW_STREAK=False,                          # True = each block's shadow runs from the wall behind it out to its far end (long grazing light)
        WALL_GRAIN=0.0,                               # wall surface texture strength with panel seams + rivets (0 = off)
        WALL_PLASTER=0.0,                             # seamless fine-grain matte plaster texture strength (0 = off)
        HIT_FX="bloom",                               # bloom = neon glow/spill | caustic = contact shadow + refracted caustic pool + micro glint
        BALL_BLUR=False,                              # True = subtle directional motion-blur sub-stamps on fast arcs
        TURNTABLE_PROPS=False,                        # True = circular turntable shelves + L-brackets + music-themed figurines (auto-enabled)
        NO_DECOR=False,                               # True = suppress built-in neon stickers so only embossed watermark shows on clean wall
        WM_EMBOSS_DARK=False,                         # True = recessed dark charcoal 3D wall watermark text
        INSTRUMENTS=True,                             # True = recognised instruments pick the block (INSTRUMENT_BLOCKS)
        BLOCK_ORDER=("plank",)),                      # block family per instrument section, in order of appearance
    "pastel": dict(                                   # light periwinkle wall, long shadows, a block family per instrument
        WALL_TILES=False,
        BG_BASE=98.0, BG_SPOT=16.0,
        BG_TINT=(1.00, 1.02, 1.48), SPOT_SIG=420.0,
        SPILL_SIG=(46.0, 80.0), SPILL_UP=0.8, SPILL_GAIN=0.40,
        GLOW_HOLD=0.45,
        SHADOW_K=0.42, SUN=(0.80, 0.33, -0.40),
        DUST=True,
        WALL_Y=0.45, ROD_COL=(66, 68, 80),
        BALL_COLS=((200, 20, 70), (255, 70, 130), (255, 215, 230)),
        SHADOW_SOFT=4.5, BLOOM=(9.0, 2.0, 110),
        GLOW_COLS=None, BALL_STYLE="swirl", TILE=(0.84, 0.42, 0.5),
        BG_CYCLE=(9.0, (98, 100, 145), (122, 100, 150), (92, 114, 152)), BG_DIAG=0.30, TRAIL=True,
        SWIRL_COLS=[(214, 30, 96), (255, 110, 160), (255, 240, 246), (150, 20, 110), (255, 200, 80), (214, 30, 96), (255, 255, 255)],
        ARMS=False, DOF=0.0, RAIL_K=1.0, RAIL_STYLE="ladder", RAIL_DIP=0.0, WALL_GRAIN=0.0,
        WALL_PLASTER=0.0, HIT_FX="bloom", BALL_BLUR=False, TURNTABLE_PROPS=False, NO_DECOR=False, WM_EMBOSS_DARK=False,
        INSTRUMENTS=True,
        BALL2_COLS=None, SHADOW_STREAK=False,
        BLOCK_ORDER=("pad", "slab", "hex", "capsule")),
}
THEMES["neon"] = {**THEMES["pastel"], **dict(         # near-black wall, strong neon glow
    BG_BASE=13.0, BG_SPOT=15.0, BG_TINT=(0.90, 0.95, 1.55),
    SPILL_GAIN=1.0, GLOW_HOLD=0.75, BLOOM=(11.0, 2.4, 130), SHADOW_K=0.60, ROD_COL=(58, 60, 82),
    BALL_COLS=((20, 150, 200), (120, 240, 255), (255, 255, 255)),
    GLOW_COLS=[(0, 235, 255), (255, 40, 200), (140, 255, 40), (255, 230, 0), (150, 80, 255)],
    BG_CYCLE=(9.0, (12, 13, 24), (21, 11, 28), (9, 18, 26)), BG_DIAG=0.50, TRAIL=True, BALL_STYLE="glass",
    BLOCK_ORDER=("slab", "pad", "key", "capsule"))}
THEMES["sunset"] = {**THEMES["pastel"], **dict(       # warm peach wall, orange and pink lights
    BG_BASE=118.0, BG_SPOT=22.0, BG_TINT=(1.55, 1.05, 0.92), SUN=(0.84, 0.36, -0.28),
    ROD_COL=(92, 60, 56), BALL_COLS=((190, 110, 10), (255, 200, 60), (255, 245, 200)),
    GLOW_COLS=[(255, 120, 30), (255, 60, 120), (255, 215, 50), (255, 90, 60), (200, 70, 220)],
    BG_CYCLE=(9.0, (183, 124, 109), (192, 110, 114), (176, 116, 132)), BG_DIAG=0.36, SWIRL_COLS=None,
    BLOCK_ORDER=("drum", "slab", "bar", "hex"))}
THEMES["snow"] = {**THEMES["pastel"], **dict(         # clean near-white wall, light shadows
    BG_BASE=174.0, BG_SPOT=22.0, BG_TINT=(1.00, 1.01, 1.05),
    SPILL_GAIN=0.30, SHADOW_K=0.30, ROD_COL=(96, 98, 108),
    BALL_COLS=((20, 50, 170), (60, 130, 255), (220, 235, 255)),
    BG_CYCLE=(9.0, (174, 176, 183), (178, 174, 186), (170, 178, 186)), BG_DIAG=0.16, BALL_STYLE="marble",
    BLOCK_ORDER=("key", "pad", "capsule", "slab"))}
THEMES["cubes"] = {**THEMES["pastel"], **dict(        # grey tiled wall, speaker cubes with neon rings, glass ball
    WALL_TILES=True, TILE=(0.09, 0.09, 0.0),
    BG_BASE=112.0, BG_SPOT=14.0, BG_TINT=(1.00, 1.00, 1.02),
    SPILL_SIG=(70.0, 70.0), SPILL_UP=0.0, SPILL_GAIN=0.35, GLOW_HOLD=0.55,
    SHADOW_K=0.38, SHADOW_SOFT=3.0, SUN=(0.35, 0.80, -0.45), BG_CYCLE=None, BG_DIAG=0.0, DOF=0.0, SWIRL_COLS=None,
    WALL_Y=0.62, ROD_COL=(22, 22, 26),
    BALL_STYLE="glass", BALL_COLS=((196, 226, 250), (16, 88, 240), (150, 215, 255)),
    BLOCK_ORDER=("cube",))}                           # add more families here to switch block per instrument
THEMES["dusk"] = {**THEMES["pastel"], **dict(         # red-to-violet gradient wall, black discs with glowing rims, sparkle trail
    BG_BASE=100.0, BG_SPOT=10.0, SPOT_SIG=300.0, BG_DIAG=0.62,
    BG_CYCLE=(7.0, (196, 58, 66), (150, 48, 112), (98, 48, 166), (176, 60, 96)),
    SPILL_SIG=(60.0, 60.0), SPILL_UP=0.0, SPILL_GAIN=0.22, GLOW_HOLD=0.60, BLOOM=(10.0, 1.7, 130),
    SHADOW_K=0.72, SHADOW_SOFT=7.0, SUN=(-0.85, 0.32, -0.30),
    ARMS=True, DOF=0.0, RAIL_K=0.18, INSTRUMENTS=False,              # keeps the disc/strip look of the reference
    WALL_Y=0.55, ROD_COL=(16, 14, 18),
    BALL_STYLE="swirl", TRAIL=True,
    SWIRL_COLS=[(24, 28, 150), (44, 56, 205), (246, 246, 255), (24, 28, 150), (240, 200, 60), (18, 20, 104), (255, 255, 255)],
    BLOCK_ORDER=("disc", "strip"))}
THEMES["metal"] = {**THEMES["pastel"], **dict(        # near-black textured wall, chrome pads that turn blue, neon rails, pearl ball, close camera
    WALL_TILES=False, WALL_GRAIN=1.0, BG_BASE=40.0, BG_SPOT=14.0, BG_TINT=(1.00, 1.00, 1.02), SPOT_SIG=240.0,
    BG_CYCLE=None, BG_DIAG=0.0, SPILL_SIG=(64.0, 64.0), SPILL_UP=0.0, SPILL_GAIN=0.12, GLOW_HOLD=0.30, BLOOM=(9.0, 1.0, 80),
    SHADOW_K=0.78, SHADOW_SOFT=5.0, SUN=(-0.42, 0.70, -0.58), WALL_Y=0.70, ROD_COL=(150, 154, 166),
    ARMS=False, RAIL_K=1.0, RAIL_STYLE="neon", INSTRUMENTS=False, DUST=False, TRAIL=False,
    BALL_STYLE="pearl", SWIRL_COLS=None,
    BLOCK_ORDER=("chrome",))}
THEMES["chimes"] = {**THEMES["pastel"], **dict(       # matte white wall, long soft shadows, wooden chime tubes and painted tiles, dark wire rails, glass marbles
    WALL_TILES=False, WALL_GRAIN=0.0, BG_BASE=192.0, BG_SPOT=12.0, BG_TINT=(1.00, 1.00, 1.01), SPOT_SIG=420.0,
    BG_CYCLE=None, BG_DIAG=0.0, SPILL_SIG=(54.0, 54.0), SPILL_UP=0.0, SPILL_GAIN=0.16, GLOW_HOLD=0.0, BLOOM=(8.0, 0.7, 70),
    SHADOW_K=0.50, SHADOW_SOFT=5.0, SUN=(-0.88, 0.34, -0.12), WALL_Y=0.50, ROD_COL=(118, 118, 124),
    ARMS=False, RAIL_K=0.24, RAIL_STYLE="wire", INSTRUMENTS=False, DUST=False, TRAIL=False, SHADOW_STREAK=True,
    BALL_STYLE="swirl", GLOW_COLS=None,
    SWIRL_COLS=[(40, 60, 210), (236, 240, 250), (226, 40, 70), (244, 246, 252), (250, 120, 190), (60, 40, 170), (240, 244, 252)],
    BALL2_COLS=[(244, 214, 40), (240, 242, 250), (150, 70, 200), (246, 246, 250), (250, 170, 60), (236, 240, 250), (120, 60, 180)],
    BLOCK_ORDER=("tube", "tile"))}                    # two balls: one plays the tubes, the other the tiles
THEMES["pastel_glass"] = {**THEMES["pastel"], **dict( # slate plaster wall, pastel xylophone bars + brushed gunmetal plates, twin-wire rails, glass swirl marbles, turntable props
    WALL_TILES=False, WALL_GRAIN=0.0, WALL_PLASTER=1.0,
    BG_BASE=122.0, BG_SPOT=18.0, BG_TINT=(0.94, 1.03, 1.11), SPOT_SIG=460.0,
    BG_CYCLE=None, BG_DIAG=0.22,
    SPILL_SIG=(48.0, 48.0), SPILL_UP=0.0, SPILL_GAIN=0.0, GLOW_HOLD=0.0, BLOOM=(7.0, 0.0, 70),
    SHADOW_K=0.40, SHADOW_SOFT=2.8, SUN=(0.56, 0.62, -0.55), WALL_Y=0.26, ROD_COL=(118, 124, 134),
    ARMS=False, RAIL_K=1.0, RAIL_STYLE="wire", RAIL_DIP=0.055,
    INSTRUMENTS=False, DUST=False, TRAIL=False, SHADOW_STREAK=False,
    HIT_FX="caustic", BALL_BLUR=True, TURNTABLE_PROPS=True, NO_DECOR=True, WM_EMBOSS_DARK=True,
    BALL_STYLE="glass_swirl", GLOW_COLS=None,
    SWIRL_COLS=[(18, 56, 206), (22, 142, 226), (118, 44, 212), (14, 92, 214), (164, 206, 252), (68, 32, 186)],
    BALL2_COLS=[(226, 82, 10), (244, 146, 18), (192, 48, 8), (248, 192, 56), (214, 108, 12), (242, 162, 28)],
    BLOCK_ORDER=("xylo", "metalplate"))}
# shape: None = classic box | disc | rect | hex | chamfer | round | bar_round | tube (cylinder pointing out of the wall: L = diameter, D = length).  L, D = length, depth in metres (omit = random plank size).
# thick = thickness x plank.  lit: what lights up on a hit (rim | top | both | panel | ring | chrome | tube | pastel | metalplate).  detail: grille | panel | dots | speaker | keys | rivets.
# bodies = list of body gradients cycled per block.  face = colour of the inset top face (omit = same as body).  body = unlit gradient.  cols = glow colours, cycled.
BLOCKS = {
    "plank":   dict(shape=None),
    "pad":     dict(shape="disc", L=0.40, D=0.40, thick=1.0, lit="rim",
                    body=((92, 94, 104), (58, 60, 70)), cols=[(60, 215, 255)]),
    "slab":    dict(shape="rect", D=0.30, thick=0.7, lit="top", detail=("grille",),
                    body=((96, 98, 108), (62, 64, 74)),
                    cols=[(255, 225, 40), (60, 235, 90), (255, 70, 70), (255, 90, 220), (255, 150, 40)]),
    "hex":     dict(shape="hex", D=0.26, thick=0.7, lit="top",
                    body=((96, 98, 108), (62, 64, 74)), cols=[(255, 80, 225), (190, 90, 255)]),
    "capsule": dict(shape="chamfer", D=0.24, thick=1.7, lit="panel", detail=("panel",),
                    body=((150, 152, 162), (84, 86, 98)),
                    cols=[(255, 215, 40), (70, 80, 255), (255, 110, 230), (255, 60, 60)]),
    "cube":    dict(shape="rect", L=0.42, D=0.42, thick=7.6, lit="ring", detail=("speaker",),  # speaker cube
                    body=((150, 60, 200), (96, 34, 140)), face=((44, 44, 50), (22, 22, 28)),
                    bodies=[((176, 60, 210), (112, 34, 150)), ((70, 84, 220), (40, 48, 150)), ((225, 50, 170), (150, 28, 110)),
                            ((60, 170, 200), (34, 108, 136)), ((120, 70, 215), (74, 40, 150)), ((60, 180, 110), (34, 116, 70))],
                    cols=[(255, 40, 200), (40, 235, 235), (255, 225, 30), (255, 120, 40), (235, 235, 255), (255, 60, 90)]),
    "disc":    dict(shape="disc", L=0.44, D=0.44, thick=1.3, lit="both",              # black disc: face takes a colour, rim glows
                    body=((24, 22, 28), (8, 8, 10)),
                    cols=[(60, 200, 215), (70, 150, 255), (235, 190, 60), (255, 84, 70), (110, 235, 200)]),
    "strip":   dict(shape="rect", D=0.16, thick=1.3, lit="both",                      # flat black bar that lights up white
                    body=((24, 22, 28), (8, 8, 10)), cols=[(215, 235, 255), (255, 236, 196)]),
    "key":     dict(shape="rect", L=0.62, D=0.30, thick=1.5, lit="top", detail=("keys",),   # one piano octave
                    body=((234, 234, 238), (182, 184, 194)),
                    cols=[(255, 225, 40), (60, 235, 90), (70, 150, 255), (255, 90, 220)]),
    "chrome":  dict(shape="disc", L=0.38, D=0.38, thick=1.9, lit="chrome",            # thick pad: mirror rim, matte white top
                    body=((238, 238, 234), (206, 206, 204)), cols=[(30, 96, 245), (36, 120, 250), (30, 150, 240)]),
    "tube":    dict(shape="tube", L=0.22, D=0.56, lit="tube",                         # wooden chime tube, brass-lined; its mouth glows when it rings
                    body=((228, 184, 134), (112, 76, 46)), cols=[(255, 176, 70), (255, 150, 60), (255, 200, 96)]),
    "tile":    dict(shape="round", L=0.44, D=0.28, thick=1.5, lit="top", detail=("dots",),   # chunky painted bar (built like the xylophone bar and slab): red, yellow, blue
                    body=((204, 36, 40), (150, 26, 30)),
                    bodies=[((204, 36, 40), (150, 26, 30)), ((232, 188, 28), (176, 138, 18)), ((36, 78, 196), (26, 52, 140))],
                    cols=[(255, 96, 84), (255, 232, 96), (96, 150, 255)]),
    "xylo":    dict(shape="bar_round", L=0.44, D=0.23, thick=0.95, lit="pastel", detail=("dots",),  # satin-matte pastel xylophone bar (stays pastel before and after hit)
                    body=((242, 112, 112), (198, 78, 82)),
                    bodies=[((242, 112, 112), (198, 78, 82)), ((246, 168, 194), (206, 126, 152)),
                            ((184, 158, 228), (140, 116, 186)), ((222, 232, 114), (178, 188, 78)),
                            ((132, 208, 230), (92, 164, 188)), ((140, 222, 176), (98, 178, 134))],
                    cols=[(82, 178, 255), (104, 204, 255), (156, 138, 255)]),
    "metalplate": dict(shape="rect", L=0.46, D=0.23, thick=1.15, lit="metalplate", detail=("rivets",),  # brushed dark gunmetal plate with satin-chrome bevel & rivets
                    body=((82, 88, 98), (44, 48, 56)),
                    cols=[(255, 142, 38), (255, 176, 58), (240, 108, 24)]),
    "aglass":  dict(shape="bar_round", L=0.44, D=0.21, thick=1.1, lit="aqua",          # see-through aqua glass bar
                    body=((110, 232, 240), (28, 148, 176)), cols=[(90, 240, 255)]),
    "apuck":   dict(shape="disc", L=0.27, D=0.27, thick=1.1, lit="aqua",               # frosted aqua glass puck
                    body=((124, 230, 238), (36, 150, 178)), cols=[(90, 240, 255)]),
    "drum":    dict(shape="disc", L=0.44, D=0.44, thick=2.4, lit="top",               # drum head
                    body=((200, 194, 180), (138, 132, 120)), cols=[(255, 150, 40), (255, 80, 80)]),
    "bar":     dict(shape="chamfer", D=0.20, thick=1.1, lit="top", detail=("dots",),  # xylophone bar
                    body=((158, 116, 74), (98, 68, 42)),
                    cols=[(255, 70, 70), (255, 150, 40), (255, 225, 40), (60, 235, 90), (70, 150, 255), (190, 90, 255)]),
}
THEMES["aqua"] = {**THEMES["pastel_glass"], **dict(  # dark teal pool tiles with moving water light, glass bars and pucks, chrome standoffs, ripple splash on hits
    WALL_TILES=True, TILE=(0.56, 0.56, 0.0), WALL_PLASTER=0.45,
    BG_BASE=44.0, BG_SPOT=20.0, BG_TINT=(0.26, 1.12, 1.36), SPOT_SIG=380.0, BG_DIAG=0.75,
    SHADOW_K=0.55, SHADOW_SOFT=3.5, SUN=(0.40, 0.66, -0.62), WALL_Y=0.46, ROD_COL=(96, 128, 142),
    RAIL_DIP=0.06, TURNTABLE_PROPS=False,
    BALL_COLS=((8, 70, 130), (40, 200, 220), (220, 255, 255)),
    SWIRL_COLS=[(10, 62, 170), (30, 150, 220), (130, 244, 236), (16, 92, 200), (214, 255, 250), (12, 120, 176)],
    BALL2_COLS=[(8, 128, 112), (40, 220, 180), (196, 255, 226), (10, 96, 130), (120, 244, 206), (16, 160, 150)],
    BLOCK_ORDER=("aglass", "apuck"))}
AQUA = A.theme == "aqua"
if AQUA: CAM_DIST = 3.5     # closer, like the reference: bigger glass and marble
JOINT_ORDERS = (("xylo", "metalplate"), ("aglass", "apuck"))   # themes whose two balls are planned together
if not A.theme:
    import random
    A.theme = random.choice(list(THEMES)); print(f"Theme (random): {A.theme}"); AQUA = A.theme == "aqua"
if A.theme not in THEMES: sys.exit(f"ERROR: unknown theme '{A.theme}' (choose from: {', '.join(THEMES)})")
for _n, _t in THEMES.items(): assert _t.keys() == THEMES["studio"].keys(), f"theme '{_n}' is missing or has extra settings: {sorted(_t.keys() ^ THEMES['studio'].keys())}"
globals().update(THEMES[A.theme])
assert all(f in BLOCKS for f in INSTRUMENT_BLOCKS), f"INSTRUMENT_BLOCKS names an unknown block family: {set(INSTRUMENT_BLOCKS) - set(BLOCKS)}"
if A.ball: BALL_STYLE = A.ball
