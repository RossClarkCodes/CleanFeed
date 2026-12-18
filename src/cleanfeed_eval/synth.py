"""Deterministic synthetic hockey-broadcast generator with exact, per-pixel ground truth.

Model
-----
* A wide *world panorama* of a rink side is rendered once per (frame size, seed): crowd behind
  glass (reflection streaks, thin stanchions), a red cap rail, the white board face, a yellow
  kick plate and the ice (gradient, board shadow, red/blue lines, face-off circles). The board
  band follows a smooth curve (corner on the left, gentler on the right) and its height varies
  with depth, like the perspective of a real broadcast camera.
* The board face is textured from a *board-coordinate* texture (u along the board, v across).
  The clean texture is off-white with a lighting gradient, faint panel seams, scuffs and noise.
  Advertisements are painted into a copy of the same texture (same lighting/noise), so the ad
  and clean renders differ *only* where an advertisement pixel is visible. Ads can be static,
  scrolling or colour-cycling, and the whole set can rotate at given points in the sequence.
* Each frame of a wide shot is the world seen through a world->frame homography (pan, zoom and
  a small projective term). Fast pans add horizontal motion blur to the background.
* Foreground (players in dark/red/white jerseys, striped officials, 2-4 px sticks, puck, goal
  net with semi-transparent mesh, near-side glass stanchions) is drawn in frame space on top of
  *both* renders with identical alpha compositing (4x supersampled, optional motion blur).
* Hard cuts go to another wide position or to non-rink close-ups / crowd shots, whose correct
  output is the untouched input (no board, no ads).

Ground truth per frame (``SynthFrame``)
---------------------------------------
``frame_ads`` (pipeline input), ``frame_clean`` (ideal output: clean board + identical
foreground), ``board_mask`` (board face coverage > 0.5, *including* pixels hidden by foreground,
plus any pixel where motion blur smears ad content past that edge),
``ad_mask`` (pixels where the ad render differs from the clean render before foreground is
composited, so it also includes ad pixels hidden by foreground), ``fg_alpha`` (accumulated
foreground alpha), ``fg_mask`` (fg_alpha > 0.02), ``fg_instances`` (uint16 id of the top-most
object whose own alpha > 0.02, else 0) and ``objects`` (id -> kind/thin flag) plus shot
metadata. Invariants (enforced by unit tests): ``frame_clean == frame_ads`` outside ``ad_mask``,
``ad_mask`` is inside ``board_mask``, close-up frames have empty board and ad masks.

Everything is a pure function of (scenario, size, n_frames, seed).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

GENERATOR_VERSION = "1.0"
FG_ALPHA_THRESHOLD = 0.02
THIN_KINDS = frozenset({"stick", "puck", "glass_stanchion"})

# ----------------------------------------------------------------------------- palette (BGR)
BOARD_ALBEDO = (204, 211, 215)  # vertical face: greyer than the ice (reference ~180-215)
RAIL_RED = (42, 36, 170)
KICK_YELLOW = (44, 190, 224)
ICE_NEAR_BOARDS = (228, 224, 218)
ICE_FAR = (247, 244, 240)
ICE_RED = (58, 52, 196)
ICE_BLUE = (168, 96, 36)
GLASS_TINT = (206, 212, 210)
STANCHION_COL = (198, 201, 199)

# Board-relative vertical layout, in units of the board-face height (v = 0 top, 1 bottom).
V_GLASS_TOP = -1.95
V_RAIL_TOP = -0.16
V_KICK_END = 1.25  # kick plate ~25% of the white face height (reference still)

# Invented words only (never real brands).
AD_WORDS = (
    "ZENTRAQ", "NORDVIKA", "KALOOMI", "BRISKADO", "VELMORAX", "QUINTEXA", "PLUVIO", "TRAVENKO",
    "GLIMMRO", "FENNOVA", "ORBALUX", "SKARPIO", "DRELLOX", "MOXIVA", "TUNDRIQ", "HALVERO",
    "PRYSMO", "CORVELLA", "LUMETTA", "ZOBRINA", "KVARTO", "BELLUMO",
)
SIGN_WORDS = ("GO GO GO", "LOUDER!", "MY TEAM", "HI MOM", "BIG GOAL")
AD_BG = (
    (150, 70, 10), (30, 30, 190), (40, 140, 30), (20, 120, 235), (40, 40, 40), (120, 30, 110),
    (170, 140, 20), (20, 180, 230), (90, 40, 20),
)
AD_INK = ((160, 70, 10), (30, 30, 200), (30, 30, 30), (60, 140, 20), (20, 110, 230))
FONTS = (cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_TRIPLEX)

TEAMS = {
    "red": dict(jersey=(36, 30, 165), trim=(236, 236, 236), pants=(30, 30, 36), helmet=(36, 30, 160),
                glove=(30, 30, 40), socks=(36, 30, 165)),
    "white": dict(jersey=(238, 238, 236), trim=(150, 70, 20), pants=(140, 66, 22), helmet=(242, 242, 242),
                  glove=(140, 66, 22), socks=(238, 238, 236)),
    "white_red": dict(jersey=(240, 240, 240), trim=(40, 40, 190), pants=(36, 32, 170),
                      helmet=(238, 238, 238), glove=(36, 32, 170), socks=(240, 240, 240)),
    "black": dict(jersey=(40, 38, 38), trim=(40, 170, 225), pants=(30, 30, 30), helmet=(40, 40, 40),
                  glove=(36, 36, 36), socks=(40, 38, 38)),
    "official": dict(jersey=(240, 240, 240), trim=(20, 20, 20), pants=(24, 24, 24), helmet=(24, 24, 24),
                     glove=(24, 24, 24), socks=(24, 24, 24)),
}
SKIN = ((150, 172, 214), (112, 142, 190), (80, 104, 146), (170, 190, 225))
STICK_COLS = ((26, 26, 26), (58, 58, 62), (196, 200, 204), (40, 80, 150))


# ----------------------------------------------------------------------------- scenarios
CamKey = tuple[float, float, float, float]  # (t in [0,1], x fraction of travel, zoom, board row fraction)


@dataclass(frozen=True)
class ShotSpec:
    """One continuous camera shot. ``kind``: "wide", "closeup_player" or "closeup_crowd"."""

    kind: str
    frames: int
    cam: tuple[CamKey, ...] = ((0.0, 0.5, 1.0, 0.30),)
    players_ice: int = 4
    players_boards: int = 1
    officials: int = 1
    pucks: int = 1
    flying_pucks: int = 0
    raised_sticks: int = 0
    lateral_sticks: int = 0
    fast_players: int = 0
    net: bool = False
    stanchions: bool = False
    jerseys: str = "mixed"  # "mixed" | "white"
    battle_x: float | None = None  # cluster board players around this x fraction of the view

    @property
    def shot_type(self) -> str:
        return "wide" if self.kind == "wide" else "closeup"


@dataclass(frozen=True)
class Scenario:
    name: str
    shots: tuple[ShotSpec, ...]
    animated_ads: bool = False
    ad_rotations: tuple[float, ...] = ()  # fractions of the sequence where every ad changes
    description: str = ""

    @property
    def default_frames(self) -> int:
        return sum(s.frames for s in self.shots)


def _pan(x0: float, x1: float, z: float = 1.0, bf: float = 0.30) -> tuple[CamKey, ...]:
    return ((0.0, x0, z, bf), (1.0, x1, z, bf))


_FAST = ((0.0, 0.20, 0.9, 0.30), (0.10, 0.20, 0.9, 0.30), (0.50, 0.80, 0.9, 0.30),
         (0.60, 0.80, 0.9, 0.30), (0.90, 0.45, 0.9, 0.32), (1.0, 0.45, 0.9, 0.32))
_ZOOM = ((0.0, 0.50, 0.8, 0.32), (0.45, 0.56, 1.7, 0.36), (0.75, 0.56, 1.7, 0.36), (1.0, 0.48, 1.0, 0.30))


def _build_scenarios() -> dict[str, Scenario]:
    W = "wide"
    battle = dict(players_boards=5, players_ice=2, raised_sticks=2, lateral_sticks=1, net=True,
                  battle_x=0.45)
    thin = dict(players_boards=3, players_ice=3, raised_sticks=3, lateral_sticks=2, pucks=2,
                flying_pucks=3, stanchions=True)
    white = dict(jerseys="white", players_boards=3, players_ice=4, raised_sticks=1)
    sc = [
        Scenario("static", (ShotSpec(W, 90, ((0.0, 0.45, 1.0, 0.30),)),),
                 description="locked-off wide camera, players moving, static ads"),
        Scenario("slow_pan", (ShotSpec(W, 120, _pan(0.30, 0.52)),), description="slow pan (~2 px/frame)"),
        Scenario("fast_pan", (ShotSpec(W, 90, _FAST, fast_players=2),),
                 description="whip pans with background motion blur, fast skaters"),
        Scenario("zoom", (ShotSpec(W, 90, _ZOOM),), description="zoom in to 1.7x and back with drift"),
        Scenario("cuts", (
            ShotSpec(W, 30, ((0.0, 0.45, 1.0, 0.30),)),
            ShotSpec(W, 30, _pan(0.06, 0.10, 1.0, 0.28)),
            ShotSpec("closeup_player", 20),
            ShotSpec(W, 30, _pan(0.50, 0.56)),
            ShotSpec("closeup_crowd", 15),
            ShotSpec(W, 25, ((0.0, 0.85, 1.1, 0.30),)),
        ), description="hard cuts: wide->wide (other position), wide->close-up, wide->crowd"),
        Scenario("ad_rotation", (ShotSpec(W, 90, _pan(0.40, 0.46)),), ad_rotations=(0.5,),
                 description="every ad changes at mid-sequence"),
        Scenario("animated_ads", (ShotSpec(W, 90, _pan(0.35, 0.42)),), animated_ads=True,
                 description="scrolling and colour-cycling ad panels"),
        Scenario("board_battle", (ShotSpec(W, 90, _pan(0.22, 0.28), **battle),),
                 description="crowded players pressed on the boards, sticks over the board face, net"),
        Scenario("white_jerseys", (ShotSpec(W, 90, _pan(0.50, 0.56), **white),),
                 description="white jerseys and white helmets against the white boards"),
        Scenario("thin_objects", (ShotSpec(W, 90, _pan(0.60, 0.66), **thin),),
                 description="many sticks crossing the board face, flying pucks, near-glass stanchions"),
        Scenario("closeup_only", (
            ShotSpec("closeup_player", 20), ShotSpec("closeup_crowd", 20), ShotSpec("closeup_player", 20),
        ), description="non-rink shots only: output must be the untouched input"),
        Scenario("mixed", (
            ShotSpec(W, 70, _pan(0.30, 0.45)),
            ShotSpec(W, 50, _FAST, fast_players=2),
            ShotSpec(W, 50, _ZOOM),
            ShotSpec("closeup_player", 25),
            ShotSpec(W, 60, _pan(0.22, 0.27), **battle),
            ShotSpec("closeup_crowd", 20),
            ShotSpec(W, 60, _pan(0.50, 0.56), **white),
            ShotSpec(W, 60, _pan(0.62, 0.68), **thin),
            ShotSpec(W, 40, _pan(0.04, 0.12, 1.0, 0.28)),
            ShotSpec("closeup_player", 20),
            ShotSpec(W, 70, ((0.0, 0.40, 1.0, 0.30),), fast_players=3),
            ShotSpec(W, 75, _pan(0.72, 0.55, 1.1, 0.30)),
        ), animated_ads=True, ad_rotations=(0.45, 0.85),
            description="long continuous sequence combining every other scenario"),
    ]
    return {s.name: s for s in sc}


SCENARIOS: dict[str, Scenario] = _build_scenarios()


def scenario_names() -> list[str]:
    return list(SCENARIOS)


def get_scenario(name: str | Scenario) -> Scenario:
    if isinstance(name, Scenario):
        return name
    try:
        return SCENARIOS[name]
    except KeyError:
        raise KeyError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}") from None


def allocate_shot_lengths(scenario: Scenario, n_frames: int | None, min_len: int = 14) -> list[int]:
    """Scale shot lengths to ``n_frames`` (exact). Shots keep >= ``min_len`` frames when possible;
    if ``n_frames`` is too small for every shot, trailing shots are dropped/truncated."""
    base = [s.frames for s in scenario.shots]
    if n_frames is None:
        return base
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    total = sum(base)
    lens = [max(min_len, round(b * n_frames / total)) for b in base]
    diff = n_frames - sum(lens)
    if diff > 0:
        lens[int(np.argmax(lens))] += diff
    else:
        for i in np.argsort(lens)[::-1]:  # shrink longest shots first
            take = min(-diff, lens[i] - min_len)
            lens[i] -= take
            diff += take
            if diff == 0:
                break
    out, acc = [], 0
    for n in lens:
        if acc >= n_frames:
            break
        n = min(n, n_frames - acc)
        out.append(n)
        acc += n
    return out


# ----------------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class FgObject:
    id: int
    kind: str  # player | official | stick | puck | net | glass_stanchion
    thin: bool  # <= 4 px wide structure (sticks, puck, stanchions)


@dataclass
class SynthFrame:
    index: int
    frame_ads: np.ndarray       # BGR uint8: pipeline input
    frame_clean: np.ndarray     # BGR uint8: ideal output
    board_mask: np.ndarray      # uint8 0/255, board face incl. pixels under foreground
    ad_mask: np.ndarray         # uint8 0/255, ads != clean before foreground composite
    fg_mask: np.ndarray         # uint8 0/255, fg_alpha > 0.02
    fg_alpha: np.ndarray        # float32 accumulated foreground alpha
    fg_instances: np.ndarray    # uint16 top-most object id (0 = none)
    objects: dict[int, FgObject]
    shot_id: int
    shot_type: str              # "wide" | "closeup"
    is_cut: bool                # first frame of a shot other than the first one
    frame_in_shot: int
    homography: np.ndarray | None  # world -> frame (wide shots)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- world
@dataclass
class RinkWorld:
    W: int
    H: int
    Ww: int
    Hw: int
    h0: float
    top: np.ndarray       # (Ww,) board-face top edge y
    hgt: np.ndarray       # (Ww,) board-face height
    u_board: np.ndarray   # (Ww,) position along the board in base units
    k: float              # texels per base unit
    Hb: int
    Lb: int
    bg: np.ndarray        # (Hw, Ww, 3) uint8, world without the board face
    geo: np.ndarray       # (Hw, Ww, 3) float32: texture U, texture V, face coverage
    board_albedo: np.ndarray  # (Hb, Lb, 3) uint8
    light: np.ndarray     # (Hb, Lb, 1) float32 multiplicative lighting
    noise: np.ndarray     # (Hb, Lb, 1) float32 additive static texture noise
    clean_tex: np.ndarray  # (Hb, Lb, 3) uint8

    def top_at(self, x: float) -> float:
        return float(np.interp(x, np.arange(self.Ww) + 0.5, self.top))

    def hgt_at(self, x: float) -> float:
        return float(np.interp(x, np.arange(self.Ww) + 0.5, self.hgt))

    def board_bottom(self, x: float) -> float:
        """World y of the bottom of the kick plate (where the ice starts)."""
        return self.top_at(x) + V_KICK_END * self.hgt_at(x)

    def lit(self, albedo: np.ndarray, u0: int = 0, u1: int | None = None) -> np.ndarray:
        u1 = self.Lb if u1 is None else u1
        out = albedo.astype(np.float32) * self.light[:, u0:u1] + self.noise[:, u0:u1] + 0.5
        return np.clip(out, 0, 255).astype(np.uint8)


def _crowd_texture(rng: np.random.Generator, h: int, w: int, unit: float, blur: float = 0.6) -> np.ndarray:
    """Cluttered seated crowd: rows of jersey-coloured blocks with heads, darker seat backs."""
    pitch = max(3.0, unit * 0.42)
    cellw = max(2.0, unit * 0.30)
    R, C = int(h / pitch) + 2, int(w / cellw) + 2
    pal = np.array([(40, 34, 160), (34, 28, 110), (38, 36, 42), (196, 196, 200), (90, 52, 34),
                    (100, 100, 106), (62, 70, 120), (60, 80, 110), (70, 96, 70), (140, 140, 150)],
                   np.uint8)
    prob = np.array([0.27, 0.15, 0.24, 0.07, 0.06, 0.07, 0.05, 0.04, 0.02, 0.03])
    cells = pal[rng.choice(len(pal), size=(R, C), p=prob / prob.sum())]
    body = cv2.resize(cells, (int(C * cellw), int(R * pitch)), interpolation=cv2.INTER_NEAREST)
    img = np.ascontiguousarray(body[:h, :w])
    rad = max(1, int(round(unit * 0.10)))
    skins = np.array(SKIN + ((40, 40, 50), (30, 60, 90)), np.uint8)
    for r in range(R):
        yc = int(r * pitch + 0.20 * pitch)
        if yc >= h:
            break
        present = rng.random(C) < 0.82
        jit = rng.uniform(-0.25, 0.25, C) * cellw
        cols = rng.integers(0, len(skins), C)
        for c in np.flatnonzero(present):
            xc = int((c + 0.5) * cellw + jit[c])
            cv2.circle(img, (xc, yc), rad, tuple(int(v) for v in skins[cols[c]]), -1, cv2.LINE_8)
    yy = (np.arange(h, dtype=np.float32) % pitch) / pitch
    shade = np.where(yy > 0.78, 0.62, 1.0).astype(np.float32)
    shade *= np.linspace(0.72, 1.0, h, dtype=np.float32)
    out = img.astype(np.float32) * shade[:, None, None]
    out = cv2.GaussianBlur(out, (0, 0), max(blur, 0.22 * cellw))
    out += rng.normal(0, 5.0, out.shape[:2]).astype(np.float32)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _blend(img: np.ndarray, layer, a: np.ndarray) -> np.ndarray:
    a3 = a[..., None]
    return img * (1.0 - a3) + np.asarray(layer, np.float32) * a3


@functools.lru_cache(maxsize=3)
def get_world(W: int, H: int, seed: int = 0) -> RinkWorld:
    """Build (and cache) the world panorama for a frame size. Treat the result as read-only."""
    rng = np.random.default_rng([seed, W, H, 17])
    Ww, Hw = 3 * W, int(round(2.4 * H))
    x = np.arange(Ww, dtype=np.float64) + 0.5
    xl, xr = 0.26 * Ww, 0.90 * Ww
    sl = np.clip((xl - x) / xl, 0, 1) ** 2
    sr = np.clip((x - xr) / (Ww - xr), 0, 1) ** 2
    h0 = 0.026 * Hw
    top = Hw * (0.34 + 0.20 * sl + 0.06 * sr) - 0.012 * Hw * (x / Ww)
    hgt = h0 * (1 + 1.3 * sl + 0.5 * sr)
    du = (h0 / hgt) * (1 + 2.0 * sl + 0.8 * sr)
    u_board = np.cumsum(du) - 0.5 * du[0]
    Hb = int(np.clip(round(1.5 * h0), 24, 160))
    k = Hb / h0
    Lb = int(math.ceil(u_board[-1] * k)) + 4

    # --- board texture (board coordinates)
    alb = np.empty((Hb, Lb, 3), np.uint8)
    alb[:] = BOARD_ALBEDO
    seam_p = int(round(2.6 * Hb))
    for s in range(seam_p // 2, Lb, seam_p):
        alb[:, s] = (alb[:, s].astype(np.float32) * 0.91).astype(np.uint8)
        if s + 1 < Lb:
            alb[:, s + 1] = np.minimum(255, alb[:, s + 1].astype(np.int32) + 4).astype(np.uint8)
    scuff = alb.copy()
    for _ in range(max(4, Lb // (2 * Hb))):
        u0 = int(rng.uniform(0, Lb))
        v0 = int(rng.uniform(0.55, 0.95) * Hb)
        ln = int(rng.uniform(0.2, 1.0) * Hb)
        cv2.line(scuff, (u0, v0), (u0 + ln, v0 + int(rng.uniform(-0.1, 0.1) * Hb)), (120, 120, 124),
                 1, cv2.LINE_AA)
    alb = cv2.addWeighted(alb, 0.8, scuff, 0.2, 0)
    vn = (np.arange(Hb, dtype=np.float32) + 0.5) / Hb
    vgrad = 1.035 - 0.085 * vn + 0.025 * np.exp(-vn / 0.07)
    uu = np.arange(Lb, dtype=np.float32)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    ugrad = 1 + 0.035 * np.sin(2 * np.pi * uu / (19 * Hb) + p1) + 0.02 * np.sin(2 * np.pi * uu / (6.1 * Hb) + p2)
    light = (vgrad[:, None] * ugrad[None, :])[..., None].astype(np.float32)
    noise = cv2.GaussianBlur(rng.normal(0, 2.4, (Hb, Lb)).astype(np.float32), (0, 0), 0.7)[..., None]
    clean_tex = np.clip(alb.astype(np.float32) * light + noise + 0.5, 0, 255).astype(np.uint8)

    # --- crowd texture in (u, v) so that rows follow the board curve
    vmin = float(np.min(-top / hgt)) - 0.5
    Hc = int(math.ceil((V_RAIL_TOP - vmin) * h0)) + 4
    Wc = int(math.ceil(u_board[-1])) + 4
    crowd_tex = _crowd_texture(rng, Hc, Wc, h0)

    # --- ice markings (world space)
    marks_r = np.zeros((Hw, Ww), np.uint8)
    marks_b = np.zeros((Hw, Ww), np.uint8)
    xv, yv = 0.55 * Ww, -1.2 * Hw
    lw = max(1, int(round(0.32 * h0)))
    for xf, tgt in ((0.40, marks_b), (0.62, marks_r), (0.83, marks_b)):
        xt = xf * Ww
        yt = float(np.interp(xt, x, top + V_KICK_END * hgt))
        xb = xt + (xt - xv) * (Hw - yt) / (yt - yv)
        cv2.line(tgt, (int(xt), int(yt)), (int(xb), Hw), 255, lw, cv2.LINE_AA)
    cw = max(1, int(round(0.07 * h0)))
    for cxf, cyf, ax, ay in ((0.30, 0.66, 0.13, 0.09), (0.74, 0.72, 0.15, 0.10)):
        cv2.ellipse(marks_r, (int(cxf * Ww), int(cyf * Hw)), (int(ax * Ww), int(ay * Hw)), 0, 0, 360, 255, cw,
                    cv2.LINE_AA)
    xs = np.arange(Ww, dtype=np.float32) + 0.5
    ys_all = np.arange(Hw, dtype=np.float32) + 0.5

    # --- glass stanchions along u (1-D per x), in world pixels
    st_p = 4.2 * h0
    dd = np.abs(u_board / st_p - np.round(u_board / st_p)) * st_p / du  # distance in world px
    st_w = max(1.2, 0.07 * h0)
    st_alpha = np.clip(st_w / 2 - dd + 0.5, 0, 1).astype(np.float32)

    bg = np.empty((Hw, Ww, 3), np.uint8)
    geo = np.empty((Hw, Ww, 3), np.float32)
    topf, hgtf = top.astype(np.float32), hgt.astype(np.float32)
    ub = u_board.astype(np.float32)
    for y0 in range(0, Hw, 256):
        y1 = min(Hw, y0 + 256)
        Y = ys_all[y0:y1, None]
        v = (Y - topf[None]) / hgtf[None]

        def dpx(e, v=v):
            return np.clip((v - e) * hgtf[None] + 0.5, 0.0, 1.0)

        mapx = np.broadcast_to(ub[None], v.shape).astype(np.float32)
        mapy = ((v - vmin) * h0).astype(np.float32)
        img = cv2.remap(crowd_tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        # glass over crowd: tint, diagonal reflection streaks, top edge highlight, stanchions
        refl = 26.0 * np.clip(np.sin(2 * np.pi * (xs[None] + 0.7 * Y) / (7.0 * h0)), 0, 1) ** 6
        glass = img * 0.80 + np.array(GLASS_TINT, np.float32) * 0.20 + refl[..., None]
        edge = np.clip(1.0 - np.abs((v - V_GLASS_TOP) * hgtf[None]), 0, 1)
        glass += 45.0 * edge[..., None]
        glass = _blend(glass, STANCHION_COL, st_alpha[None].repeat(v.shape[0], 0) * 0.9)
        img = img *(1 - dpx(V_GLASS_TOP)[..., None]) + glass * dpx(V_GLASS_TOP)[..., None]
        # cap rail (lighter at the top)
        rs = np.clip((v - V_RAIL_TOP) / (-V_RAIL_TOP), 0, 1)[..., None]
        rail = np.array(RAIL_RED, np.float32) * (1.25 - 0.35 * rs)
        img = img * (1 - dpx(V_RAIL_TOP)[..., None]) + rail * dpx(V_RAIL_TOP)[..., None]
        # kick plate (starts mid-face so that both face edges blend with the right neighbour)
        ks = np.clip((v - 1.0) / (V_KICK_END - 1.0), 0, 1)[..., None]
        kick = np.array(KICK_YELLOW, np.float32) * (1.05 - 0.18 * ks)
        a_k = dpx(0.5)
        img = img * (1 - a_k[..., None]) + kick * a_k[..., None]
        # ice: gradient, board shadow, markings, faint noise
        dist = np.clip((v - V_KICK_END) * hgtf[None], 0, None)
        t = np.clip(dist / (0.5 * Hw), 0, 1)[..., None]
        ice = np.array(ICE_NEAR_BOARDS, np.float32) * (1 - t) + np.array(ICE_FAR, np.float32) * t
        ice *= (1 - 0.10 * np.exp(-dist / (0.25 * h0)))[..., None]
        ice = _blend(ice, ICE_RED, marks_r[y0:y1].astype(np.float32) / 255 * 0.85)
        ice = _blend(ice, ICE_BLUE, marks_b[y0:y1].astype(np.float32) / 255 * 0.85)
        ice += rng.normal(0, 1.0, v.shape).astype(np.float32)[..., None]
        a_i = dpx(V_KICK_END)
        img = img * (1 - a_i[..., None]) + ice * a_i[..., None]
        bg[y0:y1] = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        geo[y0:y1, :, 0] = mapx * k
        geo[y0:y1, :, 1] = v * Hb - 0.5
        geo[y0:y1, :, 2] = dpx(0.0) * (1 - dpx(1.0))
    return RinkWorld(W, H, Ww, Hw, h0, top, hgt, u_board, k, Hb, Lb, bg, geo, alb, light, noise, clean_tex)


# ----------------------------------------------------------------------------- advertisements
@dataclass
class _Panel:
    u0: int
    u1: int
    kind: str  # solid | white | logo
    bg: tuple
    ink: tuple
    accent: tuple
    word: str
    font: int
    anim: str | None = None  # None | "scroll" | "cycle"
    hue0: int = 0
    speed: float = 1.0


def _fit_text(word: str, font: int, w: float, h: float, frac_h: float = 0.58):
    (tw, th), _ = cv2.getTextSize(word, font, 1.0, 2)
    scale = max(0.2, min(frac_h * h / th, 0.86 * w / tw))
    thick = max(1, int(round(scale * 2.0)))
    (tw, th), _ = cv2.getTextSize(word, font, scale, thick)
    return scale, thick, tw, th


def _paint_panel(roi: np.ndarray, p: _Panel, t: int) -> None:
    """Paint panel ``p`` into ``roi`` (full board height x panel width, board albedo beneath)."""
    Hb, w = roi.shape[:2]
    v0 = max(1, int(round(0.07 * Hb)))
    v1 = Hb - v0
    ph = v1 - v0
    bg = p.bg
    if p.anim == "cycle":
        hsv = np.uint8([[[(p.hue0 + 3 * t) % 180, 200, 190]]])
        bg = tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    if p.kind != "white":
        roi[v0:v1, 1:w - 1] = bg
    x_text0 = 2
    if p.kind == "logo":
        r = int(ph * 0.36)
        cx = int(0.08 * w + r)
        cv2.circle(roi, (cx, Hb // 2), r, p.accent, -1, cv2.LINE_AA)
        cv2.circle(roi, (cx, Hb // 2), max(1, r // 2), bg, -1, cv2.LINE_AA)
        x_text0 = cx + r + 2
    elif p.kind == "white":
        r = int(ph * 0.30)
        cx = int(0.05 * w + r)
        pts = np.array([[cx - r, Hb // 2 + r], [cx, Hb // 2 - r], [cx + r, Hb // 2 + r]], np.int32)
        cv2.fillPoly(roi, [pts], p.accent, cv2.LINE_AA)
        x_text0 = cx + r + 3
    avail = w - x_text0 - 2
    if avail < 6:
        return
    scale, thick, tw, th = _fit_text(p.word, p.font, avail, ph)
    yb = Hb // 2 + th // 2
    if p.anim == "scroll":
        span = avail + tw
        xt = x_text0 + avail - int((t * p.speed) % span)
        sub = roi[:, x_text0:w - 2]
        cv2.putText(sub, p.word, (xt - x_text0, yb), p.font, scale, p.ink, thick, cv2.LINE_AA)
    else:
        xt = x_text0 + (avail - tw) // 2
        cv2.putText(roi, p.word, (xt, yb), p.font, scale, p.ink, thick, cv2.LINE_AA)


class AdSet:
    """One rotation's worth of ads painted on the board texture."""

    def __init__(self, world: RinkWorld, rng: np.random.Generator, animated: bool):
        self.world = world
        Hb, Lb = world.Hb, world.Lb
        panels: list[_Panel] = []
        u = int(rng.uniform(0.3, 1.5) * Hb)
        while u < Lb - 3 * Hb:
            w = int(rng.uniform(3.0, 7.0) * Hb)
            kind = str(rng.choice(["solid", "white", "logo"], p=[0.42, 0.33, 0.25]))
            bg = AD_BG[int(rng.integers(len(AD_BG)))]
            lum = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2]
            ink = (245, 245, 245) if lum < 140 else (25, 25, 25)
            if kind == "white":
                ink = AD_INK[int(rng.integers(len(AD_INK)))]
            accent = AD_BG[int(rng.integers(len(AD_BG)))] if kind == "white" else (40, 210, 240)
            panels.append(_Panel(u, min(Lb - 2, u + w), kind, bg, ink, accent,
                                 str(rng.choice(AD_WORDS)), int(rng.choice(FONTS))))
            u += w + int(rng.uniform(0.3, 2.5) * Hb)
        if animated and panels:
            n_anim = max(2, len(panels) // 4)
            for i in rng.choice(len(panels), size=min(n_anim, len(panels)), replace=False):
                p = panels[int(i)]
                p.anim = "scroll" if rng.random() < 0.5 else "cycle"
                p.kind = "solid"
                p.hue0 = int(rng.integers(0, 180))
                p.speed = float(rng.uniform(0.6, 1.6)) * Hb / 24
                p.ink = (245, 245, 245)
        self.panels = panels
        alb = world.board_albedo.copy()
        for p in panels:
            if p.anim is None:
                _paint_panel(alb[:, p.u0:p.u1], p, 0)
        self.static_tex = world.lit(alb)
        self.animated = [p for p in panels if p.anim]

    def texture(self, t: int) -> np.ndarray:
        if not self.animated:
            return self.static_tex
        tex = self.static_tex.copy()
        for p in self.animated:
            roi = self.world.board_albedo[:, p.u0:p.u1].copy()
            _paint_panel(roi, p, t)
            tex[:, p.u0:p.u1] = self.world.lit(roi, p.u0, p.u1)
        return tex


# ----------------------------------------------------------------------------- camera
def camera_homography(world: RinkWorld, cx: float, cy: float, z: float) -> np.ndarray:
    """World -> frame homography: translate, small pan-dependent projective term, zoom, centre."""
    W, H = world.W, world.H
    pan = float(np.clip((cx - world.Ww / 2) / (world.Ww / 2), -1, 1))
    px = 0.10 * pan / (W / z)
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    P = np.array([[1, 0, 0], [0, 1, 0], [px, 0, 1]], np.float64)
    S = np.diag([z, z, 1.0])
    T2 = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1]], np.float64)
    return T2 @ S @ P @ T1


def _smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def camera_at(world: RinkWorld, keys: tuple[CamKey, ...], t: float) -> tuple[float, float, float]:
    """Interpolate camera keyframes at normalised time t; returns world (cx, cy, zoom)."""
    if len(keys) == 1 or t <= keys[0][0]:
        _, xf, z, bf = keys[0]
    elif t >= keys[-1][0]:
        _, xf, z, bf = keys[-1]
    else:
        for a, b in zip(keys[:-1], keys[1:], strict=True):
            if a[0] <= t <= b[0]:
                s = _smooth((t - a[0]) / max(1e-9, b[0] - a[0]))
                xf, z, bf = (a[i] + (b[i] - a[i]) * s for i in (1, 2, 3))
                break
    W, H = world.W, world.H
    lo = W / (2 * z) * 1.08
    hi = world.Ww - lo
    cx = lo + xf * (hi - lo)
    cy = world.top_at(cx) + (0.5 - bf) * H / z
    cy = float(np.clip(cy, H / (2 * z) * 1.02, world.Hw - H / (2 * z) * 1.02))
    return cx, cy, z


def project(Hm: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = Hm @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


# ----------------------------------------------------------------------------- sprites
@dataclass
class Sprite:
    id: int
    kind: str
    thin: bool
    depth: float
    x0: int
    y0: int
    col: np.ndarray    # (h, w, 3) float32 straight colour
    alpha: np.ndarray  # (h, w) float32


def _prim_bounds(prims) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for p in prims:
        if p[0] == "poly":
            xs += list(p[1][:, 0])
            ys += list(p[1][:, 1])
        elif p[0] == "line":
            m = p[2] / 2 + 1
            xs += [p[1][0][0] - m, p[1][0][0] + m, p[1][1][0] - m, p[1][1][0] + m]
            ys += [p[1][0][1] - m, p[1][0][1] + m, p[1][1][1] - m, p[1][1][1] + m]
        elif p[0] == "ellipse":
            r = max(p[2]) + 1
            xs += [p[1][0] - r, p[1][0] + r]
            ys += [p[1][1] - r, p[1][1] + r]
        elif p[0] == "text":
            xs += [p[1][0], p[1][0] + p[3] * len(p[2])]
            ys += [p[1][1] - p[3] * 1.2, p[1][1] + p[3] * 0.3]
    return min(xs), min(ys), max(xs), max(ys)


def render_sprite(prims, oid: int, kind: str, depth: float, ss: int | None = None,
                  vel: tuple[float, float] = (0.0, 0.0)) -> Sprite | None:
    """Rasterise primitives (frame coordinates) at ``ss``x supersampling, then box-downsample so
    alpha is exact area coverage; optionally motion-blur by ``vel`` (px/frame, 0.5 shutter)."""
    if not prims:
        return None
    xa, ya, xb, yb = _prim_bounds(prims)
    if ss is None:
        ss = 4 if (yb - ya) < 120 else 3 if (yb - ya) < 260 else 2
    x0, y0 = int(math.floor(xa)) - 2, int(math.floor(ya)) - 2
    w, h = int(math.ceil(xb)) + 2 - x0, int(math.ceil(yb)) + 2 - y0
    if w <= 0 or h <= 0 or w * h > 4_000_000:
        return None
    col = np.zeros((h * ss, w * ss, 3), np.uint8)
    alp = np.zeros((h * ss, w * ss), np.uint8)

    def P(pt):
        return (int(round((pt[0] - x0) * ss)), int(round((pt[1] - y0) * ss)))

    for p in prims:
        a = int(round(255 * p[-1]))
        c = tuple(int(v) for v in p[-2])
        if p[0] == "poly":
            pts = np.array([P(q) for q in p[1]], np.int32)
            cv2.fillPoly(col, [pts], c)
            cv2.fillPoly(alp, [pts], a)
        elif p[0] == "line":
            t = max(1, int(round(p[2] * ss)))
            cv2.line(col, P(p[1][0]), P(p[1][1]), c, t)
            cv2.line(alp, P(p[1][0]), P(p[1][1]), a, t)
        elif p[0] == "ellipse":
            ax = (max(1, int(round(p[2][0] * ss))), max(1, int(round(p[2][1] * ss))))
            cv2.ellipse(col, P(p[1]), ax, p[3], 0, 360, c, -1)
            cv2.ellipse(alp, P(p[1]), ax, p[3], 0, 360, a, -1)
        elif p[0] == "text":
            (_, th), _ = cv2.getTextSize(p[2], cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            sc = p[3] * ss / th
            tk = max(1, int(round(sc * 2)))
            cv2.putText(col, p[2], P(p[1]), cv2.FONT_HERSHEY_SIMPLEX, sc, c, tk)
            cv2.putText(alp, p[2], P(p[1]), cv2.FONT_HERSHEY_SIMPLEX, sc, a, tk)
    af = alp.astype(np.float32) / 255.0
    prem = cv2.resize(col.astype(np.float32) * af[..., None], (w, h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(af, (w, h), interpolation=cv2.INTER_AREA)
    speed = math.hypot(*vel)
    if speed > 2.0:
        kern = _motion_kernel(vel[0], vel[1])
        pad = kern.shape[0] // 2 + 1
        prem = cv2.copyMakeBorder(prem, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        alpha = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        prem = cv2.filter2D(prem, -1, kern, borderType=cv2.BORDER_CONSTANT)
        alpha = cv2.filter2D(alpha, -1, kern, borderType=cv2.BORDER_CONSTANT)
        x0 -= pad
        y0 -= pad
    alpha = np.clip(alpha, 0, 1)
    alpha[alpha < 1e-3] = 0
    colf = prem / np.maximum(alpha, 1e-3)[..., None]
    return Sprite(oid, kind, kind in THIN_KINDS, depth, x0, y0, np.clip(colf, 0, 255), alpha)


def _motion_kernel(vx: float, vy: float, shutter: float = 0.5) -> np.ndarray:
    L = math.hypot(vx, vy) * shutter
    n = max(3, int(math.ceil(L)) | 1)
    k = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2
    ux, uy = vx / max(1e-9, math.hypot(vx, vy)), vy / max(1e-9, math.hypot(vx, vy))
    for s in np.linspace(-0.5, 0.5, 8 * n):
        px, py = c + s * L * ux, c + s * L * uy
        ix, iy = int(math.floor(px)), int(math.floor(py))
        fx, fy = px - ix, py - iy
        k[iy, ix] += (1 - fx) * (1 - fy)
        k[iy, ix + 1] += fx * (1 - fy)
        k[iy + 1, ix] += (1 - fx) * fy
        k[iy + 1, ix + 1] += fx * fy
    return k / k.sum()


def player_prims(fx: float, fy: float, Hp: float, st: dict, facing: int, phase: float,
                 stick_mode: str, skin: tuple, stick_col: tuple, number: int | None,
                 official: bool = False):
    """Primitives for a skater (feet at (fx, fy), height Hp px) and, separately, their stick."""
    f = facing
    s = math.sin(phase)

    def P(lx, ly):
        return (fx + lx * Hp, fy + ly * Hp)

    lean = 0.06 * f
    pr: list = []
    for sgn, hx in ((-1, -0.055), (1, 0.055)):
        footx = sgn * 0.07 + sgn * 0.07 * s
        knee = ((footx + hx) / 2 + 0.06 * f, -0.25)
        pr.append(("line", (P(hx + 0.02 * f, -0.46), P(*knee)), 0.105 * Hp, st["pants"], 1.0))
        pr.append(("line", (P(*knee), P(footx + 0.01 * f, -0.05)), 0.075 * Hp, st["socks"], 1.0))
        pr.append(("ellipse", P(footx + 0.03 * f, -0.03), (0.085 * Hp, 0.032 * Hp), 0, (24, 24, 24), 1.0))
        pr.append(("line", (P(footx - 0.05, -0.004), P(footx + 0.09, -0.004)), max(1.0, 0.012 * Hp),
                   (188, 190, 192), 1.0))
    sh = 0.02 * f
    pr.append(("poly", np.array([P(-0.125 + sh, -0.50), P(0.125 + sh, -0.50), P(0.135 + sh, -0.33),
                                 P(-0.135 + sh, -0.33)]), st["pants"], 1.0))
    pr.append(("poly", np.array([P(-0.12 + sh, -0.49), P(0.12 + sh, -0.49), P(0.15 + lean, -0.79),
                                 P(-0.15 + lean, -0.79)]), st["jersey"], 1.0))
    pr.append(("ellipse", P(lean, -0.775), (0.16 * Hp, 0.055 * Hp), 0, st["jersey"], 1.0))
    if official:
        for xo in np.arange(-0.11, 0.12, 0.045):
            pr.append(("line", (P(xo + sh, -0.49), P(xo * 1.2 + lean, -0.80)), 0.022 * Hp, (22, 22, 22), 1.0))
    else:
        for yo in (-0.545, -0.585):
            pr.append(("line", (P(-0.125 + sh, yo), P(0.125 + sh, yo)), 0.018 * Hp, st["trim"], 1.0))
    hand1 = (0.22 * f + lean * 0.5, -0.53)
    hand2 = (0.10 * f, -0.60)
    for shx, elb, hand in (((lean + 0.10 * f), (lean + 0.17 * f, -0.64), hand1),
                           ((lean - 0.08 * f), (lean + 0.02 * f, -0.66), hand2)):
        pr.append(("line", (P(shx, -0.76), P(*elb)), 0.07 * Hp, st["jersey"], 1.0))
        pr.append(("line", (P(*elb), P(*hand)), 0.065 * Hp, st["jersey"], 1.0))
        pr.append(("ellipse", P(*hand), (0.04 * Hp, 0.04 * Hp), 0, st["glove"], 1.0))
    if official:
        pr.append(("line", (P(lean + 0.11 * f, -0.73), P(lean + 0.14 * f, -0.69)), 0.075 * Hp, (0, 120, 255),
                   1.0))
    pr.append(("ellipse", P(lean + 0.02 * f, -0.875), (0.062 * Hp, 0.068 * Hp), 0, st["helmet"], 1.0))
    pr.append(("ellipse", P(lean + 0.055 * f, -0.855), (0.03 * Hp, 0.038 * Hp), 0, skin, 1.0))
    if number is not None and Hp >= 50 and not official:
        pr.append(("text", P(-0.07 + sh, -0.61), str(number), 0.10 * Hp, st["trim"], 1.0))
    stick: list = []
    if stick_mode != "none" and not official:
        thick = float(np.clip(0.022 * Hp, 2.0, 4.0))
        blade = float(np.clip(0.03 * Hp, 2.0, 4.0))
        h = P(*hand1)
        if stick_mode == "raised":
            heel, toe = P(0.42 * f + lean, -1.05), P(0.52 * f + lean, -1.10)
        elif stick_mode == "lateral":
            heel, toe = P(0.78 * f, -0.33), P(0.88 * f, -0.30)
        else:
            heel, toe = P(0.52 * f, -0.015), P(0.64 * f, -0.01)
        stick.append(("line", (h, heel), thick, stick_col, 1.0))
        stick.append(("line", (heel, toe), blade, stick_col, 1.0))
    return pr, stick


def net_prims(fx: float, fy: float, Hn: float, facing: int):
    """Goal net seen from the side/front: red posts, white base, semi-transparent mesh."""
    f = facing

    def P(lx, ly):
        return (fx + lx * Hn, fy + ly * Hn)

    pr: list = []
    mesh_a = 0.55
    lw = max(1.0, 0.025 * Hn)
    # back frame (further from camera, appears higher/narrower)
    bl, br, bt = P(-0.55 + 0.25 * f, -0.30), P(0.55 + 0.25 * f, -0.30), -0.95
    for i in range(9):  # vertical mesh lines across the opening and the side
        a = i / 8
        xb = P(-0.75 + 1.5 * a, 0)[0]
        xk = bl[0] + (br[0] - bl[0]) * a
        pr.append(("line", ((xb, fy), (xk, P(0, bt)[1])), lw, (232, 232, 232), mesh_a))
    for j in range(1, 7):
        b = j / 7
        y = fy + (P(0, -1.0)[1] - fy) * b
        pr.append(("line", ((P(-0.75, 0)[0], y), (P(0.75, 0)[0], y)), lw, (232, 232, 232), mesh_a))
    post = max(2.0, 0.055 * Hn)
    red = (32, 32, 205)
    pr.append(("line", (P(-0.75, 0), P(-0.75, -1.0)), post, red, 1.0))
    pr.append(("line", (P(0.75, 0), P(0.75, -1.0)), post, red, 1.0))
    pr.append(("line", (P(-0.75, -1.0), P(0.75, -1.0)), post, red, 1.0))
    pr.append(("line", (P(-0.75, -1.0), (bl[0], P(0, bt)[1])), post * 0.8, red, 1.0))
    pr.append(("line", (P(0.75, -1.0), (br[0], P(0, bt)[1])), post * 0.8, red, 1.0))
    pr.append(("line", (P(-0.75, 0), P(0.75, 0)), post * 1.2, (236, 236, 236), 1.0))
    return pr


# ----------------------------------------------------------------------------- wide-shot actors
@dataclass
class _Actor:
    kind: str
    id: int
    stick_id: int
    x0: float
    y0: float
    vx: float
    amp: float
    freq: float
    phase: float
    on_boards: bool
    team: str
    facing: int
    stick_mode: str
    skin: tuple
    stick_col: tuple
    number: int
    flying: bool = False
    x_lo: float = 0.0
    x_hi: float = 0.0
    depth_off: float = 0.0

    def x_at(self, f: int) -> float:
        x = self.x0 + self.vx * f + self.amp * math.sin(self.freq * f + self.phase)
        if self.flying:  # wrap within the shot's view range
            span = max(1.0, self.x_hi - self.x_lo)
            x = self.x_lo + (x - self.x_lo) % span
        return x

    def y_at(self, world: RinkWorld, f: int) -> float:
        x = self.x_at(f)
        if self.flying:
            return world.top_at(x) + self.y0 * world.hgt_at(x)
        if self.on_boards:
            return world.board_bottom(x) + 0.03 * world.hgt_at(x)
        return world.board_bottom(x) + self.y0 * world.hgt_at(x) + 0.3 * world.hgt_at(x) * math.sin(
            0.5 * self.freq * f + self.phase)


def _spawn_actors(world: RinkWorld, spec: ShotSpec, cams: list, rng: np.random.Generator,
                  id_base: int) -> list[_Actor]:
    W = world.W
    lefts = [cx - W / (2 * z) for cx, _, z in cams]
    rights = [cx + W / (2 * z) for cx, _, z in cams]
    lo, hi = min(lefts), max(rights)
    vw = hi - lo
    sc = W / 640.0
    actors: list[_Actor] = []
    nid = [id_base + 1]

    def new_id():
        nid[0] += 1
        return nid[0] - 1

    if spec.jerseys == "white":
        teams = ["white", "white_red"]
    else:
        teams = [str(t) for t in rng.choice([["red", "white"], ["black", "white"], ["red", "white_red"],
                                              ["black", "red"]])]
    n_players = spec.players_boards + spec.players_ice + spec.fast_players
    modes = ["ice"] * n_players
    order = list(range(n_players))
    for i in order[: spec.raised_sticks]:
        modes[i] = "raised"
    for i in order[spec.raised_sticks: spec.raised_sticks + spec.lateral_sticks]:
        modes[i] = "lateral"
    for i in range(n_players):
        on_boards = i < spec.players_boards
        fast = i >= spec.players_boards + spec.players_ice
        if on_boards and spec.battle_x is not None:
            x0 = lo + vw * (spec.battle_x + rng.uniform(-0.12, 0.12))
        else:
            x0 = lo + vw * rng.uniform(0.08, 0.92)
        amp = (rng.uniform(0.18, 0.28) * W) if fast else rng.uniform(0.01, 0.06) * W
        freq = rng.uniform(0.05, 0.07) if fast else rng.uniform(0.02, 0.06)
        team = teams[i % 2]
        actors.append(_Actor(
            "player", new_id(), new_id(), x0, rng.uniform(0.3, 3.0), rng.uniform(-0.6, 0.6) * sc, amp, freq,
            rng.uniform(0, 2 * np.pi), on_boards, team, int(rng.choice([-1, 1])), modes[i],
            SKIN[int(rng.integers(len(SKIN)))], STICK_COLS[int(rng.integers(len(STICK_COLS)))],
            int(rng.integers(2, 99))))
    for _ in range(spec.officials):
        actors.append(_Actor("official", new_id(), 0, lo + vw * rng.uniform(0.15, 0.85), rng.uniform(1.0, 3.5),
                             rng.uniform(-0.4, 0.4) * sc, rng.uniform(0.01, 0.04) * W, rng.uniform(0.02, 0.05),
                             rng.uniform(0, 2 * np.pi), False, "official", int(rng.choice([-1, 1])), "none",
                             SKIN[int(rng.integers(len(SKIN)))], (0, 0, 0), 0))
    for _ in range(spec.pucks):
        actors.append(_Actor("puck", new_id(), 0, lo + vw * rng.uniform(0.2, 0.8), rng.uniform(0.3, 2.5),
                             rng.uniform(-3, 3) * sc, rng.uniform(0.02, 0.1) * W, rng.uniform(0.03, 0.08),
                             rng.uniform(0, 2 * np.pi), False, "", 1, "none", (0, 0, 0), (0, 0, 0), 0))
    for _ in range(spec.flying_pucks):
        a = _Actor("puck", new_id(), 0, lo + vw * rng.uniform(0, 1), rng.uniform(0.2, 0.8),
                   float(rng.choice([-1, 1]) * rng.uniform(9, 15) * sc), 0.0, 0.0, 0.0, False, "", 1, "none",
                   (0, 0, 0), (0, 0, 0), 0, flying=True, x_lo=lo, x_hi=hi)
        actors.append(a)
    if spec.net:
        x0 = lo + vw * (0.25 if spec.battle_x is None else max(0.1, spec.battle_x - 0.25))
        actors.append(_Actor("net", new_id(), 0, x0, 0.35, 0.0, 0.0, 0.0, 0.0, False, "", 1, "none",
                             (0, 0, 0), (0, 0, 0), 0))
    return actors


def _actor_sprites(world: RinkWorld, a: _Actor, Hm: np.ndarray, Hm_prev: np.ndarray, f: int) -> list[Sprite]:
    x, y = a.x_at(f), a.y_at(world, f)
    xp, yp = a.x_at(max(0, f - 1)), a.y_at(world, max(0, f - 1))
    fx, fy = project(Hm, x, y)
    px, py = project(Hm_prev, xp, yp)
    vel = (fx - px, fy - py) if f > 0 else (0.0, 0.0)
    hb = world.hgt_at(x)
    depth = 1 + 1.6 * (y - world.board_bottom(x)) / world.Hw
    W, H = world.W, world.H
    if a.kind in ("player", "official"):
        hw = 2.1 * hb * depth
        _, hy = project(Hm, x, y - hw)
        Hp = fy - hy
        if fx < -Hp or fx > W + Hp or fy < 0 or hy > H:
            return []
        facing = a.facing if abs(vel[0]) < 1.0 else (1 if vel[0] > 0 else -1)
        body, stick = player_prims(fx, fy, Hp, TEAMS[a.team], facing, 0.25 * f + a.phase, a.stick_mode,
                                   a.skin, a.stick_col, a.number, official=a.kind == "official")
        out = [render_sprite(body, a.id, a.kind, y, vel=vel)]
        if stick:
            out.append(render_sprite(stick, a.stick_id, "stick", y + 1e-3, vel=vel))
        return [s for s in out if s is not None]
    if a.kind == "puck":
        hbf = abs(project(Hm, x, y - hb)[1] - fy)
        prim = [("ellipse", (fx, fy), (max(1.4, 0.05 * hbf), max(0.9, 0.022 * hbf)), 0, (14, 14, 14), 1.0)]
        if not (-10 < fx < W + 10 and -10 < fy < H + 10):
            return []
        d = world.board_bottom(x) if a.flying else y
        s = render_sprite(prim, a.id, "puck", d + 2e-3, ss=4, vel=vel)
        return [s] if s is not None else []
    if a.kind == "net":
        hw = 1.15 * hb * depth
        _, hy = project(Hm, x, y - hw)
        Hn = fy - hy
        if fx < -2 * Hn or fx > W + 2 * Hn:
            return []
        s = render_sprite(net_prims(fx, fy, Hn, 1), a.id, "net", y, vel=vel)
        return [s] if s is not None else []
    return []


def _stanchion_sprites(world: RinkWorld, cx: float, z: float, cx_prev: float, id_base: int) -> list[Sprite]:
    W, H = world.W, world.H
    spacing = 0.55 * W
    par = 1.6
    out = []
    thick = max(2.0, 0.004 * W)
    for k in range(int(world.Ww * par / spacing) + 2):
        xn = k * spacing
        xf = W / 2 + (xn - cx) * z * par
        if -10 <= xf <= W + 10:
            vel = ((cx_prev - cx) * z * par, 0.0)
            prim = [("line", ((xf, H * 1.02), (xf, H * 0.04)), thick, STANCHION_COL, 0.85),
                    ("line", ((xf + thick * 0.3, H * 1.02), (xf + thick * 0.3, H * 0.04)), 1.0, (240, 240, 240),
                     0.9)]
            s = render_sprite(prim, id_base + 200 + k, "glass_stanchion", 1e12, ss=4, vel=vel)
            if s is not None:
                out.append(s)
    return out


def composite_sprites(ads: np.ndarray, clean: np.ndarray, sprites: list[Sprite]):
    """Alpha-composite sprites (in depth order) onto both renders; returns alpha, instances, objects."""
    H, W = ads.shape[:2]
    acc = np.zeros((H, W), np.float32)
    inst = np.zeros((H, W), np.uint16)
    objects: dict[int, FgObject] = {}
    for s in sorted(sprites, key=lambda s: s.depth):
        h, w = s.alpha.shape
        fx0, fy0 = max(0, s.x0), max(0, s.y0)
        fx1, fy1 = min(W, s.x0 + w), min(H, s.y0 + h)
        if fx1 <= fx0 or fy1 <= fy0:
            continue
        a = s.alpha[fy0 - s.y0:fy1 - s.y0, fx0 - s.x0:fx1 - s.x0]
        if not np.any(a > 0):
            continue
        c = s.col[fy0 - s.y0:fy1 - s.y0, fx0 - s.x0:fx1 - s.x0]
        a3 = a[..., None]
        for fr in (ads, clean):
            r = fr[fy0:fy1, fx0:fx1]
            r[...] = np.clip(r.astype(np.float32) * (1 - a3) + c * a3 + 0.5, 0, 255).astype(np.uint8)
        acc_r = acc[fy0:fy1, fx0:fx1]
        acc_r[...] = 1 - (1 - acc_r) * (1 - a)
        m = a > FG_ALPHA_THRESHOLD
        if m.any():
            inst[fy0:fy1, fx0:fx1][m] = s.id
            objects[s.id] = FgObject(s.id, s.kind, s.thin)
    present = set(np.unique(inst).tolist()) - {0}
    objects = {k: v for k, v in objects.items() if k in present}
    return acc, inst, objects


# ----------------------------------------------------------------------------- frame renderers
def render_wide_background(world: RinkWorld, Hm: np.ndarray, ads_tex: np.ndarray, blur_len: int = 0):
    """Background (no foreground) ad and clean renders + board coverage for one homography."""
    W, H = world.W, world.H
    bg = cv2.warpPerspective(world.bg, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    geo = cv2.warpPerspective(world.geo, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cov = np.ascontiguousarray(geo[..., 2])
    ads, clean = bg.copy(), bg
    rows = np.flatnonzero(cov.max(axis=1) > 1e-4)
    if rows.size:
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        mx = np.ascontiguousarray(geo[r0:r1, :, 0])
        my = np.ascontiguousarray(geo[r0:r1, :, 1])
        c = cov[r0:r1, :, None]
        b = bg[r0:r1].astype(np.float32) * (1 - c)
        clean = bg.copy()
        for dst, tex in ((ads, ads_tex), (clean, world.clean_tex)):
            t = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dst[r0:r1] = np.clip(b + t.astype(np.float32) * c + 0.5, 0, 255).astype(np.uint8)
    if blur_len >= 2:
        k = (int(blur_len), 1)
        ads, clean, cov = cv2.blur(ads, k), cv2.blur(clean, k), cv2.blur(cov, k)
    return ads, clean, cov


def _closeup_canvas(rng: np.random.Generator, W: int, H: int, subtype: str, id_base: int):
    pw, ph = int(0.12 * W) + 4, int(0.12 * H) + 4
    Wc, Hc = W + 2 * pw, H + 2 * ph
    if subtype == "player":
        bgimg = _crowd_texture(rng, Hc, Wc, 0.30 * H, blur=0.012 * W)
        wall = int(Hc * rng.uniform(0.62, 0.75))
        bgimg[wall:] = (bgimg[wall:].astype(np.float32) * 0.25 + np.array((48, 44, 44)) * 0.75).astype(np.uint8)
    else:
        bgimg = _crowd_texture(rng, Hc, Wc, 0.20 * H, blur=0.8)
        sw, sh = int(rng.uniform(0.22, 0.32) * W), int(rng.uniform(0.14, 0.2) * H)
        sx, sy = int(rng.uniform(0.1, 0.6) * Wc), int(rng.uniform(0.15, 0.55) * Hc)
        cv2.rectangle(bgimg, (sx, sy), (sx + sw, sy + sh), (236, 238, 240), -1, cv2.LINE_AA)
        cv2.rectangle(bgimg, (sx, sy), (sx + sw, sy + sh), (60, 60, 60), max(1, sh // 30), cv2.LINE_AA)
        word = str(rng.choice(SIGN_WORDS))
        scale, thick, tw, th = _fit_text(word, cv2.FONT_HERSHEY_DUPLEX, sw * 0.9, sh * 0.8)
        cv2.putText(bgimg, word, (sx + (sw - tw) // 2, sy + sh // 2 + th // 2), cv2.FONT_HERSHEY_DUPLEX, scale,
                    (36, 32, 190), thick, cv2.LINE_AA)
    ads = bgimg.copy()
    clean = bgimg.copy()
    sprites = []
    if subtype == "player":
        team = str(rng.choice(list(t for t in TEAMS if t != "official")))
        Hp = 1.9 * H
        fx = Wc * rng.uniform(0.38, 0.62)
        body, _ = player_prims(fx, Hc + 0.72 * H, Hp, TEAMS[team], int(rng.choice([-1, 1])), 0.0, "none",
                               SKIN[int(rng.integers(len(SKIN)))], (0, 0, 0), int(rng.integers(2, 99)))
        s = render_sprite(body, id_base + 1, "player", 0.0, ss=2)
        if s is not None:
            sprites.append(s)
    acc, inst, objects = composite_sprites(ads, clean, sprites)
    drift = (rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.2))
    return ads, acc, inst, objects, (pw, ph), drift


# ----------------------------------------------------------------------------- the generator
class SyntheticBroadcast:
    """Iterable deterministic synthetic broadcast.

    >>> seq = SyntheticBroadcast("mixed", size=(640, 360), n_frames=120, seed=0)
    >>> for gt in seq: ...
    """

    def __init__(self, scenario: str | Scenario, size: tuple[int, int] = (640, 360), n_frames: int | None = None,
                 seed: int = 0):
        self.scenario = get_scenario(scenario)
        self.W, self.H = int(size[0]), int(size[1])
        if self.W < 64 or self.H < 36:
            raise ValueError("frame size too small (min 64x36)")
        self.seed = int(seed)
        self.shot_lengths = allocate_shot_lengths(self.scenario, n_frames)
        self.n_frames = sum(self.shot_lengths)
        self.rotation_frames = sorted({int(round(fr * self.n_frames)) for fr in self.scenario.ad_rotations})
        self._adsets: dict[int, AdSet] = {}

    def __len__(self) -> int:
        return self.n_frames

    @property
    def world(self) -> RinkWorld:
        return get_world(self.W, self.H, self.seed)

    def ad_set_index(self, g: int) -> int:
        return sum(1 for r in self.rotation_frames if r <= g)

    def _adset(self, idx: int) -> AdSet:
        if idx not in self._adsets:
            rng = np.random.default_rng([self.seed, 1000 + idx, self.W, self.H])
            self._adsets[idx] = AdSet(self.world, rng, self.scenario.animated_ads)
        return self._adsets[idx]

    def __iter__(self) -> Iterator[SynthFrame]:
        g = 0
        for shot_id, (spec, n) in enumerate(zip(self.scenario.shots, self.shot_lengths, strict=False)):
            rng = np.random.default_rng([self.seed, shot_id, 7])
            id_base = shot_id * 256
            if spec.kind == "wide":
                yield from self._wide_shot(spec, n, shot_id, g, rng, id_base)
            else:
                yield from self._closeup_shot(spec, n, shot_id, g, rng, id_base)
            g += n

    def frames(self) -> list[SynthFrame]:
        return list(self)

    def _wide_shot(self, spec, n, shot_id, g0, rng, id_base):
        world = self.world
        cams = [camera_at(world, spec.cam, f / max(1, n - 1)) for f in range(n)]
        actors = _spawn_actors(world, spec, cams, rng, id_base)
        Hs = [camera_homography(world, *c) for c in cams]
        for f in range(n):
            g = g0 + f
            cx, cy, z = cams[f]
            Hm = Hs[f]
            Hp = Hs[max(0, f - 1)]
            pan = (cx - cams[max(0, f - 1)][0]) * z
            blur = int(round(abs(pan) * 0.5)) if abs(pan) >= 4 else 0
            ads_idx = self.ad_set_index(g)
            ads_tex = self._adset(ads_idx).texture(g)
            ads, clean, cov = render_wide_background(world, Hm, ads_tex, blur)
            ad_mask = np.any(ads != clean, axis=2)
            sprites: list[Sprite] = []
            for a in actors:
                sprites += _actor_sprites(world, a, Hm, Hp, f)
            if spec.stanchions:
                sprites += _stanchion_sprites(world, cx, z, cams[max(0, f - 1)][0], id_base)
            acc, inst, objects = composite_sprites(ads, clean, sprites)
            yield SynthFrame(
                index=g, frame_ads=ads, frame_clean=clean,
                board_mask=(((cov > 0.5) | ad_mask) * 255).astype(np.uint8), ad_mask=(ad_mask * 255).astype(np.uint8),
                fg_mask=((acc > FG_ALPHA_THRESHOLD) * 255).astype(np.uint8), fg_alpha=acc, fg_instances=inst,
                objects=objects, shot_id=shot_id, shot_type="wide", is_cut=(f == 0 and shot_id > 0),
                frame_in_shot=f, homography=Hm,
                meta=dict(scenario=self.scenario.name, shot_kind=spec.kind, camera=(cx, cy, z),
                          pan_px_per_frame=pan, blur_len=blur, ad_set=ads_idx),
            )

    def _closeup_shot(self, spec, n, shot_id, g0, rng, id_base):
        W, H = self.W, self.H
        sub = "player" if spec.kind == "closeup_player" else "crowd"
        canvas, acc_c, inst_c, objects_c, (pw, ph), (dx, dy) = _closeup_canvas(rng, W, H, sub, id_base)
        zeros = np.zeros((H, W), np.uint8)
        for f in range(n):
            ox = int(np.clip(round(pw + dx * f), 0, 2 * pw))
            oy = int(np.clip(round(ph + dy * f), 0, 2 * ph))
            ads = np.ascontiguousarray(canvas[oy:oy + H, ox:ox + W])
            acc = np.ascontiguousarray(acc_c[oy:oy + H, ox:ox + W])
            inst = np.ascontiguousarray(inst_c[oy:oy + H, ox:ox + W])
            present = set(np.unique(inst).tolist()) - {0}
            yield SynthFrame(
                index=g0 + f, frame_ads=ads, frame_clean=ads.copy(), board_mask=zeros.copy(),
                ad_mask=zeros.copy(), fg_mask=((acc > FG_ALPHA_THRESHOLD) * 255).astype(np.uint8), fg_alpha=acc,
                fg_instances=inst, objects={k: v for k, v in objects_c.items() if k in present},
                shot_id=shot_id, shot_type="closeup", is_cut=(f == 0 and shot_id > 0), frame_in_shot=f,
                homography=None,
                meta=dict(scenario=self.scenario.name, shot_kind=spec.kind, camera=None, pan_px_per_frame=dx,
                          blur_len=0, ad_set=self.ad_set_index(g0 + f)),
            )


def generate(scenario: str | Scenario, size: tuple[int, int] = (640, 360), n_frames: int | None = None,
             seed: int = 0) -> Iterator[SynthFrame]:
    """Convenience wrapper: iterate the frames of a scenario."""
    return iter(SyntheticBroadcast(scenario, size, n_frames, seed))


def parse_size(s: str) -> tuple[int, int]:
    w, _, h = s.lower().partition("x")
    return int(w), int(h)
