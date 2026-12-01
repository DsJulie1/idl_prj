# -*- coding: utf-8 -*-
"""
Procedural models of the two breads used on the real HumanEgo rig.

* ``croissant``  the straight rolled croissant of the human demos and the robot
                 rollouts: ~7 chevron bands, glossy golden-orange egg wash, pale
                 yellow dough in the grooves, tips resting on the table.
* ``bun``        the laminated danish loaf of the bimanual rollouts: blunt oval
                 loaf, diagonal folds across the dome, white sugar crystals on top.

Held-out evaluation breads (never in the human training videos; ``sampling.py`` bread_type):

* ``brioche``    round brioche / dinner roll, glossy mahogany dome    8.0 x 7.4 x 5.6 cm
* ``baguette``   petit baguette with four diagonal grignes           20 x 5.6 x 4.6 cm
* ``bagel``      mini sesame bagel, a torus (``topology="torus"``)   7.6 x 7.6 x 3.2 cm

Each bread is a closed tube over (s, theta): s in [0, 1] runs along the length,
theta around the cross-section (theta = 0 under the bread, so the UV seam is
hidden). The same surface function gives

  * a dense textured visual mesh (UV = (s, theta / 2pi)) with base-colour,
    roughness and normal maps painted in the same (s, theta) space, and
  * a coarse closed surface for the MuJoCo flex (soft-body collision geometry).

Sizes are bounding boxes in metres (length x width x height), measured from the
released dataset (croissant) and from the real rollout video against the
24.5 cm plate (bun).
"""
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

TAU = 2.0 * np.pi


# ----------------------------------------------------------------------------- noise
def _value_noise(shape, cells, rng, octaves=4, persistence=0.55):
    """Tileable-in-u fBm value noise on a (H, W) grid; cells = coarse cell count along W."""
    H, W = shape
    out = np.zeros(shape)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        cw = max(2, int(cells * 2 ** o))
        ch = max(2, int(round(cw * H / W)))
        g = rng.random((ch + 1, cw + 1))
        g[:, -1] = g[:, 0]          # wrap along u
        g[-1, :] = g[0, :]          # and along v (theta wraps)
        yy = np.linspace(0, ch, H, endpoint=False)
        xx = np.linspace(0, cw, W, endpoint=False)
        y0 = yy.astype(int); x0 = xx.astype(int)
        fy = (yy - y0)[:, None]; fx = (xx - x0)[None, :]
        fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp
        amp *= persistence
    return out / tot


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _srgb(c):
    return np.asarray(c, dtype=np.float64) / 255.0


# ----------------------------------------------------------------------------- spec
@dataclass
class BreadSpec:
    name: str
    size: Tuple[float, float, float]            # bounding box L x W x H (m)
    half_width: Callable                         # s -> half width (unitless, max 1)
    half_height: Callable                        # s -> top half height (unitless, max 1)
    bottom: float                                # bottom half-height as a fraction of the top
    n_top: float                                 # cross-section superellipse exponent (top)
    n_bot: float                                 # (bottom: large = flat)
    spine_y: Callable                            # s -> lateral bow (unitless, x W/2)
    relief: Callable                             # (s, theta) -> radial relief (fraction, <= 0 grooves)
    paint: Callable                              # (s, theta, rng) -> rgb, rough, height (texture space)
    topology: str = "tube"                       # "tube" (closed tube along x) | "torus" (ring around z: bagel)
    ring: Tuple[float, float] = (0.0, 0.0)       # torus only: (tube centre-line radius, tube radial half width), m


def _section(sp: BreadSpec, s, th, with_relief=True):
    """Surface points (N, 3) for parameter arrays s, th (unscaled: x in [-1, 1])."""
    s = np.asarray(s, float); th = np.asarray(th, float)
    hw = sp.half_width(s); hh = sp.half_height(s)
    c, sn = np.cos(th), np.sin(th)
    # theta = 0 is the bottom: y ~ sin, z ~ -cos
    y = np.sign(sn) * np.abs(sn) ** (2.0 / sp.n_top)
    zc = -c
    up = zc >= 0
    z = np.where(up, np.abs(zc) ** (2.0 / sp.n_top), -np.abs(zc) ** (2.0 / sp.n_bot))
    yb = np.sign(sn) * np.abs(sn) ** (2.0 / np.where(up, sp.n_top, sp.n_bot))
    y = np.where(up, y, yb)
    r = 1.0 + (sp.relief(s, th) if with_relief else 0.0)
    rz_bot = hh * sp.bottom
    zc_line = rz_bot                         # every section rests on the table (z = 0)
    X = 2.0 * s - 1.0
    Y = sp.spine_y(s) + hw * y * r
    Z = zc_line + np.where(up, hh, rz_bot) * z * np.where(up, r, 1.0)
    return np.stack([X, Y, Z], -1)


def _scale_to_box(V, size):
    lo, hi = V.min(0), V.max(0)
    V = (V - (lo + hi) / 2) / (hi - lo) * np.asarray(size)
    return V


def tube_mesh(sp: BreadSpec, ns: int, nt: int, with_relief=True, size=None):
    """Closed tube: (ns - 1) interior rings + 2 tip vertices. Returns V, F, UV, (s, th) per vertex."""
    s = np.linspace(0, 1, ns + 1)[1:-1]
    # cluster rings toward the tips so the rounded ends are resolved
    s = 0.5 - 0.5 * np.cos(np.pi * s)
    th = np.linspace(0, TAU, nt, endpoint=False)
    S, T = np.meshgrid(s, th, indexing="ij")
    P = _section(sp, S.ravel(), T.ravel(), with_relief).reshape(len(s), nt, 3)
    # tips: centre of the last ring pushed slightly outward
    def tip(ring, ds):
        c = ring.mean(0)
        return c + np.array([ds, 0, 0])
    gap = (P[1, :, 0].mean() - P[0, :, 0].mean())
    t0 = tip(P[0], -0.6 * gap); t1 = tip(P[-1], 0.6 * gap)
    V = np.concatenate([P.reshape(-1, 3), t0[None], t1[None]])
    n_r = len(s)
    F = []
    idx = lambda i, j: i * nt + (j % nt)
    for i in range(n_r - 1):
        for j in range(nt):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)
            F += [[a, c, b], [b, c, d]]
    i0, i1 = n_r * nt, n_r * nt + 1
    for j in range(nt):
        F.append([i0, idx(0, j), idx(0, j + 1)])
        F.append([i1, idx(n_r - 1, j + 1), idx(n_r - 1, j)])
    F = np.asarray(F, np.int64)
    ST = np.concatenate([np.stack([S.ravel(), T.ravel()], -1), [[0.0, 0.0], [1.0, 0.0]]])
    if size is not None:
        V = _scale_to_box(V, size)
    # outward winding check (volume must be positive)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if vol < 0:
        F = F[:, [0, 2, 1]]
    return V, F, ST


def uv_mesh(sp: BreadSpec, ns: int, nt: int, size):
    """Visual mesh with a UV seam column duplicated at theta = 2pi and per-ring tip fans."""
    s = np.linspace(0, 1, ns + 1)[1:-1]
    s = 0.5 - 0.5 * np.cos(np.pi * s)
    th = np.linspace(0, TAU, nt + 1)                      # seam duplicated
    S, T = np.meshgrid(s, th, indexing="ij")
    P = _section(sp, S.ravel(), T.ravel()).reshape(len(s), nt + 1, 3)
    gap = (P[1, :, 0].mean() - P[0, :, 0].mean())
    tips = [P[0, :-1].mean(0) + [-0.6 * gap, 0, 0], P[-1, :-1].mean(0) + [0.6 * gap, 0, 0]]
    n_r = len(s); W = nt + 1
    V = [P.reshape(-1, 3)]; UV = [np.stack([S.ravel(), T.ravel() / TAU], -1)]
    F = []
    idx = lambda i, j: i * W + j
    for i in range(n_r - 1):
        for j in range(nt):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j), idx(i + 1, j + 1)
            F += [[a, c, b], [b, c, d]]
    base = n_r * W
    # one tip vertex per segment so UVs do not smear
    tv, tuv = [], []
    for k, (ring, su) in enumerate([(0, 0.0), (n_r - 1, 1.0)]):
        for j in range(nt):
            tv.append(tips[k]); tuv.append([su, (j + 0.5) / nt])
            t = base + k * nt + j
            if k == 0:
                F.append([t, idx(ring, j), idx(ring, j + 1)])
            else:
                F.append([t, idx(ring, j + 1), idx(ring, j)])
    V = np.concatenate(V + [np.asarray(tv)]); UV = np.concatenate(UV + [np.asarray(tuv)])
    F = np.asarray(F, np.int64)
    # scale with the SAME transform as the relief-free collision tube would use: use own bbox
    V = _scale_to_box(V, size)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if vol < 0:
        F = F[:, [0, 2, 1]]
    return V, F, UV


def paint_textures(sp: BreadSpec, W=1536, H=2048, seed=0):
    """Base colour (sRGB uint8), roughness (uint8) and tangent-space normal map (uint8)."""
    rng = np.random.default_rng(seed)
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    S, TH = np.meshgrid(u, v * TAU)                     # (H, W)
    rgb, rough, height = sp.paint(S, TH, rng)
    # relief also shades the albedo slightly (cavity) and enters the height map
    rel = sp.relief(S, TH)
    height = height + 6.0 * rel
    # normal map from the height field (texel units -> tangent space, u along s, v around)
    gy, gx = np.gradient(height)
    strength = 2.2
    n = np.stack([-gx * strength * W / 512, -gy * strength * H / 256, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nrm = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
    col = (np.clip(rgb, 0, 1) ** (1 / 1.0) * 255).astype(np.uint8)
    rgh = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    return col, rgh, nrm


# ----------------------------------------------------------------------------- croissant
def _croissant() -> BreadSpec:
    N_HALF = 3.3          # bands from the centre to each tip (~7 in total)
    TILT = 0.28           # chevron: grooves lean toward the centre on top
    A = 0.16              # groove depth (fraction of the local radius)

    def band(s, th):
        d = np.abs(2 * s - 1)                        # 0 centre .. 1 tip
        top = np.clip(-np.cos(th), 0, 1)             # 1 on top, 0 at the sides / bottom
        b = N_HALF * d + TILT * top * (0.4 + 1.2 * d) + 0.5
        return b

    def lobe(s, th):
        b = band(s, th)
        f = b - np.floor(b)
        return np.sqrt(np.clip(np.sin(np.pi * f), 0, 1))   # rounded roll, pinched groove

    def groove(s, th):
        return np.clip(1 - lobe(s, th), 0, 1) ** 2.5

    def relief(s, th):
        d = np.abs(2 * s - 1)
        side = np.clip(-np.cos(th) + 0.45, 0, 1)    # grooves fade under the bread
        return -A * (1 - lobe(s, th)) * side * (1 - 0.4 * d ** 3)

    def half_width(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 2.0) ** 0.68 * (1 - 0.12 * x ** 2)

    def half_height(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 1.8) ** 0.85

    def spine_y(s):
        x = 2 * s - 1
        return 0.10 * (1 - x ** 2)                   # gentle bow

    def paint(S, TH, rng):
        H, W = S.shape
        g = groove(S, TH)
        d = np.abs(2 * S - 1)
        top = np.clip(-np.cos(TH), 0, 1)
        n1 = _value_noise((H, W), 10, rng, 5)
        n2 = _value_noise((H, W), 64, rng, 3)
        crest_c = _srgb((214, 120, 34))
        crest_hi = _srgb((236, 156, 52))
        groove_c = _srgb((246, 206, 120))
        under_c = _srgb((222, 160, 80))
        tip_c = _srgb((186, 98, 32))
        t = np.clip(0.55 * top + 0.45 * n1 + 0.15 * (n2 - 0.5), 0, 1)
        col = crest_hi[None, None] * (1 - t[..., None]) + crest_c[None, None] * t[..., None]
        col = col * (1 - g[..., None] * 0.9) + groove_c[None, None] * g[..., None] * 0.9
        under = _smoothstep(0.25, -0.35, -np.cos(TH))       # bottom of the bread
        col = col * (1 - under[..., None]) + under_c[None, None] * under[..., None]
        tipw = 0.55 * _smoothstep(0.80, 1.0, d) * (0.6 + 0.4 * n1)
        col = col * (1 - tipw[..., None]) + tip_c[None, None] * tipw[..., None]
        col *= (0.92 + 0.16 * n2)[..., None]
        rough = 0.32 + 0.25 * g + 0.15 * n2 + 0.2 * under
        flakes = _value_noise((H, W), 180, rng, 2)
        height = 1.5 * n2 + 2.5 * (flakes - 0.5) * (1 - g)
        return col, rough, height

    return BreadSpec("croissant", (0.138, 0.062, 0.050), half_width, half_height,
                     bottom=0.62, n_top=2.0, n_bot=3.2, spine_y=spine_y, relief=relief, paint=paint)


# ----------------------------------------------------------------------------- danish loaf
def _bun() -> BreadSpec:
    N_FOLD = 6.5          # diagonal laminated folds across the dome
    SLANT = 1.4
    A = 0.022

    def fold(s, th):
        top = -np.cos(th)
        b = N_FOLD * s + SLANT * np.sin(th) * np.clip(top + 0.3, 0, 1.3)
        f = b - np.floor(b)
        crest = 0.5 - 0.5 * np.cos(TAU * f)
        return crest, (1 - crest) ** 3

    def relief(s, th):
        _, g = fold(s, th)
        top = np.clip(-np.cos(th) + 0.2, 0, 1)
        x = 2 * s - 1
        return -A * g * top * (1 - x ** 8)

    def half_width(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 2.8) ** (1 / 2.8)

    def half_height(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 3.2) ** (1 / 2.6) * (1 - 0.05 * x ** 2)

    def spine_y(s):
        return 0.0 * s

    def paint(S, TH, rng):
        H, W = S.shape
        crest, g = fold(S, TH)
        top = np.clip(-np.cos(TH), 0, 1)
        x = 2 * S - 1
        n1 = _value_noise((H, W), 8, rng, 5)
        n2 = _value_noise((H, W), 70, rng, 3)
        side_c = _srgb((238, 160, 58))
        top_c = _srgb((200, 108, 30))
        layer_c = _srgb((250, 214, 130))
        under_c = _srgb((228, 170, 90))
        t = np.clip(0.75 * top ** 1.3 + 0.35 * (n1 - 0.5), 0, 1)
        col = side_c[None, None] * (1 - t[..., None]) + top_c[None, None] * t[..., None]
        col = col * (1 - 0.35 * g[..., None]) + layer_c[None, None] * 0.35 * g[..., None]
        under = _smoothstep(0.2, -0.4, -np.cos(TH))
        col = col * (1 - under[..., None]) + under_c[None, None] * under[..., None]
        col *= (0.93 + 0.14 * n2)[..., None]
        rough = 0.3 + 0.2 * g + 0.12 * n2 + 0.25 * under
        height = 1.2 * n2
        # sugar crystals: dense on the dome, on the fold crests, thinning down the sides
        dens = _smoothstep(0.25, 0.85, top) * (0.45 + 0.55 * crest) * (1 - _smoothstep(0.82, 1.0, np.abs(x)))
        n_cr = int(W * H * 0.006)
        cy = rng.integers(0, H, n_cr); cx = rng.integers(0, W, n_cr)
        keep = rng.random(n_cr) < dens[cy, cx]
        cy, cx = cy[keep], cx[keep]
        rad = rng.choice([2.5, 3.5, 4.5], len(cy), p=[0.5, 0.35, 0.15])     # texels (~0.1 mm each)
        bright = 0.8 + 0.2 * rng.random(len(cy))
        sugar = np.zeros((H, W))
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                rr = np.sqrt(dx * dx + dy * dy)
                w = np.clip(1.6 - rr / rad, 0, 1) * bright      # facetted disc with a soft rim
                m = w > 0
                if not m.any():
                    continue
                yy = np.clip(cy[m] + dy, 0, H - 1); xx = (cx[m] + dx) % W
                np.maximum.at(sugar, (yy, xx), w[m])
        sug_c = _srgb((255, 255, 252))
        col = col * (1 - sugar[..., None]) + sug_c[None, None] * sugar[..., None]
        rough = rough * (1 - 0.5 * sugar) + 0.25 * sugar
        height = height + 7.0 * sugar
        return col, rough, height

    return BreadSpec("bun", (0.140, 0.074, 0.060), half_width, half_height,
                     bottom=0.30, n_top=2.7, n_bot=6.0, spine_y=spine_y, relief=relief, paint=paint)


# ----------------------------------------------------------------------------- held-out breads
# Not in the human demos: evaluation-only shapes for generalization tests (sampling.py, bread_type).
# Sizes are typical bakery sizes chosen to fit the parallel grippers (Trossen max opening 8.8 cm):
#   brioche   round brioche / dinner roll, glossy mahogany dome       8.0 x 7.4 x 5.6 cm
#   baguette  petit baguette (demi / sandwich roll), 4 diagonal grignes 20 x 5.6 x 4.6 cm
#   bagel     mini bagel with sesame seeds (a torus; hole 2.2 cm)      7.6 x 7.6 x 3.2 cm
def _stamp_discs(H, W, cy, cx, ry, rx, bright, reach=None):
    """Soft elliptical discs (texel radii ry, rx per disc) stamped into an (H, W) map (wraps in x)."""
    out = np.zeros((H, W))
    ry = np.asarray(ry, float); rx = np.asarray(rx, float)
    Ry = int(np.ceil(ry.max())) + 1; Rx = int(np.ceil(rx.max())) + 1
    for dy in range(-Ry, Ry + 1):
        for dx in range(-Rx, Rx + 1):
            rr = np.sqrt((dy / ry) ** 2 + (dx / rx) ** 2)
            w = np.clip(1.5 - 1.5 * rr, 0, 1) * bright
            m = w > 0
            if not m.any():
                continue
            yy = np.clip(cy[m] + dy, 0, H - 1); xx = (cx[m] + dx) % W
            np.maximum.at(out, (yy, xx), w[m])
    return out


def _brioche() -> BreadSpec:
    def relief(s, th):
        # a faint ring where the dome's glazed top meets the risen side (oven spring)
        top = -np.cos(th)
        return -0.012 * np.exp(-((top - 0.35) / 0.08) ** 2)

    def half_width(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 2.1) ** (1 / 2.1)

    def half_height(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 2.3) ** (1 / 2.0)

    def spine_y(s):
        return 0.0 * s

    def paint(S, TH, rng):
        H, W = S.shape
        top = np.clip(-np.cos(TH), 0, 1)
        n1 = _value_noise((H, W), 8, rng, 5)
        n2 = _value_noise((H, W), 60, rng, 3)
        dome_c = _srgb((122, 56, 18))          # deep egg-washed mahogany
        dome_hi = _srgb((168, 84, 28))
        side_c = _srgb((214, 150, 70))
        under_c = _srgb((232, 196, 132))
        t = np.clip(_smoothstep(0.15, 0.75, top) + 0.25 * (n1 - 0.5), 0, 1)
        col = side_c[None, None] * (1 - t[..., None]) + (dome_c * 0.6 + dome_hi * 0.4)[None, None] * t[..., None]
        hi = np.clip(0.6 * n1 - 0.2, 0, 1) * t
        col = col * (1 - hi[..., None]) + dome_hi[None, None] * hi[..., None]
        under = _smoothstep(0.1, -0.45, -np.cos(TH))
        col = col * (1 - under[..., None]) + under_c[None, None] * under[..., None]
        col *= (0.94 + 0.12 * n2)[..., None]
        rough = 0.22 + 0.15 * n2 + 0.35 * under + 0.1 * (1 - t)
        height = 1.0 * n2
        return col, rough, height

    return BreadSpec("brioche", (0.080, 0.074, 0.056), half_width, half_height,
                     bottom=0.22, n_top=2.2, n_bot=5.0, spine_y=spine_y, relief=relief, paint=paint)


def _baguette() -> BreadSpec:
    N_CUT, A, W_CUT, TILT = 4, 0.10, 0.028, 0.10

    def cut(s, th):
        """Diagonal grignes on top: 1 inside a cut, 0 elsewhere (smooth)."""
        q = np.sin(th)                               # across the top (-1 .. 1)
        top = np.clip(-np.cos(th), 0, 1)
        g = np.zeros_like(np.asarray(s, float))
        for k in range(N_CUT):
            sk = 0.20 + 0.60 * k / (N_CUT - 1)
            d = (s - sk) - TILT * q
            g = np.maximum(g, np.exp(-(d / W_CUT) ** 2) * _smoothstep(0.75, 0.25, np.abs(q)))
        return g * top ** 1.5

    def relief(s, th):
        return -A * cut(s, th)

    def half_width(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 3.0) ** 0.45

    def half_height(s):
        x = 2 * s - 1
        return (1 - np.abs(x) ** 3.0) ** 0.50

    def spine_y(s):
        x = 2 * s - 1
        return 0.04 * (1 - x ** 2)

    def paint(S, TH, rng):
        H, W = S.shape
        g = cut(S, TH)
        top = np.clip(-np.cos(TH), 0, 1)
        x = 2 * S - 1
        n1 = _value_noise((H, W), 12, rng, 5)
        n2 = _value_noise((H, W), 90, rng, 3)
        crust_c = _srgb((196, 128, 56))
        crust_dk = _srgb((150, 88, 34))
        ear_c = _srgb((238, 212, 160))             # the open crumb inside the cuts
        flour_c = _srgb((236, 226, 206))
        t = np.clip(0.5 * top + 0.4 * (n1 - 0.3) + 0.3 * _smoothstep(0.7, 1.0, np.abs(x)), 0, 1)
        col = crust_c[None, None] * (1 - t[..., None]) + crust_dk[None, None] * t[..., None]
        col = col * (1 - g[..., None]) + ear_c[None, None] * g[..., None]
        under = _smoothstep(0.15, -0.4, -np.cos(TH))
        flour = under * (0.5 + 0.5 * n2)
        col = col * (1 - flour[..., None]) + flour_c[None, None] * flour[..., None]
        col *= (0.93 + 0.14 * n2)[..., None]
        rough = 0.55 + 0.2 * n2 + 0.2 * under - 0.1 * g     # matte, lean dough (no egg wash)
        height = 2.0 * n2
        return col, rough, height

    return BreadSpec("baguette", (0.200, 0.056, 0.046), half_width, half_height,
                     bottom=0.40, n_top=2.3, n_bot=4.5, spine_y=spine_y, relief=relief, paint=paint)


def _bagel() -> BreadSpec:
    RC, A = 0.0245, 0.0135                      # tube centre-line radius, radial half width (OD 7.6, hole 2.2 cm)

    def relief(s, th):
        return 0.0 * s

    def half_width(s):
        return 1.0 + 0.0 * s

    def half_height(s):
        return 1.0 + 0.025 * np.sin(TAU * 3 * s)     # slightly uneven ring, as hand-shaped

    def spine_y(s):
        return 0.0 * s

    def paint(S, TH, rng):
        H, W = S.shape
        top = np.clip(-np.cos(TH), 0, 1)
        n1 = _value_noise((H, W), 10, rng, 5)
        n2 = _value_noise((H, W), 70, rng, 3)
        top_c = _srgb((176, 104, 40))           # boiled-then-baked glossy crust
        side_c = _srgb((214, 152, 76))
        under_c = _srgb((222, 182, 118))
        t = np.clip(0.8 * top + 0.35 * (n1 - 0.5), 0, 1)
        col = side_c[None, None] * (1 - t[..., None]) + top_c[None, None] * t[..., None]
        under = _smoothstep(0.1, -0.45, -np.cos(TH))
        col = col * (1 - under[..., None]) + under_c[None, None] * under[..., None]
        col *= (0.93 + 0.14 * n2)[..., None]
        rough = 0.3 + 0.15 * n2 + 0.3 * under
        height = 1.0 * n2
        # sesame seeds on the top half: ~3 x 1.8 mm. Texel size: u (around the ring) ~0.1 mm, v ~0.04 mm
        dens = _smoothstep(0.2, 0.7, top)
        n_sd = 1400
        cy = rng.integers(0, H, n_sd); cx = rng.integers(0, W, n_sd)
        keep = rng.random(n_sd) < dens[cy, cx]
        cy, cx = cy[keep], cx[keep]
        k = len(cy)
        along = rng.random(k) < 0.5
        ry = np.where(along, 36.0, 20.0) * (0.85 + 0.3 * rng.random(k))
        rx = np.where(along, 9.0, 15.0) * (0.85 + 0.3 * rng.random(k))
        seeds = _stamp_discs(H, W, cy, cx, ry, rx, 0.85 + 0.15 * rng.random(k))
        seed_c = _srgb((242, 226, 186))
        col = col * (1 - seeds[..., None]) + seed_c[None, None] * seeds[..., None]
        rough = rough * (1 - 0.4 * seeds) + 0.3 * seeds
        height = height + 6.0 * seeds
        return col, rough, height

    od = 2 * (RC + A)
    return BreadSpec("bagel", (od, od, 0.032), half_width, half_height,
                     bottom=0.55, n_top=2.2, n_bot=3.5, spine_y=spine_y, relief=relief, paint=paint,
                     topology="torus", ring=(RC, A))


def _torus_points(sp: BreadSpec, s, th, with_relief=True):
    """Bagel surface (unscaled metres): s in [0, 1] around the ring, th around the tube (0 = bottom)."""
    s = np.asarray(s, float); th = np.asarray(th, float)
    rc, a = sp.ring
    hh = 0.5 * sp.size[2] * sp.half_height(s) / (0.5 * (1 + sp.bottom))
    c, sn = np.cos(th), np.sin(th)
    zc = -c
    up = zc >= 0
    rho = np.sign(sn) * np.abs(sn) ** (2.0 / np.where(up, sp.n_top, sp.n_bot))
    z = np.where(up, np.abs(zc) ** (2.0 / sp.n_top) * hh, -np.abs(zc) ** (2.0 / sp.n_bot) * hh * sp.bottom)
    r = 1.0 + (sp.relief(s, th) if with_relief else 0.0)
    rad = rc + a * sp.half_width(s) * rho * r
    u = TAU * s
    return np.stack([rad * np.cos(u), rad * np.sin(u), z * np.where(up, r, 1.0)], -1)


def torus_mesh(sp: BreadSpec, nu: int, nv: int, with_uv: bool, size=None, with_relief=True):
    """Closed torus. with_uv: seams duplicated (visual mesh, UV = (s, th / 2pi)); else a watertight
    surface for the flex. Returns V, F, UV-or-ST."""
    ku, kv = (nu + 1, nv + 1) if with_uv else (nu, nv)
    s = np.linspace(0, 1, nu + 1)[:ku]
    th = np.linspace(0, TAU, nv + 1)[:kv]
    S, T = np.meshgrid(s, th, indexing="ij")
    V = _torus_points(sp, S.ravel(), T.ravel(), with_relief)
    F = []
    for i in range(nu):
        for j in range(nv):
            i1 = i + 1 if with_uv else (i + 1) % nu
            j1 = j + 1 if with_uv else (j + 1) % nv
            a, b, c, d = i * kv + j, i * kv + j1, i1 * kv + j, i1 * kv + j1
            F += [[a, c, b], [b, c, d]]
    F = np.asarray(F, np.int64)
    V = _scale_to_box(V, size if size is not None else sp.size)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if vol < 0:
        F = F[:, [0, 2, 1]]
    UV = np.stack([S.ravel(), T.ravel() / TAU], -1)
    return V, F, UV


def flex_surface(sp: BreadSpec, res):
    """Relief-free closed collision surface with the bread's bounding box (centred at the origin)."""
    if sp.topology == "torus":
        V, F, _ = torus_mesh(sp, res[0] + 2, max(res[1] - 4, 8), with_uv=False, with_relief=False)
        return V, F
    V, F, _ = tube_mesh(sp, res[0], res[1], with_relief=False)
    lo, hi = V.min(0), V.max(0)
    return (V - (lo + hi) / 2) / (hi - lo) * np.asarray(sp.size), F


SPECS = {"croissant": _croissant, "bun": _bun,
         # held-out evaluation breads (not in the training demos)
         "brioche": _brioche, "baguette": _baguette, "bagel": _bagel}


def build(name: str, vis_res=(150, 96), flex_res=(22, 14), tex=(1536, 2048), seed=0):
    """Returns dict(vis=(V, F, UV), flex=(V, F), tex=(rgb, rough, normal), size)."""
    sp = SPECS[name]()
    if sp.topology == "torus":
        Vv, Fv, UV = torus_mesh(sp, vis_res[0], vis_res[1], with_uv=True)
    else:
        Vv, Fv, UV = uv_mesh(sp, vis_res[0], vis_res[1], sp.size)
    # the flex surface follows the bands' crests (relief-free tube) so the fingers touch
    # the visible crust; same bounding box as the visual mesh
    Vf, Ff = flex_surface(sp, flex_res)
    col, rgh, nrm = paint_textures(sp, tex[0], tex[1], seed)
    return dict(vis=(Vv, Fv, UV), flex=(Vf, Ff), tex=(col, rgh, nrm), size=np.asarray(sp.size))
