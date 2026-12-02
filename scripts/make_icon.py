"""Render the app icon: a stock price — LaTeX's $S_t$ over a geometric Brownian
motion sample path, S_t = S_0 exp((mu - sigma^2/2) t + sigma B_t).

The glyphs are Computer Modern (TeX's typeface) outlines from matplotlib's
mathtext, so the icon carries no font dependency. Writes:

    app/assets/icon.svg, app/assets/AppIcon.icns         (macOS app, 16-1024 px)
    frontend/public/favicon.svg                          (browser tab)
    frontend/public/apple-touch-icon.png, icon-192.png, icon-512.png  (web app)

Run: python scripts/make_icon.py   (needs matplotlib — the `notebooks` extra)
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from app.macapp import ICNS, build_icns  # noqa: E402
from core.config import PROJECT_ROOT  # noqa: E402

U = 1024                      # design grid (macOS icon template)
PAPER_TOP, PAPER_BOTTOM = np.array([1.0, 1.0, 1.0]), np.array([0.925, 0.925, 0.905])
INK = "#111113"
GREEN = "#00C805"
MU, SIGMA = 0.5, 0.4          # drift and volatility over the unit horizon: a stock that grows
SEED = 58                     # dips ~20% below its start, then rallies to end at its high

matplotlib.rcParams["svg.hashsalt"] = "portfolio-manager-icon"


def pt(units: float) -> float:
    """Line width in points for a width in design units (figure is 1 inch wide)."""
    return units * 72 / U


def brownian(n: int = 900, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, 1.0, n - 1))]) / np.sqrt(n)
    return np.linspace(0.0, 1.0, n), w


def stock_price(n: int = 900, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Geometric Brownian motion with S_0 = 1: the textbook stock-price model."""
    t, b = brownian(n, seed)
    return t, np.exp((MU - SIGMA**2 / 2) * t + SIGMA * b)


def glyph_path(width: float, center: tuple[float, float]):
    """$S_t$ in Computer Modern, scaled to `width` units and centred."""
    raw = TextPath((0, 0), r"$S_t$", size=1, prop=FontProperties(math_fontfamily="cm"))
    ext = raw.get_extents()
    scale = width / ext.width
    cx, cy = center
    shift_x = cx - (ext.x0 + ext.width / 2) * scale
    shift_y = cy - (ext.y0 + ext.height / 2) * scale
    return Affine2D().scale(scale).translate(shift_x, shift_y).transform_path(raw)


def draw(full_bleed: bool = False, small: bool = False):
    fig = plt.figure(figsize=(1, 1), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, U)
    ax.set_ylim(0, U)
    ax.set_axis_off()
    fig.patch.set_alpha(0)

    if full_bleed:
        x0 = y0 = 0
        side, radius = U, 0
    else:
        x0 = y0 = 100
        side, radius = 824, 185
    body = FancyBboxPatch((x0, y0), side, side,
                          boxstyle=f"round,pad=0,rounding_size={radius}" if radius
                          else "square,pad=0",
                          facecolor="none", edgecolor="none")
    ax.add_patch(body)

    # paper: a soft top-to-bottom gradient clipped to the body
    rows = np.linspace(0, 1, 256)[:, None, None]
    grad = PAPER_TOP * (1 - rows) + PAPER_BOTTOM * rows
    img = ax.imshow(grad, extent=(x0, x0 + side, y0, y0 + side), origin="upper",
                    interpolation="bicubic", zorder=1)
    img.set_clip_path(body)

    margin = 0.12 * side
    if not small:
        # the symbol's sample path, underneath it: one continuous price line
        t, price = stock_price()
        xs = x0 + margin + t * (side - 2 * margin)
        band = (price - price.min()) / (np.ptp(price) or 1)
        ys = y0 + side * (0.145 + 0.21 * band)
        ax.plot(xs, ys, color=GREEN, lw=pt(10), solid_joinstyle="round",
                solid_capstyle="round", zorder=2, clip_path=body)
        ax.plot([xs[-1]], [ys[-1]], "o", color=GREEN, ms=pt(34), zorder=2.5,
                clip_path=body)

    width = side * (0.80 if small else 0.50)
    center = (x0 + side * 0.5, y0 + side * (0.5 if small else 0.635))
    ax.add_patch(PathPatch(glyph_path(width, center), facecolor=INK, edgecolor="none",
                           zorder=4))

    if not full_bleed:  # hairline edge so the white icon holds on white backgrounds
        edge = FancyBboxPatch((x0 + 1, y0 + 1), side - 2, side - 2,
                              boxstyle=f"round,pad=0,rounding_size={radius - 1}",
                              facecolor="none", edgecolor=(0, 0, 0, 0.10), lw=pt(4),
                              zorder=5)
        ax.add_patch(edge)
    return fig


def png(size: int, **kw) -> bytes:
    fig = draw(**kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=size, transparent=True)
    plt.close(fig)
    return buf.getvalue()


def svg(**kw) -> str:
    fig = draw(**kw)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", transparent=True, metadata={"Date": None})
    plt.close(fig)
    return buf.getvalue()


def main() -> None:
    assets = PROJECT_ROOT / "app" / "assets"
    public = PROJECT_ROOT / "frontend" / "public"
    assets.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)

    renditions = {s: png(s, small=s <= 32) for s in (16, 32, 64, 128, 256, 512, 1024)}
    ICNS.write_bytes(build_icns(renditions))
    (assets / "icon.svg").write_text(svg())
    (public / "favicon.svg").write_text(svg(small=True))
    for name, size in (("apple-touch-icon.png", 180), ("icon-192.png", 192),
                       ("icon-512.png", 512)):
        (public / name).write_bytes(png(size, full_bleed=True))
    print(f"wrote {ICNS}, {assets / 'icon.svg'} and web icons in {public}")


if __name__ == "__main__":
    main()
