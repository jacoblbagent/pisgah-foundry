"""Bake the hero veil overlay (src/assets/veil.png).

The veil is three alpha gradients composited over the lidar canvas: a warm
glow at the top right, a dark fade at the top and bottom, and an outer
vignette. As a CSS background Chrome renders them with an ordered dither
matrix, which shows up as a fine checkerboard / moire over the dark hero on
1080p (DPR 1) screens; a raster image lets us dither with white noise instead,
which breaks 8-bit banding without any periodic pattern.

A second, portrait bake (src/assets/veil-portrait.png) keeps the same look but
compresses the top and bottom fades: the landscape veil is stretched to fill
the viewport, so on a tall phone screen its bottom fade (the last 38% of the
frame) covered nearly half the screen.

Run: python3 tools/veil_bake.py
"""

import numpy as np
from PIL import Image

W, H = 1920, 1080
PW, PH = 1080, 1920


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def layer(alpha, rgb):
    return alpha, np.array(rgb, dtype=float) / 255.0


def build(W, H, top, bottom):
    # top / bottom = fraction of the height each dark fade occupies: 0.24 and
    # 0.38 for landscape, compressed to 0.10 and 0.14 for the portrait bake so
    # the bottom shade stays near the dock instead of climbing up a tall phone
    # screen.
    y, x = np.mgrid[0:H, 0:W]
    u = (x + 0.5) / W
    v = (y + 0.5) / H

    layers = []

    # outer vignette: radial-gradient(130% 100% at 50% 42%, transparent 52%, rgba(5,10,7,.55))
    t = np.hypot((u - 0.50) / 1.30, (v - 0.42) / 1.00)
    layers.append(layer(0.55 * smoothstep(0.52, 1.0, t), (5, 10, 7)))

    # vertical fade: rgba(7,13,10,.62) 0%, transparent 24%, transparent 62%, rgba(6,11,8,.82) 100%
    a = np.interp(v, [0.0, top, 1.0 - bottom, 1.0], [0.62, 0.0, 0.0, 0.82])
    c = np.where(
        (v < top)[..., None],
        np.array([7, 13, 10]) / 255.0,
        np.array([6, 11, 8]) / 255.0,
    )
    layers.append((a, c))

    # middle band: a soft dark veil across the centre of the frame, where the
    # top and bottom fades leave the ridge at full brightness.
    a = 0.30 * smoothstep(0.20, 0.30, v) * (1.0 - smoothstep(0.58, 0.70, v))
    layers.append(layer(a, (7, 13, 10)))

    # warm glow: radial-gradient(100% 75% at 76% 6%, rgba(242,228,184,.07), transparent 62%)
    # Baked as its own layer (glow.png) so the camera panel can toggle it.
    t = np.hypot((u - 0.76) / 1.00, (v - 0.06) / 0.75)
    glow = layer(0.07 * (1.0 - smoothstep(0.0, 0.62, t)), (242, 228, 184))

    return layers, glow, u, v


def main():
    def bake(parts, name, seed, W, H):
        # Composite the layers bottom-to-top in premultiplied space.
        P = np.zeros((H, W, 3))
        A = np.zeros((H, W))
        for a, c in parts:
            aa = a[..., None]
            P = c * aa + P * (1.0 - aa)
            A = a + A * (1.0 - a)

        # Straight colour + alpha, quantised to 8-bit with white-noise dither
        # (uniform +-0.5 LSB): no periodic pattern, so it reads as grain and never
        # beats against the pixel grid.
        rng = np.random.default_rng(seed)
        dith = rng.random((H, W))
        safe = np.where(A > 0, A, 1.0)[..., None]
        straight = P / safe
        rgb8 = np.clip(np.floor(straight * 255.0 + dith[..., None]), 0, 255)
        a8 = np.clip(np.floor(A * 255.0 + dith), 0, 255)

        out = np.dstack([rgb8, a8]).astype(np.uint8)
        Image.fromarray(out, "RGBA").save(name, optimize=True)
        print(name, W, "x", H)

    # veil.png carries the vignette, fades and middle band; glow.png the warm
    # top-right light, stacked above it by .veil-glow so the composite is
    # identical to baking all four together.
    layers, glow, _, _ = build(W, H, 0.24, 0.38)
    bake(layers, "src/assets/veil.png", 1735, W, H)
    bake([glow], "src/assets/glow.png", 1735, W, H)

    # portrait veil: same layers, compressed fades, 1080x1920 for phone screens.
    pl, _, _, _ = build(PW, PH, 0.10, 0.14)
    bake(pl, "src/assets/veil-portrait.png", 1735, PW, PH)

    # sun glow: golden sunlight pouring in from the top right, faded in over
    # the hero (.sun-glow, opacity --sun) as the scroll warms the ridge. Two
    # nested falloffs: a tight bright core and a wide low wash.
    _, _, u, v = build(W, H, 0.24, 0.38)
    t = np.hypot((u - 0.82) / 0.95, (v - 0.0) / 0.78)
    core = 1.0 - smoothstep(0.0, 0.62, t)
    wash = 1.0 - smoothstep(0.0, 1.25, t)
    a = 0.34 * core + 0.13 * wash
    bake([(a, np.array([255, 197, 112]) / 255.0)], "src/assets/sunglow.png", 1735, W, H)


if __name__ == "__main__":
    main()
