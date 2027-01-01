#!/usr/bin/env python3
"""Bake the Pisgah Foundry hero terrain from real USGS lidar around Mount Pisgah.

Sources (both are the public USGS copies of the two OpenTopography datasets
listed in the brief; OpenTopography's own download is login-gated):

  1. 2017 NC Phase 5 lidar (OpenTopography NC_Phase5_Buncombe_2017)
     -> USGS 3DEP "1 Meter" bare-earth DEM for project NC_Phase5_2018_A18,
        pulled through the 3DEPElevation dynamic image service at 5.2 m/px.
        This is the ground surface; it sets the terrain heights.

  2. 2005 NC Floodplain Mapping Program Phase 3 (OpenTopography NOAA 5011)
     -> USGS Lidar Point Cloud NC_PHASE3_2005 LAZ tiles (0.23 pts/m^2).
        The point cloud gives the canopy top used for the forest scatter
        height, and fills any 2017 DEM voids.

Output (public/data/):
  pisgah-lidar.png    800 x 2000 RGBA, 10.43 m/px
                      R,G = 16-bit ground elevation, 600..1800 m
                      B = unused (0)
  pisgah-canopy.png   800 x 2000 8-bit canopy depth (0..25.5 m)

Requires: numpy, pillow, tifffile, laspy, lazrs, pyproj  (pip install ...)

Run:  python3 tools/lidar-bake.py            # fetches what is missing
"""

import concurrent.futures as cf
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import laspy
import numpy as np
import tifffile
from PIL import Image
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "lidar-src")  # bulk downloads, git-ignored
OUT = os.path.join(ROOT, "public", "data")

# Flight strip: 8.35 km wide (E-W) x 20.9 km long (N-S), Mount Pisgah inside.
BBOX = (-82.80, 35.325, -82.712, 35.505)  # minx, miny, maxx, maxy (WGS84)
GRID_W, GRID_H = 1600, 4000  # 5.2158 m/px UTM 17N
OUT_SCALE = 2  # baked PNG is 800 x 2000 (10.43 m/px)
ELEV_MIN, ELEV_MAX = 600.0, 1800.0  # 16-bit height encoding range (metres)
CANOPY_MAX = 25.5  # metres; 8-bit canopy channel range

TONE_RADIUS = 45  # cells; local-relief tone window is 45 cells (~470 m) each way

IMAGE_SERVER = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
TNM_API = "https://tnmaccess.nationalmap.gov/api/v1/products"


def _slide(a, r, fn):
    """Separable sliding min/max over a (2r+1) x (2r+1) window."""
    rows, cols = a.shape
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    acc = p[0:rows].astype(np.float32, copy=True)
    for k in range(1, 2 * r + 1):
        fn(acc, p[k : k + rows], out=acc)
    p = np.pad(acc, ((0, 0), (r, r)), mode="edge")
    out = p[:, 0:cols].astype(np.float32, copy=True)
    for k in range(1, 2 * r + 1):
        fn(out, p[:, k : k + cols], out=out)
    return out


def relief_tone(h, radius):
    """How far each cell sits between the lowest and highest ground within
    `radius` cells: 0 on the valley floor, 1 on a crest."""
    hi = _slide(h.astype(np.float32), radius, np.maximum)
    lo = _slide(h.astype(np.float32), radius, np.minimum)
    return np.clip((h - lo) / np.maximum(hi - lo, 1e-3), 0.0, 1.0)


def fetch_dem():
    path = os.path.join(CACHE, "dem2017.tif")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(CACHE, exist_ok=True)
    q = urllib.parse.urlencode(
        {
            "bbox": ",".join(str(v) for v in BBOX),
            "bboxSR": 4326,
            "imageSR": 32617,  # UTM zone 17N, so one pixel is 5.2158 m square
            "size": f"{GRID_W},{GRID_H}",
            "format": "tiff",
            "pixelType": "F32",
            "noData": -9999,
            "f": "image",
        }
    )
    print("fetching 2017 3DEP bare-earth DEM ...", flush=True)
    with urllib.request.urlopen(f"{IMAGE_SERVER}?{q}", timeout=600) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return path


def tile_urls():
    q = urllib.parse.urlencode(
        {
            "datasets": "Lidar Point Cloud (LPC)",
            "bbox": ",".join(str(v) for v in BBOX),
            "max": 500,
            "outputFormat": "JSON",
        }
    )
    with urllib.request.urlopen(f"{TNM_API}?{q}", timeout=120) as r:
        items = json.load(r)["items"]
    urls = [i["downloadURL"] for i in items if "NC_PHASE3_2005" in i["title"]]
    return sorted(set(urls))


def valid_laz(path):
    """True if the file is a complete LAZ laspy can read from start to finish."""
    try:
        with laspy.open(path) as r:
            n = r.header.point_count
            seen = 0
            for chunk in r.chunk_iterator(2_000_000):
                seen += len(chunk)
            return seen == n and n > 0
    except Exception:
        return False


def fetch_one(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000 and valid_laz(dest):
        return
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=900) as r:
                data = r.read()
            if not data.startswith(b"LASF"):
                raise ValueError("not a LAZ (portal spinner page?)")
            with open(dest, "wb") as f:
                f.write(data)
            if not valid_laz(dest):
                raise ValueError("truncated LAZ")
            print("  ok", os.path.basename(dest), round(len(data) / 1e6, 1), "MB", flush=True)
            return
        except Exception as exc:  # portal throttles and hands back HTML pages
            print("  retry", os.path.basename(dest), attempt, exc, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def fetch_tiles():
    os.makedirs(os.path.join(CACHE, "tiles2005"), exist_ok=True)
    urls = tile_urls()
    print(f"2005 NC Phase 3 tiles: {len(urls)}", flush=True)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(
                fetch_one, u, os.path.join(CACHE, "tiles2005", os.path.basename(u))
            )
            for u in urls
        ]
        for j in jobs:
            j.result()
    return sorted(os.path.join(CACHE, "tiles2005", os.path.basename(u)) for u in urls)


def main():
    os.makedirs(OUT, exist_ok=True)
    dem_path = fetch_dem()
    with tifffile.TiffFile(dem_path) as t:
        page = t.pages[0]
        scale = page.tags["ModelPixelScaleTag"].value
        tie = page.tags["ModelTiepointTag"].value
        dem = page.asarray().astype(np.float64)
    px, py = scale[0], scale[1]
    x0, y0 = tie[3], tie[4]  # top-left corner, UTM 17N metres
    dem = np.where(dem < -100, np.nan, dem)
    print(f"2017 DEM {dem.shape} {px:.3f} m/px, elevation {np.nanmin(dem):.1f}-{np.nanmax(dem):.1f} m")

    tiles = fetch_tiles()

    # Rasterise the 2005 point cloud on the same grid: ground mean and canopy
    # top. NC State Plane NAD83 (ftUS) -> UTM 17N metres.
    to_utm = Transformer.from_crs(2264, 32617, always_xy=True)
    ft2m = 0.3048006096
    shape = dem.shape
    top = np.full(shape, -np.inf, dtype=np.float32)
    gsum = np.zeros(shape, dtype=np.float64)
    gcnt = np.zeros(shape, dtype=np.uint16)
    total_pts = 0
    for path in tiles:
        las = laspy.read(path)
        total_pts += las.header.point_count
        ux, uy = to_utm.transform(np.asarray(las.x), np.asarray(las.y))
        col = np.floor((np.asarray(ux) - x0) / px).astype(np.int32)
        row = np.floor((y0 - np.asarray(uy)) / py).astype(np.int32)
        ok = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
        if not ok.any():
            continue
        col, row = col[ok], row[ok]
        z = (np.asarray(las.z)[ok] * ft2m).astype(np.float32)
        cls = np.asarray(las.classification)[ok]
        flat = row.astype(np.int64) * shape[1] + col
        np.maximum.at(top.ravel(), flat, z)
        gmask = cls == 2
        if gmask.any():
            gl = flat[gmask]
            gsum += np.bincount(gl, weights=z[gmask], minlength=shape[0] * shape[1]).reshape(shape)
            gcnt += np.bincount(gl, minlength=shape[0] * shape[1]).astype(np.uint16).reshape(shape)
    print(f"2005 cloud: {total_pts:,} points over {len(tiles)} tiles")

    # Ground surface from the 2005 cloud (where it has ground returns).
    g2005 = np.where(gcnt > 0, gsum / np.maximum(gcnt, 1), np.nan)
    both = ~np.isnan(g2005) & ~np.isnan(dem)
    if both.any():
        d = g2005[both] - dem[both]
        print(
            f"2005 ground vs 2017 DEM: n={both.sum():,} rms={np.sqrt((d*d).mean()):.2f} m "
            f"bias={d.mean():+.2f} m"
        )

    # Ground height: 2017 DEM everywhere; 2005 ground fills any DEM voids.
    ground = np.where(np.isnan(dem), g2005, dem)
    canopy = np.where(np.isfinite(top), top - ground, 0.0)
    canopy = np.clip(np.nan_to_num(canopy), 0.0, CANOPY_MAX)
    print(
        f"canopy mean={canopy.mean():.1f} m, >2 m on {(canopy > 2).mean()*100:.1f}% of cells"
    )

    # Downsample 2x for the baked PNGs (box average).
    def ds(a):
        h, w = a.shape[0] // OUT_SCALE, a.shape[1] // OUT_SCALE
        if a.dtype == bool:
            a = a.astype(np.float32)
        return a.reshape(h, OUT_SCALE, w, OUT_SCALE).mean(axis=(1, 3))

    g = ds(np.nan_to_num(ground, nan=ELEV_MIN))
    c = ds(canopy)

    v = np.clip(np.round((g - ELEV_MIN) / (ELEV_MAX - ELEV_MIN) * 65535), 0, 65535).astype(np.uint16)
    rgba = np.zeros((g.shape[0], g.shape[1], 4), dtype=np.uint8)
    rgba[..., 0] = v >> 8
    rgba[..., 1] = v & 255
    rgba[..., 2] = np.clip(np.round(relief_tone(g, TONE_RADIUS) * 255), 0, 255).astype(np.uint8)
    rgba[..., 3] = 255  # keep alpha opaque: canvas premultiplies partial alpha
    p1 = os.path.join(OUT, "pisgah-lidar.png")
    Image.fromarray(rgba, "RGBA").save(p1, optimize=True)

    c8 = np.clip(np.round(c / CANOPY_MAX * 255), 0, 255).astype(np.uint8)
    p2 = os.path.join(OUT, "pisgah-canopy.png")
    Image.fromarray(c8, "L").save(p2, optimize=True)

    print(
        f"wrote {p1} ({os.path.getsize(p1)/1e6:.2f} MB) and {p2} ({os.path.getsize(p2)/1e6:.2f} MB), "
        f"grid {g.shape[0]}x{g.shape[1]} at {px*OUT_SCALE:.2f} m/px"
    )


if __name__ == "__main__":
    main()
