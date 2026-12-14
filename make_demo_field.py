"""Make the synthetic demo field for the WASCOB Designer: a made-up field (no real place or imagery) with a
branching drainageway, written as WebODM-style GeoTIFFs in demo/:

    demo/Demo-Field-orthophoto.tif   RGB "photo": crop residue with planter rows, grass in the drainageway
    demo/Demo-Field-dtm.tif          terrain model, float32 meters

    python make_demo_field.py

The terrain is generated from fixed random seeds, so the files come out the same every time.
"""
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demo")
PREFIX = "Demo-Field"
CRS = "EPSG:32616"                    # UTM 16N; the origin below is open farm country in central Illinois
X0, Y0 = 330000.0, 4440000.0          # top-left corner (m)
W_M, H_M = 300.0, 380.0               # field size (m)
MARGIN = 30.0                         # terrain mapped around the field (the photo covers the field only)
DITCH_Y, DITCH_DEPTH = H_M + 14.0, 1.8   # road ditch along the south side: the tile outlet
DEM_CELL, ORTHO_CELL = 0.5, 0.25


# the drainageways (x, y in m from the top-left corner; y grows to the south, downhill): each branch ends on
# the main one, so they join
MAIN = [(150, -30), (150, 0), (165, 60), (150, 130), (140, 200), (155, 270), (150, 330), (145, 380),
        (145, H_M + 14)]
BRANCHES = [[(265, 40), (250, 110), (215, 190), (175, 245), (155, 270)],
            [(30, 120), (65, 175), (105, 215), (140, 200)]]


def _carve(cell, ny, nx, x0, y0):
    """How much each drainageway lowers the ground (m): each one carved on its own (deeper and wider
    downstream), then the deepest of them, so the swales meet without steps."""
    from shapely.geometry import LineString
    cut = np.zeros((ny, nx), np.float32)
    wet = np.zeros((ny, nx), np.float32)
    near = np.full((ny, nx), np.inf, np.float32)
    lines = [(MAIN, 0.8, 2.6, 15.0, 24.0)] + [(br, 0.9, 1.9, 11.0, 16.0) for br in BRANCHES]
    for pts, d0, d1, w0, w1 in lines:
        ln = LineString(pts)
        depth = np.zeros((ny, nx), np.float32)
        width = np.zeros((ny, nx), np.float32)
        n = int(ln.length / (cell / 2)) + 1
        for i in range(n):
            t = i / max(n - 1, 1)
            p = ln.interpolate(t, normalized=True)
            r, c = min(int((p.y - y0) / cell), ny - 1), min(int((p.x - x0) / cell), nx - 1)
            depth[r, c] = max(depth[r, c], d0 + (d1 - d0) * t)
            width[r, c] = w0 + (w1 - w0) * t
        dist, (ri, ci) = ndi.distance_transform_edt(depth == 0, return_indices=True)
        dist = dist * cell
        near = np.minimum(near, dist)
        dep, wid = depth[ri, ci], width[ri, ci]
        cut = np.maximum(cut, dep * np.exp(-(dist ** 2) / (2 * wid ** 2)))
        wet = np.maximum(wet, np.exp(-(dist ** 2) / (2 * (0.45 * wid) ** 2)) * np.clip(dep, 0.3, 1))
    return cut, wet, near


def terrain(cell):
    """Ground over the field and MARGIN around it (x, y from the field's top-left corner)."""
    ny, nx = int((H_M + 2 * MARGIN) / cell), int((W_M + 2 * MARGIN) / cell)
    x = (np.arange(nx) + 0.5) * cell - MARGIN
    y = (np.arange(ny) + 0.5) * cell - MARGIN
    X, Y = np.meshgrid(x, y)
    z = 212.0 - 0.032 * Y - 0.004 * (X - W_M / 2)           # ~3% fall to the south, a little to the west
    cut, wet, near = _carve(cell, ny, nx, -MARGIN, -MARGIN)
    # the ground rises away from every drainageway (2.5%, to a divide between them), so a ridge across any of
    # them ties into higher ground at both ends
    z += ndi.gaussian_filter(0.025 * np.minimum(near, 90.0), 4.0 / cell)
    z -= ndi.gaussian_filter(cut, 2.5 / cell)                  # smooth the bends
    # the road ditch below the field, falling west: a stable outlet for the tile
    z -= DITCH_DEPTH * np.exp(-((Y - DITCH_Y) ** 2) / (2 * 3.0 ** 2)) + 0.003 * np.clip(W_M - X, 0, None) * \
        np.exp(-((Y - DITCH_Y) ** 2) / (2 * 3.0 ** 2))
    rng = np.random.default_rng(7)
    z += ndi.gaussian_filter(rng.normal(0, 1, z.shape), 30 / cell) * (30 / cell) * 0.5   # gentle rolls
    z += ndi.gaussian_filter(rng.normal(0, 1, z.shape), 1.5 / cell) * 0.03             # roughness
    return z.astype(np.float32), np.clip(wet, 0, 1), X, Y


def main():
    os.makedirs(OUT, exist_ok=True)
    z, _, _, _ = terrain(DEM_CELL)
    with rasterio.open(os.path.join(OUT, f"{PREFIX}-dtm.tif"), "w", driver="GTiff", width=z.shape[1],
                       height=z.shape[0], count=1, dtype="float32", crs=CRS, nodata=-9999.0,
                       transform=from_origin(X0 - MARGIN, Y0 + MARGIN, DEM_CELL, DEM_CELL), compress="deflate",
                       predictor=3) as d:
        d.write(z, 1)
    # the "photo": tan residue, planter rows running east-west, darker soil where it's wetter, grass in the
    # drainageway, all with a little texture
    zo, wet, X, Y = terrain(ORTHO_CELL)
    k = int(MARGIN / ORTHO_CELL)                              # the photo: the field only
    zo, wet, X, Y = (a_[k:k + int(H_M / ORTHO_CELL), k:k + int(W_M / ORTHO_CELL)] for a_ in (zo, wet, X, Y))
    rng = np.random.default_rng(11)
    tex = ndi.gaussian_filter(rng.normal(0, 1, zo.shape), 2.0) * 0.5 + rng.normal(0, 0.35, zo.shape)
    rows = 0.5 + 0.5 * np.cos(2 * np.pi * Y / 0.76)          # 30 in rows
    # soft hillshade (light from the north-west), so the swales read without dark bands
    gy, gx = np.gradient(zo, ORTHO_CELL)
    shade = ndi.gaussian_filter((gy - gx) * 2.5, 2)
    shade = np.clip(shade - np.median(shade), -0.10, 0.10)
    base = np.stack([np.full(zo.shape, 168.0), np.full(zo.shape, 146.0), np.full(zo.shape, 110.0)])
    soil = np.array([118.0, 100.0, 78.0])[:, None, None]
    grass = np.array([112.0, 132.0, 78.0])[:, None, None]
    a = np.clip(0.25 * rows + 0.15 * (tex > 0.6), 0, 1)
    img = base * (1 - a) + soil * a
    g = np.clip(wet * 1.4 - 0.25, 0, 1)
    img = img * (1 - g) + grass * g
    img = img * (1 + 0.06 * tex + shade)[None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    with rasterio.open(os.path.join(OUT, f"{PREFIX}-orthophoto.tif"), "w", driver="GTiff", width=img.shape[2],
                       height=img.shape[1], count=3, dtype="uint8", crs=CRS, photometric="RGB",
                       transform=from_origin(X0, Y0, ORTHO_CELL, ORTHO_CELL), compress="deflate", predictor=2) as d:
        d.write(img)
    for n in os.listdir(OUT):
        print(n, f"{os.path.getsize(os.path.join(OUT, n)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
