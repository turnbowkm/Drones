"""
Roof Face Detection - Complete Self-Contained Script
Run from QGIS Script Editor (pencil icon), not the console input line.
"""

# ── IMPORTS ───────────────────────────────────────────────────
import numpy as np
from scipy.ndimage import gaussian_filter, label as scipy_label, uniform_filter, distance_transform_edt
from rasterio.features import shapes as rio_shapes
from rasterio.transform import from_origin
from shapely.geometry import shape
import geopandas as gpd
import rasterio
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────
LAZ_PATH     = r"C:/Users/Kevin/Downloads/Task-of-2026-06-22T030612859Z-georeferenced_model.laz"
OUTPUT_DIR   = r"C:/Users/Kevin/Downloads/rooftop_output12"
DSM_RES      = 0.05
SMOOTH_SIGMA = 3.0
FLAT_THRESH  = 8.0
MIN_FACE_PX  = 50
CROP_XMIN    = 342632.48
CROP_XMAX    = 342650.86
CROP_YMIN    = 4180636.01
CROP_YMAX    = 4180656.70
MIN_FACE_AREA_M2 = 0  # drop any face polygon smaller than this
CRS          = "EPSG:32616"
# ─────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
print("=" * 50)
print("Roof Face Detection Pipeline")
print("=" * 50)

# ── 1. Read LAZ ───────────────────────────────────────────────
print("\n[1/6] Reading LAZ...")
import laspy
with laspy.open(LAZ_PATH) as f:
    las = f.read()
x = np.array(las.x, dtype=np.float64)
y = np.array(las.y, dtype=np.float64)
z = np.array(las.z, dtype=np.float64)
print(f"  Total points: {len(x):,}")

# Crop to roof
crop = (x >= CROP_XMIN) & (x <= CROP_XMAX) & (y >= CROP_YMIN) & (y <= CROP_YMAX)
xr, yr, zr = x[crop], y[crop], z[crop]
print(f"  Points in roof crop: {len(xr):,}")
print(f"  Z range: {zr.min():.4f} - {zr.max():.4f} m")

if len(xr) == 0:
    raise ValueError("No points in crop area — check CROP_XMIN/XMAX/YMIN/YMAX")

# ── 2. Build DSM ──────────────────────────────────────────────
print(f"\n[2/6] Building DSM at {DSM_RES*100:.0f} cm resolution...")
x_min, x_max = xr.min(), xr.max()
y_min, y_max = yr.min(), yr.max()
n_cols = int(np.ceil((x_max - x_min) / DSM_RES)) + 1
n_rows = int(np.ceil((y_max - y_min) / DSM_RES)) + 1
print(f"  Grid: {n_rows} rows x {n_cols} cols = {n_rows*n_cols:,} pixels")

col_idx  = np.clip(np.floor((xr - x_min) / DSM_RES).astype(np.int32), 0, n_cols-1)
row_idx  = np.clip(np.floor((y_max - yr) / DSM_RES).astype(np.int32), 0, n_rows-1)
flat_idx = row_idx * n_cols + col_idx

# Sort by flat index then Z — last Z per cell = max Z (DSM)
order        = np.lexsort((zr, flat_idx))
flat_sorted  = flat_idx[order]
z_sorted     = zr[order]

dsm_flat = np.full(n_rows * n_cols, np.nan, dtype=np.float32)
unique_cells, last_idx = np.unique(flat_sorted[::-1], return_index=True)
last_idx = (len(flat_sorted) - 1) - last_idx
dsm_flat[unique_cells] = z_sorted[last_idx].astype(np.float32)
dsm = dsm_flat.reshape(n_rows, n_cols)

# ── Building height above ground ──────────────────────────────
print("\nComputing height above ground...")

# Buffer the crop bounds outward to get nearby ground points
BUFFER = 5.0  # meters outside the roof crop to sample ground
ground_mask = (
    (x >= CROP_XMIN - BUFFER) & (x <= CROP_XMAX + BUFFER) &
    (y >= CROP_YMIN - BUFFER) & (y <= CROP_YMAX + BUFFER) &
    ~crop  # exclude the roof footprint itself
)
xg, yg, zg = x[ground_mask], y[ground_mask], z[ground_mask]
print(f"  Ground sample points: {len(xg):,}")

if len(zg) > 10:
    # Use the 10th percentile — avoids cars, shrubs, overhangs
    ground_elev = float(np.percentile(zg, 10))
    roof_mean   = float(np.nanmean(dsm))
    bldg_height = roof_mean - ground_elev
    eave_height = float(np.nanmin(dsm)) - ground_elev
    ridge_height = float(np.nanmax(dsm)) - ground_elev
    print(f"  Ground elevation (10th pct) : {ground_elev:.3f} m")
    print(f"  Mean roof elevation         : {roof_mean:.3f} m")
    print(f"  Eave height above ground    : {eave_height:.2f} m")
    print(f"  Ridge height above ground   : {ridge_height:.2f} m")
    print(f"  Building height (mean roof) : {bldg_height:.2f} m")
else:
    print("  Not enough ground points in buffer — increase BUFFER")
    ground_elev  = np.nan
    bldg_height  = np.nan
    eave_height  = np.nan
    ridge_height = np.nan
    
# Fill NaN gaps
nan_mask = np.isnan(dsm)
if nan_mask.any():
    idx    = distance_transform_edt(nan_mask, return_distances=False, return_indices=True)
    filled = dsm[tuple(idx)]
    dsm[nan_mask] = filled[nan_mask]

n_unique = len(np.unique(dsm))
print(f"  Unique Z values: {n_unique:,}  (needs >> 20)")
print(f"  Z range: {np.nanmin(dsm):.4f} - {np.nanmax(dsm):.4f} m")
if n_unique < 20:
    print("  WARNING: Very few unique Z values — DSM may be integer-quantized")

transform = from_origin(x_min, y_max, DSM_RES, DSM_RES)

def save_tif(arr, fname, dtype="float32", nodata=np.nan):
    p = str(Path(OUTPUT_DIR) / fname)
    with rasterio.open(p, "w", driver="GTiff",
                       height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype=dtype, crs=CRS,
                       transform=transform, nodata=nodata) as dst:
        dst.write(arr.astype(dtype), 1)
    return p

dsm_path = save_tif(dsm, "dsm_roof.tif")
print(f"  Saved: {dsm_path}")

# ── 3. Smooth ─────────────────────────────────────────────────
print(f"\n[3/6] Smoothing (sigma={SMOOTH_SIGMA} px = {SMOOTH_SIGMA*DSM_RES*100:.0f} cm)...")
valid    = ~np.isnan(dsm)
fill_val = float(np.nanmean(dsm))
arr      = np.where(valid, dsm, fill_val).astype(np.float64)
smoothed = gaussian_filter(arr, sigma=SMOOTH_SIGMA).astype(np.float32)
smoothed[~valid] = np.nan
print("  Done.")

# ── 4. Slope + Aspect ─────────────────────────────────────────
print("\n[4/6] Computing slope and aspect...")

def slope_aspect(elev, cs):
    z2  = np.where(np.isnan(elev), 0.0, elev.astype(np.float64))
    pad = np.pad(z2, 1, mode="edge")
    a = pad[:-2, :-2]; b = pad[:-2, 1:-1]; c = pad[:-2, 2:]
    d = pad[1:-1, :-2];                     f = pad[1:-1, 2:]
    g = pad[2:,  :-2]; h = pad[2:,  1:-1]; i = pad[2:,  2:]
    dzdx = ((c + 2*f + i) - (a + 2*d + g)) / (8 * cs)
    dzdy = ((g + 2*h + i) - (a + 2*b + c)) / (8 * cs)
    slp  = np.degrees(np.arctan(np.sqrt(dzdx**2 + dzdy**2))).astype(np.float32)
    asp  = ((90.0 - np.degrees(np.arctan2(-dzdy, dzdx))) % 360.0).astype(np.float32)
    nm   = np.isnan(elev)
    slp[nm] = np.nan
    asp[nm] = np.nan
    return slp, asp

slope_arr, aspect_arr = slope_aspect(smoothed, DSM_RES)

sv = slope_arr[~np.isnan(slope_arr)]
print("  Slope distribution:")
for thr in [2, 5, 10, 15, 20, 30, 45]:
    print(f"    < {thr:>2}: {np.mean(sv < thr)*100:.1f}%")

slope_path  = save_tif(slope_arr,  "slope_roof.tif")
aspect_path = save_tif(aspect_arr, "aspect_roof.tif")

# ── 5. Encode + Majority + Sieve ──────────────────────────────
print(f"\n[5/6] Encoding faces (flat<{FLAT_THRESH}deg, 8 octants)...")

nm2    = np.isnan(slope_arr)
sloped = (~nm2) & (slope_arr >= FLAT_THRESH)
flat   = (~nm2) & (slope_arr <  FLAT_THRESH)
a      = aspect_arr

enc = np.zeros((n_rows, n_cols), dtype=np.uint8)
enc[flat]                                        = 9
enc[sloped & ((a >= 337.5) | (a <  22.5))]      = 1
enc[sloped &  (a >=  22.5) & (a <  67.5)]       = 2
enc[sloped &  (a >=  67.5) & (a < 112.5)]       = 3
enc[sloped &  (a >= 112.5) & (a < 157.5)]       = 4
enc[sloped &  (a >= 157.5) & (a < 202.5)]       = 5
enc[sloped &  (a >= 202.5) & (a < 247.5)]       = 6
enc[sloped &  (a >= 247.5) & (a < 292.5)]       = 7
enc[sloped &  (a >= 292.5) & (a < 337.5)]       = 8

CLASS_LABELS = {1:"N",2:"NE",3:"E",4:"SE",5:"S",6:"SW",7:"W",8:"NW",9:"Flat"}
print("  Raw class counts:")
for cls in range(1, 10):
    cnt = int((enc == cls).sum())
    print(f"    Class {cls} ({CLASS_LABELS[cls]:>4}): {cnt:>8,} px")

# Fast majority filter
def fast_majority(arr, nodata_mask, size=5):
    result = np.zeros_like(arr)
    best   = np.zeros(arr.shape, dtype=np.float32)
    for cls in range(1, 10):
        score = uniform_filter((arr == cls).astype(np.float32), size=size)
        mask  = score > best
        result[mask] = cls
        best[mask]   = score[mask]
    result[nodata_mask] = 0
    return result.astype(np.uint8)

print("  Majority filter (5x5)...")
maj = fast_majority(enc, nm2, size=5)

print("  Sieving small patches...")
sieved = maj.copy()
for cls in range(1, 10):
    lbl, _   = scipy_label(maj == cls)
    if lbl.max() == 0:
        continue
    sizes    = np.bincount(lbl.ravel())
    sizes[0] = MIN_FACE_PX + 1   # don't remove background
    too_small = sizes < MIN_FACE_PX
    remove   = too_small[lbl] & (lbl > 0)
    sieved[remove] = 0

print("  Majority filter (7x7) to fill sieve gaps...")
sieved = fast_majority(sieved, nm2, size=7)
sieved[nm2] = 0

print("  Post-sieve counts:")
surviving = []
for cls in range(1, 10):
    cnt = int((sieved == cls).sum())
    if cnt > 0:
        print(f"    Class {cls} ({CLASS_LABELS[cls]:>4}): {cnt:>8,} px")
        surviving.append(cls)

sieved_path = save_tif(sieved, "face_sieved_roof.tif", dtype="uint8", nodata=0)

# ── 6. Polygonize ─────────────────────────────────────────────
print("\n[6/6] Polygonizing...")
polys = []
for cls_val in surviving:
    binary = (sieved == cls_val).astype(np.uint8)
    for geom, val in rio_shapes(binary, mask=binary, transform=transform):
        if val == 1:
            polys.append({
                "face_class": int(cls_val),
                "face_label": CLASS_LABELS[cls_val],
                "geometry":   shape(geom)
            })

print(f"  Polygons: {len(polys)}")

if not polys:
    print("\nNo polygons — check post-sieve counts above.")
    print("Try lowering MIN_FACE_PX or FLAT_THRESH.")
else:
    gdf         = gpd.GeoDataFrame(polys, crs=CRS)
    gdf["area_m2"] = gdf.geometry.area.round(2)
    out_gpkg    = str(Path(OUTPUT_DIR) / "roof_faces.gpkg")
    gdf = gdf[gdf["area_m2"] >= MIN_FACE_AREA_M2].reset_index(drop=True)
    print(f"  After area filter (>={MIN_FACE_AREA_M2} m2): {len(gdf)} faces")
    gdf.to_file(out_gpkg, driver="GPKG")

    # Load into QGIS
    try:
        from qgis.core import QgsRasterLayer, QgsVectorLayer, QgsProject
        layers = [
            (dsm_path,    "DSM Roof",     "raster"),
            (slope_path,  "Slope",        "raster"),
            (aspect_path, "Aspect",       "raster"),
            (sieved_path, "Face Classes", "raster"),
            (out_gpkg,    "Roof Faces",   "vector"),
        ]
        for path, name, kind in layers:
            lyr = (QgsRasterLayer(path, name) if kind == "raster"
                   else QgsVectorLayer(path, name, "ogr"))
            if lyr.isValid():
                QgsProject.instance().addMapLayer(lyr)
                print(f"  Loaded: {name}")
    except Exception as e:
        print(f"  QGIS layer load skipped: {e}")

    # Summary
    print("\n" + "=" * 50)
    print("ROOF FACE SUMMARY")
    print("=" * 50)
    print(f"  {'Label':<8}  {'Class':>5}  {'Area m2':>10}")
    print(f"  {'-'*8}  {'-'*5}  {'-'*10}")
    for _, row in gdf.sort_values("face_class").iterrows():
        print(f"  {row.face_label:<8}  {row.face_class:>5}  {row.area_m2:>10.1f}")
    print(f"\n  TOTAL FACES : {len(gdf)}")
    print(f"  Output      : {out_gpkg}")
    print("=" * 50)
    print(f"  Ground elev      : {ground_elev:.3f} m ASL")
    print(f"  Eave height      : {eave_height:.2f} m AGL")
    print(f"  Ridge height     : {ridge_height:.2f} m AGL")
    print(f"  Building height  : {bldg_height:.2f} m AGL")
