"""
solar_estimate.py - Solar estimate from the drone survey.

Runs on its own (it doesn't need Rooftopreport.py) from the WebODM task files: the point
cloud, the orthophoto and, optionally, the traced roof faces. Makes a PDF with:

  1. ROOF SOLAR: a panel layout on every roof face (edge setbacks, avoiding vents and other
     things sticking up), with each panel's yearly production including shade from trees,
     the house itself and neighbors, measured from the point cloud.
  2. GROUND-MOUNT SITE SEARCH: the WHOLE point cloud is turned into a terrain model, open land
     is found (no trees, buildings, driveways; gentle slope; setbacks), the sun and shade are
     simulated over every spot, and the best places for a ground array are ranked by
     production and trenching distance back to the house.
  3. Cost, payback and 25-year savings for each option, and monthly production.

Weather: a typical-year of satellite-derived sunlight is downloaded automatically from PVGIS
(free, no key or sign-up) on the first run and saved next to the outputs, so later runs work
offline. If the download fails it falls back to a clear-sky model reduced by CLEAR_SKY_FACTOR
(rough guide only). A weather file you already have can be used instead (WEATHER = "file").

    pip install numpy pandas "laspy[lazrs]" rasterio shapely pyproj matplotlib scipy pvlib
    python solar_estimate.py
"""
import os
import sys
import math
import json
import textwrap
from collections import deque
from datetime import date

import numpy as np
import pandas as pd
import laspy
import rasterio
from rasterio import features as rio_features
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from scipy import ndimage as ndi
import shapely
import shapely.affinity
from shapely.geometry import box, Point, shape
from shapely.ops import nearest_points, transform as shp_transform, transform
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon as MplPolygon, Rectangle, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams["text.parse_math"] = False   # "$" in prices is text, not math

try:
    import pvlib
except ImportError:
    print("ERROR: solar_estimate.py needs pvlib:  pip install pvlib", file=sys.stderr)
    sys.exit(1)


# ==========================================
# CONFIGURATION (EDIT AS NEEDED)
# ==========================================
# ---- INPUT FILES (from the WebODM task: Download Assets) ----
def find_input(directory, prefix, names):
    """First existing {prefix}-{name} in directory; else the first candidate (so errors show a path)."""
    paths = [os.path.join(directory, f"{prefix}-{n}") for n in names]
    return next((p for p in paths if os.path.isfile(p)), paths[0])


DOWNLOADS_DIR = r"C:\Users\Kevin\Downloads"
TASK_PREFIX = "Task-of-2026-07-06T050521206Z"
# Point cloud (REQUIRED): the WHOLE cloud is read for shade and the ground-mount search.
LAZ_NAMES = ["georeferenced_model.copc.laz", "georeferenced_model.laz", "georeferenced_model.las"]
LAZ_PATH = find_input(DOWNLOADS_DIR, TASK_PREFIX, LAZ_NAMES)
ORTHO_PATH = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-orthophoto.tif")   # optional, for the maps
# Roof faces:
#   "geojson": faces you traced in WebODM (the measurements export, one polygon per face)
#   "auto":    find the roof planes in the point cloud (no tracing; check the roof page)
FACET_SOURCE = "geojson"
GEOJSON_PATH = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-measurements.geojson")
ROOF_ROI_GEOJSON = None   # auto mode: optional rough polygon around the house (faster, skips neighbors)
OUT_DIR = DOWNLOADS_DIR

OUT_PDF = os.path.join(OUT_DIR, "solar_estimate_report.pdf")
OUT_PANELS_CSV = os.path.join(OUT_DIR, "solar_roof_panels.csv")
OUT_SITES_CSV = os.path.join(OUT_DIR, "solar_ground_sites.csv")
WEATHER_CACHE = os.path.join(OUT_DIR, f"{TASK_PREFIX}-pvgis_tmy.csv")
PROJECT_NAME = "Solar Assessment"

ROOF_SOLAR = True        # panel layout + production on the roof
GROUND_SOLAR = True      # search the property for the best ground-mount site

# ---- OPTIONAL AREAS (GeoJSON polygons, lon/lat or the point cloud's CRS) ----
# Property line: the ground array stays PROPERTY_SETBACK_M inside it. Without it the search
# uses the whole drone-mapped area (minus EDGE_MARGIN_M at its edges): verify property lines!
PROPERTY_GEOJSON = None   # e.g. os.path.join(OUT_DIR, "parcel.geojson")
# Areas the array must avoid: septic field, well, driveway, garden, planned buildings...
EXCLUDE_GEOJSON = None    # e.g. os.path.join(OUT_DIR, "keep_out.geojson")
# Where the trench should run to (electric meter / service panel), lon/lat. None = nearest
# wall of the main building.
SERVICE_POINT = None      # e.g. (-89.0371, 37.8032)

# ---- HOUSEHOLD & MONEY (ALL PLACEHOLDERS - use the customer's bills and your pricing) ----
ANNUAL_USAGE_KWH = None   # e.g. 12000 (12 months of bills). None = fill the good roof area
TARGET_OFFSET = 1.0       # Size the system to cover this share of ANNUAL_USAGE_KWH
GROUND_ARRAY_KW = None    # Ground array size if no usage is given. None = same as the roof system
ELECTRIC_RATE = 0.15      # $/kWh
RATE_ESCALATION = 0.03    # Yearly utility price increase
DEGRADATION = 0.005       # Panel output loss per year
YEARS = 25
ROOF_COST_PER_W = 2.80    # Installed $/W, roof mount
GROUND_COST_PER_W = 2.40  # Installed $/W, ground mount (racking + piers), before trenching
TRENCH_COST_PER_M = 45.0  # Trenching + conduit + wire, $ per meter (~$14/ft)
INCENTIVE_PCT = 0.0       # Tax credit / rebate share of the cost. The US residential credit
                          # (25D) ended for systems installed after 2025; check current
                          # federal, state and utility incentives and enter them here.

# ---- PANELS & SYSTEM ----
PANEL_W_M = 1.134         # Panel width (short side), meters (typical 400-430 W module)
PANEL_L_M = 1.722         # Panel length (long side), meters
PANEL_WATTS = 410
SYSTEM_LOSSES = 0.14      # Wiring, soiling, mismatch, availability (PVWatts default 14%)
INVERTER_EFF = 0.96
TEMP_COEFF = -0.0035      # Power change per deg C above 25 C cell temperature
NOCT_C = 45.0             # Nominal operating cell temperature
ALBEDO = 0.20             # Ground reflectance (0.2 grass, 0.6+ snow)

# ---- WEATHER ----
# "pvgis": a typical year of satellite-derived sunlight and temperature, downloaded automatically
#          from PVGIS (free, no key) on the first run and saved as WEATHER_CACHE for later runs.
# "file":  a TMY file you already have (PVGIS / NSRDB .csv, PVGIS .json or any .epw) at WEATHER_FILE.
# "clearsky": no weather data, a rough guess only.
WEATHER = "pvgis"
WEATHER_FILE = os.path.join(DOWNLOADS_DIR, "tmy.csv")   # only used with WEATHER = "file"
CLEAR_SKY_FACTOR = 0.72   # Clear-sky fallback: share of clear-sky sunlight that arrives on average

# ---- ROOF ----
ROOF_SETBACK_M = 0.45     # Clear border along every facet edge (fire codes often ask 18-36 in)
OBSTRUCTION_M = 0.20      # Points this far above the roof plane (vents, chimneys...) block panels
MIN_ROOF_YIELD_PCT = 0.75 # Skip roof spots producing less than this share of the site's best
                          # possible (unshaded, ideal tilt) - mostly north faces and heavy shade

# ---- GROUND MOUNT ----
GROUND_TILT_DEG = None    # None = best tilt for the site; or a fixed tilt
GROUND_PANELS_HIGH = 2    # Panels per rack, stacked up the slope, portrait (2 = "2P" racking)
GROUND_CLEARANCE_M = 0.8  # Lowest panel edge above the ground
GROUND_MAINT_M = 1.0      # Clear border around the array (mowing / service)
GROUND_MAX_SLOPE_PCT = 15 # Steepest ground allowed
GROUND_SETBACK_M = 3.0    # From buildings and trees
PROPERTY_SETBACK_M = 3.0  # Inside PROPERTY_GEOJSON
EDGE_MARGIN_M = 5.0       # Inside the edge of the drone data when there's no property polygon
OPEN_MAX_HEIGHT_M = 0.6   # Taller than this above the ground = not open (shrubs, cars, fences)
AVOID_PAVEMENT = True     # Skip grey, unvegetated flat ground (driveways, roads, gravel)
N_SITES = 3               # Ranked ground sites to show
SITE_SPACING_M = 10.0     # Alternative sites are at least this far from each other

# ---- SHADE MODEL ----
DSM_CELL_M = 0.5          # Surface-model cell for shade (trees, buildings)
GRID_M = 1.0              # Ground-search grid
HORIZON_GRID_M = 2.0      # Shade is simulated every this many meters on open land
HORIZON_DIST_M = 120.0    # How far to look for shade-casting objects
N_AZ = 36                 # Horizon directions (every 10 deg)
GROUND_OPEN_WINDOW_M = 25.0   # Terrain model: removes objects narrower than this (buildings, trees)
CHUNK_POINTS = 5_000_000
POINT_PAD_M = 15.0        # Point cloud read around the roof for plane fitting

# Roof plane fitting
RANSAC_ITERS = 300
RANSAC_THRESH_M = 0.05
RANSAC_MIN_NZ = 0.20
RANSAC_MAX_PTS = 5000

# Auto roof-face detection (FACET_SOURCE = "auto"), Rooftopreport.py's method with local ground height
AUTO_MIN_HEIGHT_M = 2.0
AUTO_VOXEL_M = 0.20
AUTO_K = 12
AUTO_MAX_CURV = 0.03
AUTO_MIN_NZ = 0.30
AUTO_ANGLE_DEG = 8.0
AUTO_PLANE_DIST_M = 0.06
AUTO_MIN_PTS = 25
AUTO_MIN_AREA_M2 = 1.5
AUTO_RASTER_M = 0.10
AUTO_GAP_M = 0.6
AUTO_SIMPLIFY_M = 0.30

# Chart colors (validated categorical pair + one sequential hue each)
ROOF_COLOR, GROUND_COLOR = "#257de0", "#f47230"
YIELD_CMAP = LinearSegmentedColormap.from_list("yield", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
LAND_CMAP = LinearSegmentedColormap.from_list("land", ["#fde3d3", "#f8a77d", "#f47230", "#a8410f"])
NAVY = "#1B365D"
M_TO_FT = 3.2808399


# ==========================================
# INPUTS
# ==========================================
def check_inputs():
    errors = 0
    if FACET_SOURCE not in ("geojson", "auto"):
        print(f"ERROR: FACET_SOURCE must be 'geojson' or 'auto', got {FACET_SOURCE!r}", file=sys.stderr)
        sys.exit(1)
    need = {"LAZ_PATH": LAZ_PATH}
    if FACET_SOURCE == "geojson":
        need["GEOJSON_PATH"] = GEOJSON_PATH
    for k in ("PROPERTY_GEOJSON", "EXCLUDE_GEOJSON", "ROOF_ROI_GEOJSON"):
        if globals()[k]:
            need[k] = globals()[k]
    for k, p in need.items():
        if not os.path.isfile(p):
            print(f"ERROR: {k} not found: {p}", file=sys.stderr)
            errors += 1
    if not os.path.isfile(ORTHO_PATH):
        print(f"WARNING: orthophoto not found: {ORTHO_PATH} (maps drawn without it)", file=sys.stderr)
    if not os.path.isdir(OUT_DIR):
        print(f"ERROR: output folder does not exist: {OUT_DIR}", file=sys.stderr)
        errors += 1
    if not (ROOF_SOLAR or GROUND_SOLAR):
        print("ERROR: ROOF_SOLAR and GROUND_SOLAR are both False", file=sys.stderr)
        errors += 1
    if errors:
        sys.exit(1)


def load_polygons(path, crs):
    """All polygons in a GeoJSON, in the point cloud CRS (lon/lat is reprojected)."""
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    feats = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    geoms = [shapely.geometry.shape(ft["geometry"]) for ft in feats
             if ft.get("geometry") and ft["geometry"]["type"] in ("Polygon", "MultiPolygon")]
    if not geoms:
        return None
    g = shapely.union_all(geoms)
    b = g.bounds
    if abs(b[0]) <= 180 and abs(b[1]) <= 90:
        g = shp_transform(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform, g)
    return shapely.force_2d(g)


def load_ortho(bounds, max_px=2400):
    """Orthophoto over `bounds`, downsampled to at most max_px on a side. (img, extent) or (None, None)."""
    if not os.path.isfile(ORTHO_PATH):
        return None, None
    with rasterio.open(ORTHO_PATH) as src:
        win = from_bounds(*bounds, transform=src.transform)
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width <= 0 or win.height <= 0:
            return None, None
        scale = min(1.0, max_px / max(win.width, win.height))
        shape_out = (max(1, int(win.height * scale)), max(1, int(win.width * scale)))
        bands = list(range(1, min(src.count, 4) + 1))
        img = src.read(bands, window=win, out_shape=(len(bands),) + shape_out, resampling=Resampling.average)
        img = np.transpose(img, (1, 2, 0))
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        if img.dtype != np.uint8:
            img = np.clip(img / max(img.max(), 1) * 255, 0, 255).astype(np.uint8)
        wb = rasterio.windows.bounds(win, src.transform)
        return img, [wb[0], wb[2], wb[1], wb[3]]


# ==========================================
# POINT CLOUD, ROOF PLANES & ROOF-FACE DETECTION
# (the same methods as Rooftopreport.py, kept here so this script runs on its own)
# ==========================================
def fit_plane_svd(pts):
    """Fit 3D plane to (N, 3) points. Returns unit normal (c >= 0) and centroid."""
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    return normal / np.linalg.norm(normal), centroid


def ransac_plane(pts, seed=0):
    """Robust plane fit. Returns (normal, centroid) or None."""
    if len(pts) < 3:
        return None
    rng = np.random.default_rng(seed)
    if len(pts) > RANSAC_MAX_PTS:
        pts = pts[rng.choice(len(pts), RANSAC_MAX_PTS, replace=False)]

    best_inl, best_cnt = None, 0
    for _ in range(RANSAC_ITERS):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if abs(n[2]) < RANSAC_MIN_NZ:
            continue
        inl = np.abs((pts - s[0]) @ n) < RANSAC_THRESH_M
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt, best_inl = cnt, inl
    if best_inl is None or best_cnt < 3:
        return None
    return fit_plane_svd(pts[best_inl])


def plane_z(x, y, normal, centroid):
    """Evaluate Z on a plane defined by (normal, centroid) at (x, y)."""
    a, b, c = normal
    if abs(c) < 1e-6:
        return centroid[2]
    return centroid[2] - (a * (x - centroid[0]) + b * (y - centroid[1])) / c


def clean_polygon(geom):
    """Largest valid Polygon from a geometry, or None."""
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    if not geom.is_valid:
        geom = geom.buffer(0)  # note: drops Z
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_empty or geom.geom_type != "Polygon":
        return None
    return geom


def points_in_polygon(poly, pts):
    """Points whose XY fall inside the polygon (bbox prefilter, then exact test)."""
    minx, miny, maxx, maxy = poly.bounds
    box = (pts[:, 0] >= minx) & (pts[:, 0] <= maxx) & (pts[:, 1] >= miny) & (pts[:, 1] <= maxy)
    sub = pts[box]
    if len(sub) == 0:
        return sub
    return sub[shapely.contains_xy(poly, sub[:, 0], sub[:, 1])]


def is_copc(path):
    """True if the file carries the COPC VLR (supports spatial queries)."""
    try:
        with laspy.open(path) as r:
            return any(getattr(v, "user_id", "") == "copc" for v in r.header.vlrs)
    except Exception:
        return False


def read_points(bounds, pad):
    """Read only the points near the roof. COPC: spatial query. Otherwise: chunked stream + crop."""
    minx, miny, maxx, maxy = bounds
    lo = (minx - pad, miny - pad)
    hi = (maxx + pad, maxy + pad)

    if is_copc(LAZ_PATH):
        try:
            with laspy.CopcReader.open(LAZ_PATH) as reader:
                las = reader.query(laspy.Bounds(mins=np.array(lo), maxs=np.array(hi)))
            return np.vstack((las.x, las.y, las.z)).T
        except Exception as e:
            print(f"WARNING: COPC query failed ({e}); streaming the file instead.", file=sys.stderr)
    else:
        print("Non-COPC point cloud detected: streaming in chunks (slower than COPC).")

    parts = []
    with laspy.open(LAZ_PATH) as reader:
        for chunk in reader.chunk_iterator(CHUNK_POINTS):
            x, y = np.asarray(chunk.x), np.asarray(chunk.y)
            m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            if m.any():
                parts.append(np.vstack((x[m], y[m], np.asarray(chunk.z)[m])).T)
    return np.vstack(parts) if parts else np.empty((0, 3))


def crop_xy(pts, bounds, pad):
    m = ((pts[:, 0] >= bounds[0] - pad) & (pts[:, 0] <= bounds[2] + pad) &
         (pts[:, 1] >= bounds[1] - pad) & (pts[:, 1] <= bounds[3] + pad))
    return pts[m]


def read_crs():
    """CRS from the LAZ header, falling back to the orthophoto CRS."""
    with laspy.open(LAZ_PATH) as r:
        crs = r.header.parse_crs()
    if crs is None and os.path.isfile(ORTHO_PATH):
        with rasterio.open(ORTHO_PATH) as src:
            crs = src.crs
    return crs


def load_geojson_facets(laz_crs):
    """Facet polygons from the WebODM measurements GeoJSON."""
    with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
        gj = json.load(f)
    features = gj.get("features", [])
    if not features:
        print("ERROR: no features found in GeoJSON.", file=sys.stderr)
        sys.exit(1)

    first_bounds = shape(features[0]["geometry"]).bounds
    needs_reproj = abs(first_bounds[0]) <= 180 and abs(first_bounds[1]) <= 90
    transformer = None
    if needs_reproj:
        if laz_crs is None:
            print("ERROR: GeoJSON looks like lon/lat but the point cloud has no CRS to reproject to.", file=sys.stderr)
            sys.exit(1)
        transformer = Transformer.from_crs("EPSG:4326", laz_crs, always_xy=True)

    raw_facets = []
    for feat in features:
        geom = shape(feat["geometry"])
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if transformer:
            geom = transform(transformer.transform, geom)
        had_z = geom.has_z
        poly = clean_polygon(geom)
        if poly is None:
            print(f"WARNING: skipping invalid/empty polygon '{feat.get('properties', {}).get('name')}'.", file=sys.stderr)
            continue
        raw_facets.append({
            "poly": poly,
            "has_z": had_z and poly.has_z,
            "name": (feat.get("properties") or {}).get("name"),
            # optional grouping: give faces of one building the same "structure" value
            "structure": (feat.get("properties") or {}).get("structure")
                         or (feat.get("properties") or {}).get("building"),
        })
    if not raw_facets:
        print("ERROR: no usable polygon features in GeoJSON.", file=sys.stderr)
        sys.exit(1)
    return raw_facets


def load_roi(laz_crs):
    """First polygon of ROOF_ROI_GEOJSON, in the point cloud CRS."""
    with open(ROOF_ROI_GEOJSON, "r", encoding="utf-8") as f:
        gj = json.load(f)
    geoms = [shape(ft["geometry"]) for ft in gj.get("features", [])
             if ft["geometry"]["type"] in ("Polygon", "MultiPolygon")]
    if not geoms:
        print("ERROR: no polygon found in ROOF_ROI_GEOJSON.", file=sys.stderr)
        sys.exit(1)
    geom = geoms[0]
    b = geom.bounds
    if abs(b[0]) <= 180 and abs(b[1]) <= 90:
        if laz_crs is None:
            print("ERROR: ROI looks like lon/lat but the point cloud has no CRS to reproject to.", file=sys.stderr)
            sys.exit(1)
        geom = transform(Transformer.from_crs("EPSG:4326", laz_crs, always_xy=True).transform, geom)
    return clean_polygon(geom)


def auto_facets(laz_crs):
    """
    Detect roof planes from the point cloud: thin points above ground, estimate normals,
    keep planar/non-vertical points, grow regions of similar normal, then turn the regions
    into a gap-free polygon partition via a raster (nearest-plane fill across seams).
    Returns (raw_facets, points read).
    """
    try:
        from scipy import ndimage as ndi
        from scipy.spatial import cKDTree
    except ImportError:
        print("ERROR: FACET_SOURCE='auto' needs scipy (pip install scipy).", file=sys.stderr)
        sys.exit(1)

    roi = load_roi(laz_crs) if ROOF_ROI_GEOJSON else None
    if roi is not None:
        bounds = roi.bounds
    else:
        with laspy.open(LAZ_PATH) as r:
            h = r.header
            bounds = (float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1]))
        area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
        print(f"WARNING: no ROOF_ROI_GEOJSON - detecting over the whole cloud ({area:,.0f} m2). "
              "Neighbors and outbuildings will be included; a rough ROI polygon is faster and cleaner.", file=sys.stderr)

    print("Auto mode: reading point cloud...")
    pts = read_points(bounds, POINT_PAD_M)
    if len(pts) == 0:
        print("ERROR: no points found in the detection area.", file=sys.stderr)
        sys.exit(1)
    # height above the LOCAL ground (lowest points, opened over 25 m so slopes and banks stay
    # ground while buildings are removed), so sloped lots don't count as "above ground"
    gx0, gy0 = pts[:, 0].min(), pts[:, 1].min()
    gi = ((pts[:, 0] - gx0) / 1.0).astype(np.int64)
    gj = ((pts[:, 1] - gy0) / 1.0).astype(np.int64)
    gnx, gny = gi.max() + 1, gj.max() + 1
    grid = np.full(gnx * gny, np.inf)
    np.minimum.at(grid, gj * gnx + gi, pts[:, 2])
    grid = grid.reshape(gny, gnx)
    grid = fill_nearest(np.where(np.isfinite(grid), grid, 0), np.isfinite(grid))
    w = max(3, int(GROUND_OPEN_WINDOW_M) | 1)
    grid = ndi.maximum_filter(ndi.minimum_filter(grid, size=w), size=w)
    ground = grid[gj, gi]

    cand = pts[pts[:, 2] - ground >= AUTO_MIN_HEIGHT_M]
    cand = points_in_polygon(roi, cand) if roi is not None else crop_xy(cand, bounds, 0.0)
    if len(cand) < 200:
        print(f"ERROR: only {len(cand)} points are >= {AUTO_MIN_HEIGHT_M} m above ground; "
              "lower AUTO_MIN_HEIGHT_M or check the ROI.", file=sys.stderr)
        sys.exit(1)

    # thin to one averaged point per xy cell
    vox = AUTO_VOXEL_M
    ij = np.floor((cand[:, :2] - np.array([bounds[0], bounds[1]])) / vox).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    P = pd.DataFrame(cand, columns=["x", "y", "z"]).groupby(key).mean().to_numpy()
    print(f"Auto mode: {len(cand):,} points above ground -> {len(P):,} after thinning")

    # normals + curvature from local covariance
    tree = cKDTree(P)
    k = min(AUTO_K, len(P))
    _, nbr = tree.query(P, k=k)
    normals = np.empty_like(P)
    curv = np.empty(len(P))
    for a in range(0, len(P), 200_000):
        Q = P[nbr[a:a + 200_000]]
        Qc = Q - Q.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", Qc, Qc) / k
        w, v = np.linalg.eigh(cov)
        normals[a:a + 200_000] = v[:, :, 0]
        curv[a:a + 200_000] = w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)
    normals[normals[:, 2] < 0] *= -1
    keep = (curv <= AUTO_MAX_CURV) & (normals[:, 2] >= AUTO_MIN_NZ)

    # region growing
    cos_tol = math.cos(math.radians(AUTO_ANGLE_DEG))
    labels = np.full(len(P), -1, dtype=np.int32)
    seeds = np.where(keep)[0]
    seeds = seeds[np.argsort(curv[seeds])]
    regions = []
    for sd in seeds:
        if labels[sd] != -1:
            continue
        rid = len(regions)
        n0, c0 = normals[sd], P[sd]
        members = [int(sd)]
        labels[sd] = rid
        queue = deque(members)
        next_refit = 32
        while queue:
            i = queue.popleft()
            js = nbr[i]
            js = js[labels[js] == -1]
            if len(js):
                on_plane = np.abs((P[js] - c0) @ n0) <= AUTO_PLANE_DIST_M
                # planar points must also share the normal; seam/edge points only need to lie on the plane
                ok = on_plane & (~keep[js] | ((normals[js] @ n0) >= cos_tol))
                js = js[ok]
                if len(js):
                    labels[js] = rid
                    members.extend(js.tolist())
                    queue.extend(js.tolist())
            if len(members) >= next_refit:
                n0, c0 = fit_plane_svd(P[members])
                next_refit *= 2
        if len(members) >= AUTO_MIN_PTS:
            regions.append(np.array(members))
        else:
            labels[members] = -2
    if not regions:
        print("ERROR: auto mode found no roof planes. Try raising AUTO_MAX_CURV / AUTO_ANGLE_DEG "
              "or lowering AUTO_MIN_HEIGHT_M.", file=sys.stderr)
        sys.exit(1)

    # raster of plane labels
    r = AUTO_RASTER_M
    allm = np.concatenate(regions)
    x0, y0 = P[allm, 0].min() - 1.0, P[allm, 1].min() - 1.0
    x1, y1 = P[allm, 0].max() + 1.0, P[allm, 1].max() + 1.0
    Wd, Ht = int(math.ceil((x1 - x0) / r)), int(math.ceil((y1 - y0) / r))
    L = np.zeros((Ht, Wd), dtype=np.int32)
    for rid, mem in enumerate(regions, start=1):
        col = np.clip(((P[mem, 0] - x0) / r).astype(int), 0, Wd - 1)
        row = np.clip(((y1 - P[mem, 1]) / r).astype(int), 0, Ht - 1)
        L[row, col] = rid
    # thinned points are ~AUTO_VOXEL_M apart: grow each labeled cell by one so planes are solid
    L = ndi.grey_dilation(L, size=(3, 3))

    # footprint: close seams between planes and fill holes
    n_it = max(1, int(math.ceil(AUTO_GAP_M / r / 2)))
    pad = n_it + 3
    occ = np.pad(L > 0, pad)
    closed = ndi.binary_closing(occ, structure=np.ones((3, 3), bool), iterations=n_it)
    closed = ndi.binary_fill_holes(closed)
    closed = closed[pad:-pad, pad:-pad]

    # Gap cells (seams, small holes) go to the plane on their side of the planes' intersection line,
    # so ridge/hip/valley seams come out straight. Cells far from every plane take the nearest one.
    out = np.where(closed, L, 0).astype(np.int32)
    gr, gc = np.nonzero(closed & (L == 0))
    if len(gr):
        gxy = np.column_stack((x0 + (gc + 0.5) * r, y1 - (gr + 0.5) * r))
        K = len(regions)
        planes = [fit_plane_svd(P[m]) for m in regions]
        Z = np.vstack([plane_z(gxy[:, 0], gxy[:, 1], n, c) for n, c in planes])
        D = np.empty((K, len(gxy)))
        for k in range(K):
            rr, cc = np.nonzero(L == k + 1)
            D[k] = cKDTree(np.column_stack((x0 + (cc + 0.5) * r, y1 - (rr + 0.5) * r))).query(gxy)[0]
        sgn = np.zeros((K, K))
        for k in range(K):
            pk = P[regions[k]]
            zk = plane_z(pk[:, 0], pk[:, 1], *planes[k])
            for l in range(K):
                if l != k:
                    sgn[k, l] = np.sign(np.mean(zk - plane_z(pk[:, 0], pk[:, 1], *planes[l])))
        cand = D <= AUTO_GAP_M
        cand[np.argmin(D, axis=0), np.arange(len(gxy))] = True
        ok = np.zeros_like(cand)
        for k in range(K):
            m = cand[k].copy()
            for l in range(K):
                if l != k:
                    m &= ~cand[l] | ((Z[k] - Z[l]) * sgn[k, l] >= 0)
            ok[k] = m
        pick = np.argmin(np.where(ok, D, np.inf), axis=0)
        none = ~ok.any(axis=0)
        pick[none] = np.argmin(D, axis=0)[none]
        out[gr, gc] = pick + 1

    polys = []
    for geom, val in rio_features.shapes(out, mask=out > 0, transform=from_origin(x0, y1, r, r)):
        if val > 0:
            polys.append(shape(geom))
    try:
        polys = list(shapely.coverage_simplify(np.array(polys, dtype=object), AUTO_SIMPLIFY_M))
    except Exception:
        polys = [g.simplify(AUTO_SIMPLIFY_M, preserve_topology=True) for g in polys]

    cleaned = []
    for g in polys:
        g = clean_polygon(g)
        if g is not None and g.area >= AUTO_MIN_AREA_M2:
            cleaned.append(g)
    cleaned.sort(key=lambda g: g.area, reverse=True)
    if not cleaned:
        print("ERROR: auto mode produced no facets above AUTO_MIN_AREA_M2.", file=sys.stderr)
        sys.exit(1)
    print(f"Auto mode: detected {len(cleaned)} facet(s) - review the facet map before relying on the numbers.")
    raw_facets = [{"poly": g, "has_z": False, "name": f"F{i + 1}"} for i, g in enumerate(cleaned)]
    return raw_facets, pts


def main_building(facets):
    """The biggest group of touching roof faces (faces within 1 m join one building)."""
    blobs = shapely.union_all([f["poly"].buffer(0.5) for f in facets])
    parts = list(blobs.geoms) if hasattr(blobs, "geoms") else [blobs]
    return max(parts, key=lambda g: g.area).buffer(-0.5)


# ==========================================
# WEATHER & SUN
# ==========================================
def read_weather_file(path):
    """Typical-year weather from a downloaded file: PVGIS (csv/json/epw), NSRDB csv or any EPW.
    Returns (DataFrame with UTC index and ghi/dni/dhi/temp_air, label, (lat, lon) or None)."""
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    meta_ll = None
    if ext == ".epw":
        df, meta = pvlib.iotools.read_epw(path)
        label = f"EPW weather file ({meta.get('city', '')} {name})".replace("( ", "(")
        meta_ll = (float(meta["latitude"]), float(meta["longitude"]))
    elif ext == ".json":
        df, meta = pvlib.iotools.read_pvgis_tmy(path, pvgis_format="json", map_variables=True)[:2]
        label = f"PVGIS typical year ({name})"
        meta_ll = pvgis_ll(meta)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.readline()
        if head.lower().startswith("latitude"):                      # PVGIS csv
            df, meta = pvlib.iotools.read_pvgis_tmy(path, pvgis_format="csv", map_variables=True)[:2]
            label = f"PVGIS typical year ({name})"
            meta_ll = pvgis_ll(meta)
        else:                                                         # NSRDB csv (PSM3 / PSM4 / TMY)
            df, meta_ll = read_nsrdb_csv(path)
            label = f"NSRDB typical year ({name})"
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df = df.copy()
    df.index = df.index.tz_convert("UTC")
    missing = [c for c in ("ghi", "dni", "dhi", "temp_air") if c not in df.columns]
    if missing:
        raise ValueError(f"{name} has no {', '.join(missing)} column(s) - not a supported weather file")
    df = df[["ghi", "dni", "dhi", "temp_air"]].astype(float)
    step = pd.Series(df.index).diff().median()
    if step < pd.Timedelta(minutes=55):            # half-hourly / 15-min data -> hourly averages
        df = df.resample("1h").mean().dropna()
    return df, label, meta_ll


def pvgis_ll(meta):
    try:
        loc = meta.get("inputs", meta)
        loc = loc.get("location", loc)
        return float(loc["latitude"]), float(loc["longitude"])
    except Exception:
        return None


def read_nsrdb_csv(path):
    """NSRDB data-viewer CSV: 2 metadata lines, then Year,Month,Day,Hour,Minute,GHI,DNI,DHI,Temperature..."""
    try:
        df, meta = pvlib.iotools.read_nsrdb_psm4(path, map_variables=True)
        return df, (float(meta["Latitude"]), float(meta["Longitude"]))
    except Exception:
        pass
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = [f.readline() for _ in range(5)]
    hdr = next(i for i, ln in enumerate(first) if "Year" in ln.split(",") or ",Year," in ln)
    meta = pd.read_csv(path, nrows=1) if hdr >= 2 else pd.DataFrame()
    data = pd.read_csv(path, skiprows=hdr)
    tz = float(meta["Time Zone"].iloc[0]) if "Time Zone" in meta else 0.0
    t = pd.to_datetime(data[["Year", "Month", "Day", "Hour", "Minute"]].rename(columns=str.lower))
    idx = pd.DatetimeIndex(t) - pd.Timedelta(hours=tz)              # local standard time -> UTC
    df = pd.DataFrame({"ghi": data["GHI"].to_numpy(), "dni": data["DNI"].to_numpy(), "dhi": data["DHI"].to_numpy(),
                       "temp_air": data["Temperature"].to_numpy()}, index=idx.tz_localize("UTC"))
    ll = None
    if "Latitude" in meta and "Longitude" in meta:
        ll = (float(meta["Latitude"].iloc[0]), float(meta["Longitude"].iloc[0]))
    return df, ll


def load_weather(lat, lon):
    """Hourly ghi/dni/dhi/temp_air for a typical year. Returns (DataFrame, source text)."""
    if WEATHER == "file":
        if WEATHER_FILE and os.path.isfile(WEATHER_FILE):
            df, label, ll = read_weather_file(WEATHER_FILE)
            if ll and math.hypot(ll[0] - lat, (ll[1] - lon) * math.cos(math.radians(lat))) * 111 > 50:
                print(f"WARNING: the weather file is for {ll[0]:.3f}, {ll[1]:.3f}, more than 50 km from the site.",
                      file=sys.stderr)
            return df, label
        if os.path.isfile(WEATHER_CACHE):      # saved by an earlier WEATHER = "pvgis" run
            df = pd.read_csv(WEATHER_CACHE, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
            return df, "PVGIS typical meteorological year (saved earlier)"
        print(f"WARNING: no weather file at {WEATHER_FILE}. Using a clear-sky estimate x {CLEAR_SKY_FACTOR} - "
              "production numbers are rough. Download a TMY file (see WEATHER_FILE in the settings).", file=sys.stderr)
    if WEATHER == "pvgis":
        if os.path.isfile(WEATHER_CACHE):
            df = pd.read_csv(WEATHER_CACHE, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
            return df, "PVGIS typical meteorological year (cached)"
        try:
            print("Downloading a typical weather year from PVGIS...")
            res = pvlib.iotools.get_pvgis_tmy(lat, lon, map_variables=True, timeout=60)
            df = res[0] if isinstance(res, tuple) else res
            df = df[["ghi", "dni", "dhi", "temp_air"]].astype(float)
            df.to_csv(WEATHER_CACHE)
            return df, "PVGIS typical meteorological year"
        except Exception as e:
            print(f"WARNING: PVGIS weather download failed ({e}). Using a clear-sky estimate x "
                  f"{CLEAR_SKY_FACTOR} - production numbers are rough.", file=sys.stderr)
    times = pd.date_range("2025-01-01 00:30", periods=8760, freq="h", tz="UTC")
    loc = pvlib.location.Location(lat, lon)
    try:
        cs = loc.get_clearsky(times)                                   # Ineichen
    except Exception:
        ghi = loc.get_clearsky(times, model="haurwitz")["ghi"]
        sp = loc.get_solarposition(times)
        e = pvlib.irradiance.erbs(ghi, sp["zenith"], times)
        cs = pd.DataFrame({"ghi": ghi, "dni": e["dni"], "dhi": e["dhi"]})
    df = cs[["ghi", "dni", "dhi"]] * CLEAR_SKY_FACTOR
    df["temp_air"] = 15.0
    return df, f"clear-sky model x {CLEAR_SKY_FACTOR} (rough - no weather data)"


def prepare_sun(df, lat, lon):
    """Daylight hours with sun position and irradiance, as numpy arrays."""
    sp = pvlib.solarposition.get_solarposition(df.index, lat, lon)
    day = (sp["apparent_zenith"] < 89.5).to_numpy() & (df["ghi"].to_numpy() > 0)
    d, s = df[day], sp[day]
    return {
        "zen": s["apparent_zenith"].to_numpy(), "az": s["azimuth"].to_numpy(),
        "el": 90.0 - s["apparent_zenith"].to_numpy(),
        "ghi": d["ghi"].to_numpy(), "dni": d["dni"].to_numpy(), "dhi": d["dhi"].to_numpy(),
        "dni_extra": pvlib.irradiance.get_extra_radiation(d.index).to_numpy(),
        "temp": d["temp_air"].to_numpy(), "month": d.index.month.to_numpy(),
    }


def surface_irradiance(sun, tilt, azimuth):
    """Plane-of-array beam, sky-diffuse and ground-reflected W/m2 per daylight hour."""
    irr = pvlib.irradiance.get_total_irradiance(
        tilt, azimuth, sun["zen"], sun["az"], sun["dni"], sun["ghi"], sun["dhi"],
        dni_extra=sun["dni_extra"], model="haydavies", albedo=ALBEDO)
    f = lambda k: np.clip(np.nan_to_num(np.asarray(irr[k], dtype=float)), 0, None)
    return f("poa_direct"), f("poa_sky_diffuse"), f("poa_ground_diffuse")


def hourly_kwh_per_kw(sun, comps, unshaded=None, svf=None):
    """kWh per kW of panels for each daylight hour, shape (N, T). unshaded: (N, T) bool."""
    direct, sky, ground = comps
    if unshaded is None:
        poa = (direct + sky + ground)[None, :]
    else:
        poa = direct[None, :] * unshaded + sky[None, :] * svf[:, None] + ground[None, :]
    tcell = sun["temp"][None, :] + poa / 800.0 * (NOCT_C - 20.0)
    return poa / 1000.0 * (1 + TEMP_COEFF * (tcell - 25.0)) * (1 - SYSTEM_LOSSES) * INVERTER_EFF


def unshaded_mask(sun, horizon):
    """(N, T) True where the sun is above each point's horizon."""
    k = np.round(sun["az"] / (360.0 / N_AZ)).astype(int) % N_AZ
    return sun["el"][None, :] > horizon[:, k]


def annual_yield(sun, comps, horizon, svf, chunk=2000):
    """Annual kWh/kW for many points sharing one orientation."""
    out = np.empty(len(horizon))
    for s in range(0, len(horizon), chunk):
        sl = slice(s, s + chunk)
        out[sl] = hourly_kwh_per_kw(sun, comps, unshaded_mask(sun, horizon[sl]), svf[sl]).sum(axis=1)
    return out


# ==========================================
# POINT CLOUD -> SURFACE / TERRAIN GRIDS
# ==========================================
def rasterize_cloud():
    """Stream the WHOLE cloud into DSM_CELL_M grids: highest z, lowest z, lowest ground-class z,
    point count and mean color. Returns a dict with the grids and the grid origin."""
    c = DSM_CELL_M
    with laspy.open(LAZ_PATH) as r:
        h = r.header
        x0, y0 = float(h.mins[0]), float(h.mins[1])
        x1, y1 = float(h.maxs[0]), float(h.maxs[1])
        nx, ny = int(math.ceil((x1 - x0) / c)) + 1, int(math.ceil((y1 - y0) / c)) + 1
        n = nx * ny
        zmax, zmin, gmin = np.full(n, -np.inf), np.full(n, np.inf), np.full(n, np.inf)
        cnt = np.zeros(n)
        rgb = np.zeros((3, n))
        dims = set(h.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= dims
        cmax, n_ground = 0.0, 0
        print(f"Reading the whole point cloud ({h.point_count:,} points)...")
        for chunk in r.chunk_iterator(CHUNK_POINTS):
            x, y, z = np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.z)
            flat = np.clip(((y1 - y) / c).astype(np.int64), 0, ny - 1) * nx + np.clip(((x - x0) / c).astype(np.int64), 0, nx - 1)
            np.maximum.at(zmax, flat, z)
            np.minimum.at(zmin, flat, z)
            cnt += np.bincount(flat, minlength=n)
            if has_rgb:
                for k, col in enumerate(("red", "green", "blue")):
                    v = np.asarray(chunk[col], dtype=float)
                    cmax = max(cmax, v.max() if len(v) else 0)
                    rgb[k] += np.bincount(flat, weights=v, minlength=n)
            cls = np.asarray(chunk.classification)
            g = cls == 2
            if g.any():
                n_ground += int(g.sum())
                np.minimum.at(gmin, flat[g], z[g])
    shp = (ny, nx)
    out = {"x0": x0, "y1": y1, "cell": c, "zmax": zmax.reshape(shp), "zmin": zmin.reshape(shp),
           "gmin": gmin.reshape(shp), "cnt": cnt.reshape(shp), "n_ground": n_ground,
           "rgb": None}
    if has_rgb:
        out["rgb_sum"] = rgb.reshape((3,) + shp) / (65535.0 if cmax > 255 else 255.0)
    return out


def block(a, f, how):
    """Reduce a 2D grid by an integer factor f (how: 'max', 'min', 'sum')."""
    ny, nx = a.shape[-2:]
    py, px = (-ny) % f, (-nx) % f
    fill = {"max": -np.inf, "min": np.inf, "sum": 0}[how]
    pad = [(0, 0)] * (a.ndim - 2) + [(0, py), (0, px)]
    a = np.pad(a, pad, constant_values=fill)
    s = a.shape[:-2] + (a.shape[-2] // f, f, a.shape[-1] // f, f)
    return getattr(a.reshape(s), how)(axis=(-3, -1))


def fill_nearest(a, valid):
    if valid.all():
        return a
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def build_terrain(G):
    """1 m grids for the ground search: DTM, height above ground, slope, open/pavement masks."""
    f = int(round(GRID_M / G["cell"]))
    zmax = block(G["zmax"], f, "max")
    zmin = block(G["zmin"], f, "min")
    cnt = block(G["cnt"], f, "sum")
    data = cnt > 0
    use_class = G["n_ground"] > 0.05 * G["cnt"].sum()
    base = block(G["gmin"], f, "min") if use_class else zmin
    ok = np.isfinite(base)
    if ok.sum() < 10:
        base, ok = zmin, np.isfinite(zmin)
    base = fill_nearest(np.where(ok, base, 0), ok)
    w = max(3, int(GROUND_OPEN_WINDOW_M / GRID_M) | 1)
    dtm = ndi.maximum_filter(ndi.minimum_filter(base, size=w), size=w)   # opening: drops buildings/trees
    dtm = np.minimum(ndi.uniform_filter(dtm, 5), base) if not use_class else ndi.uniform_filter(base, 3)
    ndsm = np.where(data, fill_nearest(np.where(data, zmax, 0), data) - dtm, 0)
    gy, gx = np.gradient(ndi.uniform_filter(dtm, 5), GRID_M)
    slope_pct = np.hypot(gx, gy) * 100
    T = {"x0": G["x0"], "y1": G["y1"], "cell": GRID_M, "dtm": dtm, "ndsm": ndsm, "data": data,
         "slope": slope_pct, "pavement": np.zeros_like(data), "terrain_src":
         "ground-classified points" if use_class else "lowest points, buildings/trees filtered out"}
    if "rgb_sum" in G:
        s = block(G["rgb_sum"], f, "sum") / np.maximum(cnt, 1)
        mx, mn = s.max(axis=0), s.min(axis=0)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        exg = (2 * s[1] - s[0] - s[2]) / np.maximum(s.sum(axis=0), 1e-6)
        T["pavement"] = data & (sat < 0.12) & (exg < 0.03) & (mx > 0.2) & (ndsm < OPEN_MAX_HEIGHT_M)
        T["pavement"] = ndi.binary_opening(T["pavement"], iterations=1)   # specks of grey are not a driveway
    return T


def horizon_angles(G, px, py, pz):
    """Horizon elevation (deg) in N_AZ directions for each point, from the surface model."""
    dsm = np.where(np.isfinite(G["zmax"]), G["zmax"], -np.inf)
    ny, nx = dsm.shape
    c = G["cell"]
    d, v = [], 0.75
    while v <= HORIZON_DIST_M:
        d.append(v)
        v = max(v * 1.05, v + 0.25)
    d = np.asarray(d)
    H = np.zeros((len(px), N_AZ), dtype=np.float32)
    for k in range(N_AZ):
        a = np.radians(k * 360.0 / N_AZ)
        ux, uy = np.sin(a), np.cos(a)
        for s in range(0, len(px), 3000):
            sl = slice(s, s + 3000)
            ix = ((px[sl, None] + d * ux - G["x0"]) / c).astype(np.int64)
            iy = ((G["y1"] - (py[sl, None] + d * uy)) / c).astype(np.int64)
            inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            z = np.where(inside, dsm[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)], -np.inf)
            H[sl, k] = np.maximum(np.arctan2(z - pz[sl, None], d).max(axis=1), 0)
    return np.degrees(H)


def sky_view(horizon_deg):
    """Share of the sky dome visible above the horizon (isotropic sky)."""
    return np.cos(np.radians(horizon_deg)) ** 2 @ np.full(N_AZ, 1.0 / N_AZ)


def rasterize_geom(geom, T, shape):
    if geom is None or geom.is_empty:
        return np.zeros(shape, dtype=bool)
    tr = from_origin(T["x0"], T["y1"], T["cell"], T["cell"])
    return rio_features.rasterize([(geom, 1)], out_shape=shape, transform=tr, all_touched=True).astype(bool)


# ==========================================
# ROOF
# ==========================================
def drop_leafy(raw_facets, G):
    """Auto mode: tree crowns can look like roof planes; drop faces whose points are leaf-green."""
    if "rgb_sum" not in G:
        return raw_facets
    rgb = G["rgb_sum"] / np.maximum(G["cnt"], 1)
    exg = (2 * rgb[1] - rgb[0] - rgb[2]) / np.maximum(rgb.sum(axis=0), 1e-6)
    tr = from_origin(G["x0"], G["y1"], G["cell"], G["cell"])
    keep = []
    for rf in raw_facets:
        m = rio_features.rasterize([(rf["poly"], 1)], out_shape=exg.shape, transform=tr).astype(bool) & (G["cnt"] > 0)
        if m.any() and np.median(exg[m]) > 0.05:
            print(f"Auto mode: skipping face {rf['name']} - leaf-green, probably a tree.")
            continue
        keep.append(rf)
    if not keep:
        print("ERROR: every detected roof face looks like a tree. Trace the faces (FACET_SOURCE = 'geojson') "
              "or set ROOF_ROI_GEOJSON.", file=sys.stderr)
        sys.exit(1)
    return keep


def fit_facets(raw_facets):
    """Plane, tilt, azimuth and obstructions for each traced/detected roof face."""
    b = (min(f["poly"].bounds[0] for f in raw_facets), min(f["poly"].bounds[1] for f in raw_facets),
         max(f["poly"].bounds[2] for f in raw_facets), max(f["poly"].bounds[3] for f in raw_facets))
    pts = read_points(b, 2.0)
    out = []
    for i, rf in enumerate(raw_facets):
        poly = rf["poly"]
        inside = points_in_polygon(poly, pts)
        fit = ransac_plane(inside, seed=i) if len(inside) >= 10 else None
        if fit is None:
            print(f"WARNING: no roof plane for facet {rf['name'] or i + 1} - skipped for solar.", file=sys.stderr)
            continue
        normal, centroid = fit
        tilt = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
        az = float(np.degrees(np.arctan2(normal[0], normal[1])) % 360) if tilt > 2 else 180.0
        # things sticking up from the roof (vents, chimneys, skylight curbs, branches)
        resid = (inside - centroid) @ normal
        up = inside[resid > OBSTRUCTION_M]
        obst = None
        if len(up):
            pts_geom = shapely.points(up[:, 0], up[:, 1])
            obst = shapely.union_all(shapely.buffer(pts_geom, 0.25, quad_segs=2))
        out.append({"name": rf["name"] or f"F{i + 1}", "poly": poly, "normal": normal, "centroid": centroid,
                    "tilt": tilt, "azimuth": az, "obst": obst})
    return out


def compass(az):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((az + 22.5) % 360 // 45)]


def pack_panels(f):
    """Most panels that fit on the usable part of a facet. Returns a list of plan-view polygons."""
    usable = f["poly"].buffer(-ROOF_SETBACK_M, join_style="mitre")
    if f["obst"] is not None:
        usable = usable.difference(f["obst"])
    if usable.is_empty:
        return []
    n = f["normal"]
    h = math.hypot(n[0], n[1])
    d = np.array([n[0] / h, n[1] / h]) if f["tilt"] > 2 else np.array([0.0, -1.0])   # downslope
    e = np.array([-d[1], d[0]])                                                         # along the eave
    U = shapely.affinity.affine_transform(usable, [e[0], e[1], d[0], d[1], 0, 0])       # (t, s) frame
    shapely.prepare(U)
    t0, s0, t1, s1 = U.bounds
    cos_t = math.cos(math.radians(f["tilt"]))
    best = []
    for a, b in ((PANEL_W_M, PANEL_L_M), (PANEL_L_M, PANEL_W_M)):     # portrait, landscape
        pa, pb = a + 0.02, (b + 0.02) * cos_t
        for ft in (0, .25, .5, .75):
            for fs in (0, .25, .5, .75):
                ts = np.arange(t0 + ft * pa, t1 - a * 0.99, pa)
                ss = np.arange(s0 + fs * pb, s1 - b * cos_t * 0.99, pb)
                if not len(ts) or not len(ss):
                    continue
                T, S = np.meshgrid(ts, ss)
                boxes = shapely.box(T.ravel(), S.ravel(), T.ravel() + a, S.ravel() + b * cos_t)
                ok = shapely.contains(U, boxes)
                if ok.sum() > len(best):
                    best = list(boxes[ok])
    back = [e[0], d[0], e[1], d[1], 0, 0]
    return [shapely.affinity.affine_transform(p, back) for p in best]


def roof_solar(facets, G, sun, best_yield):
    """Panels on every facet with their yearly yield (shade from the surface model)."""
    panels = []
    for fi, f in enumerate(facets):
        polys = pack_panels(f)
        if not polys:
            continue
        cx = np.array([p.centroid.x for p in polys])
        cy = np.array([p.centroid.y for p in polys])
        cz = plane_z(cx, cy, f["normal"], f["centroid"]) + 0.15
        hz = horizon_angles(G, cx, cy, cz)
        comps = surface_irradiance(sun, f["tilt"], f["azimuth"])
        y = annual_yield(sun, comps, hz, sky_view(hz))
        y_open = float(hourly_kwh_per_kw(sun, comps).sum())
        for k, p in enumerate(polys):
            panels.append({"facet": f["name"], "facet_i": fi, "poly": p, "x": cx[k], "y": cy[k],
                           "tilt": f["tilt"], "azimuth": f["azimuth"], "yield": y[k], "open_yield": y_open,
                           "horizon": hz[k]})
    if not panels:
        return panels, []
    kw_panel = PANEL_WATTS / 1000.0
    good = sorted([p for p in panels if p["yield"] >= MIN_ROOF_YIELD_PCT * best_yield], key=lambda p: -p["yield"])
    if ANNUAL_USAGE_KWH:
        target, total, chosen = ANNUAL_USAGE_KWH * TARGET_OFFSET, 0.0, []
        for p in good:
            if total >= target:
                break
            chosen.append(p)
            total += p["yield"] * kw_panel
    else:
        chosen = good
    ids = {id(p) for p in chosen}
    for p in panels:
        p["used"] = id(p) in ids
    return panels, chosen


# ==========================================
# GROUND MOUNT
# ==========================================
def winter_shadow(lat, lon, row_h, array_az):
    """Shadow reach behind a rack of height row_h at 10 am solar time on the winter solstice."""
    yr = date.today().year
    day = f"{yr}-12-21" if lat >= 0 else f"{yr}-06-21"
    t = pd.date_range(day, periods=24 * 60, freq="min", tz="UTC")
    sp = pvlib.solarposition.get_solarposition(t, lat, lon)
    noon = sp["apparent_elevation"].idxmax()
    s = sp.loc[noon - pd.Timedelta(hours=2)]
    el = max(float(s["apparent_elevation"]), 5.0)
    return row_h / math.tan(math.radians(el)) * max(math.cos(math.radians(float(s["azimuth"]) - array_az)), 0.3)


def array_shapes(n_panels, tilt, lat, lon, array_az):
    """Candidate rectangular layouts (rows of racks) for n_panels. Each: dict with size in m."""
    hi = GROUND_PANELS_HIGH
    slant = hi * PANEL_L_M + (hi - 1) * 0.02
    depth = slant * math.cos(math.radians(tilt))
    top = GROUND_CLEARANCE_M + slant * math.sin(math.radians(tilt))
    pitch = depth + min(winter_shadow(lat, lon, top - GROUND_CLEARANCE_M * 0.5, array_az), 3 * depth)
    cols_total = int(math.ceil(n_panels / hi))
    shapes = []
    for rows in range(1, 9):
        cols = int(math.ceil(cols_total / rows))
        if rows > 1 and cols < 4:
            break
        L = cols * (PANEL_W_M + 0.02)
        D = (rows - 1) * pitch + depth
        W, H = L + 2 * GROUND_MAINT_M, D + 2 * GROUND_MAINT_M
        if 0.25 <= W / H <= 12:
            shapes.append({"rows": rows, "cols": cols, "len": L, "depth": depth, "pitch": pitch,
                           "W": W, "H": H, "panels": n_panels, "top": top})
    return shapes


def window_sum(a, h, w):
    """Sum of a over every h x w window; result[i, j] = window with top-left (i, j)."""
    S = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]


def ground_search(T, G, sun, lat, lon, footprint, target_geom, crs, n_panels, tilt, array_az):
    """Rank ground-mount sites over the whole mapped area."""
    shp = T["dtm"].shape
    # ---- where an array may go ----
    tall = (T["ndsm"] > 1.5) | footprint
    near_tall = ndi.distance_transform_edt(~tall) * GRID_M < GROUND_SETBACK_M
    if PROPERTY_GEOJSON:
        prop = rasterize_geom(load_polygons(PROPERTY_GEOJSON, crs), T, shp)
        inside = ndi.distance_transform_edt(prop) * GRID_M >= PROPERTY_SETBACK_M
    else:
        inside = ndi.distance_transform_edt(ndi.binary_fill_holes(T["data"])) * GRID_M >= EDGE_MARGIN_M
    excl = rasterize_geom(load_polygons(EXCLUDE_GEOJSON, crs), T, shp) if EXCLUDE_GEOJSON else np.zeros(shp, bool)
    reasons = {
        "Trees, buildings or other tall objects (+ setback)": near_tall,
        f"Steeper than {GROUND_MAX_SLOPE_PCT}% slope": T["slope"] > GROUND_MAX_SLOPE_PCT,
        "Shrubs, cars, fences": T["ndsm"] > OPEN_MAX_HEIGHT_M,
        "Pavement / gravel": T["pavement"] if AVOID_PAVEMENT else np.zeros(shp, bool),
        "Keep-out areas": excl,
        ("Outside the property (+ setback)" if PROPERTY_GEOJSON else "Edge of the drone data"): ~inside,
    }
    bad = np.zeros(shp, bool)
    for m in reasons.values():
        bad |= m
    valid = ~bad & T["data"]

    # ---- sun + shade on the open land (every HORIZON_GRID_M) ----
    f = max(1, int(round(HORIZON_GRID_M / GRID_M)))
    vb = block(valid.astype(float), f, "max") > 0
    iy, ix = np.nonzero(vb)
    px = T["x0"] + (ix + 0.5) * f * GRID_M
    py = T["y1"] - (iy + 0.5) * f * GRID_M
    dtm_c = T["dtm"][np.clip((iy * f + f // 2), 0, shp[0] - 1), np.clip(ix * f + f // 2, 0, shp[1] - 1)]
    print(f"Ground search: simulating sun and shade at {len(px):,} spots of open land...")
    comps = surface_irradiance(sun, tilt, array_az)
    yld_c = np.full(vb.shape, np.nan)
    hz = horizon_angles(G, px, py, dtm_c + 1.5) if len(px) else np.zeros((0, N_AZ))
    if len(px):
        yld_c[iy, ix] = annual_yield(sun, comps, hz, sky_view(hz))
    yld = np.kron(yld_c, np.ones((f, f)))[:shp[0], :shp[1]]
    yld = np.where(valid, yld, np.nan)
    valid &= np.isfinite(yld)

    # ---- trench distance from every cell to the service point / house ----
    tmask = rasterize_geom(target_geom.buffer(0.5), T, shp)
    dist = ndi.distance_transform_edt(~tmask) * GRID_M if tmask.any() else np.zeros(shp)

    kw = n_panels * PANEL_WATTS / 1000.0
    life = sum(((1 - DEGRADATION) * (1 + RATE_ESCALATION)) ** k for k in range(YEARS))
    shapes = array_shapes(n_panels, tilt, lat, lon, array_az)
    taken = np.zeros(shp, bool)
    sites = []
    for rank in range(N_SITES):
        best = None
        for sh in shapes:
            h, w = int(math.ceil(sh["H"] / GRID_M)), int(math.ceil(sh["W"] / GRID_M))
            if h > shp[0] or w > shp[1]:
                continue
            free = window_sum((~valid | taken).astype(np.int32), h, w) == 0
            if not free.any():
                continue
            mean_y = window_sum(np.nan_to_num(yld), h, w) / (h * w)
            dmin = ndi.minimum_filter(dist, size=(h, w))[h // 2: h // 2 + free.shape[0], w // 2: w // 2 + free.shape[1]]
            score = np.where(free, mean_y * kw * ELECTRIC_RATE * life - dmin * TRENCH_COST_PER_M, -np.inf)
            i, j = np.unravel_index(np.argmax(score), score.shape)
            if np.isfinite(score[i, j]) and (best is None or score[i, j] > best[0]):
                best = (score[i, j], sh, i, j, h, w, mean_y[i, j])
        if best is None:
            break
        _, sh, i, j, h, w, my = best
        x0 = T["x0"] + j * GRID_M
        ytop = T["y1"] - i * GRID_M
        rect = box(x0, ytop - h * GRID_M, x0 + w * GRID_M, ytop)
        p_rect, p_tgt = nearest_points(rect, target_geom)
        sel = (iy * f >= i) & (iy * f < i + h) & (ix * f >= j) & (ix * f < j + w)
        sites.append(dict(sh, label="ABCDEFGH"[rank], rect=rect, x0=x0, y0=ytop - h * GRID_M,
                          yield_=float(my), kw=kw, kwh=float(my) * kw, trench_m=float(p_rect.distance(p_tgt)),
                          trench_line=(p_rect, p_tgt), slope=float(np.nanmean(T["slope"][i:i + h, j:j + w])),
                          horizon=hz[sel] if sel.any() else None))
        g = int(math.ceil(SITE_SPACING_M / GRID_M))      # next site must be somewhere else
        taken[max(0, i - g): i + h + g, max(0, j - g): j + w + g] = True
    return {"sites": sites, "valid": valid, "yld": yld, "reasons": reasons, "comps": comps}


# ==========================================
# MONEY
# ==========================================
def finance(kw, kwh, cost):
    net = cost * (1 - INCENTIVE_PCT)
    total, payback, energy = 0.0, None, 0.0
    for y in range(YEARS):
        e = kwh * (1 - DEGRADATION) ** y
        sv = e * ELECTRIC_RATE * (1 + RATE_ESCALATION) ** y
        if payback is None and total + sv >= net:
            payback = y + (net - total) / sv
        total += sv
        energy += e
    return {"cost": cost, "net": net, "year1": kwh * ELECTRIC_RATE, "life": total, "payback": payback,
            "cents_kwh": 100 * net / energy if energy else float("nan")}


# ==========================================
# PDF PAGES
# ==========================================
def banner(ax, title, sub):
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor=NAVY, edgecolor="none"))
    ax.text(0.07, 0.942, title.upper(), color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.07, 0.918, sub, color="#D0DCE8", fontsize=8.5, va="center")


def style_table(t, fs=8.5):
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")


def summary_page(pdf, options, weather_src, best_yield, best_tilt, roof_note):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    banner(ax, PROJECT_NAME, f"Generated: {date.today().strftime('%B %d, %Y')}  |  Weather: {weather_src}")
    kp = []
    for o in options[:2]:
        kp.append((o["name"].upper(), f"{o['kw']:.1f} kW", f"{o['kwh']:,.0f} kWh / year"))
    if ANNUAL_USAGE_KWH:
        kp.append(("HOUSEHOLD USE", f"{ANNUAL_USAGE_KWH:,.0f} kWh", "per year (from bills)"))
    kp.append(("SITE SUN", f"{best_yield:,.0f} kWh/kW", f"Best case: {best_tilt:.0f} deg tilt, no shade"))
    for i, (t, v, s) in enumerate(kp[:4]):
        x0 = 0.05 + i * 0.23
        ax.add_patch(FancyBboxPatch((x0, 0.805), 0.21, 0.08, boxstyle="round,pad=0.008", facecolor="#F4F6F9", edgecolor="#D0D7DE"))
        ax.text(x0 + 0.012, 0.868, t, fontsize=7.5, color="#555555", fontweight="bold")
        ax.text(x0 + 0.012, 0.838, v, fontsize=12.5, color=NAVY, fontweight="bold")
        ax.text(x0 + 0.012, 0.815, s, fontsize=7.5, color="#666666")

    ax.text(0.05, 0.765, "OPTIONS COMPARED", fontsize=10, fontweight="bold", color=NAVY)
    cols = ["Option", "Size", "Panels", "kWh / year", "kWh / kW", "Offset", "Net cost", "Payback", f"{YEARS}-yr savings", "¢ / kWh"]
    rows = []
    for o in options:
        fz = o["fin"]
        rows.append([o["name"], f"{o['kw']:.1f} kW", str(o["panels"]), f"{o['kwh']:,.0f}", f"{o['kwh'] / o['kw']:,.0f}",
                     f"{o['kwh'] / ANNUAL_USAGE_KWH:.0%}" if ANNUAL_USAGE_KWH else "-",
                     f"${fz['net']:,.0f}", f"{fz['payback']:.1f} yr" if fz["payback"] else f">{YEARS} yr",
                     f"${fz['life']:,.0f}", f"{fz['cents_kwh']:.1f}"])
    h = 0.03 * (len(rows) + 1)
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", bbox=[0.05, 0.755 - h, 0.90, h],
                 colWidths=[0.17, 0.08, 0.07, 0.10, 0.09, 0.08, 0.11, 0.09, 0.12, 0.08])
    style_table(t, 8)
    for r in range(1, len(rows) + 1):
        t[r, 0].set_text_props(ha="left", fontweight="bold")
    y = 0.755 - h - 0.04

    # recommendation: lowest lifetime cost per kWh, noting the roof shortfall if any
    best = min(options, key=lambda o: o["fin"]["cents_kwh"])
    lines = [f"Lowest cost per kWh over {YEARS} years: {best['name']} ({best['fin']['cents_kwh']:.1f} ¢/kWh, "
             f"payback {best['fin']['payback']:.1f} yr)." if best["fin"]["payback"] else
             f"No option pays back within {YEARS} years at ${ELECTRIC_RATE:.2f}/kWh."]
    lines += roof_note
    ground = [o for o in options if o["kind"] == "ground"]
    if ground:
        g = ground[0]
        lines.append(f"Best ground site {g['site']['label']}: {g['site']['rows']} row(s) of {g['site']['cols']} racks, "
                     f"{g['site']['W'] * M_TO_FT:.0f} x {g['site']['H'] * M_TO_FT:.0f} ft with service border, "
                     f"{g['site']['trench_m'] * M_TO_FT:.0f} ft of trench to the "
                     f"{'service point' if SERVICE_POINT else 'house'} (in the cost).")
    ax.text(0.05, y, "SUMMARY", fontsize=10, fontweight="bold", color=NAVY)
    body = "\n".join(textwrap.fill(s, 118) for s in lines)
    ax.text(0.05, y - 0.012, body, fontsize=8.5, color="#222222", va="top", linespacing=1.5)
    y -= 0.012 + 0.0185 * (body.count("\n") + 1) + 0.035

    assumptions = [
        f"Panels: {PANEL_WATTS} W, {PANEL_W_M:.2f} x {PANEL_L_M:.2f} m. Losses {SYSTEM_LOSSES:.0%} + inverter "
        f"{INVERTER_EFF:.0%}, temperature {TEMP_COEFF * 100:.2f}%/C. Albedo {ALBEDO}.",
        f"Shade: trees, buildings and terrain within {HORIZON_DIST_M:.0f} m, from the drone point cloud "
        f"({360 // N_AZ} deg horizon steps). Trees are modeled as solid (leaf-on) all year, so winter shade "
        "from deciduous trees is overstated.",
        f"Prices: roof ${ROOF_COST_PER_W:.2f}/W, ground ${GROUND_COST_PER_W:.2f}/W + ${TRENCH_COST_PER_M:.0f}/m trench; "
        f"incentives {INCENTIVE_PCT:.0%}; electricity ${ELECTRIC_RATE:.2f}/kWh rising {RATE_ESCALATION:.0%}/yr; "
        f"panels lose {DEGRADATION:.1%}/yr. All placeholders - replace with real quotes, rates and net-metering terms.",
        "Not checked: roof structure and age, electrical service capacity, utility interconnection rules, local "
        "zoning / fire-code setbacks, easements, septic and buried utilities (call 811 before trenching), HOA rules.",
    ]
    ax.text(0.05, y, "ASSUMPTIONS", fontsize=10, fontweight="bold", color=NAVY)
    ax.text(0.05, y - 0.012, "\n".join(textwrap.fill("• " + s, 122, subsequent_indent="  ") for s in assumptions),
            fontsize=7.6, color="#333333", va="top", linespacing=1.45)
    ax.text(0.05, 0.03, "Estimate from drone photogrammetry and a typical weather year, not a design or a production "
            "guarantee. Have a licensed installer verify before contracting.", fontsize=7.2, color="#666666", style="italic")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def roof_page(pdf, facets, panels, chosen, best_yield):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Roof Solar Layout", fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    used_kw = len(chosen) * PANEL_WATTS / 1000
    fig.text(0.5, 0.937, textwrap.fill(f"{len(chosen)} panels used ({used_kw:.1f} kW) of {len(panels)} that fit. "
             "Panel color = yearly production per kW, shade included; dotted outline = left off "
             f"(below {MIN_ROOF_YIELD_PCT:.0%} of the site's best, or not needed).", 120), ha="center", va="top",
             fontsize=7.8, color="#555555")
    b = shapely.union_all([f["poly"] for f in facets]).bounds
    ax = fig.add_axes([0.05, 0.37, 0.80, 0.52])
    img, ext = load_ortho((b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4))
    if img is not None:
        ax.imshow(img, extent=ext, origin="upper", zorder=0)
    norm = Normalize(vmin=MIN_ROOF_YIELD_PCT * best_yield, vmax=best_yield)
    for f in facets:
        x, y = f["poly"].exterior.xy
        ax.plot(x, y, color="white", lw=1.0, zorder=2)
        pt = f["poly"].representative_point()
    for p in panels:
        xy = np.array(p["poly"].exterior.coords)
        if p["used"]:
            ax.add_patch(MplPolygon(xy, closed=True, facecolor=YIELD_CMAP(norm(p["yield"])), edgecolor="white",
                                    lw=0.4, zorder=3))
        else:
            ax.add_patch(MplPolygon(xy, closed=True, facecolor="none", edgecolor="white", lw=0.4, ls=":", alpha=0.8, zorder=3))
    for f in facets:
        pt = f["poly"].representative_point()
        ax.text(pt.x, pt.y, f"{f['name']}\n{compass(f['azimuth'])} {f['tilt']:.0f}°", ha="center", va="center",
                fontsize=6.5, fontweight="bold", color="#191919", zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_xlim(b[0] - 3, b[2] + 3)
    ax.set_ylim(b[1] - 3, b[3] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    cax = fig.add_axes([0.87, 0.42, 0.018, 0.40])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=YIELD_CMAP), cax=cax)
    cb.set_label("kWh per kW per year", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    rows = []
    for fi, f in enumerate(facets):
        ps = [p for p in panels if p["facet_i"] == fi]
        us = [p for p in ps if p["used"]]
        yl = np.mean([p["yield"] for p in ps]) if ps else float("nan")
        shade = 1 - yl / ps[0]["open_yield"] if ps else float("nan")
        rows.append([f["name"], f"{compass(f['azimuth'])} ({f['azimuth']:.0f}°)", f"{f['tilt']:.0f}° ({12 * math.tan(math.radians(f['tilt'])):.0f}/12)",
                     str(len(ps)), str(len(us)), f"{len(us) * PANEL_WATTS / 1000:.1f}",
                     "-" if not ps else f"{yl:,.0f}", "-" if not ps else f"{shade:.0%}",
                     f"{sum(p['yield'] for p in us) * PANEL_WATTS / 1000:,.0f}"])
    rows.append(["TOTAL", "", "", str(len(panels)), str(len(chosen)), f"{used_kw:.1f}", "", "",
                 f"{sum(p['yield'] for p in chosen) * PANEL_WATTS / 1000:,.0f}"])
    rows = rows[:22]
    h = min(0.33, 0.022 * (len(rows) + 1))
    tax = fig.add_axes([0.05, 0.33 - h, 0.90, h])
    tax.axis("off")
    t = tax.table(cellText=rows, colLabels=["Facet", "Facing", "Tilt", "Fit", "Used", "kW", "kWh/kW", "Shade loss", "kWh / yr"],
                  cellLoc="center", bbox=[0, 0, 1, 1], colWidths=[0.16, 0.13, 0.12, 0.07, 0.07, 0.08, 0.11, 0.12, 0.14])
    style_table(t, 7.8)
    t[len(rows), 0].set_text_props(fontweight="bold")
    fig.text(0.05, 0.035, f"Setback {ROOF_SETBACK_M * 39.37:.0f} in from every facet edge; areas with objects more than "
             f"{OBSTRUCTION_M * 39.37:.0f} in above the roof (vents, chimneys, branches) are skipped. Shade loss = "
             "production lost to shade compared with the same face unshaded.", fontsize=7, color="#666666", wrap=True)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def ground_page(pdf, T, GS, facets, target_geom, best_yield, tilt, array_az):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Ground-Mount Site Search", fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    fig.text(0.5, 0.937, textwrap.fill(f"Whole drone-mapped area. Open land is colored by yearly production per kW "
             f"for a {'south' if array_az == 180 else 'north'}-facing array at {tilt:.0f}°; grey = ruled out. "
             f"Sites ranked by {YEARS}-year value minus trenching.", 120), ha="center", va="top", fontsize=7.8, color="#555555")
    shp = T["dtm"].shape
    ext = [T["x0"], T["x0"] + shp[1] * GRID_M, T["y1"] - shp[0] * GRID_M, T["y1"]]
    ax = fig.add_axes([0.05, 0.37, 0.80, 0.52])
    img, iext = load_ortho((ext[0], ext[2], ext[1], ext[3]))
    if img is not None:
        ax.imshow(img, extent=iext, origin="upper", zorder=0)
    ruled = np.where(T["data"] & ~GS["valid"], 1.0, np.nan)
    ax.imshow(ruled, extent=ext, origin="upper", cmap=LinearSegmentedColormap.from_list("g", ["#a0a0a0", "#a0a0a0"]),
              alpha=0.8, zorder=1, interpolation="nearest")
    norm = Normalize(vmin=0.7 * best_yield, vmax=best_yield)
    ax.imshow(np.where(GS["valid"], GS["yld"], np.nan), extent=ext, origin="upper", cmap=LAND_CMAP, norm=norm,
              alpha=0.6, zorder=2, interpolation="nearest")
    for f in facets:
        x, y = f["poly"].exterior.xy
        ax.plot(x, y, color="white", lw=0.8, zorder=3)
    for s in GS["sites"]:
        ax.add_patch(Rectangle((s["x0"], s["y0"]), s["W"], s["H"], facecolor="none", edgecolor="white", lw=1.6, zorder=4))
        for r in range(s["rows"]):                    # racks, front (sun side) row first
            yb = s["y0"] + GROUND_MAINT_M + r * s["pitch"]
            ax.add_patch(Rectangle((s["x0"] + GROUND_MAINT_M, yb), s["len"], s["depth"], facecolor="#191919",
                                   edgecolor="white", lw=0.5, alpha=0.85, zorder=5))
        a, b = s["trench_line"]
        ax.plot([a.x, b.x], [a.y, b.y], color="white", lw=1.4, ls="--", zorder=5)
        ax.text(s["x0"] + s["W"] / 2, s["y0"] + s["H"] + 1.5, s["label"], ha="center", va="bottom", fontsize=10,
                fontweight="bold", color="#191919", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.25", facecolor="white", edgecolor="#191919", lw=0.8))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=[Patch(facecolor="#a0a0a0", alpha=0.8, label="Ruled out"),
                       Patch(facecolor="#191919", label="Panel racks"),
                       Line2D([0], [0], color="#191919", ls="--", label="Trench route (straight line)")],
              loc="lower left", fontsize=6.5, framealpha=0.9)
    cax = fig.add_axes([0.87, 0.42, 0.018, 0.40])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=LAND_CMAP), cax=cax)
    cb.set_label("kWh per kW per year", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    if GS["sites"]:
        rows = [[s["label"], f"{s['kw']:.1f} kW / {s['panels']}", f"{s['rows']} x {s['cols']}",
                 f"{s['W'] * M_TO_FT:.0f} x {s['H'] * M_TO_FT:.0f} ft", f"{s['yield_']:,.0f}",
                 f"{s['yield_'] / best_yield:.0%}", f"{s['kwh']:,.0f}", f"{s['slope']:.0f}%",
                 f"{s['trench_m'] * M_TO_FT:,.0f} ft"] for s in GS["sites"]]
        tax = fig.add_axes([0.05, 0.33 - 0.022 * (len(rows) + 1), 0.90, 0.022 * (len(rows) + 1)])
        tax.axis("off")
        t = tax.table(cellText=rows, colLabels=["Site", "Size / panels", "Rows x racks", "Footprint", "kWh/kW",
                                                "of best", "kWh / yr", "Slope", "Trench"],
                      cellLoc="center", bbox=[0, 0, 1, 1])
        style_table(t, 7.8)
    else:
        fig.text(0.05, 0.33, "No open area is big enough for the array. Lower GROUND_ARRAY_KW, loosen the setbacks "
                 "or slope limit, or add a property polygon covering more land.", fontsize=8.5, color="#B3261E")
    counts = {k: int((m & T["data"]).sum()) for k, m in GS["reasons"].items()}
    tot = max(int(T["data"].sum()), 1)
    txt = "Ruled out (share of mapped area, reasons overlap): " + "; ".join(
        f"{k} {v / tot:.0%}" for k, v in counts.items() if v)
    txt += f". Terrain from {T['terrain_src']}."
    fig.text(0.05, 0.035, textwrap.fill(txt, 135), fontsize=7, color="#666666")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def monthly_page(pdf, monthly):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Monthly Production", fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    ax = fig.add_axes([0.10, 0.55, 0.84, 0.35])
    months = np.arange(1, 13)
    names = list(monthly)
    colors = [ROOF_COLOR if "Roof" in n else GROUND_COLOR for n in names]
    w = 0.8 / max(len(names), 1)
    for k, (n, c) in enumerate(zip(names, colors)):
        ax.bar(months - 0.4 + w * (k + 0.5), monthly[n], width=w * 0.92, color=c, label=n, zorder=2)
    if ANNUAL_USAGE_KWH:
        ax.axhline(ANNUAL_USAGE_KWH / 12, color="#191919", lw=1.2, ls="--", zorder=3)
        ax.text(12.45, ANNUAL_USAGE_KWH / 12, " Avg. use", va="center", fontsize=7.5, color="#191919")
    ax.set_xticks(months)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8)
    ax.set_ylabel("kWh", fontsize=8.5, color="#666666")
    ax.tick_params(axis="y", labelsize=8, colors="#666666")
    ax.grid(axis="y", color="#E5E5E5", lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#BBBBBB")
    if len(names) > 1:
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    rows = [[n] + [f"{v:,.0f}" for v in monthly[n]] + [f"{sum(monthly[n]):,.0f}"] for n in names]
    tax = fig.add_axes([0.05, 0.44 - 0.03 * (len(rows) + 1), 0.90, 0.03 * (len(rows) + 1)])
    tax.axis("off")
    t = tax.table(cellText=rows, colLabels=["kWh"] + [m[:3] for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                                                                       "Aug", "Sep", "Oct", "Nov", "Dec"]] + ["Year"],
                  cellLoc="center", bbox=[0, 0, 1, 1], colWidths=[0.16] + [0.06] * 12 + [0.12])
    style_table(t, 7)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================
def analyze():
    """Run the whole solar analysis (no files written). Returns a dict with every result."""
    check_inputs()
    crs = read_crs()
    if crs is None:
        print("ERROR: the point cloud has no coordinate system.", file=sys.stderr)
        sys.exit(1)
    raw = auto_facets(crs)[0] if FACET_SOURCE == "auto" else load_geojson_facets(crs)
    G = rasterize_cloud()
    if FACET_SOURCE == "auto":
        raw = drop_leafy(raw, G)
    facets = fit_facets(raw)
    if not facets:
        print("ERROR: no usable roof faces.", file=sys.stderr)
        sys.exit(1)
    roof_union = shapely.union_all([f["poly"] for f in facets])
    c = roof_union.centroid
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(c.x, c.y)
    print(f"Site: {lat:.5f}, {lon:.5f}")

    df, weather_src = load_weather(lat, lon)
    sun = prepare_sun(df, lat, lon)
    array_az = 180.0 if lat >= 0 else 0.0
    tilts = np.arange(5, 61)
    open_y = np.array([hourly_kwh_per_kw(sun, surface_irradiance(sun, t, array_az)).sum() for t in tilts])
    best_tilt, best_yield = float(tilts[np.argmax(open_y)]), float(open_y.max())
    ground_tilt = float(GROUND_TILT_DEG) if GROUND_TILT_DEG else best_tilt
    print(f"Best tilt {best_tilt:.0f} deg: {best_yield:,.0f} kWh/kW/yr unshaded ({weather_src})")

    options, monthly, roof_note = [], {}, []
    panels, chosen = [], []
    kwp = PANEL_WATTS / 1000

    # ---- roof ----
    if ROOF_SOLAR:
        print("Laying out roof panels and simulating shade...")
        panels, chosen = roof_solar(facets, G, sun, best_yield)
        if chosen:
            kw = len(chosen) * kwp
            kwh = sum(p["yield"] for p in chosen) * kwp
            options.append({"name": "Roof", "kind": "roof", "kw": kw, "kwh": kwh, "panels": len(chosen),
                            "fin": finance(kw, kwh, kw * 1000 * ROOF_COST_PER_W)})
            m = np.zeros(12)
            by_facet = {}
            for p in chosen:
                by_facet.setdefault(p["facet_i"], []).append(p)
            for fi, ps in by_facet.items():
                f = facets[fi]
                hz = np.array([p["horizon"] for p in ps])
                e = hourly_kwh_per_kw(sun, surface_irradiance(sun, f["tilt"], f["azimuth"]),
                                      unshaded_mask(sun, hz), sky_view(hz)).sum(axis=0) * kwp
                m += np.bincount(sun["month"] - 1, weights=e, minlength=12)
            monthly["Roof"] = m
            if ANNUAL_USAGE_KWH and kwh < ANNUAL_USAGE_KWH * TARGET_OFFSET * 0.98:
                roof_note.append(f"The good roof area covers {kwh / ANNUAL_USAGE_KWH:.0%} of the household's use "
                                 f"({len(chosen)} panels); a ground array can be sized for all of it.")
        else:
            roof_note.append("No roof area reaches the minimum production (orientation or shade) - the roof is "
                             "not recommended for solar.")
        print(f"Roof: {len(panels)} panels fit, {len(chosen)} used.")

    # ---- ground ----
    GS, T, target = None, None, None
    if GROUND_SOLAR:
        T = build_terrain(G)
        main_bldg = main_building(facets)
        if SERVICE_POINT:
            target = Point(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(*SERVICE_POINT))
        else:
            target = main_bldg.boundary
        footprint = rasterize_geom(roof_union, T, T["dtm"].shape)
        if ANNUAL_USAGE_KWH:
            kw_target = ANNUAL_USAGE_KWH * TARGET_OFFSET / (0.95 * best_yield)
        elif GROUND_ARRAY_KW:
            kw_target = GROUND_ARRAY_KW
        else:
            kw_target = len(chosen) * kwp if chosen else 8.0
        n_panels = max(GROUND_PANELS_HIGH, int(math.ceil(kw_target / kwp / GROUND_PANELS_HIGH)) * GROUND_PANELS_HIGH)
        GS = ground_search(T, G, sun, lat, lon, footprint, target, crs, n_panels, ground_tilt, array_az)
        for s in GS["sites"]:
            cost = s["kw"] * 1000 * GROUND_COST_PER_W + s["trench_m"] * TRENCH_COST_PER_M
            options.append({"name": f"Ground site {s['label']}", "kind": "ground", "site": s, "kw": s["kw"],
                            "kwh": s["kwh"], "panels": s["panels"], "fin": finance(s["kw"], s["kwh"], cost)})
        if GS["sites"]:
            s = GS["sites"][0]
            if s["horizon"] is not None and len(s["horizon"]):
                hz = s["horizon"]
                e = hourly_kwh_per_kw(sun, GS["comps"], unshaded_mask(sun, hz), sky_view(hz)).mean(axis=0) * s["kw"]
            else:
                e = hourly_kwh_per_kw(sun, GS["comps"])[0] * s["kw"]
            monthly[f"Ground site {s['label']}"] = np.bincount(sun["month"] - 1, weights=e, minlength=12)
        print(f"Ground: {len(GS['sites'])} site(s) found for a {n_panels * kwp:.1f} kW array.")

    if not options:
        print("ERROR: no roof or ground option found - nothing to report.", file=sys.stderr)
        sys.exit(1)
    return dict(crs=crs, facets=facets, lat=lat, lon=lon, weather_src=weather_src, sun=sun, G=G,
                best_tilt=best_tilt, best_yield=best_yield, ground_tilt=ground_tilt, array_az=array_az,
                panels=panels, chosen=chosen, options=options, monthly=monthly, roof_note=roof_note,
                GS=GS, T=T, target=target)


def main():
    res = analyze()
    crs, facets, panels, options, GS = res["crs"], res["facets"], res["panels"], res["options"], res["GS"]
    ground_tilt, best_yield, best_tilt = res["ground_tilt"], res["best_yield"], res["best_tilt"]
    kwp = PANEL_WATTS / 1000

    # ---- CSVs ----
    if panels:
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        pd.DataFrame([{"facet": p["facet"], "used": p["used"], "tilt_deg": round(p["tilt"], 1),
                       "azimuth_deg": round(p["azimuth"], 1), "kwh_per_kw": round(p["yield"], 1),
                       "kwh_per_year": round(p["yield"] * kwp, 1), "shade_loss_pct": round(100 * (1 - p["yield"] / p["open_yield"]), 1),
                       "lon": round(to_ll.transform(p["x"], p["y"])[0], 7), "lat": round(to_ll.transform(p["x"], p["y"])[1], 7)}
                      for p in panels]).to_csv(OUT_PANELS_CSV, index=False)
        print(f"Saved roof panel CSV to: {OUT_PANELS_CSV}")
    if GS and GS["sites"]:
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        recs = []
        for o in options:
            if o["kind"] != "ground":
                continue
            s = o["site"]
            clon, clat = to_ll.transform(s["rect"].centroid.x, s["rect"].centroid.y)
            recs.append({"site": s["label"], "kw": round(s["kw"], 2), "panels": s["panels"], "rows": s["rows"],
                         "racks_per_row": s["cols"], "width_ft": round(s["W"] * M_TO_FT, 1), "depth_ft": round(s["H"] * M_TO_FT, 1),
                         "tilt_deg": ground_tilt, "kwh_per_year": round(s["kwh"]), "kwh_per_kw": round(s["yield_"]),
                         "trench_ft": round(s["trench_m"] * M_TO_FT), "slope_pct": round(s["slope"], 1),
                         "net_cost": round(o["fin"]["net"]), "payback_yr": round(o["fin"]["payback"], 1) if o["fin"]["payback"] else None,
                         "center_lat": round(clat, 7), "center_lon": round(clon, 7)})
        pd.DataFrame(recs).to_csv(OUT_SITES_CSV, index=False)
        print(f"Saved ground site CSV to: {OUT_SITES_CSV}")

    # ---- PDF ----
    with PdfPages(OUT_PDF) as pdf:
        summary_page(pdf, options, res["weather_src"], best_yield, best_tilt, res["roof_note"])
        if ROOF_SOLAR and panels:
            roof_page(pdf, facets, panels, res["chosen"], best_yield)
        if GS is not None:
            ground_page(pdf, res["T"], GS, facets, res["target"], best_yield, ground_tilt, res["array_az"])
        if res["monthly"]:
            monthly_page(pdf, res["monthly"])
    print(f"Done! Saved solar report to: {OUT_PDF}")


if __name__ == "__main__":
    main()
