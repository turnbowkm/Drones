"""
solar_estimate.py - Solar estimate from the drone survey.

Uses the same WebODM files as Rooftopreport.py (it reads DOWNLOADS_DIR / TASK_PREFIX and the
facet source from there) and makes a PDF with:

  1. ROOF SOLAR: a panel layout on every roof face (edge setbacks, avoiding vents and other
     things sticking up), with each panel's yearly production including shade from trees,
     the house itself and neighbors, measured from the point cloud.
  2. GROUND-MOUNT SITE SEARCH: the WHOLE point cloud is turned into a terrain model, open land
     is found (no trees, buildings, driveways; gentle slope; setbacks), the sun and shade are
     simulated over every spot, and the best places for a ground array are ranked by
     production and trenching distance back to the house.
  3. Cost, payback and 25-year savings for each option, and monthly production.

Weather: a typical meteorological year from PVGIS (free, no key; needs internet the first
time, then it's cached next to the other files). Offline it falls back to a clear-sky model
reduced by CLEAR_SKY_FACTOR, which is only a rough guide.

    pip install pvlib scipy   (plus the Rooftopreport.py requirements)
    python solar_estimate.py
"""
import os
import sys
import math
import textwrap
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
from shapely.geometry import box, Point
from shapely.ops import nearest_points, transform as shp_transform
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon as MplPolygon, Rectangle, FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

import Rooftopreport as R   # shared inputs + facet / plane helpers

plt.rcParams["text.parse_math"] = False   # "$" in prices is text, not math

try:
    import pvlib
except ImportError:
    print("ERROR: solar_estimate.py needs pvlib:  pip install pvlib", file=sys.stderr)
    sys.exit(1)


# ==========================================
# CONFIGURATION (EDIT AS NEEDED)
# ==========================================
# ---- INPUT FILES: the same ones Rooftopreport.py uses (set DOWNLOADS_DIR / TASK_PREFIX there) ----
LAZ_PATH = R.LAZ_PATH            # the WHOLE point cloud is read for the ground-mount search
ORTHO_PATH = R.ORTHO_PATH
GEOJSON_PATH = R.GEOJSON_PATH    # traced roof faces (FACET_SOURCE = "geojson")
FACET_SOURCE = R.FACET_SOURCE    # "geojson" or "auto", as in Rooftopreport.py
OUT_DIR = R.DOWNLOADS_DIR

OUT_PDF = os.path.join(OUT_DIR, "solar_estimate_report.pdf")
OUT_PANELS_CSV = os.path.join(OUT_DIR, "solar_roof_panels.csv")
OUT_SITES_CSV = os.path.join(OUT_DIR, "solar_ground_sites.csv")
WEATHER_CACHE = os.path.join(OUT_DIR, f"{R.TASK_PREFIX}-pvgis_tmy.csv")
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
WEATHER = "pvgis"         # "pvgis" (typical year, needs internet once) or "clearsky" (offline guess)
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
    R.LAZ_PATH, R.ORTHO_PATH, R.GEOJSON_PATH, R.FACET_SOURCE = LAZ_PATH, ORTHO_PATH, GEOJSON_PATH, FACET_SOURCE
    errors = 0
    need = {"LAZ_PATH": LAZ_PATH}
    if FACET_SOURCE == "geojson":
        need["GEOJSON_PATH"] = GEOJSON_PATH
    for k in ("PROPERTY_GEOJSON", "EXCLUDE_GEOJSON"):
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
    import json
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
# WEATHER & SUN
# ==========================================
def load_weather(lat, lon):
    """Hourly ghi/dni/dhi/temp_air for a typical year. Returns (DataFrame, source text)."""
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
    return df, f"clear-sky model x {CLEAR_SKY_FACTOR} (offline estimate - rerun online for PVGIS weather)"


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
def fit_facets(raw_facets):
    """Plane, tilt, azimuth and obstructions for each traced/detected roof face."""
    b = (min(f["poly"].bounds[0] for f in raw_facets), min(f["poly"].bounds[1] for f in raw_facets),
         max(f["poly"].bounds[2] for f in raw_facets), max(f["poly"].bounds[3] for f in raw_facets))
    pts = R.read_points(b, 2.0)
    out = []
    for i, rf in enumerate(raw_facets):
        poly = rf["poly"]
        inside = R.points_in_polygon(poly, pts)
        fit = R.ransac_plane(inside, seed=i) if len(inside) >= 10 else None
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
        cz = R.plane_z(cx, cy, f["normal"], f["centroid"]) + 0.15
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
def main():
    check_inputs()
    crs = R.read_crs()
    if crs is None:
        print("ERROR: the point cloud has no coordinate system.", file=sys.stderr)
        sys.exit(1)
    raw = R.auto_facets(crs)[0] if FACET_SOURCE == "auto" else R.load_geojson_facets(crs)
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

    G = rasterize_cloud()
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
    GS, T = None, None
    if GROUND_SOLAR:
        T = build_terrain(G)
        groups = R.group_structures([{"poly": f["poly"], "name": f["name"], "structure": None} for f in facets])
        main_bldg = shapely.union_all([rf["poly"] for rf in groups[0][1]])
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
        summary_page(pdf, options, weather_src, best_yield, best_tilt, roof_note)
        if ROOF_SOLAR and panels:
            roof_page(pdf, facets, panels, chosen, best_yield)
        if GS is not None:
            ground_page(pdf, T, GS, facets, target, best_yield, ground_tilt, array_az)
        if monthly:
            monthly_page(pdf, monthly)
    print(f"Done! Saved solar report to: {OUT_PDF}")


if __name__ == "__main__":
    main()
