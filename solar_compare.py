"""
solar_compare.py - Compare the drone solar analysis (solar_estimate.py) with public aerial and
satellite data for the same house. Nothing to download by hand and no API keys or sign-ups:
the script fetches free public data itself and saves a copy (CACHE_DIR), so later runs of the
same site work offline.

  * USGS 3DEP lidar (airborne laser scan) from the free USGS bucket on AWS: roof pitch,
    direction and area per face, peak height, shade measured from that older scan, and a
    change map of what is taller or lower today (trees grown or cut, additions built).
    Covers most of the US.
  * Microsoft building footprints (traced from satellite / aerial imagery): footprint area,
    eave overhang, outline match.
  * Satellite weather data: PVGIS (NSRDB in the Americas, SARAH elsewhere, plus ERA5) and
    NASA POWER. Production is recomputed with each one using the drone's panels and shade,
    so only the weather differs.

The drone survey inputs are set in solar_estimate.py; this script runs that analysis first
(nothing is written for it), then fetches and compares. Any source that can't be fetched is
skipped with a note in the report.

    python solar_compare.py
"""
import os
import sys
import io
import gzip
import math
import json
import re
import csv
import textwrap
from datetime import date, datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import laspy
import requests
import shapely
import pvlib
from shapely.geometry import shape, Point, box
from shapely.ops import transform as shp_transform
from pyproj import Transformer
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

import solar_estimate as S

plt.rcParams["text.parse_math"] = False


# ==========================================
# CONFIGURATION
# ==========================================
COMPARE_LIDAR = True          # USGS 3DEP lidar (US only)
LIDAR_PROJECT = None          # None = newest USGS lidar project covering the house; or a project name
COMPARE_FOOTPRINTS = True     # Microsoft building footprints
WEATHER_SOURCES = ["pvgis-satellite", "pvgis-era5", "nasa-power"]   # [] = only the drone estimate's weather
WEATHER_YEARS = (2016, 2020)  # Years averaged for the hourly satellite weather sources

OFFLINE = False               # True = use only what's in CACHE_DIR (no internet)
CACHE_DIR = os.path.join(S.OUT_DIR, f"{S.TASK_PREFIX}-compare_cache")
FLIGHT_DATE = None            # e.g. "2026-07-06"; None = read from the drone point cloud file
LIDAR_DSM_CELL_M = 1.0        # Lidar surface grid (lidar is much sparser than a drone cloud)
CHANGE_THRESHOLD_M = 1.5      # Change map: taller / lower by more than this counts as changed
ROOF_MATCH_M = 0.35           # Lidar roof further than this from the drone roof = the roof changed

OUT_PDF = os.path.join(S.OUT_DIR, "solar_comparison_report.pdf")
OUT_CSV = os.path.join(S.OUT_DIR, "solar_comparison.csv")

USGS_INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
USGS_BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
MS_FOOTPRINT_LINKS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"

NAVY = "#1B365D"
LIDAR_C = "#f47230"
WEATHER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
CHANGE_CMAP = LinearSegmentedColormap.from_list("chg", ["#0f4a96", "#519ced", "#efefef", "#f18a59", "#a32d2d"])
M2_TO_FT2 = 10.7639104
M_TO_FT = 3.2808399
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "solar-compare/1.0"


# ==========================================
# DOWNLOADS (cached)
# ==========================================
def cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)


def online(what):
    if OFFLINE:
        raise RuntimeError(f"{what} is not in the cache and OFFLINE = True")


def get_bytes(url, timeout=120):
    r = HTTP.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def site_key(lat, lon):
    return f"{lat:.4f}_{lon:.4f}"


# ---- USGS 3DEP lidar (Entwine Point Tiles on AWS) ----
def usgs_projects(lon, lat):
    """USGS lidar projects covering a point, newest first: [(year, name)]."""
    p = cache_path("usgs_lidar_index.geojson")
    if not os.path.isfile(p):
        online("The USGS lidar index")
        print("Downloading the USGS lidar index...")
        with open(p, "wb") as f:
            f.write(get_bytes(USGS_INDEX))
    with open(p) as f:
        gj = json.load(f)
    pt, out = Point(lon, lat), []
    for ft in gj["features"]:
        if shape(ft["geometry"]).contains(pt):
            name = ft["properties"]["name"]
            yrs = re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", name)
            out.append((int(yrs[0]) if yrs else 0, name))     # first year = flight year
    return sorted(out, reverse=True)


def ept_points(name, bbox):
    """Points of a USGS EPT project inside bbox (EPSG:3857). Returns (xyz, classification, gps_time)."""
    base = f"{USGS_BUCKET}/{name}"
    info = json.loads(get_bytes(f"{base}/ept.json", 60))
    B = info["bounds"]
    span = B[3] - B[0]
    q = box(*bbox)

    def node_box(key):
        d, x, y, _ = map(int, key.split("-"))
        sz = span / 2 ** d
        return box(B[0] + x * sz, B[1] + y * sz, B[0] + (x + 1) * sz, B[1] + (y + 1) * sz)

    tiles, todo = [], ["0-0-0-0"]
    while todo:
        for key, n in json.loads(get_bytes(f"{base}/ept-hierarchy/{todo.pop()}.json", 60)).items():
            if n == 0 or not node_box(key).intersects(q):
                continue
            (todo if n == -1 else tiles).append(key)

    def tile(key):
        las = laspy.read(io.BytesIO(get_bytes(f"{base}/ept-data/{key}.laz")))
        x, y = np.asarray(las.x), np.asarray(las.y)
        m = (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
        gps = np.asarray(las.gps_time)[m] if "gps_time" in las.point_format.dimension_names else np.full(m.sum(), np.nan)
        return np.column_stack((x[m], y[m], np.asarray(las.z)[m])), np.asarray(las.classification)[m], gps

    print(f"Downloading USGS lidar {name} ({len(tiles)} tiles)...")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(tile, tiles))
    if not res:
        return np.empty((0, 3)), np.empty(0, np.uint8), np.empty(0)
    return np.vstack([r[0] for r in res]), np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res])


def gps_date(gps, year):
    """Flight date from LAS GPS times (adjusted standard GPS time), else Jan 1 of the project year."""
    g = gps[np.isfinite(gps)] if len(gps) else gps
    if len(g):
        t = float(np.median(g))
        if t < 0 or t > 604800:                              # not seconds-of-week, so adjusted GPS time
            d = (datetime(1980, 1, 6) + timedelta(seconds=t + 1e9)).date()
            if year == 0 or abs(d.year - year) <= 2:
                return d, True
    return (date(year, 1, 1), False) if year else (None, False)


def fetch_lidar(bounds, crs, lat, lon):
    """Newest USGS lidar around the site, in the drone CRS. Returns a dict or None."""
    to_web = Transformer.from_crs(crs, "EPSG:3857", always_xy=True)
    xs, ys = to_web.transform([bounds[0], bounds[2], bounds[2], bounds[0]], [bounds[1], bounds[1], bounds[3], bounds[3]])
    bbox = (min(xs), min(ys), max(xs), max(ys))
    if LIDAR_PROJECT:
        projects = [(0, LIDAR_PROJECT)]
    else:
        try:
            projects = usgs_projects(lon, lat)
        except Exception:                             # offline: whatever was saved for this site
            tail = f"_{site_key(lat, lon)}.npz"
            names = [n[len("lidar_"):-len(tail)] for n in os.listdir(cache_path("")) if n.startswith("lidar_") and n.endswith(tail)]
            if not names:
                raise
            projects = sorted(((int((re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", n) or [0])[0]), n) for n in names), reverse=True)
    if not projects:
        print("Public lidar: no USGS lidar project covers this location.")
        return {"error": "No USGS 3DEP lidar covers this location."}
    for year, name in projects:
        p = cache_path(f"lidar_{name}_{site_key(lat, lon)}.npz")
        if os.path.isfile(p):
            z = np.load(p)
            xyz, cls, gps = z["xyz"], z["cls"], z["gps"]
        else:
            try:
                online("USGS lidar")
                xyz, cls, gps = ept_points(name, bbox)
            except Exception as e:
                print(f"WARNING: USGS lidar {name} download failed: {e}", file=sys.stderr)
                continue
            np.savez_compressed(p, xyz=xyz, cls=cls, gps=gps)
        if len(xyz) < 500:
            continue                                         # project boundary is coarse: try the next one
        X, Y = Transformer.from_crs("EPSG:3857", crs, always_xy=True).transform(xyz[:, 0], xyz[:, 1])
        d, exact = gps_date(gps, year)
        print(f"Public lidar: {len(xyz):,} points from USGS project {name} (flown {d or 'date unknown'}).")
        return {"xyz": np.column_stack((X, Y, xyz[:, 2])), "cls": cls, "date": d, "date_exact": exact,
                "name": name, "others": [n for _, n in projects if n != name]}
    return {"error": "The USGS lidar download failed or has no points here (see the console)."}


# ---- Microsoft building footprints ----
def quadkey(lat, lon, level=9):
    s = math.sin(math.radians(lat))
    x = (lon + 180) / 360
    y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    n = 2 ** level
    tx, ty = min(n - 1, int(x * n)), min(n - 1, int(y * n))
    return "".join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(level - 1, -1, -1))


def fetch_footprints(lat, lon):
    """Microsoft footprints within ~300 m, as lon/lat GeoJSON features. Returns (features, error)."""
    p = cache_path(f"footprints_{site_key(lat, lon)}.geojson")
    if os.path.isfile(p):
        with open(p) as f:
            return json.load(f)["features"], None
    try:
        online("Building footprints")
        qk = quadkey(lat, lon)
        rows = csv.DictReader(io.StringIO(get_bytes(MS_FOOTPRINT_LINKS, 120).decode("utf-8")))
        urls = [r["Url"] for r in rows if r.get("QuadKey", "").lstrip("0") == qk.lstrip("0")]
        if not urls:
            return [], "Microsoft has no building footprints for this area."
        num = re.compile(r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)")
        feats = []
        print(f"Downloading Microsoft building footprints (tile {qk})...")
        for url in urls:
            with HTTP.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                lines = gzip.GzipFile(fileobj=r.raw) if url.endswith(".gz") else r.raw
                for raw in lines:
                    ln = raw.decode("utf-8", "ignore")
                    m = num.search(ln)
                    if not m or abs(float(m.group(1)) - lon) > 0.004 or abs(float(m.group(2)) - lat) > 0.003:
                        continue
                    try:
                        ft = json.loads(ln)
                    except ValueError:
                        continue
                    feats.append({"type": "Feature", "properties": {}, "geometry": ft.get("geometry", ft)})
    except Exception as e:
        print(f"WARNING: building footprint download failed: {e}", file=sys.stderr)
        return [], f"Building footprints could not be downloaded ({type(e).__name__})."
    with open(p, "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    return feats, None


def footprints_near(feats, crs, near):
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    out, zone = [], near.buffer(3.0)
    for ft in feats:
        g = ft.get("geometry")
        if not g or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        geom = shapely.force_2d(shp_transform(to_crs, shape(g)))
        if geom.is_valid and geom.intersects(zone):
            out.append(geom)
    return out


# ---- satellite weather ----
def pvgis_db(lon):
    return "PVGIS-NSRDB" if lon < -20 else "PVGIS-SARAH3"


WEATHER_NAMES = {"pvgis-satellite": lambda lon: f"PVGIS satellite ({pvgis_db(lon).split('-')[1]})",
                 "pvgis-era5": lambda lon: "PVGIS ERA5 reanalysis", "nasa-power": lambda lon: "NASA POWER"}


def fetch_weather(src, lat, lon):
    """Hourly ghi/dni/dhi/temp_air over WEATHER_YEARS from a key-free source. Returns (df, label)."""
    y0, y1 = WEATHER_YEARS
    label = f"{WEATHER_NAMES[src](lon)}, {y0}-{y1} average"
    p = cache_path(f"weather_{src}_{y0}_{y1}_{site_key(lat, lon)}.csv")
    if os.path.isfile(p):
        df = pd.read_csv(p, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        return df, label
    online(label)
    print(f"Downloading weather: {label}...")
    if src.startswith("pvgis"):
        db = pvgis_db(lon) if src == "pvgis-satellite" else "PVGIS-ERA5"
        res = pvlib.iotools.get_pvgis_hourly(lat, lon, start=y0, end=y1, raddatabase=db, components=True,
                                             surface_tilt=0, usehorizon=False, map_variables=True, timeout=120)
        d = res[0]
        el = np.radians(np.clip(d["solar_elevation"].to_numpy(float), 0, 90))
        beam = d["poa_direct"].to_numpy(float)
        df = pd.DataFrame({"ghi": beam + d["poa_sky_diffuse"].to_numpy(float),
                           "dni": np.where(el > np.radians(3), beam / np.maximum(np.sin(el), 1e-3), 0.0),
                           "dhi": d["poa_sky_diffuse"].to_numpy(float),
                           "temp_air": d["temp_air"].to_numpy(float)}, index=d.index.tz_convert("UTC"))
    else:
        d, _ = pvlib.iotools.get_nasa_power(lat, lon, pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1}-12-31 23:00"),
                                           parameters=["ghi", "dni", "dhi", "temp_air"])
        df = d[["ghi", "dni", "dhi", "temp_air"]].astype(float).clip(lower=-50)
        df.index = df.index + pd.Timedelta(minutes=30)          # hour-start stamps -> mid-hour sun position
        df[["ghi", "dni", "dhi"]] = df[["ghi", "dni", "dhi"]].clip(lower=0)
    df = df.dropna()
    df.to_csv(p)
    return df, label


# ==========================================
# ANALYSIS HELPERS
# ==========================================
def las_date(header):
    d = getattr(header, "creation_date", None)
    return d if d and d.year > 1990 else None


def flight_date():
    if FLIGHT_DATE:
        return date.fromisoformat(str(FLIGHT_DATE)[:10])
    try:
        with laspy.open(S.LAZ_PATH) as r:
            return las_date(r.header)
    except Exception:
        return None


def ground_offset(lid, G, cell=1.0):
    """Height difference drone - lidar on the ground (lowest point per cell in both), which rarely
    changes between surveys. None if they share too little ground."""
    f = max(1, int(round(cell / G["cell"])))
    zmin = S.block(G["zmin"], f, "min")
    ny, nx = zmin.shape
    c = G["cell"] * f
    lmin = np.full(nx * ny, np.inf)
    ix = np.floor((lid[:, 0] - G["x0"]) / c).astype(np.int64)
    iy = np.floor((G["y1"] - lid[:, 1]) / c).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.minimum.at(lmin, iy[ok] * nx + ix[ok], lid[ok, 2])
    d = (zmin.ravel() - lmin)[np.isfinite(zmin.ravel()) & np.isfinite(lmin)]
    if len(d) < 200:
        return None
    lo, hi = np.percentile(d, [10, 90])                  # ignore cells where trees or buildings changed
    return float(np.median(d[(d >= lo) & (d <= hi)]))


def align_lidar(lid, drone_roof, roof_region, dz0=None):
    """Shift the lidar onto the drone cloud (vertical datum, geoid and GPS offsets). Starts from the
    ground offset, then fine-tunes on the roof, which both scans see. Returns (shift, roof_gap):
    roof_gap = typical distance between the two roofs after the shift (large = the roof changed)."""
    on_roof = shapely.contains_xy(roof_region, lid[:, 0], lid[:, 1])
    if on_roof.sum() < 20 or len(drone_roof) < 100:
        return (np.array([0.0, 0.0, dz0]) if dz0 is not None else None), None
    if len(drone_roof) > 400000:
        drone_roof = drone_roof[np.random.default_rng(0).choice(len(drone_roof), 400000, replace=False)]
    shift = np.zeros(3)
    shift[2] = dz0 if dz0 is not None else np.median(drone_roof[:, 2]) - np.median(lid[on_roof, 2])
    tree = cKDTree(drone_roof)
    sample = lid[on_roof]
    for max_d in ((1.5,) if dz0 is not None else (3.0, 1.5)) + (0.75, 0.5, 0.3, 0.3):
        d, i = tree.query(sample + shift, distance_upper_bound=max_d)
        ok = np.isfinite(d)
        if ok.sum() < 15:
            break
        shift += np.median(drone_roof[i[ok]] - (sample[ok] + shift), axis=0)
    gap = float(np.median(tree.query(sample + shift)[0]))
    if dz0 is not None and (gap > ROOF_MATCH_M or abs(shift[2] - dz0) > 1.0):
        shift = np.array([0.0, 0.0, dz0])                  # roof changed: keep the ground offset
        gap = float(np.median(tree.query(sample + shift)[0]))
    return shift, gap


def dsm_grid(xyz, x0, y1, nx, ny, cell):
    """Highest point per cell; empty cells filled from their neighbours (NaN if none)."""
    z = np.full(nx * ny, -np.inf)
    ix = np.floor((xyz[:, 0] - x0) / cell).astype(np.int64)
    iy = np.floor((y1 - xyz[:, 1]) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.maximum.at(z, iy[ok] * nx + ix[ok], xyz[ok, 2])
    z = z.reshape(ny, nx)
    for _ in range(2):                                   # lidar at 2-20 pts/m2 leaves holes at 1 m
        holes = ~np.isfinite(z)
        if not holes.any():
            break
        z[holes] = ndi.maximum_filter(z, size=3, mode="nearest")[holes]
    return np.where(np.isfinite(z), z, np.nan)


def pct(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or a == 0:
        return "-"
    return f"{(b - a) / a:+.0%}"


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def system_kwh(sun, facets, panels, horizon_key="horizon"):
    """Average yearly and monthly kWh of the given roof panels, each with its own horizon."""
    kwp = S.PANEL_WATTS / 1000
    tot, monthly = 0.0, np.zeros(12)
    for fi in sorted({p["facet_i"] for p in panels}):
        ps = [p for p in panels if p["facet_i"] == fi]
        f = facets[fi]
        hz = np.array([p[horizon_key] for p in ps])
        e = S.hourly_kwh_per_kw(sun, S.surface_irradiance(sun, f["tilt"], f["azimuth"]),
                                S.unshaded_mask(sun, hz), S.sky_view(hz)).sum(axis=0) * kwp
        tot += e.sum()
        monthly += np.bincount(sun["month"] - 1, weights=e, minlength=12)
    n = sun.get("years", 1.0)
    return tot / n, monthly / n


def open_kwh_per_kw(sun, tilt, az):
    return float(S.hourly_kwh_per_kw(sun, S.surface_irradiance(sun, tilt, az)).sum()) / sun.get("years", 1.0)


def slope_area(poly, tilt):
    return poly.area / max(math.cos(math.radians(tilt)), 0.1)


def pitch12(t):
    return f"{12 * math.tan(math.radians(t)):.1f}/12"


# ==========================================
# PDF
# ==========================================
def banner(ax, title, sub):
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor=NAVY, edgecolor="none"))
    ax.text(0.07, 0.942, title.upper(), color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.07, 0.918, sub, color="#D0DCE8", fontsize=8.5, va="center")


def table(ax, rows, cols, bbox, widths=None, fs=8):
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", bbox=bbox, colWidths=widths)
    S.style_table(t, fs)
    for r in range(1, len(rows) + 1):
        t[r, 0].set_text_props(ha="left", fontweight="bold")
    return t


def text_block(ax, y, title, items, width=112, fs=8.2):
    if not items:
        return y
    ax.text(0.05, y, title, fontsize=10, fontweight="bold", color=NAVY)
    body = "\n".join(textwrap.fill("• " + n, width, subsequent_indent="   ") for n in items)
    ax.text(0.05, y - 0.014, body, fontsize=fs, color="#222222", va="top", linespacing=1.45)
    return y - 0.014 - 0.0178 * (fs / 8.2) * (body.count("\n") + 1) - 0.03


def page_fig(title, sub):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle(title, fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    fig.text(0.5, 0.937, textwrap.fill(sub, 118), ha="center", va="top", fontsize=7.8, color="#555555")
    return fig


def summary_page(pdf, H, notes, sources):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    banner(ax, "Solar Data Comparison", "Drone survey vs. public lidar, building footprints and satellite weather  |  "
           f"Generated: {date.today().strftime('%B %d, %Y')}")
    ax.text(0.05, 0.875, "HEADLINE NUMBERS (MAIN BUILDING)", fontsize=10, fontweight="bold", color=NAVY)
    h = 0.029 * (len(H) + 1)
    table(ax, H, ["", "Drone survey", "Public data", "Difference"], [0.05, 0.865 - h, 0.90, h],
          [0.40, 0.21, 0.23, 0.16], fs=7.8)
    y = text_block(ax, 0.865 - h - 0.035, "WHAT THE DIFFERENCES MEAN", notes)
    text_block(ax, y, "DATA SOURCES", sources, width=124, fs=7.4)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def roof_page(pdf, facets, main_fi, lid, fps, rows):
    fig = page_fig("Roof Geometry: Drone vs. Public Lidar",
                   "White: drone roof faces. Orange dots: lidar points on the roof (after lining the two up). "
                   "Dashed: building footprint. Pitch and direction are fitted separately to each data set "
                   "on the same face outlines.")
    mf = [facets[i] for i in main_fi]
    b = shapely.union_all([f["poly"] for f in mf] + fps).bounds
    ax = fig.add_axes([0.05, 0.45, 0.90, 0.46])
    img, ext = S.load_ortho((b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4))
    if img is not None:
        ax.imshow(img, extent=ext, origin="upper", zorder=0)
    if lid is not None:
        roof = shapely.union_all([f["poly"] for f in mf])
        on = shapely.contains_xy(roof, lid[:, 0], lid[:, 1])
        ax.scatter(lid[on, 0], lid[on, 1], s=3, color=LIDAR_C, lw=0, zorder=3)
    for f in mf:
        x, y = f["poly"].exterior.xy
        ax.plot(x, y, color="white", lw=1.3, zorder=2)
        pt = f["poly"].representative_point()
        ax.text(pt.x, pt.y, f["name"], ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    for g in fps:
        for poly in (g.geoms if hasattr(g, "geoms") else [g]):
            x, y = poly.exterior.xy
            ax.plot(x, y, color="#191919", lw=1.4, ls="--", zorder=4)
    ax.set_xlim(b[0] - 3, b[2] + 3)
    ax.set_ylim(b[1] - 3, b[3] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    hd = [Line2D([0], [0], color="white", lw=1.3, label="Drone roof faces")]
    if lid is not None:
        hd.append(Line2D([0], [0], marker="o", color=LIDAR_C, lw=0, markersize=4, label="USGS lidar points"))
    if fps:
        hd.append(Line2D([0], [0], color="#191919", lw=1.4, ls="--", label="Microsoft footprint"))
    leg = ax.legend(handles=hd, loc="lower left", fontsize=7, framealpha=0.9)
    leg.get_frame().set_facecolor("#9a9a9a")
    if rows:
        rows = rows[:18]
        h = min(0.34, 0.022 * (len(rows) + 1))
        tax = fig.add_axes([0.05, 0.42 - h, 0.90, h])
        tax.axis("off")
        table(tax, rows, ["Face", "Pitch D / L", "Δ", "Facing D / L", "Δ", "Sloped ft² D / L", "Lidar pts", "pts/m²", "Fit error"],
              [0, 0, 1, 1], [0.12, 0.14, 0.07, 0.16, 0.07, 0.17, 0.09, 0.08, 0.10], fs=7.2)
    fig.text(0.05, 0.035, textwrap.fill("D = drone, L = USGS lidar. Fewer than ~30 lidar points on a face makes its "
             "lidar pitch unreliable: USGS lidar usually has 2-20 points per m², a drone survey hundreds to thousands. "
             "Fit error = typical distance of the points from the fitted roof plane.", 135),
             fontsize=7, color="#666666")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def change_page(pdf, facets, diff, ext, shade_rows, lid_date):
    fig = page_fig("What Changed Since the Lidar, and Shade",
                   f"Height today (drone) minus height in the USGS lidar ({lid_date or 'date unknown'}). Red = taller "
                   "now (trees grown, additions, new structures); blue = lower now (trees cut, things removed). Changes "
                   f"under {CHANGE_THRESHOLD_M * M_TO_FT:.0f} ft are not shown.")
    ax = fig.add_axes([0.05, 0.44, 0.80, 0.47])
    img, iext = S.load_ortho((ext[0], ext[2], ext[1], ext[3]))
    if img is not None:
        ax.imshow(img, extent=iext, origin="upper", zorder=0, alpha=0.55)
    lim = 4.0
    norm = TwoSlopeNorm(0, -lim, lim)
    shown = np.where(np.abs(diff) >= CHANGE_THRESHOLD_M, np.clip(diff, -lim, lim), np.nan)
    ax.imshow(shown, extent=ext, origin="upper", cmap=CHANGE_CMAP, norm=norm, interpolation="nearest", zorder=1, alpha=0.9)
    for f in facets:
        x, y = f["poly"].exterior.xy
        ax.plot(x, y, color="#191919", lw=0.7, zorder=2)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    cax = fig.add_axes([0.87, 0.50, 0.018, 0.35])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CHANGE_CMAP), cax=cax)
    cb.set_label("Height change, m (drone minus lidar)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    if shade_rows:
        h = min(0.30, 0.024 * (len(shade_rows) + 1))
        tax = fig.add_axes([0.05, 0.40 - h, 0.90, h])
        tax.axis("off")
        table(tax, shade_rows, ["Face / site", "Spots", "Shade loss, drone", "Shade loss, lidar", "kWh/kW drone",
                                "kWh/kW lidar", "Δ"], [0, 0, 1, 1], [0.22, 0.08, 0.15, 0.15, 0.14, 0.14, 0.12], fs=7.6)
    fig.text(0.05, 0.035, textwrap.fill("Shade loss = production lost to shade at the drone's panel spots, computed with "
             "the same sun and weather, once with today's surface (drone) and once with the lidar surface, both on the "
             "same 1 m grid (so drone numbers here can differ slightly from the estimate report). USGS lidar is "
             "usually flown leaf-off (late fall to early spring) and sees bare trees as thin, so it can understate "
             "summer tree shade.", 135), fontsize=7, color="#666666")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def weather_page(pdf, w_rows, w_cols, monthly):
    fig = page_fig("Production with Different Weather Data",
                   "Same panels, same drone-measured shade; only the weather data changes. Rows per orientation are "
                   "kWh per kW per year without shade; the last row is the whole roof system with shade.")
    h = min(0.30, 0.03 * (len(w_rows) + 1.5))
    tax = fig.add_axes([0.05, 0.90 - h, 0.90, h])
    tax.axis("off")
    first = 0.28
    n = len(w_cols) - 1
    table(tax, w_rows, [textwrap.fill(c, 18) for c in w_cols], [0, 0, 1, 1], [first] + [(1 - first) / n] * n, fs=7.0)
    if monthly:
        ax = fig.add_axes([0.10, 0.10, 0.84, 0.90 - h - 0.18])
        names = list(monthly)
        w = 0.8 / len(names)
        for k, nm in enumerate(names):
            ax.bar(np.arange(1, 13) - 0.4 + w * (k + 0.5), monthly[nm], width=w * 0.9,
                   color=WEATHER_COLORS[k % len(WEATHER_COLORS)], label=nm, zorder=2)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8)
        ax.set_ylabel("kWh per month", fontsize=8.5, color="#666666")
        ax.tick_params(axis="y", labelsize=8, colors="#666666")
        ax.grid(axis="y", color="#E5E5E5", lw=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#BBBBBB")
        ax.set_title("Monthly production of the drone's roof system, by weather source", fontsize=9, color=NAVY,
                     fontweight="bold", loc="left")
        if len(names) > 1:
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================
def compare_lidar(res, main_fi, roof_union, drone_roof):
    """Everything that uses the USGS lidar. Returns a dict (with 'error' if there is none)."""
    crs, facets, panels, chosen, sun, G = (res[k] for k in ("crs", "facets", "panels", "chosen", "sun", "G"))
    ny, nx = G["zmax"].shape
    site_b = (G["x0"], G["y1"] - ny * G["cell"], G["x0"] + nx * G["cell"], G["y1"])
    try:
        L = fetch_lidar(site_b, crs, res["lat"], res["lon"])
    except Exception as e:
        print(f"WARNING: USGS lidar not available: {e}", file=sys.stderr)
        return {"error": f"USGS lidar not available ({e})."}
    if "error" in L:
        return L
    out = dict(L, face_rows=[], shade_rows=[], csv=[], notes=[])
    dz0 = ground_offset(L["xyz"], G)
    shift, gap = align_lidar(L["xyz"], drone_roof, roof_union.buffer(0.3), dz0)
    out["density"] = len(S.points_in_polygon(roof_union, L["xyz"])) / roof_union.area
    if shift is None:
        out["notes"].append("The USGS lidar has too few points here to line it up with the drone survey; the "
                            "lidar comparison was skipped.")
        return out
    lid = L["xyz"] + shift
    out["lid"], out["shift"], out["gap"] = lid, shift, gap
    out["roof_match"] = gap is not None and gap <= ROOF_MATCH_M
    print(f"Lidar lined up with the drone survey (moved {np.round(shift, 2).tolist()} m"
          + (f", roofs {gap * 100:.0f} cm apart)." if gap is not None else ")."))
    if not out["roof_match"]:
        out["notes"].append("The roof in the USGS lidar does not match the drone roof"
                            + (f" (typically {gap * M_TO_FT:.1f} ft apart)" if gap is not None else "")
                            + ": the house was built, rebuilt or added to after the lidar was flown, so the roof "
                            "comparison was skipped. The change map and shade comparison still apply.")

    # ---- per face geometry ----
    tilts, areas, weights = [], [], []
    for i in (main_fi if out["roof_match"] else []):
        f = facets[i]
        inner = f["poly"].buffer(-0.3)
        pts = S.points_in_polygon(inner if inner.area > 0.5 else f["poly"], lid)
        fit = S.ransac_plane(pts, seed=i) if len(pts) >= 6 else None
        lt = laz = rmse = la = float("nan")
        if fit is not None:
            n, c = fit
            lt = float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))
            laz = float(np.degrees(np.arctan2(n[0], n[1])) % 360) if lt > 2 else 180.0
            rmse = float(np.sqrt(np.mean(((pts - c) @ n) ** 2)))
            la = slope_area(f["poly"], lt)
            tilts.append(lt)
            areas.append(la)
            weights.append(f["poly"].area)
        da = slope_area(f["poly"], f["tilt"])
        nan = np.isnan(lt)
        out["face_rows"].append([
            f["name"], f"{f['tilt']:.0f}° / " + ("-" if nan else f"{lt:.0f}°"),
            "-" if nan else f"{lt - f['tilt']:+.1f}°",
            f"{f['azimuth']:.0f}° / " + ("-" if nan else f"{laz:.0f}°"),
            "-" if nan else f"{ang_diff(f['azimuth'], laz):.0f}°",
            f"{da * M2_TO_FT2:,.0f} / " + ("-" if nan else f"{la * M2_TO_FT2:,.0f}"),
            str(len(pts)), f"{len(pts) / max(f['poly'].area, 0.1):.1f}",
            "-" if nan else f"{rmse * 100:.0f} cm"])
        out["csv"].append({"table": "roof_face", "item": f["name"], "drone_pitch_deg": round(f["tilt"], 1),
                           "lidar_pitch_deg": None if nan else round(lt, 1), "drone_azimuth_deg": round(f["azimuth"], 1),
                           "lidar_azimuth_deg": None if nan else round(laz, 1), "drone_area_ft2": round(da * M2_TO_FT2),
                           "lidar_area_ft2": None if nan else round(la * M2_TO_FT2), "lidar_points": len(pts)})
    if tilts:
        out["pitch"] = float(np.average(tilts, weights=weights))
        if len(tilts) == len(main_fi):
            out["area"] = sum(areas)

    # ---- peak height (lidar ground class if it has one) ----
    cls = L["cls"]
    ground = cls == 2
    near = S.crop_xy(lid[ground], roof_union.bounds, 15.0)
    use_cls = len(near) >= 20
    if not use_cls:
        near = S.crop_xy(lid, roof_union.bounds, 15.0)
    roof_l = S.points_in_polygon(roof_union, lid)
    if out["roof_match"] and len(near) and len(roof_l) >= 10:
        lg = np.median(near[:, 2]) if use_cls else np.percentile(near[:, 2], 3)
        out["peak"] = float(np.percentile(roof_l[:, 2], 99)) - lg

    # ---- change map: drone DSM vs lidar DSM on the same 1 m grid ----
    f_ = max(1, int(round(LIDAR_DSM_CELL_M / G["cell"])))
    cell = G["cell"] * f_
    d1 = S.block(G["zmax"], f_, "max")
    d1 = np.where(np.isfinite(d1), d1, np.nan)
    # noise (birds, power lines, stray returns) would make false "changes": drop class 7 / 18
    keep = ~np.isin(cls, (7, 18))
    l1 = dsm_grid(lid[keep], G["x0"], G["y1"], d1.shape[1], d1.shape[0], cell)
    diff = d1 - l1
    out["diff"] = diff
    out["ext"] = [G["x0"], G["x0"] + d1.shape[1] * cell, G["y1"] - d1.shape[0] * cell, G["y1"]]
    ok = np.isfinite(diff)
    out["up_ft2"] = ((diff > CHANGE_THRESHOLD_M) & ok).sum() * cell * cell * M2_TO_FT2
    out["down_ft2"] = ((diff < -CHANGE_THRESHOLD_M) & ok).sum() * cell * cell * M2_TO_FT2
    out["notes"].append(f"Since the lidar, {out['up_ft2']:,.0f} ft² of the site got more than "
                        f"{CHANGE_THRESHOLD_M * M_TO_FT:.0f} ft taller (usually tree growth or new structures) and "
                        f"{out['down_ft2']:,.0f} ft² got lower (trees cut, things removed): see the change map.")

    # ---- shade at the drone's panel spots: drone surface vs lidar surface, both on the same grid
    #      (a coarser grid alone changes the shade, e.g. a roof shading itself, so both use 1 m) ----
    GL = {"x0": G["x0"], "y1": G["y1"], "cell": cell, "zmax": np.where(np.isfinite(l1), l1, -np.inf)}
    GD = {"x0": G["x0"], "y1": G["y1"], "cell": cell, "zmax": np.where(np.isfinite(d1), d1, -np.inf)}
    for i in (main_fi if out["roof_match"] else []):          # a changed roof: old shade there means nothing
        f = facets[i]
        pf = [p for p in panels if p["facet_i"] == i]
        if not pf:
            continue
        cx = np.array([p["x"] for p in pf])
        cy = np.array([p["y"] for p in pf])
        # + one cell of roof rise: the highest point in a 1 m cell of a sloped roof sits above the panel
        cz = S.plane_z(cx, cy, f["normal"], f["centroid"]) + 0.15 + cell * math.tan(math.radians(f["tilt"]))
        hd, hl = S.horizon_angles(GD, cx, cy, cz), S.horizon_angles(GL, cx, cy, cz)
        for p, a, b in zip(pf, hd, hl):
            p["horizon_drone1m"], p["horizon_lidar"] = a, b
        comps = S.surface_irradiance(sun, f["tilt"], f["azimuth"])
        y_open = float(S.hourly_kwh_per_kw(sun, comps).sum())
        y_d = float(np.mean(S.annual_yield(sun, comps, hd, S.sky_view(hd))))
        y_l = float(np.mean(S.annual_yield(sun, comps, hl, S.sky_view(hl))))
        out["shade_rows"].append([f["name"], str(len(pf)), f"{1 - y_d / y_open:.0%}", f"{1 - y_l / y_open:.0%}",
                                  f"{y_d:,.0f}", f"{y_l:,.0f}", pct(y_d, y_l)])
        out["csv"].append({"table": "shade", "item": f["name"], "drone_kwh_per_kw": round(y_d),
                           "lidar_kwh_per_kw": round(y_l), "unshaded_kwh_per_kw": round(y_open)})
    GS, T = res["GS"], res["T"]
    if GS and GS["sites"] and T is not None:
        s = GS["sites"][0]
        xs = np.arange(s["x0"] + 1, s["x0"] + s["W"] - 0.5, 2.0)
        ys = np.arange(s["y0"] + 1, s["y0"] + s["H"] - 0.5, 2.0)
        X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
        ii = np.clip(((T["y1"] - Y) / T["cell"]).astype(int), 0, T["dtm"].shape[0] - 1)
        jj = np.clip(((X - T["x0"]) / T["cell"]).astype(int), 0, T["dtm"].shape[1] - 1)
        Z = T["dtm"][ii, jj] + 1.5
        comps = GS["comps"]
        y_open = float(S.hourly_kwh_per_kw(sun, comps).sum())
        hd, hl = S.horizon_angles(GD, X, Y, Z), S.horizon_angles(GL, X, Y, Z)
        y_d = float(np.mean(S.annual_yield(sun, comps, hd, S.sky_view(hd))))
        y_l = float(np.mean(S.annual_yield(sun, comps, hl, S.sky_view(hl))))
        name = f"Ground site {s['label']}"
        out["shade_rows"].append([name, str(len(X)), f"{1 - y_d / y_open:.0%}", f"{1 - y_l / y_open:.0%}",
                                  f"{y_d:,.0f}", f"{y_l:,.0f}", pct(y_d, y_l)])
        out["csv"].append({"table": "shade", "item": name, "drone_kwh_per_kw": round(y_d),
                           "lidar_kwh_per_kw": round(y_l), "unshaded_kwh_per_kw": round(y_open)})
    used = [p for p in chosen if p["facet_i"] in main_fi and "horizon_lidar" in p]
    if used:
        d1m = system_kwh(sun, facets, used, "horizon_drone1m")[0]
        out["sys_drone"] = system_kwh(sun, facets, used, "horizon")[0]          # as in the estimate report
        out["sys_lidar"] = out["sys_drone"] * system_kwh(sun, facets, used, "horizon_lidar")[0] / max(d1m, 1e-6)
    return out


def main():
    res = S.analyze()
    crs, facets, chosen, sun = res["crs"], res["facets"], res["chosen"], res["sun"]
    lat, lon = res["lat"], res["lon"]
    kwp = S.PANEL_WATTS / 1000
    bldg = S.main_building(facets).buffer(0.6)
    main_fi = [i for i, f in enumerate(facets) if bldg.contains(f["poly"].representative_point())]
    roof_union = shapely.union_all([facets[i]["poly"] for i in main_fi])
    fdate = flight_date()
    csv_rows, notes, sources = [], [], []

    # ---- drone reference numbers ----
    drone_pts = S.read_points(roof_union.bounds, 15.0)
    drone_roof = S.points_in_polygon(roof_union, drone_pts)
    drone_ground = float(np.percentile(drone_pts[:, 2], 3))
    d_area = sum(slope_area(facets[i]["poly"], facets[i]["tilt"]) for i in main_fi)
    d_pitch = float(np.average([facets[i]["tilt"] for i in main_fi], weights=[facets[i]["poly"].area for i in main_fi]))
    d_peak = float(np.percentile(drone_roof[:, 2], 99)) - drone_ground
    d_density = len(drone_roof) / roof_union.area

    # ---- USGS lidar ----
    LR = compare_lidar(res, main_fi, roof_union, drone_roof) if COMPARE_LIDAR else {}
    if LR.get("error"):
        notes.append(LR["error"])
    notes += LR.get("notes", [])
    csv_rows += LR.get("csv", [])
    aligned = LR.get("shift") is not None
    matched = aligned and LR.get("roof_match")
    if "name" in LR:
        sh = LR.get("shift")
        sources.append(f"USGS 3DEP lidar, project {LR['name']}, flown {LR['date'] or '(date unknown)'}"
                       + ("" if LR.get("date_exact") else " (year from the project name)")
                       + (f"; moved {abs(sh[2]) * M_TO_FT:.1f} ft vertically and {math.hypot(sh[0], sh[1]) * M_TO_FT:.1f} ft "
                          "sideways to line up with the drone survey (different height datums / GPS)." if sh is not None else ".")
                       + (f" Older USGS projects here: {', '.join(LR['others'][:3])}." if LR.get("others") else ""))

    # ---- footprints ----
    fps, fp_area = [], None
    if COMPARE_FOOTPRINTS:
        feats, err = fetch_footprints(lat, lon)
        if err:
            notes.append(err)
        fps = footprints_near(feats, crs, roof_union)
        if fps:
            sources.append("Microsoft Global ML Building Footprints (traced by machine learning from satellite / aerial imagery).")
            fp = shapely.union_all(fps)
            fp_area = fp.area
            over = (roof_union.area - fp_area) / max(fp.length, 0.1)
            iou = roof_union.intersection(fp).area / roof_union.union(fp).area
            off = roof_union.centroid.distance(fp.centroid)
            notes.append(f"The Microsoft footprint is {fp_area * M2_TO_FT2:,.0f} ft² vs {roof_union.area * M2_TO_FT2:,.0f} ft² "
                         f"for the drone roof outline (plan view). Roof outlines include the eaves, so that is about "
                         f"{max(over, 0) * 39.37:.0f} in of overhang all round if the footprint follows the walls "
                         f"(traced footprints often follow the roof edge instead). Overlap {iou:.0%}, centers "
                         f"{off * M_TO_FT:.1f} ft apart.")
            csv_rows.append({"table": "footprint", "item": "main building", "drone_roof_plan_ft2": round(roof_union.area * M2_TO_FT2),
                             "footprint_ft2": round(fp_area * M2_TO_FT2), "overlap_iou": round(iou, 3),
                             "implied_overhang_in": round(over * 39.37, 1)})
        elif not err:
            notes.append("The Microsoft footprints have no building at this house (newer than the imagery they were "
                         "traced from, or hidden by trees).")

    # ---- satellite weather ----
    sun["years"] = 1.0
    w_sets = [(res["weather_src"], sun)]
    short = ["Drone estimate"]                     # column / legend names
    for src in WEATHER_SOURCES:
        try:
            df, label = fetch_weather(src, lat, lon)
        except Exception as e:
            print(f"WARNING: weather {src} not available: {e}", file=sys.stderr)
            notes.append(f"{WEATHER_NAMES[src](lon)} weather could not be downloaded ({type(e).__name__}).")
            continue
        ws = S.prepare_sun(df, lat, lon)
        ws["years"] = max(len(df) / 8766.0, 1e-3)
        w_sets.append((label, ws))
        short.append(WEATHER_NAMES[src](lon))

    orients = [(facets[i]["name"], facets[i]["tilt"], facets[i]["azimuth"]) for i in main_fi
               if any(p["facet_i"] == i for p in res["panels"])]
    if res["GS"] and res["GS"]["sites"]:
        orients.append((f"Ground site {res['GS']['sites'][0]['label']}", res["ground_tilt"], res["array_az"]))
    w_rows = []
    for name, t, az in orients:
        vals = [open_kwh_per_kw(ws, t, az) for _, ws in w_sets]
        w_rows.append([f"{name} ({t:.0f}° {S.compass(az)})"] +
                      [f"{v:,.0f}" + ("" if k == 0 else f" ({pct(vals[0], v)})") for k, v in enumerate(vals)])
    used_main = [p for p in chosen if p["facet_i"] in main_fi]
    monthly, sys_tot = {}, []
    if used_main:
        for (lbl, ws), nm in zip(w_sets, short):
            tot, m = system_kwh(ws, facets, used_main)
            monthly[nm] = m
            sys_tot.append(tot)
        w_rows.append([f"Roof system {len(used_main) * kwp:.1f} kW, kWh/yr"] +
                      [f"{v:,.0f}" + ("" if k == 0 else f" ({pct(sys_tot[0], v)})") for k, v in enumerate(sys_tot)])
    for k, (lbl, _) in enumerate(w_sets):
        sources.append(f"Weather: {lbl}" + (" (used by the drone estimate)." if k == 0 else "."))
        if k and sys_tot:
            csv_rows.append({"table": "weather", "item": lbl, "roof_system_kwh": round(sys_tot[k]),
                             "drone_estimate_kwh": round(sys_tot[0]),
                             "difference_pct": round(100 * (sys_tot[k] / sys_tot[0] - 1), 1)})
    if len(w_sets) > 1 and sys_tot:
        spread = (max(sys_tot) - min(sys_tot)) / sys_tot[0]
        notes.append(f"The weather data alone moves yearly production by {spread:.0%} across the {len(w_sets)} weather "
                     "sources, for the same panels and shade. Satellite sources differ in their models and years; "
                     "within ~5% of each other is normal, and ERA5 (a weather model, not a satellite) often runs high "
                     "or low on cloudy climates.")
    if "clear-sky" in res["weather_src"]:
        notes.append("The drone estimate used the rough clear-sky model because its weather download failed: the "
                     "satellite columns are the better production numbers.")

    # ---- headline table ----
    na = "n/a"
    l_area, l_pitch, l_peak = LR.get("area"), LR.get("pitch"), LR.get("peak")
    lid_date = LR.get("date")
    yrs = (fdate - lid_date).days / 365.25 if (fdate and lid_date) else None
    H = [["Data date", str(fdate) if fdate else "unknown",
          (str(lid_date) if LR.get("date_exact") else str(lid_date.year)) if lid_date else na,
          f"{yrs:.1f} yr apart" if yrs else ""],
         ["Points on the roof", f"{d_density:,.0f} per m²", f"{LR['density']:.1f} per m²" if "density" in LR else na, ""],
         ["Roof area, sloped", f"{d_area * M2_TO_FT2:,.0f} ft²", f"{l_area * M2_TO_FT2:,.0f} ft²" if l_area else na,
          pct(d_area, l_area) if l_area else ""],
         ["Average pitch", f"{d_pitch:.1f}° ({pitch12(d_pitch)})", f"{l_pitch:.1f}° ({pitch12(l_pitch)})" if l_pitch else na,
          f"{l_pitch - d_pitch:+.1f}°" if l_pitch else ""],
         ["Roof peak above ground", f"{d_peak * M_TO_FT:.1f} ft", f"{l_peak * M_TO_FT:.1f} ft" if l_peak else na,
          f"{(l_peak - d_peak) * M_TO_FT:+.1f} ft" if l_peak else ""],
         ["Building outline (plan view)", f"{roof_union.area * M2_TO_FT2:,.0f} ft² roof",
          f"{fp_area * M2_TO_FT2:,.0f} ft² footprint" if fp_area else na, pct(roof_union.area, fp_area) if fp_area else ""]]
    if LR.get("sys_drone"):
        H.append(["Roof kWh/yr, today's shade vs lidar's", f"{LR['sys_drone']:,.0f}", f"{LR['sys_lidar']:,.0f}",
                  pct(LR["sys_drone"], LR["sys_lidar"])])
    for k in range(1, len(w_sets)):
        if sys_tot:
            H.append([f"Roof kWh/yr, {short[k]} weather", f"{sys_tot[0]:,.0f}", f"{sys_tot[k]:,.0f}",
                      pct(sys_tot[0], sys_tot[k])])

    if aligned:
        if yrs and yrs > 1:
            notes.insert(0, f"The lidar was flown {yrs:.1f} years before the drone survey: trees grow, roofs get "
                         "replaced and additions get built. The drone shows the house today.")
        if matched and LR["density"] < 10:
            notes.append(f"The lidar has about {LR['density']:.1f} points per m² on the roof (the drone has "
                         f"{d_density:,.0f}): fine for the pitch of big faces, too coarse for small faces, vents or "
                         "exact edges.")
        if l_pitch and abs(l_pitch - d_pitch) > 2:
            notes.append(f"The average pitch differs by {l_pitch - d_pitch:+.1f}°. Check the per-face table; verify "
                         "with a pitch gauge where a face disagrees by more than 2-3°.")
        elif l_pitch:
            notes.append(f"The pitches agree (average {l_pitch - d_pitch:+.1f}°), which confirms the drone roof model.")
        if LR.get("sys_drone"):
            notes.append(f"With the shade in the lidar (older trees and buildings), the same roof panels would make "
                         f"{pct(LR['sys_drone'], LR['sys_lidar'])} energy. The difference is shade that changed since, "
                         "or leaf-off lidar missing summer tree canopy; the drone survey is the current answer.")
    sources.insert(0, f"Drone survey: {os.path.basename(S.LAZ_PATH)} ({fdate or 'date unknown'}).")
    sources.append(f"Downloads are saved in {CACHE_DIR}; delete that folder to fetch fresh data.")

    pd.DataFrame(csv_rows or [{"table": "none"}]).to_csv(OUT_CSV, index=False)
    with PdfPages(OUT_PDF) as pdf:
        summary_page(pdf, H, notes, sources)
        if LR.get("face_rows") or fps:
            roof_page(pdf, facets, main_fi, LR.get("lid") if matched else None, fps, LR.get("face_rows", []))
        if LR.get("diff") is not None:
            change_page(pdf, facets, LR["diff"], LR["ext"], LR["shade_rows"], lid_date)
        weather_page(pdf, w_rows, ["kWh / kW / yr"] + short, monthly)
    print(f"Saved comparison CSV to: {OUT_CSV}")
    print(f"Done! Saved comparison report to: {OUT_PDF}")


if __name__ == "__main__":
    main()
