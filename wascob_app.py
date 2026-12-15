"""
Interactive WASCOB designer (Shiny for Python).

    shiny run --launch-browser wascob_app.py

Needs shiny, shinywidgets and ipyleaflet (pip install shiny shinywidgets ipyleaflet faicons).

The map is Leaflet (pan/zoom in the browser, satellite basemap under the drone photo). Click on the map to
place a WASCOB (it snaps to the nearest flow path), click a basin's label to select or delete it,
change the design parameters in the sidebar and every basin is redesigned on the spot. The field edge can be
edited on the map (drag its corners or draw a new outline), grown/shrunk, or loaded from a GeoJSON boundary; flow systems, erosion and
the planter passes follow it. Uses the design code in
ag_field_analysis.py (NRCS 638 basin, balanced cut/fill, broad / grass back / narrow base ridges, planter-pass
alignment) without changing it. The terrain is built once per field and cached in <prefix>-field/cache/.
"""
import base64
import io
import json
import math
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from pyproj import CRS, Transformer                   # noqa: E402
import shapely                                        # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import transform as shp_transform     # noqa: E402
from faicons import icon_svg                          # noqa: E402
import ipywidgets as ipw                              # noqa: E402
from ipyleaflet import (DivIcon, GeoJSON, ImageOverlay, LayerGroup, LayersControl, Map, Marker,  # noqa: E402
                        Popup, ScaleControl, TileLayer, basemaps)
from PIL import Image                                 # noqa: E402
from rasterio import features as rfeatures           # noqa: E402
from rasterio.transform import Affine                 # noqa: E402
from shiny import App, reactive, render, ui           # noqa: E402
from shinywidgets import output_widget, render_widget  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ag_field_analysis as ag                        # noqa: E402

FT = ag.M_TO_FT
TYPES0 = {k: dict(v) for k, v in ag.WASCOB_TYPES.items()}
TYPE_CHOICES = {"auto": "Auto (first that fits)", "broad": "Broad base", "grassback": "Grass back",
                "narrow": "Narrow base"}
BERM, WATER, BORROW = np.array([0.60, 0.40, 0.20]), np.array([0.12, 0.45, 0.85]), np.array([0.95, 0.55, 0.25])
APP_CACHE_VERSION = 4
HOVER_EVERY_S = 0.12     # the hover readout updates at most this often
EDGE_SIMPLIFY_M = 2.0    # the field outline offered for editing is simplified this much (m)
PANES = {"pz_edge": {"zIndex": 650}}   # basin labels and outlet pins above everything


# ==========================================
# FIELD LOADING (slow once, then cached)
# ==========================================
def load_field(folder, prefix, progress=None):
    def step(k, msg):
        if progress:
            progress.set(k, message=msg)

    ag.DOWNLOADS_DIR, ag.TASK_PREFIX = folder, prefix
    ag.ORTHO_PATH = ag.find_input(folder, prefix, ["orthophoto.tif"])
    ag.DEM_PATH = ag.find_dem(folder, prefix)
    ag.OUT_DIR = os.path.join(folder, f"{prefix}-field")
    for p in (ag.ORTHO_PATH, ag.DEM_PATH):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"not found: {p}")
    if not ag.is_elevation(ag.DEM_PATH):
        raise ValueError(f"{ag.DEM_PATH} is a colored image, not elevations")
    pk = ag.cache("wascob_app_terrain.pkl")
    newest = max(os.path.getmtime(ag.ORTHO_PATH), os.path.getmtime(ag.DEM_PATH))
    if os.path.isfile(pk) and os.path.getmtime(pk) > newest:
        step(1, "Reading the cached terrain...")
        with open(pk, "rb") as fh:
            F = pickle.load(fh)
        if F.get("version") == APP_CACHE_VERSION:
            F["out_dir"] = ag.OUT_DIR
            return F
    step(1, "Reading the orthophoto...")
    O = ag.read_ortho()
    crs = O["crs"]
    field = ag.field_polygon(O)
    fmask = ag.rasterize(field, O["tr"], O["shape"]) & O["mask"]
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(field.centroid.x, field.centroid.y)
    _, _, green, _ = ag.indices(O["bands"])
    cover = float(green[fmask].mean())
    state = ag.CROP_STATE if ag.CROP_STATE in ("on", "off") else ("on" if cover > ag.CROP_ON_COVER else "off")
    step(2, "Building the terrain (USGS lidar under a crop)...")
    T = ag.build_terrain(field, O, state, lat, lon)
    step(3, "Routing water...")
    ag.hydrology(T)
    ag.terrain_products(T, field)
    depths, _ = ag.rain_depths(lat, lon)
    systems = ag.flow_systems(T)
    step(4, "Draping the photo on the terrain grid...")
    b = O["bands"]
    rgb = np.dstack([b["red"], b["green"], b.get("blue", b["green"])])
    rgb_h = np.zeros((3,) + T["shape"], np.float32)
    for k, band in enumerate(rgb.transpose(2, 0, 1)):
        tmp = np.zeros(T["shape"], np.float32)
        ag.reproject(np.nan_to_num(band).astype(np.float32), tmp, src_transform=O["tr"], src_crs=crs,
                     dst_transform=T["tr"], dst_crs=crs, resampling=ag.Resampling.average)
        rgb_h[k] = tmp
    sc = np.percentile(rgb_h[:, T["field"]], 99.5) if T["field"].any() else 1
    rgb_h = np.clip(rgb_h / max(sc, 1e-3), 0, 1)
    rgb_h[:, ~np.isfinite(T["z"]) | (rgb_h.sum(axis=0) == 0)] = np.array([0.62, 0.64, 0.55])[:, None]
    F = {"version": APP_CACHE_VERSION, "T": T, "field": field, "depths": depths, "systems": systems,
         "crs": crs.to_wkt(), "rgb": rgb_h.transpose(1, 2, 0), "lat": lat, "lon": lon, "state": state}
    with open(pk, "wb") as fh:
        pickle.dump(F, fh)
    F["out_dir"] = ag.OUT_DIR
    return F


# ==========================================
# UPLOADED FILES (a WebODM zip, or the orthophoto / DTM / DSM GeoTIFFs)
# ==========================================
def upload_root():
    """A writable folder for uploaded fields: WASCOB_UPLOAD_DIR, else 'uploads' in the data folder, else temp."""
    for d in (os.environ.get("WASCOB_UPLOAD_DIR"), os.path.join(ag.DOWNLOADS_DIR, "uploads"),
              os.path.join(tempfile.gettempdir(), "wascob_uploads")):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_test")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            return d
        except OSError:
            continue
    raise OSError("no writable folder for uploads (set WASCOB_UPLOAD_DIR)")


def safe_prefix(name):
    """A file prefix from an uploaded file's name: WebODM suffixes dropped, only safe characters kept."""
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = re.sub(r"(?i)[-_ ]?(orthophoto|odm_orthophoto|dtm|dsm|all|assets|all[-_ ]assets)$", "", stem)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return stem or f"upload-{time.strftime('%Y%m%d-%H%M%S')}"


def tif_kind(path, name):
    """'ortho', 'dtm', 'dsm' or None (a colored picture of a DEM, or not a raster) for a GeoTIFF."""
    low = name.lower()
    if ag.is_elevation(path):
        return "dsm" if "dsm" in low else "dtm"
    try:
        with ag.rasterio.open(path) as src:
            bands = src.count
    except Exception:                                           # noqa: BLE001
        return None
    if ("dtm" in low or "dsm" in low) and "ortho" not in low:
        return None                                             # a colored DEM image: no heights in it
    return "ortho" if bands >= 3 else None


def take_uploads(files, folder, prefix):
    """Put uploaded files in folder as {prefix}-orthophoto.tif / -dtm.tif / -dsm.tif. A zip is searched for
    GeoTIFFs (WebODM 'All assets': odm_orthophoto/odm_orthophoto.tif, odm_dem/dtm.tif, dsm.tif). Returns
    (kinds found, notes)."""
    os.makedirs(folder, exist_ok=True)
    found, notes = [], []
    tmp = tempfile.mkdtemp(prefix="wascob_up_")
    try:
        cands = []                                              # (path, original name)
        for f in files:
            name, src = f["name"], f["datapath"]
            if name.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(src) as z:
                        tifs = [m for m in z.infolist() if not m.is_dir()
                                and m.filename.lower().endswith((".tif", ".tiff"))]
                        if not tifs:
                            notes.append(f"{name}: no GeoTIFF inside")
                        for k, m in enumerate(tifs):
                            # by its base name only (never the zip's own paths), so nothing lands outside tmp
                            dst = os.path.join(tmp, f"{k}_{os.path.basename(m.filename)}")
                            with z.open(m) as a, open(dst, "wb") as b:
                                shutil.copyfileobj(a, b, 1 << 20)
                            cands.append((dst, m.filename))
                except zipfile.BadZipFile:
                    notes.append(f"{name}: not a zip file")
            elif name.lower().endswith((".tif", ".tiff")):
                cands.append((src, name))
            else:
                notes.append(f"{name}: not a .zip or .tif (skipped)")
        # the best file for each kind: WebODM's main products before 'original' / preview copies
        best = {}
        for path, name in cands:
            k = tif_kind(path, name)
            if k is None:
                notes.append(f"{os.path.basename(name)}: not an orthophoto or an elevation GeoTIFF (skipped)")
                continue
            rank = (("original" in name.lower()) or ("preview" in name.lower()), len(name))
            if k not in best or rank < best[k][0]:
                best[k] = (rank, path)
        for k, (_, path) in best.items():
            dst = os.path.join(folder, f"{prefix}-{'orthophoto' if k == 'ortho' else k}.tif")
            shutil.copyfile(path, dst)
            found.append(k)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return found, notes


def field_files(folder, prefix):
    """Which of the inputs are present: (orthophoto ok, elevation ok, colored DEM picture found)."""
    o = os.path.isfile(os.path.join(folder, f"{prefix}-orthophoto.tif"))
    dems = [os.path.join(folder, f"{prefix}-{n}") for n in ("dtm.tif", "dsm.tif")]
    real = any(os.path.isfile(p) and ag.is_elevation(p) for p in dems)
    colored = any(os.path.isfile(p) for p in dems) and not real
    return o, real, colored


DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo")
DEMO_PREFIX = "Demo-Field"
DEMO_RAIN_IN = 4.6          # 10-yr 24-hr rainfall for the made-up demo field (central Illinois)


def is_demo(folder, prefix):
    return prefix == DEMO_PREFIX and os.path.normcase(os.path.abspath(folder or ".")) == os.path.normcase(DEMO_DIR)


UPLOAD_HELP = ("The WebODM 'All assets' zip, or the GeoTIFFs: the orthophoto and the terrain model (DTM) or "
               "surface model (DSM). Pick several files at once if you like.")


def upload_input(id_, label="Upload zip / tif"):
    return ui.input_file(id_, None, accept=[".zip", ".tif", ".tiff"], multiple=True, button_label=label,
                         placeholder="WebODM zip or GeoTIFFs")


# ==========================================
# FIELD EDGE
# ==========================================
def grid_box(T):
    e = ag.grid_ext(T)
    return box(e[0] + 2 * T["cell"], e[2] + 2 * T["cell"], e[1] - 2 * T["cell"], e[3] - 2 * T["cell"])


def set_field_edge(F, poly):
    """Re-run everything that depends on the field edge. Returns (new F, note)."""
    T = F["T"]
    poly = shapely.force_2d(poly).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    gb = grid_box(T)
    note = ""
    if not gb.contains(poly):
        poly = poly.intersection(gb).buffer(0)
        note = ("The new edge went past the terrain model, so it was clipped to it. To map more ground, fly it "
                "and rebuild in WebODM.")
    if poly.is_empty or poly.area < 400:
        raise ValueError("the field edge is too small")
    ag.terrain_products(T, poly)
    systems = ag.flow_systems(T)
    G = dict(F, field=poly, systems=systems, edge_ver=F.get("edge_ver", 0) + 1)
    return G, note


def layout_cells(T, saved):
    """Placements from a saved layout on this terrain grid: by their map coordinates when saved with them (so a
    rebuilt grid doesn't move them), else by cell number; anything off the grid is dropped."""
    h, w = T["shape"]
    out_ = []
    for p in saved:
        p = {k: v for k, v in p.items() if k not in ("x", "y")} | ({"_xy": (p["x"], p["y"])} if "x" in p else {})
        if "_xy" in p:
            x_, y_ = p.pop("_xy")
            i, j = int((T["y1"] - y_) // T["cell"]), int((x_ - T["x0"]) // T["cell"])
            if not (0 <= i < h and 0 <= j < w):
                continue
            p["cell"] = i * w + j
        if 0 <= int(p["cell"]) < T["N"]:
            out_.append(p)
    return out_


def edge_file(F):
    return os.path.join(F["out_dir"], "wascob_app_field.geojson")


def save_edge(F):
    tf = Transformer.from_crs(F["crs"], "EPSG:4326", always_xy=True).transform
    os.makedirs(F["out_dir"], exist_ok=True)
    with open(edge_file(F), "w") as fh:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"name": "field edge", "acres": round(F["field"].area / ag.M2_PER_AC, 2)},
             "geometry": mapping(shp_transform(tf, F["field"]))}]}, fh)


def read_edge(path, crs):
    with open(path) as fh:
        gj = json.load(fh)
    feats = gj.get("features", [gj]) if isinstance(gj, dict) else gj
    geom = shapely.union_all([shape(ft.get("geometry", ft)) for ft in feats])
    b = geom.bounds
    if abs(b[0]) <= 180 and abs(b[1]) <= 90:
        geom = shp_transform(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform, geom)
    return geom


# ==========================================
# DESIGN
# ==========================================
COST0 = {"earth": ag.COST_EARTH_USD_CY, "riser": ag.COST_RISER_USD, "seed": ag.COST_SEED_USD_AC,
         "cutoff": ag.COST_CUTOFF_USD_CY,
         "mob": ag.COST_MOBILIZATION_USD, "tile_pct": 100.0}
TILE0 = dict(ag.COST_TILE_USD_FT)


def apply_costs(C):
    ag.COST_EARTH_USD_CY = C["earth"]
    ag.COST_RISER_USD = C["riser"]
    ag.COST_SEED_USD_AC = C["seed"]
    ag.COST_CUTOFF_USD_CY = C.get("cutoff", ag.COST_CUTOFF_USD_CY)
    ag.COST_MOBILIZATION_USD = C["mob"]
    ag.COST_TILE_USD_FT = {k: v * C["tile_pct"] / 100 for k, v in TILE0.items()}


# ---- grassed waterway (NRCS 412) ----
RETARD = {"A": "A (very tall)", "B": "B (tall)", "C": "C (medium)", "D": "D (short)", "E": "E (very short)"}
WW0 = {"v": ag.WW_PERMISSIBLE_V, "rs": ag.WW_RETARD_STABILITY, "rc": ag.WW_RETARD_CAPACITY, "fb": ag.WW_FREEBOARD_FT,
       "tmin": ag.WW_MIN_TOP_FT, "tmax": ag.WW_MAX_TOP_FT, "start": ag.WW_START_AC, "c": ag.RUNOFF_C,
       "sec": ag.WW_SECTION_EVERY_FT, "earth": ag.COST_WW_EARTH_USD_CY, "shape": ag.WW_SHAPE, "z": ag.WW_SIDE_SLOPE,
       "bmin": ag.WW_MIN_BOTTOM_FT}
SHAPES = {"parabolic": "Parabolic", "trapezoid": "Trapezoidal"}


def apply_ww(WP):
    """Push the waterway settings into the design module's config."""
    ag.WW_PERMISSIBLE_V = WP["v"]
    ag.WW_RETARD_STABILITY, ag.WW_RETARD_CAPACITY = WP["rs"], WP["rc"]
    ag.WW_FREEBOARD_FT = WP["fb"]
    ag.WW_MIN_TOP_FT, ag.WW_MAX_TOP_FT = WP["tmin"], max(WP["tmax"], WP["tmin"])
    ag.WW_START_AC = WP["start"]
    ag.RUNOFF_C = WP["c"]
    ag.WW_SECTION_EVERY_FT = WP["sec"]
    ag.COST_WW_EARTH_USD_CY = WP["earth"]
    ag.WW_SHAPE = WP["shape"] if WP["shape"] in SHAPES else "parabolic"
    ag.WW_SIDE_SLOPE = max(float(WP["z"]), 2.0)          # NRCS 412: side slopes 2:1 or flatter
    ag.WW_MIN_BOTTOM_FT = max(float(WP["bmin"]), 1.0)


_ww_cache = {}


def design_waterway(F, sid, lines, P, WP, C):
    """Waterway design for flow system sid (only the lines listed; 0 = main stem), with costs, sections and the
    window around it. Same design as the field report's waterway pages."""
    sysd = next((q for q in F["systems"] if q["id"] == sid), None)
    if sysd is None:
        return None
    key = (id(F["T"]), F.get("edge_ver", 0), sid, tuple(lines), json.dumps([P["shrink"], WP, C], sort_keys=True))
    if key in _ww_cache:
        return _ww_cache[key]
    T = F["T"]
    apply_params(P)
    apply_ww(WP)
    apply_costs(C)
    W = ag.waterway(T, sysd, F["depths"], lines_only=set(lines))
    s = dict(sysd, W=W, choice="waterway", why="the waterway laid out in the WASCOB Designer", cost_b=None,
             B=[], berr="")
    if W["reaches"]:
        W["cost"] = ag.waterway_cost(W)
        s["cost_w"] = W["cost"]["total"] + ag.COST_MOBILIZATION_USD
        ii, jj = np.nonzero(W["dz"] != 0)
        pd_ = int(15 / T["cell"])
        h, w = T["shape"]
        s["wwin"] = (slice(max(0, ii.min() - pd_), min(h, ii.max() + pd_ + 1)),
                     slice(max(0, jj.min() - pd_), min(w, jj.max() + pd_ + 1)))
        s["secs"] = ag.waterway_sections(T, s)
    else:
        W["cost"] = {"earthwork": 0.0, "seeding": 0.0, "total": 0.0}
        s["cost_w"], s["wwin"], s["secs"] = 0.0, None, []
    if len(_ww_cache) > 40:
        _ww_cache.clear()
    _ww_cache[key] = s
    return s


def ww_line_name(i):
    return "Main" if i == 0 else f"Branch {i}"


def report_ctx(F):
    T = F["T"]
    fb = F["field"].bounds
    pad = 0.04 * max(fb[2] - fb[0], fb[3] - fb[1])
    return {"rgb": F["rgb"], "rgb_ext": ag.grid_ext(T), "field": F["field"],
            "ext": [fb[0] - pad, fb[2] + pad, fb[1] - pad, fb[3] + pad]}


def ww_pages(pdf, F, s, field_name="", note=None):
    """The waterway pages: plan, main profile and reach table, cross sections, then each branch's profile."""
    T = F["T"]
    s = dict(s, note=note or "Laid out in the WASCOB Designer: "
             + ", ".join(ww_line_name(L["seg"]) for L in s["W"]["lines"]) + f" of flow system {s['id']}.")
    ag.waterway_page(pdf, T, s, report_ctx(F))
    ag.waterway_sections_page(pdf, T, s)
    for L in s["W"]["lines"][1:]:                       # profiles of the branches (the first page has the main)
        fig = ag.page(f"System {s['id']}: Grassed Waterway Profile, {ww_line_name(L['seg'])}",
                      (field_name + ". ") if field_name else "")
        ax = fig.add_axes([0.10, 0.62, 0.84, 0.25])
        ww_profile_axes(ax, L)
        pdf.savefig(fig, dpi=200)
        plt.close(fig)


def ww_shares_basins(F, s, D):
    """True when WASCOBs in D sit on the waterway's flow lines (then they are alternatives, not both built)."""
    sysd = next(q for q in F["systems"] if q["id"] == s["id"])
    cells = {c for L in s["W"]["lines"] for c in sysd["segs"][L["seg"]]}
    return any(int(b["cell"]) in cells for b in D)


def write_ww_report(F, s, path, field_name=""):
    """PDF of one waterway: plan, profile and reach table, then the cross sections (the field report's pages)."""
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        ww_pages(pdf, F, s, field_name)


def ww_profile_axes(ax, L, ink="#191919"):
    st = L["st"] * FT
    ax.fill_between(st, L["bot"] * FT, (L["bot"] + L["D"]) * FT, color=ag.WATER_LIGHT, lw=0, label="Design depth")
    ax.plot(st, L["thal"] * FT, color="#666666", lw=0.9, ls="--", label="Existing flow line")
    ax.plot(st, L["edge"] * FT, color="#8a6d3b", lw=0.9, label="Ground at waterway edges")
    ax.plot(st, L["bot"] * FT, color=ag.GREEN, lw=1.5, label="Waterway bottom")
    ax.set_xlabel("Station, ft (upstream -> outlet)", fontsize=8)
    ax.set_ylabel("Elevation, ft", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def ww_section_axes(ax, sec, title=True):
    o, ex_, de_ = sec["off_ft"], sec["ex_ft"], sec["de_ft"]
    # the basin sections' scheme: solid fill / cut / water, cut under the water hatched
    ag.draw_cut_fill(ax, o, ex_, de_, sec.get("wl_ft"), np.abs(o) <= sec["T_ft"] / 2, fill_c=BERM, cut_c=BORROW,
                     hatch_c=BORROW, labels=True, water_label="Design flow (tall grass)")
    ax.plot(o, ex_, color="#191919", lw=1, ls="--", zorder=3, label="Existing")
    ax.plot(o, de_, color="#191919", lw=1.3, zorder=3, label="Design")
    for x_ in (-sec["T_ft"] / 2, sec["T_ft"] / 2):
        ax.axvline(x_, color=ag.GREEN, lw=0.7, ls=":")
    lo = np.nanmin(np.concatenate([ex_, de_]))
    hi = np.nanmax(np.concatenate([ex_, de_]))
    ax.set_ylim(lo - 0.5, max(hi + 0.5, lo + 3))
    if title:
        ax.set_title(f"{ww_line_name(sec['seg'])}, sta {sec['sta_ft']:,.0f} ft: top width {sec['T_ft']:.0f} ft, "
                     + (f"bottom width {sec['B_ft']:.0f} ft, " if sec.get("B_ft") else "") +
                     f"depth {sec['D_ft']:.1f} ft, bottom elev. {sec['bot_ft']:.1f} ft", fontsize=9)
    ax.set_xlabel("Offset ft, looking downstream (left - / right +)", fontsize=8)
    ax.set_ylabel("Elev ft", fontsize=8)
    ax.tick_params(labelsize=7)


def apply_params(P):
    """Push the sidebar settings into the design module's config."""
    ag.WASCOB_FREEBOARD_FT = P["freeboard"]
    ag.WASCOB_MAX_FILL_FT = min(P["max_fill"], ag.WASCOB_MAX_HEIGHT_638_FT)
    ag.SETTLEMENT = max(P["settle"] / 100, ag.SETTLEMENT_MIN_638)
    ag.SHRINK = P["shrink"] / 100
    ag.CURVE_NUMBER = P["cn"]
    ag.SEDIMENT_YEARS = P["sed_years"]
    ag.SEDIMENT_DELIVERY = P["sed_deliv"]
    ag.DRAIN_HOURS = P["drain_h"]
    ag.WASCOB_TYPES = {k: dict(TYPES0[k], front=P[f"{k}_front"], back=P[f"{k}_back"], top_ft=P[f"{k}_top"])
                       for k in TYPES0}
    ag.PLANTER_WIDTH_FT = P["planter_ft"]
    ag.PASS_DIRECTION_DEG = None if P["auto_dir"] else P["bearing"]
    ag.ALIGN_WASCOBS_TO_PASSES = P["align"]


_design_cache = {}


def design_to_length(F, c, area, P10, sed, btype, target_ft, base=None):
    """Design the basin so its ridge comes out target_ft long.
    The design code sizes a ridge from the storage it must hold, and the length follows from where the ridge top
    meets the ground. So the storage target is scaled up (longer, taller ridge) or down (shorter, lower ridge)
    until the length matches; at the design's own length this is exactly the normal design. The storage the
    drainage really needs is then put back, and the basin is flagged if it holds less."""
    T = F["T"]

    def run(k):
        return ag.design_basin(T, c, area * k, P10, sed, btype=btype)

    b1 = base if base is not None else run(1.0)
    L1 = b1["length_ft"]
    best = (abs(L1 - target_ft), 1.0, b1)
    note = ""
    if abs(L1 - target_ft) > 2:
        lo, hi = (1.0, None) if target_ft > L1 else (None, 1.0)
        k = 1.0
        for _ in range(8):                       # bracket: double / halve the storage until the length passes
            k = k * 2.5 if target_ft > L1 else k / 2.5
            bk = run(k)
            if abs(bk["length_ft"] - target_ft) < best[0]:
                best = (abs(bk["length_ft"] - target_ft), k, bk)
            if (bk["length_ft"] >= target_ft) if target_ft > L1 else (bk["length_ft"] <= target_ft):
                lo, hi = (lo, k) if target_ft > L1 else (k, hi)
                break
            lo, hi = (k, hi) if target_ft > L1 else (lo, k)
        else:
            note = (f"can't reach {target_ft:.0f} ft within the {ag.WASCOB_MAX_FILL_FT:g} ft max fill"
                    if target_ft > L1 else f"the ridge can't be much shorter than {best[2]['length_ft']:.0f} ft here")
        if not note and lo is not None and hi is not None:
            for _ in range(9):                   # bisect on the log of the storage scale
                k = math.sqrt(lo * hi)
                bk = run(k)
                if abs(bk["length_ft"] - target_ft) < best[0]:
                    best = (abs(bk["length_ft"] - target_ft), k, bk)
                if best[0] <= 2:
                    break
                if bk["length_ft"] < target_ft:
                    lo = k
                else:
                    hi = k
    _, K, b = best
    if not note and abs(b["length_ft"] - target_ft) > 15:
        note = (f"{b['length_ft']:.0f} ft is the closest to {target_ft:.0f} ft the ground allows here (the ridge "
                "ends jump where its top meets a rise or a dip)")
    b = dict(b)
    b["flags"] = list(b["flags"])
    if K != 1.0:
        for key in ("V_req", "V_run", "V_sed", "area_m2"):
            b[key] = b[key] / K
        b["flags"] = [f for f in b["flags"] if not f.startswith("short of storage") and "drains here (over" not in f]
        if area / ag.M2_PER_AC > ag.WASCOB_MAX_AC:
            b["flags"].append(f"{area / ag.M2_PER_AC:.0f} ac drains here (over {ag.WASCOB_MAX_AC:.0f} ac)")
        if b["storage"] < b["V_req"] * 0.98:
            b["flags"].append(f"short of storage at this length ({b['storage'] / b['V_req']:.0%} of the design "
                              "runoff): make it longer")
    if note:
        b["flags"].append(note)
    b["length_set_ft"] = target_ft
    return b


def design_all(F, placements, P):
    """Design every placed basin. Drainage to each = what reaches it minus what upstream basins catch."""
    T = F["T"]
    apply_params(P)
    T["passes"] = ag.planter_passes(F["field"], T, F["systems"], F["crs"]) if (P["align"] or P["show_passes"]) \
        and F["systems"] else None
    if not placements:
        return []
    acc, cell = T["acc"], T["cell"]
    cells = [p["cell"] for p in placements]
    is_b = np.zeros(T["N"], bool)
    is_b[cells] = True
    down = {c: ag._downstream_basin(T, c, is_b) for c in cells}
    P10 = F["depths"][1440]
    sed = float(np.nanmean(T["soil_loss"][T["field"]]))
    pkey = json.dumps(P, sort_keys=True) + f"|edge{F.get('edge_ver', 0)}"
    out, meta = [], []
    for p in placements:
        c = p["cell"]                               # the flow-path cell the berm drains
        inc = max(float(acc[c] - sum(acc[k] for k in cells if down[k] == c)), cell * cell)
        bt = P["default_type"] if p["type"] == "default" else p["type"]
        key = (c, round(inc), bt, pkey)
        if key not in _design_cache:
            ag.WASCOB_TYPE = bt
            b = ag.design_basin_typed(T, c, inc, P10, sed)
            if b.get("type_why") == "set by WASCOB_TYPE":
                b["type_why"] = "type set for this basin" if p["type"] != "default" else "default type"
            _design_cache[key] = b
        b = _design_cache[key]
        if p.get("length_ft"):
            key2 = key + (round(p["length_ft"], 1),)
            if key2 not in _design_cache:
                ag.WASCOB_TYPE = b["type"]
                b2 = design_to_length(F, c, inc, P10, sed, b["type"], p["length_ft"],
                                      base=b if b.get("type") == bt or bt == "auto" else None)
                b2["type_why"] = "ridge length set for this basin"
                _design_cache[key2] = b2
            b = _design_cache[key2]
        meta.append((key, c, inc, bt, bool(p.get("length_ft")), p["type"]))
        b = dict(b)
        b["id"], b["placed_type"] = p["id"], p["type"]
        b["total_area_m2"] = float(acc[c])
        b["down"] = next((q["id"] for q in placements if q["cell"] == down[c]), "")
        if not F["field"].contains(Point(b["x"], b["y"])):
            b["flags"] = list(b["flags"]) + ["outside the field edge"]
        out.append(b)
    if len(_design_cache) > 400:
        _design_cache.clear()
    # a basin's borrow can't be dug where another basin's berm goes: design it again without borrow there
    for k, ko in ag.berms_in_borrow(T, out):
        key, c, inc, bt, set_len, ptype = meta[k]
        if set_len:
            continue
        key3 = key + ("keepout", hash(np.flatnonzero(ko).tobytes()))
        if key3 not in _design_cache:
            ag.WASCOB_TYPE = bt
            b = ag.design_with_keepout(T, ko, lambda: ag.design_basin_typed(T, c, inc, P10, sed))
            if b.get("type_why") == "set by WASCOB_TYPE":
                b["type_why"] = "type set for this basin" if ptype != "default" else "default type"
            _design_cache[key3] = b
        keep = {q: out[k][q] for q in ("id", "placed_type", "total_area_m2", "down", "flags") if q in out[k]}
        b = dict(_design_cache[key3])
        b.update({q: v for q, v in keep.items() if q != "flags"})
        if "outside the field edge" in keep.get("flags", []):
            b["flags"] = list(b["flags"]) + ["outside the field edge"]
        out[k] = b
    # ridges that cross more than one branch of the flow path (they could be split into one basin per branch)
    net = stream_net(F)
    for b in out:
        b["branches"] = len(ag.ridge_crossings(T, b, net))
    # basins that run into each other
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            if (win_overlap(a, a["footprint"], b, b["footprint"]) or win_overlap(a, a["footprint"], b, b["borrow"])
                    or win_overlap(a, a["borrow"], b, b["footprint"])):
                a.setdefault("overlaps", []).append(b["id"])
                b.setdefault("overlaps", []).append(a["id"])
    return out


_STREAMS = {}


def stream_cells(F):
    """Cells on the drawn flow paths (the concentrated-flow streamlines) and their x, y."""
    key = id(F["systems"])
    if key not in _STREAMS:
        cells = sorted({int(c) for sy in F["systems"] for seg in sy["segs"] for c in seg})
        cells = np.array(cells, dtype=np.int64)
        xs, ys = ag.cell_xy(F["T"], cells) if len(cells) else (np.zeros(0), np.zeros(0))
        _STREAMS.clear()
        _STREAMS[key] = (cells, np.asarray(xs, float), np.asarray(ys, float))
    return _STREAMS[key]


def stream_net(F):
    """Bool mask (flat) of the drawn flow path cells."""
    cells, _, _ = stream_cells(F)
    m = np.zeros(F["T"]["N"], bool)
    m[cells] = True
    return m


def stream_hit(F, x, y, max_m):
    """The streamline cell nearest (x, y), if it is within max_m."""
    cells, xs, ys = stream_cells(F)
    if not len(cells):
        return None
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    k = int(np.argmin(d2))
    return int(cells[k]) if d2[k] <= max_m ** 2 else None


def to_full(T, b, arr, fill=0):
    full = np.full(T["shape"], fill, dtype=arr.dtype)
    full[b["rows"], b["cols"]] = arr
    return full


V3_LAYERS = {"photo": "Aerial photo", "earthwork": "Berm and borrow", "water": "Water", "tile": "Tile and risers",
             "labels": "Labels", "xray": "See-through ground"}


def basin_3d_fig(F, D, b, show_all=False, ve=3.0, view="proposed", dark=False, max_n=340, xray=False,
                 layers=None):
    """Interactive 3D (plotly) of the ground around basin b (or every basin): the drone photo draped on the
    proposed surface, the berm brown, the borrow orange, the basin full of water at the design storm (shaded by
    depth), and the tile as straight runs at its real depth with the risers (xray: see-through ground).
    layers: which of V3_LAYERS to draw (all when None)."""
    import plotly.graph_objects as go
    T = F["T"]
    L_ = set(V3_LAYERS) if layers is None else set(layers)
    xray = xray or "xray" in L_
    B = D if show_all else [b]
    h, w = T["shape"]
    m = np.zeros(T["shape"], bool)
    for q in B:
        m[q["rows"], q["cols"]] |= q["pool"] | q["footprint"] | q["borrow"]
    ii, jj = np.nonzero(m)
    pd_ = int(25 / T["cell"])
    r0, r1 = max(0, ii.min() - pd_), min(h, ii.max() + pd_ + 1)
    c0, c1 = max(0, jj.min() - pd_), min(w, jj.max() + pd_ + 1)
    st = max(1, int(math.ceil(max(r1 - r0, c1 - c0) / max_n)))
    R, C = slice(r0, r1, st), slice(c0, c1, st)
    zb = ag.fill_nearest(T["z"])
    dz = np.zeros(T["shape"])
    wl = np.full(T["shape"], -np.inf)
    for q in D:                                   # every basin shapes the ground, even when one is shown
        dz[q["rows"], q["cols"]] += q["dz"]
        wl[q["rows"], q["cols"]] = np.where(q["pool"], np.maximum(wl[q["rows"], q["cols"]], q["WL"]),
                                            wl[q["rows"], q["cols"]])
    has_z = np.isfinite(T["z"])[R, C]
    z0 = zb[R, C]
    d_ = dz[R, C] if view == "proposed" else np.zeros_like(z0)
    zz = z0 + d_
    # the photo averaged over each mesh cell (not single picked pixels), so it reads as crisply as in the PDF
    win_rgb = F["rgb"][r0:r1, c0:c1].astype(np.float32)
    if st > 1:
        win_rgb = ag.ndi.uniform_filter(win_rgb, size=(st, st, 1), mode="nearest")
    col = win_rgb[::st, ::st].astype(float)[:zz.shape[0], :zz.shape[1]].copy()
    if "photo" not in L_:                         # plain ground, shaded by elevation (low dark, high light)
        e = (zz - np.nanmin(zz)) / max(float(np.nanmax(zz) - np.nanmin(zz)), 1e-6)
        base = np.array([0.60, 0.66, 0.56]) if not dark else np.array([0.44, 0.49, 0.42])
        col = base[None, None, :] * (0.7 + 0.5 * e[..., None])
        hs = np.gradient(zz)                      # a little hillshade so the relief reads
        col = col * np.clip(1 + 0.8 * (hs[1] - hs[0])[..., None] / max(st * T["cell"], 1e-6), 0.6, 1.3)
    if "earthwork" in L_:
        fill_a = np.clip(d_ / 0.15, 0, 1)[..., None]
        cut_a = np.clip(-d_ / 0.15, 0, 1)[..., None] * 0.6
        col = col * (1 - fill_a) + BERM * fill_a
        col = col * (1 - cut_a) + BORROW * cut_a
    col[~has_z] = 0.55
    ny, nx = zz.shape
    X = (np.arange(nx) * st * T["cell"]) * FT
    Y = ((ny - 1 - np.arange(ny)) * st * T["cell"]) * FT
    XX, YY = np.meshgrid(X, Y)
    zmin = float(np.nanmin(zz)) * FT
    ZZ = (zz * FT - zmin) * ve
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b_, c_, d2 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    I, J, K = np.concatenate([a, b_]), np.concatenate([c_, c_]), np.concatenate([b_, d2])
    rgb = (np.clip(col.reshape(-1, 3), 0, 1) * 255).astype(int)
    vcol = [f"rgb({r},{g},{bb})" for r, g, bb in rgb]
    data = [go.Mesh3d(x=XX.ravel(), y=YY.ravel(), z=ZZ.ravel(), i=I, j=J, k=K, vertexcolor=vcol, flatshading=False,
                      lighting=dict(ambient=0.92, diffuse=0.22, specular=0.0, roughness=1.0, fresnel=0.0),
                      lightposition=dict(x=-1e4, y=1e4, z=5e4), hoverinfo="skip", name="ground",
                      opacity=0.6 if (xray and view == "proposed") else 1.0)]
    if view == "proposed" and "water" in L_:
        W = wl[R, C]
        wet = np.isfinite(W) & (W > zz + 0.01)
        if wet.any():
            # the water body: its surface at the full level, carried one cell past the shoreline so it meets the
            # ground in a smooth edge, shaded light to dark blue by depth
            Wf = ag.ndi.maximum_filter(np.where(wet, W, -np.inf), size=3)
            keep = np.isfinite(Wf).ravel()
            tri_ok = (keep[I] & keep[J] & keep[K]) & (wet.ravel()[I] | wet.ravel()[J] | wet.ravel()[K])
            wz = (np.where(np.isfinite(Wf), Wf, zz) * FT - zmin) * ve
            depth = np.clip((np.where(np.isfinite(Wf), Wf, zz) - zz) * FT, 0, None)
            data.append(go.Mesh3d(x=XX.ravel(), y=YY.ravel(), z=wz.ravel(), i=I[tri_ok], j=J[tri_ok], k=K[tri_ok],
                                  intensity=depth.ravel(), cmin=0, cmax=max(float(depth.max()), 0.5),
                                  colorscale=[[0, "#62b0f5"], [0.35, "#2a7bd6"], [1, "#0a3a80"]], showscale=False,
                                  opacity=0.88, hoverinfo="skip", name="water", flatshading=False,
                                  lighting=dict(ambient=0.55, diffuse=0.45, specular=0.15, roughness=0.5)))
    net = D[0].get("net") if D else None
    if net and view == "proposed" and "tile" in L_:    # tile at its invert, and risers
        xo, yo = T["x0"] + c0 * T["cell"], T["y1"] - (r0 + (ny - 1) * st) * T["cell"]
        tc = "#f2f2f2" if dark else "#111111"
        tx, ty, tz = [], [], []
        for r_ in net["reaches"]:                  # straight runs at the tile invert, clipped to the view
            _, xs_, ys_, iv_, _ = ag.reach_samples(T, net, r_)
            ci = np.floor((xs_ - T["x0"]) / T["cell"]).astype(int)
            ri = np.floor((T["y1"] - ys_) / T["cell"]).astype(int)
            k_ = np.flatnonzero((ri >= r0) & (ri < r1) & (ci >= c0) & (ci < c1))
            if len(k_) > 1:
                for q in (k_[0], k_[-1]):
                    tx.append((xs_[q] - xo) * FT), ty.append((ys_[q] - yo) * FT), tz.append((iv_[q] * FT - zmin) * ve)
                tx.append(None), ty.append(None), tz.append(None)
        data.append(go.Scatter3d(x=tx, y=ty, z=tz, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=tc, width=7)))
        for r_ in net["risers"]:
            if r0 <= r_["cell"] // w < r1 and c0 <= r_["cell"] % w < c1:
                x_, y_ = (r_["x"] - xo) * FT, (r_["y"] - yo) * FT
                data.append(go.Scatter3d(
                    x=[x_, x_], y=[y_, y_], z=[(r_["inv"] * FT - zmin) * ve, (r_["top"] * FT - zmin) * ve],
                    mode="lines", line=dict(color=tc, width=12), hoverinfo="text", showlegend=False,
                    text=f"Riser {r_['id']}: invert {r_['inv'] * FT:.1f} ft, top {r_['top'] * FT:.1f} ft"))
                tz.append((r_["inv"] * FT - zmin) * ve)
        for o in net["outlets"]:
            if r0 <= o["cell"] // w < r1 and c0 <= o["cell"] % w < c1:
                data.append(go.Scatter3d(x=[(o["x"] - xo) * FT], y=[(o["y"] - yo) * FT],
                                         z=[(o["inv"] * FT - zmin) * ve],
                                         mode="markers", marker=dict(symbol="diamond", size=5, color="#ffd166"),
                                         hoverinfo="text", showlegend=False,
                                         text=f"Tile outlet: invert {o['inv'] * FT:.1f} ft"))
    for q in (B if "labels" in L_ else []):          # labels at each ridge top
        x_ = (q["x"] - (T["x0"] + c0 * T["cell"])) * FT
        y_ = (q["y"] - (T["y1"] - (r0 + (ny - 1) * st) * T["cell"])) * FT
        data.append(go.Scatter3d(x=[x_], y=[y_], z=[(q["top_c"] * FT - zmin) * ve + 2], mode="text", text=[q["id"]],
                                 textfont=dict(size=13, color="#ffd166" if dark else "#5b4300"), hoverinfo="skip",
                                 showlegend=False))
    zlo = min([0.0] + [float(np.nanmin([v for v in tr.z if v is not None])) for tr in data
                       if getattr(tr, "type", "") == "scatter3d" and tr.z is not None and any(v is not None for v in tr.z)])
    span = max(X.max(), Y.max(), 1)
    bg = "#1d2127" if dark else "#ffffff"
    fig = go.Figure(data=data)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=bg, showlegend=False,
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="manual", aspectratio=dict(x=X.max() / span, y=Y.max() / span,
                                                         z=max(ZZ.max() - zlo, 1) / span),
                   camera=dict(eye=dict(x=-0.5, y=-0.74, z=0.5), center=dict(x=0, y=0, z=-0.1)), bgcolor=bg))
    return fig


def win_overlap(a, ma, b, mb):
    r0, r1 = max(a["rows"].start, b["rows"].start), min(a["rows"].stop, b["rows"].stop)
    c0, c1 = max(a["cols"].start, b["cols"].start), min(a["cols"].stop, b["cols"].stop)
    if r0 >= r1 or c0 >= c1:
        return False
    sa = ma[r0 - a["rows"].start:r1 - a["rows"].start, c0 - a["cols"].start:c1 - a["cols"].start]
    sb = mb[r0 - b["rows"].start:r1 - b["rows"].start, c0 - b["cols"].start:c1 - b["cols"].start]
    return bool((sa & sb).sum() > 4)


def combined_dz(T, designs):
    """All basins together: per cell the change with the largest magnitude."""
    comb = np.zeros(T["shape"], np.float32)
    for b in designs:
        w = comb[b["rows"], b["cols"]]
        comb[b["rows"], b["cols"]] = np.where(np.abs(b["dz"]) > np.abs(w), b["dz"], w)
    return comb


def centerline(b):
    return ((b["x"] + b["tL"] * b["v"][0], b["y"] + b["tL"] * b["v"][1]),
            (b["x"] + b["tR"] * b["v"][0], b["y"] + b["tR"] * b["v"][1]))


def nearest_basin(designs, x, y, max_m=40.0):
    best, bd = None, max_m
    for b in designs:
        (x0, y0), (x1, y1) = centerline(b)
        dist = LineString([(x0, y0), (x1, y1)]).distance(Point(x, y))
        if dist < bd:
            best, bd = b["id"], dist
    return best


def basin_rows(designs):
    rows = []
    for b in designs:
        flags = list(b["flags"])
        why = b.get("type_why") or ""
        if why in ("fits", "default type"):
            why = ""
        if b.get("overlaps"):
            flags.append("overlaps " + ", ".join(b["overlaps"]))
        imp = b["import_m3"] * ag.M3_TO_CY
        rows.append({
            "Basin": b["id"],
            "Type": ag.WASCOB_TYPES[b["type"]]["label"],
            "Drains (ac)": round(b["area_m2"] / ag.M2_PER_AC, 2),
            "Storage need / built (ac-ft)": f"{b['V_req'] / ag.M3_PER_ACFT:.2f} / {b['storage'] / ag.M3_PER_ACFT:.2f}",
            "Height (ft)": round(b["height_ft"], 1),
            "Top elev (ft)": round(b["top_c"] * FT, 1),
            "Length (ft)": round(b["length_ft"]),
            "Base (ft)": round(b["base_ft"]),
            "Top width (ft)": round(b.get("top_ft", 0), 1),
            "Cutoff (ft)": round(b.get("cutoff_ft", 0)),
            "Fill (cy)": round(b["fill_m3"] * ag.M3_TO_CY),
            "Cut (cy)": round(b["cut_m3"] * ag.M3_TO_CY),
            "Import (cy)": round(imp) if imp > 1 else 0,
            "Grassed (ac)": round(b["grass_ac"], 2),
            "Orifice (in)": b["orifice_in"],
            "Tile (in)": b["tile_in"],
            "Tile run (ft)": round(b["cost"]["tile_ft"]) if b.get("cost") else None,
            "Est. cost ($)": round(b["cost"]["total"]) if b.get("cost") else None,
            "Planter pass": b["pass_pos"][0],
            "Drains to": b["down"] or "outlet",
            "Checks": "; ".join(flags) or "OK",
            "Why this type": why,
        })
    return pd.DataFrame(rows)


# ==========================================
# UI
# ==========================================
# ==========================================
# PDF REPORT (the report script's own pages, for the layout drawn here)
# ==========================================
def write_report(F, D, P, C, path, field_name="", ww=None, ww_params=None):
    """A PDF of this layout: summary and costs, the basins in 3D, then plan, sections and quantities (4 basins a
    page), drawn with the same pages as the field report. Then the grassed waterway (ww), if one is designed."""
    has_ww = ww is not None and bool(ww["W"]["reaches"])
    if not D:
        from matplotlib.backends.backend_pdf import PdfPages
        apply_params(P)
        apply_costs(C)
        if ww_params:
            apply_ww(ww_params)
        with PdfPages(path) as pdf:
            if has_ww:
                ww_pages(pdf, F, ww, field_name)
        return path
    from matplotlib.backends.backend_pdf import PdfPages
    T = F["T"]
    apply_params(P)
    apply_costs(C)
    T["rgb"] = F["rgb"].transpose(2, 0, 1)
    dz = np.zeros(T["shape"])
    for b in D:
        dz[b["rows"], b["cols"]] += b["dz"]
    CTX = {"rgb": F["rgb"], "rgb_ext": ag.grid_ext(T), "field": F["field"]}
    fb = F["field"].bounds
    pad = 0.04 * max(fb[2] - fb[0], fb[3] - fb[1])
    CTX["ext"] = [fb[0] - pad, fb[2] + pad, fb[1] - pad, fb[3] + pad]
    total = sum(b["cost"]["total"] for b in D) + C["mob"]
    drains = sum(b["area_m2"] for b in D) / ag.M2_PER_AC

    def window(B):
        m = np.zeros(T["shape"], bool)
        for b in B:
            m[b["rows"], b["cols"]] |= b["pool"] | b["footprint"] | b["borrow"]
        ii, jj = np.nonzero(m)
        pd_ = int(20 / T["cell"])
        h, w = T["shape"]
        return (slice(max(0, ii.min() - pd_), min(h, ii.max() + pd_ + 1)),
                slice(max(0, jj.min() - pd_), min(w, jj.max() + pd_ + 1)))

    def system(B, sid):
        return {"id": sid, "B": B, "area_ac": sum(b["area_m2"] for b in B) / ag.M2_PER_AC, "choice": "wascob",
                "why": "the layout drawn in the WASCOB Designer", "cost_b": total, "cost_w": None, "berr": "",
                "win": window(B)}

    with PdfPages(path) as pdf:
        alt = has_ww and ww_shares_basins(F, ww, D)
        ww_txt = ("" if not has_ww else
                  f" Grassed waterway on system {ww['id']} ({ww['W']['length_ft']:,.0f} ft, {ag.usd(ww['cost_w'])}): "
                  + ("an alternative to these basins on the same flow path, " if alt else "")
                  + "pages after the basins.")
        fig = ag.page("WASCOB Layout" + (f": {field_name}" if field_name else ""),
                      f"{len(D)} basins drawn in the WASCOB Designer, {time.strftime('%B %d, %Y')}. Terrain: "
                      f"{T.get('src', 'drone')}." + ww_txt)
        ax = ag.mapax(fig, [0.06, 0.50, 0.88, 0.40], CTX, alpha=0.75)
        lim = max(1.0, float(np.nanpercentile(np.abs(dz[dz != 0]), 98)) * ag.M_TO_FT) if (dz != 0).any() else 1
        ax.imshow(np.where(dz != 0, dz * ag.M_TO_FT, np.nan), extent=ag.grid_ext(T), origin="upper",
                  cmap=ag.CUTFILL, norm=ag.TwoSlopeNorm(0, -lim, lim), zorder=3, interpolation="nearest")
        for b in D:
            pm = np.zeros(T["shape"], bool)
            pm[b["rows"], b["cols"]] = b["pool"] & ~b["footprint"] & ~b["borrow"]   # no blue over the cut
            ax.imshow(np.where(pm, 1.0, np.nan), extent=ag.grid_ext(T), origin="upper", cmap=mcolors.ListedColormap(
                ["#1f73d9"]), alpha=0.45, zorder=4, interpolation="nearest")
            p1 = (b["x"] + b["tR"] * b["v"][0], b["y"] + b["tR"] * b["v"][1])
            ax.plot([b["x"] + b["tL"] * b["v"][0], p1[0]], [b["y"] + b["tL"] * b["v"][1], p1[1]], color="#191919",
                    lw=1, zorder=6)
            ax.text(p1[0], p1[1], " " + b["id"], fontsize=7, fontweight="bold", zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8))
        if D[0].get("net"):
            ag.draw_tile_plan(ax, T, D[0]["net"])
            ax.set_xlim(CTX["ext"][0], CTX["ext"][1])
            ax.set_ylim(CTX["ext"][2], CTX["ext"][3])
            ax.legend(handles=ag.tile_legend_handles(), fontsize=6, loc="lower right", framealpha=0.85)
        ag.cbar(fig, [0.30, 0.475, 0.40, 0.008], ag.CUTFILL, ag.TwoSlopeNorm(0, -lim, lim),
                "Cut (-) / fill (+), ft; blue = water at the design storm")
        rows = [[b["id"], ag.WASCOB_TYPES[b["type"]]["label"], f"{b['area_m2'] / ag.M2_PER_AC:.1f}",
                 f"{b['length_ft']:.0f}", f"{b['fill_m3'] * ag.M3_TO_CY:,.0f}",
                 ag.usd(b["cost"]["earthwork"] + b["cost"].get("cutoff", 0) + b["cost"].get("tile_fill", 0)),
                 ag.usd(b["cost"]["riser"]),
                 f"{b['tile_in']} in x {b['cost']['tile_ft']:,.0f} ft = {ag.usd(b['cost']['tile'])}",
                 ag.usd(b["cost"]["seeding"]), ag.usd(b["cost"]["total"]),
                 "review" if b["flags"] or b.get("overlaps") else "OK"] for b in D]
        rows.append(["Mobilization", "", "", "", "", "", "", "", "", ag.usd(C["mob"]), ""])
        rows.append(["Total", "", f"{drains:.1f}", f"{sum(b['length_ft'] for b in D):,.0f}",
                     f"{sum(b['fill_m3'] for b in D) * ag.M3_TO_CY:,.0f}", "", "", "", "", ag.usd(total), ""])
        tax = fig.add_axes([0.05, 0.08, 0.90, 0.34])
        tax.axis("off")
        ag.table(tax, rows, ["Basin", "Type", "Drains\nac", "Length\nft", "Fill\ncy", "Earthwork\n+ cutoff, cover",
                             "Riser",
                             "Outlet tile", "Seeding", "Est. cost", "Checks"], [0, 1 - min(1, 0.06 * (len(rows) + 1)), 1,
                                                                               min(1, 0.06 * (len(rows) + 1))],
                 [0.11, 0.10, 0.06, 0.07, 0.06, 0.09, 0.07, 0.19, 0.08, 0.09, 0.06], fs=6.6)
        ag.foot(fig, f"Unit prices: fill {ag.usd(C['earth'])}/cy, foundation cutoff {ag.usd(C.get('cutoff', 0))}/cy, "
                     f"riser {ag.usd(C['riser'])}, tile at "
                     f"{C['tile_pct']:.0f}% of the standard price list, seeding {ag.usd(C['seed'])}/ac, mobilization "
                     f"{ag.usd(C['mob'])}. Installed contractor prices, before cost-share. Outlet tile: each basin's own tile "
                     "plus its share (by flow) of the tile it shares with the basins below, to the outlet. Quantities are planning estimates from the drone "
                     "terrain; a construction survey sets the final numbers.")
        pdf.savefig(fig, dpi=200)
        plt.close(fig)
        ag.wascob_3d_page(pdf, T, system(D, "layout"), dz)
        n = (len(D) + 3) // 4
        for k in range(n):
            B = D[4 * k:4 * k + 4]
            ag.wascob_plan_page(pdf, T, system(B, f"layout ({k + 1} of {n})" if n > 1 else "layout"), dz, CTX)
        if D[0].get("net"):
            ag.tile_page(pdf, T, D[0]["net"], "Risers and Outlet Tile")
        ag.system_profile_pages(pdf, T, D, D[0].get("net"), "System")
        ag.specs_page(pdf, D, D[0].get("net"), "Construction Specifications and O&M")
        if has_ww:
            if ww_params:
                apply_ww(ww_params)
            ww_pages(pdf, F, ww, field_name, note=(
                f"An alternative to the WASCOBs on this flow path: build one or the other. Waterway "
                f"{ag.usd(ww['cost_w'])}, WASCOB layout {ag.usd(total)}." if alt else None))
    return path


# ==========================================
# MAP GEOMETRY (grid -> Leaflet)
# ==========================================
def geo_setup(F):
    """Transformers to/from lat-lon and the drone photo + relief as one Web Mercator PNG."""
    crs = CRS.from_user_input(F["crs"])
    F["to_ll"] = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    F["from_ll"] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    T = F["T"]
    h, w = T["shape"]
    x0, x1, y0, y1 = ag.grid_ext(T)
    to_m = Transformer.from_crs(crs, "EPSG:3857", always_xy=True)
    from_m = Transformer.from_crs("EPSG:3857", crs, always_xy=True)
    mx, my = to_m.transform([x0, x1, x1, x0], [y0, y0, y1, y1])
    step = T["cell"] / math.cos(math.radians(F["lat"]))        # one image pixel ~ one grid cell on the ground
    W, E, S, N = min(mx), max(mx), min(my), max(my)
    xs = np.arange(W + step / 2, E, step)
    ys = np.arange(N - step / 2, S, -step)
    MX, MY = np.meshgrid(xs, ys)
    ux, uy = from_m.transform(MX, MY)
    j = np.floor((ux - T["x0"]) / T["cell"]).astype(int)
    i = np.floor((T["y1"] - uy) / T["cell"]).astype(int)
    ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    i, j = np.clip(i, 0, h - 1), np.clip(j, 0, w - 1)
    hs = F["hs"]
    base_a = np.isfinite(hs).astype(np.float32)
    hs = np.nan_to_num(hs, nan=0.0)
    a = F["rgba"][..., 3]
    rgb = F["rgba"][..., :3] * a[..., None] + (hs[..., None] * 0.9 + 0.08) * (1 - a[..., None])
    img = np.dstack([rgb, np.maximum(a, base_a)])[i, j]
    img[~ok] = 0
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, format="png", optimize=True)
    F["photo_url"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    F["ref_url"] = None
    if T.get("ref") is not None:                 # USGS lidar relief: a picture only, never used in the design
        rh = ag.hillshade(T["ref"], T["cell"])
        ra = np.isfinite(rh).astype(np.float32) * 0.85
        rh = np.nan_to_num(rh, nan=0.0) * 0.85 + 0.1
        rimg = np.dstack([rh, rh, rh * 0.96, ra])[i, j]
        rimg[~ok] = 0
        buf = io.BytesIO()
        Image.fromarray((np.clip(rimg, 0, 1) * 255).astype(np.uint8)).save(buf, format="png", optimize=True)
        F["ref_url"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    lon0, lat0 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True).transform(
        [xs[0] - step / 2, xs[-1] + step / 2], [ys[-1] - step / 2, ys[0] + step / 2])
    F["photo_bounds"] = ((lat0[0], lon0[0]), (lat0[1], lon0[1]))
    return F


def to_ll(F, geom):
    return shp_transform(F["to_ll"].transform, geom)


def ll_bounds(F, geom, pad=0.06):
    x0, y0, x1, y1 = geom.bounds
    m = pad * max(x1 - x0, y1 - y0)
    (w, e), (s, n) = F["to_ll"].transform([x0 - m, x1 + m], [y0 - m, y1 + m])
    return [[s, w], [n, e]]


def mask_geom(F, mask, r0=0, c0=0):
    """Grid cells of a boolean mask as one (multi)polygon in lat-lon."""
    T = F["T"]
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    if not mask.any():
        return None
    tr = Affine(T["cell"], 0, T["x0"] + c0 * T["cell"], 0, -T["cell"], T["y1"] - r0 * T["cell"])
    polys = [shape(g) for g, v in rfeatures.shapes(mask, mask=mask.astype(bool), transform=tr) if v]
    return to_ll(F, shapely.unary_union(polys)) if polys else None


def fc(features):
    return {"type": "FeatureCollection", "features": features}


def feat(geom, **props):
    return {"type": "Feature", "geometry": mapping(geom), "properties": props}


def num(id_, label, value, step=None, min=None, max=None, tip=None):
    lab = label if tip is None else ui.tooltip(ui.span(label, " ", icon_svg("circle-info", height="0.8em",
                                                                              fill="#8a9a92")), tip)
    return ui.input_numeric(id_, lab, value, step=step, min=min, max=max)


def type_dims(k):
    t = TYPES0[k]
    return ui.div(
        ui.div(t["label"], class_="dim-title"),
        ui.layout_columns(num(f"{k}_front", "Front", t["front"], 0.5, 1),
                          num(f"{k}_back", "Back", t["back"], 0.5, 1),
                          num(f"{k}_top", "Top ft", t["top_ft"], 0.5, 1), col_widths=(4, 4, 4), gap="0.4rem"),
        class_="dim-block")


def ibtn(id_, label, icon, cls="btn-light", **kw):
    return ui.input_action_button(id_, label, icon=icon_svg(icon), class_=f"btn-sm {cls}", **kw)


CSS = """
:root, [data-bs-theme=light] {
  --ag-green:#2f6b4f; --ag-green-d:#24553e; --ag-bg:#f3f5f4; --ag-card:#ffffff; --ag-line:#e2e7e4;
  --ag-text:#1f3b2f; --ag-muted:#5f6f68; --ag-soft:#f6f8f7; --ag-accent-bg:#eef4f1; --ag-seg:#eef1ef;
  --ag-warn-bg:#fff4e5; --ag-warn-fg:#8a4b00; --ag-warn-line:#ffd7a3; --ag-ok-bg:#e9f7ef; --ag-ok-fg:#1d6b3f;
  --ag-ok-line:#bfe6cf; --ag-edge-bg:#fff0f8; --ag-edge-line:#ffc2e3; --ag-sel-row:#fff8e1;
}
[data-bs-theme=dark] {
  --ag-green:#4fae80; --ag-green-d:#3f936b; --ag-bg:#111614; --ag-card:#1a201e; --ag-line:#2b3531;
  --ag-text:#e3ebe7; --ag-muted:#9db0a7; --ag-soft:#212927; --ag-accent-bg:#1e2c26; --ag-seg:#242d2a;
  --ag-warn-bg:#3a2a14; --ag-warn-fg:#ffcf8a; --ag-warn-line:#6b4a1c; --ag-ok-bg:#16301f; --ag-ok-fg:#8fe0b0;
  --ag-ok-line:#2b5a3d; --ag-edge-bg:#3a1a2c; --ag-edge-line:#7a3a5e; --ag-sel-row:#3a3218;
}
body { background: var(--ag-bg); }
.navbar, .bslib-page-sidebar > .navbar { background:var(--ag-card) !important; border-bottom:1px solid var(--ag-line); }
.navbar-brand, .bslib-page-title { font-weight:700; letter-spacing:.2px; color:var(--ag-text); }
.bslib-sidebar-layout > .sidebar { background:var(--ag-card); border-right:1px solid var(--ag-line); }
.bslib-sidebar-layout > .main { background:var(--ag-bg); }
.card { background:var(--ag-card); border:1px solid var(--ag-line); border-radius:14px;
        box-shadow:0 1px 3px rgba(20,40,30,.06); }
.card-header { background:var(--ag-card); border-bottom:1px solid var(--ag-line); font-weight:600;
               display:flex !important; flex-direction:column !important; align-items:stretch !important; }
.card-footer { background:var(--ag-card); border-top:1px solid var(--ag-line); }
.card-header > .shiny-panel-conditional { width:100%; }
.btn-primary { background:var(--ag-green); border-color:var(--ag-green); color:#fff; }
.btn-primary:hover, .btn-primary:focus { background:var(--ag-green-d); border-color:var(--ag-green-d); }
.btn-light { background:var(--ag-soft); border-color:var(--ag-line); color:var(--ag-text); }
.btn-light:hover { background:var(--ag-accent-bg); color:var(--ag-text); }
.accordion { --bs-accordion-bg: var(--ag-card); }
.accordion-button { font-weight:600; font-size:.93rem; background:var(--ag-card); color:var(--ag-text); }
.accordion-button:not(.collapsed) { background:var(--ag-accent-bg) !important; color:var(--ag-text) !important; box-shadow:none; }
.accordion-button::after { filter: var(--ag-chevron, none); }
[data-bs-theme=dark] { --ag-chevron: invert(0.8); }
.accordion-button svg { margin-right:.5rem; fill:currentColor; }
.form-label, .control-label { font-size:.82rem; color:var(--ag-muted); margin-bottom:.15rem; }
.form-control, .form-select { font-size:.88rem; }
.dim-title { font-size:.8rem; font-weight:700; color:var(--ag-green); margin:.2rem 0 .1rem; }
.hint { font-size:.8rem; color:var(--ag-muted); }
/* segmented mode control */
#mode .shiny-options-group { display:flex; flex-wrap:wrap; gap:0; background:var(--ag-seg); border-radius:10px; padding:3px; }
#mode label.radio-inline { margin:0; padding:0; }
#mode input[type=radio] { display:none; }
#mode span { display:inline-block; padding:5px 12px; border-radius:8px; font-size:.85rem; cursor:pointer;
             color:var(--ag-muted); user-select:none; }
#mode input:checked + span { background:var(--ag-card); color:var(--ag-green); font-weight:600;
                             box-shadow:0 1px 2px rgba(0,0,0,.18); }
#mode .control-label { display:none; }
.toolbar { display:flex; flex-wrap:wrap; align-items:center; gap:.5rem; }
.toolbar .spacer { flex:1; }
.edge-bar { background:var(--ag-edge-bg); border:1px solid var(--ag-edge-line); border-radius:10px; padding:.35rem .5rem; }
.legend-chips { display:flex; flex-wrap:wrap; gap:.8rem; font-size:.78rem; color:var(--ag-muted); }
.chip { display:inline-flex; align-items:center; gap:.35rem; }
.sw { width:14px; height:10px; border-radius:3px; display:inline-block; }
.sw-line { height:3px; width:16px; border-radius:2px; }
.hoverbar { font-size:.8rem; color:var(--ag-text); min-height:1.2em; }
.stat-grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:.5rem; }
.stat { background:var(--ag-soft); border:1px solid var(--ag-line); border-radius:10px; padding:.45rem .6rem; }
.stat .k { font-size:.7rem; color:var(--ag-muted); text-transform:uppercase; letter-spacing:.04em; }
.stat .v { font-size:1.02rem; font-weight:700; color:var(--ag-text); }
.badge-check { display:inline-block; background:var(--ag-warn-bg); color:var(--ag-warn-fg); border:1px solid var(--ag-warn-line);
               border-radius:999px; padding:.15rem .6rem; font-size:.75rem; margin:.15rem .2rem 0 0; }
.badge-ok { background:var(--ag-ok-bg); color:var(--ag-ok-fg); border-color:var(--ag-ok-line); }
.badge-ok svg { fill:currentColor; }
.bslib-value-box { background:var(--ag-card) !important; color:var(--ag-text) !important;
                   border:1px solid var(--ag-line) !important; border-radius:14px !important; }
.bslib-value-box .value-box-area { padding:.7rem 1rem !important; }
.bslib-value-box .value-box-title { font-size:.78rem; color:var(--ag-muted); margin-bottom:.1rem; }
.bslib-value-box .value-box-title svg { fill:var(--ag-green) !important; }
.bslib-value-box .value-box-value { font-size:1.3rem; font-weight:700; color:var(--ag-text); margin-bottom:0; }
.bslib-value-box p { font-size:.75rem; color:var(--ag-muted); margin:0; }
table.table { font-size:.82rem; --bs-table-bg: var(--ag-card); --bs-table-color: var(--ag-text); }
table.table th { background:var(--ag-soft); color:var(--ag-text); position:sticky; top:0; }
table.table tr.sel-row td { background:var(--ag-sel-row); }
.empty { text-align:center; color:var(--ag-muted); padding:1.2rem; }
.empty ol { display:inline-block; text-align:left; margin:0; }
.field-badge { background:var(--ag-accent-bg); color:var(--ag-green); font-weight:600; font-size:.8rem; }
.theme-toggle { margin-left:auto; }
.leaflet-container { background: var(--ag-soft); font-family: inherit; }
.b-label { display:inline-block; background:#fff; color:#111; font-weight:700; font-size:11px; padding:0 5px;
           border-radius:5px; box-shadow:0 1px 2px rgba(0,0,0,.35); white-space:nowrap; cursor:pointer; }
.b-label.sel { background:#f2a600; }
.sys-pin { width:20px; height:20px; border-radius:50%; background:#1b2a4a; color:#fff; border:2px solid #fff;
           font-size:10px; font-weight:700; display:flex; align-items:center; justify-content:center; }
.leaflet-div-icon { background:transparent; border:none; }
[data-bs-theme=dark] .leaflet-control-attribution { background:rgba(26,32,30,.8); color:var(--ag-muted); }
[data-bs-theme=dark] .leaflet-control-attribution a { color:var(--ag-green); }
.leaflet-marker-icon:has(.b-label), .leaflet-marker-icon:has(.sys-pin) { pointer-events:none !important; }
.v3-bar { padding:6px 8px; gap:10px; flex-wrap:wrap; }
.v3-layers { display:flex; align-items:center; gap:10px; padding:0 8px 6px; flex-wrap:wrap; font-size:.85rem; }
.v3-layers .v3-lab { font-weight:600; white-space:nowrap; }
.v3-layers .shiny-input-container { margin-bottom:0 !important; width:auto; }
.v3-layers .form-check-inline { margin-right:.9rem; }
.v3-bar .form-group, .v3-bar .shiny-input-container { margin-bottom:0 !important; width:auto; }
#main_view .shiny-options-group { display:flex; }
.riser { width:12px; height:12px; border-radius:50%; background:#fff; border:3px solid #141414; box-sizing:border-box;
  vertical-align:middle; margin-right:4px; }
.t-label { display:inline-block; background:rgba(255,255,255,.85); color:#111; font-size:10px; font-weight:600;
  padding:0 3px; border-radius:3px; }
.t-out { width:0; height:0; border-left:7px solid transparent; border-right:7px solid transparent;
  border-bottom:13px solid #141414; }
.t-out.bad { border-bottom-color:#ffb000; }
.leaflet-marker-icon:has(.riser), .leaflet-marker-icon:has(.t-label),
.leaflet-marker-icon:has(.t-out) { pointer-events:none !important; }
.e-pin { width:14px; height:14px; border-radius:50%; background:#fff; border:3px solid #ff3fb4;
         box-shadow:0 1px 3px rgba(0,0,0,.4); }
.e-pin.sel { width:20px; height:20px; background:#ff3fb4; border-color:#fff; }
.e-pin.first { background:#ff3fb4; }
.b-move, .e-all { pointer-events:none; }
.leaflet-marker-icon:has(> .e-all) { pointer-events:none !important; background:transparent !important;
  border:none !important; }
.e-all svg { overflow:visible; }
.e-all .hd { pointer-events:all; cursor:move; }
.e-all.drag .ol { stroke-opacity:1; }
.leaflet-marker-icon:has(> .b-move) { pointer-events:none !important; background:transparent !important;
  border:none !important; }
.b-move svg { overflow:visible; }
.b-move .rl { pointer-events:stroke; cursor:move; }
.b-move .hd { pointer-events:all; cursor:move; }
.b-move.drag .rl { stroke:#ffd166; }
.e-pin, .e-mid { cursor:grab; touch-action:none; }
.e-mid { width:12px; height:12px; border-radius:50%; background:rgba(255,255,255,.75); border:2px dashed #ff3fb4; }
.e-pin.drag, .e-mid.drag { cursor:grabbing; background:#ff3fb4; }
.pop { font-size:12.5px; min-width:250px; color:#1f3b2f; }
.pop h6 { margin:0 0 2px; font-weight:700; font-size:14px; }
.pop .sub { color:#5f6f68; font-size:11.5px; margin-bottom:6px; }
.pop .kv { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; margin-bottom:6px; }
.pop .kv div { background:#f3f6f4; border-radius:6px; padding:3px 6px; }
.pop .kv b { display:block; font-size:12.5px; }
.pop .kv span { font-size:10px; color:#5f6f68; text-transform:uppercase; }
.pop .row2 { display:flex; flex-wrap:wrap; gap:4px; align-items:center; margin-top:5px; }
.pop .row2 .lbl { font-weight:600; min-width:52px; }
.pop button { border:1px solid #cfd8d3; background:#fff; border-radius:6px; padding:2px 8px; font-size:12px; cursor:pointer; }
.pop button:hover { background:#eef4f1; }
.pop button.danger { color:#b42318; border-color:#f1b5ae; }
.pop .step { color:#6b7a72; font-size:11px; margin-left:2px; }
.pop button.on { background:#2f6b4f; color:#fff; border-color:#2f6b4f; }
.pop select { font-size:12px; padding:1px 4px; border-radius:6px; border:1px solid #cfd8d3; }
.pop .flag { background:#fff4e5; color:#8a4b00; border-radius:6px; padding:3px 6px; margin-top:5px; font-size:11.5px; }
.pop .ok { background:#e9f7ef; color:#1d6b3f; border-radius:6px; padding:3px 6px; margin-top:5px; font-size:11.5px; }
"""

HINT_NORMAL = ("Click on a blue flow path line to place a WASCOB. Click a basin to change, resize or delete it; "
               "drag its dashed outline to move it (it snaps to the nearest flow path). Scroll to zoom, drag to pan.")
# Dragging (field edge corners, and a selected basin's move outline) is done here, not by Leaflet's marker
# dragging: the page moves the handle while the mouse is down and on release tells the server what moved and by how
# many screen pixels. If the server leaves it where it is (say a basin dropped off the flow paths) it springs back.
EDGE_DRAG_JS = """
(function () {
  let st = null;
  const pt = e => (e.touches && e.touches[0]) || (e.changedTouches && e.changedTouches[0]) || e;
  const SEL = '.e-pin, .e-mid, .b-move, .e-all';
  function springBack(icon, ml, mt) {          // once the server is done, put a handle it did not replace back
    const t0 = Date.now();
    const tick = () => {
      const busy = document.documentElement.classList.contains('shiny-busy');
      if (!icon.isConnected) return;
      if (busy || Date.now() - t0 < 700) { if (Date.now() - t0 < 60000) setTimeout(tick, 250); return; }
      icon.style.marginLeft = ml; icon.style.marginTop = mt;
    };
    setTimeout(tick, 250);
  }
  function down(e) {
    const h = e.target.closest && e.target.closest(SEL);
    if (!h || (e.button !== undefined && e.button !== 0 && e.type === 'mousedown')) return;
    e.stopPropagation(); e.preventDefault();
    const icon = h.closest('.leaflet-marker-icon') || h, p = pt(e);
    st = {h, icon, x: p.clientX, y: p.clientY, ml: icon.style.marginLeft, mt: icon.style.marginTop,
          bl: parseFloat(icon.style.marginLeft) || 0, bt: parseFloat(icon.style.marginTop) || 0};
    h.classList.add('drag');
  }
  function move(e) {
    if (!st) return;
    e.stopPropagation(); e.preventDefault();
    const p = pt(e);
    st.icon.style.marginLeft = (st.bl + p.clientX - st.x) + 'px';
    st.icon.style.marginTop = (st.bt + p.clientY - st.y) + 'px';
  }
  function up(e) {
    if (!st) return;
    e.stopPropagation(); e.preventDefault();
    const p = pt(e), dx = p.clientX - st.x, dy = p.clientY - st.y, h = st.h, s0 = st;
    h.classList.remove('drag');
    st = null;
    window.__edgeDragAt = Date.now();
    if (h.classList.contains('b-move')) {
      if (Math.hypot(dx, dy) >= 4)
        Shiny.setInputValue('berm_drag', {id: h.dataset.id, dx: dx, dy: dy, t: Date.now()}, {priority: 'event'});
      else                                   // a plain click on the outline opens the basin's popup
        Shiny.setInputValue('berm_click', {id: h.dataset.id, t: Date.now()}, {priority: 'event'});
      springBack(s0.icon, s0.ml, s0.mt);
      return;
    }
    const kind = h.classList.contains('e-mid') ? 'mid' : (h.classList.contains('e-all') ? 'all' : 'pin');
    Shiny.setInputValue('edge_drag', {kind: kind, k: +(h.dataset.k || 0),
                        dx: dx, dy: dy, t: Date.now()}, {priority: 'event'});
    springBack(s0.icon, s0.ml, s0.mt);
  }
  function click(e) {                       // the click that ends a drag must not reach the map
    if ((e.target.closest && e.target.closest(SEL)) || Date.now() - (window.__edgeDragAt || 0) < 300) {
      e.stopPropagation(); e.preventDefault();
    }
  }
  document.addEventListener('mousedown', down, true);
  document.addEventListener('touchstart', down, {capture: true, passive: false});
  document.addEventListener('mousemove', move, true);
  document.addEventListener('touchmove', move, {capture: true, passive: false});
  document.addEventListener('mouseup', up, true);
  document.addEventListener('touchend', up, true);
  document.addEventListener('click', click, true);
  document.addEventListener('dblclick', click, true);
})();
"""

HINT_EDGE = ("Drag the pink handle in the middle to shift the whole edge. Drag the pink corners to where the edge "
             "should be; drag a dashed dot in the middle of a side to add "
             "a corner there (or click the pink line). Click a corner, then Remove corner to delete it. Redraw starts "
             "a new outline. Then press Apply edge.")
HINT_REDRAW = ("Click the corners of the field in order (at least 3). Click the first corner (filled) to close the "
               "outline, then press Apply edge.")

WW_PANEL = ui.div(
    ui.layout_column_wrap(
        ui.value_box(ui.span(icon_svg("ruler-horizontal", height="0.95em"), " Length"), ui.output_text("ww_vb_len"),
                     ui.output_text("ww_vb_len_sub")),
        ui.value_box(ui.span(icon_svg("arrows-left-right", height="0.95em"), " Top width"), ui.output_text("ww_vb_top"),
                     ui.output_text("ww_vb_top_sub")),
        ui.value_box(ui.span(icon_svg("trowel", height="0.95em"), " Cut / fill"), ui.output_text("ww_vb_fc"),
                     "cubic yards"),
        ui.value_box(ui.span(icon_svg("scale-balanced", height="0.95em"), " Earthwork"), ui.output_text("ww_vb_bal"),
                     ui.output_text("ww_vb_bal_sub")),
        ui.value_box(ui.span(icon_svg("triangle-exclamation", height="0.95em"), " Checks"), ui.output_text("ww_vb_chk"),
                     "reaches to review"),
        ui.value_box(ui.span(icon_svg("dollar-sign", height="0.95em"), " Est. cost"), ui.output_text("ww_vb_cost"),
                     ui.output_text("ww_vb_cost_sub")),
        width="170px", fill=False, heights_equal="row",
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header(ui.div(
                ui.span("Flow system"),
                ui.div(ui.input_select("ww_sys", None, [], width="190px"), style="margin-bottom:-1rem"),
                ui.div(ui.input_checkbox_group("ww_lines", None, [], inline=True), style="margin-bottom:-1rem"),
                class_="toolbar")),
            ui.card_body(ui.output_plot("ww_plan", height="640px"), padding=0),
            ui.card_footer(ui.div("Blue lines are the flow paths; the waterway follows the ones ticked above from "
                                  "where enough drains to them. Red = cut, blue = fill, numbers = stations (ft from "
                                  "the upstream end). The highlighted line is the cross section shown on the right.",
                                  class_="hint")),
        ),
        ui.card(
            ui.card_header("Design"),
            ui.navset_underline(
                ui.nav_panel("Cross section",
                             ui.div(ui.input_select("ww_sta", None, [], width="100%"), class_="mt-2"),
                             ui.output_plot("ww_xsec", height="330px"),
                             ui.output_ui("ww_sec_info")),
                ui.nav_panel("Profile", ui.output_plot("ww_profile", height="470px")),
                ui.nav_panel("Summary", ui.output_ui("ww_info")),
            ),
        ),
        col_widths={"sm": (12, 12), "lg": (7, 5)},
    ),
    ui.card(
        ui.card_header(ui.div(
            ui.span("Reaches"), ui.div(class_="spacer"),
            ui.download_button("dl_ww_pdf", "PDF", icon=icon_svg("file-pdf"), class_="btn-sm btn-primary"),
            ui.download_button("dl_ww_sec", "Sections (.csv)", icon=icon_svg("file-export"), class_="btn-sm btn-light"),
            ui.download_button("dl_ww_reach", "Reaches (.csv)", icon=icon_svg("file-export"),
                               class_="btn-sm btn-light"),
            ui.download_button("dl_ww_geojson", "Centerline (.geojson)", icon=icon_svg("file-export"),
                               class_="btn-sm btn-light"),
            ui.download_button("dl_ww_xml", "LandXML surface", icon=icon_svg("truck-moving"),
                               class_="btn-sm btn-light"),
            class_="toolbar")),
        ui.div(ui.output_ui("ww_table"), style="overflow-x:auto"),
    ),
)

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.accordion(
            ui.accordion_panel(
                "Field", 
                ui.input_text("folder", "Data folder", ag.DOWNLOADS_DIR),
                ui.input_text("prefix", "WebODM file prefix", ag.TASK_PREFIX),
                ui.input_action_button("load", "Load field", icon=icon_svg("folder-open"), class_="btn-primary w-100"),
                ui.div(ui.span("or upload a field", class_="hint"), class_="mt-3 mb-1"),
                upload_input("upload"),
                ui.div(UPLOAD_HELP, class_="hint", style="margin-top:-0.6rem"),
                ui.input_action_button("demo", "Try the demo field", icon=icon_svg("seedling"),
                                       class_="btn-outline-secondary w-100 mt-2"),
                ui.div("A made-up field (no real place) to try the app without your own data.", class_="hint"),
                ui.div(ui.output_text("edge_info"), class_="hint mt-2"),
                icon=icon_svg("map"),
            ),
            ui.accordion_panel(
                "Basin design",
                ui.input_select("default_type", "Default ridge type", TYPE_CHOICES, selected=ag.WASCOB_TYPE),
                ui.layout_columns(
                    num("freeboard", "Freeboard ft", ag.WASCOB_FREEBOARD_FT, 0.25, 0,
                        tip="Height of the ridge top above the full design water level."),
                    num("max_fill", "Max fill ft", ag.WASCOB_MAX_FILL_FT, 0.5, 1, ag.WASCOB_MAX_HEIGHT_638_FT,
                        tip="Ridges taller than this are flagged; the basin is held to this height (638 allows "
                            "15 ft settled)."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("settle", "Settlement %", ag.SETTLEMENT * 100, 1, ag.SETTLEMENT_MIN_638 * 100,
                        tip="The ridge is built this much higher so it settles to the design height (638: at "
                            "least 5%)."),
                    num("shrink", "Shrink %", ag.SHRINK * 100, 1, 0,
                        tip="Compacted fill needs this much more cut. Cut = fill x (1 + shrink)."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("cn", "Curve number", ag.CURVE_NUMBER, 1, 30, 98,
                        tip="Runoff curve number. Row crop: soil group B ~78, C ~85, D ~89."),
                    num("drain_h", "Drain time h", ag.DRAIN_HOURS, 1, 1,
                        tip="The tile riser empties the basin in about this long; sets the orifice."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("sed_years", "Sediment yr", ag.SEDIMENT_YEARS, 1, 0,
                        tip="The basin also stores this many years of sediment."),
                    num("sed_deliv", "Delivery", ag.SEDIMENT_DELIVERY, 0.05, 0, 1,
                        tip="Share of the eroded soil (RUSLE) that reaches the basin."),
                    col_widths=(6, 6), gap="0.5rem"),
                icon=icon_svg("sliders"),
            ),
            ui.accordion_panel(
                "Waterway design",
                ui.layout_columns(
                    num("ww_v", "Max velocity ft/s", WW0["v"], 0.5, 1, 8,
                        tip="Permissible velocity in short grass (NRCS 412): about 5 ft/s for a good sod on "
                            "erosion-resistant soil, 4 on easily eroded soil, 3 where the grass is slow to start."),
                    num("ww_fb", "Freeboard ft", WW0["fb"], 0.1, 0,
                        tip="Depth added above the design flow depth in tall grass."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.input_radio_buttons("ww_shape", "Channel shape", SHAPES, selected=WW0["shape"], inline=True),
                ui.layout_columns(
                    num("ww_z", "Sides H:1, at most", WW0["z"], 0.5, 2,
                        tip="The channel sides are no steeper than this: a trapezoid's side slopes, or a parabola's "
                            "slope at its edge (its steepest). Flatter = wider and shallower: the flow spreads out "
                            "and slows down, and equipment can cross. NRCS 412: 2:1 or flatter, 4:1 or flatter to "
                            "cross."),
                    ui.panel_conditional(
                        "input.ww_shape === 'trapezoid'",
                        num("ww_bmin", "Min bottom ft", WW0["bmin"], 1, 1,
                            tip="Narrowest flat bottom tried; the design widens it until the velocity is under the "
                                "limit.")),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    ui.input_select("ww_rs", "Retardance, velocity", RETARD, selected=WW0["rs"]),
                    ui.input_select("ww_rc", "Retardance, depth", RETARD, selected=WW0["rc"]),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("ww_tmin", "Min top width ft", WW0["tmin"], 1, 4),
                    num("ww_tmax", "Max top width ft", WW0["tmax"], 5, 10),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("ww_start", "Starts at acres", WW0["start"], 0.5, 0.5,
                        tip="The waterway starts where this much drains to the flow path."),
                    num("ww_c", "Runoff C", WW0["c"], 0.05, 0.05, 1,
                        tip="Rational-method runoff coefficient for the 10-year peak flow. Row crop: 0.3-0.5."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.layout_columns(
                    num("ww_sec", "Sections every ft", WW0["sec"], 25, 25),
                    num("c_ww", "Shaping $/cy", WW0["earth"], 0.25, 0, tip="Waterway shaping, per cy of cut."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.input_switch("ww_on_map", "Show the waterway on the WASCOB map", True),
                ui.div("Velocity is checked in short grass, depth in tall grass. Manning n comes from the retardance "
                       "class and V x R (USDA Ag. Handbook 667). Seeding uses the Costs panel's $/ac.",
                       class_="hint"),
                icon=icon_svg("water"),
            ),
            ui.accordion_panel(
                "Costs",
                ui.layout_columns(
                    num("c_earth", "Fill $/cy", COST0["earth"], 0.25, 0,
                        tip="Embankment: borrow, carry, place and compact, per cubic yard of fill."),
                    num("c_riser", "Riser $ each", COST0["riser"], 50, 0, tip="Tile inlet riser with orifice plate."),
                    num("c_seed", "Seeding $/ac", COST0["seed"], 25, 0, tip="Grassed slopes: seedbed, seed, mulch."),
                    num("c_cutoff", "Cutoff $/cy", COST0["cutoff"], 0.25, 0,
                        tip="Foundation cutoff trench (638: ridges holding over 3 ft of water): dig and backfill "
                            "with compacted fill."),
                    num("c_tile", "Tile price %", COST0["tile_pct"], 5, 0,
                        tip="Outlet tile, installed: 100% = $3/ft for 4 in up to $14/ft for 12 in. Each basin's tile runs to "
                            "the riser of the next basin down, or to the outlet."),
                    num("c_mob", "Mobilization $", COST0["mob"], 100, 0, tip="Once for the job."),
                    col_widths=(6, 6), gap="0.5rem"),
                ui.div("Installed contractor prices: set them to yours. Cost-share is not taken off.",
                       class_="hint"),
                icon=icon_svg("dollar-sign"),
            ),
            ui.accordion_panel(
                "Ridge dimensions",
                ui.div("Slopes are horizontal : 1 vertical.", class_="hint mb-1"),
                type_dims("broad"), type_dims("grassback"), type_dims("narrow"),
                ui.div(f"NRCS 638: front + back at least {ag.WASCOB_MIN_COMBINED_SLOPE:g}:1, nothing steeper than "
                       f"{ag.WASCOB_STEEPEST_SLOPE:g}:1, farmed slopes {ag.WASCOB_FARMABLE_SLOPE:g}:1 or flatter.",
                       class_="hint mt-1"),
                icon=icon_svg("mountain"),
            ),
            ui.accordion_panel(
                "Planter passes",
                num("planter_ft", "Planter width (ft)", ag.PLANTER_WIDTH_FT, 2.5, 5),
                ui.input_switch("auto_dir", "Pick the direction for me", ag.PASS_DIRECTION_DEG is None),
                ui.panel_conditional("!input.auto_dir",
                                     num("bearing", "Pass bearing (deg from north)", ag.PASS_DIRECTION_DEG or 0.0,
                                         1, 0, 180)),
                ui.input_switch("align", "Line ridges up with the passes", ag.ALIGN_WASCOBS_TO_PASSES),
                ui.input_switch("show_passes", "Show passes on the map", True),
                icon=icon_svg("tractor"),
            ),
            ui.accordion_panel(
                "Field edge",
                ui.div("Draw a new edge with the Draw edge tool on the map, or:", class_="hint mb-1"),
                ui.layout_columns(num("edge_buf", "Grow (+) / shrink (-) ft", 0, 5),
                                  ui.input_action_button("edge_apply_buf", "Apply", class_="btn-sm btn-light mt-4"),
                                  col_widths=(8, 4)),
                ui.input_file("edge_upload", "Load a boundary (.geojson)", accept=[".geojson", ".json"]),
                ui.layout_columns(ibtn("edge_reset", "Photo edge", "rotate-left"),
                                  ui.download_button("dl_edge", "Save edge", icon=icon_svg("file-export"),
                                                     class_="btn-sm btn-light"), col_widths=(6, 6)),
                icon=icon_svg("draw-polygon"),
            ),
            ui.accordion_panel(
                "Export",
                ui.download_button("dl_pdf", "PDF report", icon=icon_svg("file-pdf"), class_="btn-primary w-100"),
                ui.download_button("dl_csv", "Quantities (.csv)", icon=icon_svg("file-export"),
                                   class_="btn-light w-100 mt-1"),
                ui.download_button("dl_tile", "Tile and risers (.csv)", icon=icon_svg("file-export"),
                                   class_="btn-light w-100 mt-1"),
                ui.download_button("dl_geojson", "Ridges, tile and risers (.geojson)", icon=icon_svg("file-export"),
                                   class_="btn-light w-100 mt-1"),
                ui.input_action_button("export", "LandXML + GeoTIFF for machine control", icon=icon_svg("truck-moving"),
                                       class_="btn-primary w-100 mt-2"),
                ui.div(ui.output_text("export_note"), class_="hint mt-1"),
                icon=icon_svg("file-export"),
            ),
            id="acc", open=["Field", "Basin design"], multiple=True,
        ),
        width=330,
    ),
    ui.tags.head(ui.tags.style(CSS), ui.tags.script(EDGE_DRAG_JS), ui.tags.script(
        "$(document).on('shiny:inputchanged', function(e){ if (e.name === 'main_view' || e.name === 'practice') "
        "setTimeout(function(){ window.dispatchEvent(new Event('resize')); }, 150); });")),
    ui.navset_underline(
    ui.nav_panel(ui.span(icon_svg("layer-group", height="0.9em"), " WASCOBs"),
    ui.layout_column_wrap(
        ui.value_box(ui.span(icon_svg("layer-group", height="0.95em"), " WASCOBs"), ui.output_text("vb_n"), ui.output_text("vb_n_sub")),
        ui.value_box(ui.span(icon_svg("ruler-horizontal", height="0.95em"), " Ridge"), ui.output_text("vb_len"), "total length"),
        ui.value_box(ui.span(icon_svg("trowel", height="0.95em"), " Fill / cut"), ui.output_text("vb_fc"), "cubic yards"),
        ui.value_box(ui.span(icon_svg("scale-balanced", height="0.95em"), " Earthwork"), ui.output_text("vb_bal"), ui.output_text("vb_bal_sub")),
        ui.value_box(ui.span(icon_svg("triangle-exclamation", height="0.95em"), " Checks"), ui.output_text("vb_chk"), "basins to review"),
        ui.value_box(ui.span(icon_svg("dollar-sign", height="0.95em"), " Est. cost"), ui.output_text("vb_cost"),
                     ui.output_text("vb_cost_sub")),
        width="170px", fill=False, heights_equal="row",
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header(
                ui.div(
                    ui.input_radio_buttons("main_view", None, {"map": "Map", "3d": "3D view"}, selected="map",
                                           inline=True),
                    ui.tooltip(ibtn("edge_mode", "Edit field edge", "draw-polygon"),
                               "Move, add or remove corners of the field edge, or draw a new one"),
                    ui.div(class_="spacer"),
                    ui.tooltip(ibtn("auto", "Auto-place", "wand-magic-sparkles"),
                               "Lay out a WASCOB series on every flow system, like the report does."),
                    ui.tooltip(ibtn("undo_pl", "Undo", "rotate-left"), "Undo the last basin change"),
                    ibtn("unzoom", "Full field", "expand"),
                    ui.tooltip(ibtn("clear", "Clear", "trash"), "Remove all basins"),
                    class_="toolbar"),
                ui.output_ui("edge_bar"),
            ),
            ui.card_body(
                ui.panel_conditional("input.main_view !== '3d'", output_widget("map", height="680px")),
                ui.panel_conditional(
                    "input.main_view === '3d'",
                    ui.div(ui.input_select("v3_view", None, {"proposed": "Proposed (full basin)",
                                                             "existing": "Existing ground"}),
                           ui.input_select("v3_ve", None, {"1": "1x height", "2": "2x height", "3": "3x height",
                                                           "5": "5x height"}, selected="3"),
                           ui.input_switch("v3_all", "All basins", True),
                           class_="toolbar v3-bar"),
                    ui.div(ui.span(icon_svg("layer-group"), " Layers", class_="v3-lab"),
                           ui.input_checkbox_group("v3_layers", None, V3_LAYERS, selected=list(V3_LAYERS),
                                                   inline=True),
                           class_="v3-layers"),
                    output_widget("basin3d", height="620px"),
                    ui.div("Drag to turn, scroll to zoom, right-drag to pan. Brown = berm, orange = borrow, blue = "
                           "water filling the basin at the design storm, dark lines = tile and risers.",
                           class_="hint px-2 pb-1")),
                padding=0),
            ui.card_footer(
                ui.div(ui.output_text("mode_hint"), class_="hint"),
                ui.div(ui.output_text("hover_info"), class_="hoverbar mt-1"),
                ui.div(
                    ui.span(ui.span(class_="sw sw-line", style="background:#257de0"), "Main flow path", class_="chip"),
                    ui.span(ui.span(class_="sw", style="background:#99663a"), "Berm (fill)", class_="chip"),
                    ui.span(ui.span(class_="sw", style="background:#1f73d9;opacity:.6"), "Water, full", class_="chip"),
                    ui.span(ui.span(class_="sw", style="background:#f28c40;opacity:.5"), "Borrow (cut)",
                            class_="chip"),
                    ui.span(ui.span(class_="sw sw-line",
                                    style="background:repeating-linear-gradient(90deg,#141414 0 5px,transparent 5px 8px)"),
                            "Tile", class_="chip"),
                    ui.span(ui.span(class_="riser", style="display:inline-block;position:static"), "Riser",
                            class_="chip"),
                    ui.span(ui.span(class_="sw sw-line", style="background:#f2a600"), "Selected", class_="chip"),
                    ui.span(ui.span(class_="sw sw-line", style="background:#fff;border:1px solid #999"), "Field edge",
                            class_="chip"),
                    class_="legend-chips mt-2"),
            ),
        ),
        ui.card(
            ui.card_header(
                ui.div(ui.span("Selected basin"), ui.div(class_="spacer"),
                       ui.div(ui.input_select("sel", None, [], width="110px"), style="margin-bottom:-1rem"),
                       class_="toolbar")),
            ui.layout_columns(
                ui.input_select("sel_type", "Ridge type", {"default": "Use default", **TYPE_CHOICES}),
                num("move_ft", "Move step ft", 10, 5, 1),
                col_widths=(7, 5), gap="0.5rem"),
            ui.div(ibtn("up", "Upstream", "angles-up"), ibtn("dn", "Downstream", "angles-down"),
                   ui.div(class_="spacer"),
                   ibtn("del_sel", "Delete", "trash", cls="btn-outline-danger"), class_="toolbar mb-1"),
            ui.div("Move a basin: drag its dashed outline on the map.", class_="small text-muted mb-2"),
            ui.navset_underline(
                ui.nav_panel("Summary", ui.output_ui("sel_info")),
                ui.nav_panel("Sections", ui.output_plot("sections", height="470px")),
            ),
        ),
        col_widths={"sm": (12, 12), "lg": (8, 4)},
    ),
    ui.card(
        ui.card_header(ui.div(ui.span("Quantities"), ui.div(class_="spacer"),
                              ui.download_button("dl_csv2", "CSV", icon=icon_svg("file-export"),
                                                 class_="btn-sm btn-light"), class_="toolbar")),
        ui.div(ui.output_ui("table"), style="overflow-x:auto"),
    ),
    value="wascob"),
    ui.nav_panel(ui.span(icon_svg("water", height="0.9em"), " Grassed waterway"), WW_PANEL, value="waterway"),
    id="practice"),
    title=ui.div(ui.span("WASCOB Designer"), ui.output_ui("field_badge", inline=True),
                 ui.div(ui.tooltip(ui.input_dark_mode(id="theme", mode="light"), "Light / dark theme"),
                        class_="theme-toggle"),
                 style="display:flex; align-items:center; gap:.6rem; width:100%"),
    fillable=False,
    window_title="WASCOB Designer",
)


# ==========================================
# SERVER
# ==========================================
DARK = dict(bg="#1a201e", fg="#e3ebe7", muted="#9db0a7", grid="#3a4642", ink="#e3ebe7")
LIGHT = dict(bg="#ffffff", fg="#1f3b2f", muted="#5f6f68", grid="#c9d2ce", ink="#191919")


def _hex(c):
    try:
        return mcolors.to_hex(c)
    except (ValueError, TypeError):
        return ""


def style_fig(fig, pal):
    """Recolor a matplotlib figure for the light or dark theme."""
    fig.set_facecolor(pal["bg"])
    for a in fig.axes:
        a.set_facecolor(pal["bg"])
        a.tick_params(colors=pal["muted"])
        for sp in a.spines.values():
            sp.set_color(pal["grid"])
        a.title.set_color(pal["fg"])
        a.xaxis.label.set_color(pal["muted"])
        a.yaxis.label.set_color(pal["muted"])
        a.grid(color=pal["grid"], alpha=0.5)
        for ln in a.get_lines():
            if _hex(ln.get_color()) == "#191919":
                ln.set_color(pal["ink"])
        for t in a.texts:
            if _hex(t.get_color()) == "#000000":
                t.set_color(pal["fg"])
        lg = a.get_legend()
        if lg:
            for t in lg.get_texts():
                t.set_color(pal["fg"])
    return fig


def server(input, output, session):
    FIELD = reactive.value(None)
    placements = reactive.value([])
    selected = reactive.value(None)
    export_msg = reactive.value("")
    edge_on = reactive.value(False)          # editing the field edge
    corners = reactive.value([])             # field edge corners being edited (UTM x, y)
    redraw = reactive.value(False)           # drawing a new outline corner by corner
    sel_corner = reactive.value(None)        # index of the corner picked to move
    zoom_rv = reactive.value(None)           # map zoom (the move outline is drawn in screen pixels)
    hint = reactive.value("")
    pop_for = reactive.value(None)           # basin whose popup is open
    EH = {"hist": []}                        # undo history for the edge editor
    field_key = reactive.value(0)            # a new map widget per loaded field
    map_gen = reactive.value(0)              # bumped when a new map widget is up: the layers draw onto it
    hover = reactive.value(None)
    MS = {}                                  # this session's map layers
    counter = {"n": 0}

    def layout_path():
        F = FIELD.get()
        return os.path.join(F["out_dir"], "wascob_app_layout.json") if F else None

    def save_layout(pl):
        p = layout_path()
        F = FIELD.get()
        if p and F is not None:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            out_ = []
            for q in pl:                # map coordinates too, so the layout survives a rebuilt terrain grid
                x_, y_ = ag.cell_xy(F["T"], int(q["cell"]))
                out_.append({**q, "x": round(float(x_), 2), "y": round(float(y_), 2)})
            with open(p, "w") as fh:
                json.dump(out_, fh, indent=1)

    def set_placements(pl, undoable=True):
        if undoable:
            UNDO.append(list(placements.get()))
            del UNDO[:-30]
        placements.set(pl)
        save_layout(pl)

    UNDO = []

    @reactive.effect
    @reactive.event(input.undo_pl)
    def _undo_pl():
        if not UNDO:
            ui.notification_show("Nothing to undo.", duration=3)
            return
        pl = UNDO.pop()
        set_placements(pl, undoable=False)
        if selected.get() not in {p["id"] for p in pl}:
            selected.set(pl[0]["id"] if pl else None)
            pop_for.set(None)

    def split_basin(bid):
        """Replace a basin whose ridge crosses several branches with one basin per branch; report the cost."""
        F = FIELD.get()
        b = dmap().get(bid)
        if F is None or b is None:
            return
        T = F["T"]
        net = stream_net(F)
        with ui.Progress() as pg:
            pg.set(0.3, message=f"Finding a site on each branch above {bid}...")
            ss = ag.split_sites(T, b, net)
            if not ss:
                ui.notification_show("No site on each branch where the ridges stay apart (within 150 ft up).",
                                     type="warning", duration=6)
                return
            pl = placements.get()
            taken = {q["cell"] for q in pl if q["id"] != bid}
            ss = [c for c in ss if c not in taken]
            if len(ss) < 2:
                ui.notification_show("Another basin is already on one of the branches.", type="warning")
                return
            new = [{"id": new_id(), "cell": int(c), "type": "default"} for c in ss]
            trial = [q for q in pl if q["id"] != bid] + new
            pg.set(0.7, message="Designing the new basins...")
            P = params()
            before = sum(q["cost"]["total"] for q in designs())
            D2 = design_all(F, trial, P)
            apply_costs(cost_params())
            after = ag.add_costs(T, D2)
        set_placements(trial)
        select(new[0]["id"])
        names = " + ".join(q["id"] for q in new)
        ui.notification_show(f"{bid} split into {names}. Layout cost {ag.usd(before)} → {ag.usd(after)} "
                             f"({'saves' if after < before else 'adds'} {ag.usd(abs(after - before))}). "
                             "Undo puts it back.", type="message" if after < before else "warning", duration=10)

    def new_id():
        counter["n"] += 1
        return f"B{counter['n']}"

    # ---- load ----
    up_state = {"folder": None, "prefix": None}

    def ask_for_files(folder, prefix, have_o, have_d, colored, notes=()):
        """A dialog asking for the missing file(s), with an upload button."""
        need = []
        if not have_o:
            need.append("the orthophoto GeoTIFF")
        if not have_d:
            need.append("the terrain (DTM) or surface (DSM) elevation GeoTIFF")
        lines = [ui.p(f"No {' or '.join(need)} found" + (f" for '{prefix}' in {folder}." if folder else ".")),
                 ui.p("The DTM/DSM there is a colored picture, not elevations: download the elevation GeoTIFF "
                      "(WebODM: Download Assets > Terrain / Surface Model GeoTIFF).", class_="text-warning")
                 if colored else None,
                 ui.p("Select " + " and ".join(need) + ", or the WebODM 'All assets' zip:"),
                 upload_input("upload_modal", "Select files"),
                 ui.div(UPLOAD_HELP, class_="hint"),
                 ui.hr(),
                 ui.p("No data to hand? Try the app on a made-up field:"),
                 ui.input_action_button("demo_modal", "Use the demo field", icon=icon_svg("seedling"),
                                        class_="btn-outline-secondary")]
        lines += [ui.div(n_, class_="hint text-warning") for n_ in notes]
        ui.modal_show(ui.modal(*lines, title="Select the field files", easy_close=True,
                               footer=ui.modal_button("Cancel")))

    def load_from(folder, prefix):
        have_o, have_d, colored = field_files(folder, prefix) if os.path.isdir(folder) else (False, False, False)
        if not (have_o and have_d):
            ask_for_files(folder, prefix, have_o, have_d, colored)
            return
        demo = is_demo(folder, prefix)
        saved = (ag.USE_USGS_LIDAR, ag.OFFLINE, ag.RAIN_10YR_24HR_IN)
        if demo:                                    # made-up place: nothing to download for it
            ag.USE_USGS_LIDAR, ag.OFFLINE, ag.RAIN_10YR_24HR_IN = False, True, DEMO_RAIN_IN
        with ui.Progress(min=0, max=4) as prog:
            prog.set(0, message="Loading the demo field..." if demo else "Loading the field...")
            try:
                F = load_field(folder, prefix, prog)
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Couldn't load the field: {e}", type="error", duration=12)
                return
            finally:
                ag.USE_USGS_LIDAR, ag.OFFLINE, ag.RAIN_10YR_24HR_IN = saved
        show_field(F)
        if demo:
            ui.notification_show("Demo field: made-up terrain and imagery, not a real place. Planter direction is "
                                 "set to automatic. Click a blue flow path to place a WASCOB, or Auto-place.",
                                 duration=10)

    def load_demo():
        ui.modal_remove()
        ui.update_text("folder", value=DEMO_DIR)
        ui.update_text("prefix", value=DEMO_PREFIX)
        # the demo's drainageways run north-south: let the app pick the planter direction (across the flow), so
        # the ridges lie across it rather than along a fixed bearing set for another field
        ui.update_switch("auto_dir", value=True)
        load_from(DEMO_DIR, DEMO_PREFIX)

    @reactive.effect
    @reactive.event(input.demo)
    def _demo():
        load_demo()

    @reactive.effect
    @reactive.event(input.demo_modal)
    def _demo_modal():
        load_demo()

    @reactive.effect
    @reactive.event(input.load, ignore_none=False)
    def _load():
        load_from(input.folder().strip().strip('"'), input.prefix().strip())

    def handle_upload(files):
        if not files:
            return
        # files added one at a time (orthophoto now, DTM next) go to the same field
        if up_state["folder"] is None or any(f["name"].lower().endswith(".zip") for f in files):
            prefix = safe_prefix(next((f["name"] for f in files if f["name"].lower().endswith(".zip")),
                                      files[0]["name"]))
            try:
                up_state.update(folder=os.path.join(upload_root(), prefix), prefix=prefix)
            except OSError as e:
                ui.notification_show(f"Couldn't save the upload: {e}", type="error", duration=12)
                return
        folder, prefix = up_state["folder"], up_state["prefix"]
        with ui.Progress(min=0, max=1) as prog:
            prog.set(0.3, message="Reading the uploaded files...")
            try:
                found, notes = take_uploads(files, folder, prefix)
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Couldn't read the upload: {e}", type="error", duration=12)
                return
        have_o, have_d, colored = field_files(folder, prefix)
        if found:
            ui.notification_show("Got: " + ", ".join({"ortho": "orthophoto", "dtm": "terrain model (DTM)",
                                                      "dsm": "surface model (DSM)"}[k] for k in found), duration=6)
        if not (have_o and have_d):
            ask_for_files(None, prefix, have_o, have_d, colored, notes)
            return
        ui.modal_remove()
        for n_ in notes:
            ui.notification_show(n_, type="warning", duration=8)
        ui.update_text("folder", value=folder)
        ui.update_text("prefix", value=prefix)
        up_state.update(folder=None, prefix=None)               # the next upload starts a new field
        load_from(folder, prefix)

    @reactive.effect
    @reactive.event(input.upload)
    def _upload():
        handle_upload(input.upload())

    @reactive.effect
    @reactive.event(input.upload_modal)
    def _upload_modal():
        handle_upload(input.upload_modal())

    def show_field(F):
        T0 = F["T"]
        hs = ag.hillshade(T0["z"], T0["cell"])
        miss = np.all(np.abs(F["rgb"] - np.array([0.62, 0.64, 0.55])) < 1e-3, axis=2) | ~np.isfinite(T0["z"])
        F["rgba"] = np.dstack([F["rgb"], (~miss).astype(np.float32)])
        F["hs"] = np.where(np.isfinite(T0["z"]), hs, np.nan)
        F["field0"] = F["field"]
        F["edge_ver"] = 0
        geo_setup(F)
        if os.path.isfile(edge_file(F)):
            try:
                F, _ = set_field_edge(F, read_edge(edge_file(F), F["crs"]))
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Saved field edge not used: {e}", type="warning")
        _design_cache.clear()
        FIELD.set(F)
        edge_on.set(False)
        corners.set([])
        pop_for.set(None)
        field_key.set(field_key.get() + 1)
        pl = []
        lp = layout_path()
        if lp and os.path.isfile(lp):
            try:
                with open(lp) as fh:
                    pl = layout_cells(F["T"], json.load(fh))
            except (ValueError, KeyError):
                pl = []
        counter["n"] = max([int(p["id"][1:]) for p in pl if p["id"][1:].isdigit()] + [0])
        placements.set(pl)
        selected.set(pl[0]["id"] if pl else None)
        ui.notification_show(f"Field loaded ({len(pl)} saved basins)." if pl else
                             "Field loaded. Click a flow path to place a WASCOB, or press Auto-place.", duration=6)

    # ---- parameters and designs ----
    @reactive.calc
    def params():
        P = {"default_type": input.default_type(), "freeboard": input.freeboard(), "max_fill": input.max_fill(),
             "settle": input.settle(), "shrink": input.shrink(), "cn": input.cn(), "drain_h": input.drain_h(),
             "sed_years": input.sed_years(), "sed_deliv": input.sed_deliv(), "planter_ft": input.planter_ft(),
             "auto_dir": input.auto_dir(), "bearing": input.bearing(), "align": input.align(),
             "show_passes": input.show_passes()}
        for k in TYPES0:
            for s in ("front", "back", "top"):
                P[f"{k}_{s}"] = input[f"{k}_{s}"]()
        bad = [k for k, v in P.items() if v is None]
        if bad:
            raise ValueError(f"fill in {', '.join(bad)}")
        return P

    @reactive.calc
    def designs():
        F = FIELD.get()
        if F is None:
            return []
        try:
            P = params()
        except ValueError:
            return []
        D = design_all(F, placements.get(), P)
        apply_costs(cost_params())
        ag.add_costs(F["T"], D)
        return D

    def cost_params():
        C = {"earth": input.c_earth(), "riser": input.c_riser(), "seed": input.c_seed(), "tile_pct": input.c_tile(),
             "mob": input.c_mob(), "cutoff": input.c_cutoff()}
        return {k: (COST0[k] if v is None else float(v)) for k, v in C.items()}

    def dmap():
        return {b["id"]: b for b in designs()}

    # ---- selection widgets ----
    @reactive.effect
    def _sync_sel():
        ids = [p["id"] for p in placements.get()]
        cur = selected.get() if selected.get() in ids else (ids[-1] if ids else None)
        ui.update_select("sel", choices=ids, selected=cur)

    @reactive.effect
    @reactive.event(input.sel)
    def _sel_changed():
        selected.set(input.sel() or None)
        p = next((p for p in placements.get() if p["id"] == input.sel()), None)
        if p:
            ui.update_select("sel_type", selected=p["type"])

    @reactive.effect
    @reactive.event(input.sel_type)
    def _type_changed():
        sid = selected.get()
        pl = placements.get()
        if any(p["id"] == sid and p["type"] != input.sel_type() for p in pl):
            set_placements([dict(p, type=input.sel_type()) if p["id"] == sid else p for p in pl])

    # ---- map clicks (Leaflet events arrive inside a reactive context) ----
    def on_map(**kw):
        F = FIELD.get()
        if F is None or "coordinates" not in kw:
            return
        lat, lon = kw["coordinates"]
        x, y = F["from_ll"].transform(lon, lat)
        t = kw.get("type")
        if t == "click":
            with reactive.isolate():
                if edge_on.get():
                    edge_click(x, y)
                else:
                    _click(x, y)
        elif t == "mousemove":
            now = time.time()
            if now - MS.get("hover_t", 0) > HOVER_EVERY_S:
                MS["hover_t"] = now
                hover.set((x, y))
        elif t == "mouseout":
            hover.set(None)

    def label_hit(F, x, y):
        m = MS.get("map")
        if m is None:
            return None
        mpp = 156543.03 * math.cos(math.radians(F["lat"])) / 2 ** (m.zoom or 17)   # ground metres per pixel
        best, bd = None, None
        for b in designs():
            _, (x1, y1) = centerline(b)
            dx, dy = (x - x1) / mpp, (y - y1) / mpp
            wid = 10 + 7 * len(b["id"])
            if -2 <= dx <= wid and abs(dy) <= 9:
                d = abs(dx - wid / 2) + 2 * abs(dy)            # nearest label centre wins when they overlap
                if bd is None or d < bd:
                    best, bd = b["id"], d
        return best

    def basin_hit(F, x, y):
        """The basin under a click: its label, its ridge line (within ~10 px) or its berm."""
        bid = label_hit(F, x, y)
        if bid is not None:
            return bid
        T = F["T"]
        i, j = int((T["y1"] - y) / T["cell"]), int((x - T["x0"]) / T["cell"])
        for b in designs():
            r, c = b["rows"], b["cols"]
            if r.start <= i < r.stop and c.start <= j < c.stop and b["footprint"][i - r.start, j - c.start]:
                return b["id"]
        return nearest_basin(designs(), x, y, max_m=10 * mpp_now(F))

    def select(bid, popup=True):
        selected.set(bid)
        ui.update_select("sel", selected=bid)
        p = next((q for q in placements.get() if q["id"] == bid), None)
        if p:
            ui.update_select("sel_type", selected=p["type"])
        pop_for.set(bid if popup else None)

    def _click(x, y):
        F = FIELD.get()
        if F is None:
            return
        bid = basin_hit(F, x, y)
        if bid is not None:
            select(bid)
            hint.set("")
            return
        c = stream_hit(F, x, y, max(2.0 * F["T"]["cell"], 8 * mpp_now(F)))
        if c is None:                                # a click off the flow paths just clears the selection
            pop_for.set(None)
            hint.set("")
            return
        hint.set("")
        if any(q["cell"] == c for q in placements.get()):
            return
        p = {"id": new_id(), "cell": c, "type": "default"}
        set_placements(placements.get() + [p])
        select(p["id"])

    # ---- basin popup ----
    def popup_html(b):
        L = b["length_ft"]
        setlen = b.get("length_set_ft")
        flags = list(b["flags"]) + ([f"overlaps {', '.join(b['overlaps'])}"] if b.get("overlaps") else [])

        def act(a, v=None):
            vv = "" if v is None else f",v:{v}"
            return f"Shiny.setInputValue('pop',{{a:'{a}'{vv},t:Date.now()}},{{priority:'event'}})"

        cur = next((q["type"] for q in placements.get() if q["id"] == b["id"]), "default")
        opts = "".join(f'<option value="{k}"{" selected" if k == cur else ""}>{v}</option>'
                       for k, v in {"default": "Use default", **TYPE_CHOICES}.items())
        kv = [("Length", f"{L:,.0f} ft"), ("Height", f"{b['height_ft']:.1f} ft"),
              ("Drains", f"{b['area_m2'] / ag.M2_PER_AC:.2f} ac"),
              ("Storage", f"{b['storage'] / ag.M3_PER_ACFT:.2f} ac-ft"),
              ("Needs", f"{b['V_req'] / ag.M3_PER_ACFT:.2f} ac-ft"),
              ("Fill / cut", f"{b['fill_m3'] * ag.M3_TO_CY:,.0f} / {b['cut_m3'] * ag.M3_TO_CY:,.0f} cy"),
              ("Est. cost", ag.usd(b["cost"]["total"]) if b.get("cost") else "–"),
              ("Tile run", f"{b['cost']['tile_ft']:,.0f} ft × {b['tile_in']} in" if b.get("cost") else "–"),
              ("Earthwork", ag.usd(b["cost"]["earthwork"]) if b.get("cost") else "–"),
              ("Top width", f"{b.get('top_ft', 0):g} ft"),
              ("Cutoff", f"{b.get('cutoff_ft', 0):,.0f} ft = {ag.usd(b['cost'].get('cutoff', 0))}"
               if b.get("cutoff_ft", 0) > 0 and b.get("cost") else "none")]
        if b.get("tile_fill_cy", 0) > 0.5:
            kv.append(("Tile cover fill", f"up to {b['tile_fill_ft']:.1f} ft, {b['tile_fill_cy']:,.0f} cy"))
        h = [f'<div class="pop"><h6>{b["id"]} · {ag.WASCOB_TYPES[b["type"]]["label"]}</h6>',
             f'<div class="sub">{"ridge length set by you" if setlen else "ridge length from the design storage"}</div>',
             '<div class="kv">' + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in kv) + "</div>",
             '<div class="row2"><span class="lbl">Length</span>'
             + "".join(f'<button onclick="{act("len", d)}">{"+" if d > 0 else "−"}{abs(d)} ft</button>'
                       for d in (-50, -10, 10, 50))
             + f'<button class="{"" if setlen else "on"}" onclick="{act("autolen")}" '
               f'title="Back to the length the design storage needs">Auto</button></div>',
             f'<div class="row2"><span class="lbl">Type</span><select onchange="{act("type", "this.value")}">'
             f'{opts}</select></div>',
             f'<div class="row2"><span class="lbl">Flow</span><button onclick="{act("up")}">Upstream</button>'
             f'<button onclick="{act("down")}">Downstream</button></div>',
             (f'<div class="row2"><span class="lbl">Branches</span><span class="sub" style="margin:0">ridge crosses '
              f'{b["branches"]} branches</span><button onclick="{act("split")}" title="Replace it with one smaller '
              f'basin on each branch, upstream where they are apart, and compare the cost">Split</button></div>'
              if b.get("branches", 0) >= 2 else ""),
             '<div class="sub">Move it: drag its dashed outline on the map.</div>',
             f'<div class="row2"><button class="danger" onclick="{act("delete")}" style="margin-left:auto">'
             f'Delete basin</button></div>']
        h += [f'<div class="flag">{f}</div>' for f in flags[:3]] or ['<div class="ok">All checks pass</div>']
        h.append("</div>")
        return "".join(h)

    @reactive.effect
    def _popup():
        if not map_ready():
            return
        bid = pop_for.get()
        m = MS["map"]
        b = dmap().get(bid) if bid else None
        old = MS.get("popup")
        if b is None:
            if old is not None:
                m.remove(old)
                MS["popup"] = None
            return
        F = FIELD.get()
        _, (x1, y1) = centerline(b)
        lon, lat = F["to_ll"].transform(x1, y1)
        html = popup_html(b)
        if old is not None and MS.get("popup_id") == bid:
            old.child.value = html                    # same basin redesigned: refresh in place
            old.location = (lat, lon)
            return
        if old is not None:
            m.remove(old)
        pp = Popup(location=(lat, lon), child=ipw.HTML(value=html), close_button=True, auto_close=False,
                   close_on_escape_key=True, auto_pan=True, max_width=340, min_width=270)
        m.add(pp)
        MS["popup"], MS["popup_id"] = pp, bid

    @reactive.effect
    @reactive.event(input.pop)
    def _pop_action():
        a = input.pop() or {}
        bid = pop_for.get() or selected.get()
        pl = placements.get()
        p = next((q for q in pl if q["id"] == bid), None)
        if p is None:
            return
        kind = a.get("a")
        if kind == "delete":
            set_placements([q for q in pl if q["id"] != bid])
            pop_for.set(None)
        elif kind == "len":
            cur = dmap().get(bid, {}).get("length_ft", 100)
            new = max(20.0, cur + float(a.get("v", 0)))
            set_placements([dict(q, length_ft=new) if q["id"] == bid else q for q in pl])
        elif kind == "autolen":
            set_placements([{k: v for k, v in q.items() if k != "length_ft"} if q["id"] == bid else q for q in pl])
        elif kind == "type":
            set_placements([dict(q, type=a.get("v", "default")) if q["id"] == bid else q for q in pl])
            ui.update_select("sel_type", selected=a.get("v", "default"))
        elif kind in ("up", "down"):
            move(kind == "up")
        elif kind == "split":
            split_basin(bid)


    @reactive.effect
    @reactive.event(input.del_sel)
    def _del():
        set_placements([p for p in placements.get() if p["id"] != selected.get()])
        pop_for.set(None)

    @reactive.effect
    @reactive.event(input.clear)
    def _clear():
        set_placements([])
        pop_for.set(None)
        _design_cache.clear()

    def move(up):
        F = FIELD.get()
        if F is None:
            return
        T = F["T"]
        n = max(1, int(round((input.move_ft() or 10) / FT / T["cell"])))
        pl = placements.get()
        new = []
        for p in pl:
            if p["id"] == selected.get():
                c = ag.chain(T, p["cell"], n, up)[-1]
                if T["acc"][c] < 0.05 * ag.M2_PER_AC:
                    ui.notification_show("That's the top of the flow path.", type="warning")
                    c = p["cell"]
                p = dict(p, cell=int(c))
            new.append(p)
        set_placements(new)

    @reactive.effect
    @reactive.event(input.up)
    def _up():
        move(True)

    @reactive.effect
    @reactive.event(input.dn)
    def _dn():
        move(False)

    @reactive.effect
    @reactive.event(input.auto)
    def _auto():
        F = FIELD.get()
        if F is None:
            return
        apply_params(params())
        pl = []
        for s in F["systems"]:
            ag.WASCOB_TYPE = input.default_type()
            B, _ = ag.wascob_series(F["T"], s, F["depths"][1440])
            pl += [{"id": new_id(), "cell": int(b["cell"]), "type": "default"} for b in B]
        if not pl:
            ui.notification_show("No WASCOB sites found automatically: place them by clicking.", type="warning")
        set_placements(pl)
        selected.set(pl[0]["id"] if pl else None)

    # ---- map view ----
    def fit(geom=None):
        F, m = FIELD.get(), MS.get("map")
        if F is not None and m is not None:
            m.fit_bounds(ll_bounds(F, geom if geom is not None else F["field"]))

    @reactive.effect
    @reactive.event(input.unzoom)
    def _unzoom():
        fit()

    def pal():
        try:
            return DARK if input.theme() == "dark" else LIGHT
        except Exception:
            return LIGHT

    # ---- outputs ----
    @render_widget
    def map():
        field_key.get()
        with reactive.isolate():
            F = FIELD.get()
        if F is None:
            return Map(center=(39.8, -89.6), zoom=6, layout={"height": "680px"})
        sat = basemaps.Esri.WorldImagery
        m = Map(basemap=TileLayer(url=sat.build_url(), attribution=sat.attribution, name="Satellite", base=True,
                                  max_native_zoom=19, max_zoom=22),
                center=(F["lat"], F["lon"]), zoom=17, max_zoom=22, zoom_snap=0.25, zoom_delta=0.5,
                scroll_wheel_zoom=True, double_click_zoom=False, panes=PANES, layout={"height": "680px"})
        if F.get("ref_url"):
            m.add(ImageOverlay(url=F["ref_url"], bounds=F["photo_bounds"], name="USGS lidar relief (reference only)"))
        m.add(ImageOverlay(url=F["photo_url"], bounds=F["photo_bounds"], name="Drone photo + relief (used for design)"))
        groups = {}
        for k, name in (("paths", "Flow paths"), ("passes", "Planter passes"), ("waterway", "Grassed waterway"),
                        ("basins", "WASCOBs"), ("edge", "Field edge")):
            groups[k] = LayerGroup(name=name)
            m.add(groups[k])
        m.add(LayersControl(position="topright", collapsed=True))
        m.add(ScaleControl(position="bottomleft", imperial=True, metric=False))
        m.on_interaction(on_map)
        m.observe(lambda ch: zoom_rv.set(ch["new"]), "zoom")
        m.fit_bounds(ll_bounds(F, F["field"]))
        MS.clear()
        MS.update(map=m, groups=groups, draw=None)
        with reactive.isolate():
            map_gen.set(map_gen.get() + 1)
        return m

    ORDER = ("paths", "passes", "waterway", "basins", "edge")

    def put(key, layers):
        """Replace a layer group and re-add the groups drawn above it (Leaflet stacks by add order)."""
        G = MS["groups"]
        G[key].layers = layers
        for k in ORDER[ORDER.index(key) + 1:]:
            keep = list(G[k].layers)
            if keep:
                G[k].layers = []
                G[k].layers = keep

    def map_ready():
        map_gen.get()
        return map.widget is not None and FIELD.get() is not None and "groups" in MS

    # flow paths that can take a basin, the main flow systems and their outlets
    @reactive.effect
    def _layer_paths():
        if not map_ready():
            return
        F = FIELD.get()
        T = F["T"]
        layers = []
        lines, pins = [], []
        for sy in F["systems"]:
            for k, seg in enumerate(sy["segs"]):
                x, y = ag.smooth_line(T, seg)
                if len(x) > 1:
                    lines.append(feat(to_ll(F, LineString(zip(x, y))), main=k == 0))
            ex, ey = ag.cell_xy(T, sy["exit"])
            lon, lat = F["to_ll"].transform(float(ex), float(ey))
            pins.append(Marker(location=(lat, lon), draggable=False, pane="pz_edge", title=f"Outlet {sy['id']}",
                               icon=DivIcon(html=f'<div class="sys-pin">{sy["id"]}</div>', icon_size=[20, 20],
                                            icon_anchor=[10, 10])))
        if lines:
            layers.append(GeoJSON(data=fc(lines), name="Main flow paths",
                                  style={"color": "#257de0", "weight": 3, "opacity": 0.95}))
        put("paths", layers + pins)

    # planter passes (they move with the planter width, bearing and field edge)
    @reactive.effect
    def _layer_passes():
        if not map_ready():
            return
        designs()
        F = FIELD.get()
        P, field = F["T"].get("passes"), F["field"]
        feats = []
        if P and input.show_passes():
            W = P["width"]
            big = (P["tmax"] - P["tmin"]) + 400
            for k in range(P["n_passes"] + 1):
                o = k * W
                a = (P["x0"] + o * P["normal"][0] + (P["tmin"] - 200) * P["dir"][0],
                     P["y0"] + o * P["normal"][1] + (P["tmin"] - 200) * P["dir"][1])
                g = LineString([a, (a[0] + big * P["dir"][0], a[1] + big * P["dir"][1])]).intersection(field)
                if not g.is_empty and g.length > 0:
                    feats.append(feat(to_ll(F, g), first=k == 0))
        layers = []
        if feats:
            layers.append(GeoJSON(data=fc([f for f in feats if not f["properties"]["first"]]),
                                  name="Passes", style={"color": "#ffffff", "weight": 1, "opacity": 0.85}))
            layers.append(GeoJSON(data=fc([f for f in feats if f["properties"]["first"]]),
                                  name="First pass", style={"color": "#191919", "weight": 2.2, "opacity": 0.9}))
        put("passes", layers)

    # the grassed waterway from the waterway tab: its top width, centerline, and reaches to review in red
    @reactive.effect
    def _layer_waterway():
        if not map_ready():
            return
        F = FIELD.get()
        s_ = ww() if input.ww_on_map() else None
        layers = []
        if s_ is not None and s_["W"]["reaches"]:
            W = s_["W"]
            band, cl, bad = [], [], []
            flagged = [r for r in W["reaches"] if r["flag"]]
            for L in W["lines"]:
                xy = np.asarray(L["line"].coords, float)
                if len(xy) < 2:
                    continue
                st = np.asarray(L["st"], float)
                tw = np.asarray(L["T"], float)
                if len(st) != len(xy):               # widths are along the stations: put them on the vertices
                    sv = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
                    tw = np.interp(sv, st, tw)
                    st = sv
                d = np.gradient(xy, axis=0)
                d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
                nrm = np.c_[d[:, 1], -d[:, 0]] * (tw / 2)[:, None]
                poly = Polygon(np.r_[xy + nrm, (xy - nrm)[::-1]]).buffer(0)
                if not poly.is_empty:
                    band.append(feat(to_ll(F, poly)))
                cl.append(feat(to_ll(F, L["line"])))
                for r in flagged:
                    if r["seg"] == L["seg"]:
                        m = (st * FT >= r["sta0"]) & (st * FT <= r["sta1"] + 1e-6)
                        if m.sum() >= 2:
                            bad.append(feat(to_ll(F, LineString(xy[m]))))
            if band:
                layers.append(GeoJSON(data=fc(band), name="Waterway (top width)",
                                      style={"color": "#2f9e44", "weight": 1, "opacity": 0.9, "fillColor": "#69db7c",
                                             "fillOpacity": 0.4}))
            layers.append(GeoJSON(data=fc(cl), name="Waterway centerline",
                                  style={"color": "#1f3b2f", "weight": 2, "opacity": 0.95, "dashArray": "8 4"}))
            if bad:
                layers.append(GeoJSON(data=fc(bad), name="Waterway: review",
                                      style={"color": "#d62828", "weight": 4, "opacity": 0.95}))
        put("waterway", layers)

    # field edge (and the photo edge, dotted, once it has been changed)
    @reactive.effect
    def _layer_edge():
        if not map_ready():
            return
        F = FIELD.get()
        layers = [GeoJSON(data=fc([feat(to_ll(F, LineString(F["field"].exterior.coords)))]), name="Field edge",
                          style={"color": "#ffffff", "weight": 2.5, "opacity": 1})]
        if not F["field"].equals(F["field0"]):
            layers.append(GeoJSON(data=fc([feat(to_ll(F, LineString(F["field0"].exterior.coords)))]),
                                  name="Photo edge", style={"color": "#ffffff", "weight": 1.2, "dashArray": "4 4",
                                                            "opacity": 0.8}))
        put("edge", layers)

    # basins: borrow, full pool, berm, ridge centerlines and labels
    @reactive.effect
    def _layer_basins():
        if not map_ready():
            return
        F = FIELD.get()
        D = designs()
        sel = selected.get()
        borrow, pool, berm, cls, labels = [], [], [], [], []
        for b in D:
            r, c = b["rows"], b["cols"]
            for lst, m in ((borrow, b["borrow"]), (pool, b["pool"] & ~b["footprint"]), (berm, b["footprint"])):
                g = mask_geom(F, m, r.start, c.start)
                if g is not None:
                    lst.append(feat(g, id=b["id"]))
            (x0, y0), (x1, y1) = centerline(b)
            cls.append(feat(to_ll(F, LineString([(x0, y0), (x1, y1)])), id=b["id"], sel=b["id"] == sel))
            lon, lat = F["to_ll"].transform(x1, y1)
            mk = Marker(location=(lat, lon), draggable=False, pane="pz_edge", keyboard=False,
                        icon=DivIcon(html=f'<span class="b-label{" sel" if b["id"] == sel else ""}">{b["id"]}</span>',
                                     icon_size=[34, 16], icon_anchor=[-4, 8]))
            labels.append(mk)
        layers = []
        for data, name, st in ((borrow, "Borrow (cut)", {"stroke": False, "fillColor": "#f28c40", "fillOpacity": 0.45}),
                               (pool, "Water, full", {"stroke": False, "fillColor": "#1f73d9", "fillOpacity": 0.55}),
                               (berm, "Berm (fill)", {"stroke": False, "fillColor": "#99663a", "fillOpacity": 0.9})):
            if data:
                layers.append(GeoJSON(data=fc(data), name=name, style=st))
        net = D[0].get("net") if D else None
        if net and net.get("fill_cy", 0) > 0.5:          # fill ridge over tile that is short of cover
            g_ = mask_geom(F, net["mound"] > 0.01)
            if g_ is not None:
                layers.append(GeoJSON(data=fc([feat(g_)]), name="Tile cover fill",
                                      style={"stroke": False, "fillColor": "#c9a227", "fillOpacity": 0.85}))
        if net:
            tl = []
            for r_ in net["reaches"]:
                tl.append(feat(to_ll(F, LineString(r_["xy"])), size=r_["size_in"]))
            layers.append(GeoJSON(data=fc(tl), name="Outlet tile",
                                  style={"color": "#141414", "weight": 2.5, "opacity": 0.95, "dashArray": "6 4"}))
            for r_ in net["risers"]:
                lon, lat = F["to_ll"].transform(r_["x"], r_["y"])
                labels.append(Marker(location=(lat, lon), draggable=False, pane="pz_edge", keyboard=False,
                                     title=f"Riser {r_['id']}", icon=DivIcon(html='<div class="riser"></div>',
                                                                            icon_size=[12, 12], icon_anchor=[6, 6])))
            for r_ in net["reaches"]:
                if r_["len_m"] > 12:
                    xm, ym = (r_["xy"][0][0] + r_["xy"][1][0]) / 2, (r_["xy"][0][1] + r_["xy"][1][1]) / 2
                    lon, lat = F["to_ll"].transform(float(xm), float(ym))
                    labels.append(Marker(location=(lat, lon), draggable=False, pane="pz_edge", keyboard=False,
                                         icon=DivIcon(html=f'<span class="t-label">{r_["size_in"]}"</span>',
                                                      icon_size=[26, 14], icon_anchor=[-3, 7])))
            for o in net["outlets"]:
                ok_o = o["stable"] and o.get("drop_ft", 0) < 0.05
                lon, lat = F["to_ll"].transform(o["x"], o["y"])
                labels.append(Marker(location=(lat, lon), draggable=False, pane="pz_edge", keyboard=False,
                                     title="Tile outlet" + ("" if ok_o else ": check the outlet"),
                                     icon=DivIcon(html=f'<div class="t-out{"" if ok_o else " bad"}"></div>',
                                                  icon_size=[14, 14], icon_anchor=[7, 7])))
        if cls:
            layers.append(GeoJSON(data=fc([f for f in cls if not f["properties"]["sel"]]),
                                  name="Ridges", style={"color": "#191919", "weight": 2, "opacity": 0.95}))
            layers.append(GeoJSON(data=fc([f for f in cls if f["properties"]["sel"]]),
                                  name="Selected ridge", style={"color": "#f2a600", "weight": 5, "opacity": 1}))
        put("basins", layers + labels)

    # ---- field edge editor: draggable corner handles, click the line to add a corner ----
    def set_corners(pts, keep_hist=True):
        if len(pts) != len(corners.get()):
            sel_corner.set(None)
        if keep_hist:
            EH["hist"].append(list(corners.get()))
            EH["hist"] = EH["hist"][-50:]
        corners.set([(float(q[0]), float(q[1])) for q in pts])

    def mpp_now(F):
        m = MS.get("map")
        return 156543.03 * math.cos(math.radians(F["lat"])) / 2 ** ((m.zoom if m else 17) or 17)

    def edge_click(x, y):
        F = FIELD.get()
        pts = list(corners.get())
        tol = mpp_now(F)
        hit = None                                # the corner under the click (within ~10 px)
        for k, q in enumerate(pts):
            d = math.hypot(q[0] - x, q[1] - y)
            if d <= 10 * tol and (hit is None or d < math.hypot(pts[hit][0] - x, pts[hit][1] - y)):
                hit = k
        if redraw.get():
            if hit == 0 and len(pts) >= 3:
                redraw.set(False)
                hint.set("Outline closed. Press Apply edge, or keep editing its corners.")
            else:
                set_corners(pts + [(x, y)])
            return
        sk = sel_corner.get()
        if sk is not None and sk < len(pts):
            if hit == sk:
                sel_corner.set(None)
                hint.set("")
                return
            pts[sk] = (x, y)                      # move the picked corner here
            set_corners(pts)
            sel_corner.set(None)
            hint.set("")
            return
        if hit is not None:
            sel_corner.set(hit)
            hint.set("Corner picked: click where it should go (or press Remove corner).")
            return
        if len(pts) < 3:
            set_corners(pts + [(x, y)])
            return
        best, bd = None, None                    # add a corner on the nearest side of the outline
        for k in range(len(pts)):
            d = LineString([pts[k], pts[(k + 1) % len(pts)]]).distance(Point(x, y))
            if bd is None or d < bd:
                best, bd = k, d
        if bd is not None and bd <= 12 * tol:
            set_corners(pts[:best + 1] + [(x, y)] + pts[best + 1:])
            hint.set("Corner added.")
        else:
            hint.set("Click a corner to pick it, or click on the pink line to add a corner there.")

    @reactive.effect
    def _layer_move():
        """Dashed outline of the selected basin's ridge with a centre handle: drag it to move the basin."""
        if not map_ready():
            return
        F = FIELD.get()
        G = MS["groups"]
        if "move" not in G:
            G["move"] = LayerGroup(name="Move handle")
            MS["map"].add(G["move"])
        zoom_rv.get()
        b = dmap().get(selected.get()) if selected.get() else None
        if b is None or edge_on.get():
            G["move"].layers = []
            return
        mpp = mpp_now(F)
        v = np.asarray(b["v"], float)
        e0, e1 = b["tL"] * v / mpp, b["tR"] * v / mpp            # ends, screen pixels from the centre (y up)
        hw = int(max(abs(e0[0]), abs(e1[0]), 14)) + 8
        hh = int(max(abs(e0[1]), abs(e1[1]), 14)) + 8
        X = lambda q: hw + q[0]
        Y = lambda q: hh - q[1]
        svg = (f'<svg width="{2 * hw}" height="{2 * hh}">'
               f'<line class="rl" x1="{X(e0):.1f}" y1="{Y(e0):.1f}" x2="{X(e1):.1f}" y2="{Y(e1):.1f}" '
               f'stroke="#ffffff" stroke-width="12" stroke-opacity="0.01"/>'
               f'<line x1="{X(e0):.1f}" y1="{Y(e0):.1f}" x2="{X(e1):.1f}" y2="{Y(e1):.1f}" stroke="#ffd166" '
               f'stroke-width="3" stroke-dasharray="7 5" style="pointer-events:none"/>'
               f'<g class="hd" transform="translate({hw},{hh})"><circle r="11" fill="#ffd166" stroke="#5b4300" '
               f'stroke-width="1.5"/><path d="M0,-8 L3,-4 L1,-4 L1,-1 L4,-1 L4,-3 L8,0 L4,3 L4,1 L1,1 L1,4 L3,4 '
               f'L0,8 L-3,4 L-1,4 L-1,1 L-4,1 L-4,3 L-8,0 L-4,-3 L-4,-1 L-1,-1 L-1,-4 L-3,-4 Z" '
               f'fill="#5b4300"/><title>Drag to move {b["id"]}</title></g></svg>')
        lon, lat = F["to_ll"].transform(b["x"], b["y"])
        G["move"].layers = [Marker(location=(lat, lon), draggable=False, keyboard=False, pane="pz_edge",
                                   icon=DivIcon(html=f'<div class="b-move" data-id="{b["id"]}">{svg}</div>',
                                                icon_size=[2 * hw, 2 * hh], icon_anchor=[hw, hh],
                                                class_name="b-move-icon"))]

    @reactive.effect
    @reactive.event(input.berm_click)
    def _berm_click():
        bid = (input.berm_click() or {}).get("id")
        if bid in dmap():
            select(bid)

    @reactive.effect
    @reactive.event(input.berm_drag)
    def _berm_drag():
        """A basin dropped somewhere: it goes onto the nearest flow path (concentrated flow) to the drop point."""
        F, d = FIELD.get(), input.berm_drag() or {}
        if F is None:
            return
        bid = d.get("id")
        b = dmap().get(bid)
        pl = placements.get()
        p = next((q for q in pl if q["id"] == bid), None)
        if b is None or p is None:
            return
        mpp = mpp_now(F)
        x, y = b["x"] + float(d.get("dx", 0)) * mpp, b["y"] - float(d.get("dy", 0)) * mpp
        c = stream_hit(F, x, y, max(15.0, 30 * mpp))
        if c is None:
            ui.notification_show("Drop it on or next to a blue flow path line: a WASCOB has to sit across "
                                 "concentrated flow.", type="warning", duration=5)
            zoom_rv.set((zoom_rv.get() or 0) + 1e-9)           # redraw the handle where it was
            return
        if c == p["cell"]:
            zoom_rv.set((zoom_rv.get() or 0) + 1e-9)
            return
        if any(q["cell"] == c for q in pl if q["id"] != bid):
            ui.notification_show("Another basin is already there.", type="warning")
            zoom_rv.set((zoom_rv.get() or 0) + 1e-9)
            return
        set_placements([dict(q, cell=int(c)) if q["id"] == bid else q for q in pl])

    @reactive.effect
    @reactive.event(input.edge_drag)
    def _edge_drag():
        F, d = FIELD.get(), input.edge_drag() or {}
        if F is None or not edge_on.get():
            return
        pts = list(corners.get())
        mpp = mpp_now(F)
        dx, dy = float(d.get("dx", 0)), float(d.get("dy", 0))
        clicked = math.hypot(dx, dy) < 4
        if d.get("kind") == "all":                    # the whole outline, shifted as dragged
            if not clicked and len(pts) >= 3:
                set_corners([(x + dx * mpp, y - dy * mpp) for x, y in pts])
                sel_corner.set(None)
                hint.set(f"Edge moved {math.hypot(dx, dy) * mpp * ag.M_TO_FT:.0f} ft. Press Apply edge to use it, "
                         "or Undo.")
            return
        k = int(d.get("k", -1))
        if not 0 <= k < len(pts):
            return
        if d.get("kind") == "mid":
            (xa, ya), (xb, yb) = pts[k], pts[(k + 1) % len(pts)]
            q = ((xa + xb) / 2 + (0 if clicked else dx * mpp), (ya + yb) / 2 - (0 if clicked else dy * mpp))
            set_corners(pts[:k + 1] + [q] + pts[k + 1:])
            hint.set("Corner added.")
            return
        if clicked:                                   # a click on a corner picks it (or closes a new outline)
            if redraw.get() and k == 0 and len(pts) >= 3:
                redraw.set(False)
                hint.set("Outline closed. Press Apply edge, or drag its corners.")
            elif sel_corner.get() == k:
                sel_corner.set(None)
                hint.set("")
            else:
                sel_corner.set(k)
                hint.set("Corner picked: press Remove corner to delete it, or click where it should go.")
            return
        pts[k] = (pts[k][0] + dx * mpp, pts[k][1] - dy * mpp)
        set_corners(pts)
        sel_corner.set(None)
        hint.set("")

    @reactive.effect
    def _layer_editor():
        if not map_ready():
            return
        F = FIELD.get()
        G = MS["groups"]
        if "editor" not in G:
            G["editor"] = LayerGroup(name="Edge editor")
            MS["map"].add(G["editor"])
        if not edge_on.get():
            G["editor"].layers = []
            return
        pts = corners.get()
        layers = []
        if len(pts) >= 2:
            ring = pts + [pts[0]] if len(pts) >= 3 else pts
            st = {"color": "#ff3fb4", "weight": 3, "opacity": 1}
            if redraw.get():
                st["dashArray"] = "6 4"
            layers.append(GeoJSON(data=fc([feat(to_ll(F, LineString(ring)))]), name="New edge", style=st))
        sk = sel_corner.get()
        if len(pts) >= 3 and not redraw.get():
            for k in range(len(pts)):
                (xa, ya), (xb, yb) = pts[k], pts[(k + 1) % len(pts)]
                lon, lat = F["to_ll"].transform((xa + xb) / 2, (ya + yb) / 2)
                layers.append(Marker(location=(lat, lon), draggable=False, keyboard=False, pane="pz_edge",
                                     icon=DivIcon(html=f'<div class="e-mid" data-k="{k}" '
                                                       f'title="Drag to add a corner here"></div>',
                                                  icon_size=[12, 12], icon_anchor=[6, 6])))
        if len(pts) >= 3 and not redraw.get():
            # move-all handle at the middle: dragging it carries a dashed copy of the whole outline
            zoom_rv.get()
            mpp = mpp_now(F)
            cxy = Polygon(pts).representative_point()
            rel = [((x - cxy.x) / mpp, (y - cxy.y) / mpp) for x, y in pts]
            hw = int(max(abs(q[0]) for q in rel)) + 16
            hh = int(max(abs(q[1]) for q in rel)) + 16
            ring = " ".join(f"{hw + q[0]:.1f},{hh - q[1]:.1f}" for q in rel)
            svg = (f'<svg width="{2 * hw}" height="{2 * hh}"><polygon class="ol" points="{ring}" fill="none" '
                   f'stroke="#ff3fb4" stroke-width="2" stroke-dasharray="6 4" stroke-opacity="0" '
                   f'style="pointer-events:none"/>'
                   f'<g class="hd" transform="translate({hw},{hh})"><circle r="13" fill="#ff3fb4" stroke="#fff" '
                   f'stroke-width="2"/><path d="M0,-9 L3.5,-4.5 L1.2,-4.5 L1.2,-1.2 L4.5,-1.2 L4.5,-3.5 L9,0 '
                   f'L4.5,3.5 L4.5,1.2 L1.2,1.2 L1.2,4.5 L3.5,4.5 L0,9 L-3.5,4.5 L-1.2,4.5 L-1.2,1.2 L-4.5,1.2 '
                   f'L-4.5,3.5 L-9,0 L-4.5,-3.5 L-4.5,-1.2 L-1.2,-1.2 L-1.2,-4.5 L-3.5,-4.5 Z" fill="#fff"/>'
                   f'<title>Drag to move the whole field edge</title></g></svg>')
            lon, lat = F["to_ll"].transform(cxy.x, cxy.y)
            layers.append(Marker(location=(lat, lon), draggable=False, keyboard=False, pane="pz_edge",
                                 icon=DivIcon(html=f'<div class="e-all">{svg}</div>', icon_size=[2 * hw, 2 * hh],
                                              icon_anchor=[hw, hh], class_name="e-all-icon")))
        for k, (x, y) in enumerate(pts):
            lon, lat = F["to_ll"].transform(x, y)
            big = k == sk
            layers.append(Marker(location=(lat, lon), draggable=False, keyboard=False, pane="pz_edge",
                                 icon=DivIcon(html=f'<div class="e-pin{" sel" if big else ""}'
                                                   f'{" first" if redraw.get() and k == 0 else ""}" data-k="{k}" '
                                                   f'title="Drag to move; click to pick"></div>',
                                              icon_size=[20, 20] if big else [14, 14],
                                              icon_anchor=[10, 10] if big else [7, 7])))
        G["editor"].layers = layers

    @reactive.effect
    @reactive.event(input.edge_mode)
    def _edge_mode():
        F = FIELD.get()
        if F is None:
            return
        if edge_on.get():
            edge_on.set(False)
            corners.set([])
            redraw.set(False)
            return
        outline = F["field"].simplify(EDGE_SIMPLIFY_M, preserve_topology=True)
        EH["hist"] = []
        corners.set([tuple(q) for q in list(outline.exterior.coords)[:-1]])
        redraw.set(False)
        sel_corner.set(None)
        pop_for.set(None)
        edge_on.set(True)
        hint.set("")
        fit(F["field0"].union(F["field"]).buffer(0.25 * math.sqrt(F["field"].area)))

    @render.ui
    def edge_bar():
        if not edge_on.get():
            return ui.div()
        return ui.div(ui.span(icon_svg("draw-polygon"), " Editing the field edge", style="font-weight:600"),
                      ui.output_text("edge_count", inline=True),
                      ui.div(class_="spacer"),
                      ibtn("edge_undo", "Undo", "rotate-left"),
                      ibtn("edge_del", "Remove corner", "eraser"),
                      ui.tooltip(ibtn("edge_redraw", "Redraw", "pen"), "Clear the outline and click new corners"),
                      ibtn("edge_cancel", "Cancel", "xmark"),
                      ibtn("edge_finish", "Apply edge", "check", cls="btn-primary"),
                      class_="toolbar edge-bar mt-2")

    @reactive.effect
    @reactive.event(input.edge_redraw)
    def _edge_redraw():
        set_corners([])
        sel_corner.set(None)
        redraw.set(True)
        hint.set("")

    @reactive.effect
    @reactive.event(input.edge_del)
    def _edge_del():
        sk, pts = sel_corner.get(), list(corners.get())
        if sk is None or sk >= len(pts):
            hint.set("Click a corner first to pick it, then press Remove corner.")
            return
        if len(pts) <= 3:
            hint.set("An outline needs at least 3 corners.")
            return
        set_corners(pts[:sk] + pts[sk + 1:])
        sel_corner.set(None)
        hint.set("Corner removed.")

    @render_widget
    def basin3d():
        return basin3d_widget()

    def basin3d_widget():
        import plotly.graph_objects as go
        F = FIELD.get()
        D = designs()
        b = dmap().get(selected.get()) if selected.get() else None
        show_all = input.v3_all() or b is None
        if b is None and D:
            b = D[0]
        dark = input.theme() == "dark"
        if F is None or not D or b is None:
            fig = go.Figure()
            fig.add_annotation(text="Place or select a basin", showarrow=False, font=dict(size=14))
            fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=0, r=0, t=0, b=0),
                              paper_bgcolor="#1d2127" if dark else "#ffffff", plot_bgcolor="rgba(0,0,0,0)")
            return go.FigureWidget(fig)
        return go.FigureWidget(basin_3d_fig(F, D, b, show_all=show_all, ve=float(input.v3_ve() or 3),
                                            view=input.v3_view() or "proposed", dark=dark,
                                            layers=input.v3_layers() or []))

    @render.plot(alt="Sections through the selected basin")
    def sections():
        F = FIELD.get()
        b = dmap().get(selected.get()) if F else None
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 5.2))
        fig.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.1, hspace=0.45)
        if b is None:
            for a in (a1, a2):
                a.set_axis_off()
            a1.text(0.5, 0.5, "Place or select a basin", ha="center", transform=a1.transAxes)
            return style_fig(fig, pal())
        T = F["T"]
        zf = ag.fill_nearest(T["z"])
        zd = zf + to_full(T, b, b["dz"].astype(np.float64))
        # along the flow
        dd = np.linspace(-90, 45, 450)
        xs, ys = b["x"] + dd * b["u"][0], b["y"] + dd * b["u"][1]
        ex, de = ag.sample(T, zf, xs, ys) * FT, ag.sample(T, zd, xs, ys) * FT
        X = dd * FT
        wl = b["WL"] * FT
        wet = (de < wl) & (dd < 0)
        # solid colors, no see-through overlap (that blends into purple): cut under the water is hatched
        a1.fill_between(X, de, wl, where=wet, color=ag.WATER_LIGHT, lw=0, zorder=1, label="Water, full")
        a1.fill_between(X, ex, de, where=de > ex, color=BERM, lw=0, zorder=2, label="Fill")
        a1.fill_between(X, de, ex, where=(de < ex) & ~wet, color=BORROW, lw=0, zorder=2, label="Cut")
        a1.fill_between(X, de, ex, where=(de < ex) & wet, facecolor="none", edgecolor=BORROW, hatch="////", lw=0,
                        zorder=2, label="Cut under water")
        a1.plot(X, ex, color="#191919", lw=1, ls="--", zorder=3, label="Existing")
        a1.plot(X, de, color="#191919", lw=1.3, zorder=3, label="Proposed")
        if b.get("net"):
            ag.draw_tile_section(a1, T, b, xs, ys, X, color=pal()["fg"])
        a1.set_title(f"{b['id']}: along the flow (flow ->), 0 = ridge centerline", fontsize=9)
        a1.set_ylabel("Elev ft", fontsize=8)
        a1.legend(fontsize=6.5, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        # along the ridge
        tt = np.linspace(b["tL"] - 15, b["tR"] + 15, 450)
        xs, ys = b["x"] + tt * b["v"][0], b["y"] + tt * b["v"][1]
        ex, de = ag.sample(T, zf, xs, ys) * FT, ag.sample(T, zd, xs, ys) * FT
        X = tt * FT
        a2.fill_between(X, ex, de, where=de > ex, color=BERM, lw=0)
        a2.plot(X, ex, color="#191919", lw=1, ls="--")
        a2.plot(X, de, color="#191919", lw=1.3)
        a2.axhline(wl, color=WATER, lw=1, ls=":")
        if b.get("net"):                          # where the tile crosses under the ridge
            dd2, iv2 = ag.tile_on_line(T, b["net"], b["x"], b["y"], b["v"], b["tL"] - 15, b["tR"] + 15, lateral_m=1.5)
            if len(dd2):
                a2.plot(dd2 * FT, iv2 * FT, "o", ms=5, mfc="none", mec=pal()["fg"], mew=1.4)
                a2.text(dd2.mean() * FT, iv2.min() * FT, f"  {b['tile_in']} in tile", fontsize=7, va="top",
                        color=pal()["fg"])
        a2.text(X[0], wl, " water full", color=WATER, fontsize=7, va="bottom")
        a2.set_title("along the ridge top (looking downstream)", fontsize=9)
        a2.set_xlabel("ft", fontsize=8)
        a2.set_ylabel("Elev ft", fontsize=8)
        for a in (a1, a2):
            a.tick_params(labelsize=7)
        return style_fig(fig, pal())

    @render.ui
    def sel_info():
        b = dmap().get(selected.get())
        if b is None:
            return ui.div(icon_svg("arrow-pointer"), " Place a basin on the map, or pick one with Select.",
                          class_="empty")
        t = ag.WASCOB_TYPES[b["type"]]
        flags = list(b["flags"]) + ([f"overlaps {', '.join(b['overlaps'])}"] if b.get("overlaps") else [])
        why = b.get("type_why", "")

        def stat(k, v):
            return ui.div(ui.div(k, class_="k"), ui.div(v, class_="v"), class_="stat")

        full = b["storage"] >= 0.995 * b["V_req"]
        return ui.div(
            ui.div(ui.tags.b(f"{b['id']} · {t['label']}"),
                   ui.span(f"  {t['front']:g}:1 front / {t['back']:g}:1 back · {t['top_ft']:g} ft top",
                           class_="hint"), class_="mb-1"),
            ui.div(why, class_="hint mb-2") if why and why not in ("fits", "default type") else None,
            ui.div(
                stat("Drains", f"{b['area_m2'] / ag.M2_PER_AC:.2f} ac"),
                stat("Storage", f"{b['storage'] / ag.M3_PER_ACFT:.2f} ac-ft" + ("" if full else " !")),
                stat("Needs", f"{b['V_req'] / ag.M3_PER_ACFT:.2f} ac-ft"),
                stat("Height", f"{b['height_ft']:.1f} ft"),
                stat("Length", f"{b['length_ft']:.0f} ft"),
                stat("Base", f"{b['base_ft']:.0f} ft"),
                stat("Top width", f"{b.get('top_ft', 0):g} ft"),
                stat("Cutoff", f"{b.get('cutoff_ft', 0):,.0f} ft" if b.get("cutoff_ft", 0) > 0 else "none"),
                stat("Fill", f"{b['fill_m3'] * ag.M3_TO_CY:,.0f} cy"),
                stat("Cut", f"{b['cut_m3'] * ag.M3_TO_CY:,.0f} cy"),
                stat("Top elev", f"{b['top_c'] * FT:.1f} ft"),
                stat("Orifice", f"{b['orifice_in']:g} in"),
                stat("Tile", f"{b['tile_in']} in"),
                stat("Grassed", f"{b['grass_ac']:.2f} ac"),
                stat("Tile run", f"{b['cost']['tile_ft']:,.0f} ft") if b.get("cost") else None,
                stat("Est. cost", ag.usd(b["cost"]["total"])) if b.get("cost") else None,
                class_="stat-grid"),
            ui.div(ui.span("Planter: ", class_="hint"), b["pass_pos"][0] or "passes off", class_="mt-2")
            if b["pass_pos"][0] else None,
            ui.div(ui.span("Drains to: ", class_="hint"), b["down"] or "field outlet", class_="mt-1"),
            ui.div(*([ui.span(f, class_="badge-check") for f in flags] or
                     [ui.span(icon_svg("check"), " All checks OK", class_="badge-check badge-ok")]), class_="mt-2"),
        )

    @render.ui
    def table():
        D = designs()
        if not D:
            return ui.div(ui.tags.b("No basins yet."), ui.tags.ol(
                ui.tags.li("Press Auto-place for a starting layout, or click a light-blue flow line (Add)."),
                ui.tags.li("Change ridge types and settings on the left; every basin redesigns."),
                ui.tags.li("Export quantities and LandXML for machine control.")), class_="empty")
        df = basin_rows(D)
        head = ui.tags.tr(*[ui.tags.th(c) for c in df.columns])
        rows = []
        for r in df.to_dict("records"):
            cells = []
            for c, v in r.items():
                if c == "Checks":
                    v = ui.span(icon_svg("check"), " OK", class_="badge-check badge-ok") if v == "OK" else \
                        ui.div(*[ui.span(x, class_="badge-check") for x in v.split("; ")])
                elif c == "Why this type":
                    v = ui.span(v, class_="hint")
                elif c == "Basin":
                    v = ui.tags.b(v)
                cells.append(ui.tags.td(v))
            rows.append(ui.tags.tr(*cells, class_="sel-row" if r["Basin"] == selected.get() else None))
        return ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*rows), class_="table table-sm table-hover mb-0")

    @render.download(filename=lambda: f"wascob_report_{time.strftime('%Y%m%d_%H%M')}.pdf")
    def dl_pdf():
        F = FIELD.get()
        D = designs()
        W_ = ww()
        if F is None or (not D and (W_ is None or not W_["W"]["reaches"])):
            ui.notification_show("Place some basins or design a waterway first.", type="warning")
            return
        path = os.path.join(F["out_dir"], "wascob_app_report.pdf")
        with ui.Progress() as pg:
            pg.set(0.3, message="Drawing the report pages...")
            write_report(F, D, params(), cost_params(), path, field_name=input.prefix() or "", ww=W_,
                         ww_params=ww_params())
        with open(path, "rb") as fh:
            yield fh.read()

    @render.download(filename=lambda: f"wascob_design_{time.strftime('%Y%m%d_%H%M')}.csv")
    def dl_csv2():
        yield basin_rows(designs()).to_csv(index=False)

    # ---- summary tiles, hints, hover ----
    def tot():
        D = designs()
        f = sum(b["fill_m3"] for b in D) * ag.M3_TO_CY
        c = sum(b["cut_m3"] for b in D) * ag.M3_TO_CY
        imp = sum(b["import_m3"] for b in D) * ag.M3_TO_CY
        return D, f, c, imp

    @render.text
    def vb_n():
        return f"{len(designs())}"

    @render.text
    def vb_n_sub():
        D = designs()
        if not D:
            return "none placed"
        return ", ".join(f"{sum(1 for b in D if b['type'] == k)} {ag.WASCOB_TYPES[k]['label'].split()[0].lower()}"
                         for k in ag.WASCOB_TYPES if any(b["type"] == k for b in D))

    @render.text
    def vb_len():
        return f"{sum(b['length_ft'] for b in designs()):,.0f} ft"

    @render.text
    def vb_fc():
        _, f, c, _ = tot()
        return f"{f:,.0f} / {c:,.0f}"

    @render.text
    def vb_bal():
        D, f, c, imp = tot()
        return "—" if not D else ("Balanced" if imp <= 1 else f"{imp:,.0f} cy short")

    @render.text
    def vb_bal_sub():
        D, f, c, imp = tot()
        return "no haul-in" if D and imp <= 1 else ("needs import" if D else "")

    @render.text
    def vb_cost():
        D = designs()
        return ag.usd(sum(b["cost"]["total"] for b in D) + cost_params()["mob"]) if D else "$0"

    @render.text
    def vb_cost_sub():
        D = designs()
        return f"incl. {ag.usd(cost_params()['mob'])} mobilization" if D else "installed"

    @render.text
    def vb_chk():
        return f"{sum(1 for b in designs() if b['flags'] or b.get('overlaps'))}"

    @render.text
    def mode_hint():
        if hint.get():
            return hint.get()
        if edge_on.get():
            return HINT_REDRAW if redraw.get() else HINT_EDGE
        return HINT_NORMAL

    @render.text
    def edge_count():
        pts = corners.get()
        if len(pts) < 3:
            return f" · {len(pts)} corner{'s' if len(pts) != 1 else ''}: click the field corners in order"
        g = Polygon(pts)
        a = (g if g.is_valid else g.buffer(0)).area / ag.M2_PER_AC
        return f" · {len(pts)} corners · {a:.2f} ac" + ("" if g.is_valid else " (outline crosses itself)")

    @render.ui
    def field_badge():
        F = FIELD.get()
        if F is None:
            return ui.span()
        P = F["T"].get("passes")
        txt = f"{os.path.basename(F['out_dir']).replace('-field', '')} · {F['field'].area / ag.M2_PER_AC:.1f} ac"
        if P:
            txt += f" · passes {P['bearing']:.0f}°"
        return ui.span(txt, class_="badge rounded-pill field-badge")

    @render.text
    def hover_info():
        F, hv = FIELD.get(), hover.get()
        if F is None or not hv:
            return " "
        hv = {"x": hv[0], "y": hv[1]}
        T = F["T"]
        h, w = T["shape"]
        i, j = int((T["y1"] - hv["y"]) / T["cell"]), int((hv["x"] - T["x0"]) / T["cell"])
        if not (0 <= i < h and 0 <= j < w) or not np.isfinite(T["z"][i, j]):
            return " "
        k = i * w + j
        s = (f"Elev {T['z'][i, j] * FT:,.1f} ft · slope {T['slope_pct'][i, j]:.1f}% · "
             f"drains {T['acc'][k] / ag.M2_PER_AC:,.2f} ac")
        if not F["field"].contains(Point(hv["x"], hv["y"])):
            s += " · outside the field"
        return s

    @render.download(filename=lambda: f"wascob_design_{time.strftime('%Y%m%d_%H%M')}.csv")
    def dl_csv():
        yield basin_rows(designs()).to_csv(index=False)

    @render.download(filename=lambda: f"wascob_ridges_{time.strftime('%Y%m%d_%H%M')}.geojson")
    def dl_geojson():
        F = FIELD.get()
        tf = Transformer.from_crs(F["crs"], "EPSG:4326", always_xy=True).transform
        feats = []
        rows = basin_rows(designs()).to_dict("records")
        for b, r in zip(designs(), rows):
            (x0, y0), (x1, y1) = centerline(b)
            feats.append({"type": "Feature", "properties": r,
                          "geometry": {"type": "LineString", "coordinates": [list(tf(x0, y0)), list(tf(x1, y1))]}})
        net = designs()[0].get("net") if designs() else None
        if net:
            for r_ in net["reaches"]:
                (xa, ya), (xb, yb) = r_["xy"]
                feats.append({"type": "Feature", "properties": {
                    "item": "tile", "size_in": r_["size_in"], "length_ft": round(r_["len_ft"]),
                    "grade_pct": round(r_["grade_min"] * 100, 2), "invert_start_ft": round(r_["inv0"] * FT, 2),
                    "invert_end_ft": round(r_["inv1"] * FT, 2), "carries": " + ".join(r_["basins"])},
                    "geometry": {"type": "LineString", "coordinates": [list(tf(xa, ya)), list(tf(xb, yb))]}})
            for r_ in net["risers"]:
                feats.append({"type": "Feature", "properties": {"item": "riser", "basin": r_["id"],
                                                                "invert_ft": round(r_["inv"] * FT, 2),
                                                                "top_ft": round(r_["top"] * FT, 2)},
                              "geometry": {"type": "Point", "coordinates": list(tf(r_["x"], r_["y"]))}})
        yield json.dumps({"type": "FeatureCollection", "features": feats})

    @render.download(filename=lambda: f"wascob_tile_{time.strftime('%Y%m%d_%H%M')}.csv")
    def dl_tile():
        D = designs()
        if not D or not D[0].get("net"):
            yield "no basins\n"
            return
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        ag.write_tile_csv(tmp, [("layout", D[0]["net"])], FIELD.get()["T"])
        with open(tmp) as fh:
            yield fh.read()
        os.remove(tmp)

    @reactive.effect
    @reactive.event(input.export)
    def _export():
        F, D = FIELD.get(), designs()
        if F is None or not D:
            export_msg.set("Nothing to export yet.")
            return
        T = F["T"]
        comb = combined_dz(T, D)
        zf = ag.fill_nearest(T["z"])
        os.makedirs(F["out_dir"], exist_ok=True)
        tif = os.path.join(F["out_dir"], "app_wascob_cut_fill.tif")
        ag.write_geotiff(tif, np.where(T["field"] | (comb != 0), comb, np.nan), T["tr"], F["crs"])
        ag.write_geotiff(os.path.join(F["out_dir"], "app_wascob_surface.tif"), np.where(np.isfinite(T["z"]),
                         zf + comb, np.nan), T["tr"], F["crs"])
        ii, jj = np.nonzero(comb != 0)
        pd_ = int(15 / T["cell"])
        rows = slice(max(0, ii.min() - pd_), ii.max() + pd_ + 1)
        cols = slice(max(0, jj.min() - pd_), jj.max() + pd_ + 1)
        pts, tris = ag.grid_tin(zf + comb, T["x0"], T["y1"], T["cell"], rows, cols)
        xml = os.path.join(F["out_dir"], "app_wascob_design.xml")
        ag.write_landxml(xml, "WASCOB design (app)", pts, tris, CRS.from_user_input(F["crs"]).to_epsg())
        export_msg.set(f"Wrote app_wascob_design.xml, app_wascob_surface.tif and app_wascob_cut_fill.tif in "
                       f"{F['out_dir']}")

    @render.text
    def export_note():
        return export_msg.get()

    # ---- field edge ----
    def new_edge(poly, msg):
        F = FIELD.get()
        try:
            G, note = set_field_edge(F, poly)
        except Exception as e:                                      # noqa: BLE001
            ui.notification_show(f"Couldn't use that edge: {e}", type="error", duration=10)
            return
        _design_cache.clear()
        FIELD.set(G)
        save_edge(G)
        edge_on.set(False)
        corners.set([])
        redraw.set(False)
        ui.notification_show(f"{msg}: {G['field'].area / ag.M2_PER_AC:.2f} ac. {note}", duration=8,
                             type="warning" if note else "message")

    @reactive.effect
    @reactive.event(input.edge_finish)
    def _edge_finish():
        hint.set("")
        pts = corners.get()
        if len(pts) < 3:
            ui.notification_show("The outline needs at least 3 corners.", type="warning")
            return
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
        if g.geom_type != "Polygon":
            g = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
        if g.is_empty or g.area < 100:
            ui.notification_show("That outline is too small.", type="warning")
            return
        new_edge(Polygon(g.exterior), "New field edge")

    @reactive.effect
    @reactive.event(input.edge_undo)
    def _edge_undo():
        sel_corner.set(None)
        hint.set("")
        if EH["hist"]:
            prev = EH["hist"].pop()
            corners.set(prev)
            if redraw.get() and len(prev) >= 3 and not EH["hist"]:
                redraw.set(False)

    @reactive.effect
    @reactive.event(input.edge_cancel)
    def _edge_cancel():
        edge_on.set(False)
        corners.set([])
        redraw.set(False)
        hint.set("")

    @reactive.effect
    @reactive.event(input.edge_reset)
    def _edge_reset():
        F = FIELD.get()
        if F:
            new_edge(F["field0"], "Back to the edge of the photo")

    @reactive.effect
    @reactive.event(input.edge_apply_buf)
    def _edge_buf():
        F = FIELD.get()
        d = input.edge_buf() or 0
        if F and d:
            new_edge(F["field"].buffer(d / FT, join_style=2), f"Edge moved {d:+g} ft")

    @reactive.effect
    @reactive.event(input.edge_upload)
    def _edge_upload():
        F, f = FIELD.get(), input.edge_upload()
        if F and f:
            try:
                g = read_edge(f[0]["datapath"], F["crs"])
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Couldn't read {f[0]['name']}: {e}", type="error")
                return
            new_edge(g, f"Edge from {f[0]['name']}")

    @render.download(filename="field_edge.geojson")
    def dl_edge():
        F = FIELD.get()
        save_edge(F)
        with open(edge_file(F)) as fh:
            yield fh.read()

    @render.text
    def edge_info():
        F = FIELD.get()
        if F is None:
            return ""
        s = f"Field {F['field'].area / ag.M2_PER_AC:.2f} ac"
        if F["field"].equals(F["field0"]):
            s += " (photo edge)"
        return s


    # ==========================================
    # GRASSED WATERWAY TAB
    # ==========================================
    def ww_params():
        WP = {"v": input.ww_v(), "rs": input.ww_rs(), "rc": input.ww_rc(), "fb": input.ww_fb(),
              "tmin": input.ww_tmin(), "tmax": input.ww_tmax(), "start": input.ww_start(), "c": input.ww_c(),
              "sec": input.ww_sec(), "earth": input.c_ww(), "shape": input.ww_shape(), "z": input.ww_z(),
              "bmin": input.ww_bmin()}
        return {k: (WW0[k] if v is None or v == "" else v) for k, v in WP.items()}

    @reactive.effect
    def _ww_sys_choices():
        field_key.get()
        F = FIELD.get()
        if F is None:
            ui.update_select("ww_sys", choices=[])
            return
        S = sorted(F["systems"], key=lambda q: -q["area_ac"])
        ch = {q["id"]: f"{q['id']}: {q['area_ac']:.0f} ac" + (" (gully)" if q.get("gully") else "") for q in S}
        ui.update_select("ww_sys", choices=ch, selected=S[0]["id"] if S else None)

    @reactive.effect
    def _ww_line_choices():
        F = FIELD.get()
        sid = input.ww_sys()
        sysd = next((q for q in F["systems"] if q["id"] == sid), None) if F is not None else None
        if sysd is None:
            ui.update_checkbox_group("ww_lines", choices=[], selected=[])
            return
        ch = {str(i): ww_line_name(i) for i in range(len(sysd["segs"]))}
        ui.update_checkbox_group("ww_lines", choices=ch, selected=list(ch))

    @reactive.calc
    def ww():
        F = FIELD.get()
        sid = input.ww_sys()
        if F is None or not sid:
            return None
        try:
            P = params()
        except ValueError:
            return None
        lines = sorted(int(x) for x in (input.ww_lines() or ()))
        if not lines:
            return None
        with ui.Progress() as pg:
            pg.set(0.4, message="Designing the waterway...")
            return design_waterway(F, sid, lines, P, ww_params(), cost_params())

    def ww_W():
        s_ = ww()
        return s_["W"] if s_ is not None and s_["W"]["reaches"] else None

    def ww_flagged(W):
        return [r for r in W["reaches"] if r["flag"]]

    @render.text
    def ww_vb_len():
        W = ww_W()
        return f"{W['length_ft']:,.0f} ft" if W else "0"

    @render.text
    def ww_vb_len_sub():
        W = ww_W()
        if not W:
            return "none designed" if ww() is not None else "pick a flow system"
        return f"{len(W['lines'])} line" + ("s" if len(W["lines"]) > 1 else "") + f", {W['area_ac']:.2f} ac seeded"

    @render.text
    def ww_vb_top():
        W = ww_W()
        if not W:
            return "-"
        t = [r["T"] for r in W["reaches"]]
        return f"{min(t):.0f}-{max(t):.0f} ft" if max(t) > min(t) else f"{t[0]:.0f} ft"

    @render.text
    def ww_vb_top_sub():
        W = ww_W()
        return f"depth up to {max(r['D'] for r in W['reaches']):.1f} ft" if W else ""

    @render.text
    def ww_vb_fc():
        W = ww_W()
        return f"{W['cut_m3'] * ag.M3_TO_CY:,.0f} / {W['fill_m3'] * ag.M3_TO_CY:,.0f}" if W else "0 / 0"

    @render.text
    def ww_vb_bal():
        W = ww_W()
        if not W:
            return "-"
        return "Balanced" if not any("balance the earthwork" in f for f in W["flags"]) else "Short of room"

    @render.text
    def ww_vb_bal_sub():
        W = ww_W()
        if not W:
            return ""
        t = W["spread"]["t_ft"]
        if abs(t) < 0.005:
            return "no haul-in"
        return f"{'spread' if t > 0 else 'borrow'} {abs(t):.2f} ft, {W['spread']['width_ft']:.0f} ft band"

    @render.text
    def ww_vb_chk():
        W = ww_W()
        return str(len(ww_flagged(W)) + sum(1 for f in W["flags"] if "balance" in f)) if W else "0"

    @render.text
    def ww_vb_cost():
        s_ = ww()
        return ag.usd(s_["cost_w"]) if s_ is not None and s_["W"]["reaches"] else "$0"

    @render.text
    def ww_vb_cost_sub():
        return f"incl. {ag.usd(cost_params()['mob'])} mobilization" if ww_W() else "installed"

    @reactive.effect
    def _ww_sta_choices():
        s_ = ww()
        secs = s_["secs"] if s_ is not None else []
        for sec in secs:
            sec["seg"] = s_["W"]["lines"][sec["line"]]["seg"]
        ch = {str(k): f"{ww_line_name(sec['seg'])}, sta {sec['sta_ft']:,.0f} ft" for k, sec in enumerate(secs)}
        with reactive.isolate():
            cur = input.ww_sta()
        ui.update_select("ww_sta", choices=ch, selected=cur if cur in ch else (next(iter(ch)) if ch else None))

    def ww_sec_sel():
        s_ = ww()
        if s_ is None or not s_["secs"]:
            return None
        try:
            k = int(input.ww_sta())
        except (TypeError, ValueError):
            k = 0
        if k >= len(s_["secs"]):
            return None
        sec = dict(s_["secs"][k])
        L = s_["W"]["lines"][sec["line"]]
        sec["seg"] = L["seg"]
        r = next((r_ for r_ in s_["W"]["reaches"] if r_["seg"] == L["seg"] and r_["sta0"] <= sec["sta_ft"] <= r_["sta1"]
                  + 1e-6), None)
        sec["reach"] = r
        sec["wl_ft"] = sec["bot_ft"] + r["Dc"] if r else None
        return sec

    def empty_fig(msg, size=(6, 4)):
        fig, ax = plt.subplots(figsize=size)
        ax.set_axis_off()
        ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)
        return style_fig(fig, pal())

    @render.plot(alt="Plan view of the grassed waterway")
    def ww_plan():
        F = FIELD.get()
        if F is None:
            return empty_fig("Load a field first")
        s_ = ww()
        T = F["T"]
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
        ext = ag.grid_ext(T)
        ax.imshow(F["rgb"], extent=ext, origin="upper", alpha=0.8, interpolation="bilinear")
        fx, fy = F["field"].exterior.xy if hasattr(F["field"], "exterior") else ([], [])
        ax.plot(fx, fy, color="white", lw=1.2)
        sysd = next((q for q in F["systems"] if q["id"] == input.ww_sys()), None)
        if sysd is not None:
            for seg in sysd["segs"]:
                x, y = ag.cell_xy(T, seg)
                ax.plot(x, y, color="#257de0", lw=1.0, alpha=0.9)
        view = None
        if s_ is not None and s_["W"]["reaches"]:
            W = s_["W"]
            rows, cols = s_["wwin"]
            dzw = W["dz"][rows, cols] * FT
            lim = max(0.5, float(np.nanpercentile(np.abs(dzw[dzw != 0]), 98)) if (dzw != 0).any() else 1)
            wext = [T["x0"] + cols.start * T["cell"], T["x0"] + cols.stop * T["cell"],
                    T["y1"] - rows.stop * T["cell"], T["y1"] - rows.start * T["cell"]]
            ax.imshow(np.where(dzw != 0, dzw, np.nan), extent=wext, origin="upper", cmap=ag.CUTFILL,
                      norm=ag.TwoSlopeNorm(0, -lim, lim), interpolation="nearest", zorder=3)
            bad = {(r["seg"], round(r["sta0"])) for r in ww_flagged(W)}
            for L in W["lines"]:
                ln, st = L["line"], L["st"]
                xy = np.array(ln.coords)
                ax.plot(xy[:, 0], xy[:, 1], color="#1f3b2f", lw=1.1, zorder=4)
                for r in W["reaches"]:
                    if r["seg"] == L["seg"] and (r["seg"], round(r["sta0"])) in bad:
                        m = (st * FT >= r["sta0"]) & (st * FT <= r["sta1"] + 1e-6)
                        ax.plot(xy[m, 0], xy[m, 1], color="#d62828", lw=3, zorder=5, solid_capstyle="round")
                step = 200 if st[-1] * FT > 600 else 100
                for sft in np.arange(0, st[-1] * FT + 1, step):
                    pnt = ln.interpolate(sft / FT)
                    ax.plot(pnt.x, pnt.y, "o", ms=2.5, color="#1f3b2f", zorder=6)
                    ax.annotate(f"{sft:,.0f}", (pnt.x, pnt.y), xytext=(4, 3), textcoords="offset points", fontsize=7,
                                color="white", zorder=7,
                                bbox=dict(boxstyle="round,pad=0.15", fc="#1f3b2f", ec="none", alpha=0.75))
            sec = ww_sec_sel()
            if sec is not None:
                L = W["lines"][sec["line"]]
                sm = sec["sta_ft"] / FT
                p0, p1 = L["line"].interpolate(max(sm - 2, 0)), L["line"].interpolate(min(sm + 2, L["st"][-1]))
                tx, ty = p1.x - p0.x, p1.y - p0.y
                nn = math.hypot(tx, ty) or 1
                nx_, ny_ = ty / nn, -tx / nn
                pc = L["line"].interpolate(sm)
                hw = sec["off_ft"][-1] / FT
                ax.plot([pc.x - hw * nx_, pc.x + hw * nx_], [pc.y - hw * ny_, pc.y + hw * ny_], color="#f2a600", lw=2.2,
                        zorder=8)
            r0, r1 = rows.start, rows.stop
            c0, c1 = cols.start, cols.stop
            pad = 40
            view = [T["x0"] + c0 * T["cell"] - pad, T["x0"] + c1 * T["cell"] + pad,
                    T["y1"] - r1 * T["cell"] - pad, T["y1"] - r0 * T["cell"] + pad]
        elif s_ is not None:
            ax.text(0.5, 0.04, f"No waterway: less than {ww_params()['start']:g} ac drains to these lines inside "
                               "the field", transform=ax.transAxes, ha="center", color="white", fontsize=9,
                    bbox=dict(fc="#1f3b2f", ec="none", alpha=0.8))
        fb = F["field"].bounds
        if view is None:
            view = [fb[0] - 15, fb[2] + 15, fb[1] - 15, fb[3] + 15]
        # keep the plot square on the ground
        cx, cy = (view[0] + view[1]) / 2, (view[2] + view[3]) / 2
        half = max(view[1] - view[0], view[3] - view[2]) / 2
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_axis_off()
        return style_fig(fig, pal())

    @render.plot(alt="Waterway cross section")
    def ww_xsec():
        sec = ww_sec_sel()
        if sec is None:
            return empty_fig("No waterway to show", (6, 3.4))
        fig, ax = plt.subplots(figsize=(6, 3.4))
        fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.30)
        ww_section_axes(ax, sec)
        ax.legend(fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
        return style_fig(fig, pal())

    @render.ui
    def ww_sec_info():
        sec = ww_sec_sel()
        if sec is None:
            return ui.div()
        o, ex_, de_ = sec["off_ft"], sec["ex_ft"], sec["de_ft"]
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        ok = np.isfinite(ex_) & np.isfinite(de_)
        cut_a = float(trap(np.clip(ex_[ok] - de_[ok], 0, None), o[ok]))
        fill_a = float(trap(np.clip(de_[ok] - ex_[ok], 0, None), o[ok]))
        r = sec["reach"]
        items = [("Top width", f"{sec['T_ft']:.0f} ft")]
        if sec.get("B_ft"):
            items.append(("Bottom width", f"{sec['B_ft']:.0f} ft, {ag.WW_SIDE_SLOPE:g}:1 side slopes"))
        items += [("Design depth", f"{sec['D_ft']:.2f} ft"),
                 ("Bottom elev.", f"{sec['bot_ft']:.2f} ft"), ("Cut / fill", f"{cut_a:.1f} / {fill_a:.1f} sq ft")]
        if r:
            items += [("Q10", f"{r['Q']:.0f} cfs"), ("Grade", f"{r['slope']:.2%}"),
                      ("Velocity", f"{r['V']:.1f} ft/s (short grass)"),
                      ("Flow depth", f"{r['Dc']:.2f} ft (tall grass) + {ww_params()['fb']:g} ft")]
        return ui.tags.table(ui.tags.tbody(*[ui.tags.tr(ui.tags.td(k, class_="text-muted"), ui.tags.td(v))
                                             for k, v in items]), class_="table table-sm mb-0 mt-1")

    @render.plot(alt="Waterway profile")
    def ww_profile():
        W = ww_W()
        if not W:
            return empty_fig("No waterway to show", (6, 4.7))
        Ls = W["lines"][:4]
        fig, axs = plt.subplots(len(Ls), 1, figsize=(6, 4.7), squeeze=False)
        fig.subplots_adjust(left=0.13, right=0.97, top=0.94, bottom=0.1, hspace=0.6)
        for ax, L in zip(axs[:, 0], Ls):
            ww_profile_axes(ax, L)
            ax.set_title(ww_line_name(L["seg"]), fontsize=9)
            if ax is not axs[0, 0]:
                ax.get_legend().remove()
        return style_fig(fig, pal())

    @render.ui
    def ww_info():
        s_ = ww()
        if s_ is None:
            return ui.div("Pick a flow system.", class_="hint mt-2")
        W = s_["W"]
        if not W["reaches"]:
            return ui.div(f"No waterway: less than {ww_params()['start']:g} ac drains to the ticked lines inside the "
                          "field.", class_="hint mt-2")
        WP = ww_params()
        k = W["cost"]
        t = W["spread"]["t_ft"]
        bal = ("cut and fill balance on their own" if abs(t) < 0.005 else
               f"the extra cut is spread up to {t:.2f} ft thick" if t > 0 else
               f"the missing fill is borrowed up to {-t:.2f} ft deep")
        P_ = [f"{s_['area_ac']:.0f} ac drains out of system {s_['id']}. {ag.ww_shape_text()} channel sized for the 10-year peak "
              f"(rational method, C = {WP['c']:g}): the width keeps the velocity under {WP['v']:g} ft/s in short "
              f"grass (retardance {WP['rs']}); the depth carries the flow in tall grass (retardance {WP['rc']}) plus "
              f"{WP['fb']:g} ft freeboard.",
              f"Earthwork: cut {W['cut_m3'] * ag.M3_TO_CY:,.0f} cy, fill {W['fill_m3'] * ag.M3_TO_CY:,.0f} cy "
              f"(cut = fill + {ag.SHRINK:.0%} shrink, no haul-in): {bal}"
              + (f" in a {W['spread']['width_ft']:.0f} ft band each side, feathered at both edges." if abs(t) >= 0.005
                 else "."),
              f"Est. cost: shaping {ag.usd(k['earthwork'])}, seeding {ag.usd(k['seeding'])} "
              f"({W['area_ac']:.2f} ac), mobilization {ag.usd(cost_params()['mob'])} = {ag.usd(s_['cost_w'])}. "
              "The seeded area comes out of crop production.",
              "Seed a sod-forming grass and keep it out of the rotation. A stone or tile outlet may be needed where it "
              "leaves the field; long waterways with wet bottoms usually need tile under them."]
        out_ = [ui.p(x, class_="small mb-2") for x in P_]
        if W["flags"]:
            out_.insert(0, ui.div(*[ui.div(icon_svg("triangle-exclamation"), " ", f) for f in W["flags"]],
                                  class_="alert alert-warning py-1 px-2 small mt-2"))
        return ui.div(*out_, class_="mt-2")

    def ww_reach_rows():
        W = ww_W()
        if not W:
            return []
        return [{"Line": ww_line_name(r["seg"]), "Station ft": f"{r['sta0']:,.0f}-{r['sta1']:,.0f}",
                 "Drainage ac": round(r["area_ac"], 1), "Q10 cfs": round(r["Q"], 1), "tc min": round(r["tc"], 0),
                 "Grade %": round(r["slope"] * 100, 2), "Top width ft": round(r["T"]),
                 **({"Bottom width ft": round(r["B"])} if r.get("shape") == "trapezoid" else {}),
                 "Depth ft": round(r["D"], 2), "Velocity ft/s": round(r["V"], 2),
                 "n short": round(r["n_s"], 3), "n tall": round(r["n_c"], 3), "Check": r["flag"] or "OK"}
                for r in W["reaches"]]

    @render.ui
    def ww_table():
        rows = ww_reach_rows()
        if not rows:
            return ui.div("No waterway designed.", class_="hint p-2")
        head = ui.tags.tr(*[ui.tags.th(k) for k in rows[0]])
        body = [ui.tags.tr(*[ui.tags.td(str(v), class_=("text-danger" if k == "Check" and v != "OK" else None))
                             for k, v in r.items()]) for r in rows]
        return ui.tags.table(ui.tags.thead(head), ui.tags.tbody(*body), class_="table table-sm table-hover mb-0")

    def ww_tag():
        s_ = ww()
        return f"{s_['id']}_" if s_ is not None else ""

    @render.download(filename=lambda: f"waterway_{ww_tag()}{time.strftime('%Y%m%d_%H%M')}.pdf")
    def dl_ww_pdf():
        F, s_ = FIELD.get(), ww()
        if F is None or s_ is None or not s_["W"]["reaches"]:
            ui.notification_show("No waterway designed yet.", type="warning")
            return
        apply_costs(cost_params())
        apply_ww(ww_params())
        path = os.path.join(F["out_dir"], "wascob_app_waterway.pdf")
        with ui.Progress() as pg:
            pg.set(0.3, message="Drawing the waterway pages...")
            write_ww_report(F, s_, path, field_name=input.prefix() or "")
        with open(path, "rb") as fh:
            yield fh.read()

    @render.download(filename=lambda: f"waterway_{ww_tag()}sections.csv")
    def dl_ww_sec():
        s_ = ww()
        yield "system,line,station_ft,offset_ft,existing_elev_ft,design_elev_ft,cut_fill_ft\n"
        if s_ is None:
            return
        for sec in s_["secs"]:
            nm = ww_line_name(s_["W"]["lines"][sec["line"]]["seg"])
            lines_ = [f"{s_['id']},{nm},{sec['sta_ft']:.0f},{o:.1f},{e:.2f},{d_:.2f},{d_ - e:+.2f}\n"
                      for o, e, d_ in zip(sec["off_ft"], sec["ex_ft"], sec["de_ft"]) if np.isfinite(e) and np.isfinite(d_)]
            yield "".join(lines_)

    @render.download(filename=lambda: f"waterway_{ww_tag()}reaches.csv")
    def dl_ww_reach():
        rows = ww_reach_rows()
        if not rows:
            yield "no waterway\n"
            return
        yield ",".join(rows[0]) + "\n"
        for r in rows:
            yield ",".join(f'"{v}"' if isinstance(v, str) and "," in v else str(v) for v in r.values()) + "\n"

    @render.download(filename=lambda: f"waterway_{ww_tag()}centerline.geojson")
    def dl_ww_geojson():
        F, W = FIELD.get(), ww_W()
        feats = []
        if F is not None and W:
            tf = Transformer.from_crs(F["crs"], "EPSG:4326", always_xy=True).transform
            for L in W["lines"]:
                xy = np.array(L["line"].coords)
                lon, lat = tf(xy[:, 0], xy[:, 1])
                feats.append({"type": "Feature", "properties": {
                    "item": "grassed waterway centerline", "system": ww()["id"], "line": ww_line_name(L["seg"]),
                    "length_ft": round(float(L["st"][-1]) * FT), "top_width_ft_max": round(float(L["T"].max()) * FT),
                    "depth_ft_max": round(float(L["D"].max()) * FT, 2)},
                    "geometry": {"type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}})
        yield json.dumps({"type": "FeatureCollection", "features": feats})

    @render.download(filename=lambda: f"waterway_{ww_tag()}surface.xml")
    def dl_ww_xml():
        F, s_ = FIELD.get(), ww()
        if F is None or s_ is None or not s_["W"]["reaches"]:
            return
        T = F["T"]
        zf = ag.fill_nearest(T["z"])
        pts, tris = ag.grid_tin(zf + s_["W"]["dz"], T["x0"], T["y1"], T["cell"], *s_["wwin"])
        path = os.path.join(F["out_dir"], "wascob_app_waterway.xml")
        ag.write_landxml(path, f"System {s_['id']} grassed waterway (app)", pts, tris,
                         CRS.from_user_input(F["crs"]).to_epsg())
        with open(path, "rb") as fh:
            yield fh.read()

app = App(app_ui, server)
