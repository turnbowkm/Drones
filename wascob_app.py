"""
Interactive WASCOB designer (Shiny for Python).

    shiny run --launch-browser wascob_app.py

Click on the map to place a WASCOB (it snaps to the nearest flow path), click again to select or delete one,
change the design parameters in the sidebar and every basin is redesigned on the spot. The field edge can be
redrawn point by point on the map, grown/shrunk, or loaded from a GeoJSON boundary; flow systems, erosion and
the planter passes follow it. Uses the design code in
ag_field_analysis.py (NRCS 638 basin, balanced cut/fill, broad / grass back / narrow base ridges, planter-pass
alignment) without changing it. The terrain is built once per field and cached in <prefix>-field/cache/.
"""
import json
import os
import pickle
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Patch                  # noqa: E402
from pyproj import CRS, Transformer                   # noqa: E402
import shapely                                        # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape  # noqa: E402
from shapely.ops import transform as shp_transform     # noqa: E402
from shiny import App, reactive, render, ui           # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ag_field_analysis as ag                        # noqa: E402

FT = ag.M_TO_FT
TYPES0 = {k: dict(v) for k, v in ag.WASCOB_TYPES.items()}
TYPE_CHOICES = {"auto": "Auto (first that fits)", "broad": "Broad base", "grassback": "Grass back",
                "narrow": "Narrow base"}
BERM, WATER, BORROW = np.array([0.60, 0.40, 0.20]), np.array([0.12, 0.45, 0.85]), np.array([0.95, 0.55, 0.25])
APP_CACHE_VERSION = 1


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
def apply_params(P):
    """Push the sidebar settings into the design module's config."""
    ag.WASCOB_FREEBOARD_FT = P["freeboard"]
    ag.WASCOB_MAX_FILL_FT = P["max_fill"]
    ag.SETTLEMENT = P["settle"] / 100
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
    out = []
    for p in placements:
        c = p["cell"]
        inc = max(float(acc[c] - sum(acc[k] for k in cells if down[k] == c)), cell * cell)
        bt = P["default_type"] if p["type"] == "default" else p["type"]
        key = (c, round(inc), bt, pkey)
        if key not in _design_cache:
            ag.WASCOB_TYPE = bt
            b = ag.design_basin_typed(T, c, inc, P10, sed)
            if b.get("type_why") == "set by WASCOB_TYPE":
                b["type_why"] = "type set for this basin" if p["type"] != "default" else "default type"
            _design_cache[key] = b
        b = dict(_design_cache[key])
        b["id"], b["placed_type"] = p["id"], p["type"]
        b["total_area_m2"] = float(acc[c])
        b["down"] = next((q["id"] for q in placements if q["cell"] == down[c]), "")
        if not F["field"].contains(Point(b["x"], b["y"])):
            b["flags"] = list(b["flags"]) + ["outside the field edge"]
        out.append(b)
    if len(_design_cache) > 400:
        _design_cache.clear()
    # basins that run into each other
    for i, a in enumerate(out):
        for b in out[i + 1:]:
            if (win_overlap(a, a["footprint"], b, b["footprint"]) or win_overlap(a, a["footprint"], b, b["borrow"])
                    or win_overlap(a, a["borrow"], b, b["footprint"])):
                a.setdefault("overlaps", []).append(b["id"])
                b.setdefault("overlaps", []).append(a["id"])
    return out


def to_full(T, b, arr, fill=0):
    full = np.full(T["shape"], fill, dtype=arr.dtype)
    full[b["rows"], b["cols"]] = arr
    return full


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


def snap_cell(T, x, y, min_ac, radius_m=20.0):
    """Nearest flow-path cell (draining at least min_ac) to a click."""
    h, w = T["shape"]
    cell = T["cell"]
    ci, cj = int((T["y1"] - y) / cell), int((x - T["x0"]) / cell)
    R = int(radius_m / cell)
    r0, r1, c0, c1 = max(0, ci - R), min(h, ci + R + 1), max(0, cj - R), min(w, cj + R + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    acc = T["acc"].reshape(h, w)[r0:r1, c0:c1]
    ok = acc >= min_ac * ag.M2_PER_AC
    if not ok.any():
        return None
    ii, jj = np.nonzero(ok)
    d2 = (ii + r0 - ci) ** 2 + (jj + c0 - cj) ** 2
    k = int(np.argmin(d2 - 1e-9 * acc[ii, jj]))
    return int((ii[k] + r0) * w + jj[k] + c0)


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
        if b.get("type_why") not in (None, "", "fits", "default type", "type set for this basin"):
            flags.append(b["type_why"])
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
            "Fill (cy)": round(b["fill_m3"] * ag.M3_TO_CY),
            "Cut (cy)": round(b["cut_m3"] * ag.M3_TO_CY),
            "Import (cy)": round(imp) if imp > 1 else 0,
            "Grassed (ac)": round(b["grass_ac"], 2),
            "Orifice (in)": b["orifice_in"],
            "Tile (in)": b["tile_in"],
            "Planter pass": b["pass_pos"][0],
            "Drains to": b["down"] or "outlet",
            "Checks": "; ".join(flags) or "OK",
        })
    return pd.DataFrame(rows)


# ==========================================
# UI
# ==========================================
def num(id_, label, value, step=None, min=None, max=None):
    return ui.input_numeric(id_, label, value, step=step, min=min, max=max)


def type_dims(k):
    t = TYPES0[k]
    return ui.layout_columns(num(f"{k}_front", "Front H:V", t["front"], 0.5, 1),
                             num(f"{k}_back", "Back H:V", t["back"], 0.5, 1),
                             num(f"{k}_top", "Top ft", t["top_ft"], 0.5, 1), col_widths=(4, 4, 4))


app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.accordion(
            ui.accordion_panel(
                "Field",
                ui.input_text("folder", "Data folder", ag.DOWNLOADS_DIR),
                ui.input_text("prefix", "WebODM file prefix", ag.TASK_PREFIX),
                ui.input_action_button("load", "Load field", class_="btn-primary w-100"),
            ),
            ui.accordion_panel(
                "Map clicks",
                ui.input_radio_buttons("mode", None, {"add": "Add WASCOB", "select": "Select", "delete": "Delete",
                                        "edge": "Draw field edge"},
                                       inline=True),
                num("snap_ac", "Snap to flow paths draining at least (ac)", 0.5, 0.1, 0.05),
                ui.layout_columns(ui.input_action_button("auto", "Auto-place"),
                                  ui.input_action_button("clear", "Clear all"), col_widths=(6, 6)),
                ui.layout_columns(ui.input_action_button("zoom", "Zoom to box"),
                                  ui.input_action_button("unzoom", "Full field"), col_widths=(6, 6)),
                ui.help_text("Drag a box on the map, then Zoom to box."),
            ),
            ui.accordion_panel(
                "Field edge",
                ui.help_text("Pick 'Draw field edge' above, click the corners around the field on the map, then "
                             "Finish. Flow paths, erosion and passes are redone for the new edge."),
                ui.layout_columns(ui.input_action_button("edge_finish", "Finish edge", class_="btn-primary"),
                                  ui.input_action_button("edge_undo", "Undo point"), col_widths=(6, 6)),
                ui.layout_columns(ui.input_action_button("edge_cancel", "Cancel drawing"),
                                  ui.input_action_button("edge_reset", "Photo edge"), col_widths=(6, 6)),
                ui.layout_columns(num("edge_buf", "Grow (+) / shrink (-) ft", 0, 5),
                                  ui.input_action_button("edge_apply_buf", "Apply", class_="mt-4"), col_widths=(8, 4)),
                ui.input_file("edge_upload", "Or load a boundary (.geojson)", accept=[".geojson", ".json"]),
                ui.download_button("dl_edge", "Download field edge (.geojson)", class_="w-100"),
                ui.output_text("edge_info"),
            ),
            ui.accordion_panel(
                "Selected basin",
                ui.input_select("sel", "Basin", []),
                ui.input_select("sel_type", "Ridge type", {"default": "Default (below)", **TYPE_CHOICES}),
                ui.layout_columns(ui.input_action_button("up", "Upstream"),
                                  ui.input_action_button("dn", "Downstream"), col_widths=(6, 6)),
                num("move_ft", "Move step (ft)", 10, 5, 1),
                ui.input_action_button("del_sel", "Delete basin", class_="btn-outline-danger w-100"),
            ),
            ui.accordion_panel(
                "Basin design (NRCS 638)",
                ui.input_select("default_type", "Default ridge type", TYPE_CHOICES, selected=ag.WASCOB_TYPE),
                ui.layout_columns(num("freeboard", "Freeboard ft", ag.WASCOB_FREEBOARD_FT, 0.25, 0),
                                  num("max_fill", "Max fill ft", ag.WASCOB_MAX_FILL_FT, 0.5, 1), col_widths=(6, 6)),
                ui.layout_columns(num("settle", "Settlement %", ag.SETTLEMENT * 100, 1, 0),
                                  num("shrink", "Shrink %", ag.SHRINK * 100, 1, 0), col_widths=(6, 6)),
                ui.layout_columns(num("cn", "Curve number", ag.CURVE_NUMBER, 1, 30, 98),
                                  num("drain_h", "Drain time h", ag.DRAIN_HOURS, 1, 1), col_widths=(6, 6)),
                ui.layout_columns(num("sed_years", "Sediment years", ag.SEDIMENT_YEARS, 1, 0),
                                  num("sed_deliv", "Sed. delivery", ag.SEDIMENT_DELIVERY, 0.05, 0, 1),
                                  col_widths=(6, 6)),
            ),
            ui.accordion_panel(
                "Ridge dimensions",
                ui.tags.b("Broad base"), type_dims("broad"),
                ui.tags.b("Grass back"), type_dims("grassback"),
                ui.tags.b("Narrow base"), type_dims("narrow"),
                ui.help_text(f"638 checks: front + back >= {ag.WASCOB_MIN_COMBINED_SLOPE:g}:1, nothing steeper than "
                             f"{ag.WASCOB_STEEPEST_SLOPE:g}:1, farmed slopes {ag.WASCOB_FARMABLE_SLOPE:g}:1 or flatter."),
            ),
            ui.accordion_panel(
                "Planter passes",
                num("planter_ft", "Planter width (ft)", ag.PLANTER_WIDTH_FT, 2.5, 5),
                ui.input_checkbox("auto_dir", "Auto direction (straight field edge across the flow)",
                                  ag.PASS_DIRECTION_DEG is None),
                num("bearing", "Pass bearing (deg from north)", ag.PASS_DIRECTION_DEG or 0.0, 1, 0, 180),
                ui.input_checkbox("align", "Line ridges up with the passes", ag.ALIGN_WASCOBS_TO_PASSES),
                ui.input_checkbox("show_passes", "Show passes on the map", True),
            ),
            ui.accordion_panel(
                "Export",
                ui.download_button("dl_csv", "Quantities (.csv)", class_="w-100"),
                ui.download_button("dl_geojson", "Ridge centerlines (.geojson)", class_="w-100 mt-1"),
                ui.input_action_button("export", "Write LandXML + cut/fill GeoTIFF", class_="w-100 mt-1"),
                ui.output_text("export_note"),
            ),
            id="acc", open=["Field", "Map clicks", "Selected basin"], multiple=True,
        ),
        width=360,
    ),
    ui.layout_columns(
        ui.card(ui.card_header(ui.output_text("map_title")),
                ui.output_plot("map", height="720px", click=True,
                               brush=ui.brush_opts(reset_on_new=True, fill="#f2a600", stroke="#f2a600"))),
        ui.card(ui.card_header("Selected basin: sections"), ui.output_plot("sections", height="520px"),
                ui.output_ui("sel_info")),
        col_widths=(7, 5),
    ),
    ui.card(ui.card_header(ui.output_text("totals")), ui.div(ui.output_table("table"), style="overflow-x:auto; font-size:0.85rem")),
    title="WASCOB Designer",
    fillable=False,
)


# ==========================================
# SERVER
# ==========================================
def server(input, output, session):
    FIELD = reactive.value(None)
    placements = reactive.value([])
    selected = reactive.value(None)
    zoom = reactive.value(None)
    export_msg = reactive.value("")
    edge_pts = reactive.value([])
    counter = {"n": 0}

    def layout_path():
        F = FIELD.get()
        return os.path.join(F["out_dir"], "wascob_app_layout.json") if F else None

    def save_layout(pl):
        p = layout_path()
        if p:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                json.dump(pl, fh, indent=1)

    def set_placements(pl):
        placements.set(pl)
        save_layout(pl)

    def new_id():
        counter["n"] += 1
        return f"B{counter['n']}"

    # ---- load ----
    @reactive.effect
    @reactive.event(input.load, ignore_none=False)
    def _load():
        with ui.Progress(min=0, max=4) as prog:
            prog.set(0, message="Loading the field...")
            try:
                F = load_field(input.folder().strip().strip('"'), input.prefix().strip(), prog)
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Couldn't load the field: {e}", type="error", duration=12)
                return
        T0 = F["T"]
        hs = ag.hillshade(T0["z"], T0["cell"])
        miss = np.all(np.abs(F["rgb"] - np.array([0.62, 0.64, 0.55])) < 1e-3, axis=2) | ~np.isfinite(T0["z"])
        F["rgba"] = np.dstack([F["rgb"], (~miss).astype(np.float32)])
        F["hs"] = np.where(np.isfinite(T0["z"]), hs, np.nan)
        F["field0"] = F["field"]
        F["edge_ver"] = 0
        if os.path.isfile(edge_file(F)):
            try:
                F, _ = set_field_edge(F, read_edge(edge_file(F), F["crs"]))
            except Exception as e:                                  # noqa: BLE001
                ui.notification_show(f"Saved field edge not used: {e}", type="warning")
        _design_cache.clear()
        FIELD.set(F)
        edge_pts.set([])
        zoom.set(None)
        pl = []
        lp = layout_path()
        if lp and os.path.isfile(lp):
            try:
                with open(lp) as fh:
                    pl = [p for p in json.load(fh) if 0 <= p["cell"] < F["T"]["N"]]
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
        return design_all(F, placements.get(), P)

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

    @reactive.effect
    @reactive.event(input.mode)
    def _mode():
        if input.mode() == "edge":
            ui.update_accordion("acc", show=["Field edge"])
            ui.notification_show("Click the corners of the field on the map, then press Finish edge "
                                 "(Field edge panel).", duration=6)

    # ---- map clicks ----
    @reactive.effect
    @reactive.event(input.map_click)
    def _click():
        F, ck = FIELD.get(), input.map_click()
        if F is None or not ck:
            return
        x, y = ck["x"], ck["y"]
        mode = input.mode()
        if mode == "edge":
            edge_pts.set(edge_pts.get() + [(x, y)])
            return
        if mode == "add":
            c = snap_cell(F["T"], x, y, input.snap_ac() or 0.5)
            if c is None:
                ui.notification_show("No flow path near there. Click closer to a blue line, or lower the snap "
                                      "threshold.", type="warning")
                return
            if any(p["cell"] == c for p in placements.get()):
                return
            p = {"id": new_id(), "cell": c, "type": "default"}
            set_placements(placements.get() + [p])
            selected.set(p["id"])
        else:
            bid = nearest_basin(designs(), x, y)
            if bid is None:
                return
            if mode == "select":
                selected.set(bid)
                ui.update_select("sel", selected=bid)
            else:
                set_placements([p for p in placements.get() if p["id"] != bid])

    @reactive.effect
    @reactive.event(input.del_sel)
    def _del():
        set_placements([p for p in placements.get() if p["id"] != selected.get()])

    @reactive.effect
    @reactive.event(input.clear)
    def _clear():
        set_placements([])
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

    # ---- zoom ----
    @reactive.effect
    @reactive.event(input.zoom)
    def _zoom():
        br = input.map_brush()
        if br:
            zoom.set((br["xmin"], br["xmax"], br["ymin"], br["ymax"]))

    @reactive.effect
    @reactive.event(input.unzoom)
    def _unzoom():
        zoom.set(None)

    # ---- outputs ----
    @render.text
    def map_title():
        F = FIELD.get()
        if F is None:
            return "Load a field"
        T = F["T"]
        P = T.get("passes")
        s = f"{os.path.basename(F['out_dir']).replace('-field', '')}: {F['field'].area / ag.M2_PER_AC:.1f} ac"
        if P:
            s += f"  |  {input.planter_ft():g} ft passes at {P['bearing']:.1f} deg"
        return s + f"  |  click mode: {input.mode()}"

    @render.plot(alt="Field map with WASCOBs")
    def map():
        F = FIELD.get()
        fig, ax = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.set_axis_off()
        if F is None:
            ax.text(0.5, 0.5, "Loading the field...", ha="center", va="center", transform=ax.transAxes)
            return fig
        T, field = F["T"], F["field"]
        D = designs()
        ext = ag.grid_ext(T)
        ax.imshow(F["hs"], extent=ext, origin="upper", cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        ax.imshow(F["rgba"], extent=ext, origin="upper", interpolation="bilinear")
        # all flow paths that can take a basin (light), then the main systems
        h, w = T["shape"]
        fp = (T["acc"].reshape(h, w) >= (input.snap_ac() or 0.5) * ag.M2_PER_AC) & T["field"]
        ax.imshow(np.where(fp, 1.0, np.nan), extent=ext, origin="upper", cmap=matplotlib.colors.ListedColormap(
            ["#9ecbff"]), alpha=0.7, interpolation="nearest")
        ag.draw_systems(ax, T, F["systems"], lw=1.4)
        # passes
        P = T.get("passes")
        if P and input.show_passes():
            W = P["width"]
            big = (P["tmax"] - P["tmin"]) + 400
            for k in range(P["n_passes"] + 1):
                o = k * W
                a = (P["x0"] + o * P["normal"][0] + (P["tmin"] - 200) * P["dir"][0],
                     P["y0"] + o * P["normal"][1] + (P["tmin"] - 200) * P["dir"][1])
                g = LineString([a, (a[0] + big * P["dir"][0], a[1] + big * P["dir"][1])]).intersection(field)
                for gg in getattr(g, "geoms", [g]):
                    if not gg.is_empty and gg.length > 0:
                        ax.plot(*gg.xy, color="#191919" if k == 0 else "white", lw=1.6 if k == 0 else 0.5,
                                alpha=0.9, zorder=4)
        # basins
        lay = np.zeros((h, w, 4), np.float32)
        for b in D:
            r, c = b["rows"], b["cols"]
            sub = lay[r, c]
            sub[b["borrow"]] = np.r_[BORROW, 0.45]
            sub[b["pool"] & ~b["footprint"]] = np.r_[WATER, 0.6]
            sub[b["footprint"]] = np.r_[BERM, 0.9]
            lay[r, c] = sub
        ax.imshow(lay, extent=ext, origin="upper", interpolation="nearest", zorder=5)
        for b in D:
            (x0, y0), (x1, y1) = centerline(b)
            sel = b["id"] == selected.get()
            ax.plot([x0, x1], [y0, y1], color="#f2a600" if sel else "#191919", lw=3 if sel else 1.2, zorder=7)
            ax.text(x1, y1, " " + b["id"], fontsize=9, fontweight="bold", zorder=8, va="center",
                    bbox=dict(facecolor="#f2a600" if sel else "white", edgecolor="none", alpha=0.85, pad=0.5))
        ax.plot(*field.exterior.xy, color="white", lw=1.6, zorder=6)
        if not field.equals(F["field0"]):
            ax.plot(*F["field0"].exterior.xy, color="white", lw=0.8, ls=":", alpha=0.8, zorder=6)
        ep = edge_pts.get()
        if ep:
            xs, ys = zip(*(ep + [ep[0]] if len(ep) > 2 else ep))
            ax.plot(xs, ys, color="#ff3fb4", lw=1.8, ls="--", marker="o", ms=5, zorder=9)
        ax.legend(handles=[Line2D([0], [0], color=ag.BLUE, lw=2, label="Main flow path"),
                           Patch(facecolor="#9ecbff", label="Click to place a basin"),
                           Patch(facecolor=BERM, label="Berm (fill)"), Patch(facecolor=WATER, alpha=0.6,
                                                                              label="Water, full level"),
                           Patch(facecolor=BORROW, alpha=0.45, label="Borrow (cut)"),
                           Line2D([0], [0], color="#f2a600", lw=3, label="Selected ridge"),
                           Line2D([0], [0], color="white", lw=1.6, label="Field edge"),
                           Line2D([0], [0], color="#ff3fb4", lw=1.8, ls="--", marker="o", label="New edge (drawing)")],
                  loc="lower left", fontsize=7.5, framealpha=0.85)
        z = zoom.get()
        if input.mode() == "edge" and not z:
            e = ag.grid_ext(T)
            x0, y0, x1, y1 = F["field0"].union(field).bounds
            m = 0.35 * max(x1 - x0, y1 - y0)
            ax.set_xlim(max(e[0], x0 - m), min(e[1], x1 + m))
            ax.set_ylim(max(e[2], y0 - m), min(e[3], y1 + m))
        elif z:
            ax.set_xlim(z[0], z[1])
            ax.set_ylim(z[2], z[3])
        if not z and input.mode() != "edge":
            x0, y0, x1, y1 = field.bounds
            m = 0.06 * max(x1 - x0, y1 - y0)
            ax.set_xlim(x0 - m, x1 + m)
            ax.set_ylim(y0 - m, y1 + m)
        ax.set_aspect("equal", adjustable="datalim")
        return fig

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
            return fig
        T = F["T"]
        zf = ag.fill_nearest(T["z"])
        zd = zf + to_full(T, b, b["dz"].astype(np.float64))
        # along the flow
        dd = np.linspace(-90, 45, 450)
        xs, ys = b["x"] + dd * b["u"][0], b["y"] + dd * b["u"][1]
        ex, de = ag.sample(T, zf, xs, ys) * FT, ag.sample(T, zd, xs, ys) * FT
        X = dd * FT
        wl = b["WL"] * FT
        a1.fill_between(X, ex, de, where=de > ex, color=BERM, alpha=0.85, lw=0, label="Fill")
        a1.fill_between(X, de, ex, where=de < ex, color=BORROW, alpha=0.7, lw=0, label="Cut")
        a1.fill_between(X, de, wl, where=(de < wl) & (dd < 0), color=WATER, alpha=0.35, lw=0, label="Water, full")
        a1.plot(X, ex, color="#191919", lw=1, ls="--", label="Existing")
        a1.plot(X, de, color="#191919", lw=1.3, label="Proposed")
        a1.set_title(f"{b['id']}: along the flow (flow ->), 0 = ridge centerline", fontsize=9)
        a1.set_ylabel("Elev ft", fontsize=8)
        a1.legend(fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
        # along the ridge
        tt = np.linspace(b["tL"] - 15, b["tR"] + 15, 450)
        xs, ys = b["x"] + tt * b["v"][0], b["y"] + tt * b["v"][1]
        ex, de = ag.sample(T, zf, xs, ys) * FT, ag.sample(T, zd, xs, ys) * FT
        X = tt * FT
        a2.fill_between(X, ex, de, where=de > ex, color=BERM, alpha=0.85, lw=0)
        a2.plot(X, ex, color="#191919", lw=1, ls="--")
        a2.plot(X, de, color="#191919", lw=1.3)
        a2.axhline(wl, color=WATER, lw=1, ls=":")
        a2.text(X[0], wl, " water full", color=WATER, fontsize=7, va="bottom")
        a2.set_title("along the ridge top (looking downstream)", fontsize=9)
        a2.set_xlabel("ft", fontsize=8)
        a2.set_ylabel("Elev ft", fontsize=8)
        for a in (a1, a2):
            a.tick_params(labelsize=7)
            a.grid(alpha=0.3)
        return fig

    @render.ui
    def sel_info():
        b = dmap().get(selected.get())
        if b is None:
            return ui.p()
        t = ag.WASCOB_TYPES[b["type"]]
        flags = list(b["flags"]) + ([f"overlaps {', '.join(b['overlaps'])}"] if b.get("overlaps") else [])
        why = b.get("type_why", "")
        return ui.div(
            ui.p(ui.tags.b(f"{b['id']}: {t['label']}"), f" ({t['front']:g}:1 front / {t['back']:g}:1 back, "
                 f"{t['top_ft']:g} ft top){' - ' + why if why and why not in ('fits',) else ''}"),
            ui.p(f"Drains {b['area_m2'] / ag.M2_PER_AC:.2f} ac (of {b['total_area_m2'] / ag.M2_PER_AC:.2f} ac total). "
                 f"Stores {b['storage'] / ag.M3_PER_ACFT:.2f} of {b['V_req'] / ag.M3_PER_ACFT:.2f} ac-ft needed. "
                 f"{b['height_ft']:.1f} ft high, {b['length_ft']:.0f} ft long, base {b['base_ft']:.0f} ft. "
                 f"Fill {b['fill_m3'] * ag.M3_TO_CY:,.0f} cy, cut {b['cut_m3'] * ag.M3_TO_CY:,.0f} cy. "
                 f"{b['orifice_in']:g} in orifice, {b['tile_in']} in tile. "
                 + (f"Centerline on {b['pass_pos'][0]}." if b["pass_pos"][0] else "")),
            ui.p(ui.tags.b("Checks: "), "; ".join(flags) or "OK",
                 style="color:#a32d2d" if flags else "color:#2e7d32"),
        )

    @render.text
    def totals():
        D = designs()
        if not D:
            return "Quantities"
        f = sum(b["fill_m3"] for b in D) * ag.M3_TO_CY
        c = sum(b["cut_m3"] for b in D) * ag.M3_TO_CY
        imp = sum(b["import_m3"] for b in D) * ag.M3_TO_CY
        nflag = sum(1 for b in D if b["flags"] or b.get("overlaps"))
        return (f"{len(D)} WASCOBs: {sum(b['length_ft'] for b in D):,.0f} ft of ridge, fill {f:,.0f} cy, cut {c:,.0f} cy"
                + (f", {imp:,.0f} cy short (import)" if imp > 1 else ", balanced (no haul-in)")
                + (f"  |  {nflag} with checks to look at" if nflag else ""))

    @render.table(index=False, classes="table table-sm table-striped table-hover")
    def table():
        D = designs()
        if not D:
            return pd.DataFrame({"": ["No basins yet: click a flow path on the map."]})
        return basin_rows(D)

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
        yield json.dumps({"type": "FeatureCollection", "features": feats})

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
        edge_pts.set([])
        zoom.set(None)
        ui.notification_show(f"{msg}: {G['field'].area / ag.M2_PER_AC:.2f} ac. {note}", duration=8,
                             type="warning" if note else "message")

    @reactive.effect
    @reactive.event(input.edge_finish)
    def _edge_finish():
        pts = edge_pts.get()
        if len(pts) < 3:
            ui.notification_show("Click at least 3 corners on the map first (click mode: Draw field edge).",
                                 type="warning")
            return
        new_edge(Polygon(pts), "New field edge")

    @reactive.effect
    @reactive.event(input.edge_undo)
    def _edge_undo():
        edge_pts.set(edge_pts.get()[:-1])

    @reactive.effect
    @reactive.event(input.edge_cancel)
    def _edge_cancel():
        edge_pts.set([])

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
        n = len(edge_pts.get())
        s = f"Field {F['field'].area / ag.M2_PER_AC:.2f} ac"
        if F["field"].equals(F["field0"]):
            s += " (photo edge)"
        return s + (f"; drawing: {n} points" if n else "")


app = App(app_ui, server)
