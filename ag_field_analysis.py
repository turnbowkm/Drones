"""
ag_field_analysis.py - Farm field analysis from a drone survey (WebODM orthophoto + elevation).

CROP ON (a growing crop):
  * Plant health survey: vegetation index map (VARI from a normal RGB camera, NDVI / NDRE from
    a multispectral camera) compared with the field average, canopy cover, and scouting points
    (CSV + GPX for a phone) at the weakest patches.
  * Management zones and variable-rate prescription maps (shapefile for the monitor).
CROP OFF (bare soil, residue, after harvest):
  * Soil zones from soil color (darker soil usually = more organic matter) and prescriptions.
  * Weed / volunteer spot-spray map (green plants on bare ground).
BOTH:
  * Terrain: flow paths, drainage areas, gullies (measured from the 3D surface), erosion
    estimate (RUSLE), wet spots.
  * Conservation practice (BMP) recommendations with NRCS practice codes.
  * For every gully / concentrated-flow path, two designs side by side:
      - WASCOB series (NRCS 638, water and sediment control basins with tile outlets): where
        each embankment goes, its height, length, storage, riser orifice and tile size, a 3D
        model of before and after, and a cut / fill table.
      - Grassed waterway (NRCS 412): top width, depth and velocity per reach, profile, cut / fill.
    The designed surfaces are exported as GeoTIFF, LandXML (machine control) and a 3D mesh (.ply).

With a crop on, the drone surface is the top of the crop, so the terrain comes from USGS lidar
(bare ground, free, fetched automatically for most of the US). USGS lidar also covers the land
around the field, so drainage areas include water that comes from the neighbors. 10-year
rainfall comes from NOAA Atlas 14 (also automatic). Downloads are saved and reused.

DESIGNS ARE PRELIMINARY: they size and place the practices and estimate quantities. Have them
checked and staked by NRCS or a licensed engineer before building (and before applying for
cost share). Call 811 before digging.

    pip install numpy scipy rasterio shapely pyproj matplotlib requests "laspy[lazrs]"
    python ag_field_analysis.py
"""
import os
import sys
import io
import re
import json
import math
import heapq
import struct
import textwrap
from datetime import date
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import rasterio
import laspy
import shapely
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from rasterio import features as rio_features
from scipy import ndimage as ndi
from shapely.geometry import shape, box, Point, LineString, mapping
from shapely.geometry.polygon import orient
from shapely.ops import transform as shp_transform
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams["text.parse_math"] = False


# ==========================================
# CONFIGURATION (EDIT AS NEEDED)
# ==========================================
def find_input(directory, prefix, names):
    """First existing {prefix}-{name} in directory; else the first candidate (so errors show a path)."""
    paths = [os.path.join(directory, f"{prefix}-{n}") for n in names]
    return next((p for p in paths if os.path.isfile(p)), paths[0])


def is_elevation(path):
    """True for a real elevation raster (one band of heights). False for a colored picture of one,
    e.g. a DTM saved from the WebODM map as an RGB(A) image: its pixel values are colors, not heights."""
    try:
        with rasterio.open(path) as src:
            ci = src.colorinterp
            rgb = src.count >= 3 and {"red", "green", "blue"} <= {c.name for c in ci[:4]}
            return not rgb and src.dtypes[0] not in ("uint8", "int8")
    except Exception:
        return False


def find_dem(directory, prefix, names=("dtm.tif", "dsm.tif")):
    """First {prefix}-{name} that is a real elevation raster (skips colored DTM/DSM pictures)."""
    paths = [os.path.join(directory, f"{prefix}-{n}") for n in names]
    found = [p for p in paths if os.path.isfile(p)]
    for p in found:
        if is_elevation(p):
            return p
        print(f"WARNING: {os.path.basename(p)} is a colored image, not elevations: skipped. Download the "
              "elevation GeoTIFF (WebODM: Download Assets > Terrain / Surface Model GeoTIFF).", file=sys.stderr)
    return found[0] if found else paths[0]


# Where the WebODM files are. On a server (e.g. Posit Connect) set the environment variables WASCOB_DATA_DIR and
# WASCOB_PREFIX, or put the files in a "data" folder next to this script.
_HERE = os.path.dirname(os.path.abspath(__file__))
DOWNLOADS_DIR = (os.environ.get("WASCOB_DATA_DIR")
                 or (os.path.join(_HERE, "data") if os.path.isdir(os.path.join(_HERE, "data"))
                     else r"C:\Users\Kevin\Downloads\Drones"))
TASK_PREFIX = os.environ.get("WASCOB_PREFIX", "Astor-Lane-11-14-2025")
FIELD_NAME = "Field 1"
CROP_NAME = "Corn"
ORTHO_PATH = find_input(DOWNLOADS_DIR, TASK_PREFIX, ["orthophoto.tif"])
DEM_PATH = find_dem(DOWNLOADS_DIR, TASK_PREFIX)   # dtm.tif if WebODM made one
FIELD_GEOJSON = None      # Field boundary (lon/lat GeoJSON, e.g. from FSA / the county GIS); None = whole mapped area
OUT_DIR = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-field")

CROP_STATE = "auto"       # "on" (growing crop), "off" (bare / residue) or "auto" (from how green the field is)
CROP_ON_COVER = 0.30      # auto: crop on when more than this share of the field is green

# Multispectral camera: 1-based band numbers in the orthophoto, e.g. Mavic 3M as processed by WebODM:
# {"green": 1, "red": 2, "rededge": 3, "nir": 4}. None = normal RGB camera (bands 1, 2, 3).
BANDS = None

# ---- PLANT HEALTH / ZONES / PRESCRIPTIONS ----
ANALYSIS_CELL_M = 0.25    # Imagery is averaged to this cell size for the indices
HEALTH_CELL_M = 1.0       # Plant health map cell
SCOUT_MIN_AREA_M2 = 150   # Weak patches bigger than this get a scouting point
MAX_SCOUT_POINTS = 25
ZONE_CELL_M = 10.0        # Management zone / prescription cell (match your applicator width)
N_ZONES = 3
# Rates per zone, zone 1 = weakest crop (crop on) or lightest, most eroded soil (crop off).
PRESCRIPTIONS_CROP_ON = [
    {"name": "N sidedress", "product": "UAN 28%", "units": "gal/ac", "rates": [40, 35, 30]},
]
PRESCRIPTIONS_CROP_OFF = [
    # Cover crop for southern Illinois: cereal rye, drilled. Most seed on the light, eroded zone 1 for more cover.
    # Seed after harvest, ideally by early November (rye still establishes into mid-November down south);
    # add 5-10 lb/ac crimson clover ahead of corn if you want a legume.
    {"name": "Cover crop seeding rate", "product": "Cereal rye (drilled)", "units": "lb/ac", "rates": [70, 60, 50]},
]
SPOT_SPRAY = {"product": "Burndown herbicide", "units": "gal/ac", "rate": 15}   # crop off: green plants
SPRAY_CELL_M = 3.0        # Spray section width
WEED_MIN_COVER = 0.01     # A spray cell is sprayed when this share of it is green

# ---- TERRAIN / HYDROLOGY ----
USE_USGS_LIDAR = True     # Download USGS lidar of the field and the land around it (US only, free)
USGS_FOR_ANALYSIS = False # False: every design and number uses the drone terrain only; the USGS lidar is drawn
                          # for reference. True: also use it under a crop and to fill in beyond the flight
BASIN_WINDOW_PADS_M = (40.0, 160.0, 400.0)   # margin around a basin's catchment it is designed in; widened
                                             # when its pool reaches the window edge
WATERSHED_BUFFER_M = 300  # Land around the field included for drainage areas (needs USGS lidar)
HYDRO_CELL_M = None       # Terrain grid; None = 1 m, coarser for very big areas
TALL_OBJECT_M = 1.0       # DSM: things this much taller than their surroundings (trees, buildings) are removed
CHANNEL_MIN_AC = 1.0      # Flow paths draining at least this much are concentrated flow
HEADWATER_MIN_AC = 0.1    # Each flow path is drawn on up toward its headwaters, until less than this drains to it
GULLY_MIN_DEPTH_FT = 0.4  # A flow path cut this deep into the surface is a gully
GULLY_MIN_LEN_FT = 40
GULLY_WINDOW_M = 9.0      # Gullies narrower than this are measured (wider swales are terrain)
CONCENTRATED_MIN_AC = 5.0 # Flow paths draining this much get a practice even with no gully yet

# ---- RAINFALL / RUNOFF ----
RAIN_10YR_24HR_IN = None  # None = NOAA Atlas 14 for the field (automatic); or e.g. 4.6
OFFLINE = os.environ.get("WASCOB_OFFLINE") == "1"   # True: no downloads (USGS lidar, NOAA rainfall)
CURVE_NUMBER = 81         # Runoff curve number: row crop, hydrologic soil group B ~78, C ~85, D ~89
RUNOFF_C = 0.40           # Rational-method runoff coefficient (waterway peak flow)

# ---- EROSION (RUSLE) ----
RUSLE_R = 200             # Rainfall erosivity (southern IL ~200-230, central IL ~170-190, see RUSLE2 / NRCS)
RUSLE_K = 0.32            # Soil erodibility (silt loam ~0.3-0.4; from the soil survey)
RUSLE_C = 0.25            # Cover-management (conventional till corn/soy ~0.3-0.4, no-till ~0.1)
RUSLE_P = 1.0             # Support practice (up/down hill 1.0, contour ~0.6)
SOIL_LOSS_T = 5.0         # Tolerable soil loss, tons/ac/yr

# ---- WASCOB (NRCS 638) - check your state's 638 standard ----
# Basin (ridge) types, as in the Illinois NRCS basin design tool (ILSS01):
#   broad     - broad base: front and back slopes farmable, the whole ridge is cropped over. No land out of
#               production, but the most fill, and a long, steeper downhill slope (watch sheet/rill erosion there).
#   grassback - farmable front slope, steep grassed back slope: less fill, a strip of grass behind the ridge.
#   narrow    - narrow base: both slopes steep and grassed (mowed, not farmed): least fill and footprint, the
#               ridge is taken out of production.
# Slopes are H:V. NRCS 638: front + back together at least WASCOB_MIN_COMBINED_SLOPE, neither steeper than
# WASCOB_STEEPEST_SLOPE, and farmed slopes no steeper than WASCOB_FARMABLE_SLOPE. Check your state's 638 standard.
WASCOB_TYPES = {
    "broad":     {"label": "Broad base",  "front": 6.0, "back": 6.0, "top_ft": 3.0, "grass": "none"},
    "grassback": {"label": "Grass back",  "front": 6.0, "back": 2.5, "top_ft": 3.0, "grass": "back"},
    "narrow":    {"label": "Narrow base", "front": 2.5, "back": 2.5, "top_ft": 4.0, "grass": "all"},
}
WASCOB_TYPE = "auto"      # "broad", "grassback", "narrow", or "auto": the first in WASCOB_TYPE_ORDER that fits the site
WASCOB_TYPE_ORDER = ("broad", "grassback", "narrow")   # (balanced earthwork, full storage, slopes reach the ground)
WASCOB_MIN_COMBINED_SLOPE = 5.0
# NRCS 638 (Oct 2017): minimum top width by settled fill height (Table 1), height limit, settlement, cutoff
WASCOB_TOP_WIDTH_638 = ((5.0, 3.0), (10.0, 6.0), (15.0, 8.0))   # (fill height up to ft, top width at least ft)
WASCOB_MAX_HEIGHT_638_FT = 15.0   # Settled height at the centerline, from natural ground
SETTLEMENT_MIN_638 = 0.05         # Built at least 5% over the design height
CUTOFF_WATER_FT = 3.0             # Ridge holding more than this depth of water needs a foundation cutoff (CPS 378)
CUTOFF_BOTTOM_FT = 4.0            # Cutoff trench: bottom width, depth and side slope (planning size; set by the
CUTOFF_DEPTH_FT = 3.0             # soils investigation)
CUTOFF_SIDE = 1.0
RISER_MAX_FROM_TOE_M = 5.0        # The riser goes at the lowest spot within this far of the berm's upstream toe
RISER_NEAR_BERM_PER_M = 0.02      # ...favouring spots near the berm: one 1 m further out must be 2 cm lower
WASCOB_STEEPEST_SLOPE = 2.0
WASCOB_FARMABLE_SLOPE = 5.0

# ---- PLANTER PASSES ----
# Passes are PLANTER_WIDTH_FT wide, parallel to a field edge, and the outer edge of the first pass is that field
# edge. WASCOB ridges are laid parallel to the passes with their centerline on a pass center (the planter
# straddles the ridge) or on a pass boundary (one pass half on the front slope, the next half on the back slope).
PLANTER_WIDTH_FT = 30.0       # e.g. 12 rows x 30 in
PASS_DIRECTION_DEG = 0.0      # bearing of the passes, degrees clockwise from north; None = auto (see below)
ALIGN_WASCOBS_TO_PASSES = True
PASS_EDGE_MAX_ANGLE = 35.0    # auto: use the long straight field edge closest to across-the-flow within this angle
WASCOB_FREEBOARD_FT = 1.0
WASCOB_MAX_FILL_FT = 8.0  # Taller than this is flagged (638 allows up to 15 ft)
WASCOB_TARGET_FILL_FT = 5.0  # Basins are spaced so embankments are about this tall
WASCOB_MIN_AC = 1.5       # No basin where less than this drains to it
WASCOB_MAX_AC = 40.0      # More than this to one basin: waterway recommended instead
SETTLEMENT = 0.10         # Fill is built 10% higher than the settled design
SHRINK = 0.20             # Compacted fill needs 20% more cut
BORROW_DEPTH_FT = 1.0     # Fill is borrowed from the basin floor, this deep
BORROW_MAX_DEPTH_FT = 3.0 # ...or up to this deep when the floor is small (cut always supplies all the fill: no haul-in)
BORROW_SIDE_SLOPE = 10.0  # H:V. Borrow areas are smooth, shallow dishes: depth rises from 0 at their edge at this slope
SEDIMENT_YEARS = 10       # Basin also stores this many years of sediment
SEDIMENT_DELIVERY = 0.3   # Share of eroded soil that reaches the basin
DRAIN_HOURS = 24          # Tile outlet empties the basin in about this long
TILE_GRADE = 0.005        # Outlet tile grade (ft/ft) assumed when one basin is designed on its own
TILE_N = 0.015            # Manning n of the tile
TILE_MIN_GRADE = 0.002    # Tile is laid at least this steep (ft/ft) all the way to its outlet
TILE_MIN_COVER_FT = 2.5   # ...and at least this deep under the finished ground (berms built, borrow dug)
TILE_MAX_DEPTH_FT = 10.0  # ...but never deeper than this below the existing ground (the realistic trenching limit)
TILE_FILL_TOP_FT = 6.0    # Where the tile can't get its cover at grade, a low ridge of fill goes over it: top width
TILE_FILL_SIDE = 8.0      # ...and side slopes (H:V, flat enough to farm across)
TILE_FILL_MAX_FT = 3.0    # More fill than this over the tile is flagged (reroute it, or find a lower outlet)
TILE_OUTLET_SEARCH_M = 150.0  # Past the field edge, how far down the drainage way to look for the tile outlet
TILE_OUTLET_DATA_M = 10.0     # The outlet counts as checked when the drone terrain runs this far past the field edge
TILE_OUTLET_ABOVE_FT = 0.5    # The outlet pipe empties this far above the channel / ditch bottom (free outfall)
TILE_OUTLET_PIPE_FT = 20.0    # Rigid outlet pipe at the end (may come out of the bank with little cover)
TILE_OUTLET_MAX_DROP_FT = 6.0 # Lowest the outlet may be set below the ground there (needs a ditch / channel that deep)
RISER_HEIGHT_FT = 2.0     # Inlet riser stands this far above the basin floor
WASCOB_TIE_IN_FT = 10.0   # A ridge ends this far past where the ground rises out of the water (or where the
                          # ground reaches its top, if sooner): no long freeboard-only berm over dry ground
EDGE_SETBACK_M = 15.0     # Lowest basin at least this far inside the field edge
SEAM_BLEND_M = 6.0        # Drone terrain is blended into the USGS lidar over this distance where the drone data ends
SPLIT_BRANCHES = True     # A WASCOB whose ridge crosses two branches of the flow path is replaced by one smaller
                          # basin on each branch, upstream where they are apart, when that costs less

# ---- COST ESTIMATE (installed, contractor prices; set these to local prices) ----
COST_EARTH_USD_CY = 3.50       # WASCOB embankment: borrow, carry, place and compact, per cy of fill
COST_WW_EARTH_USD_CY = 2.50    # Waterway shaping, per cy of cut
COST_RISER_USD = 900.0         # Tile inlet riser with orifice plate, each WASCOB
COST_TILE_USD_FT = {4: 3.0, 5: 3.5, 6: 4.5, 8: 7.0, 10: 10.0, 12: 14.0, 15: 20.0, 18: 28.0, 24: 45.0,
                    30: 65.0, 36: 90.0}   # Outlet tile, installed, per ft by diameter (in)
COST_CUTOFF_USD_CY = 4.00      # Foundation cutoff trench: dig and backfill with compacted fill, per cy
COST_SEED_USD_AC = 650.0       # Seedbed, seed and mulch: grassed WASCOB slopes and waterways
COST_MOBILIZATION_USD = 1500.0 # Equipment to the field and back, once per system

# ---- GRASSED WATERWAY (NRCS 412) ----
WW_START_AC = 1.0         # Waterway starts where this much drains to the flow path
WW_PERMISSIBLE_V = 5.0    # ft/s for a good sod on erosion-resistant soil (4.0 on easily eroded soil)
WW_RETARD_STABILITY = "D"  # Grass retardance class for the velocity check (short, just mowed / early spring)
WW_RETARD_CAPACITY = "C"   # ...and for the depth check (tall grass): Manning n from the class and V x R
                           # (Temple et al. 1987, USDA Ag. Handbook 667, as in NRCS EFH ch. 7 and IL ILSS02)
WW_RETARD_CI = {"A": 10.0, "B": 7.643, "C": 5.601, "D": 4.436, "E": 2.876}   # retardance curve index
WW_FREEBOARD_FT = 0.3
WW_MIN_TOP_FT = 10
WW_MAX_TOP_FT = 100
WW_SHAPE = "parabolic"    # Channel shape: "parabolic" or "trapezoid"
WW_SIDE_SLOPE = 8.0       # Channel sides no steeper than this, H:V: a trapezoid's side slopes, or a parabola's slope at
                          # its edge (its steepest). Wide and flat spreads the flow out: shallow, slow, no gully, and
                          # equipment can cross (NRCS 412: 2:1 or flatter; 4:1 or flatter to cross)
WW_MIN_BOTTOM_FT = 4      # Trapezoid: narrowest bottom width tried
WW_REACH_M = 100          # Design reach length
WW_TIE_M = 3.0            # Shaping blends into the field over at least this distance...
WW_TIE_SLOPE = 10.0       # ...and wide enough that the blend is no steeper than this (H:V), eased at both ends
WW_SPREAD_MAX_FT = 0.3    # Extra cut is spread (or missing fill borrowed) in a band beside the waterway, at most this
                          # thick, so cut and fill balance: nothing hauled in or out
WW_SECTION_EVERY_FT = 100 # Waterway cross section spacing
WW_LINE_SMOOTH_M = 6.0    # Waterway centerline smoothing (Gaussian sigma): long, easy bends
WW_JUNCTION_BLEND_M = 40.0  # A branch's bottom eases down to the channel it joins over this distance

OUT_PDF = os.path.join(OUT_DIR, "field_report.pdf")

# ---- constants / style ----
NAVY = "#1B365D"
BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
WATER_LIGHT = "#b0cef2"   # water in profiles: solid, so it never blends with the cut into purple
SEQ_BLUE = ["#cce3fd", "#7fb4f2", "#3b82d6", "#1d5fb3", "#0e3d7e"]
SEQ_ORANGE = ["#fde3cc", "#f9b98a", "#f47230", "#c4501a", "#7d2e08"]
DIVERGING = LinearSegmentedColormap.from_list("div", ["#a32d2d", "#f18a59", "#efefef", "#519ced", "#0f4a96"])
CUTFILL = LinearSegmentedColormap.from_list("cf", ["#a32d2d", "#f18a59", "#efefef", "#519ced", "#0f4a96"])
M_TO_FT = 3.28084
M2_PER_AC = 4046.856
M3_TO_CY = 1.307951
M3_PER_ACFT = 1233.48
FT3_PER_M3 = 35.3147
USGS_INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
USGS_BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
NOAA_PFDS = ("https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv?lat={lat:.4f}&lon={lon:.4f}"
             "&data=depth&units=english&series=pds")
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "ag-field-analysis/1.0"
NOTES = []                # warnings collected for the report


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)
    NOTES.append(msg)


def out(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def cache(name):
    d = out("cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


# ==========================================
# IMAGERY
# ==========================================
def read_ortho():
    """Orthophoto averaged to the analysis cell: bands (0-1), transform, crs, valid mask."""
    with rasterio.open(ORTHO_PATH) as raw:
        src = raw
        if raw.crs is not None and raw.crs.is_geographic:
            # Lat/lon orthophoto (e.g. re-exported in EPSG:4326): the analysis works in meters,
            # so read it through its local UTM zone.
            from rasterio.vrt import WarpedVRT
            lon0, lat0 = rasterio.warp.transform(raw.crs, "EPSG:4326",
                                                 [(raw.bounds.left + raw.bounds.right) / 2],
                                                 [(raw.bounds.bottom + raw.bounds.top) / 2])
            epsg = (32600 if lat0[0] >= 0 else 32700) + int((lon0[0] + 180) // 6) + 1
            print(f"  orthophoto is in {raw.crs}; reprojecting to EPSG:{epsg} (UTM, meters)")
            src = WarpedVRT(raw, crs=f"EPSG:{epsg}", resampling=Resampling.bilinear)
        cell = ANALYSIS_CELL_M
        area_px = (src.width * abs(src.transform.a)) * (src.height * abs(src.transform.e)) / cell ** 2
        if area_px > 9e6:                                  # keep memory reasonable on big fields
            cell = math.sqrt(area_px * cell ** 2 / 9e6)
        f = max(1.0, cell / abs(src.transform.a))
        h, w = max(1, int(round(src.height / f))), max(1, int(round(src.width / f)))
        data = src.read(out_shape=(src.count, h, w), resampling=Resampling.average).astype(np.float32)
        tr = src.transform * Affine.scale(src.width / w, src.height / h)
        mask = src.read_masks(1, out_shape=(h, w), resampling=Resampling.nearest) > 0
        scale = {"uint8": 255.0, "uint16": 65535.0}.get(src.dtypes[0], 1.0)
        crs = src.crs
        count = src.count
        if src is not raw:
            src.close()
    data /= scale
    if BANDS:
        b = {k: data[v - 1] for k, v in BANDS.items()}
    else:
        if count < 3:
            sys.exit("ERROR: the orthophoto needs red, green and blue bands (or set BANDS).")
        b = {"red": data[0], "green": data[1], "blue": data[2]}
        mask &= (data[:3].sum(axis=0) > 0.02)                # black no-data edges
    return {"bands": b, "tr": tr, "crs": crs, "mask": mask, "cell": abs(tr.a), "shape": (h, w)}


def indices(b):
    """Vegetation indices. Returns (health index, its name, green-plant mask, extra dict)."""
    extra = {}
    if "nir" in b and "red" in b:
        nir, red = b["nir"], b["red"]
        ndvi = (nir - red) / np.maximum(nir + red, 1e-6)
        if "rededge" in b:
            extra["NDRE"] = (nir - b["rededge"]) / np.maximum(nir + b["rededge"], 1e-6)
        return ndvi, "NDVI", ndvi > 0.35, extra
    R, G, B = b["red"], b["green"], b["blue"]
    s = R + G + B + 1e-6
    exg = (2 * G - R - B) / s                              # excess green on chromatic coordinates
    den = G + R - B
    vari = np.where(np.abs(den) > 0.02, (G - R) / np.where(np.abs(den) > 0.02, den, 1), np.nan)
    extra["ExG"] = exg
    return np.clip(vari, -1, 1), "VARI", exg > 0.05, extra


def block_mean(a, valid, f):
    """Mean of valid cells in f x f blocks (f integer). Returns (mean, valid fraction)."""
    h, w = a.shape
    H, W = h // f * f, w // f * f
    a2 = np.where(valid, np.nan_to_num(a), 0)[:H, :W].reshape(H // f, f, W // f, f)
    v2 = valid[:H, :W].reshape(H // f, f, W // f, f)
    n = v2.sum(axis=(1, 3))
    return np.where(n > 0, a2.sum(axis=(1, 3)) / np.maximum(n, 1), np.nan), n / (f * f)


def field_polygon(O):
    if FIELD_GEOJSON:
        with open(FIELD_GEOJSON) as fh:
            gj = json.load(fh)
        feats = gj.get("features", [gj]) if isinstance(gj, dict) else gj
        geom = shapely.union_all([shape(ft.get("geometry", ft)) for ft in feats])
        b = geom.bounds
        if abs(b[0]) <= 180 and abs(b[1]) <= 90:
            geom = shp_transform(Transformer.from_crs("EPSG:4326", O["crs"], always_xy=True).transform, geom)
        return shapely.force_2d(geom).buffer(0)
    f = max(1, int(round(2.0 / O["cell"])))
    m = O["mask"][::f, ::f].astype(np.uint8)
    tr = O["tr"] * Affine.scale(f, f)
    polys = [shape(g) for g, v in rio_features.shapes(m, mask=m > 0, transform=tr) if v == 1]
    if not polys:
        sys.exit("ERROR: the orthophoto has no valid (non-black, non-transparent) pixels.")
    return max(polys, key=lambda p: p.area).buffer(-2).simplify(1.0).buffer(0)


def rasterize(geom, tr, shp):
    if geom is None or geom.is_empty:
        return np.zeros(shp, bool)
    return rio_features.rasterize([(geom, 1)], out_shape=shp, transform=tr, fill=0).astype(bool)


# ==========================================
# FILE WRITERS (shapefile, GPX, LandXML, PLY, GeoTIFF)
# ==========================================
WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
             'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def write_shapefile(path, polygons, records, fields):
    """Polygon shapefile in lon/lat (WGS84). fields: [(name, 'N'|'C', size, decimals)]."""
    base = os.path.splitext(path)[0]
    recs = []
    for poly in polygons:
        parts = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
        rings = []
        for p in parts:
            p = orient(p, sign=-1.0)                         # shapefile: outer rings clockwise
            rings.append(list(p.exterior.coords))
            rings += [list(r.coords) for r in p.interiors]
        pts = [c for r in rings for c in r]
        starts = np.cumsum([0] + [len(r) for r in rings[:-1]]).tolist()
        xs, ys = [c[0] for c in pts], [c[1] for c in pts]
        content = struct.pack("<i4d2i", 5, min(xs), min(ys), max(xs), max(ys), len(rings), len(pts))
        content += struct.pack(f"<{len(starts)}i", *starts)
        content += b"".join(struct.pack("<2d", x, y) for x, y in zip(xs, ys))
        recs.append(content)
    allb = shapely.union_all(polygons).bounds if polygons else (0, 0, 0, 0)

    def header(length_bytes):
        return (struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length_bytes // 2) + struct.pack("<2i", 1000, 5)
                + struct.pack("<4d", *allb) + struct.pack("<4d", 0, 0, 0, 0))
    shp_len = 100 + sum(8 + len(c) for c in recs)
    with open(base + ".shp", "wb") as f:
        f.write(header(shp_len))
        for i, c in enumerate(recs):
            f.write(struct.pack(">2i", i + 1, len(c) // 2) + c)
    with open(base + ".shx", "wb") as f:
        f.write(header(100 + 8 * len(recs)))
        off = 100
        for c in recs:
            f.write(struct.pack(">2i", off // 2, len(c) // 2))
            off += 8 + len(c)
    rec_len = 1 + sum(fl[2] for fl in fields)
    today = date.today()
    with open(base + ".dbf", "wb") as f:
        f.write(struct.pack("<4BIHH20x", 3, today.year - 1900, today.month, today.day, len(records),
                            32 + 32 * len(fields) + 1, rec_len))
        for name, typ, size, dec in fields:
            f.write(struct.pack("<11sc4xBB14x", name.encode()[:10], typ.encode(), size, dec))
        f.write(b"\r")
        for r in records:
            f.write(b" ")
            for (name, typ, size, dec), v in zip(fields, r):
                s = (f"{v:.{dec}f}" if typ == "N" else str(v))[:size]
                f.write((s.rjust(size) if typ == "N" else s.ljust(size)).encode("latin-1", "replace"))
        f.write(b"\x1a")
    with open(base + ".prj", "w") as f:
        f.write(WGS84_PRJ)


def write_gpx(path, points):
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="ag_field_analysis" '
                'xmlns="http://www.topografix.com/GPX/1/1">\n')
        for p in points:
            f.write(f'  <wpt lat="{p["lat"]:.7f}" lon="{p["lon"]:.7f}"><name>{p["id"]}</name>'
                    f'<desc>{p["desc"]}</desc></wpt>\n')
        f.write("</gpx>\n")


def write_geotiff(path, arr, tr, crs, nodata=-9999.0):
    a = np.where(np.isfinite(arr), arr, nodata).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                       dtype="float32", crs=crs, transform=tr, nodata=nodata, compress="deflate") as dst:
        dst.write(a, 1)


def grid_tin(z, x0, y1, cell, rows, cols):
    """Points and triangles of a grid surface window (NaN cells left out)."""
    sub = z[rows, cols]
    ny, nx = sub.shape
    ids = -np.ones((ny, nx), np.int64)
    ok = np.isfinite(sub)
    ids[ok] = np.arange(ok.sum())
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    X = x0 + (cols.start + jj[ok] + 0.5) * cell
    Y = y1 - (rows.start + ii[ok] + 0.5) * cell
    pts = np.column_stack((X, Y, sub[ok]))
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    t1 = np.stack((a, c, b), -1).reshape(-1, 3)
    t2 = np.stack((b, c, d), -1).reshape(-1, 3)
    tris = np.vstack((t1, t2))
    return pts, tris[(tris >= 0).all(axis=1)]


def write_landxml(path, name, pts, tris, epsg):
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2" version="1.2" date="{date.today()}" time="00:00:00">\n'
                '  <Units><Metric linearUnit="meter" areaUnit="squareMeter" volumeUnit="cubicMeter" '
                'angularUnit="decimal degrees" temperatureUnit="celsius" pressureUnit="milliBars"/></Units>\n'
                + (f'  <CoordinateSystem epsgCode="{epsg}"/>\n' if epsg else "")
                + f'  <Surfaces>\n    <Surface name="{name}">\n      <Definition surfType="TIN">\n        <Pnts>\n')
        for k, (x, y, zz) in enumerate(pts):
            f.write(f'          <P id="{k + 1}">{y:.3f} {x:.3f} {zz:.3f}</P>\n')   # northing easting elevation
        f.write("        </Pnts>\n        <Faces>\n")
        for a, b, c in tris + 1:
            f.write(f"          <F>{a} {b} {c}</F>\n")
        f.write("        </Faces>\n      </Definition>\n    </Surface>\n  </Surfaces>\n</LandXML>\n")


def write_ply(path, pts, tris, colors, ve=1.0):
    """Binary PLY mesh with vertex colors, in local coordinates (origin in a comment)."""
    o = pts.min(axis=0)
    v = (pts - o) * [1, 1, ve]
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\ncomment origin_easting {o[0]:.3f} "
                 f"origin_northing {o[1]:.3f} origin_elevation {o[2]:.3f} vertical_exaggeration {ve}\n"
                 f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 f"element face {len(tris)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        vd = np.zeros(len(v), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        vd["x"], vd["y"], vd["z"] = v[:, 0], v[:, 1], v[:, 2]
        c = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
        vd["r"], vd["g"], vd["b"] = c[:, 0], c[:, 1], c[:, 2]
        f.write(vd.tobytes())
        fd = np.zeros(len(tris), dtype=[("n", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
        fd["n"] = 3
        fd["a"], fd["b"], fd["c"] = tris[:, 0], tris[:, 1], tris[:, 2]
        f.write(fd.tobytes())


# ==========================================
# PUBLIC DATA (cached): USGS lidar ground, NOAA rainfall
# ==========================================
def get_bytes(url, timeout=120):
    r = HTTP.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def usgs_projects(lon, lat):
    p = cache("usgs_lidar_index.geojson")
    if not os.path.isfile(p):
        print("Downloading the USGS lidar index...")
        with open(p, "wb") as f:
            f.write(get_bytes(USGS_INDEX))
    with open(p) as f:
        gj = json.load(f)
    pt, outp = Point(lon, lat), []
    for ft in gj["features"]:
        if shape(ft["geometry"]).contains(pt):
            name = ft["properties"]["name"]
            yrs = re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", name)
            outp.append((int(yrs[0]) if yrs else 0, name))
    return sorted(outp, reverse=True)


def ept_ground(name, bbox, spacing=1.0):
    """Ground points (class 2) of a USGS EPT project inside bbox (EPSG:3857), read only down to the
    octree level that gives about `spacing` m between points (so big areas stay small)."""
    base = f"{USGS_BUCKET}/{name}"
    info = json.loads(get_bytes(f"{base}/ept.json", 60))
    B, span = info["bounds"], info.get("span", 128)
    width = B[3] - B[0]
    dmax = max(0, int(math.ceil(math.log2(width / span / spacing))))
    q = box(*bbox)

    def node_box(key):
        d, x, y, _ = map(int, key.split("-"))
        sz = width / 2 ** d
        return box(B[0] + x * sz, B[1] + y * sz, B[0] + (x + 1) * sz, B[1] + (y + 1) * sz)

    tiles, todo = [], ["0-0-0-0"]
    while todo:
        for key, n in json.loads(get_bytes(f"{base}/ept-hierarchy/{todo.pop()}.json", 60)).items():
            if n == 0 or int(key.split("-")[0]) > dmax or not node_box(key).intersects(q):
                continue
            (todo if n == -1 else tiles).append(key)

    def tile(key):
        las = laspy.read(io.BytesIO(get_bytes(f"{base}/ept-data/{key}.laz")))
        x, y, c = np.asarray(las.x), np.asarray(las.y), np.asarray(las.classification)
        m = (c == 2) & (x >= bbox[0]) & (x <= bbox[2]) & (y >= bbox[1]) & (y <= bbox[3])
        return np.column_stack((x[m], y[m], np.asarray(las.z)[m]))

    print(f"Downloading USGS lidar {name} ({len(tiles)} tiles)...")
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(tile, tiles))
    return np.vstack(parts) if parts else np.empty((0, 3))


def usgs_ground(bounds, crs, lat, lon):
    """USGS lidar ground points in `bounds` (crs), as (xyz in crs, project name) or (None, reason)."""
    key = f"{lat:.4f}_{lon:.4f}_{int(bounds[2] - bounds[0])}"
    try:
        projects = usgs_projects(lon, lat)
    except Exception as e:
        return None, f"USGS lidar index not available ({type(e).__name__})"
    if not projects:
        return None, "no USGS lidar covers this field"
    to_web = Transformer.from_crs(crs, "EPSG:3857", always_xy=True)
    xs, ys = to_web.transform([bounds[0], bounds[2], bounds[2], bounds[0]], [bounds[1], bounds[1], bounds[3], bounds[3]])
    bbox = (min(xs), min(ys), max(xs), max(ys))
    for year, name in projects:
        p = cache(f"usgs_ground_{name}_{key}.npy")
        if os.path.isfile(p):
            xyz = np.load(p)
        else:
            try:
                xyz = ept_ground(name, bbox)
            except Exception as e:
                print(f"WARNING: USGS lidar {name} failed: {e}", file=sys.stderr)
                continue
            np.save(p, xyz)
        if len(xyz) < 1000:
            continue
        X, Y = Transformer.from_crs("EPSG:3857", crs, always_xy=True).transform(xyz[:, 0], xyz[:, 1])
        return np.column_stack((X, Y, xyz[:, 2])), name
    return None, "USGS lidar download failed or has no ground points here"


def rain_depths(lat, lon):
    """10-year depths (inches) by duration (minutes) from NOAA Atlas 14. Returns (dict, source)."""
    p = cache(f"noaa_atlas14_{lat:.3f}_{lon:.3f}.json")
    d = None
    if os.path.isfile(p):
        with open(p) as f:
            d = {int(k): v for k, v in json.load(f).items()}
    elif not OFFLINE:
        try:
            print("Downloading 10-year rainfall from NOAA Atlas 14...")
            txt = get_bytes(NOAA_PFDS.format(lat=lat, lon=lon), 60).decode("utf-8", "ignore")
            aris, d = None, {}
            for line in txt.splitlines():
                parts = [s.strip() for s in line.split(",")]
                if aris is None and "ARI" in line and len(parts) > 5:
                    aris = [float(s) for s in parts[1:] if re.fullmatch(r"\d+(\.\d+)?", s)]
                m = re.match(r"(\d+)-(min|hr|day):?$", parts[0])
                if aris and m and len(parts) > len(aris):
                    mins = int(m.group(1)) * {"min": 1, "hr": 60, "day": 1440}[m.group(2)]
                    vals = [float(s) for s in parts[1:] if re.fullmatch(r"\d+(\.\d+)?", s)]
                    if mins not in d and len(vals) >= len(aris) and 10.0 in aris:
                        d[mins] = vals[aris.index(10.0)]
            if 1440 not in d:
                raise ValueError("no 24-hour value in the NOAA answer")
            with open(p, "w") as f:
                json.dump(d, f)
        except Exception as e:
            print(f"WARNING: NOAA Atlas 14 rainfall not available ({e})", file=sys.stderr)
            d = None
    if RAIN_10YR_24HR_IN:
        p24 = float(RAIN_10YR_24HR_IN)
        if d:
            return {k: v * p24 / d[1440] for k, v in d.items()}, f"{p24:.2f} in (entered), NOAA Atlas 14 shape"
        return {t: p24 * (t / 1440) ** 0.31 for t in (5, 10, 15, 30, 60, 120, 180, 360, 720, 1440)}, f"{p24:.2f} in (entered)"
    if d:
        return d, f"NOAA Atlas 14: {d[1440]:.2f} in"
    p24 = 4.5
    warn(f"10-year 24-hour rainfall not found: using {p24} in. Set RAIN_10YR_24HR_IN from NOAA Atlas 14 "
         "(hdsc.nws.noaa.gov) for real designs.")
    return {t: p24 * (t / 1440) ** 0.31 for t in (5, 10, 15, 30, 60, 120, 180, 360, 720, 1440)}, f"{p24} in (assumed!)"


def depth_at(depths, minutes):
    k = np.array(sorted(depths))
    v = np.array([depths[i] for i in k])
    return float(np.exp(np.interp(np.log(max(minutes, k[0])), np.log(k), np.log(v))))


# ==========================================
# TERRAIN
# ==========================================
def fill_nearest(a):
    bad = ~np.isfinite(a)
    if not bad.any() or bad.all():
        return a
    idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def inpaint(a, holes, iters=60):
    """Smoothly fill `holes` (bool) from the surrounding surface."""
    z = fill_nearest(np.where(holes, np.nan, a))
    for _ in range(iters):
        z[holes] = ndi.uniform_filter(z, 3)[holes]
    return z


def remove_tall(z, cell):
    """Take trees, buildings and equipment out of a DSM (things much taller than their surroundings)."""
    zf = fill_nearest(z)
    w = max(3, int(15 / cell) | 1)
    base = ndi.grey_opening(zf, size=(w, w))
    tall = (zf - base > TALL_OBJECT_M) & np.isfinite(z)
    tall = ndi.binary_dilation(tall, iterations=max(1, int(1.0 / cell)))
    if tall.any():
        z = np.where(tall, inpaint(zf, tall), z)
    return z, tall


def build_terrain(field, O, state, lat, lon):
    """Terrain grid: drone surface where it is bare ground, USGS lidar ground under a crop and
    around the field. Returns dict with z, transform, cell and notes."""
    with rasterio.open(DEM_PATH) as src:
        db = rasterio.warp.transform_bounds(src.crs, O["crs"], *src.bounds)
        is_dtm = "dtm" in os.path.basename(DEM_PATH).lower()
        cell = HYDRO_CELL_M or 1.0
        fb = field.bounds
        pad = WATERSHED_BUFFER_M if USE_USGS_LIDAR else 30.0
        b = (fb[0] - pad, fb[1] - pad, fb[2] + pad, fb[3] + pad)
        if not USE_USGS_LIDAR:
            b = (max(b[0], db[0]), max(b[1], db[1]), min(b[2], db[2]), min(b[3], db[3]))
        if not HYDRO_CELL_M:
            cell = max(1.0, math.ceil(math.sqrt((b[2] - b[0]) * (b[3] - b[1]) / 1.2e6) * 2) / 2)
        nx, ny = int(math.ceil((b[2] - b[0]) / cell)), int(math.ceil((b[3] - b[1]) / cell))
        tr = from_origin(b[0], b[3], cell, cell)
        drone = np.full((ny, nx), np.nan, np.float32)
        reproject(rasterio.band(src, 1), drone, src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=tr, dst_crs=O["crs"], dst_nodata=np.nan, resampling=Resampling.average)
    drone = drone.astype(float)
    drone[drone < -1000] = np.nan
    src_note = "drone " + ("terrain model (DTM)" if is_dtm else "surface model (DSM), trees and buildings removed")
    tall = np.zeros(drone.shape, bool)
    if not is_dtm and np.isfinite(drone).any():
        drone, tall = remove_tall(drone, cell)
        drone[~np.isfinite(drone)] = np.nan

    usgs, usgs_name = None, None
    if USE_USGS_LIDAR and not OFFLINE:
        bnd = (b[0], b[1], b[0] + nx * cell, b[3])
        xyz, info = usgs_ground(bnd, O["crs"], lat, lon)
        if xyz is None:
            warn(f"USGS lidar not used ({info}): drainage areas only include the mapped area.")
        else:
            usgs_name = info
            s = np.zeros(nx * ny)
            n = np.zeros(nx * ny)
            ix = np.floor((xyz[:, 0] - b[0]) / cell).astype(np.int64)
            iy = np.floor((b[3] - xyz[:, 1]) / cell).astype(np.int64)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            np.add.at(s, iy[ok] * nx + ix[ok], xyz[ok, 2])
            np.add.at(n, iy[ok] * nx + ix[ok], 1)
            # normalized Gaussian gridding: averages lidar noise and spans the gaps between sparse points
            dens = ok.sum() / max(1, (n > 0).sum())
            sig = 1.0 if dens < 4 else 0.7
            S = ndi.gaussian_filter(s.reshape(ny, nx), sig)
            Nw = ndi.gaussian_filter(n.reshape(ny, nx), sig)
            usgs = np.where(Nw > 0.05, S / np.maximum(Nw, 1e-9), np.nan)
            holes = ~np.isfinite(usgs)
            near = ndi.distance_transform_edt(holes) * cell < 6          # small gaps between points only
            usgs = np.where(holes & near, inpaint(usgs, holes & near, 30), usgs)

    ref = None
    if usgs is not None and not USGS_FOR_ANALYSIS:
        z = drone.copy()
        both = np.isfinite(drone) & np.isfinite(usgs) & ~tall
        off = float(np.median((drone - usgs)[both])) if both.sum() > 500 else 0.0
        ref = usgs + off
        src_note += f"; USGS lidar ({usgs_name}) drawn for reference only, not used in the analysis"
        if state == "on":
            warn("Crop on: the drone terrain is the top of the crop, so gully depths and small flow paths are "
                 "unreliable. Fly the field again after harvest for designs.")
    elif state == "on" and usgs is not None:
        z = usgs.copy()
        src_note = f"USGS lidar bare ground ({usgs_name}); the drone surface is the top of the crop"
    elif state == "on":
        z = drone
        warn("Crop on and no USGS lidar: the terrain is the top of the crop, so gully depths and small "
             "flow paths are unreliable. Fly the field again after harvest for designs.")
    else:
        z = drone.copy()
        if usgs is not None:
            both = np.isfinite(drone) & np.isfinite(usgs) & ~tall
            if both.sum() > 500:
                off = float(np.median((drone - usgs)[both]))
                fillm = ~np.isfinite(z) & np.isfinite(usgs)
                z[fillm] = usgs[fillm] + off
                # Feather the seam. Drone cells next to where its ground data ends (a tree line, the edge of the
                # flight) are pulled up by the canopy and don't meet the lidar: a false wall that stops water
                # and flow paths in a straight line. Ramp from the lidar to the drone over SEAM_BLEND_M.
                dgap = ndi.distance_transform_edt(~fillm) * cell
                wgt = np.clip((dgap - cell) / SEAM_BLEND_M, 0.0, 1.0)
                blend = np.isfinite(drone) & np.isfinite(usgs) & (wgt < 1)
                z[blend] = wgt[blend] * drone[blend] + (1 - wgt[blend]) * (usgs[blend] + off)
                src_note += f"; USGS lidar ({usgs_name}) around the field, shifted {off * M_TO_FT:+.1f} ft to match"
    return {"z": z, "tr": tr, "cell": cell, "x0": b[0], "y1": b[3], "src": src_note, "drone": drone,
            "usgs": usgs, "usgs_name": usgs_name, "tall": tall, "ref": ref}


def priority_flood(z):
    """Fill pits so every cell drains to the edge (with a tiny slope across flats)."""
    h, w = z.shape
    W = w + 2
    zp = np.full((h + 2, W), np.nan)
    zp[1:-1, 1:-1] = z
    inv = ~np.isfinite(zp)
    seeds = np.flatnonzero(ndi.binary_dilation(inv, np.ones((3, 3), bool)) & ~inv)
    filled = zp.ravel().tolist()
    closed = inv.ravel().tolist()
    heap = [(filled[i], i) for i in seeds]
    heapq.heapify(heap)
    for i in seeds:
        closed[i] = True
    offs = (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1)
    eps = 1e-4
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        e, i = pop(heap)
        for o in offs:
            n = i + o
            if closed[n]:
                continue
            closed[n] = True
            v = filled[n]
            if v <= e:
                v = e + eps
                filled[n] = v
            push(heap, (v, n))
    return np.array(filled).reshape(h + 2, W)[1:-1, 1:-1]


def hydrology(T):
    """D8 flow on the filled terrain: receiver, drainage area, longest flow length, upstream relief."""
    z = T["z"]
    cell = T["cell"]
    zs = np.where(np.isfinite(z), ndi.gaussian_filter(fill_nearest(z), 0.7), np.nan)
    filled = priority_flood(zs)
    h, w = z.shape
    N = h * w
    fp = np.full((h + 2, w + 2), np.nan)
    fp[1:-1, 1:-1] = filled
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    best = np.zeros((h, w))
    rec = np.arange(N).reshape(h, w)
    dist = np.zeros((h, w))
    ii, jj = np.mgrid[0:h, 0:w]
    for dy, dx in dirs:
        d = cell * math.hypot(dy, dx)
        nb = fp[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
        drop = np.where(np.isfinite(nb), (filled - nb) / d, -np.inf)
        upd = drop > best
        best = np.where(upd, drop, best)
        rec = np.where(upd, (ii + dy) * w + (jj + dx), rec)
        dist = np.where(upd, d, dist)
    valid = np.isfinite(filled)
    rec = np.where(valid, rec, np.arange(N).reshape(h, w)).ravel()
    dist = dist.ravel()
    order = np.argsort(np.where(valid, -filled, np.inf).ravel(), kind="stable")[:int(valid.sum())]
    acc = np.where(valid, cell * cell, 0.0).ravel().tolist()
    flen = [0.0] * N
    zup = np.where(valid, zs, -np.inf).ravel().tolist()
    best_acc = [0.0] * N
    donor = list(range(N))
    recl, distl = rec.tolist(), dist.tolist()
    for i in order.tolist():
        r = recl[i]
        if r == i:
            continue
        a = acc[i]
        acc[r] += a
        L = flen[i] + distl[i]
        if L > flen[r]:
            flen[r] = L
        if zup[i] > zup[r]:
            zup[r] = zup[i]
        if a > best_acc[r]:
            best_acc[r] = a
            donor[r] = i
    T.update(filled=filled, zs=zs, valid=valid, rec=rec, acc=np.array(acc), flen=np.array(flen),
             zup=np.array(zup), donor=np.array(donor), shape=(h, w), N=N)
    return T


def catchment(rec, seeds):
    """Cells whose flow passes through any seed cell (bool, flat)."""
    hit = seeds.copy()
    anc = rec.copy()
    for _ in range(40):
        hit |= hit[anc]
        nxt = anc[anc]
        if np.array_equal(nxt, anc):
            break
        anc = nxt
    return hit


def terminal(rec_stop):
    t = rec_stop.copy()
    for _ in range(40):
        n = t[t]
        if np.array_equal(n, t):
            break
        t = n
    return t


def cell_xy(T, idx):
    w = T["shape"][1]
    i, j = np.divmod(np.asarray(idx), w)
    return T["x0"] + (j + 0.5) * T["cell"], T["y1"] - (i + 0.5) * T["cell"]


def sample(T, arr, x, y):
    r = (T["y1"] - np.asarray(y)) / T["cell"] - 0.5
    c = (np.asarray(x) - T["x0"]) / T["cell"] - 0.5
    return ndi.map_coordinates(arr, [np.atleast_1d(r), np.atleast_1d(c)], order=1, cval=np.nan, mode="constant")


def terrain_products(T, field):
    """Slope, incision depth, gullies, erosion (RUSLE), wet spots."""
    h, w = T["shape"]
    cell = T["cell"]
    zf = fill_nearest(T["zs"])
    gy, gx = np.gradient(zf, cell)
    slope = np.hypot(gx, gy)
    T["slope_pct"] = np.where(T["valid"], slope * 100, np.nan)
    T["field"] = rasterize(field, T["tr"], (h, w))
    T["edge_dist"] = ndi.distance_transform_edt(T["field"]) * cell

    # incision: how far the surface is below a surface with narrow trenches closed over
    k = max(3, int(round(GULLY_WINDOW_M / cell)) | 1)
    yy, xx = np.mgrid[-(k // 2):k // 2 + 1, -(k // 2):k // 2 + 1]
    closed = ndi.grey_closing(fill_nearest(T["z"]), footprint=(xx ** 2 + yy ** 2) <= (k // 2) ** 2)
    T["incision"] = np.where(T["valid"], ndi.median_filter(closed - fill_nearest(T["z"]), 3), 0)

    acc2 = T["acc"].reshape(h, w)
    T["chan"] = (acc2 >= CHANNEL_MIN_AC * M2_PER_AC) & T["field"]
    g = T["chan"] & (T["incision"] >= GULLY_MIN_DEPTH_FT / M_TO_FT)
    g = ndi.binary_closing(g, np.ones((3, 3), bool)) & T["chan"]
    lab, n = ndi.label(g, np.ones((3, 3), bool))
    sizes = ndi.sum(g, lab, np.arange(1, n + 1))
    keep = np.flatnonzero(sizes * cell >= GULLY_MIN_LEN_FT / M_TO_FT) + 1
    T["gully"] = np.isin(lab, keep)
    T["gully_lab"] = np.where(T["gully"], lab, 0)

    # RUSLE: A = R K LS C P (Desmet & Govers LS from upslope area, capped at ~300 ft slope length)
    theta = np.arctan(slope)
    A_in = np.minimum(np.maximum(acc2 - cell * cell, 0), 91.0 * cell)
    A_in = ndi.gaussian_filter(A_in, max(1.0, 3.0 / cell))   # spread D8's single-cell flow lines like sheet flow
    beta = (np.sin(theta) / 0.0896) / (3 * np.sin(theta) ** 0.8 + 0.56 + 1e-9)
    m = beta / (1 + beta)
    asp = np.arctan2(gx, gy)
    xa = np.abs(np.sin(asp)) + np.abs(np.cos(asp))
    L = ((A_in + cell ** 2) ** (m + 1) - A_in ** (m + 1)) / (cell ** (m + 2) * xa ** m * 22.13 ** m)
    S = np.where(np.tan(theta) < 0.09, 10.8 * np.sin(theta) + 0.03, 16.8 * np.sin(theta) - 0.5)
    T["LS"] = L * S
    T["soil_loss"] = np.where(T["field"], RUSLE_R * RUSLE_K * T["LS"] * RUSLE_C * RUSLE_P, np.nan)

    # wet spots: closed depressions in the field deeper than 0.3 ft
    dep = (T["filled"] - T["zs"]) > 0.3 / M_TO_FT
    lab, n = ndi.label(dep & T["field"])
    spots = []
    for k_ in range(1, n + 1):
        msk = lab == k_
        a = msk.sum() * cell * cell
        if a < 0.1 * M2_PER_AC:
            continue
        dd = (T["filled"] - T["zs"])[msk]
        ii, jj = np.nonzero(msk)
        x, y = cell_xy(T, ii[np.argmax(dd)] * w + jj[np.argmax(dd)])
        spots.append({"ac": a / M2_PER_AC, "depth_ft": float(dd.max()) * M_TO_FT, "x": float(x), "y": float(y),
                      "vol_acft": float(dd.sum()) * cell * cell / M3_PER_ACFT})
    T["wet_spots"] = sorted(spots, key=lambda s: -s["ac"])
    T["wet_mask"] = dep & T["field"]
    return T


# ==========================================
# CONCENTRATED FLOW SYSTEMS
# ==========================================
def flow_systems(T):
    """Group concentrated-flow paths by where they leave the field. Each system has its channel
    segments (downstream-ordered cell lists, main stem first) and gully info."""
    h, w = T["shape"]
    rec, acc = T["rec"], T["acc"]
    fieldf = T["field"].ravel()
    rec_stop = np.where(fieldf & fieldf[rec], rec, np.arange(T["N"]))
    term = terminal(rec_stop)
    chan = T["chan"].ravel()
    gully = T["gully"].ravel()
    exits = {}
    for ex in np.unique(term[gully]).tolist():
        exits[ex] = True
    for ex in np.unique(term[chan]).tolist():
        if acc[ex] >= CONCENTRATED_MIN_AC * M2_PER_AC:
            exits.setdefault(ex, False)
    systems = []
    for ex, has_g in sorted(exits.items(), key=lambda kv: -acc[kv[0]]):
        cells = np.flatnonzero(chan & (term == ex))
        if len(cells) < 5:
            continue
        cset = set(cells.tolist())
        donors_in = {}
        for c in cells.tolist():
            r = int(rec[c])
            if r in cset and r != c:
                donors_in[r] = donors_in.get(r, 0) + 1
        heads = [c for c in cells.tolist() if donors_in.get(c, 0) == 0]
        # longest path first = main stem
        heads.sort(key=lambda c: -_path_len(T, c, ex))
        seen, segs = set(), []
        for hd in heads:
            seg, c = [], hd
            while True:
                seg.append(c)
                if c in seen or c == ex or int(rec[c]) == c or int(rec[c]) not in cset:
                    break
                seen.add(c)
                c = int(rec[c])
            seen.update(seg)
            L = len(seg) * T["cell"]
            has_gully = bool(gully[seg].any())
            if segs and L < 40 and not has_gully:             # short side hollows
                continue
            segs.append(seg)
        if not segs:
            continue
        # carry each path on up its swale toward the headwaters (the biggest donor each step), inside the field
        donor = T["donor"]
        for seg in segs:
            if donors_in.get(seg[0], 0) == 0:
                up_, c, guard = [], seg[0], set(seg)
                while len(up_) < 5000:
                    d_ = int(donor[c])
                    if d_ == c or d_ in guard or not fieldf[d_] or acc[d_] < HEADWATER_MIN_AC * M2_PER_AC:
                        break
                    up_.append(d_)
                    guard.add(d_)
                    c = d_
                seg[:0] = up_[::-1]
        gl = np.unique(T["gully_lab"].ravel()[cells])
        gl = gl[gl > 0]
        gully_len = float(gully[cells].sum() * T["cell"])
        depth = float(T["incision"].ravel()[cells][gully[cells]].max()) if gully[cells].any() else 0.0
        # watershed reaching the edge of the terrain grid = drainage area is a minimum
        ws = catchment(rec, np.isin(np.arange(T["N"]), [ex]))
        wsm = ws.reshape(h, w)
        edge = wsm[0, :].any() or wsm[-1, :].any() or wsm[:, 0].any() or wsm[:, -1].any()
        edge = edge or (wsm & ndi.binary_dilation(~T["valid"])).any()
        systems.append({"exit": ex, "segs": segs, "gully": has_g, "n_gullies": len(gl), "gully_len_m": gully_len,
                        "gully_depth_m": depth, "area_ac": acc[ex] / M2_PER_AC, "edge_limited": bool(edge),
                        "cells": cells})
    for k, s in enumerate(systems):
        s["id"] = chr(65 + k) if k < 26 else f"S{k + 1}"
    return systems


def _path_len(T, c, ex):
    n, rec = 0, T["rec"]
    while c != ex and int(rec[c]) != c and n < 100000:
        c = int(rec[c])
        n += 1
    return n


def chain(T, c, n, up=True):
    out_, arr = [c], (T["donor"] if up else T["rec"])
    for _ in range(n):
        nx_ = int(arr[out_[-1]])
        if nx_ == out_[-1]:
            break
        out_.append(nx_)
    return out_


# ==========================================
# WASCOB DESIGN (NRCS 638)
# ==========================================
def runoff_in(P, CN):
    S = 1000.0 / CN - 10
    return (P - 0.2 * S) ** 2 / (P + 0.8 * S) if P > 0.2 * S else 0.0


def std_tile(d_in):
    for s in (4, 5, 6, 8, 10, 12, 15, 18, 24, 30, 36):
        if s >= d_in:
            return s
    return 36


def tile_price(d_in):
    return COST_TILE_USD_FT.get(int(d_in), COST_TILE_USD_FT[max(COST_TILE_USD_FT)])


def tile_runs(T, cells, field_mask=None, max_m=1500.0):
    """Outlet tile length (m) from each basin: along the flow to the next basin down, or to where the water
    leaves the field (the tile outlet)."""
    rec = T["rec"]
    w = T["shape"][1]
    cell = T["cell"]
    fm = T["field"].ravel() if field_mask is None else field_mask.ravel()
    is_b = np.zeros(T["N"], bool)
    is_b[list(cells)] = True
    out_ = {}
    for c in cells:
        x, L = int(c), 0.0
        while L < max_m:
            n_ = int(rec[x])
            if n_ == x:
                break
            L += cell * (math.sqrt(2) if (n_ // w != x // w and n_ % w != x % w) else 1.0)
            x = n_
            if is_b[x] or not fm[x]:
                break
        out_[int(c)] = L
    return out_


def tile_network(T, B):
    """Risers and the outlet tile that drains every basin of a layout, as a contractor would lay it: straight runs,
    each at one even grade, falling from the risers down to a stable outlet.

    Riser: at the lowest spot of each basin within RISER_MAX_FROM_RIDGE_M of the ridge (638: the inlet must stay
    the lowest spot in the basin).
    Outlet: the lowest ground on the drainage way below the field (followed past the field edge through the drone
    terrain), where the outlet pipe empties TILE_OUTLET_ABOVE_FT above the ditch / channel bottom. The last
    TILE_OUTLET_PIPE_FT is rigid outlet pipe (it may come out of the bank with little cover).
    Layout: each basin's tile runs in a straight line to the riser of the next WASCOB down the flow, so branches
    always meet at a downstream riser; a basin with none below it runs straight to the outlet. Every run keeps
    TILE_MIN_GRADE fall and TILE_MIN_COVER_FT under the finished ground (berms built, borrow dug) all along, and
    the outlet is lowered as far as that needs. The terrain only sets depth and cover, not the route.
    Grade: each run is as steep as the cover allows (the shallowest trench), and never flatter than TILE_MIN_GRADE.
    Size: each run carries the full-head flow of every riser above it (Manning, flowing full, at its grade) and
    the tile never gets smaller downstream."""
    cell, w, rec = T["cell"], T["shape"][1], T["rec"]
    if "_z0full" not in T:
        T["_z0full"] = fill_nearest(T["z"])
    z0 = T["_z0full"]
    g2 = z0.copy()
    for b in B:
        g2[b["rows"], b["cols"]] += b["dz"]
    gf = g2.ravel()
    z0f = z0.ravel()
    has_z = np.isfinite(T["z"]).ravel()
    fieldf = T["field"].ravel()
    cover = TILE_MIN_COVER_FT / M_TO_FT
    max_d = TILE_MAX_DEPTH_FT / M_TO_FT
    pipe_m = TILE_OUTLET_PIPE_FT / M_TO_FT
    flags = {}

    # risers: first cell up the flow path from the ridge centerline that is clear of the berm
    risers = []
    for kb, b in enumerate(B):
        fp, r0, c0 = b["footprint"], b["rows"].start, b["cols"].start
        rc = int(b["cell"])
        for k in chain(T, int(b["cell"]), int(60 / cell), True)[1:]:
            a, bb = k // w - r0, k % w - c0
            if not (0 <= a < fp.shape[0] and 0 <= bb < fp.shape[1] and fp[a, bb]):
                rc = int(k)
                break
        # 638 O&M: the inlet must be the lowest spot in the basin. Lowest finished ground in the pool, near the ridge.
        R_, C_ = np.meshgrid(np.arange(b["rows"].start, b["rows"].stop), np.arange(b["cols"].start, b["cols"].stop),
                             indexing="ij")
        PX = T["x0"] + (C_ + 0.5) * cell
        PY = T["y1"] - (R_ + 0.5) * cell
        dd_ = (PX - b["x"]) * b["u"][0] + (PY - b["y"]) * b["u"][1]
        tt_ = (PX - b["x"]) * b["v"][0] + (PY - b["y"]) * b["v"][1]
        _ = tt_
        dtoe = ndi.distance_transform_edt(~b["footprint"]) * cell     # distance from the berm's footprint
        wet = b["pool"] & ~b["footprint"] & np.isfinite(T["z"][b["rows"], b["cols"]]) & (dd_ < 0)
        cand = wet & (dtoe <= RISER_MAX_FROM_TOE_M)
        gw = g2[b["rows"], b["cols"]]
        if cand.any():
            key_ = np.where(cand, gw + RISER_NEAR_BERM_PER_M * dtoe, np.inf)
            a_, b_ = np.unravel_index(int(np.argmin(key_)), key_.shape)
            rc = int((a_ + b["rows"].start) * w + b_ + b["cols"].start)
            low = float(np.min(gw[wet]))
            if (gw[a_, b_] - low) * M_TO_FT > 0.2:
                flags.setdefault(b.get("id", f"#{kb + 1}"), []).append(
                    f"tile: the basin floor is {(gw[a_, b_] - low) * M_TO_FT:.1f} ft lower further from the berm than "
                    "at the riser: grade the floor (or the borrow) to drain to the riser")
        x, y = cell_xy(T, rc)
        risers.append({"id": b.get("id", f"#{kb + 1}"), "cell": rc, "x": float(x), "y": float(y),
                       "ground": float(gf[rc]), "q": float(b["q_max"])})
    ids = [r["id"] for r in risers]

    # outlet: the lowest ground on the drainage way below the lowest riser, past the field edge
    low = min(risers, key=lambda r: r["ground"])
    c, path_out, L_out, edge_c = low["cell"], [], 0.0, None
    for _ in range(40000):
        n = int(rec[c])
        if n == c or not has_z[n]:
            break
        if not fieldf[n]:
            if edge_c is None:
                edge_c = c
            L_out += cell * (math.sqrt(2) if (n // w != c // w and n % w != c % w) else 1.0)
            if L_out > TILE_OUTLET_SEARCH_M:
                break
            path_out.append((n, L_out))
        c = n
    if path_out:
        oc, o_ext = min(path_out, key=lambda p: (z0f[p[0]], -p[1]))
    else:
        oc, o_ext = c, 0.0
    ox, oy = cell_xy(T, oc)
    o_ground = float(z0f[oc])
    stable = bool(path_out) and path_out[-1][1] >= TILE_OUTLET_DATA_M
    outlet = {"x": float(ox), "y": float(oy), "cell": int(oc), "ground": o_ground,
              "inv": o_ground + TILE_OUTLET_ABOVE_FT / M_TO_FT, "stable": stable, "ext_ft": o_ext * M_TO_FT}

    # network: nodes (outlet, risers, junctions) joined by straight runs, each from its upper to its lower node.
    # cap = the highest invert a node can have so that everything above it still drains to it at TILE_MIN_GRADE
    # with full cover (worked out from the top down); inverts are then set from the outlet up, each run as steep as
    # the cover allows (the shallowest trench) without going above its cap.
    step = max(cell / 2, 0.25)
    o_nat = o_ground + TILE_OUTLET_ABOVE_FT / M_TO_FT
    nodes = [{"kind": "outlet", "x": outlet["x"], "y": outlet["y"], "G": np.inf, "id": "outlet"}]
    edges = []

    def line(e_u, e_d):
        """Samples of a straight run from node e_d (d = 0) up to node e_u: distance from the lower end and the
        highest invert with full cover there (none needed over the rigid outlet pipe)."""
        U, D_ = nodes[e_u], nodes[e_d]
        L = math.hypot(U["x"] - D_["x"], U["y"] - D_["y"])
        n = max(2, int(L / step) + 1)
        t = np.linspace(0, 1, n)[1:]
        d = t * L
        px, py = D_["x"] + (U["x"] - D_["x"]) * t, D_["y"] + (U["y"] - D_["y"]) * t
        G = sample(T, g2, px, py) - cover
        # lowest invert allowed: TILE_MAX_DEPTH_FT under the existing ground (the trench is dug before the berms)
        Fl = sample(T, z0, px, py) - max_d
        if D_["kind"] == "outlet":
            G = np.where(d > pipe_m, G, np.inf)
        G[-1] = min(G[-1], U["G"])
        return {"u": e_u, "d": e_d, "L": L, "dd": d, "G": G, "F": Fl, "lim": float(np.min(G - TILE_MIN_GRADE * d))}

    def caps(E):
        ups = {}
        for e in E:
            ups.setdefault(e["d"], []).append(e)
        cap = {}

        def go(nd):
            c_ = nodes[nd]["G"]
            for e in ups.get(nd, []):
                c_ = min(c_, e["lim"], go(e["u"]) - TILE_MIN_GRADE * e["L"])
            cap[nd] = c_
            return c_
        go(0)
        return cap

    # topology: every basin's tile runs straight to the riser of the next WASCOB down the flow (branches always
    # meet at a downstream riser); a basin with none below it runs to the outlet
    owner = {}
    for kb, b in enumerate(B):
        R_, C_ = np.nonzero(b["pool"] | b["footprint"])
        for i_, j_ in zip(R_ + b["rows"].start, C_ + b["cols"].start):
            owner.setdefault(int(i_ * w + j_), kb)
    for k, r in enumerate(risers):
        nodes.append({"kind": "riser", "x": r["x"], "y": r["y"], "G": r["ground"] - cover, "id": r["id"]})
        r["node"] = len(nodes) - 1
    for k, r in enumerate(risers):
        c, tgt = int(B[k]["cell"]), 0
        for _ in range(40000):
            n = int(rec[c])
            if n == c or not (fieldf[n] or has_z[n]):
                break
            j = owner.get(n)
            # only to a riser lower than this one: tile drains downhill, and two basins whose water reaches each
            # other's pools can't then point their tile at each other (a loop no outlet drains)
            if j is not None and j != k and (risers[j]["ground"], j) < (r["ground"], k):
                tgt = risers[j]["node"]
                break
            c = n
        r["down_basin"] = nodes[tgt]["id"]
        edges.append(line(r["node"], tgt))

    cap = caps(edges)
    lo = o_nat - TILE_OUTLET_MAX_DROP_FT / M_TO_FT
    o_inv = max(min(o_nat, cap[0]), lo)
    outlet["inv"] = o_inv
    o_drop = o_nat - o_inv
    ups = {}
    for e in edges:
        ups.setdefault(e["d"], []).append(e)
    nodes[0]["inv"] = o_inv
    stack = [0]
    while stack:                                       # from the outlet up
        nd = stack.pop()
        i_d = nodes[nd]["inv"]
        for e in ups.get(nd, []):
            # as steep as full cover allows (the shallowest trench), up to the cap the runs above need...
            smax = float(np.min((e["G"] - i_d) / e["dd"]))
            inv_u = min(cap[e["u"]], i_d + smax * e["L"])
            # ...but at least TILE_MIN_GRADE, and never deeper than TILE_MAX_DEPTH_FT anywhere along the run. Those
            # two always win: where they leave the tile short of cover, fill goes over it (below).
            smin = max(TILE_MIN_GRADE, float(np.max((e["F"] - i_d) / e["dd"])))
            inv_u = max(inv_u, i_d + smin * e["L"])
            nodes[e["u"]]["inv"] = inv_u
            stack.append(e["u"])
    for k_, e in enumerate(edges):
        e["slope"] = (nodes[e["u"]]["inv"] - nodes[e["d"]]["inv"]) / max(e["L"], 1e-9)
        nodes[e["u"]]["down"] = k_
    nodes[0]["down"] = None
    outlet["drop_ft"] = o_drop * M_TO_FT

    # flows, and each edge's riser list
    for e in edges:
        e["basins"], e["q"] = set(), 0.0
    for r in risers:
        nd = r["node"]
        while nodes[nd]["down"] is not None:
            e = edges[nodes[nd]["down"]]
            e["basins"].add(r["id"])
            e["q"] += r["q"]
            nd = e["d"]

    reaches = []
    for e_i, e in enumerate(edges):
        U, D_ = nodes[e["u"]], nodes[e["d"]]
        L = math.hypot(U["x"] - D_["x"], U["y"] - D_["y"])
        n = max(2, int(L / step) + 1)
        s = np.linspace(0, 1, n)                      # 0 = upper end
        g = sample(T, g2, U["x"] + (D_["x"] - U["x"]) * s, U["y"] + (D_["y"] - U["y"]) * s)
        iv = U["inv"] + (D_["inv"] - U["inv"]) * s
        # the trench is dug from the existing ground before the berms go on top (they only add cover)
        g0 = sample(T, T["_z0full"], U["x"] + (D_["x"] - U["x"]) * s, U["y"] + (D_["y"] - U["y"]) * s)
        dist_out = (1 - s) * L if D_["kind"] == "outlet" else np.full(n, np.inf)
        need = dist_out > pipe_m
        # fill over the tile wherever it is short of cover (none over the rigid outlet pipe)
        fill = np.where(need, np.maximum(cover - (g - iv), 0.0), 0.0)
        fill[fill < 0.02] = 0.0
        cov = (g + fill - iv)[need] if need.any() else g[:1] - iv[:1]
        qq = e["q"]
        d_in = (qq * TILE_N / (0.463 * math.sqrt(e["slope"]))) ** 0.375 * 12 if qq > 0 else 4
        reaches.append({"u": e["u"], "d": e["d"], "xy": [(U["x"], U["y"]), (D_["x"], D_["y"])],
                        "basins": sorted(e["basins"], key=ids.index), "q_cfs": qq, "size_in": std_tile(max(d_in, 4)),
                        "len_m": L, "len_ft": L * M_TO_FT, "grade_min": e["slope"], "inv0": U["inv"],
                        "inv1": D_["inv"], "depth_max_ft": float(np.nanmax(np.fmax(g0, g) - iv)) * M_TO_FT,
                        "trench_max_ft": float(np.nanmax(g0 - iv)) * M_TO_FT,
                        "cover_min_ft": float(np.min(cov)) * M_TO_FT,
                        "cover_bare_ft": float(np.min((g - iv)[need])) * M_TO_FT if need.any() else None,
                        "fill_s": s * L, "fill_h": fill, "fill_max_ft": float(fill.max()) * M_TO_FT,
                        "fill_len_ft": float((fill > 0).sum()) * L / max(n - 1, 1) * M_TO_FT,
                        "from": U["id"] if U["kind"] == "riser" else "junction",
                        "to": D_["id"] if D_["kind"] != "junction" else "junction",
                        "outside": D_["kind"] == "outlet"})
    # never smaller downstream: upstream runs first
    for r_ in sorted(reaches, key=lambda r_: -r_["inv0"]):
        for r2 in reaches:
            if r2["d"] == r_["u"]:
                r_["size_in"] = max(r_["size_in"], r2["size_in"])
    for r_ in reaches:
        a_ft2 = math.pi * (r_["size_in"] / 12) ** 2 / 4
        r_["v_fps"] = r_["q_cfs"] / a_ft2
        r_["label"] = f"{r_['size_in']} in @ {r_['grade_min'] * 100:.2f}%"
        if r_["trench_max_ft"] > TILE_MAX_DEPTH_FT + 0.05:  # on the basin whose own run it is
            flags.setdefault(r_["from"], []).append(f"tile: trench up to {r_['trench_max_ft']:.0f} ft deep (from "
                                                    "the existing ground)")

    # cover fill: a low, farmable ridge over the tile where it can't get TILE_MIN_COVER_FT at grade within
    # TILE_MAX_DEPTH_FT (flat ground, or a run that has to stay shallow to get over higher ground below it).
    # Top TILE_FILL_TOP_FT wide over the tile, sides at TILE_FILL_SIDE:1. It is built into the finished ground.
    H, Wd = T["shape"]
    mound = np.zeros((H, Wd))
    half, side = TILE_FILL_TOP_FT / 2 / M_TO_FT, TILE_FILL_SIDE
    for r_ in reaches:
        r_["fill_cy"] = 0.0
        if r_["fill_max_ft"] <= 0:
            continue
        (xu, yu), (xd, yd) = r_["xy"]
        reach_m = half + side * r_["fill_max_ft"] / M_TO_FT + cell
        c0_ = max(int((min(xu, xd) - reach_m - T["x0"]) / cell), 0)
        c1_ = min(int((max(xu, xd) + reach_m - T["x0"]) / cell) + 1, Wd)
        q0_ = max(int((T["y1"] - max(yu, yd) - reach_m) / cell), 0)
        q1_ = min(int((T["y1"] - min(yu, yd) + reach_m) / cell) + 1, H)
        if c1_ <= c0_ or q1_ <= q0_:
            continue
        X_, Y_ = np.meshgrid(T["x0"] + (np.arange(c0_, c1_) + 0.5) * cell,
                             T["y1"] - (np.arange(q0_, q1_) + 0.5) * cell)
        L = max(r_["len_m"], 1e-9)
        ux_, uy_ = (xd - xu) / L, (yd - yu) / L
        sp = np.clip((X_ - xu) * ux_ + (Y_ - yu) * uy_, 0, L)
        dist = np.hypot(X_ - (xu + sp * ux_), Y_ - (yu + sp * uy_))
        h = np.interp(sp, r_["fill_s"], r_["fill_h"])
        m_ = np.where(h > 0, np.maximum(h - np.maximum(dist - half, 0) / side, 0), 0)
        r_["fill_cy"] = float(m_.sum()) * cell * cell * M3_TO_CY
        mound[q0_:q1_, c0_:c1_] = np.maximum(mound[q0_:q1_, c0_:c1_], m_)
    g2 = g2 + mound
    for r_ in reaches:
        if r_["fill_max_ft"] > TILE_FILL_MAX_FT:
            flags.setdefault(r_["from"], []).append(
                f"tile: needs {r_['fill_max_ft']:.1f} ft of fill over it to keep {TILE_MIN_COVER_FT:g} ft of cover "
                f"(staying within {TILE_MAX_DEPTH_FT:g} ft deep at {TILE_MIN_GRADE * 100:g}% or steeper): reroute "
                "it, or find a lower outlet")
    reaches.sort(key=lambda r_: -r_["inv0"])
    for r in risers:
        r["inv"] = float(nodes[r["node"]]["inv"])
        r["top"] = float(r["ground"] + RISER_HEIGHT_FT / M_TO_FT)
    outlet["basins"] = list(ids)
    outlet["size_in"] = max((r_["size_in"] for r_ in reaches if r_["outside"]), default=4)
    msg = None
    if o_drop > 0.01:
        msg = (f"tile outlet: needs a ditch or channel {(o_drop * M_TO_FT + TILE_OUTLET_ABOVE_FT):.1f} ft below the "
               f"ground at the outlet ({TILE_OUTLET_ABOVE_FT:g} ft under the pipe) to drain the basins with full cover"
               + ("" if stable else f"; the drone terrain ends {o_ext * M_TO_FT:.0f} ft past the field edge, so "
                  "confirm it there or fly further downstream"))
    elif not stable:
        msg = (f"tile outlet: the drone terrain ends {o_ext * M_TO_FT:.0f} ft past the field edge: confirm a stable "
               "outlet there (a ditch or channel below the pipe, with riprap) or fly further downstream")
    if msg:                                    # on the basin(s) whose tile runs to the outlet
        for bid in {r_["from"] for r_ in reaches if nodes[r_["d"]]["kind"] == "outlet"} or ids:
            flags.setdefault(bid, []).append(msg)
    return {"reaches": reaches, "risers": risers, "outlets": [outlet], "nodes": nodes, "g2": g2, "flags": flags,
            "mound": mound, "fill_cy": sum(r_["fill_cy"] for r_ in reaches)}


def reach_samples(T, net, r, step=None):
    """Points along a tile run from its upper end: station (m), x, y, invert (m), finished ground (m)."""
    (xu, yu), (xd, yd) = r["xy"]
    L = r["len_m"]
    n = max(2, int(L / (step or max(T["cell"] / 2, 0.25))) + 1)
    s = np.linspace(0, 1, n)
    xs, ys = xu + (xd - xu) * s, yu + (yd - yu) * s
    return s * L, xs, ys, r["inv0"] + (r["inv1"] - r["inv0"]) * s, sample(T, net["g2"], xs, ys)


def write_tile_csv(path, nets, T, crs=None):
    """Risers, tile runs and outlet for staking: straight runs between the points given (x, y in the map's
    coordinates), inverts in the survey datum (ft), grade, size, depth, flow."""
    with open(path, "w") as f:
        f.write("system,item,from,to,size_in,length_ft,grade_pct,invert_upper_ft,invert_lower_ft,max_depth_ft,"
                "min_cover_ft,flow_cfs,velocity_fps,x_upper,y_upper,x_lower,y_lower,ground_ft,top_ft,notes\n")
        for sid, net in nets:
            for r in net["risers"]:
                f.write(f"{sid},riser,{r['id']},,,,,{r['inv'] * M_TO_FT:.2f},,,,{r['q']:.2f},,{r['x']:.2f},"
                        f"{r['y']:.2f},,,{r['ground'] * M_TO_FT:.2f},{r['top'] * M_TO_FT:.2f},\n")
            for k, r in enumerate(net["reaches"]):
                (xu, yu), (xd, yd) = r["xy"]
                f.write(f"{sid},tile {k + 1},{r['from']},{r['to']},{r['size_in']},{r['len_ft']:.0f},"
                        f"{r['grade_min'] * 100:.2f},{r['inv0'] * M_TO_FT:.2f},{r['inv1'] * M_TO_FT:.2f},"
                        f"{r['depth_max_ft']:.1f},{r['cover_min_ft']:.1f},{r['q_cfs']:.2f},{r['v_fps']:.2f},"
                        f"{xu:.2f},{yu:.2f},{xd:.2f},{yd:.2f},,,\"carries {' + '.join(r['basins'])}"
                        + (f"; cover fill up to {r['fill_max_ft']:.1f} ft over {r['fill_len_ft']:.0f} ft "
                           f"({r['fill_cy']:.0f} cy)" if r.get("fill_max_ft", 0) > 0 else "") + "\"\n")
            for o in net["outlets"]:
                f.write(f"{sid},outlet,,,{o['size_in']},{TILE_OUTLET_PIPE_FT:g},,,{o['inv'] * M_TO_FT:.2f},,,,,,,"
                        f"{o['x']:.2f},{o['y']:.2f},{o['ground'] * M_TO_FT:.2f},,\"rigid outlet pipe with animal guard, "
                        f"{TILE_OUTLET_ABOVE_FT:g} ft above the channel bottom, riprap below; "
                        f"{'stable outlet' if o['stable'] else 'confirm the outlet (drone terrain ends here)'}\"\n")


def basin_cost(b, tile_m):
    """Installed cost of one WASCOB (dict of items and total, $)."""
    k = {"earthwork": b["fill_m3"] * M3_TO_CY * COST_EARTH_USD_CY,
         "riser": COST_RISER_USD,
         "tile": tile_m * M_TO_FT * tile_price(b["tile_in"]),
         "seeding": b.get("grass_ac", 0.0) * COST_SEED_USD_AC}
    k["total"] = sum(k.values())
    k["tile_ft"] = tile_m * M_TO_FT
    return k


def add_costs(T, B):
    """Lay out the risers and tile for a layout (tile_network) and cost each basin: its own tile from the riser to
    where it ties in, plus its share (by flow) of the tile it shares with the basins below. Each basin gets the
    network as b["net"], its riser, its lateral tile size, and any tile flags."""
    if not B:
        return 0.0
    net = tile_network(T, B)
    ids = [b.get("id", f"#{k + 1}") for k, b in enumerate(B)]
    qb = {i: float(b["q_max"]) for i, b in zip(ids, B)}
    for bid, b in zip(ids, B):
        own = [r for r in net["reaches"] if r["from"] == bid]
        tile_usd = sum(r["len_ft"] * tile_price(r["size_in"]) * max(qb[bid], 0.02)
                       / sum(max(qb[i], 0.02) for i in r["basins"])
                       for r in net["reaches"] if bid in r["basins"])
        b["net"] = net
        b["riser"] = next(r for r in net["risers"] if r["id"] == bid)
        if own:
            b["tile_in"] = own[0]["size_in"]
        b["flags"] = [f for f in b["flags"] if not f.startswith(("tile:", "tile outlet:"))] + net["flags"].get(bid, [])
        fill_cy = sum(r["fill_cy"] for r in own)
        k = {"earthwork": b["fill_m3"] * M3_TO_CY * COST_EARTH_USD_CY, "riser": COST_RISER_USD, "tile": tile_usd,
             "cutoff": b.get("cutoff_cy", 0.0) * COST_CUTOFF_USD_CY,
             "tile_fill": fill_cy * COST_EARTH_USD_CY,
             "seeding": b.get("grass_ac", 0.0) * COST_SEED_USD_AC}
        k["total"] = sum(k.values())
        k["tile_ft"] = sum(r["len_ft"] for r in own)
        k["tile_fill_cy"] = fill_cy
        b["tile_fill_cy"] = fill_cy
        b["tile_fill_ft"] = max((r["fill_max_ft"] for r in own), default=0.0)
        b["cost"] = k
    return sum(b["cost"]["total"] for b in B)


def waterway_cost(W):
    k = {"earthwork": W["cut_m3"] * M3_TO_CY * COST_WW_EARTH_USD_CY,
         "seeding": W["area_ac"] * COST_SEED_USD_AC}
    k["total"] = sum(k.values())
    return k


def usd(x):
    if x < 100 and abs(x - round(x)) > 0.004:
        return f"${x:,.2f}"
    return f"${x:,.0f}" if x < 9999.5 else f"${x / 1000:,.1f}k"


def ridge_crossings(T, b, net, tol_m=None):
    """Flow-path cells where this basin's ridge crosses the flow network (one per crossing)."""
    cell = T["cell"]
    h, w = T["shape"]
    tol = tol_m or 1.5 * cell
    amin = CHANNEL_MIN_AC * M2_PER_AC                    # headwater ends of the paths are not branches
    tt = np.arange(b["tL"], b["tR"] + 1e-9, cell / 2)
    xs, ys = b["x"] + tt * b["v"][0], b["y"] + tt * b["v"][1]
    r = 2
    hits = []
    for x, y in zip(xs, ys):
        i, j = int((T["y1"] - y) / cell), int((x - T["x0"]) / cell)
        best = None
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                ii, jj = i + di, j + dj
                if 0 <= ii < h and 0 <= jj < w and net[ii * w + jj] and T["acc"][ii * w + jj] >= amin:
                    cx_, cy_ = T["x0"] + (jj + 0.5) * cell, T["y1"] - (ii + 0.5) * cell
                    if math.hypot(cx_ - x, cy_ - y) <= tol and (best is None or T["acc"][ii * w + jj] > T["acc"][best]):
                        best = ii * w + jj
        hits.append(best)
    out_, run = [], None
    for k in hits + [None]:
        if k is not None:
            run = k if run is None or T["acc"][k] > T["acc"][run] else run
        elif run is not None:
            out_.append(int(run))
            run = None
    # the same stream crossed twice (a bend) counts once
    keep = []
    for k in out_:
        if all(not _same_stream(T, k, q) for q in keep):
            keep.append(k)
    return keep


def _same_stream(T, a, b, max_m=60.0):
    """True when b lies on the flow line just below or above a (within max_m)."""
    n = int(max_m / T["cell"])
    return b in chain(T, a, n, False) or a in chain(T, b, n, False)


def split_sites(T, b, net):
    """One site on each branch the ridge of basin b crosses, moved up each branch just far enough that a ridge
    there (at the same height) crosses only its own branch. Returns the cells, or None when the ridge crosses
    only one branch or a branch has no such site within 150 m."""
    xs = ridge_crossings(T, b, net)
    if len(xs) < 2:
        return None
    cell = T["cell"]
    if "_z0full" not in T:
        T["_z0full"] = fill_nearest(T["z"])
    z0full = T["_z0full"]
    H = max(float(b["top"] - b["zc"]), 0.3)

    def design(c):                            # just the ridge line: where it ties in at height H
        cx, cy, u, v, zc = basin_axis(T, c, z0full)
        tL, tR, _ = tie_in(T, z0full, cx, cy, v, zc + H, zc)
        return {"x": cx, "y": cy, "v": v, "tL": tL, "tR": tR}

    sites = []
    for k in xs:
        up = chain(T, k, int(150 / cell), True)
        up = [c for c in up if net[c] and T["acc"][c] >= WASCOB_MIN_AC * M2_PER_AC]
        if not up:
            return None

        def single(i):
            bb = design(up[i])
            return len(ridge_crossings(T, bb, net)) <= 1

        lo, hi, i = -1, None, 0
        step = max(1, int(8 / cell))
        while i < len(up):                    # doubling, then bisection, on the distance up the branch
            if single(i):
                hi = i
                break
            lo = i
            i = (i + 1) * 2 - 1 if i else step
        if hi is None and lo < len(up) - 1 and single(len(up) - 1):
            hi = len(up) - 1
        if hi is None:
            return None
        while hi - lo > max(1, int(3 / cell)):
            mid = (lo + hi) // 2
            if single(mid):
                hi = mid
            else:
                lo = mid
        sites.append(int(up[hi]))
    return sites if len(set(sites)) == len(sites) else None


def allocate_borrow(need, dist, pool_ok, other_ok, behind_ok, cell, dist_out=None):
    """Borrow depth per cell supplying exactly `need` m3 (bank volume) as a smooth, shallow dish: no steps or
    pits. Depth rises from 0 at the edge of the borrow area at BORROW_SIDE_SLOPE (H:V) to BORROW_DEPTH_FT
    (deeper, up to BORROW_MAX_DEPTH_FT, only when there isn't room), then is smoothed.

    The borrow comes from uphill, where the basin will be: the basin floor first, then the field just upslope,
    nearest the embankment first (`dist` is the distance to the embankment itself, so it does not run off past
    its ends). Upslope of the pool it spreads out from the pool's edge (`dist_out`, the distance to the pool), so
    it is a rim around the basin rather than a strip along the ridge. Only when that is not enough even at the
    maximum depth does it also take from the field below the embankment. If even that is not enough, the caller
    flags the shortfall."""
    a = cell * cell
    bd, bmax = BORROW_DEPTH_FT / M_TO_FT, BORROW_MAX_DEPTH_FT / M_TO_FT

    def solve(elig, key):
        ii, jj = np.nonzero(elig)
        order = np.argsort(key[ii, jj])
        N = len(ii)

        def dish(n, dmax):
            R = np.zeros(dist.shape, bool)
            R[ii[order[:n]], jj[order[:n]]] = True
            inside = ndi.distance_transform_edt(np.pad(R, 1))[1:-1, 1:-1] * cell
            return ndi.gaussian_filter(np.minimum(dmax, inside / BORROW_SIDE_SLOPE), 1.0) * R

        for dmax in np.arange(bd, bmax + 1e-9, 0.5 / M_TO_FT):
            if dish(N, dmax).sum() * a >= need:
                break
        if dish(N, dmax).sum() * a < need:
            return dish(N, dmax), False
        lo, hi = 0, N
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if dish(mid, dmax).sum() * a >= need:
                hi = mid
            else:
                lo = mid
        b = dish(hi, dmax)
        return b * (need / (b.sum() * a)), True

    up = pool_ok | other_ok
    if need <= 0 or not (up | behind_ok).any():
        return np.zeros(dist.shape)
    out_ = dist if dist_out is None else dist_out
    key = np.where(pool_ok, dist, np.where(other_ok, 1e6 + out_, 2e6 + dist))
    if up.any():
        b, ok = solve(up, key)
        if ok or not behind_ok.any():
            return b
    return solve(up | behind_ok, key)[0]


def basin_axis(T, c, z0full):
    """Site geometry at flow-path cell c: center x, y, flow direction u, embankment direction v, invert zc."""
    cell = T["cell"]
    w = T["shape"][1]
    ci, cj = divmod(int(c), w)
    cx, cy = cell_xy(T, c)
    ux0, uy0 = cell_xy(T, chain(T, c, int(10 / cell) + 1, True)[-1])
    ux1, uy1 = cell_xy(T, chain(T, c, int(10 / cell) + 1, False)[-1])
    u = np.array([ux1 - ux0, uy1 - uy0])
    u = u / (np.linalg.norm(u) or 1)
    v = np.array([-u[1], u[0]])
    P = T.get("passes")
    if P is not None and ALIGN_WASCOBS_TO_PASSES:
        # ridge parallel to the planter passes, downstream side kept downstream
        uf = u
        v = P["dir"] if np.dot(P["dir"], v) >= 0 else -P["dir"]
        u = np.array([v[1], -v[0]])
        if np.dot(u, uf) < 0:
            u, v = -u, -v
        # centerline on the nearest pass center or boundary, where the flow path crosses it
        s_ = pass_snap(P, cx, cy)
        up_ = chain(T, c, 40, True)
        pts = up_[::-1] + chain(T, c, 40, False)[1:]
        xs, ys = cell_xy(T, pts)
        o = pass_offset(P, xs, ys) - s_
        k = np.flatnonzero(np.sign(o[:-1]) != np.sign(o[1:]))
        if len(k):
            k = int(k[np.argmin(np.abs(k - (len(up_) - 1)))])
            f = o[k] / (o[k] - o[k + 1])
            cx, cy = xs[k] + f * (xs[k + 1] - xs[k]), ys[k] + f * (ys[k + 1] - ys[k])
        else:
            o0 = pass_offset(P, cx, cy) - s_
            cx, cy = cx - o0 * P["normal"][0], cy - o0 * P["normal"][1]
        ci = int((T["y1"] - cy) / cell)
        cj = int((cx - T["x0"]) / cell)
    zc = float(np.nanmin(z0full[max(0, ci - 1):ci + 2, max(0, cj - 1):cj + 2]))
    return float(cx), float(cy), u, v, zc


def pass_offset(P, x, y):
    """Distance from the reference field edge, measured into the field (m)."""
    return (np.asarray(x) - P["x0"]) * P["normal"][0] + (np.asarray(y) - P["y0"]) * P["normal"][1]


def pass_snap(P, x, y):
    half = P["width"] / 2
    return float(round(pass_offset(P, x, y) / half) * half)


def pass_position(P, x, y):
    """Where a ridge centerline through (x, y) falls on the passes: (text, offset error in ft)."""
    o = float(pass_offset(P, x, y))
    W = P["width"]
    k = o / W
    err = (o - pass_snap(P, x, y)) * M_TO_FT
    if abs(k - round(k)) < 0.25:
        n = int(round(k))
        return (f"boundary of passes {n} / {n + 1}" if n > 0 else "field edge"), err
    return f"center of pass {int(math.floor(k)) + 1}", err


def planter_passes(field, T, systems, crs):
    """Planter pass layout: direction, reference field edge (outer edge of the first pass) and width."""
    W = PLANTER_WIDTH_FT / M_TO_FT
    # direction the ridges want: across the main flow paths (axial average, weighted by drainage)
    sx = sy = 0.0
    for sy_ in systems:
        seg = sy_["segs"][0]
        x0_, y0_ = cell_xy(T, seg[0])
        x1_, y1_ = cell_xy(T, seg[-1])
        ang = math.atan2(y1_ - y0_, x1_ - x0_) + math.pi / 2
        sx += sy_["area_ac"] * math.cos(2 * ang)
        sy += sy_["area_ac"] * math.sin(2 * ang)
    want = 0.5 * math.atan2(sy, sx) if (sx or sy) else 0.0
    poly = max(field.geoms, key=lambda g: g.area) if hasattr(field, "geoms") else field
    ring = list(poly.simplify(2.0).exterior.coords)
    edges = []
    for (ax, ay), (bx, by) in zip(ring[:-1], ring[1:]):
        L = math.hypot(bx - ax, by - ay)
        if L >= max(3 * W, 30.0):
            edges.append((L, math.atan2(by - ay, bx - ax), (ax, ay), (bx, by)))

    def adiff(a, b):
        d_ = abs((a - b) % math.pi)
        return min(d_, math.pi - d_)

    how, ref = "", None
    if PASS_DIRECTION_DEG is not None:
        th = math.radians(90 - PASS_DIRECTION_DEG)
        how = f"set by PASS_DIRECTION_DEG = {PASS_DIRECTION_DEG:g}"
        near = [e for e in edges if adiff(e[1], th) < math.radians(5)]
        if near:
            ref = max(near)
    else:
        ok = [e for e in edges if adiff(e[1], want) <= math.radians(PASS_EDGE_MAX_ANGLE)]
        if ok:
            ref = min(ok, key=lambda e: (adiff(e[1], want), -e[0]))
            th = ref[1]
            how = (f"parallel to the {ref[0] * M_TO_FT:,.0f} ft straight field edge closest to across-the-flow "
                   f"({math.degrees(adiff(th, want)):.0f} deg off)")
        else:
            th = want
            how = "across the main flow (no straight field edge within " f"{PASS_EDGE_MAX_ANGLE:g} deg of it)"
    d_ = np.array([math.cos(th), math.sin(th)])
    n_ = np.array([-d_[1], d_[0]])
    bx_, by_ = np.array(poly.exterior.coords).T
    if ref is not None:
        x0_, y0_ = ref[2]
        if np.median((bx_ - x0_) * n_[0] + (by_ - y0_) * n_[1]) < 0:
            n_ = -n_
    else:                                                 # reference = the field's outermost point on that side
        k_ = int(np.argmin(bx_ * n_[0] + by_ * n_[1]))
        x0_, y0_ = bx_[k_], by_[k_]
    o = (bx_ - x0_) * n_[0] + (by_ - y0_) * n_[1]
    t_ = (bx_ - x0_) * d_[0] + (by_ - y0_) * d_[1]
    bearing = (90 - math.degrees(math.atan2(d_[1], d_[0]))) % 180
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    a_ll = to_ll.transform(x0_ + t_.min() * d_[0], y0_ + t_.min() * d_[1])
    b_ll = to_ll.transform(x0_ + t_.max() * d_[0], y0_ + t_.max() * d_[1])
    return {"dir": d_, "normal": n_, "x0": float(x0_), "y0": float(y0_), "width": W, "how": how,
            "bearing": bearing, "tmin": float(t_.min()), "tmax": float(t_.max()), "omax": float(o.max()),
            "n_passes": int(math.ceil(o.max() / W)), "ab": (a_ll, b_ll)}


def tie_in(T, z0full, cx, cy, v, top, zc, lim=150.0, wl=None):
    """Walk out both ways along the embankment line until the ground reaches `top`. With the water level `wl`
    given, an end also stops WASCOB_TIE_IN_FT past where the ground rises above the water for good: the rest
    would only be freeboard over dry ground, holding no water.
    Returns (tL, tR, status): status "ok", "open" (no high ground within lim m) or "crosses" (the line
    drops into lower ground than the basin floor, i.e. another flow path: water would spill around)."""
    cell = T["cell"]
    res, status = [], "ok"
    tie_m = WASCOB_TIE_IN_FT / M_TO_FT
    for sgn in (-1, 1):
        tt, step = 0.0, cell / 2
        dry = None                                    # where the ground came up out of the water
        while True:
            tt += step
            if tt >= lim:
                status = "open" if status == "ok" else status
                break
            zz = sample(T, z0full, cx + sgn * tt * v[0], cy + sgn * tt * v[1])[0]
            if not np.isfinite(zz):
                status = "open" if status == "ok" else status
                break
            if zz >= top:
                break
            if wl is not None:
                dry = (dry if dry is not None else tt) if zz >= wl else None
                if dry is not None and tt - dry >= tie_m:
                    break
            if tt > 3 * cell and zz < zc - 0.15:
                status = "crosses"
                break
        res.append(sgn * tt)
    return res[0], res[1], status


def wascob_type_checks(btype):
    """NRCS 638 side slope checks for a basin type. Returns a list of problems (empty = OK)."""
    t = WASCOB_TYPES[btype]
    out_ = []
    if SETTLEMENT < SETTLEMENT_MIN_638 - 1e-9:
        out_.append(f"settlement allowance {SETTLEMENT:.0%} is under 638's {SETTLEMENT_MIN_638:.0%}")
    if t["front"] + t["back"] < WASCOB_MIN_COMBINED_SLOPE:
        out_.append(f"front + back slopes {t['front']:g}:1 + {t['back']:g}:1 are under {WASCOB_MIN_COMBINED_SLOPE:g}:1 combined")
    for side in ("front", "back"):
        if t[side] < WASCOB_STEEPEST_SLOPE:
            out_.append(f"{side} slope {t[side]:g}:1 is steeper than {WASCOB_STEEPEST_SLOPE:g}:1")
        farmed = t["grass"] == "none" or (t["grass"] == "back" and side == "front")
        if farmed and t[side] < WASCOB_FARMABLE_SLOPE:
            out_.append(f"farmed {side} slope {t[side]:g}:1 is steeper than {WASCOB_FARMABLE_SLOPE:g}:1")
    return out_


def design_basin(T, c, area_m2, P10, sed_rate_tac, cut_existing=None, H_cap=None, btype="broad"):
    """Design one WASCOB at flow-path cell c for `area_m2` of drainage. Returns a dict.

    It is worked out in a window around the basin's catchment. When the water backs up to the window's edge the
    pool would be cut off there in a straight line (and its storage counted short), so the basin is designed
    again in a wider window."""
    def at_edge(m):
        return m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()

    top = WASCOB_TYPES[btype]["top_ft"]
    for _ in range(3):
        for pad_m in BASIN_WINDOW_PADS_M:
            b = _design_basin_in_window(T, c, area_m2, P10, sed_rate_tac, cut_existing, H_cap, btype, pad_m, top)
            # the pool, or the borrow area that supplies the fill, reaches the window edge: it would be cut off there
            if not (at_edge(b["pool"]) or at_edge(b["borrow"])):
                break
        need = min_top_width_638(b["height_ft"] / (1 + SETTLEMENT))    # 638 Table 1, by settled fill height
        if need <= top + 1e-6:
            break
        top = need
    settled = b["height_ft"] / (1 + SETTLEMENT)
    if settled > WASCOB_MAX_HEIGHT_638_FT:
        b["flags"].append(f"settled height {settled:.1f} ft is over 638's {WASCOB_MAX_HEIGHT_638_FT:g} ft limit")
    # foundation cutoff where the ridge holds more than CUTOFF_WATER_FT of water (638; criteria in CPS 378)
    if "_z0full" not in T:
        T["_z0full"] = fill_nearest(T["z"])
    tt = np.linspace(b["tL"], b["tR"], max(3, int((b["tR"] - b["tL"]) / (T["cell"] / 2))))
    gz = sample(T, T["_z0full"], b["x"] + tt * b["v"][0], b["y"] + tt * b["v"][1])
    deep = (b["WL"] - gz) * M_TO_FT > CUTOFF_WATER_FT
    b["water_depth_ft"] = float(np.nanmax(b["WL"] - gz)) * M_TO_FT if np.isfinite(gz).any() else 0.0
    b["cutoff_ft"] = float(deep.sum()) * (tt[1] - tt[0]) * M_TO_FT if deep.any() else 0.0
    b["cutoff_cy"] = b["cutoff_ft"] * cutoff_area_ft2() / 27
    return b


def min_top_width_638(h_ft):
    """NRCS 638 Table 1: least top width (ft) for a settled fill height (ft)."""
    for hmax, wmin in WASCOB_TOP_WIDTH_638:
        if h_ft <= hmax:
            return wmin
    return WASCOB_TOP_WIDTH_638[-1][1]


def cutoff_area_ft2():
    return (CUTOFF_BOTTOM_FT + CUTOFF_SIDE * CUTOFF_DEPTH_FT) * CUTOFF_DEPTH_FT


def _design_basin_in_window(T, c, area_m2, P10, sed_rate_tac, cut_existing, H_cap, btype, pad_m, top_ft=None):
    cell = T["cell"]
    h, w = T["shape"]
    z0full = fill_nearest(T["z"])
    ci, cj = divmod(int(c), w)
    cx, cy, u, v, zc = basin_axis(T, c, z0full)
    # window: catchment bounding box, limited
    seeds = np.zeros(T["N"], bool)
    seeds[c] = True
    ws = catchment(T["rec"], seeds).reshape(h, w)
    ii, jj = np.nonzero(ws)
    R = int(max(400, pad_m) / cell)
    pad = int(pad_m / cell)
    r0, r1 = max(0, min(ii.min(), ci) - pad, ci - R), min(h, max(ii.max(), ci) + pad + 1, ci + R)
    c0, c1 = max(0, min(jj.min(), cj) - pad, cj - R), min(w, max(jj.max(), cj) + pad + 1, cj + R)
    rows, cols = slice(r0, r1), slice(c0, c1)
    z0 = z0full[rows, cols]
    if cut_existing is not None:
        z0 = z0 - cut_existing[rows, cols]
    X = T["x0"] + (np.arange(c0, c1) + 0.5) * cell
    Y = T["y1"] - (np.arange(r0, r1) + 0.5) * cell
    XX, YY = np.meshgrid(X, Y)
    d = (XX - cx) * u[0] + (YY - cy) * u[1]
    t = (XX - cx) * v[0] + (YY - cy) * v[1]
    bt = WASCOB_TYPES[btype]
    tw = (top_ft or bt["top_ft"]) / M_TO_FT
    fs, bs = bt["front"], bt["back"]
    fb = WASCOB_FREEBOARD_FT / M_TO_FT
    up_cells = chain(T, c, int(80 / cell), True)[2:]
    has_z = np.isfinite(T["z"][rows, cols])             # measured ground (the drone terrain)
    up_rc = [(k // w - r0, k % w - c0) for k in up_cells]
    up_rc = [(a, b_) for a, b_ in up_rc if 0 <= a < z0.shape[0] and 0 <= b_ < z0.shape[1]]
    dn_rc = [(k // w - r0, k % w - c0) for k in chain(T, c, int(80 / cell), False)[1:]]
    dn_rc = [(a, b_) for a, b_ in dn_rc if 0 <= a < z0.shape[0] and 0 <= b_ < z0.shape[1]]
    # the ground whose water drains across the ridge line (not just through its center cell: on a flat valley
    # floor water runs in parallel lines that join below it); water beyond it has gone over a divide
    line_ = (np.abs(d) <= tw / 2 + 1.5 * cell) & (np.abs(t) <= 75.0)
    seeds_l = np.zeros((h, w), bool)
    seeds_l[rows, cols] = line_
    held = ndi.binary_dilation(catchment(T["rec"], seeds_l.ravel()).reshape(h, w)[rows, cols], iterations=3)
    flags = []

    def surface(H, borrow=None):
        WL = zc + H
        top = WL + fb
        tL, tR, tie = tie_in(T, z0full, cx, cy, v, top, zc, wl=WL)
        tt = np.clip(t, tL, tR)
        dist = np.hypot(d, t - tt)
        sl = np.where(d < 0, fs, bs)
        zemb = top - np.maximum(0, dist - tw / 2) / sl
        # The side slopes end where they would on level ground at the embankment's height: where the ground
        # falls away faster than the slope (into a gully below), they never meet it and the fill would run on.
        reach = tw / 2 + np.where(d < 0, fs, bs) * max(top - zc, 0) + 2 * cell
        fill_s = np.where(dist <= reach, np.maximum(0, zemb - z0), 0.0)
        edge = (dist > reach - 1.5 * cell) & (dist <= reach)
        toe_gap = float(fill_s[edge].max()) if edge.any() else 0.0
        des = z0 + fill_s
        if borrow is not None:
            des = des - borrow
        # The water: ground below the water level that connects to the flow path just above the embankment. Only
        # the fill holds it back (past the ends of the ridge there is no wall), and water doesn't pass diagonally
        # between two cells of fill (4-connected). A pond further up the flow path that this water doesn't reach
        # is not part of the basin.
        low = (des < WL) & has_z
        lab, _ = ndi.label(low)
        ids, started = set(), False
        for a, b_ in up_rc:
            k = int(lab[a, b_])
            if k:
                ids.add(k)
                started = True
            elif started:
                break
        pool = np.isin(lab, list(ids)) if ids else np.zeros_like(low)
        # It spills when that water reaches the flow path below the embankment (around an end of the ridge).
        spill = any(pool[a, b_] and fill_s[a, b_] <= 0 and d[a, b_] > 0 for a, b_ in dn_rc)
        # ...or over a divide out of the basin's own drainage area (e.g. around an end of the ridge into another
        # channel): that water isn't held, so it doesn't count as storage either
        mine = held | ((d <= tw / 2) & (dist < reach + 10.0))
        if (pool & ~mine).sum() > 4:
            spill = True
        pool = pool & mine
        # the water reaches the end of the drone terrain: it may spread (or spill) beyond what was flown
        off_map = bool((pool & ndi.binary_dilation(~has_z)).any())
        stor = float(np.sum((WL - des)[pool])) * cell * cell
        return dict(WL=WL, top=top, tL=tL, tR=tR, tie=tie, toe_gap=toe_gap, fill_s=fill_s, pool=pool, storage=stor,
                    des=des, spill=spill, off_map=off_map)

    runoff = runoff_in(P10, CURVE_NUMBER)
    V_run = runoff / 12 / M_TO_FT * area_m2
    V_sed = sed_rate_tac * (area_m2 / M2_PER_AC) * SEDIMENT_YEARS * SEDIMENT_DELIVERY * 0.9072 / 1.35
    V_req = V_run + V_sed
    Hmax = WASCOB_MAX_FILL_FT / M_TO_FT / (1 + SETTLEMENT) - fb
    if H_cap is not None:
        Hmax = min(Hmax, H_cap)
    def earthwork(H, borrow):
        """Embankment fill at water depth H and a borrow surface that supplies it (fill + shrink)."""
        S = surface(H, borrow)
        fill_c = S["fill_s"] * (1 + SETTLEMENT)
        fill_v = float(fill_c.sum()) * cell * cell
        need = fill_v * (1 + SHRINK)
        # borrow from the basin floor nearest the embankment (stay clear of the toe)
        toe = tw / 2 + fs * float(fill_c.max()) + 3.0
        free = (S["fill_s"] <= 0) & T["field"][rows, cols]
        if T.get("borrow_keepout") is not None:          # other basins' berms: no borrow under them
            free &= ~T["borrow_keepout"][rows, cols]
        ok = free & (d < -toe)
        behind = free & (d > tw / 2 + bs * float(fill_c.max()) + 3.0)
        dseg = np.hypot(d, t - np.clip(t, S["tL"], S["tR"]))      # distance to the embankment itself
        dpool = (ndi.distance_transform_edt(~S["pool"]) * cell if S["pool"].any() else dseg) + 0.25 * dseg
        return S, fill_v, need, allocate_borrow(need, dseg, S["pool"] & ok, ok & ~S["pool"], behind, cell=cell,
                                                dist_out=dpool)

    borrow = None
    spill_cap = None
    for it in range(2):
        lo, hi = 0.05, max(Hmax, 0.1)
        if surface(hi, borrow)["spill"]:
            # Water would run around an end of the ridge before it is this deep: the highest level it holds.
            a_, b2 = 0.0, hi
            for _ in range(16):
                m_ = (a_ + b2) / 2
                if surface(m_, borrow)["spill"]:
                    b2 = m_
                else:
                    a_ = m_
            hi = spill_cap = max(a_, 0.05)
        else:
            spill_cap = None
        S_hi = surface(hi, borrow)
        if S_hi["storage"] < V_req:
            H = hi
        else:
            for _ in range(22):
                mid = (lo + hi) / 2
                if surface(mid, borrow)["storage"] >= V_req:
                    hi = mid
                else:
                    lo = mid
            H = hi
        S, fill_v, need, borrow = earthwork(H, borrow)
    cut_v = float(borrow.sum()) * cell * cell
    imported = max(0.0, need - cut_v)
    if imported > 1.0:
        # No haul-in: lower the embankment until the field can supply all of its fill.
        H0, need0, cut0 = H, need, cut_v
        while imported > 1.0 and H > 0.3:
            H = max(0.3, H - 0.25 / M_TO_FT)
            S, fill_v, need, borrow = earthwork(H, None)
            cut_v = float(borrow.sum()) * cell * cell
            imported = max(0.0, need - cut_v)
        flags.append(f"lowered {(H0 - H) * (1 + SETTLEMENT) * M_TO_FT:.1f} ft so the fill can all be borrowed in the "
                     f"field (full height needs {need0 * M3_TO_CY:,.0f} cy, only {cut0 * M3_TO_CY:,.0f} cy available)"
                     + (f"; still {imported * M3_TO_CY:,.0f} cy short" if imported > 1.0 else ""))
    S = surface(H, borrow)
    fill_c = S["fill_s"] * (1 + SETTLEMENT)
    if S["storage"] < V_req * 0.98 and spill_cap is not None and H >= spill_cap - 1e-6:
        flags.append(f"water spills around an end of the embankment above {(zc + spill_cap) * M_TO_FT:.1f} ft "
                     f"({spill_cap * M_TO_FT:.1f} ft deep): it holds {S['storage'] / V_req:.0%} of the design runoff. "
                     "Lengthen the ridge or move it")
    elif S["storage"] < V_req * 0.98:
        need_ft = None
        for hh_ in np.arange(H, 15 / M_TO_FT, 0.1):
            if surface(hh_, borrow)["storage"] >= V_req:
                need_ft = (hh_ + fb) * (1 + SETTLEMENT) * M_TO_FT
                break
        flags.append(f"short of storage at the {WASCOB_MAX_FILL_FT:g} ft limit ({S['storage'] / V_req:.0%} of the design "
                     "runoff); " + (f"needs about {need_ft:.0f} ft" if need_ft else "needs over 15 ft"))
    flags += [f"{bt['label']}: {m}" for m in wascob_type_checks(btype)]
    if S.get("off_map"):
        flags.append("the pool reaches the edge of the drone terrain: check the ground beyond what was flown")
    if S["tie"] == "open":
        flags.append("embankment doesn't tie into high ground within 150 m each side")
    elif S["tie"] == "crosses":
        flags.append("an end of the embankment runs down into another flow path: water would spill around it")
    if S["toe_gap"] > 0.5 / M_TO_FT:
        flags.append("ground drops away steeply below the embankment: its slopes don't reach the ground "
                     f"({S['toe_gap'] * M_TO_FT:.1f} ft short)")
    if area_m2 / M2_PER_AC > WASCOB_MAX_AC:
        flags.append(f"{area_m2 / M2_PER_AC:.0f} ac drains here (over {WASCOB_MAX_AC:.0f} ac)")
    des_c = z0 + fill_c - borrow
    # outlet: orifice drains the pool in DRAIN_HOURS at average half head; tile carries the full-head flow. The
    # head is from the pool's lowest finished ground (where the water drains to and the riser goes), not the
    # centerline: on a side slope that can be above the water level, which would give a huge orifice
    wet_g = des_c[S["pool"]] if S["pool"].any() else np.array([zc])
    wet_g = wet_g[np.isfinite(wet_g)]
    z_low = float(np.min(wet_g)) if wet_g.size else zc
    Hd = max(S["WL"] - min(z_low, zc), 0.15) * M_TO_FT
    q_avg = S["storage"] * FT3_PER_M3 / (DRAIN_HOURS * 3600)
    a_or = q_avg / (0.6 * math.sqrt(2 * 32.2 * Hd / 2))
    d_or = math.sqrt(4 * a_or / math.pi) * 12
    q_max = 0.6 * a_or * math.sqrt(2 * 32.2 * Hd)
    d_tile = (q_max * TILE_N / (0.463 * math.sqrt(TILE_GRADE))) ** 0.375 * 12
    dz = des_c - z0full[rows, cols]
    return {"cell": int(c), "x": float(cx), "y": float(cy), "u": u, "v": v, "rows": rows, "cols": cols,
            "zc": zc, "WL": S["WL"], "top": S["top"], "top_c": zc + (S["top"] - zc) * (1 + SETTLEMENT),
            "tL": S["tL"], "tR": S["tR"], "pool": S["pool"], "dz": dz, "fill_m3": fill_v, "cut_m3": cut_v,
            "import_m3": imported, "storage": S["storage"], "V_req": V_req, "V_run": V_run, "V_sed": V_sed,
            "area_m2": area_m2, "runoff_in": runoff,
            "height_ft": (zc + (S["top"] - zc) * (1 + SETTLEMENT) - _centerline_min(T, z0full, cx, cy, v, S["tL"], S["tR"], zc)) * M_TO_FT,
            "orifice_in": max(1.0, round(d_or * 4) / 4), "tile_in": std_tile(max(d_tile, 4)), "q_max": q_max,
            "length_ft": (S["tR"] - S["tL"]) * M_TO_FT, "flags": flags, "top_ft": tw * M_TO_FT,
            "footprint": fill_c > 0.01, "borrow": borrow > 0, "type": btype,
            "pass_pos": pass_position(T["passes"], cx, cy) if T.get("passes") else ("", 0.0),
            "base_ft": (tw + (fs + bs) * max(zc + (S["top"] - zc) * (1 + SETTLEMENT) - zc, 0)) * M_TO_FT,
            "grass_ac": float((fill_c > 0.01)[{"none": np.zeros_like(d, bool), "back": d > 0,
                                                "all": np.ones_like(d, bool)}[bt["grass"]]].sum()) * cell * cell / M2_PER_AC}


def _centerline_min(T, z0full, cx, cy, v, tL, tR, zc):
    tt = np.linspace(tL, tR, max(3, int((tR - tL) / (T["cell"] / 2))))
    g = sample(T, z0full, cx + tt * v[0], cy + tt * v[1])
    return float(np.nanmin(g)) if np.isfinite(g).any() else zc


def pick_site(T, z0full, c, ok, H_top, look_m=30.0):
    """Best embankment site at or up to look_m above flow-path cell c (cells where ok is True): the first one
    whose embankment ties into high ground on both sides at the target height. Falls back to c."""
    for x in chain(T, c, int(look_m / T["cell"]), True):
        if not ok[x]:
            continue
        cx, cy, u, v, zc = basin_axis(T, x, z0full)
        tL, tR, status = tie_in(T, z0full, cx, cy, v, zc + H_top, zc)
        if status == "ok":
            return x
    return c


def _downstream_basin(T, c, is_basin):
    """Index cell of the first basin downstream of c (following the flow), or -1."""
    rec = T["rec"]
    x = int(rec[c])
    for _ in range(100000):
        if is_basin[x]:
            return x
        nx_ = int(rec[x])
        if nx_ == x:
            return -1
        x = nx_
    return -1


_FIT_PROBLEMS = ("lowered", "cy short", "short of storage", "don't reach the ground")


def design_basin_typed(T, c, area_m2, P10, sed_rate):
    """Design the basin as WASCOB_TYPE, or with "auto" as the first type in WASCOB_TYPE_ORDER that fits:
    all its fill borrowed in the field at full height, full design storage, and slopes that reach the ground.
    If none fits, the type that stores the most (then needs the least fill)."""
    if WASCOB_TYPE != "auto":
        b = design_basin(T, c, area_m2, P10, sed_rate, btype=WASCOB_TYPE)
        b["type_why"] = "set by WASCOB_TYPE"
        return b
    tried = []
    for bt in WASCOB_TYPE_ORDER:
        b = design_basin(T, c, area_m2, P10, sed_rate, btype=bt)
        probs = [f for f in b["flags"] if any(k in f for k in _FIT_PROBLEMS)]
        if not probs:
            b["type_why"] = ("fits" if not tried else
                             "; ".join(f"{WASCOB_TYPES[x[0]]['label'].lower()} doesn't fit ({x[1]})" for x in tried))
            return b
        tried.append((bt, probs[0]))
        b["_score"] = (min(b["storage"] / max(b["V_req"], 1e-9), 1.0), -b["fill_m3"])
        tried[-1] = (bt, probs[0], b)
    best = max(tried, key=lambda x: x[2]["_score"])[2]
    best["type_why"] = "no type fits fully; this one stores the most"
    return best


def wascob_series(T, sysd, P10):
    """Place and design WASCOBs along a flow system, downstream first."""
    cell = T["cell"]
    acc = T["acc"]
    netcells = sorted({c for seg in sysd["segs"] for c in seg})
    net = np.zeros(T["N"], bool)
    net[netcells] = True
    cand = net & (acc >= WASCOB_MIN_AC * M2_PER_AC) & (T["edge_dist"].ravel() >= EDGE_SETBACK_M)
    if not cand.any():
        return [], "not enough drainage inside the field for a basin"
    sed_rate = float(np.nanmean(T["soil_loss"][T["field"]]))
    # start: walk up the main stem from the exit to the first candidate cell
    start = None
    for c in reversed(sysd["segs"][0]):
        if cand[c]:
            start = c
            break
    if start is None:
        return [], "no flow path cell far enough inside the field"
    z0full = fill_nearest(T["z"])
    H_top = WASCOB_TARGET_FILL_FT / M_TO_FT / (1 + SETTLEMENT)
    covered = np.zeros(T["N"], bool)
    basins, queue, parent = [], [(start, -1)], []
    while queue and len(basins) < 25:
        c, par = queue.pop(0)
        if covered[c]:
            continue
        c = pick_site(T, z0full, c, cand & ~covered, H_top)
        b = design_basin(T, c, acc[c], P10, sed_rate, btype=WASCOB_TYPE_ORDER[0] if WASCOB_TYPE == "auto" else WASCOB_TYPE,
                         H_cap=WASCOB_TARGET_FILL_FT / M_TO_FT / (1 + SETTLEMENT) - WASCOB_FREEBOARD_FT / M_TO_FT)
        b["parent"] = par
        k = len(basins)
        basins.append(b)
        m = np.zeros(T["shape"], bool)
        m[b["rows"], b["cols"]] = b["pool"] | b["footprint"] | (b["borrow"] > 0)
        covered |= m.ravel()
        # next sites: flow-path cells above this pool, far enough up that the next ridge's back slope (at the
        # target height) ends before this pool's edge, so the ridges and borrow areas don't overlap
        bt_ = WASCOB_TYPES[WASCOB_TYPE_ORDER[0] if WASCOB_TYPE == "auto" else WASCOB_TYPE]
        back_m = bt_["back"] * (H_top + WASCOB_FREEBOARD_FT / M_TO_FT) * (1 + SETTLEMENT) + bt_["top_ft"] / M_TO_FT / 2
        ent = np.flatnonzero(net & ~covered & m.ravel()[T["rec"]])
        for e in ent.tolist():
            ch = chain(T, e, int((10 + back_m) / cell), True)
            e2 = next((x for x in reversed(ch) if net[x] and cand[x] and not covered[x]), None)
            if e2 is not None:
                queue.append((e2, k))
        parent.append(par)
    # pass 2: each basin only holds the runoff from its own (incremental) drainage area. Which basin is
    # upstream of which comes from the flow (not from whose pool a site was found next to). A basin with
    # almost nothing of its own draining to it is dropped: the basins above it already hold that water.
    cells, final = _series_designs(T, [b["cell"] for b in basins], P10, sed_rate)
    # A ridge that crosses two branches of the flow path (near where they join) is tried as one smaller basin on
    # each branch instead, upstream where they are apart. The whole layout's cost decides, as long as no more
    # basins fall outside the limits.
    if SPLIT_BRANCHES:
        tried = set()
        for _ in range(4):
            cost0 = add_costs(T, final)
            nflag0 = sum(1 for q in final if any(not f.startswith(("tile:", "tile outlet:")) for f in q["flags"]))
            swap = None
            for b in final:
                if b["cell"] in tried:
                    continue
                tried.add(b["cell"])
                ss = split_sites(T, b, net)
                if not ss or any(x in cells for x in ss):
                    continue
                c2, f2 = _series_designs(T, [c for c in cells if c != b["cell"]] + ss, P10, sed_rate)
                if add_costs(T, f2) < cost0 and sum(1 for q in f2 if any(not f.startswith(("tile:", "tile outlet:")) for f in q["flags"])) <= nflag0:
                    swap = (c2, f2)
                    break
            if swap is None:
                break
            cells, final = swap
    add_costs(T, final)
    for k, b in enumerate(final):
        b["id"] = f"{sysd['id']}{k + 1}"
    return final, ""


def basin_mask(T, b, key):
    """A basin's footprint / borrow / pool as a full-grid mask."""
    m = np.zeros(T["shape"], bool)
    m[b["rows"], b["cols"]] = b[key]
    return m


def berms_in_borrow(T, designs):
    """For each basin whose borrow area runs under another basin's berm: (index, the other berms, widened 2
    cells, as a full-grid mask) - it should be designed again with no borrow there."""
    fps = [ndi.binary_dilation(basin_mask(T, b, "footprint"), iterations=2) for b in designs]
    out_ = []
    for k, b in enumerate(designs):
        others = np.zeros(T["shape"], bool)
        for j, f in enumerate(fps):
            if j != k:
                others |= f
        if (basin_mask(T, b, "borrow") & others).any():
            out_.append((k, others))
    return out_


def design_with_keepout(T, keepout, fn):
    """fn() with borrow kept off the keepout mask."""
    old = T.get("borrow_keepout")
    T["borrow_keepout"] = keepout
    try:
        return fn()
    finally:
        T["borrow_keepout"] = old


def _series_designs(T, cells, P10, sed_rate):
    """Design basins at these cells as one series: each holds only the runoff from its own (incremental)
    drainage area. Which basin is upstream of which comes from the flow. A basin with almost nothing of its own
    draining to it is dropped: the basins above it already hold that water. Returns (cells kept, designs)."""
    acc = T["acc"]
    cells = list(dict.fromkeys(int(c) for c in cells))
    min_inc = 0.25 * WASCOB_MIN_AC * M2_PER_AC
    while True:
        is_b = np.zeros(T["N"], bool)
        is_b[cells] = True
        down = {c: _downstream_basin(T, c, is_b) for c in cells}
        inc = {c: acc[c] - sum(acc[k] for k in cells if down[k] == c) for c in cells}
        weak = [c for c in cells if inc[c] < min_inc and any(down[k] == c for k in cells)]
        if not weak:
            break
        cells.remove(min(weak, key=lambda c: inc[c]))
    final = []

    def one(c):
        nb = design_basin_typed(T, c, max(inc[c], T["cell"] ** 2), P10, sed_rate)
        nb["parent"] = cells.index(down[c]) if down[c] in cells else -1
        nb["total_area_m2"] = acc[c]
        return nb
    for c in cells:
        final.append(one(c))
    # a basin's borrow can't be dug where the next basin's berm goes: design those again without it
    for k, ko in berms_in_borrow(T, final):
        final[k] = design_with_keepout(T, ko, lambda: one(cells[k]))
    return cells, final


# ==========================================
# GRASSED WATERWAY DESIGN (NRCS 412)
# ==========================================
def parabola(T_ft, D_ft):
    A = 2.0 / 3.0 * T_ft * D_ft
    P = T_ft + 8.0 * D_ft ** 2 / (3.0 * T_ft)
    return A, A / P


def trapezoid(B_ft, D_ft, z=None):
    z = WW_SIDE_SLOPE if z is None else z
    A = (B_ft + z * D_ft) * D_ft
    P = B_ft + 2.0 * D_ft * math.sqrt(1.0 + z * z)
    return A, A / P


def xsec(W_ft, D_ft):
    """Flow area and hydraulic radius of the waterway at depth D_ft. W_ft is the width the design varies: the top
    width of a parabolic channel, the bottom width of a trapezoid (WW_SHAPE)."""
    return trapezoid(W_ft, D_ft) if WW_SHAPE == "trapezoid" else parabola(W_ft, D_ft)


def top_width(W_ft, D_ft):
    """Top width (ft) at depth D_ft of the channel whose design width is W_ft."""
    return W_ft + 2.0 * WW_SIDE_SLOPE * D_ft if WW_SHAPE == "trapezoid" else W_ft


def flat_enough(W_ft, D_ft):
    """Parabola: its edge (steepest) slope, T / 4D, is no steeper than WW_SIDE_SLOPE:1. A trapezoid's sides are
    built at that slope."""
    return WW_SHAPE == "trapezoid" or W_ft >= 4.0 * WW_SIDE_SLOPE * D_ft - 1e-6


def retardance_n(VR, cls):
    """Manning n of a grass lining from its retardance class and V x R (ft2/s): Temple et al. (1987)."""
    ci = WW_RETARD_CI[cls] if isinstance(cls, str) else float(cls)
    lv = math.log(max(VR, 0.01))
    return math.exp(ci * (0.0133 * lv * lv - 0.0954 * lv + 0.297) - 4.16)


def flow_at(T_ft, D_ft, s, n_or_cls):
    """Discharge (cfs) and Manning n of the channel at this depth; a retardance class sets n from V x R."""
    A, R = xsec(T_ft, D_ft)
    if not isinstance(n_or_cls, str):
        return 1.486 / n_or_cls * A * R ** (2 / 3) * math.sqrt(s), float(n_or_cls)
    n = 0.03
    for _ in range(30):                                    # n depends on the velocity it gives
        V = 1.486 / n * R ** (2 / 3) * math.sqrt(s)
        n2 = retardance_n(V * R, n_or_cls)
        if abs(n2 - n) < 1e-5:
            break
        n = 0.5 * (n + n2)
    return 1.486 / n * A * R ** (2 / 3) * math.sqrt(s), n


def depth_for(Q, T_ft, n, s):
    """Flow depth (ft) carrying Q in the channel of design width T_ft (see xsec); n is a Manning n or a
    retardance class."""
    lo, hi = 0.01, 15.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if flow_at(T_ft, mid, s, n)[0] >= Q:
            hi = mid
        else:
            lo = mid
    return hi


def size_waterway(Q, s):
    """Top width (narrowest that keeps the velocity under the limit in short grass), design depth (tall grass +
    freeboard), velocity and a flag. Returns (T ft, D ft, V ft/s, flag)."""
    r = size_waterway_full(Q, s)
    return r["T"], r["D"], r["V"], r["flag"]


def size_waterway_full(Q, s):
    """Narrowest channel that keeps the velocity under the limit in short grass, then the depth that carries the
    flow in tall grass + freeboard. Parabolic: the top width is varied; trapezoid: the bottom width (side slopes
    WW_SIDE_SLOPE). T = top width at the design depth, B = bottom width (0 for a parabola)."""
    s = max(s, 0.002)
    flag = ""
    trap = WW_SHAPE == "trapezoid"
    w0 = WW_MIN_BOTTOM_FT if trap else WW_MIN_TOP_FT
    for W_ft in np.arange(w0, WW_MAX_TOP_FT + 0.1, 1.0):
        Ds = depth_for(Q, W_ft, WW_RETARD_STABILITY, s)
        V = Q / xsec(W_ft, Ds)[0]
        if V > WW_PERMISSIBLE_V or (trap and top_width(W_ft, Ds) < WW_MIN_TOP_FT):
            continue
        Dc = depth_for(Q, W_ft, WW_RETARD_CAPACITY, s)
        if flat_enough(W_ft, Dc + WW_FREEBOARD_FT):
            break
    else:
        flag = (f"{V:.1f} ft/s even at {WW_MAX_TOP_FT} ft wide: too steep for grass alone" if V > WW_PERMISSIBLE_V else
                f"needs more than {WW_MAX_TOP_FT} ft of top width to keep the sides {WW_SIDE_SLOPE:g}:1 or flatter")
    Dc = depth_for(Q, W_ft, WW_RETARD_CAPACITY, s)
    Vc = Q / xsec(W_ft, Dc)[0]
    D = Dc + WW_FREEBOARD_FT
    T_ft = top_width(W_ft, D)
    if trap and T_ft > WW_MAX_TOP_FT + 0.5 and not flag:
        flag = f"{T_ft:.0f} ft wide at the top: over the {WW_MAX_TOP_FT:g} ft limit"
    return {"T": float(T_ft), "B": float(W_ft) if trap else 0.0, "D": D, "V": float(V), "flag": flag, "Ds": Ds,
            "Dc": Dc, "Vc": float(Vc), "n_s": flow_at(W_ft, Ds, s, WW_RETARD_STABILITY)[1],
            "n_c": flow_at(W_ft, Dc, s, WW_RETARD_CAPACITY)[1], "shape": WW_SHAPE,
            "z": WW_SIDE_SLOPE if trap else None}


def peak_q10(T, c, depths):
    """Rational-method 10-year peak (cfs) at cell c; Kirpich time of concentration."""
    A_ac = T["acc"][c] / M2_PER_AC
    L_ft = max(T["flen"][c] * M_TO_FT, 50)
    H = max(T["zup"][c] - T["zs"].ravel()[c], 0.1)
    S = max(H / max(T["flen"][c], 1), 0.002)
    tc = max(0.0078 * L_ft ** 0.77 * S ** -0.385, 5.0)
    i = depth_at(depths, tc) / (tc / 60)
    return RUNOFF_C * i * A_ac, tc


def smooth_line(T, seg):
    x, y = cell_xy(T, seg)
    k = 5
    if len(seg) > k:
        x = np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")
        y = np.convolve(np.pad(y, k // 2, mode="edge"), np.ones(k) / k, "valid")
    return x, y


def ww_centerline(T, cells):
    """Waterway centerline along these flow-path cells, smoothed into long easy bends. The ends stay put (a branch
    still meets the channel it joins)."""
    x, y = cell_xy(T, cells)
    sg = WW_LINE_SMOOTH_M / T["cell"]
    if len(cells) > 4 and sg > 0:
        xs, ys = ndi.gaussian_filter1d(x, sg, mode="nearest"), ndi.gaussian_filter1d(y, sg, mode="nearest")
        k = np.arange(len(x))
        pin = np.exp(-np.minimum(k, k[::-1]) / max(sg, 1.0))     # 1 at the ends, fading inward
        x, y = xs + (x - xs) * pin, ys + (y - ys) * pin
    return x, y


def ease_along(v, st, span_m):
    """Smooth a per-station value along the line (no sudden width or depth change between reaches)."""
    if len(v) < 3:
        return v
    ds = max(float(np.median(np.diff(st))), 1e-6)
    return ndi.uniform_filter1d(v, max(3, int(span_m / ds)), mode="nearest")


def waterway(T, sysd, depths, lines_only=None):
    """Grassed waterway along every flow path of a system (or only the lines numbered in lines_only, 0 = main
    stem); returns reaches and the shaped surface."""
    cell = T["cell"]
    acc = T["acc"]
    h, w = T["shape"]
    zfull = fill_nearest(T["z"])
    design = np.full((h, w), np.nan)
    reaches, lines = [], []
    for si, seg in enumerate(sysd["segs"]):
        if lines_only is not None and si not in lines_only:
            continue
        s_cells = [c for c in seg if acc[c] >= WW_START_AC * M2_PER_AC]
        if len(s_cells) < 5:
            continue
        x, y = ww_centerline(T, s_cells)
        line = LineString(np.column_stack((x, y)))
        st = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        thal = ndi.uniform_filter1d(np.array([zfull.ravel()[c] for c in s_cells]), max(3, int(15 / cell)), mode="nearest")
        Tw = np.zeros(len(s_cells))
        Bw = np.zeros(len(s_cells))
        Dd = np.zeros(len(s_cells))
        nre = max(1, int(math.ceil(st[-1] / WW_REACH_M)))
        edges = np.linspace(0, st[-1], nre + 1)
        for r in range(nre):
            m = (st >= edges[r]) & (st <= edges[r + 1] + 1e-6)
            k_ = np.flatnonzero(m)
            c_dn = s_cells[k_[-1]]
            Q, tc = peak_q10(T, c_dn, depths)
            sl = max((thal[k_[0]] - thal[k_[-1]]) / max(st[k_[-1]] - st[k_[0]], 1), 0.002)
            z_ = size_waterway_full(Q, sl)
            Tf, Df, V, flag = z_["T"], z_["D"], z_["V"], z_["flag"]
            Tw[m], Dd[m], Bw[m] = Tf / M_TO_FT, Df / M_TO_FT, z_["B"] / M_TO_FT
            reaches.append({"seg": si, "sta0": edges[r] * M_TO_FT, "sta1": edges[r + 1] * M_TO_FT,
                            "area_ac": acc[c_dn] / M2_PER_AC, "Q": Q, "tc": tc, "slope": sl, "T": Tf, "D": Df,
                            "V": V, "flag": flag, "Dc": z_["Dc"], "Vc": z_["Vc"], "n_s": z_["n_s"],
                            "n_c": z_["n_c"], "B": z_["B"], "shape": z_["shape"], "z": z_["z"]})
        # widths and depths change gradually, and the channel never gets narrower or shallower downstream
        Tw = np.maximum.accumulate(ease_along(Tw, st, 30.0))
        Bw = np.maximum.accumulate(ease_along(Bw, st, 30.0))
        Dd = np.maximum.accumulate(ease_along(Dd, st, 30.0))
        # bottom: natural ground at the waterway edges minus the depth, smoothed, always downhill
        dx, dy = np.gradient(x), np.gradient(y)
        nrm = np.hypot(dx, dy) + 1e-9
        px, py = -dy / nrm, dx / nrm
        eL = sample(T, zfull, x + px * Tw / 2, y + py * Tw / 2)
        eR = sample(T, zfull, x - px * Tw / 2, y - py * Tw / 2)
        edge = np.where(np.isfinite(eL + eR), (eL + eR) / 2, thal)
        bot = ndi.uniform_filter1d(edge - Dd, max(3, int(15 / cell)), mode="nearest")
        bot = np.minimum.accumulate(bot)
        # a branch: its bottom meets the bottom of the channel it joins, easing down to it (no drop, no step up)
        if lines:
            pe = Point(x[-1], y[-1])
            near = min(lines, key=lambda L_: L_["line"].distance(pe))
            if near["line"].distance(pe) <= 3 * cell + Tw[-1] / 2:
                tgt = float(np.interp(near["line"].project(pe), near["st"], near["bot"]))
                gap = tgt - bot[-1]
                if gap < 0:
                    fr = np.clip(1 - (st[-1] - st) / WW_JUNCTION_BLEND_M, 0, 1)
                    bot = bot + gap * fr * fr * (3 - 2 * fr)
                else:
                    bot = np.maximum(bot, tgt)
                bot = np.minimum.accumulate(bot)
        top_e = bot + Dd
        # shape the cells near the line
        # tie-in width per station: at least WW_TIE_M, and enough that the blend is no steeper than WW_TIE_SLOPE
        gap = np.nanmax(np.abs(np.vstack([eL - top_e, eR - top_e])), axis=0)
        tieW = np.clip(np.nan_to_num(gap) * WW_TIE_SLOPE, WW_TIE_M, 30.0)
        half = Tw.max() / 2 + tieW.max()
        bb = line.buffer(half).bounds
        r0, r1 = max(0, int((T["y1"] - bb[3]) / cell)), min(h, int((T["y1"] - bb[1]) / cell) + 1)
        c0, c1 = max(0, int((bb[0] - T["x0"]) / cell)), min(w, int((bb[2] - T["x0"]) / cell) + 1)
        XX, YY = np.meshgrid(T["x0"] + (np.arange(c0, c1) + 0.5) * cell, T["y1"] - (np.arange(r0, r1) + 0.5) * cell)
        P = shapely.points(XX.ravel(), YY.ravel())
        dist = shapely.distance(line, P)
        pos = shapely.line_locate_point(line, P)
        Ti = np.interp(pos, st, Tw)
        b_i, te_i, D_i = np.interp(pos, st, bot), np.interp(pos, st, top_e), np.interp(pos, st, Dd)
        ex = zfull[r0:r1, c0:c1].ravel()
        xr = dist / np.maximum(Ti / 2, 1e-6)
        if WW_SHAPE == "trapezoid":                        # flat bottom, straight side slopes up to the top width
            B_i = np.interp(pos, st, Bw)
            zd = np.where(xr <= 1, b_i + np.clip((dist - B_i / 2) / WW_SIDE_SLOPE, 0, D_i), np.nan)
        else:
            zd = np.where(xr <= 1, b_i + D_i * xr ** 2, np.nan)
        tw_i = np.interp(pos, st, tieW)
        tie = (xr > 1) & (dist <= Ti / 2 + tw_i)
        fr = np.clip((dist - Ti / 2) / tw_i, 0, 1)
        ease = fr * fr * (3 - 2 * fr)                      # smooth start and finish, no sharp break
        zd = np.where(tie, te_i + (ex - te_i) * ease, zd)
        cur = design[r0:r1, c0:c1].ravel()
        design[r0:r1, c0:c1] = np.fmin(cur, zd).reshape(r1 - r0, c1 - c0)
        lines.append({"line": line, "st": st, "T": Tw, "B": Bw, "D": Dd, "bot": bot, "thal": thal, "edge": edge,
                      "seg": si})
    shaped = np.isfinite(design)
    dz = np.where(shaped, design - zfull, 0.0)
    area = shaped.sum() * cell * cell
    # balance: extra cut is spread beside the waterway (or missing fill is borrowed there) in a thin band.
    cut0 = float(-dz[dz < 0].sum()) * cell * cell
    fill0 = float(dz[dz > 0].sum()) * cell * cell
    spread = {"t_ft": 0.0, "width_ft": 0.0, "mask": np.zeros((h, w), bool)}
    flags = sorted({r["flag"] for r in reaches if r["flag"]})
    if reaches and abs(cut0 - fill0 * (1 + SHRINK)) > 1.0:
        F = cut0 / (1 + SHRINK) - fill0                  # > 0: spread this much; < 0: borrow fill*(1+S) - cut
        need = F if F > 0 else fill0 * (1 + SHRINK) - cut0
        dist = ndi.distance_transform_edt(~shaped) * cell
        room = T["field"] & T["valid"] & ~shaped
        for Wb in np.arange(4.0, 80.1, 2.0):
            band = room & (dist > 0) & (dist <= Wb)
            # ramps up over the first quarter, full thickness, then a long feather over the outer half so the
            # surface keeps draining toward the waterway (no ridge holding water back on the field side)
            wt = np.where(band, np.clip(np.minimum(dist / (0.25 * Wb), (Wb - dist) / (0.5 * Wb)), 0, 1), 0.0)
            tot = float(wt.sum()) * cell * cell
            if tot > 0 and need / tot <= WW_SPREAD_MAX_FT / M_TO_FT:
                break
        t_m = need / tot if tot > 0 else 0.0
        dz = dz + np.sign(F) * t_m * wt
        spread = {"t_ft": float(np.sign(F) * t_m * M_TO_FT), "width_ft": float(Wb * M_TO_FT), "mask": band}
        if t_m > WW_SPREAD_MAX_FT / M_TO_FT * 1.01:
            flags.append(f"not enough room beside the waterway to balance the earthwork within "
                         f"{WW_SPREAD_MAX_FT:g} ft ({t_m * M_TO_FT:.1f} ft needed)")
    return {"reaches": reaches, "lines": lines, "dz": dz, "cut_m3": float(-dz[dz < 0].sum()) * cell * cell,
            "fill_m3": float(dz[dz > 0].sum()) * cell * cell, "area_ac": area / M2_PER_AC,
            "length_ft": sum(L["st"][-1] for L in lines) * M_TO_FT, "spread": spread, "flags": flags}


def recommend(sysd, W, B, berr):
    """Pick WASCOBs or a waterway for one flow system, with the reason."""
    slope = np.median([r["slope"] for r in W["reaches"]]) if W["reaches"] else 0.0
    b_ok = bool(B) and not any(b["flags"] for b in B)
    w_ok = bool(W["reaches"]) and not W["flags"]
    if sysd["area_ac"] > 200:
        return "engineered", ("over 200 ac drains through here: needs an engineered channel or grade "
                              "stabilization structure (NRCS 410) - talk to NRCS")
    prefer_b = sysd["gully"] and slope >= 0.015 and sysd["area_ac"] <= 3 * WASCOB_MAX_AC
    if prefer_b and b_ok:
        return "wascob", (f"gully on a {slope:.1%} grade with {sysd['area_ac']:.0f} ac: WASCOBs keep the "
                          "field farmable, trap sediment and stop the gully from re-forming")
    if w_ok:
        why = (f"{sysd['area_ac']:.0f} ac drains through here on a {slope:.1%} grade: a grassed waterway carries "
               "it safely")
        if prefer_b and B:
            nb = sum(1 for b in B if b["flags"])
            why += f" (WASCOBs: {nb} of {len(B)} basins don't fit the limits)"
        return "waterway", why
    if b_ok:
        return "wascob", "the waterway would be too steep for grass; WASCOBs break up the slope"
    return "engineered", ("neither a grass waterway nor farmable WASCOBs fit (" +
                          "; ".join(W["flags"][:1] + ([f"{sum(1 for b in B if b['flags'])} of {len(B)} basins don't fit"] if B else [])
                                    + ([berr] if berr else []))
                          + "): needs grade stabilization (NRCS 410) or a rock-lined channel")


# ==========================================
# ZONES / PRESCRIPTIONS
# ==========================================
def zone_grid(O, value, valid, field_mask):
    f = max(1, int(round(ZONE_CELL_M / O["cell"])))
    v, _ = block_mean(value, valid & field_mask, f)
    _, frac = block_mean(np.ones_like(value), field_mask, f)
    ok = frac >= 0.5
    v = np.where(ok, v, np.nan)
    vs = ndi.median_filter(fill_nearest(v), 3)
    vs = np.where(ok & np.isfinite(vs), vs, np.nan)
    qs = np.nanpercentile(vs, np.linspace(0, 100, N_ZONES + 1)[1:-1])
    zone = np.where(ok, np.digitize(vs, qs) + 1, 0)
    tr = O["tr"] * Affine.scale(f, f)
    return zone, tr, f


def rx_polygons(rate, valid, tr, crs):
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
    polys, vals = [], []
    for g, val in rio_features.shapes(rate.astype(np.float32), mask=valid, transform=tr):
        polys.append(shp_transform(to_ll, shape(g)))
        vals.append(float(val))
    return polys, vals


# ==========================================
# PDF HELPERS
# ==========================================
def banner(ax, title, sub):
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor=NAVY, edgecolor="none"))
    ax.text(0.07, 0.942, title.upper(), color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.07, 0.918, sub, color="#D0DCE8", fontsize=8.5, va="center")


def style_table(t, fs=8):
    t.auto_set_font_size(False)
    t.set_fontsize(fs)
    for (r, c), cl in t.get_celld().items():
        cl.set_edgecolor("#D0D7DE")
        if r == 0:
            cl.set_facecolor(NAVY)
            cl.set_text_props(color="white", fontweight="bold")


def table(ax, rows, cols, bbox, widths=None, fs=7.6, left=True):
    """Table whose row heights follow the number of text lines in each row."""
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", bbox=bbox, colWidths=widths)
    style_table(t, fs)
    if not cols:
        for (r, c_), cl in t.get_celld().items():
            cl.set_facecolor("white")
            cl.set_text_props(color="#222222", fontweight="normal")
    first = 1 if cols else 0
    if left:
        for r in range(first, len(rows) + first):
            t[r, 0].set_text_props(ha="left", fontweight="bold")
    allrows = ([list(cols)] if cols else []) + [list(r) for r in rows]
    lines = [max(str(x).count("\n") + 1 for x in r) + 0.6 for r in allrows]
    tot = sum(lines)
    for (r, c_), cl in t.get_celld().items():
        cl.set_height(bbox[3] * lines[r] / tot)
    return t


def page(title, sub=""):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle(title, fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    if sub:
        fig.text(0.5, 0.94, textwrap.fill(sub, 120), ha="center", va="top", fontsize=7.8, color="#555555")
    return fig


def foot(fig, txt):
    fig.text(0.06, 0.03, textwrap.fill(txt, 140), fontsize=6.8, color="#666666", va="bottom")


def mapax(fig, rect, CTX, ext=None, alpha=1.0):
    ax = fig.add_axes(rect)
    ext = ext or CTX["ext"]
    ax.imshow(CTX["rgb"], extent=CTX["rgb_ext"], origin="upper", alpha=alpha, zorder=0)
    fx, fy = CTX["field"].exterior.xy if hasattr(CTX["field"], "exterior") else ([], [])
    for p in (CTX["field"].geoms if hasattr(CTX["field"], "geoms") else [CTX["field"]]):
        x, y = p.exterior.xy
        ax.plot(x, y, color="white", lw=1.2, zorder=5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    scalebar(ax, ext)
    return ax


def scalebar(ax, ext):
    span = (ext[1] - ext[0]) * M_TO_FT
    L = next(v for v in (50, 100, 200, 500, 1000, 2000, 5000, 10000) if v > span / 6)
    x0, y0 = ext[0] + (ext[1] - ext[0]) * 0.04, ext[2] + (ext[3] - ext[2]) * 0.04
    ax.plot([x0, x0 + L / M_TO_FT], [y0, y0], color="white", lw=3, zorder=8, solid_capstyle="butt")
    ax.plot([x0, x0 + L / M_TO_FT], [y0, y0], color="#191919", lw=1.4, zorder=9, solid_capstyle="butt")
    ax.text(x0 + L / M_TO_FT / 2, y0 + (ext[3] - ext[2]) * 0.012, f"{L} ft", ha="center", fontsize=6.5,
            color="#191919", zorder=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.6))


def legend(ax, handles, loc="upper right"):
    lg = ax.legend(handles=handles, loc=loc, fontsize=6.8, framealpha=0.92)
    lg.get_frame().set_edgecolor("#BBBBBB")


def cbar(fig, rect, cmap, norm, label, ticks=None):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    return cb


def hillshade(z, cell):
    zf = fill_nearest(z)
    gy, gx = np.gradient(zf, cell)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)


# ==========================================
# MAIN
# ==========================================
def main():
    for p in (ORTHO_PATH, DEM_PATH):
        if not os.path.isfile(p):
            sys.exit(f"ERROR: input not found: {p}")
    if not is_elevation(DEM_PATH):
        sys.exit(f"ERROR: {DEM_PATH} is a colored image of the terrain (RGB pixels), not elevations, so gullies and "
                 "flow paths would be computed from colors. Download the elevation GeoTIFF from WebODM "
                 "(Download Assets > Terrain Model / Surface Model GeoTIFF) and point DEM_PATH at it.")
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Reading the orthophoto...")
    O = read_ortho()
    crs = O["crs"]
    field = field_polygon(O)
    fmask = rasterize(field, O["tr"], O["shape"]) & O["mask"]
    c = field.centroid
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = to_ll.transform(c.x, c.y)
    field_ac = field.area / M2_PER_AC
    print(f"Field: {field_ac:,.1f} ac at {lat:.5f}, {lon:.5f}")

    idx, idx_name, green, extra = indices(O["bands"])
    cover = float(green[fmask].mean())
    state = CROP_STATE if CROP_STATE in ("on", "off") else ("on" if cover > CROP_ON_COVER else "off")
    print(f"Green cover {cover:.0%}: crop {state.upper()}")

    # display background (ortho RGB)
    b = O["bands"]
    if "blue" in b:
        rgb = np.dstack([b["red"], b["green"], b["blue"]])
    else:
        rgb = np.dstack([b.get("red"), b.get("green"), b.get("green")])
    st = max(1, int(max(rgb.shape[:2]) / 1800))
    rgb_d = np.clip(rgb[::st, ::st] / max(np.percentile(rgb[fmask], 99.5), 1e-3), 0, 1)
    rgb_d = np.dstack([rgb_d, O["mask"][::st, ::st].astype(float)])
    h, w = O["shape"]
    oext = [O["tr"].c, O["tr"].c + w * O["tr"].a, O["tr"].f + h * O["tr"].e, O["tr"].f]
    fb = field.bounds
    pad = 0.04 * max(fb[2] - fb[0], fb[3] - fb[1])
    CTX = {"rgb": rgb_d, "rgb_ext": oext, "field": field, "ext": [fb[0] - pad, fb[2] + pad, fb[1] - pad, fb[3] + pad]}
    R = {"state": state, "cover": cover, "idx_name": idx_name, "field_ac": field_ac, "lat": lat, "lon": lon}
    bmps, outputs = [], []

    # ---------- crop on: plant health ----------
    f_h = max(1, int(round(HEALTH_CELL_M / O["cell"])))
    tr_h = O["tr"] * Affine.scale(f_h, f_h)
    if state == "on":
        hv, frac = block_mean(idx, fmask & np.isfinite(idx), f_h)
        hv = np.where(frac > 0.5, hv, np.nan)
        med = float(np.nanmedian(hv))
        sd = float(np.nanmedian(np.abs(hv - med)) * 1.4826) or 1e-3
        zsc = (ndi.median_filter(fill_nearest(hv), 3) - med) / sd
        zsc = np.where(np.isfinite(hv), zsc, np.nan)
        R["health"] = {"z": zsc, "tr": tr_h, "med": med, "sd": sd}
        cls = {"Much below average": float(np.mean(zsc[np.isfinite(zsc)] < -1.5)),
               "Below average": float(np.mean((zsc[np.isfinite(zsc)] >= -1.5) & (zsc[np.isfinite(zsc)] < -0.5))),
               "Average": float(np.mean(np.abs(zsc[np.isfinite(zsc)]) <= 0.5)),
               "Above average": float(np.mean(zsc[np.isfinite(zsc)] > 0.5))}
        R["health_classes"] = cls
        weak = ndi.binary_opening(np.nan_to_num(zsc, nan=0) < -1.5, iterations=1)
        lab, n = ndi.label(weak)
        pts = []
        for k in range(1, n + 1):
            m = lab == k
            a = m.sum() * HEALTH_CELL_M ** 2 * (f_h * O["cell"] / HEALTH_CELL_M) ** 2
            if a < SCOUT_MIN_AREA_M2:
                continue
            ii, jj = np.nonzero(m)
            kmin = np.argmin(zsc[ii, jj])
            x, y = tr_h * (jj[kmin] + 0.5, ii[kmin] + 0.5)
            lo_, la_ = to_ll.transform(x, y)
            pts.append({"area_ac": a / M2_PER_AC, "z": float(np.mean(zsc[m])), "x": x, "y": y, "lon": lo_, "lat": la_})
        pts = sorted(pts, key=lambda p: -p["area_ac"])[:MAX_SCOUT_POINTS]
        for i_, p in enumerate(pts):
            p["id"] = f"S{i_ + 1}"
            p["desc"] = f"{p['area_ac']:.2f} ac, {p['z']:.1f} sd below field average {idx_name}"
        R["scout"] = pts
        if pts:
            write_gpx(out("scouting_points.gpx"), pts)
            with open(out("scouting_points.csv"), "w") as f:
                f.write("id,lat,lon,area_ac,health_sd\n")
                for p in pts:
                    f.write(f"{p['id']},{p['lat']:.7f},{p['lon']:.7f},{p['area_ac']:.3f},{p['z']:.2f}\n")
            outputs += ["scouting_points.gpx", "scouting_points.csv"]
        write_geotiff(out("plant_health_index.tif"), hv, tr_h, crs, nodata=-9999)
        outputs.append("plant_health_index.tif")
        cov, _ = block_mean(green.astype(float), fmask, max(1, int(round(5.0 / O["cell"]))))
        R["canopy"] = (cov, O["tr"] * Affine.scale(*(2 * [max(1, int(round(5.0 / O["cell"])))])))
        zone_val, zone_valid = idx, np.isfinite(idx)
        presc = PRESCRIPTIONS_CROP_ON
        zone_basis = f"crop health ({idx_name})"
    else:
        light = np.mean([b[k] for k in b], axis=0)
        zone_val, zone_valid = -light, ~green
        presc = PRESCRIPTIONS_CROP_OFF
        zone_basis = "soil color (darker soil = more organic matter, usually more productive)"
        # spot spray
        fs_ = max(1, int(round(SPRAY_CELL_M / O["cell"])))
        gfrac, ffrac = block_mean(green.astype(float), fmask, fs_)
        spray = (np.nan_to_num(gfrac) >= WEED_MIN_COVER) & (ffrac > 0.3)
        spray = ndi.binary_dilation(spray) & (ffrac > 0.3)
        tr_s = O["tr"] * Affine.scale(fs_, fs_)
        rate = np.where(spray, SPOT_SPRAY["rate"], 0.0)
        polys, vals = rx_polygons(rate, ffrac > 0.3, tr_s, crs)
        write_shapefile(out("rx_spot_spray.shp"), polys, [[v] for v in vals], [("RATE", "N", 10, 2)])
        outputs.append("rx_spot_spray.shp")
        sprayed = spray.sum() * (fs_ * O["cell"]) ** 2 / M2_PER_AC
        R["spray"] = {"mask": spray, "tr": tr_s, "ac": sprayed, "green": gfrac}
        if cover > 0.002:
            bmps.append({"practice": "Spot spraying (Integrated Pest Management)", "code": "595",
                         "where": f"{sprayed:,.1f} ac of {field_ac:,.1f} ac (rx_spot_spray.shp)",
                         "why": f"green weeds / volunteers cover {cover:.1%} of the bare field; spot spraying uses "
                                f"{1 - sprayed / field_ac:.0%} less product than a broadcast pass"})

    # ---------- zones and prescriptions ----------
    zone, tr_z, fz = zone_grid(O, zone_val, zone_valid & np.isfinite(zone_val), fmask)
    cell_ac = (fz * O["cell"]) ** 2 / M2_PER_AC
    R["zones"] = {"zone": zone, "tr": tr_z, "basis": zone_basis, "ac": [float((zone == k).sum() * cell_ac) for k in range(1, N_ZONES + 1)]}
    R["rx"] = []
    for p in presc:
        rates = list(p["rates"]) + [p["rates"][-1]] * (N_ZONES - len(p["rates"]))
        rr = np.where(zone > 0, np.array([0] + rates)[zone], 0).astype(float)
        polys, vals = rx_polygons(rr, zone > 0, tr_z, crs)
        fname = "rx_" + re.sub(r"[^a-z0-9]+", "_", p["name"].lower()).strip("_") + ".shp"
        write_shapefile(out(fname), polys, [[v] for v in vals], [("RATE", "N", 12, 2)])
        outputs.append(fname)
        tot = sum(R["zones"]["ac"][k] * rates[k] for k in range(N_ZONES))
        R["rx"].append({"p": p, "rates": rates, "grid": rr, "file": fname, "total": tot})

    # ---------- terrain ----------
    print("Building the terrain model...")
    T = build_terrain(field, O, state, lat, lon)
    print(f"Terrain grid {T['z'].shape[1]} x {T['z'].shape[0]} cells of {T['cell']:.1f} m. Routing water...")
    hydrology(T)
    terrain_products(T, field)
    depths, rain_src = rain_depths(lat, lon)
    P10 = depths[1440]
    R["rain_src"] = rain_src
    write_geotiff(out("terrain.tif"), T["z"], T["tr"], crs)
    write_geotiff(out("soil_loss_tons_ac_yr.tif"), T["soil_loss"], T["tr"], crs)
    outputs += ["terrain.tif", "soil_loss_tons_ac_yr.tif"]

    print("Finding gullies and concentrated flow...")
    systems = flow_systems(T)
    T["passes"] = planter_passes(field, T, systems, crs) if systems else None
    if T["passes"]:
        Pp = T["passes"]
        print(f"Planter passes: {PLANTER_WIDTH_FT:g} ft, bearing {Pp['bearing']:.1f} deg, {Pp['how']}")
    wascob_dz = np.zeros(T["shape"])
    ww_dz = np.zeros(T["shape"])
    for s in systems:
        print(f"  System {s['id']}: {s['area_ac']:.1f} ac" + (", gully" if s["gully"] else "") + " - designing...")
        s["W"] = waterway(T, s, depths)
        s["B"], s["berr"] = wascob_series(T, s, P10)
        s["choice"], s["why"] = recommend(s, s["W"], s["B"], s["berr"])
        s["cost_b"] = (add_costs(T, s["B"]) + COST_MOBILIZATION_USD) if s["B"] else None
        s["W"]["cost"] = waterway_cost(s["W"])
        s["cost_w"] = (s["W"]["cost"]["total"] + COST_MOBILIZATION_USD) if s["W"]["reaches"] else None
        s["why"] += "; est. cost " + ", ".join(
            x for x in ((f"WASCOBs {usd(s['cost_b'])}" if s["cost_b"] else ""),
                        (f"waterway {usd(s['cost_w'])}" if s["cost_w"] else "")) if x)
        ww_dz += s["W"]["dz"]
        for bsn in s["B"]:
            wascob_dz[bsn["rows"], bsn["cols"]] += bsn["dz"]
        if s["edge_limited"]:
            s["why"] += ("; NOTE: water comes from beyond the mapped area, so the drainage area is a minimum"
                         + (" - fly a bigger area around the field" if not USGS_FOR_ANALYSIS else
                            " - set a bigger WATERSHED_BUFFER_M"))
    zbase = fill_nearest(T["z"])
    if systems:
        write_geotiff(out("design_wascob_surface.tif"), np.where(T["valid"], zbase + wascob_dz, np.nan), T["tr"], crs)
        write_geotiff(out("design_wascob_cut_fill.tif"), np.where(wascob_dz != 0, wascob_dz, np.nan), T["tr"], crs)
        write_geotiff(out("design_waterway_surface.tif"), np.where(T["valid"], zbase + ww_dz, np.nan), T["tr"], crs)
        write_geotiff(out("design_waterway_cut_fill.tif"), np.where(ww_dz != 0, ww_dz, np.nan), T["tr"], crs)
        outputs += ["design_wascob_surface.tif", "design_wascob_cut_fill.tif", "design_waterway_surface.tif",
                    "design_waterway_cut_fill.tif"]
    epsg = crs.to_epsg()
    for s in systems:
        if s["B"]:
            r0 = min(bsn["rows"].start for bsn in s["B"])
            r1 = max(bsn["rows"].stop for bsn in s["B"])
            c0 = min(bsn["cols"].start for bsn in s["B"])
            c1 = max(bsn["cols"].stop for bsn in s["B"])
            # trim the window to the footprints + pools + 20 m
            m = np.zeros(T["shape"], bool)
            for bsn in s["B"]:
                m[bsn["rows"], bsn["cols"]] |= bsn["pool"] | bsn["footprint"]
            ii, jj = np.nonzero(m)
            pd_ = int(20 / T["cell"])
            r0, r1 = max(r0, ii.min() - pd_), min(r1, ii.max() + pd_ + 1)
            c0, c1 = max(c0, jj.min() - pd_), min(c1, jj.max() + pd_ + 1)
            s["win"] = (slice(r0, r1), slice(c0, c1))
            surf = zbase + wascob_dz
            pts, tris = grid_tin(surf, T["x0"], T["y1"], T["cell"], *s["win"])
            write_landxml(out(f"system_{s['id']}_wascob.xml"), f"System {s['id']} WASCOB design", pts, tris, epsg)
            outputs.append(f"system_{s['id']}_wascob.xml")
            s["mesh"] = (pts, tris)
        if s["W"]["reaches"]:
            m = s["W"]["dz"] != 0
            ii, jj = np.nonzero(m)
            pd_ = int(15 / T["cell"])
            win = (slice(max(0, ii.min() - pd_), ii.max() + pd_ + 1), slice(max(0, jj.min() - pd_), jj.max() + pd_ + 1))
            s["wwin"] = win
            pts, tris = grid_tin(zbase + ww_dz, T["x0"], T["y1"], T["cell"], *win)
            write_landxml(out(f"system_{s['id']}_waterway.xml"), f"System {s['id']} waterway design", pts, tris, epsg)
            outputs.append(f"system_{s['id']}_waterway.xml")

    # 3D meshes (.ply) with orthophoto colors
    rgb_h = np.zeros((3,) + T["shape"], np.float32)
    for k_, band in enumerate(rgb.transpose(2, 0, 1)):
        tmp = np.zeros(T["shape"], np.float32)
        reproject(np.nan_to_num(band).astype(np.float32), tmp, src_transform=O["tr"], src_crs=crs, dst_transform=T["tr"],
                  dst_crs=crs, resampling=Resampling.average)
        rgb_h[k_] = tmp
    sc = np.percentile(rgb_h[:, T["field"]], 99.5) if T["field"].any() else 1
    rgb_h = np.clip(rgb_h / max(sc, 1e-3), 0, 1)
    rgb_h[:, ~np.isfinite(T["z"]) | (rgb_h.sum(axis=0) == 0)] = np.array([0.62, 0.64, 0.55])[:, None]
    T["rgb"] = rgb_h
    for s in systems:
        if "mesh" in s:
            rows, cols = s["win"]
            col = design_3d(T, s, rows, cols, fill_nearest(T["z"])[rows, cols])[1].reshape(-1, 3)
            ok = np.isfinite((zbase + wascob_dz)[rows, cols]).ravel()
            write_ply(out(f"system_{s['id']}_wascob_3d.ply"), s["mesh"][0], s["mesh"][1], col[ok], ve=1.0)
            outputs.append(f"system_{s['id']}_wascob_3d.ply")

    # BMP plan GeoJSON (lon/lat)
    feats = []
    tf = to_ll.transform
    for s in systems:
        for L in s["W"]["lines"]:
            feats.append({"type": "Feature", "properties": {"system": s["id"], "type": "grassed waterway centerline",
                                                            "top_width_ft": round(float(L["T"].max()) * M_TO_FT, 1),
                                                            "recommended": s["choice"] == "waterway"},
                          "geometry": mapping(shp_transform(tf, L["line"]))})
        for bsn in s["B"]:
            p0 = (bsn["x"] + bsn["tL"] * bsn["v"][0], bsn["y"] + bsn["tL"] * bsn["v"][1])
            p1 = (bsn["x"] + bsn["tR"] * bsn["v"][0], bsn["y"] + bsn["tR"] * bsn["v"][1])
            feats.append({"type": "Feature", "properties": {"system": s["id"], "type": "WASCOB embankment centerline",
                                                            "id": bsn["id"], "top_elev_ft": round(bsn["top_c"] * M_TO_FT, 2),
                                                            "fill_cy": round(bsn["fill_m3"] * M3_TO_CY),
                                                            "recommended": s["choice"] == "wascob"},
                          "geometry": mapping(shp_transform(tf, LineString([p0, p1])))})
    for k_, sp in enumerate(T["wet_spots"]):
        feats.append({"type": "Feature", "properties": {"type": "wet spot", "acres": round(sp["ac"], 2),
                                                        "depth_ft": round(sp["depth_ft"], 2)},
                      "geometry": mapping(Point(tf(sp["x"], sp["y"])))})
    with open(out("bmp_plan.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)
    outputs.append("bmp_plan.geojson")
    if T.get("passes"):
        P = T["passes"]
        big = (P["tmax"] - P["tmin"]) + 400
        pf = []
        for k in range(P["n_passes"] + 1):
            o = k * P["width"]
            a = (P["x0"] + o * P["normal"][0] + (P["tmin"] - 200) * P["dir"][0],
                 P["y0"] + o * P["normal"][1] + (P["tmin"] - 200) * P["dir"][1])
            g = LineString([a, (a[0] + big * P["dir"][0], a[1] + big * P["dir"][1])]).intersection(field)
            if not g.is_empty:
                pf.append({"type": "Feature", "properties": {"boundary": k, "note": "field edge / AB line" if k == 0 else
                                                             f"between pass {k} and {k + 1}"},
                           "geometry": mapping(shp_transform(tf, g))})
        with open(out("planter_passes.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": pf}, f)
        outputs.append("planter_passes.geojson")

    # ---------- other BMP recommendations ----------
    sl = T["soil_loss"][T["field"]]
    sl = sl[np.isfinite(sl)]
    avg_loss = float(np.mean(sl)) if len(sl) else 0.0
    over_T = float(np.mean(sl > SOIL_LOSS_T)) if len(sl) else 0.0
    R["avg_loss"], R["over_T"] = avg_loss, over_T
    slope_f = T["slope_pct"][T["field"]]
    R["slope_mean"] = float(np.nanmean(slope_f))
    for s in systems:
        if s["choice"] == "wascob":
            bmps.append({"practice": "Water and sediment control basins + underground outlet", "code": "638 / 620",
                         "where": f"System {s['id']}: {len(s['B'])} basins, {s['area_ac']:.0f} ac drainage",
                         "why": s["why"]})
        elif s["choice"] == "waterway":
            bmps.append({"practice": "Grassed waterway", "code": "412",
                         "where": f"System {s['id']}: {s['W']['length_ft']:,.0f} ft, {s['W']['area_ac']:.1f} ac seeded",
                         "why": s["why"]})
        else:
            bmps.append({"practice": "Grade stabilization structure / engineered channel", "code": "410",
                         "where": f"System {s['id']}: {s['area_ac']:.0f} ac drainage", "why": s["why"]})
    if avg_loss > SOIL_LOSS_T * 0.7 or over_T > 0.1:
        c_nt = 0.10
        bmps.append({"practice": "No-till / strip-till", "code": "329 / 345",
                     "where": "whole field", "why": f"estimated soil loss {avg_loss:.1f} t/ac/yr ({over_T:.0%} of the field "
                     f"over T = {SOIL_LOSS_T:g}); no-till (C ~{c_nt}) would cut it to about {avg_loss * c_nt / RUSLE_C:.1f}"})
        bmps.append({"practice": "Cover crop", "code": "340", "where": "whole field",
                     "why": "protects the soil over winter and spring, when most erosion happens on bare fields"})
    long_steep = T["field"] & (T["slope_pct"] > 4) & (T["LS"] > 1.5)
    if long_steep.mean() > 0.10:
        a = long_steep.sum() * T["cell"] ** 2 / M2_PER_AC
        bmps.append({"practice": "Terraces or contour buffer strips", "code": "600 / 332",
                     "where": f"about {a:,.1f} ac of long slopes over 4%",
                     "why": "long, steep slopes produce most of the sheet and rill erosion; terraces shorten them"})
    elif R["slope_mean"] > 2 and RUSLE_P >= 1.0:
        bmps.append({"practice": "Contour farming", "code": "330", "where": "whole field",
                     "why": f"average slope {R['slope_mean']:.1f}%: farming across the slope cuts erosion about 40%"})
    exits_out = [s for s in systems if s["area_ac"] >= CONCENTRATED_MIN_AC]
    if exits_out:
        bmps.append({"practice": "Filter strip / field border at the outlets", "code": "393 / 386",
                     "where": ", ".join(f"system {s['id']} outlet" for s in exits_out[:6]),
                     "why": "grass at the field edge where water leaves traps sediment and nutrients before the ditch"})
    if T["wet_spots"]:
        tot = sum(sp["ac"] for sp in T["wet_spots"])
        bmps.append({"practice": "Subsurface drainage / surface inlet", "code": "606 / 620",
                     "where": f"{len(T['wet_spots'])} wet spot(s), {tot:.1f} ac",
                     "why": "closed low spots pond water and drown the crop; check existing tile first"})
    if state == "on" and R.get("scout"):
        bmps.append({"practice": "Scout the weak patches", "code": "-", "where": f"{len(R['scout'])} points (scouting_points.gpx)",
                     "why": "find the cause (nitrogen, water, compaction, disease, pests) before treating"})
    R["bmps"] = bmps

    # earthwork CSV
    with open(out("earthwork.csv"), "w") as f:
        f.write("system,alternative,item,basin_type,front_slope,back_slope,grass_ac,ridge_base_ft,planter_pass,"
                "drainage_ac,height_ft,length_ft,"
                "top_elev_ft,storage_acft,fill_cy,cut_cy,orifice_in,tile_in,top_width_ft,depth_ft,velocity_fps,"
                "tile_ft,cost_usd,notes\n")
        for s in systems:
            for bsn in s["B"]:
                bt_ = WASCOB_TYPES[bsn["type"]]
                f.write(f"{s['id']},WASCOB,{bsn['id']},{bt_['label']},{bt_['front']:g}:1,{bt_['back']:g}:1,"
                        f"{bsn['grass_ac']:.2f},{bsn['base_ft']:.0f},{bsn['pass_pos'][0]},"
                        f"{bsn['area_m2'] / M2_PER_AC:.2f},{bsn['height_ft']:.2f},"
                        f"{bsn['length_ft']:.0f},{bsn['top_c'] * M_TO_FT:.2f},{bsn['storage'] / M3_PER_ACFT:.3f},"
                        f"{bsn['fill_m3'] * M3_TO_CY:.0f},{bsn['cut_m3'] * M3_TO_CY:.0f},{bsn['orifice_in']},"
                        f"{bsn['tile_in']},{bsn.get('top_ft', bt_['top_ft']):g},,,{bsn['cost']['tile_ft']:.0f},{bsn['cost']['total']:.0f},"
                        f"\"{'; '.join(bsn['flags'] + [x for x in [bsn.get('type_why', '')] if x not in ('', 'fits')])}\"\n")
            for r in s["W"]["reaches"]:
                f.write(f"{s['id']},waterway,reach {r['seg'] + 1}:{r['sta0']:.0f}-{r['sta1']:.0f} ft,,,,,,,{r['area_ac']:.2f},,"
                        f"{r['sta1'] - r['sta0']:.0f},,,,,,,{r['T']:.0f},{r['D']:.2f},{r['V']:.2f},,,\"{r['flag']}\"\n")
            f.write(f"{s['id']},waterway,total,,,,,,,,,{s['W']['length_ft']:.0f},,,{s['W']['fill_m3'] * M3_TO_CY:.0f},"
                    f"{s['W']['cut_m3'] * M3_TO_CY:.0f},,,,,,,{s['W']['cost']['total']:.0f},\n")
    outputs.append("earthwork.csv")
    if any(s_["B"] for s_ in systems):
        write_tile_csv(out("tile.csv"), [(s_["id"], s_["B"][0]["net"]) for s_ in systems if s_["B"]], T, crs)
        write_profile_csv(out("tile_profile.csv"), [(s_["id"], s_["B"], s_["B"][0].get("net")) for s_ in systems
                                                    if s_["B"]], T)
        outputs.append("tile.csv")
    ww_sec = [(s, sec) for s in systems for sec in waterway_sections(T, s)]
    if ww_sec:
        with open(out("waterway_sections.csv"), "w") as f:
            f.write("system,line,station_ft,offset_ft,existing_elev_ft,design_elev_ft,cut_fill_ft\n")
            for s, sec in ww_sec:
                for o, e, d_ in zip(sec["off_ft"], sec["ex_ft"], sec["de_ft"]):
                    if np.isfinite(e) and np.isfinite(d_):
                        f.write(f"{s['id']},{sec['line'] + 1},{sec['sta_ft']:.0f},{o:.1f},{e:.2f},{d_:.2f},{d_ - e:+.2f}\n")
        outputs.append("waterway_sections.csv")

    # ---------- PDF ----------
    print("Writing the report...")
    with PdfPages(OUT_PDF) as pdf:
        summary_page(pdf, R, T, systems, outputs)
        if state == "on":
            health_page(pdf, R, CTX)
        else:
            spray_page(pdf, R, CTX, field_ac)
        for rx in R["rx"]:
            rx_page(pdf, R, rx, CTX)
        terrain_page(pdf, T, CTX, systems)
        erosion_page(pdf, R, T, CTX)
        plan_page(pdf, T, CTX, systems)
        if T.get("passes") and any(s_["B"] for s_ in systems):
            pass_page(pdf, T, CTX, systems)
        for s in systems:
            if s["B"]:
                wascob_3d_page(pdf, T, s, wascob_dz)
                wascob_plan_page(pdf, T, s, wascob_dz, CTX)
                if s["B"][0].get("net"):
                    tile_page(pdf, T, s["B"][0]["net"], f"System {s['id']}: Risers and Outlet Tile")
                system_profile_pages(pdf, T, s["B"], s["B"][0].get("net"), f"System {s['id']}")
                specs_page(pdf, s["B"], s["B"][0].get("net"), f"System {s['id']}: Construction Specifications and O&M")
            if s["W"]["reaches"]:
                waterway_page(pdf, T, s, CTX)
                waterway_sections_page(pdf, T, s)
        if systems:
            earthwork_page(pdf, systems)
    print(f"Done! Report: {OUT_PDF}")
    print(f"Files in {OUT_DIR}: " + ", ".join(outputs))


BERM_RGB = np.array([0.60, 0.40, 0.20])
WATER_RGB = np.array([0.12, 0.45, 0.85])


def design_3d(T, s, rows, cols, zb):
    """Proposed 3D surface and colors: existing ground (aerial image), the berm (fill) in brown and the water
    at the full design level as a flat blue surface. Borrow cuts are left out (they're on the plan page)."""
    col = T["rgb"][:, rows, cols].transpose(1, 2, 0).copy()
    fill = np.zeros(col.shape[:2])
    wl = np.full(col.shape[:2], -np.inf)
    for bsn in s["B"]:
        r0, c0 = bsn["rows"].start - rows.start, bsn["cols"].start - cols.start
        H, W = bsn["dz"].shape
        rs, cs = slice(max(r0, 0), min(r0 + H, col.shape[0])), slice(max(c0, 0), min(c0 + W, col.shape[1]))
        br, bc = slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0)
        fill[rs, cs] = np.maximum(fill[rs, cs], np.maximum(bsn["dz"][br, bc], 0))
        pw = bsn["pool"][br, bc]
        wl[rs, cs] = np.where(pw, np.maximum(wl[rs, cs], bsn["WL"]), wl[rs, cs])
    zp = zb + fill
    berm = fill > 0.03
    water = np.isfinite(wl) & (wl > zp) & ~berm
    zp = np.where(water, wl, zp)
    a = np.clip(fill / 0.15, 0, 1)[..., None]
    col = col * (1 - a) + BERM_RGB * a
    col[water] = WATER_RGB
    return zp, col


# ==========================================
# PDF PAGES
# ==========================================
TILE_COLOR = "#1c1c1c"


def tile_lines(T, net):
    """(xs, ys, run) of each straight tile run, for drawing on a map."""
    return [(np.array([r["xy"][0][0], r["xy"][1][0]]), np.array([r["xy"][0][1], r["xy"][1][1]]), r)
            for r in net["reaches"]]


def draw_tile_plan(ax, T, net, labels=True, lw=1.4):
    """Tile runs (dashed, with a white edge), risers (circles) and the outlet (triangle) on a plan map."""
    import matplotlib.patheffects as pe
    halo = [pe.Stroke(linewidth=lw + 1.8, foreground="white"), pe.Normal()]
    for xs, ys, r in tile_lines(T, net):
        ax.plot(xs, ys, color=TILE_COLOR, lw=lw, ls=(0, (4, 2)), zorder=7, path_effects=halo)
        if labels and r["len_m"] > 12:
            ax.text(xs.mean(), ys.mean(), f" {r['size_in']}\"", fontsize=5.5, color=TILE_COLOR, zorder=9,
                    va="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.3))
    for r in net["risers"]:
        ax.plot(r["x"], r["y"], marker="o", ms=4.5, mfc="white", mec=TILE_COLOR, mew=1.3, zorder=10)
    for o in net["outlets"]:
        ax.plot(o["x"], o["y"], marker="^", ms=6, mfc="white" if o["stable"] and o.get("drop_ft", 0) < 0.05
                else YELLOW, mec=TILE_COLOR, mew=1.1, zorder=10)


def tile_legend_handles():
    return [Line2D([0], [0], color=TILE_COLOR, lw=1.4, ls=(0, (4, 2)), label="Outlet tile (size)"),
            Line2D([0], [0], marker="o", mfc="white", mec=TILE_COLOR, lw=0, label="Riser"),
            Line2D([0], [0], marker="^", mfc="white", mec=TILE_COLOR, lw=0, label="Tile outlet")]


def tile_on_line(T, net, x0, y0, u, d0, d1, lateral_m=12.0):
    """The tile that runs near a section line (through x0, y0 along u, from d0 to d1 m), projected onto it: the
    stations (m) and inverts (m), one per metre of station (the lowest where runs overlap)."""
    D_, I_ = [], []
    for r in net["reaches"]:
        _, xs, ys, iv, _ = reach_samples(T, net, r)
        d = (xs - x0) * u[0] + (ys - y0) * u[1]
        lat = np.abs(-(xs - x0) * u[1] + (ys - y0) * u[0])
        k = (d >= d0) & (d <= d1) & (lat <= lateral_m)
        D_.append(d[k])
        I_.append(iv[k])
    d, iv = np.concatenate(D_), np.concatenate(I_)
    if len(d) < 2:
        return np.array([]), np.array([])
    bins = np.floor(d).astype(int)
    ub = np.unique(bins)
    return (np.array([d[bins == b_].mean() for b_ in ub]), np.array([iv[bins == b_].min() for b_ in ub]))


def draw_tile_section(ax, T, bsn, xs, ys, st_ft, color=TILE_COLOR):
    """Tile invert and this basin's riser on a section drawn along the flow (xs, ys: the section's points)."""
    net = bsn["net"]
    d, iv = tile_on_line(T, net, bsn["x"], bsn["y"], bsn["u"], float(np.min(st_ft)) / M_TO_FT,
                         float(np.max(st_ft)) / M_TO_FT)
    if len(d) > 1:
        ax.plot(d * M_TO_FT, iv * M_TO_FT, color=color, lw=1.3, ls=(0, (4, 1.5)), zorder=4, label="Tile")
    r = bsn.get("riser")
    if r:
        d = (r["x"] - bsn["x"]) * bsn["u"][0] + (r["y"] - bsn["y"]) * bsn["u"][1]
        ax.plot([d * M_TO_FT] * 2, [r["inv"] * M_TO_FT, r["top"] * M_TO_FT], color=color, lw=2.2,
                solid_capstyle="butt", zorder=4, label="Riser")


def tile_route(net, riser_id):
    """The runs from a riser down to the outlet, in order."""
    nodes = net["nodes"]
    by_u = {r["u"]: r for r in net["reaches"]}
    nd = next((k for k, n in enumerate(nodes) if n["kind"] == "riser" and n["id"] == riser_id), None)
    out_ = []
    while nd is not None and nd in by_u and len(out_) < 200:
        out_.append(by_u[nd])
        nd = by_u[nd]["d"]
    return out_


def fill_txt(r_):
    """Cover fill over a tile run for tables: max height (ft) / volume (cy), or '-' when it needs none."""
    return f"{r_['fill_max_ft']:.1f} / {r_['fill_cy']:,.0f}" if r_.get("fill_max_ft", 0) > 0 else "-"


def tile_page(pdf, T, net, title, B=None):
    """Tile profiles from risers to the outlet (finished ground, tile invert, sizes and grades) and a table of
    every straight run: what a contractor needs to lay it to grade."""
    o = net["outlets"][0]
    fig = page(title, f"Straight runs, each at one even grade, falling from the risers to the outlet: at least "
                      f"{TILE_MIN_GRADE * 100:g}% fall and {TILE_MIN_COVER_FT:g} ft of cover under the finished ground "
                      f"(berms built, borrow dug), trenched no deeper than {TILE_MAX_DEPTH_FT:g} ft. Where that leaves "
                      f"the tile short of cover, a low ridge of fill ({TILE_FILL_TOP_FT:g} ft top, "
                      f"{TILE_FILL_SIDE:g}:1 sides) is built over it. Each run is sized for the full-head flow of every riser above it "
                      f"(flowing full, n = {TILE_N:g}) and never gets smaller downstream. Stable outlet: the last "
                      f"{TILE_OUTLET_PIPE_FT:g} ft is rigid pipe with an animal guard, emptying "
                      f"{TILE_OUTLET_ABOVE_FT:g} ft above the channel bottom onto riprap. Elevations: survey datum (ft).")
    routes = sorted(((r["id"], tile_route(net, r["id"])) for r in net["risers"]),
                    key=lambda p: -sum(q["len_m"] for q in p[1]))
    shown, covered = [], set()
    for rid, rt in routes:                           # longest first, then any riser whose runs aren't drawn yet
        if rt and (not shown or not {id(q) for q in rt} <= covered):
            shown.append((rid, rt))
            covered |= {id(q) for q in rt}
        if len(shown) == 4:
            break
    n = max(1, len(shown))
    hgt = 0.50 / n
    risers = {r["id"]: r for r in net["risers"]}
    for k, (rid, rt) in enumerate(shown):
        ax = fig.add_axes([0.08, 0.86 - (k + 1) * hgt + 0.02, 0.86, hgt - 0.045])
        S0 = 0.0
        for i, run in enumerate(rt):
            st, _, _, iv, g = reach_samples(T, net, run)
            S = (S0 + st) * M_TO_FT
            ax.fill_between(S, iv * M_TO_FT, g * M_TO_FT, color="#efe6d6", lw=0)
            ax.plot(S, g * M_TO_FT, color="#5b4a2e", lw=1, label="Finished ground" if i == 0 else None)
            ax.plot(S, iv * M_TO_FT, color=TILE_COLOR, lw=1.6, label="Tile invert" if i == 0 else None)
            ax.text(S.mean(), iv.mean() * M_TO_FT - 0.3, f"{run['size_in']}\" @ {run['grade_min'] * 100:.2f}%\n"
                    f"{run['len_ft']:.0f} ft", fontsize=5.5, ha="center", va="top", color=TILE_COLOR)
            if i:
                ax.axvline(S[0], color="#999999", lw=0.6, ls=":")
            un = net["nodes"][run["u"]]
            if un["kind"] == "riser":
                rr = risers[un["id"]]
                ax.plot([S[0]] * 2, [rr["inv"] * M_TO_FT, rr["top"] * M_TO_FT], color=TILE_COLOR,
                        lw=3 if i == 0 else 2, alpha=1 if i == 0 else 0.6, solid_capstyle="butt")
                ax.text(S[0], rr["top"] * M_TO_FT, f" riser {rr['id']}" if i == 0 else f" {rr['id']}",
                        fontsize=6 if i == 0 else 5.5, va="bottom", color="#191919" if i == 0 else "#555555")
            elif i:
                ax.text(S[0], iv[0] * M_TO_FT + 0.3, " junction", fontsize=5.5, color="#555555", va="bottom")
            S0 += run["len_m"]
        ax.plot(S0 * M_TO_FT, o["inv"] * M_TO_FT, marker="^", color=TILE_COLOR, ms=5)
        ax.plot([S0 * M_TO_FT - TILE_OUTLET_PIPE_FT, S0 * M_TO_FT], [o["ground"] * M_TO_FT] * 2, alpha=0)
        ax.text(S0 * M_TO_FT, o["inv"] * M_TO_FT, "outlet ", fontsize=5.5, ha="right", va="bottom")
        ax.set_ylabel("ft", fontsize=6)
        ax.tick_params(labelsize=6)
        ax.set_title(f"From riser {rid} to the outlet", fontsize=7.5, loc="left", color=NAVY)
        if k == 0:
            ax.legend(fontsize=6, frameon=False, loc="upper right")
        if k == n - 1:
            ax.set_xlabel("ft along the tile", fontsize=6.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    rows_ = [[f"{i + 1}", r_["from"], r_["to"], " + ".join(r_["basins"]), f"{r_['size_in']}", f"{r_['len_ft']:,.0f}",
              f"{r_['grade_min'] * 100:.2f}", f"{r_['inv0'] * M_TO_FT:.2f}", f"{r_['inv1'] * M_TO_FT:.2f}",
              f"{r_['depth_max_ft']:.1f}", f"{r_['cover_min_ft']:.1f}", fill_txt(r_), f"{r_['q_cfs']:.2f}",
              f"{r_['v_fps']:.1f}"]
             for i, r_ in enumerate(net["reaches"])]
    rows_.append(["Outlet", "", "", "", f"{o['size_in']}", f"{TILE_OUTLET_PIPE_FT:g} rigid", "", "",
                  f"{o['inv'] * M_TO_FT:.2f}", "", "", "", "",
                  "ok" if o["stable"] and o.get("drop_ft", 0) < 0.05 else "check"])
    tax = fig.add_axes([0.04, 0.06, 0.92, 0.30])
    tax.axis("off")
    hh = min(1.0, 0.075 * (len(rows_) + 1))
    table(tax, rows_, ["#", "From", "To", "Carries", "Size\nin", "Length\nft", "Grade\n%", "Invert\nupper ft",
                       "Invert\nlower ft", "Max\ndepth ft", "Min\ncover ft", "Cover fill\nft / cy", "Flow\ncfs",
                       "Velocity\nft/s"],
          [0, 1 - hh, 1, hh], [0.04, 0.06, 0.06, 0.15, 0.05, 0.07, 0.06, 0.08, 0.08, 0.07, 0.07, 0.09, 0.06, 0.06],
          fs=6.0)
    fl = sorted({f for fs_ in net["flags"].values() for f in fs_})
    if fl:
        fig.text(0.05, 0.05, "\n".join(textwrap.fill("Check: " + f_.replace("tile outlet: ", "outlet: ")
                                                     .replace("tile: ", ""), 150) for f_ in fl),
                 fontsize=6.5, color="#9a3b00", va="top")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def profile_routes(net):
    """The tile routes to draw as profiles: the longest riser-to-outlet line first, then each branch from its riser
    down to where it joins a line already drawn. Each: (riser id, runs, id of the node it joins or None)."""
    routes = sorted(((r["id"], tile_route(net, r["id"])) for r in net["risers"]),
                    key=lambda p: -sum(q["len_m"] for q in p[1]))
    out_, covered = [], set()
    for rid, rt in routes:
        part = []
        for run in rt:
            if id(run) in covered:
                break
            part.append(run)
        if part:
            covered |= {id(q) for q in part}
            jn = None if part[-1] is rt[-1] else net["nodes"][part[-1]["d"]]
            out_.append((rid, part, (jn.get("id") or "junction") if jn else None))
    return out_


def profile_samples(T, net, B, runs, step=None):
    """Stations along a tile route (ft from its upper riser) with existing and finished ground, the water at full
    level, the tile invert and depth, and which basin's berm or pool each point is in."""
    if "_z0full" not in T:
        T["_z0full"] = fill_nearest(T["z"])
    fp = np.full(T["z"].shape, -1, np.int32)
    wl = np.full(T["z"].shape, np.nan)
    for k, b in enumerate(B):
        sub = fp[b["rows"], b["cols"]]
        sub[b["footprint"]] = k
        w = wl[b["rows"], b["cols"]]
        w[b["pool"] & ~b["footprint"]] = b["WL"]
    S0, rows = 0.0, []
    for run in runs:
        st, xs, ys, iv, g = reach_samples(T, net, run, step)
        ri = np.clip(np.floor((T["y1"] - ys) / T["cell"]).astype(int), 0, fp.shape[0] - 1)
        ci = np.clip(np.floor((xs - T["x0"]) / T["cell"]).astype(int), 0, fp.shape[1] - 1)
        z0 = sample(T, T["_z0full"], xs, ys)
        mo = sample(T, net["mound"], xs, ys) if "mound" in net else np.zeros(len(st))
        for j in range(len(st)):
            rows.append((S0 + st[j], xs[j], ys[j], z0[j], g[j], wl[ri[j], ci[j]], iv[j], fp[ri[j], ci[j]], run, mo[j]))
        S0 += run["len_m"]
    a = lambda i: np.array([r_[i] for r_ in rows], float)  # noqa: E731
    return {"s": a(0) * M_TO_FT, "x": a(1), "y": a(2), "z0": a(3) * M_TO_FT, "g": a(4) * M_TO_FT,
            "wl": a(5) * M_TO_FT, "inv": a(6) * M_TO_FT, "fp": a(7).astype(int), "run": [r_[8] for r_ in rows],
            "fill": np.maximum(a(9), 0) * M_TO_FT}


def sta(ft):
    """Station label, e.g. 3+45."""
    return f"{int(ft // 100)}+{int(round(ft % 100)):02d}" if round(ft % 100) < 100 else f"{int(ft // 100) + 1}+00"


def system_profile_pages(pdf, T, B, net, title):
    """Complete profile of the system along the tile: existing and finished ground, every berm the tile passes
    under (fill brown, borrow orange, its top elevation), the water at full level, the tile invert, risers and
    outlet, a depth strip, and a station cut sheet for staking and grade control."""
    if not net:
        return
    o = net["outlets"][0]
    risers = {r["id"]: r for r in net["risers"]}
    for pi, (rid, runs, joins) in enumerate(profile_routes(net)):
        P = profile_samples(T, net, B, runs)
        Ltot = P["s"][-1]
        to_ = "the outlet" if joins is None else f"riser {joins} (joins the line above)"
        fig = page(f"{title}: Profile {pi + 1}, riser {rid} to {to_}",
                   "Along the tile, upstream riser at station 0+00. Existing ground (drone), finished ground with the "
                   "berms built and borrow dug, the water at its full design level, and the tile invert, each run "
                   "straight at one grade. Depth = finished ground to invert. Elevations: survey datum (ft); vertical "
                   "scale exaggerated.")
        ax = fig.add_axes([0.08, 0.53, 0.86, 0.33])
        s, z0, g, inv, wl = P["s"], P["z0"], P["g"], P["inv"], P["wl"]
        gb = g - P["fill"]                             # finished ground without the cover fill over the tile
        ax.fill_between(s, z0, gb, where=gb > z0 + 0.03, color="#8b5a2b", alpha=0.85, lw=0, label="Berm (fill)")
        if (P["fill"] > 0.03).any():
            ax.fill_between(s, gb, g, where=P["fill"] > 0.03, color="#c9a227", alpha=0.85, lw=0,
                            label="Cover fill over tile")
        ax.fill_between(s, g, z0, where=g < z0 - 0.03, color="#f2a65a", alpha=0.75, lw=0, label="Borrow (cut)")
        wet = np.isfinite(wl) & (wl > g)
        ax.fill_between(s, g, np.where(wet, wl, g), where=wet, color="#2a7bd6", alpha=0.55, lw=0,
                        label="Water at full level")
        ax.plot(s, z0, color="#7a7a7a", lw=0.9, ls="--", label="Existing ground")
        ax.plot(s, g, color="#3b2a14", lw=1.2, label="Finished ground")
        ax.fill_between(s, inv, g, color="#efe6d6", alpha=0.45, lw=0, zorder=0)
        ax.plot(s, inv, color=TILE_COLOR, lw=2.0, label="Tile invert", zorder=6)
        ytop = np.nanmax(np.r_[g, np.where(wet, wl, np.nan)])
        # each run: size and grade; a tick at each run's ends
        S0 = 0.0
        for run in runs:
            m = (s >= S0 * M_TO_FT - 1e-6) & (s <= (S0 + run["len_m"]) * M_TO_FT + 1e-6)
            if run["len_ft"] >= 0.12 * Ltot:          # short runs: in the table only (no room for a label)
                ax.text(s[m].mean(), inv[m].mean() - 0.35, f"{run['size_in']}\" @ {run['grade_min'] * 100:.2f}%  "
                        f"{run['len_ft']:.0f} ft", fontsize=6, ha="center", va="top", color=TILE_COLOR, zorder=7)
            un = net["nodes"][run["u"]]
            if un["kind"] == "riser":
                rr = risers[un["id"]]
                x_ = S0 * M_TO_FT
                first = S0 == 0
                ax.plot([x_, x_], [rr["inv"] * M_TO_FT, rr["top"] * M_TO_FT], color=TILE_COLOR, lw=3.2,
                        solid_capstyle="butt", zorder=8)
                ax.text(x_ + (0.006 if first else -0.006) * Ltot, rr["top"] * M_TO_FT + 0.25,
                        f"riser {rr['id']}\ninv {rr['inv'] * M_TO_FT:.2f}\ntop {rr['top'] * M_TO_FT:.2f}", fontsize=5.8,
                        ha="left" if first else "right", va="bottom", zorder=9,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.5))
            S0 += run["len_m"]
        # berms crossed: label each at its crest
        for k in sorted(set(P["fp"][P["fp"] >= 0])):
            m = P["fp"] == k
            j = np.flatnonzero(m)[np.nanargmax(g[m])]
            ax.annotate(f"{B[k].get('id', k + 1)} berm\ntop {B[k]['top_c'] * M_TO_FT:.1f}", (s[j], g[j]),
                        xytext=(0, 14), textcoords="offset points", fontsize=6, ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"), zorder=9)
        if joins is None:
            ax.plot(Ltot, o["inv"] * M_TO_FT, marker="^", color=TILE_COLOR, ms=6, zorder=9)
            ax.text(Ltot, o["inv"] * M_TO_FT - 0.45, f"outlet\ninv {o['inv'] * M_TO_FT:.2f}", fontsize=5.8,
                    ha="center", va="top")
        else:
            ax.text(Ltot, inv[-1] + 0.3, f"joins at riser {joins}", fontsize=5.8, ha="right", va="bottom")
        ax.set_xlim(-Ltot * 0.02, Ltot * 1.02)
        ax.set_ylim(np.nanmin(inv) - 2.0, ytop + 4.0)
        ax.set_ylabel("Elevation, ft", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(color="#e6e6e6", lw=0.5)
        ax.legend(fontsize=6.2, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        tk = np.arange(0, Ltot + 1, 50 if Ltot <= 600 else 100)
        ax.set_xticks(tk)
        ax.tick_params(labelbottom=False)
        # depth strip
        ax2 = fig.add_axes([0.08, 0.425, 0.86, 0.095], sharex=ax)
        dep = g - inv
        ax2.fill_between(s, 0, dep, color="#cfc2a8", lw=0)
        ax2.plot(s, dep, color="#3b2a14", lw=1)
        ax2.axhline(TILE_MIN_COVER_FT, color="#c0392b", lw=0.8, ls="--")
        ax2.text(Ltot * 1.01, TILE_MIN_COVER_FT, f" min cover {TILE_MIN_COVER_FT:g}", fontsize=5.5,
                 color="#c0392b", va="center")
        ax2.axhline(TILE_MAX_DEPTH_FT, color="#7a7a7a", lw=0.8, ls=":")
        ax2.text(Ltot * 1.01, TILE_MAX_DEPTH_FT, f" max trench {TILE_MAX_DEPTH_FT:g}", fontsize=5.5,
                 color="#555555", va="center")
        ax2.set_ylim(max(TILE_MAX_DEPTH_FT + 0.5, np.nanmax(dep) + 0.5), 0)
        ax2.set_ylabel("Depth, ft", fontsize=6.5)
        ax2.set_xticks(tk)
        ax2.set_xticklabels([sta(t) for t in tk], fontsize=6)
        ax2.set_xlabel("Station along the tile", fontsize=6.5)
        ax2.tick_params(labelsize=6)
        ax2.grid(color="#e6e6e6", lw=0.5)
        for sp in ("top", "right"):
            ax2.spines[sp].set_visible(False)
        # cut sheet: even stations plus every riser, berm crest and run end
        step = 25 if Ltot <= 300 else 50 if Ltot <= 700 else 100
        keys = {}
        S0 = 0.0
        for i, run in enumerate(runs):
            un = net["nodes"][run["u"]]
            keys[S0 * M_TO_FT] = (f"riser {un['id']}" if un["kind"] == "riser" else "junction")
            S0 += run["len_m"]
        keys[Ltot] = "outlet" if joins is None else f"riser {joins}"
        for k in sorted(set(P["fp"][P["fp"] >= 0])):
            m = P["fp"] == k
            j = np.flatnonzero(m)[np.nanargmax(g[m])]
            keys[float(s[j])] = f"{B[k].get('id', k + 1)} berm crest"
        for t in np.arange(0, Ltot, step):            # even stations, unless a named point is right there
            if min(abs(t - q) for q in keys) > 0.3 * step:
                keys[float(t)] = ""
        rows_ = []
        for st_ in sorted(keys):
            j = int(np.argmin(np.abs(s - st_)))
            run = P["run"][j]
            cf = g[j] - z0[j]
            rows_.append([sta(st_), keys[st_], f"{z0[j]:.2f}", f"{g[j]:.2f}",
                          (f"F {cf:.1f}" if cf > 0.05 else f"C {-cf:.1f}" if cf < -0.05 else "-"),
                          f"{wl[j]:.2f}" if wet[j] else "-", f"{inv[j]:.2f}", f"{g[j] - inv[j]:.1f}",
                          f"{run['size_in']}", f"{run['grade_min'] * 100:.2f}"])
        rows_ = rows_[:40]
        half = (len(rows_) + 1) // 2 if len(rows_) > 20 else len(rows_)
        hdr = ["Station", "Point", "Existing\nground", "Finished\nground", "Fill /\ncut ft", "Water\nlevel",
               "Tile\ninvert", "Depth\nft", "Size\nin", "Grade\n%"]
        wd = [0.09, 0.17, 0.10, 0.10, 0.08, 0.09, 0.10, 0.08, 0.07, 0.08]
        parts = [rows_[:half], rows_[half:]] if half < len(rows_) else [rows_]
        for k, part in enumerate(parts):
            w_ = 0.90 / len(parts)
            tax = fig.add_axes([0.05 + k * (w_ + 0.01), 0.05, w_ - 0.01, 0.33])
            tax.axis("off")
            hh = min(1.0, 0.042 * (len(part) + 1.5))
            table(tax, part, hdr, [0, 1 - hh, 1, hh], wd, fs=5.6 if len(parts) > 1 else 6.4)
        pdf.savefig(fig, dpi=200)
        plt.close(fig)


def write_profile_csv(path, items, T):
    """Station cut sheet along every tile route, every 10 ft: for staking and grade control.
    items: list of (system id, basins, net)."""
    with open(path, "w") as f:
        f.write("system,profile,from_riser,to,station_ft,station,x,y,existing_ground_ft,finished_ground_ft,"
                "fill_cut_ft,water_level_ft,tile_invert_ft,depth_ft,size_in,grade_pct,berm\n")
        for sid, B, net in items:
            if not net:
                continue
            for pi, (rid, runs, joins) in enumerate(profile_routes(net)):
                P = profile_samples(T, net, B, runs)
                for st_ in list(np.arange(0, P["s"][-1], 10.0)) + [P["s"][-1]]:
                    j = int(np.argmin(np.abs(P["s"] - st_)))
                    run = P["run"][j]
                    k = P["fp"][j]
                    wet = np.isfinite(P["wl"][j]) and P["wl"][j] > P["g"][j]
                    f.write(f"{sid},{pi + 1},{rid},{joins or 'outlet'},{P['s'][j]:.1f},{sta(P['s'][j])},"
                            f"{P['x'][j]:.2f},{P['y'][j]:.2f},{P['z0'][j]:.2f},{P['g'][j]:.2f},"
                            f"{P['g'][j] - P['z0'][j]:.2f},{P['wl'][j] if wet else float('nan'):.2f},"
                            f"{P['inv'][j]:.2f},{P['g'][j] - P['inv'][j]:.2f},{run['size_in']},"
                            f"{run['grade_min'] * 100:.2f},{B[k].get('id', k + 1) if k >= 0 else ''}\n")


def specs_page(pdf, B, net, title):
    """Construction specifications and the operation and maintenance plan (NRCS 638 Plans and Specifications /
    O&M minimums), with each basin's construction numbers."""
    fig = page(title, "What the contractor builds and what the operator maintains, per NRCS Conservation Practice "
                      "Standard 638 (Water and Sediment Control Basin). Elevations in the survey datum (ft); planning "
                      "numbers from the drone terrain: a construction survey and soils check set the final ones.")
    risers = {r["id"]: r for r in (net["risers"] if net else [])}
    rows = []
    for b in B:
        t = WASCOB_TYPES[b["type"]]
        settled = b["height_ft"] / (1 + SETTLEMENT)
        r = risers.get(b.get("id"))
        rows.append([b.get("id", ""), t["label"], f"{settled:.1f} / {b['height_ft']:.1f}", f"{b['top_c'] * M_TO_FT:.1f}",
                     f"{b.get('top_ft', t['top_ft']):g}", f"{t['front']:g}:1 / {t['back']:g}:1",
                     f"{b['length_ft']:.0f}", f"{b.get('water_depth_ft', 0):.1f}",
                     f"{b['cutoff_ft']:.0f}" if b.get("cutoff_ft", 0) > 0 else "-",
                     f"{r['inv'] * M_TO_FT:.2f} / {r['top'] * M_TO_FT:.2f}" if r else "-", f"{b['orifice_in']:g}"])
    tax = fig.add_axes([0.05, 0.66, 0.90, 0.20])
    tax.axis("off")
    hh = min(1.0, 0.11 * (len(rows) + 1.6))
    table(tax, rows, ["Basin", "Type", "Height ft\nsettled / built", "Top elev\nbuilt ft", "Top\nwidth ft",
                      "Slopes\nfront / back", "Length\nft", "Water\ndepth ft", "Cutoff\nft", "Riser invert /\ntop ft",
                      "Orifice\nin"], [0, 1 - hh, 1, hh],
          [0.07, 0.10, 0.12, 0.09, 0.07, 0.11, 0.07, 0.08, 0.07, 0.13, 0.07], fs=6.6)
    cut_ids = [b.get("id", "") for b in B if b.get("cutoff_ft", 0) > 0]
    o = net["outlets"][0] if net else None
    spec = [
        "Layout and safety: stake the ridge centerlines, borrow areas, risers and tile from the plan files "
        "(LandXML / GeoJSON / tile.csv). Call 811 for utilities before digging.",
        "Topsoil: where needed to keep productivity, strip the topsoil from the footprint and borrow areas, stockpile "
        "it away from the work and spread it back over the disturbed ground when done.",
        "Foundation: strip vegetation, crop residue, roots and large rocks from the embankment footprint and "
        "scarify the surface before placing fill (and before any cutoff).",
        (f"Foundation cutoff (638; CPS 378 criteria): {', '.join(cut_ids)} hold more than {CUTOFF_WATER_FT:g} ft of "
         f"water. Dig a cutoff trench under the centerline along those lengths, at least {CUTOFF_BOTTOM_FT:g} ft wide "
         f"at the bottom with {CUTOFF_SIDE:g}:1 sides, about {CUTOFF_DEPTH_FT:g} ft deep or into a less permeable "
         "layer, and backfill it with compacted fill. Add seepage control if the soils check calls for it."
         if cut_ids else f"Foundation cutoff: no ridge holds more than {CUTOFF_WATER_FT:g} ft of water, so none "
                         "is required (638)."),
        f"Embankment: fill from the borrow areas shown, free of sod, roots, frozen soil and rocks over 6 in, placed "
        f"in layers no thicker than 8 in and compacted by routing the equipment over each layer. Build to the "
        f"built top elevation ({SETTLEMENT:.0%} over the settled height; 638 needs at least "
        f"{SETTLEMENT_MIN_638:.0%}), with the top width and slopes in the table (638 Table 1; slopes no steeper than "
        f"{WASCOB_STEEPEST_SLOPE:g}:1, front + back at least {WASCOB_MIN_COMBINED_SLOPE:g}).",
        f"Borrow: dig the basin floor as planned (smooth dish, edges no steeper than {BORROW_SIDE_SLOPE:g}:1) and "
        "leave it draining to the riser: the riser must stay the lowest spot in the basin.",
        f"Riser and outlet tile: riser at the basin's low spot by the berm with a {RISER_HEIGHT_FT:g} ft standpipe and "
        "the orifice in the table, on firm bedding. Lay the tile in straight runs to the riser of the basin below "
        f"and on to the outlet at the grades and inverts on the tile page, at least {TILE_MIN_COVER_FT:g} ft "
        f"under the finished ground and no deeper than {TILE_MAX_DEPTH_FT:g} ft below the existing ground, with laser "
        "grade control and compacted backfill around the pipe."
        + (f" Cover fill: where the tile page shows it, build a low ridge of compacted fill over the tile "
           f"({TILE_FILL_TOP_FT:g} ft top, {TILE_FILL_SIDE:g}:1 sides) to give it {TILE_MIN_COVER_FT:g} ft of cover "
           f"({net['fill_cy']:,.0f} cy in all), borrowed from a shallow, smooth strip beside the line (no haul-in), "
           "and keep it in place: it protects the tile and the riser connection from equipment and frost."
           if net and net.get("fill_cy", 0) > 0.5 else ""),
        (f"Outlet: last {TILE_OUTLET_PIPE_FT:g} ft rigid pipe with an animal guard, invert "
         f"{o['inv'] * M_TO_FT:.2f} ft, {TILE_OUTLET_ABOVE_FT:g} ft above the channel bottom, onto riprap; the "
         "outlet must be stable (638)." if o else "Outlet: stable, with a rigid outlet pipe, animal guard and riprap."),
        "Vegetation: seed all non-farmed disturbed areas (grassed slopes) with permanent vegetation as soon as "
        "possible (CPS 342); use temporary cover or mulch (CPS 484) until it is established.",
        "Farmability: farmed slopes are flat enough for the equipment; plant parallel to the ridges where possible.",
    ]
    om = [
        "Inspect the basins, risers and outlet periodically and right after every significant runoff event.",
        "Repair or replace damaged parts promptly: eroded or settled ridges, broken risers, crushed or blocked tile.",
        "Keep the ridge top at its design height and the outlet at its design elevation.",
        "Remove sediment from the basins when it builds up, to keep their storage and grade.",
        "Clean the riser inlets regularly; repair or replace inlets hit by equipment; remove sediment around each "
        "inlet so it stays the lowest spot in the basin.",
        "Mow the grassed areas and keep trees and brush off the ridges; schedule mowing outside the peak nesting "
        "season.",
        "Tell everyone operating in the field about the steep slopes on the basins.",
    ]
    y = 0.66 + 0.20 * (1 - hh) - 0.035
    fig.text(0.05, y, "Construction specifications", fontsize=9, fontweight="bold", color=NAVY, va="top")
    txt = "\n".join(textwrap.fill(f"{i + 1}. {t_}", 150, subsequent_indent="    ") for i, t_ in enumerate(spec))
    fig.text(0.05, y - 0.02, txt, fontsize=6.6, va="top", color="#222222", linespacing=1.4)
    n_lines = txt.count("\n") + 1
    y2 = y - 0.035 - n_lines * 0.0118
    fig.text(0.05, y2, "Operation and maintenance plan", fontsize=9, fontweight="bold", color=NAVY, va="top")
    fig.text(0.05, y2 - 0.02, "\n".join(textwrap.fill("• " + t_, 150, subsequent_indent="   ") for t_ in om),
             fontsize=6.6, va="top", color="#222222", linespacing=1.4)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def summary_page(pdf, R, T, systems, outputs):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    banner(ax, f"{FIELD_NAME} - Field Analysis", f"{CROP_NAME}, crop {R['state'].upper()}  |  {R['field_ac']:,.1f} ac  |  "
           f"{R['lat']:.5f}, {R['lon']:.5f}  |  {date.today().strftime('%B %d, %Y')}")
    rows = [["Crop state", f"{'Crop on' if R['state'] == 'on' else 'Crop off'} ({R['cover']:.0%} green cover"
             + (", set by CROP_STATE)" if CROP_STATE in ("on", "off") else ", detected)")],
            ["Terrain source", textwrap.fill(T["src"], 70)],
            ["10-year, 24-hour rain", R["rain_src"]],
            ["Average slope", f"{R['slope_mean']:.1f}%"],
            ["Estimated soil loss", f"{R['avg_loss']:.1f} t/ac/yr ({R['over_T']:.0%} of the field over T = {SOIL_LOSS_T:g})"],
            ["Gullies / flow systems", f"{sum(1 for s in systems if s['gully'])} with gullies, {len(systems)} total"],
            ["Wet spots", f"{len(T['wet_spots'])} ({sum(s['ac'] for s in T['wet_spots']):.1f} ac)"]]
    if R["state"] == "on":
        hc = R["health_classes"]
        rows.insert(1, ["Plant health", f"{hc['Much below average']:.0%} much below and {hc['Below average']:.0%} below "
                        f"the field average {R['idx_name']}; {len(R.get('scout', []))} scouting points"])
    else:
        rows.insert(1, ["Weeds / green plants", f"{R['cover']:.1%} of the field; spot spray {R['spray']['ac']:.1f} ac"])
    ax.text(0.05, 0.875, "FIELD AT A GLANCE", fontsize=10, fontweight="bold", color=NAVY)
    hh = 0.024 * (len(rows) + 1)
    table(ax, rows, None, [0.05, 0.865 - hh, 0.90, hh], [0.25, 0.75], fs=7.6)
    y = 0.865 - hh - 0.035
    ax.text(0.05, y, "RECOMMENDED CONSERVATION PRACTICES (NRCS CODE)", fontsize=10, fontweight="bold", color=NAVY)
    brow = [[textwrap.fill(b_["practice"], 26), b_["code"], textwrap.fill(b_["where"], 30),
             textwrap.fill(textwrap.shorten(b_["why"], 260, placeholder="..."), 60)]
            for b_ in R["bmps"]] or [["None needed", "-", "-", "-"]]
    nl = sum(max(r[0].count("\n"), r[2].count("\n"), r[3].count("\n")) + 1.6 for r in brow) + 2
    hb = min(0.52, 0.0125 * nl)
    t = table(ax, brow, ["Practice", "Code", "Where", "Why"], [0.05, y - 0.01 - hb, 0.90, hb], [0.22, 0.08, 0.25, 0.45], fs=6.6)
    for (r, c_), cl in t.get_celld().items():
        if r > 0:
            cl.set_text_props(ha="left" if c_ != 1 else "center", va="center")
    y = y - 0.01 - hb - 0.03
    notes = list(dict.fromkeys(NOTES))[:6]
    body = ["Designs are preliminary: they place and size the practices and estimate quantities. Have NRCS or a "
            "licensed engineer check and stake them before construction or a cost-share application. Call 811 "
            "before digging."] + notes
    txt = "\n".join(textwrap.fill("• " + n, 125, subsequent_indent="   ") for n in body)
    ax.text(0.05, y, "NOTES", fontsize=10, fontweight="bold", color=NAVY)
    ax.text(0.05, y - 0.012, txt, fontsize=7.2, va="top", color="#222222", linespacing=1.4)
    ax.text(0.05, 0.035, textwrap.fill("Files: " + ", ".join(outputs), 150), fontsize=6.3, color="#666666", va="bottom")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def health_page(pdf, R, CTX):
    H = R["health"]
    fig = page("Plant Health Survey", f"{R['idx_name']} compared with the field average (standard deviations). "
               "Red = weaker than the rest of the field, blue = stronger. Numbered points are the weakest patches to "
               "scout (scouting_points.gpx opens in most phone GPS / scouting apps).")
    ax = mapax(fig, [0.06, 0.36, 0.88, 0.53], CTX, alpha=0.5)
    z = H["z"]
    h, w = z.shape
    tr = H["tr"]
    ext = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]
    norm = TwoSlopeNorm(0, -3, 3)
    ax.imshow(np.clip(z, -3, 3), extent=ext, origin="upper", cmap=DIVERGING, norm=norm, zorder=2, interpolation="nearest")
    for p in R.get("scout", []):
        ax.plot(p["x"], p["y"], "o", ms=9, mfc="white", mec="#191919", mew=1.2, zorder=7)
        ax.text(p["x"], p["y"], p["id"][1:], ha="center", va="center", fontsize=5.5, fontweight="bold", zorder=8)
    cbar(fig, [0.25, 0.335, 0.5, 0.012], DIVERGING, norm, f"{R['idx_name']} vs field average (standard deviations)")
    rows = [[p["id"], f"{p['lat']:.6f}, {p['lon']:.6f}", f"{p['area_ac']:.2f}", f"{p['z']:.1f}"] for p in R.get("scout", [])[:12]]
    if rows:
        hh = 0.02 * (len(rows) + 1)
        tax = fig.add_axes([0.06, 0.29 - hh, 0.55, hh])
        tax.axis("off")
        table(tax, rows, ["Point", "Lat, lon", "Acres", "SD below"], [0, 0, 1, 1], [0.15, 0.45, 0.2, 0.2], fs=7)
    cls = R["health_classes"]
    tax = fig.add_axes([0.66, 0.29 - 0.02 * 5, 0.28, 0.02 * 5])
    tax.axis("off")
    table(tax, [[k, f"{v:.0%}"] for k, v in cls.items()], ["Class", "Share"], [0, 0, 1, 1], [0.7, 0.3], fs=7)
    foot(fig, f"{R['idx_name']} from {'a normal RGB camera (VARI shows greenness, not nitrogen directly)' if R['idx_name'] == 'VARI' else 'the multispectral bands'}. "
         "Weak areas can be nitrogen, water, compaction, drainage, disease, insects or planting problems: check them "
         "before treating. Field median index " + f"{R['health']['med']:.3f}.")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def spray_page(pdf, R, CTX, field_ac):
    S = R["spray"]
    fig = page("Weeds / Green Plants and Spot-Spray Map",
               f"Green plants on the bare field (weeds, volunteers, cover crop). Orange = spray sections "
               f"({SPRAY_CELL_M:g} m cells with more than {WEED_MIN_COVER:.0%} green, plus one cell around). "
               "rx_spot_spray.shp loads into most sprayer monitors.")
    ax = mapax(fig, [0.06, 0.30, 0.88, 0.62], CTX)
    m = S["mask"]
    h, w = m.shape
    tr = S["tr"]
    ext = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]
    ax.imshow(np.where(m, 1.0, np.nan), extent=ext, origin="upper", cmap=ListedColormap([ORANGE]), alpha=0.65, zorder=2,
              interpolation="nearest")
    legend(ax, [Patch(facecolor=ORANGE, alpha=0.65, label="Spray"), Line2D([0], [0], color="white", lw=1.2, label="Field")])
    rows = [["Field", f"{field_ac:,.1f} ac"], ["Spray area", f"{S['ac']:,.1f} ac ({S['ac'] / field_ac:.0%})"],
            ["Product", f"{SPOT_SPRAY['product']} at {SPOT_SPRAY['rate']:g} {SPOT_SPRAY['units']}"],
            ["Saved vs broadcast", f"{(field_ac - S['ac']) * SPOT_SPRAY['rate']:,.0f} {SPOT_SPRAY['units'].split('/')[0]}"]]
    tax = fig.add_axes([0.06, 0.13, 0.6, 0.12])
    tax.axis("off")
    table(tax, rows, ["", ""], [0, 0, 1, 1], [0.4, 0.6], fs=7.6)
    foot(fig, "Detection uses greenness, so green residue or tarps can be flagged and small or stressed weeds can be "
         "missed. Fly at the same height and time of day you use for scouting; check a few sections before spraying.")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def rx_page(pdf, R, rx, CTX):
    p = rx["p"]
    Z = R["zones"]
    fig = page(f"Prescription: {p['name']} ({p['product']})",
               f"{N_ZONES} management zones from {Z['basis']}, in {ZONE_CELL_M:g} m cells. Zone 1 is the weakest / "
               f"lowest-potential ground. Load {rx['file']} (lon/lat, RATE column in {p['units']}) into the monitor.")
    ax = mapax(fig, [0.06, 0.34, 0.88, 0.55], CTX, alpha=0.6)
    grid = rx["grid"]
    h, w = grid.shape
    tr = Z["tr"]
    ext = [tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f]
    cols = SEQ_BLUE[:N_ZONES] if N_ZONES <= 5 else plt.cm.Blues(np.linspace(0.2, 0.9, N_ZONES))
    cmap = ListedColormap(cols)
    ax.imshow(np.where(Z["zone"] > 0, Z["zone"], np.nan), extent=ext, origin="upper", cmap=cmap,
              norm=BoundaryNorm(np.arange(0.5, N_ZONES + 1), N_ZONES), zorder=2, interpolation="nearest", alpha=0.9)
    legend(ax, [Patch(facecolor=cols[k], label=f"Zone {k + 1}: {rx['rates'][k]:,g} {p['units']}") for k in range(N_ZONES)])
    rows = [[f"Zone {k + 1}", f"{Z['ac'][k]:,.1f}", f"{rx['rates'][k]:,g}", f"{Z['ac'][k] * rx['rates'][k]:,.0f}"]
            for k in range(N_ZONES)]
    tot_ac = sum(Z["ac"])
    rows.append(["Total", f"{tot_ac:,.1f}", f"{rx['total'] / max(tot_ac, 1e-6):,.1f} avg", f"{rx['total']:,.0f}"])
    hh = 0.022 * (len(rows) + 1)
    tax = fig.add_axes([0.06, 0.29 - hh, 0.6, hh])
    tax.axis("off")
    table(tax, rows, ["Zone", "Acres", f"Rate ({p['units']})", f"Product ({p['units'].split('/')[0]})"], [0, 0, 1, 1], fs=7.4)
    foot(fig, "Zones from one image show where the crop or soil differs, not why. Ground-truth them (soil samples, yield "
         "maps, scouting) and adjust RATES before applying.")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def grid_ext(T):
    h, w = T["shape"]
    return [T["x0"], T["x0"] + w * T["cell"], T["y1"] - h * T["cell"], T["y1"]]


def draw_systems(ax, T, systems, lw=1.6):
    for s in systems:
        for k, seg in enumerate(s["segs"]):
            x, y = smooth_line(T, seg)
            ax.plot(x, y, color=BLUE, lw=lw if k == 0 else lw * 0.7, zorder=6)
        ex, ey = cell_xy(T, s["exit"])
        ax.text(ex, ey, s["id"], fontsize=8, fontweight="bold", color="white", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.2", facecolor=NAVY, edgecolor="white"))


def terrain_page(pdf, T, CTX, systems):
    fig = page("Terrain, Flow Paths and Gullies",
               f"Shaded relief with 1 ft contours. Blue = concentrated flow (over {CHANNEL_MIN_AC:g} ac draining), traced up to its headwaters ({HEADWATER_MIN_AC:g} ac); "
               f"yellow = gullies (cut {GULLY_MIN_DEPTH_FT:g} ft or more into the surface); circles = where each flow "
               f"system leaves the field. Terrain: {T['src']}.")
    ax = mapax(fig, [0.06, 0.40, 0.88, 0.50], CTX, alpha=0.0)
    ext = grid_ext(T)
    hs = hillshade(T["z"], T["cell"])
    ax.imshow(np.where(T["valid"], hs, np.nan), extent=ext, origin="upper", cmap="gray", zorder=1, vmin=0, vmax=1.1)
    zft = T["zs"] * M_TO_FT
    X = np.linspace(ext[0], ext[1], T["shape"][1])
    Y = np.linspace(ext[3], ext[2], T["shape"][0])
    lv = np.arange(np.floor(np.nanmin(zft)), np.ceil(np.nanmax(zft)) + 1, 1.0)
    if 2 <= len(lv) < 400:
        ax.contour(X, Y, zft, levels=lv, colors="#8a6d3b", linewidths=0.35, zorder=3)
        major = lv[::5]
        cs2 = ax.contour(X, Y, zft, levels=major, colors="#5c4520", linewidths=0.7, zorder=3)
        ax.clabel(cs2, fontsize=5, fmt="%.0f")
    draw_systems(ax, T, systems)
    gd = ndi.binary_dilation(T["gully"], iterations=max(1, int(2 / T["cell"])))
    ax.imshow(np.where(gd, 1.0, np.nan), extent=ext, origin="upper", cmap=ListedColormap([YELLOW]), zorder=7,
              interpolation="nearest", alpha=0.9)
    for sp in T["wet_spots"]:
        ax.plot(sp["x"], sp["y"], marker="v", ms=7, color=GREEN, mec="#191919", zorder=7)
    legend(ax, [Line2D([0], [0], color=BLUE, lw=1.6, label="Concentrated flow"),
                Patch(facecolor=YELLOW, label="Gully"), Line2D([0], [0], color="#5c4520", lw=0.7, label="Contour (ft)"),
                Line2D([0], [0], marker="v", color=GREEN, mec="#191919", lw=0, label="Wet spot")])
    rows = []
    for s in systems:
        rows.append([s["id"], f"{s['area_ac']:,.1f}" + ("+" if s["edge_limited"] else ""),
                     f"{s['gully_len_m'] * M_TO_FT:,.0f}" if s["gully"] else "none",
                     f"{s['gully_depth_m'] * M_TO_FT:.1f}" if s["gully"] else "-",
                     f"{sum(len(g) for g in s['segs']) * T['cell'] * M_TO_FT:,.0f}",
                     {"wascob": "WASCOBs (638)", "waterway": "Waterway (412)"}.get(s["choice"], "Engineered (410)")])
    rows = rows[:14]
    if rows:
        hh = 0.021 * (len(rows) + 1)
        tax = fig.add_axes([0.06, 0.355 - hh, 0.88, hh])
        tax.axis("off")
        table(tax, rows, ["System", "Drainage ac", "Gully length ft", "Max gully depth ft", "Flow path ft", "Recommended"],
              [0, 0, 1, 1], fs=7.2)
    foot(fig, "'+' = water also comes from beyond the mapped area, so the drainage area is a minimum. Gully depth is "
         "measured against the surrounding surface; shallow ephemeral gullies that tillage fills each year may not show.")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def erosion_page(pdf, R, T, CTX):
    fig = page("Erosion Risk (RUSLE)",
               f"Estimated sheet and rill erosion, tons/ac/yr = R {RUSLE_R:g} x K {RUSLE_K:g} x LS (from the terrain) x "
               f"C {RUSLE_C:g} x P {RUSLE_P:g}. Darker = more loss; outlined areas are over the tolerable rate T = {SOIL_LOSS_T:g}.")
    ax = mapax(fig, [0.06, 0.30, 0.88, 0.60], CTX, alpha=0.35)
    ext = grid_ext(T)
    lv = [0, 1, 2.5, 5, 10, 20, 1e9]
    cmap = ListedColormap(["#fff4ea"] + SEQ_ORANGE)
    norm = BoundaryNorm(lv, cmap.N)
    ax.imshow(T["soil_loss"], extent=ext, origin="upper", cmap=cmap, norm=norm, zorder=2, interpolation="nearest", alpha=0.85)
    X = np.linspace(ext[0], ext[1], T["shape"][1])
    Y = np.linspace(ext[3], ext[2], T["shape"][0])
    ax.contour(X, Y, np.nan_to_num(T["soil_loss"]), levels=[SOIL_LOSS_T], colors="#191919", linewidths=0.6, zorder=3)
    legend(ax, [Patch(facecolor=cmap(k), label=lab) for k, lab in
                enumerate(["< 1", "1 - 2.5", "2.5 - 5", "5 - 10", "10 - 20", "> 20"])] +
           [Line2D([0], [0], color="#191919", lw=0.6, label=f"T = {SOIL_LOSS_T:g}")])
    sl = T["soil_loss"][T["field"] & np.isfinite(T["soil_loss"])]
    rows = [["Average", f"{np.mean(sl):.1f} t/ac/yr"], ["Over T", f"{np.mean(sl > SOIL_LOSS_T):.0%} of the field"],
            ["Highest 10%", f"over {np.percentile(sl, 90):.1f} t/ac/yr"],
            ["With no-till (C 0.10)", f"{np.mean(sl) * 0.10 / RUSLE_C:.1f} t/ac/yr"],
            ["With contour farming (P 0.6)", f"{np.mean(sl) * 0.6 / RUSLE_P:.1f} t/ac/yr"]]
    tax = fig.add_axes([0.06, 0.12, 0.55, 0.13])
    tax.axis("off")
    table(tax, rows, ["Soil loss", ""], [0, 0, 1, 1], [0.5, 0.5], fs=7.4)
    foot(fig, "RUSLE estimates long-term average sheet and rill erosion; it does not include gully erosion. R, K and C "
         "are settings (see the top of the script): use the soil survey K and your rotation's C for real numbers. "
         "Slope lengths are capped at 300 ft (concentrated flow is handled by the gully designs).")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def pass_page(pdf, T, CTX, systems):
    """Planter pass map: every pass, every WASCOB ridge (centerline and footprint) on them."""
    P = T["passes"]
    W = P["width"]
    fig = page("Planter Passes and WASCOB Ridges",
               f"{PLANTER_WIDTH_FT:g} ft passes, bearing {P['bearing']:.1f} deg ({P['how']}). The outer edge of pass 1 is "
               "the field edge (heavy line). Each ridge runs with the passes, its centerline (orange) on a pass center "
               "(the planter straddles the ridge) or on a pass boundary (half a pass on the front slope, the next on "
               "the back slope). Brown = ridge footprint, front to back toe.")
    ax = mapax(fig, [0.06, 0.40, 0.88, 0.475], CTX, alpha=0.55)
    field = CTX["field"]
    big = max(P["tmax"] - P["tmin"], 1) + 400
    for k in range(0, P["n_passes"] + 1):
        o = k * W
        a = (P["x0"] + o * P["normal"][0] + (P["tmin"] - 200) * P["dir"][0],
             P["y0"] + o * P["normal"][1] + (P["tmin"] - 200) * P["dir"][1])
        b = (a[0] + big * P["dir"][0], a[1] + big * P["dir"][1])
        seg = LineString([a, b]).intersection(field)
        for g in (seg.geoms if hasattr(seg, "geoms") else [seg]):
            if not g.is_empty and g.length > 0:
                ax.plot(*g.xy, color="#191919" if k == 0 else "#ffffff", lw=1.8 if k == 0 else 0.5, alpha=0.95, zorder=4)
        if k < P["n_passes"] and k % (1 if P["n_passes"] <= 40 else 5) == 0:
            mid = LineString([(a[0] + W / 2 * P["normal"][0], a[1] + W / 2 * P["normal"][1]),
                              (b[0] + W / 2 * P["normal"][0], b[1] + W / 2 * P["normal"][1])]).intersection(field)
            if not mid.is_empty:
                pt = (mid.geoms[0] if hasattr(mid, "geoms") else mid).interpolate(6)
                ax.text(pt.x, pt.y, str(k + 1), fontsize=5, ha="center", va="center", color="#191919", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8))
    ext = grid_ext(T)
    rows = []
    for s in systems:
        for L in s["W"]["lines"]:
            ax.plot(*L["line"].xy, color=GREEN, lw=1.0, ls="--", zorder=5)
        for bsn in s["B"]:
            fp = np.zeros(T["shape"], bool)
            fp[bsn["rows"], bsn["cols"]] = bsn["footprint"]
            ax.imshow(np.where(fp, 1.0, np.nan), extent=ext, origin="upper", cmap=ListedColormap(["#b08850"]),
                      alpha=0.75, zorder=3, interpolation="nearest")
            p0 = (bsn["x"] + bsn["tL"] * bsn["v"][0], bsn["y"] + bsn["tL"] * bsn["v"][1])
            p1 = (bsn["x"] + bsn["tR"] * bsn["v"][0], bsn["y"] + bsn["tR"] * bsn["v"][1])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ORANGE, lw=2.0, zorder=7, solid_capstyle="round")
            ax.text(p1[0], p1[1], " " + bsn["id"], fontsize=6.5, fontweight="bold", zorder=8, va="center",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))
            pos, err = bsn["pass_pos"]
            n_cov = bsn["base_ft"] / PLANTER_WIDTH_FT
            rows.append([bsn["id"], WASCOB_TYPES[bsn["type"]]["label"], pos, f"{err:+.1f}", f"{bsn['base_ft']:.0f}",
                         f"{n_cov:.1f}", f"{bsn['length_ft']:.0f}"])
        if s["B"] and s["B"][0].get("net"):
            draw_tile_plan(ax, T, s["B"][0]["net"], labels=False, lw=0.9)
    legend(ax, tile_legend_handles() + [Line2D([0], [0], color="#191919", lw=1.8, label="Reference field edge (pass 1 outside)"),
                Line2D([0], [0], color="#888888", lw=0.6, label=f"Pass boundary ({PLANTER_WIDTH_FT:g} ft)"),
                Line2D([0], [0], color=ORANGE, lw=2, label="Ridge centerline"),
                Patch(facecolor="#b08850", alpha=0.75, label="Ridge footprint"),
                Line2D([0], [0], color=GREEN, lw=1, ls="--", label="Waterway (alternative)")])
    hh = 0.022 * (len(rows) + 1.6)
    tax = fig.add_axes([0.06, 0.37 - hh, 0.88, hh])
    tax.axis("off")
    table(tax, rows, ["Basin", "Type", "Centerline on", "Off by ft", "Base width ft", "Passes wide", "Length ft"],
          [0, 0, 1, 1], [0.08, 0.14, 0.30, 0.1, 0.13, 0.12, 0.13], fs=7)
    (alo, ala), (blo, bla) = P["ab"]
    fig.text(0.06, 0.37 - hh - 0.03, "\n".join(textwrap.fill("• " + t_, 135, subsequent_indent="   ") for t_ in [
        f"Guidance AB line (the reference field edge = outside of pass 1): A {ala:.7f}, {alo:.7f}  ->  "
        f"B {bla:.7f}, {blo:.7f}. Shift {PLANTER_WIDTH_FT:g} ft per pass into the field. planter_passes.geojson has "
        "every pass boundary.",
        "Off by = how far the designed centerline is from its pass line (0 = exactly on it; small values come from the "
        "1 m terrain grid). Base width = toe to toe across the ridge incl. settlement; Passes wide = base / planter width."]),
        fontsize=6.8, va="top", color="#222222", linespacing=1.4)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def plan_page(pdf, T, CTX, systems):
    fig = page("Conservation Practice Plan",
               "Recommended practice for each flow system: orange = WASCOB embankments with their pools (blue), green = "
               "grassed waterway. Thin dashed lines show the alternative design. bmp_plan.geojson has the same lines "
               "in lon/lat for Google Earth / QGIS / FSA maps.")
    ax = mapax(fig, [0.06, 0.12, 0.88, 0.78], CTX)
    ext = grid_ext(T)
    for s in systems:
        rec = s["choice"]
        for L in s["W"]["lines"]:
            x, y = L["line"].xy
            if rec == "waterway":
                poly = L["line"].buffer(float(np.mean(L["T"])) / 2)
                ax.fill(*poly.exterior.xy, color=GREEN, alpha=0.6, zorder=4)
            else:
                ax.plot(x, y, color=GREEN, lw=0.8, ls="--", zorder=4)
        pool = np.zeros(T["shape"], bool)
        for bsn in s["B"]:
            pool[bsn["rows"], bsn["cols"]] |= bsn["pool"]
            p0 = (bsn["x"] + bsn["tL"] * bsn["v"][0], bsn["y"] + bsn["tL"] * bsn["v"][1])
            p1 = (bsn["x"] + bsn["tR"] * bsn["v"][0], bsn["y"] + bsn["tR"] * bsn["v"][1])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ORANGE, lw=3 if rec == "wascob" else 1,
                    ls="-" if rec == "wascob" else "--", zorder=6, solid_capstyle="round")
            if rec == "wascob":
                ax.text(p1[0], p1[1], " " + bsn["id"], fontsize=6.5, fontweight="bold", color="#191919", zorder=8,
                        va="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))
        if rec == "wascob":
            ax.imshow(np.where(pool, 1.0, np.nan), extent=ext, origin="upper", cmap=ListedColormap([BLUE]), alpha=0.55,
                      zorder=5, interpolation="nearest")
        if s["B"] and s["B"][0].get("net"):
            draw_tile_plan(ax, T, s["B"][0]["net"], labels=False, lw=1.0 if rec == "wascob" else 0.6)
        ex, ey = cell_xy(T, s["exit"])
        ax.text(ex, ey, s["id"], fontsize=8, fontweight="bold", color="white", ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.2", facecolor=NAVY, edgecolor="white"))
    for sp in T["wet_spots"]:
        ax.plot(sp["x"], sp["y"], marker="v", ms=7, color=YELLOW, mec="#191919", zorder=7)
    legend(ax, [Line2D([0], [0], color=ORANGE, lw=3, label="WASCOB embankment"), Patch(facecolor=BLUE, alpha=0.55, label="Basin pool (10-yr storm)"),
                Patch(facecolor=GREEN, alpha=0.6, label="Grassed waterway"), Line2D([0], [0], color="#191919", lw=0.8, ls="--", label="Alternative"),
                Line2D([0], [0], marker="v", color=YELLOW, mec="#191919", lw=0, label="Wet spot")]
           + (tile_legend_handles() if any(s_["B"] for s_ in systems) else []))
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def wascob_3d_page(pdf, T, s, wascob_dz):
    import mpl_toolkits.mplot3d  # noqa: F401  (registers the 3D projection)
    rows, cols = s["win"]
    zb = fill_nearest(T["z"])[rows, cols]
    zd, col_de = design_3d(T, s, rows, cols, zb)
    ny, nx = zb.shape
    stp = max(1, int(max(ny, nx) / 140))
    X = (np.arange(cols.start, cols.stop) + 0.5) * T["cell"] * M_TO_FT
    Y = -(np.arange(rows.start, rows.stop) + 0.5) * T["cell"] * M_TO_FT
    X, Y = np.meshgrid(X - X.min(), Y - Y.min())
    col_ex = T["rgb"][:, rows, cols].transpose(1, 2, 0)
    zmin = np.nanmin(zb) * M_TO_FT
    big = max(s["B"], key=lambda b_: b_["fill_m3"])
    az = math.degrees(math.atan2(big["u"][1], big["u"][0])) + 35
    VE = 3.0
    fig = page(f"System {s['id']}: WASCOB Series in 3D",
               f"{len(s['B'])} water and sediment control basins, before (top) and after (bottom), vertical scale x{VE:g}. "
               "The proposed view shows only the new berms and the water at its full design level; borrow areas are "
               f"on the layout page. system_{s['id']}_wascob_3d.ply opens in Windows 3D Viewer / Blender; the .xml is "
               "LandXML for GPS machine control.")
    for k_, (zz, cc, ttl) in enumerate([(zb, col_ex, "Existing ground (gully)"), (zd, col_de, "Proposed: berms and full water level")]):
        ax = fig.add_axes([0.03, 0.50 - k_ * 0.43, 0.94, 0.41], projection="3d")
        Z = zz * M_TO_FT - zmin
        ax.plot_surface(X[::stp, ::stp], Y[::stp, ::stp], Z[::stp, ::stp], facecolors=cc[::stp, ::stp],
                        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        if k_ == 1 and s["B"][0].get("net"):
            net = s["B"][0]["net"]
            x00 = (cols.start + 0.5) * T["cell"] * M_TO_FT
            y00 = (rows.stop - 0.5) * T["cell"] * M_TO_FT
            # the tile is buried and laid in straight runs: one straight line per run at its invert (drawn over
            # the ground, as if it were see-through), clipped to the window
            for _r in net["reaches"]:
                _, txs, tys, tiv, _ = reach_samples(T, net, _r)
                ci = np.floor((txs - T["x0"]) / T["cell"]).astype(int)
                ri = np.floor((T["y1"] - tys) / T["cell"]).astype(int)
                kk = np.flatnonzero((ri >= rows.start) & (ri < rows.stop) & (ci >= cols.start) & (ci < cols.stop))
                if len(kk) > 1:
                    e = [kk[0], kk[-1]]
                    ax.plot((txs[e] - T["x0"]) * M_TO_FT - x00, (tys[e] - T["y1"]) * M_TO_FT + y00,
                            tiv[e] * M_TO_FT - zmin, color="white", lw=2.4, zorder=14)
                    ax.plot((txs[e] - T["x0"]) * M_TO_FT - x00, (tys[e] - T["y1"]) * M_TO_FT + y00,
                            tiv[e] * M_TO_FT - zmin, color=TILE_COLOR, lw=1.3, zorder=15)
            for r in net["risers"]:
                rx, ry = (r["x"] - T["x0"]) * M_TO_FT - x00, (r["y"] - T["y1"]) * M_TO_FT + y00
                if 0 <= rx <= np.ptp(X) and 0 <= ry <= np.ptp(Y):
                    zr = [r["inv"] * M_TO_FT - zmin, r["top"] * M_TO_FT - zmin + 1.5]
                    ax.plot([rx, rx], [ry, ry], zr, color="white", lw=2.8, zorder=16)
                    ax.plot([rx, rx], [ry, ry], zr, color=TILE_COLOR, lw=1.6, zorder=17)
        if k_ == 1:
            for bsn in s["B"]:
                xx = (bsn["x"] - T["x0"]) * M_TO_FT - (cols.start + 0.5) * T["cell"] * M_TO_FT
                yy = (bsn["y"] - T["y1"]) * M_TO_FT + (rows.stop - 0.5) * T["cell"] * M_TO_FT
                ax.text(xx, yy, bsn["top_c"] * M_TO_FT - zmin + 3, bsn["id"], fontsize=8, fontweight="bold",
                        color="#191919", zorder=20)
        rng = np.nanmax(Z) - np.nanmin(Z)
        ax.set_box_aspect((np.ptp(X), np.ptp(Y), max(rng, 1) * VE), zoom=1.35)
        ax.view_init(elev=32, azim=az)
        ax.set_axis_off()
        ax.set_title(ttl, fontsize=10, color=NAVY, fontweight="bold", y=0.95)
    fig.legend(handles=[Patch(facecolor=(0.55, 0.6, 0.45), label="Existing ground (aerial image)"),
                        Patch(facecolor=BERM_RGB, label="Proposed berm (compacted fill)"),
                        Patch(facecolor=WATER_RGB, label="Water at full level (10-yr 24-hr storm + sediment)"),
                        Line2D([0], [0], color=TILE_COLOR, lw=1.3,
                               label="Outlet tile at its depth (straight runs) and risers")],
               loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=2, fontsize=8, frameon=False)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def wascob_plan_page(pdf, T, s, wascob_dz, CTX):
    B = s["B"]
    fig = page(f"System {s['id']}: WASCOB Layout, Sections and Quantities",
               "; ".join(f"{t['label']}: {t['front']:g}:1 front / {t['back']:g}:1 back"
                         for k, t in WASCOB_TYPES.items() if any(b_["type"] == k for b_ in B))
               + ". Top width by settled fill height (638 Table 1): "
               + ", ".join(f"{w_:g} ft to {h_:g} ft" for h_, w_ in WASCOB_TOP_WIDTH_638)
               + f". {WASCOB_FREEBOARD_FT:g} ft freeboard, +{SETTLEMENT:.0%} for settlement. Stores the 10-yr 24-hr runoff "
               f"(CN {CURVE_NUMBER}) + {SEDIMENT_YEARS} yr of sediment; tile riser drains it in ~{DRAIN_HOURS} h.")
    rows, cols = s["win"]
    ext = [T["x0"] + cols.start * T["cell"], T["x0"] + cols.stop * T["cell"], T["y1"] - rows.stop * T["cell"],
           T["y1"] - rows.start * T["cell"]]
    ax = mapax(fig, [0.06, 0.60, 0.46, 0.31], CTX, ext=ext, alpha=0.7)
    dzw = wascob_dz[rows, cols] * M_TO_FT
    lim = max(1.0, float(np.nanpercentile(np.abs(dzw[dzw != 0]), 98)) if (dzw != 0).any() else 1)
    norm = TwoSlopeNorm(0, -lim, lim)
    ax.imshow(np.where(dzw != 0, dzw, np.nan), extent=ext, origin="upper", cmap=CUTFILL, norm=norm, zorder=3,
              interpolation="nearest")
    for bsn in B:
        p0 = (bsn["x"] + bsn["tL"] * bsn["v"][0], bsn["y"] + bsn["tL"] * bsn["v"][1])
        p1 = (bsn["x"] + bsn["tR"] * bsn["v"][0], bsn["y"] + bsn["tR"] * bsn["v"][1])
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#191919", lw=0.8, zorder=5)
        ax.text(p1[0], p1[1], " " + bsn["id"], fontsize=6.5, fontweight="bold", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.4))
    if B[0].get("net"):
        draw_tile_plan(ax, T, B[0]["net"])
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.legend(handles=tile_legend_handles(), fontsize=5.5, loc="upper left", framealpha=0.85)
    cbar(fig, [0.10, 0.585, 0.38, 0.01], CUTFILL, norm, "Cut (-) / fill (+), ft")
    # sections along the flow through each embankment
    n = min(len(B), 4)
    zfull = fill_nearest(T["z"])
    for k_ in range(n):
        bsn = B[k_]
        sax = fig.add_axes([0.58, 0.885 - (k_ + 1) * 0.075, 0.38, 0.06])
        dd = np.linspace(-60, 40, 300)
        xs, ys = bsn["x"] + dd * bsn["u"][0], bsn["y"] + dd * bsn["u"][1]
        ex_ = sample(T, zfull, xs, ys) * M_TO_FT
        de_ = sample(T, zfull + wascob_dz, xs, ys) * M_TO_FT
        wl = bsn["WL"] * M_TO_FT
        upm = (dd < 0) & (de_ < wl)
        # solid colors, no see-through overlap: water a flat light blue, cut under the water hatched over it
        sax.fill_between(dd * M_TO_FT, de_, wl, where=upm, color=WATER_LIGHT, lw=0, zorder=1)
        sax.fill_between(dd * M_TO_FT, ex_, de_, where=de_ > ex_, color="#b08850", lw=0, zorder=2)
        sax.fill_between(dd * M_TO_FT, de_, ex_, where=(de_ < ex_) & ~upm, color="#f18a59", lw=0, zorder=2)
        sax.fill_between(dd * M_TO_FT, de_, ex_, where=(de_ < ex_) & upm, facecolor="none", edgecolor="#e8743b",
                         hatch="////", lw=0, zorder=2)
        sax.plot(dd * M_TO_FT, ex_, color="#666666", lw=0.8, ls="--", zorder=3)
        sax.plot(dd * M_TO_FT, de_, color="#191919", lw=1, zorder=3)
        if bsn.get("net"):
            draw_tile_section(sax, T, bsn, xs, ys, dd * M_TO_FT)
        sax.text(0.01, 0.92, f"{bsn['id']}  (flow ->)", transform=sax.transAxes, fontsize=6.5, fontweight="bold", va="top")
        if k_ == 0:
            sax.legend(handles=[Patch(facecolor="#b08850", label="Fill"), Patch(facecolor="#f18a59", label="Cut"),
                                Line2D([0], [0], color=TILE_COLOR, lw=1.3, ls=(0, (4, 1.5)), label="Tile / riser"),
                                Patch(facecolor=WATER_LIGHT, edgecolor="#e8743b", hatch="////", lw=0,
                                      label="Cut under water"),
                                Patch(facecolor=WATER_LIGHT, label="Water, 10-yr storm")],
                       fontsize=5.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4)
        sax.tick_params(labelsize=5.5)
        for sp in ("top", "right"):
            sax.spines[sp].set_visible(False)
        if k_ == n - 1:
            sax.set_xlabel("ft along the flow (0 = embankment centerline)", fontsize=6)
    # table
    trows = []
    for bsn in B:
        trows.append([bsn["id"], WASCOB_TYPES[bsn["type"]]["label"], f"{bsn['area_m2'] / M2_PER_AC:.1f}", f"{bsn['V_req'] / M3_PER_ACFT:.2f} / {bsn['storage'] / M3_PER_ACFT:.2f}",
                      f"{bsn['height_ft']:.1f}", f"{bsn['top_c'] * M_TO_FT:.1f}", f"{bsn['length_ft']:.0f}",
                      f"{bsn['fill_m3'] * M3_TO_CY:,.0f}", f"{bsn['cut_m3'] * M3_TO_CY:,.0f}" + (f" (+{bsn['import_m3'] * M3_TO_CY:,.0f})" if bsn["import_m3"] > 1 else ""),
                      f"{bsn['orifice_in']:g}", f"{bsn['tile_in']} x {bsn['cost']['tile_ft']:,.0f}",
                      usd(bsn["cost"]["total"])])
    tf_ = sum(b_["fill_m3"] for b_ in B) * M3_TO_CY
    tc_ = sum(b_["cut_m3"] for b_ in B) * M3_TO_CY
    trows.append(["Total", "", f"{s['area_ac']:.1f}", "", "", "", f"{sum(b_['length_ft'] for b_ in B):,.0f}", f"{tf_:,.0f}",
                  f"{tc_:,.0f}", "", f"{sum(b_['cost']['tile_ft'] for b_ in B):,.0f} ft",
                  usd(sum(b_["cost"]["total"] for b_ in B))])
    hh = min(0.36, 0.022 * (len(trows) + 1.6))
    tax = fig.add_axes([0.04, 0.53 - hh, 0.92, hh])
    tax.axis("off")
    table(tax, trows, ["Basin", "Type", "Drainage\nac", "Storage ac-ft\nneed / built", "Fill\nheight ft", "Top elev\nft (built)",
                       "Length\nft", "Fill\ncy", "Cut cy\n(import)", "Orifice\nin", "Tile\nin x ft", "Est.\ncost"],
          [0, 0, 1, 1], [0.05, 0.09, 0.07, 0.12, 0.07, 0.08, 0.07, 0.08, 0.10, 0.07, 0.11, 0.09], fs=6.4)
    flags = [f"{b_['id']} ({WASCOB_TYPES[b_['type']]['label'].lower()}" + (f", {b_['grass_ac']:.2f} ac grassed" if b_["grass_ac"] > 0.005 else "")
             + f"): " + "; ".join(b_["flags"] + ([b_["type_why"]] if b_.get("type_why") not in (None, "", "fits") else []))
             for b_ in B if b_["flags"] or b_.get("type_why") not in (None, "", "fits") or b_["grass_ac"] > 0.005]
    txt = [f"Recommended for system {s['id']}: {'YES' if s['choice'] == 'wascob' else 'no'} - {s['why']}.",
           f"Fill = compacted embankment incl. {SETTLEMENT:.0%} settlement; cut = borrow from the basin floor "
           f"(smooth dish up to {BORROW_DEPTH_FT:g}-{BORROW_MAX_DEPTH_FT:g} ft deep, edges at {BORROW_SIDE_SLOPE:g}:1; "
           f"then just upstream of the pool) = fill + {SHRINK:.0%} "
           "shrink, so the earthwork balances with no haul-in. Elevations are in the survey's datum (feet).",
           f"Est. cost (installed, edit the COST_ settings to local prices): fill {usd(COST_EARTH_USD_CY)}/cy, riser "
           f"{usd(COST_RISER_USD)} each, outlet tile sized for the flow it carries and laid to grade to the outlet (shared tile split by flow), seeding "
           f"{usd(COST_SEED_USD_AC)}/ac, foundation cutoff {usd(COST_CUTOFF_USD_CY)}/cy"
           + (f", cover fill over shallow tile {sum(b_.get('tile_fill_cy', 0) for b_ in B):,.0f} cy at the fill price"
              if sum(b_.get("tile_fill_cy", 0) for b_ in B) > 0.5 else "")
           + f"; + {usd(COST_MOBILIZATION_USD)} mobilization = {usd(s['cost_b'] or 0)} for "
           f"system {s['id']}" + (f" (grassed waterway instead: {usd(s['cost_w'])})." if s.get("cost_w") else ".")]
    cut_ = [f"{b_['id']} {b_['cutoff_ft']:.0f} ft" for b_ in B if b_.get("cutoff_ft", 0) > 0]
    txt.append("Top widths (638 Table 1): " + ", ".join(f"{b_['id']} {b_.get('top_ft', 0):g} ft" for b_ in B) + ". "
               + (f"Foundation cutoff (holds over {CUTOFF_WATER_FT:g} ft of water; CPS 378): " + ", ".join(cut_)
                  + f", planned as a {CUTOFF_BOTTOM_FT:g} ft wide, {CUTOFF_DEPTH_FT:g} ft deep trench under the "
                  "centerline, backfilled with compacted fill." if cut_ else
                  f"No ridge holds over {CUTOFF_WATER_FT:g} ft of water, so no foundation cutoff is needed."))
    txt += flags[:5]
    fig.text(0.05, 0.53 - hh - 0.02, "\n".join(textwrap.fill("• " + t_, 135, subsequent_indent="   ") for t_ in txt),
             fontsize=6.8, va="top", color="#222222", linespacing=1.4)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def waterway_page(pdf, T, s, CTX):
    W = s["W"]
    fig = page(f"System {s['id']}: Grassed Waterway",
               f"{ww_shape_text()} waterway sized for the 10-year peak flow (rational method, C = {RUNOFF_C:g}): width keeps the "
               f"velocity under {WW_PERMISSIBLE_V:g} ft/s in short grass (retardance {WW_RETARD_STABILITY}), depth "
               f"carries the flow in tall grass (retardance {WW_RETARD_CAPACITY}) + {WW_FREEBOARD_FT:g} ft. Manning n "
               f"from V x R (Temple et al. 1987). Shaped bottom follows the ground at the waterway edges.")
    rows, cols = s["wwin"]
    ext = [T["x0"] + cols.start * T["cell"], T["x0"] + cols.stop * T["cell"], T["y1"] - rows.stop * T["cell"],
           T["y1"] - rows.start * T["cell"]]
    ax = mapax(fig, [0.06, 0.55, 0.88, 0.36], CTX, ext=ext, alpha=0.75)
    dzw = W["dz"][rows, cols] * M_TO_FT
    lim = max(0.5, float(np.nanpercentile(np.abs(dzw[dzw != 0]), 98)) if (dzw != 0).any() else 1)
    norm = TwoSlopeNorm(0, -lim, lim)
    ax.imshow(np.where(dzw != 0, dzw, np.nan), extent=[T["x0"] + cols.start * T["cell"], T["x0"] + cols.stop * T["cell"],
              T["y1"] - rows.stop * T["cell"], T["y1"] - rows.start * T["cell"]], origin="upper", cmap=CUTFILL, norm=norm,
              zorder=3, interpolation="nearest")
    cbar(fig, [0.30, 0.535, 0.4, 0.01], CUTFILL, norm, "Cut (-) / fill (+), ft")
    L = W["lines"][0]
    pax = fig.add_axes([0.10, 0.37, 0.84, 0.12])
    pax.plot(L["st"] * M_TO_FT, L["thal"] * M_TO_FT, color="#666666", lw=0.9, ls="--", label="Existing flow line")
    pax.plot(L["st"] * M_TO_FT, L["edge"] * M_TO_FT, color="#8a6d3b", lw=0.9, label="Ground at waterway edges")
    pax.plot(L["st"] * M_TO_FT, L["bot"] * M_TO_FT, color=GREEN, lw=1.4, label="Waterway bottom")
    pax.set_xlabel("Station, ft (upstream -> outlet)", fontsize=7)
    pax.set_ylabel("Elevation, ft", fontsize=7)
    pax.tick_params(labelsize=6.5)
    pax.legend(fontsize=6.5, frameon=False)
    for sp in ("top", "right"):
        pax.spines[sp].set_visible(False)
    trows = [[f"{r['seg'] + 1}: {r['sta0']:,.0f}-{r['sta1']:,.0f}", f"{r['area_ac']:.1f}", f"{r['Q']:.0f}", f"{r['slope']:.1%}",
              f"{r['T']:.0f}" + (f" / {r['B']:.0f}" if r.get("B") else ""), f"{r['D']:.1f}", f"{r['V']:.1f}",
              r["flag"] or "OK"] for r in W["reaches"]][:14]
    hh = 0.02 * (len(trows) + 1.5)
    tax = fig.add_axes([0.05, 0.31 - hh, 0.90, hh])
    tax.axis("off")
    table(tax, trows, ["Reach: station ft", "Drainage ac", "Q10 cfs", "Grade",
                       "Top / bottom ft" if WW_SHAPE == "trapezoid" else "Top width ft", "Depth ft", "Velocity ft/s",
                       "Check"],
          [0, 0, 1, 1], [0.17, 0.1, 0.08, 0.08, 0.1, 0.09, 0.1, 0.28], fs=6.8)
    txt = [f"Length {W['length_ft']:,.0f} ft, seeded area {W['area_ac']:.2f} ac. Earthwork: cut {W['cut_m3'] * M3_TO_CY:,.0f} cy, "
           f"fill {W['fill_m3'] * M3_TO_CY:,.0f} cy: balanced (cut = fill + {SHRINK:.0%} shrink, no haul-in) by "
           + (f"spreading the extra cut up to {W['spread']['t_ft']:.2f} ft thick" if W["spread"]["t_ft"] > 0 else
              f"borrowing the missing fill up to {-W['spread']['t_ft']:.2f} ft deep")
           + f" in a {W['spread']['width_ft']:.0f} ft band each side, feathered at both edges. Cross sections next page.",
           f"Est. cost: shaping {usd(W['cost']['earthwork'])} ({usd(COST_WW_EARTH_USD_CY)}/cy of cut), seeding "
           f"{usd(W['cost']['seeding'])} ({usd(COST_SEED_USD_AC)}/ac), + {usd(COST_MOBILIZATION_USD)} mobilization = "
           f"{usd(s['cost_w'] or 0)}" + (f" (WASCOBs instead: {usd(s['cost_b'])})" if s.get("cost_b") else "")
           + ". The seeded area also comes out of crop production.",
           s.get("note") or f"Recommended for system {s['id']}: {'YES' if s['choice'] == 'waterway' else 'no'} - {s['why']}.",
           "Seed a sod-forming grass and keep it out of the crop rotation; a stone or tile outlet may be needed where "
           "the waterway leaves the field. Long waterways with wet bottoms usually need tile under them."]
    fig.text(0.05, 0.31 - hh - 0.02, "\n".join(textwrap.fill("• " + t_, 135, subsequent_indent="   ") for t_ in txt),
             fontsize=6.8, va="top", color="#222222", linespacing=1.4)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def ww_shape_text():
    return (f"Trapezoidal ({WW_SIDE_SLOPE:g}:1 side slopes)" if WW_SHAPE == "trapezoid" else "Parabolic")


def draw_cut_fill(ax, x, ex, de, wl=None, wet=None, fill_c="#b08850", cut_c="#f18a59", hatch_c="#e8743b",
                  labels=False, water_label="Water, 10-yr storm"):
    """Cut / fill / water in a section or profile, the scheme of the basin sections: solid colors (no see-through
    overlap, which blends into purple), water solid light blue, and cut under the water hatched over it."""
    if wl is not None:
        wet = (de < wl) if wet is None else (wet & (de < wl))
        ax.fill_between(x, de, wl, where=wet, color=WATER_LIGHT, lw=0, zorder=1,
                        label=water_label if labels else None)
    else:
        wet = np.zeros(len(x), bool)
    ax.fill_between(x, ex, de, where=de > ex, color=fill_c, lw=0, zorder=2, label="Fill" if labels else None)
    ax.fill_between(x, de, ex, where=(de < ex) & ~wet, color=cut_c, lw=0, zorder=2, label="Cut" if labels else None)
    if wet.any():
        ax.fill_between(x, de, ex, where=(de < ex) & wet, facecolor="none", edgecolor=hatch_c, hatch="////", lw=0,
                        zorder=2, label="Cut under water" if labels else None)


def waterway_sections(T, s):
    """Cross sections across each waterway line every WW_SECTION_EVERY_FT (offsets: left of the flow is -)."""
    W = s["W"]
    if not W["reaches"]:
        return []
    zfull = fill_nearest(T["z"])
    zdes = zfull + W["dz"]
    secs = []
    for li, L in enumerate(W["lines"]):
        line, st = L["line"], L["st"]
        span = WW_SECTION_EVERY_FT / M_TO_FT
        stations = np.arange(span / 2, st[-1], span) if st[-1] > span else np.array([st[-1] / 2])
        for sm in stations:
            p0, p1 = line.interpolate(max(sm - 2, 0)), line.interpolate(min(sm + 2, st[-1]))
            tx, ty = p1.x - p0.x, p1.y - p0.y
            nn = math.hypot(tx, ty) or 1
            nx_, ny_ = ty / nn, -tx / nn                       # right of the flow direction
            pc = line.interpolate(sm)
            Tm = float(np.interp(sm, st, L["T"]))
            half = Tm / 2 + WW_TIE_M + W["spread"]["width_ft"] / M_TO_FT + 4
            o = np.linspace(-half, half, 241)
            xs, ys = pc.x + o * nx_, pc.y + o * ny_
            sft = sm * M_TO_FT
            r_ = next((q for q in W["reaches"] if q.get("seg") == L.get("seg") and q["sta0"] <= sft <= q["sta1"] + 1e-6),
                      None)
            bot = float(np.interp(sm, st, L["bot"])) * M_TO_FT
            secs.append({"line": li, "sta_ft": sm * M_TO_FT, "off_ft": o * M_TO_FT,
                         "wl_ft": bot + r_["Dc"] if r_ is not None else None,
                         "ex_ft": sample(T, zfull, xs, ys) * M_TO_FT, "de_ft": sample(T, zdes, xs, ys) * M_TO_FT,
                         "T_ft": Tm * M_TO_FT, "D_ft": float(np.interp(sm, st, L["D"])) * M_TO_FT,
                         "B_ft": float(np.interp(sm, st, L["B"])) * M_TO_FT if "B" in L else 0.0,
                         "bot_ft": float(np.interp(sm, st, L["bot"])) * M_TO_FT})
    return secs


def waterway_sections_page(pdf, T, s):
    secs = waterway_sections(T, s)
    W = s["W"]
    per = 8
    for p0 in range(0, len(secs), per):
        chunk = secs[p0:p0 + per]
        fig = page(f"System {s['id']}: Grassed Waterway Cross Sections" + (f" ({p0 // per + 1})" if len(secs) > per else ""),
                   f"Looking downstream, every {WW_SECTION_EVERY_FT:g} ft. Dashed = existing ground, black = design; "
                   "brown = fill, orange = cut, blue = the design flow (tall grass), hatched = cut under that water. "
                   "The thin layer beside the channel is where the extra cut is spread "
                   "(or fill borrowed) so the earthwork balances. waterway_sections.csv has every point for staking.")
        for k, sec in enumerate(chunk):
            r_, c_ = divmod(k, 2)
            ax = fig.add_axes([0.08 + c_ * 0.47, 0.725 - r_ * 0.21, 0.40, 0.145])
            o, ex_, de_ = sec["off_ft"], sec["ex_ft"], sec["de_ft"]
            draw_cut_fill(ax, o, ex_, de_, sec.get("wl_ft"), np.abs(o) <= sec["T_ft"] / 2, labels=k == 0,
                          water_label="Design flow (tall grass)")
            ax.plot(o, ex_, color="#666666", lw=0.8, ls="--", zorder=3, label="Existing" if k == 0 else None)
            ax.plot(o, de_, color="#191919", lw=1.1, zorder=3, label="Design" if k == 0 else None)
            if k == 0:
                ax.legend(fontsize=5.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=6)
            ax.axvline(-sec["T_ft"] / 2, color=GREEN, lw=0.6, ls=":")
            ax.axvline(sec["T_ft"] / 2, color=GREEN, lw=0.6, ls=":")
            cut_a = float(np.trapezoid(np.clip(ex_ - de_, 0, None), o)) if hasattr(np, "trapezoid") else float(np.trapz(np.clip(ex_ - de_, 0, None), o))
            fill_a = float(np.trapezoid(np.clip(de_ - ex_, 0, None), o)) if hasattr(np, "trapezoid") else float(np.trapz(np.clip(de_ - ex_, 0, None), o))
            ax.set_title(f"Line {sec['line'] + 1}, sta {sec['sta_ft']:,.0f} ft   T {sec['T_ft']:.0f} ft, "
                         + (f"B {sec['B_ft']:.0f} ft, " if sec.get("B_ft") else "") + f"D {sec['D_ft']:.1f} ft, "
                         f"bottom {sec['bot_ft']:.1f} ft", fontsize=6.8, loc="left", color=NAVY, fontweight="bold")
            ax.text(0.99, 0.04, f"cut {cut_a:.1f} sf / fill {fill_a:.1f} sf", transform=ax.transAxes, ha="right",
                    fontsize=6, color="#444444")
            lo = np.nanmin(np.concatenate([ex_, de_]))
            hi = np.nanmax(np.concatenate([ex_, de_]))
            ax.set_ylim(lo - 0.5, max(hi + 0.5, lo + 3))
            ax.tick_params(labelsize=5.5)
            ax.set_xlabel("offset ft (left - / right +)", fontsize=5.8)
            ax.set_ylabel("elev ft", fontsize=5.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        foot(fig, f"Waterway earthwork: cut {W['cut_m3'] * M3_TO_CY:,.0f} cy, fill {W['fill_m3'] * M3_TO_CY:,.0f} cy "
             f"(cut = fill + {SHRINK:.0%} shrink). Vertical scale exaggerated. Green dotted lines = waterway top width.")
        pdf.savefig(fig, dpi=200)
        plt.close(fig)


def earthwork_page(pdf, systems):
    fig = page("Earthwork Summary", "Both designs for every flow system, with the recommended one marked. "
               "earthwork.csv has the same numbers, plus each waterway reach.")
    rows = []
    for s in systems:
        if s["B"]:
            rows.append([s["id"], "WASCOBs (638)" + (" *" if s["choice"] == "wascob" else ""), f"{len(s['B'])} basins\n" + "\n".join(f"{sum(1 for b_ in s['B'] if b_['type'] == k)} {WASCOB_TYPES[k]['label'].split()[0].lower()}"
                                                     for k in WASCOB_TYPES if any(b_['type'] == k for b_ in s['B'])),
                         f"{sum(b_['fill_m3'] for b_ in s['B']) * M3_TO_CY:,.0f}", f"{sum(b_['cut_m3'] for b_ in s['B']) * M3_TO_CY:,.0f}",
                         f"{sum(b_['length_ft'] for b_ in s['B']):,.0f} ft of embankment",
                         textwrap.fill("; ".join(sorted({f for b_ in s["B"] for f in b_["flags"]})) or "OK", 40)])
        else:
            rows.append([s["id"], "WASCOBs (638)", "-", "-", "-", "-", textwrap.fill(s["berr"] or "-", 40)])
        W = s["W"]
        rows.append([s["id"], "Waterway (412)" + (" *" if s["choice"] == "waterway" else ""),
                     f"{W['length_ft']:,.0f} ft", f"{W['fill_m3'] * M3_TO_CY:,.0f}", f"{W['cut_m3'] * M3_TO_CY:,.0f}",
                     f"{W['area_ac']:.2f} ac seeded", textwrap.fill("; ".join(W["flags"]) or "OK", 40)])
    nl = sum(r[-1].count("\n") + 1 for r in rows)
    hh = min(0.8, 0.02 * (nl + 1.5))
    tax = fig.add_axes([0.05, 0.90 - hh, 0.90, hh])
    tax.axis("off")
    table(tax, rows, ["System", "Practice", "Size", "Fill cy", "Cut cy", "Extent", "Checks"], [0, 0, 1, 1],
          [0.08, 0.16, 0.1, 0.09, 0.09, 0.18, 0.30], fs=7)
    foot(fig, "* = recommended. Quantities are from a 1 m terrain grid and are planning estimates (typically within "
         "10-20%); a construction survey sets the final numbers.")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()