import os
import sys
import json
import math
import textwrap
import re
from collections import deque
from datetime import date
import numpy as np
import pandas as pd
import laspy
import rasterio
from rasterio import features as rio_features
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
import contextily as cx
import shapely
from shapely.geometry import shape, LineString, Point, Polygon as ShpPolygon
from shapely.ops import transform
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def find_input(directory, prefix, names):
    """First existing {prefix}-{name} in directory; else the first candidate (so errors show a path)."""
    paths = [os.path.join(directory, f"{prefix}-{n}") for n in names]
    return next((p for p in paths if os.path.isfile(p)), paths[0])


# ==========================================
# CONFIGURATION & PRICING (EDIT AS NEEDED)
# ==========================================
DOWNLOADS_DIR = r"C:\Users\Kevin\Downloads"
TASK_PREFIX = "Task-of-2026-07-06T050521206Z"

# ---- FACET SOURCE ----
# "geojson": use roof-face polygons you traced in WebODM (GEOJSON_PATH below).
# "auto":    detect roof planes from the point cloud (no tracing). Needs scipy. Review the
#            facet map on page 2 before trusting the numbers: trees, dormers, chimneys,
#            and occluded areas can produce split, merged, or missing facets.
FACET_SOURCE = "geojson"
# Auto mode only. Optional GeoJSON with ONE rough polygon around the building (much faster and
# avoids picking up neighbors). None = use the whole point-cloud extent.
ROOF_ROI_GEOJSON = None   # e.g. os.path.join(DOWNLOADS_DIR, "roi.geojson")

# ---- INPUT FILES (from the WebODM task export) ----
# REQUIRED - the script exits with an error if either is missing:
#   GEOJSON_PATH  (only when FACET_SOURCE = "geojson") Roof facet polygons you traced in WebODM
#                 (the "measurements" export). One polygon per roof face; the "name" property
#                 is used as the facet label.
#   LAZ_PATH      Georeferenced point cloud: COPC .copc.laz (fast, reads only the roof area)
#                 or a regular .laz/.las (streamed in chunks, slower but low memory; the
#                 script detects which). Used for plane fitting, edge
#                 classification (ridge/hip/valley) and roof height. Must share the
#                 GeoJSON's coordinate system (or the GeoJSON must be lon/lat).
# OPTIONAL - a warning is printed and the report is built without it:
#   ORTHO_PATH    Orthophoto GeoTIFF. Only used for the imagery on pages 1-2.
#   MESH_PATH     WebODM textured model .zip, for the 3D model page (point cloud used without it).
# Also optional: an internet connection for the page-1 street basemap (skipped on failure),
# or county aerial imagery for that map instead (AERIAL_SOURCE below).
GEOJSON_PATH = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-measurements.geojson")
# Point cloud filename candidates, tried in order (COPC first, then plain LAZ/LAS).
LAZ_NAMES = ["georeferenced_model.copc.laz", "georeferenced_model.laz", "georeferenced_model.las"]
LAZ_PATH = find_input(DOWNLOADS_DIR, TASK_PREFIX, LAZ_NAMES)
ORTHO_PATH = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-orthophoto.tif")

OUT_PDF = os.path.join(DOWNLOADS_DIR, "roof_estimate_pro_report.pdf")
OUT_CSV = os.path.join(DOWNLOADS_DIR, "roof_takeoff_detailed.csv")
OUT_EDGES_CSV = os.path.join(DOWNLOADS_DIR, "roof_edges.csv")
OUT_EDGES_GEOJSON = os.path.join(DOWNLOADS_DIR, "roof_edges.geojson")  # WGS84, open in QGIS
OUT_ESTIMATE_CSV = os.path.join(DOWNLOADS_DIR, "roof_estimates.csv")
OUT_CUTLIST_CSV = os.path.join(DOWNLOADS_DIR, "roof_metal_cutlist.csv")

# ---- INSPECTION PHOTOS (optional) ----
# Drone photos or video frames added at the end of the report, with numbered captions.
# Use either or both:
#   PHOTO_DIR: a folder of photos to include (all .jpg/.jpeg/.png, sorted by file name).
#              The caption is the file name, so name them like "North slope hail hits.jpg".
#   PHOTOS:    a list of paths, or (path, caption) pairs, e.g.
#              [(r"C:\Users\Kevin\Downloads\drone_output1\frame_42s.jpg", "Ridge cap damage")]
# Photos with GPS in their EXIF (photos from the drone, or frames from
# videoimagextraction.py) are also pinned on a photo location map.
PHOTO_DIR = None           # e.g. os.path.join(DOWNLOADS_DIR, "report_photos")
PHOTOS = []
PHOTOS_PER_PAGE = "auto"   # "auto" (6 for wide video frames, 4 for upright photos), or 2 (large), 4, 6
PHOTO_MAP = True           # photo location map page (only if some photos have GPS)

# ---- SCENARIO TOGGLES ----
# True = include in the report. Each enabled scenario adds 2 pages (estimate + install layout)
# and a row on the page-1 comparison; report order follows this dict. Keys must match SCENARIOS.
SCENARIO_TOGGLES = {
    "Shingle": True,            # Architectural shingle
    "StandingSeam": True,       # Standing seam metal
    "ExposedFastener": True,    # Exposed-fastener metal (R-panel / PBR)
    "MetalTile": True,          # Stone-coated steel tile
}

PROJECT_NAME = "Roof Inspection & Estimate"

# ---- MULTIPLE STRUCTURES ----
# Roof faces are grouped into structures (house, detached garage, shed, ...) and the PDF gets a
# full report for each one, after a site summary page. Faces closer than STRUCTURE_GAP_M belong
# to the same structure, so an attached garage or porch stays with the house.
# To group faces yourself (geojson mode), give each feature a "structure" property in WebODM
# (e.g. "House", "Garage"); faces without one are grouped by distance.
SPLIT_STRUCTURES = True    # False = one report for all faces together
STRUCTURE_GAP_M = 1.0      # Faces farther apart than this are separate structures
STRUCTURE_NAMES = []       # Names by size, largest first, e.g. ["House", "Garage", "Shed"]
ORTHO_BUFFER_M = 4.5       # Padding around roof in meters for ortho views
SITE_MAP_BUFFER_M = 35.0   # Padding for the page-1 site map
BASEMAP_ZOOM = 16          # USGS USTopo tiles max out at zoom 16

# ---- COUNTY / STATE AERIAL IMAGERY (optional) ----
# Airplane orthoimagery (typically 3-6 in/px) as the background of the page-1 site map,
# around the drone orthophoto. Leave AERIAL_SOURCE = None for the USGS topo street map.
# If the imagery can't be loaded, the report prints a warning and uses the topo map.
# AERIAL_SOURCE can be any ONE of:
#   1. An ArcGIS REST service URL ending in /ImageServer or /MapServer. Most county and
#      state GIS sites publish imagery this way; look for "REST services" on their GIS
#      page. Example (Cook County):
#      "https://gis.cookcountyil.gov/imagery/rest/services/CookOrtho2023/ImageServer"
#   2. A tile URL with {z}/{x}/{y} placeholders, e.g. ".../MapServer/tile/{z}/{y}/{x}"
#   3. A GeoTIFF (.tif) or JPEG 2000 (.jp2) file downloaded from the county GIS site,
#      e.g. r"C:\Users\Kevin\Downloads\county_ortho_2024.tif" (any coordinate system).
# Only public services work (no login tokens).
AERIAL_SOURCE = None
AERIAL_LABEL = "County aerial imagery"   # Shown in the map title, e.g. "Williamson Co. 2024 aerial"
AERIAL_CREDIT = ""                       # Credit line printed on the map, e.g. "Imagery: Williamson County GIS"
AERIAL_RES_M = 0.075                     # Requested pixel size for ArcGIS services (0.075 m = 3 in)
CHUNK_POINTS = 5_000_000   # Chunk size when streaming a non-COPC LAZ/LAS

# ---- 3D MODEL PAGE ----
# Adds a page (after page 3) with the drone point cloud rendered in true color from five
# angles, with each roof facet outlined and labeled with its name and pitch.
MODEL_PAGE = True
MODEL_PAD_M = 6.0          # Ground/yard shown around the roof, meters
MODEL_MAX_PTS = 2_000_000  # Points used for rendering (randomly thinned above this)
MODEL_ELEV_DEG = 35        # Camera height angle for the views (0 = level, 90 = straight down)
# OPTIONAL: WebODM textured mesh (Download Assets -> Textured Model, a .zip with the .obj,
# .mtl and texture images) for a photo-realistic 3D model page.
#   USE_TEXTURED_MESH = True  -> use the mesh if MESH_PATH exists, else the point cloud
#   USE_TEXTURED_MESH = False -> always use the point cloud (no mesh needed)
USE_TEXTURED_MESH = True
MESH_PATH = os.path.join(DOWNLOADS_DIR, f"{TASK_PREFIX}-textured_model.zip")
MESH_SAMPLE_M = 0.012      # Texture sampling spacing on the mesh, meters (smaller = sharper, slower)
# Tree removal for the 3D model page (mesh or point cloud; needs color). Leaf-green surfaces
# that stand above the ground, or above the roof, are replaced: over the roof by that facet's
# roof color on its plane, elsewhere by lawn color at ground level. Measurements are unchanged.
REMOVE_TREES = True
TREE_MIN_HEIGHT_M = 1.0        # Outside the roof: green surfaces higher than this above ground
TREE_ROOF_CLEARANCE_M = 0.3    # Over the roof: green surfaces higher than this above the roof plane
TREE_GREEN_INDEX = 0.05        # Excess-green threshold (2g - r - b on normalized color); lower = more aggressive
POINT_PAD_M = 15.0         # Point cloud padding around roof (ground estimate + edge sections)

STEEP_PITCH = 8            # Pitch (x/12) at or above which steep charge applies
RIDGE_FLAT_DEG = 6.0       # Edge slope below this = Ridge/Eave, above = Hip/Rake

# Auto facet detection (FACET_SOURCE = "auto")
AUTO_MIN_HEIGHT_M = 2.0     # Ignore points lower than this above ground (lowest eave must be above it)
AUTO_VOXEL_M = 0.20         # Point cloud thinning cell size
AUTO_K = 12                 # Neighbors used for normals / region growing
AUTO_MAX_CURV = 0.03        # Max surface curvature for a point to count as planar (drops trees, edges)
AUTO_MIN_NZ = 0.30          # Min upward normal component (drops walls; 0.30 = ~72 deg slope)
AUTO_ANGLE_DEG = 8.0        # Max normal deviation within one roof plane
AUTO_PLANE_DIST_M = 0.06    # Max distance from the growing plane
AUTO_MIN_PTS = 25           # Min thinned points for a plane to count
AUTO_MIN_AREA_M2 = 1.5      # Drop facets smaller than this
AUTO_RASTER_M = 0.10        # Raster cell size used to build facet polygons
AUTO_GAP_M = 0.6            # Close seams/gaps up to this wide between planes
AUTO_SIMPLIFY_M = 0.30      # Polygon simplification tolerance (higher = straighter edges)

# Plane fitting / QA
RANSAC_ITERS = 300
RANSAC_THRESH_M = 0.05
RANSAC_MIN_NZ = 0.20       # Reject near-vertical candidate planes
RANSAC_MAX_PTS = 5000
INLIER_M = 0.10            # |residual| below this counts as plane inlier for QA
QA_MIN_PTS = 30
QA_MAX_RMSE_M = 0.05
QA_MIN_INLIER_PCT = 60.0

# Edge matching
MIN_SEG_M = 0.25           # Ignore segments / overlaps shorter than this
COLLINEAR_TOL_M = 0.40     # Max perpendicular offset between matched edges
ANGLE_TOL_DEG = 8.0        # Max angle between matched edges

# Each scenario prices the same measured quantities. ALL PRICES ARE PLACEHOLDERS - replace
# with supplier / sub quotes. Line bases: order_sq (area + waste), total_sq (no waste),
# steep_sq, ridge_hip_lf, valley_lf, eave_lf, rake_lf, eave_rake_lf, eave_ridge_lf (LF bases get waste_linear).
# layout style: "shingle" (staggered courses) or anything else = panels run eave to ridge.
# bundles_per_sq: round the first line up to whole bundles (None = no rounding).
SCENARIOS = {
    "Shingle": {
        "title": "Architectural Shingle",
        "waste_area": 0.12,
        "waste_linear": 0.10,
        "bundles_per_sq": 3,
        "overhead_profit_pct": 0.15,
        "layout": {
            "style": "shingle",
            "exposure_in": 5.625,       # Course exposure (5-5/8 in typical)
            "shingle_width_in": 39.375, # Shingle length (39-3/8 in typical)
            "stagger_in": 6.0,          # Joint offset between courses
            "edge_labels": {
                "Eave": "Drip edge + starter strip",
                "Rake": "Drip edge (over underlayment)",
                "Ridge": "Ridge cap",
                "Hip": "Hip cap",
                "Valley": "Valley metal + ice & water",
            },
            "steps": [
                "Tear off to the deck; repair or replace damaged decking.",
                "Drip edge at eaves, then underlayment, then drip edge at rakes (over underlayment).",
                "Ice & water shield at eaves and valleys per local code.",
                "Valley metal, then starter strip along the eaves.",
                "Shingle courses from the eave up at the exposure shown, staggering joints each course.",
                "Hip and ridge cap last, working away from the prevailing wind.",
            ],
        },
        "lines": [
            ("Shingles (rounded to bundles)", "order_sq", 135.00),
            ("Underlayment & Fasteners", "order_sq", 35.00),
            ("Tear-off & Install Labor", "total_sq", 190.00),
            (f"Steep-Slope Charge (>={STEEP_PITCH}/12)", "steep_sq", 45.00),
            ("Ridge Cap & Ventilation", "ridge_hip_lf", 6.50),
            ("Valley Metal & Ice/Water", "valley_lf", 8.00),
            ("Drip Edge (Eaves & Rakes)", "eave_rake_lf", 2.50),
            ("Starter Strip (Eaves)", "eave_lf", 1.75),
        ],
    },
    "StandingSeam": {
        "title": "Standing Seam Metal",
        "waste_area": 0.10,
        "waste_linear": 0.08,
        "bundles_per_sq": None,
        "overhead_profit_pct": 0.15,
        "layout": {
            "style": "standing_seam",
            "panel_width_in": 16.0,     # Panel coverage width
            "edge_labels": {
                "Eave": "Eave trim / drip edge",
                "Rake": "Rake trim",
                "Ridge": "Ridge cap + closures",
                "Hip": "Hip cap + closures",
                "Valley": "Valley flashing",
            },
            "steps": [
                "Tear off to the deck; repair decking; install high-temp underlayment.",
                "Eave trim first, then valley flashing.",
                "Start the first panel square to the eave at a rake; fasten clips at manufacturer spacing.",
                "Run panels eave to ridge, interlocking and seaming as you go. Hips need angle-cut panels.",
                "Cut panels to the cut list (add eave overhang; not included in the list).",
                "Rake trim, then ridge and hip caps with closures last.",
            ],
        },
        "lines": [
            ("Standing Seam Panels", "order_sq", 450.00),
            ("High-Temp Underlayment", "order_sq", 55.00),
            ("Clips, Fasteners & Sealant", "order_sq", 40.00),
            ("Tear-off & Install Labor", "total_sq", 400.00),
            (f"Steep-Slope Charge (>={STEEP_PITCH}/12)", "steep_sq", 75.00),
            ("Ridge/Hip Cap & Closures", "ridge_hip_lf", 18.00),
            ("Valley Flashing", "valley_lf", 20.00),
            ("Eave Trim / Drip Edge", "eave_lf", 7.00),
            ("Rake Trim", "rake_lf", 9.00),
        ],
    },
    "ExposedFastener": {
        "title": "Exposed-Fastener Metal (R-Panel)",
        "waste_area": 0.08,
        "waste_linear": 0.08,
        "bundles_per_sq": None,
        "overhead_profit_pct": 0.15,
        "layout": {
            "style": "panel",
            "panel_width_in": 36.0,     # R-panel / PBR coverage width
            "rib_spacing_in": 9.0,      # Rib spacing drawn within each panel
            "line_label": "Panel laps",
            "edge_labels": {
                "Eave": "Eave trim / drip edge",
                "Rake": "Rake trim",
                "Ridge": "Ridge cap + foam closures",
                "Hip": "Hip cap + foam closures",
                "Valley": "Valley flashing",
            },
            "steps": [
                "Tear off to the deck; repair decking; install synthetic underlayment.",
                "Eave trim first, then valley flashing.",
                "Start at a rake; run panels eave to ridge, lapping each over the previous panel with butyl tape in the side lap.",
                "Fasten with washered screws at the manufacturer's pattern; do not overdrive. Plan to re-check screws periodically.",
                "Foam closure strips at eave and ridge, then rake trim, then ridge and hip caps.",
                "Cut panels to the cut list (hips and valleys need angle cuts).",
            ],
        },
        "lines": [
            ("Exposed-Fastener Panels (R-Panel)", "order_sq", 260.00),
            ("Synthetic Underlayment", "order_sq", 40.00),
            ("Screws w/ Washers & Butyl Tape", "order_sq", 25.00),
            ("Tear-off & Install Labor", "total_sq", 275.00),
            (f"Steep-Slope Charge (>={STEEP_PITCH}/12)", "steep_sq", 60.00),
            ("Ridge/Hip Cap", "ridge_hip_lf", 12.00),
            ("Valley Flashing", "valley_lf", 14.00),
            ("Eave Trim / Drip Edge", "eave_lf", 5.00),
            ("Rake Trim", "rake_lf", 6.00),
            ("Foam Closure Strips (Eave & Ridge)", "eave_ridge_lf", 3.50),
        ],
    },
    "MetalTile": {
        "title": "Stone-Coated Steel Tile",
        "waste_area": 0.12,
        "waste_linear": 0.10,
        "bundles_per_sq": None,
        "overhead_profit_pct": 0.15,
        "layout": {
            "style": "shingle",         # Courses of overlapping tiles
            "exposure_in": 14.0,        # Course exposure
            "shingle_width_in": 52.0,   # Tile panel length
            "stagger_in": 0.0,          # 0 = joints line up; set e.g. 13 to stagger
            "line_label": "Tile courses",
            "edge_labels": {
                "Eave": "Eave closure + drip edge",
                "Rake": "Rake trim / drip edge",
                "Ridge": "Ridge cap",
                "Hip": "Hip cap",
                "Valley": "Valley flashing",
            },
            "steps": [
                "Tear off to the deck; repair decking; install underlayment (battens if required by the system).",
                "Drip edge and eave closure, then valley flashing.",
                "Lay tile panels from the eave up, overlapping courses at the exposure shown.",
                "Fasten per manufacturer pattern; walk only on the supported areas of the tile.",
                "Rake trim, then hip and ridge caps last.",
                "Check the manufacturer's spec for stagger, headlap and batten spacing.",
            ],
        },
        "lines": [
            ("Stone-Coated Steel Tiles", "order_sq", 520.00),
            ("Underlayment", "order_sq", 45.00),
            ("Battens, Fasteners & Sealant", "order_sq", 60.00),
            ("Tear-off & Install Labor", "total_sq", 450.00),
            (f"Steep-Slope Charge (>={STEEP_PITCH}/12)", "steep_sq", 80.00),
            ("Ridge/Hip Cap", "ridge_hip_lf", 24.00),
            ("Valley Flashing", "valley_lf", 26.00),
            ("Eave Closure / Starter", "eave_lf", 8.00),
            ("Drip Edge (Eaves & Rakes)", "eave_rake_lf", 6.00),
        ],
    },
}

ACTIVE_SCENARIOS = [k for k, on in SCENARIO_TOGGLES.items() if on and k in SCENARIOS]

# Items photogrammetry can't see. Set qty to 0 to omit. (label, qty, unit, unit_cost)
# Step flashing LF must be entered by hand: wall-adjacent edges are not detectable here
# and currently show up as Eave/Rake.
ALLOWANCES = [
    ("Pipe Boots & Roof Vents", 4, "ea", 45.00),
    ("Chimney / Step Flashing", 0, "LF", 14.00),
    ("Decking Replacement", 4, "sheet", 85.00),
    ("Dumpster / Haul-Off", 1, "ea", 450.00),
    ("Permit", 1, "ea", 200.00),
]

DISCLAIMER = ("Photogrammetry-based estimate, not a bid. Quantities carry measurement error; "
              "field-verify dimensions, pitch, and flagged facets before ordering.")
if FACET_SOURCE == "auto":
    DISCLAIMER += " Roof facets were auto-detected from the point cloud and not manually reviewed."

SQM_TO_SQFT = 10.7639104
M_TO_FT = 3.2808399
COS_ANG = math.cos(math.radians(ANGLE_TOL_DEG))

EDGE_COLORS = {
    "Ridge": "#FF2E2E",   # Bright Red
    "Valley": "#00B4FF",  # Bright Cyan-Blue
    "Hip": "#FF9900",     # Bright Orange
    "Eave": "#00E676",    # Bright Green
    "Rake": "#D580FF"     # Bright Purple
}


# ==========================================
# INPUT CHECKS
# ==========================================
def check_inputs():
    if FACET_SOURCE not in ("geojson", "auto"):
        print(f"ERROR: FACET_SOURCE must be 'geojson' or 'auto', got {FACET_SOURCE!r}", file=sys.stderr)
        sys.exit(1)
    required = {"LAZ_PATH": LAZ_PATH}
    if FACET_SOURCE == "geojson":
        required["GEOJSON_PATH"] = GEOJSON_PATH
    elif ROOF_ROI_GEOJSON:
        required["ROOF_ROI_GEOJSON"] = ROOF_ROI_GEOJSON
    optional = {"ORTHO_PATH": ORTHO_PATH}
    outputs = {"OUT_PDF": OUT_PDF, "OUT_CSV": OUT_CSV,
               "OUT_EDGES_CSV": OUT_EDGES_CSV, "OUT_EDGES_GEOJSON": OUT_EDGES_GEOJSON,
               "OUT_ESTIMATE_CSV": OUT_ESTIMATE_CSV, "OUT_CUTLIST_CSV": OUT_CUTLIST_CSV}

    errors = 0
    bad = [k for k in SCENARIO_TOGGLES if k not in SCENARIOS]
    if bad:
        print(f"ERROR: SCENARIO_TOGGLES has unknown keys {bad}; valid: {list(SCENARIOS)}", file=sys.stderr)
        errors += 1
    for k in SCENARIOS:
        if k not in SCENARIO_TOGGLES:
            print(f"WARNING: scenario '{k}' is not in SCENARIO_TOGGLES (treated as off)", file=sys.stderr)
    if not ACTIVE_SCENARIOS:
        print("ERROR: no scenarios enabled in SCENARIO_TOGGLES", file=sys.stderr)
        errors += 1
    for k, p in required.items():
        if not os.path.isfile(p):
            print(f"ERROR: {k} not found: {p}", file=sys.stderr)
            if k == "LAZ_PATH":
                print(f"       Also tried: {', '.join(LAZ_NAMES[1:])} with prefix {TASK_PREFIX}", file=sys.stderr)
            d = os.path.dirname(p)
            if os.path.isdir(d):
                near = sorted(n for n in os.listdir(d) if n.startswith(TASK_PREFIX))
                if near:
                    print(f"       Files in {d} starting with TASK_PREFIX: {', '.join(near)}", file=sys.stderr)
                else:
                    print(f"       No files in {d} start with TASK_PREFIX '{TASK_PREFIX}' - check DOWNLOADS_DIR / TASK_PREFIX.", file=sys.stderr)
            else:
                print(f"       Folder does not exist: {d} - check DOWNLOADS_DIR.", file=sys.stderr)
            errors += 1
    for k, p in optional.items():
        if not os.path.isfile(p):
            print(f"WARNING: {k} not found: {p} (continuing without it)", file=sys.stderr)
    for k, p in outputs.items():
        d = os.path.dirname(p) or "."
        if not os.path.isdir(d):
            print(f"ERROR: {k} directory does not exist: {d}", file=sys.stderr)
            errors += 1
    if errors:
        sys.exit(1)


# ==========================================
# GEOMETRY, PLANE & RASTER HELPERS
# ==========================================
FACET_COL_WIDTHS = [0.20, 0.07, 0.09, 0.09, 0.08, 0.08, 0.08, 0.09, 0.22]  # page-3 table, sums to 1


def title_fs(text, max_chars, base=15.0):
    """Shrink banner title font so long titles stay inside the banner."""
    return base if len(text) <= max_chars else base * max_chars / len(text)


def text_color_for_bg(rgba):
    """Return black or white text color based on background luminance."""
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "black" if lum > 0.55 else "white"


def facet_color(i, n):
    """tab20 for <=20 facets, evenly spaced hsv beyond that so colors stay unique."""
    if n <= 20:
        return plt.cm.tab20(i % 20)
    return plt.cm.hsv(i / n)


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


def load_cropped_ortho(ortho_path, bounds, buffer_m=5.0):
    """Window-read the orthophoto around the roof bounds to keep memory low."""
    if not ortho_path or not os.path.exists(ortho_path):
        print(f"WARNING: orthophoto not found at {ortho_path} - plotting without it.", file=sys.stderr)
        return None, None

    minx, miny, maxx, maxy = bounds
    minx -= buffer_m
    miny -= buffer_m
    maxx += buffer_m
    maxy += buffer_m

    with rasterio.open(ortho_path) as src:
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if window.width <= 0 or window.height <= 0:
            print("WARNING: roof bounds do not overlap the orthophoto.", file=sys.stderr)
            return None, None

        band_count = min(src.count, 4)
        img = src.read(list(range(1, band_count + 1)), window=window)
        img = np.transpose(img, (1, 2, 0))
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)

        if img.dtype != np.uint8:
            img = np.clip(img / max(img.max(), 1) * 255, 0, 255).astype(np.uint8)

        win_bounds = rasterio.windows.bounds(window, src.transform)
        extent = [win_bounds[0], win_bounds[2], win_bounds[1], win_bounds[3]]
        return img, extent


def load_aerial(bounds, crs):
    """County/state aerial imagery for `bounds` (minx, miny, maxx, maxy) in the LAZ `crs`.

    Returns (rgb_uint8_image, [xmin, xmax, ymin, ymax]) for ArcGIS services and local
    files, the string "tiles" for a {z}/{x}/{y} URL (drawn later with contextily),
    or (None, None) if AERIAL_SOURCE is not set or loading fails.
    """
    src_ref = (AERIAL_SOURCE or "").strip()
    if not src_ref:
        return None, None
    minx, miny, maxx, maxy = bounds
    try:
        # --- tile URL: contextily draws it directly ---
        if "{z}" in src_ref:
            return "tiles", None

        # --- ArcGIS REST ImageServer / MapServer: ask for one image of exactly this area ---
        if src_ref.lower().startswith("http"):
            import io
            import requests
            from PIL import Image
            base = src_ref.rstrip("/")
            epsg = crs.to_epsg() if hasattr(crs, "to_epsg") else None
            sr = str(epsg) if epsg else json.dumps({"wkt": crs.to_wkt()})
            w_px = int(min(2048, max(256, (maxx - minx) / AERIAL_RES_M)))
            h_px = int(min(2048, max(256, (maxy - miny) / AERIAL_RES_M)))
            params = {"bbox": f"{minx},{miny},{maxx},{maxy}", "bboxSR": sr, "imageSR": sr,
                      "size": f"{w_px},{h_px}", "f": "json"}
            if base.lower().endswith("/imageserver"):
                url = base + "/exportImage"
                params.update(format="jpgpng", interpolation="RSP_BilinearInterpolation")
            elif base.lower().endswith("/mapserver"):
                url = base + "/export"
                params.update(format="png32", transparent="false")
            else:
                raise ValueError("URL must end in /ImageServer or /MapServer, or contain {z}/{x}/{y}")
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            meta = resp.json()
            if "error" in meta:
                raise RuntimeError(meta["error"].get("message", meta["error"]))
            img_resp = requests.get(meta["href"], timeout=60)
            img_resp.raise_for_status()
            img_bytes = img_resp.content
            img = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
            e = meta.get("extent", {})   # the server may adjust the extent; trust what it returns
            extent = [e.get("xmin", minx), e.get("xmax", maxx), e.get("ymin", miny), e.get("ymax", maxy)]
            print(f"Aerial imagery: {img.shape[1]}x{img.shape[0]} px from {base}")
            return img, extent

        # --- local GeoTIFF / JP2: reproject on the fly to the LAZ CRS and crop ---
        if not os.path.isfile(src_ref):
            raise FileNotFoundError(src_ref)
        with rasterio.open(src_ref) as src, WarpedVRT(src, crs=crs, resampling=Resampling.bilinear) as vrt:
            window = from_bounds(minx, miny, maxx, maxy, transform=vrt.transform)
            window = window.intersection(rasterio.windows.Window(0, 0, vrt.width, vrt.height))
            if window.width <= 0 or window.height <= 0:
                raise ValueError("the imagery file does not cover this roof")
            bands = [1, 2, 3] if vrt.count >= 3 else [1]   # RGB; drops NIR on 4-band imagery
            img = np.transpose(vrt.read(bands, window=window), (1, 2, 0))
            if img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
            if img.dtype != np.uint8:
                img = np.clip(img / max(img.max(), 1) * 255, 0, 255).astype(np.uint8)
            wb = rasterio.windows.bounds(window, vrt.transform)
            print(f"Aerial imagery: {img.shape[1]}x{img.shape[0]} px from {src_ref}")
            return img, [wb[0], wb[2], wb[1], wb[3]]
    except Exception as e:
        print(f"WARNING: aerial imagery failed to load ({e}) - using the street map instead.", file=sys.stderr)
        return None, None


def read_crs():
    """CRS from the LAZ header, falling back to the orthophoto CRS."""
    with laspy.open(LAZ_PATH) as r:
        crs = r.header.parse_crs()
    if crs is None and os.path.isfile(ORTHO_PATH):
        with rasterio.open(ORTHO_PATH) as src:
            crs = src.crs
    return crs


def load_report_photos(crs):
    """Collect PHOTO_DIR + PHOTOS into a list of dicts: num, path, caption, img (RGB array,
    rotated per EXIF and downsized to keep the PDF small), meta text, xy (photo position in
    the LAZ CRS, or None without GPS)."""
    from PIL import Image, ImageOps
    items = []
    if PHOTO_DIR:
        if os.path.isdir(PHOTO_DIR):
            for n in sorted(os.listdir(PHOTO_DIR)):
                if n.lower().endswith((".jpg", ".jpeg", ".png")):
                    items.append((os.path.join(PHOTO_DIR, n), None))
        else:
            print(f"WARNING: PHOTO_DIR not found: {PHOTO_DIR}", file=sys.stderr)
    for entry in PHOTOS:
        items.append((entry, None) if isinstance(entry, str) else (entry[0], entry[1]))

    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True) if crs is not None else None
    photos = []
    for path, caption in items:
        try:
            im = Image.open(path)
            exif = im.getexif()
            gps = exif.get_ifd(0x8825)
            taken = exif.get_ifd(0x8769).get(36867) or exif.get(306)
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1600, 1600))
        except Exception as e:
            print(f"WARNING: skipping photo {path}: {e}", file=sys.stderr)
            continue
        lat = lon = None
        try:
            if 2 in gps and 4 in gps:
                dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
                lat = dms(gps[2]) * (-1 if gps.get(1) in ("S", b"S") else 1)
                lon = dms(gps[4]) * (-1 if gps.get(3) in ("W", b"W") else 1)
        except Exception:
            lat = lon = None
        if caption is None:
            stem = os.path.splitext(os.path.basename(path))[0]
            # "03 North slope.jpg" -> "North slope" (leading numbers only set the order)
            caption = re.sub(r"^\d+[\s._-]*", "", stem).replace("_", " ").strip() or stem
        meta = []
        if taken:
            meta.append(str(taken).replace(":", "-", 2))
        if lat is not None:
            meta.append(f"GPS {lat:.6f}, {lon:.6f}")
        photos.append({
            "num": len(photos) + 1, "path": path, "caption": caption, "img": np.asarray(im),
            "meta": "  ·  ".join(meta),
            "xy": to_crs.transform(lon, lat) if (lat is not None and to_crs) else None,
        })
    if items:
        print(f"Inspection photos: {len(photos)} of {len(items)} loaded, "
              f"{sum(p['xy'] is not None for p in photos)} with GPS.")
    return photos


def photos_per_page(photos):
    """2, 4 or 6. 'auto': mostly wide photos (video frames) -> 6, otherwise 4."""
    if PHOTOS_PER_PAGE in (2, 4, 6):
        return PHOTOS_PER_PAGE
    wide = sum(p["img"].shape[1] > p["img"].shape[0] * 1.2 for p in photos)
    return 6 if wide * 2 >= len(photos) else 4


def photo_page_count(photos):
    """(map pages, photo pages) the photos will add."""
    if not photos:
        return 0, 0
    has_gps = PHOTO_MAP and any(p["xy"] is not None for p in photos)
    return (1 if has_gps else 0), int(math.ceil(len(photos) / photos_per_page(photos)))


def photo_pages(pdf, photos, facet_records, roof_bounds):
    """Photo location map (if GPS) + photo pages, 2/4/6 per page with numbered captions."""
    n_map, n_pages = photo_page_count(photos)
    if n_map:
        located = [p for p in photos if p["xy"] is not None]
        xs = [p["xy"][0] for p in located] + [roof_bounds[0], roof_bounds[2]]
        ys = [p["xy"][1] for p in located] + [roof_bounds[1], roof_bounds[3]]
        b = (min(xs), min(ys), max(xs), max(ys))
        fig = plt.figure(figsize=(8.5, 11))
        fig.suptitle("Inspection Photo Locations", fontsize=14, fontweight="bold", color="#1B365D", y=0.965)
        fig.text(0.5, 0.935, "Numbered pins show where each photo was taken (from its GPS; accurate to a few meters).",
                 ha="center", fontsize=8.5, color="#555555")
        ax = fig.add_axes([0.05, 0.08, 0.90, 0.83])
        img, ext = load_cropped_ortho(ORTHO_PATH, b, buffer_m=6.0)
        if img is not None:
            ax.imshow(img, extent=ext, origin="upper", zorder=0)
        for f in facet_records:
            x, y = f["poly"].exterior.xy
            ax.add_patch(MplPolygon(np.column_stack((x, y)), closed=True, facecolor=f["color"],
                                    edgecolor="white", alpha=0.25, lw=0.8, zorder=1))
        for p in located:
            ax.scatter(*p["xy"], s=230, color="#B3261E", edgecolor="white", linewidth=1.5, zorder=3)
            ax.text(*p["xy"], str(p["num"]), color="white", fontsize=7.5, fontweight="bold",
                    ha="center", va="center", zorder=4)
        pad = 6.0
        ax.set_xlim(b[0] - pad, b[2] + pad)
        ax.set_ylim(b[1] - pad, b[3] + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        missing = [str(p["num"]) for p in photos if p["xy"] is None]
        if missing:
            fig.text(0.05, 0.05, f"No GPS (not shown): photo {', '.join(missing)}.", fontsize=8, color="#666666")
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

    per = photos_per_page(photos)
    cols, rows = (1, 2) if per == 2 else (2, per // 2)
    for page in range(n_pages):
        fig = plt.figure(figsize=(8.5, 11))
        title = "Inspection Photos" + (f" ({page + 1} of {n_pages})" if n_pages > 1 else "")
        fig.suptitle(title, fontsize=14, fontweight="bold", color="#1B365D", y=0.965)
        cell_w, cell_h = 0.90 / cols, 0.87 / rows
        fig_w, fig_h = fig.get_size_inches()
        chunk = photos[page * per:(page + 1) * per]
        top = 0.92
        for r0 in range(0, len(chunk), cols):
            row = chunk[r0:r0 + cols]
            sizes = []
            for p in row:            # fit each photo in its cell at its own aspect ratio
                ih, iw = p["img"].shape[:2]
                max_w, max_h = cell_w - 0.02, cell_h - 0.065   # figure fractions
                w = min(max_w, max_h * fig_h * iw / (ih * fig_w))
                sizes.append((w, w * fig_w * ih / (iw * fig_h), max_w))
            row_h = max(h for _, h, _ in sizes)
            for k, (p, (w, h, max_w)) in enumerate(zip(row, sizes)):
                x0 = 0.05 + k * cell_w + 0.01 + (max_w - w) / 2
                ax = fig.add_axes([x0, top - h, w, h])
                ax.imshow(p["img"])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#D0D7DE")
                fig.text(x0, top - h - 0.018, textwrap.shorten(f"{p['num']}. {p['caption']}", 100 // cols),
                         fontsize=9, fontweight="bold", color="#1B365D")
                if p["meta"]:
                    fig.text(x0, top - h - 0.035, p["meta"], fontsize=7, color="#666666")
            top -= row_h + 0.06          # next row starts under this row's captions
        pdf.savefig(fig, dpi=200)
        plt.close(fig)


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



def read_colored_points(bounds, pad):
    """Points near the roof with RGB colors in 0-1 (None if the cloud has no color)."""
    minx, miny, maxx, maxy = bounds
    lo, hi = (minx - pad, miny - pad), (maxx + pad, maxy + pad)

    def take(las_like, mask=None):
        dims = set(las_like.point_format.dimension_names)
        sel = slice(None) if mask is None else mask
        xyz = np.vstack((np.asarray(las_like.x)[sel], np.asarray(las_like.y)[sel], np.asarray(las_like.z)[sel])).T
        rgb = None
        if {"red", "green", "blue"} <= dims:
            rgb = np.vstack((np.asarray(las_like.red)[sel], np.asarray(las_like.green)[sel],
                             np.asarray(las_like.blue)[sel])).T.astype(np.float32)
        return xyz, rgb

    if is_copc(LAZ_PATH):
        try:
            with laspy.CopcReader.open(LAZ_PATH) as reader:
                xyz, rgb = take(reader.query(laspy.Bounds(mins=np.array(lo), maxs=np.array(hi))))
        except Exception as e:
            print(f"WARNING: COPC query failed ({e}); streaming the file instead.", file=sys.stderr)
            xyz = None
    else:
        xyz = None
    if xyz is None:
        parts, cparts = [], []
        with laspy.open(LAZ_PATH) as reader:
            for chunk in reader.chunk_iterator(CHUNK_POINTS):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
                if m.any():
                    a, c = take(chunk, m)
                    parts.append(a)
                    if c is not None:
                        cparts.append(c)
        xyz = np.vstack(parts) if parts else np.empty((0, 3))
        rgb = np.vstack(cparts) if cparts and len(cparts) == len(parts) else None
    if rgb is not None and len(rgb):
        # LAS stores 16-bit color, but many tools (WebODM included) write 8-bit values
        rgb = rgb / (65535.0 if rgb.max() > 255 else 255.0)
    return xyz, rgb


def load_textured_mesh(zip_path, bounds, pad, ref_xyz=None):
    """Load WebODM's textured mesh (odm_textured_model_geo.obj inside the zip), keep the
    triangles near the roof, and return them as densely sampled colored points
    (xyz, rgb 0-1) so render_cloud can draw them with correct occlusion.

    ODM writes the mesh with an x/y offset subtracted (to keep float precision). The offset
    is read from a coords.txt if the zip has one; otherwise the mesh is moved onto the LAZ.
    Either way the final position is refined against the point cloud `ref_xyz`.
    Returns (None, None) if the file is missing or can't be read.
    """
    import zipfile
    import io
    from PIL import Image
    if not zip_path or not os.path.isfile(zip_path):
        print(f"No textured mesh at {zip_path} - using the point cloud for the 3D model page.")
        return None, None
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            objs = [n for n in names if n.lower().endswith(".obj")]
            if not objs:
                raise ValueError("no .obj file in the zip")
            obj_name = next((n for n in objs if "_geo" in n), objs[0])
            folder = obj_name.rsplit("/", 1)[0] + "/" if "/" in obj_name else ""

            # --- parse OBJ: vertices, texture coords, faces per material ---
            V, VT, faces, face_mat = [], [], [], []
            mtllib, mat = None, None
            for line in io.TextIOWrapper(z.open(obj_name), encoding="utf-8", errors="ignore"):
                if line.startswith("v "):
                    V.append(line.split()[1:4])
                elif line.startswith("vt "):
                    VT.append(line.split()[1:3])
                elif line.startswith("f "):
                    idx = [w.split("/") for w in line.split()[1:]]
                    for k in range(1, len(idx) - 1):            # fan-triangulate polygons
                        tri = (idx[0], idx[k], idx[k + 1])
                        faces.append([int(t[0]) for t in tri] + [int(t[1]) if len(t) > 1 and t[1] else 0 for t in tri])
                        face_mat.append(mat)
                elif line.startswith("usemtl"):
                    mat = line.split(maxsplit=1)[1].strip()
                elif line.startswith("mtllib"):
                    mtllib = line.split(maxsplit=1)[1].strip()
            V = np.asarray(V, dtype=np.float64)
            VT = np.asarray(VT, dtype=np.float64) if VT else np.zeros((1, 2))
            F = np.asarray(faces, dtype=np.int64)
            F[:, :3] -= 1                                          # OBJ indices are 1-based
            F[:, 3:] = np.where(F[:, 3:] > 0, F[:, 3:] - 1, 0)
            face_mat = np.asarray(face_mat, dtype=object)

            # --- textures from the .mtl ---
            textures = {}
            mtl_name = folder + mtllib if mtllib and (folder + mtllib) in names else next((n for n in names if n.lower().endswith(".mtl")), None)
            if mtl_name:
                cur = None
                for line in io.TextIOWrapper(z.open(mtl_name), encoding="utf-8", errors="ignore"):
                    if line.startswith("newmtl"):
                        cur = line.split(maxsplit=1)[1].strip()
                    elif line.strip().startswith("map_Kd") and cur:
                        tex = line.split(maxsplit=1)[1].strip()
                        tex_path = folder + tex if (folder + tex) in names else tex
                        if tex_path in names:
                            textures[cur] = np.asarray(Image.open(io.BytesIO(z.read(tex_path))).convert("RGB"), dtype=np.float32) / 255.0

            # --- ODM coordinate offset ---
            coords = next((n for n in names if n.lower().endswith("coords.txt")), None)
            offset = np.zeros(3)
            if coords:
                lines = z.read(coords).decode("utf-8", "ignore").split("\n")
                xy = [float(t) for t in lines[1].split()[:2]]
                offset[:2] = xy
        if not coords:
            with laspy.open(LAZ_PATH) as r:
                laz_c = (np.asarray(r.header.mins) + np.asarray(r.header.maxs)) / 2
            mesh_c = (V.min(axis=0) + V.max(axis=0)) / 2
            if np.hypot(*(laz_c[:2] - mesh_c[:2])) > 1000:       # mesh is in local (offset) coordinates
                offset[:2] = laz_c[:2] - mesh_c[:2]
            if abs(laz_c[2] - mesh_c[2]) > 200:
                offset[2] = laz_c[2] - mesh_c[2]
        V = V + offset

        # --- keep triangles near the roof ---
        minx, miny, maxx, maxy = bounds
        tri = V[F[:, :3]]                                          # (n, 3 vertices, xyz)
        tmin, tmax = tri.min(axis=1), tri.max(axis=1)              # keep any triangle that overlaps the area
        keep = (tmax[:, 0] > minx - pad) & (tmin[:, 0] < maxx + pad) & (tmax[:, 1] > miny - pad) & (tmin[:, 1] < maxy + pad)
        tri, uv, mats = tri[keep], VT[F[keep][:, 3:]], face_mat[keep]
        if not len(tri):
            raise ValueError("the mesh has no triangles near the roof")

        # --- sample each triangle densely; color from its texture ---
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        spacing = max(MESH_SAMPLE_M, np.sqrt(area.sum() * 2.5 / (MODEL_MAX_PTS * 2)))
        n_per = np.maximum(1, np.ceil(area * 2.5 / spacing ** 2)).astype(np.int64)
        rep = np.repeat(np.arange(len(tri)), n_per)
        rng = np.random.default_rng(0)
        a, b = rng.random(len(rep)), rng.random(len(rep))
        flip = a + b > 1                                           # uniform points inside a triangle
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        w = np.column_stack((1 - a - b, a, b))
        xyz = np.einsum("nk,nkd->nd", w, tri[rep])
        uvs = np.einsum("nk,nkd->nd", w, uv[rep])
        rgb = np.full((len(rep), 3), 0.6, dtype=np.float32)        # grey where there is no texture
        for name, tex in textures.items():
            m = mats[rep] == name
            if m.any():
                th, tw = tex.shape[:2]
                px = np.clip((uvs[m, 0] % 1.0) * (tw - 1), 0, tw - 1).astype(np.int64)
                py = np.clip((1 - uvs[m, 1] % 1.0) * (th - 1), 0, th - 1).astype(np.int64)
                rgb[m] = tex[py, px]
        # crop the samples too (big triangles, e.g. flat lawn, can reach far past the roof)
        inside = (xyz[:, 0] > minx - pad) & (xyz[:, 0] < maxx + pad) & (xyz[:, 1] > miny - pad) & (xyz[:, 1] < maxy + pad)
        xyz, rgb = xyz[inside], rgb[inside]

        # --- refine the position against the point cloud (median nearest-neighbor shift) ---
        if ref_xyz is not None and len(ref_xyz) > 100 and len(xyz) > 100:
            from scipy.spatial import cKDTree
            tree = cKDTree(ref_xyz)
            sample = xyz[rng.choice(len(xyz), min(len(xyz), 50000), replace=False)]
            total = np.zeros(3)
            for max_d in (5.0, 2.0, 1.0, 0.5, 0.3, 0.3):
                d, i = tree.query(sample + total, distance_upper_bound=max_d)
                ok = np.isfinite(d)
                if ok.sum() < 50:
                    break
                total += np.median(ref_xyz[i[ok]] - (sample[ok] + total), axis=0)
            xyz = xyz + total
            print(f"Textured mesh aligned to the point cloud (fine shift {np.round(total, 2).tolist()} m).")

        print(f"Textured mesh: {len(tri):,} triangles near the roof, {len(textures)} texture(s), {len(xyz):,} samples.")
        return xyz, rgb
    except Exception as e:
        print(f"WARNING: could not use the textured mesh ({e}) - using the point cloud instead.", file=sys.stderr)
        return None, None


def remove_trees(xyz, rgb, facet_records, ground_xyz):
    """Hide trees in the 3D model: leaf-green samples above the roof planes (inside the roof
    outline) or above TREE_MIN_HEIGHT_M (outside it) are flattened onto the roof plane /
    ground and recolored with the facet's roof color / the lawn color.
    `ground_xyz` (the LAZ points) gives the ground height. Returns (xyz, rgb, n_removed)."""
    from scipy.ndimage import minimum_filter
    xyz, rgb = xyz.copy(), rgb.copy()
    s = rgb.sum(axis=1) + 1e-6
    exg = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / s          # excess green, normalized
    green = exg > TREE_GREEN_INDEX

    # Ground height: lowest LAZ point per 1 m cell, then the lowest within 5 m (gets under trees)
    gx0, gy0 = ground_xyz[:, 0].min(), ground_xyz[:, 1].min()
    nx = int(np.ceil(np.ptp(ground_xyz[:, 0]))) + 1
    ny = int(np.ceil(np.ptp(ground_xyz[:, 1]))) + 1
    gi = np.clip((ground_xyz[:, 0] - gx0).astype(np.int64), 0, nx - 1)
    gj = np.clip((ground_xyz[:, 1] - gy0).astype(np.int64), 0, ny - 1)
    grid = np.full(nx * ny, np.inf)
    np.minimum.at(grid, gj * nx + gi, ground_xyz[:, 2])
    grid = grid.reshape(ny, nx)
    grid[~np.isfinite(grid)] = np.percentile(ground_xyz[:, 2], 5)
    grid = minimum_filter(grid, size=5)
    si = np.clip((xyz[:, 0] - gx0).astype(np.int64), 0, nx - 1)
    sj = np.clip((xyz[:, 1] - gy0).astype(np.int64), 0, ny - 1)
    ground = grid[sj, si]

    on_roof = np.zeros(len(xyz), dtype=bool)
    removed = np.zeros(len(xyz), dtype=bool)
    for f in facet_records:
        inside = shapely.contains_xy(f["poly"], xyz[:, 0], xyz[:, 1])
        if not inside.any():
            continue
        on_roof |= inside
        pz = plane_z(xyz[inside, 0], xyz[inside, 1], f["normal"], f["centroid"])
        # leaves above the roof plane, or tucked under the eaves (anything green this high
        # inside the roof outline is a branch: walls and roofing aren't leaf-green)
        above = green[inside] & ((xyz[inside, 2] > pz + TREE_ROOF_CLEARANCE_M) |
                                 (xyz[inside, 2] - ground[inside] > TREE_MIN_HEIGHT_M))
        idx = np.flatnonzero(inside)
        near_plane = np.abs(xyz[inside, 2] - pz) <= TREE_ROOF_CLEARANCE_M
        roof_col = np.median(rgb[idx[near_plane & ~green[inside]]], axis=0) if (near_plane & ~green[inside]).any() \
            else np.array([0.45, 0.45, 0.45])
        hit = idx[above]
        xyz[hit, 2] = pz[above]
        rgb[hit] = roof_col
        removed[hit] = True

    tall = green & ~on_roof & (xyz[:, 2] - ground > TREE_MIN_HEIGHT_M)
    low_green = green & ~on_roof & (xyz[:, 2] - ground < 0.3)
    lawn_col = np.median(rgb[low_green], axis=0) if low_green.any() else np.array([0.35, 0.5, 0.3])
    xyz[tall, 2] = ground[tall]
    rgb[tall] = lawn_col
    removed |= tall
    return xyz, rgb, int(removed.sum())


def view_axes(azim_deg, elev_deg):
    """Unit vectors for a camera at compass bearing `azim_deg` (0 = N, 90 = E) from the
    house and `elev_deg` above the horizon: (to_camera, screen_right, screen_up)."""
    a, e = np.radians(azim_deg), np.radians(elev_deg)
    c = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    r = np.array([-np.cos(a), np.sin(a), 0.0])
    u = np.cross(c, r)
    return c, r, u


def render_cloud(xyz, rgb, azim_deg, elev_deg, frame, px_size):
    """Render points to an RGB image with a z-buffer: each pixel shows the point closest
    to the camera, so walls and roofs hide what is behind them (unlike a 3D scatter plot).
    `frame` = (sx_min, sx_max, sy_min, sy_max) in screen meters; `px_size` = meters/pixel."""
    c, r, u = view_axes(azim_deg, elev_deg)
    sx, sy, depth = xyz @ r, xyz @ u, xyz @ c
    x0, x1, y0, y1 = frame
    w = int(np.ceil((x1 - x0) / px_size)) + 2
    h = int(np.ceil((y1 - y0) / px_size)) + 2
    ix = np.floor((sx - x0) / px_size).astype(np.int64)
    iy = np.floor((y1 - sy) / px_size).astype(np.int64)
    # 2x2 splat per point fills the small gaps between points
    ix = np.concatenate([ix, ix + 1, ix, ix + 1])
    iy = np.concatenate([iy, iy, iy + 1, iy + 1])
    d = np.tile(depth, 4)
    col = np.tile(rgb, (4, 1))
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    flat, d, col = iy[ok] * w + ix[ok], d[ok], col[ok]
    order = np.lexsort((d, flat))                 # by pixel, then nearest to camera last
    flat, col = flat[order], col[order]
    last = np.r_[flat[1:] != flat[:-1], True]     # last entry per pixel = nearest point
    img = np.ones((h * w, 3), dtype=np.float32)   # white background
    img[flat[last]] = col[last]
    img = img.reshape(h, w, 3)
    # Fill pinholes: an empty pixel with at least 5 of 8 filled neighbors takes their average
    # (open background has few filled neighbors, so it stays white)
    # (two passes, so small clusters of 2-3 empty pixels are filled too)
    filled = np.zeros(h * w, dtype=bool)
    filled[flat[last]] = True
    filled = filled.reshape(h, w)
    for _ in range(2):
        cnt = np.zeros((h, w), dtype=np.float32)
        acc = np.zeros((h, w, 3), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    f = np.roll(np.roll(filled, dy, 0), dx, 1)
                    cnt += f
                    acc += np.roll(np.roll(img, dy, 0), dx, 1) * f[..., None]
        hole = ~filled & (cnt >= 5)
        img[hole] = acc[hole] / cnt[hole][:, None]
        filled |= hole
    return img, (x0, x0 + w * px_size, y1 - h * px_size, y1)


def draw_model_view(ax, xyz, rgb, facet_records, azim_deg, elev_deg, title, labels=True):
    """One rendered view of the point cloud with the measured facets outlined on top."""
    c, r, u = view_axes(azim_deg, elev_deg)
    sx, sy = xyz @ r, xyz @ u
    lo_x, hi_x = np.percentile(sx, [0.2, 99.8])
    lo_y, hi_y = np.percentile(sy, [0.2, 99.8])
    span = max(hi_x - lo_x, hi_y - lo_y)
    # pixel size ~ point spacing so the splats touch; capped to keep the PDF small
    spacing = np.sqrt(max((hi_x - lo_x) * (hi_y - lo_y), 1.0) / max(len(xyz), 1))
    px = max(spacing * 1.25, span / 1600)
    img, ext = render_cloud(xyz, rgb, azim_deg, elev_deg, (lo_x, hi_x, lo_y, hi_y), px)
    ax.imshow(img, extent=ext, origin="upper", interpolation="bilinear")
    for f in facet_records:
        v = np.asarray(f["verts_3d"], dtype=float)
        n = np.asarray(f["normal"], dtype=float)
        if n[2] < 0:
            n = -n
        facing = float(n @ c) > 0.05          # only outline faces the camera can see
        p2 = np.column_stack((v @ r, v @ u))
        ax.plot(p2[:, 0], p2[:, 1], color=f["color"] if facing else (0.4, 0.4, 0.4),
                lw=1.6 if facing else 0.6, ls="-" if facing else ":", zorder=3)
        if labels and facing:
            cen = np.asarray(f["centroid"], dtype=float)
            ax.text(cen @ r, cen @ u, f"{f['name']}\n{f['pitch_label']}", ha="center", va="center",
                    fontsize=7, fontweight="bold", color=text_color_for_bg(f["color"]), zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=f["color"], edgecolor="white", alpha=0.9, lw=0.6))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#D0D7DE")
    ax.set_title(title, fontsize=9, fontweight="bold", color="#1B365D", pad=3)


# ==========================================
# EDGE EXTRACTION & CLASSIFICATION
# ==========================================
def collect_segments(facet_records):
    segs = []
    for f in facet_records:
        coords = list(f["poly"].exterior.coords)
        for k in range(len(coords) - 1):
            P = np.array(coords[k][:2], dtype=float)
            Q = np.array(coords[k + 1][:2], dtype=float)
            L = float(np.linalg.norm(Q - P))
            if L < MIN_SEG_M:
                continue
            segs.append({"facet_idx": f["idx"], "P": P, "Q": Q, "L": L, "u": (Q - P) / L})
    return segs


def overlap_interval(s, o):
    """Interval (t0, t1) in meters along s where o is collinear with and overlaps s."""
    if abs(float(np.dot(s["u"], o["u"]))) < COS_ANG:
        return None
    for pt in (o["P"], o["Q"]):
        rel = pt - s["P"]
        if abs(s["u"][0] * rel[1] - s["u"][1] * rel[0]) > COLLINEAR_TOL_M:
            return None
    ta = float(np.dot(o["P"] - s["P"], s["u"]))
    tb = float(np.dot(o["Q"] - s["P"], s["u"]))
    t0 = max(0.0, min(ta, tb))
    t1 = min(s["L"], max(ta, tb))
    return (t0, t1) if (t1 - t0) >= MIN_SEG_M else None


def uncovered(L, intervals):
    """Gaps in [0, L] not covered by the given intervals (gaps >= MIN_SEG_M)."""
    gaps, cur = [], 0.0
    for a, b in sorted(intervals):
        if a - cur >= MIN_SEG_M:
            gaps.append((cur, a))
        cur = max(cur, b)
    if L - cur >= MIN_SEG_M:
        gaps.append((cur, L))
    return gaps


def seg_len_3d(p1, p2):
    return float(np.linalg.norm(np.array(p2) - np.array(p1)))


def classify_shared(p1, p2, fa, fb, pts):
    """Ridge/Hip vs Valley using a detrended point-cloud cross-section across the seam."""
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) + 1e-9
    t_hat = np.array([dx / L, dy / L])
    n_hat = np.array([-dy / L, dx / L])

    pad = 1.2
    box = ((pts[:, 0] >= min(x1, x2) - pad) & (pts[:, 0] <= max(x1, x2) + pad) &
           (pts[:, 1] >= min(y1, y2) - pad) & (pts[:, 1] <= max(y1, y2) + pad))
    sub = pts[box]

    side_diff = None
    if len(sub) >= 30:
        rel_xy = sub[:, :2] - np.array([x1, y1])
        u = rel_xy @ t_hat
        w = rel_xy @ n_hat
        mid = (u >= 0.15 * L) & (u <= 0.85 * L)
        u_m, w_m, z_m = u[mid], w[mid], sub[mid, 2]
        dz_pts = z_m - (z1 + (u_m / L) * (z2 - z1))

        c_mask = np.abs(w_m) <= 0.20
        l_mask = (w_m >= 0.25) & (w_m <= 1.00)
        r_mask = (w_m <= -0.25) & (w_m >= -1.00)
        if c_mask.sum() >= 5 and l_mask.sum() >= 5 and r_mask.sum() >= 5:
            side_diff = 0.5 * (np.median(dz_pts[l_mask]) + np.median(dz_pts[r_mask])) - np.median(dz_pts[c_mask])

    if side_diff is None:
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        d1 = n_hat if fa["poly"].contains(Point(mx + 0.1 * n_hat[0], my + 0.1 * n_hat[1])) else -n_hat
        d2 = -d1
        n1, n2 = fa["normal"], fb["normal"]
        g1 = np.array([-n1[0] / max(n1[2], 1e-6), -n1[1] / max(n1[2], 1e-6)])
        g2 = np.array([-n2[0] / max(n2[2], 1e-6), -n2[1] / max(n2[2], 1e-6)])
        side_diff = float(np.dot(g1, d1) + np.dot(g2, d2))

    if side_diff <= 0:
        slope = math.degrees(math.atan2(abs(z2 - z1), max(L, 1e-6)))
        return "Ridge" if slope < RIDGE_FLAT_DEG else "Hip"
    return "Valley"


def classify_edges(facet_records, pts):
    """
    Break facet outlines into 3D edges and classify them.
    Shared seams (collinear + overlapping segments from different facets) are split at the
    overlap and classified Ridge/Hip/Valley. Non-overlapping remainders are Eave/Rake.
    """
    segs = collect_segments(facet_records)
    edges = []

    for i, s in enumerate(segs):
        fs = facet_records[s["facet_idx"]]
        shared = []
        for j, o in enumerate(segs):
            if j == i or o["facet_idx"] == s["facet_idx"]:
                continue
            iv = overlap_interval(s, o)
            if iv:
                shared.append((iv[0], iv[1], j))

        # Shared pieces: emitted once, by the lower-indexed segment
        for t0, t1, j in shared:
            if i > j:
                continue
            o = segs[j]
            fo = facet_records[o["facet_idx"]]
            a = s["P"] + s["u"] * t0
            b = s["P"] + s["u"] * t1
            p1 = (a[0], a[1], plane_z(a[0], a[1], fs["normal"], fs["centroid"]))
            p2 = (b[0], b[1], plane_z(b[0], b[1], fs["normal"], fs["centroid"]))
            q1 = (a[0], a[1], plane_z(a[0], a[1], fo["normal"], fo["centroid"]))
            q2 = (b[0], b[1], plane_z(b[0], b[1], fo["normal"], fo["centroid"]))
            etype = classify_shared(p1, p2, fs, fo, pts)
            avg_len = 0.5 * (seg_len_3d(p1, p2) + seg_len_3d(q1, q2))
            edges.append({"type": etype, "p1": p1, "p2": p2, "length_ft": avg_len * M_TO_FT})

        # Unshared remainders: outer edges
        for t0, t1 in uncovered(s["L"], [(a, b) for a, b, _ in shared]):
            a = s["P"] + s["u"] * t0
            b = s["P"] + s["u"] * t1
            p1 = (a[0], a[1], plane_z(a[0], a[1], fs["normal"], fs["centroid"]))
            p2 = (b[0], b[1], plane_z(b[0], b[1], fs["normal"], fs["centroid"]))
            run = math.hypot(b[0] - a[0], b[1] - a[1])
            slope = math.degrees(math.atan2(abs(p2[2] - p1[2]), max(run, 1e-6)))
            etype = "Eave" if slope < RIDGE_FLAT_DEG else "Rake"
            edges.append({"type": etype, "p1": p1, "p2": p2, "length_ft": seg_len_3d(p1, p2) * M_TO_FT})

    return edges


def write_edges_geojson(edges, crs, path):
    if crs is None:
        print("WARNING: no CRS - skipping edge GeoJSON.", file=sys.stderr)
        return
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    feats = []
    for e in edges:
        x1, y1 = tr.transform(e["p1"][0], e["p1"][1])
        x2, y2 = tr.transform(e["p2"][0], e["p2"][1])
        feats.append({
            "type": "Feature",
            "properties": {"structure": e.get("structure", ""), "type": e["type"],
                           "length_ft": round(e["length_ft"], 2)},
            "geometry": {"type": "LineString",
                         "coordinates": [[x1, y1, e["p1"][2]], [x2, y2, e["p2"][2]]]},
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)


def compute_non_overlapping_labels(facet_records, map_width, map_height):
    """
    Place facet labels at representative points, compact text on small facets,
    and gently separate any labels that are too close together.
    """
    min_dx = map_width * 0.095
    min_dy = map_height * 0.075

    labels = []
    for f in sorted(facet_records, key=lambda x: x["true_sqft"], reverse=True):
        pt = f["poly"].representative_point()
        x, y = pt.x, pt.y

        if f["true_sqft"] < 55:
            text = f"{f['name']}"
            fsize = 5.5
        elif f["true_sqft"] < 140:
            text = f"{f['name']}\n{f['pitch_label']}"
            fsize = 5.8
        else:
            text = f"{f['name']}\n{f['pitch_label']}\n{int(f['true_sqft'])} sf"
            fsize = 6.2

        for _ in range(12):
            moved = False
            for prev in labels:
                dx = x - prev["x"]
                dy = y - prev["y"]
                if abs(dx) < min_dx and abs(dy) < min_dy:
                    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                        dx, dy = 0.1, 0.1
                    step_x = np.sign(dx) * (min_dx - abs(dx)) * 0.6 if dx != 0 else min_dx * 0.3
                    step_y = np.sign(dy) * (min_dy - abs(dy)) * 0.6 if dy != 0 else min_dy * 0.3
                    x += step_x
                    y += step_y
                    moved = True
            if not moved:
                break

        labels.append({
            "x": x, "y": y,
            "orig_x": pt.x, "orig_y": pt.y,
            "text": text, "fontsize": fsize,
            "color": f["color"]
        })
    return labels


# ==========================================
# MAIN
# ==========================================
def iter_lines(g):
    if g is None or g.is_empty:
        return
    if g.geom_type == "LineString":
        yield g
    elif hasattr(g, "geoms"):
        for sg in g.geoms:
            yield from iter_lines(sg)


def iter_polys(g):
    if g is None or g.is_empty:
        return
    if g.geom_type == "Polygon":
        yield g
    elif hasattr(g, "geoms"):
        for sg in g.geoms:
            yield from iter_polys(sg)


def clip_segments(poly, p0, p1):
    """Clip many segments (arrays of start/end XY) to a polygon. Returns list of (N,2) arrays."""
    p0, p1 = np.asarray(p0), np.asarray(p1)
    if len(p0) == 0:
        return []
    lines = shapely.linestrings(np.stack([p0, p1], axis=1))
    out = []
    for g in shapely.intersection(lines, poly):
        for ls in iter_lines(g):
            out.append(np.array(ls.coords)[:, :2])
    return out


def facet_frame(f):
    """Unit downslope direction d and along-eave direction e (plan view)."""
    a, b = f["normal"][0], f["normal"][1]
    h = math.hypot(a, b)
    d = np.array([a / h, b / h]) if h > 0.02 else np.array([0.0, -1.0])  # ~flat: default N-S
    e = np.array([-d[1], d[0]])
    return d, e


def facet_extents(f, d, e):
    xy = np.array(f["poly"].exterior.coords)[:, :2]
    s, t = xy @ d, xy @ e
    return s.min(), s.max(), t.min(), t.max()


def draw_shingle_layout(ax, f, lay):
    d, e = facet_frame(f)
    poly = f["poly"]
    s_min, s_max, t_min, t_max = facet_extents(f, d, e)
    nz = max(abs(f["normal"][2]), 0.1)
    exp_m = lay["exposure_in"] * 0.0254
    step = exp_m * nz  # course spacing in plan view
    n_courses = max(1, int(math.ceil((s_max - s_min) / nz / exp_m)))

    ks = np.arange(1, n_courses)
    s_lines = s_max - ks * step
    p0 = s_lines[:, None] * d + (t_min - 1.0) * e
    p1 = s_lines[:, None] * d + (t_max + 1.0) * e
    ax.add_collection(LineCollection(clip_segments(poly, p0, p1), colors="black",
                                     linewidths=0.3, alpha=0.6, zorder=3))

    W = lay["shingle_width_in"] * 0.0254
    off = lay["stagger_in"] * 0.0254
    n_cols = int(math.ceil((t_max - t_min) / W)) + 2
    j0, j1 = [], []
    for k in range(n_courses):
        s_hi = s_max - k * step
        phase = (k * off) % W
        ts = t_min - W + phase + np.arange(n_cols + 1) * W
        j0.append(s_hi * d + ts[:, None] * e)
        j1.append((s_hi - step) * d + ts[:, None] * e)
    ax.add_collection(LineCollection(clip_segments(poly, np.vstack(j0), np.vstack(j1)), colors="black",
                                     linewidths=0.2, alpha=0.35, zorder=3))

    return {"Facet": f["name"], "Pitch": f["pitch_label"], "Courses": n_courses, "Squares": f["squares"]}


def draw_metal_layout(ax, f, lay, scenario_title, cutlist):
    d, e = facet_frame(f)
    poly = f["poly"]
    s_min, s_max, t_min, t_max = facet_extents(f, d, e)
    nz = max(abs(f["normal"][2]), 0.1)
    cov = lay["panel_width_in"] * 0.0254
    n_strips = max(1, int(math.ceil((t_max - t_min) / cov)))
    ts = t_min + np.arange(n_strips + 1) * cov

    p0 = (s_min - 1.0) * d + ts[:, None] * e
    p1 = (s_max + 1.0) * d + ts[:, None] * e
    ax.add_collection(LineCollection(clip_segments(poly, p0, p1), colors="black",
                                     linewidths=0.5, alpha=0.7, zorder=3))

    rib = lay.get("rib_spacing_in")
    if rib:
        rib_m = rib * 0.0254
        n_ribs = int(math.ceil((t_max - t_min) / rib_m)) + 1
        tr = t_min + np.arange(n_ribs + 1) * rib_m
        r0 = (s_min - 1.0) * d + tr[:, None] * e
        r1 = (s_max + 1.0) * d + tr[:, None] * e
        ax.add_collection(LineCollection(clip_segments(poly, r0, r1), colors="black",
                                         linewidths=0.2, alpha=0.3, zorder=3))

    lens = []
    for i in range(n_strips):
        strip = ShpPolygon([(s_min - 1.0) * d + ts[i] * e, (s_max + 1.0) * d + ts[i] * e,
                            (s_max + 1.0) * d + ts[i + 1] * e, (s_min - 1.0) * d + ts[i + 1] * e])
        for pg in iter_polys(strip.intersection(poly)):
            ax.add_patch(MplPolygon(np.array(pg.exterior.coords)[:, :2], closed=True,
                                    facecolor=f["color"], edgecolor="none",
                                    alpha=0.30 if i % 2 == 0 else 0.10, zorder=2))
        tc = t_min + (i + 0.5) * cov
        c0 = ((s_min - 1.0) * d + tc * e)[None, :]
        c1 = ((s_max + 1.0) * d + tc * e)[None, :]
        for pc in clip_segments(poly, c0, c1):
            plan_len = float(np.linalg.norm(np.diff(pc, axis=0), axis=1).sum())
            if plan_len < 0.15:
                continue
            lens.append(plan_len / nz * M_TO_FT)

    for n, L in enumerate(lens, start=1):
        cutlist.append({"Scenario": scenario_title, "Facet": f["name"], "Panel": n,
                        "Length (ft)": round(L, 2), "Length (in)": round(L * 12.0, 1)})

    return {"Facet": f["name"], "Panels": len(lens),
            "Longest (ft)": round(max(lens), 1) if lens else 0.0,
            "Total (LF)": round(sum(lens), 1)}


def install_layout_page(pdf, sc, facet_records, edges, roof_bounds, cutlist, structure=""):
    """Plan-view installation layout (course / panel direction, trim locations) for one scenario."""
    lay = sc["layout"]
    style = lay["style"]

    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor="#1B365D", edgecolor="none"))
    ax.text(0.07, 0.942, f"{sc['title'].upper()} INSTALLATION LAYOUT", color="white", fontsize=title_fs(f"{sc['title']} INSTALLATION LAYOUT", 46), fontweight="bold", va="center")
    sub = (f"Courses at {lay['exposure_in']} in exposure, {lay['stagger_in']} in stagger" if style == "shingle"
           else f"Panels run eave to ridge, {lay['panel_width_in']} in coverage")
    ax.text(0.07, 0.918, (f"{structure}  |  " if structure else "") + sub + "  |  plan view, north up", color="#D0DCE8", fontsize=8.5, va="center")

    ax_l = fig.add_axes([0.05, 0.47, 0.90, 0.42])
    ax_l.set_aspect("equal", adjustable="box")
    ax_l.axis("off")

    for f in facet_records:
        x, y = f["poly"].exterior.xy
        ax_l.add_patch(MplPolygon(np.column_stack((x, y)), closed=True, facecolor=f["color"],
                                  edgecolor="none", alpha=0.12, zorder=1))

    schedule = []
    for f in facet_records:
        if style == "shingle":
            schedule.append(draw_shingle_layout(ax_l, f, lay))
        else:
            schedule.append(draw_metal_layout(ax_l, f, lay, sc["title"], cutlist))

    arrow_len = 0.04 * max(roof_bounds[2] - roof_bounds[0], roof_bounds[3] - roof_bounds[1])
    for f in facet_records:
        d, e = facet_frame(f)
        pt = f["poly"].representative_point()
        c = np.array([pt.x, pt.y])
        ax_l.annotate("", xy=c + d * arrow_len / 2, xytext=c - d * arrow_len / 2,
                      arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0), zorder=6)
        lp = c + e * arrow_len * 0.9
        ax_l.text(lp[0], lp[1], f["name"], fontsize=5.5, fontweight="bold", ha="center", va="center", zorder=7,
                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

    types_present = []
    for ed in edges:
        ax_l.plot([ed["p1"][0], ed["p2"][0]], [ed["p1"][1], ed["p2"][1]], color=EDGE_COLORS[ed["type"]],
                  lw=2.0, solid_capstyle="round", zorder=5)
        if ed["type"] not in types_present:
            types_present.append(ed["type"])

    pad = 1.5
    ax_l.set_xlim(roof_bounds[0] - pad, roof_bounds[2] + pad)
    ax_l.set_ylim(roof_bounds[1] - pad, roof_bounds[3] + pad)

    handles = [Line2D([0], [0], color=EDGE_COLORS[t], lw=2.5, label=lay["edge_labels"][t])
               for t in ["Eave", "Rake", "Ridge", "Hip", "Valley"] if t in types_present]
    handles.append(Line2D([0], [0], color="black", lw=0.6,
                          label=lay.get("line_label", "Shingle courses" if style == "shingle" else "Panel seams")))
    ax_l.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                ncol=3, fontsize=7, frameon=True, facecolor="#F8FAFC")

    ax.text(0.05, 0.415, "INSTALLATION SEQUENCE", fontsize=10, fontweight="bold", color="#1B365D")
    steps_txt = "\n".join(textwrap.fill(f"{i}. {t}", width=58, subsequent_indent="    ")
                          for i, t in enumerate(lay["steps"], start=1))
    ax.text(0.05, 0.398, steps_txt, fontsize=7.8, color="#222222", va="top", linespacing=1.5)

    title = "COURSE SCHEDULE" if style == "shingle" else "PANEL SCHEDULE"
    ax.text(0.52, 0.415, title, fontsize=10, fontweight="bold", color="#1B365D")
    cols = list(schedule[0].keys())
    rows = [[str(r[c]) for c in cols] for r in schedule]
    if style == "shingle":
        total_row = ["TOTAL", "", "", f"{sum(r['Squares'] for r in schedule):.2f}"]
    else:
        total_row = ["TOTAL", str(sum(r["Panels"] for r in schedule)),
                     f"{max(r['Longest (ft)'] for r in schedule):.1f}",
                     f"{sum(r['Total (LF)'] for r in schedule):,.1f}"]
    rows.append(total_row)
    tbl_h = min(0.33, 0.025 * (len(rows) + 1))
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", colWidths=[0.40, 0.20, 0.20, 0.20],
                 bbox=[0.52, 0.40 - tbl_h, 0.43, tbl_h])
    t.auto_set_font_size(False)
    t.set_fontsize(8 if len(rows) <= 14 else 6.5)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == len(rows):
            cell.set_facecolor("#E6F4EA")
            cell.set_text_props(fontweight="bold")
        elif c == 0:
            col = facet_records[r - 1]["color"]
            cell.set_facecolor(col)
            cell.set_text_props(color=text_color_for_bg(col), fontweight="bold")
            nm = facet_records[r - 1]["name"]
            cell.set_fontsize(min(8 if len(rows) <= 14 else 6.5, 0.92 * 0.40 * (0.43 * 8.5 * 72) / (0.62 * max(len(nm), 1))))

    ax.text(0.05, 0.048, textwrap.fill("Schematic layout: shows course/panel direction and trim locations, not exact cut positions. "
                                       "Arrows point downslope. Follow manufacturer instructions and local code.", 125),
            fontsize=7.2, color="#666666", style="italic", va="bottom")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def crop_xy(pts, bounds, pad):
    m = ((pts[:, 0] >= bounds[0] - pad) & (pts[:, 0] <= bounds[2] + pad) &
         (pts[:, 1] >= bounds[1] - pad) & (pts[:, 1] <= bounds[3] + pad))
    return pts[m]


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
    ground_z = np.percentile(pts[:, 2], 5)

    cand = pts[pts[:, 2] - ground_z >= AUTO_MIN_HEIGHT_M]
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


def build_estimate(key, sc, q):
    """Price one scenario from measured quantities q. Returns a dict of rows and totals."""
    wa = 1.0 + sc["waste_area"]
    wl = 1.0 + sc["waste_linear"]
    bundles = sc.get("bundles_per_sq")
    order_sq = q["total_sq"] * wa
    n_bundles = None
    if bundles:
        n_bundles = math.ceil(order_sq * bundles)
        order_sq = n_bundles / bundles

    bases = {
        "order_sq": order_sq,
        "total_sq": q["total_sq"],
        "steep_sq": q["steep_sq"],
        "ridge_hip_lf": q["ridge_hip_lf"] * wl,
        "valley_lf": q["valley_lf"] * wl,
        "eave_lf": q["eave_lf"] * wl,
        "rake_lf": q["rake_lf"] * wl,
        "eave_rake_lf": (q["eave_lf"] + q["rake_lf"]) * wl,
        "eave_ridge_lf": (q["eave_lf"] + q["ridge_hip_lf"]) * wl,
    }

    rows = []
    for i, (label, basis, rate) in enumerate(sc["lines"]):
        qty = bases[basis]
        unit = "sq" if basis.endswith("_sq") else "LF"
        qty_txt = f"{qty:.2f} {unit}" if unit == "sq" else f"{qty:.1f} {unit}"
        if i == 0 and n_bundles:
            qty_txt = f"{n_bundles} bdl ({qty:.2f} sq)"
        rows.append([label, qty_txt, f"${rate:,.2f}/{unit}", qty * rate])

    for label, qty, unit, unit_cost in ALLOWANCES:
        if qty > 0:
            rows.append([f"{label} (allow.)", f"{qty:g} {unit}", f"${unit_cost:,.2f}/{unit}", qty * unit_cost])

    subtotal = sum(r[3] for r in rows)
    op = subtotal * sc["overhead_profit_pct"]
    total = subtotal + op

    table = [[r[0], r[1], r[2], f"${r[3]:,.2f}"] for r in rows]
    table.append(["Subtotal", "", "", f"${subtotal:,.2f}"])
    table.append([f"Overhead & Profit ({int(sc['overhead_profit_pct'] * 100)}%)", "", "", f"${op:,.2f}"])
    table.append(["ESTIMATED TOTAL", "", "", f"${total:,.2f}"])

    order_txt = f"{n_bundles} bdl / {order_sq:.2f} sq" if n_bundles else f"{order_sq:.2f} sq"
    return {"key": key, "title": sc["title"], "rows": rows, "table": table,
            "subtotal": subtotal, "op": op, "total": total, "order_txt": order_txt}


def group_structures(raw_facets):
    """Split facets into structures: [(name, [raw facets])], largest first.
    Faces with a "structure" property are grouped by it; the rest by distance (faces within
    STRUCTURE_GAP_M of each other, directly or through other faces, are one structure)."""
    if not SPLIT_STRUCTURES:
        return [("", raw_facets)]
    named, loose = {}, []
    for rf in raw_facets:
        key = rf.get("structure")
        if key not in (None, ""):
            named.setdefault(str(key), []).append(rf)
        else:
            loose.append(rf)
    # union-find over the faces without a structure property
    parent = list(range(len(loose)))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(len(loose)):
        for b in range(a + 1, len(loose)):
            if loose[a]["poly"].distance(loose[b]["poly"]) <= STRUCTURE_GAP_M:
                parent[root(a)] = root(b)
    clusters = {}
    for a, rf in enumerate(loose):
        clusters.setdefault(root(a), []).append(rf)
    groups = [(k, v) for k, v in named.items()] + [(None, v) for v in clusters.values()]
    groups.sort(key=lambda g: sum(rf["poly"].area for rf in g[1]), reverse=True)
    if len(groups) == 1 and groups[0][0] is None:
        return [("", groups[0][1])]
    out, auto_i = [], 0
    for key, facets in groups:
        if key is None:
            key = STRUCTURE_NAMES[auto_i] if auto_i < len(STRUCTURE_NAMES) else f"Structure {auto_i + 1}"
            auto_i += 1
        if FACET_SOURCE == "auto":   # auto-detected faces: number them within each structure
            facets = [dict(rf, name=f"F{k + 1}") for k, rf in enumerate(facets)]
        out.append((key, facets))
    return out


def analyze_structure(sname, raw_facets, pts, laz_crs):
    """Plane fits, QA, edges, quantities and estimates for one structure's facets."""
    roof_bounds = (
        min(f["poly"].bounds[0] for f in raw_facets),
        min(f["poly"].bounds[1] for f in raw_facets),
        max(f["poly"].bounds[2] for f in raw_facets),
        max(f["poly"].bounds[3] for f in raw_facets),
    )
    pts = crop_xy(pts, roof_bounds, POINT_PAD_M)
    ground_z = np.percentile(pts[:, 2], 5)

    # ---- 2. Facets: plane fit + QA ----
    n_total = len(raw_facets)
    facet_records = []
    all_roof_z = []

    for f_idx, rf in enumerate(raw_facets):
        poly = rf["poly"]
        name = rf["name"] or f"F{f_idx + 1}"
        inside = points_in_polygon(poly, pts)
        n_pts = len(inside)

        coords = np.array(poly.exterior.coords)
        if rf["has_z"] and coords.shape[1] >= 3 and np.ptp(coords[:, 2]) > 0.01:
            normal, centroid = fit_plane_svd(coords[:, :3])
            plane_src = "geojson"
        else:
            fit = ransac_plane(inside, seed=f_idx) if n_pts >= 10 else None
            if fit is not None:
                normal, centroid = fit
                plane_src = "ransac"
            else:
                normal, centroid = np.array([0.0, 0.0, 1.0]), np.array([poly.centroid.x, poly.centroid.y, ground_z])
                plane_src = "flat"

        if n_pts > 0:
            resid = (inside - centroid) @ normal
            ok = np.abs(resid) <= INLIER_M
            inlier_pct = 100.0 * ok.mean()
            rmse = float(np.sqrt(np.mean(resid[ok] ** 2))) if ok.any() else float("nan")
        else:
            inlier_pct, rmse = 0.0, float("nan")

        flags = []
        if plane_src == "flat":
            flags.append("no plane")
        if n_pts < QA_MIN_PTS:
            flags.append("few pts")
        if not np.isnan(rmse) and rmse > QA_MAX_RMSE_M:
            flags.append("rough")
        if n_pts >= QA_MIN_PTS and inlier_pct < QA_MIN_INLIER_PCT:
            flags.append("low fit")

        slope_rad = np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))
        slope_deg = np.degrees(slope_rad)
        pitch_raw = 12.0 * np.tan(slope_rad)
        pitch_snapped = int(round(pitch_raw))

        planar_sqft = poly.area * SQM_TO_SQFT
        true_sqft = (poly.area / max(np.cos(slope_rad), 0.1)) * SQM_TO_SQFT

        verts_3d = [(c[0], c[1], plane_z(c[0], c[1], normal, centroid)) for c in poly.exterior.coords]
        all_roof_z.extend([v[2] for v in verts_3d])

        facet_records.append({
            "idx": f_idx,
            "name": name,
            "color": facet_color(f_idx, n_total),
            "poly": poly,
            "normal": normal,
            "centroid": centroid,
            "verts_3d": verts_3d,
            "plane_src": plane_src,
            "pitch_raw": round(pitch_raw, 2),
            "pitch_snapped": pitch_snapped,
            "pitch_label": f"{pitch_snapped}/12",
            "slope_deg": round(slope_deg, 1),
            "planar_sqft": round(planar_sqft, 1),
            "true_sqft": round(true_sqft, 1),
            "squares": round(true_sqft / 100.0, 2),
            "n_pts": n_pts,
            "rmse_m": rmse,
            "inlier_pct": inlier_pct,
            "qa": ", ".join(flags) if flags else "OK",
        })

    flagged = [f["name"] for f in facet_records if f["qa"] != "OK"]
    if flagged:
        print(f"WARNING: {sname or 'Roof'}: {len(flagged)} facet(s) flagged for QA: {', '.join(flagged)}", file=sys.stderr)

    ortho_img, ortho_extent = load_cropped_ortho(ORTHO_PATH, roof_bounds, buffer_m=ORTHO_BUFFER_M)

    # ---- 3. Edges ----
    print(f"{sname or 'Roof'}: classifying edges...")
    edges = classify_edges(facet_records, pts)
    edge_df = pd.DataFrame(edges, columns=["type", "p1", "p2", "length_ft"])

    edge_summary = {}
    for etype in ["Ridge", "Valley", "Hip", "Eave", "Rake"]:
        sub = edge_df[edge_df["type"] == etype]
        edge_summary[etype] = {"count": len(sub), "length_ft": round(float(sub["length_ft"].sum()), 1)}

    edge_export = pd.DataFrame([{
        "type": e["type"], "length_ft": round(e["length_ft"], 2),
        "x1": e["p1"][0], "y1": e["p1"][1], "z1": e["p1"][2],
        "x2": e["p2"][0], "y2": e["p2"][1], "z2": e["p2"][2],
    } for e in edges])

    # ---- 4. Facet table + totals ----
    df_facets = pd.DataFrame([{
        "Facet": f["name"],
        "Pitch": f["pitch_label"],
        "Pitch (raw)": f["pitch_raw"],
        "Slope (°)": f["slope_deg"],
        "Planar (sf)": f["planar_sqft"],
        "True Area (sf)": f["true_sqft"],
        "Squares": f["squares"],
        "Points": f["n_pts"],
        "RMSE (m)": round(f["rmse_m"], 3) if not np.isnan(f["rmse_m"]) else np.nan,
        "Inliers (%)": round(f["inlier_pct"], 0),
        "Plane Source": f["plane_src"],
        "QA": f["qa"],
    } for f in facet_records])

    num_faces = len(facet_records)
    total_sqft = df_facets["True Area (sf)"].sum()
    total_squares = total_sqft / 100.0
    steep_squares = sum(f["squares"] for f in facet_records if f["pitch_snapped"] >= STEEP_PITCH)

    rel_max_height_ft = (max(all_roof_z) - ground_z) * M_TO_FT
    roof_rise_ft = (max(all_roof_z) - min(all_roof_z)) * M_TO_FT

    pitch_by_area = pd.DataFrame(facet_records).groupby("pitch_label")["true_sqft"].sum().sort_values(ascending=False)
    predominant_pitch = pitch_by_area.index[0] if not pitch_by_area.empty else "N/A"

    # ---- 5. Cost scenarios ----
    quantities = {
        "total_sq": total_squares,
        "steep_sq": steep_squares,
        "ridge_hip_lf": edge_summary["Ridge"]["length_ft"] + edge_summary["Hip"]["length_ft"],
        "valley_lf": edge_summary["Valley"]["length_ft"],
        "eave_lf": edge_summary["Eave"]["length_ft"],
        "rake_lf": edge_summary["Rake"]["length_ft"],
    }
    ridge_hip_lf = quantities["ridge_hip_lf"]
    eave_rake_lf = quantities["eave_lf"] + quantities["rake_lf"]
    estimates = [build_estimate(k, SCENARIOS[k], quantities) for k in ACTIVE_SCENARIOS]

    est_records = []
    for e in estimates:
        for label, qty_txt, rate_txt, line_total in e["rows"]:
            est_records.append({"Scenario": e["title"], "Line Item": label, "Quantity": qty_txt,
                                "Unit Rate": rate_txt, "Line Total": round(line_total, 2)})
        est_records.append({"Scenario": e["title"], "Line Item": "Subtotal", "Line Total": round(e["subtotal"], 2)})
        est_records.append({"Scenario": e["title"], "Line Item": "Overhead & Profit", "Line Total": round(e["op"], 2)})
        est_records.append({"Scenario": e["title"], "Line Item": "ESTIMATED TOTAL", "Line Total": round(e["total"], 2)})

    return dict(
        sname=sname, roof_bounds=roof_bounds, facet_records=facet_records, flagged=flagged,
        ortho_img=ortho_img, ortho_extent=ortho_extent, edges=edges, edge_summary=edge_summary,
        edge_export=edge_export, df_facets=df_facets, num_faces=num_faces, total_sqft=total_sqft,
        total_squares=total_squares, steep_squares=steep_squares, rel_max_height_ft=rel_max_height_ft,
        roof_rise_ft=roof_rise_ft, predominant_pitch=predominant_pitch, ridge_hip_lf=ridge_hip_lf,
        eave_rake_lf=eave_rake_lf, estimates=estimates, est_records=est_records,
    )


def structure_page_count(S):
    return 3 + (1 if MODEL_PAGE else 0) + 2 * len(S["estimates"])


def structure_pages(pdf, S, page0, photo_note, other_polys, laz_crs, cutlist):
    """The full report for one structure (summary, imagery & edges, facets, 3D model, and an
    estimate + install layout per scenario), starting at PDF page `page0`."""
    sname = S["sname"]
    report_title = f"{PROJECT_NAME} — {sname}" if sname else PROJECT_NAME
    sfx = f" — {sname}" if sname else ""
    roof_bounds, facet_records, flagged = S["roof_bounds"], S["facet_records"], S["flagged"]
    ortho_img, ortho_extent, edges = S["ortho_img"], S["ortho_extent"], S["edges"]
    edge_summary, df_facets, num_faces = S["edge_summary"], S["df_facets"], S["num_faces"]
    total_sqft, total_squares, steep_squares = S["total_sqft"], S["total_squares"], S["steep_squares"]
    rel_max_height_ft, roof_rise_ft = S["rel_max_height_ft"], S["roof_rise_ft"]
    predominant_pitch, estimates = S["predominant_pitch"], S["estimates"]
    ridge_hip_lf, eave_rake_lf = S["ridge_hip_lf"], S["eave_rake_lf"]

    # PAGE 1: header, KPIs, site map, costs
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor="#1B365D", edgecolor="none"))
    ax.text(0.07, 0.942, report_title.upper(), color="white", fontsize=title_fs(report_title, 30), fontweight="bold", va="center")
    ax.text(0.07, 0.918, f"Generated: {date.today().strftime('%B %d, %Y')}  |  Source: WebODM Point Cloud & Roof Planes", color="#D0DCE8", fontsize=8.5, va="center")
    hdr_step = min(0.019, 0.045 / max(len(estimates), 1))
    for i, e in enumerate(estimates):
        y_hdr = 0.9565 - i * hdr_step
        ax.text(0.93, y_hdr, f"{e['title']}:  ${e['total']:,.0f}", color="#7FE5A3", fontsize=10.5 if len(estimates) <= 2 else 8.5, fontweight="bold", ha="right", va="center")

    kpis = [
        ("TOTAL TRUE AREA", f"{total_sqft:,.0f} sq ft", f"{total_squares:.2f} Squares"),
        ("STEEP AREA", f"{steep_squares:.2f} sq", f"Pitch >= {STEEP_PITCH}/12"),
        ("ROOF FACES", f"{num_faces} Facets", f"Main Pitch: {predominant_pitch}"),
        ("MAX REL. HEIGHT", f"{rel_max_height_ft:.1f} ft", f"Roof Rise: {roof_rise_ft:.1f} ft")
    ]
    for i, (title, val, sub) in enumerate(kpis):
        x0 = 0.05 + i * 0.23
        ax.add_patch(FancyBboxPatch((x0, 0.805), 0.21, 0.08, boxstyle="round,pad=0.008", facecolor="#F4F6F9", edgecolor="#D0D7DE"))
        ax.text(x0 + 0.012, 0.868, title, fontsize=7.5, color="#555555", fontweight="bold")
        ax.text(x0 + 0.012, 0.838, val, fontsize=12.5, color="#1B365D", fontweight="bold")
        ax.text(x0 + 0.012, 0.815, sub, fontsize=7.5, color="#666666")

    ax_map = fig.add_axes([0.05, 0.455, 0.90, 0.315])
    ax_map.set_xlim(roof_bounds[0] - SITE_MAP_BUFFER_M, roof_bounds[2] + SITE_MAP_BUFFER_M)
    ax_map.set_ylim(roof_bounds[1] - SITE_MAP_BUFFER_M, roof_bounds[3] + SITE_MAP_BUFFER_M)
    ax_map.set_aspect("equal", adjustable="box")

    map_bounds = (roof_bounds[0] - SITE_MAP_BUFFER_M, roof_bounds[1] - SITE_MAP_BUFFER_M,
                  roof_bounds[2] + SITE_MAP_BUFFER_M, roof_bounds[3] + SITE_MAP_BUFFER_M)
    background = "STREET MAP"
    if laz_crs is not None:
        crs_epsg = laz_crs.to_epsg() if hasattr(laz_crs, "to_epsg") else None
        crs_for_cx = f"EPSG:{crs_epsg}" if crs_epsg else laz_crs.to_wkt()
        aerial_img, aerial_ext = load_aerial(map_bounds, laz_crs)
        if aerial_img is not None and not isinstance(aerial_img, str):
            ax_map.imshow(aerial_img, extent=aerial_ext, origin="upper", zorder=0)
            background = AERIAL_LABEL.upper()
        elif isinstance(aerial_img, str):   # tile URL
            try:
                cx.add_basemap(ax_map, crs=crs_for_cx, source=AERIAL_SOURCE, reset_extent=False,
                               attribution=AERIAL_CREDIT or False, attribution_size=5.5, zorder=0)
                background = AERIAL_LABEL.upper()
            except Exception as e:
                print(f"WARNING: aerial tiles failed to load ({e}) - using the street map instead.", file=sys.stderr)
        if background == "STREET MAP":
            try:
                cx.add_basemap(
                    ax_map,
                    crs=crs_for_cx,
                    source=cx.providers.USGS.USTopo,
                    zoom=BASEMAP_ZOOM,
                    reset_extent=False,
                    attribution_size=5.5,
                    zorder=0
                )
            except Exception as e:
                print(f"WARNING: basemap failed to load: {e}", file=sys.stderr)
        elif AERIAL_CREDIT and not isinstance(aerial_img, str):
            ax_map.text(0.005, 0.005, AERIAL_CREDIT, transform=ax_map.transAxes, fontsize=5.5,
                        color="black", backgroundcolor=(1, 1, 1, 0.7), va="bottom", ha="left", zorder=5)

    ortho_wide, ortho_wide_ext = load_cropped_ortho(ORTHO_PATH, roof_bounds, buffer_m=20.0)
    if ortho_wide is not None:
        ax_map.imshow(ortho_wide, extent=ortho_wide_ext, origin="upper", zorder=1)

    for f in facet_records:
        x, y = f["poly"].exterior.xy
        ax_map.add_patch(MplPolygon(
            np.column_stack((x, y)), closed=True,
            facecolor=f["color"], edgecolor="white", alpha=0.25, lw=0.8, zorder=2
        ))
    for poly in other_polys:          # the site's other structures, for context
        x, y = poly.exterior.xy
        ax_map.plot(x, y, color="white", lw=0.9, ls="--", alpha=0.9, zorder=2)

    ax_map.set_title(f"SITE CONTEXT MAP ({background} + DRONE ORTHOPHOTO)", fontsize=9.5, fontweight="bold", color="#1B365D", pad=4)
    ax_map.set_xticks([])
    ax_map.set_yticks([])

    def style_header_row(tbl, ncols_left=None):
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor("#1B365D")
                cell.set_text_props(color="white", fontweight="bold")

    ax.text(0.05, 0.425, "SCENARIO COMPARISON", fontsize=10, fontweight="bold", color="#1B365D")
    cmp_bottom = 0.415 - 0.03 * (len(estimates) + 1)
    cmp_rows = [[e["title"], e["order_txt"], f"${e['subtotal']:,.0f}", f"${e['op']:,.0f}",
                 f"${e['total']:,.0f}", f"${e['total'] / total_sqft:,.2f}"] for e in estimates]
    t_cmp = ax.table(
        cellText=cmp_rows,
        colLabels=["Scenario", "Material Order", "Subtotal", "O&P", "Total", "$ / sq ft"],
        cellLoc="center",
        colWidths=[0.34, 0.22, 0.12, 0.10, 0.12, 0.10],
        bbox=[0.05, cmp_bottom, 0.90, 0.03 * (len(estimates) + 1)]
    )
    t_cmp.auto_set_font_size(False)
    t_cmp.set_fontsize(8.6)
    style_header_row(t_cmp)
    lowest = min(range(len(estimates)), key=lambda i: estimates[i]["total"])
    for (r, c), cell in t_cmp.get_celld().items():
        if r == lowest + 1 and c == 4:
            cell.set_facecolor("#E6F4EA")
            cell.set_text_props(fontweight="bold", color="#137333")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left", fontweight="bold")

    ax.text(0.05, cmp_bottom - 0.03, "KEY QUANTITIES", fontsize=10, fontweight="bold", color="#1B365D")
    t_qty = ax.table(
        cellText=[[f"{edge_summary['Ridge']['length_ft']:,.0f} LF", f"{edge_summary['Hip']['length_ft']:,.0f} LF",
                   f"{edge_summary['Valley']['length_ft']:,.0f} LF", f"{edge_summary['Eave']['length_ft']:,.0f} LF",
                   f"{edge_summary['Rake']['length_ft']:,.0f} LF", f"{steep_squares:.2f} sq"]],
        colLabels=["Ridge", "Hip", "Valley", "Eave", "Rake", f"Steep (>={STEEP_PITCH}/12)"],
        cellLoc="center",
        bbox=[0.05, cmp_bottom - 0.115, 0.90, 0.07]
    )
    t_qty.auto_set_font_size(False)
    t_qty.set_fontsize(8.6)
    style_header_row(t_qty)

    first_est_page = page0 + (4 if MODEL_PAGE else 3)
    last_page = first_est_page - 1 + 2 * len(estimates)
    model_note = f" 3D model: page {page0 + 3}." if MODEL_PAGE else ""
    model_note += photo_note
    ax.text(0.05, cmp_bottom - 0.145, f"Per scenario: itemized estimate + installation layout, pages {first_est_page}-{last_page}.{model_note}", fontsize=8.5, color="#333333")
    if flagged:
        ax.text(0.05, cmp_bottom - 0.170, f"QA: {len(flagged)} facet(s) flagged - see page {page0 + 2}.", fontsize=8.5, color="#B3261E", fontweight="bold")

    ax.text(0.05, 0.052, textwrap.fill(DISCLAIMER, 125), fontsize=7.2, color="#666666", style="italic", va="bottom")
    ax.text(0.05, 0.030, "Prices and allowance lines are placeholders; step flashing is not auto-detected. Edit SCENARIOS / ALLOWANCES in the config block.", fontsize=7.2, color="#666666", style="italic")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)

    # PAGE 2: plain ortho, edge map, linear measurements
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Roof Imagery & Edge Classification" + sfx, fontsize=14, fontweight="bold", color="#1B365D", y=0.965)

    ax_plain = fig.add_axes([0.05, 0.53, 0.90, 0.38])
    if ortho_img is not None:
        ax_plain.imshow(ortho_img, extent=ortho_extent, origin="upper")
        ax_plain.set_xlim(ortho_extent[0], ortho_extent[1])
        ax_plain.set_ylim(ortho_extent[2], ortho_extent[3])
    else:
        ax_plain.text(0.5, 0.5, "Orthophoto not found", ha="center", va="center", fontsize=11, color="#666666")
    ax_plain.set_aspect("equal", adjustable="box")
    ax_plain.set_title("High-Resolution Drone Orthophoto (Unmarked)", fontsize=10.5, fontweight="bold", color="#1B365D")
    ax_plain.axis("off")

    ax2d = fig.add_axes([0.05, 0.11, 0.55, 0.36])
    if ortho_img is not None:
        ax2d.imshow(ortho_img, extent=ortho_extent, origin="upper", zorder=0)
        poly_alpha = 0.22
        map_w = ortho_extent[1] - ortho_extent[0]
        map_h = ortho_extent[3] - ortho_extent[2]
    else:
        poly_alpha = 0.45
        map_w = max(roof_bounds[2] - roof_bounds[0], 1.0)
        map_h = max(roof_bounds[3] - roof_bounds[1], 1.0)

    for f in facet_records:
        x, y = f["poly"].exterior.xy
        ax2d.add_patch(MplPolygon(
            np.column_stack((x, y)), closed=True,
            facecolor=f["color"], edgecolor="white", alpha=poly_alpha, lw=0.7, zorder=1
        ))

    plotted_labels = set()
    for e in edges:
        lbl = e["type"] if e["type"] not in plotted_labels else None
        plotted_labels.add(e["type"])
        ax2d.plot([e["p1"][0], e["p2"][0]], [e["p1"][1], e["p2"][1]], color="black", lw=3.2, alpha=0.65, zorder=2)
        ax2d.plot([e["p1"][0], e["p2"][0]], [e["p1"][1], e["p2"][1]], color=EDGE_COLORS[e["type"]], lw=1.8, label=lbl, zorder=3)

    for ls in compute_non_overlapping_labels(facet_records, map_w, map_h):
        if np.hypot(ls["x"] - ls["orig_x"], ls["y"] - ls["orig_y"]) > map_w * 0.02:
            ax2d.plot([ls["orig_x"], ls["x"]], [ls["orig_y"], ls["y"]], color="white", lw=1.1, alpha=0.85, zorder=4)
            ax2d.plot([ls["orig_x"], ls["x"]], [ls["orig_y"], ls["y"]], color="black", lw=0.5, alpha=0.85, zorder=4)
        ax2d.text(
            ls["x"], ls["y"], ls["text"],
            ha="center", va="center", fontsize=ls["fontsize"], fontweight="bold",
            color=text_color_for_bg(ls["color"]), zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=ls["color"], edgecolor="white", alpha=0.92, lw=0.7)
        )

    if ortho_extent is not None:
        ax2d.set_xlim(ortho_extent[0], ortho_extent[1])
        ax2d.set_ylim(ortho_extent[2], ortho_extent[3])
    else:
        ax2d.autoscale()
    ax2d.set_aspect("equal", adjustable="box")
    ax2d.set_title("Edge & Facet Classification Map", fontsize=10, fontweight="bold", color="#1B365D")
    if plotted_labels:
        ax2d.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.03),
            ncol=max(1, min(len(plotted_labels), 5)), fontsize=7.5, frameon=True, facecolor="#F8FAFC"
        )
    ax2d.axis("off")

    ax_lin = fig.add_axes([0.62, 0.11, 0.33, 0.36])
    ax_lin.axis("off")
    ax_lin.text(0.5, 0.96, "LINEAR MEASUREMENTS", ha="center", va="top", fontsize=10, fontweight="bold", color="#1B365D")

    edge_tbl_rows = [[et, str(edge_summary[et]["count"]), f"{edge_summary[et]['length_ft']:,.1f} LF"] for et in ["Ridge", "Valley", "Hip", "Eave", "Rake"]]
    t_lin = ax_lin.table(
        cellText=edge_tbl_rows,
        colLabels=["Edge Type", "Count", "3D Length"],
        cellLoc="center",
        bbox=[0.0, 0.25, 1.0, 0.62]
    )
    t_lin.auto_set_font_size(False)
    t_lin.set_fontsize(8.8)
    for (r, c), cell in t_lin.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            if c == 0:
                cell.set_facecolor(EDGE_COLORS[edge_tbl_rows[r - 1][0]])
                cell.set_text_props(color="black", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F4F6F9")

    ax_lin.text(
        0.5, 0.16,
        f"Total Perimeter: {eave_rake_lf:,.1f} LF\nRidge + Hip: {ridge_hip_lf:,.1f} LF",
        ha="center", va="top", fontsize=8.5, fontweight="bold", color="#333333",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6F9", edgecolor="#D0D7DE")
    )

    pdf.savefig(fig, dpi=200)
    plt.close(fig)

    # PAGE 3: facet schedule + 3D model
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Facet Schedule & 3D Roof Visualization" + sfx, fontsize=14, fontweight="bold", color="#1B365D", y=0.965)

    ax_ftbl = fig.add_axes([0.05, 0.49, 0.90, 0.42])
    ax_ftbl.axis("off")
    qa_note = f"{len(flagged)} FLAGGED" if flagged else "ALL PASS QA"
    ax_ftbl.text(
        0.0, 1.01,
        f"ALL ROOF FACETS ({num_faces} TOTAL, {qa_note}) — COLORS MATCH EDGE MAP & 3D MODEL",
        fontsize=9.0, fontweight="bold", color="#1B365D"
    )

    show_cols = ["Facet", "Pitch", "Slope (°)", "Planar (sf)", "True Area (sf)", "Squares", "Points", "RMSE (m)", "QA"]
    df_show = df_facets[show_cols].copy()
    df_show["RMSE (m)"] = df_show["RMSE (m)"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")

    tbl_h = min(0.96, max(0.28, (num_faces + 1) * 0.07))
    t_fac = ax_ftbl.table(
        cellText=df_show.values,
        colLabels=["Facet", "Pitch", "Slope (°)", "Planar sf", "True sf", "Squares", "Points", "RMSE (m)", "QA"],
        cellLoc="center",
        colWidths=FACET_COL_WIDTHS,
        bbox=[0.0, 0.98 - tbl_h, 1.0, tbl_h]
    )
    t_fac.auto_set_font_size(False)
    t_fac.set_fontsize(7.8)
    for (r, c), cell in t_fac.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            rec = facet_records[r - 1]
            if c == 0:
                cell.set_facecolor(rec["color"])
                cell.set_text_props(color=text_color_for_bg(rec["color"]), fontweight="bold")
            elif c == len(show_cols) - 1 and rec["qa"] != "OK":
                cell.set_facecolor("#FDE2E1")
                cell.set_text_props(color="#B3261E", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F4F6F9")

    axes_w_pt = 0.90 * 8.5 * 72  # facet table axes width in points
    for (r, c), cell in t_fac.get_celld().items():
        if r > 0 and c in (0, len(show_cols) - 1):
            txt = facet_records[r - 1]["name"] if c == 0 else facet_records[r - 1]["qa"]
            cell.set_fontsize(min(7.8, 0.92 * FACET_COL_WIDTHS[c] * axes_w_pt / (0.62 * max(len(txt), 1))))

    ax3d = fig.add_axes([0.05, 0.04, 0.90, 0.42], projection="3d")
    xs, ys, zs = [], [], []
    for f in facet_records:
        verts = f["verts_3d"]
        xs.extend([v[0] for v in verts])
        ys.extend([v[1] for v in verts])
        zs.extend([v[2] for v in verts])
        poly3d = Poly3DCollection([verts], alpha=0.88, edgecolor="black", linewidths=0.8)
        poly3d.set_facecolor(f["color"])
        ax3d.add_collection3d(poly3d)

    xr = max(max(xs) - min(xs), 1.0)
    yr = max(max(ys) - min(ys), 1.0)
    zr = max(max(zs) - min(zs), 1.0)
    ax3d.set_xlim(min(xs), max(xs))
    ax3d.set_ylim(min(ys), max(ys))
    ax3d.set_zlim(min(zs) - 1, max(zs) + 1)
    ax3d.set_box_aspect((xr, yr, zr * 1.5))
    ax3d.view_init(elev=32, azim=-45)
    ax3d.set_title("3D Roof Facet Model (Color-Matched to Facet Schedule)", fontsize=10.5, fontweight="bold", color="#1B365D")
    ax3d.set_xticklabels([])
    ax3d.set_yticklabels([])
    ax3d.set_zlabel("Elevation (m)", fontsize=8)

    pdf.savefig(fig, dpi=200)
    plt.close(fig)

    # PAGE 4 (optional): true-color 3D model from the drone point cloud
    if MODEL_PAGE:
        print(f"{sname or 'Roof'}: rendering 3D model page...")
        m_xyz, m_rgb = read_colored_points(roof_bounds, MODEL_PAD_M)
        cloud_xyz = m_xyz                              # ground reference for tree removal
        model_src = f"True-color point cloud ({len(m_xyz):,} points)"
        mesh_xyz, mesh_rgb = (load_textured_mesh(MESH_PATH, roof_bounds, MODEL_PAD_M, ref_xyz=m_xyz)
                              if USE_TEXTURED_MESH else (None, None))
        if mesh_xyz is not None:
            m_xyz, m_rgb = mesh_xyz, mesh_rgb
            model_src = "WebODM textured 3D model"
        if len(m_xyz) == 0:
            print("WARNING: no points for the 3D model page - skipping its images.", file=sys.stderr)
        if len(m_xyz) > MODEL_MAX_PTS:
            keep = np.random.default_rng(0).choice(len(m_xyz), MODEL_MAX_PTS, replace=False)
            m_xyz = m_xyz[keep]
            m_rgb = m_rgb[keep] if m_rgb is not None else None
        if REMOVE_TREES and len(m_xyz):
            if m_rgb is None:
                print("NOTE: the point cloud has no color, so trees can't be found - not removed.")
            else:
                m_xyz, m_rgb, n_trees = remove_trees(m_xyz, m_rgb, facet_records, cloud_xyz)
                print(f"Tree removal: {n_trees:,} of {len(m_xyz):,} samples flattened/recolored.")
                if n_trees:
                    model_src += ", trees removed"
        if len(m_xyz) and m_rgb is None:   # no color in the cloud: shade by height instead
            zz = m_xyz[:, 2]
            m_rgb = plt.get_cmap("terrain")(np.clip((zz - zz.min()) / max(np.ptp(zz), 0.1), 0, 1) * 0.85)[:, :3]

        fig = plt.figure(figsize=(8.5, 11))
        fig.suptitle("3D Model — Drone Survey" + sfx, fontsize=14, fontweight="bold", color="#1B365D", y=0.965)
        fig.text(0.5, 0.935, f"{model_src}. Outlines are the measured roof "
                 f"facets, labeled with name and pitch; dotted = facing away from the camera.",
                 ha="center", fontsize=8, color="#555555")
        if len(m_xyz):
            draw_model_view(fig.add_axes([0.05, 0.50, 0.90, 0.42]), m_xyz, m_rgb, facet_records,
                            225, MODEL_ELEV_DEG, "VIEW FROM SOUTHWEST")
            small = [(0, "FROM NORTH"), (90, "FROM EAST"), (180, "FROM SOUTH"), (270, "FROM WEST")]
            for k, (az, name) in enumerate(small):
                ax_v = fig.add_axes([0.05 + (k % 2) * 0.46, 0.255 - (k // 2) * 0.235, 0.44, 0.215])
                draw_model_view(ax_v, m_xyz, m_rgb, facet_records, az, MODEL_ELEV_DEG, name, labels=False)
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

    # PAGES 4+ (5+ with the 3D model page): itemized estimate per scenario
    for e in estimates:
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor="#1B365D", edgecolor="none"))
        ax.text(0.07, 0.942, f"{e['title'].upper()} ESTIMATE", color="white", fontsize=title_fs(f"{e['title']} ESTIMATE", 38), fontweight="bold", va="center")
        ax.text(0.07, 0.918, f"{report_title}  |  {total_sqft:,.0f} sq ft true area  |  {total_squares:.2f} squares", color="#D0DCE8", fontsize=8.5, va="center")
        ax.text(0.93, 0.933, f"${e['total']:,.0f}", color="#7FE5A3", fontsize=16, fontweight="bold", ha="right", va="center")
        ax.text(0.93, 0.913, "ESTIMATED TOTAL", color="#D0DCE8", fontsize=7.5, ha="right", va="center")

        n_rows = len(e["table"])
        tbl_h = min(0.76, 0.045 * (n_rows + 1))
        t_est = ax.table(
            cellText=e["table"],
            colLabels=["Line Item", "Quantity", "Unit Rate", "Line Total"],
            cellLoc="center",
            colWidths=[0.46, 0.22, 0.16, 0.16],
            bbox=[0.05, 0.88 - tbl_h, 0.90, tbl_h]
        )
        t_est.auto_set_font_size(False)
        t_est.set_fontsize(9)
        for (r, c), cell in t_est.get_celld().items():
            if r == 0:
                cell.set_facecolor("#1B365D")
                cell.set_text_props(color="white", fontweight="bold")
            elif r == n_rows:
                cell.set_facecolor("#E6F4EA")
                cell.set_text_props(fontweight="bold", color="#137333")
            elif r >= n_rows - 2:
                cell.set_facecolor("#F4F6F9")
                cell.set_text_props(fontweight="bold")
            if c == 0 and r > 0:
                cell.set_text_props(ha="left")

        ax.text(0.05, 0.052, textwrap.fill(DISCLAIMER, 125), fontsize=7.2, color="#666666", style="italic", va="bottom")
        ax.text(0.05, 0.030, "Prices and allowance lines are placeholders; replace with supplier / subcontractor quotes.", fontsize=7.2, color="#666666", style="italic")
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        install_layout_page(pdf, SCENARIOS[e["key"]], facet_records, edges, roof_bounds, cutlist, structure=sname)


STRUCTURE_COLORS = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4", "#F032E6", "#BFEF45"]


def site_summary_page(pdf, structs, page_starts, photo_note):
    """Page 1 when the site has several structures: map, per-structure totals, page index."""
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor="#1B365D", edgecolor="none"))
    ax.text(0.07, 0.942, PROJECT_NAME.upper(), color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.07, 0.918, f"Site summary: {len(structs)} structures  |  Generated: {date.today().strftime('%B %d, %Y')}",
            color="#D0DCE8", fontsize=8.5, va="center")

    tot_sf = sum(S["total_sqft"] for S in structs)
    kpis = [("STRUCTURES", f"{len(structs)}", "Full report for each"),
            ("TOTAL TRUE AREA", f"{tot_sf:,.0f} sq ft", f"{tot_sf / 100:.2f} Squares"),
            ("ROOF FACES", f"{sum(S['num_faces'] for S in structs)} Facets", "All structures"),
            ("STEEP AREA", f"{sum(S['steep_squares'] for S in structs):.2f} sq", f"Pitch >= {STEEP_PITCH}/12")]
    for i, (title, val, sub) in enumerate(kpis):
        x0 = 0.05 + i * 0.23
        ax.add_patch(FancyBboxPatch((x0, 0.805), 0.21, 0.08, boxstyle="round,pad=0.008", facecolor="#F4F6F9", edgecolor="#D0D7DE"))
        ax.text(x0 + 0.012, 0.868, title, fontsize=7.5, color="#555555", fontweight="bold")
        ax.text(x0 + 0.012, 0.838, val, fontsize=12.5, color="#1B365D", fontweight="bold")
        ax.text(x0 + 0.012, 0.815, sub, fontsize=7.5, color="#666666")

    # site map: orthophoto with each structure outlined and numbered
    b = (min(S["roof_bounds"][0] for S in structs), min(S["roof_bounds"][1] for S in structs),
         max(S["roof_bounds"][2] for S in structs), max(S["roof_bounds"][3] for S in structs))
    ax_map = fig.add_axes([0.05, 0.43, 0.90, 0.35])
    img, ext = load_cropped_ortho(ORTHO_PATH, b, buffer_m=8.0)
    if img is not None:
        ax_map.imshow(img, extent=ext, origin="upper", zorder=0)
    for k, S in enumerate(structs):
        col = STRUCTURE_COLORS[k % len(STRUCTURE_COLORS)]
        for f in S["facet_records"]:
            x, y = f["poly"].exterior.xy
            ax_map.add_patch(MplPolygon(np.column_stack((x, y)), closed=True, facecolor=col,
                                        edgecolor="white", alpha=0.35, lw=0.8, zorder=1))
        pt = shapely.union_all([f["poly"] for f in S["facet_records"]]).representative_point()
        ax_map.text(pt.x, pt.y, f"{k + 1}. {S['sname']}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color="white", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=col, edgecolor="white", lw=0.8))
    pad = 6.0
    ax_map.set_xlim(b[0] - pad, b[2] + pad)
    ax_map.set_ylim(b[1] - pad, b[3] + pad)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_title("SITE MAP — STRUCTURES", fontsize=9.5, fontweight="bold", color="#1B365D", pad=4)

    # per-structure table with a total row
    est_keys = [e["key"] for e in structs[0]["estimates"]]
    cols = ["Structure", "Pages", "Facets", "True sf", "Squares", "Main pitch"] + \
           [textwrap.fill(SCENARIOS[k]["title"], 13) for k in est_keys]
    rows = []
    for k, S in enumerate(structs):
        p0 = page_starts[k]
        rows.append([f"{k + 1}. {S['sname']}", f"{p0}-{p0 + structure_page_count(S) - 1}", str(S["num_faces"]),
                     f"{S['total_sqft']:,.0f}", f"{S['total_squares']:.2f}", S["predominant_pitch"]] +
                    [f"${e['total']:,.0f}" for e in S["estimates"]])
    rows.append(["ALL STRUCTURES", "", str(sum(S["num_faces"] for S in structs)), f"{tot_sf:,.0f}",
                 f"{tot_sf / 100:.2f}", ""] +
                [f"${sum(S['estimates'][i]['total'] for S in structs):,.0f}" for i in range(len(est_keys))])
    ax.text(0.05, 0.40, "STRUCTURES & ESTIMATED TOTALS", fontsize=10, fontweight="bold", color="#1B365D")
    n_sc = len(est_keys)
    widths = [0.20, 0.08, 0.07, 0.09, 0.09, 0.09] + [0.38 / max(n_sc, 1)] * n_sc
    widths = [w / sum(widths) for w in widths]
    tbl_h = min(0.30, 0.032 * (len(rows) + 2.2))
    t = ax.table(cellText=rows, colLabels=cols, cellLoc="center", colWidths=widths,
                 bbox=[0.05, 0.39 - tbl_h, 0.90, tbl_h])
    t.auto_set_font_size(False)
    t.set_fontsize(8 if len(rows) <= 8 else 6.5)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold", fontsize=6.5)
        elif r == len(rows):
            cell.set_facecolor("#E6F4EA")
            cell.set_text_props(fontweight="bold", color="#137333")
        elif c == 0:
            col = STRUCTURE_COLORS[(r - 1) % len(STRUCTURE_COLORS)]
            cell.set_facecolor(col)
            cell.set_text_props(color="white", fontweight="bold", ha="left")
    y = 0.39 - tbl_h - 0.03
    notes = ["Each structure has its own full report (summary, imagery & edges, facet schedule"
             + (", 3D model" if MODEL_PAGE else "") + ", and an estimate + installation layout per scenario)."]
    if any(S["flagged"] for S in structs):
        notes.append("QA: " + "; ".join(f"{S['sname']}: {len(S['flagged'])} facet(s) flagged"
                                         for S in structs if S["flagged"]) + ".")
    if any(q > 0 for _, q, _, _ in ALLOWANCES):
        notes.append("Every structure's estimate includes the allowance lines (dumpster, permit, ...); "
                     "the ALL STRUCTURES row simply adds them, so remove duplicates when quoting the site as one job.")
    if photo_note:
        notes.append(photo_note.strip())
    ax.text(0.05, y, "\n".join(textwrap.fill(n, 120) for n in notes), fontsize=8, color="#333333", va="top", linespacing=1.4)
    ax.text(0.05, 0.052, textwrap.fill(DISCLAIMER, 125), fontsize=7.2, color="#666666", style="italic", va="bottom")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def main():
    check_inputs()

    # ---- 1. CRS, facets, point cloud ----
    print("Reading CRS and GeoJSON...")
    laz_crs = read_crs()
    print("Detected CRS:", laz_crs)

    if FACET_SOURCE == "auto":
        raw_facets, pts = auto_facets(laz_crs)
    else:
        raw_facets, pts = load_geojson_facets(laz_crs), None

    all_bounds = (
        min(f["poly"].bounds[0] for f in raw_facets),
        min(f["poly"].bounds[1] for f in raw_facets),
        max(f["poly"].bounds[2] for f in raw_facets),
        max(f["poly"].bounds[3] for f in raw_facets),
    )
    if pts is None:
        print("Reading point cloud near roof...")
        pts = read_points(all_bounds, POINT_PAD_M)
    else:  # auto mode already read the points; keep only those near the detected roof
        pts = crop_xy(pts, all_bounds, POINT_PAD_M)
    if len(pts) == 0:
        print("ERROR: no points found near the roof - check that the GeoJSON and LAZ share a CRS.", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(pts):,} points.")

    # ---- 2-5. Per structure: planes, QA, edges, quantities, estimates ----
    groups = group_structures(raw_facets)
    if len(groups) > 1:
        print(f"Found {len(groups)} structures: " +
              ", ".join(f"{n} ({len(g)} faces)" for n, g in groups))
    structs = [analyze_structure(name, g, pts, laz_crs) for name, g in groups]
    multi = len(structs) > 1

    # ---- CSV / GeoJSON outputs (a Structure column tells the buildings apart) ----
    def tagged(df, S):
        df = df.copy()
        df.insert(0, "Structure", S["sname"] or "Roof")
        return df
    pd.concat([tagged(S["df_facets"], S) for S in structs]).to_csv(OUT_CSV, index=False)
    pd.concat([tagged(S["edge_export"], S) for S in structs]).to_csv(OUT_EDGES_CSV, index=False)
    pd.concat([tagged(pd.DataFrame(S["est_records"]), S) for S in structs]).to_csv(OUT_ESTIMATE_CSV, index=False)
    write_edges_geojson([dict(e, structure=S["sname"]) for S in structs for e in S["edges"]], laz_crs, OUT_EDGES_GEOJSON)

    # ---- 6. PDF ----
    cutlist = []
    photos = load_report_photos(laz_crs)
    n_photo_map, n_photo_pages = photo_page_count(photos)

    page_starts, page = [], (2 if multi else 1)
    for S in structs:
        page_starts.append(page)
        page += structure_page_count(S)
    n_pages = page - 1 + n_photo_map + n_photo_pages
    photo_note = ""
    if n_photo_map + n_photo_pages:
        p0, p1 = page, n_pages
        photo_note = f" Photos: page{'s' if p1 > p0 else ''} {p0}{f'-{p1}' if p1 > p0 else ''}."

    with PdfPages(OUT_PDF) as pdf:
        if multi:
            site_summary_page(pdf, structs, page_starts, photo_note)
        for k, S in enumerate(structs):
            others = [f["poly"] for T in structs if T is not S for f in T["facet_records"]]
            n_before = len(cutlist)
            structure_pages(pdf, S, page_starts[k], photo_note, others, laz_crs, cutlist)
            for row in cutlist[n_before:]:
                row["Structure"] = S["sname"] or "Roof"

        # LAST PAGES (optional): photo location map + inspection photos
        all_records = [f for S in structs for f in S["facet_records"]]
        photo_pages(pdf, photos, all_records, all_bounds)

    if cutlist:
        cut_df = pd.DataFrame(cutlist)
        cut_df = cut_df[["Structure"] + [c for c in cut_df.columns if c != "Structure"]]
        cut_df.to_csv(OUT_CUTLIST_CSV, index=False)
        print(f"Saved metal panel cut list to: {OUT_CUTLIST_CSV}")
    print(f"Done! Saved {n_pages}-page PDF report to: {OUT_PDF}"
          + (f" ({len(structs)} structures)" if multi else ""))
    print(f"Saved scenario estimates CSV to: {OUT_ESTIMATE_CSV}")
    print(f"Saved facet CSV to: {OUT_CSV}")
    print(f"Saved edge CSV to: {OUT_EDGES_CSV}")
    if os.path.isfile(OUT_EDGES_GEOJSON):
        print(f"Saved edge GeoJSON to: {OUT_EDGES_GEOJSON}")


if __name__ == "__main__":
    main()
