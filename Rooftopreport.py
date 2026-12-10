import os
import json
from datetime import date
import numpy as np
import pandas as pd
import laspy
import rasterio
from rasterio.windows import from_bounds
import contextily as cx
from shapely.geometry import shape, LineString, Point
from shapely.ops import transform
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ==========================================
# CONFIGURATION & PRICING (EDIT AS NEEDED)
# ==========================================
GEOJSON_PATH = r"C:\Users\Kevin\Downloads\Task-of-2026-07-06T050521206Z-measurements.geojson"
LAZ_PATH = r"C:\Users\Kevin\Downloads\Task-of-2026-07-06T050521206Z-georeferenced_model.copc.laz"
ORTHO_PATH = r"C:\Users\Kevin\Downloads\Task-of-2026-07-06T050521206Z-orthophoto.tif"
OUT_PDF = r"C:\Users\Kevin\Downloads\roof_estimate_pro_report.pdf"
OUT_CSV = r"C:\Users\Kevin\Downloads\roof_takeoff_detailed.csv"

PROJECT_NAME = "Roof Inspection & Estimate"
WASTE_FACTOR = 0.12   # 12% waste buffer
ORTHO_BUFFER_M = 4.5  # Padding around roof in meters for ortho views

PRICING = {
    "shingles_per_sq": 135.00,      # Architectural shingles (materials)
    "underlayment_per_sq": 35.00,   # Synthetic underlayment + nails
    "labor_tearoff_per_sq": 190.00, # Tear-off, disposal, & installation
    "steep_charge_per_sq": 45.00,   # Extra labor for pitch >= 8/12
    "ridge_hip_per_lf": 6.50,       # Ridge cap + ridge vent
    "valley_per_lf": 8.00,          # Ice & water shield + valley metal
    "drip_edge_per_lf": 2.50,       # Drip edge metal (Eaves + Rakes)
    "starter_strip_per_lf": 1.75,   # Starter strip shingles (Eaves only)
    "overhead_profit_pct": 0.15     # 15% O&P / contingency
}

SQM_TO_SQFT = 10.7639104
M_TO_FT = 3.2808399

# ==========================================
# INPUT CHECKS
# ==========================================
REQUIRED_INPUTS = {"GEOJSON_PATH": GEOJSON_PATH, "LAZ_PATH": LAZ_PATH}
OPTIONAL_INPUTS = {"ORTHO_PATH": ORTHO_PATH}

def check_inputs():
    missing = [(k, p) for k, p in REQUIRED_INPUTS.items() if not os.path.isfile(p)]
    for k, p in missing:
        print(f"ERROR: {k} not found: {p}", file=sys.stderr)
    for k, p in OPTIONAL_INPUTS.items():
        if not os.path.isfile(p):
            print(f"WARNING: {k} not found: {p} (continuing without it)", file=sys.stderr)
    for k, p in (("OUT_PDF", OUT_PDF), ("OUT_CSV", OUT_CSV)):
        d = os.path.dirname(p) or "."
        if not os.path.isdir(d):
            print(f"ERROR: {k} directory does not exist: {d}", file=sys.stderr)
            missing.append((k, p))
    if missing:
        sys.exit(1)

check_inputs()

# ==========================================
# GEOMETRY, PLANE & RASTER HELPERS
# ==========================================
def text_color_for_bg(rgba):
    """Return black or white text color based on background luminance."""
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "black" if lum > 0.55 else "white"


def fit_plane_svd(pts):
    """Fit 3D plane to (N, 3) points. Returns unit normal (c >= 0) and centroid."""
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal
    return normal / np.linalg.norm(normal), centroid


def plane_z(x, y, normal, centroid):
    """Evaluate Z on a plane defined by (normal, centroid) at (x, y)."""
    a, b, c = normal
    if abs(c) < 1e-6:
        return centroid[2]
    return centroid[2] - (a * (x - centroid[0]) + b * (y - centroid[1])) / c


def load_cropped_ortho(ortho_path, bounds, buffer_m=5.0):
    """Window-read the orthophoto around the roof bounds to keep memory low."""
    if not ortho_path or not os.path.exists(ortho_path):
        print(f"Orthophoto not found at {ortho_path} — plotting map without orthophoto.")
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
            print("Warning: Roof bounds do not overlap the orthophoto.")
            return None, None

        band_count = min(src.count, 4)
        img = src.read(list(range(1, band_count + 1)), window=window)
        img = np.transpose(img, (1, 2, 0))

        if img.dtype != np.uint8:
            img = np.clip(img / max(img.max(), 1) * 255, 0, 255).astype(np.uint8)

        win_bounds = rasterio.windows.bounds(window, src.transform)
        extent = [win_bounds[0], win_bounds[2], win_bounds[1], win_bounds[3]]
        return img, extent


def classify_edges(facet_records, pts, match_tol=0.40):
    """
    Break facet polygons into 3D segments and classify as:
    Ridge, Hip, Valley (shared) or Eave, Rake (outer).
    Uses a detrended point-cloud cross-section along each shared seam.
    """
    raw_segments = []
    for f in facet_records:
        coords = list(f["poly"].exterior.coords)
        for k in range(len(coords) - 1):
            p1, p2 = coords[k][:2], coords[k + 1][:2]
            seg_2d = LineString([p1, p2])
            if seg_2d.length < 0.25:
                continue
            z1 = plane_z(p1[0], p1[1], f["normal"], f["centroid"])
            z2 = plane_z(p2[0], p2[1], f["normal"], f["centroid"])
            raw_segments.append({
                "facet_idx": f["idx"],
                "p1": (p1[0], p1[1], z1),
                "p2": (p2[0], p2[1], z2),
                "line_2d": seg_2d,
                "mid_2d": seg_2d.interpolate(0.5, normalized=True),
                "len_2d": seg_2d.length,
                "len_3d": np.linalg.norm(np.array([p2[0] - p1[0], p2[1] - p1[1], z2 - z1])),
                "matched": False
            })

    classified = []
    for i, s1 in enumerate(raw_segments):
        if s1["matched"]:
            continue

        partner = None
        for j in range(i + 1, len(raw_segments)):
            s2 = raw_segments[j]
            if s2["matched"] or s2["facet_idx"] == s1["facet_idx"]:
                continue
            if s1["mid_2d"].distance(s2["line_2d"]) < match_tol and s2["mid_2d"].distance(s1["line_2d"]) < match_tol:
                partner = s2
                break

        dz = abs(s1["p2"][2] - s1["p1"][2])
        edge_slope_deg = np.degrees(np.arctan2(dz, max(s1["len_2d"], 1e-6)))

        if partner is not None:
            s1["matched"] = True
            partner["matched"] = True

            x1, y1, z1 = s1["p1"]
            x2, y2, z2 = s1["p2"]
            dx, dy = x2 - x1, y2 - y1
            L = np.hypot(dx, dy) + 1e-9
            t_hat = np.array([dx / L, dy / L])
            n_hat = np.array([-dy / L, dx / L])

            pad = 1.2
            box_mask = (
                (pts[:, 0] >= min(x1, x2) - pad) & (pts[:, 0] <= max(x1, x2) + pad) &
                (pts[:, 1] >= min(y1, y2) - pad) & (pts[:, 1] <= max(y1, y2) + pad)
            )
            sub = pts[box_mask]

            side_diff = None
            if len(sub) >= 30:
                rel_xy = sub[:, :2] - np.array([x1, y1])
                u = rel_xy @ t_hat
                w = rel_xy @ n_hat

                mid_mask = (u >= 0.15 * L) & (u <= 0.85 * L)
                u_m, w_m, z_m = u[mid_mask], w[mid_mask], sub[mid_mask, 2]

                z_edge_line = z1 + (u_m / L) * (z2 - z1)
                dz_pts = z_m - z_edge_line

                c_mask = np.abs(w_m) <= 0.20
                l_mask = (w_m >= 0.25) & (w_m <= 1.00)
                r_mask = (w_m <= -0.25) & (w_m >= -1.00)

                if c_mask.sum() >= 5 and l_mask.sum() >= 5 and r_mask.sum() >= 5:
                    c_med = np.median(dz_pts[c_mask])
                    l_med = np.median(dz_pts[l_mask])
                    r_med = np.median(dz_pts[r_mask])
                    side_diff = 0.5 * (l_med + r_med) - c_med

            if side_diff is None:
                f1 = facet_records[s1["facet_idx"]]
                f2 = facet_records[partner["facet_idx"]]
                mx, my = s1["mid_2d"].x, s1["mid_2d"].y
                d1 = n_hat if f1["poly"].contains(Point(mx + 0.1 * n_hat[0], my + 0.1 * n_hat[1])) else -n_hat
                d2 = -d1
                n1, n2 = f1["normal"], f2["normal"]
                grad1 = np.array([-n1[0] / max(n1[2], 1e-6), -n1[1] / max(n1[2], 1e-6)])
                grad2 = np.array([-n2[0] / max(n2[2], 1e-6), -n2[1] / max(n2[2], 1e-6)])
                side_diff = np.dot(grad1, d1) + np.dot(grad2, d2)

            if side_diff <= 0:
                etype = "Ridge" if edge_slope_deg < 6.0 else "Hip"
            else:
                etype = "Valley"

            avg_len_3d = 0.5 * (s1["len_3d"] + partner["len_3d"])
            classified.append({"type": etype, "p1": s1["p1"], "p2": s1["p2"], "length_ft": avg_len_3d * M_TO_FT})
        else:
            s1["matched"] = True
            etype = "Eave" if edge_slope_deg < 6.0 else "Rake"
            classified.append({"type": etype, "p1": s1["p1"], "p2": s1["p2"], "length_ft": s1["len_3d"] * M_TO_FT})

    return classified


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
            text = f"{f['name']}\n{f['pitch_12']}/12"
            fsize = 5.8
        else:
            text = f"{f['name']}\n{f['pitch_12']}/12\n{int(f['true_sqft'])} sf"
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
# 1. LOAD DATA & PROCESS FACETS
# ==========================================
print("Loading point cloud and GeoJSON...")
las = laspy.read(LAZ_PATH)
pts = np.vstack((las.x, las.y, las.z)).T
laz_crs = las.header.parse_crs()
if laz_crs is None and os.path.exists(ORTHO_PATH):
    with rasterio.open(ORTHO_PATH) as src:
        laz_crs = src.crs
print("Detected CRS:", laz_crs)

ground_z = np.percentile(pts[:, 2], 5)

with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
    gj = json.load(f)

features = gj.get("features", [])
if not features:
    raise ValueError("No features found in GeoJSON.")

first_geom = shape(features[0]["geometry"])
bounds = first_geom.bounds
needs_reproj = (abs(bounds[0]) <= 180 and abs(bounds[1]) <= 90) and laz_crs is not None
target_crs = laz_crs.to_wkt() if (laz_crs is not None and hasattr(laz_crs, "to_wkt")) else laz_crs
transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True) if needs_reproj else None

facet_records = []
all_roof_z = []
cmap_facets = plt.cm.tab20

for idx, feat in enumerate(features):
    geom = shape(feat["geometry"])
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        continue
    if transformer:
        geom = transform(transformer.transform, geom)

    poly = geom if geom.geom_type == "Polygon" else max(geom.geoms, key=lambda g: g.area)
    f_idx = len(facet_records)
    name = feat.get("properties", {}).get("name") or f"F{f_idx + 1}"

    minx, miny, maxx, maxy = poly.bounds
    mask = (pts[:, 0] >= minx) & (pts[:, 0] <= maxx) & (pts[:, 1] >= miny) & (pts[:, 1] <= maxy)
    sub_pts = pts[mask]

    coords = np.array(poly.exterior.coords)
    if coords.shape[1] >= 3 and np.ptp(coords[:, 2]) > 0.01:
        normal, centroid = fit_plane_svd(coords[:, :3])
    elif len(sub_pts) >= 10:
        z_cut = np.percentile(sub_pts[:, 2], 30)
        normal, centroid = fit_plane_svd(sub_pts[sub_pts[:, 2] >= z_cut])
    else:
        normal, centroid = np.array([0.0, 0.0, 1.0]), np.array([poly.centroid.x, poly.centroid.y, ground_z])

    slope_rad = np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))
    slope_deg = np.degrees(slope_rad)
    pitch_12 = 12.0 * np.tan(slope_rad)

    planar_sqft = poly.area * SQM_TO_SQFT
    true_sqft = (poly.area / max(np.cos(slope_rad), 0.1)) * SQM_TO_SQFT

    verts_3d = [(c[0], c[1], plane_z(c[0], c[1], normal, centroid)) for c in poly.exterior.coords]
    all_roof_z.extend([v[2] for v in verts_3d])

    facet_records.append({
        "idx": f_idx,
        "name": name,
        "color": cmap_facets(f_idx % 20),
        "poly": poly,
        "normal": normal,
        "centroid": centroid,
        "verts_3d": verts_3d,
        "pitch_12": round(pitch_12, 1),
        "pitch_bucket": f"{int(round(pitch_12))}/12",
        "slope_deg": round(slope_deg, 1),
        "planar_sqft": round(planar_sqft, 1),
        "true_sqft": round(true_sqft, 1),
        "squares": round(true_sqft / 100.0, 2)
    })

roof_bounds = (
    min(f["poly"].bounds[0] for f in facet_records),
    min(f["poly"].bounds[1] for f in facet_records),
    max(f["poly"].bounds[2] for f in facet_records),
    max(f["poly"].bounds[3] for f in facet_records),
)
ortho_img, ortho_extent = load_cropped_ortho(ORTHO_PATH, roof_bounds, buffer_m=ORTHO_BUFFER_M)

# ==========================================
# 2. CLASSIFY EDGES & COMPUTE STATISTICS
# ==========================================
edges = classify_edges(facet_records, pts)
edge_df = pd.DataFrame(edges) if edges else pd.DataFrame(columns=["type", "length_ft"])

edge_summary = {}
for etype in ["Ridge", "Valley", "Hip", "Eave", "Rake"]:
    sub = edge_df[edge_df["type"] == etype]
    edge_summary[etype] = {
        "count": len(sub),
        "length_ft": round(sub["length_ft"].sum(), 1)
    }

df_facets = pd.DataFrame([{
    "Facet": f["name"],
    "Pitch": f"{f['pitch_12']}/12",
    "Slope (°)": f["slope_deg"],
    "Planar (sf)": f["planar_sqft"],
    "True Area (sf)": f["true_sqft"],
    "Squares": f["squares"]
} for f in facet_records])
df_facets.to_csv(OUT_CSV, index=False)

num_faces = len(facet_records)
total_sqft = df_facets["True Area (sf)"].sum()
total_squares = total_sqft / 100.0
order_squares = total_squares * (1.0 + WASTE_FACTOR)
steep_squares = sum(f["squares"] for f in facet_records if f["pitch_12"] >= 8.0)

rel_max_height_ft = (max(all_roof_z) - ground_z) * M_TO_FT if all_roof_z else 0.0
roof_rise_ft = (max(all_roof_z) - min(all_roof_z)) * M_TO_FT if all_roof_z else 0.0

pitch_counts = pd.DataFrame(facet_records).groupby("pitch_bucket")["true_sqft"].sum().sort_values(ascending=False)
predominant_pitch = pitch_counts.index[0] if not pitch_counts.empty else "N/A"

# ==========================================
# 3. COST ESTIMATE CALCULATIONS
# ==========================================
ridge_hip_lf = edge_summary["Ridge"]["length_ft"] + edge_summary["Hip"]["length_ft"]
valley_lf = edge_summary["Valley"]["length_ft"]
eave_lf = edge_summary["Eave"]["length_ft"]
eave_rake_lf = eave_lf + edge_summary["Rake"]["length_ft"]

cost_rows = [
    ["Shingles (incl. waste)", f"{order_squares:.2f} sq", f"${PRICING['shingles_per_sq']:,.2f}", order_squares * PRICING["shingles_per_sq"]],
    ["Underlayment & Fasteners", f"{order_squares:.2f} sq", f"${PRICING['underlayment_per_sq']:,.2f}", order_squares * PRICING["underlayment_per_sq"]],
    ["Tear-off & Install Labor", f"{total_squares:.2f} sq", f"${PRICING['labor_tearoff_per_sq']:,.2f}", total_squares * PRICING["labor_tearoff_per_sq"]],
    ["Steep-Slope Charge (≥8/12)", f"{steep_squares:.2f} sq", f"${PRICING['steep_charge_per_sq']:,.2f}", steep_squares * PRICING["steep_charge_per_sq"]],
    ["Ridge Cap & Ventilation", f"{ridge_hip_lf:.1f} LF", f"${PRICING['ridge_hip_per_lf']:,.2f}", ridge_hip_lf * PRICING["ridge_hip_per_lf"]],
    ["Valley Metal & Ice/Water", f"{valley_lf:.1f} LF", f"${PRICING['valley_per_lf']:,.2f}", valley_lf * PRICING["valley_per_lf"]],
    ["Drip Edge (Eaves & Rakes)", f"{eave_rake_lf:.1f} LF", f"${PRICING['drip_edge_per_lf']:,.2f}", eave_rake_lf * PRICING["drip_edge_per_lf"]],
    ["Starter Strip (Eaves)", f"{eave_lf:.1f} LF", f"${PRICING['starter_strip_per_lf']:,.2f}", eave_lf * PRICING["starter_strip_per_lf"]],
]
subtotal = sum(r[3] for r in cost_rows)
op_cost = subtotal * PRICING["overhead_profit_pct"]
grand_total = subtotal + op_cost

cost_table_data = [[r[0], r[1], r[2], f"${r[3]:,.2f}"] for r in cost_rows]
cost_table_data.append(["Subtotal", "", "", f"${subtotal:,.2f}"])
cost_table_data.append([f"Overhead & Profit ({int(PRICING['overhead_profit_pct']*100)}%)", "", "", f"${op_cost:,.2f}"])
cost_table_data.append(["ESTIMATED TOTAL", "", "", f"${grand_total:,.2f}"])


# ==========================================
# 4. GENERATE 3-PAGE PROFESSIONAL PDF
# ==========================================
EDGE_COLORS = {
    "Ridge": "#FF2E2E",   # Bright Red
    "Valley": "#00B4FF",  # Bright Cyan-Blue
    "Hip": "#FF9900",     # Bright Orange
    "Eave": "#00E676",    # Bright Green
    "Rake": "#D580FF"     # Bright Purple
}

with PdfPages(OUT_PDF) as pdf:
    # --------------------------------------
    # PAGE 1: HEADER CARDS -> SITE MAP -> COSTS
    # --------------------------------------
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    # Header Banner
    ax.add_patch(FancyBboxPatch((0.05, 0.905), 0.90, 0.06, boxstyle="round,pad=0.01", facecolor="#1B365D", edgecolor="none"))
    ax.text(0.07, 0.942, PROJECT_NAME.upper(), color="white", fontsize=15, fontweight="bold", va="center")
    ax.text(0.07, 0.918, f"Generated: {date.today().strftime('%B %d, %Y')}  |  Source: WebODM Point Cloud & Roof Planes", color="#D0DCE8", fontsize=8.5, va="center")
    ax.text(0.93, 0.933, f"${grand_total:,.0f}", color="#7FE5A3", fontsize=16, fontweight="bold", ha="right", va="center")
    ax.text(0.93, 0.913, "ESTIMATED TOTAL", color="#D0DCE8", fontsize=7.5, ha="right", va="center")

    # KPI Cards
    kpis = [
        ("TOTAL TRUE AREA", f"{total_sqft:,.0f} sq ft", f"{total_squares:.2f} Squares"),
        ("ORDER (+WASTE)", f"{order_squares:.2f} sq", f"Includes {int(WASTE_FACTOR*100)}% waste"),
        ("ROOF FACES", f"{num_faces} Facets", f"Main Pitch: {predominant_pitch}"),
        ("MAX REL. HEIGHT", f"{rel_max_height_ft:.1f} ft", f"Roof Rise: {roof_rise_ft:.1f} ft")
    ]
    for i, (title, val, sub) in enumerate(kpis):
        x0 = 0.05 + i * 0.23
        ax.add_patch(FancyBboxPatch((x0, 0.805), 0.21, 0.08, boxstyle="round,pad=0.008", facecolor="#F4F6F9", edgecolor="#D0D7DE"))
        ax.text(x0 + 0.012, 0.868, title, fontsize=7.5, color="#555555", fontweight="bold")
        ax.text(x0 + 0.012, 0.838, val, fontsize=12.5, color="#1B365D", fontweight="bold")
        ax.text(x0 + 0.012, 0.815, sub, fontsize=7.5, color="#666666")

    # Site Context Map (Middle)
    ax_map = fig.add_axes([0.05, 0.455, 0.90, 0.315])
    sat_buf = 35.0
    ax_map.set_xlim(roof_bounds[0] - sat_buf, roof_bounds[2] + sat_buf)
    ax_map.set_ylim(roof_bounds[1] - sat_buf, roof_bounds[3] + sat_buf)
    ax_map.set_aspect("equal", adjustable="box")

    if laz_crs is not None:
        try:
            crs_epsg = laz_crs.to_epsg() if hasattr(laz_crs, "to_epsg") else None
            crs_for_cx = f"EPSG:{crs_epsg}" if crs_epsg else laz_crs.to_wkt()
            cx.add_basemap(
                ax_map,
                crs=crs_for_cx,
                source=cx.providers.USGS.USTopo,
                zoom=20,  # USGS maxes out at zoom 16; higher will return blank tiles
                reset_extent=False,
                attribution_size=5.5,
                zorder=0
            )
        except Exception as e:
            print(f"Basemap failed to load: {e}")

    ortho_wide, ortho_wide_ext = load_cropped_ortho(ORTHO_PATH, roof_bounds, buffer_m=20.0)
    if ortho_wide is not None:
        ax_map.imshow(ortho_wide, extent=ortho_wide_ext, origin="upper", zorder=1)

    for f in facet_records:
        x, y = f["poly"].exterior.xy
        ax_map.add_patch(MplPolygon(
            np.column_stack((x, y)), closed=True,
            facecolor=f["color"], edgecolor="white", alpha=0.25, lw=0.8, zorder=2
        ))

    ax_map.set_title("SITE CONTEXT MAP (STREET MAP + DRONE ORTHOPHOTO)", fontsize=9.5, fontweight="bold", color="#1B365D", pad=4)
    ax_map.set_xticks([])
    ax_map.set_yticks([])

    # Itemized Cost Estimate Table (Bottom)
    ax.text(0.05, 0.425, "ITEMIZED COST ESTIMATE", fontsize=10, fontweight="bold", color="#1B365D")
    t_cost = ax.table(
        cellText=cost_table_data,
        colLabels=["Line Item", "Quantity", "Unit Rate", "Line Total"],
        cellLoc="center",
        bbox=[0.05, 0.065, 0.90, 0.35]
    )
    t_cost.auto_set_font_size(False)
    t_cost.set_fontsize(8.4)
    for (r, c), cell in t_cost.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == len(cost_table_data):
            cell.set_facecolor("#E6F4EA")
            cell.set_text_props(fontweight="bold", color="#137333")
        elif r >= len(cost_table_data) - 2:
            cell.set_facecolor("#F4F6F9")
            cell.set_text_props(fontweight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")

    ax.text(0.05, 0.035, "Note: Measurements derived from photogrammetry point cloud. Field-verify one eave length prior to material order.", fontsize=7.5, color="#666666", style="italic")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)

    # --------------------------------------
    # PAGE 2: PLAIN ORTHO -> EDGE MAP & LINEAR MEASUREMENTS SIDE BY SIDE
    # --------------------------------------
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Roof Imagery & Edge Classification", fontsize=14, fontweight="bold", color="#1B365D", y=0.965)

    # Top Half: Plain Orthophoto (No Labels / No Overlays)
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

    # Bottom Left: Edge Map (with Color-Coded Facets & Non-Overlapping Labels)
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

    label_specs = compute_non_overlapping_labels(facet_records, map_w, map_h)
    for ls in label_specs:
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
    ax2d.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.03),
        ncol=min(len(plotted_labels), 5), fontsize=7.5, frameon=True, facecolor="#F8FAFC"
    )
    ax2d.axis("off")

    # Bottom Right: Linear Measurements Table (Side by Side with Edge Map)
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
                etype = edge_tbl_rows[r - 1][0]
                cell.set_facecolor(EDGE_COLORS[etype])
                cell.set_text_props(color="black" if etype in ("Eave", "Hip", "Valley", "Rake") else "white", fontweight="bold")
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

    # --------------------------------------
    # PAGE 3: FACET DETAILS TABLE -> 3D GRAPH
    # --------------------------------------
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Facet Schedule & 3D Roof Visualization", fontsize=14, fontweight="bold", color="#1B365D", y=0.965)

    # Top Half: Color-Coded Facet Details Table
    ax_ftbl = fig.add_axes([0.05, 0.49, 0.90, 0.42])
    ax_ftbl.axis("off")
    ax_ftbl.text(
        0.0, 1.01,
        f"ALL ROOF FACETS ({num_faces} TOTAL) — COLORS MATCH EDGE MAP & 3D MODEL",
        fontsize=9.5, fontweight="bold", color="#1B365D"
    )

    tbl_h = min(0.96, max(0.28, (num_faces + 1) * 0.07))
    t_fac = ax_ftbl.table(
        cellText=df_facets.values,
        colLabels=df_facets.columns,
        cellLoc="center",
        bbox=[0.0, 0.98 - tbl_h, 1.0, tbl_h]
    )
    t_fac.auto_set_font_size(False)
    t_fac.set_fontsize(8.6)
    for (r, c), cell in t_fac.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            if c == 0:
                fcol = facet_records[r - 1]["color"]
                cell.set_facecolor(fcol)
                cell.set_text_props(color=text_color_for_bg(fcol), fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#F4F6F9")

    # Bottom Half: 3D Roof Model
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

    xr = max(xs) - min(xs)
    yr = max(ys) - min(ys)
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

print(f"Done! Saved 3-page professional PDF report to: {OUT_PDF}")
print(f"Saved detailed CSV to: {OUT_CSV}")
