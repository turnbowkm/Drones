"""
solar_compare.py - Compare the drone solar analysis (solar_estimate.py) with public
satellite / aerial solar data for the same house:

  * Google Solar API (Building Insights): roof segments (pitch, direction, area), how many
    panels fit, sunlight on each roof segment and yearly energy. Built from aerial and
    satellite imagery that can be several years old. Needs a Google Cloud API key with the
    Solar API enabled (it has a free monthly allowance; check current pricing).
  * NREL PVWatts v8: production for each roof face's tilt and direction, from the NSRDB
    satellite-derived weather (no shade). Free key at developer.nrel.gov; DEMO_KEY works
    for a few runs a day.
  * PVGIS (European Commission): the same production check from its satellite-derived
    weather (NSRDB in the Americas). Free, no key.

The PDF shows, side by side: roof geometry (pitch, direction, area per face), how many panels
fit, sunlight on the roof after shade, and yearly / monthly production, with the differences
and the usual reasons for them (imagery age, resolution, trees, weather data).

Set the input files in solar_estimate.py (DOWNLOADS_DIR, TASK_PREFIX, FACET_SOURCE); this
script runs that analysis itself, then fetches the outside data. Responses are cached next to
the other files, so re-running doesn't pay for (or wait on) the same requests again.

    pip install requests   (plus the solar_estimate.py requirements)
    set GOOGLE_SOLAR_API_KEY=...   (Windows; or put the key below)
    python solar_compare.py
"""
import os
import sys
import json
import math
import textwrap
from datetime import date

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import Point, Polygon as ShpPolygon
from pyproj import Transformer
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

import solar_estimate as S

plt.rcParams["text.parse_math"] = False


# ==========================================
# CONFIGURATION
# ==========================================
# API keys: from environment variables, or paste them here (keep them out of git).
GOOGLE_SOLAR_API_KEY = os.environ.get("GOOGLE_SOLAR_API_KEY", "")   # "" = skip Google
NREL_API_KEY = os.environ.get("NREL_API_KEY", "DEMO_KEY")           # "" = skip PVWatts
USE_PVGIS = True

GOOGLE_QUALITY = ["HIGH", "MEDIUM", "LOW"]   # imagery quality to accept, best first
FLIGHT_DATE = None        # e.g. "2026-07-06"; None = read from the point cloud file

OUT_PDF = os.path.join(S.OUT_DIR, "solar_comparison_report.pdf")
OUT_CSV = os.path.join(S.OUT_DIR, "solar_comparison.csv")
CACHE_PATH = os.path.join(S.OUT_DIR, f"{S.TASK_PREFIX}-solar_compare_cache.json")

NAVY = "#1B365D"
# Categorical slots in fixed order: drone, Google, PVWatts, PVGIS
SRC_COLORS = {"Drone": "#257de0", "Google Solar": "#f47230", "PVWatts": "#00b894", "PVGIS": "#f2a600"}
M2_TO_FT2 = 10.7639104


# ==========================================
# OUTSIDE DATA (cached)
# ==========================================
def _cache():
    if os.path.isfile(CACHE_PATH):
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def cached_get(name, url, params, secret_keys=("key", "api_key")):
    """GET json, cached by URL + params (API keys left out of the cache key)."""
    cache = _cache()
    ck = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params) if k not in secret_keys)
    if ck in cache:
        return cache[ck]
    r = requests.get(url, params=params, timeout=60)
    try:
        data = r.json()
    except ValueError:
        r.raise_for_status()
        raise
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else data.get("errors") or data
        raise RuntimeError(f"{name} HTTP {r.status_code}: {msg}")
    cache[ck] = data
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    return data


def google_building(lat, lon):
    """Google Solar API buildingInsights for the building closest to lat/lon, or None."""
    if not GOOGLE_SOLAR_API_KEY:
        print("Google Solar: no GOOGLE_SOLAR_API_KEY - skipped.")
        return None, "no API key"
    last = None
    for q in GOOGLE_QUALITY:
        try:
            d = cached_get("Google Solar", "https://solar.googleapis.com/v1/buildingInsights:findClosest",
                           {"location.latitude": f"{lat:.7f}", "location.longitude": f"{lon:.7f}",
                            "requiredQuality": q, "key": GOOGLE_SOLAR_API_KEY})
            print(f"Google Solar: building found ({d.get('imageryQuality', q)} quality imagery).")
            return d, None
        except Exception as e:
            last = str(e)
            if "404" not in last:      # not found at this quality -> try lower; anything else -> stop
                break
    print(f"WARNING: Google Solar API: {last}", file=sys.stderr)
    return None, last


def pvwatts(lat, lon, tilt, az, ground):
    if not NREL_API_KEY:
        return None
    try:
        d = cached_get("PVWatts", "https://developer.nrel.gov/api/pvwatts/v8.json", {
            "api_key": NREL_API_KEY, "lat": f"{lat:.5f}", "lon": f"{lon:.5f}", "system_capacity": 1,
            "azimuth": round(az, 1), "tilt": round(tilt, 1), "array_type": 0 if ground else 1, "module_type": 0,
            "losses": round(S.SYSTEM_LOSSES * 100, 2), "inv_eff": round(S.INVERTER_EFF * 100, 1),
            "albedo": S.ALBEDO, "dataset": "nsrdb"})
        if d.get("errors"):
            raise RuntimeError(d["errors"])
        o = d["outputs"]
        return {"annual": float(o["ac_annual"]), "monthly": [float(v) for v in o["ac_monthly"]],
                "poa_annual": float(o["solrad_annual"]) * 365}
    except Exception as e:
        print(f"WARNING: PVWatts ({tilt:.0f} deg, {az:.0f} deg): {e}", file=sys.stderr)
        return None


def pvgis(lat, lon, tilt, az, ground):
    if not USE_PVGIS:
        return None
    try:
        loss = 100 * (1 - (1 - S.SYSTEM_LOSSES) * S.INVERTER_EFF)     # PVGIS loss includes the inverter
        d = cached_get("PVGIS", "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc", {
            "lat": f"{lat:.5f}", "lon": f"{lon:.5f}", "peakpower": 1, "loss": round(loss, 2),
            "angle": round(tilt, 1), "aspect": round(((az - 180 + 180) % 360) - 180, 1),   # PVGIS: 0 = south, 90 = west
            "mountingplace": "free" if ground else "building", "outputformat": "json"})
        o = d["outputs"]
        return {"annual": float(o["totals"]["fixed"]["E_y"]),
                "monthly": [float(m["E_m"]) for m in sorted(o["monthly"]["fixed"], key=lambda m: m["month"])],
                "poa_annual": float(o["totals"]["fixed"].get("H(i)_y", float("nan")))}
    except Exception as e:
        print(f"WARNING: PVGIS ({tilt:.0f} deg, {az:.0f} deg): {e}", file=sys.stderr)
        return None


# ==========================================
# COMPARISON
# ==========================================
def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def flight_date():
    if FLIGHT_DATE:
        return str(FLIGHT_DATE)
    try:
        import laspy
        with laspy.open(S.LAZ_PATH) as r:
            d = r.header.creation_date
        return d.isoformat() if d else None
    except Exception:
        return None


def facet_irradiance(sun, f, panels_f):
    """Yearly sunlight on the face, kWh/m2: unshaded, median of its panel spots with shade, best spot."""
    comps = S.surface_irradiance(sun, f["tilt"], f["azimuth"])
    open_poa = sum(c.sum() for c in comps) / 1000
    if not panels_f:
        return open_poa, float("nan"), float("nan")
    hz = np.array([p["horizon"] for p in panels_f])
    unsh = S.unshaded_mask(sun, hz)
    direct, sky, ground = comps
    poa = (direct[None, :] * unsh + sky[None, :] * S.sky_view(hz)[:, None] + ground[None, :]).sum(axis=1) / 1000
    return open_poa, float(np.median(poa)), float(poa.max())


def google_segments(gb, to_crs):
    sp = gb.get("solarPotential", {})
    segs = []
    for i, s in enumerate(sp.get("roofSegmentStats", [])):
        c = s.get("center", {})
        bb = s.get("boundingBox", {})
        st = s.get("stats", {})
        q = st.get("sunshineQuantiles") or []
        x, y = to_crs.transform(c.get("longitude", 0), c.get("latitude", 0))
        box_xy = None
        if bb:
            x0, y0 = to_crs.transform(bb["sw"]["longitude"], bb["sw"]["latitude"])
            x1, y1 = to_crs.transform(bb["ne"]["longitude"], bb["ne"]["latitude"])
            box_xy = (x0, y0, x1, y1)
        segs.append({"i": i, "pitch": float(s.get("pitchDegrees", 0.0)), "azimuth": float(s.get("azimuthDegrees", 0.0)),
                     "area": float(st.get("areaMeters2", 0.0)), "ground_area": float(st.get("groundAreaMeters2", 0.0)),
                     "sun_median": float(q[len(q) // 2]) if q else float("nan"), "x": x, "y": y, "box": box_xy})
    return segs


def match_segments(facets, segs):
    """Assign each Google roof segment to the drone face it sits on (same place, similar direction)."""
    for s in segs:
        best, best_cost = None, None
        for fi, f in enumerate(facets):
            dist = f["poly"].distance(Point(s["x"], s["y"]))
            if dist > 1.0:          # segment center on (or right next to) this face
                continue
            dir_diff = ang_diff(f["azimuth"], s["azimuth"]) if (f["tilt"] > 5 and s["pitch"] > 5) else 0.0
            if dir_diff > 45:
                continue
            cost = dist + dir_diff / 15
            if best_cost is None or cost < best_cost:
                best, best_cost = fi, cost
        s["facet_i"] = best
    return segs


def google_panels(gb, to_crs, n):
    """First n Google panels (their layouts use the panels in list order) as plan-view polygons."""
    sp = gb.get("solarPotential", {})
    segs = sp.get("roofSegmentStats", [])
    H, W = float(sp.get("panelHeightMeters", 1.879)), float(sp.get("panelWidthMeters", 1.045))
    out = []
    for p in sp.get("solarPanels", [])[:n]:
        si = p.get("segmentIndex", 0)
        seg = segs[si] if si < len(segs) else {}
        az = math.radians(float(seg.get("azimuthDegrees", 180)))
        cos_t = math.cos(math.radians(float(seg.get("pitchDegrees", 0))))
        down = np.array([math.sin(az), math.cos(az)])      # downslope direction
        along = np.array([-down[1], down[0]])
        long_down = p.get("orientation", "LANDSCAPE") == "PORTRAIT"   # portrait: long edge runs downslope
        a, b = (W, H) if long_down else (H, W)                         # a along the eave, b downslope
        x, y = to_crs.transform(p["center"]["longitude"], p["center"]["latitude"])
        c = np.array([x, y])
        ha, hb = along * a / 2, down * b * cos_t / 2
        out.append({"poly": ShpPolygon([c - ha - hb, c + ha - hb, c + ha + hb, c - ha + hb]),
                    "kwh": float(p.get("yearlyEnergyDcKwh", 0.0)), "seg": si})
    return out


def pick_google_config(gb, target_kw):
    """Google layout closest in size to the drone system."""
    sp = gb.get("solarPotential", {})
    cap = float(sp.get("panelCapacityWatts", 400)) / 1000
    cfgs = sp.get("solarPanelConfigs", [])
    if not cfgs:
        return None, cap
    return min(cfgs, key=lambda c: abs(c.get("panelsCount", 0) * cap - target_kw)), cap


def fmt_pct(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return "-"
    return f"{(b - a) / a:+.0%}"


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


def summary_page(pdf, H, notes, sources):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    banner(ax, "Solar Data Comparison", f"Drone survey vs. satellite / aerial data  |  Generated: {date.today().strftime('%B %d, %Y')}")
    ax.text(0.05, 0.875, "HEADLINE NUMBERS (MAIN BUILDING)", fontsize=10, fontweight="bold", color=NAVY)
    cols = ["", "Drone survey", "Google Solar", "Difference", "PVWatts", "PVGIS"]
    h = 0.032 * (len(H) + 1)
    table(ax, H, cols, [0.05, 0.865 - h, 0.90, h], [0.30, 0.15, 0.15, 0.12, 0.14, 0.14])
    y = 0.865 - h - 0.025
    ax.text(0.05, y, textwrap.fill("PVWatts and PVGIS model the same panels, tilt, direction and losses with their own "
            "satellite-derived weather but NO shade; page 3 compares them with the drone model without shade.", 140),
            fontsize=7.5, color="#555555", va="top")
    y -= 0.045
    ax.text(0.05, y, "WHAT THE DIFFERENCES MEAN", fontsize=10, fontweight="bold", color=NAVY)
    body = "\n".join(textwrap.fill("• " + n, 118, subsequent_indent="  ") for n in notes)
    ax.text(0.05, y - 0.012, body, fontsize=8.2, color="#222222", va="top", linespacing=1.45)
    y -= 0.012 + 0.0175 * (body.count("\n") + 1) + 0.03
    ax.text(0.05, y, "DATA SOURCES", fontsize=10, fontweight="bold", color=NAVY)
    body = "\n".join(textwrap.fill("• " + n, 120, subsequent_indent="  ") for n in sources)
    ax.text(0.05, y - 0.012, body, fontsize=7.6, color="#333333", va="top", linespacing=1.45)
    ax.text(0.05, 0.03, "Each source uses its own model; differences of 5-10% in production are normal between tools.",
            fontsize=7.2, color="#666666", style="italic")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def roof_page(pdf, res, segs, gpanels, rows):
    facets, chosen = res["facets"], res["chosen"]
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Roof: Drone vs. Google Solar", fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    fig.text(0.5, 0.937, textwrap.fill("White outlines: drone roof faces. Blue: drone panel layout. Orange: Google's "
             "layout of about the same size. Orange dots and labels: Google roof segments (G#).", 120),
             ha="center", va="top", fontsize=7.8, color="#555555")
    allg = [f["poly"] for f in facets] + [g["poly"] for g in gpanels]
    b = shapely.union_all(allg).bounds
    ax = fig.add_axes([0.05, 0.43, 0.90, 0.47])
    img, ext = S.load_ortho((b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4))
    if img is not None:
        ax.imshow(img, extent=ext, origin="upper", zorder=0)
    for f in facets:
        x, y = f["poly"].exterior.xy
        ax.plot(x, y, color="white", lw=1.2, zorder=2)
        pt = f["poly"].representative_point()
        ax.text(pt.x, pt.y, f["name"], ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    for p in chosen:
        ax.add_patch(MplPolygon(np.array(p["poly"].exterior.coords), closed=True, facecolor=SRC_COLORS["Drone"],
                                edgecolor="white", lw=0.3, alpha=0.75, zorder=3))
    for g in gpanels:
        ax.add_patch(MplPolygon(np.array(g["poly"].exterior.coords), closed=True, facecolor="none",
                                edgecolor=SRC_COLORS["Google Solar"], lw=1.0, zorder=4))
    for s in segs:
        ax.scatter(s["x"], s["y"], s=18, color=SRC_COLORS["Google Solar"], edgecolor="white", lw=0.6, zorder=5)
        ax.annotate(f"G{s['i'] + 1}", (s["x"], s["y"]), xytext=(6, 6), textcoords="offset points", fontsize=6.5,
                    color="#191919", zorder=7, arrowprops=dict(arrowstyle="-", color=SRC_COLORS["Google Solar"], lw=0.6),
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.7))
    ax.set_xlim(b[0] - 3, b[2] + 3)
    ax.set_ylim(b[1] - 3, b[3] + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(handles=[Line2D([0], [0], color=SRC_COLORS["Drone"], lw=6, alpha=0.75, label="Drone panels"),
                       Line2D([0], [0], color=SRC_COLORS["Google Solar"], lw=1.2, label="Google panels")],
              loc="lower left", fontsize=7, framealpha=0.9)
    cols = ["Face", "Google", "Pitch D / G", "Facing D / G", "Area ft² D / G", "Area", "Sun kWh/m² D / G", "Sun"]
    rows = rows[:20]
    h = min(0.36, 0.022 * (len(rows) + 1))
    tax = fig.add_axes([0.05, 0.40 - h, 0.90, h])
    tax.axis("off")
    table(tax, rows, cols, [0, 0, 1, 1], [0.12, 0.10, 0.13, 0.14, 0.17, 0.08, 0.17, 0.09], fs=7.2)
    fig.text(0.05, 0.035, textwrap.fill("D = drone, G = Google. Sun = yearly sunlight on the roof surface after shade "
             "(drone: median of the face's panel spots; Google: median of the segment's sunshine quantiles). "
             "Area is the sloped roof area. A face with several Google segments shows their total.", 135),
             fontsize=7, color="#666666")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def production_page(pdf, prod_rows, monthly):
    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("Production: Weather Models Compared", fontsize=14, fontweight="bold", color=NAVY, y=0.965)
    fig.text(0.5, 0.937, textwrap.fill("kWh per kW per year for each orientation, without shade, so only the weather "
             "data and model differ. The drone column with shade is what the solar estimate uses.", 120),
             ha="center", va="top", fontsize=7.8, color="#555555")
    cols = ["Orientation", "Tilt / facing", "Drone (no shade)", "PVWatts", "Δ", "PVGIS", "Δ", "Drone with shade", "Google (AC est.)"]
    h = min(0.33, 0.026 * (len(prod_rows) + 1))
    tax = fig.add_axes([0.05, 0.90 - h, 0.90, h])
    tax.axis("off")
    table(tax, prod_rows, cols, [0, 0, 1, 1], [0.16, 0.13, 0.12, 0.10, 0.07, 0.10, 0.07, 0.12, 0.13], fs=7.4)

    ax = fig.add_axes([0.10, 0.12, 0.84, 0.90 - h - 0.20])
    names = list(monthly)
    w = 0.8 / max(len(names), 1)
    for k, n in enumerate(names):
        ax.bar(np.arange(1, 13) - 0.4 + w * (k + 0.5), monthly[n], width=w * 0.9,
               color=SRC_COLORS[n.split(" (")[0]], label=n, zorder=2)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8)
    ax.set_ylabel("kWh", fontsize=8.5, color="#666666")
    ax.tick_params(axis="y", labelsize=8, colors="#666666")
    ax.grid(axis="y", color="#E5E5E5", lw=0.6, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#BBBBBB")
    ax.set_title("Monthly production of the drone's roof system (same panels, each source's weather)",
                 fontsize=9, color=NAVY, fontweight="bold", loc="left")
    if len(names) > 1:
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    fig.text(0.05, 0.035, "Google gives yearly totals only (DC, from its own shade model); it's converted to AC with "
             "this report's losses for the table.", fontsize=7, color="#666666")
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================
def main():
    res = S.analyze()
    crs, facets, panels, chosen, sun = res["crs"], res["facets"], res["panels"], res["chosen"], res["sun"]
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    kwp = S.PANEL_WATTS / 1000
    derate = (1 - S.SYSTEM_LOSSES) * S.INVERTER_EFF

    bldg = S.main_building(facets)
    shapely.prepare(bldg)
    main_fi = [i for i, f in enumerate(facets) if bldg.buffer(0.5).contains(f["poly"].representative_point())]
    c = bldg.centroid
    lon, lat = to_ll.transform(c.x, c.y)

    # ---- Google ----
    gb, g_err = google_building(lat, lon)
    segs, gpanels, gcfg, gcap = [], [], None, 0.4
    if gb:
        gc = gb.get("center", {})
        gx, gy = to_crs.transform(gc.get("longitude", lon), gc.get("latitude", lat))
        off = bldg.distance(Point(gx, gy))
        if off > 10:
            print(f"WARNING: Google's building center is {off:.0f} m from the drone roof - it may be a neighbor's "
                  "building. Check the roof page.", file=sys.stderr)
        segs = match_segments(facets, google_segments(gb, to_crs))
        used_main = [p for p in chosen if p["facet_i"] in main_fi]
        gcfg, gcap = pick_google_config(gb, len(used_main) * kwp)
        if gcfg:
            gpanels = google_panels(gb, to_crs, int(gcfg.get("panelsCount", 0)))

    # ---- per face: geometry + sunlight ----
    face_rows, csv_rows = [], []
    for fi in main_fi:
        f = facets[fi]
        pf = [p for p in panels if p["facet_i"] == fi]
        open_poa, shaded_poa, best_poa = facet_irradiance(sun, f, pf)
        area = f["poly"].area / max(math.cos(math.radians(f["tilt"])), 0.1)
        ms = [s for s in segs if s.get("facet_i") == fi]
        if ms:
            ga = sum(s["area"] for s in ms)
            gp = np.average([s["pitch"] for s in ms], weights=[s["area"] for s in ms])
            gaz = math.degrees(math.atan2(sum(math.sin(math.radians(s["azimuth"])) * s["area"] for s in ms),
                                          sum(math.cos(math.radians(s["azimuth"])) * s["area"] for s in ms))) % 360
            gsun = np.average([s["sun_median"] for s in ms], weights=[s["area"] for s in ms])
            glabel = ", ".join(f"G{s['i'] + 1}" for s in ms)
        else:
            ga = gp = gaz = gsun = float("nan")
            glabel = "-" if gb else "n/a"
        face_rows.append([f["name"], glabel,
                          f"{f['tilt']:.0f}° / " + ("-" if np.isnan(gp) else f"{gp:.0f}°"),
                          f"{f['azimuth']:.0f}° / " + ("-" if np.isnan(gaz) else f"{gaz:.0f}°"),
                          f"{area * M2_TO_FT2:,.0f} / " + ("-" if np.isnan(ga) else f"{ga * M2_TO_FT2:,.0f}"),
                          fmt_pct(area, ga),
                          ("-" if np.isnan(shaded_poa) else f"{shaded_poa:,.0f}") + " / " + ("-" if np.isnan(gsun) else f"{gsun:,.0f}"),
                          fmt_pct(shaded_poa, gsun)])
        csv_rows.append({"table": "roof", "face": f["name"], "google_segments": glabel, "drone_pitch_deg": round(f["tilt"], 1),
                         "google_pitch_deg": None if np.isnan(gp) else round(gp, 1),
                         "drone_azimuth_deg": round(f["azimuth"], 1), "google_azimuth_deg": None if np.isnan(gaz) else round(gaz, 1),
                         "drone_area_ft2": round(area * M2_TO_FT2), "google_area_ft2": None if np.isnan(ga) else round(ga * M2_TO_FT2),
                         "drone_sun_kwh_m2": None if np.isnan(shaded_poa) else round(shaded_poa),
                         "drone_sun_unshaded_kwh_m2": round(open_poa),
                         "drone_sun_best_spot_kwh_m2": None if np.isnan(best_poa) else round(best_poa),
                         "google_sun_kwh_m2": None if np.isnan(gsun) else round(gsun)})
    unmatched = [s for s in segs if s.get("facet_i") is None]
    for s in unmatched:
        face_rows.append(["(none)", f"G{s['i'] + 1}", f"- / {s['pitch']:.0f}°", f"- / {s['azimuth']:.0f}°",
                          f"- / {s['area'] * M2_TO_FT2:,.0f}", "-", f"- / {s['sun_median']:,.0f}", "-"])

    # ---- production per orientation: drone vs PVWatts vs PVGIS ----
    prod_rows, monthly = [], {}
    orients = []
    for fi in main_fi:
        f = facets[fi]
        used = [p for p in chosen if p["facet_i"] == fi]
        if not [p for p in panels if p["facet_i"] == fi]:
            continue
        orients.append({"name": f["name"], "tilt": f["tilt"], "az": f["azimuth"], "ground": False,
                        "kw": len(used) * kwp, "shaded": np.mean([p["yield"] for p in used]) if used else float("nan"),
                        "panels": used, "f": f})
    if res["GS"] and res["GS"]["sites"]:
        s = res["GS"]["sites"][0]
        orients.append({"name": f"Ground site {s['label']}", "tilt": res["ground_tilt"], "az": res["array_az"],
                        "ground": True, "kw": 0.0, "shaded": s["yield_"], "panels": [], "f": None})
    g_seg_yield = {}
    if gcfg:
        for rs in gcfg.get("roofSegmentSummaries", []):
            si = rs.get("segmentIndex", 0)
            n = rs.get("panelsCount", 0)
            if n:
                g_seg_yield[si] = float(rs.get("yearlyEnergyDcKwh", 0.0)) / (n * gcap) * derate
    m_drone = np.zeros(12)
    m_pvw, m_pvg = np.zeros(12), np.zeros(12)
    have_pvw = have_pvg = bool(orients)
    for o in orients:
        comps = S.surface_irradiance(sun, o["tilt"], o["az"])
        open_y = float(S.hourly_kwh_per_kw(sun, comps).sum())
        pw = pvwatts(lat, lon, o["tilt"], o["az"], o["ground"])
        pg = pvgis(lat, lon, o["tilt"], o["az"], o["ground"])
        gy = "-"
        if not o["ground"] and gb:
            fi = facets.index(o["f"])
            ys = [g_seg_yield[s["i"]] for s in segs if s.get("facet_i") == fi and s["i"] in g_seg_yield]
            gy = f"{np.mean(ys):,.0f}" if ys else "-"
        prod_rows.append([o["name"], f"{o['tilt']:.0f}° / {S.compass(o['az'])} {o['az']:.0f}°", f"{open_y:,.0f}",
                          "-" if not pw else f"{pw['annual']:,.0f}", "-" if not pw else fmt_pct(open_y, pw["annual"]),
                          "-" if not pg else f"{pg['annual']:,.0f}", "-" if not pg else fmt_pct(open_y, pg["annual"]),
                          "-" if np.isnan(o["shaded"]) else f"{o['shaded']:,.0f}", gy])
        csv_rows.append({"table": "production", "face": o["name"], "orientation_tilt_deg": round(o["tilt"], 1), "orientation_azimuth_deg": round(o["az"], 1),
                         "drone_unshaded_kwh_per_kw": round(open_y), "pvwatts_kwh_per_kw": round(pw["annual"]) if pw else None,
                         "pvgis_kwh_per_kw": round(pg["annual"]) if pg else None,
                         "drone_shaded_kwh_per_kw": None if np.isnan(o["shaded"]) else round(o["shaded"]),
                         "google_ac_est_kwh_per_kw": None if gy == "-" else float(gy.replace(",", ""))})
        if o["panels"]:
            hz = np.array([p["horizon"] for p in o["panels"]])
            e = S.hourly_kwh_per_kw(sun, comps, S.unshaded_mask(sun, hz), S.sky_view(hz)).sum(axis=0) * kwp
            m_drone += np.bincount(sun["month"] - 1, weights=e, minlength=12)
            if pw:
                m_pvw += np.array(pw["monthly"]) * o["kw"]
            if pg:
                m_pvg += np.array(pg["monthly"]) * o["kw"]
        if not o["ground"]:
            have_pvw &= pw is not None
            have_pvg &= pg is not None
    roof_kw = sum(o["kw"] for o in orients if not o["ground"])
    if roof_kw:
        monthly["Drone (with shade)"] = m_drone
        if have_pvw:
            monthly["PVWatts (no shade)"] = m_pvw
        if have_pvg:
            monthly["PVGIS (no shade)"] = m_pvg

    # ---- headline table ----
    sp = gb.get("solarPotential", {}) if gb else {}
    fit_main = [p for p in panels if p["facet_i"] in main_fi]
    used_main = [p for p in chosen if p["facet_i"] in main_fi]
    roof_area = sum(facets[i]["poly"].area / max(math.cos(math.radians(facets[i]["tilt"])), 0.1) for i in main_fi)
    g_area = sp.get("wholeRoofStats", {}).get("areaMeters2")
    g_max_kw = sp.get("maxArrayPanelsCount", 0) * gcap if sp else None
    drone_kwh = sum(p["yield"] for p in used_main) * kwp
    g_kwh = float(gcfg.get("yearlyEnergyDcKwh", 0)) * derate if gcfg else None
    g_kw = gcfg.get("panelsCount", 0) * gcap if gcfg else None
    idate = gb.get("imageryDate", {}) if gb else {}
    img_txt = f"{idate.get('year', '?')}-{idate.get('month', 1):02d}-{idate.get('day', 1):02d}" if idate else "-"
    fdate = flight_date()
    pw_sys = sum(m_pvw) if have_pvw and roof_kw else None
    pg_sys = sum(m_pvg) if have_pvg and roof_kw else None
    na = "n/a" if not gb else "-"
    H = [
        ["Imagery date", fdate or "-", img_txt if gb else na, "", "", ""],
        ["Imagery detail", "drone (cm-level)", gb.get("imageryQuality", "-") if gb else na, "", "", ""],
        ["Roof area (sloped)", f"{roof_area * M2_TO_FT2:,.0f} ft²", f"{g_area * M2_TO_FT2:,.0f} ft²" if g_area else na,
         fmt_pct(roof_area, g_area) if g_area else "", "", ""],
        ["Roof faces / segments", str(len(main_fi)), str(len(segs)) if gb else na, "", "", ""],
        ["Most panels that fit", f"{len(fit_main)} ({len(fit_main) * kwp:.1f} kW)",
         f"{sp.get('maxArrayPanelsCount', 0)} ({g_max_kw:.1f} kW)" if gb else na,
         fmt_pct(len(fit_main) * kwp, g_max_kw) if gb else "", "", ""],
        ["Panel size used", f"{S.PANEL_W_M:.2f} x {S.PANEL_L_M:.2f} m, {S.PANEL_WATTS} W",
         f"{sp.get('panelWidthMeters', 0):.2f} x {sp.get('panelHeightMeters', 0):.2f} m, {gcap * 1000:.0f} W" if gb else na, "", "", ""],
        ["System compared", f"{len(used_main) * kwp:.1f} kW", f"{g_kw:.1f} kW" if g_kw else na, "", f"{roof_kw:.1f} kW", f"{roof_kw:.1f} kW"],
        ["Yearly production (AC)", f"{drone_kwh:,.0f} kWh", f"{g_kwh:,.0f} kWh" if g_kwh else na,
         fmt_pct(drone_kwh, g_kwh) if g_kwh else "", f"{pw_sys:,.0f} kWh" if pw_sys else "-", f"{pg_sys:,.0f} kWh" if pg_sys else "-"],
        ["Production per kW", f"{drone_kwh / max(len(used_main) * kwp, 1e-9):,.0f}" if used_main else "-",
         f"{g_kwh / g_kw:,.0f}" if g_kwh and g_kw else na,
         fmt_pct(drone_kwh / max(len(used_main) * kwp, 1e-9), g_kwh / g_kw) if (g_kwh and g_kw and used_main) else "",
         f"{pw_sys / roof_kw:,.0f}" if pw_sys else "-", f"{pg_sys / roof_kw:,.0f}" if pg_sys else "-"],
        ["Best spot sunlight", "", f"{sp.get('maxSunshineHoursPerYear', 0):,.0f} kWh/m²" if gb else na, "", "", ""],
    ]
    best_spot = max((r["drone_sun_best_spot_kwh_m2"] for r in csv_rows if r.get("drone_sun_best_spot_kwh_m2")), default=None)
    if best_spot:
        H[-1][1] = f"{best_spot:,.0f} kWh/m²"
        if gb and sp.get("maxSunshineHoursPerYear"):
            H[-1][3] = fmt_pct(best_spot, float(sp["maxSunshineHoursPerYear"]))

    # ---- explanations ----
    notes = []
    if gb:
        try:
            age = (date.fromisoformat(fdate[:10]) - date(idate["year"], idate.get("month", 1), max(idate.get("day", 1), 1))).days / 365.25 if fdate else None
        except Exception:
            age = None
        if age is not None and age > 0.5:
            notes.append(f"Google's imagery is {age:.1f} years older than the drone flight: trees grow, roofs get "
                         "replaced and additions get built. The drone sees the roof as it is today.")
        if g_area and abs(roof_area - g_area) / roof_area > 0.10:
            notes.append(f"Roof area differs by {fmt_pct(roof_area, g_area)}. Google's segments come from a lower-"
                         "resolution surface model and can merge small faces, drop dormers or include overhanging "
                         "trees; the drone faces are the ones traced or detected in this survey.")
        bad_pitch = [r for r in csv_rows if r.get("google_pitch_deg") is not None
                     and abs(r["google_pitch_deg"] - r["drone_pitch_deg"]) > 3]
        if bad_pitch:
            notes.append("Pitch differs by more than 3° on " + ", ".join(r["face"] for r in bad_pitch) +
                         ". The drone point cloud measures the plane directly; field-verify with a pitch gauge.")
        if unmatched:
            notes.append(f"Google segment(s) {', '.join('G' + str(s['i'] + 1) for s in unmatched)} don't match a drone "
                         "face: usually small roofs (porch, dormer), a face that wasn't traced, or a tree read as roof.")
        if g_max_kw and abs(len(fit_main) * kwp - g_max_kw) / max(g_max_kw, 1e-9) > 0.15:
            notes.append("Panel counts differ because Google uses its own panel size, spacing and edge rules; compare "
                         "kW, and check this report's setback (ROOF_SETBACK_M) against local fire code.")
        notes.append("Google's energy is DC; it's converted to AC with this report's system losses "
                     f"({S.SYSTEM_LOSSES:.0%}) and inverter efficiency ({S.INVERTER_EFF:.0%}) for a fair comparison.")
    else:
        notes.append(f"Google Solar API not used ({g_err}). Set GOOGLE_SOLAR_API_KEY to compare roof geometry and "
                     "panel layouts.")
    for nm, tot in (("PVWatts", pw_sys), ("PVGIS", pg_sys)):
        if tot and roof_kw:
            open_sys = sum(float(S.hourly_kwh_per_kw(sun, S.surface_irradiance(sun, o["tilt"], o["az"])).sum()) * o["kw"]
                           for o in orients if not o["ground"])
            d = (tot - open_sys) / open_sys
            notes.append(f"{nm} gives {abs(d):.0%} {'more' if d > 0 else 'less'} than the drone model without shade: "
                         "that's the difference in weather data and model alone. The shade measured by the drone "
                         f"then takes off {1 - drone_kwh / open_sys:.0%}, which PVWatts and PVGIS don't see."
                         if open_sys else "")
    notes = [n for n in notes if n]

    sources = [f"Drone: {res['weather_src']}; shade from the drone point cloud; {S.SYSTEM_LOSSES:.0%} losses, "
               f"{S.INVERTER_EFF:.0%} inverter.",
               "Google Solar API, Building Insights (developers.google.com/maps/documentation/solar)." if gb else
               "Google Solar API: not used.",
               "NREL PVWatts v8, NSRDB weather, same losses, no shade (pvwatts.nrel.gov)." if have_pvw else "PVWatts: not available.",
               "PVGIS 5.3 PVcalc, satellite weather for the location, same losses, no shade (re.jrc.ec.europa.eu)."
               if have_pvg else "PVGIS: not available."]

    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)
    with PdfPages(OUT_PDF) as pdf:
        summary_page(pdf, H, notes, sources)
        roof_page(pdf, res, segs, gpanels, face_rows)
        if prod_rows:
            production_page(pdf, prod_rows, monthly)
    print(f"Saved comparison CSV to: {OUT_CSV}")
    print(f"Done! Saved comparison report to: {OUT_PDF}")


if __name__ == "__main__":
    main()
