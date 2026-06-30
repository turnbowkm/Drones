import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Roof Face Detection — standalone, no QGIS

    Builds a DSM from a cropped LAZ point cloud, computes slope/aspect,
    encodes 8-direction roof faces + flat, sieves small patches, polygonizes,
    and writes GeoTIFFs + a GPKG + CSV metrics tables to `OUTPUT_DIR`.

    Crop is a **rectangular bounding box**, found automatically from the
    point cloud itself (no `mask_2` / QGIS layer needed). The auto-detect
    step scans for tall structures above local ground and picks the blob
    closest to your expected roof area. Override manually if it picks
    the wrong building.
    """)
    return


@app.cell
def _():
    import csv
    import warnings
    from pathlib import Path

    import numpy as np
    import rasterio
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from scipy.ndimage import (
        gaussian_filter,
        label as scipy_label,
        uniform_filter,
        minimum_filter,
        binary_erosion,
        binary_dilation,
        distance_transform_edt,
    )
    from rasterio.features import shapes as rio_shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape

    warnings.filterwarnings("ignore")
    return (
        Path,
        binary_dilation,
        binary_erosion,
        csv,
        distance_transform_edt,
        from_origin,
        gaussian_filter,
        gpd,
        minimum_filter,
        np,
        plt,
        rasterio,
        rio_shapes,
        scipy_label,
        shape,
        uniform_filter,
    )


@app.cell
def _(mo):
    mo.md("""
    ## Config
    """)
    return


@app.cell
def _():
    # ── EDIT THESE ───────────────────────────────────────────────
    LAZ_PATH = r"C:/Users/Kevin/Downloads/Task-of-2026-06-29T162852896Z-georeferenced_model.laz"
    OUTPUT_DIR = r"C:/Users/Kevin/Downloads/rooftop_output21"

    DSM_RES = 0.05          # meters per pixel
    SMOOTH_SIGMA = 3.0      # gaussian smoothing, in pixels
    FLAT_THRESH = 8.0       # degrees; below this = "flat"
    MIN_FACE_PX = 50        # sieve threshold, pixels
    MIN_FACE_AREA_M2 = 0    # drop polygons smaller than this after polygonize

    CRS = "EPSG:32616"

    # ── Auto bbox detection params ──────────────────────────────
    AUTO_DETECT_BBOX = True       # False = use MANUAL_* bounds below instead
    EXPECTED_ROOF_AREA_M2 = 269   # known/approx roof area, helps pick the right blob
    MIN_HEIGHT_ABOVE_GROUND = 2.0 # meters; structures taller than this are candidates
    DETECT_RES = 1.0              # meters; coarse grid resolution for blob scanning
    BBOX_PAD = 1.0                # meters; pad around the detected blob

    # Manual fallback bounds — only used if AUTO_DETECT_BBOX = False,
    # or as your override if auto-detect picks the wrong blob.
    MANUAL_XMIN = 342562.323
    MANUAL_XMAX = 342710.109
    MANUAL_YMIN = 4180563.038
    MANUAL_YMAX = 4180685.955

    # ── Classification-based speedup ────────────────────────────
    # If True, the final DSM crop only keeps building-classified (ASPRS
    # class 6) points within the bbox, skipping ground/veg noise for speed.
    # Off by default — see markdown above cell 3 for the tradeoff.
    USE_BUILDING_CLASS_FOR_CROP = False
    # ─────────────────────────────────────────────────────────────
    return (
        AUTO_DETECT_BBOX,
        BBOX_PAD,
        CRS,
        DETECT_RES,
        DSM_RES,
        EXPECTED_ROOF_AREA_M2,
        FLAT_THRESH,
        LAZ_PATH,
        MANUAL_XMAX,
        MANUAL_XMIN,
        MANUAL_YMAX,
        MANUAL_YMIN,
        MIN_FACE_AREA_M2,
        MIN_FACE_PX,
        MIN_HEIGHT_ABOVE_GROUND,
        OUTPUT_DIR,
        SMOOTH_SIGMA,
        USE_BUILDING_CLASS_FOR_CROP,
    )


@app.cell
def _(OUTPUT_DIR, Path):
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    metrics = {}  # collects every scalar metric -> metrics_summary.csv at the end
    return (metrics,)


@app.cell
def _(mo):
    mo.md("""
    ## 1. Read LAZ (full extent)
    """)
    return


@app.cell
def _(LAZ_PATH, metrics, np):
    import laspy

    with laspy.open(LAZ_PATH) as _f:
        las = _f.read()

    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)
    print(f"Total points: {len(x):,}")
    print(f"X range: {x.min():.3f} - {x.max():.3f}")
    print(f"Y range: {y.min():.3f} - {y.max():.3f}")
    print(f"Z range: {z.min():.3f} - {z.max():.3f}")
    metrics["total_points"] = len(x)

    classification = np.array(las.classification, dtype=np.uint8)
    return classification, x, y, z


@app.cell
def _(mo):
    mo.md("""
    ## 1b. Check point classification

    ASPRS standard codes worth knowing: 1=unclassified, 2=ground,
    3/4/5=vegetation (low/med/high), 6=building, 9=water, 17/18=bridge/noise.

    Photogrammetry output (WebODM/ODM) is frequently left entirely
    unclassified (all class 1) unless a separate classifier was run —
    if that's the case here, building-point filtering won't help and
    the cells below will fall back to using all points automatically.
    """)
    return


@app.cell
def _(classification, np):
    _classes, _counts = np.unique(classification, return_counts=True)
    print("Classification code counts:")
    for _c, _n in zip(_classes, _counts):
        print(f"  class {_c:>3}: {_n:>12,} pts  ({100 * _n / len(classification):.1f}%)")

    BUILDING_CLASS = 6  # ASPRS standard "Building"
    _building_pts = int((classification == BUILDING_CLASS).sum())
    HAS_BUILDING_CLASS = _building_pts > 1000  # arbitrary sanity floor

    if HAS_BUILDING_CLASS:
        print(f"\nBuilding-classified points found: {_building_pts:,} — will use these to speed up detection/crop.")
    else:
        print(f"\nNo meaningful building classification found (class {BUILDING_CLASS} has {_building_pts:,} pts).")
        print("Falling back to using all points for detection and crop.")
    return BUILDING_CLASS, HAS_BUILDING_CLASS


@app.cell
def _(mo):
    mo.md("""
    ## 2. Auto-detect roof bounding box

    Scans the full point cloud on a coarse grid, estimates local ground
    height with a minimum filter, flags pixels well above ground as
    "structure", then labels connected blobs. The blob whose area is
    closest to `EXPECTED_ROOF_AREA_M2` is selected — this is how a shed
    or garage gets skipped in favor of the actual roof you're after.

    If `AUTO_DETECT_BBOX = False` in the config cell, this is skipped
    and `MANUAL_XMIN/XMAX/YMIN/YMAX` are used instead.
    """)
    return


@app.cell
def _(
    AUTO_DETECT_BBOX,
    BBOX_PAD,
    BUILDING_CLASS,
    DETECT_RES,
    EXPECTED_ROOF_AREA_M2,
    HAS_BUILDING_CLASS,
    MANUAL_XMAX,
    MANUAL_XMIN,
    MANUAL_YMAX,
    MANUAL_YMIN,
    MIN_HEIGHT_ABOVE_GROUND,
    binary_dilation,
    binary_erosion,
    classification,
    minimum_filter,
    np,
    scipy_label,
    x,
    y,
    z,
):
    if not AUTO_DETECT_BBOX:
        CROP_XMIN, CROP_XMAX = MANUAL_XMIN, MANUAL_XMAX
        CROP_YMIN, CROP_YMAX = MANUAL_YMIN, MANUAL_YMAX
        print("Auto-detect disabled — using manual bounds:")
        print(f"  x=[{CROP_XMIN:.3f},{CROP_XMAX:.3f}] y=[{CROP_YMIN:.3f},{CROP_YMAX:.3f}]")
    elif HAS_BUILDING_CLASS:
        # Fast path: classifier already found the buildings, just rasterize
        # those points directly — skips the ground-estimation/height-filter
        # work entirely, and only ever touches the building-classified subset.
        _bmask = classification == BUILDING_CLASS
        _xb, _yb = x[_bmask], y[_bmask]
        print(f"Using {len(_xb):,} building-classified points for blob scan "
              f"(of {len(x):,} total, {100 * len(_xb) / len(x):.1f}%)")

        _x_min, _x_max = _xb.min(), _xb.max()
        _y_min, _y_max = _yb.min(), _yb.max()
        _n_cols = int(np.ceil((_x_max - _x_min) / DETECT_RES)) + 1
        _n_rows = int(np.ceil((_y_max - _y_min) / DETECT_RES)) + 1

        _col_idx = np.clip(np.floor((_xb - _x_min) / DETECT_RES).astype(np.int32), 0, _n_cols - 1)
        _row_idx = np.clip(np.floor((_y_max - _yb) / DETECT_RES).astype(np.int32), 0, _n_rows - 1)
        _flat_idx = _row_idx * _n_cols + _col_idx

        structure_mask = np.zeros(_n_rows * _n_cols, dtype=bool)
        structure_mask[np.unique(_flat_idx)] = True
        structure_mask = structure_mask.reshape(_n_rows, _n_cols)
        structure_mask = binary_dilation(structure_mask, iterations=1)

        lbl, n_blobs = scipy_label(structure_mask)
        print(f"Structure blobs found (from building class): {n_blobs}")
    else:
        _x_min, _x_max = x.min(), x.max()
        _y_min, _y_max = y.min(), y.max()
        _n_cols = int(np.ceil((_x_max - _x_min) / DETECT_RES)) + 1
        _n_rows = int(np.ceil((_y_max - _y_min) / DETECT_RES)) + 1

        _col_idx = np.clip(np.floor((x - _x_min) / DETECT_RES).astype(np.int32), 0, _n_cols - 1)
        _row_idx = np.clip(np.floor((_y_max - y) / DETECT_RES).astype(np.int32), 0, _n_rows - 1)
        _flat_idx = _row_idx * _n_cols + _col_idx

        # max-Z (coarse DSM) and min-Z per cell, via one combined sort
        _order = np.lexsort((z, _flat_idx))
        _flat_sorted = _flat_idx[_order]
        _z_sorted = z[_order]

        _dsm_flat = np.full(_n_rows * _n_cols, np.nan, dtype=np.float32)
        _uniq_cells, _last_pos = np.unique(_flat_sorted[::-1], return_index=True)
        _last_pos = (len(_flat_sorted) - 1) - _last_pos
        _dsm_flat[_uniq_cells] = _z_sorted[_last_pos]
        dsm_coarse = _dsm_flat.reshape(_n_rows, _n_cols)

        _min_flat = np.full(_n_rows * _n_cols, np.nan, dtype=np.float32)
        _first_cells, _first_pos = np.unique(_flat_sorted, return_index=True)
        _min_flat[_first_cells] = _z_sorted[_first_pos]
        dsm_min_coarse = _min_flat.reshape(_n_rows, _n_cols)

        # local ground estimate via large-window minimum filter on the min-Z surface
        _valid = ~np.isnan(dsm_min_coarse)
        _filled_min = np.where(_valid, dsm_min_coarse, np.nanmedian(dsm_min_coarse))
        ground_est = minimum_filter(_filled_min, size=31)

        height_above_ground = dsm_coarse - ground_est
        height_above_ground[np.isnan(dsm_coarse)] = 0

        structure_mask = height_above_ground > MIN_HEIGHT_ABOVE_GROUND
        structure_mask = binary_erosion(structure_mask, iterations=1)
        structure_mask = binary_dilation(structure_mask, iterations=1)

        lbl, n_blobs = scipy_label(structure_mask)
        print(f"Structure blobs found (height-above-ground fallback): {n_blobs}")

    if AUTO_DETECT_BBOX:
        # Shared blob -> bbox candidate logic for both the building-class
        # fast path and the height-above-ground fallback above.
        candidates = []
        for _blob_id in range(1, n_blobs + 1):
            _blob_pix = (lbl == _blob_id)
            _npix = int(_blob_pix.sum())
            _area_m2 = _npix * DETECT_RES * DETECT_RES
            _rows_b, _cols_b = np.where(_blob_pix)
            _bx0 = _x_min + _cols_b.min() * DETECT_RES
            _bx1 = _x_min + (_cols_b.max() + 1) * DETECT_RES
            _by1 = _y_max - _rows_b.min() * DETECT_RES
            _by0 = _y_max - (_rows_b.max() + 1) * DETECT_RES
            candidates.append(dict(blob_id=_blob_id, area_m2=_area_m2,
                                    xmin=_bx0, xmax=_bx1, ymin=_by0, ymax=_by1))

        candidates.sort(key=lambda c: -c["area_m2"])
        print("\nCandidate structures (sorted by area):")
        for _c in candidates:
            print(f"  blob {_c['blob_id']:>2}: area={_c['area_m2']:>8.1f} m2  "
                  f"x=[{_c['xmin']:.2f},{_c['xmax']:.2f}] y=[{_c['ymin']:.2f},{_c['ymax']:.2f}]")

        if not candidates:
            raise ValueError(
                "No structures detected — lower MIN_HEIGHT_ABOVE_GROUND (fallback "
                "path) or check that BUILDING_CLASS is correct, or set "
                "AUTO_DETECT_BBOX=False and use manual bounds."
            )

        if EXPECTED_ROOF_AREA_M2:
            best = min(candidates, key=lambda c: abs(c["area_m2"] - EXPECTED_ROOF_AREA_M2))
        else:
            best = candidates[0]

        print(f"\nSELECTED: blob {best['blob_id']}, area={best['area_m2']:.1f} m2 "
              f"(closest match to expected {EXPECTED_ROOF_AREA_M2} m2)")

        CROP_XMIN = best["xmin"] - BBOX_PAD
        CROP_XMAX = best["xmax"] + BBOX_PAD
        CROP_YMIN = best["ymin"] - BBOX_PAD
        CROP_YMAX = best["ymax"] + BBOX_PAD
        print(f"  Auto bbox (+{BBOX_PAD}m pad): x=[{CROP_XMIN:.3f},{CROP_XMAX:.3f}] "
              f"y=[{CROP_YMIN:.3f},{CROP_YMAX:.3f}]")
        print(
            "\n  If this picked the wrong building, set AUTO_DETECT_BBOX=False "
            "in the config cell and fill in MANUAL_XMIN/XMAX/YMIN/YMAX instead, "
            "or adjust EXPECTED_ROOF_AREA_M2 / MIN_HEIGHT_ABOVE_GROUND and re-run."
        )
    return CROP_XMAX, CROP_XMIN, CROP_YMAX, CROP_YMIN


@app.cell
def _(mo):
    mo.md("""
    ## 3. Crop to roof bbox

    By default this keeps **all** points inside the bbox (building-classified
    or not), since the classifier may miss eave overhangs, ridge caps, or
    edge points — and a DSM built from a slightly-too-narrow point set
    will quietly undercount roof area / face geometry at the edges.

    Set `USE_BUILDING_CLASS_FOR_CROP = True` in the config cell only if
    you've confirmed the classification is clean and tight around the
    roof and want the extra speed from skipping ground/veg noise inside
    the bbox.
    """)
    return


@app.cell
def _(
    BUILDING_CLASS,
    CROP_XMAX,
    CROP_XMIN,
    CROP_YMAX,
    CROP_YMIN,
    HAS_BUILDING_CLASS,
    USE_BUILDING_CLASS_FOR_CROP,
    classification,
    metrics,
    x,
    y,
    z,
):
    crop = (
        (x >= CROP_XMIN) & (x <= CROP_XMAX) &
        (y >= CROP_YMIN) & (y <= CROP_YMAX)
    )

    if USE_BUILDING_CLASS_FOR_CROP and HAS_BUILDING_CLASS:
        crop = crop & (classification == BUILDING_CLASS)
        print("Crop filtered to building-classified points only.")

    xr, yr, zr = x[crop], y[crop], z[crop]
    print(f"Points in roof crop: {len(xr):,}")
    print(f"Z range: {zr.min():.4f} - {zr.max():.4f} m")
    metrics["points_in_crop"] = len(xr)
    metrics["z_min_crop_m"] = round(float(zr.min()), 4)
    metrics["z_max_crop_m"] = round(float(zr.max()), 4)

    if len(xr) == 0:
        raise ValueError("No points in crop area — widen CROP_XMIN/XMAX/YMIN/YMAX")
    return crop, xr, yr, zr


@app.cell
def _(mo):
    mo.md("""
    ## 2. Build DSM
    """)
    return


@app.cell
def _(DSM_RES, np, xr, yr, zr):
    x_min, x_max = xr.min(), xr.max()
    y_min, y_max = yr.min(), yr.max()
    n_cols = int(np.ceil((x_max - x_min) / DSM_RES)) + 1
    n_rows = int(np.ceil((y_max - y_min) / DSM_RES)) + 1
    print(f"Grid: {n_rows} rows x {n_cols} cols = {n_rows * n_cols:,} pixels")

    col_idx = np.clip(np.floor((xr - x_min) / DSM_RES).astype(np.int32), 0, n_cols - 1)
    row_idx = np.clip(np.floor((y_max - yr) / DSM_RES).astype(np.int32), 0, n_rows - 1)
    flat_idx = row_idx * n_cols + col_idx

    order = np.lexsort((zr, flat_idx))
    flat_sorted = flat_idx[order]
    z_sorted = zr[order]

    dsm_flat = np.full(n_rows * n_cols, np.nan, dtype=np.float32)
    unique_cells, last_idx = np.unique(flat_sorted[::-1], return_index=True)
    last_idx = (len(flat_sorted) - 1) - last_idx
    dsm_flat[unique_cells] = z_sorted[last_idx].astype(np.float32)
    dsm = dsm_flat.reshape(n_rows, n_cols)
    return dsm, n_cols, n_rows, x_max, x_min, y_max, y_min


@app.cell
def _(mo):
    mo.md("""
    ## Building height above ground
    """)
    return


@app.cell
def _(
    CROP_XMAX,
    CROP_XMIN,
    CROP_YMAX,
    CROP_YMIN,
    crop,
    dsm,
    metrics,
    np,
    x,
    y,
    z,
):
    BUFFER = 5.0  # meters outside the roof crop to sample ground
    ground_mask = (
        (x >= CROP_XMIN - BUFFER) & (x <= CROP_XMAX + BUFFER) &
        (y >= CROP_YMIN - BUFFER) & (y <= CROP_YMAX + BUFFER) &
        ~crop
    )
    zg = z[ground_mask]
    print(f"Ground sample points: {len(zg):,}")
    metrics["ground_sample_points"] = len(zg)

    if len(zg) > 10:
        ground_elev = float(np.percentile(zg, 10))
        roof_max = float(np.nanmax(dsm))
        bldg_height = roof_max - ground_elev
        eave_height = float(np.nanmin(dsm)) - ground_elev
        ridge_height = float(np.nanmax(dsm)) - ground_elev
        print(f"Ground elevation (10th pct)  : {ground_elev:.3f} m")
        print(f"Max roof elevation           : {roof_max:.3f} m")
        print(f"Eave height above ground     : {eave_height:.2f} m")
        print(f"Ridge height above ground    : {ridge_height:.2f} m")
        print(f"Building height (max roof)   : {bldg_height:.2f} m")
    else:
        print("Not enough ground points in buffer — increase BUFFER")
        ground_elev = np.nan
        bldg_height = np.nan
        eave_height = np.nan
        ridge_height = np.nan

    metrics["ground_elev_m_asl"] = round(ground_elev, 3) if not np.isnan(ground_elev) else None
    metrics["eave_height_m_agl"] = round(eave_height, 2) if not np.isnan(eave_height) else None
    metrics["ridge_height_m_agl"] = round(ridge_height, 2) if not np.isnan(ridge_height) else None
    metrics["building_height_m_agl"] = round(bldg_height, 2) if not np.isnan(bldg_height) else None
    return bldg_height, eave_height, ground_elev, ridge_height


@app.cell
def _(distance_transform_edt, dsm, metrics, np):
    # Fill NaN gaps
    nan_mask = np.isnan(dsm)
    if nan_mask.any():
        idx = distance_transform_edt(nan_mask, return_distances=False, return_indices=True)
        filled = dsm[tuple(idx)]
        dsm[nan_mask] = filled[nan_mask]

    n_unique = len(np.unique(dsm))
    print(f"Unique Z values: {n_unique:,}  (needs >> 20)")
    print(f"Z range: {np.nanmin(dsm):.4f} - {np.nanmax(dsm):.4f} m")
    if n_unique < 20:
        print("WARNING: Very few unique Z values — DSM may be integer-quantized")

    metrics["dsm_unique_z_values"] = n_unique
    metrics["dsm_z_min_m"] = round(float(np.nanmin(dsm)), 4)
    metrics["dsm_z_max_m"] = round(float(np.nanmax(dsm)), 4)
    return


@app.cell
def _(CRS, DSM_RES, OUTPUT_DIR, Path, from_origin, np, rasterio, x_min, y_max):
    transform = from_origin(x_min, y_max, DSM_RES, DSM_RES)

    def save_tif(arr, fname, dtype="float32", nodata=np.nan):
        p = str(Path(OUTPUT_DIR) / fname)
        with rasterio.open(
            p, "w", driver="GTiff",
            height=arr.shape[0], width=arr.shape[1],
            count=1, dtype=dtype, crs=CRS,
            transform=transform, nodata=nodata,
        ) as dst:
            dst.write(arr.astype(dtype), 1)
        return p

    return save_tif, transform


@app.cell
def _(dsm, save_tif):
    dsm_path = save_tif(dsm, "dsm_roof.tif")
    print(f"Saved: {dsm_path}")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Smooth
    """)
    return


@app.cell
def _(DSM_RES, SMOOTH_SIGMA, dsm, gaussian_filter, np):
    valid = ~np.isnan(dsm)
    fill_val = float(np.nanmean(dsm))
    arr = np.where(valid, dsm, fill_val).astype(np.float64)
    smoothed = gaussian_filter(arr, sigma=SMOOTH_SIGMA).astype(np.float32)
    smoothed[~valid] = np.nan
    print(f"Smoothed (sigma={SMOOTH_SIGMA} px = {SMOOTH_SIGMA * DSM_RES * 100:.0f} cm)")
    return (smoothed,)


@app.cell
def _(mo):
    mo.md("""
    ## 4. Slope + Aspect
    """)
    return


@app.cell
def _(np):
    def slope_aspect(elev, cs):
        z2 = np.where(np.isnan(elev), 0.0, elev.astype(np.float64))
        pad = np.pad(z2, 1, mode="edge")
        a = pad[:-2, :-2]; b = pad[:-2, 1:-1]; c = pad[:-2, 2:]
        d = pad[1:-1, :-2];                     f = pad[1:-1, 2:]
        g = pad[2:, :-2]; h = pad[2:, 1:-1]; i = pad[2:, 2:]
        dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * cs)
        dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * cs)
        slp = np.degrees(np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))).astype(np.float32)
        asp = ((90.0 - np.degrees(np.arctan2(-dzdy, dzdx))) % 360.0).astype(np.float32)
        nm = np.isnan(elev)
        slp[nm] = np.nan
        asp[nm] = np.nan
        return slp, asp

    return (slope_aspect,)


@app.cell
def _(DSM_RES, metrics, np, save_tif, slope_aspect, smoothed):
    slope_arr, aspect_arr = slope_aspect(smoothed, DSM_RES)

    sv = slope_arr[~np.isnan(slope_arr)]
    print("Slope distribution:")
    for _thr in [2, 5, 10, 15, 20, 30, 45]:
        _pct = float(np.mean(sv < _thr) * 100)
        print(f"  < {_thr:>2}: {_pct:.1f}%")
        metrics[f"slope_pct_lt_{_thr}deg"] = round(_pct, 1)

    metrics["slope_mean_deg"] = round(float(np.mean(sv)), 2)
    metrics["slope_median_deg"] = round(float(np.median(sv)), 2)

    slope_path = save_tif(slope_arr, "slope_roof.tif")
    aspect_path = save_tif(aspect_arr, "aspect_roof.tif")
    return aspect_arr, slope_arr


@app.cell
def _(mo):
    mo.md("""
    ## 5. Encode faces, majority filter, sieve
    """)
    return


@app.cell
def _(FLAT_THRESH, aspect_arr, n_cols, n_rows, np, slope_arr):
    nm2 = np.isnan(slope_arr)
    sloped = (~nm2) & (slope_arr >= FLAT_THRESH)
    flat = (~nm2) & (slope_arr < FLAT_THRESH)
    a = aspect_arr

    enc = np.zeros((n_rows, n_cols), dtype=np.uint8)
    enc[flat] = 9
    enc[sloped & ((a >= 337.5) | (a < 22.5))] = 1
    enc[sloped & (a >= 22.5) & (a < 67.5)] = 2
    enc[sloped & (a >= 67.5) & (a < 112.5)] = 3
    enc[sloped & (a >= 112.5) & (a < 157.5)] = 4
    enc[sloped & (a >= 157.5) & (a < 202.5)] = 5
    enc[sloped & (a >= 202.5) & (a < 247.5)] = 6
    enc[sloped & (a >= 247.5) & (a < 292.5)] = 7
    enc[sloped & (a >= 292.5) & (a < 337.5)] = 8

    CLASS_LABELS = {1: "N", 2: "NE", 3: "E", 4: "SE", 5: "S", 6: "SW", 7: "W", 8: "NW", 9: "Flat"}
    print("Raw class counts:")
    for _cls in range(1, 10):
        _cnt = int((enc == _cls).sum())
        print(f"  Class {_cls} ({CLASS_LABELS[_cls]:>4}): {_cnt:>8,} px")
    return CLASS_LABELS, enc, nm2


@app.cell
def _(uniform_filter):
    def fast_majority(arr, nodata_mask, size=5):
        import numpy as np
        result = np.zeros_like(arr)
        best = np.zeros(arr.shape, dtype=np.float32)
        for cls in range(1, 10):
            score = uniform_filter((arr == cls).astype(np.float32), size=size)
            mask = score > best
            result[mask] = cls
            best[mask] = score[mask]
        result[nodata_mask] = 0
        return result.astype(np.uint8)

    return (fast_majority,)


@app.cell
def _(CLASS_LABELS, MIN_FACE_PX, enc, fast_majority, nm2, np, scipy_label):
    maj = fast_majority(enc, nm2, size=5)

    sieved = maj.copy()
    for _cls in range(1, 10):
        _lbl, _ = scipy_label(maj == _cls)
        if _lbl.max() == 0:
            continue
        _sizes = np.bincount(_lbl.ravel())
        _sizes[0] = MIN_FACE_PX + 1
        _too_small = _sizes < MIN_FACE_PX
        _remove = _too_small[_lbl] & (_lbl > 0)
        sieved[_remove] = 0

    sieved = fast_majority(sieved, nm2, size=7)
    sieved[nm2] = 0

    print("Post-sieve counts:")
    surviving = []
    for _cls in range(1, 10):
        _cnt = int((sieved == _cls).sum())
        if _cnt > 0:
            print(f"  Class {_cls} ({CLASS_LABELS[_cls]:>4}): {_cnt:>8,} px")
            surviving.append(_cls)
    return sieved, surviving


@app.cell
def _(save_tif, sieved):
    sieved_path = save_tif(sieved, "face_sieved_roof.tif", dtype="uint8", nodata=0)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. Polygonize
    """)
    return


@app.cell
def _(
    CLASS_LABELS,
    CRS,
    MIN_FACE_AREA_M2,
    OUTPUT_DIR,
    Path,
    gpd,
    metrics,
    rio_shapes,
    shape,
    sieved,
    surviving,
    transform,
):


    polys = []
    for _cls_val in surviving:
        binary = (sieved == _cls_val).astype("uint8")
        for geom, val in rio_shapes(binary, mask=binary, transform=transform):
            if val == 1:
                polys.append({
                    "face_class": int(_cls_val),
                    "face_label": CLASS_LABELS[_cls_val],
                    "geometry": shape(geom),
                })

    print(f"Polygons: {len(polys)}")
    metrics["n_face_polygons_raw"] = len(polys)

    face_rows = []
    gdf = None
    out_gpkg = None

    if not polys:
        print("No polygons — check post-sieve counts above.")
        print("Try lowering MIN_FACE_PX or FLAT_THRESH.")
        metrics["n_faces_final"] = 0
        metrics["total_roof_area_m2"] = 0
    else:
        gdf = gpd.GeoDataFrame(polys, crs=CRS)
        gdf["area_m2"] = gdf.geometry.area.round(2)
        gdf = gdf[gdf["area_m2"] >= MIN_FACE_AREA_M2].reset_index(drop=True)
        print(f"After area filter (>={MIN_FACE_AREA_M2} m2): {len(gdf)} faces")

        out_gpkg = str(Path(OUTPUT_DIR) / "roof_faces.gpkg")
        gdf.to_file(out_gpkg, driver="GPKG")

        centroids = gdf.geometry.centroid
        for _i, _row in gdf.sort_values("face_class").iterrows():
            face_rows.append({
                "face_id": _i,
                "face_label": _row.face_label,
                "face_class": _row.face_class,
                "area_m2": _row.area_m2,
                "centroid_x": round(centroids.loc[_i].x, 3),
                "centroid_y": round(centroids.loc[_i].y, 3),
            })

        metrics["n_faces_final"] = len(gdf)
        metrics["total_roof_area_m2"] = round(float(gdf["area_m2"].sum()), 2)
    return face_rows, gdf, out_gpkg


@app.cell
def _(mo):
    mo.md("""
    ## 7. Ridge and valley detection

    Finds the linear features where two roof faces meet, by walking the
    shared boundary between adjacent face-class regions in `sieved` and
    checking the underlying DSM at each boundary pixel:

    - **Ridge**: boundary pixel is a local elevation *high* relative to
      its neighborhood — a peak line, typically where two faces slope
      away from each other (e.g. N face meets S face at the roof's apex).
    - **Valley**: boundary pixel is a local elevation *low* — a drainage
      line, typically where two faces slope toward each other.
    - **Hip**: boundary between two non-opposing faces (e.g. E meets S)
      that isn't a clear local high or low — still a real roof edge,
      reported separately from ridge/valley.

    Each contiguous boundary segment between the *same pair* of face
    classes becomes one line; count and length (in meters) are computed
    per line and as direction-pair totals.
    """)
    return


@app.cell
def _():
    # ── Ridge/valley detection params ───────────────────────────
    RV_NEIGHBORHOOD_PX = 5   # window size (px) for local high/low test
    RV_MIN_RELIEF_M = 0.03   # meters; boundary pixel must differ from
                              # neighborhood mean by at least this much to
                              # count as a peak/trough rather than "hip"
    RV_MIN_LINE_PX = 4       # drop traced lines shorter than this (noise)
    # ─────────────────────────────────────────────────────────────
    return RV_MIN_LINE_PX, RV_MIN_RELIEF_M, RV_NEIGHBORHOOD_PX


@app.cell
def _(
    CLASS_LABELS,
    DSM_RES,
    RV_MIN_LINE_PX,
    RV_MIN_RELIEF_M,
    RV_NEIGHBORHOOD_PX,
    np,
    scipy_label,
    sieved,
    smoothed,
    uniform_filter,
):
    # ── Step 1: find boundary pixels between two *different* non-zero,
    #    non-flat face classes (4-connectivity) ─────────────────────
    FLAT_CLASS = 9
    _s = sieved
    _valid_face = (_s != 0) & (_s != FLAT_CLASS)

    # Edge-padded neighbor lookup (NOT np.roll — np.roll wraps around the
    # array edges and falsely flags top/bottom/left/right border pixels as
    # boundaries between unrelated, non-adjacent regions of the raster).
    _pad = np.pad(_s, 1, mode="edge")
    _up    = _pad[:-2, 1:-1]
    _down  = _pad[2:, 1:-1]
    _left  = _pad[1:-1, :-2]
    _right = _pad[1:-1, 2:]

    def _pair_boundary(a, b):
        # boundary pixels where this cell is class a and a 4-neighbor is class b
        return (
            (_s == a) & _valid_face &
            (((_up == b) & (_up != 0)) | ((_down == b) & (_down != 0)) |
             ((_left == b) & (_left != 0)) | ((_right == b) & (_right != 0)))
        )

    # All unique unordered class pairs present as neighbors
    present_classes = sorted(c for c in np.unique(_s) if c not in (0, FLAT_CLASS))
    class_pairs = []
    for _i, _ca in enumerate(present_classes):
        for _cb in present_classes[_i + 1:]:
            _bnd = _pair_boundary(_ca, _cb) | _pair_boundary(_cb, _ca)
            if _bnd.any():
                class_pairs.append((_ca, _cb, _bnd))

    print(f"Face-class pairs with shared boundary: {len(class_pairs)}")
    for _ca, _cb, _bnd in class_pairs:
        print(f"  {CLASS_LABELS[_ca]:>4} <-> {CLASS_LABELS[_cb]:<4}: {int(_bnd.sum()):>6,} boundary px")

    # ── Step 2: classify each boundary pixel as ridge / valley / hip
    #    using local relief on the smoothed DSM ─────────────────────
    _nan_fill = np.where(np.isnan(smoothed), np.nanmean(smoothed), smoothed)
    _local_mean = uniform_filter(_nan_fill, size=RV_NEIGHBORHOOD_PX)
    _relief = _nan_fill - _local_mean  # + = locally high, - = locally low

    OPPOSING = {1: 5, 5: 1, 2: 6, 6: 2, 3: 7, 7: 3, 4: 8, 8: 4}  # N-S, NE-SW, E-W, SE-NW

    rv_lines = []        # one row per traced line: type, classes, length_m, n_px
    rv_pixel_coords = {}  # line_id -> (rows, cols) arrays, for mapping only
    _line_id = 0

    for _ca, _cb, _bnd_mask in class_pairs:
        _is_opposing = OPPOSING.get(_ca) == _cb
        _relief_here = _relief[_bnd_mask]
        _mean_relief = float(np.mean(_relief_here)) if _relief_here.size else 0.0

        if _mean_relief > RV_MIN_RELIEF_M:
            _feature_type = "ridge"
        elif _mean_relief < -RV_MIN_RELIEF_M:
            _feature_type = "valley"
        else:
            _feature_type = "hip"

        # Trace into connected line segments within this class-pair boundary
        _lbl, _n_segs = scipy_label(_bnd_mask, structure=np.ones((3, 3)))
        for _seg_id in range(1, _n_segs + 1):
            _seg_mask = _lbl == _seg_id
            _npix = int(_seg_mask.sum())
            if _npix < RV_MIN_LINE_PX:
                continue

            # Approximate line length: pixel count along a thin boundary
            # strip approximates centerline length at this resolution
            _length_m = _npix * DSM_RES

            _rows_l, _cols_l = np.where(_seg_mask)
            _line_id += 1
            rv_lines.append({
                "line_id": _line_id,
                "feature_type": _feature_type,
                "face_a": CLASS_LABELS[_ca],
                "face_b": CLASS_LABELS[_cb],
                "opposing_faces": _is_opposing,
                "n_px": _npix,
                "length_m": round(_length_m, 2),
                "mean_relief_m": round(_mean_relief, 3),
                "centroid_row": float(_rows_l.mean()),
                "centroid_col": float(_cols_l.mean()),
            })
            rv_pixel_coords[_line_id] = (_rows_l, _cols_l)

    print(f"\nTraced lines (>= {RV_MIN_LINE_PX} px): {len(rv_lines)}")
    return rv_lines, rv_pixel_coords


@app.cell
def _(rv_lines):
    import pandas as pd

    rv_df = pd.DataFrame(rv_lines)
    if len(rv_df) > 0:
        rv_df = rv_df.sort_values(["feature_type", "length_m"], ascending=[True, False]).reset_index(drop=True)
    return (rv_df,)


@app.cell
def _(mo, rv_df):
    if len(rv_df) > 0:
        _summary = (
            rv_df.groupby("feature_type")
            .agg(count=("line_id", "count"), total_length_m=("length_m", "sum"))
            .round(2)
        )
        mo.md(
            f"""
            ### Ridge / valley / hip summary

            {_summary.to_markdown()}
            """
        )
    else:
        mo.md("No ridge/valley/hip lines detected — check face-class boundaries above.")
    return


@app.cell
def _(rv_df):
    rv_df
    return


@app.cell
def _(OUTPUT_DIR, Path, rv_df):
    rv_csv = Path(OUTPUT_DIR) / "ridges_valleys.csv"
    rv_df.to_csv(rv_csv, index=False)
    print(f"Saved: {rv_csv}")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Summary
    """)
    return


@app.cell
def _(
    bldg_height,
    eave_height,
    face_rows,
    gdf,
    ground_elev,
    metrics,
    out_gpkg,
    ridge_height,
    rv_df,
):
    if gdf is not None and len(gdf) > 0:
        print("=" * 50)
        print("ROOF FACE SUMMARY")
        print("=" * 50)
        print(f"  {'Label':<8}  {'Class':>5}  {'Area m2':>10}")
        print(f"  {'-' * 8}  {'-' * 5}  {'-' * 10}")
        for _r in face_rows:
            print(f"  {_r['face_label']:<8}  {_r['face_class']:>5}  {_r['area_m2']:>10.1f}")
        print(f"\n  TOTAL FACES : {len(gdf)}")
        print(f"  Output      : {out_gpkg}")
        print("=" * 50)
        print(f"  Ground elev      : {ground_elev:.3f} m ASL")
        print(f"  Eave height      : {eave_height:.2f} m AGL")
        print(f"  Ridge height     : {ridge_height:.2f} m AGL")
        print(f"  Building height  : {bldg_height:.2f} m AGL")
        print("=" * 50)

        if len(rv_df) > 0:
            print("RIDGE / VALLEY / HIP SUMMARY")
            print("=" * 50)
            for _ftype in ["ridge", "valley", "hip"]:
                _sub = rv_df[rv_df["feature_type"] == _ftype]
                _count = len(_sub)
                _total_len = float(_sub["length_m"].sum()) if _count else 0.0
                print(f"  {_ftype.capitalize():<8}: count={_count:>3}   total length={_total_len:>8.2f} m")
                metrics[f"{_ftype}_count"] = _count
                metrics[f"{_ftype}_total_length_m"] = round(_total_len, 2)
        else:
            print("No ridge/valley/hip lines detected.")
            for _ftype in ["ridge", "valley", "hip"]:
                metrics[f"{_ftype}_count"] = 0
                metrics[f"{_ftype}_total_length_m"] = 0.0
    return


@app.cell
def _(mo):
    mo.md("""
    ## Maps

    Quick-look raster/vector maps in the roof's local projected
    coordinates (meters, not a basemap) — useful for QA: you can see
    directly where the DSM has gaps, whether the slope/aspect
    classification looks right, and whether the final face polygons
    line up with the visible roof structure.
    """)
    return


@app.cell
def _(dsm, plt, x_max, x_min, y_max, y_min):
    _fig, _ax = plt.subplots(figsize=(7, 6))
    _im = _ax.imshow(
        dsm,
        cmap="terrain",
        extent=[x_min, x_max, y_min, y_max],
        origin="upper",
    )
    _ax.set_title("DSM — roof crop (elevation, m)")
    _ax.set_xlabel("X (m, EPSG:32616)")
    _ax.set_ylabel("Y (m, EPSG:32616)")
    _ax.set_aspect("equal")
    plt.colorbar(_im, ax=_ax, label="Elevation (m)", shrink=0.8)
    plt.tight_layout()
    dsm_fig = _fig
    dsm_fig
    return (dsm_fig,)


@app.cell
def _(plt, slope_arr, x_max, x_min, y_max, y_min):
    _fig, _ax = plt.subplots(figsize=(7, 6))
    _im = _ax.imshow(
        slope_arr,
        cmap="YlOrRd",
        vmin=0,
        vmax=45,
        extent=[x_min, x_max, y_min, y_max],
        origin="upper",
    )
    _ax.set_title("Slope (degrees)")
    _ax.set_xlabel("X (m, EPSG:32616)")
    _ax.set_ylabel("Y (m, EPSG:32616)")
    _ax.set_aspect("equal")
    plt.colorbar(_im, ax=_ax, label="Slope (deg)", shrink=0.8)
    plt.tight_layout()
    slope_fig = _fig
    slope_fig
    return (slope_fig,)


@app.cell
def _(aspect_arr, np, plt, x_max, x_min, y_max, y_min):
    # Circular colormap (hsv) so compass directions wrap correctly at 0/360
    _aspect_masked = np.ma.masked_invalid(aspect_arr)
    _fig, _ax = plt.subplots(figsize=(7, 6))
    _im = _ax.imshow(
        _aspect_masked,
        cmap="hsv",
        vmin=0,
        vmax=360,
        extent=[x_min, x_max, y_min, y_max],
        origin="upper",
    )
    _ax.set_title("Aspect (compass direction, deg)")
    _ax.set_xlabel("X (m, EPSG:32616)")
    _ax.set_ylabel("Y (m, EPSG:32616)")
    _ax.set_aspect("equal")
    _cbar = plt.colorbar(_im, ax=_ax, label="Aspect (deg, 0=N)", shrink=0.8)
    _cbar.set_ticks([0, 90, 180, 270, 360])
    _cbar.set_ticklabels(["N", "E", "S", "W", "N"])
    plt.tight_layout()
    aspect_fig = _fig
    aspect_fig
    return (aspect_fig,)


@app.cell
def _(gdf, plt):
    # 8 compass directions + flat, fixed colors so the legend is consistent run-to-run
    _face_colors = {
        "N": "#4477AA", "NE": "#66CCEE", "E": "#228833", "SE": "#CCBB44",
        "S": "#EE6677", "SW": "#AA3377", "W": "#BBBBBB", "NW": "#000000",
        "Flat": "#DDDDDD",
    }

    if gdf is not None and len(gdf) > 0:
        _fig, _ax = plt.subplots(figsize=(7, 6))
        for _label in gdf["face_label"].unique():
            _sub = gdf[gdf["face_label"] == _label]
            _sub.plot(
                ax=_ax,
                color=_face_colors.get(_label, "#999999"),
                edgecolor="black",
                linewidth=0.5,
                label=f"{_label} ({_sub['area_m2'].sum():.0f} m2)",
            )
        _ax.set_title("Roof faces by direction")
        _ax.set_xlabel("X (m, EPSG:32616)")
        _ax.set_ylabel("Y (m, EPSG:32616)")
        _ax.set_aspect("equal")
        _ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        plt.tight_layout()
        faces_fig = _fig
    else:
        faces_fig = None
        print("No face polygons to map — see polygonize step above.")
    faces_fig
    return (faces_fig,)


@app.cell
def _(gdf, plt, rv_df, rv_pixel_coords, transform):
    _ftype_colors = {"ridge": "#D62728", "valley": "#1F77B4", "hip": "#888888"}
    _ftype_zorder = {"ridge": 3, "valley": 3, "hip": 2}

    if len(rv_df) > 0:
        _fig, _ax = plt.subplots(figsize=(7, 6))

        # Faces as a light grey backdrop for spatial context
        if gdf is not None and len(gdf) > 0:
            gdf.plot(ax=_ax, color="#F0F0F0", edgecolor="#BBBBBB", linewidth=0.4, zorder=1)

        _seen_types = set()
        for _row in rv_df.itertuples():
            _rows_l, _cols_l = rv_pixel_coords[_row.line_id]
            # pixel (row,col) -> world (x,y) via the raster affine transform
            _xs, _ys = transform * (_cols_l + 0.5, _rows_l + 0.5)
            _label = _row.feature_type if _row.feature_type not in _seen_types else None
            _seen_types.add(_row.feature_type)
            _ax.scatter(
                _xs, _ys,
                s=6,
                color=_ftype_colors.get(_row.feature_type, "#000000"),
                zorder=_ftype_zorder.get(_row.feature_type, 2),
                label=_label,
            )

        _ax.set_title("Ridges, valleys, and hips")
        _ax.set_xlabel("X (m, EPSG:32616)")
        _ax.set_ylabel("Y (m, EPSG:32616)")
        _ax.set_aspect("equal")
        _ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        plt.tight_layout()
        rv_fig = _fig
    else:
        rv_fig = None
        print("No ridge/valley/hip lines to map.")
    rv_fig
    return (rv_fig,)


@app.cell
def _(mo):
    mo.md("""
    Save the maps above as PNGs alongside the other outputs:
    """)
    return


@app.cell
def _(OUTPUT_DIR, Path, aspect_fig, dsm_fig, faces_fig, rv_fig, slope_fig):
    _saved = []
    for _name, _fig in [
        ("map_dsm.png", dsm_fig),
        ("map_slope.png", slope_fig),
        ("map_aspect.png", aspect_fig),
        ("map_roof_faces.png", faces_fig),
        ("map_ridges_valleys.png", rv_fig),
    ]:
        if _fig is not None:
            _p = str(Path(OUTPUT_DIR) / _name)
            _fig.savefig(_p, dpi=150, bbox_inches="tight")
            _saved.append(_p)
            print(f"Saved: {_p}")
    return


@app.cell
def _(mo):
    mo.md("""
    ## CSV export — metrics_summary.csv + roof_faces.csv
    """)
    return


@app.cell
def _(OUTPUT_DIR, Path, csv, face_rows, metrics):
    summary_csv = Path(OUTPUT_DIR) / "metrics_summary.csv"
    with open(summary_csv, "w", newline="") as _fh:
        _writer = csv.writer(_fh)
        _writer.writerow(["metric", "value"])
        for _k, _v in metrics.items():
            _writer.writerow([_k, _v])
    print(f"Saved: {summary_csv}")

    faces_csv = Path(OUTPUT_DIR) / "roof_faces.csv"
    with open(faces_csv, "w", newline="") as _fh2:
        _fieldnames = ["face_id", "face_label", "face_class", "area_m2", "centroid_x", "centroid_y"]
        _writer2 = csv.DictWriter(_fh2, fieldnames=_fieldnames)
        _writer2.writeheader()
        for _r in face_rows:
            _writer2.writerow(_r)
    print(f"Saved: {faces_csv}")
    return


@app.cell
def _(metrics):
    metrics  # display the metrics dict inline too
    return


if __name__ == "__main__":
    app.run()
