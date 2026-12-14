"""
webodm.py
Runs a WebODM processing task from Python via the WebODM REST API:
log in, create (or reuse) a project, upload a folder of drone images,
wait for processing, then download the outputs.

Unlike odm.py (which talks to NodeODM directly), tasks created here show up
in the WebODM web UI, so you can view the map/3D model and trace roof
measurements there afterwards.

Outputs are saved as "<TASK_NAME>-<asset>" (e.g. Task-of-...-orthophoto.tif),
the same naming WebODM's download button uses, so Rooftopreport.py can find
them by setting DOWNLOADS_DIR / TASK_PREFIX to the values printed at the end.

Accuracy / survey work (farm fields, earthwork): set PROFILE = "survey" (DTM on, finer
features) and GCP_FILE to your ground control points:
  * a WebODM / ODM gcp_list.txt (points tagged in the images) is uploaded as is: the model is
    tied to your survey.
  * a CSV of surveyed points (name, lat/lon or northing/easting, elevation) that is not tagged in
    the images can't steer the processing (WebODM needs to know where each target is in each
    photo). Then the points are used as CHECK POINTS: the report gives the elevation error at
    each one and the DSM / DTM are shifted to the survey's elevations. To tie the model to them
    fully, tag the targets with WebODM's GCP Interface or GCP Editor Pro (load the
    <task>-gcp_points.txt this script writes) and set GCP_FILE to the gcp_list.txt you save.

Command line (all optional; anything left out uses the CONFIG values below):
    python webodm.py --images "I:/drone/Hay_Nov 2025/100_0048" --gcp "I:/drone/Hay_Nov_2025 GCP.csv"
                     --profile survey --project "Hay" --ag --field "Hay" --crop "Hay"
  --ag runs ag_field_analysis.py on the results when processing is done.

Requires: pip install requests pyproj   (pyproj and rasterio only for GCP CSVs / check points)
Requires: WebODM running (default http://localhost:8000):
    git clone https://github.com/OpenDroneMap/WebODM --config core.autocrlf=input --depth 1
    cd WebODM && ./webodm.sh start
"""

import os
import re
import sys
import csv
import json
import math
import time
import argparse
from datetime import datetime, timezone

import requests

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
WEBODM_URL = os.environ.get("WEBODM_URL", "http://localhost:8000")   # WebODM desktop app: e.g. http://localhost:29800
USERNAME = os.environ.get("WEBODM_USER", "admin")
PASSWORD = os.environ.get("WEBODM_PASSWORD", "admin")

PROJECT_NAME = "Roof Scans"          # created if it doesn't exist
IMAGE_DIR = r"C:/Users/Kevin/Downloads/roof_images"
OUTPUT_DIR = r"C:/Users/Kevin/Downloads"   # where assets are downloaded

IMAGE_EXTS = (".jpg", ".jpeg", ".tif", ".tiff", ".dng")

PROFILE = "roof"          # "roof" (rooftops / DSM) or "survey" (accuracy: farm fields, earthwork)

# ODM task options per profile
PROFILES = {
    # rooftop / DSM work (same as odm.py)
    "roof": {
        "dsm": True,
        "dtm": False,
        "orthophoto-resolution": 2,
        "pc-quality": "high",
        "feature-quality": "high",
        "mesh-size": 200000,
        "pc-classify": False,
    },
    # accuracy first: bare-ground model (DTM), more and finer tie points, full-resolution features.
    # Slower. With 32 GB+ of RAM you can set "pc-quality": "ultra" for a denser point cloud.
    "survey": {
        "dsm": True,
        "dtm": True,
        "pc-classify": True,
        "dem-resolution": 5,             # cm/pixel (ODM uses the photos' ground resolution if coarser)
        "orthophoto-resolution": 2,
        "pc-quality": "high",
        "feature-quality": "ultra",
        "min-num-features": 16000,       # fields have little texture: more tie points per photo
        "sfm-algorithm": "incremental",
        "auto-boundary": True,
        "mesh-size": 300000,
        # "rolling-shutter": True,       # drones without a mechanical shutter flown fast (Mini / Air)
    },
}

# Ground control points: None, a WebODM gcp_list.txt, or a CSV of surveyed points (see the top)
GCP_FILE = None
GCP_CRS = None            # CRS of CSV northing/easting, e.g. "EPSG:6455" (state plane, US ft).
                          # Not needed for lat/lon. Elevations are taken in the CRS's units.
GCP_SHIFT_DEMS = True     # check points only: shift the DSM / DTM to the surveyed elevations

# Assets to download (names from the WebODM API). "all.zip" grabs everything.
ASSETS = [
    "orthophoto.tif",
    "dsm.tif",
    "dtm.tif",                 # only when the profile makes one
    "georeferenced_model.laz",
    "textured_model.zip",      # 3D mesh for the report's 3D model page
]

UPLOAD_BATCH = 20        # images per upload request
POLL_INTERVAL_SEC = 15

RUN_AG_ANALYSIS = False  # run ag_field_analysis.py on the results (or pass --ag)
AG_FIELD_NAME = "Field 1"
AG_CROP_NAME = "Corn"
# ----------------------------------------------------------------------

STATUS = {10: "QUEUED", 20: "RUNNING", 30: "FAILED", 40: "COMPLETED", 50: "CANCELED"}


class WebODM:
    def __init__(self, url, username, password):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        self._creds = (username, password)
        self._login()

    def _login(self):
        username, password = self._creds
        try:
            r = self.s.post(f"{self.url}/api/token-auth/",
                            data={"username": username, "password": password},
                            timeout=15)
        except requests.exceptions.RequestException as e:
            print(f"ERROR: Cannot reach WebODM at {self.url}\n  {e}")
            print("\nFix options:")
            print("  1. Start WebODM (the WebODM app, or ./webodm.sh start from the WebODM folder)")
            print("     and use the address in the browser's address bar: --url http://localhost:PORT")
            print("  2. Check it's running:  docker ps")
            print(f"  3. Open {self.url} in a browser")
            sys.exit(1)
        if r.status_code != 200:
            print(f"ERROR: Login failed ({r.status_code}): {r.text}")
            print("Set WEBODM_USER / WEBODM_PASSWORD or edit USERNAME/PASSWORD.")
            sys.exit(1)
        self.s.headers["Authorization"] = f"JWT {r.json()['token']}"

    def _check(self, r):
        if not r.ok:
            raise RuntimeError(f"{r.request.method} {r.url} -> {r.status_code}: {r.text[:500]}")
        return r

    def get_or_create_project(self, name):
        r = self._check(self.s.get(f"{self.url}/api/projects/", params={"name": name}))
        data = r.json()
        projects = data["results"] if isinstance(data, dict) else data
        for p in projects:
            if p["name"] == name:
                print(f"Using existing project '{name}' (id {p['id']})")
                return p["id"]
        r = self._check(self.s.post(f"{self.url}/api/projects/", data={"name": name}))
        pid = r.json()["id"]
        print(f"Created project '{name}' (id {pid})")
        return pid

    def create_task(self, project_id, images, options, name):
        """Partial upload: create an empty task, upload in batches, then commit.
        Avoids one giant multipart request for large image sets."""
        opts = json.dumps([{"name": k, "value": v} for k, v in options.items()])
        base = f"{self.url}/api/projects/{project_id}/tasks"
        r = self._check(self.s.post(f"{base}/", data={
            "name": name, "options": opts, "partial": "true"}))
        task_id = r.json()["id"]

        for i in range(0, len(images), UPLOAD_BATCH):
            batch = images[i:i + UPLOAD_BATCH]
            handles = [open(p, "rb") for p in batch]
            try:
                files = [("images", (os.path.basename(p), h,
                                     "text/plain" if p.lower().endswith(".txt") else "image/jpeg"))
                         for p, h in zip(batch, handles)]
                self._check(self.s.post(f"{base}/{task_id}/upload/", files=files))
            finally:
                for h in handles:
                    h.close()
            print(f"  uploaded {min(i + UPLOAD_BATCH, len(images))}/{len(images)}")

        self._check(self.s.post(f"{base}/{task_id}/commit/"))
        return task_id

    def _get(self, url, **kw):
        """GET that survives a long job: logs in again when the token expires (WebODM
        tokens last ~6 h) and retries brief network errors."""
        timeout = kw.pop("timeout", 60)
        for attempt in range(6):
            try:
                r = self.s.get(url, timeout=timeout, **kw)
            except requests.exceptions.RequestException as e:
                if attempt == 5:
                    raise
                print(f"  (network error, retrying: {e})")
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code in (401, 403) and attempt < 5:
                self._login()
                continue
            return r
        return r

    def task_info(self, project_id, task_id):
        r = self._check(self._get(f"{self.url}/api/projects/{project_id}/tasks/{task_id}/"))
        return r.json()

    def wait(self, project_id, task_id):
        last = None
        while True:
            info = self.task_info(project_id, task_id)
            status = info.get("status")
            pct = (info.get("running_progress") or 0) * 100
            line = f"  {STATUS.get(status, 'UPLOADING/PENDING')}  {pct:5.1f}%"
            if line != last:
                print(f"{datetime.now():%H:%M:%S}{line}")
                last = line
            if status == 40:
                return info
            if status in (30, 50):
                print(f"ERROR: Task {STATUS[status]}: {info.get('last_error')}")
                sys.exit(1)
            time.sleep(POLL_INTERVAL_SEC)

    def download(self, project_id, task_id, asset, dest):
        url = f"{self.url}/api/projects/{project_id}/tasks/{task_id}/download/{asset}"
        with self._get(url, stream=True, timeout=600) as r:
            if r.status_code == 404:
                print(f"  (skipped {asset}: not produced by this task)")
                return None
            self._check(r)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"  {dest}")
        return dest


# ----------------------------------------------------------------------
# GROUND CONTROL POINTS
# ----------------------------------------------------------------------
NAME_KEYS = ("name", "label", "id", "point", "pt", "gcp", "station", "description", "desc")
KEYS = {
    "lat": ("lat", "latitude"),
    "lon": ("lon", "long", "longitude", "lng"),
    "n": ("northing", "north", "n", "y"),
    "e": ("easting", "east", "e", "x"),
    "z": ("elevation", "elev", "z", "height", "h", "alt", "altitude", "ortho", "orthometric"),
    "img": ("image", "image_name", "imagename", "photo", "file", "filename"),
    "px": ("im_x", "img_x", "pixel_x", "px", "col", "u"),
    "py": ("im_y", "img_y", "pixel_y", "py", "row", "v"),
}


def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def _is_odm_gcp_list(lines):
    """ODM gcp_list.txt: a projection line, then 'x y z px py image [name]' rows."""
    if len(lines) < 2 or "," in lines[0] and _num(lines[0].split(",")[0]) is not None:
        return False
    head = lines[0].lower()
    if not any(k in head for k in ("epsg", "+proj", "utm", "wgs84")):
        return False
    row = lines[1].split()
    return len(row) >= 6 and all(_num(v) is not None for v in row[:5])


def _utm_epsg(lat, lon):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def read_gcp_csv(path, crs=None, near=None):
    """Rows of a surveyed-points CSV as dicts with lon, lat, z (meters) and optional image/pixel.
    Understands headers (name, lat, lon / northing, easting, elevation ...) and headerless
    P,N,E,Z(,D) or name,lat,lon,z files."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    delim = "," if "," in lines[0] else ("\t" if "\t" in lines[0] else None)
    rows = [next(csv.reader([ln], delimiter=delim)) if delim else ln.split() for ln in lines]
    rows = [[c.strip() for c in r] for r in rows]
    header = sum(_num(c) is None for c in rows[0]) >= 2
    cols = {}
    if header:
        names = [re.sub(r"[^a-z_]", "", c.lower().replace(" ", "_")) for c in rows[0]]
        for i, h in enumerate(names):
            if any(w in h for w in ("precision", "accuracy", "rms", "sigma", "std", "error", "quality")):
                continue                                        # HPrecision, VAccuracy ... are not coordinates
            for k, keys in list(KEYS.items()) + [("name", NAME_KEYS)]:
                if k not in cols and (h in keys or any(h.startswith(x) for x in keys if len(x) > 2)
                                      or k == "z" and any(w in h for w in ("height", "elev", "msl", "ortho"))):
                    cols[k] = i
                    break
        rows = rows[1:]
    else:
        nums = [i for i, c in enumerate(rows[0]) if _num(c) is not None]
        name_i = 0 if _num(rows[0][0]) is None or len(nums) >= 4 else None
        if name_i == 0 and 0 in nums:
            nums = nums[1:]
        cols["name"] = name_i if name_i is not None else -1
        if len(nums) < 3:
            raise ValueError(f"can't read {path}: expected name, two coordinates and an elevation per line")
        a = [_num(r[nums[0]]) for r in rows]
        b = [_num(r[nums[1]]) for r in rows]
        ab = all(abs(v) <= 90 for v in a) and all(abs(v) <= 180 for v in b)     # could be lat, lon
        ba = all(abs(v) <= 180 for v in a) and all(abs(v) <= 90 for v in b)     # could be lon, lat
        if ab and ba:                     # both fit: closest to the photos, else the negative one is lon
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            if near:
                ab = math.hypot(ma - near[0], mb - near[1]) <= math.hypot(mb - near[0], ma - near[1])
            else:
                ab = not (all(v < 0 for v in a) and all(v > 0 for v in b))
            ba = not ab
        if ab:
            cols.update(lat=nums[0], lon=nums[1])
        elif ba:
            cols.update(lon=nums[0], lat=nums[1])
        else:
            cols.update(n=nums[0], e=nums[1])              # surveyor's P,N,E,Z,D order
        cols["z"] = nums[2]
    geo = "lat" in cols and "lon" in cols
    if not geo and not ("n" in cols and "e" in cols):
        raise ValueError(f"can't find coordinate columns in {path} (found {sorted(cols)})")
    if "z" not in cols:
        raise ValueError(f"can't find an elevation column in {path}")
    zf = 1.0
    if not geo:
        if not crs:
            raise ValueError("the GCP file has northing / easting: set GCP_CRS (or --gcp-crs) to its "
                             "coordinate system, e.g. EPSG:6455 for a state plane zone in US feet")
        from pyproj import CRS, Transformer
        c = CRS.from_user_input(crs)
        unit = (c.axis_info[0].unit_name or "").lower()
        zf = 0.3048006096 if "us survey" in unit else (0.3048 if "foot" in unit or "feet" in unit else 1.0)
        tf = Transformer.from_crs(c, "EPSG:4326", always_xy=True)
    pts = []
    for k, r in enumerate(rows):
        if len(r) <= max(v for v in cols.values()):
            continue
        z = _num(r[cols["z"]])
        if geo:
            lat, lon = _num(r[cols["lat"]]), _num(r[cols["lon"]])
        else:
            lon, lat = tf.transform(_num(r[cols["e"]]), _num(r[cols["n"]]))
        if None in (lat, lon, z):
            continue
        p = {"name": r[cols["name"]] if cols.get("name", -1) >= 0 else f"GCP{k + 1}",
             "lat": lat, "lon": lon, "z": z * zf}
        if all(k_ in cols for k_ in ("img", "px", "py")):
            p.update(img=os.path.basename(r[cols["img"]]), px=_num(r[cols["px"]]), py=_num(r[cols["py"]]))
        pts.append(p)
    if not pts:
        raise ValueError(f"no points read from {path}")
    return pts


def photo_position(images):
    """(lat, lon) of the first photo with GPS in its EXIF, or None (needs Pillow)."""
    try:
        from PIL import Image
    except ImportError:
        return None
    for path in images[:20]:
        try:
            g = Image.open(path).getexif().get_ifd(0x8825)
            if 2 in g and 4 in g:
                d = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
                return (d(g[2]) * (-1 if g.get(1) == "S" else 1), d(g[4]) * (-1 if g.get(3) == "W" else 1))
        except Exception:
            continue
    return None


def prepare_gcps(path, crs, work_dir, task_name, near=None):
    """Returns (gcp_list_path or None, check points or None)."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if _is_odm_gcp_list(lines):
        n = len(lines) - 1
        print(f"GCPs: {path} is a gcp_list.txt with {n} image tags - uploading it.")
        out = os.path.join(work_dir, f"{task_name}-gcp_list.txt")
        with open(out, "w") as f:
            f.write("\n".join(lines) + "\n")
        return out, None
    pts = read_gcp_csv(path, crs, near)
    if near:
        far = max(math.hypot(p["lat"] - near[0], (p["lon"] - near[1]) * math.cos(math.radians(near[0])))
                  for p in pts) * 111.0
        if far > 20:
            raise ValueError(f"the GCPs are {far:.0f} km from the photos - check the columns / GCP_CRS")
    from pyproj import Transformer
    lat0 = sum(p["lat"] for p in pts) / len(pts)
    lon0 = sum(p["lon"] for p in pts) / len(pts)
    epsg = _utm_epsg(lat0, lon0)
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    for p in pts:
        p["x"], p["y"] = tf.transform(p["lon"], p["lat"])
    span = max(math.hypot(a["x"] - b["x"], a["y"] - b["y"]) for a in pts for b in pts)
    if span > 20000:
        raise ValueError(f"GCPs are spread over {span / 1000:.0f} km - check GCP_CRS and the columns")
    tagged = [p for p in pts if p.get("img")]
    if tagged:
        out = os.path.join(work_dir, f"{task_name}-gcp_list.txt")
        with open(out, "w") as f:
            f.write(f"EPSG:{epsg}\n")
            for p in tagged:
                f.write(f"{p['x']:.3f} {p['y']:.3f} {p['z']:.3f} {p['px']:.1f} {p['py']:.1f} {p['img']} {p['name']}\n")
        print(f"GCPs: {len(tagged)} image tags of {len({p['name'] for p in tagged})} points -> {out}")
        return out, None
    if len({p["name"] for p in pts}) < len(pts):          # same name on several points: number them
        seen = {}
        for p in pts:
            seen[p["name"]] = seen.get(p["name"], 0) + 1
            p["name"] = f"{p['name'].strip()} {seen[p['name']]}"
    for p in pts:
        p["name"] = re.sub(r"\s+", "_", p["name"].strip())
    out = os.path.join(work_dir, f"{task_name}-gcp_points.txt")
    with open(out, "w") as f:
        f.write(f"EPSG:{epsg}\n")
        for p in pts:
            f.write(f"{p['x']:.3f} {p['y']:.3f} {p['z']:.3f} {p['name']}\n")
    print(f"GCPs: {len(pts)} surveyed points, not tagged in the photos. They will be used as check")
    print("  points (elevation error report + DSM/DTM shifted to them). To tie the model to them,")
    print(f"  tag them in WebODM's GCP Interface / GCP Editor Pro using {out} (UTM, meters).")
    return None, pts


def check_points(pts, dem_paths, report_path, shift=True):
    """Elevation error of the DEMs at each check point; optionally shift the DEMs to match."""
    import numpy as np
    import rasterio
    from pyproj import Transformer
    lines = ["point,lat,lon,surveyed_z_m," + ",".join(f"{os.path.basename(d).split('-')[-1]}_dz_m" for d in dem_paths)]
    res = {d: [] for d in dem_paths}
    vals = {p["name"]: {} for p in pts}
    for d in dem_paths:
        with rasterio.open(d) as src:
            tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            band = src.read(1, masked=True)
            for p in pts:
                x, y = tf.transform(p["lon"], p["lat"])
                r, c = src.index(x, y)
                if not (2 <= r < src.height - 2 and 2 <= c < src.width - 2):
                    continue
                win = band[r - 2:r + 3, c - 2:c + 3]      # median of ~5x5 cells around the target
                if win.count() == 0:
                    continue
                dz = float(np.ma.median(win)) - p["z"]
                vals[p["name"]][d] = dz
                res[d].append(dz)
    for p in pts:
        lines.append(f"{p['name']},{p['lat']:.8f},{p['lon']:.8f},{p['z']:.3f}," +
                     ",".join(f"{vals[p['name']][d]:.3f}" if d in vals[p["name"]] else "" for d in dem_paths))
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nCheck points ({report_path}):")
    for d in dem_paths:
        dz = np.array(res[d])
        if len(dz) == 0:
            print(f"  {os.path.basename(d)}: no check points inside")
            continue
        med = float(np.median(dz))
        rmse = float(np.sqrt(np.mean(dz ** 2)))
        rmse2 = float(np.sqrt(np.mean((dz - med) ** 2)))
        print(f"  {os.path.basename(d)}: {len(dz)} points, elevation error RMSE {rmse:.3f} m "
              f"({rmse / 0.3048:.2f} ft), median {med:+.3f} m; after shifting: RMSE {rmse2:.3f} m")
        if shift and len(dz) >= 3 and abs(med) > 0.02:
            with rasterio.open(d) as src:
                prof = src.profile
                a = src.read(1, masked=True)
            a = a - med
            out = d[:-4] + "_raw.tif"
            if not os.path.exists(out):
                os.replace(d, out)
            with rasterio.open(d, "w", **prof) as dst:
                dst.write(a.filled(prof.get("nodata") if prof.get("nodata") is not None else -9999), 1)
            print(f"    shifted {-med:+.3f} m to the survey's elevations (original kept as {os.path.basename(out)})")


def gather_images(image_dir, exts):
    if not os.path.isdir(image_dir):
        print(f"ERROR: Image directory not found: {image_dir}")
        sys.exit(1)
    images = sorted(
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.lower().endswith(exts)
    )
    if not images:
        print(f"ERROR: No images found in {image_dir} with extensions {exts}")
        sys.exit(1)
    print(f"Found {len(images)} images in {image_dir}")
    return images


def parse_args():
    ap = argparse.ArgumentParser(description="Process drone photos in WebODM and download the results.")
    ap.add_argument("--url", default=WEBODM_URL, help="WebODM address from the browser, e.g. http://localhost:8000")
    ap.add_argument("--images", default=IMAGE_DIR, help="folder of photos")
    ap.add_argument("--gcp", default=GCP_FILE, help="gcp_list.txt or CSV of surveyed points")
    ap.add_argument("--gcp-crs", default=GCP_CRS, help="CRS of CSV northing/easting, e.g. EPSG:6455")
    ap.add_argument("--profile", default=PROFILE, choices=sorted(PROFILES))
    ap.add_argument("--project", default=PROJECT_NAME)
    ap.add_argument("--out", default=OUTPUT_DIR, help="download folder")
    ap.add_argument("--ag", action="store_true", default=RUN_AG_ANALYSIS, help="run ag_field_analysis.py after")
    ap.add_argument("--field", default=AG_FIELD_NAME, help="field name for the ag report")
    ap.add_argument("--crop", default=AG_CROP_NAME, help="crop name for the ag report")
    ap.add_argument("--task", help="resume: wait for / download an existing task id instead of uploading again "
                                   "(use the same --project; --task-name sets the output file prefix)")
    ap.add_argument("--task-name", help="with --task: output prefix, defaults to the task's name in WebODM")
    return ap.parse_args()


def run_ag(out_dir, task_name, field, crop):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ag_field_analysis as ag
    ag.DOWNLOADS_DIR, ag.TASK_PREFIX, ag.FIELD_NAME, ag.CROP_NAME = out_dir, task_name, field, crop
    ag.ORTHO_PATH = ag.find_input(out_dir, task_name, ["orthophoto.tif"])
    ag.DEM_PATH = ag.find_dem(out_dir, task_name)
    ag.OUT_DIR = os.path.join(out_dir, f"{task_name}-field")
    ag.OUT_PDF = os.path.join(ag.OUT_DIR, "field_report.pdf")
    print("\n=== Ag field analysis ===")
    ag.main()


def main():
    a = parse_args()
    images = gather_images(a.images, IMAGE_EXTS)
    options = dict(PROFILES[a.profile])

    # Same naming style WebODM's UI uses, e.g. Task-of-2026-07-06T050521206Z
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S%f")[:-3] + "Z"
    task_name = f"Task-of-{stamp}"
    os.makedirs(a.out, exist_ok=True)

    checks = None
    if a.gcp:
        if not os.path.isfile(a.gcp):
            print(f"ERROR: GCP file not found: {a.gcp}")
            sys.exit(1)
        try:
            gcp_list, checks = prepare_gcps(a.gcp, a.gcp_crs, a.out, task_name, photo_position(images))
        except ValueError as e:
            print(f"ERROR: {e}")
            sys.exit(1)
        if gcp_list:
            images = images + [gcp_list]          # WebODM picks up a .txt upload as the GCP file

    odm = WebODM(a.url, USERNAME, PASSWORD)
    project_id = odm.get_or_create_project(a.project)

    if a.task:
        task_id = a.task
        task_name = a.task_name or odm.task_info(project_id, task_id).get("name") or task_name
        print(f"Resuming task '{task_name}' ({task_id})")
    else:
        print(f"Creating task '{task_name}' ({a.profile} profile) and uploading images...")
        task_id = odm.create_task(project_id, images, options, task_name)
    print(f"Task id: {task_id}")
    print(f"Watch it in the browser: {a.url.rstrip('/')}/dashboard/")

    odm.wait(project_id, task_id)

    print("Processing complete. Downloading assets...")
    got = []
    for asset in ASSETS:
        if odm.download(project_id, task_id, asset, os.path.join(a.out, f"{task_name}-{asset}")):
            got.append(asset)

    if checks:
        dems = [os.path.join(a.out, f"{task_name}-{d}") for d in ("dsm.tif", "dtm.tif") if d in got]
        if dems:
            check_points(checks, dems, os.path.join(a.out, f"{task_name}-check_points.csv"), GCP_SHIFT_DEMS)

    print("\nDone. For Rooftopreport.py / solar_estimate.py / ag_field_analysis.py set:")
    print(f'DOWNLOADS_DIR = r"{a.out}"')
    print(f'TASK_PREFIX = "{task_name}"')

    if a.ag:
        run_ag(a.out, task_name, a.field, a.crop)


if __name__ == "__main__":
    main()
