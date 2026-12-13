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

Requires: pip install requests
Requires: WebODM running (default http://localhost:8000):
    git clone https://github.com/OpenDroneMap/WebODM --config core.autocrlf=input --depth 1
    cd WebODM && ./webodm.sh start
"""

import os
import sys
import json
import time
from datetime import datetime, timezone

import requests

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
WEBODM_URL = "http://localhost:8000"
USERNAME = os.environ.get("WEBODM_USER", "admin")
PASSWORD = os.environ.get("WEBODM_PASSWORD", "admin")

PROJECT_NAME = "Roof Scans"          # created if it doesn't exist
IMAGE_DIR = r"C:/Users/Kevin/Downloads/roof_images"
OUTPUT_DIR = r"C:/Users/Kevin/Downloads"   # where assets are downloaded

IMAGE_EXTS = (".jpg", ".jpeg", ".tif", ".tiff", ".dng")

# ODM task options - tuned for rooftop/DSM work (same as odm.py)
TASK_OPTIONS = {
    "dsm": True,
    "dtm": False,
    "orthophoto-resolution": 2,
    "pc-quality": "high",
    "feature-quality": "high",
    "mesh-size": 200000,
    "pc-classify": False,
}

# Assets to download (names from the WebODM API). "all.zip" grabs everything.
ASSETS = [
    "orthophoto.tif",
    "dsm.tif",
    "georeferenced_model.laz",
    "textured_model.zip",      # 3D mesh for the report's 3D model page
]

UPLOAD_BATCH = 20        # images per upload request
POLL_INTERVAL_SEC = 15
# ----------------------------------------------------------------------

STATUS = {10: "QUEUED", 20: "RUNNING", 30: "FAILED", 40: "COMPLETED", 50: "CANCELED"}


class WebODM:
    def __init__(self, url, username, password):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        try:
            r = self.s.post(f"{self.url}/api/token-auth/",
                            data={"username": username, "password": password},
                            timeout=15)
        except requests.exceptions.RequestException as e:
            print(f"ERROR: Cannot reach WebODM at {self.url}\n  {e}")
            print("\nFix options:")
            print("  1. Start WebODM:  ./webodm.sh start   (from the WebODM folder)")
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
                files = [("images", (os.path.basename(p), h, "image/jpeg"))
                         for p, h in zip(batch, handles)]
                self._check(self.s.post(f"{base}/{task_id}/upload/", files=files))
            finally:
                for h in handles:
                    h.close()
            print(f"  uploaded {min(i + UPLOAD_BATCH, len(images))}/{len(images)}")

        self._check(self.s.post(f"{base}/{task_id}/commit/"))
        return task_id

    def task_info(self, project_id, task_id):
        r = self._check(self.s.get(f"{self.url}/api/projects/{project_id}/tasks/{task_id}/"))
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
        with self.s.get(url, stream=True) as r:
            if r.status_code == 404:
                print(f"  (skipped {asset}: not produced by this task)")
                return None
            self._check(r)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"  {dest}")
        return dest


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


def main():
    images = gather_images(IMAGE_DIR, IMAGE_EXTS)
    odm = WebODM(WEBODM_URL, USERNAME, PASSWORD)
    project_id = odm.get_or_create_project(PROJECT_NAME)

    # Same naming style WebODM's UI uses, e.g. Task-of-2026-07-06T050521206Z
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S%f")[:-3] + "Z"
    task_name = f"Task-of-{stamp}"

    print(f"Creating task '{task_name}' and uploading images...")
    task_id = odm.create_task(project_id, images, TASK_OPTIONS, task_name)
    print(f"Task id: {task_id}")
    print(f"Watch it in the browser: {WEBODM_URL}/dashboard/")

    odm.wait(project_id, task_id)

    print("Processing complete. Downloading assets...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for asset in ASSETS:
        odm.download(project_id, task_id, asset,
                     os.path.join(OUTPUT_DIR, f"{task_name}-{asset}"))

    print("\nDone. For Rooftopreport.py set:")
    print(f'DOWNLOADS_DIR = r"{OUTPUT_DIR}"')
    print(f'TASK_PREFIX = "{task_name}"')
    print("(Trace roof facets in WebODM and export measurements.geojson, "
          "or use FACET_SOURCE = \"auto\".)")


if __name__ == "__main__":
    main()
