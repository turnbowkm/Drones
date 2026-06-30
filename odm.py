"""
run_odm.py
Feeds a folder of drone images into NodeODM via PyODM, waits for processing,
and downloads outputs (orthophoto, DSM, point cloud) into a numbered output
folder for the rooftop analysis pipeline.

Requires: pip install pyodm requests
Requires: NodeODM running and reachable (see check below).
    docker run -p 3000:3000 opendronemap/nodeodm
"""

import os
import sys
import time
import requests
from pyodm import Node
from pyodm.exceptions import NodeConnectionError, NodeResponseError

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
NODE_HOST = "localhost"
NODE_PORT = 3000

IMAGE_DIR = r"C:/Users/Kevin/Downloads/roof_images"
OUTPUT_BASE = r"C:/Users/Kevin/Downloads/odm_output"

IMAGE_EXTS = (".jpg", ".jpeg", ".tif", ".tiff", ".dng")

# ODM task options - tuned for rooftop/DSM work
TASK_OPTIONS = {
    "dsm": True,
    "dtm": False,
    "orthophoto-resolution": 2,
    "pc-quality": "high",
    "feature-quality": "high",
    "mesh-size": 200000,
    "pc-classify": False,
}

POLL_INTERVAL_SEC = 10
# ----------------------------------------------------------------------


def get_next_output_dir(base_path):
    """Avoid clobbering/locking previous runs - mirrors QGIS pattern."""
    n = 1
    while True:
        candidate = f"{base_path}_{n:02d}"
        if not os.path.exists(candidate):
            os.makedirs(candidate)
            return candidate
        n += 1


def check_node(host, port):
    """Fail fast with a clear message instead of a raw connection traceback."""
    url = f"http://{host}:{port}/info"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        info = resp.json()
        print(f"NodeODM reachable: version {info.get('version')}, "
              f"{info.get('engine')} engine, "
              f"{info.get('availableMemory')} bytes mem available")
        return True
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Cannot reach NodeODM at {url}")
        print(f"  {e}")
        print("\nFix options:")
        print("  1. Start NodeODM:  docker run -p 3000:3000 opendronemap/nodeodm")
        print("  2. Check it's running:  docker ps")
        print("  3. Check logs:  docker logs <container_id>")
        print("  4. Verify manually:  curl http://localhost:3000/info")
        return False


def gather_images(image_dir, exts):
    if not os.path.isdir(image_dir):
        print(f"ERROR: Image directory not found: {image_dir}")
        sys.exit(1)

    images = [
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if f.lower().endswith(exts)
    ]

    if not images:
        print(f"ERROR: No images found in {image_dir} with extensions {exts}")
        sys.exit(1)

    print(f"Found {len(images)} images in {image_dir}")
    return images


def main():
    if not check_node(NODE_HOST, NODE_PORT):
        sys.exit(1)

    images = gather_images(IMAGE_DIR, IMAGE_EXTS)
    output_dir = get_next_output_dir(OUTPUT_BASE)
    print(f"Output will be saved to: {output_dir}")

    node = Node(NODE_HOST, NODE_PORT)

    print("Uploading images and creating task...")
    try:
        task = node.create_task(images, TASK_OPTIONS)
    except NodeResponseError as e:
        print(f"ERROR: NodeODM rejected the task: {e}")
        sys.exit(1)

    print(f"Task created: {task.uuid}")
    print("Processing... this can take a while depending on image count/quality settings.")

    try:
        task.wait_for_completion(interval=POLL_INTERVAL_SEC)
    except NodeResponseError as e:
        print(f"ERROR: Task failed during processing: {e}")
        sys.exit(1)

    print("Processing complete. Downloading assets...")
    task.download_assets(output_dir)

    print(f"\nDone. Outputs in: {output_dir}")
    print("Expect to find (depending on options):")
    print(f"  {output_dir}/odm_dem/dsm.tif")
    print(f"  {output_dir}/odm_orthophoto/odm_orthophoto.tif")
    print(f"  {output_dir}/odm_georeferencing/odm_georeferenced_model.laz")

    # Hand-off path your rooftop pipeline can pick up directly:
    print(f"\nDSM_PATH = r\"{output_dir}/odm_dem/dsm.tif\"")
    print(f"LAZ_PATH = r\"{output_dir}/odm_georeferencing/odm_georeferenced_model.laz\"")


if __name__ == "__main__":
    main()
