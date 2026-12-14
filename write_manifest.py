"""Write manifest.json for publishing the WASCOB Designer (wascob_app.py) to Posit Connect.

Run it from this folder whenever the code, requirements.txt or the data/ folder changes:

    python write_manifest.py

It lists the app files (and, if there is a data/ folder, the WebODM files in it) with their MD5 checksums, the
Python version and requirements.txt, in the format Posit Connect reads for git-backed and manifest deployments.
Same result as `rsconnect write-manifest shiny . --entrypoint wascob_app:app`, without needing rsconnect-python.
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
APP_FILES = ["wascob_app.py", "ag_field_analysis.py", "requirements.txt"]
# data/ (optional): {prefix}-orthophoto.tif and {prefix}-dtm.tif / -dsm.tif, plus the {prefix}-field/cache folder
# (saves the USGS lidar / NOAA downloads and the first slow terrain build on the server)
DATA_EXT = (".tif", ".tiff", ".json", ".geojson", ".npy", ".pkl")
# The Python version on the Connect server (Connect matches it by major.minor); requirements.txt must support it.
PYTHON_VERSION = os.environ.get("CONNECT_PYTHON", "3.11")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    for name in APP_FILES:
        files[name] = {"checksum": md5(os.path.join(HERE, name))}
    for name in sorted(os.listdir(os.path.join(HERE, "demo"))) if os.path.isdir(os.path.join(HERE, "demo")) else []:
        if name.lower().endswith((".tif", ".tiff")):      # the made-up demo field (make_demo_field.py)
            files[f"demo/{name}"] = {"checksum": md5(os.path.join(HERE, "demo", name))}
    data = os.path.join(HERE, "data")
    if os.path.isdir(data):
        for root, _, names in os.walk(data):
            for n in sorted(names):
                if n.lower().endswith(DATA_EXT):
                    p = os.path.join(root, n)
                    files[os.path.relpath(p, HERE).replace(os.sep, "/")] = {"checksum": md5(p)}
    try:
        from importlib.metadata import version
        pip_version = version("pip")
    except Exception:
        pip_version = "24.0"
    manifest = {
        "version": 1,
        "locale": "en_US.UTF-8",
        "metadata": {"appmode": "python-shiny", "entrypoint": "wascob_app:app"},
        "python": {"version": PYTHON_VERSION,
                   "package_manager": {"name": "pip", "version": pip_version, "package_file": "requirements.txt"}},
        "files": files,
    }
    with open(os.path.join(HERE, "manifest.json"), "w", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    size = sum(os.path.getsize(os.path.join(HERE, k)) for k in files) / 1e6
    print(f"manifest.json: {len(files)} files, {size:.1f} MB, Python {manifest['python']['version']}")


if __name__ == "__main__":
    main()
