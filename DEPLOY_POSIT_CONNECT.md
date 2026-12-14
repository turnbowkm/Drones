# Publishing the WASCOB Designer on Posit Connect

The app is `wascob_app.py` (Shiny for Python, the `app` object). It needs `ag_field_analysis.py` next to it and
the packages in `requirements.txt`.

## Files

| File | What it does |
| --- | --- |
| `requirements.txt` | Python packages, pinned to the versions tested together |
| `manifest.json` | What Connect deploys: app mode `python-shiny`, entrypoint `wascob_app:app`, Python version, files |
| `write_manifest.py` | Rebuilds `manifest.json` (run it after changing the code, the requirements or `data/`) |
| `.rscignore` | Keeps the other scripts and the large drone files out of an `rsconnect deploy` bundle |

## The field data

The app reads the WebODM files `{prefix}-orthophoto.tif` and `{prefix}-dtm.tif` (or `-dsm.tif`). The first load
also fetches USGS lidar and NOAA rainfall; the results are cached in `{prefix}-field/cache`. Give the app the
files one of these ways:

1. **A folder on the Connect server** (best for large or changing data): in the content's *Vars* panel set
   `WASCOB_DATA_DIR` to that folder and `WASCOB_PREFIX` to the file prefix (e.g. `Astor-Lane-11-14-2025`). The
   app's user on the server needs to be able to read the files and write to `{prefix}-field`.
2. **Bundled with the app**: copy the orthophoto and DTM/DSM (and, to skip the slow first load, the
   `{prefix}-field/cache` folder) into a `data/` folder next to `wascob_app.py`, then run
   `python write_manifest.py`. `data/` is in `.gitignore`, so use this with `rsconnect deploy manifest`, not a
   git-backed deployment. Mind the server's bundle size limit (the cache alone is ~150 MB).

Users can also type another folder and prefix in the app's *Field* panel, or **upload** their own field: the
WebODM *All assets* zip, or the orthophoto and DTM/DSM GeoTIFFs (the *Upload zip / tif* button). Uploads are
saved under `WASCOB_UPLOAD_DIR` if set, else an `uploads` folder in the data folder, else the server's temp
folder. If the app finds no field files when it starts, it asks for them.

## Demo mode

**Try the demo field** (in the *Field* panel, and in the dialog that asks for files) loads a made-up field that
ships with the app in `demo/` (3 MB; `python make_demo_field.py` regenerates it). It is not a real place: it
loads without downloading anything (no USGS lidar, no NOAA rainfall; 4.6 in 10-yr 24-hr rain is assumed), so it
works on a server with no internet access.

## Deploy

From this folder, with [rsconnect-python](https://docs.posit.co/rsconnect-python/) and a Connect API key:

```
pip install rsconnect-python
rsconnect add --server https://YOUR-CONNECT-SERVER --name connect --api-key YOUR-API-KEY
python write_manifest.py
rsconnect deploy manifest manifest.json --name connect --title "WASCOB Designer"
```

Or point Connect at this GitHub repository (*Publish > Import from Git*), branch `main`, directory `/`; it reads
`manifest.json`.

## Notes

- `manifest.json` asks for Python 3.11, the version on the Connect server (set `CONNECT_PYTHON`, e.g. `3.12`, before
  running `write_manifest.py` to change it). Every pinned package supports 3.11-3.13; rasterio is held at 1.4.4
  because 1.5 needs Python 3.12 or newer.
- Layout edits, reports and the terrain cache are written under `{prefix}-field`. In a bundled deployment they
  last until the next deploy; use option 1 to keep them.
- In the content's *Runtime* settings, one process with several connections is enough; the terrain build uses
  ~1-2 GB of memory per field.
