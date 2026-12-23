# Drones: rooftop mapping pipeline

Plan a grid flight, fly it with a DJI drone while recording video, turn the
video into GPS-tagged photos, process them in WebODM, then measure the roof
and build an estimate report.

## Workflow

```mermaid
flowchart TD
    A["1 · Plan the flight<br/><b>waypoint_planner.html</b><br/>draw polygon → generate grid"]
    A -->|mission_grid.kmz| B["2 · Load the mission<br/>DJI Fly on the RC 2<br/>(swap the KMZ into a dummy mission)"]
    B --> C["3 · Fly the mission<br/>recording video,<br/>video captions ON"]
    C -->|DJI_xxx.MP4 + DJI_xxx.SRT| D["4 · Extract photos<br/><b>videoimagextraction.py</b><br/>1 frame/sec + GPS EXIF"]
    D -->|frame_*.jpg| E["5 · Process<br/><b>WebODM</b><br/>(web UI upload, or <b>webodm.py</b>)"]
    E --> F["6 · Trace roof faces<br/>WebODM map → measure tool"]
    E -->|georeferenced_model.laz| G
    E -->|orthophoto.tif| G
    F -->|measurements.geojson| G["7 · Report<br/><b>Rooftopreport.py</b>"]
    G --> H["roof_estimate_pro_report.pdf<br/>+ takeoff / edges / cut-list CSVs"]
    E -->|LAZ + orthophoto| S["8 · Solar (optional, standalone)<br/><b>solar_estimate.py</b>"]
    F -.->|measurements.geojson<br/>or auto faces| S
    S --> SO["solar_estimate_report.pdf<br/>roof layout + best ground site"]
    E -->|orthophoto + DSM/DTM| AG["9 · Farm field (optional, standalone)<br/><b>ag_field_analysis.py</b>"]
    AG --> AGO["field_report.pdf<br/>health, Rx maps, WASCOB / waterway designs"]

    classDef tool fill:#e8f1ff,stroke:#3b6fd8,color:#111;
    classDef field fill:#fff4e0,stroke:#d9901a,color:#111;
    classDef out fill:#e9f8ec,stroke:#2f9e44,color:#111;
    class A,D,E,F,G,S,AG tool;
    class B,C field;
    class H,SO,AGO out;
```

Blue steps run on your computer, orange steps happen on the drone and its
controller, and green is the final output.

| Step | Tool | Input | Output |
|---|---|---|---|
| 1 | `waypoint_planner.html` | Polygon you draw on the map | `mission_grid.kmz` (or a DJI CSV) |
| 2 | DJI Fly on the RC 2 | `mission_grid.kmz` | Waypoint mission on the controller |
| 3 | Drone | Waypoint mission | `DJI_*.MP4` + `DJI_*.SRT` |
| 4 | `videoimagextraction.py` | MP4 + SRT | `frame_*s.jpg` with GPS EXIF, `gps_metadata.csv` |
| 5 | WebODM (UI or `webodm.py`) | JPEGs | `orthophoto.tif`, `dsm.tif`, `georeferenced_model.laz` |
| 6 | WebODM map, measure tool | Processed task | `measurements.geojson` (one polygon per roof face) |
| 7 | `Rooftopreport.py` | GeoJSON + LAZ + orthophoto | PDF report + CSVs |
| 8 | `solar_estimate.py` (optional, runs on its own) | LAZ (+ GeoJSON, orthophoto) | Solar PDF + panel / ground-site CSVs |
| 9 | `ag_field_analysis.py` (optional, runs on its own) | Orthophoto + DSM or DTM | Field PDF, prescription shapefiles, design surfaces, cut/fill CSV |

---

## 1. Plan the flight: `waypoint_planner.html`

Open `waypoint_planner.html` in a web browser (double-click it). It needs an
internet connection for the map. It opens on Esri satellite imagery; the **Basemap**
menu also has Esri **Clarity** satellite (often sharper, sometimes older), satellite with
labels, Esri streets, USGS topo and CARTO dark. None of them need an API key.

The satellite layers automatically use the sharpest imagery Esri has where you're
looking: about 2-6 in/px in many US areas, about 1 ft/px elsewhere. The toolbar shows
what you're getting ("Imagery here: ~2 in/px"). If one layer looks blurry or out of
date at your site, try the other.

1. Draw the survey area with one of the two modes:
   - **▭ Rectangle**: click and drag over the house.
   - **✏ Polygon**: click points around the area, then click the first point
     again to close it. Good for L-shaped houses or to avoid trees.

   Use **↩ Undo** or **✕ Clear** to fix mistakes, and **✋ Pan** to move the map.
   Drawing a new shape replaces the old one.
2. Check the flight settings. The defaults are tuned for the most precise roof
   measurements you can get without RTK or ground control points (GCPs), using 4K video
   from an Air 3S:

   | Setting | Default | Why |
   |---|---|---|
   | Altitude | 100 ft above takeoff | About 75 ft above a typical roof: roughly 0.34 in (0.86 cm) per pixel, while staying clear of trees. Go lower only if nothing tall is nearby. |
   | Roof peak height | 25 ft | Overlap and GSD are calculated at the roof, not the ground. Set it to your roof. |
   | Capture | 4K video (3840 px) | Matches the video → `videoimagextraction.py` workflow. |
   | Camera FOV | 84° diagonal | Air 3S wide camera. |
   | Frame interval | 1 s | `videoimagextraction.py` keeps 1 frame per second. |
   | Side overlap | 80 % | Sets the line spacing (about 22 ft). |
   | Front overlap | 85 % | Sets the speed (about 6 mph), so frames 1 s apart overlap 85 %. |
   | Grid pattern | Crosshatch | A second pass at 90° gives each roof face more viewing angles. |
   | Gimbal pitch | -70° | Slightly forward-tilted. With crosshatch, each face is filmed from 4 directions, which gives truer roof pitch and edges than straight down. Use -90° if you mainly want the orthophoto. |
   | Waypoint action | START_RECORD | The drone starts recording at the first waypoint and stops at the last, so the climb and the flight home aren't in the video. |

   Spacing and speed update automatically when you change altitude, roof height,
   overlap or interval. If you change spacing or speed by hand, the overlap updates instead.
   Draw the polygon about one swath width (shown in the stats) **beyond** the roof
   edges, so the edges show up in many frames. Without GCPs the model's absolute
   position can be off by a few feet, but lengths, areas and pitch on the roof
   stay accurate.
3. Click **⚡ Generate grid**, then check the mission stats (waypoints,
   distance, estimated minutes, GSD). Make sure the estimated time fits in one battery.
4. Click **⬇ Download KMZ**. This saves `mission_grid.kmz`.

> The planner targets the DJI Fly consumer drones (drone enum 68: Air 3 / Air 3S /
> Mavic 3 Classic). At the end of the mission the drone **returns home**, and it
> also returns home if the controller signal is lost.

`dji_mission_planner_app.R` is an R/Shiny version of the same planner.

---

## 2. Load the flight plan onto the DJI drone (DJI Fly + RC 2)

DJI Fly has no "import KMZ" button. Instead you create a placeholder mission
in DJI Fly, then replace its file with the one from the planner.

### a. Create a placeholder mission in DJI Fly
1. Power on the drone and the RC 2, then open **DJI Fly**.
2. Go to the camera view, tap the **waypoint** icon, and add **2 or 3 waypoints
   anywhere**.
3. **Save** the mission, then fully close DJI Fly.

### b. Find the placeholder file
1. Connect the **RC 2 to your computer** with a USB-C cable. On Windows it
   appears in File Explorer as a phone or media device.
2. Browse to:
   ```
   Internal shared storage/Android/data/dji.go.v5/files/waypoint/
   ```
3. That folder has one subfolder per saved mission, each named with a long ID
   like `A1B2C3D4-....`. Open the newest one (sort by date modified). Inside
   is a `.kmz` file with the **same ID as its folder name**.

### c. Swap in your mission
1. **Copy the original `.kmz` to your computer as a backup.**
2. Rename your `mission_grid.kmz` to the **exact filename** of the original,
   for example `A1B2C3D4-....kmz`.
3. Copy it into that same folder and **replace** the original.
4. Unplug the controller.

### d. Check it in DJI Fly
1. Open DJI Fly, then the waypoint mission list, and open the mission.
2. It should now show your grid. If it still shows the old waypoints, force-close
   DJI Fly and open it again. If the mission won't open, make sure the filename
   matches exactly and that you replaced the file in the right folder.

> **Tips:** Fly a small test grid the first time. Check local airspace rules
> (in the US: Part 107 or recreational rules, and B4UFLY/LAANC for controlled
> airspace). Keep the drone in sight.

> **Other DJI apps:** the **⬇ Download DJI CSV** export is for apps that import
> CSV waypoints. DJI Pilot 2 (enterprise drones) can import a KMZ directly, but
> the planner's drone enum is set for DJI Fly consumer drones.

---

## 3. Fly the mission

Before takeoff, in DJI Fly:
- **Turn on video captions:** Camera settings → **Video Subtitles/Captions → On**.
  This is what writes the `.SRT` file with GPS for every frame. **Without it,
  step 4 can't geotag the photos.**
- Record in **4K** with the **wide (1×) camera**. The planner's spacing, speed and GSD
  assume 3840 px frames from the 84° camera. 1080p halves the resolution.
- Use a fast shutter (**1/500 s or faster** in sun) so frames aren't blurred by motion.
  Lock exposure and set focus to infinity if the lighting is steady.
- The mission sets the gimbal angle (-70° by default).

Then:
1. Take off from near ground level next to the house (heights are measured from the takeoff point).
2. Start the waypoint mission. The drone **starts recording by itself** at the first
   waypoint and **stops** at the last one before flying home.
3. Watch the record indicator in DJI Fly when the drone reaches the first waypoint. If it
   isn't recording (some DJI Fly versions may ignore the record actions), press record
   yourself, and stop recording after the last pass.

> **First flight with this KMZ:** fly a small test polygon and check that recording
> starts and stops. If DJI Fly won't open the mission, regenerate the KMZ with
> Waypoint action set to **NONE** and record by hand.

Copy the video and its caption file off the drone's microSD card. They have the
same name, for example:
```
DJI_20260628152015_0179_D.MP4
DJI_20260628152015_0179_D.SRT
```

---

## 4. Extract GPS-tagged photos: `videoimagextraction.py`

This saves **one frame per second** of video as a JPEG. For each frame it finds
the closest SRT entry (within 1.5 s), reads latitude, longitude and `abs_alt`,
and writes them into the JPEG's GPS EXIF. Frames with no GPS match are skipped.

```bash
pip install opencv-python piexif
```

Edit the paths at the bottom of the script:
```python
VIDEO  = "C:\\Users\\Kevin\\Downloads\\DJI_..._D.MP4"
SRT    = "C:\\Users\\Kevin\\Downloads\\DJI_..._D.SRT"
OUTPUT = "C:\\Users\\Kevin\\Downloads\\drone_output1"
```

```bash
python videoimagextraction.py
```

Output: `frame_<sec>s.jpg` files plus `gps_metadata.csv`. To check one photo,
right-click it → Properties → Details, and look for GPS coordinates.

---

## 5. Process in WebODM

Start WebODM (from the WebODM folder; it runs in Docker):
```bash
./webodm.sh start
```

### Option A: WebODM website
1. Open http://localhost:8000 and log in.
2. Create a project (or open an existing one) → **Select Images and GCP** →
   choose all the `frame_*.jpg` files.
3. Pick processing options (`dsm: true`, `pc-quality: high`,
   `feature-quality: high`, `orthophoto-resolution: 2` work well for roofs) →
   **Start Processing**.

### Option B: from Python, with `webodm.py`
```bash
pip install requests
```
Set `IMAGE_DIR` to the step 4 output folder, `OUTPUT_DIR` to your download
folder, and optionally `PROJECT_NAME`. Login defaults to admin/admin; override with
the `WEBODM_USER` / `WEBODM_PASSWORD` environment variables. Then:
```bash
python webodm.py
```
The script uploads the images, waits for processing, and downloads
`<task>-orthophoto.tif`, `<task>-dsm.tif`, `<task>-georeferenced_model.laz` and
`<task>-textured_model.zip` (the 3D mesh, for the report's 3D model page).
At the end it prints the `DOWNLOADS_DIR` / `TASK_PREFIX` values for
`Rooftopreport.py`. The task also shows up in the WebODM website, ready for step 6.

**Accuracy / survey work (farm fields, earthwork) with ground control points:**
```bash
pip install requests pyproj rasterio pillow
```
```bash
python webodm.py --images "I:/drone/Hay_Nov 2025/100_0048" --gcp "I:/drone/Hay_Nov_2025 GCP.csv" --profile survey --project Hay --ag --field Hay --crop Hay
```
`--profile survey` turns on the bare-ground model (`dtm.tif`), full-resolution features and
more tie points (slower). `--gcp` takes either:

- a WebODM `gcp_list.txt` (targets tagged in the photos): uploaded with the photos, so the model is
  tied to your survey.
- a CSV of surveyed points (`name, lat, lon, elevation` or a surveyor's `P,N,E,Z,D` file; add
  `--gcp-crs EPSG:xxxx` for northing/easting). The points aren't tagged in the photos, so they
  can't steer the processing: they become **check points**. `<task>-check_points.csv` gives the
  elevation error at each one, and the DSM / DTM are shifted to the survey's elevations (the
  originals are kept as `*_raw.tif`). To tie the model to them fully, tag the targets in WebODM's
  GCP Interface or GCP Editor Pro using `<task>-gcp_points.txt`, then rerun with the saved
  `gcp_list.txt`.

`--ag` runs `ag_field_analysis.py` (step 9) on the results.

`odm.py` is an older version that skips the WebODM website and sends images
straight to NodeODM (`docker run -p 3000:3000 opendronemap/nodeodm`). Tasks
it runs don't appear in the WebODM website, so you can't trace roof faces on them there.

---

## 6. Trace the roof faces in WebODM

1. In WebODM, open the finished task's **map view**.
2. Use the **measure tool** (ruler icon) to draw **one polygon per roof face**.
   Give each one a name (for example `North`, `South`, `Garage-E`). The name
   becomes the face label in the report.
3. Export the measurements as GeoJSON and save the file as
   `<TASK_PREFIX>-measurements.geojson` in your download folder.
4. If you used the website in step 5, download the **orthophoto (GeoTIFF)** and
   the **point cloud (LAZ)** from the task's **Download Assets** menu. They are
   already named `<TASK_PREFIX>-orthophoto.tif` and
   `<TASK_PREFIX>-georeferenced_model.laz`.

To skip tracing, set `FACET_SOURCE = "auto"` in `Rooftopreport.py`. It then
finds roof planes in the point cloud by itself. Check the facet map on page 2
of the report, because trees and dormers can confuse it.

---

## 7. Build the report: `Rooftopreport.py`

```bash
pip install numpy pandas "laspy[lazrs]" rasterio contextily shapely pyproj matplotlib scipy
```

Edit the top of the script:
```python
DOWNLOADS_DIR = r"C:\Users\Kevin\Downloads"
TASK_PREFIX   = "Task-of-2026-07-06T050521206Z"   # webodm.py prints this
FACET_SOURCE  = "geojson"                          # or "auto"
```
Pricing and scenario options are in the same configuration section.

### 3D model page

Page 4 shows the house in 3D from five angles: a large view from the southwest, then
from the north, east, south and west. Each roof facet is outlined and labeled with its
name and pitch. There are two ways to draw the house:

- **WebODM textured mesh (optional, best looking):** in WebODM, **Download Assets →
  Textured Model** and save it as `<TASK_PREFIX>-textured_model.zip` next to the other
  files (`webodm.py` downloads it for you). The report reads the zip directly and lines
  the mesh up with the point cloud automatically.
- **Point cloud (default when there's no mesh):** the true-color LAZ, so nothing extra
  is needed.

Settings at the top of `Rooftopreport.py`:

| Setting | Default | What it does |
|---|---|---|
| `MODEL_PAGE` | `True` | `False` leaves the 3D page out entirely |
| `USE_TEXTURED_MESH` | `True` | `False` always uses the point cloud, even if a mesh zip exists |
| `MESH_PATH` | `<TASK_PREFIX>-textured_model.zip` | Where to find the mesh |
| `MODEL_PAD_M` | `6.0` | How much yard to show around the roof, in meters |
| `MODEL_ELEV_DEG` | `35` | Camera angle above the horizon |
| `REMOVE_TREES` | `True` | Hide trees (see below); `False` shows them |
| `TREE_GREEN_INDEX` | `0.05` | How green something must be to count as a tree; lower removes more |

**Tree removal:** the model needs color for this. A surface counts as a tree when it's
leaf-green **and** raised: over the roof, more than 0.3 m above the roof plane or tucked
under the eaves; elsewhere, more than 1 m above the ground. Branches over the roof are
replaced by that facet's roof color on its plane, and yard trees by lawn color at ground
level, so the house reads cleanly. Chimneys, walls, cars and lawn stay. Only the 3D
picture changes; the measurements and estimates don't. Bare or autumn-colored trees
aren't green, so they stay.

### Several buildings on one site

If you traced faces on more than one building (house, detached garage, shed, ...), the PDF
starts with a **site summary page**: a map with each structure numbered, and a table of each
structure's area, pitch, page range and the total for every scenario, plus an all-structures
row. After it comes a **full report for each structure**: its own summary page, imagery and
edges, facet schedule, 3D model, and estimate plus installation layout per scenario. The
inspection photos come once, at the end. With one building the report is the same as before.

How faces are grouped:

- **By distance (automatic):** faces within `STRUCTURE_GAP_M` (1 m) of each other are one
  structure, so an attached garage or porch stays with the house. Structures are numbered
  largest first; name them with `STRUCTURE_NAMES = ["House", "Garage", "Shed"]`.
- **By name (geojson mode):** add a `structure` property to each face in the measurements
  GeoJSON (in QGIS or a text editor), for example `"properties": {"name": "G-East",
  "structure": "Garage"}`. Faces with the same value are grouped under that name.
  Faces without one are grouped by distance.
- `SPLIT_STRUCTURES = False` puts every face into one report, as before.

The CSV files get a `Structure` column. Each structure's estimate includes the allowance
lines (dumpster, permit, ...), so the all-structures total counts them once per building:
remove the duplicates if you quote the site as one job.

### Optional: inspection photos

Add drone photos or video frames at the end of the report, with numbered captions.
Set either or both in the configuration section of `Rooftopreport.py`:

```python
PHOTO_DIR = os.path.join(DOWNLOADS_DIR, "report_photos")   # every .jpg/.png in this folder
PHOTOS = [(r"C:\Users\Kevin\Downloads\drone_output1\frame_42s.jpg", "Ridge cap damage")]
```

The easiest way: copy the frames you want from your `videoimagextraction.py` output folder
into a `report_photos` folder and rename them to their captions. Leading numbers set the
order and are left out of the caption, so `02 South slope hail hits.jpg` becomes
"2. South slope hail hits".

- **Layout:** `PHOTOS_PER_PAGE = "auto"` puts 6 per page for wide video frames and 4 for
  upright photos; or set `2` (large), `4` or `6`.
- **Photo location map:** photos with GPS in their EXIF (drone photos, and frames from
  `videoimagextraction.py`) are pinned by number on the orthophoto. `PHOTO_MAP = False` turns it off.
- Phone photos are rotated the right way up, and their date is shown when the photo has one.
- Page 1 lists the photo pages; a missing or unreadable file is skipped with a warning.

### Optional: county aerial imagery on the site map

Page 1's site map normally shows a USGS street map around your drone orthophoto.
To show the county's or state's airplane aerial imagery there instead (usually 3-6 in/px),
set `AERIAL_SOURCE` in the same configuration section to one of:

- an **ArcGIS REST link** ending in `/ImageServer` or `/MapServer`. Most county GIS sites
  publish imagery this way; look for "REST services" or "ArcGIS services" on their GIS page.
  Example: `"https://gis.cookcountyil.gov/imagery/rest/services/CookOrtho2023/ImageServer"`
- a **tile URL** containing `{z}`, `{x}` and `{y}`
- a **GeoTIFF or JPEG 2000 file** you downloaded from the county GIS site or the
  [Illinois Geospatial Data Clearinghouse](https://clearinghouse.isgs.illinois.edu/).
  Any coordinate system works; it's reprojected to match the drone data.

```python
AERIAL_SOURCE = "https://.../ImageServer"
AERIAL_LABEL  = "Williamson Co. 2024 aerial"   # shown in the map title
AERIAL_CREDIT = "Imagery: Williamson County GIS"
```

Only public services work (not ones that need a login). If the imagery can't be loaded,
the report prints a warning and falls back to the street map. Credit the source as the
provider asks.

```bash
python Rooftopreport.py
```

Outputs, all written to `DOWNLOADS_DIR`:
- `roof_estimate_pro_report.pdf`
- `roof_takeoff_detailed.csv`, `roof_estimates.csv`, `roof_metal_cutlist.csv`
- `roof_edges.csv`, `roof_edges.geojson` (ridges, hips and valleys; opens in QGIS)

---

## 8. Solar estimate (optional): `solar_estimate.py`

```bash
pip install numpy pandas "laspy[lazrs]" rasterio shapely pyproj matplotlib scipy pvlib
```
```bash
python solar_estimate.py
```

It runs on its own: it doesn't need `Rooftopreport.py` or its report. Set these at the top
of `solar_estimate.py`:
```python
DOWNLOADS_DIR = r"C:\Users\Kevin\Downloads"
TASK_PREFIX   = "Task-of-2026-07-06T050521206Z"
FACET_SOURCE  = "geojson"   # traced roof faces, or "auto" to find them in the point cloud
```
It needs the point cloud (`<TASK_PREFIX>-georeferenced_model.laz`), plus the traced roof faces
(`<TASK_PREFIX>-measurements.geojson`) unless `FACET_SOURCE = "auto"`. The orthophoto is
optional; it's the background of the maps. In auto mode, leaf-green faces (tree crowns) are
skipped. On a busy lot, a rough `ROOF_ROI_GEOJSON` polygon around the house keeps neighbors out.

The PDF (`solar_estimate_report.pdf`) has:

1. **Options compared:** roof vs. the best ground sites: size, panels, kWh per year, share
   of the household's use, net cost, payback, 25-year savings and cost per kWh.
2. **Roof layout:** panels packed on every face (portrait or landscape, whichever fits more)
   with a border along every edge, skipping vents, chimneys and overhanging branches. Each
   panel is colored by its yearly production **including shade** from trees, the house itself
   and neighbors, simulated from the point cloud. Faces that produce too little (north
   faces, heavy shade) are left off.
3. **Ground-mount site search:** the **whole** point cloud becomes a terrain model. Land is
   ruled out if it has trees, buildings, shrubs, cars or fences, is steeper than 15%, is
   grey pavement or gravel, is near the edge of the drone data, or is inside a keep-out area.
   Sun and shade are simulated across the rest. The best spots for a south-facing array
   (rows spaced so they don't shade each other in winter) are ranked by 25-year value minus
   the trench back to the house. Sites A, B and C are shown with their racks and trench line.
4. **Monthly production** chart and table.

CSV files: `solar_roof_panels.csv` (every panel with its production and shade loss) and
`solar_ground_sites.csv` (each site with its size, cost, payback and center coordinates).

Settings at the top of `solar_estimate.py` (all prices and rates are placeholders):

| Setting | What it does |
|---|---|
| `ANNUAL_USAGE_KWH` | The customer's yearly use, from 12 months of bills. Systems are sized to cover it (`TARGET_OFFSET`). `None` fills the good roof area, and the ground array matches the roof size (or `GROUND_ARRAY_KW`). |
| `PROPERTY_GEOJSON` | Parcel outline (lon/lat GeoJSON, for example from the county GIS). Without it, the search uses the whole mapped area: check property lines yourself. |
| `EXCLUDE_GEOJSON` | Areas to avoid: septic field, well, garden, planned buildings, a driveway the color check missed. |
| `SERVICE_POINT` | `(lon, lat)` of the electric meter. The trench is measured to it instead of the nearest wall of the house. |
| `ELECTRIC_RATE`, `ROOF_COST_PER_W`, `GROUND_COST_PER_W`, `TRENCH_COST_PER_M`, `INCENTIVE_PCT` | Money. The US residential tax credit (25D) ended for systems installed after 2025, so `INCENTIVE_PCT` starts at 0: enter current state or utility incentives. |
| `PANEL_WATTS`, `PANEL_W_M`, `PANEL_L_M` | The module you install |
| `ROOF_SETBACK_M`, `GROUND_MAX_SLOPE_PCT`, `GROUND_SETBACK_M`, `PROPERTY_SETBACK_M` | Code and site limits |

**Weather:** the first run downloads a typical weather year for the location from
[PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/en/) (free, no account) and saves it as
`<TASK_PREFIX>-pvgis_tmy.csv`, so later runs work offline. If the download fails it uses a
clear-sky model reduced by `CLEAR_SKY_FACTOR` and says so on page 1. Treat those numbers as
rough. To use a weather file you already have (PVGIS / NSRDB `.csv`, PVGIS `.json` or `.epw`),
set `WEATHER = "file"` and `WEATHER_FILE`.

**Limits:** trees count as solid all year, so winter shade from leafless trees is overstated.
Shade comes only from objects inside the drone-mapped area (up to 120 m away); PVGIS adds
distant hills. The terrain model assumes buildings and trees are narrower than 25 m.
Nothing checks roof structure, electrical service capacity, utility interconnection, zoning
or buried utilities (call 811 before trenching).

### Compare with public data: `solar_compare.py`

Checks the drone solar analysis against public aerial and satellite data for the same house
and puts the numbers side by side in `solar_comparison_report.pdf` (plus
`solar_comparison.csv`). **Nothing to download by hand, no API keys, no sign-ups:** the
script fetches free public data itself and saves it in `<TASK_PREFIX>-compare_cache/`, so
later runs of the same site work offline (`OFFLINE = True` forces that).

| Source | What it gives |
|---|---|
| **USGS 3DEP lidar** (airborne laser scan, free on AWS; most of the US) | The newest scan covering the house: pitch, direction and area of each roof face, peak height, shade, and a change map of everything taller or lower today |
| **Microsoft building footprints** (traced from satellite / aerial imagery) | Footprint area, how well it matches the drone roof outline, implied eave overhang |
| **PVGIS** (NSRDB satellite in the Americas, SARAH elsewhere, plus ERA5) and **NASA POWER** | Production from each source's weather, averaged over `WEATHER_YEARS` (2016-2020) |

```bash
python solar_compare.py
```
It uses the files set in `solar_estimate.py` and runs that analysis first. The first run
needs internet and can take a minute or two (the USGS index is about 9 MB, plus the lidar
tiles around the site). Any source that can't be fetched is skipped, and the report says so.

The PDF has up to four pages:
1. **Headline numbers:** data dates, points per m² on the roof, sloped roof area, average
   pitch, peak height, building outline, and yearly roof production under today's shade vs
   the lidar's shade and under each weather source. Drone and public data are side by side
   with the differences, plus plain-language reasons for them (age of the lidar, leaf-off
   trees, lidar density, overhang).
2. **Roof:** the orthophoto with the drone faces, the lidar points on the roof and the
   footprint outline. A per-face table compares pitch, direction, sloped area and the lidar
   point count and fit.
3. **What changed, and shade:** height today minus height in the lidar (red = taller now,
   blue = lower now), and shade at the drone's panel spots with each surface.
4. **Weather:** production per orientation and for the roof system with each weather
   source, and a monthly chart. Only the weather changes; the panels and shade stay the same.

The lidar and the drone survey use different height datums, so the lidar is first lined up
on the ground around the house, then fine-tuned on the roof. If the lidar roof doesn't match
the drone roof (built, rebuilt or added to since the scan), the roof comparison is skipped
and the report says so. The change map and the ground-site shade still apply. USGS lidar is
usually flown leaf-off, so it can understate summer tree shade. Set `LIDAR_PROJECT` to use
a specific USGS project instead of the newest one.

## 9. Farm field analysis (optional): `ag_field_analysis.py`

For an ag field flown with the usual grid. It runs on its own from the WebODM orthophoto and
elevation model (`dtm.tif` if you have one, otherwise `dsm.tif`):

    pip install numpy scipy rasterio shapely pyproj matplotlib requests "laspy[lazrs]"
    python ag_field_analysis.py

Set `DOWNLOADS_DIR`, `TASK_PREFIX` and `FIELD_NAME` at the top. The field boundary is the
mapped area, or set `FIELD_GEOJSON` to a boundary polygon (draw it in WebODM like a roof face).
`CROP_STATE = "auto"` decides crop on / off from the green cover; set `"on"` or `"off"` to force it.

**Crop on:** plant health map (VARI from a normal camera; set `BANDS` for NDVI / NDRE from a
multispectral camera), scouting points at the weakest patches (`scouting_points.gpx` / `.csv`),
management zones and a variable-rate prescription (`rx_*.shp`, rate in the `RATE` column).

**Crop off:** soil-color zones with a seeding prescription, and a weed / volunteer spot-spray map
(`rx_spot_spray.shp`).

**Both:** flow paths, gullies (measured from the 3D surface), RUSLE erosion, wet spots and
conservation practice recommendations with NRCS codes. For every gully or concentrated-flow
path it designs both:

- a **WASCOB** series (NRCS 638): embankment location, height, length, storage, riser orifice and
  tile size, a 3D before / after model, sections and a cut / fill table
- a **grassed waterway** (NRCS 412): width, depth and velocity per reach, profile, cut / fill

The designs are also saved as GeoTIFF surfaces and cut/fill grids, LandXML (for GPS machine
control), a 3D mesh (`system_X_wascob_3d.ply`, opens in Windows 3D Viewer / Blender),
`bmp_plan.geojson` and `earthwork.csv`.

With a crop on, the drone only sees the top of the crop, so the bare ground comes from USGS
lidar (free, fetched automatically for most of the US, no key). The lidar also covers
`WATERSHED_BUFFER_M` around the field, so drainage areas include water from the neighbors.
10-year rainfall comes from NOAA Atlas 14 automatically, or set `RAIN_10YR_24HR_IN`. Set the RUSLE
factors (`RUSLE_K` from the soil survey, `RUSLE_C` for your rotation) and `CURVE_NUMBER` for
better numbers. Downloads are cached in `<TASK_PREFIX>-field/cache`.

For accurate designs, fly bare ground (after harvest) with ground control points and turn on the
DTM in WebODM. **The designs are preliminary**: have NRCS or a licensed engineer check and stake
them before building or applying for cost share, and call 811 before digging.

## Other scripts

| File | What it's for |
|---|---|
| `roof_faces_from_laz.ipynb` | Jupyter notebook: finds the house in a WebODM `.laz`, splits the roof into faces (area, pitch, direction), and exports them to GeoTIFF/GeoPackage, an interactive map, and Blender. An automatic alternative to tracing faces in step 6. |
| `roofdetector.py` | Finds roof faces from a LAZ file using slope and aspect. Run it from the QGIS Script Editor. |
| `roof_face_detection_marimo.py` | The same roof-face detection as a standalone [marimo](https://marimo.io) notebook (no QGIS): `marimo edit roof_face_detection_marimo.py` |
| `dji_mission_planner_app.R` | R/Shiny version of the waypoint planner |
| `deer_tpi_analysis.R` | Topographic Position Index (TPI) terrain analysis for deer hunting (separate from the roof pipeline). Run `Rscript deer_tpi_analysis.R <lat> <lon> [radius_miles]` to download USGS elevation, or set `DEM_FILE` |

## Troubleshooting

| Problem | Fix |
|---|---|
| No `.SRT` file next to the MP4 | Video captions were off. Turn them on in DJI Fly camera settings and fly again. |
| `videoimagextraction.py` saves 0 frames | The SRT has no `[latitude: …]` / `[longitude: …]` tags. Open it in a text editor to check its format. |
| WebODM can't line up the images | Raise the overlap (the planner slows the drone to match) or use crosshatch. Make sure the photos have GPS EXIF. |
| DJI Fly still shows the old waypoints | Force-close the app. Check that the KMZ filename exactly matches the original and that you replaced it in the newest folder. |
| `webodm.py` can't connect | Start WebODM with `./webodm.sh start` and open http://localhost:8000 to check it's running. |
| `Rooftopreport.py` can't find its input files | `TASK_PREFIX` must match the start of the file names exactly. |
