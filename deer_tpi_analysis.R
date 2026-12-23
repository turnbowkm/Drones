# =============================================================================
# Topographic Position Index (TPI) Analysis for Deer Hunting (Tuned)
# =============================================================================

library(terra)
library(sf)
library(leaflet)
library(leafem)
library(dplyr)

# =============================================================================
# SETTINGS: WHERE TO ANALYSE
# =============================================================================
# Fill in LAT / LON (decimal degrees, US only) to download the elevation from
# USGS, or leave them NA to use DEM_FILE. From a terminal you can instead run:
#   Rscript deer_tpi_analysis.R <lat> <lon> [radius_miles]
LAT          <- NA      # e.g.  38.1234
LON          <- NA      # e.g. -88.1234   (negative in the US)
RADIUS_MILES <- 1       # How far around the point to analyse

DEM_FILE     <- "C:/Users/kevin.turnbow/GIS/pitts.tif"

args <- suppressWarnings(as.numeric(commandArgs(trailingOnly = TRUE)))
if (length(args) >= 1) {
  LAT <- args[1]
  LON <- args[2]
  if (length(args) >= 3) RADIUS_MILES <- args[3]
  if (anyNA(c(LAT, LON, RADIUS_MILES))) stop("Usage: Rscript deer_tpi_analysis.R <lat> <lon> [radius_miles]")
}
if (is.na(LAT) != is.na(LON)) stop("Set both LAT and LON, or leave both NA to use DEM_FILE.")

# =============================================================================
# 1. LOAD DEM & PROJECT
# =============================================================================
USGS_RES_M    <- 3     # Cell size requested from USGS
EDGE_BUFFER_M <- 250   # Extra ground so broad TPI is reliable out to the radius

# Best available USGS 3DEP elevation (1 m lidar where flown), in metres
download_3dep <- function(e, epsg) {
  n   <- round(c(e$xmax - e$xmin, e$ymax - e$ymin) / USGS_RES_M)
  url <- paste0(
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage",
    sprintf("?bbox=%.0f,%.0f,%.0f,%.0f", e$xmin, e$ymin, e$xmax, e$ymax),
    "&bboxSR=", epsg, "&imageSR=", epsg, sprintf("&size=%d,%d", n[1], n[2]),
    "&format=tiff&pixelType=F32&interpolation=RSP_BilinearInterpolation&f=image")
  f <- tempfile(fileext = ".tif")
  download.file(url, f, mode = "wb", quiet = TRUE)
  r <- rast(f)
  crs(r) <- paste0("EPSG:", epsg)
  r
}

# Fallback: USGS seamless 1/3 arc-second (~10 m) tiles, named by their NW corner
download_10m <- function(e, epsg) {
  ll    <- project(e, from = paste0("EPSG:", epsg), to = "EPSG:4326") |> extend(0.001)
  tiles <- expand.grid(n = ceiling(ll$ymin):ceiling(ll$ymax),
                       w = ceiling(-ll$xmax):ceiling(-ll$xmin))
  id    <- sprintf("n%02dw%03d", as.integer(tiles$n), as.integer(tiles$w))
  parts <- lapply(paste0("/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/",
                         id, "/USGS_13_", id, ".tif"),
                  function(u) crop(rast(u), ll, snap = "out"))
  r <- if (length(parts) > 1) do.call(merge, parts) else parts[[1]]
  # Tiles are NAD83. Treat as WGS84 (1-2 m apart, well under a cell) so this does
  # not depend on datum-shift grid files being installed.
  crs(r) <- "EPSG:4326"
  project(r, rast(e, resolution = 10, crs = paste0("EPSG:", epsg)), method = "bilinear")
}

check_dem <- function(r) {
  r <- ifel(r < -1000, NA, r)
  rng <- global(r, "range", na.rm = TRUE)
  if (!isTRUE(rng[[2]] > rng[[1]])) stop("no elevation data at this location")
  r
}

centre <- NULL
if (!is.na(LAT)) {
  if (LON > 0) stop("LON is positive: US longitudes are negative, e.g. -88.1234")
  if (LAT < 18 || LAT > 72 || LON < -180 || LON > -65) stop("LAT / LON is outside the US. Is the order lat, lon?")
  if (RADIUS_MILES <= 0 || RADIUS_MILES > 5) stop("RADIUS_MILES must be above 0 and at most 5.")

  radius_m <- RADIUS_MILES * 1609.344
  epsg     <- 32600 + min(floor((LON + 180) / 6) + 1, 60)   # UTM zone for this longitude
  centre   <- st_sfc(st_point(c(LON, LAT)), crs = 4326) |> st_transform(epsg)
  xy       <- unname(round(st_coordinates(centre)[1, ]))
  half     <- ceiling((radius_m + EDGE_BUFFER_M) / 30) * 30
  area     <- ext(xy[1] - half, xy[1] + half, xy[2] - half, xy[2] + half)

  cat(sprintf("Downloading USGS elevation: %.5f, %.5f (%.1f mile radius)...\n", LAT, LON, RADIUS_MILES))
  options(timeout = max(300, getOption("timeout")))
  try_dem <- function(download) {
    tryCatch({
      r <- suppressWarnings(download(area, epsg))
      check_dem(r)
    }, error = function(err) NULL)
  }
  dem_utm <- try_dem(download_3dep)
  if (is.null(dem_utm)) {
    cat("  Detailed USGS data unavailable, trying the 10 m data...\n")
    dem_utm <- try_dem(download_10m)
  }
  if (is.null(dem_utm)) stop("Could not get USGS elevation here. Check LAT / LON and your internet connection.")
  names(dem_utm) <- "elevation"
  writeRaster(dem_utm, "dem_download.tif", overwrite = TRUE)
} else {
  cat("Loading local DEM...\n")
  dem     <- rast(DEM_FILE)
  dem_utm <- project(dem, "EPSG:32616")
}

cat(sprintf("DEM resolution: %.1f m x %.1f m\n", res(dem_utm)[1], res(dem_utm)[2]))

# =============================================================================
# 2. CALCULATE MULTI-SCALE TPI
# =============================================================================
cat("Calculating TPI...\n")

res_m <- res(dem_utm)[1]

TPI_FINE_RADIUS_M  <- 15   # Slightly expanded to capture true saddle width (~30m neighborhood)
TPI_BROAD_RADIUS_M <- 180  # Broad hilltop-vs-valley context

to_odd_cells <- function(radius_m, res_m) {
  w <- round((radius_m * 2) / res_m)
  if (w %% 2 == 0) w <- w + 1
  max(w, 3)
}

w_fine  <- to_odd_cells(TPI_FINE_RADIUS_M,  res_m)
w_broad <- to_odd_cells(TPI_BROAD_RADIUS_M, res_m)

tpi_focal <- function(dem, w) {
  stopifnot(w %% 2 == 1)
  focal_mean <- focal(dem, w = w, fun = "mean", na.policy = "omit", na.rm = TRUE)
  dem - focal_mean
}

tpi_fine  <- tpi_focal(dem_utm, w_fine)
tpi_broad <- tpi_focal(dem_utm, w_broad)
names(tpi_fine)  <- "tpi_fine"
names(tpi_broad) <- "tpi_broad"

slope_r <- terrain(dem_utm, v = "slope", unit = "degrees")
names(slope_r) <- "slope_deg"

# =============================================================================
# 3. LANDFORM CLASSIFICATION (Weiss 2001)
# =============================================================================
cat("Classifying landforms (Weiss 2001)...\n")

sd_fine  <- global(tpi_fine,  "sd", na.rm = TRUE)[[1]]
sd_broad <- global(tpi_broad, "sd", na.rm = TRUE)[[1]]
slope_threshold <- 5

# Codes follow Weiss (2001) and match lf_labels in the map section:
#                 fine low   fine mid            fine high
#   broad low        1          4                    8
#   broad mid        2          5 (flat) / 6         9
#   broad high       3          7                   10
landforms <- ifel(
  tpi_broad < -sd_broad,
  ifel(tpi_fine < -sd_fine, 1, ifel(tpi_fine > sd_fine, 8, 4)),
  ifel(tpi_broad > sd_broad,
       ifel(tpi_fine < -sd_fine, 3, ifel(tpi_fine > sd_fine, 10, 7)),
       ifel(tpi_fine < -sd_fine, 2, ifel(tpi_fine > sd_fine, 9,
                                         ifel(slope_r < slope_threshold, 5, 6))))
)
names(landforms) <- "landform_class"

# =============================================================================
# 4. IDENTIFY SADDLES & PINCH POINTS
# =============================================================================
cat("Extracting saddle and pinch point candidates...\n")

# Starting values: tune these against saddles / trails you already know.
SMOOTH_SIGMA_M      <- 10    # Gaussian smoothing applied before finding saddles
SADDLE_MAX_SLOPE    <- 1.5   # Degrees, on the smoothed DEM (a saddle centre is flat)
SADDLE_MIN_TPI      <- 0.5   # Broad TPI: must sit on high ground, not a valley floor
SADDLE_SEARCH_M     <- 150   # How far to look for the ridge rising / sides falling
SADDLE_MIN_RELIEF_M <- 1     # Ridge must rise, and sides must fall, at least this much
SADDLE_SPACING_M    <- 100

BARRIER_SLOPE       <- 20    # Degrees: steeper ground is treated as a travel barrier
BARRIER_MIN_AREA_M2 <- 500   # Ignore steep patches smaller than this
PINCH_MAX_WIDTH_M   <- 80    # Widest gap between barriers that counts as a pinch
PINCH_MIN_WIDTH_M   <- 20    # Narrower gaps are mostly ravine beds and DEM noise
PINCH_MIN_SQUEEZE   <- 3     # Ground at BOTH ends must be this many times wider
PINCH_LOOK_M        <- 150   # How far each way to look for that wider ground
PINCH_MIN_RUN_M     <- 75    # Travelable ground needed on both ends of the gap
PINCH_SPACING_M     <- 200
PINCH_KEEP          <- 10    # Keep only this many of the strongest pinch points

# Keep points in the order given (best first), dropping any within min_dist (m)
# of a point already kept.
thin_points <- function(pts, min_dist) {
  xy   <- st_coordinates(pts)
  keep <- integer(0)
  for (i in seq_len(nrow(xy))) {
    d <- sqrt((xy[keep, 1] - xy[i, 1])^2 + (xy[keep, 2] - xy[i, 2])^2)
    if (all(d > min_dist)) keep <- c(keep, i)
  }
  pts[keep, ]
}

# Sample raster r outward from each point along bearing theta (radians, one per
# point). Returns a points x distances matrix.
sample_ray <- function(r, xy, theta, dists) {
  x <- outer(cos(theta), dists) + xy[, 1]
  y <- outer(sin(theta), dists) + xy[, 2]
  matrix(terra::extract(r, cbind(c(x), c(y)))[, 1], nrow = nrow(xy))
}

empty_features <- function() {
  st_sf(feature_type = character(), elev = numeric(),
        geometry = st_sfc(crs = crs(dem_utm))) |> st_transform(4326)
}

# --- SADDLES ---
# At the centre of a saddle the ground is flat, curving up along the ridge and
# down off both sides. Look for near-zero slope with opposite curvatures
# (negative Hessian determinant) on a smoothed DEM.
dem_s <- focal(dem_utm, w = focalMat(dem_utm, max(SMOOTH_SIGMA_M, res_m), "Gauss"),
               fun = "sum")
slope_s <- terrain(dem_s, v = "slope", unit = "degrees")

zxx <- focal(dem_s, w = matrix(c(0,0,0, 1,-2,1, 0,0,0), 3, byrow = TRUE) / res_m^2, fun = "sum")
zyy <- focal(dem_s, w = matrix(c(0,1,0, 0,-2,0, 0,1,0), 3, byrow = TRUE) / res_m^2, fun = "sum")
zxy <- focal(dem_s, w = matrix(c(-1,0,1, 0,0,0, 1,0,-1), 3, byrow = TRUE) / (4 * res_m^2), fun = "sum")

# One candidate per flat spot: the cell with the lowest slope within ~15 m
slope_min   <- focal(slope_s, w = to_odd_cells(15, res_m), fun = "min", na.rm = TRUE)
saddle_mask <- slope_s < SADDLE_MAX_SLOPE &
  (zxx * zyy - zxy^2) < -1e-8 &
  tpi_broad > SADDLE_MIN_TPI &
  slope_s <= slope_min

saddle_cells <- cells(saddle_mask, 1)[[1]]
saddle_pts   <- empty_features()

if (length(saddle_cells) > 0) {
  xy <- xyFromCell(dem_utm, saddle_cells)
  z  <- dem_s[saddle_cells][, 1]

  # Direction of strongest upward curvature = the ridge line through the saddle
  ridge_dir <- 0.5 * atan2(2 * zxy[saddle_cells][, 1],
                           zxx[saddle_cells][, 1] - zyy[saddle_cells][, 1])
  dists   <- seq(res_m, SADDLE_SEARCH_M, by = max(res_m, 5))
  offsets <- c(-30, -15, 0, 15, 30) * pi / 180   # allow for a curving ridge

  # Highest rise / deepest fall relative to the saddle, looking one way
  look <- function(dir, sgn) {
    vals <- lapply(offsets, function(o) sgn * (sample_ray(dem_s, xy, dir + o, dists) - z))
    v <- do.call(cbind, vals)
    v[is.na(v)] <- -Inf
    apply(v, 1, max)
  }
  rise <- pmin(look(ridge_dir, 1),           look(ridge_dir + pi, 1))
  fall <- pmin(look(ridge_dir + pi / 2, -1), look(ridge_dir - pi / 2, -1))

  cand <- data.frame(x = xy[, 1], y = xy[, 2], feature_type = "saddle",
                     elev = dem_utm[saddle_cells][, 1],
                     rise_m = rise, fall_m = fall, relief_m = pmin(rise, fall)) |>
    filter(relief_m >= SADDLE_MIN_RELIEF_M) |>
    arrange(desc(relief_m))          # best-defined saddles win when thinning

  if (nrow(cand) > 0) {
    saddle_pts <- st_as_sf(cand, coords = c("x", "y"), crs = crs(dem_utm)) |>
      thin_points(SADDLE_SPACING_M) |>
      st_transform(4326)
  }
}
cat(sprintf("  Found %d saddles\n", nrow(saddle_pts)))

# --- PINCH POINTS ---
# Narrow gaps of travelable ground squeezed between steep slopes. This is terrain
# only: water, field edges and timber lines are not in the DEM. Worked at ~5 m.
dem_p <- aggregate(dem_utm, fact = max(round(5 / res_m), 1), na.rm = TRUE)
res_p <- res(dem_p)[1]

barrier <- terrain(dem_p, v = "slope", unit = "degrees") >= BARRIER_SLOPE
steep   <- patches(ifel(barrier, 1, NA), directions = 8)
steep_n <- freq(steep)
small   <- steep_n$value[steep_n$count * res_p^2 < BARRIER_MIN_AREA_M2]
if (length(small) > 0) barrier[steep %in% small] <- 0

pinch_pts   <- empty_features()
pinch_cells <- integer(0)
if (isTRUE(global(barrier, "max", na.rm = TRUE)[[1]] == 1)) {
  # Candidates: mid-gap cells (locally farthest from a barrier) close to one
  d_barrier   <- mask(distance(ifel(barrier == 1, 1, NA)), barrier)
  d_max       <- focal(d_barrier, w = 3, fun = "max", na.rm = TRUE)
  pinch_cells <- cells(d_barrier > 0 & d_barrier <= PINCH_MAX_WIDTH_M / 2 + res_p &
                         d_barrier >= d_max - res_p / 2, 1)[[1]]
}

if (length(pinch_cells) > 0) {
  xy     <- xyFromCell(dem_p, pinch_cells)
  dists  <- seq(res_p / 2, max(PINCH_MAX_WIDTH_M, PINCH_MIN_RUN_M, PINCH_LOOK_M) + res_p, by = res_p / 2)
  angles <- seq(0, 345, by = 15) * pi / 180

  # Distance from each point to the first barrier in each direction (Inf = none),
  # and how far you can travel before hitting a barrier or the edge of the data
  hit <- run <- opening <- matrix(Inf, nrow(xy), length(angles))
  for (k in seq_along(angles)) {
    v <- sample_ray(barrier, xy, rep(angles[k], nrow(xy)), dists)
    first <- function(m) apply(m, 1, function(b) if (any(b)) dists[which(b)[1]] else Inf)
    hit[, k] <- first(!is.na(v) & v == 1)
    run[, k] <- first(is.na(v) | v == 1)

    # Widest ground reached this way: twice the largest clearance from a barrier
    clear <- sample_ray(d_barrier, xy, rep(angles[k], nrow(xy)), dists)
    clear[is.na(clear) | outer(run[, k], dists, "<=") |
            matrix(dists > PINCH_LOOK_M, nrow(xy), length(dists), byrow = TRUE)] <- 0
    opening[, k] <- 2 * apply(clear, 1, max)
  }
  hit[run < hit] <- Inf              # left the data before reaching a barrier

  # Width = shortest barrier-to-barrier line through the point
  widths <- hit[, 1:12] + hit[, 13:24]
  axis   <- max.col(-replace(widths, is.infinite(widths), 1e9), ties.method = "first")
  width  <- widths[cbind(seq_along(axis), axis)]

  # Best value looking one way through the gap (within 30 degrees of the travel
  # direction, which is perpendicular to the gap)
  look_through <- function(m, centre) {
    v <- sapply(-2:2, function(o) m[cbind(seq_along(axis), (centre + o - 1) %% 24 + 1)])
    apply(matrix(v, nrow = length(axis)), 1, max)
  }
  through <- pmin(look_through(run, axis + 6),     look_through(run, axis + 18))
  ends    <- pmin(look_through(opening, axis + 6), look_through(opening, axis + 18))

  cand <- data.frame(x = xy[, 1], y = xy[, 2], feature_type = "pinch_point",
                     elev = dem_p[pinch_cells][, 1], width_m = width,
                     squeeze = ends / width, through = through) |>
    filter(width_m >= PINCH_MIN_WIDTH_M, width_m <= PINCH_MAX_WIDTH_M,
           through >= PINCH_MIN_RUN_M, squeeze >= PINCH_MIN_SQUEEZE) |>
    arrange(desc(squeeze)) |>        # strongest funnels win when thinning
    select(-through)

  if (nrow(cand) > 0) {
    pinch_pts <- st_as_sf(cand, coords = c("x", "y"), crs = crs(dem_utm)) |>
      thin_points(PINCH_SPACING_M) |>
      st_transform(4326)
  }
}
cat(sprintf("  Found %d pinch points\n", nrow(pinch_pts)))

hunting_features <- bind_rows(saddle_pts, pinch_pts)
if (!is.null(centre) && nrow(hunting_features) > 0) {
  # Drop anything in the edge buffer, where TPI is unreliable
  d <- st_distance(st_transform(hunting_features, st_crs(centre)), centre)
  hunting_features <- hunting_features[as.numeric(d) <= radius_m, ]
  cat(sprintf("  %d features within %.1f miles\n", nrow(hunting_features), RADIUS_MILES))
}
for (col in c("rise_m", "fall_m", "relief_m", "width_m", "squeeze")) {
  if (!col %in% names(hunting_features)) {
    hunting_features[[col]] <- rep(NA_real_, nrow(hunting_features))
  }
}

# Rank within each type, 1 = best (points are already in best-first order)
hunting_features <- hunting_features |>
  group_by(feature_type) |>
  mutate(rank = row_number()) |>
  ungroup() |>
  filter(feature_type != "pinch_point" | rank <= PINCH_KEEP)
cat(sprintf("  Keeping %d saddles and %d pinch points\n",
            sum(hunting_features$feature_type == "saddle"),
            sum(hunting_features$feature_type == "pinch_point")))

# =============================================================================
# 5. EXPORT OUTPUTS & MAP GENERATION
# =============================================================================
cat("Writing outputs...\n")
if(nrow(hunting_features) > 0) {
  st_write(hunting_features, "hunting_features.shp", delete_dsn = TRUE, quiet = TRUE)
} else {
  cat("  No features found: any existing hunting_features.shp is from an earlier run\n")
}
writeRaster(tpi_fine,   "tpi_fine.tif",   overwrite = TRUE)
writeRaster(tpi_broad,  "tpi_broad.tif",  overwrite = TRUE)
writeRaster(landforms,  "landforms.tif",  overwrite = TRUE)

cat("Building interactive map...\n")

landforms_wgs <- project(landforms, "EPSG:4326", method = "near")
writeRaster(landforms_wgs, "landforms_wgs84.tif", overwrite = TRUE, datatype = "INT1U")

slope_rad  <- terrain(dem_utm, v = "slope",  unit = "radians")
aspect_rad <- terrain(dem_utm, v = "aspect", unit = "radians")
hillshade  <- shade(slope_rad, aspect_rad, angle = 45, direction = 315)
names(hillshade) <- "hillshade"

hillshade_wgs <- project(hillshade, "EPSG:4326", method = "bilinear")
writeRaster(hillshade_wgs, "dem_hillshade_wgs84.tif", overwrite = TRUE)

dem_wgs <- project(dem_utm, "EPSG:4326", method = "bilinear")
writeRaster(dem_wgs, "dem_elevation_wgs84.tif", overwrite = TRUE)
elev_range <- as.numeric(global(dem_utm, "range", na.rm = TRUE))

elev_pal_colors <- c("#0b6623","#4a9c2d","#a4c639","#e5d24a",
                     "#d9a441","#b06b34","#8b4a2b","#6e3c2b",
                     "#8c8c8c","#e8e8e8")

colors_vector <- c("#1a5276","#2980b9","#76d7c4","#a9dfbf","#f9e79f",
                   "#f0b27a","#e59866","#d35400","#922b21","#641e16")

feat_pal <- colorFactor(
  palette = c("#f1c40f", "#e74c3c"),
  domain  = c("saddle", "pinch_point")
)

lf_pal <- colorNumeric(palette = colors_vector, domain = 1:10, na.color = "transparent")
lf_labels <- c("1-Canyon","2-Shallow valley","3-Upland drain","4-U-valley","5-Plain",
               "6-Open slope","7-Upper slope","8-Local ridge","9-Mid ridge","10-High ridge")

map <- leaflet() |>
  addProviderTiles("Esri.WorldTopoMap", group = "Topo") |>
  addProviderTiles("Esri.WorldImagery",  group = "Imagery") |>
  addGeotiff(
    file = "dem_hillshade_wgs84.tif",
    colorOptions = colorOptions(palette = gray.colors(10, start = 0, end = 1),
                                domain = c(0, 1), na.color = "transparent"),
    opacity = 1,
    group   = "DEM Hillshade"
  ) |>
  addGeotiff(
    file = "dem_elevation_wgs84.tif",
    colorOptions = colorOptions(
      palette  = elev_pal_colors,
      domain   = elev_range,
      na.color = "transparent"
    ),
    opacity = 1,
    group   = "DEM Elevation"
  ) |>
  addGeotiff(
    file = "landforms_wgs84.tif",
    colorOptions = colorOptions(
      palette  = colors_vector,
      domain   = c(1, 10),
      na.color = "transparent"
    ),
    opacity = 0.55,
    group   = "Landforms"
  )

if (nrow(hunting_features) > 0) {
  map <- map |>
    addCircleMarkers(
      data        = hunting_features,
      color       = ~feat_pal(feature_type),
      fillColor   = ~feat_pal(feature_type),
      fillOpacity = 0.85,
      radius      = 6,
      weight      = 1,
      popup       = ~paste0("<b>", feature_type, " #", rank, "</b><br>Elev: ", round(elev, 1), " m",
                            ifelse(is.na(relief_m), "",
                                   paste0("<br>Ridge rise: ", round(rise_m, 1), " m",
                                          "<br>Side fall: ", round(fall_m, 1), " m")),
                            ifelse(is.na(width_m), "",
                                   paste0("<br>Gap width: ", round(width_m), " m",
                                          "<br>Opens to: ", round(squeeze, 1), "x wider both ends"))),
      group       = "Hunting Features"
    ) |>
    addLegend(
      position = "bottomright",
      pal      = feat_pal,
      values   = hunting_features$feature_type,
      title    = "Feature Type"
    )
}

map <- map |>
  addLegend(
    position  = "bottomleft",
    pal       = lf_pal,
    values    = 1:10,
    title     = "Landform Class",
    labFormat = function(type, cuts, p) {
      return(lf_labels[round(cuts)])
    }
  ) |>
  addLayersControl(
    baseGroups    = c("Topo", "Imagery", "DEM Hillshade", "DEM Elevation"),
    overlayGroups = c("Landforms", "Hunting Features"),
    options       = layersControlOptions(collapsed = FALSE)
  ) |>
  hideGroup("Landforms")

htmlwidgets::saveWidget(map, "deer_tpi_map.html", selfcontained = TRUE)
cat("Done.\n")
