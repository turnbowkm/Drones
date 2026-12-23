# =============================================================================
# Topographic Position Index (TPI) Analysis for Deer Hunting (Tuned)
# =============================================================================

library(terra)
library(sf)
library(leaflet)
library(leafem)
library(dplyr)

# =============================================================================
# 1. LOAD LOCAL DEM & PROJECT
# =============================================================================
cat("Loading local DEM...\n")
dem <- rast("C:/Users/kevin.turnbow/GIS/pitts.tif")
dem_utm <- project(dem, "EPSG:32616")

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
PINCH_MIN_RUN_M     <- 75    # Travelable ground needed on both ends of the gap
PINCH_SPACING_M     <- 120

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
  dists  <- seq(res_p / 2, max(PINCH_MAX_WIDTH_M, PINCH_MIN_RUN_M) + res_p, by = res_p / 2)
  angles <- seq(0, 345, by = 15) * pi / 180

  # Distance from each point to the first barrier in each direction (Inf = none),
  # and how far you can travel before hitting a barrier or the edge of the data
  hit <- run <- matrix(Inf, nrow(xy), length(angles))
  for (k in seq_along(angles)) {
    v <- sample_ray(barrier, xy, rep(angles[k], nrow(xy)), dists)
    first <- function(m) apply(m, 1, function(b) if (any(b)) dists[which(b)[1]] else Inf)
    hit[, k] <- first(!is.na(v) & v == 1)
    run[, k] <- first(is.na(v) | v == 1)
  }
  hit[run < hit] <- Inf              # left the data before reaching a barrier

  # Width = shortest barrier-to-barrier line through the point
  widths <- hit[, 1:12] + hit[, 13:24]
  axis   <- max.col(-replace(widths, is.infinite(widths), 1e9), ties.method = "first")
  width  <- widths[cbind(seq_along(axis), axis)]

  # Open travel both ways through the gap (within 30 degrees of perpendicular)
  open_run <- function(centre) {
    reach <- sapply(-2:2, function(o) run[cbind(seq_along(axis), (centre + o - 1) %% 24 + 1)])
    apply(matrix(reach, nrow = length(axis)), 1, max)
  }
  through <- pmin(open_run(axis + 6), open_run(axis + 18))

  cand <- data.frame(x = xy[, 1], y = xy[, 2], feature_type = "pinch_point",
                     elev = dem_p[pinch_cells][, 1], width_m = width, through = through) |>
    filter(width_m <= PINCH_MAX_WIDTH_M, through >= PINCH_MIN_RUN_M) |>
    arrange(width_m) |>              # narrowest gaps win when thinning
    select(-through)

  if (nrow(cand) > 0) {
    pinch_pts <- st_as_sf(cand, coords = c("x", "y"), crs = crs(dem_utm)) |>
      thin_points(PINCH_SPACING_M) |>
      st_transform(4326)
  }
}
cat(sprintf("  Found %d pinch points\n", nrow(pinch_pts)))

hunting_features <- bind_rows(saddle_pts, pinch_pts)
for (col in c("rise_m", "fall_m", "relief_m", "width_m")) {
  if (!col %in% names(hunting_features)) {
    hunting_features[[col]] <- rep(NA_real_, nrow(hunting_features))
  }
}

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
      popup       = ~paste0("<b>", feature_type, "</b><br>Elev: ", round(elev, 1), " m",
                            ifelse(is.na(relief_m), "",
                                   paste0("<br>Ridge rise: ", round(rise_m, 1), " m",
                                          "<br>Side fall: ", round(fall_m, 1), " m")),
                            ifelse(is.na(width_m), "",
                                   paste0("<br>Gap width: ", round(width_m), " m"))),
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
