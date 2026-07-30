# =============================================================================
# Topographic Position Index (TPI) Analysis for Deer Hunting
# Identifies saddles, benches, ridges, and pinch points from a DEM
# =============================================================================

library(terra)
library(sf)
library(elevatr)     # fetch DEM from AWS terrain tiles
library(leaflet)
library(leafem)
library(dplyr)

# =============================================================================
# 1. DEFINE YOUR STUDY AREA
# =============================================================================
xmin <- -89.10
xmax <- -88.95
ymin <- 37.75
ymax <- 37.85

study_bbox <- st_bbox(
  c(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
  crs = st_crs(4326)
) |> st_as_sfc() |> st_as_sf()

# =============================================================================
# 2. FETCH DEM & PROJECT
# =============================================================================
cat("Fetching DEM...\n")
# Coerce to terra SpatRaster directly via get_elev_raster wrapper
dem_raw <- get_elev_raster(
  locations = study_bbox,
  z         = 13,
  src       = "aws",
  clip      = "bbox"
)
dem <- rast("C:/Users/kevin.turnbow/GIS/pitts.tif")
dem_utm <- project(dem, "EPSG:32616")

cat(sprintf("DEM resolution: %.1f m x %.1f m\n", res(dem_utm)[1], res(dem_utm)[2]))

# =============================================================================
# 3. CALCULATE MULTI-SCALE TPI
# =============================================================================
cat("Calculating TPI...\n")

tpi_focal <- function(dem, w) {
  stopifnot(w %% 2 == 1)
  focal_mean <- focal(dem, w = w, fun = "mean", na.policy = "omit", na.rm = TRUE)
  dem - focal_mean
}

tpi_fine  <- tpi_focal(dem_utm, w = 5)
tpi_broad <- tpi_focal(dem_utm, w = 15)
names(tpi_fine)  <- "tpi_fine"
names(tpi_broad) <- "tpi_broad"

slope_r <- terrain(dem_utm, v = "slope", unit = "degrees")
names(slope_r) <- "slope_deg"

# =============================================================================
# 4. LANDFORM CLASSIFICATION (Weiss 2001)
# =============================================================================
cat("Classifying landforms (Weiss 2001)...\n")

sd_fine  <- global(tpi_fine,  "sd", na.rm = TRUE)[[1]]
sd_broad <- global(tpi_broad, "sd", na.rm = TRUE)[[1]]
slope_threshold <- 5  # degrees

landforms <- ifel(
  tpi_broad < -sd_broad,
  ifel(tpi_fine < -sd_fine, 1, ifel(tpi_fine > sd_fine, 3, 2)),
  ifel(tpi_broad > sd_broad,
       ifel(tpi_fine < -sd_fine, 8, ifel(tpi_fine > sd_fine, 10, 9)),
       ifel(tpi_fine < -sd_fine, 4, ifel(tpi_fine > sd_fine, 7,
                                         ifel(slope_r < slope_threshold, 5, 6))))
)
names(landforms) <- "landform_class"

# =============================================================================
# 5. IDENTIFY SADDLES & PINCH POINTS
# =============================================================================
cat("Extracting saddle and pinch point candidates...\n")

agg_fact <- round(100 / res(dem_utm)[1])   # ~100m grid for thin aggregation
dem_agg  <- aggregate(dem_utm, fact = max(agg_fact, 1))

# Helper function for thinning point features safely
thin_points <- function(pts_raw, min_dist) {
  if (nrow(pts_raw) == 0) return(pts_raw)
  keep <- rep(FALSE, nrow(pts_raw))
  keep[1] <- TRUE
  if (nrow(pts_raw) > 1) {
    for (i in seq(2, nrow(pts_raw))) {
      # Calculate distance against only currently selected points
      dists <- st_distance(pts_raw[i, ], pts_raw[keep, , drop = FALSE])
      if (min(dists) > min_dist) keep[i] <- TRUE
    }
  }
  return(pts_raw[keep, ])
}

# --- SADDLES ---
# --- SADDLES (LOOSENED) ---
saddle_mask <- (
  abs(tpi_fine)  < 2.5  &   # Slightly wider tolerance for the flat "seat" of the saddle
    tpi_broad      > 0.3  &   # Lowered: Just needs to be marginally higher than the macro-average
    tpi_broad      < 5.0  &   # Filters out distinct knobs/peaks
    slope_r        > 2    &   # Lowered: Southern Illinois benches can be quite flat
    slope_r        < 25       # Filters out steep drops
)

saddle_rast <- mask(dem_utm, classify(saddle_mask, cbind(0, NA)))
saddle_pts_raw <- as.points(saddle_rast, na.rm = TRUE) |> st_as_sf()

if (nrow(saddle_pts_raw) > 0) {
  saddle_pts_raw$elev <- terra::extract(dem_utm, vect(saddle_pts_raw))[, 2]
  saddle_pts_raw$cell_id <- cellFromXY(dem_agg, st_coordinates(saddle_pts_raw))
  
  saddle_pts_thin <- saddle_pts_raw |>
    group_by(cell_id) |>
    slice_min(elev, n = 1, with_ties = FALSE) |>
    ungroup() |>
    arrange(elev)
  
  saddle_pts <- thin_points(saddle_pts_thin, units::set_units(60, "m")) |> 
    st_transform(4326)
  saddle_pts$feature_type <- "saddle" # FIXED: Was missing!
  cat(sprintf("  Found %d saddle candidates\n", nrow(saddle_pts)))
} else {
  saddle_pts <- st_sf(feature_type = character(), elev = numeric(), geometry = st_sfc(), crs = 4326)
}

# --- PINCH POINTS ---
pinch_mask <- (
  tpi_fine       > 0.8  &   # Must be a distinct local high point (the ridge spine)
    tpi_fine       > tpi_broad & # CRITICAL: Fine scale peaks above the broad scale (indicates a sharp neck)
    slope_r        > 4    &   # Lowered: Accommodates usable, gentler ridge travel
    slope_r        < 22       # Deer avoid traveling directly along side-hills steeper than this
)
pinch_rast <- mask(dem_utm, classify(pinch_mask, cbind(0, NA)))
pinch_pts_raw <- as.points(pinch_rast, na.rm = TRUE) |> st_as_sf()

if (nrow(pinch_pts_raw) > 0) {
  pinch_pts_raw$elev <- terra::extract(dem_utm, vect(pinch_pts_raw))[, 2]
  pinch_pts_raw$cell_id <- cellFromXY(dem_agg, st_coordinates(pinch_pts_raw))
  
  pinch_pts_thin <- pinch_pts_raw |>
    group_by(cell_id) |>
    slice_max(elev, n = 1, with_ties = FALSE) |>
    ungroup() |>
    arrange(desc(elev))
  
  pinch_pts <- thin_points(pinch_pts_thin, units::set_units(80, "m")) |> 
    st_transform(4326)
  pinch_pts$feature_type <- "pinch_point"
  cat(sprintf("  Found %d pinch point candidates\n", nrow(pinch_pts)))
} else {
  pinch_pts <- st_sf(feature_type = character(), elev = numeric(), geometry = st_sfc(), crs = 4326)
}

# Combine features safely
hunting_features <- bind_rows(
  saddle_pts |> select(feature_type, elev),
  pinch_pts  |> select(feature_type, elev)
)

# =============================================================================
# 6. EXPORT OUTPUTS
# =============================================================================
cat("Writing outputs...\n")
if(nrow(hunting_features) > 0) {
  st_write(hunting_features, "hunting_features.shp", delete_dsn = TRUE, quiet = TRUE)
}
writeRaster(tpi_fine,   "tpi_fine.tif",   overwrite = TRUE)
writeRaster(tpi_broad,  "tpi_broad.tif",  overwrite = TRUE)
writeRaster(landforms,  "landforms.tif",  overwrite = TRUE)

# =============================================================================
# 7. INTERACTIVE LEAFLET MAP
# =============================================================================
cat("Building interactive map...\n")

landforms_wgs <- project(landforms, "EPSG:4326", method = "near")
writeRaster(landforms_wgs, "landforms_wgs84.tif", overwrite = TRUE, datatype = "INT1U")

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
      popup       = ~paste0("<b>", feature_type, "</b><br>Elev: ", round(elev, 1), " m"),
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
    # Pass a custom function directly to labFormat:
    labFormat = function(type, cuts, p) {
      # 'cuts' represents the numeric values (1:10) being evaluated
      return(lf_labels[round(cuts)])
    }
  ) |>
  addLayersControl(
    baseGroups    = c("Topo", "Imagery"),
    overlayGroups = c("Landforms", "Hunting Features"),
    options       = layersControlOptions(collapsed = FALSE)
  )

htmlwidgets::saveWidget(map, "deer_tpi_map.html", selfcontained = TRUE)
cat("Done.\n")