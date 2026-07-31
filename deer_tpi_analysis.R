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
# 4. IDENTIFY SADDLES & PINCH POINTS (TIGHTENED)
# =============================================================================
cat("Extracting saddle and pinch point candidates...\n")

agg_fact <- round(100 / res(dem_utm)[1])   
dem_agg  <- aggregate(dem_utm, fact = max(agg_fact, 1))

thin_points <- function(pts_raw, min_dist) {
  if (nrow(pts_raw) == 0) return(pts_raw)
  keep <- rep(FALSE, nrow(pts_raw))
  keep[1] <- TRUE
  if (nrow(pts_raw) > 1) {
    for (i in seq(2, nrow(pts_raw))) {
      dists <- st_distance(pts_raw[i, ], pts_raw[keep, , drop = FALSE])
      if (min(dists) > min_dist) keep[i] <- TRUE
    }
  }
  return(pts_raw[keep, ])
}

# --- SADDLES (Strictly tuned to true ridge depressions) ---
# A saddle must be locally lower than its immediate surroundings (tpi_fine < 0) 
# but sitting on an overall macro-elevation high (tpi_broad > 0).
saddle_mask <- (
  tpi_fine       > -3.0 &
  tpi_fine       < -0.5 &   # Must be a local depression relative to immediate neighborhood
  tpi_broad      > 0.5  &   # Must sit atop the broader ridge network (not a valley floor)
  tpi_broad      < 4.5  &   # Filters out massive peaks
  slope_r        > 3    &   # Filters out dead flats
  slope_r        < 20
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
  
  # Enforce a wider minimum spacing (100m) to isolate primary ridge crossings
  saddle_pts <- thin_points(saddle_pts_thin, units::set_units(100, "m")) |> 
    st_transform(4326)
  saddle_pts$feature_type <- "saddle"
  cat(sprintf("  Found %d refined saddle candidates\n", nrow(saddle_pts)))
} else {
  saddle_pts <- st_sf(feature_type = character(), elev = numeric(), geometry = st_sfc(), crs = 4326)
}

# --- PINCH POINTS (Strictly tuned to ridge finger bottlenecks) ---
pinch_mask <- (
  tpi_fine       > 1.0  &   # Distinct local spine
  tpi_fine       > tpi_broad & # Strongly elevated above broad context
  slope_r        > 6    &   # Confined side-slopes
  slope_r        < 20       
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
  
  pinch_pts <- thin_points(pinch_pts_thin, units::set_units(120, "m")) |> 
    st_transform(4326)
  pinch_pts$feature_type <- "pinch_point"
  cat(sprintf("  Found %d refined pinch point candidates\n", nrow(pinch_pts)))
} else {
  pinch_pts <- st_sf(feature_type = character(), elev = numeric(), geometry = st_sfc(), crs = 4326)
}

hunting_features <- bind_rows(
  saddle_pts |> select(feature_type, elev),
  pinch_pts  |> select(feature_type, elev)
)

# =============================================================================
# 5. EXPORT OUTPUTS & MAP GENERATION
# =============================================================================
cat("Writing outputs...\n")
if(nrow(hunting_features) > 0) {
  st_write(hunting_features, "hunting_features.shp", delete_dsn = TRUE, quiet = TRUE)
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
