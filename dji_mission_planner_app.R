library(shiny)
library(leaflet)
library(leaflet.extras)
library(sf)
library(dplyr)
library(zip)

# ── Unit conversion constants ─────────────────────────────────────────────────
FT_PER_M    <- 3.28084
M_PER_FT    <- 1 / FT_PER_M
MPH_PER_MPS <- 2.23694
MPS_PER_MPH <- 1 / MPH_PER_MPS
ACRES_PER_HA<- 2.47105
IN_PER_CM   <- 0.393701
MI_PER_M    <- 1 / 1609.344

# ── Helpers ───────────────────────────────────────────────────────────────────

meters_to_lat <- function(m) m / 111320
meters_to_lon <- function(m, lat) m / (111320 * cos(lat * pi / 180))

poly_area_ha <- function(pts) {
  # Shoelace on lat/lon → approximate m² via local scale
  n <- nrow(pts)
  if (n < 3) return(0)
  ref_lat <- mean(pts$lat)
  x <- pts$lon * 111320 * cos(ref_lat * pi / 180)
  y <- pts$lat * 111320
  i <- seq_len(n)
  j <- c(2:n, 1)
  abs(sum(x[i] * y[j] - x[j] * y[i])) / 2 / 1e4
}

seg_intersect <- function(p1, p2, p3, p4) {
  d1 <- p2 - p1; d2 <- p4 - p3
  cross <- d1[1] * d2[2] - d1[2] * d2[1]
  if (abs(cross) < 1e-12) return(NULL)
  t <- ((p3[1] - p1[1]) * d2[2] - (p3[2] - p1[2]) * d2[1]) / cross
  u <- ((p3[1] - p1[1]) * d1[2] - (p3[2] - p1[2]) * d1[1]) / cross
  if (t >= 0 && t <= 1 && u >= 0 && u <= 1)
    return(p1 + t * d1)
  NULL
}

line_poly_intersect <- function(p1, p2, poly) {
  n <- nrow(poly)
  pts <- list()
  for (i in seq_len(n)) {
    j <- if (i == n) 1L else i + 1L
    ix <- seg_intersect(as.numeric(p1), as.numeric(p2),
                        as.numeric(poly[i, ]), as.numeric(poly[j, ]))
    if (!is.null(ix)) pts[[length(pts) + 1]] <- ix
  }
  if (length(pts) == 0) return(NULL)
  do.call(rbind, pts)
}

# Builds raw per-line point sets (each already boundary-clipped and
# sorted along heading direction), but does NOT flatten to waypoints yet.
generate_grid_lines <- function(poly_pts, spacing, heading_deg) {
  ref_lat <- mean(poly_pts$lat)
  ref_lon <- mean(poly_pts$lon)
  heading <- heading_deg * pi / 180
  perp    <- heading + pi / 2
  
  x <- (poly_pts$lon - ref_lon) * 111320 * cos(ref_lat * pi / 180)
  y <- (poly_pts$lat - ref_lat) * 111320
  diag <- sqrt(diff(range(x))^2 + diff(range(y))^2) * 1.5
  
  n_lines   <- ceiling(diag / spacing) + 1
  start_off <- -(floor(n_lines / 2)) * spacing
  poly_mat  <- as.matrix(poly_pts[, c("lat", "lon")])
  
  lines <- list()
  for (i in seq_len(n_lines)) {
    off    <- start_off + (i - 1) * spacing
    lc_lon <- ref_lon + meters_to_lon(off * cos(perp), ref_lat)
    lc_lat <- ref_lat + meters_to_lat(off * sin(perp))
    half   <- diag / 2
    
    p1 <- c(lc_lat + meters_to_lat(-half * sin(heading)),
            lc_lon + meters_to_lon(-half * cos(heading), ref_lat))
    p2 <- c(lc_lat + meters_to_lat( half * sin(heading)),
            lc_lon + meters_to_lon( half * cos(heading), ref_lat))
    
    pts <- line_poly_intersect(p1, p2, poly_mat)
    if (is.null(pts) || nrow(pts) < 2) next
    
    proj <- pts[, 1] * sin(heading) + pts[, 2] * cos(heading)
    pts  <- pts[order(proj), , drop = FALSE]
    
    lines[[length(lines) + 1]] <- list(pts = pts, heading = heading)
  }
  lines
}

# Splices crossing points from lines_b into each line of lines_a,
# re-sorted along that line's own heading direction.
insert_crossings <- function(lines_a, lines_b) {
  for (a in seq_along(lines_a)) {
    la <- lines_a[[a]]$pts
    extra <- list()
    for (b in seq_along(lines_b)) {
      lb <- lines_b[[b]]$pts
      ix <- seg_intersect(la[1, ], la[nrow(la), ], lb[1, ], lb[nrow(lb), ])
      if (!is.null(ix)) extra[[length(extra) + 1]] <- ix
    }
    if (length(extra) > 0) {
      combined <- rbind(la, do.call(rbind, extra))
      heading  <- lines_a[[a]]$heading
      proj     <- combined[, 1] * sin(heading) + combined[, 2] * cos(heading)
      combined <- combined[order(proj), , drop = FALSE]
      combined <- combined[!duplicated(round(combined, 8)), , drop = FALSE]
      lines_a[[a]]$pts <- combined
    }
  }
  lines_a
}

flatten_lines <- function(lines, altitude) {
  if (length(lines) == 0) return(NULL)
  waypoints <- list()
  reverse <- FALSE
  for (ln in lines) {
    pts <- ln$pts
    if (reverse) pts <- pts[nrow(pts):1, , drop = FALSE]
    reverse <- !reverse
    for (k in seq_len(nrow(pts)))
      waypoints[[length(waypoints) + 1]] <-
      data.frame(lat = pts[k, 1], lon = pts[k, 2], alt = altitude)
  }
  bind_rows(waypoints)
}

generate_mission <- function(poly_pts, altitude, spacing, heading_deg, hatch_mode) {
  lines1 <- generate_grid_lines(poly_pts, spacing, heading_deg)
  if (length(lines1) == 0) return(NULL)
  
  if (identical(hatch_mode, "double")) {
    heading2 <- (heading_deg + 90) %% 180
    lines2 <- generate_grid_lines(poly_pts, spacing, heading2)
    
    lines1 <- insert_crossings(lines1, lines2)
    lines2 <- insert_crossings(lines2, lines1)
    
    wps1 <- flatten_lines(lines1, altitude); if (!is.null(wps1)) wps1$pass <- 1L
    wps2 <- flatten_lines(lines2, altitude); if (!is.null(wps2)) wps2$pass <- 2L
    return(bind_rows(wps1, wps2))
  }
  
  wps1 <- flatten_lines(lines1, altitude)
  if (!is.null(wps1)) wps1$pass <- 1L
  wps1
}

build_kmz <- function(wps, speed, gimbal, output_path) {
  now <- as.character(round(as.numeric(Sys.time()) * 1000))

  wp_xml <- paste(mapply(function(lat, lon, alt, idx) {
    sprintf(
'    <Placemark>
      <Point><coordinates>%.8f,%.8f,%.1f</coordinates></Point>
      <wpml:index>%d</wpml:index>
      <wpml:executeHeight>%.1f</wpml:executeHeight>
      <wpml:waypointSpeed>%.1f</wpml:waypointSpeed>
      <wpml:waypointHeadingParam>
        <wpml:waypointHeadingMode>followWayline</wpml:waypointHeadingMode>
      </wpml:waypointHeadingParam>
      <wpml:waypointTurnParam>
        <wpml:waypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:waypointTurnMode>
      </wpml:waypointTurnParam>
      <wpml:useStraightLine>1</wpml:useStraightLine>
      <wpml:gimbalPitchAngle>%.1f</wpml:gimbalPitchAngle>
    </Placemark>',
      lon, lat, alt, idx, alt, speed, gimbal)
  }, wps$lat, wps$lon, wps$alt, seq_len(nrow(wps)) - 1L,
  SIMPLIFY = TRUE), collapse = "\n")

  cfg <- sprintf(
'  <wpml:missionConfig>
    <wpml:flyToWaylineMode>safely</wpml:flyToWaylineMode>
    <wpml:finishAction>goHome</wpml:finishAction>
    <wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>
    <wpml:executeRCLostAction>goBack</wpml:executeRCLostAction>
    <wpml:takeOffSecurityHeight>20</wpml:takeOffSecurityHeight>
    <wpml:globalTransitionalSpeed>%.1f</wpml:globalTransitionalSpeed>
    <wpml:droneInfo>
      <wpml:droneEnumValue>68</wpml:droneEnumValue>
      <wpml:droneSubEnumValue>0</wpml:droneSubEnumValue>
    </wpml:droneInfo>
  </wpml:missionConfig>', speed)

  template_kml <- paste0(
'<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">
<Document>
  <wpml:author>R-ShinyMissionPlanner</wpml:author>
  <wpml:createTime>', now, '</wpml:createTime>
  <wpml:updateTime>', now, '</wpml:updateTime>
', cfg, '
  <Folder>
    <wpml:templateType>waypoint</wpml:templateType>
    <wpml:templateId>0</wpml:templateId>
    <wpml:autoFlightSpeed>', speed, '</wpml:autoFlightSpeed>
    <wpml:globalHeight>', wps$alt[1], '</wpml:globalHeight>
    <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>
    <wpml:globalWaypointHeadingParam>
      <wpml:waypointHeadingMode>followWayline</wpml:waypointHeadingMode>
    </wpml:globalWaypointHeadingParam>
    <wpml:globalWaypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:globalWaypointTurnMode>
', wp_xml, '
  </Folder>
</Document>
</kml>')

  waylines_wpml <- paste0(
'<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="http://www.dji.com/wpmz/1.0.2">
<Document>
', cfg, '
  <Folder>
    <wpml:templateId>0</wpml:templateId>
    <wpml:waylineId>0</wpml:waylineId>
    <wpml:autoFlightSpeed>', speed, '</wpml:autoFlightSpeed>
    <wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode>
', wp_xml, '
  </Folder>
</Document>
</kml>')

  tmp  <- file.path(tempdir(), paste0("wpmz_", Sys.getpid()))
  wpmz <- file.path(tmp, "wpmz")
  dir.create(wpmz, recursive = TRUE, showWarnings = FALSE)
  writeLines(template_kml,  file.path(wpmz, "template.kml"))
  writeLines(waylines_wpml, file.path(wpmz, "waylines.wpml"))

  zip::zip(output_path,
           files = c("wpmz/template.kml", "wpmz/waylines.wpml"),
           root  = tmp)

  unlink(tmp, recursive = TRUE)
  output_path
}

swath_m <- function(alt, fov_deg) {
  2 * alt * tan((fov_deg / 2) * pi / 180)
}

`%||%` <- function(a, b) if (!is.null(a) && length(a) > 0 && !is.na(a)) a else b

# ── UI ────────────────────────────────────────────────────────────────────────

ui <- fluidPage(
  tags$head(tags$style(HTML("
    body { font-family: 'Segoe UI', sans-serif; background: #f5f6fa; margin: 0; }
    .sidebar { background: #fff; border-right: 1px solid #e0e0e0;
               height: 100vh; overflow-y: auto; padding: 16px; }
    .panel-title { font-size: 13px; font-weight: 700; color: #444;
                   text-transform: uppercase; letter-spacing: .5px;
                   border-bottom: 2px solid #1D9E75; padding-bottom: 4px;
                   margin: 18px 0 10px; }
    .panel-title:first-child { margin-top: 4px; }
    .stat-grid { display: grid; grid-template-columns: 1fr 1fr 1fr;
                 gap: 6px; margin-bottom: 12px; }
    .stat-box  { background: #f0faf6; border: 1px solid #c3e8d8;
                 border-radius: 8px; padding: 8px 6px; text-align: center; }
    .stat-val  { font-size: 18px; font-weight: 700; color: #1D9E75; }
    .stat-lbl  { font-size: 10px; color: #888; margin-top: 1px; }
    .form-control, .selectize-input { font-size: 13px !important; }
    label { font-size: 12px !important; font-weight: 600; color: #555; }
    .btn-primary { background: #1D9E75; border-color: #1D9E75; width: 100%;
                   margin-top: 4px; }
    .btn-primary:hover { background: #178a65; border-color: #178a65; }
    .btn-default { width: 100%; margin-top: 4px; font-size: 13px; }
    .hint { font-size: 10px; color: #999; margin-top: 6px; line-height: 1.4; }
    #map { height: 100vh !important; }
    .status-bar { position: absolute; bottom: 10px; left: 50%;
                  transform: translateX(-50%); background: rgba(0,0,0,.65);
                  color: #fff; padding: 6px 14px; border-radius: 20px;
                  font-size: 12px; pointer-events: none; z-index: 999; }
    .radio-inline { font-size: 12px !important; font-weight: 500 !important; }
  "))),

  fluidRow(
    column(3, class = "sidebar",
      div(class = "panel-title", "✈ DJI Air 3S Mission Planner"),

      div(class = "panel-title", "Flight Parameters"),
      fluidRow(
        column(6, numericInput("altitude", "Altitude (ft AGL)", 262, 33, 1640, 5)),
        column(6, numericInput("speed",    "Speed (mph)",        18,  2,   45, 0.5))
      ),
      fluidRow(
        column(6, numericInput("fov",     "Camera FOV (°)",  84, 20, 150, 1)),
        column(6, numericInput("heading", "Heading (°)",       0,  0, 179, 1))
      ),
      fluidRow(
        column(6, numericInput("gimbal",  "Gimbal pitch (°)", -90, -90, 0, 1)),
        column(6, numericInput("spacing", "Line spacing (ft)", 197,  16, 5280, 1))
      ),

      radioButtons("hatch_mode", "Flight Pattern",
        choices  = c("Single pass" = "single", "Double (crosshatch)" = "double"),
        selected = "single", inline = TRUE
      ),

      div(class = "panel-title", "Overlap"),
      fluidRow(
        column(6,
          tags$label("Side overlap %"),
          sliderInput("side_overlap", NULL, 0, 95, 75, 1, ticks = FALSE)
        ),
        column(6,
          tags$label("Front overlap %"),
          sliderInput("front_overlap", NULL, 0, 95, 85, 1, ticks = FALSE)
        )
      ),

      div(class = "panel-title", "Mission Stats"),
      div(class = "stat-grid",
        div(class = "stat-box", div(class = "stat-val", textOutput("s_wpts", inline=TRUE)), div(class = "stat-lbl", "Waypoints")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_dist", inline=TRUE)), div(class = "stat-lbl", "Distance mi")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_time", inline=TRUE)), div(class = "stat-lbl", "Est. min")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_area", inline=TRUE)), div(class = "stat-lbl", "Area acres")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_gsd",  inline=TRUE)), div(class = "stat-lbl", "GSD in/px")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_swath",inline=TRUE)), div(class = "stat-lbl", "Swath ft"))
      ),

      div(class = "panel-title", "Export"),
      actionButton("gen_grid", "⚡ Generate Grid", class = "btn-primary"),
      br(), br(),
      downloadButton("dl_kmz", "⬇ Download KMZ (DJI Fly)", class = "btn-default"),
      downloadButton("dl_csv", "⬇ Download CSV",           class = "btn-default"),
      br(),
      div(class = "hint",
        "Air 3S / RC 2: create a dummy waypoint mission in DJI Fly, then replace",
        "its KMZ at /Android/data/dji.go.v5/files/waypoint/[folder]/ keeping the original filename.",
        "Double (crosshatch) flies the grid twice — once at your heading, once rotated 90° — for stronger photogrammetry overlap on roof facets."
      ),
      br(),
      actionButton("clear_all", "🗑 Clear All", class = "btn-default btn-sm")
    ),

    column(9, style = "padding:0; position:relative;",
      leafletOutput("map"),
      div(class = "status-bar", textOutput("status", inline = TRUE))
    )
  )
)

# ── Server ────────────────────────────────────────────────────────────────────

server <- function(input, output, session) {

  rv <- reactiveValues(
    poly_pts  = NULL,   # data.frame(lat, lon)
    waypoints = NULL,   # data.frame(lat, lon, alt, pass)  -- alt always in METERS
    status    = "Draw a polygon on the map to define the survey area"
  )

  # ── Base map ────────────────────────────────────────────────────────────────
  output$map <- renderLeaflet({
    leaflet() |>
      addProviderTiles("Esri.WorldImagery", group = "Satellite") |>
      addProviderTiles("OpenStreetMap",     group = "Street") |>
      addLayersControl(baseGroups = c("Satellite", "Street")) |>
      addDrawToolbar(
        polylineOptions  = FALSE,
        circleOptions    = FALSE,
        rectangleOptions = drawRectangleOptions(shapeOptions = drawShapeOptions(color = "#1D9E75")),
        markerOptions    = FALSE,
        circleMarkerOptions = FALSE,
        polygonOptions   = drawPolygonOptions(shapeOptions = drawShapeOptions(color = "#1D9E75")),
        editOptions      = editToolbarOptions()
      ) |>
      setView(-89.2, 37.7, zoom = 13)
  })

  # ── Capture drawn polygon ───────────────────────────────────────────────────
  observeEvent(input$map_draw_new_feature, {
    feat <- input$map_draw_new_feature
    coords <- feat$geometry$coordinates[[1]]
    pts <- data.frame(
      lat = sapply(coords, `[[`, 2),
      lon = sapply(coords, `[[`, 1)
    )
    rv$poly_pts  <- pts
    rv$waypoints <- NULL
    rv$status    <- "Polygon captured. Adjust parameters and click Generate Grid."
  })

  observeEvent(input$map_draw_edited_features, {
    feats <- input$map_draw_edited_features$features
    if (length(feats) == 0) return()
    coords <- feats[[1]]$geometry$coordinates[[1]]
    pts <- data.frame(
      lat = sapply(coords, `[[`, 2),
      lon = sapply(coords, `[[`, 1)
    )
    rv$poly_pts  <- pts
    rv$waypoints <- NULL
    rv$status    <- "Polygon edited. Regenerate grid to update."
  })

  observeEvent(input$map_draw_deleted_features, {
    rv$poly_pts  <- NULL
    rv$waypoints <- NULL
    rv$status    <- "Polygon deleted. Draw a new survey area."
    leafletProxy("map") |>
      clearGroup("grid") |>
      clearGroup("waypoints")
  })

  # ── Overlap ↔ spacing sync (all internal math in meters) ────────────────────
  observeEvent(list(input$side_overlap, input$altitude, input$fov), {
    alt_ft <- input$altitude %||% 262
    fov    <- input$fov      %||% 84
    sw_m   <- swath_m(alt_ft * M_PER_FT, fov)
    side   <- (input$side_overlap %||% 60) / 100
    sp_ft  <- max(1, sw_m * FT_PER_M * (1 - side))
    updateNumericInput(session, "spacing", value = round(sp_ft, 1))
  }, ignoreInit = FALSE)

  observeEvent(input$spacing, {
    alt_ft <- input$altitude %||% 262
    fov    <- input$fov      %||% 84
    sp_ft  <- input$spacing  %||% 197
    sw_m   <- swath_m(alt_ft * M_PER_FT, fov)
    sw_ft  <- sw_m * FT_PER_M
    if (sw_ft > 0) {
      side_pct <- max(0, min(95, (1 - sp_ft / sw_ft) * 100))
      updateSliderInput(session, "side_overlap", value = round(side_pct, 1))
    }
  }, ignoreInit = TRUE)

  # ── Generate grid ───────────────────────────────────────────────────────────
  observeEvent(input$gen_grid, {
    req(rv$poly_pts)

    alt_m <- (input$altitude %||% 262) * M_PER_FT
    sp_m  <- (input$spacing  %||% 197) * M_PER_FT

    wps <- generate_mission(
      poly_pts    = rv$poly_pts,
      altitude    = alt_m,
      spacing     = sp_m,
      heading_deg = input$heading,
      hatch_mode  = input$hatch_mode
    )

    if (is.null(wps) || nrow(wps) == 0) {
      rv$status <- "No waypoints generated — try smaller spacing or larger polygon."
      return()
    }
    rv$waypoints <- wps

    # Draw on map (each pass gets its own polyline so the crosshatch is visible)
    proxy <- leafletProxy("map") |>
      clearGroup("grid") |>
      clearGroup("waypoints")

    for (p in unique(wps$pass)) {
      seg_color <- if (p == 1) "#1D9E75" else "#9E1D5A"
      proxy <- proxy |>
        addPolylines(data = wps[wps$pass == p, ], lat = ~lat, lng = ~lon,
                     color = seg_color, weight = 2, group = "grid")
    }

    proxy |>
      addCircleMarkers(data = wps, lat = ~lat, lng = ~lon,
                       radius = 4, color = "#0F6E56", fillColor = "#1D9E75",
                       fillOpacity = 1, weight = 1.5, group = "waypoints",
                       popup = ~paste0("WP", seq_len(nrow(wps)),
                                       " (pass ", pass, ")",
                                       "<br>", round(lat,6), ", ", round(lon,6),
                                       "<br>Alt: ", round(alt * FT_PER_M), " ft"))

    pattern_txt <- if (input$hatch_mode == "double") "crosshatch (2 passes)" else "single pass"
    rv$status <- paste0("Grid: ", nrow(wps), " waypoints generated (", pattern_txt, ")")
  })

  # ── Stats (display converted to imperial) ───────────────────────────────────
  stats <- reactive({
    wps <- rv$waypoints
    if (is.null(wps) || nrow(wps) < 2)
      return(list(wpts="—", dist="—", time="—", area="—", gsd="—", swath="—"))

    dists <- sqrt(
      (diff(wps$lat) * 111320)^2 +
      (diff(wps$lon) * 111320 * cos(mean(wps$lat) * pi / 180))^2
    )
    total_m   <- sum(dists)
    speed_mps <- (input$speed %||% 18) * MPS_PER_MPH
    sw_m      <- swath_m((input$altitude %||% 262) * M_PER_FT, input$fov %||% 84)
    gsd_cm    <- (sw_m / 4000) * 100

    list(
      wpts  = nrow(wps),
      dist  = round(total_m * MI_PER_M, 2),
      time  = round(total_m / speed_mps / 60, 1),
      area  = round(poly_area_ha(rv$poly_pts) * ACRES_PER_HA, 2),
      gsd   = round(gsd_cm * IN_PER_CM, 2),
      swath = round(sw_m * FT_PER_M, 0)
    )
  })

  output$s_wpts  <- renderText(stats()$wpts)
  output$s_dist  <- renderText(stats()$dist)
  output$s_time  <- renderText(stats()$time)
  output$s_area  <- renderText(stats()$area)
  output$s_gsd   <- renderText(stats()$gsd)
  output$s_swath <- renderText(stats()$swath)
  output$status  <- renderText(rv$status)

  # ── Downloads (KMZ/CSV always written in meters & m/s per DJI WPML spec) ────
  output$dl_kmz <- downloadHandler(
    filename = function() paste0("mission_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".kmz"),
    content  = function(file) {
      req(rv$waypoints)
      speed_mps <- input$speed * MPS_PER_MPH
      build_kmz(rv$waypoints, speed_mps, input$gimbal, file)
    }
  )

  output$dl_csv <- downloadHandler(
    filename = function() paste0("mission_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".csv"),
    content  = function(file) {
      req(rv$waypoints)
      wps <- rv$waypoints
      wps$alt_ft     <- wps$alt * FT_PER_M
      wps$speed_mps  <- input$speed * MPS_PER_MPH
      wps$speed_mph  <- input$speed
      wps$gimbal     <- input$gimbal
      wps$heading    <- 0
      wps$turnMode   <- "AUTO"
      wps$altMode    <- "AGL"
      write.csv(wps, file, row.names = FALSE)
    }
  )

  # ── Clear ───────────────────────────────────────────────────────────────────
  observeEvent(input$clear_all, {
    rv$poly_pts  <- NULL
    rv$waypoints <- NULL
    rv$status    <- "Cleared. Draw a new survey area."
    leafletProxy("map") |>
      clearGroup("grid") |>
      clearGroup("waypoints") |>
      removeDrawToolbar(clearFeatures = TRUE) |>
      addDrawToolbar(
        polylineOptions  = FALSE,
        circleOptions    = FALSE,
        rectangleOptions = drawRectangleOptions(shapeOptions = drawShapeOptions(color = "#1D9E75")),
        markerOptions    = FALSE,
        circleMarkerOptions = FALSE,
        polygonOptions   = drawPolygonOptions(shapeOptions = drawShapeOptions(color = "#1D9E75")),
        editOptions      = editToolbarOptions()
      )
  })
}

shinyApp(ui, server)
