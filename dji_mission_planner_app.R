library(shiny)
library(leaflet)
library(leaflet.extras)
library(sf)
library(dplyr)
library(zip)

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

generate_grid <- function(poly_pts, altitude, spacing, heading_deg) {
  # poly_pts: data.frame(lat, lon)
  ref_lat <- mean(poly_pts$lat)
  ref_lon <- mean(poly_pts$lon)
  heading <- heading_deg * pi / 180
  perp    <- heading + pi / 2

  # bounding diagonal
  x <- (poly_pts$lon - ref_lon) * 111320 * cos(ref_lat * pi / 180)
  y <- (poly_pts$lat - ref_lat) * 111320
  diag <- sqrt(diff(range(x))^2 + diff(range(y))^2) * 1.5

  n_lines   <- ceiling(diag / spacing) + 1
  start_off <- -(floor(n_lines / 2)) * spacing

  # polygon in lat/lon matrix form
  poly_mat <- as.matrix(poly_pts[, c("lat", "lon")])

  waypoints <- list()
  reverse   <- FALSE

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

    # sort along heading direction
    proj  <- pts[, 1] * sin(heading) + pts[, 2] * cos(heading)
    pts   <- pts[order(proj), , drop = FALSE]
    if (reverse) pts <- pts[nrow(pts):1, , drop = FALSE]
    reverse <- !reverse

    for (k in seq_len(nrow(pts))) {
      waypoints[[length(waypoints) + 1]] <-
        data.frame(lat = pts[k, 1], lon = pts[k, 2], alt = altitude)
    }
  }

  if (length(waypoints) == 0) return(NULL)
  bind_rows(waypoints)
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
  "))),

  fluidRow(
    column(3, class = "sidebar",
      div(class = "panel-title", "✈ DJI Air 3S Mission Planner"),

      div(class = "panel-title", "Flight Parameters"),
      fluidRow(
        column(6, numericInput("altitude", "Altitude (m AGL)", 80, 10, 500, 5)),
        column(6, numericInput("speed",    "Speed (m/s)",       8,  1,  20, 0.5))
      ),
      fluidRow(
        column(6, numericInput("fov",     "Camera FOV (°)",  84, 20, 150, 1)),
        column(6, numericInput("heading", "Heading (°)",       0,  0, 179, 1))
      ),
      fluidRow(
        column(6, numericInput("gimbal",  "Gimbal pitch (°)", -90, -90, 0, 1)),
        column(6, numericInput("spacing", "Line spacing (m)",  60,   5, 500, 1))
      ),

      div(class = "panel-title", "Overlap"),
      fluidRow(
        column(6,
          tags$label("Side overlap %"),
          sliderInput("side_overlap", NULL, 0, 95, 60, 1, ticks = FALSE)
        ),
        column(6,
          tags$label("Front overlap %"),
          sliderInput("front_overlap", NULL, 0, 95, 75, 1, ticks = FALSE)
        )
      ),

      div(class = "panel-title", "Mission Stats"),
      div(class = "stat-grid",
        div(class = "stat-box", div(class = "stat-val", textOutput("s_wpts", inline=TRUE)), div(class = "stat-lbl", "Waypoints")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_dist", inline=TRUE)), div(class = "stat-lbl", "Distance km")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_time", inline=TRUE)), div(class = "stat-lbl", "Est. min")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_area", inline=TRUE)), div(class = "stat-lbl", "Area ha")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_gsd",  inline=TRUE)), div(class = "stat-lbl", "GSD cm/px")),
        div(class = "stat-box", div(class = "stat-val", textOutput("s_swath",inline=TRUE)), div(class = "stat-lbl", "Swath m"))
      ),

      div(class = "panel-title", "Export"),
      actionButton("gen_grid", "⚡ Generate Grid", class = "btn-primary"),
      br(), br(),
      downloadButton("dl_kmz", "⬇ Download KMZ (DJI Fly)", class = "btn-default"),
      downloadButton("dl_csv", "⬇ Download CSV",           class = "btn-default"),
      br(),
      div(class = "hint",
        "Air 3S / RC 2: create a dummy waypoint mission in DJI Fly, then replace",
        "its KMZ at /Android/data/dji.go.v5/files/waypoint/[folder]/ keeping the original filename."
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
    waypoints = NULL,   # data.frame(lat, lon, alt)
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

  # ── Overlap ↔ spacing sync ──────────────────────────────────────────────────
  observeEvent(list(input$side_overlap, input$altitude, input$fov), {
    alt  <- input$altitude %||% 80
    fov  <- input$fov      %||% 84
    sw   <- swath_m(alt, fov)
    side <- (input$side_overlap %||% 60) / 100
    sp   <- max(1, sw * (1 - side))
    updateNumericInput(session, "spacing", value = round(sp, 1))
  }, ignoreInit = FALSE)

  observeEvent(input$spacing, {
    alt <- input$altitude %||% 80
    fov <- input$fov      %||% 84
    sp  <- input$spacing  %||% 60
    sw  <- swath_m(alt, fov)
    if (sw > 0) {
      side_pct <- max(0, min(95, (1 - sp / sw) * 100))
      updateSliderInput(session, "side_overlap", value = round(side_pct, 1))
    }
  }, ignoreInit = TRUE)

  # ── Generate grid ───────────────────────────────────────────────────────────
  observeEvent(input$gen_grid, {
    req(rv$poly_pts)
    wps <- generate_grid(
      poly_pts    = rv$poly_pts,
      altitude    = input$altitude,
      spacing     = input$spacing,
      heading_deg = input$heading
    )
    if (is.null(wps) || nrow(wps) == 0) {
      rv$status <- "No waypoints generated — try smaller spacing or larger polygon."
      return()
    }
    rv$waypoints <- wps

    # Draw on map
    leafletProxy("map") |>
      clearGroup("grid") |>
      clearGroup("waypoints") |>
      addPolylines(data = wps, lat = ~lat, lng = ~lon,
                   color = "#1D9E75", weight = 2, group = "grid") |>
      addCircleMarkers(data = wps, lat = ~lat, lng = ~lon,
                       radius = 4, color = "#0F6E56", fillColor = "#1D9E75",
                       fillOpacity = 1, weight = 1.5, group = "waypoints",
                       popup = ~paste0("WP", seq_len(nrow(wps)),
                                       "<br>", round(lat,6), ", ", round(lon,6),
                                       "<br>Alt: ", alt, " m"))

    rv$status <- paste0("Grid: ", nrow(wps), " waypoints generated")
  })

  # ── Stats ───────────────────────────────────────────────────────────────────
  stats <- reactive({
    wps <- rv$waypoints
    if (is.null(wps) || nrow(wps) < 2)
      return(list(wpts="—", dist="—", time="—", area="—", gsd="—", swath="—"))

    dists <- sqrt(
      (diff(wps$lat) * 111320)^2 +
      (diff(wps$lon) * 111320 * cos(mean(wps$lat) * pi / 180))^2
    )
    total_m  <- sum(dists)
    speed    <- input$speed %||% 8
    sw       <- swath_m(input$altitude %||% 80, input$fov %||% 84)
    gsd_cm   <- (sw / 4000) * 100

    list(
      wpts  = nrow(wps),
      dist  = round(total_m / 1000, 2),
      time  = round(total_m / speed / 60, 1),
      area  = round(poly_area_ha(rv$poly_pts), 1),
      gsd   = round(gsd_cm, 1),
      swath = round(sw, 0)
    )
  })

  output$s_wpts  <- renderText(stats()$wpts)
  output$s_dist  <- renderText(stats()$dist)
  output$s_time  <- renderText(stats()$time)
  output$s_area  <- renderText(stats()$area)
  output$s_gsd   <- renderText(stats()$gsd)
  output$s_swath <- renderText(stats()$swath)
  output$status  <- renderText(rv$status)

  # ── Downloads ───────────────────────────────────────────────────────────────
  output$dl_kmz <- downloadHandler(
    filename = function() paste0("mission_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".kmz"),
    content  = function(file) {
      req(rv$waypoints)
      build_kmz(rv$waypoints, input$speed, input$gimbal, file)
    }
  )

  output$dl_csv <- downloadHandler(
    filename = function() paste0("mission_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".csv"),
    content  = function(file) {
      req(rv$waypoints)
      wps <- rv$waypoints
      wps$speed      <- input$speed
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

`%||%` <- function(a, b) if (!is.null(a) && length(a) > 0 && !is.na(a)) a else b

shinyApp(ui, server)
