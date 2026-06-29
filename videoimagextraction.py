#current process for extracting images and writing exif data
import cv2
import os
import re
import piexif
from datetime import datetime


def srt_time_to_msec(time_str):
    """Converts an SRT timestamp (HH:MM:SS,mmm) to total milliseconds."""
    try:
        time_str = time_str.replace('.', ',')
        t = datetime.strptime(time_str, "%H:%M:%S,%f")
        delta = t - datetime.strptime("00:00:00,000", "%H:%M:%S,%f")
        return delta.total_seconds() * 1000
    except ValueError:
        return None


def parse_dji_telemetry(text_data):
    """
    Scans the DJI subtitle block for explicit [latitude: ...] and [longitude: ...] tags
    to ensure perfect data extraction for Illinois tracking.
    """
    lat, lon, alt = None, None, 0.0
    try:
        lat_match = re.search(r'\[latitude:\s*([-\d.]+)\]', text_data, re.IGNORECASE)
        lon_match = re.search(r'\[longitude:\s*([-\d.]+)\]', text_data, re.IGNORECASE)
        alt_match = re.search(r'abs_alt:\s*([-\d.]+)', text_data, re.IGNORECASE)

        if lat_match and lon_match:
            lat = lat_match.group(1)
            lon = lon_match.group(1)

        if alt_match:
            alt = alt_match.group(1)

    except Exception as e:
        print(f"Skipping line due to layout variance: {e}")

    return lat, lon, alt


def parse_srt_gps(srt_path):
    """Parses an SRT file and returns a list of dicts with msec timestamps."""
    if not os.path.exists(srt_path):
        print(f"No SRT file found at {srt_path}")
        return None

    with open(srt_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    blocks = content.replace('\r\n', '\n').strip().split('\n\n')
    gps_entries = []

    for block in blocks:
        lines = block.split('\n')
        if len(lines) >= 3:
            time_range = lines[1]
            if ' --> ' in time_range:
                start_time_str = time_range.split(' --> ')[0]
                start_msec = srt_time_to_msec(start_time_str)

                if start_msec is not None:
                    text_data = " ".join(lines[2:])
                    gps_entries.append({"msec": start_msec, "raw_data": text_data})

    return gps_entries


def get_closest_gps(current_msec, gps_data):
    """Finds the telemetry entry closest to the current frame's millisecond timestamp."""
    if not gps_data:
        return None

    closest_entry = min(gps_data, key=lambda x: abs(x['msec'] - current_msec))

    if abs(closest_entry['msec'] - current_msec) > 1500:
        return None

    return closest_entry["raw_data"]


def decimal_to_dms_rational(decimal_degrees):
    """
    Converts a decimal degree value to a tuple of (degrees, minutes, seconds)
    expressed as EXIF rational tuples: ((num, denom), (num, denom), (num, denom)).
    Uses 1/10000 second precision, which is sub-meter for GPS.
    """
    d = abs(decimal_degrees)
    degrees = int(d)
    minutes = int((d - degrees) * 60)
    seconds = round((d - degrees - minutes / 60) * 3600, 6)

    # Express seconds as a rational with denominator 10000
    seconds_rational = (int(seconds * 10000), 10000)

    return (
        (degrees, 1),
        (minutes, 1),
        seconds_rational,
    )


def build_gps_exif(lat_val, lon_val, alt_val):
    """
    Builds a piexif-compatible GPS IFD dictionary.
    GPSLatitudeRef / GPSLongitudeRef use 'N'/'S' and 'E'/'W' byte strings.
    GPSAltitudeRef: 0 = above sea level, 1 = below sea level.
    """
    lat_ref = b'N' if lat_val >= 0 else b'S'
    lon_ref = b'E' if lon_val >= 0 else b'W'

    lat_dms = decimal_to_dms_rational(lat_val)
    lon_dms = decimal_to_dms_rational(lon_val)

    # Altitude as rational (metres, denominator 100 for cm precision)
    alt_abs = abs(float(alt_val))
    alt_ref = 0 if float(alt_val) >= 0 else 1
    alt_rational = (int(alt_abs * 100), 100)

    gps_ifd = {
        piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0),
        piexif.GPSIFD.GPSLatitudeRef: lat_ref,
        piexif.GPSIFD.GPSLatitude: lat_dms,
        piexif.GPSIFD.GPSLongitudeRef: lon_ref,
        piexif.GPSIFD.GPSLongitude: lon_dms,
        piexif.GPSIFD.GPSAltitudeRef: alt_ref,
        piexif.GPSIFD.GPSAltitude: alt_rational,
    }

    return gps_ifd


def write_exif_to_jpeg(file_path, lat_val, lon_val, alt_val):
    """
    Loads an existing JPEG, inserts/replaces the GPS EXIF block, and saves it.
    piexif.insert() handles the JFIF/EXIF marker correctly so the file stays valid.
    """
    try:
        gps_ifd = build_gps_exif(lat_val, lon_val, alt_val)

        # Start with empty IFDs; we only care about GPS for this use-case
        exif_dict = {
            "0th": {},
            "Exif": {},
            "GPS": gps_ifd,
            "1st": {},
        }

        exif_bytes = piexif.dump(exif_dict)
        piexif.insert(exif_bytes, file_path)
        return True

    except Exception as e:
        print(f"  [WARN] EXIF write failed for {file_path}: {e}")
        return False


def extract_video_and_srt(video_path, srt_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    gps_data = parse_srt_gps(srt_path)
    cam = cv2.VideoCapture(video_path)

    if not cam.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    fps = cam.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30

    frame_interval = int(fps)
    frame_count = 0
    saved_count = 0
    exif_written = 0

    csv_path = os.path.join(output_folder, "gps_metadata.csv")

    print("Processing started. Extracting 1 frame/second + writing GPS EXIF to each JPEG...")

    with open(csv_path, "w", encoding="utf-8") as csv_file:
        csv_file.write("SourceFile,GPSLatitude,GPSLatitudeRef,GPSLongitude,GPSLongitudeRef,GPSAltitude\n")

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            current_msec = cam.get(cv2.CAP_PROP_POS_MSEC)

            if frame_count % frame_interval == 0:
                current_sec = int(current_msec / 1000)
                file_name_base = f"frame_{current_sec}s.jpg"
                file_path = os.path.join(output_folder, file_name_base)

                raw_telemetry = get_closest_gps(current_msec, gps_data)
                if raw_telemetry:
                    lat, lon, alt = parse_dji_telemetry(raw_telemetry)

                    if lat and lon:
                        lat_val = float(lat)
                        lon_val = float(lon)
                        alt_val = float(alt)

                        lat_ref = "N" if lat_val >= 0 else "S"
                        lon_ref = "E" if lon_val >= 0 else "W"

                        # Save the JPEG first (cv2.imwrite writes a clean JFIF)
                        cv2.imwrite(file_path, frame)

                        # Then inject GPS EXIF into the saved file
                        ok = write_exif_to_jpeg(file_path, lat_val, lon_val, alt_val)
                        if ok:
                            exif_written += 1

                        # CSV keeps absolute values + ref letters for ExifTool compatibility
                        csv_file.write(
                            f"{file_name_base},{abs(lat_val)},{lat_ref},"
                            f"{abs(lon_val)},{lon_ref},{alt_val}\n"
                        )
                        saved_count += 1

            frame_count += 1

    cam.release()
    print(f"\nExtraction complete!")
    print(f"  Frames saved   : {saved_count}")
    print(f"  EXIF GPS tags  : {exif_written}")
    print(f"  Output folder  : {output_folder}")
    print(f"  CSV metadata   : {csv_path}")
    print("\nTip: open any output JPEG in QGIS, ExifTool, or Windows File Properties "
          "-> Details to confirm the embedded coordinates.")


# --- Execution ---
if __name__ == "__main__":
    VIDEO = "C:\\Users\\Kevin\\Downloads\\DJI_20260628152015_0179_D.MP4"
    SRT   = "C:\\Users\\Kevin\\Downloads\\DJI_20260628152015_0179_D.SRT"
    OUTPUT = "C:\\Users\\Kevin\\Downloads\\drone_output1"

    extract_video_and_srt(VIDEO, SRT, OUTPUT)
