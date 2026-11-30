import csv
import json
import logging
import config
from geo import pixel_to_latlon
from log_setup import setup_logging

setup_logging()
log = logging.getLogger(__name__)

telemetry = {}
for folder in config.TEST_DIRS:
    with open(folder / "telemetry.jsonl") as f:
        for line in f:
            row = json.loads(line)
            telemetry[row["file"]] = row
log.info("Loaded telemetry for %d photos", len(telemetry))

in_file = config.OUTPUT_DIR / "detections.csv"
out_file = config.OUTPUT_DIR / "detections_geo.csv"
with open(in_file) as f_in, open(out_file, "w", newline="") as f_out:
    reader = csv.DictReader(f_in)
    writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames + ["lat", "lon"])
    writer.writeheader()
    for det in reader:
        tel = telemetry.get(det["file"])
        if tel is None or not tel["has_fix"]:
            log.warning("%s: no telemetry or no GPS fix, detection skipped", det["file"])
            continue
        altitude = tel["alt_msl_m"] - config.GROUND_ELEVATION_M
        if altitude > config.MAX_ALTITUDE_M:
            log.info("%s: taken at %.0f m (too high), detection skipped", det["file"], altitude)
            continue
        u = (float(det["x1"]) + float(det["x2"])) / 2
        v = (float(det["y1"]) + float(det["y2"])) / 2
        result = pixel_to_latlon(u, v, tel, altitude)
        if result is None:
            log.warning("%s: ray does not hit the ground, skipped", det["file"])
            continue
        det["lat"], det["lon"] = round(result[0], 7), round(result[1], 7)
        writer.writerow(det)
        log.info("%s: %s at %.7f, %.7f", det["file"], det["class"], det["lat"], det["lon"])

log.info("Saved geolocated detections to %s", out_file.relative_to(config.PROJECT_DIR))
