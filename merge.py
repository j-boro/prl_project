import csv
import logging
import numpy as np
from sklearn.cluster import DBSCAN
import config
from geo import latlon_to_local
from log_setup import setup_logging

setup_logging()
log = logging.getLogger(__name__)

with open(config.OUTPUT_DIR / "detections_geo.csv") as f:
    detections = list(csv.DictReader(f))

targets = []
# each folder is a separate flight
for folder in [d.name for d in config.TEST_DIRS]:
    for cls in config.CLASS_NAMES:
        rows = [d for d in detections if d["folder"] == folder and d["class"] == cls]
        if not rows:
            log.warning("%s: no %s detections", folder, cls)
            continue
        latlon = np.array([[float(d["lat"]), float(d["lon"])] for d in rows])
        east, north = latlon_to_local(latlon[:, 0], latlon[:, 1], latlon[0, 0], latlon[0, 1])
        metres = np.column_stack([east, north])
        labels = DBSCAN(eps=config.MERGE_RADIUS_M, min_samples=config.MIN_SIGHTINGS).fit_predict(metres)

        noise = int(np.sum(labels == -1))
        if noise:
            log.info("%s: %d single %s detections ignored", folder, noise, cls)
        for label in sorted(set(labels) - {-1}):
            group = latlon[labels == label]
            lat, lon = np.median(group, axis=0)
            targets.append({"folder": folder, "class": cls, "lat": round(lat, 7), "lon": round(lon, 7), "sightings": len(group)})
            log.info("%s: %s at %.7f, %.7f (%d sightings)", folder, cls, lat, lon, len(group))

out_file = config.OUTPUT_DIR / "targets.csv"
with open(out_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["folder", "class", "lat", "lon", "sightings"])
    writer.writeheader()
    writer.writerows(targets)
log.info("Saved %d targets to %s", len(targets), out_file.relative_to(config.PROJECT_DIR))
