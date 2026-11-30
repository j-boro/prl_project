import json
import logging
import cv2
import numpy as np
import config
from geo import pixel_to_latlon
from log_setup import setup_logging

RES_M = 0.25     # m per map pixel
SHRINK = 4

setup_logging()
log = logging.getLogger(__name__)
W, H = config.IMAGE_W, config.IMAGE_H

for folder in config.TEST_DIRS:
    with open(folder / "telemetry.jsonl") as f:
        telemetry = [json.loads(line) for line in f]

    photos = []
    for tel in telemetry:
        altitude = tel["alt_msl_m"] - config.GROUND_ELEVATION_M
        if altitude > config.MAX_ALTITUDE_M:
            continue
        corners = [pixel_to_latlon(u, v, tel, altitude) for u, v in [(0, 0), (W, 0), (W, H), (0, H)]]
        if None not in corners:
            photos.append((tel["file"], corners))
    log.info("%s: %d photos used for the map", folder.name, len(photos))

    lats = [lat for _, corners in photos for lat, lon in corners]
    lons = [lon for _, corners in photos for lat, lon in corners]
    north, south, west, east = max(lats), min(lats), min(lons), max(lons)
    lat_step = RES_M / 111320
    lon_step = RES_M / (111320 * np.cos(np.radians(south)))
    map_w = int((east - west) / lon_step) + 1
    map_h = int((north - south) / lat_step) + 1
    mosaic = np.zeros((map_h, map_w, 3), np.uint8)

    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]]) / SHRINK
    for file, corners in photos:
        img = cv2.resize(cv2.imread(str(folder / file)), (W // SHRINK, H // SHRINK))
        dst = np.float32([[(lon - west) / lon_step, (north - lat) / lat_step] for lat, lon in corners])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img, M, (map_w, map_h))
        covered = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (map_w, map_h)) > 0
        mosaic[covered] = warped[covered]

    mosaic = cv2.convertScaleAbs(mosaic, alpha=2.0)
    out = config.OUTPUT_DIR / f"mosaic_{folder.name}.png"
    cv2.imwrite(str(out), mosaic)
    bounds = {"north": north, "south": south, "west": west, "east": east}
    (config.OUTPUT_DIR / f"mosaic_{folder.name}.json").write_text(json.dumps(bounds, indent=2))
    log.info("Saved %s (%d x %d px, %.0f x %.0f m)", out.name, map_w, map_h, map_w * RES_M, map_h * RES_M)
