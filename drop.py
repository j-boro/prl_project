import csv
import logging
import numpy as np
import config
from geo import offset_latlon
from log_setup import setup_logging

G = 9.81


def simulate_fall(altitude, speed, dt=0.01):
    """Euler integration of the fall. Returns (distance, time, list of (x, z) points)."""
    x, z = 0.0, altitude
    vx, vz = speed, 0.0
    k = 0.5 * config.AIR_DENSITY * config.PAYLOAD_DRAG_COEF * config.PAYLOAD_AREA_M2
    t = 0.0
    path = [(x, z)]
    while z > 0:
        v = np.hypot(vx, vz)
        # drag k*v^2 against the velocity
        ax = -k * v * vx / config.PAYLOAD_MASS_KG
        az = -G - k * v * vz / config.PAYLOAD_MASS_KG
        vx += ax * dt
        vz += az * dt
        x += vx * dt
        z += vz * dt
        t += dt
        path.append((x, z))
    return x, t, path


if __name__ == "__main__":
    setup_logging()
    log = logging.getLogger(__name__)

    distance, fall_time, _ = simulate_fall(config.DROP_ALTITUDE_M, config.DROP_SPEED_MS)
    log.info("Release at %.0f m, %.1f m/s: payload falls %.2f s and travels %.1f m forward",
             config.DROP_ALTITUDE_M, config.DROP_SPEED_MS, fall_time, distance)

    with open(config.OUTPUT_DIR / "targets.csv") as f:
        targets = list(csv.DictReader(f))

    out_file = config.OUTPUT_DIR / "drop_points.csv"
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["folder", "class", "target_lat", "target_lon", "drop_lat", "drop_lon", "heading_deg", "distance_m"])
        for t in targets:
            back = config.DROP_HEADING_DEG + 180
            drop_lat, drop_lon = offset_latlon(float(t["lat"]), float(t["lon"]), distance, back)
            writer.writerow([t["folder"], t["class"], t["lat"], t["lon"], round(drop_lat, 7), round(drop_lon, 7),
                             config.DROP_HEADING_DEG, round(distance, 1)])
            log.info("%s at %s, %s -> release at %.7f, %.7f", t["class"], t["lat"], t["lon"], drop_lat, drop_lon)
    log.info("Saved drop points to %s", out_file.relative_to(config.PROJECT_DIR))
