import numpy as np
import config

EARTH_RADIUS_M = 6378137.0


def rotation_matrix(roll_deg, pitch_deg, yaw_deg):
    """Body frame (forward, right, down) -> North-East-Down."""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pixel_to_latlon(u, v, telemetry, altitude):
    """Pixel (u, v) -> (lat, lon) on flat ground `altitude` metres below the camera."""
    cx, cy = config.IMAGE_W / 2, config.IMAGE_H / 2
    ray_cam = np.array([(u - cx) / config.FOCAL_PX, (v - cy) / config.FOCAL_PX, 1.0])

    # right edge of the image points to the nose, so camera axes = body axes
    ray_body = ray_cam

    roll = telemetry["roll_deg"] + config.CAM_ROLL_OFFSET_DEG
    pitch = telemetry["pitch_deg"] + config.CAM_PITCH_OFFSET_DEG
    north, east, down = rotation_matrix(roll, pitch, telemetry["yaw_deg"]) @ ray_body
    if down <= 0:
        return None

    scale = altitude / down
    north_m, east_m = north * scale, east * scale

    lat = telemetry["lat"] + np.degrees(north_m / EARTH_RADIUS_M)
    lon = telemetry["lon"] + np.degrees(east_m / (EARTH_RADIUS_M * np.cos(np.radians(telemetry["lat"]))))
    return lat, lon


def latlon_to_local(lat, lon, lat0, lon0):
    """(lat, lon) -> (east, north) in metres from (lat0, lon0)."""
    north = np.radians(lat - lat0) * EARTH_RADIUS_M
    east = np.radians(lon - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
    return east, north


def offset_latlon(lat, lon, distance_m, heading_deg):
    """Move a point distance_m metres towards heading_deg."""
    h = np.radians(heading_deg)
    lat2 = lat + np.degrees(distance_m * np.cos(h) / EARTH_RADIUS_M)
    lon2 = lon + np.degrees(distance_m * np.sin(h) / (EARTH_RADIUS_M * np.cos(np.radians(lat))))
    return lat2, lon2
