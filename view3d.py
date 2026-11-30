import csv
import json
import logging
import numpy as np
import plotly.graph_objects as go
from PIL import Image
import config
from drop import simulate_fall
from geo import latlon_to_local
from log_setup import setup_logging

DOWNSCALE = 3
COLORS = {"mannequin": "red", "tent": "deepskyblue"}

setup_logging()
log = logging.getLogger(__name__)

distance, fall_time, path = simulate_fall(config.DROP_ALTITUDE_M, config.DROP_SPEED_MS)
path = np.array(path)
heading = np.radians(config.DROP_HEADING_DEG)
dir_e, dir_n = np.sin(heading), np.cos(heading)
alt = config.DROP_ALTITUDE_M

with open(config.OUTPUT_DIR / "targets.csv") as f:
    targets = list(csv.DictReader(f))

for folder in config.TEST_DIRS:
    bounds = json.loads((config.OUTPUT_DIR / f"mosaic_{folder.name}.json").read_text())
    lat0 = (bounds["north"] + bounds["south"]) / 2
    lon0 = (bounds["west"] + bounds["east"]) / 2

    # plotly can't texture a surface, so: 256-colour palette + matching colorscale
    img = Image.open(config.OUTPUT_DIR / f"mosaic_{folder.name}.png").convert("RGB")
    img = img.resize((img.width // DOWNSCALE, img.height // DOWNSCALE))
    small = img.quantize(256)
    color_number = np.array(small, dtype=float)
    palette = small.getpalette()[:768]
    colorscale = [[i / 255, f"rgb({palette[3*i]},{palette[3*i+1]},{palette[3*i+2]})"] for i in range(256)]
    west_m, north_m = latlon_to_local(bounds["north"], bounds["west"], lat0, lon0)
    east_m, south_m = latlon_to_local(bounds["south"], bounds["east"], lat0, lon0)
    x = np.linspace(west_m, east_m, img.width)
    y = np.linspace(north_m, south_m, img.height)
    z = np.zeros(color_number.shape)
    z[np.array(img).sum(axis=2) == 0] = np.nan
    fig = go.Figure(go.Surface(x=x, y=y, z=z, surfacecolor=color_number, colorscale=colorscale,
                               cmin=0, cmax=255, showscale=False, hoverinfo="skip", name="photo map"))

    with open(folder / "telemetry.jsonl") as f:
        telemetry = [json.loads(line) for line in f]
    e, n = latlon_to_local(np.array([t["lat"] for t in telemetry]), np.array([t["lon"] for t in telemetry]), lat0, lon0)
    h = np.array([t["alt_msl_m"] for t in telemetry]) - config.GROUND_ELEVATION_M
    fig.add_scatter3d(x=e, y=n, z=h, mode="lines", line=dict(color="yellow", width=3),
                      name="recorded flight path")

    first = True
    for t in [t for t in targets if t["folder"] == folder.name]:
        lat, lon = float(t["lat"]), float(t["lon"])
        te, tn = latlon_to_local(lat, lon, lat0, lon0)
        re, rn = te - distance * dir_e, tn - distance * dir_n
        fig.add_scatter3d(x=[te], y=[tn], z=[0], mode="markers", name=t["class"],
                          marker=dict(size=7, color=COLORS[t["class"]], line=dict(color="white", width=2)),
                          hovertext=f'{t["class"]}: {lat:.7f}, {lon:.7f}', hoverinfo="text")
        s = np.array([-60, distance + 20])
        fig.add_scatter3d(x=re + s * dir_e, y=rn + s * dir_n, z=[alt, alt], mode="lines",
                          line=dict(color="white", width=3, dash="dash"),
                          name="planned approach", legendgroup="approach", showlegend=first)
        fig.add_scatter3d(x=re + path[:, 0] * dir_e, y=rn + path[:, 0] * dir_n, z=path[:, 1], mode="lines",
                          line=dict(color="orange", width=6),
                          name="payload fall", legendgroup="fall", showlegend=first)
        fig.add_scatter3d(x=[re], y=[rn], z=[alt], mode="markers",
                          marker=dict(size=5, color="orange", symbol="diamond"),
                          name="release point", legendgroup="release", showlegend=first)
        first = False

    fig.update_layout(
        title=f"{folder.name}: release {distance:.1f} m before the target, fall time {fall_time:.2f} s "
              f"({alt:.0f} m, {config.DROP_SPEED_MS:.0f} m/s, heading {config.DROP_HEADING_DEG:.0f}°)",
        template="plotly_dark",
        scene=dict(aspectmode="data", xaxis_title="east [m]", yaxis_title="north [m]", zaxis_title="height [m]"),
    )
    out = config.OUTPUT_DIR / f"view3d_{folder.name}.html"
    fig.write_html(out)
    log.info("Saved %s", out.relative_to(config.PROJECT_DIR))
