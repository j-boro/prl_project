import csv
import json
import logging
import folium
import config
from log_setup import setup_logging

setup_logging()
log = logging.getLogger(__name__)


def read_csv(name):
    with open(config.OUTPUT_DIR / name) as f:
        return list(csv.DictReader(f))


colors = {"mannequin": "red", "tent": "blue"}

paths = {}
for folder in config.TEST_DIRS:
    with open(folder / "telemetry.jsonl") as f:
        paths[folder.name] = [(r["lat"], r["lon"]) for r in map(json.loads, f)]

all_points = [p for path in paths.values() for p in path]
centre = [sum(p[0] for p in all_points) / len(all_points), sum(p[1] for p in all_points) / len(all_points)]
m = folium.Map(location=centre, zoom_start=17, max_zoom=22, tiles="Esri.WorldImagery")

for folder in config.TEST_DIRS:
    b = json.loads((config.OUTPUT_DIR / f"mosaic_{folder.name}.json").read_text())
    folium.raster_layers.ImageOverlay(str(config.OUTPUT_DIR / f"mosaic_{folder.name}.png"),
                                      bounds=[[b["south"], b["west"]], [b["north"], b["east"]]],
                                      name=f"photo map {folder.name}").add_to(m)

for name, path in paths.items():
    folium.PolyLine(path, color="yellow", weight=2, tooltip=name).add_to(m)

for d in read_csv("detections_geo.csv"):
    folium.CircleMarker([float(d["lat"]), float(d["lon"])], radius=3, color=colors[d["class"]],
                        tooltip=f'{d["class"]} {d["conf"]} {d["file"]}').add_to(m)

for t in read_csv("targets.csv"):
    folium.Marker([float(t["lat"]), float(t["lon"])], tooltip=f'{t["class"]} ({t["sightings"]} sightings)',
                  icon=folium.Icon(color=colors[t["class"]])).add_to(m)

for p in read_csv("drop_points.csv"):
    drop, target = [float(p["drop_lat"]), float(p["drop_lon"])], [float(p["target_lat"]), float(p["target_lon"])]
    folium.CircleMarker(drop, radius=6, color="orange", fill=True, tooltip="release point").add_to(m)
    folium.PolyLine([drop, target], color="orange", dash_array="5").add_to(m)

folium.LayerControl().add_to(m)
m.save(config.OUTPUT_DIR / "map.html")
log.info("Map saved to %s", (config.OUTPUT_DIR / "map.html").relative_to(config.PROJECT_DIR))
