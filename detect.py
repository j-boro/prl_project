import csv
import logging
from ultralytics import YOLO
import config
from log_setup import setup_logging

setup_logging()
log = logging.getLogger(__name__)

model = YOLO(str(config.WEIGHTS))
out_file = config.OUTPUT_DIR / "detections.csv"

with open(out_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["folder", "file", "class", "conf", "x1", "y1", "x2", "y2"])
    for folder in config.TEST_DIRS:
        log.info("Detecting in %s", folder.name)
        # stream=True: one image at a time, otherwise the GPU runs out of memory
        for result in model.predict(str(folder), conf=config.CONF_THRESHOLD, imgsz=config.IMG_SIZE,
                                    stream=True, verbose=False):
            file_name = result.path.split("/")[-1]
            for box in result.boxes:
                cls = config.CLASS_NAMES[int(box.cls)]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                writer.writerow([folder.name, file_name, cls, round(float(box.conf), 3),
                                 round(x1), round(y1), round(x2), round(y2)])
                log.info("%s: %s conf=%.2f", file_name, cls, float(box.conf))

log.info("Saved detections to %s", out_file.relative_to(config.PROJECT_DIR))
