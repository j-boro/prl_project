import logging
import shutil
from ultralytics import YOLO
import config
from log_setup import setup_logging

setup_logging()
log = logging.getLogger(__name__)

run_dir = config.PROJECT_DIR / "runs"
run_dir.mkdir(exist_ok=True)
data_yaml = run_dir / "data.yaml"
data_yaml.write_text(
    f"path: {config.TRAIN_DIR}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    f"names: {config.CLASS_NAMES}\n"
)

log.info("Training %s for %d epochs, image size %d", config.BASE_MODEL, config.EPOCHS, config.IMG_SIZE)
model = YOLO(config.BASE_MODEL)
model.train(data=str(data_yaml), epochs=config.EPOCHS, imgsz=config.IMG_SIZE, batch=config.BATCH,
            project=str(run_dir), name="train", exist_ok=True)

# keep the weights and the main plots in model/, the rest of runs/ is not in git
config.MODEL_DIR.mkdir(exist_ok=True)
shutil.copy(run_dir / "train" / "weights" / "best.pt", config.WEIGHTS)
for name in ["results.png", "results.csv", "confusion_matrix.png", "BoxPR_curve.png"]:
    shutil.copy(run_dir / "train" / name, config.MODEL_DIR / name)

metrics = model.val(data=str(data_yaml), split="test", imgsz=config.IMG_SIZE,
                    project=str(run_dir), name="test", exist_ok=True)
log.info("Test set mAP50 = %.3f, mAP50-95 = %.3f", metrics.box.map50, metrics.box.map)
log.info("Best weights saved to %s", config.WEIGHTS.relative_to(config.PROJECT_DIR))
