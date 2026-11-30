from pathlib import Path

PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR.parent / "dataset"
TRAIN_DIR = DATASET_DIR / "train_data"
TEST_DIRS = [DATASET_DIR / "zdjecia2", DATASET_DIR / "zdjecia3"]
OUTPUT_DIR = PROJECT_DIR / "output"
LOG_FILE = OUTPUT_DIR / "stage1.log"

# detector
CLASS_NAMES = ["mannequin", "tent"]
BASE_MODEL = "yolo11s.pt"
EPOCHS = 50
IMG_SIZE = 960
BATCH = 12
MODEL_DIR = PROJECT_DIR / "model"
WEIGHTS = MODEL_DIR / "best.pt"
CONF_THRESHOLD = 0.4

# camera: AR0234 (1920x1200, 3 um pixel), 8 mm lens
IMAGE_W, IMAGE_H = 1920, 1200
PIXEL_SIZE_MM = 0.003
FOCAL_MM = 8.0
FOCAL_PX = FOCAL_MM / PIXEL_SIZE_MM
# camera mounting offsets, added to telemetry roll/pitch
CAM_ROLL_OFFSET_DEG = -13.0
CAM_PITCH_OFFSET_DEG = 4.5

# altitude above ground = alt_msl_m - GROUND_ELEVATION_M (alt_rel_m is unusable)
GROUND_ELEVATION_M = 85.0
MAX_ALTITUDE_M = 70.0

# merging
MERGE_RADIUS_M = 8.0
MIN_SIGHTINGS = 2

# drop
DROP_ALTITUDE_M = 50.0
DROP_SPEED_MS = 15.0
DROP_HEADING_DEG = 0.0                # 0 = north, 90 = east
PAYLOAD_MASS_KG = 0.5
PAYLOAD_DRAG_COEF = 1.0
PAYLOAD_AREA_M2 = 0.01
AIR_DENSITY = 1.225
