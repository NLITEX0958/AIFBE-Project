from pathlib import Path

# --- DOSYA YOLLARI ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

for d in (DATA_DIR, OUTPUT_DIR, FIGURES_DIR, CHECKPOINT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- GENEL DENEY AYARLARI ---
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


QUICK_TEST = False

EPOCHS = 15 if QUICK_TEST else 1000
POP_SIZE = 10        
OPTUNA_TRIALS = 20 if QUICK_TEST else 1000 

# --- GRUP 19 ALGORİTMALARI ---
METAHEURISTIC_ALGORITHMS = ["GA", "PSO", "MVO", "FPA", "TSA"]

# --- PART 2 FEATURE SELECTION AYARLARI ---
FS_EVAL_MODEL = "RF"
FS_ALPHA = 0.9  
FS_BETA = 0.1