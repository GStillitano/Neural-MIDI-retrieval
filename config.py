import torch
import os

# --- PATHS ---
if os.path.exists("/content/drive/MyDrive"):
    BASE_ROOT = "/content/drive/MyDrive"
else:
    BASE_ROOT = "."

PROJECT_FOLDER = "MIDI_Retrieval_Project"
PROJECT_PATH = os.path.join(BASE_ROOT, PROJECT_FOLDER)

SAVE_FILE = os.path.join(PROJECT_PATH, "v2_transformer_mpnet.pt")
BEST_SAVE_FILE = os.path.join(PROJECT_PATH, "v2_transformer_mpnet_best.pt")
LOSS_PLOT_FILE = os.path.join(PROJECT_PATH, "loss_curve.png")
CACHE_FILE = os.path.join(PROJECT_PATH, "dataset_midicaps_tokenized.pt")

MIDI_DATA_DIR = "midicaps_data"
HF_REPO_ID = "GiuseppeStilly/MIDI-Retrieval" 

# --- AUDIO CONFIGURATION ---
SOUNDFONT_PATH = "soundfont.sf2"
SOUNDFONT_URL = "https://github.com/urish/cinto/raw/master/media/FluidR3_GM.sf2"

# --- MODEL HYPERPARAMETERS ---
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBED_DIM = 512          

# Transformer Architecture Settings
MIDI_EMBED_DIM = 256     
NUM_LAYERS = 4           
NUM_HEADS = 4            
FF_DIM = 1024            
DROPOUT = 0.1            
MAX_SEQ_LEN = 512        

# --- TRAINING HYPERPARAMETERS ---
BATCH_SIZE = 64
LEARNING_RATE = 5e-5     
EPOCHS = 20
VAL_SPLIT = 0.1
SEED = 42
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 1e-4

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Config loaded. Device: {DEVICE}")