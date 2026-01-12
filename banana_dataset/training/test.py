import os
# Get the base directory based on the script's location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Base Directory:", BASE_DIR)
# Define other directories based on BASE_DIR
TRAIN_DIR = os.path.join(BASE_DIR, "banana_dataset", "training")
VAL_DIR = os.path.join(BASE_DIR, "banana_dataset", "validation")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "banana_cnn.h5")

# Print the paths
print("Training Directory:", TRAIN_DIR)
print("Validation Directory:", VAL_DIR)
print("Model Directory:", MODEL_DIR)
print("Model Path:", MODEL_PATH)