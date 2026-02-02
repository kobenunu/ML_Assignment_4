import os
import shutil
import scipy.io
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --- Configuration ---
IMG_DIR = './jpg'
LABEL_FILE = 'imagelabels.mat'
BASE_OUTPUT_DIR = './yolo_cls_data'
NUM_RUNS = 2  

def create_split(run_id):
    print(f"Processing Split Run #{run_id}...")
    
    # 1. Load Labels
    mat = scipy.io.loadmat(LABEL_FILE)
    key = [k for k in mat.keys() if not k.startswith('_')][0]
    labels = mat[key][0] 
    
    # Get all image filenames (sorted to ensure alignment with labels)
    images = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')])
    
    if len(images) != len(labels):
        print(f"Error: Found {len(images)} images but {len(labels)} labels.")
        return

    # 2. Split Data (50% Train, 25% Val, 25% Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.5, random_state=None, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=None, stratify=y_temp
    )

    splits = {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }

    # 3. Move/Copy Images to YOLO Structure
    run_dir = os.path.join(BASE_OUTPUT_DIR, f'run_{run_id}')
    
    for split_name, (split_imgs, split_labels) in splits.items():
        for img_name, label in tqdm(zip(split_imgs, split_labels), total=len(split_imgs), desc=f"Setup {split_name}"):
            # Create class folder (e.g., class_1, class_2)
            class_folder = os.path.join(run_dir, split_name, f'class_{label}')
            os.makedirs(class_folder, exist_ok=True)
            
            src = os.path.join(IMG_DIR, img_name)
            dst = os.path.join(class_folder, img_name)
            shutil.copy(src, dst)

    print(f"Run {run_id} setup complete.\n")

if __name__ == "__main__":
    for i in range(1, NUM_RUNS + 1):
        create_split(i)