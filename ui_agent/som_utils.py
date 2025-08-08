from util.som import *
from util.utils import *

from PIL import Image
import numpy as np
import cv2

from datasets import load_dataset
from huggingface_hub import snapshot_download

path_to_store = "./my_dataset_dir"
local_dir = "./weights"  # Target local directory

def initialize_models():
    repo_id = "microsoft/OmniParser-v2.0"  # HF repo

    # Download the entire repository
    snapshot_download(repo_id=repo_id, local_dir=local_dir)
    print(f"Repository downloaded to: {local_dir}")

    yolo_model = get_yolo_model(model_path='weights/icon_detect/model.pt')
    caption_model_processor = get_caption_model_processor(model_name="florence2", model_name_or_path="weights/icon_caption")
    return yolo_model, caption_model_processor

def select_dataset(dataset_name):
    if dataset_name == 'Mind2Web-SoM':
        hf_dataset_name = 'MagmaAI/Magma-Mind2Web-SoM' 
        mind2Web_SoM = load_dataset(hf_dataset_name, cache_dir=path_to_store)

    if dataset_name == 'Omniact':
        pass
    
    if dataset_name == 'Mind2Web':
        pass

    return

if __name__=="__main__":
    print("Hello There")