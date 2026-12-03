import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from datasets import load_dataset


# 1. Load the dataset from Hugging Face
print("Loading dataset...")
dataset = load_dataset("kaitchup/opus-German-to-English")

# 2. Define your target root folder
base_dir = "./Dataset"
dataset.save_to_disk(base_dir)

print(f"Successfully saved all images to '{base_dir}/' with train/test folders!")