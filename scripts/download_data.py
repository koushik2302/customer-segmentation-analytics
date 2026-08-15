"""
Downloads the Olist Brazilian E-Commerce Public Dataset from Kaggle.
Requires a Kaggle API key at ~/.kaggle/kaggle.json (see README Quick Start).
"""
import os
from kaggle.api.kaggle_api_extended import KaggleApi

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
DATASET = "olistbr/brazilian-ecommerce"

if __name__ == "__main__":
    os.makedirs(RAW_DIR, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {DATASET} to {RAW_DIR} ...")
    api.dataset_download_files(DATASET, path=RAW_DIR, unzip=True)
    print("Done.")
