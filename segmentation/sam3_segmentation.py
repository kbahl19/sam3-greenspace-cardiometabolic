"""SAM3 segmentation of 640 x 640 satellite tiles into vegetation, road, and building coverage.

Each tile is split into 512-px windows (one 512 x 512 window and three edge strips, so every pixel is covered once).
For each class, every prompt is run on each window and the masks are combined, so a pixel counts toward a class if
any of that class's prompts marks it. Classes are segmented separately, so a pixel can belong to more than one class.
Thresholds are the SamGeo3 defaults.

    pip install -r segmentation/requirements.txt
    export HF_TOKEN=...   # the SAM3 weights are gated on Hugging Face
    python segmentation/sam3_segmentation.py "path/to/tiles/*.png" output.parquet
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from huggingface_hub import login
from PIL import Image
from samgeo import SamGeo3

PROMPTS = {
    "vegetation": ["tree", "tree crown", "individual tree", "vegetation", "dense green texture", "foliage mass",
             "vegetation patch", "leafy area"],
    "road": ["road", "street", "pavement"],
    "building": ["building", "roof", "house"],
}
WINDOW = 512


def segment(sam3, window, prompt):
    sam3.set_image(Image.fromarray(window))
    sam3.generate_masks(prompt=prompt)
    mask = np.zeros(window.shape[:2], dtype=bool)
    if getattr(sam3, "masks", None) is not None:
        for m in sam3.masks:
            mask |= m > 0
    return mask


def segment_tile(sam3, path):
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    row = {"image_path": path, "total_pixels": h * w}
    for cls, prompts in PROMPTS.items():
        mask = np.zeros((h, w), dtype=bool)
        for y in range(0, h, WINDOW):
            for x in range(0, w, WINDOW):
                window = img[y:y + WINDOW, x:x + WINDOW]
                for prompt in prompts:
                    mask[y:y + WINDOW, x:x + WINDOW] |= segment(sam3, window, prompt)
        row[f"{cls}_count"] = int(mask.sum())
        row[f"{cls}_frac"] = float(mask.mean())
    return row


login(token=os.environ.get("HF_TOKEN"))
sam3 = SamGeo3(backend="transformers", device=None, load_from_HF=True)
paths = sorted(glob.glob(sys.argv[1]))
rows = []
for i, path in enumerate(paths, 1):
    rows.append(segment_tile(sam3, path))
    print(f"{i}/{len(paths)} {os.path.basename(path)}", flush=True)
pd.DataFrame(rows).to_parquet(sys.argv[2], index=False)
