import os
import random
import shutil
from pathlib import Path

def split_dataset(
    image_dir=r"D:\Guvi\Projects\major\DATASET\images",
    label_dir=r"D:\Guvi\Projects\major\DATASET\labels",
    output_dir=r"D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset",
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=42
):
    random.seed(seed)

    # Collect all images
    img_files = [f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(img_files)

    total = len(img_files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    splits = {
        "train": img_files[:train_end],
        "val": img_files[train_end:val_end],
        "test": img_files[val_end:]
    }

    for split, files in splits.items():
        img_out = Path(output_dir) / "images" / split
        lbl_out = Path(output_dir) / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for f in files:
            # copy image
            shutil.copy(os.path.join(image_dir, f), img_out / f)
            # copy label if exists
            lbl_file = os.path.splitext(f)[0] + ".txt"
            lbl_path = os.path.join(label_dir, lbl_file)
            if os.path.exists(lbl_path):
                shutil.copy(lbl_path, lbl_out / lbl_file)

        print(f"{split}: {len(files)} images copied")

if __name__ == "__main__":
    split_dataset()
