import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset


def create_image_dataframe(image_dir):
    """Create one DataFrame row per physical training image."""
    valid_extensions = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

    rows = []

    for filename in sorted(os.listdir(image_dir)):
        if filename.lower().endswith(valid_extensions):
            rows.append({
                "filename": filename,
                "image_path": os.path.join(image_dir, filename),
            })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(f"No images found in: {image_dir}")

    #
    df = df.drop_duplicates(subset=["filename"]).reset_index(drop=True)

    return df


def split_image_dataframe(df, val_fraction=0.1, seed=42):
    """Randomly split physical images into train and validation DataFrames."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    if len(df) < 2:
        raise ValueError("At least two images are required for a train/val split.")

    train_df, val_df = train_test_split(
        df,
        test_size=val_fraction,
        random_state=seed,
        shuffle=True,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
    )