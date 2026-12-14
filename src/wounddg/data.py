"""PyTorch dataset adapter for CSV image/mask manifests."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class WoundManifestDataset(Dataset):
    def __init__(self, manifest_path, image_size=512, augment=False):
        self.frame = pd.read_csv(manifest_path)
        required = {"image_path", "mask_path", "split"}
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        if self.frame.empty:
            raise ValueError("Manifest is empty")
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path, mask_path = Path(row.image_path), Path(row.mask_path)
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image or mask: {image_path} | {mask_path}")

        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask = Image.open(mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)

        if self.augment and torch.rand(()) < 0.5:
            image_array = np.fliplr(image_array).copy()
            mask_array = np.fliplr(mask_array).copy()
        if self.augment and torch.rand(()) < 0.5:
            image_array = np.flipud(image_array).copy()
            mask_array = np.flipud(mask_array).copy()

        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(mask_array[None, ...]).float()
        return image_tensor, mask_tensor
