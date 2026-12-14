"""Training and evaluation routines."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from wounddg.data import WoundManifestDataset
from wounddg.metrics import dice_score, iou_score
from wounddg.models import build_model


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dice_loss(logits, targets, epsilon=1e-6):
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1 - (2 * intersection + epsilon) / (denominator + epsilon)).mean()


def run_training(train_manifest, val_manifest, output_dir="outputs", model_name="unet",
                 image_size=512, batch_size=4, epochs=50, learning_rate=1e-4,
                 seed=42, num_workers=0, device=None):
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_data = WoundManifestDataset(train_manifest, image_size, augment=True)
    val_data = WoundManifestDataset(val_manifest, image_size, augment=False)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=device.type == "cuda")

    model = build_model(model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    bce = nn.BCEWithLogitsLoss()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_dice, val_iou = [], []
        with torch.no_grad():
            for images, masks in val_loader:
                logits = model(images.to(device))
                probs = torch.sigmoid(logits).cpu().numpy()
                truth = masks.numpy()
                for pred, target in zip(probs, truth):
                    val_dice.append(dice_score(pred, target))
                    val_iou.append(iou_score(pred, target))
        mean_dice = float(np.mean(val_dice)) if val_dice else 0.0
        row = {"epoch": epoch, "train_loss": float(np.mean(train_losses)),
               "val_dice": mean_dice, "val_iou": float(np.mean(val_iou)) if val_iou else 0.0}
        history.append(row)
        print(row)
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save({"model_state_dict": model.state_dict(), "model": model_name,
                        "image_size": image_size, "epoch": epoch, "val_dice": best_dice,
                        "seed": seed}, output / "best_model.pt")

    import json
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def run_evaluation(manifest, checkpoint, model_name=None, image_size=None,
                   batch_size=4, threshold=0.5, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model_name = model_name or saved["model"]
    image_size = image_size or saved["image_size"]
    dataset = WoundManifestDataset(manifest, image_size, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = build_model(model_name).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    records = []
    with torch.no_grad():
        for batch_index, (images, masks) in enumerate(loader):
            probabilities = torch.sigmoid(model(images.to(device))).cpu().numpy()
            targets = masks.numpy()
            for offset, (prob, target) in enumerate(zip(probabilities, targets)):
                pred = prob >= threshold
                truth = target >= 0.5
                lesion_pixels = int(truth.sum())
                size_group = "empty" if lesion_pixels == 0 else (
                    "small" if lesion_pixels < 1024 else "large"
                )
                records.append({
                    "sample_index": batch_index * batch_size + offset,
                    "dice": dice_score(prob, target, threshold),
                    "iou": iou_score(prob, target, threshold),
                    "ground_truth_pixels": lesion_pixels,
                    "size_group": size_group,
                    "mean_probability": float(prob.mean()),
                })
    import pandas as pd
    result = pd.DataFrame(records)
    return result
