# Training and evaluation

Create train and validation CSV manifests using `wounddg.manifest.build_paired_manifest`, then add verified patient_id and episode_id fields from the source dataset metadata. Confirm group disjointness before training.

```bash
python scripts/train.py --train-manifest data/manifests/train.csv --val-manifest data/manifests/val.csv --model unet --epochs 50
python scripts/evaluate.py --manifest data/manifests/external_test.csv --checkpoint outputs/best_model.pt --output outputs/external_results.csv
```

The evaluation script reports per-image Dice/IoU and stratifies by ground-truth mask pixel count. The current 1,024-pixel threshold is a provisional engineering default, not a clinically meaningful wound-size definition; define and preregister thresholds for each image resolution before formal experiments.

For DeepLabV3, install a PyTorch/torchvision pair compatible with the target hardware. No pretrained weights are downloaded by this project.
