# WoundDG: Privacy-Aware Cross-Domain Wound Segmentation

Research codebase for evaluating robust wound segmentation across independent datasets, with emphasis on patient/episode leakage prevention, small-lesion performance, uncertainty estimation, and privacy-aware experimentation.

> **Research prototype only.** This repository is not a medical device and must not be used for diagnosis, triage, or treatment. No patient images are included.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
pytest -q
```

## Prepare manifests
Create image/mask pairs with `wounddg.manifest.build_paired_manifest`. Add verified `patient_id` and `episode_id` values from source metadata. Do not invent identifiers. Before training, confirm patient and episode groups do not cross splits using `assert_group_disjoint`.

## Train and evaluate
```bash
python scripts/train.py --train-manifest data/manifests/train.csv --val-manifest data/manifests/val.csv --model unet --epochs 50
python scripts/evaluate.py --manifest data/manifests/external_test.csv --checkpoint outputs/best_model.pt --output outputs/external_results.csv
```

DeepLabV3 is available with `pip install -e ".[models,dev]"`. Use a compatible PyTorch/torchvision pair for the target hardware. The default U-Net is implemented locally and downloads no weights.

## Dataset governance
The candidate registry is in `data/dataset_registry.csv`. No images or masks are stored in this repository. Dataset use is gated by current release terms, attribution, data-use agreements, exact-version inventory, image-mask audits, and subject-level leakage checks. Read `data/README.md` and `protocols/validation_plan.md` before acquisition.

## Project structure
- `configs/`: experiment configuration
- `data/`: dataset instructions and registry only
- `protocols/`: validation and leakage-control protocol
- `scripts/`: training and evaluation entry points
- `src/wounddg/`: data, model, metric, and training utilities
- `tests/`: automated checks

## Implementation status
- [x] Dataset registry and acquisition governance
- [x] Generic image-mask manifest builder and audit
- [x] Patient/episode leakage checks
- [x] PyTorch image/mask dataset adapter
- [x] U-Net baseline
- [x] DeepLabV3 adapter (optional torchvision dependency)
- [x] Training loop with BCE + soft Dice loss and best-checkpoint saving
- [x] Per-image Dice/IoU evaluation and provisional mask-size strata
- [x] GitHub Actions test workflow
- [ ] Dataset-specific source adapters and verified cohort metadata
- [ ] External-domain experiment execution
- [ ] Calibrated uncertainty and selective prediction
- [ ] Privacy threat model and authorized privacy evaluation
- [ ] Real-data reproducibility report

## Research integrity
Record exact dataset version, source URL, licence/data-use agreement, retrieval date, checksum, split definition, random seed, preprocessing, model checkpoint hash, software versions, and metric aggregation method. Report external domains separately. Do not call related-source datasets independent. Do not report experimental performance until the corresponding experiments have actually run.
