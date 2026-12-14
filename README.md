# WoundDG: Privacy-Aware Cross-Domain Wound Segmentation

Research codebase for evaluating robust wound segmentation across independent datasets, with emphasis on patient/episode leakage prevention, small-lesion performance, uncertainty estimation, and privacy-aware experimentation.

> **Research prototype only.** This repository is not a medical device and must not be used for diagnosis, triage, or treatment. No patient images are included.

## Research objectives
1. Establish reproducible in-domain baselines.
2. Evaluate cross-dataset generalization without training/test contamination.
3. Quantify performance by lesion size and domain.
4. Add calibrated uncertainty and selective prediction.
5. Evaluate privacy risks only on authorized, appropriately governed data.

## Dataset plan
The current candidate registry is maintained in `data/dataset_registry.csv`. No dataset has been downloaded or included. Use is gated by exact release terms, attribution, image-mask audits, and subject-level leakage assessment. See `data/README.md` and `protocols/validation_plan.md`.

## Quick start
```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

## Project layout
- `configs/`: experiment configuration
- `data/`: dataset instructions and registry only; no image data
- `protocols/`: dataset audit and validation protocol
- `src/wounddg/`: reusable research code
- `tests/`: unit tests

## Implementation status
- [x] Initial project structure and research protocol
- [x] Manifest validation utilities
- [x] Patient/episode split leakage checks
- [x] Binary segmentation metrics (Dice and IoU)
- [x] Dataset registry and acquisition governance
- [x] Generic image-mask pairing manifest builder
- [ ] Dataset-specific adapters
- [ ] Baseline training pipeline
- [ ] Cross-domain evaluation runner
- [ ] Small-lesion stratification
- [ ] Calibration and uncertainty evaluation
- [ ] Privacy threat model and authorized attack evaluation

## Research integrity
Record dataset version, source URL, licence/data-use agreement, split definition, random seed, preprocessing, model checkpoint hash, software versions, and metric aggregation method. Do not report a dataset as independent if it shares source images or patients with training data.
