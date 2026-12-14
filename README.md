# WoundDG: Privacy-Aware Cross-Domain Wound Segmentation

Research codebase for reproducible wound segmentation experiments across independent datasets, with patient/episode leakage controls, lesion-size analysis and probability-calibration diagnostics.

> **Research prototype only.** This is not a medical device and must not be used for diagnosis, triage or treatment. No patient images are included in this repository.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
pytest -q
```

## Acquire and prepare the first real dataset

Install the downloader dependency and run:

```bash
python -m pip install -e ".[download]"
python scripts/download_lower_limb.py
```

This retrieves Lower Limb and Feet v3 from its official Mendeley record, verifies the archive checksum when available, extracts the dataset, checks image-mask pairing and writes a local manifest. If the API requires authentication, set `MENDELEY_ACCESS_TOKEN`; manual ZIP acquisition is also supported with `--archive /path/to/file.zip`. Raw data and manifests remain local and are not committed to Git. See `data/README.md` for governance and split restrictions.

## Prepare dataset manifests
Use the dataset-specific adapters documented in `data/README.md`:

```bash
python scripts/prepare_lower_limb.py --root /path/to/lower-limb-v3
python scripts/prepare_fuseg.py --root "/path/to/Foot Ulcer Segmentation Challenge"
python scripts/prepare_woundsdb.py --root /path/to/WoundsDB/patients
```

The adapters create CSV manifests only. They do not download data or infer patient identities. Review each source's terms, audit the downloaded release, and add only verified identifiers. Keep manifests containing patient IDs outside the public repository.

## Train and evaluate
```bash
python scripts/train.py --train-manifest data/manifests/train.csv --val-manifest data/manifests/val.csv --model unet --epochs 50
python scripts/evaluate.py --manifest data/manifests/external_test.csv --checkpoint outputs/best_model.pt --output outputs/external_results.csv
```

The training gate rejects overlapping verified patient/episode identifiers. If identifiers are missing, it warns that patient-independent validation cannot be verified. DeepLabV3 is available with `pip install -e ".[models,dev]"`.

Evaluation reports per-image Dice, IoU, Brier score, pixel-level ECE and mean predictive entropy, grouped by dataset and provisional mask-area strata. These probability diagnostics do not establish calibrated or epistemic uncertainty. Lesion-size cut-offs are engineering defaults and must be preregistered for formal experiments.

## Dataset governance
The candidate register is `data/dataset_registry.csv`. No images or masks are stored here. Exact release terms, attribution, data-use agreements, image-mask integrity, duplicate overlap and subject-level leakage must be audited before training. See `data/README.md` and `protocols/validation_plan.md`.

## Implementation status
- [x] Dataset registry and access/licence caveats
- [x] Generic image-mask manifest builder
- [x] Lower Limb v3, FUSeg and WoundsDB manifest adapters
- [x] Patient/episode split leakage gate
- [x] PyTorch image/mask dataset adapter
- [x] U-Net baseline and optional DeepLabV3 adapter
- [x] BCE + soft Dice training loop and checkpoint saving
- [x] External-manifest evaluation with segmentation and calibration diagnostics
- [x] GitHub Actions test/lint workflow
- [ ] Acquire permitted datasets and complete release-specific audits
- [ ] Verify cohort identifiers and independent test partitions
- [ ] Run real-data baselines and external-domain experiments
- [ ] Implement calibrated/epistemic uncertainty and selective prediction
- [ ] Define and evaluate a privacy threat model
- [ ] Produce a real-data reproducibility report

## Research integrity
Record exact dataset version, source URL, licence/data-use agreement, retrieval date, archive checksum, split definition, random seed, preprocessing, checkpoint hash, software versions and metric aggregation. Report each external domain separately. Do not describe related-source datasets as independent. Do not report experimental performance until experiments have actually run.
