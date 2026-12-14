# Cross-dataset validation protocol

## Research question
How well do wound-segmentation models trained on one permitted source generalize to independent wound datasets, particularly for small lesions and different acquisition modalities?

## Dataset roles and independence
1. **Primary development:** Lower Limb and Feet Wound Image Dataset v3. Verify whether stable patient IDs are supplied. If not, image-level random splitting is not patient-independent validation.
2. **External wound domain:** WoundsDB. Register for access, preserve all visits/modalities from a subject in one split, and use expert outlines as the segmentation reference.
3. **External etiology domains:** FUSeg (diabetic foot ulcers) and PI-Net (pressure injuries). Keep each as a separate external test domain; do not combine test data into training.
4. **Related-source annotation study:** LUTSeg. Use its patient-level partition and multi-expert subset. Do not call it independent of CO2Wounds.
5. **CO2Wounds-V2:** Hold pending clarification of reported CC BY-NC-ND terms and permitted research transformations/training.

## Pre-training gates
- Confirm licence, data-use agreement, attribution, and non-commercial restrictions.
- Record release version, retrieval date, source URL, archive SHA-256, and local image/mask counts.
- Verify exact image-mask pairing and mask semantics; preserve original labels.
- Inspect subject, visit, episode, and acquisition identifiers.
- Remove or quarantine EXIF/GPS and direct identifiers according to data terms and institutional policy.
- Confirm no image-level or patient-level overlap between source and external test sets.
- Do not upload dataset content to GitHub.

## Experiments
### E1 — In-domain baseline
Train U-Net and DeepLabV3+ on the permitted primary source using a documented split. If patient identifiers are unavailable, label the experiment image-disjoint only and do not make patient-independent claims.

### E2 — Cross-dataset transfer
Train on the primary source and evaluate without fine-tuning on WoundsDB, FUSeg, and PI-Net separately. Report dataset-specific results.

### E3 — Reverse transfer
Where sample sizes and permissions permit, train on FUSeg and test on the primary source; train on WoundsDB and test on the primary source. Keep each source-target direction explicit.

### E4 — Longitudinal and annotation robustness
Use LUTSeg official patient-level train/validation partitions. Analyze binary wound masks separately from six-class tissue masks. Use the multi-expert subset to quantify inter-rater variation.

### E5 — Small-lesion and calibration analysis
Define lesion-size strata from ground-truth masks before examining model results. Report Dice, foreground IoU, lesion-wise sensitivity/recall, HD95, and calibration metrics. State the aggregation method (per-image, pooled-pixel, or patient-level) for every metric.

## Leakage controls
- Group by patient, then episode/visit where available.
- Keep all views and modalities from one visit together.
- Deduplicate exact files by SHA-256 and near-duplicates using a documented image-similarity procedure.
- Do not use LUTSeg and CO2Wounds as independent source/target domains because LUTSeg reorganizes images from the CO2Wounds source family.
- Do not tune thresholds or preprocessing on external test sets.

## Reporting
Publish dataset version and licence status, cohort counts, exclusions, subject availability, split logic, image-mask audit results, seeds, preprocessing, architecture, checkpoint hash, and metric aggregation. Report external domains separately, including failed or unavailable acquisitions. This is a research prototype, not a clinically validated system.
