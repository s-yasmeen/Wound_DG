# Dataset acquisition, adapters and governance

WoundDG stores code and dataset metadata only. Do not commit raw images, masks, original metadata files, patient-level identifiers, downloaded archives, or model artifacts.

## Dataset register

| Dataset | Intended role | Access and labels | Key caveat |
|---|---|---|---|
| Lower Limb and Feet v3 | Development/source domain | Mendeley Data, CC BY 4.0; `Wound_Main/` and `Wound_Masked/` image-mask folders | 2,686 wound image-mask pairs are reported. Public descriptions differ on the healthy-image count. Wound patient IDs are not established. |
| FUSeg | External diabetic-foot-ulcer validation | Official challenge repository; `train/images`, `train/labels`, `validation/images`, `validation/labels` | More than 1,200 images and 889 patients are reported. Per-image patient IDs are not confirmed in the public folder. Verify licence terms before reuse. |
| WoundsDB | Priority multimodal external validation | Public research database, registration form, CC BY 4.0 reported | Four modalities and expert outlines. The paper reports 47 patients and 79 visits; website summaries use different case counts. Group by `case_X` and `day_Y`. |
| PI-Net | Pressure-injury external validation | Zenodo, CC BY-NC-SA 4.0 | MIPI includes 406 original clinical images and masks. PIID annotation release does not redistribute the original 980 images; obtain those from their original source. |
| LUTSeg | Longitudinal / multi-expert annotation analysis | Hugging Face dataset card reports CC BY 4.0 | 141 images from 39 pseudonymized patients. Related source family to CO2Wounds; not an independent external domain. |
| CO2Wounds-V2 | Reference benchmark only, pending review | Repository reports CC BY-NC-ND | Do not preprocess, redistribute, or create derivatives until the dataset owner/licence scope is clarified. |

See `dataset_registry.csv` for URLs, access state and acquisition decisions. This register is a research planning record, not proof that data have been downloaded or permissions have been granted.

## Download and prepare the first dataset

The first acquisition target is **Lower Limb and Feet v3** (Mendeley Data DOI: `10.17632/hsj38fwnvr.3`, CC BY 4.0). Its public record reports 2,686 wound images and 2,686 corresponding masks. Verified patient identifiers for the wound cohort are not established, so a patient-independent split cannot be assumed.

Install the downloader dependency and run:

```bash
python -m pip install -e ".[download]"
python scripts/download_lower_limb.py
```

If the Mendeley API requires an access token, set `MENDELEY_ACCESS_TOKEN` in the environment and rerun. Alternatively, download the ZIP manually from the official Mendeley record and pass its path:

```bash
python scripts/download_lower_limb.py --archive "/path/to/Wound Image Dataset.zip"
```

The script verifies the archive checksum when supplied by Mendeley, extracts safely, checks exact image-mask filename pairing, writes a local CSV manifest and records the archive hash in `data/raw/lower_limb_feet_v3/acquisition_log.json`. The archive, extracted images, masks, manifest and acquisition log are local research data and are excluded from Git. The generated manifest is marked `unspecified`; do not train until the split design and patient-identity limitations are documented.

## Implemented adapters

### Lower Limb and Feet v3
```bash
python scripts/prepare_lower_limb.py --root /path/to/extracted_dataset
```
Expected folders: `Wound_Main/` and `Wound_Masked/`. Healthy controls are not included in the wound segmentation manifest because they do not have corresponding wound masks.

### FUSeg
```bash
python scripts/prepare_fuseg.py --root /path/to/Foot\ Ulcer\ Segmentation\ Challenge
```
The adapter preserves official train and validation splits. It does not invent patient IDs. The official test folder is not included because its labels are not available in the public challenge repository.

### WoundsDB
```bash
python scripts/prepare_woundsdb.py --root /path/to/WoundsDB/patients
```
The adapter expects `case_X/day_Y/data/scene_Z/photo.jpg` and matching `mask.png`. It extracts patient and visit grouping identifiers from folder names. Review the downloaded release layout before running.

## Acquisition workflow
1. Download only from official sources after reviewing current licence, attribution and data-use conditions.
2. Record exact release/version, retrieval date, archive checksum, and accepted terms in a local acquisition log.
3. Keep images and masks outside Git. Store only manifests in a protected local workspace; avoid committing manifests containing patient identifiers.
4. Audit image-mask correspondence, mask semantics, dimensions, duplicates and metadata.
5. Use patient/episode/visit identifiers for grouped splits wherever supplied.
6. If subject identifiers are absent, preserve official splits where appropriate and clearly state that patient-independent validation cannot be verified.
7. Do not merge datasets sharing source images into independent train/test groups.
8. Do not upload patient images or identifiable metadata to GitHub or public AI services.

## Experiment allocation
- Development/source: Lower Limb and Feet v3 after full inventory and duplicate audit.
- External validation: FUSeg and WoundsDB as separate test domains.
- Etiology extension: PI-Net, subject to non-commercial licence compliance.
- Annotation/longitudinal analysis: LUTSeg, explicitly described as related-source analysis.
- CO2Wounds-V2: hold until licence scope is clarified.

## Important limitations
The current training pipeline is a baseline implementation. The lesion-size bins are provisional pixel-fraction strata, not clinically validated wound-size categories. Pixel-level ECE, Brier score and mean predictive entropy are descriptive calibration/uncertainty diagnostics; they do not establish calibrated or epistemic uncertainty. No training results or clinical performance claims are available until real datasets are acquired, audited and evaluated.
