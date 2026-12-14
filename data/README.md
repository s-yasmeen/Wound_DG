# Dataset acquisition and governance

WoundDG stores dataset metadata and code only. Do not commit raw images, masks, original metadata files, patient-level identifiers, downloaded archives, or model artifacts unless applicable terms explicitly permit it and project governance approves it.

## Candidate dataset plan

| Dataset | Role | Access / licence status | Important limitation |
|---|---|---|---|
| Lower Limb and Feet Wound Image Dataset v3 | Primary wound source | Mendeley Data reports CC BY 4.0 | Published article and repository releases report differing totals; inventory exact downloaded version. Patient-level grouping is not established in the public description. |
| FUSeg | External diabetic-foot-ulcer validation | Official challenge release; licence needs confirmation | Preserve official challenge splits and establish patient identifiers before patient-independent claims. |
| WoundsDB | External multimodal validation | CC BY 4.0 reported; registration required | 188 image sets from 79 patients; colour, thermal, stereo and depth modalities. Group all modalities from one visit together. |
| PI-Net | External pressure-injury validation | Zenodo record reports CC BY-NC-SA 4.0 | Non-commercial/share-alike conditions; no commercial use without separate permission. |
| LUTSeg | Longitudinal and multi-expert annotation analysis | Hugging Face dataset card reports CC BY 4.0 | 141 images from 39 pseudonymized patients; source imagery belongs to CO2Wounds/SIMATEC family. Not independent of CO2Wounds. |
| CO2Wounds-V2 | Reference benchmark | Repository reports CC BY-NC-ND | No-derivatives condition needs clarification before preprocessing, training, or distributing derivatives. Hold pending clarification. |

This is a planning inventory, not proof that files have been downloaded or that all access conditions have been satisfied.

## Required acquisition workflow
1. Download only from official sources after reviewing current licence, terms, and citation instructions.
2. Record exact release/version, retrieval date, archive checksum, and accepted terms in a local acquisition log.
3. Keep images and masks outside Git. The repository stores documentation and manifests only.
4. Inspect directory layout and mask semantics before using the generic manifest builder.
5. Use patient/episode/visit identifiers for grouped splits whenever supplied. Never substitute random image-level splitting where repeated observations may exist.
6. If subject identifiers are absent, report that limitation and do not claim patient-independent validation.
7. Do not merge datasets sharing source images into independent train/test groups.
8. Preserve original mask labels. Convert only in a documented, reversible preprocessing step.
9. Remove or quarantine EXIF/GPS and other direct identifiers where permitted; do not attempt re-identification.

## Initial experiment allocation
- Development/source domain: Lower Limb and Feet v3, subject to patient-ID limitation.
- External wound validation: WoundsDB after registration and grouped visit-level audit.
- External etiology validation: FUSeg and PI-Net after terms and split metadata are verified.
- Longitudinal/multi-expert analysis: LUTSeg, reported as related-source analysis.
- CO2Wounds-V2: hold until licence scope is clarified.

No results should be reported until files, exact version, sample counts, image-mask pairing, subject overlap, and licence conditions have been audited.
