# ATIRES Integration Handoff

## A. Summary and Included Files

This package contains the minimal changes needed to integrate ATIRES into the AIES-MAC CS1_blackbox classification pipeline. The included model is an **ATIRES LDA trained on the V4 version of the Zenodo dataset "Labeled Images at OBSEA for Object Detection Algorithms"** (82 features, 9 classes, 8,106 training objects).

To deploy: replace `Segmentation.py`, add `underwater_enhance_cpu.py`, and replace `pickleshare_db/features`, `scaler`, and `ldamodel` with the versions in this package.

| File | Status | Description |
|---|---|---|
| `CS1_blackbox/Segmentation.py` | **Modified** | Added ATIRES enhancement step inside `AIES_MAC_imagepath()` to extract 24 enhanced appearance features per detected object |
| `CS1_blackbox/underwater_enhance_cpu.py` | **New** | CPU-only underwater image enhancer used by the ATIRES feature extraction step |
| `CS1_blackbox/pickleshare_db/features` | **Replaced** | Feature list (82 features instead of original 58) |
| `CS1_blackbox/pickleshare_db/scaler` | **Replaced** | StandardScaler fitted on 8,106 V4 GT samples × 82 features |
| `CS1_blackbox/pickleshare_db/ldamodel` | **Replaced** | LDA trained on 82 features (58 vanilla + 24 ATIRES) from V4 GT |

---

## B. Code Changes

### File: `CS1_blackbox/Segmentation.py`

#### Change 1: New import (line 14)

The ATIRES enhancer module is needed to generate enhanced crops for feature extraction.

**Original:**
```python
import torch
```

**New:**
```python
import torch
from underwater_enhance_cpu import UnderwaterEnhancerCPU
```

---

#### Change 2: Enhancer instantiation in `AIES_MAC_imagepath()` (after `threshold = 255`)

This creates one enhancer instance per image call. The `gentle` mode applies red-channel correction with a conservative 0.5%/99.5% contrast stretch.

**Original:**
```python
    threshold = 255
    if listsegmented:
```

**New:**
```python
    threshold = 255
    enhancer = UnderwaterEnhancerCPU(mode='gentle')
    if listsegmented:
```

---

#### Change 3: ATIRES feature extraction block (after the vanilla Haralick loop, before `if verbose:`)

After vanilla features are extracted, the raw BGR crop (before white-background masking) is enhanced and the same `get_intensityfeatures()` function is called on the enhanced crop with the same reconstructed mask. This produces 24 additional `enh_*` features (11 intensity + 13 Haralick). Shape features are not duplicated — they come from the raw mask only, since enhancement does not change geometry. When the updated `features` artifact is loaded, `add_lda_columns()` will automatically use the new `enh_*` columns together with the original vanilla features.

**Original:**
```python
            for j, har_val in enumerate(intensity_features):
                if f'haralick_{j+1}' in intensity_features:
                    new_row[f'haralick_{j+1}'] = intensity_features[f'haralick_{j+1}']

            if verbose:
                print(i, new_row)
```

**New:**
```python
            for j, har_val in enumerate(intensity_features):
                if f'haralick_{j+1}' in intensity_features:
                    new_row[f'haralick_{j+1}'] = intensity_features[f'haralick_{j+1}']

            box = boxes[i]
            raw_crop = image_bgr[box[1]:box[3], box[0]:box[2]]
            enhanced_crop = enhancer.enhance_frame(raw_crop)
            enh_intensity = get_intensityfeatures(enhanced_crop, mask, False)
            for key in ['mean_color_R', 'mean_color_G', 'mean_color_B',
                        'std_color_R', 'std_color_G', 'std_color_B',
                        'mean_H', 'mean_S', 'mean_V',
                        'dominant_hue', 'mean_rgb_global']:
                new_row[f'enh_{key}'] = enh_intensity[key]
            for j in range(1, 14):
                new_row[f'enh_haralick_{j}'] = enh_intensity[f'haralick_{j}']

            if verbose:
                print(i, new_row)
```

---

### File: `CS1_blackbox/underwater_enhance_cpu.py`

New dependency added. Provides the ATIRES enhancement step used before extracting the additional enhanced appearance features. Requires only `cv2` and `numpy` (no GPU).

---

## C. Processing Flow

**Original:** raw image → YOLO detection → SAM segmentation → 58 vanilla features → LDA → LDA1/LDA2/LDA3

**Updated:** raw image → YOLO detection → SAM segmentation → 58 vanilla features + 24 ATIRES-enhanced appearance features → LDA → LDA1/LDA2/LDA3

Only the appearance branch is expanded. Shape-related features remain unchanged.

---

## D. Model Artifacts

The feature space is expanded from **58 to 82 features**. The 24 new features are `enh_*` versions of the 11 intensity and 13 Haralick features, extracted from the ATIRES-enhanced crop. All three `pickleshare_db` artifacts (`features`, `scaler`, `ldamodel`) must be replaced together.

If extracted features are stored downstream (e.g. in CSV or database), the new `enh_*` feature columns should also be preserved to allow re-projection through the updated LDA.

---

## E. Results

All models were evaluated on V4 test GT (1,514 filtered objects, 339 images, 9 classes).

- **OBSEA-live** = trained on the OBSEA live YOLO-labeled training table (3,464 objects from 13 camera-days)
- **V4** = trained on the V4 version of the Zenodo dataset "Labeled Images at OBSEA for Object Detection Algorithms" (8,106 GT objects from train+valid splits)

### Comparison Table

| Metric | OBSEA-live vanilla | OBSEA-live ATIRES | V4 vanilla | **V4 ATIRES** |
|---|---:|---:|---:|---:|
| Accuracy | 0.4293 | 0.5139 | 0.6460 | **0.7048** |
| Balanced Accuracy | 0.3628 | 0.4259 | 0.6113 | **0.6677** |
| Macro F1 | 0.3472 | 0.4118 | 0.5915 | **0.6490** |
| Weighted F1 | 0.3938 | 0.4899 | 0.6469 | **0.7060** |

### Per-Class F1

| Class | OBSEA-live vanilla | OBSEA-live ATIRES | V4 vanilla | **V4 ATIRES** | ΔV4 |
|---|---:|---:|---:|---:|---:|
| Chromis chromis | 0.660 | 0.813 | 0.889 | **0.916** | +0.027 |
| Coris julis | 0.707 | 0.725 | 0.773 | **0.796** | +0.023 |
| Dentex dentex | 0.293 | 0.371 | 0.591 | **0.652** | +0.061 |
| Diplodus cervinus | 0.162 | 0.425 | 0.564 | **0.746** | +0.181 |
| Diplodus sargus | 0.459 | 0.544 | 0.623 | **0.643** | +0.020 |
| Diplodus vulgaris | 0.019 | 0.019 | 0.400 | **0.467** | +0.067 |
| Seriola dumerili | 0.382 | 0.362 | 0.552 | 0.548 | -0.003 |
| Serranus cabrilla | 0.264 | 0.275 | 0.427 | **0.494** | +0.067 |
| Sparus aurata | 0.179 | 0.172 | 0.504 | **0.580** | +0.076 |

8 of 9 classes improve with ATIRES. The single regression (Seriola, -0.003) is negligible. ATIRES improved over the corresponding vanilla model in both training regimes tested. Net prediction changes (V4 ATIRES vs V4 vanilla): +89 corrected (171 gained, 82 lost).

---

## F. References

- CS1_blackbox upstream source: https://gitlab.univ-nantes.fr/paul-gilloteaux-p/aneris_aies-mac/-/tree/master/CS1_blackbox
- V4 dataset: https://zenodo.org/records/14888328
