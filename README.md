# AortaSeg: Test-Time Adaptation for True and False Lumen Segmentation in Aortic CTA

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Training](#training)
- [Inference and Evaluation](#inference)
- [Results](#results)

<a id="overview"></a>

## 🔊 Overview

AortaSeg segments the true lumen (TL) and false lumen (FL) in CT angiography scans of aortic dissection. It learns from both 3D patches and the full aortic region, then adapts to each new scan without target labels.

![Original AortaSeg framework](assets/readme/figure-3-framework.png)

<a id="requirements"></a>

## 📋 Requirements

```bash
pip install -r requirements.txt
pip install TotalSegmentator
```

<a id="training"></a>

## 🌈 Training

### 📜 Data Preparation

Keep patients separate across splits. Name each scan `<id>_image.nii.gz` and its mask `<id>_label.nii.gz`. Use **0** for background, **1** for TL and **2** for FL. Target masks are optional.

<details>
<summary>Example data layout</summary>

```text
data/raw/
├── train/    S001_image.nii.gz    S001_label.nii.gz
├── val/      S002_image.nii.gz    S002_label.nii.gz
├── test/     S003_image.nii.gz    S003_label.nii.gz
└── target/   T001_image.nii.gz
```

</details>

Extract aortic patches for each split.

```bash
for split in train val test target; do
  python scripts/VOIandBlock_TS.py --data_dir "data/raw/$split" --output_dir "data/blocks/$split"
done
```

### Train AortaSeg

```bash
python scripts/train_sourceCTA_block.py \
  --data_dir data/blocks/train --val_dir data/blocks/val \
  --test_dir data/blocks/test --checkpoint_dir artifacts/AortaSeg
```

<a id="inference"></a>

## 🌟 Inference and Evaluation

Generate a source-like copy of each target scan, then adapt the model using both versions.

```bash
checkpoint=artifacts/AortaSeg/aortaseg_best.pth

python scripts/domain_inversion.py --checkpoint "$checkpoint" \
  --blocks_dir data/blocks/target --output_blocks_dir data/blocks/inverted

python scripts/ttaCTA_t.py --checkpoint "$checkpoint" \
  --t_data_dir data/blocks/target --s_data_dir data/blocks/inverted \
  --output_dir outputs/target
```

Predictions use the resampled 1 mm grid. The script saves masks in `outputs/target/` and reports scores for labeled cases in `metrics.csv`.

<a id="results"></a>

## 📜 Results

### 💡 Quantitative Results

Previously reported AortaSeg scores across four cohorts. ASSD is measured in millimetres.

| Cohort | TL Dice ↑ | FL Dice ↑ | TL ASSD ↓ | FL ASSD ↓ |
| --- | ---: | ---: | ---: | ---: |
| imageTAAD | 0.9174 | 0.9005 | 1.23 | 3.37 |
| imageTBAD | 0.8092 | 0.7597 | 5.15 | 7.21 |
| AVT-AD | 0.7263 | 0.8612 | 4.66 | 2.30 |
| ANZHEN | 0.8802 | 0.8713 | 2.10 | 4.01 |

### ☀️ Visualization

![Reference masks and predicted segmentations in 3D and axial views](assets/readme/figure-4-qualitative-analysis.png)

*The first row shows reference masks. Orange marks the true lumen and blue marks the false lumen.*
