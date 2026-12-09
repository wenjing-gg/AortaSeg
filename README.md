# AortaSeg: Test-Time Adaptation for True and False Lumen Segmentation in Aortic CTA

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Training](#training)
  - [Data Preparation](#data-preparation)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Results](#results)
  - [Quantitative Comparison](#quantitative-comparison)
  - [Ablation Study](#ablation-study)
  - [Visualization](#visualization)
- [Future Work](#future-work)

<a id="overview"></a>
## 🔊 Overview

AortaSeg separates the true lumen (TL) and false lumen (FL) in CT angiography (CTA) scans of aortic dissection. During training, the model learns from individual 3D patches and the reconstructed aortic volume. At test time, it uses a Fourier-transformed copy of each scan to adapt to differences in image appearance across centers. Adaptation requires no target annotations.

![AortaSeg framework showing aortic cropping, joint patch and volume training, and test-time adaptation](assets/readme/figure-3-framework.png)

*Original AortaSeg framework. The current repository implements the 3D encoder–decoder in [model.py](aortaseg/model.py).*

<a id="requirements"></a>
## 📋 Requirements

Run the following commands in Bash or Zsh.

```bash
git clone https://github.com/wenjing-gg/AortaSeg.git
cd AortaSeg
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install TotalSegmentator
```

TotalSegmentator locates the aorta before patch extraction. To process the full scan, omit the last installation step and use `--no_crop` during preprocessing. Supply your own scans and either train a model or provide a compatible checkpoint.

<a id="training"></a>
## 🌈 Training

<a id="data-preparation"></a>
### 📜 Data Preparation

Keep patients separate across the training, validation and test splits. Pair each CTA scan with a spatially aligned NIfTI mask using the same case ID. Target masks are optional and are used only for evaluation.

```text
data/raw/
├── train/
│   ├── S001_image.nii.gz
│   └── S001_label.nii.gz
├── val/
│   ├── S002_image.nii.gz
│   └── S002_label.nii.gz
├── test/
│   ├── S003_image.nii.gz
│   └── S003_label.nii.gz
└── target/
    └── T001_image.nii.gz
```

| Label | Structure |
| ---: | --- |
| 0 | Background |
| 1 | True lumen (TL) |
| 2 | False lumen (FL) |

Preprocessing resamples each scan to 1 mm isotropic spacing, normalizes intensities and extracts overlapping blocks of up to 64 × 64 × 64 voxels.

```bash
for split in train val test target; do
  python scripts/VOIandBlock_TS.py \
    --data_dir "data/raw/$split" \
    --output_dir "data/blocks/$split"
done
```

Each archive stores the image blocks, their spatial coordinates and any available labels.

```text
data/blocks/
├── train/S001_blocks.npz
├── val/S002_blocks.npz
├── test/S003_blocks.npz
└── target/T001_blocks.npz
```

### Train the Source Model

```bash
python scripts/train_sourceCTA_block.py \
  --data_dir data/blocks/train \
  --val_dir data/blocks/val \
  --test_dir data/blocks/test \
  --checkpoint_dir artifacts/AortaSeg
```

Training selects the checkpoint with the highest validation Dice and evaluates it on the held-out test split. The checkpoint directory contains `aortaseg_best.pth`, `splits.csv`, `training.csv` and `test_metrics.csv`.

<a id="inference"></a>
## 🌟 Inference

If you already have a checkpoint, preprocess just the target split and set `checkpoint` to your weights file.

First generate a source-like copy of each target scan. Then run adaptation with the original blocks in `--t_data_dir` and their transformed copies in `--s_data_dir`. Both directories must contain matching cases.

```bash
checkpoint=artifacts/AortaSeg/aortaseg_best.pth

python scripts/domain_inversion.py \
  --checkpoint "$checkpoint" \
  --blocks_dir data/blocks/target \
  --output_blocks_dir data/blocks/inverted

python scripts/ttaCTA_t.py \
  --checkpoint "$checkpoint" \
  --t_data_dir data/blocks/target \
  --s_data_dir data/blocks/inverted \
  --output_dir outputs/target
```

Each case starts from the same source checkpoint. AortaSeg combines the two predictions using their entropy and saves `outputs/target/<case>_pred.nii.gz`. The mask covers the full **resampled 1 mm grid**. Use the NIfTI affine to align it with the original CTA.

<a id="evaluation"></a>
## 📊 Evaluation

For labeled target scans, inference writes per-case scores to `outputs/target/metrics.csv`. To evaluate saved masks on the same grid, run

```bash
python scripts/score.py \
  --blocks_dir data/blocks/target \
  --predictions outputs/target \
  --output outputs/rescored.csv
```

To compare methods, supply one `--input COHORT MODEL CSV` per result file. For example, with a second set of scores in `outputs/baseline.csv`, run

```bash
python scripts/summarize.py --input target AortaSeg outputs/target/metrics.csv --input target Baseline outputs/baseline.csv --output_dir outputs/statistics
```

The summary reports matched case counts, mean scores, bootstrap intervals, paired comparisons and exclusions.

<details>
<summary>Run the repository tests</summary>

```bash
python -m pip install pytest
python -m pytest -q
```

</details>

<a id="results"></a>
## 📜 Results

<a id="quantitative-comparison"></a>
### 💡 Quantitative Comparison

The following AortaSeg scores come from the earlier public repository (revision `257f278`). Dice measures overlap. Average symmetric surface distance (ASSD) measures boundary error in millimetres.

| Cohort | TL Dice ↑ | FL Dice ↑ | TL ASSD ↓ | FL ASSD ↓ |
| --- | ---: | ---: | ---: | ---: |
| imageTAAD | 0.9174 | 0.9005 | 1.23 | 3.37 |
| imageTBAD | 0.8092 | 0.7597 | 5.15 | 7.21 |
| AVT-AD | 0.7263 | 0.8612 | 4.66 | 2.30 |
| ANZHEN | 0.8802 | 0.8713 | 2.10 | 4.01 |

<a id="ablation-study"></a>
### 💡 Ablation Study

Use the following settings to isolate individual components. Save each run in a separate output directory and compare the same target cases.

| Experiment | Change from the default workflow |
| --- | --- |
| Full AortaSeg | Run training and inference as shown above |
| Without aortic cropping | Preprocess every split with `--no_crop` and retrain |
| Patch supervision only | Retrain with `--volume_weight 0` |
| Without Fourier transfer | Pass the original target blocks to both inference directories |
| Without adaptation | Set `--tta_steps 0` to return the source prediction on transformed blocks |
| Without prediction fusion | Set `--no_fusion` to retain only the adapted prediction |
| Without the shape loss | Set `--shape_loss_weight 0` during adaptation |

<a id="visualization"></a>
### ☀️ Visualization

![Three-dimensional lumen reconstructions and axial CTA overlays from the earlier public AortaSeg comparison](assets/readme/figure-4-qualitative-analysis.png)

*The first row shows reference masks. The remaining rows compare model predictions. Orange marks the true lumen and blue marks the false lumen.*

<a id="future-work"></a>
## 😽 Future Work

One open question is how well test-time adaptation preserves the boundary between the two lumina across scanners and contrast protocols.
