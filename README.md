# AortaSeg

AortaSeg segments the true lumen (TL) and false lumen (FL) of a dissected aorta in 3D CT angiography (CTA) scans. It trains a segmentation model on labeled source scans and adapts it to each target scan without requiring target labels.

The repository contains the PyTorch implementation, preprocessing and evaluation scripts, and tests. Supply your own scans and either train a model or provide a compatible checkpoint.

## Installation

Run the examples from the repository root in a Bash or Zsh shell.

```bash
git clone https://github.com/wenjing-gg/AortaSeg.git
cd AortaSeg
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install TotalSegmentator
```

The default preprocessing step uses TotalSegmentator to locate the aorta. To process the full scan, skip that installation and add `--no_crop` to the preprocessing command. Full scans typically produce more blocks.

## Prepare the scans

Place each NIfTI image and its matching mask in the same directory. Use a distinct case ID across the three source splits. Masks must be spatially aligned with their scans and use **0** for background, **1** for TL and **2** for FL.

```text
data/raw/
  train/   S001_image.nii.gz   S001_label.nii.gz
  val/     S002_image.nii.gz   S002_label.nii.gz
  test/    S003_image.nii.gz   S003_label.nii.gz
  target/  T001_image.nii.gz
```

Source training requires labels in all three source splits. Target labels are optional. Include them before preprocessing if you want automatic scoring. If you already have a checkpoint, prepare only the target split and skip training.

```bash
for split in train val test target; do
  python scripts/VOIandBlock_TS.py \
    --data_dir "data/raw/$split" \
    --output_dir "data/blocks/$split"
done
```

Preprocessing resamples each scan to 1 mm isotropic spacing, normalizes intensities and extracts overlapping blocks of up to 64 × 64 × 64 voxels. Each `<case>_blocks.npz` stores the blocks and the spatial information needed to reconstruct the prediction.

## Train the source model

```bash
python scripts/train_sourceCTA_block.py \
  --data_dir data/blocks/train \
  --val_dir data/blocks/val \
  --test_dir data/blocks/test \
  --checkpoint_dir artifacts/AortaSeg
```

Training selects `aortaseg_best.pth` by validation Dice and evaluates the selected checkpoint on the held-out test split. The checkpoint directory also contains `splits.csv`, `training.csv` and `test_metrics.csv`.

## Segment target scans

First, domain inversion generates a source-like version of each target scan. Test-time adaptation then uses these paired blocks to generate pseudo-labels, adapt the model per case and combine predictions.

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

Point `--s_data_dir` at the **inverted target blocks**. Each file must match the corresponding target case, block coordinates and image grid.

The script writes `outputs/target/<case>_pred.nii.gz` using the same label values as the masks. Predictions cover the full **resampled 1 mm grid**. When overlaying them on the original scan, align the images using their NIfTI affines.

## Evaluate predictions

For labeled target cases, adaptation writes `outputs/target/metrics.csv`. It reports Dice, IoU, sensitivity, positive predictive value, HD95 and average symmetric surface distance for each lumen, along with geometric errors.

To score saved predictions on the same grid, run

```bash
python scripts/score.py \
  --blocks_dir data/blocks/target \
  --predictions outputs/target \
  --output outputs/rescored.csv
```

To compare two or more models on the same cases, pass one `--input COHORT MODEL CSV` per result file to [summarize.py](scripts/summarize.py). The default reference model name is `AortaSeg`.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```
