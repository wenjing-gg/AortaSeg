import argparse
import csv
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aortaseg.metrics import case_metrics


def score(blocks, predictions, output):
    rows = []
    missing = []
    for path in sorted(blocks.glob("*_blocks.npz")):
        with np.load(path) as data:
            case = str(data["case_id"])
            prediction = predictions / f"{case}_pred.nii.gz"
            absent = []
            if not prediction.is_file():
                absent.append("prediction")
            if "full_label" not in data.files:
                absent.append("reference")
            if absent:
                missing.append((case, "+".join(absent)))
                continue
            image = nib.load(prediction)
            if not np.allclose(image.affine, data["affine"], atol=1e-4):
                raise ValueError(f"Prediction grid differs for {case}")
            metrics = case_metrics(
                np.asarray(image.dataobj), data["full_label"], nib.affines.voxel_sizes(image.affine)
            )
            rows.append(dict(case_id=case, **metrics))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.stem + "_missing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "missing"])
        writer.writerows(missing)
    if not rows:
        raise ValueError(f"No complete pairs in {blocks}")
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks_dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    score(args.blocks_dir, args.predictions, args.output)
