from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .metrics import case_metrics


def restore_volume(cropped, metadata):
    x, X, y, Y, z, Z = map(int, metadata["crop_bbox"])
    full = np.zeros(tuple(metadata["original_image_shape"]), dtype=cropped.dtype)
    full[x : X + 1, y : Y + 1, z : Z + 1] = cropped
    return full


def _summary(rows):
    if not rows:
        raise ValueError("No cases to evaluate")
    summary = {"num_cases": len(rows)}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows])
        values = values[np.isfinite(values)]
        summary[key] = values.mean() if values.size else np.nan
        summary[key + "_std"] = values.std(ddof=1) if values.size > 1 else np.nan
        summary[key + "_n"] = values.size
    return summary


@torch.no_grad()
def evaluate_case_level_with_loss(
    dataloader, model, device, data_dir, criterion, prediction_dir=None
):
    model.eval()
    if prediction_dir is not None:
        prediction_dir = Path(prediction_dir)
        prediction_dir.mkdir(parents=True, exist_ok=True)
    names, rows, losses = [], [], []
    current = None

    def finish():
        if len(seen) != len(boxes):
            raise ValueError(f"Incomplete blocks for {current}")
        with np.load(Path(data_dir) / f"{current}_blocks.npz") as data:
            pred = restore_volume(scores.argmax(0).astype(np.uint8), data)
            affine = data["affine"]
            metrics = case_metrics(
                pred,
                data["full_label"],
                nib.affines.voxel_sizes(affine),
                geometry=prediction_dir is not None,
            )
            if prediction_dir is not None:
                nib.save(nib.Nifti1Image(pred, affine), prediction_dir / f"{current}_pred.nii.gz")
        names.append(current)
        rows.append(metrics)

    for images, masks, filenames, _ in dataloader:
        outputs = model(images.to(device), return_all=True)
        losses.append(criterion(outputs, masks.to(device)).item())
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        for filename, prob in zip(filenames, logits.softmax(1).cpu().numpy()):
            case, index = filename.rsplit("_block", 1)
            if case != current:
                if current is not None:
                    finish()
                current = case
                with np.load(Path(data_dir) / f"{case}_blocks.npz") as data:
                    boxes = data["ind_block"]
                    scores = np.zeros((3, *data["original_shape"]), dtype=np.float32)
                seen = set()
            index = int(index)
            x, X, y, Y, z, Z = map(int, boxes[index])
            scores[:, x : X + 1, y : Y + 1, z : Z + 1] += prob[
                :, : X - x + 1, : Y - y + 1, : Z - z + 1
            ]
            seen.add(index)
    if current is not None:
        finish()
    return float(np.mean(losses)), _summary(rows), names, rows


def print_case_level_results(avg_metrics, dataset_type="Validation"):
    print(f"{dataset_type} ({avg_metrics['num_cases']} cases)")
    for key in ("dice_TL", "dice_FL", "hd95_TL", "hd95_FL", "assd_TL", "assd_FL"):
        print(f"{key} {avg_metrics[key]:.4f} (n={avg_metrics[key + '_n']})")
