import argparse
from copy import deepcopy
import csv
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_closing, generate_binary_structure
import torch
from torch.nn import functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aortaseg import build_aortaseg
from aortaseg.data import _pad_block
from aortaseg.evaluation import restore_volume
from aortaseg.metrics import case_metrics


def batches(blocks, size, device):
    for start in range(0, len(blocks), size):
        images = np.stack([_pad_block(x, 0) for x in blocks[start : start + size]])
        yield start, torch.as_tensor(images[:, None], dtype=torch.float32, device=device)


@torch.no_grad()
def predict(model, blocks, regions, counts, args):
    model.eval()
    volume = np.zeros((3,) + counts.shape, dtype=np.float32)
    for start, images in batches(blocks, args.batch_size, args.device):
        probs = model(images).softmax(1).cpu().numpy()
        for region, patch in zip(regions[start:], probs):
            valid = tuple(slice(0, s.stop - s.start) for s in region)
            volume[(slice(None),) + region] += patch[(slice(None),) + valid]
    return volume / counts


def adapt(source, blocks, regions, counts, pseudo, args):
    model = deepcopy(source).requires_grad_(True).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.tta_lr)
    lumen = pseudo != 0
    closed = binary_closing(lumen, structure=generate_binary_structure(3, 2), iterations=5)
    prior = lumen | closed
    weight = 1.0 + args.gap_boost * (prior & ~lumen).astype(np.float32)
    for _ in range(args.tta_steps):
        optimizer.zero_grad(set_to_none=True)
        for start, images in batches(blocks, args.batch_size, args.device):
            logits = model(images)
            batch_loss = logits.new_zeros(())
            for region, patch in zip(regions[start:], logits):
                valid = tuple(slice(0, s.stop - s.start) for s in region)
                scores = patch[(slice(None),) + valid]
                label = torch.as_tensor(pseudo[region], device=args.device, dtype=torch.long)
                mask = torch.as_tensor(prior[region], device=args.device, dtype=scores.dtype)
                weights = torch.as_tensor(weight[region], device=args.device)
                coverage = torch.as_tensor(counts[region], device=args.device)
                log_probs = scores.log_softmax(0)
                ce = F.nll_loss(log_probs[None], label[None], reduction="none")[0]
                union_logit = scores[1:].logsumexp(0) - scores[0]
                shape = F.binary_cross_entropy_with_logits(union_logit, mask, reduction="none")
                entropy = -(log_probs.exp() * log_probs).sum(0)
                loss = (
                    args.pseudo_loss_weight * ce
                    + args.shape_loss_weight * weights * shape
                    + args.entropy_weight * entropy
                )
                batch_loss = batch_loss + (loss / coverage).sum() / counts.size
            batch_loss.backward()
        optimizer.step()
    return model


def entropy(prob):
    return -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=0).mean()


def segment(model, source_blocks, target_blocks, boxes, shape, args):
    regions = [tuple(slice(lo, hi + 1) for lo, hi in box.reshape(3, 2)) for box in boxes]
    counts = np.zeros(tuple(shape), dtype=np.float32)
    for region in regions:
        counts[region] += 1
    if not counts.all():
        raise ValueError("Patch coordinates leave part of the VOI uncovered")
    source = predict(model, source_blocks, regions, counts, args)
    pseudo = source.argmax(0).astype(np.uint8)
    if args.tta_steps == 0:
        return pseudo
    adapted = adapt(model, target_blocks, regions, counts, pseudo, args)
    target = predict(adapted, target_blocks, regions, counts, args)
    if not args.no_fusion:
        weights = np.exp([-entropy(source), -entropy(target)])
        weights /= weights.sum()
        target = weights[0] * source + weights[1] * target
    return target.argmax(0).astype(np.uint8)


def run_case(model, path, args):
    with np.load(path) as target, np.load(args.s_data_dir / path.name) as source:
        case_id = str(target["case_id"])
        for key in (
            "case_id",
            "ind_block",
            "original_shape",
            "original_image_shape",
            "crop_bbox",
            "affine",
        ):
            if not np.array_equal(target[key], source[key]):
                raise ValueError(f"{path.name}: source and target differ in {key}")
        if not target["normalized"] or not source["normalized"]:
            raise ValueError(f"{path.name}: expected normalized images")
        s, t = source["blocks_img"], target["blocks_img"]
        boxes = target["ind_block"]
        if s.shape != t.shape or len(t) != len(boxes):
            raise ValueError(f"{path.name}: mismatched patches")
        cropped = segment(model, s, t, boxes, target["original_shape"], args)
        prediction = restore_volume(cropped, target).astype(np.uint8)
        affine = target["affine"]
        nib.save(nib.Nifti1Image(prediction, affine), args.output_dir / f"{case_id}_pred.nii.gz")
        if "full_label" in target:
            metrics = case_metrics(
                prediction, target["full_label"], nib.affines.voxel_sizes(affine)
            )
            return {"case_id": case_id, **metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--t_data_dir", type=Path, required=True)
    parser.add_argument("--s_data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--tta_steps", type=int, default=5)
    parser.add_argument("--tta_lr", type=float, default=1e-4)
    parser.add_argument("--pseudo_loss_weight", type=float, default=1.0)
    parser.add_argument("--shape_loss_weight", type=float, default=1.0)
    parser.add_argument("--entropy_weight", type=float, default=1.0)
    parser.add_argument("--gap_boost", type=float, default=3.0)
    parser.add_argument("--no_fusion", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.t_data_dir.glob("*_blocks.npz"))
    if not paths:
        parser.error(f"No *_blocks.npz files in {args.t_data_dir}")
    if args.tta_steps < 0 or args.batch_size < 1:
        parser.error("Use nonnegative --tta_steps and positive --batch_size")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_aortaseg(device=args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state))
    model.eval().requires_grad_(False)
    rows = []
    for path in tqdm(paths, desc="CTA segmentation"):
        row = run_case(model, path, args)
        if row is not None:
            rows.append(row)
    if rows:
        with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
