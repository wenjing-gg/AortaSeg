from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aortaseg import build_aortaseg
from aortaseg.data import CTABlockDataset3D, _pad_block
from aortaseg.evaluation import evaluate_case_level_with_loss, print_case_level_results
from aortaseg.losses import SegmentationLoss3D
from aortaseg.training import case_loss


def case_splits(train_dir, val_dir, test_dir):
    splits = {}
    seen = {}
    for split, directory in zip(("train", "val", "test"), (train_dir, val_dir, test_dir)):
        cases = {}
        for path in sorted(Path(directory).glob("*_blocks.npz")):
            with np.load(path) as data:
                case_id = str(data["case_id"])
                if "blocks_label" not in data.files:
                    raise ValueError(f"Missing labels for {case_id} in {split}")
            if case_id in seen:
                raise ValueError(f"Duplicate case {case_id} in {seen[case_id]} and {split}")
            seen[case_id] = split
            cases[case_id] = path
        if not cases:
            raise ValueError(f"No {split} cases in {directory}")
        splits[split] = cases
    return splits


def read_case(path, device):
    with np.load(path) as data:
        images = np.stack([_pad_block(x, 0.0) for x in data["blocks_img"]])
        masks = np.stack([_pad_block(y, 0) for y in data["blocks_label"]])
        boxes = data["ind_block"]
        shape = tuple(map(int, data["original_shape"]))
    return (
        torch.as_tensor(images, dtype=torch.float32, device=device).unsqueeze(1),
        torch.as_tensor(masks, dtype=torch.long, device=device),
        boxes,
        shape,
    )


def eval_loader(directory, phase, args):
    dataset = CTABlockDataset3D(data_dir=directory, phase=phase)
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    )
    splits = case_splits(args.data_dir, args.val_dir, args.test_dir)
    output = Path(args.checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "splits.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "split"])
        for split, cases in splits.items():
            writer.writerows((case_id, split) for case_id in cases)

    model = build_aortaseg(device=device, deep_supervision=True)
    criterion = SegmentationLoss3D()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0.0
    )
    val_loader = eval_loader(args.val_dir, "val", args)
    checkpoint = output / "aortaseg_best.pth"
    training_args = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "patch_weight": args.patch_weight,
        "volume_weight": args.volume_weight,
        "num_workers": args.num_workers,
        "gpu": args.gpu,
        "seed": args.seed,
    }
    best = float("-inf")
    best_epoch = 0
    with (output / "training.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "lr", "train_loss", "val_dice"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            paths = list(splits["train"].values())
            rng.shuffle(paths)
            for path in tqdm(paths, desc=f"Epoch {epoch}"):
                optimizer.zero_grad(set_to_none=True)
                loss = case_loss(
                    model,
                    criterion,
                    *read_case(path, device),
                    args.batch_size,
                    patch_weight=args.patch_weight,
                    volume_weight=args.volume_weight,
                )
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

            train_loss = float(np.mean(losses))
            _, metrics, _, _ = evaluate_case_level_with_loss(
                val_loader, model, device, args.val_dir, criterion
            )
            val_dice = float(metrics["dice_mean"])
            writer.writerow([epoch, optimizer.param_groups[0]["lr"], train_loss, val_dice])
            handle.flush()
            scheduler.step(val_dice)
            if val_dice > best:
                best, best_epoch = val_dice, epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_dice": best,
                        "args": training_args,
                    },
                    checkpoint,
                )
            elif epoch - best_epoch >= args.patience:
                break

    if best_epoch == 0:
        raise RuntimeError("No valid validation Dice")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    _, metrics, names, rows = evaluate_case_level_with_loss(
        eval_loader(args.test_dir, "test", args),
        model,
        device,
        args.test_dir,
        criterion,
        prediction_dir=output / "predictions",
    )
    with (output / "test_metrics.csv").open("w", newline="") as handle:
        keys = [key for key in rows[0] if not key.endswith("_std")]
        writer = csv.writer(handle)
        writer.writerow(["case_id", *keys])
        for name, row in zip(names, rows):
            writer.writerow([name, *(row[key] for key in keys)])
    print_case_level_results(metrics, "Test")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--test_dir", required=True)
    parser.add_argument("--checkpoint_dir", default="./artifacts/AortaSeg")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--patch_weight", type=float, default=1.0)
    parser.add_argument("--volume_weight", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
