import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aortaseg import build_aortaseg
from aortaseg.data import _pad_block


def transfer_amplitude(optimized, target, ratio):
    axes = (-3, -2, -1)
    radius = int(min(target.shape[-3:]) * ratio)
    region = tuple(slice(n // 2 - radius, n // 2 + radius) for n in target.shape[-3:])
    source_fft = torch.fft.fftshift(torch.fft.fftn(optimized, dim=axes), dim=axes)
    target_fft = torch.fft.fftshift(torch.fft.fftn(target, dim=axes), dim=axes)
    band = (Ellipsis,) + region
    target_fft[band] = torch.polar(source_fft[band].abs(), target_fft[band].angle())
    return torch.fft.ifftn(torch.fft.ifftshift(target_fft, dim=axes), dim=axes).real


def invert(model, target, steps, lr, noise, ratio):
    with torch.no_grad():
        reference = model.encode(target)[-1]
    optimized = (target + noise * torch.randn_like(target)).requires_grad_()
    optimizer = torch.optim.Adam([optimized], lr=lr)
    penalties = []

    def match_statistics(layer, inputs, output):
        std, mean = torch.std_mean(inputs[0], dim=(0, 2, 3, 4), unbiased=False)
        penalties.append(
            (mean - layer.running_mean).square().sum()
            + (std - layer.running_var.sqrt()).square().sum()
        )

    layers = [
        m
        for stage in (model.stem, model.encoders)
        for m in stage.modules()
        if isinstance(m, nn.BatchNorm3d)
    ]
    hooks = [layer.register_forward_hook(match_statistics) for layer in layers[1:]]
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            penalties.clear()
            content = (model.encode(optimized)[-1] - reference).square().sum()
            loss = content + sum(penalties)
            loss.backward()
            optimizer.step()
    finally:
        for hook in hooks:
            hook.remove()
    return transfer_amplitude(optimized.detach(), target, ratio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_blocks_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--inv_steps", type=int, default=300)
    parser.add_argument("--inv_lr", type=float, default=0.01)
    parser.add_argument("--noise_lambda", type=float, default=0.3)
    parser.add_argument("--fft_low_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = sorted(args.blocks_dir.glob("*_blocks.npz"))
    if not paths:
        parser.error(f"No *_blocks.npz files in {args.blocks_dir}")
    if args.blocks_dir.resolve() == args.output_blocks_dir.resolve():
        parser.error("Choose a separate output directory for transformed blocks")
    if args.batch_size < 1 or args.inv_steps < 1:
        parser.error("Use positive --batch_size and --inv_steps")
    if not 0 < args.fft_low_ratio <= 0.5:
        parser.error("--fft_low_ratio must be in (0, 0.5]")
    args.output_blocks_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = build_aortaseg(device=args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state))
    model.eval().requires_grad_(False)
    for path in tqdm(paths, desc="Domain inversion"):
        with np.load(path) as data:
            if not data["normalized"]:
                raise ValueError(f"Expected normalized blocks in {path}")
            metadata = {
                key: data[key]
                for key in (
                    "case_id",
                    "ind_block",
                    "original_shape",
                    "original_image_shape",
                    "crop_bbox",
                    "affine",
                )
            }
            blocks = data["blocks_img"]
        transformed = np.empty_like(blocks, dtype=np.float32)
        valid = tuple(slice(0, n) for n in blocks.shape[1:])
        for start in range(0, len(blocks), args.batch_size):
            batch = blocks[start : start + args.batch_size]
            images = np.stack([_pad_block(block, 0) for block in batch])
            target = torch.as_tensor(images[:, None], dtype=torch.float32, device=args.device)
            result = invert(
                model, target, args.inv_steps, args.inv_lr, args.noise_lambda, args.fft_low_ratio
            )
            transformed[start : start + len(batch)] = result[(slice(None), 0) + valid].cpu().numpy()
        np.savez_compressed(
            args.output_blocks_dir / path.name, **metadata, normalized=True, blocks_img=transformed
        )


if __name__ == "__main__":
    main()
