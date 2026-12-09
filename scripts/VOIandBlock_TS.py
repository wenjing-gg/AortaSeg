from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from tqdm import tqdm


def box_slices(box):
    return tuple(slice(lo, hi + 1) for lo, hi in np.asarray(box).reshape(3, 2))


def compute_blocks_for_volume(volume_shape, block_size=64, block_pad=0):
    if not 1 <= block_size <= 64 or block_pad < 0:
        raise ValueError("Use block_size in [1, 64] and nonnegative block_pad")

    def intervals(length):
        if length <= block_size:
            return [(0, length - 1)]
        stride = max(1, block_size - 1)
        count = 1 + int(np.ceil((length - block_size) / stride)) + block_pad
        starts = np.unique(np.rint(np.linspace(0, length - block_size, count)).astype(int))
        return [(start, start + block_size - 1) for start in starts]

    boxes = product(*(intervals(length) for length in volume_shape))
    return np.asarray(list(boxes), dtype=int).reshape(-1, 6)


def aorta_bbox(mask, expansion_ratio):
    if not mask.any():
        raise ValueError("TotalSegmentator found no aorta")
    bounds = []
    for axis, length in enumerate(mask.shape):
        occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        lo, hi = occupied[0], occupied[-1]
        pad = int(round((hi - lo + 1) * expansion_ratio / 2))
        bounds.extend((max(0, lo - pad), min(length - 1, hi + pad)))
    return bounds


def run_totalsegmentator(image_path, fast):
    from totalsegmentator.python_api import totalsegmentator

    return totalsegmentator(
        input=str(image_path),
        roi_subset=["aorta"],
        ml=True,
        fast=fast,
        nr_thr_resamp=1,
        nr_thr_saving=1,
    )


def process_single_case(
    image_path,
    output_dir,
    block_size=64,
    block_pad=0,
    expansion_ratio=0.1,
    fast=False,
    no_crop=False,
):
    image_path = Path(image_path)
    case_id = image_path.name.removesuffix("_image.nii.gz")
    label_path = image_path.with_name(f"{case_id}_label.nii.gz")
    native = nib.load(image_path)
    cta = nib.Nifti1Image(native.get_fdata(dtype=np.float32), native.affine)
    grid = resample_to_output(cta, voxel_sizes=1.0, order=1, cval=-1024)
    del cta, native
    image = np.asarray(grid.dataobj, dtype=np.float32)
    image -= image.mean(dtype=np.float64)
    image /= max(float(image.std(dtype=np.float64)), 1e-6)

    if no_crop:
        bbox = [v for length in grid.shape for v in (0, length - 1)]
    else:
        locator = run_totalsegmentator(image_path, fast)
        mask = resample_from_to(locator, grid, order=0)
        bbox = aorta_bbox(np.asarray(mask.dataobj) > 0, expansion_ratio)
        del locator, mask

    roi = box_slices(bbox)
    shape = image[roi].shape
    boxes = compute_blocks_for_volume(shape, block_size, block_pad)

    def blocks(volume):
        cropped = volume[roi]
        return np.stack([cropped[box_slices(box)] for box in boxes])

    arrays = dict(
        case_id=case_id,
        blocks_img=blocks(image),
        normalized=True,
        ind_block=boxes,
        original_shape=shape,
        original_image_shape=grid.shape,
        crop_bbox=bbox,
        affine=grid.affine,
    )
    if label_path.exists():
        reference = resample_from_to(nib.load(label_path), grid, order=0)
        labels = np.asarray(reference.dataobj)
        if not np.isin(labels, (0, 1, 2)).all():
            raise ValueError(f"{label_path} must use 0=background, 1=TL, 2=FL")
        labels = labels.astype(np.uint8)
        if not labels.any():
            raise ValueError(f"No foreground in {label_path} on the CTA grid")
        arrays.update(full_label=labels, blocks_label=blocks(labels))

    output_path = Path(output_dir) / f"{case_id}_blocks.npz"
    np.savez_compressed(output_path, **arrays)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--block_pad", type=int, default=0)
    parser.add_argument("--expansion_ratio", type=float, default=0.1)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no_crop", action="store_true")
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob("*_image.nii.gz"))
    if not paths:
        parser.error(f"No *_image.nii.gz files in {args.data_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(paths, desc="Preparing CTA blocks"):
        process_single_case(
            path,
            args.output_dir,
            args.block_size,
            args.block_pad,
            args.expansion_ratio,
            args.fast,
            args.no_crop,
        )


if __name__ == "__main__":
    main()
