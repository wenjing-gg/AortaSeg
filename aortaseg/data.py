from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _pad_block(block: np.ndarray, fill_value=0) -> np.ndarray:
    if block.shape == (64, 64, 64):
        return block
    if block.ndim != 3 or max(block.shape) > 64:
        raise ValueError(f"Expected a block up to 64³, got {block.shape}")
    return np.pad(block, [(0, 64 - n) for n in block.shape], constant_values=fill_value)


class CTABlockDataset3D(Dataset):

    def __init__(self, data_dir, phase="val"):
        self.block_list = []
        for path in sorted(Path(data_dir).glob("*_blocks.npz")):
            with np.load(path) as data:
                if "blocks_label" not in data or "full_label" not in data:
                    raise ValueError(f"{phase} requires reference labels in {path}")
                case_id = str(data["case_id"])
                for index in range(len(data["ind_block"])):
                    self.block_list.append(dict(npz_path=path, case_id=case_id, block_idx=index))
        if not self.block_list:
            raise ValueError(f"No blocks in {data_dir}")
        self._path = None

    def __len__(self):
        return len(self.block_list)

    def __getitem__(self, idx):
        item = self.block_list[idx]
        path = item["npz_path"]
        if path != self._path:
            with np.load(path) as data:
                self._images = data["blocks_img"]
                self._labels = data["blocks_label"]
                spacing = np.linalg.norm(data["affine"][:3, :3], axis=0)
                self._spacing = torch.as_tensor(spacing, dtype=torch.float32)
            self._path = path
        index = item["block_idx"]
        image = torch.from_numpy(_pad_block(self._images[index])).float().unsqueeze(0)
        label = torch.from_numpy(_pad_block(self._labels[index])).long()
        return image, label, f"{item['case_id']}_block{index:03d}", self._spacing
