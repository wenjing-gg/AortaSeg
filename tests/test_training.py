import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from aortaseg.losses import SegmentationLoss3D, volume_loss
from aortaseg.model import AortaSeg
from aortaseg.training import case_loss, spatial
from scripts import train_sourceCTA_block as trainer


class TrainingTests(unittest.TestCase):
    def test_duplicate_case_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / name for name in ("train", "val", "test")]
            for folder, case_id in zip(folders, ("a", "b", "b")):
                folder.mkdir()
                np.savez(folder / "case_blocks.npz", case_id=case_id, blocks_label=[0])
            with self.assertRaisesRegex(ValueError, "Duplicate case b"):
                trainer.case_splits(*folders)

    def test_validation_dice_selects_checkpoint_before_testing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, cases in {"train": ("a", "b"), "val": ("c",), "test": ("d",)}.items():
                (root / split).mkdir()
                for case in cases:
                    np.savez(root / split / f"{case}_blocks.npz", case_id=case, blocks_label=[0])
            argv = [
                "--data_dir", str(root / "train"),
                "--val_dir", str(root / "val"),
                "--test_dir", str(root / "test"),
                "--checkpoint_dir", tmp, "--epochs", "3", "--gpu", "-1",
            ]
            losses = iter([3, 1, 1, 2, 5, 0])
            validation = iter([0.9, 0.2, 0.1])
            tested = []

            def loss(model, *args, **kwargs):
                weight = model.weight.sum()
                return weight - weight.detach() + next(losses)

            def evaluate(loader, model, device, directory, *args, **kwargs):
                if Path(directory).name == "val":
                    return 0, {"dice_mean": next(validation)}, [], []
                self.assertEqual(Path(directory), root / "test")
                tested.append(model.weight.detach().clone())
                return 0, {}, ["d"], [{"dice_mean": 0.5}]

            with patch.multiple(
                trainer,
                build_aortaseg=lambda **kwargs: torch.nn.Linear(1, 1),
                read_case=lambda *args: (),
                case_loss=loss,
                eval_loader=lambda *args: object(),
                evaluate_case_level_with_loss=evaluate,
                print_case_level_results=lambda *args: None,
            ):
                trainer.train(trainer.build_parser().parse_args(argv))
            saved = torch.load(root / "aortaseg_best.pth", weights_only=True)
            self.assertEqual(saved["epoch"], 1)
            self.assertEqual(saved["best_val_dice"], 0.9)
            self.assertEqual(len(tested), 1)
            torch.testing.assert_close(tested[0], saved["model_state_dict"]["weight"])

    def test_overlap_average_excludes_padding_and_backpropagates(self):
        criterion = SegmentationLoss3D()
        scores = torch.randn(2, 3, 4, 1, 1, requires_grad=True)
        masks = torch.zeros(2, 4, 1, 1, dtype=torch.long)
        boxes = [[0, 2, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0]]
        loss = volume_loss(criterion, scores, masks, boxes, (4, 1, 1))
        probs = scores.softmax(1)
        expected = torch.cat(
            [
                probs[0, :, :1],
                (probs[0, :, 1:3] + probs[1, :, :2]) / 2,
                probs[1, :, 2:3],
            ],
            dim=1,
        )
        torch.testing.assert_close(loss, criterion(expected.log()[None], masks[:1]))
        loss.backward()
        self.assertTrue((scores.grad[:, :, 3] == 0).all())
        self.assertGreater(scores.grad[0, :, 1:3].abs().sum().item(), 0)
        self.assertGreater(scores.grad[1, :, :2].abs().sum().item(), 0)

    def test_spatial_round_trip(self):
        x = torch.arange(24).reshape(1, 2, 3, 4)
        transformed = spatial(x, 1, [-3])
        torch.testing.assert_close(spatial(transformed, 1, [-3], inverse=True), x)

    def test_joint_gradient_and_batch_norm(self):
        model = AortaSeg(features=(2, 3, 4, 5))
        x = torch.randn(2, 1, 16, 16, 16)
        y = torch.randint(0, 3, (2, 16, 16, 16))
        boxes = [[0, 15, 0, 15, 0, 15], [16, 31, 0, 15, 0, 15]]
        loss = case_loss(model, SegmentationLoss3D(), x, y, boxes, (32, 16, 16), 1, augment=False)
        loss.backward()
        self.assertEqual(int(model.stem.block[1].num_batches_tracked), 2)
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.aux_heads[-1].weight.grad.abs().sum().item(), 0)
