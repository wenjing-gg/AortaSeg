import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from aortaseg.model import AortaSeg
from scripts.domain_inversion import invert, transfer_amplitude
from scripts.ttaCTA_t import adapt


class AdaptationTests(unittest.TestCase):
    def test_inversion_preserves_source_statistics_and_shape(self):
        model = AortaSeg(features=(2, 4)).eval().requires_grad_(False)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        x = torch.randn(1, 1, 12, 12, 12)
        y = invert(model, x, steps=1, lr=0.01, noise=0.3, ratio=0.1)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(model.state_dict(), before)
        torch.testing.assert_close(transfer_amplitude(x, x, 0.1), x)

    def test_one_update_per_pass_and_frozen_source(self):
        source = torch.nn.Conv3d(1, 3, 1).eval().requires_grad_(False)
        original = source.weight.clone()
        blocks = np.ones((2, 4, 4, 4), dtype=np.float32)
        regions = [(slice(0, 4),) * 3] * 2
        counts = np.full((4, 4, 4), 2, dtype=np.float32)
        args = SimpleNamespace(
            tta_lr=1e-4,
            tta_steps=5,
            batch_size=1,
            device="cpu",
            gap_boost=3,
            pseudo_loss_weight=1,
            shape_loss_weight=1,
            entropy_weight=1,
        )
        step = torch.optim.Adam.step
        with patch("scripts.ttaCTA_t._pad_block", side_effect=lambda block, _: block), patch.object(
            torch.optim.Adam, "step", autospec=True, side_effect=step
        ) as updates:
            adapted = adapt(source, blocks, regions, counts, np.zeros_like(counts), args)
        self.assertEqual(updates.call_count, 5)
        torch.testing.assert_close(source.weight, original)
        self.assertFalse(torch.equal(adapted.weight, original))


if __name__ == "__main__":
    unittest.main()
