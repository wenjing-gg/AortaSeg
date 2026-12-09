import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from aortaseg.data import CTABlockDataset3D
from scripts.VOIandBlock_TS import process_single_case


class PreprocessingTest(unittest.TestCase):
    def test_locator_only_crops_and_retains_full_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.arange(125, dtype=np.float32).reshape(5, 5, 5)
            path = root / "a_image.nii.gz"
            nib.save(nib.Nifti1Image(image, np.eye(4)), path)
            labels = np.zeros(image.shape, dtype=np.uint8)
            labels[0, 0, 0] = 1
            labels[3, 3, 3] = 2
            nib.save(nib.Nifti1Image(labels, np.eye(4)), root / "a_label.nii.gz")
            mask = np.zeros_like(labels)
            mask[2:4, 2:4, 2:4] = 1
            with patch(
                "scripts.VOIandBlock_TS.run_totalsegmentator",
                return_value=nib.Nifti1Image(mask, np.eye(4)),
            ):
                output = process_single_case(path, root)
            with np.load(output) as data:
                np.testing.assert_array_equal(data["crop_bbox"], [2, 3, 2, 3, 2, 3])
                np.testing.assert_array_equal(data["full_label"], labels)
                np.testing.assert_array_equal(data["blocks_label"][0], labels[2:4, 2:4, 2:4])
            block, target, _, _ = CTABlockDataset3D(root)[0]
            self.assertEqual(target[1, 1, 1].item(), 2)
            self.assertAlmostEqual(
                block[0, 1, 1, 1].item(), (image[3, 3, 3] - image.mean()) / image.std()
            )

    def test_unlabeled_anisotropic_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "b_image.nii.gz"
            image = np.arange(27, dtype=np.int16).reshape(3, 3, 3)
            nib.save(nib.Nifti1Image(image, np.diag([1, 1, 2, 1])), path)
            output = process_single_case(path, root, no_crop=True)
            with np.load(output) as data:
                np.testing.assert_array_equal(data["affine"], np.eye(4))
                np.testing.assert_array_equal(data["original_shape"], [3, 3, 5])
                self.assertNotIn("full_label", data)
                self.assertNotIn("blocks_label", data)
            with self.assertRaises(ValueError):
                CTABlockDataset3D(root)

            labels = np.zeros_like(image, dtype=np.uint8)
            labels[:, :, 1] = 2
            nib.save(nib.Nifti1Image(labels, np.diag([1, 1, 2, 1])), root / "b_label.nii.gz")
            process_single_case(path, root, no_crop=True)
            with np.load(output) as data:
                np.testing.assert_array_equal(data["full_label"][0, 0], [0, 2, 2, 0, 0])
