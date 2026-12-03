"""Regression checks for precomputed SDF targets."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from datasets.rgb_binary_cached import CachedRGBBinaryDataset
from models.DiffUNet3201.diffunet.sdf_target import binary_sdf_target


class SDFCacheChecks(unittest.TestCase):
    def test_all_transforms_and_radii(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'images').mkdir()
            (root / 'masks').mkdir()
            mixed = np.zeros((23, 31), dtype=np.uint8)
            mixed[:12, 5:17] = 255
            mixed[14:18, 21:29] = 255
            mixed[3:5, 8:10] = 0
            masks = [mixed, np.zeros_like(mixed), np.full_like(mixed, 255)]
            for i, mask in enumerate(masks):
                Image.fromarray(np.repeat(mask[..., None], 3, axis=2)).save(root / 'images' / f'{i}.png')
                Image.fromarray(mask).save(root / 'masks' / f'{i}.png')
            for split in ('train', 'val'):
                (root / f'{split}.txt').write_text('0\n1\n2\n')
            for radius in (3.5, 16.0, 64.0):
                ds = CachedRGBBinaryDataset(root, 'train', output_size=(32, 32), sdf_radius=radius)
                self.assertEqual(ds.cache_nbytes, 3 * 32 * 32 * 8)
                for k in range(4):
                    for axis in range(2):
                        for i in range(3):
                            with patch('numpy.random.randint', side_effect=[k, axis]), patch(
                                'models.DiffUNet3201.diffunet.sdf_target.binary_sdf_target',
                                side_effect=AssertionError('EDT recomputed on access')
                            ):
                                sample = ds[i]
                            expected = binary_sdf_target(sample['label'][None], radius=radius)[0]
                            self.assertTrue(torch.equal(sample['sdf'], expected))
                            self.assertEqual(sample['sdf_radius'], radius)
                ds[0]['sdf'].fill_(999)
                batch = next(iter(DataLoader(ds, batch_size=3, num_workers=0)))
                self.assertTrue(torch.equal(batch['sdf'], binary_sdf_target(batch['label'], radius=radius)))
                self.assertEqual(batch['sdf'].shape, (3, 1, 32, 32))
            val = CachedRGBBinaryDataset(root, 'val', output_size=(32, 32), sdf_radius=16.0)
            self.assertNotIn('sdf', val[0])
            uncached = CachedRGBBinaryDataset(root, 'train', output_size=(32, 32))
            self.assertNotIn('sdf', uncached[0])


if __name__ == '__main__':
    unittest.main()
