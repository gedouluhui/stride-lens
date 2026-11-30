"""V3 dense CPU dtype, byte-overlap, compatibility, and model-example regressions."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from stridelens import capture, render_html, validate_snapshot
from test_report import DataScript, sample

ROOT = Path(__file__).resolve().parents[1]
EXTENDED_UNSIGNED = tuple(dtype for name in ('uint16', 'uint32', 'uint64')
                          if (dtype := getattr(torch, name, None)) is not None)
EXTENDED_SIZES = {'uint16': 2, 'uint32': 4, 'uint64': 8}
DTYPES = (
    (torch.float16, 2),
    (torch.bfloat16, 2),
    (torch.float32, 4),
    (torch.float64, 8),
    (torch.int8, 1),
    (torch.uint8, 1),
    (torch.int16, 2),
    (torch.int32, 4),
    (torch.int64, 8),
    (torch.bool, 1),
) + tuple((dtype, EXTENDED_SIZES[str(dtype).removeprefix('torch.')])
          for dtype in EXTENDED_UNSIGNED)


def tensor_for(dtype):
    if dtype is torch.bool or dtype in EXTENDED_UNSIGNED:
        return torch.zeros((4, 6), dtype=dtype)
    return torch.arange(24, dtype=dtype).reshape(4, 6)


class DenseDtypeTests(unittest.TestCase):
    def test_each_supported_dtype_records_element_size_and_exact_offsets(self):
        # A [1:, 1::2] slice of a contiguous [4, 6] tensor has these element
        # offsets, independently of dtype: 7, 9, 11, 13, 15, 17, 19, 21, 23.
        element_offsets = [7, 9, 11, 13, 15, 17, 19, 21, 23]
        for dtype, element_size in DTYPES:
            with self.subTest(dtype=dtype):
                x = tensor_for(dtype)[1:, 1::2]
                snapshot = capture({'x': x}, view_requests={'x': [-1]})
                row = snapshot['tensors'][0]
                self.assertEqual(row['element_size'], element_size)
                self.assertEqual(row['offsets_bytes'], [n * element_size for n in element_offsets])
                self.assertEqual(row['unique_bytes'], 9 * element_size)
                self.assertFalse(row['internal_overlap'])
                self.assertEqual(snapshot['views'][0]['status'], 'accepted')
                validate_snapshot(snapshot)

    def test_cross_dtype_storage_views_have_exact_byte_overlap(self):
        base = torch.arange(16, dtype=torch.uint8)
        halves = base.view(torch.float16)
        words = base.view(torch.float32)[1:3]
        snapshot = capture({'bytes': base, 'halves': halves, 'words': words})
        rows = {row['name']: row for row in snapshot['tensors']}
        self.assertEqual(rows['bytes']['offsets_bytes'], list(range(16)))
        self.assertEqual(rows['halves']['offsets_bytes'], list(range(0, 16, 2)))
        self.assertEqual(rows['words']['offsets_bytes'], [4, 8])
        self.assertEqual(rows['words']['storage_offset_elements'], 1)
        self.assertTrue(all(rows[name]['element_size'] == size
                            for name, size in [('bytes', 1), ('halves', 2), ('words', 4)]))
        pairs = {(pair['a'], pair['b']): pair for pair in snapshot['pairs']}
        self.assertEqual(pairs['bytes', 'halves']['overlap_bytes'], 16)
        self.assertEqual(pairs['bytes', 'words']['overlap_bytes'], 8)
        self.assertEqual(pairs['halves', 'words']['overlap_bytes'], 8)
        self.assertTrue(all(pair['same_storage_region'] for pair in pairs.values()))
        validate_snapshot(snapshot)

    def test_cross_dtype_equal_starts_are_not_treated_as_equal_byte_sets(self):
        base = torch.zeros(4, dtype=torch.uint8)
        snapshot = capture({'byte': base[:1], 'half': base.view(torch.float16)[:1],
                            'next_byte': base[1:2]})
        pairs = {(pair['a'], pair['b']): pair for pair in snapshot['pairs']}
        self.assertEqual(pairs['byte', 'half']['overlap_bytes'], 1)
        self.assertEqual(pairs['byte', 'next_byte']['overlap_bytes'], 0)
        self.assertEqual(pairs['half', 'next_byte']['overlap_bytes'], 1)
        validate_snapshot(snapshot)

    def test_cross_dtype_partial_element_overlap_counts_shared_bytes(self):
        words = torch.arange(4, dtype=torch.int32)
        halves = words.view(torch.int16)[1::2]
        snapshot = capture({'words': words, 'halves': halves})
        pair = snapshot['pairs'][0]
        self.assertEqual(snapshot['tensors'][1]['offsets_bytes'], [2, 6, 10, 14])
        self.assertEqual(pair['overlap'], 'yes')
        self.assertEqual(pair['overlap_bytes'], 8)
        validate_snapshot(snapshot)
        forged = copy.deepcopy(snapshot)
        forged['pairs'][0]['overlap_bytes'] = 4
        with self.assertRaises(ValueError):
            validate_snapshot(forged)

    def test_unaligned_cross_dtype_storage_wrappers_overlap_exactly(self):
        backing = bytearray(17)
        wide = torch.frombuffer(backing, dtype=torch.float64, count=2, offset=0)
        narrow = torch.frombuffer(backing, dtype=torch.uint8, count=16, offset=1)
        pair = capture({'wide': wide, 'narrow': narrow})['pairs'][0]
        self.assertFalse(pair['same_storage_region'])
        self.assertEqual(pair['overlap'], 'yes')
        self.assertEqual(pair['overlap_bytes'], 15)

    def test_large_non_float32_layout_keeps_unknown_metrics(self):
        snapshot = capture({'x': torch.zeros(100, dtype=torch.float64)}, max_elements=2)
        row = snapshot['tensors'][0]
        self.assertEqual(row['element_size'], 8)
        self.assertEqual(row['enumeration'], 'budget_exceeded')
        self.assertIsNone(row['offsets_bytes'])
        self.assertIsNone(row['unique_bytes'])
        self.assertIsNone(row['internal_overlap'])
        validate_snapshot(snapshot)


class CompatibilityTests(unittest.TestCase):
    def test_v1_snapshots_with_recorded_element_sizes_still_render(self):
        for element_size in (1, 2, 4, 8):
            with self.subTest(element_size=element_size):
                snapshot = sample()
                row = snapshot['tensors'][0]
                row.update(element_size=element_size, storage_nbytes=2 * element_size,
                           offsets_bytes=[0, element_size], unique_bytes=2 * element_size)
                page = render_html(snapshot)
                parser = DataScript()
                parser.feed(page)
                self.assertEqual(json.loads(''.join(parser.parts)), snapshot)
                self.assertEqual(page.count('CPU / float32'), 0)

    def test_existing_v1_demo_snapshot_still_renders(self):
        snapshot = json.loads((ROOT / 'docs' / 'demo.json').read_text(encoding='utf-8'))
        self.assertEqual(snapshot['schema'], 'stridelens.snapshot.v1')
        page = render_html(snapshot)
        self.assertIn('id="logical-grid"', page)


class LinearBatchNormExampleTests(unittest.TestCase):
    def test_real_model_example_exports_layout_metadata_only(self):
        from examples.linear_batchnorm import build_example, linear_batchnorm_snapshot

        model, inputs, output = build_example()
        snapshot = linear_batchnorm_snapshot()
        validate_snapshot(snapshot)
        self.assertEqual(snapshot['schema'], 'stridelens.snapshot.v1')
        self.assertEqual({row['name'] for row in snapshot['tensors']}, {
            'input', 'linear.weight', 'linear.bias', 'batchnorm.weight',
            'batchnorm.bias', 'batchnorm.running_mean', 'batchnorm.running_var',
            'batchnorm.num_batches_tracked', 'output',
        })
        text = json.dumps(snapshot)
        tensors = [inputs, output, *model.parameters(), *model.buffers()]
        for tensor in tensors:
            self.assertNotIn(str(tensor.untyped_storage().data_ptr()), text)
        for marker in ('8675309', '1234567', '2345678', '3456789'):
            self.assertNotIn(marker, text)
        self.assertNotIn('data_ptr', text)

    def test_real_model_example_cli_writes_html_and_json(self):
        script = ROOT / 'examples' / 'linear_batchnorm.py'
        env = os.environ.copy()
        env['PYTHONPATH'] = str(ROOT / 'src')
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script), '--out', 'model.html', '--json', 'model.json'],
                cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding='utf-8', errors='replace', timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            snapshot = json.loads(Path(directory, 'model.json').read_text(encoding='utf-8'))
            validate_snapshot(snapshot)
            self.assertTrue(Path(directory, 'model.html').is_file())


if __name__ == '__main__':
    unittest.main()
