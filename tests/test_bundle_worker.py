"""Regression for the unindexed CUDA device rejected by the memory-limit API."""

import unittest
from unittest.mock import patch

import torch

from scripts.audits.bundle_worker import indexed_device


class BundleDeviceTests(unittest.TestCase):
    def test_cuda_uses_the_current_explicit_index(self):
        with patch('torch.cuda.current_device',return_value=2) as current:
            self.assertEqual(indexed_device(torch,'cuda'),torch.device('cuda:2'))
            current.assert_called_once_with()

    def test_explicit_cuda_index_and_cpu_do_not_query_cuda(self):
        with patch('torch.cuda.current_device',side_effect=AssertionError('unexpected CUDA query')):
            self.assertEqual(indexed_device(torch,'cuda:0'),torch.device('cuda:0'))
            self.assertEqual(indexed_device(torch,'cpu'),torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
