"""Regression checks for the release benchmark, without loading a GPU backend."""
import unittest

from release_bench import ran_native, verdict


class ReleaseBenchTest(unittest.TestCase):
    def test_positive_dispatch_required_for_every_step(self):
        native = 'Native kernels: 18 kernels, 48 ch'
        fallback = 'TensorRT (native kernels not used: unsupported op Abs on the data path)'
        self.assertTrue(ran_native(native))
        self.assertFalse(ran_native(fallback))
        self.assertFalse(ran_native(native + '\n' + fallback))

    def test_only_absent_reference_is_new(self):
        error = {'error': 'worker exited 1'}
        self.assertEqual(verdict(None, {}, 1, 1)[0], 'new')
        self.assertEqual(verdict(error, {}, 1, 1)[0], 'FAIL')
        self.assertEqual(verdict(None, error, 1, 1)[0], 'FAIL')


if __name__ == '__main__':
    unittest.main()
