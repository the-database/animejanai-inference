"""Regression checks for the release benchmark, without loading a GPU backend."""
import os
from pathlib import Path
import unittest

from release_bench import backend, conf_text, ran_native, verdict


class ReleaseBenchTest(unittest.TestCase):
    def test_positive_dispatch_required_for_every_step(self):
        native = 'Native kernels: 18 kernels, 48 ch'
        vk_native = '   native kernels: 18 kernels, 48 ch; Vulkan plain'
        fallback = 'TensorRT (native kernels not used: unsupported op Abs on the data path)'
        dml_fallback = '   DirectML (native kernels not used: unsupported op)'
        self.assertTrue(ran_native(native))
        self.assertTrue(ran_native(vk_native))
        self.assertFalse(ran_native(fallback))
        self.assertFalse(ran_native(dml_fallback))
        self.assertFalse(ran_native(native + '\n' + fallback))
        self.assertFalse(ran_native(vk_native + '\n' + dml_fallback))

    def test_backend_library_selection(self):
        root = Path('/tmp/build')
        if os.name == 'nt':
            self.assertEqual(backend(root).name, 'aji_trt.dll')
            self.assertEqual(backend(root, 'tensorrt').name, 'aji_trt.dll')
            self.assertEqual(backend(root, 'vulkan').name, 'aji_vk.dll')
            self.assertEqual(backend(root, 'directml').name, 'aji_dml.dll')
        else:
            self.assertEqual(backend(root).name, 'libaji_trt.so')
            self.assertEqual(backend(root, 'vulkan').name, 'libaji_vk.so')

    def test_conf_text_backend_header(self):
        trt = conf_text('video', 'foo')
        vk = conf_text('video', 'foo', 'vulkan')
        dml = conf_text('video', 'foo', 'directml')
        self.assertIn('backend=TensorRT\nnative=on\n', trt)
        self.assertIn('backend=Vulkan\nnative=on\n', vk)
        self.assertIn('backend=DirectML\nnative=off\n', dml)

    def test_only_absent_reference_is_new(self):
        error = {'error': 'worker exited 1'}
        self.assertEqual(verdict(None, {}, 1, 1)[0], 'new')
        self.assertEqual(verdict(error, {}, 1, 1)[0], 'FAIL')
        self.assertEqual(verdict(None, error, 1, 1)[0], 'FAIL')


if __name__ == '__main__':
    unittest.main()
