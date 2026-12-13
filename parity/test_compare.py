"""A matching prefix alone must never produce a parity score."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare


class ParityTest(unittest.TestCase):
    def test_truncated_or_unequal_inputs(self):
        with TemporaryDirectory() as tmp:
            ours, golden = Path(tmp) / 'ours', Path(tmp) / 'golden'
            for kind, size in [('rgbf16', 96), ('yuv8', 24), ('yuv10', 48)]:
                ours.write_bytes(bytes(size))
                for length in (0, size + 1, 2 * size):
                    golden.write_bytes(bytes(length))
                    with self.subTest(kind=kind, length=length):
                        with patch.object(sys, 'argv', ['compare.py', kind, str(ours), str(golden), '4', '4']):
                            with self.assertRaisesRegex(SystemExit, 'frames|frame counts differ'):
                                compare.main()


if __name__ == '__main__':
    unittest.main()
