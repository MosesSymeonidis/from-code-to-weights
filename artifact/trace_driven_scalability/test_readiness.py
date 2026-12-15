"""Targeted runner tests without executing CPU or GPU placement workloads."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run import classify, estimates, frozen_host_bytes, host_available_bytes, launch


class ReadinessTest(unittest.TestCase):
    def test_weighted_staging_and_cgroup_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / 'meminfo'
            proc.write_text('MemAvailable: 8192 kB\n')
            self.assertEqual(host_available_bytes(proc, root), 8 * 2**20)
            (root / 'memory.max').write_text(str(4 * 2**20))
            (root / 'memory.current').write_text(str(2**20))
            self.assertEqual(host_available_bytes(proc, root), 3 * 2**20)
        self.assertEqual(frozen_host_bytes('C', 256, 256, 32), 4 * 2**30)
        self.assertEqual(frozen_host_bytes('B', 256, 256, 32), 0)
        self.assertLess(estimates('C', 128, 128, 128, 'C3-1')[1], 8 * 2**30)
        self.assertGreater(estimates('C', 256, 128, 128, 'C3-1')[1], 8 * 2**30)

    def test_failure_status_and_resume(self):
        for exception, status in [(MemoryError(), 'oom'), (type('Unsupported', (RuntimeError,), {})(), 'unsupported_backend'),
                                  (type('BackendCompilerFailed', (RuntimeError,), {})(), 'compilation_failure')]:
            self.assertEqual(classify(exception, False), status)
        with TemporaryDirectory() as directory, patch('run.subprocess.Popen') as popen, patch('run.signal_group'):
            root = Path(directory)
            proc = popen.return_value
            proc.wait.side_effect = [subprocess.TimeoutExpired('worker', 1), 0]
            proc.returncode = -9
            self.assertFalse(launch(root, {}, 'performance', 1, 0))
            self.assertEqual(json.loads((root / 'performance-failure.json').read_text())['status'], 'timeout')
            self.assertFalse((root / 'performance-complete.json').exists())
            self.assertTrue(launch(root, {}, 'performance', 1, 0))
            self.assertTrue(launch(root, {}, 'performance', 1, 0))
            self.assertEqual(popen.call_count, 2)


if __name__ == '__main__':
    unittest.main()
