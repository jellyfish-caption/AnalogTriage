from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import phychip_v1_expanded_adapter as adapter
from experiments import phychip_v1_probe_toolbox as toolbox


class ProbeToolboxTests(unittest.TestCase):
    def test_rejects_task_outside_frozen_scope(self) -> None:
        with self.assertRaises(toolbox.MeasurementError):
            toolbox.measure("tier1-level-shift-l2-v01", "missing.sp")

    def test_returns_raw_transcript_without_checker_verdict(self) -> None:
        task_id = "tier0-current-mirror-l2-v01"
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "candidate.sp"
            candidate.write_text(adapter.TASKS[task_id].reference_dut, encoding="utf-8")
            completed = subprocess.CompletedProcess(
                args=["ngspice"], returncode=0, stdout="iout_p9 = 1e-4\n", stderr="note\n"
            )
            with mock.patch.object(toolbox.subprocess, "run", return_value=completed):
                result = toolbox.measure(task_id, str(candidate), ngspice="ngspice")
        self.assertEqual(result["status"], "ok")
        self.assertIn("iout_p9", result["combined"])
        self.assertNotIn("verdict", result)
        self.assertNotIn("checker", result)


if __name__ == "__main__":
    unittest.main()
