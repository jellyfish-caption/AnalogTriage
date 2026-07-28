from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT_ROOT / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import phychip_v1_expanded_adapter as adapter
from experiments.build_phychip_v1_probgen_validation import registered_variants


class ProbGenValidationBuilderTests(unittest.TestCase):
    def test_every_scope_task_has_deterministic_diverse_variants(self) -> None:
        for task_id in (
            "tier0-current-mirror-l2-v01",
            "tier0-cs-stage-l2-v01",
            "tier0-diff-pair-l2-v01",
        ):
            first = registered_variants(adapter.TASKS[task_id])
            second = registered_variants(adapter.TASKS[task_id])
            self.assertEqual(first, second)
            hashes = {adapter.sha256_text(candidate) for _, _, candidate in first}
            self.assertEqual(len(hashes), len(first))
            self.assertGreaterEqual(len(first), 15, task_id)
            self.assertTrue(
                any(family == "qualification_structural" for _, family, _ in first)
            )


if __name__ == "__main__":
    unittest.main()
