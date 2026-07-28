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

from experiments import phychip_v1_expanded_transfer as transfer


class ExpandedTransferUnitTests(unittest.TestCase):
    def test_expected_population_is_frozen(self) -> None:
        self.assertEqual(transfer.EXPECTED_TASKS, 15)
        self.assertEqual(transfer.EXPECTED_SAMPLES_PER_TASK, 20)
        self.assertEqual(transfer.EXPECTED_UNITS, 300)
        self.assertEqual(len(transfer.expanded.TASKS), 15)

    def test_current_sense_supply_current_is_parsed(self) -> None:
        metrics = transfer.parse_measurements("i(vdd) = -5.00000e-04\n")
        self.assertEqual(metrics["i_vdd"], -5e-4)

    def test_missing_round0_output_gets_deterministic_empty_contract(self) -> None:
        trial = {"candidate_path": None}
        first = transfer.source_candidate_and_stdout(
            trial, "tier1-current-sense-l2-v01"
        )
        second = transfer.source_candidate_and_stdout(
            trial, "tier1-current-sense-l2-v01"
        )
        self.assertEqual(first, second)
        candidate, path, stdout, policy = first
        self.assertIsNone(path)
        self.assertEqual(stdout, "")
        self.assertEqual(policy, "empty_contract_for_missing_round0_output")
        self.assertIn(
            ".subckt DUT vsense_p vsense_n out vdd vss", candidate
        )


if __name__ == "__main__":
    unittest.main()
