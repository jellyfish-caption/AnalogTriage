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

from experiments import phychip_v1_checker_aligned_round0 as round0
from experiments import phychip_v1_checker_aligned_transfer as transfer


class CheckerAlignedScopeTests(unittest.TestCase):
    def test_round0_scope_matches_probgen_scope(self) -> None:
        self.assertEqual(round0.TASK_IDS, transfer.TASK_IDS)
        self.assertEqual(len(round0.TASK_IDS), 3)

    def test_transfer_population_is_sixty_after_configuration(self) -> None:
        original_tasks = transfer.expanded.TASKS
        original_facade_tasks = transfer.round0.AdapterFacade.TASKS
        original_expected_tasks = transfer.transfer.EXPECTED_TASKS
        original_expected_units = transfer.transfer.EXPECTED_UNITS
        original_campaign = transfer.transfer.CAMPAIGN_ID
        original_source = transfer.transfer.DEFAULT_SOURCE
        original_qualification = transfer.transfer.DEFAULT_QUALIFICATION
        try:
            transfer.configure_scope()
            self.assertEqual(transfer.transfer.EXPECTED_TASKS, 3)
            self.assertEqual(transfer.transfer.EXPECTED_UNITS, 60)
            self.assertEqual(
                set(transfer.expanded.TASKS),
                set(transfer.TASK_IDS),
            )
        finally:
            transfer.expanded.TASKS = original_tasks
            transfer.round0.AdapterFacade.TASKS = original_facade_tasks
            transfer.transfer.EXPECTED_TASKS = original_expected_tasks
            transfer.transfer.EXPECTED_UNITS = original_expected_units
            transfer.transfer.CAMPAIGN_ID = original_campaign
            transfer.transfer.DEFAULT_SOURCE = original_source
            transfer.transfer.DEFAULT_QUALIFICATION = original_qualification


if __name__ == "__main__":
    unittest.main()
