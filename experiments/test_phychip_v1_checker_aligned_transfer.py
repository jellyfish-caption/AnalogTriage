from __future__ import annotations

import hashlib
import unittest

from experiments import phychip_v1_checker_aligned_transfer as transfer
from experiments import phychip_v1_expanded_round0 as expanded_round0
from experiments import phychip_v1_expanded_transfer as expanded_transfer
from experiments import phychip_v1_transfer as base


class CheckerAlignedTransferTests(unittest.TestCase):
    def test_registered_search_installs_all_checker_aligned_helpers(self) -> None:
        transfer.configure_registered_search()
        self.assertIs(base.adapter, expanded_round0.AdapterFacade)
        self.assertIs(base.parse_measurements, expanded_transfer.parse_measurements)
        self.assertIs(base.metric_loss, expanded_transfer.metric_loss)
        self.assertIs(base.numeric_parameters, expanded_transfer.numeric_parameters)

    def test_budget_scoped_path_b_payload_is_exact_and_noncausal(self) -> None:
        search = {
            "route": "B",
            "actual_calls": 300,
            "best_metrics": {"av_dc_db": 40.5},
        }
        payload = transfer.payload_for_search(search)
        self.assertEqual(payload, base.route_payload(search))
        self.assertIn("exactly 300", payload)
        self.assertIn("not proof of mathematical infeasibility", payload)
        self.assertIn("structural correction", payload)

    def test_search_error_payload_makes_no_topology_claim(self) -> None:
        search = {"route": "ERROR", "actual_calls": 0}
        payload = transfer.payload_for_search(search)
        self.assertEqual(payload, base.route_payload(search))
        self.assertIn("infrastructure/search ERROR", payload)
        self.assertIn("not evidence", payload)

    def test_path_a_replay_mismatch_is_not_committed(self) -> None:
        payload = transfer.payload_for_search(
            {"route": "A", "actual_calls": 12}, replay_mismatch=True
        )
        self.assertIn("did not reproduce PASS", payload)
        self.assertIn("do not commit", payload)
        self.assertIn("infrastructure/search ERROR", payload)

    def test_frozen_path_b_payload_digest(self) -> None:
        payload = transfer.payload_for_search(
            {"route": "B", "actual_calls": 300, "best_metrics": {}}
        )
        self.assertEqual(
            hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            "cabcda4c7333f552dc98ed1362d96654cfa937de42b4d061a28e21f90ab0251f",
        )

    def test_missing_round0_output_uses_registered_empty_contract(self) -> None:
        task_id = "tier0-diff-pair-l2-v01"
        candidate, path, stdout, policy = expanded_transfer.source_candidate_and_stdout(
            {"candidate_path": None}, task_id
        )
        self.assertIsNone(path)
        self.assertEqual(stdout, "")
        self.assertEqual(policy, "empty_contract_for_missing_round0_output")
        self.assertEqual(
            candidate,
            ".subckt DUT vp vn out vdd vbias vss\n.ends DUT\n",
        )


if __name__ == "__main__":
    unittest.main()
