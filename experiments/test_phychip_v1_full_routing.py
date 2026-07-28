from __future__ import annotations

import os
import unittest

from experiments import phychip_v1_expanded_adapter as adapter
from experiments import phychip_v1_full_routing as routing


class FullRoutingPrimitiveTests(unittest.TestCase):
    def test_scope_references_all_have_mos_knobs(self) -> None:
        task_ids = (
            "tier0-current-mirror-l2-v01",
            "tier0-cs-stage-l2-v01",
            "tier0-diff-pair-l2-v01",
        )
        for task_id in task_ids:
            contract = adapter.TASKS[task_id]
            knobs = routing.candidate_knobs(contract.reference_dut)
            self.assertTrue(any(item.kind == "W" for item in knobs), task_id)
            self.assertTrue(routing.parse_mos(contract.reference_dut), task_id)

    def test_materialization_changes_only_registered_spans(self) -> None:
        candidate = adapter.TASKS["tier0-cs-stage-l2-v01"].reference_dut
        knobs = routing.candidate_knobs(candidate)
        vector = [0.0 for _ in knobs]
        materialized = routing.materialize(candidate, knobs, vector)
        self.assertIn("Rd vdd vout 1.0000000000e+00", materialized)
        self.assertIn("W=1.0000000000e+00", materialized)
        self.assertIn("L=1u", materialized)

    def test_op_harness_strips_functional_analyses(self) -> None:
        harness = adapter.TASKS["tier1-level-shift-l2-v01"].harness
        output = routing.op_harness(harness)
        self.assertNotIn(".tran", output.lower())
        self.assertNotIn(".measure", output.lower())
        self.assertIn("\nop\n", output.lower())
        self.assertIn("Xdut vin_lv vout_hv vddl vddh 0 DUT", output)

    def test_tier0_pass_short_circuits_without_solver(self) -> None:
        task_id = "tier0-current-mirror-l2-v01"
        candidate = adapter.TASKS[task_id].reference_dut
        decision = routing.classify_failure(
            task_id=task_id,
            row={},
            candidate=candidate,
            tier0_result={"verdict": "PASS"},
            ngspice="not-needed",
        )
        self.assertEqual(decision.label, "already_correct")
        self.assertIsNone(decision.solver)

    def test_tier0_error_is_not_structural_failure(self) -> None:
        task_id = "tier0-current-mirror-l2-v01"
        decision = routing.classify_failure(
            task_id=task_id,
            row={},
            candidate=adapter.TASKS[task_id].reference_dut,
            tier0_result={"verdict": "ERROR"},
            ngspice="not-needed",
        )
        self.assertEqual(decision.label, "oracle_crash")


@unittest.skipUnless(os.environ.get("PHYCHIP_NGSPICE"), "live ngspice not configured")
class FullRoutingLiveTests(unittest.TestCase):
    def test_all_scope_references_have_zero_region_penalty(self) -> None:
        ngspice = os.environ["PHYCHIP_NGSPICE"]
        task_ids = (
            "tier0-current-mirror-l2-v01",
            "tier0-cs-stage-l2-v01",
            "tier0-diff-pair-l2-v01",
        )
        for task_id in task_ids:
            contract = adapter.TASKS[task_id]
            voltages, run = routing.run_op(
                contract, contract.reference_dut, ngspice, 20
            )
            self.assertEqual(run["status"], "ok", (task_id, run))
            penalty, regions = routing.region_details(
                contract.reference_dut, contract, voltages
            )
            self.assertEqual(penalty, 0.0, (task_id, regions))
            self.assertTrue(regions, task_id)
            self.assertTrue(
                all(item.get("region") == "sat" for item in regions),
                (task_id, regions),
            )


if __name__ == "__main__":
    unittest.main()
