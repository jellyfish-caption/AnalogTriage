"""Regression tests for the frozen generated-probe routing contract."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from experiments import exp10_route


class _ErrorProbe:
    @staticmethod
    def probe(_netlist_path: str) -> dict:
        return {
            "verdict": "ERROR",
            "report": "Measurement could not be completed: missing output node",
            "margins": {},
        }


class _MalformedProbe:
    @staticmethod
    def probe(_netlist_path: str) -> dict:
        return {"verdict": "", "report": "missing verdict", "margins": {}}


class GeneratedProbeContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.path = exp10_route._TASK_TO_GENERATED_PROBE[21][1]

    def test_measurement_error_defers_even_in_strict_mode(self) -> None:
        with (
            mock.patch.dict(
                os.environ, {"EXP10_REQUIRE_FROZEN_PROBES": "1"}, clear=False
            ),
            mock.patch.dict(
                exp10_route._GEN_PROBE_CACHE,
                {self.path: _ErrorProbe},
                clear=False,
            ),
        ):
            self.assertIsNone(
                exp10_route._family_probe_report("unused.sp", task_id=21)
            )

    def test_empty_verdict_still_fails_closed_in_strict_mode(self) -> None:
        with (
            mock.patch.dict(
                os.environ, {"EXP10_REQUIRE_FROZEN_PROBES": "1"}, clear=False
            ),
            mock.patch.dict(
                exp10_route._GEN_PROBE_CACHE,
                {self.path: _MalformedProbe},
                clear=False,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "empty verdict"):
                exp10_route._family_probe_report("unused.sp", task_id=21)


if __name__ == "__main__":
    unittest.main()
