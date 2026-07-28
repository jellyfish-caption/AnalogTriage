from __future__ import annotations

import unittest

from experiments.phychip_v1_transfer import (
    materialize_parameters,
    metric_loss,
    numeric_parameters,
    parse_measurements,
    parse_spice_number,
)


class TransferUnitTests(unittest.TestCase):
    def test_spice_number_suffixes(self) -> None:
        self.assertAlmostEqual(parse_spice_number("1.6k"), 1600.0)
        self.assertAlmostEqual(parse_spice_number("2n"), 2e-9)
        self.assertAlmostEqual(parse_spice_number("1meg"), 1e6)
        self.assertAlmostEqual(parse_spice_number("-1m"), -1e-3)

    def test_parameter_round_trip_and_sign(self) -> None:
        candidate = (
            ".subckt DUT vin vout vdd vss\n"
            "R1 vdd vout 5k\n"
            "C1 vout vss 10p\n"
            "E1 vout vss vin vss -1e5\n"
            "M1 vout vin vss vss NMOSMOD W=50u L=1u\n"
            ".ends DUT\n"
        )
        parameters = numeric_parameters(candidate)
        self.assertEqual([p.kind for p in parameters], ["R", "C", "E", "W", "L"])
        logs = [__import__("math").log10(abs(p.base)) for p in parameters]
        rebuilt = materialize_parameters(candidate, parameters, logs)
        reparsed = numeric_parameters(rebuilt)
        self.assertEqual(len(reparsed), len(parameters))
        self.assertLess(reparsed[2].base, 0.0)
        for old, new in zip(parameters, reparsed):
            self.assertAlmostEqual(old.base, new.base, places=12)

    def test_measurement_parser(self) -> None:
        values = parse_measurements("gain_dc_db = 2.0e1\nv_final = -1.0000\n")
        self.assertEqual(values, {"gain_dc_db": 20.0, "v_final": -1.0})

    def test_reference_like_metrics_have_zero_loss(self) -> None:
        fixtures = {
            "tier0-current-mirror-l2-v01": {
                "iout_p9": 100e-6,
                "rout": 1e6,
                "match_err": 0.0,
                "comp_err": 0.0,
            },
            "tier0-cs-stage-l2-v01": {
                "gdb_1k": 20.0,
                "gdb_2meg": 18.0,
                "ivdd_dc": -0.0005,
                "vout_init": 2.0,
                "vout_at450": 1.9,
                "vout_final": 1.9,
            },
            "tier0-inv-amp-l2-v01": {
                "gain_1k_lin": 10.0,
                "gain_dc_db": 20.0,
                "gain_100k_db": 18.0,
                "v_final": -1.0,
                "v_max_settle": -1.0,
                "v_min_settle": -1.0,
            },
            "tier0-noninv-amp-l2-v01": {
                "gain_dc_db": 20.0,
                "gain_1meg_db": 18.0,
                "v_at_1us": 1.0,
                "v_final": 1.0,
            },
        }
        for task_id, metrics in fixtures.items():
            loss, _ = metric_loss(task_id, metrics)
            self.assertEqual(loss, 0.0, task_id)

        corners = {}
        for index in range(1, 10):
            corners.update(
                {
                    f"dcgain_c{index}": 6.02,
                    f"fcgain_c{index}": 3.01,
                    f"sbgain_c{index}": -35.0,
                    f"phfc_c{index}": -90.0,
                }
            )
        loss, _ = metric_loss("tier1-sallen-key-l3-v01", corners)
        self.assertEqual(loss, 0.0)

    def test_sallen_key_allows_one_bad_corner(self) -> None:
        corners = {}
        for index in range(1, 10):
            corners.update(
                {
                    f"dcgain_c{index}": 6.02,
                    f"fcgain_c{index}": 3.01,
                    f"sbgain_c{index}": -35.0,
                    f"phfc_c{index}": -90.0,
                }
            )
        corners["dcgain_c9"] = -20.0
        loss, _ = metric_loss("tier1-sallen-key-l3-v01", corners)
        self.assertEqual(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
