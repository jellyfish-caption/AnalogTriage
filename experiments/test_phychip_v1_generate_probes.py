from __future__ import annotations

import unittest

from experiments.phychip_v1_generate_probes import contract_violations, extract_code


class GenerateProbesTests(unittest.TestCase):
    def test_extract_and_accept_minimal_contract(self) -> None:
        task_id = "tier0-current-mirror-l2-v01"
        response = '''```python
import re
from experiments import phychip_v1_probe_toolbox as T
def probe(candidate_path):
    raw = T.measure("tier0-current-mirror-l2-v01", candidate_path)
    return {"verdict": "FAIL", "report": raw["status"], "margins": {}}
```'''
        code = extract_code(response)
        self.assertIsNotNone(code)
        self.assertEqual(contract_violations(code or "", task_id), [])

    def test_rejects_file_and_wrong_task_access(self) -> None:
        code = '''
from experiments import phychip_v1_probe_toolbox as T
def probe(candidate_path):
    text = open(candidate_path).read()
    return T.measure("tier0-cs-stage-l2-v01", candidate_path)
'''
        violations = contract_violations(code, "tier0-current-mirror-l2-v01")
        self.assertIn("forbidden call: open", violations)
        self.assertIn("probe does not call the frozen task ID", violations)

    def test_accepts_exact_task_constant(self) -> None:
        task_id = "tier0-current-mirror-l2-v01"
        code = '''
from experiments import phychip_v1_probe_toolbox as T
TASK_ID = "tier0-current-mirror-l2-v01"
def probe(candidate_path):
    raw = T.measure(TASK_ID, candidate_path)
    return {"verdict": "ERROR", "report": raw["status"], "margins": {}}
'''
        self.assertEqual(contract_violations(code, task_id), [])


if __name__ == "__main__":
    unittest.main()
