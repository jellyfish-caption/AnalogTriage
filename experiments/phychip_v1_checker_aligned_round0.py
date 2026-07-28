"""Fresh round-0 generator for the paper's three-task PhyChip population.

This wrapper selects the registered strict transistor-level task scope from the
public expanded adapter. It does not bind a historical cohort or inspect any
candidate outcome before selection.
"""
from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = PROJECT_ROOT / "experiments"
for path in (EXPERIMENTS, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments import phychip_v1_expanded_adapter as expanded
from experiments import phychip_v1_expanded_round0 as round0


TASK_IDS = (
    "tier0-current-mirror-l2-v01",
    "tier0-cs-stage-l2-v01",
    "tier0-diff-pair-l2-v01",
)


def configure_scope() -> None:
    selected = {task_id: expanded.TASKS[task_id] for task_id in TASK_IDS}
    expanded.TASKS = selected
    round0.AdapterFacade.TASKS = selected
    round0.DEFAULT_QUALIFICATION = Path("runs/qualification/summary.json")
    round0.DEFAULT_OUTPUT_ROOT = Path("runs/checker_aligned_round0")


def main() -> None:
    configure_scope()
    round0.main()


if __name__ == "__main__":
    main()
