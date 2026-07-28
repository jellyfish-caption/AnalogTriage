"""Fresh paired runner for the paper's checker-aligned PhyChip study.

The wrapper reuses the public expanded adapter and transfer implementation but
restricts both arms to the prospectively defined three-task analog population.
Unlike the archived campaign runner, it accepts a newly generated round-0
summary and contains no cohort-specific path or source hash.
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
from experiments import phychip_v1_expanded_transfer as transfer


TASK_IDS = (
    "tier0-current-mirror-l2-v01",
    "tier0-cs-stage-l2-v01",
    "tier0-diff-pair-l2-v01",
)


def configure_scope() -> None:
    selected = {task_id: expanded.TASKS[task_id] for task_id in TASK_IDS}
    expanded.TASKS = selected
    round0.AdapterFacade.TASKS = selected
    transfer.EXPECTED_TASKS = len(TASK_IDS)
    transfer.EXPECTED_UNITS = (
        transfer.EXPECTED_SAMPLES_PER_TASK * transfer.EXPECTED_TASKS
    )
    transfer.CAMPAIGN_ID = (
        "phychip-v1-checker-aligned-paired-transfer-gpt54mini"
    )
    transfer.DEFAULT_SOURCE = Path(
        "runs/checker_aligned_round0/summary.json"
    )
    transfer.DEFAULT_QUALIFICATION = Path(
        "runs/qualification/summary.json"
    )


def main() -> None:
    configure_scope()
    transfer.main()


if __name__ == "__main__":
    main()
