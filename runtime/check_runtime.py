"""Check repeated task construction and the server API without starting Minecraft."""

import copy
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minedojo import tasks
from minedojo_code.run.tasks import TRAIN_TASKS, TEST_TASKS
from minedojo_code.server import env_server


def check_runtime():
    ids = [t["task_id"] for t in TRAIN_TASKS + TEST_TASKS]
    assert len(set(ids)) == 60
    # Replace only the simulator constructor. Exercise the actual task-spec builder.
    with patch.object(tasks, "_meta_task_make", return_value=MagicMock()) as make:
        for task_id in ids:
            assert task_id in env_server.ALL_PROGRAMMATIC_TASK_IDS, task_id
            before = copy.deepcopy(tasks.ALL_TASKS_SPECS[task_id])
            for _ in range(2):
                tasks._specific_task_make(
                    task_id, seed=7, use_lidar=True, fast_reset=True
                )
                assert make.call_args.kwargs["use_lidar"]
                assert (
                    tasks.ALL_TASKS_SPECS[task_id] == before
                ), f"Task registry mutated for {task_id}. Apply the runtime patch."
    print(f"Checked {len(ids)} task IDs twice. No Minecraft process was launched.")


if __name__ == "__main__":
    check_runtime()
