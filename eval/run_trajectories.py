import json
from datetime import datetime

import config
from agent.bugfix_agent import run_trajectory
from providers import get_provider
from providers.utils import DailyQuotaExhausted


def load_tasks():
    with open(config.TASKS_PATH) as f:
        tasks = json.load(f)
    if config.TASK_FILTER:
        tasks = [t for t in tasks if t["id"] in config.TASK_FILTER]
    return tasks[: config.TASK_LIMIT] if config.TASK_LIMIT else tasks


def main():
    tasks = load_tasks()
    generate = get_provider()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out_path = config.RESULTS_DIR / f"trajectories_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    with open(out_path, "w") as f:
        for i, task in enumerate(tasks, 1):
            print(f"[{i}/{len(tasks)}] running {task['id']}...")
            try:
                trajectory = run_trajectory(task, generate)
            except DailyQuotaExhausted:
                print(f"\ndaily quota exhausted on {task['id']} - stopping here, try again "
                      f"tomorrow (or switch PROVIDER in .env to the other one for now)")
                break
            f.write(json.dumps(trajectory) + "\n")
            f.flush()
            status = "PASS" if trajectory["success"] else "FAIL"
            print(f"  -> {status} in {trajectory['n_steps']} step(s)")

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
