import glob
import json
import math

from sklearn.metrics import roc_auc_score

import config


def load_all_trajectories():
    trajectories = []
    for path in glob.glob(str(config.RESULTS_DIR / "trajectories_*.jsonl")):
        with open(path) as f:
            for line in f:
                trajectories.append(json.loads(line))
    if config.TASK_FILTER:
        trajectories = [t for t in trajectories if t["task_id"] in config.TASK_FILTER]
    return trajectories


def rows_by_step_depth(trajectories):
    by_depth = {}
    for traj in trajectories:
        failed_label = 0 if traj["success"] else 1
        for step in traj["steps"]:
            by_depth.setdefault(step["step"], []).append(
                {
                    "task_id": traj["task_id"],
                    "failed": failed_label,
                    "verbalized_signal": 1 - step["verbalized_confidence"] / 100,
                    "consistency_signal": 1 - step["self_consistency_agreement"],
                }
            )
    return by_depth


def print_per_task_breakdown(by_depth):
    """With only a handful of distinct tasks repeated many times, a pooled
    AUROC could be picking up task identity (some tasks are just harder AND
    happen to get lower confidence) rather than genuine per-trajectory
    calibration. Step 0 has every trajectory, so it's the cleanest depth to
    check this at."""
    step0_rows = by_depth.get(0, [])
    by_task = {}
    for row in step0_rows:
        by_task.setdefault(row["task_id"], []).append(row)

    print(f"\n{'task':>32} {'n':>4} {'success rate':>13} {'avg verbalized signal':>23} {'avg consistency signal':>23}")
    for task_id in sorted(by_task):
        rows = by_task[task_id]
        n = len(rows)
        success_rate = 1 - sum(r["failed"] for r in rows) / n
        avg_v = sum(r["verbalized_signal"] for r in rows) / n
        avg_c = sum(r["consistency_signal"] for r in rows) / n
        print(f"{task_id:>32} {n:>4} {success_rate:>13.2f} {avg_v:>23.3f} {avg_c:>23.3f}")
    print(
        "\nIf lower-success-rate tasks also show systematically higher/lower "
        "avg signal values here, the step-0 AUROC above may be detecting "
        "task identity rather than real per-trajectory calibration - check "
        "this before trusting that number, even once n is large."
    )


def auroc_or_nan(y_true, y_score):
    if len(set(y_true)) < 2:
        return math.nan
    return roc_auc_score(y_true, y_score)


def main():
    trajectories = load_all_trajectories()
    if not trajectories:
        print(f"no trajectory logs found in {config.RESULTS_DIR} - run eval/run_trajectories.py first")
        return

    n_success = sum(1 for t in trajectories if t["success"])
    print(
        f"loaded {len(trajectories)} trajectories "
        f"({n_success} succeeded, {len(trajectories) - n_success} failed)\n"
    )

    models = {t.get("model", "unknown (pre-model-tagging)") for t in trajectories}
    if len(models) > 1:
        print(
            f"*** WARNING: trajectories span {len(models)} different models: "
            f"{', '.join(sorted(models))} ***\n"
            "*** Pooling different models together is a confound just like task "
            "identity was - the numbers below mix them. Use a model-specific "
            "results folder or filter before trusting this table. ***\n"
        )

    by_depth = rows_by_step_depth(trajectories)

    print(f"{'step':>5} {'n':>5} {'verbalized AUROC':>18} {'self-consistency AUROC':>24}")
    depths, verbalized_scores, consistency_scores = [], [], []
    for depth in sorted(by_depth):
        rows = by_depth[depth]
        y_true = [r["failed"] for r in rows]
        v_auc = auroc_or_nan(y_true, [r["verbalized_signal"] for r in rows])
        c_auc = auroc_or_nan(y_true, [r["consistency_signal"] for r in rows])
        depths.append(depth)
        verbalized_scores.append(v_auc)
        consistency_scores.append(c_auc)
        v_str = "n/a" if math.isnan(v_auc) else f"{v_auc:.3f}"
        c_str = "n/a" if math.isnan(c_auc) else f"{c_auc:.3f}"
        print(f"{depth:>5} {len(rows):>5} {v_str:>18} {c_str:>24}")

    print(
        "\nAUROC 0.5 = no better than chance at predicting eventual failure. "
        "1.0 = perfect early warning. Note: later step depths are conditioned on "
        "the trajectory still running at that depth, which already skews toward "
        "harder tasks - compare signals within a depth, not across depths."
    )

    print_per_task_breakdown(by_depth)

    _plot(depths, verbalized_scores, consistency_scores)


def _plot(depths, verbalized_scores, consistency_scores):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(depths, verbalized_scores, marker="o", label="verbalized confidence")
    ax.plot(depths, consistency_scores, marker="o", label="self-consistency agreement")
    ax.axhline(0.5, linestyle="--", color="gray", label="chance")
    ax.set_xlabel("trajectory step")
    ax.set_ylabel("AUROC (predicting eventual failure)")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Early-warning signal quality by trajectory depth")

    out_path = config.RESULTS_DIR / "auroc_by_step.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"saved plot to {out_path}")


if __name__ == "__main__":
    main()
