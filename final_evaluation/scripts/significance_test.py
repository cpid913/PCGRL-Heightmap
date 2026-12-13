"""Paired one-sided significance tests on the 25 common maps (maps whose main quest is reachable in every agent's
output). Reads the per-map CSVs that terrain_preservation.py --common-main and time_duration.py write.

Terrain preservation, PPO vs PQN:

1. Mean absolute difference: PQN changes the terrain less than PPO (PQN < PPO, equivalently PPO > PQN).
2. Variance ratio: PPO stays closer to 1 than PQN. Each map's ratio r is turned into a distance from 1, |log r|
   (so 0.5x and 2x count as equally far), and the test asks whether PPO's distance is smaller.

Runtime (CPU timings, runtime_per_map.csv), each RL agent vs greedy search:

3. PPO runs faster than greedy search (PPO < greedy).
4. PQN runs faster than greedy search (PQN < greedy).

Each hypothesis gets a Wilcoxon signed-rank test (main result: no normality assumption, suits n = 25) and a paired
t-test for reference. Runtimes are heavily skewed, so their t-test is run on log seconds (a test of the ratio of
runtimes); the Wilcoxon test uses the seconds themselves.

The Wilcoxon p-values are corrected with Holm-Bonferroni within each family (terrain: tests 1-2, runtime: tests 3-4),
since the families answer separate questions, and compared with alpha (0.05 by default).

    python final_evaluation/scripts/significance_test.py                      # test maps
    python final_evaluation/scripts/significance_test.py --split validation   # terrain only: no validation runtimes
    python final_evaluation/scripts/significance_test.py --alpha 0.01
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats


EVALUATION_DIR = Path(__file__).resolve().parents[1]
# runtime_per_map.csv method name -> label used in the terrain CSVs
RUNTIME_METHODS = {"ppo": "PPO", "pqn": "PQN", "greedy": "Greedy search"}


def read_terrain(path):
    """Return {map_id: {agent: value}} from a terrain CSV (columns map_id, PPO, PQN, ...)."""
    with open(path, newline="") as f:
        return {row["map_id"]: {k: float(v) for k, v in row.items() if k != "map_id"} for row in csv.DictReader(f)}


def read_runtime(path):
    """Return {map_id: {label: seconds}} from runtime_per_map.csv (long format: one row per map and method)."""
    by_map = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_map.setdefault(row["map_id"], {})[RUNTIME_METHODS[row["method"]]] = float(row["elapsed_seconds"])
    return by_map


def paired_test(title, map_ids, values, a_name, b_name, alternative, transform=None, t_transform=None, unit=""):
    """Print a one-sided paired comparison of agent a vs agent b and return the Wilcoxon p-value.

    alternative is "greater" (H1: a > b) or "less" (H1: a < b), applied to transform(values).
    t_transform, if given, is applied before the reference t-test only.
    """
    a = np.array([values[m][a_name] for m in map_ids])
    b = np.array([values[m][b_name] for m in map_ids])
    if transform is not None:
        a, b = transform(a), transform(b)
    diff = a - b

    print(f"{title}  (n = {len(a)} maps)")
    for name, x in ((a_name, a), (b_name, b)):
        print(f"  {name:<14} mean {x.mean():.4f}{unit}  median {np.median(x):.4f}{unit}")
    print(f"  {a_name} lower on {(diff < 0).sum()} maps, higher on {(diff > 0).sum()}, ties {(diff == 0).sum()}")

    w = stats.wilcoxon(a, b, alternative=alternative)
    ta, tb = (t_transform(a), t_transform(b)) if t_transform is not None else (a, b)
    t = stats.ttest_rel(ta, tb, alternative=alternative)
    t_note = " (on log values)" if t_transform is not None else ""
    print(f"  Wilcoxon signed-rank: W = {w.statistic:.1f}, p = {fmt_p(w.pvalue)}")
    print(f"  paired t-test{t_note}: t = {t.statistic:.3f}, df = {t.df}, p = {fmt_p(t.pvalue)}\n")
    return w.pvalue


def fmt_p(p):
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p_values = np.asarray(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p_values)):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted


def report_family(name, tests, alpha):
    adjusted = holm([p for _, p in tests])
    print(f"{name}: Holm-Bonferroni correction over {len(tests)} tests, alpha = {alpha}")
    for (label, p), p_adj in zip(tests, adjusted):
        verdict = "significant" if p_adj < alpha else "not significant"
        print(f"  {label:<30} raw p = {fmt_p(p)}  adjusted p = {fmt_p(p_adj)}  -> {verdict}")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    results_dir = EVALUATION_DIR / args.split / "results" / "combined_results"
    mad = read_terrain(results_dir / "terrain_mean_abs_diff_common_main.csv")
    vr = read_terrain(results_dir / "terrain_variance_ratio_common_main.csv")
    common_maps = list(mad)  # the 25 common maps, in CSV order
    if set(vr) != set(common_maps):
        raise SystemExit("The MAD and variance-ratio CSVs list different maps")

    print("=== Terrain preservation: PPO vs PQN ===\n")
    terrain_tests = [
        ("1. MAD (PQN < PPO)", paired_test(
            "1. Mean absolute difference, H1: PQN < PPO", common_maps, mad, "PPO", "PQN", "greater")),
        ("2. Variance ratio (PPO closer)", paired_test(
            "2. Variance ratio distance from 1 (|log r|), H1: PPO closer than PQN", common_maps, vr, "PPO", "PQN",
            "less", transform=lambda x: np.abs(np.log(x)))),
    ]
    report_family("Terrain", terrain_tests, args.alpha)

    runtime_path = results_dir / "runtime_per_map.csv"
    if not runtime_path.exists():
        print(f"No runtime results at {runtime_path}: runtime tests skipped")
        return
    runtime = read_runtime(runtime_path)
    missing = [m for m in common_maps if m not in runtime or len(runtime[m]) != len(RUNTIME_METHODS)]
    if missing:
        raise SystemExit(f"Runtime missing for common maps: {', '.join(missing)}")

    print("=== Runtime (CPU): RL agents vs greedy search ===\n")
    runtime_tests = [
        (f"{i}. {agent} < greedy", paired_test(
            f"{i}. Runtime, H1: {agent} faster than greedy search", common_maps, runtime, agent, "Greedy search",
            "less", t_transform=np.log, unit=" s"))
        for i, agent in ((3, "PPO"), (4, "PQN"))
    ]
    report_family("Runtime", runtime_tests, args.alpha)


if __name__ == "__main__":
    main()
