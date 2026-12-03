"""Time frozen PPO, PQN and greedy search on the final test maps."""

import argparse
import csv
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from random import Random
from statistics import fmean, median
from time import perf_counter
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "final_evaluation" / "test"
MAPS = TEST / "maps" / "original_maps"
OUTPUT = TEST / "results" / "combined_results"
PER_MAP = OUTPUT / "runtime_per_map.csv"
METHODS = ("ppo", "pqn", "greedy")
LABELS = {"ppo": "PPO (120k)", "pqn": "PQN (best)", "greedy": "Greedy search"}
COLORS = {"ppo": "#2171a6", "pqn": "#b24a7c", "greedy": "#806012"}
FIELDS = ("map_id", "method", "stop_condition", "elapsed_seconds")


def episodes_for(method, map_ids):
    # The original PPO evaluator lives in exploration/ and imports modules by bare name.
    # Each method runs in its own process so PPO and PQN resolve their own modules.
    if method == "ppo":
        sys.path.insert(0, str(ROOT / "exploration"))
    sys.path.insert(1 if method == "ppo" else 0, str(ROOT))

    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")

    if method == "ppo":
        from experiments.global_context.strategy import Agent, Env
        from heightmap_env import load_maps
        from ppo_train import play_map_greedily

        records = {record["id"]: record for record in load_maps(MAPS)}
        env = Env([records[map_ids[0]]], fixed_order=True)
        agent = Agent(SimpleNamespace(single_observation_space=env.observation_space))
        checkpoint = ROOT / "ppo_checkpoint" / "best_model.pt"
        agent.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        agent.eval()
        with torch.inference_mode():
            obs, info = env.reset()
            agent.masked_logits(torch.from_numpy(obs[None]), torch.from_numpy(info["action_mask"][None]))
        for map_id in map_ids:
            env = Env([records[map_id]], fixed_order=True)
            yield map_id, partial(play_map_greedily, agent, env, device, collect_metrics=False)
        return

    from env import PQNEnv
    from evaluate_pqn import greedy_actions, load_pqn_maps

    records = {record["id"]: record for record in load_pqn_maps(str(MAPS))}
    env = PQNEnv([records[map_id] for map_id in map_ids])
    if method == "greedy":
        from greedy_search import greedy_episode

        def run_greedy(index, map_id):
            rng = np.random.default_rng(map_id)
            terminated, *_ = greedy_episode(env, index, rng, collect_result=False)
            return terminated

        for index, map_id in enumerate(map_ids):
            yield map_id, partial(run_greedy, index, map_id)
        return

    from pqn import network_for_run

    checkpoint_dir = ROOT / "pqn_checkpoints"
    spaces = SimpleNamespace(single_observation_space=env.observation_space,
                             single_action_space=env.action_space)
    network = network_for_run(str(checkpoint_dir), spaces)
    network.load_state_dict(torch.load(checkpoint_dir / "best_model.pt", map_location=device, weights_only=True))
    network.eval()
    obs, _ = env.reset(options={"map_idx": 0})
    greedy_actions(network, obs[None], device)

    def run_pqn(index):
        observation, _ = env.reset(options={"map_idx": index})
        while True:
            action = int(greedy_actions(network, observation[None], device)[0])
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                return terminated

    for index, map_id in enumerate(map_ids):
        yield map_id, partial(run_pqn, index)


def read_timings():
    with PER_MAP.open(newline="", encoding="utf-8") as file:
        return {(row["method"], int(row["map_id"])): float(row["elapsed_seconds"])
                for row in csv.DictReader(file)}


def time_method(method, map_ids):
    completed = read_timings()
    if all((method, map_id) in completed for map_id in map_ids):
        return
    print(f"Timing {LABELS[method]} on {len(map_ids)} test maps", flush=True)
    with PER_MAP.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for index, (map_id, run) in enumerate(episodes_for(method, map_ids), 1):
            if (method, map_id) in completed:
                continue
            start = perf_counter()
            terminated = run()
            elapsed = perf_counter() - start
            writer.writerow((map_id, method, "solved" if terminated else "edit_limit", f"{elapsed:.9f}"))
            file.flush()
            if index == 1 or index % 5 == 0 or index == len(map_ids):
                print(f"{LABELS[method]} {index}/{len(map_ids)} · map {map_id} · {elapsed:.3f} s", flush=True)


def save_comparison(map_ids):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    timings = read_timings()
    series = {method: [timings[method, map_id] for map_id in map_ids] for method in METHODS}
    means = {method: fmean(values) for method, values in series.items()}
    with (OUTPUT / "runtime_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "map_count", "mean_seconds", "median_seconds", "total_seconds"))
        for method, values in series.items():
            writer.writerow((method, len(values), f"{means[method]:.6f}", f"{median(values):.6f}", f"{sum(values):.6f}"))
            print(f"{LABELS[method]}: {means[method]:.3f} s/map across {len(values)} maps")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    positions = range(len(map_ids))
    for method, linestyle in zip(METHODS, ("-", "--", "-.")):
        ax.plot(positions, series[method], color=COLORS[method], ls=linestyle, lw=1.4,
                marker="o", ms=2.8, label=LABELS[method])
    ticks = list(range(0, len(map_ids), max(1, len(map_ids) // 10)))
    ax.set_xticks(ticks, [map_ids[i] for i in ticks])
    ax.set(title=f"Runtime on the same {len(map_ids)} test maps", xlabel="Test map ID",
           ylabel="Episode runtime (seconds, log scale)", yscale="log")
    ax.grid(axis="y", alpha=0.24, which="both")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.margins(y=0.15)
    fig.savefig(OUTPUT / "runtime_per_map.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    values = [means[method] for method in METHODS]
    # A dot avoids implying that a log-scale bar starts at zero.
    for index, (method, value) in enumerate(zip(METHODS, values)):
        ax.scatter(value, index, color=COLORS[method], s=90, zorder=3)
        ax.annotate(f"{value:.3g} s", (value, index), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(METHODS)), [LABELS[method] for method in METHODS])
    ax.invert_yaxis()
    ax.set(title=f"Mean runtime across {len(map_ids)} test maps",
           xlabel="Mean episode runtime (seconds, log scale)", xscale="log")
    ax.set_xlim(min(values) / 1.7, max(values) * 2.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="x", alpha=0.24, which="both")
    ax.set_axisbelow(True)
    fig.savefig(OUTPUT / "runtime_average.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    left = min(min(values) for values in series.values()) * 0.8
    right = max(max(values) for values in series.values()) * 1.25
    for method, linestyle in zip(METHODS, ("-", "--", "-.")):
        elapsed = sorted(series[method])
        cumulative = [100 * rank / len(elapsed) for rank in range(1, len(elapsed) + 1)]
        ax.step([left, *elapsed, right], [0, *cumulative, 100], where="post",
                color=COLORS[method], ls=linestyle, lw=2, label=LABELS[method])
    ax.set(title=f"Episode runtime distribution across {len(map_ids)} test maps",
           xlabel="Elapsed time (seconds, log scale)", ylabel="Episodes ended by this time (%)",
           xscale="log", xlim=(left, right), ylim=(0, 103), yticks=range(0, 101, 20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(alpha=0.24)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUTPUT / "runtime_distribution.png", dpi=180)
    plt.close(fig)
    plot_runtime_boxplot(series, left, right)


def plot_runtime_boxplot(series, left, right, *, labels=LABELS, annotate=True,
                         filename="runtime_boxplot_annotated.png", middle_legend=None):
    # middle_legend: show the "Middle 50%" legend entry; by default only on the annotated plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cbook import boxplot_stats
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11, 5.5 if annotate else 4.5), layout="constrained")
    rng = Random(0)
    point_rows = {}
    for index, method in enumerate(METHODS, 1):
        elapsed = series[method]
        color = COLORS[method]
        point_rows[method] = [index + rng.uniform(-0.2, 0.2) for _ in elapsed]
        ax.scatter(elapsed, point_rows[method], color=color, alpha=0.38, s=16, linewidths=0, zorder=3)
        ax.boxplot(elapsed, positions=[index], orientation="horizontal", widths=0.51,
                   showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.22},
                   whiskerprops={"color": color, "linewidth": 1.4},
                   capprops={"color": color, "linewidth": 1.4},
                   medianprops={"color": "#20262e", "linewidth": 2.2, "zorder": 4})
        ax.scatter(fmean(elapsed), index, marker="D", s=44, facecolor="white",
                   edgecolor="#20262e", linewidths=1.3, zorder=5)
    ax.set_yticks(range(1, len(METHODS) + 1), [labels[method] for method in METHODS])
    ax.set(title=f"Episode runtime on {len(series[METHODS[0]])} test maps per method",
           xlabel="Episode runtime (seconds, log scale)", xscale="log", xlim=(left, right),
           ylim=(3.75 if annotate else 3.5, 0.35))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="x", alpha=0.24)
    ax.set_axisbelow(True)

    legend = [
        Line2D([], [], marker="o", linestyle="none", color="#65768a", alpha=0.65, label="One map"),
        Line2D([], [], marker="D", linestyle="none", markerfacecolor="white",
               markeredgecolor="#20262e", label="Mean"),
        Line2D([], [], color="#20262e", linewidth=2.2, label="Median"),
    ]
    if annotate:
        stats = boxplot_stats(series["greedy"], whis=1.5)[0]
        row = METHODS.index("greedy") + 1
        annotations = [
            ("Q1", stats["q1"], row - 0.255, (-27, 19), "right"),
            ("Median (Q2)", stats["med"], row - 0.255, (8, 19), "left"),
            ("Q3", stats["q3"], row - 0.255, (0, 19), "center"),
            ("Lower whisker", stats["whislo"], row, (-14, -31), "right"),
            ("Upper whisker", stats["whishi"], row, (-17, -43), "right"),
            ("Mean", stats["mean"], row, (13, -31), "left"),
        ]
        slowest = max(series["greedy"])
        if slowest > stats["whishi"]:
            point_row = point_rows["greedy"][series["greedy"].index(slowest)]
            annotations.append(("Slowest outlier", slowest, point_row, (-12, 27), "right"))
        for label, value, y, offset, alignment in annotations:
            ax.annotate(f"{label}\n{value:.3g} s", xy=(value, y), xytext=offset,
                        textcoords="offset points", ha=alignment, va="center", fontsize=9,
                        arrowprops={"arrowstyle": "-", "color": "#59616b", "linewidth": 0.9})
    if annotate if middle_legend is None else middle_legend:
        legend.append(Patch(facecolor="#aebac7", alpha=0.5, label="Middle 50%"))
    ax.legend(handles=legend, frameon=False, ncol=len(legend), loc="upper right")
    fig.savefig(OUTPUT / filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed rows from the same benchmark.")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    map_ids = json.loads((TEST / "eval_maps.json").read_text(encoding="utf-8"))["eval_map_ids"]
    if not map_ids or len(map_ids) != len(set(map_ids)):
        parser.error("The test manifest must contain a nonempty list of unique map IDs.")
    if args.worker:
        time_method(args.worker, map_ids)
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not PER_MAP.is_file():
        with PER_MAP.open("x", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(FIELDS)
    elif not args.resume:
        parser.error(f"{PER_MAP} already exists. Pass --resume to continue that benchmark.")
    for method in METHODS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", method], cwd=ROOT, check=True)
    save_comparison(map_ids)
    print(f"Saved timing CSVs and plots under {OUTPUT}")


if __name__ == "__main__":
    main()
