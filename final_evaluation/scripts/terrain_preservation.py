"""Terrain preservation of each agent's output maps, compared with the initial map. Two metrics per map:

- Variance ratio = variance of the edited heightmap / variance of the initial heightmap (population variance over
  all 256 cells). 1.0 means the terrain's spread of heights is unchanged; < 1 means the agent flattened the map,
  > 1 means it made it rougher.
- Mean absolute difference (MAD) = mean over all 256 cells of |edited height - initial height|: the average height
  change per cell, with unedited cells counting as 0. 0 means the map is unchanged.

The initial heightmap comes from <split>/maps/original_maps. For each metric, writes a box plot of all agents side
by side and a per-map CSV to <split>/results/combined_results/.

    python final_evaluation/scripts/terrain_preservation.py                 # test maps (default)
    python final_evaluation/scripts/terrain_preservation.py --split validation
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EVALUATION_DIR = Path(__file__).resolve().parents[1]
# (folder under <split>/maps, label, color): fixed order so each agent keeps its color across plots
AGENTS = (
    ("ppo_output_maps", "PPO", "#257de0"),
    ("pqn_output_maps", "PQN", "#f47230"),
    ("brute_force_output_maps", "Brute force", "#00b894"),
)


def variance_ratio(edited, initial, map_id):
    base = initial.var()
    if base == 0:
        raise ValueError(f"Original map {map_id} is flat (variance 0), so its variance ratio is undefined")
    return edited.var() / base


def mean_abs_diff(edited, initial, map_id):
    return np.abs(edited - initial).mean()


# (file name, metric function, y label, title, value meaning "unchanged")
METRICS = (
    ("terrain_variance_ratio", variance_ratio, "Variance ratio (edited / initial)", "Terrain variance ratio", 1.0),
    ("terrain_mean_abs_diff", mean_abs_diff, "Mean absolute height difference per cell",
     "Mean absolute difference from the initial map", 0.0),
)


def read_heightmaps(folder):
    """{map id: heightmap array} for every <id>.json in folder."""
    maps = {}
    for path in folder.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        maps[data["id"]] = np.array(data["heightmap"], dtype=float)
    if not maps:
        raise ValueError(f"No maps found in {folder}")
    return maps


def metric_values(metric, initial, edited, folder):
    """{map id: metric value} for the maps in edited; every one must have an initial map."""
    missing = sorted(set(edited) - set(initial))
    if missing:
        raise ValueError(f"{folder} has maps with no original map: {missing}")
    return {map_id: float(metric(heightmap, initial[map_id], map_id)) for map_id, heightmap in edited.items()}


def plot_box(path, results, ylabel, title, unchanged):
    """One box per agent on a shared y axis. Whiskers reach the min and max, so no map is hidden
    (there are no outlier dots). A dashed line marks the value of an unchanged map."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    data = [list(values.values()) for _, _, values in results]
    boxes = ax.boxplot(data, widths=0.5, patch_artist=True, whis=(0, 100), showfliers=False,
                       medianprops={"color": "#1a1a1a", "linewidth": 2})
    for (_, color, _), box in zip(results, boxes["boxes"]):
        box.set(facecolor=color, alpha=0.35, edgecolor=color, linewidth=1.5)
    for whisker in boxes["whiskers"] + boxes["caps"]:
        whisker.set(color="#666666", linewidth=1)
    ax.axhline(unchanged, color="#9c9c9c", linestyle="--", linewidth=1, zorder=0)
    ax.set_xlim(0.3, len(results) + 0.5)
    ax.text(0.33, unchanged, "unchanged", va="bottom", ha="left", fontsize=8, color="#666666")
    ax.set_xticks(range(1, len(results) + 1), [f"{label}\n(n={len(v)})" for label, _, v in results])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_csv(path, results):
    """One row per map, one column per agent."""
    map_ids = sorted({map_id for _, _, values in results for map_id in values})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["map_id"] + [label for label, _, _ in results])
        for map_id in map_ids:
            writer.writerow([map_id] + [f"{v[map_id]:.4f}" if map_id in v else "" for _, _, v in results])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()

    maps_dir = EVALUATION_DIR / args.split / "maps"
    initial = read_heightmaps(maps_dir / "original_maps")

    agents = []  # (label, color, {map id: edited heightmap})
    for folder_name, label, color in AGENTS:
        folder = maps_dir / folder_name
        if not folder.is_dir() or not any(folder.glob("*.json")):
            print(f"Skipping {label}: no maps in {folder}")
            continue
        agents.append((label, color, folder, read_heightmaps(folder)))
    if not agents:
        raise ValueError(f"No agent output maps found in {maps_dir}")

    out_dir = EVALUATION_DIR / args.split / "results" / "combined_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, metric, ylabel, title, unchanged in METRICS:
        print(f"\n{title}:")
        results = []
        for label, color, folder, edited in agents:
            values = metric_values(metric, initial, edited, folder)
            results.append((label, color, values))
            v = np.array(list(values.values()))
            print(f"  {label}: {len(v)} maps, median={np.median(v):.3f}, mean={v.mean():.3f}, "
                  f"min={v.min():.3f}, max={v.max():.3f}")
        plot_path = out_dir / f"{name}.png"
        csv_path = out_dir / f"{name}.csv"
        plot_box(plot_path, results, ylabel, f"{title} on {args.split} maps", unchanged)
        write_csv(csv_path, results)
        print(f"  Saved {plot_path}")
        print(f"  Saved {csv_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
