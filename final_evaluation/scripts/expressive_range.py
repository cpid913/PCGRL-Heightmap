"""Compare the player routes and reachable terrain in saved evaluation maps."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    ("ppo", "PPO", "ppo_output_maps", "#2171a6"),
    ("pqn", "PQN", "pqn_output_maps", "#b24a7c"),
    ("greedy", "Greedy search", "brute_force_output_maps", "#806012"),
)
PAIR_FIELDS = ("id", "seed", "spawn", "main_quest", "side_quests", "requested_reachable")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def terrain_metrics(grid):
    heights = np.asarray(grid)
    horizontal_steps = np.abs(np.diff(heights, axis=1))
    vertical_steps = np.abs(np.diff(heights, axis=0))
    mean_step = (horizontal_steps.sum() + vertical_steps.sum()) / (horizontal_steps.size + vertical_steps.size)
    return float(heights.var()), float(mean_step)


def collect_metrics(maps_dir, map_ids):
    sys.path.insert(0, str(ROOT))
    from path_finding import Astar, floodfill, floodfill_stop

    rows = []
    for map_id in map_ids:
        original = read_json(maps_dir / "original_maps" / f"{map_id}.json")
        if original["id"] != map_id:
            raise ValueError(f"Original map ID does not match filename for map {map_id}")
        start = tuple(original["spawn"])
        goal = tuple(original["main_quest"])
        sides = [tuple(quest) for quest in original["side_quests"]]
        target = original["requested_reachable"]
        source_grid = original["heightmap"]
        tiles = len(source_grid) * len(source_grid[0])
        original_area = 100 * len(floodfill(source_grid, start)) / tiles
        original_variance, original_neighbor_step = terrain_metrics(source_grid)

        for method, _, folder, _ in MODELS:
            export_path = maps_dir / folder / f"{map_id}.json"
            edited = read_json(export_path)
            if any(edited[key] != original[key] for key in PAIR_FIELDS):
                raise ValueError(f"{export_path} does not have the original map's quest setup")
            if edited.get("original_heightmap", source_grid) != source_grid:
                raise ValueError(f"{export_path} was generated from different source terrain")
            grid = edited["heightmap"]
            if len(grid) != len(source_grid) or any(len(row) != len(source_grid[0]) for row in grid):
                raise ValueError(f"{export_path} has different terrain dimensions from its source")

            path, _ = Astar(grid, start, goal)
            within_route = floodfill_stop(grid, start, goal)
            main_reachable = path is not None
            side_count = sum(quest in within_route for quest in sides)
            if main_reachable != (goal in within_route):
                raise ValueError(f"Shortest path and flood fill disagree for {export_path}")
            if main_reachable != edited["main_reachable"] or side_count != edited["reachable_side_count"]:
                raise ValueError(f"Recomputed quest reachability differs from {export_path}")
            variance, neighbor_step = terrain_metrics(grid)

            rows.append({
                "map_id": map_id,
                "method": method,
                "main_reachable": main_reachable,
                "main_route_steps": None if path is None else len(path) - 1,
                "area_within_main_route_pct": 100 * len(within_route) / tiles if main_reachable else None,
                "side_target": target,
                "side_reached": side_count,
                "side_target_met": side_count == target,
                "original_reachable_area_pct": original_area,
                "edited_reachable_area_pct": 100 * len(floodfill(grid, start)) / tiles,
                "original_height_variance": original_variance,
                "original_mean_neighbor_step": original_neighbor_step,
                "edited_height_variance": variance,
                "edited_mean_neighbor_step": neighbor_step,
            })
    return rows


def plot_expressive_range(rows, map_count, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    max_steps = max((row["main_route_steps"] for row in rows if row["main_reachable"]), default=0)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"Expressive range on {map_count} matched maps per method", fontsize=16, fontweight="bold")
    for ax, (method, label, _, color) in zip(axes, MODELS):
        reachable = [row for row in rows if row["method"] == method and row["main_reachable"]]
        for met_target in (True, False):
            points = [row for row in reachable if row["side_target_met"] == met_target]
            ax.scatter([row["main_route_steps"] for row in points],
                       [row["area_within_main_route_pct"] for row in points],
                       s=36, facecolors=color if met_target else "none", edgecolors=color, alpha=0.75)
        ax.set_title(f"{label}\n{map_count - len(reachable)}/{map_count} main quests unreachable", loc="left")
        ax.set(xlim=(0, max_steps + 2), ylim=(0, 103))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    fig.supxlabel("Shortest route from spawn to main quest (player moves)")
    fig.supylabel("Map tiles reachable within that many moves (%)")
    axes[-1].legend(handles=(
        Line2D([], [], marker="o", color="#525e68", ls="none", label="Exact side-quest target met"),
        Line2D([], [], marker="o", color="#525e68", markerfacecolor="none", ls="none", label="Side-quest target missed"),
    ), frameon=False, loc="lower right")
    fig.savefig(output / "expressive_range.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.4), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Reachable terrain before and after editing", fontsize=16, fontweight="bold")
    for ax, (method, label, _, color) in zip(axes, MODELS):
        points = [row for row in rows if row["method"] == method]
        ax.plot([0, 100], [0, 100], ls="--", color="#737b83", lw=1, label="No change")
        ax.scatter([row["original_reachable_area_pct"] for row in points],
                   [row["edited_reachable_area_pct"] for row in points], color=color, s=26, alpha=0.6)
        ax.set_title(label, loc="left")
        ax.set(xlim=(0, 100), ylim=(0, 100), xticks=range(0, 101, 25), yticks=range(0, 101, 25))
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    axes[-1].legend(frameon=False, loc="lower right")
    fig.supxlabel("Map tiles reachable from spawn before editing (%)")
    fig.supylabel("Map tiles reachable from spawn after editing (%)")
    fig.savefig(output / "reachable_area_before_after.png", dpi=180)
    plt.close(fig)


def plot_terrain_variety(rows, output):
    original = {row["map_id"]: (row["original_height_variance"], row["original_mean_neighbor_step"]) for row in rows}
    groups = [("Original maps", list(original.values()))]
    groups.extend((label, [(row["edited_height_variance"], row["edited_mean_neighbor_step"])
                           for row in rows if row["method"] == method]) for method, label, _, _ in MODELS)
    plot_height_variance(groups, (2, 2), (10, 7),
                         f"Terrain variety across {len(original)} matched maps per panel",
                         "Mean absolute height difference between neighboring tiles (blocks)",
                         output / "terrain_variety.png")


def plot_terrain_and_route_length(rows, map_count, output):
    reachable = {
        method: {row["map_id"]: (row["edited_height_variance"], row["main_route_steps"])
                 for row in rows if row["method"] == method and row["main_reachable"]}
        for method, _, _, _ in MODELS
    }
    groups = [(f"{label}\n{map_count - len(reachable[method])}/{map_count} main quests unreachable",
               list(reachable[method].values())) for method, label, _, _ in MODELS]
    plot_height_variance(groups, (1, len(MODELS)), (12, 4.5),
                         "Expressive range of terrain and main-quest routes",
                         "Shortest main-quest route (player moves)",
                         output / "height_variance_vs_route_length.png")

    shared_ids = sorted(set.intersection(*(set(points) for points in reachable.values())))
    shared_groups = [(label, [reachable[method][map_id] for map_id in shared_ids])
                     for method, label, _, _ in MODELS]
    plot_height_variance(shared_groups, (1, len(MODELS)), (12, 4.5),
                         f"Main quest reachable by all three methods on {len(shared_ids)} of {map_count} maps",
                         "Shortest main-quest route (player moves)",
                         output / "height_variance_vs_route_length_matched.png")


def plot_height_variance(groups, layout, size, title, y_label, output_path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    all_points = np.array([point for _, points in groups for point in points])
    extent = (0, 1, 0, 1)
    if len(all_points):
        x_min, y_min = all_points.min(axis=0)
        x_max, y_max = all_points.max(axis=0)
        x_pad = max(0.1, 0.06 * (x_max - x_min))
        y_pad = max(0.04, 0.06 * (y_max - y_min))
        extent = (max(0, x_min - x_pad), x_max + x_pad, max(0, y_min - y_pad), y_max + y_pad)

    fig, axes = plt.subplots(*layout, figsize=size, sharex=True, sharey=True, layout="constrained")
    fig.suptitle(title, fontsize=16, fontweight="bold")
    bins = []
    for ax, (label, points) in zip(axes.flat, groups):
        if points:
            x, y = zip(*points)
            bins.append(ax.hexbin(x, y, gridsize=16, extent=extent, mincnt=1, cmap="YlGnBu", linewidths=0))
            ax.scatter(x, y, c="#243143", s=14, alpha=0.48, linewidths=0)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    if bins:
        max_count = max(float(hexes.get_array().max()) for hexes in bins)
        for hexes in bins:
            hexes.set_clim(0, max_count)
        colorbar = fig.colorbar(bins[0], ax=axes, label="Maps per bin", shrink=0.86)
        colorbar.locator = MaxNLocator(integer=True, nbins=6)
        colorbar.update_ticks()
    fig.supxlabel("Height variance (blocks²)")
    fig.supylabel(y_label)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    split_dir = ROOT / "final_evaluation" / args.split
    manifest = (ROOT if args.split == "validation" else split_dir) / "eval_maps.json"
    map_ids = read_json(manifest)["eval_map_ids"]
    if not map_ids or len(map_ids) != len(set(map_ids)):
        raise ValueError(f"{manifest} must contain a nonempty list of unique map IDs")
    rows = collect_metrics(split_dir / "maps", map_ids)

    output = split_dir / "results" / "combined_results"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "expressive_range_per_map.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_expressive_range(rows, len(map_ids), output)
    plot_terrain_variety(rows, output)
    plot_terrain_and_route_length(rows, len(map_ids), output)
    print(f"Analyzed {len(rows)} edited maps. Saved per-map metrics and plots to {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
