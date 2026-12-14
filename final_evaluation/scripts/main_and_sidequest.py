"""Plot quest accuracy for the model selected in the repository's .env."""

import argparse
import json
import shlex
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVALUATION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EVALUATION_DIR.parent
MODEL_FOLDERS = {
    "ppo": ("maps/ppo_output_maps", "results/ppo_results", "PPO"),
    "pqn": ("maps/pqn_output_maps", "results/pqn results", "PQN"),
    "brute": ("results/brute_force_results", "results/brute_force_results", "Brute force"),
}


def read_model_name(env_path):
    settings = {}
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if key in ("model_name", "model_nbame"):
            settings[key] = shlex.split(value, comments=True)

    words = settings.get("model_name", settings.get("model_nbame", []))
    if len(words) != 1 or words[0].lower() not in MODEL_FOLDERS:
        raise ValueError(f'Set model_name to "ppo", "pqn", or "brute" in {env_path}')
    return words[0].lower()


def read_accuracy(input_dir, map_ids):
    paths = [input_dir / f"{map_id}.json" for map_id in map_ids]
    missing = [path.stem for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing output maps in {input_dir}: {', '.join(missing)}")

    main_hits = side_hits = 0
    for map_id, path in zip(map_ids, paths):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("id", data.get("map_id")) != map_id:
            raise ValueError(f"{path} must contain map ID {map_id}")

        main = data.get("main_reachable")
        reached = data.get("reachable_side_count", data.get("side_reached"))
        target = data.get("requested_reachable", data.get("side_target"))
        if type(main) is not bool or type(reached) is not int or type(target) is not int:
            raise ValueError(f"{path} needs a main reachability flag and integer side-quest counts")
        main_hits += main
        side_hits += reached == target

    return main_hits, side_hits


def plot_accuracy(path, label, split, total, main_hits, side_hits):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), sharey=True, layout="constrained")
    fig.suptitle(f"{label} quest accuracy on {total} {split} maps")
    for ax, title, hits, color in zip(
        axes, ("Main quest reachable", "Exact side-quest count"),
        (main_hits, side_hits), ("#276a9a", "#25836c"),
    ):
        rate = 100 * hits / total
        bars = ax.bar([0], [rate], width=0.55, color=color)
        ax.bar_label(bars, labels=[f"{rate:.1f}% ({hits}/{total})"], padding=4)
        ax.set_title(title)
        ax.set(xticks=[], ylim=(0, 114), yticks=range(0, 101, 25))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Maps (%)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()

    model = read_model_name(REPO_ROOT / ".env")
    input_folder, output_folder, label = MODEL_FOLDERS[model]
    split_dir = EVALUATION_DIR / args.split
    manifest_dir = REPO_ROOT if args.split == "validation" else split_dir
    manifest = manifest_dir / "eval_maps.json"
    map_ids = json.loads(manifest.read_text(encoding="utf-8"))["eval_map_ids"]
    if not map_ids or len(map_ids) != len(set(map_ids)):
        raise ValueError(f"{manifest} must contain a nonempty list of unique map IDs")

    input_dir = split_dir / input_folder
    if model == "brute" and not any((input_dir / f"{map_id}.json").is_file() for map_id in map_ids):
        brute_maps = split_dir / "maps/brute_force_output_maps"
        if any((brute_maps / f"{map_id}.json").is_file() for map_id in map_ids):
            input_dir = brute_maps

    main_hits, side_hits = read_accuracy(input_dir, map_ids)
    plot_path = split_dir / output_folder / "main_and_sidequest_accuracy.png"
    total = len(map_ids)
    plot_accuracy(plot_path, label, args.split, total, main_hits, side_hits)

    print(f"Main quest accuracy: {main_hits}/{total} ({main_hits / total:.1%})")
    print(f"Side-quest accuracy: {side_hits}/{total} ({side_hits / total:.1%})")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
