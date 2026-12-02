"""One-step reward-maximizing search; no policy training or lookahead.

python greedy.py
python greedy.py --map-ids 59 9 --max-steps 50
python greedy.py --all-maps --maps-folder maps_old

Uses HeightmapEnv's reward, legal actions, and episode limit. Cells may be
edited repeatedly, and negative-reward actions are still taken when best.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from heightmap_env import EVAL_MAP_IDS, MAX_EDITS, PPO_MAPS_FOLDER, HeightmapEnv, load_maps


def choose_action(env, rng):
    """Try every legal edit from the same state, without changing the live env.

    HeightmapEnv.step mutates the height array in place and replaces its other
    changing attributes. Copying the array and environment therefore isolates
    each trial while sharing the read-only source record.
    """
    best_reward = -float("inf")
    best_actions = []
    for action in np.flatnonzero(env.action_mask()):
        trial = copy.copy(env)
        trial.heightmap = env.heightmap.copy()
        _, reward, _, _, _ = trial.step(int(action))
        if reward > best_reward:
            best_reward = reward
            best_actions = [int(action)]
        elif reward == best_reward:
            best_actions.append(int(action))
    if not best_actions:
        raise ValueError("No legal actions available")
    return int(rng.choice(best_actions))


def play_map(env, rng, max_steps=MAX_EDITS):
    env.reset()
    total_reward = 0.0
    # Maps already satisfying the task need no edits.
    while not env.is_solved() and env.edits_made < max_steps:
        action = choose_action(env, rng)
        _, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    return {
        "map_id": env.record["id"],
        "return": total_reward,
        "length": env.edits_made,
        "raise_edits": env.raise_edits,
        "lower_edits": env.lower_edits,
        "terminated": bool(env.is_solved()),
        "main_reachable": bool(env.main_reached),
        "side_reached": env.side_count,
        "side_target": env.requested_side_count,
        "side_error": env.side_count - env.requested_side_count,
    }


def save_map(folder, env):
    """Export the same map fields as evaluate.py for map_browser.py."""
    record = env.record
    data = {
        "id": record["id"],
        "seed": record["seed"],
        "spawn": list(env.spawn),
        "main_quest": list(env.main_quest),
        "side_quests": [list(cell) for cell in env.side_quests],
        "requested_reachable": env.requested_side_count,
        "reachable_side_quests": [list(cell) for cell in env.side_quests_reached],
        "reachable_side_count": env.side_count,
        "main_reachable": bool(env.main_reached),
        "solved": bool(env.is_solved()),
        "edits": env.edits_made,
        "raise_edits": env.raise_edits,
        "lower_edits": env.lower_edits,
        "heightmap": env.heightmap.astype(int).tolist(),
        "original_heightmap": record["heightmap"].astype(int).tolist(),
    }
    (folder / f"{record['id']}.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-folder", default=PPO_MAPS_FOLDER)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-maps", action="store_true")
    selection.add_argument("--map-ids", nargs="+", type=int)
    parser.add_argument("--seed", type=int, default=0, help="Random tie-breaking seed")
    parser.add_argument("--max-steps", type=int, default=MAX_EDITS)
    parser.add_argument("--output-folder", default="maps_greedy")
    args = parser.parse_args()
    if not 1 <= args.max_steps <= MAX_EDITS:
        parser.error(f"--max-steps must be between 1 and {MAX_EDITS}")

    records = load_maps(args.maps_folder)
    if not args.all_maps:
        by_id = {record["id"]: record for record in records}
        ids = args.map_ids if args.map_ids is not None else EVAL_MAP_IDS
        missing = [map_id for map_id in ids if map_id not in by_id]
        if missing:
            parser.error(f"Maps missing or filtered out: {missing}")
        records = [by_id[map_id] for map_id in ids]
    if not records:
        parser.error("No maps available")

    output = Path(args.output_folder)
    if output.resolve() == Path(args.maps_folder).resolve():
        parser.error("--output-folder must differ from --maps-folder")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = HeightmapEnv(records, fixed_order=True)
    results = []
    print(f"Trying every legal action per step on {len(records)} maps.", flush=True)
    print(f"{'map':>4} {'solved':>6} {'edits':>5} {'main':>5} {'sides':>7} {'return':>9}")
    try:
        for _ in records:
            result = play_map(env, rng, args.max_steps)
            results.append(result)
            save_map(output, env)
            print(
                f"{result['map_id']:>4} {str(result['terminated']):>6} "
                f"{result['length']:>5} {str(result['main_reachable']):>5} "
                f"{result['side_reached']:>3}/{result['side_target']:<3} "
                f"{result['return']:>9.2f}", flush=True
            )
            # Keep completed-map results available even if a later map is interrupted.
            (output / "results.json").write_text(
                json.dumps({"config": vars(args), "results": results}, indent=2),
                encoding="utf-8",
            )
    finally:
        env.close()

    print(
        f"Success: {np.mean([r['terminated'] for r in results]):.2%}; "
        f"mean edits: {np.mean([r['length'] for r in results]):.1f}; "
        f"side MAE: {np.mean([abs(r['side_error']) for r in results]):.2f}; "
        f"mean return: {np.mean([r['return'] for r in results]):.2f}"
    )
    print(f"Results and edited maps written to {output.resolve()}")


if __name__ == "__main__":
    main()
