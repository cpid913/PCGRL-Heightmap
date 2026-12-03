"""
Greedy search baseline for the heightmap task.

At every step, try all 512 actions (raise/lower each of the 256 cells) on a copy of the env and take
the one with the largest immediate reward. Stops when the task is solved or max_steps is reached.
The per-cell edit limit is turned off.

    python greedy_search.py --maps-dir <folder> --eval-maps <file>      # only those maps from <folder>
    python greedy_search.py --maps-dir <folder>                         # every map in <folder>
"""
import copy
import json
import time
from dataclasses import dataclass

import numpy as np
import tyro

import env as env_module
from env import PQNEnv
from evaluate_pqn import load_pqn_maps


@dataclass
class Args:
    maps_dir: str = "maps"
    """folder of map files (1.json, 2.json, ...), relative to the repo or an absolute path"""
    eval_maps: str = ""
    """eval_maps.json whose eval_map_ids pick which maps to play; leave out to play every map in maps_dir"""
    seed: int = 0
    """seed for breaking ties between equally good actions"""


def greedy_episode(env, map_idx, rng):
    env.reset(options={"map_idx": map_idx})
    total = 0.0
    while True:
        rewards = np.empty(env.action_space.n)
        for a in range(env.action_space.n):
            trial = copy.deepcopy(env, memo={id(env.maps): env.maps})  # don't copy the whole map list
            rewards[a] = trial.step(a)[1]
        # Random tie-break, otherwise the same no-op action would be picked forever
        best = rng.choice(np.flatnonzero(rewards == rewards.max()))
        _, reward, terminated, truncated, info = env.step(int(best))
        total += reward
        if terminated or truncated:
            return terminated, env.t, total, info


def load_maps(maps_dir, eval_maps_path):
    """The maps in maps_dir, keeping only the ids listed in eval_maps_path (in that file's order) if given."""
    maps = load_pqn_maps(maps_dir)
    if not maps:
        raise SystemExit(f"no maps found in {maps_dir}")
    if not eval_maps_path:
        print(f"playing all {len(maps)} maps in {maps_dir}")
        return maps
    with open(eval_maps_path, encoding="utf-8") as f:
        ids = json.load(f)["eval_map_ids"]
    by_id = {m["id"]: m for m in maps}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{eval_maps_path} lists map ids not found in {maps_dir}: {missing}")
    print(f"playing {len(ids)} eval maps from {maps_dir} listed in {eval_maps_path}")
    return [by_id[i] for i in ids]


def main(args):
    eval_maps = load_maps(args.maps_dir, args.eval_maps)
    env = PQNEnv(eval_maps)
    rng = np.random.default_rng(args.seed)
    solved = 0
    total_start = time.perf_counter()
    for i, m in enumerate(eval_maps):
        map_start = time.perf_counter()
        terminated, length, ret, info = greedy_episode(env, i, rng)
        map_time = time.perf_counter() - map_start
        solved += terminated
        print(f"map {m['id']}: solved={terminated}, steps={length}, return={ret:.2f}, "
              f"main_reachable={info['main_reachable']}, side {info['side_reached']}/{info['side_target']}, "
              f"time={map_time:.1f}s")
    total_time = time.perf_counter() - total_start
    print(f"solved {solved}/{len(eval_maps)} ({solved / len(eval_maps):.2%})")
    print(f"total time {total_time:.1f}s ({total_time / 60:.1f} min), "
          f"{total_time / len(eval_maps):.1f}s per map on average")


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
