"""
Greedy search baseline for the heightmap task.

At every step, try all 512 actions (raise/lower each of the 256 cells) on a copy of the env and take
the one with the largest immediate reward. Stops when the task is solved or max_steps is reached.
The per-cell edit limit is turned off.

    python greedy_search.py runs/<run_name>     # uses that run's eval maps
"""
import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import tyro

import env as env_module
from env import PQNEnv
from evaluate_pqn import load_eval_maps

# No edit limit: step() only locks a cell once its edit count reaches this
env_module.MAX_EDITS_PER_CELL = 10**9


@dataclass
class Args:
    run_dir: tyro.conf.Positional[str]
    """run folder whose eval_maps.json picks the eval maps"""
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


def main(args):
    # seed/eval_fraction are only used if the run has no eval_maps.json
    eval_maps = load_eval_maps(SimpleNamespace(run_dir=args.run_dir, seed=1, eval_fraction=0.2))
    env = PQNEnv(eval_maps)
    rng = np.random.default_rng(args.seed)
    solved = 0
    for i, m in enumerate(eval_maps):
        terminated, length, ret, info = greedy_episode(env, i, rng)
        solved += terminated
        print(f"map {m['id']}: solved={terminated}, steps={length}, return={ret:.2f}, "
              f"main_reachable={info['main_reachable']}, side {info['side_reached']}/{info['side_target']}")
    print(f"solved {solved}/{len(eval_maps)} ({solved / len(eval_maps):.2%})")


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
