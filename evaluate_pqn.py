"""
Written by Claude Code:
Greedy evaluation for the PQN heightmap agent.

Used two ways:
  1. Imported by pqn.py for the final evaluation after training.
  2. Run on its own, while training is still going, on the checkpoints pqn.py saves:
       python evaluate_pqn.py runs/<run_name>             # evaluate all checkpoints so far
       python evaluate_pqn.py runs/<run_name> --watch     # keep evaluating new checkpoints until training ends
       python evaluate_pqn.py runs/<run_name> --model best_model.pt   # evaluate one saved model (per-map results)
                                                                       # and save the edited maps as JSON (--save-maps-dir)
       python evaluate_pqn.py runs/<run_name> --random    # uniform random baseline on the same eval maps
     Results are printed and logged to TensorBoard under runs/<run_name>/eval_offline.
"""
import glob
import json
import os
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import tyro

from env import EDIT_COUNT_CHANNEL, MAX_EDITS_PER_CELL, MAX_HEIGHT, PQNEnv, heights_from_obs
from path_finding import floodfill_stop


def valid_action_mask(obs):
    """obs: (B, C, 16, 16) tensor from PQNEnv (heights decoded with env.heights_from_obs).
    Returns a (B, 512) bool mask: actions 0-255 raise a cell (valid if height < MAX_HEIGHT),
    256-511 lower a cell (valid if height > 1). Row-major, so action a -> cell (a // 16, a % 16),
    matching PQNEnv.step.
    A cell edited MAX_EDITS_PER_CELL times this episode (edit count channel) has both actions masked."""
    h = heights_from_obs(obs).reshape(obs.shape[0], -1)
    unlocked = obs[:, EDIT_COUNT_CHANNEL].reshape(obs.shape[0], -1) < MAX_EDITS_PER_CELL
    return torch.cat([(h < MAX_HEIGHT) & unlocked, (h > 1) & unlocked], dim=1)


def masked_q(q_values, mask):
    """Invalid actions get -inf so max/argmax only ever consider valid actions."""
    return q_values.masked_fill(~mask, float("-inf"))


def greedy_actions(q_network, observations, device):
    with torch.no_grad():
        obs = torch.from_numpy(observations).to(device)
        q_values = masked_q(q_network(obs), valid_action_mask(obs))
        return torch.argmax(q_values, dim=1).cpu().numpy()


class RandomPolicy(torch.nn.Module):
    """Uniform random baseline that plugs into evaluate() in place of the Q-network.
    It returns random scores, so after masked_q + argmax the action is uniform over the *valid* actions
    (same action mask the agent uses). Stochastic: run several episodes with different seeds and average."""

    def __init__(self, num_actions=512, seed=0):
        super().__init__()
        self.num_actions = num_actions
        self.generator = torch.Generator().manual_seed(seed)

    def forward(self, obs):
        return torch.rand((obs.shape[0], self.num_actions), generator=self.generator).to(obs.device)


def load_pqn_maps(folder="maps"):
    """The maps in the format PQNEnv expects. Reuses map_browser.load_maps and adds the two keys
    the env needs: 'heightmap' (the map's terrain) and 'main_reached' (main quest reachable at the start).
    folder: relative to the repo, or an absolute path."""
    from map_browser import load_maps
    maps = []
    for item in load_maps(folder):
        m = dict(item)
        m["heightmap"] = item["edited_heightmap"]  # for maps/ this is just the map's heightmap
        m["main_reached"] = m["main_quest"] in floodfill_stop(m["heightmap"], m["spawn"], m["main_quest"])
        maps.append(m)
    return maps


def split_maps(maps, seed, eval_fraction):
    """Train/eval split: shuffle once with the run seed, hold out eval_fraction of the maps."""
    perm = np.random.default_rng(seed).permutation(len(maps))
    num_eval = max(1, int(round(len(maps) * eval_fraction)))
    eval_maps = [maps[i] for i in perm[:num_eval]]
    train_maps = [maps[i] for i in perm[num_eval:]]
    return train_maps, eval_maps


def evaluate(q_network, eval_maps, device):
    """Run one greedy (epsilon = 0) episode on every eval map. Returns a list of per-map results.
    All maps are played at the same time (one env per map), so each step is a single batched
    forward pass instead of one tiny GPU call per map per step."""
    envs = [PQNEnv(eval_maps) for _ in eval_maps]
    obs = np.stack([env.reset(options={"map_idx": i})[0] for i, env in enumerate(envs)])
    returns = [0.0] * len(envs)
    lengths = [0] * len(envs)
    raise_edits = [0] * len(envs)  # actions 0-255
    lower_edits = [0] * len(envs)  # actions 256-511
    results = [None] * len(envs)
    active = list(range(len(envs)))  # maps whose episode is still running
    was_training = q_network.training
    q_network.eval()
    while active:
        actions = greedy_actions(q_network, obs[active], device)
        still_active = []
        for i, action in zip(active, actions):
            env = envs[i]
            obs[i], reward, terminated, truncated, info = env.step(int(action))
            returns[i] += reward
            lengths[i] += 1
            if action < 256:
                raise_edits[i] += 1
            else:
                lower_edits[i] += 1
            if not (terminated or truncated):
                still_active.append(i)
                continue
            # Final state of the episode
            visited = floodfill_stop(env.current_heightmap, env.spawn, env.main_quest)
            results[i] = {
                "map_id": eval_maps[i]["id"],
                "return": returns[i],
                "length": lengths[i],
                "terminated": bool(terminated),
                "main_reachable": info["main_reachable"],
                "side_reached": info["side_reached"],
                "side_target": info["side_target"],
                # Same reachability as env.step: side quests in floodfill_stop from spawn
                "reachable_side_quests": [list(map(int, s)) for s in env.side_quests if s in visited],
                "raise_edits": raise_edits[i],
                "lower_edits": lower_edits[i],
                # signed: > 0 means too many side quests reachable, < 0 means too few
                "side_error": info["side_reached"] - info["side_target"],
                # How much the map was edited: initial vs final heightmap
                "cells_changed": int((env.current_heightmap != env.initial_heightmap).sum()),
                "height_change": int(np.abs(env.current_heightmap.astype(int) - env.initial_heightmap.astype(int)).sum()),
                # Split of height_change: blocks added (cells that ended higher) and removed (cells that ended lower)
                "height_added": int(np.clip(env.current_heightmap.astype(int) - env.initial_heightmap.astype(int), 0, None).sum()),
                "height_removed": int(np.clip(env.initial_heightmap.astype(int) - env.current_heightmap.astype(int), 0, None).sum()),
                # The edited map itself, for view_policy.py
                "final_heightmap": env.current_heightmap.copy(),
                "initial_heightmap": env.initial_heightmap.copy(),
            }
        active = still_active
    q_network.train(was_training)
    return results


def log_eval(writer, results, global_step, per_map=False):
    """Print the summary and write eval/* scalars. per_map also logs one point per map (x = map index)."""
    if per_map:
        for i, r in enumerate(results):
            writer.add_scalar("eval/episodic_return", r["return"], i)
            writer.add_scalar("eval/episodic_length", r["length"], i)
            writer.add_scalar("eval/terminated", int(r["terminated"]), i)
            writer.add_scalar("eval/main_reachable", int(r["main_reachable"]), i)
            writer.add_scalar("eval/side_error", r["side_error"], i)
    success_rate = np.mean([r["terminated"] for r in results])
    main_success_rate = np.mean([r["main_reachable"] for r in results])
    side_success_rate = np.mean([r["side_error"] == 0 for r in results])
    # MAE over all episodes: mean |reached - requested| side quests
    side_mae = np.mean([abs(r["side_error"]) for r in results])
    mean_return = np.mean([r["return"] for r in results])
    mean_length = np.mean([r["length"] for r in results])
    writer.add_scalar("eval/success_rate", success_rate, global_step)
    writer.add_scalar("eval/main_success_rate", main_success_rate, global_step)
    writer.add_scalar("eval/side_mae", side_mae, global_step)
    mean_cells_changed = np.mean([r["cells_changed"] for r in results])
    mean_height_change = np.mean([r["height_change"] for r in results])
    # Totals over all eval maps (added + removed = total height change)
    total_height_added = sum(r["height_added"] for r in results)
    total_height_removed = sum(r["height_removed"] for r in results)
    print(f"EVAL step {global_step} on {len(results)} held-out maps: success_rate={success_rate:.2%}, "
          f"main_success_rate={main_success_rate:.2%}, side_success_rate={side_success_rate:.2%}, side_mae={side_mae:.2f}, "
          f"mean_return={mean_return:.2f}, mean_length={mean_length:.1f}, "
          f"mean_cells_changed={mean_cells_changed:.1f}, mean_height_change={mean_height_change:.1f}, "
          f"total_height_added={total_height_added}, total_height_removed={total_height_removed}")


# ---------------------------------------------------------------- standalone use

@dataclass
class EvalArgs:
    run_dir: tyro.conf.Positional[str]
    """the run folder, e.g. runs/Heightmap__pqn__1__1794784219"""
    watch: bool = False
    """keep polling for new checkpoints until the final model.pt appears"""
    poll_seconds: int = 30
    """how often to look for new checkpoints when --watch is on"""
    cuda: bool = False
    """evaluate on GPU (off by default so it doesn't compete with training)"""
    seed: int = 1
    """only used if the run has no eval_maps.json: must match the training --seed"""
    eval_fraction: float = 0.2
    """only used if the run has no eval_maps.json: must match the training --eval-fraction"""
    model: str = ""
    """evaluate just this one file in run_dir instead of the checkpoints, e.g. --model best_model.pt"""
    random: bool = False
    """evaluate a uniform random policy (over valid actions) on this run's eval maps instead of a model"""
    random_episodes: int = 10
    """with --random: how many episodes per eval map (each with its own seed); results are averaged"""
    maps_dir: str = ""
    """evaluate on every map in this folder (relative to the repo, or absolute) instead of the run's
    eval_maps.json split, e.g. --maps-dir maps_hard. TensorBoard output goes to eval_offline/<folder name>/"""
    save_maps_dir: str = "final_evaluation/validation/maps/pqn_output_maps"
    """with --model: write each edited map as <id>.json here (same format as
    ppo_checkpoint/evaluation/validation_best_maps). Relative to the repo, or absolute. Empty to skip."""


def checkpoint_step(path):
    match = re.search(r"step_(\d+)\.pt$", path)
    return int(match.group(1)) if match else None


def offline_dir(args, *parts):
    """Where TensorBoard output goes: runs/<run>/eval_offline[/<maps folder>]/<parts>.
    With --maps-dir the folder name is added so those results don't mix with the held-out split's."""
    base = os.path.join(args.run_dir, "eval_offline")
    if args.maps_dir:
        base = os.path.join(base, os.path.basename(os.path.normpath(args.maps_dir)))
    return os.path.join(base, *parts)


def load_eval_maps(args):
    if args.maps_dir:
        maps = load_pqn_maps(args.maps_dir)
        if not maps:
            raise SystemExit(f"no maps found in {args.maps_dir}")
        print(f"evaluating on all {len(maps)} maps in {args.maps_dir}")
        return maps
    maps = load_pqn_maps()
    ids_path = os.path.join(args.run_dir, "eval_maps.json")
    if os.path.exists(ids_path):
        with open(ids_path, encoding="utf-8") as f:
            ids = json.load(f)["eval_map_ids"]
        by_id = {m["id"]: m for m in maps}
        return [by_id[i] for i in ids]
    # pqn.py splits with --split-seed (not --seed): use the run's own config when it has one
    seed, fraction = args.seed, args.eval_fraction
    config_path = os.path.join(args.run_dir, "snapshot", "config.json")
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)
        seed = config.get("split_seed", seed)
        fraction = config.get("eval_fraction", fraction)
    print(f"no eval_maps.json in {args.run_dir}, recomputing the split from seed={seed}, eval_fraction={fraction}")
    return split_maps(maps, seed, fraction)[1]


def timed_evaluate(q_network, eval_maps, device, label):
    """evaluate(), plus a printed line saying how long the pass over all eval maps took."""
    start = time.perf_counter()
    results = evaluate(q_network, eval_maps, device)
    elapsed = time.perf_counter() - start
    print(f"{label}: evaluated {len(eval_maps)} maps in {elapsed:.1f}s "
          f"({elapsed / len(eval_maps):.2f}s per map on average)")
    return results, elapsed


def save_maps(results, eval_maps, folder):
    """Write one <id>.json per evaluated map, in the format of ppo_checkpoint/evaluation/validation_best_maps:
    heightmap is the agent's edited map, original_heightmap the map it started from."""
    if not os.path.isabs(folder):
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    os.makedirs(folder, exist_ok=True)
    for m, r in zip(eval_maps, results):
        out = {
            "id": int(m["id"]),
            "seed": int(m["seed"]),
            "spawn": [int(v) for v in m["spawn"]],
            "main_quest": [int(v) for v in m["main_quest"]],
            "side_quests": [[int(v) for v in s] for s in m["side_quests"]],
            "requested_reachable": int(r["side_target"]),
            "reachable_side_quests": r["reachable_side_quests"],
            "reachable_side_count": len(r["reachable_side_quests"]),
            "main_reachable": bool(r["main_reachable"]),
            "solved": bool(r["terminated"]),
            "edits": int(r["length"]),
            "raise_edits": int(r["raise_edits"]),
            "lower_edits": int(r["lower_edits"]),
            "heightmap": r["final_heightmap"].astype(int).tolist(),
            "original_heightmap": r["initial_heightmap"].astype(int).tolist(),
        }
        with open(os.path.join(folder, f"{out['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"saved {len(results)} edited maps to {folder}")


def evaluate_single(args, q_network, eval_maps, device, SummaryWriter):
    """--model: evaluate one saved file (e.g. best_model.pt) and print per-map results plus the summary.
    TensorBoard output goes to runs/<run>/eval_offline/<file name>, so it doesn't mix with checkpoint evals."""
    path = os.path.join(args.run_dir, args.model)
    q_network.load_state_dict(torch.load(path, map_location=device))
    # best_model.json says which training step best_model.pt came from
    step = 0
    info_path = os.path.splitext(path)[0] + ".json"
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            step = json.load(f).get("step") or 0
        print(f"{args.model} is from training step {step}")
    results, _ = timed_evaluate(q_network, eval_maps, device, args.model)
    for r in results:
        print(f"  map {r['map_id']}: terminated={r['terminated']}, main_reachable={r['main_reachable']}, "
              f"side {r['side_reached']}/{r['side_target']}, length={r['length']}, return={r['return']:.2f}, "
              f"added={r['height_added']}, removed={r['height_removed']}")
    writer = SummaryWriter(offline_dir(args, os.path.splitext(os.path.basename(args.model))[0]))
    log_eval(writer, results, step, per_map=True)
    writer.close()
    if args.save_maps_dir:
        save_maps(results, eval_maps, args.save_maps_dir)


def evaluate_random(args, eval_maps, device, SummaryWriter):
    """--random: uniform random baseline on the same held-out maps as the run. Plays args.random_episodes
    episodes per map (seed = episode index), prints each episode's summary, then the average over all of them.
    TensorBoard output goes to runs/<run>/eval_offline/random (x axis = episode index)."""
    writer = SummaryWriter(offline_dir(args, "random"))
    all_results = []
    total_time = 0.0
    for episode in range(args.random_episodes):
        results, elapsed = timed_evaluate(RandomPolicy(seed=episode), eval_maps, device, f"random episode {episode}")
        total_time += elapsed
        log_eval(writer, results, episode)
        all_results.extend(results)
    writer.close()
    print(f"\nRANDOM BASELINE, averaged over {args.random_episodes} episodes x {len(eval_maps)} maps "
          f"(total eval time {total_time:.1f}s):")
    print(f"  success_rate={np.mean([r['terminated'] for r in all_results]):.2%}, "
          f"main_success_rate={np.mean([r['main_reachable'] for r in all_results]):.2%}, "
          f"side_success_rate={np.mean([r['side_error'] == 0 for r in all_results]):.2%}, "
          f"side_mae={np.mean([abs(r['side_error']) for r in all_results]):.2f}, "
          f"mean_return={np.mean([r['return'] for r in all_results]):.2f}, "
          f"mean_length={np.mean([r['length'] for r in all_results]):.1f}, "
          f"mean_cells_changed={np.mean([r['cells_changed'] for r in all_results]):.1f}")


def main(args):
    # Imported here (not at the top) because pqn.py imports this module
    from torch.utils.tensorboard import SummaryWriter
    from pqn import network_for_run

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    eval_maps = load_eval_maps(args)
    if args.random:
        evaluate_random(args, eval_maps, device, SummaryWriter)
        return
    probe = PQNEnv(eval_maps)
    spaces = SimpleNamespace(single_observation_space=probe.observation_space,
                             single_action_space=probe.action_space)
    q_network = network_for_run(args.run_dir, spaces).to(device)

    if args.model:
        evaluate_single(args, q_network, eval_maps, device, SummaryWriter)
        return

    writer = SummaryWriter(offline_dir(args))
    final_path = os.path.join(args.run_dir, "model.pt")

    done_steps = set()
    while True:
        training_finished = os.path.exists(final_path)
        paths = glob.glob(os.path.join(args.run_dir, "checkpoints", "step_*.pt"))
        pending = sorted((checkpoint_step(p), p) for p in paths if checkpoint_step(p) not in done_steps)
        for step, path in pending:
            try:
                q_network.load_state_dict(torch.load(path, map_location=device))
            except Exception as e:  # e.g. the file is still being written; retry next poll
                print(f"could not load {path} yet ({e})")
                continue
            results, _ = timed_evaluate(q_network, eval_maps, device, f"checkpoint step {step}")
            log_eval(writer, results, step)
            writer.flush()
            done_steps.add(step)

        if not args.watch or training_finished:
            break
        time.sleep(args.poll_seconds)

    if not done_steps and os.path.exists(final_path):
        # Older runs saved only the final model
        q_network.load_state_dict(torch.load(final_path, map_location=device))
        results, _ = timed_evaluate(q_network, eval_maps, device, "model.pt")
        log_eval(writer, results, 0, per_map=True)
    elif not done_steps:
        print(f"no checkpoints or model.pt found in {args.run_dir}")
    writer.close()


if __name__ == "__main__":
    main(tyro.cli(EvalArgs))
