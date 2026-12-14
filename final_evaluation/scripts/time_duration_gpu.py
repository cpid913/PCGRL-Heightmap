"""Time frozen PPO and PQN on the GPU, plus greedy search, on the final test maps.

Same benchmark and plots as time_duration.py, but the PPO and PQN networks run on CUDA. Greedy search has no
neural network, so it is timed on the CPU exactly as in time_duration.py (always fresh, on this computer).

PPO is loaded with the code in ppo_whole_map/ (copied from the muji/ppo branch), which reproduces the saved PPO maps.
TF32 is turned off and cuDNN made deterministic, so the GPU picks the same actions as the CPU (with TF32 on,
tiny rounding differences flip near-tied actions and the episodes drift apart).

Writes to final_evaluation/test/results/combined_results/gpu/.

    python final_evaluation/scripts/time_duration_gpu.py
    python final_evaluation/scripts/time_duration_gpu.py --resume     # continue an interrupted benchmark
"""

import argparse
import csv
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import time_duration as cpu_benchmark

ROOT = cpu_benchmark.ROOT
TEST = cpu_benchmark.TEST
MAPS = cpu_benchmark.MAPS
PPO_CODE = Path(__file__).resolve().parent / "ppo_whole_map"
OUTPUT = cpu_benchmark.OUTPUT / "gpu"
PER_MAP = OUTPUT / "runtime_per_map.csv"
METHODS = cpu_benchmark.METHODS
LABELS = {"ppo": "PPO (120k, GPU)", "pqn": "PQN (best, GPU)", "greedy": "Greedy search (CPU)"}
WARMUP_EPISODES = 3  # untimed episodes first, so CUDA start-up and kernel selection aren't counted


def gpu_device():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch, so there is no GPU to time on.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)  # same CPU setting as time_duration.py for the environment's work
    torch.set_num_interop_threads(1)
    return torch.device("cuda")


def ppo_episodes(map_ids):
    # ppo_whole_map/ goes first: its heightmap_env, ppo_train and path_finding differ from the repo-root files
    sys.path.insert(0, str(PPO_CODE))
    import torch
    from heightmap_env import HeightmapEnv, load_maps
    from ppo_train_whole_map import WholeMapAgent

    device = gpu_device()
    records = {record["id"]: record for record in load_maps(str(MAPS))}
    env = HeightmapEnv([records[map_ids[0]]], fixed_order=True)
    agent = WholeMapAgent(SimpleNamespace(single_observation_space=env.observation_space)).to(device)
    agent.load_state_dict(torch.load(ROOT / "ppo_checkpoint" / "best_model.pt", map_location=device, weights_only=True))
    agent.eval()

    def run(map_id):
        # Same greedy play as ppo_train.play_map_greedily: most likely legal edit each step
        env = HeightmapEnv([records[map_id]], fixed_order=True)
        observation, info = env.reset()
        while True:
            with torch.inference_mode():
                obs = torch.from_numpy(observation).unsqueeze(0).to(device)
                mask = torch.from_numpy(info["action_mask"]).unsqueeze(0).to(device)
                action = agent.masked_logits(obs, mask).argmax(dim=1).item()
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                torch.cuda.synchronize()
                return terminated

    for map_id in map_ids[:WARMUP_EPISODES]:
        run(map_id)
    for map_id in map_ids:
        yield map_id, partial(run, map_id)


def pqn_episodes(map_ids):
    sys.path.insert(0, str(ROOT))
    import torch
    from env import PQNEnv
    from evaluate_pqn import greedy_actions, load_pqn_maps
    from pqn import network_for_run

    device = gpu_device()
    records = {record["id"]: record for record in load_pqn_maps(str(MAPS))}
    env = PQNEnv([records[map_id] for map_id in map_ids])
    checkpoint_dir = ROOT / "pqn_checkpoints"
    spaces = SimpleNamespace(single_observation_space=env.observation_space,
                             single_action_space=env.action_space)
    network = network_for_run(str(checkpoint_dir), spaces).to(device)
    network.load_state_dict(torch.load(checkpoint_dir / "best_model.pt", map_location=device, weights_only=True))
    network.eval()

    def run(index):
        observation, _ = env.reset(options={"map_idx": index})
        while True:
            action = int(greedy_actions(network, observation[None], device)[0])
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                torch.cuda.synchronize()
                return terminated

    for index in range(min(WARMUP_EPISODES, len(map_ids))):
        run(index)
    for index, map_id in enumerate(map_ids):
        yield map_id, partial(run, index)


def read_rows(path):
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as file:
        return {(row["method"], int(row["map_id"])): row for row in csv.DictReader(file)}


def time_method(method, map_ids):
    completed = read_rows(PER_MAP)
    if all((method, map_id) in completed for map_id in map_ids):
        return
    if method == "greedy":
        episodes = cpu_benchmark.episodes_for("greedy", map_ids)  # CPU, exactly as time_duration.py
    else:
        episodes = (ppo_episodes if method == "ppo" else pqn_episodes)(map_ids)
    print(f"Timing {LABELS[method]} on {len(map_ids)} test maps", flush=True)
    with PER_MAP.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for index, (map_id, run) in enumerate(episodes, 1):
            if (method, map_id) in completed:
                continue
            start = perf_counter()
            terminated = run()
            elapsed = perf_counter() - start
            writer.writerow((map_id, method, "solved" if terminated else "edit_limit", f"{elapsed:.9f}"))
            file.flush()
            if index == 1 or index % 5 == 0 or index == len(map_ids):
                print(f"{LABELS[method]} {index}/{len(map_ids)} · map {map_id} · {elapsed:.3f} s", flush=True)


def save_plots(map_ids):
    # Reuse time_duration.py's summary CSV and plots, pointed at the GPU folder and labels.
    # LABELS is updated in place because plot_runtime_boxplot took it as a default argument.
    cpu_benchmark.OUTPUT = OUTPUT
    cpu_benchmark.PER_MAP = PER_MAP
    cpu_benchmark.LABELS.update(LABELS)
    cpu_benchmark.save_comparison(map_ids)
    # Same box plot without the text annotations, keeping the full legend
    timings = cpu_benchmark.read_timings()
    series = {method: [timings[method, map_id] for map_id in map_ids] for method in METHODS}
    left = min(min(values) for values in series.values()) * 0.8  # same x range as save_comparison
    right = max(max(values) for values in series.values()) * 1.25
    cpu_benchmark.plot_runtime_boxplot(series, left, right, annotate=False, middle_legend=True,
                                       filename="runtime_boxplot.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true", help="Reuse completed rows from the same benchmark.")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    map_ids = json.loads((TEST / "eval_maps.json").read_text(encoding="utf-8"))["eval_map_ids"]
    if not map_ids or len(map_ids) != len(set(map_ids)):
        parser.error("The test manifest must contain a nonempty list of unique map IDs.")
    if args.worker:
        time_method(args.worker, map_ids)
        return

    gpu_device()  # fail early if there is no GPU
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not PER_MAP.is_file():
        with PER_MAP.open("x", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(cpu_benchmark.FIELDS)
    elif not args.resume:
        parser.error(f"{PER_MAP} already exists. Pass --resume to continue that benchmark.")
    # Each method in its own process, so PPO's and PQN's same-named modules don't clash
    for method in METHODS:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", method], cwd=ROOT, check=True)
    save_plots(map_ids)
    print(f"Saved GPU timing CSVs and plots under {OUTPUT}")


if __name__ == "__main__":
    main()
