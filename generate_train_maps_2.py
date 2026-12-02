"""Generate independent train and validation maps in Eval Maps 2's terrain style."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from bulk_generate import MAP_SIZE, save_map
from generate_eval_maps_2 import CELLS, minimum_route
from heightmap import MAX_HEIGHT, _normalize, _perlin
from heightmap_env import HeightmapEnv, load_maps
from path_finding import floodfill_stop
from quest_placement import MAX_SIDE_QUESTS, MIN_QUEST_GAP


def perlin_terrain(rng):
    """Match the steeper Perlin profile used for the held-out Eval Maps 2."""
    base_frequency = rng.uniform(2.7, 3.4)
    contrast = rng.uniform(16, 24)
    noise = sum(_perlin(MAP_SIZE, rng, base_frequency * 2 ** octave) * 0.82 ** octave
                for octave in range(4))
    shaped = _normalize(expit(contrast * (_normalize(noise) - 0.5)))
    return np.rint(shaped * (MAX_HEIGHT - 1)).astype(np.int32) + 1


def choose_side_quests(rng, spawn, goal, initial, repaired):
    reachable = [cell for cell in CELLS if cell in repaired and cell not in initial]
    blocked = [cell for cell in CELLS if cell not in repaired and cell not in initial]
    for _ in range(30):
        sides = []
        placed = int(rng.integers(1, MAX_SIDE_QUESTS + 1))
        target = int(rng.integers(1, placed + 1))
        for pool, stop_at in ((reachable, target), (blocked, placed)):
            for index in rng.permutation(len(pool)):
                if len(sides) == stop_at:
                    break
                cell = pool[index]
                if all((cell[0] - other[0]) ** 2 + (cell[1] - other[1]) ** 2 >= MIN_QUEST_GAP ** 2
                       for other in (spawn, goal, *sides)):
                    sides.append(cell)
            if len(sides) != stop_at:
                break
        if len(sides) == placed:
            return sides, target
    return None


def candidate(seed):
    rng = np.random.default_rng(seed)
    terrain = perlin_terrain(rng)
    low = [cell for cell in CELLS if terrain[cell] == 1]
    high = [cell for cell in CELLS if terrain[cell] == MAX_HEIGHT]
    spawn = low[int(rng.integers(len(low)))]
    distant = [cell for cell in high if sum(abs(a - b) for a, b in zip(cell, spawn)) >= 12]
    if not distant:
        return None
    goal = distant[int(rng.integers(len(distant)))]
    if rng.integers(2):
        spawn, goal = goal, spawn
    initial = floodfill_stop(terrain, spawn, goal)
    if goal in initial:
        return None
    cost, path = minimum_route(terrain, spawn, goal)
    if not 10 <= cost <= 14 or len({cell for cell, _ in path}) != len(path):
        return None
    repaired = terrain.copy()
    edits = []
    for (row, col), height in path:
        delta = int(height - terrain[row, col])
        if delta:
            repaired[row, col] = height
            edits.append({"row": row, "col": col, "height_delta": delta})
    reached = floodfill_stop(repaired, spawn, goal)
    assert goal in reached and sum(abs(edit["height_delta"]) for edit in edits) == cost
    quests = choose_side_quests(rng, spawn, goal, initial, reached)
    if quests is None:
        return None
    sides, target = quests
    return (terrain, spawn, goal, sides, target, [], False), cost, edits


def collect(count, seed_start, excluded):
    accepted = []
    for seed in range(seed_start, seed_start + 30_000):
        found = candidate(seed)
        if found is None:
            continue
        terrain_key = found[0][0].tobytes()
        if terrain_key in excluded:
            continue
        excluded.add(terrain_key)
        accepted.append((seed, *found))
        if len(accepted) == count:
            return accepted
    raise RuntimeError(f"Found only {len(accepted)}/{count} qualifying maps")


def write_and_verify(folder, maps, first_id):
    folder.mkdir(parents=True, exist_ok=True)
    for map_id, (seed, data, cost, edits) in enumerate(maps, first_id):
        path = Path(save_map(folder, map_id, seed, *data))
        record = json.loads(path.read_text(encoding="utf-8"))
        record.update(terrain_profile="eval_maps_2_perlin", minimum_repair_edits=cost, repair_witness=edits)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    records = load_maps(folder)
    env = HeightmapEnv(records, fixed_order=True)
    assert len(records) == len(maps)
    for record, (_, _, cost, edits) in zip(records, maps):
        _, info = env.reset()
        assert info["map_id"] == record["id"] and not info["main_reached"] and info["side_count"] == 0
        assert 1 <= info["requested_side_count"] <= len(record["side_quests"]) <= MAX_SIDE_QUESTS
        count = 0
        for edit in edits:
            delta = edit["height_delta"]
            cell = edit["row"] * MAP_SIZE + edit["col"]
            action = cell + (MAP_SIZE ** 2 if delta > 0 else 0)
            for _ in range(abs(delta)):
                assert info["action_mask"][action]
                _, _, solved, truncated, info = env.step(action)
                count += 1
                assert not truncated and solved == (count == cost)
        assert count == cost and info["success"]
    env.close()
    costs = [entry[2] for entry in maps]
    print(f"Verified {len(maps)} maps in {folder}; exact repair cost {min(costs)}-{max(costs)} edits", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=root / "train_maps_2")
    parser.add_argument("--validation", type=Path,
                        default=root / "exploration" / "train_maps_2_experiment" / "validation_maps")
    args = parser.parse_args()
    for folder in (args.train, args.validation):
        if folder.exists() and any(folder.iterdir()):
            parser.error(f"Expected an empty destination folder: {folder}")
    excluded = {record["heightmap"].tobytes() for folder in (root / "maps", root / "eval_maps_2", root / "eval_maps",
                                                            root / "exploration" / "confirmation_maps")
                for record in load_maps(folder)}
    train = collect(100, 6_000_000, excluded)
    print("Collected 100 training candidates; checking a separate validation split", flush=True)
    validation = collect(20, 7_000_000, excluded)
    write_and_verify(args.train, train, 2001)
    write_and_verify(args.validation, validation, 3001)


if __name__ == "__main__":
    main()
