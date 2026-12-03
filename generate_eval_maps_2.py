"""Filter unmodified bulk-generated maps for ten-edit minimum repairs."""

import argparse
import csv
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bulk_generate import MAP_SIZE, MAX_TRIES, roll_map, save_map
from heightmap import MAX_HEIGHT
from path_finding import floodfill_stop
from quest_placement import MAX_SIDE_QUESTS

MIN_EDITS = 10
MAP_COUNT = 25
FIRST_MAP_ID = 1116
START_SEED = 5_000_000
CELLS = tuple(divmod(index, MAP_SIZE) for index in range(MAP_SIZE ** 2))
NEIGHBORS = tuple(
    tuple(r * MAP_SIZE + c for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
          if 0 <= r < MAP_SIZE and 0 <= c < MAP_SIZE)
    for row, col in CELLS
)


def minimum_route(terrain, spawn, goal):
    """Shortest path on (cell, repaired height) states bounds all possible repairs.

    Any solved terrain contains a simple walkable route. Its edited heights form
    a path here whose cost cannot exceed the total edits made. A shortest path
    with unique cells is also an attainable repair at that same cost.
    """
    heights = terrain.ravel().tolist()
    start = spawn[0] * MAP_SIZE + spawn[1]
    end = goal[0] * MAP_SIZE + goal[1]
    distance = {}
    parent = {}
    queue = []
    for height in range(1, MAX_HEIGHT + 1):
        state = (start, height)
        score = (abs(height - heights[start]), 1)
        distance[state] = score
        heapq.heappush(queue, (*score, state))
    while queue:
        cost, length, state = heapq.heappop(queue)
        if (cost, length) != distance[state]:
            continue
        cell, height = state
        if cell == end:
            path = [state]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            return cost, [(CELLS[index], h) for index, h in reversed(path)]
        for next_cell in NEIGHBORS[cell]:
            for next_height in range(max(1, height - 1), min(MAX_HEIGHT, height + 1) + 1):
                next_state = (next_cell, next_height)
                score = (cost + abs(next_height - heights[next_cell]), length + 1)
                if next_state not in distance or score < distance[next_state]:
                    distance[next_state] = score
                    parent[next_state] = state
                    heapq.heappush(queue, (*score, next_state))
    raise RuntimeError("No relaxed route found")


def candidate(seed, route_costs):
    record = roll_map(seed)
    terrain, spawn, goal, sides, target, initially_reached, main_reachable = record
    if main_reachable or not 1 <= target <= len(sides) <= MAX_SIDE_QUESTS or len(initially_reached) == target:
        return None
    cost, path = minimum_route(terrain, spawn, goal)
    route_costs[cost] += 1
    if cost < MIN_EDITS or len({cell for cell, _ in path}) != len(path):
        return None
    repaired = terrain.copy()
    edits = []
    for (row, col), height in path:
        delta = int(height - terrain[row, col])
        if delta:
            edits.append((row, col, delta))
            repaired[row, col] = height
    reachable = floodfill_stop(repaired, spawn, goal)
    assert goal in reachable and sum(abs(e[2]) for e in edits) == cost
    if sum(cell in reachable for cell in sides) != target:
        return None
    return record, cost, edits


def generate(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output folder: {output}")
    maps = []
    seen = set()
    route_costs = Counter()
    for seed in range(START_SEED, START_SEED + MAX_TRIES):
        result = candidate(seed, route_costs)
        if result is not None:
            terrain_key = result[0][0].tobytes()
            if terrain_key not in seen:
                seen.add(terrain_key)
                maps.append((seed, *result))
        if (seed - START_SEED + 1) % 5_000 == 0:
            print(f"Checked {seed - START_SEED + 1:,} seeds; kept {len(maps)}/{MAP_COUNT} maps", flush=True)
        if len(maps) == MAP_COUNT:
            break
    print(f"Main-route edit lower bounds after the initial quest filters: {dict(sorted(route_costs.items()))}", flush=True)
    if len(maps) != MAP_COUNT:
        raise SystemExit(f"Found {len(maps)}/{MAP_COUNT} maps in {MAX_TRIES:,} seeds with a verified "
                         f"full repair and main route needing at least {MIN_EDITS} edits. No maps were written.")
    output.mkdir(parents=True, exist_ok=True)
    for map_id, (seed, record, cost, edits) in enumerate(maps, FIRST_MAP_ID):
        path = Path(save_map(output, map_id, seed, *record))
        data = json.loads(path.read_text(encoding="utf-8"))
        data["generator"] = "bulk_generate.roll_map"
        data["minimum_repair_edits"] = cost
        data["repair_witness"] = [{"row": r, "col": c, "height_delta": delta} for r, c, delta in edits]
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def verify(output):
    files = sorted(p for p in output.glob("*.json") if p.stem.isdigit())
    if len(files) != MAP_COUNT:
        raise ValueError(f"Expected {MAP_COUNT} maps, got {len(files)}")
    report = []
    seeds = set()
    terrains = set()
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        terrain = np.array(data["heightmap"], dtype=np.int32)
        assert data["id"] == int(path.stem) and data["seed"] not in seeds and terrain.tobytes() not in terrains, path
        seeds.add(data["seed"])
        terrains.add(terrain.tobytes())
        spawn, goal = tuple(data["spawn"]), tuple(data["main_quest"])
        sides = [tuple(cell) for cell in data["side_quests"]]
        target = data["requested_reachable"]
        if data.get("generator") == "bulk_generate.roll_map":
            generated, gen_spawn, gen_goal, gen_sides, gen_target, _, _ = roll_map(data["seed"])
            assert np.array_equal(terrain, generated), path
            assert (spawn, goal, sides, target) == (gen_spawn, gen_goal, gen_sides, gen_target), path
        initial = floodfill_stop(terrain, spawn, goal)
        initially_reached = [cell for cell in sides if cell in initial]
        assert goal not in initial and not data["main_reachable"], path
        assert len(initially_reached) == data["reachable_side_count"] != target, path
        assert initially_reached == [tuple(cell) for cell in data["reachable_side_quests"]], path
        assert 1 <= target <= len(sides) <= MAX_SIDE_QUESTS, path
        assert terrain.shape == (MAP_SIZE, MAP_SIZE) and np.all((1 <= terrain) & (terrain <= MAX_HEIGHT)), path
        bound, _ = minimum_route(terrain, spawn, goal)
        repaired = terrain.copy()
        raises, lowers = 0, 0
        for edit in data["repair_witness"]:
            delta = edit["height_delta"]
            repaired[edit["row"], edit["col"]] += delta
            raises += max(delta, 0)
            lowers += max(-delta, 0)
        assert np.all((1 <= repaired) & (repaired <= MAX_HEIGHT)), path
        assert MIN_EDITS <= bound == raises + lowers == data["minimum_repair_edits"], path
        final = floodfill_stop(repaired, spawn, goal)
        assert goal in final and sum(c in final for c in sides) == target, path
        report.append({"map_id": data["id"], "seed": data["seed"], "initial_main_reachable": False,
                       "side_quests_placed": len(sides), "initial_side_count": len(initially_reached),
                       "requested_side_count": target, "minimum_repair_edits": bound,
                       "witness_raises": raises, "witness_lowers": lowers})
    costs = [row["minimum_repair_edits"] for row in report]
    with (output / "repair_summary.csv").open("w", newline="", encoding="utf-8") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f"Verified {len(report)} maps in {output}: exact minimum {min(costs)}–{max(costs)} edits "
          f"(mean {np.mean(costs):.1f}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "eval_maps_2")
    parser.add_argument("--verify", action="store_true", help="recheck existing map and witness files")
    args = parser.parse_args()
    if not args.verify:
        generate(args.output)
    verify(args.output)


if __name__ == "__main__":
    main()
