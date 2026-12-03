import json
import os

import gymnasium as gym
import numpy as np

from heightmap import MAX_HEIGHT
from path_finding import floodfill_stop, heuristic

MAP_SIZE = 16
MAX_EDITS = 500
STEP_COST = 0.1
TERRAIN_PRESERVATION_WEIGHT = 0.15
MAIN_QUEST_PROGRESS_WEIGHT = 0.5  # per tile closer in Manhattan distance
MAIN_QUEST_REWARD = 10.0  # connecting the main quest, or losing it, is worth this much
SUCCESS_BONUS = 10.0  # paid once on the edit that solves the map

# Current map dataset and its fixed held-out IDs for PPO.
PPO_MAPS_FOLDER = "maps"
EVAL_MAP_IDS = (159, 109, 129, 101, 173, 154, 111, 127, 117, 164, 162, 188, 191, 114, 115, 143, 157, 197, 195, 169)

LOWER = 0
RAISE = 1


'''
Reads every numbered json map in the folder, in id order.
Maps asking for more side quests than were placed can never be solved, so they are skipped.
'''
def load_maps(folder):
    records = []
    skipped = 0
    for name in os.listdir(folder):
        if not (name.endswith(".json") and name[:-5].isdigit()):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            raw = json.load(f)

        if raw["requested_reachable"] > len(raw["side_quests"]):
            skipped += 1
            continue

        records.append({
            "id": raw["id"],
            "seed": raw["seed"],
            "heightmap": np.array(raw["heightmap"], dtype=np.int32),
            "spawn": tuple(raw["spawn"]),
            "main_quest": tuple(raw["main_quest"]),
            "side_quests": [tuple(cell) for cell in raw["side_quests"]],
            "requested_side_count": raw["requested_reachable"],
            # Saved by the generator with the plain flood fill, same value PQN starts from
            "saved_main_reached": bool(raw["main_reachable"]),
        })
    records.sort(key=lambda record: record["id"])
    if skipped:
        print(f"skipped {skipped} maps that ask for more side quests than were placed")
    return records


def split_maps(records):
    """Hold out EVAL_MAP_IDS for every run; use all remaining records for training."""
    records_by_id = {record["id"]: record for record in records}
    if len(records_by_id) != len(records):
        raise ValueError("Map records must have unique IDs")
    missing = [map_id for map_id in EVAL_MAP_IDS if map_id not in records_by_id]
    if missing:
        raise ValueError(f"Fixed evaluation maps are missing or were filtered out: {missing}")
    test_records = [records_by_id[map_id] for map_id in EVAL_MAP_IDS]
    train_records = [record for record in records if record["id"] not in EVAL_MAP_IDS]
    if not train_records:
        raise ValueError("No training maps remain after holding out the fixed evaluation maps")
    return train_records, test_records


class HeightmapEnv(gym.Env):
    '''
    The agent raises or lowers one column per step.
    Action a: direction = a // 256 (0 lower, 1 raise), cell = a % 256, row, col = divmod(cell, 16).
    Done when the main quest is reachable and exactly the requested number of side quests are.
    '''

    def __init__(self, records, fixed_order=False):
        self.records = records
        # Evaluation walks the maps in order instead of picking them at random
        self.fixed_order = fixed_order
        self.next_record_index = 0

        self.action_space = gym.spaces.Discrete(2 * MAP_SIZE * MAP_SIZE)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (7, MAP_SIZE, MAP_SIZE), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.fixed_order:
            self.record = self.records[self.next_record_index % len(self.records)]
            self.next_record_index += 1
        else:
            self.record = self.records[self.np_random.integers(len(self.records))]

        self.heightmap = self.record["heightmap"].copy()
        self.spawn = self.record["spawn"]
        self.main_quest = self.record["main_quest"]
        self.side_quests = self.record["side_quests"]
        self.requested_side_count = self.record["requested_side_count"]
        self.edits_made = 0
        self.raise_edits = 0
        self.lower_edits = 0

        self.update_reachability()
        self.start_side_count = self.side_count
        # PQN starts this from the flag stored in the json, not from floodfill_stop
        self.main_reward_tracker = self.record["saved_main_reached"]
        return self.observation(), self.info()

    def step(self, action):
        direction, cell = divmod(int(action), MAP_SIZE * MAP_SIZE)
        row, col = divmod(cell, MAP_SIZE)
        change = 1 if direction == RAISE else -1
        original_height = int(self.record["heightmap"][row, col])
        old_height = int(self.heightmap[row, col])
        new_height = self._edited_height(row, col, old_height, change)
        self.heightmap[row, col] = new_height
        self.edits_made += 1
        if new_height > old_height:
            self.raise_edits += 1
        elif new_height < old_height:
            self.lower_edits += 1

        side_miss_before = abs(self.side_count - self.requested_side_count)
        main_before = self.main_reward_tracker
        distance_before = self.main_quest_distance
        self.update_reachability()
        side_miss_after = abs(self.side_count - self.requested_side_count)

        # Reaching too many side quests is punished the same as reaching too few
        reward = (side_miss_before - side_miss_after) - STEP_COST
        reward += MAIN_QUEST_PROGRESS_WEIGHT * (distance_before - self.main_quest_distance)
        # Charge the increase in squared deviation, or refund it when restoring terrain.
        deviation_change = (new_height - original_height) ** 2 - (old_height - original_height) ** 2
        reward -= TERRAIN_PRESERVATION_WEIGHT * deviation_change
        if self.main_reached != main_before:
            reward += MAIN_QUEST_REWARD if self.main_reached else -MAIN_QUEST_REWARD
            self.main_reward_tracker = self.main_reached

        solved = self.is_solved()
        if solved:
            reward += SUCCESS_BONUS
        out_of_edits = self.edits_made >= MAX_EDITS and not solved
        return self.observation(), float(reward), solved, out_of_edits, self.info()

    def _edited_height(self, row, col, old_height, change):
        return int(np.clip(old_height + change, 1, MAX_HEIGHT))

    def update_reachability(self):
        # Spreads out from spawn and stops at the step it reaches the main quest,
        # so a side quest counts only if the player gets there no later than the main quest
        self.reachable_cells = floodfill_stop(self.heightmap, self.spawn, self.main_quest)
        self.side_quests_reached = [cell for cell in self.side_quests if cell in self.reachable_cells]
        self.side_count = len(self.side_quests_reached)
        self.main_reached = self.main_quest in self.reachable_cells
        self.main_quest_distance = 0 if self.main_reached else min(
            heuristic(cell, self.main_quest) for cell in self.reachable_cells
        )

    def is_solved(self):
        return self.main_reached and self.side_count == self.requested_side_count

    def observation(self):
        # Five baseline planes, current reachability, and signed change from the original terrain.
        # Reachability is already updated on reset and after every edit; reuse it here.
        planes = np.zeros(self.observation_space.shape, dtype=np.float32)
        planes[0] = self.heightmap
        planes[1][self.spawn] = 1.0
        planes[2][self.main_quest] = 1.0
        for cell in self.side_quests:
            planes[3][cell] = 1.0
        planes[4][:] = self.requested_side_count
        for cell in self.reachable_cells:
            planes[5][cell] = 1.0
        # Zero means untouched/restored, negative means lowered, positive means raised.
        planes[6] = self.heightmap - self.record["heightmap"]
        return planes

    def action_mask(self):
        # Heights stay inside 1..MAX_HEIGHT, so a column at the floor cannot go lower and one at the top cannot go higher
        can_lower = (self.heightmap > 1).ravel()
        can_raise = (self.heightmap < MAX_HEIGHT).ravel()
        return np.concatenate([can_lower, can_raise])

    def info(self):
        return {
            "action_mask": self.action_mask(),
            "success": self.is_solved(),
            "side_count": self.side_count,
            "requested_side_count": self.requested_side_count,
            "main_reached": self.main_reached,
            "edits_made": self.edits_made,
            "raise_edits": self.raise_edits,
            "lower_edits": self.lower_edits,
            "map_id": self.record["id"],
        }
