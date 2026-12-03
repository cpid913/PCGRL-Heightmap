import gymnasium as gym
import numpy as np
from path_finding import floodfill, floodfill_stop, dijkstra_cost
from main import show_heightmap

# Heights live in [1, MAX_HEIGHT]. The observation encodes them as MAX_HEIGHT binary planes (k = 0..MAX_HEIGHT-1):
#   "thermometer": plane k is 1 where height >= k + 1  (height 3 -> 1 1 1 0 0 0 0 0)
#   "onehot":      plane k is 1 where height == k + 1  (height 3 -> 0 0 1 0 0 0 0 0)
# Checkpoints only work with the encoding they were trained with: evaluate/replay a run with the same setting.
#   "raw":         a single plane holding the integer height itself (what all runs so far were trained with)
MAX_HEIGHT = 8
HEIGHT_ENCODING = "raw"
NUM_HEIGHT_PLANES = 1 if HEIGHT_ENCODING == "raw" else MAX_HEIGHT
# Observation channel holding each cell's edit count this episode (the last channel, see PQNEnv._obs)
EDIT_COUNT_CHANNEL = NUM_HEIGHT_PLANES + 5
# A cell edited this many times in an episode is locked: both of its actions are masked and step() ignores them
MAX_EDITS_PER_CELL = 7


def encode_heights(heightmap):
    """(16, 16) ints in [1, MAX_HEIGHT] -> (NUM_HEIGHT_PLANES, 16, 16) float32 planes, per HEIGHT_ENCODING."""
    if HEIGHT_ENCODING == "raw":
        return heightmap[None].astype(np.float32)
    levels = np.arange(1, MAX_HEIGHT + 1)[:, None, None]
    if HEIGHT_ENCODING == "thermometer":
        return (heightmap[None] >= levels).astype(np.float32)
    if HEIGHT_ENCODING == "onehot":
        return (heightmap[None] == levels).astype(np.float32)
    raise ValueError(f"unknown HEIGHT_ENCODING {HEIGHT_ENCODING!r}")


def heights_from_obs(obs):
    """Inverse of encode_heights, for a batch: (B, C, 16, 16) obs (numpy or torch) -> (B, 16, 16) integer heights.
    Anything that needs heights from an observation (e.g. the action mask) should go through this."""
    # Only the height planes: the channels after them (spawn, quests, demand_diff, exploration) must not leak in
    planes = obs[:, :NUM_HEIGHT_PLANES]
    if HEIGHT_ENCODING == "raw":
        h = planes[:, 0]
        return h.round().long() if hasattr(h, "long") else np.rint(h).astype(int)
    if HEIGHT_ENCODING == "onehot":
        return planes.argmax(1) + 1
    # thermometer: height = number of planes that are on
    h = planes.sum(1)
    return h.round().long() if hasattr(h, "long") else np.rint(h).astype(int)

def augment_map(m, k, flip):
    """Return a copy of map dict m rotated by k * 90 degrees (np.rot90 direction) and then, if flip,
    mirrored left-right. Heightmap and every quest coordinate are moved together. Reachability uses
    4-neighbour moves with a symmetric height rule, so it (and main_reached) is unchanged."""
    n = m["heightmap"].shape[0]

    def move(cell):
        r, c = cell
        for _ in range(k):
            r, c = n - 1 - c, r   # np.rot90: new[i, j] = old[j, n-1-i]
        if flip:
            c = n - 1 - c         # np.fliplr: new[i, j] = old[i, n-1-j]
        return (r, c)

    h = np.rot90(m["heightmap"], k)
    if flip:
        h = np.fliplr(h)
    out = dict(m)
    out["heightmap"] = np.ascontiguousarray(h)
    out["spawn"] = move(m["spawn"])
    out["main_quest"] = move(m["main_quest"])
    out["side_quests"] = [move(cell) for cell in m["side_quests"]]
    return out


'''
Environment class for pqn (written based on a template code generated from Claude)
Used Claude for debugging
'''
class PQNEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, maps, max_steps=500, augment=False, resample_demand=False):
        super().__init__()
        self.maps = maps
        # Training-time augmentation (leave both off for evaluation so eval maps are seen as saved):
        #   augment:         apply a random rotation/flip (one of the 8 square symmetries) to each episode's map
        #   resample_demand: draw a new side quest target in [0, len(side_quests)] each episode
        self.augment = augment
        self.resample_demand = resample_demand
        # self.observation_space = gym.spaces.Box(low=-5, high=5, shape=(MAX_HEIGHT + 5, 16, 16), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-5, high=8, shape=(NUM_HEIGHT_PLANES + 6, 16, 16), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(512)
        self.max_steps = max_steps
        self.t = 0

    '''
    Observation includes: current heightmap (MAX_HEIGHT binary planes, see HEIGHT_ENCODING), location of the spawn, location of the main quest, location of the side quests, exploration area, signed side quest demand difference
    and edit direction (+1 where the cell's last effective edit this episode was a raise, -1 a lower, 0 untouched)
    '''
    def _obs(self):
        rest = np.array([self.mask_spawn, self.mask_main_quest, self.mask_side_quests, self.exploration_area, self.demand_diff, self.edit_dir], dtype=np.float32)
        return np.concatenate([encode_heights(self.current_heightmap), rest], axis=0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # options={"map_idx": i} picks a specific map (used for evaluation); otherwise pick at random
        if options is not None and "map_idx" in options:
            idx = options["map_idx"]
        else:
            idx = self.np_random.integers(len(self.maps))
        self.current_map = self.maps[idx].copy()
        if self.augment:
            self.current_map = augment_map(self.current_map, int(self.np_random.integers(4)), bool(self.np_random.integers(2)))
        if self.resample_demand:
            self.current_map["demand"] = int(self.np_random.integers(len(self.current_map["side_quests"]) + 1))
        # Store initial map for fianl comparison purpose
        # Copy the heightmap so step() edits don't overwrite the original loaded map
        self.current_heightmap = self.current_map["heightmap"].copy()
        self.initial_heightmap = self.current_heightmap.copy()
        self.spawn = self.current_map["spawn"]
        self.main_quest = self.current_map["main_quest"]
        self.side_quests = self.current_map["side_quests"]

        visited = floodfill_stop(self.current_heightmap, self.spawn, self.main_quest)

        mask_spawn = np.zeros_like(self.current_heightmap, dtype=np.float32)
        mask_spawn[self.spawn[0], self.spawn[1]] = 1
        self.mask_spawn = mask_spawn

        mask_main_quest = np.zeros_like(self.current_heightmap, dtype=np.float32)
        if self.main_quest not in visited:
            mask_main_quest[self.main_quest[0], self.main_quest[1]] = -1
        else:
            mask_main_quest[self.main_quest[0], self.main_quest[1]] = 1

        self.mask_main_quest = mask_main_quest

        mask_side_quests = np.zeros_like(self.current_heightmap, dtype=np.float32)
        # if len(self.current_map["side_quests"]) > 0:
        #     xs, ys = zip(*self.current_map["side_quests"])
        #     mask_side_quests[list(xs), list(ys)] = 1
        for s in self.side_quests:
            if s not in visited:
                mask_side_quests[s[0], s[1]] = -1
            else:
                mask_side_quests[s[0], s[1]] = 1
        self.mask_side_quests = mask_side_quests

        self.target_side_quests = self.current_map["demand"]
        self.t = 0

        exploration_area = np.zeros_like(self.current_heightmap, dtype=np.float32)
        xs, ys = zip(*visited)
        exploration_area[list(xs), list(ys)] = 1
        self.exploration_area = exploration_area
        self.initial_visited = visited
        reached_sides = [cell for cell in self.side_quests if cell in visited]
        diff_side = abs(self.target_side_quests - len(reached_sides))
        self.current_diff_side_quests = diff_side
        self.current_main_reachable = self.current_map["main_reached"]
        # Signed, same as in step(): > 0 means more side quests still need to become reachable
        self.demand_diff = np.full((16, 16), self.target_side_quests - len(reached_sides))
        self.demand = np.full((16, 16), self.target_side_quests)
        # No cell has been edited yet this episode
        self.edit_dir = np.zeros_like(self.current_heightmap, dtype=np.float32)
        # d = dijkstra_cost(self.current_heightmap, self.spawn, self.main_quest, visited)
        # self.last_score = -1 * d - 0.5 * diff_side
        return self._obs(), {"map_idx": int(idx)}

    def step(self, action):
        # Each action in [0, 255] will add one height to the corresponding location, and each action in [256, 512] will lower one height to the corresponding location
        # The height must be within [1, MAX_HEIGHT]. An invalid action will not change the map.
        if self.edit_dir[action % 256 // 16, action % 16] >= MAX_EDITS_PER_CELL:
            # Locked cell (the action mask never picks this): no edit, and the count stays at the limit
            r = c = None
        elif action <= 255:
            r, c = action // 16, action % 16
            if self.current_heightmap[r][c] < MAX_HEIGHT:
                self.current_heightmap[r][c] += 1
        else:
            r, c = (action - 256) // 16, (action - 256) % 16
            if self.current_heightmap[r][c] > 1:
                self.current_heightmap[r][c] -= 1
        # Increment edit count
        if r is not None:
            self.edit_dir[r, c] += 1
        self.t += 1

        visited = floodfill_stop(self.current_heightmap, self.spawn, self.main_quest)
        # Update exploration area
        exploration_area = np.zeros_like(self.current_heightmap, dtype=np.float32)
        xs, ys = zip(*visited)
        exploration_area[list(xs), list(ys)] = 1
        self.exploration_area = exploration_area

        reached_sides = [cell for cell in self.side_quests if cell in visited]
        main_reachable = float(self.main_quest in visited)
        diff_side = abs(self.target_side_quests - len(reached_sides))
        self.demand_diff = np.full((16, 16), self.target_side_quests - len(reached_sides))
        # Start calculating reward
        # Small penalty at each step to encourage fewer steps
        # if not main_reachable:
        #     score = -1 * dijkstra_cost(self.current_heightmap, self.spawn, self.main_quest, visited) - 0.5 * diff_side
        # else:
        #     score = - 0.5 * diff_side
        # reward = score - self.last_score - 0.1
        # if main_reachable != self.current_main_reachable:
        #     reward += 10 if main_reachable else 0
        #     self.current_main_reachable = main_reachable
        # self.last_score = score
        reward = -0.1

        # Reward if the number of side quests is closer to the target, penalize if the number of side quests is farther than the target
        reward += (self.current_diff_side_quests - diff_side)
        self.current_diff_side_quests = diff_side

        for s in self.side_quests:
            self.mask_side_quests[s[0], s[1]] = 1 if s in visited else -1

        # Reward if the current action made main quest reachable, penalize if the current action made main quest unreachable
        if main_reachable != self.current_main_reachable:
            if main_reachable:
                reward += 10
                self.mask_main_quest[self.main_quest[0], self.main_quest[1]] = 1
            else:
                self.mask_main_quest[self.main_quest[0], self.main_quest[1]] = -1
                reward -= 10
            self.current_main_reachable = main_reachable

        terminated = (abs(self.target_side_quests - len(reached_sides)) == 0) and (self.main_quest in visited)
        if terminated:
            reward += 10
        truncated = self.t >= self.max_steps

        info = {
            "main_reachable": bool(main_reachable),
            "side_reached": len(reached_sides),
            "side_target": self.target_side_quests,
        }

        return self._obs(), reward, terminated, truncated, info