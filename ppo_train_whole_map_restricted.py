"""Train Whole-map PPO with an eight-edit limit per cell per episode."""

import gymnasium as gym
import numpy as np

from heightmap_env import MAP_SIZE, HeightmapEnv
from ppo_train import Args, main
from ppo_train_whole_map import WholeMapAgent


MAX_EDITS_PER_CELL = 8
EDIT_COUNT_CHANNEL = 7


class RestrictedHeightmapEnv(HeightmapEnv):
    """Expose each cell's edit count and lock both directions at the limit."""

    def __init__(self, records, fixed_order=False):
        super().__init__(records, fixed_order=fixed_order)
        space = self.observation_space
        count_low = np.zeros((1, MAP_SIZE, MAP_SIZE), dtype=np.float32)
        count_high = np.full_like(count_low, MAX_EDITS_PER_CELL)
        self.observation_space = gym.spaces.Box(
            low=np.concatenate((space.low, count_low)),
            high=np.concatenate((space.high, count_high)),
            dtype=np.float32,
        )
        self.edit_counts = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        self.edit_counts.fill(0)
        return super().reset(seed=seed, options=options)

    def observation(self):
        planes = super().observation()
        planes[EDIT_COUNT_CHANNEL] = self.edit_counts
        return planes

    def action_mask(self):
        unlocked = (self.edit_counts < MAX_EDITS_PER_CELL).ravel()
        lower, raise_ = super().action_mask().reshape(2, -1)
        return np.concatenate((lower & unlocked, raise_ & unlocked))

    def _edited_height(self, row, col, old_height, change):
        if self.edit_counts[row, col] >= MAX_EDITS_PER_CELL:
            return old_height
        new_height = super()._edited_height(row, col, old_height, change)
        if new_height != old_height:
            self.edit_counts[row, col] += 1
        return new_height


if __name__ == "__main__":
    defaults = Args(
        exp_name="ppo_train_whole_map_restricted",
        total_timesteps=250_000,
        num_steps=125,
        eval_every=10_000,
    )
    main(WholeMapAgent, defaults=defaults, run_label="whole-map-restricted", env_class=RestrictedHeightmapEnv)
