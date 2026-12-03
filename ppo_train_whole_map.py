"""Train PPO with a spatial actor that also sees the whole map."""

import torch
from torch import nn

from ppo_train import Agent, Args, layer_init, main


class WholeMapAgent(Agent):
    def __init__(self, envs):
        super().__init__(envs)
        # Pool to a 4x4 grid so the global summary retains coarse position information.
        self.context = nn.Sequential(
            layer_init(nn.Conv2d(32, 8, 1)),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            layer_init(nn.Linear(8 * 4 * 4, 16)),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Conv2d(48, 32, 1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 2, 1), std=0.01),
            nn.Flatten(),
        )

    def masked_logits(self, x, action_mask):
        features = self.network(x)
        context = self.context(features)[:, :, None, None]
        context = context.expand(-1, -1, features.shape[2], features.shape[3])
        logits = self.actor(torch.cat((features, context), dim=1))
        return logits.masked_fill(~action_mask, -1e8)


if __name__ == "__main__":
    defaults = Args(
        exp_name="ppo_train_whole_map",
        total_timesteps=250_000,
        num_steps=125,
        eval_every=10_000,
    )
    main(WholeMapAgent, defaults=defaults, run_label="whole-map")
