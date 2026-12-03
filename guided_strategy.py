"""Warm-start PPO with train-only repair demonstrations from the game rules."""

from collections import deque

import numpy as np
import torch

from heightmap import MAX_HEIGHT
from heightmap_env import EVAL_MAP_IDS, HeightmapEnv, MAP_SIZE

Env = HeightmapEnv
CELL_COUNT = MAP_SIZE * MAP_SIZE
NEIGHBORS = tuple(
    tuple(
        r * MAP_SIZE + c
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if 0 <= r < MAP_SIZE and 0 <= c < MAP_SIZE
    )
    for row in range(MAP_SIZE)
    for col in range(MAP_SIZE)
)
PRETRAIN_EPOCHS = 10
DEMONSTRATION_STEPS = 4
ANCHOR_WEIGHT = 0.06
ANCHOR_BATCH_SIZE = 16


def _cell_index(location):
    return location[0] * MAP_SIZE + location[1]


def _quality(heights, spawn, main, side_cells, side_target, distance_to_goal):
    """Use the same breadth cutoff as floodfill_stop, including distance ties."""
    distances = [-1] * CELL_COUNT
    distances[spawn] = 0
    queue = deque([spawn])
    cutoff = 0 if spawn == main else CELL_COUNT
    nearest = distance_to_goal[spawn]
    while queue:
        cell = queue.popleft()
        distance = distances[cell]
        if distance >= cutoff:
            break
        for neighbor in NEIGHBORS[cell]:
            if distances[neighbor] < 0 and abs(heights[cell] - heights[neighbor]) <= 1:
                distances[neighbor] = distance + 1
                queue.append(neighbor)
                nearest = min(nearest, distance_to_goal[neighbor])
                if neighbor == main:
                    cutoff = distance + 1
    main_reached = distances[main] >= 0
    side_count = sum(distances[cell] >= 0 for cell in side_cells)
    side_error = abs(side_count - side_target)
    return main_reached and side_error == 0, main_reached, -nearest, -side_error


def _targets(env, mask):
    heights = env.heightmap.ravel().tolist()
    spawn = _cell_index(env.spawn)
    main = _cell_index(env.main_quest)
    sides = tuple(_cell_index(c) for c in env.side_quests)
    goal_row, goal_col = env.main_quest
    distances = tuple(
        abs(row - goal_row) + abs(col - goal_col)
        for row in range(MAP_SIZE)
        for col in range(MAP_SIZE)
    )

    def quality():
        return _quality(heights, spawn, main, sides, env.requested_side_count, distances)

    baseline = quality()
    best = baseline
    best_edit_damage = float("inf")
    targets = []
    original = env.record["heightmap"].ravel().tolist()
    for action in np.flatnonzero(mask).tolist():
        direction, cell = divmod(action, CELL_COUNT)
        old_height = heights[cell]
        heights[cell] += 1 if direction else -1
        outcome = quality()
        edit_damage = (heights[cell] - original[cell]) ** 2 - (old_height - original[cell]) ** 2
        heights[cell] = old_height
        if outcome <= baseline:
            continue
        if outcome > best or (outcome == best and edit_damage < best_edit_damage):
            best, best_edit_damage = outcome, edit_damage
            targets = [action]
        elif outcome == best and edit_damage == best_edit_damage:
            targets.append(action)
    return targets


def _augment(observation, mask, targets):
    """Geometry symmetries and vertical inversion preserve the repair labels."""
    target_mask = np.zeros(2 * CELL_COUNT, dtype=bool)
    target_mask[targets] = True
    mask = mask.reshape(2, MAP_SIZE, MAP_SIZE)
    target_mask = target_mask.reshape(mask.shape)
    for rotation in range(4):
        obs_rotated = np.rot90(observation, rotation, axes=(-2, -1))
        mask_rotated = np.rot90(mask, rotation, axes=(-2, -1))
        targets_rotated = np.rot90(target_mask, rotation, axes=(-2, -1))
        for reflect in (False, True):
            obs = np.flip(obs_rotated, -1) if reflect else obs_rotated
            legal = np.flip(mask_rotated, -1) if reflect else mask_rotated
            good = np.flip(targets_rotated, -1) if reflect else targets_rotated
            obs_inverted = obs.copy()
            obs_inverted[0] = MAX_HEIGHT + 1 - obs_inverted[0]
            obs_inverted[6] *= -1
            yield obs, legal.ravel(), good.ravel()
            yield obs_inverted, legal[::-1].ravel(), good[::-1].ravel()


def _demonstrations(records):
    if set(EVAL_MAP_IDS) & {record["id"] for record in records}:
        raise ValueError("Held-out map IDs are forbidden in demonstration generation")
    env = Env(records, fixed_order=True)
    rng = np.random.default_rng(107)
    examples = []
    seeds_used = 0
    first_action_solves = 0
    demonstrations = 0
    for _ in records:
        obs, info = env.reset()
        for edit in range(DEMONSTRATION_STEPS):
            targets = _targets(env, info["action_mask"])
            if not targets:
                break
            examples.extend(_augment(obs, info["action_mask"], targets))
            demonstrations += 1
            seeds_used += edit == 0
            obs, _, solved, truncated, info = env.step(int(rng.choice(targets)))
            first_action_solves += edit == 0 and solved
            if solved or truncated:
                break
    env.close()
    if not examples:
        raise ValueError("Could not find any improving demonstration edits")
    print(
        f"guided demos: {demonstrations} states from {seeds_used}/{len(records)} train maps; "
        f"{first_action_solves} exact one-edit solves, {len(examples)} augmented samples",
        flush=True,
    )
    return tuple(np.stack(component) for component in zip(*examples))


def _negative_log_probability(agent, batch):
    observations, legal, targets = batch
    logits = agent.masked_logits(observations, legal)
    acceptable_logits = logits.masked_fill(~targets, -torch.inf)
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(acceptable_logits, dim=1)).mean()


def prepare(agent, train_records, device):
    """Build labels and initialize the policy before counting PPO steps."""
    data = tuple(torch.from_numpy(array).to(device) for array in _demonstrations(train_records))
    agent._guided_data = data
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(107)
    size = len(data[0])
    for epoch in range(PRETRAIN_EPOCHS):
        losses = []
        for batch_ids in torch.randperm(size, generator=generator).split(64):
            batch = tuple(tensor[batch_ids.to(device)] for tensor in data)
            loss = _negative_log_probability(agent, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"guided pretraining epoch {epoch + 1}/{PRETRAIN_EPOCHS}: loss {np.mean(losses):.4f}", flush=True)


def auxiliary_loss(agent):
    """Retain a small train-only imitation signal during PPO updates."""
    data = agent._guided_data
    indices = torch.randint(len(data[0]), (ANCHOR_BATCH_SIZE,), device=data[0].device)
    return ANCHOR_WEIGHT * _negative_log_probability(agent, tuple(t[indices] for t in data))
