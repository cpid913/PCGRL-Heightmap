"""Replay the final whole-map PPO checkpoint and save one 3D frame per edit.

Run with: python final_evaluation/scripts/ppo_replay_gif.py [map_id] [--split test|validation]
"""

import argparse
import json
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyvista as pv
import torch
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

# Use the same environment and agent as the final evaluation benchmark.
SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
EVALUATION = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS / "ppo_whole_map"))
sys.path.insert(1, str(ROOT))

from heightmap_env import HeightmapEnv, MAP_SIZE, load_maps
from heightmap import MAX_HEIGHT
from map_browser import LEGEND, add_heightmap, aim_camera
from ppo_train_whole_map import WholeMapAgent


WINDOW_SIZE = (1000, 820)
RAISE_COLOR = "#007b66"
LOWER_COLOR = "#6842c4"


@cache
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


def add_edit_marker(plotter, cell, before, after, roof):
    row, col = cell
    color = RAISE_COLOR if after > before else LOWER_COLOR
    low, high = sorted((before, after))
    # Outline the voxel that was added or removed and point to it from above.
    edited_voxel = pv.Box(bounds=(row, row + 1, col, col + 1, low + 0.02, high + 0.03))
    plotter.add_mesh(edited_voxel.extract_all_edges(), color=color, line_width=4, lighting=False)
    x, y = row + 0.5, col + 0.5
    plotter.add_mesh(pv.Line((x, y, high), (x, y, roof - 0.32)), color=color, line_width=3)
    pointer = pv.Cone(center=(x, y, roof), direction=(0, 0, -1), height=0.64, radius=0.25)
    plotter.add_mesh(pointer, color=color, lighting=False)


def render_frame(plotter, env, camera_heightmap, final_edit, edit, ended):
    plotter.clear()
    plotter.enable_lightkit()
    add_heightmap(plotter, {
        "heightmap": env.heightmap,
        "visited": env.reachable_cells,
        "spawn": env.spawn,
        "main_quest": env.main_quest,
        "side_quests": env.side_quests,
        "reached_sides": env.side_quests_reached,
    }, font_size=None, height_reference=MAX_HEIGHT)

    if edit is None:
        action_text = "Starting terrain"
    else:
        cell, before = edit
        row, col = cell
        after = int(env.heightmap[cell])
        direction = "Raise" if after > before else "Lower"
        action_text = f"{direction} row {row + 1}, column {col + 1}. Height {before} to {after}"
        add_edit_marker(plotter, cell, before, after, roof=MAX_HEIGHT + 2.0)

    aim_camera(plotter, camera_heightmap)
    plotter.render()
    image = Image.fromarray(plotter.screenshot(return_img=True))
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size, bold=False, anchor="lt"):
        draw.text((x, y), value, font=font(size, bold), fill="black", anchor=anchor)

    label(28, 24, "Whole-map PPO replay", 30, bold=True)
    label(28, 65, action_text, 16)
    label(972, 28, f"Edit {env.edits_made:02d} / {final_edit}", 22, bold=True, anchor="rt")
    main = "reachable" if env.main_reached else "blocked"
    label(972, 63, f"Main quest {main}", 16, anchor="rt")
    side_status = f"{env.side_count} of {len(env.side_quests)} side quests reachable"
    label(972, 88, f"{side_status}  /  Target {env.requested_side_count}", 16, anchor="rt")
    if ended:
        status = "SOLVED" if env.is_solved() else "EDIT LIMIT REACHED"
        label(972, 117, status, 18, bold=True, anchor="rt")

    label(28, 790, f"{len(env.reachable_cells)} reachable cells  /  "
          f"{env.raise_edits} raises  /  {env.lower_edits} lowers", 15)

    for index, (name, color, shape) in enumerate(LEGEND):
        y = 625 + index * 28
        marker = (781, y - 5, 791, y + 5)
        if shape == "circle":
            draw.ellipse(marker, fill=color)
        else:
            draw.rectangle(marker, fill=color)
        label(801, y, name, 16, anchor="lm")
    return image.quantize(colors=256, dither=Image.Dither.NONE)


def capture_frames(env, actions):
    env.reset()
    total = len(actions)
    edit_duration = 280 if total <= 60 else 160
    camera_heightmap = np.full_like(env.heightmap, MAX_HEIGHT)
    previous_quests = (env.main_reached, tuple(env.side_quests_reached))
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    try:
        frames = [render_frame(plotter, env, camera_heightmap, total, None, ended=False)]
        durations = [1700]
        for step, action in enumerate(actions, start=1):
            cell = divmod(action % (MAP_SIZE * MAP_SIZE), MAP_SIZE)
            before = int(env.heightmap[cell])
            env.step(action)
            quests = (env.main_reached, tuple(env.side_quests_reached))
            changed = quests != previous_quests
            ended = step == total
            frames.append(render_frame(plotter, env, camera_heightmap, total, (cell, before), ended))
            durations.append(3000 if ended else 850 if changed else edit_duration)
            previous_quests = quests
        return frames, durations
    finally:
        plotter.close()


@torch.inference_mode()
def replay(map_id, dataset):
    maps = dataset / "maps"
    records = {record["id"]: record for record in load_maps(maps / "original_maps")}
    if map_id not in records:
        raise SystemExit(f"Map {map_id} is missing from the final {dataset.name} maps.")
    env = HeightmapEnv([records[map_id]], fixed_order=True)
    agent = WholeMapAgent(SimpleNamespace(single_observation_space=env.observation_space))
    checkpoint = ROOT / "ppo_checkpoint" / "best_model.pt"
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    agent.eval()

    observation, info = env.reset()
    actions = []
    while True:
        obs = torch.from_numpy(observation[None])
        mask = torch.from_numpy(info["action_mask"][None])
        action = agent.masked_logits(obs, mask).argmax(dim=1).item()
        actions.append(action)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    saved = json.loads((maps / "ppo_output_maps" / f"{map_id}.json").read_text(encoding="utf-8"))
    if (
        not np.array_equal(env.heightmap, saved["heightmap"])
        or env.edits_made != saved["edits"]
        or env.raise_edits != saved["raise_edits"]
        or env.lower_edits != saved["lower_edits"]
        or env.is_solved() != saved["solved"]
        or env.main_reached != saved["main_reachable"]
        or env.side_quests_reached != [tuple(cell) for cell in saved["reachable_side_quests"]]
    ):
        raise SystemExit(f"The checkpoint replay did not reproduce the saved PPO result for map {map_id}.")

    frames, durations = capture_frames(env, actions)
    return frames, durations, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_id", type=int, nargs="?", default=10090)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = EVALUATION / args.split
    output = args.output or dataset / "results" / "ppo_results" / f"ppo_replay_{args.map_id}_3d.gif"
    torch.set_num_threads(1)
    frames, durations, env = replay(args.map_id, dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {len(frames)} frames for {env.edits_made} edits to {output}")


if __name__ == "__main__":
    main()
