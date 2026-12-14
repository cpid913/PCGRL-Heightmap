*Following documentation is AI generated*

# PCGRL-Heightmap

This project edits game terrain around fixed quest locations. It starts with a 16 × 16 heightmap generated from Perlin noise, a spawn point, a main quest, and several side quests. The goal is to open a route to the main quest while making exactly the requested number of side quests reachable within the same move budget as the shortest route to the main quest.

Each edit raises or lowers one cell by one block. Players can move between orthogonally adjacent cells whose heights differ by at most one block. After an edit, a flood fill from spawn checks which locations are reachable. When the main quest is reachable, the side-quest count uses all cells reached by the layer where the flood fill first reaches the main quest. The paper compares two reinforcement learning agents, PPO and PQN, against greedy search with a limit of 500 edit steps per attempt.

[![Method diagram showing terrain generation, quest placement, and the reinforcement learning edit loop](docs/method_diagram.png)](method_diagram.pdf)

[Open the method diagram as a PDF](method_diagram.pdf)

## Before and after editing

![Test map 10001 before editing and after whole-map PPO editing](docs/reachable_area_before_after.png)

Both panels show test map 10001 and use the same elevation scale and quest locations. The outlined cells show the area used to count side quests. Whole-map PPO made the main quest reachable and matched the target of three side quests on this map. [Original map data](final_evaluation/test/maps/original_maps/10001.json) · [Edited map data](final_evaluation/test/maps/ppo_output_maps/10001.json)

## Run the map browser

From the repository root on `main`, use Python 3.13 with a virtual environment. The commands below use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe map_browser.py
```

The browser opens the maps already in `maps/`. Use the left and right arrow keys to navigate, **A** to toggle the 12-map view, and **N** to reload the maps from disk. For exported maps that include their original terrain, press **B** to switch between the original and edited versions. On macOS or Linux, use `.venv/bin/python` in place of the PowerShell Python path.

To open the saved PPO test maps in the browser, pass their folder as an argument.

```powershell
.\.venv\Scripts\python.exe map_browser.py final_evaluation/test/maps/ppo_output_maps
```

Run `main.py` to generate one example and inspect its pathfinding output. To append five maps with an initially unreachable main quest, run the following command. The optional `--fresh` flag replaces the numbered JSON files in `maps/`.

```powershell
.\.venv\Scripts\python.exe bulk_generate.py --count 5
```

## Project structure

| Path | What it contains |
| --- | --- |
| `heightmap.py` | Perlin noise and heightmap generation |
| `quest_placement.py` | Spawn and quest placement |
| `path_finding.py` | Movement rules, A* search, and flood fill |
| `main.py`, `map_browser.py` | Single-map demo and interactive map browser |
| `bulk_generate.py`, `maps/` | Batch generator and 100 example maps |
| `env.py`, `heightmap_env.py` | Terrain-editing environments |
| `ppo_train.py`, `pqn.py`, `greedy_search.py` | PPO and PQN training entry points and the greedy baseline |
| `ppo_checkpoint/`, `pqn_checkpoints/` | Saved policies and evaluation logs |
| `final_evaluation/` | Evaluation scripts, original and edited maps, and saved results |
| `method_diagram.pdf`, `docs/` | Method diagram and README images |

## Browse or rerun the paper evaluation

The following commands rebuild results from the saved test outputs. They write tables or plots under `final_evaluation/test/results/`. The quest accuracy script reads `model_name` from the root `.env` file. Its supported values are `ppo`, `pqn`, and `brute` for greedy search.

```powershell
.\.venv\Scripts\python.exe final_evaluation/scripts/main_and_sidequest.py --split test
.\.venv\Scripts\python.exe final_evaluation/scripts/expressive_range.py --split test
.\.venv\Scripts\python.exe final_evaluation/scripts/terrain_preservation.py --split test --common-main
```

On the 100 held-out test maps, greedy search met both quest requirements on **97** maps, whole-map PPO on **56**, and PQN on **28**. The matched terrain comparison uses the **25** maps where all three methods reached the main quest.

- [Test inputs and edited maps](final_evaluation/test/maps)
- [Saved plots and per-map results](final_evaluation/test/results/combined_results)
- [Whole-map PPO checkpoint and training logs](ppo_checkpoint)
- [Whole-map PPO implementation used with the saved checkpoint](final_evaluation/scripts/ppo_whole_map)
- [PQN checkpoints](pqn_checkpoints)

## Final evaluation

`final_evaluation/validation` contains the original 20 evaluation maps listed in
the root `eval_maps.json`. `final_evaluation/test` contains 100 newly generated
maps listed in its own `eval_maps.json`. Each split stores source maps in
`maps/original_maps`, edited maps in the model's output folder under `maps`,
and summaries and plots under `results`.

Set `model_name` in the root `.env` and run the shared accuracy script for the
desired split. The default is validation.

```powershell
python final_evaluation/scripts/main_and_sidequest.py --split validation
python final_evaluation/scripts/main_and_sidequest.py --split test
```

To export a PQN checkpoint's test maps, set both its input and output folders.

```powershell
python evaluate_pqn.py <run_dir> --model best_model.pt --maps-dir final_evaluation/test/maps/original_maps --save-maps-dir final_evaluation/test/maps/pqn_output_maps
```
