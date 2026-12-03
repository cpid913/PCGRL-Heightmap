# Whole-map PPO checkpoint at 120,000 steps

`agent.pt` is the original Run 2 checkpoint from `exploration/experiments/global_context`.
`test_evals.csv` and `train_evals.csv` contain the original full-run evaluation logs.
`map_split.json` lists the original training and evaluation maps.

- `evaluation/` contains the original per-map validation and confirmation CSVs, including
  the explicitly labeled final-checkpoint CSVs for comparison. The exported maps here
  are from the 120k checkpoint.
- The three comparison subfolders contain only the Whole-map PPO 120k results and map
  exports from those comparisons.
- `evaluation/sampling/` contains the greedy and sampled evaluation of the same
  checkpoint, including the ten sampled replays on map 1052.
- `evaluation/loop_diagnostics.csv` contains the 120k loop audit.
