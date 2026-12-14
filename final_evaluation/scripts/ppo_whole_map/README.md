PPO code copied unchanged from the `origin/muji/ppo` branch (commit 67758d5), used by
`../time_duration_gpu.py` to load `ppo_checkpoint/best_model.pt` (`WholeMapAgent` in
`ppo_train_whole_map.py`). With it, the checkpoint reproduces every saved validation PPO map exactly.
Kept in its own folder because `ppo_train.py`, `heightmap_env.py` and `path_finding.py` differ from
the repo-root files with the same names.
