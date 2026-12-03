# PCGRL-Heightmap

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
