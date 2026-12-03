"""Train guided PPO with a spatial actor that also sees the whole map."""

from ppo_train_guided import main
from ppo_train_whole_map import WholeMapAgent


if __name__ == "__main__":
    main(WholeMapAgent, run_label="whole-map-guided", exp_name="ppo_train_whole_map_guided")
