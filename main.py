
import argparse
import json
from dataclasses import replace
from config import Config
from examples.coordination_env import CoordinationEnv
from trainer import MagicMask

def main():
    parser = argparse.ArgumentParser(description="MAGIC-MASK toy example")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
   
    cfg = replace(Config(), seed=args.seed, tau_high=.45, delta_coord=.01,
                  proximity_interval=3)
    trainer = MagicMask(CoordinationEnv(), cfg)
    for ep in range(args.episodes):
        report = trainer.train_episode()
        print(json.dumps({"episode": ep+1, **report}, sort_keys=True))

if __name__ == "__main__":
    main()
