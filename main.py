import os
import glob
import torch
import argparse
import multiprocessing as mp

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize, VecTransposeImage

from utils.constants import *
from utils.utils import *
from evaluate import run_evaluation
from models.PPO import PPOModel
from models.DQN import DQNModel
from train import make_retro
from train.tensorboard_config import LevelStatsCallback


torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def make_env_fn(game, scenario, level_states, env_id, view, shared_scores, lock,
                fixed_level=None, state_dirs=None, full_run_prob=FULL_RUN_PROB):
    def _init():
        return make_retro(game=game, scenario=scenario, level_states=level_states,
                          env_id=env_id, view=view,
                          shared_scores=shared_scores, lock=lock,
                          fixed_level=fixed_level, state_dirs=state_dirs,
                          full_run_prob=full_run_prob)
    return _init

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--model", default="PPO")
    parser.add_argument("--scenario", default="data/input/config/scenario.json")
    parser.add_argument("--load-path", type=str, default=None,
                        help="Path to a .zip model to resume from (omit to start fresh)")
    parser.add_argument("--vecnormalize-path", type=str, default=None,
                        help="Path to the matching VecNormalize .pkl "
                             "(auto-detected next to a checkpoint .zip if omitted)")
    parser.add_argument("--buffer-size", type=int, default=50_000,
                        help="DQN replay buffer capacity (50k with 3-ch obs ~= 8.5 GB RAM)")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--levels", nargs="+", default=["YoshiIsland1"],
                        help="Level states to train on, e.g. --levels YoshiIsland1 YoshiIsland2")
    parser.add_argument("--level-mode", choices=["fixed", "adaptive"], default="fixed",
                        help="fixed: env i always plays levels[i %% n_levels] (even split); "
                             "adaptive: every reset samples a level by clear rate")
    parser.add_argument("--state-dirs", nargs="+", default=None, metavar="LEVEL=DIR",
                        help="Custom start states: a folder of .state files per level, e.g. "
                             "--state-dirs DonutPlains1=states/custom_states_donutPlains1. "
                             "Each episode of that level starts at a random state of the folder")
    parser.add_argument("--no-state-stats", action="store_true",
                        help="Don't log per-start-state clear rates to TensorBoard")
    parser.add_argument("--full-run-prob", type=float, default=FULL_RUN_PROB,
                        help="For levels with --state-dirs: chance that an episode still starts "
                             "at the normal level start")
    parser.add_argument("--eval", type=int, default=0, metavar="N",
                        help="No training: play about N episodes (split evenly over --levels) with "
                             "the policy in --load-path and print clear rates. Use --full-run-prob 1 "
                             "to evaluate full runs only")
    parser.add_argument("--deterministic", action="store_true",
                        help="With --eval: take the most likely action instead of sampling")
    parser.add_argument("--total-timesteps", type=int, default=50_000_000)
    parser.add_argument("--view", action="store_true",
                        help="Show the reward overlay window for env 0 only")
    parser.add_argument("--no-entities", action="store_true",
                        help="Observation = outlines only (1 channel), as before; "
                             "needed to resume checkpoints trained without hitbox channels")

    
    args = parser.parse_args()

    if args.eval and not args.load_path:
        parser.error("--eval needs --load-path")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Exécution de {args.model} sur le périphérique : {device.upper()}")    

    training_levels = args.levels
    fixed = args.level_mode == "fixed"
    if fixed and args.num_envs < len(training_levels):
        parser.error("--num-envs must be >= the number of --levels in fixed mode")

    state_dirs = {}
    for item in args.state_dirs or []:
        level, sep, directory = item.partition("=")
        if not sep or level not in training_levels or not os.path.isdir(directory):
            parser.error("--state-dirs entries must look like LEVEL=DIR, with LEVEL listed in "
                         f"--levels and DIR an existing folder (got {item!r})")
        state_dirs[level] = directory
    if state_dirs:
        print("Custom start states:",
              {lvl: len(glob.glob(os.path.join(d, '*.state'))) for lvl, d in state_dirs.items()},
              f"(normal level start with probability {args.full_run_prob})")

    # Level scores shared between all subprocess envs (only useful with >1 level)
    manager = shared_scores = lock = None
    if not fixed and len(training_levels) > 1:
        manager = mp.Manager()
        shared_scores = manager.dict()
        lock = manager.Lock()

    env_fns = [
        make_env_fn(args.game, args.scenario, training_levels, i,
                    view=(args.view and i == 0),
                    shared_scores=shared_scores, lock=lock, fixed_level=(training_levels[i % len(training_levels)] if fixed else None),
                    state_dirs=state_dirs, full_run_prob=args.full_run_prob)
        for i in range(args.num_envs)
    ]
    if fixed:
        print("Level assignment:",
              {i: training_levels[i % len(training_levels)] for i in range(args.num_envs)})

    # 1. Parallel subprocesses
    venv = SubprocVecEnv(env_fns, start_method="spawn")

    # 2. Stack 4 frames along the channel dimension -> (112, 128, 4 * n_channels), transposed by SB3
    venv = VecFrameStack(venv, n_stack=N_STACK)

    # 3. For DQN: transpose (H, W, C) -> (C, H, W) BEFORE VecNormalize
    # Required for compatibility between VecNormalize.get_original_obs() and DQN ReplayBuffer
    if args.model == "DQN":
        venv = VecTransposeImage(venv)

    # 3. Reward normalisation, with running statistics restored when resuming
    vecnorm_path = args.vecnormalize_path
    if vecnorm_path is None and args.load_path:
        vecnorm_path = guess_vecnormalize_path(args.load_path)

    if vecnorm_path:
        if not os.path.exists(vecnorm_path):
            raise FileNotFoundError(f"VecNormalize file not found: {vecnorm_path}")
        print(f"Restoring VecNormalize statistics from {vecnorm_path}")
        venv = VecNormalize.load(vecnorm_path, venv)
        venv.training = True
        venv.norm_reward = True
    else:
        if args.load_path:
            print("WARNING: no VecNormalize statistics found for this checkpoint; "
                  "reward normalisation restarts from scratch.")
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # 4. Model: resume if a path is given, otherwise start fresh
    if args.model == "PPO":
        model = PPOModel(args.load_path, venv, device=device).model
    elif args.model == "DQN":
        model = DQNModel(
            args.load_path,
            venv,
            buffer_size=args.buffer_size,
            device=device,
        ).model
    else:
        raise Exception(args.model + " is not a valid model.")

    if args.eval:
        run_evaluation(args, venv, training_levels, model)
        venv.close()
        if manager is not None:
            manager.shutdown()
        return

    output_dir = os.path.join("./data/output/checkpoints", args.model)
    os.makedirs(output_dir, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(CHECKPOINT_EVERY_TIMESTEPS // args.num_envs, 1),
        save_path="./data/output/checkpoints/",
        name_prefix=f"mario_{args.model.lower()}_multilevel",
        save_vecnormalize=True,
    )

    print("Starting " + args.model + " training...")
    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            log_interval=1,
            callback=CallbackList([checkpoint_callback,
                                   LevelStatsCallback(state_stats=not args.no_state_stats)]),
            tb_log_name=args.model,
            reset_num_timesteps=False if args.load_path else True,
        )
    except KeyboardInterrupt:
        print("\n[!] Interruption manuelle détectée (Ctrl+C). Sauvegarde en cours...")
    finally:
        os.makedirs(output_dir, exist_ok=True)
        model.save(os.path.join(output_dir, f"mario_{args.model.lower()}_multilevel_final"))
        venv.save(os.path.join(output_dir, f"mario_{args.model.lower()}_multilevel_final_vecnormalize.pkl"))
        print(f"[OK] Modèle et VecNormalize sauvegardés dans {output_dir}/")
        venv.close()
        if manager is not None:
            manager.shutdown()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()