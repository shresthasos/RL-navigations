
# import argparse
# import os
# import glob
# import time

# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
# from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# from env import TurtleBotEnv

# def make_env(rank: int, render: bool = False):
#     def _init():
#         return TurtleBotEnv(render=render)
#     return _init

# def get_latest_checkpoint(path: str = "coef0/checkpoints/"):
#     pattern = os.path.join(path, "turtlebot_ppo_*_steps.zip")
#     checkpoints = glob.glob(pattern)
#     if not checkpoints:
#         return None
#     checkpoints.sort(key=lambda f: int(f.split("_steps")[0].split("_")[-1]))
#     return checkpoints[-1]


# def train(n_envs: int = 8, render_one: bool = False, total_steps: int = 100_000):

#     # Create log / checkpoint directories
#     os.makedirs("coef0/logs/monitor",     exist_ok=True)
#     os.makedirs("coef0/logs/eval",        exist_ok=True)
#     os.makedirs("coef0/logs/tensorboard", exist_ok=True)
#     os.makedirs("coef0/checkpoints/best", exist_ok=True)

   
#     env_fns = [
#         make_env(rank=i, render=(render_one and i == 0))
#         for i in range(n_envs)
#     ]
#     train_env = SubprocVecEnv(env_fns)
#     train_env = VecMonitor(train_env, filename="coef0/logs/monitor/train")

#     eval_env = DummyVecEnv([make_env(rank=0, render=False)])
#     eval_env = VecMonitor(eval_env)

#     checkpoint_cb = CheckpointCallback(
#         save_freq=10_000,              # save every 5k steps
#         save_path="coef0/checkpoints/",
#         name_prefix="turtlebot_ppo",
#         verbose=1,
#     )
#     eval_cb = EvalCallback(
#         eval_env,
#         best_model_save_path="coef0/checkpoints/best/",
#         log_path="coef0/logs/eval/",
#         eval_freq=20_000,
#         n_eval_episodes=5,
#         deterministic=True,
#         verbose=1,
#     )

#     latest = get_latest_checkpoint()

#     if latest:
#         print(f"\nResuming from checkpoint: {latest}\n")
#         model = PPO.load(
#             latest,
#             env=train_env,
#             device="auto",
#             # Pass these so SB3 doesn't complain about mismatched hyperparams
#             custom_objects={
#                 "learning_rate": 3e-4,
#                 "clip_range":    0.2,
#                 "ent_coef":0.004
#             },
#         )
#         model.set_env(train_env)
#         reset_num_timesteps = False    # keep step count from checkpoint

#     else:
#         print("\nNo checkpoint found — starting fresh\n")
#         model = PPO(
#             "MlpPolicy",
#             train_env,
#             n_steps=2048,
#             batch_size=512,
#             n_epochs=10,
#             learning_rate=3e-4,
#             gamma=0.99,
#             gae_lambda=0.95,
#             clip_range=0.2,
#             ent_coef=0.004,
#             verbose=1,
#             tensorboard_log="coef0/logs/tensorboard/",
#             device="auto",
#         )
#         reset_num_timesteps = True     # start from step 0


#     print(f"Training: {n_envs} envs  |  target: {total_steps:,} steps\n")

#     model.learn(
#         total_timesteps=total_steps,
#         callback=[checkpoint_cb, eval_cb],
#         reset_num_timesteps=reset_num_timesteps,
#         progress_bar=True,
#     )

#     model.save("coef0/turtlebot_final")
#     print("\nSaved: coef0/turtlebot_final.zip")

#     train_env.close()
#     eval_env.close()



# def evaluate(model_path: str = "coef0/checkpoints/best/best_model", n_episodes: int = 10):

#     POLICY_HZ = 100

#     env   = TurtleBotEnv(render=True)
#     model = PPO.load(model_path, env=env)

#     print(f"\nEvaluating: {model_path}  |  {n_episodes} episodes\n")

#     try:
#         for ep in range(n_episodes):
#             obs, _    = env.reset()
#             ep_reward = 0.0
#             steps     = 0
#             done      = False

#             while not done:
#                 action, _ = model.predict(obs, deterministic=True)
#                 obs, reward, terminated, truncated, _ = env.step(action)
#                 ep_reward += reward
#                 steps     += 1
#                 done       = terminated or truncated
#                 time.sleep(1.0 / POLICY_HZ)

#             if terminated and ep_reward > 0:
#                 result = "GOAL"
#             elif terminated:
#                 result = "COLLISION"
#             else:
#                 result = "TIMEOUT"

#             print(f"Episode {ep+1:02d}: {result:10s}  steps={steps:5d}  reward={ep_reward:.2f}")

#     finally:
#         env.close()




# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="TurtleBot3 PPO trainer")

#     parser.add_argument("--envs",   type=int,  default=8,
#                         help="Number of parallel training envs (default: 8)")
#     parser.add_argument("--steps",  type=int,  default=3000_000,
#                         help="Total training timesteps (default: 3000_000)")
#     parser.add_argument("--render", action="store_true",
#                         help="Open GUI for env 0 during training")
#     parser.add_argument("--eval",   action="store_true",
#                         help="Run visual evaluation instead of training")
#     parser.add_argument("--model",  type=str,  default="coef0/checkpoints/best/best_model",
#                         help="Model path for --eval (default: coef0/checkpoints/best/best_model)")

#     args = parser.parse_args()

#     if args.eval:
#         evaluate(model_path=args.model)
#     else:
#         train(n_envs=args.envs, render_one=args.render, total_steps=args.steps)





# import argparse
# import os
# import glob
# import time

# from stable_baselines3 import PPO
# from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
# from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# from env import TurtleBotEnv

# #
# #   n_steps  = 1024   (halved from 2048 so rollout buffer = 1024×8 = 8,192)
# #   batch_size = 1024  (larger mini-batch → only 8 splits per epoch)
# #   n_epochs = 10
# #
# #   mini-batches per epoch  = 8,192 / 1024 = 8
# #   total gradient updates  = 8 × 10      = 80   ✅  (was 320 — too high)
# #
# N_ENVS     = 8
# N_STEPS    = 1024
# BATCH_SIZE = 1024
# N_EPOCHS   = 10
# LR         = 3e-4
# GAMMA      = 0.99
# GAE_LAMBDA = 0.95
# CLIP_RANGE = 0.2
# ENT_COEF   = 0.005
# # ─────────────────────────────────────────────────────────────────────────────


# def make_env(rank: int, render: bool = False):
#     def _init():
#         return TurtleBotEnv(render=render)
#     return _init


# def get_latest_checkpoint(path: str = "coef0/checkpoints/"):
#     pattern = os.path.join(path, "turtlebot_ppo_*_steps.zip")
#     checkpoints = glob.glob(pattern)
#     if not checkpoints:
#         return None
#     checkpoints.sort(key=lambda f: int(f.split("_steps")[0].split("_")[-1]))
#     return checkpoints[-1]


# def train(n_envs: int = N_ENVS, render_one: bool = False, total_steps: int = 3_000_000):

#     os.makedirs("coef0/logs/monitor",     exist_ok=True)
#     os.makedirs("coef0/logs/eval",        exist_ok=True)
#     os.makedirs("coef0/logs/tensorboard", exist_ok=True)
#     os.makedirs("coef0/checkpoints/best", exist_ok=True)


#     env_fns = [
#         make_env(rank=i, render=(render_one and i == 0))
#         for i in range(n_envs)
#     ]
#     train_env = SubprocVecEnv(env_fns)
#     train_env = VecMonitor(train_env, filename="coef0/logs/monitor/train")

#     eval_env = DummyVecEnv([make_env(rank=0, render=False)])
#     eval_env = VecMonitor(eval_env)


#     checkpoint_cb = CheckpointCallback(
#         save_freq=10_000,
#         save_path="coef0/checkpoints/",
#         name_prefix="turtlebot_ppo",
#         verbose=1,
#     )
#     eval_cb = EvalCallback(
#         eval_env,
#         best_model_save_path="coef0/checkpoints/best/",
#         log_path="coef0/logs/eval/",
#         eval_freq=20_000,
#         n_eval_episodes=5,
#         deterministic=True,
#         verbose=1,
#     )

#     latest = get_latest_checkpoint()

#     if latest:
#         print(f"\nResuming from checkpoint: {latest}\n")
#         model = PPO.load(
#             latest,
#             env=train_env,
#             device="auto",
#             custom_objects={
#                 "learning_rate": LR,
#                 "clip_range":    CLIP_RANGE,
#                 "ent_coef":      ENT_COEF,
#                 "n_steps":       N_STEPS,
#                 "batch_size":    BATCH_SIZE,
#                 "n_epochs":      N_EPOCHS,
#             },
#         )
#         model.set_env(train_env)
#         reset_num_timesteps = False     # keep step count from checkpoint

#     else:
#         print("\nNo checkpoint found — starting fresh\n")

#         # Print effective batch info so it's easy to verify
#         rollout  = N_STEPS * n_envs
#         n_splits = rollout // BATCH_SIZE
#         print(f"  n_steps      : {N_STEPS}")
#         print(f"  n_envs       : {n_envs}")
#         print(f"  rollout buf  : {rollout:,}  ({N_STEPS} × {n_envs})")
#         print(f"  batch_size   : {BATCH_SIZE}")
#         print(f"  mini-batches : {n_splits} per epoch")
#         print(f"  grad updates : {n_splits * N_EPOCHS} per PPO update\n")

#         model = PPO(
#             "MlpPolicy",
#             train_env,
#             n_steps=N_STEPS,
#             batch_size=BATCH_SIZE,
#             n_epochs=N_EPOCHS,
#             learning_rate=LR,
#             gamma=GAMMA,
#             gae_lambda=GAE_LAMBDA,
#             clip_range=CLIP_RANGE,
#             ent_coef=ENT_COEF,
#             verbose=1,
#             tensorboard_log="coef0/logs/tensorboard/",
#             device="auto",
#         )
#         reset_num_timesteps = True      # start from step 0

#     print(f"Training: {n_envs} envs  |  target: {total_steps:,} steps\n")

#     model.learn(
#         total_timesteps=total_steps,
#         callback=[checkpoint_cb, eval_cb],
#         reset_num_timesteps=reset_num_timesteps,
#         progress_bar=True,
#     )

#     model.save("coef0/turtlebot_final")
#     print("\nSaved: coef0/turtlebot_final.zip")

#     train_env.close()
#     eval_env.close()




# def evaluate(model_path: str = "coef0/checkpoints/best/best_model", n_episodes: int = 10):

#     POLICY_HZ = 100

#     env   = TurtleBotEnv(render=True)
#     model = PPO.load(model_path, env=env)

#     print(f"\nEvaluating: {model_path}  |  {n_episodes} episodes\n")

#     try:
#         for ep in range(n_episodes):
#             obs, _    = env.reset()
#             ep_reward = 0.0
#             steps     = 0
#             done      = False

#             while not done:
#                 action, _ = model.predict(obs, deterministic=True)
#                 obs, reward, terminated, truncated, _ = env.step(action)
#                 ep_reward += reward
#                 steps     += 1
#                 done       = terminated or truncated
#                 time.sleep(1.0 / POLICY_HZ)

#             if terminated and ep_reward > 0:
#                 result = "GOAL"
#             elif terminated:
#                 result = "COLLISION"
#             else:
#                 result = "TIMEOUT"

#             print(f"Episode {ep+1:02d}: {result:10s}  steps={steps:5d}  reward={ep_reward:.2f}")

#     finally:
#         env.close()



# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="TurtleBot3 PPO trainer")

#     parser.add_argument("--envs",   type=int,  default=N_ENVS,
#                         help=f"Number of parallel training envs (default: {N_ENVS})")
#     parser.add_argument("--steps",  type=int,  default=3_000_000,
#                         help="Total training timesteps (default: 3_000_000)")
#     parser.add_argument("--render", action="store_true",
#                         help="Open GUI for env 0 during training")
#     parser.add_argument("--eval",   action="store_true",
#                         help="Run visual evaluation instead of training")
#     parser.add_argument("--model",  type=str,  default="coef0/checkpoints/best/best_model",
#                         help="Model path for --eval (default: coef0/checkpoints/best/best_model)")

#     args = parser.parse_args()

#     if args.eval:
#         evaluate(model_path=args.model)
#     else:
#         train(n_envs=args.envs, render_one=args.render, total_steps=args.steps)



import argparse
import os
import glob
import time

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

from env import TurtleBotEnv

N_ENVS     = 4
N_STEPS    = 2048  #4096
BATCH_SIZE = 256   #256
N_EPOCHS   = 10
INITIAL_LR = 3e-4     
GAMMA      = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF   = 0.01    

BASE_DIR = "fresh_model"



def linear_lr_schedule(initial_lr: float):
    def scheduler(progress_remaining: float) -> float:
        return progress_remaining * initial_lr
    return scheduler


def make_env(rank: int, render: bool = False):
    def _init():
        return TurtleBotEnv(render=render)
    return _init


def get_latest_checkpoint(checkpoints_path: str = f"{BASE_DIR}/checkpoints/"):
    # First priority: any periodic checkpoint saved during training
    pattern = os.path.join(checkpoints_path, "turtlebot_ppo_*_steps.zip")
    checkpoints = glob.glob(pattern)

    if checkpoints:
        checkpoints.sort(key=lambda f: int(f.split("_steps")[0].split("_")[-1]))
        latest = checkpoints[-1]
        print(f"\n[Resume] Continuing from checkpoint: {latest}")
        return latest, False    # (path, is_first_run)


    best_model = os.path.join(checkpoints_path, "best/best_model.zip")
    if os.path.exists(best_model):
        print(f"\n[Bootstrap] No periodic checkpoints found. Loading best model: {best_model}")
        return best_model, True     # (path, is_first_run)

    print("\n[Fresh] No checkpoints found. Starting from scratch.")
    return None, False


def train(n_envs: int = N_ENVS, render_one: bool = False, total_steps: int = 8_000_000):


    os.makedirs(f"{BASE_DIR}/logs/monitor",     exist_ok=True)
    os.makedirs(f"{BASE_DIR}/logs/eval",        exist_ok=True)
    os.makedirs(f"{BASE_DIR}/logs/tensorboard", exist_ok=True)
    os.makedirs(f"{BASE_DIR}/checkpoints/best", exist_ok=True)
    env_fns = [
        make_env(rank=i, render=(render_one and i == 0))
        for i in range(n_envs)
    ]
    train_env = SubprocVecEnv(env_fns)
    train_env = VecMonitor(
        train_env,
        filename=f"{BASE_DIR}/logs/monitor/train"
    )

    eval_env = DummyVecEnv([make_env(rank=0, render=False)])
    eval_env = VecMonitor(eval_env)

   
    checkpoint_cb = CheckpointCallback(
        save_freq=20_000,
        save_path=f"{BASE_DIR}/checkpoints/",
        name_prefix="turtlebot_ppo",
        verbose=1,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f"{BASE_DIR}/checkpoints/best/",
        log_path=f"{BASE_DIR}/logs/eval/",
        eval_freq=50_000,
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )
    lr_schedule = linear_lr_schedule(INITIAL_LR)

    checkpoint_path, is_first_run = get_latest_checkpoint()

    if checkpoint_path is not None:
        print(f"Loading model from: {checkpoint_path}\n")
        model = PPO.load(
            checkpoint_path,
            env=train_env,
            device="auto",
            custom_objects={
                "learning_rate": lr_schedule,
                "clip_range":    CLIP_RANGE,
                "ent_coef":      ENT_COEF,
                "n_steps":       N_STEPS,
                "batch_size":    BATCH_SIZE,
                "n_epochs":      N_EPOCHS,
            },
        )
        model.set_env(train_env)

        if is_first_run:
            reset_num_timesteps = True
            print("First run on harder env — resetting step counter for clean LR decay.\n")
        else:
            # Mid-stage2 resume after crash/interrupt — keep step count
            # so LR decay and tensorboard curve stay continuous
            reset_num_timesteps = False
            print("Resuming interrupted run — keeping step count for continuous tensorboard curve.\n")

    else:
        print("Starting completely from scratch.\n")

        rollout  = N_STEPS * n_envs
        n_splits = rollout // BATCH_SIZE
        print(f"  n_steps      : {N_STEPS}")
        print(f"  n_envs       : {n_envs}")
        print(f"  rollout buf  : {rollout:,}  ({N_STEPS} × {n_envs})")
        print(f"  batch_size   : {BATCH_SIZE}")
        print(f"  mini-batches : {n_splits} per epoch")
        print(f"  grad updates : {n_splits * N_EPOCHS} per PPO update\n")

        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            learning_rate=lr_schedule,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            clip_range=CLIP_RANGE,
            ent_coef=ENT_COEF,
            verbose=1,
            tensorboard_log=f"{BASE_DIR}/logs/tensorboard/",
            device="auto",
        )
        reset_num_timesteps = True

    # ── Learn ─────────────────────────────────────────────────────────────
    print(f"Training : {n_envs} envs  |  target: {total_steps:,} steps")
    print(f"Initial LR: {INITIAL_LR}  |  Schedule: linear decay → 0.0\n")

    model.learn(
        total_timesteps=total_steps,
        callback=[checkpoint_cb, eval_cb],
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name="ppo_run",     
        progress_bar=True,
    )

    model.save(f"{BASE_DIR}/turtlebot_final")
    print(f"\nSaved: {BASE_DIR}/turtlebot_final.zip")

    train_env.close()
    eval_env.close()



def evaluate(model_path: str = f"{BASE_DIR}/checkpoints/best/best_model", n_episodes: int = 10):

    POLICY_HZ = 100

    env   = TurtleBotEnv(render=True)
    model = PPO.load(model_path, env=env)

    print(f"\nEvaluating: {model_path}  |  {n_episodes} episodes\n")

    try:
        for ep in range(n_episodes):
            obs, _    = env.reset()
            ep_reward = 0.0
            steps     = 0
            done      = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                steps     += 1
                done       = terminated or truncated
                time.sleep(1.0 / POLICY_HZ)

            if terminated and ep_reward > 0:
                result = "GOAL"
            elif terminated:
                result = "COLLISION"
            else:
                result = "TIMEOUT"

            print(f"Episode {ep+1:02d}: {result:10s}  steps={steps:5d}  reward={ep_reward:.2f}")

    finally:
        env.close()




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TurtleBot3 PPO trainer")

    parser.add_argument("--envs",   type=int,  default=N_ENVS,
                        help=f"Number of parallel training envs (default: {N_ENVS})")
    parser.add_argument("--steps",  type=int,  default=6_000_000,
                        help="Total training timesteps (default: 6_000_000)")
    parser.add_argument("--render", action="store_true",
                        help="Open GUI for env 0 during training")
    parser.add_argument("--eval",   action="store_true",
                        help="Run visual evaluation instead of training")
    parser.add_argument("--model",  type=str,
                        default=f"{BASE_DIR}/checkpoints/best/best_model",
                        help="Model path for --eval")

    args = parser.parse_args()

    if args.eval:
        evaluate(model_path=args.model)
    else:
        train(n_envs=args.envs, render_one=args.render, total_steps=args.steps)