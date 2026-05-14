import time
from env import TurtleBotEnv
from stable_baselines3 import PPO

POLICY_HZ  = 100
N_EPISODES = 10

model = PPO.load("/home/sostika/my_py/sostika/turtlebot_final_1.zip")  #bestmodel

env   = TurtleBotEnv(render=True)

# ================= STATS =================
goals      = 0
collisions = 0
timeouts   = 0

try:
    for ep in range(N_EPISODES):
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

            # ---------- stuck detection ----------
            if abs(action[0]) < 0.05 and abs(action[1]) < 0.05:
                print(f"  [warn] near-zero action at step {steps}")

            time.sleep(1.0 / POLICY_HZ)

        # ---------- classify result ----------
        if truncated:
            result = "TIMEOUT"
            timeouts += 1
        elif terminated and reward > 1.0:   # goal reward = +5.0
            result = "GOAL"
            goals += 1
        elif terminated and reward < 0:     # collision reward = -5.0
            result = "COLLISION"
            collisions += 1
        else:
            result = "UNKNOWN"

        print(f"Episode {ep+1:02d} | {result:10s} | steps={steps:5d} | reward={ep_reward:.2f}")

finally:
    # ================= SUMMARY =================
    print("\n========== SUMMARY ==========")
    print(f"  Goals      : {goals}  / {N_EPISODES}  ({100*goals/N_EPISODES:.1f}%)")
    print(f"  Collisions : {collisions} / {N_EPISODES}  ({100*collisions/N_EPISODES:.1f}%)")
    print(f"  Timeouts   : {timeouts}  / {N_EPISODES}  ({100*timeouts/N_EPISODES:.1f}%)")
    print("==============================")
    env.close()