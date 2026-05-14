# test_environment.py
# Tests if a human-controlled robot CAN reach goals in your new env
# If there's no clear path, the robot can't learn either

import math
import time
import random
from env import TurtleBotEnv
import numpy as np

env = TurtleBotEnv(render=True)

successes = 0
collisions = 0
timeouts = 0
N = 20  # test 20 random episodes with random actions

for ep in range(N):
    obs, _ = env.reset()
    done = False
    steps = 0

    while not done:
        # Use a simple heuristic instead of random
        # Go toward goal, slight random noise
        dist_norm  = obs[0]
        cos_angle  = obs[1]
        sin_angle  = obs[2]
        lidar_min  = float(np.min(obs[5:]))

        # Simple rule-based policy
        linear  = 0.6 if lidar_min > 0.3 else 0.1
        angular = math.atan2(sin_angle, cos_angle) * 2.0

        action = np.array([
            (linear / env.MAX_LINEAR_VEL) * 2 - 1,
            angular / env.MAX_ANGULAR_VEL
        ], dtype=np.float32)

        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        done = terminated or truncated
        time.sleep(1.0 / 100.0)

    if terminated and reward > 0:
        successes += 1
        print(f"Ep {ep+1:02d}: GOAL      steps={steps}")
    elif terminated:
        collisions += 1
        print(f"Ep {ep+1:02d}: COLLISION steps={steps}")
    else:
        timeouts += 1
        print(f"Ep {ep+1:02d}: TIMEOUT   steps={steps}")

print(f"\nHeuristic success rate: {successes/N*100:.0f}%")
print(f"Collisions: {collisions/N*100:.0f}%")
print(f"Timeouts:   {timeouts/N*100:.0f}%")
env.close()
# ```

# ---

## How to Read the Results

# | Heuristic Success Rate | Meaning | Action |
# |---|---|---|
# | > 60% | Environment is learnable | ✅ Start training |
# | 30–60% | Borderline — might be too hard | ⚠️ Reduce obstacles slightly |
# | < 30% | Too hard for RL to learn | ❌ Reduce obstacles |

# ---

# ## The Right Obstacle Density for Your Arena

# For a **5x5m arena** with a TurtleBot3 (0.2m wide), the safe maximum is:
# ```
# Arena area:        25 m²
# Robot needs:       ~0.5m clearance on each side
# Each obstacle blocks roughly 1m² of navigable space

# Recommended maximum:
#   Pillars (r=0.14): 4-6 maximum
#   Boxes (0.1m):     4-6 maximum
#   Total:            8-10 obstacles maximum

# Your current setup: 5 obstacles → fine
# If you added 7 more → might be too dense