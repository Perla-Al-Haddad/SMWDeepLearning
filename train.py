import argparse
import multiprocessing as mp
import random
import cv2

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv

import stable_retro as retro
import torch

# WSL compatibility fixes
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# =============================================================================
# WRAPPERS
# =============================================================================

class SMWWarpFrame(gym.ObservationWrapper):
    """Converts raw RGB SNES screen into a single 84x84 grayscale frame."""
    def __init__(self, env, width=84, height=84):
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.height, self.width, 1), dtype=np.uint8
        )

    def observation(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return np.expand_dims(frame, axis=-1)


# frame_count = 0
class SMWDarkPixelWrapper(gym.ObservationWrapper):
    """Filters dark outline pixels with a tolerance threshold and closes gaps."""
    def __init__(self, env, width=256, height=224, dark_threshold=45):
        super().__init__(env)
        self.width = width
        self.height = height
        self.dark_threshold = dark_threshold
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.height, self.width, 1), dtype=np.uint8
        )
        # 2x2 kernel to connect broken line pixels
        self.kernel = np.ones((2, 2), np.uint8)

    def observation(self, frame):
        # global frame_count
        lower_dark = np.array([0, 0, 0], dtype=np.uint8)
        upper_dark = np.array([self.dark_threshold] * 3, dtype=np.uint8)
        
        binary_mask = cv2.inRange(frame, lower_dark, upper_dark)

        if self.width != 256 or self.height != 224:
            binary_mask = cv2.resize(binary_mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        
        # cv2.imwrite(filename=f"{frame_count:05d}.png", img=binary_mask)
        # frame_count+=1

        return np.expand_dims(binary_mask, axis=-1)

class AdaptiveMultiLevelWrapper(gym.Wrapper):
    """Dynamically samples levels based on rolling historical agent performance."""
    def __init__(self, env, level_states, epsilon=0.25):
        super().__init__(env)
        self.level_states = level_states
        self.epsilon = epsilon
        self.level_scores = {lvl: [] for lvl in level_states}
        self.current_level = None
        self.ep_reward = 0.0
        self.current_lives = None

    #! need to recheck this logic
    def reset(self, **kwargs):
        if self.current_level is not None:
            self.level_scores[self.current_level].append(self.ep_reward)
            if len(self.level_scores[self.current_level]) > 10:
                self.level_scores[self.current_level].pop(0)

        unplayed = [lvl for lvl in self.level_states if len(self.level_scores[lvl]) == 0]
        
        if unplayed:
            self.current_level = random.choice(unplayed)
        elif random.random() < self.epsilon:
            self.current_level = random.choice(self.level_states)
        else:
            avg_scores = {lvl: np.mean(scores) for lvl, scores in self.level_scores.items()}
            max_score = max(avg_scores.values())
            weights = [(max_score - avg_scores[lvl] + 1.0) for lvl in self.level_states]
            self.current_level = random.choices(self.level_states, weights=weights, k=1)[0]

        self.ep_reward = 0.0
        self.current_lives = None 
        self.env.unwrapped.load_state(f"{self.current_level}.state", inttype=retro.data.Integrations.ALL)
        
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ep_reward += reward
        
        if self.current_lives is None:
            self.current_lives = info.get('lives', -1)

        is_dead = info.get('dead', 0) > 0
        lost_life = (self.current_lives != -1) and (info.get('lives', self.current_lives) < self.current_lives)
        
        if is_dead or lost_life:
            terminated = True
            reward -= 15.0

        return obs, reward, terminated, truncated, info


class PowerUpRewardWrapper(gym.Wrapper):
    def __init__(self, env, hold_reward=0.8, pickup_reward=80.0, loss_penalty=85.0):
        super().__init__(env)
        self.hold_reward = hold_reward
        self.pickup_reward = pickup_reward
        self.loss_penalty = loss_penalty
        self.prev_powerup = 0
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_powerup = info.get('powerup', 0)
        return obs, info
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        current_powerup = info.get('powerup', 0)
        
        if current_powerup > 0:
            reward += self.hold_reward * current_powerup
            
        if current_powerup > self.prev_powerup:
            reward += self.pickup_reward * (current_powerup - self.prev_powerup)
        elif current_powerup < self.prev_powerup:
            reward -= self.loss_penalty
            
        self.prev_powerup = current_powerup
        return obs, reward, terminated, truncated, info


class SpeedAndVerticalityWrapper(gym.Wrapper):
    def __init__(self, env, time_penalty=0.02):
        super().__init__(env)
        self.time_penalty = time_penalty
        self.max_x = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        ram = self.env.unwrapped.get_ram()
        self.max_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ram = self.env.unwrapped.get_ram()
        
        curr_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        
        # Only reward pushing the frontier forward
        if curr_x > self.max_x:
            dx = curr_x - self.max_x
            reward += (dx * 0.1)
            self.max_x = curr_x

        # Standard time penalty maintains urgency
        reward -= self.time_penalty

        return obs, reward, terminated, truncated, info

class StagnationPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, max_stagnant_steps=50, penalty_per_step=5,
                 left_penalty_per_px=0.8, death_penalty=300.0):
        super().__init__(env)
        self.max_stagnant_steps = max_stagnant_steps
        self.penalty_per_step = penalty_per_step
        self.left_penalty_per_px = left_penalty_per_px
        self.death_penalty = death_penalty
        self.max_x = 0
        self.prev_x = 0
        self.stagnant_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.max_x = self.prev_x = info.get("x") or 0
        self.stagnant_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = info["x"]
        dx = x - self.prev_x
        self.prev_x = x

        # Death animation started: penalize now and end the episode
        if info.get("playerState", 0) == 9:
            return obs, reward - self.death_penalty, True, truncated, info

        if dx < 0:
            reward -= self.left_penalty_per_px * (-dx)

        if x > self.max_x:
            self.max_x = x
            self.stagnant_steps = 0
        else:
            self.stagnant_steps += 1
            if self.stagnant_steps >= self.max_stagnant_steps:
                print("stagnating")
                reward -= self.penalty_per_step
                if self.stagnant_steps >= self.max_stagnant_steps * 2:
                    reward -= self.death_penalty
                    terminated = True

        return obs, reward, terminated, truncated, info

class RunningRewardWrapper(gym.Wrapper):
    """Rewards running fast, rewards sustaining max speed, and charges a small cost per jump."""
    JUMP_ACTIONS = {1}  # indices in SMWDiscreteActionWrapper that press B or A

    def __init__(self, env, run_threshold=30, max_speed=37,
                 run_bonus=2, max_speed_bonus=3,
                 streak_bonus=0.002, streak_cap=100, jump_penalty=10):
        super().__init__(env)
        self.run_threshold = run_threshold
        self.max_speed = max_speed
        self.run_bonus = run_bonus
        self.max_speed_bonus = max_speed_bonus
        self.streak_bonus = streak_bonus
        self.streak_cap = streak_cap
        self.jump_penalty = jump_penalty
        self.streak = 0
        self.prev_jump = False

    def reset(self, **kwargs):
        self.streak = 0
        self.prev_jump = False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed = info.get("xSpeed", 0)
        # Scaled bonus for running, extra for max speed, growing while it's held
        if speed >= self.run_threshold:
            r = self.run_bonus * min(speed / self.max_speed, 1.0)
            reward += r
        if speed >= self.max_speed:
            self.streak = min(self.streak + 1, self.streak_cap)
            r =  self.max_speed_bonus + self.streak_bonus * self.streak
            print(r)
            reward += r
        else:
            self.streak = 0

        # Charge once per jump press, not per step the button is held
        jumping = int(action) in self.JUMP_ACTIONS
        if jumping and not self.prev_jump:
            reward -= self.jump_penalty
        self.prev_jump = jumping

        return obs, reward, terminated, truncated, info

class SMWDiscreteActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self._actions = [
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right + Run (Y)
            [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right + Run + Jump
            # [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # Right + Run + Spin Jump
            # [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Left
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Jump straight up
            # [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # NOOP 
            # [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Left + Jump
            # [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Left + Run
            # [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right
            # [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right + Jump (B)
            # [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Left + Run + Jump
            # [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # Duck (Down)
            # [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # Spin Jump (A)
            # [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],  # Left + Run + Spin Jump
        ]
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, act):
        return self._actions[act]


class StochasticFrameSkip(gym.Wrapper):
    def __init__(self, env, n=4, stickprob=0.25):
        super().__init__(env)
        self.n = n
        self.stickprob = stickprob
        self.curac = None
        self.rng = np.random.RandomState()

    def reset(self, **kwargs):
        self.curac = None
        return self.env.reset(**kwargs)

    def step(self, ac):
        totrew = 0.0
        terminated = False
        truncated = False
        
        for i in range(self.n):
            if self.curac is None:
                self.curac = ac
            elif i == 0 and self.rng.rand() > self.stickprob:
                self.curac = ac
            elif i == 1:
                self.curac = ac
            
            ob, rew, terminated, truncated, info = self.env.step(self.curac)
            totrew += rew
            if terminated or truncated:
                break

        return ob, totrew, terminated, truncated, info
class RewardViewerWrapper(gym.Wrapper):
    """Displays the raw game screen with real-time cumulative reward overlaid."""
    def __init__(self, env, env_id=0):
        super().__init__(env)
        self.env_id = env_id
        self.cumulative_reward = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.cumulative_reward = 0.0
        self._render_overlay()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.cumulative_reward += reward
        self._render_overlay()
        return obs, reward, terminated, truncated, info

    def _render_overlay(self):
        frame = self.env.unwrapped.get_screen().copy()
        
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        text = f"E{self.env_id} R:{self.cumulative_reward:.1f}"
        cv2.putText(
            frame_bgr, text, (5, 220), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA
        )
        
        window_name = f"Env {self.env_id}"
        cv2.namedWindow(window_name, cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(window_name, 250, 230)
        cv2.imshow(window_name, frame_bgr)
        cv2.waitKey(1)

# =============================================================================
# ENVIRONMENT BUILDER
# =============================================================================

def make_retro(game, level_states, scenario=None, max_episode_steps=4500, env_id=0):
    env = retro.make(game, scenario=scenario, render_mode=None)

    # 1. Level switching
    env = AdaptiveMultiLevelWrapper(env, level_states)
    
    # 2. Visual Processing: Resize screen to 84x84 grayscale
    env = SMWDarkPixelWrapper(env, width=256//2, height=224//2)
    
    # 3. Actions & Dynamics
    env = SMWDiscreteActionWrapper(env)
    env = StochasticFrameSkip(env)
    
    # 4. Custom Shaping
    env = PowerUpRewardWrapper(env)
    env = SpeedAndVerticalityWrapper(env)
    env = StagnationPenaltyWrapper(env)
    env = RunningRewardWrapper(env)

    env = RewardViewerWrapper(env, env_id=env_id)

    # 5. Limits & Monitoring
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

    env = Monitor(env)
    return env


def make_env_fn(game, scenario, level_states, env_id):
    def _init():
        return make_retro(game=game, scenario=scenario, level_states=level_states, env_id=env_id)
    return _init


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--scenario", default="config/scenario.json")
    parser.add_argument("--load-path", type=str, help="Path to the .zip model to load")
    args = parser.parse_args()

    training_levels = [
        #'YoshiIsland1', 
        #'YoshiIsland1_custom_1',
        #'DonutPlains1_custom_1',
        #'YoshiIsland2', 
        'DonutPlains1_ckpt18',
        # 'DonutPlains1'
    ]

    num_envs = 1
    env_fns = [make_env_fn(args.game, args.scenario, training_levels, i) for i in range(num_envs)]

    # 1. Parallel Subprocesses
    venv = SubprocVecEnv(env_fns, start_method="spawn")

    # 2. Stack 4 grayscale frames along channel dimension -> Shape: (4, 84, 84)
    venv = VecFrameStack(venv, n_stack=4)

    # 3. Dynamic reward scaling (Replaces ClipRewardEnv while preserving custom shaping)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, clip_reward=10.0)

    # Key PPO Hyperparameters tuned for CNN Pixel Inputs on Platformers:
    model = PPO(
        policy="CnnPolicy",           # Standard NatureCNN processing 4x84x84 input
        env=venv,
        device="cuda",                 # Preserving CPU override for WSL stability
        tensorboard_log="./tensorboard_logs/",
        learning_rate=2.5e-4,
        n_steps=512,                  # Increased step window (512 steps * 8 envs = 4,096 horizon per update)
        batch_size=256,               # Larger minibatch for stable CNN gradients
        n_epochs=10,                  # 10 optimization epochs per batch
        gamma=0.99,                   # Discount factor for long-term progression
        gae_lambda=0.95,              # GAE parameter
        clip_range=0.2,               # Standard PPO clipping range
        ent_coef=0.01,                # Encourages action exploration across levels
        vf_coef=0.5,
        verbose=1,
    )

    # model = PPO.load(
    #     args.load_path,
    #     env=venv,
    #     device="cuda", # Preserving your CPU override for WSL compatibility
    #     # Note: Hyperparameters like gamma, clip_range, and ent_coef are automatically 
    #     # restored from the saved zip file.
    # )

    checkpoint_callback = CheckpointCallback(
        save_freq=20_000, 
        save_path="./checkpoints/",
        name_prefix="mario_cnn_multilevel"
    )

    print("Starting Fully Convolutional PPO Training...")
    model.learn(
        total_timesteps=50_000_000,
        log_interval=1,
        callback=checkpoint_callback,
        # reset_num_timesteps=False
    )

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()