
import argparse
import multiprocessing as mp
import random
import cv2

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.atari_wrappers import ClipRewardEnv
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

import stable_retro as retro
import torch

# Disable cuDNN benchmarking to prevent context initialization failure in WSL
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

class PowerUpRewardWrapper(gym.Wrapper):
    def __init__(self, env, hold_reward=0.01, pickup_reward=10.0, loss_penalty=15.0):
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
        
        # Continuous reward for holding the powerup (scales with powerup tier: 1=Mushroom, 2=Cape, 3=Fire)
        if current_powerup > 0:
            reward += self.hold_reward * current_powerup
            
        # Sparse state change rewards
        if current_powerup > self.prev_powerup:
            reward += self.pickup_reward * (current_powerup - self.prev_powerup)
        elif current_powerup < self.prev_powerup:
            reward -= self.loss_penalty
            
        self.prev_powerup = current_powerup
        return obs, reward, terminated, truncated, info

class AdaptiveMultiLevelWrapper(gym.Wrapper):
    def __init__(self, env, level_states, epsilon=0.2):
        super().__init__(env)
        self.level_states = level_states
        self.epsilon = epsilon
        # Keep track of the last 10 episode rewards for each level
        self.level_scores = {lvl: [] for lvl in level_states}
        self.current_level = None
        self.ep_reward = 0.0
        self.current_lives = None

    def reset(self, **kwargs):
        # 1. Log previous episode's performance
        if self.current_level is not None:
            self.level_scores[self.current_level].append(self.ep_reward)
            if len(self.level_scores[self.current_level]) > 10:
                self.level_scores[self.current_level].pop(0)

        # 2. Adaptive Selection Logic
        unplayed = [lvl for lvl in self.level_states if len(self.level_scores[lvl]) == 0]
        
        if unplayed:
            self.current_level = random.choice(unplayed)
        elif random.random() < self.epsilon:
            self.current_level = random.choice(self.level_states)
        else:
            # Calculate weights based on how poorly the agent is doing (lower score = higher weight)
            avg_scores = {lvl: np.mean(scores) for lvl, scores in self.level_scores.items()}
            max_score = max(avg_scores.values())
            weights = [(max_score - avg_scores[lvl] + 1.0) for lvl in self.level_states]
            
            self.current_level = random.choices(self.level_states, weights=weights, k=1)[0]

        # 3. Reset Environment
        self.ep_reward = 0.0
        self.current_lives = None 
        self.env.unwrapped.load_state(f"{self.current_level}.state", inttype=retro.data.Integrations.ALL)
        
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ep_reward += reward
        
        if self.current_lives is None:
            self.current_lives = info.get('lives', -1)

        is_dead = info.get('dead', 0) > 0
        lost_life = (self.current_lives != -1) and (info.get('lives', self.current_lives) < self.current_lives)
        
        if is_dead or lost_life:
            terminated = True
            reward -= 15 

        return obs, reward, terminated, truncated, info
     
class SMWHybridWrapper(gym.Wrapper):
    """
    Provides a Dict observation space:
    - 'pixels': 84x84 grayscale frame of the screen for terrain/level layout.
    - 'vectors': 1D array of the RAM-based enemy grid and Mario's kinematics.
    """
    def __init__(self, env, grid_radius=6):
        super().__init__(env)
        self.grid_radius = grid_radius
        self.grid_side = 2 * grid_radius + 1
        self.grid_size = self.grid_side * self.grid_side

        # enemy grid + solid grid + 3 kinematics
        vector_dim = self.grid_size * 2 + 5

        self.observation_space = gym.spaces.Dict({
            "pixels": gym.spaces.Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8),
            "vectors": gym.spaces.Box(low=-1.0, high=1.0, shape=(vector_dim,), dtype=np.float32)
        })

    def _get_ram_byte(self, ram, addr):
        return int(ram[addr]) if 0 <= addr < len(ram) else 0

    def _get_ram_signed(self, ram, addr):
        val = self._get_ram_byte(ram, addr)
        return float(val if val < 128 else val - 256)

    def _get_ram_s16le(self, ram, addr):
        lo = self._get_ram_byte(ram, addr)
        hi = self._get_ram_byte(ram, addr + 1)
        val = lo + (hi << 8)
        return val - 0x10000 if val >= 0x8000 else val

    def _get_sprites(self, ram):
        sprites = []
        for slot in range(12):
            if self._get_ram_byte(ram, 0x14C8 + slot) != 0:
                sx = self._get_ram_byte(ram, 0xE4 + slot) + self._get_ram_byte(ram, 0x14E0 + slot) * 256
                sy = self._get_ram_byte(ram, 0xD8 + slot) + self._get_ram_byte(ram, 0x14D4 + slot) * 256
                sprites.append((sx, sy))
        return sprites

    def _get_extended_sprites(self, ram):
        extended = []
        for slot in range(12):
            if self._get_ram_byte(ram, 0x170B + slot) != 0:
                ex = self._get_ram_byte(ram, 0x171F + slot) + self._get_ram_byte(ram, 0x1733 + slot) * 256
                ey = self._get_ram_byte(ram, 0x1715 + slot) + self._get_ram_byte(ram, 0x1729 + slot) * 256
                extended.append((ex, ey))
        return extended

    def _get_tile(self, ram, mario_x, mario_y, dx, dy):
        """Port of SethBling's getTile() for Super Mario World."""
        x = (mario_x + dx + 8) // 16
        y = (mario_y + dy) // 16

        # Address calculation from the Lua script
        addr = 0x1C800 + (x // 0x10) * 0x1B0 + y * 0x10 + (x % 0x10)

        if 0 <= addr < len(ram):
            return int(ram[addr])
        return 0
    
    def _get_hybrid_obs(self):
        ram = self.env.unwrapped.get_ram()

        # 1. Kinematics
        vx = self._get_ram_signed(ram, 0x7B) / 128.0
        vy = self._get_ram_signed(ram, 0x7D) / 128.0
        is_air = 1.0 if self._get_ram_byte(ram, 0x72) > 0 else 0.0
        
        # Normalize powerup to [0.0, 1.0] max tier is 3 (Fire)
        powerup = self._get_ram_byte(ram, 0x19) / 3.0 
        on_yoshi = 1.0 if self._get_ram_byte(ram, 0x187A) > 0 else 0.0

        mario_x = self._get_ram_s16le(ram, 0x94)
        mario_y = self._get_ram_s16le(ram, 0x96)

        sprites = self._get_sprites(ram)
        extended = self._get_extended_sprites(ram)

        # 2. Two grids: enemies and solid tiles
        enemy_grid = np.zeros((self.grid_side, self.grid_side), dtype=np.float32)
        solid_grid = np.zeros((self.grid_side, self.grid_side), dtype=np.float32)

        for gy, dy in enumerate(range(-self.grid_radius * 16,
                                       self.grid_radius * 16 + 1, 16)):
            for gx, dx in enumerate(range(-self.grid_radius * 16,
                                          self.grid_radius * 16 + 1, 16)):
                # --- Solid tiles (from Lua getTile) ---
                tile = self._get_tile(ram, mario_x, mario_y, dx, dy)
                if tile != 0 and (mario_y + dy) < 0x1B0:          # same guard as Lua
                    solid_grid[gy, gx] = 1.0

                # --- Enemies / hazards ---
                cell_val = 0.0
                for sx, sy in sprites:
                    if abs(sx - (mario_x + dx)) <= 8 and abs(sy - (mario_y + dy)) <= 8:
                        cell_val = -1.0
                for ex, ey in extended:
                    if abs(ex - (mario_x + dx)) < 8 and abs(ey - (mario_y + dy)) < 8:
                        cell_val = -1.0
                enemy_grid[gy, gx] = cell_val

        vectors = np.concatenate([
            enemy_grid.flatten(),
            solid_grid.flatten(),
            np.array([vx, vy, is_air, powerup, on_yoshi], dtype=np.float32)
        ])

        # 3. Pixels (unchanged)
        screen = self.env.unwrapped.get_screen()
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        pixels = np.expand_dims(resized, axis=-1)

        return {
            "pixels": pixels,
            "vectors": vectors
        }

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._get_hybrid_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._get_hybrid_obs(), reward, terminated, truncated, info
     
class SMWDiscreteActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self._actions = [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 0: NOOP 
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 1: Right
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 2: Right + Jump (B)
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 3: Right + Run (Y)
            [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 4: Right + Run + Jump
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 5: Left
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 6: Left + Jump
            [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 7: Left + Run
            [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 8: Left + Run + Jump
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 9: Jump straight up
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # 10: Duck (Down)
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # 11: Spin Jump (A)
            [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # 12: Right + Run + Spin Jump
            [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],  # 13: Left + Run + Spin Jump
        ]
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, act):
        return self._actions[act]

class StagnationPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, max_stagnant_steps=120, penalty_per_step=0.1, terminate_on_stagnant=False):
        super().__init__(env)
        self.max_stagnant_steps = max_stagnant_steps
        self.penalty_per_step = penalty_per_step
        self.terminate_on_stagnant = terminate_on_stagnant
        self.max_x = 0
        self.stagnant_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.max_x = 0
        self.stagnant_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ram = self.env.unwrapped.get_ram()

        mario_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        
        if mario_x > self.max_x:
            self.max_x = mario_x
            self.stagnant_steps = 0
        else:
            self.stagnant_steps += 1
            if self.stagnant_steps >= self.max_stagnant_steps:
                reward -= self.penalty_per_step
                if self.terminate_on_stagnant and self.stagnant_steps >= (self.max_stagnant_steps * 2):
                    terminated = True

        return obs, reward, terminated, truncated, info

class StochasticFrameSkip(gym.Wrapper):
    def __init__(self, env, n, stickprob):
        gym.Wrapper.__init__(self, env)
        self.n = n
        self.stickprob = stickprob
        self.curac = None
        self.rng = np.random.RandomState()
        self.supports_want_render = hasattr(env, "supports_want_render")

    def reset(self, **kwargs):
        self.curac = None
        return self.env.reset(**kwargs)

    def step(self, ac):
        terminated = False
        truncated = False
        totrew = 0
        for i in range(self.n):
            if self.curac is None:
                self.curac = ac
            elif i == 0:
                if self.rng.rand() > self.stickprob:
                    self.curac = ac
            elif i == 1:
                self.curac = ac
            
            if self.supports_want_render and i < self.n - 1:
                ob, rew, terminated, truncated, info = self.env.step(self.curac, want_render=False)
            else:
                ob, rew, terminated, truncated, info = self.env.step(self.curac)
            
            totrew += rew
            if terminated or truncated:
                break
        return ob, totrew, terminated, truncated, info


class SpeedAndVerticalityWrapper(gym.Wrapper):
    def __init__(self, env, time_penalty=0.05, jump_forward_bonus=0.1):
        super().__init__(env)
        self.time_penalty = time_penalty
        self.jump_forward_bonus = jump_forward_bonus
        self.prev_x = 0
        self.prev_y = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        ram = self.env.unwrapped.get_ram()
        # Parse 16-bit little-endian coordinates
        self.prev_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        self.prev_y = int(ram[0x96]) + (int(ram[0x97]) << 8)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        ram = self.env.unwrapped.get_ram()
        
        curr_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        curr_y = int(ram[0x96]) + (int(ram[0x97]) << 8)
        
        dx = curr_x - self.prev_x
        dy = curr_y - self.prev_y 
        
        # 1. The "Fire Under the Agent" (Time Penalty)
        # A constant negative reward every step mathematically forces the agent 
        # to maximize its average velocity to offset the drain.
        reward -= self.time_penalty
        
        # 2. Reinforce Forward-Leaps (Right + Up)
        # SMW's Y-axis is inverted (0 is the top of the screen, so dy < 0 means moving up).
        # We only reward upward movement if the agent is ALSO making rightward progress (dx > 0).
        # This prevents the agent from standing still and jumping straight up to farm rewards.
        if dx > 0 and dy < 0:
            reward += min(abs(dy) * self.jump_forward_bonus, 2.0) # Capped to prevent spike rewards on pipe transitions
            
        self.prev_x = curr_x
        self.prev_y = curr_y
        
        return obs, reward, terminated, truncated, info


def make_retro(*, game, level_states, max_episode_steps=4500, **kwargs):
    # Initialize without a specific state; MultiLevelMarioWrapper handles state loading
    env = retro.make(game, **kwargs)

    # 1. Apply multi-level respawn wrapper FIRST
    env = AdaptiveMultiLevelWrapper(env, level_states)
    
    # 2. Apply Spatial Grid and Discretize actions
    env = SMWHybridWrapper(env, grid_radius=6)
    env = SMWDiscreteActionWrapper(env)

    env = PowerUpRewardWrapper(env)
    
    # 3. Apply Frame Skip & Stagnation Penalty
    env = StochasticFrameSkip(env, n=4, stickprob=0.25)

    env = SpeedAndVerticalityWrapper(env, time_penalty=0.05, jump_forward_bonus=0.1)
    env = StagnationPenaltyWrapper(env)

    # 4. Apply Time Limit
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

    env = Monitor(env)
    return env


def make_env_fn(game, scenario, level_states):
    def _init():
        # Pass the level_states array down to the make_retro builder
        env = make_retro(game=game, scenario=scenario, level_states=level_states)
        env = ClipRewardEnv(env) 
        return env
    return _init



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--scenario", default="config/scenario.json")
    parser.add_argument("--load-path", type=str, help="Path to the .zip model to load")
    args = parser.parse_args()

    # Define your generated .state files here (without the .state extension)
    training_levels = [
        # 'YoshiIsland1',
        'YoshiIsland2', 
        # 'YoshiIsland3', 
        # 'YoshiIsland4', 
        'DonutPlains1'
    ]

    env_fns = [make_env_fn(args.game, args.scenario, training_levels) for _ in range(8)]

    venv = VecFrameStack(
        SubprocVecEnv(env_fns, start_method="spawn"), 
        n_stack=4
    )
    # # 3. Load the saved weights and attach the new multi-level environment
    print(f"Loading existing model weights from: {args.load_path}")
    # model = PPO.load(
    #     args.load_path,
    #     env=venv,
    #     device="cpu", # Preserving your CPU override for WSL compatibility
    #     # Note: Hyperparameters like gamma, clip_range, and ent_coef are automatically 
    #     # restored from the saved zip file.
    #     n_steps=512,
    #     batch_size=128,
    # )

    model = PPO(
        policy="MultiInputPolicy", # Required for Dict observation space (pixels + vectors)
        env=venv,
        device="cpu",
        tensorboard_log="./tensorboard_logs/",
        learning_rate=lambda f: f * 2.5e-4,
        n_steps=128,
        batch_size=32,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        verbose=1,
    )
 
    checkpoint_callback = CheckpointCallback(
        save_freq=10_000, 
        save_path="./checkpoints/",
        name_prefix="mario_ppo_multilevel"
    )

    # 4. Resume training
    model.learn(
        total_timesteps=100_000_000,
        log_interval=1,
        callback=checkpoint_callback,
        # reset_num_timesteps=False # Critical: Prevents TensorBoard graphs and step counters from resetting to 0
    )

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
