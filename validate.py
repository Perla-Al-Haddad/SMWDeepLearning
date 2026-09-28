import argparse
import time
import cv2
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import stable_retro as retro
import torch

# WSL compatibility settings
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# =====================================================================
# WRAPPERS (Matching training pipeline)
# =====================================================================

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
        
        if current_powerup > 0:
            reward += self.hold_reward * current_powerup
            
        if current_powerup > self.prev_powerup:
            reward += self.pickup_reward * (current_powerup - self.prev_powerup)
        elif current_powerup < self.prev_powerup:
            reward -= self.loss_penalty
            
        self.prev_powerup = current_powerup
        return obs, reward, terminated, truncated, info


class SMWHybridWrapper(gym.Wrapper):
    def __init__(self, env, grid_radius=6):
        super().__init__(env)
        self.grid_radius = grid_radius
        self.grid_side = 2 * grid_radius + 1
        self.grid_size = self.grid_side * self.grid_side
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
        x = (mario_x + dx + 8) // 16
        y = (mario_y + dy) // 16
        addr = 0x1C800 + (x // 0x10) * 0x1B0 + y * 0x10 + (x % 0x10)
        return int(ram[addr]) if 0 <= addr < len(ram) else 0
    
    def _get_hybrid_obs(self):
        ram = self.env.unwrapped.get_ram()

        vx = self._get_ram_signed(ram, 0x7B) / 128.0
        vy = self._get_ram_signed(ram, 0x7D) / 128.0
        is_air = 1.0 if self._get_ram_byte(ram, 0x72) > 0 else 0.0
        powerup = self._get_ram_byte(ram, 0x19) / 3.0 
        on_yoshi = 1.0 if self._get_ram_byte(ram, 0x187A) > 0 else 0.0

        mario_x = self._get_ram_s16le(ram, 0x94)
        mario_y = self._get_ram_s16le(ram, 0x96)

        sprites = self._get_sprites(ram)
        extended = self._get_extended_sprites(ram)

        enemy_grid = np.zeros((self.grid_side, self.grid_side), dtype=np.float32)
        solid_grid = np.zeros((self.grid_side, self.grid_side), dtype=np.float32)

        for gy, dy in enumerate(range(-self.grid_radius * 16, self.grid_radius * 16 + 1, 16)):
            for gx, dx in enumerate(range(-self.grid_radius * 16, self.grid_radius * 16 + 1, 16)):
                tile = self._get_tile(ram, mario_x, mario_y, dx, dy)
                if tile != 0 and (mario_y + dy) < 0x1B0:
                    solid_grid[gy, gx] = 1.0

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

        screen = self.env.unwrapped.get_screen()
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        pixels = np.expand_dims(resized, axis=-1)

        return {"pixels": pixels, "vectors": vectors}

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
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 2: Right + Jump
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 3: Right + Run
            [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 4: Right + Run + Jump
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 5: Left
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 6: Left + Jump
            [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 7: Left + Run
            [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 8: Left + Run + Jump
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 9: Jump straight up
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # 10: Duck
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # 11: Spin Jump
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
    def __init__(self, env, n=4, stickprob=0.25):
        super().__init__(env)
        self.n = n
        self.stickprob = stickprob
        self.curac = None
        self.rng = np.random.RandomState()
        self.supports_want_render = hasattr(env, "supports_want_render")

    def reset(self, **kwargs):
        self.curac = None
        return self.env.reset(**kwargs)

    def step(self, ac):
        terminated, truncated, totrew = False, False, 0
        for i in range(self.n):
            if self.curac is None:
                self.curac = ac
            elif i == 0 and self.rng.rand() > self.stickprob:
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


# =====================================================================
# ENVIRONMENT BUILDER
# =====================================================================

def make_eval_env(game, state_name, max_episode_steps=4500):
    # Load specific state directly
    env = retro.make(
        game=game,
        state=f"{state_name}.state",
        inttype=retro.data.Integrations.ALL,
        render_mode=None
    )
    env = SMWHybridWrapper(env, grid_radius=6)
    env = SMWDiscreteActionWrapper(env)
    env = PowerUpRewardWrapper(env)
    env = StochasticFrameSkip(env, n=4, stickprob=0.25)
    env = StagnationPenaltyWrapper(env)

    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

    return env


# =====================================================================
# MAIN VALIDATION LOOP
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO model on a specific level state.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the trained .zip model file")
    parser.add_argument("--level", type=str, default="YoshiIsland2", help="State file name without .state (e.g. DonutPlains1)")
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--episodes", type=int, default=5, help="Number of test episodes")
    parser.add_argument("--render", action="store_true", help="Display an OpenCV window showing agent gameplay")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions stochastically instead of deterministically")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS for rendering preview window")
    args = parser.parse_args()

    print(f"Loading environment for level: '{args.level}'...")
    
    # Wrap in DummyVecEnv and VecFrameStack to match training pipeline (n_stack=4)
    env_fn = lambda: make_eval_env(args.game, args.level)
    venv = VecFrameStack(DummyVecEnv([env_fn]), n_stack=4)

    print(f"Loading weights from: {args.model_path}")
    model = PPO.load(args.model_path, env=venv, device="cpu")

    deterministic = not args.stochastic
    print(f"Running evaluation ({'Deterministic' if deterministic else 'Stochastic'})...\n")

    scores = []
    max_positions = []

    for ep in range(args.episodes):
        obs = venv.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            # Predict action from policy
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done_vec, info_vec = venv.step(action)
            
            done = done_vec[0]
            total_reward += reward[0]
            steps += 1

            # Render via OpenCV window
            if args.render:
                raw_env = venv.envs[0].unwrapped
                screen = raw_env.get_screen()
                frame_bgr = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
                
                # Scale frame 2x for easier viewing
                scaled_frame = cv2.resize(frame_bgr, (512, 448), interpolation=cv2.INTER_NEAREST)
                
                # Overlay HUD info on screen
                ram = raw_env.get_ram()
                mario_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
                cv2.putText(scaled_frame, f"Ep: {ep+1}/{args.episodes} | Rew: {total_reward:.1f} | X: {mario_x}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.imshow("SMW Model Validation", scaled_frame)
                
                # Control playback speed & handle escape key exit
                key = cv2.waitKey(int(1000 / args.fps)) & 0xFF
                if key == 27 or key == ord('q'): # ESC or Q
                    print("\nEvaluation interrupted by user.")
                    cv2.destroyAllWindows()
                    return

        # Fetch final Mario X coordinate from memory
        ram = venv.envs[0].unwrapped.get_ram()
        final_x = int(ram[0x94]) + (int(ram[0x95]) << 8)
        
        scores.append(total_reward)
        max_positions.append(final_x)

        print(f"Episode {ep + 1:02d}/{args.episodes:02d} | Total Reward: {total_reward:8.2f} | Final X Position: {final_x:5d} | Env Steps: {steps}")

    print("\n" + "=" * 50)
    print(f"Validation Summary for Level: {args.level}")
    print(f"Average Reward : {np.mean(scores):.2f} +/- {np.std(scores):.2f}")
    print(f"Average Max X  : {np.mean(max_positions):.1f} px")
    print("=" * 50)

    if args.render:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()