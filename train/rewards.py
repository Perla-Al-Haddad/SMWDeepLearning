
import gymnasium as gym

from utils.constants import *
from utils.utils import read_info, read_x


class DeathWrapper(gym.Wrapper):
    """Single source of truth for dying: ends the episode and applies the penalty once."""
    PLAYER_STATE_DYING = 9

    def __init__(self, env, death_penalty=DEATH_PENALTY):
        super().__init__(env)
        self.death_penalty = death_penalty
        self.lives = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = read_info(self.env).get("lives")
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        lives = info.get("lives")
        lost_life = lives is not None and self.lives is not None and lives < self.lives
        died = (
            info.get("playerState", 0) == self.PLAYER_STATE_DYING
            or lost_life
        )
        if lives is not None:
            self.lives = lives

        if died:
            reward -= self.death_penalty
            terminated = True

        return obs, reward, terminated, truncated, info


class PowerUpRewardWrapper(gym.Wrapper):
    """One-time bonus for gaining a power-up, one-time penalty for losing one."""
    def __init__(self, env, pickup_reward=POWERUP_PICKUP, loss_penalty=POWERUP_LOSS):
        super().__init__(env)
        self.pickup_reward = pickup_reward
        self.loss_penalty = loss_penalty
        self.prev_powerup = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Read from game data: reset()'s info may be empty, which would make the
        # first step look like a fresh pickup if the save state starts powered up.
        self.prev_powerup = read_info(self.env).get("powerup", 0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        current = info.get("powerup", 0)

        if current > self.prev_powerup:
            reward += self.pickup_reward * (current - self.prev_powerup)
        elif current < self.prev_powerup and not terminated:
            # Not on the death step: dying already has its own (single) penalty.
            reward -= self.loss_penalty

        self.prev_powerup = current
        return obs, reward, terminated, truncated, info


class ProgressWrapper(gym.Wrapper):
    """Forward progress + time penalty + backward penalty + stagnation cut-off.

    Replaces SpeedAndVerticality + StagnationPenalty. X is read once per step from
    read_x(), so progress, backward penalty and stagnation always agree.
    """
    def __init__(self, env,
                 progress_per_px=PROGRESS_PER_PX,
                 time_penalty=TIME_PENALTY,
                 left_penalty_per_px=LEFT_PENALTY_PER_PX,
                 teleport_px=TELEPORT_PX,
                 max_stagnant_steps=STAGNATION_STEPS,
                 stagnation_penalty_per_step=STAGNATION_PENALTY_PER_STEP,
                 stagnation_kill_penalty=STAGNATION_KILL_PENALTY):
        super().__init__(env)
        self.progress_per_px = progress_per_px
        self.time_penalty = time_penalty
        self.left_penalty_per_px = left_penalty_per_px
        self.teleport_px = teleport_px
        self.max_stagnant_steps = max_stagnant_steps
        self.stagnation_penalty_per_step = stagnation_penalty_per_step
        self.stagnation_kill_penalty = stagnation_kill_penalty
        self.max_x = 0
        self.prev_x = 0
        self.stagnant_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.max_x = self.prev_x = read_x(self.env)
        self.stagnant_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        x = read_x(self.env)
        dx = x - self.prev_x
        self.prev_x = x

        if abs(dx) > self.teleport_px:
            # Pipe / door / level transition: re-anchor, no reward and no penalty.
            self.max_x = x
            self.stagnant_steps = 0
        else:
            if dx < 0:
                reward -= self.left_penalty_per_px * (-dx)

            if x > self.max_x:
                reward += self.progress_per_px * (x - self.max_x)  # only the new frontier
                self.max_x = x
                self.stagnant_steps = 0
            else:
                self.stagnant_steps += 1

        reward -= self.time_penalty

        if self.stagnant_steps >= self.max_stagnant_steps:
            reward -= self.stagnation_penalty_per_step
            if self.stagnant_steps >= self.max_stagnant_steps * 2:
                reward -= self.stagnation_kill_penalty
                terminated = True
                info["stagnation_kill"] = True

        return obs, reward, terminated, truncated, info


class RunningRewardWrapper(gym.Wrapper):
    """Small bonus for running fast / sustaining max speed, small cost per jump press."""
    def __init__(self, env, run_threshold=30, max_speed=37,
                 run_bonus=RUN_BONUS, max_speed_bonus=MAX_SPEED_BONUS,
                 streak_bonus=STREAK_BONUS, streak_cap=STREAK_CAP,
                 jump_penalty=JUMP_PENALTY):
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

        speed = info.get("xSpeed", 0)    # signed (|i1) in data.json: left is negative

        if speed >= self.run_threshold:
            reward += self.run_bonus * min(speed / self.max_speed, 1.0)
        if speed >= self.max_speed:
            self.streak = min(self.streak + 1, self.streak_cap)
            reward += self.max_speed_bonus + self.streak_bonus * self.streak
        else:
            self.streak = 0

        # Charge once per jump press, not per step the button is held
        jumping = int(action) in JUMP_ACTIONS
        if jumping and not self.prev_jump:
            reward -= self.jump_penalty
        self.prev_jump = jumping

        return obs, reward, terminated, truncated, info


class CompletionWrapper(gym.Wrapper):
    """Ends the episode when the level is cleared and pays a bounded bonus,
    larger the fewer agent steps it took. (No scenario "done" condition needed.)"""
    def __init__(self, env, max_steps=4500, bonus=COMPLETION_BONUS,
                 per_step_saved=COMPLETION_SPEED_BONUS_PER_STEP):
        super().__init__(env)
        self.max_steps = max_steps
        self.bonus = bonus
        self.per_step_saved = per_step_saved
        self.steps = 0

    def reset(self, **kwargs):
        self.steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        if info.get("levelCleared", 0) > 0:      # same variable the scenario ends the episode on
            reward += self.bonus + self.per_step_saved * max(self.max_steps - self.steps, 0)
            terminated = True
        return obs, reward, terminated, truncated, info

