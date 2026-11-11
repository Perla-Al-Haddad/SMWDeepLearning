import argparse
import glob
import gzip
import inspect
import json
import multiprocessing as mp
import os
import random
import re
from collections import defaultdict, deque
from contextlib import nullcontext

import cv2
import gymnasium as gym
import numpy as np
import stable_retro as retro
import torch
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

# WSL compatibility fixes
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# =============================================================================
# REWARD CONFIG
# Everything is expressed relative to forward progress (PROGRESS_PER_PX), so the
# progress signal stays the dominant term. Tune the numbers here, in one place.
# =============================================================================

PROGRESS_PER_PX = 0.1          # reward per new pixel gained past the furthest x
TIME_PENALTY = 0.02            # per agent step

LEFT_PENALTY_PER_PX = 0.2      # moving backwards (mild: backing up for a run-up is legit)
TELEPORT_PX = 64               # |dx| above this in one agent step = pipe/door/transition, ignored

STAGNATION_STEPS = 50          # agent steps without a new max x before penalties start
STAGNATION_PENALTY_PER_STEP = 0.2
STAGNATION_KILL_PENALTY = 20.0 # applied once when the episode is cut after 2 * STAGNATION_STEPS

DEATH_PENALTY = 50.0           # applied exactly once, in DeathWrapper only

COMPLETION_BONUS = 50.0                  # one-time bonus for clearing the level (CompletionWrapper)
COMPLETION_SPEED_BONUS_PER_STEP = 0.01   # extra per agent step left before the time limit

POWERUP_PICKUP = 5.0           # one-time bonus per power-up level gained (no per-step "hold" reward)
POWERUP_LOSS = 6.0             # slightly > pickup so getting hit on purpose never pays

RUN_BONUS = 0.1               # scaled by speed / MAX_SPEED
MAX_SPEED_BONUS = 0.1
STREAK_BONUS = 0.001           # per consecutive step at max speed (capped by STREAK_CAP)
STREAK_CAP = 100
JUMP_PENALTY = 0.0             # once per jump *press*, not per held step

CHECKPOINT_EVERY_TIMESTEPS = 160_000   # total env steps (converted to callback calls below)

# For levels with custom start states: chance that an episode starts at the normal level start
FULL_RUN_PROB = 0.8

# Env stack settings (used by make_retro / main and recorded in run_config.json)
FRAME_SKIP = 4
STICK_PROB = 0.25
N_STACK = 4
OBS_W, OBS_H = 128, 112
RUN_CONFIG_NAME = "run_config.json"


# =============================================================================
# ACTIONS
# =============================================================================
# SNES button order: B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, L, R, X

ACTIONS = [
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right + Run (Y)
    [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # Right + Run + Jump
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Jump straight up
    # [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # Right + Run + Spin Jump
    # [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Left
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

# Derived from the table, so it stays correct when you enable/disable actions:
# any action that presses B (index 0) or A (index 8) counts as a jump.
JUMP_ACTIONS = {i for i, a in enumerate(ACTIONS) if a[0] or a[8]}


# =============================================================================
# HELPERS
# =============================================================================

def read_info(env):
    """Current game variables from data.json.

    reset() in stable-retro doesn't reliably return them, so wrappers that need
    an initial value read it from here instead of from reset()'s info dict.
    """
    return env.unwrapped.data.lookup_all()


def read_x(env):
    """Mario's 16-bit X position in the level (SMW RAM $94/$95).

    Single source of truth for every wrapper that cares about progress.
    """
    ram = env.unwrapped.get_ram()
    return int(ram[0x94]) | (int(ram[0x95]) << 8)


def guess_vecnormalize_path(model_path):
    """Find the VecNormalize stats saved with a model checkpoint (if they exist):
    mario_x_160000_steps.zip -> mario_x_vecnormalize_160000_steps.pkl
    mario_x_final.zip        -> mario_x_final_vecnormalize.pkl"""
    m = re.match(r"(.*)_(\d+)_steps\.zip$", model_path)
    if m:
        candidate = f"{m.group(1)}_vecnormalize_{m.group(2)}_steps.pkl"
    elif model_path.endswith("_final.zip"):
        candidate = model_path[:-len(".zip")] + "_vecnormalize.pkl"
    else:
        return None
    return candidate if os.path.exists(candidate) else None


def load_state_file(path):
    """Read an emulator save state. stable-retro stores them gzip-compressed; fall back to raw bytes."""
    try:
        with gzip.open(path, "rb") as fh:
            return fh.read()
    except OSError:                      # not gzip (BadGzipFile is an OSError)
        with open(path, "rb") as fh:
            return fh.read()


def load_state_dir(directory):
    """All *.state files of a folder -> sorted list of (name, bytes)."""
    paths = sorted(glob.glob(os.path.join(directory, "*.state")))
    if not paths:
        raise FileNotFoundError(f"No .state files found in {directory!r}")
    return [(os.path.splitext(os.path.basename(p))[0], load_state_file(p)) for p in paths]


# =============================================================================
# WRAPPERS
# =============================================================================

# -----------------------------------------------------------------------------
# Entity hitboxes read from SMW RAM (native 256x224 screen coordinates)
# -----------------------------------------------------------------------------

NATIVE_W, NATIVE_H = 256, 224
N_SPRITE_SLOTS = 12

# Sprite status: 8 = alive/normal, 9 = stunned (carryable shell), A = kicked shell, B = carried.
# Stunned and carried shells are harmless, so only 8 and A count as threats.
HOSTILE_STATUSES = (0x08, 0x0A)

# Alive sprites that are NOT threats (power-ups, goal). Best-effort list: check it against a
# sprite list (e.g. SMW Central) and extend it with anything else you don't want in red.
NON_HOSTILE_SPRITE_IDS = {0x74, 0x75, 0x76, 0x77, 0x78, 0x7B}

# (x_offset, y_offset, width, height) relative to the sprite's position.
DEFAULT_SPRITE_BOX = (0, 0, 16, 16)
SPRITE_BOX_OVERRIDES = {
    # sprite_id: (x_off, y_off, w, h),   e.g. big enemies
}

# Same format, relative to Mario's position ($94/$96). These are approximations:
# calibrate them with the side-by-side PNG dump (the raw-frame half shows the box on the sprite).
MARIO_BOXES = {
    "small":       (2, 16, 12, 16),
    "big":         (2, 4, 12, 28),
    "big_ducking": (2, 14, 12, 18),
}


def _s16(v):
    """Wrap a 16-bit difference into the signed range."""
    return ((int(v) + 0x8000) & 0xFFFF) - 0x8000


def _on_screen(x, y, w, h):
    return x + w > 0 and x < NATIVE_W and y + h > 0 and y < NATIVE_H


def obs_to_rgb(obs, out_w=NATIVE_W, out_h=NATIVE_H):
    """Composite the observation channels into an RGB image for humans:
    white background, black outlines, red enemies, blue Mario (nearest-neighbour upscaled)."""
    view = np.full(obs.shape[:2] + (3,), 255, np.uint8)
    view[obs[..., 0] > 0] = (0, 0, 0)
    if obs.shape[-1] >= 3:
        view[obs[..., 1] > 0] = (255, 0, 0)
        view[obs[..., 2] > 0] = (0, 0, 255)
    return cv2.resize(view, (out_w, out_h), interpolation=cv2.INTER_NEAREST)


class SMWEntityReader:
    """Returns (enemy_boxes, mario_box) as (x, y, w, h) in native screen pixels.

    If you already have your own source of enemy positions, subclass this (or pass any object
    with a read(ram) method) and keep the same return format.
    """
    def read(self, ram):
        cam_x = int(ram[0x1A]) | (int(ram[0x1B]) << 8)   # layer 1 scroll
        cam_y = int(ram[0x1C]) | (int(ram[0x1D]) << 8)
        return self._enemy_boxes(ram, cam_x, cam_y), self._mario_box(ram, cam_x, cam_y)

    def _enemy_boxes(self, ram, cam_x, cam_y):
        n = N_SPRITE_SLOTS
        ids = ram[0x9E:0x9E + n]
        status = ram[0x14C8:0x14C8 + n]
        x_lo, x_hi = ram[0xE4:0xE4 + n], ram[0x14E0:0x14E0 + n]
        y_lo, y_hi = ram[0xD8:0xD8 + n], ram[0x14D4:0x14D4 + n]

        boxes = []
        for i in range(n):
            if int(status[i]) not in HOSTILE_STATUSES:
                continue
            sid = int(ids[i])
            if sid in NON_HOSTILE_SPRITE_IDS:
                continue
            sx = _s16((int(x_lo[i]) | (int(x_hi[i]) << 8)) - cam_x)
            sy = _s16((int(y_lo[i]) | (int(y_hi[i]) << 8)) - cam_y)
            dx, dy, w, h = SPRITE_BOX_OVERRIDES.get(sid, DEFAULT_SPRITE_BOX)
            box = (sx + dx, sy + dy, w, h)
            if _on_screen(*box):
                boxes.append(box)
        return boxes

    def _mario_box(self, ram, cam_x, cam_y):
        mx = int(ram[0x94]) | (int(ram[0x95]) << 8)
        my = int(ram[0x96]) | (int(ram[0x97]) << 8)
        powerup = int(ram[0x19])          # 0 small, 1 big, 2 cape, 3 fire
        ducking = int(ram[0x73]) != 0
        key = "small" if powerup == 0 else ("big_ducking" if ducking else "big")
        dx, dy, w, h = MARIO_BOXES[key]
        return (_s16(mx - cam_x) + dx, _s16(my - cam_y) + dy, w, h)


class SMWDarkPixelWrapper(gym.ObservationWrapper):
    """Observation = dark-outline mask, plus (optionally) enemy and Mario hitbox channels.

    Channels (uint8, 0 or 255):  0 = outlines   1 = enemy hitboxes (red)   2 = Mario hitbox (blue)

    They are separate channels rather than a painted RGB image so the network can tell
    "enemy over a wall outline" from "wall outline" instead of seeing a blended pixel.

    debug_dir: write one PNG per saved frame (env 0 only, see make_retro). Left half = raw
    screen with the hitboxes outlined, right half = exactly what the network sees
    (white background, black outlines, red enemies, blue Mario), upscaled with nearest-neighbour.
    """
    def __init__(self, env, width=128, height=112, dark_threshold=45, close_gaps=True,
                 entity_channels=True, entity_reader=None,
                 debug_dir=None, debug_every=4, debug_max=500, env_id=0):
        super().__init__(env)
        self.width = width
        self.height = height
        self.close_gaps = close_gaps
        self.entity_channels = entity_channels
        self.entity_reader = entity_reader or SMWEntityReader()
        n_channels = 3 if entity_channels else 1
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.height, self.width, n_channels), dtype=np.uint8
        )
        self._lower = np.zeros(3, dtype=np.uint8)
        self._upper = np.full(3, dark_threshold, dtype=np.uint8)
        self.kernel = np.ones((2, 2), np.uint8)     # connects broken line pixels

        self.debug_dir = debug_dir
        self.debug_every = max(int(debug_every), 1)
        self.debug_max = debug_max
        self.env_id = env_id
        self._calls = 0
        self._saved = 0
        if self.debug_dir:
            os.makedirs(self.debug_dir, exist_ok=True)

    def observation(self, frame):
        mask = cv2.inRange(frame, self._lower, self._upper)
        if self.close_gaps:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        if mask.shape != (self.height, self.width):
            mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        enemies, mario = [], None
        if self.entity_channels or self.debug_dir:
            enemies, mario = self.entity_reader.read(self.env.unwrapped.get_ram())

        if self.entity_channels:
            obs = np.stack(
                [mask, self._draw_boxes(enemies), self._draw_boxes([mario])], axis=-1
            )
        else:
            obs = mask[..., None]

        if self.debug_dir:
            self._maybe_dump(frame, obs, enemies, mario)
        return obs

    def _draw_boxes(self, boxes):
        """Filled rectangles drawn straight at observation resolution (no resize blur)."""
        canvas = np.zeros((self.height, self.width), np.uint8)
        sx, sy = self.width / NATIVE_W, self.height / NATIVE_H
        for x, y, w, h in boxes:
            x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
            x1 = max(int(np.ceil((x + w) * sx)), x0 + 1)
            y1 = max(int(np.ceil((y + h) * sy)), y0 + 1)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, self.width), min(y1, self.height)
            if x1 > x0 and y1 > y0:
                canvas[y0:y1, x0:x1] = 255
        return canvas

    def _maybe_dump(self, frame, obs, enemies, mario):
        idx = self._calls
        self._calls += 1
        if idx % self.debug_every != 0 or self._saved >= self.debug_max:
            return

        # Left: raw screen with the hitboxes outlined (to check the boxes line up with sprites)
        raw = np.ascontiguousarray(frame).copy()
        for x, y, w, h in enemies:
            cv2.rectangle(raw, (x, y), (x + w - 1, y + h - 1), (255, 0, 0), 1)
        if mario is not None:
            x, y, w, h = mario
            cv2.rectangle(raw, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 1)

        # Right: the observation, composited for humans
        view = obs_to_rgb(obs, raw.shape[1], raw.shape[0])

        sheet = np.concatenate([raw, view], axis=1)
        path = os.path.join(self.debug_dir, f"env{self.env_id}_{self._saved:05d}.png")
        cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        self._saved += 1


class AdaptiveMultiLevelWrapper(gym.Wrapper):
    """Picks the next level from the rolling clear rate of each level (1 = cleared, 0 = not).

    Level switching only: death/termination is handled by DeathWrapper.
    Scores can be shared between all subprocess envs (shared_scores + lock),
    otherwise each env keeps its own history.
    """
    def __init__(self, env, level_states, epsilon=0.25, window=10,
                 shared_scores=None, lock=None, fixed_level=None,
                 state_dirs=None, full_run_prob=FULL_RUN_PROB):
        super().__init__(env)
        self.fixed_level = fixed_level              # if set: this env always plays that level
        self.level_states = list(level_states)
        self.full_run_prob = full_run_prob
        # Custom start states per level, {level: [(name, bytes), ...]}, loaded once per process
        # (only for the level this env can play when fixed_level is set).
        self._custom_states = {
            lvl: load_state_dir(d) for lvl, d in (state_dirs or {}).items()
            if fixed_level is None or lvl == fixed_level
        }
        self.current_start = "full"
        self.epsilon = epsilon
        self.window = window
        self.shared_scores = shared_scores          # manager.dict() or None
        self.lock = lock if lock is not None else nullcontext()
        self._local_scores = {lvl: [] for lvl in self.level_states}
        self.current_level = None
        self.ep_cleared = False                     # did this episode clear the level?

    def _scores(self, lvl):
        if self.shared_scores is None:
            return self._local_scores[lvl]
        return list(self.shared_scores.get(lvl, []))

    def _record(self, lvl, score):
        with self.lock:
            scores = (self._scores(lvl) + [score])[-self.window:]
            if self.shared_scores is None:
                self._local_scores[lvl] = scores
            else:
                self.shared_scores[lvl] = scores

    def _pick_level(self):
        if self.fixed_level is not None:
            return self.fixed_level
        if len(self.level_states) == 1:
            return self.level_states[0]

        with self.lock:
            all_scores = {lvl: self._scores(lvl) for lvl in self.level_states}

        unplayed = [lvl for lvl, s in all_scores.items() if not s]
        if unplayed:
            return random.choice(unplayed)
        if random.random() < self.epsilon:
            return random.choice(self.level_states)

        avg = {lvl: float(np.mean(s)) for lvl, s in all_scores.items()}
        best = max(avg.values())
        weights = [best - avg[lvl] + 0.1 for lvl in self.level_states]  # lower clear rate -> likelier
        return random.choices(self.level_states, weights=weights, k=1)[0]

    def reset(self, **kwargs):
        if self.current_level is not None and self.fixed_level is None:
            self._record(self.current_level, 1.0 if self.ep_cleared else 0.0)

        self.current_level = self._pick_level()
        self.ep_cleared = False
        self.current_start = self._load_start_state()
        return self.env.reset(**kwargs)

    def _load_start_state(self):
        """Custom mid-level start (uniform over the level's state files) or the normal level
        start. Returns the start's name ("full" for the normal start)."""
        custom = self._custom_states.get(self.current_level)
        if custom and random.random() >= self.full_run_prob:
            name, state = random.choice(custom)
            self.env.unwrapped.initial_state = state    # consumed by RetroEnv.reset()
            return name
        self.env.unwrapped.load_state(
            f"{self.current_level}.state", inttype=retro.data.Integrations.ALL
        )
        return "full"

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info.get("levelCleared", 0) > 0:
            self.ep_cleared = True
        info["level"] = self.current_level      # read by LevelStatsCallback
        info["start"] = self.current_start
        # Whatever reward the scenario defines is ignored: all reward comes from the wrappers
        # above, and the level sampler scores levels by clear rate.
        return obs, 0.0, terminated, truncated, info


class StochasticFrameSkip(gym.Wrapper):
    """Sticky-action frame skip. Sits right above the raw env so that observation
    preprocessing only runs once per agent step instead of once per emulator frame."""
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


class SMWDiscreteActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self._actions = ACTIONS
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, act):
        return self._actions[int(act)]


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


class RewardViewerWrapper(gym.Wrapper):
    """Debug only: live window with the raw game screen (cumulative shaped reward overlaid)
    on the left and, if show_obs is True, the network's observation on the right."""
    def __init__(self, env, env_id=0, show_obs=True):
        super().__init__(env)
        self.env_id = env_id
        self.show_obs = show_obs
        self.window_name = f"Env {env_id}"
        self.cumulative_reward = 0.0
        self._window_open = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.cumulative_reward = 0.0
        self._render_overlay(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.cumulative_reward += reward
        self._render_overlay(obs)
        return obs, reward, terminated, truncated, info

    def _render_overlay(self, obs):
        if not self._window_open:
            cv2.namedWindow(self.window_name, cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(self.window_name, 500 if self.show_obs else 250, 230)
            self._window_open = True

        screen = self.env.unwrapped.get_screen()
        frame_bgr = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
        cv2.putText(
            frame_bgr, f"E{self.env_id} R:{self.cumulative_reward:.1f}", (5, 220),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA
        )
        if self.show_obs:
            view = obs_to_rgb(obs, screen.shape[1], screen.shape[0])
            frame_bgr = np.concatenate([frame_bgr, cv2.cvtColor(view, cv2.COLOR_RGB2BGR)], axis=1)

        cv2.imshow(self.window_name, frame_bgr)
        cv2.waitKey(1)

    def close(self):
        if self._window_open:
            cv2.destroyWindow(self.window_name)
            self._window_open = False
        super().close()


# =============================================================================
# ENVIRONMENT BUILDER
# =============================================================================

def make_retro(game, level_states, scenario=None, max_episode_steps=4500, env_id=0,
               view=False, shared_scores=None, lock=None, obs_kwargs=None, fixed_level=None,
               state_dirs=None, full_run_prob=FULL_RUN_PROB):
    env = retro.make(
        game,
        scenario=scenario,
        inttype=retro.data.Integrations.ALL,   # custom integration: variables + states
        render_mode=None,
    )

    # 1. Level switching (sees every emulator frame -> raw episode reward)
    env = AdaptiveMultiLevelWrapper(env, level_states, fixed_level=fixed_level,
                                    shared_scores=shared_scores, lock=lock,
                                    state_dirs=state_dirs, full_run_prob=full_run_prob)

    # 2. Frame skip right above the emulator, so everything above runs once per 4 frames
    env = StochasticFrameSkip(env, n=FRAME_SKIP, stickprob=STICK_PROB)

    # 3. Observation: 112x128, channels = outlines / enemy hitboxes / Mario hitbox
    #    (preprocessed once per agent step)
    obs_kw = dict(obs_kwargs or {})
    if env_id != 0:
        obs_kw["debug_dir"] = None       # only env 0 writes PNGs
    env = SMWDarkPixelWrapper(env, width=OBS_W, height=OBS_H, env_id=env_id, **obs_kw)

    # 4. Actions
    env = SMWDiscreteActionWrapper(env)

    # 5. Reward shaping (death handled in exactly one place)
    env = DeathWrapper(env)
    env = PowerUpRewardWrapper(env)
    env = ProgressWrapper(env)
    env = RunningRewardWrapper(env)
    env = CompletionWrapper(env, max_steps=max_episode_steps or 4500)

    if view:
        env = RewardViewerWrapper(env, env_id=env_id)

    # 6. Limits & monitoring
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)

    env = Monitor(env)
    return env


def make_env_fn(game, scenario, level_states, env_id, view, shared_scores, lock,
                obs_kwargs=None, fixed_level=None, state_dirs=None, full_run_prob=FULL_RUN_PROB):
    def _init():
        return make_retro(game=game, scenario=scenario, level_states=level_states,
                          env_id=env_id, view=view,
                          shared_scores=shared_scores, lock=lock, obs_kwargs=obs_kwargs,
                          fixed_level=fixed_level, state_dirs=state_dirs,
                          full_run_prob=full_run_prob)
    return _init


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================

class LevelStatsCallback(BaseCallback):
    """Per-level stats to TensorBoard over rolling windows of finished episodes.

    levels/<level>/clear_rate            only episodes that started at the normal level start
    levels/<level>/clear_rate_any_start  all episodes of the level, custom mid-level starts included
    levels/<level>/ep_rew_mean, ep_len_mean, episodes_in_window   (any start; shaped reward)
    states/<level>/<state>/clear_rate    per custom start state (shorter window: fewer episodes each)
    """
    def __init__(self, window=50, state_window=20, state_stats=True):
        super().__init__()
        self.state_stats = state_stats       # False: don't track/log per-start-state curves
        self.full = defaultdict(lambda: deque(maxlen=window))            # level -> cleared
        self.any = defaultdict(lambda: deque(maxlen=window))             # level -> (cleared, rew, len)
        self.by_state = defaultdict(lambda: deque(maxlen=state_window))  # (level, start) -> cleared

    def _on_step(self):
        for info in self.locals["infos"]:
            episode, level = info.get("episode"), info.get("level")
            if episode is None or level is None:
                continue
            start = info.get("start", "full")
            cleared = 1.0 if info.get("levelCleared", 0) > 0 else 0.0
            self.any[level].append((cleared, episode["r"], episode["l"]))
            if start == "full":
                self.full[level].append(cleared)
            elif self.state_stats:
                self.by_state[(level, start)].append(cleared)
        return True

    def _on_rollout_end(self):
        for level, hist in self.any.items():
            arr = np.array(hist, dtype=np.float64)
            self.logger.record(f"levels/{level}/clear_rate_any_start", float(arr[:, 0].mean()))
            self.logger.record(f"levels/{level}/ep_rew_mean", float(arr[:, 1].mean()))
            self.logger.record(f"levels/{level}/ep_len_mean", float(arr[:, 2].mean()))
            self.logger.record(f"levels/{level}/episodes_in_window", len(arr))
            full = self.full.get(level)
            if full:
                self.logger.record(f"levels/{level}/clear_rate", float(np.mean(full)))
        for (level, start), hist in self.by_state.items():
            # TensorBoard only: SB3's console table truncates long keys and raises on collisions
            self.logger.record(f"states/{level}/{start}/clear_rate", float(np.mean(hist)),
                               exclude="stdout")


REWARD_CONSTANTS = [
    "PROGRESS_PER_PX", "TIME_PENALTY", "LEFT_PENALTY_PER_PX", "TELEPORT_PX", "STAGNATION_STEPS",
    "STAGNATION_PENALTY_PER_STEP", "STAGNATION_KILL_PENALTY", "DEATH_PENALTY", "COMPLETION_BONUS",
    "COMPLETION_SPEED_BONUS_PER_STEP", "POWERUP_PICKUP", "POWERUP_LOSS", "RUN_BONUS",
    "MAX_SPEED_BONUS", "STREAK_BONUS", "STREAK_CAP", "JUMP_PENALTY",
]


def current_run_config(args):
    """Everything that changes what the saved policy sees or does (policy_inputs: must match when
    resuming / evaluating) or what its value function was trained on (rewards)."""
    obs_params = inspect.signature(SMWDarkPixelWrapper.__init__).parameters
    cfg = {
        "policy_inputs": {
            "actions": ACTIONS,
            "entity_channels": not args.no_entities,
            "obs_size_hw": [OBS_H, OBS_W],
            "dark_threshold": obs_params["dark_threshold"].default,
            "close_gaps": obs_params["close_gaps"].default,
            "n_stack": N_STACK,
            "frame_skip": FRAME_SKIP,
            "stick_prob": STICK_PROB,
            "mario_boxes": MARIO_BOXES,
            "default_sprite_box": DEFAULT_SPRITE_BOX,
            "sprite_box_overrides": SPRITE_BOX_OVERRIDES,
            "non_hostile_sprite_ids": sorted(NON_HOSTILE_SPRITE_IDS),
            "hostile_statuses": list(HOSTILE_STATUSES),
        },
        "rewards": {k: globals()[k] for k in REWARD_CONSTANTS},
    }
    return json.loads(json.dumps(cfg))      # normalise tuples/int keys exactly like the file will


def _diff(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            out += _diff(old.get(k), new.get(k), f"{prefix}{k}.")
        return out
    return [] if old == new else [(prefix.rstrip("."), old, new)]


def check_run_config(load_path, cfg, ignore_mismatch=False):
    """Compare the current setup with the one the checkpoint was trained with."""
    path = os.path.join(os.path.dirname(os.path.abspath(load_path)), RUN_CONFIG_NAME)
    if not os.path.exists(path):
        print(f"NOTE: no {RUN_CONFIG_NAME} next to {load_path} (older run): can't verify that the "
              "actions / observation / rewards match what it was trained with.")
        return
    with open(path) as fh:
        old = json.load(fh)
    for key, o, n in _diff(old.get("rewards"), cfg["rewards"]):
        print(f"WARNING reward setting changed since training: {key}: {o} -> {n}")
    bad = _diff(old.get("policy_inputs"), cfg["policy_inputs"])
    for key, o, n in bad:
        print(f"MISMATCH policy input/output changed since training: {key}:\n    trained: {o}\n    now:     {n}")
    if bad and not ignore_mismatch:
        raise SystemExit("Refusing to continue: this checkpoint was trained with a different "
                         "observation/action setup. Restore the old settings, or pass "
                         "--ignore-config-mismatch to go on anyway.")


def save_run_config(cfg, directory="./checkpoints"):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, RUN_CONFIG_NAME), "w") as fh:
        json.dump(cfg, fh, indent=2)


def run_evaluation(args, venv, levels):
    """Play episodes with the saved policy (no training) and print per-level results.
    Uses exactly the training env stack, so numbers compare with the TensorBoard curves."""
    model = PPO.load(args.load_path, env=venv, device="cuda")
    unique_levels = sorted(set(levels))
    quota = -(-args.eval // len(unique_levels))                 # episodes per level
    counts = defaultdict(int)
    results = defaultdict(list)                                 # (level, "full"|"custom") -> rows
    obs = venv.reset()
    while any(counts[lvl] < quota for lvl in unique_levels):
        actions, _ = model.predict(obs, deterministic=args.deterministic)
        obs, _, dones, infos = venv.step(actions)
        for info, done in zip(infos, dones):
            level = info.get("level")
            if not done or "episode" not in info or counts[level] >= quota:
                continue
            counts[level] += 1
            kind = "full" if info.get("start", "full") == "full" else "custom"
            results[(level, kind)].append((float(info.get("levelCleared", 0) > 0),
                                           info["episode"]["r"], info["episode"]["l"]))

    mode = "deterministic" if args.deterministic else "stochastic (same as training)"
    print(f"\nEvaluation of {args.load_path}: {mode}")
    print(f"{'level':<22}{'start':<8}{'episodes':>9}{'clear rate':>12}{'mean reward':>13}{'mean length':>13}")
    for (level, kind), rows in sorted(results.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        arr = np.array(rows, dtype=np.float64)
        print(f"{str(level):<22}{kind:<8}{len(arr):>9}{arr[:, 0].mean():>12.2f}"
              f"{arr[:, 1].mean():>13.1f}{arr[:, 2].mean():>13.0f}")


def preview(args, levels, obs_kwargs, state_dirs=None):
    """Run one env with a simple scripted policy (hold right+run, jump now and then) and
    write the observation PNGs, without training anything."""
    env = make_retro(args.game, levels, scenario=args.scenario, env_id=0, obs_kwargs=obs_kwargs,
                     state_dirs=state_dirs, full_run_prob=args.full_run_prob)
    env.reset()
    for t in range(args.preview):
        _, _, terminated, truncated, _ = env.step(1 if t % 30 < 12 else 0)
        if terminated or truncated:
            env.reset()
    env.close()
    print(f"Wrote PNGs to {obs_kwargs['debug_dir']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--scenario", default="config/scenario.json")
    parser.add_argument("--load-path", type=str, default=None,
                        help="Path to a .zip model to resume from (omit to start fresh)")
    parser.add_argument("--vecnormalize-path", type=str, default=None,
                        help="Path to the matching VecNormalize .pkl "
                             "(auto-detected next to a checkpoint .zip if omitted)")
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
    parser.add_argument("--ignore-config-mismatch", action="store_true",
                        help="Continue even if the checkpoint's run_config.json differs in "
                             "actions/observation settings")
    parser.add_argument("--total-timesteps", type=int, default=50_000_000)
    parser.add_argument("--view", action="store_true",
                        help="Show the reward overlay window for env 0 only")
    parser.add_argument("--no-entities", action="store_true",
                        help="Observation = outlines only (1 channel), as before; "
                             "needed to resume checkpoints trained without hitbox channels")
    parser.add_argument("--dump-frames", type=str, default=None, metavar="DIR",
                        help="Write observation PNGs from env 0 to DIR")
    parser.add_argument("--dump-every", type=int, default=4,
                        help="Save one frame every N agent steps")
    parser.add_argument("--dump-max", type=int, default=500,
                        help="Stop writing after this many PNGs")
    parser.add_argument("--preview", type=int, default=0, metavar="N",
                        help="Run N scripted steps in one env, dump PNGs and exit (no training)")
    args = parser.parse_args()

    if args.eval and not args.load_path:
        parser.error("--eval needs --load-path")
    if args.preview and not args.dump_frames:
        args.dump_frames = "obs_dump"
    obs_kwargs = dict(
        entity_channels=not args.no_entities,
        debug_dir=args.dump_frames,
        debug_every=args.dump_every,
        debug_max=args.dump_max,
    )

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

    run_cfg = current_run_config(args)
    if args.load_path:
        check_run_config(args.load_path, run_cfg, args.ignore_config_mismatch)

    if args.preview:
        preview(args, training_levels, obs_kwargs, state_dirs)
        return

    # Level scores shared between all subprocess envs (only useful with >1 level)
    manager = shared_scores = lock = None
    if not fixed and len(training_levels) > 1:
        manager = mp.Manager()
        shared_scores = manager.dict()
        lock = manager.Lock()

    env_fns = [
        make_env_fn(args.game, args.scenario, training_levels, i,
                    view=(args.view and i == 0),
                    shared_scores=shared_scores, lock=lock, obs_kwargs=obs_kwargs,
                    fixed_level=(training_levels[i % len(training_levels)] if fixed else None),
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

    if args.eval:
        # The policy never sees VecNormalize (norm_obs=False), so evaluation doesn't need its stats
        run_evaluation(args, venv, training_levels)
        venv.close()
        if manager is not None:
            manager.shutdown()
        return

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
    if args.load_path:
        # gamma, clip_range, ent_coef, ... are restored from the saved zip
        model = PPO.load(args.load_path, env=venv, device="cuda")
    else:
        model = PPO(
            policy="CnnPolicy",
            env=venv,
            device="cuda",
            tensorboard_log="./tensorboard_logs/",
            learning_rate=2.5e-4,
            n_steps=512,       # 512 steps * num_envs per update
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            verbose=1,
        )

    checkpoint_callback = CheckpointCallback(
        # save_freq counts callback calls (one per vec-env step), not total timesteps
        save_freq=max(CHECKPOINT_EVERY_TIMESTEPS // args.num_envs, 1),
        save_path="./checkpoints/",
        name_prefix="mario_cnn_multilevel",
        save_vecnormalize=True,
    )

    save_run_config(run_cfg)
    print("Starting PPO training...")
    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            log_interval=1,
            callback=CallbackList([checkpoint_callback,
                                   LevelStatsCallback(state_stats=not args.no_state_stats)]),
            reset_num_timesteps=False if args.load_path else True,
        )
    finally:
        os.makedirs("./checkpoints", exist_ok=True)
        model.save("./checkpoints/mario_cnn_multilevel_final")
        venv.save("./checkpoints/mario_cnn_multilevel_final_vecnormalize.pkl")
        venv.close()
        if manager is not None:
            manager.shutdown()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()