import random
import numpy as np
import gymnasium as gym
import stable_retro as retro

from contextlib import nullcontext

from utils.constants import FULL_RUN_PROB
from utils.utils import load_state_dir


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
        weights = [best - avg[lvl] + 0.1 for lvl in self.level_states]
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
            self.env.unwrapped.initial_state = state
            return name
        self.env.unwrapped.load_state(
            f"{self.current_level}.state", inttype=retro.data.Integrations.ALL
        )
        return "full"

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        if info.get("levelCleared", 0) > 0:
            self.ep_cleared = True
        info["level"] = self.current_level
        info["start"] = self.current_start
        return obs, 0.0, terminated, truncated, info
