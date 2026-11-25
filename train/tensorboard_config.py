import numpy as np

from collections import defaultdict, deque
from stable_baselines3.common.callbacks import BaseCallback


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