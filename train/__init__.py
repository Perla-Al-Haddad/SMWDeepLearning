import gymnasium as gym
import stable_retro as retro

from gymnasium.wrappers import TimeLimit
from stable_baselines3.common.monitor import Monitor

from utils.utils import *
from utils.constants import *
from render import RewardViewerWrapper
from train.cnn import SMWDarkPixelWrapper
from train.multi_level_handler import AdaptiveMultiLevelWrapper
from train.rewards import RunningRewardWrapper, CompletionWrapper, DeathWrapper, PowerUpRewardWrapper, ProgressWrapper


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


def make_retro(game, level_states, scenario=None, max_episode_steps=4500, env_id=0,
               view=False, shared_scores=None, lock=None, fixed_level=None,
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
    env = SMWDarkPixelWrapper(env, width=OBS_W, height=OBS_H, env_id=env_id)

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
