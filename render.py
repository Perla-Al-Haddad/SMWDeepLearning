import cv2
import numpy as np
import gymnasium as gym

from utils.utils import obs_to_rgb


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
