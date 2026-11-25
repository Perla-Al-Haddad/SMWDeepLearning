import cv2
import numpy as np
import gymnasium as gym

from utils.utils import s16, on_screen
from utils.constants import *


class SMWEntityReader:
    """Returns (enemy_boxes, mario_box) as (x, y, w, h) in native screen pixels."""
    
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
            sx = s16((int(x_lo[i]) | (int(x_hi[i]) << 8)) - cam_x)
            sy = s16((int(y_lo[i]) | (int(y_hi[i]) << 8)) - cam_y)
            dx, dy, w, h = SPRITE_BOX_OVERRIDES.get(sid, DEFAULT_SPRITE_BOX)
            box = (sx + dx, sy + dy, w, h)
            if on_screen(*box):
                boxes.append(box)
        return boxes

    def _mario_box(self, ram, cam_x, cam_y):
        mx = int(ram[0x94]) | (int(ram[0x95]) << 8)
        my = int(ram[0x96]) | (int(ram[0x97]) << 8)
        powerup = int(ram[0x19])          # 0 small, 1 big, 2 cape, 3 fire
        ducking = int(ram[0x73]) != 0
        key = "small" if powerup == 0 else ("big_ducking" if ducking else "big")
        dx, dy, w, h = MARIO_BOXES[key]
        return (s16(mx - cam_x) + dx, s16(my - cam_y) + dy, w, h)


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
                 entity_channels=True, entity_reader=None, env_id=0):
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

        self.env_id = env_id
        self._calls = 0
        self._saved = 0

    def observation(self, frame):
        mask = cv2.inRange(frame, self._lower, self._upper)
        if self.close_gaps:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        if mask.shape != (self.height, self.width):
            mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        enemies, mario = [], None
        if self.entity_channels:
            enemies, mario = self.entity_reader.read(self.env.unwrapped.get_ram())

        if self.entity_channels:
            obs = np.stack(
                [mask, self._draw_boxes(enemies), self._draw_boxes([mario])], axis=-1
            )
        else:
            obs = mask[..., None]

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
