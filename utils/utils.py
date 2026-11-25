import os
import re
import gzip
import cv2
import glob
import numpy as np

from utils.constants import *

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


def s16(v):
    """Wrap a 16-bit difference into the signed range."""
    return ((int(v) + 0x8000) & 0xFFFF) - 0x8000


def on_screen(x, y, w, h):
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
