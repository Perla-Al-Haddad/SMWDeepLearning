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

FRAME_SKIP = 4
STICK_PROB = 0.25
N_STACK = 4
OBS_W, OBS_H = 128, 112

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

REWARD_CONSTANTS = [
    "PROGRESS_PER_PX", "TIME_PENALTY", "LEFT_PENALTY_PER_PX", "TELEPORT_PX", "STAGNATION_STEPS",
    "STAGNATION_PENALTY_PER_STEP", "STAGNATION_KILL_PENALTY", "DEATH_PENALTY", "COMPLETION_BONUS",
    "COMPLETION_SPEED_BONUS_PER_STEP", "POWERUP_PICKUP", "POWERUP_LOSS", "RUN_BONUS",
    "MAX_SPEED_BONUS", "STREAK_BONUS", "STREAK_CAP", "JUMP_PENALTY",
]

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
