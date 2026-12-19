# Super Mario World DL

https://github.com/user-attachments/assets/d820fd2a-25f3-4bcc-bac2-536336ec4712

Deep reinforcement learning project comparing **PPO** and **DQN** (CNN-based agents via Stable-Baselines3 and PyTorch) trained to play *Super Mario World* (SNES) using `stable-retro`. Instead of raw RGB frames, the CNN receives stacked binary masks combining dark level outlines with RAM-extracted enemy and Mario hitboxes to improve stability and generalization across levels (`YoshiIsland1` and `DonutPlains1` for training, `YoshiIsland2` held out for validation).

The rest of the result videos and the baseline can be found in this repo in the `media` folder.

## Setup

The project must be run on Linux or WSL due to `stable-retro` dependencies.

```bash
git clone https://github.com/Perla-Al-Haddad/SMWDeepLearning.git
cd SMWDeepLearning
```

Create the virtual environment and install the project requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Update data.json config of stable-retro with our config. This allows the program to read the correct data from RAM.
cp data/input/config/data.json .venv/lib/python3.12/site-packages/stable_retro/data/stable/SuperMarioWorld-Snes-v0/
```

## Commands

### Start a new training session:

```bash
python main.py --levels [ListOfLevels]
```

*example:*
```bash
python main.py --levels DonutPlains1 YoshiIsland1
```

Include `--view` to display a live window of env 0 during training. Omit it for long training runs.

### Continue training on existing weights:

```bash
python main.py --levels [ListOfLevels] --load-path [PathToCheckpointZipFile]
```

*example:*
```bash
python main.py --levels DonutPlains1 --view --load-path data/output/checkpoints/mario_ppo_multilevel_160000_steps.zip
```

Keep the matching `*_vecnormalize_*.pkl` file next to the `.zip` checkpoint so reward normalization statistics are restored automatically (otherwise pass `--vecnormalize-path`).

### Create custom start states:

Play the game manually in real time (60 FPS) to record `.state` checkpoints right before difficult sections of a level. Because the script reads keyboard input directly via X11 (`libX11.so.6`) and opens an OpenCV window, it requires Linux or WSL with an active display server (X11/WSLg).

```bash
python utils/create_state.py
```

When prompted, enter either:
* A built-in level name (e.g., `YoshiIsland1`, `YoshiIsland2`, `DonutPlains1`) — pressing **Enter** defaults to `YoshiIsland1`.
* A folder containing existing custom states (e.g., `states/custom_states_donutPlains1`) to inspect them and save new checkpoints starting from them.

**Controls** (keyboard or clickable toolbar buttons):

| Key / Button | Action |
| :--- | :--- |
| `Left` / `Right` | Walk (hold `Shift` to run) |
| `Down` | Duck / enter pipes |
| `Up` or `Space` | Jump (SNES `B` — hold for height) |
| `Z` | Spin jump (SNES `A`) |
| `Shift` (L/R) | Hold to run / carry shells (SNES `Y`) |
| `M` or `SPRINT: ON/OFF` | Toggle auto-run (keeps `Y` held) |
| `S` or `SAVE (S)` | Save a checkpoint at the current frame |
| `R` or `<< -2s (R)` | Rewind 2 seconds (stackable up to 10 s) |
| `0` or `RESET (0)` | Reset to the level start (or active custom state) |
| `N` / `P` | Next / previous `.state` (when a custom folder is loaded) |
| `Q` or `Esc` | Quit and print the list of saved state names |

**How saving & auto-rewind work:**
* Deaths automatically trigger a 2-second rewind instead of restarting the level. The rewind buffer stores snapshots every 2 frames for up to 10 seconds (300 snapshots).
* Each save writes a gzip-compressed file named `<LevelName>_ckptXX.state` (auto-incremented so existing files are not overwritten) into `./custom_states/`.
* Before passing a directory to `--state-dirs`, group each level's `.state` files into its own folder (e.g., `states/custom_states_donutPlains1`), since `--state-dirs` loads every `*.state` file inside that folder for the specified level.

### Include custom states in training queue:

```bash
python main.py --levels [ListOfLevels] --state-dirs [LevelName=StatesDirectory]
```

*example:*
```bash
python main.py --levels DonutPlains1 YoshiIsland1 --state-dirs DonutPlains1=states/custom_states_donutPlains1
```

### Evaluate a model:

```bash
python main.py --levels [ListOfLevels] --load-path [PathToCheckpointZipFile] --eval [NumberOfValidationIterations]
```

*example:*
```bash
python main.py --levels DonutPlains1 --load-path data/output/checkpoints/mario_ppo_multilevel_8480000_steps.zip --eval 100
```

### Common optional flags (`main.py`):

* `--model {PPO,DQN}` (default: `PPO`) — choose the algorithm. For `DQN`, lower `--buffer-size` if RAM is tight (default `50000` uses ~8.5 GB with 3-channel observations).
* `--num-envs N` (default: `8`) — parallel subprocess environments (must be `>=` the number of `--levels` in the default `fixed` mode).
* `--level-mode {fixed,adaptive}` (default: `fixed`) — `fixed` assigns environments evenly across `--levels`; `adaptive` samples levels by clear rate on each reset.
* `--full-run-prob P` — probability of starting from the normal level start when `--state-dirs` is set (use `--full-run-prob 1` with `--eval` to evaluate full runs only).
* `--deterministic` — with `--eval`, take the most likely action instead of sampling.
* `--vecnormalize-path PATH` — path to the matching `VecNormalize` `.pkl` if it is not next to your `--load-path` `.zip`.

**Checkpoints & saving:** Periodic checkpoints are saved to `./data/output/checkpoints/` as `mario_<model>_multilevel_<steps>_steps.zip` (with their matching `*_vecnormalize_*.pkl`).

### Visualize training statistics:

```bash
tensorboard --logdir ./tensorboard_logs/
```

![Tensorboard_example](media/Tensorboard_example.png)
