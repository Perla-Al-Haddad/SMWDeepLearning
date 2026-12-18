# Super Mario World DL

https://github.com/user-attachments/assets/d820fd2a-25f3-4bcc-bac2-536336ec4712

[description]

The rest of the result videos and the baseline can be found in this repo in the media folder.

## Setup

The project must be run on Linux or WSL due to stable-retro dependencies.

``` bash
git clone https://github.com/Perla-Al-Haddad/DeepLearning.git
```

Create the virtual environment and install the project requirements:
``` bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# update data.json config of stable retro with our config. This allows the program to read the correct data from ram.
cp data/input/config/data.json .venv/lib/python3.12/site-packages/stable_retro/data/stable/SuperMarioWorld-Snes-v0/
```

## Commands

### Start a new training session:

``` bash
python main.py --levels [ListOfLevels]
```

*example:*
``` bash
python main.py --levels DonutPlains1 YoshiIsland1 
```

Include the `--view` argument to show a window of the model training in real time. Do not include it when training for long periods of time.

### Continue training on existing weights:

``` bash
python main.py --levels [ListOfLevels] --load-path [PathToCheckpointZipFile]
```

*example:*
``` bash
python main.py --levels DonutPlains1 --view --load-path data/output/checkpoints/mario_cnn_multilevel_160000_steps.zip
```

### Include custom states in training queue:

``` bash
python train.py --levels [ListOfLevels] --state-dirs [LevelName=StatesDirectory]
```

*example:*
``` bash
python train.py --levels DonutPlains1 YoshiIsland1 --state-dirs DonutPlains1=states/custom_states_donutPlains1
```

### Evaluate Model

``` bash
python train.py --levels [ListOfLevels] --load-path [PathToCheckpointZipFile] --eval [NumberOfValidationIterations]
```

*example:*
``` bash
python train.py --levels DonutPlains1 --load-path checkpoints/mario_cnn_multilevel_8480000_steps.zip --eval 100
```

### To visualise all generated statistics for training sessions

``` bash
tensorboard --logdir ./tensorboard_logs/
```

![Tensorboard_example](media/Tensorboard_example.png)