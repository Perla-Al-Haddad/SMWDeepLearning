import torch
from stable_baselines3 import DQN
from models.base import BaseModel


class DQNModel(BaseModel):

    def __init__(self, load_path, venv, buffer_size=15_000, device=None):
        self.buffer_size = buffer_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(load_path, venv)

    def _create_model(self, load_path, venv):
        tensorboard_log = "./data/output/tensorboard_logs/"
        if load_path:
            model = DQN.load(
                load_path,
                env=venv,
                device=self.device,
                tensorboard_log=tensorboard_log,
            )
        else:
            model = DQN(
                policy="CnnPolicy",
                env=venv,
                device=self.device,
                tensorboard_log=tensorboard_log,
                learning_rate=1e-4,
                buffer_size=self.buffer_size,
                learning_starts=5_000,
                batch_size=64,
                tau=1.0,
                gamma=0.99,
                train_freq=4,
                gradient_steps=1,
                target_update_interval=5_000,
                exploration_fraction=0.15,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.05,
                max_grad_norm=10.0,
                optimize_memory_usage=True,
                replay_buffer_kwargs={"handle_timeout_termination": False},
                verbose=1,
            )
        return model