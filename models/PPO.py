from models.base import BaseModel

from stable_baselines3 import PPO


class PPOModel(BaseModel):

    def _create_model(self, load_path, venv):
        if load_path:
            # gamma, clip_range, ent_coef, ... are restored from the saved zip
            model = PPO.load(load_path, env=venv, device="cuda")
        else:
            model = PPO(
                policy="CnnPolicy",
                env=venv,
                device="cuda",
                tensorboard_log="./data/output/tensorboard_logs/",
                learning_rate=2.5e-4,
                n_steps=512,       # 512 steps * num_envs per update
                batch_size=256,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                vf_coef=0.5,
                verbose=1,
            )
        return model