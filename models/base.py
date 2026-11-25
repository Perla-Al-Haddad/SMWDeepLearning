from abc import ABC
from abc import abstractmethod

from stable_baselines3.common.base_class import BaseAlgorithm

class BaseModel(ABC):

    def __init__(self, load_path, venv):
        super().__init__()
        self.model : BaseAlgorithm = self._create_model(load_path, venv)

    @abstractmethod
    def _create_model(self, load_path, venv):
        pass
