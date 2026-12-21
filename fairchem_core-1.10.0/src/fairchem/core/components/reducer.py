
from __future__ import annotations

from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig

from fairchem.core.components.utils import ManagedAttribute

if TYPE_CHECKING:
    from fairchem.core.components.runner import Runner


class Reducer(metaclass=ABCMeta):

    job_config = ManagedAttribute(enforced_type=DictConfig)
    runner_config = ManagedAttribute(enforced_type=DictConfig)

    @property
    @abstractmethod
    def runner_type(self) -> type[Runner]:
        raise NotImplementedError

    @abstractmethod
    def reduce(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def save_state(self, checkpoint_location: str, is_preemption: bool = False) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load_state(self, checkpoint_location: str | None) -> None:
        raise NotImplementedError


class MockReducer(Reducer):

    @property
    def runner_type(self):
        from fairchem.core.components.runner import MockRunner

        return MockRunner

    def reduce(self) -> Any:
        runner_path = self.runner_config.pop("_target_")
        print(
            f"Reducing results from runner {runner_path} with args: "
            f"{', '.join(f'{k}: {v}' for k, v in self.runner_config.items())}"
        )

    def save_state(self, checkpoint_location: str, is_preemption: bool = False) -> bool:
        pass

    def load_state(self, checkpoint_location: str | None) -> None:
        pass
