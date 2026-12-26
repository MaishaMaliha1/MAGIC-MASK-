
from dataclasses import dataclass
from typing import Any, Protocol
import numpy as np

class Simulator(Protocol):
    n_agents: int
    n_actions: int
    obs_dim: int
    state_dim: int
    def reset(self, seed: int) -> None: ...
    def observations(self) -> np.ndarray: ...
    def state(self) -> np.ndarray: ...
    def valid_actions(self) -> np.ndarray: ...
    def snapshot(self) -> Any: ...
    def restore(self, snapshot: Any) -> None: ...
    def reseed(self, seed: int) -> None: ...
    def step(self, actions: np.ndarray) -> tuple[float, bool]: ...

@dataclass
class Trajectory:
    observations: np.ndarray
    states: np.ndarray
    valid: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    policy_logp: np.ndarray
    snapshots: list
    masks: np.ndarray | None = None
    coupled: np.ndarray | None = None
    proximity: np.ndarray | None = None

    def discounted_return(self, gamma):
        return float(np.dot(self.rewards, gamma**np.arange(len(self.rewards))))

def uniform_actions(valid, rng):
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or not valid.any(axis=1).all():
        raise ValueError("Each agent must have a valid action")
    return np.array([rng.choice(np.flatnonzero(row)) for row in valid], dtype=int)
