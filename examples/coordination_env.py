
from copy import deepcopy
import numpy as np

class CoordinationEnv:
    n_agents = 3
    n_actions = 2
    obs_dim = 7
    state_dim = 5

    def __init__(self, horizon=12):
        if horizon < 1:
            raise ValueError("Positive horizon required")
        self.horizon = horizon
        self.reset(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.mode = int(self.rng.integers(3))
        self.target = int(self.rng.integers(2))

    def state(self):
        return np.array([*np.eye(3)[self.mode], self.target, self.t/self.horizon])

    def observations(self):
        
        return np.stack([np.r_[self.state(), i/(self.n_agents-1), 1.]
                         for i in range(self.n_agents)])

    def valid_actions(self):
        return np.ones((self.n_agents, self.n_actions), dtype=bool)

    def snapshot(self):
        return self.t, self.mode, self.target, deepcopy(self.rng.bit_generator.state)

    def restore(self, snapshot):
        self.t, self.mode, self.target, state = snapshot
        self.rng.bit_generator.state = deepcopy(state)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def step(self, actions):
        if self.t >= self.horizon:
            raise RuntimeError("Episode already ended")
        acts = np.asarray(actions)
        if acts.shape != (self.n_agents,) or not np.isin(acts, [0, 1]).all():
            raise ValueError("Invalid joint action")
        hits = acts == self.target
        reward = float([hits.mean(), hits.all(), hits.any()][self.mode])
        self.t += 1
        self.mode = int(self.rng.integers(3))
        self.target = int(self.rng.integers(2))
        return reward, self.t >= self.horizon
