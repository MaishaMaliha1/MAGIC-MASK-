
from dataclasses import dataclass
import numpy as np
from data_set import uniform_actions

@dataclass(frozen=True)
class InterventionResult:
    reference: float
    individual: np.ndarray
    joint: float
    branches: int

    @property
    def individual_drops(self):
        return self.reference - self.individual

    @property
    def joint_drop(self):
        return self.reference - self.joint

    @property
    def criticality(self):
        return float(self.joint_drop - self.individual_drops.sum())

def probe(env, policy, snapshot, *, K, gamma, rng):
  
    if K < 1:
        raise ValueError("K must be positive")
    original = env.snapshot()
    def rollout(condition):
        env.restore(snapshot)
        env.reseed(int(rng.integers(0, 2**32)))
        branch_rng = np.random.default_rng(int(rng.integers(0, 2**32)))
        total, discount, t, done = 0., 1., 0, False
        while not done:
            valid = env.valid_actions()
            acts, _ = policy.act(env.observations(), valid, branch_rng)
            acts = np.array(acts, copy=True)
            if t == 0 and condition is not None:
                random = uniform_actions(valid, branch_rng)
                if condition == "all":
                    acts = random
                else:
                    acts[condition] = random[condition]
            reward, done = env.step(acts)
            total += discount*reward
            discount *= gamma
            t += 1
        return total
    try:
        means = [float(np.mean([rollout(c) for _ in range(K)]))
                 for c in [None, *range(env.n_agents), "all"]]
        return InterventionResult(means[0], np.array(means[1:-1]), means[-1],
                                  K*(env.n_agents+2))
    finally:
        env.restore(original)
