
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    gamma: float = .99
    tau: float = .5
    delta_coord: float = .1
    tau_high: float = .8
    beta: float = .3
    alpha_prox: float = .2
    sigma: float = 1.
    eta: float = .1
    eps: float = 1e-6
    lambda_coord: float = 1.
    lambda_sparse: float = .1
    lambda_kl: float = .01
    K: int = 5
    critic_lr: float = 3e-4
    buffer_capacity: int = 10000
    proximity_interval: int = 50
   
    embedding_dim: int = 64
    hidden_dim: int = 32
    mask_lr: float = 3e-4
    policy_lr: float = 3e-4
    ppo_clip: float = .2
    gae_lambda: float = .95
    ppo_epochs: int = 4
    ema_decay: float = .9
    sampled_states: int = 4
    seed: int = 7

    def __post_init__(self):
        if min(self.K, self.buffer_capacity, self.proximity_interval,
               self.sampled_states, self.hidden_dim, self.embedding_dim, self.ppo_epochs) < 1:
            raise ValueError("Counts must be positive")
        if not (0 < self.eps < .5 and self.sigma > 0 and self.eta > 0):
            raise ValueError("Invalid numerical settings")
        if not all(0 <= x <= 1 for x in (self.beta, self.alpha_prox, self.gamma,
                    self.tau, self.tau_high, self.ema_decay, self.gae_lambda)):
            raise ValueError("Probabilities must be in [0,1]")
