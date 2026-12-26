
import numpy as np
from models import MLP, Adam

def action_probabilities(logits, valid):
    valid = np.asarray(valid, dtype=bool)
    if not valid.any(axis=-1).all():
        raise ValueError("No valid action")
    logits = np.where(valid, logits, -np.inf)
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)

def generalized_advantage(rewards, values, gamma, lam):
    
    adv = np.zeros_like(values)
    carry = 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma*(values[t+1] if t+1 < len(values) else 0.) - values[t]
        carry = delta + gamma*lam*carry
        adv[t] = carry
    return adv, adv+values

class PPOPolicy:
    def __init__(self, n_agents, obs_dim, n_actions, cfg, rng):
        self.cfg = cfg
        self.actors = [MLP(obs_dim, cfg.hidden_dim, n_actions, rng) for _ in range(n_agents)]
        self.values = [MLP(obs_dim, cfg.hidden_dim, 1, rng) for _ in range(n_agents)]
        self.actor_opts = [Adam(m.p, cfg.policy_lr) for m in self.actors]
        self.value_opts = [Adam(m.p, cfg.policy_lr) for m in self.values]

    def probabilities(self, obs, valid):
        return np.stack([action_probabilities(m.forward(obs[..., i, :])[0],
                                             valid[..., i, :])
                         for i, m in enumerate(self.actors)], axis=-2)

    def act(self, obs, valid, rng):
        prob = self.probabilities(obs, valid)
        actions = np.array([rng.choice(len(row), p=row) for row in prob])
        return actions, np.log(np.maximum(prob[np.arange(len(actions)), actions], 1e-30))

    def update(self, trajectory):
        if trajectory.masks is not None:
            raise ValueError("PPO must receive unmasked trajectories only")
        cfg = self.cfg
        actor_losses = []
        for i, (actor, value, ao, vo) in enumerate(
                zip(self.actors, self.values, self.actor_opts, self.value_opts)):
            x = trajectory.observations[:, i]
            valid = trajectory.valid[:, i]
            actions = trajectory.actions[:, i]
            old_logp = trajectory.policy_logp[:, i]
            adv, targets = generalized_advantage(trajectory.rewards,
                value.forward(x)[0][:, 0], cfg.gamma, cfg.gae_lambda)
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            rows = np.arange(len(x))
            for _ in range(cfg.ppo_epochs):
                logits, cache = actor.forward(x)
                p = action_probabilities(logits, valid)
                logp = np.log(np.maximum(p[rows, actions], 1e-30))
                ratio = np.exp(logp-old_logp)
                clipped = np.clip(ratio, 1-cfg.ppo_clip, 1+cfg.ppo_clip)
                actor_losses.append(float(-np.mean(np.minimum(ratio*adv, clipped*adv))))
                active = np.where(adv >= 0, ratio <= 1+cfg.ppo_clip, ratio >= 1-cfg.ppo_clip)
                dlogp = -adv*ratio*active/len(x)
                grad = -p.copy()
                grad[rows, actions] += 1
                _, g = actor.backward(cache, dlogp[:, None]*grad)
                ao.step(g)
                predicted, vc = value.forward(x)
                _, g = value.backward(vc, 2*(predicted[:, 0]-targets)[:, None]/len(x))
                vo.step(g)
        return float(np.mean(actor_losses))
