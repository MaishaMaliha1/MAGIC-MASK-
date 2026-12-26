
import numpy as np
from buffer import CollaborationBuffer, modulate
from counterfactuals import probe
from data_set import Trajectory, uniform_actions
from losses import mask_objective
from models import MaskSystem, CoordinationCritic, MLP
from ppo import PPOPolicy

class MagicMask:
    def __init__(self, env, cfg, policy=None):
        self.env, self.cfg = env, cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.policy = policy if policy is not None else PPOPolicy(
            env.n_agents, env.obs_dim, env.n_actions, cfg, self.rng)
        self.masks = MaskSystem(env.n_agents, env.obs_dim, cfg, self.rng)
        self.critic = CoordinationCritic(env.state_dim, cfg, self.rng)
        self.buffer = CollaborationBuffer(cfg.buffer_capacity, cfg.sigma, cfg.eta)
        self.reference_return = None
        self.fidelity_baseline = 0.
       
        self.previous_params = self._mask_parameters()

    def _mask_parameters(self):
        return [p.copy() for m in self.masks.masks+[self.masks.coupler] for p in m.p]

    def _previous_probabilities(self, obs):
        params = [p for m in self.masks.masks+[self.masks.coupler] for p in m.p]
        current = [p.copy() for p in params]
        try:
            for p, previous in zip(params, self.previous_params):
                p[:] = previous
            return self.masks.forward(obs)[0]
        finally:
            for p, value in zip(params, current):
                p[:] = value

    def collect(self, masked):
        env, cfg = self.env, self.cfg
        env.reset(int(self.rng.integers(0, 2**32)))
        obs, states, valid, actions, rewards, logps, snapshots = [], [], [], [], [], [], []
        bits, coupled, proximities = [], [], []
        done, t = False, 0
        proximity = np.zeros(env.n_agents)
        while not done:
            o, s, v = env.observations().copy(), env.state().copy(), env.valid_actions().copy()
            a, lp = self.policy.act(o, v, self.rng)
            if masked:
                m, z, _ = self.masks.forward(o[None])
                m = m[0]
                if t % cfg.proximity_interval == 0:
                    proximity = self.buffer.proximity(z[0])
                final = modulate(m, proximity, cfg.alpha_prox)
                b = self.rng.random(env.n_agents) < final
                a = np.where(b, a, uniform_actions(v, self.rng))
                bits.append(b); coupled.append(m); proximities.append(proximity.copy())
            obs.append(o); states.append(s); valid.append(v); actions.append(a)
            logps.append(lp); snapshots.append(env.snapshot())
            r, done = env.step(a)
            rewards.append(r)
            t += 1
        return Trajectory(np.array(obs), np.array(states), np.array(valid),
            np.array(actions), np.array(rewards), np.array(logps), snapshots,
            np.array(bits) if masked else None, np.array(coupled) if masked else None,
            np.array(proximities) if masked else None)

    def explain(self, trajectory):
        """Update only the auxiliary components using a masked episode."""
        if trajectory.masks is None:
            raise ValueError("Explanation training requires a masked trajectory")
        cfg = self.cfg
        indices = self.rng.choice(len(trajectory.rewards),
                                  min(cfg.sampled_states, len(trajectory.rewards)), replace=False)
        results = [probe(self.env, self.policy, trajectory.snapshots[i],
                         K=cfg.K, gamma=cfg.gamma, rng=self.rng) for i in indices]
        targets = np.array([r.criticality for r in results])
        critic_loss = self.critic.update(trajectory.states[indices], targets)
        c = self.critic.predict(trajectory.states)
        p, _, cache = self.masks.forward(trajectory.observations)
        old = self._previous_probabilities(trajectory.observations)
        before_update = self._mask_parameters()
        rm = trajectory.discounted_return(cfg.gamma)
        terms, grad = mask_objective(p, old, trajectory.masks, trajectory.proximity,
                                    c, rm, self.reference_return, self.fidelity_baseline, cfg)
        self.masks.optimizer.step(self.masks.gradients(cache, grad))
        self.previous_params = before_update
        self.fidelity_baseline = cfg.ema_decay*self.fidelity_baseline + (
            1-cfg.ema_decay)*terms["fidelity"]
       
        p, z, _ = self.masks.forward(trajectory.observations)
        for t, agent in zip(*np.where((p > cfg.tau_high) &
                                       (np.abs(c[:, None]) > cfg.delta_coord))):
            self.buffer.insert(z[t, agent], c[t])
        return {**terms, "critic_mse": critic_loss,
                "branches": sum(r.branches for r in results),
                "mean_abs_criticality": float(np.mean(np.abs(targets))),
                "buffer_entries": len(self.buffer)}

    def train_episode(self):
        
        if self.reference_return is None:
            self.reference_return = self.collect(False).discounted_return(self.cfg.gamma)
        masked = self.collect(True)
        report = self.explain(masked)
        unmasked = self.collect(False)
        report["ppo_loss"] = self.policy.update(unmasked)
        r = unmasked.discounted_return(self.cfg.gamma)
        self.reference_return = (self.cfg.ema_decay*self.reference_return +
                                 (1-self.cfg.ema_decay)*r)
        report.update(masked_reward=float(masked.rewards.sum()),
                      unmasked_reward=float(unmasked.rewards.sum()),
                      mean_keep=float(masked.masks.mean()))
        return report
