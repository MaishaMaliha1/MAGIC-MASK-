
import numpy as np

def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -60., 60.)))

class MLP:
    def __init__(self, in_dim, hidden, out_dim, rng):
        self.p = [rng.normal(0, 1 / np.sqrt(in_dim), (in_dim, hidden)),
                  np.zeros(hidden),
                  rng.normal(0, .5 / np.sqrt(hidden), (hidden, out_dim)),
                  np.zeros(out_dim)]

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        w, b, v, c = self.p
        h = np.tanh(x @ w + b)
        return h @ v + c, (x, h)

    def backward(self, cache, dy):
        x, h = cache
        w, _, v, _ = self.p
        dh = (dy @ v.T) * (1 - h * h)
        return dh @ w.T, [x.T @ dh, dh.sum(axis=0), h.T @ dy, dy.sum(axis=0)]

class Adam:
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        if len(grads) != len(self.params) or not all(np.all(np.isfinite(g)) for g in grads):
            raise FloatingPointError("Invalid gradients")
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[:] = .9*m + .1*g
            v[:] = .999*v + .001*g*g
            p -= self.lr * (m/(1-.9**self.t)) / (np.sqrt(v/(1-.999**self.t))+1e-8)

class MaskSystem:
    def __init__(self, n_agents, obs_dim, cfg, rng):
        self.cfg = cfg
        self.masks = [MLP(obs_dim, cfg.embedding_dim, 1, rng) for _ in range(n_agents)]
        self.coupler = MLP(n_agents, cfg.hidden_dim, 1, rng)
        self.optimizer = Adam([p for m in self.masks+[self.coupler] for p in m.p], cfg.mask_lr)

    def forward(self, obs):
        
        outputs = [m.forward(obs[:, i]) for i, m in enumerate(self.masks)]
        raw = sigmoid(np.concatenate([o[0] for o in outputs], axis=1))
        z = np.stack([o[1][1] for o in outputs], axis=1)
        c_logits, cc = self.coupler.forward(raw)
        c = sigmoid(c_logits)
        coupled = raw + self.cfg.beta*c*(1-raw)
        return coupled, z, (raw, c, cc, [o[1] for o in outputs])

    def gradients(self, cache, d_coupled):
        raw, c, cc, mask_caches = cache
        beta = self.cfg.beta
        dc = (d_coupled * beta*(1-raw)).sum(axis=1, keepdims=True)
        cross, cg = self.coupler.backward(cc, dc*c*(1-c))
        dm = (d_coupled*(1-beta*c) + cross)*raw*(1-raw)
        grads = []
        for i, (model, mc) in enumerate(zip(self.masks, mask_caches)):
            _, g = model.backward(mc, dm[:, i:i+1])
            grads.extend(g)
        return grads + cg

class CoordinationCritic:
    def __init__(self, state_dim, cfg, rng):
        self.net = MLP(state_dim, cfg.hidden_dim, 1, rng)
        self.optimizer = Adam(self.net.p, cfg.critic_lr)

    def predict(self, states):
        return self.net.forward(states)[0][:, 0]

    def update(self, states, targets):
        y, cache = self.net.forward(states)
        err = y[:, 0] - np.asarray(targets)
        _, grads = self.net.backward(cache, (2*err/len(err))[:, None])
        self.optimizer.step(grads)
        return float(np.mean(err**2))
