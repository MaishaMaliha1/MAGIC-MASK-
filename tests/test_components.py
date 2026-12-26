import unittest
from dataclasses import replace
import numpy as np
from config import Config
from buffer import CollaborationBuffer, modulate
from counterfactuals import InterventionResult, probe
from data_set import uniform_actions
from examples.coordination_env import CoordinationEnv
from losses import mask_objective, bernoulli_kl
from metrics import coordination_robustness, critical_state_quality, rank_states
from diagnostics import matched_controls
from trainer import MagicMask

class FixedPolicy:
    def act(self, obs, valid, rng):
        return np.ones(len(obs), dtype=int), np.zeros(len(obs))

class Components(unittest.TestCase):
    def test_exact_remainders(self):
        for individual, joint, expected in [([5/6]*3,.5,0),
                ([.5]*3,.125,-.625), ([1]*3,.875,.125)]:
            r = InterventionResult(1., np.array(individual), joint, 25)
            self.assertAlmostEqual(r.criticality, expected)
    def test_probe_and_restore(self):
        env = CoordinationEnv(horizon=1)
        env.mode, env.target = 1, 1
        snapshot = env.snapshot()
        r = probe(env, FixedPolicy(), snapshot, K=1000, gamma=.99,
                  rng=np.random.default_rng(1))
        self.assertEqual(r.branches, 5000)
        self.assertEqual(r.reference, 1)
        self.assertAlmostEqual(r.criticality, -.625, delta=.10)
        self.assertEqual(snapshot, env.snapshot())
    def test_buffer(self):
        b = CollaborationBuffer(2, 1., .1)
        b.insert([0,0], .2); b.insert([0,0], -.7); b.insert([1,1], .5)
        self.assertEqual(len(b), 2)
        self.assertEqual(sorted(e[0] for e in b.entries), [.5,.7])
        p = b.proximity(np.array([[0,0]]))
        self.assertAlmostEqual(p[0], .7/.8)
        self.assertGreater(modulate(.5, p, .2)[0], .5)
    def test_loss_gradient(self):
        cfg = Config()
        p = np.array([[.3,.6,.8],[.4,.7,.5]])
        old = p*.97
        bits = np.array([[1,0,1],[0,1,0]])
        prox = np.full_like(p,.2)
        c = np.array([.4,-.8])
        def calc(x):
            terms, g = mask_objective(x, old, bits, prox, c, 2., 3., .1, cfg)
            return terms["score_surrogate"] + cfg.lambda_coord*terms["coordination"] + cfg.lambda_sparse*terms["sparsity"] + cfg.lambda_kl*terms["mask_kl"], g
        _, grad = calc(p)
        for i in np.ndindex(p.shape):
            delta = np.zeros_like(p); delta[i] = 1e-6
            numerical = (calc(p+delta)[0]-calc(p-delta)[0])/2e-6
            self.assertAlmostEqual(grad[i], numerical, places=6)
    def test_mask_network_gradient(self):
        trainer = MagicMask(CoordinationEnv(), Config())
        obs = np.random.default_rng(1).normal(size=(2,3,7))
        p, _, cache = trainer.masks.forward(obs)
        upstream = np.random.default_rng(2).normal(size=p.shape)
        grads = trainer.masks.gradients(cache, upstream)
        params = [p for m in trainer.masks.masks+[trainer.masks.coupler] for p in m.p]
        for param, grad in zip(params, grads):
            index = tuple(0 for _ in param.shape)
            original = param[index]
            param[index] = original+1e-6
            plus = (trainer.masks.forward(obs)[0]*upstream).sum()
            param[index] = original-1e-6
            minus = (trainer.masks.forward(obs)[0]*upstream).sum()
            param[index] = original
            self.assertAlmostEqual(grad[index], (plus-minus)/2e-6, places=6)
    def test_training_separation(self):
        cfg = replace(Config(), tau_high=.1, delta_coord=0., K=2, sampled_states=2)
        trainer = MagicMask(CoordinationEnv(6), cfg)
        trainer.reference_return = trainer.collect(False).discounted_return(cfg.gamma)
        masked = trainer.collect(True)
        actor_params = [p for model in trainer.policy.actors+trainer.policy.values for p in model.p]
        before = [p.copy() for p in actor_params]
        report = trainer.explain(masked)
        self.assertEqual(report["branches"], 20)
        self.assertGreater(len(trainer.buffer), 0)
        for p, q in zip(actor_params, before):
            np.testing.assert_array_equal(p, q)
        with self.assertRaises(ValueError):
            trainer.policy.update(masked)
        explanation_params = [p for m in trainer.masks.masks+[trainer.masks.coupler, trainer.critic.net] for p in m.p]
        before_aux = [p.copy() for p in explanation_params]
        trainer.policy.update(trainer.collect(False))
        self.assertTrue(any(not np.array_equal(p,q) for p,q in zip(actor_params,before)))
        for p,q in zip(explanation_params,before_aux):
            np.testing.assert_array_equal(p,q)
    def test_metrics(self):
        self.assertAlmostEqual(float(coordination_robustness([.5,.5],[.5,.5])), 0)
        self.assertTrue(np.isinf(coordination_robustness([.5,.5],[1.,0.])))
        self.assertAlmostEqual(critical_state_quality([10],[8],normalization=10),20)
        self.assertTrue(np.allclose(bernoulli_kl(.7,.7),0))
        np.testing.assert_array_equal(rank_states([[.1,.4],[.9,.8]],1),[1])
        self.assertEqual(matched_controls([[1,5,4,.5,8],[1,1,0,.5,8],
                                           [4,4,0,.5,8]],[0],1),[(0,1)])
    def test_valid_action_sampling(self):
        np.testing.assert_array_equal(uniform_actions([[False,True],[True,False]],
                                      np.random.default_rng(9)),[1,0])

if __name__ == "__main__":
    unittest.main()
