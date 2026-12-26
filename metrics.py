
import numpy as np

def final_average_reward(episode_rewards):
    
    return float(np.mean([np.sum(r) for r in episode_rewards]))

def coordination_robustness(reference, perturbed):
    
    p, q = np.asarray(reference, float), np.asarray(perturbed, float)
    if (p.shape != q.shape or p.ndim < 1 or np.any(p < 0) or np.any(q < 0)
            or not np.allclose(p.sum(axis=-1), 1) or not np.allclose(q.sum(axis=-1), 1)):
        raise ValueError("Supply matching normalized action distributions")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(np.where(p > 0, p*np.log(p/q), 0.), axis=-1)

def critical_state_quality(reference_returns, perturbed_returns, *, normalization):
   
    ref, pert, denom = map(lambda x: np.asarray(x, float),
                          (reference_returns, perturbed_returns, normalization))
    if np.any(denom <= 0):
        raise ValueError("Positive normalization required")
    return float(100*np.mean((ref-pert)/denom))

def inter_agent_fidelity(alignment_scores):
   
    scores = np.asarray(alignment_scores, float)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError("Provide finite behavioral-alignment scores")
    return float(scores.mean())

def rank_states(final_keep_probabilities, count):
    
    p = np.asarray(final_keep_probabilities, float)
    if p.ndim != 2 or not 0 <= count <= len(p):
        raise ValueError("Expected [states, agents] probabilities and valid count")
    return np.argsort(-p.mean(axis=1), kind="stable")[:count]
