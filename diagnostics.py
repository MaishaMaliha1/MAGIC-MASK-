
from dataclasses import dataclass
import numpy as np
from counterfactuals import probe

@dataclass(frozen=True)
class Candidate:
    snapshot: object
    progress: float

def evaluate_candidates(env, policy, candidates, indices, *, K, gamma, rng):
    """Freeze policy during all branches; evaluate selected saved states."""
    results = [probe(env, policy, candidates[i].snapshot, K=K, gamma=gamma, rng=rng)
               for i in indices]
    return np.array([[r.individual_drops.sum(), r.joint_drop, abs(r.criticality),
                      candidates[i].progress, r.reference]
                     for i, r in zip(indices, results)], dtype=float).reshape(-1, 5)

def matched_controls(screened, selected, count):

    screened = np.asarray(screened, float)
    if screened.ndim != 2 or screened.shape[1] != 5 or count < 0:
        raise ValueError("Invalid candidate matrix or pair count")
    selected = list(dict.fromkeys(int(i) for i in selected))
    if any(i < 0 or i >= len(screened) for i in selected):
        raise ValueError("Selected index out of range")
    pool = sorted(set(range(len(screened)))-set(selected))
    x = screened[:, [0, 3, 4]]
    scale = np.maximum(x.std(axis=0), 1e-8)
    pairs = []
    for i in selected[:count]:
        if not pool:
            break
        distances = np.sum(((x[pool]-x[i])/scale)**2, axis=1)
        j = pool.pop(int(np.argmin(distances)))
        pairs.append((i, j))
    return pairs
