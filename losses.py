
import numpy as np
from buffer import modulate

def bernoulli_kl(p, q, eps=1e-6):
    p, q = np.clip(p, eps, 1-eps), np.clip(q, eps, 1-eps)
    return p*np.log(p/q) + (1-p)*np.log((1-p)/(1-q))

def mask_objective(coupled, old, bits, proximity, critic, masked_return,
                   reference_return, baseline, cfg):
   
    t, n = coupled.shape
    eps = cfg.eps
    final = modulate(coupled, proximity, cfg.alpha_prox)
    p = np.clip(final, eps, 1-eps)
    fid = (masked_return-reference_return)**2
    score = fid - baseline
    logp = bits*np.log(p) + (1-bits)*np.log(1-p)
    d = score*(bits/p-(1-bits)/(1-p))*(1-cfg.alpha_prox*proximity)
    d *= (final > eps) & (final < 1-eps)
    prod = np.prod(coupled, axis=1)
    c2 = np.asarray(critic)**2
    coord = np.mean(c2*(1-prod)**2)
  
    for i in range(n):
        others = np.prod(np.delete(coupled, i, axis=1), axis=1)
        d[:, i] += cfg.lambda_coord*(-2*c2*(1-prod)*others/t)
    dev = coupled.mean(axis=0)-cfg.tau
    sparse = np.mean(dev**2)
    d += cfg.lambda_sparse*2*dev[None, :]/(t*n)
    q, r = np.clip(coupled, eps, 1-eps), np.clip(old, eps, 1-eps)
    kl = np.mean(bernoulli_kl(q, r, eps))
    d += cfg.lambda_kl*(np.log(q/(1-q))-np.log(r/(1-r)))/(t*n)*(
        (coupled > eps) & (coupled < 1-eps))
    return {"fidelity": float(fid), "coordination": float(coord),
            "sparsity": float(sparse), "mask_kl": float(kl),
            "total": float(fid+cfg.lambda_coord*coord+cfg.lambda_sparse*sparse+
                           cfg.lambda_kl*kl),
            "score_surrogate": float(score*logp.sum())}, d
