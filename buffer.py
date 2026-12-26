
import heapq
import numpy as np

class CollaborationBuffer:
    def __init__(self, capacity, sigma, eta):
        self.capacity, self.sigma, self.eta = capacity, sigma, eta
        self.entries = []
        self.uid = 0

    def __len__(self):
        return len(self.entries)

    def insert(self, embedding, criticality):
        z = np.asarray(embedding, dtype=float).copy()
        value = float(criticality)
        if not np.isfinite(value) or not np.isfinite(z).all():
            raise ValueError("Nonfinite summary")
        item = (abs(value), self.uid, z, value)
        self.uid += 1
        if len(self.entries) < self.capacity:
            heapq.heappush(self.entries, item)
        elif item[0] > self.entries[0][0]:
            heapq.heapreplace(self.entries, item)

    def proximity(self, embeddings):
        z = np.asarray(embeddings, dtype=float)
        if not self.entries:
            return np.zeros(z.shape[:-1])
        stored = np.stack([e[2] for e in self.entries])
        magnitude = np.array([e[0] for e in self.entries])
        d2 = ((z[..., None, :] - stored)**2).sum(axis=-1)
        return np.max(magnitude/(magnitude+self.eta) *
                      np.exp(-d2/(2*self.sigma**2)), axis=-1)

def modulate(coupled, proximity, alpha):
    return coupled + alpha*proximity*(1-coupled)
