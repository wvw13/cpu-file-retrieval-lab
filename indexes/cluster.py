"""IVF-Flat with spherical k-means and exact dot products inside probed lists."""
import numpy as np


class Index:
    def __init__(self, vectors, nlist=64, iterations=20, seed=42):
        if nlist < 1 or iterations < 1:
            raise ValueError("nlist and iterations must be positive")
        self.vectors = vectors
        count = min(nlist, len(vectors))
        initial = np.random.default_rng(seed).choice(len(vectors), count, replace=False)
        self.centers = vectors[initial].copy()
        labels = np.empty(0, dtype=np.intp)
        for _ in range(iterations):
            if not count:
                break
            assigned = np.argmax(vectors @ self.centers.T, axis=1)
            if np.array_equal(assigned, labels):
                break
            labels = assigned
            sums = np.zeros_like(self.centers)
            np.add.at(sums, labels, vectors)
            norms = np.linalg.norm(sums, axis=1)
            active = norms > 0
            self.centers[active] = sums[active] / norms[active, None]
        if count:
            labels = np.argmax(vectors @ self.centers.T, axis=1)
        self.rows = np.argsort(labels, kind="stable").astype(np.int32)
        self.offsets = np.zeros(count + 1, dtype=np.int64)
        np.cumsum(np.bincount(labels, minlength=count), out=self.offsets[1:])
        self.index_bytes = self.centers.nbytes + self.rows.nbytes + self.offsets.nbytes

    def search(self, query, k, nprobe=4):
        if k <= 0 or nprobe <= 0 or not len(self.rows):
            return []
        closest = np.argsort(-(self.centers @ query), kind="stable")[:nprobe]
        ids = np.concatenate([self.rows[self.offsets[c]:self.offsets[c + 1]] for c in closest])
        scores = self.vectors[ids] @ query
        return ids[np.lexsort((ids, -scores))[:k]]
