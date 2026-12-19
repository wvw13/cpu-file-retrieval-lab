"""Single-layer NSW with bidirectional insertion edges and best-first search."""
import heapq

import numpy as np


class Index:
    def __init__(self, vectors, M=16, efConstruction=100):
        if M < 1 or efConstruction < M:
            raise ValueError("Require efConstruction >= M >= 1")
        self.vectors = vectors
        # During insertion each new vertex links to up to M older vertices.
        neighbors = [[] for _ in vectors]
        for i in range(1, len(vectors)):
            older = self._walk(vectors[i], M, efConstruction, neighbors.__getitem__)
            neighbors[i].extend(older)
            for j in older:
                neighbors[j].append(i)
        self.offsets = np.zeros(len(vectors) + 1, dtype=np.int64)
        np.cumsum([len(row) for row in neighbors], out=self.offsets[1:])
        self.edges = np.fromiter((j for row in neighbors for j in row),
                                 dtype=np.int32, count=int(self.offsets[-1]))
        self.index_bytes = self.offsets.nbytes + self.edges.nbytes

    def _neighbors(self, i):
        return self.edges[self.offsets[i]:self.offsets[i + 1]]

    def _walk(self, query, k, width, neighbors):
        score = float(self.vectors[0] @ query)
        frontier = [(-score, 0)]
        best = [(score, 0)]  # worst first; smaller row ID wins a tie
        seen = {0}
        while frontier:
            neg_score, i = heapq.heappop(frontier)
            if len(best) == width and (-neg_score, -i) < best[0]:
                break
            fresh = [int(j) for j in neighbors(i) if j not in seen]
            if not fresh:
                continue
            seen.update(fresh)
            scores = self.vectors[fresh] @ query
            for j, value in zip(fresh, scores):
                candidate = (float(value), -j)
                if len(best) < width:
                    heapq.heappush(best, candidate)
                elif candidate > best[0]:
                    heapq.heapreplace(best, candidate)
                else:
                    continue
                heapq.heappush(frontier, (-candidate[0], j))
        return [-neg_id for _, neg_id in sorted(best, reverse=True)[:k]]

    def search(self, query, k, efSearch=128):
        if k <= 0 or len(self.vectors) == 0:
            return []
        return self._walk(query, k, max(k, efSearch), self._neighbors)
