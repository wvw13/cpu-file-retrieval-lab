"""Check graph reachability, list partitioning, ID ties and exhaustive limits."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from indexes import cluster, exact, graph

rng = np.random.default_rng(42)
for size in (0, 1, 65):
    x = rng.normal(size=(size, 384)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if size > 1:
        x[-1] = x[0]
    g, c, baseline = graph.Index(x, M=3), cluster.Index(x, nlist=8), exact.Index(x)
    assert sorted(c.rows.tolist()) == list(range(size))
    for i in range(size):
        neighbors = list(g._neighbors(i))
        assert len(neighbors) == len(set(neighbors)) and i not in neighbors
        assert all(i in g._neighbors(j) for j in neighbors)
    for q in [*x[:5], np.zeros(384, dtype="float32")]:
        for k in (0, 1, 10, size + 2):
            expected = list(baseline.search(q, k))
            for actual in (g.search(q, k, efSearch=max(1, size)), c.search(q, k, nprobe=8)):
                assert len(set(actual)) == len(actual) == len(expected)
                assert all(0 <= j < size for j in actual)
                # BLAS may round tied scores differently across batch sizes.
                scores = x @ q
                np.testing.assert_allclose(scores[list(actual)], scores[expected], atol=1e-6)
                if not q.any():
                    assert list(actual) == expected
print("All index checks passed.")
