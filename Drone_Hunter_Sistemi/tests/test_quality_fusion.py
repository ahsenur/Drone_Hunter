import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from research_core.quality_fusion import QualityAwareFusion, logit  # noqa: E402


def toy(n, rng):
    """Sensor A: kalite q>0 iken guvenilir, q<0 iken rastgele. Sensor B: hep orta guvenilir."""
    y = rng.integers(0, 2, n)
    qa = rng.normal(0, 1, (n, 1))
    good = qa[:, 0] > 0
    pa = np.where(good, np.clip(0.15 + 0.7 * y + rng.normal(0, 0.1, n), 0.01, 0.99), rng.random(n))
    pb = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
    data = {"A": (pa, qa, np.ones(n)), "B": (pb, rng.normal(0, 1, (n, 1)), np.ones(n))}
    return data, y, good


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


class QualityFusionTest(unittest.TestCase):
    def test_gradient_matches_numeric(self):
        rng = np.random.default_rng(0)
        data, y, _ = toy(150, rng)
        f = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(data, y, epochs=1)
        X = {s: (logit(p) * m, (Q - f.mu[s]) / f.sd[s], m) for s, (p, Q, m) in data.items()}
        th = f._pack() + rng.normal(0, 0.3, len(f._pack()))

        def loss(t):
            f._unpack(t)
            pr = f.score(data)
            return -np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))

        f._unpack(th)
        g = f._grad(X, y, 0.0)
        num = np.array([(loss(th + e) - loss(th - e)) / 2e-6 for e in np.eye(len(th)) * 1e-6])
        self.assertLess(np.abs(g - num).max(), 1e-6)

    def test_learns_quality_dependent_weight(self):
        rng = np.random.default_rng(1)
        data, y, _ = toy(4000, rng)
        f = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(data, y)
        w_good = f.weights("A", np.array([[1.5]]))[0]
        w_bad = f.weights("A", np.array([[-1.5]]))[0]
        self.assertGreater(w_good, 3 * w_bad)

    def test_beats_static_weights_on_new_data(self):
        rng = np.random.default_rng(2)
        tr, ytr, _ = toy(4000, rng)
        te, yte, _ = toy(4000, rng)
        qa = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(tr, ytr)
        st = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(tr, ytr, use_quality=False)
        self.assertGreater(auc(yte, qa.score(te)), auc(yte, st.score(te)) + 0.02)

    def test_missing_sensor_contributes_nothing(self):
        rng = np.random.default_rng(3)
        data, y, _ = toy(500, rng)
        f = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(data, y, epochs=50)
        p1, _ = f.fuse_one({"A": None, "B": (0.9, {"q": 0.0})})
        p2, _ = f.fuse_one({"A": None, "B": (0.9, {"q": 0.0})})
        self.assertAlmostEqual(p1, p2)
        _, used = f.fuse_one({"A": None, "B": (0.9, {"q": 0.0})})
        self.assertEqual(set(used), {"B"})

    def test_save_load_roundtrip(self):
        rng = np.random.default_rng(4)
        data, y, _ = toy(300, rng)
        f = QualityAwareFusion({"A": ["q"], "B": ["q"]}).fit(data, y, epochs=30)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json")
            f.save(path)
            json.load(open(path, encoding="utf-8"))
            g = QualityAwareFusion.load(path)
        np.testing.assert_allclose(f.score(data), g.score(data))


if __name__ == "__main__":
    unittest.main()
