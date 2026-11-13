import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integration import build_target_event
from tracking import BearingTracker, SensorReliabilityModel, wrap_deg


def hetero_data(rng, n=3000, outlier_p=0.0):
    X = rng.uniform(0, 1, (n, 1))
    std = 1.0 + 6.0 * X[:, 0]
    r = rng.normal(0, std)
    mask = rng.random(n) < outlier_p
    r[mask] += rng.choice([-1, 1], mask.sum()) * 50.0
    return X, r


class ReliabilityModelTest(unittest.TestCase):
    def test_learns_condition_dependent_std(self):
        rng = np.random.default_rng(0)
        X, r = hetero_data(rng)
        m = SensorReliabilityModel(["fog"], hidden=4)
        m.fit("vision", X, r, epochs=60, robust_passes=0)
        for f in (0.0, 0.5, 1.0):
            self.assertAlmostEqual(m.std("vision", {"fog": f}), 1.0 + 6.0 * f, delta=0.15 * (1.0 + 6.0 * f))

    def test_robust_fit_ignores_outliers(self):
        rng = np.random.default_rng(1)
        X, r = hetero_data(rng, outlier_p=0.05)
        naive = SensorReliabilityModel(["fog"], hidden=4)
        naive.fit("acoustic", X, r, epochs=60, robust_passes=0)
        robust = SensorReliabilityModel(["fog"], hidden=4)
        robust.fit("acoustic", X, r, epochs=60, robust_passes=2)
        true = 1.0 + 6.0 * 0.2
        self.assertGreater(naive.std("acoustic", {"fog": 0.2}), 2 * true)
        self.assertAlmostEqual(robust.std("acoustic", {"fog": 0.2}), true, delta=0.25 * true)
        self.assertGreater(robust.outlier_fraction["acoustic"], 0.03)

    def test_save_load_roundtrip_and_fallback(self):
        rng = np.random.default_rng(2)
        X, r = hetero_data(rng, n=800)
        m = SensorReliabilityModel(["fog"], hidden=3, fallback_std_deg={"radar": 5.0})
        m.fit("vision", X, r, epochs=20, robust_passes=0)
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "m.json"
            m.save(path)
            m2 = SensorReliabilityModel.load(path)
        self.assertAlmostEqual(m.std("vision", {"fog": 0.3}), m2.std("vision", {"fog": 0.3}), places=9)
        self.assertEqual(m2.std("radar", {"fog": 0.3}), 5.0)
        self.assertIsNone(m2.std("acoustic", {"fog": 0.3}))
        w = m2.weights({"fog": 0.9})
        self.assertAlmostEqual(sum(w.values()), 1.0)

    def test_tracker_trusts_acoustic_more_in_fog(self):
        """Siste kamera bozuk: ogrenilen R ile iz akustige yaslanmali."""
        rng = np.random.default_rng(3)
        X = rng.uniform(0, 1, (3000, 1))
        model = SensorReliabilityModel(["fog"], hidden=4)
        model.fit("vision", X, rng.normal(0, 1.5 + 12 * X[:, 0] ** 2), epochs=40, robust_passes=0)
        model.fit("acoustic", X, rng.normal(0, 4.0, len(X)), epochs=40, robust_passes=0)

        fixed, learned = BearingTracker(window_s=0.0), BearingTracker(window_s=0.0, reliability=model)
        learned.set_context({"fog": 1.0})
        errs = {"fixed": [], "learned": []}
        for k in range(400):
            t = k * 0.05
            truth = 60.0 + 10.0 * np.sin(t / 2.0)
            src, std = ("vision", 13.5) if k % 2 == 0 else ("acoustic", 4.0)
            e = build_target_event(src, True, "d", angle_deg=truth + rng.normal(0, std), confidence=1.0, timestamp=t)
            for name, tr in (("fixed", fixed), ("learned", learned)):
                tr.push(e)
                tr.step(t)
                est = tr.estimate(t)
                if k > 40 and est is not None:
                    errs[name].append(wrap_deg(est.angle_deg - truth))
        rmse = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in errs.items()}
        self.assertLess(rmse["learned"], 0.8 * rmse["fixed"])


if __name__ == "__main__":
    unittest.main()
