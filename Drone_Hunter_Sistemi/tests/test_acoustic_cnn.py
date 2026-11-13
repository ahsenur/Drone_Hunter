"""Akustik CNN dedektorunun sisteme baglanti mantigi (torch gerektirmez; gercek model varsa onu da dener)."""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from acoustic_engine.cnn_detector import AcousticDroneDetector, decide_acoustic_detection
from acoustic_engine.features import N_FRAMES, N_MELS, SR

MODEL = ROOT / "models" / "acoustic_cnn_pcen_eq_adapted.pt"


class FakeModel:
    """Log-mel'in 1-3 kHz bandinda enerji varsa 'drone' der; kac kez cagrildigini sayar."""
    def __init__(self):
        self.calls = 0
        self.shapes = []

    def __call__(self, feat):
        self.calls += 1
        self.shapes.append(feat.shape)
        return 0.9 if feat[20:40].mean() > feat[50:].mean() + 2.0 else 0.1


def tone(f, dur=0.5, sr=SR, amp=0.3):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


class DetectorTest(unittest.TestCase):
    def test_feature_shape_and_last_window(self):
        fake = FakeModel()
        det = AcousticDroneDetector(prob_fn=fake)
        det.update(np.zeros(SR * 2, dtype=np.float32), SR)        # 2 sn: son 0.5 sn kullanilir
        self.assertEqual(fake.shapes[0], (N_MELS, N_FRAMES))

    def test_smoothing_needs_consistent_windows(self):
        det = AcousticDroneDetector(prob_fn=FakeModel(), threshold=0.5, smooth_windows=3)
        quiet = np.random.default_rng(0).normal(0, 1e-3, SR // 2).astype(np.float32)
        drone = tone(1500.0)
        self.assertFalse(det.update(quiet, SR)["detected"])
        self.assertFalse(det.update(quiet, SR)["detected"])
        self.assertFalse(det.update(drone, SR)["detected"])       # tek drone penceresi: (0.1+0.1+0.9)/3 = 0.37
        r = det.update(drone, SR)                                  # ikinci: (0.1+0.9+0.9)/3 = 0.63
        self.assertTrue(r["detected"])
        self.assertAlmostEqual(r["smoothed_prob"], (0.1 + 0.9 + 0.9) / 3, places=3)

    def test_missing_model_file_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            AcousticDroneDetector(model_path=ROOT / "models" / "yok.pt")


class DecisionTest(unittest.TestCase):
    threats = [{"id": "HEDEF-1", "band_label": "ARABA", "enerji": 0.04, "metre": 32, "tip": "SINYAL", "dominant_freq": 210.0}]

    def test_bands_mode_keeps_old_behaviour(self):
        d = decide_acoustic_detection(self.threats, None)
        self.assertEqual(d["band_label"], "ARABA")
        self.assertEqual(d["distance_m"], 32.0)
        self.assertEqual(d["meta"]["classifier"], "bands")

    def test_cnn_vetoes_non_drone_energy(self):
        """Arac sesi bantlarda enerji yaratir ama CNN drone demiyorsa olay yok."""
        self.assertIsNone(decide_acoustic_detection(self.threats, {"detected": False, "prob": 0.1, "smoothed_prob": 0.1}))

    def test_cnn_detection_without_band_energy(self):
        d = decide_acoustic_detection([], {"detected": True, "prob": 0.92, "smoothed_prob": 0.85})
        self.assertEqual(d["meta"]["classifier"], "cnn")
        self.assertEqual(d["threat_level"], "high")
        self.assertIsNone(d["distance_m"])
        self.assertAlmostEqual(d["confidence"], 0.85)


@unittest.skipUnless(MODEL.exists(), "egitilmis model yok (models/*.pt git disi)")
class RealModelTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch yok")
        self.det = AcousticDroneDetector(MODEL)

    def test_runs_and_returns_probability(self):
        rng = np.random.default_rng(0)
        for x in (rng.normal(0, 0.01, SR).astype(np.float32), tone(1500.0)):
            p = self.det.window_prob(x, SR)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_resamples_other_rates(self):
        p = self.det.window_prob(tone(1500.0, sr=22050), 22050)
        self.assertTrue(0.0 <= p <= 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
