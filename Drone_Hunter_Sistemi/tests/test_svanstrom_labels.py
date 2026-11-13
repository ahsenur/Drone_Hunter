"""Svanstrom MATLAB groundTruth okuyucusu. Veri seti ve scipy yoksa atlanir."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "thermal"))
DATA = pathlib.Path.home() / "data" / "svanstrom"
SAMPLE = next(DATA.rglob("IR_DRONE_001_LABELS.mat"), None) if DATA.exists() else None


@unittest.skipUnless(SAMPLE is not None, "Svanstrom verisi yok")
class SvanstromLabelsTest(unittest.TestCase):
    def setUp(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("scipy yok")
        from svanstrom_labels import read_labels
        self.read_labels = read_labels

    def test_drone_001(self):
        classes, frames = self.read_labels(SAMPLE)
        self.assertEqual(classes, ["AIRPLANE", "BIRD", "DRONE", "HELICOPTER"])
        self.assertEqual(len(frames), 301)
        self.assertTrue(all("DRONE" in f for f in frames))
        x, y, w, h = frames[0]["DRONE"][0]
        self.assertAlmostEqual(x, 25.76, delta=0.05)     # MATLAB 26.76 -> 0 tabanli
        self.assertAlmostEqual(w, 28.56, delta=0.05)


if __name__ == "__main__":
    unittest.main()
