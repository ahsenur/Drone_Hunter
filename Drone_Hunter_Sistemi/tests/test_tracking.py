import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integration import build_target_event
from tracking import BearingKalmanFilter, BearingTracker, EventReorderBuffer, wrap_deg


def ev(source, t, angle, conf=0.9):
    return build_target_event(source=source, target_detected=True, target_id=f"{source}_1",
                              angle_deg=angle, confidence=conf, threat_level="medium", timestamp=t)


class ReorderBufferTest(unittest.TestCase):
    def test_out_of_order_events_come_out_sorted(self):
        b = EventReorderBuffer(window_s=0.2)
        for ts in (10.05, 10.00, 10.10, 10.02):          # gelis sirasi karisik
            b.push(ts, f"e{ts}")
        ready = b.pop_ready(now=10.40)
        self.assertEqual([t for t, _ in ready], [10.00, 10.02, 10.05, 10.10])

    def test_window_holds_recent_events(self):
        b = EventReorderBuffer(window_s=0.2)
        b.push(10.0, "a")
        b.push(10.15, "b")
        self.assertEqual([p for _, p in b.pop_ready(now=10.25)], ["a"])   # b henuz pencerede
        self.assertEqual(len(b), 1)

    def test_too_late_event_is_dropped_and_counted(self):
        b = EventReorderBuffer(window_s=0.1)
        b.push(10.0, "a")
        b.pop_ready(now=10.5)
        self.assertFalse(b.push(9.9, "gec"))
        self.assertEqual(b.dropped_late, 1)

    def test_duplicates_are_ignored(self):
        b = EventReorderBuffer(window_s=0.1)
        self.assertTrue(b.push(10.0, "a", key=("vision", 10.0)))
        self.assertFalse(b.push(10.0, "a", key=("vision", 10.0)))
        self.assertEqual(b.dropped_duplicate, 1)


class KalmanTest(unittest.TestCase):
    def test_wrap(self):
        self.assertAlmostEqual(wrap_deg(359 - 1), -2.0)
        self.assertAlmostEqual(wrap_deg(1 - 359), 2.0)

    def test_converges_to_constant_rate(self):
        rng = np.random.default_rng(0)
        kf = BearingKalmanFilter(angle_deg=40.0, timestamp=0.0, accel_noise=1.0)
        for i in range(1, 101):
            t = i * 0.1
            kf.predict(t)
            kf.update(40.0 + 5.0 * t + rng.normal(0, 2.0), std_deg=2.0)
        self.assertAlmostEqual(kf.rate_deg_s, 5.0, delta=1.0)
        self.assertAlmostEqual(kf.angle_deg, 90.0, delta=2.0)

    def test_crosses_zero_without_jump(self):
        kf = BearingKalmanFilter(angle_deg=350.0, timestamp=0.0)
        for i in range(1, 41):
            t = i * 0.1
            kf.predict(t)
            kf.update((350.0 + 5.0 * t) % 360.0, std_deg=1.0)
        self.assertAlmostEqual(wrap_deg(kf.angle_deg - 10.0), 0.0, delta=1.5)

    def test_outlier_is_gated(self):
        kf = BearingKalmanFilter(angle_deg=90.0, timestamp=0.0, angle_std_deg=1.0)
        for i in range(1, 11):
            kf.predict(i * 0.1)
            kf.update(90.0, std_deg=1.0)
        kf.predict(1.1)
        r = kf.update(150.0, std_deg=1.0)
        self.assertFalse(r.accepted)
        self.assertAlmostEqual(kf.angle_deg, 90.0, delta=0.5)

    def test_time_cannot_go_backwards(self):
        kf = BearingKalmanFilter(angle_deg=90.0, timestamp=5.0)
        with self.assertRaises(ValueError):
            kf.predict(4.9)


class TrackerTest(unittest.TestCase):
    def test_out_of_order_sensors_are_fused(self):
        tr = BearingTracker(window_s=0.3)
        # akustik olay, kamera olayindan sonra geliyor ama daha once olculmus
        tr.push(ev("vision", 10.10, 60.0))
        tr.push(ev("acoustic", 10.00, 59.0))
        tr.push(ev("vision", 10.20, 61.0))
        self.assertEqual(tr.step(now=10.6), 3)
        self.assertEqual(tr.buffer.dropped_late, 0)
        est = tr.estimate(10.6)
        self.assertTrue(est.confirmed)
        self.assertEqual(est.sources, ["acoustic", "vision"])

    def test_coasts_then_drops_track(self):
        tr = BearingTracker(window_s=0.0, max_coast_s=1.0)
        for i in range(5):
            tr.push(ev("vision", i * 0.1, 30.0 + i))
        tr.step(0.5)
        self.assertIsNotNone(tr.estimate(1.0))      # olcum yok ama tahminle devam
        self.assertIsNone(tr.estimate(2.0))         # cok uzun sessizlik: iz silindi

    def test_repeated_event_is_used_once(self):
        tr = BearingTracker(window_s=0.0)
        e = ev("vision", 1.0, 45.0)
        tr.push(e); tr.step(1.0)
        tr.push(e); tr.step(1.1)
        self.assertEqual(tr.hits, 1)


if __name__ == "__main__":
    unittest.main()
