import math
import pathlib
import random
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tracking import (BearingEvent, PositionTracker, TdoaEvent, ThreatPriorityQueue,  # noqa: E402
                      fuse_locate, tdoa)

MICS = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0], [20.0, 20.0]])


def scenario(seed=0, sigma_t=1e-4, sigma_deg=1.0, T=12.0):
    """Drone (300, 200)'den merkeze 12 m/s ile yaklasiyor. Olaylar karisik sirayla gelir."""
    rng = np.random.default_rng(seed)
    start = np.array([300.0, 200.0])
    vel = -start / np.linalg.norm(start) * 12.0
    events = []
    for k in range(int(T * 10)):                       # TDOA 10 Hz, 120 ms gecikme
        t = k * 0.1
        P = start + vel * t
        events.append((t + 0.12, TdoaEvent(t, tdoa(P, MICS) + rng.normal(0, sigma_t, 3))))
    for k in range(int(T * 30)):                       # kamera 30 Hz, 30 ms gecikme
        t = k / 30
        P = start + vel * t
        a = math.degrees(math.atan2(P[1], P[0])) + rng.normal(0, sigma_deg)
        events.append((t + 0.03, BearingEvent(t, "vision", a, 0.9)))
    events.sort(key=lambda e: e[0])                    # VARIS sirasi (olcum sirasi degil)
    truth = lambda t: (start + vel * t, vel)
    return events, truth


def run(events, tracker, until):
    t, i = 0.0, 0
    while t <= until:
        while i < len(events) and events[i][0] <= t:
            ev = events[i][1]
            (tracker.push_tdoa if isinstance(ev, TdoaEvent) else tracker.push_bearing)(ev)
            i += 1
        tracker.step(t)
        t += 0.02


class FuseLocateTest(unittest.TestCase):
    def test_worked_example(self):
        mics = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        P = np.array([60.0, 80.0])
        p, _ = fuse_locate(mics, tdoa(P, mics))
        np.testing.assert_allclose(p, P, atol=1e-3)

    def test_camera_helps(self):
        mics = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        P = np.array([60.0, 80.0])
        p, _ = fuse_locate(mics, tdoa(P, mics), cams=[np.zeros(2)], angles=[math.atan2(80, 60)])
        np.testing.assert_allclose(p, P, atol=1e-3)


class PositionTrackerTest(unittest.TestCase):
    def make(self, **kw):
        return PositionTracker(MICS, sensor_positions={"vision": (0.0, 0.0)}, window_s=0.2, **kw)

    def test_tracks_range_and_velocity(self):
        events, truth = scenario()
        tr = self.make()
        run(events, tr, 10.0)
        est = tr.estimate(10.0)
        P, v = truth(10.0)
        self.assertTrue(est.confirmed)
        self.assertLess(abs(est.range_m - np.linalg.norm(P)), 5.0)
        self.assertLess(np.linalg.norm(est.velocity - v), 3.0)
        self.assertAlmostEqual(est.closing_speed_mps, 12.0, delta=2.0)
        self.assertEqual(tr.buffer.dropped_late, 0)

    def test_out_of_order_needs_heap(self):
        """Pencere sifirsa gec gelen akustik olaylar atilir; heap penceresi bunlari kurtarir."""
        events, _ = scenario()
        tr0 = PositionTracker(MICS, sensor_positions={"vision": (0, 0)}, window_s=0.0)
        run(events, tr0, 6.0)
        tr = self.make()
        run(events, tr, 6.0)
        self.assertGreater(tr0.buffer.dropped_late, 10)
        self.assertEqual(tr.buffer.dropped_late, 0)

    def test_bearing_alone_does_not_start_track(self):
        tr = self.make()
        tr.push_bearing(BearingEvent(0.0, "vision", 30.0))
        tr.step(1.0)
        self.assertIsNone(tr.estimate(1.0))

    def test_reports_eta_to_threat_queue(self):
        events, truth = scenario()
        tr = self.make()
        q = ThreatPriorityQueue(protect_radius_m=50.0)
        t, i = 0.0, 0
        while t <= 8.0:
            while i < len(events) and events[i][0] <= t:
                ev = events[i][1]
                (tr.push_tdoa if isinstance(ev, TdoaEvent) else tr.push_bearing)(ev)
                i += 1
            tr.step(t)
            tr.report_to(q, "drone_1", t)
            t += 0.05
        top = q.peek()
        self.assertIsNotNone(top)
        P, _ = truth(8.0)
        true_eta = (np.linalg.norm(P) - 50.0) / 12.0
        self.assertAlmostEqual(top.eta_s(8.0), true_eta, delta=3.0)
        self.assertEqual(top.range_source, "hyperbolic")

    def test_reliability_model_inflates_noise(self):
        class FoggyCamera:
            def std_table(self, context):
                return {"vision": 30.0 if context.get("fog", 0) > 0.5 else 1.0}
        tr = self.make(reliability=FoggyCamera())
        tr.set_context({"fog": 1.0})
        self.assertAlmostEqual(math.degrees(tr._bearing_std_rad(BearingEvent(0, "vision", 0.0, 1.0))), 30.0)


if __name__ == "__main__":
    unittest.main()
