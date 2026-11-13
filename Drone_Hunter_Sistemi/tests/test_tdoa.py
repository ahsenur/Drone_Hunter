import sys, pathlib, unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from acoustic_engine.tdoa import estimate_bearing, SPEED_OF_SOUND_MS


def fractional_delay(x, delay_s, fs):
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * delay_s), n=n)


def make_pair(angle_deg, d, fs, snr_db, rng, tonal=True, dur=0.5):
    n = int(fs * dur)
    t = np.arange(n) / fs
    if tonal:  # rotor benzeri: temel 180 Hz + harmonikler + genis bant
        src = sum(np.sin(2 * np.pi * 180 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 12))
        src = src + 0.3 * rng.standard_normal(n)
    else:
        src = rng.standard_normal(n)
    tau = d * np.sin(np.radians(angle_deg)) / SPEED_OF_SOUND_MS   # B'ye gecikme (pozitif aci -> A'ya yakin)
    a = src
    b = fractional_delay(src, tau, fs)
    p = np.mean(src ** 2)
    sigma = np.sqrt(p / (10 ** (snr_db / 10)))
    return a + sigma * rng.standard_normal(n), b + sigma * rng.standard_normal(n)


class TdoaTest(unittest.TestCase):
    def test_clean_broadband(self):
        rng = np.random.default_rng(1)
        for ang in (-60, -30, 0, 20, 45, 60):
            a, b = make_pair(ang, 0.2, 22050, 40, rng, tonal=False)
            est = estimate_bearing(a, b, 22050, 0.2)["angle_deg"]
            self.assertLess(abs(est - ang), 3.0, f"{ang} -> {est}")

    def test_tonal_noisy_median_error(self):
        rng = np.random.default_rng(2)
        errs = []
        for ang in (-60, -40, -20, 0, 20, 40, 60):
            for _ in range(10):
                a, b = make_pair(ang, 0.2, 22050, 10, rng, tonal=True)
                errs.append(abs(estimate_bearing(a, b, 22050, 0.2)["angle_deg"] - ang))
        print(f"\n[tdoa] tonal, SNR=10 dB, d=0.2 m: medyan hata {np.median(errs):.2f} derece, "
              f"%90 hata {np.percentile(errs, 90):.2f} derece")
        self.assertLess(np.median(errs), 6.0)


class TdoaOrchestratorBridgeTest(unittest.TestCase):
    """Orkestratorun kullandigi aci secimi (donanimsiz)."""

    def setUp(self):
        from acoustic_engine.bearing_source import acoustic_angle
        self.acoustic_angle = acoustic_angle
        self.rng = np.random.default_rng(5)

    def test_tdoa_gives_fusion_angle(self):
        a, b = make_pair(30, 0.2, 22050, 10, self.rng)
        angle, meta = self.acoustic_angle("tdoa", "IHA", stereo=(a, b), fs=22050, mic_distance_m=0.2)
        self.assertAlmostEqual(angle, 120.0, delta=2.0)          # 90 + 30
        self.assertEqual(meta["tdoa_status"], "ok")
        self.assertFalse(meta["sector_only"])

    def test_mic_a_on_right_mirrors(self):
        a, b = make_pair(30, 0.2, 22050, 10, self.rng)
        angle, _ = self.acoustic_angle("tdoa", "IHA", stereo=(a, b), fs=22050, mic_distance_m=0.2, mic_a_left=False)
        self.assertAlmostEqual(angle, 60.0, delta=2.0)

    def test_uncorrelated_noise_gives_no_angle(self):
        for _ in range(10):
            a = self.rng.standard_normal(11025)
            b = self.rng.standard_normal(11025)
            angle, meta = self.acoustic_angle("tdoa", "IHA", stereo=(a, b), fs=22050, mic_distance_m=0.2)
            self.assertIsNone(angle)
            self.assertEqual(meta["tdoa_status"], "weak_correlation")

    def test_missing_stereo_and_other_modes(self):
        self.assertEqual(self.acoustic_angle("tdoa", "IHA", stereo=None)[1]["tdoa_status"], "no_stereo")
        self.assertEqual(self.acoustic_angle("band_sector", "IHA")[0], 120.0)
        self.assertIsNone(self.acoustic_angle("none", "IHA")[0])
        with self.assertRaises(ValueError):
            self.acoustic_angle("sihir", "IHA")


if __name__ == "__main__":
    unittest.main(verbosity=2)
