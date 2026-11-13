"""
Egitilmis akustik CNN'i bir WAV dosyasi ya da mikrofon uzerinde dener.

    $env:PYTHONPATH = "src"
    python scripts\\acoustic_cnn_check.py --wav %USERPROFILE%\\data\\svanstrom\\...\\ornek.wav
    python scripts\\acoustic_cnn_check.py --mic --seconds 10

Her 0.5 sn pencere icin olasilik ve son 3 pencerenin ortalamasini yazar.
Sisteme baglamak icin: config/research/orchestrator_config.json -> "acoustic": {"classifier": "cnn"}
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from acoustic_engine.cnn_detector import AcousticDroneDetector  # noqa: E402
from acoustic_engine.features import SR, WIN, decode_wav_bytes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "acoustic_cnn_pcen_eq_adapted.pt"))
    ap.add_argument("--wav")
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    det = AcousticDroneDetector(a.model, threshold=a.threshold)

    if a.wav:
        x, sr = decode_wav_bytes(pathlib.Path(a.wav).read_bytes())
        if sr != SR:
            from acoustic_engine.features import resample_to_sr
            x = resample_to_sr(x, sr, SR)
        windows = [x[i:i + WIN] for i in range(0, len(x) - WIN + 1, WIN)]
    elif a.mic:
        import sounddevice as sd
        n = int(a.seconds * SR)
        print(f"{a.seconds:.0f} sn kayit...")
        x = sd.rec(n, samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        x = x.reshape(-1)
        windows = [x[i:i + WIN] for i in range(0, len(x) - WIN + 1, WIN)]
    else:
        ap.error("--wav ya da --mic verin")

    hits = 0
    for i, w in enumerate(windows):
        r = det.update(w, SR)
        hits += int(r["detected"])
        bar = "#" * int(r["smoothed_prob"] * 30)
        print(f"{i * 0.5:6.1f} sn  p={r['prob']:.2f}  ort={r['smoothed_prob']:.2f}  {'DRONE' if r['detected'] else '     '}  {bar}")
    print(f"\n{len(windows)} pencere, {hits} tanesinde drone karari (esik {a.threshold}).")


if __name__ == "__main__":
    main()
