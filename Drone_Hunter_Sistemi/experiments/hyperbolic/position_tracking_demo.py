"""
Hiperbolik konum takibi simulasyonu: heap + Kalman + guvenilirlik + tehdit kuyrugu birlikte.

Senaryo: 4 mikrofon (20 m kare), kamera merkezde. Drone 360 m'den merkeze 12 m/s ile yaklasiyor.
  * TDOA 10 Hz, 120 ms gecikmeyle ulasir (ses penceresi + korelasyon)
  * kamera yonu 30 Hz, 30 ms gecikmeyle ulasir
  -> olaylar OLCUM sirasina gore degil, VARIS sirasina gore gelir (karisik).
Karsilastirilan:
  A) tek atis: her TDOA olayinda yalniz hiperbol cozumu (Kalman yok)
  B) Kalman, heap penceresi 0   -> gec gelen olaylar atilir
  C) Kalman + heap (0.2 s)

Not: ogrenilen sensor guvenilirligi (reliability=) PositionTracker'a bagli ve testle
dogrulaniyor, ama faydasi bu simulasyonda olculmuyor: sentetik sisle denendiginde 20 m
mikrofon araliginda konumu ses belirledigi icin fark cikmadi, kucuk aralikta ise sonuc
std tablosu secimine cok bagliydi. Bunu dogru olcmek icin gercek sisli/acik etiketli kayit gerekiyor.

Calistirma (proje kokunden): python experiments/hyperbolic/position_tracking_demo.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tracking import BearingEvent, PositionTracker, TdoaEvent, ThreatPriorityQueue, fuse_locate, tdoa  # noqa: E402

OUT = ROOT / "experiments" / "results" / "hyperbolic"
MICS = np.array([[-10.0, -10.0], [10.0, -10.0], [-10.0, 10.0], [10.0, 10.0]])
START = np.array([300.0, 200.0])
SPEED = 12.0
PROTECT_R = 50.0
T_END = 20.0


def truth(t):
    v = -START / np.linalg.norm(START) * SPEED
    return START + v * t, v


def make_events(seed, sigma_t=1e-4, sigma_deg=1.0):
    rng = np.random.default_rng(seed)
    ev = []
    for k in range(int(T_END * 10)):
        t = k * 0.1
        P, _ = truth(t)
        ev.append((t + 0.12 + rng.uniform(0, 0.03), TdoaEvent(t, tdoa(P, MICS) + rng.normal(0, sigma_t, 3))))
    for k in range(int(T_END * 30)):
        t = k / 30
        P, _ = truth(t)
        a = math.degrees(math.atan2(P[1], P[0])) + rng.normal(0, sigma_deg)
        ev.append((t + 0.03, BearingEvent(t, "vision", a, 0.9)))
    ev.sort(key=lambda e: e[0])
    return ev


def run_tracker(events, window_s, dt=0.02):
    tr = PositionTracker(MICS, sensor_positions={"vision": (0.0, 0.0)}, window_s=window_s,
                         protect_radius_m=PROTECT_R)
    q = ThreatPriorityQueue(protect_radius_m=PROTECT_R)
    rows, i, t = [], 0, 0.0
    while t <= T_END - 0.5:
        while i < len(events) and events[i][0] <= t:
            e = events[i][1]
            (tr.push_tdoa if isinstance(e, TdoaEvent) else tr.push_bearing)(e)
            i += 1
        tr.step(t)
        est = tr.report_to(q, "drone_1", t)
        if est is not None and est.confirmed:
            P, v = truth(t)
            top = q.peek()
            rows.append((t, est.range_m, float(np.linalg.norm(P)), float(np.linalg.norm(est.position - P)),
                         est.range_std_m, None if top is None else top.eta_s(t)))
        t += dt
    return rows, tr.buffer.dropped_late, tr.rejected


def run_single_shot(events):
    rows = []
    for _, e in events:
        if isinstance(e, TdoaEvent):
            p, _ = fuse_locate(MICS, np.asarray(e.dts))
            P, _ = truth(e.timestamp)
            rows.append((e.timestamp, float(np.linalg.norm(p)), float(np.linalg.norm(P)), float(np.linalg.norm(p - P)), None, None))
    return rows


def summarize(rows, t_from=1.0):
    r = [x for x in rows if x[0] >= t_from]
    pos = np.array([x[3] for x in r])
    if len(pos) == 0:
        return {"konum_hatasi_medyan_m": None, "konum_hatasi_p90_m": None, "eta_hatasi_medyan_s": None,
                "iz_kuruldu": False}
    eta_err = []
    for t, _, true_rng, _, _, eta in r:
        if eta is not None:
            eta_err.append(abs(eta - (true_rng - PROTECT_R) / SPEED))
    return {
        "konum_hatasi_medyan_m": round(float(np.median(pos)), 2),
        "konum_hatasi_p90_m": round(float(np.percentile(pos, 90)), 2),
        "eta_hatasi_medyan_s": None if not eta_err else round(float(np.median(eta_err)), 2),
        "iz_kuruldu": True,
    }


def main(n_seeds=20):
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["A_tek_atis", "B_kalman_heapsiz", "C_kalman_heap"]
    agg = {k: [] for k in keys}
    extra = {"B_atilan_gec_olay": [], "C_atilan_gec_olay": [], "C_reddedilen": []}
    example = None
    for s in range(n_seeds):
        ev = make_events(s)
        a = run_single_shot(ev)
        b, drop_b, _ = run_tracker(ev, 0.0)
        c, drop_c, rej_c = run_tracker(ev, 0.2)
        for k, rows in zip(keys, (a, b, c)):
            agg[k].append(summarize(rows))
        extra["B_atilan_gec_olay"].append(drop_b)
        extra["C_atilan_gec_olay"].append(drop_c)
        extra["C_reddedilen"].append(rej_c)
        if s == 0:
            example = (a, c)
    result = {}
    for k in keys:
        built = [x for x in agg[k] if x["iz_kuruldu"]]
        result[k] = {"iz_kurulan_tekrar": f"{len(built)}/{len(agg[k])}"}
        for m in ("konum_hatasi_medyan_m", "konum_hatasi_p90_m", "eta_hatasi_medyan_s"):
            vals = [x[m] for x in built if x[m] is not None]
            result[k][m] = round(float(np.median(vals)), 2) if vals else None
    result["olay_sayaclari_ortalama"] = {k: round(float(np.mean(v)), 1) for k, v in extra.items()}
    result["ayarlar"] = {"mikrofon_araligi_m": 20, "sigma_t_ms": 0.1, "kamera_sigma_deg": 1.0, "hiz_mps": SPEED, "koruma_yaricapi_m": PROTECT_R, "tekrar": n_seeds}
    (OUT / "position_tracking.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    plot(example)


def plot(example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, c = example
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot([x[0] for x in a], [x[1] for x in a], ".", ms=4, color="#aaaaaa", label="tek atis (Kalman yok)")
    ax.plot([x[0] for x in c], [x[1] for x in c], color="#4c72b0", lw=2, label="heap + Kalman")
    ax.plot([x[0] for x in c], [x[2] for x in c], "k--", lw=1, label="gercek uzaklik")
    ax.set_xlabel("zaman (s)"); ax.set_ylabel("uzaklik (m)"); ax.set_title("Yaklasan drone'a uzaklik")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot([x[0] for x in a], [x[3] for x in a], ".", ms=4, color="#aaaaaa", label="tek atis")
    ax.plot([x[0] for x in c], [x[3] for x in c], color="#4c72b0", lw=1.5, label="heap + Kalman")
    eta_t = [x[0] for x in c if x[5] is not None]
    eta_e = [abs(x[5] - (x[2] - PROTECT_R) / SPEED) for x in c if x[5] is not None]
    ax.plot(eta_t, eta_e, color="#dd8452", lw=1.5, label="varis suresi hatasi (s)")
    ax.set_yscale("log"); ax.set_xlabel("zaman (s)"); ax.set_ylabel("hata (m / s)")
    ax.set_title("Konum ve varis suresi hatasi"); ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "konum_takibi.png", dpi=150)


if __name__ == "__main__":
    main()
