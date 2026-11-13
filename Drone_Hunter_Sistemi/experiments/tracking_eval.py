"""
Kalman + zaman siralama tamponu deneyi (SENTETIK).

Karsilastirilan uc yontem, ayni olay akisi uzerinde:
  A) Eski fuzyon: her kaynagin son taze olayinin agirlikli aci ortalamasi
     (FusionCenter.drop_stale + fuse, projedeki mevcut kod).
  B) Kalman, siralama tamponu YOK (pencere = 0): gec gelen olaylar
     filtreye sokulamaz, atilir.
  C) Kalman + min-heap siralama tamponu (pencere = yavas sensorun azami gecikmesi).

Kaynaklar: kamera + akustik (repoda gercekten var olan iki kaynak).
  - Hedef manevra yapiyor (sinus + surukleme).
  - Kamera: 10 Hz, std 2 derece, 8-12 sn arasi SIS (tespit yok).
  - Akustik: 20 Hz, std 8 derece, %3 yansima kaynakli aykiri olcum.

Iki gecikme senaryosu:
  1) "kamera yavas": YOLO cikarimi yuzunden kamera 120-200 ms, akustik 20-80 ms.
     Hassas sensor gec geliyor -> tampon olmadan kamera olcumleri atilir.
  2) "akustik yavas": kamera 30-80 ms, akustik 20-350 ms.
     Gec gelen sadece gurultulu sensor -> tamponun kazanci az, gecikmesi var.

SAYILAR VARSAYIMSALDIR. Bu deney yontemlerin goreli davranisini gosterir;
gercek sensor performansi olarak alintilanmamalidir.

Calistirma (Drone_Hunter_Sistemi klasorunden):
    $env:PYTHONPATH = "src"
    python experiments\\tracking_eval.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integration import build_target_event  # noqa: E402
from integration.fusion.fusion_center import FusionCenter  # noqa: E402
from tracking import BearingTracker, wrap_deg  # noqa: E402

OUT_DIR = ROOT / "experiments" / "results"
DURATION_S = 20.0
TICK_HZ = 20.0
FOG = (8.0, 12.0)


def truth(t):
    return (60.0 + 20.0 * np.sin(2 * np.pi * t / 12.0) + 1.5 * t) % 360.0


SCENARIOS = {
    "kamera_yavas": {"vision_latency": (0.12, 0.20), "acoustic_latency": (0.02, 0.08), "window": 0.20},
    "akustik_yavas": {"vision_latency": (0.03, 0.08), "acoustic_latency": (0.02, 0.35), "window": 0.35},
}
SEEDS = (7, 11, 23, 42, 99)


def make_events(seed: int, vision_latency, acoustic_latency):
    """(varis_zamani, olay) listesi, varis sirasina gore."""
    rng = np.random.default_rng(seed)
    out = []
    for t in np.arange(0.05, DURATION_S, 0.1):                    # kamera
        if FOG[0] <= t < FOG[1]:
            continue
        z = truth(t) + rng.normal(0, 2.0)
        e = build_target_event("vision", True, "drone_1", angle_deg=z % 360, confidence=0.9,
                               threat_level="medium", timestamp=float(t))
        out.append((t + rng.uniform(*vision_latency), e))
    for t in np.arange(0.0, DURATION_S, 0.05):                    # akustik
        z = truth(t) + rng.normal(0, 8.0)
        if rng.random() < 0.03:
            z += rng.choice([-1, 1]) * rng.uniform(30, 60)        # yansima
        e = build_target_event("acoustic", True, "drone_1", angle_deg=z % 360, confidence=0.7,
                               threat_level="medium", timestamp=float(t))
        out.append((t + rng.uniform(*acoustic_latency), e))
    out.sort(key=lambda item: item[0])
    return out


def run(events, window_s):
    fusion = FusionCenter()
    tr_nobuf = BearingTracker(window_s=0.0)
    tr_buf = BearingTracker(window_s=window_s)
    latest = {"vision": None, "acoustic": None}
    out_of_order = 0
    last_ts = {"vision": -1.0, "acoustic": -1.0}
    all_last = -1.0

    rows = []
    i = 0
    ticks = np.arange(1.0, DURATION_S, 1.0 / TICK_HZ)
    for now in ticks:
        while i < len(events) and events[i][0] <= now:
            _, e = events[i]
            if e.timestamp < all_last:
                out_of_order += 1
            all_last = max(all_last, e.timestamp)
            if e.timestamp > last_ts[e.source]:
                latest[e.source] = e
                last_ts[e.source] = e.timestamp
            tr_nobuf.push(e)
            tr_buf.push(e)
            i += 1

        fresh, _, _ = fusion.drop_stale(dict(latest), now=now)
        fused = fusion.fuse(vision_event=fresh["vision"], acoustic_event=fresh["acoustic"])
        a = fused.angle_deg

        tr_nobuf.step(now)
        tr_buf.step(now)
        b = tr_nobuf.estimate(now)
        c = tr_buf.estimate(now)
        rows.append({
            "t": round(float(now), 3),
            "truth": truth(now),
            "A_weighted_mean": a,
            "B_kalman_no_buffer": b.angle_deg if b else None,
            "C_kalman_heap": c.angle_deg if c else None,
            "C_std": c.angle_std_deg if c else None,
            "fog": FOG[0] <= now < FOG[1],
        })
    stats = {
        "out_of_order_arrivals": out_of_order,
        "B_dropped_late": tr_nobuf.buffer.dropped_late,
        "C_dropped_late": tr_buf.buffer.dropped_late,
        "B_gated": tr_nobuf.rejected,
        "C_gated": tr_buf.rejected,
    }
    return rows, stats


def rmse(rows, key, fog=None):
    errs = [wrap_deg(r[key] - r["truth"]) for r in rows
            if r[key] is not None and (fog is None or r["fog"] == fog)]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")


KEYS = ["A_weighted_mean", "B_kalman_no_buffer", "C_kalman_heap"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("RMSE (derece), %d tohum ortalamasi. SENTETIK, varsayimsal sensor degerleri.\n" % len(SEEDS))
    plot_data = None
    summary_rows = []
    for name, sc in SCENARIOS.items():
        acc = {k: {"all": [], "clear": [], "fog": []} for k in KEYS}
        drops = {"B": [], "C": []}
        for seed in SEEDS:
            events = make_events(seed, sc["vision_latency"], sc["acoustic_latency"])
            rows, stats = run(events, sc["window"])
            for k in KEYS:
                acc[k]["all"].append(rmse(rows, k))
                acc[k]["clear"].append(rmse(rows, k, False))
                acc[k]["fog"].append(rmse(rows, k, True))
            drops["B"].append(stats["B_dropped_late"])
            drops["C"].append(stats["C_dropped_late"])
            if name == "kamera_yavas" and seed == SEEDS[0]:
                plot_data = (events, rows)
        print(f"Senaryo: {name}  (tampon penceresi {sc['window']:.2f} sn)")
        print(f"  atilan gec olay / kosu: heap yok {np.mean(drops['B']):.0f}, heap ile {np.mean(drops['C']):.0f}")
        print(f"  {'yontem':<22}{'tum':>8}{'acik':>8}{'sis':>8}")
        for k in KEYS:
            m = {p: float(np.mean(acc[k][p])) for p in ("all", "clear", "fog")}
            print(f"  {k:<22}{m['all']:>8.2f}{m['clear']:>8.2f}{m['fog']:>8.2f}")
            summary_rows.append({"scenario": name, "method": k, "rmse_all": round(m["all"], 3),
                                 "rmse_clear": round(m["clear"], 3), "rmse_fog": round(m["fog"], 3),
                                 "late_dropped_mean": float(np.mean(drops["B" if "no_buffer" in k else "C"]))
                                 if k != "A_weighted_mean" else None})
        print()

    with open(OUT_DIR / "tracking_eval_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    events, rows = plot_data
    with open(OUT_DIR / "tracking_eval_trace.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot(events, rows)


def plot(events, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib yok, grafik atlandi.")
        return

    t = np.array([r["t"] for r in rows])
    as_arr = lambda arr: np.array([np.nan if v is None else v for v in arr], dtype=float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax1, ax2):
        ax.axvspan(*FOG, color="#9aa5b1", alpha=0.18, lw=0)
    ax1.text(sum(FOG) / 2, 0.97, "sis: kamera yok", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=9, color="#52606d")

    ac = [(e.timestamp, e.angle_deg) for _, e in events if e.source == "acoustic"]
    vi = [(e.timestamp, e.angle_deg) for _, e in events if e.source == "vision"]
    ax1.scatter(*zip(*ac), s=6, color="#e8a33d", alpha=0.35, label="akustik olcum", zorder=1)
    ax1.scatter(*zip(*vi), s=8, color="#3d8be8", alpha=0.5, label="kamera olcum", zorder=1)
    ax1.plot(t, [r["truth"] for r in rows], color="#1f2933", lw=2.2, label="gercek aci", zorder=3)
    ax1.plot(t, as_arr([r["A_weighted_mean"] for r in rows]), color="#d64545", lw=1.2,
             label="A: agirlikli ortalama (eski)", zorder=2)
    ax1.plot(t, as_arr([r["C_kalman_heap"] for r in rows]), color="#2f9e6e", lw=1.8,
             label="C: Kalman + heap", zorder=4)
    ax1.set_ylabel("yon acisi (derece)")
    ax1.set_ylim(20, 120)
    ax1.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    ax1.set_title("Drone yon takibi, 'kamera yavas' senaryosu (sentetik)")

    colors = {"A_weighted_mean": "#d64545", "B_kalman_no_buffer": "#8e6cc2", "C_kalman_heap": "#2f9e6e"}
    labels = {"A_weighted_mean": "A eski", "B_kalman_no_buffer": "B Kalman, heap yok",
              "C_kalman_heap": "C Kalman + heap"}
    for k in KEYS:
        err = np.abs([np.nan if r[k] is None else wrap_deg(r[k] - r["truth"]) for r in rows])
        ax2.plot(t, err, color=colors[k], lw=1.1, label=f"{labels[k]} (RMSE {rmse(rows, k):.1f} derece)")
    ax2.set_ylabel("mutlak hata (derece)")
    ax2.set_xlabel("zaman (sn)")
    ax2.set_ylim(0, 20)
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tracking_eval.png", dpi=140)
    print(f"Grafik: {OUT_DIR / 'tracking_eval.png'}")


if __name__ == "__main__":
    main()
