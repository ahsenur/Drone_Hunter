"""
Ogrenilen sensor guvenilirligi deneyi (SENTETIK).

Soru: Kalman'in olcum gurultusunu (R) ortama gore ogrenmek, sabit R'ye gore
takibi iyilestiriyor mu?

Kurulum (varsayimsal, gercek sensor degeri DEGIL):
  - Ortam: sis f in [0,1], gurultu n in [0,1].
  - Kamera aci hatasi std  = 1.5 + 12 f^2      (siste dogrusal olmayan bozulma)
  - Akustik aci hatasi std = 3 + 12 n          (+ %3 yansima kaynakli aykiri olcum)
  1) "Etiketli kayit" yerine: rastgele ortamlarda 4000'er olcum artigi uretilir,
     her sensor icin kucuk bir sinir agi (8 gizli birim) Gauss NLL ile egitilir;
     aykirilar 3-sigma ile ayiklanip yeniden egitilir (iki gecis).
  2) 60 sn'lik takip: acik -> yogun sis -> ruzgar/gurultu -> sis + gurultu.
     Uc Kalman ayni olay akisinda karsilastirilir:
       sabit R (kamera 2, akustik 8) | ogrenilen R | kahin R (gercek std, ust sinir)

Calistirma (Drone_Hunter_Sistemi klasorunden):
    $env:PYTHONPATH = "src"
    python experiments\\reliability_eval.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integration import build_target_event  # noqa: E402
from tracking import BearingTracker, SensorReliabilityModel, wrap_deg  # noqa: E402

OUT_DIR = ROOT / "experiments" / "results"
FEATURES = ["fog", "noise"]
PHASES = [  # (baslangic, bitis, sis, gurultu, etiket)
    (0.0, 15.0, 0.0, 0.1, "acik"),
    (15.0, 30.0, 0.9, 0.1, "yogun sis"),
    (30.0, 45.0, 0.1, 0.9, "ruzgar/gurultu"),
    (45.0, 60.0, 0.6, 0.6, "sis + gurultu"),
]
DURATION_S = 60.0
SEEDS = (3, 7, 11, 23, 42)
OUTLIER_P = 0.03


def true_std(source, fog, noise):
    return 1.5 + 12.0 * fog ** 2 if source == "vision" else 3.0 + 12.0 * noise


def env_at(t):
    for a, b, f, n, _ in PHASES:
        if a <= t < b:
            return {"fog": f, "noise": n}
    return {"fog": PHASES[-1][2], "noise": PHASES[-1][3]}


def truth(t):
    return 90.0 + 25.0 * np.sin(2 * np.pi * t / 14.0) + 0.8 * t


def residuals(source, f, n, rng):
    r = rng.normal(0.0, true_std(source, f, n))
    if source == "acoustic" and rng.random() < OUTLIER_P:
        r += rng.choice([-1, 1]) * rng.uniform(30, 60)
    return r


def train_model(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    model = SensorReliabilityModel(FEATURES, hidden=8)
    curves = {}
    for src in ("vision", "acoustic"):
        X = rng.uniform(0, 1, (n, 2))
        r = np.array([residuals(src, f, nn, rng) for f, nn in X])
        curves[src] = model.fit(src, X, r, epochs=150, seed=seed)
        print(f"  {src}: egitimde atilan aykiri orani %{100 * model.outlier_fraction[src]:.1f}")
    return model, curves


class OracleR:
    """Gercek std'yi bilen 'kahin' - ulasilabilecek ust sinir icin."""
    def std_table(self, ctx):
        return {s: true_std(s, ctx["fog"], ctx["noise"]) for s in ("vision", "acoustic")}


def make_events(seed):
    rng = np.random.default_rng(seed)
    ev = []
    for t in np.arange(0.05, DURATION_S, 0.1):
        e = env_at(t)
        z = truth(t) + residuals("vision", e["fog"], e["noise"], rng)
        ev.append(build_target_event("vision", True, "d1", angle_deg=z % 360, confidence=1.0, timestamp=float(t)))
    for t in np.arange(0.0, DURATION_S, 0.05):
        e = env_at(t)
        z = truth(t) + residuals("acoustic", e["fog"], e["noise"], rng)
        ev.append(build_target_event("acoustic", True, "d1", angle_deg=z % 360, confidence=1.0, timestamp=float(t)))
    ev.sort(key=lambda x: x.timestamp)
    return ev


def run(events, model):
    trackers = {
        "sabit_R": BearingTracker(window_s=0.0),
        "ogrenilen_R": BearingTracker(window_s=0.0, reliability=model),
        "kahin_R": BearingTracker(window_s=0.0, reliability=OracleR()),
    }
    rows, i = [], 0
    for now in np.arange(1.0, DURATION_S, 0.05):
        ctx = env_at(now)
        for tr in trackers.values():
            tr.set_context(ctx)
        while i < len(events) and events[i].timestamp <= now:
            for tr in trackers.values():
                tr.push(events[i])
            i += 1
        row = {"t": round(float(now), 3), "truth": truth(now) % 360, **ctx}
        for name, tr in trackers.items():
            tr.step(now)
            est = tr.estimate(now)
            row[name] = est.angle_deg if est else None
        rows.append(row)
    return rows


def rmse(rows, key, phase=None):
    errs = [wrap_deg(r[key] - r["truth"]) for r in rows if r[key] is not None
            and (phase is None or phase[0] <= r["t"] < phase[1])]
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")


METHODS = ["sabit_R", "ogrenilen_R", "kahin_R"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, curves = train_model()
    model.save(OUT_DIR / "reliability_model_synthetic.json")

    print("Ogrenilen vs gercek aci std'si (derece). SENTETIK.")
    print(f"  {'ortam':<18}{'kamera gercek':>14}{'ogrenilen':>11}{'akustik gercek':>16}{'ogrenilen':>11}")
    for _, _, f, n, label in PHASES:
        ctx = {"fog": f, "noise": n}
        print(f"  {label:<18}{true_std('vision', f, n):>14.2f}{model.std('vision', ctx):>11.2f}"
              f"{true_std('acoustic', f, n):>16.2f}{model.std('acoustic', ctx):>11.2f}")

    per_phase = {m: {p[4]: [] for p in PHASES} for m in METHODS}
    total = {m: [] for m in METHODS}
    plot_rows = None
    for seed in SEEDS:
        rows = run(make_events(seed), model)
        plot_rows = plot_rows or rows
        for m in METHODS:
            total[m].append(rmse(rows, m))
            for p in PHASES:
                per_phase[m][p[4]].append(rmse(rows, m, p))

    print(f"\nTakip RMSE (derece), {len(SEEDS)} tohum ortalamasi:")
    header = "".join(f"{p[4]:>16}" for p in PHASES)
    print(f"  {'yontem':<14}{header}{'tum':>8}")
    summary = []
    for m in METHODS:
        vals = [float(np.mean(per_phase[m][p[4]])) for p in PHASES]
        print(f"  {m:<14}" + "".join(f"{v:>16.2f}" for v in vals) + f"{np.mean(total[m]):>8.2f}")
        summary.append({"method": m, **{p[4]: round(v, 3) for p, v in zip(PHASES, vals)},
                        "all": round(float(np.mean(total[m])), 3)})
    with open(OUT_DIR / "reliability_eval_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    plot(model, curves, plot_rows)


def plot(model, curves, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib yok, grafik atlandi.")
        return
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    grid = np.linspace(0, 1, 50)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(grid, [true_std("vision", f, 0.1) for f in grid], color="#1f2933", lw=2, label="gercek")
    ax.plot(grid, [model.std("vision", {"fog": f, "noise": 0.1}) for f in grid], "--", color="#3d8be8", lw=2, label="ogrenilen")
    ax.axhline(2.0, color="#d64545", lw=1, label="sabit R")
    ax.set_title("Kamera hata std'si - sis", fontsize=10)
    ax.set_xlabel("sis")
    ax.set_ylabel("derece")
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(grid, [true_std("acoustic", 0.1, n) for n in grid], color="#1f2933", lw=2, label="gercek")
    ax.plot(grid, [model.std("acoustic", {"fog": 0.1, "noise": n}) for n in grid], "--", color="#e8a33d", lw=2, label="ogrenilen")
    ax.axhline(8.0, color="#d64545", lw=1, label="sabit R")
    ax.set_title("Akustik hata std'si - gurultu", fontsize=10)
    ax.set_xlabel("gurultu")
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[0, 2])
    for src, c in (("vision", "#3d8be8"), ("acoustic", "#e8a33d")):
        ax.plot(curves[src], color=c, label=src)
    ax.set_title("Egitim kaybi (Gauss NLL, 3 gecis)", fontsize=10)
    ax.set_xlabel("epoch (gecisler ardisik)")
    ax.legend(fontsize=8, frameon=False)

    ax = fig.add_subplot(gs[1, :])
    t = np.array([r["t"] for r in rows])
    colors = {"sabit_R": "#d64545", "ogrenilen_R": "#2f9e6e", "kahin_R": "#7b8794"}
    for m in METHODS:
        err = np.abs([np.nan if r[m] is None else wrap_deg(r[m] - r["truth"]) for r in rows])
        ax.plot(t, err, color=colors[m], lw=1.1 if m != "kahin_R" else 0.9,
                ls="-" if m != "kahin_R" else ":", label=f"{m} (RMSE {rmse(rows, m):.2f})")
    for i, (a, b, _, _, label) in enumerate(PHASES):
        if i % 2:
            ax.axvspan(a, b, color="#9aa5b1", alpha=0.15, lw=0)
        ax.text((a + b) / 2, 0.97, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#52606d")
    ax.set_ylim(0, 12)
    ax.set_xlabel("zaman (sn)")
    ax.set_ylabel("mutlak aci hatasi (derece)")
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0, 0.92))
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    fig.suptitle("Ortama gore ogrenilen sensor guvenilirligi (sentetik)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "reliability_eval.png", dpi=130)
    print(f"Grafik: {OUT_DIR / 'reliability_eval.png'}")


if __name__ == "__main__":
    main()
