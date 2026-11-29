"""
fusion_eval.py ciktisindan Markdown tablo + iki grafik uretir.

    python experiments/real_fusion/report.py [--tag adapted]
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results" / "real_fusion"

SHOW = ["temiz", "sis-3", "gece-3", "termal-kontrast-3", "ruzgar-3", "sis+ruzgar-3",
        "gece+termal-kontrast-3", "kamera-yok", "kamera-yok+termal-kontrast-2", "karisik"]
METHODS = [("V", "Yalniz kamera"), ("IR", "Yalniz termal"), ("A", "Yalniz ses"), ("ortalama", "Ortalama"),
           ("noisy_or", "Noisy-OR"), ("sabit_agirlik_temiz", "Ogrenilen sabit agirlik (temiz veri)"),
           ("sabit_agirlik_karisik", "Ogrenilen sabit agirlik (bozuk veri)"),
           ("kaliteye_duyarli", "**Kaliteye duyarli agirlik (bizim)**"),
           ("kehanet_senaryoya_ozel", "Senaryoya ozel egitilmis sabit agirlik"),
           ("sizinti_kontrolu_skorsuz", "Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali)")]


def load(tag, res):
    rows = list(csv.DictReader(open(res / f"fusion_eval{tag}.csv", encoding="utf-8")))
    return {(r["senaryo"], r["yontem"]): r for r in rows}


def table(R, metric, fmt="{:.3f}", skip=()):
    head = "| Yontem | " + " | ".join(SHOW) + " |\n|---|" + "---|" * len(SHOW) + "\n"
    body = ""
    for k, label in METHODS:
        if k in skip:
            continue
        cells = []
        for s in SHOW:
            r = R.get((s, k))
            cells.append(fmt.format(float(r[metric])) if r and r.get(metric) not in (None, "") else "-")
        body += f"| {label} | " + " | ".join(cells) + " |\n"
    return head + body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="adapted", help="ornek: adapted, adapted_noaudio, adapted_framequality")
    ap.add_argument("--res", default=str(RES))
    a = ap.parse_args()
    res = pathlib.Path(a.res)
    tag = f"_{a.tag}"
    R = load(tag, res)
    md = [f"# Gercek dedektor ciktilariyla fuzyon (ses modeli: {a.tag})\n",
          "Degerler 10 rastgele sanal eslestirmenin ortalamasi. Senaryo adlarindaki sayi bozulma seviyesi (3 = en agir).\n",
          "## AUC\n", table(R, "auc"),
          "\n## Tespit orani, yanlis alarm %1'de (her senaryoda en iyi esik)\n", table(R, "tpr_fpr1"),
          "\n## SAHA: esik temiz veride bir kez sabitlendi -> tespit orani\n", table(R, "saha_tespit", skip=("sizinti_kontrolu_skorsuz",)),
          "\n## SAHA: ayni sabit esikle yanlis alarm orani (hedef 0.010)\n", table(R, "saha_yanlis_alarm", skip=("sizinti_kontrolu_skorsuz",))]
    (res / f"fusion_report{tag}.md").write_text("\n".join(md), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [("sis", "Kamerada sis"), ("gece", "Kamerada karanlik"), ("termal-kontrast", "Termalde kontrast kaybi"),
            ("sis+ruzgar", "Sis + ruzgar (ses gurultusu)"), ("gece+termal-kontrast", "Karanlik + termal kontrast")]
    show_m = [("V", "kamera", "#888888", ":"), ("IR", "termal", "#aaaaaa", "--"), ("noisy_or", "noisy-OR", "#c48a2c", "-"),
              ("sabit_agirlik_karisik", "sabit agirlik", "#4c72b0", "-"),
              ("kaliteye_duyarli", "kaliteye duyarli (bizim)", "#c44e52", "-")]
    fig, axes = plt.subplots(2, len(fams), figsize=(4 * len(fams), 7), sharey="row")
    for j, (fam, title) in enumerate(fams):
        xs = [0, 1, 2, 3]
        for k, lab, col, ls in show_m:
            for i, met in enumerate(["tpr_fpr1", "saha_yanlis_alarm"]):
                ys = []
                for L in xs:
                    r = R.get(("temiz" if L == 0 else f"{fam}-{L}", k))
                    ys.append(float(r[met]) if r and r.get(met) not in (None, "") else float("nan"))
                axes[i, j].plot(xs, ys, ls, color=col, marker="o", ms=3, label=lab, lw=2 if "bizim" in lab else 1.3)
        axes[0, j].set_title(title, fontsize=10)
        axes[1, j].set_xlabel("bozulma seviyesi")
        for i in range(2):
            axes[i, j].set_xticks(xs)
            axes[i, j].grid(alpha=0.3)
    axes[0, 0].set_ylabel("tespit orani @ yanlis alarm %1")
    axes[1, 0].set_ylabel("saha yanlis alarm orani\n(esik temizde sabit)")
    axes[1, 0].axhline(0.01, color="k", lw=0.6)
    axes[0, -1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(res / f"fusion_curves{tag}.png", dpi=130)

    W = json.load(open(res / f"fusion_weights{tag}.json", encoding="utf-8"))
    names = [n for n in ["temiz", "sis-1", "sis-2", "sis-3", "gece-3", "kamera-gurultu-3", "termal-kontrast-1",
                         "termal-kontrast-2", "termal-kontrast-3", "ruzgar-3"] if n in W]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    cols = {"V": "#4c72b0", "IR": "#c44e52", "A": "#55a868"}
    lab = {"V": "kamera", "IR": "termal", "A": "ses"}
    for si, s in enumerate(["V", "IR", "A"]):
        vals = [dict(W[n]).get(s, 0.0) for n in names]
        ax.bar([i + (si - 1) * 0.27 for i in range(len(names))], vals, 0.27, color=cols[s], label=lab[s])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("ogrenilen ortalama agirlik w")
    ax.set_title("Ortama gore ogrenilen sensor guvenilirligi (bozulma adi modele verilmedi)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / f"fusion_weights{tag}.png", dpi=130)
    print("yazildi:", res / f"fusion_report{tag}.md")


if __name__ == "__main__":
    main()
