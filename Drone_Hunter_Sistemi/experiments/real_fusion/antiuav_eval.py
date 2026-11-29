"""
Anti-UAV GERCEK ESLI kamera + termal olcumunun analizi (extract_scores_antiuav.py ciktisi). GPU gerekmez.

Uc soru:
 1) Sanal eslestirmenin varsayimi ("sinif bilindiginde iki sensorun hatalari bagimsiz") gercek
    eslerde tutuyor mu?  -> P(ikisi birden kacirir) gozlenen vs bagimsizlik tahmini, korelasyon.
 2) Gercek kosullarda (termal crossover kolay/orta/zor, dusuk isik) sensorler ve fuzyon nasil?
 3) Baska bir veri setinde (Svanstrom) yanlis alarm %1/%5'e ayarlanmis esikler buraya tasininca
    ne oluyor? (Anti-UAV'da drone'suz kare cok az: 14.755 karenin 202'si; yanlis alarm burada
    olculemez, bu yuzden esik Svanstrom'un kus/ucak/helikopter karelerinden alinir.)

Pozitifler: ayni anda iki kamerada da etiketli drone olan TEST kareleri; dogru tespit =
etiket kutusuyla IoU >= 0.3 ortusen "drone" tahmini (score_hit).

    python experiments/real_fusion/antiuav_eval.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fusion_eval as F  # noqa: E402
from research_core.quality_fusion import QualityAwareFusion  # noqa: E402

RES = ROOT / "experiments" / "results" / "real_fusion_antiuav"
S2 = {"V": F.Q_IMG, "IR": F.Q_IMG}


def tc_group(attrs):
    a = attrs.split("|")
    for k in ("TC-HARD", "TC-MID", "TC-EASY"):
        if k in a:
            return k
    return "TC-yok"


def load():
    rows = list(csv.DictReader(open(RES / "scores_pairs.csv", encoding="utf-8")))
    for r in rows:
        r["tc"] = tc_group(r["attrs"])
        r["LI"] = "LI" in r["attrs"].split("|")
    return rows


def main():
    rows = load()
    both = [r for r in rows if r["V_exist"] == "1" and r["IR_exist"] == "1"]
    groups = {"hepsi": both}
    for k in ("TC-yok", "TC-EASY", "TC-MID", "TC-HARD"):
        groups[k] = [r for r in both if r["tc"] == k]
    groups["dusuk_isik(LI)"] = [r for r in both if r["LI"]]
    out = []

    # 1) bagimsizlik testi (guven esigi 0.25, val+test)
    for name, g in groups.items():
        vh = np.array([float(r["V_hit"]) > 0.25 for r in g])
        ih = np.array([float(r["IR_hit"]) > 0.25 for r in g])
        pv, pi = 1 - vh.mean(), 1 - ih.mean()
        pb = float(((~vh) & (~ih)).mean())
        out.append({"tablo": "bagimsizlik", "grup": name, "kare": len(g),
                    "kamera_yakalama": round(float(vh.mean()), 3), "termal_yakalama": round(float(ih.mean()), 3),
                    "ikisi_birden_kaciriyor": round(pb, 3), "bagimsizlik_tahmini": round(float(pv * pi), 3),
                    "korelasyon": round(float(np.corrcoef(vh, ih)[0, 1]), 3),
                    "en_az_biri_yakaliyor": round(1 - pb, 3)})

    # 3) Svanstrom'da ayarlanan esikler
    pool = F.Pool(F.RES)
    pool.no_audio = True
    clean = {"V": F.CLEAN, "IR": F.CLEAN, "A": F.CLEAN}
    dfit, yfit, _ = pool.sample("fit", 8000, clean, np.random.default_rng(0))
    neg, _, _ = pool.sample("eval", 20000, clean, np.random.default_rng(7), p_drone=0.0)
    st = QualityAwareFusion(S2).fit({s: dfit[s] for s in S2}, yfit, use_quality=False)

    def fuse(m, pv, pi):
        n = len(pv)
        Z = np.zeros((n, 4))
        return {"kamera": pv, "termal": pi, "ortalama": (pv + pi) / 2, "en_buyuk": np.maximum(pv, pi),
                "noisy_or": 1 - (1 - pv) * (1 - pi),
                "sabit_agirlik": st.score({"V": (pv, Z, np.ones(n)), "IR": (pi, Z, np.ones(n))})}[m]

    test = {k: [r for r in g if r["split"] == "test"] for k, g in groups.items()}
    for fpr in (0.01, 0.05):
        for m in ("kamera", "termal", "ortalama", "en_buyuk", "noisy_or", "sabit_agirlik"):
            thr = float(np.quantile(fuse(m, neg["V"][0], neg["IR"][0]), 1 - fpr, method="higher"))
            r = {"tablo": f"svanstrom_esigi_fpr{fpr}", "grup": m, "esik": round(thr, 3)}
            for k, g in test.items():
                pv = np.array([float(x["V_hit"]) for x in g])
                pi = np.array([float(x["IR_hit"]) for x in g])
                r[k] = round(float((fuse(m, pv, pi) > thr).mean()), 3)
            out.append(r)

    fields = []
    for r in out:
        fields += [k for k in r if k not in fields]
    with open(RES / "antiuav_eval.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
