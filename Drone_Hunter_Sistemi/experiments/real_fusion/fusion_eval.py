"""
Gercek dedektor ciktilariyla (extract_scores.py) bozulma altinda fuzyon karsilastirmasi. GPU gerekmez.

SANAL (CHIMERIC) ORNEK YONTEMI - okuyun:
  Svanstrom'daki kamera ve termal videolar ayni yerde ama AYNI ANDA cekilmemis (kareler
  karsilastirildi: drone farkli konumlarda); ses kayitlari da ayri. Bu yuzden her test ornegi,
  AYNI SINIF ve AYNI MESAFE grubundan rastgele secilen gercek bir kamera karesi + gercek bir
  termal kare + gercek bir ses penceresinin skorlarindan kurulur. Bu, cok-biyometrik fuzyon
  literaturunde ("chimeric / virtual users") kullanilan yaklasimdir.
  Varsayim: sinif ve mesafe bilindiginde sensor hatalari birbirinden bagimsizdir. Gercekte ayni
  anda gelen hatalar ilisikli olabilir (ornegin uzak ve kucuk hedef iki kamerada da zor);
  mesafeye gore eslestirmek bunun bir kismini yakalar, tamamini degil.
  Ses: kus ve ucak videolari ARKA PLAN sesiyle eslenir (Svanstrom'da kus/ucak sesi yok; ucak
  icin iyimser olabilir).

BOLME (sizinti yok):
  fuzyon EGITIMI  = kamera/termal DOGRULAMA videolari + ses "held" yarisinin cift sirali klipleri
  fuzyon TESTI    = kamera/termal TEST videolari     + ses "held" yarisinin tek sirali klipleri
  (dedektorler bu videolarin hicbirinde egitilmedi; dogrulama videolari yalnizca en iyi
   donemi secmek icin kullanildi.) Ses modeli: 45 kayitla uyarlanmis model; uyarlama yarisi
  burada hic kullanilmaz.

KARSILASTIRILANLAR:
  tek sensor (V, IR, A) | ortalama | en buyuk | noisy-or |
  ogrenilen sabit agirlik (yalnizca temiz veriyle) | ogrenilen sabit agirlik (bozuk veriyle) |
  KALITEYE DUYARLI ogrenilen agirlik (bizim) | kehanet: her senaryoya ayri egitilmis sabit agirlik

METRIKLER (fuzyon testinde, her senaryo icin 10 farkli rastgele eslestirmenin ortalamasi +/- std):
  AUC; TPR@FPR=%1 (esik o senaryoda secilir, "en iyi esik"); ve SAHA metrigi:
  esik TEMIZ egitim verisinde FPR=%1 olacak sekilde BIR KEZ sabitlenir, sonra her senaryoda
  gercek tespit orani ve yanlis alarm orani olculur (sahada esik ortama gore degismez).

    python experiments/real_fusion/fusion_eval.py
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from research_core.quality_fusion import QualityAwareFusion, logit, sigmoid  # noqa: E402

RES = ROOT / "experiments" / "results" / "real_fusion"
Q_IMG = ["q_bright", "q_contrast", "q_sharp", "q_noise"]
Q_AUD = ["q_level_db", "q_flatness", "q_lowratio"]
SENS = {"V": Q_IMG, "IR": Q_IMG, "A": Q_AUD}
VIDEO_CLASSES = ["DRONE", "BIRD", "AIRPLANE", "HELICOPTER"]
AUDIO_OF = {"DRONE": "DRONE", "HELICOPTER": "HELICOPTER", "BIRD": "BACKGROUND", "AIRPLANE": "BACKGROUND"}
CLEAN = ("clean", 0)

# Degerlendirme senaryolari: her sensorun kosulu. None = sensor veri gondermiyor (ariza / baglanti).
def scenarios():
    S = {"temiz": {"V": CLEAN, "IR": CLEAN, "A": CLEAN}}
    for L in (1, 2, 3):
        S[f"sis-{L}"] = {"V": ("fog", L), "IR": CLEAN, "A": CLEAN}
        S[f"gece-{L}"] = {"V": ("dark", L), "IR": CLEAN, "A": CLEAN}
        S[f"kamera-gurultu-{L}"] = {"V": ("noise", L), "IR": CLEAN, "A": CLEAN}
        S[f"bulanik-{L}"] = {"V": ("blur", L), "IR": ("blur", L), "A": CLEAN}
        S[f"termal-kontrast-{L}"] = {"V": CLEAN, "IR": ("lowcontrast", L), "A": CLEAN}
        S[f"termal-gurultu-{L}"] = {"V": CLEAN, "IR": ("noise", L), "A": CLEAN}
        S[f"ruzgar-{L}"] = {"V": CLEAN, "IR": CLEAN, "A": ("noise", L)}
        S[f"sis+ruzgar-{L}"] = {"V": ("fog", L), "IR": CLEAN, "A": ("noise", L)}
        S[f"gece+termal-kontrast-{L}"] = {"V": ("dark", L), "IR": ("lowcontrast", L), "A": CLEAN}
    S["kamera-yok"] = {"V": None, "IR": CLEAN, "A": CLEAN}
    S["kamera-yok+termal-kontrast-2"] = {"V": None, "IR": ("lowcontrast", 2), "A": CLEAN}
    S["karisik"] = "random"
    return S


# ------------------------------------------------------------------ veri
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _relative(conds):
    """Kalite = bu ornegin TEMIZ halinden fark (sensorun kendi normaline gore ne kadar kotu).
    Sahada karsiligi: sensorun iyi havadaki calisma ani ortalamasi (ayni kamera, ayni sahne).
    Mutlak kalite sahneyi (dolayisiyla sinifi) ele veriyor; fark almak bu kisayolu kapatir."""
    ref = conds[CLEAN][1]
    return {c: (p, q - ref) for c, (p, q) in conds.items()}


class Pool:
    """Sensor basina: (bolum, sinif, mesafe) -> temel ornek listesi; her ornegin kosul -> (p, q)."""

    def __init__(self, res_dir, audio_model="adapted", quality="relative", env_quality=True):
        self.env_quality = env_quality
        self.no_audio = False
        self.img = {}
        for s in ("V", "IR"):
            base = defaultdict(dict)           # (video, frame) -> {(cond, level): (p, q)}
            info = {}
            for r in read_csv(res_dir / f"scores_{s}.csv"):
                if r["cls"] == "DRONE" and r["has_gt"] == "0":
                    continue                    # etiketsiz drone karesi: belirsiz, atla
                key = (r["video"], int(r["frame"]))
                p = float(r["score_hit"])
                base[key][(r["cond"], int(r["level"]))] = (p, np.array([float(r[f]) for f in Q_IMG]))
                info[key] = ("fit" if r["split"] == "val" else "eval", r["cls"], r["distance"])
            if quality == "relative":
                base = {k: _relative(v) for k, v in base.items()}
            groups = defaultdict(list)
            for key, conds in base.items():
                groups[info[key]].append(conds)
            self.img[s] = groups
        base = defaultdict(dict)
        info = {}
        held = sorted({r["clip"] for r in read_csv(res_dir / "scores_A.csv") if r["half"] == "held"})
        for r in read_csv(res_dir / "scores_A.csv"):
            if r["half"] != "held":
                continue                         # uyarlamada kullanilan kayitlar disarida
            idx = sorted(c for c in held if c.startswith(r["cls"])).index(r["clip"])
            key = (r["clip"], int(r["win"]))
            base[key][(r["cond"], int(r["level"]))] = (float(r[f"score_{audio_model}"]),
                                                       np.array([float(r[f]) for f in Q_AUD]))
            info[key] = ("fit" if idx % 2 == 0 else "eval", r["cls"])
        if quality == "relative":
            base = {k: _relative(v) for k, v in base.items()}
        self.aud = defaultdict(list)
        for key, conds in base.items():
            self.aud[info[key]].append(conds)
        self.conds = {s: sorted({c for g in self.img[s].values() for e in g for c in e}) for s in ("V", "IR")}
        self.conds["A"] = sorted({c for g in self.aud.values() for e in g for c in e})
        # ORTAM KALITESI havuzu: (sensor, bolum, kosul) -> o kosuldaki TUM karelerin kalite vektorleri
        # (sinif karisik). Ornegin kalitesi buradan rastgele cekilir: kalite yalnizca ortami anlatir,
        # hedefin ne oldugunu anlatamaz (veri setinde sahne ile sinif ilisikli; bu onu keser).
        self.qpool = defaultdict(list)
        for s in ("V", "IR"):
            for (part, _, _), lst in self.img[s].items():
                for conds in lst:
                    for c, (_, q) in conds.items():
                        self.qpool[(s, part, c)].append(q)
        for (part, _), lst in self.aud.items():
            for conds in lst:
                for c, (_, q) in conds.items():
                    self.qpool[("A", part, c)].append(q)
        self.qpool = {k: np.array(v) for k, v in self.qpool.items()}
        self.dists = {}
        for part in ("fit", "eval"):
            for c in VIDEO_CLASSES:
                self.dists[(part, c)] = sorted({k[2] for k in self.img["V"] if k[:2] == (part, c)} &
                                               {k[2] for k in self.img["IR"] if k[:2] == (part, c)})

    def sample(self, part, n, scen, rng, p_drone=0.5):
        """n sanal ornek. scen: {s: (cond, level) | None} ya da "random"."""
        out = {s: [np.empty(n), np.empty((n, len(SENS[s]))), np.ones(n)] for s in SENS}
        y = np.zeros(n)
        cond_log = {s: [] for s in SENS}
        for i in range(n):
            c = "DRONE" if rng.random() < p_drone else VIDEO_CLASSES[1 + rng.integers(3)]
            dists = self.dists[(part, c)]
            d = dists[rng.integers(len(dists))]
            y[i] = c == "DRONE"
            for s in SENS:
                if scen == "random":
                    cl = CLEAN if rng.random() < 0.4 else self.conds[s][rng.integers(len(self.conds[s]))]
                    if s == "V" and rng.random() < 0.05:
                        cl = None
                else:
                    cl = scen[s]
                if s == "A" and self.no_audio:
                    cl = None
                cond_log[s].append(cl)
                if cl is None:
                    out[s][0][i], out[s][1][i], out[s][2][i] = 0.5, 0.0, 0.0
                    continue
                g = self.img[s][(part, c, d)] if s != "A" else self.aud[(part, AUDIO_OF[c])]
                p, q = g[rng.integers(len(g))][cl]
                if self.env_quality:
                    qp = self.qpool[(s, part, cl)]
                    q = qp[rng.integers(len(qp))]
                out[s][0][i], out[s][1][i] = p, q
        for s in SENS:
            if (out[s][2] == 0).any():          # eksik sensor: kalite = egitim ortalamasina yakin
                miss = out[s][2] == 0
                out[s][1][miss] = out[s][1][~miss].mean(0) if (~miss).any() else 0.0
        return {s: tuple(v) for s, v in out.items()}, y, cond_log


# ------------------------------------------------------------------ yontemler
def m_mean(d):
    P = np.stack([d[s][0] for s in SENS]); M = np.stack([d[s][2] for s in SENS])
    return (P * M).sum(0) / np.maximum(M.sum(0), 1)


def m_max(d):
    return np.max(np.stack([np.where(d[s][2] > 0, d[s][0], 0.0) for s in SENS]), 0)


def m_noisyor(d):
    return 1 - np.prod(np.stack([np.where(d[s][2] > 0, 1 - d[s][0], 1.0) for s in SENS]), 0)


def roc_auc(y, s):
    y = np.asarray(y).astype(bool)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    # esit skorlara ortalama sira
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    npos, nneg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


def tpr_at_fpr(y, s, fpr=0.01):
    y = np.asarray(y).astype(bool)
    thr = np.quantile(s[~y], 1 - fpr, method="higher")
    return float((s[y] > thr).mean())


def threshold_at_fpr(y, s, fpr=0.01):
    y = np.asarray(y).astype(bool)
    return float(np.quantile(s[~y], 1 - fpr, method="higher"))


# ------------------------------------------------------------------ ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    ap.add_argument("--audio-model", default="adapted", choices=["adapted", "base"])
    ap.add_argument("--n-fit", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--quality", default="relative", choices=["relative", "absolute"],
                    help="absolute: kisayol (sizinti) kontrolu icin; sonuc raporlanmaz")
    ap.add_argument("--frame-quality", action="store_true",
                    help="kaliteyi ornegin kendi karesinden al (sizinti kontrolu icin; varsayilan: ortam kalitesi)")
    ap.add_argument("--no-audio", action="store_true", help="ses sensoru yok (uzak menzil; yalniz kamera+termal)")
    ap.add_argument("--holdout", default="", help="genelleme testi: egitimden cikarilacak kosul, ornek V:fog")
    a = ap.parse_args()
    res = pathlib.Path(a.res)
    pool = Pool(res, a.audio_model, a.quality, env_quality=not a.frame_quality)
    pool.no_audio = a.no_audio
    rng = np.random.default_rng(0)

    excl = set()
    if a.holdout:
        for item in a.holdout.split(","):
            s, k = item.split(":"); excl.add((s, k))
        for s in SENS:
            pool.conds[s] = [c for c in pool.conds[s] if (s, c[0]) not in excl]
    # --- fuzyon egitimi
    clean_scen = {"V": CLEAN, "IR": CLEAN, "A": CLEAN}
    d_clean, y_clean, _ = pool.sample("fit", a.n_fit, clean_scen, rng)
    d_mix, y_mix, _ = pool.sample("fit", a.n_fit, "random", rng)
    d_mix = {s: tuple(np.concatenate([d_clean[s][j], d_mix[s][j]]) for j in range(3)) for s in SENS}
    y_mix = np.concatenate([y_clean, y_mix])
    static_clean = QualityAwareFusion(SENS).fit(d_clean, y_clean, use_quality=False)
    static_mix = QualityAwareFusion(SENS).fit(d_mix, y_mix, use_quality=False)
    qa = QualityAwareFusion(SENS).fit(d_mix, y_mix, use_quality=True)
    # SIZINTI KONTROLU: dedektor skoru olmadan, yalnizca kalite ozellikleriyle sinif ayrilabiliyor mu?
    # ~0.5 olmali; yuksekse kalite ozellikleri sahneyi/sinifi ele veriyor demektir.
    blind = lambda D: {s: (np.full_like(D[s][0], 0.5), D[s][1], D[s][2]) for s in D}
    leak = QualityAwareFusion(SENS).fit(blind(d_mix), y_mix, use_quality=True)
    if a.holdout:
        for s in SENS:   # degerlendirmede butun kosullar geri gelsin
            pool.conds[s] = sorted({c for g in (pool.img[s].values() if s != "A" else pool.aud.values()) for e in g for c in e})

    methods = {
        "V": lambda d: d["V"][0] * d["V"][2], "IR": lambda d: d["IR"][0], "A": lambda d: d["A"][0],
        "ortalama": m_mean, "en_buyuk": m_max, "noisy_or": m_noisyor,
        "sabit_agirlik_temiz": static_clean.score, "sabit_agirlik_karisik": static_mix.score,
        "kaliteye_duyarli": qa.score,
        "sizinti_kontrolu_skorsuz": lambda D: leak.score(blind(D)),
    }
    # saha esigi: temiz egitim verisinde FPR %1
    thr = {k: threshold_at_fpr(y_clean, f(d_clean)) for k, f in methods.items()}

    rows = []
    weights_log = defaultdict(list)
    for name, scen in scenarios().items():
        stats = defaultdict(lambda: defaultdict(list))
        oracle = None
        if scen != "random":
            d_o, y_o, _ = pool.sample("fit", a.n_fit // 2, scen, rng)
            oracle = QualityAwareFusion(SENS).fit(d_o, y_o, use_quality=False)
        for rep in range(a.repeats):
            d, y, _ = pool.sample("eval", a.n_eval, scen, np.random.default_rng(1000 + rep))
            all_m = dict(methods)
            if oracle is not None:
                all_m["kehanet_senaryoya_ozel"] = oracle.score
            for k, f in all_m.items():
                sc = f(d)
                yb = y.astype(bool)
                stats[k]["auc"].append(roc_auc(y, sc))
                stats[k]["tpr_fpr1"].append(tpr_at_fpr(y, sc))
                if k in thr:
                    stats[k]["saha_tespit"].append(float((sc[yb] > thr[k]).mean()))
                    stats[k]["saha_yanlis_alarm"].append(float((sc[~yb] > thr[k]).mean()))
            if rep == 0 and scen != "random":
                for s in SENS:
                    if d[s][2].any():
                        weights_log[name].append((s, float(qa.weights(s, d[s][1][d[s][2] > 0]).mean())))
        for k, st in stats.items():
            row = {"senaryo": name, "yontem": k}
            for met, v in st.items():
                row[met] = round(float(np.mean(v)), 4)
                row[met + "_std"] = round(float(np.std(v)), 4)
            rows.append(row)
        best = max((r for r in rows if r["senaryo"] == name and not r["yontem"].startswith(("kehanet", "sizinti"))),
                   key=lambda r: r["auc"])
        lk = next(r for r in rows if r["senaryo"] == name and r["yontem"] == "sizinti_kontrolu_skorsuz")
        print(f"{name:28s} en iyi AUC: {best['yontem']} {best['auc']:.3f}   sizinti kontrolu {lk['auc']:.3f}", flush=True)

    tag = (f"_{a.audio_model}" + ("" if a.quality == "relative" else "_absolute")
           + ("_framequality" if a.frame_quality else "") + ("_noaudio" if a.no_audio else "")) + (f"_holdout-{a.holdout.replace(':', '-').replace(',', '_')}" if a.holdout else "")
    out = res / f"fusion_eval{tag}.csv"
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("senaryo", "yontem"), k))
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (res / f"fusion_weights{tag}.json").write_text(
        json.dumps({k: dict(v) for k, v in weights_log.items()}, indent=1, ensure_ascii=False), encoding="utf-8")
    if not a.holdout:
        qa.save(res / f"quality_fusion_model{tag}.json")
    json.dump({"thresholds_clean_fpr1": thr, "n_fit": a.n_fit, "n_eval": a.n_eval, "repeats": a.repeats,
               "audio_model": a.audio_model, "holdout": a.holdout, "quality": a.quality},
              open(res / f"fusion_eval_meta{tag}.json", "w"), indent=1)
    print("yazildi:", out)


if __name__ == "__main__":
    main()
