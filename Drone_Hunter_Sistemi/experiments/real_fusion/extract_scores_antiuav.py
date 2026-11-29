"""
GERCEK ESLI kamera + termal olcumu: Anti-UAV-RGBT (Anti-UAV300) veri seti.

Neden: Svanstrom'da kamera ve termal videolar ayni anda cekilmemisti; fuzyonu "sanal eslestirme"
ile olcmustuk. Anti-UAV'da her dizi icin AYNI ANDA kaydedilmis bir RGB (visible.mp4, 1920x1080)
ve bir termal (infrared.mp4, 640x512) video var (hizalanmamis ama es zamanli). Ayrica her dizinin
GERCEK kosul etiketleri var (label_new/*.json):
    TC = termal "crossover" (hedef ile arka plan sicakligi yakin), TC-EASY / TC-MID / TC-HARD
    LI = dusuk isik, LR = dusuk cozunurluk, FM = hizli hareket, SV = olcek degisimi,
    OV = hedef goruntu disina cikiyor, OC = ortme
Boylece bozulmayi bilgisayarda uretmek yerine gercek kosulda olceriz.

Modeller Anti-UAV'da HIC egitilmedi (Svanstrom + acik veriyle egitildi): bu bir capraz veri seti testi.

Cikti: experiments/results/real_fusion_antiuav/scores_pairs.csv (kare basina iki sensorun skoru)

    python experiments\\real_fusion\\extract_scores_antiuav.py --root %USERPROFILE%\\data\\anti_uav300
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ml" / "detection"))
sys.path.insert(0, str(HERE))
from degrade import image_quality  # noqa: E402
from yolo_dataset import iou  # noqa: E402

OUT = ROOT / "experiments" / "results" / "real_fusion_antiuav"
MODELS = {"V": ("models/vision_drone4.pt", 640), "IR": ("models/thermal_drone.pt", 1280)}
FIELDS = ["split", "seq", "frame", "attrs", "V_exist", "IR_exist", "V_score", "V_hit", "IR_score", "IR_hit",
          "V_box_area", "IR_box_area"] + [f"V_{q}" for q in ("q_bright", "q_contrast", "q_sharp", "q_noise")] \
         + [f"IR_{q}" for q in ("q_bright", "q_contrast", "q_sharp", "q_noise")]


def drone_scores(result, gt_xywh, iou_thr=0.3):
    b = result.boxes
    if b is None or len(b) == 0:
        return 0.0, 0.0
    cls = b.cls.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    xyxy = b.xyxy.cpu().numpy()
    m = cls == 0
    if not m.any():
        return 0.0, 0.0
    score = float(conf[m].max())
    if not gt_xywh:
        return score, 0.0
    x, y, w, h = gt_xywh
    g = (x, y, x + w, y + h)
    hits = [c for c, bx in zip(conf[m], xyxy[m]) if iou(tuple(map(float, bx)), g) >= iou_thr]
    return score, (float(max(hits)) if hits else 0.0)


def read_frames(path, idxs):
    import cv2
    cap = cv2.VideoCapture(str(path))
    out, i, want = {}, 0, set(idxs)
    last = max(idxs) if idxs else -1
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path.home() / "data" / "anti_uav300"))
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    device = "0" if torch.cuda.is_available() else "cpu"
    root = pathlib.Path(a.root)
    if not (root / "label_new").exists():                      # zip bir alt klasore acilmis olabilir
        cand = [p.parent for p in root.rglob("label_new")]
        if not cand:
            raise SystemExit(f"{root} altinda label_new bulunamadi")
        root = cand[0]
    models = {s: (YOLO(str(ROOT / m)), sz) for s, (m, sz) in MODELS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    with open(OUT / "scores_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for split in a.splits.split(","):
            attrs = json.loads((root / "label_new" / f"{split}.json").read_text(encoding="utf-8"))
            seqs = sorted(attrs)[: a.limit or None]
            for k, seq in enumerate(seqs):
                d = root / split / seq
                lab = {s: json.loads((d / f"{f}.json").read_text(encoding="utf-8"))
                       for s, f in (("V", "visible"), ("IR", "infrared"))}
                nfr = min(len(lab["V"]["exist"]), len(lab["IR"]["exist"]))
                idxs = list(range(0, nfr, a.every))
                frames = {s: read_frames(d / f"{f}.mp4", idxs) for s, f in (("V", "visible"), ("IR", "infrared"))}
                idxs = [i for i in idxs if i in frames["V"] and i in frames["IR"]]
                res = {}
                for s, (model, sz) in models.items():
                    imgs = [frames[s][i] for i in idxs]
                    out = []
                    for b in range(0, len(imgs), a.batch):
                        out += model.predict(imgs[b:b + a.batch], imgsz=sz, conf=0.01, verbose=False,
                                             device=device, half=(device != "cpu"))
                    res[s] = out
                for j, i in enumerate(idxs):
                    row = {"split": split, "seq": seq, "frame": i, "attrs": "|".join(attrs[seq])}
                    for s in ("V", "IR"):
                        ex = int(lab[s]["exist"][i])
                        gt = lab[s]["gt_rect"][i] if ex and len(lab[s]["gt_rect"]) > i else []
                        gt = list(gt) if gt and len(gt) == 4 and gt[2] > 0 and gt[3] > 0 else []
                        sc, hit = drone_scores(res[s][j], gt)
                        row[f"{s}_exist"] = int(bool(gt))
                        row[f"{s}_score"] = round(sc, 5)
                        row[f"{s}_hit"] = round(hit, 5)
                        row[f"{s}_box_area"] = int(gt[2] * gt[3]) if gt else 0
                        for q, v in image_quality(frames[s][i]).items():
                            row[f"{s}_{q}"] = round(v, 5)
                    w.writerow(row)
                    n += 1
                print(f"[{split} {k + 1}/{len(seqs)}] {seq} {len(idxs)} kare  {time.time() - t0:.0f} sn", flush=True)
    meta = {"rows": n, "every": a.every, "splits": a.splits, "seconds": round(time.time() - t0), "models": MODELS}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Bitti:", meta)


if __name__ == "__main__":
    main()
