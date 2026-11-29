"""
GERCEK dedektor ciktilarini kontrollu bozulmalar altinda toplar (GPU'lu bilgisayarda calisir).

Ne yapar:
  1) Svanstrom kamera (V) ve termal (IR) videolarinin DOGRULAMA ve TEST bolumlerinden
     (egitimde kullanilmayan videolar; bolme prepare_svanstrom_ir.assign_splits ile ayni)
     her 10. kareyi alir.
  2) Her kareye degrade.py'deki bozulmalari uygular, egitilmis YOLO modelini calistirir ve
     kare basina "drone" skorunu yazar:
        score     = drone sinifindaki en yuksek guven (kus/ucak/helikopter karelerinde de)
        score_hit = drone karelerinde yalnizca etiket kutusuyla IoU >= 0.3 ortusen tahminler
                    (yanlis yerde cikan "drone" kutusu dogru tespit sayilmaz)
     ve bozulma adini bilmeyen kalite ozelliklerini (degrade.image_quality) ekler.
  3) Svanstrom'un 90 ses kaydini 0.5 sn pencerelere boler, pembe gurultuyle SNR +10/0/-10 dB
     bozar ve iki akustik modelin (uyarlamasiz / 45 kayitla uyarlanmis) olasiligini yazar.

Cikti: experiments/results/real_fusion/scores_{V,IR,A}.csv  (+ run_meta.json)
Fuzyon analizi bu dosyalardan GPU'suz yapilir: experiments/real_fusion/fusion_eval.py

    python experiments\\real_fusion\\extract_scores.py --root %USERPROFILE%\\data\\svanstrom
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pathlib
import sys
import time
import zlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "ml" / "detection"))
sys.path.insert(0, str(ROOT / "ml" / "thermal"))
sys.path.insert(0, str(HERE))
from degrade import (A_CONDITIONS, IR_CONDITIONS, V_CONDITIONS, audio_quality,  # noqa: E402
                     degrade_audio, degrade_image, image_quality)
from prepare_svanstrom_ir import assign_splits, find_videos, read_description  # noqa: E402
from svanstrom_labels import read_labels  # noqa: E402
from yolo_dataset import iou  # noqa: E402

OUT = ROOT / "experiments" / "results" / "real_fusion"
SENSORS = {
    "V": {"model": "models/vision_drone4.pt", "imgsz": 640, "conds": V_CONDITIONS},
    "IR": {"model": "models/thermal_drone.pt", "imgsz": 1280, "conds": IR_CONDITIONS},
}
IMG_FIELDS = ["sensor", "video", "cls", "num", "distance", "split", "frame", "cond", "level",
              "has_gt", "score", "score_hit", "q_bright", "q_contrast", "q_sharp", "q_noise"]


def frames_of(v, every):
    import cv2
    _, labels = read_labels(v["labels"])
    cap = cv2.VideoCapture(str(v["video"]))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0 and i < len(labels):
            gts = [(x, y, x + w, y + h) for (x, y, w, h) in labels[i].get("DRONE", [])]
            yield i, fr, gts
        i += 1
    cap.release()


def drone_scores(result, gts, drone_cls=0, iou_thr=0.3):
    b = result.boxes
    if b is None or len(b) == 0:
        return 0.0, 0.0
    cls = b.cls.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    xyxy = b.xyxy.cpu().numpy()
    m = cls == drone_cls
    if not m.any():
        return 0.0, 0.0
    score = float(conf[m].max())
    hits = [c for c, box in zip(conf[m], xyxy[m]) if any(iou(tuple(map(float, box)), g) >= iou_thr for g in gts)]
    return score, float(max(hits)) if hits else 0.0


def run_images(sensor, root, every, batch, limit, device):
    from ultralytics import YOLO
    cfg = SENSORS[sensor]
    model = YOLO(str(ROOT / cfg["model"]))
    videos = assign_splits(find_videos(root, sensor), read_description(root, sensor))
    videos = [v for v in videos if v["split"] in ("val", "test")]
    if limit:
        videos = videos[:limit]
    path = OUT / f"scores_{sensor}.csv"
    t0 = time.time()
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=IMG_FIELDS)
        w.writeheader()
        for k, v in enumerate(videos):
            items = list(frames_of(v, every))
            for kind, level in cfg["conds"]:
                imgs, metas = [], []
                for fi, fr, gts in items:
                    rng = np.random.default_rng(zlib.crc32(f"{sensor}|{v['num']}|{v['cls']}|{fi}|{kind}|{level}".encode()))
                    img = degrade_image(fr, sensor, kind, level, rng)
                    imgs.append(img)
                    metas.append((fi, gts, image_quality(img)))
                for s in range(0, len(imgs), batch):
                    res = model.predict(imgs[s:s + batch], imgsz=cfg["imgsz"], conf=0.01, verbose=False,
                                        device=device, half=(device != "cpu"))
                    for r, (fi, gts, q) in zip(res, metas[s:s + batch]):
                        sc, hit = drone_scores(r, gts)
                        is_drone = v["cls"] == "DRONE"
                        w.writerow({"sensor": sensor, "video": v["video"].stem, "cls": v["cls"], "num": v["num"],
                                    "distance": v["distance"], "split": v["split"], "frame": fi,
                                    "cond": kind, "level": level, "has_gt": int(bool(gts)) if is_drone else 1,
                                    "score": round(sc, 5), "score_hit": round(hit if is_drone else sc, 5),
                                    **{kk: round(vv, 5) for kk, vv in q.items()}})
                        n_rows += 1
            print(f"[{sensor} {k + 1}/{len(videos)}] {v['video'].name} ({v['split']}, {len(items)} kare x "
                  f"{len(cfg['conds'])} kosul)  {time.time() - t0:.0f} sn", flush=True)
    return {"videos": len(videos), "rows": n_rows, "seconds": round(time.time() - t0)}


def run_audio(root, limit):
    import torch
    from acoustic_engine.cnn_model import AcousticCNN
    from acoustic_engine.features import SR, WIN, decode_wav_bytes, logmel, resample_to_sr

    tags = {"base": "models/acoustic_cnn_pcen_eq.pt", "adapted": "models/acoustic_cnn_pcen_eq_adapted.pt"}
    nets = {}
    for t, p in tags.items():
        ck = torch.load(str(ROOT / p), map_location="cpu", weights_only=False)
        m = AcousticCNN(frontend=ck.get("frontend", "cmn"))
        m.load_state_dict(ck["state_dict"])
        nets[t] = m.eval()
    files = sorted(glob.glob(str(pathlib.Path(root) / "**" / "Audio" / "*.wav"), recursive=True))
    if limit:
        files = files[: limit * 3]
    # train_acoustic.svanstrom_split ile ayni: her sinifta ada gore ilk yari "adapt", ikinci yari "held"
    half = {}
    for c in ("DRONE", "BACKGROUND", "HELICOPTER"):
        names = sorted(os.path.basename(f).upper() for f in files if os.path.basename(f).upper().startswith(c))
        for i, n in enumerate(names):
            half[n] = "adapt" if i < len(names) // 2 else "held"
    fields = ["sensor", "clip", "cls", "half", "win", "cond", "level", "score_base", "score_adapted",
              "q_level_db", "q_flatness", "q_lowratio"]
    path = OUT / "scores_A.csv"
    n_rows = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for f in files:
            name = os.path.basename(f).upper()
            c = "DRONE" if name.startswith("DRONE") else "HELICOPTER" if name.startswith("HELICOPTER") else "BACKGROUND"
            with open(f, "rb") as fh2:
                x, sr = decode_wav_bytes(fh2.read())
            x = resample_to_sr(x, sr)
            for kind, level in A_CONDITIONS:
                rng = np.random.default_rng(zlib.crc32(f"{name}|{level}".encode()))
                y = degrade_audio(x, level, rng)
                wins = [y[k * WIN:(k + 1) * WIN] for k in range(len(y) // WIN)]
                feats = torch.from_numpy(np.stack([logmel(wi) for wi in wins]).astype(np.float32))[:, None]
                with torch.no_grad():
                    probs = {t: torch.sigmoid(m(feats))[:, 0].numpy() for t, m in nets.items()}
                for k, wi in enumerate(wins):
                    q = audio_quality(wi)
                    w.writerow({"sensor": "A", "clip": name, "cls": c, "half": half[name], "win": k, "cond": kind,
                                "level": level, "score_base": round(float(probs["base"][k]), 5),
                                "score_adapted": round(float(probs["adapted"][k]), 5),
                                **{kk: round(vv, 5) for kk, vv in q.items()}})
                    n_rows += 1
    return {"clips": len(files), "rows": n_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path.home() / "data" / "svanstrom"))
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="hizli deneme: sensor basina ilk N video")
    ap.add_argument("--only", choices=["V", "IR", "A"], default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    root = pathlib.Path(a.root)
    meta = {"every": a.every, "device": device, "limit": a.limit, "started": time.ctime()}
    for s in (["A", "V", "IR"] if a.only is None else [a.only]):
        print(f"===== {s} =====", flush=True)
        meta[s] = run_audio(root, a.limit) if s == "A" else run_images(s, root, a.every, a.batch, a.limit, device)
        print(meta[s], flush=True)
    meta["finished"] = time.ctime()
    (OUT / ("run_meta.json" if a.only is None else f"run_meta_{a.only}.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
